"""Additional independent core rule and serialized-state audit regressions."""

import pytest

from detour.engine import Action, Direction, GameConfig, GameState, Outcome, ReplayRecord, TerminalReason


from detour.solver.reference_solver import ReferencePosition, reference_advance, reference_distance, reference_rules, reference_movements


def graph_oracle(state):
    for player in (0, 1):
        for tactical in (False, True):
            assert state.shortest_path_length(player, respect_opponent=tactical) == reference_distance(state, player, tactical=tactical)
        assert state.movement_destinations(player) == reference_movements(state, player)
    outcome, reason, actions = reference_rules(state)
    return outcome, reason, set(actions)


@pytest.mark.parametrize('config', [GameConfig(2, 1, 5), GameConfig(3, 1, 4), GameConfig(3, 0, 7, 1)])
def test_reachable_states_against_independent_graph_rules(config):
    seen = set()
    pending = [GameState.initial(config)]
    while pending:
        state = pending.pop()
        if state in seen:
            continue
        seen.add(state)
        outcome, reason, legal = graph_oracle(state)
        assert (state.outcome, state.terminal_reason, set(state.legal_actions())) == (outcome, reason, legal)
        assert GameState.from_json(state.to_json()) == state
        if not state.is_terminal:
            _, _, oracle_actions = reference_rules(state)
            for action in legal:
                child = state.apply_action(action)
                assert ReferencePosition.from_state(child) == reference_advance(
                    ReferencePosition.from_state(state), action, oracle_actions[action]
                )
                pending.append(child)
    print(f"Independent graph: {config}, {len(seen)} reachable states")


def test_state_is_immutable_and_inconsistent_terminal_status_rejected():
    state = GameState.initial(GameConfig(3))
    cached = state.legal_actions()
    with pytest.raises(AttributeError):
        state.current_player = 1
    assert state.legal_actions() == cached
    assert state in {state}
    corrupted = state.to_dict()
    corrupted['outcome'] = 'WIN_P0'
    with pytest.raises(ValueError, match='terminal status'):
        GameState.from_dict(corrupted)
    with pytest.raises(ValueError, match='Both players'):
        GameState.custom(GameConfig(3), (0, 0), (2, 1), (0, 0))


def test_replay_rejects_forged_metadata():
    state = GameState.initial(GameConfig(3, 0, 1))
    replay = ReplayRecord(state.config)
    action = state.legal_actions()[0]
    replay.record_move(state.current_player, action, state.apply_action(action))
    data = replay.to_dict()
    data['moves'][0]['ply'] = 9
    with pytest.raises(ValueError, match='ply mismatch'):
        ReplayRecord.from_dict(data).reconstruct_states()
    data = replay.to_dict()
    data['outcome'] = 'WIN_P0'
    with pytest.raises(ValueError, match='Replay outcome'):
        ReplayRecord.from_dict(data).reconstruct_states()
