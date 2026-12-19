import pytest

from detour.engine import Action, Direction, GameConfig, GameState, Outcome, ReplayRecord
from detour.engine.symmetry import ALL_SYMMETRIES, transform_action, transform_coord, transform_state


def position(direction, *, before=False, behind=False, sides=()):
    n = 7
    start = (3, 3)
    dr, dc = direction.delta
    opponent = (3 + dr, 3 + dc)
    straight = (3 + 2 * dr, 3 + 2 * dc)
    alternatives = [(opponent[0]+dc, opponent[1]-dr), (opponent[0]-dc, opponent[1]+dr)]
    pairs = []
    if before:
        pairs.append((start, opponent))
    if behind:
        pairs.append((opponent, straight))
    pairs.extend((opponent, alternatives[i]) for i in sides)
    h = v = 0
    for a, b in pairs:
        if a[0] != b[0]:
            h |= 1 << (min(a[0], b[0])*n+a[1])
        else:
            v |= 1 << (a[0]*(n-1)+min(a[1], b[1]))
    state = GameState.custom(GameConfig(n, 8, 20), start, opponent, (8, 8), h_walls=h, v_walls=v)
    return state, straight, alternatives


@pytest.mark.parametrize("direction", list(Direction)[:4])
def test_straight_and_conditional_diagonal_landings(direction):
    action = Action.move(direction)
    state, straight, diagonals = position(direction)
    assert state.resolve_movement(action) == straight
    assert not set(diagonals) & set(state.movement_destinations().values())
    child = state.apply_action(action)
    assert child.positions == (straight, state.positions[1])
    assert child.walls_remaining == state.walls_remaining
    assert child.ply == state.ply + 1 and child.current_player == 1
    assert state.positions[0] == (3, 3)
    assert child == GameState.from_json(child.to_json())

    for sides in ((), (0,), (1,), (0, 1)):
        obstructed, _, _ = position(direction, behind=True, sides=sides)
        assert obstructed.resolve_movement(action) is None
        actual = set(obstructed.movement_destinations().values())
        assert set(diagonals) & actual == {d for i,d in enumerate(diagonals) if i not in sides}
        for sym in ALL_SYMMETRIES:
            transformed = transform_state(obstructed, sym)
            for move, landing in obstructed.movement_destinations().items():
                assert transformed.resolve_movement(transform_action(move, 7, sym)) == transform_coord(*landing, 7, sym)
    blocked, _, _ = position(direction, before=True)
    assert blocked.resolve_movement(action) is None
    assert not set(diagonals) & set(blocked.movement_destinations().values())


def test_jump_win_final_ply_and_serialized_replay():
    config = GameConfig(3, 0, 1)
    state = GameState.custom(config, (2, 1), (1, 1), (0, 0))
    action = Action.move(Direction.UP)
    assert state.shortest_path_length(0) == 2
    assert state.shortest_path_length(0, respect_opponent=True) == 1
    child = state.apply_action(action)
    assert child.outcome == Outcome.WIN_P0
    replay = ReplayRecord(config, initial_state_dict=state.to_dict())
    replay.record_move(0, action, child)
    assert ReplayRecord.from_json(replay.to_json()).reconstruct_states() == [state, child]
    legacy = state.to_dict()
    del legacy["config"]["movement_ruleset_version"]
    with pytest.raises(ValueError, match="Incompatible"):
        GameState.from_dict(legacy)


def test_boundary_diagonal_win_and_unrestricted_diagonal_rejected():
    config = GameConfig(3, 0, 1)
    state = GameState.custom(config, (1, 1), (0, 1), (0, 0))
    assert state.resolve_movement(Action.move(Direction.UP_LEFT)) == (0, 0)
    assert state.apply_action(Action.move(Direction.UP_LEFT)).outcome == Outcome.WIN_P0
    assert state.resolve_movement(Action.move(Direction.DOWN_LEFT)) is None
    ordinary = GameState.initial(GameConfig(7))
    assert not any(ordinary.is_legal_action(Action.move(d)) for d in list(Direction)[4:])

def test_jump_replay_rejects_forged_landing_and_no_jump_format():
    cfg = GameConfig(3, 0, 1)
    state = GameState.custom(cfg, (2, 1), (1, 1), (0, 0))
    action = Action.move(Direction.UP)
    replay = ReplayRecord(cfg, initial_state_dict=state.to_dict())
    replay.record_move(0, action, state.apply_action(action))
    data = replay.to_dict()
    data["moves"][0]["landing"] = [1, 1]
    with pytest.raises(ValueError, match="landing mismatch"):
        ReplayRecord.from_dict(data).reconstruct_states()
    data = replay.to_dict()
    data["format_version"] = 1
    with pytest.raises(ValueError, match="Incompatible replay"):
        ReplayRecord.from_dict(data)


def test_versions_are_part_of_config_and_canonical_identity():
    from detour.engine import canonical_board_key
    cfg = GameConfig(3)
    state = GameState.initial(cfg)
    assert canonical_board_key(state)[0][:2] == (cfg.movement_ruleset_version, cfg.action_schema_version) == (2, 2)
    for key in ("movement_ruleset_version", "action_schema_version"):
        data = cfg.to_dict()
        data[key] = 1
        with pytest.raises(ValueError, match="Incompatible"):
            GameConfig.from_dict(data)
