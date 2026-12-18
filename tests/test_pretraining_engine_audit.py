"""Additional independent core rule and serialized-state audit regressions."""
from collections import deque

import pytest

from detour.engine import Action, Direction, GameConfig, GameState, Outcome, ReplayRecord, TerminalReason


def graph_oracle(state):
    n = state.board_size
    blocked = set()
    walls = []
    for r in range(n):
        for c in range(n):
            if r + 1 < n:
                edge = frozenset(((r, c), (r + 1, c)))
                if state.h_walls & (1 << (r * n + c)):
                    blocked.add(edge)
                else:
                    walls.append((Action.wall_h(r, c), edge))
            if c + 1 < n:
                edge = frozenset(((r, c), (r, c + 1)))
                if state.v_walls & (1 << (r * (n - 1) + c)):
                    blocked.add(edge)
                else:
                    walls.append((Action.wall_v(r, c), edge))

    def neighbors(cell, edges, opponent=None):
        r, c = cell
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nxt = r + dr, c + dc
            if 0 <= nxt[0] < n and 0 <= nxt[1] < n and nxt != opponent and frozenset((cell, nxt)) not in edges:
                yield nxt

    def distance(p, edges, pawn=False):
        start = state.positions[p]
        q = deque([(start, 0)])
        seen = {start}
        while q:
            cell, d = q.popleft()
            if cell[0] == (0 if p == 0 else n - 1):
                return d
            for nxt in neighbors(cell, edges, state.positions[1-p] if pawn else None):
                if nxt not in seen:
                    seen.add(nxt)
                    q.append((nxt, d + 1))
        return None

    for p in (0, 1):
        for pawn in (False, True):
            assert state.shortest_path_length(p, respect_opponent=pawn) == distance(p, blocked, pawn)
    p = state.current_player
    r, c = state.positions[p]
    moves = set(neighbors((r, c), blocked, state.positions[1-p]))
    legal = {Action.move(d) for d in Direction if (r+d.delta[0], c+d.delta[1]) in moves}
    if state.walls_remaining[p]:
        for action, edge in walls:
            if all(distance(i, blocked | {edge}) is not None for i in (0, 1)):
                legal.add(action)
    if state.positions[0][0] == 0:
        return Outcome.WIN_P0, TerminalReason.GOAL_REACHED, set()
    if state.positions[1][0] == n - 1:
        return Outcome.WIN_P1, TerminalReason.GOAL_REACHED, set()
    if state.ply >= state.config.max_plies:
        return Outcome.DRAW, TerminalReason.MAX_PLIES_REACHED, set()
    if not legal:
        return Outcome.WIN_P1 if p == 0 else Outcome.WIN_P0, TerminalReason.NO_LEGAL_ACTIONS, set()
    return Outcome.ONGOING, TerminalReason.NONE, legal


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
            pending.extend(state.apply_action(a) for a in legal)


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
