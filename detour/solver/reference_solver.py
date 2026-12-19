"""Independent graph rules and unpruned minimax for small-board validation.

Transitions use explicit undirected edges and a separate position representation.
No production state transitions, bitboard BFS, move generator or pruning are used.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
from functools import lru_cache

from detour.engine import Action, ActionType, Direction, GameConfig, GameState, Outcome, TerminalReason
from detour.solver.exact_solver import ExactOutcome

Coord = tuple[int, int]
Edge = frozenset[Coord]


@dataclass(frozen=True)
class ReferencePosition:
    config: GameConfig
    positions: tuple[Coord, Coord]
    walls_remaining: tuple[int, int]
    h_walls: int
    v_walls: int
    current_player: int
    ply: int

    @classmethod
    def from_state(cls, state: GameState) -> ReferencePosition:
        return cls(state.config, state.positions, state.walls_remaining, state.h_walls,
                   state.v_walls, state.current_player, state.ply)

    @property
    def board_size(self) -> int:
        return self.config.board_size


@lru_cache(maxsize=1024)
def _graph(n: int, h: int, v: int) -> tuple[dict[Coord, set[Coord]], dict[Action, Edge]]:
    adjacency = {(r, c): set() for r in range(n) for c in range(n)}
    open_walls = {}
    for r, c in adjacency:
        if r + 1 < n and not h & (1 << (r * n + c)):
            open_walls[Action.wall_h(r, c)] = frozenset(((r, c), (r + 1, c)))
        if c + 1 < n and not v & (1 << (r * (n - 1) + c)):
            open_walls[Action.wall_v(r, c)] = frozenset(((r, c), (r, c + 1)))
    for edge in open_walls.values():
        a, b = edge
        adjacency[a].add(b)
        adjacency[b].add(a)
    return adjacency, open_walls


def _landing_squares(adjacency: dict[Coord, set[Coord]], start: Coord, opponent: Coord) -> set[Coord]:
    landings = adjacency[start] - {opponent}
    if opponent in adjacency[start]:
        # The collinear neighbour of the opponent would complete a straight jump.
        beyond = (2 * opponent[0] - start[0], 2 * opponent[1] - start[1])
        if beyond in adjacency[opponent]:
            landings.add(beyond)
        else:
            # The other neighbours (excluding the start) are precisely the perpendicular ones.
            landings.update(adjacency[opponent] - {start})
    return landings


def reference_movements(state: ReferencePosition | GameState, player: int) -> dict[Action, Coord]:
    adjacency, _ = _graph(state.board_size, state.h_walls, state.v_walls)
    start = state.positions[player]
    # Derive canonical direction from actual displacement sign, independent of codec.
    by_delta = {
        (-1, 0): Direction.UP, (1, 0): Direction.DOWN, (0, -1): Direction.LEFT,
        (0, 1): Direction.RIGHT, (-1, -1): Direction.UP_LEFT, (-1, 1): Direction.UP_RIGHT,
        (1, -1): Direction.DOWN_LEFT, (1, 1): Direction.DOWN_RIGHT,
    }
    def sign(x: int) -> int:
        return (x > 0) - (x < 0)
    return {
        Action.move(by_delta[sign(r - start[0]), sign(c - start[1])]): (r, c)
        for r, c in _landing_squares(adjacency, start, state.positions[1-player])
    }


def reference_distance(
    state: ReferencePosition | GameState, player: int, *, tactical: bool = False,
    removed: Edge | None = None,
) -> int | None:
    adjacency, _ = _graph(state.board_size, state.h_walls, state.v_walls)
    start = state.positions[player]
    goal = 0 if player == 0 else state.board_size - 1
    opponent = state.positions[1-player]
    q = deque([(start, 0)])
    seen = {start}
    while q:
        cell, distance = q.popleft()
        if cell[0] == goal:
            return distance
        neighbors = _landing_squares(adjacency, cell, opponent) if tactical else adjacency[cell]
        for nxt in neighbors:
            if removed is not None and frozenset((cell, nxt)) == removed:
                continue
            if nxt not in seen:
                seen.add(nxt)
                q.append((nxt, distance + 1))
    return None


def reference_rules(state: ReferencePosition | GameState) -> tuple[Outcome, TerminalReason, dict[Action, Coord | None]]:
    n = state.board_size
    p = state.current_player
    if state.positions[0][0] == 0:
        return Outcome.WIN_P0, TerminalReason.GOAL_REACHED, {}
    if state.positions[1][0] == n-1:
        return Outcome.WIN_P1, TerminalReason.GOAL_REACHED, {}
    if state.ply >= state.config.max_plies:
        return Outcome.DRAW, TerminalReason.MAX_PLIES_REACHED, {}
    actions = dict(reference_movements(state, p))
    if state.walls_remaining[p]:
        _, walls = _graph(n, state.h_walls, state.v_walls)
        for action, edge in walls.items():
            if all(reference_distance(state, player, removed=edge) is not None for player in (0, 1)):
                actions[action] = None
    if not actions:
        return (Outcome.WIN_P1 if p == 0 else Outcome.WIN_P0), TerminalReason.NO_LEGAL_ACTIONS, {}
    return Outcome.ONGOING, TerminalReason.NONE, actions


def reference_advance(state: ReferencePosition, action: Action, landing: Coord | None) -> ReferencePosition:
    p = state.current_player
    positions = list(state.positions)
    inventories = list(state.walls_remaining)
    h, v = state.h_walls, state.v_walls
    if action.kind == ActionType.MOVE:
        assert landing is not None
        positions[p] = landing
    else:
        inventories[p] -= 1
        if action.kind == ActionType.WALL_H:
            h |= 1 << (action.row * state.board_size + action.col)
        else:
            v |= 1 << (action.row * (state.board_size - 1) + action.col)
    return replace(state, positions=tuple(positions), walls_remaining=tuple(inventories),
                   h_walls=h, v_walls=v, ply=state.ply+1, current_player=1-p)


def naive_exact_solve(state: GameState, *, max_nodes: int = 200_000) -> tuple[ExactOutcome, int]:
    """Unpruned and uncached minimax using independent graph transitions."""
    nodes = 0

    def dfs(cur: ReferencePosition) -> int | None:
        nonlocal nodes
        nodes += 1
        if nodes > max_nodes:
            return None
        outcome, _, actions = reference_rules(cur)
        if outcome == Outcome.DRAW:
            return 0
        if outcome.is_terminal:
            return 1 if outcome.winner == cur.current_player else -1
        best = -2
        for action, landing in actions.items():
            child_value = dfs(reference_advance(cur, action, landing))
            if child_value is None:
                return None
            best = max(best, -child_value)
        return best

    value = dfs(ReferencePosition.from_state(state))
    return ({None: ExactOutcome.UNKNOWN, 1: ExactOutcome.EXACT_WIN,
             -1: ExactOutcome.EXACT_LOSS, 0: ExactOutcome.EXACT_DRAW}[value], nodes)
