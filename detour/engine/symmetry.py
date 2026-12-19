"""Exact D2 dihedral symmetry transformations for Detour states and actions.

All 4 elements of D2 are involutions (self-inverse):
  - IDENTITY (0)
  - FLIP_H (1): horizontal reflection (r, c) -> (r, N-1-c)
  - FLIP_V_SWAP (2): vertical reflection (r, c) -> (N-1-r, c) + player swap (P0 <-> P1)
  - ROT180_SWAP (3): 180-degree rotation (r, c) -> (N-1-r, N-1-c) + player swap (P0 <-> P1)

Every transformation preserves rule legality, shortest-path distances, remaining
ply horizon, and exact game-theoretic value from the active player's perspective.
"""

from __future__ import annotations

from enum import IntEnum
from functools import lru_cache

from detour.engine.actions import get_action_codec
from detour.engine.state import GameState
from detour.engine.types import Action, ActionType, Direction


class Symmetry(IntEnum):
    IDENTITY = 0
    FLIP_H = 1
    FLIP_V_SWAP = 2
    ROT180_SWAP = 3

    @property
    def inverse(self) -> Symmetry:
        # Every element in D2 (Klein four-group) is self-inverse.
        return self


ALL_SYMMETRIES: tuple[Symmetry, ...] = (
    Symmetry.IDENTITY,
    Symmetry.FLIP_H,
    Symmetry.FLIP_V_SWAP,
    Symmetry.ROT180_SWAP,
)


def transform_coord(r: int, c: int, n: int, sym: Symmetry) -> tuple[int, int]:
    if sym is Symmetry.IDENTITY:
        return (r, c)
    if sym is Symmetry.FLIP_H:
        return (r, n - 1 - c)
    if sym is Symmetry.FLIP_V_SWAP:
        return (n - 1 - r, c)
    return (n - 1 - r, n - 1 - c)


def transform_action(action: Action, n: int, sym: Symmetry) -> Action:
    if sym is Symmetry.IDENTITY:
        return action
    if action.kind is ActionType.MOVE:
        assert action.direction is not None
        d = action.direction
        if sym is Symmetry.FLIP_H:
            if d is Direction.LEFT:
                return Action.move(Direction.RIGHT)
            if d is Direction.RIGHT:
                return Action.move(Direction.LEFT)
            return action
        if sym is Symmetry.FLIP_V_SWAP:
            if d is Direction.UP:
                return Action.move(Direction.DOWN)
            if d is Direction.DOWN:
                return Action.move(Direction.UP)
            return action
        # ROT180_SWAP
        mapping = {
            Direction.UP: Direction.DOWN,
            Direction.DOWN: Direction.UP,
            Direction.LEFT: Direction.RIGHT,
            Direction.RIGHT: Direction.LEFT,
        }
        return Action.move(mapping[d])

    if action.kind is ActionType.WALL_H:
        r, c = action.row, action.col
        if sym is Symmetry.FLIP_H:
            return Action.wall_h(r, n - 1 - c)
        if sym is Symmetry.FLIP_V_SWAP:
            return Action.wall_h(n - 2 - r, c)
        return Action.wall_h(n - 2 - r, n - 1 - c)

    # WALL_V
    r, c = action.row, action.col
    if sym is Symmetry.FLIP_H:
        return Action.wall_v(r, n - 2 - c)
    if sym is Symmetry.FLIP_V_SWAP:
        return Action.wall_v(n - 1 - r, c)
    return Action.wall_v(n - 1 - r, n - 2 - c)


@lru_cache(maxsize=128)
def action_index_permutation(board_size: int, sym: Symmetry) -> tuple[int, ...]:
    """Return tuple perm where perm[old_idx] == new_idx under symmetry sym."""
    codec = get_action_codec(board_size)
    return tuple(
        codec.encode(transform_action(codec.decode(i), board_size, sym))
        for i in range(codec.action_space_size)
    )


def transform_action_index(index: int, board_size: int, sym: Symmetry) -> int:
    return action_index_permutation(board_size, sym)[index]


def _transform_h_walls(h_walls: int, n: int, sym: Symmetry) -> int:
    if sym is Symmetry.IDENTITY or h_walls == 0:
        return h_walls
    out = 0
    rem = h_walls
    while rem:
        lsb = rem & -rem
        idx = lsb.bit_length() - 1
        r, c = divmod(idx, n)
        if sym is Symmetry.FLIP_H:
            nr, nc = r, n - 1 - c
        elif sym is Symmetry.FLIP_V_SWAP:
            nr, nc = n - 2 - r, c
        else:
            nr, nc = n - 2 - r, n - 1 - c
        out |= 1 << (nr * n + nc)
        rem ^= lsb
    return out


def _transform_v_walls(v_walls: int, n: int, sym: Symmetry) -> int:
    if sym is Symmetry.IDENTITY or v_walls == 0:
        return v_walls
    w = n - 1
    out = 0
    rem = v_walls
    while rem:
        lsb = rem & -rem
        idx = lsb.bit_length() - 1
        r, c = divmod(idx, w)
        if sym is Symmetry.FLIP_H:
            nr, nc = r, n - 2 - c
        elif sym is Symmetry.FLIP_V_SWAP:
            nr, nc = n - 1 - r, c
        else:
            nr, nc = n - 1 - r, n - 2 - c
        out |= 1 << (nr * w + nc)
        rem ^= lsb
    return out


def transform_state(state: GameState, sym: Symmetry) -> GameState:
    """Apply an exact D2 symmetry transformation to a GameState."""
    if sym is Symmetry.IDENTITY:
        return state
    n = state.config.board_size
    new_h = _transform_h_walls(state.h_walls, n, sym)
    new_v = _transform_v_walls(state.v_walls, n, sym)

    p0 = transform_coord(state.positions[0][0], state.positions[0][1], n, sym)
    p1 = transform_coord(state.positions[1][0], state.positions[1][1], n, sym)

    if sym is Symmetry.FLIP_H:
        positions = (p0, p1)
        walls_rem = state.walls_remaining
        cur_player = state.current_player
    else:
        # Vertical flip swaps goal rows 0 <-> N-1, hence swaps P0 <-> P1
        positions = (p1, p0)
        walls_rem = (state.walls_remaining[1], state.walls_remaining[0])
        cur_player = 1 - state.current_player

    return GameState(
        config=state.config,
        positions=positions,
        walls_remaining=walls_rem,
        h_walls=new_h,
        v_walls=new_v,
        current_player=cur_player,
        ply=state.ply,
    )


def canonical_board_key(
    state: GameState,
    *,
    include_horizon: bool = True,
) -> tuple[tuple[int, ...], Symmetry]:
    """Compute a canonical D2-invariant integer tuple key and the symmetry that achieves it.

    Returns (best_key, best_sym) such that transform_state(state, best_sym) has key best_key.
    Because every symmetry in D2 is self-inverse, transforming an action from the canonical
    state back to the original state also uses best_sym.
    """
    n = state.config.board_size
    rem_plies = state.remaining_plies
    p0_r, p0_c = state.positions[0]
    p1_r, p1_c = state.positions[1]
    w0, w1 = state.walls_remaining
    cp = state.current_player

    best_key: tuple[int, ...] | None = None
    best_sym = Symmetry.IDENTITY

    for sym in ALL_SYMMETRIES:
        tp0_r, tp0_c = transform_coord(p0_r, p0_c, n, sym)
        tp1_r, tp1_c = transform_coord(p1_r, p1_c, n, sym)
        th = _transform_h_walls(state.h_walls, n, sym)
        tv = _transform_v_walls(state.v_walls, n, sym)
        if sym is Symmetry.IDENTITY or sym is Symmetry.FLIP_H:
            key_base = (tp0_r, tp0_c, tp1_r, tp1_c, w0, w1, cp, th, tv)
        else:
            key_base = (tp1_r, tp1_c, tp0_r, tp0_c, w1, w0, 1 - cp, th, tv)
        key = (n, state.config.walls_per_player, state.config.max_plies, state.config.starting_player) + key_base + ((rem_plies,) if include_horizon else ())
        if best_key is None or key < best_key:
            best_key = key
            best_sym = sym

    assert best_key is not None
    return best_key, best_sym
