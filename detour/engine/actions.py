"""Canonical action indexing shared by engine, agents, neural networks, and solver."""

from __future__ import annotations

from functools import lru_cache

from detour.engine.types import Action, ActionType, Direction


class ActionCodec:
    """Bijective mapping between Action objects and dense integer indices [0, A - 1].

    Layout for board size N:
      0..3:                          MOVE (UP, DOWN, LEFT, RIGHT)
      4 .. 4 + (N-1)*N - 1:          WALL_H(r, c) -> 4 + r * N + c
      4 + (N-1)*N .. 4 + 2*(N-1)*N - 1: WALL_V(r, c) -> 4 + (N-1)*N + r * (N-1) + c
    """

    def __init__(self, board_size: int) -> None:
        if board_size < 2:
            raise ValueError(f"board_size must be >= 2, got {board_size}")
        self.board_size = board_size
        self.num_h_walls = (board_size - 1) * board_size
        self.num_v_walls = board_size * (board_size - 1)
        self.h_offset = 4
        self.v_offset = 4 + self.num_h_walls
        self.action_space_size = 4 + self.num_h_walls + self.num_v_walls

        # Pre-allocate every Action object for O(1) decode with zero allocations
        actions: list[Action] = [
            Action.move(Direction.UP),
            Action.move(Direction.DOWN),
            Action.move(Direction.LEFT),
            Action.move(Direction.RIGHT),
        ]
        for r in range(board_size - 1):
            for c in range(board_size):
                actions.append(Action.wall_h(r, c))
        for r in range(board_size):
            for c in range(board_size - 1):
                actions.append(Action.wall_v(r, c))
        self._index_to_action: tuple[Action, ...] = tuple(actions)

    def encode(self, action: Action) -> int:
        n = self.board_size
        if action.kind is ActionType.MOVE:
            if action.direction is None:
                raise ValueError("MOVE action missing direction")
            return int(action.direction)
        if action.kind is ActionType.WALL_H:
            r, c = action.row, action.col
            if not (0 <= r < n - 1 and 0 <= c < n):
                raise ValueError(f"WALL_H out of bounds for N={n}: ({r}, {c})")
            return self.h_offset + r * n + c
        if action.kind is ActionType.WALL_V:
            r, c = action.row, action.col
            if not (0 <= r < n and 0 <= c < n - 1):
                raise ValueError(f"WALL_V out of bounds for N={n}: ({r}, {c})")
            return self.v_offset + r * (n - 1) + c
        raise ValueError(f"Unsupported action kind: {action.kind}")

    def decode(self, index: int) -> Action:
        if not (0 <= index < self.action_space_size):
            raise IndexError(
                f"Action index {index} out of range [0, {self.action_space_size})"
            )
        return self._index_to_action[index]

    def all_actions(self) -> tuple[Action, ...]:
        return self._index_to_action


@lru_cache(maxsize=32)
def get_action_codec(board_size: int) -> ActionCodec:
    """Return cached ActionCodec instance for a given board size."""
    return ActionCodec(board_size)
