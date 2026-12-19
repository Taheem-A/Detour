"""Core immutable value types for the Detour game engine (stdlib only)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, IntEnum
from typing import Any


MOVEMENT_RULESET_VERSION = 2
ACTION_SCHEMA_VERSION = 2
MOVE_ACTION_COUNT = 8


def require_movement_v2(data: dict[str, Any], artifact: str) -> None:
    """Reject artifacts whose movement semantics or policy indices are incompatible."""
    if (data.get("movement_ruleset_version"), data.get("action_schema_version")) != (
        MOVEMENT_RULESET_VERSION, ACTION_SCHEMA_VERSION
    ):
        raise ValueError(
            f"Incompatible {artifact}: movement ruleset and action schema v2 are required. "
            "Use the original no-jump checkout to open legacy artifacts or create a fresh v2 artifact."
        )


class Direction(IntEnum):
    """Movement directions matching canonical action indices 0..7."""

    UP = 0
    DOWN = 1
    LEFT = 2
    RIGHT = 3
    UP_LEFT = 4
    UP_RIGHT = 5
    DOWN_LEFT = 6
    DOWN_RIGHT = 7

    @property
    def delta(self) -> tuple[int, int]:
        return ((-1, 0), (1, 0), (0, -1), (0, 1),
                (-1, -1), (-1, 1), (1, -1), (1, 1))[int(self)]

    @property
    def symbol(self) -> str:
        return ("U", "D", "L", "R", "UL", "UR", "DL", "DR")[int(self)]


CARDINAL_DIRECTIONS = (Direction.UP, Direction.DOWN, Direction.LEFT, Direction.RIGHT)
DIRECTION_BY_DELTA = {direction.delta: direction for direction in Direction}


class ActionType(Enum):
    """Kind of turn action in Detour."""

    MOVE = "MOVE"
    WALL_H = "WALL_H"
    WALL_V = "WALL_V"


class Outcome(IntEnum):
    """Terminal or ongoing status of a game state."""

    ONGOING = 0
    WIN_P0 = 1
    WIN_P1 = 2
    DRAW = 3

    @property
    def is_terminal(self) -> bool:
        return self is not Outcome.ONGOING

    @property
    def winner(self) -> int | None:
        if self is Outcome.WIN_P0:
            return 0
        if self is Outcome.WIN_P1:
            return 1
        return None


class TerminalReason(Enum):
    """Explicit explanation for why a game terminated."""

    NONE = "NONE"
    GOAL_REACHED = "GOAL_REACHED"
    MAX_PLIES_REACHED = "MAX_PLIES_REACHED"
    NO_LEGAL_ACTIONS = "NO_LEGAL_ACTIONS"


@dataclass(frozen=True, slots=True)
class GameConfig:
    """Authoritative configuration for a Detour match."""

    board_size: int = 7
    walls_per_player: int = 8
    max_plies: int = 200
    starting_player: int = 0
    movement_ruleset_version: int = MOVEMENT_RULESET_VERSION
    action_schema_version: int = ACTION_SCHEMA_VERSION

    def __post_init__(self) -> None:
        require_movement_v2(self.to_dict(), "game configuration")
        if self.board_size < 2:
            raise ValueError(f"board_size must be >= 2, got {self.board_size}")
        if self.walls_per_player < 0:
            raise ValueError(
                f"walls_per_player must be >= 0, got {self.walls_per_player}"
            )
        if self.max_plies < 1:
            raise ValueError(f"max_plies must be >= 1, got {self.max_plies}")
        if self.starting_player not in (0, 1):
            raise ValueError(
                f"starting_player must be 0 or 1, got {self.starting_player}"
            )

    @property
    def action_space_size(self) -> int:
        n = self.board_size
        return MOVE_ACTION_COUNT + 2 * n * (n - 1)

    def start_position(self, player: int) -> tuple[int, int]:
        """Deterministic starting coordinate for each player.

        - Odd N: both players start in exact center column N // 2.
        - Even N: P0 starts at (N - 1, (N - 1) // 2) and P1 at (0, N // 2),
          giving exact 180-degree rotational symmetry and avoiding initial collision on 2x2.
        """
        n = self.board_size
        if player == 0:
            return (n - 1, (n - 1) // 2)
        if player == 1:
            return (0, n // 2)
        raise ValueError(f"Invalid player: {player}")

    def goal_row(self, player: int) -> int:
        if player == 0:
            return 0
        if player == 1:
            return self.board_size - 1
        raise ValueError(f"Invalid player: {player}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "board_size": self.board_size,
            "walls_per_player": self.walls_per_player,
            "max_plies": self.max_plies,
            "starting_player": self.starting_player,
            "movement_ruleset_version": self.movement_ruleset_version,
            "action_schema_version": self.action_schema_version,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GameConfig:
        require_movement_v2(data, "game configuration")
        return cls(
            board_size=int(data["board_size"]),
            walls_per_player=int(data["walls_per_player"]),
            max_plies=int(data["max_plies"]),
            starting_player=int(data.get("starting_player", 0)),
        )


@dataclass(frozen=True, slots=True)
class Action:
    """Single legal or candidate player turn action."""

    kind: ActionType
    direction: Direction | None = None
    row: int = 0
    col: int = 0

    @classmethod
    def move(cls, direction: Direction) -> Action:
        return cls(kind=ActionType.MOVE, direction=direction)

    @classmethod
    def wall_h(cls, row: int, col: int) -> Action:
        return cls(kind=ActionType.WALL_H, row=row, col=col)

    @classmethod
    def wall_v(cls, row: int, col: int) -> Action:
        return cls(kind=ActionType.WALL_V, row=row, col=col)

    def to_notation(self) -> str:
        """Compact human-readable algebraic notation (e.g. 'M:U', 'H:2,3', 'V:1,4')."""
        if self.kind is ActionType.MOVE:
            assert self.direction is not None
            return f"M:{self.direction.symbol}"
        if self.kind is ActionType.WALL_H:
            return f"H:{self.row},{self.col}"
        return f"V:{self.row},{self.col}"

    @classmethod
    def from_notation(cls, text: str) -> Action:
        text = text.strip().upper()
        if text.startswith("M:"):
            sym = text[2:]
            mapping = {direction.symbol: direction for direction in Direction}
            if sym not in mapping:
                raise ValueError(f"Unknown move direction in notation: {text!r}")
            return cls.move(mapping[sym])
        if text.startswith("H:") or text.startswith("V:"):
            parts = text[2:].split(",")
            if len(parts) != 2:
                raise ValueError(f"Invalid wall notation: {text!r}")
            r, c = int(parts[0]), int(parts[1])
            return cls.wall_h(r, c) if text[0] == "H" else cls.wall_v(r, c)
        raise ValueError(f"Unrecognized action notation: {text!r}")

    def to_dict(self) -> dict[str, Any]:
        if self.kind is ActionType.MOVE:
            assert self.direction is not None
            return {"kind": "MOVE", "direction": self.direction.name}
        return {"kind": self.kind.value, "row": self.row, "col": self.col}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Action:
        kind = ActionType(data["kind"])
        if kind is ActionType.MOVE:
            return cls.move(Direction[data["direction"]])
        if kind is ActionType.WALL_H:
            return cls.wall_h(int(data["row"]), int(data["col"]))
        return cls.wall_v(int(data["row"]), int(data["col"]))
