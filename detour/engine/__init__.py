"""Standalone, deterministic, headless Detour game engine (stdlib only)."""

from detour.engine.actions import ActionCodec, get_action_codec
from detour.engine.replay import MoveRecord, ReplayRecord
from detour.engine.state import BoardGeometry, GameState, get_geometry
from detour.engine.symmetry import (
    ALL_SYMMETRIES,
    Symmetry,
    action_index_permutation,
    canonical_board_key,
    transform_action,
    transform_action_index,
    transform_coord,
    transform_state,
)
from detour.engine.types import (
    Action,
    ActionType,
    Direction,
    GameConfig,
    Outcome,
    TerminalReason,
)

__all__ = [
    "ALL_SYMMETRIES",
    "Action",
    "ActionCodec",
    "ActionType",
    "BoardGeometry",
    "Direction",
    "GameConfig",
    "GameState",
    "MoveRecord",
    "Outcome",
    "ReplayRecord",
    "Symmetry",
    "TerminalReason",
    "action_index_permutation",
    "canonical_board_key",
    "get_action_codec",
    "get_geometry",
    "transform_action",
    "transform_action_index",
    "transform_coord",
    "transform_state",
]
