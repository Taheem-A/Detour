"""Replay recording, playback, and JSON persistence for Detour matches."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from detour.engine.state import GameState
from detour.engine.types import Action, ActionType, GameConfig, Outcome, TerminalReason


@dataclass
class MoveRecord:
    """Single recorded ply within a replay."""

    ply: int
    player: int
    action: Action
    decision_time_s: float = 0.0
    value_estimate: float | None = None
    proof_status: str = ""
    notes: str = ""
    landing: tuple[int, int] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ply": self.ply,
            "player": self.player,
            "action": self.action.to_notation(),
            "landing": list(self.landing) if self.landing is not None else None,
            "decision_time_s": round(self.decision_time_s, 6),
            "value_estimate": self.value_estimate,
            "proof_status": self.proof_status,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MoveRecord:
        return cls(
            ply=int(data["ply"]),
            player=int(data["player"]),
            action=Action.from_notation(str(data["action"])),
            decision_time_s=float(data.get("decision_time_s", 0.0)),
            value_estimate=data.get("value_estimate"),
            proof_status=str(data.get("proof_status", "")),
            notes=str(data.get("notes", "")),
            landing=tuple(data["landing"]) if data.get("landing") is not None else None,
        )


@dataclass
class ReplayRecord:
    """Complete deterministic match replay supporting full reconstruction and stepping."""

    config: GameConfig
    player_names: tuple[str, str] = ("Player 0", "Player 1")
    moves: list[MoveRecord] = field(default_factory=list)
    initial_state_dict: dict[str, Any] | None = None
    outcome: Outcome = Outcome.ONGOING
    terminal_reason: TerminalReason = TerminalReason.NONE
    seed: int | None = None
    created_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    metadata: dict[str, Any] = field(default_factory=dict)

    def initial_state(self) -> GameState:
        if self.initial_state_dict is not None:
            state = GameState.from_dict(self.initial_state_dict)
            if state.config != self.config:
                raise ValueError("Replay initial-state configuration does not match replay configuration.")
            return state
        return GameState.initial(self.config)

    def record_move(
        self,
        player: int,
        action: Action,
        resulting_state: GameState,
        *,
        decision_time_s: float = 0.0,
        value_estimate: float | None = None,
        proof_status: str = "",
        notes: str = "",
    ) -> None:
        self.moves.append(
            MoveRecord(
                ply=resulting_state.ply,
                player=player,
                action=action,
                decision_time_s=decision_time_s,
                value_estimate=value_estimate,
                proof_status=proof_status,
                notes=notes,
                landing=resulting_state.positions[player] if action.kind is ActionType.MOVE else None,
            )
        )
        self.outcome = resulting_state.outcome
        self.terminal_reason = resulting_state.terminal_reason

    def reconstruct_states(self, *, validate: bool = True) -> list[GameState]:
        """Reconstruct every GameState from ply 0 through the final move."""
        state = self.initial_state()
        states = [state]
        for move in self.moves:
            if validate and move.player != state.current_player:
                raise ValueError(
                    f"Replay player mismatch at ply {move.ply}: "
                    f"recorded P{move.player}, expected P{state.current_player}"
                )
            state = state.apply_action(move.action, validate=validate)
            if validate and move.landing != (
                state.positions[move.player] if move.action.kind is ActionType.MOVE else None
            ):
                raise ValueError(f"Replay landing mismatch at ply {move.ply}.")
            if validate and move.ply != state.ply:
                raise ValueError(f"Replay ply mismatch: recorded {move.ply}, expected {state.ply}")
            states.append(state)
        if validate and (state.outcome != self.outcome or state.terminal_reason != self.terminal_reason):
            raise ValueError("Replay outcome or terminal reason does not match reconstructed state.")
        return states

    def state_at(self, step: int) -> GameState:
        """Return GameState after executing `step` moves (0 <= step <= len(moves))."""
        if not (0 <= step <= len(self.moves)):
            raise IndexError(f"Step {step} out of range [0, {len(self.moves)}]")
        state = self.initial_state()
        for move in self.moves[:step]:
            if move.player != state.current_player or move.ply != state.ply + 1:
                raise ValueError("Replay move metadata does not match reconstructed state.")
            state = state.apply_action(move.action, validate=True)
            if move.landing != (state.positions[move.player] if move.action.kind is ActionType.MOVE else None):
                raise ValueError(f"Replay landing mismatch at ply {move.ply}.")
        return state

    def to_dict(self) -> dict[str, Any]:
        return {
            "format_version": 2,
            "config": self.config.to_dict(),
            "player_names": [self.player_names[0], self.player_names[1]],
            "initial_state": self.initial_state_dict,
            "moves": [m.to_dict() for m in self.moves],
            "outcome": self.outcome.name,
            "terminal_reason": self.terminal_reason.value,
            "seed": self.seed,
            "created_utc": self.created_utc,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ReplayRecord:
        if data.get("format_version") != 2:
            raise ValueError("Incompatible replay format: movement v2 requires format 2; open legacy replays using the original checkout.")
        cfg = GameConfig.from_dict(data["config"])
        names_raw = data.get("player_names", ["Player 0", "Player 1"])
        names = (str(names_raw[0]), str(names_raw[1]))
        moves = [MoveRecord.from_dict(m) for m in data.get("moves", [])]
        return cls(
            config=cfg,
            player_names=names,
            moves=moves,
            initial_state_dict=data.get("initial_state"),
            outcome=Outcome[data.get("outcome", "ONGOING")],
            terminal_reason=TerminalReason(data.get("terminal_reason", "NONE")),
            seed=data.get("seed"),
            created_utc=str(data.get("created_utc", "")),
            metadata=dict(data.get("metadata", {})),
        )

    def to_json(self, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_json(cls, payload: str) -> ReplayRecord:
        replay = cls.from_dict(json.loads(payload))
        replay.reconstruct_states()
        return replay

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.to_json(indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> ReplayRecord:
        return cls.from_json(Path(path).read_text(encoding="utf-8"))
