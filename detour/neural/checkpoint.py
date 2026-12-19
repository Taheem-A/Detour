"""Checkpoint creation, loading, resumption, and metadata inspection for DetourResNet."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from detour.engine import GameConfig
from detour.engine.types import MOVEMENT_RULESET_VERSION, ACTION_SCHEMA_VERSION, require_movement_v2
from detour.neural.network import DetourResNet, NetworkConfig, resolve_torch_device


@dataclass
class CheckpointMetadata:
    """Structured metadata stored alongside model & optimizer weights."""

    network_config: NetworkConfig
    game_config: GameConfig
    iteration: int = 0
    total_games: int = 0
    total_train_steps: int = 0
    is_trained: bool = False
    best_eval_win_rate: float = 0.0
    seed: int = 42
    created_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    metrics_history: list[dict[str, Any]] = field(default_factory=list)
    notes: str = ""
    replay_generation: str | None = None
    training_config: dict[str, Any] | None = None
    initialization: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.network_config.board_size != self.game_config.board_size:
            raise ValueError("Checkpoint network and game board sizes disagree.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "movement_ruleset_version": MOVEMENT_RULESET_VERSION,
            "action_schema_version": ACTION_SCHEMA_VERSION,
            "network_config": self.network_config.to_dict(),
            "game_config": self.game_config.to_dict(),
            "iteration": self.iteration,
            "total_games": self.total_games,
            "total_train_steps": self.total_train_steps,
            "is_trained": self.is_trained,
            "best_eval_win_rate": self.best_eval_win_rate,
            "seed": self.seed,
            "created_utc": self.created_utc,
            "metrics_history": self.metrics_history,
            "notes": self.notes,
            "replay_generation": self.replay_generation,
            "training_config": self.training_config,
            "initialization": self.initialization,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CheckpointMetadata:
        require_movement_v2(data, "checkpoint metadata")
        return cls(
            network_config=NetworkConfig.from_dict(data["network_config"]),
            game_config=GameConfig.from_dict(data["game_config"]),
            iteration=int(data.get("iteration", 0)),
            total_games=int(data.get("total_games", 0)),
            total_train_steps=int(data.get("total_train_steps", 0)),
            is_trained=bool(data.get("is_trained", False)),
            best_eval_win_rate=float(data.get("best_eval_win_rate", 0.0)),
            seed=int(data.get("seed", 42)),
            created_utc=str(data.get("created_utc", "")),
            metrics_history=list(data.get("metrics_history", [])),
            notes=str(data.get("notes", "")),
            replay_generation=data.get("replay_generation"),
            training_config=data.get("training_config"),
            initialization=data.get("initialization"),
        )


def save_checkpoint(
    path: str | Path,
    model: DetourResNet,
    metadata: CheckpointMetadata,
    *,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any | None = None,
    scaler: Any | None = None,
) -> Path:
    """Save a complete resumable checkpoint safely via atomic temp-file replacement."""
    if model.config != metadata.network_config or metadata.game_config.board_size != model.config.board_size:
        raise ValueError("Checkpoint model and metadata configurations disagree.")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "format_version": 3,
        "metadata": metadata.to_dict(),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
    }
    tmp_path = target.with_suffix(target.suffix + ".tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(target)
    return target


def load_checkpoint(
    path: str | Path,
    *,
    device: str | torch.device = "auto",
) -> tuple[DetourResNet, CheckpointMetadata, dict[str, Any]]:
    """Load model weights, metadata, and raw payload (including optimizer state)."""
    dev = (
        device
        if isinstance(device, torch.device)
        else resolve_torch_device(device)
    )
    payload = torch.load(Path(path), map_location=dev, weights_only=True)
    if payload.get("format_version") != 3:
        raise ValueError("Incompatible checkpoint: movement v2 requires format 3. Use the original no-jump checkout or train a fresh checkpoint.")
    meta = CheckpointMetadata.from_dict(payload["metadata"])
    model = DetourResNet(meta.network_config).to(dev)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model, meta, payload


def inspect_checkpoint(path: str | Path) -> CheckpointMetadata:
    """Read checkpoint metadata on CPU without initializing CUDA."""
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    if payload.get("format_version") != 3:
        raise ValueError("Incompatible checkpoint: movement v2 requires format 3. Use the original no-jump checkout or train a fresh checkpoint.")
    return CheckpointMetadata.from_dict(payload["metadata"])


def list_checkpoints(checkpoints_dir: str | Path) -> list[tuple[Path, CheckpointMetadata]]:
    """Discover all valid .pt checkpoints under `checkpoints_dir`, newest first."""
    root = Path(checkpoints_dir)
    if not root.exists():
        return []
    found: list[tuple[Path, CheckpointMetadata]] = []
    for p in sorted(root.rglob("*.pt"), key=lambda x: x.stat().st_mtime, reverse=True):
        try:
            meta = inspect_checkpoint(p)
            found.append((p, meta))
        except Exception:
            continue
    return found
