"""Global application configuration, directory layout, and persisted user settings."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class WorkspacePaths:
    """Runtime directories created inside the project workspace."""

    root: Path = field(default_factory=lambda: PROJECT_ROOT)

    @property
    def checkpoints_dir(self) -> Path:
        return self.root / "checkpoints"

    @property
    def replays_dir(self) -> Path:
        return self.root / "replays"

    @property
    def exports_dir(self) -> Path:
        return self.root / "exports"

    @property
    def logs_dir(self) -> Path:
        return self.root / "logs"

    @property
    def solved_db_dir(self) -> Path:
        return self.root / "solved_db"

    @property
    def settings_file(self) -> Path:
        return self.root / "data" / "settings.json"

    def ensure_dirs(self) -> None:
        for path in (
            self.checkpoints_dir,
            self.replays_dir,
            self.exports_dir,
            self.logs_dir,
            self.solved_db_dir,
            self.settings_file.parent,
        ):
            path.mkdir(parents=True, exist_ok=True)


@dataclass
class AppSettings:
    """User-configurable persistent application settings."""

    default_board_size: int = 7
    default_walls_per_player: int = 8
    default_max_plies: int = 200
    preferred_device: str = "auto"  # "auto", "cuda", "cpu"
    show_shortest_paths: bool = False
    show_coordinates: bool = True
    show_analysis_panel: bool = True
    animation_speed: float = 1.0  # 0.5 (slow) .. 2.0 (fast)
    sound_enabled: bool = False
    window_width: int = 1440
    window_height: int = 900
    ai_move_delay_ms: int = 180
    default_checkpoint: str = ""
    solved_db_path: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AppSettings:
        valid_keys = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid_keys}
        return cls(**filtered)

    def save(self, paths: WorkspacePaths | None = None) -> Path:
        wp = paths or WorkspacePaths()
        wp.ensure_dirs()
        target = wp.settings_file
        target.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, paths: WorkspacePaths | None = None) -> AppSettings:
        wp = paths or WorkspacePaths()
        target = wp.settings_file
        if not target.exists():
            return cls()
        try:
            data = json.loads(target.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return cls.from_dict(data)
        except (OSError, json.JSONDecodeError, TypeError):
            pass
        return cls()


DEFAULT_PATHS = WorkspacePaths()
