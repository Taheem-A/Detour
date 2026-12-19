"""Configurable self-play reinforcement learning training profiles."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

from detour.engine import GameConfig
from detour.engine.types import MOVEMENT_RULESET_VERSION, ACTION_SCHEMA_VERSION, require_movement_v2
from detour.neural.network import NetworkConfig


@dataclass
class TrainingConfig:
    """Full reproducible configuration for an AlphaZero-style Detour RL training run."""

    profile_name: str = "short_experiment"
    board_size: int = 7
    walls_per_player: int = 8
    max_plies: int = 200
    architecture_preset: str = "compact"
    iterations: int = 10
    games_per_iteration: int = 24
    mcts_simulations: int = 64
    c_puct: float = 1.5
    dirichlet_alpha: float = 0.3
    dirichlet_epsilon: float = 0.25
    temp_threshold_ply: int = 14
    self_play_batch_games: int = 8
    self_play_workers: int = 1  # >1 uses Windows-safe CPU spawn multiprocessing
    replay_buffer_capacity: int = 50_000
    batch_size: int = 128
    train_steps_per_iteration: int = 40
    learning_rate: float = 1e-3
    min_learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    value_loss_weight: float = 1.0
    policy_loss_weight: float = 1.0
    expert_policy_weight: float = 1.0
    expert_value_weight: float = 1.0
    learning_rate_schedule: str = "cosine"
    schedule_iterations: int | None = None
    expert_dataset: str | None = None
    expert_dataset_sha256: str | None = None
    historical_checkpoint: str | None = None
    historical_fingerprints: dict[str, str] | None = None
    exact_dataset: str | None = None
    exact_dataset_sha256: str | None = None
    replay_proportions: dict[str, float] | None = None
    diagnostic_interval: int = 0
    grad_clip_norm: float = 2.0
    use_amp: bool = True
    augment_symmetry: bool = True
    eval_interval: int = 2
    eval_games: int = 6
    eval_simulations: int = 40
    eval_opponent: str = "v0_random"  # "v0_random" or "v1_heuristic"
    root_noise_mode: str = "uniform_actions"
    tactical_search: bool = False  # False preserves the original lockstep method
    opponent_pool: dict[str, float] | None = None
    opponent_fingerprints: dict[str, str] | None = None
    mixed_opening_plies: int = 4
    mixed_depth: int = 2
    mixed_opponent_nodes: int = 500
    archive_interval: int = 1
    device: str = "auto"
    seed: int = 42
    run_name: str = "detour_run"
    movement_ruleset_version: int = MOVEMENT_RULESET_VERSION
    action_schema_version: int = ACTION_SCHEMA_VERSION

    def __post_init__(self) -> None:
        require_movement_v2(self.to_dict(), "training configuration")

    def validate_optimization(self) -> None:
        if not (math.isfinite(self.learning_rate) and math.isfinite(self.min_learning_rate)
                and 0 <= self.min_learning_rate <= self.learning_rate and self.learning_rate > 0):
            raise ValueError("Learning rates must satisfy 0 <= minimum <= initial and initial > 0.")
        if self.learning_rate_schedule not in ("cosine", "constant"):
            raise ValueError("Unsupported learning-rate schedule.")
        if self.schedule_iterations is not None and self.schedule_iterations < 1:
            raise ValueError("Schedule iterations must be positive.")
        for name in ("policy_loss_weight", "value_loss_weight", "expert_policy_weight",
                     "expert_value_weight", "weight_decay", "grad_clip_norm"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative.")
        if self.policy_loss_weight + self.value_loss_weight == 0 or self.grad_clip_norm == 0:
            raise ValueError("At least one loss and a positive gradient clipping threshold are required.")
        if self.diagnostic_interval < 0 or (self.diagnostic_interval and not self.expert_dataset):
            raise ValueError("Diagnostics require an expert dataset and a nonnegative interval.")

    def make_game_config(self) -> GameConfig:
        return GameConfig(
            board_size=self.board_size,
            walls_per_player=self.walls_per_player,
            max_plies=self.max_plies,
            movement_ruleset_version=self.movement_ruleset_version,
            action_schema_version=self.action_schema_version,
        )

    def make_network_config(self) -> NetworkConfig:
        return NetworkConfig.from_preset(
            self.architecture_preset, board_size=self.board_size
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TrainingConfig:
        require_movement_v2(data, "training configuration")
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in data.items() if k in valid})


def get_training_profile(name: str, *, board_size: int | None = None) -> TrainingConfig:
    """Return a named training preset tuned for local RTX 5070 Ti + 24-thread CPU hardware."""
    key = name.lower().strip()
    if key.startswith("guided_"):
        base = {"guided_smoke": "smoke_test", "guided_short": "short_experiment",
                "guided_medium": "extended", "guided_overnight": "overnight"}.get(key)
        if base is not None:
            cfg = get_training_profile(base, board_size=board_size)
            cfg.profile_name = cfg.run_name = key
            cfg.opponent_pool = {"self": 0.5, "v1": 0.25, "v2": 0.25}
            cfg.tactical_search = True
            cfg.root_noise_mode = "action_type"
            cfg.eval_interval = 0  # held-out gauntlet and champion selection are separate
            cfg.architecture_preset = "compact"
            cfg.archive_interval = 10
            # The mixed generator uses per-game search; keep the first curriculum
            # deliberately bounded until it is benchmarked at larger scale.
            if key != "guided_smoke":
                cfg.games_per_iteration = 8
                cfg.mcts_simulations = 48
                cfg.train_steps_per_iteration = 30
                cfg.replay_buffer_capacity = 30_000
                cfg.batch_size = 128
            return cfg

    if key == "smoke_test":
        cfg = TrainingConfig(
            profile_name="smoke_test",
            board_size=5 if board_size is None else board_size,
            walls_per_player=4,
            max_plies=60,
            architecture_preset="tiny",
            iterations=2,
            games_per_iteration=4,
            mcts_simulations=16,
            temp_threshold_ply=8,
            self_play_batch_games=4,
            replay_buffer_capacity=4_000,
            batch_size=32,
            train_steps_per_iteration=8,
            eval_interval=1,
            eval_games=4,
            eval_simulations=16,
            eval_opponent="v0_random",
            run_name="smoke_test",
        )
        return cfg

    if key == "short_experiment":
        n = 7 if board_size is None else board_size
        return TrainingConfig(
            profile_name="short_experiment",
            board_size=n,
            walls_per_player=8 if n >= 7 else max(2, n - 1),
            max_plies=200 if n >= 7 else 80,
            architecture_preset="compact",
            iterations=8,
            games_per_iteration=16,
            mcts_simulations=48,
            temp_threshold_ply=14,
            self_play_batch_games=8,
            replay_buffer_capacity=30_000,
            batch_size=128,
            train_steps_per_iteration=30,
            eval_interval=2,
            eval_games=6,
            eval_simulations=32,
            eval_opponent="v0_random",
            run_name="short_experiment",
        )

    if key == "extended":
        n = 7 if board_size is None else board_size
        return TrainingConfig(
            profile_name="extended",
            board_size=n,
            walls_per_player=8 if n >= 7 else max(2, n - 1),
            max_plies=200 if n >= 7 else 80,
            architecture_preset="standard",
            iterations=40,
            games_per_iteration=48,
            mcts_simulations=96,
            temp_threshold_ply=18,
            self_play_batch_games=16,
            replay_buffer_capacity=120_000,
            batch_size=256,
            train_steps_per_iteration=80,
            eval_interval=4,
            eval_games=10,
            eval_simulations=64,
            eval_opponent="v1_heuristic",
            run_name="extended_7x7",
        )

    if key == "overnight":
        n = 7 if board_size is None else board_size
        return TrainingConfig(
            profile_name="overnight",
            board_size=n,
            walls_per_player=8 if n >= 7 else max(2, n - 1),
            max_plies=200 if n >= 7 else 80,
            architecture_preset="standard",
            iterations=200,
            games_per_iteration=96,
            mcts_simulations=160,
            temp_threshold_ply=20,
            self_play_batch_games=24,
            replay_buffer_capacity=300_000,
            batch_size=256,
            train_steps_per_iteration=120,
            learning_rate=1e-3,
            min_learning_rate=5e-5,
            eval_interval=5,
            eval_games=16,
            eval_simulations=96,
            eval_opponent="v1_heuristic",
            run_name="overnight_7x7",
        )

    raise ValueError(
        f"Unknown training profile {name!r}. Expected one of TRAINING_PROFILE_NAMES (legacy or guided)."
    )


TRAINING_PROFILE_NAMES: tuple[str, ...] = (
    "smoke_test",
    "short_experiment",
    "extended",
    "overnight",
    "guided_smoke",
    "guided_short",
    "guided_medium",
    "guided_overnight",
)
