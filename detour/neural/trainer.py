"""End-to-end AlphaZero-style reinforcement learning training orchestrator for Detour."""

from __future__ import annotations

from dataclasses import dataclass
from collections import Counter
from datetime import datetime, timezone
import json
import hashlib
from pathlib import Path
import random
import shutil
import time
from uuid import uuid4
from typing import Any, Callable

import numpy as np
import psutil
import torch
from filelock import FileLock

from detour.agents.base import CancelToken, SearchBudget
from detour.agents.v0_random import RandomAgent
from detour.agents.v1_heuristic import HeuristicAgent
from detour.engine import GameConfig, GameState, Outcome
from detour.logging_utils import get_logger
from detour.neural.checkpoint import (
    CheckpointMetadata,
    load_checkpoint,
    inspect_checkpoint,
    save_checkpoint,
)
from detour.neural.network import DetourResNet, resolve_torch_device
from detour.neural.profiles import TrainingConfig
from detour.neural.replay_buffer import ReplayBuffer
from detour.neural.self_play import (
    generate_self_play_games_batched,
    generate_self_play_games_mp,
)

logger = get_logger("neural.trainer")


@dataclass
class TrainingRunResult:
    """Summary returned upon completion or graceful interruption of a training session."""

    run_dir: Path
    latest_checkpoint: Path
    best_checkpoint: Path
    iterations_completed: int
    total_games: int
    total_train_steps: int
    interrupted: bool
    metrics_history: list[dict[str, Any]]


def _set_global_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class SelfPlayTrainer:
    """Manages self-play generation, AMP network training, evaluation, and checkpoint resumption."""

    def __init__(
        self,
        config: TrainingConfig,
        output_dir: str | Path,
        *,
        resume_from: str | Path | None = None,
        initialize_from: str | Path | None = None,
    ) -> None:
        for name in ("iterations", "games_per_iteration", "mcts_simulations", "self_play_batch_games",
                     "self_play_workers", "replay_buffer_capacity", "batch_size", "train_steps_per_iteration"):
            if getattr(config, name) < 1:
                raise ValueError(f"{name} must be positive.")
        if resume_from is not None and initialize_from is not None:
            raise ValueError("Choose exact resume or weights-only initialization.")
        if config.root_noise_mode not in ("uniform_actions", "action_type"):
            raise ValueError("Unknown root-noise mode.")
        if config.archive_interval < 0 or config.mixed_opening_plies < 0:
            raise ValueError("Archive interval and opening plies cannot be negative.")
        if config.opponent_pool is not None:
            from detour.neural.mixed import pin_checkpoint_opponents
            config.opponent_pool, fingerprints = pin_checkpoint_opponents(config.opponent_pool)
            if config.opponent_fingerprints is not None and config.opponent_fingerprints != fingerprints:
                raise ValueError("Frozen opponent checkpoint identities no longer match configuration.")
            config.opponent_fingerprints = fingerprints or None
            if config.self_play_workers != 1:
                raise ValueError("Mixed generation currently uses one coordinator.")
            if config.eval_interval:
                raise ValueError("Mixed training uses the separate held-out gauntlet; set eval_interval=0.")
        config.validate_optimization()
        from detour.neural.anchored import ExpertReplay, SourcedReplay
        if ((config.expert_dataset_sha256 and not config.expert_dataset)
                or (config.historical_fingerprints and not config.historical_checkpoint)
                or (config.exact_dataset_sha256 and not config.exact_dataset)):
            raise ValueError("Pinned replay fingerprints require their source paths.")
        if (config.expert_dataset or config.historical_checkpoint or config.exact_dataset) and config.replay_proportions is None:
            raise ValueError("External replay sources require explicit replay proportions.")
        self._expert = ExpertReplay(config) if config.expert_dataset else None
        self._sourced = (SourcedReplay(config, self._expert)
                         if config.replay_proportions is not None else None)
        self._last_training_diagnostics = {}
        self.config = config
        self.output_dir = Path(output_dir)
        self.device = resolve_torch_device(config.device)

        _set_global_seeds(config.seed)

        self.game_config: GameConfig = config.make_game_config()
        self.net_config = config.make_network_config()

        self.iteration: int = 0
        self.total_games: int = 0
        self.total_train_steps: int = 0
        self.best_eval_win_rate: float = -1.0
        self.metrics_history: list[dict[str, Any]] = []
        self._expected_latest_generation: str | None = None
        self._failed = False
        self.initialization: dict[str, Any] | None = None
        self._initial_is_trained = False

        if resume_from is not None:
            resume_path = Path(resume_from)
            model, meta, payload = load_checkpoint(resume_path, device=self.device)
            self.model = model
            self.initialization = meta.initialization
            self._initial_is_trained = meta.is_trained
            stored_cfg = meta.training_config
            if stored_cfg is None:
                metrics = resume_path.parent / "metrics.json"
                if metrics.is_file():
                    stored_cfg = TrainingConfig.from_dict(
                        json.loads(metrics.read_text(encoding="utf-8"))["config"]).to_dict()
            if stored_cfg is not None:
                stored_cfg = TrainingConfig.from_dict(stored_cfg).to_dict()
                current = config.to_dict()
                mismatches = [key for key in stored_cfg if key not in ("iterations", "run_name", "profile_name")
                              and stored_cfg[key] != current.get(key)]
                if mismatches:
                    raise ValueError("Incompatible exact resume configuration: " + ", ".join(mismatches))
            else:
                raise ValueError("Missing exact training configuration. Initialize weights in a new run instead.")
            self.config.seed = meta.seed
            _set_global_seeds(meta.seed)
            # Branching from an older generation must preserve existing run files.
            latest = self.output_dir / "latest.pt"
            if latest.exists():
                if inspect_checkpoint(latest).replay_generation != meta.replay_generation:
                    self.output_dir = self.output_dir / f"fork_{uuid4().hex[:12]}"
                else:
                    self._expected_latest_generation = meta.replay_generation
            self.net_config = meta.network_config
            self.game_config = meta.game_config
            self.config.board_size = meta.game_config.board_size
            self.config.walls_per_player = meta.game_config.walls_per_player
            self.config.max_plies = meta.game_config.max_plies
            self.iteration = meta.iteration
            self.total_games = meta.total_games
            self.total_train_steps = meta.total_train_steps
            self.best_eval_win_rate = meta.best_eval_win_rate
            self.metrics_history = list(meta.metrics_history)
            self._loaded_payload: dict[str, Any] | None = payload
            if meta.replay_generation is not None:
                generation = meta.replay_generation
                if len(generation) != 32 or any(ch not in "0123456789abcdef" for ch in generation):
                    raise ValueError("Invalid checkpoint replay generation.")
                buf_candidate = resume_path.parent / f"replay_{generation}.npz"
                if self._sourced is not None:
                    self._sourced.restore(buf_candidate, generation)
                    self.replay_buffer = self._sourced
                else:
                    self.replay_buffer = ReplayBuffer.load(
                        buf_candidate, expected_generation=generation,
                    )
                if self.replay_buffer.capacity != config.replay_buffer_capacity:
                    raise ValueError("Replay capacity differs; exact resume requires the original capacity.")
                if self.replay_buffer.board_size != self.game_config.board_size:
                    raise ValueError("Replay buffer board size does not match checkpoint.")
            elif self.total_games or self.total_train_steps or self.iteration:
                raise ValueError(
                    "Legacy checkpoint has no verified replay generation. It can play games, "
                    "but exact training resumption requires a generation-matched checkpoint."
                )
            else:
                self.replay_buffer = self._sourced if self._sourced is not None else ReplayBuffer(
                    capacity=config.replay_buffer_capacity,
                    board_size=self.game_config.board_size,
                    seed=config.seed,
                )
        else:
            if self.output_dir.exists() and (any(self.output_dir.glob("*.pt")) or any(self.output_dir.glob("replay_*.npz"))):
                raise ValueError("Output directory already contains a training run; resume it or choose a new directory.")
            if initialize_from is not None:
                source = Path(initialize_from)
                digest = hashlib.sha256(source.read_bytes()).hexdigest()
                self.model, metadata, _ = load_checkpoint(source, device=self.device)
                if hashlib.sha256(source.read_bytes()).hexdigest() != digest:
                    raise ValueError("Initialization checkpoint changed during loading.")
                if metadata.network_config != self.net_config or metadata.game_config != self.game_config:
                    raise ValueError("Weights-only initialization requires matching network and game configuration.")
                self._initial_is_trained = metadata.is_trained
                self.initialization = {"kind": "weights_only", "source": str(source.resolve()),
                                       "sha256": digest, "source_steps": metadata.total_train_steps,
                                       "source_notes": metadata.notes}
            else:
                self.model = DetourResNet(self.net_config).to(self.device)
            self._loaded_payload = None
            self.replay_buffer = self._sourced if self._sourced is not None else ReplayBuffer(
                capacity=config.replay_buffer_capacity,
                board_size=self.game_config.board_size,
                seed=config.seed,
            )

        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
        total_sched_iters = config.schedule_iterations or max(1, self.iteration + config.iterations)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=total_sched_iters,
            eta_min=(config.learning_rate if config.learning_rate_schedule == "constant"
                     else config.min_learning_rate),
        )

        scaler_state = None
        if self._loaded_payload is not None:
            opt_state = self._loaded_payload.get("optimizer_state_dict")
            if opt_state is not None:
                self.optimizer.load_state_dict(opt_state)
            elif self.total_train_steps:
                raise ValueError("Trained checkpoint is missing optimizer state.")
            sched_state = self._loaded_payload.get("scheduler_state_dict")
            if sched_state is not None:
                self.scheduler.load_state_dict(sched_state)
            elif self.iteration:
                raise ValueError("Checkpoint is missing scheduler state.")
            scaler_state = self._loaded_payload.get("scaler_state_dict")
            self._loaded_payload = None

        # Mixed precision configuration: BF16 on RTX 50-series/Ampere+, else FP16+GradScaler on CUDA, FP32 on CPU
        self._amp_enabled = bool(config.use_amp and self.device.type == "cuda")
        if self._amp_enabled and torch.cuda.is_bf16_supported():
            self._amp_dtype = torch.bfloat16
            self._scaler: torch.amp.GradScaler | None = None
        elif self._amp_enabled:
            self._amp_dtype = torch.float16
            self._scaler = torch.amp.GradScaler("cuda")
        else:
            self._amp_dtype = torch.float32
            self._scaler = None

        if scaler_state is not None:
            if self._scaler is None:
                raise ValueError("Checkpoint uses FP16 gradient scaling; resume with compatible AMP settings.")
            self._scaler.load_state_dict(scaler_state)

    def _build_metadata(self, notes: str = "", generation: str | None = None) -> CheckpointMetadata:
        return CheckpointMetadata(
            network_config=self.net_config,
            game_config=self.game_config,
            iteration=self.iteration,
            total_games=self.total_games,
            total_train_steps=self.total_train_steps,
            is_trained=(self.total_train_steps > 0 or self._initial_is_trained),
            best_eval_win_rate=max(0.0, self.best_eval_win_rate),
            seed=self.config.seed,
            created_utc=datetime.now(timezone.utc).isoformat(),
            metrics_history=list(self.metrics_history),
            notes=notes or f"Profile={self.config.profile_name}, device={self.device.type}",
            replay_generation=generation,
            training_config=self.config.to_dict(),
            initialization=self.initialization,
        )

    def _save_generation(self, *, best: bool = False, initial: bool = False) -> None:
        """Publish immutable replay first, then checkpoints referring to that generation."""
        generation = uuid4().hex
        buffer_path = self.output_dir / f"replay_{generation}.npz"
        self.replay_buffer.save(buffer_path, generation=generation)
        meta = self._build_metadata(generation=generation)
        paths = []
        if initial and self._sourced is not None and self.iteration == 0:
            paths.append(self.output_dir / "iter_0000.pt")
        if not initial and self.config.archive_interval and self.iteration % self.config.archive_interval == 0:
            archive = self.output_dir / f"iter_{self.iteration:04d}.pt"
            if archive.exists():
                archive = self.output_dir / f"iter_{self.iteration:04d}_{generation}.pt"
            paths.append(archive)
        paths.append(self.output_dir / "latest.pt")
        if best:
            paths.append(self.output_dir / "best.pt")
        for path in paths:
            save_checkpoint(path, self.model, meta, optimizer=self.optimizer,
                            scheduler=self.scheduler, scaler=self._scaler)
        self._expected_latest_generation = generation
        # Compatibility export only. Resumption always reads the immutable snapshot.
        alias = self.output_dir / "replay_buffer.npz"
        temporary = alias.with_suffix(".tmp.npz")
        shutil.copyfile(buffer_path, temporary)
        temporary.replace(alias)

    def _train_epoch(self, steps: int, cancel_token: CancelToken | None) -> tuple[float, float, float, int]:
        """Run `steps` gradient updates sampled from the replay buffer."""
        if len(self.replay_buffer) == 0:
            return 0.0, 0.0, 0.0, 0

        self.model.train()
        sum_ploss = 0.0
        sum_vloss = 0.0
        sum_tloss = 0.0
        steps_run = 0
        draws = Counter()
        gradient_norms = []
        measure = bool(self.config.diagnostic_interval)
        before = ({name: param.detach().clone() for name, param in self.model.named_parameters()}
                  if measure else None)

        for _ in range(steps):
            if cancel_token is not None and cancel_token.is_cancelled:
                break
            planes_np, pol_np, mask_np, val_np = self.replay_buffer.sample_batch(
                self.config.batch_size, augment_symmetry=self.config.augment_symmetry
            )
            x = torch.from_numpy(planes_np).to(self.device, non_blocking=True)
            target_p = torch.from_numpy(pol_np).to(self.device, non_blocking=True)
            mask_t = torch.from_numpy(mask_np).to(self.device, non_blocking=True)
            target_v = torch.from_numpy(val_np).to(self.device, non_blocking=True)
            if self._sourced is not None:
                draws.update(self._sourced.last_counts)
                expert_mask = torch.from_numpy(self._sourced.last_expert_mask).to(self.device)
                policy_weights = torch.where(expert_mask, self.config.expert_policy_weight, 1.)
                value_weights = torch.where(expert_mask, self.config.expert_value_weight, 1.)
            else:
                policy_weights = value_weights = 1.

            self.optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(self.device.type, dtype=self._amp_dtype, enabled=self._amp_enabled):
                logits, pred_v = self.model(x)
                log_probs = DetourResNet.masked_log_softmax(logits, mask_t)
                policy_errors = -(target_p * log_probs).sum(dim=-1)
                value_errors = (pred_v.float() - target_v).square()
                policy_loss = policy_errors.mean()
                value_loss = value_errors.mean()
                total_loss = (self.config.policy_loss_weight * (policy_errors * policy_weights).mean()
                              + self.config.value_loss_weight * (value_errors * value_weights).mean())
            if not bool(torch.isfinite(total_loss)):
                raise FloatingPointError("Non-finite training loss; previous checkpoint remains available.")

            if self._scaler is not None:
                old_scale = self._scaler.get_scale()
                self._scaler.scale(total_loss).backward()
                self._scaler.unscale_(self.optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip_norm)
                self._scaler.step(self.optimizer)
                self._scaler.update()
                if self._scaler.get_scale() < old_scale:
                    # GradScaler skipped the optimizer update after detecting non-finite gradients.
                    continue
            else:
                total_loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip_norm,
                                                          error_if_nonfinite=True)
                self.optimizer.step()
            if measure:
                gradient_norms.append(float(grad_norm))

            sum_ploss += float(policy_loss.item())
            sum_vloss += float(value_loss.item())
            sum_tloss += float(total_loss.item())
            steps_run += 1
            self.total_train_steps += 1

        self.model.eval()
        self._last_training_diagnostics = {}
        if self._sourced is not None:
            self._last_training_diagnostics.update(
                replay_batch_draws=dict(draws), replay_sizes=self._sourced.sizes(),
                rejected_validation=self._sourced.rejected_validation,
                replay_batch_fractions={key: count / max(1, sum(draws.values())) for key, count in draws.items()},
            )
        if measure and gradient_norms:
            from detour.neural.anchor_diagnostics import parameter_delta
            self._last_training_diagnostics.update(
                mean_gradient_norm=float(np.mean(gradient_norms)),
                first_gradient_norms=gradient_norms[:5],
                relative_parameter_change=parameter_delta(self.model, before),
            )
        denom = max(1, steps_run)
        return sum_ploss / denom, sum_vloss / denom, sum_tloss / denom, steps_run

    def _evaluate_against_frozen(
        self, cancel_token: CancelToken | None
    ) -> dict[str, float]:
        """Play alternating-side evaluation games against a frozen baseline opponent."""
        num_games = self.config.eval_games
        if num_games <= 0:
            return {"eval_win_rate": 0.0, "eval_draw_rate": 0.0, "eval_score_rate": 0.0}

        wins = 0
        draws = 0
        played = 0
        budget = SearchBudget(
            max_simulations=self.config.eval_simulations,
            time_limit_s=5.0,
        )

        from detour.agents.v4_neural_mcts import NeuralMCTSAgent

        for g in range(num_games):
            if cancel_token is not None and cancel_token.is_cancelled:
                break
            seed = self.config.seed + self.iteration * 1000 + g
            neural_agent = NeuralMCTSAgent(
                model=self.model,
                device=self.device,
                is_trained=(self.total_train_steps > 0 or self._initial_is_trained),
                c_puct=self.config.c_puct,
                default_simulations=self.config.eval_simulations,
                eval_batch_size=4,
                seed=seed,
                tactical_search=self.config.tactical_search,
            )
            if self.config.eval_opponent == "v1_heuristic":
                opp_agent = HeuristicAgent(seed=seed + 500)
            else:
                opp_agent = RandomAgent(seed=seed + 500)

            neural_player = 0 if g % 2 == 0 else 1
            agents = (
                (neural_agent, opp_agent)
                if neural_player == 0
                else (opp_agent, neural_agent)
            )
            state = GameState.initial(self.game_config)
            while not state.is_terminal:
                if cancel_token is not None and cancel_token.is_cancelled:
                    break
                act_agent = agents[state.current_player]
                dec = act_agent.select_action(
                    state,
                    budget=budget if act_agent is neural_agent else None,
                    cancel_token=cancel_token,
                )
                state = state.apply_action(dec.action, validate=False)

            if state.is_terminal:
                played += 1
                if state.outcome is Outcome.DRAW:
                    draws += 1
                elif state.winner == neural_player:
                    wins += 1

        if played == 0:
            return {"eval_win_rate": 0.0, "eval_draw_rate": 0.0, "eval_score_rate": 0.0}
        return {
            "eval_win_rate": wins / played,
            "eval_draw_rate": draws / played,
            "eval_score_rate": (wins + 0.5 * draws) / played,
            "eval_games_played": float(played),
        }

    def run(
        self, *, additional_iterations: int | None = None,
        cancel_token: CancelToken | None = None,
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> TrainingRunResult:
        # An exception can leave in-memory optimizer and replay changes that
        # have not been published; reopen the last immutable generation.
        if self._failed:
            raise RuntimeError("Previous training attempt failed; reopen the last saved checkpoint.")
        # Prevent concurrent trainers (including stale objects) from publishing to the same run.
        with FileLock(str(self.output_dir / ".training.lock"), timeout=0):
            latest = self.output_dir / "latest.pt"
            actual = inspect_checkpoint(latest).replay_generation if latest.exists() else None
            if actual != self._expected_latest_generation or (latest.exists() and actual is None):
                raise RuntimeError("Training run changed since initialization; reopen its checkpoint.")
            try:
                return self._run(additional_iterations=additional_iterations, cancel_token=cancel_token,
                                 progress_callback=progress_callback)
            except BaseException:
                self._failed = True
                raise

    def _run(
        self,
        *,
        additional_iterations: int | None = None,
        cancel_token: CancelToken | None = None,
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> TrainingRunResult:
        """Execute training loop with periodic checkpoints, eval, and graceful interruption."""
        target_iters = (
            self.config.iterations
            if additional_iterations is None
            else additional_iterations
        )
        if target_iters < 0:
            raise ValueError("additional_iterations cannot be negative.")
        latest_path = self.output_dir / "latest.pt"
        best_path = self.output_dir / "best.pt"
        metrics_path = self.output_dir / "metrics.json"
        interrupted = False

        psutil.cpu_percent(interval=None)
        if not latest_path.exists():
            if not any(self.output_dir.glob("*.pt")) and not any(self.output_dir.glob("replay_*.npz")):
                marker = self.output_dir / "retention_managed.json"
                marker.write_text(json.dumps({"format": 1, "created_by": "neural-training-overhaul"}), encoding="utf-8")
            self._save_generation(best=not best_path.exists() and self.config.eval_interval > 0, initial=True)
            if self.config.diagnostic_interval:
                from detour.neural.anchor_diagnostics import policy_value_metrics
                metrics = policy_value_metrics(self.model, self._expert.validation, self.device)
                (self.output_dir / "initial_validation.json").write_text(
                    json.dumps(metrics, indent=2), encoding="utf-8")

        for _ in range(target_iters):
            if cancel_token is not None and cancel_token.is_cancelled:
                interrupted = True
                break

            iter_t0 = time.perf_counter()
            next_iter = self.iteration + 1
            iter_seed = self.config.seed + next_iter * 100_003

            # 1. Self-play game generation
            if self.config.opponent_pool is not None:
                from detour.neural.mixed import generate_mixed_games
                samples, sp_stats = generate_mixed_games(
                    self.model, self.game_config, pool=self.config.opponent_pool,
                    num_games=self.config.games_per_iteration, simulations=self.config.mcts_simulations,
                    seed=iter_seed, device=self.device, depth=self.config.mixed_depth,
                    max_nodes=self.config.mixed_opponent_nodes, opening_plies=self.config.mixed_opening_plies,
                    c_puct=self.config.c_puct, dirichlet_alpha=self.config.dirichlet_alpha,
                    dirichlet_epsilon=self.config.dirichlet_epsilon, temp_threshold_ply=self.config.temp_threshold_ply,
                    tactical_search=self.config.tactical_search, root_noise_mode=self.config.root_noise_mode,
                    cancel_token=cancel_token, expected_fingerprints=self.config.opponent_fingerprints,
                )
            elif self.config.self_play_workers > 1 and self.device.type == "cpu":
                samples, sp_stats = generate_self_play_games_mp(
                    self.model,
                    self.game_config,
                    num_games=self.config.games_per_iteration,
                    num_workers=self.config.self_play_workers,
                    mcts_simulations=self.config.mcts_simulations,
                    c_puct=self.config.c_puct,
                    dirichlet_alpha=self.config.dirichlet_alpha,
                    dirichlet_epsilon=self.config.dirichlet_epsilon,
                    temp_threshold_ply=self.config.temp_threshold_ply,
                    seed=iter_seed,
                    cancel_token=cancel_token,
                    tactical_search=self.config.tactical_search,
                    root_noise_mode=self.config.root_noise_mode,
                )
            else:
                samples, sp_stats = generate_self_play_games_batched(
                    self.model,
                    self.game_config,
                    num_games=self.config.games_per_iteration,
                    mcts_simulations=self.config.mcts_simulations,
                    batch_games=self.config.self_play_batch_games,
                    c_puct=self.config.c_puct,
                    dirichlet_alpha=self.config.dirichlet_alpha,
                    dirichlet_epsilon=self.config.dirichlet_epsilon,
                    temp_threshold_ply=self.config.temp_threshold_ply,
                    device=self.device,
                    seed=iter_seed,
                    cancel_token=cancel_token,
                    tactical_search=self.config.tactical_search,
                    root_noise_mode=self.config.root_noise_mode,
                )

            if sp_stats.cancelled or (cancel_token is not None and cancel_token.is_cancelled):
                # The unfinished generation is discarded. Its seed will be reused.
                interrupted = True
                break
            if sp_stats.games_completed != self.config.games_per_iteration or not samples:
                raise RuntimeError("Self-play did not produce a complete training generation.")
            if self._sourced is not None:
                self._sourced.extend_generation(samples, sp_stats.provenance)
            else:
                self.replay_buffer.extend(samples)
            self.total_games += sp_stats.games_completed

            # 2. Gradient updates
            train_t0 = time.perf_counter()
            p_loss, v_loss, t_loss, steps_run = self._train_epoch(
                self.config.train_steps_per_iteration, None
            )
            train_dt = time.perf_counter() - train_t0
            if steps_run == 0:
                raise RuntimeError("No optimizer updates completed; previous checkpoint remains available.")
            # Preserve the original schedule and hold eta_min after its planned horizon.
            if self.scheduler.last_epoch < self.scheduler.T_max:
                self.scheduler.step()
            self.iteration = next_iter

            if self.config.diagnostic_interval and self.iteration % self.config.diagnostic_interval == 0:
                from detour.neural.anchor_diagnostics import policy_value_metrics
                self._last_training_diagnostics["heldout_expert"] = policy_value_metrics(
                    self.model, self._expert.validation, self.device)

            # 3. Periodic evaluation against frozen baseline
            eval_metrics: dict[str, float] = {}
            ran_eval = (
                self.config.eval_interval > 0
                and (self.iteration % self.config.eval_interval == 0 or self.iteration == 1)
            )
            if ran_eval and not (cancel_token is not None and cancel_token.is_cancelled):
                eval_metrics = self._evaluate_against_frozen(cancel_token)
                if eval_metrics.get("eval_games_played", 0) != self.config.eval_games:
                    eval_metrics = {}

            iter_dt = max(1e-6, time.perf_counter() - iter_t0)
            draw_rate = (
                sp_stats.draws / sp_stats.games_completed
                if sp_stats.games_completed > 0
                else 0.0
            )
            gpu_mb = (
                round(torch.cuda.memory_allocated(0) / (1024 * 1024), 1)
                if self.device.type == "cuda"
                else 0.0
            )

            record: dict[str, Any] = {
                "iteration": self.iteration,
                "games_this_iter": sp_stats.games_completed,
                "total_games": self.total_games,
                "total_train_steps": self.total_train_steps,
                "buffer_size": len(self.replay_buffer),
                "policy_loss": round(p_loss, 5),
                "value_loss": round(v_loss, 5),
                "total_loss": round(t_loss, 5),
                "self_play_draw_rate": round(draw_rate, 4),
                "self_play_avg_plies": round(sp_stats.avg_plies, 2),
                "self_play_s": round(sp_stats.elapsed_s, 3),
                "train_s": round(train_dt, 3),
                "gradient_updates": steps_run,
                "iter_s": round(iter_dt, 3),
                "samples_per_sec": round(sp_stats.total_samples / max(1e-6, sp_stats.elapsed_s), 1),
                "learning_rate": float(self.optimizer.param_groups[0]["lr"]),
                "device": self.device.type,
                "amp_dtype": str(self._amp_dtype).replace("torch.", ""),
                "cpu_percent": round(psutil.cpu_percent(interval=None), 1),
                "ram_percent": round(psutil.virtual_memory().percent, 1),
                "gpu_mem_mb": gpu_mb,
                "generation_method": "mixed" if self.config.opponent_pool else "self_play",
                "generation_provenance": sp_stats.provenance,
                "movement_target_mass": float(np.mean([sample[1][:8].sum() for sample in samples])),
                **self._last_training_diagnostics,
                "eval_opponent": self.config.eval_opponent,
                "eval_win_rate": round(eval_metrics["eval_win_rate"], 4)
                if "eval_win_rate" in eval_metrics
                else None,
                "eval_draw_rate": round(eval_metrics["eval_draw_rate"], 4)
                if "eval_draw_rate" in eval_metrics
                else None,
                "eval_score_rate": round(eval_metrics["eval_score_rate"], 4)
                if "eval_score_rate" in eval_metrics
                else None,
            }
            self.metrics_history.append(record)

            # Update score metadata before publishing any copy of this generation.
            eval_score = eval_metrics.get("eval_score_rate")
            is_best = eval_score is not None and eval_score > self.best_eval_win_rate
            if is_best:
                self.best_eval_win_rate = eval_score
            self._save_generation(best=is_best or (self.config.eval_interval > 0 and self.iteration == 1 and not eval_metrics))
            temporary_metrics = metrics_path.with_suffix('.json.tmp')
            temporary_metrics.write_text(
                json.dumps(
                    {
                        "config": self.config.to_dict(),
                        "history": self.metrics_history,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            temporary_metrics.replace(metrics_path)

            logger.info(
                "Iter %d | games=%d (tot=%d) | p_loss=%.4f v_loss=%.4f | eval_wr=%s | %.1f samp/s (%s)",
                self.iteration,
                sp_stats.games_completed,
                self.total_games,
                p_loss,
                v_loss,
                f"{record['eval_win_rate']:.2f}" if record["eval_win_rate"] is not None else "n/a",
                record["samples_per_sec"],
                self.device.type,
            )

            if progress_callback is not None:
                progress_callback(record)

            if cancel_token is not None and cancel_token.is_cancelled:
                interrupted = True
                break

        return TrainingRunResult(
            run_dir=self.output_dir,
            latest_checkpoint=latest_path,
            best_checkpoint=best_path,
            iterations_completed=self.iteration,
            total_games=self.total_games,
            total_train_steps=self.total_train_steps,
            interrupted=interrupted,
            metrics_history=self.metrics_history,
        )
