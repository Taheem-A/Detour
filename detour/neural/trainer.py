"""End-to-end AlphaZero-style reinforcement learning training orchestrator for Detour."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import time
from typing import Any, Callable

import numpy as np
import psutil
import torch
import torch.nn.functional as F

from detour.agents.base import CancelToken, SearchBudget
from detour.agents.v0_random import RandomAgent
from detour.agents.v1_heuristic import HeuristicAgent
from detour.engine import GameConfig, GameState, Outcome
from detour.logging_utils import get_logger
from detour.neural.checkpoint import (
    CheckpointMetadata,
    load_checkpoint,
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
    ) -> None:
        self.config = config
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.device = resolve_torch_device(config.device)

        _set_global_seeds(config.seed)

        self.game_config: GameConfig = config.make_game_config()
        self.net_config = config.make_network_config()

        self.iteration: int = 0
        self.total_games: int = 0
        self.total_train_steps: int = 0
        self.best_eval_win_rate: float = -1.0
        self.metrics_history: list[dict[str, Any]] = []

        if resume_from is not None:
            resume_path = Path(resume_from)
            model, meta, payload = load_checkpoint(resume_path, device=self.device)
            self.model = model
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
            buf_candidate = resume_path.parent / "replay_buffer.npz"
            if buf_candidate.exists():
                self.replay_buffer = ReplayBuffer.load(
                    buf_candidate,
                    capacity=config.replay_buffer_capacity,
                    seed=config.seed + self.iteration,
                )
            else:
                self.replay_buffer = ReplayBuffer(
                    capacity=config.replay_buffer_capacity,
                    board_size=self.game_config.board_size,
                    seed=config.seed,
                )
        else:
            self.model = DetourResNet(self.net_config).to(self.device)
            self._loaded_payload = None
            self.replay_buffer = ReplayBuffer(
                capacity=config.replay_buffer_capacity,
                board_size=self.game_config.board_size,
                seed=config.seed,
            )

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
        total_sched_iters = max(1, self.iteration + config.iterations)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=total_sched_iters,
            eta_min=config.min_learning_rate,
        )

        if self._loaded_payload is not None:
            opt_state = self._loaded_payload.get("optimizer_state_dict")
            if opt_state is not None:
                self.optimizer.load_state_dict(opt_state)
            sched_state = self._loaded_payload.get("scheduler_state_dict")
            if sched_state is not None:
                try:
                    self.scheduler.load_state_dict(sched_state)
                except Exception:
                    pass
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

    def _build_metadata(self, notes: str = "") -> CheckpointMetadata:
        return CheckpointMetadata(
            network_config=self.net_config,
            game_config=self.game_config,
            iteration=self.iteration,
            total_games=self.total_games,
            total_train_steps=self.total_train_steps,
            is_trained=(self.total_train_steps > 0),
            best_eval_win_rate=max(0.0, self.best_eval_win_rate),
            seed=self.config.seed,
            created_utc=datetime.now(timezone.utc).isoformat(),
            metrics_history=list(self.metrics_history),
            notes=notes or f"Profile={self.config.profile_name}, device={self.device.type}",
        )

    def _train_epoch(self, steps: int, cancel_token: CancelToken | None) -> tuple[float, float, float, int]:
        """Run `steps` gradient updates sampled from the replay buffer."""
        if len(self.replay_buffer) == 0:
            return 0.0, 0.0, 0.0, 0

        self.model.train()
        sum_ploss = 0.0
        sum_vloss = 0.0
        sum_tloss = 0.0
        steps_run = 0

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

            self.optimizer.zero_grad(set_to_none=True)

            if self._amp_enabled:
                with torch.amp.autocast("cuda", dtype=self._amp_dtype):
                    logits, pred_v = self.model(x)
                    log_probs = DetourResNet.masked_log_softmax(logits, mask_t)
                    policy_loss = -(target_p * log_probs).sum(dim=-1).mean()
                    value_loss = F.mse_loss(pred_v.float(), target_v)
                    total_loss = policy_loss + self.config.value_loss_weight * value_loss

                if self._scaler is not None:
                    self._scaler.scale(total_loss).backward()
                    self._scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.config.grad_clip_norm
                    )
                    self._scaler.step(self.optimizer)
                    self._scaler.update()
                else:
                    total_loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.config.grad_clip_norm
                    )
                    self.optimizer.step()
            else:
                logits, pred_v = self.model(x)
                log_probs = DetourResNet.masked_log_softmax(logits, mask_t)
                policy_loss = -(target_p * log_probs).sum(dim=-1).mean()
                value_loss = F.mse_loss(pred_v, target_v)
                total_loss = policy_loss + self.config.value_loss_weight * value_loss
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.config.grad_clip_norm
                )
                self.optimizer.step()

            sum_ploss += float(policy_loss.item())
            sum_vloss += float(value_loss.item())
            sum_tloss += float(total_loss.item())
            steps_run += 1
            self.total_train_steps += 1

        self.model.eval()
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
                is_trained=(self.total_train_steps > 0),
                c_puct=self.config.c_puct,
                default_simulations=self.config.eval_simulations,
                eval_batch_size=4,
                seed=seed,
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
        latest_path = self.output_dir / "latest.pt"
        best_path = self.output_dir / "best.pt"
        buffer_path = self.output_dir / "replay_buffer.npz"
        metrics_path = self.output_dir / "metrics.json"
        interrupted = False

        psutil.cpu_percent(interval=None)

        for _ in range(target_iters):
            if cancel_token is not None and cancel_token.is_cancelled:
                interrupted = True
                break

            iter_t0 = time.perf_counter()
            next_iter = self.iteration + 1
            iter_seed = self.config.seed + next_iter * 100_003

            # 1. Self-play game generation
            if self.config.self_play_workers > 1 and self.device.type == "cpu":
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
                )

            if samples:
                self.replay_buffer.extend(samples)
                self.total_games += sp_stats.games_completed

            if sp_stats.cancelled or (cancel_token is not None and cancel_token.is_cancelled):
                interrupted = True
                # Persist partial progress safely before exiting
                save_checkpoint(
                    latest_path,
                    self.model,
                    self._build_metadata(notes="Interrupted cleanly during self-play"),
                    optimizer=self.optimizer,
                    scheduler=self.scheduler,
                )
                if len(self.replay_buffer) > 0:
                    self.replay_buffer.save(buffer_path)
                break

            # 2. Gradient updates
            train_t0 = time.perf_counter()
            p_loss, v_loss, t_loss, steps_run = self._train_epoch(
                self.config.train_steps_per_iteration, cancel_token
            )
            train_dt = time.perf_counter() - train_t0
            self.scheduler.step()
            self.iteration = next_iter

            # 3. Periodic evaluation against frozen baseline
            eval_metrics: dict[str, float] = {}
            ran_eval = (
                self.config.eval_interval > 0
                and (self.iteration % self.config.eval_interval == 0 or self.iteration == 1)
            )
            if ran_eval and not (cancel_token is not None and cancel_token.is_cancelled):
                eval_metrics = self._evaluate_against_frozen(cancel_token)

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
                "iter_s": round(iter_dt, 3),
                "samples_per_sec": round(sp_stats.total_samples / max(1e-6, sp_stats.elapsed_s), 1),
                "learning_rate": float(self.optimizer.param_groups[0]["lr"]),
                "device": self.device.type,
                "amp_dtype": str(self._amp_dtype).replace("torch.", ""),
                "cpu_percent": round(psutil.cpu_percent(interval=None), 1),
                "ram_percent": round(psutil.virtual_memory().percent, 1),
                "gpu_mem_mb": gpu_mb,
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

            # 4. Persist checkpoints & metrics
            meta = self._build_metadata()
            save_checkpoint(
                latest_path,
                self.model,
                meta,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
            )
            iter_ckpt = self.output_dir / f"iter_{self.iteration:04d}.pt"
            save_checkpoint(
                iter_ckpt,
                self.model,
                meta,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
            )

            eval_score = eval_metrics.get("eval_score_rate")
            if not best_path.exists() or (
                eval_score is not None and eval_score >= self.best_eval_win_rate
            ):
                if eval_score is not None:
                    self.best_eval_win_rate = eval_score
                    meta = self._build_metadata(notes=f"Best checkpoint (eval score={eval_score:.3f})")
                save_checkpoint(
                    best_path,
                    self.model,
                    meta,
                    optimizer=self.optimizer,
                    scheduler=self.scheduler,
                )

            if len(self.replay_buffer) > 0:
                self.replay_buffer.save(buffer_path)
            metrics_path.write_text(
                json.dumps(
                    {
                        "config": self.config.to_dict(),
                        "history": self.metrics_history,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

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

        # Ensure checkpoints exist even if immediately cancelled before iter 1
        if not latest_path.exists():
            save_checkpoint(
                latest_path,
                self.model,
                self._build_metadata(notes="Initial snapshot"),
                optimizer=self.optimizer,
                scheduler=self.scheduler,
            )
        if not best_path.exists():
            save_checkpoint(
                best_path,
                self.model,
                self._build_metadata(notes="Initial snapshot"),
                optimizer=self.optimizer,
                scheduler=self.scheduler,
            )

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
