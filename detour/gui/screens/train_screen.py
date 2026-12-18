"""Live Reinforcement Learning Training Studio screen."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any
import pygame

from detour.gui.screens.base import Screen
from detour.gui.theme import PALETTE, FontManager, draw_badge, draw_rounded_panel, render_text_clipped
from detour.gui.widgets import Button, CycleSelector, draw_line_chart
from detour.gui.workers import AsyncJob
from detour.neural import (
    SelfPlayTrainer,
    TrainingConfig,
    TrainingRunResult,
    get_training_profile,
    list_checkpoints,
)


class TrainScreen(Screen):
    """Interactive RL studio for launching, monitoring, safely stopping, and resuming self-play runs."""

    screen_id = "train"

    def __init__(self, app) -> None:
        super().__init__(app)
        self.train_job: AsyncJob[TrainingRunResult] = AsyncJob("rl-train")
        self.history: list[dict[str, Any]] = []
        self.checkpoints: list[tuple[Path, Any]] = []
        self.status_text: str = "Select a training profile or resume an existing checkpoint."

        self.sel_profile = CycleSelector(
            pygame.Rect(0, 0, 260, 44),
            "Training Profile",
            [
                ("smoke_test", "Quick Smoke Test (fast)"),
                ("short_experiment", "Short Experiment"),
                ("extended", "Extended Session"),
                ("overnight", "Overnight Training"),
            ],
            selected_index=0,
        )
        self.sel_board = CycleSelector(
            pygame.Rect(0, 0, 126, 44),
            "Board Size",
            [(str(n), f"{n} x {n}") for n in (4, 5, 6, 7)],
            selected_index=1,  # 5x5 default for smoke_test
        )
        self.sel_arch = CycleSelector(
            pygame.Rect(0, 0, 126, 44),
            "Architecture",
            [("tiny", "Tiny"), ("compact", "Compact"), ("standard", "Standard"), ("large", "Large")],
            selected_index=0,
        )
        self.sel_iters = CycleSelector(
            pygame.Rect(0, 0, 126, 44),
            "Iterations",
            [(str(k), str(k)) for k in (2, 5, 10, 25, 50, 100, 200)],
            selected_index=0,
        )
        self.sel_games = CycleSelector(
            pygame.Rect(0, 0, 126, 44),
            "Games / Iter",
            [(str(k), str(k)) for k in (4, 8, 16, 32, 64, 96)],
            selected_index=0,
        )
        self.sel_sims = CycleSelector(
            pygame.Rect(0, 0, 126, 44),
            "MCTS Sims",
            [(str(k), str(k)) for k in (16, 32, 48, 64, 96, 160)],
            selected_index=0,
        )
        self.sel_device = CycleSelector(
            pygame.Rect(0, 0, 126, 44),
            "Compute Device",
            [("auto", "Auto"), ("cuda", "CUDA"), ("cpu", "CPU")],
            selected_index=0,
        )
        self.sel_resume = CycleSelector(
            pygame.Rect(0, 0, 260, 44),
            "Resume Checkpoint (Optional)",
            [("", "Start Fresh Model")],
            selected_index=0,
        )

        self.btn_start = Button(pygame.Rect(0, 0, 126, 36), "Start Training", variant="success")
        self.btn_stop = Button(pygame.Rect(0, 0, 126, 36), "Safe Stop", variant="danger")
        self.btn_refresh = Button(pygame.Rect(0, 0, 260, 30), "Refresh Checkpoints", font_size=12)

        self._left_rect = pygame.Rect(0, 0, 292, 700)
        self._kpi_rect = pygame.Rect(0, 0, 900, 88)
        self._loss_chart = pygame.Rect(0, 0, 440, 260)
        self._eval_chart = pygame.Rect(0, 0, 440, 260)
        self._ckpt_table = pygame.Rect(0, 0, 900, 220)

        self._apply_profile_defaults()
        self._refresh_checkpoints()

    def _apply_profile_defaults(self) -> None:
        cfg = get_training_profile(self.sel_profile.value)
        self.sel_board.set_value(str(cfg.board_size))
        self.sel_arch.set_value(cfg.architecture_preset)
        self.sel_iters.set_value(str(cfg.iterations))
        self.sel_games.set_value(str(cfg.games_per_iteration))
        self.sel_sims.set_value(str(cfg.mcts_simulations))

    def _refresh_checkpoints(self) -> None:
        self.checkpoints = list_checkpoints(self.app.paths.checkpoints_dir)
        opts = [("", "Start Fresh Model")]
        for p, meta in self.checkpoints:
            tag = f"it={meta.iteration}"
            opts.append((str(p), f"{p.parent.name}/{p.name} ({meta.game_config.board_size}x{meta.game_config.board_size}, {tag})"))
        self.sel_resume.set_options(opts, keep_value=True)

    def on_enter(self) -> None:
        self._refresh_checkpoints()

    def _start_training(self) -> None:
        if self.train_job.is_running:
            return
        base_cfg: TrainingConfig = get_training_profile(
            self.sel_profile.value, board_size=int(self.sel_board.value)
        )
        base_cfg.architecture_preset = self.sel_arch.value
        base_cfg.iterations = int(self.sel_iters.value)
        base_cfg.games_per_iteration = int(self.sel_games.value)
        base_cfg.mcts_simulations = int(self.sel_sims.value)
        base_cfg.device = self.sel_device.value

        resume_val = self.sel_resume.value
        resume_path = Path(resume_val) if resume_val else None
        if resume_path is not None and resume_path.exists():
            run_dir = resume_path.parent
        else:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            run_dir = (
                self.app.paths.checkpoints_dir
                / f"{base_cfg.profile_name}_{base_cfg.board_size}x{base_cfg.board_size}_{ts}"
            )
            resume_path = None

        self.history = []
        self.status_text = f"Training started -> {run_dir.name} ({base_cfg.device})"

        def _work(cancel_tok, progress_cb) -> TrainingRunResult:
            trainer = SelfPlayTrainer(base_cfg, run_dir, resume_from=resume_path)
            if trainer.metrics_history:
                progress_cb(list(trainer.metrics_history))

            def _on_iter(_rec: dict[str, Any]) -> None:
                progress_cb(list(trainer.metrics_history))

            return trainer.run(
                additional_iterations=base_cfg.iterations,
                cancel_token=cancel_tok,
                progress_callback=_on_iter,
            )

        self.train_job.start(_work)

    def _layout(self, w: int, h: int) -> None:
        top_y = 66
        pad = 14
        left_w = 292
        self._left_rect = pygame.Rect(pad, top_y, left_w, h - top_y - pad)

        lx = self._left_rect.x + 14
        ly = self._left_rect.y + 14
        lw = self._left_rect.width - 28
        half_w = (lw - 8) // 2

        self.sel_profile.rect = pygame.Rect(lx, ly, lw, 44)
        ly += 52
        self.sel_board.rect = pygame.Rect(lx, ly, half_w, 44)
        self.sel_arch.rect = pygame.Rect(lx + half_w + 8, ly, half_w, 44)
        ly += 52
        self.sel_iters.rect = pygame.Rect(lx, ly, half_w, 44)
        self.sel_games.rect = pygame.Rect(lx + half_w + 8, ly, half_w, 44)
        ly += 52
        self.sel_sims.rect = pygame.Rect(lx, ly, half_w, 44)
        self.sel_device.rect = pygame.Rect(lx + half_w + 8, ly, half_w, 44)
        ly += 54
        self.sel_resume.rect = pygame.Rect(lx, ly, lw, 44)
        ly += 56
        self.btn_start.rect = pygame.Rect(lx, ly, half_w, 36)
        self.btn_stop.rect = pygame.Rect(lx + half_w + 8, ly, half_w, 36)
        ly += 46
        self.btn_refresh.rect = pygame.Rect(lx, ly, lw, 30)

        # Right monitoring area
        rx = self._left_rect.right + pad
        rw = max(420, w - rx - pad)
        self._kpi_rect = pygame.Rect(rx, top_y, rw, 84)
        chart_y = self._kpi_rect.bottom + 12
        chart_h = max(210, (h - chart_y - pad - 12) // 2)
        chart_w = (rw - 12) // 2
        self._loss_chart = pygame.Rect(rx, chart_y, chart_w, chart_h)
        self._eval_chart = pygame.Rect(rx + chart_w + 12, chart_y, rw - chart_w - 12, chart_h)
        self._ckpt_table = pygame.Rect(rx, self._loss_chart.bottom + 12, rw, max(140, h - self._loss_chart.bottom - pad - 12))

    def handle_event(self, event: pygame.event.Event) -> None:
        if self.handle_header_event(event):
            return
        running = self.train_job.is_running
        for sel in (
            self.sel_profile,
            self.sel_board,
            self.sel_arch,
            self.sel_iters,
            self.sel_games,
            self.sel_sims,
            self.sel_device,
            self.sel_resume,
        ):
            sel.enabled = not running

        if self.sel_profile.handle_event(event):
            self._apply_profile_defaults()
        self.sel_board.handle_event(event)
        self.sel_arch.handle_event(event)
        self.sel_iters.handle_event(event)
        self.sel_games.handle_event(event)
        self.sel_sims.handle_event(event)
        self.sel_device.handle_event(event)
        self.sel_resume.handle_event(event)

        self.btn_start.enabled = not running
        self.btn_stop.enabled = running
        if self.btn_start.handle_event(event):
            self._start_training()
            return
        if self.btn_stop.handle_event(event):
            self.train_job.cancel()
            self.status_text = "Safe stop requested — saving checkpoint before exit..."
            return
        if self.btn_refresh.handle_event(event):
            self._refresh_checkpoints()

    def update(self, dt: float) -> None:
        prog = self.train_job.progress
        if isinstance(prog, list) and len(prog) >= len(self.history):
            self.history = prog

        done, res, err = self.train_job.consume_if_done()
        if done:
            self._refresh_checkpoints()
            if err:
                self.status_text = f"Training error: {err.splitlines()[0]}"
            elif res is not None:
                self.history = res.metrics_history
                self.app.settings.default_checkpoint = str(res.best_checkpoint)
                tag = "interrupted safely" if res.interrupted else "completed"
                self.status_text = (
                    f"Run {tag}: {res.iterations_completed} iters, {res.total_games} games -> "
                    f"{res.latest_checkpoint.name}"
                )

    def _draw_kpis(self, surface: pygame.Surface, fonts: FontManager) -> None:
        rect = self._kpi_rect
        draw_rounded_panel(surface, rect, fill=PALETTE.surface, border=PALETTE.border, radius=12)
        last = self.history[-1] if self.history else None

        cards = [
            ("Iteration", str(last["iteration"]) if last else "0"),
            ("Total Games", str(last["total_games"]) if last else "0"),
            ("Policy Loss", f"{last['policy_loss']:.4f}" if last else "-"),
            ("Value Loss", f"{last['value_loss']:.4f}" if last else "-"),
            (
                "Eval Win Rate",
                f"{last['eval_win_rate'] * 100:.1f}%"
                if last and last.get("eval_win_rate") is not None
                else "-",
            ),
            (
                "Throughput",
                f"{last['samples_per_sec']:.0f} samp/s" if last else "-",
            ),
            (
                "Hardware",
                f"CPU {last['cpu_percent']:.0f}% | GPU {last['gpu_mem_mb']:.0f}MB"
                if last
                else self.app.hardware_badge_text,
            ),
        ]
        cw = rect.width // len(cards)
        lbl_f = fonts.get(11)
        val_f = fonts.get(14, bold=True, mono=True)
        for i, (k, v) in enumerate(cards):
            cx = rect.x + i * cw + 12
            if i > 0:
                pygame.draw.line(surface, PALETTE.border, (rect.x + i * cw, rect.y + 14), (rect.x + i * cw, rect.bottom - 14), 1)
            surface.blit(lbl_f.render(k, True, PALETTE.text_dim), (cx, rect.y + 14))
            render_text_clipped(surface, val_f, v, PALETTE.text, (cx, rect.y + 38), cw - 18)

    def _draw_checkpoints_table(self, surface: pygame.Surface, fonts: FontManager) -> None:
        rect = self._ckpt_table
        draw_rounded_panel(surface, rect, fill=PALETTE.surface, border=PALETTE.border, radius=12)
        x, y, w = rect.x + 14, rect.y + 12, rect.width - 28
        surface.blit(
            fonts.get(14, bold=True).render(
                f"Saved Checkpoints ({len(self.checkpoints)})", True, PALETTE.text
            ),
            (x, y),
        )
        y += 28
        cols = [
            ("Checkpoint", 0.34),
            ("Board", 0.10),
            ("Arch", 0.12),
            ("Iter", 0.08),
            ("Games", 0.10),
            ("Best Eval", 0.12),
            ("Status", 0.14),
        ]
        hf = fonts.get(11, bold=True)
        cx = x
        for name, frac in cols:
            surface.blit(hf.render(name, True, PALETTE.text_dim), (cx, y))
            cx += int(w * frac)
        y += 18
        pygame.draw.line(surface, PALETTE.border, (x, y), (x + w, y), 1)
        y += 6

        if not self.checkpoints:
            surface.blit(
                fonts.get(12).render("No checkpoints saved yet. Start a Quick Smoke Test to generate one.", True, PALETTE.text_dim),
                (x, y + 8),
            )
            return

        mono = fonts.get(12, mono=True)
        for p, meta in self.checkpoints[:8]:
            if y + 22 > rect.bottom - 8:
                break
            vals = [
                f"{p.parent.name}/{p.name}",
                f"{meta.game_config.board_size}x{meta.game_config.board_size}",
                meta.network_config.preset_name,
                str(meta.iteration),
                str(meta.total_games),
                f"{meta.best_eval_win_rate * 100:.0f}%",
                "TRAINED" if meta.is_trained else "UNTRAINED",
            ]
            cx = x
            for (val, (_, frac)) in zip(vals, cols):
                col = (
                    PALETTE.success
                    if val == "TRAINED"
                    else (PALETTE.warning if val == "UNTRAINED" else PALETTE.text)
                )
                render_text_clipped(surface, mono, val, col, (cx, y), int(w * frac) - 8)
                cx += int(w * frac)
            y += 22

    def draw(self, surface: pygame.Surface, fonts: FontManager) -> None:
        w, h = surface.get_size()
        self._layout(w, h)
        surface.fill(PALETTE.bg)
        self.draw_header(surface, fonts)

        draw_rounded_panel(surface, self._left_rect, fill=PALETTE.surface, border=PALETTE.border, radius=12)
        for widget in (
            self.sel_profile,
            self.sel_board,
            self.sel_arch,
            self.sel_iters,
            self.sel_games,
            self.sel_sims,
            self.sel_device,
            self.sel_resume,
            self.btn_start,
            self.btn_stop,
            self.btn_refresh,
        ):
            widget.draw(surface, fonts)

        lx = self._left_rect.x + 14
        lw = self._left_rect.width - 28
        if self.train_job.is_running:
            draw_badge(surface, fonts, "TRAINING ACTIVE", (lx, self.btn_refresh.rect.bottom + 14), bg=PALETTE.success, fg=(10, 20, 14), size=11)
        render_text_clipped(
            surface, fonts.get(11), self.status_text, PALETTE.text_muted, (lx, self._left_rect.bottom - 28), lw
        )

        self._draw_kpis(surface, fonts)

        p_losses = [float(r["policy_loss"]) for r in self.history]
        v_losses = [float(r["value_loss"]) for r in self.history]
        draw_line_chart(
            surface,
            fonts,
            self._loss_chart,
            "Training Losses (Cross-Entropy Policy & MSE Value)",
            [
                ("Policy Loss", p_losses, PALETTE.p0),
                ("Value Loss", v_losses, PALETTE.p1),
            ],
            y_min_fixed=0.0,
        )

        eval_wr = [float(r["eval_win_rate"]) for r in self.history if r.get("eval_win_rate") is not None]
        draw_r = [float(r["self_play_draw_rate"]) for r in self.history]
        draw_line_chart(
            surface,
            fonts,
            self._eval_chart,
            "Evaluation Win Rate & Self-Play Draw Rate",
            [
                ("Eval Win Rate", eval_wr, PALETTE.success),
                ("Draw Rate", draw_r, PALETTE.warning),
            ],
            y_min_fixed=0.0,
            y_max_fixed=1.0,
        )

        self._draw_checkpoints_table(surface, fonts)
