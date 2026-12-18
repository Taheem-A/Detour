"""Benchmark & Tournament Runner + Visual Results Explorer screen."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any
import pygame

from detour.agents import AGENT_CATALOG, DIFFICULTY_BUDGETS, create_agent
from detour.benchmark import (
    AgentEntry,
    TournamentResult,
    TournamentRunner,
    export_tournament_csv,
    export_tournament_json,
    list_saved_benchmarks,
    load_benchmark_json,
)
from detour.engine import GameConfig
from detour.gui.screens.base import Screen
from detour.gui.theme import PALETTE, FontManager, draw_badge, draw_rounded_panel, render_text_clipped
from detour.gui.widgets import Button, CycleSelector, ToggleSwitch, draw_horizontal_bar_chart
from detour.gui.workers import AsyncJob
from detour.neural.checkpoint import list_checkpoints


class BenchmarkScreen(Screen):
    """Run reproducible round-robin tournaments, visualize Elo/CI rankings, and export CSV/JSON."""

    screen_id = "benchmarks"

    def __init__(self, app) -> None:
        super().__init__(app)
        self.job: AsyncJob[TournamentResult] = AsyncJob("benchmark")
        self.last_result: TournamentResult | None = None
        self.loaded_report: dict[str, Any] | None = None
        self.progress_tuple: tuple[int, int] = (0, 0)
        self.status_text: str = "Select 2+ agents and run a reproducible round-robin tournament."

        # Participant toggles for V0..V5
        self.agent_toggles: list[tuple[str, ToggleSwitch]] = []
        default_on = {"v0_random", "v1_heuristic", "v2_minimax", "v3_mcts"}
        for spec in AGENT_CATALOG:
            self.agent_toggles.append(
                (
                    spec.agent_id,
                    ToggleSwitch(
                        pygame.Rect(0, 0, 240, 24),
                        spec.display_name,
                        value=(spec.agent_id in default_on),
                    ),
                )
            )

        self.sel_board = CycleSelector(
            pygame.Rect(0, 0, 120, 44),
            "Board Size",
            [(str(n), f"{n} x {n}") for n in (4, 5, 6, 7)],
            selected_index=1,  # 5x5 default for snappy interactive tournaments
        )
        self.sel_walls = CycleSelector(
            pygame.Rect(0, 0, 120, 44),
            "Walls",
            [(str(w), str(w)) for w in (0, 2, 4, 6, 8)],
            selected_index=2,  # 4
        )
        self.sel_games = CycleSelector(
            pygame.Rect(0, 0, 120, 44),
            "Games / Pair",
            [(str(g), str(g)) for g in (2, 4, 6, 10, 20, 50, 100)],
            selected_index=1,  # 4
        )
        self.sel_budget = CycleSelector(
            pygame.Rect(0, 0, 120, 44),
            "Shared Ceilings",
            [
                ("fast", "Fast"),
                ("standard", "Standard"),
                ("strong", "Strong"),
            ],
            selected_index=0,
        )
        self.sel_ckpt = CycleSelector(
            pygame.Rect(0, 0, 250, 44),
            "Checkpoint (for V4 / V5)",
            [("", "None (Untrained / Fallback)")],
            selected_index=0,
        )
        self.sel_compare = CycleSelector(
            pygame.Rect(0, 0, 250, 44), "Compare V4 Checkpoint B", [("", "Disabled")],
        )
        self.sel_saved = CycleSelector(
            pygame.Rect(0, 0, 250, 44),
            "Inspect Saved Report",
            [("", "None")],
            selected_index=0,
        )

        self.btn_run = Button(pygame.Rect(0, 0, 120, 34), "Run Benchmark", variant="primary")
        self.btn_cancel = Button(pygame.Rect(0, 0, 120, 34), "Cancel", variant="danger")
        self.btn_export = Button(pygame.Rect(0, 0, 120, 30), "Export CSV/JSON", font_size=12)
        self.btn_load = Button(pygame.Rect(0, 0, 120, 30), "Load Selected", font_size=12)

        self._left_rect = pygame.Rect(0, 0, 286, 700)
        self._chart_rect = pygame.Rect(0, 0, 900, 260)
        self._table_rect = pygame.Rect(0, 0, 900, 360)
        self._refresh_lists()

    def _refresh_lists(self) -> None:
        ckpt_opts = [("", "None (Untrained / Fallback)")]
        for p, meta in list_checkpoints(self.app.paths.checkpoints_dir):
            ckpt_opts.append(
                (str(p), f"{p.parent.name}/{p.name} ({meta.game_config.board_size}x{meta.game_config.board_size})")
            )
        self.sel_ckpt.set_options(ckpt_opts, keep_value=True)
        self.sel_compare.set_options([("", "Disabled")] + ckpt_opts[1:], keep_value=True)

        rep_opts = [("", "None")]
        for p in list_saved_benchmarks(self.app.paths.exports_dir):
            rep_opts.append((str(p), p.name))
        self.sel_saved.set_options(rep_opts, keep_value=True)

    def on_enter(self) -> None:
        self._refresh_lists()

    def _start_benchmark(self) -> None:
        if self.job.is_running:
            return
        selected = [aid for aid, tog in self.agent_toggles if tog.value]
        alternate_checkpoint = self.sel_compare.value or None
        if len(selected) + bool(alternate_checkpoint) < 2:
            self.status_text = "Select at least 2 agents to run a tournament."
            return

        board_size = int(self.sel_board.value)
        walls = int(self.sel_walls.value)
        games_per_pair = int(self.sel_games.value)
        budget = DIFFICULTY_BUDGETS[self.sel_budget.value]
        ckpt = self.sel_ckpt.value or None
        device = self.app.settings.preferred_device
        gcfg = GameConfig(
            board_size=board_size,
            walls_per_player=walls,
            max_plies=max(40, board_size * 18),
        )

        spec_map = {s.agent_id: s.display_name for s in AGENT_CATALOG}
        entries = [
            AgentEntry(
                name=spec_map[aid],
                metadata={"agent_id": aid, "checkpoint": ckpt if aid in ("v4_neural_mcts", "v5_hybrid") else None, "device": device},
                factory=(
                    lambda seed, _aid=aid: create_agent(
                        _aid,
                        board_size=board_size,
                        seed=seed,
                        checkpoint_path=ckpt,
                        solved_db_path=None,
                        device=device,
                    )
                ),
            )
            for aid in selected
        ]

        if alternate_checkpoint:
            if alternate_checkpoint == ckpt and "v4_neural_mcts" in selected:
                self.status_text = "Choose a different checkpoint for V4-B."
                return
            entries.append(AgentEntry(
                name="V4-B - " + Path(alternate_checkpoint).name,
                factory=lambda seed: create_agent("v4_neural_mcts", board_size=board_size,
                                                 seed=seed, checkpoint_path=alternate_checkpoint, device=device),
                metadata={"agent_id": "v4_neural_mcts", "checkpoint": alternate_checkpoint, "device": device},
            ))

        self.progress_tuple = (0, (len(entries) * (len(entries) - 1) // 2) * games_per_pair)
        self.status_text = f"Running {self.progress_tuple[1]}-game tournament..."

        def _work(cancel_tok, progress_cb) -> TournamentResult:
            runner = TournamentRunner(
                gcfg, shared_budget=budget, base_seed=42, alternate_sides=True
            )

            def _on_game(done_i: int, tot: int, _rec) -> None:
                progress_cb((done_i, tot))

            anchor = entries[0].name
            return runner.run_round_robin(
                entries,
                games_per_pair=games_per_pair,
                title=f"Detour {board_size}x{board_size} Benchmark",
                anchor_agent=anchor,
                cancel_token=cancel_tok,
                progress_callback=_on_game,
            )

        self.job.start(_work)

    def _export_current(self) -> None:
        if self.last_result is None:
            self.status_text = "Run a tournament first before exporting."
            return
        self.app.paths.ensure_dirs()
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        stem = f"benchmark_{self.last_result.game_config.board_size}x{self.last_result.game_config.board_size}_{ts}"
        jp = export_tournament_json(self.last_result, self.app.paths.exports_dir / f"{stem}.json")
        export_tournament_csv(
            self.last_result,
            self.app.paths.exports_dir / f"{stem}_summary.csv",
            self.app.paths.exports_dir / f"{stem}_games.csv",
        )
        self._refresh_lists()
        self.status_text = f"Exported JSON & CSV -> exports/{jp.name}"

    def _layout(self, w: int, h: int) -> None:
        top_y = 66
        pad = 14
        left_w = 286
        self._left_rect = pygame.Rect(pad, top_y, left_w, h - top_y - pad)

        lx = self._left_rect.x + 14
        ly = self._left_rect.y + 32
        lw = self._left_rect.width - 28
        half_w = (lw - 8) // 2

        for _, tog in self.agent_toggles:
            tog.rect = pygame.Rect(lx, ly, lw, 24)
            ly += 28
        ly += 8

        self.sel_board.rect = pygame.Rect(lx, ly, half_w, 44)
        self.sel_walls.rect = pygame.Rect(lx + half_w + 8, ly, half_w, 44)
        ly += 52
        self.sel_games.rect = pygame.Rect(lx, ly, half_w, 44)
        self.sel_budget.rect = pygame.Rect(lx + half_w + 8, ly, half_w, 44)
        ly += 52
        self.sel_ckpt.rect = pygame.Rect(lx, ly, lw, 44)
        ly += 52
        self.sel_compare.rect = pygame.Rect(lx, ly, lw, 44)
        ly += 54

        self.btn_run.rect = pygame.Rect(lx, ly, half_w, 34)
        self.btn_cancel.rect = pygame.Rect(lx + half_w + 8, ly, half_w, 34)
        ly += 42
        self.btn_export.rect = pygame.Rect(lx, ly, half_w, 30)
        self.btn_load.rect = pygame.Rect(lx + half_w + 8, ly, half_w, 30)
        ly += 40
        self.sel_saved.rect = pygame.Rect(lx, ly, lw, 44)

        rx = self._left_rect.right + pad
        rw = max(440, w - rx - pad)
        self._chart_rect = pygame.Rect(rx, top_y, rw, 260)
        self._table_rect = pygame.Rect(
            rx,
            self._chart_rect.bottom + 14,
            rw,
            max(220, h - self._chart_rect.bottom - pad - 14),
        )

    def handle_event(self, event: pygame.event.Event) -> None:
        if self.handle_header_event(event):
            return
        running = self.job.is_running
        for _, tog in self.agent_toggles:
            tog.enabled = not running
            tog.handle_event(event)
        for sel in (self.sel_board, self.sel_walls, self.sel_games, self.sel_budget, self.sel_ckpt, self.sel_compare):
            sel.enabled = not running
            sel.handle_event(event)
        self.sel_saved.handle_event(event)

        self.btn_run.enabled = not running
        self.btn_cancel.enabled = running
        self.btn_export.enabled = (self.last_result is not None and not running)

        if self.btn_run.handle_event(event):
            self._start_benchmark()
            return
        if self.btn_cancel.handle_event(event):
            self.job.cancel()
            self.status_text = "Cancelling tournament..."
            return
        if self.btn_export.handle_event(event):
            self._export_current()
            return
        if self.btn_load.handle_event(event) and self.sel_saved.value:
            try:
                self.loaded_report = load_benchmark_json(self.sel_saved.value)
                self.last_result = None
                self.status_text = f"Loaded report: {Path(self.sel_saved.value).name}"
            except Exception as exc:
                self.status_text = f"Load failed: {exc}"

    def update(self, dt: float) -> None:
        prog = self.job.progress
        if isinstance(prog, tuple) and len(prog) == 2:
            self.progress_tuple = prog

        done, res, err = self.job.consume_if_done()
        if done:
            if err:
                self.status_text = f"Benchmark error: {err.splitlines()[0]}"
            elif res is not None:
                self.last_result = res
                self.loaded_report = res.to_dict()
                tag = "cancelled" if res.cancelled else "completed"
                self.status_text = (
                    f"Tournament {tag}: {len(res.games)} games in {res.duration_s:.1f}s."
                )

    def _draw_results_table(
        self, surface: pygame.Surface, fonts: FontManager, report: dict[str, Any] | None
    ) -> None:
        rect = self._table_rect
        draw_rounded_panel(surface, rect, fill=PALETTE.surface, border=PALETTE.border, radius=12)
        x, y, w = rect.x + 14, rect.y + 12, rect.width - 28

        title = report["title"] if report else "Tournament Standings & Metrics"
        surface.blit(fonts.get(15, bold=True).render(title, True, PALETTE.text), (x, y))
        y += 28

        if report is None or not report.get("summaries"):
            surface.blit(
                fonts.get(12).render("No tournament results yet. Click 'Run Benchmark' or load a saved JSON report.", True, PALETTE.text_dim),
                (x, y + 6),
            )
            return

        if report.get("budget_interpretation"):
            render_text_clipped(surface, fonts.get(11), "Shared ceilings do not indicate equal actual expenditure.", PALETTE.text_muted, (x, y), w)
            y += 18
        if report.get("budget_warning"):
            render_text_clipped(surface, fonts.get(11, bold=True), "NOTE: " + report["budget_warning"], PALETTE.warning, (x, y), w)
            y += 18

        cols = [
            ("Agent", 0.25),
            ("Elo", 0.09),
            ("W-D-L", 0.13),
            ("Score %", 0.10),
            ("95% CI", 0.14),
            ("Avg ms", 0.10),
            ("Nodes/s", 0.10),
            ("Plies", 0.09),
        ]
        hf = fonts.get(11, bold=True)
        cx = x
        for name, frac in cols:
            surface.blit(hf.render(name, True, PALETTE.text_dim), (cx, y))
            cx += int(w * frac)
        y += 18
        pygame.draw.line(surface, PALETTE.border, (x, y), (x + w, y), 1)
        y += 8

        mono = fonts.get(12, mono=True)
        for row in report["summaries"]:
            if y + 24 > rect.bottom - 30:
                break
            vals = [
                str(row["name"]),
                f"{row['elo']:.1f}",
                f"{row['wins']}-{row['draws']}-{row['losses']}",
                f"{row['score_rate'] * 100:.1f}%",
                f"[{row['score_ci_low'] * 100:.0f},{row['score_ci_high'] * 100:.0f}]%",
                f"{row['avg_decision_time_ms']:.1f}",
                f"{row['nodes_per_second']:.0f}",
                f"{row['avg_game_length_plies']:.1f}",
            ]
            cx = x
            for val, (_, frac) in zip(vals, cols):
                render_text_clipped(surface, mono, val, PALETTE.text, (cx, y), int(w * frac) - 6)
                cx += int(w * frac)
            y += 24

        # Resource footer
        ru = report.get("resource_usage", {})
        meta_line = (
            f"Config: {report['game_config']['board_size']}x{report['game_config']['board_size']} "
            f"w={report['game_config']['walls_per_player']} | Games={len(report.get('games', []))} | "
            f"RSS={ru.get('process_rss_mb', '?')}MB | Seed={report.get('base_seed')}"
        )
        render_text_clipped(surface, fonts.get(11, mono=True), meta_line, PALETTE.text_dim, (x, rect.bottom - 24), w)

    def draw(self, surface: pygame.Surface, fonts: FontManager) -> None:
        w, h = surface.get_size()
        self._layout(w, h)
        surface.fill(PALETTE.bg)
        self.draw_header(surface, fonts)

        draw_rounded_panel(surface, self._left_rect, fill=PALETTE.surface, border=PALETTE.border, radius=12)
        surface.blit(
            fonts.get(13, bold=True).render("Participants", True, PALETTE.text),
            (self._left_rect.x + 14, self._left_rect.y + 10),
        )
        for _, tog in self.agent_toggles:
            tog.draw(surface, fonts)
        for widget in (
            self.sel_board,
            self.sel_walls,
            self.sel_games,
            self.sel_budget,
            self.sel_ckpt,
            self.sel_compare,
            self.btn_run,
            self.btn_cancel,
            self.btn_export,
            self.btn_load,
            self.sel_saved,
        ):
            widget.draw(surface, fonts)

        lx = self._left_rect.x + 14
        lw = self._left_rect.width - 28
        if self.job.is_running:
            done_g, tot_g = self.progress_tuple
            py = self.sel_saved.rect.bottom + 14
            draw_badge(surface, fonts, f"GAME {done_g}/{tot_g}", (lx, py), bg=PALETTE.accent, fg=(255, 255, 255), size=11)
            bar_r = pygame.Rect(lx, py + 28, lw, 8)
            pygame.draw.rect(surface, (28, 35, 48), bar_r, border_radius=4)
            frac = done_g / max(1, tot_g)
            pygame.draw.rect(surface, PALETTE.accent_hover, pygame.Rect(lx, py + 28, int(lw * frac), 8), border_radius=4)

        render_text_clipped(
            surface, fonts.get(11), self.status_text, PALETTE.text_muted, (lx, self._left_rect.bottom - 26), lw
        )

        # Visual Elo Chart
        report = self.loaded_report
        bar_items = []
        colors = [PALETTE.success, PALETTE.p0, PALETTE.p1, PALETTE.violet, PALETTE.accent, PALETTE.text_muted]
        if report and report.get("summaries"):
            for i, row in enumerate(report["summaries"]):
                bar_items.append(
                    (
                        str(row["name"]),
                        float(row["elo"]),
                        f"{row['elo']:.0f} Elo",
                        colors[i % len(colors)],
                    )
                )
        draw_horizontal_bar_chart(
            surface,
            fonts,
            self._chart_rect,
            "Relative Elo Ranking (Regularized Bradley-Terry MLE)",
            bar_items,
            min_val=min((it[1] for it in bar_items), default=800.0) - 80.0,
            max_val=max((it[1] for it in bar_items), default=1200.0) + 60.0,
        )
        self._draw_results_table(surface, fonts, report)
