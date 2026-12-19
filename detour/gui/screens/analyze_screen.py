"""Analyze & Exact Solver Studio: interactive board editor, live exact proofs, and AI evaluation."""

from __future__ import annotations

import pygame

from detour.agents import AGENT_CATALOG, DIFFICULTY_BUDGETS, AgentDecision, create_agent
from detour.engine import Action, ActionType, GameConfig, GameState
from detour.gui.analysis_panel import draw_analysis_panel
from detour.gui.board_view import BoardView, draw_player_banner
from detour.gui.screens.base import Screen
from detour.gui.theme import PALETTE, FontManager, draw_badge, draw_rounded_panel, render_text_clipped
from detour.gui.widgets import Button, CycleSelector, ToggleSwitch
from detour.gui.workers import AsyncJob
from detour.neural.checkpoint import list_checkpoints
from detour.solver import ExactOutcome, ExactSolveResult, ExactSolver, SolvedPositionDB


class AnalyzeScreen(Screen):
    """Research studio for inspecting positions, running ExactSolver proofs, and comparing agents."""

    screen_id = "analyze"

    def __init__(self, app) -> None:
        super().__init__(app)
        self.board_view = BoardView()
        self.solver_job: AsyncJob[ExactSolveResult] = AsyncJob("exact-solver")
        self.eval_job: AsyncJob[AgentDecision] = AsyncJob("agent-eval")

        self.config = GameConfig(board_size=3, walls_per_player=1, max_plies=8)
        self.state = GameState.initial(self.config)
        self.solver_result: ExactSolveResult | None = None
        self.agent_decision: AgentDecision | None = None
        self.status_text: str = "Ready. Use presets or edit board, then run Exact Solver or Evaluate Agent."

        # Left panel controls
        self.sel_preset = CycleSelector(
            pygame.Rect(0, 0, 240, 44),
            "Board Preset",
            [
                ("2_0_8", "2x2 | 0 walls | 8 plies"),
                ("3_0_8", "3x3 | 0 walls | 8 plies"),
                ("3_1_8", "3x3 | 1 wall  | 8 plies"),
                ("3_2_8", "3x3 | 2 walls | 8 plies"),
                ("3_3_8", "3x3 | 3 walls | 8 plies"),
                ("4_0_10", "4x4 | 0 walls | 10 plies"),
                ("4_1_8", "4x4 | 1 wall  | 8 plies"),
                ("5_3_40", "5x5 | 3 walls | 40 plies"),
                ("7_8_200", "7x7 | 8 walls | 200 plies"),
            ],
            selected_index=2,
        )
        self.sel_edit_mode = CycleSelector(
            pygame.Rect(0, 0, 240, 44),
            "Board Interaction Mode",
            [
                ("play", "Play Legal Move / Wall"),
                ("wall", "Edit: Toggle Walls"),
                ("p0", "Edit: Move P1 Pawn"),
                ("p1", "Edit: Move P2 Pawn"),
            ],
            selected_index=0,
        )
        self.sel_turn = CycleSelector(
            pygame.Rect(0, 0, 116, 44),
            "Side to Move",
            [("0", "Player 1"), ("1", "Player 2")],
            selected_index=0,
        )
        self.sel_solver_budget = CycleSelector(
            pygame.Rect(0, 0, 116, 44),
            "Solver Budget",
            [
                ("50000", "50k / 2s"),
                ("250000", "250k / 5s"),
                ("1000000", "1M / 12s"),
            ],
            selected_index=1,
        )
        self.tog_dtw = ToggleSwitch(pygame.Rect(0, 0, 240, 26), "Compute Exact DTW", value=True)
        self.tog_db = ToggleSwitch(pygame.Rect(0, 0, 240, 26), "Save/Use Solved DB", value=True)
        self.tog_paths = ToggleSwitch(pygame.Rect(0, 0, 240, 26), "Structural Paths", value=True)

        self.btn_solve = Button(pygame.Rect(0, 0, 116, 34), "Run Solver", variant="success")
        self.btn_stop = Button(pygame.Rect(0, 0, 116, 34), "Cancel", variant="danger")
        self.btn_reset = Button(pygame.Rect(0, 0, 116, 30), "Reset Board", font_size=12)
        self.btn_apply_opt = Button(pygame.Rect(0, 0, 116, 30), "Play Optimal", font_size=12)

        self.sel_agent = CycleSelector(
            pygame.Rect(0, 0, 240, 44),
            "Compare with AI Agent",
            [(s.agent_id, s.display_name) for s in AGENT_CATALOG],
            selected_index=2,  # V2 Minimax
        )
        self.sel_ckpt = CycleSelector(
            pygame.Rect(0, 0, 240, 44),
            "Checkpoint (V4 / V5)",
            [("", "None (Untrained / Fallback)")],
            selected_index=0,
        )
        self.btn_eval = Button(pygame.Rect(0, 0, 240, 34), "Evaluate Position with AI", variant="primary")

        self._left_rect = pygame.Rect(0, 0, 276, 700)
        self._right_rect = pygame.Rect(0, 0, 340, 700)
        self._solver_card = pygame.Rect(0, 0, 340, 210)
        self._agent_card = pygame.Rect(0, 0, 340, 400)
        self._p1_banner = pygame.Rect(0, 0, 520, 48)
        self._p0_banner = pygame.Rect(0, 0, 520, 48)

    def on_enter(self) -> None:
        opts = [("", "None (Untrained / Fallback)")]
        for p, meta in list_checkpoints(self.app.paths.checkpoints_dir):
            opts.append((str(p), f"{p.parent.name}/{p.name} ({meta.game_config.board_size}x{meta.game_config.board_size})"))
        self.sel_ckpt.set_options(opts, keep_value=True)

    def on_leave(self) -> None:
        self.solver_job.cancel()
        self.eval_job.cancel()

    def _apply_preset(self) -> None:
        self.solver_job.cancel()
        self.eval_job.cancel()
        n_s, w_s, p_s = self.sel_preset.value.split("_")
        self.config = GameConfig(
            board_size=int(n_s),
            walls_per_player=int(w_s),
            max_plies=int(p_s),
        )
        self.state = GameState.initial(self.config)
        self.sel_turn.set_value(str(self.state.current_player))
        self.solver_result = None
        self.agent_decision = None
        self.status_text = f"Loaded {self.config.board_size}x{self.config.board_size} preset."

    def _start_exact_solver(self) -> None:
        if self.solver_job.is_running:
            return
        state_snap = self.state
        max_nodes = int(self.sel_solver_budget.value)
        time_lim = {50000: 2.0, 250000: 5.0, 1000000: 12.0}.get(max_nodes, 5.0)
        compute_dtw = self.tog_dtw.value
        use_db = self.tog_db.value
        db_path = self.app.paths.solved_db_dir / "solved_positions.sqlite"

        def _work(cancel_tok, _prog) -> ExactSolveResult:
            db = SolvedPositionDB(db_path) if use_db else None
            solver = ExactSolver(use_symmetry=True, database=db)
            return solver.solve(
                state_snap,
                max_nodes=max_nodes,
                time_limit_s=time_lim,
                compute_dtw=compute_dtw,
                cancel_token=cancel_tok,
                persist_to_db=use_db,
            )

        self.status_text = "Running Exact Mathematical Solver..."
        self._solver_snapshot = state_snap
        self.solver_job.start(_work)

    def _start_agent_eval(self) -> None:
        if self.eval_job.is_running or self.state.is_terminal:
            return
        state_snap = self.state
        aid = self.sel_agent.value
        ckpt = self.sel_ckpt.value or None
        db_path = (
            self.app.paths.solved_db_dir / "solved_positions.sqlite"
            if self.tog_db.value
            else None
        )
        device = self.app.settings.preferred_device

        def _work(cancel_tok, _prog) -> AgentDecision:
            agent = create_agent(
                aid,
                board_size=state_snap.board_size,
                seed=42,
                checkpoint_path=ckpt,
                solved_db_path=db_path,
                device=device,
            )
            return agent.select_action(
                state_snap,
                budget=DIFFICULTY_BUDGETS["standard"],
                cancel_token=cancel_tok,
            )

        self.status_text = f"Evaluating position with {self.sel_agent.display}..."
        self._eval_snapshot = state_snap
        self.eval_job.start(_work)

    def _layout(self, w: int, h: int) -> None:
        top_y = 66
        pad = 14
        left_w = 276
        right_w = 340
        self._left_rect = pygame.Rect(pad, top_y, left_w, h - top_y - pad)
        self._right_rect = pygame.Rect(w - right_w - pad, top_y, right_w, h - top_y - pad)

        lx = self._left_rect.x + 14
        ly = self._left_rect.y + 12
        lw = self._left_rect.width - 28
        half_w = (lw - 8) // 2

        self.sel_preset.rect = pygame.Rect(lx, ly, lw, 44)
        ly += 50
        self.sel_edit_mode.rect = pygame.Rect(lx, ly, lw, 44)
        ly += 50
        self.sel_turn.rect = pygame.Rect(lx, ly, half_w, 44)
        self.sel_solver_budget.rect = pygame.Rect(lx + half_w + 8, ly, half_w, 44)
        ly += 52

        self.tog_dtw.rect = pygame.Rect(lx, ly, lw, 24)
        ly += 28
        self.tog_db.rect = pygame.Rect(lx, ly, lw, 24)
        ly += 28
        self.tog_paths.rect = pygame.Rect(lx, ly, lw, 24)
        ly += 34

        self.btn_solve.rect = pygame.Rect(lx, ly, half_w, 34)
        self.btn_stop.rect = pygame.Rect(lx + half_w + 8, ly, half_w, 34)
        ly += 42
        self.btn_reset.rect = pygame.Rect(lx, ly, half_w, 30)
        self.btn_apply_opt.rect = pygame.Rect(lx + half_w + 8, ly, half_w, 30)
        ly += 44

        self.sel_agent.rect = pygame.Rect(lx, ly, lw, 44)
        ly += 50
        self.sel_ckpt.rect = pygame.Rect(lx, ly, lw, 44)
        ly += 52
        self.btn_eval.rect = pygame.Rect(lx, ly, lw, 34)

        # Right panel split: Exact Solver Result card (top) + AI Analysis card (bottom)
        self._solver_card = pygame.Rect(self._right_rect.x, self._right_rect.y, right_w, 224)
        self._agent_card = pygame.Rect(
            self._right_rect.x,
            self._solver_card.bottom + 12,
            right_w,
            max(200, self._right_rect.bottom - self._solver_card.bottom - 12),
        )

        # Center board area
        cx = self._left_rect.right + pad
        cw = max(300, self._right_rect.left - pad - cx)
        bw = min(cw - 16, 580)
        bx = cx + (cw - bw) // 2
        self._p1_banner = pygame.Rect(bx, top_y + 4, bw, 48)
        self._p0_banner = pygame.Rect(bx, h - pad - 52, bw, 48)
        board_top = self._p1_banner.bottom + 8
        board_h = max(220, self._p0_banner.top - board_top - 8)
        self.board_view.set_rect(pygame.Rect(cx, board_top, cw, board_h), self.state.board_size)

    def _handle_board_edit_click(self, pos: tuple[int, int]) -> None:
        mode = self.sel_edit_mode.value
        act, cell = self.board_view.hit_test(pos, self.state)
        n = self.state.board_size

        if mode == "play":
            legal_act = self.board_view.handle_click(pos, self.state, interactive=True)
            if legal_act is not None:
                prev = self.state
                self.state = prev.apply_action(legal_act)
                self.board_view.notify_action_applied(prev, legal_act)
                self.sel_turn.set_value(str(self.state.current_player))
                self.solver_result = None
                self.agent_decision = None
            return

        if mode == "wall" and act is not None and act.kind is not ActionType.MOVE:
            h_w = self.state.h_walls
            v_w = self.state.v_walls
            if act.kind is ActionType.WALL_H:
                h_w ^= 1 << (act.row * n + act.col)
            else:
                v_w ^= 1 << (act.row * (n - 1) + act.col)
            try:
                self.state = GameState.custom(
                    self.config,
                    self.state.positions[0],
                    self.state.positions[1],
                    self.state.walls_remaining,
                    h_walls=h_w,
                    v_walls=v_w,
                    current_player=self.state.current_player,
                    ply=self.state.ply,
                )
                self.solver_result = None
                self.agent_decision = None
            except ValueError as exc:
                self.board_view.show_toast(str(exc), 2.0)
            return

        if mode in ("p0", "p1") and cell is not None:
            p0 = cell if mode == "p0" else self.state.positions[0]
            p1 = cell if mode == "p1" else self.state.positions[1]
            if p0 == p1:
                self.board_view.show_toast("Players cannot share a square.", 1.8)
                return
            try:
                self.state = GameState.custom(
                    self.config,
                    p0,
                    p1,
                    self.state.walls_remaining,
                    h_walls=self.state.h_walls,
                    v_walls=self.state.v_walls,
                    current_player=self.state.current_player,
                    ply=self.state.ply,
                )
                self.solver_result = None
                self.agent_decision = None
            except ValueError as exc:
                self.board_view.show_toast(str(exc), 2.0)

    def handle_event(self, event: pygame.event.Event) -> None:
        if self.handle_header_event(event):
            return
        if self.sel_preset.handle_event(event):
            self._apply_preset()
            return
        self.sel_edit_mode.handle_event(event)
        if self.sel_turn.handle_event(event):
            try:
                self.state = GameState.custom(
                    self.config,
                    self.state.positions[0],
                    self.state.positions[1],
                    self.state.walls_remaining,
                    h_walls=self.state.h_walls,
                    v_walls=self.state.v_walls,
                    current_player=int(self.sel_turn.value),
                    ply=self.state.ply,
                )
                self.solver_result = None
                self.agent_decision = None
            except ValueError:
                pass
        self.sel_solver_budget.handle_event(event)
        self.tog_dtw.handle_event(event)
        self.tog_db.handle_event(event)
        self.tog_paths.handle_event(event)
        self.sel_agent.handle_event(event)
        self.sel_ckpt.handle_event(event)

        if self.btn_solve.handle_event(event):
            self._start_exact_solver()
            return
        if self.btn_stop.handle_event(event):
            self.solver_job.cancel()
            self.eval_job.cancel()
            self.status_text = "Cancellation requested."
            return
        if self.btn_reset.handle_event(event):
            self._apply_preset()
            return
        if self.btn_apply_opt.handle_event(event):
            opt = self.solver_result.optimal_action if self.solver_result else None
            if opt is None and self.agent_decision is not None:
                opt = self.agent_decision.action
            if opt is not None and self.state.is_legal_action(opt):
                prev = self.state
                self.state = prev.apply_action(opt)
                self.board_view.notify_action_applied(prev, opt)
                self.sel_turn.set_value(str(self.state.current_player))
                self.solver_result = None
                self.agent_decision = None
            return
        if self.btn_eval.handle_event(event):
            self._start_agent_eval()
            return

        if event.type == pygame.MOUSEMOTION:
            self.board_view.update_hover(
                event.pos,
                self.state,
                interactive=(self.sel_edit_mode.value == "play"),
            )
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            self._handle_board_edit_click(event.pos)

    def update(self, dt: float) -> None:
        done_s, res_s, err_s = self.solver_job.consume_if_done()
        if done_s and getattr(self, "_solver_snapshot", None) is self.state and not self.solver_job.cancel_token.is_cancelled:
            if err_s:
                self.status_text = f"Solver error: {err_s.splitlines()[0]}"
            elif res_s is not None:
                self.solver_result = res_s
                self.status_text = res_s.notes

        done_e, res_e, err_e = self.eval_job.consume_if_done()
        if done_e and getattr(self, "_eval_snapshot", None) is self.state and not self.eval_job.cancel_token.is_cancelled:
            if err_e:
                self.status_text = f"Agent error: {err_e.splitlines()[0]}"
            elif res_e is not None:
                self.agent_decision = res_e
                self.status_text = f"Evaluated with {res_e.agent_id}: {self.state.describe_action(res_e.action, include_landing=True)}"

    def _draw_solver_card(self, surface: pygame.Surface, fonts: FontManager) -> None:
        rect = self._solver_card
        draw_rounded_panel(surface, rect, fill=PALETTE.surface, border=PALETTE.border, radius=12)
        x, y, w = rect.x + 14, rect.y + 12, rect.width - 28
        surface.blit(fonts.get(15, bold=True).render("Exact Mathematical Solver", True, PALETTE.text), (x, y))
        if self.solver_job.is_running:
            draw_badge(surface, fonts, "SOLVING", (rect.right - 84, y - 1), bg=PALETTE.success, fg=(10, 20, 14), size=11)
        y += 28

        res = self.solver_result
        if res is None:
            surface.blit(
                fonts.get(12).render("Click 'Run Solver' to attempt an exact proof.", True, PALETTE.text_dim),
                (x, y),
            )
            surface.blit(
                fonts.get(11).render("Returns UNKNOWN if budget is exhausted — never guesses.", True, PALETTE.text_dim),
                (x, y + 20),
            )
            return

        if res.outcome is ExactOutcome.EXACT_WIN:
            bg, fg = PALETTE.success, (10, 20, 16)
        elif res.outcome is ExactOutcome.EXACT_LOSS:
            bg, fg = PALETTE.danger, (25, 10, 12)
        elif res.outcome is ExactOutcome.EXACT_DRAW:
            bg, fg = PALETTE.warning, (24, 18, 8)
        else:
            bg, fg = (100, 116, 139), (245, 248, 252)

        br = draw_badge(surface, fonts, res.outcome.value, (x, y), bg=bg, fg=fg, size=12)
        if res.from_database:
            draw_badge(surface, fonts, "DB HIT", (br.right + 8, y), bg=PALETTE.accent, fg=(255, 255, 255), size=11)
        y = br.bottom + 10

        mono = fonts.get(12, mono=True)
        rows = [
            f"Optimal Action : {self.state.describe_action(res.optimal_action, include_landing=True) if res.optimal_action else 'None'}",
            f"Exact DTW      : {f'{res.distance_to_end_plies} plies' if res.distance_to_end_plies is not None else 'n/a'}",
            f"Nodes / Hits   : {res.nodes_explored:,} / {res.cache_hits:,}",
            f"Elapsed        : {res.elapsed_s * 1000.0:.2f} ms",
        ]
        for line in rows:
            render_text_clipped(surface, mono, line, PALETTE.text, (x, y), w)
            y += 19
        if res.principal_variation:
            pv = "PV: " + self.state.describe_variation(res.principal_variation[:7])
            render_text_clipped(surface, mono, pv, PALETTE.p0_light, (x, y + 2), w)

    def draw(self, surface: pygame.Surface, fonts: FontManager) -> None:
        w, h = surface.get_size()
        self._layout(w, h)
        surface.fill(PALETTE.bg)
        self.draw_header(surface, fonts)

        draw_rounded_panel(surface, self._left_rect, fill=PALETTE.surface, border=PALETTE.border, radius=12)
        for widget in (
            self.sel_preset,
            self.sel_edit_mode,
            self.sel_turn,
            self.sel_solver_budget,
            self.tog_dtw,
            self.tog_db,
            self.tog_paths,
            self.btn_solve,
            self.btn_stop,
            self.btn_reset,
            self.btn_apply_opt,
            self.sel_agent,
            self.sel_ckpt,
            self.btn_eval,
        ):
            widget.draw(surface, fonts)

        lx = self._left_rect.x + 14
        lw = self._left_rect.width - 28
        render_text_clipped(
            surface, fonts.get(11), self.status_text, PALETTE.text_muted, (lx, self._left_rect.bottom - 26), lw
        )

        # Center board & player banners
        draw_player_banner(
            surface,
            fonts,
            self._p1_banner,
            player_index=1,
            name="Player 2 (Top->Bottom)",
            walls_remaining=self.state.walls_remaining[1],
            max_walls=self.state.config.walls_per_player,
            shortest_dist=self.state.shortest_path_length(1),
            is_active=(not self.state.is_terminal and self.state.current_player == 1),
        )
        draw_player_banner(
            surface,
            fonts,
            self._p0_banner,
            player_index=0,
            name="Player 1 (Bottom->Top)",
            walls_remaining=self.state.walls_remaining[0],
            max_walls=self.state.config.walls_per_player,
            shortest_dist=self.state.shortest_path_length(0),
            is_active=(not self.state.is_terminal and self.state.current_player == 0),
        )

        highlight = (
            self.solver_result.optimal_action
            if self.solver_result and self.solver_result.optimal_action
            else (self.agent_decision.action if self.agent_decision else None)
        )
        self.board_view.draw(
            surface,
            fonts,
            self.state,
            interactive=(self.sel_edit_mode.value == "play"),
            show_shortest_paths=self.tog_paths.value,
            show_coordinates=True,
            highlight_action=highlight,
        )

        self._draw_solver_card(surface, fonts)
        draw_analysis_panel(
            surface,
            fonts,
            self._agent_card,
            self.state,
            self.agent_decision,
            decision_mover=self.state.current_player,
            is_thinking=self.eval_job.is_running,
        )
