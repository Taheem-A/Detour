"""Play and Spectate screen with full Human/AI modes, replay controls, and live AI analysis."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import time
import pygame

from detour.agents import (
    AGENT_CATALOG,
    DIFFICULTY_BUDGETS,
    Agent,
    AgentDecision,
    SearchBudget,
    create_agent,
)
from detour.engine import Action, GameConfig, GameState, Outcome, ReplayRecord
from detour.gui.analysis_panel import draw_analysis_panel
from detour.gui.board_view import BoardView, draw_player_banner
from detour.gui.screens.base import Screen
from detour.gui.theme import PALETTE, FontManager, draw_badge, draw_rounded_panel, render_text_clipped
from detour.gui.widgets import Button, CycleSelector, ToggleSwitch
from detour.gui.workers import AsyncJob
from detour.neural.checkpoint import list_checkpoints


_CONTROLLER_OPTIONS: list[tuple[str, str]] = [("human", "Human")] + [
    (spec.agent_id, spec.display_name) for spec in AGENT_CATALOG
]

_AI_ONLY_OPTIONS: list[tuple[str, str]] = [
    (spec.agent_id, spec.display_name) for spec in AGENT_CATALOG
]

_DIFFICULTY_OPTIONS: list[tuple[str, str]] = [
    ("fast", "Fast (0.35s / d2)"),
    ("standard", "Standard (1.2s / d3)"),
    ("strong", "Strong (3.0s / d5)"),
    ("research", "Research (6.0s / d6)"),
]


class PlayScreen(Screen):
    """Interactive gameplay and AI-vs-AI spectator screen."""

    def __init__(self, app, *, spectate_mode: bool = False) -> None:
        super().__init__(app)
        self.spectate_mode = spectate_mode
        self.screen_id = "spectate" if spectate_mode else "play"

        self.board_view = BoardView()
        self.ai_job: AsyncJob[tuple[GameState, AgentDecision]] = AsyncJob("ai-move")
        self._agents: dict[int, Agent | None] = {0: None, 1: None}

        # Match & replay state
        self.config = GameConfig(
            board_size=app.settings.default_board_size,
            walls_per_player=app.settings.default_walls_per_player,
            max_plies=app.settings.default_max_plies,
        )
        self.states: list[GameState] = [GameState.initial(self.config)]
        self.actions: list[Action] = []
        self.decisions: list[AgentDecision | None] = [None]
        self.decision_movers: list[int | None] = [None]
        self.view_index: int = 0  # == len(states) - 1 when viewing live
        self.replay = ReplayRecord(config=self.config)
        self.replay_loaded = False

        self.paused: bool = False
        self._next_ai_allowed_t: float = 0.0
        self._status_msg: str = ""
        self._status_expire_t: float = 0.0

        # Left sidebar controls (positioned dynamically on layout)
        self.sel_p0 = CycleSelector(
            pygame.Rect(0, 0, 240, 44),
            "Player 1 (Amber, Bottom->Top)",
            _AI_ONLY_OPTIONS if spectate_mode else _CONTROLLER_OPTIONS,
            selected_index=2 if spectate_mode else 0,
        )
        self.sel_p1 = CycleSelector(
            pygame.Rect(0, 0, 240, 44),
            "Player 2 (Teal, Top->Bottom)",
            _AI_ONLY_OPTIONS if spectate_mode else _CONTROLLER_OPTIONS,
            selected_index=3 if spectate_mode else 2,
        )
        self.sel_board = CycleSelector(
            pygame.Rect(0, 0, 115, 44),
            "Board Size",
            [(str(n), f"{n} x {n}") for n in (3, 4, 5, 6, 7, 8, 9)],
            selected_index=4,  # 7x7
        )
        self.sel_walls = CycleSelector(
            pygame.Rect(0, 0, 115, 44),
            "Walls / Player",
            [(str(w), str(w)) for w in (0, 2, 4, 6, 8, 10, 12)],
            selected_index=4,  # 8
        )
        self.sel_max_plies = CycleSelector(
            pygame.Rect(0, 0, 115, 44),
            "Max Plies",
            [(str(p), str(p)) for p in (40, 80, 120, 200, 300)],
            selected_index=3,  # 200
        )
        self.sel_start = CycleSelector(
            pygame.Rect(0, 0, 115, 44),
            "First Mover",
            [("0", "Player 1"), ("1", "Player 2")],
            selected_index=0,
        )
        self.sel_budget = CycleSelector(
            pygame.Rect(0, 0, 240, 44),
            "AI Budget / Difficulty",
            _DIFFICULTY_OPTIONS,
            selected_index=1,
        )
        self.sel_ckpt = CycleSelector(
            pygame.Rect(0, 0, 240, 44),
            "Neural Checkpoint (V4 / V5)",
            [("", "None (Untrained / Fallback)")],
            selected_index=0,
        )

        self.tog_paths = ToggleSwitch(
            pygame.Rect(0, 0, 240, 26), "Structural Paths", value=app.settings.show_shortest_paths
        )
        self.tog_analysis = ToggleSwitch(
            pygame.Rect(0, 0, 240, 26), "Analysis Panel", value=app.settings.show_analysis_panel
        )

        self.btn_new = Button(pygame.Rect(0, 0, 116, 34), "New Game", variant="primary")
        self.btn_pause = Button(pygame.Rect(0, 0, 116, 34), "Pause", variant="default")
        self.btn_cancel_ai = Button(pygame.Rect(0, 0, 116, 30), "Stop AI", variant="danger", font_size=12)
        self.btn_save_replay = Button(pygame.Rect(0, 0, 116, 30), "Save Replay", variant="default", font_size=12)

        self.sel_replay = CycleSelector(pygame.Rect(0, 0, 240, 44), "Saved Replay", [("", "None")])
        self.btn_load_replay = Button(pygame.Rect(0, 0, 240, 30), "Load Replay", font_size=12)

        # Replay playback buttons
        self.btn_first = Button(pygame.Rect(0, 0, 38, 28), "|<", font_size=12)
        self.btn_prev = Button(pygame.Rect(0, 0, 38, 28), "<", font_size=12)
        self.btn_next = Button(pygame.Rect(0, 0, 38, 28), ">", font_size=12)
        self.btn_last = Button(pygame.Rect(0, 0, 48, 28), "Live", font_size=12)

        self._left_rect = pygame.Rect(0, 0, 270, 700)
        self._right_rect = pygame.Rect(0, 0, 320, 700)
        self._p1_banner = pygame.Rect(0, 0, 560, 48)
        self._p0_banner = pygame.Rect(0, 0, 560, 48)
        self._history_rect = pygame.Rect(0, 0, 560, 52)

        self._sync_selectors_from_settings()
        self._refresh_checkpoints()
        self._refresh_replays()
        self.start_new_game()

    def _sync_selectors_from_settings(self) -> None:
        self.sel_board.set_value(str(self.app.settings.default_board_size))
        self.sel_walls.set_value(str(self.app.settings.default_walls_per_player))
        self.sel_max_plies.set_value(str(self.app.settings.default_max_plies))
        self.tog_paths.value = self.app.settings.show_shortest_paths
        self.tog_analysis.value = self.app.settings.show_analysis_panel

    def _refresh_checkpoints(self) -> None:
        opts: list[tuple[str, str]] = [("", "None (Untrained / Fallback)")]
        for p, meta in list_checkpoints(self.app.paths.checkpoints_dir):
            tag = "Trained" if meta.is_trained else "Untrained"
            label = f"{p.parent.name}/{p.name} ({meta.game_config.board_size}x{meta.game_config.board_size}, {tag})"
            opts.append((str(p), label))
        self.sel_ckpt.set_options(opts, keep_value=True)
        if self.app.settings.default_checkpoint and self.sel_ckpt.value == "":
            self.sel_ckpt.set_value(self.app.settings.default_checkpoint)

    def _refresh_replays(self) -> None:
        paths = sorted(self.app.paths.replays_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        self.sel_replay.set_options([("", "None")] + [(str(p), p.name) for p in paths], keep_value=True)

    def on_enter(self) -> None:
        self._refresh_checkpoints()
        self._refresh_replays()
        self.tog_paths.value = self.app.settings.show_shortest_paths
        self.tog_analysis.value = self.app.settings.show_analysis_panel

    def on_leave(self) -> None:
        if self.ai_job.is_running:
            self.ai_job.cancel()

    def _notify(self, msg: str, duration: float = 2.5) -> None:
        self._status_msg = msg
        self._status_expire_t = time.perf_counter() + duration

    @property
    def live_state(self) -> GameState:
        return self.states[-1]

    @property
    def displayed_state(self) -> GameState:
        return self.states[self.view_index]

    @property
    def viewing_live(self) -> bool:
        return not self.replay_loaded and self.view_index == len(self.states) - 1

    def _build_agents(self) -> None:
        board_size = self.config.board_size
        ckpt = self.sel_ckpt.value or None
        db_path = self.app.paths.solved_db_dir / "solved_positions.sqlite"
        for p, sel in ((0, self.sel_p0), (1, self.sel_p1)):
            cid = sel.value
            if cid == "human":
                self._agents[p] = None
            else:
                self._agents[p] = create_agent(
                    cid,
                    board_size=board_size,
                    seed=int(time.time() * 1000) % 100_000 + p,
                    checkpoint_path=ckpt,
                    solved_db_path=db_path,
                    device=self.app.settings.preferred_device,
                )

    def start_new_game(self) -> None:
        if self.ai_job.is_running:
            self.ai_job.cancel()
        self.config = GameConfig(
            board_size=int(self.sel_board.value),
            walls_per_player=int(self.sel_walls.value),
            max_plies=int(self.sel_max_plies.value),
            starting_player=int(self.sel_start.value),
        )
        self._build_agents()
        init = GameState.initial(self.config)
        self.states = [init]
        self.actions = []
        self.decisions = [None]
        self.decision_movers = [None]
        self.view_index = 0
        self.replay_loaded = False
        self.btn_last.label = "Live"
        self.btn_pause.enabled = True
        self.btn_pause.label = "Pause"
        self.paused = False
        self._next_ai_allowed_t = time.perf_counter() + 0.15
        self.replay = ReplayRecord(
            config=self.config,
            player_names=(self.sel_p0.display, self.sel_p1.display),
        )
        self._notify("Started new match.", 1.5)

    def _apply_live_action(
        self, action: Action, decision: AgentDecision | None = None
    ) -> None:
        prev = self.live_state
        mover = prev.current_player
        nxt = prev.apply_action(action, validate=True)
        self.board_view.notify_action_applied(
            prev, action, speed=self.app.settings.animation_speed
        )
        was_live = self.viewing_live
        self.states.append(nxt)
        self.actions.append(action)
        self.decisions.append(decision)
        self.decision_movers.append(mover if decision is not None else None)
        if was_live:
            self.view_index = len(self.states) - 1
        self.replay.record_move(
            mover,
            action,
            nxt,
            decision_time_s=decision.decision_time_s if decision else 0.0,
            value_estimate=decision.value_estimate if decision else None,
            proof_status=decision.proof_status.value if decision else "HUMAN",
        )
        self._next_ai_allowed_t = (
            time.perf_counter() + self.app.settings.ai_move_delay_ms / 1000.0
        )

    def _maybe_trigger_ai(self) -> None:
        if self.replay_loaded or self.paused or self.live_state.is_terminal or self.ai_job.is_running:
            return
        if time.perf_counter() < self._next_ai_allowed_t:
            return
        cur_p = self.live_state.current_player
        agent = self._agents.get(cur_p)
        if agent is None:
            return

        state_snap = self.live_state
        budget: SearchBudget = DIFFICULTY_BUDGETS.get(
            self.sel_budget.value, DIFFICULTY_BUDGETS["standard"]
        )

        def _work(cancel_tok, _prog):
            dec = agent.select_action(state_snap, budget=budget, cancel_token=cancel_tok)
            return (state_snap, dec)

        self.ai_job.start(_work)

    def _save_replay(self) -> None:
        self.app.paths.ensure_dirs()
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out = self.app.paths.replays_dir / f"detour_{self.config.board_size}x{self.config.board_size}_{ts}.json"
        self.replay.save(out)
        self._refresh_replays()
        self.sel_replay.set_value(str(out))
        self._notify(f"Saved replay: {out.name}", 3.0)

    def _load_replay(self, path: str | Path) -> None:
        """Open a version-checked replay for read-only stepping."""
        try:
            replay = ReplayRecord.load(path)
            states = replay.reconstruct_states()
        except (ValueError, OSError, KeyError, TypeError) as exc:
            self._notify(f"Replay load failed: {exc}", 8.0)
            return
        if self.ai_job.is_running:
            self.ai_job.cancel()
        self.replay = replay
        self.config = replay.config
        self.states = states
        self.actions = [record.action for record in replay.moves]
        self.decisions = [None] * len(states)
        self.decision_movers = [None] * len(states)
        self.view_index = 0
        self.replay_loaded = True
        self.paused = True
        self.btn_pause.enabled = False
        self.btn_last.label = "End"
        self.board_view = BoardView()
        self._notify(f"Loaded replay: {Path(path).name}", 3.0)

    def _layout(self, w: int, h: int) -> None:
        top_y = 66
        pad = 14
        left_w = 268
        right_w = 328 if self.tog_analysis.value else 0
        self._left_rect = pygame.Rect(pad, top_y, left_w, h - top_y - pad)
        if right_w > 0:
            self._right_rect = pygame.Rect(w - right_w - pad, top_y, right_w, h - top_y - pad)
        else:
            self._right_rect = pygame.Rect(w, top_y, 0, 0)

        # Layout left controls cleanly inside _left_rect
        lx = self._left_rect.x + 14
        ly = self._left_rect.y + 14
        lw = self._left_rect.width - 28
        half_w = (lw - 8) // 2

        self.sel_p0.rect = pygame.Rect(lx, ly, lw, 44)
        ly += 52
        self.sel_p1.rect = pygame.Rect(lx, ly, lw, 44)
        ly += 54

        self.sel_board.rect = pygame.Rect(lx, ly, half_w, 44)
        self.sel_walls.rect = pygame.Rect(lx + half_w + 8, ly, half_w, 44)
        ly += 52
        self.sel_max_plies.rect = pygame.Rect(lx, ly, half_w, 44)
        self.sel_start.rect = pygame.Rect(lx + half_w + 8, ly, half_w, 44)
        ly += 54

        self.sel_budget.rect = pygame.Rect(lx, ly, lw, 44)
        ly += 52
        self.sel_ckpt.rect = pygame.Rect(lx, ly, lw, 44)
        ly += 56

        self.btn_new.rect = pygame.Rect(lx, ly, half_w, 34)
        self.btn_pause.rect = pygame.Rect(lx + half_w + 8, ly, half_w, 34)
        ly += 42
        self.btn_cancel_ai.rect = pygame.Rect(lx, ly, half_w, 30)
        self.btn_save_replay.rect = pygame.Rect(lx + half_w + 8, ly, half_w, 30)
        ly += 42

        self.tog_paths.rect = pygame.Rect(lx, ly, lw, 26)
        ly += 30
        self.tog_analysis.rect = pygame.Rect(lx, ly, lw, 26)
        ly += 32
        self.sel_replay.rect = pygame.Rect(lx, ly, lw, 44)
        ly += 50
        self.btn_load_replay.rect = pygame.Rect(lx, ly, lw, 30)

        # Center area: banners + board + replay history strip
        center_x = self._left_rect.right + pad
        center_right = (self._right_rect.left - pad) if right_w > 0 else (w - pad)
        center_w = max(320, center_right - center_x)

        banner_w = min(center_w - 16, 620)
        bx = center_x + (center_w - banner_w) // 2
        self._p1_banner = pygame.Rect(bx, top_y + 4, banner_w, 48)
        self._history_rect = pygame.Rect(bx, h - pad - 54, banner_w, 50)
        self._p0_banner = pygame.Rect(bx, self._history_rect.top - 56, banner_w, 48)

        board_top = self._p1_banner.bottom + 8
        board_h = max(220, self._p0_banner.top - board_top - 10)
        self.board_view.set_rect(
            pygame.Rect(center_x, board_top, center_w, board_h), self.displayed_state.board_size
        )

        # Replay buttons inside history strip
        ry = self._history_rect.y + 11
        rx = self._history_rect.x + 10
        self.btn_first.rect = pygame.Rect(rx, ry, 34, 28)
        self.btn_prev.rect = pygame.Rect(rx + 38, ry, 32, 28)
        self.btn_next.rect = pygame.Rect(rx + 74, ry, 32, 28)
        self.btn_last.rect = pygame.Rect(rx + 110, ry, 48, 28)

    def handle_event(self, event: pygame.event.Event) -> None:
        if self.handle_header_event(event):
            return

        # Left sidebar controls
        config_changed = False
        for sel in (
            self.sel_p0,
            self.sel_p1,
            self.sel_board,
            self.sel_walls,
            self.sel_max_plies,
            self.sel_start,
            self.sel_ckpt,
        ):
            if sel.handle_event(event):
                config_changed = True
        self.sel_budget.handle_event(event)
        self.sel_replay.handle_event(event)
        if self.btn_load_replay.handle_event(event) and self.sel_replay.value:
            self._load_replay(self.sel_replay.value)
            return

        if self.tog_paths.handle_event(event):
            self.app.settings.show_shortest_paths = self.tog_paths.value
        if self.tog_analysis.handle_event(event):
            self.app.settings.show_analysis_panel = self.tog_analysis.value

        if self.btn_new.handle_event(event):
            self.start_new_game()
            return
        if self.btn_pause.handle_event(event):
            self.paused = not self.paused
            self.btn_pause.label = "Resume" if self.paused else "Pause"
            return
        if self.btn_cancel_ai.handle_event(event):
            if self.ai_job.is_running:
                self.ai_job.cancel()
                self.paused = True
                self.btn_pause.label = "Resume"
                self._notify("Cancelling AI search...", 1.5)
            return
        if self.btn_save_replay.handle_event(event):
            self._save_replay()
            return

        if config_changed and self.replay_loaded:
            self.start_new_game()
            return
        if config_changed:
            # Changing controllers mid-game rebuilds agents immediately without wiping board unless board dims changed
            dims_changed = (
                int(self.sel_board.value) != self.config.board_size
                or int(self.sel_walls.value) != self.config.walls_per_player
                or int(self.sel_max_plies.value) != self.config.max_plies
                or int(self.sel_start.value) != self.config.starting_player
            )
            if dims_changed:
                self.start_new_game()
            else:
                if self.ai_job.is_running:
                    self.ai_job.cancel()
                self._build_agents()
                self.replay.player_names = (self.sel_p0.display, self.sel_p1.display)

        # Replay stepping controls
        if self.btn_first.handle_event(event):
            self.view_index = 0
            return
        if self.btn_prev.handle_event(event):
            self.view_index = max(0, self.view_index - 1)
            return
        if self.btn_next.handle_event(event):
            self.view_index = min(len(self.states) - 1, self.view_index + 1)
            return
        if self.btn_last.handle_event(event):
            self.view_index = len(self.states) - 1
            return

        # Keyboard shortcuts for replay navigation & pause
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_LEFT:
                self.view_index = max(0, self.view_index - 1)
            elif event.key == pygame.K_RIGHT:
                self.view_index = min(len(self.states) - 1, self.view_index + 1)
            elif event.key == pygame.K_SPACE and not self.replay_loaded:
                self.paused = not self.paused
                self.btn_pause.label = "Resume" if self.paused else "Pause"
            elif event.key == pygame.K_r:
                self.start_new_game()

        # Interactive board input (only when viewing live state and active controller is Human)
        is_human_turn = (
            self.viewing_live
            and not self.live_state.is_terminal
            and self._agents.get(self.live_state.current_player) is None
            and not self.ai_job.is_running
        )
        if event.type == pygame.MOUSEMOTION:
            self.board_view.update_hover(event.pos, self.displayed_state, interactive=is_human_turn)
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            act = self.board_view.handle_click(event.pos, self.displayed_state, interactive=is_human_turn)
            if act is not None:
                self._apply_live_action(act, decision=None)

    def update(self, dt: float) -> None:
        done, res, err = self.ai_job.consume_if_done()
        if done:
            if err is not None and not self.ai_job.cancel_token.is_cancelled:
                first_line = err.splitlines()[0]
                self._notify(f"AI Error: {first_line}", 5.0)
                self.paused = True
                self.btn_pause.label = "Resume"
            elif res is not None:
                expected_state, dec = res
                if (expected_state is self.live_state and not self.live_state.is_terminal
                        and not self.ai_job.cancel_token.is_cancelled and not dec.cancelled):
                    self._apply_live_action(dec.action, decision=dec)
        self._maybe_trigger_ai()

    def draw(self, surface: pygame.Surface, fonts: FontManager) -> None:
        w, h = surface.get_size()
        self._layout(w, h)
        surface.fill(PALETTE.bg)
        self.draw_header(surface, fonts)

        # Left control panel
        draw_rounded_panel(surface, self._left_rect, fill=PALETTE.surface, border=PALETTE.border, radius=12)
        for widget in (
            self.sel_p0,
            self.sel_p1,
            self.sel_board,
            self.sel_walls,
            self.sel_max_plies,
            self.sel_start,
            self.sel_budget,
            self.sel_ckpt,
            self.btn_new,
            self.btn_pause,
            self.btn_cancel_ai,
            self.btn_save_replay,
            self.tog_paths,
            self.tog_analysis,
            self.sel_replay,
            self.btn_load_replay,
        ):
            widget.draw(surface, fonts)

        # Match meta info at bottom of left panel
        ly_info = self.btn_load_replay.rect.bottom + 14
        lx = self._left_rect.x + 14
        lw = self._left_rect.width - 28
        if ly_info + 60 < self._left_rect.bottom:
            pygame.draw.line(surface, PALETTE.border, (lx, ly_info), (lx + lw, ly_info), 1)
            ly_info += 10
            st = self.displayed_state
            mono = fonts.get(12, mono=True)
            surface.blit(
                mono.render(f"Ply: {st.ply} / {st.config.max_plies}", True, PALETTE.text_muted),
                (lx, ly_info),
            )
            surface.blit(
                mono.render(f"Legal actions: {len(st.legal_actions())}", True, PALETTE.text_muted),
                (lx, ly_info + 18),
            )
            surface.blit(
                fonts.get(11).render("Click landing (J = straight jump).", True, PALETTE.text_dim),
                (lx, ly_info + 38),
            )
            surface.blit(
                fonts.get(11).render("Click edge gap to place wall.", True, PALETTE.text_dim),
                (lx, ly_info + 54),
            )

        if self._status_msg and time.perf_counter() < self._status_expire_t:
            render_text_clipped(
                surface,
                fonts.get(12, bold=True),
                self._status_msg,
                PALETTE.success,
                (lx, self._left_rect.bottom - 26),
                lw,
            )

        # Player banners above & below board
        st = self.displayed_state
        draw_player_banner(
            surface,
            fonts,
            self._p1_banner,
            player_index=1,
            name=self.replay.player_names[1] if self.replay_loaded else self.sel_p1.display,
            walls_remaining=st.walls_remaining[1],
            max_walls=st.config.walls_per_player,
            shortest_dist=st.shortest_path_length(1),
            is_active=(not st.is_terminal and st.current_player == 1),
            is_thinking=(self.ai_job.is_running and self.live_state.current_player == 1),
        )
        draw_player_banner(
            surface,
            fonts,
            self._p0_banner,
            player_index=0,
            name=self.replay.player_names[0] if self.replay_loaded else self.sel_p0.display,
            walls_remaining=st.walls_remaining[0],
            max_walls=st.config.walls_per_player,
            shortest_dist=st.shortest_path_length(0),
            is_active=(not st.is_terminal and st.current_player == 0),
            is_thinking=(self.ai_job.is_running and self.live_state.current_player == 0),
        )

        # Board
        is_human_turn = (
            self.viewing_live
            and not st.is_terminal
            and self._agents.get(st.current_player) is None
            and not self.ai_job.is_running
        )
        last_act = self.actions[self.view_index - 1] if self.view_index > 0 else None
        self.board_view.draw(
            surface,
            fonts,
            st,
            interactive=is_human_turn,
            show_shortest_paths=self.tog_paths.value,
            show_coordinates=self.app.settings.show_coordinates,
            last_action=last_act,
        )

        # Terminal Win / Draw crisp overlay banner across board top
        if st.is_terminal:
            if st.outcome is Outcome.DRAW:
                headline = f"DRAW  •  {st.terminal_reason.value.replace('_', ' ').title()}"
                accent = PALETTE.warning
            else:
                winner_num = (st.winner or 0) + 1
                wname = self.replay.player_names[st.winner] if self.replay_loaded else (self.sel_p0.display if st.winner == 0 else self.sel_p1.display)
                reason_txt = st.terminal_reason.value.replace("_", " ").title()
                headline = f"PLAYER {winner_num} ({wname}) WINS!  •  {reason_txt}"
                accent = PALETTE.p0 if st.winner == 0 else PALETTE.p1

            overlay = pygame.Rect(
                self._p1_banner.x + 20,
                self.board_view.rect.centery - 28,
                self._p1_banner.width - 40,
                56,
            )
            draw_rounded_panel(surface, overlay, fill=(14, 18, 25), border=accent, radius=12, border_width=2)
            hf = fonts.get(16, bold=True)
            hs = hf.render(headline, True, accent)
            surface.blit(hs, (overlay.centerx - hs.get_width() // 2, overlay.centery - hs.get_height() // 2))

        # Bottom Replay & Move History Strip
        draw_rounded_panel(surface, self._history_rect, fill=PALETTE.surface, border=PALETTE.border, radius=10)
        for btn in (self.btn_first, self.btn_prev, self.btn_next, self.btn_last):
            btn.draw(surface, fonts)

        hist_x = self.btn_last.rect.right + 12
        hist_w = self._history_rect.right - hist_x - 10
        if not self.viewing_live:
            tag = f"[REPLAY {self.view_index}/{len(self.states) - 1}] "
        else:
            tag = f"Move {self.view_index}: "
        recent = [self.states[i].describe_action(self.actions[i])
                  for i in range(max(0, self.view_index - 6), self.view_index)]
        hist_str = tag + (" ".join(recent) if recent else "Initial position")
        render_text_clipped(
            surface,
            fonts.get(12, mono=True),
            hist_str,
            PALETTE.warning if not self.viewing_live else PALETTE.text_muted,
            (hist_x, self._history_rect.centery - 8),
            hist_w,
        )

        # Right AI Analysis Panel
        if self.tog_analysis.value and self._right_rect.width > 0:
            # Show decision for the displayed ply (or most recent AI decision)
            decision_index = self.view_index
            dec = self.decisions[decision_index]
            mover = self.decision_movers[decision_index]
            if dec is None:
                for k in range(self.view_index, -1, -1):
                    if self.decisions[k] is not None:
                        decision_index = k
                        dec = self.decisions[k]
                        mover = self.decision_movers[k]
                        break
            draw_analysis_panel(
                surface,
                fonts,
                self._right_rect,
                self.states[max(0, decision_index - 1)],
                dec,
                decision_mover=mover,
                is_thinking=self.ai_job.is_running,
            )
