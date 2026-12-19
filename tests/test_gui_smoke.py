"""Headless SDL smoke & interaction tests for all Detour desktop GUI screens."""

from __future__ import annotations

import os
from pathlib import Path

os.environ["SDL_VIDEODRIVER"] = "dummy"
os.environ["SDL_AUDIODRIVER"] = "dummy"

import pygame

from detour.config import WorkspacePaths
from detour.engine import Action, Direction
from detour.gui.app import DetourApp


def test_all_six_screens_render_and_navigate_cleanly(tmp_path: Path) -> None:
    paths = WorkspacePaths(root=tmp_path)
    app = DetourApp(paths=paths, initial_screen="menu")
    try:
        for sid in ("menu", "play", "spectate", "analyze", "train", "benchmarks", "settings"):
            app.navigate(sid)
            # Render 2 frames per screen to exercise layout, draw, and update loops
            app.step_frame(1.0 / 60.0)
            app.step_frame(1.0 / 60.0)
            assert app.current_screen.screen_id == sid
    finally:
        app.shutdown()


def test_play_screen_human_move_wall_and_replay_controls(tmp_path: Path) -> None:
    paths = WorkspacePaths(root=tmp_path)
    app = DetourApp(paths=paths, initial_screen="play")
    try:
        play = app.screens["play"]
        # Set both controllers to Human so clicks apply directly
        play.sel_p0.set_value("human")
        play.sel_p1.set_value("human")
        play.start_new_game()
        app.step_frame(1.0 / 60.0)

        # Simulate clicking one square UP from P0's start (6, 3) -> (5, 3)
        target_px = play.board_view.cell_rect(5, 3).center
        ev = pygame.event.Event(pygame.MOUSEBUTTONDOWN, {"pos": target_px, "button": 1})
        play.handle_event(ev)
        app.step_frame(1.0 / 60.0)

        assert play.live_state.ply == 1
        assert play.live_state.positions[0] == (5, 3)
        assert len(play.actions) == 1
        assert play.actions[0] == Action.move(Direction.UP)

        # Simulate clicking a horizontal wall channel H(3, 3) on P1's turn
        wall_px = play.board_view.h_wall_rect(3, 3).center
        ev_w = pygame.event.Event(pygame.MOUSEBUTTONDOWN, {"pos": wall_px, "button": 1})
        play.handle_event(ev_w)
        app.step_frame(1.0 / 60.0)

        assert play.live_state.ply == 2
        assert play.live_state.has_h_wall(3, 3)
        assert play.live_state.walls_remaining == (8, 7)

        # Replay stepping backwards & back to live
        play.view_index = 0
        assert play.displayed_state.ply == 0
        assert not play.viewing_live
        play.view_index = len(play.states) - 1
        assert play.viewing_live
    finally:
        app.shutdown()


def test_analyze_screen_exact_solver_live_integration(tmp_path: Path) -> None:
    import time

    paths = WorkspacePaths(root=tmp_path)
    app = DetourApp(paths=paths, initial_screen="analyze")
    try:
        analyze = app.screens["analyze"]
        analyze.sel_preset.set_value("3_0_8")
        analyze._apply_preset()
        analyze._start_exact_solver()

        deadline = time.perf_counter() + 5.0
        while time.perf_counter() < deadline:
            app.step_frame(1.0 / 60.0)
            if analyze.solver_result is not None:
                break
            time.sleep(0.01)

        assert analyze.solver_result is not None
        # With jumping, the second player wins this opening; the
        # independently enumerated longest resistance is four plies.
        assert analyze.solver_result.outcome.value == "EXACT_LOSS"
        assert analyze.solver_result.distance_to_end_plies == 4
    finally:
        app.shutdown()

def test_desktop_jump_landing_click_animation_and_saved_replay(tmp_path):
    from detour.engine import GameConfig, GameState, ReplayRecord
    app = DetourApp(paths=WorkspacePaths(root=tmp_path), initial_screen="play")
    try:
        screen = app.screens["play"]
        screen.sel_p0.set_value("human")
        screen.sel_p1.set_value("human")
        screen.sel_board.set_value("3")
        screen.sel_walls.set_value("0")
        screen.start_new_game()
        app.step_frame()
        def click(cell):
            screen.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, {
                "pos": screen.board_view.cell_rect(*cell).center, "button": 1}))
            app.step_frame()
        click((1, 1))
        assert screen.live_state.ply == 1
        previous = screen.live_state
        # This is a two-square jump, not a click on the adjacent occupied cell.
        assert screen.board_view.hit_test(screen.board_view.cell_rect(2, 1).center, previous)[0] == Action.move(Direction.DOWN)
        click((1, 1))
        assert screen.live_state == previous and screen.board_view._toast
        click((2, 1))
        assert screen.live_state.ply == 2 and screen.live_state.winner == 1
        assert screen.live_state.positions[0] == previous.positions[0]
        assert screen.board_view._pawn_anims[1][1] == (2, 1)
        assert previous.describe_action(screen.actions[-1]) == "J:D"
        screen._save_replay()
        path = next(app.paths.replays_dir.glob("*.json"))
        record = ReplayRecord.load(path)
        assert record.moves[-1].landing == (2, 1)
        screen._load_replay(path)
        assert screen.replay_loaded and screen.view_index == 0
        assert not screen.viewing_live
        screen.view_index = 2
        assert screen.displayed_state == record.reconstruct_states()[-1]
        # Analyze board and hit testing for conditional fallback.
        app.navigate("analyze")
        analyze = app.screens["analyze"]
        analyze.state = GameState.custom(GameConfig(3, 0, 8), (1, 1), (0, 1), (0, 0))
        analyze.sel_edit_mode.set_value("play")
        app.step_frame()
        action, _ = analyze.board_view.hit_test(analyze.board_view.cell_rect(0, 0).center, analyze.state)
        assert action == Action.move(Direction.UP_LEFT)
        assert set(analyze.state.movement_destinations().values()) >= {(0, 0), (0, 2)}
        analyze.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, {
            "pos": analyze.board_view.cell_rect(0, 0).center, "button": 1}))
        assert analyze.state.winner == 0 and analyze.state.ply == 1
    finally:
        app.shutdown()
