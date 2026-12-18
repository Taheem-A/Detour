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
        assert analyze.solver_result.outcome.value == "EXACT_WIN"
        assert analyze.solver_result.distance_to_end_plies == 3
    finally:
        app.shutdown()
