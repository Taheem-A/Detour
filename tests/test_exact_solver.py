"""Exhaustive tests for the independent Exact Mathematical Solver and SolvedPositionDB."""

from __future__ import annotations

from pathlib import Path
import random

import pytest

from detour.agents.base import CancelToken
from detour.engine import (
    ALL_SYMMETRIES,
    Action,
    Direction,
    GameConfig,
    GameState,
    transform_state,
)
from detour.solver import (
    ExactOutcome,
    ExactSolver,
    SolvedPositionDB,
    naive_exact_solve,
)


class TestExactSolverSoundness:
    def test_terminal_states(self) -> None:
        cfg = GameConfig(board_size=3, walls_per_player=0, max_plies=10)
        s_pre = GameState.custom(cfg, (1, 1), (0, 0), (0, 0), current_player=0)
        s_win_p0 = s_pre.apply_action(Action.move(Direction.UP))
        # At s_win_p0, current_player is P1 (who lost!)
        solver = ExactSolver()
        res = solver.solve(s_win_p0)
        assert res.outcome is ExactOutcome.EXACT_LOSS
        assert res.distance_to_end_plies == 0

        # Draw terminal state
        cfg_d = GameConfig(board_size=3, walls_per_player=0, max_plies=1)
        s_d = GameState.initial(cfg_d).apply_action(Action.move(Direction.LEFT))
        res_d = solver.solve(s_d)
        assert res_d.outcome is ExactOutcome.EXACT_DRAW
        assert res_d.distance_to_end_plies == 0

    def test_2x2_configurations_exact_and_dtw(self) -> None:
        for walls in (0, 1, 2):
            cfg = GameConfig(board_size=2, walls_per_player=walls, max_plies=8)
            s = GameState.initial(cfg)
            solver = ExactSolver(use_symmetry=True)
            res = solver.solve(s, compute_dtw=True, find_all_optimal=True)
            ref_out, _ = naive_exact_solve(s, max_nodes=50_000)
            assert res.outcome is ExactOutcome.EXACT_WIN
            assert res.outcome is ref_out
            assert res.distance_to_end_plies == 1
            assert res.optimal_action == Action.move(Direction.UP)

    def test_cross_validation_against_independent_reference_solver(self) -> None:
        """ExactSolver (with/without symmetry, with/without DTW) must agree 100% with
        naive unpruned brute-force minimax across diverse small positions."""
        cases: list[GameState] = [
            # 2x2 face-to-face
            GameState.custom(
                GameConfig(board_size=2, walls_per_player=0, max_plies=6),
                (1, 0),
                (0, 0),
                (0, 0),
                current_player=0,
            ),
            # 3x3 unwalled with short vs sufficient horizons
            GameState.initial(GameConfig(board_size=3, walls_per_player=0, max_plies=2)),
            GameState.initial(GameConfig(board_size=3, walls_per_player=0, max_plies=4)),
            GameState.initial(GameConfig(board_size=3, walls_per_player=0, max_plies=6)),
            # 3x3 with 1 wall on a short horizon
            GameState.custom(
                GameConfig(board_size=3, walls_per_player=1, max_plies=4),
                (2, 1),
                (0, 1),
                (1, 1),
                current_player=0,
                ply=0,
            ),
            # 3x3 asymmetric walled endgame with immobilization potential
            GameState.custom(
                GameConfig(board_size=3, walls_per_player=1, max_plies=5),
                (1, 1),
                (0, 0),
                (0, 0),
                h_walls=1 << (1 * 3 + 1),
                v_walls=(1 << (1 * 2 + 0)) | (1 << (1 * 2 + 1)),
                current_player=1,
                ply=0,
            ),
        ]

        # Add randomized reachable 3x3 positions with short remaining horizon
        rng = random.Random(2026)
        cfg_rand = GameConfig(board_size=3, walls_per_player=1, max_plies=6)
        for _ in range(8):
            s = GameState.initial(cfg_rand)
            for _step in range(2):
                if s.is_terminal:
                    break
                s = s.apply_action(rng.choice(s.legal_actions()))
            if not s.is_terminal:
                cases.append(s)

        for idx, state in enumerate(cases):
            ref_out, _ = naive_exact_solve(state, max_nodes=250_000)
            assert ref_out.is_proven, f"Reference solver ran out of nodes on case {idx}"

            res_sym = ExactSolver(use_symmetry=True).solve(state, max_nodes=250_000, time_limit_s=10.0)
            res_nosym = ExactSolver(use_symmetry=False).solve(state, max_nodes=250_000, time_limit_s=10.0)
            res_dtw = ExactSolver(use_symmetry=True).solve(
                state, max_nodes=250_000, time_limit_s=10.0, compute_dtw=True
            )

            assert res_sym.outcome is ref_out, f"Sym solver mismatch on case {idx}"
            assert res_nosym.outcome is ref_out, f"No-sym solver mismatch on case {idx}"
            assert res_dtw.outcome is ref_out, f"DTW solver mismatch on case {idx}"

            if res_sym.optimal_action is not None:
                assert state.is_legal_action(res_sym.optimal_action)
                # Optimal move must preserve the exact game-theoretic value!
                nxt = state.apply_action(res_sym.optimal_action)
                nxt_ref, _ = naive_exact_solve(nxt, max_nodes=250_000)
                if ref_out is ExactOutcome.EXACT_WIN:
                    assert nxt_ref is ExactOutcome.EXACT_LOSS
                elif ref_out is ExactOutcome.EXACT_DRAW:
                    assert nxt_ref is ExactOutcome.EXACT_DRAW

    def test_horizon_effect_changes_exact_outcome(self) -> None:
        # 3x3 unwalled: P0 at (2, 2), P1 at (0, 0)
        # With remaining_plies=3: P0 wins (2,2)->(1,2)->(0,2)!
        # With remaining_plies=2: neither can reach goal -> EXACT_DRAW!
        s_win = GameState.custom(
            GameConfig(board_size=3, walls_per_player=0, max_plies=3),
            (2, 2),
            (0, 0),
            (0, 0),
            current_player=0,
        )
        s_draw = GameState.custom(
            GameConfig(board_size=3, walls_per_player=0, max_plies=2),
            (2, 2),
            (0, 0),
            (0, 0),
            current_player=0,
        )
        solver = ExactSolver()
        r_win = solver.solve(s_win, compute_dtw=True)
        r_draw = solver.solve(s_draw, compute_dtw=True)
        assert r_win.outcome is ExactOutcome.EXACT_WIN
        assert r_win.distance_to_end_plies == 3
        assert r_draw.outcome is ExactOutcome.EXACT_DRAW

    def test_sound_unknown_on_resource_exhaustion_and_cancellation(
        self, tmp_path: Path
    ) -> None:
        db = SolvedPositionDB(tmp_path / "solved.sqlite")
        solver = ExactSolver(database=db)
        big = GameState.initial(GameConfig(board_size=7, walls_per_player=8, max_plies=200))

        # Tight node budget MUST return UNKNOWN and NEVER pollute DB
        res = solver.solve(big, max_nodes=25, time_limit_s=5.0)
        assert res.outcome is ExactOutcome.UNKNOWN
        assert not res.outcome.is_proven
        assert res.budget_exhausted is True
        assert res.optimal_action is None
        assert db.count() == 0

        # Immediate cancellation returns UNKNOWN
        tok = CancelToken()
        tok.cancel()
        res_c = solver.solve(big, max_nodes=100_000, cancel_token=tok)
        assert res_c.outcome is ExactOutcome.UNKNOWN
        assert res_c.cancelled is True

    def test_persistent_sqlite_db_symmetry_and_horizon_isolation(
        self, tmp_path: Path
    ) -> None:
        db = SolvedPositionDB(tmp_path / "solved.sqlite")
        solver = ExactSolver(database=db)

        cfg = GameConfig(board_size=3, walls_per_player=0, max_plies=5)
        s = GameState.custom(cfg, (2, 0), (0, 2), (0, 0), current_player=0, ply=0)
        res = solver.solve(s, compute_dtw=True)
        assert res.outcome is ExactOutcome.EXACT_WIN
        assert db.count() == 1

        # Every D2 symmetry of s must hit the DB immediately with a legal optimal move!
        for sym in ALL_SYMMETRIES:
            ts = transform_state(s, sym)
            hit = db.lookup(ts, require_dtw=True)
            assert hit is not None
            assert hit.from_database is True
            assert hit.outcome is ExactOutcome.EXACT_WIN
            assert hit.distance_to_end_plies == res.distance_to_end_plies
            assert hit.optimal_action is not None
            assert ts.is_legal_action(hit.optimal_action)

        # Same board with a DIFFERENT remaining_plies must NOT falsely hit the DB entry!
        s_diff_horizon = GameState.custom(cfg, (2, 0), (0, 2), (0, 0), current_player=0, ply=3)
        assert db.lookup(s_diff_horizon) is None

    def test_in_memory_memo_cache_hit_unmaps_symmetry_action_correctly(self) -> None:
        """Regression test: querying all 4 D2 images on the SAME ExactSolver instance must
        always unmap cached canonical actions into legal optimal actions for each image."""
        cfg = GameConfig(board_size=3, walls_per_player=1, max_plies=6)
        # Asymmetric walled board so flipping changes which actions are legal!
        s = GameState.custom(
            cfg,
            p0_pos=(1, 0),
            p1_pos=(1, 2),
            walls_remaining=(1, 0),
            h_walls=1 << (1 * 3 + 0),  # H(1,0) blocks P0 from moving DOWN!
            current_player=0,
            ply=0,
        )
        for compute_dtw in (False, True):
            solver = ExactSolver(use_symmetry=True)
            base_res = solver.solve(s, compute_dtw=compute_dtw)
            assert base_res.outcome.is_proven
            for sym in ALL_SYMMETRIES:
                ts = transform_state(s, sym)
                res = solver.solve(ts, compute_dtw=compute_dtw)
                assert res.outcome is base_res.outcome
                assert res.optimal_action is not None
                assert ts.is_legal_action(res.optimal_action)

