"""Persistent SQLite storage for mathematically proven Detour positions."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import sqlite3
from contextlib import closing
from typing import Any

from detour.engine import (
    GameState,
    Symmetry,
    canonical_board_key,
    transform_action,
    transform_state,
)
from detour.solver.exact_solver import ExactOutcome, ExactSolveResult


class SolvedPositionDB:
    """SQLite persistent cache of exact proven positions keyed by D2-canonical state + horizon."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path), timeout=10.0)

    def _init_schema(self) -> None:
        # Leave legacy proof records intact for forensic inspection but never query them.
        with closing(self._connect()) as conn, conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS solved_positions_movement_v2 (
                    board_size INTEGER NOT NULL,
                    canonical_key TEXT NOT NULL,
                    remaining_plies INTEGER NOT NULL,
                    outcome TEXT NOT NULL,
                    optimal_action_idx INTEGER,
                    dtw_plies INTEGER,
                    nodes_explored INTEGER NOT NULL,
                    created_utc TEXT NOT NULL,
                    PRIMARY KEY (board_size, canonical_key, remaining_plies)
                )
                """
            )
            conn.commit()

    @staticmethod
    def _encode_key(state: GameState) -> tuple[str, Symmetry, GameState]:
        key_tuple, sym = canonical_board_key(state, include_horizon=False)
        canonical_state = (
            transform_state(state, sym) if sym is not Symmetry.IDENTITY else state
        )
        key_str = ",".join(str(x) for x in key_tuple)
        return key_str, sym, canonical_state

    def store(self, state: GameState, result: ExactSolveResult) -> None:
        """Persist a mathematically proven result (never stores UNKNOWN)."""
        if not result.outcome.is_proven:
            return
        key_str, sym, canonical_state = self._encode_key(state)
        opt_idx: int | None = None
        if result.optimal_action is not None:
            mapped = (
                transform_action(result.optimal_action, state.board_size, sym)
                if sym is not Symmetry.IDENTITY
                else result.optimal_action
            )
            opt_idx = canonical_state.codec.encode(mapped)

        now = datetime.now(timezone.utc).isoformat()
        with closing(self._connect()) as conn, conn:
            conn.execute(
                """
                INSERT INTO solved_positions_movement_v2 (
                    board_size, canonical_key, remaining_plies, outcome,
                    optimal_action_idx, dtw_plies, nodes_explored, created_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(board_size, canonical_key, remaining_plies)
                DO UPDATE SET
                    outcome = excluded.outcome,
                    optimal_action_idx = excluded.optimal_action_idx,
                    dtw_plies = excluded.dtw_plies,
                    nodes_explored = excluded.nodes_explored,
                    created_utc = excluded.created_utc
                WHERE solved_positions_movement_v2.dtw_plies IS NULL OR excluded.dtw_plies IS NOT NULL
                """,
                (
                    state.board_size,
                    key_str,
                    state.remaining_plies,
                    result.outcome.value,
                    opt_idx,
                    result.distance_to_end_plies,
                    result.nodes_explored,
                    now,
                ),
            )
            conn.commit()

    def lookup(
        self, state: GameState, *, require_dtw: bool = False
    ) -> ExactSolveResult | None:
        """Look up a proven result for `state`, mapping canonical action back via inverse D2 symmetry."""
        key_str, sym, canonical_state = self._encode_key(state)
        with closing(self._connect()) as conn, conn:
            row = conn.execute(
                """
                SELECT outcome, optimal_action_idx, dtw_plies, nodes_explored
                FROM solved_positions_movement_v2
                WHERE board_size = ? AND canonical_key = ? AND remaining_plies = ?
                """,
                (state.board_size, key_str, state.remaining_plies),
            ).fetchone()
        if row is None:
            return None
        outcome_str, opt_idx, dtw_plies, nodes = row
        if require_dtw and dtw_plies is None and outcome_str != ExactOutcome.EXACT_DRAW.value:
            return None

        opt_action = None
        if opt_idx is not None:
            canon_act = canonical_state.codec.decode(int(opt_idx))
            opt_action = (
                transform_action(canon_act, state.board_size, sym)
                if sym is not Symmetry.IDENTITY
                else canon_act
            )
            if not state.is_legal_action(opt_action):
                return None

        outcome = ExactOutcome(outcome_str)
        return ExactSolveResult(
            outcome=outcome,
            optimal_action=opt_action,
            optimal_actions=[opt_action] if opt_action is not None else [],
            distance_to_end_plies=dtw_plies,
            nodes_explored=0,
            cache_hits=1,
            from_database=True,
            principal_variation=[opt_action] if opt_action is not None else [],
            notes=f"Loaded proven {outcome.value} from SolvedPositionDB (original proof: {nodes} nodes).",
        )

    def count(self) -> int:
        with closing(self._connect()) as conn, conn:
            row = conn.execute("SELECT COUNT(*) FROM solved_positions_movement_v2").fetchone()
        return int(row[0]) if row else 0

    def summary_stats(self) -> dict[str, Any]:
        with closing(self._connect()) as conn, conn:
            rows = conn.execute(
                """
                SELECT board_size, outcome, COUNT(*)
                FROM solved_positions_movement_v2
                GROUP BY board_size, outcome
                ORDER BY board_size, outcome
                """
            ).fetchall()
        breakdown: dict[str, int] = {}
        total = 0
        for bs, out, cnt in rows:
            breakdown[f"{bs}x{bs}:{out}"] = int(cnt)
            total += int(cnt)
        return {"total_entries": total, "breakdown": breakdown, "path": str(self.db_path)}
