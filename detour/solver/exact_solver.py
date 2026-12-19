"""Independent Exact Mathematical Game Solver for Detour.

Proves whether a position is:
  - EXACT_WIN  (forced win for active player under optimal play)
  - EXACT_LOSS (forced loss for active player under optimal play)
  - EXACT_DRAW (forced draw under optimal play)
  - UNKNOWN    (budget exhausted before proof could be completed)

Features:
  - Exact horizon-aware state representation (accounts for remaining_plies).
  - Exact D2 dihedral symmetry canonicalization (up to 4x state-space reduction).
  - Transposition-invariant memoization storing exact (lower, upper) bounds.
  - Optional exact Distance-To-Win (DTW) calculation.
  - Strictly sound resource-limit handling: never guesses or caches unproven bounds.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import time
from typing import TYPE_CHECKING, Any

from detour.cancel import CancelToken
from detour.engine.types import MOVEMENT_RULESET_VERSION, ACTION_SCHEMA_VERSION
from detour.engine import (
    Action,
    GameState,
    Outcome,
    canonical_board_key,
    transform_action,
    transform_state,
)

if TYPE_CHECKING:
    from detour.solver.database import SolvedPositionDB

_DTW_BASE = 10_000


class ExactOutcome(Enum):
    """Mathematically proven outcome from the active player's perspective, or UNKNOWN."""

    EXACT_WIN = "EXACT_WIN"
    EXACT_LOSS = "EXACT_LOSS"
    EXACT_DRAW = "EXACT_DRAW"
    UNKNOWN = "UNKNOWN"

    @property
    def is_proven(self) -> bool:
        return self is not ExactOutcome.UNKNOWN

    @property
    def ternary_value(self) -> int | None:
        if self is ExactOutcome.EXACT_WIN:
            return 1
        if self is ExactOutcome.EXACT_LOSS:
            return -1
        if self is ExactOutcome.EXACT_DRAW:
            return 0
        return None


@dataclass
class ExactSolveResult:
    """Complete result returned by ExactSolver."""

    outcome: ExactOutcome
    optimal_action: Action | None = None
    optimal_actions: list[Action] = field(default_factory=list)
    distance_to_end_plies: int | None = None
    nodes_explored: int = 0
    cache_hits: int = 0
    elapsed_s: float = 0.0
    budget_exhausted: bool = False
    cancelled: bool = False
    from_database: bool = False
    principal_variation: list[Action] = field(default_factory=list)
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "movement_ruleset_version": MOVEMENT_RULESET_VERSION,
            "action_schema_version": ACTION_SCHEMA_VERSION,
            "outcome": self.outcome.value,
            "is_proven": self.outcome.is_proven,
            "optimal_action": self.optimal_action.to_notation() if self.optimal_action else None,
            "optimal_actions": [a.to_notation() for a in self.optimal_actions],
            "distance_to_end_plies": self.distance_to_end_plies,
            "nodes_explored": self.nodes_explored,
            "cache_hits": self.cache_hits,
            "elapsed_s": round(self.elapsed_s, 6),
            "budget_exhausted": self.budget_exhausted,
            "cancelled": self.cancelled,
            "from_database": self.from_database,
            "principal_variation": [a.to_notation() for a in self.principal_variation],
            "notes": self.notes,
        }


class _BudgetExceeded(Exception):
    """Internal signal raised when time/node/cancel limit interrupts an exact proof."""


@dataclass(slots=True)
class _MemoEntry:
    lower: int
    upper: int
    best_action_idx: int | None


def _parent_from_child_dtw(c: int) -> int:
    if c > 0:
        return -c + 1
    if c < 0:
        return -c - 1
    return 0


class ExactSolver:
    """Sound exact mathematical game solver with D2 symmetry reduction and memoization."""

    def __init__(
        self,
        *,
        use_symmetry: bool = True,
        max_memo_entries: int = 500_000,
        database: SolvedPositionDB | None = None,
    ) -> None:
        self.use_symmetry = use_symmetry
        self.max_memo_entries = max_memo_entries
        self.database = database
        self._memo_ternary: dict[tuple[int, ...], _MemoEntry] = {}
        self._memo_dtw: dict[tuple[int, ...], _MemoEntry] = {}

    def clear_cache(self) -> None:
        self._memo_ternary.clear()
        self._memo_dtw.clear()

    def _state_key(self, state: GameState) -> tuple[tuple[int, ...], int]:
        if self.use_symmetry:
            key, sym = canonical_board_key(state, include_horizon=True)
            return key, int(sym)
        key = (
            state.config.movement_ruleset_version,
            state.config.action_schema_version,
            state.board_size,
            state.config.walls_per_player,
            state.config.max_plies,
            state.config.starting_player,
            state.positions[0][0],
            state.positions[0][1],
            state.positions[1][0],
            state.positions[1][1],
            state.walls_remaining[0],
            state.walls_remaining[1],
            state.current_player,
            state.h_walls,
            state.v_walls,
            state.remaining_plies,
        )
        return key, 0

    @staticmethod
    def _order_actions(
        state: GameState,
        legal_indices: tuple[int, ...],
        hint_idx: int | None,
    ) -> list[int]:
        if len(legal_indices) <= 1:
            return list(legal_indices)
        me = state.current_player
        opp = 1 - me
        goal_row = state.config.goal_row(me)
        codec = state.codec
        h_off = codec.h_offset
        v_off = codec.v_offset

        opp_h = 0
        opp_v = 0
        if state.walls_remaining[me] > 0:
            _, opp_h, opp_v = state._bitboard_shortest_path_edge_masks(opp)

        landings = state.movement_destinations()

        def score(idx: int) -> int:
            if idx == hint_idx:
                return 100_000
            if idx < h_off:
                nr, _ = landings[codec.decode(idx)]
                if nr == goal_row:
                    return 50_000
                return 20_000 - abs(nr - goal_row) * 100
            if idx < v_off:
                return 10_000 if (opp_h & (1 << (idx - h_off))) else 0
            return 10_000 if (opp_v & (1 << (idx - v_off))) else 0

        return sorted(legal_indices, key=score, reverse=True)

    @staticmethod
    def _is_sound_horizon_draw(state: GameState) -> bool:
        """Provably sound early draw check ONLY when NO_LEGAL_ACTIONS is impossible.

        When board_size >= 3, zero walls exist on the board, and zero walls remain in
        inventories, every cell has graph degree >= 2, so the single opponent pawn can
        never immobilize the active player. Thus reaching the goal row is the sole win
        mechanism, and if neither player can reach their goal row within remaining_plies,
        a draw is mathematically guaranteed. The conservative turn bound is ceil(row distance / 2).
        """
        if (
            state.board_size < 3
            or state.h_walls != 0
            or state.v_walls != 0
            or state.walls_remaining != (0, 0)
        ):
            return False
        me = state.current_player
        opp = 1 - me
        # Each movement traverses at most two rows, even with a straight jump.
        d_me = (abs(state.positions[me][0] - state.config.goal_row(me)) + 1) // 2
        d_opp = (abs(state.positions[opp][0] - state.config.goal_row(opp)) + 1) // 2
        rem = state.remaining_plies
        return (2 * d_me - 1 > rem) and (2 * d_opp > rem)

    def solve(
        self,
        state: GameState,
        *,
        max_nodes: int | None = 250_000,
        time_limit_s: float | None = 5.0,
        compute_dtw: bool = False,
        find_all_optimal: bool = False,
        cancel_token: CancelToken | None = None,
        persist_to_db: bool = True,
    ) -> ExactSolveResult:
        """Attempt an exact mathematical proof of `state` within resource limits."""
        t0 = time.perf_counter()

        # Immediate terminal handling
        if state.is_terminal:
            if state.outcome is Outcome.DRAW:
                out = ExactOutcome.EXACT_DRAW
            elif state.winner == state.current_player:
                out = ExactOutcome.EXACT_WIN
            else:
                out = ExactOutcome.EXACT_LOSS
            return ExactSolveResult(
                outcome=out,
                distance_to_end_plies=0,
                nodes_explored=1,
                elapsed_s=time.perf_counter() - t0,
                notes=f"Terminal position ({state.terminal_reason.value}).",
            )

        # Check persistent SQLite database first (unless all optimal moves requested)
        if self.database is not None and not find_all_optimal:
            db_hit = self.database.lookup(state, require_dtw=compute_dtw)
            if db_hit is not None:
                db_hit.elapsed_s = time.perf_counter() - t0
                return db_hit

        from detour.engine import Symmetry

        # Configuration is part of the memo key, so this mate-score base is stable
        # for every cached state and large enough to encode its full horizon.
        dtw_base = max(_DTW_BASE, state.config.max_plies + 1)

        memo = self._memo_dtw if compute_dtw else self._memo_ternary
        deadline = (t0 + time_limit_s) if time_limit_s is not None else None
        nodes = 0
        cache_hits = 0
        cancelled = False

        def check_budget() -> None:
            nonlocal cancelled
            if cancel_token is not None and cancel_token.is_cancelled:
                cancelled = True
                raise _BudgetExceeded()
            if max_nodes is not None and nodes >= max_nodes:
                raise _BudgetExceeded()
            if deadline is not None:
                if time.perf_counter() >= deadline:
                    raise _BudgetExceeded()

        def unmap_idx(
            canonical_cur: GameState, cur: GameState, idx: int | None, sym: Symmetry
        ) -> int | None:
            if idx is None or sym is Symmetry.IDENTITY:
                return idx
            mapped = transform_action(
                canonical_cur.codec.decode(idx), canonical_cur.board_size, sym
            )
            return cur.codec.encode(mapped)

        def search_ternary(cur: GameState, alpha: int, beta: int) -> tuple[int, int | None]:
            nonlocal nodes, cache_hits
            check_budget()
            nodes += 1

            if cur.is_terminal:
                if cur.outcome is Outcome.DRAW:
                    return 0, None
                return (1 if cur.winner == cur.current_player else -1), None

            if self._is_sound_horizon_draw(cur):
                return 0, cur.legal_action_indices()[0]

            key, sym_id = self._state_key(cur)
            sym = Symmetry(sym_id)
            canonical_cur = transform_state(cur, sym) if sym is not Symmetry.IDENTITY else cur

            entry = memo.get(key)
            hint_idx: int | None = None
            if entry is not None:
                cache_hits += 1
                hint_idx = entry.best_action_idx
                if entry.lower >= beta:
                    return entry.lower, unmap_idx(canonical_cur, cur, entry.best_action_idx, sym)
                if entry.upper <= alpha:
                    return entry.upper, unmap_idx(canonical_cur, cur, entry.best_action_idx, sym)
                if entry.lower == entry.upper:
                    return entry.lower, unmap_idx(canonical_cur, cur, entry.best_action_idx, sym)
                if entry.lower > alpha:
                    alpha = entry.lower
                if entry.upper < beta:
                    beta = entry.upper

            alpha_orig = alpha
            ordered = self._order_actions(
                canonical_cur, canonical_cur.legal_action_indices(), hint_idx
            )
            best_val = -2
            best_idx: int | None = ordered[0]

            for idx in ordered:
                nxt = canonical_cur.apply_action_index(idx, validate=False)
                child_val, _ = search_ternary(nxt, -beta, -alpha)
                val = -child_val
                if val > best_val:
                    best_val = val
                    best_idx = idx
                if val > alpha:
                    alpha = val
                if alpha >= beta:
                    break

            if key in memo or len(memo) < self.max_memo_entries:
                prev = memo.get(key)
                lo = prev.lower if prev is not None else -1
                hi = prev.upper if prev is not None else 1
                if best_val <= alpha_orig:
                    hi = min(hi, best_val)
                    if prev is not None and prev.lower > -1:
                        best_idx_to_store = prev.best_action_idx
                    else:
                        best_idx_to_store = best_idx
                elif best_val >= beta:
                    lo = max(lo, best_val)
                    best_idx_to_store = prev.best_action_idx if prev is not None and prev.lower > best_val else best_idx
                else:
                    lo = best_val
                    hi = best_val
                    best_idx_to_store = best_idx
                memo[key] = _MemoEntry(lower=lo, upper=hi, best_action_idx=best_idx_to_store)
                if lo == hi:
                    best_idx = best_idx_to_store

            return best_val, unmap_idx(canonical_cur, cur, best_idx, sym)

        def search_dtw(cur: GameState, alpha: int, beta: int) -> tuple[int, int | None]:
            nonlocal nodes, cache_hits
            check_budget()
            nodes += 1

            if cur.is_terminal:
                if cur.outcome is Outcome.DRAW:
                    return 0, None
                return (dtw_base if cur.winner == cur.current_player else -dtw_base), None

            if self._is_sound_horizon_draw(cur):
                return 0, cur.legal_action_indices()[0]

            key, sym_id = self._state_key(cur)
            sym = Symmetry(sym_id)
            canonical_cur = transform_state(cur, sym) if sym is not Symmetry.IDENTITY else cur

            entry = memo.get(key)
            hint_idx: int | None = None
            if entry is not None:
                cache_hits += 1
                hint_idx = entry.best_action_idx
                if entry.lower >= beta:
                    return entry.lower, unmap_idx(canonical_cur, cur, entry.best_action_idx, sym)
                if entry.upper <= alpha:
                    return entry.upper, unmap_idx(canonical_cur, cur, entry.best_action_idx, sym)
                if entry.lower == entry.upper:
                    return entry.lower, unmap_idx(canonical_cur, cur, entry.best_action_idx, sym)
                if entry.lower > alpha:
                    alpha = entry.lower
                if entry.upper < beta:
                    beta = entry.upper

            alpha_orig = alpha
            ordered = self._order_actions(
                canonical_cur, canonical_cur.legal_action_indices(), hint_idx
            )
            best_val = -(dtw_base + 10)
            best_idx: int | None = ordered[0]

            for idx in ordered:
                nxt = canonical_cur.apply_action_index(idx, validate=False)
                # Widen child bounds by 1 for exact sound inversion of _parent_from_child_dtw
                c_alpha = -beta - 1
                c_beta = -alpha + 1
                child_val, _ = search_dtw(nxt, c_alpha, c_beta)
                val = _parent_from_child_dtw(child_val)
                if val > best_val:
                    best_val = val
                    best_idx = idx
                if val > alpha:
                    alpha = val
                if alpha >= beta:
                    break

            if key in memo or len(memo) < self.max_memo_entries:
                prev = memo.get(key)
                lo = prev.lower if prev is not None else -dtw_base
                hi = prev.upper if prev is not None else dtw_base
                if best_val <= alpha_orig:
                    hi = min(hi, best_val)
                    best_idx_to_store = prev.best_action_idx if prev is not None and prev.lower > -dtw_base else best_idx
                elif best_val >= beta:
                    lo = max(lo, best_val)
                    best_idx_to_store = prev.best_action_idx if prev is not None and prev.lower > best_val else best_idx
                else:
                    lo = best_val
                    hi = best_val
                    best_idx_to_store = best_idx
                memo[key] = _MemoEntry(lower=lo, upper=hi, best_action_idx=best_idx_to_store)
                if lo == hi:
                    best_idx = best_idx_to_store

            return best_val, unmap_idx(canonical_cur, cur, best_idx, sym)

        try:
            if compute_dtw:
                score, best_idx = search_dtw(state, -dtw_base - 1, dtw_base + 1)
            else:
                score, best_idx = search_ternary(state, -2, 2)

            if score > 0:
                exact_outcome = ExactOutcome.EXACT_WIN
                dtw = (dtw_base - score) if compute_dtw else None
            elif score < 0:
                exact_outcome = ExactOutcome.EXACT_LOSS
                dtw = (dtw_base + score) if compute_dtw else None
            else:
                exact_outcome = ExactOutcome.EXACT_DRAW
                dtw = None

            opt_action = (
                state.codec.decode(best_idx) if best_idx is not None else None
            )
            optimal_actions: list[Action] = [opt_action] if opt_action is not None else []

            if find_all_optimal:
                all_opt: list[Action] = []
                for idx in state.legal_action_indices():
                    nxt = state.apply_action_index(idx, validate=False)
                    if compute_dtw:
                        cv, _ = search_dtw(nxt, -dtw_base - 1, dtw_base + 1)
                        v = _parent_from_child_dtw(cv)
                    else:
                        cv, _ = search_ternary(nxt, -2, 2)
                        v = -cv
                    if v == score:
                        all_opt.append(state.codec.decode(idx))
                if all_opt:
                    optimal_actions = all_opt
                    if opt_action not in optimal_actions:
                        opt_action = optimal_actions[0]

            # Extract PV from memoization table
            pv: list[Action] = []
            if opt_action is not None:
                pv.append(opt_action)
                cur_pv = state.apply_action(opt_action, validate=False)
                seen_pv = {self._state_key(state)[0]}
                while not cur_pv.is_terminal and len(pv) < 20:
                    k_pv, s_id = self._state_key(cur_pv)
                    if k_pv in seen_pv:
                        break
                    seen_pv.add(k_pv)
                    ent = memo.get(k_pv)
                    if ent is None or ent.lower != ent.upper or ent.best_action_idx is None:
                        break
                    sym_pv = Symmetry(s_id)
                    c_pv = (
                        transform_state(cur_pv, sym_pv)
                        if sym_pv is not Symmetry.IDENTITY
                        else cur_pv
                    )
                    act_pv = c_pv.codec.decode(ent.best_action_idx)
                    if sym_pv is not Symmetry.IDENTITY:
                        act_pv = transform_action(act_pv, cur_pv.board_size, sym_pv)
                    if not cur_pv.is_legal_action(act_pv):
                        break
                    pv.append(act_pv)
                    cur_pv = cur_pv.apply_action(act_pv, validate=False)

            result = ExactSolveResult(
                outcome=exact_outcome,
                optimal_action=opt_action,
                optimal_actions=optimal_actions,
                distance_to_end_plies=dtw,
                nodes_explored=nodes,
                cache_hits=cache_hits,
                elapsed_s=time.perf_counter() - t0,
                budget_exhausted=False,
                cancelled=False,
                principal_variation=pv,
                notes=(
                    f"Mathematically proven {exact_outcome.value}"
                    + (f" (DTW={dtw} plies)" if dtw is not None else "")
                    + f" in {nodes} nodes ({cache_hits} cache hits)."
                ),
            )

            if persist_to_db and self.database is not None and result.outcome.is_proven:
                self.database.store(state, result)

            return result

        except RecursionError:
            return ExactSolveResult(
                outcome=ExactOutcome.UNKNOWN, nodes_explored=nodes, cache_hits=cache_hits,
                elapsed_s=time.perf_counter() - t0, budget_exhausted=True,
                notes="UNKNOWN: Python recursion depth exhausted before proof completion.",
            )
        except _BudgetExceeded:
            return ExactSolveResult(
                outcome=ExactOutcome.UNKNOWN,
                optimal_action=None,
                nodes_explored=nodes,
                cache_hits=cache_hits,
                elapsed_s=time.perf_counter() - t0,
                budget_exhausted=not cancelled,
                cancelled=cancelled,
                notes=(
                    "Proof cancelled before completion."
                    if cancelled
                    else f"UNKNOWN: proof budget exhausted after {nodes} nodes."
                ),
            )
