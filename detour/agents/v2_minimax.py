"""V2 — Negamax Alpha-Beta Search with Iterative Deepening, Transposition Tables, and Move Ordering."""

from __future__ import annotations

from dataclasses import dataclass
import math
import time

from detour.agents.base import (
    Agent,
    AgentDecision,
    CancelToken,
    CandidateEvaluation,
    ProofStatus,
    SearchBudget,
)
from detour.agents.v1_heuristic import HeuristicEvaluator, HeuristicWeights
from detour.engine import Action, ActionType, GameState, Outcome

_INF = 1_000_000.0
_MATE_SCORE = 100_000.0
_MATE_THRESHOLD = 90_000.0

_TT_EXACT = 0
_TT_LOWER = 1
_TT_UPPER = 2


class _SearchAborted(Exception):
    """Internal control-flow signal for clean time/node/user cancellation."""


@dataclass(slots=True)
class _TTEntry:
    depth: int
    score: float
    flag: int
    best_action_idx: int | None
    is_proven: bool


class MinimaxAgent(Agent):
    """V2 — Negamax with alpha-beta pruning, iterative deepening, and horizon-aware TT.

    Strictly distinguishes mathematically proven terminal outcomes from
    depth-limited heuristic search evaluations.
    """

    agent_id = "v2_minimax"
    display_name = "V2 — Minimax (Alpha-Beta)"
    tier = "V2"

    def __init__(
        self,
        *,
        default_depth: int = 4,
        default_time_limit_s: float = 2.0,
        default_max_nodes: int | None = None,
        use_alpha_beta: bool = True,
        use_transposition_table: bool = True,
        use_move_ordering: bool = True,
        max_tt_size: int = 200_000,
        weights: HeuristicWeights | None = None,
    ) -> None:
        self.default_depth = default_depth
        self.default_time_limit_s = default_time_limit_s
        self.default_max_nodes = default_max_nodes
        self.use_alpha_beta = use_alpha_beta
        self.use_transposition_table = use_transposition_table
        self.use_move_ordering = use_move_ordering
        self.max_tt_size = max_tt_size
        self.evaluator = HeuristicEvaluator(weights)
        self._tt: dict[tuple[object, ...], _TTEntry] = {}
        self._killers: dict[int, list[int]] = {}

    def reset(self) -> None:
        self._tt.clear()
        self._killers.clear()

    @staticmethod
    def _tt_key(state: GameState) -> tuple[object, ...]:
        """Collision-free horizon-aware transposition table key."""
        return (
            state.zobrist_full_hash,
            state.positions,
            state.walls_remaining,
            state.h_walls,
            state.v_walls,
            state.current_player,
            state.remaining_plies,
        )

    @staticmethod
    def _to_tt_score(score: float, ply: int) -> float:
        if score >= _MATE_THRESHOLD:
            return score + ply
        if score <= -_MATE_THRESHOLD:
            return score - ply
        return score

    @staticmethod
    def _from_tt_score(score: float, ply: int) -> float:
        if score >= _MATE_THRESHOLD:
            return score - ply
        if score <= -_MATE_THRESHOLD:
            return score + ply
        return score

    def _order_action_indices(
        self,
        state: GameState,
        indices: tuple[int, ...],
        tt_best_idx: int | None,
        ply: int,
    ) -> list[int]:
        if not self.use_move_ordering or len(indices) <= 1:
            return list(indices)

        n = state.board_size
        me = state.current_player
        opp = 1 - me
        my_r, my_c = state.positions[me]
        opp_r, opp_c = state.positions[opp]
        goal_row = state.config.goal_row(me)
        codec = state.codec
        h_offset = codec.h_offset
        v_offset = codec.v_offset

        has_walls = state.walls_remaining[me] > 0
        opp_h_mask = 0
        opp_v_mask = 0
        my_h_mask = 0
        my_v_mask = 0
        if has_walls:
            _, opp_h_mask, opp_v_mask = state._bitboard_shortest_path_edge_masks(opp)
            _, my_h_mask, my_v_mask = state._bitboard_shortest_path_edge_masks(me)

        killers = self._killers.get(ply, [])

        def priority(idx: int) -> int:
            if idx == tt_best_idx:
                return 1_000_000
            if idx < 4:
                # Pawn move
                act = codec.decode(idx)
                assert act.direction is not None
                dr, dc = act.direction.delta
                nr = my_r + dr
                if nr == goal_row:
                    return 500_000
                # Moving closer to goal row gets high priority
                old_row_dist = abs(my_r - goal_row)
                new_row_dist = abs(nr - goal_row)
                if new_row_dist < old_row_dist:
                    return 50_000
                if new_row_dist == old_row_dist:
                    return 25_000
                return 15_000

            score = 0
            if idx in killers:
                score += 35_000

            if idx < v_offset:
                h_bit_idx = idx - h_offset
                bit = 1 << h_bit_idx
                if opp_h_mask & bit:
                    score += 40_000
                if my_h_mask & bit:
                    score -= 8_000
                wr, wc = divmod(h_bit_idx, n)
                if abs(wr - opp_r) <= 1 and abs(wc - opp_c) <= 1:
                    score += 10_000
            else:
                v_bit_idx = idx - v_offset
                bit = 1 << v_bit_idx
                if opp_v_mask & bit:
                    score += 40_000
                if my_v_mask & bit:
                    score -= 8_000
                wr, wc = divmod(v_bit_idx, n - 1)
                if abs(wr - opp_r) <= 1 and abs(wc - opp_c) <= 1:
                    score += 10_000
            return score

        return sorted(indices, key=priority, reverse=True)

    def _record_killer(self, ply: int, action_idx: int) -> None:
        slots = self._killers.setdefault(ply, [])
        if action_idx in slots:
            return
        slots.insert(0, action_idx)
        if len(slots) > 2:
            slots.pop()

    def _extract_pv(self, state: GameState, first_action: Action, max_len: int) -> list[Action]:
        pv = [first_action]
        cur = state.apply_action(first_action, validate=False)
        seen = {self._tt_key(state)}
        while not cur.is_terminal and len(pv) < max_len:
            key = self._tt_key(cur)
            if key in seen:
                break
            seen.add(key)
            entry = self._tt.get(key)
            if entry is None or entry.best_action_idx is None:
                break
            act = cur.codec.decode(entry.best_action_idx)
            if not cur.is_legal_action(act):
                break
            pv.append(act)
            cur = cur.apply_action(act, validate=False)
        return pv

    def _proof_from_score(self, score: float, is_proven: bool) -> ProofStatus:
        if not is_proven:
            return ProofStatus.SEARCH_SUPPORTED
        if score >= _MATE_THRESHOLD:
            return ProofStatus.PROVEN_WIN
        if score <= -_MATE_THRESHOLD:
            return ProofStatus.PROVEN_LOSS
        return ProofStatus.PROVEN_DRAW

    def select_action(
        self,
        state: GameState,
        budget: SearchBudget | None = None,
        cancel_token: CancelToken | None = None,
    ) -> AgentDecision:
        t0 = time.perf_counter()
        legal_indices = state.legal_action_indices()
        if not legal_indices:
            raise ValueError("Cannot select action in terminal state.")

        max_depth = (
            budget.max_depth
            if budget is not None and budget.max_depth is not None
            else self.default_depth
        )
        time_limit = (
            budget.time_limit_s
            if budget is not None and budget.time_limit_s is not None
            else self.default_time_limit_s
        )
        max_nodes = (
            budget.max_nodes
            if budget is not None and budget.max_nodes is not None
            else self.default_max_nodes
        )

        deadline = (t0 + time_limit) if time_limit is not None else None
        self._killers.clear()
        if len(self._tt) > self.max_tt_size:
            self._tt.clear()

        nodes = 0
        cancelled = False

        def check_limits() -> None:
            nonlocal cancelled
            if cancel_token is not None and cancel_token.is_cancelled:
                cancelled = True
                raise _SearchAborted()
            if max_nodes is not None and nodes >= max_nodes:
                raise _SearchAborted()
            if deadline is not None and (nodes & 63) == 0:
                if time.perf_counter() >= deadline:
                    raise _SearchAborted()

        def negamax(
            cur_state: GameState,
            depth: int,
            alpha: float,
            beta: float,
            ply: int,
        ) -> tuple[float, bool]:
            nonlocal nodes
            nodes += 1
            check_limits()

            if cur_state.is_terminal:
                if cur_state.outcome is Outcome.DRAW:
                    return 0.0, True
                if cur_state.winner == cur_state.current_player:
                    return _MATE_SCORE - ply, True
                return -(_MATE_SCORE - ply), True

            if depth <= 0:
                return self.evaluator.evaluate_fast(cur_state, cur_state.current_player), False

            tt_key = self._tt_key(cur_state)
            tt_best_idx: int | None = None
            if self.use_transposition_table:
                entry = self._tt.get(tt_key)
                if entry is not None:
                    tt_best_idx = entry.best_action_idx
                    if entry.is_proven or entry.depth >= depth:
                        tt_val = self._from_tt_score(entry.score, ply)
                        if entry.flag == _TT_EXACT:
                            return tt_val, entry.is_proven
                        if self.use_alpha_beta:
                            if entry.flag == _TT_LOWER:
                                if tt_val > alpha:
                                    alpha = tt_val
                            elif entry.flag == _TT_UPPER:
                                if tt_val < beta:
                                    beta = tt_val
                            if alpha >= beta:
                                return tt_val, entry.is_proven

            alpha_orig = alpha
            ordered = self._order_action_indices(
                cur_state, cur_state.legal_action_indices(), tt_best_idx, ply
            )

            best_val = -_INF
            best_idx: int | None = ordered[0]
            best_child_proven = False
            all_children_proven = True
            cutoff_happened = False

            for idx in ordered:
                nxt = cur_state.apply_action_index(idx, validate=False)
                child_val, child_proven = negamax(nxt, depth - 1, -beta, -alpha, ply + 1)
                val = -child_val

                if not child_proven:
                    all_children_proven = False

                if val > best_val:
                    best_val = val
                    best_idx = idx
                    best_child_proven = child_proven

                if self.use_alpha_beta:
                    if val > alpha:
                        alpha = val
                    if alpha >= beta:
                        cutoff_happened = True
                        if idx >= 4:
                            self._record_killer(ply, idx)
                        break

            # Determine mathematically sound proof status for this node:
            # - A proven winning child always proves a win for this node.
            # - An alpha-beta cutoff triggered by a proven child proves the bound >= beta.
            # - Without a cutoff, the node is proven iff every child was proven.
            if best_child_proven and (best_val >= _MATE_THRESHOLD or cutoff_happened):
                node_proven = True
            elif not cutoff_happened and all_children_proven:
                node_proven = True
            else:
                node_proven = False

            if self.use_transposition_table and len(self._tt) < self.max_tt_size:
                if best_val <= alpha_orig:
                    flag = _TT_UPPER
                elif self.use_alpha_beta and best_val >= beta:
                    flag = _TT_LOWER
                else:
                    flag = _TT_EXACT
                self._tt[tt_key] = _TTEntry(
                    depth=depth,
                    score=self._to_tt_score(best_val, ply),
                    flag=flag,
                    best_action_idx=best_idx,
                    is_proven=node_proven,
                )

            return best_val, node_proven

        # Iterative deepening loop
        codec = state.codec
        best_action_idx = legal_indices[0]
        best_score = 0.0
        best_proven = False
        completed_depth = 0
        root_candidates: list[CandidateEvaluation] = []

        for current_depth in range(1, max_depth + 1):
            try:
                if cancel_token is not None and cancel_token.is_cancelled:
                    cancelled = True
                    break
                if deadline is not None and current_depth > 1 and time.perf_counter() >= deadline:
                    break

                tt_root = self._tt.get(self._tt_key(state)) if self.use_transposition_table else None
                tt_best = tt_root.best_action_idx if tt_root is not None else best_action_idx
                ordered_root = self._order_action_indices(state, legal_indices, tt_best, 0)

                iter_best_val = -_INF
                iter_best_idx = ordered_root[0]
                iter_best_proven = False
                iter_all_proven = True
                alpha = -_INF
                beta = _INF
                iter_scores: list[tuple[float, int, bool]] = []

                for idx in ordered_root:
                    nxt = state.apply_action_index(idx, validate=False)
                    # Search root children with full or narrow window
                    child_val, child_proven = negamax(
                        nxt, current_depth - 1, -beta, -alpha, 1
                    )
                    val = -child_val
                    iter_scores.append((val, idx, child_proven))

                    if not child_proven:
                        iter_all_proven = False
                    if val > iter_best_val:
                        iter_best_val = val
                        iter_best_idx = idx
                        iter_best_proven = child_proven
                    if self.use_alpha_beta and val > alpha:
                        alpha = val
                    # Short-circuit immediately if we proved a forced winning move!
                    if iter_best_proven and iter_best_val >= _MATE_THRESHOLD:
                        break

                # Iteration completed cleanly — commit results
                best_action_idx = iter_best_idx
                best_score = iter_best_val
                best_proven = (
                    (iter_best_proven and iter_best_val >= _MATE_THRESHOLD)
                    or iter_all_proven
                )
                completed_depth = current_depth

                if self.use_transposition_table and len(self._tt) < self.max_tt_size:
                    self._tt[self._tt_key(state)] = _TTEntry(
                        depth=current_depth,
                        score=best_score,
                        flag=_TT_EXACT,
                        best_action_idx=best_action_idx,
                        is_proven=best_proven,
                    )

                iter_scores.sort(key=lambda item: item[0], reverse=True)
                root_candidates = [
                    CandidateEvaluation(
                        action=codec.decode(idx),
                        score=sc,
                        value=(
                            1.0
                            if prov and sc >= _MATE_THRESHOLD
                            else (-1.0 if prov and sc <= -_MATE_THRESHOLD else (0.0 if prov else self.evaluator.score_to_value(sc)))
                        ),
                        proof_status=self._proof_from_score(sc, prov),
                    )
                    for sc, idx, prov in iter_scores[:12]
                ]

                # No need to deepen further once outcome is mathematically proven!
                if best_proven:
                    break

            except _SearchAborted:
                break

        best_action = codec.decode(best_action_idx)
        proof_status = self._proof_from_score(best_score, best_proven)
        if proof_status is ProofStatus.PROVEN_WIN:
            value_est = 1.0
        elif proof_status is ProofStatus.PROVEN_LOSS:
            value_est = -1.0
        elif proof_status is ProofStatus.PROVEN_DRAW:
            value_est = 0.0
        else:
            value_est = self.evaluator.score_to_value(best_score)

        pv = self._extract_pv(state, best_action, max(completed_depth, 1) + 2)
        dt = time.perf_counter() - t0

        if not root_candidates:
            root_candidates = [
                CandidateEvaluation(
                    action=best_action,
                    score=best_score,
                    value=value_est,
                    proof_status=proof_status,
                )
            ]

        return AgentDecision(
            action=best_action,
            agent_id=self.agent_id,
            decision_time_s=dt,
            proof_status=proof_status,
            value_estimate=value_est,
            raw_score=best_score,
            search_depth=completed_depth,
            nodes_explored=nodes,
            principal_variation=pv,
            candidates=root_candidates,
            cancelled=cancelled,
            notes=(
                f"Negamax AB={self.use_alpha_beta}, TT={self.use_transposition_table}, "
                f"depth={completed_depth}, nodes={nodes}"
            ),
        )
