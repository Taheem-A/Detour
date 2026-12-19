"""V1 — Interpretable Graph-Theoretic Heuristic Evaluator and Agent.

Features evaluated from the perspective of `perspective_player`:
  1. Structural shortest-path distance differential (opp_dist - my_dist).
  2. Pawn-aware shortest-path differential (penalizes immediate head-on blocks).
  3. Turn tempo bonus (+0.55 if active player, -0.55 otherwise).
  4. Remaining wall inventory differential, weighted by opponent's remaining path.
  5. Path redundancy (mean width of shortest-path DAG layers).
  6. Bottleneck / wall-vulnerability differential (count of width-1 chokepoint layers
     weighted by whether the opponent still has walls to exploit them).
  7. Immediate pawn mobility differential (prevents immobilization traps).
  8. Remaining-horizon reachability awareness (penalizes positions where a player
     cannot mathematically reach the goal before `max_plies`).
  9. Immediate 1-ply tactical win/threat bonuses.

Limitations (explicitly documented):
  - Evaluates static structural features at a 1-ply horizon (or leaf nodes in V2);
    cannot foresee multi-wall trapping sequences, tempo sacrifices, or deep zugzwang.
  - Heuristic estimates are NEVER mathematically proven outcomes unless an immediate
    terminal state is reached.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
import time

from detour.agents.base import (
    Agent,
    AgentDecision,
    CancelToken,
    CandidateEvaluation,
    ProofStatus,
    SearchBudget,
)
from detour.engine import Action, GameState, Outcome


@dataclass(frozen=True)
class HeuristicWeights:
    """Configurable linear feature weights for Detour position evaluation."""

    distance_diff: float = 2.60
    pawn_aware_diff: float = 0.45
    tempo: float = 0.55
    wall_diff: float = 0.70
    redundancy_diff: float = 0.35
    bottleneck_vuln: float = 0.45
    mobility_diff: float = 0.25
    tactical_threat: float = 2.20
    horizon_unreachable_penalty: float = 4.00
    value_scale: float = 7.0


@dataclass(frozen=True)
class HeuristicFeatures:
    """Interpretable strategic features extracted for a game position."""

    my_dist: int
    opp_dist: int
    my_pawn_dist: int
    opp_pawn_dist: int
    my_walls: int
    opp_walls: int
    my_redundancy: float
    opp_redundancy: float
    my_bottlenecks: int
    opp_bottlenecks: int
    my_mobility: int
    opp_mobility: int
    my_turn: bool
    my_can_finish_in_horizon: bool
    opp_can_finish_in_horizon: bool
    raw_score: float


def _shortest_path_dag_metrics(state: GameState, player: int) -> tuple[int, float, int]:
    """Compute (shortest_dist, redundancy, bottleneck_count) via bitboard BFS.

    - `shortest_dist`: exact structural BFS distance D to player's goal row.
    - `bottleneck_count`: number of edges along player's shortest path whose
      blockage either disconnects the player (graph bridge) or forces a
      detour of >= +2 steps (tight funnel / high wall vulnerability).
    - `redundancy`: inverse vulnerability metric measuring alternative route
      resilience along the shortest path (higher = more open parallel lanes).
    """
    n = state.board_size
    geom = state._geom
    r, c = state.positions[player]
    start_cell = r * n + c
    goal_mask = geom.row_0_mask if player == 0 else geom.row_last_mask

    dist, path_h, path_v = state._bitboard_shortest_path_edge_masks(player)
    if dist is None:
        return n * n, 0.0, n
    if dist == 0:
        return 0, float(n), 0

    h_open_base, v_open_base = state._open_masks()
    bottlenecks = 0
    total_detour = 0
    edges_checked = 0

    # Inspect H-walls along player's shortest path
    rem = path_h
    while rem:
        lsb = rem & -rem
        edges_checked += 1
        alt = state._bitboard_shortest_distance(
            start_cell, goal_mask, h_open_base & ~lsb, v_open_base
        )
        if alt is None:
            bottlenecks += 1
            total_detour += 4
        else:
            delta = alt - dist
            total_detour += delta
            if delta >= 2:
                bottlenecks += 1
        rem ^= lsb

    # Inspect V-walls along player's shortest path
    rem = path_v
    v_table = geom.v_idx_to_cell_bit
    while rem:
        lsb = rem & -rem
        idx = lsb.bit_length() - 1
        edges_checked += 1
        alt = state._bitboard_shortest_distance(
            start_cell, goal_mask, h_open_base, v_open_base & ~v_table[idx]
        )
        if alt is None:
            bottlenecks += 1
            total_detour += 4
        else:
            delta = alt - dist
            total_detour += delta
            if delta >= 2:
                bottlenecks += 1
        rem ^= lsb

    mean_detour = total_detour / max(1, edges_checked)
    # Redundancy is high (~1.0 - 2.0) when blocking any single edge adds <= 1 step,
    # and drops toward 0 when edges are bridges or deep-detour funnels.
    redundancy = max(0.0, 3.0 - mean_detour)
    return dist, redundancy, bottlenecks


class HeuristicEvaluator:
    """Stateless interpretable heuristic position evaluator."""

    def __init__(self, weights: HeuristicWeights | None = None) -> None:
        self.weights = weights or HeuristicWeights()

    def extract_features(
        self, state: GameState, perspective_player: int | None = None
    ) -> HeuristicFeatures:
        me = state.current_player if perspective_player is None else perspective_player
        opp = 1 - me
        w = self.weights

        my_dist, my_red, my_bn = _shortest_path_dag_metrics(state, me)
        opp_dist, opp_red, opp_bn = _shortest_path_dag_metrics(state, opp)

        my_pdist_opt = state.shortest_path_length(me, respect_opponent=True)
        opp_pdist_opt = state.shortest_path_length(opp, respect_opponent=True)
        my_pdist = my_pdist_opt if my_pdist_opt is not None else my_dist + 3
        opp_pdist = opp_pdist_opt if opp_pdist_opt is not None else opp_dist + 3

        my_walls = state.walls_remaining[me]
        opp_walls = state.walls_remaining[opp]

        my_mob = len(state.legal_pawn_moves(me))
        opp_mob = len(state.legal_pawn_moves(opp))

        my_turn = state.current_player == me
        rem = state.remaining_plies
        # A movement consumes at most two open structural edges. The ceil(d/2)
        # turn lower bound allows jumps and remains safe as walls are added.
        my_needed = max(0, 2 * ((my_dist + 1) // 2) - (1 if my_turn else 0))
        opp_needed = max(0, 2 * ((opp_dist + 1) // 2) - (0 if my_turn else 1))
        my_can_finish = my_needed <= rem
        opp_can_finish = opp_needed <= rem

        # Score composition
        score = 0.0
        score += w.distance_diff * (opp_dist - my_dist)
        score += w.pawn_aware_diff * ((opp_pdist - opp_dist) - (my_pdist - my_dist))
        score += w.tempo if my_turn else -w.tempo

        # Wall value scales with how much path remains to obstruct
        wall_scale = min(1.0, max(my_dist, opp_dist) / max(1.0, state.board_size - 1.0))
        score += w.wall_diff * (my_walls - opp_walls) * (0.4 + 0.6 * wall_scale)

        score += w.redundancy_diff * (my_red - opp_red)

        # Bottlenecks matter specifically when the adversary still has walls
        my_vuln = my_bn * (1.0 if opp_walls > 0 else 0.2)
        opp_vuln = opp_bn * (1.0 if my_walls > 0 else 0.2)
        score += w.bottleneck_vuln * (opp_vuln - my_vuln)

        score += w.mobility_diff * (my_mob - opp_mob)

        # Immediate one-turn tactical race threat, including jumps and diagonals.
        if my_turn and my_pdist == 1:
            score += w.tactical_threat * 2.0
        elif not my_turn and opp_pdist == 1:
            score -= w.tactical_threat * 2.0
        elif my_dist == 1:
            score += w.tactical_threat * 0.5
        elif opp_dist == 1:
            score -= w.tactical_threat * 0.5

        # Remaining-horizon reachability
        if not my_can_finish and opp_can_finish:
            score -= w.horizon_unreachable_penalty
        elif my_can_finish and not opp_can_finish:
            score += w.horizon_unreachable_penalty
        elif not my_can_finish and not opp_can_finish:
            # Goal-unreachable horizon estimate; immobilization may still win.
            score *= 0.15

        return HeuristicFeatures(
            my_dist=my_dist,
            opp_dist=opp_dist,
            my_pawn_dist=my_pdist,
            opp_pawn_dist=opp_pdist,
            my_walls=my_walls,
            opp_walls=opp_walls,
            my_redundancy=my_red,
            opp_redundancy=opp_red,
            my_bottlenecks=my_bn,
            opp_bottlenecks=opp_bn,
            my_mobility=my_mob,
            opp_mobility=opp_mob,
            my_turn=my_turn,
            my_can_finish_in_horizon=my_can_finish,
            opp_can_finish_in_horizon=opp_can_finish,
            raw_score=score,
        )

    def evaluate_raw(
        self, state: GameState, perspective_player: int | None = None
    ) -> float:
        """Fast raw score from `perspective_player`'s viewpoint (unbounded)."""
        me = state.current_player if perspective_player is None else perspective_player
        if state.is_terminal:
            if state.outcome is Outcome.DRAW:
                return 0.0
            return 10_000.0 if state.winner == me else -10_000.0
        return self.extract_features(state, me).raw_score

    def evaluate_fast(
        self, state: GameState, perspective_player: int | None = None
    ) -> float:
        """Ultra-fast evaluation for deep minimax leaf nodes (bitboard BFS + walls + mobility)."""
        me = state.current_player if perspective_player is None else perspective_player
        if state.is_terminal:
            if state.outcome is Outcome.DRAW:
                return 0.0
            return 10_000.0 if state.winner == me else -10_000.0

        opp = 1 - me
        w = self.weights
        my_dist = state.shortest_path_length(me)
        opp_dist = state.shortest_path_length(opp)
        if my_dist is None:
            return -9_000.0
        if opp_dist is None:
            return 9_000.0

        my_turn = state.current_player == me
        rem = state.remaining_plies
        my_needed = max(0, 2 * ((my_dist + 1) // 2) - (1 if my_turn else 0))
        opp_needed = max(0, 2 * ((opp_dist + 1) // 2) - (0 if my_turn else 1))

        score = w.distance_diff * (opp_dist - my_dist)
        score += w.tempo if my_turn else -w.tempo

        my_walls = state.walls_remaining[me]
        opp_walls = state.walls_remaining[opp]
        wall_scale = min(1.0, max(my_dist, opp_dist) / max(1.0, state.board_size - 1.0))
        score += w.wall_diff * (my_walls - opp_walls) * (0.4 + 0.6 * wall_scale)

        my_destinations = state.movement_destinations(me).values()
        opp_destinations = state.movement_destinations(opp).values()
        score += w.mobility_diff * (len(my_destinations) - len(opp_destinations))
        if my_turn and any(r == state.config.goal_row(me) for r, _ in my_destinations):
            score += w.tactical_threat * 2.0
        elif not my_turn and any(r == state.config.goal_row(opp) for r, _ in opp_destinations):
            score -= w.tactical_threat * 2.0

        if my_needed > rem and opp_needed <= rem:
            score -= w.horizon_unreachable_penalty
        elif my_needed <= rem and opp_needed > rem:
            score += w.horizon_unreachable_penalty
        elif my_needed > rem and opp_needed > rem:
            score *= 0.15

        return score

    def score_to_value(self, raw_score: float) -> float:
        """Map heuristic score into smooth [-1.0, +1.0] value estimate."""
        return math.tanh(raw_score / self.weights.value_scale)


class HeuristicAgent(Agent):
    """V1 — 1-ply strategic agent using interpretable graph-theoretic evaluation."""

    agent_id = "v1_heuristic"
    display_name = "V1 — Heuristic"
    tier = "V1"

    def __init__(
        self,
        weights: HeuristicWeights | None = None,
        seed: int | None = None,
        tie_noise: float = 1e-4,
    ) -> None:
        self.evaluator = HeuristicEvaluator(weights)
        self._rng = random.Random(seed)
        self._tie_noise = tie_noise

    def select_action(
        self,
        state: GameState,
        budget: SearchBudget | None = None,
        cancel_token: CancelToken | None = None,
    ) -> AgentDecision:
        t0 = time.perf_counter()
        legal = state.legal_actions()
        if not legal:
            raise ValueError("Cannot select action in terminal state.")

        me = state.current_player
        scored: list[tuple[float, float, Action, ProofStatus]] = []
        nodes = 0
        cancelled = False

        for act in legal:
            if cancel_token is not None and cancel_token.is_cancelled and scored:
                cancelled = True
                break
            nxt = state.apply_action(act, validate=False)
            nodes += 1
            if nxt.is_terminal:
                if nxt.outcome is Outcome.DRAW:
                    raw = 0.0
                    val = 0.0
                    status = ProofStatus.PROVEN_DRAW
                elif nxt.winner == me:
                    raw = 10_000.0
                    val = 1.0
                    status = ProofStatus.PROVEN_WIN
                else:
                    raw = -10_000.0
                    val = -1.0
                    status = ProofStatus.PROVEN_LOSS
            else:
                raw = self.evaluator.evaluate_raw(nxt, perspective_player=me)
                val = self.evaluator.score_to_value(raw)
                status = ProofStatus.HEURISTIC_ESTIMATED
            jitter = self._rng.uniform(-self._tie_noise, self._tie_noise) if self._tie_noise > 0 else 0.0
            scored.append((raw + jitter, val, act, status))

        scored.sort(key=lambda x: x[0], reverse=True)
        best_raw, best_val, best_act, best_status = scored[0]

        # Only proven if best action immediately wins, or EVERY legal action is proven
        all_proven = all(s[3].is_proven for s in scored) and not cancelled
        if best_status is ProofStatus.PROVEN_WIN:
            root_status = ProofStatus.PROVEN_WIN
        elif all_proven:
            root_status = best_status
        else:
            root_status = ProofStatus.HEURISTIC_ESTIMATED

        dt = time.perf_counter() - t0
        candidates = [
            CandidateEvaluation(
                action=act,
                score=raw,
                value=val,
                proof_status=st,
            )
            for raw, val, act, st in scored[:12]
        ]

        return AgentDecision(
            action=best_act,
            agent_id=self.agent_id,
            decision_time_s=dt,
            proof_status=root_status,
            value_estimate=best_val,
            raw_score=best_raw,
            search_depth=1,
            nodes_explored=nodes,
            principal_variation=[best_act],
            candidates=candidates,
            cancelled=cancelled,
            notes="1-ply graph-theoretic heuristic (shortest path, walls, redundancy, bottlenecks, mobility).",
        )
