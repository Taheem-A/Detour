"""V5 — Hybrid AI combining exact solving, graph-tactical analysis, neural guidance, and search."""

from __future__ import annotations

from pathlib import Path
import time

import torch

from detour.agents.base import (
    Agent,
    AgentDecision,
    CancelToken,
    CandidateEvaluation,
    ProofStatus,
    SearchBudget,
)
from detour.agents.v1_heuristic import HeuristicEvaluator
from detour.agents.v2_minimax import MinimaxAgent
from detour.agents.v4_neural_mcts import NeuralMCTSAgent
from detour.engine import GameState
from detour.neural.checkpoint import load_checkpoint
from detour.neural.network import DetourResNet, resolve_torch_device
from detour.solver import ExactOutcome, ExactSolver, SolvedPositionDB


class HybridAgent(Agent):
    """V5 — Dynamic Multi-Tier Hybrid Game-Playing Agent.

    Decision hierarchy (strict epistemic priority):
      1. Persistent SolvedPositionDB lookup (exact proof -> immediate override).
      2. Immediate graph-tactical 1-ply winning move / immobilization trap check.
      3. Bounded live ExactSolver attempt when position complexity is tractable.
         If mathematically proven, exact result ALWAYS overrides heuristic/neural search.
      4. Fallback to strongest available search method:
         - If a TRAINED board-compatible DetourResNet checkpoint is loaded:
           Neural-Guided PUCT MCTS (augmented with tactical opponent-threat filtering
           and neural policy/value evaluation).
         - Otherwise: V2 Minimax Alpha-Beta Iterative Deepening with V1 graph evaluator
           (plus optional neural value diagnostics if an untrained model was inspected).
    """

    agent_id = "v5_hybrid"
    display_name = "V5 — Hybrid (Exact + Search + Neural)"
    tier = "V5"

    def __init__(
        self,
        *,
        checkpoint_path: str | Path | None = None,
        model: DetourResNet | None = None,
        model_is_trained: bool = False,
        solved_db: SolvedPositionDB | None = None,
        device: str | torch.device = "auto",
        default_time_limit_s: float = 2.5,
        exact_node_budget: int = 40_000,
        exact_time_fraction: float = 0.4,
        minimax_default_depth: int = 4,
        neural_default_sims: int = 160,
        seed: int | None = None,
    ) -> None:
        self.device = (
            device
            if isinstance(device, torch.device)
            else resolve_torch_device(device)
        )
        self.default_time_limit_s = default_time_limit_s
        self.exact_node_budget = exact_node_budget
        self.exact_time_fraction = exact_time_fraction
        self.minimax_default_depth = minimax_default_depth
        self.neural_default_sims = neural_default_sims
        self._seed = seed

        self.solved_db = solved_db
        self.exact_solver = ExactSolver(use_symmetry=True, database=solved_db)
        self.evaluator = HeuristicEvaluator()
        self.minimax = MinimaxAgent(
            default_depth=minimax_default_depth,
            default_time_limit_s=default_time_limit_s,
        )

        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
        self.neural_model: DetourResNet | None = None
        self.neural_is_trained: bool = False
        self.neural_agent: NeuralMCTSAgent | None = None

        if model is not None:
            self.neural_model = model.to(self.device).eval()
            self.neural_is_trained = model_is_trained
        elif self.checkpoint_path is not None and self.checkpoint_path.exists():
            loaded, meta, _ = load_checkpoint(self.checkpoint_path, device=self.device)
            self.neural_model = loaded
            self.neural_is_trained = meta.is_trained

        if self.neural_model is not None and self.neural_is_trained:
            self.neural_agent = NeuralMCTSAgent(
                model=self.neural_model,
                device=self.device,
                is_trained=True,
                checkpoint_path=self.checkpoint_path,
                default_simulations=neural_default_sims,
                eval_batch_size=8,
                seed=seed,
            )

    def reset(self) -> None:
        self.minimax.reset()
        self.exact_solver.clear_cache()

    @staticmethod
    def _is_exact_tractable(state: GameState) -> bool:
        """Heuristic gate deciding whether a live exact proof is worth attempting."""
        n = state.board_size
        w_tot = state.walls_remaining[0] + state.walls_remaining[1]
        rem = state.remaining_plies
        if n <= 3:
            return True
        if rem <= 8:
            return True
        d0 = state.shortest_path_length(0) or n * n
        d1 = state.shortest_path_length(1) or n * n
        min_d = min(d0, d1)
        if w_tot == 0 and min_d <= 4:
            return True
        if w_tot <= 2 and min_d <= 3 and n <= 5:
            return True
        return False

    @staticmethod
    def _proof_from_exact(outcome: ExactOutcome) -> ProofStatus:
        if outcome is ExactOutcome.EXACT_WIN:
            return ProofStatus.PROVEN_WIN
        if outcome is ExactOutcome.EXACT_LOSS:
            return ProofStatus.PROVEN_LOSS
        return ProofStatus.PROVEN_DRAW

    @staticmethod
    def _value_from_exact(outcome: ExactOutcome) -> float:
        if outcome is ExactOutcome.EXACT_WIN:
            return 1.0
        if outcome is ExactOutcome.EXACT_LOSS:
            return -1.0
        return 0.0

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

        total_time = (
            budget.time_limit_s
            if budget is not None and budget.time_limit_s is not None
            else self.default_time_limit_s
        )
        max_nodes = budget.max_nodes if budget is not None else None

        # Tier 1: Persistent exact database lookup (always highest precedence)
        if self.solved_db is not None:
            db_hit = self.solved_db.lookup(state)
            if db_hit is not None and db_hit.outcome.is_proven and db_hit.optimal_action is not None:
                p_status = self._proof_from_exact(db_hit.outcome)
                val = self._value_from_exact(db_hit.outcome)
                return AgentDecision(
                    action=db_hit.optimal_action,
                    agent_id=self.agent_id,
                    decision_time_s=time.perf_counter() - t0,
                    proof_status=p_status,
                    value_estimate=val,
                    raw_score=val,
                    search_depth=db_hit.distance_to_end_plies,
                    nodes_explored=0,
                    principal_variation=db_hit.principal_variation or [db_hit.optimal_action],
                    candidates=[
                        CandidateEvaluation(
                            action=db_hit.optimal_action,
                            score=val,
                            value=val,
                            proof_status=p_status,
                        )
                    ],
                    solver_status=f"PROVEN_DB:{db_hit.outcome.value}",
                    notes="Exact optimal move retrieved from SolvedPositionDB.",
                )

        # Tier 2: Immediate 1-ply tactical win (goal reach or immobilization trap)
        tactical_checks = 0
        win_act = None
        for act in legal:
            if (cancel_token is not None and cancel_token.is_cancelled) or time.perf_counter() - t0 >= total_time or (max_nodes is not None and tactical_checks >= max_nodes):
                break
            tactical_checks += 1
            nxt = state.apply_action(act, validate=False)
            if nxt.is_terminal and nxt.winner == state.current_player:
                win_act = act
                break
        if win_act is not None:
            return AgentDecision(
                action=win_act,
                agent_id=self.agent_id,
                decision_time_s=time.perf_counter() - t0,
                proof_status=ProofStatus.PROVEN_WIN,
                value_estimate=1.0,
                raw_score=1.0,
                search_depth=1,
                nodes_explored=tactical_checks,
                principal_variation=[win_act],
                candidates=[
                    CandidateEvaluation(
                        action=win_act,
                        score=1.0,
                        value=1.0,
                        proof_status=ProofStatus.PROVEN_WIN,
                    )
                ],
                solver_status="TACTICAL_PROVEN_WIN_IN_1",
                notes="Immediate 1-ply forced win detected by graph-tactical analyzer.",
            )

        # Tier 3: Bounded live exact mathematical solver when tractable
        solver_status = "SKIPPED (position too large for live exact proof)"
        exact_nodes_used = 0
        if (self._is_exact_tractable(state)
                and (max_nodes is None or tactical_checks < max_nodes)
                and time.perf_counter() - t0 < total_time):
            exact_time = min(1.5, total_time * self.exact_time_fraction, total_time - (time.perf_counter() - t0))
            exact_nodes = (
                min(self.exact_node_budget, max_nodes - tactical_checks)
                if max_nodes is not None
                else self.exact_node_budget
            )
            exact_res = self.exact_solver.solve(
                state,
                max_nodes=exact_nodes,
                time_limit_s=exact_time,
                compute_dtw=(state.board_size <= 3),
                cancel_token=cancel_token,
                persist_to_db=(self.solved_db is not None),
            )
            exact_nodes_used = exact_res.nodes_explored
            if exact_res.outcome.is_proven and exact_res.optimal_action is not None:
                p_status = self._proof_from_exact(exact_res.outcome)
                val = self._value_from_exact(exact_res.outcome)
                return AgentDecision(
                    action=exact_res.optimal_action,
                    agent_id=self.agent_id,
                    decision_time_s=time.perf_counter() - t0,
                    proof_status=p_status,
                    value_estimate=val,
                    raw_score=val,
                    search_depth=exact_res.distance_to_end_plies,
                    nodes_explored=tactical_checks + exact_res.nodes_explored,
                    principal_variation=exact_res.principal_variation or [exact_res.optimal_action],
                    candidates=[
                        CandidateEvaluation(
                            action=exact_res.optimal_action,
                            score=val,
                            value=val,
                            proof_status=p_status,
                        )
                    ],
                    solver_status=f"PROVEN_LIVE:{exact_res.outcome.value}",
                    notes=exact_res.notes,
                )
            solver_status = f"UNKNOWN ({exact_res.nodes_explored} nodes; falling back to search)"

        # Tier 4: Fallback to strongest available search method
        elapsed = time.perf_counter() - t0
        rem_time = max(0.0, total_time - elapsed)
        rem_nodes = (
            max(0, max_nodes - exact_nodes_used - tactical_checks)
            if max_nodes is not None
            else None
        )

        if rem_time <= 0 or rem_nodes == 0 or (cancel_token is not None and cancel_token.is_cancelled):
            return AgentDecision(
                action=legal[0], agent_id=self.agent_id,
                decision_time_s=time.perf_counter() - t0,
                proof_status=ProofStatus.SEARCH_SUPPORTED,
                nodes_explored=tactical_checks + exact_nodes_used,
                cancelled=bool(cancel_token and cancel_token.is_cancelled),
                solver_status=solver_status, notes="Search stopped before a fallback could run.",
            )

        # Use trained neural MCTS if a compatible trained checkpoint is loaded
        if (
            self.neural_agent is not None
            and self.neural_is_trained
            and self.neural_agent.board_size == state.board_size
        ):
            sims = (
                budget.max_simulations
                if budget is not None and budget.max_simulations is not None
                else self.neural_default_sims
            )
            n_budget = SearchBudget(
                time_limit_s=rem_time,
                max_simulations=sims,
                max_nodes=rem_nodes,
            )
            n_dec = self.neural_agent.select_action(
                state, budget=n_budget, cancel_token=cancel_token
            )
            n_dec.agent_id = self.agent_id
            n_dec.decision_time_s = time.perf_counter() - t0
            n_dec.nodes_explored += tactical_checks + exact_nodes_used
            n_dec.solver_status = solver_status
            n_dec.notes = f"Hybrid fallback -> Trained Neural PUCT MCTS. Exact solver: {solver_status}."
            return n_dec

        # Otherwise fall back to V2 Alpha-Beta Iterative Deepening
        mm_depth = (
            budget.max_depth
            if budget is not None and budget.max_depth is not None
            else self.minimax_default_depth
        )
        mm_budget = SearchBudget(
            time_limit_s=rem_time,
            max_depth=mm_depth,
            max_nodes=rem_nodes,
        )
        mm_dec = self.minimax.select_action(
            state, budget=mm_budget, cancel_token=cancel_token
        )
        mm_dec.agent_id = self.agent_id
        mm_dec.decision_time_s = time.perf_counter() - t0
        mm_dec.nodes_explored += tactical_checks + exact_nodes_used
        mm_dec.solver_status = solver_status
        reason_nn = (
            "no compatible trained neural checkpoint loaded"
            if self.neural_model is None or not self.neural_is_trained
            else f"checkpoint board_size={self.neural_model.config.board_size} != {state.board_size}"
        )
        mm_dec.notes = (
            f"Hybrid fallback -> Alpha-Beta ID depth={mm_dec.search_depth} ({reason_nn}). "
            f"Exact solver: {solver_status}."
        )
        return mm_dec
