"""V0 — Uniform Random baseline agent."""

from __future__ import annotations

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
from detour.engine import GameState


class RandomAgent(Agent):
    """Selects uniformly at random from all legal actions."""

    agent_id = "v0_random"
    display_name = "V0 — Random"
    tier = "V0"

    def __init__(self, seed: int | None = None) -> None:
        self._seed = seed
        self._rng = random.Random(seed)

    def select_action(
        self,
        state: GameState,
        budget: SearchBudget | None = None,
        cancel_token: CancelToken | None = None,
    ) -> AgentDecision:
        t0 = time.perf_counter()
        legal = state.legal_actions()
        if not legal:
            raise ValueError("Cannot select action in terminal state with no legal moves.")

        chosen = self._rng.choice(legal)
        prob = 1.0 / len(legal)
        dt = time.perf_counter() - t0

        candidates = [
            CandidateEvaluation(
                action=act,
                score=prob,
                prior_prob=prob,
                value=0.0,
                proof_status=ProofStatus.RANDOM,
            )
            for act in legal[:10]
        ]
        # Ensure chosen action appears in candidate preview
        if all(c.action != chosen for c in candidates):
            candidates[0] = CandidateEvaluation(
                action=chosen,
                score=prob,
                prior_prob=prob,
                value=0.0,
                proof_status=ProofStatus.RANDOM,
            )

        return AgentDecision(
            action=chosen,
            agent_id=self.agent_id,
            decision_time_s=dt,
            proof_status=ProofStatus.RANDOM,
            value_estimate=0.0,
            raw_score=0.0,
            nodes_explored=1,
            principal_variation=[chosen],
            candidates=candidates,
            notes=f"Uniform selection among {len(legal)} legal actions.",
        )
