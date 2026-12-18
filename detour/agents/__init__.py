"""Detour AI agents (V0 Random through V5 Hybrid)."""

from detour.agents.base import (
    Agent,
    AgentDecision,
    CancelToken,
    CandidateEvaluation,
    ProofStatus,
    SearchBudget,
)
from detour.agents.v0_random import RandomAgent
from detour.agents.v1_heuristic import (
    HeuristicAgent,
    HeuristicEvaluator,
    HeuristicFeatures,
    HeuristicWeights,
)
from detour.agents.v2_minimax import MinimaxAgent
from detour.agents.v3_mcts import MCTSAgent
from detour.agents.v4_neural_mcts import NeuralMCTSAgent
from detour.agents.v5_hybrid import HybridAgent
from detour.agents.registry import (
    AGENT_CATALOG,
    AGENT_ID_LIST,
    DIFFICULTY_BUDGETS,
    AgentSpec,
    create_agent,
)

__all__ = [
    "AGENT_CATALOG",
    "AGENT_ID_LIST",
    "Agent",
    "AgentDecision",
    "AgentSpec",
    "CancelToken",
    "CandidateEvaluation",
    "DIFFICULTY_BUDGETS",
    "HeuristicAgent",
    "HeuristicEvaluator",
    "HeuristicFeatures",
    "HeuristicWeights",
    "HybridAgent",
    "MCTSAgent",
    "MinimaxAgent",
    "NeuralMCTSAgent",
    "ProofStatus",
    "RandomAgent",
    "SearchBudget",
    "create_agent",
]
