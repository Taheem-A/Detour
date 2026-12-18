"""Common AI agent interfaces, search budgets, cancellation tokens, and decision metadata."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
import threading
from typing import Any

from detour.engine import Action, GameState


class ProofStatus(Enum):
    """Epistemic status of an agent's evaluation or decision."""

    PROVEN_WIN = "PROVEN_WIN"
    PROVEN_LOSS = "PROVEN_LOSS"
    PROVEN_DRAW = "PROVEN_DRAW"
    SEARCH_SUPPORTED = "SEARCH_SUPPORTED"
    NEURAL_ESTIMATED = "NEURAL_ESTIMATED"
    HEURISTIC_ESTIMATED = "HEURISTIC_ESTIMATED"
    RANDOM = "RANDOM"

    @property
    def is_proven(self) -> bool:
        return self in (
            ProofStatus.PROVEN_WIN,
            ProofStatus.PROVEN_LOSS,
            ProofStatus.PROVEN_DRAW,
        )

    @property
    def label(self) -> str:
        labels = {
            ProofStatus.PROVEN_WIN: "Proven Win",
            ProofStatus.PROVEN_LOSS: "Proven Loss",
            ProofStatus.PROVEN_DRAW: "Proven Draw",
            ProofStatus.SEARCH_SUPPORTED: "Search-Supported",
            ProofStatus.NEURAL_ESTIMATED: "Neural-Estimated",
            ProofStatus.HEURISTIC_ESTIMATED: "Heuristic-Estimated",
            ProofStatus.RANDOM: "Random",
        }
        return labels[self]


class CancelToken:
    """Thread-safe cooperative cancellation token for search, solving, and training."""

    def __init__(self) -> None:
        self._event = threading.Event()

    def cancel(self) -> None:
        self._event.set()

    def reset(self) -> None:
        self._event.clear()

    @property
    def is_cancelled(self) -> bool:
        return self._event.is_set()


@dataclass(frozen=True)
class SearchBudget:
    """Configurable computational budget for AI move selection."""

    time_limit_s: float | None = None
    max_depth: int | None = None
    max_nodes: int | None = None
    max_simulations: int | None = None


@dataclass
class CandidateEvaluation:
    """Evaluation summary for a single candidate legal action."""

    action: Action
    score: float
    visits: int = 0
    prior_prob: float | None = None
    value: float | None = None
    proof_status: ProofStatus = ProofStatus.SEARCH_SUPPORTED

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action.to_notation(),
            "score": self.score,
            "visits": self.visits,
            "prior_prob": self.prior_prob,
            "value": self.value,
            "proof_status": self.proof_status.value,
        }


@dataclass
class AgentDecision:
    """Complete decision record returned by every Detour AI agent."""

    action: Action
    agent_id: str
    decision_time_s: float
    proof_status: ProofStatus
    value_estimate: float | None = None
    raw_score: float | None = None
    search_depth: int | None = None
    nodes_explored: int = 0
    simulations: int = 0
    principal_variation: list[Action] = field(default_factory=list)
    candidates: list[CandidateEvaluation] = field(default_factory=list)
    solver_status: str | None = None
    is_untrained_model: bool = False
    cancelled: bool = False
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action.to_notation(),
            "agent_id": self.agent_id,
            "decision_time_s": self.decision_time_s,
            "proof_status": self.proof_status.value,
            "is_proven": self.proof_status.is_proven,
            "value_estimate": self.value_estimate,
            "raw_score": self.raw_score,
            "search_depth": self.search_depth,
            "nodes_explored": self.nodes_explored,
            "simulations": self.simulations,
            "principal_variation": [a.to_notation() for a in self.principal_variation],
            "candidates": [c.to_dict() for c in self.candidates[:12]],
            "solver_status": self.solver_status,
            "is_untrained_model": self.is_untrained_model,
            "cancelled": self.cancelled,
            "notes": self.notes,
        }


class Agent(ABC):
    """Abstract base interface shared by V0 through V5 agents."""

    agent_id: str = "base"
    display_name: str = "Base Agent"
    tier: str = "Base"

    @abstractmethod
    def select_action(
        self,
        state: GameState,
        budget: SearchBudget | None = None,
        cancel_token: CancelToken | None = None,
    ) -> AgentDecision:
        """Select a legal action for `state` respecting `budget` and `cancel_token`."""

    def reset(self) -> None:
        """Reset per-game transient caches (e.g. transposition tables)."""
        return None

    def describe(self) -> dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "display_name": self.display_name,
            "tier": self.tier,
        }
