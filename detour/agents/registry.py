"""Unified agent catalog and factory for GUI, CLI, and Benchmarking."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from detour.agents.base import Agent, SearchBudget
from detour.agents.v0_random import RandomAgent
from detour.agents.v1_heuristic import HeuristicAgent
from detour.agents.v2_minimax import MinimaxAgent
from detour.agents.v3_mcts import MCTSAgent
from detour.agents.v4_neural_mcts import NeuralMCTSAgent
from detour.agents.v5_hybrid import HybridAgent
from detour.solver import SolvedPositionDB


@dataclass(frozen=True)
class AgentSpec:
    """Descriptor metadata for each selectable AI tier."""

    agent_id: str
    tier: str
    display_name: str
    short_description: str
    uses_checkpoint: bool = False


AGENT_CATALOG: tuple[AgentSpec, ...] = (
    AgentSpec(
        agent_id="v0_random",
        tier="V0",
        display_name="V0 — Random",
        short_description="Uniform random baseline over legal actions.",
    ),
    AgentSpec(
        agent_id="v1_heuristic",
        tier="V1",
        display_name="V1 — Heuristic",
        short_description="1-ply interpretable graph-theoretic evaluator.",
    ),
    AgentSpec(
        agent_id="v2_minimax",
        tier="V2",
        display_name="V2 — Minimax (Alpha-Beta)",
        short_description="Negamax + alpha-beta + iterative deepening + TT + move ordering.",
    ),
    AgentSpec(
        agent_id="v3_mcts",
        tier="V3",
        display_name="V3 — MCTS (UCT)",
        short_description="Conventional UCT Monte Carlo Tree Search with guided rollouts.",
    ),
    AgentSpec(
        agent_id="v4_neural_mcts",
        tier="V4",
        display_name="V4 — Neural MCTS (PUCT)",
        short_description="AlphaZero-style PUCT MCTS guided by DetourResNet policy & value heads.",
        uses_checkpoint=True,
    ),
    AgentSpec(
        agent_id="v5_hybrid",
        tier="V5",
        display_name="V5 — Hybrid",
        short_description="Exact solver & DB + graph tactics + trained neural / alpha-beta fallback.",
        uses_checkpoint=True,
    ),
)

AGENT_ID_LIST: tuple[str, ...] = tuple(spec.agent_id for spec in AGENT_CATALOG)


DIFFICULTY_BUDGETS: dict[str, SearchBudget] = {
    "fast": SearchBudget(time_limit_s=0.35, max_depth=2, max_simulations=80),
    "standard": SearchBudget(time_limit_s=1.2, max_depth=3, max_simulations=200),
    "strong": SearchBudget(time_limit_s=3.0, max_depth=5, max_simulations=450),
    "research": SearchBudget(time_limit_s=6.0, max_depth=6, max_simulations=800),
}


def create_agent(
    agent_id: str,
    *,
    board_size: int = 7,
    seed: int | None = None,
    checkpoint_path: str | Path | None = None,
    solved_db_path: str | Path | None = None,
    device: str = "auto",
    rollout_policy: str = "shortest_path",
    extra_kwargs: dict[str, Any] | None = None,
) -> Agent:
    """Instantiate any Detour agent cleanly by ID."""
    key = agent_id.lower().strip()
    kw = dict(extra_kwargs or {})

    if key in ("v0", "v0_random", "random"):
        return RandomAgent(seed=seed)
    if key in ("v1", "v1_heuristic", "heuristic"):
        return HeuristicAgent(seed=seed)
    if key in ("v2", "v2_minimax", "minimax"):
        return MinimaxAgent(
            default_depth=int(kw.get("default_depth", 4)),
            default_time_limit_s=float(kw.get("default_time_limit_s", 2.0)),
        )
    if key in ("v3", "v3_mcts", "mcts"):
        return MCTSAgent(
            rollout_policy=str(kw.get("rollout_policy", rollout_policy)),
            default_simulations=int(kw.get("default_simulations", 300)),
            default_time_limit_s=float(kw.get("default_time_limit_s", 2.0)),
            seed=seed,
        )
    if key in ("v4", "v4_neural_mcts", "neural", "neural_mcts"):
        ckpt = Path(checkpoint_path) if checkpoint_path else None
        if ckpt is not None and not ckpt.exists():
            raise FileNotFoundError(f"Checkpoint does not exist: {ckpt}")
        return NeuralMCTSAgent(
            board_size=board_size,
            checkpoint_path=ckpt,
            device=device,
            default_simulations=int(kw.get("default_simulations", 160)),
            default_time_limit_s=float(kw.get("default_time_limit_s", 2.5)),
            seed=seed,
        )
    if key in ("v5", "v5_hybrid", "hybrid"):
        ckpt = Path(checkpoint_path) if checkpoint_path else None
        if ckpt is not None and not ckpt.exists():
            raise FileNotFoundError(f"Checkpoint does not exist: {ckpt}")
        db = SolvedPositionDB(solved_db_path) if solved_db_path else None
        return HybridAgent(
            checkpoint_path=ckpt,
            solved_db=db,
            device=device,
            default_time_limit_s=float(kw.get("default_time_limit_s", 2.5)),
            seed=seed,
        )

    raise ValueError(
        f"Unknown agent_id {agent_id!r}. Valid options: {', '.join(AGENT_ID_LIST)}"
    )
