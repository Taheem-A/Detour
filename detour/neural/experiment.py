"""Reproducible legal opening families and agent construction for training/evaluation."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from detour.agents.base import SearchBudget
from detour.agents.registry import create_agent
from detour.agents.v2_minimax import MinimaxAgent
from detour.agents.v3_mcts import MCTSAgent
from detour.agents.v4_neural_mcts import NeuralMCTSAgent
from detour.engine import ALL_SYMMETRIES, GameConfig, GameState, transform_state
from detour.engine.types import MOVE_ACTION_COUNT


def position_key(state: GameState) -> str:
    """Symmetry-canonical exact position identity, including remaining horizon."""
    canonical = min(json.dumps(transform_state(state, sym).to_dict(), sort_keys=True)
                    for sym in ALL_SYMMETRIES)
    return hashlib.sha256(canonical.encode()).hexdigest()


def opening_state(config: GameConfig, seed: int, plies: int) -> GameState:
    """Select legal opening actions with both action classes represented.

    The seed is local; retries and other experiments never mutate it.
    """
    if plies < 0:
        raise ValueError("Opening plies cannot be negative.")
    rng = np.random.default_rng(seed)
    state = GameState.initial(config)
    for _ in range(plies):
        legal = state.legal_action_indices()
        continuing = [i for i in legal if not state.apply_action_index(i, validate=False).is_terminal]
        if not continuing:
            break
        moves = [i for i in continuing if i < MOVE_ACTION_COUNT]
        walls = [i for i in continuing if i >= MOVE_ACTION_COUNT]
        candidates = moves if rng.random() < 0.65 else walls
        state = state.apply_action_index(int(rng.choice(candidates or continuing)), validate=False)
    return state


def opening_families(config: GameConfig, count: int, seed: int, plies: int, *,
                     exclude: set[str] | None = None, include_initial=False):
    """Build distinct opening families, deduplicated under game symmetry."""
    if count < 1:
        raise ValueError("At least one opening family is required.")
    used = set(exclude or ())
    rng = np.random.default_rng(seed)
    result = []
    attempts = max(100, count * 40)
    for attempt in range(attempts):
        state = GameState.initial(config) if include_initial and attempt == 0 else opening_state(
            config, int(rng.integers(2**31)), plies)
        key = position_key(state)
        if key not in used:
            used.add(key)
            result.append((key, state))
        if len(result) == count:
            return result
        # A zero-length opening only has one possible distinct family.
        if plies == 0:
            break
    raise ValueError(f"Could construct only {len(result)} distinct opening families; increase opening plies.")


@dataclass(frozen=True)
class Opponent:
    """Algorithm identifier or immutable checkpoint path."""

    name: str
    agent_id: str
    checkpoint: str | None = None

    @classmethod
    def parse(cls, spec: str):
        name, separator, source = spec.partition("=")
        if separator:
            return cls(name, "v4_neural_mcts", str(Path(source).resolve()))
        return cls(name, name)

    def make(self, config, seed, device, *, tactical=True, batch_size=8):
        if self.agent_id in ("v4", "v4_neural_mcts", "neural"):
            return NeuralMCTSAgent(board_size=config.board_size, checkpoint_path=self.checkpoint,
                                   device=device, seed=seed, default_time_limit_s=None,
                                   eval_batch_size=batch_size, tactical_search=tactical)
        if self.agent_id in ("v2", "v2_minimax", "minimax"):
            return MinimaxAgent(default_time_limit_s=None)
        if self.agent_id in ("v3", "v3_mcts", "mcts"):
            return MCTSAgent(default_time_limit_s=None, seed=seed)
        return create_agent(self.agent_id, board_size=config.board_size, seed=seed, device=device)


def budget_for(simulations: int, depth: int, max_nodes: int | None = None,
               time_limit: float | None = None):
    return SearchBudget(max_simulations=simulations, max_depth=depth,
                        max_nodes=max_nodes, time_limit_s=time_limit)
