"""Opponent-pool reinforcement learning with learner-only visit targets."""

from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
import hashlib
from pathlib import Path
import time

import numpy as np

from detour.agents.v4_neural_mcts import NeuralMCTSAgent
from detour.engine import GameState, Outcome
from detour.engine.types import MOVE_ACTION_COUNT
from detour.neural.checkpoint import load_checkpoint
from detour.neural.encoding import encode_legal_mask, encode_state
from detour.neural.experiment import Opponent, budget_for, opening_state, position_key
from detour.neural.self_play import SelfPlayBatchStats


def validate_pool(pool):
    if not pool or any(not np.isfinite(weight) or weight <= 0 for weight in pool.values()):
        raise ValueError("Every opponent weight must be finite and positive.")
    for spec in pool:
        if spec not in ("self", "current"):
            opponent = Opponent.parse(spec)
            if opponent.checkpoint is None and opponent.agent_id not in (
                "v0", "v0_random", "random", "v1", "v1_heuristic", "heuristic",
                "v2", "v2_minimax", "minimax", "v3", "v3_mcts", "mcts",
            ):
                raise ValueError(f"Unsupported mixed opponent {spec!r}; use NAME=checkpoint.pt.")


def pin_checkpoint_opponents(pool):
    """Canonicalize external snapshots and return their immutable content identities."""
    validate_pool(pool)
    normalized = {}
    fingerprints = {}
    for spec, weight in pool.items():
        if "=" in spec:
            opponent = Opponent.parse(spec)
            path = Path(opponent.checkpoint)
            spec = f"{opponent.name}={path}"
            fingerprints[spec] = hashlib.sha256(path.read_bytes()).hexdigest()
        normalized[spec] = weight
    return normalized, fingerprints


def generate_mixed_games(model, game_config, *, pool, num_games, simulations, seed,
                         device, depth=2, max_nodes=500, opening_plies=4, c_puct=1.5,
                         dirichlet_alpha=0.3, dirichlet_epsilon=0.25, temp_threshold_ply=14,
                         tactical_search=True, root_noise_mode="uniform_actions", cancel_token=None,
                         expected_fingerprints=None):
    """Freeze neural opponents for a generation, recording only learner search targets.

    'self' records both sides. 'current' freezes an independent model, recording
    the learner side only. Opponents specified as NAME=PATH are loaded once.
    """
    validate_pool(pool)
    if num_games < 1 or simulations < 1:
        raise ValueError("Game and simulation counts must be positive.")
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    names = list(pool)
    weights = np.array(list(pool.values()), dtype=np.float64)
    weights /= weights.sum()
    # Deterministic seed schedule, shared across all opponent choices.
    frozen = {}
    provenance = {}
    for spec in names:
        if spec == "current":
            frozen[spec] = deepcopy(model).eval()
            provenance[spec] = "current weights at generation start"
        elif spec != "self":
            opponent = Opponent.parse(spec)
            if opponent.checkpoint:
                path = Path(opponent.checkpoint)
                before = hashlib.sha256(path.read_bytes()).hexdigest()
                if expected_fingerprints is not None and expected_fingerprints.get(spec) != before:
                    raise ValueError("Frozen opponent checkpoint changed since training configuration was recorded.")
                frozen[spec], metadata, _ = load_checkpoint(path, device=device)
                after = hashlib.sha256(path.read_bytes()).hexdigest()
                if before != after:
                    raise RuntimeError("Opponent checkpoint changed during loading.")
                if metadata.network_config.board_size != game_config.board_size:
                    raise ValueError("Opponent checkpoint board size differs.")
                provenance[spec] = {"path": str(path), "sha256": after,
                                    "iteration": metadata.iteration}
    stats = defaultdict(lambda: {"games": 0, "wins": 0, "draws": 0, "losses": 0,
                                "learner_samples": 0, "learner_moves": 0, "learner_walls": 0})
    games = []
    samples = []
    p0_wins = p1_wins = draws = plies = 0
    cancelled = False
    budget = budget_for(simulations, depth, max_nodes)
    learner_budget = budget_for(simulations, depth)
    model.eval()
    for game in range(num_games):
        if cancel_token is not None and cancel_token.is_cancelled:
            cancelled = True
            break
        spec = names[int(rng.choice(len(names), p=weights))]
        game_seed = int(rng.integers(2**31))
        side = game % 2
        learner = NeuralMCTSAgent(model=model, device=device, is_trained=True, seed=game_seed,
                                  c_puct=c_puct, dirichlet_alpha=dirichlet_alpha,
                                  dirichlet_epsilon=dirichlet_epsilon, tactical_search=tactical_search,
                                  root_noise_mode=root_noise_mode,
                                  default_time_limit_s=None)
        if spec == "self":
            opponent = learner
        elif spec in frozen:
            opponent = NeuralMCTSAgent(model=frozen[spec], device=device, is_trained=True,
                                       seed=game_seed + 1, tactical_search=tactical_search,
                                       default_time_limit_s=None)
        else:
            opponent = Opponent.parse(spec).make(game_config, game_seed + 1, device)
        state = opening_state(game_config, game_seed, opening_plies)
        family = position_key(state)
        trajectory = []
        actions = []
        while not state.is_terminal:
            if cancel_token is not None and cancel_token.is_cancelled:
                cancelled = True
                break
            if state.current_player == side or spec == "self":
                decision, policy = learner.search_with_policy(
                    state, budget=learner_budget, cancel_token=cancel_token, add_dirichlet=True,
                    temperature=1.0 if state.ply < temp_threshold_ply else 0.0)
                trajectory.append((encode_state(state), policy, encode_legal_mask(state),
                                   state.current_player, state.codec.encode(decision.action)))
            else:
                decision = opponent.select_action(state, budget=budget, cancel_token=cancel_token)
            index = state.codec.encode(decision.action)
            actions.append(index)
            state = state.apply_action_index(index)
        if cancelled:
            break
        if state.winner == 0:
            p0_wins += 1
        elif state.winner == 1:
            p1_wins += 1
        else:
            draws += 1
        plies += state.ply
        record = stats[spec]
        record["games"] += 1
        outcome = "draws" if state.outcome is Outcome.DRAW else ("wins" if state.winner == side else "losses")
        record[outcome] += 1
        record["learner_samples"] += len(trajectory)
        record["learner_moves"] += sum(r[4] < MOVE_ACTION_COUNT for r in trajectory)
        record["learner_walls"] += sum(r[4] >= MOVE_ACTION_COUNT for r in trajectory)
        for planes, policy, mask, mover, _ in trajectory:
            samples.append((planes, policy, mask, state.terminal_value_for(mover)))
        games.append({"opponent": spec, "learner_side": side, "family": family,
                      "seed": game_seed, "actions": actions, "outcome": state.outcome.name,
                      "learner_samples": len(trajectory), "plies": state.ply})
    completed = len(games)
    return samples, SelfPlayBatchStats(
        games_completed=completed, total_samples=len(samples), p0_wins=p0_wins,
        p1_wins=p1_wins, draws=draws, avg_plies=plies / max(1, completed),
        elapsed_s=time.perf_counter() - t0, cancelled=cancelled,
        provenance={"opponents": dict(stats), "snapshots": provenance, "games": games})
