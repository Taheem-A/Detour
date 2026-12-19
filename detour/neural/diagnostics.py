"""Detailed, reproducible legacy and current checkpoint failure diagnostics."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from detour.agents.base import SearchBudget
from detour.agents.v1_heuristic import HeuristicAgent
from detour.agents.v4_neural_mcts import NeuralMCTSAgent
from detour.engine import GameState
from detour.engine.types import MOVE_ACTION_COUNT
from detour.neural.checkpoint import inspect_checkpoint
from detour.neural.competency import evaluate_competency


def replay_diagnostics(checkpoint, metadata):
    if not metadata.replay_generation:
        return None
    path = Path(checkpoint).parent / f"replay_{metadata.replay_generation}.npz"
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as data:
        if str(data["generation"]) != metadata.replay_generation:
            raise ValueError("Replay generation mismatch during diagnosis.")
        def summarize(policies, planes, values):
            if not len(policies):
                return {"positions": 0}
            plies = np.rint((1 - planes[:, 9, 0, 0]) * metadata.game_config.max_plies).astype(int)
            movement = policies[:, :MOVE_ACTION_COUNT].sum(1)
            wall_argmax = policies.argmax(1) >= MOVE_ACTION_COUNT
            phase = []
            for low, high in ((0, 1), (1, 8), (8, 16), (16, 30), (30, metadata.game_config.max_plies + 1)):
                mask = (plies >= low) & (plies < high)
                if mask.any():
                    phase.append({"ply_range": [low, high], "positions": int(mask.sum()),
                                  "move_target_mass": float(movement[mask].mean()),
                                  "wall_target_argmax_rate": float(wall_argmax[mask].mean())})
            return {"positions": len(policies), "move_target_mass": float(movement.mean()),
                    "wall_target_argmax_rate": float(wall_argmax.mean()),
                    "draw_value_fraction": float((values == 0).mean()),
                    "value_mean": float(values.mean()), "by_ply": phase}
        if "sourced_format" in data:
            sources = {name: summarize(data[f"{name}_policies"], data[f"{name}_planes"], data[f"{name}_values"])
                       for name in ("self_play", "competent")}
            return {"path": str(path), "positions": sum(row["positions"] for row in sources.values()),
                    "online_sources": sources, "weights": json.loads(str(data["weights"])),
                    "expert_provenance": json.loads(str(data["expert_provenance"])),
                    "historical_fingerprints": json.loads(str(data["historical_fingerprints"])),
                    "exact_dataset_sha256": (json.loads(str(data["exact_dataset_sha256"]))
                                             if "exact_dataset_sha256" in data else None)}
        return {"path": str(path), **summarize(data["policies"], data["planes"], data["values"])}


def diagnose_checkpoint(checkpoint, *, budgets=(48, 256), seed=42, device="auto", tactical=True):
    metadata = inspect_checkpoint(checkpoint)
    agent = NeuralMCTSAgent(checkpoint_path=checkpoint, device=device, seed=seed,
                            default_time_limit_s=None, tactical_search=tactical)
    games = []
    for simulations in budgets:
        for side in (0, 1):
            state = GameState.initial(metadata.game_config)
            opponent = HeuristicAgent(seed=seed)
            records = []
            while not state.is_terminal:
                if state.current_player == side:
                    prior, value = agent.model.predict_single(state, device=agent.device)
                    decision, policy = agent.search_with_policy(state, budget=SearchBudget(max_simulations=simulations))
                    legal = state.legal_action_indices()
                    records.append({"state": state.to_dict(), "ply": state.ply,
                                    "action": decision.action.to_notation(), "is_movement": state.codec.encode(decision.action) < MOVE_ACTION_COUNT,
                                    "legal_actions": len(legal), "legal_movements": sum(i < MOVE_ACTION_COUNT for i in legal),
                                    "prior_movement_mass": float(prior[:MOVE_ACTION_COUNT].sum()),
                                    "search_movement_mass": float(policy[:MOVE_ACTION_COUNT].sum()),
                                    "value": value, "search_value": decision.value_estimate,
                                    "distance": state.shortest_path_length(side),
                                    "opponent_distance": state.shortest_path_length(1 - side),
                                    "decision": decision.to_dict()})
                else:
                    decision = opponent.select_action(state)
                state = state.apply_action(decision.action)
            games.append({"side": side, "simulations": simulations, "winner": state.winner, "plies": state.ply,
                          "neural_moves": sum(row["is_movement"] for row in records),
                          "neural_walls": sum(not row["is_movement"] for row in records), "records": records})
    return {"checkpoint": str(Path(checkpoint).resolve()), "metadata": metadata.to_dict(),
            "device": str(agent.device), "tactical_search": tactical,
            "replay": replay_diagnostics(checkpoint, metadata), "games": games,
            "competency": [evaluate_competency(agent, simulations=sims) for sims in budgets]
            if agent.board_size >= 5 else []}
