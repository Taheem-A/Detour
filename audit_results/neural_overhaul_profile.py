"""Reproduce the controlled neural-overhaul efficiency comparison.

Run on the original main checkout with --legacy-api, then on this feature
checkout without it. Use the same movement-v2 checkpoint and output paths
outside version control. No training checkpoint is written.
"""

from __future__ import annotations

import argparse
import cProfile
import hashlib
import json
from pathlib import Path
import pstats
import time

import numpy as np
import psutil
import torch

from detour.agents.base import SearchBudget
from detour.agents.v4_neural_mcts import NeuralMCTSAgent
from detour.benchmark.profiler import (
    collect_hardware_snapshot,
    profile_engine_throughput,
    profile_neural_inference,
)
from detour.engine import GameConfig, GameState
from detour.neural.checkpoint import load_checkpoint
from detour.neural.self_play import generate_self_play_games_batched


def profile(checkpoint, *, legacy_api=False):
    torch.set_num_threads(2)
    config = GameConfig()
    result = {"hardware": collect_hardware_snapshot(), "search": [], "self_play": []}
    rng = np.random.default_rng(27)
    state = GameState.initial(config)
    states = []
    for _ in range(6):
        states.append(state)
        state = state.apply_action_index(int(rng.choice(state.legal_action_indices())))
    devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
    budget = SearchBudget(max_simulations=48)
    for device in devices:
        options = {} if legacy_api else {"tactical_search": False}
        agent = NeuralMCTSAgent(checkpoint_path=checkpoint, device=device, seed=42,
                                default_time_limit_s=None, **options)
        for state in states[:2]:
            agent.search_with_policy(state, budget=budget)
        start = time.perf_counter()
        digest = hashlib.sha256()
        nodes = simulations = 0
        for state in states * 2:
            decision, policy = agent.search_with_policy(state, budget=budget)
            digest.update(policy.tobytes())
            digest.update(decision.action.to_notation().encode())
            nodes += decision.nodes_explored
            simulations += decision.simulations
        elapsed = time.perf_counter() - start
        profiler = cProfile.Profile()
        profiler.enable()
        agent.search_with_policy(states[0], budget=budget)
        profiler.disable()
        calls = sum(info[0] for (path, _, function), info in pstats.Stats(profiler).stats.items()
                    if function == "apply_action" and "state.py" in path)
        result["search"].append({"device": device, "decisions": 12, "elapsed_s": elapsed,
                                 "simulations": simulations, "nodes": nodes,
                                 "policy_digest": digest.hexdigest(), "profile_apply_action_calls": calls})
    device = torch.device(devices[-1])
    model, _, _ = load_checkpoint(checkpoint, device=device)
    model.predict_batch(states, device=device)
    workloads = [(4, 4)] if legacy_api else [(4, 4), (4, 1), (8, 8)]
    for games, batch in workloads:
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        process = psutil.Process()
        cpu_before = sum(process.cpu_times()[:2])
        samples, stats = generate_self_play_games_batched(
            model, config, num_games=games, mcts_simulations=24, batch_games=batch,
            device=device, seed=37)
        digest = hashlib.sha256()
        for planes, policy, mask, value in samples:
            digest.update(planes.tobytes() + policy.tobytes() + mask.tobytes() + np.float32(value).tobytes())
        result["self_play"].append({
            "games": games, "batch_games": batch, "positions": len(samples),
            "seconds": stats.elapsed_s, "positions_per_second": len(samples) / stats.elapsed_s,
            "avg_plies": stats.avg_plies, "cpu_s": sum(process.cpu_times()[:2]) - cpu_before,
            "peak_cuda_mb": torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else 0,
            "sample_digest": digest.hexdigest(),
        })
    if not legacy_api:
        result["inference"] = profile_neural_inference(7, batch_sizes=(1, 8, 32, 128), iterations=10)
        result["engine"] = profile_engine_throughput(num_games=10)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--legacy-api", action="store_true")
    args = parser.parse_args()
    out = Path(args.output)
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    result = profile(args.checkpoint, legacy_api=args.legacy_api)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
