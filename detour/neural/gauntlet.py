"""Paired-opening evaluation gauntlets with reproducible budgets and trace accounting."""

from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import psutil
import torch

from detour.agents.v4_neural_mcts import NeuralMCTSAgent
from detour.engine import GameConfig, Outcome
from detour.engine.types import MOVE_ACTION_COUNT
from detour.neural.checkpoint import load_checkpoint
from detour.neural.competency import evaluate_competency
from detour.neural.experiment import Opponent, budget_for, opening_families


def _score(record):
    return {"win": 1.0, "draw": 0.5, "loss": 0.0}[record["result"]]


def paired_interval(scores, *, seed=8137):
    """Bootstrap over opening families, keeping both sides and opponents together.

    Suppress the interval for small numbers of families. It is conditional on
    this opening generator and remains descriptive for deterministic agents.
    """
    values = np.asarray(list(scores), dtype=np.float64)
    if len(values) < 10:
        return None
    rng = np.random.default_rng(seed)
    means = rng.choice(values, size=(4000, len(values)), replace=True).mean(axis=1)
    return [float(x) for x in np.percentile(means, [2.5, 97.5])]


def _summary(records):
    counts = Counter(row["result"] for row in records)
    grouped = defaultdict(list)
    for row in records:
        grouped[row["family"]].append(_score(row))
    scores = {family: float(np.mean(group)) for family, group in grouped.items()}
    moves = sum(row["candidate"]["moves"] for row in records)
    walls = sum(row["candidate"]["walls"] for row in records)
    total = len(records)
    return {"games": total, "wins": counts["win"], "draws": counts["draw"], "losses": counts["loss"],
            "win_rate": counts["win"] / total, "draw_rate": counts["draw"] / total,
            "loss_rate": counts["loss"] / total, "score_rate": sum(map(_score, records)) / total,
            "opening_families": len(grouped), "unique_traces": len({row["trace_hash"] for row in records}),
            "family_scores": scores, "paired_bootstrap_95": paired_interval(scores.values()),
            "candidate_moves": moves, "candidate_walls": walls,
            "candidate_move_ratio": moves / max(1, moves + walls),
            "avg_game_plies": sum(row["plies"] for row in records) / total,
            "avg_decision_ms": 1000 * sum(row["candidate"]["decision_s"] for row in records) / max(1, moves + walls),
            "simulations": sum(row["candidate"]["simulations"] for row in records),
            "nodes": sum(row["candidate"]["nodes"] for row in records)}


def _agent_identity(spec, device, config, seed):
    if spec.checkpoint:
        path = Path(spec.checkpoint)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        model, metadata, _ = load_checkpoint(path, device=device)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"Checkpoint changed while loading: {path}")
        return model, {"name": spec.name, "agent_id": spec.agent_id, "path": str(path.resolve()),
                       "sha256": digest, "iteration": metadata.iteration, "trained": metadata.is_trained}
    if spec.agent_id in ("v4", "v4_neural_mcts", "neural"):
        agent = spec.make(config, seed, device)
        return agent.model, {"name": spec.name, "agent_id": spec.agent_id, "trained": False,
                             "initialization_seed": seed}
    return None, {"name": spec.name, "agent_id": spec.agent_id, "trained": False}


def _make_agent(spec, model, config, seed, device, tactical, batch_size):
    if model is not None:
        return NeuralMCTSAgent(model=model, device=device, seed=seed, is_trained=spec.checkpoint is not None,
                               default_time_limit_s=None, tactical_search=tactical, eval_batch_size=batch_size)
    return spec.make(config, seed, device, tactical=tactical, batch_size=batch_size)


def _new_stats():
    return {"moves": 0, "walls": 0, "decision_s": 0.0, "simulations": 0, "nodes": 0}


def evaluate_gauntlet(candidates, opponents, config: GameConfig, *, budgets=(48,), depth=2,
                      max_nodes=None, time_limit=None, families=4, opening_plies=4,
                      seed=982451653, initialization_seed=42, device="auto", exclude_openings=None, tactical=True,
                      batch_size=8, competency=True, progress_callback=None):
    """Each model faces each opponent twice on every held-out opening, with sides exchanged."""
    if not candidates or not opponents or not budgets or min(budgets) < 1:
        raise ValueError("Candidates, opponents, and positive simulation budgets are required.")
    if len({s.name for s in candidates}) != len(candidates) or len({s.name for s in opponents}) != len(opponents):
        raise ValueError("Agent labels must be unique within their role.")
    openings = opening_families(config, families, seed, opening_plies, exclude=exclude_openings)
    process = psutil.Process()
    cpu_start = sum(process.cpu_times()[:2])
    wall_start = time.perf_counter()
    from detour.neural.network import resolve_torch_device
    dev = resolve_torch_device(device)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    candidate_models = {spec.name: _agent_identity(spec, dev, config, initialization_seed) for spec in candidates}
    opponent_models = {spec.name: _agent_identity(spec, dev, config, initialization_seed) for spec in opponents}
    result = {"format": 1, "game_config": config.to_dict(), "seed": seed, "opening_plies": opening_plies,
              "openings": [{"family": key, "state": state.to_dict()} for key, state in openings],
              "candidates": {k: v[1] for k, v in candidate_models.items()},
              "opponents": {k: v[1] for k, v in opponent_models.items()}, "device": str(dev),
              "tactical_search": tactical, "batch_size": batch_size, "initialization_seed": initialization_seed,
              "budgets": [], "confidence_note": "Percentile bootstrap over paired opening families (minimum 10); repeat traces and related openings are correlated. No independent-game binomial interval."}
    for simulations in budgets:
        budget = budget_for(simulations, depth, max_nodes, time_limit)
        block = {"budget": {"simulations": simulations, "depth": depth, "max_nodes": max_nodes,
                            "time_limit_s": time_limit}, "models": {}}
        for candidate in candidates:
            model, identity = candidate_models[candidate.name]
            if model is not None and model.config.board_size != config.board_size:
                raise ValueError("Candidate checkpoint is incompatible with board size.")
            rows = []
            for opponent in opponents:
                other_model, other_identity = opponent_models[opponent.name]
                if other_model is not None and other_model.config.board_size != config.board_size:
                    raise ValueError("Opponent checkpoint is incompatible with board size.")
                for family_index, (family, initial) in enumerate(openings):
                    for side in (0, 1):
                        game_seed = seed + family_index * 2 + side
                        learner = _make_agent(candidate, model, config, game_seed, dev, tactical, batch_size)
                        other = _make_agent(opponent, other_model, config, game_seed + 100000, dev, tactical, batch_size)
                        state = initial
                        trace = []
                        telemetry = [_new_stats(), _new_stats()]
                        while not state.is_terminal:
                            role = int(state.current_player != side)
                            decision = (learner if role == 0 else other).select_action(state, budget=budget)
                            index = state.codec.encode(decision.action)
                            trace.append(index)
                            stats = telemetry[role]
                            stats["moves" if index < MOVE_ACTION_COUNT else "walls"] += 1
                            stats["decision_s"] += decision.decision_time_s
                            stats["simulations"] += decision.simulations
                            stats["nodes"] += decision.nodes_explored
                            state = state.apply_action_index(index)
                        trace_id = hashlib.sha256(json.dumps([family, trace]).encode()).hexdigest()
                        outcome = "draw" if state.outcome is Outcome.DRAW else ("win" if state.winner == side else "loss")
                        rows.append({"opponent": opponent.name, "family": family, "candidate_side": side,
                                     "seed": game_seed, "result": outcome, "winner": state.winner,
                                     "plies": state.ply, "trace": trace, "trace_hash": trace_id,
                                     "candidate": telemetry[0], "opponent_stats": telemetry[1]})
            report = {"overall": _summary(rows),
                      "per_opponent": {spec.name: _summary([r for r in rows if r["opponent"] == spec.name])
                                       for spec in opponents}, "games": rows}
            if competency and config.board_size >= 5:
                agent = _make_agent(candidate, model, config, seed, dev, tactical, batch_size)
                if isinstance(agent, NeuralMCTSAgent):
                    report["competency"] = evaluate_competency(agent, simulations=simulations)
            block["models"][candidate.name] = report
            if progress_callback is not None:
                progress_callback(candidate.name, simulations, report)
        result["budgets"].append(block)
    result["resources"] = {"wall_s": time.perf_counter() - wall_start,
                           "process_cpu_s": sum(process.cpu_times()[:2]) - cpu_start,
                           "process_rss_mb_final": process.memory_info().rss / 2**20,
                           "cuda_peak_allocated_mb": torch.cuda.max_memory_allocated(dev) / 2**20 if dev.type == "cuda" else 0,
                           "cuda_device": torch.cuda.get_device_name(dev) if dev.type == "cuda" else None}
    return result


def write_report(path, report):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(target)
    temp = target.with_suffix(target.suffix + ".tmp")
    temp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    temp.replace(target)
    return target


def excluded_families(dataset=None, metrics=None):
    """Keep recorded training opening families out of the evaluation set."""
    families = set()
    datasets = [dataset] if isinstance(dataset, (str, Path)) else (dataset or [])
    histories = [metrics] if isinstance(metrics, (str, Path)) else (metrics or [])
    for dataset_path in datasets:
        with np.load(dataset_path, allow_pickle=False) as data:
            families.update(json.loads(str(data["manifest"]))["families"])
    for metrics_path in histories:
        history = json.loads(Path(metrics_path).read_text(encoding="utf-8"))["history"]
        for row in history:
            provenance = row.get("generation_provenance") or {}
            families.update(game["family"] for game in provenance.get("games", []))
    return families
