"""Recompute secondary evidence from the saved expert-anchored study artifacts.

Run from the feature checkout after the report's training and gauntlets.
The output directory must be new; existing experimental reports are preserved.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from dataclasses import replace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from detour.neural.anchored import ExpertReplay, SourcedReplay
from detour.neural.checkpoint import inspect_checkpoint, load_checkpoint
from detour.neural.profiles import TrainingConfig
from detour.neural.gauntlet import write_report


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def training_families(path):
    return {game["family"] for row in read(path)["history"]
            for game in (row.get("generation_provenance") or {}).get("games", [])}


def evaluation_families(path):
    return {row["family"] for row in read(path)["openings"]}


def verify_openings(base, tag):
    with np.load(base / "data" / tag / "expert.npz", allow_pickle=False) as data:
        expert = set(json.loads(str(data["manifest"]))["families"])
    original = training_families(base / "checkpoints" / tag / "mixed/metrics.json")
    prior = set().union(*(evaluation_families(base / "exports" / tag / f"{name}.json")
                         for name in ("expert_gauntlet", "comparison", "checkpoint_sweep")))
    training = {seed: set().union(*(training_families(
        ROOT / "checkpoints" / f"expert_anchor_seed{seed}" / name / "metrics.json")
        for name in ("control", "A", "B", "C"))) for seed in (42, 43)}
    followup_training = set().union(*(training_families(
        ROOT / "checkpoints" / f"expert_anchor_{name}" / "metrics.json") for name in ("C20", "C96")))
    all_training = expert | original | training[42] | training[43] | followup_training
    development, followup, final = (evaluation_families(ROOT / "exports" / f"expert_anchor_{stage}.json")
                                    for stage in ("development", "followup_dev", "final"))
    result = {
        "expert_opening_families": len(expert), "original_mixed_training_families": len(original),
        "all_recorded_training_families": len(all_training), "prior_evaluation_families": len(prior),
        "development_families": len(development),
        "development_overlap_original_and_primary": len(development & (expert | original | training[42] | prior)),
        "followup_families": len(followup),
        "followup_overlap_previous_or_training": len(followup & (all_training | prior | development)),
        "final_families": len(final),
        "final_overlap_previous_or_training": len(final & (all_training | prior | development | followup)),
    }
    if any(value for name, value in result.items() if "overlap" in name):
        raise ValueError("Evaluation opening families overlap a reserved split.")
    return result


def online_targets():
    checkpoints = ROOT / "checkpoints"
    paths = {name: checkpoints / "expert_anchor_seed42" / name
             for name in ("control", "A", "B", "C")}
    paths["C10"] = paths.pop("C")
    paths.update({name: checkpoints / f"expert_anchor_{name}" for name in ("C20", "C96")})
    result = {}
    for label, directory in paths.items():
        meta = inspect_checkpoint(directory / "latest.pt")
        with np.load(directory / f"replay_{meta.replay_generation}.npz", allow_pickle=False) as data:
            sources = {}
            for source in ("self_play", "competent"):
                policy, value = data[f"{source}_policies"], data[f"{source}_values"]
                sources[source] = {
                    "positions": len(value), "losses": int((value == -1).sum()),
                    "draws": int((value == 0).sum()), "wins": int((value == 1).sum()),
                    "entropy": float((-policy * np.log(np.maximum(policy, 1e-12))).sum(1).mean()),
                    "move_mass": float(policy[:, :8].sum(1).mean()),
                }
            result[label] = sources
    return result


def equivalent_resume():
    a = ROOT / "checkpoints/expert_anchor_seed42/C/iter_0004.pt"
    b = ROOT / "checkpoints/expert_anchor_cuda_resume/latest.pt"
    ma, na, pa = load_checkpoint(a, device="cpu")
    mb, nb, pb = load_checkpoint(b, device="cpu")
    oa, ob = pa["optimizer_state_dict"], pb["optimizer_state_dict"]
    optimizer_equal = (oa["param_groups"] == ob["param_groups"] and oa["state"].keys() == ob["state"].keys()
                       and all((torch.equal(value, ob["state"][index][key]) if isinstance(value, torch.Tensor)
                                else value == ob["state"][index][key])
                               for index, state in oa["state"].items() for key, value in state.items()))
    with np.load(a.parent / f"replay_{na.replay_generation}.npz", allow_pickle=False) as ra, \
            np.load(b.parent / f"replay_{nb.replay_generation}.npz", allow_pickle=False) as rb:
        keys = [name for name in ra.files if name.endswith(
            ("_rng_state", "_planes", "_policies", "_masks", "_values", "_cursor", "_size"))]
        replay_equal = all(np.array_equal(ra[name], rb[name]) for name in keys)
    return {"model_tensors_equal": all(torch.equal(value, mb.state_dict()[name])
                                        for name, value in ma.state_dict().items()),
            "optimizer_state_equal": optimizer_equal, "scheduler_equal": pa["scheduler_state_dict"] == pb["scheduler_state_dict"],
            "game_provenance_equal": na.metrics_history[-1]["generation_provenance"] == nb.metrics_history[-1]["generation_provenance"],
            "replay_arrays_and_rng_equal": replay_equal, "compared_replay_fields": keys,
            "iteration": nb.iteration, "updates": nb.total_train_steps}


def verify_historical(base, tag):
    run = ROOT / "checkpoints/expert_anchor_seed42/C"
    config = TrainingConfig.from_dict(inspect_checkpoint(run / "latest.pt").training_config)
    # Resolve the actual expert input in the caller's original checkout.
    config.expert_dataset = str(base / "data" / tag / "expert.npz")
    expert = ExpertReplay(config)
    result = {}
    for label, checkpoint in (("legacy", base / "checkpoints" / tag / "mixed/iter_0025.pt"),
                              ("sourced", run / "latest.pt")):
        cfg = replace(config, historical_checkpoint=str(checkpoint), replay_proportions={"historical": 1.})
        replay = SourcedReplay(cfg, expert)
        result[label] = {"historical_positions": replay.sizes()["historical"],
                         "fingerprints": cfg.historical_fingerprints}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-root", required=True, type=Path)
    parser.add_argument("--tag", default="guided_v1_20261219_154358")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    for name, report in (("opening_validation", verify_openings(args.original_root, args.tag)),
                         ("online_targets", online_targets()),
                         ("cuda_resume", equivalent_resume()),
                         ("source_validation", verify_historical(args.original_root, args.tag))):
        write_report(args.output_dir / f"{name}.json", report)
        print(name, flush=True)


if __name__ == "__main__":
    main()
