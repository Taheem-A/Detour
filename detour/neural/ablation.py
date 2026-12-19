"""Controlled expert-replay × learning-rate comparison using a fixed starting checkpoint."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import json
import time

from detour.neural.checkpoint import inspect_checkpoint
from detour.neural.profiles import TrainingConfig, get_training_profile
from detour.neural.trainer import SelfPlayTrainer


CONFIGURATIONS = {
    "control": (0.0, 0.001),
    "A": (0.4, 0.001),
    "B": (0.0, 0.0001),
    "C": (0.4, 0.0001),
}


def run_ablation(initial, dataset, output_dir, *, iterations=10, seed=42, device="cuda",
                 base_metrics=None, schedule_iterations=25, games=8, simulations=48, steps=30):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=False)
    if base_metrics:
        cfg = TrainingConfig.from_dict(json.loads(Path(base_metrics).read_text(encoding="utf-8"))["config"])
    else:
        cfg = get_training_profile("guided_short")
    meta = inspect_checkpoint(initial)
    cfg = replace(cfg, board_size=meta.game_config.board_size, walls_per_player=meta.game_config.walls_per_player,
                  max_plies=meta.game_config.max_plies, architecture_preset=meta.network_config.preset_name,
                  iterations=iterations, schedule_iterations=schedule_iterations, seed=seed, device=device,
                  games_per_iteration=games, mcts_simulations=simulations, train_steps_per_iteration=steps,
                  archive_interval=1, diagnostic_interval=1, expert_dataset=str(Path(dataset).resolve()),
                  eval_interval=0)
    if cfg.opponent_pool is None:
        raise ValueError("Ablation requires a mixed-opponent generation configuration.")
    result = {"initial": str(Path(initial).resolve()), "seed": seed, "runs": {}}
    started = time.perf_counter()
    for label, (expert, rate) in CONFIGURATIONS.items():
        run_config = replace(cfg, run_name=label, learning_rate=rate, min_learning_rate=rate / 10,
                             replay_proportions={"expert": expert, "self_play": (1-expert)/2,
                                                 "competent": (1-expert)/2})
        before = time.perf_counter()
        trainer = SelfPlayTrainer(run_config, out / label, initialize_from=initial)
        training = trainer.run(progress_callback=lambda row: print(
            f"{label} iter {row['iteration']} | heldout={row.get('heldout_expert', {}).get('top1_agreement')} "
            f"| {row['iter_s']:.2f}s", flush=True))
        result["runs"][label] = {"config": run_config.to_dict(),
                                 "checkpoint": str(training.latest_checkpoint.resolve()),
                                 "wall_s": time.perf_counter()-before,
                                 "iterations": training.iterations_completed}
        result["wall_s"] = time.perf_counter()-started
        (out / "ablation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        del trainer
    return result
