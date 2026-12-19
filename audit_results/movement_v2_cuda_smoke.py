"""Bounded movement-v2 CUDA validation. Run from the repository root."""
from __future__ import annotations

import json
from pathlib import Path
import platform
import subprocess
import threading
import time

import numpy as np
import psutil
import torch

from detour.agents import NeuralMCTSAgent, SearchBudget
from detour.agents.v0_random import RandomAgent
from detour.engine import GameConfig, GameState
from detour.neural.checkpoint import inspect_checkpoint, load_checkpoint
from detour.neural.profiles import get_training_profile
from detour.neural.replay_buffer import ReplayBuffer
from detour.neural.trainer import SelfPlayTrainer
from detour.solver.reference_solver import ReferencePosition, reference_advance, reference_rules

ROOT = Path(__file__).resolve().parent.parent


def decode_state(planes, config):
    n = config.board_size
    cp = 0 if planes[8, 0, 0] == 1 else 1
    positions = [None, None]
    walls = [None, None]
    for channel, player in enumerate((cp, 1-cp)):
        positions[player] = tuple(int(x) for x in np.argwhere(planes[channel] == 1)[0])
        walls[player] = int(round(float(planes[6+channel, 0, 0]) * config.walls_per_player))
    h = sum(1 << (int(r)*n+int(c)) for r, c in np.argwhere(planes[2] == 1))
    v = sum(1 << (int(r)*(n-1)+int(c)) for r, c in np.argwhere(planes[3] == 1))
    ply = config.max_plies - round(float(planes[9, 0, 0]) * config.max_plies)
    return GameState.custom(config, *positions, tuple(walls), h_walls=h, v_walls=v, current_player=cp, ply=ply)


def verify_replay(path, metadata):
    loaded = ReplayBuffer.load(path, expected_generation=metadata.replay_generation)
    with np.load(path, allow_pickle=False) as raw:
        states = [decode_state(plane, metadata.game_config) for plane in raw["planes"]]
        policies, masks, values = raw["policies"], raw["masks"], raw["values"]
    assert len(states) == len(loaded)
    assert np.isfinite(policies).all() and np.allclose(policies.sum(axis=1), 1)
    assert np.all(policies[~masks] == 0)
    assert set(values) <= {-1, 0, 1}
    jump_samples = diagonal_samples = games = transitions = 0
    for i, (state, policy, mask, value) in enumerate(zip(states, policies, masks, values)):
        _, _, reference = reference_rules(state)
        assert set(state.legal_actions()) == set(reference)
        assert np.array_equal(mask, state.legal_action_mask())
        for action, landing in state.movement_destinations().items():
            assert reference[action] == landing
            if policy[state.codec.encode(action)] > 0:
                r, c = state.positions[state.current_player]
                dr, dc = abs(landing[0]-r), abs(landing[1]-c)
                jump_samples += int(dr == 2 or dc == 2)
                diagonal_samples += int(dr == dc == 1)
        support = [a for a in reference if policy[state.codec.encode(a)] > 0]
        ref_state = ReferencePosition.from_state(state)
        children = [reference_advance(ref_state, a, reference[a]) for a in support]
        if i+1 < len(states) and states[i+1].ply != 0:
            assert ReferencePosition.from_state(states[i+1]) in children
            assert values[i+1] == -value
            transitions += 1
        else:
            # The final chosen action is not stored, but its terminal successor
            # must be attainable by a positive-policy legal action.
            valid_terminal = False
            for child in children:
                outcome, _, _ = reference_rules(child)
                if outcome.is_terminal:
                    z = 0 if outcome.winner is None else (1 if outcome.winner == state.current_player else -1)
                    valid_terminal |= z == value
            assert valid_terminal
            games += 1
    return dict(samples=len(states), reconstructed_intermediate_transitions=transitions,
                terminal_support_checks=games, positive_jump_targets=jump_samples,
                positive_diagonal_targets=diagonal_samples, value_counts={
                    str(v): int(np.count_nonzero(values == v)) for v in (-1, 0, 1)})


def main():
    assert torch.cuda.is_available(), "CUDA validation requires CUDA"
    cfg = get_training_profile("short_experiment", board_size=7)
    cfg.device = "cuda"
    cfg.games_per_iteration = 8
    cfg.mcts_simulations = 48
    cfg.iterations = 2
    cfg.self_play_workers = 1
    cfg.seed = 20261219
    run_dir = ROOT / "checkpoints" / ("movement_v2_smoke_" + time.strftime("%Y%m%d_%H%M%S"))
    report_path = ROOT / "audit_results" / "movement_v2_cuda.json"
    samples = []
    stop = threading.Event()
    process = psutil.Process()

    def monitor():
        while not stop.wait(2):
            entry = {"rss_mib": process.memory_info().rss / 2**20, "system_cpu_percent": psutil.cpu_percent()}
            try:
                result = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,temperature.gpu,power.draw",
                     "--format=csv,noheader,nounits"], text=True, timeout=5
                ).strip().splitlines()[0]
                entry.update(dict(zip(("gpu_percent", "gpu_used_mib", "gpu_temp_c", "gpu_watts"),
                                      (float(x.strip()) for x in result.split(",")))))
            except (OSError, subprocess.SubprocessError, ValueError, IndexError):
                pass
            samples.append(entry)

    monitor_thread = threading.Thread(target=monitor, daemon=True)
    monitor_thread.start()
    try:
        started = time.perf_counter()
        trainer = SelfPlayTrainer(cfg, run_dir)
        params = [p.detach().cpu().clone() for p in trainer.model.parameters()]
        torch.cuda.reset_peak_memory_stats()
        first = trainer.run(additional_iterations=1, progress_callback=lambda m: print("generation", m, flush=True))
        first_meta = inspect_checkpoint(first.latest_checkpoint)
        assert first_meta.iteration == 1 and first_meta.total_train_steps > 0 and first_meta.is_trained
        changed = sum(not torch.equal(before, after.detach().cpu()) for before, after in zip(params, trainer.model.parameters()))
        assert changed > 0
        del trainer
        # Load through production checkpoint/resumption and verify generation data.
        resumed = SelfPlayTrainer(cfg, run_dir, resume_from=first.latest_checkpoint)
        before_resume = [p.detach().cpu().clone() for p in resumed.model.parameters()]
        result = resumed.run(additional_iterations=1, progress_callback=lambda m: print("generation", m, flush=True))
        model, meta, _ = load_checkpoint(result.latest_checkpoint, device="cuda")
        assert meta.iteration == 2 and meta.total_games == 16 and meta.total_train_steps == 60
        changed_resume = sum(not torch.equal(a, b.detach().cpu()) for a,b in zip(before_resume, model.parameters()))
        assert changed_resume > 0
        assert all(np.isfinite(row[key]) for row in meta.metrics_history for key in ("policy_loss", "value_loss", "total_loss"))
        replay_audit = verify_replay(run_dir / f"replay_{meta.replay_generation}.npz", meta)
        assert replay_audit["terminal_support_checks"] == meta.total_games
        assert replay_audit["positive_jump_targets"] > 0
        # Play a separate actual checkpoint game with bounded search.
        neural = NeuralMCTSAgent(checkpoint_path=result.latest_checkpoint, device="cuda", seed=42, default_simulations=12)
        random = RandomAgent(seed=99)
        state = GameState.initial(meta.game_config)
        neural_moves = 0
        while not state.is_terminal:
            decision = (neural if state.current_player == 0 else random).select_action(
                state, SearchBudget(max_simulations=12, time_limit_s=2))
            assert decision.action in reference_rules(state)[2]
            if state.current_player == 0:
                assert not decision.is_untrained_model
                neural_moves += 1
            state = state.apply_action(decision.action)
        stop.set()
        monitor_thread.join(timeout=6)
        report = {
            "config": cfg.to_dict(), "hardware": {
                "os": platform.platform(), "cpu": platform.processor(),
                "logical_cores": psutil.cpu_count(), "ram_gib": psutil.virtual_memory().total / 2**30,
                "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
                "cuda": torch.version.cuda, "bf16_supported": torch.cuda.is_bf16_supported(),
            },
            "run_dir": str(run_dir.relative_to(ROOT)), "checkpoint": str(result.latest_checkpoint.relative_to(ROOT)),
            "checkpoint_iteration": meta.iteration, "total_games": meta.total_games,
            "total_train_steps": meta.total_train_steps, "parameter_tensors_changed_first": changed,
            "parameter_tensors_changed_resume": changed_resume,
            "parameter_tensor_count": len(params), "history": meta.metrics_history,
            "replay_audit": replay_audit, "trained_checkpoint_game": {
                "outcome": state.outcome.name, "reason": state.terminal_reason.value,
                "plies": state.ply, "neural_decisions": neural_moves,
            },
            "elapsed_s": time.perf_counter()-started,
            "peak_torch_allocated_mib": torch.cuda.max_memory_allocated()/2**20,
            "peak_torch_reserved_mib": torch.cuda.max_memory_reserved()/2**20,
            "monitor_samples": samples,
        }
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps({k: v for k, v in report.items() if k not in ("monitor_samples", "history")}, indent=2), flush=True)
    finally:
        stop.set()
        monitor_thread.join(timeout=6)


if __name__ == "__main__":
    main()
