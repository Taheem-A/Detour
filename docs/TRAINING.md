# Detour — Reinforcement Learning & Training Guide

## Guided training and model selection

See [the overhaul report](NEURAL_TRAINING_OVERHAUL.md) for the measured investigation, limitations and exact next-run PowerShell commands. The original self-play pipeline remains available through the historical profiles below. For new experiments, use the following staged commands in separate directories:

| Command | Purpose |
|---|---|
| diagnose --checkpoint PATH --output JSON | Per-turn V1 diagnostics, replay phase distribution, value and tactics. Add --legacy-search for original search. |
| competency --checkpoints PATH ... --sims 48 256 --output JSON | Compare policy, visit distribution, exact/heuristic expectations and raw values. |
| expert-data --output NPZ --families 24 | Versioned V1/V2 traces and opening-family-separated dataset. |
| pretrain --dataset NPZ --output-dir DIR | Supervised policy/value weights selected on held-out loss. |
| train --profile guided_short --init-weights PATH --output-dir DIR | Fresh optimizer, replay and schedule from weights, with mixed opponents and tactical/category noise. |
| gauntlet --candidates NAME=PATH ... --output JSON | Paired openings, competent opponents and tactical tests. |
| promote --report JSON --candidate NAME --champion-dir DIR | Preview configurable promotion; --apply publishes an immutable champion. |
| checkpoint-cleanup --run-dir DIR --every 50 | Preview old archives and unreferenced replay removal in a managed new run. |

Guided profiles are guided_smoke (2×4 games), guided_short (8×8), guided_medium (40×8) and guided_overnight (200×8). They start with a compact network and a 50/25/25 self/V1/V2 opponent pool, exact local tactics, category-balanced root noise and no random-only legacy evaluation. Non-smoke profiles use 48 simulations, capacity 30,000 and 30 updates per iteration. Repeat --opponent SPEC WEIGHT to change the pool. Use an immutable named checkpoint for a historical/champion opponent. A current opponent freezes the iteration-start weights, while self records learner search on both sides. Pure legacy self-play uses action-level noise and no tactical guard; choose --tactical-search and --root-noise action_type independently.

For exact resume, the CLI restores the stored training configuration and checks overrides. Old movement-v2 checkpoints can resume using their original metrics.json configuration and matching immutable replay. Incompatible optimizer/replay/search settings require a new weights-only run with --init-weights. The checkpoint format and action dimensions remain unchanged. A guided run's latest.pt is resumable; a supervised best_validation.pt and an external champion are inference/initialization weights, with exact resumption performed from the original RL generation instead.

## 1. Original Training Pipeline Architecture

Detour implements a complete local AlphaZero-inspired self-play loop (`detour/neural/`):

1. **Self-Play Generation (`self_play.py`)**: Runs batches of concurrent games on CPU while aggregating PUCT MCTS leaf tensors into single batched forward passes on the RTX 5070 Ti GPU (or optional multi-worker CPU spawn pool when `self_play_workers > 1` on CPU). Applies Dirichlet exploration noise at root nodes and a temperature schedule (`T = 1.0` for `ply < temp_threshold_ply`, greedy argmax thereafter).
2. **Replay Buffer (`replay_buffer.py`)**: Fixed-capacity circular NumPy buffer storing `(planes, policy, legal_mask, z)` with on-the-fly random 4x $D_2$ symmetry augmentation and compressed `.npz` disk persistence.
3. **Optimization (`trainer.py`)**: `AdamW` with weight decay, cosine annealing learning-rate schedule, gradient clipping, cross-entropy policy loss over legal-masked logits, MSE value loss, and automatic mixed precision (`torch.amp.autocast` BF16 on RTX 50-series CUDA, FP16+GradScaler on older CUDA, FP32 fallback on CPU).
4. **Evaluation & Checkpoints (`checkpoint.py`)**: Periodically plays alternating-side games against frozen baseline agents (`v0_random` or `v1_heuristic`), saving `latest.pt`, `best.pt`, `iter_XXXX.pt`, a matching immutable `replay_<generation>.npz`, a convenience `replay_buffer.npz` export, and `metrics.json`.

---

## 2. Built-In Training Profiles

| Profile | Default Board | Architecture | Iterations | Games/Iter | MCTS Sims | Intended Use |
|---|---|---|---|---|---|---|
| `smoke_test` | 5×5 (w=4) | `tiny` (2×32) | 2 | 4 | 16 | Fast end-to-end validation (~15–30s) |
| `short_experiment` | 7×7 (w=8) | `compact` (4×64) | 8 | 16 | 48 | Quick hyperparameter/loss experiments |
| `extended` | 7×7 (w=8) | `standard` (6×96) | 40 | 48 | 96 | Multi-hour strength development |
| `overnight` | 7×7 (w=8) | `standard` (6×96) | 200 | 96 | 160 | Extended overnight local GPU training |

---

## 3. Running, Stopping & Resuming Training

### Via Desktop GUI
Open **Train Studio** from the Main Menu, choose a profile (or select an existing checkpoint under *Resume Checkpoint*), click **Start Training**, and monitor live loss, win-rate, throughput, and hardware utilization charts. Click **Safe Stop** to stop at a complete iteration boundary. Incomplete self-play is discarded; an optimizer phase already started completes before publication.

### Via CLI (Windows PowerShell)
```powershell
# Quick smoke test (5x5)
.\launch_detour.ps1 train --profile smoke_test

# Short 7x7 experiment on GPU
.\launch_detour.ps1 train --profile short_experiment --board-size 7 --device cuda

# Resume cleanly from a previous checkpoint (restores optimizer, scheduler, metrics & replay buffer)
.\launch_detour.ps1 train --profile short_experiment --resume checkpoints\<run_dir>\latest.pt --iterations 5
```

Press `Ctrl+C` during CLI training to request cooperative cancellation. The previous complete checkpoint remains available during interrupted self-play; an optimizer phase already started finishes its configured updates before stopping. Checkpoint publication writes the generation-specific replay before the checkpoint.

### Checkpoint compatibility and continuation

- Keep the checkpoint and matching `replay_<generation>.npz` in the same directory. `replay_buffer.npz` is a convenience export; resumption uses the recorded generation ID. Resuming a historical generation in its existing run directory creates a fork if it differs from `latest.pt`.
- Movement v2 uses checkpoint format 3 and explicit movement/action version 2 in the network, game configuration, training configuration and replay buffer. The policy has 92 outputs on 7x7; historical no-jump checkpoints (formats 1/2) and buffers are incompatible for both inference and training. Use the original checkout for those runs. Start a fresh movement-v2 run. Checkpoint lists show compatible artifacts only.
- Optimizer and scheduler state must load successfully. Cosine annealing retains its initial T_max and holds the minimum LR after that horizon. Choose the intended schedule length at the beginning of a run; the additional iteration count on resume does not restart the schedule.
- BF16 is the tested local CUDA path. FP16 scaler state is retained when applicable. A nonfinite loss/gradient halts publication; skipped GradScaler steps do not increment actual update counters. Explicit seeds and saved replay RNG support repeatability, while CUDA kernels, timing and platform details can vary across runs.
- A run directory is locked while training. Use separate directories for independent experiments.
- See [TRAINING_READINESS.md](../TRAINING_READINESS.md) for measured 7×7 settings and the current overnight recommendation.

---

## 4. Original implementation hardware tuning notes (historical)

Empirical profiling via `detour profile` demonstrates why **batched inference** is critical:
- At `batch = 1`, CPU (`1,490 samp/s`) beats unbatched CUDA (`541 samp/s`) due to kernel-launch latency.
- At `batch = 8`, CUDA pulls ahead (`4,310` vs `3,070 samp/s`, **1.40x**).
- At `batch = 32`, CUDA reaches `22,802 samp/s` (**2.59x**).
- At `batch = 128`, CUDA reaches `96,691 samp/s` (**4.73x**).

Accordingly, `self_play_batch_games` defaults to `8–24` concurrent games during GPU self-play, and training uses `batch_size = 128–256` with native BF16 mixed precision.
