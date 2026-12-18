# Detour — Reinforcement Learning & Training Guide

## 1. Training Pipeline Architecture

Detour implements a complete local AlphaZero-inspired self-play loop (`detour/neural/`):

1. **Self-Play Generation (`self_play.py`)**: Runs batches of concurrent games on CPU while aggregating PUCT MCTS leaf tensors into single batched forward passes on the RTX 5070 Ti GPU (or optional multi-worker CPU spawn pool when `self_play_workers > 1` on CPU). Applies Dirichlet exploration noise at root nodes and a temperature schedule (`T = 1.0` for `ply < temp_threshold_ply`, greedy argmax thereafter).
2. **Replay Buffer (`replay_buffer.py`)**: Fixed-capacity circular NumPy buffer storing `(planes, policy, legal_mask, z)` with on-the-fly random 4x $D_2$ symmetry augmentation and compressed `.npz` disk persistence.
3. **Optimization (`trainer.py`)**: `AdamW` with weight decay, cosine annealing learning-rate schedule, gradient clipping, cross-entropy policy loss over legal-masked logits, MSE value loss, and automatic mixed precision (`torch.amp.autocast` BF16 on RTX 50-series CUDA, FP16+GradScaler on older CUDA, FP32 fallback on CPU).
4. **Evaluation & Checkpoints (`checkpoint.py`)**: Periodically plays alternating-side games against frozen baseline agents (`v0_random` or `v1_heuristic`), saving `latest.pt`, `best.pt`, `iter_XXXX.pt`, `replay_buffer.npz`, and `metrics.json`.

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
Open **Train Studio** from the Main Menu, choose a profile (or select an existing checkpoint under *Resume Checkpoint*), click **Start Training**, and monitor live loss, win-rate, throughput, and hardware utilization charts. Click **Safe Stop** at any time to persist a clean resumable checkpoint.

### Via CLI (Windows PowerShell)
```powershell
# Quick smoke test (5x5)
.\launch_detour.ps1 train --profile smoke_test

# Short 7x7 experiment on GPU
.\launch_detour.ps1 train --profile short_experiment --board-size 7 --device cuda

# Resume cleanly from a previous checkpoint (restores optimizer, scheduler, metrics & replay buffer)
.\launch_detour.ps1 train --profile short_experiment --resume checkpoints\<run_dir>\latest.pt --iterations 5
```

Press `Ctrl+C` during CLI training to trigger cooperative cancellation (`CancelToken`): the trainer saves `latest.pt` and `replay_buffer.npz` before exiting.

---

## 4. Hardware Tuning Notes (Measured on RTX 5070 Ti + Ultra 9 275HX)

Empirical profiling via `detour profile` demonstrates why **batched inference** is critical:
- At `batch = 1`, CPU (`1,490 samp/s`) beats unbatched CUDA (`541 samp/s`) due to kernel-launch latency.
- At `batch = 8`, CUDA pulls ahead (`4,310` vs `3,070 samp/s`, **1.40x**).
- At `batch = 32`, CUDA reaches `22,802 samp/s` (**2.59x**).
- At `batch = 128`, CUDA reaches `96,691 samp/s` (**4.73x**).

Accordingly, `self_play_batch_games` defaults to `8–24` concurrent games during GPU self-play, and training uses `batch_size = 128–256` with native BF16 mixed precision.
