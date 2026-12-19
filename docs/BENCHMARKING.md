# Detour — Benchmarking & Research Guide

## Neural gauntlets and competency

The gauntlet command evaluates named checkpoint candidates against V0–V3, other checkpoints and an optional current champion. Each distinct legal opening family is played twice with exchanged seats. The report includes all game traces, unique trace counts, W/D/L, movement/wall decisions, timing, simulations, nodes, process/GPU resource data and exact/heuristic competency results. Opening-family bootstrap intervals are suppressed below ten families. Pass repeatable --expert-dataset and --training-metrics to exclude recorded training families, and --sims 48 96 for multiple budgets. Use a separate evaluation seed and held-out families. The [overhaul report](NEURAL_TRAINING_OVERHAUL.md) contains the measured pilot and commands.

The original tournament framework remains available as described below. Repeated deterministic game traces can be highly correlated; its descriptive Wilson intervals and regularized Elo estimates should not be interpreted as independent evidence without varied openings.

## 1. Fair Experimental Comparisons

Detour's benchmarking framework (`detour/benchmark/`) enforces reproducible, transparent agent comparisons:

- **Alternating Starting Positions:** By default (`alternate_sides=True`), every matchup alternates Player 0 and Player 1 across paired games so first-player advantage is symmetrically balanced.
- **Deterministic Per-Game Seeds:** Derived deterministically from `base_seed`. Fixed-count CPU experiments can reproduce outcomes, but time-limited and CUDA runs can vary with runtime conditions.
- **Configured ceilings:** `same_configured_budget` compares the configured budget objects only. Actual decision wall time, nodes and simulations are exported per game and in aggregate. Agent-specific work units are not directly comparable across search algorithms.
- **Uncertainty Quantification:** Reports approximate 95% Wilson score intervals (fractional draws; descriptive approximation) alongside regularized Bradley-Terry relative Elo estimates, average decision time (ms), throughput (nodes/s, simulations/s), average game length (plies), and process/hardware resource usage.

---

## 2. Running Tournaments

### Via Desktop GUI
Open **Benchmarks** from the Main Menu, toggle agents (V0–V5), choose checkpoint A and optional V4 checkpoint B, configure board size, walls, games per pair, and shared ceilings, click **Run Benchmark**, inspect the live Elo bar chart & table, and export CSV/JSON to `exports/`.

### Via CLI (Windows PowerShell)
```powershell
# Shared-ceiling 5-agent round-robin on 5x5 with CSV + JSON export
.\launch_detour.ps1 benchmark `
  --agents v0_random v1_heuristic v2_minimax v3_mcts v5_hybrid `
  --board-size 5 --walls 4 --max-plies 80 --games-per-pair 4 `
  --time-limit 0.25 --max-depth 4 --max-sims 300 `
  --export-stem baseline_5x5

# Checkpoint vs algorithmic baseline on 7x7
.\launch_detour.ps1 benchmark `
  --agents v1_heuristic v4_neural_mcts `
  --board-size 7 --walls 8 --games-per-pair 10 `
  --checkpoint checkpoints\<run>\best.pt

# Two named V4 participants, with distinct immutable checkpoints and budgets.
.\launch_detour.ps1 benchmark `
  --participant neural_A v4_neural_mcts checkpoints\<run>\iter_0001.pt fast `
  --participant neural_B v4_neural_mcts checkpoints\<run>\iter_0002.pt strong `
  --board-size 7 --walls 8 --games-per-pair 10 --seed 42 --export-stem neural_ab
```

Each `--participant` takes a unique name, engine ID, checkpoint path (`-` for none), and budget (`shared`, a difficulty preset, or JSON object such as `'{"max_simulations":32,"time_limit_s":5}'`). It replaces the default `--agents` list. Use immutable checkpoint archives so training cannot replace weights during a benchmark. CLI records checkpoint SHA-256 and disables persistent V5 proof DB for reproducibility. Even game counts balance seats per pair; odd counts can differ by one. See [BENCHMARKS.md](../BENCHMARKS.md) for the independent measured results.

---

## 3. Original implementation measurements (historical)

Measured on Windows 11, Intel Core Ultra 9 275HX (24 threads), NVIDIA RTX 5070 Ti Laptop GPU (12 GB VRAM, CUDA 13.0, BF16), Python 3.14.7, PyTorch `2.14.1+cu130`:

### Core Engine & Neural Inference Profile (`detour profile --board-size 7`)

| Workload | CPU Throughput | CUDA GPU Throughput | GPU Speedup |
|---|---|---|---|
| Pure-Python Engine (7×7 random games) | **66,808 plies/s** (553.7 games/s) | N/A (CPU engine) | — |
| `DetourResNet` Compact 4×64 (Batch 1) | **1,490.1 samp/s** | 540.8 samp/s | 0.36× *(CPU faster)* |
| `DetourResNet` Compact 4×64 (Batch 8) | 3,070.1 samp/s | **4,310.4 samp/s** | **1.40×** |
| `DetourResNet` Compact 4×64 (Batch 32) | 8,817.9 samp/s | **22,802.2 samp/s** | **2.59×** |
| `DetourResNet` Compact 4×64 (Batch 128) | 20,452.0 samp/s | **96,690.9 samp/s** | **4.73×** |

### Original shared-ceiling baseline round-robin (5×5, 4 walls, 40 games, `0.25s/move`, `d<=4`, `sims<=300`, `seed=42`)

| Agent | Relative Elo | W-D-L | Score % | 95% Wilson CI | Avg Time (ms) | Avg Plies |
|---|---|---|---|---|---|---|
| V1 — Heuristic | 1681.3 | 12-0-4 | 75.0% | [51%, 90%] | 1.3 | 16.4 |
| V2 — Minimax (Alpha-Beta) | 1681.3 | 12-0-4 | 75.0% | [51%, 90%] | 77.1 | 18.1 |
| V5 — Hybrid *(no trained ckpt)* | 1681.3 | 12-0-4 | 75.0% | [51%, 90%] | 79.6 | 17.0 |
| V3 — MCTS (UCT) | 1283.0 | 4-0-12 | 25.0% | [10%, 49%] | 39.4 | 14.6 |
| V0 — Random *(anchor)* | 1000.0 | 0-0-16 | 0.0% | [0%, 19%] | 0.0 | 11.1 |

*Note:* Notice that under `fast` budget capped at `max_depth=2` (`1.8ms`), depth-2 Minimax scored `10-0-6` against 1-ply V1 Heuristic because `evaluate_fast` skips cut-edge bottleneck features; raising `max_depth=4` within `0.25s` closed the gap immediately. Larger sample sizes (`--games-per-pair 20+`) narrow the Wilson confidence intervals further.

## Movement-v2 compatibility

JSON reports and each nonempty CSV row carry the game configuration and explicit movement and action-schema versions. The GUI rejects unversioned no-jump reports. Compare relative ratings only among participants playing the same ruleset and experiment settings. See [BENCHMARKS.md](../BENCHMARKS.md) for the movement-v2 functional tournament.
