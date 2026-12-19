# DETOUR — Game and AI Research Platform

**Tagline:** *Every move matters.*

Detour is a locally executable abstract strategy game and experimental AI research platform built in Python, combining graph theory, bitboard search, alpha-beta pruning, Monte Carlo Tree Search, PyTorch AlphaZero-style self-play reinforcement learning, exact mathematical game solving, and a polished minimalist `pygame-ce` desktop studio.

---

## Movement v2

Detour supports ordinary orthogonal steps, straight jumps over an adjacent opponent and conditional diagonal movement when the straight jump is obstructed. Each movement resolves to a legal landing in one turn. The 7x7 action space contains 92 indices. See [MOVEMENT_V2.md](MOVEMENT_V2.md) for rules, version compatibility and validation. Historical no-jump artifacts require the original checkout.

## Neural training overhaul (movement v2)

The extended experiment exposed opening wall-only policy collapse and poor play against competent references. The new neural research pipeline supports expert datasets, supervised initialization, mixed-opponent training, paired-opening gauntlets, tactical competency, explicit champion selection and safe retention previews. The pilot improved movement and tactics but did not establish strength against V1 or V2. See [the overhaul report](docs/NEURAL_TRAINING_OVERHAUL.md) and [training commands](docs/TRAINING.md).

Opt-in expert-anchored RL adds persistent split-verified expert replay, configurable source sampling and learning rates, continuous policy/value diagnostics, and strategic selection against the original expert baseline. See [the expert-anchored RL report](docs/EXPERT_ANCHORED_RL.md) for the controlled experiments, limitations and reproduction commands.

## Independent pre-training audit (historical no-jump)

The baseline and audit branch are described in [AUDIT.md](AUDIT.md). See [DEFECTS.md](DEFECTS.md) for the confirmed defects and [VALIDATION.md](VALIDATION.md) for independent checks. Measured benchmark and CUDA training results are in [BENCHMARKS.md](BENCHMARKS.md), with a conditional sustained-training recommendation in [TRAINING_READINESS.md](TRAINING_READINESS.md).

## Key Capabilities

- **Authoritative Headless Engine (`detour/engine`)**: Pure Python stdlib (zero pygame/torch/numpy dependencies), configurable $N \times N$ boards (odd & even, default $7 \times 7$), single-edge walls (default 8/player), 6-op bitboard BFS, exact structural shortest-path edge filtering and stationary-opponent tactical paths, 64-bit horizon-aware Zobrist hashing, exact $D_2$ symmetries, JSON serialization, and replays.
- **Six Selectable AI Tiers (`detour/agents`)**:
  - **V0 — Random**: Seeded uniform legal baseline.
  - **V1 — Heuristic**: Interpretable graph-theoretic evaluator (shortest path, walls, redundancy, cut-edge bottlenecks, mobility, horizon reachability).
  - **V2 — Minimax**: Negamax + alpha-beta + iterative deepening + collision-free horizon-aware transposition tables + tactical move ordering + sound proof propagation.
  - **V3 — MCTS**: Conventional UCT tree search with alternating-player backpropagation and configurable rollout strategies.
  - **V4 — Neural MCTS**: AlphaZero-style PUCT MCTS guided by `DetourResNet` with virtual-loss batched evaluation and explicit untrained-model disclosure.
  - **V5 — Hybrid**: Dynamic multi-tier agent prioritizing `SolvedPositionDB` & tractable live `ExactSolver` proofs before falling back to trained Neural PUCT or Alpha-Beta ID.
- **Local Self-Play Reinforcement Learning (`detour/neural`)**: 12-channel spatial encoding, `DetourResNet` (`tiny`/`compact`/`standard`/`large`), lockstep batched GPU self-play + Windows spawn-safe CPU multiprocessing, 4× $D_2$ symmetry replay buffer, CUDA BF16/FP16 AMP training with automatic CPU fallback, safe interruption, and generation-matched checkpoint, optimizer, scheduler and buffer resumption.
- **Independent Exact Mathematical Solver (`detour/solver`)**: Sound exact solver proving `EXACT_WIN`, `EXACT_LOSS`, `EXACT_DRAW`, or `UNKNOWN` (never guesses), with $D_2$ symmetry reduction, exact Distance-To-Win (DTW), persistent SQLite database, and independent finite-domain validation against an unpruned reference solver.
- **Benchmarking & Profiling (`detour/benchmark`)**: Reproducible round-robin & head-to-head tournaments with alternating sides, Wilson 95% confidence intervals, regularized Bradley-Terry Elo estimates, CSV/JSON exports, and empirical CPU vs GPU inference profiling.
- **Desktop Studio (`detour/gui`)**: 60 FPS minimalist dark-slate `pygame-ce` interface with 6 full screens (*Main Menu*, *Play*, *Spectate*, *Analyze & Solve*, *Train Studio*, *Benchmarks*, *Settings*) and non-blocking background workers.

---

## Quick Start (Windows)

### 1. Double-Click Launch (Easiest)
Double-click **`launch_detour.bat`** in Windows Explorer to open the desktop application directly using the isolated `.venv` virtual environment.

Or from PowerShell:
```powershell
.\launch_detour.ps1
```

### 2. Installation From Scratch
Requirements: Python 3.11+ (verified on Python 3.14.7, Windows 11, Intel Core Ultra 9 275HX, NVIDIA RTX 5070 Ti Laptop GPU).

```powershell
git clone <repo-url> Detour
cd Detour
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy pygame-ce pytest psutil

# GPU build (CUDA 13.0 for RTX 50-series / modern NVIDIA drivers):
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu130

# Or CPU-only fallback:
# .\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Reproducible pinned versions are also captured in `requirements.txt`.

---

## CLI Quick Reference

Every research workflow is accessible headlessly via `python -m detour` or `.\launch_detour.ps1`:

```powershell
# Launch GUI (or jump directly to a screen: play, spectate, analyze, train, benchmarks, settings)
.\launch_detour.ps1 gui --screen play

# Headless AI-vs-AI match with replay export
.\launch_detour.ps1 play --p0 v2_minimax --p1 v3_mcts --board-size 7 --walls 8 --save-replay replays\match.json -v

# Exact mathematical solver (3x3, 1 wall, 8 plies, exact DTW + all optimal openings)
.\launch_detour.ps1 solve --board-size 3 --walls 1 --max-plies 8 --dtw --all-optimal

# Round-robin benchmark tournament with CSV + JSON export
.\launch_detour.ps1 benchmark --agents v0_random v1_heuristic v2_minimax v3_mcts v5_hybrid --board-size 5 --walls 4 --games-per-pair 6 --time-limit 0.25 --export-stem baseline_5x5

# Quick RL smoke test (5x5, ~15s on GPU/CPU)
.\launch_detour.ps1 train --profile smoke_test

# Resume RL training cleanly from a saved checkpoint
.\launch_detour.ps1 train --profile short_experiment --resume checkpoints\<run>\latest.pt --iterations 4

# Empirical CPU vs CUDA inference & engine throughput profiler
.\launch_detour.ps1 profile --board-size 7

# Run the complete automated test suite
.\.venv\Scripts\python.exe -m pytest -v
```

---

## Documentation Index

- **[docs/RULES.md](docs/RULES.md)** — Authoritative game rules, starting positions, path preservation, no-legal-actions convention, action indexing, and $D_2$ symmetries.
- **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** — System layers, bitboard design, neural tensor schema, and epistemic honesty guarantees.
- **[docs/AGENTS.md](docs/AGENTS.md)** — Detailed design and limitations of V0 through V5 agents.
- **[docs/MATH_FOUNDATIONS.md](docs/MATH_FOUNDATIONS.md)** — Graph theory theorems, bitboard BFS, $D_2$ symmetry group, horizon-aware game values, RL losses, and Elo/Wilson formulas.
- **[docs/TRAINING.md](docs/TRAINING.md)** — Self-play RL pipeline, profiles, hardware tuning, safe interruption, and resumption.
- **[docs/BENCHMARKING.md](docs/BENCHMARKING.md)** — Fair tournament design, exports, and measured baseline results.
- **[docs/SOLVER.md](docs/SOLVER.md)** — Independent Exact Solver guarantees, reference validation, and proven small-board results table.
- **[docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md)** — Setup fixes, CUDA/CPU fallback, and explicitly disclosed limitations.
- **[PROGRESS.md](PROGRESS.md)** — Persistent milestone log, hardware verification, test summary, and engineering decisions.
