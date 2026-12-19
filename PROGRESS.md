# Detour — Persistent Engineering Progress Log

## Current Milestone
**Movement v2 — feature/movement-v2 (J0–J7)**

See [MOVEMENT_V2.md](MOVEMENT_V2.md), [VALIDATION.md](VALIDATION.md), [BENCHMARKS.md](BENCHMARKS.md) and [TRAINING_READINESS.md](TRAINING_READINESS.md) for current rules, evidence and launch guidance. The prior no-jump audit is retained below and in [AUDIT.md](AUDIT.md) and [DEFECTS.md](DEFECTS.md).

The M0–M7 record below is the original implementation history at baseline `b066d6d`. The independent audit reproduced two solver defects, a V2 proof defect, and additional training, engine, benchmark and GUI defects; the prior release-ready assessment is superseded by the conditional readiness decision. Baseline: 87 passed in 28.99 s; audit branch: 132 passed in 39.27 s. No extended or overnight training was initiated.

---

## Verified Execution Environment
- **OS:** Windows 11 (`Windows-11-10.0.26300-SP0`)
- **CPU:** Intel Core Ultra 9 275HX (24 logical threads)
- **GPU:** NVIDIA GeForce RTX 5070 Ti Laptop GPU (12,227 MiB VRAM, Driver 616.92, CUDA 13.4, BF16 supported)
- **RAM:** 31.43 GB usable
- **Python:** 3.14.7 (isolated virtual environment `.venv`)
- **Verified Packages (`requirements.txt`):**
  - `torch 2.14.1+cu130` (CUDA available: `True`, BF16: `True`)
  - `numpy 2.5.5`
  - `pygame-ce 2.5.8` (SDL 2.32.10)
  - `psutil 7.2.2`
  - `pytest 9.2.0`

---

## Completed Milestones

### M0 — Architecture & Specification
- [x] Inspected hardware, Python 3.14.7, CUDA 13.0 compatibility, and created `.venv`.
- [x] Authored authoritative rules (`docs/RULES.md`) and modular architecture (`docs/ARCHITECTURE.md`).
- [x] Configured Git repository, `.gitignore`, `pyproject.toml`, `requirements.txt`, `detour/config.py`, `detour/logging_utils.py`.

### M1 — Core Game Engine (`detour/engine`)
- [x] Pure-Python stdlib-only engine (`types.py`, `actions.py`, `state.py`, `symmetry.py`, `replay.py`).
- [x] Configurable `N x N` boards (odd/even, default `7x7`), single-edge walls (default `8`), configurable `max_plies` & `starting_player`.
- [x] Bitboard walls + 6-operation bitboard BFS + exact shortest-path edge filtering (**66,808 plies/s**, **553.7 games/s** on 7x7).
- [x] 64-bit deterministic Zobrist hashing (horizon-free & horizon-aware), exact $D_2$ dihedral symmetry group, JSON serialization, and replays.
- [x] Normal-Play no-legal-actions handling (`NO_LEGAL_ACTIONS`), verified against naive BFS across random boards.

### M2 — Algorithmic AI (`detour/agents`)
- [x] Unified `Agent` interface, `ProofStatus`, `SearchBudget`, `CancelToken`, `AgentDecision`.
- [x] **V0 Random**: seeded uniform legal selection.
- [x] **V1 Heuristic**: interpretable graph-theoretic evaluator (shortest path, pawn-aware distance, tempo, wall inventory, path redundancy, cut-edge bottlenecks, mobility, horizon reachability, tactical threats).
- [x] **V2 Minimax**: Negamax + alpha-beta + iterative deepening + collision-free horizon-aware TT (EXACT/LOWER/UPPER bounds + ply-normalized mate scores) + tactical/killer/TT move ordering + sound proof propagation + safe cancellation. Verified exact score equivalence against naive Negamax at depths 1–3.
- [x] **V3 MCTS**: Conventional UCT tree search with alternating-player backpropagation and configurable `random` / `shortest_path` / `heuristic` rollouts.

### M3 — Desktop Application (`detour/gui`)
- [x] Minimalist dark-slate `pygame-ce` desktop studio (`theme.py`, `widgets.py`, `workers.py`, `board_view.py`, `analysis_panel.py`, `app.py`).
- [x] All 6 screens fully wired to live backends with non-blocking worker threads:
  - **Main Menu** (animated geometric emblem, hardware pill, 6 navigation cards)
  - **Play & Spectate** (HvH, HvAI, AIvAI, rules config, V0–V5 + checkpoint selection, pawn glide animations, ghost wall preview + illegal reason feedback, shortest paths, move history & replay controls, live AI Analysis panel)
  - **Analyze & Solve** (interactive board editor, presets, live Exact Mathematical Solver with DTW & SQLite DB, side-by-side AI evaluation)
  - **Train Studio** (profile/arch/device/resume config, Start/Safe Stop, live KPI cards, real-time Loss & Win-Rate charts, checkpoint table)
  - **Benchmarks** (2–6 agent round-robin runner, Elo bar chart, Wilson CI & throughput table, CSV/JSON export, saved report loader)
  - **Settings** (persistent defaults, hardware diagnostics, live CPU vs CUDA profiler)
- [x] Visually inspected rendered screenshots of all 6 screens and resolved half-width selector truncation.

### M4 — Benchmarking Infrastructure (`detour/benchmark`)
- [x] Headless `TournamentRunner` (head-to-head & round-robin, alternating sides, deterministic seeding, heterogeneous-budget disclosure, cancellation).
- [x] 95% Wilson score confidence intervals & regularized Bradley-Terry relative Elo estimation (`stats.py`).
- [x] CSV/JSON exporters & loaders (`exporter.py`) + empirical CPU vs CUDA profiler (`profiler.py`).
- [x] Verified empirically on RTX 5070 Ti: CPU beats GPU at `batch=1` (`1,490` vs `541 samp/s`), while GPU achieves `1.40x` at `batch=8`, `2.59x` at `batch=32`, and `4.73x` (`96,691 samp/s`) at `batch=128`.

### M5 — Neural Network & Reinforcement Learning (`detour/neural` + `v4_neural_mcts.py`)
- [x] 12-plane spatial encoder + exact 4x $D_2$ tensor/policy symmetry transformations (`encoding.py`).
- [x] `DetourResNet` (`tiny`/`compact`/`standard`/`large`) with legal-masked policy head and tanh value head (`network.py`).
- [x] **V4 Neural MCTS**: PUCT tree search with virtual-loss batched inference, Dirichlet noise, temperature schedules, and explicit `UNTRAINED MODEL` disclosure (`v4_neural_mcts.py`).
- [x] Ring `ReplayBuffer` with on-the-fly symmetry augmentation & `.npz` persistence (`replay_buffer.py`).
- [x] Lockstep batched GPU self-play + Windows spawn-safe CPU multiprocessing (`self_play.py`).
- [x] Full `SelfPlayTrainer` with CUDA BF16/FP16 AMP + CPU fallback, periodic evaluation vs frozen baselines, atomic checkpoints, safe `CancelToken` stop, and seamless resumption (`trainer.py`, `checkpoint.py`, `profiles.py`).

### M6 — Exact Mathematical Solver & V5 Hybrid (`detour/solver` + `v5_hybrid.py`)
- [x] Independent `ExactSolver` with $D_2$ symmetry canonicalization, horizon-aware memoization, optional exact DTW, and strict `UNKNOWN` handling on budget exhaustion (`exact_solver.py`).
- [x] Fixed symmetry unmapping on in-memory memo cache hits (caught by 40-game tournament validation and locked down with dedicated regression test).
- [x] Cross-validated 100% against independent unpruned brute-force `naive_exact_solve` (`reference_solver.py`).
- [x] Persistent SQLite `SolvedPositionDB` (`database.py`).
- [x] **V5 Hybrid** (`v5_hybrid.py`) & unified agent registry (`registry.py`).

### M7 — Integration, CLI, Launchers, Documentation & Release
- [x] Full CLI (`detour/cli.py`, `detour/__main__.py`) supporting `gui`, `play`, `train`, `benchmark`, `solve`, `profile`.
- [x] One-click Windows launchers (`launch_detour.bat`, `launch_detour.ps1`) verified end-to-end.
- [x] Comprehensive documentation (`README.md`, `docs/RULES.md`, `docs/ARCHITECTURE.md`, `docs/AGENTS.md`, `docs/MATH_FOUNDATIONS.md`, `docs/TRAINING.md`, `docs/BENCHMARKING.md`, `docs/SOLVER.md`, `docs/TROUBLESHOOTING.md`).

---

## Final Automated Test Results
- **Command:** `.\.venv\Scripts\python.exe -m pytest -v`
- **Result:** **87 passed in 31.45s** (0 failed, 0 skipped) across 9 test modules:
  - `tests/test_engine.py`: 31 passed
  - `tests/test_algorithmic_agents.py`: 15 passed
  - `tests/test_neural_and_rl.py`: 14 passed
  - `tests/test_exact_solver.py`: 7 passed
  - `tests/test_symmetry.py`: 5 passed
  - `tests/test_cli.py`: 5 passed
  - `tests/test_benchmark.py`: 4 passed
  - `tests/test_hybrid.py`: 3 passed
  - `tests/test_gui_smoke.py`: 3 passed

---

## Known Defects
See [DEFECTS.md](DEFECTS.md) for confirmed defects, fixes, evidence and remaining validation limits.

---

## Continuation Instructions
The original implementation recommended the following research workflows. For current readiness and measured training settings, consult [TRAINING_READINESS.md](TRAINING_READINESS.md).
1. Double-click `launch_detour.bat` to explore Play, Spectate, Analyze & Solve, Train Studio, Benchmarks, and Settings.
2. Run a short or extended local GPU training session (`.\launch_detour.ps1 train --profile short_experiment --board-size 7`) to train a 7×7 neural checkpoint and benchmark V4/V5 against V1–V3.
3. Expand `solved_db/solved_positions.sqlite` via `.\launch_detour.ps1 solve` on progressively larger small-board configurations.

## Audit continuation record

- Branch: `audit/pre-training-validation`; source/test validation commit `2327a97`.
- Final automated result: 132 passed, 0 failed, 0 skipped (39.27 s). Raw results under `audit_results/`.
- All supplied defects reproduced before changes, with permanent regressions. Additional confirmed findings in `DEFECTS.md`.
- CUDA bounded 7x7 validation complete (two iterations with stop/resume, plus final-code 48-simulation pilot); algorithmic 60-game and checkpoint comparisons exported.
- Initial 20-generation soak and any overnight run require an explicit launch decision. Native GUI, full replay occupancy, FP16-only hardware and power-loss behavior remain unverified.

## Movement v2 — J0

- Baseline verified at `e5b6910cb26f3ea5d84901ccf830a8965b24a7c9` on a clean checkout. Historical pilot is present in the original repository and isolated from the feature checkout.
- Specification and compatibility decisions recorded in [MOVEMENT_V2.md](MOVEMENT_V2.md).

## Movement v2 — J1

- Implemented eight movement indices, shared landing resolution, terminal handling, tactical BFS and versioned identity, Zobrist salt, symmetry keys and replay configuration.
- Engine/symmetry/targeted movement tests: **42 passed in 1.13 s**. The former three-sided trap and no-jump boundary tests explicitly verify the newly legal diagonal escape; the 2×2 immobilization regression remains.

## Movement v2 — J2

- V1 keeps structural wall/bottleneck features and uses stationary-opponent tactical BFS, actual mobility and one-turn threats. Horizon estimates now allow two structural edges per movement. V2 orders movement using resolved landings; V3 matches the tactical route's first landing to a legal action. TT config identity includes both versions.
- Algorithmic agent regressions, including winning jumps/fallbacks and guided rollouts: **17 passed in 4.20 s**.

## Movement v2 — J3

- Exact solver move ordering uses landing rows. The no-wall horizon draw proof uses the conservative ceil(row distance / 2) lower bound on movement turns; no-action impossibility still follows from degree ≥ 2 with no walls. All other proof, horizon, resource and perspective semantics remain covered.
- Independent explicit-edge graph rules and independent position transitions drive brute-force WDL and witness/DTW verification. Exhaustive reachable domains: 2×2, 1 wall, 5 plies (76); 3×3, 0 walls, 7 plies (106); 3×3, 1 wall, 4 plies (1,359); graph equivalents include alternate starting player. Fresh/reused, symmetry/non-symmetry, WDL and DTW/all-optimal checks passed; persistent and V2 proof checks also passed across the first two domains and custom tactical states.
- Solver/graph suites: 39 passed in 6.30 s. Expanded solver audit: 27 passed in 8.72 s. Historical `solved_positions` and `solved_positions_v2` tables remain intact; v2 movement proofs use `solved_positions_movement_v2`. The former no-jump forced-loss fixture is an immediate jump win; a new forced-loss fixture preserves DTW/WDL database regression coverage.
- These finite checks establish agreement in the tested domains only.

## Movement v2 — J4

- Neural output and replay dimensions now derive from the codec. Network and training configurations carry explicit movement/action versions; checkpoint format 3 and replay-buffer metadata reject older artifacts before accepting their indices or weights. Existing generation-matched snapshots and optimizer resumption retained.
- Neural/RL/V5 suites: **27 passed in 31.60 s**, including scripted self-play with a winning straight jump recorded in policy and value targets, strict illegal mass, replay samples and legacy rejection.

## Movement v2 — J5

- Desktop uses resolved landings for click mapping, highlight geometry, jump animation, analysis and contextual history. Straight jumps have a double ring and J glyph; fallback diagonals have a diamond. Structural overlay and HUD distance are explicitly labeled. Saved replays reopen in a version-checked read-only viewer; each movement record stores its landing and reconstruction verifies it.
- Native Windows SDL render and event-driven jump, saved-replay and Analyze diagonal interaction passed; screenshots retained in `audit_results/`. Existing headless GUI, CLI, engine and benchmark integration suites: **53 passed in 29.29 s**. Former no-jump 3x3 opening proof expectations were updated after independent enumeration (no walls: loss in 4 plies; 1 wall/player, horizon 8: loss in 8 with H:0,1 as longest-resistance witness).
- JSON and CSV benchmark exports carry the v2 game configuration; legacy reports are rejected for current GUI loading. Rule, architecture, AI, math, solver, training and troubleshooting docs updated.

## Movement v2 — J6

- Full automated regression suite: **152 passed in 44.70 s**, 0 failed, 0 skipped (132 baseline cases retained, 20 added). Independent custom 2x2 domain added: 2,368 structurally valid custom states. Neural symmetry and jump-target tests expanded; unversioned benchmarks rejected.
- Actual Windows CUDA BF16 smoke: 7x7, 8 walls, compact, 48 simulations, 8 games/iteration, 2 generations with reload/resume. 16 games, 1,149 samples, 60 updates and 39/39 parameter tensors changed per generation. Verified 1,133 intermediate trajectory transitions, 16 terminal-policy support cases, 25 positive jump and 11 positive diagonal targets, legal masks and values, zero illegal policy mass and trained-checkpoint gameplay. Peak Torch reserved 112 MiB, peak process RSS 2,413.09 MiB. Raw evidence in `audit_results/movement_v2_cuda.json`.
- 30-game all-tier movement-v2 tournament completed (1,025 plies, 26 decisive and 4 draws). Actual measured decisions, work counts, throughput and end-of-run hardware sample exported. Historical pilot checkpoint/buffer rejected by v2 with clear errors.
- Existing historical evidence remains separated by ruleset. No overnight training initiated.


## Movement v2 — J7

- Reviewed the full feature and evidence against baseline e5b6910. Training recommendation updated from 1,200 to an initial 500-generation fresh movement-v2 run (4,000 self-play games), with estimated 3.9–7.1 h at measured iteration rates plus checkpoint overhead. Exact Windows PowerShell command and limitations recorded in TRAINING_READINESS.md.
- The complete feature is prepared as separate milestone commits for a pull request against main. The new model/replay runtime artifacts are kept local; only the reproducible evidence and source are tracked. The no-jump baseline remains available through main/baseline history.

- Pull request [#2](https://github.com/Taheem-A/Detour/pull/2) is open against the unchanged e5b6910 main baseline and was verified mergeable. Installed feature/movement-v2 in the original local checkout and verified all 45 historical pilot files unchanged by SHA-256. Copied the fresh smoke run into its own checkpoint directory, verified every new file byte-for-byte, then loaded the generation-2 checkpoint and matching 1,149-sample replay on CUDA from the original checkout with the 92-action policy output.
