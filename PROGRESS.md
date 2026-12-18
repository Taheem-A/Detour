# Detour — Persistent Engineering Progress Log

## Current Milestone
**M6 — Exact Mathematical Solver & V5 Hybrid AI** *(M0, M1, M2, M4, M5 Completed & Validated)*

*(Execution order note: Building real M4 Benchmarking, M5 Neural/RL, and M6 Exact Solver & V5 Hybrid backends before M3 Desktop GUI so every GUI screen wires directly into live, tested systems with zero stubs.)*

---

## Verified Execution Environment
- **OS:** Windows 11 (`Windows-11-10.0.26300-SP0`)
- **CPU:** 24 logical processors (Intel Core Ultra 9 275HX)
- **GPU:** NVIDIA GeForce RTX 5070 Ti Laptop GPU (12,227 MiB VRAM, Driver 616.92, CUDA 13.4)
- **Python:** 3.14.7 (`.venv`)
- **Dependencies:** `torch 2.14.1+cu130` (CUDA+BF16 verified), `numpy 2.5.5`, `pygame-ce 2.5.8`, `psutil 7.2.2`, `pytest 9.2.0`

---

## Completed Milestones

### M0 — Architecture & Specification
- [x] Verified hardware/Python/CUDA compatibility, created `.venv`, authored `docs/RULES.md` and `docs/ARCHITECTURE.md`.

### M1 — Core Game Engine (`detour/engine`)
- [x] Standalone stdlib-only game engine with bitboard BFS, shortest-path edge filtering, 64-bit Zobrist hashing, D2 symmetries, JSON serialization, and replays.
- [x] 36/36 tests passing; 51,485 plies/s single-threaded pure Python.

### M2 — Algorithmic AI (`detour/agents`)
- [x] Common `Agent` interface, `ProofStatus`, `SearchBudget`, `CancelToken`, `AgentDecision`, `CandidateEvaluation`.
- [x] **V0 Random**: seeded uniform legal selection.
- [x] **V1 Heuristic**: interpretable graph-theoretic evaluation (shortest distance, pawn-aware distance, tempo, wall advantage, path redundancy, cut-edge/detour bottlenecks, mobility, horizon reachability, tactical threats).
- [x] **V2 Minimax**: Negamax + Alpha-Beta + Iterative Deepening + collision-free horizon-aware TT (EXACT/LOWER/UPPER bounds + ply-normalized mate scores) + tactical/killer/TT move ordering + mathematically sound proof propagation + safe cancellation.
- [x] **V3 MCTS**: UCT tree search with exact alternating-player backpropagation, reproducible RNG, and `random` / `shortest_path` / `heuristic` rollout modes.
- [x] **Validation:** 51/51 total pytest tests passing in 1.62s (including exact score equivalence between full V2 and naive Negamax at depths 1–3).

---

## Remaining Work
- [ ] **M4 — Benchmarking Infrastructure**: tournaments, round-robin, Wilson CIs, Elo ratings, hardware profiler, CSV/JSON export.
- [ ] **M5 — Neural Network & RL**: 12-plane encoder, `DetourResNet`, V4 PUCT MCTS, replay buffer, self-play, AMP training, checkpoint save/resume, bounded end-to-end training smoke test.
- [ ] **M6 — Exact Solver & V5 Hybrid**: horizon-aware exhaustive solver with D2 canonicalization & SQLite DB, independent reference cross-validation, V5 Hybrid agent.
- [ ] **M3 — Desktop Application**: polished `pygame-ce` minimalist GUI covering all 6 screens (Main Menu, Play/Spectate, Analyze, Train, Benchmarks, Settings) with responsive worker threads.
- [ ] **M7 — Integration, Docs & Release**: CLI, Windows launchers (`launch_detour.bat` / `.ps1`), full documentation suite, profiling, final validation sweep.

---

## Known Defects
None.
