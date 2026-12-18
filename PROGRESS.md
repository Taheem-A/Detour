# Detour — Persistent Engineering Progress Log

## Current Milestone
**M2 — Algorithmic AI (V0, V1, V2, V3)** *(M0 & M1 Completed & Validated)*

---

## Verified Execution Environment
- **OS:** Windows 11 (`Windows-11-10.0.26300-SP0`)
- **CPU:** 24 logical processors (Intel Core Ultra 9 275HX)
- **GPU:** NVIDIA GeForce RTX 5070 Ti Laptop GPU (12,227 MiB VRAM, Driver 616.92, CUDA 13.4)
- **Python:** 3.14.7 (isolated virtual environment at `.venv`)
- **Dependencies:**
  - `torch 2.14.1+cu130` (CUDA available: `True`, BF16 supported: `True`)
  - `numpy 2.5.5`
  - `pygame-ce 2.5.8` (SDL 2.32.10)
  - `psutil 7.2.2`
  - `pytest 9.2.0`
- Pinned in `requirements.txt` and declared in `pyproject.toml`.

---

## Completed Milestones

### M0 — Architecture & Specification
- [x] Verified hardware, Python 3.14.7, CUDA 13.0 / RTX 5070 Ti compatibility, and created isolated `.venv`.
- [x] Authored authoritative rules & edge-case specification (`docs/RULES.md`).
- [x] Authored modular system architecture specification (`docs/ARCHITECTURE.md`).
- [x] Initialized Git repository, `.gitignore`, `pyproject.toml`, `requirements.txt`, `detour/config.py`, and `detour/logging_utils.py`.

### M1 — Core Game Engine (`detour/engine`)
- [x] Implemented standalone stdlib-only core engine (`types.py`, `actions.py`, `state.py`, `symmetry.py`, `replay.py`).
- [x] Configurable `N x N` boards (odd & even, `N >= 2`), finite wall inventories, configurable `max_plies` and `starting_player`.
- [x] Bitboard wall representation (`h_walls`, `v_walls`, cell-aligned `_v_cell_walls`) + 6-operation bitboard BFS.
- [x] Exact shortest-path edge filtering for legal wall generation (provably equivalent to full-BFS check).
- [x] Deterministic 64-bit Zobrist hashing (`zobrist_board_hash` and horizon-aware `zobrist_full_hash`).
- [x] Strict terminal detection: `GOAL_REACHED` > `MAX_PLIES_REACHED` > `NO_LEGAL_ACTIONS` (Normal Play immobilization loss).
- [x] Exact $D_2$ dihedral symmetry group (`IDENTITY`, `FLIP_H`, `FLIP_V_SWAP`, `ROT180_SWAP`) and canonical board keys.
- [x] Full state & replay JSON serialization/restoration and step playback.
- [x] **Validation:** 36/36 pytest tests passing in 1.00s (including naive-BFS equivalence & zero-external-import test).
- [x] **Measured Engine Throughput:** 51,485 plies/s (442.9 full 7x7 random games/s) single-threaded pure Python.

---

## Remaining Work
- [ ] **M2 — Algorithmic AI**: V0 Random, V1 Heuristic, V2 Minimax (alpha-beta, ID, TT, move ordering, cancellation), V3 MCTS (UCT, rollouts, stats), unit & tactical tests.
- [ ] **M3 — Desktop Application**: Polished `pygame-ce` minimalist GUI (Main Menu, Play/Spectate, Analyze, Train, Benchmarks, Settings, Analysis panel, responsive worker threads).
- [ ] **M4 — Benchmarking Infrastructure**: Headless tournaments, round-robin, Wilson CIs, Elo estimates, profiling, CSV/JSON export.
- [ ] **M5 — Neural Network & RL**: 12-plane spatial encoder, `DetourResNet`, V4 PUCT MCTS, self-play pipeline, replay buffer, AMP training, checkpoint save/resume, bounded end-to-end training smoke test.
- [ ] **M6 — Exact Mathematical Solver & V5 Hybrid**: Horizon-aware exhaustive alpha-beta solver with D2 symmetry & SQLite DB, independent naive reference cross-validation, V5 Hybrid agent.
- [ ] **M7 — Integration, Profiling, Docs & Release**: Full integration, GUI/CLI wiring, launch scripts (`launch_detour.bat` / `.ps1`), comprehensive docs, full test sweep.

---

## Key Architectural Decisions
1. **Single-Edge Walls:** Per spec, each wall blocks one interior grid edge (`(N-1)*N` horizontal + `N*(N-1)` vertical slots; 84 total on 7x7). Action space is dense `4 + 2*N*(N-1)` (`88` on 7x7).
2. **Even-Board Starting Symmetry:** P0 starts at `(N-1, (N-1)//2)` and P1 at `(0, N//2)`, matching center column `N//2` on odd boards while guaranteeing 180-degree initial symmetry and avoiding face-to-face collision on 2x2.
3. **No-Legal-Actions Rule:** Normal Play Convention — a player entering their turn with zero legal moves and zero legal wall placements loses immediately (`NO_LEGAL_ACTIONS`), guaranteeing well-defined outcomes without pass cycles.
4. **Core Engine Dependency Isolation:** `detour.engine` uses Python stdlib exclusively (verified by automated subprocess import test).

---

## Known Defects
None.

---

## Continuation Instructions
Proceed directly to M2: implement `detour/agents/base.py`, `v0_random.py`, `v1_heuristic.py`, `v2_minimax.py`, `v3_mcts.py`, and `tests/test_algorithmic_agents.py`.
