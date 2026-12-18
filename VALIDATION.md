# Independent validation record

## Repository and environment

- Remote `main` and HEAD were exactly `b066d6d527b45b503775d92c2382586e80927a33` at start. Original checkout `C:\Projects\Detour` was clean and already contained checkpoints, data, and `solved_db/solved_positions.sqlite`.
- Isolated audit branch `audit/pre-training-validation` in a fresh clone under the Codex workspace. Runtime tests used the pre-existing dependency environment; an ignored local virtual environment references its installed packages. The original source and data were not edited.
- Windows 11 `10.0.26300`, Intel Core Ultra 9 275HX, 24 logical CPUs (baseline platform description and hardware snapshot), 33,752,997,888 bytes RAM (31.43 GiB). NVIDIA GeForce RTX 5070 Ti Laptop GPU 12,227 MiB, driver 616.92, CUDA driver 13.4, PyTorch CUDA runtime 13.0. Python 3.14.7, torch 2.14.1+cu130, numpy 2.5.5, pygame-ce 2.5.8/SDL 2.32.10, psutil 7.2.2, pytest 9.2.0. A CUDA tensor arithmetic operation returned the expected `[2.0, 2.0]`; BF16 supported.

## Baseline

`python -m pytest -v` — **87 passed in 28.99 s**, zero skips/failures. Seven original commits M0–M7 inspected, original PROGRESS.md claims recorded. Independent probes then reproduced DEF-001, DEF-002, DEF-003 and the training/benchmark defects listed in [DEFECTS.md](DEFECTS.md). Baseline regression runs used the original source with isolated temporary artifacts.

## Independent state enumeration

| Domain (P0 opens unless noted) | Reachable states (including terminals) | Comparison |
| --- | ---: | --- |
| 2×2, 1 wall/player, horizon 5 | 65 | Independent graph rules and WDL/DTW oracle |
| 3×3, no walls, horizon 7 | 68 | Independent WDL/DTW oracle; graph reference also exercised P1 opening |
| 3×3, 1 wall/player, horizon 4 | 1,259 | Graph rules plus WDL/DTW oracle |
| 3×3, 1 wall/player, horizon 5 | 2,212 | Supplemental probe with reused solver and V2 candidate proof comparisons |

For the first three domains, the permanent test compares both fresh and reused `ExactSolver` instances with and without symmetry and with/without DTW. For each nonterminal state it verifies the returned optimal witness, complete optimal-action set, exact distance where non-draw, and cached witness. Oracle recurrence maximizes WDL and minimizes winning distance or maximizes losing distance. It does not use alpha-beta or symmetry. The independent graph oracle builds edge sets from H/V bits, enumerates legal movements/walls, and compares structural/pawn-aware BFS and terminal precedence. The finite checks establish the stated domains, not arbitrary board sizes/horizons.

## Training and desktop checks

- Fixed-seed Windows spawn with two workers and four games (3×3 w=1, horizon 8, 4 simulations) repeated 28 samples, outcomes P0=2/P1=1/draw=1 and identical arrays. Pre-cancel returned no samples and `cancelled=True`. Permanent two-game repetition included in pytest.
- Scripted 3×3 one-game self-play with five legal plies verifies exact active-player values +1,-1,+1,-1,+1 and raw policy/legality mask.
- CUDA bounded workouts, parameter update, finite losses, generation checkpoint/replay validation and real V4-vs-V4 complete games are detailed in [BENCHMARKS.md](BENCHMARKS.md).
- SDL headless GUI tests exercised all routes, human movement and wall, HvAI, full AIvAI game, saved replay reconstruction, board config/resizing, analyze exact solver, stale result rejection, benchmark execution/export, training cancel + joined shutdown, two selected V4 checkpoint participants, and Settings persistence + CPU/CUDA profiler. Screens visually checked in dummy-rendered 1120×720 and 1440×900 captures. Native physical desktop interaction and extended stress are pending.

## Final automated result

**132 passed in 39.27 s** (0 failed, 0 skipped), using `python -m pytest -v --tb=short` on code/test commit `2327a97`. This adds 45 test cases to the baseline 87. No existing tests were removed or weakened.
