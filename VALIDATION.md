# Independent validation record

## Movement v2 independent validation (baseline e5b6910)

The graph oracle builds explicit undirected adjacency sets from the wall slots, computes ordinary neighbours and straight or conditional diagonal landings independently, and removes candidate edges to check structural connectivity. The reference minimax traverses its own immutable position records and independent successors, without production movement generation, terminal detection, symmetry canonicalization, alpha-beta pruning or heuristic values. The optimized solver is compared against this oracle for WDL, optimal action sets and fastest-win/slowest-loss distance.

| Configuration | Reachable states including terminals | Checks |
| --- | ---: | --- |
| 2x2, 1 wall/player, maximum 5 plies | 76 | Graph legality and landings, successors, terminal status, fresh/reused exact WDL/DTW, symmetry on/off, persistent DB and V2 proof labels |
| 3x3, no walls, maximum 7 plies | 106 | Same solver checks, plus graph traversal with alternate starting player |
| 3x3, 1 wall/player, maximum 4 plies | 1,359 | Graph rules, fresh/reused WDL and DTW with and without symmetry, all optimal actions and memo witnesses |
| 2x2, all 16 wall layouts, distinct valid pawn arrangements, inventories 0/1, both movers and plies 0–3 | 2,368 structurally valid custom states | Structural validation, legal action sets, transitions, terminal status; invalid structural arrangements rejected |

Totals of the first three solver domains: 1,541 reachable states. Additional custom tactical states include immediate wins and rotated/reflected movement equivalents, board-boundary and wall-behind diagonal fallback, and symmetry-transformed exact results. Persistent witnesses and V2 mathematical labels were checked in the first two exhaustive domains and selected tactical states. The independent oracle also confirmed the changed initial 3x3 opening values at horizon 8: zero walls is a loss in 4 plies, and one wall/player is a loss in 8 with H(0,1) as the unique longest-resistance move.

The no-wall horizon-draw optimization is sound using ceil(row distance / 2) because each action advances at most two rows, and no player can be immobilized on an open grid with degree at least two. Structural wall legality is unchanged. Tests include a 2x2 no-action corridor and the former 3x3 trap that now permits a winning diagonal. Scope is limited to these finite configurations and documented proof assumptions.

### Complete automated suite

**152 passed in 44.70 s**, no failures or skips. All 132 baseline test cases were retained (with explicitly revised expectations for superseded movement fixtures), and 20 cases were added. Raw output: `audit_results/movement_v2_pytest.txt`.

### Native desktop and neural validation

- Native Windows SDL (`windows` driver, pygame-ce 2.5.8) rendered the existing desktop, processed an ordinary move followed by a two-square winning jump, saved/reopened the replay, and processed a winning conditional diagonal in Analyze. Event-driven interactions and visual screenshots are retained in `audit_results/movement_v2_desktop_*.png`. Headless SDL regressions also exercise the GUI modes, worker cancellation, analysis, benchmarks and training.
- Actual CUDA BF16 on Windows 11, Intel Core Ultra 9 275HX (24 threads), NVIDIA RTX 5070 Ti Laptop GPU, 31.43 GiB RAM. Two generations, separate checkpoint reload and resume, independent sample/trajectory checks and trained checkpoint gameplay succeeded. See [BENCHMARKS.md](BENCHMARKS.md).
- The actual historical 20-generation no-jump pilot's `latest.pt` and `replay_buffer.npz` were opened only for compatibility inspection and both raised actionable incompatibility errors. All 45 files had identical SHA-256 hashes before and after installing the movement branch in the original local checkout. The new smoke directory was copied byte-for-byte into that checkout and loaded successfully on CUDA with its generation-matched 1,149-sample replay and 92-action policy. Old proof tables remain physically present and quarantined.

---

## Previous no-jump audit (historical)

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
