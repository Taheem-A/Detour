# Detour — Exact Mathematical Solver Guide

## 1. Mathematical Guarantees

`detour.solver.ExactSolver` is completely independent of heuristic weights and neural networks. Given any valid `GameState` (including its `remaining_plies` horizon), it returns one of four outcomes from the active player's perspective:

- **`EXACT_WIN`**: Mathematically proven forced win under optimal play.
- **`EXACT_LOSS`**: Mathematically proven forced loss under optimal play.
- **`EXACT_DRAW`**: Mathematically proven forced draw under optimal play.
- **`UNKNOWN`**: Resource budget (`max_nodes`, `time_limit_s`, or `CancelToken`) exhausted before proof completion.

**Soundness Rules:**
1. Unproven results are **never** rounded or guessed into `EXACT_*` outcomes and are **never** written to `SolvedPositionDB`.
2. Exact $D_2$ symmetry canonicalization reduces state space up to 4x while preserving exact horizon and optimal action mappings.
3. Horizon-draw early pruning activates **only** when `NO_LEGAL_ACTIONS` immobilization is provably impossible (`board_size >= 3`, zero placed walls, zero remaining walls — every vertex has graph degree $\ge 2$). The lower bound is ceil(abs(row - goal row)/2) movement turns, because the greatest possible vertical displacement is two.
4. Validated against the original independent unpruned reference solver and the additional WDL/witness/DTW oracle in `tests/test_pretraining_solver_audit.py`; see [VALIDATION.md](../VALIDATION.md) for the movement-v2 finite domains.

---

## 2. Original implementation small-board results (historical)

These baseline results predate both the cache audit and movement v2, and describe the historical no-jump game. Current movement-v2 results and finite domains are in [VALIDATION.md](../VALIDATION.md).

| Board | Walls / Player | Max Plies | Exact Opening Outcome (P1) | Optimal Opening | Exact DTW | Nodes Explored | Solve Time |
|---|---|---|---|---|---|---|---|
| `2 × 2` | 0 | 10 | **EXACT_WIN** | `M:U` | 1 ply | 16 | < 1 ms |
| `2 × 2` | 1 | 10 | **EXACT_WIN** | `M:U` | 1 ply | 60 | 1 ms |
| `2 × 2` | 2 | 10 | **EXACT_WIN** | `M:U` | 1 ply | 82 | 2 ms |
| `3 × 3` | 0 | 4 – 20 | **EXACT_WIN** | `M:U` | 3 plies | 15 – 115 | < 2 ms |
| `3 × 3` | 1 | 6 | **EXACT_WIN** | `M:U` | 5 plies | 532 | 9 ms |
| `3 × 3` | 1 | 8 | **EXACT_WIN** | `M:U` | 5 plies | 1,354 | 24 ms |
| `3 × 3` | 2 | 8 | **EXACT_WIN** | `M:U` | — | 2,104 | 40 ms |
| `3 × 3` | 3 | 8 | **EXACT_DRAW** | `M:U` | — | 4,656 | 103 ms |
| `4 × 4` | 0 | 8 – 12 | **EXACT_WIN** | `M:U` | — | 19 | < 1 ms |
| `4 × 4` | 1 | 8 | **EXACT_WIN** | `M:U` | — | 1,240 | 22 ms |
| `5 × 5` | 0 | 12 – 20 | **EXACT_WIN** | `M:U` | — | 26 | < 1 ms |

### Historical no-jump observations
- **First-Player Tempo Advantage:** On unwalled boards (`2×2` through `5×5`) with sufficient ply horizon, the first player wins unconditionally by marching straight toward their goal row (`M:U`).
- **Wall Inventory Transition:** On `3×3` with `max_plies = 8`, adding 1 defensive wall per player extends exact Distance-To-Win from **3 plies** to **5 plies**, and reaching **3 walls per player** shifts the exact game-theoretic outcome from a **forced first-player win** to a **forced exact draw** (the defender can delay the attacker past the 8-ply draw horizon).
- **Tractability Boundary:** Full `7×7` with 8 walls per player has action space 88 and game trees far beyond exhaustive single-machine solving; on such states, `ExactSolver` cleanly returns `UNKNOWN` once budgeted nodes/time expire.

---

## 3. Usage (CLI & GUI)

```powershell
# Solve 3x3 with 1 wall, compute exact DTW, list all optimal openings, and store in SQLite DB
.\launch_detour.ps1 solve --board-size 3 --walls 1 --max-plies 8 --dtw --all-optimal

# Solve a serialized custom GameState JSON file
.\launch_detour.ps1 solve --state-json path\to\position.json --max-nodes 500000 --time-limit 15
```

Or open the **Analyze & Solve** screen inside the desktop GUI to edit boards interactively and inspect exact proofs alongside V1–V5 evaluations.

## 4. Persistent proof database compatibility

The corrected solver uses configuration-aware canonical keys, including board size and remaining horizon. WDL and DTW memo entries remain independent. When a database record contains a DTW-optimal witness, a WDL-only calculation cannot replace the witness and keep the old distance. The previous `solved_positions` and `solved_positions_v2` tables are retained and never queried for movement v2. New proofs use the `solved_positions_movement_v2` table and keys containing both movement and action-schema versions. Re-solve prior positions under the current rules.
