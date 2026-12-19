# Detour — Official Game Rules & Edge-Case Specification

**Tagline:** *Every move matters.*

Detour is an original two-player, deterministic, perfect-information, zero-sum abstract strategy game inspired by Quoridor, designed for combinatorial game theory, algorithmic search, reinforcement learning, and exact game-solving research.

---

## 1. Board & Coordinate System

- The board is a configurable **$N \times N$ square grid** ($N \ge 2$).
- **Default board size:** $7 \times 7$.
- Both **odd** and **even** board dimensions are supported.
- Coordinates are indexed `(row, col)` with $0 \le \text{row} < N$ and $0 \le \text{col} < N$:
  - `row = 0` is the **top** (North) edge.
  - `row = N - 1` is the **bottom** (South) edge.
  - `col = 0` is the **left** (West) edge.
  - `col = N - 1` is the **right** (East) edge.

---

## 2. Players, Starting Positions & Goals

There are two players: **Player 0 (P0)** and **Player 1 (P1)**.

| Property | Player 0 (P0) | Player 1 (P1) |
|---|---|---|
| Starting Row | `N - 1` (Bottom) | `0` (Top) |
| Starting Column | `(N - 1) // 2` | `N // 2` |
| Goal Row | `0` (Any square in top row) | `N - 1` (Any square in bottom row) |
| Visual Identity | Warm Amber / Gold | Cool Cyan / Teal |

### Determinism of Starting Columns

- For **odd $N$** (e.g., $N = 7$): `(N - 1) // 2 == N // 2 == 3`. Both players start in the exact center column: P0 at `(6, 3)`, P1 at `(0, 3)`.
- For **even $N$** (e.g., $N = 4$): P0 starts at `(3, 1)` and P1 starts at `(0, 2)`. This ensures:
  1. Exact 180-degree point symmetry of the initial configuration for every $N \ge 2$.
  2. No degenerate face-to-face collision on $2 \times 2$ boards at ply 0.

Configurable `starting_player` defaults to `0` (P0 moves first), and may be set to `1` for alternating-start tournaments or custom matches.

---

## 3. Turn Structure

Players alternate turns starting with `starting_player`. On each turn, the active player must execute **exactly one** legal action:

1. **Move pawn** by a legal step, straight jump, or conditional diagonal, **OR**
2. **Place one wall** on an unoccupied interior edge.

A player may never perform both actions on the same turn, and may never pass while at least one legal action exists.

---

## 4. Pawn Movement Rules

### Movement ruleset 2

- **Ordinary step:** One square orthogonally through an open edge into an unoccupied in-board square.
- **Straight jump:** When the opponent is orthogonally adjacent through an open edge, the active pawn may jump to the unoccupied in-board square directly beyond the opponent if the second edge is open. A straight jump uses the same cardinal action as an ordinary step.
- **Conditional diagonal:** Only when that straight landing is blocked by a wall or outside the board, the active pawn may land on either open perpendicular neighbour of the opponent, provided that landing is in the board and unoccupied. The active-to-opponent edge must also be open.
- When the straight landing is available, diagonals around that opponent are illegal. A separating wall prevents both jump types. Unrestricted diagonals are illegal.

All movement actions consume exactly one turn, leave inventories unchanged, and keep the opponent on their original square. The active player may choose any other legal movement or wall in place of a jump. There are no captures or chained moves.

Example: P0 at (3,3), opponent at (2,3). An open edge behind the opponent permits `M:U` to (1,3); a wall behind the opponent permits `M:UL` to (2,2) or `M:UR` to (2,4) only if the corresponding side edge is open. A wall between the two pawns prohibits all three.

---

## 5. Wall Placement Rules

- Each wall blocks movement across **one single interior edge** between two orthogonally adjacent squares:
  - **Horizontal wall `H(r, c)`** ($0 \le r < N - 1$, $0 \le c < N$): blocks the edge between `(r, c)` and `(r + 1, c)`.
  - **Vertical wall `V(r, c)`** ($0 \le r < N$, $0 \le c < N - 1$): blocks the edge between `(r, c)` and `(r, c + 1)`.
- Total interior wall slots: $2 N (N - 1)$ (for $N = 7$, $84$ slots: $42$ horizontal and $42$ vertical).
- Walls are **permanent** once placed.
- Walls **cannot overlap** an already occupied edge.
- Each player starts with a configurable finite wall inventory (`walls_per_player`, default **8**, any integer $\ge 0$).
- A player may place a wall only if their remaining wall count is $> 0$.

### Path Preservation Condition

A wall placement on an empty edge $e$ is **legal** if and only if, after adding $e$ to the set of blocked edges:

1. Player 0 retains at least one orthogonal path through unblocked edges from P0's current square to **at least one** square in `row == 0`.
2. Player 1 retains at least one orthogonal path through unblocked edges from P1's current square to **at least one** square in `row == N - 1`.

**Important:** Temporary pawn occupancy is **ignored** during structural path-preservation checks. Only walls restrict structural connectivity. Graph traversal (Breadth-First Search) verifies connectivity authoritatively.

---

## 6. Victory, Draws & Edge Cases

After the active player `p` executes a legal action (advancing `ply -> ply + 1`), terminal detection executes in the following strict priority order:

1. **Goal Reached (Immediate Win):**
   If player `p` moved onto their goal row (`row == 0` for P0, `row == N - 1` for P1), player `p` **wins immediately** (`TerminalReason.GOAL_REACHED`). This takes precedence even if `ply == max_plies`.
2. **Ply Limit Reached (Draw):**
   If neither player has won and `ply >= max_plies`, the game immediately ends in a **draw** (`TerminalReason.MAX_PLIES_REACHED`).
   - Default `max_plies` for $7 \times 7$: `200` (configurable, any positive integer).
3. **No Legal Actions (Normal-Play Immobilization Loss):**
   Can a player enter their turn with zero legal actions? **Yes.** On a 2x2 board separated into two single-column corridors, face-to-face pawns in one corridor can have no step, jump, or conditional diagonal and no walls remaining, even though structural paths still exist.
   Under Detour's **Normal Play Convention**, if the next player to move (`1 - p`) has **zero legal actions**, that immobilized player **loses immediately** and player `p` wins (`TerminalReason.NO_LEGAL_ACTIONS`).
   - This guarantees every reachable state has a mathematically well-defined outcome, prevents undefined states or infinite pass cycles, and keeps the action space cleanly restricted to movement and wall placements.

### Remaining Turn Horizon

Because `max_plies` bounds game length, the **remaining turn horizon** (`remaining_plies = max_plies - ply`) can change the game-theoretic value of an otherwise identical board layout (e.g., whether a player has enough remaining plies to reach their goal row before the draw cutoff). Therefore:

- The core engine state, equality check, Zobrist hash (horizon-aware variant), neural input tensor, transposition tables, and exact solver all account for `remaining_plies` whenever horizon constraints affect outcomes.

---

## 7. Canonical Action Space Indexing

For any board size $N$, actions map bijectively to integers $a \in \{0, \dots, 8 + 2 N (N - 1) - 1\}$:

| Action Index | Meaning |
|---|---|
| `0` | Move UP (`dr = -1, dc = 0`) |
| `1` | Move DOWN (`dr = +1, dc = 0`) |
| `2` | Move LEFT (`dr = 0, dc = -1`) |
| `3` | Move RIGHT (`dr = 0, dc = +1`) |
| `4` | Conditional UP-LEFT (`M:UL`) |
| `5` | Conditional UP-RIGHT (`M:UR`) |
| `6` | Conditional DOWN-LEFT (`M:DL`) |
| `7` | Conditional DOWN-RIGHT (`M:DR`) |
| `8 + r * N + c` | Place Horizontal wall `H(r, c)` ($0 \le r < N - 1, 0 \le c < N$) |
| `8 + (N - 1) * N + r * (N - 1) + c` | Place Vertical wall `V(r, c)` ($0 \le r < N, 0 \le c < N - 1$) |

For default $N = 7$: total action space size = $8 + 42 + 42 = 92$. Cardinal notation `M:U/D/L/R` resolves against the pre-action state. In a contextual display, `J:U` denotes a straight jump; serialized replays retain the canonical action and landing coordinate. Versions are required for persisted configuration, replay, checkpoint and buffer artifacts.

---

## 8. Exact Board Symmetries ($D_2$ Group)

Detour's rules are strictly invariant under the 4-element dihedral symmetry group $D_2$:

1. **Identity (`SYM_IDENTITY`)**: no change.
2. **Horizontal Reflection (`SYM_FLIP_H`)**: $(r, c) \mapsto (r, N - 1 - c)$; swaps `LEFT ↔ RIGHT`, maps `H(r, c) -> H(r, N-1-c)` and `V(r, c) -> V(r, N-2-c)`. Players unchanged.
3. **Vertical Reflection + Player Swap (`SYM_FLIP_V_SWAP`)**: $(r, c) \mapsto (N - 1 - r, c)$ and swaps P0 ↔ P1 (positions, wall inventories, active player); swaps `UP ↔ DOWN`, maps `H(r, c) -> H(N-2-r, c)` and `V(r, c) -> V(N-1-r, c)`.
4. **180° Rotation + Player Swap (`SYM_ROT180_SWAP`)**: composition of `SYM_FLIP_H` and `SYM_FLIP_V_SWAP`.

Every transformation preserves action legality, shortest-path distances, remaining turn horizon, and the exact game-theoretic value from the active player's perspective.
