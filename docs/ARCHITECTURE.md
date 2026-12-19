# Detour — System Architecture & Technical Specification

## 1. Design Principles

1. **Single Authoritative Engine**: `detour.engine` implements all rules, legality checks, graph traversal, hashing, serialization, and replays using **Python standard library only** (zero dependencies on `pygame-ce`, `torch`, or `numpy`).
2. **Clean Layer Isolation**:
   - `detour.engine` — pure rules & bitboard graph engine.
   - `detour.agents` — unified `Agent` protocol and all 6 AI implementations (V0–V5).
   - `detour.solver` — independent exact game-theoretic solver, naive reference verifier, and SQLite solved-position store.
   - `detour.neural` — PyTorch policy-value residual CNN, state encoder, replay buffer, Windows-safe self-play, and training pipeline.
   - `detour.benchmark` — headless tournament runner, Elo/Wilson statistics, hardware profiler, CSV/JSON exporters.
   - `detour.gui` — 60 FPS minimalist desktop application built on `pygame-ce` with background worker threads so AI search, solving, benchmarking, and training never freeze the UI.
   - `detour.cli` — comprehensive headless CLI for every research and gameplay workflow.
3. **Epistemic Honesty**: Every decision carries an explicit `ProofStatus` (`PROVEN_WIN`, `PROVEN_LOSS`, `PROVEN_DRAW`, `SEARCH_SUPPORTED`, `NEURAL_ESTIMATED`, `HEURISTIC_ESTIMATED`, `RANDOM`) and `is_untrained_model` flag. Heuristic or neural estimates are never presented as mathematical proofs.

---

## 2. Core Engine Data Structures (`detour.engine`)

- **Immutable `GameState`**: Frozen dataclass / slots object containing:
  - `config: GameConfig` (`board_size`, `walls_per_player`, `max_plies`, `starting_player`, `movement_ruleset_version`, `action_schema_version`)
  - `positions: tuple[tuple[int, int], tuple[int, int]]`
  - `walls_remaining: tuple[int, int]`
  - `h_walls: int` — `(N-1)*N`-bit cell-aligned bitmask (`bit = r * N + c`)
  - `v_walls: int` — `N*(N-1)`-bit compact bitmask (`bit = r * (N-1) + c`), paired with `v_cell_walls: int` (cell-aligned bitmask for O(1) bitboard BFS shifts)
  - `current_player: int` (`0` or `1`)
  - `ply: int`
  - `outcome: Outcome` (`ONGOING`, `WIN_P0`, `WIN_P1`, `DRAW`)
  - `terminal_reason: TerminalReason`
  - `zobrist_board_hash: int` — 64-bit deterministic Zobrist key of board position, walls, inventories, and side to move (horizon-free)
  - `zobrist_full_hash: int` — 64-bit deterministic Zobrist key including `remaining_plies`
- **Movement resolution**: `GameState.movement_destinations` and `resolve_movement` share the same transition generator as terminal detection, legal masks and immutable successor construction. Cardinal actions may travel two squares; conditional diagonal actions are indices 4–7. Wall indices start at 8.
- **Two path metrics**: Structural shortest paths ignore pawn occupancy and support wall legality and topology features. Tactical shortest paths with `respect_opponent=True` use movement-v2 transitions with the opposing pawn held fixed, estimating movement turns.
- **Bitboard BFS & Exact Shortest-Path Edge Filtering**:
  - Whole-board BFS expansion uses 6 integer bit operations per wave, computing shortest distances and parent masks in microseconds.
  - For legal wall generation, we extract one shortest path $P_0$ for P0 and one shortest path $P_1$ for P1. Any empty edge $e \notin E(P_0)$ is mathematically guaranteed not to disconnect P0; full bitboard reachability runs only for edges lying on $E(P_0)$ or $E(P_1)$. This yields exact legality with ~7–10x fewer BFS traversals.

---

## 3. AI Agent Hierarchy (`detour.agents`)

| Tier | Class | Algorithm & Role |
|---|---|---|
| **V0** | `RandomAgent` | Seeded uniform random over legal actions; correctness & throughput baseline. |
| **V1** | `HeuristicAgent` | Interpretable 1-ply / strategic graph feature evaluator (shortest paths, wall advantage, path redundancy / alternative routes, articulation bottlenecks, mobility, vulnerability to opponent walling, immediate tactical wins/traps). |
| **V2** | `MinimaxAgent` | Negamax with alpha-beta pruning, iterative deepening, horizon-aware transposition table (`EXACT`/`LOWER`/`UPPER` bounds + best-move storage), tactical + history/killer move ordering, configurable depth/node/time limits, and clean cancellation. |
| **V3** | `MCTSAgent` | Conventional UCT MCTS with configurable exploration constant $c$, simulation/time budgets, reproducible RNG, alternating zero-sum value backpropagation, and configurable rollout strategies (`random`, `epsilon_greedy_shortest_path`, `heuristic`). |
| **V4** | `NeuralMCTSAgent` | AlphaZero-style PUCT MCTS guided by `DetourResNet` policy logits (masked to legal actions) and value estimates, supporting Dirichlet root exploration noise, temperature sampling, virtual-loss batched GPU evaluation, and clear untrained-model disclosure. |
| **V5** | `HybridAgent` | Dynamic multi-tier controller: (1) checks persistent solved-position DB and bounded live exact solver when state complexity/budget permits; (2) executes immediate graph-tactical mate/trap checks; (3) delegates remaining positions to strongest available search (V4 trained neural MCTS if checkpoint available, else V2 alpha-beta or V3 MCTS). Exact proofs always override probabilistic estimates. |

---

## 4. Neural Network & Self-Play RL (`detour.neural`)

### Input Tensor Encoding: `(12, N, N)` float32

| Channel | Feature |
|---|---|
| 0 | Active player pawn position (one-hot) |
| 1 | Opponent pawn position (one-hot) |
| 2 | Horizontal blocked edges (`H(r, c)` placed at `(r, c)`) |
| 3 | Vertical blocked edges (`V(r, c)` placed at `(r, c)`) |
| 4 | Active player goal row mask (`1.0` on goal row) |
| 5 | Opponent goal row mask (`1.0` on opponent goal row) |
| 6 | Active player remaining walls normalized (`walls[cur] / max(1, initial_walls)`) |
| 7 | Opponent remaining walls normalized (`walls[opp] / max(1, initial_walls)`) |
| 8 | Side-to-move indicator (`1.0` if P0, `0.0` if P1) |
| 9 | Remaining turn horizon normalized (`remaining_plies / max_plies`) |
| 10 | Game config: initial walls normalized (`min(1.0, initial_walls / 20.0)`) |
| 11 | Game config: max plies normalized (`min(1.0, max_plies / 400.0)`) |

### Architecture Justification (`DetourResNet`)

- Compact residual CNN with stem `3×3 Conv -> BatchNorm -> ReLU`, $B$ residual blocks (default `compact`: 4 blocks × 64 channels; `standard`: 6 blocks × 96 channels; `large`: 10 blocks × 128 channels) preserving spatial grid resolution $N \times N$.
- **Why ResNet CNN**: Detour walls and shortest-path corridors exhibit strong local spatial structure (chokepoints, walls extending across columns, pawn-wall adjacency) while global path planning emerges across receptive fields ($B=4$–$6$ gives receptive field $9\times 9$ to $13\times 13$, spanning the entire $7\times 7$ board).
- **Policy Head**: `1×1 Conv (2 ch) -> BN -> ReLU -> Linear(2*N*N, action_space_size)` returning 8 + 2N(N-1) unnormalized logits masked with $-\infty$ on illegal actions before softmax.
- **Value Head**: `1×1 Conv (1 ch) -> BN -> ReLU -> Linear(N*N, 64) -> ReLU -> Linear(64, 1) -> tanh` predicting expected game outcome in `[-1, +1]` from the active player's perspective.

### Hardware & Training Strategy

- Self-play runs game logic on CPU with batched GPU inference (or optional CPU inference when batch size = 1 is faster — explicitly measured by `detour.benchmark.profiler`).
- The guided research workflow adds shared lazy PUCT, versioned expert data and held-out supervision, learner-only mixed-opponent generation, paired gauntlets, tactical checks, immutable champion selection and optional retention. See [the overhaul report](NEURAL_TRAINING_OVERHAUL.md).
- Training uses `torch.amp.autocast` (FP16/BF16 on CUDA when supported, clean FP32 fallback on CPU), AdamW optimizer, cosine/step LR schedule, L2 weight decay, cross-entropy policy loss + MSE value loss, 4x $D_2$ symmetry augmentation, ring replay buffer, checkpoint save/resume, and periodic evaluation matches against frozen baseline agents.

---

## 5. Exact Mathematical Solver (`detour.solver`)

- Exact zero-sum negamax with strict alpha-beta bounds `[-1, +1]`, horizon- and ruleset-aware collision-free canonical tuple memoization, $D_2$ horizontal-flip + vertical-flip-swap canonicalization, and optional Distance-To-Win (DTW) tracking.
- **Soundness Guarantee**: Every memoized entry stores `(lower_bound, upper_bound)` and exact horizon; if any required branch exhausts node/time budget before proving a cutoff, the solver propagates `UNKNOWN` rather than caching or returning an unproven bound.
- Validated against an independent naive brute-force minimax reference solver (`reference_solver.py`) on small board configurations (`2×2`, `3×3`, restricted-wall `4×4`).
- Optional SQLite database (`database.py`) stores v2 proofs in `solved_positions_movement_v2` and persists proven positions keyed by `(board_size, walls_per_player, canonical_state_key, remaining_plies)` for instant lookup by `V5 Hybrid` and research analysis.

---

## 6. Desktop Application (`detour.gui`)

- Minimalist dark obsidian & alabaster-slate aesthetic with warm amber (P0) and crisp teal (P1) visual accents, subtle pawn glide animations, ghost wall placement previews, red flash feedback on illegal walls, optional dual structural shortest-path overlays, resolved landing highlights (double-ring J for straight, diamond for diagonal), contextual jump notation and saved replay playback, and crisp vector/anti-aliased rendering.
- **Screens**: `Main Menu`, `Play / Spectate`, `Analyze & Exact Solver`, `Train Studio`, `Benchmarks`, `Settings`.
- All AI moves, solver proofs, tournaments, and RL training execute on background threads with thread-safe state snapshots and `CancelToken` interruption.
