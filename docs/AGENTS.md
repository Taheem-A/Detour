# Detour — AI Agent Descriptions (V0 – V5)

All six agents implement the unified `Agent` interface (`detour/agents/base.py`) and return an `AgentDecision` carrying:

- `action`: chosen legal action
- `proof_status`: explicit epistemic badge (`PROVEN_WIN`, `PROVEN_LOSS`, `PROVEN_DRAW`, `SEARCH_SUPPORTED`, `NEURAL_ESTIMATED`, `HEURISTIC_ESTIMATED`, `RANDOM`)
- `value_estimate`: expected outcome in `[-1.0, +1.0]` from the active player's perspective
- `search_depth`, `nodes_explored`, `simulations`, `decision_time_s`
- `principal_variation`, top `candidates`, `solver_status`, and `is_untrained_model`

---

## V0 — Random (`detour.agents.v0_random.RandomAgent`)

- **Strategy:** Selects uniformly at random from `state.legal_actions()` using a seeded `random.Random`.
- **Epistemic Status:** `RANDOM`.
- **Role:** Rules correctness verification, throughput baseline, and Elo anchor (`1000.0`).

---

## V1 — Heuristic (`detour.agents.v1_heuristic.HeuristicAgent`)

- **Strategy:** 1-ply lookahead evaluating every legal successor with `HeuristicEvaluator.evaluate_raw`.
- **Interpretable Graph-Theoretic Features:**
  1. **Structural Shortest-Path Differential (`2.60`)**: `opp_dist - my_dist` via bitboard BFS.
  2. **Pawn-Aware Distance Penalty (`0.45`)**: uses stationary-opponent movement-v2 tactical BFS, which can shorten paths via jumps or lengthen them through blockades.
  3. **Turn Tempo (`±0.55`)**: values initiative in equal-length races.
  4. **Wall Inventory Differential (`0.70`)**: scaled by remaining race length.
  5. **Path Redundancy (`0.35`)**: inverse mean detour incurred when blocking edges on a player's shortest path.
  6. **Bottleneck Vulnerability (`0.45`)**: counts bridges and deep-detour (`>= +2` step) cut edges on each player's shortest path, weighted by whether the adversary still possesses walls.
  7. **Immediate Mobility (`0.25`)**: counts legal resolved landings (penalizes immobilization risks).
  8. **Immediate 1-Ply Tactical Threats (`2.20`)**: strongly rewards one-turn finishes via steps, jumps or diagonals.
  9. **Remaining-Horizon Reachability (`4.00`)**: uses ceil(structural distance / 2) as an optimistic turn bound against `remaining_plies`; pulls scores toward `0.0` in double-unreachable draw zones.
- **Limitations:**
  - Static 1-ply lookahead cannot foresee multi-wall trapping sequences, tempo sacrifices, or deep zugzwang.
  - Only marks `PROVEN_WIN` if a 1-ply move terminates in immediate victory; all other evaluations remain `HEURISTIC_ESTIMATED`.

---

## V2 — Minimax (`detour.agents.v2_minimax.MinimaxAgent`)

- **Strategy:** Negamax with alpha-beta pruning, iterative deepening, collision-free horizon-aware transposition table (`EXACT`, `LOWER`, `UPPER` bounds with ply-normalized mate scores), and tactical move ordering.
- **Move Ordering Hierarchy (never prunes legal moves):**
  1. Transposition-table best move (hash/PV move)
  2. Pawn moves prioritizing goal arrival and resolved landing progress
  3. Walls lying directly on the opponent's shortest path (`O(1)` bitboard mask check)
  4. Killer wall moves at current search ply
  5. Walls adjacent to the opponent's pawn
  6. Remaining legal walls
- **Epistemic Soundness:** Tracks `is_proven` separately from score. A root decision is marked `PROVEN_*` **only** when every decisive branch terminated in true game-over outcomes (never heuristic leaf cutoffs).
- **Safe Cancellation:** Checks `CancelToken`, `max_nodes`, and `time_limit_s` periodically; if interrupted mid-iteration, discards partial iteration results and returns the last completed depth's best move.

---

## V3 — Monte Carlo Tree Search (`detour.agents.v3_mcts.MCTSAgent`)

- **Strategy:** Conventional UCT tree search ($Q(s,a) + c \sqrt{\ln N(s) / N(s,a)}$) with reproducible RNG and exact alternating-player value backpropagation.
- **Configurable Rollout Policies:**
  - `shortest_path` *(default)*: epsilon-greedy stationary-opponent tactical shortest-path racing with occasional tactical wall placement along the opponent's shortest path.
  - `random`: uniform random playouts.
  - `heuristic`: short guided rollouts evaluated with `HeuristicEvaluator.evaluate_fast`.
- **Epistemic Status:** `PROVEN_WIN` for immediate 1-ply wins; otherwise `SEARCH_SUPPORTED`.

---

## V4 — Neural MCTS (`detour.agents.v4_neural_mcts.NeuralMCTSAgent`)

- **Strategy:** AlphaZero-inspired PUCT tree search:
  $$\text{PUCT}(s, a) = Q(s, a) + c_{\text{puct}} \cdot P_\theta(s, a) \cdot \frac{\sqrt{N(s)}}{1 + N(s, a)}$$
  guided by `DetourResNet` legal-masked policy priors $P_\theta$ and value estimates $v_\theta \in [-1, +1]$.
- **Search Features:** Exact immediate terminal wins, exclusion of avoidable immediate opponent goal arrivals, lazy legal successor materialization, shared PUCT statistics with self-play, configurable category-balanced training root noise, and virtual-loss batched leaf evaluation (`eval_batch_size`), optional Dirichlet root noise during training, temperature-controlled move sampling, exact terminal leaf overrides, and visit-count policy target extraction.
- **Untrained Model Disclosure:** Whenever initialized without a trained checkpoint (`is_trained == False`), `decision.is_untrained_model` is `True`, the GUI renders a prominent warning badge `"UNTRAINED MODEL (RANDOM WEIGHTS)"`, and decision notes explicitly state that random weights are not a strong AI.

---

## V5 — Hybrid (`detour.agents.v5_hybrid.HybridAgent`)

- **Decision Hierarchy:**
  1. **Persistent `SolvedPositionDB` lookup** — exact proven move overrides all search/neural evaluations immediately.
  2. **Graph-tactical 1-ply check** — immediate goal wins or immobilization traps (`PROVEN_WIN`).
  3. **Tractable Live Exact Solving** — invokes `ExactSolver` with a bounded fraction of the move budget on small boards (`N <= 3`), tight horizons (`remaining_plies <= 8`), or low-wall endgames. If proven, the exact move takes strict precedence.
  4. **Strongest Search Fallback** — if exact proof returns `UNKNOWN` or is skipped:
     - Uses **V4 Neural PUCT MCTS** when a *trained*, board-size-compatible checkpoint is loaded (`NEURAL_ESTIMATED`).
     - Otherwise falls back to **V2 Alpha-Beta Iterative Deepening** (`SEARCH_SUPPORTED`), deliberately refusing to rely on untrained random neural weights.
- **Empirical Honesty:** V5's strength relative to V1–V4 depends on board size, computational budget, exact-database coverage, and checkpoint quality, and must be established via equal-budget tournaments rather than assumed.
