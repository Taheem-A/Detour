# Movement v2

## Movement semantics and action schema

A turn consists of one wall placement or one pawn movement. For an open cardinal edge, an empty neighbour is the destination. If the neighbour is the opponent, an open in-board square directly beyond is the destination. When the second edge is blocked or beyond the boundary, either in-board open perpendicular neighbour of the opponent is a legal diagonal landing. Each movement leaves the opponent and inventories unchanged. Goal, ply limit and no-action outcomes retain their existing precedence.

The action schema is version 2: indices 0–3 are U, D, L, R (steps or straight jumps); 4–7 are UL, UR, DL, DR (conditional diagonals); then horizontal and vertical walls in row-major order at offsets 8 and 8 + N(N−1). A(N) = 8 + 2N(N−1). `M:U` resolves using the pre-action state; `M:UL` encodes a diagonal. A displayed landing distinguishes a jump from a step.

Ruleset and schema versions must be present in serialized configuration, replay, neural and benchmark artifacts. Missing versions identify incompatible historical artifacts. Old proofs must remain in their historical database tables and be excluded from v2 queries. Historical checkpoint/replay directories are retained. Legacy gameplay is outside this milestone.

Structural wall connectivity remains ordinary graph BFS ignoring pawn occupancy. Tactical movement distance uses the new transitions with a stationary opponent. No tactical estimate is an exact game-theoretic proof. Any horizon bound must allow a maximum of two rows per move.


## Engine and notation

`GameState.movement_destinations()` maps canonical legal movement actions to their resolved landing coordinates. `resolve_movement(action)` returns a landing or None. All legality, terminal checks, immutable transitions, tactical BFS, agents, UI click mapping and animations use that resolution. The active pawn is selected by the current turn; the board highlights its actual landing squares. J plus a double ring indicates a straight jump; diamonds identify conditional diagonals. History and analysis show context-aware J:U/J:D/J:L/J:R labels. These display labels never change canonical action serialization.

| Index | Serialized action | Landing/meaning |
| ---: | --- | --- |
| 0 | M:U | Up step or straight jump |
| 1 | M:D | Down step or straight jump |
| 2 | M:L | Left step or straight jump |
| 3 | M:R | Right step or straight jump |
| 4 | M:UL | Conditional up-left |
| 5 | M:UR | Conditional up-right |
| 6 | M:DL | Conditional down-left |
| 7 | M:DR | Conditional down-right |
| 8 + r*N + c | H:r,c | Horizontal edge wall |
| 8 + (N-1)*N + r*(N-1) + c | V:r,c | Vertical edge wall |

The opponent and wall geometry are already encoded within the 12 neural input planes. The fixed v2 network configuration, with explicit schema and ruleset metadata, determines policy meaning. The complete output and mask length is 92 on 7x7. D2 reflection and player swap transform both cardinal and diagonal direction components, permitting policy augmentation and symmetry-canonical proofs.

## Artifact compatibility and preservation

| Artifact | V2 identity/format | Legacy behavior |
| --- | --- | --- |
| GameConfig and GameState JSON | movement_ruleset_version=2, action_schema_version=2 | Missing or different versions rejected |
| Zobrist, canonical keys, TT, solver memo | Rule/schema salt and config-aware key | Prior cache values unavailable to v2 |
| SQLite solved positions | solved_positions_movement_v2 | Historical solved_positions and solved_positions_v2 tables retained, never queried |
| Replay JSON | format_version=2, versioned config, validated landing on movement records | Older formats rejected; compatible replays open with the Saved Replay selector |
| Neural checkpoint | format_version=3, versioned network and game config and metadata | Format 1/2 rejected in gameplay and training |
| Replay NPZ | Both versions, action dimensions, generation ID, RNG metadata | Missing/different versions rejected |
| TrainingConfig and metrics | Both versions | Legacy serialized configs rejected |
| Benchmark JSON / CSV | Versioned config; CSV metadata on every row | Unversioned GUI reports rejected |

The original no-jump pilot is retained at `checkpoints/short_experiment_7x7_20261218_214015`. Select the original baseline checkout when using its historical artifacts. Fresh movement-v2 training creates a separately named run directory. New proof storage has no destructive migration or load of old proofs.

## Agent and solver audit

V0 samples legal indices. V1 retains its structural topology features and uses actual mobility and stationary-opponent tactical distances. Its horizon estimate allows two structural edges per turn. V2 and the exact solver prioritize the resolved landing row, while V3 matches the first tactical-route landing to a legal action. V4's output/mask/symmetry and self-play targets share the codec. V5's exact/database sources and neural fallback use v2-only artifacts.

The bound ceil(row distance/2) replaces the old one-row-per-turn proof assumption. In the no-wall, no-inventory domain, every cell has at least two structural neighbours, so a single opponent cannot immobilize a player. If both lower bounds exceed the available alternating turns, the only possible endpoint is the ply-limit draw. Outside those conditions, the shortcut is disabled.

The independent graph oracle builds explicit open edges and advances separate immutable reference positions. Fresh/reused, symmetry/non-symmetry, WDL and distance-optimal witnesses agreed in the enumerated domains. Exact claims for larger positions remain subject to the solver's proof and resource limits.

## Validation and training

- Complete suite: 152 passed in 44.70 s.
- 1,541 reachable small-board configurations checked for WDL/DTW and legal transitions, plus 2,368 structurally valid custom 2x2 graph states. Persistent and V2 label checks covered two exhaustive reachable domains and custom jump/fallback states.
- Native Windows SDL click, jump landing, saved replay and conditional diagonal verified. See the screenshots in `audit_results/`.
- Fresh CUDA 7x7/8 walls/compact/48 simulations/8 games per generation: two generations, 16 games, 60 actual optimizer updates, 1,149 samples, all 39 parameter tensors changed in each generation, and validated checkpoint resume/gameplay. Both movement types occur in positive policy targets.
- Bounded all-tier tournament: 30 complete legal games, 1,025 plies, movement v2, trained generation-2 checkpoint for V4/V5.

See [VALIDATION.md](VALIDATION.md), [BENCHMARKS.md](BENCHMARKS.md), [TRAINING_READINESS.md](TRAINING_READINESS.md) and [docs/RULES.md](docs/RULES.md). The exact overnight launch command and measured timing estimate are in the training-readiness document. The smoke does not establish sustained thermal performance, full replay-ring I/O, or playing strength; no extended or overnight training was launched.
