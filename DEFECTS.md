# Confirmed defects and disposition

Baseline `b066d6d527b45b503775d92c2382586e80927a33`. Resolution means the listed regression passed on the audit branch. Evidence labeled source inspection was independently inspected and is distinct from measured baseline behavior.

| ID | Severity | Baseline evidence | Resolution and permanent regression |
| --- | --- | --- | --- |
| DEF-001 | Critical | Reused symmetry on/off solver reports 4x4 `EXACT_WIN`; fresh/reference `EXACT_DRAW`. 3x3 is `EXACT_WIN`. | Fixed. `test_cross_board_cache`, both solve orders, 3/4/5 sizes, WDL/DTW, varied configurations. |
| DEF-002 | High | DTW H:0,1 with 4 plies; WDL M:L; persisted M:L paired with 4, although child DTW is 1 (2 from parent). | Fixed. `test_dtw_database_objective_consistency`, both write orders and D2 lookups; `test_legacy_database_not_used`. Legacy table retained and no longer consulted. |
| DEF-003 | Critical | Baseline V2 3x3 w=1 horizon=4 ply=1 P0=(1,1) P1=(0,1) reports candidate V:0,0 as proven draw; oracle value -1. | Fixed. `test_minimax_does_not_label_fail_high_bound_as_exact_candidate`; existing proof and score tests. |
| DEF-004 | High | Controlled evaluation score 0.75; `latest.pt` recorded 0, `best.pt` recorded 0.75. | Fixed. `test_generation_resume_best_metadata_scheduler_and_cancel`. |
| DEF-005 | High | Baseline iteration 1 buffer 8; iteration 2 buffer 16; resuming `iter_0001.pt` loaded 16. | Fixed. Each checkpoint stores an immutable replay generation ID. Historical resume forks if latest differs. Regression checks buffer size and fork. Legacy training resumption refused when generation cannot be verified. |
| DEF-006 | High | Cosine schedule T_max=1: LR 0.0001 after iteration 1; resume after iteration 2 raised LR to 0.001. | Fixed. Loaded schedule retained and LR held at eta_min after T_max; resume regression asserts LR. |
| DEF-007 | High | Cancel at beginning of gradient phase: 0 optimizer updates, iteration marked completed=1. | Fixed. A cancelled unfinished self-play generation leaves previous iteration intact; started optimizer phase finishes its requested steps before publishing (FP16 skips explicitly counted). Regression verifies cancellation counters, plus CUDA stop/resume. |
| DEF-008 | Critical | `torch.load(weights_only=False)` on both metadata and full checkpoint; harmless reducer invoked before type failure. | Fixed. Weights-only loads, supported format validation, `test_untrusted_pickle_is_rejected`. This does not make arbitrary files trustworthy; resource-exhaustion and malformed models remain possible. |
| DEF-009 | Medium | Ring cap=4, physical [4,5,6,3], cursor=3, resize cap=2 incorrectly restores [6,3] instead of [5,6]. | Fixed. `test_replay_ring_roundtrip_preserves_rng_and_latest_items`. |
| DEF-010 | Medium | Two V4 models constructed with same explicit seed had different parameters. | Fixed. `test_seed_reproduces_untrained_neural_parameters`. Saved replay RNG, Windows CPU seed reproducibility additionally checked. |
| DEF-011 | High | Two same-name benchmark entries silently aggregate into a single stats mapping. | Fixed. `test_duplicate_benchmark_participants_and_actual_budget`; explicit `--participant` identities and separate checkpoint paths. |
| DEF-012 | High | `max_nodes=1`: V3=11, V4=465, V5=64 baseline reported nodes; V5 fallback granted at least 64 nodes after spending exact budget. V3 tactical shortcut reported a rollout that did not occur. | Fixed. `test_search_node_budget_respected`; decision time measured around calls; node/sim totals exported. Wall-time remains cooperative and GPU batch or rollout completion can overrun a deadline. |
| DEF-013 | Medium | 15-simulation V4 at T=0.5 returned temperature-weighted 0.4675 for candidate with raw visits 0.4. | Fixed. `test_puct_training_policy_preserves_raw_visit_counts_at_temperature`. |
| DEF-014 | High | Baseline state accepted assignment to `current_player`, despite mutable fields used by hashes/cached legal actions; custom simultaneous goals invalidated symmetry. | Fixed. `test_state_is_immutable_and_inconsistent_terminal_status_rejected`; independent graph test. |
| DEF-015 | Medium | Baseline replay reconstruction accepted forged move ply/outcome. | Fixed. `test_replay_rejects_forged_metadata` and serialization tests. |
| DEF-016 | High | GUI Play only compared ply on results; Analyze displayed results without checking source board. | Fixed. `test_play_rejects_stale_ai_result_and_runs_human_ai_and_spectate`, `test_analyze_ignores_proof_for_replaced_board`. |
| DEF-017 | High | Source inspection: daemon training worker could still be writing during application quit. | Fixed. Cancel then join all background jobs; `test_gui_benchmark_export_and_training_cancel_shutdown`. |
| DEF-018 | Medium | Rendered 1120px header covered Settings, and train chart legends overlapped titles. | Fixed. Hardware chip fits available gap, titles shortened; resized SDL and screenshot inspection. |
| DEF-019 | High | Source inspection: CPU spawn pool used synchronous `map` without cancel token. | Fixed. `test_windows_spawn_selfplay_reproducible_and_cancellable` and guarded Windows spawn probe. |
| DEF-020 | High | Source inspection: zero self-play batch could make launch loop never advance; invalid targets accepted by ring. | Fixed. `test_invalid_training_sample_and_selfplay_arguments_rejected`; finite gradients/loss guard and actual successful steps counted. |

Other hardening: exact memo lower-bound witness preservation, larger horizon score base, recursion-limit UNKNOWN, explicit missing checkpoint errors, protected generation publication with `FileLock` and archive collision avoidance. `test_exhaustive_reachable_outcomes_and_witnesses` checks fresh/reused WDL/DTW actions for finite reachable domains; `test_stale_trainer_cannot_overwrite_new_generation` checks the writer guard.

## Unresolved validation limitations

- Power-loss/fsync behavior across multiple checkpoint aliases has not been fault injected. Each published checkpoint refers to an immutable replay file; a crash can leave an extra generation snapshot or a stale convenience export. Keep checkpoint and its matching `replay_<generation>.npz` together.
- GUI and training checks use a bounded process. No multi-hour soak, physical desktop interaction stress test, or independent CUDA FP16 hardware run was completed.
- Full mathematical verification beyond the enumerated small domains is not established. V2 game-theoretic WDL bounds are conservative; deeper searches can return `SEARCH_SUPPORTED` even for a theoretically proven position.
- Statistical strength of V4 remains unknown. The audit checkpoint matches only demonstrate functionality and are far too small to establish improvement.
