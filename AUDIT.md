# Independent engineering audit

**Baseline** `b066d6d527b45b503775d92c2382586e80927a33` (main at audit start).  
**Branch** `audit/pre-training-validation`  
**Decision** Bounded local CUDA training and validation are demonstrated. An overnight run remains conditional on a longer pilot, completed code review, and an explicit launch decision.

## Scope and method

The audit used a fresh clone and the existing read-only dependency environment at `C:\Projects\Detour\.venv`. The original checkout was clean, at the baseline, and contained saved checkpoints and a solved-position SQLite database. No existing checkpoint or training data was modified. The first complete baseline run was **87 passed in 28.99 s**, confirming the reported count while both supplied defects independently reproduced.

The reference checks use unpruned minimax with explicit WDL and fastest-win/slowest-loss distance, an independent adjacency-set/queue BFS legality oracle, and real complete matches. The oracle uses the production transition representation after independently checking legal action sets and terminal conditions. Results establish correctness over the enumerated finite domains and sampled workflows.

## Findings and severity

| Finding | Severity | Evidence and resolution |
| --- | --- | --- |
| DEF-001 exact cache board contamination | Critical | 3x3 then 4x4 with one remaining ply returned a false `EXACT_WIN` with one memo hit, with or without symmetry. Full configuration and horizon now identify memo entries. |
| DEF-002 persistent action/DTW inconsistency | High | `H:0,1`, loss in 4, overwritten by `M:L`, loss in 2, while distance remained 4. SQLite now keeps the action and distance from the same proof, preferring DTW records. Legacy rows are quarantined in the original table. |
| DEF-003 V2 bound labelled exact | Critical | A 3x3 state with P0=(1,1), P1=(0,1), P1 to move, ply 1/4, walls (1,1), reported `V:0,0` as `PROVEN_DRAW`; oracle shows loss for that action. Separate negated mathematical WDL intervals now propagate through cutoffs and TT. |
| DEF-004–007 training generations and continuation | High | Baseline run reproduced latest-best score 0 vs best 0.75; older checkpoint loaded 16 samples instead of 8; resumed LR rose from 0.0001 to 0.001; zero-update cancellation advanced iteration. Generation-matched snapshots, metadata ordering, clamped schedule and complete iteration boundaries address these. |
| DEF-008 unsafe checkpoint deserialization | Critical | Both baseline inspection/loading used unrestricted `torch.load` and invoked a harmless custom pickle reducer. Both now use `weights_only=True` and validate format versions. |
| DEF-009–010 replay ring and RNG | Medium | Wrapped ring restored wrong newest items when resized; seeded V4 networks initialized different parameters. Ring cursor, chronological resize, sampling RNG and seeded initialization corrected. |
| DEF-011–013 benchmark identity, budgets, policy | High | Duplicate names silently merged stats; `max_nodes=1` yielded V3=11, V4=465, V5=64 reported nodes; V4 non-unit temperature returned a modified policy (0.4675 vs raw 0.4). Unique named entries, bounded search accounting, and raw visit targets now tested. |
| DEF-014–015 state and replay integrity | High | Public mutable state fields affected hash/legality coherence; simultaneous goals contradicted swap symmetry; forged ply/outcome metadata was accepted. Immutable state fields and validated custom/deserialized states and replays now reject these cases. |
| DEF-016–019 desktop control and CPU worker lifecycle | High/Medium | Search results could apply to a reset same-ply board or an edited position; daemon shutdown could interrupt saving; hardware badge covered Settings at 1120px; multiprocessing waited without cancellation. State identity, cancellation/join, responsive header and interruptible pool implemented. |
| Additional training hardening | High | Missing/incompatible optimizer/scheduler states surface an error; FP16 scaler state retained; malformed samples and invalid positive counts rejected; non-finite losses/gradients stop publication; run lock prevents stale concurrent writers. |

Detailed statuses and test locations are in [DEFECTS.md](DEFECTS.md). The two original confirmed defects were reproduced before any solver changes, and the V2 issue was reproduced using an unpruned independent solver at the same baseline.

## Mathematical and research assessment

- **Engine** movement, edge walls, structural and pawn-aware BFS, goal-before-horizon-before-immobilization, exact legal action sets, serialization and symmetry were independently checked over reachable small states. Game state equality includes the full config, ply and structural fields; Zobrist is an accelerator with exact equality checks. Hashes are 64-bit and are not collision-free by themselves.
- **V2** node score and WDL proof are separate. A cutoff can narrow a WDL interval; it cannot imply a draw/loss without enough upper and lower evidence. Root witnesses must establish the proven outcome. Full-depth and budget-limited results are exercised; exact mate-distance optimality of V2 is not a research guarantee.
- **V3/V4** edge values use the parent mover perspective and terminal/rollout values are converted from P0 or current-player perspective once. PUCT virtual loss is per wave, temporarily applied then removed. Legal masked policies and raw visit targets are independently sampled. Tactical V3 wins use one-ply terminal evidence and zero rollout simulations.
- **Exact/V5** separate WDL and DTW memo maps; reused and fresh caches across multiple sizes, both symmetry modes, all optimal witnesses and persistent mapped actions were tested. Fail-low updates preserve prior lower-bound witnesses. Partial PVs contain only exact cached continuations. Unknown/cancelled proof results are excluded from DB; V5 falls back under remaining budget.
- **RL** active-player encoding and target sign checks include a scripted complete game. CPU spawn, safe load, replay ring persistence, training and generation-matched resume were executed. Losses, actual optimizer changes, CUDA BF16 and checkpoint-to-checkpoint play were measured. FP16 GradScaler path is implemented and state-preserving, but was not exercised on non-BF16 CUDA hardware.
- **Benchmark** names identify participants independently of engines. Time is measured around each actual decision; node and simulation totals are agent-specific measures and cannot be interpreted as equal FLOPs. Seeds reproduce fixed-budget CPU samples tested here; time-limited searches and CUDA kernels can vary. Wilson intervals with fractional draws are descriptive approximations. Elo is relative to the tournament and anchor.
- **GUI** all seven routes across the six workflow categories (Menu, Play/Spectate, Analyze, Train, Benchmarks, Settings) rendered under SDL dummy at 1120x720 and 1440x900. Live backends were exercised for HvH, HvAI, AIvAI, exact solve, benchmark export, training cancellation, checkpoint selection and replay reconstruction, plus Settings persistence and CPU/CUDA profiling. Physical display, input latency and prolonged UI responsiveness require a longer live session.

## Residual scope

No global proof of all configurations, no 7x7 exhaustive solving and no strength claim for V4 or V5 neural fallback. The 7x7 samples are a bounded performance characterization; thermal behavior, sustained throughput with a full replay ring, disk growth and restart recovery after power loss remain unmeasured. The original profile called `overnight` uses a larger network and very different game/simulation counts and has not been timed. See [TRAINING_READINESS.md](TRAINING_READINESS.md).
