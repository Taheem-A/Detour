# Detour neural training overhaul

## Executive summary

The 1,500-iteration experiment learned a self-play convention of spending walls before moving pawns. It worked against random play and failed against opponents advancing immediately. Eight independent reproductions with original main-branch code, both checkpoints and both seats at 48/256 simulations ended in losses to V1 with **zero neural pawn moves**.

This branch preserves the movement ruleset 2, action schema 2, model architecture and format-3 weights. It adds exact local tactical safeguards, shared lazy PUCT tree mechanics, configurable category-balanced exploration, expert-supervised learning, learner-only mixed-opponent reinforcement learning, paired-opening evaluation, competency tests, champion selection and opt-in retention. The lazy implementation preserved the controlled legacy action/policy and replay digests while improving generation and search throughput.

The bounded pilot improved movement participation and tactical accuracy but did not establish strength against V1/V2. Expert and mixed checkpoints achieved 32/36 and 33/36 competency actions, respectively, versus 25/36 for the iteration-500 weights under the same new search. Both went 0–4 against V1 and only the expert won one game against V2. Expanding the expert dataset and using category-balanced mixed generation did not establish V1/V2 strength either. No champion was promoted.

Measured data are in [the audit summary](../audit_results/neural_overhaul_summary.json). Raw reports, datasets, weights, replay buffers and metrics were generated in separate local directories. The branch excludes generated checkpoint and dataset binaries.

## 1. Independent reproduction and diagnosis

Base commit fa5aee2 (latest origin/main when fetched). Original search, V1 seed 42, initial 7×7 state, eight walls/player, horizon 200, no time ceiling, production evaluation batch 8. Both old models loaded directly for read-only inference. All configured simulations completed.

| Checkpoint | Simulations | Neural seat | Winner | Plies | Pawn moves | Mean move prior | Mean move visit mass | Last raw value |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 500 | 48 | 0 | 1 | 14 | 0 | 0.269% | 0.000% | -0.061 |
| 500 | 48 | 1 | 0 | 13 | 0 | 0.436% | 0.000% | +0.068 |
| 500 | 256 | 0 | 1 | 12 | 0 | 0.461% | 0.000% | +0.748 |
| 500 | 256 | 1 | 0 | 13 | 0 | 0.462% | 1.823% | +0.066 |
| 1500 | 48 | 0 | 1 | 14 | 0 | 0.236% | 0.595% | -0.228 |
| 1500 | 48 | 1 | 0 | 11 | 0 | 0.491% | 0.833% | +0.508 |
| 1500 | 256 | 0 | 1 | 14 | 0 | 0.232% | 2.176% | +0.765 |
| 1500 | 256 | 1 | 0 | 11 | 0 | 1.102% | 1.875% | +0.601 |

The opponent was one structural step from goal at every final neural decision. Six of eight final raw values were positive. Structural distance alone does not prove defeat because walls and jumps can affect the race, but the completed losses and tactical failures establish poor calibration. Search did not recover movement from nearly absent priors.

The existing tournament summary was read locally: V1 and V2 each won 45/50, V4-500 27/50, V3 18/50, V4-1500 14/50 and V0 1/50. Both neural checkpoints went 0–10 against V1 and V2, while V4-500 beat V4-1500 10–0. Several pairings repeated deterministic trajectories, so these counts should not be treated as independent Bernoulli trials.

### Replay evidence

Each matched replay snapshot had 30,000 positions. Movement is indices 0–7. The aggregate obscures a near wall-only opening.

| Phase | 500 positions | 500 movement mass | 1500 positions | 1500 movement mass |
|---|---:|---:|---:|---:|
| First ply only | 891 | 1.176% | 923 | 0.153% |
| Plies 0–7 | 7,128 | 0.495% | 7,391 | 0.594% |
| Plies 8–15 | 7,135 | 0.640% | 7,392 | 0.596% |
| Plies 16–29 | 12,308 | 99.465% | 12,798 | 99.464% |
| Plies 30+ | 3,429 | 100.000% | 2,419 | 100.000% |
| All positions | 30,000 | 52.507% | 30,000 | 50.788% |

First-ply wall target argmax rates were 98.3% and 100%. Both snapshots had a 0.67% draw-value fraction. There were 27,281 and 26,234 distinct encoded positions, respectively, before augmentation. The FIFO ring and symmetry transforms worked, but the buffer retained recent examples generated under the same strategic convention. At the final game lengths, 30,000 positions correspond to roughly 930 games or 116 eight-game iterations.

The initial position has three legal moves and 84 legal wall actions. Equal per-action logits or symmetric action-level Dirichlet noise give movement about 3/87 = 3.45% of mass in expectation. Epsilon 0.25 contributes only 0.86 percentage points of root prior mass to moves from noise. With 48 simulations, many actions remain unexplored. Repeated self-play target feedback compounds this convention. This is a supported training-design mechanism, with the precise causal contribution of each training choice still uncertain.

### Technical audit

| Component | Finding |
|---|---|
| Input encoding | Twelve planes contain active/opponent pawns, edge-oriented wall positions, both goal rows, normalized inventories, side to move, remaining horizon and configuration. Legal jumps/diagonals derive from the engine and separate legal mask. No perspective reversal found. Explicit graph-distance inputs are absent and may increase learning difficulty. |
| Policy/action representation | 92 outputs on 7×7 (8 directional movements, 84 wall indices). The engine resolves true jump/diagonal landing. Masking, codec and D2 permutation regressions passed. Absolute-board representation remains compatible. |
| Network/value | Compact 4×64 ResNet, 315,547 parameters, raw policy logits and current-player tanh value. FP32 legal masking, BatchNorm evaluation during prediction and training during optimization were verified. No value-sign or policy-index defect found. Weak strategic value generalization is demonstrable. |
| PUCT | Both former implementations stored child Q in the parent's mover perspective and converted leaf values through P0 correctly. Training's one leaf per game per wave differs from production's up-to-eight pending leaves with virtual loss. Common mechanics now serve both; single-leaf, zero-noise parity is tested. |
| Terminal tactics | Former search only consulted a terminal value after a child was visited. A low-prior immediate win could be ignored, and an avoidable next-goal loss could be selected. Exact root wins and avoidance of immediate goal defeats when possible now override poor priors. |
| Search budget | Targets are raw visit proportions, with temperature affecting selection only. No-visit fallback is legal. Time/cancellation checks occur between selections and waves; a legal-generation or inference operation is indivisible. Node counts represent allocated tree entries and are not comparable to V2 node work. |
| Training | Masked cross-entropy plus outcome MSE, AdamW, clipping, AMP, D2 augmentation and finite-value/loss checks behaved consistently. The original scheduler reached its 0.0001 floor after iteration 500 and held it for the resumed 1,000 iterations; this intentional continuation may have limited adaptation. |
| Model selection | Original random-only evaluation reached 299/300 wins in the last 100 iterations, while competent-opponent play remained poor. Legacy best.pt contained iteration 1500 because ties replaced the former best. Ties no longer overwrite the legacy best; a separate competent-opponent champion process is available. |
| Resume/replay | Exact resume previously could rebuild a replay at a different configured capacity and did not persist most training options per checkpoint. It now validates configuration, ring cursor/RNG, matching generation and optimizer/scheduler/scaler. Weights-only initialization explicitly resets counters, optimizer, scheduler and replay. |
| Efficiency | Original PUCT eagerly materialized every legal child. One profiled 48-simulation decision made 4,157 engine transitions. Lazy materialization dramatically reduces work while preserving tree-entry accounting. |

Confirmed fixes cover immediate winning actions, avoidable next-turn goal-loss selection, legacy best-score ties, eager successor construction, and incompatible replay/configuration restoration. Actor perspective, terminal value signs, action schema, symmetry masking and core engine rules passed checks. Replay homogeneity, per-action exploration imbalance, random-only selection, limited teacher coverage and inaccurate values are design limitations.

## 2. Architecture and data provenance

- **Shared PUCT:** puct.py serves inference and batched training, with common node/edge values, legal priors, backpropagation, tie-breaking, exact root tactics and visit policy. Legacy self-play is still available.
- **Exact tactics:** production V4 checks legal immediate terminal wins, including non-goal terminal wins when no goal arrival exists. It filters actions that permit an immediate opponent goal if a safe legal defense exists. Walls remain valid defensive actions. Evaluated leaves with an immediate goal get exact current-player value +1. This is bounded local analysis, not a solution of the game.
- **Category-balanced exploration:** guided profiles split the root noise evenly between movement and wall categories when both are legal, then sample a Dirichlet inside each category. With epsilon 0.25 each receives 0.125 of the prior mass from noise. Network priors and PUCT Q determine the chosen action. Original uniform-action noise is available.
- **Expert data:** V1/V1, V1/V2 and V2/V2 on reproducible legal opening families, exchanging teacher assignments. V1 scores every legal successor and produces a temperature-softened distribution. V2's truncated alpha-beta scores may be bounds, so its chosen action is used as the credible target. Actual terminal outcomes supply value from each stored mover's perspective. The NPZ includes serialized states, policies, actions, family, game, teacher and a manifest containing versioned complete game traces. Loading validates transitions, target masks, selected actions and outcomes. Family splitting holds both seats and D2 variants together; exact cross-split transpositions are removed from validation.
- **Supervised learning:** reuses masked policy/value training and symmetry augmentation, reports validation entropy loss, MSE and top-action agreement, and saves latest and lowest combined held-out-loss weights with dataset SHA-256. They are explicit fresh-weight RL initialization artifacts.
- **Mixed RL:** configurable self (both sides' neural visit targets), current (frozen independent network, learner-only targets), V0–V3 and named historical/champion checkpoint paths. External checkpoints are identified by hash, current weights are frozen across a generation, and the learner side alternates. Opponent moves do not become learner policies. Per-generation metadata records sources, opening fingerprints, learner outcomes, counts and traces. Initial guided weights use 50% self-play, 25% V1 and 25% V2, intended to address the observed failure while retaining self-play exploration. The pool remains configurable.
- **Evaluation:** paired held-out legal openings, exchanged seats, fixed seeds, multiple explicit budgets, competent reference agents and checkpoints, full traces, per-opponent W/D/L and decision/node/simulation/resource telemetry. Opening-family bootstrap intervals require at least ten families and group both sides/opponents. Small deterministic samples are reported descriptively; expert and mixed opening manifests can be excluded.
- **Champion:** immutable hashed weights and atomic champion.json pointer distinct from latest.pt, supervised best_validation.pt and legacy best.pt. Defaults require at least 12 paired families, score ≥0.45 against each V1/V2, tactical accuracy ≥0.85, and (with an incumbent) direct score ≥0.60 with paired-bootstrap lower bound ≥0.50. Preview is default. The pilot fails the promotion criteria.
- **Retention:** archive_interval controls periodic checkpoint archives; latest always references its matching replay. Preview lists eligible files and bytes and retains named protected checkpoints, non-archive checkpoint names and all referenced replay generations. Cleanup requires an explicit --apply and the marker of a new managed run. The training lock, validated generation/version info and deleting referring archives before snapshots protect resumability. Legacy history is ineligible for deletion.

## 3. Tactical and strategic validation

Ten base cases use structurally valid 7×7 positions and all four D2 transforms. The exact cases cover immediate steps, straight jumps, conditional diagonals, mandatory defense, unavoidable loss, a harmful self-blocking/tempo wall, and a wall-free race with distance-to-win. A narrow corridor has a unique legal move. Opening progress and wall conservation are heuristic expectations. The 40 records include 36 actionable pass/fail tests and 28 raw-value sign/draw-tolerance tests. The exact solver establishes that the mandatory-defense base position requires H:5,0; harmless-looking but ineffective alternatives lose. Unavoidable defeat grades the value rather than assigning an arbitrary losing action.

| Checkpoint / search | Raw policy actions | Searched actions | Raw value |
|---|---:|---:|---:|
| Legacy 500, original search at 48 | 8/36 | 10/36 | 24/28 |
| Legacy 500, original search at 256 | 8/36 | 13/36 | 24/28 |
| Legacy 1500, original search at 48 | 9/36 | 14/36 | 23/28 |
| Legacy 1500, original search at 256 | 9/36 | 15/36 | 23/28 |
| Legacy 500, new search at 48 | 8/36 | 25/36 | 24/28 |
| Legacy 1500, new search at 48 | 9/36 | 26/36 | 23/28 |
| Fresh compact, seed 42, new search | 6/36 | 25/36 | 8/28 |
| Expert | 20/36 | 32/36 | 14/28 |
| Expert + mixed | 21/36 | 33/36 | 13/28 |
| Pure self-play control | 7/36 | 24/36 | 16/28 |

The exact guards account for much of the improvement even with random weights. Raw policy and value columns are independent of the guards. The expert improved raw policy predictions but its value was near -0.40 for the proven base race win and -0.94 in the forced mandatory-defense draw. These indicate poor generalization. Full reports include policy vectors, expected-action mass, visit distributions, selected actions, proof status, budgets, and both perspectives.

## 4. Bounded experimental results

All models use 7×7, eight walls, horizon 200 and compact architecture. The first expert dataset has 10 families of four-ply openings, 60 games, 2,745 positions, 2,209 training positions, 536 validation positions and 1,563 unique D2-canonical positions. Teachers selected 1,910 moves and 835 walls. Target movement mass was 62.46%. V1/V2 contributed 1,414/1,331 positions. Outcomes were 49 P0 wins and 11 P1 wins. D2 augmentation swaps perspectives, but the skew and repeated deterministic teacher games limit independent information.

Training used seed 42, 12 epochs × 50 updates, batch 128, AdamW at 0.001 initial LR, CUDA BF16. Epoch 12 was selected by held-out combined loss (policy 1.4373, value 1.4036, top-action agreement 73.88%). Train value MSE was 0.1741, a substantial generalization gap. Expert weights then received 3 mixed generations (24 games, 90 updates, 32 learner simulations, 50/25/25 pool, V2 depth 2 / 500 nodes, capacity 6,500, new tactics and original action-level noise). The control started from seed 42, used 3×8 pure games, 32 simulations and 90 updates with original search/noise. It compares a short unguided run with larger supervised+RL compute, so is not a matched-data ablation.

Final 48-simulation evaluation used two distinct four-ply families, two sides each, seed 982451653, fresh initialization seed 42, V2 depth 2, no time ceiling, and evaluation batch 8. Both historical models used the same new search. Each cell contains four games (24 per model, 144 total). Only two opening families support the conclusions, with correlated deterministic traces.

| Candidate | V0 | V1 | V2 | V3 | Historical 500 | Historical 1500 | Total W–D–L | Move ratio vs V1 |
|---|---|---|---|---|---|---|---|---:|
| Legacy 500 | 4–0–0 | 0–0–4 | 0–0–4 | 1–0–3 | 2–0–2 | 2–0–2 | 9–0–15 | 15.6% |
| Legacy 1500 | 4–0–0 | 0–0–4 | 0–0–4 | 3–0–1 | 2–0–2 | 2–0–2 | 11–0–13 | 15.6% |
| Fresh compact | 2–1–1 | 0–0–4 | 0–0–4 | 1–0–3 | 0–0–4 | 1–0–3 | 4–1–19 | 20.6% |
| Expert | 4–0–0 | 0–0–4 | 1–0–3 | 0–0–4 | 2–0–2 | 1–0–3 | 8–0–16 | 62.9% |
| Expert + mixed | 4–0–0 | 0–0–4 | 0–0–4 | 1–0–3 | 1–1–2 | 2–0–2 | 8–1–15 | 41.3% |
| Pure control | 2–0–2 | 0–0–4 | 0–0–4 | 0–0–4 | 1–0–3 | 0–0–4 | 3–0–21 | 15.6% |

Overall win rates were 37.5%, 45.8%, 16.7%, 33.3%, 33.3% and 12.5%. The historical ranking in this small experiment cannot establish superiority or refute the original 500-vs-1500 tournament; openings and search conditions differ.

At 96 simulations, historical 500, historical 1500, expert and mixed each went 0–4 against V1 and 0–4 against V2 on the same held-out families (32 games). An earlier eager shared-PUCT gauntlet at 48 produced identical W–D–L for the trained models. The final comparison fixes the fresh model's seed at 42.

### Additional diversity experiment

24 opening families produced 144 teacher games, 6,690 positions (5,107 train, 1,583 validation), 3,784 unique D2-canonical positions, 4,683 selected moves and 2,007 walls, and 96/48 P0/P1 wins. Movement target mass was 63.25%. Same supervised update budget selected epoch 8 (policy loss 1.5270, value MSE 1.1829, top-action agreement 67.34%). A subsequent 3-generation mixed run used the lazy implementation and category-balanced noise. Training results included one V1 win in three V1 games and zero V2 wins in nine V2 games.

In held-out 48-simulation play, the larger expert went 0–4 vs V1, 0–4 vs V2, 3–1 vs V3. Its mixed successor went 0–4 against all three. This simultaneously changes dataset size and root exploration, so the mixed result cannot isolate the effect of noise. The different validation set also limits direct MSE comparisons. No meaningful competent-opponent win-rate improvement was established.

## 5. CPU, CUDA and efficiency

Local hardware: Windows 11, 24 logical cores, 31.43 GiB RAM, RTX 5070 Ti Laptop GPU (11.91 GiB reported), Python 3.14.7, PyTorch 2.14.1+cu130. CUDA BF16 was active in all supervised and RL pilots.

Controlled 12-decision legacy-search profile used iteration 500, six fixed legal states repeated, 48 simulations, two Torch CPU threads and warmup:

| Measurement | Original | Lazy PUCT | Improvement |
|---|---:|---:|---:|
| CPU decisions | 0.695 s | 0.226 s | 3.08× |
| CUDA decisions | 1.205 s | 0.377 s | 3.20× |
| Engine apply_action calls, single profiled decision | 4,157 | 48 | 86.6× fewer |
| 4-game batched CUDA self-play at 24 simulations | 3.586 s | 1.396 s | 2.57× |
| Same self-play positions/s | 35.42 | 90.97 | 2.57× |

Both implementations completed 576 simulations and allocated 49,200 tree entries across the 12 decisions, with identical SHA-256 action+policy digests on CPU/CUDA and identical replay sample digests for the four-game batch. The local tactical guard was disabled for this controlled comparison. These measurements establish workload-specific equivalence, not universal floating-point determinism.

New CUDA self-play at 24 simulations, batch sizes 1/4/8: 34.14, 90.97, 123.17 positions/s. Batch layouts consume RNG differently; the old/new batch-4 comparison is controlled. Peak Torch allocated memory was ~40 MiB. Sparse nvidia-smi polls showed median whole-GPU busy percentages around 4–5% old and 11–12% new in batch 4; batch 8 was around 11%. Device-wide memory including context/system allocations was 799 MiB. CPU process time decreased from 3.25 to 1.28 s for the four-game workload.

| Raw forward batch | CPU samples/s | CUDA samples/s |
|---|---:|---:|
| 1 | 1,409 | 1,192 |
| 8 | 3,284 | 6,067 |
| 32 | 7,080 | 36,392 |
| 128 | 8,110 | 80,846 |

Original median self-play generation was 11.8–12.8 s compared with 0.19–0.22 s for 30 updates. First mixed generation times were 28.452 s (startup), 9.918 s and 7.752 s, or 7.9/21.2/20.9 positions/s. The later lazy/category-balanced mixed generation measured 4.570, 6.933 and 5.162 s, or 58.0/48.3/54.4 positions/s, plus 0.246/0.240/0.291 s for 30 updates. The latter weights/game lengths differ, so these are observed throughput and not an isolated speedup. The final 144-game gauntlet took 81.83 s, peak Torch 43.91 MiB, final process RSS 1,300 MiB; the earlier eager gauntlet took 200.92 s. CPU tree construction and batching are more pressing bottlenecks than optimizer compute or GPU memory. A batched mixed-game coordinator is promising; the current mixed coordinator performs sequential game decisions.

Core timed pilot intervals (eight reproduced games, both supervised/mixed experiments, pure control, initial/secondary/final gauntlets) total approximately 10.8 minutes. Short diagnostic and profiling workloads followed. No unattended multi-hour training was started; the original experimental files were preserved.

## 6. Validation and remaining weaknesses

- The full regression suite was run through the original local Python environment: **164 passed in 38.17 seconds** (12 additional test instances). It exercises all agents, movement and action V2, GUI, exact solver, compatible checkpoint inference, symmetry/legal masks, PUCT perspective and parity, immediate goals and mandatory walls, category-balanced noise, valid expert data and targets, supervised/mixed CPU training, resumption, paired trace reproduction, champion criteria and retention. CUDA was exercised in actual compact expert training, mixed learner search, checkpoint inference, gauntlets and profiling.
- A separate CPU CLI smoke generated 18 teacher games/84 positions on 3×3, completed two supervised updates, one mixed iteration and exact resumption to iteration two, then evaluated four opponents over two paired families. The actual champion preview rejected the pilot candidate for insufficient families and scores; actual retention preview identified 3,860,332 reclaimable bytes while preserving latest and two protected archive generations. No pilot cleanup was applied.
- Teacher data are modest, correlated and skewed. V2 is depth-limited and can be interrupted by its node limit. V1's evaluations are heuristic. Actual game outcomes from teacher play are not solved optimal values. The high held-out value MSE and inferior tactical value calibration warrant improvement before sustaining reinforcement learning.
- Graph distances, path redundancy and goal-normalized representations might help future networks. They would require separate versioned input changes and controlled comparisons. Current tensor and action formats are preserved.
- The mixed coordinator uses per-game search. Replay stores tensors and outcomes. Source provenance is reconstructed from iteration logs and game sample counts, rather than a per-position source field in the replay array.
- D2 augmentation encourages equivariance, but CNN predictions need not be exactly symmetry invariant. Transformed competency cases are diagnostic. The pilot is too small for independent-game confidence intervals or champion selection. Full-capacity snapshot costs, hard-crash recovery and multi-hour thermal behavior have not been measured.

## 7. Recommended next experiment and reproduction

Run from the feature checkout with the existing venv. Create a fresh output directory. Do the stronger expert stage and held-out evaluation first; if V1/V2 performance remains near zero, improve teacher/opening diversity and value calibration before allocating longer RL compute.

~~~powershell
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$py = 'C:\Projects\Detour\.venv\Scripts\python.exe'
$legacy = 'C:\Projects\Detour\checkpoints\movement_v2_overnight_20261218_225345'
$repo = 'C:\Projects\Detour'
$tag = 'neural_guided_' + (Get-Date -Format 'yyyyMMdd_HHmmss')
$data = Join-Path $repo "data\$tag"
$run = Join-Path $repo "checkpoints\$tag"
$export = Join-Path $repo "exports\$tag"
New-Item -ItemType Directory -Path $data,$run,$export | Out-Null

# Reproduce the failure and inspect replay statistics.
& $py -m detour diagnose --checkpoint "$legacy\iter_0500.pt" --sims 48 256 --legacy-search --device cuda --output "$export\diagnose_500.json"
& $py -m detour diagnose --checkpoint "$legacy\iter_1500.pt" --sims 48 256 --legacy-search --device cuda --output "$export\diagnose_1500.json"

# Larger, stronger 64-family expert dataset and pretraining.
& $py -m detour expert-data --output "$data\expert.npz" --board-size 7 --walls 8 --max-plies 200 --families 64 --opening-plies 4 --include-initial --depth 2 --max-nodes 1500 --temperature 0.7 --seed 17291
& $py -m detour pretrain --dataset "$data\expert.npz" --output-dir "$run\expert" --arch compact --epochs 12 --steps 100 --batch-size 128 --device cuda --seed 42

# Assess expert before RL.
& $py -m detour gauntlet --candidates "expert=$run\expert\best_validation.pt" "legacy500=$legacy\iter_0500.pt" --opponents v0 v1 v2 v3 "historical1500=$legacy\iter_1500.pt" --sims 48 96 --families 12 --opening-plies 4 --seed 982451653 --expert-dataset "$data\expert.npz" --device cuda --output "$export\expert_gauntlet.json"

# Start a separate mixed run, when the expert stage warrants it.
& $py -m detour train --profile guided_short --init-weights "$run\expert\best_validation.pt" --iterations 25 --games-per-iter 8 --sims 48 --opponent self 0.5 --opponent v1 0.25 --opponent v2 0.25 --root-noise action_type --opponent-depth 2 --opponent-nodes 1500 --archive-interval 5 --device cuda --seed 42 --output-dir "$run\mixed"

# Evaluate both candidates on held-out opening pairs.
& $py -m detour gauntlet --candidates "expert=$run\expert\best_validation.pt" "mixed=$run\mixed\latest.pt" --opponents v0 v1 v2 v3 "historical500=$legacy\iter_0500.pt" "historical1500=$legacy\iter_1500.pt" --sims 48 96 --families 12 --opening-plies 4 --seed 982451653 --expert-dataset "$data\expert.npz" --training-metrics "$run\mixed\metrics.json" --device cuda --output "$export\comparison.json"

# Preview champion criteria and retention.
& $py -m detour promote --report "$export\comparison.json" --candidate mixed --champion-dir "$run\champions" --sims 96
& $py -m detour checkpoint-cleanup --run-dir "$run\mixed" --every 10 --protect iter_0005.pt

# Compatible exact resume retaining the original cosine horizon.
& $py -m detour train --resume "$run\mixed\latest.pt" --iterations 10
~~~

To reproduce the first expert pilot, use 10 families without --include-initial, 500 teacher nodes, 12×50 supervised updates, and three mixed iterations of eight games, 32 simulations, original root noise, replay capacity 6500 and 30 updates per iteration. The follow-up uses 24 families and action_type noise. To reproduce the final small gauntlet, restrict to two families at 48 simulations. The raw reports contain actual opening positions and fingerprints.

Once a champion exists, pass --champion-dir to gauntlet for the direct challenge. A pool can include --opponent "historical500=$legacy\iter_0500.pt" 0.20 or an immutable named champion checkpoint. Add --apply to promote or cleanup only when the corresponding preview is satisfactory. Pure self-play remains available through short_experiment, with optional --tactical-search and --root-noise action_type.

Estimated local duration of the next experiment: stronger expert generation 4–12 minutes, supervised optimization 20–60 seconds after startup, 25 mixed generations 5–15 minutes, and each larger two-budget 12-family gauntlet 8–25 minutes depending on game lengths/opponents. Measured expert weights occupied 2.47 MiB for both inference copies; three-generation RL runs occupied about 14.9 MiB including optimizer checkpoints and replay snapshots. At 25 iterations with archive_interval 5 and 30,000 replay entries, expect tens to a few hundred MiB before retention; reserve at least 1–2 GiB for datasets, reports and additional candidates. These are extrapolations, since a full-occupancy new run has not been measured.


## Local artifact preservation

The new pilot was copied into previously absent ignored directories in the original installation:

- C:/Projects/Detour/checkpoints/neural_overhaul_pilot_20261219 — 39 files, 51,999,771 bytes.
- C:/Projects/Detour/data/neural_overhaul_pilot_20261219 — two expert NPZ datasets, 472,922 bytes.
- C:/Projects/Detour/exports/neural_overhaul_pilot_20261219 — 11 initial raw audit files, 8,802,440 bytes, with complete game/competency reports, profile logs and test output. Original report checkpoint fingerprints and paths refer to the worktree files used for measurement; the copies contain the same weights.

The controlled efficiency workload is reproducible using audit_results/neural_overhaul_profile.py. Set PYTHONPATH to the source checkout, use the same historical checkpoint, pass --legacy-api for main and omit it on the feature branch. A separate nvidia-smi poll can record whole-device utilization during the workload. These are short profiling runs, separate from sustained training.
