# Detour expert-anchored reinforcement learning

Experimental report for the compact 7×7 movement-v2 network from PR #3. The baseline is
`guided_v1_20261219_154358/expert/best_validation.pt` at main commit `073d390`.

## Scope and decision

**Decision: retain the original expert checkpoint as the selected experimental
baseline.** Persistent expert replay and a lower learning rate prevented
the rapid policy/value regression in both tested seeds. The seed-42 C-10
challenger scored 47.22% against V1/V2/V3 versus the expert's 37.50% on the
final held-out set, and 47.92% in direct expert matches. The prespecified
paired-evidence and direct-improvement gates were not met. C-10 is a promising
research checkpoint for targeted follow-up, and no model was promoted.
All results are conditioned on the local model, seed, opening generator,
search settings and opponent implementations.

## 1. Historical regression and data audit

The replay audit reconstructed the saved mixed-game trajectories from their opening seeds,
applied every legal action and checked learner-side masks, encoded states and active-player
terminal values against the immutable replay generations at every archived fifth iteration.
At iteration 25, all 4,218 replay rows matched. The error investigated here is learning from
the realized distribution of targets, whose value orientation was verified.

The expert dataset SHA-256 is
`7907138ca122c743fbcaeb5c66b84c67e75f12929793afc5ca70b04de1937857`.
Its 384 games contain 297 unique traces, 17,773 examples, 13,314 train and
4,459 validation examples, and 10,292 symmetry-canonical positions. There were 64
opening families, with 16 held out. Teacher counts were 9,155 V1 positions and 8,618 V2
positions. Mean movement target mass was 62.964%. Dataset loading verified every
row against the recorded game, including terminal outcome perspective, legal action
mass and disjoint symmetry-canonical split identities. The held-out outcomes are
2,201 losses and 2,258 wins from the player-to-move perspective.

The archived 96-simulation sweep (12 paired families, 24 games per opponent)
was reproduced from its saved report. An expert checkpoint that had 17 wins in
48 games against V1/V2 dropped to 1 win at mixed iteration 5 and recovered only
to 3 at iteration 25. New independently computed diagnostics on the 4,459 expert
validation rows follow. Cross-entropy and KL are in nats; the value target is in
[-1,1]. The expert's selected checkpoint has 78.16% agreement; the approximately
79.03% quoted final epoch belongs to the supervised latest checkpoint.

| Checkpoint | V1 W | V2 W | W-D-L | Top-1 | Policy CE | KL(expert‖model) | Value MSE | Exact-suite value MSE | Searched / raw policy / raw value |
|---|---:|---:|---|---:|---:|---:|---:|---:|---|
| Expert | 10 | 7 | 17-0-31 | 78.16% | 1.135 | 0.000 | 0.981 | 0.680 | 32/36, 18/36, 21/28 |
| Mixed 5 | 0 | 1 | 1-1-46 | 63.18% | 1.76 | 0.658 | 1.394 | 2.51 | 32/36, 18/36, 5/28 |
| Mixed 10 | 0 | 0 | 0-1-47 | 61.5% | 1.74 | 0.659 | 1.250 | 1.56 | 32/36, 18/36, 12/28 |
| Mixed 15 | 0 | 1 | 1-1-46 | 59.7% | 1.74 | 0.671 | 1.263 | 0.55 | 36/36, 28/36, 19/28 |
| Mixed 20 | 1 | 1 | 2-0-46 | 60.3% | 1.77 | 0.697 | 1.329 | 0.77 | 35/36, 24/36, 16/28 |
| Mixed 25 | 1 | 2 | 3-0-45 | 60.66% | 1.773 | 0.695 | 1.377 | 0.99 | 36/36, 28/36, 13/28 |

The separate `latest.pt` had identical audited predictions to iteration 25.
Raw values on the exact-valued subset of the tactical suite are graded by squared
error as well as sign/tolerance. Some policy cases in that suite express heuristic
preferences; only its explicit proof-backed values were used for exact value MSE.

### Supported explanations

- **Target and distribution shift.** By mixed iteration 5, the 930 retained rows
  contained 590 losses and 340 wins. By iteration 25 the 4,218 rows contained
  2,649 losses, 1,373 wins and 196 draws. The 108 games with competent opponents
  supplied 1,312 rows, all with a target of -1; 92 self-play games contributed
  2,906 rows with 1,337 losses, 1,373 wins and 196 draws. This preferentially
  teaches pessimistic values for positions visited by the learner in losses.
  The stored expert validation target mean is +0.0128, while the expert's mean
  prediction is +0.0370 and mixed-25's is -0.5297.
- **Abruptly replaced supervision and repeated samples.** Expert pretraining
  had 1,200 updates with batch 128; mixed RL began with fresh AdamW state,
  no expert examples and no historical samples. The original first generation
  supplied only 233 replay rows for 30 × 128 draws (approximately 16.5 draws per
  row that iteration). Across 750 updates the 96,000 draws divide by the final
  4,218 rows to 22.76; actual early rows could be reused considerably more.
  Capacity was 30,000, so eviction did not cause the small effective dataset.
  The supervised checkpoint contains no optimizer state; there is no original
  supervised AdamW momentum to resume. A fresh optimizer was consistent with
  weights-only initialization. This experiment cannot isolate momentum effects.
- **Policy forgetting and weak self-generated targets.** Expert validation
  target entropy is 0.518, expert predicted entropy 1.142, original mixed replay
  target entropy 2.017 and mixed-25 prediction entropy 2.041. Mixed-25 replay
  movement mass was 45.78% overall (self 52.27%, V1 32.17%, V2 30.81%).
  The historical matches retained substantial actual movement frequency, while
  expert and mixed-25 agreement on held-out teacher actions differed by 17.5 points.
  Policy reference KL reached 0.658 within 150 updates. Relative L2 changes
  after iteration 5 were shared 20.2%, policy 21.6%, value 12.1%; at iteration
  25 they were 28.8%, 34.3%, 18.0%. No historical per-step gradient logs exist.
- **Calibration drift.** In the expert checkpoint's high-positive bin [0.6,1],
  predicted mean value was +0.853 versus observed +0.443 across 1,563 positions.
  Thus the original expert value was already overconfident. Mixed-25 had 2,949
  predictions in [-1,-0.6], with mean -0.936 and observed -0.159. Value MSE
  by early/middle/late wall-inventory phase changed from 1.006/1.053/0.924
  to 1.441/1.186/1.432. Early is mean remaining inventory ≥2/3, late ≤1/3,
  middle between. These labels reflect realized expert-game outcomes.
- **Search-target mismatch and guard effects.** The original training used
  48 simulations, action-type root noise, early temperature sampling and
  tactical guards. Evaluation uses 96 simulations, no root noise and greedy
  play. On 24 fixed learner-visited historical positions, noisy training
  action agreement with V1 was 13/24 expert and 9/24 mixed-25;
  evaluation agreement 17/24 and 16/24. With guards disabled at 96 sims,
  it was 17/24 and 15/24. The mixed training policy assigned mean 0.336
  probability to V1's action versus 0.439 for expert, and mixed evaluation
  policy was more diffuse. V1 agreement measures a heuristic proxy.
  Tactical guards increase exercise success even when raw
  predictions and full-game outcomes deteriorate; the historical sweep
  establishes that exercise scores alone are unsafe selection criteria.
- **Shared-feature gradients.** On one fixed 128-position expert-training batch
  and one 128-position original RL replay batch at the expert weights, shared
  policy gradient norms were 3.41 versus 11.78, and shared value norms 5.03
  versus 11.62. Cross-distribution cosine similarities were -0.426 for policy
  and -0.138 for value. At C-10, expert/RL policy gradient cosine was -0.605,
  value cosine +0.014. These eval-mode unweighted gradients are a small probe
  rather than a reconstruction of historical train-mode updates. Both heads
  backpropagate through the same residual trunk and batch-normalization
  parameters. Their gradient interactions justify independent configurable loss
  weights; separate head/trunk learning rates have not been justified.

Taken together, the evidence supports a combination of supervised policy
forgetting, biased outcome supervision, and lower-quality or mismatched neural
search targets. The relative causal contribution of search quality, opponent
mix, optimizer initialization, batch normalization statistics and sample reuse
cannot be uniquely identified from the historical run. The controlled pilots
vary two factors while holding the training/search protocol fixed.

## 2. Implementation and replay semantics

- Legacy pure and mixed configurations retain their single ring replay path.
  Stratification is opt-in via explicit `replay_proportions`. The two online
  rings store newly generated self-play samples and non-self opponent samples
  separately. The latter includes any explicitly configured non-self opponent;
  its competence depends on that configuration. Capacity is per online ring.
- The expert source is loaded only from the validated training split, held
  outside the FIFO rings, and its sample arrays are read-only. Its SHA-256,
  format, training and validation counts, and validation family identities
  are pinned in checkpoint/replay provenance. Online and historical samples
  matching any encoded validation position under the engine's four symmetries
  are rejected. Augmentation preserves value orientation.
- Historical replay is opt-in by checkpoint and its generation-matched replay
  snapshot; both files are content-pinned, board and movement/data versions
  are checked. A sourced snapshot contributes its online rows. Historical
  and resumed online rows are decoded back into active-player game states;
  true legal masks, nonterminal status, encoded orientation, and ternary
  outcome targets are revalidated. For arbitrary historical pure self-play
  rows, the original terminal-value labeling relies on the versioned
  generator semantics. Original mixed trace reconstruction above directly
  verified that orientation.
- A separate optional `exact` source uses versioned synthetic zero-wall-inventory
  states with at most four remaining plies. Every root action and successor
  is checked with the independent graph rules, every child value with naive
  unpruned minimax, and the full optimal set with ExactSolver. WDL values are
  exact within this synthetic finite domain. Uniform policy mass is assigned
  to all WDL-optimal actions. Unknowns and disagreement are rejected, as are
  duplicates and curated competency states. The 128-row seed-7301 dataset
  was generated separately; the primary ablation did not use it.
- Generation probabilities and batch weights are independent. For batch size
  128, the 40/30/30 weights produce 51 expert, 39 self-play and 38 competent
  samples (39/38 is deterministic tie-breaking). Largest-remainder quotas are
  normalized over populated positive-weight sources. A source with fewer
  entries than its quota is sampled with replacement, and an empty source's
  quota is redirected proportionally; training fails if no positive-weight
  source is populated. Metrics report realized counts, fractions, buffer
  sizes, filtered rows, pre-clipping norms and relative per-head changes.
- Each atomically written generation file holds online arrays/ring cursors,
  all source sampler RNG states, configured weights and static source
  provenance. Checkpoints carry optimizer, scheduler and AMP scaler state;
  the static sources are revalidated and reloaded by pinned hashes. Incompatible
  settings and generation IDs fail on resume. The existing checkpoint format
  remains 3 and legacy replay snapshots remain readable. Exact resume from
  the primary pilot was independently checked from iteration 3 to 4 on CUDA.
- Initial/minimum learning rates, cosine/constant schedules, planned horizon,
  global policy/value weights and expert-specific policy/value multipliers
  are exposed. The loss is the batch mean of weighted legal-masked CE plus
  weighted active-player MSE. Expert-specific multipliers apply only to expert
  rows. The value targets are recorded terminal outcomes and independently
  verified exact WDL where configured. Frozen expert value distillation and
  reward shaping were excluded because the expert value is imperfect and the
  actual game objective is the intended training signal.
- `expert-audit` compares held-out policy CE, agreement, KL and entropy, value
  error and calibration by wall phase, exact-valued tactical cases and
  parameter drift. `expert-gradients` probes shared-trunk gradient interactions.
  `train --diagnostic-interval 1` records held-out diagnostics each iteration.
  In-game strategic selection is handled by `compare-expert`, requiring
  matched V1/V2/V3 games, paired positive reference improvement, direct
  expert improvement and tactical regression limits. Default minimum is 12
  families; its decision is separate from formal champion promotion.

## 3. Controlled ablation

Same starting weights, compact 315,547 parameter model, movement v2, 7×7,
8 walls, 200-plies cap, CUDA BF16, seed 42, 8 games/iteration, 48 simulations,
30 updates/iteration, batch 128, 50/25/25 self/V1/V2 generation probabilities,
depth 2 and 1,500 opponent nodes, four-ply random openings, same temperature,
root-noise and tactical settings. All four experiments use 25-iteration cosine
horizons to match the historical schedule even though the primary pilots stop
at ten iterations. Seed 43 repeats the four-way design at five iterations.

| Configuration | Expert | Self-play | Competent | Initial LR | Minimum LR |
|---|---:|---:|---:|---:|---:|
| Control | 0% | 50% | 50% | 0.001 | 0.0001 |
| A | 40% | 30% | 30% | 0.001 | 0.0001 |
| B | 0% | 50% | 50% | 0.0001 | 0.00001 |
| C | 40% | 30% | 30% | 0.0001 | 0.00001 |

The stratified control uses a different online sampling mechanism from the
historical single-ring control. It deliberately matches A/B/C's conditional
non-expert proportions. Expert validation positions are excluded for every
condition, including controls. All new runs use the same opening-seed protocol;
identical seeds do not guarantee identical trajectories after weights change.
Optimizer state is fresh in all four conditions.

## 4. Results

### Development and final evaluation protocol

The first development gauntlet uses four paired families sampled with seed
271828, with all expert data and observed primary training opening families
and all three prior guided evaluation opening sets excluded. Each model
plays V1, V2, V3, the immutable expert, original mixed-25 and the historical
overnight latest checkpoint at a matched 96 simulations, depth 2, with
tactical guards and no decision time limit. The four-family sample is a
screen only. V3 games use its non-neural MCTS with the same simulation cap;
actual nodes and decision work are reported by the gauntlet.

The follow-up screen uses fresh development openings, excludes the first
screen and all further training openings and uses 96 simulations against
V1/V2/V3 and the expert. The seed-42 selection candidates are A-10, C-10,
C-20 (same run continued) and C-96 (training budget increased to 96 sims,
otherwise the C configuration). The comparison uses V1/V2 score first,
direct expert score second, V3 score third, and held-out policy/value
diagnostics for any remaining tie. Seed-43 control/C-5 serve as replication
context. The final test is a single locked comparison against the selected
seed-42 candidate, on a new excluded opening set. Its baseline selection
rules are defined before observing final results.

### Primary policy and value results

The first pilot generated 80 games and performed 300 optimizer updates per
configuration. The second generated 40 games and 150 updates per configuration.
The expert baseline was evaluated on exactly the same held-out rows.

| Seed | Iteration | Control top-1 / MSE | A top-1 / MSE | B top-1 / MSE | C top-1 / MSE |
|---|---:|---|---|---|---|
| 42 | 0 | 78.16% / 0.981 | 78.16% / 0.981 | 78.16% / 0.981 | 78.16% / 0.981 |
| 42 | 1 | 68.63% / 1.233 | 73.40% / 0.960 | 76.07% / 0.972 | 77.62% / 0.947 |
| 42 | 3 | 64.52% / 1.391 | 76.18% / 0.983 | 74.41% / 1.017 | 76.70% / 0.967 |
| 42 | 5 | 64.27% / 1.449 | 75.04% / 1.166 | 74.73% / 0.986 | 76.77% / 0.938 |
| 42 | 10 | 61.96% / 1.306 | 75.80% / 1.125 | 73.90% / 1.068 | 78.38% / 0.920 |
| 43 | 5 | 64.43% / 1.385 | 72.19% / 1.001 | 73.33% / 1.159 | 78.22% / 0.957 |

Both factors individually mitigated forgetting. The combined treatment had
the best policy retention in both seeds and the smallest value MSE among the
four conditions at their final measured iteration. This is evidence of
preservation on the shared expert validation distribution. Two seeds and
one dataset are insufficient to establish universal strength.

The intermediate 96-simulation tactical audit covers initialization and
iterations 1, 3, 5 and 10. Each table cell gives searched-policy passes,
raw-policy passes, raw-value passes, and exact-valued-subset MSE. The
denominators are 36/36/28; MSE applies to the 28 proof-valued positions.

| Iteration | Control | A | B | C |
|---|---|---|---|---|
| 0 | 32/18/21, 0.680 | 32/18/21, 0.680 | 32/18/21, 0.680 | 32/18/21, 0.680 |
| 1 | 29/17/14, 1.29 | 34/20/21, 0.40 | 32/17/19, 0.86 | 32/15/20, 0.63 |
| 3 | 32/17/11, 1.47 | 33/20/16, 0.98 | 28/17/16, 1.37 | 33/26/20, 0.45 |
| 5 | 35/15/17, 1.09 | 29/19/19, 0.46 | 29/18/16, 1.38 | 33/21/21, 0.39 |
| 10 | 36/24/20, 0.79 | 36/27/23, 0.36 | 35/24/19, 0.53 | 32/20/23, 0.29 |

At 10 iterations, reference-policy KL is 0.633 for Control, 0.206 for A,
0.311 for B and 0.096 for C. C's exact-suite value MSE is substantially
lower than the original expert's. This improvement is specific to the
curated proof-valued suite and does not establish general exact value
accuracy.

The first pre-clipping gradient norm for control/B on seed 42 was 9.262 and
for A/C 6.917, reflecting identical initial samples within each replay
condition; the first five control norms were 9.262, 6.245, 4.955, 4.183,
2.371, versus C's 6.917, 7.720, 7.418, 5.549, 6.577. All are pre-clipping
norms, with configured clip threshold 2.0. Through ten iterations, the
zero-expert controls drew 64 self and 64 competent rows per batch when both
were populated. The anchor variants drew 51/39/38; the expert ring retained
all 13,314 rows. Validation exclusion rejected 1/2/1/5 generated rows in
Control/A/B/C on seed 42 and 1/1/0/1 on seed 43. Pilot source counts and
any early empty-source redistribution are in the run metrics.

In seed 42 every configuration generated 44 self-play, 12 V1 and 24 V2 games.
The learner had no wins against competent opponents in either Control or A,
one V2 win in B, and two V1 wins and one V2 win in C. Control had one V2 draw.
These were exploratory training games under different conditions from the
held-out gauntlet, and their outcomes do not replace strategic evaluation.

### Matched strategic development screen (seed 271828)

Results are W-D-L in eight games per opponent, six opponents per model.
The overnight opponent is the original pure self-play run's iteration 1500
latest checkpoint (12,000 games and 45,000 updates).

| Checkpoint | V1 | V2 | V3 | Expert | Mixed-25 | Overnight | Aggregate W-D-L / score | Move ratio |
|---|---|---|---|---|---|---|---|---:|
| Expert | 3-0-5 | 0-0-8 | 6-0-2 | 4-0-4 | 7-0-1 | 8-0-0 | 28-0-20 / 58.3% | 73% |
| Original mixed-25 | 0-0-8 | 1-1-6 | 7-0-1 | 1-0-7 | 4-0-4 | 8-0-0 | 21-1-26 / 44.8% | 75% |
| Control-10 | 0-0-8 | 0-0-8 | 7-0-1 | 1-0-7 | 3-0-5 | 7-0-1 | 18-0-30 / 37.5% | 65% |
| A-10 | 3-0-5 | 1-0-7 | 7-0-1 | 3-0-5 | 4-2-2 | 8-0-0 | 26-2-20 / 56.3% | 76% |
| B-10 | 1-0-7 | 0-0-8 | 7-0-1 | 3-1-4 | 6-1-1 | 7-0-1 | 24-2-22 / 52.1% | 75% |
| C-10 | 2-0-6 | 0-0-8 | 7-0-1 | 3-0-5 | 7-0-1 | 7-0-1 | 26-0-22 / 54.2% | 74% |

The expert's V2 record here is 0/8 despite positive wins in the historical
sweep, which illustrates opening-set sensitivity. All regularized variants
improved their direct score against the expert relative to the control,
but remained below 50% in this four-family screen. A-10's reference scores
were encouraging; C-10 had the best policy/value retention. The improved
tactics of the control (36/36 versus baseline 32/36) coexist with a worse
strategic score, directly reproducing the selection failure.

| Checkpoint | Held-out policy CE | Top-1 | Held-out MSE | Searched policy | Raw policy | Raw value |
|---|---:|---:|---:|---:|---:|---:|
| Expert | 1.135 | 78.16% | 0.981 | 32/36 | 18/36 | 21/28 |
| Original mixed-25 | 1.773 | 60.66% | 1.377 | 36/36 | 28/36 | 13/28 |
| Control-10 | 1.704 | 61.96% | 1.306 | 36/36 | 24/36 | 20/28 |
| A-10 | 1.276 | 75.80% | 1.125 | 36/36 | 27/36 | 23/28 |
| B-10 | 1.408 | 73.90% | 1.068 | 35/36 | 24/36 | 19/28 |
| C-10 | 1.180 | 78.38% | 0.920 | 32/36 | 20/36 | 23/28 |

### Targeted follow-ups

The C continuation is an exact resume to 20 iterations, 160 cumulative
games and 600 updates, with a preserved 25-iteration cosine schedule.
The C-96 pilot changes only training search simulations from 48 to 96,
keeping 80 games and 300 updates. The search probe's lower V1 agreement
and target mass in noisy 48-simulation training motivates the stronger
search test. It was an exploratory test of target quality; the probe alone
cannot isolate the impact of noise and simulations.

| Model | Training sims | Iteration | Held-out CE | Top-1 | Value MSE | Mean predicted value |
|---|---:|---:|---:|---:|---:|---:|
| C-10 | 48 | 10 | 1.180 | 78.38% | 0.920 | -0.089 |
| C-20 | 48 | 20 | 1.176 | 78.31% | 0.906 | -0.132 |
| C-96 | 96 | 10 | 1.197 | 77.15% | 0.915 | +0.022 |

The preserved final online replay sources show the following target
distributions. Counts refer to replay positions. Entropy is computed on
the stored legal-action target distributions.

| Model | Self W-D-L rows | Competent W-D-L rows | Competent target entropy | Competent movement mass |
|---|---|---|---:|---:|
| Control-10 | 793-0-767 | 0-98-419 | 1.803 | 37.9% |
| A-10 | 724-196-704 | 0-0-516 | 1.765 | 43.8% |
| B-10 | 805-196-781 | 21-0-417 | 1.760 | 37.0% |
| C-10 | 801-196-776 | 58-0-476 | 1.565 | 49.0% |
| C-20 | 1430-196-1388 | 120-0-1027 | 1.698 | 44.6% |
| C-96 | 841-196-819 | 90-0-460 | 1.686 | 47.0% |

The competent-opponent outcomes remain strongly loss-dominated. C-96
stores more positive competent-opponent rows than C-10, but the two runs
have different trajectories and lengths; this alone does not establish
that the higher simulation budget improves strategic policy targets.

### Matched follow-up development screen (seed 1618033)

| Checkpoint | V1 | V2 | V3 | Expert | Aggregate W-D-L / score | Searched / raw policy / raw value | Movement ratio |
|---|---|---|---|---|---|---|---:|
| Expert | 2-0-6 | 1-0-7 | 6-0-2 | 4-0-4 | 13-0-19 / 40.6% | 32/36, 18/36, 21/28 | 69% |
| A-10 | 2-0-6 | 4-0-4 | 4-0-4 | 3-1-4 | 13-1-18 / 42.2% | 36/36, 27/36, 23/28 | 73% |
| C-10 | 4-0-4 | 4-0-4 | 6-0-2 | 7-0-1 | 21-0-11 / 65.6% | 32/36, 20/36, 23/28 | 74% |
| C-20 | 3-0-5 | 2-0-6 | 5-0-3 | 4-2-2 | 14-2-16 / 46.9% | 32/36, 22/36, 25/28 | 77% |
| C-96 | 2-0-6 | 2-0-6 | 8-0-0 | 3-1-4 | 15-1-16 / 48.4% | 33/36, 23/36, 23/28 | 75% |
| Control-43-5 | 0-0-8 | 1-0-7 | 5-0-3 | 1-1-6 | 7-1-24 / 23.4% | 35/36, 19/36, 11/28 | 74% |
| C-43-5 | 2-0-6 | 2-0-6 | 6-0-2 | 6-0-2 | 16-0-16 / 50.0% | 34/36, 19/36, 19/28 | 69% |

The C-10 seed-42 checkpoint ranked first under the predetermined selection
criterion, with 8/16 wins against V1/V2 versus A-10's 6, C-20's 5 and
C-96's 4. Its head-to-head score was 87.5%. The same C method with seed
43 performed better than its unanchored control on strategic opponents
and against the expert in this small screen. C-20 improved raw-value
competency to 25/28 while strategic performance fell relative to C-10.
Doubling training search simulations did not improve the V1/V2 result
on these openings. **C-10 was locked as the sole challenger for the
new final opening set before reading any final outcomes.**

### Final held-out evaluation and selection

The final set used seed 31415927 and twelve new opening families with two
playing sides per opponent. The opening audit independently verified zero
overlap with the 266 known training/expert families, 24 previous historical
evaluation families, and both four-family development sets. The 192 games
were played at 96 simulations. The final report was used once with the
locked C-10 candidate.

| Checkpoint | V1 | V2 | V3 | Expert head-to-head | Overall W-D-L / score | V1/V2/V3 score | Move ratio |
|---|---|---|---|---|---|---:|---:|
| Original expert | 4-0-20 | 6-0-18 | 17-0-7 | 10-4-10 | 37-4-55 / 40.63% | 37.50% | 75.55% |
| C-10 | 4-0-20 | 8-0-16 | 22-0-2 | 11-1-12 | 45-1-50 / 47.40% | 47.22% | 74.48% |

Reference opponent score changed by 0.0 percentage points against V1,
+8.33 against V2 and +20.83 against V3. Paired family bootstrap mean
reference improvement was +9.72 percentage points, interval [0.0, +18.06]
percentage points at 95%. The direct C-10 expert score was 47.92%, paired
family interval [31.25%, 64.58%]. Although C-10 improved the measured
reference aggregate, the lower paired bound did not establish strictly
positive improvement, and its direct expert score remained below 50%.
The regression-aware selector returned `eligible: false` and
`selected: expert`. The result reflects both uncertainty and limited
sample size. The original expert remains the experimental baseline.

The final tactical comparison was 32/36 searched, 18/36 raw policy, 21/28
raw value for expert and 32/36, 20/36, 23/28 for C-10. Its held-out
policy agreement was 78.38%, CE 1.180, value MSE 0.920 and exact-suite value
MSE 0.29. The final opening set is reserved for this completed comparison;
future tuning should use new development openings.

### Tests, CUDA verification and resource accounting

- The complete test suite passed **170 tests** on CPU in 38.97 seconds on
  the final implementation. The new regression cases cover validation
  leakage, immutable expert targets and online FIFO eviction, sampling
  proportions/replacement, deterministic replay restoration, legal target
  masks and perspective, source fingerprints, legacy historical replay,
  learning-rate validation and constant scheduling, independently proved
  exact training rows, and rejection of a strategically weaker model
  with better tactical scores.
- Real CUDA training ran on the RTX 5070 Ti Laptop GPU with PyTorch
  2.14.1+cu130, BF16 and the existing local virtual environment. The
  seed-42 C checkpoint at iteration 3 was resumed into an independent
  run through iteration 4. Model tensors, optimizer state, scheduler state,
  game-generation provenance, both online replay arrays and cursors, and
  all three source RNG states matched the original iteration-4 checkpoint.
  This comparison included 120 cumulative optimizer updates and the actual
  GPU-generated game traces. Result is recorded in
  `exports/expert_anchor_cuda_resume.json`.
- Additional real source validation reconstructed 4,218 original mixed
  online rows, keeping 4,216 after expert-validation exclusion, and all
  2,307 online rows from C-10's sourced snapshot. A separate CUDA restoration
  of C iteration 4 after adding mask reconstruction again loaded all 13,314
  expert, 855 self-play and 192 competent rows. Details are in
  `exports/expert_anchor_source_validation.json`.
- The primary four-way run recorded 297.74 wall seconds including loading
  and publication, seed-43 replication 139.58 seconds, first development
  evaluation 376.35 seconds, follow-up development evaluation 302.24 seconds.
  Additional C-20 iterations recorded 54.93 seconds and C-96 96.16 seconds
  in their measured iteration timers. The CUDA resume iteration was 5.80
  seconds. The first two diagnostic audits and gradient probe ran as short
  separate commands; their original reports lack a dedicated wall timer.
  Aggregate resource accounting after the final evaluation is listed below.

### Remaining weaknesses and next experiments

The compact network retains blind spots against V2, and the expert
value target itself reflects realized teacher play. Neither tactical
accuracy nor expert-validation policy agreement is sufficient for
strategic acceptance. Calibration across expert and learner gameplay
distributions still merits dedicated study, as does the behavior when
competent-opponent outcomes contain a broader mix of wins and losses.

The next targeted experiment should retain C's 40% expert anchor and
1e-4 initial rate and add higher-quality action labels for learner-visited
positions, using V1/V2 teacher recommendations or exact labels in tractable
endgames. Compare against the same C checkpoint protocol at a matched
game/update budget. The observed cross-distribution policy-gradient conflict
also motivates a policy-only legal-masked distillation experiment on
learner-visited states. Its loss could be KL of the frozen expert's legal
distribution against the learner's legal distribution. Value supervision
should remain independent of the frozen expert's overconfident estimates.
The current version includes configurable expert policy/value multipliers
for such ablations and the separate exact source. The synthetic proof set
has 20 losses, 81 draws and 27 wins and its SHA-256 is
`39f1c686daadb26101059635e16e681e9b16f4cd096d1e4f277c6482c5bce725`.
Its finite-horizon, zero-inventory custom positions offer targeted verified
supervision; realistic long-horizon wall-play generalization requires
other data. No primary experiment used this dataset.

A fresh 25-iteration C run is 200 training games and 750 optimizer updates.
Seed-42 C's measured ten iterations took 59.09 seconds (56.16 game generation,
2.38 optimizer updates, remainder diagnostics/overhead) and occupied 42.89 MiB.
If these timings and trace lengths remain representative, budget approximately
3–4 minutes of training and 100–130 MiB of storage per 25-iteration seed
with every checkpoint retained. A paired 12-family strategic gauntlet
adds several minutes per finalist. These are measured-throughput estimates,
not a sustained-training guarantee. Archive sizes grow as replay accumulates.
The 100-iteration extrapolation is roughly 10–15 minutes of generation and
optimization and 0.5–1 GiB if archiving every iteration, before gameplay
evaluation. A staged, multi-seed 25-iteration experiment with strategic
checks at multiple archived checkpoints is preferable to selecting by
iteration count.

Final held-out gameplay took 257.58 seconds (process CPU 230.27 seconds,
CUDA peak allocated 37.77 MiB). Development gauntlets took 353.84 and
276.48 process CPU seconds, with CUDA peak allocated 45.14 and 43.91 MiB.
These are allocated PyTorch tensor peaks during the gauntlets; they do
not include all GPU driver or training allocations. The timed training
and gameplay stages total 1,530.38 seconds (25.51 minutes), including the
CUDA resume iteration and conservatively counting the full recorded
ablation wall times. Additional untimed audit/probe commands and proof
generation were short; elapsed command observations keep the combined
experimental work approximately within the requested 30-minute ceiling,
with the normal CPU regression suite accounted separately. No prolonged
training job was launched.

The new checkpoint directories occupy approximately 360 MiB combined,
including all intermediate checkpoints and matching replay snapshots.
Full reports are retained as JSON under `exports/`; the compact,
reproducible numerical evidence is tracked in
`audit_results/expert_anchored_rl.json`.

## 5. Reproduction

Run the following PowerShell commands from the feature worktree. All paths used
in actual runs are relative to that worktree except the existing baseline
artifacts and CUDA Python interpreter, which remain in the original checkout.
Choose fresh output paths when repeating an experiment.

```powershell
$Base = 'C:\Projects\Detour'
$Tag = 'guided_v1_20261219_154358'
$Python = "$Base\.venv\Scripts\python.exe"
$Expert = "$Base\checkpoints\$Tag\expert\best_validation.pt"
$Dataset = "$Base\data\$Tag\expert.npz"
$Mixed = "$Base\checkpoints\$Tag\mixed"
$OldReports = "$Base\exports\$Tag"
$env:OMP_NUM_THREADS = '4'

& $Python -m detour expert-ablation --initial $Expert --dataset $Dataset `
  --base-metrics "$Mixed\metrics.json" --output-dir checkpoints\expert_anchor_seed42 `
  --iterations 10 --seed 42 --device cuda
& $Python -m detour expert-ablation --initial $Expert --dataset $Dataset `
  --base-metrics "$Mixed\metrics.json" --output-dir checkpoints\expert_anchor_seed43 `
  --iterations 5 --seed 43 --device cuda

$Historical = @("expert=$Expert", "m5=$Mixed\iter_0005.pt", "m10=$Mixed\iter_0010.pt",
  "m15=$Mixed\iter_0015.pt", "m20=$Mixed\iter_0020.pt", "m25=$Mixed\iter_0025.pt",
  "mixed_latest=$Mixed\latest.pt")
& $Python -m detour expert-audit --dataset $Dataset --checkpoints $Historical `
  --legacy-replay $Historical[1] --legacy-replay $Historical[2] `
  --legacy-replay $Historical[3] --legacy-replay $Historical[4] --legacy-replay $Historical[5] `
  --search-probe "$Mixed\iter_0025.pt" --device cuda --output exports\expert_anchor_historical.json

$Run = (Resolve-Path checkpoints\expert_anchor_seed42).Path
$Intermediate = @("expert=$Expert")
foreach ($Name in 'control','A','B','C') {
  foreach ($I in 1,3,5,10) {
    $File = 'iter_{0:D4}.pt' -f $I
    $Intermediate += "$Name-${I}=$Run\$Name\$File"
  }
}
& $Python -m detour expert-audit --dataset $Dataset --checkpoints $Intermediate `
  --device cuda --output exports\expert_anchor_intermediate.json
& $Python -m detour expert-gradients --dataset $Dataset --mixed-checkpoint "$Mixed\iter_0025.pt" `
  --checkpoints "expert=$Expert" "mixed=$Mixed\iter_0025.pt" "C=$Run\C\iter_0010.pt" `
  --device cuda --output exports\expert_anchor_gradients.json
& $Python -m detour exact-data --output data\expert_anchor_exact_seed7301.json --count 128 --seed 7301

& $Python -m detour train --resume "$Run\C\iter_0003.pt" --iterations 1 `
  --output-dir checkpoints\expert_anchor_cuda_resume

# Individual equivalent C pilot from the original weights:
& $Python -m detour train --profile guided_short --init-weights $Expert `
  --expert-dataset $Dataset --replay-source expert 0.4 --replay-source self_play 0.3 `
  --replay-source competent 0.3 --learning-rate 0.0001 --min-learning-rate 0.00001 `
  --schedule-iterations 25 --iterations 10 --opponent-nodes 1500 --archive-interval 1 `
  --diagnostic-interval 1 --seed 42 --device cuda --output-dir checkpoints\example_C

# An explicit historical neural source or independently verified exact source can be
# added using --historical-checkpoint or --exact-dataset plus a positive matching
# --replay-source historical/exact weight. Rebalance all desired source weights.

$Candidates = @("expert=$Expert", "mixed25=$Mixed\iter_0025.pt",
  "control=$Run\control\iter_0010.pt", "A=$Run\A\iter_0010.pt",
  "B=$Run\B\iter_0010.pt", "C=$Run\C\iter_0010.pt")
$Overnight = "$Base\checkpoints\movement_v2_overnight_20261218_225345\latest.pt"
$Exclusions = @('--expert-dataset', $Dataset,
  '--training-metrics', "$Mixed\metrics.json",
  '--training-metrics', "$Run\control\metrics.json",
  '--training-metrics', "$Run\A\metrics.json",
  '--training-metrics', "$Run\B\metrics.json",
  '--training-metrics', "$Run\C\metrics.json",
  '--exclude-report', "$OldReports\checkpoint_sweep.json",
  '--exclude-report', "$OldReports\comparison.json",
  '--exclude-report', "$OldReports\expert_gauntlet.json")
& $Python -m detour gauntlet --candidates $Candidates `
  --opponents v1 v2 v3 "expert=$Expert" "mixed25=$Mixed\iter_0025.pt" "overnight=$Overnight" `
  --device cuda --sims 96 --families 4 --seed 271828 @Exclusions `
  --output exports\expert_anchor_development.json

& $Python -m detour train --resume "$Run\C\iter_0010.pt" --iterations 10 `
  --output-dir checkpoints\expert_anchor_C20
& $Python -m detour train --profile guided_short --init-weights $Expert `
  --expert-dataset $Dataset --replay-source expert 0.4 --replay-source self_play 0.3 `
  --replay-source competent 0.3 --learning-rate 0.0001 --min-learning-rate 0.00001 `
  --schedule-iterations 25 --iterations 10 --opponent-nodes 1500 --archive-interval 1 `
  --diagnostic-interval 1 --seed 42 --device cuda --sims 96 --output-dir checkpoints\expert_anchor_C96
$Replication = (Resolve-Path checkpoints\expert_anchor_seed43).Path
$C20 = (Resolve-Path checkpoints\expert_anchor_C20).Path
$C96 = (Resolve-Path checkpoints\expert_anchor_C96).Path
$MoreExclusions = $Exclusions + @('--training-metrics', "$C20\metrics.json",
  '--training-metrics', "$C96\metrics.json", '--exclude-report', 'exports\expert_anchor_development.json')
foreach ($Name in 'control','A','B','C') {
  $MoreExclusions += @('--training-metrics', "$Replication\$Name\metrics.json")
}
$FollowupCandidates = @("expert=$Expert", "A10=$Run\A\iter_0010.pt",
  "C10=$Run\C\iter_0010.pt", "C20=$C20\iter_0020.pt", "C96=$C96\iter_0010.pt",
  "control43=$Replication\control\iter_0005.pt", "C43=$Replication\C\iter_0005.pt")
& $Python -m detour gauntlet --candidates $FollowupCandidates --opponents v1 v2 v3 "expert=$Expert" `
  --device cuda --sims 96 --families 4 --seed 1618033 @MoreExclusions `
  --output exports\expert_anchor_followup_dev.json

$FinalExclusions = $MoreExclusions + @('--exclude-report', 'exports\expert_anchor_followup_dev.json')
& $Python -m detour gauntlet --candidates "expert=$Expert" "C10=$Run\C\iter_0010.pt" `
  --opponents v1 v2 v3 "expert=$Expert" --device cuda --sims 96 --families 12 `
  --seed 31415927 @FinalExclusions --output exports\expert_anchor_final.json
& $Python -m detour compare-expert --report exports\expert_anchor_final.json `
  --candidate C10 --baseline expert --simulations 96 --min-families 12 `
  --output exports\expert_anchor_selection.json
& $Python audit_results\reproduce_expert_anchor_evidence.py --original-root $Base `
  --output-dir exports\expert_anchor_secondary_reproduction

# Proposed subsequent 25-iteration reproduction with an independent seed.
# Use a fresh directory and run strategic selection before adopting a checkpoint.
& $Python -m detour train --profile guided_short --init-weights $Expert `
  --expert-dataset $Dataset --replay-source expert 0.4 --replay-source self_play 0.3 `
  --replay-source competent 0.3 --learning-rate 0.0001 --min-learning-rate 0.00001 `
  --schedule-iterations 25 --iterations 25 --opponent-nodes 1500 --archive-interval 1 `
  --diagnostic-interval 1 --seed 44 --device cuda --output-dir checkpoints\expert_anchor_seed44_C25

$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
& $Python -m pytest -o addopts='' -q --tb=short
```

## 6. Local artifacts

All experimental created checkpoints, matching replay generations, training
metrics, and JSON evaluation reports remain under the feature worktree's
ignored `checkpoints/`, `data/`, and `exports/`. The original
`C:\Projects\Detour` checkpoint and data directories were read as inputs.
No model/replay binaries are tracked in the branch.

Important raw reports in the feature worktree are
`expert_anchor_historical.json`, `expert_anchor_intermediate.json`,
`expert_anchor_gradients.json`, `expert_anchor_online_targets.json`,
`expert_anchor_development.json`, `expert_anchor_followup_dev.json`,
`expert_anchor_final.json`, `expert_anchor_selection.json`,
`expert_anchor_cuda_resume.json`, `expert_anchor_source_validation.json`
and `expert_anchor_opening_validation.json`. The two ablation run folders
have their own `ablation.json` and per-configuration `metrics.json`.
