# Independent benchmarks and profiling

Target hardware verified in [VALIDATION.md](VALIDATION.md). All figures below were measured during this audit. Raw output is retained in `audit_results/`. The original implementation's measurements are historical and are not used as audit measurements.

## Algorithmic baseline — 5×5

Final code `a179b9e`, CPU, 3 walls/player, maximum 60 plies, seed 20261218, six games per unordered pair (60 complete games, three per starting seat for each pair). No checkpoint and no persistent solved DB. Shared configured ceilings were 0.10 s per move, depth 2, and 40 simulations; wall time was measured around actual agent calls. Tournament elapsed 3.1464 s.

| Agent | W-D-L (24 games) | Score | Approx. 95% score CI | Relative Elo (V0=1000) | Actual ms/move | Total nodes | Total sims |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V2 Minimax | 21-0-3 | 87.5% | 69.0–95.7% | 2024.5 | 2.786 | 22,844 | 0 |
| V5 Hybrid, no checkpoint | 21-0-3 | 87.5% | 69.0–95.7% | 2024.5 | 9.733 | 98,072 | 0 |
| V1 Heuristic | 12-0-12 | 50.0% | 31.4–68.6% | 1629.5 | 1.028 | 6,488 | 0 |
| V3 MCTS | 6-0-18 | 25.0% | 12.0–44.9% | 1342.3 | 5.912 | 8,294 | 5,000 |
| V0 Random | 0-0-24 | 0.0% | 0.0–13.8% | 1000.0 | 0.036 | 131 | 0 |

This is a fixed starting-position, low-budget baseline. Deterministic agents can repeat a line under different seeds; intervals and regularized Bradley-Terry Elo are descriptive estimates for this experiment. Different engines report different work units, and matching ceilings do not equate to matching time or work. The V2/V5 matchup split its six games 3–3. The earlier audit run also returned the same standings but different measured times; the final code timings above include tactical checks and call overhead.

Reproduce with:

```powershell
python -m detour benchmark --agents v0_random v1_heuristic v2_minimax v3_mcts v5_hybrid --board-size 5 --walls 3 --max-plies 60 --games-per-pair 6 --time-limit 0.10 --max-depth 2 --max-sims 40 --seed 20261218 --device cpu --export-stem audit_algorithmic_final_5x5
```

## CUDA end-to-end checkpoints — 7×7

The first bounded two-generation experiment used compact 4×64 architecture, 8 walls/player, 200 max plies, seed 20261218, 4 games/iteration, 16 simulations, batch-games 4, training batch 64, 12 updates/iteration, replay capacity 3,000, CUDA BF16, two evaluation games vs V0. Cancellation requested via the progress callback after iteration 1 returned `interrupted=True`; iteration 2 resumed from the corresponding immutable checkpoint and replay. Parameter tensors changed and losses were finite. All 743 samples had finite planes and probabilities, unit-sum policies, zero probabilities on illegal actions and values in {-1,0,+1}. A separate scripted-game test verified exact value-target sign and legality; the aggregate sample checks alone would not prove trajectory legality.

| Generation | Games | Samples | Mean plies | Self-play s | Samples/s | Gradient updates | Gradient s | Updates/s | Total loss | LR after step |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 (cold) | 4 | 382 | 95.50 | 20.396 | 18.7 | 12 | 1.441 | 8.3 | 1.84820 | 0.00055 |
| 2 (resumed) | 4 | 361 | 90.25 | 3.382 | 106.7 | 12 | 0.098 | 122.4 | 2.05244 | 0.00010 |
| Combined | 8 | 743 | 92.875 | 23.778 | 31.2 | 24 | 1.539 | 15.6 | — | — |

Combined self-play-only throughput ~1,211 games/hour (cold/resume mixture). Peak Torch allocated 86.83 MiB, reserved 108 MiB, sampled peak process RSS 2,234 MiB, sampled system RAM 16,412 MiB, sampled GPU device memory 304 MiB; 49 monitoring samples captured across training and the checkpoint match. Mean system CPU 9.4%, peak 17.1%; mean sampled GPU utilization 7.6%, peak 31%. Training directory including four `.pt` copies, snapshots, metrics and match exports occupied 15,474,409 bytes at measurement (~14.76 MiB). These results were recorded during the training-generation fix sequence, before the final budget/state hardening.

### Higher-search final-code pilot

One complete generation on final code `a179b9e`: compact, 7×7, 8 walls/player, 200 max plies, seed 20261219, 8 games, 48 simulations, 8 concurrent games, training batch 128, 30 updates, replay capacity 30,000, two eval games at 24 sims. CUDA initialized before measurement; BF16 AMP was observed.

| Metric | Measured value |
| --- | ---: |
| Self-play games / samples | 8 / 533 |
| Mean game length | 66.62 plies |
| Self-play elapsed / throughput | 22.860 s / **1,260 games/hour** / **23.3 samples/s** |
| Training elapsed / gradient throughput | 2.183 s / **13.74 updates/s** |
| Iteration elapsed incl. eval (excludes checkpoint I/O) | 26.894 s |
| End-to-end elapsed incl. initialization + persistence | **28.660 s** (~1,005 self-play games/hour) |
| Policy / value / total losses | 1.97551 / 0.29814 / 2.27365 |
| CPU usage, sampled system average / maximum | 8.19% / 12.4% |
| Process CPU, sampled average / max (100% = one logical core) | 92.42% / 102.7% |
| GPU utilization, sampled average / maximum | 6.95% / 24.0% |
| Sampled peak process RSS / system RAM used | 2,386.9 MiB / 16,396.2 MiB |
| Peak Torch allocated / reserved VRAM | 89.55 MiB / 112.0 MiB |
| Sampled peak GPU device-wide memory | 308 MiB |
| One trained checkpoint / matching 533-sample replay | 3,845,780 bytes / 27,004 bytes |
| Total run directory at measurement | 11,593,185 bytes (~11.06 MiB) |

38 monitor samples at approximately 0.5 s intervals (plus nvidia-smi query time). CPU uses psutil system/process measurements, GPU uses NVIDIA SMI utilization and device memory, process RSS is sampled. Torch peak counters are allocator peaks, not total device usage. Sampling may miss brief spikes. Small-batch Python search is a major bottleneck in this pilot, inferred from the low GPU utilization; further profiling would be needed to attribute all time.

### Checkpoint-versus-checkpoint CLI validation on final code

Two distinct checkpoints from the two-generation run competed under explicit named participants and different budgets. Boards 7×7, 8 walls, 200 plies; seed 321, two games (balanced starts), CUDA, 5 s time ceiling for both, 8 vs 12 simulation ceilings. `audit_checkpoint_final.json` records SHA-256 fingerprints, distinct budgets, actual totals and individual results.

| Participant | W-D-L | Score | Relative Elo (iter1=1000) | Actual ms/move | Nodes | Sims |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| V4-iter1 (8 sims) | 1-1-0 | 75% | 1000.0 | 99.831 | 16,914 | 1,304 |
| V4-iter2 (12 sims) | 0-1-1 | 25% | 852.8 | 7.097 | 25,822 | 1,968 |

Game 1 draw at 200 plies, 17.02 s; game 2 P1 win at 128 plies, 0.82 s. First-game decision time dominated the V4-iter1 average, consistent with a cold CUDA inference/startup cost; the exact source of the cold delay was not isolated. Deadline checks are cooperative around inference waves. These two games establish functionality, not comparative model strength. An earlier equal-8-simulation two-game validation also completed (draw at 200, P1 win at 110). Neither sample supports a general strength ranking.

## Settings hardware profiler (final code)

Executed the desktop Settings save workflow and live profiler with Torch CPU threads set to 2. Engine ran 60 complete random 7×7 games, 6,814 plies in 0.1519 s, **44,853 plies/s** (394.95 games/s). This is lower than the baseline implementation's historical ~66,800 plies/s. Audit and environment changes were not isolated to attribute the difference. Compact FP32 inference used 3 warmup batches and 20 timed batches per size, with CUDA synchronization before/after timing.

| Batch | CPU samples/s | CUDA samples/s | CUDA/CPU |
| ---: | ---: | ---: | ---: |
| 1 | 859.8 | 462.8 | 0.54× |
| 8 | 2,547.8 | 4,624.3 | 1.81× |
| 32 | 6,767.3 | 23,095.6 | 3.41× |
| 128 | 7,671.4 | 94,171.7 | 12.28× |

Raw settings-worker profile: `audit_results/engine_inference_profile.json`. Synthetic inference is distinct from self-play or training throughput.
