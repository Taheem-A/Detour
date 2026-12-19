# Training readiness and overnight planning

## Training overhaul — current recommendation

The original 1,500-iteration movement-v2 run was functionally successful but strategically weak. Both historical V4 checkpoints reproduced zero pawn movement against V1. The prior overnight configuration below is historical. Use the evidence and staged expert/gauntlet commands in [the neural training overhaul report](docs/NEURAL_TRAINING_OVERHAUL.md) for subsequent experiments. The new infrastructure has passed bounded CPU/CUDA validation, while playing strength against competent opponents remains unestablished.

## Movement v2 — previous recommendation (historical)

**Decision: ready for bounded movement-v2 self-play and review.** Actual CUDA BF16 training, checkpoint resumption, complete gameplay and independent solver/trajectory checks have passed. For sustained unattended runs, full-buffer snapshot I/O, thermal behaviour, and long-horizon learning remain unmeasured.

Keep 7x7, 8 walls/player, 200 maximum plies, compact network (4x64), 48 simulations per turn, 8 games/generation, 8 concurrent games, one worker, CUDA BF16, 128 batch / 30 updates per generation, and 30,000 replay entries. The 2-generation smoke used precisely these settings, including 6 V0 evaluation games at 32 simulations every second iteration and the first iteration.

Observed iteration times were 51.463 s initially and 28.130 s after resumption; self-play rates were 14.3 and 26.5 samples/s. A 1,200-generation run under just those observed iteration rates would take roughly 9.4–17.2 hours before additional snapshot overhead. Time can change as game lengths, search, and replay occupancy change. A fresh **500-generation** run (4,000 games and 15,000 requested optimizer steps) is a better initial overnight target: approximately 3.9–7.1 hours at these measured rates, plus checkpoint I/O. For a longer-run thermal/replay assessment, monitor the first 20 generations before leaving it unattended.

Generation-2 checkpoint size was about 3.67 MiB; its 1,149-sample replay was 54.7 KiB. A linear extrapolation to 30,000 entries is roughly 1.4 MiB per full compressed snapshot, with variability by trajectory. Model and full-buffer snapshot archives could total roughly 2.5 GiB across 500 generations (ignoring transient copies, aliases and compression changes). Reserve at least 10 GiB free and monitor actual growth. Peak Torch reserved memory during the pilot was 112 MiB and process RSS 2.36 GiB.

### Launch command for a new run

Run from the movement-v2 feature branch in the original local installation after review. The schedule is initialized across 500 iterations; Ctrl+C requests safe stop and the generation-matched checkpoint can be resumed with the remaining iteration count. Use the explicit fresh directory in the command to isolate the new ruleset.

```powershell
Set-Location 'C:\Projects\Detour'
.\.venv\Scripts\python.exe -m detour train --profile short_experiment --board-size 7 --walls 8 --max-plies 200 --arch compact --iterations 500 --games-per-iter 8 --sims 48 --workers 1 --device cuda --seed 20261220 --output-dir ("checkpoints\movement_v2_overnight_" + (Get-Date -Format "yyyyMMdd_HHmmss"))
```

No extended or overnight training was initiated for this milestone. The legacy 20-generation pilot is preserved; its policy and historical proof artifacts are incompatible with v2. The new smoke checkpoint can be selected for gameplay or a separate continuation, but its original two-iteration cosine schedule has reached the minimum learning rate. Start the overnight experiment fresh to obtain the intended 500-iteration schedule.

The two-generation evidence is a functional validation, not sufficient to estimate long-run playing strength, full occupancy performance, hard real-time inference latency, or recovery from an abrupt power loss.

---

## Previous no-jump training plan (historical)

**Decision: conditional readiness for bounded and staged 7×7 experiments.** The audited branch corrects the reproducible critical and high-severity proof and training-state defects, and CUDA BF16 training works on the target workstation. An unattended multi-hour run has not been validated under sustained thermal, full-buffer, checkpoint-I/O, or power-loss conditions. Extended or overnight training was not launched.

## Validated capability

- Windows 11, Intel Core Ultra 9 275HX, RTX 5070 Ti Laptop GPU (12,227 MiB), 31.43 GiB usable RAM, Python 3.14.7 and PyTorch 2.14.1+cu130. CUDA arithmetic and BF16 were verified; pygame and CPU execution exercised.
- Two 7×7 training generations produced 8 complete games, 743 samples, 24 successful optimizer updates, finite losses and changed parameters. Stop after the first generation, reopen and resume, and play both saved checkpoints through complete V4 games succeeded.
- A separate final-code 48-simulation pilot produced 8 games, 533 samples and 30 updates in 28.660 s end-to-end. See [BENCHMARKS.md](BENCHMARKS.md) for exact measurements and the 45 added regression cases in [VALIDATION.md](VALIDATION.md).

## Suggested staged 7×7 overnight configuration

Use the `short_experiment` architecture with a controlled iteration limit and an initial pilot. The existing `overnight` preset (standard 6×96 network, 96 games/iteration, 160 simulations, 24 concurrent games) has not been timed and is substantially larger than the workload measured here.

| Parameter | Recommended staged configuration | Rationale |
| --- | --- | --- |
| Board / walls / horizon | 7×7 / 8 per player / 200 plies | Matches measurements and intended game. |
| Architecture | `compact` (4 residual blocks, 64 channels) | Tested BF16 and lower memory risk. |
| Device | CUDA, BF16 AMP | Observed on actual GPU. |
| Self-play games / concurrent games | 8 / 8 | Direct measured final-code workload. |
| Simulations / temperature threshold | 48 / 14 | Direct measured final-code workload. |
| Workers | 1 | Lockstep GPU batching; CPU process overhead avoided. |
| Replay capacity | 30,000 | Tested allocated capacity; full-buffer occupancy and I/O not yet measured. |
| Gradient batch / steps | 128 / 30 per generation | Direct measured workload. |
| LR / min LR | 1e-3 / 1e-4 | Cosine over initial chosen iteration count; hold min on extension. |
| Evaluation | V0 then benchmark fixed saved checkpoints vs V0–V3/V5 | Avoid claims based on a small single opponent sample. |
| Initial pilot | 20 iterations after explicit launch | Validate thermal stability and fill rate including growing replay snapshots. |
| Tentative overnight | 400–600 iterations, 3,200–4,800 self-play games, 12,000–18,000 requested updates | At 28.66 s observed generation wall time, ~3.2–4.8 h under pilot-rate conditions before full-buffer growth, longer game lengths, more eval games, and operating conditions. Allow a 6–8 h window and safe stop if needed. |

The measured 48-simulation pilot consumed ~2.33 GiB peak sampled RSS and 112 MiB Torch-reserved VRAM, so hardware memory headroom is substantial under that workload. GPU utilization averaged ~7%, indicating headroom for future optimization but not a prediction of throughput at larger simulation counts or architecture sizes. The replay ring's raw array payload at 30,000 samples is approximately 80 MiB (planes, policy, mask, value); compressed on-disk growth depends on actual positions/policies. The current code preserves an immutable replay snapshot per generation and archived model+optimizer checkpoint. The measured trained checkpoint was ~3.67 MiB and 533-sample compressed replay was ~26.4 KiB. At 600 iterations, model archives alone are ~2.15 GiB. Extrapolating the small snapshot's compression gives roughly another 0.8 GiB at full capacity, but compression variability, additional aliases and logs matter. Reserve at least 10–15 GiB free for this pilot configuration until full-ring disk usage is measured. Larger profiles need independent estimates.

### Commands for a later authorized run

Use a fresh run directory. Choose the total schedule horizon at the start. The CLI defaults to the short-experiment evaluation schedule (6 games, 32 sims, every 2 iterations plus first), slightly heavier than the two-game pilot.

```powershell
# Short 20-iteration pilot (only when you choose to launch it).
python -m detour train --profile short_experiment --board-size 7 --arch compact --iterations 20 --games-per-iter 8 --sims 48 --workers 1 --device cuda --seed 20261219

# Proposed initial longer run, only after reviewing the 20-iteration pilot.
python -m detour train --profile short_experiment --board-size 7 --arch compact --iterations 400 --games-per-iter 8 --sims 48 --workers 1 --device cuda --seed 20261220
```

The second command creates a new run so its cosine schedule spans the intended 400 iterations. To resume instead, use `--resume checkpoints/<run>/latest.pt --iterations N`; the existing schedule is retained. Ctrl+C requests a complete-generation safe stop; keep the checkpoint and its matching generation-specific replay `.npz` together. Older snapshots with different generation IDs are not silently substituted, and the existing `C:\Projects\Detour` training data was preserved. Legacy checkpoints may play but trained legacy snapshots lacking replay-generation provenance require a separately designed migration or an explicitly chosen fresh-training workflow.

## Remaining validation prior to unattended launch

- Complete the 20-generation CUDA pilot and verify loss finiteness, sustained game rate, GPU temperatures/power, process and system RAM, replay snapshot sizes and safe interruption after a full buffer.
- Review the audit PR and confirm final branch and user runtime installation. File and format compatibility changed intentionally; old proof rows remain present but quarantined, and old trained checkpoints are inference-compatible rather than exactly resumable.
- Evaluate learning empirically using fixed immutable checkpoints, even games per pair and documented search settings against algorithmic baselines. The 2-game V4 comparison was functional validation only.
- Native FP16, power-loss recovery, time-ceiling latency during CUDA cold start, and extended Windows GUI responsiveness remain unverified. CUDA deterministic bit-for-bit training across restarts/devices is not claimed. Seeded CPU self-play reproduced its arrays in a bounded Windows spawn check.
