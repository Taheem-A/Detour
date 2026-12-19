# Training readiness and overnight planning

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
