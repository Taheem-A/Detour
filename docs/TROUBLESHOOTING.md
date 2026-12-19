# Detour — Troubleshooting & Known Limitations

## 1. Troubleshooting

### Virtual Environment Missing
If `launch_detour.bat` reports `.venv\Scripts\python.exe` not found:
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy pygame-ce pytest psutil
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu130
```
For machines without an NVIDIA CUDA GPU, install CPU-only PyTorch instead:
```powershell
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```
Detour automatically falls back to CPU (`resolve_torch_device("auto")`) whenever CUDA is unavailable.

### Board Size Mismatch When Loading a Checkpoint
`DetourResNet`'s policy head has a fixed output dimension `8 + 2 * N * (N - 1)` determined by the `board_size` it was trained on. Loading a `5×5` checkpoint into `V4 Neural MCTS` during a `7×7` match raises an explicit `ValueError` instructing you to match board sizes or select a `7×7` checkpoint. V5 falls back to V2 when a valid trained model for the board size is unavailable. A selected no-jump checkpoint is rejected with a movement compatibility error before either tier uses the weights; train a new v2 checkpoint or use the original checkout.

### Headless Server / CI Execution for GUI Tests
When running `pytest` on a headless machine without a display, `tests/conftest.py` and `tests/test_gui_smoke.py` automatically set `SDL_VIDEODRIVER=dummy` and `SDL_AUDIODRIVER=dummy`.

### Stopping Long Training or Benchmarks Safely
- **GUI:** Click **Safe Stop** (Train Studio) or **Cancel** (Benchmarks / Analyze / Play).
- **CLI:** Press `Ctrl+C` once. `SelfPlayTrainer` intercepts `SIGINT` cleanly via `CancelToken` and retains the latest complete generation, finishing any started optimizer phase before saving. Keep the generation-specific replay snapshot with its checkpoint.

---

## 2. Known Limitations (Explicitly Disclosed)

See [DEFECTS.md](../DEFECTS.md) and [TRAINING_READINESS.md](../TRAINING_READINESS.md) for the independent audit and remaining validation limits. Legacy trained checkpoints without a generation-linked replay buffer can be used for games but cannot be exactly resumed. Legacy proof database rows are retained and ignored until re-solved.

1. **No Pre-Trained Superhuman Checkpoint Included:** The repository ships with a validated, GPU-accelerated RL training pipeline rather than a multi-day pre-trained `7×7` model. Running V4 without a trained checkpoint explicitly flags `UNTRAINED MODEL (RANDOM WEIGHTS)` and should not be mistaken for strong play until trained via `detour train` or Train Studio.
2. **Exact Solving Scope:** Full `7×7` Detour with 8 walls per player (92 possible actions) is computationally intractable for exhaustive single-machine exact solving. `ExactSolver` solves small boards (`2×2`, `3×3`, low-wall `4×4`, unwalled `5×5`) and tight endgames (`remaining_plies <= 8`), and returns `UNKNOWN` whenever resource budgets expire rather than guessing.
3. **Pure-Python Search Speed:** Core engine speed (44,853 plies/s in the audit profiler) is fast for Python thanks to bitboard BFS and shortest-path edge filtering, yet deeper search (`depth >= 6` on `7×7`) remains slower than compiled C++/Rust engines.
4. **Windows Multiprocessing Overhead:** On Windows (`spawn`), spinning up multi-process CPU workers carries per-process startup overhead; for local RTX 5070 Ti training, single-process lockstep **batched GPU self-play** (`self_play_workers=1`, `self_play_batch_games=8..24`) is substantially faster and lower-memory than multi-process CPU workers.
5. **Fixed Board-Size Neural Policy Head:** Each trained `DetourResNet` checkpoint is specialized to one board dimension $N \times N$ (a future fully-convolutional policy head could generalize across board sizes).
