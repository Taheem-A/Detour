"""Hardware & workload profiler measuring engine throughput and CPU vs GPU neural latency."""

from __future__ import annotations

import os
import platform
import random
import time
from typing import Any

import psutil

from detour.engine import GameConfig, GameState


def profile_engine_throughput(
    board_size: int = 7, walls_per_player: int = 8, num_games: int = 100, seed: int = 7
) -> dict[str, Any]:
    """Measure pure-Python core engine simulation throughput."""
    cfg = GameConfig(board_size=board_size, walls_per_player=walls_per_player, max_plies=200)
    rng = random.Random(seed)
    plies = 0
    t0 = time.perf_counter()
    for _ in range(num_games):
        s = GameState.initial(cfg)
        while not s.is_terminal:
            legal = s.legal_actions()
            s = s.apply_action(rng.choice(legal), validate=False)
            plies += 1
    dt = max(1e-9, time.perf_counter() - t0)
    return {
        "board_size": board_size,
        "movement_ruleset_version": cfg.movement_ruleset_version,
        "action_schema_version": cfg.action_schema_version,
        "games": num_games,
        "total_plies": plies,
        "elapsed_s": round(dt, 4),
        "games_per_second": round(num_games / dt, 2),
        "plies_per_second": round(plies / dt, 1),
    }


def profile_neural_inference(
    board_size: int = 7,
    batch_sizes: tuple[int, ...] = (1, 8, 32, 128),
    iterations: int = 30,
) -> dict[str, Any]:
    """Empirically compare CPU vs CUDA inference throughput across batch sizes.

    Demonstrates why batched GPU evaluation outperforms single-sample GPU launches
    while single-sample CPU can sometimes beat tiny unbatched CUDA transfers.
    """
    import torch
    from detour.neural.network import DetourResNet, NetworkConfig

    cfg = NetworkConfig(board_size=board_size, num_res_blocks=4, channels=64)
    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda")

    results: dict[str, dict[str, Any]] = {}
    for dev_name in devices:
        device = torch.device(dev_name)
        model = DetourResNet(cfg).to(device).eval()
        dev_stats: dict[str, Any] = {}
        with torch.no_grad():
            for bs in batch_sizes:
                x = torch.randn(bs, cfg.in_channels, board_size, board_size, device=device)
                # Warmup
                for _ in range(3):
                    model(x)
                if dev_name == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(iterations):
                    model(x)
                if dev_name == "cuda":
                    torch.cuda.synchronize()
                dt = max(1e-9, time.perf_counter() - t0)
                total_samples = bs * iterations
                dev_stats[f"batch_{bs}"] = {
                    "batch_size": bs,
                    "ms_per_batch": round((dt / iterations) * 1000.0, 3),
                    "samples_per_second": round(total_samples / dt, 1),
                }
        results[dev_name] = dev_stats

    return {
        "board_size": board_size,
        "movement_ruleset_version": cfg.movement_ruleset_version,
        "action_schema_version": cfg.action_schema_version,
        "devices_tested": devices,
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "results": results,
    }


def collect_hardware_snapshot() -> dict[str, Any]:
    """Collect current CPU, RAM, Python, and CUDA hardware metadata."""
    snap: dict[str, Any] = {
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "cpu_logical_cores": os.cpu_count() or 1,
        "cpu_percent": psutil.cpu_percent(interval=None),
        "ram_total_gb": round(psutil.virtual_memory().total / (1024**3), 2),
        "ram_used_percent": psutil.virtual_memory().percent,
        "cuda_available": False,
        "gpu_name": None,
        "gpu_vram_gb": None,
        "bf16_supported": False,
    }
    try:
        import torch

        snap["torch_version"] = torch.__version__
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            snap["cuda_available"] = True
            snap["gpu_name"] = props.name
            snap["gpu_vram_gb"] = round(props.total_memory / (1024**3), 2)
            snap["bf16_supported"] = bool(torch.cuda.is_bf16_supported())
            snap["gpu_mem_allocated_mb"] = round(
                torch.cuda.memory_allocated(0) / (1024**2), 2
            )
    except Exception:
        pass
    return snap
