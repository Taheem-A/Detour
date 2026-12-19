"""CSV and JSON exporters and loaders for Detour benchmark results."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from detour.benchmark.tournament import TournamentResult
from detour.engine.types import require_movement_v2


def export_tournament_json(result: TournamentResult, path: str | Path) -> Path:
    """Write complete tournament report (summaries, pairwise matrix, per-game log) to JSON."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
    return target


def export_tournament_csv(
    result: TournamentResult,
    summary_path: str | Path,
    games_path: str | Path | None = None,
) -> tuple[Path, Path | None]:
    """Export agent summaries to CSV (and optionally per-game records to a second CSV)."""
    s_path = Path(summary_path)
    s_path.parent.mkdir(parents=True, exist_ok=True)
    config = result.game_config.to_dict()
    summary_rows = [{**config, **s.to_dict()} for s in result.summaries]
    if summary_rows:
        fieldnames = list(summary_rows[0].keys())
        with s_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(summary_rows)
    else:
        s_path.write_text("", encoding="utf-8")

    g_out: Path | None = None
    if games_path is not None:
        g_out = Path(games_path)
        g_out.parent.mkdir(parents=True, exist_ok=True)
        game_rows = [{**config, **g.to_dict()} for g in result.games]
        if game_rows:
            g_fields = list(game_rows[0].keys())
            with g_out.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=g_fields)
                writer.writeheader()
                writer.writerows(game_rows)
        else:
            g_out.write_text("", encoding="utf-8")

    return s_path, g_out


def load_benchmark_json(path: str | Path) -> dict[str, Any]:
    """Load an exported JSON tournament report for GUI inspection or post-processing."""
    result = json.loads(Path(path).read_text(encoding="utf-8"))
    require_movement_v2(result.get("game_config", {}), "benchmark report")
    return result


def list_saved_benchmarks(exports_dir: str | Path) -> list[Path]:
    """List saved JSON benchmark reports newest-first."""
    root = Path(exports_dir)
    if not root.exists():
        return []
    return sorted(
        root.glob("*.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
