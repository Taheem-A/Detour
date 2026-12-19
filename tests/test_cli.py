"""End-to-end CLI integration tests covering solve, play, benchmark, profile, and smoke train."""

from __future__ import annotations

import json
from pathlib import Path

from detour.cli import main


def test_cli_solve_json_output(tmp_path: Path, capsys) -> None:
    db_path = tmp_path / "cli_solved.sqlite"
    rc = main(
        [
            "solve",
            "--board-size",
            "3",
            "--walls",
            "1",
            "--max-plies",
            "8",
            "--dtw",
            "--db-path",
            str(db_path),
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    # Independent movement-v2 graph minimax gives a forced loss in eight
    # plies; H(0,1) is the unique longest-resistance witness.
    assert payload["outcome"] == "EXACT_LOSS"
    assert payload["distance_to_end_plies"] == 8
    assert payload["optimal_action"] == "H:0,1"
    assert db_path.exists()


def test_cli_play_and_replay_save(tmp_path: Path) -> None:
    replay_path = tmp_path / "cli_match.json"
    rc = main(
        [
            "play",
            "--p0",
            "v1_heuristic",
            "--p1",
            "v0_random",
            "--board-size",
            "4",
            "--walls",
            "2",
            "--max-plies",
            "40",
            "--budget",
            "fast",
            "--save-replay",
            str(replay_path),
        ]
    )
    assert rc == 0
    assert replay_path.exists()
    data = json.loads(replay_path.read_text(encoding="utf-8"))
    assert len(data["moves"]) > 0


def test_cli_benchmark_with_exports(tmp_path: Path) -> None:
    stem = tmp_path / "cli_bench"
    rc = main(
        [
            "benchmark",
            "--agents",
            "v0_random",
            "v1_heuristic",
            "--board-size",
            "4",
            "--walls",
            "2",
            "--max-plies",
            "40",
            "--games-per-pair",
            "2",
            "--budget",
            "fast",
            "--export-stem",
            str(stem),
        ]
    )
    assert rc == 0
    assert (tmp_path / "cli_bench.json").exists()
    assert (tmp_path / "cli_bench_summary.csv").exists()
    assert (tmp_path / "cli_bench_games.csv").exists()


def test_cli_train_smoke_and_resume(tmp_path: Path) -> None:
    out_dir = tmp_path / "cli_smoke_run"
    rc1 = main(
        [
            "train",
            "--profile",
            "smoke_test",
            "--board-size",
            "4",
            "--walls",
            "2",
            "--max-plies",
            "30",
            "--iterations",
            "1",
            "--games-per-iter",
            "2",
            "--sims",
            "8",
            "--output-dir",
            str(out_dir),
        ]
    )
    assert rc1 == 0
    latest = out_dir / "latest.pt"
    assert latest.exists()

    rc2 = main(
        [
            "train",
            "--profile",
            "smoke_test",
            "--resume",
            str(latest),
            "--iterations",
            "1",
            "--games-per-iter",
            "2",
            "--sims",
            "8",
        ]
    )
    assert rc2 == 0
    metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    assert len(metrics["history"]) == 2


def test_cli_profile_json(capsys) -> None:
    rc = main(["profile", "--board-size", "5", "--games", "10", "--iterations", "3", "--json"])
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert data["engine"]["plies_per_second"] > 100
    assert "cpu" in data["neural"]["results"]
