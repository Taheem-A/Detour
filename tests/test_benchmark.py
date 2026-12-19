"""Unit and integration tests for benchmarking, Elo, Wilson CIs, and exporters."""

from __future__ import annotations

import csv
from pathlib import Path
import pytest

from detour.agents import (
    CancelToken,
    HeuristicAgent,
    MCTSAgent,
    MinimaxAgent,
    RandomAgent,
    SearchBudget,
)
from detour.benchmark import (
    AgentEntry,
    TournamentRunner,
    collect_hardware_snapshot,
    estimate_relative_elo,
    export_tournament_csv,
    export_tournament_json,
    load_benchmark_json,
    profile_engine_throughput,
    wilson_confidence_interval,
)
from detour.engine import GameConfig


def test_wilson_ci_bounds_and_monotonicity() -> None:
    lo0, hi0 = wilson_confidence_interval(0, 20)
    assert lo0 == 0.0
    assert 0.0 < hi0 < 0.25

    lo1, hi1 = wilson_confidence_interval(20, 20)
    assert hi1 == 1.0
    assert 0.75 < lo1 < 1.0

    lo_mid, hi_mid = wilson_confidence_interval(50, 100)
    assert lo_mid < 0.5 < hi_mid
    assert pytest.approx(0.5 - lo_mid, abs=1e-4) == hi_mid - 0.5


def test_relative_elo_ordering_and_anchor() -> None:
    elos = estimate_relative_elo(
        ["strong", "mid", "weak"],
        {
            ("strong", "mid"): (8.0, 10),
            ("strong", "weak"): (10.0, 10),
            ("mid", "weak"): (8.0, 10),
        },
        anchor_elo=1000.0,
        anchor_agent="mid",
    )
    assert elos["mid"] == pytest.approx(1000.0, abs=0.1)
    assert elos["strong"] > elos["mid"] > elos["weak"]


def test_round_robin_reproducibility_exports_and_cancellation(tmp_path: Path) -> None:
    cfg = GameConfig(board_size=5, walls_per_player=3, max_plies=50)
    shared = SearchBudget(time_limit_s=0.2, max_depth=2, max_simulations=40)
    entries = [
        AgentEntry("V0-Random", lambda s: RandomAgent(seed=s)),
        AgentEntry("V1-Heuristic", lambda s: HeuristicAgent(seed=s)),
        AgentEntry("V2-Minimax", lambda s: MinimaxAgent(default_depth=2)),
        AgentEntry("V3-MCTS", lambda s: MCTSAgent(default_simulations=40, seed=s)),
    ]
    runner = TournamentRunner(cfg, shared_budget=shared, base_seed=777, alternate_sides=True)
    res1 = runner.run_round_robin(entries, games_per_pair=2, anchor_agent="V0-Random")
    res2 = runner.run_round_robin(entries, games_per_pair=2, anchor_agent="V0-Random")

    assert res1.equal_budget_verified
    assert res1.budget_warning == ""
    assert len(res1.games) == 12  # C(4,2) * 2
    assert [g.outcome for g in res1.games] == [g.outcome for g in res2.games]

    # Check alternating sides
    p0_names = [g.player0_name for g in res1.games]
    p1_names = [g.player1_name for g in res1.games]
    for e in entries:
        assert p0_names.count(e.name) == 3
        assert p1_names.count(e.name) == 3

    # Export JSON and CSV
    json_path = export_tournament_json(res1, tmp_path / "report.json")
    csv_sum, csv_games = export_tournament_csv(
        res1, tmp_path / "summary.csv", tmp_path / "games.csv"
    )
    loaded = load_benchmark_json(json_path)
    assert len(loaded["summaries"]) == 4
    assert len(loaded["games"]) == 12
    assert csv_sum.exists()
    assert csv_games is not None and csv_games.exists()

    with csv_sum.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4

    # Test heterogeneous budget warning
    hetero_entries = [
        AgentEntry("Fast", lambda s: RandomAgent(seed=s), budget=SearchBudget(time_limit_s=0.05)),
        AgentEntry("Slow", lambda s: HeuristicAgent(seed=s), budget=SearchBudget(time_limit_s=0.5)),
    ]
    res_h = runner.run_round_robin(hetero_entries, games_per_pair=2)
    assert not res_h.equal_budget_verified
    assert "heterogeneous" in res_h.budget_warning.lower()

    # Test cancellation
    token = CancelToken()
    token.cancel()
    res_c = runner.run_round_robin(entries[:2], games_per_pair=4, cancel_token=token)
    assert res_c.cancelled
    assert len(res_c.games) == 0


def test_profiler_engine_and_hardware_snapshot() -> None:
    prof = profile_engine_throughput(board_size=5, walls_per_player=3, num_games=10, seed=1)
    assert prof["games"] == 10
    assert prof["plies_per_second"] > 100
    snap = collect_hardware_snapshot()
    assert snap["cpu_logical_cores"] >= 1
    assert snap["ram_total_gb"] > 0

def test_unversioned_benchmark_is_incompatible(tmp_path):
    path = tmp_path / "legacy.json"
    path.write_text('{"game_config": {"board_size": 7}}', encoding="utf-8")
    with pytest.raises(ValueError, match="Incompatible benchmark report"):
        load_benchmark_json(path)
