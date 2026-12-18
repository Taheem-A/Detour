"""Headless benchmarking, tournament evaluation, Elo statistics, and hardware profiling."""

from detour.benchmark.exporter import (
    export_tournament_csv,
    export_tournament_json,
    list_saved_benchmarks,
    load_benchmark_json,
)
from detour.benchmark.profiler import (
    collect_hardware_snapshot,
    profile_engine_throughput,
    profile_neural_inference,
)
from detour.benchmark.stats import estimate_relative_elo, wilson_confidence_interval
from detour.benchmark.tournament import (
    AgentBenchmarkSummary,
    AgentEntry,
    GameRecord,
    PairwiseSummary,
    TournamentResult,
    TournamentRunner,
)

__all__ = [
    "AgentBenchmarkSummary",
    "AgentEntry",
    "GameRecord",
    "PairwiseSummary",
    "TournamentResult",
    "TournamentRunner",
    "collect_hardware_snapshot",
    "estimate_relative_elo",
    "export_tournament_csv",
    "export_tournament_json",
    "list_saved_benchmarks",
    "load_benchmark_json",
    "profile_engine_throughput",
    "profile_neural_inference",
    "wilson_confidence_interval",
]
