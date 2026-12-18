"""Headless tournament and benchmarking framework for Detour agents."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import os
import time
from typing import Any, Callable

import psutil

from detour.agents.base import Agent, CancelToken, SearchBudget
from detour.benchmark.stats import estimate_relative_elo, wilson_confidence_interval
from detour.engine import GameConfig, GameState, Outcome


@dataclass
class AgentEntry:
    """Named participant entry with an agent factory and optional per-entry search budget."""

    name: str
    factory: Callable[[int], Agent]
    budget: SearchBudget | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class GameRecord:
    """Result and telemetry for a single benchmark game."""

    game_index: int
    player0_name: str
    player1_name: str
    seed: int
    outcome: Outcome
    terminal_reason: str
    plies: int
    duration_s: float
    p0_total_time_s: float
    p1_total_time_s: float
    p0_moves: int
    p1_moves: int
    p0_nodes: int
    p1_nodes: int
    p0_simulations: int
    p1_simulations: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "game_index": self.game_index,
            "player0_name": self.player0_name,
            "player1_name": self.player1_name,
            "seed": self.seed,
            "outcome": self.outcome.name,
            "terminal_reason": self.terminal_reason,
            "plies": self.plies,
            "duration_s": round(self.duration_s, 6),
            "p0_total_time_s": round(self.p0_total_time_s, 6),
            "p1_total_time_s": round(self.p1_total_time_s, 6),
            "p0_moves": self.p0_moves,
            "p1_moves": self.p1_moves,
            "p0_nodes": self.p0_nodes,
            "p1_nodes": self.p1_nodes,
            "p0_simulations": self.p0_simulations,
            "p1_simulations": self.p1_simulations,
        }


@dataclass
class PairwiseSummary:
    """Aggregated statistics for matchup agent_a vs agent_b."""

    agent_a: str
    agent_b: str
    games: int
    wins_a: int
    losses_a: int
    draws: int
    score_rate_a: float
    ci_low_a: float
    ci_high_a: float
    avg_plies: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent_a": self.agent_a,
            "agent_b": self.agent_b,
            "games": self.games,
            "wins_a": self.wins_a,
            "losses_a": self.losses_a,
            "draws": self.draws,
            "score_rate_a": round(self.score_rate_a, 4),
            "ci_low_a": round(self.ci_low_a, 4),
            "ci_high_a": round(self.ci_high_a, 4),
            "avg_plies": round(self.avg_plies, 2),
        }


@dataclass
class AgentBenchmarkSummary:
    """Aggregated tournament statistics for a single participant."""

    name: str
    games: int
    wins: int
    losses: int
    draws: int
    win_rate: float
    score_rate: float
    score_ci_low: float
    score_ci_high: float
    elo: float
    avg_decision_time_ms: float
    nodes_per_second: float
    simulations_per_second: float
    avg_game_length_plies: float
    budget_summary: str
    total_decision_time_s: float = 0.0
    total_nodes: int = 0
    total_simulations: int = 0
    total_moves: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "games": self.games,
            "wins": self.wins,
            "losses": self.losses,
            "draws": self.draws,
            "win_rate": round(self.win_rate, 4),
            "score_rate": round(self.score_rate, 4),
            "score_ci_low": round(self.score_ci_low, 4),
            "score_ci_high": round(self.score_ci_high, 4),
            "elo": self.elo,
            "avg_decision_time_ms": round(self.avg_decision_time_ms, 3),
            "nodes_per_second": round(self.nodes_per_second, 1),
            "simulations_per_second": round(self.simulations_per_second, 1),
            "avg_game_length_plies": round(self.avg_game_length_plies, 2),
            "budget_summary": self.budget_summary,
            "total_decision_time_s": round(self.total_decision_time_s, 6),
            "total_nodes": self.total_nodes,
            "total_simulations": self.total_simulations,
            "total_moves": self.total_moves,
        }


@dataclass
class TournamentResult:
    """Complete reproducible tournament report."""

    title: str
    created_utc: str
    game_config: GameConfig
    games_per_pair: int
    base_seed: int
    alternate_sides: bool
    same_configured_budget: bool
    budget_warning: str
    duration_s: float
    cancelled: bool
    resource_usage: dict[str, Any]
    summaries: list[AgentBenchmarkSummary]
    pairwise: list[PairwiseSummary]
    games: list[GameRecord]
    participants: list[dict[str, Any]] = field(default_factory=list)

    @property
    def equal_budget_verified(self) -> bool:
        """Legacy API alias for matching configured ceilings only."""
        return self.same_configured_budget

    def to_dict(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "created_utc": self.created_utc,
            "game_config": self.game_config.to_dict(),
            "games_per_pair": self.games_per_pair,
            "base_seed": self.base_seed,
            "alternate_sides": self.alternate_sides,
            "same_configured_budget": self.same_configured_budget,
            "budget_interpretation": "Configured ceilings may match; actual decision times, nodes and simulations differ and are measured separately.",
            "score_interval_method": "Approximate Wilson interval with fractional draws (descriptive, not an exact coverage guarantee).",
            "participants": self.participants,
            "budget_warning": self.budget_warning,
            "duration_s": round(self.duration_s, 4),
            "cancelled": self.cancelled,
            "resource_usage": self.resource_usage,
            "summaries": [s.to_dict() for s in self.summaries],
            "pairwise": [p.to_dict() for p in self.pairwise],
            "games": [g.to_dict() for g in self.games],
        }


def _describe_budget(b: SearchBudget | None) -> str:
    if b is None:
        return "default"
    parts: list[str] = []
    if b.time_limit_s is not None:
        parts.append(f"t={b.time_limit_s:.3g}s")
    if b.max_depth is not None:
        parts.append(f"d={b.max_depth}")
    if b.max_nodes is not None:
        parts.append(f"nodes={b.max_nodes}")
    if b.max_simulations is not None:
        parts.append(f"sims={b.max_simulations}")
    return ", ".join(parts) if parts else "default"


def _sample_resources() -> dict[str, Any]:
    proc = psutil.Process(os.getpid())
    info: dict[str, Any] = {
        "process_rss_mb": round(proc.memory_info().rss / (1024 * 1024), 2),
        "system_cpu_percent": round(psutil.cpu_percent(interval=None), 1),
        "system_ram_percent": round(psutil.virtual_memory().percent, 1),
    }
    try:
        import torch

        if torch.cuda.is_available():
            info["gpu_name"] = torch.cuda.get_device_name(0)
            info["gpu_mem_allocated_mb"] = round(
                torch.cuda.memory_allocated(0) / (1024 * 1024), 2
            )
    except Exception:
        pass
    return info


class TournamentRunner:
    """Executes head-to-head and round-robin tournaments with deterministic seeding."""

    def __init__(
        self,
        game_config: GameConfig | None = None,
        *,
        shared_budget: SearchBudget | None = None,
        base_seed: int = 42,
        alternate_sides: bool = True,
    ) -> None:
        self.game_config = game_config or GameConfig()
        self.shared_budget = shared_budget
        self.base_seed = base_seed
        self.alternate_sides = alternate_sides

    def play_single_game(
        self,
        entry_p0: AgentEntry,
        entry_p1: AgentEntry,
        *,
        game_index: int,
        seed: int,
        cancel_token: CancelToken | None = None,
    ) -> GameRecord | None:
        """Play one complete game between entry_p0 (as P0) and entry_p1 (as P1)."""
        t0 = time.perf_counter()
        agent0 = entry_p0.factory(seed * 2)
        agent1 = entry_p1.factory(seed * 2 + 1)
        budget0 = entry_p0.budget if entry_p0.budget is not None else self.shared_budget
        budget1 = entry_p1.budget if entry_p1.budget is not None else self.shared_budget

        state = GameState.initial(self.game_config)
        times = [0.0, 0.0]
        moves = [0, 0]
        nodes = [0, 0]
        sims = [0, 0]

        while not state.is_terminal:
            if cancel_token is not None and cancel_token.is_cancelled:
                return None
            p = state.current_player
            agent = agent0 if p == 0 else agent1
            budget = budget0 if p == 0 else budget1
            decision_start = time.perf_counter()
            dec = agent.select_action(state, budget=budget, cancel_token=cancel_token)
            decision_elapsed = time.perf_counter() - decision_start
            if dec.cancelled and cancel_token is not None and cancel_token.is_cancelled:
                return None
            times[p] += decision_elapsed
            moves[p] += 1
            nodes[p] += dec.nodes_explored
            sims[p] += dec.simulations
            state = state.apply_action(dec.action, validate=True)

        return GameRecord(
            game_index=game_index,
            player0_name=entry_p0.name,
            player1_name=entry_p1.name,
            seed=seed,
            outcome=state.outcome,
            terminal_reason=state.terminal_reason.value,
            plies=state.ply,
            duration_s=time.perf_counter() - t0,
            p0_total_time_s=times[0],
            p1_total_time_s=times[1],
            p0_moves=moves[0],
            p1_moves=moves[1],
            p0_nodes=nodes[0],
            p1_nodes=nodes[1],
            p0_simulations=sims[0],
            p1_simulations=sims[1],
        )

    def run_round_robin(
        self,
        entries: list[AgentEntry],
        *,
        games_per_pair: int = 10,
        title: str = "Detour Round-Robin Tournament",
        anchor_agent: str | None = None,
        cancel_token: CancelToken | None = None,
        progress_callback: Callable[[int, int, GameRecord], None] | None = None,
    ) -> TournamentResult:
        """Run a full round-robin tournament across all unordered pairs of entries."""
        if len(entries) < 2:
            raise ValueError("Round-robin tournament requires at least 2 participants.")
        if len({e.name for e in entries}) != len(entries) or any(not e.name.strip() for e in entries):
            raise ValueError("Participant names must be nonempty and unique.")
        if games_per_pair < 1:
            raise ValueError("games_per_pair must be >= 1.")

        t_start = time.perf_counter()
        psutil.cpu_percent(interval=None)  # prime cpu reading

        # Check budget comparability transparently
        budget_strs = {
            e.name: _describe_budget(
                e.budget if e.budget is not None else self.shared_budget
            )
            for e in entries
        }
        unique_budgets = {e.budget if e.budget is not None else self.shared_budget for e in entries}
        equal_budget = len(unique_budgets) == 1
        budget_warning = (
            ""
            if equal_budget
            else (
                "Participants used heterogeneous computational budgets; interpret Elo and win rates "
                "relative to each agent's reported budget and average decision time."
            )
        )

        pairs: list[tuple[AgentEntry, AgentEntry]] = []
        for i in range(len(entries)):
            for j in range(i + 1, len(entries)):
                pairs.append((entries[i], entries[j]))

        total_games = len(pairs) * games_per_pair
        records: list[GameRecord] = []
        cancelled = False
        game_idx = 0

        for pair_idx, (entry_a, entry_b) in enumerate(pairs):
            for g in range(games_per_pair):
                if cancel_token is not None and cancel_token.is_cancelled:
                    cancelled = True
                    break
                if self.alternate_sides and (g % 2 == 1):
                    p0, p1 = entry_b, entry_a
                else:
                    p0, p1 = entry_a, entry_b
                seed = self.base_seed + pair_idx * 100_003 + g
                rec = self.play_single_game(
                    p0, p1, game_index=game_idx, seed=seed, cancel_token=cancel_token
                )
                if rec is None:
                    cancelled = True
                    break
                records.append(rec)
                game_idx += 1
                if progress_callback is not None:
                    progress_callback(game_idx, total_games, rec)
            if cancelled:
                break

        return self._aggregate(
            title=title,
            entries=entries,
            budget_strs=budget_strs,
            equal_budget=equal_budget,
            budget_warning=budget_warning,
            games_per_pair=games_per_pair,
            records=records,
            duration_s=time.perf_counter() - t_start,
            cancelled=cancelled,
            anchor_agent=anchor_agent,
        )

    def run_head_to_head(
        self,
        entry_a: AgentEntry,
        entry_b: AgentEntry,
        *,
        num_games: int = 20,
        title: str | None = None,
        cancel_token: CancelToken | None = None,
        progress_callback: Callable[[int, int, GameRecord], None] | None = None,
    ) -> TournamentResult:
        return self.run_round_robin(
            [entry_a, entry_b],
            games_per_pair=num_games,
            title=title or f"{entry_a.name} vs {entry_b.name}",
            anchor_agent=entry_b.name,
            cancel_token=cancel_token,
            progress_callback=progress_callback,
        )

    def _aggregate(
        self,
        *,
        title: str,
        entries: list[AgentEntry],
        budget_strs: dict[str, str],
        equal_budget: bool,
        budget_warning: str,
        games_per_pair: int,
        records: list[GameRecord],
        duration_s: float,
        cancelled: bool,
        anchor_agent: str | None,
    ) -> TournamentResult:
        names = [e.name for e in entries]
        stats: dict[str, dict[str, float]] = {
            name: {
                "games": 0,
                "wins": 0,
                "losses": 0,
                "draws": 0,
                "time_s": 0.0,
                "moves": 0,
                "nodes": 0,
                "sims": 0,
                "plies": 0,
            }
            for name in names
        }
        pair_agg: dict[tuple[str, str], dict[str, float]] = {}

        for rec in records:
            p0, p1 = rec.player0_name, rec.player1_name
            for p_name, t_s, mv, nd, sm in (
                (p0, rec.p0_total_time_s, rec.p0_moves, rec.p0_nodes, rec.p0_simulations),
                (p1, rec.p1_total_time_s, rec.p1_moves, rec.p1_nodes, rec.p1_simulations),
            ):
                s = stats[p_name]
                s["games"] += 1
                s["time_s"] += t_s
                s["moves"] += mv
                s["nodes"] += nd
                s["sims"] += sm
                s["plies"] += rec.plies

            # Canonical unordered pair (a, b) ordered by entry index
            idx0, idx1 = names.index(p0), names.index(p1)
            if idx0 < idx1:
                pa, pb = p0, p1
                p0_is_a = True
            else:
                pa, pb = p1, p0
                p0_is_a = False

            pm = pair_agg.setdefault(
                (pa, pb), {"games": 0, "wins_a": 0, "losses_a": 0, "draws": 0, "plies": 0}
            )
            pm["games"] += 1
            pm["plies"] += rec.plies

            if rec.outcome is Outcome.DRAW:
                stats[p0]["draws"] += 1
                stats[p1]["draws"] += 1
                pm["draws"] += 1
            elif rec.outcome is Outcome.WIN_P0:
                stats[p0]["wins"] += 1
                stats[p1]["losses"] += 1
                if p0_is_a:
                    pm["wins_a"] += 1
                else:
                    pm["losses_a"] += 1
            elif rec.outcome is Outcome.WIN_P1:
                stats[p1]["wins"] += 1
                stats[p0]["losses"] += 1
                if p0_is_a:
                    pm["losses_a"] += 1
                else:
                    pm["wins_a"] += 1

        # Compute pairwise summaries and Elo ratings
        elo_input: dict[tuple[str, str], tuple[float, int]] = {}
        pairwise_list: list[PairwiseSummary] = []
        for (pa, pb), pm in pair_agg.items():
            g = int(pm["games"])
            wa = int(pm["wins_a"])
            la = int(pm["losses_a"])
            dr = int(pm["draws"])
            score_a = wa + 0.5 * dr
            elo_input[(pa, pb)] = (score_a, g)
            ci_lo, ci_hi = wilson_confidence_interval(score_a, g)
            pairwise_list.append(
                PairwiseSummary(
                    agent_a=pa,
                    agent_b=pb,
                    games=g,
                    wins_a=wa,
                    losses_a=la,
                    draws=dr,
                    score_rate_a=score_a / g if g > 0 else 0.0,
                    ci_low_a=ci_lo,
                    ci_high_a=ci_hi,
                    avg_plies=pm["plies"] / g if g > 0 else 0.0,
                )
            )

        elos = estimate_relative_elo(names, elo_input, anchor_agent=anchor_agent)

        summaries: list[AgentBenchmarkSummary] = []
        for name in names:
            s = stats[name]
            g = int(s["games"])
            wins = int(s["wins"])
            losses = int(s["losses"])
            draws = int(s["draws"])
            score = wins + 0.5 * draws
            ci_lo, ci_hi = wilson_confidence_interval(score, g)
            total_t = s["time_s"]
            total_mv = max(1, int(s["moves"]))
            summaries.append(
                AgentBenchmarkSummary(
                    name=name,
                    games=g,
                    wins=wins,
                    losses=losses,
                    draws=draws,
                    win_rate=wins / g if g > 0 else 0.0,
                    score_rate=score / g if g > 0 else 0.0,
                    score_ci_low=ci_lo,
                    score_ci_high=ci_hi,
                    elo=elos.get(name, 1000.0),
                    avg_decision_time_ms=(total_t / total_mv) * 1000.0 if s["moves"] > 0 else 0.0,
                    nodes_per_second=(s["nodes"] / total_t) if total_t > 1e-9 else 0.0,
                    simulations_per_second=(s["sims"] / total_t) if total_t > 1e-9 else 0.0,
                    avg_game_length_plies=(s["plies"] / g) if g > 0 else 0.0,
                    budget_summary=budget_strs[name],
                    total_decision_time_s=total_t,
                    total_nodes=int(s["nodes"]),
                    total_simulations=int(s["sims"]),
                    total_moves=int(s["moves"]),
                )
            )

        summaries.sort(key=lambda item: item.elo, reverse=True)

        return TournamentResult(
            title=title,
            created_utc=datetime.now(timezone.utc).isoformat(),
            game_config=self.game_config,
            games_per_pair=games_per_pair,
            base_seed=self.base_seed,
            alternate_sides=self.alternate_sides,
            same_configured_budget=equal_budget,
            budget_warning=budget_warning,
            duration_s=duration_s,
            cancelled=cancelled,
            resource_usage=_sample_resources(),
            summaries=summaries,
            pairwise=pairwise_list,
            games=records,
            participants=[{
                "name": e.name,
                "budget": asdict(e.budget or self.shared_budget) if (e.budget or self.shared_budget) is not None else None,
                "metadata": e.metadata,
            } for e in entries],
        )
