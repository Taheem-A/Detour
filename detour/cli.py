"""Command-line interface for Detour â€” GUI, headless play, training, benchmarking, solving, and profiling."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import hashlib
from pathlib import Path
import signal
import sys
from typing import Sequence

from detour import __tagline__, __version__
from detour.agents import AGENT_CATALOG, DIFFICULTY_BUDGETS, SearchBudget, create_agent
from detour.benchmark import (
    AgentEntry,
    TournamentRunner,
    collect_hardware_snapshot,
    export_tournament_csv,
    export_tournament_json,
    profile_engine_throughput,
    profile_neural_inference,
)
from detour.cancel import CancelToken
from detour.config import WorkspacePaths
from detour.engine import GameConfig, GameState, ReplayRecord
from detour.logging_utils import configure_logging
from detour.neural import SelfPlayTrainer, get_training_profile, TRAINING_PROFILE_NAMES
from detour.solver import ExactSolver, SolvedPositionDB


def _cmd_gui(args: argparse.Namespace) -> int:
    from detour.gui import launch_desktop_app

    launch_desktop_app(initial_screen=args.screen)
    return 0


def _cmd_play(args: argparse.Namespace) -> int:
    paths = WorkspacePaths()
    paths.ensure_dirs()
    cfg = GameConfig(
        board_size=args.board_size,
        walls_per_player=args.walls,
        max_plies=args.max_plies,
        starting_player=args.starting_player,
    )
    db_path = paths.solved_db_dir / "solved_positions.sqlite"
    budget = DIFFICULTY_BUDGETS[args.budget]
    p0 = create_agent(
        args.p0,
        board_size=cfg.board_size,
        seed=args.seed,
        checkpoint_path=args.checkpoint,
        solved_db_path=db_path,
        device=args.device,
    )
    p1 = create_agent(
        args.p1,
        board_size=cfg.board_size,
        seed=args.seed + 1,
        checkpoint_path=args.checkpoint,
        solved_db_path=db_path,
        device=args.device,
    )

    state = GameState.initial(cfg)
    replay = ReplayRecord(
        config=cfg, player_names=(p0.display_name, p1.display_name), seed=args.seed
    )
    agents = (p0, p1)

    while not state.is_terminal:
        cur = state.current_player
        dec = agents[cur].select_action(state, budget=budget)
        label = state.describe_action(dec.action, include_landing=True)
        state = state.apply_action(dec.action, validate=True)
        replay.record_move(
            cur,
            dec.action,
            state,
            decision_time_s=dec.decision_time_s,
            value_estimate=dec.value_estimate,
            proof_status=dec.proof_status.value,
        )
        if args.verbose:
            print(
                f"Ply {state.ply:3d} | P{cur+1} ({dec.agent_id}) -> {label:<14} "
                f"| val={dec.value_estimate if dec.value_estimate is not None else 0.0:+.3f} "
                f"| {dec.proof_status.value} ({dec.decision_time_s*1000:.1f}ms)"
            )

    print(state.render_ascii())
    print(f"Result: {state.outcome.name} ({state.terminal_reason.value}) in {state.ply} plies.")

    if args.save_replay:
        out = replay.save(args.save_replay)
        print(f"Replay saved to {out}")
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    paths = WorkspacePaths()
    paths.ensure_dirs()
    from detour.neural import inspect_checkpoint, TrainingConfig
    resume_path = Path(args.resume) if args.resume else None
    init_path = Path(args.init_weights) if args.init_weights else None
    if resume_path is not None:
        meta = inspect_checkpoint(resume_path)
        stored = meta.training_config
        if stored is None:
            metrics = resume_path.parent / "metrics.json"
            if metrics.exists():
                stored = json.loads(metrics.read_text(encoding="utf-8"))["config"]
            else:
                raise ValueError("Legacy exact resume requires the original run metrics/configuration.")
        cfg = TrainingConfig.from_dict(stored)
    else:
        cfg = get_training_profile(args.profile or "smoke_test", board_size=args.board_size)
        if init_path is not None:
            meta = inspect_checkpoint(init_path)
            cfg.board_size = meta.game_config.board_size
            cfg.walls_per_player = meta.game_config.walls_per_player
            cfg.max_plies = meta.game_config.max_plies
            cfg.architecture_preset = meta.network_config.preset_name
    options = {
        "board_size": "board_size", "walls": "walls_per_player", "max_plies": "max_plies",
        "arch": "architecture_preset", "iterations": "iterations", "games_per_iter": "games_per_iteration",
        "sims": "mcts_simulations", "workers": "self_play_workers", "device": "device", "seed": "seed",
        "batch_games": "self_play_batch_games", "replay_capacity": "replay_buffer_capacity",
        "batch_size": "batch_size", "train_steps": "train_steps_per_iteration",
        "learning_rate": "learning_rate", "archive_interval": "archive_interval",
        "min_learning_rate": "min_learning_rate", "lr_schedule": "learning_rate_schedule",
        "schedule_iterations": "schedule_iterations", "policy_loss_weight": "policy_loss_weight",
        "value_loss_weight": "value_loss_weight", "expert_policy_weight": "expert_policy_weight",
        "expert_value_weight": "expert_value_weight", "expert_dataset": "expert_dataset",
        "historical_checkpoint": "historical_checkpoint", "diagnostic_interval": "diagnostic_interval",
        "exact_dataset": "exact_dataset",
        "opponent_depth": "mixed_depth", "opponent_nodes": "mixed_opponent_nodes",
        "opening_plies": "mixed_opening_plies", "tactical_search": "tactical_search",
        "root_noise": "root_noise_mode",
        "eval_interval": "eval_interval", "eval_opponent": "eval_opponent",
    }
    for arg, field in options.items():
        value = getattr(args, arg)
        if value is not None:
            setattr(cfg, field, value)
    if args.opponent:
        cfg.opponent_pool = {spec: float(weight) for spec, weight in args.opponent}
        cfg.eval_interval = 0
        if args.tactical_search is None:
            cfg.tactical_search = True
    if args.replay_source:
        if len({source for source, _ in args.replay_source}) != len(args.replay_source):
            raise ValueError("Replay source weights must be unique per source.")
        cfg.replay_proportions = {source: float(weight) for source, weight in args.replay_source}
    if resume_path is not None:
        previous = TrainingConfig.from_dict(stored).to_dict()
        current = cfg.to_dict()
        changes = [key for key in previous if key != "iterations" and previous[key] != current[key]]
        if changes:
            raise ValueError("Incompatible exact resume options: " + ", ".join(changes))
    if args.output_dir:
        out_dir = Path(args.output_dir)
    elif resume_path is not None and resume_path.exists():
        out_dir = resume_path.parent
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = paths.checkpoints_dir / f"{cfg.profile_name}_{cfg.board_size}x{cfg.board_size}_{ts}"

    cancel_token = CancelToken()
    prev_handler = signal.getsignal(signal.SIGINT)

    def _on_sigint(_sig, _frame) -> None:
        print("\n[Detour] Interrupt received â€” finishing step and saving checkpoint safely...")
        cancel_token.cancel()

    signal.signal(signal.SIGINT, _on_sigint)
    try:
        trainer = SelfPlayTrainer(cfg, out_dir, resume_from=resume_path, initialize_from=init_path)
        print(
            f"Training DetourResNet ({cfg.architecture_preset}, {trainer.model.parameter_count():,} params) "
            f"on {trainer.device} | board={cfg.board_size}x{cfg.board_size} | output={out_dir}"
        )

        def _print_iter(rec: dict) -> None:
            wr = f"{rec['eval_win_rate']*100:.1f}%" if rec["eval_win_rate"] is not None else "n/a"
            print(
                f"Iter {rec['iteration']:3d} | games={rec['total_games']:4d} | "
                f"p_loss={rec['policy_loss']:.4f} v_loss={rec['value_loss']:.4f} | "
                f"eval_wr={wr} | {rec['samples_per_sec']:.1f} samp/s | {rec['iter_s']:.2f}s"
            )

        res = trainer.run(
            additional_iterations=cfg.iterations,
            cancel_token=cancel_token,
            progress_callback=_print_iter,
        )
        print(
            f"Done (interrupted={res.interrupted}). Latest checkpoint: {res.latest_checkpoint} "
            f"| Legacy best: {res.best_checkpoint if res.best_checkpoint.exists() else 'disabled (use gauntlet and promote)'}"
        )
        return 0
    finally:
        signal.signal(signal.SIGINT, prev_handler)


def _cmd_benchmark(args: argparse.Namespace) -> int:
    paths = WorkspacePaths()
    paths.ensure_dirs()
    cfg = GameConfig(
        board_size=args.board_size,
        walls_per_player=args.walls,
        max_plies=args.max_plies,
    )
    budget = DIFFICULTY_BUDGETS[args.budget]
    if args.time_limit is not None or args.max_depth is not None or args.max_sims is not None:
        budget = SearchBudget(
            time_limit_s=args.time_limit if args.time_limit is not None else budget.time_limit_s,
            max_depth=args.max_depth if args.max_depth is not None else budget.max_depth,
            max_simulations=args.max_sims if args.max_sims is not None else budget.max_simulations,
        )

    spec_map = {s.agent_id: s.display_name for s in AGENT_CATALOG}
    neural_ids = {s.agent_id for s in AGENT_CATALOG if s.uses_checkpoint}
    participant_specs = args.participant or [
        (spec_map.get(aid, aid), aid, (args.checkpoint or "-") if aid in neural_ids else "-", "shared")
        for aid in args.agents
    ]
    entries = []
    for name, aid, checkpoint, budget_name in participant_specs:
        ckpt = None if checkpoint == "-" else Path(checkpoint).resolve()
        if ckpt is not None and not ckpt.is_file():
            raise ValueError(f"Checkpoint does not exist: {ckpt}")
        if budget_name == "shared":
            participant_budget = budget
        elif budget_name in DIFFICULTY_BUDGETS:
            participant_budget = DIFFICULTY_BUDGETS[budget_name]
        else:
            participant_budget = SearchBudget(**json.loads(budget_name))
        metadata = {"agent_id": aid, "device": args.device,
                    "checkpoint": str(ckpt) if ckpt else None}
        if ckpt is not None:
            with ckpt.open("rb") as file:
                metadata["checkpoint_sha256"] = hashlib.file_digest(file, "sha256").hexdigest()
        entries.append(AgentEntry(
            name=name,
            factory=lambda seed, _aid=aid, _ckpt=ckpt: create_agent(
                _aid, board_size=cfg.board_size, seed=seed,
                checkpoint_path=_ckpt, solved_db_path=None, device=args.device,
            ),
            budget=participant_budget,
            metadata=metadata,
        ))

    runner = TournamentRunner(
        cfg,
        shared_budget=budget,
        base_seed=args.seed,
        alternate_sides=not args.no_alternate,
    )

    def _on_progress(done_i: int, tot: int, rec) -> None:
        if args.verbose or done_i == tot or done_i % max(1, tot // 5) == 0:
            print(
                f"  [{done_i}/{tot}] {rec.player0_name} vs {rec.player1_name} -> "
                f"{rec.outcome.name} ({rec.plies} plies, {rec.duration_s:.2f}s)"
            )

    res = runner.run_round_robin(
        entries,
        games_per_pair=args.games_per_pair,
        title=args.title or f"Detour {cfg.board_size}x{cfg.board_size} Tournament",
        anchor_agent=entries[0].name,
        progress_callback=_on_progress,
    )

    print("\n=== Tournament Standings ===")
    print(f"{'Agent':<28} {'Elo':>7} {'W-D-L':>10} {'Score%':>8} {'95% CI':>14} {'Avg ms':>8} {'Plies':>6}")
    for s in res.summaries:
        wdl = f"{s.wins}-{s.draws}-{s.losses}"
        ci = f"[{s.score_ci_low*100:.0f},{s.score_ci_high*100:.0f}]%"
        print(
            f"{s.name:<28} {s.elo:>7.1f} {wdl:>10} {s.score_rate*100:>7.1f}% "
            f"{ci:>14} {s.avg_decision_time_ms:>8.1f} {s.avg_game_length_plies:>6.1f}"
        )

    print("Configured ceilings may match; actual measured expenditure varies by engine.")
    if args.export_stem:
        stem = Path(args.export_stem)
        if not stem.is_absolute():
            stem = paths.exports_dir / stem
        jp = export_tournament_json(res, stem.with_suffix(".json"))
        cp_s, cp_g = export_tournament_csv(
            res,
            stem.with_name(stem.name + "_summary.csv"),
            stem.with_name(stem.name + "_games.csv"),
        )
        print(f"Exported JSON: {jp}")
        print(f"Exported CSV : {cp_s}, {cp_g}")
    return 0


def _cmd_solve(args: argparse.Namespace) -> int:
    paths = WorkspacePaths()
    paths.ensure_dirs()
    if args.state_json:
        state = GameState.from_json(Path(args.state_json).read_text(encoding="utf-8"))
    else:
        cfg = GameConfig(
            board_size=args.board_size,
            walls_per_player=args.walls,
            max_plies=args.max_plies,
            starting_player=args.starting_player,
        )
        state = GameState.initial(cfg)

    db = (
        SolvedPositionDB(args.db_path or (paths.solved_db_dir / "solved_positions.sqlite"))
        if not args.no_db
        else None
    )
    solver = ExactSolver(use_symmetry=not args.no_symmetry, database=db)
    res = solver.solve(
        state,
        max_nodes=args.max_nodes,
        time_limit_s=args.time_limit,
        compute_dtw=args.dtw,
        find_all_optimal=args.all_optimal,
        persist_to_db=(db is not None),
    )

    if args.json:
        print(json.dumps(res.to_dict(), indent=2))
    else:
        print(state.render_ascii())
        print("\n=== Exact Mathematical Solver Result ===")
        print(f"Outcome         : {res.outcome.value} (proven={res.outcome.is_proven})")
        print(f"Optimal Action  : {state.describe_action(res.optimal_action, include_landing=True) if res.optimal_action else 'None'}")
        if res.optimal_actions:
            print(f"All Optimal     : {', '.join(state.describe_action(a, include_landing=True) for a in res.optimal_actions)}")
        print(f"Exact DTW       : {res.distance_to_end_plies if res.distance_to_end_plies is not None else 'n/a'}")
        print(f"Nodes / Hits    : {res.nodes_explored:,} / {res.cache_hits:,}")
        print(f"Elapsed         : {res.elapsed_s * 1000.0:.2f} ms (from_db={res.from_database})")
        if res.principal_variation:
            print("Principal Var.  :", state.describe_variation(res.principal_variation))
        print(f"Notes           : {res.notes}")
    return 0


def _cmd_profile(args: argparse.Namespace) -> int:
    hw = collect_hardware_snapshot()
    eng = profile_engine_throughput(
        board_size=args.board_size,
        walls_per_player=args.walls,
        num_games=args.games,
    )
    nn = profile_neural_inference(
        board_size=args.board_size,
        batch_sizes=(1, 8, 32, 128),
        iterations=args.iterations,
    )
    payload = {"hardware": hw, "engine": eng, "neural": nn}
    if args.json:
        print(json.dumps(payload, indent=2))
        return 0

    print("=== Detour Hardware & Performance Profile ===")
    print(f"Platform : {hw['platform']} | Python {hw['python_version']}")
    print(f"CPU      : {hw['cpu_logical_cores']} logical cores | RAM {hw['ram_total_gb']} GB")
    print(f"GPU      : {hw.get('gpu_name') or 'None'} | VRAM {hw.get('gpu_vram_gb')} GB | BF16={hw.get('bf16_supported')}")
    print(f"\nCore Engine ({args.board_size}x{args.board_size}, {args.games} random games):")
    print(f"  {eng['plies_per_second']:,.1f} plies/sec  ({eng['games_per_second']:.1f} games/sec)")
    print(f"\nDetourResNet Compact (4x64) Inference ({args.board_size}x{args.board_size}):")
    print(f"  {'Batch':<8} {'CPU samp/s':>14} {'CUDA samp/s':>14} {'Speedup':>10}")
    cpu_r = nn["results"].get("cpu", {})
    gpu_r = nn["results"].get("cuda", {})
    for bs in (1, 8, 32, 128):
        k = f"batch_{bs}"
        cs = cpu_r.get(k, {}).get("samples_per_second", 0.0)
        gs = gpu_r.get(k, {}).get("samples_per_second", 0.0)
        sp = f"{gs / cs:.2f}x" if cs > 0 and gs > 0 else "n/a"
        print(f"  {bs:<8} {cs:>14.1f} {gs:>14.1f} {sp:>10}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="detour",
        description=f"Detour v{__version__} â€” {__tagline__} (Game & AI Research Platform)",
    )
    sub = parser.add_subparsers(dest="command")

    # gui
    p_gui = sub.add_parser("gui", help="Launch the desktop graphical application.")
    p_gui.add_argument(
        "--screen",
        default="menu",
        choices=["menu", "play", "spectate", "analyze", "train", "benchmarks", "settings"],
    )
    p_gui.set_defaults(func=_cmd_gui)

    # play
    p_play = sub.add_parser("play", help="Run a headless AI-vs-AI match.")
    p_play.add_argument("--p0", default="v2_minimax", help="Player 0 agent id")
    p_play.add_argument("--p1", default="v3_mcts", help="Player 1 agent id")
    p_play.add_argument("--board-size", type=int, default=7)
    p_play.add_argument("--walls", type=int, default=8)
    p_play.add_argument("--max-plies", type=int, default=200)
    p_play.add_argument("--starting-player", type=int, default=0, choices=[0, 1])
    p_play.add_argument("--budget", default="fast", choices=list(DIFFICULTY_BUDGETS.keys()))
    p_play.add_argument("--checkpoint", default=None)
    p_play.add_argument("--device", default="auto")
    p_play.add_argument("--seed", type=int, default=42)
    p_play.add_argument("--save-replay", default=None)
    p_play.add_argument("-v", "--verbose", action="store_true")
    p_play.set_defaults(func=_cmd_play)

    # train
    p_train = sub.add_parser("train", help="Run or resume AlphaZero-style self-play training.")
    p_train.add_argument("--profile", default=None, choices=list(TRAINING_PROFILE_NAMES))
    p_train.add_argument("--board-size", type=int, default=None)
    p_train.add_argument("--walls", type=int, default=None)
    p_train.add_argument("--max-plies", type=int, default=None)
    p_train.add_argument("--arch", default=None, choices=["tiny", "compact", "standard", "large"])
    p_train.add_argument("--iterations", type=int, default=None)
    p_train.add_argument("--games-per-iter", type=int, default=None)
    p_train.add_argument("--sims", type=int, default=None)
    p_train.add_argument("--workers", type=int, default=None)
    p_train.add_argument("--device", default=None, choices=["auto", "cuda", "cpu"])
    p_train.add_argument("--seed", type=int, default=None)
    p_train.add_argument("--resume", default=None, help="Path to checkpoint .pt to resume from")
    p_train.add_argument("--init-weights", default=None, help="Initialize weights with fresh optimizer, counters and replay.")
    p_train.add_argument("--opponent", nargs=2, action="append", metavar=("SPEC", "WEIGHT"),
                         help="Repeat for self/current/v0/v1/v2/v3 or NAME=CHECKPOINT.")
    p_train.add_argument("--root-noise", choices=["uniform_actions", "action_type"], default=None)
    p_train.add_argument("--tactical-search", action=argparse.BooleanOptionalAction, default=None)
    p_train.add_argument("--opening-plies", type=int, default=None)
    p_train.add_argument("--opponent-depth", type=int, default=None)
    p_train.add_argument("--opponent-nodes", type=int, default=None)
    p_train.add_argument("--batch-games", type=int, default=None)
    p_train.add_argument("--replay-capacity", type=int, default=None)
    p_train.add_argument("--batch-size", type=int, default=None)
    p_train.add_argument("--train-steps", type=int, default=None)
    p_train.add_argument("--learning-rate", type=float, default=None)
    p_train.add_argument("--min-learning-rate", type=float, default=None)
    p_train.add_argument("--lr-schedule", choices=("cosine", "constant"), default=None)
    p_train.add_argument("--schedule-iterations", type=int, default=None)
    p_train.add_argument("--policy-loss-weight", type=float, default=None)
    p_train.add_argument("--value-loss-weight", type=float, default=None)
    p_train.add_argument("--expert-policy-weight", type=float, default=None)
    p_train.add_argument("--expert-value-weight", type=float, default=None)
    p_train.add_argument("--expert-dataset", default=None)
    p_train.add_argument("--historical-checkpoint", default=None)
    p_train.add_argument("--exact-dataset", default=None)
    p_train.add_argument("--replay-source", nargs=2, action="append", metavar=("SOURCE", "WEIGHT"),
                         help="Repeat for expert, self_play, competent, historical, exact; separate from --opponent.")
    p_train.add_argument("--diagnostic-interval", type=int, default=None)
    p_train.add_argument("--archive-interval", type=int, default=None)
    p_train.add_argument("--eval-interval", type=int, default=None)
    p_train.add_argument("--eval-opponent", choices=["v0_random", "v1_heuristic"], default=None)
    p_train.add_argument("--output-dir", default=None)
    p_train.set_defaults(func=_cmd_train)

    # benchmark
    p_bench = sub.add_parser("benchmark", help="Run a headless round-robin benchmark tournament.")
    p_bench.add_argument(
        "--agents",
        nargs="+",
        default=["v0_random", "v1_heuristic", "v2_minimax", "v3_mcts"],
    )
    p_bench.add_argument("--participant", nargs=4, action="append", metavar=("NAME", "AGENT", "CHECKPOINT", "BUDGET"),
                         help="Repeat for each participant; checkpoint - for none, budget shared/preset/JSON object.")
    p_bench.add_argument("--board-size", type=int, default=5)
    p_bench.add_argument("--walls", type=int, default=4)
    p_bench.add_argument("--max-plies", type=int, default=80)
    p_bench.add_argument("--games-per-pair", type=int, default=4)
    p_bench.add_argument("--budget", default="fast", choices=list(DIFFICULTY_BUDGETS.keys()))
    p_bench.add_argument("--time-limit", type=float, default=None)
    p_bench.add_argument("--max-depth", type=int, default=None)
    p_bench.add_argument("--max-sims", type=int, default=None)
    p_bench.add_argument("--checkpoint", default=None)
    p_bench.add_argument("--device", default="auto")
    p_bench.add_argument("--seed", type=int, default=42)
    p_bench.add_argument("--no-alternate", action="store_true")
    p_bench.add_argument("--title", default=None)
    p_bench.add_argument("--export-stem", default=None)
    p_bench.add_argument("-v", "--verbose", action="store_true")
    p_bench.set_defaults(func=_cmd_benchmark)

    # solve
    p_solve = sub.add_parser("solve", help="Run the independent Exact Mathematical Solver.")
    p_solve.add_argument("--board-size", type=int, default=3)
    p_solve.add_argument("--walls", type=int, default=1)
    p_solve.add_argument("--max-plies", type=int, default=8)
    p_solve.add_argument("--starting-player", type=int, default=0, choices=[0, 1])
    p_solve.add_argument("--state-json", default=None, help="Optional JSON file containing a serialized GameState")
    p_solve.add_argument("--max-nodes", type=int, default=250_000)
    p_solve.add_argument("--time-limit", type=float, default=10.0)
    p_solve.add_argument("--dtw", action="store_true", help="Compute exact Distance-To-Win in plies")
    p_solve.add_argument("--all-optimal", action="store_true", help="List every optimal opening move")
    p_solve.add_argument("--no-symmetry", action="store_true")
    p_solve.add_argument("--no-db", action="store_true")
    p_solve.add_argument("--db-path", default=None)
    p_solve.add_argument("--json", action="store_true")
    p_solve.set_defaults(func=_cmd_solve)

    # profile
    p_prof = sub.add_parser("profile", help="Profile core engine speed and CPU vs CUDA neural inference.")
    p_prof.add_argument("--board-size", type=int, default=7)
    p_prof.add_argument("--walls", type=int, default=8)
    p_prof.add_argument("--games", type=int, default=80)
    p_prof.add_argument("--iterations", type=int, default=25)
    p_prof.add_argument("--json", action="store_true")
    p_prof.set_defaults(func=_cmd_profile)

    from detour.neural.research_cli import register_research_commands
    register_research_commands(sub)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    configure_logging()
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        return _cmd_gui(argparse.Namespace(screen="menu"))
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
