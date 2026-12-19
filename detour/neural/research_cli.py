"""CLI entry points for neural research, evaluation and model selection."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from detour.engine import GameConfig


def _print(data):
    print(json.dumps(data, indent=2))


def _config(args):
    return GameConfig(args.board_size, args.walls, args.max_plies)


def _board_options(parser):
    parser.add_argument("--board-size", type=int, default=7)
    parser.add_argument("--walls", type=int, default=8)
    parser.add_argument("--max-plies", type=int, default=200)


def _device(parser):
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")


def _search_options(parser, default):
    parser.add_argument("--sims", nargs="+", type=int, default=default)
    parser.add_argument("--legacy-search", action="store_true",
                        help="Use the unguarded original neural PUCT search.")


def _diagnose(args):
    from detour.neural.diagnostics import diagnose_checkpoint
    from detour.neural.gauntlet import write_report
    report = diagnose_checkpoint(args.checkpoint, budgets=args.sims, seed=args.seed,
                                 device=args.device, tactical=not args.legacy_search)
    write_report(args.output, report)
    _print({"output": args.output, "device": report["device"], "games": [
        {key: value for key, value in row.items() if key != "records"} for row in report["games"]],
        "replay": report["replay"]})
    return 0


def _competency(args):
    from detour.agents.v4_neural_mcts import NeuralMCTSAgent
    from detour.neural.competency import evaluate_competency
    from detour.neural.gauntlet import write_report
    models = {}
    for checkpoint in args.checkpoints:
        agent = NeuralMCTSAgent(checkpoint_path=checkpoint, device=args.device, seed=args.seed,
                                tactical_search=not args.legacy_search, default_time_limit_s=None)
        models[str(Path(checkpoint).resolve())] = [
            evaluate_competency(agent, simulations=sims, symmetries=not args.base_only)
            for sims in args.sims]
    write_report(args.output, {"models": models, "tactical_search": not args.legacy_search})
    _print({name: [{k: v for k, v in report.items() if k != "records"} for report in reports]
            for name, reports in models.items()})
    return 0


def _expert(args):
    from detour.neural.expert import generate_expert_dataset
    report = generate_expert_dataset(args.output, _config(args), families=args.families,
                                     opening_plies=args.opening_plies, seed=args.seed,
                                     validation_fraction=args.validation_fraction, depth=args.depth,
                                     max_nodes=args.max_nodes, temperature=args.temperature, include_initial=args.include_initial)
    _print(report["stats"])
    return 0


def _pretrain(args):
    from detour.neural.expert import pretrain_expert
    report = pretrain_expert(args.dataset, args.output_dir, architecture=args.arch,
                             epochs=args.epochs, steps=args.steps, batch_size=args.batch_size,
                             learning_rate=args.learning_rate, seed=args.seed, device=args.device)
    _print(report)
    return 0


def _gauntlet(args):
    from detour.neural.experiment import Opponent
    from detour.neural.gauntlet import evaluate_gauntlet, write_report, excluded_families
    candidates = [Opponent.parse(spec) for spec in args.candidates]
    opponents = [Opponent.parse(spec) for spec in args.opponents]
    excluded = excluded_families(args.expert_dataset, args.training_metrics)
    for path in args.exclude_report or []:
        excluded.update(row["family"] for row in json.loads(Path(path).read_text(encoding="utf-8"))["openings"])
    if args.champion_dir:
        directory = Path(args.champion_dir)
        current = json.loads((directory / "champion.json").read_text(encoding="utf-8"))
        filename = current["checkpoint"]
        checkpoint = directory / filename
        if (Path(filename).name != filename or filename != f"champion_{current['sha256']}.pt"
                or hashlib.sha256(checkpoint.read_bytes()).hexdigest() != current["sha256"]):
            raise ValueError("Champion checkpoint does not match its manifest.")
        opponents.append(Opponent.parse(f"champion={checkpoint}"))
    def progress(name, sims, report):
        print(f"{name} ({sims} simulations): " +
              ", ".join(f"{opponent} {row['wins']}/{row['draws']}/{row['losses']}"
                        for opponent, row in report["per_opponent"].items()), flush=True)
    report = evaluate_gauntlet(candidates, opponents, _config(args), budgets=args.sims, depth=args.depth,
                              max_nodes=args.max_nodes, time_limit=args.time_limit,
                              families=args.families, opening_plies=args.opening_plies, seed=args.seed,
                              device=args.device, initialization_seed=args.initialization_seed,
                              exclude_openings=excluded, tactical=not args.legacy_search,
                              batch_size=args.eval_batch_size, competency=not args.no_competency,
                              progress_callback=progress)
    write_report(args.output, report)
    _print(report["resources"])
    return 0


def _promote(args):
    from detour.neural.model_selection import PromotionCriteria, promote_candidate
    criteria = PromotionCriteria(args.min_families, args.min_reference_score,
                                 args.min_tactical_accuracy, args.min_head_to_head_score,
                                 args.min_ci_low)
    result = promote_candidate(args.report, args.candidate, args.champion_dir,
                               criteria=criteria, simulations=args.sims, apply=args.apply)
    _print(result)
    return 0 if result["eligible"] else 1


def _cleanup(args):
    from detour.neural.model_selection import checkpoint_retention
    _print(checkpoint_retention(args.run_dir, every=args.every, protected=args.protect, apply=args.apply))
    return 0


def register_research_commands(sub):
    parser = sub.add_parser("expert-gradients", help="Measure policy/value gradient interactions on shared features.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--mixed-checkpoint", required=True)
    parser.add_argument("--checkpoints", nargs="+", required=True, help="LABEL=PATH")
    parser.add_argument("--output", required=True)
    _device(parser)
    parser.set_defaults(func=_expert_gradients)
    parser = sub.add_parser("exact-data", help="Generate independently checked synthetic endgame supervision.")
    _board_options(parser)
    parser.add_argument("--output", required=True)
    parser.add_argument("--count", type=int, default=128)
    parser.add_argument("--seed", type=int, default=7301)
    parser.set_defaults(func=_exact_data)
    parser = sub.add_parser("compare-expert", help="Select against the immutable experimental expert baseline.")
    parser.add_argument("--report", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--baseline", default="expert")
    parser.add_argument("--simulations", type=int, default=96)
    parser.add_argument("--min-families", type=int, default=12)
    parser.add_argument("--max-reference-regression", type=float, default=.05)
    parser.add_argument("--max-tactical-regression", type=float, default=.10)
    parser.add_argument("--output", required=True)
    parser.set_defaults(func=_compare_expert)
    parser = sub.add_parser("expert-audit", help="Compare checkpoint policy/value predictions on held-out expert data.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--checkpoints", nargs="+", required=True, help="LABEL=PATH; first is reference.")
    parser.add_argument("--legacy-replay", action="append", default=[], help="LABEL=PATH with original mixed replay.")
    parser.add_argument("--search-probe", default=None, help="Original mixed checkpoint to probe on realized positions.")
    parser.add_argument("--output", required=True)
    parser.add_argument("--simulations", type=int, default=96)
    _device(parser)
    parser.set_defaults(func=_expert_audit)
    parser = sub.add_parser("expert-ablation", help="Run controlled expert replay and learning-rate ablation.")
    parser.add_argument("--initial", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--base-metrics", default=None)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--schedule-iterations", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--games", type=int, default=8)
    parser.add_argument("--simulations", type=int, default=48)
    parser.add_argument("--steps", type=int, default=30)
    _device(parser)
    parser.set_defaults(func=_ablation)

    parser = sub.add_parser("diagnose", help="Diagnose neural policy, value and search against V1.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=42)
    _device(parser)
    _search_options(parser, [48, 256])
    parser.set_defaults(func=_diagnose)

    parser = sub.add_parser("competency", help="Run the tactical and strategic position suite.")
    parser.add_argument("--checkpoints", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--base-only", action="store_true")
    _device(parser)
    _search_options(parser, [48])
    parser.set_defaults(func=_competency)

    parser = sub.add_parser("expert-data", help="Create a V1/V2 expert dataset with held-out families.")
    _board_options(parser)
    parser.add_argument("--output", required=True)
    parser.add_argument("--families", type=int, default=12)
    parser.add_argument("--opening-plies", type=int, default=4)
    parser.add_argument("--validation-fraction", type=float, default=0.25)
    parser.add_argument("--include-initial", action="store_true", help="Include the standard opening in the training split.")
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--max-nodes", type=int, default=2500)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=314159)
    parser.set_defaults(func=_expert)

    parser = sub.add_parser("pretrain", help="Supervised policy/value training from a separate expert dataset.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--arch", default="compact", choices=("tiny", "compact", "standard", "large"))
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    _device(parser)
    parser.set_defaults(func=_pretrain)

    parser = sub.add_parser("gauntlet", help="Evaluate candidates on paired held-out openings and explicit budgets.")
    _board_options(parser)
    _device(parser)
    _search_options(parser, [48])
    parser.add_argument("--candidates", nargs="+", required=True, help="v4 or NAME=CHECKPOINT")
    parser.add_argument("--opponents", nargs="+", default=["v0", "v1", "v2", "v3"],
                        help="Agent IDs or NAME=CHECKPOINT")
    parser.add_argument("--champion-dir", default=None)
    parser.add_argument("--expert-dataset", action="append", default=None)
    parser.add_argument("--training-metrics", action="append", default=None)
    parser.add_argument("--exclude-report", action="append", default=None,
                        help="Exclude opening families used in earlier evaluations.")
    parser.add_argument("--families", type=int, default=12)
    parser.add_argument("--opening-plies", type=int, default=4)
    parser.add_argument("--seed", type=int, default=982451653)
    parser.add_argument("--initialization-seed", type=int, default=42)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--max-nodes", type=int, default=None)
    parser.add_argument("--time-limit", type=float, default=None)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--no-competency", action="store_true")
    parser.add_argument("--output", required=True)
    parser.set_defaults(func=_gauntlet)

    parser = sub.add_parser("promote", help="Preview or publish a candidate using gauntlet results.")
    parser.add_argument("--report", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--champion-dir", required=True)
    parser.add_argument("--sims", type=int, default=None)
    parser.add_argument("--min-families", type=int, default=12)
    parser.add_argument("--min-reference-score", type=float, default=0.45)
    parser.add_argument("--min-tactical-accuracy", type=float, default=0.85)
    parser.add_argument("--min-head-to-head-score", type=float, default=0.6)
    parser.add_argument("--min-ci-low", type=float, default=0.5)
    parser.add_argument("--apply", action="store_true")
    parser.set_defaults(func=_promote)

    parser = sub.add_parser("checkpoint-cleanup", help="Preview optional archival/replay retention.")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--every", type=int, default=50)
    parser.add_argument("--protect", nargs="*", default=[])
    parser.add_argument("--apply", action="store_true", help="Delete eligible files in a managed new run.")
    parser.set_defaults(func=_cleanup)


def _ablation(args):
    from detour.neural.ablation import run_ablation
    _print(run_ablation(args.initial, args.dataset, args.output_dir, iterations=args.iterations,
                        schedule_iterations=args.schedule_iterations, seed=args.seed, device=args.device,
                        base_metrics=args.base_metrics, games=args.games, simulations=args.simulations,
                        steps=args.steps))
    return 0


def _expert_audit(args):
    from detour.neural.anchor_diagnostics import audit_checkpoints, inspect_legacy_replay, probe_search
    from detour.neural.gauntlet import write_report
    report = audit_checkpoints(args.dataset, dict(spec.split("=", 1) for spec in args.checkpoints),
                               device=args.device, simulations=args.simulations)
    report["legacy_replay"] = {label: inspect_legacy_replay(path)
                               for label, path in (spec.split("=", 1) for spec in args.legacy_replay)}
    if args.search_probe:
        report["search_probe"] = probe_search(args.checkpoints[0].split("=", 1)[1], args.search_probe,
                                              device=args.device)
    write_report(args.output, report)
    return 0


def _compare_expert(args):
    from detour.neural.model_selection import compare_to_expert
    from detour.neural.gauntlet import write_report
    report = json.loads(Path(args.report).read_text(encoding="utf-8"))
    decision = compare_to_expert(report, args.candidate, args.baseline, simulations=args.simulations,
                                 min_families=args.min_families,
                                 max_reference_regression=args.max_reference_regression,
                                 max_tactical_regression=args.max_tactical_regression)
    write_report(args.output, decision)
    _print(decision)
    return 0


def _exact_data(args):
    from detour.neural.exact_data import generate_exact_dataset
    result = generate_exact_dataset(args.output, _config(args), count=args.count, seed=args.seed)
    _print({"positions": len(result["records"]), "output": args.output})
    return 0


def _expert_gradients(args):
    from detour.neural.anchor_diagnostics import gradient_probe
    from detour.neural.gauntlet import write_report
    report = gradient_probe(args.dataset, args.mixed_checkpoint,
                            dict(spec.split("=", 1) for spec in args.checkpoints), device=args.device)
    write_report(args.output, report)
    _print(report)
    return 0
