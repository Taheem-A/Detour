"""Explicit champion promotion and conservative checkpoint retention."""

from __future__ import annotations

from dataclasses import dataclass, asdict
import hashlib
import json
from pathlib import Path
import re
import shutil

from filelock import FileLock
import numpy as np
from detour.engine.types import require_movement_v2

from detour.neural.checkpoint import inspect_checkpoint


@dataclass(frozen=True)
class PromotionCriteria:
    min_opening_families: int = 12
    min_reference_score: float = 0.45
    min_tactical_accuracy: float = 0.85
    min_head_to_head_score: float = 0.60
    min_head_to_head_ci_low: float = 0.50

    def __post_init__(self):
        if self.min_opening_families < 10:
            raise ValueError("Champion promotion requires at least ten opening families.")
        for value in (self.min_reference_score, self.min_tactical_accuracy,
                      self.min_head_to_head_score, self.min_head_to_head_ci_low):
            if not 0 <= value <= 1:
                raise ValueError("Promotion thresholds must be in [0, 1].")
        if self.min_head_to_head_score <= 0.5 or self.min_head_to_head_ci_low < 0.5:
            raise ValueError("Challengers must show a positive head-to-head advantage.")


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def compare_to_expert(report, candidate, baseline, *, simulations=96, min_families=12,
                      max_reference_regression=0.05, max_tactical_regression=0.10):
    """Conservative experimental selection on matched families and expert head-to-head.

    The expert remains the selected checkpoint unless both paired strategic
    evidence and the direct comparison support improvement. No champion state
    is read or written.
    """
    from detour.neural.gauntlet import paired_interval
    if min_families < 10 or not 0 <= max_reference_regression <= 1 or not 0 <= max_tactical_regression <= 1:
        raise ValueError("Require at least 10 families and regression tolerances in [0,1].")
    if candidate == baseline or report["format"] != 1:
        raise ValueError("Require distinct candidate and expert identities in a format-1 gauntlet.")
    identities = report["candidates"]
    for name in (candidate, baseline):
        identity = identities[name]
        if _sha(identity["path"]) != identity["sha256"]:
            raise ValueError(f"Evaluated checkpoint fingerprint changed: {name}")
    blocks = [block for block in report["budgets"] if block["budget"]["simulations"] == simulations]
    if len(blocks) != 1:
        raise ValueError("A unique matched simulation budget is required.")
    models = blocks[0]["models"]
    challenger, expert = models[candidate], models[baseline]
    reasons = []
    deltas = {}
    paired = {}
    def game_scores(model, opponent):
        rows = [row for row in model["games"] if row["opponent"] == opponent]
        scores = {(row["family"], row["candidate_side"]): {"win": 1., "draw": .5, "loss": 0.}[row["result"]]
                  for row in rows}
        if len(rows) != len(scores) or any(side not in (0, 1) or (family, 1-side) not in scores
                                          for family, side in scores):
            raise ValueError("Unpaired or duplicate gauntlet games.")
        return scores
    reference_aliases = (("v1", "v1_heuristic", "heuristic"),
                         ("v2", "v2_minimax", "minimax"), ("v3", "v3_mcts", "mcts"))
    for aliases in reference_aliases:
        labels = [name for name, identity in report["opponents"].items() if identity["agent_id"] in aliases]
        if len(labels) != 1:
            reasons.append(f"Require exactly one {aliases[0]} reference opponent.")
            continue
        label = labels[0]
        candidate_scores, expert_scores = game_scores(challenger, label), game_scores(expert, label)
        if not candidate_scores or candidate_scores.keys() != expert_scores.keys():
            raise ValueError("Reference games differ between candidate and expert.")
        families = {family for family, _ in candidate_scores}
        changes = {family: np.mean([candidate_scores[(family, side)] - expert_scores[(family, side)]
                                    for side in (0, 1)]) for family in families}
        if len(families) < min_families:
            reasons.append(f"{label}: insufficient paired families.")
        delta = float(np.mean(list(changes.values())))
        deltas[label] = delta
        if delta < -max_reference_regression:
            reasons.append(f"{label}: strategic score regressed beyond tolerance.")
        for family, change in changes.items():
            paired.setdefault(family, []).append(change)
    if len(deltas) == len(reference_aliases) and any(len(row) != len(deltas) for row in paired.values()):
        raise ValueError("Reference opponents have differing opening families.")
    mean_deltas = [float(np.mean(row)) for _, row in sorted(paired.items())]
    interval = paired_interval(mean_deltas)
    if not mean_deltas or np.mean(mean_deltas) <= 0 or interval is None or interval[0] <= 0:
        reasons.append("Paired reference score improvement is not established.")
    direct_labels = [name for name, identity in report["opponents"].items()
                     if identity.get("sha256") == identities[baseline]["sha256"]]
    direct_score = None
    if len(direct_labels) != 1:
        reasons.append("Missing unique head-to-head against the original expert.")
    else:
        direct = game_scores(challenger, direct_labels[0])
        direct_families = {family for family, _ in direct}
        if direct_families != set(paired):
            raise ValueError("Head-to-head opening families differ from the reference matches.")
        direct_means = [float(np.mean([direct[(family, side)] for side in (0, 1)]))
                        for family in sorted(direct_families)]
        direct_score = float(np.mean(direct_means)) if direct_means else None
        ci = paired_interval(direct_means)
        if len(direct_families) < min_families or direct_score is None or direct_score <= .5 or ci is None or ci[0] <= .5:
            reasons.append("Direct expert improvement is not established.")
    def tactical_accuracy(model):
        tactics = model.get("competency")
        return tactics["action_passed"] / tactics["action_total"] if tactics and tactics["action_total"] else None
    candidate_tactics, expert_tactics = tactical_accuracy(challenger), tactical_accuracy(expert)
    if (candidate_tactics is None or expert_tactics is None
            or candidate_tactics < expert_tactics - max_tactical_regression):
        reasons.append("Tactical coverage is missing or accuracy regressed beyond tolerance.")
    return {"candidate": candidate, "baseline": baseline, "selected": baseline if reasons else candidate,
            "eligible": not reasons, "reasons": reasons, "reference_score_deltas": deltas,
            "paired_mean_delta": float(np.mean(mean_deltas)) if mean_deltas else None,
            "paired_delta_95": interval, "direct_expert_score": direct_score,
            "simulations": simulations, "minimum_families": min_families}


def _atomic_json(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    temp.replace(path)


def promote_candidate(report_path, candidate, champion_dir, *, criteria=PromotionCriteria(),
                      simulations=None, apply=False):
    """Evaluate one saved gauntlet; optionally publish an immutable champion and pointer."""
    path = Path(report_path)
    report_bytes = path.read_bytes()
    report = json.loads(report_bytes)
    directory = Path(champion_dir)
    if not apply and not directory.exists():
        return _promotion_decision(report, candidate, None, criteria, simulations)
    directory.mkdir(parents=True, exist_ok=True)
    with FileLock(str(directory / ".champion.lock"), timeout=0):
        pointer = directory / "champion.json"
        previous = json.loads(pointer.read_text(encoding="utf-8")) if pointer.exists() else None
        if previous:
            filename = previous["checkpoint"]
            if (Path(filename).name != filename or filename != f"champion_{previous['sha256']}.pt"
                    or _sha(directory / filename) != previous["sha256"]):
                raise ValueError("Existing champion checksum does not match its manifest.")
        decision = _promotion_decision(report, candidate, previous, criteria, simulations)
        if decision["eligible"] and apply:
            source = Path(report["candidates"][candidate]["path"])
            digest = decision["sha256"]
            target = directory / f"champion_{digest}.pt"
            if not target.exists():
                temporary = target.with_suffix(".pt.tmp")
                shutil.copyfile(source, temporary)
                if _sha(temporary) != digest:
                    raise ValueError("Candidate changed while copying.")
                temporary.replace(target)
            elif _sha(target) != digest:
                raise ValueError("Existing immutable champion file has the wrong checksum.")
            manifest = {"format": 1, "checkpoint": target.name, "sha256": digest,
                        "candidate": candidate, "source": str(source.resolve()),
                        "evaluation_report": str(path.resolve()),
                        "report_sha256": hashlib.sha256(report_bytes).hexdigest(),
                        "criteria": asdict(criteria), "decision": decision,
                        "previous_sha256": previous["sha256"] if previous else None}
            # Immutable snapshots and provenance survive subsequent promotions.
            _atomic_json(directory / f"promotion_{digest}.json", manifest)
            _atomic_json(pointer, manifest)
            decision["promoted"] = True
            decision["checkpoint"] = str(target)
        return decision


def _promotion_decision(report, name, previous, criteria, simulations):
    identity = report["candidates"][name]
    if "path" not in identity or _sha(identity["path"]) != identity.get("sha256"):
        raise ValueError("Candidate must be a checkpoint matching the evaluation fingerprint.")
    if report["format"] != 1:
        raise ValueError("Unsupported gauntlet format.")
    blocks = [b for b in report["budgets"] if simulations is None or b["budget"]["simulations"] == simulations]
    if not blocks:
        raise ValueError("Requested promotion budget unavailable.")
    block = max(blocks, key=lambda item: item["budget"]["simulations"])
    candidate = block["models"][name]
    opponents = candidate["per_opponent"]
    reasons = []
    for aliases in (("v1", "v1_heuristic", "heuristic"), ("v2", "v2_minimax", "minimax")):
        matches = [label for label, identity in report["opponents"].items() if identity["agent_id"] in aliases]
        if not matches:
            reasons.append(f"Missing reference opponent {aliases[0]}.")
            continue
        for label in matches:
            row = opponents[label]
            if row["opening_families"] < criteria.min_opening_families:
                reasons.append(f"{label}: insufficient paired opening families.")
            if row["score_rate"] < criteria.min_reference_score:
                reasons.append(f"{label}: score below configured reference threshold.")
    tactics = candidate.get("competency")
    if not tactics or not tactics["action_total"] or tactics["action_passed"] / tactics["action_total"] < criteria.min_tactical_accuracy:
        reasons.append("Tactical accuracy below threshold or missing.")
    if previous:
        direct = [label for label, opponent in report["opponents"].items()
                  if opponent.get("sha256") == previous["sha256"]]
        if not direct:
            reasons.append("Current champion was not evaluated head to head.")
        else:
            row = opponents[direct[0]]
            ci = row["paired_bootstrap_95"]
            if (row["opening_families"] < criteria.min_opening_families or
                    row["score_rate"] < criteria.min_head_to_head_score or not ci or
                    ci[0] < criteria.min_head_to_head_ci_low):
                reasons.append("Head-to-head evidence against current champion is insufficient.")
        if identity["sha256"] == previous["sha256"]:
            reasons.append("Candidate is already the current champion.")
    return {"eligible": not reasons, "promoted": False, "reasons": reasons,
            "sha256": identity["sha256"], "budget": block["budget"], "criteria": asdict(criteria)}


_ARCHIVE = re.compile(r"iter_(\d+)(?:_[0-9a-f]{32})?\.pt")
_REPLAY = re.compile(r"replay_([0-9a-f]{32})\.npz")


def checkpoint_retention(run_dir, *, every=50, protected=(), apply=False):
    """Preview or remove eligible archive/replay pairs under the training lock.

    Only runs explicitly marked by the new trainer support deletion. Unknown
    checkpoint names and legacy orphan snapshots are preserved. Required generations
    are derived from every retained checkpoint including external-name copies.
    """
    if every < 1:
        raise ValueError("Archival retention period must be positive.")
    root = Path(run_dir).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("Retention target must be a training directory.")
    if any(Path(name).name != name for name in protected):
        raise ValueError("Protected checkpoint names must be local filenames.")
    marker = root / "retention_managed.json"
    managed = (marker.is_file() and not marker.is_symlink() and
               json.loads(marker.read_text(encoding="utf-8")) ==
               {"format": 1, "created_by": "neural-training-overhaul"})
    if apply and not managed:
        raise ValueError("Cleanup is enabled only for runs created by the overhaul trainer.")
    with FileLock(str(root / ".training.lock"), timeout=0):
        latest = root / "latest.pt"
        if not latest.is_file() or latest.is_symlink():
            raise ValueError("A valid latest checkpoint is required.")
        checkpoints = {}
        for path in root.glob("*.pt"):
            if path.is_symlink():
                raise ValueError("Symlinked checkpoint detected; refusing cleanup plan.")
            checkpoints[path.name] = inspect_checkpoint(path)
        retained = set(protected)
        if not retained <= checkpoints.keys():
            raise ValueError("A protected checkpoint does not exist.")
        retained.update(name for name in checkpoints if _ARCHIVE.fullmatch(name) is None)
        retained.update(name for name in checkpoints if (match := _ARCHIVE.fullmatch(name)) and
                        int(match.group(1)) % every == 0)
        # Preserve any candidate aliases and latest/best/champion by default.
        retained_generations = {checkpoints[name].replay_generation for name in retained}
        for name in retained:
            generation = checkpoints[name].replay_generation
            if generation:
                if not re.fullmatch(r"[0-9a-f]{32}", generation):
                    raise ValueError(f"Invalid replay generation for {name}.")
                snapshot = root / f"replay_{generation}.npz"
                if not snapshot.is_file() or snapshot.is_symlink():
                    raise ValueError(f"Required replay snapshot missing for {name}.")
                with np.load(snapshot, allow_pickle=False) as data:
                    require_movement_v2({key: int(data[key]) for key in
                                         ("movement_ruleset_version", "action_schema_version")}, "retained replay")
                    if str(data["generation"]) != generation:
                        raise ValueError(f"Required replay generation mismatch for {name}.")
        archives = [root / name for name in sorted(checkpoints.keys() - retained)]
        old_generations = {checkpoints[path.name].replay_generation for path in archives} - retained_generations
        replays = []
        for item in root.glob("replay_*.npz"):
            match = _REPLAY.fullmatch(item.name)
            # Managed runs can also reclaim generations whose latest.pt was
            # superseded between periodic archives. Legacy orphan history is
            # preserved even in preview.
            if match and (match.group(1) in old_generations or
                          (managed and match.group(1) not in retained_generations)):
                if item.is_symlink():
                    raise ValueError("Symlinked replay snapshot detected.")
                replays.append(item)
        paths = archives + sorted(replays)
        result = {"run_dir": str(root), "managed": managed,
                  "applied": apply, "retained_checkpoints": sorted(retained),
                  "retained_replay_generations": sorted(g for g in retained_generations if g),
                  "files": [{"name": item.name, "bytes": item.stat().st_size} for item in paths],
                  "reclaimable_bytes": sum(item.stat().st_size for item in paths)}
        if apply:
            # Remove referring archives before snapshots; an interruption can
            # leave harmless extra snapshots but never break a retained model.
            for item in paths:
                item.unlink()
        return result
