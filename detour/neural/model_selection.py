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
