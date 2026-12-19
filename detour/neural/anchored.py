"""Source-stratified replay with immutable, verified external supervision."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from detour.engine import ALL_SYMMETRIES, GameState
from detour.engine.types import ACTION_SCHEMA_VERSION, MOVEMENT_RULESET_VERSION, require_movement_v2
from detour.neural.checkpoint import inspect_checkpoint
from detour.neural.encoding import encode_legal_mask, encode_state, transform_planes
from detour.neural.expert import load_expert_dataset
from detour.neural.replay_buffer import ReplayBuffer


SOURCES = ("expert", "self_play", "competent", "historical", "exact")


def file_sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pin_file(path, expected=None):
    path = str(Path(path).resolve(strict=True))
    digest = file_sha(path)
    if expected is not None and expected != digest:
        raise ValueError(f"Replay source fingerprint mismatch: {path}")
    return path, digest


def validate_online_row(planes, mask, value, config):
    """Reconstruct the encoded active-player state and verify its real legal mask."""
    n = config.board_size
    side = 0 if planes[8, 0, 0] == 1 else 1
    positions = [None, None]
    positions[side] = tuple(map(int, np.unravel_index(np.argmax(planes[0]), (n, n))))
    positions[1-side] = tuple(map(int, np.unravel_index(np.argmax(planes[1]), (n, n))))
    inventory = [0, 0]
    inventory[side] = round(float(planes[6, 0, 0]) * config.walls_per_player)
    inventory[1-side] = round(float(planes[7, 0, 0]) * config.walls_per_player)
    h = sum(1 << int(i) for i in np.flatnonzero(planes[2, :n-1, :].ravel()))
    v = sum(1 << int(i) for i in np.flatnonzero(planes[3, :, :n-1].ravel()))
    ply = round((1-float(planes[9, 0, 0])) * config.max_plies)
    state = GameState.custom(config, *positions, tuple(inventory), h_walls=h, v_walls=v,
                             current_player=side, ply=ply)
    if (state.is_terminal or not np.array_equal(encode_state(state), planes)
            or not np.array_equal(encode_legal_mask(state), mask) or value not in (-1., 0., 1.)):
        raise ValueError("Online replay has incompatible encoded state, legal mask or terminal value.")


class ExpertReplay:
    """Immutable expert training examples and validation exclusion identities."""

    def __init__(self, config):
        config.expert_dataset, config.expert_dataset_sha256 = pin_file(
            config.expert_dataset, config.expert_dataset_sha256)
        game, train, validation, manifest = load_expert_dataset(config.expert_dataset)
        if file_sha(config.expert_dataset) != config.expert_dataset_sha256:
            raise ValueError("Expert dataset changed during loading.")
        if game != config.make_game_config():
            raise ValueError("Expert dataset game configuration differs from training.")
        self.train = train
        self.validation = validation
        self.manifest = manifest
        self.forbidden = {
            transform_planes(sample[0], sym).tobytes()
            for sample in validation for sym in ALL_SYMMETRIES
        }
        self.provenance = {
            "sha256": config.expert_dataset_sha256,
            "dataset_format": manifest["format"],
            "training_positions": len(train),
            "validation_positions": len(validation),
            "validation_families": manifest["validation_families"],
        }


class SourcedReplay:
    """Fixed-capacity online rings and read-only expert/historical sources.

    Requested positive weights are normalized across available sources. Allocate
    each batch by largest remainder, breaking ties in SOURCES order. A populated
    source smaller than its quota is sampled with replacement. Empty sources
    temporarily give their quota to other eligible sources; all draws are counted.
    """

    def __init__(self, config, expert=None):
        self.config = config
        self.capacity = config.replay_buffer_capacity
        self.board_size = config.board_size
        weights = config.replay_proportions
        if (not weights or set(weights) - set(SOURCES)
                or any(not np.isfinite(w) or w < 0 for w in weights.values())
                or sum(weights.values()) <= 0):
            raise ValueError("Replay proportions must be finite, nonnegative source weights with a positive sum.")
        self.weights = {key: float(weights.get(key, 0)) for key in SOURCES}
        if self.weights["expert"] and expert is None:
            raise ValueError("Positive expert replay weight requires an expert dataset.")
        if self.weights["historical"] and not config.historical_checkpoint:
            raise ValueError("Positive historical replay weight requires a historical checkpoint.")
        if self.weights["exact"] and not config.exact_dataset:
            raise ValueError("Positive exact replay weight requires a verified exact dataset.")
        if self.weights["competent"] and (not config.opponent_pool or
                not any(name != "self" for name in config.opponent_pool)):
            raise ValueError("Competent replay needs a mixed opponent other than self.")
        self.expert = expert
        self.buffers = {}
        for key in ("self_play", "competent"):
            self.buffers[key] = ReplayBuffer(self.capacity, self.board_size,
                                             seed=config.seed + SOURCES.index(key))
        if expert is not None and self.weights["expert"]:
            buf = ReplayBuffer(len(expert.train), self.board_size, seed=config.seed)
            buf.extend(expert.train)
            for array in (buf._planes, buf._policies, buf._masks, buf._values):
                array.flags.writeable = False
            self.buffers["expert"] = buf
        if config.historical_checkpoint:
            self._load_historical(config)
        if config.exact_dataset:
            from detour.neural.exact_data import load_exact_dataset
            config.exact_dataset, config.exact_dataset_sha256 = pin_file(
                config.exact_dataset, config.exact_dataset_sha256)
            samples = load_exact_dataset(config.exact_dataset, config.make_game_config())
            if file_sha(config.exact_dataset) != config.exact_dataset_sha256:
                raise ValueError("Exact dataset changed during loading.")
            samples = [sample for sample in samples if self._allowed(sample[0])]
            if not samples:
                raise ValueError("No eligible exact source positions.")
            buf = ReplayBuffer(len(samples), self.board_size, seed=config.seed+4)
            buf.extend(samples)
            for array in (buf._planes, buf._policies, buf._masks, buf._values):
                array.flags.writeable = False
            self.buffers["exact"] = buf
        self.last_counts = {}
        self.last_expert_mask = np.empty(0, dtype=bool)
        self.rejected_validation = 0

    def _load_historical(self, config):
        path, checkpoint_sha = pin_file(config.historical_checkpoint)
        metadata = inspect_checkpoint(path)
        generation = metadata.replay_generation
        if metadata.game_config != config.make_game_config() or not generation:
            raise ValueError("Historical checkpoint requires matching game configuration and verified replay generation.")
        if len(generation) != 32 or any(ch not in "0123456789abcdef" for ch in generation):
            raise ValueError("Invalid historical replay generation.")
        replay, replay_sha = pin_file(Path(path).parent / f"replay_{generation}.npz")
        fingerprints = {"checkpoint": checkpoint_sha, "replay": replay_sha}
        if config.historical_fingerprints is not None and config.historical_fingerprints != fingerprints:
            raise ValueError("Historical replay fingerprint mismatch.")
        if (metadata.training_config or {}).get("replay_proportions") is not None:
            # Reuse only historical online neural samples. Static supervision is
            # separately configured for every new run.
            with np.load(replay, allow_pickle=False) as archive:
                if int(archive["sourced_format"]) != 1 or str(archive["generation"]) != generation:
                    raise ValueError("Historical sourced replay generation differs.")
                old_sources = []
                for key in ("self_play", "competent"):
                    prefix = key + "_"
                    fields = {name[len(prefix):]: archive[name] for name in archive.files if name.startswith(prefix)}
                    old_sources.append(ReplayBuffer.from_snapshot(fields, expected_generation=generation))
        else:
            old_sources = [ReplayBuffer.load(replay, expected_generation=generation)]
        if (any(old.board_size != self.board_size for old in old_sources)
                or file_sha(path) != checkpoint_sha or file_sha(replay) != replay_sha):
            raise ValueError("Historical replay configuration or content changed.")
        eligible = []
        game_config = config.make_game_config()
        for old in old_sources:
            data = old.snapshot()
            for plane, policy, mask, value in zip(data["planes"], data["policies"], data["masks"], data["values"]):
                validate_online_row(plane, mask, value, game_config)
                if self._allowed(plane):
                    eligible.append((plane, policy, mask, value))
        if not eligible:
            raise ValueError("Historical replay contains no eligible positions.")
        buf = ReplayBuffer(len(eligible), self.board_size, seed=config.seed + 3)
        buf.extend(eligible)
        for array in (buf._planes, buf._policies, buf._masks, buf._values):
            array.flags.writeable = False
        self.buffers["historical"] = buf
        config.historical_checkpoint = path
        config.historical_fingerprints = fingerprints

    def _allowed(self, planes):
        return self.expert is None or planes.tobytes() not in self.expert.forbidden

    def extend_generation(self, samples, provenance):
        games = (provenance or {}).get("games")
        if games is None:
            partitions = [("self_play", samples)]
        else:
            partitions = []
            start = 0
            for game in games:
                end = start + game["learner_samples"]
                source = "self_play" if game["opponent"] == "self" else "competent"
                partitions.append((source, samples[start:end]))
                start = end
            if start != len(samples):
                raise ValueError("Mixed source provenance does not match generated samples.")
        self.rejected_validation = 0
        for source, rows in partitions:
            for sample in rows:
                if self._allowed(sample[0]):
                    self.buffers[source].add(*sample)
                else:
                    self.rejected_validation += 1

    def __len__(self):
        return sum(len(buf) for buf in self.buffers.values())

    def sizes(self):
        return {key: len(self.buffers[key]) if key in self.buffers else 0 for key in SOURCES}

    def sample_batch(self, batch_size, *, augment_symmetry=True):
        sizes = self.sizes()
        eligible = {key: weight for key, weight in self.weights.items() if weight > 0 and sizes[key]}
        if not eligible:
            raise ValueError("No requested replay source has eligible samples.")
        quotas = {key: batch_size * weight / sum(eligible.values()) for key, weight in eligible.items()}
        counts = {key: int(quota) for key, quota in quotas.items()}
        order = sorted(quotas, key=lambda key: (counts[key] - quotas[key], SOURCES.index(key)))
        for key in order[:batch_size - sum(counts.values())]:
            counts[key] += 1
        self.last_counts = {key: counts.get(key, 0) for key in SOURCES}
        pieces = []
        flags = []
        for key in SOURCES:
            count = self.last_counts[key]
            if count:
                pieces.append(self.buffers[key].sample_batch(
                    count, augment_symmetry=augment_symmetry, replace=count > sizes[key]))
                flags.extend([key == "expert"] * count)
        self.last_expert_mask = np.asarray(flags, dtype=bool)
        return tuple(np.concatenate(columns, axis=0) for columns in zip(*pieces))

    def save(self, path, *, generation):
        """One atomic generation file contains online samples and all sampler states."""
        target = Path(path)
        temporary = target.with_suffix(".tmp.npz")
        fields = dict(sourced_format=1, generation=generation,
                      movement_ruleset_version=MOVEMENT_RULESET_VERSION,
                      action_schema_version=ACTION_SCHEMA_VERSION,
                      expert_provenance=json.dumps(self.expert.provenance if self.expert else None),
                      historical_fingerprints=json.dumps(self.config.historical_fingerprints),
                      exact_dataset_sha256=json.dumps(self.config.exact_dataset_sha256), weights=json.dumps(self.weights))
        for key, buf in self.buffers.items():
            if key in ("expert", "historical", "exact"):
                fields[f"{key}_rng_state"] = json.dumps(buf._rng.bit_generator.state)
            else:
                fields.update({f"{key}_{name}": value for name, value in buf.snapshot(generation).items()})
        np.savez_compressed(temporary, **fields)
        temporary.replace(target)

    def restore(self, path, generation):
        game_config = self.config.make_game_config()
        with np.load(path, allow_pickle=False) as data:
            require_movement_v2({name: int(data[name]) for name in
                                 ("movement_ruleset_version", "action_schema_version")}, "sourced replay")
            stored_weights = json.loads(str(data["weights"]))
            stored_weights.setdefault("exact", 0.0)
            exact_sha = json.loads(str(data["exact_dataset_sha256"])) if "exact_dataset_sha256" in data else None
            if (int(data["sourced_format"]) != 1 or str(data["generation"]) != generation
                    or stored_weights != self.weights or exact_sha != self.config.exact_dataset_sha256
                    or json.loads(str(data["expert_provenance"])) != (self.expert.provenance if self.expert else None)
                    or json.loads(str(data["historical_fingerprints"])) != self.config.historical_fingerprints):
                raise ValueError("Sourced replay generation or provenance differs.")
            for key, buf in self.buffers.items():
                if key in ("expert", "historical", "exact"):
                    buf._rng.bit_generator.state = json.loads(str(data[f"{key}_rng_state"]))
                else:
                    prefix = key + "_"
                    fields = {name[len(prefix):]: data[name] for name in data.files if name.startswith(prefix)}
                    restored = ReplayBuffer.from_snapshot(fields, expected_generation=generation)
                    if restored.capacity != self.capacity or restored.board_size != self.board_size:
                        raise ValueError("Sourced replay dimensions differ.")
                    snapshot = restored.snapshot()
                    for plane, mask, value in zip(snapshot["planes"], snapshot["masks"], snapshot["values"]):
                        validate_online_row(plane, mask, value, game_config)
                        if not self._allowed(plane):
                            raise ValueError("Online replay contains a held-out expert position.")
                    self.buffers[key] = restored
