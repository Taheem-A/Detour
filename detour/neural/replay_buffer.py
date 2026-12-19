"""Memory-efficient ring replay buffer with on-the-fly exact D2 symmetry augmentation."""

from __future__ import annotations

from pathlib import Path
import json
import numpy as np

from detour.engine import ALL_SYMMETRIES, get_action_codec
from detour.engine.types import MOVEMENT_RULESET_VERSION, ACTION_SCHEMA_VERSION, require_movement_v2
from detour.neural.encoding import NUM_INPUT_CHANNELS, transform_training_sample


class ReplayBuffer:
    """Fixed-capacity FIFO circular replay buffer for self-play (state, policy, mask, value) tuples."""

    def __init__(
        self,
        capacity: int,
        board_size: int,
        *,
        seed: int = 42,
    ) -> None:
        if capacity < 1:
            raise ValueError(f"capacity must be >= 1, got {capacity}")
        self.capacity = capacity
        self.board_size = board_size
        self.action_space_size = get_action_codec(board_size).action_space_size
        self._rng = np.random.default_rng(seed)

        self._planes = np.zeros(
            (capacity, NUM_INPUT_CHANNELS, board_size, board_size), dtype=np.float32
        )
        self._policies = np.zeros((capacity, self.action_space_size), dtype=np.float32)
        self._masks = np.zeros((capacity, self.action_space_size), dtype=np.bool_)
        self._values = np.zeros((capacity,), dtype=np.float32)

        self._cursor = 0
        self._size = 0

    def __len__(self) -> int:
        return self._size

    def add(
        self,
        planes: np.ndarray,
        policy: np.ndarray,
        legal_mask: np.ndarray,
        value: float,
    ) -> None:
        if (planes.shape != self._planes.shape[1:] or policy.shape != (self.action_space_size,)
                or legal_mask.shape != (self.action_space_size,)):
            raise ValueError("Training sample does not match replay buffer dimensions.")
        if (not np.isfinite(planes).all() or not np.isfinite(policy).all()
                or not np.isfinite(value) or not -1.0 <= value <= 1.0
                or not np.isin(legal_mask, (0, 1)).all()
                or (policy < 0).any() or not np.isclose(policy.sum(), 1.0, atol=1e-5)
                or np.any(policy[~legal_mask.astype(bool)] != 0)):
            raise ValueError("Invalid training sample policy, mask, or value.")
        idx = self._cursor
        self._planes[idx] = planes
        self._policies[idx] = policy
        self._masks[idx] = legal_mask
        self._values[idx] = float(value)
        self._cursor = (self._cursor + 1) % self.capacity
        if self._size < self.capacity:
            self._size += 1

    def extend(
        self,
        samples: list[tuple[np.ndarray, np.ndarray, np.ndarray, float]],
    ) -> None:
        for planes, policy, mask, val in samples:
            self.add(planes, policy, mask, val)

    def sample_batch(
        self, batch_size: int, *, augment_symmetry: bool = True, replace: bool = False
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Sample a mini-batch with optional random D2 symmetry augmentation."""
        if self._size == 0:
            raise ValueError("Cannot sample from an empty ReplayBuffer.")
        actual_bs = batch_size if replace else min(batch_size, self._size)
        indices = self._rng.choice(self._size, size=actual_bs, replace=replace)

        planes_b = self._planes[indices].copy()
        policies_b = self._policies[indices].copy()
        masks_b = self._masks[indices].copy()
        values_b = self._values[indices].copy()

        if augment_symmetry:
            sym_choices = self._rng.integers(0, len(ALL_SYMMETRIES), size=actual_bs)
            for i, sym_idx in enumerate(sym_choices):
                sym = ALL_SYMMETRIES[int(sym_idx)]
                if sym != 0:
                    p_t, pi_t, m_t = transform_training_sample(
                        planes_b[i], policies_b[i], masks_b[i], self.board_size, sym
                    )
                    planes_b[i] = p_t
                    policies_b[i] = pi_t
                    masks_b[i] = m_t

        return planes_b, policies_b, masks_b, values_b

    def snapshot(self, generation: str = "") -> dict:
        return dict(
            generation=np.str_(generation),
            movement_ruleset_version=np.int32(MOVEMENT_RULESET_VERSION),
            action_schema_version=np.int32(ACTION_SCHEMA_VERSION),
            rng_state=np.str_(json.dumps(self._rng.bit_generator.state)),
            board_size=np.int32(self.board_size),
            capacity=np.int32(self.capacity),
            cursor=np.int32(self._cursor),
            size=np.int32(self._size),
            planes=self._planes[: self._size],
            policies=self._policies[: self._size],
            masks=self._masks[: self._size],
            values=self._values[: self._size],
        )

    def save(self, path: str | Path, *, generation: str = "") -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(target.suffix + ".tmp.npz")
        np.savez_compressed(temporary, **self.snapshot(generation))
        temporary.replace(target)
        return target

    @classmethod
    def load(
        cls, path: str | Path, *, capacity: int | None = None,
        seed: int = 42, expected_generation: str | None = None,
    ) -> ReplayBuffer:
        with np.load(Path(path), allow_pickle=False) as data:
            return cls.from_snapshot(data, capacity=capacity, seed=seed,
                                     expected_generation=expected_generation)

    @classmethod
    def from_snapshot(cls, data, *, capacity=None, seed=42, expected_generation=None):
        require_movement_v2({k: int(data[k]) for k in ("movement_ruleset_version", "action_schema_version") if k in data}, "replay buffer")
        if expected_generation is not None and (
            "generation" not in data or str(data["generation"]) != expected_generation
        ):
            raise ValueError("Replay buffer generation does not match checkpoint.")
        board_size = int(data["board_size"])
        stored_cap = int(data["capacity"])
        cap = capacity if capacity is not None else stored_cap
        buf = cls(capacity=cap, board_size=board_size, seed=seed)
        size, cursor = int(data["size"]), int(data["cursor"])
        if not (0 <= size <= stored_cap and 0 <= cursor < stored_cap) or (size < stored_cap and cursor != size):
            raise ValueError("Invalid replay buffer ring metadata.")
        planes, policies = data["planes"], data["policies"]
        masks, values = data["masks"], data["values"]
        if any(len(array) != size for array in (planes, policies, masks, values)):
            raise ValueError("Replay buffer metadata and array sizes differ.")
        if (planes.shape[1:] != buf._planes.shape[1:] or policies.shape[1:] != buf._policies.shape[1:]
                or masks.shape[1:] != buf._masks.shape[1:] or values.ndim != 1):
            raise ValueError("Replay buffer arrays do not match board dimensions.")
        if (not np.isfinite(planes).all() or not np.isfinite(policies).all()
                or not np.isfinite(values).all() or (np.abs(values) > 1).any()
                or not np.isin(masks, (0, 1)).all()
                or (policies < 0).any() or not np.allclose(policies.sum(axis=1), 1, atol=1e-5)
                or np.any(policies[~masks.astype(bool)] != 0)):
            raise ValueError("Invalid replay buffer training samples.")
        if cap == stored_cap:
            # Preserve physical order as well as cursor for reproducible sampling.
            buf._planes[:size] = planes
            buf._policies[:size] = policies
            buf._masks[:size] = masks
            buf._values[:size] = values
            buf._size, buf._cursor = size, cursor
        else:
            # A full ring's oldest item is at its cursor, not at index zero.
            oldest = cursor if size == stored_cap else 0
            for offset in range(max(0, size - cap), size):
                i = (oldest + offset) % stored_cap
                buf.add(planes[i], policies[i], masks[i], float(values[i]))
        if "rng_state" in data:
            buf._rng.bit_generator.state = json.loads(str(data["rng_state"]))
        elif expected_generation is not None:
            raise ValueError("Generation-matched replay is missing its sampling RNG state.")
        return buf
