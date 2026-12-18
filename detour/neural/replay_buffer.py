"""Memory-efficient ring replay buffer with on-the-fly exact D2 symmetry augmentation."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from detour.engine import ALL_SYMMETRIES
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
        self.action_space_size = 4 + 2 * board_size * (board_size - 1)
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
        self, batch_size: int, *, augment_symmetry: bool = True
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Sample a mini-batch with optional random D2 symmetry augmentation."""
        if self._size == 0:
            raise ValueError("Cannot sample from an empty ReplayBuffer.")
        actual_bs = min(batch_size, self._size)
        indices = self._rng.choice(self._size, size=actual_bs, replace=False)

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

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            target,
            board_size=np.int32(self.board_size),
            capacity=np.int32(self.capacity),
            cursor=np.int32(self._cursor),
            size=np.int32(self._size),
            planes=self._planes[: self._size],
            policies=self._policies[: self._size],
            masks=self._masks[: self._size],
            values=self._values[: self._size],
        )
        return target

    @classmethod
    def load(
        cls, path: str | Path, *, capacity: int | None = None, seed: int = 42
    ) -> ReplayBuffer:
        data = np.load(Path(path))
        board_size = int(data["board_size"])
        stored_cap = int(data["capacity"])
        cap = capacity if capacity is not None else stored_cap
        buf = cls(capacity=cap, board_size=board_size, seed=seed)
        size = int(data["size"])
        planes = data["planes"]
        policies = data["policies"]
        masks = data["masks"]
        values = data["values"]
        start = max(0, size - cap)
        for i in range(start, size):
            buf.add(planes[i], policies[i], masks[i], float(values[i]))
        return buf
