"""PyTorch Policy-Value Residual Convolutional Neural Network for Detour."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from detour.engine import GameState, get_action_codec
from detour.engine.types import MOVEMENT_RULESET_VERSION, ACTION_SCHEMA_VERSION, require_movement_v2
from detour.neural.encoding import NUM_INPUT_CHANNELS, encode_legal_mask, encode_state, encode_states_batch


@dataclass(frozen=True)
class NetworkConfig:
    """Architecture hyperparameters for DetourResNet."""

    board_size: int = 7
    in_channels: int = NUM_INPUT_CHANNELS
    num_res_blocks: int = 4
    channels: int = 64
    value_hidden: int = 64
    preset_name: str = "compact"
    movement_ruleset_version: int = MOVEMENT_RULESET_VERSION
    action_schema_version: int = ACTION_SCHEMA_VERSION

    def __post_init__(self) -> None:
        require_movement_v2(self.to_dict(), "network configuration")

    @property
    def action_space_size(self) -> int:
        return get_action_codec(self.board_size).action_space_size

    @classmethod
    def from_preset(cls, preset: str, board_size: int = 7) -> NetworkConfig:
        key = preset.lower().strip()
        if key == "tiny":
            return cls(
                board_size=board_size,
                num_res_blocks=2,
                channels=32,
                value_hidden=32,
                preset_name="tiny",
            )
        if key == "compact":
            return cls(
                board_size=board_size,
                num_res_blocks=4,
                channels=64,
                value_hidden=64,
                preset_name="compact",
            )
        if key == "standard":
            return cls(
                board_size=board_size,
                num_res_blocks=6,
                channels=96,
                value_hidden=96,
                preset_name="standard",
            )
        if key == "large":
            return cls(
                board_size=board_size,
                num_res_blocks=10,
                channels=128,
                value_hidden=128,
                preset_name="large",
            )
        raise ValueError(
            f"Unknown architecture preset {preset!r}. Expected tiny, compact, standard, or large."
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> NetworkConfig:
        require_movement_v2(data, "network configuration")
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in data.items() if k in valid})


class ResidualBlock(nn.Module):
    """Standard 3x3 pre-skip residual block preserving N x N spatial resolution."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        return F.relu(out + x, inplace=True)


class DetourResNet(nn.Module):
    """AlphaZero-inspired dual-head Policy + Value Residual CNN for Detour."""

    def __init__(self, config: NetworkConfig) -> None:
        super().__init__()
        self.config = config
        n = config.board_size
        c = config.channels

        self.stem = nn.Sequential(
            nn.Conv2d(config.in_channels, c, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c),
            nn.ReLU(inplace=True),
        )
        self.tower = nn.Sequential(
            *(ResidualBlock(c) for _ in range(config.num_res_blocks))
        )

        # Policy head: preserves spatial wall & move geometry before projecting to action logits
        self.policy_conv = nn.Conv2d(c, 2, kernel_size=1, bias=False)
        self.policy_bn = nn.BatchNorm2d(2)
        self.policy_fc = nn.Linear(2 * n * n, config.action_space_size)

        # Value head: predicts expected terminal outcome in [-1, +1] for current player
        self.value_conv = nn.Conv2d(c, 1, kernel_size=1, bias=False)
        self.value_bn = nn.BatchNorm2d(1)
        self.value_fc1 = nn.Linear(n * n, config.value_hidden)
        self.value_fc2 = nn.Linear(config.value_hidden, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass returning (policy_logits [B, A], value [B])."""
        h = self.tower(self.stem(x))

        p = F.relu(self.policy_bn(self.policy_conv(h)), inplace=True)
        p = p.flatten(start_dim=1)
        policy_logits = self.policy_fc(p)

        v = F.relu(self.value_bn(self.value_conv(h)), inplace=True)
        v = v.flatten(start_dim=1)
        v = F.relu(self.value_fc1(v), inplace=True)
        value = torch.tanh(self.value_fc2(v)).squeeze(-1)
        return policy_logits, value

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @staticmethod
    def masked_log_softmax(
        logits: torch.Tensor, legal_mask: torch.Tensor
    ) -> torch.Tensor:
        """Compute numerically stable log-softmax over legal actions only."""
        logits_f32 = logits.float()
        mask_bool = legal_mask.bool()
        masked = logits_f32.masked_fill(~mask_bool, -1e9)
        return F.log_softmax(masked, dim=-1)

    @staticmethod
    def masked_probs(logits: torch.Tensor, legal_mask: torch.Tensor) -> torch.Tensor:
        """Compute probability distribution strictly zeroed on illegal actions."""
        logits_f32 = logits.float()
        mask_bool = legal_mask.bool()
        masked = logits_f32.masked_fill(~mask_bool, -1e9)
        probs = F.softmax(masked, dim=-1)
        probs = probs * mask_bool.float()
        denom = probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        return probs / denom

    @torch.no_grad()
    def predict_single(
        self, state: GameState, device: torch.device | None = None
    ) -> tuple[np.ndarray, float]:
        """Evaluate a single GameState, returning (legal_masked_probs [A], value float)."""
        if state.board_size != self.config.board_size:
            raise ValueError(
                f"Model board_size={self.config.board_size} does not match state board_size={state.board_size}"
            )
        dev = device or next(self.parameters()).device
        planes = encode_state(state)
        mask = encode_legal_mask(state)
        x = torch.from_numpy(planes).unsqueeze(0).to(dev, non_blocking=True)
        m = torch.from_numpy(mask).unsqueeze(0).to(dev, non_blocking=True)
        was_training = self.training
        if was_training:
            self.eval()
        logits, val = self.forward(x)
        probs = self.masked_probs(logits, m)[0].cpu().numpy()
        v = float(val[0].item())
        if was_training:
            self.train()
        return probs, v

    @torch.no_grad()
    def predict_batch(
        self, states: list[GameState], device: torch.device | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate a batch of GameStates in one forward pass."""
        if not states:
            raise ValueError("predict_batch requires at least one state.")
        for s in states:
            if s.board_size != self.config.board_size:
                raise ValueError(
                    f"Model board_size={self.config.board_size} != state board_size={s.board_size}"
                )
        dev = device or next(self.parameters()).device
        planes_np, masks_np = encode_states_batch(states)
        x = torch.from_numpy(planes_np).to(dev, non_blocking=True)
        m = torch.from_numpy(masks_np).to(dev, non_blocking=True)
        was_training = self.training
        if was_training:
            self.eval()
        logits, vals = self.forward(x)
        probs = self.masked_probs(logits, m).cpu().numpy()
        values = vals.float().cpu().numpy()
        if was_training:
            self.train()
        return probs, values


def resolve_torch_device(preferred: str = "auto") -> torch.device:
    """Resolve 'auto', 'cuda', or 'cpu' cleanly with automatic CPU fallback."""
    pref = preferred.lower().strip()
    if pref == "cpu":
        return torch.device("cpu")
    if pref in ("auto", "cuda"):
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device("cpu")
