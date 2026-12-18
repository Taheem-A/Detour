"""PyTorch policy-value neural networks, state encoding, checkpoints, and RL training."""

from detour.neural.checkpoint import (
    CheckpointMetadata,
    inspect_checkpoint,
    list_checkpoints,
    load_checkpoint,
    save_checkpoint,
)
from detour.neural.encoding import (
    NUM_INPUT_CHANNELS,
    encode_legal_mask,
    encode_state,
    encode_states_batch,
    transform_planes,
    transform_policy_vector,
    transform_training_sample,
)
from detour.neural.network import DetourResNet, NetworkConfig, resolve_torch_device
from detour.neural.profiles import (
    TRAINING_PROFILE_NAMES,
    TrainingConfig,
    get_training_profile,
)
from detour.neural.replay_buffer import ReplayBuffer
from detour.neural.self_play import (
    SelfPlayBatchStats,
    generate_self_play_games_batched,
    generate_self_play_games_mp,
)
from detour.neural.trainer import SelfPlayTrainer, TrainingRunResult

__all__ = [
    "CheckpointMetadata",
    "DetourResNet",
    "NUM_INPUT_CHANNELS",
    "NetworkConfig",
    "ReplayBuffer",
    "SelfPlayBatchStats",
    "SelfPlayTrainer",
    "TRAINING_PROFILE_NAMES",
    "TrainingConfig",
    "TrainingRunResult",
    "encode_legal_mask",
    "encode_state",
    "encode_states_batch",
    "generate_self_play_games_batched",
    "generate_self_play_games_mp",
    "get_training_profile",
    "inspect_checkpoint",
    "list_checkpoints",
    "load_checkpoint",
    "resolve_torch_device",
    "save_checkpoint",
    "transform_planes",
    "transform_policy_vector",
    "transform_training_sample",
]
