"""Spatial tensor encoding and exact D2 symmetry transformations for Detour neural networks."""

from __future__ import annotations

import numpy as np

from detour.engine import (
    GameState,
    Symmetry,
    action_index_permutation,
)

NUM_INPUT_CHANNELS = 12


def encode_state(state: GameState) -> np.ndarray:
    """Encode GameState into a (12, N, N) float32 tensor containing full state information.

    Channels:
      0: Active player pawn position (one-hot)
      1: Opponent pawn position (one-hot)
      2: Horizontal blocked edges H(r, c) at [r, c] (row N-1 always 0)
      3: Vertical blocked edges V(r, c) at [r, c] (col N-1 always 0)
      4: Active player goal row mask
      5: Opponent goal row mask
      6: Active player remaining walls normalized (walls[cur] / max(1, initial_walls))
      7: Opponent remaining walls normalized (walls[opp] / max(1, initial_walls))
      8: Side-to-move indicator (1.0 if P0, 0.0 if P1)
      9: Remaining turn horizon normalized (remaining_plies / max_plies)
     10: Game configuration: initial walls normalized (min(1.0, initial_walls / 20.0))
     11: Game configuration: max plies normalized (min(1.0, max_plies / 400.0))
    """
    n = state.board_size
    planes = np.zeros((NUM_INPUT_CHANNELS, n, n), dtype=np.float32)

    cur = state.current_player
    opp = 1 - cur
    cr, cc = state.positions[cur]
    orow, ocol = state.positions[opp]

    planes[0, cr, cc] = 1.0
    planes[1, orow, ocol] = 1.0

    # Horizontal blocked edges
    rem_h = state.h_walls
    while rem_h:
        lsb = rem_h & -rem_h
        idx = lsb.bit_length() - 1
        r, c = divmod(idx, n)
        planes[2, r, c] = 1.0
        rem_h ^= lsb

    # Vertical blocked edges
    w = n - 1
    rem_v = state.v_walls
    while rem_v:
        lsb = rem_v & -rem_v
        idx = lsb.bit_length() - 1
        r, c = divmod(idx, w)
        planes[3, r, c] = 1.0
        rem_v ^= lsb

    # Goal directions (goal rows)
    planes[4, state.config.goal_row(cur), :] = 1.0
    planes[5, state.config.goal_row(opp), :] = 1.0

    # Remaining wall inventories
    max_w = max(1, state.config.walls_per_player)
    planes[6, :, :] = state.walls_remaining[cur] / float(max_w)
    planes[7, :, :] = state.walls_remaining[opp] / float(max_w)

    # Player to move
    planes[8, :, :] = 1.0 if cur == 0 else 0.0

    # Remaining turn horizon
    planes[9, :, :] = state.remaining_plies / float(max(1, state.config.max_plies))

    # Relevant game configuration
    planes[10, :, :] = min(1.0, state.config.walls_per_player / 20.0)
    planes[11, :, :] = min(1.0, state.config.max_plies / 400.0)

    return planes


def encode_legal_mask(state: GameState) -> np.ndarray:
    """Return boolean legal-action mask of shape (action_space_size,)."""
    mask = np.zeros(state.config.action_space_size, dtype=np.bool_)
    for idx in state.legal_action_indices():
        mask[idx] = True
    return mask


def encode_states_batch(states: list[GameState]) -> tuple[np.ndarray, np.ndarray]:
    """Encode a batch of same-board-size states into (planes_batch, masks_batch)."""
    if not states:
        raise ValueError("states must be non-empty")
    planes = np.stack([encode_state(s) for s in states], axis=0)
    masks = np.stack([encode_legal_mask(s) for s in states], axis=0)
    return planes, masks


def transform_planes(planes: np.ndarray, sym: Symmetry) -> np.ndarray:
    """Apply an exact D2 symmetry transformation directly to a (12, N, N) state tensor."""
    if sym is Symmetry.IDENTITY:
        return planes.copy()

    n = planes.shape[1]
    out = planes.copy()

    if sym is Symmetry.FLIP_H:
        # Cell-aligned channels: active pawn, opp pawn, goal rows
        out[0] = planes[0, :, ::-1]
        out[1] = planes[1, :, ::-1]
        out[4] = planes[4, :, ::-1]
        out[5] = planes[5, :, ::-1]
        # H-walls occupy rows 0..N-2, cols 0..N-1
        out[2, : n - 1, :] = planes[2, : n - 1, ::-1]
        out[2, n - 1, :] = 0.0
        # V-walls occupy rows 0..N-1, cols 0..N-2
        out[3, :, : n - 1] = planes[3, :, n - 2 :: -1]
        out[3, :, n - 1] = 0.0
        return out

    if sym is Symmetry.FLIP_V_SWAP:
        out[0] = planes[0, ::-1, :]
        out[1] = planes[1, ::-1, :]
        out[4] = planes[4, ::-1, :]
        out[5] = planes[5, ::-1, :]
        out[2, : n - 1, :] = planes[2, n - 2 :: -1, :]
        out[2, n - 1, :] = 0.0
        out[3, :, : n - 1] = planes[3, ::-1, : n - 1]
        out[3, :, n - 1] = 0.0
        # Player identities swap P0 <-> P1 so channel 8 flips 1.0 <-> 0.0
        out[8] = 1.0 - planes[8]
        return out

    # ROT180_SWAP
    out[0] = planes[0, ::-1, ::-1]
    out[1] = planes[1, ::-1, ::-1]
    out[4] = planes[4, ::-1, ::-1]
    out[5] = planes[5, ::-1, ::-1]
    out[2, : n - 1, :] = planes[2, n - 2 :: -1, ::-1]
    out[2, n - 1, :] = 0.0
    out[3, :, : n - 1] = planes[3, ::-1, n - 2 :: -1]
    out[3, :, n - 1] = 0.0
    out[8] = 1.0 - planes[8]
    return out


def transform_policy_vector(
    vec: np.ndarray, board_size: int, sym: Symmetry
) -> np.ndarray:
    """Permute a length-A policy or mask vector under exact D2 symmetry `sym`."""
    if sym is Symmetry.IDENTITY:
        return vec.copy()
    perm = action_index_permutation(board_size, sym)
    # Every symmetry in D2 is self-inverse (perm[perm[i]] == i), so vec[perm] is exact
    return vec[np.asarray(perm, dtype=np.int64)]


def transform_training_sample(
    planes: np.ndarray,
    policy: np.ndarray,
    legal_mask: np.ndarray,
    board_size: int,
    sym: Symmetry,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simultaneously apply exact D2 symmetry to (planes, policy, legal_mask)."""
    return (
        transform_planes(planes, sym),
        transform_policy_vector(policy, board_size, sym),
        transform_policy_vector(legal_mask, board_size, sym),
    )
