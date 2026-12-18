"""Statistical utilities for Detour benchmarking: Wilson CIs and relative Elo estimation."""

from __future__ import annotations

import math
from typing import Mapping


def wilson_confidence_interval(
    successes: float, total: int, z: float = 1.959963984540054
) -> tuple[float, float]:
    """Compute the 95% (default z=1.96) Wilson score confidence interval for a proportion.

    Accepts fractional successes (e.g. wins + 0.5 * draws) cleanly clamped to [0, total].
    """
    if total <= 0:
        return (0.0, 1.0)
    s = max(0.0, min(float(total), float(successes)))
    p = s / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half_width = (
        z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total) / denom
    )
    return (max(0.0, center - half_width), min(1.0, center + half_width))


def estimate_relative_elo(
    agent_ids: list[str],
    pair_scores: Mapping[tuple[str, str], tuple[float, int]],
    *,
    anchor_elo: float = 1000.0,
    anchor_agent: str | None = None,
    prior_games: float = 0.5,
    max_iters: int = 200,
) -> dict[str, float]:
    """Estimate relative Elo ratings via regularized Bradley-Terry / logistic MLE.

    Args:
        agent_ids: list of participant IDs.
        pair_scores: mapping (a, b) -> (score_for_a, num_games) where draws count as 0.5.
        anchor_elo: reference Elo rating.
        anchor_agent: if specified and present, fixed to `anchor_elo`; otherwise mean Elo = anchor_elo.
        prior_games: weak symmetric draw prior added per active pair to prevent divergence on 100% sweeps.
    """
    if not agent_ids:
        return {}
    if len(agent_ids) == 1:
        return {agent_ids[0]: anchor_elo}

    # Aggregate symmetric pairwise matrix W[i, j] = regularized score of i vs j, N[i, j] = total games
    idx_map = {aid: i for i, aid in enumerate(agent_ids)}
    k = len(agent_ids)
    w_mat = [[0.0] * k for _ in range(k)]
    n_mat = [[0.0] * k for _ in range(k)]

    for (a, b), (score_a, games) in pair_scores.items():
        if a == b or games <= 0 or a not in idx_map or b not in idx_map:
            continue
        ia, ib = idx_map[a], idx_map[b]
        w_mat[ia][ib] += score_a
        w_mat[ib][ia] += games - score_a
        n_mat[ia][ib] += games
        n_mat[ib][ia] += games

    # Apply weak draw prior only on pairs that played (plus tiny connectivity prior to anchor)
    for i in range(k):
        for j in range(i + 1, k):
            if n_mat[i][j] > 0:
                w_mat[i][j] += 0.5 * prior_games
                w_mat[j][i] += 0.5 * prior_games
                n_mat[i][j] += prior_games
                n_mat[j][i] += prior_games

    # Iterative MM algorithm for Bradley-Terry strength parameters gamma_i > 0
    # Elo_i = 400 * log10(gamma_i) + C
    gamma = [1.0] * k
    for _ in range(max_iters):
        max_delta = 0.0
        new_gamma = gamma[:]
        for i in range(k):
            wins_i = sum(w_mat[i][j] for j in range(k) if j != i)
            denom = 0.0
            for j in range(k):
                if i != j and n_mat[i][j] > 0:
                    denom += n_mat[i][j] / (gamma[i] + gamma[j])
            if denom > 0 and wins_i > 0:
                updated = wins_i / denom
                max_delta = max(max_delta, abs(math.log(updated / gamma[i])))
                new_gamma[i] = updated
        # Normalize geometric mean to 1 for numerical stability
        log_mean = sum(math.log(g) for g in new_gamma) / k
        scale = math.exp(-log_mean)
        gamma = [g * scale for g in new_gamma]
        if max_delta < 1e-7:
            break

    raw_elos = {aid: 400.0 * math.log10(gamma[idx_map[aid]]) for aid in agent_ids}
    if anchor_agent is not None and anchor_agent in raw_elos:
        shift = anchor_elo - raw_elos[anchor_agent]
    else:
        mean_raw = sum(raw_elos.values()) / k
        shift = anchor_elo - mean_raw

    return {aid: round(val + shift, 1) for aid, val in raw_elos.items()}
