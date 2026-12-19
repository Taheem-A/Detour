"""Self-play game generation with lockstep batched GPU MCTS and Windows-safe multiprocessing."""

from __future__ import annotations

from dataclasses import dataclass
import math
import multiprocessing as mp
import time
from typing import Any

import numpy as np
import torch

from detour.agents.base import CancelToken
from detour.engine import Action, GameConfig, GameState, Outcome
from detour.neural.encoding import encode_legal_mask, encode_state
from detour.neural.network import DetourResNet, NetworkConfig


class _PUCTNode:
    """Lightweight PUCT tree node used inside lockstep batched self-play."""

    __slots__ = (
        "state",
        "parent",
        "action",
        "action_idx",
        "prior",
        "children",
        "visits",
        "value_sum",
        "is_expanded",
    )

    def __init__(
        self,
        state: GameState,
        parent: _PUCTNode | None = None,
        action: Action | None = None,
        action_idx: int = -1,
        prior: float = 1.0,
    ) -> None:
        self.state = state
        self.parent = parent
        self.action = action
        self.action_idx = action_idx
        self.prior = prior
        self.children: list[_PUCTNode] = []
        self.visits: int = 0
        self.value_sum: float = 0.0
        self.is_expanded: bool = False

    @property
    def q_value(self) -> float:
        return self.value_sum / self.visits if self.visits > 0 else 0.0

    def select_child(self, c_puct: float) -> _PUCTNode:
        sqrt_parent = math.sqrt(max(1, self.visits))
        best_child = self.children[0]
        best_score = -1e18
        for child in self.children:
            q = child.value_sum / child.visits if child.visits > 0 else 0.0
            u = c_puct * child.prior * sqrt_parent / (1.0 + child.visits)
            score = q + u
            if score > best_score:
                best_score = score
                best_child = child
        return best_child


@dataclass
class SelfPlaySample:
    """Single training example generated from self-play."""

    planes: np.ndarray
    policy: np.ndarray
    legal_mask: np.ndarray
    value: float


@dataclass
class SelfPlayBatchStats:
    """Telemetry from a batch of self-play games."""

    games_completed: int
    total_samples: int
    p0_wins: int
    p1_wins: int
    draws: int
    avg_plies: float
    elapsed_s: float
    cancelled: bool


def _expand_puct_node(
    node: _PUCTNode,
    probs: np.ndarray,
    rng: np.random.Generator,
    *,
    add_dirichlet: bool,
    dirichlet_alpha: float,
    dirichlet_epsilon: float,
) -> None:
    legal_indices = node.state.legal_action_indices()
    if not legal_indices:
        node.is_expanded = True
        return
    priors = np.array([float(probs[idx]) for idx in legal_indices], dtype=np.float64)
    total = priors.sum()
    if total <= 1e-12 or not np.isfinite(total):
        priors = np.full(len(legal_indices), 1.0 / len(legal_indices), dtype=np.float64)
    else:
        priors /= total
    if add_dirichlet and dirichlet_epsilon > 0.0 and len(legal_indices) > 1:
        noise = rng.dirichlet(
            np.full(len(legal_indices), dirichlet_alpha, dtype=np.float64)
        )
        priors = (1.0 - dirichlet_epsilon) * priors + dirichlet_epsilon * noise

    codec = node.state.codec
    node.children = [
        _PUCTNode(
            state=node.state.apply_action_index(idx, validate=False),
            parent=node,
            action=codec.decode(idx),
            action_idx=idx,
            prior=float(priors[i]),
        )
        for i, idx in enumerate(legal_indices)
    ]
    node.is_expanded = True


def _backprop_puct(leaf: _PUCTNode, v_p0: float) -> None:
    cur: _PUCTNode | None = leaf
    while cur is not None:
        cur.visits += 1
        if cur.parent is not None:
            mover = cur.parent.state.current_player
            cur.value_sum += v_p0 if mover == 0 else -v_p0
        cur = cur.parent


def generate_self_play_games_batched(
    model: DetourResNet,
    game_config: GameConfig,
    *,
    num_games: int,
    mcts_simulations: int,
    batch_games: int = 8,
    c_puct: float = 1.5,
    dirichlet_alpha: float = 0.3,
    dirichlet_epsilon: float = 0.25,
    temp_threshold_ply: int = 14,
    device: torch.device | None = None,
    seed: int = 42,
    cancel_token: CancelToken | None = None,
) -> tuple[list[tuple[np.ndarray, np.ndarray, np.ndarray, float]], SelfPlayBatchStats]:
    """Generate `num_games` self-play games running `batch_games` concurrently with batched inference."""
    if num_games < 1 or mcts_simulations < 1 or batch_games < 1:
        raise ValueError("Self-play games, simulations, and batch size must be positive.")
    t0 = time.perf_counter()
    dev = device or next(model.parameters()).device
    model.eval()
    rng = np.random.default_rng(seed)

    all_samples: list[tuple[np.ndarray, np.ndarray, np.ndarray, float]] = []
    games_done = 0
    p0_wins = 0
    p1_wins = 0
    draws = 0
    total_plies = 0
    cancelled = False
    action_space = game_config.action_space_size

    remaining_to_launch = num_games

    while remaining_to_launch > 0 and not cancelled:
        if cancel_token is not None and cancel_token.is_cancelled:
            cancelled = True
            break

        k = min(batch_games, remaining_to_launch)
        remaining_to_launch -= k

        states: list[GameState] = [GameState.initial(game_config) for _ in range(k)]
        # Per-game recorded trajectory: list of (planes, policy, mask, active_player)
        trajectories: list[list[tuple[np.ndarray, np.ndarray, np.ndarray, int]]] = [
            [] for _ in range(k)
        ]
        active_ids: list[int] = list(range(k))

        while active_ids:
            if cancel_token is not None and cancel_token.is_cancelled:
                cancelled = True
                break

            # Evaluate all active root states in ONE batched forward pass
            active_states = [states[i] for i in active_ids]
            root_probs_batch, _ = model.predict_batch(active_states, device=dev)
            roots: list[_PUCTNode] = []
            for st, r_probs in zip(active_states, root_probs_batch):
                rnode = _PUCTNode(st)
                _expand_puct_node(
                    rnode,
                    r_probs,
                    rng,
                    add_dirichlet=True,
                    dirichlet_alpha=dirichlet_alpha,
                    dirichlet_epsilon=dirichlet_epsilon,
                )
                roots.append(rnode)

            # Run `mcts_simulations` waves in lockstep across all active games
            for _sim in range(mcts_simulations):
                if cancel_token is not None and cancel_token.is_cancelled:
                    cancelled = True
                    break

                eval_leaves: list[_PUCTNode] = []
                for root in roots:
                    node = root
                    while node.is_expanded and node.children and not node.state.is_terminal:
                        node = node.select_child(c_puct)
                    if node.state.is_terminal:
                        _backprop_puct(node, node.state.terminal_value_for(0))
                    else:
                        eval_leaves.append(node)

                if eval_leaves:
                    leaf_states = [lf.state for lf in eval_leaves]
                    probs_b, vals_b = model.predict_batch(leaf_states, device=dev)
                    for leaf, probs_i, val_i in zip(eval_leaves, probs_b, vals_b):
                        if not leaf.is_expanded:
                            _expand_puct_node(
                                leaf,
                                probs_i,
                                rng,
                                add_dirichlet=False,
                                dirichlet_alpha=dirichlet_alpha,
                                dirichlet_epsilon=0.0,
                            )
                        v_p0 = (
                            float(val_i)
                            if leaf.state.current_player == 0
                            else -float(val_i)
                        )
                        _backprop_puct(leaf, v_p0)

            if cancelled:
                break

            # Select next action per active game and record training targets
            next_active: list[int] = []
            for gid, root in zip(active_ids, roots):
                st = states[gid]
                policy = np.zeros(action_space, dtype=np.float32)
                visits = np.array([ch.visits for ch in root.children], dtype=np.float64)
                total_v = visits.sum()
                if total_v <= 0:
                    probs_sel = np.array([ch.prior for ch in root.children], dtype=np.float64)
                    probs_sel /= max(1e-12, probs_sel.sum())
                else:
                    probs_sel = visits / total_v

                for ch, pr in zip(root.children, probs_sel):
                    policy[ch.action_idx] = float(pr)

                # Record (planes, policy, mask, current_player) before applying move
                trajectories[gid].append(
                    (
                        encode_state(st),
                        policy,
                        encode_legal_mask(st),
                        st.current_player,
                    )
                )

                # Temperature schedule: exploratory sampling early, greedy argmax later
                if st.ply < temp_threshold_ply:
                    chosen_idx = int(rng.choice(len(root.children), p=probs_sel))
                    chosen_child = root.children[chosen_idx]
                else:
                    chosen_child = max(
                        root.children, key=lambda c: (c.visits, c.q_value, c.prior)
                    )

                assert chosen_child.action is not None
                nxt_state = st.apply_action(chosen_child.action, validate=False)
                states[gid] = nxt_state

                if nxt_state.is_terminal:
                    games_done += 1
                    total_plies += nxt_state.ply
                    if nxt_state.outcome is Outcome.WIN_P0:
                        p0_wins += 1
                    elif nxt_state.outcome is Outcome.WIN_P1:
                        p1_wins += 1
                    else:
                        draws += 1
                    # Assign exact terminal values from each recorded state's active player perspective
                    for pl, pol, msk, mover in trajectories[gid]:
                        z = nxt_state.terminal_value_for(mover)
                        all_samples.append((pl, pol, msk, float(z)))
                else:
                    next_active.append(gid)

            active_ids = next_active

    stats = SelfPlayBatchStats(
        games_completed=games_done,
        total_samples=len(all_samples),
        p0_wins=p0_wins,
        p1_wins=p1_wins,
        draws=draws,
        avg_plies=(total_plies / games_done) if games_done > 0 else 0.0,
        elapsed_s=time.perf_counter() - t0,
        cancelled=cancelled,
    )
    return all_samples, stats


def _cpu_self_play_worker(payload: dict[str, Any]) -> dict[str, Any]:
    """Top-level picklable worker for Windows spawn-safe multiprocessing CPU self-play."""
    torch.set_num_threads(1)
    net_cfg = NetworkConfig.from_dict(payload["network_config"])
    game_cfg = GameConfig.from_dict(payload["game_config"])
    model = DetourResNet(net_cfg).to("cpu").eval()
    model.load_state_dict(payload["state_dict"])

    samples, stats = generate_self_play_games_batched(
        model,
        game_cfg,
        num_games=int(payload["num_games"]),
        mcts_simulations=int(payload["mcts_simulations"]),
        batch_games=int(payload["batch_games"]),
        c_puct=float(payload["c_puct"]),
        dirichlet_alpha=float(payload["dirichlet_alpha"]),
        dirichlet_epsilon=float(payload["dirichlet_epsilon"]),
        temp_threshold_ply=int(payload["temp_threshold_ply"]),
        device=torch.device("cpu"),
        seed=int(payload["seed"]),
    )
    return {
        "samples": samples,
        "games_completed": stats.games_completed,
        "p0_wins": stats.p0_wins,
        "p1_wins": stats.p1_wins,
        "draws": stats.draws,
        "total_plies": int(round(stats.avg_plies * stats.games_completed)),
    }


def generate_self_play_games_mp(
    model: DetourResNet,
    game_config: GameConfig,
    *,
    num_games: int,
    num_workers: int,
    mcts_simulations: int,
    c_puct: float = 1.5,
    dirichlet_alpha: float = 0.3,
    dirichlet_epsilon: float = 0.25,
    temp_threshold_ply: int = 14,
    seed: int = 42,
    cancel_token: CancelToken | None = None,
) -> tuple[list[tuple[np.ndarray, np.ndarray, np.ndarray, float]], SelfPlayBatchStats]:
    """Windows spawn-safe multi-worker CPU self-play generator."""
    if num_games < 1 or num_workers < 1 or mcts_simulations < 1:
        raise ValueError("Self-play games, workers, and simulations must be positive.")
    t0 = time.perf_counter()
    workers = max(1, min(num_workers, num_games))
    cpu_state_dict = {k: v.detach().cpu() for k, v in model.state_dict().items()}

    base = num_games // workers
    rem = num_games % workers
    payloads: list[dict[str, Any]] = []
    for w in range(workers):
        g_count = base + (1 if w < rem else 0)
        payloads.append(
            {
                "network_config": model.config.to_dict(),
                "game_config": game_config.to_dict(),
                "state_dict": cpu_state_dict,
                "num_games": g_count,
                "mcts_simulations": mcts_simulations,
                "batch_games": min(4, g_count),
                "c_puct": c_puct,
                "dirichlet_alpha": dirichlet_alpha,
                "dirichlet_epsilon": dirichlet_epsilon,
                "temp_threshold_ply": temp_threshold_ply,
                "seed": seed + w * 10_007,
            }
        )

    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=workers) as pool:
        pending = pool.map_async(_cpu_self_play_worker, payloads)
        while True:
            if cancel_token is not None and cancel_token.is_cancelled:
                pool.terminate()
                return [], SelfPlayBatchStats(
                    games_completed=0, total_samples=0, p0_wins=0, p1_wins=0,
                    draws=0, avg_plies=0.0, elapsed_s=time.perf_counter() - t0,
                    cancelled=True,
                )
            try:
                outputs = pending.get(timeout=0.1)
                break
            except mp.TimeoutError:
                continue

    all_samples: list[tuple[np.ndarray, np.ndarray, np.ndarray, float]] = []
    games_done = 0
    p0_wins = 0
    p1_wins = 0
    draws = 0
    total_plies = 0
    for out in outputs:
        all_samples.extend(out["samples"])
        games_done += out["games_completed"]
        p0_wins += out["p0_wins"]
        p1_wins += out["p1_wins"]
        draws += out["draws"]
        total_plies += out["total_plies"]

    return all_samples, SelfPlayBatchStats(
        games_completed=games_done,
        total_samples=len(all_samples),
        p0_wins=p0_wins,
        p1_wins=p1_wins,
        draws=draws,
        avg_plies=(total_plies / games_done) if games_done > 0 else 0.0,
        elapsed_s=time.perf_counter() - t0,
        cancelled=False,
    )
