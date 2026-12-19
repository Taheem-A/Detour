"""Shared PUCT statistics, expansion and exact one-move tactical checks."""

from __future__ import annotations

import math
import numpy as np

from detour.engine import Action, GameState
from detour.engine.types import MOVE_ACTION_COUNT


class PUCTNode:
    """Edge values always use the parent (mover) perspective."""

    __slots__ = ("_state", "parent", "action", "action_idx", "prior", "children",
                 "visits", "value_sum", "virtual_loss", "is_expanded", "nn_value_cur")

    def __init__(self, state: GameState | None, parent=None, action: Action | None = None,
                 action_idx=-1, prior=1.0):
        self._state = state
        self.parent = parent
        self.action = action
        self.action_idx = action_idx
        self.prior = prior
        self.children = []
        self.visits = 0
        self.value_sum = 0.0
        self.virtual_loss = 0
        self.is_expanded = False
        self.nn_value_cur = 0.0

    @property
    def state(self):
        # Allocate a successor only when search actually visits its edge.
        # The legal-action layer and node-budget accounting remain unchanged.
        if self._state is None:
            self._state = self.parent.state.apply_action_index(self.action_idx, validate=False)
        return self._state

    @property
    def q_value(self):
        return self.value_sum / self.visits if self.visits else 0.0

    def effective_q(self):
        visits = self.visits + self.virtual_loss
        return (self.value_sum - self.virtual_loss) / visits if visits else 0.0

    def select_child(self, c_puct):
        sqrt_parent = math.sqrt(max(1, self.visits + self.virtual_loss))
        return max(self.children, key=lambda child: child.effective_q() +
                   c_puct * child.prior * sqrt_parent / (1.0 + child.visits + child.virtual_loss))


def winning_moves(state: GameState, player: int | None = None) -> tuple[int, ...]:
    """Exact immediate goal arrivals, including jumps and diagonals."""
    if state.is_terminal:
        return ()
    player = state.current_player if player is None else player
    goal = state.config.goal_row(player)
    return tuple(state.codec.encode(action)
                 for action, landing in state.movement_destinations(player).items()
                 if landing[0] == goal)


def immediate_wins(state: GameState, legal: tuple[int, ...] | None = None) -> tuple[int, ...]:
    """Root-level exact terminal wins, including a no-legal-action victory."""
    goal_arrivals = winning_moves(state)
    if goal_arrivals:
        return goal_arrivals
    indices = state.legal_action_indices() if legal is None else legal
    return tuple(index for index in indices
                 if state.apply_action_index(index, validate=False).winner == state.current_player)


def tactical_indices(state: GameState, legal: tuple[int, ...], *, defend=False):
    """Restrict to immediate wins or exclude provable next-turn defeats when avoidable.

    This is an exact local test, not a preference for either action type.
    """
    wins = winning_moves(state)
    if wins:
        return wins
    opponent = 1 - state.current_player
    distance = abs(state.positions[opponent][0] - state.config.goal_row(opponent))
    if not defend or distance > 2:
        return legal
    safe = []
    for index in legal:
        successor = state.apply_action_index(index, validate=False)
        if successor.is_terminal:
            if successor.terminal_value_for(state.current_player) >= 0:
                safe.append(index)
        elif not winning_moves(successor):
            safe.append(index)
    return tuple(safe) or legal


def root_noise(legal, rng, alpha, mode):
    if mode == "uniform_actions":
        return rng.dirichlet(np.full(len(legal), alpha, dtype=np.float64))
    if mode != "action_type":
        raise ValueError("Unknown root-noise mode.")
    moves = np.asarray(legal) < MOVE_ACTION_COUNT
    if moves.all() or not moves.any():
        return rng.dirichlet(np.full(len(legal), alpha, dtype=np.float64))
    noise = np.empty(len(legal), dtype=np.float64)
    # Exploration mass is split by category; the policy and Q still choose
    # the action. This prevents the many wall indices from consuming all noise.
    for group in (moves, ~moves):
        noise[group] = 0.5 * rng.dirichlet(np.full(int(group.sum()), alpha, dtype=np.float64))
    return noise


def expand(node, probs, rng, *, add_dirichlet=False, dirichlet_alpha=0.3,
           dirichlet_epsilon=0.0, tactical=False, defend=False,
           noise_mode="uniform_actions", forced_indices=()):
    legal = forced_indices or node.state.legal_action_indices()
    if tactical and not forced_indices:
        legal = tactical_indices(node.state, legal, defend=defend)
    if not legal:
        node.is_expanded = True
        return
    priors = np.asarray(probs[list(legal)], dtype=np.float64)
    total = priors.sum()
    if total <= 1e-12 or not np.isfinite(total):
        priors = np.full(len(legal), 1.0 / len(legal), dtype=np.float64)
    else:
        priors /= total
    if add_dirichlet and dirichlet_epsilon > 0 and len(legal) > 1:
        noise = root_noise(legal, rng, dirichlet_alpha, noise_mode)
        priors = (1 - dirichlet_epsilon) * priors + dirichlet_epsilon * noise
    node.children = [
        PUCTNode(None, node,
                 node.state.codec.decode(index), index, float(prior))
        for index, prior in zip(legal, priors)
    ]
    node.is_expanded = True


def backpropagate(leaf, value_p0):
    while leaf is not None:
        leaf.visits += 1
        if leaf.parent is not None:
            mover = leaf.parent.state.current_player
            leaf.value_sum += value_p0 if mover == 0 else -value_p0
        leaf = leaf.parent


def value_for_p0(state, value_current):
    return value_current if state.current_player == 0 else -value_current


def visit_policy(root):
    """Raw visit-count learning targets, independent of move temperature."""
    visits = np.asarray([child.visits for child in root.children], dtype=np.float64)
    total = visits.sum()
    if total:
        return visits / total
    priors = np.asarray([child.prior for child in root.children], dtype=np.float64)
    return priors / priors.sum()


def greedy_child(root):
    return max(root.children, key=lambda child: (child.visits, child.q_value, child.prior))
