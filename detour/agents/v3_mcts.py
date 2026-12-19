"""V3 — Conventional Monte Carlo Tree Search (UCT) with configurable rollouts."""

from __future__ import annotations

import math
import random
import time

from detour.agents.base import (
    Agent,
    AgentDecision,
    CancelToken,
    CandidateEvaluation,
    ProofStatus,
    SearchBudget,
)
from detour.agents.v1_heuristic import HeuristicEvaluator
from detour.engine import Action, ActionType, Direction, GameState, Outcome


class _MCTSNode:
    """Tree node storing value statistics from the perspective of the player who moved into it."""

    __slots__ = (
        "state",
        "parent",
        "action",
        "untried_indices",
        "children",
        "visits",
        "value_sum",
    )

    def __init__(
        self,
        state: GameState,
        parent: _MCTSNode | None = None,
        action: Action | None = None,
    ) -> None:
        self.state = state
        self.parent = parent
        self.action = action
        self.untried_indices: list[int] = list(state.legal_action_indices())
        self.children: list[_MCTSNode] = []
        self.visits: int = 0
        self.value_sum: float = 0.0

    @property
    def q_value(self) -> float:
        return self.value_sum / self.visits if self.visits > 0 else 0.0

    def is_fully_expanded(self) -> bool:
        return len(self.untried_indices) == 0

    def best_uct_child(self, c: float) -> _MCTSNode:
        log_parent = math.log(self.visits) if self.visits > 0 else 0.0
        best_child = self.children[0]
        best_score = -1e18
        for child in self.children:
            if child.visits == 0:
                return child
            score = (child.value_sum / child.visits) + c * math.sqrt(
                log_parent / child.visits
            )
            if score > best_score:
                best_score = score
                best_child = child
        return best_child


class MCTSAgent(Agent):
    """V3 — Conventional UCT Monte Carlo Tree Search.

    Supports three rollout policies:
      - "shortest_path": epsilon-greedy guided race + occasional tactical walls (default)
      - "random": pure uniform random rollouts
      - "heuristic": short guided rollout followed by V1 heuristic leaf evaluation
    """

    agent_id = "v3_mcts"
    display_name = "V3 — MCTS (UCT)"
    tier = "V3"

    def __init__(
        self,
        *,
        exploration_c: float = 1.41421356,
        default_simulations: int = 400,
        default_time_limit_s: float | None = 2.0,
        rollout_policy: str = "shortest_path",
        rollout_epsilon: float = 0.25,
        rollout_max_steps: int = 80,
        seed: int | None = None,
    ) -> None:
        if rollout_policy not in ("random", "shortest_path", "heuristic"):
            raise ValueError(f"Unsupported rollout_policy: {rollout_policy!r}")
        self.exploration_c = exploration_c
        self.default_simulations = default_simulations
        self.default_time_limit_s = default_time_limit_s
        self.rollout_policy = rollout_policy
        self.rollout_epsilon = rollout_epsilon
        self.rollout_max_steps = rollout_max_steps
        self._rng = random.Random(seed)
        self._evaluator = HeuristicEvaluator()

    def _rollout_action(self, state: GameState) -> Action:
        if self.rollout_policy == "random":
            legal = state.legal_actions()
            return self._rng.choice(legal)

        # Epsilon-greedy shortest-path guided action
        if self._rng.random() >= self.rollout_epsilon:
            p = state.current_player
            path = state.shortest_path(p, respect_opponent=True)
            if path is None:
                path = state.shortest_path(p, respect_opponent=False)
            if path is not None and len(path) >= 2:
                dr = path[1][0] - path[0][0]
                dc = path[1][1] - path[0][1]
                dir_map = {
                    (-1, 0): Direction.UP,
                    (1, 0): Direction.DOWN,
                    (0, -1): Direction.LEFT,
                    (0, 1): Direction.RIGHT,
                }
                cand = Action.move(dir_map[(dr, dc)])
                if state.is_legal_action(cand):
                    return cand

        # Exploration step: occasionally place a wall on opponent's shortest path
        p = state.current_player
        opp = 1 - p
        if state.walls_remaining[p] > 0 and self._rng.random() < 0.35:
            opp_path = state.shortest_path(opp)
            if opp_path is not None and len(opp_path) >= 2:
                # Try first 1-3 edges on opponent's path
                limit = min(len(opp_path) - 1, 3)
                k = self._rng.randrange(limit)
                r1, c1 = opp_path[k]
                r2, c2 = opp_path[k + 1]
                if r2 == r1 + 1:
                    wall = Action.wall_h(r1, c1)
                elif r2 == r1 - 1:
                    wall = Action.wall_h(r2, c2)
                elif c2 == c1 + 1:
                    wall = Action.wall_v(r1, c1)
                else:
                    wall = Action.wall_v(r2, c2)
                if state.is_legal_action(wall):
                    return wall

        # Fallback: prefer legal pawn moves before random walls
        pawn_moves = state.legal_pawn_moves(p)
        if pawn_moves and self._rng.random() < 0.7:
            return self._rng.choice(pawn_moves)
        legal = state.legal_actions()
        return self._rng.choice(legal)

    def _simulate_value_for_p0(self, state: GameState) -> float:
        """Simulate from `state` and return outcome/value in [-1, +1] from Player 0's perspective."""
        cur = state
        steps = 0
        cap = 14 if self.rollout_policy == "heuristic" else self.rollout_max_steps

        while not cur.is_terminal and steps < cap:
            act = self._rollout_action(cur)
            cur = cur.apply_action(act, validate=False)
            steps += 1

        if cur.is_terminal:
            return cur.terminal_value_for(0)

        # Non-terminal rollout cap reached: evaluate smoothly from P0's perspective
        raw = self._evaluator.evaluate_fast(cur, perspective_player=0)
        return self._evaluator.score_to_value(raw)

    def select_action(
        self,
        state: GameState,
        budget: SearchBudget | None = None,
        cancel_token: CancelToken | None = None,
    ) -> AgentDecision:
        t0 = time.perf_counter()
        legal = state.legal_actions()
        if not legal:
            raise ValueError("Cannot select action in terminal state.")

        max_sims = (
            budget.max_simulations
            if budget is not None and budget.max_simulations is not None
            else self.default_simulations
        )
        time_limit = (
            budget.time_limit_s
            if budget is not None and budget.time_limit_s is not None
            else self.default_time_limit_s
        )
        deadline = (t0 + time_limit) if time_limit is not None else None

        # Immediate 1-ply forced win check (guarantees tactical crispness)
        me = state.current_player
        max_nodes = budget.max_nodes if budget is not None else None
        tactical_checks = 0
        for act in legal:
            if (cancel_token is not None and cancel_token.is_cancelled) or (deadline is not None and time.perf_counter() >= deadline) or (max_nodes is not None and tactical_checks >= max_nodes):
                break
            tactical_checks += 1
            nxt = state.apply_action(act, validate=False)
            if nxt.is_terminal and nxt.winner == me:
                dt = time.perf_counter() - t0
                return AgentDecision(
                    action=act,
                    agent_id=self.agent_id,
                    decision_time_s=dt,
                    proof_status=ProofStatus.PROVEN_WIN,
                    value_estimate=1.0,
                    nodes_explored=tactical_checks,
                    simulations=0,
                    principal_variation=[act],
                    candidates=[
                        CandidateEvaluation(
                            action=act,
                            score=1.0,
                            visits=1,
                            value=1.0,
                            proof_status=ProofStatus.PROVEN_WIN,
                        )
                    ],
                    notes="Immediate 1-ply winning move detected.",
                )

        root = _MCTSNode(state)
        self._rng.shuffle(root.untried_indices)
        nodes_created = tactical_checks
        sims_done = 0
        cancelled = False

        while sims_done < max_sims:
            if cancel_token is not None and cancel_token.is_cancelled:
                cancelled = True
                break
            if deadline is not None and time.perf_counter() >= deadline:
                break
            if max_nodes is not None and nodes_created >= max_nodes:
                break

            node = root

            # 1. Selection
            while not node.state.is_terminal and node.is_fully_expanded() and node.children:
                node = node.best_uct_child(self.exploration_c)

            # 2. Expansion
            if not node.state.is_terminal and node.untried_indices:
                idx = node.untried_indices.pop()
                action = node.state.codec.decode(idx)
                child_state = node.state.apply_action(action, validate=False)
                child = _MCTSNode(child_state, parent=node, action=action)
                if child.untried_indices:
                    self._rng.shuffle(child.untried_indices)
                node.children.append(child)
                nodes_created += 1
                node = child

            # 3. Simulation (returns value from P0's perspective)
            v_p0 = self._simulate_value_for_p0(node.state)

            # 4. Backpropagation (exact alternating perspective per parent's mover)
            cur: _MCTSNode | None = node
            while cur is not None:
                cur.visits += 1
                if cur.parent is not None:
                    mover = cur.parent.state.current_player
                    cur.value_sum += v_p0 if mover == 0 else -v_p0
                cur = cur.parent

            sims_done += 1

        if not root.children:
            # Cancelled before even 1 expansion
            chosen = legal[0]
            return AgentDecision(
                action=chosen,
                agent_id=self.agent_id,
                decision_time_s=time.perf_counter() - t0,
                proof_status=ProofStatus.SEARCH_SUPPORTED,
                value_estimate=0.0,
                nodes_explored=nodes_created,
                simulations=sims_done,
                principal_variation=[chosen],
                cancelled=cancelled,
                notes="Search stopped before completing expansion.",
            )

        # Rank children by visit count (robust child), tie-break by Q-value
        ranked = sorted(
            root.children,
            key=lambda ch: (ch.visits, ch.q_value),
            reverse=True,
        )
        best_child = ranked[0]
        assert best_child.action is not None

        # Extract principal variation following most-visited children
        pv: list[Action] = []
        pv_node = best_child
        while pv_node is not None and pv_node.action is not None and len(pv) < 12:
            pv.append(pv_node.action)
            if not pv_node.children:
                break
            pv_node = max(pv_node.children, key=lambda c: (c.visits, c.q_value))

        total_root_visits = max(1, sum(c.visits for c in root.children))
        candidates = [
            CandidateEvaluation(
                action=ch.action,
                score=ch.visits / total_root_visits,
                visits=ch.visits,
                prior_prob=ch.visits / total_root_visits,
                value=ch.q_value,
                proof_status=ProofStatus.SEARCH_SUPPORTED,
            )
            for ch in ranked[:12]
            if ch.action is not None
        ]

        dt = time.perf_counter() - t0
        return AgentDecision(
            action=best_child.action,
            agent_id=self.agent_id,
            decision_time_s=dt,
            proof_status=ProofStatus.SEARCH_SUPPORTED,
            value_estimate=best_child.q_value,
            raw_score=best_child.q_value,
            search_depth=len(pv),
            nodes_explored=nodes_created,
            simulations=sims_done,
            principal_variation=pv,
            candidates=candidates,
            cancelled=cancelled,
            notes=(
                f"UCT MCTS (c={self.exploration_c:.2f}, rollout={self.rollout_policy}, "
                f"sims={sims_done})"
            ),
        )
