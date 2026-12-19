"""V4 — AlphaZero-inspired PUCT Neural Monte Carlo Tree Search agent."""

from __future__ import annotations

import math
from pathlib import Path
import time

import numpy as np
import torch

from detour.agents.base import (
    Agent,
    AgentDecision,
    CancelToken,
    CandidateEvaluation,
    ProofStatus,
    SearchBudget,
)
from detour.engine import Action, GameState
from detour.neural.checkpoint import CheckpointMetadata, load_checkpoint
from detour.neural.network import DetourResNet, NetworkConfig, resolve_torch_device


class _PUCTNode:
    """Tree node for PUCT neural MCTS storing statistics from parent's mover perspective."""

    __slots__ = (
        "state",
        "parent",
        "action",
        "action_idx",
        "prior",
        "children",
        "visits",
        "value_sum",
        "virtual_loss",
        "is_expanded",
        "nn_value_cur",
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
        self.virtual_loss: int = 0
        self.is_expanded: bool = False
        self.nn_value_cur: float = 0.0

    @property
    def q_value(self) -> float:
        return self.value_sum / self.visits if self.visits > 0 else 0.0

    def effective_q(self) -> float:
        eff_n = self.visits + self.virtual_loss
        if eff_n <= 0:
            return 0.0
        return (self.value_sum - self.virtual_loss) / eff_n

    def select_child(self, c_puct: float) -> _PUCTNode:
        sqrt_parent = math.sqrt(max(1, self.visits + self.virtual_loss))
        best_child = self.children[0]
        best_score = -1e18
        for child in self.children:
            eff_n = child.visits + child.virtual_loss
            q = child.effective_q()
            u = c_puct * child.prior * sqrt_parent / (1.0 + eff_n)
            score = q + u
            if score > best_score:
                best_score = score
                best_child = child
        return best_child


class NeuralMCTSAgent(Agent):
    """V4 — Neural-guided PUCT MCTS using DetourResNet policy priors and value estimates.

    Clearly identifies untrained weights whenever loaded without completed training steps.
    """

    agent_id = "v4_neural_mcts"
    display_name = "V4 — Neural MCTS (PUCT)"
    tier = "V4"

    def __init__(
        self,
        model: DetourResNet | None = None,
        *,
        board_size: int = 7,
        architecture_preset: str = "compact",
        device: str | torch.device = "auto",
        is_trained: bool = False,
        checkpoint_path: str | Path | None = None,
        c_puct: float = 1.5,
        default_simulations: int = 160,
        default_time_limit_s: float | None = 3.0,
        eval_batch_size: int = 8,
        dirichlet_alpha: float = 0.3,
        dirichlet_epsilon: float = 0.0,
        temperature: float = 0.0,
        seed: int | None = None,
    ) -> None:
        self.device = (
            device
            if isinstance(device, torch.device)
            else resolve_torch_device(device)
        )
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
        self.checkpoint_meta: CheckpointMetadata | None = None

        if model is not None:
            self.model = model.to(self.device).eval()
            self.is_trained = is_trained
        elif self.checkpoint_path is not None:
            loaded_model, meta, _ = load_checkpoint(
                self.checkpoint_path, device=self.device
            )
            self.model = loaded_model
            self.checkpoint_meta = meta
            self.is_trained = meta.is_trained
        else:
            cfg = NetworkConfig.from_preset(architecture_preset, board_size=board_size)
            if seed is None:
                self.model = DetourResNet(cfg).to(self.device).eval()
            else:
                # Initialize reproducibly without mutating the caller's Torch RNG.
                with torch.random.fork_rng(devices=[]):
                    torch.random.default_generator.manual_seed(seed)
                    self.model = DetourResNet(cfg).to(self.device).eval()
            self.is_trained = False

        self.c_puct = c_puct
        self.default_simulations = default_simulations
        self.default_time_limit_s = default_time_limit_s
        self.eval_batch_size = max(1, eval_batch_size)
        self.dirichlet_alpha = dirichlet_alpha
        self.dirichlet_epsilon = dirichlet_epsilon
        self.temperature = temperature
        self._rng = np.random.default_rng(seed)

    @property
    def board_size(self) -> int:
        return self.model.config.board_size

    def _ensure_board_compatible(self, state: GameState) -> None:
        if state.board_size != self.model.config.board_size:
            raise ValueError(
                f"V4 Neural MCTS model expects board_size={self.model.config.board_size}, "
                f"but received state with board_size={state.board_size}. "
                f"Select a matching checkpoint or change board size."
            )

    def _expand_node(
        self, node: _PUCTNode, probs: np.ndarray, add_dirichlet: bool = False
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

        if add_dirichlet and self.dirichlet_epsilon > 0.0 and len(legal_indices) > 1:
            noise = self._rng.dirichlet(
                np.full(len(legal_indices), self.dirichlet_alpha, dtype=np.float64)
            )
            priors = (1.0 - self.dirichlet_epsilon) * priors + self.dirichlet_epsilon * noise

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

    @staticmethod
    def _backpropagate(leaf: _PUCTNode, v_p0: float) -> None:
        cur: _PUCTNode | None = leaf
        while cur is not None:
            cur.visits += 1
            if cur.parent is not None:
                mover = cur.parent.state.current_player
                cur.value_sum += v_p0 if mover == 0 else -v_p0
            cur = cur.parent

    def search_with_policy(
        self,
        state: GameState,
        *,
        budget: SearchBudget | None = None,
        cancel_token: CancelToken | None = None,
        temperature: float | None = None,
        add_dirichlet: bool | None = None,
    ) -> tuple[AgentDecision, np.ndarray]:
        """Run PUCT MCTS and return both AgentDecision and visit-count policy distribution."""
        t0 = time.perf_counter()
        self._ensure_board_compatible(state)
        legal_indices = state.legal_action_indices()
        if not legal_indices:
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
        max_nodes = budget.max_nodes if budget is not None else None
        temp = self.temperature if temperature is None else temperature
        use_noise = (
            (self.dirichlet_epsilon > 0.0) if add_dirichlet is None else add_dirichlet
        )
        action_space = state.config.action_space_size

        # Eager expansion requires a whole legal-action layer. If the ceiling
        # cannot accommodate it, return a legal fallback without expanding.
        if ((max_nodes is not None and max_nodes < 1 + len(legal_indices))
                or (cancel_token is not None and cancel_token.is_cancelled)
                or (deadline is not None and time.perf_counter() >= deadline)):
            policy = np.zeros(action_space, dtype=np.float32)
            policy[list(legal_indices)] = 1 / len(legal_indices)
            return AgentDecision(
                action=state.codec.decode(legal_indices[0]), agent_id=self.agent_id,
                decision_time_s=time.perf_counter() - t0,
                proof_status=ProofStatus.SEARCH_SUPPORTED,
                is_untrained_model=not self.is_trained,
                cancelled=bool(cancel_token and cancel_token.is_cancelled),
                notes="Search stopped before root expansion.",
            ), policy
        # Evaluate and expand root
        root = _PUCTNode(state)
        root_probs, root_nn_val = self.model.predict_single(state, device=self.device)
        root.nn_value_cur = root_nn_val
        self._expand_node(root, root_probs, add_dirichlet=use_noise)
        nodes_created = 1 + len(root.children)

        sims_done = 0
        cancelled = False
        batch_cap = min(self.eval_batch_size, max(1, max_sims))

        node_budget_exhausted = False
        while sims_done < max_sims and not node_budget_exhausted:
            if cancel_token is not None and cancel_token.is_cancelled:
                cancelled = True
                break
            if deadline is not None and time.perf_counter() >= deadline:
                break

            wave_size = min(batch_cap, max_sims - sims_done)
            pending_leaves: list[_PUCTNode] = []
            pending_paths: list[list[_PUCTNode]] = []
            seen_leaf_ids: set[int] = set()

            for _ in range(wave_size):
                node = root
                path: list[_PUCTNode] = [root]
                while node.is_expanded and node.children and not node.state.is_terminal:
                    node = node.select_child(self.c_puct)
                    path.append(node)

                if node.state.is_terminal:
                    v_p0 = node.state.terminal_value_for(0)
                    self._backpropagate(node, v_p0)
                    sims_done += 1
                    continue

                if id(node) in seen_leaf_ids:
                    # Avoid duplicate simultaneous evaluation of the exact same unexpanded leaf
                    break
                seen_leaf_ids.add(id(node))

                # Apply virtual loss along path so remaining wave selections diversify
                for pnode in path:
                    pnode.virtual_loss += 1
                pending_leaves.append(node)
                pending_paths.append(path)

            if pending_leaves:
                leaf_states = [lf.state for lf in pending_leaves]
                probs_batch, vals_batch = self.model.predict_batch(
                    leaf_states, device=self.device
                )
                for leaf, path, probs_i, val_i in zip(
                    pending_leaves, pending_paths, probs_batch, vals_batch
                ):
                    for pnode in path:
                        pnode.virtual_loss -= 1
                    leaf.nn_value_cur = float(val_i)
                    if not leaf.is_expanded:
                        if max_nodes is not None and nodes_created + len(leaf.state.legal_action_indices()) > max_nodes:
                            node_budget_exhausted = True
                        else:
                            self._expand_node(leaf, probs_i, add_dirichlet=False)
                            nodes_created += len(leaf.children)
                    v_p0 = (
                        float(val_i)
                        if leaf.state.current_player == 0
                        else -float(val_i)
                    )
                    self._backpropagate(leaf, v_p0)
                    sims_done += 1

        # Build visit-count distribution strictly over legal actions
        policy = np.zeros(action_space, dtype=np.float32)
        visits_arr = np.array([ch.visits for ch in root.children], dtype=np.float64)
        total_visits = visits_arr.sum()

        if total_visits <= 0:
            # Fallback to masked NN priors if cancelled before 1 simulation
            for ch in root.children:
                policy[ch.action_idx] = float(ch.prior)
            best_child = max(root.children, key=lambda c: c.prior)
        else:
            if temp <= 1e-4:
                # Deterministic argmax visit count (tie-break by Q-value, then prior)
                best_child = max(
                    root.children,
                    key=lambda c: (c.visits, c.q_value, c.prior),
                )
                # Policy training target always reflects proportional visit distribution
                for ch in root.children:
                    policy[ch.action_idx] = float(ch.visits / total_visits)
            else:
                scaled = np.power(visits_arr, 1.0 / temp)
                scaled_sum = scaled.sum()
                if scaled_sum <= 1e-12 or not np.isfinite(scaled_sum):
                    probs_choice = visits_arr / total_visits
                else:
                    probs_choice = scaled / scaled_sum
                for ch in root.children:
                    policy[ch.action_idx] = float(ch.visits / total_visits)
                chosen_i = int(self._rng.choice(len(root.children), p=probs_choice))
                best_child = root.children[chosen_i]

        # Normalize policy target cleanly
        p_sum = float(policy.sum())
        if p_sum > 0:
            policy /= p_sum

        assert best_child.action is not None

        # Extract principal variation following most-visited path
        pv: list[Action] = []
        pv_node: _PUCTNode | None = best_child
        while pv_node is not None and pv_node.action is not None and len(pv) < 12:
            pv.append(pv_node.action)
            if not pv_node.children:
                break
            visited_kids = [c for c in pv_node.children if c.visits > 0]
            if not visited_kids:
                break
            pv_node = max(visited_kids, key=lambda c: (c.visits, c.q_value))

        ranked = sorted(
            root.children,
            key=lambda c: (c.visits, c.q_value, c.prior),
            reverse=True,
        )
        candidates = [
            CandidateEvaluation(
                action=ch.action,
                score=float(policy[ch.action_idx]),
                visits=ch.visits,
                prior_prob=ch.prior,
                value=ch.q_value if ch.visits > 0 else root_nn_val,
                proof_status=ProofStatus.NEURAL_ESTIMATED,
            )
            for ch in ranked[:12]
            if ch.action is not None
        ]

        untrained_flag = not self.is_trained
        status_note = (
            "WARNING: UNTRAINED neural weights (random initialization) — not a strong AI."
            if untrained_flag
            else f"Trained checkpoint ({self.checkpoint_path.name if self.checkpoint_path else 'in-memory'})"
        )

        decision = AgentDecision(
            action=best_child.action,
            agent_id=self.agent_id,
            decision_time_s=time.perf_counter() - t0,
            proof_status=ProofStatus.NEURAL_ESTIMATED,
            value_estimate=(
                best_child.q_value if best_child.visits > 0 else float(root_nn_val)
            ),
            raw_score=float(root_nn_val),
            search_depth=len(pv),
            nodes_explored=nodes_created,
            simulations=sims_done,
            principal_variation=pv,
            candidates=candidates,
            is_untrained_model=untrained_flag,
            cancelled=cancelled,
            notes=f"PUCT MCTS (c={self.c_puct}, sims={sims_done}, dev={self.device.type}). {status_note}",
        )
        return decision, policy

    def select_action(
        self,
        state: GameState,
        budget: SearchBudget | None = None,
        cancel_token: CancelToken | None = None,
    ) -> AgentDecision:
        decision, _ = self.search_with_policy(
            state,
            budget=budget,
            cancel_token=cancel_token,
            temperature=0.0,
            add_dirichlet=False,
        )
        return decision
