# Detour — Mathematical Foundations

## 1. Grid Graph & Bitboard BFS

Detour is played on a planar $N \times N$ grid graph $G_0 = (V, E_0)$ with $|V| = N^2$ vertices and $|E_0| = 2N(N-1)$ undirected interior edges partitioned into:

- **Horizontal walls** $E_H$: $(N-1)N$ vertical-movement edges connecting $(r, c) \leftrightarrow (r+1, c)$.
- **Vertical walls** $E_V$: $N(N-1)$ horizontal-movement edges connecting $(r, c) \leftrightarrow (r, c+1)$.

Each cell $(r, c)$ maps to bit $i = r N + c$ in an $N^2$-bit integer. With cell-aligned open-edge masks:

$$H_{\text{open}} = \neg h_{\text{walls}} \land M_{\text{not\_bottom}}, \qquad V_{\text{open}} = \neg v_{\text{cell\_walls}} \land M_{\text{not\_right}}$$

one full Breadth-First Search frontier expansion across the entire board requires 6 integer bit operations:

$$F_{k+1} = \Big(((F_k \land H_{\text{open}}) \ll N) \lor ((F_k \gg N) \land H_{\text{open}}) \lor ((F_k \land V_{\text{open}}) \ll 1) \lor ((F_k \gg 1) \land V_{\text{open}})\Big) \land \neg V_k$$

Bit masking with $M_{\text{not\_right}}$ guarantees zero horizontal row wrap-around during left/right shifts.

---

## 2. Exact Shortest-Path Edge Filtering Theorem

Let $G = (V, E)$ be the current unblocked grid graph, and let $P_0 \subseteq E$ and $P_1 \subseteq E$ be any valid structural paths from P0 to `row = 0` and P1 to `row = N - 1`, respectively.

**Theorem:** For any unoccupied edge $e \in E$:
1. If $e \notin P_0$, then P0 remains connected to `row = 0` in $G \setminus \{e\}$.
2. If $e \notin P_1$, then P1 remains connected to `row = N - 1` in $G \setminus \{e\}$.

**Proof:** Since $P_0 \subseteq E \setminus \{e\}$, the path $P_0$ remains completely intact in $G \setminus \{e\}$; identically for $P_1$.

Therefore, legal wall generation executes bitboard connectivity BFS **only** for candidate walls $e \in P_0 \cup P_1$ (~6–12 edges on a $7 \times 7$ board instead of all 84), yielding provably identical legality to exhaustive BFS with ~7–10x speedup.

---

## 3. Movement-v2 tactical transitions and horizon bounds

Every ordinary step traverses one structural edge. A straight jump or conditional diagonal corresponds to two consecutive open structural edges through the opponent, but consumes one player turn. Consequently, if the structural goal distance is D, at least ceil(D / 2) movement turns are needed, even with future opponent decisions and wall placements (walls only remove edges). This is an optimistic lower bound, independent of stationary-opponent tactical BFS. A no-wall horizon draw is sound when both players cannot arrive within their remaining turns using ceil(row distance / 2), because every vertex has at least two neighbours and a single opponent cannot remove all ordinary moves. With walls or available wall placements, the solver does not use that draw shortcut.

Tactical BFS computes movement turns on a fixed-wall graph with a stationary opponent. It is a heuristic estimate for an alternating game. Structural distance, tactical distance and proven WDL/DTW are distinct quantities.

## 3.1 Graph-Theoretic Vulnerability & Bottlenecks

In V1 (`detour/agents/v1_heuristic.py`), for each edge $e$ on a player's shortest path of length $D$:
- Let $D'(e)$ be the shortest path length in $G \setminus \{e\}$ (or $\infty$ if $e$ is a graph bridge disconnecting the player from their goal row).
- Edges with $D'(e) = \infty$ (structural bridges) or $D'(e) - D \ge 2$ (tight funnel chokepoints) are counted as **bottlenecks**, while **path redundancy** is inversely proportional to mean detour $\frac{1}{|P|}\sum_{e \in P} (D'(e) - D)$.

---

## 4. Exact Dihedral Symmetry Group ($D_2$)

Detour's rules are invariant under the Klein four-group $D_2 = \{I, \sigma_H, \sigma_V, \sigma_{180}\}$ where every element is an involution ($\sigma^2 = I$):

- $\sigma_H$: $(r, c) \mapsto (r, N-1-c)$, players fixed.
- $\sigma_V$: $(r, c) \mapsto (N-1-r, c)$, players swapped ($P_0 \leftrightarrow P_1$).
- $\sigma_{180} = \sigma_H \circ \sigma_V$: $(r, c) \mapsto (N-1-r, N-1-c)$, players swapped.

Every $\sigma \in D_2$ induces a bijection on states, legal actions, input feature tensors `(12, N, N)`, and policy vectors `A`, while preserving remaining turn horizon and exact game-theoretic value from the active player's perspective. This provides:
- **4x exact data augmentation** in the RL replay buffer.
- **Up to 4x state-space reduction** in `ExactSolver` and `SolvedPositionDB`.

---

## 5. Exact Game-Theoretic Value & Horizon Dependence

Detour is a finite, deterministic, perfect-information, two-player zero-sum game bounded by `max_plies`. By Zermelo's theorem, every position $(B, h)$ (board configuration $B$ with remaining horizon $h = \text{max\_plies} - \text{ply}$) has an exact value $V^*(B, h) \in \{-1, 0, +1\}$ under optimal play.

Crucially, $V^*(B, h_1)$ and $V^*(B, h_2)$ can differ for identical board geometry $B$ whenever $h_1 \ne h_2$ (e.g. a player may win with $h = 5$ but be held to a draw with $h = 2$). Accordingly, `remaining_plies` is encoded explicitly in:
- `GameState.zobrist_full_hash` and `GameState.__eq__`
- V2 Minimax transposition keys
- Neural input channel 9 (`remaining_plies / max_plies`)
- `ExactSolver` memoization and `SolvedPositionDB` primary keys

---

## 6. Neural RL Objectives & Tournament Statistics

- **RL Loss:** Given self-play MCTS visit target $\pi$ (zeroed on illegal actions) and terminal outcome $z \in \{-1, 0, +1\}$ from the active player's perspective:
  $$\mathcal{L}(\theta) = -\sum_{a \in \mathcal{A}_{\text{legal}}} \pi_a \log \text{softmax}_{\text{legal}}(f_\theta^{\text{pol}}(s))_a + \lambda_v \big(v_\theta(s) - z\big)^2 + \lambda_{\text{wd}} \|\theta\|_2^2$$
- **Wilson 95% Confidence Interval:** For score $s = W + 0.5 D$ over $n$ games ($\hat{p} = s/n$, $z = 1.96$):
  $$\frac{\hat{p} + \frac{z^2}{2n} \pm z\sqrt{\frac{\hat{p}(1-\hat{p})}{n} + \frac{z^2}{4n^2}}}{1 + \frac{z^2}{n}}$$
- **Relative Elo (Regularized Bradley-Terry MLE):** Estimates latent strengths $\gamma_i > 0$ via iterative minorization-maximization with a weak symmetric draw prior (`0.5` games per active pair) so 100% sweeps remain finite, mapping $\text{Elo}_i = 400 \log_{10}(\gamma_i) + C$.
