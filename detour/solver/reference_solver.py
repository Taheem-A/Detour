"""Independent naive brute-force minimax solver for cross-validating ExactSolver on tiny boards."""

from __future__ import annotations

from detour.engine import GameState, Outcome
from detour.solver.exact_solver import ExactOutcome


def naive_exact_solve(state: GameState, *, max_nodes: int = 200_000) -> tuple[ExactOutcome, int]:
    """Completely independent unpruned, uncached brute-force reference solver.

    Used strictly for mathematical cross-validation on tiny configurations (e.g. 2x2, 3x3).
    Returns (ExactOutcome, nodes_visited).
    """
    nodes = 0

    def dfs(cur: GameState) -> int | None:
        nonlocal nodes
        nodes += 1
        if nodes > max_nodes:
            return None
        if cur.is_terminal:
            if cur.outcome is Outcome.DRAW:
                return 0
            return 1 if cur.winner == cur.current_player else -1

        best = -2
        for act in cur.legal_actions():
            nxt = cur.apply_action(act, validate=False)
            cval = dfs(nxt)
            if cval is None:
                return None
            val = -cval
            if val > best:
                best = val
        return best

    val = dfs(state)
    if val is None:
        return ExactOutcome.UNKNOWN, nodes
    if val > 0:
        return ExactOutcome.EXACT_WIN, nodes
    if val < 0:
        return ExactOutcome.EXACT_LOSS, nodes
    return ExactOutcome.EXACT_DRAW, nodes
