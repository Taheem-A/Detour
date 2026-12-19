"""Independent outcome and witness regressions for the pre-training audit."""
from functools import lru_cache
import sqlite3

import pytest

from detour.agents.base import SearchBudget
from detour.agents.v2_minimax import MinimaxAgent
from detour.engine import GameConfig, GameState, ALL_SYMMETRIES, transform_state
from detour.solver import ExactOutcome, ExactSolver, SolvedPositionDB


@lru_cache(maxsize=None)
def oracle(state):
    """Unpruned minimax, preferring fastest wins and slowest losses."""
    if state.is_terminal:
        return int(state.terminal_value_for(state.current_player)), 0, (), ()
    children = []
    for action in state.legal_actions():
        value, distance, _, _ = oracle(state.apply_action(action))
        children.append((-value, 1 + (distance or 0), action))
    value = max(c[0] for c in children)
    wdl = tuple(a for v, _, a in children if v == value)
    distance = (min if value > 0 else max)(d for v, d, _ in children if v == value) if value else None
    dtw = tuple(a for v, d, a in children if v == value and (value == 0 or d == distance))
    return value, distance, wdl, dtw


@pytest.mark.parametrize('symmetry', [True, False])
@pytest.mark.parametrize('sizes', [(3, 4), (4, 3), (3, 5), (5, 3)])
@pytest.mark.parametrize('dtw', [True, False])
def test_cross_board_cache(symmetry, sizes, dtw):
    solver = ExactSolver(use_symmetry=symmetry)
    for n in sizes:
        state = GameState.custom(GameConfig(n, 1, 1), (1, 0), (1, 1), (1, 1), current_player=1)
        result = solver.solve(state, compute_dtw=dtw)
        assert result.outcome.ternary_value == oracle(state)[0]
        assert result.optimal_action in oracle(state)[3 if dtw else 2]
        different = GameState.custom(GameConfig(n, 2, 2, 1), (1, 0), (1, 1), (2, 2), current_player=1)
        assert solver.solve(different, compute_dtw=dtw).outcome.ternary_value == oracle(different)[0]


@pytest.mark.parametrize('order', [(True, False), (False, True)])
def test_dtw_database_objective_consistency(tmp_path, order):
    state = GameState.custom(GameConfig(3, 1, 7), (1, 1), (0, 1), (1, 1), current_player=1, ply=1)
    db = SolvedPositionDB(tmp_path / 'proof.sqlite')
    solver = ExactSolver(database=db)
    for dtw in order:
        result = solver.solve(state, compute_dtw=dtw, find_all_optimal=True)
        assert result.outcome is ExactOutcome.EXACT_LOSS
        if dtw:
            assert result.distance_to_end_plies == 4
        for sym in ALL_SYMMETRIES:
            variant = transform_state(state, sym)
            value, distance, wdl, best = oracle(variant)
            hit = db.lookup(variant)
            assert hit.outcome.ternary_value == value
            assert hit.optimal_action in wdl
            required = db.lookup(variant, require_dtw=True)
            if hit.distance_to_end_plies is not None:
                assert required.optimal_action in best
                assert required.distance_to_end_plies == distance
            else:
                assert required is None
    assert db.lookup(state, require_dtw=True).distance_to_end_plies == 4


def test_legacy_database_not_used(tmp_path):
    path = tmp_path / 'legacy.sqlite'
    with sqlite3.connect(path) as conn:
        conn.execute('CREATE TABLE solved_positions (outcome TEXT)')
        conn.execute("INSERT INTO solved_positions VALUES ('EXACT_WIN')")
    db = SolvedPositionDB(path)
    assert db.count() == 0
    with sqlite3.connect(path) as conn:
        assert conn.execute('SELECT outcome FROM solved_positions').fetchone() == ('EXACT_WIN',)


@pytest.mark.parametrize('config', [GameConfig(2, 1, 5), GameConfig(3, 0, 7), GameConfig(3, 1, 4)])
def test_exhaustive_reachable_outcomes_and_witnesses(config):
    seen = set()
    pending = [GameState.initial(config)]
    while pending:
        state = pending.pop()
        if state in seen:
            continue
        seen.add(state)
        if not state.is_terminal:
            pending.extend(state.apply_action(a) for a in state.legal_actions())
    for symmetry in (True, False):
        reused = ExactSolver(use_symmetry=symmetry)
        for state in sorted(seen, key=lambda s: (s.ply, s.to_json())):
            expected, distance, wdl, dtw = oracle(state)
            for compute_dtw in (False, True):
                result = reused.solve(state, compute_dtw=compute_dtw, find_all_optimal=True)
                assert result.outcome.ternary_value == expected
                fresh = ExactSolver(use_symmetry=symmetry).solve(state, compute_dtw=compute_dtw)
                assert fresh.outcome.ternary_value == expected
                if state.is_terminal:
                    continue
                optimal = dtw if compute_dtw else wdl
                assert result.optimal_action in optimal
                assert fresh.optimal_action in optimal
                if compute_dtw:
                    assert fresh.distance_to_end_plies == distance
                assert set(result.optimal_actions) == set(optimal)
                if compute_dtw:
                    assert result.distance_to_end_plies == distance
                hit = reused.solve(state, compute_dtw=compute_dtw)
                assert hit.optimal_action in optimal
    oracle.cache_clear()


def test_minimax_does_not_label_fail_high_bound_as_exact_candidate():
    state = GameState.custom(GameConfig(3, 1, 4), (1, 1), (0, 1), (1, 1), current_player=1, ply=1)
    agent = MinimaxAgent()
    for _ in range(2):
        decision = agent.select_action(state, SearchBudget(max_depth=3, time_limit_s=10))
        for candidate in decision.candidates:
            if candidate.proof_status.is_proven:
                assert candidate.value == -oracle(state.apply_action(candidate.action))[0]
        if decision.proof_status.is_proven:
            assert decision.value_estimate == oracle(state)[0]
