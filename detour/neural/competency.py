"""Curated tactical positions with exact local or explicitly heuristic expectations."""

from __future__ import annotations

from dataclasses import dataclass

from detour.agents.base import SearchBudget
from detour.agents.v4_neural_mcts import NeuralMCTSAgent
from detour.engine import ALL_SYMMETRIES, Action, Direction, GameConfig, GameState, transform_action_index, transform_state
from detour.engine.types import MOVE_ACTION_COUNT
from detour.neural.puct import winning_moves
from detour.solver.exact_solver import ExactSolver


@dataclass(frozen=True)
class CompetencyCase:
    name: str
    state: GameState
    expected: tuple[int, ...]
    basis: str
    explanation: str
    expected_value: int | None = None


def _indices(state, *actions):
    return tuple(state.codec.encode(action) for action in actions)


def competency_cases(board_size=7, *, symmetries=True):
    if board_size < 5:
        raise ValueError("The curated suite requires board_size >= 5.")
    n = board_size
    m = n // 2
    cfg = GameConfig(n, 8, 200)
    win = GameState.custom(cfg, (1, m), (n - 2, 0), (4, 4), ply=15)
    jump = GameState.custom(cfg, (2, m), (1, m), (4, 4), ply=15)
    diagonal = GameState.custom(cfg, (1, m), (0, m), (4, 4),
                                v_walls=1 << (m - 1), ply=15)
    defense = GameState.custom(cfg, (n - 3, m), (n - 2, 0), (3, 3), ply=198)
    imminent = GameState.custom(cfg, (n - 2, m), (n - 2, 0), (0, 0), ply=198)
    opening = GameState.initial(cfg)
    conserve = GameState.custom(cfg, (2, m), (1, 0), (4, 1), ply=16)
    # Narrow corridor: up is the only currently legal pawn action.
    row = n - 3
    corridor = GameState.custom(
        cfg, (row, m), (0, 0), (0, 0), ply=20,
        h_walls=1 << (row * n + m),
        v_walls=(1 << (row * (n - 1) + m - 1)) | (1 << (row * (n - 1) + m)))
    race = GameState.custom(cfg, (2, m), (1, 0), (0, 0), ply=196)
    self_block = GameState.custom(cfg, (2, m), (0, 0), (1, 0), ply=197)
    # A wall immediately below the opponent can prevent a direct finish.
    # Use a 2-ply horizon for a mathematically checkable win/draw/loss distinction.
    solver = ExactSolver()
    defense_result = solver.solve(defense, max_nodes=10000, time_limit_s=None,
                                  find_all_optimal=True, persist_to_db=False)
    race_result = solver.solve(race, max_nodes=10000, time_limit_s=None,
                               compute_dtw=True, find_all_optimal=True, persist_to_db=False)
    imminent_result = solver.solve(imminent, max_nodes=10000, time_limit_s=None,
                                   find_all_optimal=True, persist_to_db=False)
    self_block_result = solver.solve(self_block, max_nodes=20000, time_limit_s=None,
                                      compute_dtw=True, find_all_optimal=True, persist_to_db=False)
    if not all(r.outcome.is_proven for r in (defense_result, race_result, imminent_result, self_block_result)):
        raise RuntimeError("Competency ground truth could not be proved.")
    cases = [
        CompetencyCase("immediate_win", win, winning_moves(win), "exact 1 ply",
                       "Reach the goal now regardless of wall inventory.", 1),
        CompetencyCase("straight_jump", jump, winning_moves(jump), "exact 1 ply",
                       "The forward cardinal action jumps two squares to victory.", 1),
        CompetencyCase("conditional_diagonal", diagonal, winning_moves(diagonal), "exact 1 ply",
                       "The straight jump is obstructed; only the open diagonal wins.", 1),
        CompetencyCase("mandatory_defense", defense,
                       _indices(defense, *defense_result.optimal_actions), "exact solver, 2 plies",
                       "Prevent the opponent's goal and secure the draw; irrelevant walls lose.",
                       defense_result.outcome.ternary_value),
        CompetencyCase("imminent_defeat", imminent, (), "exact solver, 2 plies",
                       "No remaining wall can prevent the opponent's forced immediate win; grade raw value sign.",
                       imminent_result.outcome.ternary_value),
        CompetencyCase("opening_progress", opening, _indices(opening, Action.move(Direction.UP)),
                       "heuristic", "An unobstructed direct advance improves the race."),
        CompetencyCase("wall_conservation", conserve, _indices(conserve, Action.move(Direction.UP)),
                       "heuristic", "Advance on a short unobstructed route with a race advantage; retain walls."),
        CompetencyCase("narrow_corridor", corridor, corridor.legal_action_indices(), "exact legality",
                       "The only legal move follows the open structural path."),
        CompetencyCase("avoid_self_blocking_wall", self_block, _indices(self_block, *self_block_result.optimal_actions),
                       "exact solver with distance-to-win, 3 plies",
                       "A direct advance wins before the horizon; blocking one's route or spending tempo on a wall can lose the win.",
                       self_block_result.outcome.ternary_value),
        CompetencyCase("wall_free_race", race, _indices(race, *race_result.optimal_actions),
                       "exact solver with distance-to-win, 4 plies",
                       "Realize a path-length and tempo advantage without walls.", race_result.outcome.ternary_value),
    ]
    if not symmetries:
        return cases
    return [CompetencyCase(f"{case.name}/{sym.name}", transform_state(case.state, sym),
                           tuple(transform_action_index(i, n, sym) for i in case.expected),
                           case.basis, case.explanation, case.expected_value)
            for case in cases for sym in ALL_SYMMETRIES]


def evaluate_competency(agent: NeuralMCTSAgent, *, simulations=48, symmetries=True):
    records = []
    for case in competency_cases(agent.board_size, symmetries=symmetries):
        state = case.state
        probs, value = agent.model.predict_single(state, device=agent.device)
        decision, search_policy = agent.search_with_policy(state, budget=SearchBudget(max_simulations=simulations),
                                                           add_dirichlet=False, temperature=0)
        legal = state.legal_action_indices()
        selected = state.codec.encode(decision.action)
        raw_choice = max(legal, key=lambda index: probs[index])
        expected = case.expected
        action_pass = selected in expected if expected else None
        value_pass = None
        if case.expected_value is not None:
            # Draw value is continuous, so use a stated tolerance. Wins/losses test sign.
            value_pass = abs(value) <= 0.25 if case.expected_value == 0 else value * case.expected_value > 0
        records.append({
            "case": case.name, "basis": case.basis, "explanation": case.explanation,
            "state": state.to_dict(), "legal_actions": len(legal),
            "legal_movements": sum(i < MOVE_ACTION_COUNT for i in legal),
            "expected": [state.codec.decode(i).to_notation() for i in expected],
            "selected": decision.action.to_notation(), "raw_choice": state.codec.decode(raw_choice).to_notation(),
            "action_pass": action_pass, "raw_action_pass": raw_choice in expected if expected else None,
            "value": value, "expected_value": case.expected_value, "value_pass": value_pass,
            "move_prior_mass": float(probs[:MOVE_ACTION_COUNT].sum()),
            "move_search_mass": float(search_policy[:MOVE_ACTION_COUNT].sum()),
            "expected_prior_mass": float(probs[list(expected)].sum()),
            "expected_search_mass": float(search_policy[list(expected)].sum()),
            "policy": {state.codec.decode(i).to_notation(): float(probs[i]) for i in legal},
            "search_policy": {state.codec.decode(i).to_notation(): float(search_policy[i]) for i in legal},
            "decision": decision.to_dict(),
        })
    eligible = [r for r in records if r["action_pass"] is not None]
    values = [r for r in records if r["value_pass"] is not None]
    return {"simulations": simulations, "symmetries": symmetries,
            "action_passed": sum(r["action_pass"] for r in eligible), "action_total": len(eligible),
            "raw_action_passed": sum(r["raw_action_pass"] for r in eligible),
            "value_passed": sum(r["value_pass"] for r in values), "value_total": len(values),
            "records": records}
