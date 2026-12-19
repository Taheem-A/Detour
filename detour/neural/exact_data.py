"""Versioned, independently checked finite-horizon synthetic endgame supervision."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from detour.engine import GameConfig, GameState
from detour.engine.types import MOVEMENT_RULESET_VERSION, ACTION_SCHEMA_VERSION, require_movement_v2
from detour.neural.encoding import encode_legal_mask, encode_state
from detour.neural.experiment import position_key
from detour.solver.exact_solver import ExactSolver
from detour.solver.reference_solver import (ReferencePosition, naive_exact_solve,
                                            reference_advance, reference_rules)


def verified_target(state):
    """Require agreement with independent unpruned minimax for every root action."""
    if state.is_terminal or any(state.walls_remaining) or state.remaining_plies > 4:
        raise ValueError("Exact source supports nonterminal zero-inventory positions with at most four plies.")
    result = ExactSolver().solve(state, max_nodes=20000, time_limit_s=None,
                                 find_all_optimal=True, persist_to_db=False)
    if not result.outcome.is_proven or result.budget_exhausted:
        raise ValueError("Exact solver did not complete the proof.")
    reference = ReferencePosition.from_state(state)
    _, _, reference_actions = reference_rules(reference)
    if set(reference_actions) != set(state.legal_actions()):
        raise ValueError("Independent and production legal actions disagree.")
    child_values = {}
    for index in state.legal_action_indices():
        action = state.codec.decode(index)
        successor = state.apply_action_index(index)
        if reference_advance(reference, action, reference_actions[action]) != ReferencePosition.from_state(successor):
            raise ValueError("Independent and production successors disagree.")
        outcome, _ = naive_exact_solve(successor, max_nodes=20000)
        if not outcome.is_proven:
            raise ValueError("Independent solver did not complete the proof.")
        child_values[index] = -outcome.ternary_value
    value = max(child_values.values())
    optimal = {index for index, estimate in child_values.items() if estimate == value}
    if value != result.outcome.ternary_value or optimal != {state.codec.encode(a) for a in result.optimal_actions}:
        raise ValueError("Exact solver and independent oracle disagree.")
    policy = np.zeros(state.config.action_space_size, dtype=np.float32)
    policy[list(optimal)] = 1 / len(optimal)
    return policy, value


def competency_keys(config):
    if config.board_size >= 5:
        from detour.neural.competency import competency_cases
        return {position_key(case.state) for case in competency_cases(config.board_size, symmetries=False)}
    return set()


def generate_exact_dataset(path, config, *, count=128, seed=7301):
    if count < 1:
        raise ValueError("Exact dataset position count must be positive.")
    target = Path(path)
    if target.exists():
        raise FileExistsError(target)
    rng = np.random.default_rng(seed)
    n = config.board_size
    used = competency_keys(config)
    records = []
    for _ in range(count * 100):
        p0 = (int(rng.integers(1, n)), int(rng.integers(n)))
        p1 = (int(rng.integers(n-1)), int(rng.integers(n)))
        if p0 == p1:
            continue
        state = GameState.custom(config, p0, p1, (0, 0), current_player=int(rng.integers(2)),
                                 ply=config.max_plies-int(rng.integers(1, min(config.max_plies, 4)+1)))
        key = position_key(state)
        if key in used or state.is_terminal:
            continue
        policy, value = verified_target(state)
        records.append({"state": state.to_dict(), "policy": policy.tolist(), "value": value})
        used.add(key)
        if len(records) == count:
            break
    if len(records) != count:
        raise ValueError("Could not generate enough independent exact positions.")
    report = {"format": 1, "source": "synthetic_zero_inventory_horizon_le4",
              "movement_ruleset_version": MOVEMENT_RULESET_VERSION, "action_schema_version": ACTION_SCHEMA_VERSION,
              "game_config": config.to_dict(), "seed": seed, "records": records}
    from detour.neural.gauntlet import write_report
    write_report(target, report)
    return report


def load_exact_dataset(path, config):
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    require_movement_v2(report, "exact supervision")
    if report["format"] != 1 or GameConfig.from_dict(report["game_config"]) != config:
        raise ValueError("Incompatible exact source game configuration or format.")
    used, rows = competency_keys(config), []
    for record in report["records"]:
        state = GameState.from_dict(record["state"])
        key = position_key(state)
        if state.config != config or key in used:
            raise ValueError("Duplicate or incompatible exact state.")
        policy, value = verified_target(state)
        if not np.allclose(policy, record["policy"], rtol=0, atol=1e-7) or value != record["value"]:
            raise ValueError("Unverified exact target.")
        rows.append((encode_state(state), policy, encode_legal_mask(state), float(value)))
        used.add(key)
    if not rows:
        raise ValueError("No verified exact states.")
    return rows
