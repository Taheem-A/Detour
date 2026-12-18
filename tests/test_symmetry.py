"""Tests verifying exact D2 dihedral symmetry invariance across states and actions."""

from __future__ import annotations

import random
import pytest

from detour.engine import (
    ALL_SYMMETRIES,
    GameConfig,
    GameState,
    Symmetry,
    action_index_permutation,
    canonical_board_key,
    transform_action,
    transform_state,
)


@pytest.mark.parametrize("board_size", [2, 3, 4, 5, 7])
def test_symmetry_involutions_commutativity_and_canonical_key(board_size: int) -> None:
    cfg = GameConfig(board_size=board_size, walls_per_player=5, max_plies=50)
    rng = random.Random(42 + board_size)

    for _game in range(4):
        state = GameState.initial(cfg)
        for _step in range(15):
            if state.is_terminal:
                break

            base_key, base_sym = canonical_board_key(state, include_horizon=True)
            base_legal = set(state.legal_actions())
            d0 = state.shortest_path_length(0)
            d1 = state.shortest_path_length(1)

            for sym in ALL_SYMMETRIES:
                t_state = transform_state(state, sym)

                # Involution: applying sym twice yields exact original state
                assert transform_state(t_state, sym) == state

                # Canonical key must match for every symmetric equivalent
                t_key, _ = canonical_board_key(t_state, include_horizon=True)
                assert t_key == base_key

                # Shortest paths preserved (swapped when players swap)
                if sym in (Symmetry.IDENTITY, Symmetry.FLIP_H):
                    assert t_state.shortest_path_length(0) == d0
                    assert t_state.shortest_path_length(1) == d1
                else:
                    assert t_state.shortest_path_length(0) == d1
                    assert t_state.shortest_path_length(1) == d0

                # Action legality preserved bijectively
                mapped_legal = {transform_action(a, board_size, sym) for a in base_legal}
                assert set(t_state.legal_actions()) == mapped_legal

                # Permutation index table matches transform_action
                perm = action_index_permutation(board_size, sym)
                for idx in state.legal_action_indices():
                    mapped_idx = perm[idx]
                    assert (
                        state.codec.decode(mapped_idx)
                        == transform_action(state.codec.decode(idx), board_size, sym)
                    )

            # Commutativity of state transition with symmetry
            chosen = rng.choice(state.legal_actions())
            nxt = state.apply_action(chosen)
            for sym in ALL_SYMMETRIES:
                t_state = transform_state(state, sym)
                t_act = transform_action(chosen, board_size, sym)
                t_nxt = t_state.apply_action(t_act)
                assert t_nxt == transform_state(nxt, sym)
                if nxt.is_terminal:
                    assert t_nxt.is_terminal
                    assert (
                        nxt.terminal_value_for(nxt.current_player)
                        == t_nxt.terminal_value_for(t_nxt.current_player)
                    )

            state = nxt
