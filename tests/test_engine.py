"""Exhaustive tests for the authoritative Detour core game engine."""

from __future__ import annotations

from collections import deque
from pathlib import Path
import random
import subprocess
import sys

import pytest

from detour.engine import (
    Action,
    ActionType,
    Direction,
    GameConfig,
    GameState,
    Outcome,
    ReplayRecord,
    TerminalReason,
    get_action_codec,
)


def _naive_bfs_distance(state: GameState, player: int) -> int | None:
    """Independent reference BFS using explicit adjacency checks (no bitboards)."""
    n = state.board_size
    start = state.positions[player]
    goal_row = state.config.goal_row(player)
    if start[0] == goal_row:
        return 0
    visited = {start}
    q: deque[tuple[int, int, int]] = deque([(start[0], start[1], 0)])
    while q:
        r, c, d = q.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < n and 0 <= nc < n and (nr, nc) not in visited:
                if not state.is_edge_blocked(r, c, nr, nc):
                    if nr == goal_row:
                        return d + 1
                    visited.add((nr, nc))
                    q.append((nr, nc, d + 1))
    return None


def _naive_legal_wall_actions(state: GameState) -> set[Action]:
    """Independent reference legality check running naive BFS for every empty wall."""
    if state.is_terminal or state.walls_remaining[state.current_player] <= 0:
        return set()
    n = state.board_size
    legal: set[Action] = set()
    for r in range(n - 1):
        for c in range(n):
            if not state.has_h_wall(r, c):
                cand = GameState(
                    config=state.config,
                    positions=state.positions,
                    walls_remaining=state.walls_remaining,
                    h_walls=state.h_walls | (1 << (r * n + c)),
                    v_walls=state.v_walls,
                    current_player=state.current_player,
                    ply=state.ply,
                )
                if _naive_bfs_distance(cand, 0) is not None and _naive_bfs_distance(cand, 1) is not None:
                    legal.add(Action.wall_h(r, c))
    for r in range(n):
        for c in range(n - 1):
            if not state.has_v_wall(r, c):
                cand = GameState(
                    config=state.config,
                    positions=state.positions,
                    walls_remaining=state.walls_remaining,
                    h_walls=state.h_walls,
                    v_walls=state.v_walls | (1 << (r * (n - 1) + c)),
                    current_player=state.current_player,
                    ply=state.ply,
                )
                if _naive_bfs_distance(cand, 0) is not None and _naive_bfs_distance(cand, 1) is not None:
                    legal.add(Action.wall_v(r, c))
    return legal


class TestEngineIsolation:
    def test_engine_has_no_heavy_dependencies(self) -> None:
        """Core engine must import cleanly without pygame, torch, or numpy."""
        code = (
            "import sys; import detour.engine; "
            "bad = [m for m in ('torch', 'pygame', 'numpy') if m in sys.modules]; "
            "assert not bad, f'Unexpected imports: {bad}'"
        )
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        assert proc.returncode == 0, proc.stderr


class TestInitialPositionsAndConfig:
    @pytest.mark.parametrize(
        "n, expected_p0, expected_p1",
        [
            (2, (1, 0), (0, 1)),
            (3, (2, 1), (0, 1)),
            (4, (3, 1), (0, 2)),
            (5, (4, 2), (0, 2)),
            (6, (5, 2), (0, 3)),
            (7, (6, 3), (0, 3)),
            (8, (7, 3), (0, 4)),
        ],
    )
    def test_deterministic_starting_positions(
        self, n: int, expected_p0: tuple[int, int], expected_p1: tuple[int, int]
    ) -> None:
        cfg = GameConfig(board_size=n, walls_per_player=4, max_plies=100)
        state = GameState.initial(cfg)
        assert state.positions == (expected_p0, expected_p1)
        assert state.walls_remaining == (4, 4)
        assert state.current_player == 0
        assert state.ply == 0
        assert state.outcome is Outcome.ONGOING
        assert state.shortest_path_length(0) == n - 1
        assert state.shortest_path_length(1) == n - 1

    def test_starting_player_configurable(self) -> None:
        cfg = GameConfig(board_size=5, walls_per_player=3, max_plies=50, starting_player=1)
        state = GameState.initial(cfg)
        assert state.current_player == 1
        nxt = state.apply_action(Action.move(Direction.DOWN))
        assert nxt.current_player == 0
        assert nxt.positions[1] == (1, 2)

    def test_invalid_configs_rejected(self) -> None:
        with pytest.raises(ValueError):
            GameConfig(board_size=1)
        with pytest.raises(ValueError):
            GameConfig(walls_per_player=-1)
        with pytest.raises(ValueError):
            GameConfig(max_plies=0)
        with pytest.raises(ValueError):
            GameConfig(starting_player=2)


class TestActionCodec:
    @pytest.mark.parametrize("n", [2, 3, 4, 5, 7, 9])
    def test_bijective_encode_decode(self, n: int) -> None:
        codec = get_action_codec(n)
        expected_size = 8 + 2 * n * (n - 1)
        assert codec.action_space_size == expected_size
        seen = set()
        for idx in range(expected_size):
            action = codec.decode(idx)
            assert codec.encode(action) == idx
            notation = action.to_notation()
            assert Action.from_notation(notation) == action
            assert Action.from_dict(action.to_dict()) == action
            seen.add(action)
        assert len(seen) == expected_size


class TestMovementAndWallLegality:
    def test_movement_bounds_occupancy_and_boundary_fallback(self) -> None:
        cfg = GameConfig(board_size=3, walls_per_player=2, max_plies=30)
        # Place P0 at (1, 1) and P1 right above at (0, 1) -> straight jump beyond boundary is impossible
        state = GameState.custom(
            config=cfg,
            p0_pos=(1, 1),
            p1_pos=(0, 1),
            walls_remaining=(2, 2),
            current_player=0,
        )
        ok, reason = state.check_action_legality(Action.move(Direction.UP))
        assert not ok
        assert Action.move(Direction.UP_LEFT) in state.legal_pawn_moves()
        assert Action.move(Direction.UP_RIGHT) in state.legal_pawn_moves()
        assert Action.move(Direction.DOWN) in state.legal_pawn_moves()
        assert Action.move(Direction.LEFT) in state.legal_pawn_moves()
        assert Action.move(Direction.RIGHT) in state.legal_pawn_moves()
        assert len(state.legal_pawn_moves()) == 5

        # Move to corner and check boundary checks
        s2 = GameState.custom(cfg, (2, 0), (0, 2), (0, 0), current_player=0)
        assert set(s2.legal_pawn_moves()) == {
            Action.move(Direction.UP),
            Action.move(Direction.RIGHT),
        }

    def test_wall_blocks_movement_and_decrements_inventory(self) -> None:
        cfg = GameConfig(board_size=5, walls_per_player=2, max_plies=50)
        s0 = GameState.initial(cfg)
        # P0 places H-wall right above P0 at (3, 2) blocking (3,2)<->(4,2)
        s1 = s0.apply_action(Action.wall_h(3, 2))
        assert s1.walls_remaining == (1, 2)
        assert s1.has_h_wall(3, 2)
        assert s1.current_player == 1
        # Overlap rejected on P1's turn
        ok, reason = s1.check_action_legality(Action.wall_h(3, 2))
        assert not ok
        assert "already exists" in reason.lower()
        # P1 moves down, then P0 cannot move UP through H(3,2)
        s2 = s1.apply_action(Action.move(Direction.DOWN))
        assert not s2.is_legal_action(Action.move(Direction.UP))
        # Exhaust remaining wall for P0
        s3 = s2.apply_action(Action.wall_v(2, 2))
        assert s3.walls_remaining == (0, 2)
        s4 = s3.apply_action(Action.move(Direction.DOWN))
        ok, reason = s4.check_action_legality(Action.wall_h(0, 0))
        assert not ok
        assert "no walls" in reason.lower()

    def test_path_preservation_blocks_complete_cut_and_ignores_pawns(self) -> None:
        cfg = GameConfig(board_size=3, walls_per_player=5, max_plies=50)
        # Build a barrier across row 0<->1 on cols 0 and 1, leaving only col 2 open
        h_walls = (1 << (0 * 3 + 0)) | (1 << (0 * 3 + 1))
        # Put P1 at (1, 2) directly on the only remaining column to verify temporary pawn occupancy is IGNORED
        state = GameState.custom(
            config=cfg,
            p0_pos=(2, 2),
            p1_pos=(1, 2),
            walls_remaining=(5, 5),
            h_walls=h_walls,
            current_player=0,
        )
        # Blocking the last opening H(0, 2) would seal row 0 from P0 -> ILLEGAL
        ok, reason = state.check_action_legality(Action.wall_h(0, 2))
        assert not ok
        assert "blocks" in reason.lower()

        # Blocking V(2, 1) (separating (2,1) from (2,2)) leaves P0 a structural path through (1,2)->(0,2)
        # even though P1 currently sits at (1,2) -> MUST BE LEGAL!
        ok_v, _ = state.check_action_legality(Action.wall_v(2, 1))
        assert ok_v


class TestTerminalStatesAndEdgeCases:
    def test_goal_win_detection_both_players(self) -> None:
        cfg = GameConfig(board_size=4, walls_per_player=2, max_plies=30)
        # P0 one step from row 0
        s0 = GameState.custom(cfg, (1, 1), (1, 2), (2, 2), current_player=0)
        s_win0 = s0.apply_action(Action.move(Direction.UP))
        assert s_win0.outcome is Outcome.WIN_P0
        assert s_win0.terminal_reason is TerminalReason.GOAL_REACHED
        assert s_win0.winner == 0
        assert s_win0.legal_actions() == ()
        assert s_win0.terminal_value_for(0) == 1.0
        assert s_win0.terminal_value_for(1) == -1.0

        # P1 one step from row 3
        s1 = GameState.custom(cfg, (2, 0), (2, 2), (2, 2), current_player=1)
        s_win1 = s1.apply_action(Action.move(Direction.DOWN))
        assert s_win1.outcome is Outcome.WIN_P1
        assert s_win1.terminal_reason is TerminalReason.GOAL_REACHED
        assert s_win1.winner == 1
        assert s_win1.terminal_value_for(1) == 1.0
        assert s_win1.terminal_value_for(0) == -1.0

    def test_goal_on_exact_final_ply_is_win_not_draw(self) -> None:
        cfg = GameConfig(board_size=3, walls_per_player=0, max_plies=2)
        s0 = GameState.custom(cfg, (1, 1), (0, 0), (0, 0), current_player=0, ply=1)
        s1 = s0.apply_action(Action.move(Direction.UP))
        assert s1.ply == 2
        assert s1.outcome is Outcome.WIN_P0
        assert s1.terminal_reason is TerminalReason.GOAL_REACHED

    def test_draw_on_max_plies_reached(self) -> None:
        cfg = GameConfig(board_size=5, walls_per_player=2, max_plies=4)
        s = GameState.initial(cfg)
        for move in (
            Action.move(Direction.LEFT),
            Action.move(Direction.LEFT),
            Action.move(Direction.RIGHT),
            Action.move(Direction.RIGHT),
        ):
            s = s.apply_action(move)
        assert s.ply == 4
        assert s.outcome is Outcome.DRAW
        assert s.terminal_reason is TerminalReason.MAX_PLIES_REACHED
        assert s.winner is None
        assert s.terminal_value_for(0) == 0.0
        assert s.terminal_value_for(1) == 0.0
        assert s.legal_actions() == ()

    def test_boundary_diagonal_prevents_former_immobilization_loss(self) -> None:
        """Retain the former trap position: boundary fallback now provides an escape."""
        cfg = GameConfig(board_size=3, walls_per_player=2, max_plies=50)
        # Enclose (1, 1) on DOWN, LEFT, RIGHT; leave UP open to (0, 1)
        # H(1, 1) blocks (1,1)<->(2,1)
        # V(1, 0) blocks (1,0)<->(1,1)
        # V(1, 1) blocks (1,1)<->(1,2)
        h_walls = 1 << (1 * 3 + 1)
        v_walls = (1 << (1 * 2 + 0)) | (1 << (1 * 2 + 1))
        # P0 at (1, 1) with 0 walls, P1 at (0, 0) about to step RIGHT onto (0, 1)!
        s = GameState.custom(
            config=cfg,
            p0_pos=(1, 1),
            p1_pos=(0, 0),
            walls_remaining=(0, 0),
            h_walls=h_walls,
            v_walls=v_walls,
            current_player=1,
            ply=6,
        )
        assert s.outcome is Outcome.ONGOING
        # P1 steps onto (0, 1): P0 still has structural path (1,1)->(0,1), P1 has path (0,1)->(0,0)->(1,0)->(2,0)
        # Boundary fallback lets P0 reach the goal via either open side.
        s_trapped = s.apply_action(Action.move(Direction.RIGHT))
        assert s_trapped.outcome is Outcome.ONGOING
        assert set(s_trapped.legal_actions()) == {Action.move(Direction.UP_LEFT), Action.move(Direction.UP_RIGHT)}
        assert s_trapped.apply_action(Action.move(Direction.UP_LEFT)).winner == 0

    def test_2x2_corridor_deadlock_resolved_cleanly(self) -> None:
        """On 2x2 with vertical wall separating col 0 and col 1, P0(1,0) & P1(0,0) with 0 walls."""
        cfg = GameConfig(board_size=2, walls_per_player=1, max_plies=20)
        v_walls = (1 << 0) | (1 << 1)  # V(0,0) and V(1,0)
        s = GameState.custom(
            config=cfg,
            p0_pos=(1, 0),
            p1_pos=(0, 0),
            walls_remaining=(0, 0),
            v_walls=v_walls,
            current_player=0,
            ply=2,
        )
        assert s.outcome is Outcome.WIN_P1
        assert s.terminal_reason is TerminalReason.NO_LEGAL_ACTIONS


class TestHashingEqualitySerializationAndReplays:
    def test_incremental_zobrist_matches_fresh_recomputation_and_horizon_awareness(self) -> None:
        cfg = GameConfig(board_size=6, walls_per_player=5, max_plies=60)
        rng = random.Random(12345)
        state = GameState.initial(cfg)
        for _ in range(30):
            if state.is_terminal:
                break
            actions = state.legal_actions()
            action = rng.choice(actions)
            nxt = state.apply_action(action)
            rebuilt = GameState.custom(
                config=cfg,
                p0_pos=nxt.positions[0],
                p1_pos=nxt.positions[1],
                walls_remaining=nxt.walls_remaining,
                h_walls=nxt.h_walls,
                v_walls=nxt.v_walls,
                current_player=nxt.current_player,
                ply=nxt.ply,
            )
            assert nxt == rebuilt
            assert hash(nxt) == hash(rebuilt)
            assert nxt.zobrist_board_hash == rebuilt.zobrist_board_hash
            assert nxt.zobrist_full_hash == rebuilt.zobrist_full_hash

            # Same board with different ply/remaining horizon must differ in equality & full hash
            if nxt.ply + 2 < cfg.max_plies and not nxt.is_terminal:
                shifted = GameState.custom(
                    config=cfg,
                    p0_pos=nxt.positions[0],
                    p1_pos=nxt.positions[1],
                    walls_remaining=nxt.walls_remaining,
                    h_walls=nxt.h_walls,
                    v_walls=nxt.v_walls,
                    current_player=nxt.current_player,
                    ply=nxt.ply + 2,
                )
                assert shifted != nxt
                assert shifted.zobrist_board_hash == nxt.zobrist_board_hash
                assert shifted.zobrist_full_hash != nxt.zobrist_full_hash
            state = nxt

    def test_serialization_roundtrip(self) -> None:
        cfg = GameConfig(board_size=7, walls_per_player=8, max_plies=200)
        s = GameState.initial(cfg)
        s = s.apply_action(Action.wall_h(3, 3))
        s = s.apply_action(Action.wall_v(2, 4))
        s = s.apply_action(Action.move(Direction.UP))
        restored = GameState.from_json(s.to_json())
        assert restored == s
        assert restored.zobrist_full_hash == s.zobrist_full_hash
        assert restored.list_h_walls() == [(3, 3)]
        assert restored.list_v_walls() == [(2, 4)]

    def test_replay_record_playback_and_disk_persistence(self, tmp_path: Path) -> None:
        cfg = GameConfig(board_size=5, walls_per_player=4, max_plies=40)
        rng = random.Random(999)
        state = GameState.initial(cfg)
        replay = ReplayRecord(config=cfg, player_names=("Alpha", "Beta"), seed=999)
        expected_states = [state]

        while not state.is_terminal:
            act = rng.choice(state.legal_actions())
            prev_player = state.current_player
            state = state.apply_action(act)
            replay.record_move(prev_player, act, state, decision_time_s=0.001)
            expected_states.append(state)

        save_path = tmp_path / "match.json"
        replay.save(save_path)
        loaded = ReplayRecord.load(save_path)
        reconstructed = loaded.reconstruct_states(validate=True)
        assert reconstructed == expected_states
        assert loaded.state_at(0) == expected_states[0]
        assert loaded.state_at(len(loaded.moves)) == expected_states[-1]
        assert loaded.outcome is expected_states[-1].outcome


class TestRandomizedPropertyVerification:
    @pytest.mark.parametrize("board_size, walls", [(3, 4), (4, 5), (5, 6), (6, 6)])
    def test_bitboard_bfs_and_legal_actions_match_naive_reference(
        self, board_size: int, walls: int
    ) -> None:
        """Property test: across random games, bitboard BFS and optimized wall pruning
        must match independent naive BFS with 100% accuracy."""
        rng = random.Random(board_size * 1000 + walls)
        cfg = GameConfig(board_size=board_size, walls_per_player=walls, max_plies=40)
        for _ in range(5):
            state = GameState.initial(cfg)
            for _step in range(18):
                if state.is_terminal:
                    break
                # Compare BFS distances
                assert state.shortest_path_length(0) == _naive_bfs_distance(state, 0)
                assert state.shortest_path_length(1) == _naive_bfs_distance(state, 1)

                # Verify reconstructed shortest paths have exact length & valid unblocked steps
                for p in (0, 1):
                    path = state.shortest_path(p)
                    assert path is not None
                    assert len(path) - 1 == state.shortest_path_length(p)
                    assert path[0] == state.positions[p]
                    assert path[-1][0] == cfg.goal_row(p)
                    for a, b in zip(path, path[1:]):
                        assert not state.is_edge_blocked(a[0], a[1], b[0], b[1])

                # Compare legal walls against naive full-BFS reference
                fast_walls = {
                    a for a in state.legal_actions() if a.kind is not ActionType.MOVE
                }
                ref_walls = _naive_legal_wall_actions(state)
                assert fast_walls == ref_walls

                # Prefer wall actions 60% of time to create rich mazes
                actions = state.legal_actions()
                wall_acts = [a for a in actions if a.kind is not ActionType.MOVE]
                if wall_acts and rng.random() < 0.6:
                    chosen = rng.choice(wall_acts)
                else:
                    chosen = rng.choice(actions)
                state = state.apply_action(chosen)
