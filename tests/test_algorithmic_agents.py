"""Comprehensive unit and tactical tests for V0, V1, V2 Minimax, and V3 MCTS."""

from __future__ import annotations

import random
import threading
import time

import pytest

from detour.agents import (
    CancelToken,
    HeuristicAgent,
    HeuristicEvaluator,
    MCTSAgent,
    MinimaxAgent,
    ProofStatus,
    RandomAgent,
    SearchBudget,
)
from detour.engine import Action, Direction, GameConfig, GameState, Outcome


def _naive_negamax(state: GameState, depth: int, evaluator: HeuristicEvaluator, ply: int = 0) -> float:
    """Independent reference pure Negamax (no alpha-beta, no TT, no ordering)."""
    if state.is_terminal:
        if state.outcome is Outcome.DRAW:
            return 0.0
        if state.winner == state.current_player:
            return 100_000.0 - ply
        return -(100_000.0 - ply)
    if depth <= 0:
        return evaluator.evaluate_fast(state, state.current_player)
    best = -1_000_000.0
    for act in state.legal_actions():
        nxt = state.apply_action(act, validate=False)
        val = -_naive_negamax(nxt, depth - 1, evaluator, ply + 1)
        if val > best:
            best = val
    return best


class TestV0Random:
    def test_seeded_reproducibility_and_legality(self) -> None:
        cfg = GameConfig(board_size=5, walls_per_player=3, max_plies=40)
        s = GameState.initial(cfg)
        a1 = RandomAgent(seed=101)
        a2 = RandomAgent(seed=101)
        for _ in range(10):
            if s.is_terminal:
                break
            d1 = a1.select_action(s)
            d2 = a2.select_action(s)
            assert d1.action == d2.action
            assert s.is_legal_action(d1.action)
            assert d1.proof_status is ProofStatus.RANDOM
            s = s.apply_action(d1.action)

    def test_terminal_state_raises(self) -> None:
        cfg = GameConfig(board_size=3, walls_per_player=0, max_plies=10)
        s = GameState.custom(cfg, (1, 1), (0, 0), (0, 0), current_player=0)
        term = s.apply_action(Action.move(Direction.UP))
        with pytest.raises(ValueError):
            RandomAgent(seed=1).select_action(term)


class TestV1Heuristic:
    def test_feature_evaluation_perspective_and_honesty(self) -> None:
        cfg = GameConfig(board_size=5, walls_per_player=4, max_plies=50)
        # P0 closer to row 0 than P1 is to row 4, with (0, 2) unoccupied
        s = GameState.custom(cfg, (1, 2), (0, 0), (4, 2), current_player=0)
        ev = HeuristicEvaluator()
        f0 = ev.extract_features(s, perspective_player=0)
        f1 = ev.extract_features(s, perspective_player=1)
        assert f0.my_dist == 1
        assert f0.opp_dist == 4
        assert f0.raw_score > 0.0
        assert f1.raw_score < 0.0

        # Non-winning 1-ply decision must NOT claim proven status
        s_mid = GameState.initial(cfg)
        dec = HeuristicAgent(seed=7).select_action(s_mid)
        assert s_mid.is_legal_action(dec.action)
        assert dec.proof_status is ProofStatus.HEURISTIC_ESTIMATED
        assert not dec.proof_status.is_proven

        # Immediate winning move MUST be chosen and marked PROVEN_WIN
        dec_win = HeuristicAgent(seed=7).select_action(s)
        assert dec_win.action == Action.move(Direction.UP)
        assert dec_win.proof_status is ProofStatus.PROVEN_WIN

    def test_bottleneck_detection_rewards_open_paths(self) -> None:
        cfg = GameConfig(board_size=4, walls_per_player=4, max_plies=40)
        # Open board vs board forcing P0 through a single column chokepoint
        open_s = GameState.custom(cfg, (3, 1), (0, 2), (2, 2), current_player=0)
        # Place H-walls across row 1->2 on cols 0, 2, 3 leaving only col 1 open
        h_choke = (1 << (1 * 4 + 0)) | (1 << (1 * 4 + 2)) | (1 << (1 * 4 + 3))
        choke_s = GameState.custom(
            cfg, (3, 1), (0, 2), (2, 2), h_walls=h_choke, current_player=0
        )
        ev = HeuristicEvaluator()
        f_open = ev.extract_features(open_s, 0)
        f_choke = ev.extract_features(choke_s, 0)
        assert f_choke.my_bottlenecks > f_open.my_bottlenecks
        assert f_choke.my_redundancy < f_open.my_redundancy


class TestV2Minimax:
    @pytest.mark.parametrize("depth", [1, 2, 3])
    def test_alpha_beta_and_tt_match_naive_negamax_exactly(self, depth: int) -> None:
        """Exactness test: Alpha-Beta + TT + Move Ordering must match naive Negamax score."""
        cfg = GameConfig(board_size=3, walls_per_player=2, max_plies=25)
        rng = random.Random(200 + depth)
        evaluator = HeuristicEvaluator()

        for _ in range(4):
            state = GameState.initial(cfg)
            for _step in range(rng.randint(0, 4)):
                if state.is_terminal:
                    break
                state = state.apply_action(rng.choice(state.legal_actions()))
            if state.is_terminal:
                continue

            expected = _naive_negamax(state, depth, evaluator)
            agent = MinimaxAgent(
                default_depth=depth,
                default_time_limit_s=10.0,
                use_alpha_beta=True,
                use_transposition_table=True,
                use_move_ordering=True,
            )
            dec = agent.select_action(state, budget=SearchBudget(max_depth=depth, time_limit_s=10.0))
            assert state.is_legal_action(dec.action)
            assert dec.raw_score is not None
            assert dec.raw_score == pytest.approx(expected, abs=1e-6)

    def test_tt_consistency_across_repeated_calls_and_horizon_sensitivity(self) -> None:
        cfg = GameConfig(board_size=3, walls_per_player=1, max_plies=6)
        # Same board layout at ply=0 (rem=6: P0 at (2,2) wins in 3 plies unblocked while P1 at (0,0) cannot stop it)
        # vs ply=4 (rem=2: neither can reach goal in 2 plies -> forced draw!)
        s_enough = GameState.custom(cfg, (2, 2), (0, 0), (0, 0), current_player=0, ply=0)
        s_short = GameState.custom(cfg, (2, 2), (0, 0), (0, 0), current_player=0, ply=4)

        agent = MinimaxAgent(default_depth=5, default_time_limit_s=5.0)
        d_enough = agent.select_action(s_enough, budget=SearchBudget(max_depth=5, time_limit_s=5.0))
        d_short = agent.select_action(s_short, budget=SearchBudget(max_depth=5, time_limit_s=5.0))

        assert d_enough.proof_status is ProofStatus.PROVEN_WIN
        assert d_short.proof_status is ProofStatus.PROVEN_DRAW
        assert d_short.value_estimate == 0.0

    def test_heuristic_cutoff_never_marked_proven(self) -> None:
        cfg = GameConfig(board_size=7, walls_per_player=8, max_plies=200)
        s = GameState.initial(cfg)
        agent = MinimaxAgent(default_depth=2, default_time_limit_s=5.0)
        dec = agent.select_action(s, budget=SearchBudget(max_depth=2, time_limit_s=5.0))
        assert dec.proof_status is ProofStatus.SEARCH_SUPPORTED
        assert not dec.proof_status.is_proven
        assert dec.search_depth == 2
        assert len(dec.principal_variation) >= 1

    def test_tactical_forced_win_and_both_player_perspectives(self) -> None:
        cfg = GameConfig(board_size=4, walls_per_player=0, max_plies=30)
        # P1 at (2, 2) -> 1 move from row 3; P0 far at (3, 0)
        s_p1 = GameState.custom(cfg, (3, 0), (2, 2), (0, 0), current_player=1)
        dec_p1 = MinimaxAgent(default_depth=2).select_action(s_p1)
        assert dec_p1.action == Action.move(Direction.DOWN)
        assert dec_p1.proof_status is ProofStatus.PROVEN_WIN
        assert dec_p1.value_estimate == 1.0

        # P0 to move at (2, 1), P1 at (2, 3) -> P1 is 1 step away, P0 is 2 steps away with 0 walls -> P0 PROVEN_LOSS!
        s_loss = GameState.custom(cfg, (2, 1), (2, 3), (0, 0), current_player=0)
        dec_loss = MinimaxAgent(default_depth=3).select_action(
            s_loss, budget=SearchBudget(max_depth=3, time_limit_s=5.0)
        )
        assert dec_loss.proof_status is ProofStatus.PROVEN_LOSS
        assert dec_loss.value_estimate == -1.0

    def test_cancellation_and_node_limit(self) -> None:
        cfg = GameConfig(board_size=7, walls_per_player=8, max_plies=200)
        s = GameState.initial(cfg)
        token = CancelToken()

        def cancel_soon() -> None:
            time.sleep(0.03)
            token.cancel()

        t = threading.Thread(target=cancel_soon)
        t.start()
        agent = MinimaxAgent(default_depth=8, default_time_limit_s=10.0)
        dec = agent.select_action(
            s, budget=SearchBudget(max_depth=8, time_limit_s=10.0), cancel_token=token
        )
        t.join()
        assert dec.cancelled
        assert s.is_legal_action(dec.action)

        # Node budget enforcement
        dec_nodes = agent.select_action(
            s, budget=SearchBudget(max_depth=6, max_nodes=250, time_limit_s=10.0)
        )
        assert s.is_legal_action(dec_nodes.action)
        assert dec_nodes.nodes_explored <= 260


class TestV3MCTS:
    def test_reproducibility_and_rollout_modes(self) -> None:
        cfg = GameConfig(board_size=5, walls_per_player=3, max_plies=50)
        s = GameState.initial(cfg)
        for policy in ("random", "shortest_path", "heuristic"):
            a1 = MCTSAgent(rollout_policy=policy, default_simulations=60, default_time_limit_s=5.0, seed=55)
            a2 = MCTSAgent(rollout_policy=policy, default_simulations=60, default_time_limit_s=5.0, seed=55)
            d1 = a1.select_action(s)
            d2 = a2.select_action(s)
            assert d1.action == d2.action
            assert d1.simulations == 60
            assert s.is_legal_action(d1.action)
            assert len(d1.candidates) >= 1

    def test_alternating_player_value_perspective(self) -> None:
        """If opponent has an unstoppable 1-move win on next turn, root value for current player must be ~ -1.0."""
        cfg = GameConfig(board_size=4, walls_per_player=0, max_plies=20)
        # P0 at (3, 0) (3 moves from goal), P1 at (2, 3) (1 move from goal row 3), 0 walls -> P0 is doomed!
        s = GameState.custom(cfg, (3, 0), (2, 3), (0, 0), current_player=0)
        agent = MCTSAgent(
            rollout_policy="shortest_path",
            default_simulations=80,
            default_time_limit_s=5.0,
            seed=12,
        )
        dec = agent.select_action(s)
        assert dec.value_estimate is not None
        assert dec.value_estimate < -0.7

        # Immediate win for P1 when P1 is to move
        s_p1 = GameState.custom(cfg, (3, 0), (2, 3), (0, 0), current_player=1)
        dec_p1 = agent.select_action(s_p1)
        assert dec_p1.action == Action.move(Direction.DOWN)
        assert dec_p1.value_estimate == 1.0

    def test_cancellation(self) -> None:
        cfg = GameConfig(board_size=7, walls_per_player=8, max_plies=200)
        s = GameState.initial(cfg)
        token = CancelToken()
        token.cancel()
        dec = MCTSAgent(default_simulations=500, seed=1).select_action(s, cancel_token=token)
        assert dec.cancelled
        assert s.is_legal_action(dec.action)


class TestStrengthProgressionSmoke:
    def test_v1_v2_v3_beat_v0_random(self) -> None:
        cfg = GameConfig(board_size=5, walls_per_player=3, max_plies=60)
        for challenger_name, make_challenger in [
            ("V1", lambda: HeuristicAgent(seed=10)),
            ("V2", lambda: MinimaxAgent(default_depth=2, default_time_limit_s=0.5)),
            ("V3", lambda: MCTSAgent(default_simulations=80, default_time_limit_s=0.5, seed=10)),
        ]:
            wins = 0
            games = 4
            for g in range(games):
                ch = make_challenger()
                rnd = RandomAgent(seed=100 + g)
                agents = (ch, rnd) if g % 2 == 0 else (rnd, ch)
                ch_player = 0 if g % 2 == 0 else 1
                state = GameState.initial(cfg)
                while not state.is_terminal:
                    dec = agents[state.current_player].select_action(state)
                    state = state.apply_action(dec.action)
                if state.winner == ch_player:
                    wins += 1
            assert wins >= 3, f"{challenger_name} won only {wins}/{games} vs V0 Random"

@pytest.mark.parametrize("direction", [Direction.UP, Direction.UP_LEFT])
def test_agents_and_rollout_recognize_winning_landings(direction):
    cfg = GameConfig(3, 0, 1)
    if direction == Direction.UP:
        state = GameState.custom(cfg, (2, 1), (1, 1), (0, 0))
    else:
        # Block the other side of the boundary opponent.
        state = GameState.custom(cfg, (1, 1), (0, 1), (0, 0), v_walls=1 << 1)
    action = Action.move(direction)
    assert HeuristicEvaluator().extract_features(state).my_can_finish_in_horizon
    for agent in (HeuristicAgent(), MinimaxAgent(), MCTSAgent()):
        decision = agent.select_action(state, SearchBudget(max_depth=1, max_simulations=8, time_limit_s=1.0))
        assert decision.action == action
        assert decision.proof_status == ProofStatus.PROVEN_WIN
    assert MCTSAgent(rollout_epsilon=0)._rollout_action(state) == action
    assert state.is_legal_action(RandomAgent(seed=2).select_action(state).action)
