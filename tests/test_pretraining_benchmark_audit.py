from pathlib import Path
import pytest
import torch
import numpy as np

from detour.agents.base import SearchBudget, CancelToken
from detour.agents.v0_random import RandomAgent
from detour.agents.v3_mcts import MCTSAgent
from detour.agents.v4_neural_mcts import NeuralMCTSAgent
from detour.agents.v5_hybrid import HybridAgent
from detour.benchmark import AgentEntry, TournamentRunner
from detour.engine import GameConfig, GameState


def test_duplicate_benchmark_participants_and_actual_budget():
    runner = TournamentRunner(GameConfig(3, 0, 4), shared_budget=SearchBudget(max_simulations=7))
    with pytest.raises(ValueError, match='unique'):
        runner.run_round_robin([AgentEntry('same', RandomAgent), AgentEntry('same', RandomAgent)])
    result = runner.run_head_to_head(AgentEntry('A', RandomAgent, metadata={'agent_id':'v0'}), AgentEntry('B', RandomAgent), num_games=2)
    report = result.to_dict()
    assert report['same_configured_budget']
    assert 'equal_budget_verified' not in report
    assert report['participants'][0]['metadata']['agent_id'] == 'v0'
    assert result.games[0].player0_name == result.games[1].player1_name
    for entry in report['summaries']:
        assert entry['total_moves'] > 0
        assert entry['total_decision_time_s'] > 0
        assert entry['total_simulations'] == 0


@pytest.mark.parametrize('agent', [MCTSAgent, HybridAgent, NeuralMCTSAgent])
def test_search_node_budget_respected(agent):
    state = GameState.initial(GameConfig(5, 2, 40))
    args = {'seed': 42}
    if agent is NeuralMCTSAgent:
        args.update(board_size=5, device='cpu')
    if agent is HybridAgent:
        args.update(device='cpu')
    selected = agent(**args)
    result = selected.select_action(state, SearchBudget(max_nodes=1, max_simulations=10, time_limit_s=1))
    assert result.nodes_explored <= 1
    assert result.action in state.legal_actions()
    assert not result.proof_status.is_proven


def test_puct_training_policy_preserves_raw_visit_counts_at_temperature():
    state = GameState.initial(GameConfig(3, 0, 8))
    agent = NeuralMCTSAgent(board_size=3, device='cpu', seed=22, eval_batch_size=2)
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        decision, policy = agent.search_with_policy(state, budget=SearchBudget(max_simulations=15, time_limit_s=10), temperature=0.5)
    finally:
        torch.set_num_threads(old_threads)
    total = sum(c.visits for c in decision.candidates)
    assert total == decision.simulations == 15
    for candidate in decision.candidates:
        assert policy[state.codec.encode(candidate.action)] == pytest.approx(candidate.visits / total)
    assert np.isclose(policy.sum(), 1)
