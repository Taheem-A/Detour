"""Regressions for checkpoint generations, safe loading, and resumable training."""
import numpy as np
import pytest
import torch

from detour.agents.base import CancelToken
from detour.agents.v4_neural_mcts import NeuralMCTSAgent
from detour.engine import GameConfig, GameState
from detour.neural.checkpoint import inspect_checkpoint, load_checkpoint
from detour.neural.encoding import encode_state, encode_legal_mask
from detour.neural.profiles import get_training_profile
from detour.neural.replay_buffer import ReplayBuffer
from detour.neural.trainer import SelfPlayTrainer


def test_replay_ring_roundtrip_preserves_rng_and_latest_items(tmp_path):
    s = GameState.initial(GameConfig(3))
    planes, mask = encode_state(s), encode_legal_mask(s)
    policy = mask.astype(np.float32) / mask.sum()
    buf = ReplayBuffer(4, 3, seed=123)
    for i in range(7):
        buf.add(planes, policy, mask, float(i))
    path = buf.save(tmp_path / 'buffer.npz', generation='test-generation')
    loaded = ReplayBuffer.load(path, expected_generation='test-generation')
    for actual, expected in zip(loaded.sample_batch(4), buf.sample_batch(4)):
        np.testing.assert_array_equal(actual, expected)
    smaller = ReplayBuffer.load(path, capacity=2)
    assert set(smaller.sample_batch(2)[-1]) == {5.0, 6.0}
    with pytest.raises(ValueError, match='generation'):
        ReplayBuffer.load(path, expected_generation='wrong')


def test_untrusted_pickle_is_rejected(tmp_path):
    class Untrusted:
        def __reduce__(self):
            return str, ('unexpected',)
    path = tmp_path / 'untrusted.pt'
    torch.save({'metadata': Untrusted()}, path)
    with pytest.raises(Exception, match='Weights only load failed|Unsupported global|weights_only'):
        inspect_checkpoint(path)
    with pytest.raises(Exception, match='Weights only load failed|Unsupported global|weights_only'):
        load_checkpoint(path, device='cpu')


def test_seed_reproduces_untrained_neural_parameters():
    first = NeuralMCTSAgent(board_size=3, device='cpu', seed=9)
    torch.rand(100)
    second = NeuralMCTSAgent(board_size=3, device='cpu', seed=9)
    for a, b in zip(first.model.parameters(), second.model.parameters()):
        assert torch.equal(a, b)


def test_generation_resume_best_metadata_scheduler_and_cancel(tmp_path, monkeypatch):
    from detour.neural import trainer as trainer_module

    config = get_training_profile('smoke_test', board_size=3)
    config.device = 'cpu'
    config.max_plies = 4
    config.iterations = 1
    config.games_per_iteration = 2
    config.mcts_simulations = 2
    config.train_steps_per_iteration = 1
    config.eval_games = 2
    config.replay_buffer_capacity = 100
    trainer = SelfPlayTrainer(config, tmp_path / 'run')
    monkeypatch.setattr(trainer, '_evaluate_against_frozen', lambda _: {
        'eval_win_rate': 0.5, 'eval_draw_rate': 0.5, 'eval_score_rate': 0.75, 'eval_games_played': 2.0,
    })
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        first = trainer.run()
        first_metadata = inspect_checkpoint(first.latest_checkpoint)
        assert first_metadata.best_eval_win_rate == 0.75
        assert inspect_checkpoint(first.best_checkpoint).replay_generation == first_metadata.replay_generation
        first_buffer_size = len(trainer.replay_buffer)
        first_lr = trainer.optimizer.param_groups[0]['lr']
        trainer2 = SelfPlayTrainer(config, first.run_dir, resume_from=first.latest_checkpoint)
        trainer2.run(additional_iterations=1)
        assert trainer2.optimizer.param_groups[0]['lr'] == first_lr == config.min_learning_rate
        assert len(trainer2.replay_buffer) > first_buffer_size
        fork = SelfPlayTrainer(config, first.run_dir, resume_from=first.run_dir / 'iter_0001.pt')
        assert fork.output_dir != first.run_dir
        assert len(fork.replay_buffer) == first_buffer_size
        # Cancellation during game generation must leave iteration/counters unchanged.
        token = CancelToken()
        original = trainer_module.generate_self_play_games_batched
        def cancel_after_generation(*args, **kwargs):
            result = original(*args, **kwargs)
            token.cancel()
            return result
        monkeypatch.setattr(trainer_module, 'generate_self_play_games_batched', cancel_after_generation)
        before = (fork.iteration, fork.total_games, fork.total_train_steps, len(fork.replay_buffer))
        stopped = fork.run(cancel_token=token)
        assert stopped.interrupted
        assert (fork.iteration, fork.total_games, fork.total_train_steps, len(fork.replay_buffer)) == before
        assert inspect_checkpoint(stopped.latest_checkpoint).iteration == before[0]
    finally:
        torch.set_num_threads(old_threads)
