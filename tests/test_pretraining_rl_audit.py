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
        marked = planes.copy()
        marked[10] = i
        buf.add(marked, policy, mask, 0.0)
    path = buf.save(tmp_path / 'buffer.npz', generation='test-generation')
    loaded = ReplayBuffer.load(path, expected_generation='test-generation')
    for actual, expected in zip(loaded.sample_batch(4), buf.sample_batch(4)):
        np.testing.assert_array_equal(actual, expected)
    smaller = ReplayBuffer.load(path, capacity=2)
    assert set(smaller.sample_batch(2, augment_symmetry=False)[0][:, 10, 0, 0]) == {5.0, 6.0}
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
        gradient_cancel = CancelToken()
        original_epoch = trainer2._train_epoch
        def cancel_during_gradient(steps, cancel):
            gradient_cancel.cancel()
            return original_epoch(steps, cancel)
        monkeypatch.setattr(trainer2, '_train_epoch', cancel_during_gradient)
        completed = trainer2.run(additional_iterations=1, cancel_token=gradient_cancel)
        assert completed.interrupted and completed.iterations_completed == 2
        assert completed.total_train_steps == 2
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


def test_self_play_exact_targets_for_scripted_complete_game(monkeypatch):
    from detour.engine import Action, Direction
    from detour.neural.network import DetourResNet, NetworkConfig
    from detour.neural.self_play import generate_self_play_games_batched
    config = GameConfig(3, 0, 8)
    model = DetourResNet(NetworkConfig.from_preset("tiny", 3)).eval()
    actions = [Direction.LEFT, Direction.RIGHT, Direction.UP, Direction.DOWN, Direction.UP]
    expected_states = [GameState.initial(config)]
    for direction in actions:
        expected_states.append(expected_states[-1].apply_action(Action.move(direction)))
    assert expected_states[-1].winner == 0

    def predict(states, device=None):
        policies = np.zeros((len(states), config.action_space_size), dtype=np.float32)
        for i, state in enumerate(states):
            desired = int(actions[state.ply]) if state.ply < len(actions) else -1
            legal = state.legal_action_indices()
            if legal:
                policies[i, desired if desired in legal else legal[0]] = 1
        return policies, np.zeros(len(states), dtype=np.float32)

    monkeypatch.setattr(model, 'predict_batch', predict)
    samples, stats = generate_self_play_games_batched(
        model, config, num_games=1, mcts_simulations=1, batch_games=1,
        dirichlet_epsilon=0, seed=42, device=torch.device('cpu'),
    )
    assert stats.games_completed == 1 and stats.p0_wins == 1
    assert len(samples) == len(actions)
    for (planes, policy, mask, value), state, direction in zip(samples, expected_states, actions):
        np.testing.assert_array_equal(planes, encode_state(state))
        np.testing.assert_array_equal(mask, encode_legal_mask(state))
        assert policy[int(direction)] == 1
        assert value == expected_states[-1].terminal_value_for(state.current_player)


def test_windows_spawn_selfplay_reproducible_and_cancellable():
    from detour.neural.network import DetourResNet, NetworkConfig
    from detour.neural.self_play import generate_self_play_games_mp
    model = DetourResNet(NetworkConfig.from_preset('tiny', 3)).eval()
    cfg = GameConfig(3, 1, 5)
    options = dict(num_games=2, num_workers=2, mcts_simulations=2, seed=981)
    left, stats = generate_self_play_games_mp(model, cfg, **options)
    right, other = generate_self_play_games_mp(model, cfg, **options)
    assert stats.games_completed == other.games_completed == 2
    assert len(left) == len(right) == stats.total_samples
    for a, b in zip(left, right):
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x, y)
    token = CancelToken()
    token.cancel()
    samples, stopped = generate_self_play_games_mp(model, cfg, **options, cancel_token=token)
    assert stopped.cancelled and not samples


def test_invalid_training_sample_and_selfplay_arguments_rejected():
    from detour.neural.network import DetourResNet, NetworkConfig
    from detour.neural.self_play import generate_self_play_games_batched
    state = GameState.initial(GameConfig(3))
    buf = ReplayBuffer(10, 3)
    with pytest.raises(ValueError, match='Invalid training sample'):
        buf.add(encode_state(state), np.zeros(state.config.action_space_size, dtype=np.float32), encode_legal_mask(state), 0)
    model = DetourResNet(NetworkConfig.from_preset('tiny', 3))
    with pytest.raises(ValueError, match='positive'):
        generate_self_play_games_batched(model, state.config, num_games=1, mcts_simulations=1, batch_games=0)


def test_stale_trainer_cannot_overwrite_new_generation(tmp_path):
    config = get_training_profile('smoke_test', board_size=3)
    config.device = 'cpu'
    # Both instances were created while the directory was empty.
    first = SelfPlayTrainer(config, tmp_path / 'run')
    stale = SelfPlayTrainer(config, tmp_path / 'run')
    token = CancelToken()
    token.cancel()
    initial = first.run(cancel_token=token)
    generation = inspect_checkpoint(initial.latest_checkpoint).replay_generation
    with pytest.raises(RuntimeError, match='changed since initialization'):
        stale.run(cancel_token=token)
    assert inspect_checkpoint(initial.latest_checkpoint).replay_generation == generation

def test_legacy_checkpoint_and_buffer_are_rejected(tmp_path):
    from detour.neural.network import DetourResNet, NetworkConfig
    from detour.neural.checkpoint import CheckpointMetadata, save_checkpoint
    config = GameConfig(3, 0, 5)
    model = DetourResNet(NetworkConfig.from_preset("tiny", 3))
    path = save_checkpoint(tmp_path / "v2.pt", model, CheckpointMetadata(model.config, config))
    payload = torch.load(path, weights_only=True)
    payload["format_version"] = 2
    torch.save(payload, tmp_path / "legacy.pt")
    with pytest.raises(ValueError, match="Incompatible checkpoint"):
        load_checkpoint(tmp_path / "legacy.pt", device="cpu")
    with pytest.raises(ValueError, match="Incompatible checkpoint"):
        inspect_checkpoint(tmp_path / "legacy.pt")
    np.savez(tmp_path / "legacy.npz", board_size=3)
    with pytest.raises(ValueError, match="Incompatible replay buffer"):
        ReplayBuffer.load(tmp_path / "legacy.npz")


def test_jump_appears_in_actual_selfplay_policy_and_training_sample(monkeypatch):
    from detour.engine import Action, Direction
    from detour.neural.network import DetourResNet, NetworkConfig
    from detour.neural.self_play import generate_self_play_games_batched
    config = GameConfig(3, 0, 4)
    initial = GameState.initial(config)
    face_to_face = initial.apply_action(Action.move(Direction.UP))
    jump = Action.move(Direction.DOWN)
    assert face_to_face.resolve_movement(jump) == (2, 1)
    assert face_to_face.apply_action(jump).winner == 1
    model = DetourResNet(NetworkConfig.from_preset("tiny", 3)).eval()

    def predict(states, device=None):
        policies = np.zeros((len(states), config.action_space_size), dtype=np.float32)
        for i, state in enumerate(states):
            forward = int(Direction.UP if state.current_player == 0 else Direction.DOWN)
            legal = state.legal_action_indices()
            if legal:
                policies[i, forward if forward in legal else legal[0]] = 1
        return policies, np.zeros(len(states), dtype=np.float32)

    monkeypatch.setattr(model, "predict_batch", predict)
    samples, stats = generate_self_play_games_batched(
        model, config, num_games=1, mcts_simulations=1, dirichlet_epsilon=0,
    )
    assert stats.p1_wins == 1 and len(samples) == 2
    planes, policy, mask, value = samples[1]
    np.testing.assert_array_equal(planes, encode_state(face_to_face))
    np.testing.assert_array_equal(mask, encode_legal_mask(face_to_face))
    assert policy[face_to_face.codec.encode(jump)] == 1 and value == 1
    buffer = ReplayBuffer(10, 3)
    buffer.extend(samples)
    assert len(buffer) == 2
    _, policies, masks, values = buffer.sample_batch(2, augment_symmetry=False)
    assert np.all(policies[~masks] == 0)
    assert set(values) == {-1, 1}
    assert any(row[int(Direction.DOWN)] == 1 for row in policies)

def test_neural_jump_and_diagonal_policy_permutations():
    from detour.engine import Action, Direction, ALL_SYMMETRIES, transform_action, transform_state
    from detour.agents import NeuralMCTSAgent, SearchBudget
    from detour.neural.encoding import transform_policy_vector
    for state, action in (
        (GameState.custom(GameConfig(3, 0, 1), (2, 1), (1, 1), (0, 0)), Action.move(Direction.UP)),
        (GameState.custom(GameConfig(3, 0, 1), (1, 1), (0, 1), (0, 0), v_walls=1 << 1), Action.move(Direction.UP_LEFT)),
    ):
        agent = NeuralMCTSAgent(board_size=3, device="cpu", seed=1)
        decision, policy = agent.search_with_policy(state, budget=SearchBudget(max_simulations=4))
        assert decision.action == action
        jump_mass = policy[state.codec.encode(action)]
        assert jump_mass > 0
        for sym in ALL_SYMMETRIES:
            variant = transform_state(state, sym)
            transformed = transform_policy_vector(policy, 3, sym)
            assert transformed[variant.codec.encode(transform_action(action, 3, sym))] == jump_mass
            assert np.all(transformed[~encode_legal_mask(variant)] == 0)
