"""Comprehensive tests for neural encoding, ResNet, V4 PUCT MCTS, checkpoints, and RL training."""

from __future__ import annotations

from pathlib import Path
import random

import numpy as np
import pytest
import torch

from detour.agents import CancelToken, NeuralMCTSAgent, ProofStatus, SearchBudget
from detour.benchmark.profiler import profile_neural_inference
from detour.engine import (
    ALL_SYMMETRIES,
    Action,
    Direction,
    GameConfig,
    GameState,
    transform_state,
)
from detour.neural import (
    NUM_INPUT_CHANNELS,
    CheckpointMetadata,
    DetourResNet,
    NetworkConfig,
    ReplayBuffer,
    SelfPlayTrainer,
    encode_legal_mask,
    encode_state,
    generate_self_play_games_batched,
    get_training_profile,
    load_checkpoint,
    save_checkpoint,
    transform_planes,
    transform_training_sample,
)


class TestEncodingAndSymmetry:
    @pytest.mark.parametrize("board_size", [3, 4, 5, 7])
    def test_input_tensor_shapes_and_feature_planes(self, board_size: int) -> None:
        cfg = GameConfig(board_size=board_size, walls_per_player=6, max_plies=100)
        s = GameState.initial(cfg)
        s = s.apply_action(Action.wall_h(0, 0))
        s = s.apply_action(Action.wall_v(1, 0))

        planes = encode_state(s)
        mask = encode_legal_mask(s)

        assert planes.shape == (NUM_INPUT_CHANNELS, board_size, board_size)
        assert planes.dtype == np.float32
        assert mask.shape == (cfg.action_space_size,)
        assert int(mask.sum()) == len(s.legal_actions())

        # Check pawn positions (cur = P0, opp = P1)
        p0r, p0c = s.positions[0]
        p1r, p1c = s.positions[1]
        assert planes[0, p0r, p0c] == 1.0
        assert planes[1, p1r, p1c] == 1.0
        assert planes[2, 0, 0] == 1.0  # H(0,0)
        assert planes[3, 1, 0] == 1.0  # V(1,0)
        assert np.all(planes[4, 0, :] == 1.0)  # P0 goal row 0
        assert np.all(planes[5, board_size - 1, :] == 1.0)  # P1 goal row N-1
        assert planes[6, 0, 0] == pytest.approx(5 / 6)
        assert planes[7, 0, 0] == pytest.approx(5 / 6)
        assert planes[8, 0, 0] == 1.0  # P0 to move
        assert planes[9, 0, 0] == pytest.approx(98 / 100)

    @pytest.mark.parametrize("board_size", [3, 4, 5, 7])
    def test_tensor_and_policy_symmetry_matches_engine_transform(self, board_size: int) -> None:
        cfg = GameConfig(board_size=board_size, walls_per_player=5, max_plies=60)
        rng = random.Random(100 + board_size)
        s = GameState.initial(cfg)
        for _ in range(8):
            if s.is_terminal:
                break
            s = s.apply_action(rng.choice(s.legal_actions()))
        if s.is_terminal:
            return

        planes = encode_state(s)
        mask = encode_legal_mask(s)
        # Construct arbitrary distinct policy over legal actions
        policy = np.zeros(cfg.action_space_size, dtype=np.float32)
        for rank, idx in enumerate(s.legal_action_indices(), start=1):
            policy[idx] = float(rank)
        policy /= policy.sum()

        for sym in ALL_SYMMETRIES:
            t_state = transform_state(s, sym)
            expected_planes = encode_state(t_state)
            expected_mask = encode_legal_mask(t_state)

            got_planes, got_pol, got_mask = transform_training_sample(
                planes, policy, mask, board_size, sym
            )
            assert np.allclose(got_planes, expected_planes, atol=1e-6)
            assert np.array_equal(got_mask, expected_mask)
            assert got_pol.sum() == pytest.approx(1.0, abs=1e-6)
            assert np.all(got_pol[~got_mask] == 0.0)


class TestNetworkAndV4MCTS:
    def test_network_shapes_and_strict_legal_masking(self) -> None:
        cfg = GameConfig(board_size=7, walls_per_player=8, max_plies=200)
        net_cfg = NetworkConfig.from_preset("compact", board_size=7)
        model = DetourResNet(net_cfg).eval()

        s = GameState.initial(cfg)
        probs, value = model.predict_single(s)
        mask = encode_legal_mask(s)

        assert probs.shape == (88,)
        assert -1.0 <= value <= 1.0
        assert probs.sum() == pytest.approx(1.0, abs=1e-5)
        # Strictly zero probability on illegal actions
        assert np.all(probs[~mask] == 0.0)

        # Batch forward pass
        s2 = s.apply_action(Action.move(Direction.UP))
        probs_b, vals_b = model.predict_batch([s, s2])
        assert probs_b.shape == (2, 88)
        assert vals_b.shape == (2,)
        assert np.all((vals_b >= -1.0) & (vals_b <= 1.0))

    def test_v4_untrained_flag_policy_targets_and_value_perspective(self) -> None:
        cfg = GameConfig(board_size=4, walls_per_player=2, max_plies=30)
        net_cfg = NetworkConfig.from_preset("tiny", board_size=4)
        model = DetourResNet(net_cfg)

        agent = NeuralMCTSAgent(
            model=model,
            device="cpu",
            is_trained=False,
            default_simulations=30,
            eval_batch_size=4,
            seed=7,
        )

        s = GameState.initial(cfg)
        dec, policy = agent.search_with_policy(
            s, budget=SearchBudget(max_simulations=30, time_limit_s=5.0), temperature=1.0
        )
        assert dec.is_untrained_model is True
        assert "UNTRAINED" in dec.notes
        assert dec.proof_status is ProofStatus.NEURAL_ESTIMATED
        assert s.is_legal_action(dec.action)
        mask = encode_legal_mask(s)
        assert policy.shape == (cfg.action_space_size,)
        assert policy.sum() == pytest.approx(1.0, abs=1e-5)
        assert np.all(policy[~mask] == 0.0)

        # Value perspective test: P0 at (1, 1), P1 at (0, 0) -> P0 can win immediately on UP!
        s_win = GameState.custom(cfg, (1, 1), (0, 0), (0, 0), current_player=0)
        dec_win = agent.select_action(
            s_win, budget=SearchBudget(max_simulations=40, time_limit_s=5.0)
        )
        assert dec_win.action == Action.move(Direction.UP)
        assert dec_win.value_estimate is not None and dec_win.value_estimate > 0.5

        # Opponent immediate forced win -> P0 root value must become negative!
        s_lose = GameState.custom(cfg, (3, 0), (2, 3), (0, 0), current_player=0)
        dec_lose = agent.select_action(
            s_lose, budget=SearchBudget(max_simulations=40, time_limit_s=5.0)
        )
        assert dec_lose.value_estimate is not None and dec_lose.value_estimate < -0.5

    def test_checkpoint_save_load_and_buffer_persistence(self, tmp_path: Path) -> None:
        gcfg = GameConfig(board_size=5, walls_per_player=4, max_plies=60)
        ncfg = NetworkConfig.from_preset("tiny", board_size=5)
        model = DetourResNet(ncfg)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        meta = CheckpointMetadata(
            network_config=ncfg,
            game_config=gcfg,
            iteration=3,
            total_games=12,
            total_train_steps=30,
            is_trained=True,
        )
        ckpt_path = save_checkpoint(tmp_path / "test.pt", model, meta, optimizer=opt)
        loaded_model, loaded_meta, payload = load_checkpoint(ckpt_path, device="cpu")
        assert loaded_meta.iteration == 3
        assert loaded_meta.is_trained is True
        assert payload["optimizer_state_dict"] is not None

        s = GameState.initial(gcfg)
        p1, v1 = model.eval().predict_single(s, device=torch.device("cpu"))
        p2, v2 = loaded_model.eval().predict_single(s, device=torch.device("cpu"))
        assert np.allclose(p1, p2, atol=1e-6)
        assert v1 == pytest.approx(v2, abs=1e-6)

        # Replay buffer persistence
        buf = ReplayBuffer(capacity=100, board_size=5, seed=1)
        planes = encode_state(s)
        mask = encode_legal_mask(s)
        pol = np.zeros(gcfg.action_space_size, dtype=np.float32)
        pol[0] = 1.0
        buf.add(planes, pol, mask, 1.0)
        buf_path = buf.save(tmp_path / "buf.npz")
        buf2 = ReplayBuffer.load(buf_path)
        assert len(buf2) == 1


class TestEndToEndTrainingAndResumption:
    def test_self_play_value_target_perspective_alternates(self) -> None:
        gcfg = GameConfig(board_size=4, walls_per_player=2, max_plies=30)
        ncfg = NetworkConfig.from_preset("tiny", board_size=4)
        model = DetourResNet(ncfg).to("cpu").eval()
        samples, stats = generate_self_play_games_batched(
            model,
            gcfg,
            num_games=2,
            mcts_simulations=10,
            batch_games=2,
            temp_threshold_ply=4,
            device=torch.device("cpu"),
            seed=99,
        )
        assert stats.games_completed == 2
        assert len(samples) > 0
        for planes, pol, mask, val in samples:
            assert val in (-1.0, 0.0, 1.0)
            assert pol.sum() == pytest.approx(1.0, abs=1e-5)
            assert np.all(pol[~mask] == 0.0)

    def test_bounded_end_to_end_training_smoke_and_resume(self, tmp_path: Path) -> None:
        """Bounded smoke test running full GPU/CPU self-play -> AMP train -> eval -> save -> resume."""
        cfg = get_training_profile("smoke_test", board_size=5)
        cfg.iterations = 1
        cfg.games_per_iteration = 4
        cfg.mcts_simulations = 12
        cfg.train_steps_per_iteration = 6
        cfg.eval_games = 2
        cfg.eval_simulations = 10

        run_dir = tmp_path / "smoke_run"
        trainer = SelfPlayTrainer(cfg, run_dir)
        res1 = trainer.run()

        assert res1.iterations_completed == 1
        assert res1.total_games == 4
        assert res1.total_train_steps == 6
        assert res1.latest_checkpoint.exists()
        assert res1.best_checkpoint.exists()
        assert (run_dir / "replay_buffer.npz").exists()
        assert (run_dir / "metrics.json").exists()
        assert len(res1.metrics_history) == 1
        assert np.isfinite(res1.metrics_history[0]["policy_loss"])
        assert np.isfinite(res1.metrics_history[0]["value_loss"])

        # Load checkpoint into V4 and verify it is now marked TRAINED
        v4 = NeuralMCTSAgent(checkpoint_path=res1.latest_checkpoint, default_simulations=12)
        assert v4.is_trained is True
        dec = v4.select_action(GameState.initial(cfg.make_game_config()))
        assert dec.is_untrained_model is False

        # Resume training for +1 additional iteration
        trainer2 = SelfPlayTrainer(cfg, run_dir, resume_from=res1.latest_checkpoint)
        assert trainer2.iteration == 1
        assert trainer2.total_games == 4
        assert len(trainer2.replay_buffer) > 0
        res2 = trainer2.run(additional_iterations=1)
        assert res2.iterations_completed == 2
        assert res2.total_games == 8
        assert res2.total_train_steps == 12
        assert len(res2.metrics_history) == 2

    def test_neural_inference_profiler_cpu_and_cuda(self) -> None:
        prof = profile_neural_inference(board_size=7, batch_sizes=(1, 16), iterations=5)
        assert "cpu" in prof["results"]
        if torch.cuda.is_available():
            assert "cuda" in prof["results"]
