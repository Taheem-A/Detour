"""Regression and end-to-end coverage for guided neural research workflows."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from detour.agents.base import ProofStatus, SearchBudget
from detour.agents.v4_neural_mcts import NeuralMCTSAgent
from detour.engine import Action, Direction, GameConfig, GameState
from detour.neural.checkpoint import CheckpointMetadata, inspect_checkpoint, save_checkpoint
from detour.neural.competency import competency_cases
from detour.neural.encoding import encode_legal_mask
from detour.neural.experiment import Opponent, position_key
from detour.neural.expert import generate_expert_dataset, load_expert_dataset, pretrain_expert
from detour.neural.gauntlet import evaluate_gauntlet
from detour.neural.mixed import generate_mixed_games
from detour.neural.model_selection import checkpoint_retention, promote_candidate, PromotionCriteria
from detour.neural.network import DetourResNet, NetworkConfig
from detour.neural.profiles import TrainingConfig
from detour.neural.puct import PUCTNode, backpropagate, expand, root_noise
from detour.neural.self_play import generate_self_play_games_batched
from detour.neural.trainer import SelfPlayTrainer


@pytest.fixture(autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_goal_and_defensive_wall_override_extreme_bad_priors(monkeypatch):
    model = DetourResNet(NetworkConfig.from_preset("tiny", 7))
    def predict(states, device=None):
        probs = np.zeros((len(states), model.config.action_space_size), dtype=np.float32)
        for i, state in enumerate(states):
            legal = state.legal_action_indices()
            if legal:
                probs[i, legal[-1]] = 1.0
        return probs, np.full(len(states), 0.9)
    monkeypatch.setattr(model, "predict_batch", predict)
    monkeypatch.setattr(model, "predict_single", lambda state, device=None:
                        (predict([state])[0][0], 0.9))
    agent = NeuralMCTSAgent(model=model, device="cpu", seed=1, tactical_search=True)
    for case in competency_cases(symmetries=True):
        if case.name.startswith(("immediate_win", "straight_jump", "conditional_diagonal",
                                 "mandatory_defense")):
            decision, policy = agent.search_with_policy(case.state, budget=SearchBudget(max_simulations=1))
            index = case.state.codec.encode(decision.action)
            assert index in case.expected
            assert policy[index] > 0
            assert np.all(policy[~encode_legal_mask(case.state)] == 0)
            if case.expected_value == 1:
                assert decision.proof_status is ProofStatus.PROVEN_WIN
                assert decision.value_estimate == 1
                assert decision.simulations == 0


def test_lazy_expansion_and_value_perspectives():
    for first in (0, 1):
        state = GameState.initial(GameConfig(5, 2, 20, starting_player=first))
        root = PUCTNode(state)
        probs = encode_legal_mask(state).astype(np.float64)
        expand(root, probs, np.random.default_rng(1))
        assert all(child._state is None for child in root.children)
        child = root.children[0]
        assert child.state == state.apply_action_index(child.action_idx)
        assert child.state is child._state
        expand(child, encode_legal_mask(child.state).astype(float), np.random.default_rng(1))
        leaf = child.children[0]
        assert leaf.state.current_player == first
        backpropagate(leaf, 1 if first == 0 else -1)
        assert root.visits == child.visits == leaf.visits == 1
        assert child.q_value == 1 and leaf.q_value == -1
        assert all(sibling._state is None for sibling in root.children[1:])


def test_stratified_noise_preserves_both_action_classes():
    legal = GameState.initial(GameConfig()).legal_action_indices()
    rng = np.random.default_rng(11)
    noise = root_noise(legal, rng, 0.3, "action_type")
    move = np.asarray(legal) < 8
    assert np.isclose(noise[move].sum(), 0.5)
    assert np.isclose(noise[~move].sum(), 0.5)
    assert np.isclose(root_noise((0, 1), rng, 0.3, "action_type").sum(), 1)


@pytest.mark.parametrize("tactical", [False, True])
def test_single_leaf_production_and_lockstep_training_policy_agree(tactical):
    cfg = GameConfig(3, 1, 6)
    agent = NeuralMCTSAgent(board_size=3, architecture_preset="tiny", device="cpu", seed=9,
                            eval_batch_size=1, tactical_search=tactical, default_time_limit_s=None)
    state = GameState.initial(cfg)
    decision, policy = agent.search_with_policy(state, budget=SearchBudget(max_simulations=5))
    samples, stats = generate_self_play_games_batched(
        agent.model, cfg, num_games=1, mcts_simulations=5, batch_games=1,
        temp_threshold_ply=0, dirichlet_epsilon=0, seed=9, tactical_search=tactical)
    assert stats.games_completed == 1
    np.testing.assert_allclose(samples[0][1], policy)
    assert decision.action in state.legal_actions()


def test_expert_dataset_supervised_and_mixed_resume(tmp_path):
    cfg = GameConfig(3, 1, 8)
    dataset = tmp_path / "expert.npz"
    manifest = generate_expert_dataset(dataset, cfg, families=3, opening_plies=2,
                                       seed=14, depth=1, max_nodes=30)
    config, train, validation, loaded = load_expert_dataset(dataset)
    assert config == cfg and loaded["stats"] == manifest["stats"]
    assert len(train) + len(validation) == manifest["stats"]["positions"]
    assert set(g["family"] for g in manifest["games"] if g["split"] == "train").isdisjoint(
        g["family"] for g in manifest["games"] if g["split"] == "validation")
    with np.load(dataset, allow_pickle=False) as data:
        broken = {key: data[key] for key in data.files}
    broken["values"][0] = 0.5
    np.savez(tmp_path / "bad.npz", **broken)
    with pytest.raises(ValueError, match="perspective"):
        load_expert_dataset(tmp_path / "bad.npz")

    output = tmp_path / "supervised"
    metrics = pretrain_expert(dataset, output, architecture="tiny", epochs=1,
                              steps=2, batch_size=8, device="cpu", seed=4)
    assert metrics["history"][0]["updates"] == 2
    weights = output / "best_validation.pt"
    assert inspect_checkpoint(weights).is_trained

    training = TrainingConfig(board_size=3, walls_per_player=1, max_plies=8,
                              architecture_preset="tiny", iterations=1, games_per_iteration=2,
                              mcts_simulations=2, replay_buffer_capacity=30, train_steps_per_iteration=1,
                              batch_size=8, device="cpu", seed=4, eval_interval=0,
                              opponent_pool={"v0": 1}, tactical_search=True,
                              root_noise_mode="action_type", mixed_opening_plies=1)
    trainer = SelfPlayTrainer(training, tmp_path / "mixed", initialize_from=weights)
    assert trainer.total_train_steps == 0 and len(trainer.replay_buffer) == 0
    result = trainer.run()
    meta = inspect_checkpoint(result.latest_checkpoint)
    assert meta.initialization["kind"] == "weights_only"
    stats = meta.metrics_history[-1]["generation_provenance"]
    assert stats["opponents"]["v0"]["games"] == 2
    assert stats["opponents"]["v0"]["learner_samples"] == len(trainer.replay_buffer)
    restored = SelfPlayTrainer(training, result.run_dir, resume_from=result.latest_checkpoint)
    assert len(restored.replay_buffer) == len(trainer.replay_buffer)
    restored.run(additional_iterations=1)
    training.opponent_pool = {"self": 1}
    with pytest.raises(ValueError, match="Incompatible exact resume"):
        SelfPlayTrainer(training, result.run_dir, resume_from=result.latest_checkpoint)


def test_mixed_opponent_samples_are_learner_only():
    cfg = GameConfig(3, 0, 5)
    model = DetourResNet(NetworkConfig.from_preset("tiny", 3))
    samples, stats = generate_mixed_games(model, cfg, pool={"current": 1}, num_games=2,
                                          simulations=2, seed=21, device=torch.device("cpu"),
                                          opening_plies=0, dirichlet_epsilon=0)
    offset = 0
    for game in stats.provenance["games"]:
        count = game["learner_samples"]
        for planes, policy, mask, value in samples[offset:offset + count]:
            assert int(planes[8, 0, 0] == 0) == game["learner_side"]
            expected = 0 if game["outcome"] == "DRAW" else (
                1 if game["outcome"] == f"WIN_P{game['learner_side']}" else -1)
            assert value == expected
            assert np.isclose(policy.sum(), 1) and not policy[~mask].any()
        offset += count
    assert offset == len(samples)
    assert stats.provenance["snapshots"]["current"]


def test_gauntlet_paired_openings_and_seeded_trace_reproducibility():
    cfg = GameConfig(3, 1, 6)
    settings = dict(budgets=(2,), depth=1, families=2, opening_plies=2,
                    seed=26, device="cpu", competency=False, batch_size=1)
    candidates = [Opponent.parse("v4")]
    opponents = [Opponent.parse("v0")]
    a = evaluate_gauntlet(candidates, opponents, cfg, **settings)
    b = evaluate_gauntlet(candidates, opponents, cfg, **settings)
    left = a["budgets"][0]["models"]["v4"]
    right = b["budgets"][0]["models"]["v4"]
    assert [(g["family"], g["candidate_side"], g["trace"]) for g in left["games"]] == [
        (g["family"], g["candidate_side"], g["trace"]) for g in right["games"]]
    assert left["overall"]["opening_families"] == 2
    assert left["overall"]["games"] == 4
    assert left["overall"]["paired_bootstrap_95"] is None
    assert left["overall"]["wins"] + left["overall"]["draws"] + left["overall"]["losses"] == 4
    assert {g["candidate_side"] for g in left["games"]} == {0, 1}


def test_cleanup_protects_latest_matching_replay_and_archives(tmp_path):
    cfg = TrainingConfig(board_size=3, walls_per_player=0, max_plies=4, architecture_preset="tiny",
                         games_per_iteration=2, mcts_simulations=1, iterations=3,
                         replay_buffer_capacity=32, train_steps_per_iteration=1, batch_size=4,
                         eval_interval=0, device="cpu")
    trainer = SelfPlayTrainer(cfg, tmp_path / "managed")
    run = trainer.run().run_dir
    latest_generation = inspect_checkpoint(run / "latest.pt").replay_generation
    preview = checkpoint_retention(run, every=2, protected=["iter_0001.pt"])
    paths = {row["name"] for row in preview["files"]}
    assert "iter_0003.pt" in paths
    assert "iter_0001.pt" not in paths and "iter_0002.pt" not in paths
    assert f"replay_{latest_generation}.npz" not in paths
    assert all((run / name).exists() for name in paths)
    checkpoint_retention(run, every=2, protected=["iter_0001.pt"], apply=True)
    assert (run / "latest.pt").exists() and (run / f"replay_{latest_generation}.npz").exists()
    assert not (run / "iter_0003.pt").exists()
    SelfPlayTrainer(cfg, run, resume_from=run / "latest.pt")
    (run / "retention_managed.json").unlink()
    with pytest.raises(ValueError, match="only for runs created"):
        checkpoint_retention(run, apply=True)


def test_champion_requires_competent_reference_and_head_to_head_evidence(tmp_path):
    import hashlib
    model = DetourResNet(NetworkConfig.from_preset("tiny", 3))
    path = save_checkpoint(tmp_path / "candidate.pt", model,
                           CheckpointMetadata(model.config, GameConfig(3), is_trained=True))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    opponent = {"opening_families": 12, "score_rate": 0.75, "paired_bootstrap_95": [0.6, 0.9]}
    report = {"format": 1, "candidates": {"c": {"path": str(path), "sha256": digest}},
              "opponents": {"v1": {"agent_id": "v1"}, "v2": {"agent_id": "v2"}},
              "budgets": [{"budget": {"simulations": 48}, "models": {"c": {
                  "per_opponent": {"v1": dict(opponent), "v2": dict(opponent)},
                  "competency": {"action_passed": 30, "action_total": 32}}}}]}
    report_path = tmp_path / "gauntlet.json"
    report_path.write_text(json.dumps(report), encoding="utf-8")
    champion = tmp_path / "champion"
    assert promote_candidate(report_path, "c", champion)["eligible"]
    assert not champion.exists()
    result = promote_candidate(report_path, "c", champion, apply=True)
    assert result["promoted"] and Path(result["checkpoint"]).is_file()
    manifest = json.loads((champion / "champion.json").read_text())
    assert manifest["sha256"] == digest
    assert not promote_candidate(report_path, "c", champion)["eligible"]
    report["budgets"][0]["models"]["c"]["per_opponent"]["v1"]["score_rate"] = 0.0
    report_path.write_text(json.dumps(report), encoding="utf-8")
    assert not promote_candidate(report_path, "c", tmp_path / "no_champion")["eligible"]



def test_replay_rejects_inconsistent_cursor_and_missing_generation_rng(tmp_path):
    from detour.neural.encoding import encode_state
    from detour.neural.replay_buffer import ReplayBuffer
    state = GameState.initial(GameConfig(3, 1, 8))
    buffer = ReplayBuffer(8, 3)
    mask = encode_legal_mask(state)
    policy = mask.astype(np.float32) / mask.sum()
    buffer.add(encode_state(state), policy, mask, 0)
    path = buffer.save(tmp_path / "replay.npz", generation="123")
    with np.load(path, allow_pickle=False) as data:
        fields = {key: data[key] for key in data.files}
    fields["cursor"] = np.int32(6)
    np.savez(tmp_path / "bad_cursor.npz", **fields)
    with pytest.raises(ValueError, match="ring metadata"):
        ReplayBuffer.load(tmp_path / "bad_cursor.npz", expected_generation="123")
    fields["cursor"] = np.int32(1)
    fields.pop("rng_state")
    np.savez(tmp_path / "bad_rng.npz", **fields)
    with pytest.raises(ValueError, match="sampling RNG"):
        ReplayBuffer.load(tmp_path / "bad_rng.npz", expected_generation="123")


def test_external_opponent_checkpoint_is_pinned(tmp_path):
    from detour.neural.mixed import pin_checkpoint_opponents
    cfg = GameConfig(3, 1, 6)
    model = DetourResNet(NetworkConfig.from_preset("tiny", 3))
    path = save_checkpoint(tmp_path / "opponent.pt", model, CheckpointMetadata(model.config, cfg))
    pool, fingerprints = pin_checkpoint_opponents({f"history={path}": 1})
    with torch.no_grad():
        next(model.parameters()).add_(1)
    save_checkpoint(path, model, CheckpointMetadata(model.config, cfg))
    with pytest.raises(ValueError, match="checkpoint changed"):
        generate_mixed_games(model, cfg, pool=pool, num_games=1, simulations=1, seed=3,
                             device=torch.device("cpu"), expected_fingerprints=fingerprints)
