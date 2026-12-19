"""Expert replay invariants, exact resume and strategic selection."""

from dataclasses import replace
from pathlib import Path
import hashlib

import numpy as np
import pytest
import torch

from detour.engine import GameConfig
from detour.neural.anchored import ExpertReplay, SourcedReplay
from detour.neural.expert import generate_expert_dataset
from detour.neural.model_selection import compare_to_expert
from detour.neural.profiles import TrainingConfig
from detour.neural.trainer import SelfPlayTrainer


@pytest.fixture
def anchored_config(tmp_path):
    dataset = tmp_path / "expert.npz"
    cfg = GameConfig(3, 1, 8)
    generate_expert_dataset(dataset, cfg, families=3, opening_plies=2, seed=14,
                            depth=1, max_nodes=30)
    return TrainingConfig(board_size=3, walls_per_player=1, max_plies=8, architecture_preset="tiny",
                          iterations=3, schedule_iterations=3, games_per_iteration=2,
                          mcts_simulations=2, replay_buffer_capacity=16, batch_size=10,
                          train_steps_per_iteration=2, eval_interval=0, device="cpu",
                          expert_dataset=str(dataset), replay_proportions={
                              "expert": .4, "self_play": .3, "competent": .3},
                          opponent_pool={"self": .5, "v0": .5}, mixed_opening_plies=1,
                          diagnostic_interval=1)


def test_immutable_expert_and_sampling_fallback(anchored_config, tmp_path):
    cfg = anchored_config
    expert = ExpertReplay(cfg)
    replay = SourcedReplay(cfg, expert)
    assert len(expert.train) == replay.sizes()["expert"]
    original = replay.buffers["expert"].snapshot()["policies"].copy()
    replay.extend_generation([expert.validation[0], expert.train[0]], None)
    assert replay.rejected_validation == 1
    assert replay.sizes()["self_play"] == 1
    replay.sample_batch(10, augment_symmetry=False)
    assert replay.last_counts == {"expert": 6, "self_play": 4, "competent": 0, "historical": 0, "exact": 0}
    for _ in range(30):
        replay.extend_generation([expert.train[0], expert.train[1]], {
            "games": [{"opponent": "self", "learner_samples": 1},
                      {"opponent": "v0", "learner_samples": 1}]})
    assert replay.sizes()["self_play"] == cfg.replay_buffer_capacity
    assert replay.sizes()["expert"] == len(expert.train)
    np.testing.assert_array_equal(original, replay.buffers["expert"].snapshot()["policies"])
    planes, policies, masks, values = replay.sample_batch(10)
    assert replay.last_counts == {"expert": 4, "self_play": 3, "competent": 3, "historical": 0, "exact": 0}
    assert not policies[~masks].any()
    assert np.allclose(policies.sum(1), 1)
    assert set(values) <= {-1., 0., 1.}
    assert all(plane.tobytes() not in expert.forbidden for plane in planes)
    path = tmp_path / "replay.npz"
    replay.save(path, generation="test")
    restored = SourcedReplay(cfg, expert)
    restored.restore(path, "test")
    for expected, actual in zip(replay.sample_batch(10), restored.sample_batch(10)):
        np.testing.assert_array_equal(expected, actual)
    with pytest.raises(ValueError, match="generation"):
        restored.restore(path, "wrong")
    from detour.neural.anchored import validate_online_row
    plane, policy, mask, value = expert.train[0]
    bad_mask = mask.copy()
    bad_mask[np.flatnonzero(~mask)[0]] = True
    with pytest.raises(ValueError, match="legal mask"):
        validate_online_row(plane, bad_mask, value, cfg.make_game_config())


def test_exact_resume_optimizer_scheduler_and_sources(anchored_config, tmp_path):
    cfg = anchored_config
    uninterrupted = SelfPlayTrainer(replace(cfg), tmp_path / "full")
    uninterrupted.run()
    interrupted = SelfPlayTrainer(replace(cfg), tmp_path / "split")
    first = interrupted.run(additional_iterations=1)
    from detour.neural.checkpoint import inspect_checkpoint
    from detour.neural.diagnostics import replay_diagnostics
    diagnosed = replay_diagnostics(first.latest_checkpoint, inspect_checkpoint(first.latest_checkpoint))
    assert diagnosed["expert_provenance"]["training_positions"] == len(interrupted._expert.train)
    assert set(diagnosed["online_sources"]) == {"self_play", "competent"}
    resume = SelfPlayTrainer(replace(interrupted.config), first.run_dir, resume_from=first.latest_checkpoint)
    resume.run(additional_iterations=2)
    assert resume.total_train_steps == uninterrupted.total_train_steps
    assert resume.scheduler.state_dict() == uninterrupted.scheduler.state_dict()
    assert resume.optimizer.param_groups[0]["lr"] == cfg.min_learning_rate
    for name, expected in uninterrupted.model.state_dict().items():
        torch.testing.assert_close(resume.model.state_dict()[name], expected, rtol=0, atol=0)
    assert resume.metrics_history[-1]["replay_batch_draws"] == uninterrupted.metrics_history[-1]["replay_batch_draws"]
    for expected, actual in zip(uninterrupted.replay_buffer.sample_batch(10),
                                resume.replay_buffer.sample_batch(10)):
        np.testing.assert_array_equal(expected, actual)
    with pytest.raises(ValueError, match="Incompatible exact resume"):
        SelfPlayTrainer(replace(resume.config, expert_value_weight=.5), first.run_dir,
                        resume_from=resume.output_dir / "latest.pt")
    dataset = Path(cfg.expert_dataset)
    with dataset.open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="fingerprint"):
        SelfPlayTrainer(replace(resume.config), first.run_dir, resume_from=resume.output_dir / "latest.pt")


def test_learning_rate_configuration_and_constant_schedule(anchored_config, tmp_path):
    with pytest.raises(ValueError, match="Learning rates"):
        SelfPlayTrainer(replace(anchored_config, learning_rate=1e-5), tmp_path / "invalid")
    cfg = replace(anchored_config, learning_rate_schedule="constant", learning_rate=1e-4,
                  min_learning_rate=1e-5)
    trainer = SelfPlayTrainer(cfg, tmp_path / "constant")
    trainer.run(additional_iterations=1)
    assert trainer.optimizer.param_groups[0]["lr"] == 1e-4


def test_explicit_legacy_historical_source(anchored_config, tmp_path):
    cfg = anchored_config
    legacy = replace(cfg, expert_dataset=None, replay_proportions=None, diagnostic_interval=0)
    previous = SelfPlayTrainer(legacy, tmp_path / "historical")
    checkpoint = previous.run(additional_iterations=1).latest_checkpoint
    config = replace(cfg, historical_checkpoint=str(checkpoint), replay_proportions={"historical": 1})
    replay = SourcedReplay(config, ExpertReplay(config))
    assert replay.sizes()["historical"] > 0
    assert config.historical_fingerprints
    replay.sample_batch(10)
    assert replay.last_counts["historical"] == 10
    snapshot = tmp_path / "historical.npz"
    replay.save(snapshot, generation="historical")
    restored = SourcedReplay(replace(config), ExpertReplay(config))
    restored.restore(snapshot, "historical")
    for expected, actual in zip(replay.sample_batch(10), restored.sample_batch(10)):
        np.testing.assert_array_equal(expected, actual)
    with pytest.raises(ValueError, match="fingerprint"):
        SourcedReplay(replace(config, historical_fingerprints={"checkpoint": "bad"}), ExpertReplay(config))


def test_strategic_regression_blocks_tactical_improvement(tmp_path):
    identities = {}
    for label in ("expert", "candidate"):
        path = tmp_path / f"{label}.pt"
        path.write_bytes(label.encode())
        identities[label] = {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    refs = ("v1", "v2", "v3")
    models = {}
    for label in identities:
        records = [{"opponent": opponent, "family": str(family), "candidate_side": side,
                    "result": "draw" if label == "expert" else "loss"}
                   for family in range(12) for side in (0, 1) for opponent in (*refs, "expert")]
        for row in records:
            if row["opponent"] == "expert":
                row["result"] = "win"
        models[label] = {"games": records, "competency": {
            "action_passed": 36 if label == "candidate" else 32, "action_total": 36},
            "per_opponent": {"expert": {"opening_families": 12, "score_rate": .9,
                                        "paired_bootstrap_95": [.8, 1.]}}}
    report = {"format": 1, "candidates": identities,
              "opponents": {**{label: {"agent_id": label} for label in refs},
                            "expert": {"agent_id": "v4", "sha256": identities["expert"]["sha256"]}},
              "budgets": [{"budget": {"simulations": 96}, "models": models}]}
    decision = compare_to_expert(report, "candidate", "expert")
    assert decision["selected"] == "expert" and not decision["eligible"]
    for row in models["candidate"]["games"]:
        row["result"] = "win"
    assert compare_to_expert(report, "candidate", "expert")["eligible"]


def test_exact_source_reverifies_and_resumes(anchored_config, tmp_path):
    import json
    from detour.neural.exact_data import generate_exact_dataset, load_exact_dataset
    cfg = anchored_config
    path = tmp_path / "exact.json"
    manifest = generate_exact_dataset(path, cfg.make_game_config(), count=12, seed=17)
    rows = load_exact_dataset(path, cfg.make_game_config())
    assert len(rows) == 12
    config = replace(cfg, exact_dataset=str(path), replay_proportions={"expert": .4, "exact": .6})
    trainer = SelfPlayTrainer(config, tmp_path / "exact_training")
    result = trainer.run(additional_iterations=1)
    assert trainer.metrics_history[0]["replay_batch_draws"]["exact"] == 12
    restored = SelfPlayTrainer(replace(trainer.config), result.run_dir, resume_from=result.latest_checkpoint)
    for expected, actual in zip(trainer.replay_buffer.sample_batch(10), restored.replay_buffer.sample_batch(10)):
        np.testing.assert_array_equal(expected, actual)
    manifest["records"][0]["value"] = .5
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="Unverified"):
        load_exact_dataset(path, cfg.make_game_config())
