"""Separate policy agreement, value calibration and parameter drift diagnostics."""

from __future__ import annotations

import numpy as np
import torch


@torch.no_grad()
def predictions(model, samples, device, batch_size=256):
    model.eval()
    policies, values = [], []
    for offset in range(0, len(samples), batch_size):
        batch = samples[offset:offset + batch_size]
        planes, _, masks, _ = zip(*batch)
        x = torch.from_numpy(np.stack(planes)).to(device)
        m = torch.from_numpy(np.stack(masks)).to(device)
        logits, value = model(x)
        policies.append(model.masked_probs(logits, m).cpu().numpy())
        values.append(value.float().cpu().numpy())
    return np.concatenate(policies), np.concatenate(values)


def policy_value_metrics(model, samples, device, reference=None, batch_size=256):
    p, v = predictions(model, samples, device, batch_size)
    targets = np.stack([sample[1] for sample in samples])
    outcomes = np.asarray([sample[3] for sample in samples])
    # Walls spent is a consistent game phase across differing trace lengths.
    wall_remaining = np.asarray([sample[0][6:8, 0, 0].mean() for sample in samples])
    logp = np.log(np.maximum(p, 1e-12))
    result = {
        "positions": len(samples),
        "policy_loss": float(-(targets * logp).sum(1).mean()),
        "top1_agreement": float((targets.argmax(1) == p.argmax(1)).mean()),
        "value_mse": float(np.mean((v - outcomes) ** 2)),
        "value_mae": float(np.mean(np.abs(v - outcomes))),
        "value_mean": float(v.mean()),
        "target_value_mean": float(outcomes.mean()),
        "value_sign_agreement": float((np.where(abs(v) <= .25, 0, np.sign(v)) == outcomes).mean()),
        "policy_entropy": float((-p * logp).sum(1).mean()),
        "target_entropy": float((-targets * np.log(np.maximum(targets, 1e-12))).sum(1).mean()),
        "move_mass": float(p[:, :8].sum(1).mean()),
        "target_move_mass": float(targets[:, :8].sum(1).mean()),
        "value_by_phase": {},
        "calibration": [],
        "outcomes": {str(label): int((outcomes == label).sum()) for label in (-1, 0, 1)},
    }
    if reference is not None:
        ref_p, ref_v = reference
        result["expert_policy_kl"] = float((ref_p * (np.log(np.maximum(ref_p, 1e-12)) - logp)).sum(1).mean())
        result["expert_policy_top1_agreement"] = float((p.argmax(1) == ref_p.argmax(1)).mean())
        result["expert_value_prediction_mse"] = float(np.mean((v - ref_v) ** 2))
    for name, mask in (("early", wall_remaining >= 2/3),
                       ("middle", (wall_remaining < 2/3) & (wall_remaining > 1/3)),
                       ("late", wall_remaining <= 1/3)):
        if mask.any():
            result["value_by_phase"][name] = {"count": int(mask.sum()),
                "mse": float(np.mean((v[mask] - outcomes[mask]) ** 2)),
                "target_mean": float(outcomes[mask].mean()), "prediction_mean": float(v[mask].mean())}
    for low, high in zip(np.linspace(-1, 1, 6)[:-1], np.linspace(-1, 1, 6)[1:]):
        mask = (v >= low) & ((v < high) if high < 1 else (v <= high))
        if mask.any():
            result["calibration"].append({"range": [float(low), float(high)], "count": int(mask.sum()),
                "prediction_mean": float(v[mask].mean()), "outcome_mean": float(outcomes[mask].mean())})
    return result


def parameter_delta(model, reference):
    """Relative L2 drift for shared tower and each head (parameters, excluding BN buffers)."""
    groups = {}
    for name, parameter in model.named_parameters():
        group = "policy" if name.startswith("policy_") else "value" if name.startswith("value_") else "shared"
        before = reference[name].to(parameter.device)
        delta = float((parameter.detach() - before).square().sum())
        norm = float(before.square().sum())
        sums = groups.setdefault(group, [0., 0.])
        sums[0] += delta
        sums[1] += norm
    return {group: (delta / max(norm, 1e-20)) ** .5 for group, (delta, norm) in groups.items()}


def audit_checkpoints(dataset, checkpoints, *, device="auto", simulations=96):
    """Evaluate frozen checkpoints on the same validation rows and tactical cases."""
    from pathlib import Path
    from detour.agents.v4_neural_mcts import NeuralMCTSAgent
    from detour.neural.checkpoint import load_checkpoint
    from detour.neural.competency import evaluate_competency
    from detour.neural.expert import load_expert_dataset
    from detour.neural.network import resolve_torch_device
    from detour.neural.anchored import file_sha

    device = resolve_torch_device(device)
    dataset_sha = file_sha(dataset)
    config, _, validation, manifest = load_expert_dataset(dataset)
    if file_sha(dataset) != dataset_sha:
        raise ValueError("Dataset changed during audit.")
    report = {"dataset_sha256": dataset_sha, "dataset_stats": manifest["stats"],
              "device": str(device), "simulations": simulations, "checkpoints": {}}
    reference = parameters = None
    for label, source in checkpoints.items():
        model, meta, payload = load_checkpoint(source, device=device)
        if meta.game_config != config:
            raise ValueError(f"Checkpoint {label} uses a different game configuration.")
        if reference is None:
            reference = predictions(model, validation, device)
            parameters = {name: p.detach().cpu().clone() for name, p in model.named_parameters()}
        metrics = policy_value_metrics(model, validation, device, reference)
        agent = NeuralMCTSAgent(model=model, device=device, is_trained=meta.is_trained,
                               tactical_search=True, default_time_limit_s=None)
        tactics = evaluate_competency(agent, simulations=simulations)
        exact_values = [row for row in tactics["records"] if row["expected_value"] is not None]
        exact_mse = float(np.mean([(row["value"] - row["expected_value"]) ** 2 for row in exact_values]))
        report["checkpoints"][label] = {
            "path": str(Path(source).resolve()), "sha256": file_sha(source),
            "iteration": meta.iteration, "updates": meta.total_train_steps,
            "has_optimizer": payload["optimizer_state_dict"] is not None,
            "validation": metrics, "relative_parameter_change": parameter_delta(model, parameters),
            "tactical": tactics, "exact_value_mse": exact_mse,
        }
        print(f"{label}: agreement {metrics['top1_agreement']:.3f}, value MSE {metrics['value_mse']:.3f}, "
              f"expert KL {metrics['expert_policy_kl']:.3f}", flush=True)
    return report


def inspect_legacy_replay(checkpoint):
    """Measure source/outcome/phase target shift from the saved legacy replay and traces."""
    from collections import Counter
    from pathlib import Path
    from detour.engine.types import MOVE_ACTION_COUNT
    from detour.neural.checkpoint import inspect_checkpoint
    from detour.neural.experiment import opening_state
    from detour.neural.encoding import encode_state, encode_legal_mask
    from detour.neural.replay_buffer import ReplayBuffer

    path = Path(checkpoint)
    meta = inspect_checkpoint(path)
    generation = meta.replay_generation
    replay = ReplayBuffer.load(path.parent / f"replay_{generation}.npz", expected_generation=generation)
    arrays = replay.snapshot()
    labels, states, outcomes = [], [], []
    for record in meta.metrics_history:
        for game in record["generation_provenance"]["games"]:
            state = opening_state(meta.game_config, game["seed"], meta.training_config["mixed_opening_plies"])
            learner_positions = []
            for action in game["actions"]:
                if game["opponent"] == "self" or state.current_player == game["learner_side"]:
                    learner_positions.append(state)
                state = state.apply_action_index(action)
            if not state.is_terminal or state.outcome.name != game["outcome"]:
                raise ValueError("Mixed game trace disagrees with recorded outcome.")
            if len(learner_positions) != game["learner_samples"]:
                raise ValueError("Mixed game trace disagrees with recorded learner count.")
            labels.extend([game["opponent"]] * len(learner_positions))
            states.extend(learner_positions)
            outcomes.extend(state.terminal_value_for(position.current_player) for position in learner_positions)
    if len(states) != len(replay) or len(replay) == replay.capacity:
        raise ValueError("Trace audit requires the original un-evicted replay.")
    if (not np.array_equal(outcomes, arrays["values"])
            or not all(np.array_equal(encode_state(s), plane) and np.array_equal(encode_legal_mask(s), mask)
                       for s, plane, mask in zip(states, arrays["planes"], arrays["masks"]))):
        raise ValueError("Reconstructed replay states, legal masks or active-player outcomes disagree.")
    labels = np.asarray(labels)
    values = arrays["values"]
    policies = arrays["policies"]
    wall_remaining = arrays["planes"][:, 6:8, 0, 0].mean(1)
    entropy = -(policies * np.log(np.maximum(policies, 1e-12))).sum(1)
    result = {"positions": len(replay), "verified_reconstructed": len(states),
              "by_source": {}, "draws_per_final_buffer_row": meta.total_train_steps * meta.training_config["batch_size"] / len(replay)}
    for source in ["all", *sorted(set(labels))]:
        select = np.ones(len(labels), dtype=bool) if source == "all" else labels == source
        result["by_source"][source] = {
            "positions": int(select.sum()),
            "outcomes": dict(Counter(str(int(v)) for v in values[select])),
            "mean_target_entropy": float(entropy[select].mean()),
            "movement_target_mass": float(policies[select, :MOVE_ACTION_COUNT].sum(1).mean()),
            "wall_phase_counts": {"early": int((select & (wall_remaining >= 2/3)).sum()),
                                  "middle": int((select & (wall_remaining < 2/3) & (wall_remaining > 1/3)).sum()),
                                  "late": int((select & (wall_remaining <= 1/3)).sum())},
        }
    return result


def probe_search(expert, mixed_checkpoint, *, device="auto", count=24, seed=81):
    """Matched realized positions: compare noisy training and deterministic evaluation targets,
    and measure agreement with a competent heuristic action. The heuristic is a proxy only.
    """
    from detour.agents.base import SearchBudget
    from detour.agents.v1_heuristic import HeuristicAgent
    from detour.agents.v4_neural_mcts import NeuralMCTSAgent
    from detour.neural.checkpoint import load_checkpoint
    from detour.neural.experiment import opening_state
    from detour.neural.network import resolve_torch_device

    dev = resolve_torch_device(device)
    model, meta, _ = load_checkpoint(mixed_checkpoint, device=dev)
    expert_model, expert_meta, _ = load_checkpoint(expert, device=dev)
    if expert_meta.game_config != meta.game_config:
        raise ValueError("Search probe models must share game rules.")
    settings = meta.training_config
    rng = np.random.default_rng(seed)
    games = [game for record in meta.metrics_history for game in record["generation_provenance"]["games"]]
    positions = []
    for index in rng.choice(len(games), size=min(count, len(games)), replace=False):
        game = games[index]
        state = opening_state(meta.game_config, game["seed"], settings["mixed_opening_plies"])
        candidates = []
        for action in game["actions"]:
            if game["opponent"] == "self" or state.current_player == game["learner_side"]:
                candidates.append(state)
            state = state.apply_action_index(action)
        positions.append(candidates[int(rng.integers(len(candidates)))])
    rows = []
    for index, state in enumerate(positions):
        teacher_action = state.codec.encode(HeuristicAgent().select_action(state).action)
        expert_prior, _ = expert_model.predict_single(state, dev)
        for label, net in (("expert", expert_model), ("mixed", model)):
            raw, estimate = net.predict_single(state, dev)
            record = {"model": label, "state": state.to_dict(), "raw_value": estimate,
                      "raw_v1_agreement": int(raw.argmax() == teacher_action),
                      "raw_policy_kl_from_expert": float(np.sum(expert_prior * (
                          np.log(np.maximum(expert_prior, 1e-12)) - np.log(np.maximum(raw, 1e-12)))))}
            for mode, sims, noise, tactics in (("training", settings["mcts_simulations"], True, True),
                                               ("evaluation", 96, False, True),
                                               ("unguarded", 96, False, False)):
                agent = NeuralMCTSAgent(model=net, device=dev, is_trained=True, seed=seed+index,
                                       c_puct=settings["c_puct"], dirichlet_alpha=settings["dirichlet_alpha"],
                                       dirichlet_epsilon=settings["dirichlet_epsilon"],
                                       root_noise_mode=settings["root_noise_mode"], tactical_search=tactics,
                                       default_time_limit_s=None, eval_batch_size=8)
                decision, policy = agent.search_with_policy(
                    state, budget=SearchBudget(max_simulations=sims), add_dirichlet=noise,
                    temperature=1. if noise and state.ply < settings["temp_threshold_ply"] else 0.)
                record[mode] = {"v1_agreement": int(state.codec.encode(decision.action) == teacher_action),
                                "v1_target_mass": float(policy[teacher_action]),
                                "entropy": float(-(policy * np.log(np.maximum(policy, 1e-12))).sum()),
                                "move_mass": float(policy[:8].sum()),
                                "simulations": decision.simulations}
            rows.append(record)
    summary = {}
    for label in ("expert", "mixed"):
        subset = [row for row in rows if row["model"] == label]
        summary[label] = {"raw_v1_agreement": float(np.mean([r["raw_v1_agreement"] for r in subset]))}
        for mode in ("training", "evaluation", "unguarded"):
            summary[label][mode] = {key: float(np.mean([r[mode][key] for r in subset]))
                                    for key in subset[0][mode]}
    return {"positions": len(positions), "seed": seed, "summary": summary, "records": rows}


def gradient_probe(dataset, mixed_checkpoint, checkpoints, *, device="auto", seed=811, batch_size=128):
    """Inspect independent policy/value gradients on the shared trunk without updating weights."""
    from pathlib import Path
    from detour.neural.checkpoint import inspect_checkpoint, load_checkpoint
    from detour.neural.expert import load_expert_dataset
    from detour.neural.network import resolve_torch_device
    from detour.neural.replay_buffer import ReplayBuffer

    device = resolve_torch_device(device)
    game, train, _, _ = load_expert_dataset(dataset)
    metadata = inspect_checkpoint(mixed_checkpoint)
    if metadata.game_config != game:
        raise ValueError("Gradient probe game configurations differ.")
    path = Path(mixed_checkpoint).parent / f"replay_{metadata.replay_generation}.npz"
    replay = ReplayBuffer.load(path, expected_generation=metadata.replay_generation)
    batch_size = min(batch_size, len(train), len(replay))
    if batch_size < 1:
        raise ValueError("Gradient probe requires nonempty expert training and replay batches.")
    rng = np.random.default_rng(seed)
    expert_batch = tuple(np.stack(values) for values in zip(
        *[train[i] for i in rng.choice(len(train), size=batch_size, replace=False)]))
    original_batch = replay.sample_batch(batch_size, augment_symmetry=False)
    batches = {"expert_train": expert_batch, "legacy_rl": original_batch}
    result = {"seed": seed, "batch_size": batch_size, "models": {}}
    for label, path in checkpoints.items():
        model, meta, _ = load_checkpoint(path, device=device)
        if meta.game_config != game:
            raise ValueError("Gradient probe checkpoint game configuration differs.")
        model.eval()
        trunk = [p for name, p in model.named_parameters() if not name.startswith(("policy_", "value_"))]
        gradients, records = {}, {}
        for name, batch in batches.items():
            planes, policy, mask, value = (torch.from_numpy(array).to(device) for array in batch)
            logits, estimate = model(planes)
            policy_loss = -(policy * model.masked_log_softmax(logits, mask)).sum(1).mean()
            value_loss = (estimate - value.float()).square().mean()
            p_grad = torch.cat([g.flatten() for g in torch.autograd.grad(policy_loss, trunk, retain_graph=True)])
            v_grad = torch.cat([g.flatten() for g in torch.autograd.grad(value_loss, trunk)])
            gradients[name] = (p_grad, v_grad)
            records[name] = {"policy_loss": float(policy_loss.detach()), "value_loss": float(value_loss.detach()),
                             "policy_trunk_norm": float(p_grad.norm()), "value_trunk_norm": float(v_grad.norm()),
                             "policy_value_cosine": float(torch.nn.functional.cosine_similarity(p_grad, v_grad, dim=0))}
        records["expert_rl_policy_cosine"] = float(torch.nn.functional.cosine_similarity(
            gradients["expert_train"][0], gradients["legacy_rl"][0], dim=0))
        records["expert_rl_value_cosine"] = float(torch.nn.functional.cosine_similarity(
            gradients["expert_train"][1], gradients["legacy_rl"][1], dim=0))
        result["models"][label] = records
    return result
