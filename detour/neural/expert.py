"""Expert policy/value examples, family-disjoint validation and supervised learning."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F
from filelock import FileLock

from detour.agents.v1_heuristic import HeuristicEvaluator
from detour.engine import GameConfig, GameState
from detour.engine.types import ACTION_SCHEMA_VERSION, MOVEMENT_RULESET_VERSION, MOVE_ACTION_COUNT, require_movement_v2
from detour.neural.checkpoint import CheckpointMetadata, save_checkpoint
from detour.neural.encoding import encode_legal_mask, encode_state
from detour.neural.experiment import Opponent, budget_for, opening_families, position_key
from detour.neural.replay_buffer import ReplayBuffer


def expert_policy(state, evaluator, temperature):
    """Full V1 one-ply action scores, converted to an informative legal distribution."""
    legal = state.legal_action_indices()
    policy = np.zeros(state.config.action_space_size, dtype=np.float32)
    scores = []
    for idx in legal:
        successor = state.apply_action_index(idx, validate=False)
        if successor.is_terminal:
            scores.append(10000 * successor.terminal_value_for(state.current_player))
        else:
            scores.append(evaluator.evaluate_raw(successor, perspective_player=state.current_player))
    scores = np.asarray(scores)
    weights = np.exp((scores - scores.max()) / temperature)
    policy[list(legal)] = weights / weights.sum()
    return policy, tuple(index for index, score in zip(legal, scores) if score == scores.max())


def generate_expert_dataset(path, config: GameConfig, *, families=12, opening_plies=4,
                            validation_fraction=0.25, seed=314159, depth=2,
                            max_nodes=2500, temperature=0.7, include_initial=False):
    """Create a family-split expert dataset under an exclusive publication lock."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(target) + ".lock", timeout=0):
        return _generate_expert_dataset(target, config, families=families, opening_plies=opening_plies,
                                        validation_fraction=validation_fraction, seed=seed, depth=depth,
                                        max_nodes=max_nodes, temperature=temperature, include_initial=include_initial)


def _generate_expert_dataset(path, config: GameConfig, *, families=12, opening_plies=4,
                            validation_fraction=0.25, seed=314159, depth=2,
                            max_nodes=2500, temperature=0.7, include_initial=False):
    """Generate V1/V1, V1/V2 and V2/V2, swapping sides for every opening."""
    if families < 2 or not 0 < validation_fraction < 1 or temperature <= 0:
        raise ValueError("Need at least two families, a nonzero holdout, and positive temperature.")
    target = Path(path)
    if target.exists():
        raise FileExistsError(target)
    rng = np.random.default_rng(seed)
    openings = opening_families(config, families, seed, opening_plies, include_initial=include_initial)
    holdout_count = max(1, min(families - 1, round(families * validation_fraction)))
    holdout = {key for key, _ in openings[-holdout_count:]}
    evalr = HeuristicEvaluator()
    budget = budget_for(1, depth, max_nodes)
    rows = []
    games = []
    t0 = time.perf_counter()
    for family, initial in openings:
        for a, b in (("v1", "v1"), ("v1", "v2"), ("v2", "v2")):
            for side in (0, 1):
                teachers = (a, b) if side == 0 else (b, a)
                agents = [Opponent.parse(t).make(config, int(rng.integers(2**31)), "cpu")
                          for t in teachers]
                state = initial
                trajectory = []
                game_id = len(games)
                while not state.is_terminal:
                    player = state.current_player
                    teacher = teachers[player]
                    if teacher == "v1":
                        policy, best = expert_policy(state, evalr, temperature)
                        index = int(rng.choice(best))
                    else:
                        # Alpha-beta candidates may be bounds or truncated. Only the
                        # selected action is a reliably comparable teacher target.
                        decision = agents[player].select_action(state, budget=budget)
                        index = state.codec.encode(decision.action)
                        policy = np.zeros(config.action_space_size, dtype=np.float32)
                        policy[index] = 1
                    trajectory.append((state, policy, index, teacher))
                    state = state.apply_action_index(index)
                games.append({"game": game_id, "family": family, "split": "validation" if family in holdout else "train",
                              "teachers": teachers, "initial": initial.to_dict(),
                              "actions": [item[2] for item in trajectory],
                              "outcome": state.outcome.name, "plies": state.ply})
                for position, policy, index, teacher in trajectory:
                    rows.append((position, policy, state.terminal_value_for(position.current_player),
                                 index, family, game_id, teacher))
    train_keys = {position_key(r[0]) for r in rows if r[4] not in holdout}
    kept = [r for r in rows if r[4] not in holdout or position_key(r[0]) not in train_keys]
    train = [r for r in kept if r[4] not in holdout]
    validation = [r for r in kept if r[4] in holdout]
    if not train or not validation:
        raise ValueError("Opening families did not yield disjoint train and validation positions.")
    manifest = {
        "format": 1, "movement_ruleset_version": MOVEMENT_RULESET_VERSION,
        "action_schema_version": ACTION_SCHEMA_VERSION, "game_config": config.to_dict(),
        "seed": seed, "opening_plies": opening_plies, "include_initial": include_initial, "families": [key for key, _ in openings],
        "validation_families": sorted(holdout), "teacher_depth": depth, "teacher_max_nodes": max_nodes,
        "v1_policy_temperature": temperature, "v2_policy": "chosen move only (alpha-beta bounds)",
        "games": games, "stats": {
            "games": len(games),
            "unique_game_traces": len({(g["family"], tuple(g["actions"])) for g in games}),
            "positions": len(kept), "train": len(train), "validation": len(validation),
            "cross_split_duplicates_removed": len(rows) - len(kept),
            "selected_movements": sum(r[3] < MOVE_ACTION_COUNT for r in kept),
            "selected_walls": sum(r[3] >= MOVE_ACTION_COUNT for r in kept),
            "movement_policy_mass": float(np.mean([r[1][:MOVE_ACTION_COUNT].sum() for r in kept])),
            "teacher_positions": dict(Counter(r[6] for r in kept)),
            "outcomes": dict(Counter(g["outcome"] for g in games)),
            "unique_symmetry_positions": len({position_key(r[0]) for r in kept}),
            "elapsed_s": time.perf_counter() - t0,
        },
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(target.suffix + ".tmp.npz")
    np.savez_compressed(temp, manifest=np.str_(json.dumps(manifest)),
                        states=np.array([r[0].to_json() for r in kept]),
                        policies=np.stack([r[1] for r in kept]), values=np.array([r[2] for r in kept], dtype=np.float32),
                        actions=np.array([r[3] for r in kept]),
                        families=np.array([r[4] for r in kept]), games=np.array([r[5] for r in kept]),
                        teachers=np.array([r[6] for r in kept]))
    temp.replace(target)
    return manifest


def load_expert_dataset(path):
    """Validate legal targets, family split, recorded transitions and outcome perspective."""
    with np.load(path, allow_pickle=False) as data:
        manifest = json.loads(str(data["manifest"]))
        require_movement_v2(manifest, "expert dataset")
        if manifest["format"] != 1:
            raise ValueError("Unsupported expert dataset format.")
        config = GameConfig.from_dict(manifest["game_config"])
        holdout = set(manifest["validation_families"])
        expected = {}
        for game in manifest["games"]:
            state = GameState.from_dict(game["initial"])
            if state.config != config or position_key(state) != game["family"]:
                raise ValueError("Invalid expert opening family.")
            if (game["family"] in holdout) != (game["split"] == "validation"):
                raise ValueError("Expert game assigned to the wrong split.")
            visited = []
            for action in game["actions"]:
                visited.append((state, action))
                state = state.apply_action_index(action)
            if not state.is_terminal or state.outcome.name != game["outcome"]:
                raise ValueError("Invalid recorded expert outcome.")
            for position, action in visited:
                expected[(game["game"], position.to_json())] = (
                    action, state.terminal_value_for(position.current_player), game["family"],
                    game["teachers"][position.current_player])
        columns = [data[k] for k in ("states", "policies", "values", "actions", "families", "games", "teachers")]
        if len({len(col) for col in columns}) != 1:
            raise ValueError("Expert dataset columns differ in length.")
        train, validation = [], []
        keys = [set(), set()]
        seen = set()
        for raw, policy, value, action, family, game, teacher in zip(*columns):
            state = GameState.from_json(str(raw))
            row_key = (int(game), state.to_json())
            if row_key in seen:
                raise ValueError("Duplicated example within a recorded expert game.")
            seen.add(row_key)
            row = expected.get(row_key)
            if row != (int(action), float(value), str(family), str(teacher)):
                raise ValueError("Expert position, action, perspective or provenance mismatch.")
            if policy[int(action)] <= 0:
                raise ValueError("Expert selected action is absent from its target.")
            sample = (encode_state(state), policy, encode_legal_mask(state), float(value))
            split = int(str(family) in holdout)
            keys[split].add(position_key(state))
            (validation if split else train).append(sample)
        if len(seen) != manifest["stats"]["positions"]:
            raise ValueError("Expert dataset row count disagrees with manifest.")
        if not train or not validation or keys[0] & keys[1]:
            raise ValueError("Expert train/validation split is empty or leaks symmetry-equivalent states.")
    # Use the same sample validation as reinforcement learning.
    for split in (train, validation):
        buffer = ReplayBuffer(len(split), config.board_size)
        buffer.extend(split)
    return config, train, validation, manifest


def _validation_metrics(model, validation, device, batch_size):
    model.eval()
    policy_loss = value_loss = agreement = 0.0
    with torch.no_grad():
        for offset in range(0, len(validation), batch_size):
            batch = validation[offset:offset + batch_size]
            x, p, m, v = (torch.from_numpy(np.stack(values)).to(device) for values in zip(*batch))
            logits, estimate = model(x)
            log_probs = model.masked_log_softmax(logits, m)
            policy_loss += float(-(p * log_probs).sum())
            value_loss += float(F.mse_loss(estimate, v.float(), reduction="sum"))
            agreement += float((log_probs.argmax(-1) == p.argmax(-1)).sum())
    count = len(validation)
    return {"policy_loss": policy_loss / count, "value_loss": value_loss / count,
            "top1_agreement": agreement / count}


def pretrain_expert(dataset, output, *, architecture="compact", epochs=6, steps=100,
                    batch_size=128, learning_rate=1e-3, seed=42, device="auto"):
    """Fit expert examples and publish validation-selected weights in a new directory."""
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    with FileLock(str(out / ".training.lock"), timeout=0):
        return _pretrain_expert(dataset, out, architecture=architecture, epochs=epochs, steps=steps,
                                batch_size=batch_size, learning_rate=learning_rate, seed=seed, device=device)


def _pretrain_expert(dataset, output, *, architecture="compact", epochs=6, steps=100,
                    batch_size=128, learning_rate=1e-3, seed=42, device="auto"):
    """Train from scratch, select a validation-loss checkpoint, and preserve latest weights."""
    from detour.neural.profiles import TrainingConfig
    from detour.neural.trainer import SelfPlayTrainer
    if min(epochs, steps, batch_size) < 1:
        raise ValueError("Epochs, steps and batch size must be positive.")
    out = Path(output)
    if any(path.name != ".training.lock" for path in out.iterdir()):
        raise FileExistsError(out)
    config, train, validation, manifest = load_expert_dataset(dataset)
    cfg = TrainingConfig(board_size=config.board_size, walls_per_player=config.walls_per_player,
                         max_plies=config.max_plies, architecture_preset=architecture, seed=seed,
                         iterations=epochs, batch_size=batch_size, learning_rate=learning_rate,
                         min_learning_rate=min(1e-4, learning_rate),
                         replay_buffer_capacity=len(train), device=device, eval_interval=0)
    trainer = SelfPlayTrainer(cfg, out)
    trainer.replay_buffer.extend(train)
    history = []
    best_loss = float("inf")
    dataset_hash = hashlib.sha256(Path(dataset).read_bytes()).hexdigest()
    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        p, v, loss, updates = trainer._train_epoch(steps, None)
        elapsed = time.perf_counter() - t0
        val = _validation_metrics(trainer.model, validation, trainer.device, batch_size)
        history.append({"epoch": epoch, "train_policy_loss": p, "train_value_loss": v,
                        "train_loss": loss, "updates": updates, "train_s": elapsed,
                        "validation": val})
        trainer.scheduler.step()
        meta = CheckpointMetadata(trainer.net_config, config, iteration=epoch,
                                  total_train_steps=trainer.total_train_steps, is_trained=True,
                                  seed=seed, metrics_history=list(history),
                                  notes=f"Expert supervised weights; dataset sha256={dataset_hash}")
        save_checkpoint(out / "latest.pt", trainer.model, meta)
        total = val["policy_loss"] + val["value_loss"]
        if total < best_loss:
            best_loss = total
            save_checkpoint(out / "best_validation.pt", trainer.model, meta)
    result = {"dataset_sha256": dataset_hash, "dataset_stats": manifest["stats"],
              "config": cfg.to_dict(), "history": history, "device": str(trainer.device)}
    (out / "supervised_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
