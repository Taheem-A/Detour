"""Tests for V5 Hybrid agent (exact precedence, trained/untrained fallback) and agent registry."""

from __future__ import annotations

from pathlib import Path

from detour.agents import (
    AGENT_ID_LIST,
    HybridAgent,
    ProofStatus,
    SearchBudget,
    create_agent,
)
from detour.engine import Action, Direction, GameConfig, GameState
from detour.neural import (
    CheckpointMetadata,
    DetourResNet,
    NetworkConfig,
    save_checkpoint,
)
from detour.solver import ExactOutcome, ExactSolver, SolvedPositionDB


def test_v5_hybrid_exact_result_takes_precedence_over_neural_and_search(
    tmp_path: Path,
) -> None:
    db = SolvedPositionDB(tmp_path / "db.sqlite")
    cfg = GameConfig(board_size=3, walls_per_player=0, max_plies=5)
    state = GameState.custom(cfg, (2, 0), (0, 2), (0, 0), current_player=0)

    # Pre-solve and store in persistent DB
    exact_res = ExactSolver(database=db).solve(state, compute_dtw=True)
    assert exact_res.outcome is ExactOutcome.EXACT_WIN

    # Attach even a trained neural network: DB exact proof MUST still take precedence!
    ncfg = NetworkConfig.from_preset("tiny", board_size=3)
    model = DetourResNet(ncfg)
    hybrid = HybridAgent(
        model=model,
        model_is_trained=True,
        solved_db=db,
        device="cpu",
    )
    dec = hybrid.select_action(state)
    assert dec.proof_status is ProofStatus.PROVEN_WIN
    assert dec.solver_status is not None and "PROVEN_DB" in dec.solver_status
    assert state.is_legal_action(dec.action)

    # Without DB, live tractable exact solver solves 3x3 and proves optimal move
    hybrid_live = HybridAgent(device="cpu", exact_node_budget=50_000)
    dec_live = hybrid_live.select_action(state)
    assert dec_live.proof_status is ProofStatus.PROVEN_WIN
    assert dec_live.solver_status is not None and "PROVEN_LIVE" in dec_live.solver_status


def test_v5_hybrid_infeasible_exact_falls_back_cleanly_without_false_proof(
    tmp_path: Path,
) -> None:
    cfg = GameConfig(board_size=7, walls_per_player=8, max_plies=200)
    state = GameState.initial(cfg)

    # Without trained checkpoint -> falls back to Alpha-Beta ID (SEARCH_SUPPORTED, NOT proven)
    hybrid_no_nn = HybridAgent(device="cpu", minimax_default_depth=2)
    dec = hybrid_no_nn.select_action(
        state, budget=SearchBudget(time_limit_s=1.0, max_depth=2)
    )
    assert state.is_legal_action(dec.action)
    assert dec.proof_status is ProofStatus.SEARCH_SUPPORTED
    assert not dec.proof_status.is_proven

    # With a saved TRAINED checkpoint matching 7x7 -> falls back to Neural PUCT MCTS
    ncfg = NetworkConfig.from_preset("tiny", board_size=7)
    model = DetourResNet(ncfg)
    ckpt = save_checkpoint(
        tmp_path / "trained_7x7.pt",
        model,
        CheckpointMetadata(
            network_config=ncfg,
            game_config=cfg,
            iteration=1,
            total_games=4,
            total_train_steps=10,
            is_trained=True,
        ),
    )
    hybrid_nn = HybridAgent(checkpoint_path=ckpt, device="cpu", neural_default_sims=16)
    dec_nn = hybrid_nn.select_action(
        state, budget=SearchBudget(time_limit_s=2.0, max_simulations=16)
    )
    assert state.is_legal_action(dec_nn.action)
    assert dec_nn.proof_status is ProofStatus.NEURAL_ESTIMATED
    assert not dec_nn.proof_status.is_proven


def test_agent_registry_creates_all_six_tiers() -> None:
    cfg = GameConfig(board_size=5, walls_per_player=3, max_plies=40)
    state = GameState.initial(cfg)
    assert len(AGENT_ID_LIST) == 6
    for aid in AGENT_ID_LIST:
        agent = create_agent(aid, board_size=5, seed=7, device="cpu")
        dec = agent.select_action(
            state, budget=SearchBudget(time_limit_s=0.5, max_depth=2, max_simulations=15)
        )
        assert state.is_legal_action(dec.action)
        assert dec.agent_id == aid
