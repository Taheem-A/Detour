"""Exercise desktop workers and real match/tournament flows via headless SDL."""
import time
import pygame

from detour.agents.v0_random import RandomAgent
from detour.config import WorkspacePaths
from detour.engine import ReplayRecord
from detour.gui.app import DetourApp
from detour.neural.checkpoint import inspect_checkpoint


def pump_until(app, condition, timeout=10.0):
    deadline = time.perf_counter() + timeout
    while not condition() and time.perf_counter() < deadline:
        app.step_frame()
        time.sleep(0.005)
    assert condition()


def test_play_rejects_stale_ai_result_and_runs_human_ai_and_spectate(tmp_path):
    app = DetourApp(paths=WorkspacePaths(root=tmp_path), initial_screen='play')
    try:
        play = app.screens['play']
        play.sel_board.set_value('3')
        play.sel_walls.set_value('0')
        play.sel_p0.set_value('v0_random')
        play.sel_p1.set_value('human')
        play.start_new_game()
        play._next_ai_allowed_t = 0
        play._maybe_trigger_ai()
        play.ai_job.wait()
        assert play.ai_job.is_done
        # Reset at the same ply before consuming the old worker's result.
        play.sel_p0.set_value('human')
        play.start_new_game()
        play.update(0)
        assert play.live_state.ply == 0
        play.sel_p0.set_value('v0_random')
        play.start_new_game()
        play._next_ai_allowed_t = 0
        pump_until(app, lambda: play.live_state.ply == 1)
        assert play.live_state.current_player == 1
        assert play._agents[1] is None
        app.navigate('spectate')
        spectate = app.screens['spectate']
        spectate.sel_board.set_value('3')
        spectate.sel_walls.set_value('0')
        spectate.sel_p0.set_value('v0_random')
        spectate.sel_p1.set_value('v0_random')
        spectate.sel_max_plies.set_value('40')
        spectate.start_new_game()
        app.settings.ai_move_delay_ms = 0
        spectate._next_ai_allowed_t = 0
        pump_until(app, lambda: spectate.live_state.is_terminal)
        spectate._save_replay()
        replay = ReplayRecord.load(next(app.paths.replays_dir.glob('*.json')))
        assert replay.reconstruct_states()[-1] == spectate.live_state
        pygame.event.post(pygame.event.Event(pygame.VIDEORESIZE, {'w': 1120, 'h': 720}))
        app.step_frame()
        assert app.surface.get_size() == (1120, 720)
    finally:
        app.shutdown()


def test_analyze_ignores_proof_for_replaced_board(tmp_path):
    app = DetourApp(paths=WorkspacePaths(root=tmp_path), initial_screen='analyze')
    try:
        screen = app.screens['analyze']
        screen.sel_preset.set_value('3_0_8')
        screen._apply_preset()
        screen._start_exact_solver()
        screen.solver_job.wait()
        assert screen.solver_job.is_done
        screen.sel_preset.set_value('4_0_10')
        screen._apply_preset()
        screen.update(0)
        assert screen.solver_result is None
        screen._start_exact_solver()
        pump_until(app, lambda: screen.solver_result is not None)
        assert screen.state.board_size == 4
    finally:
        app.shutdown()


def test_gui_benchmark_export_and_training_cancel_shutdown(tmp_path):
    app = DetourApp(paths=WorkspacePaths(root=tmp_path), initial_screen='benchmarks')
    try:
        bench = app.screens['benchmarks']
        for aid, toggle in bench.agent_toggles:
            toggle.value = aid in ('v0_random', 'v1_heuristic')
        bench.sel_board.set_value('4')
        bench.sel_games.set_value('2')
        bench.sel_walls.set_value('0')
        bench._start_benchmark()
        pump_until(app, lambda: bench.last_result is not None)
        assert len(bench.last_result.games) == 2
        bench._export_current()
        assert len(list(app.paths.exports_dir.glob('*.csv'))) == 2
        assert len(list(app.paths.exports_dir.glob('*.json'))) == 1
        app.navigate('train')
        train = app.screens['train']
        train.sel_device.set_value('cpu')
        train._start_training()
        train.train_job.cancel()
        app.shutdown()
        assert not train.train_job.is_running
        latest = next(app.paths.checkpoints_dir.rglob('latest.pt'))
        assert inspect_checkpoint(latest).iteration == 0
    finally:
        app.shutdown()


def test_gui_selects_two_distinct_checkpoints_and_runs_v4_match(tmp_path, monkeypatch):
    import torch
    from detour.agents.base import SearchBudget
    from detour.engine import GameConfig
    from detour.neural.checkpoint import CheckpointMetadata, save_checkpoint
    from detour.neural.network import DetourResNet, NetworkConfig
    from detour.gui.screens import benchmark_screen
    paths = WorkspacePaths(root=tmp_path)
    paths.ensure_dirs()
    config = GameConfig(4, 0, 40)
    net = NetworkConfig.from_preset('tiny', 4)
    checkpoints = []
    for i in range(2):
        torch.manual_seed(i)
        path = paths.checkpoints_dir / f'model_{i}.pt'
        save_checkpoint(path, DetourResNet(net), CheckpointMetadata(net, config))
        checkpoints.append(path)
    monkeypatch.setitem(benchmark_screen.DIFFICULTY_BUDGETS, 'fast', SearchBudget(max_simulations=2, time_limit_s=1))
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    app = DetourApp(paths=paths, initial_screen='benchmarks')
    try:
        app.settings.preferred_device = 'cpu'
        bench = app.screens['benchmarks']
        bench.sel_board.set_value('4')
        bench.sel_walls.set_value('0')
        bench.sel_games.set_value('2')
        for aid, toggle in bench.agent_toggles:
            toggle.value = aid == 'v4_neural_mcts'
        bench.sel_ckpt.set_value(str(checkpoints[0]))
        bench.sel_compare.set_value(str(checkpoints[1]))
        bench._start_benchmark()
        pump_until(app, lambda: bench.last_result is not None, timeout=20)
        assert len(bench.last_result.games) == 2
        assert len(bench.last_result.participants) == 2
        assert {e['metadata']['checkpoint'] for e in bench.last_result.participants} == {str(p) for p in checkpoints}
    finally:
        app.shutdown()
        torch.set_num_threads(old_threads)
