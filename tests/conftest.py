"""Shared pytest fixtures for Detour test suite."""

from __future__ import annotations

import os
import pytest

from detour.engine import GameConfig, GameState


# Ensure headless SDL mode if GUI modules are imported during tests
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")


@pytest.fixture
def default_config() -> GameConfig:
    return GameConfig(board_size=7, walls_per_player=8, max_plies=200)


@pytest.fixture
def default_state(default_config: GameConfig) -> GameState:
    return GameState.initial(default_config)


@pytest.fixture
def small_config() -> GameConfig:
    return GameConfig(board_size=4, walls_per_player=3, max_plies=50)
