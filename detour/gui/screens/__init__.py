"""Screen exports for the Detour desktop application."""

from detour.gui.screens.analyze_screen import AnalyzeScreen
from detour.gui.screens.base import Screen
from detour.gui.screens.benchmark_screen import BenchmarkScreen
from detour.gui.screens.main_menu import MainMenuScreen
from detour.gui.screens.play_screen import PlayScreen
from detour.gui.screens.settings_screen import SettingsScreen
from detour.gui.screens.train_screen import TrainScreen

__all__ = [
    "AnalyzeScreen",
    "BenchmarkScreen",
    "MainMenuScreen",
    "PlayScreen",
    "Screen",
    "SettingsScreen",
    "TrainScreen",
]
