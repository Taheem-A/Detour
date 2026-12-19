"""Main pygame-ce desktop application controller for Detour."""

from __future__ import annotations

import pygame

from detour.benchmark.profiler import collect_hardware_snapshot
from detour.config import AppSettings, WorkspacePaths
from detour.gui.screens import (
    AnalyzeScreen,
    BenchmarkScreen,
    MainMenuScreen,
    PlayScreen,
    Screen,
    SettingsScreen,
    TrainScreen,
)
from detour.gui.theme import FontManager
from detour.gui.workers import AsyncJob


class DetourApp:
    """Top-level desktop application owning the pygame-ce window, loop, and screen router."""

    def __init__(
        self,
        *,
        paths: WorkspacePaths | None = None,
        initial_screen: str = "menu",
    ) -> None:
        self.paths = paths or WorkspacePaths()
        self.paths.ensure_dirs()
        self.settings = AppSettings.load(self.paths)

        hw = collect_hardware_snapshot()
        if hw.get("cuda_available") and hw.get("gpu_name"):
            self.hardware_badge_text = f"{hw['gpu_name']}  •  CUDA"
        else:
            self.hardware_badge_text = f"CPU Mode ({hw.get('cpu_logical_cores', 1)} threads)"

        pygame.init()
        pygame.display.set_caption("DETOUR — Every move matters.")
        self.surface = pygame.display.set_mode(
            (self.settings.window_width, self.settings.window_height),
            pygame.RESIZABLE,
        )
        self.fonts = FontManager()
        self.clock = pygame.time.Clock()
        self.running = True

        self.screens: dict[str, Screen] = {
            "menu": MainMenuScreen(self),
            "play": PlayScreen(self, spectate_mode=False),
            "spectate": PlayScreen(self, spectate_mode=True),
            "analyze": AnalyzeScreen(self),
            "train": TrainScreen(self),
            "benchmarks": BenchmarkScreen(self),
            "settings": SettingsScreen(self),
        }
        self.current_screen: Screen = self.screens.get(initial_screen, self.screens["menu"])
        self.current_screen.on_enter()

    def navigate(self, screen_id: str) -> None:
        target = self.screens.get(screen_id)
        if target is None or target is self.current_screen:
            return
        self.current_screen.on_leave()
        self.current_screen = target
        self.current_screen.on_enter()

    def step_frame(self, dt: float = 1.0 / 60.0) -> None:
        """Process pending events, update active screen, and render one frame."""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
                return
            if event.type == pygame.VIDEORESIZE:
                nw = max(1120, event.w)
                nh = max(720, event.h)
                self.surface = pygame.display.set_mode((nw, nh), pygame.RESIZABLE)
                continue
            self.current_screen.handle_event(event)

        self.current_screen.update(dt)
        self.current_screen.draw(self.surface, self.fonts)
        pygame.display.flip()

    def shutdown(self) -> None:
        jobs = []
        for scr in self.screens.values():
            scr.on_leave()
            jobs.extend(job for job in vars(scr).values() if isinstance(job, AsyncJob))
        for job in jobs:
            job.cancel()
        for job in jobs:
            job.wait()
        pygame.quit()

    def run(self) -> None:
        """Run the interactive 60 FPS desktop event loop until closed."""
        try:
            while self.running:
                dt = self.clock.tick(60) / 1000.0
                self.step_frame(dt)
        finally:
            self.shutdown()


def launch_desktop_app(initial_screen: str = "menu") -> None:
    app = DetourApp(initial_screen=initial_screen)
    app.run()
