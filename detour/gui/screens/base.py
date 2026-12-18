"""Base Screen interface and shared navigation header bar."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING
import pygame

from detour.gui.theme import PALETTE, FontManager, draw_rounded_panel
from detour.gui.widgets import Button

if TYPE_CHECKING:
    from detour.gui.app import DetourApp


NAV_ITEMS: tuple[tuple[str, str], ...] = (
    ("menu", "Menu"),
    ("play", "Play"),
    ("spectate", "Spectate"),
    ("analyze", "Analyze"),
    ("train", "Train"),
    ("benchmarks", "Benchmarks"),
    ("settings", "Settings"),
)


class Screen(ABC):
    """Abstract base class for every screen inside the Detour desktop application."""

    screen_id: str = "base"

    def __init__(self, app: DetourApp) -> None:
        self.app = app
        self._nav_buttons: list[tuple[str, Button]] = []
        self._last_size: tuple[int, int] = (0, 0)

    def on_enter(self) -> None:
        """Called when navigating onto this screen."""
        return None

    def on_leave(self) -> None:
        """Called when leaving this screen."""
        return None

    def _layout_nav(self, width: int) -> None:
        self._nav_buttons = []
        x = 180
        for sid, label in NAV_ITEMS:
            bw = 94 if sid != "benchmarks" else 108
            btn = Button(
                pygame.Rect(x, 12, bw, 32),
                label,
                variant="default",
                active=(sid == self.screen_id),
                font_size=13,
            )
            self._nav_buttons.append((sid, btn))
            x += bw + 8

    def draw_header(self, surface: pygame.Surface, fonts: FontManager) -> None:
        w = surface.get_width()
        header = pygame.Rect(0, 0, w, 56)
        pygame.draw.rect(surface, PALETTE.surface, header)
        pygame.draw.line(surface, PALETTE.border, (0, 56), (w, 56), 1)

        # Brand mark
        pygame.draw.circle(surface, PALETTE.p0, (24, 28), 6)
        pygame.draw.circle(surface, PALETTE.p1, (38, 28), 6)
        surface.blit(fonts.get(18, bold=True).render("DETOUR", True, PALETTE.text), (54, 15))

        if not self._nav_buttons or self._last_size[0] != w:
            self._layout_nav(w)
        for sid, btn in self._nav_buttons:
            btn.active = (sid == self.screen_id)
            btn.draw(surface, fonts)

        # Right-aligned hardware status chip
        hw_txt = self.app.hardware_badge_text
        hf = fonts.get(11, mono=True)
        hs = hf.render(hw_txt, True, PALETTE.text_muted)
        chip = pygame.Rect(w - hs.get_width() - 28, 16, hs.get_width() + 16, 24)
        draw_rounded_panel(surface, chip, fill=PALETTE.surface_alt, border=PALETTE.border, radius=12)
        surface.blit(hs, (chip.x + 8, chip.y + 4))

    def handle_header_event(self, event: pygame.event.Event) -> bool:
        for sid, btn in self._nav_buttons:
            if btn.handle_event(event):
                if sid != self.screen_id:
                    self.app.navigate(sid)
                return True
        return False

    @abstractmethod
    def handle_event(self, event: pygame.event.Event) -> None:
        ...

    @abstractmethod
    def update(self, dt: float) -> None:
        ...

    @abstractmethod
    def draw(self, surface: pygame.Surface, fonts: FontManager) -> None:
        ...
