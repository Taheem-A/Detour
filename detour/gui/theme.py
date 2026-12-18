"""Minimalist luxury visual theme, color tokens, and font cache for Detour GUI."""

from __future__ import annotations

from dataclasses import dataclass
import pygame


@dataclass(frozen=True)
class ThemePalette:
    # Base surfaces
    bg: tuple[int, int, int] = (14, 18, 25)
    surface: tuple[int, int, int] = (22, 28, 39)
    surface_alt: tuple[int, int, int] = (29, 37, 51)
    surface_hover: tuple[int, int, int] = (38, 48, 66)
    border: tuple[int, int, int] = (50, 62, 82)
    border_strong: tuple[int, int, int] = (75, 92, 118)

    # Board colors
    board_frame: tuple[int, int, int] = (18, 24, 34)
    tile: tuple[int, int, int] = (30, 39, 54)
    tile_alt: tuple[int, int, int] = (34, 44, 60)
    tile_hover: tuple[int, int, int] = (46, 59, 80)
    channel: tuple[int, int, int] = (16, 21, 30)

    # Players & Walls
    p0: tuple[int, int, int] = (245, 166, 35)          # Warm Amber / Gold
    p0_soft: tuple[int, int, int] = (120, 82, 24)
    p0_light: tuple[int, int, int] = (255, 222, 150)

    p1: tuple[int, int, int] = (34, 211, 238)          # Crisp Electric Teal
    p1_soft: tuple[int, int, int] = (22, 102, 120)
    p1_light: tuple[int, int, int] = (170, 244, 255)

    wall: tuple[int, int, int] = (226, 232, 240)       # Alabaster Metallic Bar
    wall_edge: tuple[int, int, int] = (148, 163, 184)
    wall_preview_ok: tuple[int, int, int] = (74, 222, 128)
    wall_preview_bad: tuple[int, int, int] = (248, 113, 113)

    # Typography
    text: tuple[int, int, int] = (241, 245, 249)
    text_muted: tuple[int, int, int] = (148, 163, 184)
    text_dim: tuple[int, int, int] = (100, 116, 139)

    # Accents & semantic states
    accent: tuple[int, int, int] = (99, 102, 241)      # Indigo Accent
    accent_hover: tuple[int, int, int] = (129, 140, 248)
    success: tuple[int, int, int] = (52, 211, 153)     # Emerald (Proven)
    warning: tuple[int, int, int] = (251, 191, 36)     # Warning / Untrained
    danger: tuple[int, int, int] = (248, 113, 113)     # Crimson / Illegal
    violet: tuple[int, int, int] = (167, 139, 250)     # Neural


PALETTE = ThemePalette()


class FontManager:
    """Lazy-cached crisp sans-serif and monospace fonts."""

    def __init__(self) -> None:
        self._cache: dict[tuple[str, int, bool], pygame.font.Font] = {}

    def get(self, size: int, *, bold: bool = False, mono: bool = False) -> pygame.font.Font:
        family = "mono" if mono else "sans"
        key = (family, size, bold)
        if key not in self._cache:
            if mono:
                names = ["cascadiacode", "consolas", "dejavusansmono", "couriernew"]
            else:
                names = ["segoeui", "inter", "dejavusans", "arial"]
            font = pygame.font.SysFont(",".join(names), size, bold=bold)
            self._cache[key] = font
        return self._cache[key]


def draw_rounded_panel(
    surface: pygame.Surface,
    rect: pygame.Rect,
    *,
    fill: tuple[int, int, int] = PALETTE.surface,
    border: tuple[int, int, int] | None = PALETTE.border,
    radius: int = 10,
    border_width: int = 1,
) -> None:
    pygame.draw.rect(surface, fill, rect, border_radius=radius)
    if border is not None and border_width > 0:
        pygame.draw.rect(surface, border, rect, width=border_width, border_radius=radius)


def draw_badge(
    surface: pygame.Surface,
    fonts: FontManager,
    text: str,
    pos: tuple[int, int],
    *,
    bg: tuple[int, int, int],
    fg: tuple[int, int, int] = (12, 16, 24),
    size: int = 12,
    pad_x: int = 10,
    pad_y: int = 4,
) -> pygame.Rect:
    font = fonts.get(size, bold=True)
    txt_surf = font.render(text, True, fg)
    rect = pygame.Rect(
        pos[0],
        pos[1],
        txt_surf.get_width() + 2 * pad_x,
        txt_surf.get_height() + 2 * pad_y,
    )
    pygame.draw.rect(surface, bg, rect, border_radius=rect.height // 2)
    surface.blit(txt_surf, (rect.x + pad_x, rect.y + pad_y))
    return rect


def render_text_clipped(
    surface: pygame.Surface,
    font: pygame.font.Font,
    text: str,
    color: tuple[int, int, int],
    pos: tuple[int, int],
    max_width: int,
) -> None:
    """Render single-line text clipped cleanly with ellipsis if exceeding max_width."""
    if max_width <= 8:
        return
    if font.size(text)[0] <= max_width:
        surface.blit(font.render(text, True, color), pos)
        return
    trimmed = text
    while len(trimmed) > 1 and font.size(trimmed + "...")[0] > max_width:
        trimmed = trimmed[:-1]
    surface.blit(font.render(trimmed + "...", True, color), pos)
