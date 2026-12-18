"""Minimalist Main Menu screen for Detour."""

from __future__ import annotations

import math
import time
import pygame

from detour.gui.screens.base import Screen
from detour.gui.theme import PALETTE, FontManager, draw_badge, draw_rounded_panel


_MENU_CARDS: tuple[tuple[str, str, str, tuple[int, int, int]], ...] = (
    ("play", "Play", "Human vs AI, Human vs Human, or custom rules & replays.", PALETTE.p0),
    ("spectate", "Spectate", "Watch AI tiers battle live with full search analysis.", PALETTE.p1),
    ("analyze", "Analyze & Solve", "Edit boards, run the Exact Mathematical Solver, compare AIs.", PALETTE.success),
    ("train", "Train Studio", "Train & resume PyTorch Policy-Value ResNets via self-play.", PALETTE.violet),
    ("benchmarks", "Benchmarks", "Run round-robin tournaments, Elo ratings, CIs & CSV/JSON exports.", PALETTE.accent),
    ("settings", "Settings", "Configure hardware acceleration, rules defaults & visuals.", PALETTE.text_muted),
)


class MainMenuScreen(Screen):
    screen_id = "menu"

    def __init__(self, app) -> None:
        super().__init__(app)
        self._card_rects: list[tuple[str, pygame.Rect]] = []
        self._hovered_id: str | None = None

    def _compute_layout(self, w: int, h: int) -> None:
        self._card_rects = []
        cols = 3
        card_w = min(310, (w - 160) // cols)
        card_h = 128
        gap_x = 22
        gap_y = 22
        total_w = cols * card_w + (cols - 1) * gap_x
        start_x = (w - total_w) // 2
        start_y = max(310, h // 2 - 40)

        for i, (sid, _, _, _) in enumerate(_MENU_CARDS):
            r = i // cols
            c = i % cols
            rect = pygame.Rect(
                start_x + c * (card_w + gap_x),
                start_y + r * (card_h + gap_y),
                card_w,
                card_h,
            )
            self._card_rects.append((sid, rect))

    def handle_event(self, event: pygame.event.Event) -> None:
        if event.type == pygame.MOUSEMOTION:
            self._hovered_id = None
            for sid, rect in self._card_rects:
                if rect.collidepoint(event.pos):
                    self._hovered_id = sid
                    break
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            for sid, rect in self._card_rects:
                if rect.collidepoint(event.pos):
                    self.app.navigate(sid)
                    return

    def update(self, dt: float) -> None:
        return None

    def _draw_geometric_emblem(self, surface: pygame.Surface, cx: int, cy: int) -> None:
        """Draw a subtle live minimalist 5x5 abstract board emblem above the title."""
        t = time.perf_counter()
        n = 5
        tile = 14
        gap = 4
        span = n * tile + (n - 1) * gap
        ox = cx - span // 2
        oy = cy - span // 2

        for r in range(n):
            for c in range(n):
                rx = ox + c * (tile + gap)
                ry = oy + r * (tile + gap)
                pygame.draw.rect(surface, (28, 36, 50), (rx, ry, tile, tile), border_radius=3)

        # Crisp decorative walls
        walls_h = [(1, 1), (1, 2), (3, 2), (3, 3)]
        for wr, wc in walls_h:
            rx = ox + wc * (tile + gap)
            ry = oy + wr * (tile + gap) + tile + 1
            pygame.draw.rect(surface, PALETTE.wall, (rx, ry, tile, 3), border_radius=1)
        walls_v = [(2, 1), (2, 3)]
        for wr, wc in walls_v:
            rx = ox + wc * (tile + gap) + tile + 1
            ry = oy + wr * (tile + gap)
            pygame.draw.rect(surface, PALETTE.wall, (rx, ry, 3, tile), border_radius=1)

        # Subtle oscillating pawns
        phase = 0.5 + 0.5 * math.sin(t * 1.4)
        p0_x = ox + 2 * (tile + gap) + tile // 2
        p0_y = int(oy + (4 - phase) * (tile + gap) + tile // 2)
        p1_x = ox + 2 * (tile + gap) + tile // 2
        p1_y = int(oy + phase * (tile + gap) + tile // 2)
        pygame.draw.circle(surface, PALETTE.p0, (p0_x, p0_y), 5)
        pygame.draw.circle(surface, PALETTE.p1, (p1_x, p1_y), 5)

    def draw(self, surface: pygame.Surface, fonts: FontManager) -> None:
        w, h = surface.get_size()
        self._compute_layout(w, h)
        surface.fill(PALETTE.bg)

        # Subtle radial backdrop accent
        self._draw_geometric_emblem(surface, w // 2, 108)

        title = fonts.get(52, bold=True).render("DETOUR", True, PALETTE.text)
        surface.blit(title, (w // 2 - title.get_width() // 2, 168))

        tag = fonts.get(18).render("Every move matters.", True, PALETTE.text_muted)
        surface.blit(tag, (w // 2 - tag.get_width() // 2, 232))

        sub = fonts.get(13).render(
            "Abstract Strategy Game  •  Algorithmic Search  •  Reinforcement Learning  •  Exact Solving",
            True,
            PALETTE.text_dim,
        )
        surface.blit(sub, (w // 2 - sub.get_width() // 2, 262))

        # Hardware & status strip
        badge_surf = fonts.get(12, mono=True).render(
            self.app.hardware_badge_text, True, PALETTE.text_muted
        )
        bw = badge_surf.get_width() + 24
        brect = pygame.Rect(w // 2 - bw // 2, 290, bw, 24)
        draw_rounded_panel(surface, brect, fill=PALETTE.surface, border=PALETTE.border, radius=12)
        surface.blit(badge_surf, (brect.x + 12, brect.y + 4))

        # Six destination cards
        for (sid, title_txt, desc_txt, accent), (_, rect) in zip(_MENU_CARDS, self._card_rects):
            hovered = self._hovered_id == sid
            fill = PALETTE.surface_hover if hovered else PALETTE.surface
            border = accent if hovered else PALETTE.border
            draw_rounded_panel(
                surface, rect, fill=fill, border=border, radius=12, border_width=2 if hovered else 1
            )
            # Top color accent bar
            pygame.draw.rect(
                surface, accent, (rect.x + 16, rect.y + 16, 32, 4), border_radius=2
            )
            surface.blit(
                fonts.get(19, bold=True).render(title_txt, True, PALETTE.text),
                (rect.x + 16, rect.y + 30),
            )
            # Simple 2-line wrap for description
            df = fonts.get(13)
            words = desc_txt.split()
            line1, line2 = "", ""
            for word in words:
                cand = (line1 + " " + word).strip()
                if df.size(cand)[0] <= rect.width - 32 and not line2:
                    line1 = cand
                else:
                    line2 = (line2 + " " + word).strip()
            surface.blit(df.render(line1, True, PALETTE.text_muted), (rect.x + 16, rect.y + 64))
            if line2:
                surface.blit(df.render(line2, True, PALETTE.text_muted), (rect.x + 16, rect.y + 84))

        # Footer hint
        foot = fonts.get(12).render(
            "V0 Random  |  V1 Heuristic  |  V2 Minimax  |  V3 MCTS  |  V4 Neural PUCT  |  V5 Hybrid",
            True,
            PALETTE.text_dim,
        )
        surface.blit(foot, (w // 2 - foot.get_width() // 2, h - 34))
