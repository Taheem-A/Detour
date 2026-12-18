"""Reusable minimalist UI widgets and vector chart renderers for Detour GUI."""

from __future__ import annotations

from typing import Callable, Sequence
import pygame

from detour.gui.theme import PALETTE, FontManager, draw_rounded_panel, render_text_clipped


class Button:
    """Clean rounded button supporting primary, accent, danger, and ghost variants."""

    def __init__(
        self,
        rect: pygame.Rect,
        label: str,
        *,
        variant: str = "default",  # "default", "primary", "danger", "success", "ghost"
        enabled: bool = True,
        active: bool = False,
        font_size: int = 14,
    ) -> None:
        self.rect = rect
        self.label = label
        self.variant = variant
        self.enabled = enabled
        self.active = active
        self.font_size = font_size
        self.hovered = False

    def handle_event(self, event: pygame.event.Event) -> bool:
        if not self.enabled:
            self.hovered = False
            return False
        if event.type == pygame.MOUSEMOTION:
            self.hovered = self.rect.collidepoint(event.pos)
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.rect.collidepoint(event.pos):
                return True
        return False

    def draw(self, surface: pygame.Surface, fonts: FontManager) -> None:
        if not self.enabled:
            fill = (20, 25, 34)
            border = (38, 46, 60)
            fg = PALETTE.text_dim
        elif self.variant == "primary":
            fill = PALETTE.accent_hover if self.hovered else PALETTE.accent
            border = PALETTE.accent_hover
            fg = (255, 255, 255)
        elif self.variant == "danger":
            fill = (220, 75, 75) if self.hovered else (185, 58, 58)
            border = PALETTE.danger
            fg = (255, 255, 255)
        elif self.variant == "success":
            fill = (38, 175, 128) if self.hovered else (26, 145, 106)
            border = PALETTE.success
            fg = (255, 255, 255)
        elif self.variant == "ghost":
            fill = PALETTE.surface_hover if self.hovered else PALETTE.bg
            border = PALETTE.border if self.hovered else None
            fg = PALETTE.text if self.hovered else PALETTE.text_muted
        else:
            if self.active:
                fill = (44, 54, 82)
                border = PALETTE.accent_hover
                fg = PALETTE.text
            else:
                fill = PALETTE.surface_hover if self.hovered else PALETTE.surface_alt
                border = PALETTE.border_strong if self.hovered else PALETTE.border
                fg = PALETTE.text

        draw_rounded_panel(surface, self.rect, fill=fill, border=border, radius=8)
        font = fonts.get(self.font_size, bold=(self.variant in ("primary", "danger", "success") or self.active))
        txt = font.render(self.label, True, fg)
        tx = self.rect.centerx - txt.get_width() // 2
        ty = self.rect.centery - txt.get_height() // 2
        surface.blit(txt, (tx, ty))


class CycleSelector:
    """Compact labeled selector with left/right cycle buttons (no overlapping dropdown z-order issues)."""

    def __init__(
        self,
        rect: pygame.Rect,
        label: str,
        options: Sequence[tuple[str, str]],  # (value_id, display_label)
        selected_index: int = 0,
        *,
        enabled: bool = True,
    ) -> None:
        self.rect = rect
        self.label = label
        self.options = list(options)
        self.index = max(0, min(selected_index, max(0, len(self.options) - 1)))
        self.enabled = enabled

    @property
    def value(self) -> str:
        if not self.options:
            return ""
        return self.options[self.index][0]

    @property
    def display(self) -> str:
        if not self.options:
            return "-"
        return self.options[self.index][1]

    def set_value(self, val: str) -> None:
        for i, (vid, _) in enumerate(self.options):
            if vid == val:
                self.index = i
                return

    def set_options(self, options: Sequence[tuple[str, str]], keep_value: bool = True) -> None:
        prev = self.value if keep_value else None
        self.options = list(options)
        self.index = 0
        if prev is not None:
            self.set_value(prev)

    def _btn_rects(self) -> tuple[pygame.Rect, pygame.Rect, pygame.Rect]:
        btn_w = 26
        ctrl_y = self.rect.y + 18
        ctrl_h = max(24, self.rect.height - 18)
        left_r = pygame.Rect(self.rect.x, ctrl_y, btn_w, ctrl_h)
        right_r = pygame.Rect(self.rect.right - btn_w, ctrl_y, btn_w, ctrl_h)
        mid_r = pygame.Rect(
            left_r.right + 4, ctrl_y, max(20, right_r.left - left_r.right - 8), ctrl_h
        )
        return left_r, mid_r, right_r

    def handle_event(self, event: pygame.event.Event) -> bool:
        if not self.enabled or len(self.options) <= 1:
            return False
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            left_r, mid_r, right_r = self._btn_rects()
            if left_r.collidepoint(event.pos):
                self.index = (self.index - 1) % len(self.options)
                return True
            if right_r.collidepoint(event.pos) or mid_r.collidepoint(event.pos):
                self.index = (self.index + 1) % len(self.options)
                return True
        return False

    def draw(self, surface: pygame.Surface, fonts: FontManager) -> None:
        lbl_font = fonts.get(12)
        surface.blit(lbl_font.render(self.label, True, PALETTE.text_muted), (self.rect.x, self.rect.y))
        left_r, mid_r, right_r = self._btn_rects()
        fill = PALETTE.surface_alt if self.enabled else (20, 25, 34)
        border = PALETTE.border if self.enabled else (36, 44, 58)
        fg = PALETTE.text if self.enabled else PALETTE.text_dim

        draw_rounded_panel(surface, left_r, fill=fill, border=border, radius=6)
        draw_rounded_panel(surface, mid_r, fill=fill, border=border, radius=6)
        draw_rounded_panel(surface, right_r, fill=fill, border=border, radius=6)

        af = fonts.get(13, bold=True)
        for box, sym in ((left_r, "<"), (right_r, ">")):
            s = af.render(sym, True, fg)
            surface.blit(s, (box.centerx - s.get_width() // 2, box.centery - s.get_height() // 2))

        val_font = fonts.get(13)
        render_text_clipped(
            surface,
            val_font,
            self.display,
            fg,
            (mid_r.x + 8, mid_r.centery - val_font.get_height() // 2),
            mid_r.width - 14,
        )


class ToggleSwitch:
    """Clean labeled toggle pill."""

    def __init__(
        self, rect: pygame.Rect, label: str, value: bool = False, *, enabled: bool = True
    ) -> None:
        self.rect = rect
        self.label = label
        self.value = value
        self.enabled = enabled

    def handle_event(self, event: pygame.event.Event) -> bool:
        if not self.enabled:
            return False
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.rect.collidepoint(event.pos):
                self.value = not self.value
                return True
        return False

    def draw(self, surface: pygame.Surface, fonts: FontManager) -> None:
        pill_w, pill_h = 38, 20
        pill = pygame.Rect(
            self.rect.right - pill_w,
            self.rect.centery - pill_h // 2,
            pill_w,
            pill_h,
        )
        bg = PALETTE.accent if self.value else PALETTE.surface_alt
        if not self.enabled:
            bg = (30, 36, 46)
        pygame.draw.rect(surface, bg, pill, border_radius=pill_h // 2)
        pygame.draw.rect(surface, PALETTE.border_strong, pill, width=1, border_radius=pill_h // 2)

        knob_x = pill.right - pill_h // 2 - 2 if self.value else pill.left + pill_h // 2 + 2
        pygame.draw.circle(surface, (245, 248, 252), (knob_x, pill.centery), pill_h // 2 - 3)

        f = fonts.get(13)
        fg = PALETTE.text if self.enabled else PALETTE.text_dim
        render_text_clipped(
            surface,
            f,
            self.label,
            fg,
            (self.rect.x, self.rect.centery - f.get_height() // 2),
            self.rect.width - pill_w - 10,
        )


def draw_line_chart(
    surface: pygame.Surface,
    fonts: FontManager,
    rect: pygame.Rect,
    title: str,
    series: Sequence[tuple[str, Sequence[float], tuple[int, int, int]]],
    *,
    y_min_fixed: float | None = None,
    y_max_fixed: float | None = None,
) -> None:
    """Render a crisp anti-aliased multi-series line chart inside `rect`."""
    draw_rounded_panel(surface, rect, fill=PALETTE.surface, border=PALETTE.border, radius=10)
    title_f = fonts.get(13, bold=True)
    surface.blit(title_f.render(title, True, PALETTE.text), (rect.x + 12, rect.y + 10))

    # Legend top-right
    leg_x = rect.right - 12
    leg_f = fonts.get(11)
    for name, _, col in reversed(series):
        tw = leg_f.size(name)[0]
        leg_x -= tw + 18
        pygame.draw.rect(surface, col, (leg_x, rect.y + 13, 10, 4), border_radius=2)
        surface.blit(leg_f.render(name, True, PALETTE.text_muted), (leg_x + 14, rect.y + 9))
        leg_x -= 8

    plot = pygame.Rect(rect.x + 46, rect.y + 34, rect.width - 62, rect.height - 54)
    if plot.width < 20 or plot.height < 20:
        return

    all_vals = [v for _, vals, _ in series for v in vals]
    if not all_vals:
        msg = fonts.get(12).render("No data yet — start a run to stream live metrics.", True, PALETTE.text_dim)
        surface.blit(msg, (plot.centerx - msg.get_width() // 2, plot.centery - msg.get_height() // 2))
        return

    lo = y_min_fixed if y_min_fixed is not None else min(all_vals)
    hi = y_max_fixed if y_max_fixed is not None else max(all_vals)
    if abs(hi - lo) < 1e-6:
        lo -= 0.5
        hi += 0.5
    else:
        pad = (hi - lo) * 0.08
        if y_min_fixed is None:
            lo -= pad
        if y_max_fixed is None:
            hi += pad

    # Horizontal grid lines & Y axis labels
    mono = fonts.get(11, mono=True)
    for step in range(5):
        frac = step / 4.0
        yy = int(plot.bottom - frac * plot.height)
        pygame.draw.line(surface, (36, 44, 60), (plot.left, yy), (plot.right, yy), 1)
        val = lo + frac * (hi - lo)
        lbl = mono.render(f"{val:.2f}", True, PALETTE.text_dim)
        surface.blit(lbl, (rect.x + 6, yy - lbl.get_height() // 2))

    max_len = max((len(vals) for _, vals, _ in series), default=1)
    for _, vals, col in series:
        if not vals:
            continue
        pts: list[tuple[int, int]] = []
        denom = max(1, max_len - 1)
        for i, v in enumerate(vals):
            px = int(plot.left + (i / denom) * plot.width) if max_len > 1 else plot.centerx
            norm_y = (v - lo) / max(1e-9, hi - lo)
            py = int(plot.bottom - max(0.0, min(1.0, norm_y)) * plot.height)
            pts.append((px, py))
        if len(pts) >= 2:
            pygame.draw.aalines(surface, col, False, pts)
        for px, py in pts[-24:]:
            pygame.draw.circle(surface, col, (px, py), 3)


def draw_horizontal_bar_chart(
    surface: pygame.Surface,
    fonts: FontManager,
    rect: pygame.Rect,
    title: str,
    items: Sequence[tuple[str, float, str, tuple[int, int, int]]],
    *,
    min_val: float | None = None,
    max_val: float | None = None,
) -> None:
    """Render clean horizontal metric bars (used for Elo comparisons and candidate priors)."""
    draw_rounded_panel(surface, rect, fill=PALETTE.surface, border=PALETTE.border, radius=10)
    surface.blit(fonts.get(13, bold=True).render(title, True, PALETTE.text), (rect.x + 12, rect.y + 10))

    if not items:
        msg = fonts.get(12).render("No data available.", True, PALETTE.text_dim)
        surface.blit(msg, (rect.centerx - msg.get_width() // 2, rect.centery))
        return

    vals = [v for _, v, _, _ in items]
    lo = min_val if min_val is not None else min(0.0, min(vals) - 50.0)
    hi = max_val if max_val is not None else max(vals) + 20.0
    if abs(hi - lo) < 1e-6:
        hi = lo + 1.0

    y = rect.y + 38
    row_h = min(30, max(20, (rect.height - 48) // max(1, len(items))))
    lbl_f = fonts.get(12)
    val_f = fonts.get(12, mono=True)
    name_w = min(145, rect.width // 3)
    right_w = 72
    bar_x = rect.x + 12 + name_w
    bar_max_w = max(30, rect.width - name_w - right_w - 28)

    for label, v, v_text, col in items:
        if y + row_h > rect.bottom - 6:
            break
        render_text_clipped(surface, lbl_f, label, PALETTE.text, (rect.x + 12, y + 3), name_w - 6)
        track = pygame.Rect(bar_x, y + 5, bar_max_w, max(10, row_h - 14))
        pygame.draw.rect(surface, (28, 35, 48), track, border_radius=4)
        frac = max(0.02, min(1.0, (v - lo) / (hi - lo)))
        fill_rect = pygame.Rect(track.x, track.y, int(track.width * frac), track.height)
        pygame.draw.rect(surface, col, fill_rect, border_radius=4)
        surface.blit(val_f.render(v_text, True, PALETTE.text_muted), (track.right + 8, y + 3))
        y += row_h
