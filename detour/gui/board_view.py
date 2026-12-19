"""Interactive minimalist Detour board renderer with animations, wall previews, and path overlays."""

from __future__ import annotations

import math
import time
import pygame

from detour.engine import Action, ActionType, GameState
from detour.gui.theme import PALETTE, FontManager, draw_rounded_panel, render_text_clipped


class BoardView:
    """Renders the Detour board and translates pointer hover/clicks into legal Actions."""

    def __init__(self) -> None:
        self.rect = pygame.Rect(0, 0, 560, 560)
        self._tile_size: int = 64
        self._gap: int = 12
        self._origin_x: int = 0
        self._origin_y: int = 0
        self._board_px: int = 0

        # Smooth pawn glide animations: player -> (from_rc, to_rc, start_t, duration_s)
        self._pawn_anims: dict[int, tuple[tuple[int, int], tuple[int, int], float, float]] = {}
        # Wall drop animation: (kind, r, c, start_t)
        self._last_wall_anim: tuple[ActionType, int, int, float] | None = None
        # Illegal click flash toast: (message, expire_t)
        self._toast: tuple[str, float] | None = None
        self._hover_action: Action | None = None
        self._hover_legal: bool = False
        self._hover_reason: str = ""
        self._hover_cell: tuple[int, int] | None = None

    def set_rect(self, rect: pygame.Rect, board_size: int) -> None:
        self.rect = rect
        pad = 34
        avail = max(160, min(rect.width - 2 * pad, rect.height - 2 * pad))
        # Choose gap proportional to cell size so wall channels feel tactile and easy to hit
        gap = max(8, min(16, int(avail / (board_size * 5.2))))
        tile = max(20, (avail - gap * (board_size - 1)) // board_size)
        board_px = tile * board_size + gap * (board_size - 1)
        self._tile_size = tile
        self._gap = gap
        self._board_px = board_px
        self._origin_x = rect.centerx - board_px // 2
        self._origin_y = rect.centery - board_px // 2

    def cell_rect(self, r: int, c: int) -> pygame.Rect:
        step = self._tile_size + self._gap
        return pygame.Rect(
            self._origin_x + c * step,
            self._origin_y + r * step,
            self._tile_size,
            self._tile_size,
        )

    def h_wall_rect(self, r: int, c: int) -> pygame.Rect:
        """Wall blocking (r, c) <-> (r + 1, c)."""
        step = self._tile_size + self._gap
        x = self._origin_x + c * step + 2
        y = self._origin_y + r * step + self._tile_size + 1
        return pygame.Rect(x, y, max(4, self._tile_size - 4), max(4, self._gap - 2))

    def v_wall_rect(self, r: int, c: int) -> pygame.Rect:
        """Wall blocking (r, c) <-> (r, c + 1)."""
        step = self._tile_size + self._gap
        x = self._origin_x + c * step + self._tile_size + 1
        y = self._origin_y + r * step + 2
        return pygame.Rect(x, y, max(4, self._gap - 2), max(4, self._tile_size - 4))

    def notify_action_applied(
        self, prev_state: GameState, action: Action, speed: float = 1.0
    ) -> None:
        now = time.perf_counter()
        dur = max(0.05, 0.17 / max(0.3, speed))
        if action.kind is ActionType.MOVE:
            p = prev_state.current_player
            old_rc = prev_state.positions[p]
            new_rc = prev_state.resolve_movement(action)
            if new_rc is None:
                return
            self._pawn_anims[p] = (old_rc, new_rc, now, dur)
        else:
            self._last_wall_anim = (action.kind, action.row, action.col, now)

    def show_toast(self, message: str, duration_s: float = 1.8) -> None:
        self._toast = (message, time.perf_counter() + duration_s)

    def hit_test(
        self, pos: tuple[int, int], state: GameState
    ) -> tuple[Action | None, tuple[int, int] | None]:
        """Map screen coordinate to an actual legal landing, wall edge, or board cell."""
        n = state.board_size
        px, py = pos
        margin = self._gap
        if not (
            self._origin_x - margin <= px <= self._origin_x + self._board_px + margin
            and self._origin_y - margin <= py <= self._origin_y + self._board_px + margin
        ):
            return None, None

        # 1. Check horizontal & vertical interior wall channels (with generous hit margin)
        pad = 3
        for r in range(n - 1):
            for c in range(n):
                if self.h_wall_rect(r, c).inflate(0, pad * 2).collidepoint(px, py):
                    return Action.wall_h(r, c), None
        for r in range(n):
            for c in range(n - 1):
                if self.v_wall_rect(r, c).inflate(pad * 2, 0).collidepoint(px, py):
                    return Action.wall_v(r, c), None

        # 2. Check grid cells -> map orthogonal neighbor of current player to MOVE
        for r in range(n):
            for c in range(n):
                if self.cell_rect(r, c).collidepoint(px, py):
                    for action, landing in state.movement_destinations().items():
                        if landing == (r, c):
                            return action, (r, c)
                    return None, (r, c)
        return None, None

    def update_hover(
        self, pos: tuple[int, int], state: GameState, *, interactive: bool
    ) -> None:
        if not interactive or state.is_terminal:
            self._hover_action = None
            self._hover_cell = None
            self._hover_legal = False
            self._hover_reason = ""
            return
        act, cell = self.hit_test(pos, state)
        self._hover_action = act
        self._hover_cell = cell
        if act is not None:
            ok, reason = state.check_action_legality(act)
            self._hover_legal = ok
            self._hover_reason = reason
        else:
            self._hover_legal = False
            self._hover_reason = ""

    def handle_click(
        self, pos: tuple[int, int], state: GameState, *, interactive: bool
    ) -> Action | None:
        """Process left click; returns legal Action or triggers illegal feedback toast."""
        if not interactive or state.is_terminal:
            return None
        act, cell = self.hit_test(pos, state)
        if act is None:
            if cell is not None and cell != state.positions[state.current_player]:
                self.show_toast("No legal step, jump or diagonal to that square.", duration_s=2.1)
            return None
        ok, reason = state.check_action_legality(act)
        if ok:
            self._toast = None
            return act
        self.show_toast(reason, duration_s=2.1)
        return None

    def _interpolated_pawn_center(
        self, player: int, rc: tuple[int, int], now: float
    ) -> tuple[float, float]:
        anim = self._pawn_anims.get(player)
        if anim is not None:
            from_rc, to_rc, start_t, dur = anim
            if to_rc == rc:
                u = (now - start_t) / max(1e-6, dur)
                if u < 1.0:
                    # Smooth cubic ease-out
                    eased = 1.0 - (1.0 - max(0.0, u)) ** 3
                    r0, c0 = self.cell_rect(*from_rc).center
                    r1, c1 = self.cell_rect(*to_rc).center
                    return (r0 + (r1 - r0) * eased, c0 + (c1 - c0) * eased)
                del self._pawn_anims[player]
            else:
                del self._pawn_anims[player]
        cx, cy = self.cell_rect(*rc).center
        return float(cx), float(cy)

    def draw(
        self,
        surface: pygame.Surface,
        fonts: FontManager,
        state: GameState,
        *,
        interactive: bool = True,
        show_shortest_paths: bool = False,
        show_coordinates: bool = True,
        highlight_action: Action | None = None,
        last_action: Action | None = None,
    ) -> None:
        now = time.perf_counter()
        n = state.board_size
        self.set_rect(self.rect, n)

        # Outer minimalist slate board frame
        frame = pygame.Rect(
            self._origin_x - 20,
            self._origin_y - 20,
            self._board_px + 40,
            self._board_px + 40,
        )
        draw_rounded_panel(
            surface, frame, fill=PALETTE.board_frame, border=PALETTE.border_strong, radius=14, border_width=2
        )

        # Goal-row luminous accent strips (North = Amber P0 goal, South = Teal P1 goal)
        top_strip = pygame.Rect(self._origin_x + 8, self._origin_y - 11, self._board_px - 16, 4)
        bot_strip = pygame.Rect(
            self._origin_x + 8, self._origin_y + self._board_px + 7, self._board_px - 16, 4
        )
        pygame.draw.rect(surface, PALETTE.p0, top_strip, border_radius=2)
        pygame.draw.rect(surface, PALETTE.p1, bot_strip, border_radius=2)

        # Draw grid squares
        landings = state.movement_destinations() if interactive else {}
        legal_move_targets = set(landings.values())

        for r in range(n):
            for c in range(n):
                cr = self.cell_rect(r, c)
                base_col = PALETTE.tile if (r + c) % 2 == 0 else PALETTE.tile_alt
                if (r, c) == self._hover_cell and (r, c) in legal_move_targets:
                    base_col = PALETTE.tile_hover
                pygame.draw.rect(surface, base_col, cr, border_radius=max(4, self._tile_size // 10))
                # Subtle goal row tint
                if r == 0:
                    pygame.draw.rect(
                        surface, PALETTE.p0_soft, cr, width=1, border_radius=max(4, self._tile_size // 10)
                    )
                elif r == n - 1:
                    pygame.draw.rect(
                        surface, PALETTE.p1_soft, cr, width=1, border_radius=max(4, self._tile_size // 10)
                    )

        # Coordinates along outer margin
        if show_coordinates:
            cf = fonts.get(11, mono=True)
            for i in range(n):
                # Column index at top
                cx = self.cell_rect(0, i).centerx
                c_txt = cf.render(str(i), True, PALETTE.text_dim)
                surface.blit(c_txt, (cx - c_txt.get_width() // 2, frame.top - 16))
                # Row index at left
                cy = self.cell_rect(i, 0).centery
                r_txt = cf.render(str(i), True, PALETTE.text_dim)
                surface.blit(r_txt, (frame.left - 16, cy - r_txt.get_height() // 2))

        # Optional shortest-path visualization
        if show_shortest_paths:
            for p, col in ((0, PALETTE.p0), (1, PALETTE.p1)):
                path = state.shortest_path(p)
                if path and len(path) >= 2:
                    offset = -4 if p == 0 else 4
                    pts = [
                        (self.cell_rect(r, c).centerx + offset, self.cell_rect(r, c).centery + offset)
                        for r, c in path
                    ]
                    pygame.draw.lines(surface, col, False, pts, 3)
                    for px, py in pts[1:]:
                        pygame.draw.circle(surface, col, (px, py), 4)

        # Legal move highlight rings for active player
        if legal_move_targets:
            pulse = 0.5 + 0.5 * math.sin(now * 4.5)
            ring_col = PALETTE.p0 if state.current_player == 0 else PALETTE.p1
            radius = max(7, int(self._tile_size * (0.21 + 0.03 * pulse)))
            cur_r, cur_c = state.positions[state.current_player]
            for r, c in legal_move_targets:
                center = self.cell_rect(r, c).center
                pygame.draw.circle(surface, ring_col, center, radius, width=2)
                if abs(r - cur_r) == 2 or abs(c - cur_c) == 2:
                    # Double ring distinguishes a straight jump destination.
                    pygame.draw.circle(surface, ring_col, center, radius + 5, width=2)
                    glyph = fonts.get(max(11, radius // 2), bold=True).render("J", True, ring_col)
                    surface.blit(glyph, glyph.get_rect(center=center))
                elif r != cur_r and c != cur_c:
                    x, y = center
                    d = max(4, radius // 4)
                    pygame.draw.polygon(surface, ring_col, [(x, y-d), (x+d, y), (x, y+d), (x-d, y)], width=2)
                else:
                    pygame.draw.circle(surface, ring_col, center, 4)

        # Highlight recommended / exact optimal action if supplied (e.g. Analyze screen)
        if highlight_action is not None:
            if highlight_action.kind is ActionType.MOVE and highlight_action.direction is not None:
                landing = state.resolve_movement(highlight_action)
                if landing is not None:
                    tr, tc = landing
                    pygame.draw.rect(
                        surface,
                        PALETTE.success,
                        self.cell_rect(tr, tc).inflate(-4, -4),
                        width=3,
                        border_radius=8,
                    )
            elif highlight_action.kind is ActionType.WALL_H:
                pygame.draw.rect(
                    surface,
                    PALETTE.success,
                    self.h_wall_rect(highlight_action.row, highlight_action.col),
                    border_radius=4,
                )
            elif highlight_action.kind is ActionType.WALL_V:
                pygame.draw.rect(
                    surface,
                    PALETTE.success,
                    self.v_wall_rect(highlight_action.row, highlight_action.col),
                    border_radius=4,
                )

        # Placed permanent walls
        for wr, wc in state.list_h_walls():
            wrect = self.h_wall_rect(wr, wc)
            is_last = (
                last_action is not None
                and last_action.kind is ActionType.WALL_H
                and last_action.row == wr
                and last_action.col == wc
            )
            fill = PALETTE.p0_light if (is_last and state.current_player == 1) else (
                PALETTE.p1_light if (is_last and state.current_player == 0) else PALETTE.wall
            )
            pygame.draw.rect(surface, fill, wrect, border_radius=4)
            pygame.draw.rect(surface, PALETTE.wall_edge, wrect, width=1, border_radius=4)

        for wr, wc in state.list_v_walls():
            wrect = self.v_wall_rect(wr, wc)
            is_last = (
                last_action is not None
                and last_action.kind is ActionType.WALL_V
                and last_action.row == wr
                and last_action.col == wc
            )
            fill = PALETTE.p0_light if (is_last and state.current_player == 1) else (
                PALETTE.p1_light if (is_last and state.current_player == 0) else PALETTE.wall
            )
            pygame.draw.rect(surface, fill, wrect, border_radius=4)
            pygame.draw.rect(surface, PALETTE.wall_edge, wrect, width=1, border_radius=4)

        # Hover wall preview (legal emerald / illegal crimson)
        if interactive and self._hover_action is not None and self._hover_action.kind is not ActionType.MOVE:
            hact = self._hover_action
            prect = (
                self.h_wall_rect(hact.row, hact.col)
                if hact.kind is ActionType.WALL_H
                else self.v_wall_rect(hact.row, hact.col)
            )
            pcol = PALETTE.wall_preview_ok if self._hover_legal else PALETTE.wall_preview_bad
            preview_surf = pygame.Surface((prect.width, prect.height), pygame.SRCALPHA)
            pygame.draw.rect(
                preview_surf, (*pcol, 190), preview_surf.get_rect(), border_radius=4
            )
            surface.blit(preview_surf, prect.topleft)

        # Pawns with smooth glide interpolation and active-turn halo
        pawn_r = max(10, int(self._tile_size * 0.34))
        for p, main_col, light_col in (
            (0, PALETTE.p0, PALETTE.p0_light),
            (1, PALETTE.p1, PALETTE.p1_light),
        ):
            cx, cy = self._interpolated_pawn_center(p, state.positions[p], now)
            icx, icy = int(round(cx)), int(round(cy))
            # Active player turn aura
            if not state.is_terminal and state.current_player == p:
                halo_r = pawn_r + 6
                halo = pygame.Surface((halo_r * 2 + 4, halo_r * 2 + 4), pygame.SRCALPHA)
                pygame.draw.circle(halo, (*main_col, 55), (halo_r + 2, halo_r + 2), halo_r)
                surface.blit(halo, (icx - halo_r - 2, icy - halo_r - 2))
            # Soft drop shadow
            pygame.draw.circle(surface, (8, 10, 16), (icx, icy + 3), pawn_r)
            # Core disc + inner specular ring
            pygame.draw.circle(surface, main_col, (icx, icy), pawn_r)
            pygame.draw.circle(surface, light_col, (icx, icy), pawn_r, width=2)
            pygame.draw.circle(surface, light_col, (icx - pawn_r // 4, icy - pawn_r // 4), max(2, pawn_r // 5))
            # Crisp player label inside pawn
            pf = fonts.get(max(11, pawn_r), bold=True)
            ptxt = pf.render("1" if p == 0 else "2", True, (14, 18, 25))
            surface.blit(ptxt, (icx - ptxt.get_width() // 2, icy - ptxt.get_height() // 2))

        # Hover illegal reason tooltip or active toast notification at bottom of board frame
        banner_msg: str | None = None
        banner_col = PALETTE.danger
        if self._toast is not None:
            if now < self._toast[1]:
                banner_msg = self._toast[0]
            else:
                self._toast = None
        elif (
            interactive
            and self._hover_action is not None
            and not self._hover_legal
            and self._hover_reason
        ):
            banner_msg = self._hover_reason

        if banner_msg:
            bf = fonts.get(12, bold=True)
            tw = min(self._board_px + 20, bf.size(banner_msg)[0] + 24)
            brect = pygame.Rect(frame.centerx - tw // 2, frame.bottom + 6, tw, 26)
            draw_rounded_panel(surface, brect, fill=(45, 22, 26), border=banner_col, radius=6)
            render_text_clipped(
                surface,
                bf,
                banner_msg,
                (254, 202, 202),
                (brect.x + 10, brect.y + 5),
                brect.width - 20,
            )


def draw_player_banner(
    surface: pygame.Surface,
    fonts: FontManager,
    rect: pygame.Rect,
    *,
    player_index: int,
    name: str,
    walls_remaining: int,
    max_walls: int,
    shortest_dist: int | None,
    is_active: bool,
    is_thinking: bool = False,
) -> None:
    """Render sleek player HUD strip with turn indicator, shortest path, and wall pips."""
    accent = PALETTE.p0 if player_index == 0 else PALETTE.p1
    border = accent if is_active else PALETTE.border
    draw_rounded_panel(
        surface,
        rect,
        fill=PALETTE.surface,
        border=border,
        radius=10,
        border_width=2 if is_active else 1,
    )

    # Color dot + Name
    pygame.draw.circle(surface, accent, (rect.x + 18, rect.centery), 7)
    nf = fonts.get(14, bold=True)
    title = f"P{player_index + 1}: {name}"
    if is_thinking:
        title += "  [Thinking...]"
    render_text_clipped(
        surface, nf, title, PALETTE.text, (rect.x + 34, rect.y + 8), rect.width // 2
    )

    # Shortest distance pill
    dist_txt = f"Graph dist: {shortest_dist}" if shortest_dist is not None else "Graph dist: -"
    df = fonts.get(12, mono=True)
    surface.blit(df.render(dist_txt, True, PALETTE.text_muted), (rect.x + 34, rect.y + 27))

    # Wall inventory visual pips on right side
    w_lbl = f"Walls: {walls_remaining}/{max_walls}"
    wf = fonts.get(12, mono=True)
    w_surf = wf.render(w_lbl, True, PALETTE.text_muted)
    surface.blit(w_surf, (rect.right - w_surf.get_width() - 12, rect.y + 7))

    pip_count = min(max_walls, 12)
    if pip_count > 0:
        pip_w, pip_h, pip_gap = 12, 6, 4
        total_w = pip_count * pip_w + (pip_count - 1) * pip_gap
        start_x = rect.right - total_w - 12
        py = rect.y + 29
        for i in range(pip_count):
            filled = i < walls_remaining
            col = accent if filled else (42, 50, 64)
            pygame.draw.rect(
                surface, col, (start_x + i * (pip_w + pip_gap), py, pip_w, pip_h), border_radius=2
            )
