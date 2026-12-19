"""AI Analysis Panel displaying candidate actions, proof status, metrics, and PV."""

from __future__ import annotations

import pygame

from detour.agents.base import AgentDecision, ProofStatus
from detour.engine import GameState
from detour.gui.theme import (
    PALETTE,
    FontManager,
    draw_badge,
    draw_rounded_panel,
    render_text_clipped,
)


def _proof_badge_colors(status: ProofStatus) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    if status is ProofStatus.PROVEN_WIN:
        return PALETTE.success, (10, 20, 16)
    if status is ProofStatus.PROVEN_LOSS:
        return PALETTE.danger, (25, 10, 12)
    if status is ProofStatus.PROVEN_DRAW:
        return PALETTE.warning, (24, 18, 8)
    if status is ProofStatus.SEARCH_SUPPORTED:
        return PALETTE.accent, (250, 250, 255)
    if status is ProofStatus.NEURAL_ESTIMATED:
        return PALETTE.violet, (18, 12, 28)
    if status is ProofStatus.HEURISTIC_ESTIMATED:
        return (56, 189, 248), (10, 20, 28)
    return (100, 116, 139), (245, 248, 252)


def draw_analysis_panel(
    surface: pygame.Surface,
    fonts: FontManager,
    rect: pygame.Rect,
    state: GameState,
    decision: AgentDecision | None,
    *,
    decision_mover: int | None = None,
    is_thinking: bool = False,
) -> None:
    """Render structured AI telemetry, epistemic status, evaluation bar, PV, and top candidates."""
    draw_rounded_panel(surface, rect, fill=PALETTE.surface, border=PALETTE.border, radius=12)

    x = rect.x + 14
    y = rect.y + 12
    w = rect.width - 28

    # Header
    surface.blit(fonts.get(15, bold=True).render("AI Analysis", True, PALETTE.text), (x, y))
    if is_thinking:
        draw_badge(
            surface, fonts, "COMPUTING", (rect.right - 96, y - 1), bg=PALETTE.accent, fg=(255, 255, 255), size=11
        )
    y += 28

    if decision is None:
        msg = fonts.get(12).render(
            "Make a move or let an AI play to inspect search telemetry.",
            True,
            PALETTE.text_dim,
        )
        render_text_clipped(surface, fonts.get(12), "Waiting for AI decision...", PALETTE.text_dim, (x, y), w)
        return

    # Epistemic Proof Status Badge (mathematically proven vs estimated)
    bg_col, fg_col = _proof_badge_colors(decision.proof_status)
    tag = (
        f"PROVEN: {decision.proof_status.label.upper()}"
        if decision.proof_status.is_proven
        else f"ESTIMATED: {decision.proof_status.label.upper()}"
    )
    badge_r = draw_badge(surface, fonts, tag, (x, y), bg=bg_col, fg=fg_col, size=11)
    y = badge_r.bottom + 6

    if decision.is_untrained_model:
        warn_r = draw_badge(
            surface,
            fonts,
            "UNTRAINED MODEL (RANDOM WEIGHTS)",
            (x, y),
            bg=PALETTE.warning,
            fg=(24, 16, 6),
            size=11,
        )
        y = warn_r.bottom + 6

    # Value Evaluation Bar (normalized to P0 vs P1 advantage)
    val = decision.value_estimate if decision.value_estimate is not None else 0.0
    mover = decision_mover if decision_mover is not None else 0
    val_p0 = val if mover == 0 else -val
    p0_frac = max(0.02, min(0.98, 0.5 + 0.5 * max(-1.0, min(1.0, val_p0))))

    bar_lbl = f"Value (mover P{mover + 1}): {val:+.3f}"
    surface.blit(fonts.get(12, mono=True).render(bar_lbl, True, PALETTE.text_muted), (x, y))
    y += 18
    bar_rect = pygame.Rect(x, y, w, 12)
    pygame.draw.rect(surface, PALETTE.p1, bar_rect, border_radius=6)
    p0_w = int(bar_rect.width * p0_frac)
    pygame.draw.rect(surface, PALETTE.p0, pygame.Rect(x, y, p0_w, 12), border_radius=6)
    # Center midline
    pygame.draw.line(surface, (14, 18, 25), (bar_rect.centerx, y), (bar_rect.centerx, y + 12), 2)
    y += 22

    # Key search statistics grid
    mono = fonts.get(12, mono=True)
    lbl_f = fonts.get(11)
    metrics = [
        ("Agent", decision.agent_id),
        ("Chosen", state.describe_action(decision.action, include_landing=True)),
        ("Time", f"{decision.decision_time_s * 1000.0:.1f} ms"),
        ("Depth", str(decision.search_depth) if decision.search_depth is not None else "-"),
        ("Nodes", f"{decision.nodes_explored:,}"),
        ("Visits/Sims", f"{decision.simulations:,}" if decision.simulations > 0 else "-"),
    ]
    col_w = w // 2
    for idx, (k, v) in enumerate(metrics):
        cx = x + (idx % 2) * col_w
        cy = y + (idx // 2) * 34
        surface.blit(lbl_f.render(k, True, PALETTE.text_dim), (cx, cy))
        render_text_clipped(surface, mono, v, PALETTE.text, (cx, cy + 14), col_w - 6)
    y += ((len(metrics) + 1) // 2) * 34 + 6

    # Exact Solver Status
    if decision.solver_status:
        surface.blit(lbl_f.render("Exact Solver Status", True, PALETTE.text_dim), (x, y))
        y += 15
        render_text_clipped(surface, mono, decision.solver_status, PALETTE.success if "PROVEN" in decision.solver_status else PALETTE.text_muted, (x, y), w)
        y += 20

    # Principal Variation
    if decision.principal_variation:
        surface.blit(lbl_f.render("Principal Variation", True, PALETTE.text_dim), (x, y))
        y += 15
        pv_str = state.describe_variation(decision.principal_variation[:8])
        render_text_clipped(surface, mono, pv_str, PALETTE.p0_light, (x, y), w)
        y += 22

    # Divider
    pygame.draw.line(surface, PALETTE.border, (x, y), (x + w, y), 1)
    y += 10

    # Top Candidate Actions table with mini bar
    surface.blit(fonts.get(13, bold=True).render("Top Candidates", True, PALETTE.text), (x, y))
    y += 22

    max_visits = max((c.visits for c in decision.candidates), default=0)
    for cand in decision.candidates[:8]:
        if y + 24 > rect.bottom - 34:
            break
        act_str = state.describe_action(cand.action)
        is_best = cand.action == decision.action
        act_col = PALETTE.p0_light if is_best else PALETTE.text
        surface.blit(mono.render(act_str, True, act_col), (x, y))

        # Show visit/prior bar
        bar_x = x + 64
        bar_w = max(40, w - 154)
        bar_r = pygame.Rect(bar_x, y + 4, bar_w, 8)
        pygame.draw.rect(surface, (28, 35, 48), bar_r, border_radius=4)

        if max_visits > 0 and cand.visits > 0:
            frac = cand.visits / max_visits
            detail = f"N={cand.visits}"
        elif cand.prior_prob is not None:
            frac = max(0.0, min(1.0, cand.prior_prob))
            detail = f"P={cand.prior_prob:.2f}"
        elif cand.value is not None:
            frac = 0.5 + 0.5 * max(-1.0, min(1.0, cand.value))
            detail = f"V={cand.value:+.2f}"
        else:
            frac = 0.5
            detail = f"{cand.score:.2f}"

        fill_col = PALETTE.accent_hover if is_best else PALETTE.border_strong
        pygame.draw.rect(
            surface, fill_col, pygame.Rect(bar_x, y + 4, max(3, int(bar_w * frac)), 8), border_radius=4
        )
        v_txt = (
            f"{detail} ({cand.value:+.2f})"
            if cand.value is not None and not detail.startswith("V=")
            else detail
        )
        render_text_clipped(surface, fonts.get(11, mono=True), v_txt, PALETTE.text_muted, (bar_x + bar_w + 6, y + 1), 90)
        y += 23

    # Notes footer
    if decision.notes and rect.bottom - y >= 22:
        render_text_clipped(
            surface, fonts.get(11), decision.notes, PALETTE.text_dim, (x, rect.bottom - 22), w
        )
