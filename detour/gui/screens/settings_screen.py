"""Settings & Live Hardware Profiling screen."""

from __future__ import annotations

from typing import Any
import pygame

from detour.benchmark.profiler import (
    collect_hardware_snapshot,
    profile_engine_throughput,
    profile_neural_inference,
)
from detour.gui.screens.base import Screen
from detour.gui.theme import PALETTE, FontManager, draw_badge, draw_rounded_panel, render_text_clipped
from detour.gui.widgets import Button, CycleSelector, ToggleSwitch
from detour.gui.workers import AsyncJob


class SettingsScreen(Screen):
    """Manage persistent defaults, visual preferences, and hardware diagnostics/profiling."""

    screen_id = "settings"

    def __init__(self, app) -> None:
        super().__init__(app)
        self.hw_snapshot: dict[str, Any] = collect_hardware_snapshot()
        self.profile_job: AsyncJob[dict[str, Any]] = AsyncJob("hw-profile")
        self.profile_result: dict[str, Any] | None = None
        self.status_text: str = "Settings persist to data/settings.json inside the project workspace."

        s = app.settings
        self.sel_board = CycleSelector(
            pygame.Rect(0, 0, 220, 44),
            "Default Board Size",
            [(str(n), f"{n} x {n}") for n in (3, 4, 5, 6, 7, 8, 9)],
        )
        self.sel_board.set_value(str(s.default_board_size))

        self.sel_walls = CycleSelector(
            pygame.Rect(0, 0, 220, 44),
            "Default Walls / Player",
            [(str(w), str(w)) for w in (0, 2, 4, 6, 8, 10, 12)],
        )
        self.sel_walls.set_value(str(s.default_walls_per_player))

        self.sel_plies = CycleSelector(
            pygame.Rect(0, 0, 220, 44),
            "Default Max Plies",
            [(str(p), str(p)) for p in (40, 80, 120, 200, 300)],
        )
        self.sel_plies.set_value(str(s.default_max_plies))

        self.sel_device = CycleSelector(
            pygame.Rect(0, 0, 220, 44),
            "Preferred PyTorch Device",
            [("auto", "Auto (CUDA if available)"), ("cuda", "CUDA GPU"), ("cpu", "CPU Fallback")],
        )
        self.sel_device.set_value(s.preferred_device)

        self.sel_anim = CycleSelector(
            pygame.Rect(0, 0, 220, 44),
            "Animation Speed",
            [("0.6", "Relaxed (0.6x)"), ("1.0", "Standard (1.0x)"), ("1.8", "Snappy (1.8x)")],
        )
        self.sel_anim.set_value(str(s.animation_speed))

        self.sel_delay = CycleSelector(
            pygame.Rect(0, 0, 220, 44),
            "AI Spectate Move Delay",
            [("60", "60 ms"), ("180", "180 ms"), ("400", "400 ms"), ("800", "800 ms")],
        )
        self.sel_delay.set_value(str(s.ai_move_delay_ms))

        self.tog_paths = ToggleSwitch(pygame.Rect(0, 0, 280, 26), "Show Shortest Paths by Default", value=s.show_shortest_paths)
        self.tog_coords = ToggleSwitch(pygame.Rect(0, 0, 280, 26), "Show Board Coordinates", value=s.show_coordinates)
        self.tog_analysis = ToggleSwitch(pygame.Rect(0, 0, 280, 26), "Show AI Analysis Panel by Default", value=s.show_analysis_panel)

        self.btn_save = Button(pygame.Rect(0, 0, 160, 36), "Save Settings", variant="primary")
        self.btn_profile = Button(pygame.Rect(0, 0, 210, 36), "Run CPU vs GPU Profiler", variant="success")

        self._left_card = pygame.Rect(0, 0, 520, 560)
        self._right_card = pygame.Rect(0, 0, 560, 560)

    def _save(self) -> None:
        s = self.app.settings
        s.default_board_size = int(self.sel_board.value)
        s.default_walls_per_player = int(self.sel_walls.value)
        s.default_max_plies = int(self.sel_plies.value)
        s.preferred_device = self.sel_device.value
        s.animation_speed = float(self.sel_anim.value)
        s.ai_move_delay_ms = int(self.sel_delay.value)
        s.show_shortest_paths = self.tog_paths.value
        s.show_coordinates = self.tog_coords.value
        s.show_analysis_panel = self.tog_analysis.value
        out = s.save(self.app.paths)
        self.status_text = f"Saved settings to {out.name}."

    def _run_profiler(self) -> None:
        if self.profile_job.is_running:
            return
        self.status_text = "Profiling pure-Python engine & CPU vs CUDA inference..."

        def _work(_cancel, _prog) -> dict[str, Any]:
            eng = profile_engine_throughput(board_size=7, walls_per_player=8, num_games=60, seed=7)
            nn = profile_neural_inference(board_size=7, batch_sizes=(1, 8, 32, 128), iterations=20)
            return {"engine": eng, "neural": nn}

        self.profile_job.start(_work)

    def _layout(self, w: int, h: int) -> None:
        top_y = 76
        pad = 24
        card_w = (w - 3 * pad) // 2
        card_h = max(460, h - top_y - pad)
        self._left_card = pygame.Rect(pad, top_y, card_w, card_h)
        self._right_card = pygame.Rect(self._left_card.right + pad, top_y, w - self._left_card.right - 2 * pad, card_h)

        lx = self._left_card.x + 20
        ly = self._left_card.y + 52
        col_w = (self._left_card.width - 56) // 2

        self.sel_board.rect = pygame.Rect(lx, ly, col_w, 44)
        self.sel_walls.rect = pygame.Rect(lx + col_w + 16, ly, col_w, 44)
        ly += 60
        self.sel_plies.rect = pygame.Rect(lx, ly, col_w, 44)
        self.sel_device.rect = pygame.Rect(lx + col_w + 16, ly, col_w, 44)
        ly += 60
        self.sel_anim.rect = pygame.Rect(lx, ly, col_w, 44)
        self.sel_delay.rect = pygame.Rect(lx + col_w + 16, ly, col_w, 44)
        ly += 68

        tw = self._left_card.width - 40
        self.tog_paths.rect = pygame.Rect(lx, ly, tw, 28)
        ly += 36
        self.tog_coords.rect = pygame.Rect(lx, ly, tw, 28)
        ly += 36
        self.tog_analysis.rect = pygame.Rect(lx, ly, tw, 28)
        ly += 52
        self.btn_save.rect = pygame.Rect(lx, ly, 170, 36)

        self.btn_profile.rect = pygame.Rect(self._right_card.x + 20, self._right_card.y + 230, 220, 36)

    def handle_event(self, event: pygame.event.Event) -> None:
        if self.handle_header_event(event):
            return
        for w in (
            self.sel_board,
            self.sel_walls,
            self.sel_plies,
            self.sel_device,
            self.sel_anim,
            self.sel_delay,
            self.tog_paths,
            self.tog_coords,
            self.tog_analysis,
        ):
            w.handle_event(event)
        if self.btn_save.handle_event(event):
            self._save()
            return
        self.btn_profile.enabled = not self.profile_job.is_running
        if self.btn_profile.handle_event(event):
            self._run_profiler()

    def update(self, dt: float) -> None:
        done, res, err = self.profile_job.consume_if_done()
        if done:
            if err:
                self.status_text = f"Profile error: {err.splitlines()[0]}"
            elif res is not None:
                self.profile_result = res
                self.status_text = "Hardware profile complete."

    def draw(self, surface: pygame.Surface, fonts: FontManager) -> None:
        w, h = surface.get_size()
        self._layout(w, h)
        surface.fill(PALETTE.bg)
        self.draw_header(surface, fonts)

        # Left card: Application & Game Settings
        draw_rounded_panel(surface, self._left_card, fill=PALETTE.surface, border=PALETTE.border, radius=12)
        surface.blit(
            fonts.get(17, bold=True).render("Application & Default Rules", True, PALETTE.text),
            (self._left_card.x + 20, self._left_card.y + 16),
        )
        for widget in (
            self.sel_board,
            self.sel_walls,
            self.sel_plies,
            self.sel_device,
            self.sel_anim,
            self.sel_delay,
            self.tog_paths,
            self.tog_coords,
            self.tog_analysis,
            self.btn_save,
        ):
            widget.draw(surface, fonts)
        render_text_clipped(
            surface,
            fonts.get(12),
            self.status_text,
            PALETTE.success,
            (self._left_card.x + 20, self._left_card.bottom - 32),
            self._left_card.width - 40,
        )

        # Right card: Hardware Diagnostics & Empirical Profiler
        draw_rounded_panel(surface, self._right_card, fill=PALETTE.surface, border=PALETTE.border, radius=12)
        rx = self._right_card.x + 20
        ry = self._right_card.y + 16
        rw = self._right_card.width - 40
        surface.blit(
            fonts.get(17, bold=True).render("Local Hardware & Compute Profiler", True, PALETTE.text),
            (rx, ry),
        )
        ry += 38

        mono = fonts.get(12, mono=True)
        hw = self.hw_snapshot
        lines = [
            f"OS / Python : {hw.get('platform')} | Python {hw.get('python_version')}",
            f"CPU Cores   : {hw.get('cpu_logical_cores')} logical threads",
            f"System RAM  : {hw.get('ram_total_gb')} GB ({hw.get('ram_used_percent')}% used)",
            f"PyTorch     : {hw.get('torch_version', 'unavailable')}",
            f"GPU Device  : {hw.get('gpu_name') or 'None (CPU Fallback)'}",
            f"VRAM / BF16 : {hw.get('gpu_vram_gb') or '-'} GB | BF16={hw.get('bf16_supported')}",
            f"Workspace   : {self.app.paths.root}",
        ]
        for line in lines:
            render_text_clipped(surface, mono, line, PALETTE.text_muted, (rx, ry), rw)
            ry += 22

        self.btn_profile.draw(surface, fonts)
        if self.profile_job.is_running:
            draw_badge(
                surface,
                fonts,
                "PROFILING...",
                (self.btn_profile.rect.right + 12, self.btn_profile.rect.y + 6),
                bg=PALETTE.accent,
                fg=(255, 255, 255),
                size=11,
            )

        py = self.btn_profile.rect.bottom + 20
        if self.profile_result is not None:
            eng = self.profile_result["engine"]
            nn = self.profile_result["neural"]
            surface.blit(fonts.get(14, bold=True).render("Measured Throughput (7x7 Board)", True, PALETTE.text), (rx, py))
            py += 26
            surface.blit(
                mono.render(
                    f"Pure-Python Engine : {eng['plies_per_second']:,.0f} plies/s ({eng['games_per_second']:.1f} games/s)",
                    True,
                    PALETTE.p0_light,
                ),
                (rx, py),
            )
            py += 26
            surface.blit(
                fonts.get(12, bold=True).render("DetourResNet (Compact 4x64) Inference — Samples / sec:", True, PALETTE.text),
                (rx, py),
            )
            py += 22
            surface.blit(mono.render(f"{'Batch':<8} {'CPU (samp/s)':<18} {'CUDA (samp/s)':<18} {'Speedup'}", True, PALETTE.text_dim), (rx, py))
            py += 18
            cpu_res = nn["results"].get("cpu", {})
            gpu_res = nn["results"].get("cuda", {})
            for bs in (1, 8, 32, 128):
                k = f"batch_{bs}"
                c_sps = cpu_res.get(k, {}).get("samples_per_second", 0.0)
                g_sps = gpu_res.get(k, {}).get("samples_per_second", 0.0)
                ratio = f"{g_sps / c_sps:.2f}x" if c_sps > 0 and g_sps > 0 else "n/a"
                row_txt = f"{bs:<8} {c_sps:<18.1f} {g_sps:<18.1f} {ratio}"
                surface.blit(mono.render(row_txt, True, PALETTE.text), (rx, py))
                py += 20
        else:
            surface.blit(
                fonts.get(12).render(
                    "Click 'Run CPU vs GPU Profiler' to empirically measure engine & batched inference speed.",
                    True,
                    PALETTE.text_dim,
                ),
                (rx, py),
            )
