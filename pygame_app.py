"""
Pygame entry point for Virus vs. The World.

This script replaces the legacy Streamlit ``app.py`` as the primary "testing
application" for the simulation. It opens a single OS window and renders all
the panels (single-region SEIR + daily flows + multi-region pentagon /
travel matrix / focused-region SEIRD) at the display refresh rate. Engine
math (``engine/seir_model.py`` and ``engine/multi_region_seird.py``) is used
unchanged — Pygame is a strict swap of the rendering & event-loop layer.

Run with::

    python pygame_app.py

Keybinds:
    Space    Pause / resume the simulation clock.
    R        Reset compartments + re-roll the multi-region world.
    M        Regenerate the Markov travel matrix only.
    G        Re-roll only the population partition + origin region.
    D        Toggle deterministic / stochastic mode.
    1..5     Focus a specific region in the per-region SEIRD panel.
    [ / ]    Cycle focused region left/right.
    +/-      Faster / slower simulation (steps per frame).
    Esc      Quit.
"""

from __future__ import annotations

import sys

import pygame

from pygame_ui import theme as T
from pygame_ui.charts import (
    draw_bar_chart,
    draw_heatmap,
    draw_legend,
    draw_line_chart,
    draw_panel,
    draw_pentagon,
)
from pygame_ui.controller import SimController, SimParams
from pygame_ui.widgets import Button, Slider, Toggle


# ---------------------------------------------------------------------------
# Window / loop constants
# ---------------------------------------------------------------------------
WINDOW_W: int = 1500
WINDOW_H: int = 900
TARGET_FPS: int = 60

# Sim substeps per rendered frame. Default 4 → at 60 fps this advances
# ~4 * dt * 60 = 24 sim days per real second when dt = 0.1.
DEFAULT_STEPS_PER_FRAME: int = 4
MIN_STEPS_PER_FRAME: int = 1
MAX_STEPS_PER_FRAME: int = 32


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------
def _build_layout() -> dict[str, pygame.Rect]:
    """
    Compute every panel rect from the window dimensions.

    Returned keys:
        ``header``, ``footer``,
        ``seir``, ``infections``, ``deaths``,
        ``pentagon``, ``heatmap``, ``focus``,
        ``controls``.
    """
    pad = T.WINDOW_PAD
    gap = T.PANEL_GAP

    header_h = 36
    footer_h = 24

    body_top = pad + header_h + gap
    body_bot = WINDOW_H - pad - footer_h - gap
    body_h = body_bot - body_top

    # Column widths.
    left_w = 700
    mid_w = 480
    right_w = WINDOW_W - 2 * pad - left_w - mid_w - 2 * gap
    if right_w < 240:
        right_w = 240

    left_x = pad
    mid_x = left_x + left_w + gap
    right_x = mid_x + mid_w + gap

    # Three rows in left & mid columns.
    seir_h = 320
    bars_h = (body_h - seir_h - 2 * gap) // 2
    pentagon_h = 320
    side_h = (body_h - pentagon_h - 2 * gap) // 2

    rects: dict[str, pygame.Rect] = {
        "header": pygame.Rect(pad, pad, WINDOW_W - 2 * pad, header_h),
        "footer": pygame.Rect(
            pad, WINDOW_H - pad - footer_h, WINDOW_W - 2 * pad, footer_h
        ),
        "seir": pygame.Rect(left_x, body_top, left_w, seir_h),
        "infections": pygame.Rect(
            left_x, body_top + seir_h + gap, left_w, bars_h
        ),
        "deaths": pygame.Rect(
            left_x, body_top + seir_h + gap + bars_h + gap, left_w, bars_h
        ),
        "pentagon": pygame.Rect(mid_x, body_top, mid_w, pentagon_h),
        "heatmap": pygame.Rect(
            mid_x, body_top + pentagon_h + gap, mid_w, side_h
        ),
        "focus": pygame.Rect(
            mid_x, body_top + pentagon_h + gap + side_h + gap, mid_w, side_h
        ),
        "controls": pygame.Rect(right_x, body_top, right_w, body_h),
    }
    return rects


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
class VirusApp:
    """Top-level Pygame app — owns the controller, widgets, and event loop."""

    def __init__(self) -> None:
        pygame.init()
        pygame.display.set_caption("Virus vs. The World — Pygame edition")
        self.screen = pygame.display.set_mode((WINDOW_W, WINDOW_H))
        self.clock = pygame.time.Clock()
        self.fonts = T.make_fonts()

        # Visibility toggles for the SEIR line chart.
        self.show_S = True
        self.show_E = True
        self.show_I = True
        self.show_R = True
        self.show_D = True

        self.running_sim = True  # paused/unpaused
        self.steps_per_frame = DEFAULT_STEPS_PER_FRAME

        # Multi-region focus state — region id 0..4 or -1 for "no focus".
        self.focused_region: int = 0

        self.layout = _build_layout()

        self.sim = SimController(SimParams())
        self._build_widgets()
        self._layout_widgets()

    # ----- widget construction -----
    def _build_widgets(self) -> None:
        p = self.sim.params

        self.slider_beta = Slider(
            "β  (transmission)", 0.05, 1.5, p.beta, fmt="{:.3f}",
            on_change=self._on_beta_change,
        )
        self.slider_sigma = Slider(
            "σ  (E→I rate)", 0.02, 1.0, p.sigma, fmt="{:.4f}",
            on_change=self._on_sigma_change,
        )
        self.slider_gamma = Slider(
            "γ  (I→R rate)", 0.02, 1.0, p.gamma, fmt="{:.4f}",
            on_change=self._on_gamma_change,
        )
        self.slider_cfr = Slider(
            "Mortality (CFR)", 0.0, 0.20, p.mortality_rate, fmt="{:.3f}",
            on_change=self._on_cfr_change,
        )
        self.slider_noise = Slider(
            "σ_noise (β-volatility)", 0.0, 0.30, p.sigma_noise, fmt="{:.3f}",
            on_change=self._on_noise_change,
        )
        self.slider_pop = Slider(
            "Population (N)", 1_000, 5_000_000, float(p.population),
            step=1_000, fmt="{:,.0f}",
            on_change=self._on_pop_change,
        )
        self.slider_init = Slider(
            "Initial infected (I₀)", 1, 1000, float(p.initial_infected),
            step=1, fmt="{:,.0f}",
            on_change=self._on_init_change,
        )
        self.slider_dt = Slider(
            "dt  (substep, days)", 0.05, 1.0, p.dt, fmt="{:.2f}",
            on_change=self._on_dt_change,
        )
        self.slider_speed = Slider(
            "Speed (substeps/frame)", MIN_STEPS_PER_FRAME, MAX_STEPS_PER_FRAME,
            float(self.steps_per_frame), step=1, fmt="{:.0f}",
            on_change=self._on_speed_change,
        )

        self.toggle_stoch = Toggle(
            "Stochastic mode", value=p.stochastic, hotkey="D",
            on_change=self._on_stoch_change,
        )

        self.btn_pause = Button("Pause", self._on_pause, hotkey="Space")
        self.btn_reset = Button("Reset", self._on_reset, hotkey="R")
        self.btn_regen_matrix = Button(
            "Regenerate matrix", self._on_regen_matrix, hotkey="M"
        )
        self.btn_regen_world = Button(
            "Re-roll world", self._on_regen_world, hotkey="G"
        )

        self.sliders: list[Slider] = [
            self.slider_beta,
            self.slider_sigma,
            self.slider_gamma,
            self.slider_cfr,
            self.slider_noise,
            self.slider_pop,
            self.slider_init,
            self.slider_dt,
            self.slider_speed,
        ]
        self.buttons: list[Button] = [
            self.btn_pause,
            self.btn_reset,
            self.btn_regen_matrix,
            self.btn_regen_world,
        ]
        self.toggles: list[Toggle] = [self.toggle_stoch]

    def _layout_widgets(self) -> None:
        ctl = self.layout["controls"]
        # Inner padding; leave room for the title + a footer hint inside the
        # panel.
        x = ctl.x + T.PANEL_PAD
        y = ctl.y + T.TITLE_BAR_HEIGHT + 4
        w = ctl.width - 2 * T.PANEL_PAD

        slider_h = 36
        for s in self.sliders:
            s.set_rect(pygame.Rect(x, y, w, slider_h))
            y += slider_h + 4

        # Toggle row.
        y += 4
        toggle_h = 22
        self.toggle_stoch.set_rect(pygame.Rect(x, y, w, toggle_h))
        y += toggle_h + 8

        # Button stack — two per row to save vertical space.
        btn_h = 30
        half_w = (w - 8) // 2
        self.btn_pause.set_rect(pygame.Rect(x, y, half_w, btn_h))
        self.btn_reset.set_rect(pygame.Rect(x + half_w + 8, y, half_w, btn_h))
        y += btn_h + 6
        self.btn_regen_matrix.set_rect(pygame.Rect(x, y, half_w, btn_h))
        self.btn_regen_world.set_rect(pygame.Rect(x + half_w + 8, y, half_w, btn_h))
        y += btn_h + 6

        # Stash the y-cursor so the controls panel can render its footer
        # text directly below the buttons.
        self._controls_text_y = y

    # ----- callbacks -----
    def _on_beta_change(self, v: float) -> None:
        self.sim.params.beta = float(v)
        # Refresh the GBM-drifted live beta so the user-set value is the new
        # baseline; the drift restarts from there.
        self.sim.beta_live = float(v)

    def _on_sigma_change(self, v: float) -> None:
        self.sim.params.sigma = float(v)

    def _on_gamma_change(self, v: float) -> None:
        self.sim.params.gamma = float(v)

    def _on_cfr_change(self, v: float) -> None:
        self.sim.params.mortality_rate = float(v)

    def _on_noise_change(self, v: float) -> None:
        self.sim.params.sigma_noise = float(v)

    def _on_pop_change(self, v: float) -> None:
        self.sim.params.population = int(round(v))

    def _on_init_change(self, v: float) -> None:
        self.sim.params.initial_infected = int(round(v))

    def _on_dt_change(self, v: float) -> None:
        self.sim.params.dt = float(v)

    def _on_speed_change(self, v: float) -> None:
        self.steps_per_frame = max(MIN_STEPS_PER_FRAME, int(round(v)))

    def _on_stoch_change(self, v: bool) -> None:
        self.sim.params.stochastic = bool(v)

    def _on_pause(self) -> None:
        self.running_sim = not self.running_sim
        self.btn_pause.label = "Resume" if not self.running_sim else "Pause"

    def _on_reset(self) -> None:
        self.sim.reset(reseed_world=True)

    def _on_regen_matrix(self) -> None:
        self.sim.regenerate_matrix()

    def _on_regen_world(self) -> None:
        # Re-roll partition + origin but keep the running single-region clock.
        # This matches the legacy "Regenerate world" button.
        self.sim.reset(reseed_world=True)

    # ----- main loop -----
    def run(self) -> None:
        try:
            while True:
                if not self._handle_events():
                    break

                if self.running_sim:
                    for _ in range(self.steps_per_frame):
                        self.sim.step()

                self._draw()
                pygame.display.flip()
                self.clock.tick(TARGET_FPS)
        finally:
            pygame.quit()

    def _handle_events(self) -> bool:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return False
                if event.key == pygame.K_SPACE:
                    self._on_pause()
                elif event.key == pygame.K_r:
                    self._on_reset()
                elif event.key == pygame.K_m:
                    self._on_regen_matrix()
                elif event.key == pygame.K_g:
                    self._on_regen_world()
                elif event.key == pygame.K_d:
                    self.toggle_stoch.toggle()
                elif event.key in (pygame.K_LEFTBRACKET,):
                    self.focused_region = (self.focused_region - 1) % 5
                elif event.key in (pygame.K_RIGHTBRACKET,):
                    self.focused_region = (self.focused_region + 1) % 5
                elif event.key in (
                    pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4, pygame.K_5
                ):
                    self.focused_region = event.key - pygame.K_1
                elif event.key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                    self.steps_per_frame = min(
                        MAX_STEPS_PER_FRAME, self.steps_per_frame + 1
                    )
                    self.slider_speed.value = self.steps_per_frame
                elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                    self.steps_per_frame = max(
                        MIN_STEPS_PER_FRAME, self.steps_per_frame - 1
                    )
                    self.slider_speed.value = self.steps_per_frame
                elif event.key == pygame.K_s:
                    self.show_S = not self.show_S
                elif event.key == pygame.K_e:
                    self.show_E = not self.show_E
                elif event.key == pygame.K_i:
                    self.show_I = not self.show_I
                elif event.key == pygame.K_t:
                    self.show_R = not self.show_R  # 'T' for "tally" / R compartment
                elif event.key == pygame.K_x:
                    self.show_D = not self.show_D
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                # Click on the pentagon to focus a region.
                hits = getattr(self, "_pentagon_hits", {})
                for k, r in hits.items():
                    if r.collidepoint(event.pos):
                        self.focused_region = k
                        break

            for w in self.sliders + self.buttons + self.toggles:
                w.handle_event(event)
        return True

    # ----- drawing -----
    def _draw(self) -> None:
        self.screen.fill(T.BG)
        self._draw_header()
        self._draw_seir()
        self._draw_bars()
        self._draw_pentagon()
        self._draw_heatmap()
        self._draw_focus()
        self._draw_controls()
        self._draw_footer()

    def _draw_header(self) -> None:
        rect = self.layout["header"]
        pygame.draw.rect(self.screen, T.PANEL_BG, rect, border_radius=6)
        pygame.draw.rect(self.screen, T.PANEL_BORDER, rect, width=1, border_radius=6)

        title_surf = self.fonts["header"].render(
            "Virus vs. The World", True, T.TEXT
        )
        self.screen.blit(
            title_surf, (rect.x + 12, rect.centery - title_surf.get_height() // 2)
        )

        # Live status segment, right-aligned.
        sim = self.sim
        p = sim.params
        mode = "stochastic" if p.stochastic else "deterministic"
        running_str = "▶ RUNNING" if self.running_sim else "⏸ paused"
        status = (
            f"t = {sim.t:8.2f} d   |   {mode:13s}  |   "
            f"steps/frame = {self.steps_per_frame:2d}   |   "
            f"fps = {self.clock.get_fps():4.0f}   |   {running_str}"
        )
        status_surf = self.fonts["body"].render(status, True, T.TEXT_DIM)
        self.screen.blit(
            status_surf,
            (
                rect.right - status_surf.get_width() - 12,
                rect.centery - status_surf.get_height() // 2,
            ),
        )

    def _draw_seir(self) -> None:
        rect = self.layout["seir"]
        h = self.sim.history
        series = (
            ("S — Susceptible", h.S, T.COL_S, self.show_S),
            ("E — Exposed",    h.E, T.COL_E, self.show_E),
            ("I — Infected",   h.I, T.COL_I, self.show_I),
            ("R — Recovered",  h.R, T.COL_R, self.show_R),
            ("D — Deceased",   h.D, T.COL_D, self.show_D),
        )
        sub = (
            f"R₀ ≈ {self.sim.params.r0:.2f}   "
            f"β_live = {self.sim.beta_live:.3f}   "
            f"D = {self.sim.single_deaths:,.0f}"
        )
        draw_line_chart(
            self.screen, rect,
            "Single-region SEIRD (live)", self.fonts,
            times=h.times, series=series, subtitle=sub,
        )

    def _draw_bars(self) -> None:
        days_inf, vals_inf = self.sim.daily_series(kind="infections")
        days_d, vals_d = self.sim.daily_series(kind="deaths")
        draw_bar_chart(
            self.screen, self.layout["infections"],
            "Daily new infections", self.fonts,
            days=days_inf, values=vals_inf, color=T.COL_INF_BAR,
            subtitle=f"total = {sum(vals_inf):,.0f}",
        )
        draw_bar_chart(
            self.screen, self.layout["deaths"],
            "Daily deaths", self.fonts,
            days=days_d, values=vals_d, color=T.COL_DEATH_BAR,
            subtitle=f"total = {sum(vals_d):,.0f}",
        )

    def _draw_pentagon(self) -> None:
        rect = self.layout["pentagon"]
        views = self.sim.region_views()
        sub = f"origin = Region {self.sim.origin_id + 1}"
        self._pentagon_hits = draw_pentagon(
            self.screen, rect,
            "Multi-region pentagon (color = I/N)", self.fonts,
            region_views=views,
            focused_id=self.focused_region,
            subtitle=sub,
        )

    def _draw_heatmap(self) -> None:
        rect = self.layout["heatmap"]
        labels = [r["name"] for r in self.sim.region_views()]
        draw_heatmap(
            self.screen, rect,
            "Travel transition matrix P", self.fonts,
            matrix=self.sim.P,
            row_labels=labels,
            col_labels=labels,
            subtitle="rows=from, cols=to | P[i,j] relocates any resident; E[I movers]=P[i,j]*I_i",
        )

    def _draw_focus(self) -> None:
        rect = self.layout["focus"]
        k = max(0, min(self.focused_region, len(self.sim.regions) - 1))
        if not self.sim.regions:
            draw_panel(self.screen, rect, "Focused region", self.fonts)
            return
        region = self.sim.regions[k]
        mh = self.sim.multi_history
        if len(mh) == 0:
            draw_panel(
                self.screen, rect,
                f"Focused: {region.name}", self.fonts,
                subtitle="awaiting first step…",
            )
            return

        # Build the per-region SEIRD line chart.
        sub = (
            f"N = {region.N:,}   I = {region.I:,.0f}   "
            f"D = {region.D:,.0f}   {'(origin)' if region.is_origin else ''}"
        )
        series = (
            ("S", mh.region_series(k, "S"), T.COL_S, self.show_S),
            ("E", mh.region_series(k, "E"), T.COL_E, self.show_E),
            ("I", mh.region_series(k, "I"), T.COL_I, self.show_I),
            ("R", mh.region_series(k, "R"), T.COL_R, self.show_R),
            ("D", mh.region_series(k, "D"), T.COL_D, self.show_D),
        )
        draw_line_chart(
            self.screen, rect,
            f"Focused: {region.name}", self.fonts,
            times=mh.times, series=series, subtitle=sub,
        )

    def _draw_controls(self) -> None:
        rect = self.layout["controls"]
        draw_panel(self.screen, rect, "Controls", self.fonts)
        for s in self.sliders:
            s.draw(self.screen, self.fonts)
        for t in self.toggles:
            t.draw(self.screen, self.fonts)
        for b in self.buttons:
            b.draw(self.screen, self.fonts)

        # Tail: explanatory text + keybinds reminder, packed below the buttons.
        y = self._controls_text_y
        x = rect.x + T.PANEL_PAD
        w = rect.width - 2 * T.PANEL_PAD
        lines = [
            "N / I₀ apply on Reset.",
            "Click pentagon nodes to",
            "focus that region.",
            "",
            "Toggle compartments:",
            "S / E / I / T (R) / X (D)",
        ]
        for line in lines:
            surf = self.fonts["small"].render(line, True, T.TEXT_DIM)
            self.screen.blit(surf, (x, y))
            y += surf.get_height() + 2
            if y > rect.bottom - 16:
                break

        # R0 indicator (live) right above the panel bottom.
        r0_label = self.fonts["mono"].render(
            f"R₀ = {self.sim.params.r0:.2f}", True, T.TEXT_HOT
        )
        self.screen.blit(
            r0_label,
            (x, rect.bottom - r0_label.get_height() - 6),
        )

    def _draw_footer(self) -> None:
        rect = self.layout["footer"]
        keys = (
            "Space pause   R reset   M regen-matrix   G re-roll-world   "
            "D mode   1-5 / [ ] focus region   +/- speed   "
            "S E I T X toggle compartments   Esc quit"
        )
        surf = self.fonts["small"].render(keys, True, T.TEXT_DIM)
        self.screen.blit(
            surf, (rect.x + 4, rect.centery - surf.get_height() // 2)
        )


def main() -> int:
    app = VirusApp()
    app.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
