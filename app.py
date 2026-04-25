"""
Virus vs. The World — application entry point.

This module hosts the Streamlit application: layout, session state, wiring
between the SEIR engine, UI panels, data sources, and optional AI event
generation. Run with: streamlit run app.py
"""
#Copy and paste the contents from line 8 to run the program.
#cd "c:\Users\wayne\OneDrive\Desktop\virus simulation\virus_vs_world"; python -m pip install -r requirements.txt; python -m streamlit run app.py
from __future__ import annotations

import random
from datetime import timedelta
from typing import Any, Mapping

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ai.event_generator import sample_random_global_event
from data.simulation_data import SimulationData
from engine.seir_model import SEIRParameters, SEIRState, step_seir, step_stochastic
from ui.multi_region import render_multi_region_section

ROLE_VIRUS = "Virus Team"
ROLE_RESEARCH = "Research Team"
ROLE_OPTIONS: tuple[str, ...] = (ROLE_VIRUS, ROLE_RESEARCH)

DEFAULT_SIGMA = float(1 / 5.2)
DEFAULT_GAMMA = float(1 / 14.0)
BASELINE_THREAT_BETA = 0.65

EP_ACTION_COST = 10
RP_ACTION_COST = 10

# Point economy (per simulated integration sub-step of length SIM_STEP_DAYS).
# EP = new_infections * EP_PER_NEW_INFECTION + deaths * EP_PER_DEATH
# RP = recoveries * RP_PER_RECOVERY + prevented_infections * RP_PER_PREVENTED_INFECTION
EP_PER_NEW_INFECTION = 0.1
EP_PER_DEATH = 0.5
RP_PER_RECOVERY = 0.2
RP_PER_PREVENTED_INFECTION = 0.1
# Counterfactual incidence uses this β vs the live β; difference × S×I/N×dt is "prevented" mass.
BETA_REFERENCE_HIGH = 0.95

BETA_MIN, BETA_MAX = 0.02, 1.5
SIGMA_MIN, SIGMA_MAX = 0.05, 1.0
GAMMA_MIN, GAMMA_MAX = 0.02, 0.5

# Stochastic engine defaults.
# ``stochastic_mode`` on means we τ-leap with Poisson draws + GBM drift on β.
# ``sigma_noise`` is the GBM volatility (per √day); ~0.15 gives clearly visible
# jaggedness without runaway drift. Slider lets the player dial it.
DEFAULT_STOCHASTIC_MODE = True
DEFAULT_SIGMA_NOISE = 0.15
SIGMA_NOISE_MIN, SIGMA_NOISE_MAX = 0.0, 0.6

DEFAULT_INITIAL_INFECTED = 10

# Fixed integrator step (days) for numerical stability with the flux-limited SEIR step.
SIM_STEP_DAYS = 0.1
# Wall-clock refresh interval for the auto-updating chart + stepping loop.
WALL_REFRESH = timedelta(milliseconds=300)
# Simulation days advanced per fragment tick while running (SIM_STEP_DAYS each sub-step).
STEPS_PER_TICK = 8

# Win / loss thresholds (infectious compartment I vs total population N).
VIRUS_WIN_INFECTED_FRACTION = 0.90
INFECTIOUS_ELIMINATED_EPS = 1e-6

# Virus also wins by body count: if cumulative deaths exceed this fraction of
# the starting population, the run is called for the virus regardless of how
# many people are currently infectious. Prevents the "everyone died of the
# virus, so the Research team wins because I=0" degenerate outcome when the
# mortality slider is high.
VIRUS_WIN_DEATH_FRACTION = 0.50

# Mortality (case fatality ratio) applied as a binomial split on each substep's
# I→R resolution flow: every person leaving the Infected compartment is
# independently marked as "died" with probability = mortality_rate. Duration of
# being infectious (1/γ) is therefore unchanged — mortality only affects *how*
# a case resolves, not *when*.
DEFAULT_MORTALITY_RATE = 0.02
MORTALITY_MIN, MORTALITY_MAX = 0.01, 1.00

# Random global headlines: next fire is ``current_sim_day + N`` with N uniform in this window.
NEXT_RANDOM_EVENT_IN_MIN_DAYS = 2.0
NEXT_RANDOM_EVENT_IN_MAX_DAYS = 22.0
EVENT_HISTORY_LIMIT = 24

# Headroom factor for the SEIR chart y-axis: top of range = max value × this.
# Chosen small enough to keep every curve visually prominent, large enough to
# leave a clear margin above the tallest peak so the legend doesn't crowd it.
Y_AXIS_HEADROOM = 1.1


def _clamp(x: float, lo: float, hi: float) -> float:
    return float(min(hi, max(lo, x)))


def _prevented_infections_mass(
    susceptible: float,
    infectious: float,
    beta: float,
    population: float,
    dt: float,
) -> float:
    """
    Mass of infections "averted" vs a high reference contact rate, same mass-action form.

    Uses max(0, (β_ref − β) S I / N Δt). When live β ≥ β_ref, returns 0.
    """
    if population <= 0.0 or dt <= 0.0:
        return 0.0
    return max(
        0.0,
        (BETA_REFERENCE_HIGH - float(beta))
        * float(susceptible)
        * float(infectious)
        / float(population)
        * float(dt),
    )


def _state_from_session() -> SEIRState:
    d = st.session_state.sim_state
    return SEIRState(S=float(d["S"]), E=float(d["E"]), I=float(d["I"]), R=float(d["R"]))


def _state_to_session(state: SEIRState) -> None:
    st.session_state.sim_state = {
        "S": float(state.S),
        "E": float(state.E),
        "I": float(state.I),
        "R": float(state.R),
    }


# Column name, legend label, and trace color for each SEIR compartment. Kept
# as a single tuple so the chart code, visibility toggles, and y-axis scaler
# all stay in lockstep if compartments are ever added or reordered.
_COMPARTMENT_SPECS: tuple[tuple[str, str, str], ...] = (
    ("susceptible", "Susceptible", "#1f77b4"),
    ("exposed", "Exposed", "#ff7f0e"),
    ("infected", "Infected", "#d62728"),
    ("recovered", "Recovered", "#2ca02c"),
)


def display_seir_chart(
    df: pd.DataFrame,
    visible: Mapping[str, bool] | None = None,
) -> None:
    """
    Plot SEIR compartment counts over time using Plotly Graph Objects and show
    the figure in Streamlit.

    The DataFrame must include columns ``time``, ``susceptible``, ``exposed``,
    ``infected``, and ``recovered`` (matching :class:`data.simulation_data.SimulationData`).
    On each Streamlit rerun, pass an updated frame to refresh the chart.

    Args:
        df: Time-indexed simulation output; one row per timestep.
        visible: Optional mapping from compartment column name (``susceptible``,
            ``exposed``, ``infected``, ``recovered``) to a boolean show flag.
            Missing entries default to ``True``. ``None`` shows every curve.

    Raises:
        ValueError: If any required column is missing.
    """
    required = ("time", "susceptible", "exposed", "infected", "recovered")
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"DataFrame is missing required column(s): {missing}. "
            f"Expected columns: {list(required)}."
        )

    # Work on a copy so callers are not mutated when coercing dtypes for Plotly.
    work = df.loc[:, list(required)].copy()
    for col in required:
        work[col] = pd.to_numeric(work[col], errors="coerce")

    # Resolve per-compartment visibility; default to everything shown.
    vis_map: dict[str, bool] = {col: True for col, _, _ in _COMPARTMENT_SPECS}
    if visible is not None:
        for col, flag in visible.items():
            if col in vis_map:
                vis_map[col] = bool(flag)

    traces: list[go.Scatter] = []
    for col, label, color in _COMPARTMENT_SPECS:
        if not vis_map[col]:
            continue
        traces.append(
            go.Scatter(
                x=work["time"],
                y=work[col],
                mode="lines",
                name=label,
                line=dict(color=color, width=2),
            )
        )

    fig = go.Figure(data=traces)
    fig.update_layout(
        title=dict(text="SEIR compartment dynamics (live)", x=0.5, xanchor="center"),
        xaxis_title="Time (days)",
        yaxis_title="Population",
        legend_title="Compartment",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=48, r=24, t=72, b=48),
        hovermode="x unified",
        template="plotly_white",
        # Stable uirevision tells Plotly to diff traces in-place across the
        # 300 ms fragment ticks instead of fully re-mounting the chart. Without
        # this, the DOM accumulates garbage on every redraw and the page goes
        # blank after ~10 s of live simulation.
        uirevision="seir-live",
    )
    fig.update_xaxes(showgrid=True, zeroline=False)

    # Dynamic y-axis: 0 → headroom × max across **visible** compartments only,
    # so hiding Susceptible (usually the tallest) lets the smaller curves
    # expand to fill the panel. Recomputed each fragment tick.
    visible_cols = [col for col, _, _ in _COMPARTMENT_SPECS if vis_map[col]]
    if visible_cols:
        current_max = float(work[visible_cols].to_numpy().max(initial=0.0))
    else:
        current_max = 0.0
    # Guard the degenerate empty/all-zero/all-hidden case with a tiny positive
    # cap so Plotly still renders a sensible axis instead of collapsing to [0, 0].
    y_top = current_max * Y_AXIS_HEADROOM if current_max > 0.0 else 1.0
    fig.update_yaxes(showgrid=True, zeroline=False, range=[0.0, y_top])

    st.plotly_chart(fig, width="stretch", key="live_seir_chart")


def _daily_totals(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """
    Aggregate a per-substep flow column into per-day totals.

    The integrator stores one row per ``SIM_STEP_DAYS`` substep. This groups
    rows by ``floor(time)`` so each returned row is the total count of events
    (new infections or new deaths) that occurred on day ``D`` — i.e. during
    simulated time in ``[D, D+1)``.
    """
    if df.empty or column not in df.columns:
        return pd.DataFrame({"day": [], column: []})
    work = df.loc[:, ["time", column]].copy()
    work["time"] = pd.to_numeric(work["time"], errors="coerce")
    work[column] = pd.to_numeric(work[column], errors="coerce").fillna(0.0)
    work["day"] = np.floor(work["time"]).astype(int)
    return work.groupby("day", as_index=False)[column].sum()


def display_daily_distribution_chart(
    df: pd.DataFrame,
    *,
    mode: str,
    chart_key: str,
) -> None:
    """
    Render a daily-incidence bar chart for either new infections or new deaths.

    Args:
        df: Full simulation log (one row per integrator substep).
        mode: ``"infections"`` or ``"deaths"`` — selects the flow column,
            color, and title.
        chart_key: Stable Streamlit chart key (must differ between views so
            Plotly does not reuse the hidden chart's state).
    """
    if mode == "deaths":
        column, label, color = "new_deaths", "Daily deaths", "#4a4a4a"
    else:
        column, label, color = "new_infections", "Daily new infections", "#d62728"

    daily = _daily_totals(df, column)

    fig = go.Figure(
        data=[
            go.Bar(
                x=daily["day"] if not daily.empty else [],
                y=daily[column] if not daily.empty else [],
                name=label,
                marker_color=color,
            )
        ]
    )
    fig.update_layout(
        title=dict(text=f"{label} (per simulated day)", x=0.5, xanchor="center"),
        xaxis_title="Simulated day",
        yaxis_title="Count",
        margin=dict(l=48, r=24, t=64, b=48),
        template="plotly_white",
        bargap=0.1,
        showlegend=False,
        # Mode-keyed uirevision so toggling Daily infections ↔ Daily deaths
        # gets a clean re-render, while consecutive ticks within the same mode
        # diff in place (no DOM tear-down).
        uirevision=f"daily-{mode}",
    )
    fig.update_xaxes(showgrid=True, zeroline=False)
    fig.update_yaxes(showgrid=True, zeroline=False, rangemode="tozero")

    st.plotly_chart(fig, width="stretch", key=chart_key)


def _clear_economy_state() -> None:
    for key in (
        "ep",
        "rp",
        "effective_beta",
        "effective_sigma",
        "effective_gamma",
        "_economy_role",
    ):
        st.session_state.pop(key, None)


def _clear_simulation_state() -> None:
    for key in (
        "sim_log",
        "sim_state",
        "sim_time",
        "sim_running",
        "sim_outcome",
        "sim_deaths",
        "pending_event",
        "next_event_sim_day",
        "event_history",
    ):
        st.session_state.pop(key, None)


def _reset_simulation() -> None:
    """
    Pause, clear the time series, and re-seed compartments from the current
    population.

    Safe to call from two contexts:

    - A widget ``on_change`` / ``on_click`` callback, which runs **before** any
      widget is instantiated on the next script run.
    - A branch in the main script body that executes **after** the sidebar
      widgets have already rendered this run (e.g. handling a button click).

    Streamlit forbids writing to a widget-owned ``session_state`` key after its
    widget has been instantiated in the same run, so this function intentionally
    does **not** write back to ``sim_initial_infected``. The pre-render clamp
    above the I₀ ``number_input`` re-syncs it on the next rerun.
    """
    pop = float(st.session_state.get("sim_population", 1_000_000))
    # User-selectable starting infected, hard-clamped to [0, pop] so the sim
    # never starts with more infectious people than exist in the world. This
    # clamp is local only — we do NOT mutate sim_initial_infected here (see
    # docstring above); the sidebar's pre-render clamp handles widget sync.
    requested_i0 = float(
        st.session_state.get("sim_initial_infected", DEFAULT_INITIAL_INFECTED)
    )
    i0 = float(max(0.0, min(requested_i0, pop)))
    s0 = max(0.0, pop - i0)
    st.session_state.sim_log = SimulationData()
    st.session_state.sim_time = 0.0
    st.session_state.sim_running = False
    st.session_state.sim_deaths = 0.0
    st.session_state.pop("sim_outcome", None)
    st.session_state.pop("pending_event", None)
    st.session_state.pop("next_event_sim_day", None)
    st.session_state.pop("event_history", None)
    _state_to_session(SEIRState(S=s0, E=0.0, I=i0, R=0.0))


def _ensure_event_history() -> list[dict[str, Any]]:
    hist = st.session_state.get("event_history")
    if hist is None:
        hist = []
        st.session_state.event_history = hist
    return hist


def _schedule_next_random_event(*, after_sim_day: float) -> None:
    """
    Schedule the next headline at ``after_sim_day + N`` simulated days, with ``N``
    drawn uniformly between ``NEXT_RANDOM_EVENT_IN_MIN_DAYS`` and
    ``NEXT_RANDOM_EVENT_IN_MAX_DAYS``.
    """
    n_days = random.uniform(NEXT_RANDOM_EVENT_IN_MIN_DAYS, NEXT_RANDOM_EVENT_IN_MAX_DAYS)
    st.session_state.next_event_sim_day = float(after_sim_day + n_days)


def _apply_parameter_effects(effects: Mapping[str, Any]) -> dict[str, float]:
    """Multiply effective SEIR knobs by catalog factors and return the multipliers used."""
    used: dict[str, float] = {}
    if "beta" in effects:
        factor = float(effects["beta"])
        st.session_state.effective_beta = _clamp(
            float(st.session_state.effective_beta) * factor,
            BETA_MIN,
            BETA_MAX,
        )
        used["beta"] = factor
    if "sigma" in effects:
        factor = float(effects["sigma"])
        st.session_state.effective_sigma = _clamp(
            float(st.session_state.effective_sigma) * factor,
            SIGMA_MIN,
            SIGMA_MAX,
        )
        used["sigma"] = factor
    if "gamma" in effects:
        factor = float(effects["gamma"])
        st.session_state.effective_gamma = _clamp(
            float(st.session_state.effective_gamma) * factor,
            GAMMA_MIN,
            GAMMA_MAX,
        )
        used["gamma"] = factor
    return used


def _fire_random_global_event(*, sim_day: float, state: SEIRState) -> None:
    """
    Pause the run, draw a catalog event, apply multipliers, and surface it to the UI.

    The simulation stays frozen until the player dismisses ``pending_event``.
    """
    payload = sample_random_global_event()
    effects_raw = payload.get("parameter_effects") or {}
    applied = _apply_parameter_effects(effects_raw)

    st.session_state.pending_event = {
        "title": str(payload.get("title", "Global event")),
        "description": str(payload.get("description", "")),
        "parameter_effects": dict(effects_raw),
        "applied_multipliers": applied,
        "sim_day": float(sim_day),
        "S": float(state.S),
        "E": float(state.E),
        "I": float(state.I),
        "R": float(state.R),
    }
    st.session_state.sim_running = False

    entry = {
        "sim_day": float(sim_day),
        "title": st.session_state.pending_event["title"],
        "effects": dict(effects_raw),
        "applied": applied,
    }
    hist = _ensure_event_history()
    hist.append(entry)
    if len(hist) > EVENT_HISTORY_LIMIT:
        del hist[: len(hist) - EVENT_HISTORY_LIMIT]

    # Full rerun so the headline panel (rendered in the live fragment) appears immediately.
    st.rerun()


def _render_pending_event_panel() -> None:
    """
    Blocking headline + resume control while a random event is active.

    Must run inside the same Streamlit fragment as ``realtime_chart_fragment`` so the
    UI updates whenever ``pending_event`` is set (fragment-only reruns do not replay
    the main script above the chart).
    """
    pending = st.session_state.get("pending_event")
    if not pending:
        return

    with st.container(border=True):
        st.warning(
            "**Global event — autopause** The simulated clock is paused until you press **Continue**."
        )
        st.subheader(pending["title"])
        st.write(pending["description"])
        eff = pending.get("applied_multipliers") or {}
        if eff:
            st.caption(
                "Parameter multipliers applied to your current knobs (then clamped): "
                + ", ".join(f"{k} ×{v:.3f}" for k, v in eff.items())
            )
        else:
            st.caption("This headline did not change numeric parameters.")

        if st.button("Continue simulation", type="primary", key="resume_after_global_event"):
            st.session_state.pending_event = None
            st.session_state.sim_running = True
            _schedule_next_random_event(after_sim_day=float(st.session_state.sim_time))
            st.rerun()


def _evaluate_terminal_outcome(
    state: SEIRState,
    population: float,
    deaths: float = 0.0,
) -> str | None:
    """
    Return a terminal outcome code if the epidemic state satisfies a win rule.

    Death-based virus win is checked first: if cumulative deaths already exceed
    ``VIRUS_WIN_DEATH_FRACTION × population`` the run is conclusively called for
    the virus, regardless of current ``I`` (which could be small if most of the
    dying has already happened). Only then do we check:

    - ``virus_win``        on I ≥ 90% of N
    - ``research_win``     on I ≈ 0 (elimination)

    Ordering deaths > virus(I) > research(I≈0) prevents the degenerate
    "virus killed everyone so I=0 and the researchers 'win'" outcome when the
    mortality slider is cranked up.
    """
    if population <= 0:
        return None
    if deaths >= VIRUS_WIN_DEATH_FRACTION * population - 1e-9:
        return "virus_win_deaths"
    if state.I >= VIRUS_WIN_INFECTED_FRACTION * population - 1e-9:
        return "virus_win"
    if state.I <= INFECTIOUS_ELIMINATED_EPS:
        return "research_win"
    return None


def _render_game_outcome_alerts() -> None:
    """Show Streamlit alert boxes for the current terminal outcome, if any."""
    outcome = st.session_state.get("sim_outcome")
    if not outcome:
        return
    role = st.session_state.player_role
    if outcome == "virus_win":
        if role == ROLE_VIRUS:
            st.success(
                "**You win.** Infectious people now exceed **90%** of the population — "
                "the outbreak overwhelms the world."
            )
        else:
            st.error(
                "**You lose.** Infectious people exceeded **90%** of the population — "
                "the virus team claims this run."
            )
    elif outcome == "virus_win_deaths":
        pct = int(VIRUS_WIN_DEATH_FRACTION * 100)
        if role == ROLE_VIRUS:
            st.success(
                f"**You win by body count.** Cumulative deaths have crossed "
                f"**{pct}%** of the starting population — the virus is lethal enough "
                "to end the game on mortality alone."
            )
        else:
            st.error(
                f"**You lose.** Cumulative deaths crossed **{pct}%** of the "
                "starting population before you could contain the outbreak."
            )
    elif outcome == "research_win":
        if role == ROLE_RESEARCH:
            st.success(
                "**You win.** Infectious people have dropped to **zero** — "
                "the outbreak is extinguished."
            )
        else:
            st.error(
                "**You lose.** Infectious people fell to **zero** — "
                "the research team claims this run."
            )
    else:
        st.warning("Unknown game outcome flag; press **Reset** to continue.")


def _ensure_economy_initialized() -> None:
    """Reset EP/RP and SEIR knobs when the locked-in role changes."""
    role = st.session_state.player_role
    if role is None:
        return
    if st.session_state.get("_economy_role") == role:
        return
    st.session_state._economy_role = role
    st.session_state.effective_sigma = DEFAULT_SIGMA
    st.session_state.effective_gamma = DEFAULT_GAMMA
    st.session_state.setdefault("stochastic_mode", DEFAULT_STOCHASTIC_MODE)
    st.session_state.setdefault("sigma_noise", DEFAULT_SIGMA_NOISE)
    st.session_state.setdefault("sim_initial_infected", DEFAULT_INITIAL_INFECTED)
    st.session_state.setdefault("mortality_rate", DEFAULT_MORTALITY_RATE)
    st.session_state.setdefault("sim_deaths", 0.0)
    st.session_state.setdefault("distribution_view", "Daily infections")
    if role == ROLE_VIRUS:
        st.session_state.ep = 0.0
        st.session_state.effective_beta = 0.45
    else:
        st.session_state.rp = 0.0
        st.session_state.effective_beta = BASELINE_THREAT_BETA
    _reset_simulation()


def _simulation_log_empty() -> bool:
    frame = st.session_state.sim_log.to_dataframe()
    return frame.shape[0] == 0


def _advance_simulation_tick() -> None:
    """
    Advance the integrator a bounded number of steps while ``sim_running`` is true.

    Uses a small fixed ``SIM_STEP_DAYS`` so the flux-limited ``step_seir`` update
    stays well-behaved; totals S+E+I+R match ``population`` to floating precision.
    """
    if st.session_state.get("sim_outcome"):
        st.session_state.sim_running = False
        return

    if st.session_state.get("pending_event"):
        st.session_state.sim_running = False
        return

    if not st.session_state.sim_running:
        return

    max_days = float(st.session_state.get("sim_max_days", 120))
    if max_days <= 0:
        st.session_state.sim_running = False
        return

    pop = float(st.session_state.get("sim_population", 1_000_000))
    stochastic = bool(st.session_state.get("stochastic_mode", DEFAULT_STOCHASTIC_MODE))
    sigma_noise = float(st.session_state.get("sigma_noise", DEFAULT_SIGMA_NOISE))
    mortality_rate = _clamp(
        float(st.session_state.get("mortality_rate", DEFAULT_MORTALITY_RATE)),
        0.0,
        1.0,
    )

    # SEIRParameters is immutable, so it's only usable when β is fixed for the
    # tick (deterministic path). In the stochastic path we pass scalars directly
    # to step_stochastic so the GBM-drifted β can be threaded through each step.
    params = SEIRParameters(
        beta=float(st.session_state.effective_beta),
        sigma=float(st.session_state.effective_sigma),
        gamma=float(st.session_state.effective_gamma),
        population=pop,
    )

    log: SimulationData = st.session_state.sim_log
    state = _state_from_session()
    t = float(st.session_state.sim_time)

    for _ in range(STEPS_PER_TICK):
        if t >= max_days - 1e-12:
            st.session_state.sim_running = False
            break

        s_before = float(state.S)
        i_before = float(state.I)
        r_before = float(state.R)
        beta_live = float(st.session_state.effective_beta)

        if stochastic:
            s_new, e_new, i_new, r_new, beta_new = step_stochastic(
                s_before,
                float(state.E),
                i_before,
                r_before,
                pop,
                beta_live,
                float(st.session_state.effective_sigma),
                float(st.session_state.effective_gamma),
                SIM_STEP_DAYS,
                sigma_noise,
            )
            state = SEIRState(S=s_new, E=e_new, I=i_new, R=r_new)
            # Persist the GBM-drifted β so the next sub-step (and the sidebar
            # "read-only knobs" expander) reflects the random walk. Clamp to
            # the app's global β rails so it stays consistent with UI actions.
            st.session_state.effective_beta = _clamp(float(beta_new), BETA_MIN, BETA_MAX)
            # In stochastic mode, S only decreases via S→E and R only increases
            # via I→R, so compartment deltas are exact integer event counts.
            new_infections = max(0.0, s_before - state.S)
            new_recoveries = max(0.0, state.R - r_before)
        else:
            state, new_infections, new_recoveries = step_seir(
                state, params, SIM_STEP_DAYS
            )

        t += SIM_STEP_DAYS

        # Mortality is modeled as a case-fatality-ratio split on the I→(R/D)
        # resolution flow: every person who just left Infected this substep
        # (``new_recoveries`` above, computed from γ·I·dt or R-delta) resolves
        # as *death* independently with probability ``mortality_rate``. This
        # preserves the infectious period 1/γ while letting the virus, at 100%
        # mortality, eventually reach everybody who ever got infected.
        if mortality_rate > 0.0 and new_recoveries > 0.0:
            if stochastic:
                new_deaths = float(
                    np.random.binomial(int(round(new_recoveries)), mortality_rate)
                )
            else:
                new_deaths = float(new_recoveries) * mortality_rate
        else:
            new_deaths = 0.0

        # Rebate deaths out of R and into the separate Deaths counter. Total
        # population S+E+I+R+D still equals ``pop`` up to float roundoff.
        new_deaths = max(0.0, min(new_deaths, float(state.R)))
        if new_deaths > 0.0:
            state = SEIRState(
                S=state.S,
                E=state.E,
                I=state.I,
                R=max(0.0, state.R - new_deaths),
            )
        # Truly recovered is the non-fatal remainder of this step's I→R flow;
        # used for Research scoring so high mortality correctly reduces RP.
        true_recoveries = max(0.0, new_recoveries - new_deaths)
        cumulative_deaths = float(st.session_state.sim_deaths) + new_deaths
        st.session_state.sim_deaths = cumulative_deaths

        log.add_record(
            t,
            state.S,
            state.E,
            state.I,
            state.R,
            deceased=cumulative_deaths,
            new_infections=float(new_infections),
            new_deaths=float(new_deaths),
        )

        prevented = _prevented_infections_mass(
            s_before, i_before, beta_live, pop, SIM_STEP_DAYS
        )

        role = st.session_state.player_role
        if role == ROLE_VIRUS:
            st.session_state.ep = float(st.session_state.ep) + (
                new_infections * EP_PER_NEW_INFECTION + new_deaths * EP_PER_DEATH
            )
        elif role == ROLE_RESEARCH:
            st.session_state.rp = float(st.session_state.rp) + (
                true_recoveries * RP_PER_RECOVERY
                + prevented * RP_PER_PREVENTED_INFECTION
            )

        outcome = _evaluate_terminal_outcome(state, pop, deaths=cumulative_deaths)
        if outcome is not None:
            st.session_state.sim_outcome = outcome
            st.session_state.sim_running = False
            _state_to_session(state)
            st.session_state.sim_time = t
            return

        next_fire = st.session_state.get("next_event_sim_day")
        if next_fire is not None and t + 1e-12 >= float(next_fire):
            _fire_random_global_event(sim_day=t, state=state)
            _state_to_session(state)
            st.session_state.sim_time = t
            return

    _state_to_session(state)
    st.session_state.sim_time = t


@st.fragment(run_every=WALL_REFRESH)
def realtime_chart_fragment() -> None:
    """Refresh the Plotly figure on a wall-clock cadence while stepping the model."""
    _advance_simulation_tick()
    # Headline autopause is set inside the integrator; render here so it survives
    # fragment-only reruns until the player clicks Continue.
    if st.session_state.get("pending_event"):
        _render_pending_event_panel()

    # Per-compartment show/hide toggles. Rendered inside the fragment so
    # flipping any checkbox triggers a fragment-only rerun that immediately
    # redraws the chart (and rescales the y-axis to the visible curves).
    st.markdown("**Show curves**")
    toggle_cols = st.columns(4)
    visibility: dict[str, bool] = {}
    for ui_col, (col_name, label, _color) in zip(toggle_cols, _COMPARTMENT_SPECS):
        with ui_col:
            visibility[col_name] = st.checkbox(
                label,
                value=True,
                key=f"show_{col_name}",
                help=f"Toggle the {label} curve on the chart below.",
            )

    log_frame = st.session_state.sim_log.to_dataframe()
    display_seir_chart(log_frame, visible=visibility)

    # Daily distribution chart with a toggle for switching between new
    # infections and new deaths. The radio lives inside the fragment so its
    # onchange triggers a fragment-only rerun (no full-page reload, sim keeps
    # running). We vary the Plotly ``key`` so hidden state isn't reused
    # across the two views.
    st.markdown("**Daily distribution**")
    view = st.radio(
        "Distribution view",
        options=("Daily infections", "Daily deaths"),
        horizontal=True,
        key="distribution_view",
        label_visibility="collapsed",
    )
    if view == "Daily deaths":
        display_daily_distribution_chart(
            log_frame, mode="deaths", chart_key="daily_deaths_chart"
        )
    else:
        display_daily_distribution_chart(
            log_frame, mode="infections", chart_key="daily_infections_chart"
        )

    _render_game_outcome_alerts()


st.set_page_config(page_title="Virus vs. The World", layout="wide")

if "player_role" not in st.session_state:
    st.session_state.player_role = None

if st.session_state.player_role is None:
    st.title("Virus vs. The World")
    st.markdown(
        "Pick a side for this run. **Virus Team** spends **Evolution Points (EP)** to "
        "push the pathogen; **Research Team** spends **Research Points (RP)** on "
        "public-health moves that blunt spread and speed recovery."
    )
    role_pick = st.radio(
        "Choose your side",
        ROLE_OPTIONS,
        horizontal=True,
        help="Your team changes which actions you can buy in the sidebar. You can switch later.",
    )
    if st.button("Lock in team & start", type="primary"):
        st.session_state.player_role = role_pick
        st.rerun()
    st.stop()

_ensure_economy_initialized()

# Ensure simulation containers exist after a cold start with a persisted role.
if "sim_log" not in st.session_state:
    _reset_simulation()

st.title("Virus vs. The World")
st.caption(
    "Live SEIR run: the chart refreshes on a fixed timer while **Start** is active. "
    f"Integrator step **{SIM_STEP_DAYS}** day(s). **Headlines** are driven only by the "
    f"simulated clock: after **{NEXT_RANDOM_EVENT_IN_MIN_DAYS:g}–{NEXT_RANDOM_EVENT_IN_MAX_DAYS:g}** "
    "extra simulated days the run **autopauses** for a story (independent of the Pause button)."
)

with st.sidebar:
    st.header("Your mission")
    st.markdown(f"**Team:** {st.session_state.player_role}")
    if st.button("Change team", help="Return to role selection and reset points."):
        st.session_state.player_role = None
        _clear_economy_state()
        _clear_simulation_state()
        st.rerun()

    st.divider()
    st.subheader("World clock")
    st.number_input(
        "Population (N)",
        min_value=100,
        value=1_000_000,
        step=1_000,
        key="sim_population",
        # Auto-reset on change: without it, the existing time series retains
        # points scaled to the old N, which flattens the new-N curves against
        # a stale y-axis max. Callback runs before widgets render, so writes
        # inside _reset_simulation are legal here.
        on_change=_reset_simulation,
        help=(
            "Total people in the model. S + E + I + R + D always equals this number. "
            "**Changing this auto-resets the run** so the chart rescales cleanly."
        ),
    )
    # Clamp any stale I₀ session value before rendering so the number_input's
    # max_value (= current population) never conflicts with an oversized value
    # left over from a larger prior population. Writing to a widget-owned key
    # is legal *before* the widget is instantiated on this rerun.
    _current_pop_int = int(st.session_state.get("sim_population", 1_000_000))
    _stored_i0 = int(st.session_state.get("sim_initial_infected", DEFAULT_INITIAL_INFECTED))
    st.session_state.sim_initial_infected = max(0, min(_stored_i0, _current_pop_int))
    st.number_input(
        "Starting infected (I₀)",
        min_value=0,
        max_value=_current_pop_int,
        step=1,
        key="sim_initial_infected",
        on_change=_reset_simulation,
        help=(
            "Number of people seeded into the Infected compartment at day 0. "
            "Clamped so it can never exceed the total population. "
            "**Changing this auto-resets the run.**"
        ),
    )
    st.slider(
        "Horizon (max simulated days)",
        min_value=0,
        max_value=365,
        value=120,
        key="sim_max_days",
        help="Simulation auto-pauses when simulated time reaches this many days. Set to 0 to keep the run idle.",
    )
    st.caption(
        f"Integrator uses **{SIM_STEP_DAYS}** day steps (not the old coarse Δt slider) so totals stay stable."
    )

    st.subheader("Dynamics")
    st.slider(
        "Mortality rate (case fatality ratio)",
        min_value=float(MORTALITY_MIN),
        max_value=float(MORTALITY_MAX),
        step=0.01,
        key="mortality_rate",
        format="%.2f",
        help=(
            "Probability that any given Infected person dies rather than recovers "
            "when their case resolves. Does not change how long someone is "
            "infectious (1/γ); only what happens when they stop being infectious. "
            "Virus wins by body count once cumulative deaths reach "
            f"**{int(VIRUS_WIN_DEATH_FRACTION * 100)}%** of the starting population."
        ),
    )
    st.toggle(
        "Stochastic mode (τ-leap + β drift)",
        key="stochastic_mode",
        help=(
            "On: transition counts are Poisson draws and β follows a geometric "
            "Brownian motion random walk, giving a jagged 'stock chart' curve. "
            "Off: classic deterministic ODE integration."
        ),
    )
    st.slider(
        "β volatility (σ_noise, per √day)",
        min_value=float(SIGMA_NOISE_MIN),
        max_value=float(SIGMA_NOISE_MAX),
        step=0.01,
        key="sigma_noise",
        disabled=not bool(st.session_state.get("stochastic_mode", DEFAULT_STOCHASTIC_MODE)),
        help=(
            "Strength of the random walk applied to β each integrator step. "
            "0 = fixed β (Poisson noise only). Higher values = wilder drift."
        ),
    )

    st.divider()

    if st.session_state.player_role == ROLE_VIRUS:
        st.metric("Evolution Points (EP)", f"{float(st.session_state.ep):.2f}")
        st.subheader("Virus actions")
        st.caption(
            f"Gain EP while the clock runs: **new infections × {EP_PER_NEW_INFECTION}** "
            f"+ **deaths × {EP_PER_DEATH}** (deaths term is 0 until mortality is modeled). "
            f"Each action costs **{EP_ACTION_COST} EP**."
        )

        can_afford = float(st.session_state.ep) >= EP_ACTION_COST

        if st.button(
            "Increase infectivity (+5% β)",
            disabled=not can_afford,
            help="Spend EP to make transmission moderately more aggressive.",
        ):
            st.session_state.ep = float(st.session_state.ep) - EP_ACTION_COST
            st.session_state.effective_beta = _clamp(
                float(st.session_state.effective_beta) * 1.05,
                BETA_MIN,
                BETA_MAX,
            )
            st.rerun()

        if st.button(
            "Extend incubation period (−5% σ)",
            disabled=not can_afford,
            help="Spend EP so exposed people take longer to become infectious (lower σ).",
        ):
            st.session_state.ep = float(st.session_state.ep) - EP_ACTION_COST
            st.session_state.effective_sigma = _clamp(
                float(st.session_state.effective_sigma) * 0.95,
                SIGMA_MIN,
                SIGMA_MAX,
            )
            st.rerun()

        if st.button(
            "Prolong infectious period (−5% γ)",
            disabled=not can_afford,
            help="Spend EP so people stay infectious longer (lower γ).",
        ):
            st.session_state.ep = float(st.session_state.ep) - EP_ACTION_COST
            st.session_state.effective_gamma = _clamp(
                float(st.session_state.effective_gamma) * 0.95,
                GAMMA_MIN,
                GAMMA_MAX,
            )
            st.rerun()
    else:
        st.metric("Research Points (RP)", f"{float(st.session_state.rp):.2f}")
        st.subheader("Research actions")
        st.caption(
            f"Gain RP while the clock runs: **recoveries × {RP_PER_RECOVERY}** "
            f"+ **prevented infections × {RP_PER_PREVENTED_INFECTION}** "
            f"(prevented = max(0, (β_ref−β)·S·I/N·Δt) with β_ref={BETA_REFERENCE_HIGH}). "
            f"Each action costs **{RP_ACTION_COST} RP**."
        )

        can_afford = float(st.session_state.rp) >= RP_ACTION_COST

        if st.button(
            "Implement lockdown (−10% β)",
            disabled=not can_afford,
            help="Spend RP on strong distancing rules that cut mixing.",
        ):
            st.session_state.rp = float(st.session_state.rp) - RP_ACTION_COST
            st.session_state.effective_beta = _clamp(
                float(st.session_state.effective_beta) * 0.90,
                BETA_MIN,
                BETA_MAX,
            )
            st.rerun()

        if st.button(
            "Enforce mask mandate (−5% β)",
            disabled=not can_afford,
            help="Spend RP on masks and indoor air quality that trim transmission a bit more.",
        ):
            st.session_state.rp = float(st.session_state.rp) - RP_ACTION_COST
            st.session_state.effective_beta = _clamp(
                float(st.session_state.effective_beta) * 0.95,
                BETA_MIN,
                BETA_MAX,
            )
            st.rerun()

        if st.button(
            "Accelerate treatment (+5% γ)",
            disabled=not can_afford,
            help="Spend RP on drugs, surge beds, and vaccination that clear infections faster.",
        ):
            st.session_state.rp = float(st.session_state.rp) - RP_ACTION_COST
            st.session_state.effective_gamma = _clamp(
                float(st.session_state.effective_gamma) * 1.05,
                GAMMA_MIN,
                GAMMA_MAX,
            )
            st.rerun()

    st.divider()
    with st.expander("Current SEIR knobs (read-only)"):
        st.write(
            {
                "β (transmission)": round(float(st.session_state.effective_beta), 5),
                "σ (latent → infectious)": round(float(st.session_state.effective_sigma), 5),
                "γ (recovery rate)": round(float(st.session_state.effective_gamma), 5),
            }
        )

    hist = st.session_state.get("event_history") or []
    with st.expander("Global event log", expanded=False):
        if not hist:
            st.caption("No headlines yet this run.")
        else:
            for row in reversed(hist):
                st.markdown(
                    f"**Day {row['sim_day']:.1f} — {row['title']}**  \n"
                    f"_Effects:_ `{row.get('effects', {})}`"
                )

max_days = float(st.session_state.get("sim_max_days", 120))
c1, c2, c3, c4 = st.columns([1, 1, 1, 2])
with c1:
    start_clicked = st.button(
        "Start",
        type="primary",
        disabled=(
            max_days <= 0
            or st.session_state.sim_running
            or bool(st.session_state.get("sim_outcome"))
            or bool(st.session_state.get("pending_event"))
        ),
        help="Begin or resume stepping the model in real time. **Reset** after a win or loss.",
    )
with c2:
    pause_clicked = st.button(
        "Pause",
        disabled=not st.session_state.sim_running,
        help="Freeze the simulated clock yourself. Headline interrupts use a separate schedule.",
    )
with c3:
    reset_clicked = st.button(
        "Reset",
        help="Clear the plot, rewind time to zero, and pause.",
    )

if start_clicked:
    if _simulation_log_empty():
        state = _state_from_session()
        st.session_state.sim_log.add_record(0.0, state.S, state.E, state.I, state.R)
        st.session_state.sim_time = 0.0
        _schedule_next_random_event(after_sim_day=0.0)
    elif st.session_state.get("next_event_sim_day") is None:
        _schedule_next_random_event(after_sim_day=float(st.session_state.sim_time))
    st.session_state.sim_running = True
    st.rerun()

if pause_clicked:
    st.session_state.sim_running = False
    st.rerun()

if reset_clicked:
    _reset_simulation()
    st.rerun()

_m1, _m2, _m3 = st.columns(3)
with _m1:
    st.metric(
        "Simulated day",
        f"{float(st.session_state.sim_time):.2f}",
        help="Elapsed in-model time while the run is active.",
    )
with _m2:
    _deaths_so_far = float(st.session_state.get("sim_deaths", 0.0))
    _pop_now = float(st.session_state.get("sim_population", 1_000_000))
    _death_pct = (_deaths_so_far / _pop_now * 100.0) if _pop_now > 0 else 0.0
    st.metric(
        "Cumulative deaths",
        f"{_deaths_so_far:,.0f}",
        delta=f"{_death_pct:.2f}% of N",
        delta_color="inverse",
        help=(
            "Total people who have died since day 0. Virus team wins when this "
            f"crosses **{int(VIRUS_WIN_DEATH_FRACTION * 100)}%** of the starting "
            "population."
        ),
    )
with _m3:
    st.metric(
        "Mortality rate",
        f"{float(st.session_state.get('mortality_rate', DEFAULT_MORTALITY_RATE)) * 100:.1f}%",
        help="Probability an Infected case resolves as death rather than recovery.",
    )

if max_days <= 0:
    st.info("Set **Horizon (max simulated days)** above zero to enable **Start**.")
elif not st.session_state.sim_running and _simulation_log_empty():
    st.info("Press **Start** to seed day 0 and stream the outbreak in real time.")

realtime_chart_fragment()

# Multi-region travel-model section. Lives at the bottom of the page in a
# clearly labeled section with its own sidebar expander; entirely independent
# of the single-region SEIR simulation above.
render_multi_region_section()
