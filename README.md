# Virus vs. The World

A Python simulation that models disease spread using a stochastic SEIR(D)
epidemiological model and a 5-region Markov travel coupling. The primary UI
is a native Pygame window — engine math is shared with a legacy Streamlit
build that is kept for reference.

## Setup

```bash
cd virus_vs_world
python -m venv .venv
.venv\Scripts\activate   # Windows
pip install -r requirements.txt
```

## Run

Pygame app (recommended — high-frequency rendering, no browser):

```bash
python pygame_app.py
```

Legacy Streamlit app (kept for reference, no longer the primary entry point):

```bash
streamlit run app.py
```

## Pygame keybinds

| Key       | Action                                              |
|-----------|-----------------------------------------------------|
| Space     | Pause / resume the simulation clock                 |
| R         | Reset compartments + re-roll the multi-region world |
| M         | Regenerate the Markov travel matrix only            |
| G         | Re-roll only the population partition + origin      |
| D         | Toggle deterministic / stochastic mode              |
| 1..5      | Focus a specific region in the per-region panel     |
| `[` / `]` | Cycle focused region left / right                   |
| `+` / `-` | Faster / slower simulation (substeps per frame)     |
| S/E/I/T/X | Toggle visibility of S / E / I / R / D curves       |
| Esc       | Quit                                                |

## Project layout

- `pygame_app.py` — **Primary entry point.** Pygame window + event loop.
- `pygame_ui/` — Pygame rendering layer (panels, widgets, controller).
  - `theme.py` — colors, fonts, paddings.
  - `widgets.py` — Slider, Button, Toggle.
  - `charts.py` — line / bar / heatmap / pentagon panel renderers.
  - `controller.py` — wraps the engines and owns rolling history buffers.
- `engine/` — Simulation kernels (SEIR + multi-region SEIRD). Pure NumPy,
  no UI dependency. Imported by both the Pygame and Streamlit apps.
- `data/` — In-memory time-series container (`SimulationData`).
- `app.py` — Legacy Streamlit entry point (still functional, but no longer
  developed; the Pygame app supersedes it).
- `ui/` — Legacy Streamlit panel modules.
- `ai/` — Optional LLM-backed event / scenario generation hooks.
- `types/` — Shared dataclass type definitions.
