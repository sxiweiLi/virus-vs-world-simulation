# Virus vs. The World

A Python web-based simulation game that models disease spread and global response using an SEIR epidemiological framework, interactive Streamlit UI, and AI-driven narrative events.

## Setup

```bash
cd virus_vs_world
python -m venv .venv
.venv\Scripts\activate   # Windows
pip install -r requirements.txt
```

## Run

```bash
streamlit run app.py
```

## Project layout

- `app.py` — Streamlit entry point and main application loop.
- `engine/` — Simulation and SEIR dynamics.
- `ui/` — Dashboard panels and controls.
- `utils/` — Shared constants and configuration.
- `data/` — Sample or generated simulation datasets.
- `ai/` — LLM-backed event and scenario generation.
- `types/` — Data models and type definitions.
