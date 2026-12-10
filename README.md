# NumLab

An interactive numerical methods visualizer for learning ODEs, Fourier series,
and the heat equation through solution, error, and convergence plots.

## Current module

The core backend and web application are now implemented:
- **ODE solvers (`backend/app/solvers/ode.py`):** Euler, Heun, RK4, and adaptive RK45, with scalar/vector states, work limits, timing, and analytical/convergence tests.
- **Fourier & 1D Heat solvers (`backend/app/solvers/fourier.py`, `heat.py`):** Fourier series/Gibbs phenomenon lab and 1D heat equation solver.
- **REST API & safe parser (`backend/app/main.py`, `safe_expr.py`):** Validated FastAPI endpoints with a restricted mathematical expression parser and automated tests (`test_solvers_and_api.py`).
- **React/TypeScript frontend (`frontend/src/App.tsx`):** Interactive tabs for `ode`, `fourier`, and `heat` with live SVG solution/error/convergence plots (`LinePlot`).

GIF demos, Docker, CI, and deployment configuration are still pending.

## Quick start

### Backend (Python 3.12 + FastAPI)

From the repository root:

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r backend/requirements-dev.lock
.venv/bin/pip install --no-deps -e './backend[dev]'
cd backend
../.venv/bin/python -m pytest
../.venv/bin/ruff check .
