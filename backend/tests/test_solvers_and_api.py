"""Tests for Fourier, Heat 1D, safe expression evaluator, and FastAPI routes."""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.safe_expr import compile_math_expr
from app.solvers.fourier import compute_fourier
from app.solvers.heat import solve_heat_1d

client = TestClient(app)


def test_safe_expr_blocks_unsafe_code() -> None:
    fn = compile_math_expr("sin(pi * x) + 2", ("x",))
    assert fn(x=0.5) == pytest.approx(3.0)
    with pytest.raises(ValueError):
        compile_math_expr("__import__('os').system('ls')", ("x",))


def test_fourier_convergence() -> None:
    res = compute_fourier(lambda x: x, n_terms=20, half_period=np.pi)
    assert res.l2_errors[-1] < res.l2_errors[0]
    assert abs(res.a0) < 1e-10


def test_heat_1d_decay() -> None:
    res = solve_heat_1d(
        lambda x: np.sin(np.pi * x),
        alpha=0.05,
        length=1.0,
        t_final=1.0,
        nx=30,
        nt=50,
        method="crank_nicolson",
    )
    assert np.max(res.u[-1]) < np.max(res.u[0])
    assert res.u[-1, 0] == 0.0 and res.u[-1, -1] == 0.0


def test_api_endpoints() -> None:
    assert client.get("/health").json() == {"status": "ok"}

    r_ode = client.post(
        "/api/ode/solve",
        json={"rhs_expr": "-y", "t0": 0.0, "t1": 2.0, "y0": [1.0], "method": "rk4", "steps": 40},
    )
    assert r_ode.status_code == 200
    assert r_ode.json()["y"][-1][0] == pytest.approx(np.exp(-2.0), rel=1e-3)

    r_fourier = client.post("/api/fourier/compute", json={"expr": "x", "n_terms": 15})
    assert r_fourier.status_code == 200
    assert len(r_fourier.json()["l2_errors"]) == 15

    r_heat = client.post("/api/heat/solve", json={"initial_expr": "sin(pi * x)", "nx": 25, "nt": 40})
    assert r_heat.status_code == 200
    assert len(r_heat.json()["u"]) > 1
