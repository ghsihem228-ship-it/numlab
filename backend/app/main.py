"""FastAPI application for NumLab numerical methods visualizer."""

from __future__ import annotations

from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.safe_expr import compile_math_expr
from app.solvers import compute_fourier, solve_heat_1d, solve_ode

app = FastAPI(title="NumLab API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ODERequest(BaseModel):
    rhs_expr: str = Field(default="-y", description="ODE right-hand side in terms of t and y (single or comma-separated).")
    t0: float = 0.0
    t1: float = 5.0
    y0: list[float] = Field(default_factory=lambda: [1.0])
    method: Literal["euler", "heun", "rk4", "rk45"] = "rk4"
    steps: int = Field(default=100, ge=2, le=100_000)


class FourierRequest(BaseModel):
    expr: str = Field(default="x", description="Function of x on [-L, L].")
    n_terms: int = Field(default=10, ge=1, le=200)
    half_period: float = Field(default=3.141592653589793, gt=0.0)
    n_points: int = Field(default=300, ge=32, le=2000)


class HeatRequest(BaseModel):
    initial_expr: str = Field(default="sin(pi * x)", description="Initial temperature profile u(x, 0).")
    alpha: float = Field(default=0.05, gt=0.0)
    length: float = Field(default=1.0, gt=0.0)
    t_final: float = Field(default=1.0, gt=0.0)
    nx: int = Field(default=40, ge=5, le=250)
    nt: int = Field(default=80, ge=5, le=2000)
    method: Literal["crank_nicolson", "ftcs"] = "crank_nicolson"


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/ode/solve")
def api_solve_ode(req: ODERequest) -> dict[str, object]:
    try:
        exprs = [part.strip() for part in req.rhs_expr.split(",")]
        if len(exprs) != len(req.y0):
            raise ValueError(f"Expected {len(req.y0)} comma-separated expressions for y0, got {len(exprs)}.")
        compiled = [compile_math_expr(e, ("t", "y", *(f"y{i}" for i in range(len(req.y0))))) for e in exprs]

        def rhs(t: float, y: np.ndarray) -> np.ndarray:
            env = {"t": t, "y": float(y[0])}
            for i, val in enumerate(y):
                env[f"y{i}"] = float(val)
            return np.array([float(fn(**env)) for fn in compiled], dtype=np.float64)

        dt = (req.t1 - req.t0) / req.steps
        res = solve_ode(
            rhs,
            t_span=(req.t0, req.t1),
            y0=np.array(req.y0, dtype=np.float64),
            method=req.method,
            step_size=abs(dt),
        )
        return {
            "t": res.t.tolist(),
            "y": res.y.tolist(),
            "method": res.method,
            "nfev": res.nfev,
            "steps": res.steps,
            "runtime_ms": round(res.runtime_ms, 3),
        }
    except (ValueError, TimeoutError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/fourier/compute")
def api_compute_fourier(req: FourierRequest) -> dict[str, object]:
    try:
        fn = compile_math_expr(req.expr, ("x",))
        res = compute_fourier(
            lambda x: np.broadcast_to(np.asarray(fn(x=x), dtype=np.float64), x.shape),
            n_terms=req.n_terms,
            half_period=req.half_period,
            n_points=req.n_points,
        )
        return {
            "x": res.x.tolist(),
            "y_exact": res.y_exact.tolist(),
            "y_approx": res.y_approx.tolist(),
            "a0": res.a0,
            "a_n": res.a_n.tolist(),
            "b_n": res.b_n.tolist(),
            "l2_errors": res.l2_errors.tolist(),
            "runtime_ms": round(res.runtime_ms, 3),
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/heat/solve")
def api_solve_heat(req: HeatRequest) -> dict[str, object]:
    try:
        fn = compile_math_expr(req.initial_expr, ("x",))
        res = solve_heat_1d(
            lambda x: np.broadcast_to(np.asarray(fn(x=x), dtype=np.float64), x.shape),
            alpha=req.alpha,
            length=req.length,
            t_final=req.t_final,
            nx=req.nx,
            nt=req.nt,
            method=req.method,
        )
        # Downsample time snapshots for lightweight frontend rendering (<= 25 slices)
        stride = max(1, len(res.t) // 25)
        indices = list(range(0, len(res.t), stride))
        if indices[-1] != len(res.t) - 1:
            indices.append(len(res.t) - 1)
        return {
            "x": res.x.tolist(),
            "t": res.t[indices].tolist(),
            "u": res.u[indices].tolist(),
            "method": res.method,
            "cfl": round(res.cfl, 4),
            "runtime_ms": round(res.runtime_ms, 3),
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
