"""1D Heat Equation PDE solver (FTCS explicit and Crank-Nicolson implicit)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Literal

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import solve_banded


@dataclass(frozen=True)
class HeatResult:
    """Result of solving u_t = alpha * u_xx on [0, L] with zero Dirichlet BCs."""

    x: NDArray[np.float64]
    t: NDArray[np.float64]
    u: NDArray[np.float64]
    method: str
    cfl: float
    runtime_ms: float


def solve_heat_1d(
    initial_condition: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    *,
    alpha: float = 0.01,
    length: float = 1.0,
    t_final: float = 1.0,
    nx: int = 50,
    nt: int = 200,
    method: Literal["crank_nicolson", "ftcs"] = "crank_nicolson",
) -> HeatResult:
    """Solve 1D heat equation u_t = alpha * u_xx with u(0, t) = u(L, t) = 0."""
    if alpha <= 0 or length <= 0 or t_final <= 0:
        raise ValueError("alpha, length, and t_final must be positive.")
    if not (5 <= nx <= 500) or not (5 <= nt <= 5000):
        raise ValueError("nx must be in [5, 500] and nt in [5, 5000].")
    if method not in ("crank_nicolson", "ftcs"):
        raise ValueError(f"Unsupported method: {method!r}.")

    start = time.perf_counter()
    x = np.linspace(0.0, length, nx, dtype=np.float64)
    t = np.linspace(0.0, t_final, nt, dtype=np.float64)
    dx = length / (nx - 1)
    dt = t_final / (nt - 1)
    r = (alpha * dt) / (dx * dx)

    if method == "ftcs" and r > 0.5:
        raise ValueError(
            f"FTCS is unstable for CFL r={r:.3f} > 0.5. Increase nt, decrease nx, or use 'crank_nicolson'."
        )

    u = np.zeros((nt, nx), dtype=np.float64)
    u0 = np.array(initial_condition(x), dtype=np.float64, copy=True)
    if u0.shape != x.shape or not np.all(np.isfinite(u0)):
        raise ValueError("Initial condition produced invalid values.")
    u0[0] = 0.0
    u0[-1] = 0.0
    u[0] = u0

    m = nx - 2
    if method == "ftcs":
        for n in range(nt - 1):
            u[n + 1, 1:-1] = u[n, 1:-1] + r * (u[n, 2:] - 2.0 * u[n, 1:-1] + u[n, :-2])
    else:
        # Crank-Nicolson tridiagonal matrix in banded form (3, m)
        ab = np.zeros((3, m), dtype=np.float64)
        ab[0, 1:] = -0.5 * r
        ab[1, :] = 1.0 + r
        ab[2, :-1] = -0.5 * r

        for n in range(nt - 1):
            rhs = (
                0.5 * r * u[n, :-2]
                + (1.0 - r) * u[n, 1:-1]
                + 0.5 * r * u[n, 2:]
            )
            u[n + 1, 1:-1] = solve_banded((1, 1), ab, rhs)

    runtime_ms = (time.perf_counter() - start) * 1000.0
    return HeatResult(x=x, t=t, u=u, method=method, cfl=float(r), runtime_ms=runtime_ms)
