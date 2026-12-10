"""Fourier series approximation and error analysis."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class FourierResult:
    """Result of a 1D Fourier series approximation on [-L, L]."""

    x: NDArray[np.float64]
    y_exact: NDArray[np.float64]
    y_approx: NDArray[np.float64]
    a0: float
    a_n: NDArray[np.float64]
    b_n: NDArray[np.float64]
    l2_errors: NDArray[np.float64]
    runtime_ms: float


def compute_fourier(
    func: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    *,
    n_terms: int = 10,
    half_period: float = float(np.pi),
    n_points: int = 400,
) -> FourierResult:
    """Compute Fourier series partial sums up to ``n_terms`` on [-L, L]."""
    if isinstance(n_terms, bool) or not isinstance(n_terms, int) or not (1 <= n_terms <= 200):
        raise ValueError("n_terms must be an integer between 1 and 200.")
    if half_period <= 0:
        raise ValueError("half_period must be positive.")
    if isinstance(n_points, bool) or not isinstance(n_points, int) or not (32 <= n_points <= 4000):
        raise ValueError("n_points must be an integer between 32 and 4000.")

    start = time.perf_counter()
    L = float(half_period)
    x = np.linspace(-L, L, n_points, dtype=np.float64)
    y_exact = np.asarray(func(x), dtype=np.float64)
    if y_exact.shape != x.shape or not np.all(np.isfinite(y_exact)):
        raise ValueError("Function evaluation produced invalid or non-finite values.")

    # Symmetric midpoint quadrature grid for accurate coefficients
    quad_n = max(1024, 8 * n_terms)
    dx = (2.0 * L) / quad_n
    xq = -L + (np.arange(quad_n, dtype=np.float64) + 0.5) * dx
    yq = np.asarray(func(xq), dtype=np.float64)

    a0 = float((1.0 / L) * np.sum(yq) * dx)
    a_n = np.zeros(n_terms, dtype=np.float64)
    b_n = np.zeros(n_terms, dtype=np.float64)
    l2_errors = np.zeros(n_terms, dtype=np.float64)

    y_approx = np.full_like(x, 0.5 * a0)
    for n in range(1, n_terms + 1):
        angle_q = (n * np.pi * xq) / L
        an = float((1.0 / L) * np.sum(yq * np.cos(angle_q)) * dx)
        bn = float((1.0 / L) * np.sum(yq * np.sin(angle_q)) * dx)
        a_n[n - 1] = an
        b_n[n - 1] = bn

        angle_x = (n * np.pi * x) / L
        y_approx = y_approx + an * np.cos(angle_x) + bn * np.sin(angle_x)
        l2_errors[n - 1] = float(np.sqrt(np.mean((y_exact - y_approx) ** 2)))

    runtime_ms = (time.perf_counter() - start) * 1000.0
    return FourierResult(
        x=x,
        y_exact=y_exact,
        y_approx=y_approx,
        a0=a0,
        a_n=a_n,
        b_n=b_n,
        l2_errors=l2_errors,
        runtime_ms=runtime_ms,
    )
