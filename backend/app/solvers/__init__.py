"""Numerical solvers for NumLab."""

from .fourier import FourierResult, compute_fourier
from .heat import HeatResult, solve_heat_1d
from .ode import ODEResult, solve_ode

__all__ = [
    "ODEResult",
    "solve_ode",
    "FourierResult",
    "compute_fourier",
    "HeatResult",
    "solve_heat_1d",
]
