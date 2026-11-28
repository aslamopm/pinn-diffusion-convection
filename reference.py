"""Reference solutions for the steady 1D convection-diffusion boundary-value problem

    f''(x) - Pe f'(x) = 0  on  0 <= x <= 1,   f(0) = 0,  f(1) = 1,

with exact solution f(x) = (exp(Pe x) - 1) / (exp(Pe) - 1).

Two independent references:
  analytic(x, pe)   the closed form, written so it does not overflow for large Pe
  fd_solve(n, pe)   second-order central finite differences on a uniform grid, sparse solve

These are benchmark references only (method checks), not research results.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def analytic(x, pe: float) -> np.ndarray:
    """Exact solution. For Pe > 0 uses exp(Pe (x - 1)) (1 - exp(-Pe x)) / (1 - exp(-Pe)),
    which equals the usual form but never forms exp(Pe) on its own."""
    x = np.asarray(x, dtype=float)
    pe = float(pe)
    if pe == 0.0:
        return x.copy()
    if pe > 0.0:
        return np.exp(pe * (x - 1.0)) * (-np.expm1(-pe * x)) / (-np.expm1(-pe))
    return np.expm1(pe * x) / np.expm1(pe)


def analytic_derivative(x, pe: float) -> np.ndarray:
    """f'(x) of the exact solution (f'' = Pe f')."""
    x = np.asarray(x, dtype=float)
    pe = float(pe)
    if pe == 0.0:
        return np.ones_like(x)
    if pe > 0.0:
        return pe * np.exp(pe * (x - 1.0)) / (-np.expm1(-pe))
    return pe * np.exp(pe * x) / np.expm1(pe)


def cell_peclet(n: int, pe: float) -> float:
    """Cell Peclet number Pe h / 2 for n intervals. Central differences give a monotone
    (oscillation-free) solution only when this is below 1."""
    return abs(pe) / (2.0 * n)


def fd_solve(n: int, pe: float) -> tuple[np.ndarray, np.ndarray]:
    """Central finite differences on n intervals (n + 1 nodes, both boundaries included).

    Interior equation at node i:
        (f[i-1] - 2 f[i] + f[i+1]) / h^2 - Pe (f[i+1] - f[i-1]) / (2 h) = 0
    Truncation error O(h^2). Returns (x, f) including the boundary values.
    """
    if n < 2:
        raise ValueError("need at least 2 intervals")
    h = 1.0 / n
    m = n - 1                                   # interior unknowns
    lower = 1.0 / h**2 + pe / (2.0 * h)         # coefficient of f[i-1]
    diag = -2.0 / h**2
    upper = 1.0 / h**2 - pe / (2.0 * h)         # coefficient of f[i+1]
    A = sp.diags([np.full(m - 1, lower), np.full(m, diag), np.full(m - 1, upper)],
                 offsets=[-1, 0, 1], format="csc")
    rhs = np.zeros(m)
    rhs[-1] -= upper * 1.0                      # f(1) = 1 moved to the right-hand side; f(0) = 0 adds nothing
    f_int = spla.spsolve(A, rhs)
    x = np.linspace(0.0, 1.0, n + 1)
    f = np.empty(n + 1)
    f[0], f[-1] = 0.0, 1.0
    f[1:-1] = f_int
    return x, f
