"""Benchmark data and classical statistics for parts 3-5 (NumPy/SciPy only, no PyTorch).

Benchmark data: samples of the exact solution at a known Pe plus Gaussian noise of known sigma.
They are synthetic, labelled as such, and used only to check methods against a known answer.

Common design (fixed 2026-11-28, before any run of parts 3-5):
  Pe_true = 10; n_obs = 20 points equally spaced inside (0, 1); sigma = 0.02;
  noise realisation r uses seed 1000 + r.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import curve_fit

from reference import analytic

PE_TRUE, N_OBS, SIGMA = 10.0, 20, 0.02


def make_observations(pe_true: float, n_obs: int, sigma: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """n_obs equally spaced interior points, exact solution plus N(0, sigma^2) noise."""
    x = np.linspace(0.0, 1.0, n_obs + 2)[1:-1]
    rng = np.random.default_rng(seed)
    y = analytic(x, pe_true) + sigma * rng.standard_normal(n_obs)
    return x, y


def nls_fit(x, y, sigma: float) -> tuple[float, float]:
    """Classical reference: weighted nonlinear least squares of the exact solution family f(x; Pe).
    Returns (Pe estimate, standard error from the covariance with the known sigma)."""
    kw = {"sigma": np.full(len(y), sigma), "absolute_sigma": True} if sigma > 0 else {}
    popt, pcov = curve_fit(lambda xx, p: analytic(xx, p), np.asarray(x), np.asarray(y),
                           p0=[1.0], bounds=(1e-3, 500.0), **kw)
    return float(popt[0]), float(math.sqrt(pcov[0, 0]))


def wilson_interval(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion k/n (Wilson 1927)."""
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return centre - half, centre + half


def perturbed_data(y, sigma: float, r: int, m: int) -> np.ndarray:
    """Perturbed copy of the data for ensemble member m of realisation r: y + N(0, sigma^2), independent
    of the realisation noise. Optimising on perturbed data gives posterior samples exactly in the
    linear-Gaussian case (randomise-then-optimise; Bardsley et al. 2014, SIAM J. Sci. Comput. 36, A1895)."""
    rng = np.random.default_rng(200_000 + 1_000 * r + m)
    return np.asarray(y) + sigma * rng.standard_normal(len(y))
