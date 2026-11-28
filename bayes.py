"""Part 6: Bayesian inference for Pe (NumPy only).

Model: y_i = f(x_i; Pe) + e_i, e_i ~ N(0, sigma^2), with f the exact solution of f'' - Pe f' = 0,
f(0) = 0, f(1) = 1. Parameters are sampled on the log scale: theta = log Pe (and s = log sigma when
sigma is unknown).

Pieces, each with its own reference check:
  * exact posterior on a grid (one or two parameters, so quadrature is exact up to grid error);
  * random-walk Metropolis with adaptation during warm-up only (Robbins-Monro step size,
    Andrieu & Thoms 2008; covariance from warm-up draws, Haario, Saksman & Tamminen 2001); the kernel
    is fixed for every kept draw, so the kept chain is an ordinary Metropolis chain;
  * convergence diagnostics: rank-normalised split-R-hat and bulk effective sample size
    (Vehtari, Gelman, Simpson, Carpenter & Buerkner 2021, Bayesian Analysis 16, 667);
  * simulation-based calibration ranks (Talts, Betancourt, Simpson, Vehtari & Gelman 2018, arXiv:1804.06788).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import stats

PE_BOUNDS = (1.0, 100.0)          # prior support for Pe
SIGMA_BOUNDS = (1e-3, 1.0)        # prior support for sigma when it is unknown


# ---------------------------------------------------------------- forward model and posterior

def forward(x: np.ndarray, pe: np.ndarray) -> np.ndarray:
    """Exact solution for an array of Pe > 0: returns shape (len(pe), len(x))."""
    pe = np.asarray(pe, dtype=float).reshape(-1, 1)
    x = np.asarray(x, dtype=float).reshape(1, -1)
    return np.exp(pe * (x - 1.0)) * (-np.expm1(-pe * x)) / (-np.expm1(-pe))


@dataclass(frozen=True)
class Model:
    """Posterior for theta = log Pe (d = 1, known sigma) or (log Pe, log sigma) (d = 2).

    prior_pe: 'loguniform' (uniform in log Pe) or 'uniform' (uniform in Pe; Jacobian exp(theta))."""
    x: np.ndarray
    y: np.ndarray
    sigma: float | None = 0.02          # None = unknown, log-uniform prior on SIGMA_BOUNDS
    prior_pe: str = "loguniform"

    @property
    def dim(self) -> int:
        return 1 if self.sigma is not None else 2

    def bounds(self) -> np.ndarray:
        b = [np.log(PE_BOUNDS)]
        if self.sigma is None:
            b.append(np.log(SIGMA_BOUNDS))
        return np.array(b)

    def logpost(self, p: np.ndarray) -> np.ndarray:
        """Log posterior (up to a constant) for points p of shape (K, d). -inf outside the prior."""
        p = np.atleast_2d(p)
        lo, hi = self.bounds().T
        inside = np.all((p >= lo) & (p <= hi), axis=1)
        out = np.full(p.shape[0], -np.inf)
        if not inside.any():
            return out
        q = p[inside]
        theta = q[:, 0]
        r = self.y[None, :] - forward(self.x, np.exp(theta))
        if self.sigma is None:
            sig = np.exp(q[:, 1])
            ll = -len(self.y) * np.log(sig) - 0.5 * np.sum(r ** 2, axis=1) / sig ** 2
        else:
            ll = -0.5 * np.sum(r ** 2, axis=1) / self.sigma ** 2
        lp = theta.copy() if self.prior_pe == "uniform" else np.zeros_like(theta)
        out[inside] = ll + lp
        return out

    def sample_prior(self, k: int, rng: np.random.Generator) -> np.ndarray:
        """Starting points drawn from the prior (dispersed starts for the R-hat check)."""
        lo, hi = self.bounds().T
        u = rng.random((k, self.dim))
        p = lo + u * (hi - lo)
        if self.prior_pe == "uniform":
            p[:, 0] = np.log(PE_BOUNDS[0] + u[:, 0] * (PE_BOUNDS[1] - PE_BOUNDS[0]))
        return p


# ---------------------------------------------------------------- exact posterior on a grid

@dataclass
class GridPosterior:
    theta: np.ndarray       # grid in log Pe
    dens: np.ndarray        # normalised marginal density of theta on that grid

    def cdf(self) -> np.ndarray:
        c = np.concatenate([[0.0], np.cumsum(0.5 * (self.dens[1:] + self.dens[:-1]) * np.diff(self.theta))])
        return c / c[-1]

    def quantile_pe(self, q: float) -> float:
        return float(np.exp(np.interp(q, self.cdf(), self.theta)))

    def mean_pe(self) -> float:
        return float(np.trapezoid(np.exp(self.theta) * self.dens, self.theta))

    def sd_pe(self) -> float:
        m2 = float(np.trapezoid(np.exp(2 * self.theta) * self.dens, self.theta))
        return math.sqrt(max(m2 - self.mean_pe() ** 2, 0.0))


def _grid_eval(model: Model, axes: list[np.ndarray]) -> np.ndarray:
    mesh = np.meshgrid(*axes, indexing="ij")
    pts = np.column_stack([m.ravel() for m in mesh])
    lp = np.concatenate([model.logpost(pts[i:i + 200_000]) for i in range(0, len(pts), 200_000)])
    return lp.reshape([len(a) for a in axes])


def grid_posterior(model: Model, n_coarse: int = 1201, n_fine: int = 2001, tail: float = 1e-10,
                   n_fine_sigma: int = 801) -> GridPosterior:
    """Two-stage grid: a coarse grid over the whole prior box finds where the mass is; a fine grid
    over that region gives the marginal density of theta (sigma integrated out when unknown)."""
    lo, hi = model.bounds().T
    n_c = [n_coarse] + ([401] if model.dim == 2 else [])
    axes = [np.linspace(a, b, n) for a, b, n in zip(lo, hi, n_c)]
    lp = _grid_eval(model, axes)
    w = np.exp(lp - lp.max())
    box = []
    for k, ax in enumerate(axes):
        marg = w.sum(axis=tuple(j for j in range(model.dim) if j != k))
        c = np.cumsum(marg) / marg.sum()
        i0 = max(int(np.searchsorted(c, tail)) - 2, 0)
        i1 = min(int(np.searchsorted(c, 1 - tail)) + 2, len(ax) - 1)
        box.append((ax[i0], ax[i1]))
    n_f = [n_fine] + ([n_fine_sigma] if model.dim == 2 else [])
    axes = [np.linspace(a, b, n) for (a, b), n in zip(box, n_f)]
    lp = _grid_eval(model, axes)
    w = np.exp(lp - lp.max())
    if model.dim == 2:
        w = np.trapezoid(w, axes[1], axis=1)
    w = w / np.trapezoid(w, axes[0])
    return GridPosterior(axes[0], w)


# ---------------------------------------------------------------- adaptive random-walk Metropolis

def metropolis(model: Model, rng: np.random.Generator, n_chains: int = 4, n_warm: int = 3000,
               n_keep: int = 5000) -> tuple[np.ndarray, np.ndarray]:
    """Returns (draws of shape (n_chains, n_keep, d), acceptance rate per chain over kept draws).

    Warm-up, first half: Robbins-Monro on the log step size, target acceptance 0.44 (d = 1) or 0.35
    (d = 2). Second half: proposal covariance = covariance of the chain's own draws from the second
    quarter of warm-up, scaled by 2.38^2 / d, step size adapted again. Then everything is frozen."""
    d = model.dim
    target = 0.44 if d == 1 else 0.35
    x = model.sample_prior(n_chains, rng)
    lp = model.logpost(x)
    chol = np.tile(np.eye(d), (n_chains, 1, 1))
    log_step = np.full(n_chains, np.log(0.1))
    warm = np.empty((n_warm, n_chains, d))
    keep = np.empty((n_keep, n_chains, d))
    accepted = np.zeros(n_chains)
    half = n_warm // 2
    t0 = 0
    for i in range(n_warm + n_keep):
        z = rng.standard_normal((n_chains, d))
        prop = x + np.exp(log_step)[:, None] * np.einsum("kij,kj->ki", chol, z)
        lpp = model.logpost(prop)
        acc = np.log(rng.random(n_chains)) < (lpp - lp)
        x[acc], lp[acc] = prop[acc], lpp[acc]
        if i < n_warm:
            warm[i] = x
            gamma = (i - t0 + 1) ** -0.6
            log_step += gamma * (acc.astype(float) - target)
            if i == half:
                for k in range(n_chains):
                    seg = warm[half // 2: half + 1, k, :]
                    c = np.atleast_2d(np.cov(seg.T)) * (2.38 ** 2 / d) + 1e-12 * np.eye(d)
                    chol[k] = np.linalg.cholesky(c)
                log_step[:] = 0.0
                t0 = i + 1
        else:
            keep[i - n_warm] = x
            accepted += acc
    return keep.transpose(1, 0, 2), accepted / n_keep


# ---------------------------------------------------------------- diagnostics (Vehtari et al. 2021)

def _split(chains: np.ndarray) -> np.ndarray:
    n = chains.shape[1] // 2
    return np.concatenate([chains[:, :n], chains[:, -n:]], axis=0)


def _rank_normalise(chains: np.ndarray) -> np.ndarray:
    r = stats.rankdata(chains, method="average").reshape(chains.shape)
    return stats.norm.ppf((r - 0.375) / (chains.size + 0.25))


def _rhat_basic(chains: np.ndarray) -> float:
    m, n = chains.shape
    means = chains.mean(axis=1)
    w = chains.var(axis=1, ddof=1).mean()
    b = n * means.var(ddof=1)
    return float(math.sqrt(((n - 1) / n * w + b / n) / w))


def rhat(chains: np.ndarray) -> float:
    """Rank-normalised split-R-hat for draws of shape (chains, draws): max of bulk and folded."""
    s = _split(chains)
    bulk = _rhat_basic(_rank_normalise(s))
    folded = _rhat_basic(_rank_normalise(np.abs(s - np.median(s))))
    return max(bulk, folded)


def _autocov(x: np.ndarray) -> np.ndarray:
    n = len(x)
    f = np.fft.rfft(x - x.mean(), n=2 * n)
    return np.fft.irfft(f * np.conjugate(f))[:n] / n


def _ess_basic(chains: np.ndarray) -> float:
    """Multi-chain ESS with Geyer's initial monotone sequence (as in Stan and ArviZ)."""
    m, n = chains.shape
    acov = np.array([_autocov(c) for c in chains])
    chain_var = acov[:, 0] * n / (n - 1)
    mean_var = chain_var.mean()
    var_plus = mean_var * (n - 1) / n + (chains.mean(axis=1).var(ddof=1) if m > 1 else 0.0)
    rho = np.zeros(n)
    rho_even, rho_odd = 1.0, 1.0 - (mean_var - acov[:, 1].mean()) / var_plus
    rho[0], rho[1] = rho_even, rho_odd
    t = 1
    while t < n - 3 and (rho_even + rho_odd) > 0.0:
        rho_even = 1.0 - (mean_var - acov[:, t + 1].mean()) / var_plus
        rho_odd = 1.0 - (mean_var - acov[:, t + 2].mean()) / var_plus
        if rho_even + rho_odd >= 0:
            rho[t + 1], rho[t + 2] = rho_even, rho_odd
        t += 2
    max_t = t - 2
    if rho_odd > 0:
        rho[max_t + 1] = rho_odd
    t = 1
    while t <= max_t - 2:
        if rho[t + 1] + rho[t + 2] > rho[t - 1] + rho[t]:
            rho[t + 1] = rho[t + 2] = (rho[t - 1] + rho[t]) / 2.0
        t += 2
    tau = -1.0 + 2.0 * rho[: max_t + 1].sum() + rho[max_t + 1]
    tau = max(tau, 1.0 / math.log10(m * n))
    return float(m * n / tau)


def ess_bulk(chains: np.ndarray) -> float:
    return _ess_basic(_rank_normalise(_split(chains)))


def ess_mean(chains: np.ndarray) -> float:
    return _ess_basic(_split(chains))


# ---------------------------------------------------------------- one full fit

def fit(model: Model, rng: np.random.Generator, n_chains: int = 4, n_warm: int = 3000, n_keep: int = 5000) -> dict:
    draws, acc = metropolis(model, rng, n_chains, n_warm, n_keep)
    th = draws[:, :, 0]
    pe = np.exp(th)
    flat = pe.ravel()
    diag = {"rhat": max(rhat(draws[:, :, j]) for j in range(model.dim)),
            "ess_bulk": min(ess_bulk(draws[:, :, j]) for j in range(model.dim))}
    ess_m = ess_mean(pe)
    return {"draws_theta": th, "draws": draws, "acceptance": acc.tolist(), **diag,
            "mean": float(flat.mean()), "sd": float(flat.std(ddof=1)),
            "mcse_mean": float(flat.std(ddof=1) / math.sqrt(ess_m)),
            "q025": float(np.quantile(flat, 0.025)), "q975": float(np.quantile(flat, 0.975))}


def sbc_rank(theta_true: float, draws_theta: np.ndarray, n_ranks: int = 99) -> int:
    """Rank of the true value among n_ranks draws thinned evenly from the pooled chains."""
    flat = draws_theta.ravel()
    idx = np.linspace(0, len(flat) - 1, n_ranks).astype(int)
    return int(np.sum(flat[idx] < theta_true))
