"""Tests for part 6. Expected values come from closed forms or an independent library, never from the
code path under test."""
import math

import numpy as np
import pytest
from scipy import stats

from bayes import (GridPosterior, Model, _ess_basic, ess_bulk, fit, forward, grid_posterior, metropolis,
                   rhat, sbc_rank)
from benchmark import make_observations
from reference import analytic


class GaussModel(Model):
    """A Model whose log posterior is a known Gaussian, to test the sampler and the grid exactly."""

    def __new__(cls, mean, cov):
        obj = object.__new__(cls)
        object.__setattr__(obj, "_mean", np.atleast_1d(mean).astype(float))
        object.__setattr__(obj, "_prec", np.linalg.inv(np.atleast_2d(cov)))
        return obj

    def __init__(self, mean, cov):
        pass

    @property
    def dim(self):
        return len(self._mean)

    def bounds(self):
        return np.array([[m - 12.0, m + 12.0] for m in self._mean])

    def logpost(self, p):
        p = np.atleast_2d(p)
        d = p - self._mean
        lp = -0.5 * np.einsum("ki,ij,kj->k", d, self._prec, d)
        lo, hi = self.bounds().T
        lp[~np.all((p >= lo) & (p <= hi), axis=1)] = -np.inf
        return lp

    def sample_prior(self, k, rng):
        return self._mean + rng.uniform(-3, 3, size=(k, self.dim))


def test_forward_matches_reference_solution():
    x = np.linspace(0, 1, 11)
    f = forward(x, np.array([1.0, 10.0, 50.0]))
    for i, pe in enumerate((1.0, 10.0, 50.0)):
        np.testing.assert_allclose(f[i], analytic(x, pe), rtol=1e-12, atol=1e-15)


def test_logpost_is_minus_inf_outside_prior_and_finite_inside():
    x, y = make_observations(10.0, 20, 0.02, 1000)
    m = Model(x, y)
    lp = m.logpost(np.array([[np.log(0.5)], [np.log(10.0)], [np.log(200.0)]]))
    assert lp[0] == -np.inf and np.isfinite(lp[1]) and lp[2] == -np.inf


def test_uniform_prior_adds_the_jacobian():
    x, y = make_observations(10.0, 20, 0.02, 1000)
    p = np.array([[np.log(5.0)], [np.log(20.0)]])
    diff = Model(x, y, prior_pe="uniform").logpost(p) - Model(x, y).logpost(p)
    np.testing.assert_allclose(diff, p[:, 0])


def test_grid_posterior_of_a_gaussian_is_exact():
    m = GaussModel([2.0], [[0.04]])
    g = grid_posterior(m)
    assert np.trapezoid(g.dens, g.theta) == pytest.approx(1.0, abs=1e-9)
    lo = math.log(g.quantile_pe(0.025))
    assert lo == pytest.approx(2.0 - 1.959964 * 0.2, abs=1e-4)
    # E[exp(theta)] for a normal theta is exp(mu + s^2 / 2)
    assert g.mean_pe() == pytest.approx(math.exp(2.0 + 0.02), rel=1e-6)


def test_grid_posterior_marginalises_the_second_parameter():
    cov = np.array([[0.04, 0.03], [0.03, 0.09]])
    g = grid_posterior(GaussModel([1.0, 0.0], cov))
    sd = math.sqrt(np.trapezoid((g.theta - 1.0) ** 2 * g.dens, g.theta))
    assert sd == pytest.approx(0.2, rel=1e-3)


@pytest.mark.parametrize("cov", [[[1.0]], [[1.0, 0.8], [0.8, 1.0]]])
def test_metropolis_recovers_a_known_gaussian(cov):
    rng = np.random.default_rng(1)
    cov = np.array(cov)
    draws, acc = metropolis(GaussModel(np.zeros(len(cov)), cov), rng, n_chains=4, n_warm=2000, n_keep=20000)
    flat = draws.reshape(-1, len(cov))
    np.testing.assert_allclose(flat.mean(axis=0), 0.0, atol=0.06)
    np.testing.assert_allclose(np.cov(flat.T), cov, atol=0.08)
    assert np.all((acc > 0.2) & (acc < 0.6))


def test_rhat_near_one_for_iid_and_large_for_shifted_chains():
    rng = np.random.default_rng(2)
    iid = rng.standard_normal((4, 2000))
    assert rhat(iid) < 1.01
    shifted = iid + np.array([0.0, 0.0, 0.0, 1.0])[:, None]
    assert rhat(shifted) > 1.1


def test_ess_of_ar1_matches_theory():
    rng = np.random.default_rng(3)
    phi, n, m = 0.9, 20000, 4
    x = np.zeros((m, n))
    e = rng.standard_normal((m, n))
    for t in range(1, n):
        x[:, t] = phi * x[:, t - 1] + e[:, t]
    theory = m * n * (1 - phi) / (1 + phi)
    assert _ess_basic(x) == pytest.approx(theory, rel=0.15)


def test_ess_bulk_agrees_with_arviz():
    az = pytest.importorskip("arviz")
    rng = np.random.default_rng(4)
    x = np.cumsum(rng.standard_normal((4, 3000)), axis=1) * 0.05 + rng.standard_normal((4, 3000))
    ess_ref = getattr(az, "ess", None)
    if ess_ref is None:
        pytest.skip("this ArviZ version has no az.ess")
    try:
        ref = float(np.asarray(ess_ref(x, method="bulk")).squeeze())
    except Exception as exc:  # noqa: BLE001 - API differs between ArviZ versions
        pytest.skip(f"az.ess call not supported here: {exc}")
    assert ess_bulk(x) == pytest.approx(ref, rel=0.02)


def test_sbc_ranks_uniform_for_an_exact_sampler_and_not_for_a_biased_one():
    rng = np.random.default_rng(5)
    good, bad = [], []
    for _ in range(2000):
        truth = rng.standard_normal()
        post = rng.standard_normal((1, 99)) + 0.0     # exact posterior draws equal prior here (no data)
        good.append(sbc_rank(truth, post))
        bad.append(sbc_rank(truth, post + 0.5))       # planted bias
    p_good = stats.chisquare(np.bincount(np.array(good) // 5, minlength=20)).pvalue
    p_bad = stats.chisquare(np.bincount(np.array(bad) // 5, minlength=20)).pvalue
    assert p_good > 0.001 and p_bad < 1e-6


def test_fit_on_benchmark_data_converges_and_agrees_with_grid():
    x, y = make_observations(10.0, 20, 0.02, 1000)
    m = Model(x, y)
    f = fit(m, np.random.default_rng(6))
    g = grid_posterior(m)
    assert f["rhat"] < 1.01 and f["ess_bulk"] > 400
    assert abs(f["mean"] - g.mean_pe()) < 4 * f["mcse_mean"]


def test_gridposterior_cdf_is_monotone_and_ends_at_one():
    th = np.linspace(-5, 5, 1001)
    g = GridPosterior(th, stats.norm.pdf(th))
    c = g.cdf()
    assert c[0] == 0.0 and c[-1] == pytest.approx(1.0) and np.all(np.diff(c) >= 0)
