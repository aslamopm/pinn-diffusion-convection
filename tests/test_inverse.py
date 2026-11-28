"""Tests for parts 3-5. Statistical checks use the classical reference, whose behaviour is known."""
import math

import numpy as np
import pytest

from benchmark import (N_OBS, PE_TRUE, SIGMA, make_observations, nls_fit, perturbed_data,
                       wilson_interval)
from reference import analytic


def test_observations_noise_free_equal_exact_solution():
    x, y = make_observations(10.0, 20, 0.0, 1000)
    assert len(x) == 20 and 0.0 < x.min() and x.max() < 1.0
    np.testing.assert_allclose(y, analytic(x, 10.0), rtol=0, atol=1e-15)


def test_observations_reproducible_by_seed_and_differ_between_seeds():
    _, a = make_observations(10.0, 20, 0.02, 1000)
    _, b = make_observations(10.0, 20, 0.02, 1000)
    _, c = make_observations(10.0, 20, 0.02, 1001)
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_perturbed_copies_are_distinct_and_have_the_right_scale():
    _, y = make_observations(10.0, 20, 0.02, 1000)
    d = np.array([perturbed_data(y, 0.02, 0, m) - y for m in range(200)])
    assert not np.array_equal(d[0], d[1])
    assert 0.018 < d.std() < 0.022


def test_nls_recovers_pe_from_noise_free_data():
    x, y = make_observations(10.0, 20, 0.0, 1000)
    pe, _ = nls_fit(x, y, 0.0)
    assert pe == pytest.approx(10.0, rel=1e-6)


def test_nls_interval_covers_about_95_percent():
    # the classical reference must behave as theory says on this design
    covered = 0
    n = 300
    for r in range(n):
        x, y = make_observations(PE_TRUE, N_OBS, SIGMA, 50_000 + r)
        pe, se = nls_fit(x, y, SIGMA)
        covered += abs(pe - PE_TRUE) <= 1.959964 * se
    assert 0.91 <= covered / n <= 0.99


def test_wilson_interval_known_value():
    lo, hi = wilson_interval(50, 100)
    assert lo == pytest.approx(0.4038, abs=1e-4) and hi == pytest.approx(0.5962, abs=1e-4)


def test_wilson_interval_stays_inside_zero_one():
    for k in (0, 50):
        lo, hi = wilson_interval(k, 50)
        assert 0.0 <= lo <= hi <= 1.0 and math.isfinite(lo)


def test_inverse_pinn_recovers_pe_from_noise_free_data():
    pytest.importorskip("torch")
    from inverse import fit_inverse
    x, y = make_observations(10.0, 20, 0.0, 1000)
    pe, _, _ = fit_inverse(x, y, seed=0)
    assert abs(pe - 10.0) / 10.0 < 0.01


def test_data_only_fit_passes_through_boundaries():
    pytest.importorskip("torch")
    from inverse import fit_data_only
    from pinn import predict
    x, y = make_observations(10.0, 20, 0.02, 1000)
    m = fit_data_only(x, y, seed=0, schedule={"adam_steps": 50, "lr": 1e-3, "lbfgs_steps": 0})
    f = predict(m, np.array([0.0, 1.0]))
    assert f[0] == pytest.approx(0.0, abs=1e-15) and f[1] == pytest.approx(1.0, abs=1e-15)
