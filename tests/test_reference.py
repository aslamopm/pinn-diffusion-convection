"""Tests for the reference solutions (no PyTorch needed)."""
import math

import numpy as np
import pytest

from common import prepare_outdir
from reference import analytic, analytic_derivative, cell_peclet, fd_solve


@pytest.mark.parametrize("pe", [-5.0, 0.0, 1e-8, 1.0, 10.0, 50.0, 300.0])
def test_analytic_meets_boundary_conditions(pe):
    f = analytic([0.0, 1.0], pe)
    assert f[0] == pytest.approx(0.0, abs=1e-14)
    assert f[1] == pytest.approx(1.0, abs=1e-14)


@pytest.mark.parametrize("pe", [1.0, 10.0, 50.0])
def test_stable_form_equals_textbook_form(pe):
    x = np.linspace(0, 1, 101)
    textbook = (np.exp(pe * x) - 1.0) / (np.exp(pe) - 1.0)
    np.testing.assert_allclose(analytic(x, pe), textbook, rtol=1e-12, atol=1e-15)


def test_large_pe_does_not_overflow():
    f = analytic(np.linspace(0, 1, 11), 800.0)       # exp(800) would overflow
    assert np.all(np.isfinite(f)) and f[-1] == pytest.approx(1.0)


def test_small_pe_tends_to_linear():
    x = np.linspace(0, 1, 11)
    np.testing.assert_allclose(analytic(x, 1e-8), x, atol=1e-7)


@pytest.mark.parametrize("pe", [1.0, 10.0])
def test_derivative_matches_numerical_derivative(pe):
    x = np.linspace(0.1, 0.9, 9)
    h = 1e-6
    num = (analytic(x + h, pe) - analytic(x - h, pe)) / (2 * h)
    np.testing.assert_allclose(analytic_derivative(x, pe), num, rtol=1e-6)


def test_fd_matches_analytic_on_fine_grid():
    x, f = fd_solve(2000, 10.0)
    assert np.max(np.abs(f - analytic(x, 10.0))) < 1e-5


def test_fd_second_order_on_a_quick_case():
    errs = []
    for n in (50, 100, 200):
        x, f = fd_solve(n, 1.0)
        errs.append(np.max(np.abs(f - analytic(x, 1.0))))
    orders = [math.log2(errs[k] / errs[k + 1]) for k in range(2)]
    assert all(1.9 <= p <= 2.1 for p in orders)


def test_fd_monotone_when_cell_peclet_below_one():
    n = 64
    assert cell_peclet(n, 50.0) < 1.0
    _, f = fd_solve(n, 50.0)
    assert np.all(np.diff(f) >= 0.0)


def test_fd_oscillates_when_cell_peclet_above_one():
    # planted failure: the known limitation of central differences must show up
    n = 10
    assert cell_peclet(n, 50.0) > 1.0
    _, f = fd_solve(n, 50.0)
    assert np.any(np.diff(f) < 0.0)


def test_fd_rejects_too_few_intervals():
    with pytest.raises(ValueError):
        fd_solve(1, 1.0)


def test_outdir_refuses_overwrite(tmp_path):
    d = tmp_path / "run"
    prepare_outdir(d)
    (d / "result.json").write_text("{}")
    with pytest.raises(FileExistsError):
        prepare_outdir(d)
    prepare_outdir(d, overwrite=True)
