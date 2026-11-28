"""Tests for the PINN code. Expected values come from closed forms, not from the training path."""
import math

import numpy as np
import pytest
import torch
from torch import nn

from pinn import (DTYPE, boundary_error, collocation_points, make_model, ode_residual,
                  physics_loss, predict, train)
from reference import analytic


class ExactSolution(nn.Module):
    """The exact solution written as a torch module: its residual and boundary error must be ~0."""

    def __init__(self, pe):
        super().__init__()
        self.pe = pe

    def forward(self, x):
        return torch.expm1(self.pe * x) / math.expm1(self.pe)


class Square(nn.Module):
    def forward(self, x):
        return x ** 2


@pytest.mark.parametrize("pe", [1.0, 3.0, 10.0])
def test_residual_is_zero_for_exact_solution(pe):
    x = collocation_points(101)
    r = ode_residual(ExactSolution(pe), x, pe)
    assert torch.max(torch.abs(r)).item() < 1e-9 * max(1.0, pe ** 2)


def test_boundary_error_is_zero_for_exact_solution():
    assert torch.max(torch.abs(boundary_error(ExactSolution(4.0)))).item() < 1e-14


def test_residual_of_known_function():
    # f = x^2: f'' - Pe f' = 2 - 2 Pe x
    pe = 5.0
    x = collocation_points(11)
    r = ode_residual(Square(), x, pe)
    torch.testing.assert_close(r.detach(), 2.0 - 2.0 * pe * x)


def test_residual_accepts_trainable_pe_and_passes_gradient():
    pe = torch.tensor(2.0, dtype=DTYPE, requires_grad=True)
    model = make_model(0)
    total, _, _ = physics_loss(model, collocation_points(16), pe)
    total.backward()
    assert pe.grad is not None and torch.isfinite(pe.grad)


def test_float64_throughout():
    model = make_model(0)
    assert all(p.dtype == torch.float64 for p in model.parameters())
    assert predict(model, np.array([0.5])).dtype == np.float64


def test_same_seed_gives_identical_training_and_new_seed_differs():
    def short_run(seed):
        m = make_model(seed)
        x = collocation_points(32)
        train(m, lambda: physics_loss(m, x, 1.0), adam_steps=50, lbfgs_steps=0)
        return torch.cat([p.detach().ravel() for p in m.parameters()])

    a, b, c = short_run(0), short_run(0), short_run(1)
    assert torch.equal(a, b)
    assert not torch.equal(a, c)


def test_untrained_network_fails_the_pass_mark():
    # planted failure: the evaluation must not report an untrained network as accurate
    x = np.linspace(0, 1, 1001)
    err = np.max(np.abs(predict(make_model(0), x) - analytic(x, 1.0)))
    assert err > 1e-3


def test_training_reaches_pass_mark_at_pe1():
    # the same rule as run_forward.py, on a shorter schedule
    m = make_model(0)
    x_col = collocation_points(128)
    train(m, lambda: physics_loss(m, x_col, 1.0), adam_steps=3000, lbfgs_steps=500)
    x = np.linspace(0, 1, 1001)
    assert np.max(np.abs(predict(m, x) - analytic(x, 1.0))) < 1e-3


def test_hard_bc_meets_boundaries_exactly_before_training():
    m = make_model(0, hard_bc=True)
    assert torch.max(torch.abs(boundary_error(m))).item() < 1e-15


def test_hard_bc_cannot_be_constant():
    # planted check: a constant f cannot satisfy f(0) = 0 and f(1) = 1 together
    m = make_model(3, hard_bc=True)
    f = predict(m, np.array([0.0, 1.0]))
    assert f[1] - f[0] == pytest.approx(1.0, abs=1e-15)


def test_hard_bc_training_reaches_pass_mark_at_pe1():
    m = make_model(0, hard_bc=True)
    x_col = collocation_points(128)
    train(m, lambda: physics_loss(m, x_col, 1.0), adam_steps=3000, lbfgs_steps=500)
    x = np.linspace(0, 1, 1001)
    assert np.max(np.abs(predict(m, x) - analytic(x, 1.0))) < 1e-3
