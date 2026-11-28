"""Parts 3-5 (PyTorch side): data-only baseline, PINN with data, inverse PINN, worker jobs.

Design shared with benchmark.py (fixed 2026-11-28, before any run of parts 3-5):
  hard boundary conditions (decided after part 2 v1, see run_forward.py addendum);
  network 3 x 32 tanh, float64; 128 collocation points; Adam 3000 steps (lr 1e-3) then L-BFGS 500.
"""
from __future__ import annotations

import numpy as np
import torch

from benchmark import N_OBS, PE_TRUE, SIGMA, make_observations, perturbed_data
from pinn import DTYPE, collocation_points, make_model, ode_residual, predict, train
from reference import analytic

SCHEDULE = {"adam_steps": 3000, "lr": 1e-3, "lbfgs_steps": 500}
N_COL = 128

# Addendum (2026-11-28, post-hoc, after the noise-free unit test failed with Pe_hat = 5.66):
# the inverse fit stopped before convergence (diagnosed: Pe started at 8 converged; a longer run from 1
# converged). Two schedules were tested under the unchanged 1% rule on noise-free data at Pe = 10, 5 and
# 20 (5 and 20 not seen before), with the selection rule fixed before that test: S1 if it passes all
# three, else S2. S1 passed all three (rel. errors 2.0e-3, 3.2e-3, 7.2e-3); S2 failed at Pe = 20
# (8.4e-2). S1 is used for every inverse fit from here on.
INVERSE_SCHEDULE = {"adam_steps": 3000, "lr": 1e-3, "lbfgs_steps": 5000}


def _col(a) -> torch.Tensor:
    return torch.as_tensor(np.asarray(a, dtype=float).reshape(-1, 1), dtype=DTYPE)


def fit_data_only(x, y, seed: int, schedule: dict = SCHEDULE):
    """Same network (with the same hard boundary conditions), fitted to the data only."""
    model = make_model(seed, hard_bc=True)
    xt, yt = _col(x), _col(y)
    zero = torch.zeros((), dtype=DTYPE)

    def loss():
        l_data = torch.mean((model(xt) - yt) ** 2)
        return l_data, l_data, zero

    train(model, loss, **schedule)
    return model


def fit_with_physics(x, y, pe: float, seed: int, schedule: dict = SCHEDULE):
    """PINN with known Pe: data misfit + ODE residual, equal weights (Raissi et al. 2019)."""
    model = make_model(seed, hard_bc=True)
    xt, yt, xc = _col(x), _col(y), collocation_points(N_COL)

    def loss():
        l_data = torch.mean((model(xt) - yt) ** 2)
        l_res = torch.mean(ode_residual(model, xc, pe) ** 2)
        return l_data + l_res, l_data, l_res

    train(model, loss, **schedule)
    return model


def fit_inverse(x, y, seed: int, pe_init: float = 1.0, schedule: dict = INVERSE_SCHEDULE):
    """Inverse PINN: Pe is a trainable parameter, learned together with the network.
    Returns (Pe estimate, model, training log)."""
    model = make_model(seed, hard_bc=True)
    pe = torch.nn.Parameter(torch.tensor(pe_init, dtype=DTYPE))
    xt, yt, xc = _col(x), _col(y), collocation_points(N_COL)

    def loss():
        l_data = torch.mean((model(xt) - yt) ** 2)
        l_res = torch.mean(ode_residual(model, xc, pe) ** 2)
        return l_data + l_res, l_data, l_res

    log = train(model, loss, params=list(model.parameters()) + [pe], **schedule)
    return float(pe.detach()), model, log


# ---- jobs for worker processes (top level so that the 'spawn' start method can import them) ----

def baseline_job(r: int) -> dict:
    torch.set_num_threads(1)
    x, y = make_observations(PE_TRUE, N_OBS, SIGMA, 1000 + r)
    xe = np.linspace(0.0, 1.0, 1001)
    fe = analytic(xe, PE_TRUE)
    out = {"realisation": r}
    for name, model in (("data_only", fit_data_only(x, y, seed=0)),
                        ("physics", fit_with_physics(x, y, PE_TRUE, seed=0))):
        err = predict(model, xe) - fe
        out[f"{name}_rms"] = float(np.sqrt(np.mean(err ** 2)))
        out[f"{name}_max"] = float(np.max(np.abs(err)))
    return out


def uq_job(job: tuple) -> dict:
    """job = (method, r, m): method 'init' trains member m on the realisation's data with init seed m;
    'rml' trains member m on a perturbed copy of the data, also with init seed m."""
    torch.set_num_threads(1)
    method, r, m = job
    x, y = make_observations(PE_TRUE, N_OBS, SIGMA, 1000 + r)
    if method == "rml":
        y = perturbed_data(y, SIGMA, r, m)
    pe_hat, _, _ = fit_inverse(x, y, seed=m)
    return {"method": method, "realisation": r, "member": m, "pe_hat": pe_hat}
