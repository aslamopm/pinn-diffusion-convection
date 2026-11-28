"""Physics-informed neural network (PINN) for f'' - Pe f' = 0 on [0, 1], f(0) = 0, f(1) = 1.

Method (Raissi, Perdikaris & Karniadakis 2019, J. Comput. Phys. 378, 686):
  * a small fully connected network f_theta(x) with tanh activations;
  * the ODE residual r = f'' - Pe f' is computed by automatic differentiation;
  * loss = mean(r^2) at fixed collocation points + w_bc * mean((f(0) - 0)^2, (f(1) - 1)^2);
  * Adam, then L-BFGS with a strong-Wolfe line search.
Everything runs in float64 on the CPU. Pe may be a float (forward problem) or a trainable
tensor (inverse problem, part 4).
"""
from __future__ import annotations

import time

import numpy as np
import torch
from torch import nn

DTYPE = torch.float64


class MLP(nn.Module):
    """depth hidden layers of `width` tanh units, scalar input and output.
    Xavier-normal weights and zero biases (Glorot & Bengio 2010), the usual choice for tanh PINNs."""

    def __init__(self, width: int = 32, depth: int = 3):
        super().__init__()
        layers: list[nn.Module] = []
        d_in = 1
        for _ in range(depth):
            layers += [nn.Linear(d_in, width), nn.Tanh()]
            d_in = width
        layers.append(nn.Linear(d_in, 1))
        self.net = nn.Sequential(*layers)
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class HardBC(nn.Module):
    """f(x) = x + x (1 - x) N(x): meets f(0) = 0 and f(1) = 1 exactly for any network N
    (trial-function form of Lagaris, Likas & Fotiadis 1998, IEEE Trans. Neural Netw. 9, 987)."""

    def __init__(self, inner: nn.Module):
        super().__init__()
        self.inner = inner

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + x * (1.0 - x) * self.inner(x)


def make_model(seed: int, width: int = 32, depth: int = 3, hard_bc: bool = False) -> nn.Module:
    """Same seed gives the same inner network whether or not the boundary conditions are hard."""
    torch.manual_seed(seed)
    model: nn.Module = MLP(width, depth)
    if hard_bc:
        model = HardBC(model)
    return model.to(DTYPE)


def collocation_points(n: int) -> torch.Tensor:
    """n equally spaced points on [0, 1], shape (n, 1)."""
    return torch.linspace(0.0, 1.0, n, dtype=DTYPE).reshape(-1, 1)


def ode_residual(model: nn.Module, x: torch.Tensor, pe) -> torch.Tensor:
    """r(x) = f''(x) - Pe f'(x) by automatic differentiation; keeps the graph for training."""
    x = x.detach().clone().requires_grad_(True)
    f = model(x)
    df = torch.autograd.grad(f, x, grad_outputs=torch.ones_like(f), create_graph=True)[0]
    d2f = torch.autograd.grad(df, x, grad_outputs=torch.ones_like(df), create_graph=True)[0]
    return d2f - pe * df


_XB = torch.tensor([[0.0], [1.0]], dtype=DTYPE)
_FB = torch.tensor([[0.0], [1.0]], dtype=DTYPE)


def boundary_error(model: nn.Module) -> torch.Tensor:
    return model(_XB) - _FB


def physics_loss(model: nn.Module, x_col: torch.Tensor, pe, w_bc: float = 1.0):
    """Returns (total, residual part, boundary part)."""
    r = ode_residual(model, x_col, pe)
    l_res = torch.mean(r ** 2)
    l_bc = torch.mean(boundary_error(model) ** 2)
    return l_res + w_bc * l_bc, l_res, l_bc


def train(model: nn.Module, loss_fn, params=None, adam_steps: int = 5000, lr: float = 1e-3,
          lbfgs_steps: int = 1000, log_every: int = 500) -> dict:
    """Generic trainer. loss_fn() must return (total, part_a, part_b) as tensors.
    params defaults to the model's parameters (the inverse problem adds Pe to them)."""
    params = list(model.parameters()) if params is None else list(params)
    history = []
    t0 = time.perf_counter()

    opt = torch.optim.Adam(params, lr=lr)
    for step in range(adam_steps):
        opt.zero_grad()
        total, a, b = loss_fn()
        total.backward()
        opt.step()
        if step % log_every == 0 or step == adam_steps - 1:
            history.append({"stage": "adam", "step": step, "loss": total.item(),
                            "part_a": a.item(), "part_b": b.item()})

    if lbfgs_steps > 0:
        lbfgs = torch.optim.LBFGS(params, lr=1.0, max_iter=lbfgs_steps, history_size=50,
                                  tolerance_grad=1e-12, tolerance_change=1e-16,
                                  line_search_fn="strong_wolfe")

        def closure():
            lbfgs.zero_grad()
            total, _, _ = loss_fn()
            total.backward()
            return total

        lbfgs.step(closure)
        total, a, b = loss_fn()
        history.append({"stage": "lbfgs", "step": lbfgs_steps, "loss": total.item(),
                        "part_a": a.item(), "part_b": b.item()})

    return {"history": history, "seconds": time.perf_counter() - t0}


def predict(model: nn.Module, x: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        xt = torch.as_tensor(np.asarray(x, dtype=float).reshape(-1, 1), dtype=DTYPE)
        return model(xt).numpy().ravel()


def residual_rms(model: nn.Module, x: np.ndarray, pe: float) -> float:
    xt = torch.as_tensor(np.asarray(x, dtype=float).reshape(-1, 1), dtype=DTYPE)
    r = ode_residual(model, xt, pe)
    return float(torch.sqrt(torch.mean(r.detach() ** 2)))
