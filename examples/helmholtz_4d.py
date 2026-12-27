r"""Helmholtz equation in four dimensions.

    Lap u + k^2 u = f  on (0, 1)^4,   u = 0 on the boundary,

with exact solution u = prod_i sin(pi x_i). ``--k 0`` gives a Poisson problem.
Compares Levenberg-Marquardt on forward Laplacians with Adam at equal wall-clock time.

    python examples/helmholtz_4d.py --steps 150
"""

from __future__ import annotations

import argparse
import math

import torch
from common import Stopwatch, autograd_derivatives, relative_l2, train_adam

import fltorch as fl

D = 4


def exact(x):
    return torch.sin(math.pi * x).prod(-1, keepdim=True)


def sample(n_interior, n_boundary, device):
    x = torch.rand(n_interior, D, device=device)
    xb = torch.rand(n_boundary, D, device=device)
    face = torch.randint(0, D, (n_boundary, 1), device=device)
    side = torch.randint(0, 2, (n_boundary, 1), device=device).to(xb)
    return x, xb.scatter(1, face, side)


def residuals(net, x, xb, k, derivatives="forward"):
    """PDE and boundary residuals; the PDE is scaled by 1 / (4 pi^2)."""
    c = 4 * math.pi**2

    def closure():
        if derivatives == "forward":
            u, _, lap = fl.forward_laplacian(net, x, grad=False)
        else:
            u, _, lap = autograd_derivatives(net, x, list(range(D)))
        return [(lap + k**2 * u - (k**2 - c) * exact(x)) / c, 3.0 * net(xb)]

    return closure


def run(
    method, *, seconds=None, steps=150, lr=3e-2, width=32, n=2000, nb=800, k=math.pi, seed=0, device="cpu"
):
    """Train with ``method`` in {"lm", "adam-forward", "adam-autograd"}.

    Returns ``(net, history)`` with rows ``(seconds, loss, relative L2 error)``.
    """
    device = torch.device(device)
    torch.manual_seed(seed)
    net = fl.mlp([D, width, width, 1]).to(device)
    test = torch.rand(20000, D, device=device, generator=torch.Generator(device).manual_seed(1))
    history = []

    def log(watch, loss):
        with torch.no_grad():
            history.append((watch.elapsed, loss, relative_l2(net(test), exact(test))))

    if method == "lm":
        opt, watch = fl.LevenbergMarquardt(net), Stopwatch(device)
        for i in range(steps):
            with watch:
                if i % 5 == 0:
                    closure = residuals(net, *sample(n, nb, device), k)
                info = opt.step(closure)
            log(watch, info.loss)
    else:
        mode = method.removeprefix("adam-")
        train_adam(
            net.parameters(),
            lambda: residuals(net, *sample(n, nb, device), k, mode),
            seconds,
            lr,
            device,
            log,
        )
    return net, history


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--steps", type=int, default=150, help="Levenberg-Marquardt steps")
    p.add_argument("--k", type=float, default=math.pi)
    p.add_argument("--lr", type=float, default=3e-2, help="Adam learning rate")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    torch.set_default_dtype(torch.float64)
    _, lm = run("lm", steps=a.steps, k=a.k, seed=a.seed, device=a.device)
    budget = lm[-1][0]
    print(f"{'method':<16}{'time [s]':>10}{'loss':>12}{'rel. L2 error':>16}")
    print(f"{'lm':<16}{budget:>10.1f}{lm[-1][1]:>12.2e}{lm[-1][2]:>16.2e}", flush=True)
    for method in ("adam-forward", "adam-autograd"):
        _, h = run(method, seconds=budget, lr=a.lr, k=a.k, seed=a.seed, device=a.device)
        print(f"{method:<16}{h[-1][0]:>10.1f}{h[-1][1]:>12.2e}{h[-1][2]:>16.2e}", flush=True)


if __name__ == "__main__":
    main()
