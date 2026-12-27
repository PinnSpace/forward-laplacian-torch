r"""Time-dependent Schrodinger equation in a harmonic trap, in one or two dimensions.

    i psi_t = -1/2 Lap psi + 1/2 |x|^2 psi,   psi(x, 0) = displaced ground state.

The exact solution is a coherent state that oscillates without changing shape. The time
axis is split into causal windows; each window starts from the network of the previous one
and takes its initial condition from it. No first-order warm-up is used. Adam gets the same
windows, warm starts, points and wall-clock time per window.

    python examples/schrodinger_oscillator.py --dim 1
"""

from __future__ import annotations

import argparse
import copy
import math

import torch
from common import Stopwatch, autograd_derivatives, relative_l2, train_adam
from torch import nn

import fltorch as fl

L = 5.0  # half-width of the box
SHIFT = (1.0, -0.5)  # initial displacement per dimension


def exact(z):
    """Product of coherent states; ``z = (x_1, ..., x_dim, t)``."""
    t = z[:, -1:]
    log_psi = torch.zeros_like(t).to(torch.complex128 if z.dtype == torch.float64 else torch.complex64)
    for i in range(z.shape[1] - 1):
        x, a = z[:, i : i + 1], SHIFT[i]
        phase = 0.5 * t + a * x * torch.sin(t) - 0.25 * a * a * torch.sin(2 * t)
        log_psi = log_psi - 0.5 * (x - a * torch.cos(t)) ** 2 - 1j * phase
    return math.pi ** (-0.25 * (z.shape[1] - 1)) * torch.exp(log_psi)


class Wavefunction(nn.Module):
    """MLP on rescaled coordinates with output channels ``(Re psi, Im psi)``."""

    def __init__(self, dim, width, t_max):
        super().__init__()
        self.register_buffer("scale", torch.tensor([2 / L] * dim + [2 / t_max]))
        self.net = fl.mlp([dim + 1, width, width, 2])

    def forward(self, z):
        return self.net(z * self.scale)


def sample(window, dim, n, n0, nb, device):
    t0, t1 = window

    def box(m):
        # Denser near the trap centre, where the wavefunction lives.
        x = (2 * torch.rand(m, dim, device=device) - 1) * L
        half = m // 2
        x[:half] = (1.6 * torch.randn(half, dim, device=device)).clamp(-L, L)
        return torch.cat([x, t0 + (t1 - t0) * torch.rand(m, 1, device=device)], 1)

    z, z0, zb = box(n), box(n0), box(nb)
    z0[:, -1] = t0
    face = torch.randint(0, dim, (nb, 1), device=device)
    side = (2 * torch.randint(0, 2, (nb, 1), device=device) - 1).to(zb) * L
    return z, z0, zb.scatter(1, face, side)


def residuals(model, points, previous, derivatives="forward"):
    z, z0, zb = points
    dim = z.shape[1] - 1
    with torch.no_grad():
        start = exact(z0) if previous is None else fl.as_complex(previous(z0))
    potential = 0.5 * (z[:, :-1] ** 2).sum(1, keepdim=True)

    def closure():
        if derivatives == "forward":
            psi, dpsi, lap = fl.forward_laplacian(model, z, dims=range(dim), complex_output=True)
        else:
            f, g, h = autograd_derivatives(model, z, list(range(dim)))
            psi, lap = fl.as_complex(f), fl.as_complex(h)
            dpsi = torch.complex(g[:, :1], g[:, 1:])
        pde = 1j * dpsi[..., -1] + 0.5 * lap - potential * psi
        return [pde, 10 * (fl.as_complex(model(z0)) - start), fl.as_complex(model(zb))]

    return closure


def error(models, windows, dim, device):
    """Relative L2 error over all of space-time."""
    a, b = [], []
    gen = torch.Generator(device).manual_seed(1)
    for model, (t0, t1) in zip(models, windows, strict=False):
        z = torch.rand(8000, dim + 1, device=device, generator=gen)
        z[:, :-1] = (2 * z[:, :-1] - 1) * L
        z[:, -1] = t0 + (t1 - t0) * z[:, -1]
        with torch.no_grad():
            a.append(fl.as_complex(model(z)))
        b.append(exact(z))
    return relative_l2(torch.cat(a), torch.cat(b))


def run(
    method,
    *,
    dim=1,
    windows=6,
    t_max=math.pi,
    steps=60,
    seconds=None,
    lr=3e-2,
    width=None,
    seed=0,
    device="cpu",
):
    """Returns ``(models, windows, history)``; ``seconds`` lists Adam's budget per window.

    History rows are ``(seconds, window, loss, error on that window)``.
    """
    device = torch.device(device)
    torch.manual_seed(seed)
    width = width or (24 if dim == 1 else 32)
    n, n0, nb = (800, 200, 50) if dim == 1 else (2000, 500, 250)
    model = Wavefunction(dim, width, t_max).to(device)
    spans = [(t_max * i / windows, t_max * (i + 1) / windows) for i in range(windows)]
    models, history, offset = [], [], 0.0
    for i, window in enumerate(spans):
        previous = models[-1] if models else None

        def draw(window=window):
            return sample(window, dim, n, n0, nb, device)

        def log(watch, loss, i=i, window=window, offset=offset):
            history.append((offset + watch.elapsed, i, loss, error([model], [window], dim, device)))

        if method == "lm":
            opt, watch = fl.LevenbergMarquardt(model), Stopwatch(device)
            for j in range(steps):
                with watch:
                    if j % 10 == 0:
                        closure = residuals(model, draw(), previous)
                    info = opt.step(closure)
                log(watch, info.loss)
        else:
            mode = method.removeprefix("adam-")
            train_adam(
                model.parameters(),
                lambda draw=draw, previous=previous, mode=mode: residuals(model, draw(), previous, mode),
                seconds[i],
                lr,
                device,
                log,
            )
        offset = history[-1][0]
        models.append(copy.deepcopy(model).requires_grad_(False))
    return models, spans, history


def window_times(history, windows):
    """Training time spent in each window."""
    ends = [max(row[0] for row in history if row[1] == i) for i in range(windows)]
    return [b - a for a, b in zip([0.0] + ends, ends, strict=False)]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dim", type=int, choices=(1, 2), default=1)
    p.add_argument("--windows", type=int, default=6)
    p.add_argument("--steps", type=int, default=60, help="Levenberg-Marquardt steps per window")
    p.add_argument("--lr", type=float, default=3e-2, help="Adam learning rate")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    torch.set_default_dtype(torch.float64)
    common = {"dim": a.dim, "windows": a.windows, "seed": a.seed, "device": a.device}
    models, spans, lm = run("lm", steps=a.steps, **common)
    budget = window_times(lm, a.windows)
    print(f"{'method':<16}{'time [s]':>10}{'rel. L2 error, all windows':>30}")
    print(f"{'lm':<16}{lm[-1][0]:>10.1f}{error(models, spans, a.dim, a.device):>30.2e}", flush=True)
    for method in ("adam-forward", "adam-autograd"):
        models, spans, h = run(method, seconds=budget, lr=a.lr, **common)
        print(f"{method:<16}{h[-1][0]:>10.1f}{error(models, spans, a.dim, a.device):>30.2e}", flush=True)


if __name__ == "__main__":
    main()
