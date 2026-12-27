"""Shared pieces of the examples: a stopwatch, an Adam loop and autograd derivatives."""

from __future__ import annotations

import math
import time
from collections.abc import Callable

import torch
from torch import Tensor


class Stopwatch:
    """Accumulates training time; evaluation runs outside the ``with`` block."""

    def __init__(self, device: torch.device):
        self.device, self.elapsed = device, 0.0

    def __enter__(self):
        self._sync()
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self._sync()
        self.elapsed += time.perf_counter() - self._start

    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize()


def autograd_derivatives(net: Callable, x: Tensor, dims: list[int]) -> tuple[Tensor, Tensor, Tensor]:
    """Value, gradient and Laplacian over ``dims`` by nested ``torch.autograd.grad``."""
    x = x.detach().requires_grad_(True)
    y = net(x)
    grads, laps = [], []
    for j in range(y.shape[1]):
        g = torch.autograd.grad(y[:, j].sum(), x, create_graph=True)[0]
        grads.append(g)
        laps.append(sum(torch.autograd.grad(g[:, i].sum(), x, create_graph=True)[0][:, i] for i in dims))
    return y, torch.stack(grads, 1), torch.stack(laps, 1)


def mean_square(blocks) -> Tensor:
    """The least-squares objective used by ``LevenbergMarquardt``, for first-order optimisers."""
    return sum((b.abs() ** 2).sum() / b.shape[0] for b in blocks)


def train_adam(
    params,
    make_residuals: Callable[[], Callable],
    seconds: float,
    lr: float,
    device,
    log: Callable,
    every=25,
) -> int:
    """Adam for a wall-clock budget, with cosine decay from ``lr`` to ``lr / 100``.

    ``make_residuals()`` draws a fresh batch; ``log(watch, loss)`` runs off the clock.
    """
    params = list(params)
    opt = torch.optim.Adam(params, lr=lr)
    watch, step = Stopwatch(device), 0
    while watch.elapsed < seconds:
        with watch:
            for _ in range(every):
                loss = mean_square(make_residuals()())
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            step += every
        done = min(watch.elapsed / seconds, 1.0)
        for group in opt.param_groups:
            group["lr"] = lr * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * done)))
        log(watch, loss.item())
    return step


def relative_l2(a: Tensor, b: Tensor) -> float:
    return ((a - b).abs().square().sum() / b.abs().square().sum()).sqrt().item()
