"""Networks, input features and envelopes that work on tensors and on jets."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import Tensor, nn

__all__ = [
    "BoundaryLayerFeatures",
    "BoxEnvelope",
    "FourierFeatures",
    "FourierTimeEmbedding",
    "Sin",
    "mlp",
]


class Sin(nn.Module):
    """``sin(omega x)``."""

    def __init__(self, omega: float = 1.0):
        super().__init__()
        self.omega = omega

    def forward(self, x):
        return torch.sin(x if self.omega == 1 else self.omega * x)


_ACTIVATIONS = {"tanh": nn.Tanh, "silu": nn.SiLU, "gelu": nn.GELU, "sin": Sin}


def mlp(sizes: Sequence[int], activation: str = "tanh") -> nn.Sequential:
    """A plain MLP; ``mlp([2, 64, 64, 1])`` has two hidden layers of width 64."""
    if len(sizes) < 2:
        raise ValueError("sizes needs at least an input and an output width")
    if activation not in _ACTIVATIONS:
        raise ValueError(f"unknown activation {activation!r}; choose from {sorted(_ACTIVATIONS)}")
    layers: list[nn.Module] = []
    for a, b in zip(sizes[:-1], sizes[1:], strict=True):
        linear = nn.Linear(a, b)
        nn.init.xavier_uniform_(linear.weight)
        nn.init.zeros_(linear.bias)
        layers += [linear, _ACTIVATIONS[activation]()]
    return nn.Sequential(*layers[:-1])


class _Constants(nn.Module):
    """Module whose constant buffers are rounded once, to the precision in use.

    A plain buffer is rounded to ``float32`` when it is made, and ``.double()`` does not
    bring the lost digits back: a period or a wall is then off by about ``1e-7``.
    """

    def __init__(self):
        super().__init__()
        self._exact: dict[str, Tensor] = {}

    def _constant(self, name: str, value) -> None:
        exact = torch.as_tensor(value, dtype=torch.float64).detach()
        self._exact[name] = exact.cpu()
        self.register_buffer(name, exact.to(torch.get_default_dtype()))

    def _apply(self, fn, *args, **kwargs):
        # A buffer that was overwritten, for example by load_state_dict, is left alone.
        ours = [
            (name, exact)
            for name, exact in self._exact.items()
            if not (b := self._buffers[name]).is_meta and torch.equal(b, exact.to(b))
        ]
        super()._apply(fn, *args, **kwargs)
        for name, exact in ours:
            self._buffers[name] = exact.to(self._buffers[name])
        return self


class FourierTimeEmbedding(_Constants):
    """Replace coordinate ``time_dim`` by ``cos(w_j t), sin(w_j t)``, keep the others.

    With ``w_j = 2 pi j / period`` for ``j = 1..harmonics`` the network is exactly
    ``period``-periodic in time. ``keep_time=True`` also passes ``t`` through, which
    removes that constraint. Output width: ``out_features``.
    """

    def __init__(self, d: int, period: float, harmonics: int, time_dim: int = -1, keep_time=False):
        super().__init__()
        t = time_dim % d
        self.time = slice(t, t + 1)
        self.passthrough = [i for i in range(d) if keep_time or i != t]
        omega = 2 * math.pi / period * torch.arange(1, harmonics + 1, dtype=torch.float64)
        self._constant("omega", omega)
        self.out_features = len(self.passthrough) + 2 * harmonics

    def forward(self, x):
        phase = x[..., self.time] * self.omega
        parts = [torch.cos(phase), torch.sin(phase)]
        if self.passthrough:
            parts.insert(0, x[..., self.passthrough])
        return torch.cat(parts, dim=-1)


class FourierFeatures(nn.Module):
    """Random features ``cos(2 pi x B^T), sin(2 pi x B^T)`` with ``B ~ N(0, scale^2)``."""

    def __init__(self, d: int, features: int, scale: float = 1.0, generator=None):
        super().__init__()
        self.register_buffer("B", 2 * math.pi * scale * torch.randn(features, d, generator=generator))
        self.out_features = 2 * features

    def forward(self, x):
        phase = nn.functional.linear(x, self.B)
        return torch.cat([torch.cos(phase), torch.sin(phase)], dim=-1)


class BoundaryLayerFeatures(_Constants):
    """Append ``exp(-(x - lower) / eps)`` and ``exp(-(upper - x) / eps)`` to ``x``.

    Gives the network the length scale ``eps`` of a boundary layer at each face, so it
    does not have to build the steep profile from smooth activations.
    """

    def __init__(self, lower, upper, eps: float):
        super().__init__()
        if eps <= 0:
            raise ValueError("eps must be positive")
        self._constant("lower", lower)
        self._constant("upper", upper)
        self.eps = eps
        self.out_features = 3 * self.lower.numel()

    def forward(self, x):
        left = torch.exp((x - self.lower) * (-1 / self.eps))
        right = torch.exp((x - self.upper) * (1 / self.eps))
        return torch.cat([x, left, right], dim=-1)


class BoxEnvelope(_Constants):
    """``net(x) * prod_i 4 (x_i - a_i)(b_i - x_i) / (b_i - a_i)^2``.

    Enforces zero Dirichlet values on the box faces exactly. ``dims`` selects the
    constrained coordinates (leave time out).
    """

    def __init__(self, net: nn.Module, lower: Tensor, upper: Tensor, dims: Sequence[int] | None = None):
        super().__init__()
        self.net = net
        self._constant("lower", lower)
        self._constant("upper", upper)
        if self.lower.ndim != 1 or self.lower.shape != self.upper.shape:
            raise ValueError("lower and upper must be 1-D and of equal length")
        self.dims = list(range(self.lower.numel()) if dims is None else dims)
        if len(self.dims) != self.lower.numel():
            raise ValueError("dims must have one entry per bound")

    def forward(self, x):
        out = self.net(x)
        for j, i in enumerate(self.dims):
            a, b = self.lower[j], self.upper[j]
            xi = x[..., i : i + 1]
            out = out * ((xi - a) * (b - xi) * (4 / (b - a) ** 2))
        return out
