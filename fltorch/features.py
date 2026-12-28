"""Networks, input features and envelopes that work on tensors and on jets."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import torch
from torch import Tensor, nn

__all__ = [
    "AffineModel",
    "BoundaryLayerFeatures",
    "BoxEnvelope",
    "FourierFeatures",
    "FourierTimeEmbedding",
    "ModifiedMLP",
    "PairFeatures",
    "RWFLinear",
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


_ACTIVATIONS = {"tanh": nn.Tanh, "silu": nn.SiLU, "gelu": nn.GELU, "mish": nn.Mish, "sin": Sin}

Activation = str | Callable[[], nn.Module] | nn.Module


def mlp(sizes: Sequence[int], activation: Activation = "tanh") -> nn.Sequential:
    """A plain MLP; ``mlp([2, 64, 64, 1])`` has two hidden layers of width 64."""
    if len(sizes) < 2:
        raise ValueError("sizes needs at least an input and an output width")
    layers: list[nn.Module] = []
    for a, b in zip(sizes[:-1], sizes[1:], strict=True):
        layers += [_dense(a, b), _activation(activation)]
    return nn.Sequential(*layers[:-1])


def _activation(name: Activation) -> nn.Module:
    if isinstance(name, str):
        if name not in _ACTIVATIONS:
            raise ValueError(f"unknown activation {name!r}; choose from {sorted(_ACTIVATIONS)}")
        return _ACTIVATIONS[name]()
    if isinstance(name, nn.Module):
        return name
    if callable(name):
        module = name()
        if not isinstance(module, nn.Module):
            raise TypeError(f"activation callable must return an nn.Module, got {type(module)!r}")
        return module
    raise TypeError(
        f"activation must be a name in {sorted(_ACTIVATIONS)}, an nn.Module class/instance, "
        f"or a zero-argument callable; got {name!r}"
    )


def _dense(a: int, b: int) -> nn.Linear:
    linear = nn.Linear(a, b)
    nn.init.xavier_uniform_(linear.weight)
    nn.init.zeros_(linear.bias)
    return linear


class ModifiedMLP(nn.Module):
    """The gated MLP of Wang, Teng and Perdikaris (2021).

    Two encoders ``u`` and ``v`` of the input are mixed into every hidden layer after the first,
    ``h -> (1 - z) u + z v`` with ``z = act(W h + b)``. ``sizes`` is as for :func:`mlp`, with
    hidden layers of equal width.
    """

    def __init__(self, sizes: Sequence[int], activation: Activation = "tanh"):
        super().__init__()
        if len(sizes) < 3 or len(set(sizes[1:-1])) != 1:
            raise ValueError("sizes needs an input, one or more equal hidden widths, and an output")
        d, width = sizes[:2]
        self.activation = _activation(activation)
        self.u, self.v, self.first = _dense(d, width), _dense(d, width), _dense(d, width)
        self.hidden = nn.ModuleList(_dense(width, width) for _ in sizes[2:-1])
        self.out = _dense(width, sizes[-1])

    def forward(self, x):
        h = self.activation(self.first(x))
        if len(self.hidden) > 0:
            u, v = self.activation(self.u(x)), self.activation(self.v(x))
            change = v - u
            for layer in self.hidden:
                h = u + self.activation(layer(h)) * change  # one product instead of two
        return self.out(h)


class RWFLinear(nn.Module):
    """Linear layer with random weight factorisation, ``W = exp(s) V`` (Wang et al., 2022).

    Every output has its own scale, ``s ~ N(mean, std^2)`` at the start, and ``W`` itself starts
    as in :func:`mlp`.
    """

    def __init__(
        self, in_features: int, out_features: int, bias: bool = True, mean: float = 0.5, std: float = 0.1
    ):
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        self.s = nn.Parameter(mean + std * torch.randn(out_features, 1))
        weight = nn.init.xavier_uniform_(torch.empty(out_features, in_features))
        self.V = nn.Parameter(weight * torch.exp(-self.s.detach()))
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None

    @property
    def weight(self) -> Tensor:
        return torch.exp(self.s) * self.V

    def forward(self, x):
        return nn.functional.linear(x, self.weight, self.bias)

    def extra_repr(self) -> str:
        return f"{self.in_features}, {self.out_features}, bias={self.bias is not None}"


class _Constants(nn.Module):
    """Module whose constant buffers are rounded once, to the precision in use.

    A plain buffer is rounded to ``float32`` when it is made, and ``.double()`` does not
    bring the lost digits back: a period or a wall is then off by about ``1e-7``.
    """

    def __init__(self):
        super().__init__()
        self._exact: dict[str, Tensor] = {}

    def _constant(self, name: str, value) -> None:
        raw = torch.as_tensor(value)
        if raw.is_complex():
            raise ValueError(f"{type(self).__name__} expects real values for {name}, got {raw.dtype}")
        exact = torch.as_tensor(value, dtype=torch.float64).detach()
        # Copies: load_state_dict writes into the buffer, and the caller may write into the value.
        self._exact[name] = exact.cpu().clone()
        self.register_buffer(name, exact.to(torch.get_default_dtype(), copy=True))

    def _apply(self, fn, *args, **kwargs):
        # A buffer that was overwritten, for example by load_state_dict, is left alone.
        ours = [
            (name, exact)
            for name, exact in self._exact.items()
            if not (b := self._buffers[name]).is_meta and torch.equal(b, exact.to(b))
        ]
        super()._apply(fn, *args, **kwargs)
        for name, exact in ours:
            self._buffers[name] = exact.to(self._buffers[name], copy=True)
        return self


class FourierTimeEmbedding(_Constants):
    """Replace coordinate ``time_dim`` by ``cos(w_j t), sin(w_j t)``, keep the others.

    With ``w_j = 2 pi j / period`` for ``j = 1..harmonics`` the network is exactly
    ``period``-periodic in time. ``keep_time=True`` also passes ``t`` through, which
    removes that constraint. Output width: ``out_features``.
    """

    def __init__(self, d: int, period: float, harmonics: int, time_dim: int = -1, keep_time=False):
        super().__init__()
        if not -d <= time_dim < d:
            raise IndexError(f"time_dim {time_dim} out of range for d={d}")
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


class PairFeatures(nn.Module):
    """Features of a pair ``(a, b)`` along the last axis: ``a^2 + b^2`` and ``a b``.

    These do not change if ``a`` and ``b`` are swapped or if both change sign.
    ``symmetric=False`` appends ``a - b``, which changes sign in both cases.
    """

    def __init__(self, symmetric: bool = True):
        super().__init__()
        self.symmetric = symmetric
        self.out_features = 2 if symmetric else 3

    def forward(self, x):
        if x.shape[-1] != 2:
            raise ValueError(f"PairFeatures needs pairs along the last axis, got shape {tuple(x.shape)}")
        a, b = x[..., :1], x[..., 1:]
        parts = [torch.square(a) + torch.square(b), a * b]
        return torch.cat(parts if self.symmetric else [*parts, a - b], dim=-1)


class BoundaryLayerFeatures(_Constants):
    """Append ``exp(-(x - lower) / eps)`` and ``exp(-(upper - x) / eps)`` to ``x``.

    Gives the network the length scale ``eps`` of a boundary layer at each face, so it
    does not have to build the steep profile from smooth activations. A scalar bound holds for
    every coordinate; ``out_features`` is then ``None``, since their number is not known.
    """

    def __init__(self, lower, upper, eps: float):
        super().__init__()
        if eps <= 0:
            raise ValueError("eps must be positive")
        self._constant("lower", lower)
        self._constant("upper", upper)
        self.eps = eps
        scalar = self.lower.ndim == 0 or self.upper.ndim == 0
        self.out_features = None if scalar else 3 * max(self.lower.numel(), self.upper.numel())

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
            xi = x[..., i].unsqueeze(-1)
            out = out * ((xi - a) * (b - xi) * (4 / (b - a) ** 2))
        return out


class AffineModel(_Constants):
    """``y_mean + y_scale * net((x - x_mean) / x_scale)``: a network in units of order one.

    Inputs of very different size saturate the activations of a network, and its largest output
    dominates a least-squares loss; no optimiser recovers from the former. Take the constants
    from the physical units of the problem, or from data with :meth:`from_data`.

    Train on :meth:`residual`, in which every output counts the same.
    """

    def __init__(self, net: nn.Module, x_mean, x_scale, y_mean, y_scale):
        super().__init__()
        self.net = net
        for name, value in {
            "x_mean": x_mean,
            "x_scale": x_scale,
            "y_mean": y_mean,
            "y_scale": y_scale,
        }.items():
            self._constant(name, value)
        for scale in (self.x_scale, self.y_scale):
            if not bool((scale != 0).all() and torch.isfinite(scale).all()):
                raise ValueError("scales must be finite and not zero")

    @classmethod
    def from_data(cls, net: nn.Module, x: Tensor, y: Tensor) -> AffineModel:
        """Means and standard deviations over the first axis; constant columns keep their size."""
        if x.is_complex() or y.is_complex():
            raise ValueError(
                "AffineModel expects real inputs and targets; split complex fields into real channels"
            )

        def stats(t: Tensor) -> tuple[Tensor, Tensor]:
            t = t.detach().to(torch.float64)
            scale = t.std(0) if len(t) > 1 else torch.zeros_like(t[0])
            return t.mean(0), torch.where(scale > 0, scale, torch.ones_like(scale))

        model = cls(net, *stats(x), *stats(y))
        for name, exact in model._exact.items():  # the network is left as it is
            target = x if name.startswith("x") else y
            dtype = target.dtype if target.is_floating_point() else torch.get_default_dtype()
            model._buffers[name] = exact.to(device=target.device, dtype=dtype, copy=True)
        return model

    def normalized(self, x):
        """Output of the network before it is brought to physical units."""
        return self.net((x - self.x_mean) / self.x_scale)

    def forward(self, x):
        return self.normalized(x) * self.y_scale + self.y_mean

    def residual(self, x, y):
        """``(self(x) - y) / y_scale``, without rounding in physical units."""
        return self.normalized(x) - (y - self.y_mean) / self.y_scale
