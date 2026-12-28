r"""Forward propagation of ``(f, grad f, L f)`` through a network.

For a second-order operator

.. math:: L f = \tfrac12 \operatorname{tr}(A \nabla^2 f) + b \cdot \nabla f

the chain rule closes on the triple ``(f, grad f, L f)``:

.. math:: L\,\sigma(f) = \sigma'(f)\, L f
          + \tfrac12 \sigma''(f)\, \nabla f^\top A \nabla f .

One forward pass therefore gives the value, the gradient and ``L f`` without
ever forming a Hessian. The Laplacian is the special case ``A = 2 I, b = 0``.

The triple is carried by :class:`Jet`, which implements the
``__torch_function__`` protocol. Ordinary modules (``nn.Linear``, ``nn.Tanh``,
``nn.Sequential``, or your own ``forward``) run on it unchanged. An operation
without a propagation rule raises ``NotImplementedError``; it is never skipped.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor

__all__ = [
    "Derivatives",
    "Jet",
    "as_complex",
    "forward_laplacian",
    "forward_operator",
]


class Derivatives(NamedTuple):
    """Result of a forward pass over ``N`` points, ``m`` outputs, ``d`` inputs."""

    value: Tensor
    """``f``, shape ``(N, m)``."""
    grad: Tensor | None
    """``df_j / dx_i``, shape ``(N, m, d)``, or ``None`` if not requested."""
    lap: Tensor
    """``L f`` (the Laplacian for :func:`forward_laplacian`), shape ``(N, m)``."""


class _Metric:
    """The bilinear form ``Q(f, g) = 1/2 grad f^T A grad g`` on stacked tangents."""

    def __init__(self, index=None, weights: Tensor | None = None, matrix: Tensor | None = None):
        self.index = index  # which tangents enter Q; None means all
        self.weights = weights  # (k,) or (k, N)
        self.matrix = matrix  # (k, k) or (N, k, k)

    def _select(self, t: Tensor) -> Tensor:
        if self.index is None or isinstance(self.index, slice):
            return t if self.index is None else t[self.index]
        return t.index_select(0, _long(self.index, t))

    def _apply(self, t: Tensor) -> Tensor:
        """``1/2 A grad f`` for selected tangents ``t``."""
        if self.matrix is not None:
            eq = "ij,j...->i..." if self.matrix.ndim == 2 else "nij,jn...->in..."
            return torch.einsum(eq, self.matrix.to(t.dtype), t)
        if self.weights is not None:
            w = self.weights
            return w.reshape(w.shape + (1,) * (t.ndim - w.ndim)) * t
        return t

    def __call__(self, s: Tensor, t: Tensor) -> Tensor:
        return (self._select(s) * self._apply(self._select(t))).sum(0)

    def square(self, t: Tensor) -> Tensor:
        t = self._select(t)
        plain = self.matrix is None and self.weights is None and not t.is_complex()
        if plain and t.is_cuda and not torch.is_grad_enabled():
            # Saves the temporary t * t; slower on the CPU. Not for building a graph, since
            # higher derivatives of the norm are wrong where it vanishes.
            return torch.linalg.vector_norm(t, dim=0).square()
        return (t * self._apply(t)).sum(0)

    def add_square_vjp(self, out: Tensor, t: Tensor, c: Tensor) -> None:
        """``out += c * d Q(t, t) / d t`` in place."""
        at, c = self._apply(self._select(t)), 2 * c
        if self.index is None:
            out.addcmul_(at, c)
        elif isinstance(self.index, slice):
            out[self.index].addcmul_(at, c)
        else:
            out.index_add_(0, _long(self.index, out), at * c)

    @property
    def learnable(self) -> bool:
        return any(c is not None and c.requires_grad for c in (self.weights, self.matrix))


class _Elementwise(torch.autograd.Function):
    """``Jet.apply`` with a fused backward pass.

    Only the input is saved, and everything else is recomputed from it, so higher-order
    differentiation and ``torch.func`` reverse mode remain correct. The metric's tensors
    are arguments of their own because ``vmap`` has to see them.
    """

    generate_vmap_rule = True

    @staticmethod
    def forward(x, weights, matrix, index, fn):
        metric = _Metric(index, weights, matrix)
        f, df, d2f = fn(x[0])
        out = x * df
        out[0] = f
        out[-1].addcmul_(d2f, metric.square(x[1:-1]))
        return out

    @staticmethod
    def setup_context(ctx, inputs, output):
        x, weights, matrix, index, fn = inputs
        ctx.save_for_backward(x, weights, matrix)
        ctx.index, ctx.fn = index, fn

    @staticmethod
    def backward(ctx, g):
        x, weights, matrix = ctx.saved_tensors
        metric = _Metric(ctx.index, weights, matrix)
        _, d1, d2, d3 = ctx.fn(x[0], third=True)
        t, g_lap = x[1:-1], g[-1]
        out = g * d1
        out[0] += d2 * (g[1:] * x[1:]).sum(0) + d3 * g_lap * metric.square(t)
        metric.add_square_vjp(out[1:-1], t, d2 * g_lap)
        return out, None, None, None, None


class _Linear(torch.autograd.Function):
    """``F.linear`` on all channels, with the bias added to the value channel only.

    Autograd's own backward of that update makes an extra pass over every channel.
    """

    generate_vmap_rule = True

    @staticmethod
    def forward(x, weight, bias):
        out = F.linear(x, weight)
        out[0] += bias
        return out

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.save_for_backward(*inputs[:2])

    @staticmethod
    def backward(ctx, g):
        x, weight = ctx.saved_tensors
        need_x, need_weight, need_bias = ctx.needs_input_grad
        return (
            g @ weight if need_x else None,
            g.reshape(-1, g.shape[-1]).mT @ x.reshape(-1, x.shape[-1]) if need_weight else None,
            g[0].reshape(-1, g.shape[-1]).sum(0) if need_bias else None,
        )


class Jet:
    """Value, directional derivatives and ``L f``, stacked along a leading axis.

    ``data`` has shape ``(r + 2, *shape)``: ``data[0]`` is the value,
    ``data[1:-1]`` holds ``r`` directional derivatives and ``data[-1]`` is
    ``L f``. Keeping them in one tensor makes a linear layer one matmul.

    Plain tensors combined with a jet are treated as constants in ``x``.
    """

    __slots__ = ("data", "metric")

    def __init__(self, data: Tensor, metric: _Metric):
        self.data = data
        self.metric = metric

    # -- tensor-like surface -------------------------------------------------
    @property
    def value(self) -> Tensor:
        return self.data[0]

    @property
    def tangents(self) -> Tensor:
        return self.data[1:-1]

    @property
    def lap(self) -> Tensor:
        return self.data[-1]

    @property
    def shape(self) -> torch.Size:
        return self.data.shape[1:]

    @property
    def ndim(self) -> int:
        return self.data.ndim - 1

    @property
    def dtype(self) -> torch.dtype:
        return self.data.dtype

    @property
    def device(self) -> torch.device:
        return self.data.device

    def size(self, dim: int | None = None):
        return self.shape if dim is None else self.shape[dim]

    def __repr__(self) -> str:
        return f"Jet(shape={tuple(self.shape)}, directions={self.data.shape[0] - 2})"

    def _new(self, data: Tensor) -> Jet:
        return Jet(data, self.metric)

    # -- propagation rules ---------------------------------------------------
    def apply(self, f: Tensor, df: Tensor, d2f: Tensor) -> Jet:
        """Compose with an elementwise function given ``f, f', f''`` at ``value``."""
        rest = self.data[1:] * df
        lap = torch.addcmul(rest[-1], d2f, self.metric.square(self.tangents))
        return self._new(torch.cat([f.unsqueeze(0), rest[:-1], lap.unsqueeze(0)]))

    def linear(self, weight: Tensor, bias: Tensor | None = None) -> Jet:
        if bias is None:
            return self._new(F.linear(self.data, weight))
        return self._new(_Linear.apply(self.data, weight, bias))

    def __add__(self, other) -> Jet:
        if isinstance(other, Jet):
            return self._new(self.data + other.data)
        value = self.value + other
        if value.ndim > self.ndim:
            raise ValueError(f"constant of shape {tuple(other.shape)} has more axes than {self}")
        rest = self.data[1:].expand(-1, *value.shape)
        return self._new(torch.cat([value.unsqueeze(0), rest.to(value.dtype)]))

    __radd__ = __add__

    def __neg__(self) -> Jet:
        return self._new(-self.data)

    def __sub__(self, other) -> Jet:
        return self + (-other)

    def __rsub__(self, other) -> Jet:
        return (-self) + other

    def __mul__(self, other) -> Jet:
        if not isinstance(other, Jet):
            if isinstance(other, Tensor) and other.ndim > self.ndim:
                raise ValueError(f"constant of shape {tuple(other.shape)} has more axes than {self}")
            return self._new(self.data * other)
        if self.ndim != other.ndim:
            raise ValueError(f"cannot multiply jets of shape {self.shape} and {other.shape}")
        f, g = self.data, other.data
        rest = f[1:] * g[0] + f[0] * g[1:]
        lap = rest[-1] + 2 * self.metric(self.tangents, other.tangents)
        return self._new(torch.cat([(f[0] * g[0]).unsqueeze(0), rest[:-1], lap.unsqueeze(0)]))

    __rmul__ = __mul__

    def __truediv__(self, other) -> Jet:
        return self * (torch.reciprocal(other) if isinstance(other, Jet) else 1 / other)

    def __rtruediv__(self, other) -> Jet:
        return torch.reciprocal(self) * other

    def __pow__(self, p) -> Jet:
        if isinstance(p, (Tensor, Jet)):
            raise NotImplementedError("Jet ** p needs a Python scalar exponent")
        x = self.value
        zero = torch.zeros_like(x)
        d1 = p * x ** (p - 1) if p != 0 else zero
        d2 = p * (p - 1) * x ** (p - 2) if p not in (0, 1) else zero
        return self.apply(x**p, d1, d2)

    def __getitem__(self, key) -> Jet:
        """Feature indexing only: ``jet[:, key]`` or ``jet[..., key]``."""
        ok = isinstance(key, tuple) and len(key) == 2
        ok = ok and (key[0] is Ellipsis or (key[0] == slice(None) and self.ndim == 2))
        if not ok:
            raise NotImplementedError("index a Jet along its last axis, e.g. jet[..., :3]")
        return self._new(self.data[..., key[1]])

    def sum(self, dim: int = -1, keepdim: bool = False) -> Jet:
        """Sum over one feature axis; the first axis, over points, cannot be reduced."""
        dim = dim - self.ndim if dim is not None and dim >= 0 else dim
        if dim is None or not -self.ndim < dim < 0:
            raise NotImplementedError("Jet.sum acts on one feature axis, not on the points")
        return self._new(self.data.sum(dim, keepdim=keepdim))

    def reshape(self, *shape) -> Jet:
        """Reshape the feature axes, e.g. ``x.reshape(-1, particles, 3)``."""
        shape = tuple(shape[0]) if len(shape) == 1 and not isinstance(shape[0], int) else shape
        n = self.shape[0]
        if len(shape) < 2 or shape[0] not in (-1, n):
            raise NotImplementedError("Jet.reshape must keep the first axis, over points")
        return self._new(self.data.reshape(self.data.shape[0], n, *shape[1:]))

    def _last_axis(self, dim: int) -> None:
        if self.ndim < 2 or dim not in (-1, self.ndim - 1):
            raise NotImplementedError("Jet reductions act on the last (feature) axis only")

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        rule = _RULES.get(func)
        if rule is None:
            name = getattr(func, "__name__", str(func))
            raise NotImplementedError(
                f"no forward-Laplacian rule for '{name}'; build it from supported operations "
                "or call Jet.apply(f, df, d2f)"
            )
        return rule(*args, **(kwargs or {}))


# -- elementwise functions: value, first and second derivative, optionally third
def _tanh(x, third=False):
    t = torch.tanh(x)
    d = 1 - t * t
    out = t, d, -2 * t * d
    return (*out, d * (6 * t * t - 2)) if third else out


def _sigmoid(x, third=False):
    s = torch.sigmoid(x)
    d = s * (1 - s)
    out = s, d, d * (1 - 2 * s)
    return (*out, d * (1 - 6 * d)) if third else out


def _times_x(x, h):
    """Derivatives of ``x h(x)`` from those of ``h``."""
    out = x * h[0], h[0] + x * h[1], 2 * h[1] + x * h[2]
    return (*out, 3 * h[2] + x * h[3]) if len(h) == 4 else out


def _silu(x, third=False):
    return _times_x(x, _sigmoid(x, third))


def _gelu(x, third=False):
    pdf = torch.exp(-0.5 * x * x) / math.sqrt(2 * math.pi)
    cdf = 0.5 * torch.erfc(-x / math.sqrt(2))
    out = x * cdf, cdf + x * pdf, pdf * (2 - x * x)
    return (*out, pdf * x * (x * x - 4)) if third else out


def _gelu_tanh(x, third=False):
    c, k = math.sqrt(2 / math.pi), 0.044715
    t = torch.tanh(c * (x + k * x**3))
    s = 1 - t * t
    w1, w2, w3 = c * (1 + 3 * k * x * x), 6 * c * k * x, 6 * c * k
    h = 0.5 * (1 + t), 0.5 * s * w1, 0.5 * s * (w2 - 2 * t * w1 * w1)
    if third:
        h = *h, 0.5 * s * (w3 - 6 * t * w1 * w2 - 2 * (1 - 3 * t * t) * w1**3)
    return _times_x(x, h)


def _sin(x, third=False):
    s, c = torch.sin(x), torch.cos(x)
    return (s, c, -s, -c) if third else (s, c, -s)


def _cos(x, third=False):
    s, c = torch.sin(x), torch.cos(x)
    return (c, -s, -c, s) if third else (c, -s, -c)


def _exp(x, third=False):
    return (torch.exp(x),) * (4 if third else 3)


def _square(x, third=False):
    out = x * x, 2 * x, torch.full_like(x, 2)
    return (*out, torch.zeros_like(x)) if third else out


def _reciprocal(x, third=False):
    r = 1 / x
    out = r, -r * r, 2 * r**3
    return (*out, -6 * r**4) if third else out


def _log(x, third=False):
    r = 1 / x
    out = torch.log(x), r, -r * r
    return (*out, 2 * r**3) if third else out


def _sqrt(x, third=False):
    s = torch.sqrt(x)
    d = 0.5 / s
    out = s, d, -0.5 * d / x
    return (*out, 0.75 * d / (x * x)) if third else out


def _softplus(x, third=False):
    return (torch.nn.functional.softplus(x), *_sigmoid(x, third)[: 3 if third else 2])


def _elementwise(fn: Callable) -> Callable:
    def rule(jet: Jet, inplace: bool = False) -> Jet:
        metric = jet.metric
        if jet.data.is_complex() or metric.learnable:
            return jet.apply(*fn(jet.value))
        return jet._new(_Elementwise.apply(jet.data, metric.weights, metric.matrix, metric.index, fn))

    return rule


def _gelu_rule(jet: Jet, approximate: str = "none") -> Jet:
    return _elementwise(_gelu if approximate == "none" else _gelu_tanh)(jet)


def _cat(jets: Sequence[Jet], dim: int = 0) -> Jet:
    if not all(isinstance(j, Jet) for j in jets):
        raise NotImplementedError("torch.cat cannot mix jets and plain tensors")
    jets[0]._last_axis(dim)
    return jets[0]._new(torch.cat([j.data for j in jets], dim=-1))


def _stack(jets: Sequence[Jet], dim: int = 0) -> Jet:
    if not all(isinstance(j, Jet) for j in jets):
        raise NotImplementedError("torch.stack cannot mix jets and plain tensors")
    if dim not in (-1, jets[0].ndim):
        raise NotImplementedError("torch.stack puts jets along a new last axis, dim=-1")
    return jets[0]._new(torch.stack([j.data for j in jets], dim=-1))


def _softplus_rule(jet: Jet, beta: float = 1, threshold: float = 20) -> Jet:
    if beta != 1:
        return _elementwise(_softplus)(jet * beta) * (1 / beta)
    return _elementwise(_softplus)(jet)


def _linear(jet, weight, bias=None):
    if isinstance(weight, Jet) or isinstance(bias, Jet):
        raise NotImplementedError("linear layers need x-independent weights")
    return jet.linear(weight, bias)


def _mul(a, b):
    return a * b if isinstance(a, Jet) else b * a


def _add(a, b, *, alpha=1):
    return a + b * alpha if isinstance(a, Jet) else (b * alpha) + a


def _sub(a, b, *, alpha=1):
    return a - b * alpha if isinstance(a, Jet) else (-(b * alpha)) + a


def _div(a, b):
    return a / b if isinstance(a, Jet) else b.__rtruediv__(a)


_T = torch.Tensor
_RULES: dict[Callable, Callable] = {
    F.linear: _linear,
    torch.cat: _cat,
    torch.concat: _cat,
    torch.stack: _stack,
    torch.reshape: lambda j, shape: j.reshape(shape),
    torch.sum: lambda j, dim=None, keepdim=False: j.sum(dim, keepdim),
    torch.view_as_complex: lambda j: j._new(torch.view_as_complex(j.data)),
    torch.neg: lambda j: -j,
    torch.pow: lambda j, p: j**p,
    torch.square: _elementwise(_square),
    torch.reciprocal: _elementwise(_reciprocal),
    torch.tanh: _elementwise(_tanh),
    F.tanh: _elementwise(_tanh),
    torch.sigmoid: _elementwise(_sigmoid),
    F.sigmoid: _elementwise(_sigmoid),
    F.silu: _elementwise(_silu),
    F.gelu: _gelu_rule,
    torch.sin: _elementwise(_sin),
    torch.cos: _elementwise(_cos),
    torch.exp: _elementwise(_exp),
    torch.log: _elementwise(_log),
    torch.sqrt: _elementwise(_sqrt),
    F.softplus: _softplus_rule,
}
for _names, _rule in (
    (("mul", "__mul__", "__rmul__", "multiply"), _mul),
    (("add", "__add__", "__radd__"), _add),
    (("sub", "__sub__", "subtract"), _sub),
    (("__rsub__",), lambda a, b: _sub(b, a)),
    (("div", "true_divide", "__truediv__", "__div__"), _div),
    (("__rdiv__", "__rtruediv__"), lambda a, b: _div(b, a)),
):
    for _name in _names:
        for _owner in (torch, _T):
            if hasattr(_owner, _name):
                _RULES[getattr(_owner, _name)] = _rule


# -- public API ---------------------------------------------------------------
def as_complex(out):
    """Read ``2 m`` real channels ``(u1, v1, u2, v2, ...)`` as ``m`` fields ``u + i v``.

    Works on tensors and on jets, so an ansatz can multiply the complex field by
    phases or envelopes before the derivatives are read off.
    """
    data = out.data if isinstance(out, Jet) else out
    if data.shape[-1] % 2:
        raise ValueError(f"need an even number of channels, got {data.shape[-1]}")
    z = torch.view_as_complex(data.reshape(*data.shape[:-1], data.shape[-1] // 2, 2).contiguous())
    return out._new(z) if isinstance(out, Jet) else z


def forward_laplacian(
    model: Callable,
    x: Tensor,
    *,
    dims: Sequence[int] | None = None,
    grad: bool = True,
    complex_output: bool = False,
) -> Derivatives:
    r"""Value, gradient and Laplacian of ``model`` at ``x`` in one forward pass.

    Args:
        model: any callable built from supported operations, usually an ``nn.Module``.
        x: points of shape ``(N, d)``. With extra axes, ``(N, ..., d)``, each entry along them
            is differentiated in its own ``d`` coordinates only and the results have shape
            ``(N, ..., m)`` and ``(N, ..., m, d)``. For a sum over particles or pairs that
            share a network this costs ``d`` directions instead of one per coordinate of the
            whole system.
        dims: coordinates that enter the Laplacian; default all. Leave time out here
            and read :math:`\partial_t f` from ``grad``.
        grad: return the gradient in all ``d`` coordinates. With ``grad=False`` only
            the directions needed for the Laplacian are propagated.
        complex_output: read output channel pairs as ``u + i v``.
    """
    if x.ndim < 2 or not x.is_floating_point():
        raise ValueError(f"x must be a real tensor of shape (N, ..., d), got {tuple(x.shape)} {x.dtype}")
    index = _normalize_dims(dims, x.shape[-1])
    keep = range(x.shape[-1]) if grad else index
    active = None if len(keep) == len(index) else _as_index(index)
    return _propagate(model, x, _basis(x, keep), None, _Metric(active), grad, complex_output)


def forward_operator(
    model: Callable,
    x: Tensor,
    *,
    A: Tensor | None = None,
    sigma: Tensor | None = None,
    drift: Tensor | None = None,
    dims: Sequence[int] | None = None,
    grad: bool = True,
    complex_output: bool = False,
) -> Derivatives:
    r"""Like :func:`forward_laplacian` for :math:`\tfrac12\operatorname{tr}(A\nabla^2 f)+b\cdot\nabla f`.

    Let ``k = len(dims)``. Every coefficient may be constant or given per point.

    Args:
        A: ``(k,)`` / ``(N, k)`` for a diagonal matrix, ``(k, k)`` / ``(N, k, k)`` for a full
            one. A 2-D tensor of shape ``(k, k)`` is always read as a full matrix. ``A``
            may be indefinite; only its symmetric part matters.
        sigma: factor ``(k, r)`` or ``(N, k, r)`` with ``A = sigma sigma^T``, instead of
            ``A``. With ``grad=False`` only ``r`` directions are propagated.
        drift: ``b``, shape ``(k,)`` or ``(N, k)``.
        dims: coordinates the operator acts on; default all.
        grad, complex_output: as in :func:`forward_laplacian`.
    """
    _check_points(x)
    if (A is None) == (sigma is None):
        raise ValueError("pass exactly one of A and sigma")
    n, d = x.shape
    index = _normalize_dims(dims, d)
    k = len(index)
    coeff = A if sigma is None else sigma
    coeff = coeff.to(x)

    lap_seed = None
    if drift is not None:
        if drift.shape not in ((k,), (n, k)):
            raise ValueError(f"drift must have shape ({k},) or ({n}, {k}), got {tuple(drift.shape)}")
        lap_seed = x.new_zeros(n, d).index_copy(1, _long(index, x), drift.to(x).expand(n, k))

    if sigma is not None:
        if coeff.ndim not in (2, 3) or coeff.shape[-2] != k or (coeff.ndim == 3 and coeff.shape[0] != n):
            raise ValueError(f"sigma must have shape ({k}, r) or ({n}, {k}, r)")
        if not grad:
            r = coeff.shape[-1]
            tangents = x.new_zeros(r, n, d).index_copy(
                2, _long(index, x), coeff.movedim(-1, 0).reshape(r, -1, k).expand(r, n, k)
            )
            metric = _Metric(weights=x.new_full((r,), 0.5))
            return _propagate(model, x, tangents, lap_seed, metric, False, complex_output)
        coeff = coeff @ coeff.mT

    if coeff.shape in ((k, k), (n, k, k)):
        form = {"matrix": 0.25 * (coeff + coeff.mT)}
    elif coeff.shape == (k,):
        form = {"weights": 0.5 * coeff}
    elif coeff.shape == (n, k):
        form = {"weights": 0.5 * coeff.mT}
    else:
        raise ValueError(f"A has shape {tuple(coeff.shape)}; expected k={k} or k x k, optionally per point")
    keep = range(d) if grad else index
    active = None if len(keep) == k and list(keep) == index else _as_index(index)
    return _propagate(model, x, _basis(x, keep), lap_seed, _Metric(active, **form), grad, complex_output)


def _propagate(model, x, tangents, lap_seed, metric, grad, complex_output) -> Derivatives:
    lap_seed = torch.zeros_like(x) if lap_seed is None else lap_seed
    out = model(Jet(torch.cat([x.unsqueeze(0), tangents, lap_seed.unsqueeze(0)]), metric))
    if not isinstance(out, Jet):
        raise TypeError(f"model must return a Jet when called on one, got {type(out).__name__}")
    if complex_output:
        out = as_complex(out)
    return Derivatives(out.value, out.tangents.movedim(0, -1) if grad else None, out.lap)


def _check_points(x: Tensor) -> None:
    if x.ndim != 2 or not x.is_floating_point():
        raise ValueError(f"x must be a real tensor of shape (N, d), got {tuple(x.shape)} {x.dtype}")


def _basis(x: Tensor, keep) -> Tensor:
    d = x.shape[-1]
    eye = torch.eye(d, dtype=x.dtype, device=x.device)
    if list(keep) != list(range(d)):
        eye = eye.index_select(0, _long(list(keep), x))
    return eye.reshape(-1, *(1,) * (x.ndim - 1), d).expand(-1, *x.shape)


def _normalize_dims(dims, d: int) -> list[int]:
    index = list(range(d)) if dims is None else [int(i) % d if -d <= i < d else i for i in dims]
    if not index or len(set(index)) != len(index) or not all(0 <= i < d for i in index):
        raise ValueError(f"dims must be distinct coordinates in [0, {d}), got {dims}")
    return index


def _as_index(index: list[int]):
    """A slice when possible, since slicing avoids a copy."""
    if index == list(range(index[0], index[0] + len(index))):
        return slice(index[0], index[0] + len(index))
    return index


def _long(index: list[int], x: Tensor) -> Tensor:
    # Built on the device: a copy from the host stalls the GPU and rules out CUDA graphs.
    if index == list(range(index[0], index[0] + len(index))):
        return torch.arange(index[0], index[0] + len(index), device=x.device)
    return torch.cat([torch.arange(i, i + 1, device=x.device) for i in index])
