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
import string
from collections.abc import Callable, Sequence
from functools import partial
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .features import FourierFeatures, Sin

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


# A QR factorisation of the first weights pays off if it saves this many entries per layer.
QR_MIN_SAVING = {"cpu": 2**18, "cuda": 2**22}

_functorch = torch._C._functorch


def _levels(t: Tensor | None) -> set[int]:
    """The (nested) calls of ``torch.func.vmap`` that batch ``t``."""
    levels = set()
    while t is not None and _functorch.is_functorch_wrapped_tensor(t):
        if _functorch.is_batchedtensor(t):
            levels.add(_functorch.maybe_get_level(t))
        t = _functorch.get_unwrapped(t)
    return levels


def _batched(*tensors: Tensor | None) -> bool:
    """Whether ``vmap`` is at work, that of ``torch.func`` or the one behind ``is_grads_batched=True``."""
    return any(
        t is not None and (bool(_levels(t)) or torch._C._dispatch_keys(t).has("Batched")) for t in tensors
    )


def _writable(out: Tensor, *operands: Tensor | None) -> Tensor:
    """``out``, or a copy batched like the ``operands`` where ``vmap`` could not write them into it."""
    for t in operands:
        if not _levels(t) <= _levels(out):
            out = out + t.new_zeros((), dtype=out.dtype)
    return out


def _addcmul(out: Tensor, a: Tensor, b: Tensor) -> None:
    """``out += a * b`` in place; ``vmap`` has no rule for ``addcmul_`` and would loop."""
    if _batched(out):
        out.add_(a * b)
    else:
        out.addcmul_(a, b)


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
        if self.plain and t.is_cuda and not t.is_complex() and not torch.is_grad_enabled():
            # Saves the temporary t * t; slower on the CPU. Not for building a graph, since
            # higher derivatives of the norm are wrong where it vanishes.
            return torch.linalg.vector_norm(t, dim=0).square()
        return (t * self._apply(t)).sum(0)

    def at(self, points: slice) -> _Metric:
        """The same form for a slice of the points."""
        w, m = self.weights, self.matrix
        w = w[:, points] if w is not None and w.ndim == 2 else w
        return _Metric(self.index, w, m[points] if m is not None and m.ndim == 3 else m)

    def add_square_vjp(self, out: Tensor, t: Tensor, c: Tensor) -> None:
        """``out += c * d Q(t, t) / d t`` in place."""
        at, c = self._apply(self._select(t)), 2 * c
        if self.index is None:
            _addcmul(out, at, c)
        elif isinstance(self.index, slice):
            _addcmul(out[self.index], at, c)
        else:
            out.index_add_(0, _long(self.index, out), at * c)

    @property
    def plain(self) -> bool:
        return self.matrix is None and self.weights is None

    @property
    def learnable(self) -> bool:
        return any(c is not None and c.requires_grad for c in (self.weights, self.matrix))


def _compose(x: Tensor, metric: _Metric, f: Tensor, df: Tensor, d2f: Tensor) -> tuple[Tensor, Tensor]:
    """Channels of an elementwise function applied to a jet ``x``, and ``Q(x, x)``."""
    out, square = x * df, metric.square(x[1:-1])
    out = _writable(out, f, d2f, square)
    out[0] = f
    _addcmul(out[-1], d2f, square)
    return out, square


def _compose_vjp(out: Tensor, x: Tensor, metric: _Metric, g: Tensor, square, d2, d3) -> Tensor:
    """Complete the cotangent of ``x`` in :func:`_compose`, given ``out = g * df``, in place if possible."""
    g_lap = g[-1]
    out = _writable(out, g, x, square, d2, d3, metric.weights, metric.matrix)
    out[0] += d2 * (g[1:] * x[1:]).sum(0) + d3 * g_lap * square
    metric.add_square_vjp(out[1:-1], x[1:-1], d2 * g_lap)
    return out


class _Elementwise(torch.autograd.Function):
    """``Jet.apply`` with a fused backward pass.

    The derivatives of the function are kept for the backward pass, as outputs because
    ``vmap`` has to see them. They are constants there, so a backward pass that is itself
    differentiated computes them again from the input. The metric's tensors are arguments
    of their own for the same reason.
    """

    generate_vmap_rule = True

    @staticmethod
    def forward(x, weights, matrix, index, fn):
        f, d1, d2, d3 = fn(x[0], third=True)
        out, square = _compose(x, _Metric(index, weights, matrix), f, d1, d2)
        return out, square, d1, d2, d3

    @staticmethod
    def setup_context(ctx, inputs, output):
        x, weights, matrix, index, fn = inputs
        ctx.mark_non_differentiable(*output[1:])
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(x, weights, matrix, *output[1:])
        ctx.index, ctx.fn = index, fn

    @staticmethod
    def backward(ctx, g, *_):
        if g is None:
            return None, None, None, None, None
        x, weights, matrix, square, d1, d2, d3 = ctx.saved_tensors
        metric = _Metric(ctx.index, weights, matrix)
        if torch.is_grad_enabled():
            _, d1, d2, d3 = ctx.fn(x[0], third=True)
            square = metric.square(x[1:-1])
        # A few points at a time, so that the temporaries stay in the cache of a CPU and add
        # little to the peak memory of a GPU.
        n = x.shape[1]
        chunks = min(n, x.numel() * x.element_size() // (2**25 if x.is_cuda else 2**21))
        if torch.is_grad_enabled() or x.ndim != 3 or chunks < 2 or _batched(g, *ctx.saved_tensors):
            return _compose_vjp(g * d1, x, metric, g, square, d2, d3), None, None, None, None
        out = torch.empty_like(g)
        for i in range(chunks):
            s = slice(i * n // chunks, (i + 1) * n // chunks)
            part = torch.mul(g[:, s], d1[s], out=out[:, s])
            _compose_vjp(part, x[:, s], metric.at(s), g[:, s], square[s], d2[s], d3[s])
        return out, None, None, None, None


class _Linear(torch.autograd.Function):
    """``F.linear`` on all channels, with the bias added to the value channel only.

    Autograd's own backward of that update makes an extra pass over every channel.
    """

    generate_vmap_rule = True

    @staticmethod
    def forward(x, weight, bias):
        out = _writable(F.linear(x, weight), bias)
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


class _QR(torch.autograd.Function):
    """Reduced ``W^T = Q R`` of a wide ``W``.

    Functions of ``R^T R = W W^T`` alone, such as a Laplacian, have the cotangent ``Q gR``, which
    is exact for every ``W``. Only a function that uses ``Q`` as well needs the general rule and
    ``W`` of full rank; without it the result is ``nan`` instead of silently wrong.
    """

    generate_vmap_rule = True

    @staticmethod
    def forward(W):
        return tuple(torch.linalg.qr(W.mT))

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(*output)

    @staticmethod
    def backward(ctx, gQ, gR):
        Q, R = ctx.saved_tensors
        if gQ is None:
            return None if gR is None else gR.mT @ Q.mT
        M = -Q.mT @ gQ if gR is None else gR @ R.mT - Q.mT @ gQ
        gA = gQ + Q @ (M.triu() + M.triu(1).mT)
        gA = torch.linalg.solve_triangular(R.mT, gA, upper=False, left=False)
        pivots = R.detach().diagonal(dim1=-2, dim2=-1).abs()
        full = pivots.amin(-1) > R.shape[-1] * torch.finfo(R.dtype).eps * pivots.amax(-1)
        return torch.where(full, gA.mT, math.nan)


def _shift_dim(dim: int, ndim: int) -> int:
    """Axis of ``Jet.data`` for the feature axis ``dim`` of a jet with ``ndim`` axes."""
    if not -ndim <= dim < ndim:
        raise IndexError(f"axis {dim} is out of range for a Jet with {ndim} axes")
    if dim % ndim == 0:
        raise NotImplementedError("the first axis of a Jet, over points, must stay as it is")
    return dim % ndim + 1


def _shift_dims(dims, ndim: int) -> tuple[int, ...]:
    """:func:`_shift_dim` for one axis or several; ``None``, for all axes, includes the points."""
    if dims is None:
        raise NotImplementedError("name the feature axes; the first axis of a Jet, over points, must stay")
    dims = (dims,) if isinstance(dims, int) else tuple(dims)
    if len(dims) == 0:  # which torch reads as all axes
        raise NotImplementedError("name at least one feature axis of the Jet")
    return tuple(_shift_dim(d, ndim) for d in dims)


def _require_real(jet: Jet, name: str) -> None:
    if jet.data.is_complex():
        raise NotImplementedError(f"{name} is only supported for real jets; apply as_complex() after it")


def _check_index(key: tuple, ndim: int) -> None:
    """Raise unless indexing a jet with ``key`` leaves the first axis, over points, as it is."""

    def everything(k) -> bool:
        return isinstance(k, slice) and k == slice(None)

    first = key[0]
    if first is not Ellipsis and not everything(first):
        raise NotImplementedError("index the feature axes of a Jet only, e.g. jet[:, 0] or jet[..., :3]")
    used, arrays = 0, []  # axes that the key consumes, and where it has index arrays
    for i, k in enumerate(key):
        if k is None or k is Ellipsis:
            continue
        if isinstance(k, (bool, Jet)):
            raise NotImplementedError("a Jet cannot be indexed with a bool or a Jet")
        if isinstance(k, (int, slice)):
            used += 1
            continue
        k = torch.as_tensor(k)
        used += k.ndim if k.dtype in (torch.bool, torch.uint8) else 1
        arrays.append(i)
    if first is Ellipsis and used >= ndim and not everything(key[1]):
        raise NotImplementedError("the index reaches the first axis of the Jet, over points")
    between = key[arrays[0] : arrays[-1]] if arrays else ()
    if any(k is None or k is Ellipsis or isinstance(k, slice) for k in between):
        raise NotImplementedError("index arrays on separate axes of a Jet would move the axis over points")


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

    @property
    def mT(self) -> Jet:
        return self.transpose(-1, -2)

    def dim(self) -> int:
        return self.ndim

    def size(self, dim: int | None = None):
        return self.shape if dim is None else self.shape[dim]

    def __repr__(self) -> str:
        return f"Jet(shape={tuple(self.shape)}, directions={self.data.shape[0] - 2})"

    def __eq__(self, other):
        raise NotImplementedError("comparisons on a Jet are discontinuous and have no forward-Laplacian rule")

    __ne__ = __eq__
    __hash__ = object.__hash__

    def _new(self, data: Tensor) -> Jet:
        return Jet(data, self.metric)

    def _shifted(self, value: Tensor, constant) -> Jet:
        """The jet with another ``value``, the old one plus or minus ``constant``."""
        if value.ndim > self.ndim:
            raise ValueError(f"constant of shape {tuple(constant.shape)} has more axes than {self}")
        rest = self.data[1:].expand(-1, *value.shape)
        return self._new(torch.cat([value.unsqueeze(0), rest.to(value.dtype)]))

    # -- propagation rules ---------------------------------------------------
    def apply(self, f: Tensor, df: Tensor, d2f: Tensor) -> Jet:
        """Compose with an elementwise function given ``f, f', f''`` at ``value``."""
        rest = self.data[1:] * df
        lap = torch.addcmul(rest[-1], d2f, self.metric.square(self.tangents))
        return self._new(torch.cat([f.unsqueeze(0), rest[:-1], lap.unsqueeze(0)]))

    def linear(self, weight: Tensor, bias: Tensor | None = None) -> Jet:
        if self.ndim < 2:
            raise NotImplementedError("linear layers need a feature axis after the points")
        if bias is None:
            return self._new(F.linear(self.data, weight))
        return self._new(_Linear.apply(self.data, weight, bias))

    def __add__(self, other) -> Jet:
        if not isinstance(other, Jet):
            return self._shifted(self.value + other, other)
        if self.ndim != other.ndim:
            raise ValueError(f"cannot add jets of shape {self.shape} and {other.shape}")
        return self._new(self.data + other.data)

    __radd__ = __add__

    def __neg__(self) -> Jet:
        return self._new(-self.data)

    def __sub__(self, other) -> Jet:
        # A constant is not negated on its own: that wraps around for unsigned integers.
        return self + (-other) if isinstance(other, Jet) else self._shifted(self.value - other, other)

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
        if isinstance(other, Jet):
            return self * torch.reciprocal(other)
        if isinstance(other, Tensor) and other.ndim > self.ndim:
            raise ValueError(f"constant of shape {tuple(other.shape)} has more axes than {self}")
        return self._new(self.data / other)  # 1 / other would be rounded to the precision of other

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

    def __matmul__(self, other) -> Jet:
        return _matmul(self, other)

    def __rmatmul__(self, other) -> Jet:
        return _matmul(other, self)

    # -- shape of the feature axes; the first axis, over points, always stays ------
    def __getitem__(self, key) -> Jet:
        """Index the feature axes: ``jet[:, key, ...]`` or ``jet[..., key]``."""
        key = key if isinstance(key, tuple) else (key,)
        if len(key) == 0:
            return self
        _check_index(key, self.ndim)
        return self._new(self.data[(slice(None), *key)])

    def sum(self, dim: int | Sequence[int] | None = -1, keepdim: bool = False) -> Jet:
        """Sum over feature axes; the first axis, over points, cannot be reduced."""
        return self._new(self.data.sum(_shift_dims(dim, self.ndim), keepdim=keepdim))

    def mean(self, dim: int | Sequence[int] | None = None, keepdim: bool = False) -> Jet:
        """Mean over feature axes."""
        return self._new(self.data.mean(_shift_dims(dim, self.ndim), keepdim=keepdim))

    def reshape(self, *shape) -> Jet:
        """Reshape the feature axes, e.g. ``x.reshape(-1, particles, 3)``."""
        shape = tuple(shape[0]) if len(shape) == 1 and not isinstance(shape[0], int) else shape
        n = self.shape[0]
        if len(shape) < 2 or shape[0] not in (-1, n):
            raise NotImplementedError("Jet.reshape must keep the first axis, over points")
        return self._new(self.data.reshape(self.data.shape[0], n, *shape[1:]))

    view = reshape

    def flatten(self, start_dim: int = 0, end_dim: int = -1) -> Jet:
        return self._new(self.data.flatten(*_shift_dims((start_dim, end_dim), self.ndim)))

    def unflatten(self, dim: int, sizes: Sequence[int]) -> Jet:
        return self._new(self.data.unflatten(_shift_dim(dim, self.ndim), sizes))

    def unsqueeze(self, dim: int) -> Jet:
        return self._new(self.data.unsqueeze(_shift_dim(dim, self.ndim + 1)))

    def squeeze(self, dim: int | Sequence[int] | None = None) -> Jet:
        """Remove feature axes of size one. Without ``dim`` a single point is ambiguous and raises."""
        if dim is None:
            dim = [i for i, size in enumerate(self.shape) if size == 1]
            if not dim:
                return self
        return self._new(self.data.squeeze(_shift_dims(dim, self.ndim)))

    def transpose(self, dim0: int, dim1: int) -> Jet:
        return self._new(self.data.transpose(*_shift_dims((dim0, dim1), self.ndim)))

    def permute(self, *dims) -> Jet:
        dims = tuple(dims[0]) if len(dims) == 1 and not isinstance(dims[0], int) else dims
        if len(dims) != self.ndim or dims[0] not in (0, -self.ndim):
            raise NotImplementedError("Jet.permute must name every axis and keep the first, over points")
        return self._new(self.data.permute(0, 1, *(_shift_dim(d, self.ndim) for d in dims[1:])))

    def movedim(self, source, destination) -> Jet:
        n = self.ndim
        return self._new(self.data.movedim(_shift_dims(source, n), _shift_dims(destination, n)))

    def split(self, split_size, dim: int = 0) -> tuple[Jet, ...]:
        return tuple(map(self._new, self.data.split(split_size, _shift_dim(dim, self.ndim))))

    def chunk(self, chunks: int, dim: int = 0) -> tuple[Jet, ...]:
        return tuple(map(self._new, self.data.chunk(chunks, _shift_dim(dim, self.ndim))))

    def unbind(self, dim: int = 0) -> tuple[Jet, ...]:
        return tuple(map(self._new, self.data.unbind(_shift_dim(dim, self.ndim))))

    def roll(self, shifts, dims=None) -> Jet:
        dims = _shift_dims(dims, self.ndim)
        return self._new(self.data.roll((shifts,) if isinstance(shifts, int) else tuple(shifts), dims))

    def index_select(self, dim: int, index: Tensor) -> Jet:
        return self._new(self.data.index_select(_shift_dim(dim, self.ndim), index))

    def contiguous(self) -> Jet:
        return self._new(self.data.contiguous())

    def clone(self) -> Jet:
        return self._new(self.data.clone())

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
    if x.is_complex():
        raise NotImplementedError("gelu is only supported for real jets")
    y = x.clamp(-40, 40)  # the density is zero beyond, where powers of x may overflow
    pdf = torch.exp(-0.5 * y * y) / math.sqrt(2 * math.pi)
    cdf = 0.5 * torch.erfc(-x / math.sqrt(2))
    out = x * cdf, cdf + y * pdf, pdf * (2 - y * y)
    return (*out, pdf * y * (y * y - 4)) if third else out


def _gelu_tanh(x, third=False):
    if x.is_complex():
        raise NotImplementedError("gelu is only supported for real jets")
    c, k = math.sqrt(2 / math.pi), 0.044715
    y = x.clamp(-40, 40)  # tanh is one to rounding beyond, where powers of x may overflow
    t = torch.tanh(c * (y + k * y**3))
    s = 1 - t * t
    w1, w2, w3 = c * (1 + 3 * k * y * y), 6 * c * k * y, 6 * c * k
    h = 0.5 * (1 + t), 0.5 * s * w1, 0.5 * s * (w2 - 2 * t * w1 * w1)
    if third:
        h = *h, 0.5 * s * (w3 - 6 * t * w1 * w2 - 2 * (1 - 3 * t * t) * w1**3)
    return (x * h[0], *_times_x(y, h)[1:])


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


def _softplus(x, third=False, beta=1, threshold=20):
    if x.is_complex():
        raise NotImplementedError("softplus is only supported for real jets")
    y = x * beta
    s = _sigmoid(y, third)[: 3 if third else 2]
    linear = y > threshold  # as in PyTorch, where softplus is x itself from here on
    out = F.softplus(x, beta, threshold), s[0].masked_fill(linear, 1)
    return (*out, *((beta**i * d).masked_fill(linear, 0) for i, d in enumerate(s[1:], 1)))


def _mish(x, third=False):
    if x.is_complex():
        raise NotImplementedError("mish is only supported for real jets")
    # f is 0 and x to rounding, and its derivatives constant, long before these bounds. They only
    # keep an infinite x from meeting a zero.
    x = x.clamp(min=-1000)
    s = torch.sigmoid(x)
    t = torch.tanh(F.softplus(x))
    p, a = s * (1 - s), 1 - t * t
    h = t, a * s, a * (p - 2 * t * s * s)
    if third:
        h = *h, a * (p * (1 - 2 * s) - 6 * t * s * p + (6 * t * t - 2) * s**3)
    return (x * t, *_times_x(x.clamp(max=1000), h)[1:])


def _gauss(x):
    """``x`` and ``2 exp(-x^2) / sqrt(pi)``, with ``x`` bounded to where the latter is not zero."""
    x = x.clamp(-40, 40)
    return x, 2 / math.sqrt(math.pi) * torch.exp(-x * x)


def _erf(x, third=False):
    if x.is_complex():
        raise NotImplementedError("erf is only supported for real jets")
    y, p = _gauss(x)
    out = torch.erf(x), p, -2 * y * p
    return (*out, (4 * y * y - 2) * p) if third else out


def _erfc(x, third=False):
    if x.is_complex():
        raise NotImplementedError("erfc is only supported for real jets")
    y, p = _gauss(x)
    out = torch.erfc(x), -p, 2 * y * p
    return (*out, (2 - 4 * y * y) * p) if third else out


def _unit(x):
    """``a = 1 / sqrt(1 + x^2)`` and ``x a``, where ``x^2`` may overflow."""
    if x.is_complex():
        a = 1 / torch.sqrt(1 + x * x)
        return a, x * a
    top = torch.finfo(x.dtype).max
    x = x.clamp(-top, top)
    r = torch.hypot(torch.ones_like(x), x)
    return 1 / r, x / r


def _atan(x, third=False):
    a, u = _unit(x)
    out = torch.atan(x), a * a, -2 * u * a**3
    return (*out, 2 * (3 * u * u - a * a) * a**4) if third else out


def _asinh(x, third=False):
    a, u = _unit(x)
    out = torch.asinh(x), a, -u * a * a
    return (*out, (3 * u * u - 1) * a**3) if third else out


def _sinh(x, third=False):
    s, c = torch.sinh(x), torch.cosh(x)
    return (s, c, s, c) if third else (s, c, s)


def _cosh(x, third=False):
    s, c = torch.sinh(x), torch.cosh(x)
    return (c, s, c, s) if third else (c, s, c)


def _log1p(x, third=False):
    r = 1 / (1 + x)
    out = torch.log1p(x), r, -r * r
    return (*out, 2 * r**3) if third else out


def _expm1(x, third=False):
    return (torch.expm1(x), *_exp(x, third)[1:])


def _rsqrt(x, third=False):
    r, q = torch.rsqrt(x), 1 / x
    out = r, -0.5 * r * q, 0.75 * r * q * q
    return (*out, -1.875 * r * q**3) if third else out


def _elementwise(fn: Callable) -> Callable:
    def compose(jet: Jet) -> Jet:
        metric = jet.metric
        if jet.data.is_complex() or metric.learnable:
            return jet.apply(*fn(jet.value))
        if not (torch.is_grad_enabled() and jet.data.requires_grad):
            return jet._new(_compose(jet.data, metric, *fn(jet.value))[0])
        return jet._new(_Elementwise.apply(jet.data, metric.weights, metric.matrix, metric.index, fn)[0])

    def rule(jet: Jet, inplace: bool = False) -> Jet:
        out = compose(jet)
        if not inplace:
            return out
        jet.data = out.data  # the jet changes, but no tensor that autograd or LinearTape may hold
        return jet

    return rule


def _gelu_rule(jet: Jet, approximate: str = "none") -> Jet:
    return _elementwise(_gelu if approximate == "none" else _gelu_tanh)(jet)


def _cat(jets: Sequence[Jet], dim: int = 0) -> Jet:
    if not all(isinstance(j, Jet) for j in jets):
        raise NotImplementedError("torch.cat cannot mix jets and plain tensors")
    return jets[0]._new(torch.cat([j.data for j in jets], dim=_shift_dim(dim, jets[0].ndim)))


def _stack(jets: Sequence[Jet], dim: int = 0) -> Jet:
    if not all(isinstance(j, Jet) for j in jets):
        raise NotImplementedError("torch.stack cannot mix jets and plain tensors")
    return jets[0]._new(torch.stack([j.data for j in jets], dim=_shift_dim(dim, jets[0].ndim + 1)))


def _softplus_rule(jet: Jet, beta: float = 1, threshold: float = 20) -> Jet:
    return _elementwise(partial(_softplus, beta=beta, threshold=threshold))(jet)


def _linear(jet, weight, bias=None):
    if isinstance(weight, Jet) or isinstance(bias, Jet):
        raise NotImplementedError("linear layers need x-independent weights")
    if (isinstance(weight, Tensor) and weight.is_complex()) or (
        isinstance(bias, Tensor) and bias.is_complex()
    ):
        raise NotImplementedError(
            "linear and convolution layers need real weights; represent complex fields with real channels"
        )
    return jet.linear(weight, bias)


# -- padding, pooling and convolutions ------------------------------------------
def _packed(jet: Jet, fn: Callable) -> Tensor:
    """``jet.data`` after ``fn``, a linear map for each point, with the channels as more points."""
    channels, n = jet.data.shape[:2]
    return fn(jet.data.flatten(0, 1)).unflatten(0, (channels, n))


def _pad(jet: Jet, pad: Sequence[int], mode: str = "constant", value: float | None = None) -> Jet:
    if len(pad) // 2 >= jet.ndim:
        raise NotImplementedError("F.pad reaches the first axis of the Jet, over points")
    if mode != "constant":
        return jet._new(_packed(jet, lambda x: F.pad(x, pad, mode)))
    if not value:
        return jet._new(F.pad(jet.data, pad))
    return jet._new(torch.cat([F.pad(jet.data[:1], pad, value=value), F.pad(jet.data[1:], pad)]))


def _pool(fn: Callable, axes: int) -> Callable:
    def rule(jet: Jet, *args, **kwargs) -> Jet:
        if jet.ndim <= axes:
            raise NotImplementedError(
                f"pooling over {axes} axes includes the first axis of {jet}, over points"
            )
        return jet._new(_packed(jet, lambda x: fn(x, *args, **kwargs)))

    return rule


def _conv(fn: Callable, axes: int) -> Callable:
    def rule(jet, weight, bias=None, *args, **kwargs) -> Jet:
        if isinstance(weight, Jet) or isinstance(bias, Jet):
            raise NotImplementedError("convolutions need x-independent weights")
        if (isinstance(weight, Tensor) and weight.is_complex()) or (
            isinstance(bias, Tensor) and bias.is_complex()
        ):
            raise NotImplementedError(
                "linear and convolution layers need real weights; represent complex fields with real channels"
            )
        if jet.ndim != axes + 2:
            raise NotImplementedError(
                f"a convolution over {axes} axes needs (points, channels, ...), got {jet}"
            )
        out = _packed(jet, lambda x: fn(x, weight, None, *args, **kwargs))
        if bias is not None:
            out = torch.cat([out[:1] + bias.view(-1, *(1,) * axes), out[1:]])
        return jet._new(out)

    return rule


# -- normalization ---------------------------------------------------------------
def _normalized_dims(jet: Jet, normalized_shape: Sequence[int]) -> tuple[int, ...]:
    shape = tuple(normalized_shape)
    if len(shape) >= jet.ndim:
        raise NotImplementedError("normalization over the first axis of a Jet mixes the points")
    if tuple(jet.shape[jet.ndim - len(shape) :]) != shape:
        raise ValueError(f"expected trailing axes {shape}, got {jet}")
    return tuple(range(-len(shape), 0))


def _normalize(u: Jet, dims: tuple[int, ...], weight, bias, eps: float) -> Jet:
    """``weight * u / sqrt(mean(u^2) + eps) + bias``."""
    out = u * _elementwise(_rsqrt)(_elementwise(_square)(u).mean(dims, keepdim=True) + eps)
    out = out if weight is None else out * weight
    return out if bias is None else out + bias


def _layer_norm(jet, normalized_shape, weight=None, bias=None, eps=1e-5, cudnn_enable=True) -> Jet:
    _require_real(jet, "LayerNorm")
    if any(isinstance(t, Tensor) and t.is_complex() for t in (weight, bias)):
        raise NotImplementedError("LayerNorm is only supported for real parameters")
    dims = _normalized_dims(jet, normalized_shape)
    centered = jet._new(jet.data - jet.data.mean(dims, keepdim=True))
    return _normalize(centered, dims, weight, bias, eps)


def _rms_norm(jet, normalized_shape, weight=None, eps=None) -> Jet:
    _require_real(jet, "RMSNorm")
    if isinstance(weight, Tensor) and weight.is_complex():
        raise NotImplementedError("RMSNorm is only supported for real parameters")
    dims = _normalized_dims(jet, normalized_shape)
    return _normalize(jet, dims, weight, None, torch.finfo(jet.dtype).eps if eps is None else eps)


def _batch_norm(
    jet, running_mean, running_var, weight=None, bias=None, training=False, momentum=0.1, eps=1e-5
) -> Jet:
    _require_real(jet, "BatchNorm")
    if any(isinstance(t, Tensor) and t.is_complex() for t in (running_mean, running_var, weight, bias)):
        raise NotImplementedError("BatchNorm is only supported for real parameters")
    if training or running_mean is None or running_var is None:
        raise NotImplementedError("batch normalization mixes the points; use eval() with running statistics")
    if jet.ndim < 2:
        raise NotImplementedError("batch normalization needs an axis over channels after the points")
    scale = torch.rsqrt(running_var + eps)
    scale = scale if weight is None else scale * weight
    shift = -running_mean * scale
    shift = shift if bias is None else shift + bias
    shape = (-1, *(1,) * (jet.ndim - 2))
    return jet * scale.view(shape) + shift.view(shape)


# -- log-sum-exp and softmax -------------------------------------------------------
def _safe_softmax(x: Tensor, dims: tuple[int, ...]) -> tuple[Tensor, Tensor, Tensor]:
    """Softmax ``p``, zero wherever ``x`` is ``-inf``; that mask; and ``x`` without all-masked groups.

    ``torch.softmax`` is ``nan`` for a group of nothing but ``-inf``, and so are its derivatives.
    """
    masked = x == -math.inf
    safe = x.masked_fill(masked.all(dims, keepdim=True), 0)
    if len(dims) == 1:
        p = torch.softmax(safe, dims[0])
    else:
        # Shifted first, so that p does not carry the rounding errors of large logits.
        shifted = safe - safe.detach().amax(dims, keepdim=True)
        p = torch.exp(shifted - torch.logsumexp(shifted, dims, keepdim=True))
    return p.masked_fill(masked, 0), masked, safe


def _softmax_terms(jet: Jet, p: Tensor, dims: tuple[int, ...]) -> tuple[Tensor, Tensor, Tensor]:
    """Derivative channels of ``s = logsumexp(x)`` and of ``x - s``, and ``Q(x - s, x - s)``.

    Centered, so that nothing is lost where the derivatives of the logits are large but similar.
    """
    mean = (p * jet.data[1:]).sum(dims, keepdim=True)
    centered = jet.data[1:] - mean
    square = jet.metric.square(centered[:-1])
    spread = (p * square).sum(dims, keepdim=True)
    ds = torch.cat([mean[:-1], mean[-1:] + spread])
    return ds, torch.cat([centered[:-1], centered[-1:] - spread]), square


def _from_end(dim, ndim: int) -> tuple[int, ...]:
    """Feature axes counted from the last one, which is the same for a jet and its data."""
    return tuple(d - 1 - ndim for d in _shift_dims(dim, ndim))


def _logsumexp(jet: Jet, dim, keepdim: bool = False) -> Jet:
    _require_real(jet, "logsumexp")
    dims = _from_end(dim, jet.ndim)
    p, masked, safe = _safe_softmax(jet.value, dims)
    value = torch.logsumexp(safe, dims, keepdim=True).masked_fill(masked.all(dims, keepdim=True), -math.inf)
    out = torch.cat([value.unsqueeze(0), _softmax_terms(jet, p, dims)[0]])
    return jet._new(out if keepdim else out.squeeze(dims))


def _softmax(jet: Jet, dim: int | None = None, dtype: torch.dtype | None = None) -> Jet:
    """A group of nothing but ``-inf`` gives zeros instead of ``nan``."""
    _require_real(jet, "softmax")
    dims = _from_end(dim, jet.ndim)
    jet = jet if dtype is None else jet._new(jet.data.to(dtype))
    p = _safe_softmax(jet.value, dims)[0]
    _, rest, square = _softmax_terms(jet, p, dims)
    return jet._new(torch.cat([p.unsqueeze(0), p * rest[:-1], (p * (rest[-1] + square)).unsqueeze(0)]))


def _log_softmax(jet: Jet, dim: int | None = None, dtype: torch.dtype | None = None) -> Jet:
    _require_real(jet, "log_softmax")
    dims = _from_end(dim, jet.ndim)
    jet = jet if dtype is None else jet._new(jet.data.to(dtype))
    p, masked, safe = _safe_softmax(jet.value, dims)
    value = F.log_softmax(safe, dims[0]).masked_fill(masked, -math.inf)
    return jet._new(torch.cat([value.unsqueeze(0), _softmax_terms(jet, p, dims)[1]]))


# -- products ------------------------------------------------------------------------
def _matmul(a, b) -> Jet:
    if isinstance(a, Jet) and isinstance(b, Jet):
        if a.ndim != b.ndim or a.ndim < 3 or a.shape[0] != b.shape[0]:
            raise NotImplementedError(
                f"a product of jets needs matrices (points, ..., rows, columns), got {a} and {b}"
            )
        f, g, metric = a.data, b.data, a.metric
        rest = f[1:] @ g[0] + f[0] @ g[1:]
        # The sum over directions is part of one matrix product, with them next to the inner axis.
        s = metric._select(a.tangents).movedim(0, -2).flatten(-2)
        t = metric._apply(metric._select(b.tangents)).movedim(0, -3).flatten(-3, -2)
        lap = rest[-1] + 2 * (s @ t)
        return a._new(torch.cat([(f[0] @ g[0]).unsqueeze(0), rest[:-1], lap.unsqueeze(0)]))
    jet, constant = (a, b) if isinstance(a, Jet) else (b, a)
    if constant.ndim > jet.ndim:
        raise ValueError(f"constant of shape {tuple(constant.shape)} has more axes than {jet}")
    if jet.ndim < (2 if jet is a else 3):
        raise NotImplementedError(f"the matrix product sums over the first axis of {jet}, over points")
    return jet._new(jet.data @ constant if jet is a else constant @ jet.data)


def _bmm(a, b) -> Jet:
    if a.ndim != 3 or b.ndim != 3 or a.shape[0] != b.shape[0]:
        raise ValueError("torch.bmm needs two batches of matrices with the same number of points")
    return _matmul(a, b)


def _einsum(equation: str, *operands) -> Jet:
    """Up to two jets, whose first axis must be the first one of the result as well."""
    if not isinstance(equation, str):
        raise NotImplementedError("torch.einsum on a Jet requires string equation syntax")
    inputs, arrow, output = equation.replace(" ", "").partition("->")
    terms = inputs.split(",")
    if len(terms) != len(operands):
        raise ValueError(f"einsum equation {equation!r} does not fit {len(operands)} operands")
    free = iter(c for c in string.ascii_letters if c not in equation)
    # Letters for the axes behind an ellipsis, which are aligned at the last one.
    hidden = [
        x.ndim - len(t.replace("...", "")) if "..." in t else 0 for t, x in zip(terms, operands, strict=True)
    ]
    rest = "".join(next(free) for _ in range(max(0, *hidden)))
    if not arrow:
        letters = sorted(set(inputs) - set(",."))
        output = "..." * ("..." in inputs) + "".join(c for c in letters if inputs.count(c) == 1)
    terms = [t.replace("...", rest[len(rest) - k :]) for t, k in zip(terms, hidden, strict=True)]
    output = output.replace("...", rest)

    jets = [i for i, x in enumerate(operands) if isinstance(x, Jet)]
    points = {terms[i][:1] for i in jets}
    if len(jets) > 2:
        raise NotImplementedError("torch.einsum takes at most two jets; multiply the others in a second step")
    if points != {output[:1]} or any(terms[i].count(output[0]) > 1 for i in jets):
        raise NotImplementedError(
            f"einsum {equation!r} must keep the first axis of a Jet, over points, first"
        )
    channel = next(free)

    def contract(values: dict[int, Tensor], along: Sequence[int], keep: str = channel) -> Tensor:
        """The product with ``values`` for the jets; those in ``along`` have an axis over channels."""
        eq = ",".join(channel + t if i in along else t for i, t in enumerate(terms))
        return torch.einsum(f"{eq}->{keep}{output}", *(values.get(i, x) for i, x in enumerate(operands)))

    jet = operands[jets[0]]
    if len(jets) == 1:
        return jet._new(contract({jets[0]: jet.data}, jets))
    i, j = jets
    f, g, metric = operands[i].data, operands[j].data, jet.metric
    value = contract({i: f[0], j: g[0]}, (), "")
    rest = contract({i: f[1:], j: g[0]}, (i,)) + contract({i: f[0], j: g[1:]}, (j,))
    s, t = metric._select(f[1:-1]), metric._apply(metric._select(g[1:-1]))
    lap = rest[-1] + 2 * contract({i: s, j: t}, jets, "")
    return jet._new(torch.cat([value.unsqueeze(0), rest[:-1], lap.unsqueeze(0)]))


def _attention(
    query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False
) -> Jet:
    if any(
        isinstance(t, (Jet, Tensor)) and (t.data if isinstance(t, Jet) else t).is_complex()
        for t in (query, key, value)
    ):
        raise NotImplementedError("scaled_dot_product_attention is only supported for real jets")
    if dropout_p != 0:
        raise NotImplementedError("attention with dropout is random; use dropout_p=0")
    if enable_gqa:
        raise NotImplementedError("grouped-query attention has no forward-Laplacian rule")
    if attn_mask is not None and is_causal:
        raise ValueError("pass either attn_mask or is_causal=True, not both")
    scale = 1 / math.sqrt(query.shape[-1]) if scale is None else scale
    scores = (query @ key.transpose(-1, -2)) * scale
    if is_causal:
        attn_mask = torch.ones(scores.shape[-2:], dtype=torch.bool, device=scores.device).tril()
    if attn_mask is not None:
        if not isinstance(attn_mask, Jet) and attn_mask.dtype == torch.bool:
            zero = torch.zeros(attn_mask.shape, dtype=scores.dtype, device=scores.device)
            attn_mask = zero.masked_fill(~attn_mask, -math.inf)
        scores = scores + attn_mask
    # As in PyTorch, a token that may not attend to any other gets zeros.
    weights = _softmax(scores, -1) if isinstance(scores, Jet) else _safe_softmax(scores, (-1,))[0]
    return weights @ value


def _mul(a, b):
    return a * b if isinstance(a, Jet) else b * a


def _add(a, b, *, alpha=1):
    if isinstance(b, Jet):
        return b * alpha + a
    return a._shifted(torch.add(a.value, b, alpha=alpha), b)


def _sub(a, b, *, alpha=1):
    if isinstance(b, Jet):
        return -(b * alpha) + a
    return a._shifted(torch.sub(a.value, b, alpha=alpha), b)


def _div(a, b):
    return a / b if isinstance(a, Jet) else b.__rtruediv__(a)


def _method(name: str) -> Callable:
    return lambda jet, *args, **kwargs: getattr(jet, name)(*args, **kwargs)


_T = torch.Tensor
_RULES: dict[Callable, Callable] = {
    F.linear: _linear,
    torch.cat: _cat,
    torch.concat: _cat,
    torch.stack: _stack,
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
    F.mish: _elementwise(_mish),
    torch.erf: _elementwise(_erf),
    torch.special.erf: _elementwise(_erf),
    torch.erfc: _elementwise(_erfc),
    torch.special.erfc: _elementwise(_erfc),
    torch.atan: _elementwise(_atan),
    torch.arctan: _elementwise(_atan),
    torch.sinh: _elementwise(_sinh),
    torch.cosh: _elementwise(_cosh),
    torch.asinh: _elementwise(_asinh),
    torch.arcsinh: _elementwise(_asinh),
    torch.log1p: _elementwise(_log1p),
    torch.special.log1p: _elementwise(_log1p),
    torch.expm1: _elementwise(_expm1),
    torch.special.expm1: _elementwise(_expm1),
    torch.rsqrt: _elementwise(_rsqrt),
    F.pad: _pad,
    F.conv1d: _conv(F.conv1d, 1),
    F.conv2d: _conv(F.conv2d, 2),
    F.conv3d: _conv(F.conv3d, 3),
    F.avg_pool1d: _pool(F.avg_pool1d, 1),
    F.avg_pool2d: _pool(F.avg_pool2d, 2),
    F.avg_pool3d: _pool(F.avg_pool3d, 3),
    F.adaptive_avg_pool1d: _pool(F.adaptive_avg_pool1d, 1),
    F.adaptive_avg_pool2d: _pool(F.adaptive_avg_pool2d, 2),
    F.adaptive_avg_pool3d: _pool(F.adaptive_avg_pool3d, 3),
    F.layer_norm: _layer_norm,
    F.batch_norm: _batch_norm,
    torch.logsumexp: _logsumexp,
    torch.special.logsumexp: _logsumexp,
    torch.softmax: _softmax,
    torch.special.softmax: _softmax,
    F.softmax: lambda j, dim=None, _stacklevel=3, dtype=None: _softmax(j, dim, dtype),
    torch.log_softmax: _log_softmax,
    torch.special.log_softmax: _log_softmax,
    F.log_softmax: lambda j, dim=None, _stacklevel=3, dtype=None: _log_softmax(j, dim, dtype),
    torch.matmul: _matmul,
    _T.matmul: _matmul,
    _T.__matmul__: _matmul,
    _T.__rmatmul__: lambda a, b: _matmul(b, a),
    torch.bmm: _bmm,
    _T.bmm: _bmm,
    torch.einsum: _einsum,
    F.scaled_dot_product_attention: _attention,
}
if hasattr(F, "rms_norm"):  # torch >= 2.4
    _RULES[F.rms_norm] = _rms_norm
for _name in (
    "mean",
    "reshape",
    "view",
    "flatten",
    "unflatten",
    "unsqueeze",
    "squeeze",
    "transpose",
    "permute",
    "movedim",
    "split",
    "chunk",
    "unbind",
    "roll",
    "index_select",
    "contiguous",
    "clone",
):
    for _owner in (torch, _T):
        if hasattr(_owner, _name):
            _RULES[getattr(_owner, _name)] = _method(_name)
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
    if isinstance(out, Jet) and out.ndim < 2:
        raise ValueError("as_complex on a Jet needs a feature axis after the points")
    data = out.data if isinstance(out, Jet) else out
    if data.is_complex():
        raise ValueError("input to as_complex is already complex")
    if data.shape[-1] % 2:
        raise ValueError(f"need an even number of channels, got {data.shape[-1]}")
    z = torch.view_as_complex(data.reshape(*data.shape[:-1], data.shape[-1] // 2, 2).contiguous())
    return out._new(z) if isinstance(out, Jet) else z


_ACTIVATION_RULES = {nn.Tanh: _tanh, nn.Sigmoid: _sigmoid, nn.SiLU: _silu, nn.Mish: _mish, Sin: _sin}


def _mlp_rules(model):
    """Check the entire MLP before bypassing any module calls. First linear already checked."""
    rules = []
    for i, layer in enumerate(model):
        if i == 0:
            continue
        if not _is_plain(layer):
            return None
        if i % 2 == 0:
            if type(layer) is not nn.Linear:
                return None
            continue
        fn = _ACTIVATION_RULES.get(type(layer))
        if type(layer) is nn.GELU:
            fn = {"none": _gelu, "tanh": _gelu_tanh}.get(layer.approximate)
        if fn is None or (fn is _sin and layer.omega != 1):
            return None
        rules.append(fn)
    return rules


def _readout(last, f, lap, derivatives, complex_output):
    """Apply the output layer and propagate one gradient row per output back to x."""
    value = F.linear(f, last.weight, last.bias)
    lap = F.linear(lap, last.weight)
    # Keep all returned channels connected to the final bias so that differentiating
    # the Laplacian alone still gives a zero bias gradient instead of an unused input.
    if derivatives:
        g = last.weight
        for df, W in reversed(derivatives):
            g = (df.unsqueeze(-2) * g) @ W
        data = _jet(value, g.movedim(-1, 0), lap)
    else:
        data = torch.stack((value, lap))
    if complex_output:
        data = as_complex(data)
    return Derivatives(data[0], data[1:-1].movedim(0, -1) if derivatives else None, data[-1])


# Minimum number of tangent entries in the ordinary calculation to justify extra operations.
_PAIR_MIN = {"cpu": 2**19, "cuda": 2**24}
_DIRECTION_MIN = {"cpu": 2**17, "cuda": 2**22}


def _short_mlp(model, x, index, grad, complex_output):
    """Contract first-layer derivatives before expanding the gradient over coordinates."""
    first, last = model[0], model[-1]
    if type(last) is not nn.Linear or last.out_features > first.in_features:
        return None
    if len(model) == 5:
        # The pair expansion costs N*H^2 entries. Reserve it for a wider second layer.
        middle = model[2]
        h = first.out_features
        if (
            x.ndim != 2
            or type(middle) is not nn.Linear
            or h > min(64, len(index))
            or middle.out_features < 2 * h
            or x.shape[0] < middle.out_features
            or x.shape[0] * h * middle.out_features < _PAIR_MIN.get(x.device.type, 2**24)
            or (grad and last.out_features > h // 2)
            or torch.is_autocast_enabled()
        ):
            return None
    rules = _mlp_rules(model)
    if rules is None:
        return None
    W = first.weight
    f, df, d2f = rules[0](F.linear(x, W, first.bias))
    derivatives = [(df, W)] if grad else []
    B = _columns(W, index)
    if len(model) == 3:
        lap = d2f * B.square().sum(1)
    else:
        # For a row v of the second weight, ||(v * df) B||^2 is the inner
        # product of df outer df with (v outer v) * (B B^T), one GEMM for all rows.
        V = middle.weight
        gram = B @ B.mT
        pairs = (V.unsqueeze(1) * V.unsqueeze(2) * gram).flatten(1)
        square = F.linear((df.unsqueeze(1) * df.unsqueeze(2)).flatten(1), pairs)
        f, slope, curvature = rules[1](F.linear(f, V, middle.bias))
        lap = slope * F.linear(d2f * gram.diagonal(), V) + curvature * square
        if grad:
            derivatives.append((slope, V))
    return _readout(last, f, lap, derivatives, complex_output)


def _few_directions(model, x, index, complex_output, sigma=None, drift=None):
    """Forward in the operator directions, reverse for the full spatial gradient."""
    n, d = x.shape
    r = len(index) if sigma is None else sigma.shape[-1]
    if r > len(index) or x.dtype not in (torch.float32, torch.float64) or torch.is_autocast_enabled():
        return None
    first = _first_layer(model, nn.Linear)
    if first is None or len(model) < 3 or len(model) % 2 == 0:
        return None
    last = model[-1]
    if (
        type(last) is not nn.Linear
        or 4 * (r + last.out_features) > d
        or r + last.out_features > first.out_features
        or n * d * first.out_features < _DIRECTION_MIN.get(x.device.type, 2**22)
    ):
        return None
    rules = _mlp_rules(model)
    if rules is None:
        return None
    # Seed once for constant coefficients, or once per point for batched sigma.
    # Scaling by sqrt(1/2) absorbs the diffusion coefficient into the squared norm.
    B = _columns(first.weight, index)
    t = B.mT if sigma is None else F.linear(sigma.mT * math.sqrt(0.5), B)
    lap = None if drift is None else F.linear(drift[1], B)
    derivatives = []
    f = x
    for i, rule in enumerate(rules):
        layer = model[2 * i]
        W = layer.weight
        f, df, d2f = rule(F.linear(f, W, layer.bias))
        if i:
            t = F.linear(t, W)
            lap = F.linear(lap, W)
        curvature = d2f * t.square().sum(-2)
        lap = curvature if lap is None else df * lap + curvature
        if i + 1 < len(rules):
            t = t * df.unsqueeze(1)
        derivatives.append((df, W))
    return _readout(last, f, lap, derivatives, complex_output)


def forward_laplacian(
    model: Callable,
    x: Tensor,
    *,
    dims: Sequence[int] | None = None,
    grad: bool = True,
    complex_output: bool = False,
    fused: bool = False,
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
        fused: use specialized CUDA kernels for float32 sequential tanh MLPs
            with biases, all coordinates and first-order backward only. Requires NVRTC.

    If ``model`` is an ``nn.Sequential`` whose first layer is an ``nn.Linear`` with fewer outputs
    than there are coordinates, large batches propagate one direction per output instead. The
    results are the same. Parameter gradients of a loss that contains ``grad`` then need first
    weights of full rank and are ``nan`` otherwise; for the value and Laplacian alone, only
    second-order gradients do. Pass ``lambda x: model(x)`` to avoid this.
    """
    if x.ndim < 2 or not x.is_floating_point():
        raise ValueError(f"x must be a real tensor of shape (N, ..., d), got {tuple(x.shape)} {x.dtype}")
    index = _normalize_dims(dims, x.shape[-1])
    if fused:
        from ._fused import tanh_mlp

        if len(index) != x.shape[-1]:
            raise ValueError("fused=True requires the Laplacian over all coordinates")
        data = tanh_mlp(model, x, grad)
        if complex_output:
            data = as_complex(data)
        return Derivatives(data[0], data[1:-1].movedim(0, -1) if grad else None, data[-1])
    keep = range(x.shape[-1]) if grad else index
    active = None if len(keep) == len(index) else _as_index(index)
    first = _first_layer(model, nn.Linear)
    if first and len(model) in (3, 5) and x.dtype in (torch.float32, torch.float64):
        result = _short_mlp(model, x, index, grad, complex_output)
        if result is not None:
            return result
    if first and active is not None and x.ndim == 2:
        result = _few_directions(model, x, index, complex_output)
        if result is not None:
            return result
    if first and x.ndim == 2 and (not grad or active is None):
        # The gradient lies in the row space of the first weight matrix. If that matrix is wide,
        # derivatives along an orthonormal basis of this space, the columns of Q, are enough.
        W = _columns(first.weight, keep)
        H, k = W.shape
        saving = x.shape[0] * (k - H) * H
        wide = H < k and saving >= QR_MIN_SAVING.get(x.device.type, 2**22)
        if wide and W.dtype in (torch.float32, torch.float64):
            z = F.linear(x, first.weight, first.bias)
            Q, R = _QR.apply(W)
            out = _run(model, _jet(z, R.unsqueeze(1)), _Metric(), complex_output, skip=1)
            g = out.tangents.movedim(0, -1) @ Q.mT.to(out.dtype) if grad else None
            return Derivatives(out.value, g, out.lap)
    return _propagate(model, x, keep, _Metric(active), grad, complex_output)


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
            ``A``. With ``grad=False`` only ``r`` directions are propagated. For large
            plain MLPs with few outputs and small ``r``, ``grad=True`` can also use
            these directions and compute the full gradient by the reverse chain rule.
        drift: ``b``, shape ``(k,)`` or ``(N, k)``.
        dims: coordinates the operator acts on; default all.
        grad, complex_output: as in :func:`forward_laplacian`.
    """
    _check_points(x)
    if (A is None) == (sigma is None):
        raise ValueError("pass exactly one of A and sigma")
    if any(c is not None and c.is_complex() for c in (A, sigma, drift)):
        raise ValueError("forward_operator expects real coefficients A, sigma, and drift")
    n, d = x.shape
    index = _normalize_dims(dims, d)
    k = len(index)
    coeff = A if sigma is None else sigma
    coeff = coeff.to(x)

    if drift is not None:
        if drift.shape not in ((k,), (n, k)):
            raise ValueError(f"drift must have shape ({k},) or ({n}, {k}), got {tuple(drift.shape)}")
        drift = index, drift.to(x)

    if sigma is not None:
        if coeff.ndim not in (2, 3) or coeff.shape[-2] != k or (coeff.ndim == 3 and coeff.shape[0] != n):
            raise ValueError(f"sigma must have shape ({k}, r) or ({n}, {k}, r)")
        if not grad:
            # With the factor 1/2 inside the directions the form Q is a plain sum of squares.
            points = 1 if coeff.ndim == 2 else n
            along = (coeff * math.sqrt(0.5)).movedim(-1, 0).reshape(coeff.shape[-1], points, k)
            return _propagate(model, x, index, _Metric(), False, complex_output, along, drift)
        result = _few_directions(model, x, index, complex_output, coeff, drift)
        if result is not None:
            return result
        coeff = coeff @ coeff.mT

    if coeff.shape in ((k, k), (n, k, k)):
        form = {"matrix": 0.25 * coeff + 0.25 * coeff.mT}
    elif coeff.shape == (k,):
        form = {"weights": 0.5 * coeff}
    elif coeff.shape == (n, k):
        form = {"weights": 0.5 * coeff.mT}
    else:
        raise ValueError(f"A has shape {tuple(coeff.shape)}; expected k={k} or k x k, optionally per point")
    keep = range(d) if grad else index
    active = None if len(keep) == k and list(keep) == index else _as_index(index)
    return _propagate(model, x, keep, _Metric(active, **form), grad, complex_output, drift=drift)


def _propagate(model, x, keep, metric, grad, complex_output, along=None, drift=None) -> Derivatives:
    """Run ``model`` on the jet of ``x``.

    Args:
        keep: coordinates to differentiate in.
        along: directions ``(r, 1 or N, len(keep))`` in these coordinates; default the axes.
        drift: coordinates and components of a first-order term.
    """
    skip = 1
    if first := _first_layer(model, nn.Linear):
        z = F.linear(x, first.weight, first.bias)
        W = first.weight
        h = W.shape[0]
        # For a constant form M, differentiate in z = Wx+b with form W M W^T.
        # This also handles a partial Laplacian when the full gradient is needed.
        dense = metric.matrix is not None and metric.matrix.ndim == 2
        partial = metric.plain and metric.index is not None and x.device.type == "cpu"
        if (
            (dense or partial)
            and x.ndim == 2
            and len(keep) >= 2 * h
            and x.shape[0] * (len(keep) - h) * h >= QR_MIN_SAVING.get(x.device.type, 2**22)
            and z.dtype == W.dtype
            and W.dtype in (torch.float32, torch.float64)
        ):
            if isinstance(metric.index, slice):
                B = W[:, metric.index]
            else:
                B = _columns(W, keep if metric.index is None else metric.index)
            form = (B @ metric.matrix if dense else B) @ B.mT
            lap = None if drift is None else F.linear(drift[1], _columns(W, drift[0]))
            basis = torch.eye(h, device=x.device, dtype=x.dtype).unsqueeze(1)
            out = _run(model, _jet(z, basis, lap), _Metric(matrix=form), complex_output, skip=1)
            g = out.tangents.movedim(0, -1) @ W.to(out.dtype) if grad else None
            return Derivatives(out.value, g, out.lap)
        jet = _jet(z, *_seed(x, first.weight, keep, along, drift))
    elif drift is None and metric.plain and (first := _first_layer(model, FourierFeatures)):
        phase = F.linear(x, first.B)
        c, s = torch.cos(phase), torch.sin(phase)
        t, _ = _seed(x, first.B, keep, along, None)
        square = metric.square(t)
        jet = _jet(
            torch.cat([c, s], -1), torch.cat([-s * t, c * t], -1), torch.cat([-c * square, -s * square], -1)
        )
    else:
        skip = 0
        jet = _jet(x, *_seed(x, None, keep, along, drift))
    out = _run(model, jet, metric, complex_output, skip)
    return Derivatives(out.value, out.tangents.movedim(0, -1) if grad else None, out.lap)


def _seed(x: Tensor, W: Tensor | None, keep, along, drift) -> tuple[Tensor, Tensor | None]:
    """Directional derivatives and ``L`` of ``W x``, or of ``x``, up to broadcasting over points."""

    def push(v: Tensor, index) -> Tensor:
        """Image of vectors with components ``v`` along the coordinates ``index``."""
        if W is not None:
            return F.linear(v, _columns(W, index))
        d = x.shape[-1]
        if index == list(range(d)):
            return v
        return x.new_zeros(*v.shape[:-1], d).index_copy(-1, _long(index, x), v)

    keep = list(keep)
    if along is None:
        basis = torch.eye(x.shape[-1], dtype=x.dtype, device=x.device) if W is None else W
        tangents = _columns(basis, keep).mT.reshape(-1, *(1,) * (x.ndim - 1), basis.shape[0])
    else:
        tangents = push(along, keep)
    return tangents, None if drift is None else push(drift[1], drift[0])


def _jet(value: Tensor, tangents: Tensor, lap: Tensor | None = None) -> Tensor:
    lap = torch.zeros_like(value) if lap is None else lap.expand_as(value)
    return torch.cat([value.unsqueeze(0), tangents.expand(-1, *value.shape), lap.unsqueeze(0)])


def _first_layer(model, kind: type):
    """The first layer of a plain ``nn.Sequential`` if it is exactly a ``kind``.

    Its jet can then be written down instead of propagated. Hooks, such as those of
    ``LinearTape``, have to see the layer being called, and so does a ``forward`` of its own.
    """
    if type(model) is not nn.Sequential or len(model) == 0 or not _is_plain(model):
        return None
    first = next(iter(model))
    return first if type(first) is kind and _is_plain(first) else None


def _is_plain(m: nn.Module) -> bool:
    """Whether calling ``m`` runs the ``forward`` of its class and nothing else."""
    hooks = ("forward_hooks", "forward_pre_hooks", "backward_hooks", "backward_pre_hooks")
    return "forward" not in m.__dict__ and not any(
        getattr(m, f"_{name}", None) or getattr(nn.modules.module, f"_global_{name}", None) for name in hooks
    )


def _run(model, data: Tensor, metric: _Metric, complex_output: bool, skip: int) -> Jet:
    """Apply ``model``, without its first ``skip`` layers, to a jet."""
    out = Jet(data, metric)
    for layer in list(model)[skip:] if skip else [model]:
        out = layer(out)
    if not isinstance(out, Jet):
        raise TypeError(f"model must return a Jet when called on one, got {type(out).__name__}")
    return as_complex(out) if complex_output else out


def _check_points(x: Tensor) -> None:
    if x.ndim != 2 or not x.is_floating_point():
        raise ValueError(f"x must be a real tensor of shape (N, d), got {tuple(x.shape)} {x.dtype}")


def _columns(W: Tensor, index) -> Tensor:
    index = list(index)
    return W if index == list(range(W.shape[1])) else W.index_select(1, _long(index, W))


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
