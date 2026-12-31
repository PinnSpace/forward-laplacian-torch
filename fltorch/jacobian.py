r"""Per-point Jacobians ``J[n, p] = d r_n / d theta_p`` of a residual vector.

For a network applied independently to each point, ``d r_n / d W`` of a linear
layer is an outer product of the layer's input and the residual's cotangent at
that layer's output. One backward pass per residual component therefore gives all
``N`` rows at once, instead of ``N`` backward passes. Components are batched.

A convolution is a linear layer applied to every patch of its input. The scale and bias of a
normalization layer, and the scales of :class:`~fltorch.RWFLinear`, enter entry by entry; their
rows are products of cotangents with a normalized or a linear output.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Iterable, Iterator, Sequence
from typing import Any, NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .features import RWFLinear
from .laplacian import Jet

__all__ = [
    "CotangentCache",
    "LinearTape",
    "StructureError",
    "TapeOperator",
    "autograd_jacobian",
    "check_jacobian",
    "stack_residuals",
]


MAX_EXTRA = 64  # parameters outside the layers of LinearTape, such as unknown PDE coefficients
EXTRA_BATCH = 16  # columns per batched differentiation of J^T v
MAX_BATCH = 8  # residual components per backward pass; its memory grows with their number


class StructureError(RuntimeError):
    """The residual does not have the per-point structure the layerwise Jacobian needs."""


def _as_rows(r: Tensor) -> Tensor:
    """Real ``(N, K)`` view of a residual block of shape ``(N, ...)``."""
    if r.ndim == 0:
        raise ValueError("residuals must keep a leading axis over points; got a scalar")
    if r.is_complex():  # the backward pass of view_as_real cannot take slices at an odd offset
        r = torch.stack([r.real, r.imag], dim=-1)
    return r.reshape(r.shape[0], r.shape[1:].numel())


def _promoted_dtype(rows: Sequence[Tensor]) -> torch.dtype:
    """The precision that holds all ``rows``."""
    dtype = rows[0].dtype
    for r in rows[1:]:
        dtype = torch.promote_types(dtype, r.dtype)
    return dtype


def stack_residuals(blocks: Iterable[Tensor]) -> Tensor:
    """Concatenate residual blocks into one real vector, row-major within each block."""
    return torch.cat([_as_rows(r).reshape(-1) for r in blocks])


class _Factor(NamedTuple):
    """How parameters enter one layer call.

    ``delta`` holds cotangents, shape ``(columns, channels, N, ...)`` with the axes of the layer's
    output, and ``map`` gives them the shape ``(columns, channels, N, ..., outputs)``. The derivative
    with respect to ``weight`` is then a sum of products ``map(delta) x^T``, and the one with respect
    to ``bias`` is the sum of the first channel. Every factor has a ``weight`` and ``x``, or neither.
    """

    weight: nn.Parameter | None
    bias: nn.Parameter | None
    x: Tensor | None
    """Input, shape ``(channels, N, ..., inputs)``, where ``inputs`` may stand for several axes."""
    map: Callable[[Tensor], Tensor]


class _Record(NamedTuple):
    """One call of a layer while the tape was active."""

    shape: tuple[int, ...]
    """Of the input, ``(channels, N, ...)``."""
    regular: bool
    """Whether the axis over points is not one of those that the layer itself acts on."""
    out: Tensor
    version: int
    """Of ``out`` after the call, to notice a later change in place."""
    is_jet: bool
    factors: list[_Factor]

    def check_rows(self, n: int) -> None:
        """Raise unless the call has a point for each of ``n`` rows."""
        if not self.regular or self.shape[1] != n:
            raise StructureError(
                f"a block of {n} residual rows depends on a layer call with input {self.shape}; "
                "rows must match points one to one"
            )


def _over_points(delta: Tensor, axes: int = 1) -> Tensor:
    """Sum over all axes but columns, points and the last ``axes``, which become one."""
    columns, _, n = delta.shape[:3]
    outputs = delta.shape[-axes:].numel()
    return delta.transpose(1, 2).reshape(columns, n, -1, outputs).sum(2).unsqueeze(1)


def _linear_factors(m: nn.Linear, x: Tensor, weight, bias) -> list[_Factor]:
    if weight is None:
        return [_Factor(None, bias, None, lambda delta: _over_points(delta[:, :1]))]
    return [_Factor(weight, bias, x, lambda delta: delta)]


def _rwf_factors(m: RWFLinear, x: Tensor, V, bias, s) -> list[_Factor]:
    """``W = exp(s) V``, so ``d r / d V = exp(s) d r / d W`` and ``d r / d s_o = delta_o . (W x)_o``."""
    out, scale = [], torch.exp(m.s)[:, 0]
    if V is not None:
        out.append(_Factor(V, None, x, lambda delta: delta * scale))
    if s is not None:
        z = F.linear(x, m.weight)
        out.append(_Factor(None, s, None, lambda delta: _over_points(delta * z)))
    if bias is not None:
        out.append(_Factor(None, bias, None, lambda delta: _over_points(delta[:, :1])))
    return out


def _norm_factors(m: nn.Module, x: Tensor | Jet, weight, bias) -> list[_Factor]:
    axes, out = len(m.normalized_shape), []
    if weight is not None:  # computed again without it, because it may be zero
        rule = F.layer_norm if isinstance(m, nn.LayerNorm) else F.rms_norm
        h = rule(x, m.normalized_shape, eps=m.eps)
        h = h.data if isinstance(h, Jet) else h
        out.append(_Factor(None, weight, None, lambda delta: _over_points(delta * h, axes)))
    if bias is not None:
        out.append(_Factor(None, bias, None, lambda delta: _over_points(delta[:, :1], axes)))
    return out


def _conv_factors(m: nn.Module, x: Tensor, weight, bias) -> list[_Factor]:
    axes = len(m.kernel_size)

    def last(delta: Tensor) -> Tensor:
        return delta.movedim(3, -1)

    if weight is None:
        return [_Factor(None, bias, None, lambda delta: _over_points(last(delta[:, :1])))]
    # All patches, as a view of the padded input: (channels, N, *positions, inputs, *kernel_size).
    mode = "constant" if m.padding_mode == "zeros" else m.padding_mode
    patches = F.pad(x.flatten(0, 1), m._reversed_padding_repeated_twice, mode=mode)
    for i, (size, stride, dilation) in enumerate(zip(m.kernel_size, m.stride, m.dilation, strict=True)):
        patches = patches.unfold(2 + i, dilation * (size - 1) + 1, stride)[..., ::dilation]
    patches = patches.movedim(1, 1 + axes).unflatten(0, x.shape[:2])
    if m.groups == 1:
        return [_Factor(weight, bias, patches, last)]

    def grouped(delta: Tensor) -> Tensor:
        """``d r / d weight`` itself, which is smaller than its factors if there are many groups."""
        columns, _, n = delta.shape[:3]
        # (N * groups, columns * outputs, terms) times (N * groups, terms, inputs)
        a = last(delta).movedim(2, 0).unflatten(-1, (m.groups, -1)).movedim((-2, -1), (1, 3))
        a = a.reshape(n * m.groups, columns * (m.out_channels // m.groups), -1)
        b = patches.movedim(1, 0).unflatten(2 + axes, (m.groups, -1)).movedim(2 + axes, 1)
        b = b.reshape(n * m.groups, -1, weight[0].numel())
        J = torch.bmm(a, b).view(n, m.groups, columns, -1)
        return J.permute(2, 0, 1, 3).reshape(columns, 1, n, -1)

    out = [_Factor(None, weight, None, grouped)]
    if bias is not None:
        out.append(_Factor(None, bias, None, lambda delta: _over_points(last(delta[:, :1]))))
    return out


# For each kind of layer: its parameters, axes that the layer needs besides the one over points,
# and the function that finds the factors.
_LAYERS: list[tuple[Any, tuple[str, ...], Callable[[Any], int], Callable]] = [
    (nn.Linear, ("weight", "bias"), lambda m: 1, _linear_factors),
    (RWFLinear, ("V", "bias", "s"), lambda m: 1, _rwf_factors),
    (nn.LayerNorm, ("weight", "bias"), lambda m: len(m.normalized_shape), _norm_factors),
    ((nn.Conv1d, nn.Conv2d, nn.Conv3d), ("weight", "bias"), lambda m: 1 + len(m.kernel_size), _conv_factors),
]
if hasattr(nn, "RMSNorm"):  # torch >= 2.4
    _LAYERS.append((nn.RMSNorm, ("weight", "bias"), lambda m: len(m.normalized_shape), _norm_factors))


class LinearTape:
    """Records inputs and outputs of every trainable layer of a known kind while active.

    These are ``nn.Linear``, :class:`~fltorch.RWFLinear`, ``nn.LayerNorm``, ``nn.RMSNorm`` and
    ``nn.Conv1d`` to ``nn.Conv3d``. Parameters of theirs that a layer computes its weight from, such as
    those of ``weight_norm``, count as parameters outside the layers. Usage::

        with LinearTape(model, params) as tape:
            blocks = residuals()
        J = tape.jacobian(blocks)
    """

    def __init__(self, model: nn.Module, params: Sequence[nn.Parameter]):
        self.params = list(params)
        if any(p.is_complex() for p in self.params):
            raise ValueError(
                "parameters must be real; represent complex fields with real channels and complex_output=True"
            )
        self.offsets, total = {}, 0
        for p in self.params:
            self.offsets[id(p)] = total
            total += p.numel()
        self.num_params = total
        self.layers = [m for m in model.modules() if any(p is not None for p in self._trained(m))]
        covered = {id(p) for m in self.layers for p in self._trained(m)}
        self.uncovered = [p for p in self.params if id(p) not in covered]
        self._handles: list = []
        self._records: list[_Record] = []

    def _trained(self, m: nn.Module) -> list[nn.Parameter | None]:
        """The parameters that the factors of ``m`` are found for, ``None`` where not trained."""
        names = next((names for kind, names, *_ in _LAYERS if isinstance(m, kind)), ())
        # Not getattr, which would compute a parametrized weight anew.
        found = (m._parameters.get(name) for name in names)
        return [p if p is not None and id(p) in self.offsets else None for p in found]

    def __enter__(self) -> LinearTape:
        if self._handles:
            raise RuntimeError("LinearTape is already active")
        self._records.clear()
        self._handles = [m.register_forward_hook(self._hook, with_kwargs=True) for m in self.layers]
        return self

    def __exit__(self, *exc) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []
        if exc[0] is not None:
            self.clear()

    def clear(self) -> None:
        """Drop the recorded calls and the graph they keep alive."""
        self._records.clear()

    @torch.no_grad()
    def _hook(self, module, args, kwargs, out) -> None:
        # Within a backward pass, activation checkpointing calls the layers again.
        if torch._C._current_autograd_node() is not None:
            return
        x = args[0] if args else kwargs["input" if "input" in kwargs else "x"]
        is_jet = isinstance(x, Jet)
        out = out.data if is_jet else out
        if not out.requires_grad:  # called under no_grad, so that no residual can depend on it
            return
        # A copy of a tensor, because the closure may use its memory again. That of a jet is its own.
        data = x.data.detach() if is_jet else x.detach().clone().unsqueeze(0)
        axes, find = next(rest for kind, _, *rest in _LAYERS if isinstance(module, kind))
        trained = self._trained(module)
        regular = data.ndim >= 2 + axes(module)
        factors = []
        if regular:
            factors = find(module, x._new(data) if is_jet and find is _norm_factors else data, *trained)
        self._records.append(_Record(tuple(data.shape), regular, out, out._version, is_jet, factors))

    def jacobian(self, blocks: Sequence[Tensor]) -> Tensor:
        """Jacobian of ``stack_residuals(blocks)``, shape ``(M, P)``."""
        extra = self._check(blocks)
        rows = [_as_rows(r) for r in blocks]
        J = rows[0].new_empty(sum(r.numel() for r in rows), self.num_params, dtype=_promoted_dtype(rows))
        start = 0
        for r in rows:
            n, k = r.shape
            part = J[start : start + n * k].view(n, k, self.num_params)
            if not r.requires_grad or r.numel() == 0:
                part.zero_()
            else:
                for j in range(0, k, MAX_BATCH):
                    columns = range(j, min(j + MAX_BATCH, k))
                    self._fill(part[:, j : columns.stop], self._cotangents(r, columns))
            start += n * k
        if extra:
            self._fill_extra(J, stack_residuals(blocks), self.offsets)
        return J

    def _check(self, blocks: Sequence[Tensor]) -> int:
        """Number of parameters outside the recorded layers, if the tape can handle them."""
        extra = sum(p.numel() for p in self.uncovered)
        if extra > MAX_EXTRA:
            raise StructureError(
                f"{extra} parameters outside nn.Linear and the other layers with a known Jacobian; "
                f"at most {MAX_EXTRA} are supported"
            )
        if not self._records and extra == 0 and any(b.requires_grad for b in blocks):
            raise StructureError("no layer with a known Jacobian was called while the tape was active")
        return extra

    def factor_size(self, blocks: Sequence[Tensor]) -> int:
        """At most this many numbers are stored by the result of :meth:`cotangents`."""
        if any(b.ndim == 0 for b in blocks):
            raise ValueError("residuals must keep a leading axis over points; got a scalar")
        shapes = [(b.shape[0], b.shape[1:].numel() * (2 if b.is_complex() else 1)) for b in blocks]
        total = sum(n * k for n, k in shapes) * sum(p.numel() for p in self.uncovered)
        for record in self._records:
            points = record.shape[1]
            columns = sum(k for n, k in shapes if n == points)
            for f in record.factors:
                if f.x is None:
                    total += points * f.bias.numel() * columns
                else:
                    total += f.x.numel() + record.out.numel() * columns
        return total

    def cotangents(self, blocks: Sequence[Tensor], dtype: torch.dtype) -> CotangentCache:
        """The Jacobian of ``stack_residuals(blocks)`` as factors in ``dtype``, free of the graph."""
        extra = self._check(blocks)
        rows = [_as_rows(r) for r in blocks]
        parts: list[list[list[tuple[int, Tensor]]]] = [[[] for _ in c.factors] for c in self._records]
        start = 0
        for r in rows:
            n, k = r.shape
            if r.requires_grad and r.numel() > 0:
                batches = [
                    self._cotangents(r, range(j, min(j + MAX_BATCH, k))) for j in range(0, k, MAX_BATCH)
                ]
                for i, record in enumerate(self._records):
                    deltas = [b[i] for b in batches]
                    if all(d is None for d in deltas):
                        continue
                    record.check_rows(n)
                    sizes = [min(MAX_BATCH, k - j) for j in range(0, k, MAX_BATCH)]
                    delta = torch.cat(
                        [
                            record.out.new_zeros(m, *record.out.shape) if d is None else d
                            for m, d in zip(sizes, deltas, strict=True)
                        ]
                    ).detach()
                    if not record.is_jet:
                        delta = delta.unsqueeze(1)
                    for f, part in zip(record.factors, parts[i], strict=True):
                        # (k, channels, N, ..., outputs) -> (N, k, terms, outputs)
                        d = f.map(delta)
                        d = d.movedim(2, 0).reshape(n, k, -1, d.shape[-1])
                        part.append((start, d.to(dtype).contiguous()))
            start += n * k
        calls = []
        for record, found in zip(self._records, parts, strict=True):
            for f, part in zip(record.factors, found, strict=True):
                if not part:
                    continue
                keys = [None if p is None else id(p) for p in (f.weight, f.bias)]
                n = record.shape[1]
                if f.x is None:  # one term, which only the bias enters
                    calls.append(_Call(*keys, record.out.new_empty(n, 1, 0, dtype=dtype), 1, False, part))
                    continue
                x = _by_points(f).to(dtype).contiguous()
                calls.append(_Call(*keys, x, x.shape[1] // record.shape[0], record.is_jet, part))
        _check_roles(calls)
        E, columns = None, []
        if extra:
            precision = torch.promote_types(_promoted_dtype(rows), dtype)
            E, offsets = rows[0].new_zeros(start, extra, dtype=precision), {}
            for p in self.uncovered:
                offsets[id(p)] = len(columns)
                columns += range(self.offsets[id(p)], self.offsets[id(p)] + p.numel())
            self._fill_extra(E, stack_residuals(blocks), offsets)
            E = E.detach().to(dtype)
        return CotangentCache(self.params, self.offsets, start, calls, E, columns, dtype)

    def operator(self, blocks: Sequence[Tensor], dtype: torch.dtype = torch.float64) -> TapeOperator:
        """The Jacobian as a map between vectors in ``dtype``, with factors in the precision of ``blocks``."""
        precision = _promoted_dtype([_as_rows(b[:1]) for b in blocks])
        return TapeOperator([self.cotangents(blocks, precision)], dtype)

    def _cotangents(self, r: Tensor, columns: range) -> list[Tensor | None]:
        """``d sum_n r[n, j] / d out`` for ``j`` in ``columns``, of shape ``(columns, *out.shape)``.

        One entry per recorded call, ``None`` where ``r`` does not depend on it.
        """
        if any(record.out._version != record.version for record in self._records):
            raise StructureError("a layer output was modified in place after the layer call")
        outputs = [record.out for record in self._records]
        if not outputs:
            return []
        if len(columns) > 1:
            seeds = torch.eye(r.shape[1], dtype=r.dtype, device=r.device)[columns.start : columns.stop]
            seeds = seeds.unsqueeze(1).expand(-1, *r.shape)
            try:
                return list(
                    torch.autograd.grad(
                        r, outputs, seeds, retain_graph=True, allow_unused=True, is_grads_batched=True
                    )
                )
            except RuntimeError:  # an operation in the residual that vmap cannot handle
                pass
        if len(columns) == 1:
            deltas = torch.autograd.grad(
                r[:, columns.start].sum(), outputs, retain_graph=True, allow_unused=True
            )
            return [None if d is None else d.unsqueeze(0) for d in deltas]
        single = [
            torch.autograd.grad(r[:, j].sum(), outputs, retain_graph=True, allow_unused=True) for j in columns
        ]
        return [  # a component may leave out a call that another one uses
            None
            if all(d is None for d in ds)
            else torch.stack([torch.zeros_like(out) if d is None else d for d in ds])
            for out, ds in zip(outputs, zip(*single, strict=True), strict=True)
        ]

    def _fill_extra(self, J: Tensor, r: Tensor, offsets: dict[int, int]) -> None:
        """Columns of the few parameters outside linear layers, in small batches.

        ``g(v) = J^T v`` is linear in ``v``, so the gradient of one of its entries in ``v`` is
        a column of ``J``. This assumes nothing about how the parameter enters.
        """
        if not r.requires_grad:
            return
        v = torch.zeros_like(r, requires_grad=True)
        grads = torch.autograd.grad(r, self.uncovered, v, create_graph=True, allow_unused=True)
        for p, g in zip(self.uncovered, grads, strict=True):
            if g is None or not g.requires_grad:  # zero for every v
                continue
            flat = g.reshape(-1)
            start = offsets[id(p)]
            if flat.numel() > 1 and EXTRA_BATCH > 1:
                seeds = torch.eye(flat.numel(), device=g.device, dtype=g.dtype)
                try:
                    for i in range(0, flat.numel(), EXTRA_BATCH):
                        batch = seeds[i : i + EXTRA_BATCH]
                        columns = torch.autograd.grad(
                            flat, v, batch, retain_graph=True, allow_unused=True, is_grads_batched=True
                        )[0]
                        if columns is not None:
                            J[:, start + i : start + i + len(batch)] = columns.mT
                    continue
                except RuntimeError:  # Some backward rules do not support vmap.
                    pass
            for i, entry in enumerate(flat):
                column = torch.autograd.grad(entry, v, retain_graph=True, allow_unused=True)[0]
                if column is not None:
                    J[:, start + i] = column

    def _fill(self, part: Tensor, deltas: Sequence[Tensor | None]) -> None:
        """Set ``part``, shape ``(N, columns, P)``, from the result of :meth:`_cotangents`."""
        n, k, _ = part.shape
        # J is large: zeros are written only where no layer contributes.
        missing = {id(p): p for p in self.params}

        def add(p: nn.Parameter, block: Tensor, points: slice, first: bool) -> None:
            target = part[points, :, self.offsets[id(p)] : self.offsets[id(p)] + p.numel()]
            block = block.reshape(target.shape)
            if first:
                target.copy_(block)
            else:
                target.add_(block)

        for record, delta in zip(self._records, deltas, strict=True):
            if delta is None:
                continue
            record.check_rows(n)
            delta = delta.detach() if record.is_jet else delta.detach().unsqueeze(1)
            for f in record.factors:
                d = f.map(delta)  # (columns, channels, N, ..., outputs)
                if f.weight is not None:
                    # Axes between points and features, such as particles that share the layer, add up
                    # in the same way as the derivative channels.
                    a = d.movedim((2, 0, -1), (0, 1, 2)).reshape(n, k * d.shape[-1], -1)
                    b = _by_points(f)
                    if a.dtype != b.dtype:  # under autocast
                        dtype = torch.promote_types(a.dtype, b.dtype)
                        a, b = a.to(dtype), b.to(dtype)
                    # On the CPU a few points at a time: the products then stay in the cache.
                    bytes_per_point = k * f.weight.numel() * part.element_size()
                    size = n if part.is_cuda else max(1, 3 * 2**20 // bytes_per_point)
                    first = missing.pop(id(f.weight), None) is not None
                    for i in range(0, n, size):
                        s = slice(i, i + size)
                        add(f.weight, torch.bmm(a[s], b[s]), s, first)
                if f.bias is not None:  # it enters the value channel only
                    total = d[:, 0].transpose(0, 1).reshape(n, k, -1, d.shape[-1]).sum(2)
                    add(f.bias, total, slice(None), missing.pop(id(f.bias), None) is not None)
        for key, p in missing.items():
            part[:, :, self.offsets[key] : self.offsets[key] + p.numel()] = 0


def _by_points(f: _Factor) -> Tensor:
    """The input of a factor, shape ``(N, terms, inputs)``."""
    return f.x.transpose(0, 1).reshape(f.x.shape[1], -1, f.weight[0].numel())


def _check_roles(calls: list[_Call]) -> None:
    """Raise if a parameter is the matrix of one call and a vector in, or of another shape in, another."""
    roles: dict[int, tuple] = {}
    for call in calls:
        outputs = call.parts[0][1].shape[3]
        for key, role in ((call.weight, (outputs, call.x.shape[2])), (call.bias, (outputs, 1))):
            if key is not None and roles.setdefault(key, role) != role:
                raise StructureError("two layers of different kinds share a parameter")


class _Call(NamedTuple):
    """One recorded layer call. ``terms`` runs over derivative channels, then axes such as particles."""

    weight: int | None
    """``id`` of the weight, ``None`` if it is not trained; likewise ``bias``."""
    bias: int | None
    x: Tensor
    """Input, shape ``(N, terms, inputs)``; without a weight there may be no inputs."""
    values: int
    """Number of leading terms that belong to the value channel, the only one the bias enters."""
    is_jet: bool
    parts: list[tuple[int, Tensor]]
    """First row and cotangent ``(N, k, terms, outputs)`` of every residual block that uses the call."""

    @property
    def keys(self) -> tuple[int, ...]:
        """The trained ones among ``weight`` and ``bias``."""
        return tuple(key for key in (self.weight, self.bias) if key is not None)


class CotangentCache:
    """A Jacobian ``J`` of shape ``(M, P)`` as inputs and cotangents of the layer calls.

    ``J`` is never formed as a whole. The factors take ``O(N * terms * width)`` memory for each
    layer instead of ``O(N * width^2)``, and nothing here refers to the autograd graph.
    """

    def __init__(
        self,
        params: Sequence[nn.Parameter],
        offsets: dict[int, int],
        num_rows: int,
        calls: list[_Call],
        extra: Tensor | None,
        extra_columns: list[int],
        dtype: torch.dtype,
    ):
        self.offsets, self.num_rows = offsets, num_rows
        self.num_params = sum(p.numel() for p in params)
        self.device = params[0].device
        self.extra_columns = torch.tensor(extra_columns, dtype=torch.long, device=self.device)
        self.labels: dict[int, Any] = {}  # names of residual blocks by their first row, where known
        self._set(calls, extra, dtype)

    def _set(self, calls: list[_Call], extra: Tensor | None, dtype: torch.dtype) -> None:
        self.calls, self.extra, self.dtype = calls, extra, dtype
        # All calls that a parameter takes part in: their contributions to J add up.
        self.uses: dict[int, list[_Call]] = {}
        for call in calls:
            for key in call.keys:
                self.uses.setdefault(key, []).append(call)

    def _batch_layout(self):
        """Signature for stacking single-block chunks without permuting residual rows."""
        if self.extra is not None or not self.calls or not self.num_rows:
            return None
        layout = []
        for c in self.calls:
            if len(c.parts) != 1:
                return None
            start, delta = c.parts[0]
            if start or delta.shape[0] * delta.shape[1] != self.num_rows:
                return None
            layout.append((c.weight, c.bias, c.values, c.is_jet, c.x.shape[1:], delta.shape[1:]))
        return self.device, self.dtype, self.labels, self.offsets, layout

    @staticmethod
    def _stack_rows(parts: list[CotangentCache]) -> CotangentCache:
        """Join compatible factors along the point axis. No Jacobian entries are formed."""
        calls = []
        for group in zip(*(part.calls for part in parts), strict=True):
            x = torch.cat([c.x for c in group])
            delta = torch.cat([c.parts[0][1] for c in group])
            calls.append(group[0]._replace(x=x, parts=[(0, delta)]))
        joined = copy.copy(parts[0])
        joined.num_rows = sum(part.num_rows for part in parts)
        joined._set(calls, None, joined.dtype)
        return joined

    def vjp(self, z: Tensor) -> Tensor:
        """``J^T z``."""
        out = z.new_zeros(self.num_params)
        for call in self.calls:
            n, q, inputs = call.x.shape
            a = None
            for start, delta in call.parts:
                k, outputs = delta.shape[1], delta.shape[3]
                w = z[start : start + n * k].view(n, 1, k)
                part = delta[:, 0] * w if k == 1 else torch.bmm(w, delta.view(n, k, -1)).view(n, q, outputs)
                a = part if a is None else a.add_(part)
            if call.weight is not None:
                i = self.offsets[call.weight]
                W = out[i : i + outputs * inputs].view(outputs, inputs)
                W.addmm_(a.reshape(-1, outputs).mT, call.x.view(-1, inputs))
            if call.bias is not None:
                i = self.offsets[call.bias]
                out[i : i + outputs] += a[:, : call.values].sum((0, 1))
        if self.extra is not None:
            out[self.extra_columns] = self.extra.mT @ z
        return out

    def jvp(self, v: Tensor) -> Tensor:
        """``J v``."""
        out = v.new_zeros(self.num_rows)
        for call in self.calls:
            n, q, inputs = call.x.shape
            outputs = call.parts[0][1].shape[3]
            if call.weight is None:
                y = v.new_zeros(n, q, outputs)
            else:
                i = self.offsets[call.weight]
                W = v[i : i + outputs * inputs].view(outputs, inputs)
                y = (call.x.view(-1, inputs) @ W.mT).view(n, q, outputs)
            if call.bias is not None:
                i = self.offsets[call.bias]
                y[:, : call.values] += v[i : i + outputs]
            y = y.reshape(n, -1, 1)
            for start, delta in call.parts:
                k = delta.shape[1]
                out[start : start + n * k] += torch.bmm(delta.view(n, k, -1), y).view(-1)
        if self.extra is not None:
            out += self.extra @ v[self.extra_columns]
        return out

    def tiles(
        self,
        dtype: torch.dtype | None = None,
        row_scale: Tensor | None = None,
        skip: Iterable[int] = (),
        size: int = 4096,
    ) -> Iterator[tuple[slice | Tensor, Tensor]]:
        """Columns of ``diag(row_scale) J``, at most about ``size`` at a time.

        Yields the indices of the columns and a new ``(M, columns)`` tensor in ``dtype``. Columns
        that are zero because no residual depends on them are left out, and so are the parameters
        whose ``id`` is in ``skip``.
        """

        def scaled(start: int, delta: Tensor) -> Tensor:
            if row_scale is not None:
                n, k = delta.shape[:2]
                delta = delta * row_scale[start : start + n * k].view(n, k, 1, 1)
            return delta if dtype is None else delta.to(dtype)

        for key, calls in self.uses.items():
            if key in skip:
                continue
            offset, outputs = self.offsets[key], calls[0].parts[0][1].shape[3]
            kinds = [(call, call.weight == key) for call in calls]
            inputs = next((call.x.shape[2] for call, is_weight in kinds if is_weight), 1)
            xs = [call.x if dtype is None else call.x.to(dtype) for call in calls]
            step = max(1, size // inputs)
            for o in range(0, outputs, step):
                m = min(step, outputs - o)
                J = xs[0].new_zeros(self.num_rows, m * inputs)
                for (call, is_weight), x in zip(kinds, xs, strict=True):
                    for start, delta in call.parts:
                        n, k = delta.shape[:2]
                        a = scaled(start, delta[..., o : o + m])
                        rows = J[start : start + n * k]
                        if is_weight:
                            rows.view(n, k * m, inputs).baddbmm_(a.mT.reshape(n, k * m, -1), x)
                        else:
                            rows += a[:, :, : call.values].sum(2).view(n * k, m)
                yield slice(offset + o * inputs, offset + (o + m) * inputs), J
        if self.extra is not None:
            E = self.extra if row_scale is None else self.extra * row_scale.unsqueeze(1)
            yield self.extra_columns, E.clone() if dtype is None else E.to(dtype)

    def column_squares(self) -> Tensor:
        """Diagonal of ``J^T J``."""
        out = self._zeros(self.num_params)
        for columns, J in self.tiles():
            out[columns] = J.square().sum(0)
        return out

    def row_squares(self) -> Tensor:
        """Diagonal of ``J J^T``."""
        out, done = self._zeros(self.num_rows), set()
        # |sum_c a_c b_c^T|^2 = sum_cd (a_c . a_d) (b_c . b_d), without forming the outer products.
        # Calls that share a parameter would mix, unless every row depends on one of them only.
        for key, calls in self.uses.items():
            starts = [start for call in calls for start, _ in call.parts]
            if len(set(starts)) < len(starts) or any(call.x.shape[1] > 16 for call in calls):
                continue
            part, cancels = self._zeros(self.num_rows), torch.zeros((), dtype=torch.bool, device=self.device)
            for call in calls:
                q = call.x.shape[1] if key == call.weight else call.values
                x = call.x if key == call.weight else None
                for start, delta in call.parts:
                    n, k = delta.shape[:2]
                    a = delta[:, :, :q].reshape(n * k, q, -1)
                    products = torch.bmm(a, a.mT).view(n, k, q, q)
                    if x is not None:
                        products *= torch.bmm(x, x.mT).unsqueeze(1)
                    total = products.sum((2, 3))
                    if q > 1:  # of terms that nearly cancel, only the rounding errors would be left
                        size = products.diagonal(dim1=2, dim2=3).sum(2)
                        cancels = cancels | ((size > 0) & (total < 1e-6 * size)).any()
                    part[start : start + n * k] += total.view(-1)
            if not cancels.item():
                out += part
                done.add(key)
        for _, J in self.tiles(skip=done):
            out += J.square().sum(1)
        return out.clamp_min_(0)

    def to(self, dtype: torch.dtype, factor: float = 1.0) -> CotangentCache:
        """``factor * J`` with its factors in another precision."""
        calls = [
            call._replace(
                x=call.x.to(dtype), parts=[(start, (delta * factor).to(dtype)) for start, delta in call.parts]
            )
            for call in self.calls
        ]
        out = copy.copy(self)
        out._set(calls, None if self.extra is None else (self.extra * factor).to(dtype), dtype)
        return out

    def _zeros(self, n: int) -> Tensor:
        return torch.zeros(n, dtype=self.dtype, device=self.device)

    @property
    def num_bytes(self) -> int:
        """Memory of the factors."""
        size = sum(call.x.numel() + sum(delta.numel() for _, delta in call.parts) for call in self.calls)
        size += 0 if self.extra is None else self.extra.numel()
        return size * torch.finfo(self.dtype).bits // 8

    def full(self, value: float) -> Tensor:
        """The same ``row_scale`` for every row."""
        return torch.full((self.num_rows,), value, dtype=self.dtype, device=self.device)


class _DenseJacobian:
    """A stored ``J`` with those methods of :class:`CotangentCache` that :class:`TapeOperator` needs.

    It does not know which columns belong to which parameter, so :meth:`tiles` ignores ``skip``.
    """

    calls: tuple = ()

    def __init__(self, J: Tensor):
        self.J, self.dtype, self.device = J, J.dtype, J.device
        self.num_rows, self.num_params = J.shape

    def vjp(self, z: Tensor) -> Tensor:
        return self.J.mT @ z

    def jvp(self, v: Tensor) -> Tensor:
        return self.J @ v

    def tiles(self, skip: Iterable[int] = (), size: int = 4096) -> Iterator[tuple[slice, Tensor]]:
        for i in range(0, self.num_params, size):
            yield slice(i, i + size), self.J[:, i : i + size]


class TapeOperator:
    """``J`` as a linear map between vectors in ``dtype``; ``J`` itself is never formed.

    Args:
        parts: rows of ``J``, a few blocks at a time. The factors keep their own precision.
        dtype: precision of the vectors, and of sums over several parts.
        source: instead of ``parts``, a function that calls its argument with one part after
            another. They are then not kept in memory but computed again for every product.
        num_rows, num_params, device: of ``J``; needed with ``source`` only.
    """

    TILE_BYTES = 2**26

    def batch_chunks(self, max_bytes: int) -> TapeOperator:
        """Group adjacent factors for repeated CG products, freeing each old group in turn.

        For J stacked vertically from J_i, J^T J v is the sum of J_i^T (J_i v).
        Stacking the factors once lets each layer compute these products with a
        single pair of matrix multiplications per group, even for uneven chunks.
        """
        if self.source is not None or len(self.parts) < 2:
            return self
        start = 0
        while start < len(self.parts):
            first = self.parts[start]
            stop = start + 1
            if isinstance(first, CotangentCache) and (layout := first._batch_layout()) is not None:
                size = first.num_bytes
                while stop < len(self.parts):
                    part = self.parts[stop]
                    if not isinstance(part, CotangentCache) or size + part.num_bytes > max_bytes:
                        break
                    if part._batch_layout() != layout:
                        break
                    size += part.num_bytes
                    stop += 1
            if stop > start + 1:
                try:
                    joined = CotangentCache._stack_rows(self.parts[start:stop])
                except torch.OutOfMemoryError:
                    break
                self.parts[start:stop] = [joined]
            start += 1
        return self

    def __init__(
        self,
        parts: Iterable[Tensor | CotangentCache],
        dtype: torch.dtype,
        *,
        source: Callable[[Callable[[Any], None]], None] | None = None,
        num_rows: int = 0,
        num_params: int = 0,
        device: torch.device | None = None,
    ):
        self.parts = [_DenseJacobian(J) if isinstance(J, Tensor) else J for J in parts]
        self.dtype, self.source = dtype, source
        if source is None:
            num_rows = sum(J.num_rows for J in self.parts)
            num_params, device = self.parts[0].num_params, self.parts[0].device
        self.num_rows, self.num_params, self.device = num_rows, num_params, device

    def each(self, visit: Callable[[Any, slice], None]) -> None:
        """Call ``visit(part, rows)`` for all parts, outside of any autocast region."""
        start = 0

        def call(J) -> None:
            nonlocal start
            J = _DenseJacobian(J) if isinstance(J, Tensor) else J
            rows = slice(start, start + J.num_rows)
            if rows.stop > self.num_rows:
                raise ValueError("the number of residual points differs between calls of the closure")
            with torch.no_grad(), torch.autocast(self.device.type, enabled=False):
                visit(J, rows)
            start = rows.stop

        if self.source is not None:
            self.source(call)
        else:
            for J in self.parts:
                call(J)
        if start != self.num_rows:
            raise ValueError("the number of residual points differs between calls of the closure")

    def _zeros(self, n: int) -> Tensor:
        return torch.zeros(n, dtype=self.dtype, device=self.device)

    def vjp(self, z: Tensor) -> Tensor:
        """``J^T z``."""
        out = self._zeros(self.num_params)
        self.each(lambda J, rows: out.add_(J.vjp(z[rows].to(J.dtype))))
        return out

    def jvp(self, v: Tensor) -> Tensor:
        """``J v``."""
        out = self._zeros(self.num_rows)
        self.each(lambda J, rows: out[rows].copy_(J.jvp(v.to(J.dtype))))
        return out

    def normal(self, v: Tensor) -> tuple[Tensor, Tensor]:
        """``J v`` and ``J^T J v`` with one pass over the parts."""
        u, out = self._zeros(self.num_rows), self._zeros(self.num_params)

        def visit(J, rows: slice) -> None:
            part = J.jvp(v.to(J.dtype))
            u[rows] = part.to(self.dtype)
            out.add_(J.vjp(part))

        self.each(visit)
        return u, out

    def tiles(self, J, skip: Iterable[int] = ()) -> Iterator[tuple[slice | Tensor, Tensor]]:
        """Columns of one part, at most about ``TILE_BYTES`` at a time."""
        if J.num_rows == 0:
            return iter(())
        size = self.TILE_BYTES * 8 // (torch.finfo(J.dtype).bits * J.num_rows)
        return J.tiles(skip=skip, size=max(1, min(size, 4096)))

    def column_squares(self, skip: Iterable[int] = ()) -> Tensor:
        """Diagonal of ``J^T J``; zero for the parameters whose ``id`` is in ``skip``."""
        out = self._zeros(self.num_params)

        def visit(J, rows: slice) -> None:
            for columns, tile in self.tiles(J, skip):
                out[columns] += tile.to(self.dtype).square().sum(0)

        self.each(visit)
        return out


def autograd_jacobian(r: Tensor, params: Sequence[nn.Parameter], chunk: int = 256) -> Tensor:
    """Jacobian of a real residual vector by batched reverse mode; no structure assumed."""
    if not r.requires_grad or r.numel() == 0:
        return r.new_zeros(r.numel(), sum(p.numel() for p in params))

    def rows(grads: Sequence[Tensor | None], m: int) -> Tensor:
        found = zip(grads, params, strict=True)
        return torch.cat(
            [r.new_zeros(m, p.numel()) if g is None else g.reshape(m, p.numel()) for g, p in found], dim=1
        )

    J = []
    for start in range(0, r.numel(), chunk):
        m = min(chunk, r.numel() - start)
        seeds = r.new_zeros(m, r.numel())
        seeds[torch.arange(m), start + torch.arange(m)] = 1
        try:
            grads = torch.autograd.grad(
                r, params, seeds, retain_graph=True, allow_unused=True, is_grads_batched=True
            )
            J.append(rows(grads, m))
        except RuntimeError:  # an operation that vmap cannot handle
            for i in range(start, start + m):
                J.append(rows(torch.autograd.grad(r[i], params, retain_graph=True, allow_unused=True), 1))
    return torch.cat(J)


def check_jacobian(J: Tensor | CotangentCache, r: Tensor, params: Sequence[nn.Parameter]) -> float:
    """Relative error of ``J^T v`` against autograd for one random ``v``.

    Costs one backward pass and exposes any violated structural assumption (with
    probability one).
    """
    v = torch.randn_like(r)
    grads = [None] * len(params)
    if r.requires_grad:
        grads = torch.autograd.grad(r, params, v, retain_graph=True, allow_unused=True)
    exact = torch.cat(
        [r.new_zeros(p.numel()) if g is None else g.reshape(-1) for g, p in zip(grads, params, strict=True)]
    )
    product = J.mT @ v.to(J.dtype) if isinstance(J, Tensor) else J.vjp(v.to(J.dtype))
    exact, product = exact.to(torch.float64), product.to(torch.float64)
    top = torch.maximum(exact.abs().max(), product.abs().max())  # squares of large entries overflow
    if top == 0:
        return 0.0
    exact, product = exact / top, product / top
    error, scale = torch.stack([(product - exact).norm(), exact.norm()]).tolist()
    return error / max(scale, 1e-300)
