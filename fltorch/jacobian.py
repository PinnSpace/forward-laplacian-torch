r"""Per-point Jacobians ``J[n, p] = d r_n / d theta_p`` of a residual vector.

For a network applied independently to each point, ``d r_n / d W`` of a linear
layer is an outer product of the layer's input and the residual's cotangent at
that layer's output. One backward pass per residual component therefore gives all
``N`` rows at once, instead of ``N`` backward passes.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import torch
from torch import Tensor, nn

from .laplacian import Jet

__all__ = ["LinearTape", "StructureError", "autograd_jacobian", "check_jacobian", "stack_residuals"]


MAX_EXTRA = 64  # parameters outside linear layers, such as unknown PDE coefficients


class StructureError(RuntimeError):
    """The residual does not have the per-point structure the layerwise Jacobian needs."""


def _as_rows(r: Tensor) -> Tensor:
    """Real ``(N, K)`` view of a residual block of shape ``(N, ...)``."""
    if r.is_complex():
        r = torch.view_as_real(r)
    if r.ndim == 0:
        raise ValueError("residuals must keep a leading axis over points; got a scalar")
    return r.reshape(r.shape[0], -1)


def stack_residuals(blocks: Iterable[Tensor]) -> Tensor:
    """Concatenate residual blocks into one real vector, row-major within each block."""
    return torch.cat([_as_rows(r).reshape(-1) for r in blocks])


class LinearTape:
    """Records inputs and outputs of every trainable ``nn.Linear`` while active.

    Usage::

        with LinearTape(model, params) as tape:
            blocks = residuals()
        J = tape.jacobian(blocks)
    """

    def __init__(self, model: nn.Module, params: Sequence[nn.Parameter]):
        self.params = list(params)
        self.offsets, total = {}, 0
        for p in self.params:
            self.offsets[id(p)] = total
            total += p.numel()
        self.num_params = total
        self.layers = [
            m
            for m in model.modules()
            if isinstance(m, nn.Linear) and any(id(p) in self.offsets for p in m._parameters.values())
        ]
        covered = {id(p) for m in self.layers for p in m._parameters.values()}
        self.uncovered = [p for p in self.params if id(p) not in covered]
        self._handles: list = []
        self._records: list[tuple[nn.Linear, Tensor, Tensor, bool]] = []

    def __enter__(self) -> LinearTape:
        self._records.clear()
        self._handles = [m.register_forward_hook(self._hook) for m in self.layers]
        return self

    def __exit__(self, *exc) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []

    def clear(self) -> None:
        """Drop the recorded calls and the graph they keep alive."""
        self._records.clear()

    def _hook(self, module, args, out) -> None:
        x = args[0]
        if isinstance(x, Jet):
            self._records.append((module, x.data.detach(), out.data, True))
        else:
            self._records.append((module, x.detach(), out, False))

    def jacobian(self, blocks: Sequence[Tensor]) -> Tensor:
        """Jacobian of ``stack_residuals(blocks)``, shape ``(M, P)``."""
        extra = sum(p.numel() for p in self.uncovered)
        if extra > MAX_EXTRA:
            raise StructureError(
                f"{extra} parameters outside nn.Linear layers; at most {MAX_EXTRA} are supported"
            )
        if not self._records:
            raise StructureError("no linear layer was called while the tape was active")
        rows = [_as_rows(r) for r in blocks]
        J = rows[0].new_zeros(sum(r.numel() for r in rows), self.num_params)
        outputs = [out for _, _, out, _ in self._records]
        start = 0
        for r in rows:
            n, k = r.shape
            for j in range(k):
                if not r.requires_grad:
                    continue
                deltas = torch.autograd.grad(r[:, j].sum(), outputs, retain_graph=True, allow_unused=True)
                part = J[start + j : start + n * k : k]
                for (module, x, _, is_jet), delta in zip(self._records, deltas, strict=True):
                    if delta is not None:
                        if not is_jet:
                            x, delta = x.unsqueeze(0), delta.unsqueeze(0)
                        self._accumulate(part, module, x, delta)
            start += n * k
        if extra:
            self._fill_extra(J, stack_residuals(blocks))
        return J

    def _fill_extra(self, J: Tensor, r: Tensor) -> None:
        """Columns of the few parameters outside linear layers, two backward passes for each.

        ``g(v) = J^T v`` is linear in ``v``, so the gradient of one of its entries in ``v`` is
        a column of ``J``. This assumes nothing about how the parameter enters.
        """
        if not r.requires_grad:
            return
        v = torch.zeros_like(r, requires_grad=True)
        grads = torch.autograd.grad(r, self.uncovered, v, create_graph=True, allow_unused=True)
        for p, g in zip(self.uncovered, grads, strict=True):
            if g is None:
                continue
            for i, entry in enumerate(g.reshape(-1)):
                column = torch.autograd.grad(entry, v, retain_graph=True, allow_unused=True)[0]
                if column is not None:
                    J[:, self.offsets[id(p)] + i] = column

    def _accumulate(self, part: Tensor, module: nn.Linear, x: Tensor, delta: Tensor) -> None:
        """Add one call of a layer; ``x`` and ``delta`` have shape ``(channels, N, ..., features)``."""
        n = part.shape[0]
        if x.ndim < 3 or x.shape[1] != n:
            raise StructureError(
                f"a block of {n} residual rows depends on a layer call with input {tuple(x.shape)}; "
                "rows must match points one to one"
            )
        at = self.offsets.get(id(module.weight))
        if at is not None:
            # Axes between points and features, such as particles that share the layer, add up
            # in the same way as the derivative channels.
            a, b = (t.transpose(0, 1).reshape(n, -1, t.shape[-1]) for t in (delta, x))
            block = torch.bmm(a.mT, b)
            part[:, at : at + module.weight.numel()] += block.reshape(n, -1)
        at = None if module.bias is None else self.offsets.get(id(module.bias))
        if at is not None:  # the bias enters the value channel only
            part[:, at : at + module.bias.numel()] += delta[0].reshape(n, -1, delta.shape[-1]).sum(1)


def autograd_jacobian(r: Tensor, params: Sequence[nn.Parameter], chunk: int = 256) -> Tensor:
    """Jacobian of a real residual vector by batched reverse mode; no structure assumed."""
    rows = []
    for start in range(0, r.numel(), chunk):
        m = min(chunk, r.numel() - start)
        seeds = r.new_zeros(m, r.numel())
        seeds[torch.arange(m), start + torch.arange(m)] = 1
        grads = torch.autograd.grad(
            r, params, seeds, retain_graph=True, allow_unused=True, is_grads_batched=True
        )
        rows.append(
            torch.cat(
                [
                    r.new_zeros(m, p.numel()) if g is None else g.reshape(m, -1)
                    for g, p in zip(grads, params, strict=True)
                ],
                dim=1,
            )
        )
    return torch.cat(rows)


def check_jacobian(J: Tensor, r: Tensor, params: Sequence[nn.Parameter]) -> float:
    """Relative error of ``J^T v`` against autograd for one random ``v``.

    Costs one backward pass and exposes any violated structural assumption (with
    probability one).
    """
    v = torch.randn_like(r)
    grads = torch.autograd.grad(r, params, v, retain_graph=True, allow_unused=True)
    exact = torch.cat(
        [r.new_zeros(p.numel()) if g is None else g.reshape(-1) for g, p in zip(grads, params, strict=True)]
    )
    scale = exact.norm().clamp_min(torch.finfo(r.dtype).tiny)
    return ((J.mT @ v - exact).norm() / scale).item()
