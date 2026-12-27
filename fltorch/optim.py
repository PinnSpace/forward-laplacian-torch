r"""Damped Gauss-Newton / Levenberg-Marquardt with trust-region control.

Each step minimises the linearised least-squares problem

.. math:: \min_\delta \|r + J\delta\|^2 + \lambda\, \delta^\top D\, \delta ,

that is ``(J^T J + lambda D) delta = -J^T r``. The same step follows from a system
in residual space through the push-through identity

.. math:: \delta = -D^{-1} J^\top (J D^{-1} J^\top + \lambda I)^{-1} r ,

which is cheaper whenever there are fewer residuals than parameters.
"""

from __future__ import annotations

import copy
import warnings
from collections.abc import Callable, Mapping, Sequence
from typing import Any, NamedTuple

import torch
from torch import Tensor, nn

from .jacobian import LinearTape, StructureError, autograd_jacobian, check_jacobian, stack_residuals

__all__ = ["DampedSystem", "LevenbergMarquardt", "StepInfo", "WindowResult", "fit_sequential"]


class DampedSystem:
    """``(J^T J + lambda D) delta = -J^T r`` for a fixed ``J`` and several ``lambda``.

    Args:
        J: Jacobian ``(M, P)``.
        r: residual ``(M,)``.
        scale: positive diagonal of ``D``, shape ``(P,)``; ``None`` means identity.
        method: ``"exact"`` factorises the ``P x P`` system, ``"woodbury"`` the
            ``M x M`` one, ``"auto"`` the smaller. In exact arithmetic the steps are equal.
            In floating point the larger system is rank deficient and its step carries a
            relative error of order ``eps * ||J||^2 / lambda``; the smaller one does not.

    The Gram matrix is formed once, so a rejected step costs one Cholesky factorisation.
    """

    def __init__(self, J: Tensor, r: Tensor, scale: Tensor | None = None, method: str = "auto"):
        if method not in ("auto", "exact", "woodbury"):
            raise ValueError(f"unknown method {method!r}")
        if method == "auto":
            method = "exact" if J.shape[1] <= J.shape[0] else "woodbury"
        self.method = method
        self.r = r
        self.inv_sqrt = None if scale is None else scale.rsqrt()
        self.J = J if scale is None else J * self.inv_sqrt
        self.rhs = -(self.J.mT @ r) if method == "exact" else -r
        self.gram = self.J.mT @ self.J if method == "exact" else self.J @ self.J.mT

    def solve(self, damping: float) -> tuple[Tensor, float] | None:
        """Step and predicted decrease of ``||r||^2``; ``None`` if not positive definite."""
        H = self.gram.clone()
        H.diagonal().add_(damping)
        L, info = torch.linalg.cholesky_ex(H)
        if info.item() != 0:
            return None
        # Refine against J itself: the rounding error in the Gram matrix is what
        # separates the two formulations at small damping.
        outer, inner = (self.J.mT, self.J) if self.method == "exact" else (self.J, self.J.mT)
        z = torch.zeros_like(self.rhs)
        for _ in range(3):
            residual = self.rhs - outer @ (inner @ z) - damping * z
            z = z + torch.cholesky_solve(residual.unsqueeze(1), L).squeeze(1)
        y = z if self.method == "exact" else self.J.mT @ z
        predicted = torch.dot(self.r, self.r) - (self.r + self.J @ y).square().sum()
        step = y if self.inv_sqrt is None else y * self.inv_sqrt
        if not torch.isfinite(step).all():
            return None
        return step, predicted.item()


class StepInfo(NamedTuple):
    """Outcome of one :meth:`LevenbergMarquardt.step`."""

    loss: float
    """Objective after the step; equals ``previous_loss`` if nothing was accepted."""
    previous_loss: float
    accepted: bool
    damping: float
    """Damping that the next step will start from."""
    gain_ratio: float
    """Actual over predicted decrease for the last trial (``nan`` if none was evaluated)."""
    trials: int


class LevenbergMarquardt:
    r"""Levenberg-Marquardt for residuals built from a neural network.

    ``step(residuals)`` takes a closure returning a tensor, a sequence or a dict of
    tensors, each of shape ``(N_i, ...)`` and real or complex. The objective is
    ``sum_i mean_n |r_i[n]|^2``. Weight a block by multiplying it by the square root of its
    weight. The closure is re-evaluated at trial parameters, so it must be deterministic
    within a step: resample collocation points between steps, not inside the closure.

    A trial is accepted only if the objective on the current points is finite and lower
    than before. Otherwise the parameters are restored and the damping is raised.

    Args:
        model: module whose trainable parameters are optimised.
        damping: initial :math:`\lambda`.
        scaling: ``"identity"`` uses ``D = I`` (damped Gauss-Newton); ``"marquardt"`` uses the
            running maximum of ``diag(J^T J)``, which makes steps invariant to parameter scale.
        solver: ``"exact"``, ``"woodbury"`` or ``"auto"``.
        jacobian: ``"layerwise"`` needs residual row ``n`` to depend only on point ``n`` and
            all parameters to live in ``nn.Linear`` layers. ``"autograd"`` assumes nothing
            but runs one backward pass per residual. ``"auto"`` tries the former, checks it
            against autograd on the first step, and falls back with a warning.
        max_trials: damping increases to try before giving up on a step.
        min_damping, max_damping: bounds on :math:`\lambda`.
        solve_dtype: precision of the linear algebra. Forming ``J^T J`` squares the
            condition number, so ``float64`` is the default even for ``float32`` networks.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        damping: float = 1e-2,
        scaling: str = "identity",
        solver: str = "auto",
        jacobian: str = "auto",
        max_trials: int = 12,
        min_damping: float = 1e-14,
        max_damping: float = 1e14,
        solve_dtype: torch.dtype = torch.float64,
    ):
        if scaling not in ("marquardt", "identity"):
            raise ValueError(f"unknown scaling {scaling!r}")
        if solver not in ("auto", "exact", "woodbury"):
            raise ValueError(f"unknown solver {solver!r}")
        if jacobian not in ("auto", "layerwise", "autograd"):
            raise ValueError(f"unknown jacobian mode {jacobian!r}")
        if not 0 < min_damping <= damping <= max_damping:
            raise ValueError("need 0 < min_damping <= damping <= max_damping")
        self.model = model
        self.params = [p for p in model.parameters() if p.requires_grad]
        if not self.params:
            raise ValueError("model has no trainable parameters")
        self.num_params = sum(p.numel() for p in self.params)
        self.scaling, self.solver, self.jacobian = scaling, solver, jacobian
        self.max_trials, self.solve_dtype = max_trials, solve_dtype
        self.min_damping, self.max_damping = min_damping, max_damping
        self.damping = damping
        self._growth = 2.0
        self._diag: Tensor | None = None
        self._verified = False

    # -- residuals and Jacobian ----------------------------------------------
    @staticmethod
    def _blocks(out) -> list[Tensor]:
        if isinstance(out, Tensor):
            return [out]
        blocks = list(out.values()) if isinstance(out, Mapping) else list(out)
        if not blocks:
            raise ValueError("the residual closure returned no blocks")
        return blocks

    @staticmethod
    def _normalize(blocks: Sequence[Tensor]) -> list[Tensor]:
        """Scale each block so that the squared norm is a sum of per-block means."""
        for b in blocks:
            if b.ndim == 0 or b.shape[0] == 0:
                raise ValueError("each residual block needs a non-empty leading axis over points")
        return [b / b.shape[0] ** 0.5 for b in blocks]

    def linearize(self, residuals: Callable[[], Any]) -> tuple[Tensor, Tensor]:
        """Residual vector ``r`` and Jacobian ``J`` at the current parameters."""
        with torch.enable_grad():
            if self.jacobian != "autograd":
                tape = LinearTape(self.model, self.params)
                with tape:
                    blocks = self._normalize(self._blocks(residuals()))
                r = stack_residuals(blocks)
                try:
                    J = tape.jacobian(blocks)
                    if not self._verified:
                        self._verify(J, r)
                    return r.detach(), J
                except StructureError as err:
                    if self.jacobian == "layerwise":
                        raise
                    warnings.warn(f"using the slower autograd Jacobian: {err}", stacklevel=3)
                    self.jacobian = "autograd"
            else:
                r = stack_residuals(self._normalize(self._blocks(residuals())))
            return r.detach(), autograd_jacobian(r, self.params)

    def _verify(self, J: Tensor, r: Tensor) -> None:
        error = check_jacobian(J, r, self.params)
        if not error < torch.finfo(r.dtype).eps ** 0.5:
            raise StructureError(
                f"layerwise Jacobian disagrees with autograd (relative error {error:.1e}); "
                "some residual row depends on more than its own point"
            )
        self._verified = True

    def _objective(self, residuals: Callable[[], Any]) -> float:
        # Residuals that differentiate internally need a graph even at trial points.
        with torch.set_grad_enabled(self.jacobian == "autograd"):
            r = stack_residuals(self._normalize(self._blocks(residuals())))
        return r.detach().to(self.solve_dtype).square().sum().item()

    # -- parameters as one vector --------------------------------------------
    def _read(self) -> list[Tensor]:
        return [p.detach().clone() for p in self.params]

    @torch.no_grad()
    def _write(self, base: list[Tensor], step: Tensor | None = None) -> None:
        start = 0
        for p, p0 in zip(self.params, base, strict=True):
            if step is None:
                p.copy_(p0)
            else:
                p.copy_(p0 + step[start : start + p.numel()].view_as(p).to(p.dtype))
            start += p.numel()

    def _scale(self, J: Tensor) -> Tensor | None:
        if self.scaling == "identity":
            return None
        diag = J.square().sum(0)
        self._diag = diag if self._diag is None else torch.maximum(self._diag, diag)
        top = self._diag.max()
        # Parameters without influence on r still need a positive entry.
        return self._diag.clamp_min(1e-12 * top) if top > 0 else torch.ones_like(diag)

    def step(self, residuals: Callable[[], Any]) -> StepInfo:
        """Try steps with increasing damping until one lowers the objective."""
        r, J = self.linearize(residuals)
        r, J = r.to(self.solve_dtype), J.to(self.solve_dtype)
        loss = torch.dot(r, r).item()
        if not (torch.isfinite(r).all() and torch.isfinite(J).all()):
            raise FloatingPointError("residual or Jacobian is not finite at the current parameters")
        system = DampedSystem(J, r, self._scale(J), self.solver)
        base = self._read()
        ratio, trials = float("nan"), 0
        try:
            while trials < self.max_trials:
                trials += 1
                solved = system.solve(self.damping)
                if solved is not None:
                    step, predicted = solved
                    self._write(base, step)
                    new = self._objective(residuals)
                    ratio = (loss - new) / predicted if predicted > 0 else float("nan")
                    if new < loss:  # False for nan and inf
                        self._relax(ratio)
                        base = None
                        return StepInfo(new, loss, True, self.damping, ratio, trials)
                if self.damping >= self.max_damping:
                    break
                self.damping = min(self.damping * self._growth, self.max_damping)
                self._growth *= 2
            return StepInfo(loss, loss, False, self.damping, ratio, trials)
        finally:
            if base is not None:  # rejected, or the closure raised
                self._write(base)

    def _relax(self, ratio: float) -> None:
        """Nielsen's rule: shrink the damping smoothly with the quality of the model."""
        ratio = ratio if ratio == ratio else 0.0
        factor = max(1 / 3, 1 - (2 * min(ratio, 1.0) - 1) ** 3)
        self.damping = min(max(self.damping * factor, self.min_damping), self.max_damping)
        self._growth = 2.0

    def reset(self, damping: float | None = None) -> None:
        """Forget curvature history, e.g. after changing the residual. Keeps parameters."""
        self._diag, self._growth, self._verified = None, 2.0, False
        if damping is not None:
            self.damping = damping

    def state_dict(self) -> dict[str, Any]:
        diag = None if self._diag is None else self._diag.clone()
        return {"damping": self.damping, "growth": self._growth, "diag": diag}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.damping, self._growth = state["damping"], state["growth"]
        diag = state["diag"]
        self._diag = None if diag is None else diag.to(self.params[0].device, self.solve_dtype)


class WindowResult(NamedTuple):
    """One window of :func:`fit_sequential`."""

    window: Any
    model: nn.Module
    """Frozen copy of the network trained on this window."""
    history: list[StepInfo]


def fit_sequential(
    model: nn.Module,
    windows: Sequence[Any],
    make_residuals: Callable[[nn.Module, Any, nn.Module | None], Callable[[], Any]],
    *,
    steps: int,
    tol: float = 0.0,
    optimizer: LevenbergMarquardt | None = None,
    **options,
) -> list[WindowResult]:
    """Train on a sequence of windows, starting each from the previous solution.

    Args:
        model: network, updated in place from window to window.
        windows: descriptions passed to ``make_residuals``, e.g. ``(t0, t1)`` pairs in
            causal order.
        make_residuals: ``(model, window, previous) -> closure``. ``previous`` is the frozen
            network of the preceding window (``None`` for the first); use it for the
            initial condition.
        steps: maximum number of optimiser steps per window.
        tol: stop a window once the objective is below this value.
        optimizer: reuse an existing optimiser; otherwise one is built from ``options``.
    """
    if optimizer is not None and options:
        raise ValueError("pass either an optimizer or options for a new one, not both")
    opt = optimizer or LevenbergMarquardt(model, **options)
    damping = opt.damping
    results: list[WindowResult] = []
    for window in windows:
        previous = results[-1].model if results else None
        closure = make_residuals(model, window, previous)
        opt.reset(damping)
        history: list[StepInfo] = []
        for _ in range(steps):
            info = opt.step(closure)
            history.append(info)
            if info.loss <= tol or not info.accepted:
                break
        frozen = copy.deepcopy(model).requires_grad_(False)
        results.append(WindowResult(window, frozen, history))
    return results
