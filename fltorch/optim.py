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
import math
import warnings
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any, NamedTuple

import torch
from torch import Tensor, nn

from .jacobian import LinearTape, StructureError, autograd_jacobian, check_jacobian, stack_residuals

__all__ = ["DampedSystem", "LevenbergMarquardt", "StepInfo", "WindowResult", "fit_sequential"]


# A refinement round this small, relative to the solution, shows that a round removes all
# but this fraction of the error. What is left after it is then at the level of rounding.
REFINED = 1e-8
NOT_FINITE = "residual or Jacobian is not finite at the current parameters"


def _add_gram(G: Tensor, A: Tensor) -> Tensor:
    """Add ``A^T A`` to the lower triangle of ``G``, in place.

    Entries above the diagonal are undefined afterwards. Skipping most of them saves up to
    half of the work, which ``A.mT @ A`` does not.
    """
    n = A.shape[1]
    size = n if n <= 512 else max(256, -(-n // 8))
    for i in range(0, n, size):
        G[i:, i : i + size] += A[:, i:].mT @ A[:, i : i + size]
    return G


def _mirror(G: Tensor) -> Tensor:
    """Copy the lower triangle of ``G`` to the upper one, in place."""
    n, size = G.shape[0], 512
    for i in range(0, n, size):
        j = min(i + size, n)
        G[i:j, j:] = G[j:, i:j].mT
        G[i:j, i:j] = G[i:j, i:j].tril() + G[i:j, i:j].tril(-1).mT
    return G


def _cholesky(G: Tensor, shift: float) -> Tensor | None:
    """Factor of ``G + shift I``, or ``None`` if that is not positive definite."""
    H = G.clone()
    H.diagonal().add_(shift)
    L, info = torch.linalg.cholesky_ex(H)
    return L if info.item() == 0 else None


def _cholesky_solve(L: Tensor, b: Tensor) -> Tensor:
    return torch.cholesky_solve(b.unsqueeze(1), L).squeeze(1)


def _refined_solve(G: Tensor, matvec: Callable, b: Tensor, damping: float) -> Tensor | None:
    """Solve ``(G + damping I) z = b`` by Cholesky, refined with ``matvec(z) = G z``."""
    L = _cholesky(G, damping)
    if L is None:
        return None
    z = _cholesky_solve(L, b)
    for _ in range(2):
        dz = _cholesky_solve(L, b - matvec(z) - damping * z)
        z = z + dz
        if (dz.norm() <= REFINED * z.norm()).item():
            break
    return z


def _is_finite(t: Tensor) -> bool:
    # A finite sum proves finite entries; a sum that overflows does not disprove them.
    return bool(torch.isfinite(t.sum()).item() or torch.isfinite(t).all().item())


class _MixedSolver:
    """Solves ``(F^T F + lambda I) z = b`` in ``float64`` from ``float32`` factorisations.

    The factors only precondition conjugate gradients whose residuals are computed in
    ``float64``, so they affect the iteration count and not the result. :meth:`solve`
    returns ``None`` when the iteration does not converge.

    ``float32`` cannot resolve a damping below ``shift``, about ``1e-7 ||F||^2``. The first
    factor ``W`` is therefore the inverse root of ``F^T F + shift I``, and the second factor
    is that of ``W^T (F^T F + lambda I) W``, which is well conditioned.

    With ``tolerance > 0`` the first factor alone is used, and the iteration stops once the
    error has been reduced by that factor, or after ``MAX_ITERATIONS``.
    """

    MAX_ITERATIONS = 60  # typically 4 to 12 are needed

    def __init__(self, F: Tensor, tolerance: float = 0.0):
        self.F, self.tolerance = F, tolerance
        self.scale = (
            torch.stack(torch.aminmax(F)).abs().max().item()
        )  # keeps squares inside the float32 range
        self.usable = 0 < self.scale < math.inf
        if self.usable:
            self.G = self._gram()
            self.shift = torch.finfo(torch.float32).eps * self.G.diagonal().sum().item()
            self._outer: tuple[Tensor, Tensor, Tensor] | None = None

    def _gram(self, W: Tensor | None = None) -> Tensor:
        """``float32`` Gram matrix of ``F`` or ``F W``; the temporaries stay below its size."""
        n = self.F.shape[1]
        G = torch.zeros(n, n, dtype=torch.float32, device=self.F.device)
        for rows in self.F.split(max(n, 1024)):
            rows = rows.float().div_(self.scale)
            _add_gram(G, rows if W is None else rows @ W)
        return G

    def _preconditioner(self, damping: float) -> Callable[[Tensor], Tensor] | None:
        damping = damping / self.scale**2
        if self.tolerance > 0 or damping > 3 * self.shift:
            L = _cholesky(self.G, max(damping, self.shift) if self.tolerance > 0 else damping)
            return None if L is None else lambda v: _cholesky_solve(L, v.float()).to(v.dtype)
        if self._outer is None:
            L = _cholesky(self.G, self.shift)
            if L is None:
                return None
            eye = torch.eye(L.shape[0], dtype=L.dtype, device=L.device)
            W = torch.linalg.solve_triangular(L, eye, upper=False).mT
            self._outer = W, self._gram(W), _add_gram(torch.zeros_like(eye), W)
        W, B, C = self._outer
        L = _cholesky(B + damping * C, 0.0)
        return None if L is None else lambda v: (W @ _cholesky_solve(L, W.mT @ v.float())).to(v.dtype)

    def solve(self, matvec: Callable[[Tensor], Tensor], b: Tensor, damping: float) -> Tensor | None:
        M = self._preconditioner(damping)
        if M is None:
            return None
        if self.tolerance > 0:
            z, _ = self._cg(matvec, M, b, damping, self.MAX_ITERATIONS, self.tolerance)
            return z if _is_finite(z) else None
        z, budget = self._cg(matvec, M, b, damping, self.MAX_ITERATIONS)
        while budget > 0:
            dz, budget = self._cg(matvec, M, b - matvec(z) - damping * z, damping, budget)
            z = z + dz
            change = (dz.norm() / z.norm()).item()
            if change <= REFINED:
                return z
            if not math.isfinite(change):
                return None
        return None

    @staticmethod
    def _cg(matvec, M, res: Tensor, damping: float, budget: int, tol: float = 1e-12) -> tuple[Tensor, int]:
        """Preconditioned conjugate gradients from zero; also returns the unused budget."""
        z = torch.zeros_like(res)
        y = M(res)
        p, rho = y, torch.dot(res, y)
        target = tol**2 * rho
        for k in range(1, budget + 1):
            budget -= 1
            q = matvec(p) + damping * p
            alpha = rho / torch.dot(p, q)
            z = z + alpha * p
            res = res - alpha * q
            y = M(res)
            rho, previous = torch.dot(res, y), rho
            if k % 2 == 0 and not (rho > target).item():  # each check waits for the GPU
                break
            p = y + (rho / previous) * p
        return z, budget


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
        mixed_precision: factorise in ``float32`` and recover ``float64`` accuracy by
            iteration, falling back to a ``float64`` factorisation if that does not
            converge. ``None`` enables it where it pays off: large ``float64`` systems on a GPU.
        tolerance: relative accuracy of the mixed-precision solution; 0 iterates to rounding.

    The Gram matrix is formed once, so a rejected step costs one Cholesky factorisation.
    """

    def __init__(
        self,
        J: Tensor,
        r: Tensor,
        scale: Tensor | None = None,
        method: str = "auto",
        mixed_precision: bool | None = None,
        tolerance: float = 0.0,
    ):
        if method not in ("auto", "exact", "woodbury"):
            raise ValueError(f"unknown method {method!r}")
        if method == "auto":
            method = "exact" if J.shape[1] <= J.shape[0] else "woodbury"
        self.method = method
        self.r = r
        self.inv_sqrt = None if scale is None else scale.rsqrt()
        self.J = J if scale is None else J * self.inv_sqrt
        self.rhs = -(self.J.mT @ r) if method == "exact" else -r
        self._factor = self.J if method == "exact" else self.J.mT  # the Gram matrix is F^T F
        self._lower: Tensor | None = None
        self._mixed = None
        if mixed_precision is None:
            # Below about 1e9 operations the float64 Gram matrix is as fast.
            mixed_precision = J.is_cuda and self.rhs.numel() * J.numel() > 1e9
        if mixed_precision and J.dtype == torch.float64:
            solver = _MixedSolver(self._factor, tolerance)
            self._mixed = solver if solver.usable else None

    def _gram_lower(self) -> Tensor:
        if self._lower is None:
            n = self.rhs.numel()
            self._lower = _add_gram(self.J.new_zeros(n, n), self._factor)
        return self._lower

    @property
    def gram(self) -> Tensor:
        """The undamped system matrix, ``P x P`` or ``M x M``."""
        return _mirror(self._gram_lower().clone())

    def _matvec(self, z: Tensor) -> Tensor:
        return self._factor.mT @ (self._factor @ z)

    def _solve(self, damping: float) -> Tensor | None:
        if self._mixed is not None:
            z = self._mixed.solve(self._matvec, self.rhs, damping)
            if z is not None:
                return z
            self._mixed = None
        # Refining against J itself matters: the rounding error in the Gram matrix is what
        # separates the two formulations at small damping.
        return _refined_solve(self._gram_lower(), self._matvec, self.rhs, damping)

    def solve(self, damping: float) -> tuple[Tensor, float] | None:
        """Step and predicted decrease of ``||r||^2``; ``None`` if not positive definite."""
        z = self._solve(damping)
        if z is None:
            return None
        y = z if self.method == "exact" else self.J.mT @ z
        predicted = torch.dot(self.r, self.r) - (self.r + self.J @ y).square().sum()
        step = y if self.inv_sqrt is None else y * self.inv_sqrt
        return (step, predicted.item()) if _is_finite(step) else None


class _NormalEquations:
    """The ``P x P`` system of :class:`DampedSystem` from ``J^T J`` and ``J^T r`` alone.

    ``gram`` holds the lower triangle and is overwritten.
    """

    def __init__(self, gram: Tensor, gradient: Tensor, scale: Tensor | None = None):
        self.inv_sqrt = None if scale is None else scale.rsqrt()
        if scale is not None:
            gram.mul_(self.inv_sqrt).mul_(self.inv_sqrt.unsqueeze(1))
            gradient = gradient * self.inv_sqrt
        self.gram, self.rhs = _mirror(gram), -gradient

    def solve(self, damping: float) -> tuple[Tensor, float] | None:
        y = _refined_solve(self.gram, self.gram.mv, self.rhs, damping)
        if y is None:
            return None
        # ||r||^2 - ||r + J y||^2, simplified with the equation that y solves.
        predicted = torch.dot(self.rhs, y) + damping * torch.dot(y, y)
        step = y if self.inv_sqrt is None else y * self.inv_sqrt
        return (step, predicted.item()) if _is_finite(step) else None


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
            at most 64 parameters outside ``nn.Linear`` layers. ``"autograd"`` assumes nothing
            but runs one backward pass per residual. ``"auto"`` tries the former, checks it
            against autograd on the first step, and falls back with a warning.
        max_trials: damping increases to try before giving up on a step.
        min_damping, max_damping: bounds on :math:`\lambda`.
        solve_dtype: precision of the linear algebra. Forming ``J^T J`` squares the
            condition number, so ``float64`` is the default even for ``float32`` networks.
        mixed_precision: passed to :class:`DampedSystem`; affects speed, not accuracy.
        tolerance: relative accuracy of the linear solves of :meth:`step` in mixed precision.
            Exact steps are wasted when the points change from step to step; ``1e-3`` with a
            ``float32`` network is then two to three times faster on a GPU.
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
        mixed_precision: bool | None = None,
        tolerance: float = 0.0,
    ):
        if scaling not in ("marquardt", "identity"):
            raise ValueError(f"unknown scaling {scaling!r}")
        if solver not in ("auto", "exact", "woodbury"):
            raise ValueError(f"unknown solver {solver!r}")
        if jacobian not in ("auto", "layerwise", "autograd"):
            raise ValueError(f"unknown jacobian mode {jacobian!r}")
        if not 0 <= tolerance < 1:
            raise ValueError("tolerance must lie in [0, 1)")
        if not 0 < min_damping <= damping <= max_damping:
            raise ValueError("need 0 < min_damping <= damping <= max_damping")
        self.model = model
        self.params = [p for p in model.parameters() if p.requires_grad]
        if not self.params:
            raise ValueError("model has no trainable parameters")
        self.num_params = sum(p.numel() for p in self.params)
        self.scaling, self.solver, self.jacobian = scaling, solver, jacobian
        self.max_trials, self.solve_dtype = max_trials, solve_dtype
        self.mixed_precision, self.tolerance = mixed_precision, tolerance
        self.min_damping, self.max_damping = min_damping, max_damping
        self.damping = damping
        self._growth = 2.0
        self._diag: Tensor | None = None
        self._verified = False
        self._counts: dict[Any, int] = {}  # points per block in the last chunked evaluation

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
        with torch.enable_grad(), LinearTape(self.model, self.params) as tape:
            result = self._differentiate(tape, self._normalize(self._blocks(residuals())))
        self._verified = True
        return result

    def _differentiate(self, tape: LinearTape, blocks: list[Tensor]) -> tuple[Tensor, Tensor]:
        r = stack_residuals(blocks)
        if self.jacobian != "autograd":
            try:
                J = tape.jacobian(blocks)
                if not self._verified:
                    self._verify(J, r)
                return r.detach(), J
            except StructureError as err:
                if self.jacobian == "layerwise":
                    raise
                warnings.warn(f"using the slower autograd Jacobian: {err}", stacklevel=4)
                self.jacobian = "autograd"
        return r.detach(), autograd_jacobian(r, self.params)

    def _verify(self, J: Tensor, r: Tensor) -> None:
        error = check_jacobian(J, r, self.params)
        if not error < torch.finfo(r.dtype).eps ** 0.5:
            raise StructureError(
                f"layerwise Jacobian disagrees with autograd (relative error {error:.1e}); "
                "some residual row depends on more than its own point"
            )

    def _objective(self, residuals: Callable[[], Any]) -> float:
        # Residuals that differentiate internally need a graph even at trial points.
        with torch.set_grad_enabled(self.jacobian == "autograd"):
            r = stack_residuals(self._normalize(self._blocks(residuals())))
        return r.detach().to(self.solve_dtype).square().sum().item()

    # -- the same, accumulated over chunks of points --------------------------
    def _chunk(self, out) -> dict[Any, Tensor]:
        """Non-empty blocks of one chunk by name, or by position for a tensor or sequence."""
        named = out.items() if isinstance(out, Mapping) else enumerate(self._blocks(out))
        blocks = dict(named)
        if any(b.ndim == 0 for b in blocks.values()):
            raise ValueError("each residual block needs a leading axis over points")
        return {k: b for k, b in blocks.items() if b.shape[0] > 0}

    def _objective_chunked(self, chunks: Callable[[], Iterable[Any]]) -> float:
        sums: dict[Any, Tensor] = {}
        counts: dict[Any, int] = {}
        with torch.set_grad_enabled(self.jacobian == "autograd"):
            for out in chunks():
                for k, b in self._chunk(out).items():
                    square = stack_residuals([b]).detach().to(self.solve_dtype).square().sum()
                    sums[k] = sums[k] + square if k in sums else square
                    counts[k] = counts.get(k, 0) + b.shape[0]
        if not counts:
            raise ValueError("the residual chunks contain no points")
        self._counts = counts
        return sum(sums[k] / counts[k] for k in sums).item()

    def _accumulate(self, chunks: Callable[[], Iterable[Any]]) -> tuple[Tensor, Tensor, Tensor]:
        """``J^T J`` (lower triangle), ``J^T r`` and ``||r||^2``, one chunk of ``J`` at a time."""
        # The mean of a block needs its number of points before the last chunk is seen. Try
        # that of the previous evaluation, and count again if it has changed.
        if self._counts and (result := self._accumulate_with(self._counts, chunks)):
            return result
        self._objective_chunked(chunks)
        if result := self._accumulate_with(self._counts, chunks):
            return result
        raise ValueError("the number of residual points differs between calls of the closure")

    def _accumulate_with(self, expected: dict[Any, int], chunks) -> tuple[Tensor, Tensor, Tensor] | None:
        """:meth:`_accumulate` for known block sizes; ``None`` if they turn out to be wrong."""
        P, device = self.num_params, self.params[0].device
        G = torch.zeros(P, P, dtype=self.solve_dtype, device=device)
        g, loss = G.new_zeros(P), G.new_zeros(())
        left = dict(expected)
        with torch.enable_grad(), LinearTape(self.model, self.params) as tape:
            for out in chunks():
                blocks = self._chunk(out)
                del out
                for k, b in blocks.items():
                    left[k] = left.get(k, 0) - b.shape[0]
                    if left[k] < 0:
                        return None
                if blocks:
                    scaled = [b / expected[k] ** 0.5 for k, b in blocks.items()]
                    r, J = self._differentiate(tape, scaled)
                    r, J = r.to(self.solve_dtype), J.to(self.solve_dtype)
                    _add_gram(G, J)
                    g += J.mT @ r
                    loss += torch.dot(r, r)
                    del scaled, r, J, b
                del blocks  # free this chunk before the next one is evaluated
                tape.clear()
        self._verified = True  # every chunk was checked
        return None if any(left.values()) else (G, g, loss)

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

    def _scale(self, diag: Tensor) -> Tensor:
        """Marquardt's ``D`` from the current ``diag(J^T J)``."""
        self._diag = diag if self._diag is None else torch.maximum(self._diag, diag)
        top = self._diag.max()
        # Parameters without influence on r still need a positive entry.
        return self._diag.clamp_min(1e-12 * top) if top > 0 else torch.ones_like(diag)

    def step(self, residuals: Callable[[], Any]) -> StepInfo:
        """Try steps with increasing damping until one lowers the objective."""
        r, J = self.linearize(residuals)
        r, J = r.to(self.solve_dtype), J.to(self.solve_dtype)
        loss = torch.dot(r, r).item()
        if not (_is_finite(r) and _is_finite(J)):
            raise FloatingPointError(NOT_FINITE)
        scale = None if self.scaling == "identity" else self._scale(J.square().sum(0))
        system = DampedSystem(J, r, scale, self.solver, self.mixed_precision, self.tolerance)
        return self._search(system, loss, lambda: self._objective(residuals))

    def step_chunked(self, residual_chunks: Callable[[], Iterable[Any]]) -> StepInfo:
        """:meth:`step` for many more points than parameters, without storing ``J``.

        Only ``J^T J`` and ``J^T r`` are kept, so memory is set by the chunk size and
        ``P^2`` instead of ``N * P``. Example::

            def chunks():
                for xb in x.split(1024):
                    yield fl.forward_laplacian(net, xb).lap - f(xb)

            opt.step_chunked(chunks)

        Args:
            residual_chunks: callable that returns a new iterable on every call. Each item
                has the form that the closure of :meth:`step` returns. Blocks are matched
                across chunks by key, or by position in a sequence; a chunk may leave blocks
                out. The mean of a block is taken over all of its points, so chunks of
                different size are weighted correctly.

        The step equals that of :meth:`step` with the ``P x P`` solver. Without ``J`` it
        cannot be refined beyond the rounding of ``J^T J``, which limits its relative
        accuracy to about ``eps * ||J||^2 / lambda`` in the worst case.

        The first call evaluates the residuals once more to count the points per block, and
        so does a call after the number of points has changed.
        """
        if self.solver == "woodbury":
            raise ValueError("step_chunked solves the P x P system; use solver='auto' or 'exact'")
        G, g, loss = self._accumulate(residual_chunks)
        diag = G.diagonal().clone()
        if not (_is_finite(loss) and _is_finite(g) and _is_finite(diag)):
            raise FloatingPointError(NOT_FINITE)
        system = _NormalEquations(G, g, None if self.scaling == "identity" else self._scale(diag))
        return self._search(system, loss.item(), lambda: self._objective_chunked(residual_chunks))

    def _search(self, system, loss: float, objective: Callable[[], float]) -> StepInfo:
        base = self._read()
        ratio, trials = float("nan"), 0
        try:
            while trials < self.max_trials:
                trials += 1
                solved = system.solve(self.damping)
                if solved is not None:
                    step, predicted = solved
                    self._write(base, step)
                    new = objective()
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
        self._counts = {}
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
