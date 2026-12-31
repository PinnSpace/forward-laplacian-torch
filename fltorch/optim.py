r"""Damped Gauss-Newton / Levenberg-Marquardt with trust-region control.

Each step minimises the linearised least-squares problem

.. math:: \min_\delta \|r + J\delta\|^2 + \lambda\, \delta^\top D\, \delta ,

that is ``(J^T J + lambda D) delta = -J^T r``. The same step follows from a system
in residual space through the push-through identity

.. math:: \delta = -D^{-1} J^\top (J D^{-1} J^\top + \lambda I)^{-1} r ,

which is cheaper whenever there are fewer residuals than parameters. With ``solver="cg"`` neither
matrix is formed: preconditioned conjugate gradients solve the first system approximately from
products with ``J`` and ``J^T``.
"""

from __future__ import annotations

import contextlib
import copy
import math
import warnings
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from typing import Any, NamedTuple

import torch
from torch import Tensor, nn

from .jacobian import (
    CotangentCache,
    LinearTape,
    StructureError,
    TapeOperator,
    _Call,
    autograd_jacobian,
    check_jacobian,
    stack_residuals,
)

__all__ = [
    "DampedSystem",
    "LevenbergMarquardt",
    "StepInfo",
    "WindowResult",
    "balance_blocks",
    "fit_sequential",
]


# A refinement round this small, relative to the solution, shows that a round removes all
# but this fraction of the error. What is left after it is then at the level of rounding.
REFINED = 1e-8
# Relative to the largest squared row of J: above it a float16 Gram matrix is a good preconditioner.
HALF_DAMPING = 1e-5
# Size of a float64 Jacobian above which step() does not store it if there are fewer residuals than
# parameters.
STREAM_BYTES = 64 * 2**20
# ... provided that its factors are smaller than this fraction of it. With many derivative channels
# they are not, and products with them then cost much more than those with the Jacobian.
STREAM_RATIO = 0.25
SINGLE_BYTES = 256 * 2**20  # the same for a float32 copy inside the solver for such problems
# Factors of J above this size, or a quarter of the GPU's memory, are not kept by
# step_chunked(solver="cg") but computed again for every product.
CHUNK_BYTES = 2**31
CG_BATCH_BYTES = 64 * 2**20  # maximum factor storage per group of CUDA chunks
# step(solver="cg") stores a float32 J on the GPU for its products if it has at least DENSE_ENTRIES
# entries, takes at most DENSE_BYTES and a quarter of the free memory, and enough products follow.
DENSE_BYTES = 256 * 2**20
DENSE_ENTRIES = 10**6
DENSE_ITERS = 6
KFAC_PARAMS = 4096  # cg_precond="auto" uses K-FAC from this number of parameters
NOT_FINITE = "residual or Jacobian is not finite at the current parameters"


def _add_gram(G: Tensor, A: Tensor) -> Tensor:
    """Add ``A^T A`` to the lower triangle of ``G``, in place.

    Entries above the diagonal are undefined afterwards. Large ``float64`` products run in
    ``float16`` on GPUs with tensor cores, at the accuracy of ``float64``.
    """
    if _tensor_cores_pay(A):
        exact = _TensorCoreGram(A.shape[1], A.device)
        if exact.add(A):
            return exact.add_to(G)
    return _add_gram_direct(G, A)


def _add_gram_direct(G: Tensor, A: Tensor) -> Tensor:
    """:func:`_add_gram` in the precision of ``A``.

    Skipping most entries above the diagonal saves up to half of the work, which ``A.mT @ A``
    does not.
    """
    n = A.shape[1]
    if n == 0 or A.shape[0] == 0:
        return G
    size = n if n <= 512 else max(256, -(-n // 8))
    for i in range(0, n, size):
        G[i:, i : i + size].addmm_(A[:, i:].mT, A[:, i : i + size])
    return G


# -- float64 Gram matrices from float16 products -------------------------------------
_tensor_cores: dict[int, bool] = {}


@contextlib.contextmanager
def _full_reduction() -> Iterator[None]:
    """Make ``float16`` matrix products add up in ``float32``, which PyTorch does not promise."""
    flags = torch.backends.cuda.matmul
    before = flags.allow_fp16_reduced_precision_reduction
    flags.allow_fp16_reduced_precision_reduction = False
    try:
        yield
    finally:
        flags.allow_fp16_reduced_precision_reduction = before


def _ozaki_supported(device: torch.device | str) -> bool:
    """Whether ``float16`` products on ``device`` are fast and add up integers below ``2^24`` exactly."""
    device = torch.device(device)
    if device.type != "cuda":
        return False
    index = torch.cuda.current_device() if device.index is None else device.index
    if index not in _tensor_cores:
        _tensor_cores[index] = torch.cuda.get_device_capability(index)[0] >= 7 and _probe(index)
    return _tensor_cores[index]


def _probe(index: int) -> bool:
    rows, top = _TensorCoreGram.ROWS, 2 ** (_TensorCoreGram.BITS - 1)
    # Column 0 reaches 2^24 exactly; the others need all bits below it.
    a = (torch.arange(rows * 16, device=f"cuda:{index}") * 7919 % (2 * top + 1) - top).view(rows, 16)
    a[:, 0] = top
    half = a.to(torch.float16)
    try:
        with _full_reduction():
            zero = torch.zeros(16, 16, dtype=torch.float32, device=half.device)
            product = torch.mm(half.mT, half, out_dtype=torch.float32)
            total = torch.addmm(zero, half.mT, half, out_dtype=torch.float32, alpha=0.5, out=zero)
    except (TypeError, RuntimeError):  # not in this version of PyTorch
        return False
    exact = a.double().mT @ a.double()
    return torch.equal(product.double(), exact) and torch.equal(total.double(), exact / 2)


def _tensor_cores_pay(A: Tensor) -> bool:
    if not A.is_cuda or A.dtype != torch.float64 or A.shape[0] < 256 or A.shape[1] < 512:
        return False
    return A.shape[0] * A.shape[1] ** 2 >= 1e9 and _ozaki_supported(A.device)


def _power_of_two(e: Tensor) -> Tensor:
    """``2^e`` in ``float64`` for integers ``-1022 <= e <= 1023``, exactly."""
    return ((e.long() + 1023) << 52).view(torch.float64)


class _TensorCoreGram:
    r"""Sum of Gram matrices ``A^T A`` in ``float64`` accuracy from ``float16`` products.

    Consumer GPUs multiply ``float16`` matrices about a hundred times faster than ``float64``
    ones. This is the error-free splitting of Ozaki et al. (2012): with columns scaled by powers
    of two to at most ``1/2``,

    .. math:: A = \sum_{i<4} 2^{-8(i+1)} D_i + 2^{-32} R, \qquad |D_i| \le 128, \; |R| \le 1/2,

    with integer matrices ``D_i``. Over at most 1024 rows no partial sum of ``D_i^T D_j`` exceeds
    ``2^24``, so ``float32`` accumulates it without rounding. The six products of weight above
    ``2^-48`` are added up in ``float64``. All others, and those with ``R``, are smaller than the
    leading one by ``2^-32``, so that the rounding of ``float32`` is ``2^-56`` relative to it.

    Args:
        n: number of columns.
        headroom: bits by which columns may grow between two calls of :meth:`add` at no cost.
    """

    BITS, DIGITS, ROWS = 8, 4, 1024  # ROWS * (2^(BITS - 1))^2 = 2^24
    MAX_EXPONENT = 900

    def __init__(self, n: int, device: torch.device, headroom: int = 0):
        self.n, self.headroom = n, headroom
        padded = -(-n // 8) * 8  # tensor cores of the Turing generation need multiples of 8
        # Half of the scaled sum: the result is H + H^T.
        self.H = torch.zeros(padded, padded, dtype=torch.float64, device=device)
        self.exponent: Tensor | None = None

    def add(self, A: Tensor) -> bool:
        """Add ``A^T A``; False, and nothing is added, if its entries are not finite or too extreme."""
        limit = self.MAX_EXPONENT
        peak = torch.linalg.vector_norm(A, ord=math.inf, dim=0)
        zero = peak == 0
        e = torch.frexp(peak)[1] + 1  # |A| 2^-e <= 1/2
        old = self.exponent
        finite, top, bottom, grown = _to_host(
            torch.isfinite(peak).all().double(),
            e.max().double(),
            e.masked_fill(zero, 0).min().double(),
            (torch.zeros_like(peak) if old is None else (e.masked_fill(zero, -limit) > old).double()).max(),
        )
        if not finite or top > limit or bottom < -limit:
            return False
        e = (e + self.headroom).masked_fill(zero, -limit)
        if old is None:
            self.exponent = e
        elif grown:
            self.exponent = torch.where(e - self.headroom > old, e, old)
            factor = torch.ones(self.H.shape[0], dtype=torch.float64, device=A.device)
            factor[: self.n] = _power_of_two((old - self.exponent).clamp_min(-1022))
            self.H.mul_(factor).mul_(factor.unsqueeze(1))
        inverse = _power_of_two(-self.exponent)
        with _full_reduction():
            for rows in A.split(self.ROWS):
                self._add_rows(rows, inverse)
        return True

    def _add_rows(self, A: Tensor, inverse: Tensor) -> None:
        bits, m = self.BITS, self.DIGITS
        shape = -(-A.shape[0] // 8) * 8, self.H.shape[0]
        u = A.new_zeros(shape)
        torch.mul(A, inverse, out=u[: A.shape[0], : A.shape[1]])
        lead = u.float()
        D = torch.empty(m, *shape, dtype=torch.float16, device=A.device)
        # Two digits at a time fit into float32, which moves half as much memory. Rounding to
        # float32 first leaves |u| <= 1/2 + 2^-10, and the next digits stay within 2^(bits - 1).
        pair, high = torch.empty_like(lead), torch.empty_like(lead)
        for i in range(0, m, 2):
            pair.copy_(u.mul_(4.0**bits)).round_()
            u.sub_(pair)
            D[i].copy_(torch.mul(pair, 2.0**-bits, out=high).round_())
            D[i + 1].copy_(pair.sub_(high, alpha=2.0**bits))
        del pair, high
        rest = u.float()
        del u
        # A^T R in place of (A - R/2)^T R: the difference is below 2^-64.
        tail = lead.mT @ rest
        del lead, rest
        tail_weight = 2.0 ** (-bits * m)
        for i in range(m):
            for j in range(i, m):
                weight = 2.0 ** (-bits * (i + j + 2)) * (0.5 if i == j else 1.0)
                a, b = D[i].mT, D[j]
                if i + j < m:
                    self.H.add_(torch.mm(a, b, out_dtype=torch.float32), alpha=weight)
                else:
                    alpha = weight / tail_weight
                    torch.addmm(tail, a, b, out_dtype=torch.float32, alpha=alpha, out=tail)
        self.H.add_(tail, alpha=tail_weight)

    def _lower(self) -> Iterator[tuple[int, int, Tensor]]:
        """Blocks ``[i:, i:j]`` of the result, in an order that allows to overwrite ``H`` with them."""
        n, H, scale = self.n, self.H, _power_of_two(self.exponent)
        for i in range(0, n, 512):
            j = min(i + 512, n)
            yield i, j, (H[i:n, i:j] + H[i:j, i:n].mT).mul_(scale[i:].unsqueeze(1)).mul_(scale[i:j])

    def add_to(self, G: Tensor) -> Tensor:
        """Add the sum to the lower triangle of ``G``."""
        for i, j, block in self._lower():
            G[i:, i:j] += block
        return G

    def result(self) -> Tensor:
        """The sum in the lower triangle of a matrix that reuses the memory; ends the summation."""
        for i, j, block in self._lower():
            self.H[i : self.n, i:j] = block
        return self.H[: self.n, : self.n]


class _GramSum:
    """Accumulates ``A^T A`` over several ``A`` with one ``n x n`` buffer in the usual case."""

    def __init__(self, n: int, dtype: torch.dtype, device: torch.device):
        self.n, self.dtype, self.device = n, dtype, device
        self._direct: Tensor | None = None
        self._exact: _TensorCoreGram | None = None

    def add(self, A: Tensor) -> None:
        if _tensor_cores_pay(A):
            if self._exact is None:
                self._exact = _TensorCoreGram(self.n, self.device, headroom=1)
            if self._exact.add(A):
                return
        if self._direct is None:
            self._direct = torch.zeros(self.n, self.n, dtype=self.dtype, device=self.device)
        _add_gram_direct(self._direct, A)

    def lower(self) -> Tensor:
        """The sum in the lower triangle; the upper one is undefined. Call it once, at the end."""
        if self._exact is not None and self._exact.exponent is not None:
            if self._direct is None:
                return self._exact.result()
            return self._exact.add_to(self._direct)
        if self._direct is None:
            return torch.zeros(self.n, self.n, dtype=self.dtype, device=self.device)
        return self._direct


def _add_gram_half(G: Tensor, A: Tensor) -> Tensor:
    """:func:`_add_gram` for ``float32`` with ``A`` rounded to ``float16``, for preconditioners.

    The entries of ``A`` should not exceed 1 by much.
    """
    m, n = A.shape
    if n == 0 or m == 0:
        return G
    rows, columns = -(-m // 8) * 8, -(-n // 8) * 8
    if A.stride(0) < A.stride(1):  # keep the memory layout: transposing costs more than converting
        h = A.new_zeros(columns, rows, dtype=torch.float16).mT
    else:
        h = A.new_zeros(rows, columns, dtype=torch.float16)
    h[:m, :n] = A
    size = columns if n <= 512 else max(256, -(-n // 64) * 8)
    for i in range(0, n, size):
        a, b = h[:, i:].mT, h[:, i : i + size]
        if n == columns:
            target = G[i:, i : i + size]
            torch.addmm(target, a, b, out_dtype=torch.float32, out=target)
        else:
            G[i:, i : i + size] += torch.mm(a, b, out_dtype=torch.float32)[: n - i, : n - i]
    return G


def _times_upper(A: Tensor, W: Tensor) -> Tensor:
    """``A W`` for an upper triangular ``W``, without most of the products with its zeros."""
    n, out = W.shape[0], torch.empty_like(A)
    size = max(256, -(-n // 8))
    for i in range(0, n, size):
        j = min(i + size, n)
        torch.mm(A[:, :j], W[:j, i:j], out=out[:, i:j])
    return out


def _mirror(G: Tensor) -> Tensor:
    """Copy the lower triangle of ``G`` to the upper one, in place."""
    n, size = G.shape[0], 512
    for i in range(0, n, size):
        j = min(i + size, n)
        G[i:j, j:] = G[j:, i:j].mT
        G[i:j, i:j] = G[i:j, i:j].tril() + G[i:j, i:j].tril(-1).mT
    return G


def _cholesky(G: Tensor, shift: float | Tensor) -> Tensor | None:
    """Factor of ``G + diag(shift)``, or ``None`` if that is not positive definite."""
    H = G.clone()
    H.diagonal().add_(shift)
    L, info = torch.linalg.cholesky_ex(H)
    return L if info.item() == 0 else None


def _cholesky_solve(L: Tensor, b: Tensor) -> Tensor:
    return torch.cholesky_solve(b.unsqueeze(1), L).squeeze(1)


class _Memo:
    """Keeps what was last computed for a damping, for a second solve with the same matrix.

    Off by default, because a factor takes as much memory as the matrix.
    """

    def __init__(self):
        self.enabled, self.damping, self.values = False, None, {}

    def __call__(self, name: str, damping: float, compute: Callable[[], Any]) -> Any:
        if not self.enabled:
            return compute()
        if damping != self.damping:
            self.damping, self.values = damping, {}
        if name not in self.values:
            self.values[name] = compute()
        return self.values[name]


def _refined_solve(
    G: Tensor, matvec: Callable, b: Tensor, damping: float, memo: _Memo | None = None
) -> Tensor | None:
    """Solve ``(G + damping I) z = b`` by Cholesky, refined with ``matvec(z) = G z``."""
    L = (memo or _Memo())("cholesky", damping, lambda: _cholesky(G, damping))
    if L is None:
        return None
    z = _cholesky_solve(L, b)
    for _ in range(2):
        dz = _cholesky_solve(L, b - matvec(z) - damping * z)
        z = z + dz
        if (dz.norm() <= REFINED * z.norm()).item():
            break
    return z


def _is_finite(t: Tensor, total: float | None = None) -> bool:
    """Whether all entries are finite; ``total`` is ``t.sum()`` if it is known already."""
    # A finite sum proves finite entries; a sum that overflows does not disprove them.
    total = t.sum().item() if total is None else total
    return math.isfinite(total) or bool(torch.isfinite(t).all().item())


def _to_host(*scalars: Tensor) -> list[float]:
    """Values of several scalars for one synchronisation with the GPU."""
    return torch.stack(scalars).tolist()


class _MixedSolver:
    """Solves ``(F^T F + lambda I) z = b`` in ``float64`` from ``float32`` factorisations.

    The factors only precondition conjugate gradients whose residuals are computed in
    ``float64``, so they affect the iteration count and not the result. :meth:`solve`
    returns ``None`` when the iteration does not converge.

    The Gram matrix ``G_eq`` is that of ``F`` with columns scaled to norm one, because the
    rounding errors of ``float32`` would otherwise swamp the small columns. The first level
    factorises ``G_eq + L`` with the scaled damping ``L``. If that is too small for ``float32`` to
    resolve, the second takes the inverse root ``W`` of ``G_eq + L + shift I`` and factorises
    ``W^T (G_eq + L) W``, which is well conditioned.

    With ``tolerance > 0`` the iteration stops once the error has been reduced by that factor,
    or after ``MAX_INEXACT`` iterations.
    """

    MAX_ITERATIONS, MAX_INEXACT = 32, 60  # typically 4 to 8 are needed
    MAX_OUTER = 20  # further iterations on the second level
    PATIENCE, PATIENCE_OUTER = 12, 8  # iterations by which the error has to be down by 10
    SHIFTS, OUTER_SHIFTS = (1e-6, 1e-5, 1e-4), (1e-4, 1e-3)
    FIRST, LATER = 1e-12, 1e-4  # tolerances of conjugate gradients: the first run, and corrections
    BLOCK = 4  # iterations between two synchronisations with the GPU

    def __init__(self, F: Tensor, tolerance: float = 0.0):
        self.F = F
        self._equilibrate(torch.linalg.vector_norm(F, dim=0), tolerance)
        if self.usable:
            # Only for a loose tolerance are the errors of float16 never worth an iteration.
            half = tolerance >= 1e-2 and F.shape[0] >= 4096 and _ozaki_supported(F.device)
            self.G_eq = self._gram(half=half)

    def _equilibrate(self, norms: Tensor, tolerance: float) -> None:
        """Set the scale of every column from their norms."""
        self.tolerance = tolerance
        self.s_rel = (norms / norms.max()).clamp_min(1e-8).reciprocal()  # in [1, 1e8]
        self.gscale, self.s_max = _to_host(norms.max(), self.s_rel.max())
        self.usable = 1e-100 < self.gscale < 1e100
        self._outer: tuple[Tensor, Tensor, Tensor] | None = None
        self.memo = _Memo()

    def _rows(self) -> Iterator[Tensor]:
        """Rows of ``F`` in ``float32`` with equilibrated columns, some at a time."""
        scale = self.s_rel / self.gscale
        for rows in self.F.split(max(self.F.shape[1], 1024)):
            # Straight into float32, without a float64 product in between.
            yield torch.mul(rows, scale, out=torch.empty_like(rows, dtype=torch.float32))

    def _gram(self, W: Tensor | None = None, half: bool = False) -> Tensor:
        """``float32`` Gram matrix of the equilibrated ``F``, or of ``F W`` with triangular ``W``."""
        n = self.s_rel.numel()
        G = torch.zeros(n, n, dtype=torch.float32, device=self.s_rel.device)
        add = _add_gram_half if half else _add_gram_direct
        for rows in self._rows():
            add(G, rows if W is None else _times_upper(rows, W))
        return G

    def _level1(self, damping: float) -> Callable[[Tensor], Tensor] | None:
        """Preconditioner from a Cholesky factor of ``G_eq`` plus the scaled damping."""
        lam = damping / self.gscale**2
        top = lam * self.s_max**2
        alpha = 1.0 if top <= 1e28 else 1e12 / top  # stay inside the float32 range
        G = self.G_eq if alpha == 1.0 else self.G_eq * alpha
        diagonal = alpha * lam * self.s_rel.square()
        # The factor of a shifted matrix is good enough for a few digits only.
        for shift in (0.0, *self.SHIFTS) if self.tolerance > 0 else (0.0,):
            L = _cholesky(G, (diagonal + alpha * shift).float())
            if L is not None:
                right, left = self.s_rel, self.s_rel * (alpha / self.gscale**2)
                return lambda v: left * _cholesky_solve(L, (right * v).float()).to(v.dtype)
        return None

    def _level2(self, damping: float) -> Callable[[Tensor], Tensor] | None:
        """Preconditioner that also resolves a damping below the rounding errors of ``G_eq``."""
        lam = damping / self.gscale**2
        for _ in range(2):  # W serves other values of the damping too, unless they are very different
            fresh = self._outer is None
            if fresh:
                self._outer = self._inverse_root(lam)
            if self._outer is None:
                return None
            W, B, C = self._outer
            L = _cholesky(B + lam * C, 0.0)
            if L is not None or fresh:
                break
            self._outer = None
        if L is None:
            return None
        right, left = self.s_rel, self.s_rel / self.gscale**2
        return lambda v: left * (W @ _cholesky_solve(L, W.mT @ (right * v).float())).to(v.dtype)

    def _inverse_root(self, lam: float) -> tuple[Tensor, Tensor, Tensor] | None:
        """``W``, ``W^T G_eq W`` and ``W^T diag(s_rel)^2 W``; the last two as lower triangles."""
        for shift in self.OUTER_SHIFTS:
            L = _cholesky(self.G_eq, (lam * self.s_rel.square() + shift).float())
            if L is not None:
                eye = torch.eye(L.shape[0], dtype=L.dtype, device=L.device)
                W = torch.linalg.solve_triangular(L, eye, upper=False).mT.contiguous()
                C = _add_gram_direct(eye.zero_(), self.s_rel.float().unsqueeze(1) * W)
                return W, self._gram(W), C
        return None

    def _accuracy(self, damping: float) -> float:
        """Relative error of ``z`` to aim for."""
        return 3e-13

    def _operator(self, matvec: Callable[[Tensor], Tensor]) -> Callable[[Tensor], Tensor]:
        """What conjugate gradients multiply with; residuals between their runs use ``matvec``."""
        return matvec

    def solve(self, matvec: Callable[[Tensor], Tensor], b: Tensor, damping: float) -> Tensor | None:
        size = b.norm()
        size = torch.where(size > 0, size, torch.ones_like(size))
        z = self._solve(matvec, b / size, damping)
        return None if z is None else z * size

    def _solve(self, matvec, b: Tensor, damping: float) -> Tensor | None:
        operator = self._operator(matvec)
        if self.tolerance > 0:
            for level in (self._level1, self._level2):
                M = self.memo(level.__name__, damping, lambda level=level: level(damping))
                if M is None:
                    continue
                z, _, converged = self._cg(
                    operator, M, b, M(b), damping, self.MAX_INEXACT, None, self.tolerance, 2
                )
                if converged and _is_finite(z):
                    return z
            return None
        z, res = torch.zeros_like(b), b
        accuracy = self._accuracy(damping)
        # Rounding of the float64 residuals changes z by up to this much, however often it is refined.
        floor = 8 * torch.finfo(b.dtype).eps * self.gscale**2 / damping
        floor = min(floor, 1e-6) if floor > 1e-7 else 0.0
        for level, budget, patience in (
            (self._level1, self.MAX_ITERATIONS, self.PATIENCE),
            (self._level2, self.MAX_OUTER, self.PATIENCE_OUTER),
        ):
            M = self.memo(level.__name__, damping, lambda level=level: level(damping))
            if M is None:
                continue
            y, previous, tol = M(res), math.inf, self.FIRST
            while budget > 0:
                dz, used, converged = self._cg(
                    operator, M, res, y, damping, budget, patience, tol, self.BLOCK
                )
                budget -= used
                z = z + dz
                size, change = _to_host(z.norm(), dz.norm())
                if not math.isfinite(size + change) or size == 0:
                    return None
                stuck = not converged
                if converged and previous < math.inf:
                    # What a run leaves is given by its tolerance, or by the errors of the operator.
                    error = change * max(tol, change / previous)
                    if error <= accuracy * size or change <= floor * size:
                        return z
                    stuck = change > 0.1 * previous
                    if stuck and change <= REFINED * size:  # down to rounding
                        return z
                    tol = min(max(self.LATER, 0.1 * accuracy * size / error), 1e-3)
                else:
                    tol = self.LATER
                previous = change
                res = b - matvec(z) - damping * z
                if stuck:  # the next level goes on from here
                    break
                y = M(res)
                if (y.norm() <= max(1e-3 * REFINED, floor) * z.norm()).item():
                    return z + y
        return None

    @staticmethod
    def _cg(
        matvec,
        M,
        res: Tensor,
        y: Tensor,
        damping: float,
        budget: int,
        patience: int | None,
        tol: float,
        block: int,
    ) -> tuple[Tensor, int, bool]:
        """Preconditioned conjugate gradients from zero, with ``y = M(res)``.

        Returns the solution, the number of iterations, and whether the error went down by
        ``tol``. Gives up early if it is not down by 10 after ``patience`` iterations, or if the
        last ``block`` iterations show that the budget will not do. The GPU is waited for once
        per block; iterations after convergence change nothing.
        """
        z = torch.zeros_like(res)
        p, rho = y, torch.dot(res, y)
        start, one = rho, torch.ones_like(rho)
        target = tol**2 * rho
        active = rho > 0
        used, last = 0, math.inf
        while True:
            for _ in range(min(block, budget - used)):
                used += 1
                q = matvec(p) + damping * p
                curvature = torch.dot(p, q)
                active = active & (curvature > 0)
                alpha = rho / torch.where(active, curvature, one)
                z = torch.where(active, z + alpha * p, z)
                res = torch.where(active, res - alpha * q, res)
                y = M(res)
                previous, rho = rho, torch.where(active, torch.dot(res, y), rho)
                active = active & (rho > target)
                p = torch.where(active, y + rho / torch.where(active, previous, one) * p, p)
            now, first, going = _to_host(rho, start, active.to(rho.dtype))
            if not (math.isfinite(now) and now >= 0):
                return z, used, False
            if now <= tol**2 * first:
                return z, used, True
            if not going or used >= budget:
                return z, used, False
            if patience and used >= min(patience, 8):
                missing = math.log(tol**2 * first / now)
                reachable = math.log(now / last) * (budget - used) / block
                if missing < reachable or (used >= patience and now > 1e-2 * first):
                    return z, used, False
            last = now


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
        self.r, self.scale = r, scale
        self.inv_sqrt = None if scale is None else scale.rsqrt()
        self.J = J if scale is None else J * self.inv_sqrt
        self.rhs = -(self.J.mT @ r) if method == "exact" else -r
        self._factor = self.J if method == "exact" else self.J.mT  # the Gram matrix is F^T F
        self._lower: Tensor | None = None
        self._mixed = None
        self._memo = _Memo()
        if mixed_precision is None:
            # Below about 1e9 operations the float64 Gram matrix is as fast.
            mixed_precision = J.is_cuda and self.rhs.numel() * J.numel() > 1e9
        if mixed_precision and J.dtype == torch.float64:
            solver = _MixedSolver(self._factor, tolerance)
            self._mixed = solver if solver.usable else None

    def _gram_lower(self) -> Tensor:
        if self._lower is None:
            gram = _GramSum(self.rhs.numel(), self.J.dtype, self.J.device)
            gram.add(self._factor)
            self._lower = gram.lower()
        return self._lower

    @property
    def gram(self) -> Tensor:
        """The undamped system matrix, ``P x P`` or ``M x M``."""
        return _mirror(self._gram_lower().clone())

    def _matvec(self, z: Tensor) -> Tensor:
        return self._factor.mT @ (self._factor @ z)

    def _solve(self, damping: float, rhs: Tensor | None = None) -> Tensor | None:
        rhs = self.rhs if rhs is None else rhs
        if self._mixed is not None:
            z = self._mixed.solve(self._matvec, rhs, damping)
            if z is not None:
                return z
            self._mixed = None
        # Refining against J itself matters: the rounding error in the Gram matrix is what
        # separates the two formulations at small damping.
        return _refined_solve(self._gram_lower(), self._matvec, rhs, damping, self._memo)

    # -- a second solve with the same matrix, for geodesic acceleration
    def reuse_factors(self) -> None:
        """Keep the factorisation of the last damping."""
        self._memo.enabled = True
        if self._mixed is not None:
            self._mixed.memo.enabled = True

    def jvp(self, step: Tensor) -> Tensor:
        """``J step``."""
        return self.J @ (step if self.inv_sqrt is None else step / self.inv_sqrt)

    def step_for(self, r: Tensor, damping: float) -> Tensor | None:
        """The step for another residual vector."""
        z = self._solve(damping, -(self.J.mT @ r) if self.method == "exact" else -r)
        if z is None:
            return None
        y = z if self.method == "exact" else self.J.mT @ z
        return y if self.inv_sqrt is None else y * self.inv_sqrt

    def solve(self, damping: float) -> tuple[Tensor, float] | None:
        """Step and predicted decrease of ``||r||^2``; ``None`` if not positive definite."""
        z = self._solve(damping)
        if z is None:
            return None
        y = z if self.method == "exact" else self.J.mT @ z
        u = self.J @ y
        predicted = -torch.dot(2 * self.r + u, u)
        step = y if self.inv_sqrt is None else y * self.inv_sqrt
        predicted, total = _to_host(predicted, step.sum())
        return (step, predicted) if _is_finite(step, total) else None


class _StreamedFactor:
    """``F = D^(-1/2) J^T`` for a :class:`CotangentCache` ``J``; ``F`` is never formed as a whole."""

    MAX_KERNEL = 4096  # residuals up to which kernels are formed; they take two more M x M buffers

    def __init__(self, J: CotangentCache, inv_sqrt: Tensor | None):
        self.J, self.inv_sqrt = J, inv_sqrt

    def rows(
        self, dtype: torch.dtype, scale: Tensor | None = None, skip: Iterable[int] = ()
    ) -> Iterator[Tensor]:
        """Rows of ``F diag(scale)``, some at a time."""
        weights = self.inv_sqrt
        if weights is not None:  # move the magnitude to the side that is still in float64
            top = weights.max()
            weights = (weights / top).to(dtype)
            scale = top.expand(self.J.num_rows) if scale is None else scale * top
        # Matrix products prefer large blocks; in float32 they take as much memory as M^2 at most.
        size = max(4096, min(self.J.num_rows, 8192)) if dtype == torch.float32 else 4096
        for columns, T in self.J.tiles(dtype, scale, skip, size):
            yield (T if weights is None else T.mul_(weights[columns])).mT

    def kernel_calls(self) -> list[_Call]:
        """Calls whose part of ``J`` is one outer product per row, if their kernels may be used.

        Their part of ``F^T F`` is the entrywise product of the Gram matrices of inputs and
        cotangents, which are much cheaper than the one of ``J``.
        """
        if self.inv_sqrt is not None or self.J.num_rows > self.MAX_KERNEL:
            return []
        return [
            call
            for call in self.J.calls
            if not call.is_jet
            and call.x.shape[1] == 1
            and all(len(self.J.uses[key]) == 1 for key in call.keys)
        ]

    @staticmethod
    def add_kernels(K: Tensor, calls: Iterable[_Call], scale: Tensor | None = None) -> None:
        """Add the part of ``diag(scale) F^T F diag(scale)`` that belongs to :meth:`kernel_calls`."""

        def gram(rows: Tensor) -> tuple[Tensor, Tensor]:
            """Of ``rows`` over their largest entry, whose square may overflow, and that entry."""
            top = rows.abs().max()
            return _add_gram_direct(torch.zeros_like(K), rows.div_(torch.where(top > 0, top, 1.0)).mT), top

        for call in calls:
            n, _, inputs = call.x.shape
            a = K.new_zeros(len(K), call.parts[0][1].shape[3])
            x = None if call.weight is None else K.new_zeros(len(K), inputs)
            for start, delta in call.parts:
                k = delta.shape[1]
                rows = slice(start, start + n * k)
                delta = delta.view(n * k, -1)
                a[rows] = (delta if scale is None else delta * scale[rows, None]).to(K.dtype)
                if x is not None:
                    x[rows] = call.x.expand(n, k, inputs).reshape(n * k, inputs).to(K.dtype)
            kernel, top = gram(a)
            if call.bias is not None:
                K += kernel * top**2
            if x is not None:
                inner, top_x = gram(x)
                K += kernel.mul_(inner).mul_((top * top_x) ** 2)

    def single(self, gscale: float) -> Callable[[Tensor], Tensor]:
        """``F^T F z`` with the factors rounded to ``float32``, for rows of norm up to ``gscale``."""
        J, size = self.J, gscale**2
        if J.num_rows * J.num_params * 4 <= SINGLE_BYTES:
            # Many small products cost more than the few large ones with the whole matrix.
            F, i = torch.empty(J.num_params, J.num_rows, device=J.device, dtype=torch.float32), 0
            for rows in self.rows(torch.float32, J.full(1 / gscale)):
                F[i : i + len(rows)] = rows
                i += len(rows)
            F = F[:i]
            return lambda z: (F.mT @ (F @ (z * size).float())).to(z.dtype)
        top = 1.0 if self.inv_sqrt is None else self.inv_sqrt.max().item()
        J = J.to(torch.float32, top / gscale)
        weights = None if self.inv_sqrt is None else (self.inv_sqrt / top).square().float()

        def matvec(z: Tensor) -> Tensor:
            y = J.vjp((z * size).float())  # of order one, like the factors
            return J.jvp(y if weights is None else y.mul_(weights)).to(z.dtype)

        return matvec

    def step(self, z: Tensor) -> Tensor:
        """``D^-1 J^T z``."""
        y = self.J.vjp(z)
        return y if self.inv_sqrt is None else y.mul_(self.inv_sqrt).mul_(self.inv_sqrt)

    def matvec(self, z: Tensor) -> Tensor:
        """``F^T F z``."""
        return self.J.jvp(self.step(z))


class _StreamedMixedSolver(_MixedSolver):
    """:class:`_MixedSolver` for ``F = D^(-1/2) J^T`` with a ``J`` that is never formed.

    ``damping`` is the smallest one that :meth:`solve` will be asked for. Products with ``J`` are
    expensive here, so conjugate gradients take them in ``float32``. Every run then gains up to seven
    digits, and one ``float64`` residual is needed between two runs.
    """

    FIRST, LATER, BLOCK = 1e-7, 1e-7, 2

    def __init__(self, F: _StreamedFactor, norms: Tensor, tolerance: float, damping: float):
        self.F, self._single = F, None
        self._equilibrate(norms, tolerance)
        if self.usable:
            # Rounding F to float16 perturbs it by at most 6e-4 gscale in the 2-norm. That is
            # harmless as long as it is small against the square root of the damping. For few residuals
            # float32 is as fast.
            self.half = (
                norms.numel() > 2048
                and damping >= HALF_DAMPING * self.gscale**2
                and _ozaki_supported(norms.device)
            )
            self.G_eq = self._gram(half=self.half)

    def _accuracy(self, damping: float) -> float:
        # An error of z can count 1 / sqrt(damping) times more in F z, and 1e6 times more in
        # D^(-1/2) F z if some parameters hardly matter.
        if self.F.inv_sqrt is not None:
            return 1e-15
        return max(1e-15, 3e-13 * min(1.0, damping**0.5 / self.gscale))

    def _operator(self, matvec: Callable[[Tensor], Tensor]) -> Callable[[Tensor], Tensor]:
        if 0 < self.tolerance < 1e-4:  # a single run has to reach it
            return matvec
        if self._single is None:
            self._single = self.F.single(self.gscale)
        return self._single

    def _rows(self) -> Iterator[Tensor]:
        return self.F.rows(torch.float32, self.s_rel / self.gscale)

    def _gram(self, W: Tensor | None = None, half: bool = False) -> Tensor:
        if W is not None:
            return super()._gram(W)
        n = self.s_rel.numel()
        G = torch.zeros(n, n, dtype=torch.float32, device=self.s_rel.device)
        scale = self.s_rel / self.gscale
        kernels = self.F.kernel_calls()
        self.F.add_kernels(G, kernels, scale)
        for rows in self.F.rows(torch.float32, scale, {key for call in kernels for key in call.keys}):
            (_add_gram_half if half else _add_gram_direct)(G, rows)
        return G


class _StreamedWoodbury:
    """The ``M x M`` system of :class:`DampedSystem` from a :class:`CotangentCache`.

    ``K = J D^-1 J^T`` is summed over the parameters a few thousand at a time, and products with
    ``J`` use the cached factors, so that ``J`` is never stored. ``K`` itself is in ``float32``
    for the mixed-precision solver, and in ``float64`` only if that one is not used or fails.
    """

    def __init__(
        self,
        J: CotangentCache,
        r: Tensor,
        squares: Tensor | None,
        inv_sqrt: Tensor | None,
        mixed_precision: bool | None,
        tolerance: float,
        damping: float,
    ):
        self.F, self.r = _StreamedFactor(J, inv_sqrt), r
        self.scale = None if inv_sqrt is None else inv_sqrt.square().reciprocal()
        self._lower: Tensor | None = None
        self._mixed = None
        self._memo = _Memo()
        M = J.num_rows
        if mixed_precision is None:
            mixed_precision = r.is_cuda and M * M * J.num_params > 1e9
        if mixed_precision and r.dtype == torch.float64:
            if squares is None:  # the columns of J D^(-1/2) have norms up to 1, so float32 can hold them
                squares = torch.zeros_like(r)
                for rows in self.F.rows(torch.float32):
                    squares += rows.square().sum(0)
            solver = _StreamedMixedSolver(self.F, squares.sqrt(), tolerance, damping)
            self._mixed = solver if solver.usable else None

    def _gram_lower(self) -> Tensor:
        if self._lower is None:
            gram, kernels = _GramSum(self.r.numel(), self.r.dtype, self.r.device), self.F.kernel_calls()
            for rows in self.F.rows(self.r.dtype, skip={key for call in kernels for key in call.keys}):
                gram.add(rows)
            self._lower = gram.lower()
            self.F.add_kernels(self._lower, kernels)
        return self._lower

    def _solve(self, damping: float, r: Tensor | None = None) -> Tensor | None:
        rhs = -(self.r if r is None else r)
        if self._mixed is not None:
            z = self._mixed.solve(self.F.matvec, rhs, damping)
            if z is not None:
                return z
            self._mixed = None
        return _refined_solve(self._gram_lower(), self.F.matvec, rhs, damping, self._memo)

    reuse_factors = DampedSystem.reuse_factors

    def jvp(self, step: Tensor) -> Tensor:
        return self.F.J.jvp(step)

    def step_for(self, r: Tensor, damping: float) -> Tensor | None:
        z = self._solve(damping, r)
        return None if z is None else self.F.step(z)

    def solve(self, damping: float) -> tuple[Tensor, float] | None:
        """As :meth:`DampedSystem.solve`."""
        z = self._solve(damping)
        if z is None:
            return None
        step = self.F.step(z)
        u = self.F.J.jvp(step)
        predicted, total = _to_host(-torch.dot(2 * self.r + u, u), step.sum())
        return (step, predicted) if _is_finite(step, total) else None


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
        predicted, total = _to_host(predicted, step.sum())
        return (step, predicted) if _is_finite(step, total) else None


# -- conjugate gradients without a matrix ----------------------------------------------
class _KroneckerFactors:
    r"""Pooled Kronecker-factored preconditioner for ``J^T J + lambda D``.

    A layer whose calls ``s`` have inputs ``X_s``, with a one appended on the value channel for the
    bias, and residual cotangents ``Y_s``, has a diagonal block of ``J^T J`` that is close to

    .. math:: B \otimes A, \qquad A = \sum_s X_s^T X_s / T_s, \quad B = \sum_s Y_s^T Y_s ,

    with sums over points and derivative channels, ``T_s`` of them in call ``s``. The normalisation
    of the residual is part of ``Y_s``. From the eigendecompositions of ``A`` and ``B`` the
    inverse follows for every damping. All other parameters get the exact diagonal of ``J^T J``.

    Calls in different chunks that belong to the same residual blocks count as one.
    """

    class Layer(NamedTuple):
        weight: int
        bias: int | None
        a: Tensor
        U: Tensor
        b: Tensor
        V: Tensor

    def __init__(self, J: TapeOperator, offsets: dict[int, int]):
        self.offsets, self.age = offsets, 0
        inputs: dict[int, dict[Any, list]] = {}
        outputs: dict[int, Tensor] = {}
        biases: dict[int, set[int]] = {}
        owners: dict[int, set[int | None]] = {}

        def visit(part, rows: slice) -> None:
            seen: dict[Any, int] = {}
            for call in part.calls:
                if call.bias is not None:
                    owners.setdefault(call.bias, set()).add(call.weight)
                if call.weight is None:
                    continue
                if call.bias is not None:
                    biases.setdefault(call.weight, set()).add(call.bias)
                n, q, width = call.x.shape
                name = tuple(part.labels.get(start, start) for start, _ in call.parts)
                nth = seen[call.weight, name] = seen.get((call.weight, name), 0) + 1
                x, ones = call.x.view(-1, width), 0 if call.bias is None else call.values
                G = call.x.new_zeros(width + 1, width + 1, dtype=torch.float64)
                G_xx = x.mT @ x
                if x.dtype != torch.float64 and not _is_finite(G_xx):
                    xd = x.to(torch.float64)
                    G_xx = xd.mT @ xd
                G[:-1, :-1] = G_xx
                G[-1, :-1] = G[:-1, -1] = call.x[:, :ones].sum((0, 1))
                G[-1, -1] = n * ones
                total = inputs.setdefault(call.weight, {}).setdefault((name, nth), [0, 0])
                total[0], total[1] = total[0] + G, total[1] + n * q
                for _, delta in call.parts:
                    y = delta.reshape(-1, delta.shape[3])
                    B_yy = y.mT @ y
                    if y.dtype != torch.float64 and not _is_finite(B_yy):
                        yd = y.to(torch.float64)
                        B_yy = yd.mT @ yd
                    outputs[call.weight] = outputs.get(call.weight, 0) + B_yy.to(torch.float64)

        J.each(visit)
        self.layers = []
        for key, calls in inputs.items():
            A = sum(G / count for G, count in calls.values())
            own = biases.get(key, set())
            bias = next(iter(own)) if len(own) == 1 and all(owners[b] == {key} for b in own) else None
            if bias is None:  # not trained, or shared in some other way than the weight
                A = A[:-1, :-1]
            self.layers.append(self.Layer(key, bias, *self._eigh(A), *self._eigh(outputs[key])))
        self.covered = {key for layer in self.layers for key in (layer.weight, layer.bias)} - {None}
        self.layout = self.layout_of(J)
        rest = [key for key in offsets if key not in self.covered]
        self.diag = J.column_squares(self.covered).to(torch.float64) if rest else None
        if self.diag is not None and not _is_finite(self.diag):
            raise FloatingPointError(NOT_FINITE)

    @staticmethod
    def layout_of(J: TapeOperator) -> set | None:
        """What the parameters are used for; ``None`` if finding out costs a pass over the points."""
        if J.source is not None:
            return None
        return {(*c.keys, c.x.shape[2], c.parts[0][1].shape[3]) for part in J.parts for c in part.calls}

    @staticmethod
    def _eigh(A: Tensor) -> tuple[Tensor, Tensor]:
        if not _is_finite(A):
            raise FloatingPointError(NOT_FINITE)
        # LAPACK is faster than the GPU for matrices of this size.
        small = A.shape[0] <= 512
        try:
            values, vectors = torch.linalg.eigh(A.cpu() if small else A)
        except torch.linalg.LinAlgError as err:
            raise FloatingPointError(NOT_FINITE) from err
        if not (_is_finite(values) and _is_finite(vectors)):
            raise FloatingPointError(NOT_FINITE)
        return values.clamp_min(0).to(A.device), vectors.to(A.device)

    def fits(self, J: TapeOperator) -> bool:
        return self.layout is None or J.source is not None or self.layout == self.layout_of(J)

    def inverse(self, damping: float, scale: Tensor | None, factor: float) -> Callable[[Tensor], Tensor]:
        """``M^-1`` at the damping ``factor * damping`` for the layers, in ``float64``."""
        blocks = []
        for w, b, a, U, s, V in self.layers:
            i, j = self.offsets[w], None if b is None else self.offsets[b]
            outputs, width = len(s), len(a) - (b is not None)
            shift = factor * damping
            if scale is not None:
                total = scale[i : i + outputs * width].sum()
                total = total if j is None else total + scale[j : j + outputs].sum()
                shift = shift * total / (outputs * len(a))
            blocks.append((i, j, outputs, width, U, V, (s[:, None] * a + shift).reciprocal()))
        rest = None
        if self.diag is not None:
            rest = (self.diag + (damping if scale is None else damping * scale)).reciprocal()

        def apply(v: Tensor) -> Tensor:
            out = torch.zeros_like(v) if rest is None else v * rest
            x = v.to(torch.float64)
            for i, j, outputs, width, U, V, inverse in blocks:
                G = x[i : i + outputs * width].view(outputs, width)
                if j is not None:
                    G = torch.cat([G, x[j : j + outputs, None]], 1)
                Z = V @ ((V.mT @ G @ U).mul_(inverse)) @ U.mT
                out[i : i + outputs * width] = Z[:, :width].reshape(-1)
                if j is not None:
                    out[j : j + outputs] = Z[:, -1]
            return out.to(v.dtype)

        return apply


class _NystromFactors:
    r"""Preconditioner from a randomised low-rank approximation (Frangella, Tropp and Udell, 2023).

    ``U S U^T`` is the shifted Nyström approximation of ``D^(-1/2) J^T J D^(-1/2)`` for a random
    test matrix of ``rank`` columns, with eigenvalues ``s_1 >= ... >= s_l``. In these coordinates

    .. math:: M^{-1} = (s_l + \lambda) U (S + \lambda)^{-1} U^T + I - U U^T .

    The spectrum left out lies between 0 and about ``s_l``, not at 0, hence the first factor.
    """

    SHIFTS = (1.0, 1e2, 1e4, 1e6)

    def __init__(self, J: TapeOperator, scale: Tensor | None, rank: int):
        self.age = 0
        self.inv_sqrt = None if scale is None else scale.rsqrt().to(torch.float64)
        P, rank = J.num_params, min(rank, J.num_params, J.num_rows)
        # Its own generator: the preconditioner must not change the random numbers of the caller.
        generator = torch.Generator(J.device).manual_seed(0)
        omega = torch.randn(P, rank, dtype=torch.float64, device=J.device, generator=generator)
        omega = torch.linalg.qr(omega)[0]
        Y = torch.zeros_like(omega)
        weights = None if self.inv_sqrt is None else self.inv_sqrt.unsqueeze(1)
        probe = omega if weights is None else omega * weights
        eps = [0.0]

        def visit(part, rows: slice) -> None:
            u = Y.new_zeros(part.num_rows, rank, dtype=part.dtype)
            for columns, tile in J.tiles(part):
                u += tile @ probe[columns].to(part.dtype)
            for columns, tile in J.tiles(part):
                Y[columns] += (tile.mT @ u).to(torch.float64)
            eps[0] = max(eps[0], torch.finfo(part.dtype).eps)

        J.each(visit)
        if weights is not None:
            Y *= weights
        self.U = self.values = None
        size = torch.linalg.matrix_norm(Y).item()
        if not math.isfinite(size):
            raise FloatingPointError(NOT_FINITE)
        for factor in self.SHIFTS if 0 < size < math.inf else ():
            shift = factor * eps[0] * size
            shifted = Y + shift * omega
            core = omega.mT @ shifted
            L, info = torch.linalg.cholesky_ex((core + core.mT) / 2)
            if info.item() == 0:
                B = torch.linalg.solve_triangular(L.mT, shifted, upper=True, left=False)
                U, S, _ = torch.linalg.svd(B, full_matrices=False)
                self.U, self.values = U, (S.square() - shift).clamp_min(0)
                break

    def fits(self, J: TapeOperator) -> bool:
        return self.U is not None and len(self.U) == J.num_params

    def inverse(self, damping: float) -> Callable[[Tensor], Tensor]:
        w = None if self.U is None else (self.values[-1] - self.values) / (self.values + damping)

        def apply(v: Tensor) -> Tensor:
            x = v.to(torch.float64)
            x = x if self.inv_sqrt is None else x * self.inv_sqrt
            if w is not None:
                x = x + self.U @ (w * (self.U.mT @ x))
            return (x if self.inv_sqrt is None else x * self.inv_sqrt).to(v.dtype)

        return apply


def _dot(a: Tensor, b: Tensor) -> Tensor:
    return torch.dot(a.to(torch.float64), b.to(torch.float64))


class _KrylovSystem:
    """The system of :class:`DampedSystem`, solved approximately by conjugate gradients.

    Args:
        J: the Jacobian as an operator.
        r: residual ``(M,)``.
        gradient: ``J^T r``.
        scale: positive diagonal of ``D``; ``None`` means identity.
        preconditioner: gives an approximate inverse of ``J^T J + lambda D``, up to a constant
            factor, for every ``lambda``.
        tolerance: reduction of the preconditioned residual at which to stop.
        radius: bound on the norm of the step in the metric ``D``; the step to the boundary is
            that of Steihaug (1983).
    """

    BLOCK = 4  # iterations between two synchronisations with the GPU
    NOISE = 0.25  # relative disagreement of two formulas for the curvature that rounding may cause

    def __init__(
        self,
        J: TapeOperator,
        r: Tensor,
        gradient: Tensor,
        scale: Tensor | None,
        preconditioner: Callable[[float], Callable[[Tensor], Tensor]],
        tolerance: float,
        max_iters: int,
        radius: float | None = None,
    ):
        self.J, self.r, self.gradient, self.scale = J, r, gradient, scale
        self.preconditioner, self.tolerance = preconditioner, tolerance
        self.max_iters, self.radius = max_iters, radius
        self.iterations = 0  # of the last solve
        self._memo = _Memo()

    def reuse_factors(self) -> None:
        self._memo.enabled = True

    def jvp(self, step: Tensor) -> Tensor:
        return self.J.jvp(step)

    def step_for(self, r: Tensor, damping: float) -> Tensor | None:
        return self._cg(-self.J.vjp(r), damping)[0]

    def _cg(self, b: Tensor, damping: float) -> tuple[Tensor, Tensor]:
        """Approximate solution ``s`` for the right-hand side ``b``, and ``J s``."""
        M = self._memo("preconditioner", damping, lambda: self.preconditioner(damping))
        s, q, e = torch.zeros_like(b), torch.zeros_like(self.r), b
        z = M(e)
        p, rho = z, _dot(e, z)
        one, size = torch.ones_like(rho), torch.zeros_like(rho)  # size = s^T D s
        target = self.tolerance**2 * rho
        active = (rho > 0) & torch.isfinite(rho)
        bound = None if self.radius is None else self.radius**2
        self.iterations = 0
        while self.iterations < self.max_iters and active.item():
            for _ in range(min(self.BLOCK, self.max_iters - self.iterations)):
                self.iterations += 1
                Jp, Hp = self.J.normal(p)
                Dp = p if self.scale is None else self.scale * p
                Hp.add_(Dp, alpha=damping)
                pDp = _dot(p, Dp)
                # Positive by construction. Where rounding in J^T J p dominates, the two disagree.
                curvature, check = _dot(Jp, Jp) + damping * pDp, _dot(p, Hp)
                active = active & (curvature > 0) & (check > 0)
                active = active & ((curvature - check).abs() <= self.NOISE * curvature)
                alpha = rho / torch.where(active, curvature, one)
                leaves = None
                if bound is not None:
                    sDp = _dot(s, Dp)
                    grown = size + alpha * (2 * sDp + alpha * pDp)
                    leaves = active & (grown > bound)
                    c = size - bound  # <= 0: the root is that of pDp t^2 + 2 sDp t + c
                    root = (sDp.square() - pDp * c).clamp_min(0).sqrt()
                    edge = torch.where(sDp >= 0, -c / (sDp + root), (root - sDp) / pDp)
                    alpha = torch.where(leaves, edge, alpha)
                    size = torch.where(active, size + alpha * (2 * sDp + alpha * pDp), size)
                step = alpha.to(b.dtype)
                s = torch.where(active, s + step * p, s)
                q = torch.where(active, q + step * Jp, q)
                e = torch.where(active, e - step * Hp, e)
                if leaves is not None:
                    active = active & ~leaves
                z = M(e)
                new = _dot(e, z)
                active = active & (new > target) & torch.isfinite(new)
                beta = (new / torch.where(rho > 0, rho, one)).to(b.dtype)
                p, rho = torch.where(active, z + beta * p, p), torch.where(active, new, rho)
        return s, q

    def solve(self, damping: float) -> tuple[Tensor, float] | None:
        """As :meth:`DampedSystem.solve`, but ``None`` also if the step promises no decrease."""
        step, u = self._cg(-self.gradient, damping)
        for fresh in (False, True):
            if fresh:  # the sum over iterations has lost its accuracy
                u = self.J.jvp(step)
            predicted, total = _to_host(-_dot(2 * self.r + u, u), step.sum().to(torch.float64))
            if math.isfinite(predicted) and predicted > 0:
                return (step, predicted) if _is_finite(step, total) else None
        return None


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


def _add_squares(total: dict[Any, Tensor], squares: dict[Any, Tensor]) -> None:
    for k, square in squares.items():
        total[k] = total[k] + square if k in total else square


class _NormalSums:
    """``J^T J``, ``J^T r`` and the squares of every residual block, added up over chunks."""

    def __init__(self, P: int, dtype: torch.dtype, device: torch.device | None):
        self.P, self.dtype, self.device = P, dtype, device
        self.G: _GramSum | None = None if device is None else _GramSum(P, dtype, device)
        self.g: Tensor | None = None if device is None else torch.zeros(P, dtype=dtype, device=device)
        self.squares: dict[Any, Tensor] = {}

    def add(self, r: Tensor, J: Tensor, squares: dict[Any, Tensor]) -> None:
        if self.G is None:
            self.device = r.device
            self.G = _GramSum(self.P, self.dtype, r.device)
            self.g = torch.zeros(self.P, dtype=self.dtype, device=r.device)
        self.G.add(J)
        self.g += J.mT @ r
        _add_squares(self.squares, squares)


class _KeptChunks:
    """Residuals of all chunks, and the factors of their Jacobian if these are small enough."""

    def __init__(self, dtype: torch.dtype, device: torch.device | None):
        self.dtype, self.device, self.r = dtype, device, []
        self.squares: dict[Any, Tensor] = {}
        self.parts: list | None = []
        self.num_bytes, self.limit = 0, CHUNK_BYTES
        if device is not None and device.type == "cuda":
            self.limit = min(CHUNK_BYTES, torch.cuda.get_device_properties(device).total_memory // 4)

    def add(self, r: Tensor, J: Tensor | CotangentCache, squares: dict[Any, Tensor]) -> None:
        if not self.r:
            self.device = r.device
            self.limit = CHUNK_BYTES
            if r.device.type == "cuda":
                self.limit = min(CHUNK_BYTES, torch.cuda.get_device_properties(r.device).total_memory // 4)
        r = r.to(self.dtype)
        self.r.append(r)
        _add_squares(self.squares, squares)
        if self.parts is not None:
            self.num_bytes += J.numel() * J.element_size() if isinstance(J, Tensor) else J.num_bytes
            self.parts = [*self.parts, J] if self.num_bytes <= self.limit else None


# rho(s) and rho'(s) of the squared modulus s of a residual, with s -> 0 or c -> inf giving rho = s.
_LOSSES: dict[str, tuple[Callable, Callable]] = {
    "huber": (
        lambda s, c: torch.where(s <= c * c, s, 2 * c * s.sqrt() - c * c),
        lambda s, c: c * s.clamp_min(c * c).rsqrt(),
    ),
    "cauchy": (lambda s, c: c * c * torch.log1p(s / (c * c)), lambda s, c: (1 + s / (c * c)).reciprocal()),
    "charbonnier": (
        lambda s, c: 2 * s / (1 + torch.sqrt(1 + s / (c * c))),
        lambda s, c: (1 + s / (c * c)).rsqrt(),
    ),
}


def _modulus_squared(b: Tensor) -> Tensor:
    return b.real.square() + b.imag.square() if b.is_complex() else b.square()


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
        damping: initial :math:`\lambda`. ``"auto"`` takes a hundredth of the largest entry of
            ``diag(J^T J) / D`` at the first step, and again after :meth:`reset`.
        scaling: ``"identity"`` uses ``D = I`` (damped Gauss-Newton); ``"marquardt"`` uses the
            running maximum of ``diag(J^T J)``, which makes steps invariant to parameter scale.
            ``"marquardt_decay"`` lets that maximum decay by ``scaling_decay`` per step, so that
            large early curvature is forgotten.
        solver: ``"exact"``, ``"woodbury"``, ``"auto"`` (the smaller of these two) or ``"cg"``, which
            solves approximately from products with ``J`` and forms neither matrix. It is for networks
            with tens of thousands of parameters or more, best trained on fresh points. :meth:`step`
            stores a ``float32`` ``J`` of up to 256 MiB on a GPU, which makes the products faster.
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
            ``float32`` network is then two to three times faster on a GPU. With ``solver="cg"`` it
            is the reduction of the preconditioned residual; 0 adapts it to the progress of the
            gradient (Eisenstat and Walker, 1996), and the network's precision is used for ``J``.
        cg_max_iters: most iterations of conjugate gradients per solve.
        cg_batch_chunks: group compatible CUDA chunks for repeated matrix-free CG products.
            This changes the floating-point reduction order and can change the CG iterates.
        cg_precond: ``"kfac"`` (Kronecker factors of the linear layers), ``"nystrom"`` (randomised
            low-rank approximation), ``"none"`` (``D`` only), or ``"auto"``: K-FAC from 4096
            parameters if there are linear layers it applies to.
        cg_kfac_damping: damping of the Kronecker factors relative to :math:`\lambda`.
        cg_kfac_refresh: number of steps for which their eigendecompositions, or a Nyström
            approximation, are used.
        cg_nystrom_rank: rank of the Nyström approximation.
        trust_radius: bound on ``sqrt(delta^T D delta)`` for every step of ``solver="cg"``.
        scaling_decay, scaling_floor: for ``"marquardt_decay"``. Entries of ``D`` are at least
            ``scaling_floor`` times the largest one of the same parameter tensor.
        geodesic: add the second-order correction of Transtrum and Sethna (2012), at the cost of
            one residual evaluation and one more solve with the same matrix. Not for
            :meth:`step_chunked`.
        geodesic_alpha: use the correction only if twice its length is at most this fraction of
            the step. ``geodesic_h`` is the step of the finite difference it is computed from.
        loss: ``"l2"``, or ``"huber"``, ``"cauchy"``, ``"charbonnier"`` to limit the influence of
            outliers. The objective is then the mean of ``rho(|r|^2)`` over the points, summed over the
            components of ``r``; every step solves a reweighted least-squares problem.
        loss_scale: size of a residual above which it counts as an outlier.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        damping: float | str = 1e-2,
        scaling: str = "identity",
        solver: str = "auto",
        jacobian: str = "auto",
        max_trials: int = 12,
        min_damping: float = 1e-14,
        max_damping: float = 1e14,
        solve_dtype: torch.dtype = torch.float64,
        mixed_precision: bool | None = None,
        tolerance: float = 0.0,
        cg_max_iters: int = 16,
        cg_batch_chunks: bool = False,
        cg_precond: str = "auto",
        cg_kfac_damping: float = 0.01,
        cg_kfac_refresh: int = 5,
        cg_nystrom_rank: int = 32,
        trust_radius: float | None = None,
        scaling_decay: float = 0.9,
        scaling_floor: float = 1e-12,
        geodesic: bool = False,
        geodesic_alpha: float = 0.75,
        geodesic_h: float = 0.1,
        loss: str = "l2",
        loss_scale: float = 1.0,
    ):
        if scaling not in ("marquardt", "marquardt_decay", "identity"):
            raise ValueError(f"unknown scaling {scaling!r}")
        if solver not in ("auto", "exact", "woodbury", "cg"):
            raise ValueError(f"unknown solver {solver!r}")
        if jacobian not in ("auto", "layerwise", "autograd"):
            raise ValueError(f"unknown jacobian mode {jacobian!r}")
        if not 0 <= tolerance < 1:
            raise ValueError("tolerance must lie in [0, 1)")
        if isinstance(damping, str) and damping != "auto":
            raise ValueError(f"damping must be a number or 'auto', got {damping!r}")
        if not 0 < min_damping <= (min_damping if damping == "auto" else damping) <= max_damping:
            raise ValueError("need 0 < min_damping <= damping <= max_damping")
        if cg_precond not in ("auto", "none", "kfac", "nystrom"):
            raise ValueError(f"unknown preconditioner {cg_precond!r}")
        if min(cg_max_iters, cg_kfac_refresh, cg_nystrom_rank) < 1 or not 0 < cg_kfac_damping < math.inf:
            raise ValueError("cg_max_iters, cg_kfac_* and cg_nystrom_rank must be positive")
        if trust_radius is not None and not trust_radius > 0:
            raise ValueError("trust_radius must be positive")
        if trust_radius is not None and solver != "cg":
            raise ValueError("trust_radius needs solver='cg'")
        if not (0 <= scaling_decay <= 1 and 0 < scaling_floor <= 1):
            raise ValueError("need 0 <= scaling_decay <= 1 and 0 < scaling_floor <= 1")
        if not (geodesic_alpha > 0 and geodesic_h > 0):
            raise ValueError("geodesic_alpha and geodesic_h must be positive")
        if loss != "l2" and loss not in _LOSSES:
            raise ValueError(f"unknown loss {loss!r}")
        if not 0 < loss_scale < math.inf:
            raise ValueError("loss_scale must be positive")
        self.model = model
        self.params = [p for p in model.parameters() if p.requires_grad]
        if not self.params:
            raise ValueError("model has no trainable parameters")
        if any(p.is_complex() for p in self.params):
            raise ValueError(
                "parameters must be real; represent complex fields with real channels and complex_output=True"
            )
        self._sizes = [p.numel() for p in self.params]
        self.num_params = sum(self._sizes)
        self.scaling, self.solver, self.jacobian = scaling, solver, jacobian
        self.max_trials, self.solve_dtype = max_trials, solve_dtype
        self.mixed_precision, self.tolerance = mixed_precision, tolerance
        self.min_damping, self.max_damping = min_damping, max_damping
        self.damping = damping  # "auto" until the first step
        self._auto_damping = damping == "auto"
        self.cg_max_iters, self.cg_precond, self.cg_nystrom_rank = cg_max_iters, cg_precond, cg_nystrom_rank
        self.cg_batch_chunks = cg_batch_chunks
        self.cg_kfac_damping, self.cg_kfac_refresh = cg_kfac_damping, cg_kfac_refresh
        self.trust_radius = trust_radius
        self.scaling_decay, self.scaling_floor = scaling_decay, scaling_floor
        self.geodesic, self.geodesic_alpha, self.geodesic_h = geodesic, geodesic_alpha, geodesic_h
        self.loss, self.loss_scale = loss, loss_scale
        self._kfac: _KroneckerFactors | None = None
        self._nystrom: _NystromFactors | None = None
        self._gradient_norm: float | None = None  # at the last step with solver="cg"
        self._growth = 2.0
        self._diag: Tensor | None = None
        self._verified = False
        self._need_grad_eval = False  # whether the residuals differentiate internally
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
    def _normalize(blocks: Sequence[Tensor], roots: Sequence[Tensor] | None = None) -> list[Tensor]:
        """Scale each block so that the squared norm is a sum of per-block means, weighted by ``roots^2``."""
        for b in blocks:
            if b.ndim == 0 or b.shape[0] == 0:
                raise ValueError("each residual block needs a non-empty leading axis over points")
        if roots is not None:
            blocks = [b * w for b, w in zip(blocks, roots, strict=True)]
        return [b / b.shape[0] ** 0.5 for b in blocks]

    def _weigh(self, blocks: Sequence[Tensor]) -> list[Tensor] | None:
        """Square roots of the weights ``rho'(|r|^2)`` of raw residuals; ``None`` for ``loss="l2"``."""
        if self.loss == "l2":
            return None
        weight = _LOSSES[self.loss][1]
        return [
            weight(_modulus_squared(self._promoted(b)), self.loss_scale).sqrt().to(b.real.dtype)
            for b in blocks
        ]

    def _promoted(self, b: Tensor) -> Tensor:
        """Residuals in the precision of the solver, where the squares of large ones do not overflow."""
        return b.detach().to(self.solve_dtype.to_complex() if b.is_complex() else self.solve_dtype)

    def _robust(self, blocks: Sequence[Tensor], counts: Sequence[int]) -> Tensor | None:
        """The objective from raw residuals, each block divided by its count; ``None`` for ``"l2"``."""
        if self.loss == "l2":
            return None
        rho, terms = _LOSSES[self.loss][0], []
        for b, n in zip(blocks, counts, strict=True):
            terms.append(rho(_modulus_squared(self._promoted(b)), self.loss_scale).sum() / n)
        return torch.stack(terms).sum()

    def linearize(self, residuals: Callable[[], Any]) -> tuple[Tensor, Tensor]:
        """Residual vector ``r`` and Jacobian ``J`` at the current parameters.

        Both include the weights of a robust ``loss``.
        """
        with torch.enable_grad(), LinearTape(self.model, self.params) as tape:
            blocks = self._blocks(residuals())
            result = self._differentiate(tape, self._normalize(blocks, self._weigh(blocks)))
        self._verified = True
        return result

    def _differentiate(
        self, tape: LinearTape, blocks: list[Tensor], stacklevel: int = 4, factors: bool = False
    ) -> tuple[Tensor, Tensor | CotangentCache]:
        """``r`` and ``J``, the latter as a :class:`CotangentCache` if ``factors`` and possible."""
        r = stack_residuals(blocks)
        if self.jacobian != "autograd":
            try:
                factors = factors and len({p.device for p in self.params}) == 1
                J = tape.cotangents(blocks, r.dtype) if factors else tape.jacobian(blocks)
                if not self._verified:
                    self._verify(J, r)
                return r.detach(), J
            except StructureError as err:
                if self.jacobian == "layerwise":
                    raise
                warnings.warn(f"using the slower autograd Jacobian: {err}", stacklevel=stacklevel)
                self.jacobian = "autograd"
        return r.detach(), autograd_jacobian(r, self.params)

    def _factorize(self, tape: LinearTape, blocks: list[Tensor]) -> CotangentCache | None:
        """The Jacobian as a cache if the ``M x M`` system is wanted and ``J`` is large, else ``None``."""
        M = sum(b.numel() * (2 if b.is_complex() else 1) for b in blocks)
        if self.jacobian == "autograd" or self.solver == "exact" or M >= self.num_params:
            return None
        if M * self.num_params * 8 <= STREAM_BYTES or len({p.device for p in self.params}) > 1:
            return None
        if tape.factor_size(blocks) > STREAM_RATIO * M * self.num_params:
            return None
        try:
            J = tape.cotangents(blocks, self.solve_dtype)
            if not self._verified:
                self._verify(J, stack_residuals(blocks))
            return J
        except StructureError:  # raised again, or replaced by autograd, by _differentiate
            return None

    def _verify(self, J: Tensor | CotangentCache, r: Tensor) -> None:
        if not _is_finite(r) or (isinstance(J, Tensor) and not _is_finite(J)):
            raise FloatingPointError(NOT_FINITE)
        error = check_jacobian(J, r, self.params)
        if not math.isfinite(error):
            raise FloatingPointError(NOT_FINITE)
        if not error < torch.finfo(r.dtype).eps ** 0.5:
            raise StructureError(
                f"layerwise Jacobian disagrees with autograd (relative error {error:.1e}); "
                "some residual row depends on more than its own point"
            )

    def _evaluate(self, compute: Callable[[], Any]) -> Any:
        """``compute()`` without a graph, unless the residuals differentiate internally and need one."""
        needed = self.jacobian == "autograd" or self._need_grad_eval
        try:
            with torch.set_grad_enabled(needed):
                return compute()
        except RuntimeError as err:
            if needed or "does not require grad" not in str(err):
                raise
        self._need_grad_eval = True
        with torch.enable_grad():
            return compute()

    def _objective(self, residuals: Callable[[], Any]) -> float:
        return self._objective_tensor(residuals).item()

    def _objective_tensor(self, residuals: Callable[[], Any]) -> Tensor:
        def compute() -> Tensor:
            blocks = self._blocks(residuals())
            r = stack_residuals(self._normalize(blocks))
            if self.loss != "l2":
                return self._robust(blocks, [b.shape[0] for b in blocks])
            return r.detach().to(self.solve_dtype).square().sum()

        return self._evaluate(compute)

    # -- the same, accumulated over chunks of points --------------------------
    def _chunk(self, out) -> dict[Any, Tensor]:
        """Non-empty blocks of one chunk by name, or by position for a tensor or sequence."""
        named = out.items() if isinstance(out, Mapping) else enumerate(self._blocks(out))
        blocks = dict(named)
        if any(b.ndim == 0 for b in blocks.values()):
            raise ValueError("each residual block needs a leading axis over points")
        return {k: b for k, b in blocks.items() if b.shape[0] > 0}

    def _squares(self, blocks: dict[Any, Tensor]) -> dict[Any, Tensor]:
        """What the points of every block of a chunk add to the objective, before the mean is taken."""
        if self.loss != "l2":
            return {k: self._robust([b], [1]) for k, b in blocks.items()}
        return {
            k: stack_residuals([b]).detach().to(self.solve_dtype).square().sum() for k, b in blocks.items()
        }

    def _mean(self, squares: dict[Any, Tensor]) -> Tensor:
        """The objective from sums over all points.

        The same operations at the start of a step and at a trial, so that no rounding error looks
        like a decrease.
        """
        return sum(squares[k] / self._counts[k] for k in squares)

    def _objective_chunked(self, chunks: Callable[[], Iterable[Any]]) -> Tensor:
        def compute() -> tuple[dict[Any, Tensor], dict[Any, int]]:
            sums: dict[Any, Tensor] = {}
            counts: dict[Any, int] = {}
            for out in chunks():
                blocks = self._chunk(out)
                _add_squares(sums, self._squares(blocks))
                for k, b in blocks.items():
                    counts[k] = counts.get(k, 0) + b.shape[0]
            return sums, counts

        sums, counts = self._evaluate(compute)
        if not counts:
            raise ValueError("the residual chunks contain no points")
        self._counts = counts
        return self._mean(sums)

    def _accumulate(self, chunks: Callable[[], Iterable[Any]], new: Callable[[], Any], factors=False):
        """``new()`` with the residuals and Jacobians of all chunks added to it, one at a time."""
        # The mean of a block needs its number of points before the last chunk is seen. Try
        # that of the previous evaluation, and count again if it has changed.
        for count in (not self._counts, True):
            if count:
                self._objective_chunked(chunks)
            sums = new()
            if self._visit(self._counts, chunks, sums.add, factors):
                return sums
            del sums
        raise ValueError("the number of residual points differs between calls of the closure")

    def _visit(self, expected: dict[Any, int], chunks, visit: Callable, factors: bool = False) -> bool:
        """Call ``visit(r, J, squares)`` for every chunk; False if the block sizes are not as expected."""
        left = dict(expected)
        with torch.enable_grad(), LinearTape(self.model, self.params) as tape:
            stream = chunks()
            evaluated = bool(tape._records)  # a list, whose chunks share the records
            for out in stream:
                blocks = self._chunk(out)
                del out
                for k in blocks:
                    left[k] = left.get(k, 0) - blocks[k].shape[0]
                    if left[k] < 0:
                        return False
                if blocks:
                    raw, counts = list(blocks.values()), [expected[k] for k in blocks]
                    squares = self._squares(blocks)
                    if (roots := self._weigh(raw)) is not None:
                        raw = [b * w for b, w in zip(raw, roots, strict=True)]
                    scaled = [b / n**0.5 for b, n in zip(raw, counts, strict=True)]
                    r, J = self._differentiate(tape, scaled, factors=factors)
                    if isinstance(J, CotangentCache):
                        self._label(J, scaled, blocks)
                    del scaled, raw, blocks  # and the graph: the Gram matrix needs some memory too
                    if not evaluated:
                        tape.clear()
                    if not factors:
                        r, J = r.to(self.solve_dtype), J.to(self.solve_dtype)
                    with torch.no_grad():
                        visit(r, J, squares)
                    del r, J  # free this chunk before the next one is evaluated
            tape.clear()
        self._verified = True  # every chunk was checked
        return not any(left.values())

    @staticmethod
    def _label(J: CotangentCache, blocks: Sequence[Tensor], names: Iterable[Any]) -> None:
        start = 0
        for name, b in zip(names, blocks, strict=True):
            J.labels[start] = name
            start += b.numel() * (2 if b.is_complex() else 1)

    # -- parameters as one vector --------------------------------------------
    @property
    def _uniform_params(self) -> bool:
        """One device and dtype, so that all parameters can be handled in one operation."""
        first = self.params[0]
        return all(p.device == first.device and p.dtype == first.dtype for p in self.params)

    def _split(self, flat: Tensor) -> list[Tensor]:
        """Views of a flat vector with the shapes of the parameters."""
        return [v.view_as(p) for v, p in zip(flat.split(self._sizes), self.params, strict=True)]

    @torch.no_grad()
    def _read(self) -> list[Tensor]:
        if not self._uniform_params:
            return [p.clone() for p in self.params]
        base = self._split(self.params[0].new_empty(self.num_params))
        torch._foreach_copy_(base, self.params)
        return base

    @torch.no_grad()
    def _write(self, base: list[Tensor], step: Tensor | None = None) -> None:
        if self._uniform_params:
            torch._foreach_copy_(self.params, base)
            if step is not None:
                torch._foreach_add_(self.params, self._split(step.to(self.params[0].dtype)))
            return
        steps = [None] * len(base) if step is None else self._split(step)
        for p, p0, d in zip(self.params, base, steps, strict=True):
            p.copy_(p0 if d is None else p0 + d.to(p))

    @torch.no_grad()
    def _param_sum(self, like: Tensor) -> Tensor:
        """A number that is finite only if all parameters are, with the device and dtype of ``like``."""
        if self._uniform_params:
            return torch.stack(torch._foreach_norm(self.params, 1)).sum().to(like)
        return sum(p.sum().to(like) for p in self.params)

    def _scale(self, diag: Tensor) -> Tensor:
        """Marquardt's ``D`` from the current ``diag(J^T J)``."""
        if self.scaling == "marquardt_decay":
            self._diag = diag if self._diag is None else torch.maximum(diag, self.scaling_decay * self._diag)
            parts = self._diag.split(self._sizes)
            tops = torch.stack([d.max() for d in parts])
            top = tops.max()
            if not top > 0:
                return torch.ones_like(diag)
            floors = self.scaling_floor * torch.where(tops > 0, tops, top)
            return torch.cat([torch.maximum(d, floor) for d, floor in zip(parts, floors, strict=True)])
        self._diag = diag if self._diag is None else torch.maximum(self._diag, diag)
        top = self._diag.max()
        # Parameters without influence on r still need a positive entry.
        return self._diag.clamp_min(1e-12 * top) if top > 0 else torch.ones_like(diag)

    def _metric(self, squares: Callable[[], Tensor]) -> Tensor | None:
        """``D`` from ``diag(J^T J)``, ``None`` for the identity; also sets an automatic damping."""
        if self.scaling == "identity" and self.damping != "auto":
            return None
        diag = squares()
        if not _is_finite(diag):
            raise FloatingPointError(NOT_FINITE)
        scale = None if self.scaling == "identity" else self._scale(diag)
        if self.damping == "auto":
            top = (diag if scale is None else diag / scale).max().item()
            if not math.isfinite(top):
                raise FloatingPointError(NOT_FINITE)
            self.damping = min(max(1e-2 * top, self.min_damping), self.max_damping)
        return scale

    def _snapshot(self) -> tuple:
        return (
            self.damping,
            self._growth,
            self._diag,
            self._kfac,
            None if self._kfac is None else self._kfac.age,
            self._nystrom,
            None if self._nystrom is None else self._nystrom.age,
            self._gradient_norm,
            self._verified,
            self.jacobian,
            dict(self._counts),
        )

    def _restore(self, snap: tuple, *, full: bool) -> None:
        (
            damping,
            growth,
            diag,
            kfac,
            kfac_age,
            nystrom,
            nystrom_age,
            grad_norm,
            verified,
            jacobian,
            counts,
        ) = snap
        self._diag, self._kfac, self._nystrom, self._gradient_norm = diag, kfac, nystrom, grad_norm
        if kfac is not None and kfac_age is not None:
            kfac.age = kfac_age
        if nystrom is not None and nystrom_age is not None:
            nystrom.age = nystrom_age
        if full:
            self.damping, self._growth = damping, growth
            self._verified, self.jacobian, self._counts = verified, jacobian, counts

    def step(self, residuals: Callable[[], Any]) -> StepInfo:
        """Try steps with increasing damping until one lowers the objective.

        With fewer residuals than parameters, a layerwise Jacobian of more than 64 MiB is not
        stored: ``J D^-1 J^T`` is summed over the parameters, which gives the same step.
        """
        snap = self._snapshot()
        try:
            cg = self.solver == "cg"
            with torch.enable_grad(), LinearTape(self.model, self.params) as tape:
                blocks = self._blocks(residuals())
                roots = self._weigh(blocks)
                objective = self._robust(blocks, [max(b.shape[:1].numel(), 1) for b in blocks])
                blocks = self._normalize(blocks, roots)
                J = None if cg else self._factorize(tape, blocks)
                if J is None:
                    r, J = self._differentiate(tape, blocks, stacklevel=3, factors=cg)
                else:
                    r = stack_residuals(blocks).detach()
                tape.clear()  # and with it the graph, whose memory the solver can use
                del blocks
            self._verified = True
            r = r.to(self.solve_dtype)
            loss = r.square().sum() if objective is None else objective  # as in _objective_tensor
            if cg:
                system, loss = self._krylov(TapeOperator([J], self.solve_dtype), r, loss, self._stored)
                info = self._finish(system, loss, residuals, r, roots)
            elif isinstance(J, CotangentCache):
                info = self._step_streamed(residuals, r, J, loss, roots)
            else:
                J = J.to(self.solve_dtype)
                scale = self._metric(lambda: J.square().sum(0))
                system = DampedSystem(J, r, scale, self.solver, self.mixed_precision, self.tolerance)
                loss, r_total, J_total, rhs_total = _to_host(loss, r.sum(), J.sum(), system.rhs.sum())
                if not (
                    math.isfinite(loss)
                    and _is_finite(r, r_total)
                    and _is_finite(J, J_total)
                    and _is_finite(system.rhs, rhs_total)
                ):
                    raise FloatingPointError(NOT_FINITE)
                info = self._finish(system, loss, residuals, r, roots)
            if not info.accepted:
                self._restore(snap, full=False)
            return info
        except BaseException:
            self._restore(snap, full=True)
            raise

    def _finish(self, system, loss: float, residuals: Callable, r: Tensor, roots) -> StepInfo:
        correct = None
        if self.geodesic:
            system.reuse_factors()
            correct = self._geodesic(system, residuals, r, roots)
        return self._search(system, loss, lambda: self._objective_tensor(residuals), correct)

    def _step_streamed(
        self, residuals: Callable[[], Any], r: Tensor, J: CotangentCache, loss: Tensor, roots
    ) -> StepInfo:
        """The rest of :meth:`step` for a Jacobian that is not stored."""
        # Any entry of J that is not finite shows in the sums of squares.
        squares = J.row_squares() if self.scaling == "identity" else J.column_squares()
        loss, r_total, J_total = _to_host(loss, r.sum(), squares.sum())
        finite = math.isfinite(loss) and _is_finite(r, r_total)
        if finite and self.scaling != "identity":
            finite = math.isfinite(J_total) or _is_finite(squares)
        elif finite and not math.isfinite(J_total):  # the squares of large entries overflow
            finite = all(_is_finite(columns) for _, columns in J.tiles())
        if not finite:
            raise FloatingPointError(NOT_FINITE)
        scale = self._metric(lambda: J.column_squares() if self.scaling == "identity" else squares)
        inv_sqrt = None
        if scale is not None:
            inv_sqrt, squares = scale.rsqrt(), None
        system = _StreamedWoodbury(
            J, r, squares, inv_sqrt, self.mixed_precision, self.tolerance, self.damping
        )
        return self._finish(system, loss, residuals, r, roots)

    def _stored(self, J: TapeOperator) -> TapeOperator:
        """``J`` with its entries in memory if that is affordable and makes products faster."""
        part, (M, P) = J.parts[0], (J.num_rows, J.num_params)
        # In float64 the entries would cost too much time, and float32 would cost accuracy.
        if not isinstance(part, CotangentCache) or part.dtype != torch.float32 or J.device.type != "cuda":
            return J
        if self.cg_max_iters < DENSE_ITERS or not DENSE_ENTRIES <= M * P <= DENSE_BYTES // 4:
            return J
        free = torch.cuda.mem_get_info(J.device)[0]
        free += torch.cuda.memory_reserved(J.device) - torch.cuda.memory_allocated(J.device)
        if M * P * 4 > free // 4:
            return J
        try:
            dense = torch.zeros(M, P, dtype=part.dtype, device=J.device)
            for columns, tile in J.tiles(part):
                dense[:, columns] = tile
        except torch.OutOfMemoryError:
            return J
        return TapeOperator([dense], self.solve_dtype)

    def _krylov(
        self, J: TapeOperator, r: Tensor, loss: Tensor, store: Callable = lambda J: J
    ) -> tuple[_KrylovSystem, float]:
        """The system of ``solver="cg"`` and the objective, for normalised residuals ``r``.

        ``store`` may replace ``J`` by a faster operator for the iterations.
        """
        gradient = J.vjp(r)
        loss, r_total, g_total, norm = _to_host(loss, r.sum(), gradient.sum(), gradient.norm())
        # Entries of J that are not finite show in the gradient.
        if not (
            math.isfinite(loss)
            and math.isfinite(norm)
            and _is_finite(r, r_total)
            and _is_finite(gradient, g_total)
        ):
            raise FloatingPointError(NOT_FINITE)
        scale = self._metric(J.column_squares)
        tolerance, before = self.tolerance, self._gradient_norm
        if tolerance == 0:  # solve accurately only when the linear model has proved to be good
            tolerance = min(max(0.9 * (norm / before) ** 2, 1e-4), 0.25) if before else 1e-3
        self._gradient_norm = norm
        M = self._preconditioner(J, scale)
        system = _KrylovSystem(
            store(J), r, gradient, scale, M, tolerance, self.cg_max_iters, self.trust_radius
        )
        return system, loss

    def _preconditioner(self, J: TapeOperator, scale: Tensor | None) -> Callable[[float], Callable]:
        """A function of the damping that returns an approximate inverse of ``J^T J + lambda D``."""

        def current(factors, make: Callable):
            if factors is None or factors.age >= self.cg_kfac_refresh or not factors.fits(J):
                factors = make()
            factors.age += 1
            return factors

        if self.cg_precond == "nystrom":
            self._nystrom = current(self._nystrom, lambda: _NystromFactors(J, scale, self.cg_nystrom_rank))
            return self._nystrom.inverse
        if self.cg_precond == "kfac" or (self.cg_precond == "auto" and self.num_params >= KFAC_PARAMS):
            offsets = lambda: LinearTape(self.model, self.params).offsets  # noqa: E731
            self._kfac = current(self._kfac, lambda: _KroneckerFactors(J, offsets()))
            if self._kfac.layers or self.cg_precond == "kfac":
                return lambda damping: self._kfac.inverse(damping, scale, self.cg_kfac_damping)
        if scale is None:
            return lambda damping: lambda v: v
        return lambda damping: lambda v: v / scale

    def _geodesic(
        self, system, residuals: Callable[[], Any], r: Tensor, roots: list[Tensor] | None
    ) -> Callable[[list[Tensor], Tensor, float], tuple[Tensor, float]]:
        """Adds the second-order term of the geodesic to a step, if it is small and helps."""

        def norm(v: Tensor) -> Tensor:
            return v.norm() if system.scale is None else (v.square() * system.scale).sum().sqrt()

        def correct(base: list[Tensor], v: Tensor, predicted: float) -> tuple[Tensor, float]:
            h = self.geodesic_h
            self._write(base, h * v)
            moved = self._evaluate(lambda: stack_residuals(self._normalize(self._blocks(residuals()), roots)))
            second = (2 / h**2) * (moved.detach().to(r) - r - h * system.jvp(v))
            if not _is_finite(second):
                return v, predicted
            a = system.step_for(second, self.damping)
            if a is None:
                return v, predicted
            a = 0.5 * a
            u = system.jvp(v + a)
            decrease = -torch.dot(2 * r + u, u)
            size, limit, length, better = _to_host(
                2 * norm(a), self.geodesic_alpha * norm(v), norm(v + a), decrease
            )
            inside = self.trust_radius is None or length <= self.trust_radius
            if inside and size <= limit and math.isfinite(better) and better > 0:  # False for nan
                return v + a, better
            return v, predicted

        return correct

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

        With ``solver="cg"`` there is no ``P^2`` either: the layer inputs and cotangents of all chunks
        are kept up to 2 GiB (or a quarter of the GPU's memory). Beyond that every product with ``J``
        evaluates the chunks again, which is much slower.

        The first call evaluates the residuals once more to count the points per block, and
        so does a call after the number of points has changed.
        """
        if self.solver == "woodbury":
            raise ValueError("step_chunked solves the P x P system; use solver='auto', 'exact' or 'cg'")
        if self.geodesic:
            raise ValueError("geodesic acceleration needs step(); step_chunked keeps no Jacobian")
        snap = self._snapshot()
        try:
            P, dtype = self.num_params, self.solve_dtype
            if self.solver == "cg":
                kept = self._accumulate(residual_chunks, lambda: _KeptChunks(dtype, None), factors=True)
                J = self._chunked_operator(kept, residual_chunks)
                system, loss = self._krylov(J, torch.cat(kept.r), self._mean(kept.squares), self._batch_cg)
            else:
                sums = self._accumulate(residual_chunks, lambda: _NormalSums(P, dtype, None))
                G, g, loss = sums.G.lower(), sums.g, self._mean(sums.squares)
                del sums
                diag = G.diagonal().clone()
                if not (_is_finite(loss) and _is_finite(g) and _is_finite(diag)):
                    raise FloatingPointError(NOT_FINITE)
                system, loss = _NormalEquations(G, g, self._metric(lambda: diag)), loss.item()
            info = self._search(system, loss, lambda: self._objective_chunked(residual_chunks))
            if not info.accepted:
                self._restore(snap, full=False)
            return info
        except BaseException:
            self._restore(snap, full=True)
            raise

    def _batch_cg(self, J: TapeOperator) -> TapeOperator:
        if self.cg_batch_chunks and J.device.type == "cuda" and self.cg_max_iters > 1:
            return J.batch_chunks(CG_BATCH_BYTES)
        return J

    def _chunked_operator(self, kept: _KeptChunks, chunks: Callable[[], Iterable[Any]]) -> TapeOperator:
        """The Jacobian over all chunks at the current parameters, which may change afterwards."""
        if kept.parts is not None:
            J = TapeOperator(kept.parts, self.solve_dtype)
            kept.parts = None  # hand ownership to J so batches can release the original factors
            return J
        base, counts = self._read(), dict(self._counts)

        def source(call: Callable[[Any], None]) -> None:
            self._write(base)  # a rejected trial may have moved the parameters
            if not self._visit(counts, chunks, lambda r, J, squares: call(J), factors=True):
                raise ValueError("the number of residual points differs between calls of the closure")

        rows, device = sum(len(r) for r in kept.r), kept.device
        return TapeOperator(
            (), self.solve_dtype, source=source, num_rows=rows, num_params=self.num_params, device=device
        )

    def _search(
        self, system, loss: float, objective: Callable[[], Tensor], correct: Callable | None = None
    ) -> StepInfo:
        base = self._read()
        start_damping = self.damping
        ratio, trials = float("nan"), 0
        try:
            while trials < self.max_trials:
                trials += 1
                solved = system.solve(self.damping)
                if solved is not None:
                    step, predicted = solved if correct is None else correct(base, *solved)
                    self._write(base, step)
                    value = objective()
                    new, total = _to_host(value, self._param_sum(value))
                    ratio = (loss - new) / predicted if predicted > 0 else float("nan")
                    # False for nan and inf. A step may also overflow in the precision of the parameters.
                    if new < loss and (
                        math.isfinite(total) or all(_is_finite(p.detach()) for p in self.params)
                    ):
                        self._relax(ratio)
                        base = None
                        return StepInfo(new, loss, True, self.damping, ratio, trials)
                if self.damping >= self.max_damping:
                    break
                self.damping = min(self.damping * self._growth, self.max_damping)
                self._growth *= 2
            self.damping = min(self.damping, max(start_damping * 10.0, 1e2))
            self._growth = 2.0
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

    def reset(self, damping: float | str | None = None) -> None:
        """Forget curvature history, e.g. after changing the residual. Keeps parameters.

        With ``damping="auto"``, here or in the constructor, the next step chooses the damping again.
        """
        if isinstance(damping, str) and damping != "auto":
            raise ValueError(f"damping must be a number or 'auto', got {damping!r}")
        if damping not in (None, "auto") and not self.min_damping <= damping <= self.max_damping:
            raise ValueError("need min_damping <= damping <= max_damping")
        self._diag, self._growth, self._verified = None, 2.0, False
        self._need_grad_eval = False
        self._counts = {}
        self._gradient_norm = self._kfac = self._nystrom = None
        if damping is None and self._auto_damping:
            damping = "auto"
        if damping is not None:
            self.damping = damping

    def resampled(self, decay_scaling: float | None = None) -> None:
        """Tell the optimiser that the points have changed a lot, so that old curvature misleads.

        Forgets rejections, the progress of the gradient and the preconditioner of
        ``solver="cg"``, but keeps the damping. ``decay_scaling`` multiplies the running maximum of
        ``scaling="marquardt"``. There is no need to call this for fresh points from the same
        distribution at every step.
        """
        if decay_scaling is not None and not 0 <= decay_scaling <= 1:
            raise ValueError("decay_scaling must lie in [0, 1]")
        self._growth = 2.0
        self._gradient_norm = self._kfac = self._nystrom = None
        if decay_scaling is not None and self._diag is not None:
            self._diag = self._diag * decay_scaling

    def state_dict(self) -> dict[str, Any]:
        """What the next step depends on, except for the preconditioner, which is made anew."""
        diag = None if self._diag is None else self._diag.clone()
        return {
            "damping": self.damping,
            "growth": self._growth,
            "diag": diag,
            "auto_damping": self._auto_damping,
            "scaling_decay": self.scaling_decay,
            "scaling_floor": self.scaling_floor,
            "gradient_norm": self._gradient_norm,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Load the result of :meth:`state_dict`, also of versions that saved the first three only."""
        self.damping, self._growth = state["damping"], state["growth"]
        self._auto_damping = state.get("auto_damping", self._auto_damping)
        self.scaling_decay = state.get("scaling_decay", self.scaling_decay)
        self.scaling_floor = state.get("scaling_floor", self.scaling_floor)
        self._gradient_norm, self._kfac, self._nystrom = state.get("gradient_norm"), None, None
        diag = state["diag"]
        self._diag = None if diag is None else diag.to(self.params[0].device, self.solve_dtype)


def balance_blocks(
    model: nn.Module,
    blocks: Callable[[], Any] | Sequence[Tensor] | Mapping[Any, Tensor],
    *,
    method: str = "ntk",
    eps: float = 1e-8,
    clip: tuple[float, float] = (1e-3, 1e3),
    ema: float | None = None,
    prev: Sequence[float] | Mapping[Any, float] | None = None,
) -> list[float] | dict[Any, float]:
    """Weights that let every residual block train at a similar rate (Wang, Yu and Perdikaris, 2022).

    The weight of block ``b`` is proportional to ``1 / (T_b + eps)``, where ``T_b = |J_b|^2 / N_b``
    is the trace of its neural tangent kernel per point. The geometric mean of all weights is one.
    A weight belongs to the mean square of the block, so multiply the residuals by its square root.
    Keep the weights fixed for many steps: :meth:`LevenbergMarquardt.step` compares values of one
    objective. Example::

        w = fl.balance_blocks(net, closure)
        balanced = lambda: [v**0.5 * b for v, b in zip(w, closure())]

    Args:
        model: its trainable parameters define ``J``.
        blocks: the residual closure. Residuals that were computed before also work, but need one
            backward pass for every row.
        method: only ``"ntk"``.
        clip: bounds on the weights, applied last.
        ema: with ``prev``, the share of the old weights in a mean of logarithms (default 0.9).
        prev: weights returned by the last call.

    Returns a dict if ``blocks`` is one, otherwise a list. Blocks that do not depend on the
    parameters get the weight one.
    """
    if method != "ntk":
        raise ValueError(f"unknown method {method!r}")
    if not (eps >= 0 and 0 < clip[0] <= clip[1]):
        raise ValueError("need eps >= 0 and 0 < clip[0] <= clip[1]")
    ema = 0.9 if ema is None else ema
    if not 0 <= ema <= 1:
        raise ValueError("ema must lie in [0, 1]")
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise ValueError("model has no trainable parameters")
    if any(p.is_complex() for p in params):
        raise ValueError(
            "parameters must be real; represent complex fields with real channels and complex_output=True"
        )
    names, tensors, tape = None, blocks, None
    with torch.enable_grad():
        if callable(blocks):
            with LinearTape(model, params) as tape:
                tensors = blocks()
        try:
            if isinstance(tensors, Mapping):
                names, tensors = list(tensors), list(tensors.values())
            tensors = LevenbergMarquardt._blocks(tensors)
            scaled = LevenbergMarquardt._normalize(tensors)
            traces = _block_traces(scaled, params, tape)
        finally:
            if tape is not None:
                tape.clear()
    if not all(math.isfinite(t) for t in traces):
        raise FloatingPointError(NOT_FINITE)
    logs = [-math.log(t + eps) if t > 0 else None for t in traces]
    used = [v for v in logs if v is not None]
    mean = sum(used) / max(len(used), 1)
    logs = [0.0 if v is None else v - mean for v in logs]
    if prev is not None:
        old = [prev[k] for k in names] if names is not None else list(prev)
        logs = [ema * math.log(w) + (1 - ema) * v for w, v in zip(old, logs, strict=True)]
    weights = [min(max(math.exp(v), clip[0]), clip[1]) for v in logs]
    return weights if names is None else dict(zip(names, weights, strict=True))


def _block_traces(blocks: list[Tensor], params: list[nn.Parameter], tape: LinearTape | None) -> list[float]:
    """``|J_b|^2`` for every block."""
    rows = [stack_residuals([b]) for b in blocks]
    if tape is not None and len({p.device for p in params}) == 1:
        with contextlib.suppress(StructureError):
            r = torch.cat(rows)
            J = tape.cotangents(blocks, torch.float64)
            if r.requires_grad and check_jacobian(J, r, params) < torch.finfo(r.dtype).eps ** 0.5:
                return [part.sum().item() for part in J.row_squares().split([len(b) for b in rows])]
    traces = []
    for b in rows:
        parts = b.split(256) if b.requires_grad else ()
        traces.append(sum(autograd_jacobian(p, params).double().square().sum().item() for p in parts))
    return traces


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
    damping = "auto" if opt._auto_damping else opt.damping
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
