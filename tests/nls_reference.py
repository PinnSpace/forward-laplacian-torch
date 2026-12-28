r"""Independent reference for nonlinear Schrödinger equations: split-step solver and exact solutions.

Everything here solves

.. math:: i \psi_t + \tfrac12 \Delta \psi + \kappa |\psi|^2 \psi - V \psi = 0 ,

which is focusing for ``kappa > 0``. Nothing is imported from ``fltorch``.
"""

import math
from collections.abc import Callable

import torch
from torch import Tensor

_W1 = 1 / (2 - 2 ** (1 / 3))
# Yoshida's symmetric composition of three Strang steps cancels their error of third order.
SUBSTEPS = {2: (1.0,), 4: (_W1, 1 - 2 * _W1, _W1)}


def fourier_grid(n: int, L: float, dim: int = 1) -> Tensor:
    """Points of the periodic box ``[-L/2, L/2)^dim``, shape ``(n, ..., n, dim)``."""
    x = (torch.arange(n, dtype=torch.float64) - n // 2) * (L / n)
    return torch.stack(torch.meshgrid(*[x] * dim, indexing="ij"), -1)


def _k_squared(psi: Tensor, L: float) -> Tensor:
    axes = [2 * math.pi * torch.fft.fftfreq(n, d=L / n, dtype=torch.float64) for n in psi.shape]
    return sum(k**2 for k in torch.meshgrid(*axes, indexing="ij")).to(psi.device)


def split_step_nls(
    psi0: Tensor,
    L: float,
    dt: float,
    steps: int,
    kappa: float,
    potential: float | Tensor | Callable[[float], Tensor] = 0.0,
    order: int = 4,
) -> Tensor:
    """``psi`` after ``steps`` steps of size ``dt`` on the periodic grid of :func:`fourier_grid`.

    Args:
        psi0: values at ``t = 0``, one axis per dimension (1-D or 2-D).
        L: length of the box in every dimension.
        potential: a number, values on the grid, or a function of time that returns them.
        order: 4 (Yoshida) or 2 (Strang).
    """
    if psi0.ndim not in (1, 2):
        raise ValueError("psi0 must have one or two axes")
    psi, k2 = psi0.to(torch.complex128), _k_squared(psi0, L)
    substeps = [w * dt for w in SUBSTEPS[order]]
    kinetic = [torch.exp(-0.5j * h * k2) for h in substeps]
    V = potential if callable(potential) else lambda t: potential

    def local(u: Tensor, h: float, t: float) -> Tensor:
        return u * torch.exp(-1j * h * (V(t) - kappa * (u.real**2 + u.imag**2)))

    for step in range(steps):
        t = step * dt
        for h, phase in zip(substeps, kinetic, strict=True):
            psi = torch.fft.ifftn(torch.fft.fftn(local(psi, h / 2, t)) * phase)
            t += h  # time advances with the kinetic part, so V may depend on it
            psi = local(psi, h / 2, t)
    return psi


def nls_mass(psi: Tensor, L: float) -> float:
    """``int |psi|^2``, conserved for every real potential."""
    return ((L**psi.ndim / psi.numel()) * psi.abs().square().sum()).item()


def nls_energy(psi: Tensor, L: float, kappa: float, potential: float | Tensor = 0.0) -> float:
    """``int |grad psi|^2 / 2 + V |psi|^2 - kappa |psi|^4 / 2``, conserved if ``V`` is constant in time."""
    rho, n = psi.abs().square(), psi.numel()
    kinetic = (_k_squared(psi, L) * torch.fft.fftn(psi).abs().square()).sum() / (2 * n)
    return ((L**psi.ndim / n) * (kinetic + (potential * rho - 0.5 * kappa * rho**2).sum())).item()


# -- exact solutions, as functions of x of shape (..., d) and t that broadcasts with x[..., 0] ---
def bright_soliton(x, t, kappa=1.0, amplitude=1.0, velocity=0.5):
    """``A sech(sqrt(kappa) A (x - v t))`` moving with velocity ``v``; focusing."""
    x = x[..., 0]
    phase = velocity * x + 0.5 * (kappa * amplitude**2 - velocity**2) * t
    return amplitude / torch.cosh(math.sqrt(kappa) * amplitude * (x - velocity * t)) * torch.exp(1j * phase)


def black_soliton(x, t, kappa=-1.0, amplitude=1.0):
    """A dark soliton at rest, whose density vanishes at ``x = 0``; defocusing."""
    return gray_soliton(x, t, kappa, amplitude, angle=0.0)


def gray_soliton(x, t, kappa=-1.0, amplitude=1.0, angle=0.6):
    """A dark soliton moving at ``sin(angle)`` times the speed of sound ``A sqrt(-kappa)``; defocusing."""
    sound = amplitude * math.sqrt(-kappa)
    xi = sound * math.cos(angle) * (x[..., 0] - sound * math.sin(angle) * t)
    profile = torch.complex(math.cos(angle) * torch.tanh(xi), torch.full_like(xi, math.sin(angle)))
    return amplitude * profile * torch.exp(-1j * sound**2 * t)


def plane_wave(x, t, kappa=1.0, amplitude=0.8, k=1.3):
    return amplitude * torch.exp(1j * (k * x[..., 0] - (0.5 * k**2 - kappa * amplitude**2) * t))


def _comoving(x, t, velocity):
    return sum((x[..., i] - v * t) ** 2 for i, v in enumerate(velocity))


def moving_gaussian(x, t, amplitude=0.9, alpha=1.0, velocity=(0.6, -0.4)):
    """The ground state of a harmonic trap that moves with ``velocity``, in two dimensions."""
    phase = sum(v * x[..., i] for i, v in enumerate(velocity))
    phase = phase - (0.5 * sum(v**2 for v in velocity) + 0.5 * alpha * len(velocity)) * t
    return amplitude * torch.exp(-0.5 * alpha * _comoving(x, t, velocity)) * torch.exp(1j * phase)


def moving_gaussian_potential(x, t, kappa=1.0, amplitude=0.9, alpha=1.0, velocity=(0.6, -0.4)):
    """The moving trap, plus a term that cancels the nonlinearity for :func:`moving_gaussian`."""
    r2 = _comoving(x, t, velocity)
    return 0.5 * alpha**2 * r2 + kappa * amplitude**2 * torch.exp(-alpha * r2)
