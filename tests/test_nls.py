"""The nonlinear Schrödinger equation: exact solutions, an independent solver, and trained networks."""

import math

import nls_reference as nls
import pytest
import torch
from reference import rel

import fltorch as fl

# name: (psi(x, t), kappa, V(x, t), dimension)
SOLUTIONS = {
    "bright": (nls.bright_soliton, 1.0, None, 1),
    "black": (nls.black_soliton, -1.0, None, 1),
    "gray": (nls.gray_soliton, -1.0, None, 1),
    "plane": (nls.plane_wave, 1.0, None, 1),
    "gaussian": (nls.moving_gaussian, 1.0, nls.moving_gaussian_potential, 2),
}


def _autograd_residual(psi, z, kappa, V):
    """``i psi_t + lap psi / 2 + kappa |psi|^2 psi - V psi`` by nested ``torch.autograd.grad``."""
    z = z.clone().requires_grad_(True)
    d = z.shape[1] - 1
    value = psi(z[:, :d], z[:, d])

    def gradient(f):
        return torch.autograd.grad(f.sum(), z, create_graph=True)[0]

    dt, lap = [], []
    for part in (value.real, value.imag):
        g = gradient(part)
        dt.append(g[:, d])
        lap.append(sum(gradient(g[:, i])[:, i] for i in range(d)))
    potential = 0.0 if V is None else V(z[:, :d], z[:, d])
    r = 1j * torch.complex(*dt) + 0.5 * torch.complex(*lap)
    return (r + (kappa * value.abs().square() - potential) * value).detach()


@pytest.mark.parametrize("name", list(SOLUTIONS))
def test_exact_solutions(name):
    psi, kappa, V, d = SOLUTIONS[name]
    z = 4 * torch.rand(300, d + 1) - 2
    assert _autograd_residual(psi, z, kappa, V).abs().max() < 1e-14
    # A wrong coefficient is not hidden by the test.
    assert _autograd_residual(psi, z, 1.01 * kappa, V).abs().max() > 1e-4


@pytest.mark.parametrize("parameters", [(2.0, 1.3, -0.7), (0.5, 0.8, 0.0)])
def test_exact_solitons_for_other_parameters(parameters):
    kappa, amplitude, speed = parameters
    z = 4 * torch.rand(300, 2) - 2
    bright = _autograd_residual(
        lambda x, t: nls.bright_soliton(x, t, kappa, amplitude, speed), z, kappa, None
    )
    gray = _autograd_residual(lambda x, t: nls.gray_soliton(x, t, -kappa, amplitude, speed), z, -kappa, None)
    assert bright.abs().max() < 5e-14 and gray.abs().max() < 5e-14


def _soliton_errors(order, sizes, L=80.0, n=512, T=1.0):
    x = nls.fourier_grid(n, L)
    exact = nls.bright_soliton(x, torch.tensor(T))
    start = nls.bright_soliton(x, torch.tensor(0.0))
    return [rel(nls.split_step_nls(start, L, T / m, m, 1.0, order=order), exact) for m in sizes]


@pytest.mark.parametrize("order", [2, 4])
def test_split_step_converges_at_its_order(order):
    a, b, c = _soliton_errors(order, (100, 200, 400) if order == 4 else (50, 100, 200))
    low, high = (15, 17) if order == 4 else (3.9, 4.1)
    assert low < a / b < high and low < b / c < high
    if order == 4:
        assert c < 1e-10


def test_split_step_conserves_mass_and_energy():
    L, x = 80.0, nls.fourier_grid(512, 80.0)
    psi0 = nls.bright_soliton(x, torch.tensor(0.0))
    psi = nls.split_step_nls(psi0, L, 1 / 1000, 1000, 1.0)
    mass, energy = nls.nls_mass(psi0, L), nls.nls_energy(psi0, L, 1.0)
    assert mass == pytest.approx(2, rel=1e-13)
    assert energy == pytest.approx(0.5**2 - 1 / 3, rel=1e-12)  # v^2 M / 2 - 1 / 3
    assert abs(nls.nls_mass(psi, L) - mass) < 1e-12 * mass
    assert abs(nls.nls_energy(psi, L, 1.0) - energy) < 1e-12


def test_split_step_in_two_dimensions_with_a_moving_potential():
    L, x = 20.0, nls.fourier_grid(64, 20.0, dim=2)
    start, exact = (nls.moving_gaussian(x, torch.tensor(t)) for t in (0.0, 0.5))
    errors = [
        rel(
            nls.split_step_nls(start, L, 0.5 / m, m, 1.0, lambda t: nls.moving_gaussian_potential(x, t)),
            exact,
        )
        for m in (25, 50)
    ]
    assert errors[1] < 1e-7 and 14 < errors[0] / errors[1] < 18


def test_split_step_with_fltorch_derivatives():
    """The residual that networks are trained on vanishes for the exact soliton."""

    def psi(z):
        x, t = z[..., :1], z[..., 1:]
        phase, s = 0.5 * x + 0.375 * t, x - 0.5 * t
        sech = 2 / (torch.exp(s) + torch.exp(-s))
        return torch.cat([sech * torch.cos(phase), sech * torch.sin(phase)], -1)

    z = 4 * torch.rand(100, 2) - 2
    assert rel(fl.as_complex(psi(z))[:, 0], nls.bright_soliton(z[:, :1], z[:, 1])) < 1e-14
    assert _residual(psi, z, 1.0, 0.0).abs().max() < 1e-13


def _residual(net, z, kappa, V):
    out = fl.forward_laplacian(net, z, dims=[0], complex_output=True)
    psi = out.value
    return 1j * out.grad[..., 1] + 0.5 * out.lap + kappa * psi.abs().square() * psi - V * psi


def _train(psi0, wall, kappa, V, half, steps):
    """A network for ``t in [0, 1]`` on ``[-half, half]`` from the initial and wall values only."""
    net = fl.mlp([2, 32, 32, 2])
    size, corner = torch.tensor([2 * half, 1.0]), torch.tensor([half, 0.0])
    z, z0, zb = (torch.rand(n, 2) * size - corner for n in (1024, 128, 64))
    z0[:, 1] = 0
    zb[:32, 0], zb[32:, 0] = -half, half
    target0, target_b = psi0(z0[:, :1])[:, None], wall(zb)[:, None]

    def closure():
        return {
            "pde": _residual(net, z, kappa, V(z[:, :1])),
            "ic": 3 * (fl.as_complex(net(z0)) - target0),
            "bc": fl.as_complex(net(zb)) - target_b,
        }

    opt = fl.LevenbergMarquardt(net)
    for _ in range(steps):
        opt.step(closure)
    return net


CROSS_CHECKS = {
    # An integrable case, and one without a formula: a displaced cloud in a trap that repels itself.
    "bright soliton": (1.0, lambda x: 0.0 * x, lambda x: nls.bright_soliton(x, torch.zeros(()))),
    "trapped gas": (
        -1.0,
        lambda x: 0.5 * x**2,
        lambda x: math.pi**-0.25 * torch.exp(-0.5 * (x[..., 0] - 0.8) ** 2).to(torch.complex128),
    ),
}


@pytest.mark.parametrize("name", list(CROSS_CHECKS))
def test_trained_network_agrees_with_the_split_step_solver(name):
    kappa, V, psi0 = CROSS_CHECKS[name]
    half, L, m = 6.0, 40.0, 50

    def wall(z):
        return nls.bright_soliton(z[:, :1], z[:, 1]) if kappa > 0 else torch.zeros(len(z)) * 1j

    net = _train(psi0, wall, kappa, V, half, steps=60)
    x = nls.fourier_grid(512, L)
    reference, inside = psi0(x), x[:, 0].abs() <= half
    grid = V(x)[:, 0]
    mass, energy = nls.nls_mass(reference, L), nls.nls_energy(reference, L, kappa, grid)
    values, expected = [], []
    for quarter in range(5):
        if quarter:
            reference = nls.split_step_nls(reference, L, 0.25 / m, m, kappa, grid)
        z = torch.cat([x, torch.full_like(x, 0.25 * quarter)], -1)[inside]
        values.append(fl.as_complex(net(z).detach())[:, 0])
        expected.append(reference[inside])
    assert abs(nls.nls_mass(reference, L) / mass - 1) < 1e-12
    assert abs(nls.nls_energy(reference, L, kappa, grid) / energy - 1) < 1e-8
    if kappa > 0:
        assert rel(reference, nls.bright_soliton(x, torch.tensor(1.0))) < 1e-8
    else:  # the solution does move
        assert rel(expected[-1].abs(), expected[0].abs()) > 0.1
    assert rel(torch.stack(values), torch.stack(expected)) < 1e-2
