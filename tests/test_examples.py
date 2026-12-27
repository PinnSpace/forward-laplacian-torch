"""Short runs of the examples; the full comparisons live in benchmarks/."""

import sys
from pathlib import Path

import torch
from reference import TOL, rel

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))

import helmholtz_4d  # noqa: E402
import schrodinger_oscillator as oscillator  # noqa: E402

import fltorch as fl  # noqa: E402


def test_helmholtz_exact_solution_has_zero_residual():
    x, xb = helmholtz_4d.sample(50, 20, "cpu")

    def u(y):
        s = torch.sin(torch.pi * y)
        return s[..., :1] * s[..., 1:2] * s[..., 2:3] * s[..., 3:]

    pde, boundary = helmholtz_4d.residuals(u, x, xb, 3.0)()
    assert pde.abs().max() < 1e-12 and boundary.abs().max() < 1e-12


def test_coherent_state_solves_the_equation():
    from reference import func_derivatives

    for dim in (1, 2):
        z = 2 * torch.rand(40, dim + 1) - 1
        f, g, h = func_derivatives(lambda p: torch.view_as_real(oscillator.exact(p)).flatten(1), z)
        psi, dt = fl.as_complex(f), torch.complex(g[:, 0, -1], g[:, 1, -1])
        lap = fl.as_complex(sum(h[..., i, i] for i in range(dim)))[:, 0]
        r = 1j * dt + 0.5 * lap - 0.5 * (z[:, :-1] ** 2).sum(1) * psi[:, 0]
        assert r.abs().max() < 1e-12


def test_both_derivative_backends_give_the_same_residual():
    model = oscillator.Wavefunction(2, 8, 1.0)
    points = oscillator.sample((0.0, 0.5), 2, 30, 10, 10, "cpu")
    a = oscillator.residuals(model, points, None, "forward")()
    b = oscillator.residuals(model, points, None, "autograd")()
    for p, q in zip(a, b, strict=True):
        assert rel(p.detach(), q.detach()) < TOL


def test_short_runs():
    _, h = helmholtz_4d.run("lm", steps=30, width=16, n=400, nb=200)
    assert h[-1][2] < 0.3 * h[0][2]
    _, h = helmholtz_4d.run("adam-autograd", seconds=0.2, width=8, n=50, nb=20)
    assert h
    _, spans, h = oscillator.run("lm", windows=2, steps=8, t_max=0.5, width=8)
    assert len(oscillator.window_times(h, 2)) == len(spans) == 2
