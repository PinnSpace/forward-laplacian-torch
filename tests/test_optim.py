import math
import warnings

import pytest
import torch
from reference import TOL, param_jacobian, rel
from torch import nn

import fltorch as fl
from fltorch.jacobian import autograd_jacobian, check_jacobian, stack_residuals

ACTIVATIONS = ["tanh", "silu", "gelu", "sin"]


def nested_laplacian(f, x):
    """Reference Laplacian, differentiable in the parameters under ``torch.func``."""
    from torch.func import hessian, vmap

    h = vmap(hessian(lambda p: f(p.unsqueeze(0)).squeeze(0)))(x)
    return h.diagonal(dim1=-2, dim2=-1).sum(-1)


@pytest.mark.parametrize("activation", ACTIVATIONS)
def test_real_jacobian(activation, device):
    net = fl.mlp([3, 10, 10, 1], activation).to(device)
    x = torch.randn(13, 3, device=device)
    opt = fl.LevenbergMarquardt(net, jacobian="layerwise")

    def residual():
        u, _, lap = fl.forward_laplacian(net, x)
        return lap + u**3

    r, J = opt.linearize(residual)
    J0 = param_jacobian(net, lambda f, y: nested_laplacian(f, y) + f(y) ** 3, x) / math.sqrt(13)
    assert rel(J, J0) < TOL
    assert rel(r, residual().detach().reshape(-1) / math.sqrt(13)) < TOL


@pytest.mark.parametrize("activation", ACTIVATIONS)
def test_complex_jacobian(activation, device):
    """Residual of i psi_t + 1/2 Lap psi - |psi|^2 psi, with t the last coordinate."""
    from torch.func import hessian, jacrev, vmap

    net = fl.mlp([3, 10, 10, 2], activation).to(device)
    x = torch.randn(9, 3, device=device)

    def residual():
        psi, dpsi, lap = fl.forward_laplacian(net, x, dims=[0, 1], complex_output=True)
        return 1j * dpsi[..., 2] + 0.5 * lap - (psi * psi.conj()) * psi

    def reference(f, y):
        def single(p):
            return f(p.unsqueeze(0)).squeeze(0)

        u, g, h = f(y), vmap(jacrev(single))(y), vmap(hessian(single))(y)
        lap = h[..., 0, 0] + h[..., 1, 1]
        rho = (u**2).sum(-1)
        re = -g[:, 1, 2] + 0.5 * lap[:, 0] - rho * u[:, 0]
        im = g[:, 0, 2] + 0.5 * lap[:, 1] - rho * u[:, 1]
        return torch.stack([re, im], -1)

    r, J = fl.LevenbergMarquardt(net, jacobian="layerwise").linearize(residual)
    assert rel(r, reference(net, x).detach().reshape(-1) / 3) < TOL
    assert rel(J, param_jacobian(net, reference, x) / 3) < TOL


def test_blocks_with_different_points_and_shared_network():
    net = fl.mlp([2, 8, 8, 2])
    a, b, c = torch.randn(6, 2), torch.randn(4, 2), torch.randn(4, 2)

    def blocks():
        return {
            "pde": fl.forward_laplacian(net, a).lap,
            "periodic": 3.0 * (net(b) - net(c)),
            "grad": fl.forward_laplacian(net, b).grad,
        }

    r, J = fl.LevenbergMarquardt(net, jacobian="layerwise").linearize(blocks)
    r2 = stack_residuals([v / v.shape[0] ** 0.5 for v in blocks().values()])
    assert J.shape == (6 * 2 + 4 * 2 + 4 * 4, sum(p.numel() for p in net.parameters()))
    assert rel(r, r2.detach()) < TOL
    assert rel(J, autograd_jacobian(r2, list(net.parameters()), chunk=5)) < TOL


def test_frozen_layers_and_reused_layer():
    shared = nn.Linear(6, 6)
    net = nn.Sequential(nn.Linear(2, 6), nn.Tanh(), shared, nn.Tanh(), shared, nn.Tanh(), nn.Linear(6, 1))
    net[0].requires_grad_(False)
    net[-1].bias.requires_grad_(False)
    x = torch.randn(7, 2)
    opt = fl.LevenbergMarquardt(net, jacobian="layerwise")
    r, J = opt.linearize(lambda: fl.forward_laplacian(net, x).lap)
    r2 = stack_residuals([fl.forward_laplacian(net, x).lap]) / math.sqrt(7)
    assert rel(J, autograd_jacobian(r2, opt.params)) < TOL


def _svd_step(J, r, D, damping):
    """Reference step from the SVD of ``J D^(-1/2)``, accurate for any damping."""
    w = torch.ones(J.shape[1], device=J.device) if D is None else D.rsqrt()
    U, S, Vh = torch.linalg.svd(J * w, full_matrices=False)
    return -w * (Vh.mT @ (S / (S**2 + damping) * (U.mT @ r)))


@pytest.mark.parametrize("shape", [(40, 15), (15, 40), (20, 20)])
@pytest.mark.parametrize("scaled", [True, False])
@pytest.mark.parametrize("damping", [10.0, 1.0, 1e-1])
def test_exact_and_woodbury_steps_agree(shape, scaled, damping, device):
    J, r = torch.randn(shape, device=device), torch.randn(shape[0], device=device)
    D = 10 ** (2 * torch.rand(shape[1], device=device) - 1) if scaled else None
    a, pa = fl.DampedSystem(J, r, D, "exact").solve(damping)
    b, pb = fl.DampedSystem(J, r, D, "woodbury").solve(damping)
    assert rel(a, b) < TOL
    assert abs(pa - pb) < TOL * abs(pa)
    assert rel(a, _svd_step(J, r, D, damping)) < TOL
    assert abs(pa - (r @ r - (r + J @ a).square().sum()).item()) < TOL * (r @ r).item()


@pytest.mark.parametrize("shape", [(40, 15), (15, 40), (20, 20)])
@pytest.mark.parametrize("damping", [1e-2, 1e-5, 1e-8])
def test_auto_solver_is_accurate_at_small_damping(shape, damping, device):
    J, r = torch.randn(shape, device=device), torch.randn(shape[0], device=device)
    system = fl.DampedSystem(J, r)
    assert system.method == ("exact" if shape[1] <= shape[0] else "woodbury")
    assert rel(system.solve(damping)[0], _svd_step(J, r, None, damping)) < TOL


@pytest.mark.parametrize("is_complex", [False, True])
@pytest.mark.parametrize("activation", ACTIVATIONS)
@pytest.mark.parametrize("n", [12, 80])
def test_exact_and_woodbury_network_steps_agree(n, activation, is_complex, device):
    """The same LM step on a PDE residual, on both sides of N = P."""
    x = torch.rand(n, 2, device=device)
    net = fl.mlp([2, 8, 8, 2], activation).to(device)
    start = {k: v.clone() for k, v in net.state_dict().items()}
    ends = []
    for solver in ("exact", "woodbury"):
        net.load_state_dict(start)
        opt = fl.LevenbergMarquardt(net, solver=solver, damping=1e-2)

        def residual():
            f, g, lap = fl.forward_laplacian(net, x, dims=[0], complex_output=is_complex)
            return (1j * g[..., 1] if is_complex else g[..., 1]) + 0.5 * lap - 1.0

        info = opt.step(residual)
        assert info.accepted
        ends.append(torch.cat([(p - start[k]).reshape(-1) for k, p in net.state_dict().items()]))
    assert rel(ends[0], ends[1]) < TOL


def _poisson(net, n=64):
    x = torch.linspace(0, 1, n).unsqueeze(1)
    ends = torch.tensor([[0.0], [1.0]])

    def residual():
        return [fl.forward_laplacian(net, x).lap + math.pi**2 * torch.sin(math.pi * x), 10 * net(ends)]

    return residual, x


@pytest.mark.parametrize("scaling", ["marquardt", "identity"])
@pytest.mark.parametrize("solver", ["exact", "woodbury"])
def test_converges_on_poisson(solver, scaling):
    net = fl.mlp([1, 16, 16, 1])
    residual, x = _poisson(net)
    opt = fl.LevenbergMarquardt(net, solver=solver, scaling=scaling)
    losses = [opt.step(residual).loss for _ in range(150)]
    assert all(b <= a for a, b in zip(losses, losses[1:], strict=False))
    assert losses[-1] < 1e-6 * losses[0]
    assert (net(x) - torch.sin(math.pi * x)).abs().max() < 1e-3


def test_rejected_steps_restore_parameters_exactly():
    net = fl.mlp([1, 8, 1])
    residual, _ = _poisson(net)
    calls = 0

    def hostile():  # finite at the current point, nan at every trial
        nonlocal calls
        calls += 1
        blocks = residual()
        return blocks if calls == 1 else [b * float("nan") for b in blocks]

    before = [p.detach().clone() for p in net.parameters()]
    opt = fl.LevenbergMarquardt(net, damping=1e-3, max_trials=5)
    info = opt.step(hostile)
    assert not info.accepted and info.trials == 5 and info.loss == info.previous_loss
    assert opt.damping > 1e-3
    assert all(torch.equal(a, b) for a, b in zip(before, net.parameters(), strict=True))


def test_parameters_restored_when_closure_raises():
    net = fl.mlp([1, 8, 1])
    residual, _ = _poisson(net)
    calls = 0

    def broken():
        nonlocal calls
        calls += 1
        if calls > 1:
            raise RuntimeError("boom")
        return residual()

    before = [p.detach().clone() for p in net.parameters()]
    with pytest.raises(RuntimeError, match="boom"):
        fl.LevenbergMarquardt(net).step(broken)
    assert all(torch.equal(a, b) for a, b in zip(before, net.parameters(), strict=True))


def test_never_increases_loss_from_tiny_damping():
    """An almost undamped start overshoots; the trust region must recover."""
    for seed in range(5):
        torch.manual_seed(seed)
        net = fl.mlp([1, 12, 12, 1], "sin")
        residual, _ = _poisson(net, 20)
        opt = fl.LevenbergMarquardt(net, damping=1e-14)
        for _ in range(15):
            info = opt.step(residual)
            assert math.isfinite(info.loss) and info.loss <= info.previous_loss


def test_float32_network():
    net = fl.mlp([1, 16, 16, 1]).float()
    x = torch.linspace(0, 1, 32, dtype=torch.float32).unsqueeze(1)
    opt = fl.LevenbergMarquardt(net)
    first = opt.step(lambda: net(x) - x**2).previous_loss
    for _ in range(20):
        info = opt.step(lambda: net(x) - x**2)
    assert info.loss < 1e-4 * first
    assert all(p.dtype == torch.float32 for p in net.parameters())


def test_falls_back_when_rows_mix_points():
    net, x = fl.mlp([1, 6, 1]), torch.randn(10, 1)

    def mixing():
        u = net(x)
        return u - u.mean() - x

    with pytest.raises(RuntimeError, match="disagrees with autograd"):
        fl.LevenbergMarquardt(net, jacobian="layerwise").step(mixing)
    opt = fl.LevenbergMarquardt(net)
    with pytest.warns(UserWarning, match="autograd Jacobian"):
        _, J = opt.linearize(mixing)
    r = stack_residuals([mixing() / math.sqrt(10)])
    assert rel(J, autograd_jacobian(r, opt.params)) < TOL
    assert check_jacobian(J, r, opt.params) < TOL
    assert opt.step(mixing).accepted


def test_learnable_coefficient_uses_fallback():
    class Inverse(nn.Module):
        def __init__(self):
            super().__init__()
            self.net, self.kappa = fl.mlp([1, 12, 1]), nn.Parameter(torch.tensor(1.0))

        def forward(self, x):
            return self.net(x)

    model = Inverse()
    x = torch.linspace(0, 1, 40).unsqueeze(1)
    data, kappa = torch.sin(math.pi * x), 2.5

    def residual():
        u, _, lap = fl.forward_laplacian(model, x)
        return [model.kappa * lap + kappa * math.pi**2 * data, 10 * (u - data)]

    opt = fl.LevenbergMarquardt(model)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(40):
            opt.step(residual)
    assert abs(model.kappa.item() - kappa) < 1e-3


def test_state_dict_resumes_identically():
    net = fl.mlp([1, 10, 1])
    residual, _ = _poisson(net, 20)
    opt = fl.LevenbergMarquardt(net)
    for _ in range(3):
        opt.step(residual)
    weights = {k: v.clone() for k, v in net.state_dict().items()}
    state = opt.state_dict()
    a = opt.step(residual)
    net.load_state_dict(weights)
    fresh = fl.LevenbergMarquardt(net)
    fresh.load_state_dict(state)
    assert fresh.step(residual) == a


def test_bad_arguments_raise():
    net = fl.mlp([1, 4, 1])
    for kwargs in ({"solver": "lu"}, {"scaling": "x"}, {"jacobian": "x"}, {"damping": 0.0}):
        with pytest.raises(ValueError):
            fl.LevenbergMarquardt(net, **kwargs)
    with pytest.raises(ValueError):
        fl.LevenbergMarquardt(net).step(lambda: net(torch.ones(3, 1)).sum())
    with pytest.raises(ValueError):
        fl.LevenbergMarquardt(net.requires_grad_(False))


def test_sequential_windows_warm_start():
    """u' = -u on [0, 2] in four windows, each started from the previous network."""
    net = fl.mlp([1, 12, 12, 1])
    windows = [(0.5 * i, 0.5 * (i + 1)) for i in range(4)]

    def make(model, window, previous):
        t = torch.linspace(*window, 24).unsqueeze(1)
        t0 = t[:1]
        u0 = torch.ones(1, 1) if previous is None else previous(t0)

        def residual():
            u, du, _ = fl.forward_laplacian(model, t)
            return [du[..., 0] + u, 10 * (model(t0) - u0)]

        return residual

    results = fl.fit_sequential(net, windows, make, steps=60, tol=1e-14)
    assert [r.window for r in results] == windows
    for (a, b), model, history in results:
        t = torch.linspace(a, b, 50).unsqueeze(1)
        assert (model(t) - torch.exp(-t)).abs().max() < 1e-5
        assert not any(p.requires_grad for p in model.parameters())
        assert history
