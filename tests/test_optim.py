import math

import pytest
import torch
from reference import TOL, param_jacobian, rel
from torch import nn

import fltorch as fl
from fltorch import optim
from fltorch.jacobian import (
    LinearTape,
    StructureError,
    TapeOperator,
    autograd_jacobian,
    check_jacobian,
    stack_residuals,
)
from fltorch.optim import _add_gram, _is_finite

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


@pytest.mark.parametrize("shape", [(900, 600), (600, 900)])
@pytest.mark.parametrize("scaled", [True, False])
@pytest.mark.parametrize("damping", [1e2, 1e-1, 1e-4, 1e-7])
def test_mixed_precision_matches_svd(shape, scaled, damping, device):
    """Singular values over three decades: ``float32`` alone would not resolve the damping."""
    k = min(shape)
    U, _ = torch.linalg.qr(torch.randn(shape[0], k, device=device))
    V, _ = torch.linalg.qr(torch.randn(shape[1], k, device=device))
    J, r = (U * torch.logspace(1, -2, k, device=device)) @ V.mT, torch.randn(shape[0], device=device)
    D = 10 ** (torch.rand(shape[1], device=device) - 0.5) if scaled else None
    system = fl.DampedSystem(J, r, D, mixed_precision=True)
    step, predicted = system.solve(damping)
    assert system._mixed is not None  # it did not fall back to float64
    double, predicted64 = fl.DampedSystem(J, r, D, mixed_precision=False).solve(damping)
    assert rel(step, _svd_step(J, r, D, damping)) < TOL
    assert rel(step, double) < TOL
    assert abs(predicted - predicted64) < TOL * (r @ r).item()


@pytest.mark.parametrize("damping", [1e-1, 1e-4])
def test_tolerance_controls_the_error_of_the_step(damping, device):
    J = torch.randn(900, 600, device=device) @ torch.diag(torch.logspace(0, -2, 600, device=device))
    r = torch.randn(900, device=device)
    exact, best = fl.DampedSystem(J, r, mixed_precision=False).solve(damping)
    errors = []
    for tol in (1e-1, 1e-3, 1e-6):
        step, predicted = fl.DampedSystem(J, r, mixed_precision=True, tolerance=tol).solve(damping)
        e = step - exact  # the error of conjugate gradients is measured in the norm of the system
        energy = ((J @ e).square().sum() + damping * e @ e) / (
            (J @ exact).square().sum() + damping * exact @ exact
        )
        errors.append(energy.sqrt().item())
        assert errors[-1] < 10 * tol
        assert predicted > 0.9 * best
    assert errors == sorted(errors, reverse=True)


def test_inexact_steps_train_a_float32_network(device):
    net = fl.mlp([1, 24, 24, 1]).float().to(device)
    x = torch.linspace(0, 1, 800, device=device, dtype=torch.float32).unsqueeze(1)
    opt = fl.LevenbergMarquardt(net, mixed_precision=True, tolerance=1e-2)
    infos = [opt.step(lambda: net(x) - torch.sin(6 * x)) for _ in range(40)]
    assert infos[-1].loss < 1e-6 * infos[0].previous_loss
    with pytest.raises(ValueError, match="tolerance"):
        fl.LevenbergMarquardt(net, tolerance=1.0)


def test_mixed_precision_falls_back(device):
    """Exactly singular and nearly undamped: ``float32`` gives up, ``float64`` takes over."""
    J, r = torch.randn(700, 20, device=device) @ torch.randn(20, 600, device=device), torch.ones(700)
    r = r.to(device)
    system = fl.DampedSystem(J, r, method="exact", mixed_precision=True)
    solved = system.solve(1e-9)
    reference = fl.DampedSystem(J, r, method="exact", mixed_precision=False).solve(1e-9)
    assert (solved is None) == (reference is None)
    if solved is not None:
        assert abs(solved[1] - reference[1]) < 1e-6 * (r @ r).item()
    zero = fl.DampedSystem(torch.zeros_like(J), r, method="exact", mixed_precision=True)
    assert zero.solve(1.0)[0].abs().max() == 0


def _chunk_problem(device, kind):
    """A network and closures ``(whole, chunks)`` for the same residual blocks."""
    net = fl.mlp([2, 8, 8, 2]).to(device)
    x, xb = torch.rand(301, 2).to(device), torch.rand(45, 2).to(device)  # the same on every device

    def pde(z):
        f, g, lap = fl.forward_laplacian(net, z, dims=[0], complex_output=kind != "real")
        return (g[..., 1] if kind == "real" else 1j * g[..., 1]) + 0.5 * lap - z[:, :1]

    def boundary(z):
        return 3.0 * net(z) - 1.0

    if kind != "blocks":
        return net, lambda: pde(x), lambda: (pde(z) for z in x.split(64))  # the last has 45 rows

    def chunks():  # different sizes per block, and blocks missing from some chunks
        yield {"pde": pde(x[:100])}
        yield {"bc": boundary(xb[:7]), "pde": pde(x[100:117])}
        yield {"pde": pde(x[117:]), "bc": boundary(xb[7:44])}
        yield {"bc": boundary(xb[44:]), "pde": pde(x[:0])}

    return net, lambda: {"pde": pde(x), "bc": boundary(xb)}, chunks


def _run_from(net, start, step, closure, **options):
    net.load_state_dict(start)
    opt = fl.LevenbergMarquardt(net, **options)
    info = getattr(opt, step)(closure)
    return info, torch.cat([(p - start[k]).reshape(-1) for k, p in net.state_dict().items()])


@pytest.mark.parametrize("kind", ["real", "complex", "blocks"])
@pytest.mark.parametrize("scaling", ["identity", "marquardt"])
@pytest.mark.parametrize("jacobian", ["auto", "autograd"])
def test_chunked_step_equals_step(kind, scaling, jacobian, device):
    net, whole, chunks = _chunk_problem(device, kind)
    start = {k: v.clone() for k, v in net.state_dict().items()}
    options = dict(damping=1e-2, scaling=scaling, solver="exact", jacobian=jacobian)
    a, da = _run_from(net, start, "step", whole, **options)
    b, db = _run_from(net, start, "step_chunked", chunks, **options)
    assert a.accepted and b.accepted and a.trials == b.trials
    assert rel(db, da) < TOL
    for x, y in zip(a, b, strict=True):
        assert abs(x - y) <= TOL * abs(x)


@pytest.mark.parametrize("kind", ["real", "complex", "blocks"])
def test_chunked_step_equals_step_after_rejections(kind, device):
    """An oscillating residual makes the first, weakly damped, trials overshoot."""
    net, whole, chunks = _chunk_problem(device, kind)

    def folded(out):
        if isinstance(out, dict):
            return {k: folded(v) for k, v in out.items()}
        return torch.sin(4 * out.real) + 0.1 * out

    start = {k: v.clone() for k, v in net.state_dict().items()}
    options = dict(damping=1e-4, solver="exact")
    a, da = _run_from(net, start, "step", lambda: folded(whole()), **options)
    b, db = _run_from(net, start, "step_chunked", lambda: map(folded, chunks()), **options)
    assert a.accepted and b.accepted and a.trials == b.trials > 1
    assert rel(db, da) < TOL
    assert abs(a.loss - b.loss) < TOL * a.loss
    # The next damping depends on the difference of two nearly equal losses.
    assert abs(a.damping - b.damping) < 1e-9 * a.damping


@pytest.mark.parametrize("kind", ["real", "complex", "blocks"])
def test_chunked_step_restores_parameters_when_all_trials_fail(kind, device):
    net, whole, chunks = _chunk_problem(device, kind)
    before = {k: v.clone() for k, v in net.state_dict().items()}

    def spoil(out):  # finite at the starting point only
        moved = any(not torch.equal(before[k], v) for k, v in net.state_dict().items())
        factor = float("nan") if moved else 1.0
        return {k: factor * v for k, v in out.items()} if isinstance(out, dict) else factor * out

    options = dict(damping=1e-2, max_trials=4, solver="exact")
    a, da = _run_from(net, before, "step", lambda: spoil(whole()), **options)
    b, db = _run_from(net, before, "step_chunked", lambda: map(spoil, chunks()), **options)
    assert not a.accepted and not b.accepted and a.trials == b.trials == 4
    assert a.damping == b.damping and abs(a.loss - b.loss) < TOL * a.loss
    assert da.abs().max() == 0 and db.abs().max() == 0


def test_chunked_step_follows_a_change_of_points():
    """The remembered block sizes must not leak into a step on another set of points."""
    net = fl.mlp([1, 8, 1])
    x, y = torch.rand(80, 1), torch.rand(33, 1)

    def closures(z, size):
        def f(c):
            return [net(c) - torch.sin(5 * c), (net(c[:3]) - 1.0)]

        def chunks():
            for c in z.split(size):
                yield [net(c) - torch.sin(5 * c)]
            yield [z[:0], net(z[:3]) - 1.0]

        return (lambda: f(z)), chunks

    opt = fl.LevenbergMarquardt(net, solver="exact")
    opt.step_chunked(closures(x, 32)[1])
    start, state = {k: v.clone() for k, v in net.state_dict().items()}, opt.state_dict()
    for z in (y, torch.cat([x, y])):  # fewer and more points than before
        whole, chunks = closures(z, 25)
        net.load_state_dict(start)
        opt.load_state_dict(state)
        b, db = opt.step_chunked(chunks), stack_residuals([p.detach() for p in net.parameters()])
        net.load_state_dict(start)
        opt.load_state_dict(state)
        a, da = opt.step(whole), stack_residuals([p.detach() for p in net.parameters()])
        assert rel(db, da) < TOL
        assert abs(a.loss - b.loss) < TOL * a.loss and a.previous_loss == pytest.approx(b.previous_loss)


def test_chunked_step_bad_arguments():
    net, x = fl.mlp([1, 4, 1]), torch.ones(6, 1)
    opt = fl.LevenbergMarquardt(net)
    with pytest.raises(ValueError, match="P x P"):
        fl.LevenbergMarquardt(net, solver="woodbury").step_chunked(lambda: [net(x)])
    with pytest.raises(ValueError, match="no points"):
        opt.step_chunked(lambda: [])
    with pytest.raises(ValueError, match="leading axis"):
        opt.step_chunked(lambda: [net(x).sum()])
    with pytest.raises(FloatingPointError):
        opt.step_chunked(lambda: [net(x) * float("inf")])
    sizes = iter(range(1, 9))
    with pytest.raises(ValueError, match="differs between calls"):
        opt.step_chunked(lambda: [net(torch.ones(next(sizes), 1))])


def test_chunked_step_rejects_or_replaces_the_layerwise_jacobian():
    """Rows that mix points are caught in any chunk of the first step, not only in the first."""
    net, x = fl.mlp([1, 6, 1]), torch.randn(20, 1)

    def chunks():
        yield net(x[:10]) - x[:10]
        u = net(x[10:])
        yield u - u.mean()

    with pytest.raises(RuntimeError, match="disagrees with autograd"):
        fl.LevenbergMarquardt(net, jacobian="layerwise").step_chunked(chunks)
    start = {k: v.clone() for k, v in net.state_dict().items()}
    with pytest.warns(UserWarning, match="autograd Jacobian"):
        a, da = _run_from(net, start, "step_chunked", chunks, damping=1e-1)
    b, db = _run_from(
        net, start, "step", lambda: torch.cat(list(chunks())), damping=1e-1, jacobian="autograd"
    )
    assert rel(da, db) < TOL and a.accepted and b.accepted


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
def test_chunked_step_saves_memory():
    net = fl.mlp([2, 16, 16, 1]).cuda()
    x = torch.rand(16384, 2, device="cuda")

    def f(z):
        return fl.forward_laplacian(net, z).lap - 1.0

    def peak(run):
        run()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        run()
        return torch.cuda.max_memory_allocated() - base

    opt = fl.LevenbergMarquardt(net)
    dense = peak(lambda: opt.step(lambda: f(x)))
    chunked = peak(lambda: opt.step_chunked(lambda: map(f, x.split(1024))))
    assert chunked < dense / 5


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


class Inverse(nn.Module):
    """A network with an unknown coefficient, and one that enters nonlinearly."""

    def __init__(self):
        super().__init__()
        self.net, self.kappa = fl.mlp([1, 12, 1]), nn.Parameter(torch.tensor(1.0))
        self.shift = nn.Parameter(torch.tensor([0.0, 0.1]))

    def forward(self, x):
        return self.net(x)


def test_learnable_coefficients_keep_the_fast_jacobian(device):
    model = Inverse().to(device)
    x = torch.linspace(0, 1, 40, device=device).unsqueeze(1)
    data, kappa = torch.sin(math.pi * x), 2.5

    def residual():
        u, _, lap = fl.forward_laplacian(model, x)
        pde = model.kappa * lap + kappa * math.pi**2 * data * torch.exp(model.shift[0] * x)
        return [pde + model.shift[1] ** 2, 10 * (u - data)]

    opt = fl.LevenbergMarquardt(model, jacobian="layerwise")
    r, J = opt.linearize(residual)
    r2 = stack_residuals([b / math.sqrt(40) for b in residual()])
    assert rel(J, autograd_jacobian(r2, opt.params)) < TOL
    model.shift.requires_grad_(False).zero_()  # kappa is identifiable only without the shift
    opt = fl.LevenbergMarquardt(model, jacobian="layerwise")
    for _ in range(40):
        opt.step(residual)
    assert abs(model.kappa.item() - kappa) < 1e-3


@pytest.mark.parametrize("fallback", [False, True])
def test_extra_vector_columns(device, monkeypatch, fallback):
    net = fl.mlp([1, 6, 1]).to(device)
    net.coeff = nn.Parameter(torch.randn(3, 13, device=device))
    x = torch.randn(17, 1, device=device)
    basis = torch.randn(17, 39, device=device)

    def residual():
        return net(x) * torch.sin(basis @ net.coeff.reshape(-1, 1))

    params = list(net.parameters())
    expected = autograd_jacobian(residual().flatten(), params)
    grad = torch.autograd.grad
    batches = []

    def record(*args, **kwargs):
        if kwargs.get("is_grads_batched"):
            batches.append(len(args[2]))
            if fallback:
                raise RuntimeError("no vmap rule")
        return grad(*args, **kwargs)

    monkeypatch.setattr(torch.autograd, "grad", record)
    with LinearTape(net, params) as tape:
        blocks = [residual()]
        torch.testing.assert_close(tape.jacobian(blocks), expected)
        cache = tape.cotangents(blocks, x.dtype)
        v = torch.randn(expected.shape[1], device=device)
        torch.testing.assert_close(cache.jvp(v), expected @ v)
    assert batches == ([16] if fallback else [16, 16, 7]) * 2


def test_many_parameters_outside_linear_layers_use_the_fallback():
    class Free(nn.Module):
        def __init__(self):
            super().__init__()
            self.net, self.offsets = fl.mlp([1, 4, 1]), nn.Parameter(torch.zeros(100))

    model, x = Free(), torch.rand(100, 1)
    opt = fl.LevenbergMarquardt(model)
    with pytest.warns(UserWarning, match="outside nn.Linear"):
        assert opt.step(lambda: model.net(x) + model.offsets[:, None] - x).accepted


@pytest.mark.parametrize("derivatives", [True, False])
def test_layers_shared_between_particles(derivatives, device):
    from test_laplacian import PairNetwork

    net, x = PairNetwork(4).to(device), torch.randn(11, 12, device=device)

    def residual():
        if not derivatives:
            return net(x)
        f, g, lap = fl.forward_laplacian(net, x)
        return lap + (g**2).sum(-1) + f

    opt = fl.LevenbergMarquardt(net, jacobian="layerwise")
    _, J = opt.linearize(residual)
    assert rel(J, autograd_jacobian((residual() / math.sqrt(11)).reshape(-1), opt.params)) < TOL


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


def test_fast_jacobian_of_a_sum_over_pairs():
    phi = fl.mlp([2, 8, 1], "sin")
    x = torch.randn(7, 5, dtype=torch.float64)
    pairs = torch.stack([x, x.roll(-1, 1)], -1)

    def residual():
        _, g, lap = fl.forward_laplacian(phi, pairs)
        g = g[:, :, 0, 0] + g[:, :, 0, 1].roll(1, 1)
        return lap.sum(1) + g.square().sum(1, keepdim=True)

    fast = fl.LevenbergMarquardt(phi, jacobian="layerwise").linearize(residual)
    slow = fl.LevenbergMarquardt(phi, jacobian="autograd").linearize(residual)
    for a, b in zip(fast, slow, strict=True):
        torch.testing.assert_close(a, b)


# -- batched components, parameters as one vector, few synchronisations ----------
class _Scale(torch.autograd.Function):
    """Multiplication by 2 whose backward pass reads a number, which ``vmap`` cannot do."""

    @staticmethod
    def forward(ctx, x):
        return 2 * x

    @staticmethod
    def backward(ctx, g):
        return 2 * g if g.abs().sum().item() >= 0 else g


def _layerwise(net, closure):
    opt = fl.LevenbergMarquardt(net, jacobian="layerwise")
    J = opt.linearize(closure)[1]
    blocks = opt._normalize(opt._blocks(closure()))
    return J, autograd_jacobian(stack_residuals(blocks), opt.params, chunk=64)


@pytest.mark.parametrize("components", [1, 2, 4, 8, 9, 12])
@pytest.mark.parametrize("is_complex", [False, True])
def test_jacobian_of_many_components(components, is_complex, device):
    net = fl.mlp([3, 9, 9, components * (2 if is_complex else 1)], "silu").to(device)
    x = torch.randn(11, 3, device=device)

    def closure():
        f, g, lap = fl.forward_laplacian(net, x, dims=[0, 1], complex_output=is_complex)
        return [lap + (1j if is_complex else 1) * g[..., 2] + f**2, net(x[:5])]

    assert rel(*_layerwise(net, closure)) < TOL


@pytest.mark.parametrize("components", [1, 4, 12])
@pytest.mark.parametrize("frozen", ["none", "weight", "bias", "first"])
def test_jacobian_of_shared_and_frozen_layers(components, frozen, device):
    shared = nn.Linear(6, 6)
    layers = [nn.Linear(2, 6), nn.Tanh(), shared, nn.Tanh(), shared, nn.Tanh(), nn.Linear(6, components)]
    net = nn.Sequential(*layers).to(device)
    if frozen == "first":
        net[0].requires_grad_(False)
    elif frozen != "none":
        getattr(shared, frozen).requires_grad_(False)
    x = torch.randn(7, 2, device=device)
    assert rel(*_layerwise(net, lambda: [fl.forward_laplacian(net, x).lap, net(x[:3])])) < TOL


@pytest.mark.parametrize("components", [1, 4])
def test_jacobian_of_particles_and_extra_parameters(components, device):
    """Layers called on ``(N, particles, pairs, features)`` and a coefficient outside them."""

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.phi = fl.mlp([3, 5, components])
            self.scale = nn.Parameter(torch.tensor([0.7, -0.2]))

    net = Net().to(device)
    x = torch.randn(6, 4, 2, 3, device=device)

    def closure():
        f, g, lap = fl.forward_laplacian(net.phi, x)
        total = (lap + net.scale[0] * g.square().sum(-1)).sum((1, 2))
        return [total, net.scale[1] * net.phi(x).sum((1, 2)) + 1]

    assert rel(*_layerwise(net, closure)) < TOL


def test_jacobian_falls_back_to_single_components(monkeypatch, device):
    net, x = fl.mlp([3, 8, 4]).to(device), torch.randn(7, 3, device=device)
    batched, calls = torch.autograd.grad, []

    def spy(*args, **kwargs):
        calls.append(bool(kwargs.get("is_grads_batched")))
        return batched(*args, **kwargs)

    opt = fl.LevenbergMarquardt(net, jacobian="layerwise")
    opt._verified = True
    monkeypatch.setattr(torch.autograd, "grad", spy)
    J = opt.linearize(lambda: _Scale.apply(fl.forward_laplacian(net, x).lap))[1]
    monkeypatch.undo()
    assert calls == [True, False, False, False, False]
    assert rel(J, 2 * opt.linearize(lambda: fl.forward_laplacian(net, x).lap)[1]) < TOL


def test_blocks_without_influence_give_zero_rows(device):
    """``J`` starts out uninitialised, so whatever no layer writes has to be cleared."""
    a, b = fl.mlp([2, 5, 2]), fl.mlp([2, 5, 1])
    net = nn.ModuleList([a, b]).to(device)
    x = torch.randn(6, 2, device=device)
    J, exact = _layerwise(net, lambda: [a(x), b(x), x.clone(), a(x)[:, :1] * b(x)])
    assert rel(J, exact) < TOL
    size = sum(p.numel() for p in a.parameters())
    assert J[:12, size:].abs().max() == J[12:18, :size].abs().max() == J[18:30].abs().max() == 0


@pytest.mark.parametrize("kind", ["uniform", "dtype", "device"])
def test_parameters_as_one_vector(kind):
    if kind == "device" and not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    net = fl.mlp([3, 6, 6, 1])
    if kind == "dtype":
        net[2].float()
    elif kind == "device":
        net[2].cuda()
    opt = fl.LevenbergMarquardt(net)
    assert opt._uniform_params == (kind == "uniform")
    before = [p.detach().clone() for p in net.parameters()]
    base = opt._read()
    step = torch.randn(opt.num_params, dtype=torch.float64)
    opt._write(base, step)
    start = 0
    for p, p0 in zip(net.parameters(), before, strict=True):
        assert torch.equal(p, p0 + step[start : start + p.numel()].view_as(p).to(p))
        start += p.numel()
    opt._write(base)
    assert all(torch.equal(p, p0) for p, p0 in zip(net.parameters(), before, strict=True))
    assert all(torch.equal(b, p0) for b, p0 in zip(base, before, strict=True))


def test_uniform_parameters_follow_a_change_of_precision():
    net = fl.mlp([1, 6, 1])
    opt = fl.LevenbergMarquardt(net)
    net.float()
    x = torch.linspace(0, 1, 30, dtype=torch.float32).unsqueeze(1)
    assert opt.step(lambda: net(x) - x**2).accepted
    assert all(p.dtype == torch.float32 for p in net.parameters())


def test_finite_values_with_an_overflowing_sum():
    big = torch.tensor([1.5e308, 1.5e308])
    assert _is_finite(big) and _is_finite(big, math.inf)
    for bad in (math.nan, math.inf):
        assert not _is_finite(torch.tensor([1.0, bad]))
    net, x = nn.Linear(1, 1), torch.ones(3, 1)
    for bad in (math.nan, math.inf):
        with pytest.raises(FloatingPointError):
            fl.LevenbergMarquardt(net, jacobian="autograd").step(lambda bad=bad: net(x) * bad)


def test_gram_of_empty_matrices():
    G = torch.ones(3, 3)
    assert torch.equal(_add_gram(G.clone(), torch.zeros(0, 3)), G)
    assert _add_gram(torch.zeros(0, 0), torch.zeros(4, 0)).shape == (0, 0)
    A = torch.randn(20, 1100)
    assert rel(_add_gram(torch.zeros(1100, 1100), A).tril(), (A.mT @ A).tril()) < TOL


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
def test_a_step_waits_for_the_gpu_at_most_five_times():
    import warnings

    net, x = fl.mlp([2, 12, 1]).cuda(), torch.rand(40, 2, device="cuda")
    opt = fl.LevenbergMarquardt(net)

    def closure():
        return fl.forward_laplacian(net, x).lap - 1

    opt.step(closure)  # the first step also checks the Jacobian
    torch.cuda.set_sync_debug_mode("warn")
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            info = opt.step(closure)
    finally:
        torch.cuda.set_sync_debug_mode(0)
    assert info.accepted and info.trials == 1
    assert sum("synchroniz" in str(w.message) for w in caught) <= 5


# -- float64 Gram matrices from float16 products ----------------------------------
needs_tensor_cores = pytest.mark.skipif(
    not optim._ozaki_supported("cuda" if torch.cuda.is_available() else "cpu"),
    reason="no CUDA device with exact float16 products",
)


def _gram_error(G, A):
    """Largest error in the lower triangle relative to the norms of the two columns."""
    A = A.cpu()
    norms = A.norm(dim=0).clamp_min(1e-300)
    return ((G.cpu() - A.mT @ A).tril() / norms / norms.unsqueeze(1)).abs().max().item()


def _hard_matrix(kind, rows, columns):
    g = torch.Generator("cuda").manual_seed(1)
    A = torch.randn(rows, columns, device="cuda", generator=g)
    if kind == "digits":  # every partial sum of the first product goes up to its bound 2^24
        A = torch.full_like(A, 0.5)  # scaled to 1/2, that is a digit of 128
        A[:, 1::4] *= -1
        A[:, 2::4] = 0.25  # 64
        A[:, 3::4] = 0.5 - 2.0**-54  # rounds up to 128, with a negative digit below
    elif kind == "signs":
        A = A.sign() * (1 - 2.0**-53)
    elif kind == "constant":  # rounding errors that do not average out
        A = torch.linspace(0.1, 0.9, columns, device="cuda").expand(rows, columns).clone()
    elif kind == "spread":
        A *= torch.logspace(-3, 3, columns, device="cuda")
        A[:, ::7] = 0
    elif kind == "rank":
        A = A[:, :5] @ torch.randn(5, columns, device="cuda", generator=g)
    return A


@needs_tensor_cores
@pytest.mark.parametrize("kind", ["random", "digits", "signs", "constant", "spread", "rank"])
@pytest.mark.parametrize("shape", [(200, 520), (1024, 1003), (2500, 777), (5000, 645)])
def test_gram_matrix_from_float16_products(kind, shape):
    A = _hard_matrix(kind, *shape)
    exact = optim._TensorCoreGram(shape[1], A.device)
    assert exact.add(A)
    start = A.mT @ A
    assert _gram_error(exact.add_to(start.clone()) / 2, A) < 1e-13
    assert _gram_error(exact.result(), A) < 1e-14


@needs_tensor_cores
def test_large_gram_matrices_use_tensor_cores(monkeypatch):
    A = _hard_matrix("random", 1024, 1001)
    calls, add = [], optim._TensorCoreGram.add
    monkeypatch.setattr(optim._TensorCoreGram, "add", lambda self, A: calls.append(1) or add(self, A))
    assert torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction  # PyTorch's default
    for scale in (1.0, 1e-100, 1e120):
        assert _gram_error(
            _add_gram(torch.zeros(1001, 1001, device="cuda"), A * scale) / scale / scale, A
        ) < (1e-14)
    assert len(calls) == 3
    assert torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction  # as it was before
    assert _gram_error(fl.DampedSystem(A.mT, A[0], mixed_precision=False).gram, A) < 1e-14
    _add_gram(torch.zeros(500, 500, device="cuda"), A[:, :500])  # too small to pay off
    assert len(calls) == 4


@needs_tensor_cores
def test_gram_sum_over_different_chunks():
    """Chunks that take either path, columns that grow or start at zero, and extreme or bad entries."""
    n = 1003
    A = _hard_matrix("spread", 6000, n)
    A[:1024, 5] = 0  # appears in a later chunk
    A[2048:, 6] *= 1e9  # grows by many powers of two
    sizes = [1024, 100, 924, 1500, 200, 2252]
    gram = optim._GramSum(n, A.dtype, A.device)
    for rows in A.split(sizes):
        gram.add(rows)
    assert gram._direct is not None and gram._exact is not None
    assert _gram_error(gram.lower(), A) < 1e-13
    for bad in (math.nan, math.inf, 1e300, 1e-300):
        A = _hard_matrix("random", 1024, n)
        A[3, 4] = bad
        A[:, 5] = bad
        assert not optim._TensorCoreGram(n, A.device).add(A)
        gram = optim._GramSum(n, A.dtype, A.device)
        gram.add(_hard_matrix("random", 1024, n))
        gram.add(A)
        reference = A.mT @ A
        if math.isfinite(bad):
            continue
        assert not torch.isfinite(gram.lower().diagonal()[4:6]).any()
        assert not torch.isfinite(reference.diagonal()[4:6]).any()
    assert optim._GramSum(3, A.dtype, A.device).lower().abs().max() == 0


@needs_tensor_cores
@pytest.mark.parametrize("n", [100, 1000, 1003])
@pytest.mark.parametrize("transposed", [False, True])
def test_approximate_gram_matrix_from_float16(n, transposed):
    A = torch.randn(1100, n, device="cuda", dtype=torch.float32) / 30
    A = A.mT.contiguous().mT if transposed else A
    G = optim._add_gram_half(torch.zeros(n, n, device="cuda", dtype=torch.float32), A)
    assert _gram_error(G.double(), A.double()) < 1e-3


@pytest.mark.parametrize("n", [40, 700])
def test_product_with_a_triangular_matrix(n):
    A, W = torch.randn(50, n), torch.randn(n, n).triu()
    assert rel(optim._times_upper(A, W), A @ W) < TOL


# -- the equilibrated mixed-precision solver --------------------------------------
@pytest.mark.parametrize("damping", [1e-2, 1e-6])
@pytest.mark.parametrize("shape", [(900, 600), (600, 900)])
def test_mixed_precision_with_badly_scaled_columns(shape, damping, device):
    """Norms of columns, or rows, over four decades and a zero one must not cost the float32 factor."""
    n = min(shape)
    F = torch.randn(max(shape), n, device=device) / n**0.5 * torch.logspace(-2, 2, n, device=device)
    F[:, 7] = 0
    J = F if shape[0] > shape[1] else F.mT
    r = torch.randn(shape[0], device=device)
    system = fl.DampedSystem(J, r, mixed_precision=True)
    step, predicted = system.solve(damping)
    assert system._mixed is not None  # it did not fall back to float64
    double, predicted64 = fl.DampedSystem(J, r, mixed_precision=False).solve(damping)
    assert rel(step, double) < 1e-9 if damping < 1e-4 else TOL
    assert abs(predicted - predicted64) < 1e-10 * (r @ r).item()


@pytest.mark.parametrize("scale", [1e-30, 1e30])
@pytest.mark.parametrize("relative", [1e-3, 1e20])
def test_mixed_precision_far_outside_the_range_of_float32(scale, relative, device):
    J, r = scale * torch.randn(80, 50, device=device), torch.randn(80, device=device)
    J[:, 3] = 0  # its scale is the largest one, 1e8
    damping = relative * scale**2
    system = fl.DampedSystem(J, r, mixed_precision=True)
    step = system.solve(damping)[0]
    assert system._mixed is not None
    assert rel(step, _svd_step(J, r, None, damping)) < 5 * TOL


def test_rank_deficient_system_with_tiny_damping(device):
    """``float32`` cannot see this damping; whichever path is taken, the answer has to be right."""
    J = torch.randn(900, 40, device=device) @ torch.randn(40, 600, device=device) / 150
    r = torch.randn(900, device=device)
    for damping in (1e-10, 1e-7):
        calls = []
        system = fl.DampedSystem(J, r, mixed_precision=True)
        matvec = system._matvec
        system._matvec = lambda z, f=matvec, c=calls: c.append(1) or f(z)
        step, predicted = system.solve(damping)
        assert len(calls) <= 32  # no long stagnation
        # J step is the projection of -r on the range of J up to the damping.
        reference = _svd_step(J, r, None, damping)
        assert rel(J @ step, J @ reference) < 1e-9
        assert abs(predicted - ((J @ reference).square().sum()).item()) < 1e-6 * predicted


def test_preconditioner_serves_several_dampings(device):
    J = torch.randn(300, 200, device=device) * torch.logspace(0, -4, 200, device=device)
    r = torch.randn(300, device=device)
    system = fl.DampedSystem(J, r, mixed_precision=True)
    for damping in (1e-7, 1e-6, 1e-3, 10.0, 1e-5):
        step = system.solve(damping)[0]
        assert rel(J @ step, J @ _svd_step(J, r, None, damping)) < 1e-9
    assert system._mixed is not None


# -- Jacobians as cached factors ----------------------------------------------------
class _Coupled(nn.Module):
    """Two parameters outside linear layers, and a layer that is also used on its own."""

    def __init__(self, outputs):
        super().__init__()
        self.net = fl.mlp([3, 9, 9, outputs], "silu")
        self.kappa, self.shift = nn.Parameter(torch.tensor(0.7)), nn.Parameter(torch.tensor([0.1, -0.4]))


def _cache_problem(kind, device):
    n = 24
    x, xb = torch.randn(n, 3, device=device), torch.randn(9, 3, device=device)
    if kind == "plain":
        net = fl.mlp([3, 11, 11, 2]).to(device)

        def closure():
            u = net(x)
            return [u - 1, 2 * u[:, :1] ** 2]  # two blocks from one call

    elif kind == "jets":
        net = fl.mlp([3, 11, 11, 1]).to(device)

        def closure():
            u, g, lap = fl.forward_laplacian(net, x)
            return {"pde": lap + u**3 + g[..., 0], "bc": 3 * net(xb)}

    elif kind == "complex":
        net = fl.mlp([3, 11, 11, 2]).to(device)

        def closure():
            u, g, lap = fl.forward_laplacian(net, x, dims=[0, 1], complex_output=True)
            return 1j * g[..., 2] + 0.5 * lap - (u * u.conj()) * u

    elif kind == "shared":
        layer = nn.Linear(9, 9)
        layers = [nn.Linear(3, 9), nn.Tanh(), layer, nn.Tanh(), layer, nn.Tanh(), nn.Linear(9, 2)]
        net = nn.Sequential(*layers).to(device)

        def closure():
            return [fl.forward_laplacian(net, x).lap, net(xb), net(x) - net(x.flip(1))]

    elif kind == "extra":
        net = _Coupled(1).to(device)

        def closure():
            u, _, lap = fl.forward_laplacian(net.net, x)
            return [net.kappa * lap + torch.exp(net.shift[0] * u), net.shift[1] ** 2 * net.net(xb)]

    elif kind == "particles":
        net = fl.mlp([3, 40, 2]).to(device)
        pairs = torch.randn(n, 5, 3, device=device)
        net[0].bias.requires_grad_(False)

        def closure():
            u, g, lap = fl.forward_laplacian(net, pairs)
            return [(lap + g[..., 0]).sum(1), net(pairs).square().sum(1)]

    elif kind == "many":
        net = fl.mlp([3, 90, 11]).to(device)
        net[2].weight.requires_grad_(False)

        def closure():
            return [fl.forward_laplacian(net, x).lap, torch.ones(4, 2, device=device)]

    elif kind in ARCHITECTURES:
        net = ARCHITECTURES[kind]().to(device)

        def closure():
            u, g, lap = fl.forward_laplacian(net, x)
            return {"pde": lap + u**3 + g[..., 0], "bc": 3 * net(xb)}

    return net, closure


class _Reshape(nn.Module):
    def __init__(self, *shape):
        super().__init__()
        self.shape = shape

    def forward(self, x):
        return x.reshape(-1, *self.shape)


def _with_convolutions(shape, *convolutions, outputs=1):
    """Values on a grid from a linear layer, convolutions with tanh after each, a linear layer."""
    layers = [nn.Linear(3, math.prod(shape)), _Reshape(*shape)]
    for conv in convolutions:
        layers += [conv, nn.Tanh()]
    size = nn.Sequential(*layers)(torch.zeros(2, 3)).flatten(1).shape[1]
    return nn.Sequential(*layers, nn.Flatten(), nn.Linear(size, outputs))


def _with_norms(*norms, width=12):
    layers = [nn.Linear(3, width)]
    for norm in norms:
        layers += [norm, nn.Tanh(), nn.Linear(width, width)]
    net = nn.Sequential(*layers, nn.Tanh(), nn.Linear(width, 2))
    with torch.no_grad():
        for norm in norms:
            for p in norm.parameters():
                p.add_(0.3 * torch.randn_like(p))
    return net


class _Grid(nn.Module):
    """A normalization of two axes at once, called on several blocks for each point."""

    def __init__(self):
        super().__init__()
        self.lift, self.norm, self.out = nn.Linear(3, 24), nn.LayerNorm((3, 2)), nn.Linear(6, 1)

    def forward(self, x):
        h = self.norm(torch.sin(self.lift(x)).reshape(-1, 4, 3, 2))
        return self.out(torch.tanh(self.norm(h * h)).flatten(2)).sum(1)


class _Attention(nn.Module):
    def __init__(self, dim=6):
        super().__init__()
        self.embed, self.norm = nn.Linear(3, 3 * dim), nn.LayerNorm(dim)
        # The softmax would cancel a bias of the keys.
        self.qkv, self.out = nn.Linear(dim, 3 * dim, bias=False), nn.Linear(dim, 1)

    def forward(self, x):
        h = self.norm(torch.tanh(self.embed(x)).unflatten(-1, (3, -1)))
        q, k, v = self.qkv(h).chunk(3, -1)
        return self.out(h + nn.functional.scaled_dot_product_attention(q, k, v)).mean(1)


def _shared_layers():
    conv, norm = nn.Conv1d(3, 3, 3, padding=1), nn.LayerNorm(4)
    rwf = fl.RWFLinear(12, 12)
    return nn.Sequential(
        # The norm would cancel a bias of the convolution right before it.
        *(nn.Linear(3, 12), _Reshape(3, 4), conv, nn.Tanh(), norm, conv, nn.Tanh(), norm, nn.Flatten()),
        *(rwf, nn.Tanh(), rwf, nn.Tanh(), nn.Linear(12, 1)),
    )


ARCHITECTURES = {
    "layer_norm": lambda: _with_norms(nn.LayerNorm(12), nn.LayerNorm(12, bias=False)),
    "wide_layer_norm": lambda: _with_norms(nn.LayerNorm(90), width=90),
    "grid_norm": _Grid,
    "attention": _Attention,
    "conv1d": lambda: _with_convolutions((3, 7), nn.Conv1d(3, 5, 3, stride=2, padding=2), nn.Conv1d(5, 4, 2)),
    "conv1d_groups": lambda: _with_convolutions(
        (4, 6), nn.Conv1d(4, 8, 3, padding=2, dilation=2, groups=2), nn.Conv1d(8, 8, 2, groups=8, bias=False)
    ),
    "conv1d_modes": lambda: _with_convolutions(
        (2, 6),
        nn.Conv1d(2, 3, 4, padding="same"),
        nn.Conv1d(3, 3, 3, padding=2, padding_mode="circular"),
        nn.Conv1d(3, 3, 3, padding=1, padding_mode="reflect"),
        nn.Conv1d(3, 2, 2, padding="valid", padding_mode="replicate"),
    ),
    "conv2d": lambda: _with_convolutions(
        (2, 5, 4), nn.Conv2d(2, 4, (3, 2), stride=(2, 1), padding=(1, 0)), nn.Conv2d(4, 2, 2, dilation=(1, 2))
    ),
    "conv2d_groups": lambda: _with_convolutions((4, 3, 4), nn.Conv2d(4, 6, (2, 3), padding=1, groups=2)),
    "conv3d": lambda: _with_convolutions(
        (2, 3, 2, 3),
        nn.Conv3d(2, 4, (2, 1, 2), padding=(1, 0, 1), stride=(2, 1, 1)),
        nn.Conv3d(4, 4, 1, groups=2),
    ),
    "rwf": lambda: nn.Sequential(
        fl.RWFLinear(3, 12), nn.Tanh(), fl.RWFLinear(12, 12, bias=False), nn.Tanh(), fl.RWFLinear(12, 2)
    ),
    "shared_modern": _shared_layers,
}
if hasattr(nn, "RMSNorm"):
    ARCHITECTURES["rms_norm"] = lambda: _with_norms(nn.RMSNorm(12), nn.RMSNorm(12, eps=1e-3))

BASIC_KINDS = ["plain", "jets", "complex", "shared", "extra", "particles", "many"]
CACHE_KINDS = [*BASIC_KINDS, *ARCHITECTURES]
STEP_KINDS = [*BASIC_KINDS, "layer_norm", "conv1d_groups", "rwf", "shared_modern"]


@pytest.mark.parametrize("kind", CACHE_KINDS)
def test_cached_factors_equal_the_jacobian(kind, device):
    net, closure = _cache_problem(kind, device)
    opt = fl.LevenbergMarquardt(net)
    with LinearTape(net, opt.params) as tape:
        blocks = opt._normalize(opt._blocks(closure()))
        J, cache = tape.jacobian(blocks), tape.cotangents(blocks, torch.float64)
        assert check_jacobian(cache, stack_residuals(blocks), opt.params) < TOL
        tape.clear()
    z, v = torch.randn(J.shape[0], device=device), torch.randn(J.shape[1], device=device)
    s = torch.rand(J.shape[0], device=device)
    assert rel(cache.vjp(z), J.mT @ z) < 1e-13
    assert rel(cache.jvp(v), J @ v) < 1e-13
    assert rel(cache.row_squares(), J.square().sum(1)) < 1e-13
    assert rel(cache.column_squares(), J.square().sum(0)) < 1e-13
    for size in (1, 20, 4096):
        dense = torch.zeros_like(J)
        for columns, block in cache.tiles(row_scale=s, size=size):
            dense[:, columns] = block
        assert rel(dense, s[:, None] * J) < 1e-13
    single = cache.to(torch.float32, 0.5)
    assert single.vjp(z.float()).dtype == torch.float32
    assert rel(single.vjp(z.float()).double(), 0.5 * J.mT @ z) < 1e-5


# -- layers other than nn.Linear --------------------------------------------------------
@pytest.mark.parametrize("kind", ARCHITECTURES)
def test_modern_layers_have_an_exact_layerwise_jacobian(kind, device):
    net, closure = _cache_problem(kind, device)
    assert sum(p.numel() for p in net.parameters()) > 64
    opt = fl.LevenbergMarquardt(net, jacobian="layerwise")
    r, J = opt.linearize(closure)
    blocks = opt._normalize(opt._blocks(closure()))
    assert rel(J, autograd_jacobian(stack_residuals(blocks), opt.params)) < TOL
    # Against derivatives of the network itself, without any rule of ours for the Laplacian.
    x = torch.randn(5, 3, device=device)
    J = fl.LevenbergMarquardt(net, jacobian="layerwise").linearize(lambda: net(x))[1]
    assert rel(J, param_jacobian(net, lambda f, y: f(y), x) / math.sqrt(5)) < TOL


@pytest.mark.parametrize("kind", ["conv1d", "conv2d_groups", "rwf"])
def test_modern_jacobians_of_the_laplacian_match_torch_func(kind, device):
    net, x = ARCHITECTURES[kind]().to(device), torch.randn(4, 3, device=device)
    J = fl.LevenbergMarquardt(net, jacobian="layerwise").linearize(lambda: fl.forward_laplacian(net, x).lap)[
        1
    ]
    assert rel(J, param_jacobian(net, nested_laplacian, x) / 2) < TOL


def test_layer_norm_jacobian_matches_finite_differences():
    """An independent check, because the third derivative of ``F.layer_norm`` is wrong in PyTorch 2.11."""
    net, x = ARCHITECTURES["layer_norm"](), torch.randn(6, 3)
    opt = fl.LevenbergMarquardt(net, jacobian="layerwise")
    J = opt.linearize(lambda: fl.forward_laplacian(net, x).lap)[1]
    v, h, start = torch.randn(J.shape[1]), 1e-3, _flat(net)

    def residual(t):
        nn.utils.vector_to_parameters(start + t * v, net.parameters())
        return fl.forward_laplacian(net, x).lap.detach().reshape(-1) / math.sqrt(6)

    fourth = 8 * (residual(h) - residual(-h)) - (residual(2 * h) - residual(-2 * h))
    assert rel(J @ v, fourth / (12 * h)) < 1e-6


@pytest.mark.parametrize("kind", ["layer_norm", "conv1d", "conv1d_groups", "rwf"])
@pytest.mark.parametrize("frozen", [("weight", "V"), ("bias",), ("s", "bias")])
def test_modern_layers_with_frozen_parameters(kind, frozen, device):
    net, closure = _cache_problem(kind, device)
    for name, p in net.named_parameters():
        if name.rsplit(".", 1)[1] in frozen and not name.startswith("0."):
            p.requires_grad_(False)
    opt = fl.LevenbergMarquardt(net, jacobian="layerwise")
    with LinearTape(net, opt.params) as tape:
        blocks = opt._normalize(opt._blocks(closure()))
        J, cache = tape.jacobian(blocks), tape.cotangents(blocks, torch.float64)
        assert rel(J, autograd_jacobian(stack_residuals(blocks), opt.params)) < TOL
    v = torch.randn(J.shape[1], device=device)
    assert rel(cache.jvp(v), J @ v) < 1e-13


@pytest.mark.parametrize("norm", ["LayerNorm", "RMSNorm"])
def test_normalization_with_a_weight_of_zero(norm, device):
    if not hasattr(nn, norm):
        pytest.skip("needs torch 2.4")
    net = nn.Sequential(nn.Linear(3, 8), getattr(nn, norm)(8), nn.Linear(8, 1)).to(device)
    nn.init.zeros_(net[1].weight)
    x = torch.randn(7, 3, device=device)
    J, J0 = _layerwise(net, lambda: [fl.forward_laplacian(net, x).lap, net(x)])
    assert rel(J, J0) < TOL and J[:, 32:40].abs().max() > 0


@pytest.mark.parametrize("solver", ["exact", "woodbury", "cg"])
@pytest.mark.parametrize(
    "kind", ["layer_norm", "attention", "conv1d", "conv1d_groups", "rwf", "shared_modern"]
)
def test_modern_architectures_train_alike(kind, solver, device):
    net, closure = _cache_problem(kind, device)
    start = _start(net)
    options = {k: v for k, v in ACCURATE.items() if solver == "cg" and k != "solver"}
    _, _, exact = _step_from(net, start, closure, solver="exact", damping=1.0, jacobian="autograd")
    _, _, change = _step_from(
        net, start, closure, solver=solver, damping=1.0, jacobian="layerwise", **options
    )
    assert rel(change, exact) < 1e-8


def test_layers_that_mix_points_are_rejected():
    """Without a feature axis of their own these layers act on the axis over points."""
    x = torch.randn(5, 3)
    over_points = nn.Sequential(nn.Linear(3, 4), nn.LayerNorm((5, 4)), nn.Linear(4, 1))
    conv = nn.Sequential(nn.Linear(3, 4), nn.Conv1d(5, 5, 1), nn.Linear(4, 1))
    for net in (over_points, conv):
        with pytest.raises(StructureError, match="one to one"):
            fl.LevenbergMarquardt(net, jacobian="layerwise").linearize(lambda net=net: net(x))
        with pytest.warns(UserWarning, match="autograd Jacobian"):
            fl.LevenbergMarquardt(net).step(lambda net=net: net(x) - 1)


def test_parameter_shared_by_layers_of_different_kinds():
    class Tied(nn.Module):
        def __init__(self):
            super().__init__()
            self.a, self.norm, self.out = nn.Linear(3, 3), nn.LayerNorm((3, 3)), nn.Linear(9, 1)
            self.norm.weight = self.a.weight

        def forward(self, x):
            h = torch.tanh(self.a(x[:, None] * torch.eye(3)))
            return self.out(self.norm(h).flatten(1))

    net, x = Tied(), torch.randn(6, 3)
    J, J0 = _layerwise(net, lambda: [fl.forward_laplacian(net, x).lap])
    assert rel(J, J0) < TOL
    opt = fl.LevenbergMarquardt(net)
    with LinearTape(net, opt.params) as tape, pytest.raises(StructureError, match="share"):
        tape.cotangents([net(x)], torch.float64)


# -- steps without a stored Jacobian -------------------------------------------------
def _both_ways(monkeypatch, net, closure, steps=1, **options):
    """Infos and parameter changes of the same steps, with the Jacobian stored and streamed."""
    start = {k: v.clone() for k, v in net.state_dict().items()}
    results, streamed = [], optim.LevenbergMarquardt._step_streamed
    monkeypatch.setattr(optim, "STREAM_RATIO", math.inf)
    for limit in (math.inf, 0):
        monkeypatch.setattr(optim, "STREAM_BYTES", limit)
        calls = []
        monkeypatch.setattr(
            optim.LevenbergMarquardt,
            "_step_streamed",
            lambda *a, calls=calls: calls.append(1) or streamed(*a),
        )
        net.load_state_dict(start)
        opt = fl.LevenbergMarquardt(net, **options)
        infos = [opt.step(closure) for _ in range(steps)]
        assert len(calls) == (0 if limit else steps)
        change = torch.cat([(p - start[k]).reshape(-1) for k, p in net.state_dict().items()])
        results += [infos, change, opt]
    return results


@pytest.mark.parametrize("kind", STEP_KINDS)
@pytest.mark.parametrize("scaling", ["identity", "marquardt"])
@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("damping", [1.0, 1e-2])
def test_streamed_step_equals_step(kind, scaling, mixed, damping, device, monkeypatch):
    net, closure = _cache_problem(kind, device)
    options = dict(damping=damping, scaling=scaling, solver="woodbury", mixed_precision=mixed)
    options["jacobian"] = "layerwise"
    a, da, opt_a, b, db, opt_b = _both_ways(monkeypatch, net, closure, **options)
    assert rel(db, da) < TOL and a[0].trials == b[0].trials and a[0].accepted == b[0].accepted
    assert abs(a[0].loss - b[0].loss) <= TOL * a[0].previous_loss
    assert abs(a[0].damping - b[0].damping) <= 1e-8 * a[0].damping
    if scaling == "marquardt":
        assert rel(opt_b._diag, opt_a._diag) < TOL


@pytest.mark.parametrize("kind", ["plain", "jets", "shared", "extra"])
@pytest.mark.parametrize("scaling", ["identity", "marquardt"])
@pytest.mark.parametrize("mixed", [False, True])
def test_streamed_step_at_small_damping(kind, scaling, mixed, device):
    """``D^-1 J^T z`` against the SVD, where the condition of the system is up to ``1e8``."""
    net, closure = _cache_problem(kind, device)
    opt = fl.LevenbergMarquardt(net)
    with LinearTape(net, opt.params) as tape:
        blocks = opt._normalize(opt._blocks(closure()))
        J, cache = tape.jacobian(blocks), tape.cotangents(blocks, torch.float64)
        r = stack_residuals(blocks).detach()
    D = None if scaling == "identity" else opt._scale(J.square().sum(0))
    inv_sqrt = None if D is None else D.rsqrt()
    squares = cache.row_squares() if D is None else None
    damping = 1e-6 * (J if D is None else J * inv_sqrt).square().sum(1).max().item()
    system = optim._StreamedWoodbury(cache, r, squares, inv_sqrt, mixed, 0.0, damping)
    for factor in (1.0, 100.0):
        step, predicted = system.solve(factor * damping)
        reference = _svd_step(J, r, D, factor * damping)
        assert rel(step, reference) < 5 * TOL
        exact = -(J @ reference) @ (2 * r + J @ reference)
        assert abs(predicted - exact.item()) < TOL * (r @ r).item()
    assert (system._mixed is not None) == mixed


@pytest.mark.parametrize("scaling", ["identity", "marquardt"])
def test_streamed_steps_train_like_stored_ones(scaling, monkeypatch):
    net = fl.mlp([1, 16, 16, 1])
    residual, _ = _poisson(net, 40)
    a, _, _, b, _, opt = _both_ways(monkeypatch, net, residual, 60, scaling=scaling)
    for infos in (a, b):
        assert infos[-1].loss < 1e-4 * infos[0].previous_loss
        assert all(i.loss <= i.previous_loss for i in infos)
    assert abs(a[4].loss - b[4].loss) < 1e-6 * a[4].loss


@pytest.mark.parametrize("tolerance", [1e-1, 1e-3, 1e-8])
def test_streamed_step_with_a_tolerance(tolerance, device, monkeypatch):
    net, closure = _cache_problem("jets", device)
    options = dict(damping=1e-3, mixed_precision=True, solver="woodbury")
    monkeypatch.setattr(optim, "STREAM_BYTES", 0)
    monkeypatch.setattr(optim, "STREAM_RATIO", math.inf)
    changes = []
    for tol in (0.0, tolerance):
        start = {k: v.clone() for k, v in net.state_dict().items()}
        changes.append(_run_from(net, start, "step", closure, tolerance=tol, **options)[1])
        net.load_state_dict(start)
    assert rel(changes[1], changes[0]) < 100 * tolerance


def test_streamed_step_of_a_float32_network(device, monkeypatch):
    net, closure = _cache_problem("plain", device)
    net.float()
    x = torch.randn(30, 3, device=device, dtype=torch.float32)
    for dtype in (torch.float64, torch.float32):
        options = dict(solver="woodbury", solve_dtype=dtype, damping=1e-1)
        a, da, _, b, db, _ = _both_ways(monkeypatch, net, lambda: net(x) - 1, **options)
        assert rel(db, da) < 1e-4 and b[0].accepted


def test_streamed_step_falls_back_and_restores(monkeypatch):
    monkeypatch.setattr(optim, "STREAM_BYTES", 0)
    monkeypatch.setattr(optim, "STREAM_RATIO", math.inf)
    net, x = fl.mlp([1, 12, 1]), torch.randn(10, 1)

    def mixing():
        u = net(x)
        return u - u.mean() - x

    with pytest.raises(RuntimeError, match="disagrees with autograd"):
        fl.LevenbergMarquardt(net, jacobian="layerwise").step(mixing)
    opt = fl.LevenbergMarquardt(net)
    with pytest.warns(UserWarning, match="autograd Jacobian") as caught:
        assert opt.step(mixing).accepted
    assert caught[0].filename == __file__  # it points at the call of step
    assert opt.jacobian == "autograd"

    before = [p.detach().clone() for p in net.parameters()]
    calls = 0

    def hostile(raises):
        nonlocal calls
        calls += 1
        if calls > 1 and raises:
            raise RuntimeError("boom")
        return net(x) * (1.0 if calls == 1 else math.nan)

    info = fl.LevenbergMarquardt(net, max_trials=3).step(lambda: hostile(False))
    assert not info.accepted and info.trials == 3
    calls = 0
    with pytest.raises(RuntimeError, match="boom"):
        fl.LevenbergMarquardt(net).step(lambda: hostile(True))
    assert all(torch.equal(a, b) for a, b in zip(before, net.parameters(), strict=True))
    for scaling in ("identity", "marquardt"):
        for bad in (math.nan, math.inf):
            opt = fl.LevenbergMarquardt(net, scaling=scaling)
            opt._verified = True  # the check would find the bad entries first
            with pytest.raises(FloatingPointError):
                opt.step(lambda bad=bad: net(x) * bad)
            assert opt._diag is None


def test_only_large_jacobians_with_small_factors_are_streamed(monkeypatch):
    calls, cotangents = [], LinearTape.cotangents
    monkeypatch.setattr(LinearTape, "cotangents", lambda *a: calls.append(1) or cotangents(*a))
    monkeypatch.setattr(optim, "STREAM_BYTES", 2**20)

    def streams(d, points, width=60, **options):
        net, x = fl.mlp([d, width, width, 1]), torch.randn(points, d)
        opt = fl.LevenbergMarquardt(net, **options)
        with torch.enable_grad(), LinearTape(net, opt.params) as tape:
            blocks = [fl.forward_laplacian(net, x).lap, net(x[:9])]
            size = tape.factor_size(blocks)
            cache = cotangents(tape, blocks, torch.float64)
        stored = sum(c.x.numel() + sum(p.numel() for _, p in c.parts) for c in cache.calls)
        assert stored <= size
        calls.clear()
        opt.step(lambda: [fl.forward_laplacian(net, x).lap, net(x[:9])])
        return bool(calls)

    assert streams(2, 60)
    assert not streams(2, 20)  # small
    assert not streams(30, 60)  # 32 channels: the factors take as much memory as J
    assert not streams(2, 60, solver="exact")
    assert not streams(2, 60, jacobian="autograd")
    assert not streams(2, 100, width=8)  # more residuals than parameters


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
def test_streamed_step_saves_memory(monkeypatch):
    net = fl.mlp([2, 100, 100, 100, 1]).cuda()
    x = torch.rand(2048, 2, device="cuda")
    peaks, changes, start = [], [], {k: v.clone() for k, v in net.state_dict().items()}
    for limit in (math.inf, optim.STREAM_BYTES):
        monkeypatch.setattr(optim, "STREAM_BYTES", limit)
        opt = fl.LevenbergMarquardt(net)
        for _ in range(2):  # a second step must not find the buffers of the first one still in use
            net.load_state_dict(start)
            opt.damping = 1e-2
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            opt.step(lambda: fl.forward_laplacian(net, x).lap - 1)
            peak = torch.cuda.max_memory_allocated() - base
            assert torch.cuda.memory_allocated() - base < 2**20
        peaks.append(peak)
        changes.append(torch.cat([(p - start[k]).reshape(-1) for k, p in net.state_dict().items()]))
    assert peaks[1] < 0.6 * peaks[0]
    assert rel(changes[1], changes[0]) < TOL


# -- products with the Jacobian, and conjugate gradients -----------------------------
def _flat(net):
    return torch.cat([p.detach().reshape(-1) for p in net.parameters()])


def _step_from(net, start, closure, method="step", steps=1, **options):
    """Optimiser, infos and change of the parameters after some steps from ``start``."""
    net.load_state_dict(start)
    before = _flat(net)
    opt = fl.LevenbergMarquardt(net, **options)
    infos = [getattr(opt, method)(closure) for _ in range(steps)]
    return opt, infos, _flat(net) - before


def _start(net):
    return {k: v.clone() for k, v in net.state_dict().items()}


@pytest.mark.parametrize("kind", CACHE_KINDS)
def test_operator_equals_the_autograd_jacobian(kind, device):
    net, closure = _cache_problem(kind, device)
    opt = fl.LevenbergMarquardt(net)
    with LinearTape(net, opt.params) as tape:
        blocks = opt._normalize(opt._blocks(closure()))
        J, op = autograd_jacobian(stack_residuals(blocks), opt.params), tape.operator(blocks)
        tape.clear()
    assert (op.num_rows, op.num_params) == tuple(J.shape)
    z, v = torch.randn(J.shape[0], device=device), torch.randn(J.shape[1], device=device)
    Jv, Jz = op.jvp(v), op.vjp(z)
    size = J.norm()  # of a product with a vector of unit norm, up to cancellation
    assert (Jv - J @ v).norm() < 1e-14 * size * v.norm()
    assert (Jz - J.mT @ z).norm() < 1e-14 * size * z.norm()
    assert abs(torch.dot(Jv, z) - torch.dot(v, Jz)) < 1e-13 * Jv.norm() * z.norm()
    u, w = op.normal(v)
    assert torch.equal(u, Jv) and rel(w, J.mT @ (J @ v)) < 1e-13
    assert rel(op.column_squares(), J.square().sum(0)) < 1e-13


def test_operator_of_several_parts(device):
    J = torch.randn(30, 7, device=device)
    parts = J.split([4, 20, 6])

    def source(visit):
        for part in parts:
            visit(part)

    for op in (
        TapeOperator(parts, torch.float64),
        TapeOperator((), torch.float64, source=source, num_rows=30, num_params=7, device=device),
    ):
        z, v = torch.randn(30, device=device), torch.randn(7, device=device)
        assert rel(op.jvp(v), J @ v) < 1e-14 and rel(op.vjp(z), J.mT @ z) < 1e-14
        assert rel(op.normal(v)[1], J.mT @ (J @ v)) < 1e-14
        assert rel(op.column_squares(), J.square().sum(0)) < 1e-14
    for wrong in (29, 31):
        op = TapeOperator((), torch.float64, source=source, num_rows=wrong, num_params=7, device=device)
        with pytest.raises(ValueError, match="differs between calls"):
            op.vjp(torch.randn(wrong, device=device))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_batch_cg_products(device, dtype):
    net = fl.mlp([3, 8, 8, 2]).to(device, dtype)
    net[2].weight.requires_grad_(False)
    params = [p for p in net.parameters() if p.requires_grad]
    parts = []
    for n in (20, 20, 13, 9, 4):
        x = torch.randn(n, 3, device=device, dtype=dtype)
        with LinearTape(net, params) as tape:
            value, _, lap = fl.forward_laplacian(net, x, complex_output=True)
            part = tape.cotangents([lap + value.square()], dtype)
            part.labels[0] = "a" if n > 9 else "b"
            parts.append(part)
    op = TapeOperator(parts, torch.float64)
    v = torch.randn(op.num_params, device=device)
    z = torch.randn(op.num_rows, device=device)
    reference = op.normal(v), op.vjp(z)
    op.batch_chunks(2 * parts[0].num_bytes)
    assert [p.num_rows for p in op.parts] == [80, 26, 26]
    tol = 2e-6 if dtype == torch.float32 else 1e-13
    torch.testing.assert_close((op.normal(v), op.vjp(z)), reference, rtol=tol, atol=tol * v.norm().item())


def test_batch_cg_fallback(monkeypatch):
    net, closure = _cache_problem("plain", "cpu")
    with LinearTape(net, list(net.parameters())) as tape:
        blocks = closure()
        both = tape.cotangents(blocks, torch.float64)
        single = tape.cotangents(blocks[:1], torch.float64)
    op = TapeOperator([both, both, single, single], torch.float64)
    v = torch.randn(op.num_params)
    expected = op.normal(v)

    def fail(*args):
        raise torch.OutOfMemoryError()

    with monkeypatch.context() as patch:
        patch.setattr(type(single), "_stack_rows", fail)
        op.batch_chunks(2**20)
        assert len(op.parts) == 4
        torch.testing.assert_close(op.normal(v), expected)
    op.batch_chunks(2**20)
    assert len(op.parts) == 3
    torch.testing.assert_close(op.normal(v), expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
@pytest.mark.parametrize("precond", ["none", "kfac"])
def test_chunked_cg_batched_step(precond, monkeypatch):
    net, _, chunks = _chunk_problem("cuda", "complex")
    start = _start(net)
    options = dict(solver="cg", cg_precond=precond, damping=1.0, tolerance=1e-6)
    sizes = []
    original = TapeOperator.batch_chunks

    def record(op, limit):
        before = len(op.parts)
        result = original(op, limit)
        sizes.append((before, len(result.parts)))
        return result

    monkeypatch.setattr(TapeOperator, "batch_chunks", record)
    a, da = _run_from(net, start, "step_chunked", chunks, **options)
    assert not sizes
    b, db = _run_from(net, start, "step_chunked", chunks, cg_batch_chunks=True, **options)
    assert sizes == [(5, 1)]
    assert a.accepted and b.accepted
    assert rel(db, da) < 1e-8


def test_operator_ignores_autocast(device):
    net, x = fl.mlp([3, 8, 1]).to(device, torch.float32), torch.randn(9, 3, device=device).float()
    opt = fl.LevenbergMarquardt(net)
    with LinearTape(net, opt.params) as tape:
        blocks = [net(x)]
        J, op = autograd_jacobian(blocks[0][:, 0], opt.params).double(), tape.operator(blocks)
    v = torch.randn(J.shape[1], device=device)
    with torch.autocast(device.type, dtype=torch.bfloat16):
        assert rel(op.jvp(v), J @ v) < 1e-6 and op.jvp(v).dtype == torch.float64


ACCURATE = {"solver": "cg", "tolerance": 1e-12, "cg_max_iters": 1000}


@pytest.mark.parametrize("precond", ["none", "kfac", "nystrom"])
@pytest.mark.parametrize("scaling", ["identity", "marquardt", "marquardt_decay"])
@pytest.mark.parametrize("kind", ["plain", "jets", "complex", "shared", "extra", "particles"])
def test_converged_cg_step_equals_the_exact_step(kind, scaling, precond, device):
    net, closure = _cache_problem(kind, device)
    start, options = _start(net), {"scaling": scaling, "damping": 1.0}
    _, (a,), da = _step_from(net, start, closure, solver="exact", **options)
    _, (b,), db = _step_from(net, start, closure, cg_precond=precond, **options, **ACCURATE)
    assert a.accepted and b.accepted and a.trials == b.trials
    assert rel(db, da) < 1e-9
    assert b.loss == pytest.approx(a.loss, rel=1e-9) and b.gain_ratio == pytest.approx(a.gain_ratio, rel=1e-6)


@pytest.mark.parametrize("precond", ["none", "kfac", "nystrom"])
@pytest.mark.parametrize("kept", [True, False])
@pytest.mark.parametrize("kind", ["real", "complex", "blocks"])
def test_chunked_cg_step(kind, kept, precond, device, monkeypatch):
    """The exact step if converged; stopped early, that of step() on the same points."""
    if not kept:
        monkeypatch.setattr(optim, "CHUNK_BYTES", 0)
    net, whole, chunks = _chunk_problem(device, kind)
    # Kronecker factors know the mean of D for each layer only, and need long runs if it varies a lot.
    start, options = (
        _start(net),
        {"damping": 0.1, "scaling": "identity" if precond == "kfac" else "marquardt"},
    )
    _, a, da = _step_from(net, start, whole, solver="exact", **options)
    _, b, db = _step_from(net, start, chunks, "step_chunked", cg_precond=precond, **options, **ACCURATE)
    assert [i.trials for i in a] == [i.trials for i in b] and rel(db, da) < 1e-8
    early = {"solver": "cg", "cg_max_iters": 3, "cg_precond": precond}
    _, a, da = _step_from(net, start, whole, steps=3, **early, **options)
    _, b, db = _step_from(net, start, chunks, "step_chunked", steps=3, **early, **options)
    assert rel(db, da) < 1e-8 and b[-1].loss == pytest.approx(a[-1].loss)


def test_chunked_cg_step_recomputes_at_the_right_parameters(monkeypatch):
    """After a rejected trial the products must still be those at the start of the step."""
    monkeypatch.setattr(optim, "CHUNK_BYTES", 0)
    net, x = fl.mlp([1, 12, 12, 1]), torch.linspace(-2, 2, 40).unsqueeze(1)

    def residual(z):
        return 20 * (net(z) - torch.sin(5 * z)) ** 3

    start, options = _start(net), {"damping": 1e-9, "solver": "cg", "cg_max_iters": 12, "cg_precond": "kfac"}
    _, (a,), da = _step_from(net, start, lambda: residual(x), **options)
    _, (b,), db = _step_from(net, start, lambda: map(residual, x.split(13)), "step_chunked", **options)
    assert a.trials == b.trials > 1 and rel(db, da) < 1e-6


@pytest.mark.parametrize("precond", ["none", "kfac", "nystrom"])
@pytest.mark.parametrize("method", ["step", "step_chunked"])
def test_cg_trains(precond, method, device):
    net = fl.mlp([1, 16, 16, 1]).to(device)
    x = torch.linspace(0, 1, 64, device=device).unsqueeze(1)

    def residual():
        f = math.pi**2 * torch.sin(math.pi * x)
        return [fl.forward_laplacian(net, x).lap + f, 10 * net(x[:: len(x) - 1])]

    closure = residual if method == "step" else lambda: iter([residual()])
    options = {"cg_max_iters": 40, "cg_precond": precond}
    opt = fl.LevenbergMarquardt(net, solver="cg", **options)
    losses = [getattr(opt, method)(closure).loss for _ in range(25)]
    assert losses == sorted(losses, reverse=True) and losses[-1] < 1e-3 * losses[0]


def test_cg_of_a_float32_network(device):
    net = fl.mlp([2, 64, 64, 1]).to(device, torch.float32)
    x = torch.rand(100, 2, device=device, dtype=torch.float32)

    def residual():
        return fl.forward_laplacian(net, x, grad=False).lap + 1

    opt = fl.LevenbergMarquardt(net, solver="cg")
    losses = [opt.step(residual).loss for _ in range(20)]
    assert opt._kfac is not None and opt._kfac.layers and losses[-1] < 1e-4 * losses[0]
    # Down to the rounding of float32: no error, no increase, and the parameters stay finite.
    more = [opt.step(residual) for _ in range(15)]
    assert more[-1].loss <= losses[-1] and torch.isfinite(_flat(net)).all()


def _krylov(op, r, damping, scale=None, preconditioner=None, tolerance=1e-14, iters=500, **options):
    identity = lambda damping: lambda v: v  # noqa: E731
    return optim._KrylovSystem(
        op, r, op.vjp(r), scale, preconditioner or identity, tolerance, iters, **options
    ).solve(damping)


def test_predicted_decrease_of_an_unfinished_solve(device):
    J, r = torch.randn(40, 25, device=device), torch.randn(40, device=device)
    op, before = TapeOperator([J], torch.float64), 0.0
    for iters in range(1, 12):
        step, predicted = _krylov(op, r, 0.1, iters=iters)
        assert predicted == pytest.approx((r.square().sum() - (r + J @ step).square().sum()).item())
        assert predicted > 0.99 * before
        before = predicted


@pytest.mark.parametrize("scaled", [False, True])
def test_trust_radius(scaled, device):
    J, r = torch.randn(40, 25, device=device), torch.randn(40, device=device)
    op = TapeOperator([J], torch.float64)
    scale = 0.1 + torch.rand(25, device=device) if scaled else None

    def size(v):
        return (v.square() * (1 if scale is None else scale)).sum().sqrt().item()

    free, best = _krylov(op, r, 1e-3, scale)
    assert _krylov(op, r, 1e-3, scale, radius=2 * size(free))[0].equal(free)
    gains = []
    for fraction in (0.01, 0.2, 0.5, 0.9):
        step, predicted = _krylov(op, r, 1e-3, scale, radius=fraction * size(free))
        assert size(step) == pytest.approx(fraction * size(free), rel=1e-12)
        gains.append(predicted)
    assert gains == sorted(gains) and 0 < gains[0] and gains[-1] <= best
    # A very short step is the one along the steepest descent.
    tiny = _krylov(op, r, 1e-3, scale, radius=1e-6 * size(free))[0]
    assert rel(tiny / tiny.norm(), -op.vjp(r) / op.vjp(r).norm()) < 1e-12


def test_trust_radius_bounds_every_step():
    net = fl.mlp([1, 12, 12, 1])
    residual, _ = _poisson(net)
    opt = fl.LevenbergMarquardt(net, solver="cg", trust_radius=0.05, damping=1e-6)
    for _ in range(20):
        before = _flat(net)
        info = opt.step(residual)
        assert info.accepted and (_flat(net) - before).norm() <= 0.05 * (1 + 1e-9)


def test_cg_gives_up_without_a_useful_direction():
    """No gradient, or products that disagree: no trial is evaluated and the damping goes up."""
    net, calls = fl.mlp([1, 6, 1]), []
    x = torch.ones(4, 1)

    def residual():
        calls.append(1)
        return (net(x) - net(x).detach()) ** 2 + 1

    start = _flat(net)
    info = fl.LevenbergMarquardt(net, solver="cg", max_trials=3).step(residual)
    assert not info.accepted and len(calls) == 1 and torch.equal(_flat(net), start)
    J, r = torch.randn(9, 5), torch.randn(9)
    op = TapeOperator([J], torch.float64)
    gradient = op.vjp(r)
    normal, op.normal = op.normal, lambda v: (normal(v)[0], -normal(v)[1])
    assert optim._KrylovSystem(op, r, gradient, None, lambda _: lambda v: v, 1e-9, 9).solve(1e-3) is None


def test_cg_adapts_its_tolerance():
    net = fl.mlp([1, 10, 1])
    residual, _ = _poisson(net)
    opt, seen = fl.LevenbergMarquardt(net, solver="cg"), []
    make = optim._KrylovSystem.__init__

    def spy(self, J, r, gradient, scale, preconditioner, tolerance, *rest):
        seen.append((tolerance, gradient.norm().item()))
        make(self, J, r, gradient, scale, preconditioner, tolerance, *rest)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(optim._KrylovSystem, "__init__", spy)
        for _ in range(6):
            opt.step(residual)
        opt.resampled()
        opt.step(residual)
        opt.tolerance = 0.03
        opt.step(residual)
    assert seen[0][0] == seen[6][0] == 1e-3 and seen[7][0] == 0.03
    for (_, before), (eta, now) in zip(seen[:5], seen[1:6], strict=True):
        assert eta == pytest.approx(min(max(0.9 * (now / before) ** 2, 1e-4), 0.25))


@pytest.mark.parametrize("scaled", [False, True])
@pytest.mark.parametrize("kind", ["jets", "shared", "extra", "particles", "many"])
def test_kronecker_factors_equal_their_definition(kind, scaled, device):
    net, closure = _cache_problem(kind, device)
    opt = fl.LevenbergMarquardt(net)
    with LinearTape(net, opt.params) as tape:
        op, offsets = tape.operator(opt._normalize(opt._blocks(closure()))), tape.offsets
    P, lam, c = op.num_params, 0.3, 0.07
    scale = 0.5 + torch.rand(P, device=device) if scaled else None
    D = torch.ones(P, device=device) if scale is None else scale
    M = optim._KroneckerFactors(op, offsets).inverse(lam, scale, c)
    inverse = torch.stack([M(e) for e in torch.eye(P, device=device)], 1)
    assert rel(inverse, inverse.mT) < 1e-12 and torch.linalg.eigvalsh(inverse).min() > 0
    reference = torch.diag(op.column_squares() + lam * D)
    for m in net.modules():
        if not isinstance(m, nn.Linear) or not m.weight.requires_grad:
            continue
        trained = m.bias.requires_grad
        A, B = 0, 0
        for call in op.parts[0].uses[id(m.weight)]:
            ones = torch.zeros(*call.x.shape[:2], 1, device=device)
            ones[:, : call.values] = 1
            x = torch.cat([call.x, ones], -1) if trained else call.x
            A = A + torch.einsum("nqi,nqj->ij", x, x) / (x.shape[0] * x.shape[1])
            B = B + sum(torch.einsum("nkqa,nkqb->ab", y, y) for _, y in call.parts)
        i, (o, h) = offsets[id(m.weight)], m.weight.shape
        order = torch.arange(i, i + o * h, device=device).view(o, h)
        if trained:
            j = offsets[id(m.bias)]
            order = torch.cat([order, torch.arange(j, j + o, device=device)[:, None]], 1)
        order = order.reshape(-1)
        block = torch.kron(B, A) + c * lam * D[order].mean() * torch.eye(len(order), device=device)
        reference[order[:, None], order] = block
    assert rel(inverse @ reference, torch.eye(P, device=device)) < 1e-9


@pytest.mark.parametrize("precond", ["kfac", "nystrom"])
def test_preconditioners_are_reused(precond, monkeypatch):
    net = fl.mlp([1, 10, 1])
    residual, _ = _poisson(net)
    opt = fl.LevenbergMarquardt(net, solver="cg", cg_precond=precond, cg_kfac_refresh=3)
    kind = optim._KroneckerFactors if precond == "kfac" else optim._NystromFactors
    built, make = [], kind.__init__
    monkeypatch.setattr(kind, "__init__", lambda *a: built.append(1) or make(*a))
    counts = []
    for action in (None, None, None, None, "resampled", "reset", "layers", None):
        closure = residual
        if action == "layers":  # the output layer alone, so the factors no longer fit
            h = torch.randn(5, 10)
            closure = lambda h=h: net[2](h) - 1  # noqa: E731
        elif action:
            getattr(opt, action)()
        opt.step(closure)
        counts.append(len(built))
    # A sketch still fits when other layers are used: it is of the whole matrix.
    assert counts == [1, 1, 1, 2, 3, 4, *((5, 6) if precond == "kfac" else (4, 4))]
    opt.load_state_dict(opt.state_dict())
    opt.step(residual)
    assert len(built) == counts[-1] + 1


@pytest.mark.parametrize("scaled", [False, True])
def test_nystrom_preconditioner(scaled, device):
    """Exact for a matrix of low rank, and far fewer iterations for one with a few large eigenvalues."""
    J = torch.randn(200, 6, device=device) @ torch.randn(6, 120, device=device)
    scale = 0.1 + torch.rand(120, device=device) if scaled else None
    H = J.mT @ J + 0.01 * torch.diag(torch.ones(120, device=device) if scale is None else scale)
    state = torch.get_rng_state()
    factors = optim._NystromFactors(TapeOperator([J], torch.float64), scale, 12)
    assert torch.equal(torch.get_rng_state(), state)
    v = torch.randn(120, device=device)
    # The smallest eigenvalue kept is zero, so the constant factor is the damping.
    assert rel(factors.inverse(0.01)(H @ v), 0.01 * v) < 1e-6
    J = J + 0.01 * torch.randn(200, 120, device=device)
    op, r = TapeOperator([J], torch.float64), torch.randn(200, device=device)
    iterations = []
    for M in (lambda damping: lambda v: v, optim._NystromFactors(op, None, 12).inverse):
        system = optim._KrylovSystem(op, r, op.vjp(r), None, M, 1e-6, 500)
        system.solve(0.01)
        iterations.append(system.iterations)
    assert iterations[1] < 0.7 * iterations[0]
    zero = TapeOperator([torch.zeros(5, 4, device=device)], torch.float64)
    assert torch.equal(optim._NystromFactors(zero, None, 3).inverse(0.5)(v[:4]), v[:4])


@pytest.mark.parametrize("scaled", [False, True])
@pytest.mark.parametrize("damping", [1e-8, 1e-2, 1e3])
def test_nystrom_flattens_the_spectrum(damping, scaled, device):
    P, rank = 60, 10
    J = torch.randn(80, P, device=device) * torch.logspace(0, -4, P, device=device)
    scale = 0.1 + torch.rand(P, device=device) if scaled else None
    root = torch.ones(P, device=device) if scale is None else scale.rsqrt()
    factors = optim._NystromFactors(TapeOperator([J], torch.float64), scale, rank)
    M = torch.stack([factors.inverse(damping)(e) for e in torch.eye(P, device=device)], 1)
    U, s = factors.U, factors.values
    assert U.shape == (P, rank) and (s.diff() <= 0).all()
    expected = U @ torch.diag((s[-1] + damping) / (s + damping)) @ U.mT
    expected = root[:, None] * (expected + torch.eye(P, device=device) - U @ U.mT) * root
    assert rel(M, expected) < 1e-12 and rel(M, M.mT) < 1e-14
    assert torch.linalg.eigvalsh(M / root[:, None] / root).min() > 0
    G = root[:, None] * (J.mT @ J) * root
    H = G + damping * torch.eye(P, device=device)
    kappa = [torch.linalg.cond(H).item()]
    L = torch.linalg.cholesky(M / root[:, None] / root)
    kappa.append(torch.linalg.cond(L.mT @ H @ L).item())
    assert kappa[1] < (2 if damping == 1e3 else 0.1 * kappa[0])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
@pytest.mark.parametrize("precond", ["kfac", "nystrom", "none"])
@pytest.mark.parametrize("scaling", ["identity", "marquardt"])
def test_cg_with_a_stored_jacobian(precond, scaling, monkeypatch):
    """The same steps as with the factors, for float32 networks of the right size only."""
    net = fl.mlp([4, 64, 64, 1]).cuda().float()
    x = torch.rand(256, 4, device="cuda", dtype=torch.float32)
    start, parts, make = _start(net), [], optim._KrylovSystem.__init__

    def spy(self, J, *rest):
        parts.append(type(J.parts[0]).__name__)
        make(self, J, *rest)

    monkeypatch.setattr(optim._KrylovSystem, "__init__", spy)

    def residual():
        return fl.forward_laplacian(net, x, grad=False).lap + 1

    options = {"solver": "cg", "cg_precond": precond, "scaling": scaling, "damping": 10.0}

    def step(method="step", **changes):
        closure = residual if method == "step" else lambda: [residual()]
        return _step_from(net, start, closure, method, **{**options, **changes})[2]

    dense = step()
    assert parts == ["_DenseJacobian"]
    step("step_chunked"), step(cg_max_iters=5)
    monkeypatch.setattr(optim, "DENSE_BYTES", 2**20)
    factors = step()
    assert parts[1:] == ["CotangentCache"] * 3
    # The entries of 1 / D differ a lot, which amplifies the rounding of float32 in both products.
    assert rel(dense, factors) < (1e-4 if scaling == "identity" else 1e-2)
    monkeypatch.setattr(optim, "DENSE_BYTES", 2**28)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *_: (0, 0))
    monkeypatch.setattr(torch.cuda, "memory_reserved", torch.cuda.memory_allocated)
    step()
    monkeypatch.undo()
    monkeypatch.setattr(optim._KrylovSystem, "__init__", spy)

    def full(*args, **kwargs):
        raise torch.OutOfMemoryError("full")

    zeros = torch.zeros
    big = lambda *a, **k: full() if a[:1] == (256,) and len(a) > 1 else zeros(*a, **k)  # noqa: E731
    monkeypatch.setattr(torch, "zeros", big)
    step()
    assert parts[4:] == ["CotangentCache"] * 2


def test_cg_falls_back_when_rows_mix_points():
    net, x = fl.mlp([1, 6, 1]), torch.randn(20, 1)

    def residual():
        u = net(x)
        return u - u.mean() - x

    def chunks():
        yield residual()

    options = {"solver": "cg", "damping": 0.1, "tolerance": 1e-13, "cg_max_iters": 500}
    with pytest.raises(RuntimeError, match="disagrees with autograd"):
        fl.LevenbergMarquardt(net, jacobian="layerwise", solver="cg").step(residual)
    start = _start(net)
    _, _, exact = _step_from(net, start, residual, jacobian="autograd", solver="exact", damping=0.1)
    for method, closure in (("step", residual), ("step_chunked", chunks)):
        for precond in ("auto", "kfac", "nystrom"):
            with pytest.warns(UserWarning, match="autograd Jacobian"):
                opt, (info,), change = _step_from(net, start, closure, method, cg_precond=precond, **options)
            assert info.accepted and opt.jacobian == "autograd" and rel(change, exact) < 1e-9


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
@pytest.mark.parametrize("kept", [True, False])
def test_chunked_cg_step_forms_no_matrix(kept, monkeypatch):
    if not kept:
        monkeypatch.setattr(optim, "CHUNK_BYTES", 2**20)
    net = fl.mlp([20, 128, 128, 1]).cuda().float()
    x = torch.rand(4096, 20, device="cuda", dtype=torch.float32)

    def chunks():
        for z in x.split(512):
            yield fl.forward_laplacian(net, z, grad=False).lap + 1

    opt = fl.LevenbergMarquardt(net, solver="cg", scaling="marquardt")
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    assert opt.step_chunked(chunks).accepted and opt.step_chunked(chunks).accepted
    peak = torch.cuda.max_memory_allocated() - base
    # The factors of all chunks take 181 MiB, J in float32 302 MiB and J^T J 2.8 GiB.
    assert opt.num_params == 19329 and peak < (420 if kept else 260) * 2**20


# -- damping, scaling, second-order correction, robust losses -------------------------
@pytest.mark.parametrize("solver", ["exact", "woodbury", "streamed", "cg", "chunked"])
@pytest.mark.parametrize("scaling", ["identity", "marquardt"])
def test_automatic_damping(solver, scaling, device, monkeypatch):
    net, closure = _cache_problem("jets", device)
    _, J = fl.LevenbergMarquardt(net).linearize(closure)
    top = J.square().sum(0).max().item() if scaling == "identity" else 1.0
    if solver == "streamed":
        monkeypatch.setattr(optim, "STREAM_BYTES", 0)
        monkeypatch.setattr(optim, "STREAM_RATIO", math.inf)
    method = "step_chunked" if solver == "chunked" else "step"
    call = closure if method == "step" else lambda: [closure()]
    options = {"scaling": scaling, "solver": "auto" if solver in ("streamed", "chunked") else solver}
    start = _start(net)
    _, a, da = _step_from(net, start, call, method, damping=0.01 * top, **options)
    opt, b, db = _step_from(net, start, call, method, damping="auto", **options)
    assert rel(db, da) < 1e-9 and b[0].damping == pytest.approx(a[0].damping)
    opt.reset()
    assert opt.damping == "auto"
    assert opt.step_chunked(call) if method == "step_chunked" else opt.step(call)
    assert isinstance(opt.damping, float)
    opt.reset(0.5)
    assert opt.damping == 0.5


def test_automatic_damping_stays_within_its_bounds_and_in_the_state():
    net = fl.mlp([1, 4, 1])
    x = torch.ones(3, 1)
    opt = fl.LevenbergMarquardt(net, damping="auto", min_damping=1e-3)
    state = opt.state_dict()
    assert state["damping"] == "auto"
    assert opt.step(lambda: net(x) * 1e-9 + 1).damping >= 1e-3
    other = fl.LevenbergMarquardt(net)
    other.load_state_dict(state)
    assert other.damping == "auto"
    for bad in ("large", -1.0, 0.0):
        with pytest.raises(ValueError):
            fl.LevenbergMarquardt(net, damping=bad)
    with pytest.raises(ValueError):
        opt.reset("large")


def test_sequential_windows_choose_the_damping_again():
    net, seen = fl.mlp([1, 6, 1]), []
    x = torch.linspace(0, 1, 10).unsqueeze(1)

    def make(model, size, previous):
        return lambda: size * (model(x) - x**2)

    opt = fl.LevenbergMarquardt(net, damping="auto")
    reset = opt.reset
    opt.reset = lambda damping=None: (reset(damping), seen.append(opt.damping))
    fl.fit_sequential(net, [1.0, 100.0], make, steps=2, optimizer=opt)
    assert seen == ["auto", "auto"]


def test_decaying_scale(device):
    net = fl.mlp([1, 3, 1]).to(device)
    opt = fl.LevenbergMarquardt(net, scaling="marquardt_decay", scaling_decay=0.5, scaling_floor=1e-3)
    a = torch.arange(1.0, 11.0, device=device)
    assert torch.equal(opt._scale(a), a)
    b = torch.full_like(a, 2.0)
    assert torch.equal(opt._scale(b), torch.maximum(b, 0.5 * a))
    # The floor is relative to the tensor (weights and biases of 3, 3, 3 and 1 entries), and to
    # the largest entry of all where a tensor has no influence.
    opt.reset()
    c = torch.tensor([1e6, 0, 0, 2.0, 0, 1, 0, 0, 0, 5], device=device)
    expected = torch.tensor([1e6, 1e3, 1e3, 2, 2e-3, 1, 1e3, 1e3, 1e3, 5], device=device)
    assert rel(opt._scale(c), expected) < 1e-15 and torch.equal(opt._diag, c)
    opt.reset()
    assert torch.equal(opt._scale(torch.zeros_like(c)), torch.ones_like(c))


def test_decaying_scale_trains():
    net = fl.mlp([1, 12, 12, 1])
    residual, x = _poisson(net)
    opt = fl.LevenbergMarquardt(net, scaling="marquardt_decay")
    for _ in range(60):
        opt.step(residual)
    assert (net(x) - torch.sin(math.pi * x)).abs().max() < 1e-3


def _geodesic_reference(net, closure, damping, h, scaled):
    """The corrected step from dense matrices."""
    opt = fl.LevenbergMarquardt(net)
    r, J = opt.linearize(closure)
    base = opt._read()
    D = J.square().sum(0) if scaled else torch.ones(J.shape[1], device=J.device)
    D = D.clamp_min(1e-12 * D.max())
    H = J.mT @ J + damping * torch.diag(D)
    v = -torch.linalg.solve(H, J.mT @ r)
    opt._write(base, h * v)
    moved = opt.linearize(closure)[0]
    opt._write(base)
    a = -0.5 * torch.linalg.solve(H, J.mT @ (2 / h**2 * (moved - r - h * J @ v)))
    return v, a, D


@pytest.mark.parametrize("solver", ["exact", "woodbury", "mixed", "streamed", "cg"])
@pytest.mark.parametrize("scaling", ["identity", "marquardt"])
def test_geodesic_acceleration(solver, scaling, device, monkeypatch):
    net, closure = _cache_problem("jets", device)
    if solver == "streamed":
        monkeypatch.setattr(optim, "STREAM_BYTES", 0)
        monkeypatch.setattr(optim, "STREAM_RATIO", math.inf)
    start, damping = _start(net), 3.0
    v, a, D = _geodesic_reference(net, closure, damping, 0.1, scaling == "marquardt")
    ratio = (2 * (a.square() * D).sum().sqrt() / (v.square() * D).sum().sqrt()).item()
    assert ratio > 1e-3
    options = {"damping": damping, "scaling": scaling, "geodesic": True}
    options |= ACCURATE if solver == "cg" else {"solver": solver if solver != "streamed" else "auto"}
    if solver == "mixed":
        options |= {"solver": "exact", "mixed_precision": True}
    for alpha, expected in ((1.01 * ratio, v + a), (0.99 * ratio, v)):
        _, (info,), change = _step_from(net, start, closure, geodesic_alpha=alpha, **options)
        assert info.trials == 1 and info.accepted and rel(change, expected) < 1e-7


def test_geodesic_acceleration_factorises_once(monkeypatch):
    net = fl.mlp([1, 8, 1])
    residual, _ = _poisson(net)
    calls, factor = [], optim._cholesky
    monkeypatch.setattr(optim, "_cholesky", lambda *a: calls.append(1) or factor(*a))
    info = fl.LevenbergMarquardt(net, geodesic=True).step(residual)
    assert len(calls) == info.trials


def test_geodesic_acceleration_survives_a_bad_probe():
    """The probe leaves the domain of the residual, the step itself does not."""
    net, calls = fl.mlp([1, 6, 1]), []
    residual, _ = _poisson(net)

    def closure():
        calls.append(1)
        r = residual()
        return [b * float("nan") for b in r] if len(calls) == 2 else r

    start = _start(net)
    _, (a,), da = _step_from(net, start, closure, geodesic=True, damping=100.0)
    _, (b,), db = _step_from(net, start, residual, damping=100.0)
    assert a.trials == 1 and a.accepted and b.accepted and torch.equal(da, db)
    with pytest.raises(ValueError, match="step_chunked"):
        fl.LevenbergMarquardt(net, geodesic=True).step_chunked(lambda: [residual()])


RHO = {
    "huber": lambda s, c: torch.where(s <= c**2, s, 2 * c * s.sqrt() - c**2),
    "cauchy": lambda s, c: c**2 * torch.log(1 + s / c**2),
    "charbonnier": lambda s, c: 2 * c**2 * (torch.sqrt(1 + s / c**2) - 1),
}


@pytest.mark.parametrize("loss", list(RHO))
def test_weights_are_the_derivative_of_the_loss(loss):
    rho, weight = optim._LOSSES[loss]
    s = torch.logspace(-6, 6, 50, requires_grad=True)
    for c in (0.1, 1.0, 7.0):
        value = rho(s, c)
        assert rel(value.detach(), RHO[loss](s, c).detach()) < 1e-9
        assert rel(weight(s.detach(), c), torch.autograd.grad(value.sum(), s)[0]) < 1e-12
    small = torch.logspace(-12, -6, 9)
    assert rel(rho(small, 1.0), small) < 1e-6 and weight(torch.zeros(1), 0.5).item() == pytest.approx(1)


@pytest.mark.parametrize("loss", list(RHO))
@pytest.mark.parametrize("kind", ["real", "complex", "blocks"])
def test_robust_loss(loss, kind, device):
    """The gradient and the objective are those of the loss, for every way to compute them."""
    net, whole, chunks = _chunk_problem(device, kind)
    c, start = 0.3, _start(net)
    options = {"loss": loss, "loss_scale": c, "damping": 0.5}

    def objective():
        out = whole()
        blocks = list(out.values()) if isinstance(out, dict) else out if isinstance(out, list) else [out]
        moduli = [torch.view_as_real(b).square().sum(-1) if b.is_complex() else b.square() for b in blocks]
        return sum(RHO[loss](s, c).sum() / len(s) for s in moduli)

    value = objective()
    exact = torch.cat([g.reshape(-1) for g in torch.autograd.grad(value, list(net.parameters()))])
    r, J = fl.LevenbergMarquardt(net, **options).linearize(whole)
    assert rel(2 * J.mT @ r, exact) < TOL
    _, (a,), da = _step_from(net, start, whole, **options)
    assert a.previous_loss == pytest.approx(value.item()) and a.loss == pytest.approx(objective().item())
    assert a.accepted and a.gain_ratio >= 1e-3
    _, (b,), db = _step_from(net, start, chunks, "step_chunked", **options)
    _, _, dc = _step_from(net, start, chunks, "step_chunked", **options, **ACCURATE)
    assert rel(db, da) < 1e-9 and rel(dc, da) < 1e-8 and b.loss == pytest.approx(a.loss)


def test_robust_loss_groups_real_and_imaginary_parts():
    net = fl.mlp([1, 4, 2])
    opt = fl.LevenbergMarquardt(net, loss="huber", loss_scale=1.0)
    (root,) = opt._weigh([torch.tensor([3 + 4j, 0.6 + 0.6j])])
    assert rel(root**2, torch.tensor([0.2, 1.0])) < 1e-15


def test_a_large_scale_gives_least_squares():
    net = fl.mlp([1, 8, 1])
    residual, _ = _poisson(net)
    start = _start(net)
    _, _, a = _step_from(net, start, residual, steps=3)
    for loss in RHO:
        _, _, b = _step_from(net, start, residual, steps=3, loss=loss, loss_scale=1e6)
        assert rel(b, a) < 1e-6


@pytest.mark.parametrize("loss", ["huber", "cauchy"])
def test_robust_loss_ignores_outliers(loss):
    x = torch.linspace(-1, 1, 200).unsqueeze(1)
    clean = torch.sin(3 * x)
    y = clean.clone()
    y[::9] += 5
    errors = []
    for options in ({}, {"loss": loss, "loss_scale": 0.05}):
        torch.manual_seed(1)
        net = fl.mlp([1, 12, 1])
        opt = fl.LevenbergMarquardt(net, **options)
        for _ in range(60):
            opt.step(lambda net=net: net(x) - y)
        errors.append((net(x) - clean).square().mean().sqrt().item())
    assert errors[0] > 0.3 and errors[1] < 0.03


def test_resampled_keeps_the_damping():
    net = fl.mlp([1, 6, 1])
    residual, _ = _poisson(net)
    opt = fl.LevenbergMarquardt(net, solver="cg", cg_precond="kfac", scaling="marquardt")
    opt.step(residual)
    opt._growth, damping, diag = 64.0, opt.damping, opt._diag.clone()
    opt.resampled()
    assert (opt._growth, opt.damping, opt._gradient_norm, opt._kfac) == (2.0, damping, None, None)
    assert torch.equal(opt._diag, diag)
    opt.resampled(decay_scaling=0.25)
    assert torch.equal(opt._diag, 0.25 * diag)
    fresh = fl.LevenbergMarquardt(net)
    fresh.resampled(0.5)
    assert fresh._diag is None
    with pytest.raises(ValueError):
        opt.resampled(2.0)


@pytest.mark.parametrize("options", [{"solver": "cg"}, {"scaling": "marquardt_decay"}, {"damping": "auto"}])
def test_state_dict_with_new_options(options):
    net = fl.mlp([1, 10, 1])
    residual, _ = _poisson(net, 20)
    opt = fl.LevenbergMarquardt(net, **options)
    for _ in range(3):
        opt.step(residual)
    weights, state = _start(net), opt.state_dict()
    a = opt.step(residual)
    net.load_state_dict(weights)
    fresh = fl.LevenbergMarquardt(net, **options)
    fresh.load_state_dict(state)
    assert fresh.step(residual) == a


def test_state_dict_of_older_versions():
    net = fl.mlp([1, 10, 1])
    opt = fl.LevenbergMarquardt(net, scaling="marquardt_decay", scaling_decay=0.7)
    opt.load_state_dict({"damping": 0.5, "growth": 4.0, "diag": None})
    assert (opt.damping, opt._growth, opt._diag, opt.scaling_decay) == (0.5, 4.0, None, 0.7)


def test_new_bad_arguments_raise():
    net = fl.mlp([1, 4, 1])
    for kwargs in (
        {"cg_precond": "ilu"},
        {"cg_max_iters": 0},
        {"cg_kfac_damping": 0.0},
        {"cg_kfac_refresh": 0},
        {"cg_nystrom_rank": 0},
        {"solver": "cg", "trust_radius": 0.0},
        {"trust_radius": 1.0},
        {"scaling_decay": 1.5},
        {"scaling_floor": 0.0},
        {"geodesic_alpha": 0.0},
        {"geodesic_h": 0.0},
        {"loss": "l1"},
        {"loss_scale": 0.0},
    ):
        with pytest.raises(ValueError):
            fl.LevenbergMarquardt(net, **kwargs)
    for options in ({"solver": "cg"}, {"loss": "huber"}):
        opt = fl.LevenbergMarquardt(net, **options)
        with pytest.raises(ValueError):
            opt.step(lambda: net(torch.ones(3, 1)).sum())
        with pytest.raises(FloatingPointError):
            opt.step(lambda: net(torch.ones(3, 1)) * float("inf"))


@pytest.mark.parametrize("kind", ["jets", "complex", "shared", "extra", "many"])
def test_balanced_blocks(kind, device):
    net, closure = _cache_problem(kind, device)
    params = [p for p in net.parameters() if p.requires_grad]
    weights = fl.balance_blocks(net, closure, clip=(1e-12, 1e12))
    out = closure()
    named = out if isinstance(out, dict) else dict(enumerate(out if isinstance(out, list) else [out]))
    traces = [
        (autograd_jacobian(stack_residuals([b]), params).square().sum() / len(b)).item()
        if b.requires_grad
        else 0.0
        for b in named.values()
    ]
    used = [t for t in traces if t > 0]
    mean = math.exp(sum(math.log(1 / (t + 1e-8)) for t in used) / len(used))
    expected = [1 / (t + 1e-8) / mean if t > 0 else 1.0 for t in traces]
    assert isinstance(weights, dict) == isinstance(out, dict)
    values = list(weights.values()) if isinstance(weights, dict) else weights
    assert values == pytest.approx(expected, rel=1e-9)
    evaluated = fl.balance_blocks(net, closure(), clip=(1e-12, 1e12))
    assert (list(evaluated.values()) if isinstance(evaluated, dict) else evaluated) == pytest.approx(values)


def test_balanced_blocks_follow_slowly():
    net, x = fl.mlp([1, 5, 1]), torch.randn(8, 1)

    def closure():
        return {"a": 1e3 * net(x), "b": 1e-3 * net(x)}

    w = fl.balance_blocks(net, closure, clip=(1e-20, 1e20))
    assert w["a"] * w["b"] == pytest.approx(1) and w["b"] / w["a"] == pytest.approx(1e12, rel=1e-1)
    assert fl.balance_blocks(net, closure) == pytest.approx({"a": 1e-3, "b": 1e3})
    prev = {"a": 4.0, "b": 0.25}
    mixed = fl.balance_blocks(net, closure, ema=0.75, prev=prev, clip=(1e-20, 1e20))
    assert mixed["a"] == pytest.approx(4**0.75 * w["a"] ** 0.25)
    assert fl.balance_blocks(net, closure, ema=1.0, prev=prev) == pytest.approx(prev)
    before = _flat(net)
    with pytest.raises(ValueError):
        fl.balance_blocks(net, closure, method="grad")
    with pytest.raises(ValueError):
        fl.balance_blocks(net, closure, clip=(0.0, 1.0))
    # Rows that mix points are handled by autograd.
    mixing = fl.balance_blocks(net, lambda: [net(x) - net(x).mean(), 2 * net(x)])
    assert mixing[0] > mixing[1] and torch.equal(_flat(net), before)
