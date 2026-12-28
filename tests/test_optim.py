import math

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
