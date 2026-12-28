"""Aggressive pre-release robustness and edge-case tests for fltorch."""

from __future__ import annotations

import gc
import math

import pytest
import torch
import torch.nn.functional as F
from torch import nn

import fltorch as fl
from fltorch import optim
from fltorch.jacobian import LinearTape, autograd_jacobian, stack_residuals

DEVICES = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
CUDA_ONLY = pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")


def _hook_count(model: nn.Module) -> int:
    return sum(
        len(m._forward_hooks)
        + len(m._forward_pre_hooks)
        + len(m._backward_hooks)
        + len(m._backward_pre_hooks)
        for m in model.modules()
    )


def _snapshot_params(model: nn.Module) -> list[torch.Tensor]:
    return [p.detach().clone() for p in model.parameters()]


def _assert_params_equal(before: list[torch.Tensor], model: nn.Module) -> None:
    for a, b in zip(before, model.parameters(), strict=True):
        assert torch.equal(a, b)


def _assert_kfac_finite(kfac) -> None:
    if kfac is None:
        return
    for layer in kfac.layers:
        for t in (layer.a, layer.U, layer.b, layer.V):
            assert torch.isfinite(t).all()
    if kfac.diag is not None:
        assert torch.isfinite(kfac.diag).all()


def _assert_nystrom_finite(nystrom) -> None:
    if nystrom is None:
        return
    if nystrom.U is not None:
        assert torch.isfinite(nystrom.U).all()
    if nystrom.values is not None:
        assert torch.isfinite(nystrom.values).all()


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


class _LNNet(nn.Module):
    def __init__(self, out_dim: int = 1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2, 6), nn.LayerNorm(6), nn.Tanh(), nn.Linear(6, out_dim))

    def forward(self, x):
        return self.net(x)


class _RMSNet(nn.Module):
    def __init__(self, out_dim: int = 1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2, 6), nn.RMSNorm(6), nn.Tanh(), nn.Linear(6, out_dim))

    def forward(self, x):
        return self.net(x)


class _Conv1dNet(nn.Module):
    def __init__(self, out_dim: int = 1, groups: int = 1):
        super().__init__()
        self.proj = nn.Linear(2, 16)
        self.conv = nn.Conv1d(4, 4, 3, padding=1, groups=groups)
        self.head = nn.Linear(16, out_dim)

    def forward(self, x):
        h = torch.tanh(self.proj(x)).reshape(-1, 4, 4)
        h = torch.tanh(self.conv(h)).reshape(-1, 16)
        return self.head(h)


class _SDPANet(nn.Module):
    def __init__(self, out_dim: int = 2):
        super().__init__()
        self.qkv = nn.Linear(2, 12)
        self.head = nn.Linear(4, out_dim)

    def forward(self, x):
        q, k, v = self.qkv(x).reshape(-1, 2, 6).split(2, dim=-1)
        return self.head(F.scaled_dot_product_attention(q, k, v).reshape(-1, 4))


class _PairNet(nn.Module):
    def __init__(self, out_dim: int = 2):
        super().__init__()
        self.phi = nn.Sequential(fl.PairFeatures(), fl.mlp([2, 6, out_dim]))

    def forward(self, x):
        pairs = torch.stack([x, x.roll(-1, 1)], dim=-1)
        return self.phi(pairs).sum(1)


def _make_complex_module(name: str) -> nn.Module:
    if name == "ModifiedMLP":
        return fl.ModifiedMLP([2, 6, 6, 2])
    if name == "RWFLinear":
        return nn.Sequential(fl.RWFLinear(2, 6), nn.Tanh(), fl.RWFLinear(6, 2))
    if name == "PairFeatures":
        return _PairNet(2)
    if name == "AffineModel":
        return fl.AffineModel(fl.mlp([2, 6, 2]), torch.zeros(2), torch.ones(2), torch.zeros(2), torch.ones(2))
    if name == "LayerNorm":
        return _LNNet(2)
    if name == "RMSNorm":
        return _RMSNet(2)
    if name == "Conv1d":
        return _Conv1dNet(2)
    if name == "SDPA":
        return _SDPANet(2)
    raise ValueError(name)


# -- 1. VRAM leaks over long CUDA runs -----------------------------------------


@CUDA_ONLY
@pytest.mark.parametrize("mode", ["step", "step_chunked", "cg_kfac", "complex"])
def test_cuda_500_steps_no_vram_leak(mode):
    torch.manual_seed(0)
    if mode == "step":
        net = fl.mlp([2, 16, 16, 1]).cuda().double()
        opt = fl.LevenbergMarquardt(net, scaling="marquardt_decay")

        def run():
            x = torch.rand(64, 2, device="cuda", dtype=torch.float64)
            opt.step(lambda: fl.forward_laplacian(net, x).lap - 1.0)
    elif mode == "step_chunked":
        net = fl.mlp([2, 16, 16, 1]).cuda().double()
        opt = fl.LevenbergMarquardt(net)

        def run():
            x = torch.rand(129, 2, device="cuda", dtype=torch.float64)
            opt.step_chunked(lambda: (fl.forward_laplacian(net, xb).lap - 1.0 for xb in x.split(32)))
    elif mode == "cg_kfac":
        net = fl.mlp([2, 64, 64, 1]).cuda().float()
        opt = fl.LevenbergMarquardt(net, solver="cg", cg_precond="kfac", cg_kfac_refresh=5, cg_max_iters=8)

        def run():
            x = torch.rand(64, 2, device="cuda", dtype=torch.float32)
            opt.step(lambda: fl.forward_laplacian(net, x).lap - 1.0)
    else:
        net = fl.mlp([2, 16, 16, 2]).cuda().double()
        opt = fl.LevenbergMarquardt(net)

        def run():
            x = torch.rand(64, 2, device="cuda", dtype=torch.float64)

            def res():
                psi, dpsi, lap = fl.forward_laplacian(net, x, complex_output=True)
                return 1j * dpsi[..., 1] + 0.5 * lap - psi

            opt.step(res)

    gc.collect()
    torch.cuda.empty_cache()
    warmup_mem = None
    for i in range(500):
        run()
        if i == 50:
            warmup_mem = torch.cuda.memory_allocated()
    final_mem = torch.cuda.memory_allocated()
    assert warmup_mem is not None
    assert final_mem == warmup_mem, f"{mode}: leaked {final_mem - warmup_mem} bytes"
    assert _hook_count(net) == 0


@CUDA_ONLY
@pytest.mark.parametrize("chunked", [False, True])
def test_cuda_exception_does_not_retain_graph_in_tape(chunked, monkeypatch):
    net = fl.mlp([2, 64, 64, 1]).cuda().double()
    x = torch.randn(512, 2, device="cuda", dtype=torch.float64)
    opt = fl.LevenbergMarquardt(net)
    if chunked:
        opt.step_chunked(lambda: (fl.forward_laplacian(net, xb).lap - 1.0 for xb in x.split(256)))
    else:
        opt.step(lambda: fl.forward_laplacian(net, x).lap - 1.0)
    gc.collect()
    torch.cuda.empty_cache()
    before = torch.cuda.memory_allocated()
    tapes = []
    orig_enter = LinearTape.__enter__

    def track_enter(self):
        tapes.append(self)
        return orig_enter(self)

    monkeypatch.setattr(LinearTape, "__enter__", track_enter)
    caught = None
    try:

        def boom():
            fl.forward_laplacian(net, x)
            raise RuntimeError("boom after forward")

        def boom_chunks():
            for xb in x.split(256):
                fl.forward_laplacian(net, xb)
                raise RuntimeError("boom after forward")

        if chunked:
            opt.step_chunked(boom_chunks)
        else:
            opt.step(boom)
    except RuntimeError as err:
        caught = err
    held = torch.cuda.memory_allocated()
    assert caught is not None
    assert _hook_count(net) == 0
    assert tapes and tapes[-1]._records == []
    # Keeping the exception object alive must not pin the megabytes-large autograd graph in tape._records.
    assert held - before < 128 * 1024, f"retained {held - before} bytes while exception alive"


# -- 2. Coulomb singularity / NaN / Inf / 1e150 & rollback integrity ----------


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("bad", [math.nan, math.inf])
def test_unverified_step_one_nan_inf_keeps_auto_jacobian(device, bad):
    torch.manual_seed(0)
    net = fl.mlp([2, 8, 1]).to(device).double()
    x = torch.randn(8, 2, device=device, dtype=torch.float64)
    before = _snapshot_params(net)
    opt = fl.LevenbergMarquardt(net)
    with pytest.raises(FloatingPointError):
        opt.step(lambda: fl.forward_laplacian(net, x).lap * bad)
    assert opt.jacobian == "auto"
    assert not opt._verified
    assert _hook_count(net) == 0
    _assert_params_equal(before, net)
    # Clean step afterwards still uses layerwise Jacobian and converges.
    info = opt.step(lambda: fl.forward_laplacian(net, x).lap - 1.0)
    assert info.accepted and opt.jacobian == "auto" and opt._verified


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "mode", ["exact", "woodbury", "streamed", "chunked", "cg_kfac", "cg_nystrom", "chunked_cg"]
)
@pytest.mark.parametrize("scaling", ["identity", "marquardt", "marquardt_decay"])
@pytest.mark.parametrize("spike", ["nan", "inf", "add_1e150", "mul_1e155"])
def test_first_eval_singularity_preserves_state_and_recovers(device, mode, scaling, spike, monkeypatch):
    if mode == "streamed":
        monkeypatch.setattr(optim, "STREAM_BYTES", 0)
    torch.manual_seed(0)
    net = fl.mlp([2, 8, 8, 1]).to(device).double()
    x = torch.randn(16, 2, device=device, dtype=torch.float64)
    solver = (
        "cg"
        if mode in ("cg_kfac", "cg_nystrom", "chunked_cg")
        else ("woodbury" if mode in ("woodbury", "streamed") else "exact")
    )
    precond = "nystrom" if mode == "cg_nystrom" else "kfac"
    is_chunked = mode in ("chunked", "chunked_cg")
    opt = fl.LevenbergMarquardt(net, solver=solver, scaling=scaling, cg_precond=precond, cg_kfac_refresh=1)

    def clean():
        return fl.forward_laplacian(net, x).lap - torch.sin(x[:, :1])

    def clean_chunks():
        for xb in x.split(8):
            yield fl.forward_laplacian(net, xb).lap - torch.sin(xb[:, :1])

    run = opt.step_chunked if is_chunked else opt.step
    for _ in range(2):
        run(clean_chunks if is_chunked else clean)

    params_before = _snapshot_params(net)
    diag_before = None if opt._diag is None else opt._diag.clone()
    kfac_before, kfac_age = opt._kfac, None if opt._kfac is None else opt._kfac.age
    nys_before, nys_age = opt._nystrom, None if opt._nystrom is None else opt._nystrom.age
    damp_before = opt.damping
    loss_before = opt._objective(clean)

    def corrupt(xb):
        r = fl.forward_laplacian(net, xb).lap - torch.sin(xb[:, :1])
        if spike == "nan":
            return r * math.nan
        if spike == "inf":
            return r * math.inf
        if spike == "add_1e150":
            return r + 1e150
        return r * 1e155

    bad_fn = (lambda: (corrupt(xb) for xb in x.split(8))) if is_chunked else (lambda: corrupt(x))
    try:
        info = run(bad_fn)
        assert not info.accepted
    except FloatingPointError:
        assert opt.damping == damp_before

    _assert_params_equal(params_before, net)
    if diag_before is None:
        assert opt._diag is None
    else:
        assert opt._diag is not None and torch.equal(opt._diag, diag_before)
    assert opt._kfac is kfac_before
    if kfac_before is not None:
        assert kfac_before.age == kfac_age
    assert opt._nystrom is nys_before
    if nys_before is not None:
        assert nys_before.age == nys_age
    _assert_kfac_finite(opt._kfac)
    _assert_nystrom_finite(opt._nystrom)
    assert _hook_count(net) == 0

    rec = [run(clean_chunks if is_chunked else clean) for _ in range(3)]
    assert any(r.accepted for r in rec) and rec[-1].loss < loss_before


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("mode", ["exact", "woodbury", "chunked", "cg_kfac"])
@pytest.mark.parametrize("spike", ["nan", "inf", "1e150"])
def test_trial_eval_singularity_rolls_back_and_recovers(device, dtype, mode, spike):
    torch.manual_seed(0)
    net = fl.mlp([2, 8, 8, 1]).to(device=device, dtype=dtype)
    x = torch.randn(16, 2, device=device, dtype=dtype)
    solver = "cg" if mode == "cg_kfac" else ("woodbury" if mode == "woodbury" else "exact")
    is_chunked = mode == "chunked"
    opt = fl.LevenbergMarquardt(
        net, solver=solver, scaling="marquardt_decay", cg_precond="kfac", cg_kfac_refresh=1
    )

    def clean():
        return fl.forward_laplacian(net, x).lap - torch.sin(x[:, :1])

    def clean_chunks():
        for xb in x.split(8):
            yield fl.forward_laplacian(net, xb).lap - torch.sin(xb[:, :1])

    run = opt.step_chunked if is_chunked else opt.step
    run(clean_chunks if is_chunked else clean)

    params_before = _snapshot_params(net)
    diag_before = opt._diag.clone()
    kfac_before = opt._kfac
    damp_before = opt.damping
    loss_before = opt._objective(clean)
    calls = [0]
    val = (
        math.nan
        if spike == "nan"
        else (math.inf if spike == "inf" else (1e30 if dtype == torch.float32 else 1e150))
    )

    def hostile():
        calls[0] += 1
        r = clean()
        return r if calls[0] == 1 else r + val

    def hostile_chunks():
        calls[0] += 1
        for xb in x.split(8):
            r = fl.forward_laplacian(net, xb).lap - torch.sin(xb[:, :1])
            yield r if calls[0] == 1 else r + val

    info = run(hostile_chunks if is_chunked else hostile)
    assert not info.accepted
    assert opt.damping <= max(damp_before * 10.0, 1e2)
    _assert_params_equal(params_before, net)
    assert torch.equal(opt._diag, diag_before)
    assert opt._kfac is kfac_before
    _assert_kfac_finite(opt._kfac)
    assert _hook_count(net) == 0

    rec = [run(clean_chunks if is_chunked else clean) for _ in range(5)]
    assert any(r.accepted for r in rec) and rec[-1].loss < loss_before


@pytest.mark.parametrize("device", DEVICES)
def test_float32_kfac_overflow_is_handled_cleanly(device, monkeypatch):
    torch.manual_seed(0)
    net = fl.mlp([2, 8, 8, 1]).to(device=device, dtype=torch.float32)
    x = torch.randn(16, 2, device=device, dtype=torch.float32)
    opt = fl.LevenbergMarquardt(net, solver="cg", cg_precond="kfac", cg_kfac_refresh=1)
    clean = lambda: fl.forward_laplacian(net, x).lap - 1.0  # noqa: E731
    opt.step(clean)

    def huge_jacobian():
        lap = fl.forward_laplacian(net, x).lap
        return (lap - lap.detach()) * 1e20 + 1e-10

    # float64 promotion keeps K-FAC finite instead of raising LinAlgError from overflowed float32 grams.
    info = opt.step(huge_jacobian)
    assert math.isfinite(info.loss)
    _assert_kfac_finite(opt._kfac)

    kfac_before = opt._kfac
    age_before = kfac_before.age
    params_before = _snapshot_params(net)

    def fail_eigh(*args, **kwargs):
        raise torch.linalg.LinAlgError("forced failure")

    monkeypatch.setattr(torch.linalg, "eigh", fail_eigh)
    with pytest.raises(FloatingPointError):
        opt.step(clean)
    monkeypatch.undo()
    assert opt._kfac is kfac_before and opt._kfac.age == age_before
    _assert_kfac_finite(opt._kfac)
    _assert_params_equal(params_before, net)
    assert opt.step(clean).accepted


def test_damped_system_solve_huge_residual_avoids_square_overflow():
    torch.manual_seed(0)
    J = torch.randn(12, 6, dtype=torch.float64)
    r = torch.randn(12, dtype=torch.float64) * 1e155
    assert not math.isfinite(torch.dot(r, r).item())
    system = fl.DampedSystem(J, r, method="exact", mixed_precision=False)
    # Using -dot(2r + u, u) avoids forming r.dot(r) ~ 1e310 (inf) when u is smaller than r.
    out = system.solve(1e6)
    assert out is not None
    step, pred = out
    assert torch.isfinite(step).all() and math.isfinite(pred) and pred > 0


# -- 3. Exception cleanup in LinearTape & hooks -------------------------------


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "mode",
    [
        "step_first",
        "step_trial",
        "step_geodesic",
        "chunked_first",
        "chunked_second",
        "chunked_trial",
        "chunked_cg_recompute",
    ],
)
def test_exception_in_closure_removes_all_hooks_and_restores_state(device, mode, monkeypatch):
    if mode == "chunked_cg_recompute":
        monkeypatch.setattr(optim, "CHUNK_BYTES", 1)
    torch.manual_seed(0)
    net = fl.mlp([2, 8, 8, 1]).to(device).double()
    x = torch.randn(16, 2, device=device, dtype=torch.float64)
    solver = "cg" if mode == "chunked_cg_recompute" else "auto"
    geodesic = mode == "step_geodesic"
    opt = fl.LevenbergMarquardt(net, solver=solver, geodesic=geodesic, scaling="marquardt")

    def clean():
        return fl.forward_laplacian(net, x).lap - 1.0

    def clean_chunks():
        for xb in x.split(8):
            yield fl.forward_laplacian(net, xb).lap - 1.0

    is_chunked = mode.startswith("chunked")
    (opt.step_chunked if is_chunked else opt.step)(clean_chunks if is_chunked else clean)
    params_before = _snapshot_params(net)
    diag_before = opt._diag.clone()
    damp_before = opt.damping
    calls = [0]

    def boom_step():
        calls[0] += 1
        r = fl.forward_laplacian(net, x).lap - 1.0
        if (mode == "step_first" and calls[0] == 1) or (
            mode in ("step_trial", "step_geodesic") and calls[0] == 2
        ):
            raise RuntimeError("injected boom")
        return r

    def boom_chunks():
        calls[0] += 1
        for ci, xb in enumerate(x.split(8)):
            r = fl.forward_laplacian(net, xb).lap - 1.0
            if (
                (mode == "chunked_first" and calls[0] == 1 and ci == 0)
                or (mode == "chunked_second" and calls[0] == 2 and ci == 1)
                or (mode == "chunked_trial" and calls[0] == 3 and ci == 0)
                or (mode == "chunked_cg_recompute" and calls[0] == 3 and ci == 0)
            ):
                raise RuntimeError("injected boom")
            yield r

    with pytest.raises(RuntimeError, match="injected boom"):
        (opt.step_chunked if is_chunked else opt.step)(boom_chunks if is_chunked else boom_step)

    assert _hook_count(net) == 0
    _assert_params_equal(params_before, net)
    assert torch.equal(opt._diag, diag_before)
    assert opt.damping == damp_before
    # Both plain forward and a subsequent LM step must succeed with no lingering hooks.
    y = net(x)
    assert torch.isfinite(y).all() and _hook_count(net) == 0
    info = (opt.step_chunked if is_chunked else opt.step)(clean_chunks if is_chunked else clean)
    assert info.accepted and _hook_count(net) == 0


def test_balance_blocks_clears_tape_on_exception(monkeypatch):
    net = fl.mlp([2, 8, 1]).double()
    x = torch.randn(8, 2, dtype=torch.float64)
    seen = []
    orig_enter = LinearTape.__enter__

    def track_enter(self):
        seen.append(self)
        return orig_enter(self)

    monkeypatch.setattr(LinearTape, "__enter__", track_enter)
    monkeypatch.setattr(optim, "_block_traces", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("trace")))
    with pytest.raises(RuntimeError, match="trace"):
        fl.balance_blocks(net, lambda: [fl.forward_laplacian(net, x).lap])
    assert _hook_count(net) == 0
    assert seen and seen[-1]._records == []


# -- 4. Complex fields on all v0.4.0 paths ------------------------------------

COMPLEX_ARCHS = [
    "ModifiedMLP",
    "RWFLinear",
    "PairFeatures",
    "AffineModel",
    "LayerNorm",
    "RMSNorm",
    "Conv1d",
    "SDPA",
]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("arch", COMPLEX_ARCHS)
def test_complex_jacobian_and_laplacian_parity(device, dtype, arch):
    torch.manual_seed(0)
    m = _make_complex_module(arch).to(device=device, dtype=dtype)
    x = torch.randn(6, 2, device=device, dtype=dtype)
    params = [p for p in m.parameters() if p.requires_grad]

    def res():
        psi, dpsi, lap = fl.forward_laplacian(m, x, complex_output=True)
        return 1j * dpsi[..., 1] + 0.5 * lap - 0.3 * psi

    with LinearTape(m, params) as tape:
        block = res()
        J_lw = tape.jacobian([block])
        cache = tape.cotangents([block], dtype)
        r_vec = stack_residuals([block])
    assert _hook_count(m) == 0
    J_ag = autograd_jacobian(r_vec, params)
    tol = 1e-11 if dtype == torch.float64 else 1e-4
    assert _rel(J_lw, J_ag) < tol
    v = torch.randn(J_ag.shape[1], device=device, dtype=dtype)
    z = torch.randn(J_ag.shape[0], device=device, dtype=dtype)
    assert _rel(cache.jvp(v), J_ag @ v) < tol
    assert _rel(cache.vjp(z), J_ag.mT @ z) < tol

    if dtype == torch.float64:
        eps = 1e-5
        psi0, _, lap0 = fl.forward_laplacian(m, x, complex_output=True)
        lap_fd = torch.zeros_like(lap0)
        for d in range(2):
            e = torch.zeros_like(x)
            e[:, d] = eps
            lap_fd = lap_fd + (fl.as_complex(m(x + e)) - 2 * psi0 + fl.as_complex(m(x - e))) / (eps * eps)
        assert _rel(lap0, lap_fd) < 1e-4


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("arch", COMPLEX_ARCHS)
@pytest.mark.parametrize("mode", ["cg_kfac", "cg_nystrom", "cg_none", "chunked", "chunked_cg"])
def test_complex_residuals_optimiser_paths(device, dtype, arch, mode):
    torch.manual_seed(0)
    m = _make_complex_module(arch).to(device=device, dtype=dtype)
    x = torch.randn(10, 2, device=device, dtype=dtype)
    solver = "cg" if "cg" in mode else "exact"
    precond = "nystrom" if mode == "cg_nystrom" else ("none" if mode == "cg_none" else "kfac")
    opt = fl.LevenbergMarquardt(m, solver=solver, cg_precond=precond, jacobian="layerwise")

    def res(xx=x):
        psi, dpsi, lap = fl.forward_laplacian(m, xx, complex_output=True)
        return 1j * dpsi[..., 1] + 0.5 * lap - 0.3 * psi

    if mode.startswith("chunked"):
        info = opt.step_chunked(lambda: (res(xb) for xb in x.split(4)))
    else:
        info = opt.step(res)
    assert math.isfinite(info.loss) and info.loss <= info.previous_loss
    assert _hook_count(m) == 0


def test_complex_unsupported_ops_raise_clearly():
    x = torch.randn(4, 2, dtype=torch.float64)
    net = fl.mlp([2, 4, 2]).double()
    net4 = fl.mlp([2, 4, 4]).double()

    real_only = [
        ("LayerNorm", lambda z: nn.LayerNorm(1).double()(fl.as_complex(net(z)))),
        ("RMSNorm", lambda z: nn.RMSNorm(1).double()(fl.as_complex(net(z)))),
        ("BatchNorm", lambda z: nn.BatchNorm1d(1).double().eval()(fl.as_complex(net(z)))),
        ("mish", lambda z: F.mish(fl.as_complex(net(z)))),
        ("erf", lambda z: torch.erf(fl.as_complex(net(z)))),
        ("erfc", lambda z: torch.erfc(fl.as_complex(net(z)))),
        ("gelu", lambda z: F.gelu(fl.as_complex(net(z)))),
        ("gelu_tanh", lambda z: F.gelu(fl.as_complex(net(z)), approximate="tanh")),
        ("softplus", lambda z: F.softplus(fl.as_complex(net(z)))),
        ("softmax", lambda z: torch.softmax(fl.as_complex(net4(z)), dim=-1)),
        ("log_softmax", lambda z: F.log_softmax(fl.as_complex(net4(z)), dim=-1)),
        ("logsumexp", lambda z: torch.logsumexp(fl.as_complex(net4(z)), dim=-1)),
        (
            "SDPA",
            lambda z: F.scaled_dot_product_attention(
                fl.as_complex(net4(z)).unsqueeze(1),
                fl.as_complex(net4(z)).unsqueeze(1),
                fl.as_complex(net4(z)).unsqueeze(1),
            ),
        ),
    ]
    for _name, fn in real_only:
        with pytest.raises(NotImplementedError, match="real"):
            fl.forward_laplacian(fn, x)

    with pytest.raises(ValueError, match="already complex"):
        fl.forward_laplacian(lambda z: fl.as_complex(fl.as_complex(net(z))), x)

    with pytest.raises(ValueError, match="scalar"):
        stack_residuals([fl.forward_laplacian(net, x, complex_output=True).lap.sum()])

    lin_c = nn.Linear(2, 2, dtype=torch.complex128)
    with pytest.raises(ValueError, match="real"):
        fl.LevenbergMarquardt(lin_c)
    with pytest.raises(ValueError, match="real"):
        LinearTape(lin_c, list(lin_c.parameters()))
    with pytest.raises(ValueError, match="real"):
        fl.balance_blocks(lin_c, lambda: lin_c(x.to(torch.complex128)))
    with pytest.raises(NotImplementedError, match="real"):
        fl.forward_laplacian(lambda z: F.linear(z, torch.randn(2, 2, dtype=torch.complex128)), x)
    with pytest.raises(NotImplementedError, match="real"):
        fl.forward_laplacian(
            lambda z: F.conv1d(z.unsqueeze(1), torch.randn(1, 1, 2, dtype=torch.complex128)), x
        )

    yc = torch.randn(4, 1, dtype=torch.complex128)
    with pytest.raises(ValueError, match="real"):
        fl.AffineModel.from_data(net, x, yc)
    with pytest.raises(ValueError, match="real"):
        fl.AffineModel.from_data(net, x.to(torch.complex128), torch.randn(4, 1, dtype=torch.float64))
    with pytest.raises(ValueError, match="real"):
        fl.AffineModel(
            net, torch.zeros(2), torch.ones(2), torch.zeros(1, dtype=torch.complex128), torch.ones(1)
        )


# -- 5. Edge cases & silent-error guards --------------------------------------


@pytest.mark.parametrize("device", DEVICES)
def test_single_point_batch_across_ops_and_solvers(device):
    torch.manual_seed(0)
    x1 = torch.randn(1, 2, device=device, dtype=torch.float64)
    A = torch.eye(2, device=device, dtype=torch.float64)
    models = [
        fl.mlp([2, 8, 1]).to(device).double(),
        fl.ModifiedMLP([2, 8, 8, 1]).to(device).double(),
        nn.Sequential(fl.RWFLinear(2, 8), nn.Tanh(), fl.RWFLinear(8, 1)).to(device).double(),
        _LNNet(1).to(device).double(),
        _RMSNet(1).to(device).double(),
        _Conv1dNet(1).to(device).double(),
        fl.AffineModel.from_data(
            fl.mlp([2, 8, 1]).to(device).double(), x1, torch.ones(1, 1, device=device, dtype=torch.float64)
        ),
    ]
    for m in models:
        d_lap = fl.forward_laplacian(m, x1)
        d_op = fl.forward_operator(m, x1, A=A)
        assert d_lap.value.shape == (1, 1) and torch.isfinite(d_lap.lap).all()
        assert d_op.value.shape == (1, 1) and torch.isfinite(d_op.lap).all()
        for solver in ("exact", "woodbury", "cg"):
            precond = "nystrom" if solver == "cg" and isinstance(m, _LNNet) else "kfac"
            opt = fl.LevenbergMarquardt(m, solver=solver, cg_precond=precond, jacobian="layerwise")
            info = opt.step(lambda m=m: fl.forward_laplacian(m, x1).lap - 1.0)
            assert math.isfinite(info.loss)
        opt_ch = fl.LevenbergMarquardt(m, solver="exact", jacobian="layerwise")
        assert math.isfinite(opt_ch.step_chunked(lambda m=m: [fl.forward_laplacian(m, x1).lap - 1.0]).loss)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("solver", ["exact", "cg"])
def test_uneven_chunks_with_last_chunk_size_one(device, solver):
    torch.manual_seed(0)
    x = torch.randn(65, 2, device=device, dtype=torch.float64)
    net_a = fl.mlp([2, 8, 8, 1]).to(device).double()
    net_b = fl.mlp([2, 8, 8, 1]).to(device).double()
    net_b.load_state_dict(net_a.state_dict())
    oa = fl.LevenbergMarquardt(net_a, solver=solver, cg_precond="kfac")
    ob = fl.LevenbergMarquardt(net_b, solver=solver, cg_precond="kfac")
    ia = oa.step(lambda: fl.forward_laplacian(net_a, x).lap - 1.0)
    ib = ob.step_chunked(lambda: (fl.forward_laplacian(net_b, xb).lap - 1.0 for xb in x.split(16)))
    assert ia.accepted and ib.accepted
    diff = max(
        (a - b).abs().max().item() for a, b in zip(net_a.parameters(), net_b.parameters(), strict=True)
    )
    assert diff < 1e-11


@CUDA_ONLY
def test_cuda_ozaki_gram_with_tail_chunk_size_one():
    torch.manual_seed(0)
    # P = 1185 => 1024 * 1185^2 = 1.44e9 >= 1e9 triggers Ozaki on chunks 0 and 1, direct on chunk of size 1.
    net_a = fl.mlp([2, 32, 32, 1]).cuda().double()
    net_b = fl.mlp([2, 32, 32, 1]).cuda().double()
    net_b.load_state_dict(net_a.state_dict())
    x = torch.randn(2049, 2, device="cuda", dtype=torch.float64)
    oa = fl.LevenbergMarquardt(net_a, solver="exact")
    ob = fl.LevenbergMarquardt(net_b, solver="exact")
    ia = oa.step(lambda: fl.forward_laplacian(net_a, x).lap - 1.0)
    ib = ob.step_chunked(lambda: (fl.forward_laplacian(net_b, xb).lap - 1.0 for xb in x.split(1024)))
    assert ia.accepted and ib.accepted
    diff = max(
        (a - b).abs().max().item() for a, b in zip(net_a.parameters(), net_b.parameters(), strict=True)
    )
    assert diff < 1e-11


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "kind",
    [
        "linear_no_w",
        "linear_no_b",
        "rwf_no_V",
        "rwf_no_s",
        "ln_no_w",
        "ln_no_b",
        "rms_no_w",
        "conv_no_w",
        "conv_no_b",
        "gconv_no_w",
    ],
)
def test_partially_frozen_layers_parity_and_solvers(device, kind):
    torch.manual_seed(0)
    x = torch.randn(6, 2, device=device, dtype=torch.float64)
    if kind.startswith("linear"):
        m = nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 1))
        (m[0].weight if kind.endswith("no_w") else m[0].bias).requires_grad_(False)
    elif kind.startswith("rwf"):
        m = nn.Sequential(fl.RWFLinear(2, 8), nn.Tanh(), fl.RWFLinear(8, 1))
        (m[0].V if kind.endswith("no_V") else m[0].s).requires_grad_(False)
    elif kind.startswith("ln"):
        m = _LNNet(1)
        (m.net[1].weight if kind.endswith("no_w") else m.net[1].bias).requires_grad_(False)
    elif kind.startswith("rms"):
        m = _RMSNet(1)
        m.net[1].weight.requires_grad_(False)
    elif kind.startswith("gconv"):
        m = _Conv1dNet(1, groups=2)
        m.conv.weight.requires_grad_(False)
    else:
        m = _Conv1dNet(1)
        (m.conv.weight if kind.endswith("no_w") else m.conv.bias).requires_grad_(False)
    m = m.to(device).double()
    params = [p for p in m.parameters() if p.requires_grad]

    with LinearTape(m, params) as tape:
        block = fl.forward_laplacian(m, x).lap - 1.0
        J_lw = tape.jacobian([block])
        r_vec = stack_residuals([block])
    J_ag = autograd_jacobian(r_vec, params)
    assert _rel(J_lw, J_ag) < 1e-11

    for solver in ("exact", "woodbury", "cg"):
        opt = fl.LevenbergMarquardt(m, solver=solver, cg_precond="kfac", jacobian="layerwise")
        info = opt.step(lambda: fl.forward_laplacian(m, x).lap - 1.0)
        assert math.isfinite(info.loss)


@pytest.mark.parametrize("device", DEVICES)
def test_cg_kfac_solve_dtype_float32_with_layernorm_stays_float32(device):
    torch.manual_seed(0)
    m = _LNNet(1).to(device).float()
    x = torch.randn(16, 2, device=device, dtype=torch.float32)
    opt = fl.LevenbergMarquardt(m, solver="cg", cg_precond="kfac", solve_dtype=torch.float32)
    info = opt.step(lambda: fl.forward_laplacian(m, x).lap - 1.0)
    assert info.accepted and all(p.dtype == torch.float32 for p in m.parameters())
    v = torch.randn(opt.num_params, device=device, dtype=torch.float32)
    assert opt._kfac.inverse(1e-2, None, 0.01)(v).dtype == torch.float32


def test_mixed_parameter_dtypes_and_unsupported_ops():
    torch.manual_seed(0)

    class Mixed(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = nn.Sequential(nn.Linear(2, 6), nn.Tanh(), nn.Linear(6, 1)).float()
            self.b = nn.Sequential(nn.Linear(2, 6), nn.Tanh(), nn.Linear(6, 1)).double()

    m = Mixed()
    x = torch.randn(8, 2, dtype=torch.float32)

    def forward():
        return [
            fl.forward_laplacian(m.a, x).lap - 1.0,
            fl.forward_laplacian(m.b, x.double()).lap - 1.0,
        ]

    opt = fl.LevenbergMarquardt(m)
    info = opt.step(forward)
    assert math.isfinite(info.loss)
    assert m.a[0].weight.dtype == torch.float32 and m.b[0].weight.dtype == torch.float64

    bn = nn.BatchNorm1d(2).double().train()
    for bad_fn in (torch.abs, F.relu, bn):
        with pytest.raises(NotImplementedError):
            fl.forward_laplacian(bad_fn, x.double())
