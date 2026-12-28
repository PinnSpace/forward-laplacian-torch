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
from fltorch.jacobian import LinearTape, StructureError, autograd_jacobian, check_jacobian, stack_residuals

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


# -- 6. Regressions: propagation rules ----------------------------------------


def _hessian_laplacian(f, x):
    """Laplacian of every output of ``f`` by nested autograd."""
    H = torch.func.vmap(torch.func.hessian(lambda y: f(y[None])[0]))(x)
    return H.diagonal(dim1=-2, dim2=-1).sum(-1)


def test_jets_of_different_ndim_do_not_add():
    x = torch.randn(3, 3)
    for op in (lambda y: y + y[:, 0], lambda y: y - y[:, 0], lambda y: y[:, 0] + y):
        with pytest.raises(ValueError, match="cannot add jets"):
            fl.forward_laplacian(op, x)


@pytest.mark.parametrize("beta, threshold", [(1, 20), (1, 0.5), (3.0, 1.0), (0.1, 20)])
def test_softplus_threshold_matches_pytorch(beta, threshold, device):
    x = torch.linspace(-3, 3, 12, device=device)[:, None].requires_grad_(True)
    f = lambda y: F.softplus(y, beta, threshold)  # noqa: E731
    out = fl.forward_laplacian(f, x)
    d1 = torch.autograd.grad(f(x).sum(), x, create_graph=True)[0]
    d2 = torch.autograd.grad(d1.sum(), x, create_graph=True)[0]
    d3 = torch.autograd.grad(d2.sum(), x)[0]
    for a, b in (
        (out.value, f(x)),
        (out.grad[..., 0], d1),
        (out.lap, d2),
        (torch.autograd.grad(out.lap.sum(), x)[0], d3),
    ):
        torch.testing.assert_close(a, b, atol=1e-14, rtol=1e-14)


@pytest.mark.parametrize("fn", [F.silu, F.mish])
def test_inplace_activation_changes_the_jet(fn):
    net, x = nn.Linear(2, 3), torch.randn(5, 2)

    def inplace(y):
        h = net(y)
        fn(h, inplace=True)
        return h

    a, b = fl.forward_laplacian(inplace, x), fl.forward_laplacian(lambda y: fn(net(y)), x)
    assert torch.equal(a.value, b.value) and torch.equal(a.lap, b.lap)
    model = nn.Sequential(nn.Linear(2, 4), nn.SiLU(inplace=True), nn.Linear(4, 1))
    params = list(model.parameters())
    with LinearTape(model, params) as tape:
        r = fl.forward_laplacian(model, x).lap
        J = tape.jacobian([r])
    assert _rel(J, autograd_jacobian(stack_residuals([r]), params)) < 1e-11


def test_comparing_a_jet_raises():
    x = torch.randn(3, 2)
    for op in (lambda y: y == 0, lambda y: y != 0, lambda y: y == y, lambda y: torch.ones(2) == y):
        with pytest.raises(NotImplementedError):
            fl.forward_laplacian(op, x)


def test_subtracting_unsigned_integers():
    x, c = torch.randn(3, 2), torch.tensor([1, 200], dtype=torch.uint8)
    for op in (
        lambda y: y - c,
        lambda y: torch.sub(y, c, alpha=2),
        lambda y: torch.add(y, c, alpha=2),
        lambda y: c - y,
        lambda y: torch.sub(c, y, alpha=2),
    ):
        torch.testing.assert_close(fl.forward_laplacian(op, x).value, op(x))


def test_operator_rejects_complex_coefficients():
    x, I = torch.randn(3, 2), torch.eye(2)  # noqa: E741
    for bad in ({"A": I + 0j}, {"sigma": I + 0j}, {"A": I, "drift": torch.ones(2) + 0j}):
        with pytest.raises(ValueError, match="real coefficients"):
            fl.forward_operator(torch.sin, x, **bad)


def test_division_keeps_the_precision_of_the_jet():
    x, c = torch.randn(3, 2), torch.tensor([3.0, 7.0], dtype=torch.float32)
    out = fl.forward_laplacian(lambda y: y**2 / c, x)
    assert torch.equal(out.value, x**2 / c) and _rel(out.lap, (2 / c.double()).expand(3, 2)) < 1e-15
    with pytest.raises(ValueError, match="more axes"):
        fl.forward_laplacian(lambda y: y / torch.ones(5, 3, 2), x)


def test_large_elementwise_backward_under_batched_grads(device):
    x = torch.randn(3000, 60, device=device, requires_grad=True)  # large enough to go in chunks on a CPU
    lap = fl.forward_laplacian(torch.tanh, x[:, :16]).lap[:, :2]
    seeds = torch.randn(2, *lap.shape, device=device)
    batched = torch.autograd.grad(lap, x, seeds, retain_graph=True, is_grads_batched=True)[0]
    for g, v in zip(batched, seeds, strict=True):
        assert _rel(g, torch.autograd.grad(lap, x, v, retain_graph=True)[0]) < 1e-13


def test_vmap_over_coefficients_and_biases(device):
    net = fl.mlp([2, 6, 1]).to(device)
    x, eye = torch.randn(4, 2, device=device), torch.eye(2, device=device)
    coefficients = {
        "A": torch.randn(3, 2, 2, device=device),
        "diagonal": torch.randn(3, 2, device=device),
        "sigma": torch.randn(3, 2, 2, device=device),
    }
    for name, batch in coefficients.items():
        key = "sigma" if name == "sigma" else "A"

        def lap(c, y, key=key):
            return fl.forward_operator(net, y, **{key: c}).lap

        def grads(c, y, lap=lap):
            return torch.func.grad(lambda z: lap(c, z).sum())(y)

        for f in (lap, grads):
            expected = torch.stack([f(c, x) for c in batch])
            assert _rel(torch.func.vmap(f, (0, None))(batch, x), expected) < 1e-12
            # Nested, with the points on another level.
            points = torch.func.vmap(lambda c, y, f=f: f(c, y[None])[0], (None, 0))
            assert _rel(torch.func.vmap(points, (0, None))(batch, x), expected) < 1e-12
    weight, biases = torch.randn(3, 2, device=device), torch.randn(5, 3, device=device)

    def shifted(b):
        return fl.forward_operator(lambda y: torch.tanh(F.linear(y, weight, b)), x, A=eye).lap

    expected = torch.stack([shifted(b) for b in biases])
    assert _rel(torch.func.vmap(shifted)(biases), expected) < 1e-12


def test_logsumexp_over_several_axes_is_translation_invariant():
    x = torch.randn(3, 2)

    def f(shift):
        return lambda y: torch.logsumexp(torch.stack([torch.sin(y), y * y], -1) + shift, (1, 2), keepdim=True)

    a, b = fl.forward_laplacian(f(0.0), x), fl.forward_laplacian(f(2.0**40), x)
    assert _rel(b.lap, a.lap) < 1e-3  # the logits themselves are rounded to 2^-12
    p = fl.laplacian._safe_softmax(torch.zeros(1, 2, 2) + 1e15, (-2, -1))[0]
    assert torch.equal(p, torch.full_like(p, 0.25))


def test_symmetric_part_of_a_huge_matrix():
    A = torch.eye(2) * 1e308
    lap = fl.forward_operator(lambda y: y**2 * 1e-3, torch.randn(3, 2), A=A).lap
    torch.testing.assert_close(lap, torch.full((3, 2), 1e305))


@pytest.mark.parametrize("dtype, top", [(torch.float64, 1e155), (torch.float32, 1e30)])
@pytest.mark.parametrize("approximate", ["none", "tanh"])
def test_gelu_far_out(approximate, dtype, top, device):
    x = torch.tensor([[top], [-top], [50.0], [-50.0]], dtype=dtype, device=device, requires_grad=True)
    out = fl.forward_laplacian(lambda y: F.gelu(y, approximate=approximate), x)
    positive = (x > 0).to(dtype)
    assert torch.equal(out.value, x * positive) and torch.equal(out.grad[..., 0], positive)
    assert out.lap.abs().max() == 0 and torch.autograd.grad(out.lap.sum(), x)[0].abs().max() == 0


@pytest.mark.parametrize("per_point", [False, True])
@pytest.mark.parametrize("grad", [False, True])
def test_sigma_without_columns(per_point, grad, device):
    net, x = fl.mlp([2, 4, 1]).to(device), torch.randn(5, 2, device=device)
    sigma, b = torch.zeros((5, 2, 0) if per_point else (2, 0), device=device), torch.ones(2, device=device)
    out = fl.forward_operator(net, x, sigma=sigma, drift=b, grad=grad)
    assert _rel(out.lap, fl.forward_laplacian(net, x).grad.sum(-1)) < 1e-13


def test_as_complex_and_linear_do_not_mix_points():
    x = torch.randn(4, 4)
    with pytest.raises(ValueError, match="feature axis"):
        fl.forward_laplacian(lambda y: fl.as_complex(y[:, 0]), x)
    with pytest.raises(NotImplementedError, match="feature axis"):
        fl.forward_laplacian(lambda y: F.linear(y[:, 0], torch.ones(2, 4)), x)


@pytest.mark.parametrize("which", ["forward", "model_forward", "hook"])
def test_first_layer_is_called_if_changed(which):
    net, x = fl.mlp([2, 4, 1]), torch.randn(3, 2)
    plain, first = fl.forward_laplacian(net, x).lap, net[0]
    if which == "hook":
        handle = nn.modules.module.register_module_forward_hook(
            lambda m, args, out: out * 2 if m is first else None
        )
        try:
            out = fl.forward_laplacian(net, x).lap
        finally:
            handle.remove()
    else:
        target = first if which == "forward" else net
        original = target.forward
        target.forward = lambda y: original(y) * 2
        out = fl.forward_laplacian(net, x).lap
    expected = (
        2 * plain
        if which == "model_forward"
        else fl.forward_laplacian(lambda y: net[2](net[1](F.linear(y, first.weight, first.bias) * 2)), x).lap
    )
    assert _rel(out, expected) < 1e-13


def test_einsum_sublists_and_joining_along_other_axes(device):
    x = torch.randn(4, 3, device=device)
    with pytest.raises(NotImplementedError, match="string equation"):
        fl.forward_laplacian(lambda y: torch.einsum(y, [0, 1], y, [0, 1], [0, 1]), x)

    def tokens(y):
        return torch.sin(y)[:, :, None] * y[:, None, :]

    for f in (
        lambda y: torch.cat([tokens(y), y[:, None, :] ** 2], 1),
        lambda y: torch.cat([tokens(y), tokens(y) ** 2], -2),
        lambda y: torch.stack([torch.sin(y), y**2], 1),
        lambda y: torch.stack([torch.sin(y), y**2], -1),
    ):
        assert _rel(fl.forward_laplacian(f, x).lap, _hessian_laplacian(f, x)) < 1e-12
    for f in (lambda y: torch.cat([y, y], 0), lambda y: torch.stack([y, y], -3)):
        with pytest.raises(NotImplementedError, match="points"):
            fl.forward_laplacian(f, x)


# -- 7. Regressions: feature modules ------------------------------------------


def test_feature_constants_own_their_memory():
    lower, upper = torch.zeros(2), torch.ones(2)
    a, b = (fl.BoxEnvelope(nn.Identity(), lower, upper) for _ in range(2))
    a.load_state_dict({"lower": lower - 1, "upper": upper + 1})
    assert torch.equal(lower, torch.zeros(2)) and torch.equal(b.upper, torch.ones(2))
    assert torch.equal(b._exact["lower"], torch.zeros(2).double())
    b.double().load_state_dict({"lower": lower - 1, "upper": upper + 1})
    assert torch.equal(b._exact["upper"], torch.ones(2).double())
    lower += 5
    assert torch.equal(a._exact["lower"], torch.zeros(2).double())
    model = fl.AffineModel.from_data(nn.Identity(), torch.randn(9, 2), torch.randn(9, 2))
    before = model._exact["x_mean"].clone()
    model.load_state_dict({k: v + 1 for k, v in model.state_dict().items()})
    assert torch.equal(model._exact["x_mean"], before)
    torch.set_default_dtype(torch.float32)
    assert fl.BoxEnvelope(nn.Identity(), [0.1], [0.7]).double().lower.item() == 0.1


def test_affine_model_from_integers():
    x, y = torch.tensor([[1], [2], [4]]), torch.tensor([[0], [1], [1]])
    model = fl.AffineModel.from_data(nn.Identity(), x, y)
    torch.testing.assert_close(model.x_mean, x.double().mean(0))
    torch.testing.assert_close(model.y_scale, y.double().std(0))


def test_coordinates_of_feature_modules_are_checked():
    x = torch.rand(4, 3)
    box = fl.BoxEnvelope(nn.Identity(), [0.0], [1.0], dims=[-1])
    same = fl.BoxEnvelope(nn.Identity(), [0.0], [1.0], dims=[2])
    assert torch.equal(box(x), same(x)) and box(x).shape == x.shape
    assert torch.equal(fl.forward_laplacian(box, x).lap, fl.forward_laplacian(same, x).lap)
    bad = fl.BoxEnvelope(nn.Identity(), [0.0], [1.0], dims=[3])
    for f in (bad, lambda y: fl.forward_laplacian(bad, y)):
        with pytest.raises(IndexError):
            f(x)
    for time_dim in (3, -4):
        with pytest.raises(IndexError, match="time_dim"):
            fl.FourierTimeEmbedding(3, 1.0, 2, time_dim=time_dim)
    layer = fl.BoundaryLayerFeatures(0.0, 1.0, eps=0.1)
    assert layer.out_features is None and layer(x).shape == (4, 9)
    assert fl.BoundaryLayerFeatures([0.0] * 3, [1.0] * 3, eps=0.1).out_features == 9


# -- 8. Regressions: layerwise Jacobians --------------------------------------


def _taped(model, closure, dtype=torch.float64):
    """Dense and cached layerwise Jacobian, and the one of autograd."""
    params = [p for p in model.parameters() if p.requires_grad]
    with LinearTape(model, params) as tape:
        blocks = closure()
        J, cache = tape.jacobian(blocks), tape.cotangents(blocks, dtype)
    return J, cache, autograd_jacobian(stack_residuals(blocks), params)


def _dense(cache):
    return torch.stack([cache.jvp(e) for e in torch.eye(cache.num_params, device=cache.device)], 1)


def test_tape_owns_the_inputs_of_a_reused_buffer(device):
    net, buffer = nn.Linear(2, 1).to(device), torch.empty(4, 2, device=device)
    params, points = list(net.parameters()), torch.randn(3, 4, 2, device=device)
    caches = []
    for x in points:
        buffer.copy_(x)
        with LinearTape(net, params) as tape:
            caches.append(tape.cotangents([net(buffer)], torch.float64))
    for x, cache in zip(points, caches, strict=True):
        assert _rel(_dense(cache), torch.cat([x, torch.ones_like(x[:, :1])], 1)) < 1e-14
    with LinearTape(net, params) as tape:
        buffer.copy_(points[0])
        r = net(buffer)
        buffer.zero_()
        assert _rel(tape.jacobian([r])[:, :2], points[0]) < 1e-14

    def chunks():
        for x in points:
            yield net(buffer.copy_(x)) - x.sum(1, keepdim=True)

    opt = fl.LevenbergMarquardt(net, solver="cg", cg_precond="none", tolerance=1e-10, damping=1e-10)
    assert opt.step_chunked(chunks).loss < 1e-12


def test_row_squares_without_cancellation(device):
    net = nn.Linear(2, 3, bias=False).to(device)
    x = torch.randn(5, 1, 2, device=device)
    pair = torch.cat([x, x * (1 + 1e-9)], 1)

    def closure():
        y = net(pair)
        return [(y[:, 0] - y[:, 1]).sum(-1), net(pair).sum((1, 2))]

    _, cache, J = _taped(net, closure)
    exact = J.square().sum(1)
    assert ((cache.row_squares() - exact).abs() / exact).max() < 1e-6
    weights = fl.balance_blocks(net, closure, clip=(1e-30, 1e30), eps=0.0)
    traces = [e.sum().item() / 5 for e in exact.split(5)]
    assert weights[0] / weights[1] == pytest.approx(traces[1] / traces[0], rel=1e-5)


@pytest.mark.filterwarnings("ignore::FutureWarning")
@pytest.mark.parametrize("kind", ["weight_norm", "old_weight_norm", "spectral_norm", "attribute"])
def test_parameters_a_layer_does_not_use_directly(kind, device):
    net = fl.mlp([2, 4, 1]).to(device)
    if kind == "weight_norm":
        nn.utils.parametrizations.weight_norm(net[0])
    elif kind == "old_weight_norm":
        nn.utils.weight_norm(net[0])
    elif kind == "spectral_norm":
        nn.utils.parametrizations.spectral_norm(net[0])
        net.eval()
    else:
        net[0].p = nn.Parameter(torch.ones((), device=device))
    x = torch.randn(6, 2, device=device)
    factor = net[0].p if kind == "attribute" else 1.0
    J, cache, exact = _taped(net, lambda: [torch.sin(net(x) * factor)])
    assert _rel(J, exact) < 1e-11 and _rel(_dense(cache), exact) < 1e-11


def test_layer_output_modified_in_place_is_noticed():
    net, x = nn.Linear(2, 3), torch.randn(4, 2)

    def closure():
        return [net(x).mul_(2)]

    with pytest.raises(StructureError, match="in place"):
        _taped(net, closure)
    opt = fl.LevenbergMarquardt(net)
    with pytest.warns(UserWarning, match="in place"):
        assert opt.step(lambda: net(x).mul_(2) - 1).accepted


def test_blocks_of_different_precision():
    net = fl.mlp([2, 4, 1])
    net.c = nn.Parameter(torch.tensor(1 / 3))
    x = torch.randn(5, 2)

    def closure():
        return [(net(x) * net.c).float(), net(x) * net.c]

    J, cache, exact = _taped(net, closure)
    assert J.dtype == torch.float64 and _rel(J[5:], exact[5:]) < 1e-14
    assert _rel(_dense(cache)[5:], exact[5:]) < 1e-14
    with LinearTape(net, list(net.parameters())) as tape:
        operator = tape.operator(closure())
    v = torch.randn(operator.num_params)
    assert _rel(operator.jvp(v)[5:], exact[5:] @ v) < 1e-14


def test_complex_block_at_an_odd_offset(device):
    net, x = fl.mlp([2, 4, 2]).to(device), torch.randn(3, 2, device=device)

    def closure():
        return [net(x)[:, 0], fl.as_complex(net(x))]

    J, cache, exact = _taped(net, closure)
    assert _rel(J, exact) < 1e-11 and _rel(_dense(cache), exact) < 1e-11
    r = stack_residuals(closure())
    r.square().sum().backward()  # used to fail in view_as_real
    assert _rel(net[2].bias.grad, 2 * exact[:, -2:].mT @ r) < 1e-11


def test_layer_called_without_a_graph():
    net, x = fl.mlp([2, 4, 1]), torch.randn(5, 2)

    def closure():
        with torch.no_grad():
            target = net(x + 0.1)
        return [net(x) - target]

    J, _, exact = _taped(net, closure)
    assert _rel(J, exact) < 1e-12


def test_checkpointed_layers(device):
    from torch.utils.checkpoint import checkpoint

    net, x = fl.mlp([2, 6, 2]).to(device), torch.randn(5, 2, device=device)
    J, cache, exact = _taped(net, lambda: [checkpoint(net, x, use_reentrant=False)])
    assert _rel(J, exact) < 1e-12 and _rel(_dense(cache), exact) < 1e-12
    opt = fl.LevenbergMarquardt(net, jacobian="layerwise")
    assert opt.step(lambda: checkpoint(net, x, use_reentrant=False) - 1).accepted


def test_extra_parameter_with_zero_gradient():
    net, x = fl.mlp([2, 4, 1]), torch.randn(5, 2)
    net.c = nn.Parameter(torch.tensor(1.7))
    J, cache, exact = _taped(net, lambda: [net[2](net[1](net[0](x))) * torch.round(net.c)])
    assert _rel(J, exact) < 1e-12 and _rel(_dense(cache), exact) < 1e-12


class _NoVmap(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return 2 * x

    @staticmethod
    def backward(ctx, g):
        if torch._C._dispatch_keys(g).has("Batched"):
            raise RuntimeError("no batching rule")
        return 2 * g


def test_autograd_jacobian_without_vmap_or_graph():
    p, x = nn.Parameter(torch.randn(3)), torch.randn(4, 3)
    unused = nn.Parameter(torch.ones(2))
    J = autograd_jacobian(_NoVmap.apply(x @ p), [p, unused])
    assert _rel(J[:, :3], 2 * x) < 1e-15 and J[:, 3:].abs().max() == 0
    assert torch.equal(autograd_jacobian(torch.ones(4), [p, unused]), torch.zeros(4, 5))


def test_nested_use_of_a_tape_and_keyword_calls():
    net, x = nn.Linear(2, 1), torch.randn(3, 2)
    tape = LinearTape(net, list(net.parameters()))
    with tape:
        with pytest.raises(RuntimeError, match="already active"), tape:
            pass
    assert _hook_count(net) == 0
    model = nn.Sequential(net, nn.LayerNorm(1), fl.RWFLinear(1, 1))
    J, _, exact = _taped(model, lambda: [model[2](x=model[1](input=net(input=x)) + net(input=x))])
    assert _rel(J, exact) < 1e-12


def test_jacobian_under_bfloat16_autocast():
    net, x = fl.mlp([2, 4, 1]).float(), torch.randn(5, 2, dtype=torch.float32)

    def closure():
        with torch.autocast("cpu", dtype=torch.bfloat16):
            return [net(x)]

    J, _, exact = _taped(net, closure)
    assert _rel(J.double(), exact.double()) < 2e-2


def test_blocks_without_rows_and_extreme_scales():
    net, x = fl.mlp([2, 4, 1]), torch.randn(5, 2)
    params = list(net.parameters())
    empty = torch.zeros(0, 2)
    J, cache, exact = _taped(net, lambda: [net(empty), net(x), fl.as_complex(net(empty).expand(0, 2))])
    assert J.shape == (5, 17) and _rel(J, exact) < 1e-12 and _rel(_dense(cache), exact) < 1e-12
    with LinearTape(net, params) as tape:
        none = tape.operator([net(empty)])
        with pytest.raises(ValueError, match="scalar"):
            tape.factor_size([net(x).sum()])
    assert none.column_squares().abs().max() == 0 and none.vjp(torch.zeros(0)).abs().max() == 0

    net.c = nn.Parameter(torch.ones(3))
    with LinearTape(net, list(net.parameters())) as tape:
        blocks = [net(x) * net.c.sum()]
        size = tape.factor_size(blocks)
        cache = tape.cotangents(blocks, torch.float64)
    assert cache.num_bytes // 8 <= size

    p = nn.Parameter(torch.randn(3))
    A = torch.randn(4, 3) * 1e160
    assert check_jacobian(A, A @ p, [p]) < 1e-13
    assert check_jacobian(2 * A, A @ p, [p]) == pytest.approx(1.0)
    assert check_jacobian(0 * A, 0 * A @ p, [p]) == 0.0
    p = nn.Parameter(p.detach().float())
    wrong = check_jacobian(torch.ones(4, 3, dtype=torch.float32), 0 * p.sum() * torch.ones(4), [p])
    assert 1 < wrong < math.inf  # so that it counts as a wrong structure, not as an overflow


# -- 9. Regressions: optimiser -------------------------------------------------


def test_geodesic_step_stays_in_the_trust_region(monkeypatch):
    torch.manual_seed(3)
    lengths = []
    for seed in range(6):
        torch.manual_seed(seed)
        net, x = fl.mlp([1, 8, 1]), torch.rand(20, 1)
        opt = fl.LevenbergMarquardt(
            net, solver="cg", geodesic=True, geodesic_alpha=10.0, trust_radius=0.05, damping=1e-6
        )
        for _ in range(4):
            before = _snapshot_params(net)
            opt.step(lambda net=net, x=x: net(x) - torch.sin(5 * x))
            change = [a - b for a, b in zip(net.parameters(), before, strict=True)]
            lengths.append(torch.cat([c.reshape(-1) for c in change]).norm().item())
    assert 0.04 < max(lengths) <= 0.05 * (1 + 1e-9)


@pytest.mark.parametrize("loss", ["huber", "cauchy", "charbonnier"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64])
def test_robust_weights_of_huge_residuals(loss, dtype):
    opt = fl.LevenbergMarquardt(nn.Linear(1, 1), loss=loss)
    r = torch.tensor([1e20, 3.0], dtype=dtype)
    (weights,) = opt._weigh([r])
    (exact,) = opt._weigh([r.to(torch.complex128 if r.is_complex() else torch.float64)])
    assert weights.dtype == torch.float32 and (weights > 0).all()
    assert _rel(weights.double()[:1], exact[:1]) < 1e-6 and _rel(weights.double(), exact) < 1e-6


@pytest.mark.parametrize("a, b", [(1e-160, 1e160), (1e160, 1e-160), (0.0, 1.0)])
@pytest.mark.parametrize("bias", [False, True])
def test_kernels_with_opposing_scales(a, b, bias, device):
    if bias and a > 1:
        pytest.skip("the kernel itself overflows")
    net = nn.Linear(4, 3, bias=bias).to(device)
    x = torch.randn(5, 4, device=device) * b
    with LinearTape(net, list(net.parameters())) as tape:
        J = tape.cotangents([net(x) * a], torch.float64)
    factor = optim._StreamedFactor(J, None)
    calls = factor.kernel_calls()
    assert len(calls) == 1
    K = torch.zeros(15, 15, device=device)
    factor.add_kernels(K, calls)
    dense = _dense(J)
    assert ((K - dense @ dense.mT).tril().abs().max() <= 1e-12 * (dense @ dense.mT).abs().max()).item()


@pytest.mark.parametrize("chunked", [False, True])
def test_step_that_overflows_the_parameters_is_rejected(chunked, device):
    net = nn.Linear(1, 1, bias=False).to(device, torch.float32)
    x = torch.full((2, 1), 1e-30, device=device, dtype=torch.float64)

    def closure():  # wants a weight of 1e40, and does not mind an infinite one
        r = net.weight.double() * x - 1e10
        return torch.where(r.isfinite(), r, 0 * x + (0 * net.weight.double()).nan_to_num())

    opt = fl.LevenbergMarquardt(net, jacobian="autograd", damping=1e-100, min_damping=1e-100, max_trials=2)
    info = opt.step_chunked(lambda: [closure()]) if chunked else opt.step(closure)
    assert not info.accepted and torch.isfinite(net.weight).all()


@pytest.mark.parametrize("loss", ["l2", "huber"])
@pytest.mark.parametrize("solver", ["exact", "cg"])
def test_chunked_step_that_changes_nothing_is_rejected(loss, solver, device):
    for seed in range(5):
        torch.manual_seed(seed)
        net = fl.mlp([2, 8, 1]).to(device, torch.float32)
        x = torch.randn(33, 2, device=device, dtype=torch.float32)
        opt = fl.LevenbergMarquardt(net, solver=solver, loss=loss, damping=1e14, max_trials=1)
        before = _snapshot_params(net)
        info = opt.step_chunked(lambda net=net, x=x: ({"a": net(b) - 1, "b": net(b)} for b in x.split(7)))
        _assert_params_equal(before, net)
        assert not info.accepted and info.trials == 1


@pytest.mark.parametrize("mode", ["step", "geodesic", "chunked"])
@pytest.mark.parametrize("target_only", [True, False])
@pytest.mark.filterwarnings("ignore:using the slower autograd Jacobian")
def test_residuals_that_differentiate_internally(mode, target_only):
    net = fl.mlp([2, 8, 1])

    def residual(x):
        x = x.detach().requires_grad_(True)
        if target_only:  # the source term is the derivative of a known function
            return net(x) - torch.autograd.grad(torch.sin(x[:, 0]).sum(), x)[0][:, :1]
        return torch.autograd.grad(net(x).sum(), x, create_graph=True)[0].sum(1, keepdim=True) - 1

    points = torch.randn(12, 2)
    jacobian = "layerwise" if target_only else "auto"
    opt = fl.LevenbergMarquardt(net, geodesic=mode == "geodesic", jacobian=jacobian)
    for _ in range(3):
        if mode == "chunked":
            info = opt.step_chunked(lambda: (residual(x) for x in points.split(5)))
        else:
            info = opt.step(lambda: residual(points))
    assert info.accepted and info.loss < 5e-2
    assert opt.jacobian == ("layerwise" if target_only else "autograd")
    assert opt._need_grad_eval or not target_only
    opt.reset()
    assert not opt._need_grad_eval


@pytest.mark.parametrize("solver", ["exact", "cg"])
@pytest.mark.parametrize("wrap", [list, iter, tuple])
def test_chunks_in_a_list(solver, wrap):
    x, ends = torch.randn(12, 2), []
    start = fl.mlp([2, 6, 1])
    for eager in (False, True):
        net = fl.mlp([2, 6, 1])
        net.load_state_dict(start.state_dict())
        opt = fl.LevenbergMarquardt(net, solver=solver, jacobian="layerwise")

        def chunks(net=net, eager=eager):
            found = (net(b) - 1 for b in x.split(5))
            return wrap(list(found)) if eager else found

        assert opt.step_chunked(chunks).accepted
        ends.append(torch.cat([p.detach().reshape(-1) for p in net.parameters()]))
    assert _rel(*ends) < 1e-12


@pytest.mark.parametrize("solver", ["exact", "cg"])
def test_chunks_that_call_no_layer(solver):
    net = nn.Sequential(nn.Linear(2, 6), nn.Tanh(), nn.Linear(6, 1))
    net.c = nn.Parameter(torch.tensor([3.0]))
    x = torch.randn(9, 2)

    def chunks():
        yield {"pde": net(x) * net.c - 1}
        yield {"prior": net.c - 1}
        yield {"constant": torch.full((3,), 0.5)}

    opt = fl.LevenbergMarquardt(net, solver=solver, jacobian="layerwise")
    infos = [opt.step_chunked(chunks) for _ in range(5)]
    assert infos[0].accepted and infos[-1].loss < 0.26
    params = [p for p in net.parameters() if p is not net.c]
    with LinearTape(net, params) as tape:
        r = net[0].weight.square()
        with pytest.raises(StructureError, match="no layer"):
            tape.jacobian([r])


@pytest.mark.parametrize("bad", [math.nan, math.inf, 0.0, -1.0, 1e-20, 1e20])
def test_reset_checks_the_damping(bad):
    opt = fl.LevenbergMarquardt(nn.Linear(1, 1))
    with pytest.raises(ValueError, match="damping"):
        opt.reset(bad)
    assert opt.damping == 1e-2
    opt.reset(1.0)
    assert opt.damping == 1.0


def test_inexact_mixed_solver_that_does_not_converge_falls_back(monkeypatch, device):
    J, r = torch.randn(40, 20, device=device), torch.randn(40, device=device)
    exact = fl.DampedSystem(J, r, mixed_precision=False).solve(1e-3)[0]
    system = fl.DampedSystem(J, r, mixed_precision=True, tolerance=1e-3)
    assert _rel(system.solve(1e-3)[0], exact) < 1e-2 and system._mixed is not None
    levels, cg = [], optim._MixedSolver._cg

    def stalls(*args):
        levels.append(1)
        z, used, _ = cg(*args)
        return 0 * z, used, False

    monkeypatch.setattr(optim._MixedSolver, "_cg", staticmethod(stalls))
    system = fl.DampedSystem(J, r, mixed_precision=True, tolerance=1e-3)
    assert _rel(system.solve(1e-3)[0], exact) < 1e-11
    assert system._mixed is None and len(levels) == 2


def test_mlp_and_modified_mlp_accept_module_activations():
    x = torch.randn(8, 3, dtype=torch.float64)
    for act in ("mish", fl.Sin, nn.Tanh, fl.Sin(2.0), lambda: fl.Sin(3.0)):
        net = fl.mlp([3, 8, 8, 1], activation=act).double()
        mod = fl.ModifiedMLP([3, 8, 8, 1], activation=act).double()
        for m in (net, mod):
            v, g, lap = fl.forward_laplacian(m, x)
            assert v.shape == (8, 1) and g.shape == (8, 1, 3) and lap.shape == (8, 1)
    with pytest.raises(TypeError):
        fl.mlp([3, 8, 1], activation=123)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        fl.mlp([3, 8, 1], activation=lambda: "not a module")  # type: ignore[arg-type, return-value]
