"""Stress tests of fltorch on hard machine-learning and SciML cases, as one scoreboard.

    python benchmarks/ml_stress.py                     # every case, printed only
    python benchmarks/ml_stress.py --cases S1 S6a S7   # a subset; S6 selects S6a to S6e
    python benchmarks/ml_stress.py --out               # also write archive/legacy/ml_stress_baseline.json
    python benchmarks/ml_stress.py --devices cpu --out cpu_only.json

Cases:
    S1   forward Laplacian at high input dimension d (evaluate / train, grad on / off)
    S2a  Levenberg-Marquardt with N=1024 residuals and P~25000 parameters (Woodbury)
    S2b  the same with N=8192 residuals, at the edge of the GPU's memory; whole steps as well, which
         do not store the Jacobian
    S3   step against step_chunked on N=16384 and 32768 points
    S4   small-batch GPU latency: one step at N=512, P=641, broken down
    S5   Jacobian of a multi-output (u, v, p, T) Boussinesq residual with PDE, BC and IC blocks
    S6a  singular perturbation eps u'' + u' = 0 with a boundary layer, eps = 1e-2
    S6b  high-frequency Helmholtz, k = 4 pi, in two dimensions
    S6c  Allen-Cahn eps u'' = u^3 - u with an interior layer, directly and by continuation in eps
    S6d  multi-scale regression (inputs and targets from 1e-3 to 1e3) and regression with outliers,
         with and without AffineModel and robust losses
    S6e  resampling the points at every step against fixed points
    S7   modern architectures and activations: supported, autograd fallback, or not implemented
    S8   wide networks (P = 19329 and 29569) on Poisson problems in 20 and 100 dimensions: step cost,
         and accuracy against Adam after five seconds, on fixed and on fresh points; then
         solver="cg" against Adam with a tuned learning rate for 15 seconds on centered problems
    S9   default settings over three seeds: a 100-dimensional ring of coupled oscillators and an
         NLS bright soliton
    S10  Black-Scholes for 10 and 100 correlated assets: full covariance against its factor
    S11  Navier-Stokes: Taylor-Green vortex in 2-D and Ethier-Steinman flow in 3-D

Every measurement records a status (ok, fallback_autograd, oom, not_implemented, not_finite,
structure_error, error) and its reason instead of stopping the run, so the scoreboard shows
where fltorch fails as well as how fast it is where it works. CUDA memory is capped below the
physical size, because Windows otherwise pages to system memory instead of reporting an OOM.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
import statistics
import time
import warnings
from collections.abc import Callable
from pathlib import Path

import torch
import torch.nn.functional as F
from bench import RESULTS, environment, peak_memory
from common import autograd_derivatives, train_adam
from torch import nn

import fltorch as fl
from fltorch.jacobian import StructureError

DEFAULT_OUT = RESULTS / "ml_stress_baseline.json"
CASES = (
    "S1",
    "S2a",
    "S2b",
    "S3",
    "S4",
    "S5",
    "S6a",
    "S6b",
    "S6c",
    "S6d",
    "S6e",
    "S7",
    "S8",
    "S9",
    "S10",
    "S11",
)
MEMORY_FRACTION = 0.85  # of the GPU's physical memory; the desktop uses part of the rest


# -- measuring ----------------------------------------------------------------
def sync(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()


def free() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def measure(fn: Callable, device: str, budget=0.25, reps=3, warmup=1, memory=True) -> dict:
    """Median milliseconds per call after warm-up, and peak MiB above what was live."""
    for _ in range(warmup):
        fn()
    sync(device)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
    times: list[float] = []
    while len(times) < reps or (sum(times) < budget and len(times) < 100):
        sync(device)
        start = time.perf_counter()
        fn()
        sync(device)
        times.append(time.perf_counter() - start)
    out = {"ms": 1e3 * statistics.median(times)}
    if memory:
        if device == "cuda":
            out["peak_mib"] = (torch.cuda.max_memory_allocated() - base) / 2**20
        else:
            out["peak_mib"] = peak_memory(fn, device) / 2**20
    return out


@contextlib.contextmanager
def stopwatch(device: str, into: dict, key: str):
    sync(device)
    start = time.perf_counter()
    yield
    sync(device)
    into[key] = 1e3 * (time.perf_counter() - start)


@contextlib.contextmanager
def peak(device: str, into: dict, key: str = "peak_mib"):
    """Peak CUDA memory of the block above what was live; nothing on the CPU."""
    if device != "cuda":
        yield
        return
    sync(device)
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    yield
    sync(device)
    into[key] = (torch.cuda.max_memory_allocated() - base) / 2**20


@contextlib.contextmanager
def default_dtype(dtype: torch.dtype):
    old = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(old)


def count_syncs(fn: Callable) -> int:
    """Host-device synchronisations during ``fn``, as reported by PyTorch."""
    torch.cuda.set_sync_debug_mode("warn")
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fn()
    finally:
        torch.cuda.set_sync_debug_mode(0)
    return sum("synchroniz" in str(w.message) for w in caught)


def _first_line(err: BaseException) -> str:
    text = str(err).strip().splitlines()
    return f"{type(err).__name__}: {text[0][:300] if text else ''}"


class Board:
    """Collects one row per measurement; failures become rows with a status and a reason."""

    def __init__(self):
        self.rows: list[dict] = []

    def run(self, case: str, name: str, fn: Callable[[dict], dict], **info) -> dict:
        row: dict = {"case": case, "name": name, **info}
        notes: dict = {}  # partial results that survive a failure, such as the stage reached
        start = time.perf_counter()
        status, reason = "ok", None
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                result = fn(notes)
            row.update(notes)
            row.update({"status": "ok", **result})
            messages = sorted({str(w.message).splitlines()[0][:200] for w in caught})
            messages = [m for m in messages if "synchroniz" not in m]
            if messages:
                row["warnings"] = messages
        except torch.OutOfMemoryError as err:
            status, reason = "oom", _first_line(err)
        except NotImplementedError as err:
            status, reason = "not_implemented", _first_line(err)
        except FloatingPointError as err:
            status, reason = "not_finite", _first_line(err)
        except StructureError as err:
            status, reason = "structure_error", _first_line(err)
        except (RuntimeError, ValueError, TypeError, AttributeError) as err:
            status, reason = "error", _first_line(err)
        if reason is not None:
            row.update(notes)
            row.update(status=status, reason=reason)
        row["wall_s"] = round(time.perf_counter() - start, 3)
        free()
        self.rows.append(row)
        self._print(row)
        return row

    @staticmethod
    def _print(row: dict) -> None:
        skip = {"case", "name", "status", "reason", "warnings", "wall_s", "dampings"}
        parts = []
        for k, v in row.items():
            if k in skip:
                continue
            if isinstance(v, float):
                parts.append(f"{k}={v:.3g}")
            elif isinstance(v, (int, str, bool)):
                parts.append(f"{k}={v}")
        line = f"{row['case']:<4} {row['name']:<40} {row['status']:<17} " + " ".join(parts)
        if row.get("reason"):
            line += f"\n     reason: {row['reason']}"
        print(line, flush=True)


# -- shared problems ----------------------------------------------------------
def mlp(sizes, device, activation="tanh", seed=0) -> nn.Sequential:
    torch.manual_seed(seed)
    return fl.mlp(sizes, activation).to(device)


def helmholtz_closure(net, n: int, device: str, seed=0):
    """Four-dimensional Helmholtz residual of examples/helmholtz_4d.py on fixed points."""
    g = torch.Generator(device).manual_seed(seed)
    x = torch.rand(n - 128, 4, device=device, generator=g)
    xb = torch.rand(128, 4, device=device, generator=g)
    face = torch.randint(0, 4, (128, 1), device=device, generator=g)
    side = torch.randint(0, 2, (128, 1), device=device, generator=g).to(xb)
    xb = xb.scatter(1, face, side)
    c = 4 * math.pi**2

    def exact(z):
        return torch.sin(math.pi * z).prod(-1, keepdim=True)

    def closure():
        u, _, lap = fl.forward_laplacian(net, x, grad=False)
        return [(lap + 9.0 * u - (9.0 - c) * exact(x)) / c, 3.0 * net(xb)]

    return closure, exact


def snapshot(net: nn.Module) -> dict:
    return {k: v.detach().clone() for k, v in net.state_dict().items()}


def flat(net: nn.Module) -> torch.Tensor:
    return torch.cat([p.detach().reshape(-1) for p in net.parameters()])


def relative_l2(pred: torch.Tensor, exact: torch.Tensor) -> float:
    return ((pred - exact).norm() / exact.norm()).item()


def train(opt: fl.LevenbergMarquardt, closure_at: Callable[[int], Callable], steps: int, device: str) -> dict:
    """Run ``steps`` LM steps; ``closure_at(i)`` gives the residual closure of step ``i``."""
    accepted, dampings, losses, times = 0, [], [], []
    sync(device)
    start = time.perf_counter()
    info = None
    for i in range(steps):
        begin = time.perf_counter()
        info = opt.step(closure_at(i))  # ends with a synchronisation
        times.append(time.perf_counter() - begin)
        accepted += info.accepted
        dampings.append(info.damping)
        losses.append(info.loss)
    sync(device)
    return {
        "steps": steps,
        "seconds": time.perf_counter() - start,
        "step_ms": 1e3 * statistics.median(times),  # without the cold first step
        "final_loss": info.loss,
        "accept_rate": accepted / steps,
        "final_damping": info.damping,
        "min_damping": min(dampings),
        "max_damping": max(dampings),
        "rejected_steps": steps - accepted,
        "loss_drop_last20": losses[-21] / losses[-1] if steps > 20 and losses[-1] > 0 else None,
    }


# -- S1: high-dimensional forward Laplacian -----------------------------------
def case_s1(board: Board, devices: list[str]) -> None:
    for device in devices:
        n = 2048 if device == "cuda" else 512
        with default_dtype(torch.float32):
            for d in (32, 64, 128, 256):
                net = mlp([d, 64, 64, 64, 64, 1], device)
                x = torch.randn(n, d, device=device)
                params = list(net.parameters())[:-1]  # the last bias does not enter the Laplacian
                for grad in (False, True):
                    for mode in ("evaluate", "train"):

                        def run(notes, net=net, x=x, grad=grad, mode=mode, params=params, device=device):
                            def call():
                                if mode == "evaluate":
                                    with torch.no_grad():
                                        return fl.forward_laplacian(net, x, grad=grad).lap
                                out = fl.forward_laplacian(net, x, grad=grad)
                                loss = out.lap.square().mean()
                                if grad:
                                    loss = loss + out.grad.square().mean()
                                return torch.autograd.grad(loss, params)

                            return measure(call, device, budget=0.2)

                        board.run(
                            "S1",
                            f"d={d} {mode} grad={grad}",
                            run,
                            device=device,
                            dtype="float32",
                            points=n,
                            d=d,
                            width=64,
                            channels=d + 2,  # all coordinates enter the Laplacian, so grad adds none
                        )
                del net, x
                free()


# -- S2: many parameters ------------------------------------------------------
def case_s2(board: Board, n: int, label: str) -> None:
    if not torch.cuda.is_available():
        return
    for dtype in (torch.float64, torch.float32):

        def run(notes, dtype=dtype):
            with default_dtype(dtype):
                net = mlp([4, 110, 110, 110, 1], "cuda")
                closure, _ = helmholtz_closure(net, n, "cuda")
                opt = fl.LevenbergMarquardt(net)
                notes.update(params=opt.num_params, residuals=n)
                notes["stage"] = "linearize (first, with check)"
                with peak("cuda", notes, "peak_mib_linearize"):
                    with stopwatch("cuda", notes, "first_linearize_ms"):
                        r, J = opt.linearize(closure)
                del r, J
                free()
                notes["stage"] = "linearize"
                with peak("cuda", notes, "peak_mib"):
                    with stopwatch("cuda", notes, "linearize_ms"):
                        r, J = opt.linearize(closure)
                    notes["stage"] = "DampedSystem + solve"
                    with stopwatch("cuda", notes, "system_solve_ms"):
                        system = fl.DampedSystem(J.to(torch.float64), r.to(torch.float64))
                        solved = system.solve(1e-2)
                notes.update(method=system.method, mixed=system._mixed is not None, solved=solved is not None)
                del system, solved, r, J
                free()
                if n <= 1024:
                    notes["stage"] = "step"
                    start = snapshot(net)

                    def step():
                        net.load_state_dict(start)
                        opt.damping = 1e-2
                        opt.step(closure)

                    notes["step_ms"] = measure(step, "cuda", budget=0.5, reps=2, memory=False)["ms"]
                notes.pop("stage")
                return {}

        board.run(label, f"N={n} P~25k {str(dtype)[6:]}", run, device="cuda", dtype=str(dtype)[6:])

        def whole_step(notes, dtype=dtype):
            with default_dtype(dtype):
                net = mlp([4, 110, 110, 110, 1], "cuda")
                closure, _ = helmholtz_closure(net, n, "cuda")
                opt, start = fl.LevenbergMarquardt(net), snapshot(net)
                notes.update(params=opt.num_params, residuals=n)

                def step():
                    net.load_state_dict(start)
                    opt.damping = 1e-2
                    return opt.step(closure)

                with peak("cuda", notes, "peak_mib_first"), stopwatch("cuda", notes, "first_step_ms"):
                    step()
                out = {f"step_{k}": v for k, v in measure(step, "cuda", budget=0.5, reps=2).items()}
                return {**out, "accepted": step().accepted}

        if n > 1024:
            name = f"N={n} P~25k {str(dtype)[6:]} step()"
            board.run(label, name, whole_step, device="cuda", dtype=str(dtype)[6:])


# -- S3: step against step_chunked --------------------------------------------
def case_s3(board: Board) -> None:
    if not torch.cuda.is_available():
        return
    with default_dtype(torch.float64):
        for n in (16384, 32768):
            for width in (32, 48):
                net = mlp([4, width, width, 1], "cuda")
                g = torch.Generator("cuda").manual_seed(0)
                x = torch.rand(n, 4, device="cuda", generator=g)
                start = snapshot(net)
                theta0 = flat(net)

                def residual(z, net=net):
                    return fl.forward_laplacian(net, z, grad=False).lap + 1.0

                closures = {
                    "step": lambda x=x, f=residual: f(x),
                    "step_chunked": lambda x=x, f=residual: map(f, x.split(1024)),
                }
                results: dict = {}
                for method, closure in closures.items():

                    def run(
                        notes,
                        net=net,
                        start=start,
                        theta0=theta0,
                        closure=closure,
                        method=method,
                        results=results,
                    ):
                        net.load_state_dict(start)
                        opt = fl.LevenbergMarquardt(net)
                        state = opt.state_dict()
                        notes["params"] = opt.num_params

                        def once():
                            net.load_state_dict(start)
                            opt.load_state_dict(state)
                            return getattr(opt, method)(closure)

                        out = measure(once, "cuda", budget=0.0, reps=2)
                        results[method] = flat(net)
                        out["loss"] = once().loss
                        if "step" in results and method == "step_chunked":
                            a, b = results["step"], results["step_chunked"]
                            out["rel_step_diff"] = ((a - b).norm() / (a - theta0).norm()).item()
                        return out

                    board.run(
                        "S3", f"N={n} width={width} {method}", run, device="cuda", dtype="float64", points=n
                    )
                del net, x
                free()


# -- S4: small-batch latency --------------------------------------------------
def case_s4(board: Board, devices: list[str]) -> None:
    if torch.cuda.is_available():

        def run(notes):
            with default_dtype(torch.float64):
                net = mlp([4, 16, 16, 16, 1], "cuda")
                closure, _ = helmholtz_closure(net, 512, "cuda")
                opt = fl.LevenbergMarquardt(net)
                r, J = opt.linearize(closure)
                start = snapshot(net)

                def step():
                    net.load_state_dict(start)
                    opt.damping = 1e-2
                    opt.step(closure)

                system = fl.DampedSystem(J, r)
                out = {
                    "params": opt.num_params,
                    "linearize_ms": measure(lambda: opt.linearize(closure), "cuda", memory=False)["ms"],
                    "system_ms": measure(lambda: fl.DampedSystem(J, r), "cuda", memory=False)["ms"],
                    "solve_ms": measure(lambda: system.solve(1e-2), "cuda", memory=False)["ms"],
                    "objective_ms": measure(lambda: opt._objective(closure), "cuda", memory=False)["ms"],
                }
                out.update({f"step_{k}": v for k, v in measure(step, "cuda").items()})
                out["syncs_per_step"] = count_syncs(step)
                return out

        board.run("S4", "LM step N=512 P=641", run, device="cuda", dtype="float64", points=512)
    for device in devices:
        with default_dtype(torch.float32):
            for d in (8, 32):

                def run(notes, d=d, device=device):
                    net = mlp([d, 64, 64, 64, 64, 1], device)
                    x = torch.randn(1024, d, device=device)
                    params = list(net.parameters())[:-1]

                    def call():
                        lap = fl.forward_laplacian(net, x).lap
                        return torch.autograd.grad(lap.square().mean(), params)

                    return measure(call, device)

                board.run(
                    "S4", f"forward_laplacian train d={d}", run, device=device, dtype="float32", points=1024
                )


# -- S5: multi-output vector PDE ----------------------------------------------
def boussinesq(net, n=1024, nb=256, n0=256, device="cpu", nu=0.01, kappa=0.01, ri=1.0):
    """2-D unsteady Boussinesq flow, outputs (u, v, p, T) of (x, y, t); four PDE components."""
    g = torch.Generator(device).manual_seed(0)
    x = torch.rand(n, 3, device=device, generator=g)
    xb = torch.rand(nb, 3, device=device, generator=g)
    face = torch.randint(0, 2, (nb, 1), device=device, generator=g)
    xb = xb.scatter(1, face, torch.randint(0, 2, (nb, 1), device=device, generator=g).to(xb))
    x0 = torch.rand(n0, 3, device=device, generator=g)
    x0[:, 2] = 0
    wall_t = 1 - xb[:, 1:2]  # hot floor, cold lid
    init = torch.cat([torch.zeros(n0, 3, device=device), 1 - x0[:, 1:2]], dim=1)

    def closure():
        out = fl.forward_laplacian(net, x, dims=[0, 1])
        u, v, _, temp = out.value.unbind(-1)
        (ux, uy, ut), (vx, vy, vt), (px, py, _), (tx, ty, tt) = (out.grad[:, i].unbind(-1) for i in range(4))
        lap = out.lap
        pde = torch.stack(
            [
                ut + u * ux + v * uy + px - nu * lap[:, 0],
                vt + u * vx + v * vy + py - nu * lap[:, 1] - ri * temp,
                ux + vy,
                tt + u * tx + v * ty - kappa * lap[:, 3],
            ],
            dim=-1,
        )
        ub = net(xb)
        bc = torch.cat([ub[:, :2], ub[:, 3:] - wall_t], dim=1)
        return {"pde": pde, "bc": bc, "ic": net(x0) - init}

    return closure


def case_s5(board: Board, devices: list[str]) -> None:
    for device in devices:

        def run(notes, device=device):
            with default_dtype(torch.float64):
                net = mlp([3, 40, 40, 4], device)
                closure = boussinesq(net, device=device)
                opt = fl.LevenbergMarquardt(net)
                with stopwatch(device, notes, "first_linearize_ms"):
                    r, J = opt.linearize(closure)
                out = {"params": opt.num_params, "rows": r.numel(), "jacobian_mode": opt.jacobian}
                out.update(
                    {f"jacobian_{k}": v for k, v in measure(lambda: opt.linearize(closure), device).items()}
                )
                start = snapshot(net)

                def step():
                    net.load_state_dict(start)
                    opt.damping = 1e-2
                    return opt.step(closure)

                out["step_ms"] = measure(step, device, memory=False)["ms"]
                out["jacobian_mode_after"] = opt.jacobian
                del r, J
                return out

        board.run("S5", "Boussinesq K=4, PDE+BC+IC", run, device=device, dtype="float64", points=1024)


# -- S6: hard optimisation problems -------------------------------------------
def case_s6a(board: Board) -> None:
    eps = 1e-2

    def run(notes):
        with default_dtype(torch.float64):
            net = mlp([1, 20, 20, 20, 1], "cpu")
            x = torch.linspace(0, 1, 256).unsqueeze(1)
            xb, ub = torch.tensor([[0.0], [1.0]]), torch.tensor([[0.0], [1.0]])
            test = torch.linspace(0, 1, 4001).unsqueeze(1)
            exact = (1 - torch.exp(-test / eps)) / (1 - math.exp(-1 / eps))

            def closure():
                out = fl.forward_laplacian(net, x)
                return [eps * out.lap + out.grad[..., 0], 10.0 * (net(xb) - ub)]

            out = train(fl.LevenbergMarquardt(net), lambda i: closure, 100, "cpu")
            with torch.no_grad():
                out["rel_l2"] = relative_l2(net(test), exact)
                layer = test[:, 0] < 5 * eps
                out["rel_l2_layer"] = relative_l2(net(test)[layer], exact[layer])
            return out

    board.run("S6a", "eps u''+u'=0, eps=1e-2", run, device="cpu", dtype="float64", points=256)


def case_s6b(board: Board, device: str) -> None:
    k = 4 * math.pi

    def run(notes):
        with default_dtype(torch.float64):
            net = mlp([2, 32, 32, 32, 1], device)
            g = torch.Generator(device).manual_seed(0)
            x = torch.rand(1024, 2, device=device, generator=g)
            xb = torch.rand(256, 2, device=device, generator=g)
            face = torch.randint(0, 2, (256, 1), device=device, generator=g)
            xb = xb.scatter(1, face, torch.randint(0, 2, (256, 1), device=device, generator=g).to(xb))
            test = torch.rand(20000, 2, device=device, generator=g)

            def exact(z):
                return torch.sin(k * z[:, :1]) * torch.sin(k * z[:, 1:])

            scale = 1 / k**2

            def closure():
                u, _, lap = fl.forward_laplacian(net, x, grad=False)
                return [scale * (lap + k**2 * u + k**2 * exact(x)), 3.0 * net(xb)]

            out = train(fl.LevenbergMarquardt(net), lambda i: closure, 150, device)
            with torch.no_grad():
                out["rel_l2"] = relative_l2(net(test), exact(test))
            return out

    board.run("S6b", "Helmholtz 2D k=4pi", run, device=device, dtype="float64", points=1280)


def case_s6c(board: Board) -> None:
    eps = 2.5e-3
    width = math.sqrt(2 * eps)

    def run(notes):
        with default_dtype(torch.float64):
            net = mlp([1, 32, 32, 1], "cpu")
            x = torch.linspace(-1, 1, 256).unsqueeze(1)
            xb = torch.tensor([[-1.0], [1.0]])
            ub = torch.tanh(xb / width)
            test = torch.linspace(-1, 1, 4001).unsqueeze(1)
            exact = torch.tanh(test / width)

            def closure():
                u, _, lap = fl.forward_laplacian(net, x, grad=False)
                return [eps * lap - (u**3 - u), 10.0 * (net(xb) - ub)]

            out = train(fl.LevenbergMarquardt(net), lambda i: closure, 100, "cpu")
            with torch.no_grad():
                pred = net(test)
                out["rel_l2"] = relative_l2(pred, exact)
                # -u solves the same equation, but not with these boundary values.
                out["rel_l2_mirror"] = relative_l2(-pred, exact)
                out["rel_l2_trivial0"] = relative_l2(torch.zeros_like(pred), exact)
            return out

    board.run("S6c", f"Allen-Cahn eps={eps:g}", run, device="cpu", dtype="float64", points=256)

    def continuation(seed):
        """100 steps as well. Each stage halves the width of the layer; the last one is repeated."""
        with default_dtype(torch.float64):
            net = mlp([1, 32, 32, 1], "cpu", seed=seed)
            x = torch.linspace(-1, 1, 256).unsqueeze(1)
            xb = torch.tensor([[-1.0], [1.0]])
            test = torch.linspace(-1, 1, 4001).unsqueeze(1)

            def make(model, e, previous):
                ub = torch.tanh(xb / math.sqrt(2 * e))

                def closure():
                    u, _, lap = fl.forward_laplacian(model, x, grad=False)
                    return [e * lap - (u**3 - u), 10.0 * (model(xb) - ub)]

                return closure

            start = time.perf_counter()
            stages = fl.fit_sequential(net, [0.04, 0.01, 0.0025, 0.0025], make, steps=25)
            history = [info for stage in stages for info in stage.history]
            with torch.no_grad():
                error = relative_l2(net(test), torch.tanh(test / width))
            return {
                "steps": len(history),
                "seconds": time.perf_counter() - start,
                "final_loss": history[-1].loss,
                "rel_l2": error,
            }

    info = {"device": "cpu", "dtype": "float64", "points": 256}
    over_seeds(board, "Allen-Cahn continuation", continuation, "rel_l2", 1e-4, case="S6c", **info)


def case_s6d(board: Board) -> None:
    scales = torch.tensor([1e-3, 1e-1, 1e1, 1e3], dtype=torch.float64)
    out_scales = torch.tensor([1e3, 1e-3], dtype=torch.float64)

    def teacher(z):
        return torch.stack(
            [torch.sin(math.pi * z[:, 0]) + z[:, 1] * z[:, 2], torch.cos(math.pi * z[:, 3]) * z[:, 0]], 1
        )

    for scaling in ("identity", "marquardt"):

        def run(notes, scaling=scaling):
            with default_dtype(torch.float64):
                g = torch.Generator().manual_seed(0)
                z, zt = torch.rand(512, 4, generator=g) * 2 - 1, torch.rand(4096, 4, generator=g) * 2 - 1
                x, y = z * scales, teacher(z) * out_scales
                net = mlp([4, 24, 24, 2], "cpu")
                out = train(
                    fl.LevenbergMarquardt(net, scaling=scaling), lambda i: lambda: net(x) - y, 100, "cpu"
                )
                with torch.no_grad():
                    pred, exact = net(zt * scales), teacher(zt) * out_scales
                    out["rel_rmse_out_1e3"] = relative_l2(pred[:, 0], exact[:, 0])
                    out["rel_rmse_out_1e-3"] = relative_l2(pred[:, 1], exact[:, 1])
                return out

        board.run("S6d", f"multi-scale regression {scaling}", run, device="cpu", dtype="float64", points=512)

    for constants in ("known scales", "from_data"):

        def affine(seed, constants=constants):
            with default_dtype(torch.float64):
                g = torch.Generator().manual_seed(0)
                z, zt = torch.rand(512, 4, generator=g) * 2 - 1, torch.rand(4096, 4, generator=g) * 2 - 1
                x, y = z * scales, teacher(z) * out_scales
                net = mlp([4, 24, 24, 2], "cpu", seed=seed)
                if constants == "from_data":
                    model = fl.AffineModel.from_data(net, x, y)
                else:
                    model = fl.AffineModel(net, torch.zeros(4), scales, torch.zeros(2), out_scales)
                opt = fl.LevenbergMarquardt(model, scaling="marquardt")
                out = train(opt, lambda i: lambda: model.residual(x, y), 300, "cpu")
                with torch.no_grad():
                    pred, exact = model(zt * scales), teacher(zt) * out_scales
                    errors = [relative_l2(pred[:, i], exact[:, i]) for i in range(2)]
                return {
                    **out,
                    "rel_rmse_out_1e3": errors[0],
                    "rel_rmse_out_1e-3": errors[1],
                    "worst_output": max(errors),
                }

        info = {"device": "cpu", "dtype": "float64", "points": 512}
        over_seeds(board, f"AffineModel {constants}", affine, "worst_output", 1e-3, case="S6d", **info)

    def noisy(notes, **options):
        with default_dtype(torch.float64):
            g = torch.Generator().manual_seed(0)
            x = torch.rand(512, 1, generator=g) * 2 - 1
            clean = torch.sin(3 * math.pi * x) + 0.3 * x
            y = clean + 0.05 * torch.randn(x.shape, generator=g)
            outliers = torch.rand(x.shape, generator=g) < 0.1
            y = torch.where(outliers, y + 5 * torch.randn(x.shape, generator=g), y)
            net = mlp([1, 32, 32, 1], "cpu")
            out = train(fl.LevenbergMarquardt(net, **options), lambda i: lambda: net(x) - y, 100, "cpu")
            test = torch.linspace(-1, 1, 2001).unsqueeze(1)
            with torch.no_grad():
                truth = torch.sin(3 * math.pi * test) + 0.3 * test
                out["clean_rmse"] = (net(test) - truth).square().mean().sqrt().item()
                out["noise_floor_rmse"] = 0.05
                out["outlier_fraction"] = outliers.double().mean().item()
            return out

    board.run("S6d", "regression, 10% outliers (L2)", noisy, device="cpu", dtype="float64", points=512)
    for loss, size in (("cauchy", 0.1), ("huber", 0.15)):

        def robust(notes, loss=loss, size=size):
            return noisy(notes, loss=loss, loss_scale=size)

        name = f"regression, 10% outliers ({loss} {size:g})"
        board.run("S6d", name, robust, device="cpu", dtype="float64", points=512)


def case_s6e(board: Board, device: str) -> None:
    for mode in ("resample_every_step", "fixed_points"):

        def run(notes, mode=mode):
            with default_dtype(torch.float64):
                net = mlp([4, 32, 32, 1], device)
                closure, exact = helmholtz_closure(net, 512, device, seed=0)
                test = torch.rand(20000, 4, device=device, generator=torch.Generator(device).manual_seed(1))

                def closure_at(i):
                    return (
                        helmholtz_closure(net, 512, device, seed=i)[0]
                        if mode.startswith("resample")
                        else closure
                    )

                out = train(fl.LevenbergMarquardt(net), closure_at, 100, device)
                with torch.no_grad():
                    out["rel_l2"] = relative_l2(net(test), exact(test))
                return out

        board.run("S6e", f"Helmholtz-4d {mode}", run, device=device, dtype="float64", points=512)


# -- S7: architectures ----------------------------------------------------------
class Act(nn.Module):
    def __init__(self, fn: Callable):
        super().__init__()
        self.fn = fn

    def forward(self, x):
        return self.fn(x)


def act_mlp(fn: Callable, width=32) -> nn.Sequential:
    return nn.Sequential(nn.Linear(2, width), Act(fn), nn.Linear(width, width), Act(fn), nn.Linear(width, 1))


def norm_mlp(norm: Callable[[int], nn.Module], width=32) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(2, width),
        norm(width),
        nn.Tanh(),
        nn.Linear(width, width),
        norm(width),
        nn.Tanh(),
        nn.Linear(width, 1),
    )


class Attention(nn.Module):
    """Self-attention over ``tokens`` learned tokens of each point."""

    def __init__(self, tokens=4, dim=8):
        super().__init__()
        self.tokens, self.dim = tokens, dim
        self.embed = nn.Linear(2, tokens * dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Linear(tokens * dim, 1)

    def forward(self, x):
        h = torch.tanh(self.embed(x)).reshape(-1, self.tokens, self.dim)
        q, k, v = self.qkv(h).split(self.dim, dim=-1)
        w = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(self.dim), dim=-1)
        return self.out((w @ v).reshape(-1, self.tokens * self.dim))


class Conv1dNet(nn.Module):
    def __init__(self, channels=4, length=16):
        super().__init__()
        self.channels, self.length = channels, length
        self.lift = nn.Linear(2, channels * length)
        self.conv = nn.Conv1d(channels, channels, 3, padding=1)
        self.out = nn.Linear(channels * length, 1)

    def forward(self, x):
        h = torch.tanh(self.lift(x)).reshape(-1, self.channels, self.length)
        return self.out(torch.tanh(self.conv(h)).reshape(-1, self.channels * self.length))


class ModifiedMLP(nn.Module):
    """The gated MLP of Wang, Teng and Perdikaris (2021)."""

    def __init__(self, width=32, depth=3):
        super().__init__()
        self.u, self.v = nn.Linear(2, width), nn.Linear(2, width)
        self.first = nn.Linear(2, width)
        self.hidden = nn.ModuleList(nn.Linear(width, width) for _ in range(depth - 1))
        self.out = nn.Linear(width, 1)

    def forward(self, x):
        u, v = torch.tanh(self.u(x)), torch.tanh(self.v(x))
        h = torch.tanh(self.first(x))
        for layer in self.hidden:
            z = torch.tanh(layer(h))
            h = (1 - z) * u + z * v
        return self.out(h)


def architectures() -> dict[str, Callable[[], nn.Module]]:
    archs: dict[str, Callable[[], nn.Module]] = {
        "tanh MLP (reference)": lambda: act_mlp(torch.tanh),
        "LayerNorm MLP": lambda: norm_mlp(nn.LayerNorm),
    }
    if hasattr(nn, "RMSNorm"):
        archs["RMSNorm MLP"] = lambda: norm_mlp(nn.RMSNorm)
    archs.update(
        {
            "softmax self-attention": Attention,
            "Conv1d net": Conv1dNet,
            "ModifiedMLP (gated)": ModifiedMLP,
            "mish": lambda: act_mlp(F.mish),
            "erf": lambda: act_mlp(torch.erf),
            "atan": lambda: act_mlp(torch.atan),
            "log1p(x^2)": lambda: act_mlp(lambda h: torch.log1p(h * h)),
            "expm1": lambda: act_mlp(lambda h: torch.expm1(-(h * h))),
            "rsqrt(1+x^2)": lambda: act_mlp(lambda h: torch.rsqrt(1 + h * h)),
        }
    )
    return archs


def case_s7(board: Board) -> None:
    for name, make in architectures().items():

        def run(notes, make=make):
            with default_dtype(torch.float64):
                torch.manual_seed(0)
                net = make()
                g = torch.Generator().manual_seed(0)
                x, xb = torch.rand(256, 2, generator=g), torch.rand(64, 2, generator=g).round()
                f = -2 * math.pi**2 * torch.sin(math.pi * x).prod(-1, keepdim=True)
                try:
                    lap = fl.forward_laplacian(net, x).lap
                except (NotImplementedError, AttributeError) as err:  # no rule, or no such Jet method
                    notes["reason"] = _first_line(err)
                    return fallback(net, x, xb, f)
                reference = autograd_derivatives(net, x, [0, 1])[2].detach()
                out = {"lap_rel_error": relative_l2(lap.detach(), reference)}
                out["laplacian_ms"] = measure(lambda: fl.forward_laplacian(net, x), "cpu", memory=False)["ms"]

                def closure():
                    return [fl.forward_laplacian(net, x).lap - f, net(xb)]

                opt = fl.LevenbergMarquardt(net)
                out.update(train(opt, lambda i: closure, 3, "cpu"))
                out["jacobian_mode"] = "layerwise" if opt.jacobian == "auto" else opt.jacobian
                return out

        board.run("S7", name, run, device="cpu", dtype="float64", points=256)


def fallback(net, x, xb, f) -> dict:
    """The same problem with double-autograd derivatives and the autograd Jacobian."""

    def closure():
        return [autograd_derivatives(net, x, [0, 1])[2] - f, net(xb)]

    opt = fl.LevenbergMarquardt(net, jacobian="autograd")
    out = train(opt, lambda i: closure, 3, "cpu")
    return {"status": "fallback_autograd", "jacobian_mode": "autograd", **out}


# -- S8: wide networks in high dimension ------------------------------------------
OMEGA = math.pi


def ridge(x: torch.Tensor) -> torch.Tensor:
    """``sin(s)`` with ``s = OMEGA sum_i (x_i - 1/2) / sqrt(d)``, so that ``lap u = -OMEGA^2 u``."""
    return torch.sin(OMEGA / math.sqrt(x.shape[1]) * (x - 0.5).sum(1, keepdim=True))


def poisson_closure(net, d: int, seed: int, interior=1536, boundary=512, device="cuda"):
    """``-lap u = OMEGA^2 ridge(x)`` on the unit cube with exact Dirichlet data."""
    g = torch.Generator(device).manual_seed(seed)
    x = torch.rand(interior, d, device=device, generator=g)
    xb = torch.rand(boundary, d, device=device, generator=g)
    face = torch.randint(0, d, (boundary, 1), device=device, generator=g)
    xb = xb.scatter(1, face, torch.randint(0, 2, (boundary, 1), device=device, generator=g).to(xb))
    f, ub = ridge(x), ridge(xb)

    def closure():
        lap = fl.forward_laplacian(net, x, grad=False).lap
        return [lap / OMEGA**2 + f, 3.0 * (net(xb) - ub)]

    def chunks():
        for z, fz in zip(x.split(512), f.split(512), strict=True):
            yield {"pde": fl.forward_laplacian(net, z, grad=False).lap / OMEGA**2 + fz}
        yield {"bc": 3.0 * (net(xb) - ub)}

    return closure, chunks


def case_s8(board: Board, budget=5.0) -> None:
    for d in (20, 100):
        sizes = [d, 128, 128, 1]
        info = {"device": "cuda", "dtype": "float32", "d": d, "points": 2048}

        def check(notes, d=d):
            x = torch.rand(64, d, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
            lap = autograd_derivatives(ridge, x, list(range(d)))[2].detach()
            error = (lap + OMEGA**2 * ridge(x)).abs().max().item()
            if not error < 1e-12:
                raise ValueError(f"exact Laplacian is off by {error:.1e}")
            return {"max_error": error}

        board.run("S8", f"d={d} exact Laplacian", check, device="cpu", dtype="float64", d=d)

        for method in ("step", "step_chunked"):

            def cost(notes, d=d, sizes=sizes, method=method):
                net = mlp(sizes, "cuda")
                closure = poisson_closure(net, d, 0)[method == "step_chunked"]
                opt = fl.LevenbergMarquardt(net)
                notes["params"] = opt.num_params
                with peak("cuda", notes), stopwatch("cuda", notes, "first_step_ms"):
                    getattr(opt, method)(closure)
                out = measure(lambda: getattr(opt, method)(closure), "cuda", budget=0.5)
                out["peak_mib"] = max(out["peak_mib"], notes["peak_mib"])
                return out

            board.run("S8", f"d={d} {method} cost", cost, **info)

        for method in ("LM", "Adam"):
            for points in ("fixed", "fresh"):

                def race(notes, d=d, sizes=sizes, method=method, points=points):
                    net = mlp(sizes, "cuda")
                    fixed = poisson_closure(net, d, 0)[0]
                    seeds = iter(range(1, 10**9))

                    def draw():
                        return fixed if points == "fixed" else poisson_closure(net, d, next(seeds))[0]

                    if method == "LM":
                        opt, steps = fl.LevenbergMarquardt(net), 0
                        sync("cuda")
                        start = time.perf_counter()
                        while time.perf_counter() - start < budget:
                            opt.step(draw())  # ends with a synchronisation
                            steps += 1
                        out = {"final_damping": opt.damping}
                    else:
                        device = torch.device("cuda")
                        steps = train_adam(net.parameters(), draw, budget, 1e-3, device, lambda *_: None)
                        out = {"lr": 1e-3}
                    # Disjoint from the fixed seed 0 and fresh seeds 1 through 10**9 - 1.
                    notes["test_seed"] = 10**9
                    with torch.no_grad():
                        test = torch.rand(
                            20000,
                            d,
                            device="cuda",
                            generator=torch.Generator("cuda").manual_seed(notes["test_seed"]),
                        )
                        exact = ridge(test)
                        out["rel_l2"] = relative_l2(net(test), exact)
                        out["loss_on_fixed_points"] = sum(b.square().mean().item() for b in fixed())
                    return {"steps": steps, "budget_s": budget, **out}

                board.run("S8", f"d={d} {method} {points} points, {budget:g} s", race, **info)


def centered_draw(net, d: int, g: torch.Generator, interior=256, boundary=1792) -> Callable:
    """Fresh points for the problem of :func:`poisson_closure` on the cube ``[-1/2, 1/2]^d``.

    The Laplacian needs one direction per coordinate, so points on the boundary are much cheaper.
    """
    x = torch.rand(interior, d, device="cuda", generator=g) - 0.5
    xb = torch.rand(boundary, d, device="cuda", generator=g) - 0.5
    face = torch.randint(0, d, (boundary, 1), device="cuda", generator=g)
    side = torch.randint(0, 2, (boundary, 1), device="cuda", generator=g).to(xb) - 0.5
    xb = xb.scatter(1, face, side)
    f, ub = ridge(x + 0.5), ridge(xb + 0.5)

    def closure():
        lap = fl.forward_laplacian(net, x, grad=False).lap
        return [lap / OMEGA**2 + f, 3.0 * (net(xb) - ub)]

    return closure


LM_PRESETS = {
    "K-FAC-CG default": {"solver": "cg", "min_damping": 1e-9},
    "K-FAC-CG 8 iterations": {
        "solver": "cg",
        "min_damping": 1e-9,
        "cg_max_iters": 8,
        "tolerance": 0.05,
        "cg_kfac_damping": 1.0,
    },
    "Woodbury tolerance=1e-3": {"tolerance": 1e-3},  # the solver that solver="auto" takes here
}


def centered_race(notes: dict, d: int, method: str, setting, budget: float, seed=0) -> dict:
    """Relative test error at some times of a run of ``budget`` seconds, drawing points included."""
    net = mlp([d, 128, 128, 1], "cuda", seed=seed)
    g = torch.Generator("cuda").manual_seed(seed)
    z = torch.rand(20000, d, device="cuda", generator=torch.Generator("cuda").manual_seed(54321))
    exact, z = ridge(z), z - 0.5
    marks = [m for m in (1.0, 3.0, 5.0, 10.0, 15.0) if m <= budget]
    if method == "LM":
        opt, block = fl.LevenbergMarquardt(net, **LM_PRESETS[setting]), 1
    else:
        opt, block = torch.optim.Adam(net.parameters(), lr=setting, fused=True), 10
    steps = accepted = trials = 0
    elapsed = 0.0
    with peak("cuda", notes):
        while elapsed < budget:
            sync("cuda")
            start = time.perf_counter()
            if method == "Adam":
                decay = 0.5 * (1 + math.cos(math.pi * min(elapsed / budget, 1.0)))
                opt.param_groups[0]["lr"] = setting * (0.01 + 0.99 * decay)
            for _ in range(block):
                closure = centered_draw(net, d, g)
                if method == "LM":
                    info = opt.step(closure)
                    accepted, trials = accepted + info.accepted, trials + info.trials
                else:
                    loss = sum(b.square().mean() for b in closure())
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                steps += 1
            sync("cuda")
            elapsed += time.perf_counter() - start
            while marks and elapsed >= marks[0]:  # off the clock
                with torch.no_grad():
                    notes[f"rel_l2_{marks.pop(0):g}s"] = relative_l2(net(z), exact)
    out = {"params": sum(p.numel() for p in net.parameters()), "steps": steps, "budget_s": budget}
    if method == "LM":
        out.update(accept_rate=accepted / steps, trials=trials, final_damping=opt.damping)
    out["rel_l2"] = notes[f"rel_l2_{budget:g}s"]
    return out


def case_s8_centered(board: Board, budget=15.0) -> None:
    for d in (20, 100):
        info = {"device": "cuda", "dtype": "float32", "d": d, "points": 2048}
        for interior, boundary in ((1536, 512), (24576, 8192)):

            def cost(notes, d=d, interior=interior, boundary=boundary):
                net = mlp([d, 128, 128, 1], "cuda")
                chunks = poisson_closure(net, d, 0, interior, boundary)[1]
                opt = fl.LevenbergMarquardt(net, solver="cg")
                notes["params"] = opt.num_params
                with peak("cuda", notes), stopwatch("cuda", notes, "first_step_ms"):
                    opt.step_chunked(chunks)
                out = measure(lambda: opt.step_chunked(chunks), "cuda", budget=0.5)
                return {**out, "peak_mib": max(out["peak_mib"], notes["peak_mib"])}

            points = interior + boundary
            board.run("S8", f"d={d} step_chunked cg N={points}", cost, **{**info, "points": points})
        for preset in LM_PRESETS:

            def lm(notes, d=d, preset=preset):
                return centered_race(notes, d, "LM", preset, budget)

            board.run("S8", f"d={d} centered {preset}", lm, **info)
        rows = []
        for lr in (3e-4, 1e-3, 3e-3, 1e-2):

            def adam(notes, d=d, lr=lr):
                return centered_race(notes, d, "Adam", lr, budget)

            rows.append(board.run("S8", f"d={d} centered Adam lr={lr:g}", adam, lr=lr, **info))
        errors = [row.get("rel_l2", math.inf) for row in rows]
        best = min(range(len(rows)), key=errors.__getitem__)
        board.run(
            "S8",
            f"d={d} centered best Adam",
            lambda notes, e=errors[best], lr=rows[best]["lr"]: {"rel_l2": e, "best_lr": lr},
            **info,
        )


# -- S9: default settings over seeds ----------------------------------------------
class OscillatorRing:
    """Ground state of ``D`` oscillators coupled to their neighbours on a ring.

    ``u = log psi`` solves ``(lap u + |grad u|^2) / 2 + E0 - V = 0`` with solution
    ``u = -x^T Omega x / 2``, where ``Omega`` is circulant with eigenvalues ``omega_k``.
    """

    def __init__(self, size=100, g=1.0, device="cpu"):
        k = torch.arange(size, dtype=torch.float64)
        omega = torch.sqrt(1 + 4 * g * torch.sin(math.pi * k / size) ** 2)
        phase = 2 * math.pi / size * ((k[:, None] - k) % size)
        self.size, self.g, self.energy = size, g, 0.5 * omega.sum().item()
        Omega = torch.einsum("k,kmn->mn", omega, torch.cos(k[:, None, None] * phase)) / size
        self.Omega = Omega.to(device)
        # Points are drawn from psi^2, a Gaussian with covariance (2 Omega)^-1.
        self.root = torch.linalg.cholesky(torch.linalg.inv(2 * Omega))

    def sample(self, n: int, seed: int) -> torch.Tensor:
        z = torch.randn(n, self.size, dtype=torch.float64, generator=torch.Generator().manual_seed(seed))
        return (z @ self.root.mT).to(self.Omega.device)  # the same points on every device

    def potential(self, x):
        return 0.5 * x.square().sum(1) + 0.5 * self.g * (x - x.roll(-1, 1)).square().sum(1)

    def exact(self, x):
        """``u``, its gradient and its Laplacian."""
        grad = -(x @ self.Omega)
        return 0.5 * (x * grad).sum(1), grad, -self.Omega.trace().expand(len(x))

    def residual(self, x, grad, lap):
        return 0.5 * (lap + grad.square().sum(1)) + self.energy - self.potential(x)

    @staticmethod
    def pair_sum(phi, x):
        """``sum_i phi(x_i, x_{i+1})`` with gradient and Laplacian, from two directions per pair.

        Mixed derivatives of ``phi`` are off-diagonal in ``x``, so they do not enter.
        """
        out = fl.forward_laplacian(phi, torch.stack([x, x.roll(-1, 1)], -1))
        g = out.grad[:, :, 0]
        return out.value.sum((1, 2)), g[..., 0] + g[..., 1].roll(1, 1), out.lap.sum((1, 2))

    def floor(self, x) -> tuple[float, float]:
        """Least errors in ``u`` and ``grad u`` that a sum over neighbouring pairs allows.

        ``Omega`` also couples distant sites. For Gaussian points the best pair function of a
        quadratic form is itself quadratic, and by symmetry it has two coefficients.
        """
        u, grad, _ = self.exact(x)
        near = x.roll(-1, 1)
        values = torch.stack([x.square().sum(1), (x * near).sum(1)], 1)
        slopes = torch.stack([2 * x, near + x.roll(1, 1)], -1).reshape(-1, 2)
        errors = []
        for basis, target in ((values - values.mean(0), u - u.mean()), (slopes, grad.reshape(-1))):
            fit = basis @ torch.linalg.lstsq(basis, target[:, None]).solution[:, 0]
            errors.append(relative_l2(fit, target))
        return errors[0], errors[1]


def soliton(z: torch.Tensor, c=1.0) -> torch.Tensor:
    """Real and imaginary part of ``sech(x - c t) exp(i (c x + (1 - c^2) t / 2))``."""
    x, t = z[:, 0], z[:, 1]
    envelope, phase = 1 / torch.cosh(x - c * t), c * x + 0.5 * (1 - c**2) * t
    return torch.stack([envelope * torch.cos(phase), envelope * torch.sin(phase)], 1)


def nls_residual(psi, dt, dxx):
    return 1j * dt + 0.5 * dxx + psi.abs().square() * psi


def _check_exact(residual: torch.Tensor, limit=1e-11) -> float:
    error = residual.detach().abs().max().item()
    if not error < limit:
        raise ValueError(f"the residual of the exact solution is {error:.1e}")
    return error


def over_seeds(board: Board, name: str, run: Callable, metric: str, limit: float, case="S9", **info) -> None:
    """One row per seed and one that counts the seeds with ``metric`` below ``limit``."""
    rows = [
        board.run(case, f"{name} seed={seed}", lambda notes, seed=seed: run(seed), seed=seed, **info)
        for seed in range(3)
    ]
    errors = [row.get(metric, math.inf) for row in rows]
    converged = sum(math.isfinite(e) and e < limit for e in errors)
    summary = {"metric": metric, "limit": limit, "median": statistics.median(errors), "worst": max(errors)}
    board.run(case, f"{name} summary", lambda notes: {**summary, "converged_seeds": f"{converged}/3"}, **info)


def case_s9(board: Board, device: str, steps=60) -> None:
    with default_dtype(torch.float64):
        ring = OscillatorRing(device=device)
        test = ring.sample(4096, 10**6)
        floor_u, floor_grad = ring.floor(test)

        def check_ring(notes):
            _, grad, lap = ring.exact(test)
            out = {"exact_residual": _check_exact(ring.residual(test, grad, lap)), "energy": ring.energy}
            phi, x = mlp([2, 16, 16, 1], device), test[:8]
            nearby = [*range(1, ring.size), 0]

            def full(z):  # the same function with one direction for each of the D coordinates
                return phi(torch.stack([z, z[:, nearby]], -1)).sum(-1).sum(-1, keepdim=True)

            _, grad, lap = ring.pair_sum(phi, x)
            reference = fl.forward_laplacian(full, x)
            out["pair_grad_error"] = relative_l2(grad, reference.grad[:, 0])
            out["pair_lap_error"] = relative_l2(lap, reference.lap[:, 0])
            if not max(out["pair_grad_error"], out["pair_lap_error"]) < 1e-11:
                raise ValueError(f"the pair form disagrees with the full Laplacian: {out}")
            return {**out, "pair_floor_u": floor_u, "pair_floor_grad": floor_grad}

        board.run("S9", "QM100 exact solution", check_ring, device=device, dtype="float64", d=ring.size)

        def ring_run(seed):
            phi, x = mlp([2, 16, 16, 1], device, seed=seed), ring.sample(512, seed)

            def closure():
                _, grad, lap = ring.pair_sum(phi, x)
                return ring.residual(x, grad, lap)

            out = train(fl.LevenbergMarquardt(phi), lambda i: closure, steps, device)
            with torch.no_grad():
                (u, grad, _), (v, dv, _) = ring.pair_sum(phi, test), ring.exact(test)
                out["rel_l2"] = relative_l2(u - u.mean(), v - v.mean())  # u is fixed up to a constant
                out["rel_l2_grad"] = relative_l2(grad, dv)
            return out

        # The ansatz cannot reach zero error, so convergence is judged against its floor.
        info = {"device": device, "dtype": "float64", "points": 512, "d": ring.size}
        over_seeds(board, "QM100", ring_run, "rel_l2_grad", 1.25 * floor_grad, **info)

        def check_soliton(notes):
            z = torch.rand(512, 2) * torch.tensor([12.0, 1.0]) - torch.tensor([6.0, 0.0])
            y, grad, lap = autograd_derivatives(soliton, z, [0])
            psi, dt = (torch.view_as_complex(t.contiguous()) for t in (y, grad[..., 1]))
            dxx = torch.view_as_complex(lap.contiguous())
            return {"exact_residual": _check_exact(nls_residual(psi, dt, dxx))}

        board.run("S9", "NLS exact solution", check_soliton, device="cpu", dtype="float64", d=2)

        def soliton_run(seed):
            net = mlp([2, 32, 32, 2], "cpu", seed=seed)
            g = torch.Generator().manual_seed(seed)
            size, corner = torch.tensor([12.0, 1.0]), torch.tensor([6.0, 0.0])
            x, x0, xb = (torch.rand(n, 2, generator=g) * size - corner for n in (1024, 128, 64))
            x0[:, 1] = 0
            xb[:32, 0], xb[32:, 0] = -6, 6
            grid = torch.cartesian_prod(torch.linspace(-6, 6, 201), torch.linspace(0, 1, 21))

            def closure():
                out = fl.forward_laplacian(net, x, dims=[0], complex_output=True)
                pde = nls_residual(out.value, out.grad[..., 1], out.lap)
                return {"pde": pde, "ic": net(x0) - soliton(x0), "bc": net(xb) - soliton(xb)}

            out = train(fl.LevenbergMarquardt(net), lambda i: closure, steps, "cpu")
            with torch.no_grad():
                out["rel_l2"] = relative_l2(net(grid), soliton(grid))
            return out

        info = {"device": "cpu", "dtype": "float64", "points": 1216, "d": 2}
        over_seeds(board, "NLS soliton", soliton_run, "rel_l2", 1e-2, **info)


# -- S10: Black-Scholes for many correlated assets ----------------------------------
def normal_cdf(z):
    """Works on tensors and jets."""
    x = z if torch.is_tensor(z) else z.value
    cdf = 0.5 * torch.erfc(-x / math.sqrt(2))
    if torch.is_tensor(z):
        return cdf
    pdf = torch.exp(-0.5 * x.square()) / math.sqrt(2 * math.pi)
    return z.apply(cdf, pdf, -x * pdf)


class Basket:
    """A call of strike one on the geometric mean of ``d`` correlated assets.

    ``V(y, tau)`` of log-prices and time to maturity solves
    ``V_tau = tr(A hess V) / 2 + b . grad V - rate V``. The mean log-price is Gaussian, so the price is
    that of an option on one asset. ``rank`` limits the number of common factors in ``A = F F^T``.
    """

    rate = 0.04

    def __init__(self, d: int, rank: int | None, device: str):
        kind = {"device": device, "dtype": torch.float64}
        s, q = torch.linspace(0.15, 0.35, d, **kind), torch.linspace(0.01, 0.025, d, **kind)
        if rank is None:
            self.F = torch.linalg.cholesky(0.3 * s[:, None] * s + 0.7 * torch.diag(s.square()))
        else:
            raw = torch.rand(d, rank, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
            self.F = s[:, None] * F.normalize(raw.to(device), dim=1)
        self.d, self.A = d, self.F @ self.F.mT
        self.b = self.rate - q - 0.5 * self.A.diagonal()
        # Time is one more coordinate without noise, along which the drift is -1.
        self.sigma, self.drift = F.pad(self.F, (0, 0, 0, 1)), torch.cat([self.b, self.b.new_tensor([-1.0])])

    def exact(self, X):
        m, tau = X[:, : self.d].sum(-1, keepdim=True) / self.d, X[:, self.d :]
        mu, v = self.b.mean().item(), self.A.mean().item()
        h = torch.sqrt(tau * v)
        d2 = (m + tau * mu) / h
        grown = torch.exp(m + tau * (mu + 0.5 * v)) * normal_cdf(d2 + h)
        return torch.exp(-self.rate * tau) * (grown - normal_cdf(d2))

    def full(self, net, X):
        """The residual with ``A`` as a matrix; one direction for every coordinate."""
        V, grad, L = fl.forward_operator(net, X, A=self.A, drift=self.b, dims=range(self.d))
        return grad[:, :, self.d] - L + self.rate * V

    def factored(self, net, X):
        """The same with one direction for every column of ``F``, and no gradient."""
        V, _, L = fl.forward_operator(net, X, sigma=self.sigma, drift=self.drift, grad=False)
        return self.rate * V - L

    def sample(self, n: int, g: torch.Generator, tau: float | None = None, wall=False) -> torch.Tensor:
        """Log-prices with a mean in [-0.7, 0.7]; ``wall`` puts the mean near its ends at -0.5 and 0.5."""
        kind = {"device": self.F.device, "dtype": torch.float64, "generator": g}
        common = torch.rand(n, 1, **kind) - 0.5
        common = common.sign() * 0.5 if wall else common
        y = common + 0.4 * (torch.rand(n, self.d, **kind) - 0.5)
        t = 0.01 + 0.99 * torch.rand(n, 1, **kind)
        return torch.cat([y, t if tau is None else torch.full_like(t, tau)], 1)


def case_s10(board: Board, devices: list[str], steps=100) -> None:
    big = "cuda" if "cuda" in devices else "cpu"
    for d in (10, 100):
        for rank in (None, 5):
            label = f"BS{d} {'full covariance' if rank is None else f'rank {rank}'}"

            def check(notes, d=d, rank=rank):
                with default_dtype(torch.float64):
                    basket = Basket(d, rank, "cpu")
                    X = basket.sample(256, torch.Generator().manual_seed(1))
                    out = {"residual_full": _check_exact(basket.full(basket.exact, X), 1e-14)}
                    out["residual_factored"] = _check_exact(basket.factored(basket.exact, X), 1e-14)
                    net = mlp([d + 1, 32, 32, 1], "cpu")
                    out["net_disagreement"] = relative_l2(basket.factored(net, X), basket.full(net, X))
                    return out

            board.run("S10", f"{label} exact solution", check, device="cpu", dtype="float64", d=d)

        for device in devices:

            def speed(notes, d=d, device=device):
                with default_dtype(torch.float64), torch.no_grad():
                    basket, n = Basket(d, 5, device), 256 if device == "cpu" else 2048
                    net = mlp([d + 1, 128, 128, 1], device)
                    X = basket.sample(n, torch.Generator(device).manual_seed(1))
                    out = {"points_used": n}
                    for name in ("full", "factored"):
                        residual = getattr(basket, name)
                        cost = measure(lambda f=residual: f(net, X), device)
                        out.update({f"{name}_{k}": v for k, v in cost.items()})
                    out["speedup"] = out["full_ms"] / out["factored_ms"]
                    return out

            name = f"BS{d} residual, A against rank-5 factor"
            board.run("S10", name, speed, device=device, dtype="float64", d=d)

        for rank, form in ((None, "full"), (5, "full"), (5, "factored")):

            def fit(notes, d=d, rank=rank, form=form):
                with default_dtype(torch.float64):
                    basket, net = Basket(d, rank, big), mlp([d + 1, 64, 64, 1], big)
                    g = torch.Generator(big).manual_seed(0)
                    residual = getattr(basket, form)

                    def closure_at(i):
                        x, x0 = basket.sample(768, g), basket.sample(512, g, tau=0.01)
                        xb = basket.sample(256, g, wall=True)
                        u0, ub = basket.exact(x0), basket.exact(xb)
                        return lambda: [residual(net, x), 10 * (net(x0) - u0), 10 * (net(xb) - ub)]

                    opt = fl.LevenbergMarquardt(net, tolerance=1e-3)
                    notes["params"] = opt.num_params
                    out = train(opt, closure_at, steps, big)
                    X = basket.sample(20000, torch.Generator(big).manual_seed(1))
                    with torch.no_grad():
                        out["rel_l2"] = relative_l2(net(X), basket.exact(X))
                    return out

            name = f"BS{d} LM {'full covariance' if rank is None else f'rank {rank}'}, {form}"
            board.run("S10", name, fit, device=big, dtype="float64", d=d, points=1536)


# -- S11: incompressible Navier-Stokes ------------------------------------------------
NU = 0.03


def taylor_green(X):
    """Decaying vortices in the plane, ``(u, v, p)`` of ``(x, y, t)``."""
    x, y, t = X[:, 0:1], X[:, 1:2], X[:, 2:3]
    decay = torch.exp(-2 * NU * t)
    return torch.cat(
        [
            torch.sin(x) * torch.cos(y) * decay,
            -torch.cos(x) * torch.sin(y) * decay,
            0.25 * (torch.cos(2 * x) + torch.cos(2 * y)) * decay**2,
        ],
        -1,
    )


def ethier_steinman(X, a=0.7, omega=1.2):
    """The exact solution of Ethier and Steinman (1994), ``(u, v, w, p)`` of ``(x, y, z, t)``."""
    x, y, z, t = (X[:, i : i + 1] for i in range(4))

    def component(x, y, z):
        waves = torch.exp(a * x) * torch.sin(a * y + omega * z)
        waves = waves + torch.exp(a * z) * torch.cos(a * x + omega * y)
        return -a * torch.exp(-NU * omega**2 * t) * waves

    U = torch.cat([component(x, y, z), component(y, z, x), component(z, x, y)], -1)
    # A Beltrami flow: vorticity and velocity are parallel, so the pressure is that of Bernoulli.
    return torch.cat([U, -0.5 * (U**2).sum(-1, keepdim=True)], -1)


def navier_stokes(net, X, d: int) -> torch.Tensor:
    """Continuity and ``d`` momentum equations at every point."""
    U, G, L = fl.forward_laplacian(net, X, dims=range(d))
    D = G[:, :d, :d]
    advection = (D @ U[:, :d, None]).squeeze(-1)
    momentum = G[:, :d, d] + advection + G[:, d, :d] - NU * L[:, :d]
    return torch.cat([D.diagonal(dim1=1, dim2=2).sum(1, keepdim=True), momentum], 1)


def case_s11(board: Board, devices: list[str], steps=100) -> None:
    big = "cuda" if "cuda" in devices else "cpu"
    flows = {"Taylor-Green 2-D": (taylor_green, 2), "Ethier-Steinman 3-D": (ethier_steinman, 3)}
    for name, (flow, d) in flows.items():

        def problem(net, device, seed=0, d=d, flow=flow, n=1024, nb=256):
            g = torch.Generator(device).manual_seed(seed)

            def points(m):
                X = 2 * torch.rand(m, d + 1, device=device, generator=g) - 1
                return torch.cat([X[:, :d], 0.5 * (X[:, d:] + 1)], 1)

            x, xb, x0, xp = points(n), points(nb), points(nb), points(64)
            face = torch.randint(0, d, (nb, 1), device=device, generator=g)
            xb = xb.scatter(1, face, 2 * torch.randint(0, 2, (nb, 1), device=device, generator=g).to(xb) - 1)
            x0[:, d], xp[:, :d] = 0, 0
            ub, u0, p = flow(xb)[:, :d], flow(x0)[:, :d], flow(xp)[:, d:]

            def closure():
                return {
                    "pde": navier_stokes(net, x, d),
                    "bc": 3 * (net(xb)[:, :d] - ub),
                    "ic": 3 * (net(x0)[:, :d] - u0),
                    # The pressure is determined up to a function of time: fix it at the origin.
                    "gauge": net(xp)[:, d:] - p,
                }

            return closure, points

        def check(notes, d=d, flow=flow):
            with default_dtype(torch.float64):
                X = 2 * torch.rand(1024, d + 1, generator=torch.Generator().manual_seed(0)) - 1
                X[:, d] = 0.5 * (X[:, d] + 1)
                r = navier_stokes(flow, X, d).abs().amax(0).tolist()
                y, grad, lap = autograd_derivatives(flow, X[:64], list(range(d)))
                out = fl.forward_laplacian(flow, X[:64], dims=range(d))
                parts = dict(zip(["continuity", "x", "y", "z"], r, strict=False))
                if not max(r) < 1e-14:
                    raise ValueError(f"the residual of the exact solution is {parts}")
                pairs = ((out.value, y), (out.grad, grad), (out.lap, lap))
                return {**parts, "autograd_disagreement": max(relative_l2(a, b.detach()) for a, b in pairs)}

        board.run("S11", f"{name} exact solution", check, device="cpu", dtype="float64", d=d)
        sizes = [d + 1, 48, 48, d + 1]
        for device in devices:

            def jacobian(notes, sizes=sizes, device=device, problem=problem):
                with default_dtype(torch.float64):
                    net = mlp(sizes, device)
                    closure, _ = problem(net, device)
                    opt = fl.LevenbergMarquardt(net)
                    r, _ = opt.linearize(closure)
                    out = {"params": opt.num_params, "rows": r.numel(), "jacobian_mode": opt.jacobian}
                    cost = measure(lambda: opt.linearize(closure), device)
                    return {**out, **{f"jacobian_{k}": v for k, v in cost.items()}}

            board.run("S11", f"{name} Jacobian", jacobian, device=device, dtype="float64", points=1024)

        def fit(notes, sizes=sizes, d=d, flow=flow, problem=problem):
            with default_dtype(torch.float64):
                net = mlp(sizes, big)
                closure, points = problem(net, big)
                out = train(fl.LevenbergMarquardt(net), lambda i: closure, steps, big)
                X = points(20000)
                with torch.no_grad():
                    pred, exact = net(X), flow(X)
                    out["rel_l2_velocity"] = relative_l2(pred[:, :d], exact[:, :d])
                    out["rel_l2_pressure"] = relative_l2(pred[:, d], exact[:, d])
                return out

        board.run("S11", f"{name} LM", fit, device=big, dtype="float64", points=1024, d=d)


# -- driver ---------------------------------------------------------------------
def _clean(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clean(v) for v in value]
    return value


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cases", nargs="+", default=list(CASES), help="e.g. S1 S6 S6b; S6 means S6a to S6e")
    default = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
    p.add_argument("--devices", nargs="+", default=default, choices=["cpu", "cuda"])
    p.add_argument("--out", nargs="?", const=str(DEFAULT_OUT), default=None, help="write the rows as JSON")
    args = p.parse_args()
    wanted = {c for c in CASES if any(c == s or c.rstrip("abcde") == s for s in args.cases)}
    unknown = [s for s in args.cases if not any(s in (c, c.rstrip("abcde")) for c in CASES)]
    if unknown:
        p.error(f"unknown cases {unknown}; choose from {list(CASES)}")
    big = "cuda" if "cuda" in args.devices else "cpu"
    if big == "cpu":
        print("no CUDA device selected: S2, S3, S8 and the GPU part of S4 are skipped", flush=True)

    env = environment()
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(MEMORY_FRACTION)
        env["gpu_memory_cap_mib"] = MEMORY_FRACTION * torch.cuda.get_device_properties(0).total_memory / 2**20
    board = Board()
    runners: dict[str, Callable[[], None]] = {
        "S1": lambda: case_s1(board, args.devices),
        "S2a": lambda: case_s2(board, 1024, "S2a") if big == "cuda" else None,
        "S2b": lambda: case_s2(board, 8192, "S2b") if big == "cuda" else None,
        "S3": lambda: case_s3(board) if big == "cuda" else None,
        "S4": lambda: case_s4(board, args.devices),
        "S5": lambda: case_s5(board, args.devices),
        "S6a": lambda: case_s6a(board),
        "S6b": lambda: case_s6b(board, big),
        "S6c": lambda: case_s6c(board),
        "S6d": lambda: case_s6d(board),
        "S6e": lambda: case_s6e(board, big),
        "S7": lambda: case_s7(board),
        "S8": lambda: (case_s8(board), case_s8_centered(board)) if big == "cuda" else None,
        "S9": lambda: case_s9(board, big),
        "S10": lambda: case_s10(board, args.devices),
        "S11": lambda: case_s11(board, args.devices),
    }
    start = time.perf_counter()
    for case in CASES:
        if case in wanted:
            print(f"\n== {case} ==", flush=True)
            runners[case]()
    total = time.perf_counter() - start
    statuses: dict[str, int] = {}
    for row in board.rows:
        statuses[row["status"]] = statuses.get(row["status"], 0) + 1
    print(f"\n{len(board.rows)} rows in {total:.0f} s: {statuses}")
    if args.out:
        env.update(
            cases=sorted(wanted), devices=args.devices, total_seconds=round(total, 1), statuses=statuses
        )
        out = Path(args.out).resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(_clean({"environment": env, "rows": board.rows}), indent=1)
        out.write_text(text + "\n", encoding="utf-8")
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
