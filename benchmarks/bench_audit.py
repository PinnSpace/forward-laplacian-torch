"""Recheck the README workloads. Run from a Git checkout with the historical refs."""

import argparse
import copy
import functools
import gc
import importlib.util
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import bench
import torch

fl = bench.fl
ROOT = Path(__file__).resolve().parents[1]
median = statistics.median


def historical(ref):
    """Load only the tracked Python modules, without touching the working tree."""

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT)

    name = "baseline_" + ref.replace(".", "_")
    temp = tempfile.TemporaryDirectory()
    base = Path(temp.name)
    for file in git("ls-tree", "--name-only", ref + ":fltorch").decode().splitlines():
        if file.endswith(".py"):
            (base / file).write_bytes(git("show", ref + ":fltorch/" + file))
    spec = importlib.util.spec_from_file_location(name, base / "__init__.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    module._temp = temp
    spec.loader.exec_module(module)
    return module


def convergence(save):
    torch.set_default_dtype(torch.float64)
    versions = [("v0.1.1", historical("v0.1.1")), ("checkout", fl)]
    for problem, cfg in bench.PROBLEMS.items():
        device = cfg["device"]

        def use(lib):
            bench.helmholtz_4d.fl = bench.schrodinger_oscillator.fl = lib

        for _, lib in versions:
            use(lib)
            bench.solve(problem, "lm", 0, device, 2)
        for seed in range(cfg["seeds"]):
            for label, lib in versions[:: 1 if seed % 2 == 0 else -1]:
                use(lib)
                result = bench.solve(problem, "lm", seed, device, cfg["steps"])
                save(dict(problem=problem, seed=seed, device=device, method=label, **result))
        use(fl)


def backward(net, lap):
    grads = torch.autograd.grad(lap.square().mean(), tuple(net.parameters())[:-1])
    return (lap.detach(), *grads)


@functools.lru_cache(None)
def capture_stream():
    return torch.cuda.Stream()


def graph_call(fn, *, collect=False):
    stream = capture_stream() if collect else torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    # Collection of a previous CUDA graph during capture invalidates the stream.
    if collect:
        gc.collect()
    enabled = gc.isenabled()
    try:
        gc.disable()
        with torch.cuda.graph(graph, stream=stream):
            outputs = fn()
    finally:
        if enabled:
            gc.enable()

    def run():
        graph.replay()
        return outputs

    return run


def check(actual, reference):
    errors = []
    for a, b in zip(actual, reference, strict=True):
        error = ((a - b).norm() / b.norm().clamp_min(1e-12)).item()
        if not error < 2e-4:
            raise ValueError(f"relative L2 error {error}")
        errors.append(error)
    return max(errors)


def measure(net, x, device, method, legacy, reference):
    def sync():
        if device == "cuda":
            torch.cuda.synchronize()

    if device == "cuda":
        torch.cuda.empty_cache()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
    sync()
    start = time.perf_counter()
    name = method.removesuffix("_graph")
    if name == "api":
        fn = fl.capture_laplacian(net, x, grad=False, fused=True)

    def run():
        if name == "api":
            lap = fn(x).lap[:, 0]
        elif name == "legacy":
            lap = legacy.forward_laplacian(net, x).lap[:, 0]
        elif name == "fused":
            lap = fl.forward_laplacian(net, x, grad=False, fused=True).lap[:, 0]
        else:
            lap = bench.laplacian(name, net, x, True)
        return backward(net, lap)

    call = graph_call(run, collect=True) if method.endswith("_graph") else run
    sync()
    setup = 1000 * (time.perf_counter() - start)
    actual = call()
    err = check(actual, reference)
    del actual
    for _ in range(3):
        call()
    sync()
    times = []
    for _ in range(15):
        start = time.perf_counter()
        call()
        sync()
        times.append(1000 * (time.perf_counter() - start))
    peak = None if device == "cpu" else (torch.cuda.max_memory_allocated() - base) / 2**20
    return dict(
        ms=median(times),
        min_ms=min(times),
        max_ms=max(times),
        peak_mib=peak,
        setup_ms=setup,
        max_rel=err,
        samples=times,
    )


def derivatives(save):
    torch.set_default_dtype(torch.float32)
    legacy = historical("6ac49e2")
    for device, n in [("cuda", 1024), ("cuda", 16384), ("cpu", 1024)]:
        for i, d in enumerate(bench.DIMS):
            torch.manual_seed(0)
            net = fl.mlp([d, 64, 64, 64, 64, 1]).to(device)
            x = torch.randn(n, d, device=device)
            reference = backward(net, fl.forward_laplacian(net, x).lap[:, 0])
            methods = ["legacy", *bench.METHODS]
            if device == "cuda":
                methods += [
                    "fused",
                    "api",
                    "forward_graph",
                    "fused_graph",
                    "autograd_graph",
                    "func_hessian_graph",
                    "func_fwdrev_graph",
                ]
                # Check all output channels, including the optional full gradient, separately.
                with torch.no_grad():
                    check(fl.forward_laplacian(net, x, fused=True), fl.forward_laplacian(net, x))
            for method in methods[i:] + methods[:i]:
                print(device, n, d, method, flush=True)
                result = measure(copy.deepcopy(net), x, device, method, legacy, reference)
                save(dict(device=device, points=n, d=d, method=method, **result))


def linear(save):
    # Reuse the README code but redirect all saves, preserving the original measurements.
    from types import SimpleNamespace

    bench.save = lambda name, env, rows: [save(dict(workload=name, **r)) for r in rows]
    bench.bench_lm_step(SimpleNamespace(devices=["cuda", "cpu"]))
    bench.bench_chunked(SimpleNamespace(devices=["cuda"]))


def replay_adam(params, make_residuals, seconds, lr, device, log):
    """Same cosine decay and fresh batches as examples/common.py. Capture sampling too."""
    import math

    from common import Stopwatch, mean_square

    watch = Stopwatch(device)
    with watch:
        opt = torch.optim.Adam(params, lr=lr, fused=True)

        def backward_batch():
            opt.zero_grad(set_to_none=True)
            loss = mean_square(make_residuals()())
            loss.backward()
            return loss.detach()

        replay = graph_call(backward_batch)
    steps = 0
    while not steps or watch.elapsed < seconds:
        with watch:
            for _ in range(10):
                loss = replay()
                opt.step()
            steps += 10
        phase = min(1.0, watch.elapsed / seconds)
        opt.param_groups[0]["lr"] = lr * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * phase)))
        log(watch, loss.item())
    return steps


def hybrid_adam(params, make_residuals, seconds, lr, device, log, *, stages):
    """Switch halfway through each budget. Keep the L-BFGS objective fixed."""
    from common import Stopwatch, mean_square, train_adam

    params = list(params)
    gpu = device.type == "cuda"
    train = replay_adam if gpu else functools.partial(train_adam, every=5)
    watch = Stopwatch(device)

    def adam_log(timer, loss):
        watch.elapsed = timer.elapsed
        log(watch, loss)

    first = train(params, make_residuals, seconds / 2, lr, device, adam_log)
    switch = watch.elapsed
    with watch:
        objective = make_residuals()
        opt = torch.optim.LBFGS(
            params,
            lr=1.0,
            max_iter=1,
            history_size=100,
            tolerance_grad=1e-12,
            tolerance_change=1e-14,
            line_search_fn="strong_wolfe",
        )

        def backward():
            opt.zero_grad(set_to_none=True)
            loss = mean_square(objective())
            loss.backward()
            return loss.detach()

        evaluate = graph_call(backward) if gpu else backward

    count = calls = 0

    def closure():
        nonlocal calls
        calls += 1
        return evaluate().clone()

    while count == 0 or watch.elapsed < seconds:
        with watch:
            loss = opt.step(closure)
        count += 1
        if count % 10 == 0:
            log(watch, loss.item())
    if count % 10:
        log(watch, loss.item())
    stages.append(
        dict(
            adam_seconds=switch,
            adam_steps=first,
            lbfgs_seconds=watch.elapsed - switch,
            lbfgs_steps=count,
            evaluations=calls,
        )
    )
    return first + count


def adam(save, method="adam-forward", hybrid=False):
    from unittest.mock import patch

    from common import train_adam

    torch.set_default_dtype(torch.float64)
    results = bench.load("audit_convergence")["rows"]
    if method == "adam-autograd":
        results += bench.load("audit_more_seeds")["rows"]
    for problem, cfg in bench.PROBLEMS.items():
        device = cfg["device"]
        example = bench.helmholtz_4d if problem == "helmholtz-4d" else bench.schrodinger_oscillator
        lm = [r for r in results if r["method"] == "checkout" and r["problem"] == problem]
        assert len(lm) == (3 if method == "adam-autograd" else cfg["seeds"])

        stages = []

        def run(seed, lr, budget, role, factor=1, problem=problem, device=device, stages=stages):
            stages.clear()
            result = bench.solve(problem, method, seed, device, 0, budget, lr)
            save(
                dict(
                    problem=problem,
                    method="adam-lbfgs-autograd" if hybrid else method,
                    stages=stages.copy(),
                    device=device,
                    seed=seed,
                    lr=lr,
                    role=role,
                    factor=factor,
                    **result,
                )
            )
            return result["error"]

        trainer = replay_adam if device == "cuda" else train_adam
        if hybrid:
            trainer = functools.partial(hybrid_adam, stages=stages)
        with patch.object(example, "train_adam", trainer):
            # Warm up library startup, including optimizer initialization.
            bench.solve(
                problem,
                method,
                44,
                device,
                0,
                0.5 if example == bench.helmholtz_4d else [0.5] * 6,
                0.01,
            )
            budget = lm[0]["windows"]
            best = min((run(43, lr, budget, "validation"), lr) for lr in (0.003, 0.01, 0.03, 0.1))[1]
            for row in lm:
                run(row["seed"], best, row["windows"], "test")
            if problem == "helmholtz-4d" and method == "adam-forward":
                for row in lm:
                    run(row["seed"], 0.03, 5 * row["seconds"], "test", 5)


def more_seeds(save):
    """Extend the one-seed 2D table without changing its original sample."""
    from unittest.mock import patch

    torch.set_default_dtype(torch.float64)
    problem = "schrodinger-2d"
    example = bench.schrodinger_oscillator
    choices = [
        r for r in bench.load("audit_adam")["rows"] if r["problem"] == problem and r["role"] == "validation"
    ]
    assert len(choices) == 4
    lr = min(choices, key=lambda r: r["error"])["lr"]
    versions = [("v0.1.1", historical("v0.1.1")), ("checkout", fl)]
    for _, lib in versions:
        with patch.object(example, "fl", lib):
            bench.solve(problem, "lm", 0, "cuda", 2)
    with patch.object(example, "train_adam", replay_adam):
        bench.solve(problem, "adam-forward", 44, "cuda", 0, [0.5] * 6, lr)
    for seed in (1, 2):
        for method, lib in versions[:: -1 if seed == 1 else 1]:
            with patch.object(example, "fl", lib):
                row = bench.solve(problem, "lm", seed, "cuda", 60)
                if method == "checkout":
                    budget = row["windows"]
                save(dict(problem=problem, seed=seed, device="cuda", method=method, **row))
        with patch.object(example, "train_adam", replay_adam):
            row = bench.solve(problem, "adam-forward", seed, "cuda", 0, budget, lr)
            save(
                dict(
                    problem=problem,
                    seed=seed,
                    device="cuda",
                    method="adam",
                    role="test",
                    factor=1,
                    lr=lr,
                    **row,
                )
            )


def paths(save):
    """Isolate the last commit, alternating the order for each pair."""
    old = historical("bb2c9e7")
    torch.set_default_dtype(torch.float32)
    cases = [
        ("standard", 1024, [4, 64, 64, 64, 64, 1]),
        ("shallow", 1024, [32, 128, 1]),
        ("dense", 1024, [256, 32, 32, 32, 1]),
        ("partial", 2048, [100, 128, 128, 1]),
        ("factor", 2048, [100, 128, 128, 1]),
        ("full", 8192, [128, 32, 256, 1]),
    ]
    for device in ("cuda", "cpu"):
        for name, n, widths in cases:
            torch.manual_seed(0)
            net = fl.mlp(widths).to(device)
            x = torch.randn(n, widths[0], device=device)
            kwargs = {}
            if name == "dense":
                kwargs["A"] = torch.randn(widths[0], widths[0], device=device)
            if name == "factor":
                kwargs["sigma"] = torch.randn(n, widths[0], 5, device=device) / 5**0.5
            if name == "partial":
                kwargs["dims"] = range(5)

            def call(lib, name=name, net=net, x=x, kwargs=kwargs):
                op = lib.forward_operator if name in ("dense", "factor") else lib.forward_laplacian
                out = op(net, x, **kwargs)
                grad = torch.autograd.grad(sum(t.square().mean() for t in out), tuple(net.parameters()))
                return (*[t.detach() for t in out], *grad)

            err = check(call(fl), call(old))
            samples = [[], []]
            peaks = [0, 0]
            for i in range(18):
                for j in (i % 2, 1 - i % 2):
                    if device == "cuda":
                        torch.cuda.synchronize()
                        torch.cuda.reset_peak_memory_stats()
                        base = torch.cuda.memory_allocated()
                    start = time.perf_counter()
                    call((old, fl)[j])
                    if device == "cuda":
                        torch.cuda.synchronize()
                    elapsed = 1000 * (time.perf_counter() - start)
                    if i >= 3:
                        samples[j].append(elapsed)
                        if device == "cuda":
                            peaks[j] = max(peaks[j], (torch.cuda.max_memory_allocated() - base) / 2**20)
            before, after = map(median, samples)
            save(
                dict(
                    method=name,
                    widths=widths,
                    points=n,
                    device=device,
                    before=before,
                    after=after,
                    speedup=before / after,
                    peak_mib=peaks if device == "cuda" else None,
                    max_rel=err,
                    samples=samples,
                )
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    suites = {
        "more_seeds": more_seeds,
        "paths": paths,
        "adam": adam,
        "hybrid": lambda save: adam(save, "adam-autograd", hybrid=True),
        "autograd": lambda save: adam(save, "adam-autograd"),
        "linear": linear,
        "derivatives": derivatives,
        "convergence": convergence,
    }
    parser.add_argument("suite", choices=suites)
    args = parser.parse_args()
    torch.set_num_threads(8)
    bench.RESULTS = ROOT / "benchmarks" / "archive" / "audit"
    env = bench.environment()
    env["revision"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    print(env, flush=True)
    rows = []
    write = bench.save

    def save(row):
        rows.append(row)
        write("audit_" + args.suite, env, rows)
        print(
            {k: v for k, v in row.items() if k not in ("curve", "windows", "samples", "stages")}, flush=True
        )

    suites[args.suite](save)


if __name__ == "__main__":
    main()
