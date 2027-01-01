"""Benchmarks behind the numbers in README.md.

    python benchmarks/bench.py derivatives   # Laplacian time and peak memory over d
    python benchmarks/bench.py lm-step       # P x P against Woodbury step time
    python benchmarks/bench.py chunked       # step against step_chunked, time and memory
    python benchmarks/bench.py convergence   # Levenberg-Marquardt against Adam
    python benchmarks/bench.py report        # tables and figures from archive/legacy/

Each measuring command writes ``archive/legacy/<name>.json`` with raw numbers and a description
of the machine, including its load just before the run. Run them on an idle machine.
"""

from __future__ import annotations

import argparse
import functools
import json
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "archive" / "legacy"
sys.path[:0] = [str(ROOT.parent), str(ROOT.parent / "examples")]

import helmholtz_4d  # noqa: E402
import schrodinger_oscillator  # noqa: E402
from common import autograd_derivatives  # noqa: E402

import fltorch as fl  # noqa: E402

DIMS = (2, 4, 8, 16, 32)
WIDTH = 64
POINTS = {"cpu": (1024,), "cuda": (1024, 16384)}
METHODS = {
    "forward": "fltorch",
    "autograd": "double autograd",
    "func_hessian": "torch.func hessian",
    "func_fwdrev": "torch.func jvp of grad",
}


# -- environment --------------------------------------------------------------
def _nvidia_smi(fields: str) -> list[str] | None:
    try:
        cmd = ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"]
        out = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=20).stdout
        return [v.strip() for v in out.splitlines()[0].split(",")]
    except (OSError, subprocess.SubprocessError, IndexError):
        return None


def cpu_name() -> str:
    if sys.platform == "win32":
        import winreg

        path = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path) as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    if sys.platform.startswith("linux"):
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor()


def environment() -> dict:
    env = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "os": f"{platform.system()} {platform.release()}",
        "cpu": cpu_name(),
        "threads": torch.get_num_threads(),
        "date": time.strftime("%Y-%m-%d"),
    }
    try:
        import psutil

        env["cpu_load_percent"] = psutil.cpu_percent(interval=3)
    except ImportError:
        env["cpu_load_percent"] = None
    if torch.cuda.is_available():
        env["gpu"], env["cuda"] = torch.cuda.get_device_name(0), torch.version.cuda
        if smi := _nvidia_smi("utilization.gpu,memory.used"):
            env["gpu_load_percent"], env["gpu_memory_used_mib"] = map(float, smi)
    if (env["cpu_load_percent"] or 0) > 25 or env.get("gpu_load_percent", 0) > 25:
        print("WARNING: the machine is busy; timings will be unreliable", file=sys.stderr)
    return env


def save(name: str, env: dict, rows) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    text = json.dumps({"environment": env, "rows": rows}, indent=1)
    (RESULTS / f"{name}.json").write_text(text + "\n", encoding="utf-8")


def load(name: str):
    path = RESULTS / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


# -- measuring ----------------------------------------------------------------
def timed(fn, device: str, budget: float = 1.0, min_reps: int = 5) -> float:
    """Median seconds per call after warm-up."""

    def once():
        if device == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        fn()
        if device == "cuda":
            torch.cuda.synchronize()
        return time.perf_counter() - start

    for _ in range(3):
        once()
    times: list[float] = []
    while len(times) < min_reps or (sum(times) < budget and len(times) < 200):
        times.append(once())
    return statistics.median(times)


def peak_memory(fn, device: str) -> int:
    """Peak bytes allocated by PyTorch during ``fn``, on top of what was already live."""
    fn()
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        fn()
        return torch.cuda.max_memory_allocated() - base
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CPU], profile_memory=True, acc_events=True) as prof:
        fn()
    events = [e for e in prof.profiler.kineto_results.events() if e.name() == "[memory]"]
    live = peak = 0
    for e in sorted(events, key=lambda e: e.start_ns()):
        live += e.nbytes()
        peak = max(peak, live)
    return peak


def laplacian(method: str, net: nn.Module, x: torch.Tensor, train: bool) -> torch.Tensor:
    from torch.func import grad, hessian, jvp, vmap

    d = x.shape[1]
    if method == "forward":
        return fl.forward_laplacian(net, x).lap[:, 0]
    if method == "autograd":
        if train:
            return autograd_derivatives(net, x, list(range(d)))[2][:, 0]
        x = x.detach().requires_grad_(True)
        g = torch.autograd.grad(net(x).sum(), x, create_graph=True)[0]
        return sum(torch.autograd.grad(g[:, i].sum(), x, retain_graph=True)[0][:, i] for i in range(d))

    def scalar(p):
        return net(p.unsqueeze(0)).squeeze()

    if method == "func_hessian":
        return vmap(lambda p: hessian(scalar)(p).diagonal().sum())(x)
    eye = torch.eye(d, dtype=x.dtype, device=x.device)

    def trace(p):
        return vmap(lambda v: torch.dot(jvp(grad(scalar), (p,), (v,))[1], v))(eye).sum()

    return vmap(trace)(x)


def bench_derivatives(args) -> None:
    env, rows = environment(), []
    torch.set_default_dtype(torch.float32)
    cases = [(device, n) for device in args.devices for n in POINTS[device]]
    for device, n in cases:
        for d in DIMS:
            torch.manual_seed(0)
            net = fl.mlp([d, WIDTH, WIDTH, WIDTH, WIDTH, 1]).to(device)
            x = torch.randn(n, d, device=device)
            for mode in ("evaluate", "train"):
                reference = None
                for method in METHODS:
                    call = functools.partial(derivative_call, method, mode, net, x)
                    lap = call()
                    reference = lap if reference is None else reference
                    error = ((lap - reference).norm() / reference.norm()).item()
                    if error > 1e-4:
                        raise RuntimeError(f"{method} disagrees with forward: {error:.1e}")
                    ms, mib = 1e3 * timed(call, device), peak_memory(call, device) / 2**20
                    rows.append(
                        dict(device=device, points=n, d=d, mode=mode, method=method, ms=ms, peak_mib=mib)
                    )
                    print(f"{device} N={n} d={d} {mode} {method}: {ms:.2f} ms {mib:.1f} MiB", flush=True)
    env.update(width=WIDTH, hidden_layers=4, dtype="float32")
    save("derivatives", env, rows)


def derivative_call(method: str, mode: str, net: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Laplacian only (``evaluate``) or also d mean(lap^2) / d theta (``train``)."""
    if mode == "evaluate":
        net.requires_grad_(False)
        with torch.set_grad_enabled(method == "autograd"):
            return laplacian(method, net, x, False).detach()
    net.requires_grad_(True)
    lap = laplacian(method, net, x, True)
    params = list(net.parameters())[:-1]  # the last bias does not enter the Laplacian
    torch.autograd.grad(lap.square().mean(), params)
    return lap.detach()


def bench_lm_step(args) -> None:
    env, rows = environment(), []
    torch.set_default_dtype(torch.float64)
    n = 512
    for device in args.devices:
        for width in (16, 32, 48, 64):
            torch.manual_seed(0)
            net = fl.mlp([4, width, width, width, 1]).to(device)
            closure = helmholtz_4d.residuals(net, *helmholtz_4d.sample(n - 128, 128, device), 3.0)
            p = sum(q.numel() for q in net.parameters())
            for solver in ("exact", "woodbury"):
                opt = fl.LevenbergMarquardt(net, solver=solver)
                r, J = opt.linearize(closure)

                def call(r=r, J=J, solver=solver):
                    fl.DampedSystem(J, r, None, solver).solve(1e-2)

                jac = timed(lambda opt=opt, closure=closure: opt.linearize(closure), device, 0.4)
                solve = timed(call, device, 0.4)
                row = dict(device=device, residuals=n, params=p, solver=solver)
                rows.append({**row, "jacobian_ms": 1e3 * jac, "solve_ms": 1e3 * solve})
                print(rows[-1], flush=True)
    save("lm_step", env, rows)


def bench_chunked(args) -> None:
    """One full step on N points, with the whole Jacobian and in chunks of 1024 points."""
    env, rows = environment(), []
    torch.set_default_dtype(torch.float64)
    for device in args.devices:
        for n in (4096, 16384, 32768):
            for width in (32, 48):
                torch.manual_seed(0)
                net = fl.mlp([4, width, width, 1]).to(device)
                x, _ = helmholtz_4d.sample(n, 1, device)
                start = {k: v.clone() for k, v in net.state_dict().items()}

                def residual(z, net=net):
                    return fl.forward_laplacian(net, z, grad=False).lap + 1.0

                calls = {
                    "step": lambda x=x, f=residual: f(x),
                    "step_chunked": lambda x=x, f=residual: map(f, x.split(1024)),
                }
                results = {}
                for name, closure in calls.items():
                    net.load_state_dict(start)
                    opt = fl.LevenbergMarquardt(net)
                    state = opt.state_dict()

                    def run(opt=opt, net=net, state=state, start=start, closure=closure, name=name):
                        net.load_state_dict(start)
                        opt.load_state_dict(state)
                        return getattr(opt, name)(closure)

                    loss = run().loss
                    ms, mib = 1e3 * timed(run, device, 0.5, 3), peak_memory(run, device) / 2**20
                    results[name] = loss
                    rows.append(
                        dict(device=device, points=n, params=opt.num_params, method=name, ms=ms, peak_mib=mib)
                    )
                    print(rows[-1], flush=True)
                if abs(results["step"] - results["step_chunked"]) > 1e-9 * results["step"]:
                    raise RuntimeError(f"steps disagree: {results}")
    save("chunked", env, rows)


PROBLEMS = {
    "helmholtz-4d": dict(steps=150, seeds=3, device="cuda"),
    "schrodinger-1d": dict(steps=60, seeds=3, device="cpu"),
    "schrodinger-2d": dict(steps=60, seeds=1, device="cuda"),
}


def solve(problem: str, method: str, seed: int, device: str, steps: int, budget=None, lr=None) -> dict:
    """One training run; ``budget`` is seconds, or a list of seconds per window."""
    if problem == "helmholtz-4d":
        _, h = helmholtz_4d.run(method, steps=steps, seconds=budget, lr=lr, seed=seed, device=device)
        return dict(seconds=h[-1][0], error=h[-1][2], curve=[(t, e) for t, _, e in h], windows=h[-1][0])
    s, dim = schrodinger_oscillator, int(problem[-2])
    models, spans, h = s.run(method, dim=dim, steps=steps, seconds=budget, lr=lr, seed=seed, device=device)
    return dict(
        seconds=h[-1][0],
        error=s.error(models, spans, dim, device),
        curve=[(t, e) for t, _, _, e in h],
        windows=s.window_times(h, len(spans)),
    )


def bench_convergence(args) -> None:
    torch.set_default_dtype(torch.float64)
    for problem in args.problems:
        cfg = PROBLEMS[problem]
        device = cfg["device"] if torch.cuda.is_available() else "cpu"
        env = environment()
        env.update(device=device, dtype="float64", steps=cfg["steps"], long_factor=args.factor)
        solve(problem, "lm", 0, device, steps=2)  # keep library start-up out of the first run
        rows = []
        run = functools.partial(record, rows, problem, device, cfg["steps"])
        lm = [run("lm", s) for s in range(cfg["seeds"])]
        # Adam's learning rate is tuned on seed 0 with the long budget, and kept for all runs.
        tuning = [run("adam-forward", 0, lm[0], args.factor, lr) for lr in args.lrs]
        env["lrs_tried"] = args.lrs
        env["adam_lr"] = lr = min(tuning, key=lambda r: r["error"])["lr"]
        for s in range(cfg["seeds"]):
            run("adam-forward", s, lm[s], 1, lr)
            if s > 0:
                run("adam-forward", s, lm[s], args.factor, lr)
            run("adam-autograd", s, lm[s], args.factor, lr)
        save(f"convergence_{problem}", env, rows)


def record(rows, problem, device, steps, method, seed, base=None, factor=1, lr=None) -> dict:
    """Run once; Adam gets ``factor`` times the training time of the run ``base``."""
    budget = None
    if base is not None:
        w = base["windows"]
        budget = [factor * t for t in w] if isinstance(w, list) else factor * w
    out = solve(problem, method, seed, device, steps, budget, lr)
    rows.append(dict(method=method, seed=seed, factor=factor, lr=lr, **out))
    print(
        f"{problem} {method} seed={seed} budget={factor}x lr={lr}: "
        f"{out['seconds']:.1f} s, error {out['error']:.2e}",
        flush=True,
    )
    return rows[-1]


# -- report -------------------------------------------------------------------
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]


def _axes(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    ax.set_xlabel(xlabel, color=MUTED, fontsize=9)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=9)
    ax.tick_params(colors=MUTED, labelsize=8, which="both", length=0)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ax.spines.values():
        side.set_visible(False)


def plot_derivatives(data) -> None:
    import matplotlib.pyplot as plt

    cases = sorted({(r["device"], r["points"]) for r in data["rows"]})
    fig, axes = plt.subplots(2, len(cases), figsize=(3.9 * len(cases), 6.4), squeeze=False)
    for col, case in enumerate(cases):
        for row, (key, label) in enumerate((("ms", "time [ms]"), ("peak_mib", "peak memory [MiB]"))):
            ax = axes[row][col]
            for color, (method, name) in zip(COLORS, METHODS.items(), strict=True):
                pts = [
                    r
                    for r in data["rows"]
                    if (r["device"], r["points"]) == case and (r["mode"], r["method"]) == ("train", method)
                ]
                x, y = [r["d"] for r in pts], [r[key] for r in pts]
                ax.plot(x, y, color=color, lw=2, marker="o", ms=6, mec="white", mew=1, label=name)
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            ax.set_xticks(DIMS, [str(d) for d in DIMS])
            _axes(ax, f"{case[0].upper()}, N = {case[1]}: {label}", "input dimension d", "")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(RESULTS / "derivatives.png", dpi=160)
    plt.close(fig)


def plot_convergence(datasets) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(datasets), figsize=(4.6 * len(datasets), 3.9), squeeze=False)
    for ax, (problem, data) in zip(axes[0], datasets.items(), strict=True):
        env = data["environment"]
        for color, method, factor, name in (
            (COLORS[0], "lm", 1, "Levenberg-Marquardt"),
            (COLORS[1], "adam-autograd", env["long_factor"], "Adam, autograd"),
            (COLORS[2], "adam-forward", env["long_factor"], "Adam, forward Laplacian"),
        ):
            runs = [r for r in data["rows"] if (r["method"], r["factor"]) == (method, factor)]
            runs = [r for r in runs if method == "lm" or r["lr"] == env["adam_lr"]]
            for i, r in enumerate(runs):
                t, e = zip(*r["curve"], strict=True)
                ax.plot(
                    t,
                    e,
                    color=color,
                    lw=2 if i == 0 else 1,
                    alpha=1 if i == 0 else 0.45,
                    label=name if i == 0 else None,
                )
        ax.set_xscale("log"), ax.set_yscale("log")
        note = "error on current window" if "schrodinger" in problem else "error"
        _axes(ax, f"{problem} ({env['device'].upper()})", "training time [s]", f"relative L2 {note}")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(RESULTS / "convergence.png", dpi=160)
    plt.close(fig)


def report(_args) -> None:
    lines = []
    if data := load("derivatives"):
        rows = {(r["device"], r["points"], r["mode"], r["d"], r["method"]): r for r in data["rows"]}
        for device, n in sorted({k[:2] for k in rows}):
            for mode in ("train", "evaluate"):
                lines.append(f"\n**{device.upper()}, N = {n}, {mode}** (ms / peak MiB)\n")
                lines.append("| d | " + " | ".join(METHODS.values()) + " |")
                lines.append("|---:|" + "---:|" * len(METHODS))
                for d in DIMS:
                    cells = [rows[device, n, mode, d, m] for m in METHODS]
                    text = " | ".join(f"{c['ms']:.1f} / {c['peak_mib']:.0f}" for c in cells)
                    lines.append(f"| {d} | {text} |")
        plot_derivatives(data)
    if data := load("lm_step"):
        lines += [
            "\n**LM step** (ms)\n",
            "| device | P | N | Jacobian | P x P solve | Woodbury solve |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for a, b in zip(data["rows"][::2], data["rows"][1::2], strict=True):
            lines.append(
                f"| {a['device'].upper()} | {a['params']} | {a['residuals']} | "
                f"{a['jacobian_ms']:.1f} | "
                f"{a['solve_ms']:.1f} | {b['solve_ms']:.1f} |"
            )
    if data := load("chunked"):
        lines += [
            "\n**Chunked LM step, 1024 points per chunk** (ms / peak MiB)\n",
            "| device | P | N | step | step_chunked |",
            "|---|---:|---:|---:|---:|",
        ]
        for a, b in zip(data["rows"][::2], data["rows"][1::2], strict=True):
            cells = " | ".join(f"{c['ms']:.0f} / {c['peak_mib']:.0f}" for c in (a, b))
            lines.append(f"| {a['device'].upper()} | {a['params']} | {a['points']} | {cells} |")
    datasets = {p: d for p in PROBLEMS if (d := load(f"convergence_{p}"))}
    if datasets:
        lines += [
            "\n**Convergence** (relative L2 error, median and range over seeds)\n",
            "| problem | method | time [s] | error | range | seeds |",
            "|---|---|---:|---:|---:|---:|",
        ]
        for problem, data in datasets.items():
            env = data["environment"]
            for method, factor in (
                ("lm", 1),
                ("adam-forward", 1),
                ("adam-forward", env["long_factor"]),
                ("adam-autograd", env["long_factor"]),
            ):
                runs = [
                    r
                    for r in data["rows"]
                    if (r["method"], r["factor"]) == (method, factor) and r["lr"] in (None, env["adam_lr"])
                ]
                e = sorted(r["error"] for r in runs)
                t = statistics.median(r["seconds"] for r in runs)
                spread = f"{e[0]:.1e} to {e[-1]:.1e}" if len(e) > 1 else "n/a"
                lines.append(
                    f"| {problem} | {method} | {t:.0f} | {statistics.median(e):.1e} | {spread} | {len(e)} |"
                )
        plot_convergence(datasets)
    text = "\n".join(lines).strip() + "\n"
    (RESULTS / "tables.md").write_text(text, encoding="utf-8")
    print(text)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("derivatives", "lm-step", "chunked", "convergence", "report"))
    default = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
    p.add_argument("--devices", nargs="+", default=default)
    p.add_argument("--problems", nargs="+", default=list(PROBLEMS), choices=list(PROBLEMS))
    p.add_argument("--factor", type=int, default=5, help="long Adam budget, in units of the LM time")
    p.add_argument("--lrs", type=float, nargs="+", default=[3e-3, 1e-2, 3e-2, 1e-1])
    args = p.parse_args()
    commands = {
        "derivatives": bench_derivatives,
        "lm-step": bench_lm_step,
        "chunked": bench_chunked,
        "convergence": bench_convergence,
        "report": report,
    }
    commands[args.command](args)


if __name__ == "__main__":
    main()
