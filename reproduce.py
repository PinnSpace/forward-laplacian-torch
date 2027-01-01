"""Check the analytic solutions or rerun the published comparisons in a new folder, on CUDA or CPU."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
BENCH = ROOT / "benchmarks"
sys.path.insert(0, str(BENCH))
os.environ.setdefault("MPLBACKEND", "Agg")


def metadata():
    def git(*args):
        try:
            return subprocess.check_output(
                ["git", *args], cwd=ROOT, stderr=subprocess.DEVNULL, text=True
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    files = [Path(__file__)]
    for folder in ["fltorch", "benchmarks", "examples"]:
        files.extend(sorted((ROOT / folder).rglob("*.py")))
    status = git("status", "--porcelain")
    return dict(
        revision=git("rev-parse", "HEAD"),
        dirty=None if status is None else bool(status),
        precision="FP64",
        source_sha256={
            p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files
        },
    )


def report(folder, name, reader):
    raw = folder / f"{name}.json"
    data = json.loads(raw.read_text(encoding="utf8"))
    env = data["environment"]
    base = name == "matched"
    if base:
        assert len(data["rows"]) == 40 and data["budget"] == 3
    groups = list(reader.summary(data) if base else reader.validate(data))
    labels = reader.LABELS if base else reader.CASES
    lines = [
        f"# {name.title()} benchmark",
        "",
        f"[Raw runs and source hashes]({raw.name})",
        "",
        f"Ran on {env['device']} / {env.get('gpu', 'no GPU')} / {env['cpu']} / {env['os']}",
        "",
        f"FP64 / {env['threads']} CPU threads",
        "",
        f"PyTorch {env['torch']} / CUDA {env.get('cuda', 'none')} / Python {env['python']} / {env['date']}",
        "",
        f"Revision `{env['revision']}` / local changes {env.get('dirty', 'unknown')}",
        "",
        f"Startup load (%) CPU {env.get('cpu_load_percent')}, GPU {env.get('gpu_load_percent')}.",
        "",
        f"Median relative field error and actual training seconds. Target {data['budget']} s. "
        "Each method finishes its current block. Smaller error is better.",
        "",
        "| Problem | Seeds | Autograd + Adam then L-BFGS | Forward Laplacian + LM | Adam rate / switch |",
        "|---|---:|---:|---:|---:|",
    ]

    def cell(g):
        return f"{median(r['error'] for r in g):.5%} ({median(r['seconds'] for r in g):.3f} s)"

    for key, (a, b) in groups:
        lr, frac = a[0]["config"]
        lines.append(f"| {labels[key]} | {len(a)} | {cell(a)} | {cell(b)} | {lr} / {frac:.0%} |")
    if not base:
        lines += [
            "",
            "## First observed crossing",
            "",
            "Median seconds and hits out of five. Misses rank last.",
            "",
            "| Task | Method | 10% | 1% | 0.1% | 0.01% |",
            "|---|---|---:|---:|---:|---:|",
        ]
        for key, pair in groups:
            for method, g in zip(reader.METHODS, pair, strict=True):
                lines.append(
                    f"| {labels[key]} | {method} | "
                    + " | ".join(reader.hit(g, v) for v in reader.TARGETS)
                    + " |"
                )
    lines += [
        "",
        "## Additional endpoint metrics",
        "",
        "Median relative errors as fractions. Fidelity is a score.",
        "",
        "| Task | Metric | Adam then L-BFGS | LM |",
        "|---|---|---:|---:|",
    ]
    for key, pair in groups:
        if key == "Inverse NS":
            for j, (metric, target) in enumerate([("Convection", 1.0), ("Viscosity", 0.1)]):
                vals = [median(abs(r["coeff"][j] / target - 1) for r in g) for g in pair]
                lines.append(f"| {labels[key]} | {metric} | {vals[0]:.5g} | {vals[1]:.5g} |")
        elif not base:
            for metric in reader.METRICS[key]:
                vals = [median(r[metric] for r in g) for g in pair]
                lines.append(f"| {labels[key]} | {metric} | {vals[0]:.11g} | {vals[1]:.11g} |")
    (folder / f"{name}.md").write_text("\n".join(lines) + "\n", encoding="utf8")


def main():
    if not __debug__:
        raise SystemExit("Run without -O so numerical checks are active.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=["matched", "domains", "all"], default="matched")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Check all seven problems and saved records on CPU, without training",
    )
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto", help="auto prefers CUDA")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    import bench_domains
    import bench_matched
    import report_domains
    import report_matched
    import torch

    suites = {"matched": (bench_matched, report_matched), "domains": (bench_domains, report_domains)}
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(8)
    if args.check:
        for name, (runner, reader) in suites.items():
            for key in runner.CASES:
                runner.problem(key, 44, device="cpu")[-1]()
                print("Verified", name, key)
            data = json.loads((BENCH / "results" / f"{name}.json").read_text())
            if name == "matched":
                assert len(data["rows"]) == 40 and data["budget"] == 3
                list(reader.summary(data))
            else:
                list(reader.validate(data))
        print("Both archived datasets passed structural checks.")
        return
    available = torch.cuda.is_available()
    if args.device == "cuda" and not available:
        raise SystemExit("PyTorch finds no CUDA device. Use --device cpu.")
    device = "cuda" if available and args.device != "cpu" else "cpu"
    if device == "cpu":
        print("Running on CPU. Errors will differ from the published CUDA results.", flush=True)
    folder = ROOT / "reproductions" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    folder.mkdir(parents=True, exist_ok=False)
    print("Results:", folder, flush=True)
    meta = dict(metadata(), device=device)
    for name, (runner, reader) in suites.items():
        if args.suite in (name, "all"):
            runner.main(folder / f"{name}.json", meta, device)
            report(folder, name, reader)
            print("\n" + (folder / f"{name}.md").read_text(encoding="utf8"), flush=True)
            print("Saved:", folder / f"{name}.md", flush=True)


if __name__ == "__main__":
    main()
