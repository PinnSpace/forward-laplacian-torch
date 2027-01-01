"""Validate the domain suite and rebuild its plots and tables without training."""

import json
import math
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

OUT = Path(__file__).resolve().parent / "results"
CASES = {"NLS": "Schrödinger soliton", "Basket": "Basket call (5 assets)", "Flow": "Inverse Navier–Stokes"}
METRICS = {"NLS": ["terminal", "fidelity"], "Basket": ["delta"], "Flow": ["c_error", "nu_error"]}
METHODS = ["Autograd + Adam → L-BFGS", "Forward Laplacian + LM"]
COLORS = ["#aa481d", "#00766b"]
TARGETS = [0.1, 0.01, 0.001, 0.0001]


def validate(data):
    rows = data["rows"]
    assert len(rows) == 48 and data["budget"] == 5
    for case in CASES:
        runs = [r for r in rows if r["case"] == case]
        tune = [r for r in runs if r["seed"] == 43]
        assert len(runs) == 16 and len(tune) == 6
        assert {tuple(r["config"]) for r in tune} == {
            (lr, f) for lr in (0.003, 0.01, 0.03) for f in (0.2, 0.5)
        }
        best = min(tune, key=lambda r: r["error"])["config"]
        for r in runs:
            curve = r["curve"]
            assert curve[-1] == [r["seconds"], r["error"]] and r["seconds"] >= data["budget"]
            assert curve[0][0] == 0 and all(t2 > t for (t, _), (t2, _) in zip(curve, curve[1:], strict=False))
            assert all(math.isfinite(e) and e > 0 for _, e in curve)
            assert all(math.isfinite(r[key]) for key in METRICS[case])
            assert r["steps"] > 0
            if r["config"]:
                assert r["calls"] > 0 and r["adam"] > 0 and 0 < r["switch"] < data["budget"]
        groups = []
        for config in [best, None]:
            group = sorted(
                [r for r in runs if r["seed"] != 43 and r["config"] == config], key=lambda r: r["seed"]
            )
            assert [r["seed"] for r in group] == list(range(5))
            groups.append(group)
        for a, b in zip(*groups, strict=True):
            assert a["curve"][0] == b["curve"][0]
        yield case, groups


def hit(group, target):
    times = [next((t for t, e in r["curve"] if e <= target), math.inf) for r in group]
    mid = median(times)
    stamp = f"{mid:.2f} s" if math.isfinite(mid) else "—"
    return f"{stamp} ({sum(math.isfinite(t) for t in times)}/5)"


def pct(v):
    return f"{100 * v:.3g}%"


def main():
    data = json.loads((OUT / "domains.json").read_text())
    groups = dict(validate(data))
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.55), sharey=True)
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.25, top=0.74, wspace=0.14)
    fig.text(0.04, 0.90, "How quickly does field error fall?", fontsize=17, weight="bold", color="#172941")
    fig.text(
        0.04,
        0.82,
        "FP64 on RTX 2080    /    Median and middle 50% of five seeds    /    Lower is better",
        color="#25384b",
    )
    end = ["| Task | Method | Final error | Range | Seconds | Peak MiB |", "|---|---|---:|---:|---:|---:|"]
    hits = ["| Task | Method | 10% | 1% | 0.1% | 0.01% |", "|---|---|---:|---:|---:|---:|"]
    extra = ["| Task | Metric | Adam → L-BFGS | LM |", "|---|---|---:|---:|"]
    labels = {
        "terminal": "Final wavefunction error",
        "fidelity": "Final fidelity ↑",
        "delta": "Delta error",
        "c_error": "Convection error",
        "nu_error": "Viscosity error",
    }
    for i, (case, pair) in enumerate(groups.items()):
        title = CASES[case]
        ax = axes[i]
        for j, g in enumerate(pair):
            grid = np.arange(0, 5.01, 0.25)
            # First completed block on or after each requested time, including the final score.
            scores = [[next(e for t, e in r["curve"] if t >= h) for h in grid] for r in g]
            lo, mid, hi = np.percentile(scores, [25, 50, 75], axis=0)
            ax.fill_between(grid, lo, hi, color=COLORS[j], alpha=0.15)
            ax.plot(grid, mid, color=COLORS[j], lw=2, label=METHODS[j])
            name = "LM" if j else "Adam → L-BFGS"
            err = [r["error"] for r in g]
            sec = median(r["seconds"] for r in g)
            mem = median(r["peak_mib"] for r in g)
            end.append(
                f"| {title} | {name} | {pct(median(err))} | {pct(min(err))} – {pct(max(err))} | "
                f"{sec:.2f} | {mem:.1f} |"
            )
            hits.append(f"| {title} | {name} | " + " | ".join(hit(g, v) for v in TARGETS) + " |")
        for key in METRICS[case]:
            vals = [median(r[key] for r in g) for g in pair]
            fmt = (lambda v: f"{v:.10f}") if key == "fidelity" else pct
            extra.append(f"| {title} | {labels[key]} | {fmt(vals[0])} | {fmt(vals[1])} |")
        ax.set_title(title, fontsize=11, loc="left", color="#172941")
        ax.set_yscale("log")
        ax.set_xticks(range(6))
        ax.set_xlabel("Target time (s)")
        ax.grid(alpha=0.2)
        ax.spines[:].set_visible(False)
        ax.tick_params(which="both", length=0)
    axes[0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v * 100:g}%"))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
    fig.savefig(OUT / "domains.png", dpi=150)
    plt.close(fig)
    configs = [f"{CASES[c]} {g[0][0]['config'][0]} / {g[0][0]['config'][1]:.0%}" for c, g in groups.items()]
    report = OUT / "domains.md"
    s = report.read_text(encoding="utf8")
    lines = [
        *end,
        "",
        "Selected Adam rate / switch fraction for each task, in order of appearance.",
        "",
        *["- " + v for v in configs],
        "",
        "## Time to accuracy",
        "",
        "Each cell shows the median first observed crossing and the count that ever reached the target. "
        "A missed target counts as infinity when ranking all five seeds. "
        "A dash means fewer than three reached it. A crossing can be temporary.",
        "",
        *hits,
        "",
        "## Physical and financial metrics",
        "",
        "Medians at the final checkpoint. Higher fidelity is better.",
        "",
        *extra,
    ]
    start = "<!-- results -->"
    stop = "<!-- end -->"
    report.write_text(
        s[: s.index(start) + len(start)] + "\n" + "\n".join(lines) + "\n" + s[s.index(stop) :],
        encoding="utf8",
    )


if __name__ == "__main__":
    main()
