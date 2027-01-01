"""Validate the audit data and plot the training runs, including every test seed."""

import json
import math
import statistics
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).resolve().parent / "archive" / "audit"
PROBLEMS = {
    "helmholtz-4d": "4D Helmholtz  ·  GPU",
    "schrodinger-1d": "1D Schrödinger  ·  CPU",
    "schrodinger-2d": "2D Schrödinger  ·  GPU",
}
INK = "#18283b"
GREEN = "#007d73"
BLUE = "#526991"
GOLD = "#b94b20"
median = statistics.median


def load(suite):
    data = json.loads((HERE / f"audit_{suite}.json").read_text(encoding="utf8"))
    assert data["environment"]["revision"] == revision
    return data["rows"]


def training():
    rows = load("convergence") + load("more_seeds") + load("adam") + load("autograd") + load("hybrid")
    for row in rows:
        if row.get("method", "adam") == "adam":
            row["method"] = "adam-forward"
    for problem in PROBLEMS:

        def select(method, problem=problem):
            return sorted(
                (
                    r
                    for r in rows
                    if r["problem"] == problem
                    and r.get("method", "adam") == method
                    and r.get("role") != "validation"
                    and r.get("factor", 1) == 1
                ),
                key=lambda r: r["seed"],
            )

        methods = ["adam-forward", "adam-autograd", "adam-lbfgs-autograd"]
        groups = [select(m) for m in ["v0.1.1", "checkout", *methods]]
        for method, group in zip(methods, groups[2:], strict=True):
            val = [
                r
                for r in rows
                if r["problem"] == problem and r.get("role") == "validation" and r["method"] == method
            ]
            assert len(val) == 4 and all(r["seed"] == 43 for r in val)
            assert {r["lr"] for r in val} == {0.003, 0.01, 0.03, 0.1}
            lr = min(val, key=lambda r: (r["error"], r["lr"]))["lr"]
            for row, new in zip(group, groups[1], strict=True):
                assert row["lr"] == lr and row["seconds"] >= new["seconds"] - 1e-6
                if method == "adam-lbfgs-autograd":
                    stages = row["stages"]
                    assert len(stages) == (1 if problem == "helmholtz-4d" else 6)
                    assert all(st["lbfgs_steps"] > 0 and st["adam_steps"] > 0 for st in stages)
                    assert math.isclose(
                        sum(st["adam_seconds"] + st["lbfgs_seconds"] for st in stages), row["seconds"]
                    )
            print(problem, method, lr)
        for g in groups:
            assert [r["seed"] for r in g] == [0, 1, 2]
            assert all(math.isfinite(r["error"]) and r["seconds"] > 0 for r in g)
        for old, new in zip(*groups[:2], strict=True):
            assert len(old["curve"]) == len(new["curve"])
        for g in groups:
            print(
                "time, error, range",
                median(r["seconds"] for r in g),
                median(r["error"] for r in g),
                [r["error"] for r in g],
            )
        yield groups


def plot():
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.4), gridspec_kw={"wspace": 0.23})
    fig.subplots_adjust(top=0.78, bottom=0.19, left=0.18, right=0.97)
    fig.text(0.018, 0.92, "Training time and solution error", fontsize=17, weight="bold", color=INK)
    fig.text(
        0.018,
        0.85,
        "Medians of three seeds    /    thin lines span all seeds    /    FP64",
        fontsize=10,
        color=INK,
    )
    for i, (before, after, adam, auto, hybrid) in enumerate(training()):
        for k, groups in enumerate(((before, after), (auto, adam, hybrid, after))):
            ax = axes[k]
            for j, group in enumerate(groups):
                key = "error" if k else "seconds"
                values = [r[key] for r in group]
                color = [GOLD, "#92630e", "#7447ab", GREEN][j] if k else [BLUE, GREEN][j]
                label = (
                    ["Adam / autograd", "Adam / forward", "Adam + L-BFGS / autograd", "LM / forward"][j]
                    if k
                    else ["LM / v0.1.1", "LM / current"][j]
                )
                y = 2 - i + (0.30 - 0.20 * j if k else 0.13 - 0.26 * j)
                ax.plot([min(values), max(values)], [y, y], lw=2, color=color)
                mid = median(values)
                ax.scatter(mid, y, s=55, zorder=3, color=color, label=label if not i else None)
                text = f"{100 * mid:.3g}%" if k else f"{mid:.2f} s"
                x = max(values) * 1.18 if k else max(values) + 0.9
                ax.text(x, y, text, va="center", color=color, fontsize=9, weight="bold")
    for k, ax in enumerate(axes):
        ax.set_title(
            ["Same number of LM steps", "Relative L² error at matched budget (log scale)"][k],
            loc="left",
            fontsize=11,
            color=INK,
            pad=10,
        )
        ax.set_ylim(-0.48, 2.48)
        ax.set_yticks([2, 1, 0], list(PROBLEMS.values()) if not k else [""] * 3)
        ax.tick_params(length=0, pad=7, labelcolor=INK, labelsize=9)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.grid(axis="x", alpha=0.22)
        ax.set_axisbelow(True)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, frameon=False, fontsize=8)
    axes[0].set_xlim(0, 40)
    axes[0].set_xticks([0, 10, 20, 30])
    axes[1].set_xscale("log")
    axes[1].set_xlim(0.0008, 5)
    axes[1].set_xticks([0.001, 0.01, 0.1, 1])
    axes[1].xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=1))
    axes[1].minorticks_off()
    fig.savefig(HERE / "audit_training.png", dpi=155)
    plt.close(fig)


def validate():
    rows = load("derivatives")
    for device, n in [("cpu", 1024), ("cuda", 1024), ("cuda", 16384)]:
        for d in (2, 4, 8, 16, 32):
            group = {r["method"]: r for r in rows if (r["device"], r["points"], r["d"]) == (device, n, d)}
            assert len(group) == (5 if device == "cpu" else 12)
            for r in group.values():
                assert len(r["samples"]) == 15 and r["ms"] == median(r["samples"]) and r["max_rel"] < 2e-4
            print(device, n, d, {name: round(r["ms"], 3) for name, r in group.items()})
    paths = load("paths")
    assert len(paths) == 12 and all(r["max_rel"] < 2e-4 for r in paths)
    assert len(load("linear")) == 28


if __name__ == "__main__":
    revision = json.loads((HERE / "audit_convergence.json").read_text())["environment"]["revision"]
    plot()
    validate()
