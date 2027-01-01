"""Validate paired runs and refresh the README figures and table."""

import json
import math
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
LABELS = {
    "Burgers": "Viscous Burgers (1D)",
    "Schrodinger": "Free Schr\u00f6dinger (1D)",
    "Poisson": "Poisson (8D)",
    "Inverse NS": "Inverse Navier\u2013Stokes (2D)",
}
METHODS = ["PyTorch autograd + Adam \u2192 L-BFGS", "fltorch Forward Laplacian + LM"]
COLORS = ["#ad4921", "#00796e"]


def summary(data):
    for name in LABELS:
        rows = [r for r in data["rows"] if r["case"] == name]
        val = [r for r in rows if r["seed"] == 43]
        assert len(rows) == 10 and len(val) == 4
        assert {tuple(r["config"]) for r in val} == {(lr, s) for lr in (0.003, 0.01) for s in (0.2, 0.5)}
        cfg = min(val, key=lambda r: r["error"])["config"]
        for r in rows:
            assert math.isfinite(r["error"]) and r["seconds"] >= data["budget"]
            assert r["steps"] > 0
            if r["config"]:
                assert r["adam"] and r["calls"] and r["switch"] < r["seconds"]
        groups = []
        for config in [cfg, None]:
            g = sorted(
                [r for r in rows if r["seed"] != 43 and r["config"] == config], key=lambda r: r["seed"]
            )
            assert [r["seed"] for r in g] == [0, 1, 2]
            groups.append(g)
        yield name, groups


def main():
    data = json.loads((OUT / "matched.json").read_text())
    assert len(data["rows"]) == 40
    fig, ax = plt.subplots(figsize=(10, 4.7))
    fig.subplots_adjust(left=0.275, bottom=0.23, right=0.965, top=0.78)
    fig.text(
        0.035,
        0.90,
        "Relative field error with a three-second budget",
        fontsize=16,
        weight="bold",
        color="#142940",
    )
    fig.text(
        0.035,
        0.83,
        "RTX 2080   /   FP64   /   Marks show medians, lines span three seeds   /   Lower is better",
        fontsize=10,
    )
    table = [
        "| Problem | Adam then L-BFGS | fltorch LM | Adam rate | Switch at |",
        "|---|---:|---:|---:|---:|",
    ]
    inverse = []
    wins = 0
    for i, (case, groups) in enumerate(summary(data)):
        wins += sum(lm["error"] < hybrid["error"] for hybrid, lm in zip(*groups, strict=True))
        fields = []
        for j, g in enumerate(groups):
            e = [r["error"] for r in g]
            t = [r["seconds"] for r in g]
            fields.append(f"{100 * median(e):.3g}% ({median(t):.2f} s)")
            y = 3 - i + 0.13 - 0.26 * j
            ax.plot([min(e), max(e)], [y, y], lw=2, color=COLORS[j])
            ax.scatter(median(e), y, s=55, color=COLORS[j], label=METHODS[j] if not i else None)
            print(case, ["hybrid", "LM"][j], e, t)
            if case == "Inverse NS":
                inverse.append(
                    [median(abs(r["coeff"][k] / v - 1) for r in g) for k, v in enumerate([1, 0.1])]
                )
                print(
                    "Median relative parameter errors",
                    *[median(abs(r["coeff"][k] / v - 1) for r in g) for k, v in enumerate([1, 0.1])],
                )
        lr, s = groups[0][0]["config"]
        table.append(f"| {LABELS[case]} | {fields[0]} | {fields[1]} | {lr} | {s:.0%} |")
    table.extend(
        [
            "",
            f"LM had lower field error in **{wins} of 12 paired runs**.",
            "",
            "**Inverse Navier-Stokes.** With 256 noise-free velocity measurements and no pressure data,",
            "both methods fitted the velocity, pressure and two unknown coefficients together.",
            "The table gives median absolute relative coefficient errors across seeds.",
            "",
            "| Coefficient | Initial | Truth | Adam then L-BFGS | fltorch LM |",
            "|---|---:|---:|---:|---:|",
            f"| Convection | 0.5 | 1 | {100 * inverse[0][0]:.3g}% | {100 * inverse[1][0]:.3g}% |",
            f"| Viscosity | 0.25 | 0.1 | {100 * inverse[0][1]:.3g}% | {100 * inverse[1][1]:.3g}% |",
        ]
    )
    ax.set_yticks(range(3, -1, -1), LABELS.values())
    ax.set_ylim(-0.45, 3.45)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{100 * v:.6f}".rstrip("0").rstrip(".") + "%"))
    ax.grid(axis="x", alpha=0.25)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, which="both", pad=7)
    fig.legend(loc="lower center", ncol=2, frameon=False)
    fig.savefig(OUT / "matched.png", dpi=160)
    path = HERE.parent / "README.md"
    text = path.read_text(encoding="utf8")
    start = "<!-- matched:start -->"
    end = "<!-- matched:end -->"
    a = text.index(start) + len(start)
    b = text.index(end, a)
    path.write_text(text[:a] + "\n" + "\n".join(table) + "\n" + text[b:], encoding="utf8")


if __name__ == "__main__":
    main()
