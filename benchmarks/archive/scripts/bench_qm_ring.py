"""Reproduce the S9 oscillator ring and compare complete LM runs on CUDA."""

import json
import statistics
from pathlib import Path
from unittest.mock import patch

import torch
from ml_stress import OscillatorRing, default_dtype, fl, mlp, relative_l2, train

import fltorch.jacobian as jac


def run(ring, test, seed, mode, steps=60):
    phi = mlp([2, 16, 16, 1], "cuda", seed=seed)
    x = ring.sample(512, seed)
    adjacent = [*range(1, ring.size), 0]

    def full(z):
        return phi(torch.stack([z, z[:, adjacent]], -1)).sum(-1).sum(-1, keepdim=True)

    def closure():
        if mode == "full":
            out = fl.forward_laplacian(full, x)
            grad, lap = out.grad[:, 0], out.lap[:, 0]
        else:
            _, grad, lap = ring.pair_sum(phi, x)
        return ring.residual(x, grad, lap)

    opt = fl.LevenbergMarquardt(phi)
    extra = sum(p.numel() for p in jac.LinearTape(phi, opt.params).uncovered)
    with patch.object(jac, "EXTRA_BATCH", 1 if mode == "scalar" else jac.EXTRA_BATCH):
        result = train(opt, lambda i: closure, steps, "cuda")
    with torch.no_grad():
        (u, grad, _), (v, dv, _) = ring.pair_sum(phi, test), ring.exact(test)
        result.update(
            d=ring.size,
            mode=mode,
            seed=seed,
            extra=extra,
            rel_l2=relative_l2(u - u.mean(), v - v.mean()),
            rel_l2_grad=relative_l2(grad, dv),
        )
    return result


def compare(d):
    ring = OscillatorRing(size=d, device="cuda")
    test = ring.sample(4096, 10**6)
    _, floor = ring.floor(test)
    _, g, lap = ring.exact(test)
    assert ring.residual(test, g, lap).abs().max().item() < 1e-11
    modes = ["scalar", "pair", "full"] if d == 20 else ["scalar", "pair"]
    for mode in modes:
        run(ring, test[:8], 0, mode, steps=2)
    rows = []
    for seed in range(3):
        for mode in modes[seed % len(modes) :] + modes[: seed % len(modes)]:
            row = run(ring, test, seed, mode)
            rows.append(row)
            print(json.dumps(row), flush=True)
    ref = [r for r in rows if r["mode"] == "pair"]
    for mode in modes:
        group = [r for r in rows if r["mode"] == mode]
        ratios = [a["seconds"] / b["seconds"] for a, b in zip(group, ref, strict=True)]
        print(d, mode, statistics.median(ratios), "limit", 1.25 * floor, flush=True)
    return rows


if __name__ == "__main__":
    torch.set_num_threads(4)
    results = {"torch": torch.__version__, "gpu": torch.cuda.get_device_name()}
    with default_dtype(torch.float64):
        results["runs"] = compare(20) + compare(100)
    path = Path(__file__).resolve().parents[1] / "studies" / "qm_ring_comparison.json"
    path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
