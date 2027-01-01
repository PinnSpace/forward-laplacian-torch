"""Compare Adam to the saved S9 pair runs at matched training times."""

import json
import statistics
import time
from pathlib import Path

import torch
from ml_stress import OscillatorRing, default_dtype, fl, mlp, relative_l2

RESULTS = Path(__file__).resolve().parents[1] / "studies"
RATES = (0.0003, 0.001, 0.003, 0.01, 0.03, 0.05, 0.1)


def adam(ring, test, ref, lr, warmup=False, capture=False):
    seed = ref["seed"]
    phi = mlp([2, 16, 16, 1], "cuda", seed=seed)
    x = ring.sample(512, seed)
    opt = torch.optim.Adam(phi.parameters(), lr=lr, fused=True)
    steps = 0
    torch.cuda.synchronize()
    start = time.perf_counter()
    if capture:
        pairs = torch.stack([x, x.roll(-1, 1)], -1)
        derivatives = fl.capture_laplacian(phi, pairs, grad=True)
    while True:
        opt.zero_grad(set_to_none=True)
        if capture:
            out = derivatives(pairs)
            slopes = out.grad[:, :, 0]
            g = slopes[..., 0] + slopes[..., 1].roll(1, 1)
            lap = out.lap.sum((1, 2))
        else:
            _, g, lap = ring.pair_sum(phi, x)
        loss = ring.residual(x, g, lap).square().mean()
        loss.backward()
        opt.step()
        steps += 1
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        if (warmup and steps >= 10) or (not warmup and elapsed >= ref["seconds"]):
            break
    with torch.no_grad():
        error = relative_l2(ring.pair_sum(phi, test)[1], ring.exact(test)[1])
    return dict(
        d=ring.size, seed=seed, lr=lr, steps=steps, seconds=elapsed, rel_l2_grad=error, capture=capture
    )


def compare(d, refs, rates=RATES, capture=False):
    ring = OscillatorRing(size=d, device="cuda")
    test = ring.sample(4096, 10**6)
    refs = [r for r in refs if r["d"] == d and r["mode"] == "pair"]
    adam(ring, test[:8], refs[0], 0.001, warmup=True)
    rows = []
    for lr in rates:
        group = [adam(ring, test, ref, lr, capture=capture) for ref in refs]
        rows.extend(group)
        errors = [r["rel_l2_grad"] for r in group]
        print(d, lr, statistics.median(errors), errors, [r["steps"] for r in group], flush=True)
    return rows


if __name__ == "__main__":
    torch.set_num_threads(4)
    lm = json.loads((RESULTS / "qm_ring_comparison.json").read_text(encoding="utf-8"))
    with default_dtype(torch.float64):
        rows = [r for d in (20, 100) for r in compare(d, lm["runs"])]
        for d in (20, 100):
            rows.extend(compare(d, lm["runs"], RATES[3:], capture=True))
    result = dict(torch=torch.__version__, gpu=torch.cuda.get_device_name(), runs=rows)
    (RESULTS / "qm_adam.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
