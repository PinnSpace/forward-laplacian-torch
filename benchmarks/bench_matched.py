"""Fixed design PINN comparisons. Run python benchmarks/bench_matched.py."""

import json
import math
import os
import subprocess
import time

import torch
from shared import ROOT, environment, graph_call, vortex  # isort: split

from common import autograd_derivatives, mean_square

import fltorch as fl

CASES = {"Burgers": (1, 1), "Schrodinger": (1, 2), "Poisson": (8, 1), "Inverse NS": (2, 3)}
CONFIGS = [(lr, s) for lr in (0.003, 0.01) for s in (0.2, 0.5)]
BUDGET = 3.0


def problem(name, seed, device="cuda"):
    d, out = CASES[name]
    dim = d + int(name != "Poisson")
    torch.manual_seed(seed)
    net = fl.mlp([dim, 24, 24, out]).to(device)
    if name == "Inverse NS":
        net.coeff = torch.nn.Parameter(torch.tensor([0.5, 0.25], device=device))
    gen = torch.Generator(device).manual_seed(900 + seed)

    def draw(n):
        x = torch.rand(n, dim, device=device, generator=gen)
        x[:, :d] = 2 * x[:, :d] - 1
        return x

    def truth(x):
        z = x[:, :1]
        t = x[:, -1:]
        if name == "Poisson":
            return torch.sin(2 * x.sum(1, keepdim=True) / math.sqrt(d)) + x.square().mean(1, keepdim=True)
        if name == "Burgers":
            return 0.5 - 0.5 * torch.tanh(5 * (z - 0.5 * t))
        if name == "Schrodinger":
            theta = math.pi**2 * t / 2
            return torch.sin(math.pi * z) * torch.cat([torch.cos(theta), -torch.sin(theta)], 1)
        return vortex(x, 0.6)

    x = draw(1024)
    b = draw(256)
    if name != "Inverse NS":
        face = torch.randint(d, (256, 1), device=device, generator=gen)
        sign = 2 * torch.randint(2, (256, 1), device=device, generator=gen) - 1
        b.scatter_(1, face, sign.double())
        if dim > d:
            b = torch.cat([b, draw(256)])
            b[256:, -1] = 0
    channels = min(out, 2)
    y = truth(b)[:, :channels]
    test = draw(8192)
    target = truth(test)[:, :channels]

    def physics(model, auto):
        u, g, lap = (
            autograd_derivatives(model, x, list(range(d)))
            if auto
            else fl.forward_laplacian(model, x, dims=list(range(d)))
        )
        if name == "Poisson":
            return lap + 4 * torch.sin(2 * x.sum(1, keepdim=True) / math.sqrt(d)) - 2
        dt = g[:, :, -1]
        if name == "Burgers":
            return dt + u * g[:, :, 0] - 0.05 * lap
        if name == "Schrodinger":
            return torch.cat([-dt[:, 1:], dt[:, :1]], 1) + 0.5 * lap
        c, nu = model.coeff if model is net else (1.0, 0.1)
        j = g[:, :2, :2]
        mom = dt[:, :2] + c * (j @ u[:, :2, None]).squeeze(-1) + g[:, 2, :2] - nu * lap[:, :2]
        return torch.cat([mom, j[:, 0, 0:1] + j[:, 1, 1:2]], 1)

    def blocks(auto=False):
        return [physics(net, auto), 3 * (net(b)[:, :channels] - y)]

    @torch.no_grad()
    def score():
        return ((net(test)[:, :channels] - target).norm() / target.norm()).item()

    def check():
        assert physics(truth, True).abs().max() < 1e-11

        def gradients(auto):
            loss = mean_square(blocks(auto))
            return [loss, *torch.autograd.grad(loss, tuple(net.parameters()))]

        torch.testing.assert_close(gradients(True), gradients(False), rtol=1e-9, atol=1e-11)

    return net, blocks, score, check


def run(name, seed, cfg, limit=BUDGET, device="cuda"):
    net, blocks, score, check = problem(name, seed, device)
    if seed == 44:
        check()
    params = list(net.parameters())
    cuda = device == "cuda"

    def now():
        if cuda:
            torch.cuda.synchronize()
        return time.perf_counter()

    start = now()
    adam = steps = calls = 0
    switch = None
    if cfg is None:
        opt = fl.LevenbergMarquardt(net)
        while now() - start < limit or steps == 0:
            opt.step(blocks)
            steps += 1
    else:
        lr, frac = cfg
        opt = torch.optim.Adam(params, lr=lr, fused=cuda)

        def backward():
            net.zero_grad(set_to_none=True)
            loss = mean_square(blocks(True))
            loss.backward()
            return loss.detach()

        replay = graph_call(backward) if cuda else backward

        def closure():
            nonlocal calls
            calls += 1
            return replay().clone()

        while now() - start < limit * frac or adam == 0:
            for _ in range(5):
                replay()
                opt.step()
                adam += 1
        switch = now() - start
        lb = torch.optim.LBFGS(
            params,
            lr=1.0,
            max_iter=5,
            history_size=100,
            line_search_fn="strong_wolfe",
            tolerance_grad=1e-12,
            tolerance_change=1e-14,
        )
        while now() - start < limit or steps == 0:
            lb.step(closure)
            steps += 1
    seconds = now() - start
    return dict(
        case=name,
        seed=seed,
        config=cfg,
        seconds=seconds,
        error=score(),
        adam=adam,
        switch=switch,
        steps=steps,
        calls=calls,
        coeff=net.coeff.detach().tolist() if hasattr(net, "coeff") else None,
    )


def main(output=None, metadata=None, device="cuda"):
    torch.set_num_threads(min(8, os.cpu_count() or 8))
    torch.set_default_dtype(torch.float64)
    rows = []
    env = environment()
    if metadata is None:
        env["revision"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    else:
        env.update(metadata)
    print({k: v for k, v in env.items() if k != "source_sha256"}, flush=True)

    def record(row):
        print(row, flush=True)
        assert math.isfinite(row["error"])
        rows.append(row)
        (output or ROOT / "results" / "matched.json").write_text(
            json.dumps(dict(environment=env, budget=BUDGET, rows=rows), indent=2)
        )

    for i, name in enumerate(CASES):
        for cfg in [None, CONFIGS[0]]:
            run(name, 44, cfg, 0.35, device)
        trials = []
        for cfg in CONFIGS:
            row = run(name, 43, cfg, device=device)
            record(row)
            trials.append(row)
        best = min(trials, key=lambda r: r["error"])["config"]
        for seed in range(3):
            for cfg in [None, best] if (seed + i) % 2 else [best, None]:
                record(run(name, seed, cfg, device=device))


if __name__ == "__main__":
    main()
