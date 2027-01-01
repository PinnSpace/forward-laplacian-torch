"""Time to accuracy for three PINNs. Run python benchmarks/bench_domains.py."""

import json
import math
import os
import subprocess
import time

import torch
from shared import ROOT, environment, graph_call, soliton, vortex  # isort: split

from common import autograd_derivatives, mean_square

import fltorch as fl

CASES = {"NLS": (1, 2), "Basket": (5, 1), "Flow": (2, 3)}
CONFIGS = [(lr, s) for lr in (0.003, 0.01, 0.03) for s in (0.2, 0.5)]
BUDGET = 5.0
OUT = ROOT / "results" / "domains.json"


def basket(x):
    # Independent log prices, rate .03, volatility .2, strike one.
    m = x[:, :5].mean(1, keepdim=True)
    t = x[:, 5:]
    var = 0.008 * t
    mu = m + 0.01 * t
    sd = var.clamp_min(1e-30).sqrt()
    return torch.exp(-0.03 * t) * (
        torch.exp(mu + var / 2) * torch.special.ndtr((mu + var) / sd) - torch.special.ndtr(mu / sd)
    )


def relative(a, b):
    return ((a - b).norm() / b.norm()).item()


def problem(case, seed, device="cuda"):
    d, out = CASES[case]
    torch.manual_seed(seed)
    net = fl.mlp([d + 1, 24, 24, out]).to(device)
    if case == "Flow":
        net.coeff = torch.nn.Parameter(torch.tensor([0.5, 0.25], device=device))
    rng = torch.Generator(device).manual_seed(700 + seed)
    width = {"NLS": 6.0, "Basket": 0.4, "Flow": 1.0}[case]

    def draw(n):
        z = torch.rand(n, d + 1, device=device, generator=rng)
        z[:, :d] = (2 * z[:, :d] - 1) * width
        return z

    def exact(z):
        if case == "NLS":
            return soliton(z)
        if case == "Basket":
            return basket(z)
        return vortex(z, 0.6)

    x = draw(1024)
    b = draw(512)
    channels = min(2, out)
    if case == "Flow":
        y = exact(b)[:, :2]
        y = y + 0.01 * y.std(0, correction=0) * torch.randn(y.shape, device=device, generator=rng)
    else:
        face = torch.randint(d, (256, 1), device=device, generator=rng)
        sign = 2 * torch.randint(2, (256, 1), device=device, generator=rng) - 1
        b[:256].scatter_(1, face, width * sign.double())
        b[256:, -1] = 0
        y = exact(b)
    test = draw(16384)
    target = exact(test)[:, :channels]

    def pde(model, auto):
        dims = list(range(d))
        u, g, laps = (
            autograd_derivatives(model, x, dims) if auto else fl.forward_laplacian(model, x, dims=dims)
        )
        dt = g[:, :, -1]
        if case == "NLS":
            return torch.cat([-dt[:, 1:], dt[:, :1]], 1) + 0.5 * laps + u.square().sum(1, keepdim=True) * u
        if case == "Basket":
            return dt - 0.02 * laps - 0.01 * g[:, :, :d].sum(2) + 0.03 * u
        c, nu = model.coeff if model is net else (1.0, 0.1)
        j = g[:, :2, :2]
        mom = dt[:, :2] + c * (j @ u[:, :2, None]).squeeze(-1) + g[:, 2, :2] - nu * laps[:, :2]
        return torch.cat([mom, j[:, 0, 0:1] + j[:, 1, 1:2]], 1)

    def blocks(auto=False):
        return [pde(net, auto), 3 * (net(b)[:, :channels] - y)]

    @torch.no_grad()
    def score():
        return relative(net(test)[:, :channels], target)

    def extra():
        if case == "Flow":
            c, nu = net.coeff.detach().tolist()
            return dict(c=c, nu=nu, c_error=abs(c - 1), nu_error=abs(nu / 0.1 - 1))
        if case == "Basket":
            z = test.detach().requires_grad_()

            def delta(fn):
                return torch.autograd.grad(fn(z).sum(), z)[0][:, :d] / z[:, :d].exp()

            return dict(delta=relative(delta(net), delta(exact)))
        with torch.no_grad():
            z = torch.ones(4097, 2, device=device)
            z[:, 0] = torch.linspace(-6, 6, len(z), device=device)
            a, b0 = [torch.view_as_complex(fn(z).contiguous()) for fn in (net, exact)]

            def dot(v, w):
                return torch.trapezoid(v.conj() * w, z[:, 0])

            fidelity = dot(a, b0).abs().square() / (dot(a, a).real * dot(b0, b0).real)
            return dict(fidelity=fidelity.item(), terminal=relative(a, b0))

    def check():
        assert pde(exact, True).abs().max() < 1e-10

        def derivatives(auto):
            loss = mean_square(blocks(auto))
            return [loss, *torch.autograd.grad(loss, tuple(net.parameters()))]

        torch.testing.assert_close(derivatives(True), derivatives(False), atol=1e-11, rtol=1e-9)

    return net, blocks, score, extra, check


def run(case, seed, cfg, budget=BUDGET, device="cuda"):
    net, blocks, score, extra, check = problem(case, seed, device)
    if seed == 44:
        check()
    params = list(net.parameters())
    cuda = device == "cuda"

    def now():
        if cuda:
            torch.cuda.synchronize()
        return time.perf_counter()

    curve = [[0.0, score()]]
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    start = now()
    elapsed = 0.0
    tick = 1
    adam = steps = calls = 0
    switch = None

    def sample():
        nonlocal start, tick, elapsed
        elapsed = now() - start
        if elapsed >= tick / 4 or elapsed >= budget:
            before = now()
            curve.append([elapsed, score()])
            start += now() - before
            tick = int(elapsed * 4) + 1

    if cfg is None:
        opt = fl.LevenbergMarquardt(net)
        while elapsed < budget:
            opt.step(blocks)
            steps += 1
            sample()
    else:
        lr, fraction = cfg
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

        while elapsed < budget * fraction:
            for _ in range(5):
                replay()
                opt.step()
                adam += 1
            sample()
        switch = elapsed
        lb = torch.optim.LBFGS(
            params,
            lr=1.0,
            max_iter=5,
            history_size=100,
            line_search_fn="strong_wolfe",
            tolerance_grad=1e-12,
            tolerance_change=1e-14,
        )
        while elapsed < budget:
            lb.step(closure)
            steps += 1
            sample()
    return dict(
        case=case,
        seed=seed,
        config=cfg,
        seconds=elapsed,
        error=curve[-1][1],
        curve=curve,
        adam=adam,
        switch=switch,
        steps=steps,
        calls=calls,
        peak_mib=torch.cuda.max_memory_allocated() / 2**20 if cuda else None,
        **extra(),
    )


def main(output=None, metadata=None, device="cuda"):
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(min(8, os.cpu_count() or 8))
    rows = []
    env = environment()
    if metadata is None:
        env["revision"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    else:
        env.update(metadata)
    print({k: v for k, v in env.items() if k != "source_sha256"}, flush=True)

    def save(row):
        assert math.isfinite(row["error"])
        print(row["case"], row["seed"], row["config"], row["error"], flush=True)
        rows.append(row)
        (output or OUT).write_text(json.dumps(dict(environment=env, budget=BUDGET, rows=rows), indent=2))

    for i, case in enumerate(CASES):
        for cfg in [None, CONFIGS[0]]:
            run(case, 44, cfg, 0.45, device)
        trials = []
        for cfg in CONFIGS:
            row = run(case, 43, cfg, device=device)
            save(row)
            trials.append(row)
        best = min(trials, key=lambda r: r["error"])["config"]
        for seed in range(5):
            for cfg in [None, best] if (seed + i) % 2 else [best, None]:
                save(run(case, seed, cfg, device=device))


if __name__ == "__main__":
    main()
