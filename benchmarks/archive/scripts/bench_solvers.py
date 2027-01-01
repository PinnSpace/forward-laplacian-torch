"""Matched-time solver comparison. Run python benchmarks/archive/scripts/bench_solvers.py on CUDA."""

import json
import statistics
import time
from pathlib import Path

import torch
from ml_stress import (
    Basket,
    OscillatorRing,
    centered_draw,
    fl,
    helmholtz_closure,
    mlp,
    nls_residual,
    relative_l2,
    ridge,
    soliton,
)

OUT = Path(__file__).resolve().parents[1] / "studies" / "solver_comparison.json"
CASES = {"helm4": 1.5, "poisson20": 1.5, "soliton": 1.5, "bs10": 1.5, "qm20": 1.0, "qm100": 2.65}
RATES = (0.003, 0.01, 0.03)
METHODS = ("LM", "Adam", "Adam+LBFGS")


def problem(name, seed):
    gen = torch.Generator("cuda").manual_seed(seed)
    test_seed = 999999 if seed == 43 else 1000000
    vg = torch.Generator("cuda").manual_seed(test_seed)

    def points(n, d):
        return torch.rand(n, d, device="cuda", generator=vg)

    if name.startswith("qm"):
        ring = OscillatorRing(int(name[2:]), device="cuda")
        net = mlp([2, 16, 16, 1], "cuda", seed=seed)
        x, z = ring.sample(512, seed), ring.sample(4096, test_seed)

        def residual():
            _, grad, lap = ring.pair_sum(net, x)
            return [ring.residual(x, grad, lap)]

        return net, residual, lambda: relative_l2(ring.pair_sum(net, z)[1], ring.exact(z)[1])

    if name == "soliton":
        net = mlp([2, 32, 32, 2], "cuda", seed=seed)
        scale = torch.tensor([12.0, 1.0], device="cuda")
        offset = torch.tensor([6.0, 0.0], device="cuda")
        x, x0, xb = [torch.rand(n, 2, device="cuda", generator=gen) * scale - offset for n in (1024, 128, 64)]
        x0[:, 1] = 0
        xb[:32, 0], xb[32:, 0] = -6, 6
        z = points(8192, 2) * scale - offset
        u0, ub = soliton(x0), soliton(xb)

        def residual():
            out = fl.forward_laplacian(net, x, dims=[0], complex_output=True)
            return [nls_residual(out.value, out.grad[..., 1], out.lap), net(x0) - u0, net(xb) - ub]

        exact = soliton
    elif name == "bs10":
        basket = Basket(10, 5, "cuda")
        net = mlp([11, 64, 64, 1], "cuda", seed=seed)
        x, x0, xb = (
            basket.sample(768, gen),
            basket.sample(512, gen, tau=0.01),
            basket.sample(256, gen, wall=True),
        )
        exact = basket.exact
        u0, ub = exact(x0), exact(xb)
        z = basket.sample(20000, vg)

        def residual():
            return [basket.factored(net, x), 10 * (net(x0) - u0), 10 * (net(xb) - ub)]
    elif name == "helm4":
        net = mlp([4, 32, 32, 1], "cuda", seed=seed)
        residual, exact = helmholtz_closure(net, 1024, "cuda", seed)
        z = points(20000, 4)
    elif name == "poisson20":
        net = mlp([20, 32, 32, 1], "cuda", seed=seed)
        residual = centered_draw(net, 20, gen)
        z = points(20000, 20) - 0.5

        def exact(t):
            return ridge(t + 0.5)
    else:
        raise ValueError(name)
    return net, residual, lambda: relative_l2(net(z), exact(z))


def capture(net, residual):
    # Replay writes the same grad buffers on each call. Only parameters change.
    def backward():
        net.zero_grad(set_to_none=True)
        loss = sum(r.abs().square().sum() / len(r) for r in residual())
        loss.backward()
        return loss

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            backward()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        loss = backward()

    def replay():
        graph.replay()
        return loss.detach().clone()

    return replay


def run(name, seed, method, lr, budget):
    net, residual, error = problem(name, seed)
    adam_steps = steps = evaluations = 0
    torch.cuda.synchronize()
    start = time.perf_counter()
    if method == "LM":
        opt = fl.LevenbergMarquardt(net, tolerance=1e-3 if name == "bs10" else 0.0)
    else:
        adam = torch.optim.Adam(net.parameters(), lr=lr, fused=True)
        if method == "Adam+LBFGS":
            lb = torch.optim.LBFGS(
                net.parameters(),
                lr=1.0,
                max_iter=1,
                history_size=50,
                line_search_fn="strong_wolfe",
                tolerance_grad=1e-12,
                tolerance_change=1e-14,
            )
        replay = capture(net, residual)

        def closure():
            nonlocal evaluations
            evaluations += 1
            return replay()

    torch.cuda.synchronize()
    setup = elapsed = time.perf_counter() - start
    while elapsed < budget:
        if method == "LM":
            opt.step(residual)
        elif method == "Adam" or elapsed < budget / 2:
            closure()
            adam.step()
            adam_steps += 1
        else:
            lb.step(closure)
        steps += 1
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
    with torch.no_grad():
        err = error()
    return dict(
        case=name,
        seed=seed,
        method=method,
        lr=lr,
        budget=budget,
        seconds=elapsed,
        setup=setup,
        steps=steps,
        adam_steps=adam_steps,
        backward_calls=evaluations if method != "LM" else None,
        error=err,
    )


def main():
    torch.set_num_threads(4)
    torch.set_default_dtype(torch.float64)
    rows = []
    results = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, runs=rows)
    for name, budget in CASES.items():
        for method in METHODS:
            run(name, 10, method, 0.01, 0.15)
        rates = {"LM": None}
        for method in METHODS[1:]:
            trials = [run(name, 43, method, lr, budget) for lr in RATES]
            rows.extend(trials)
            rates[method] = min(trials, key=lambda r: r["error"])["lr"]
            print(name, method, "validation", [(r["lr"], round(r["error"], 6)) for r in trials], flush=True)
        for seed in range(3):
            for method in METHODS[seed:] + METHODS[:seed]:
                row = run(name, seed, method, rates[method], budget)
                rows.append(row)
                print(
                    name,
                    seed,
                    method,
                    round(row["error"], 7),
                    row["steps"],
                    round(row["seconds"], 3),
                    flush=True,
                )
        OUT.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        for method in METHODS:
            sample = [
                r["error"] for r in rows if r["case"] == name and r["seed"] != 43 and r["method"] == method
            ]
            print(name, method, "median", statistics.median(sample), flush=True)


if __name__ == "__main__":
    main()
