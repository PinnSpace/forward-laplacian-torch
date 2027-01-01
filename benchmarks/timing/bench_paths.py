"""Time common derivative paths. Run with python benchmarks/timing/bench_paths.py."""

import statistics
import time

import torch

import fltorch as fl


def measure(device, case, d, h, train, n=1024):
    torch.manual_seed(0)
    net = fl.mlp([d] + [h] * (1 if case == "shallow" else 3) + [1]).to(device)
    x = torch.randn(n, d, device=device)
    A = torch.randn(d, d, device=device)
    dims = range(d - 1) if case == "partial" else None

    def run():
        net.zero_grad(set_to_none=True)
        if case == "dense":
            y = fl.forward_operator(net, x, A=A)
        else:
            y = fl.forward_laplacian(net, x, dims=dims)
        if train:
            sum(t.square().mean() for t in y).backward()

    with torch.set_grad_enabled(train):
        times = []
        for _ in range(18):
            if device == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            run()
            if device == "cuda":
                torch.cuda.synchronize()
            times.append(1000 * (time.perf_counter() - start))
    return statistics.median(times[3:])


if __name__ == "__main__":
    torch.set_num_threads(4)
    cases = [("shallow", 32, 128), ("dense", 256, 32), ("partial", 256, 32), ("standard", 4, 64)]
    for device in ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]:
        for case, d, h in cases:
            for train in [False, True]:
                ms = measure(device, case, d, h, train)
                print(f"{device} {case} train={train} {ms:.3f} ms", flush=True)
