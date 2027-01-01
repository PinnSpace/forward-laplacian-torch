"""Compare eager and captured Laplacians. Run python benchmarks/timing/bench_cuda.py."""

import copy
import statistics
import time

import torch

import fltorch as fl

WIDTH = 64


def measure(fn, repeats=50):
    samples = []
    for i in range(repeats + 5):
        torch.cuda.synchronize()
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        if i >= 5:
            samples.append(1000 * (time.perf_counter() - start))
    return statistics.median(samples)


def compare(n, d, mode):
    torch.manual_seed(0)
    model = fl.mlp([d, WIDTH, WIDTH, WIDTH, WIDTH, 1]).cuda()
    replica = copy.deepcopy(model)
    x = torch.randn(n, d, device="cuda")
    adam = mode == "adam"

    def eager(z):
        return fl.forward_laplacian(model, z, grad=not adam)

    torch.cuda.synchronize()
    start = time.perf_counter()
    replay = fl.capture_laplacian(replica, x, grad=not adam)
    torch.cuda.synchronize()
    setup = 1000 * (time.perf_counter() - start)
    torch.testing.assert_close(eager(x), replay(x))

    def workload(net, derivatives):
        params = tuple(net.parameters())
        if mode == "evaluate":
            return lambda: derivatives(x)
        if mode == "train":
            # Same loss and parameter subset as derivative_call in archive/scripts/bench.py.
            return lambda: torch.autograd.grad(derivatives(x).lap[:, 0].square().mean(), params[:-1])
        opt = torch.optim.Adam(params, lr=0.001, fused=True)

        def step():
            opt.zero_grad(set_to_none=True)
            points = torch.rand_like(x)
            u, _, lap = derivatives(points)
            loss = (lap + u - points.sin().sum(1, keepdim=True)).square().mean()
            loss.backward()
            opt.step()

        return step

    baseline, accelerated = workload(model, eager), workload(replica, replay)
    if mode == "train":
        torch.testing.assert_close(baseline(), accelerated())
    torch.manual_seed(1)
    before = measure(baseline)
    torch.manual_seed(1)
    after = measure(accelerated)
    if adam:
        torch.testing.assert_close(model.state_dict(), replica.state_dict())
    print(
        f"{mode:8} N={n:5} d={d}   {before:.3f} -> {after:.3f} ms   "
        f"{before / after:.2f}x   setup {setup:.0f} ms",
        flush=True,
    )


if __name__ == "__main__":
    print(torch.cuda.get_device_name(), torch.__version__)
    for mode in ("evaluate", "train", "adam"):
        with torch.set_grad_enabled(mode != "evaluate"):
            for n, d in [(1024, 2), (1024, 4), (1024, 8), (16384, 4)]:
                compare(n, d, mode)
