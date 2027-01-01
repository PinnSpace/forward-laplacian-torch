"""Compare CUDA fusion and graph replay independently. Run python benchmarks/timing/bench_fused.py."""

from functools import partial

import torch
from bench_cuda import measure

import fltorch as fl


def compare(n, d, depth, train):
    torch.manual_seed(0)
    model = fl.mlp([d] + [64] * depth + [1]).cuda()
    x = torch.randn(n, d, device="cuda")
    params = tuple(model.parameters())

    def run(fn):
        y = fn(x)
        if not train:
            return y.value, y.lap
        return y.value, y.lap, *torch.autograd.grad(y.lap.square().mean(), params)

    times = []
    reference = None
    for capture in (False, True):
        for fused in (False, True):
            if capture:
                fn = fl.capture_laplacian(model, x, grad=False, fused=fused)
            else:
                fn = partial(fl.forward_laplacian, model, grad=False, fused=fused)
            result = tuple(t.detach() for t in run(fn))
            if reference is None:
                reference = result
            torch.testing.assert_close(result, reference, rtol=2e-4, atol=2e-6)
            times.append(measure(partial(run, fn)))
            del fn
    base, fused, graph, both = times
    print(
        f"{'train' if train else 'eval ':5} {n:5} {d:2} {depth:2} | "
        f"{base:6.3f} {fused:6.3f} {graph:6.3f} {both:6.3f} | "
        f"{base / fused:.2f}x {graph / both:.2f}x {base / both:.2f}x",
        flush=True,
    )


if __name__ == "__main__":
    print(torch.cuda.get_device_name(), torch.__version__)
    print("mode      N  d  L |   base  fused  graph   both | fusion  extra  total")
    for train in (False, True):
        with torch.set_grad_enabled(train):
            for n, d, layers in [(1024, 4, 4), (1024, 4, 8), (16384, 2, 4), (16384, 4, 4), (16384, 8, 4)]:
                compare(n, d, layers, train)
