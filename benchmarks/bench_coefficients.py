"""Time LM with an unknown spatial reaction coefficient. Run python -m benchmarks.bench_coefficients."""

import copy
import statistics
import time
from unittest.mock import patch

import torch

import fltorch as fl
import fltorch.jacobian as jac


def compare(device, count, repeats=9):
    torch.manual_seed(42)
    net = fl.mlp([1, 32, 32, 1]).to(device)
    net.coeff = torch.nn.Parameter(torch.zeros(count, device=device))
    x = torch.rand(512, 1, device=device)
    basis = torch.cos(torch.pi * x * torch.arange(count, device=device))
    data = torch.sin(x)
    state = copy.deepcopy(net.state_dict())
    opts = [fl.LevenbergMarquardt(net, jacobian="layerwise") for _ in range(2)]

    def residual():
        u, _, lap = fl.forward_laplacian(net, x, grad=False)
        reaction = torch.exp((basis @ net.coeff[:, None]) / count**0.5)
        return [lap + reaction * u, u - data]

    def sync():
        if device == "cuda":
            torch.cuda.synchronize()

    with patch.object(jac, "EXTRA_BATCH", 1):
        _, reference = opts[0].linearize(residual)
    _, actual = opts[1].linearize(residual)
    torch.testing.assert_close(actual, reference)
    times = [[], []]
    batch = jac.EXTRA_BATCH
    max_diff = 0.0
    for i in range(repeats + 2):
        opts[1].damping = opts[0].damping
        results = {}
        for j in (i % 2, 1 - i % 2):
            net.load_state_dict(state)
            with patch.object(jac, "EXTRA_BATCH", batch if j else 1):
                sync()
                start = time.perf_counter()
                info = opts[j].step(residual)
                sync()
                elapsed = 1000 * (time.perf_counter() - start)
            results[j] = info
            if i >= 2:
                times[j].append(elapsed)
            if j == 0:
                following = copy.deepcopy(net.state_dict())
        state = following
        assert results[0].trials == results[1].trials
        max_diff = max(max_diff, abs(results[0].loss - results[1].loss))
    before, after = map(statistics.median, times)
    print(
        f"{device} coefficients={count} {before:.2f} -> {after:.2f} ms ({before / after:.2f}x), "
        f"max |dJ|={(reference - actual).abs().max().item():.2e}, max |dloss|={max_diff:.2e}",
        flush=True,
    )


if __name__ == "__main__":
    torch.set_num_threads(4)
    for device in ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"]:
        for count in (32, 64):
            compare(device, count)
