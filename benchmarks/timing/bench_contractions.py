"""Compare automatic MLP contractions with the previous paths on the same weights."""

import argparse
import copy
import statistics
import time
from contextlib import contextmanager
from unittest.mock import patch

import torch

import fltorch as fl
from fltorch import laplacian


@contextmanager
def previous(device):
    # Keep the existing QR and projected-metric shortcuts available for the baseline.
    disable = {device: float("inf")}
    with patch.dict(laplacian._PAIR_MIN, disable), patch.dict(laplacian._DIRECTION_MIN, disable):
        yield


def setup(device, case):
    torch.manual_seed(0)
    n, sizes = (8192, [128, 32, 256, 1]) if case == "full" else (2048, [100, 128, 128, 1])
    return fl.mlp(sizes).to(device), n, sizes[0]


def synchronize(device):
    if device == "cuda":
        torch.cuda.synchronize()


def evaluate(net, x, case, sigma):
    if case == "sigma":
        return fl.forward_operator(net, x, sigma=sigma)
    return fl.forward_laplacian(net, x, dims=range(5) if case == "partial" else None)


def compare_adam(device, case, repeats):
    base, n, d = setup(device, case)
    factor = torch.randn(d, 5, device=device) / 5**0.5

    def measure():
        torch.manual_seed(41)
        net = copy.deepcopy(base)
        opt = torch.optim.Adam(net.parameters(), lr=0.001, fused=device == "cuda")
        times = []
        synchronize(device)
        for _ in range(5 + repeats):
            start = time.perf_counter()
            x = torch.rand(n, d, device=device) - 0.5
            opt.zero_grad(set_to_none=True)
            sigma = x.unsqueeze(-1) * factor if case == "sigma" else None
            u, g, lap = evaluate(net, x, case, sigma)
            residual = lap + (g.squeeze(1) * x).sum(1, keepdim=True) - u + 1
            loss = residual.square().mean()
            loss.backward()
            opt.step()
            synchronize(device)
            times.append(1000 * (time.perf_counter() - start))
        return statistics.median(times[5:]), loss.item()

    with previous(device):
        before, loss0 = measure()
    after, loss1 = measure()
    print(
        f"{device} {case} Adam {before:.3f} -> {after:.3f} ms ({before / after:.2f}x), "
        f"last batch loss {loss0:.7g} -> {loss1:.7g}",
        flush=True,
    )


def compare(device, case, train, repeats):
    net, n, d = setup(device, case)
    x = torch.randn(n, d, device=device)
    sigma = torch.randn(n, d, 5, device=device) / 5**0.5 if case == "sigma" else None

    def run():
        net.zero_grad(set_to_none=True)
        out = evaluate(net, x, case, sigma)
        if train:
            sum(t.square().mean() for t in out).backward()
        return out

    def snapshot():
        return [t.detach().clone() for t in run()] + [p.grad.clone() for p in net.parameters() if train]

    def measure():
        for _ in range(4):
            run()
        net.zero_grad(set_to_none=True)
        synchronize(device)
        if device == "cuda":
            base = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
        times = []
        for _ in range(repeats):
            start = time.perf_counter()
            run()
            synchronize(device)
            times.append(1000 * (time.perf_counter() - start))
        peak = (torch.cuda.max_memory_allocated() - base) / 2**20 if device == "cuda" else None
        return statistics.median(times), peak

    with torch.set_grad_enabled(train):
        with previous(device):
            expected = snapshot()
            before, old_peak = measure()
        errors = []
        for a, b in zip(snapshot(), expected, strict=True):
            err = (a - b).norm() / b.norm().clamp_min(1e-12)
            errors.append(err.item())
            assert err < 1e-4, (case, err)
        after, peak = measure()
    memory = f", {old_peak:.1f} -> {peak:.1f} MiB" if peak is not None else ""
    print(
        f"{device} {case} train={train} {before:.3f} -> {after:.3f} ms "
        f"({before / after:.2f}x){memory}, max relative error {max(errors):.2e}",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--device", choices=["cuda", "cpu"], default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument("--adam", action="store_true", help="time full Adam steps with fresh points")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    torch.set_num_threads(4)
    print(torch.__version__, torch.cuda.get_device_name() if args.device == "cuda" else "CPU")
    for case in ["sigma", "partial", "full"]:
        if args.adam:
            compare_adam(args.device, case, args.repeats)
            continue
        for train in [False, True]:
            compare(args.device, case, train, args.repeats)
