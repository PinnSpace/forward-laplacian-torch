"""Compare whole matrix-free LM steps. Run python benchmarks/timing/bench_chunked_cg.py [--target]."""

import argparse
import copy
import statistics
import time

import torch

import fltorch as fl


def compare(d, width, n, chunk, repeats=7, target=None):
    torch.manual_seed(123)
    net = fl.mlp([d, width, width, 1]).cuda()
    x = torch.rand(n, d, device="cuda") - 0.5
    initial = copy.deepcopy(net.state_dict())

    def residuals():
        for z in x.split(chunk):
            yield fl.forward_laplacian(net, z, grad=False).lap + 1

    opts = [
        fl.LevenbergMarquardt(net, solver="cg", cg_batch_chunks=batch, tolerance=1e-3, cg_max_iters=16)
        for batch in (False, True)
    ]
    if target is not None:
        for opt in opts:
            opt.step_chunked(residuals)
            net.load_state_dict(initial)
            opt.reset(damping=1e-2)
        for opt in reversed(opts):
            net.load_state_dict(initial)
            torch.cuda.synchronize()
            start = time.perf_counter()
            for step in range(1, 31):  # noqa: B007 - report the final step below
                info = opt.step_chunked(residuals)
                if info.loss < target:
                    break
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            print(f"batched={opt.cg_batch_chunks} steps={step} loss={info.loss:.3e} time={elapsed:.3f}s")
        return
    times = [[], []]
    losses = [[], []]
    trials = [0, 0]
    peaks = [0, 0]
    # Both solvers start each pair from the same parameters and damping. Alternate
    # the order and advance along the reference trajectory after every pair.
    for i in range(repeats + 2):
        opts[1].damping = opts[0].damping
        for j in (i % 2, 1 - i % 2):
            net.load_state_dict(initial)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            start = time.perf_counter()
            info = opts[j].step_chunked(residuals)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            if i >= 2:
                times[j].append(elapsed * 1000)
                peaks[j] = max(peaks[j], torch.cuda.max_memory_allocated() - base)
                losses[j].append(info.loss)
                trials[j] += info.trials
            if j == 0:
                following = copy.deepcopy(net.state_dict())
        initial = following
    before, after = map(statistics.median, times)
    differences = [abs(a - b) / a for a, b in zip(*losses, strict=True)]
    print(
        f"d={d} H={width} N={n} chunk={chunk} | {before:.1f} -> {after:.1f} ms "
        f"({before / after:.2f}x) | peak {peaks[0] / 2**20:.1f} -> {peaks[1] / 2**20:.1f} MiB "
        f"| trials {trials[0]} -> {trials[1]} "
        f"| relative loss difference median {statistics.median(differences):.2e}, max {max(differences):.2e}",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", action="store_true", help="time independent runs to loss below 1e-4")
    print(torch.cuda.get_device_name(), torch.__version__)
    if parser.parse_args().target:
        compare(4, 64, 8192, 256, target=1e-4)
    else:
        for case in [(4, 64, 4096, 256), (4, 64, 8192, 256), (4, 64, 8192, 512), (20, 128, 4096, 512)]:
            compare(*case)
