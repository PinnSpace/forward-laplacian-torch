"""Recover convection and viscosity from velocity alone. Run python -m benchmarks.bench_inverse_ns."""

import json
import sys
import time
from pathlib import Path
from statistics import median

import torch

import fltorch as fl


def exact(x, speed, scale=1.0):
    # Galilean translation at unit convection. For speed zero, rescaling
    # pressure by scale gives a solution for every convection coefficient.
    a, b, t = x.unbind(1)
    a = a - speed * t
    decay = torch.exp(-0.2 * t)
    return torch.stack(
        [
            speed + torch.sin(a) * torch.cos(b) * decay,
            -torch.cos(a) * torch.sin(b) * decay,
            scale * 0.25 * (torch.cos(2 * a) + torch.cos(2 * b) - 2) * decay**2,
        ],
        1,
    )


def residual(net, x, c, nu):
    u, g, lap = fl.forward_laplacian(net, x, dims=[0, 1])
    j = g[:, :2, :2]
    adv = (j @ u[:, :2, None]).squeeze(-1)
    return torch.cat(
        [
            g[:, :2, 2] + c * adv + g[:, 2, :2] - nu * lap[:, :2],
            j.diagonal(dim1=1, dim2=2).sum(1, keepdim=True),
        ],
        1,
    )


def run(seed, speed, noise, steps=100, nobs=256):
    torch.manual_seed(seed)
    gen = torch.Generator("cuda").manual_seed(seed + 100)

    def points(n):
        x = torch.rand(n, 3, device="cuda", generator=gen)
        x[:, :2] = 2 * x[:, :2] - 1
        return x

    obs = points(nobs)
    y = exact(obs, speed)[:, :2]
    y = y + noise * (y - y.mean(0)).square().mean(0).sqrt() * torch.randn(
        y.shape, device="cuda", generator=gen
    )
    net = fl.mlp([3, 24, 24, 3]).cuda()
    net.coeff = torch.nn.Parameter(torch.tensor([0.5, 0.25], device="cuda"))
    opt = fl.LevenbergMarquardt(net)

    def closure():
        return [residual(net, x, *net.coeff), 2 * (net(obs)[:, :2] - y)]

    torch.cuda.synchronize()
    start = time.perf_counter()
    for i in range(steps):
        if i % 5 == 0:
            x = points(768)
        opt.step(closure)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    with torch.no_grad():
        test = points(8192)
        c, nu = net.coeff.tolist()
        truth = exact(test, speed)[:, :2]
        err = ((net(test)[:, :2] - truth).norm() / truth.norm()).item()
        rms = residual(net, test, c, nu).square().mean().sqrt().item()
    return dict(
        nobs=nobs, seed=seed, speed=speed, noise=noise, c=c, nu=nu, velocity=err, rms=rms, seconds=seconds
    )


def main():
    torch.set_default_dtype(torch.float64)
    x = torch.rand(128, 3, device="cuda")
    for speed, c in [(0.0, 0.5), (0.0, 1.5), (0.6, 1.0)]:
        r = residual(lambda z, s=speed, k=c: exact(z, s, k), x, c, 0.1)
        assert r.abs().max() < 1e-12
    print(torch.cuda.get_device_name(), torch.__version__, flush=True)
    run(42, 0.6, 0.0, 3)

    dense = "--dense" in sys.argv
    rows = []
    for speed, noise in [(0.6, 0.0), (0.6, 0.01), (0.6, 0.05), (0.0, 0.0)]:
        if dense and not noise:
            continue
        for seed in range(3):
            row = run(seed, speed, noise, nobs=2048 if dense else 256)
            print(row, flush=True)
            rows.append(row)
            Path(__file__).with_name("archive").joinpath("studies").joinpath(
                "inverse_ns_dense.json" if dense else "inverse_ns.json"
            ).write_text(json.dumps(rows, indent=2))
        group = rows[-3:]
        print(
            "Median relative errors (%) and seconds",
            median(abs(r["c"] - 1) * 100 for r in group),
            median(abs(r["nu"] / 0.1 - 1) * 100 for r in group),
            median(r["velocity"] * 100 for r in group),
            median(r["seconds"] for r in group),
            flush=True,
        )


if __name__ == "__main__":
    main()
