# fltorch

**Forward Laplacians and Levenberg–Marquardt training for physics-informed neural networks in PyTorch.**

Compute a network’s value, gradient and Laplacian in one forward pass without forming
the full Hessian. Use the operators with your own optimiser, or pass PDE and boundary
residuals directly to the fltorch least-squares solver.

[Quickstart](#quickstart) · [Benchmarks](#benchmarks) · [Tuning guide](https://github.com/PinnSpace/forward-laplacian-torch/blob/main/TUNING_GUIDE.md) · [Limitations](https://github.com/PinnSpace/forward-laplacian-torch/blob/main/LIMITATIONS.md) · [Examples](https://github.com/PinnSpace/forward-laplacian-torch/tree/main/examples/)

## Quickstart

Python 3.10+ and PyTorch 2.2+. The example runs on CPU.

```bash
python -m pip install --upgrade forward-laplacian-torch
```

Solve a one-dimensional Poisson equation with zero boundary values. The exact
solution is sin(πx). We check the trained network on a separate, denser grid.

```python
import math
import torch
import fltorch as fl

torch.manual_seed(0)
torch.set_default_dtype(torch.float64)
net = fl.mlp([1, 16, 16, 1], activation="tanh")
x = torch.linspace(0, 1, 258)[1:-1, None]
ends = torch.tensor([[0.0], [1.0]])


def residuals():
    _, _, lap = fl.forward_laplacian(net, x, grad=False)
    return [lap + math.pi**2 * torch.sin(math.pi * x), 10 * net(ends)]


solver = fl.LevenbergMarquardt(net)
for _ in range(100):
    solver.step(residuals)

with torch.no_grad():
    test = torch.linspace(0, 1, 1001)[:, None]
    print((net(test) - torch.sin(math.pi * test)).abs().max().item())
```

It prints the largest error, about 1e-5 or smaller, after a few seconds on a CPU.

**Before tuning a new problem**, read the [tuning guide](https://github.com/PinnSpace/forward-laplacian-torch/blob/main/TUNING_GUIDE.md).
Count scalar residuals and trainable parameters. When parameters outnumber
residuals, try fresh points between steps and monitor error on unseen points.
Keep each batch fixed during a step. For large systems, compare Woodbury,
`step_chunked` and matrix-free conjugate gradients.

The installed guides are available offline to users and coding agents.

```bash
python -m fltorch.guide
python -m fltorch.guide tuning
python -m fltorch.guide limits
```

## Benchmarks

How much error remains after three seconds of training? Both methods start
from identical weights and fixed training points on an RTX 2080 in FP64.
Both studies used the solver code from `8087727` before packaging 0.5.0.

- **PyTorch** uses nested autograd, fused Adam and L-BFGS with Strong Wolfe line search. CUDA graphs replay the loss and backward pass.
- **fltorch** uses the Forward Laplacian and default Levenberg–Marquardt (LM).

The table gives median relative L² error on 8,192 unseen points and actual median
training time over three paired seeds. We selected the Adam rate and switch time
on a separate seed. The inverse flow score measures velocity.

<!-- matched:start -->
| Problem | Adam then L-BFGS | fltorch LM | Adam rate | Switch at |
|---|---:|---:|---:|---:|
| Viscous Burgers (1D) | 0.023% (3.08 s) | 4.62e-05% (3.01 s) | 0.01 | 20% |
| Free Schrödinger (1D) | 37% (3.07 s) | 0.0294% (3.02 s) | 0.01 | 50% |
| Poisson (8D) | 3.08% (3.07 s) | 0.201% (3.01 s) | 0.01 | 50% |
| Inverse Navier–Stokes (2D) | 1.96% (3.09 s) | 0.0124% (3.01 s) | 0.003 | 20% |

LM had lower field error in **12 of 12 paired runs**.
<!-- matched:end -->

These small networks have two hidden layers of width 24. Both the optimiser
and differentiation method change. Error ratios at a deadline do not measure
speedup. See the [protocol](https://github.com/PinnSpace/forward-laplacian-torch/blob/main/benchmarks/results/matched.md), [raw runs](https://github.com/PinnSpace/forward-laplacian-torch/blob/main/benchmarks/results/matched.json)
and [error ranges](https://github.com/PinnSpace/forward-laplacian-torch/blob/main/benchmarks/results/matched.png).

### Time to accuracy

A separate five-seed study tracks a nonlinear Schrödinger soliton, a five-asset
Black–Scholes basket call and inverse Navier–Stokes with noisy observations.
Shading shows the middle half of the runs. Lower is better.

![Relative field error versus training time on three applications](https://raw.githubusercontent.com/PinnSpace/forward-laplacian-torch/main/benchmarks/results/domains.png)

[Time to target, fidelity, delta and parameter errors](https://github.com/PinnSpace/forward-laplacian-torch/blob/main/benchmarks/results/domains.md) · [Raw runs](https://github.com/PinnSpace/forward-laplacian-torch/blob/main/benchmarks/results/domains.json)

### Reproduce the results

From a checkout of [the repository](https://github.com/PinnSpace/forward-laplacian-torch),
install the benchmark dependencies and choose a command.

```bash
python -m pip install -e ".[dev,bench]"
python reproduce.py --check          # CPU checks, no training
python reproduce.py                  # Four problems, CUDA
python reproduce.py --suite domains  # Three applications, CUDA
```

New runs write reports and raw data under `reproductions/`. The [benchmark index](https://github.com/PinnSpace/forward-laplacian-torch/blob/main/benchmarks/README.md)
links to the scripts, equations and measurement protocols. See [known failure cases](https://github.com/PinnSpace/forward-laplacian-torch/blob/main/LIMITATIONS.md)
for an example where fixed-point LM loses to Adam.

## Development

Run `python -m pytest` and `python -m ruff check .` from the checkout.
See [AGENTS.md](https://github.com/PinnSpace/forward-laplacian-torch/blob/main/AGENTS.md) for implementation and validation guidance.

[MIT license](https://github.com/PinnSpace/forward-laplacian-torch/blob/main/LICENSE) · [Citation](https://github.com/PinnSpace/forward-laplacian-torch/blob/main/CITATION.cff)
