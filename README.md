# forward-laplacian-torch

Second-order PDE operators and second-order optimisation for small PyTorch networks.

- **Forward Laplacian.** Value, gradient and `Δf`, or any `½ tr(A ∇²f) + b · ∇f`, in one forward pass and without a Hessian. Your `nn.Module` runs unchanged.
- **Levenberg–Marquardt / damped Gauss–Newton.** Exact `P × P` or Woodbury `N × N` solve, with adaptive damping. A step that does not lower the loss is undone.
- **Real and complex fields.** Two output channels are read as `ψ = u + iv`, for example for the time-dependent Schrödinger equation.

## Installation

```bash
pip install forward-laplacian-torch
```

Or directly from GitHub:

```bash
pip install git+https://github.com/PinnSpace/forward-laplacian-torch
```

The only dependency is PyTorch. Developed and tested with Python 3.13 and PyTorch 2.11, on CPU and CUDA.

## Example

Solve `u'' = -π² sin(πx)` on `(0, 1)` with `u(0) = u(1) = 0`:

```python
import math
import torch
import fltorch as fl

torch.set_default_dtype(torch.float64)
torch.manual_seed(0)

net = fl.mlp([1, 16, 16, 1], activation="tanh")
x = torch.linspace(0, 1, 64).unsqueeze(1)
ends = torch.tensor([[0.0], [1.0]])


def residuals():
    u, du, lap = fl.forward_laplacian(net, x)
    return [lap + math.pi**2 * torch.sin(math.pi * x), 10 * net(ends)]


opt = fl.LevenbergMarquardt(net)
for _ in range(100):
    info = opt.step(residuals)

print(info.loss, (net(x) - torch.sin(math.pi * x)).abs().max().item())
```

This prints a loss of `4.2e-07` and a maximum error of `7.2e-06`.

## Operators

For `Lf = ½ tr(A ∇²f) + b · ∇f`, the chain rule closes on `(f, ∇f, Lf)`:

```text
L σ(f) = σ'(f) Lf + ½ σ''(f) (∇f)ᵀ A (∇f)
```

```python
# Laplacian over space, time derivative from the gradient; x has columns (x, y, t)
u, du, lap = fl.forward_laplacian(net, x, dims=[0, 1])
u_t = du[..., 2]

# Fokker-Planck / Black-Scholes type operators; coefficients constant or per point
fl.forward_operator(net, x, A=A, drift=b)  # A: diagonal or full
fl.forward_operator(net, x, sigma=S, grad=False)  # A = S S^T, propagates rank(S) directions

# Schrödinger: channels (u, v) read as psi = u + iv
psi, dpsi, lap = fl.forward_laplacian(net, x, dims=[0, 1], complex_output=True)
residual = 1j * dpsi[..., 2] + 0.5 * lap - V * psi
```

`value` and `lap` have shape `(N, m)` and `grad` has shape `(N, m, d)`.

Supported: `nn.Linear`, `tanh`, `silu`, `gelu` (both forms), `sin`, `cos`, `exp`, `sigmoid`, `square`, `reciprocal`, scalar powers, `+ - * /`, `torch.cat`, feature slicing and feature sums. Skip connections and products of networks therefore work. Anything else raises `NotImplementedError`; add your own function with `jet.apply(f, df, d2f)`.

Helper modules: `FourierTimeEmbedding` (exactly periodic in time), `FourierFeatures`, `BoundaryLayerFeatures` (exponential profiles at the walls) and `BoxEnvelope` (exact zero Dirichlet values).

## Optimiser

`LevenbergMarquardt.step(residuals)` takes a closure that returns one or more residual blocks, real or complex, and minimises the sum of their mean squares. It solves `(JᵀJ + λD) δ = -Jᵀr`, or via the Woodbury identity:

```text
δ = -D⁻¹ Jᵀ (J D⁻¹ Jᵀ + λI)⁻¹ r
```

whichever system is smaller (`solver="auto"`).

- The Jacobian takes one backward pass per residual component, not per point. This requires that residual row `n` depends only on point `n` and that all parameters belong to `nn.Linear` layers. The first step checks it against autograd; if it fails, a slower general Jacobian is used and a warning is issued.
- The closure is re-evaluated at trial parameters. Resample points between steps, not inside the closure.
- Monotone decrease holds on the current points. It is not a guarantee about generalisation error.

`fit_sequential(model, windows, make_residuals, steps=...)` trains over causal time windows. Each window starts from the previous network and takes its initial condition from it. No first-order warm-up is needed.

## Accuracy

The test suite compares against `torch.func` and nested `torch.autograd` in `float64`, on CPU and CUDA, and requires a relative error below `1e-11` for values, gradients, operators and parameter Jacobians, for every activation, with real and complex output.

The `P × P` and Woodbury steps are required to agree to the same tolerance at moderate damping. As `λ → 0` the *larger* of the two systems becomes singular, and its step loses accuracy like `ε ||J||² / λ`. `solver="auto"` always picks the smaller one, which stays below `1e-11` against an SVD reference down to `λ = 1e-8` for full-rank `J`.

## Benchmarks

Intel i7-9700K (8 threads), NVIDIA RTX 2080 8 GB, Windows 11, Python 3.13.5, PyTorch 2.11.0+cu128, with 1 to 16 % background CPU load and an idle GPU before each run. All numbers are measured by [`benchmarks/bench.py`](https://github.com/PinnSpace/forward-laplacian-torch/blob/main/benchmarks/bench.py). Raw data and the remaining tables are in [`benchmarks/results/tables.md`](https://github.com/PinnSpace/forward-laplacian-torch/blob/main/benchmarks/results/tables.md).

### Laplacian

Laplacian of an MLP (4 hidden layers of width 64, `tanh`, `float32`) and the gradient of its mean square in all parameters, as in one PINN training step. Median time in ms / peak allocated memory in MiB.

CPU, 1024 points:

| d | fltorch | double autograd | `torch.func` hessian | `torch.func` jvp of grad |
|---:|---:|---:|---:|---:|
| 2 | **6.1** / 11 | 7.5 / 15 | 12.8 / 14 | 11.9 / 14 |
| 4 | **7.4** / 16 | 13.4 / 27 | 14.9 / 23 | 13.9 / 23 |
| 8 | **10.3** / 27 | 24.9 / 50 | 21.9 / 42 | 21.3 / 41 |
| 16 | **19.9** / 47 | 48.3 / 97 | 43.7 / 78 | 40.5 / 77 |
| 32 | **39.4** / 91 | 97.4 / 192 | 91.1 / 153 | 86.1 / 149 |

CUDA, 16384 points:

| d | fltorch | double autograd | `torch.func` hessian | `torch.func` jvp of grad |
|---:|---:|---:|---:|---:|
| 2 | **7.3** / 181 | 9.7 / 245 | 13.6 / 228 | 12.9 / 228 |
| 4 | **9.7** / 262 | 17.0 / 430 | 16.1 / 373 | 15.4 / 372 |
| 8 | **14.5** / 426 | 31.5 / 804 | 22.3 / 664 | 22.5 / 660 |
| 16 | **24.2** / 759 | 60.6 / 1563 | 39.2 / 1252 | 39.4 / 1236 |
| 32 | **43.9** / 1450 | 119.5 / 3130 | 74.2 / 2452 | 74.0 / 2388 |

![Time and peak memory over the input dimension](https://raw.githubusercontent.com/PinnSpace/forward-laplacian-torch/main/benchmarks/results/derivatives.png)

- Against the faster `torch.func` variant the gain is 1.9 to 2.2 times on the CPU and 1.5 to 1.8 times on the GPU. All methods scale linearly in `d`; the forward Laplacian has the smaller constant.
- With 1024 points on the GPU, kernel launches dominate and the time does not depend on `d` (5.6 ms, against 12.8 ms for `torch.func`). Double autograd launches kernels per dimension and reaches 107 ms at `d = 32`.
- When only the Laplacian is needed, without parameter gradients, double autograd uses *less* memory (62 against 486 MiB at `d = 32`, 16384 points), because it treats one dimension at a time. It takes twice as long.

### Levenberg–Marquardt step

Time in ms for 512 residuals of the 4D Helmholtz problem, `float64`:

| P | Jacobian CPU | P×P CPU | Woodbury CPU | Jacobian CUDA | P×P CUDA | Woodbury CUDA |
|---:|---:|---:|---:|---:|---:|---:|
| 641 | 4.1 | 3.6 | 2.3 | 6.1 | 4.7 | 3.8 |
| 2305 | 6.4 | 57 | 5.8 | 6.1 | 40 | 6.8 |
| 4993 | 10.0 | 357 | 12.1 | 6.1 | 233 | 11.9 |
| 8705 | 14.8 | 1525 | 32.4 | 6.0 | 962 | 19.1 |

### Convergence against Adam

Relative `L²` error against the exact solution, median (range) over three seeds; one seed for the 2D problem. Adam uses the same network, sampling distribution, batch size and `float64`, with a fresh batch every step and cosine decay; LM draws new points every 5 or 10 steps. It gets five times the training time of Levenberg–Marquardt (LM). Its learning rate was chosen per problem from `{0.003, 0.01, 0.03, 0.1}` on seed 0; `0.03` was best each time.

| problem | LM | time | Adam + forward Laplacian | Adam + autograd | time |
|---|---:|---:|---:|---:|---:|
| 4D Helmholtz (CUDA) | **1.9e-3** (1.4e-3 to 2.1e-3) | 7 s | 0.20 (0.18 to 0.22) | 0.88 (0.81 to 0.89) | 37 s |
| 1D Schrödinger (CPU) | **2.4e-3** (2.3e-3 to 2.6e-3) | 10 s | 0.23 (0.22 to 0.29) | 0.31 (0.25 to 0.32) | 48 s |
| 2D Schrödinger (CUDA) | **1.9e-2** | 30 s | 0.47 | 0.76 | 151 s |

![Error over training time](https://raw.githubusercontent.com/PinnSpace/forward-laplacian-torch/main/benchmarks/results/convergence.png)

The jumps in the Schrödinger curves mark the start of a new time window. Adam is still improving on the Helmholtz problem when its budget ends, so the table compares accuracy at a given time and says nothing about Adam's limit. The networks are small (about 700 to 1300 parameters), which is where a dense second-order method is at its best.

## Limitations

- `J` is stored densely, so memory grows as `N * P`. The optimiser is meant for networks with up to roughly `10^4` parameters.
- Parameters outside `nn.Linear`, such as a learnable PDE coefficient, use the slower general Jacobian.
- `torch.func.jvp` and `jacfwd` cannot differentiate through the elementwise rules; reverse mode can, to any order.

## Development

```bash
pip install -e ".[dev,bench]"
pytest
python examples/helmholtz_4d.py
python examples/schrodinger_oscillator.py --dim 1
python benchmarks/bench.py derivatives   # then lm-step, convergence, report
```

## License

MIT
