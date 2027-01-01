# forward-laplacian-torch

Second-order PDE operators and second-order optimisation for small PyTorch networks.

- **Forward Laplacian.** Value, gradient and `Δf`, or any `½ tr(A ∇²f) + b · ∇f`, in one forward pass and without a Hessian. Your `nn.Module` runs unchanged.
- **Levenberg–Marquardt / damped Gauss–Newton.** Exact `P × P`, Woodbury `N × N` or matrix-free conjugate gradients, with adaptive damping. A step that does not lower the loss is undone.
- **Real and complex fields.** Two output channels are read as `ψ = u + iv`, for example for the time-dependent Schrödinger equation.

[Install](#installation) | [Example](#example) | [Benchmarks](#benchmarks) | [Benchmark code and results](benchmarks/README.md) | [Tuning guide](TUNING_GUIDE.md)

> [!IMPORTANT]
> **Read the [tuning guide](TUNING_GUIDE.md#where-to-start) before benchmarking your own PDE.**
> For coding agents, ask them to run `python -m fltorch.guide` before choosing a solver.
> Start with your parameter count, number of residuals and target accuracy.
> The guide explains when to change precision, switch solvers or split a long time interval into windows.

## Independent verification

After installing the [benchmark dependencies](benchmarks/README.md#independent-reproduction),
run these commands from the repository root.

```bash
python reproduce.py --check
python reproduce.py
```

The first command checks seven analytic solutions and derivative agreement on CPU
and validates both saved datasets. The second runs the four main CUDA comparisons
and writes new Markdown and JSON under `reproductions/`. Use `--suite domains` for
quantum mechanics, finance and fluid dynamics, or `--suite all` for both suites.

**Check the sampling regime.** In the [100D Poisson stress test](LIMITATIONS.md#sampling-and-generalisation),
LM on fixed points lost to Adam despite a training loss near 1e-12.
Read the [limitations](LIMITATIONS.md), [tuning guide](TUNING_GUIDE.md#collocation-points)
and [agent instructions](AGENTS.md) before interpreting a timing claim.

## Benchmarks

[Browse all experiments, source code and raw results](benchmarks/README.md)

How accurately can a small physics-informed neural network solve a PDE in three seconds?
We trained the same FP64 network from the same weights on the same points with two methods.

- **PyTorch** computes spatial derivatives with nested autograd, trains with fused Adam and finishes with L-BFGS using Strong Wolfe line search. CUDA graphs replay the loss and backward pass.
- **fltorch** computes derivatives with the Forward Laplacian and trains with the default Levenberg–Marquardt (LM) solver.

Adam followed by L-BFGS is a common [PINN benchmark](https://proceedings.mlr.press/v235/rathore24a.html).
This comparison changes both the derivative implementation and the optimiser.
[Separate derivative timings](benchmarks/archive/audit/audit.md#laplacian-and-parameter-gradients) isolate the cost of differentiation.

![Median relative field error and ranges across three seeds for both training methods](benchmarks/results/matched.png)

### Fixed training points on an RTX 2080

We followed the [small-network recommendations](TUNING_GUIDE.md#where-to-start)
by using FP64 and default LM settings. For the inverse problem we grouped both
[unknown coefficients](TUNING_GUIDE.md#unknown-pde-coefficients) in one parameter tensor.
Only the PyTorch baseline used CUDA graph replay. Both methods kept the same
1,024 interior points throughout training, with no resampling or time windows.

Each cell gives **median relative L² error as a percentage** on 8,192 unseen points and median training time in parentheses.
Lower is better. The inverse problem scores velocity alone. Each method finishes its current step or block at the deadline.

<!-- matched:start -->
| Problem | Adam then L-BFGS | fltorch LM | Adam rate | Switch at |
|---|---:|---:|---:|---:|
| Viscous Burgers (1D) | 0.023% (3.01 s) | 5.27e-05% (3.01 s) | 0.01 | 20% |
| Free Schrödinger (1D) | 37.3% (3.05 s) | 0.0287% (3.01 s) | 0.01 | 50% |
| Poisson (8D) | 2.51% (3.10 s) | 0.209% (3.01 s) | 0.01 | 20% |
| Inverse Navier–Stokes (2D) | 2.02% (3.09 s) | 0.0124% (3.01 s) | 0.01 | 20% |

LM had lower field error in **12 of 12 paired runs**.

**Inverse Navier-Stokes.** With 256 noise-free velocity measurements and no pressure data,
both methods fitted the velocity, pressure and two unknown coefficients together.
The table gives median absolute relative coefficient errors across seeds.

| Coefficient | Initial | Truth | Adam then L-BFGS | fltorch LM |
|---|---:|---:|---:|---:|
| Convection | 0.5 | 1 | 36.4% | 0.119% |
| Viscosity | 0.25 | 0.1 | 56.3% | 0.799% |
<!-- matched:end -->

We jointly selected the Adam rate (0.003 or 0.01) and switch time (20% or 50%) for each problem on seed 43.
All four selected the higher rate, so a wider search could improve the baseline.
The three test seeds (0, 1, 2) each change both the initial weights and the data.
The networks have two hidden layers of width 24. These tests favour methods that work well
on small dense systems. The error ratios at a short deadline do not measure training speedup.

[Equations, protocol and limitations](benchmarks/results/matched.md) ·
[All tuning and test runs](benchmarks/results/matched.json) ·
[Training script](benchmarks/bench_matched.py)

### Time to accuracy in three applications

The [five-seed study](benchmarks/results/domains.md) tracks when each method first
reaches 10%, 1%, 0.1% and 0.01% relative field error. It also checks final-state
fidelity for a nonlinear Schrödinger soliton, delta for a five-asset Black–Scholes
basket call and parameter recovery from noisy Navier–Stokes velocities.
The five-second runs used a shared desktop with elevated CPU load at startup.

[Convergence curves](benchmarks/results/domains.png) · [Raw measurements](benchmarks/results/domains.json) · [Reproduction commands](benchmarks/README.md#time-to-accuracy)

## Installation

```bash
pip install forward-laplacian-torch
```

Or directly from GitHub:

```bash
pip install git+https://github.com/PinnSpace/forward-laplacian-torch
```

### Guides for installed packages

Wheels built from this checkout include the guides. Installing the package does
not automatically load instructions into a coding agent. Add this line to your
own project's agent instructions or paste it into your prompt.

> Before tuning fltorch, run `python -m fltorch.guide` and `python -m fltorch.guide tuning`.
> Apply the relevant choices and check held-out error against a reference.

```bash
python -m fltorch.guide
python -m fltorch.guide tuning
python -m fltorch.guide limits
```

For older installations without the command, read [AGENTS.md](AGENTS.md) and
[TUNING_GUIDE.md](TUNING_GUIDE.md). The reproduction scripts require the repository.

See [Choosing a faster setup](#choosing-a-faster-setup) for the performance options
and the [tuning guide](https://github.com/PinnSpace/forward-laplacian-torch/blob/main/TUNING_GUIDE.md) for memory, accuracy and convergence.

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
fl.forward_operator(net, x, sigma=S, grad=False)  # A = S S^T, one direction per column of S

# Schrödinger: channels (u, v) read as psi = u + iv
psi, dpsi, lap = fl.forward_laplacian(net, x, dims=[0, 1], complex_output=True)
residual = 1j * dpsi[..., 2] + 0.5 * lap - V * psi
```

`value` and `lap` have shape `(N, m)` and `grad` has shape `(N, m, d)`.

Supported operations:

- **Elementwise:** `tanh`, `sigmoid`, `silu`, `gelu` (both forms), `mish`, `softplus`, `sin`, `cos`, `sinh`, `cosh`, `asinh`, `atan`, `erf`, `erfc`, `exp`, `expm1`, `log`, `log1p`, `sqrt`, `rsqrt`, `square`, `reciprocal`, scalar powers and `+ - * /`.
- **Layers:** `nn.Linear`, `nn.Conv1d` to `nn.Conv3d`, `AvgPool`, `AdaptiveAvgPool`, `LayerNorm`, `RMSNorm`, `BatchNorm` in `eval()` mode, `softmax`, `log_softmax`, `logsumexp`.
- **Products:** `matmul`, `bmm`, `einsum` with up to two network-dependent factors, `scaled_dot_product_attention`.
- **Shape:** `cat`, `stack`, indexing, `reshape`, `view`, `transpose`, `permute`, `split`, `roll`, `F.pad`, `sum`, `mean` and similar, on all axes except the first one, over points.

Skip connections, products of networks, attention and networks shared between particles therefore work. Anything else raises `NotImplementedError`; add your own function with `jet.apply(f, df, d2f)`.

Helper modules: `mlp`, `ModifiedMLP` (gated), `RWFLinear` (random weight factorisation), `AffineModel` (inputs and outputs in units of order one), `PairFeatures` (exchange and parity symmetry), `FourierTimeEmbedding` (exactly periodic in time), `FourierFeatures`, `BoundaryLayerFeatures` (exponential profiles at the walls) and `BoxEnvelope` (exact zero Dirichlet values).

## Choosing a faster setup

Pass the model directly to `forward_laplacian` or `forward_operator`. A plain
`nn.Sequential` lets fltorch recognise [short MLPs and wide inputs](https://github.com/PinnSpace/forward-laplacian-torch/blob/main/TUNING_GUIDE.md#input-dimension)
automatically. Use `grad=False` when the residual only needs the value and
Laplacian. You can still backpropagate through both. When you need the full
gradient, pass a low-rank factor as `sigma=S` or select the Laplacian coordinates
with `dims`. On eligible MLPs, fltorch [computes the full gradient separately](https://github.com/PinnSpace/forward-laplacian-torch/blob/main/TUNING_GUIDE.md#mlp-contractions)
and propagates only the directions needed by the operator.

| Workload | First option to try | Main constraint |
|---|---|---|
| Repeated CUDA evaluation or Adam steps | [Capture once](https://github.com/PinnSpace/forward-laplacian-torch/blob/main/TUNING_GUIDE.md#cuda-graphs) with `run = fl.capture_laplacian(net, x)`, then call `run(x)` | Fixed shape and mode. Finish backward before the next call. |
| NVIDIA GPU, float32 tanh MLP | [Fused kernels](https://github.com/PinnSpace/forward-laplacian-torch/blob/main/TUNING_GUIDE.md#fused-cuda-kernels) with `fused=True` on `forward_laplacian` or `capture_laplacian` | All 1–32 coordinates, biased linear layers, NVRTC |
| CUDA LM with many small chunks | [Batch CG products](https://github.com/PinnSpace/forward-laplacian-torch/blob/main/TUNING_GUIDE.md#batching-matrix-free-products-on-cuda) with `solver="cg", cg_batch_chunks=True` and `step_chunked` | Uses extra memory and can change rounding |

Capture and fusion work together for first-order training. For Levenberg–Marquardt
(LM), keep ordinary `forward_laplacian` inside the residual so layer hooks can
record the Jacobian factors. See [measured timings and commands](https://github.com/PinnSpace/forward-laplacian-torch/blob/main/TUNING_GUIDE.md#benchmark-your-setup)
to compare these options on your hardware.

## Optimiser

`LevenbergMarquardt.step(residuals)` takes a closure that returns one or more residual blocks, real or complex, and minimises the sum of their mean squares. It solves `(JᵀJ + λD) δ = -Jᵀr`, or via the Woodbury identity:

```text
δ = -D⁻¹ Jᵀ (J D⁻¹ Jᵀ + λI)⁻¹ r
```

whichever system is smaller (`solver="auto"`). For large networks, `solver="cg"` needs neither matrix.

- The layerwise Jacobian differentiates residual components across all points together. This requires that residual row `n` depends only on point `n` and that the parameters belong to `nn.Linear`, `RWFLinear`, `LayerNorm`, `RMSNorm` or convolution layers, which may be applied to several particles or pairs per point. Up to 64 additional scalar entries are supported. For [unknown PDE coefficients](https://github.com/PinnSpace/forward-laplacian-torch/blob/main/TUNING_GUIDE.md#unknown-pde-coefficients), group related entries in one `nn.Parameter` so fltorch can compute up to 16 Jacobian columns per pass. The first step checks the Jacobian against autograd. If the check fails, fltorch warns and uses the slower general Jacobian.
- The closure is re-evaluated at trial parameters. Resample points between steps, not inside the closure.
- Monotone decrease holds on the current points. It is not a guarantee about generalisation error.
- With fewer residuals than parameters, `step()` does not store a Jacobian above 64 MiB if its factors are much smaller. `J D⁻¹ Jᵀ` is then summed over blocks of parameters, and for layers without derivative channels, as in boundary terms, it is a product of two small kernels.
- On CUDA, large `float64` systems are scaled to unit columns, factorised in `float32` and solved to `float64` accuracy by preconditioned conjugate gradients. If that does not converge, the step falls back to a `float64` factorisation. `mixed_precision=False` turns this off.

### Large networks

`solver="cg"` solves for the step by conjugate gradients from products `Jᵀ(J v)`, with a K-FAC preconditioner from 4096 parameters on (`cg_precond="auto"`; `"nystrom"` is the alternative). `trust_radius` limits the length of a step after Steihaug. It works with `step` and `step_chunked`, needs no `P²` memory and pays off from a few thousand points:

```python
opt = fl.LevenbergMarquardt(net.float(), solver="cg")
```

Keep the default `scaling="identity"` with it, and normalise with `AffineModel` instead.

### Options for hard problems

- `loss="huber"`, `"cauchy"` or `"charbonnier"` with `loss_scale` limits the influence of outliers by iterative reweighting.
- `damping="auto"` takes the initial damping from the Jacobian. `scaling="marquardt"` makes steps invariant to parameter scale; `"marquardt_decay"` also forgets large early curvature.
- `geodesic=True` adds a second-order correction to every step.
- `balance_blocks(net, closure)` returns weights for the residual blocks from their neural tangent kernels.
- `opt.resampled()` drops stale curvature after the distribution of the points has changed.

### Choosing points and precision

- Use at least as many residuals as parameters, and draw new points often. With fewer points a step can fit all of them exactly and still be wrong in between; in high dimension this ruins the solution.
- When the points change, exact linear solves are wasted. `LevenbergMarquardt(net, tolerance=1e-2)` with a `float32` network takes roughly twice as many steps per second on a GPU. Use `float64` and the default `tolerance=0` when the relative error has to go below about `1e-5`.

```python
opt = fl.LevenbergMarquardt(net.float(), tolerance=1e-2)
for k in range(steps):
    if k % 5 == 0:
        x = sample(4 * opt.num_params)
    opt.step(lambda: residual(net, x))
```

### Many particles: use the structure

A plain network on all coordinates needs more points than you can afford in high dimension. If the unknown is a sum over particles or pairs, share one small network between them. Pass points of shape `(N, pairs, d)`: each pair is differentiated in its own `d` coordinates only, and the fast Jacobian still applies.

```python
phi = fl.mlp([2, 16, 16, 1])  # u(x) = sum_i phi(x_i, x_{i+1})
pairs = torch.stack([x, x.roll(-1, 1)], dim=-1)  # (N, D, 2)
_, g, lap = fl.forward_laplacian(phi, pairs)
grad_u = g[:, :, 0, 0] + g[:, :, 0, 1].roll(1, 1)  # (N, D)
lap_u = lap.sum(1)  # (N, 1)
```

### Many collocation points

For `N ≫ P`, `step_chunked` never stores the full `N × P` Jacobian. It adds up `JᵀJ = Σ JcᵀJc` and `Jᵀr = Σ Jcᵀrc` over chunks of points, so memory depends on the chunk size and `P²`, not on `N`:

```python
def chunks():  # called several times per step; return a fresh iterator each time
    for xb in x.split(1024):
        yield fl.forward_laplacian(net, xb).lap - f(xb)
    # several blocks: yield {"pde": ..., "bc": ...}; a chunk may leave blocks out


info = opt.step_chunked(chunks)
```

The step and loss equal those of `step()`: the mean of each block is taken over all its points, also when the last chunk is smaller. The price is time on a GPU, because `JᵀJ` is needed in `float64` accuracy. GPUs with tensor cores form it from `float16` products added up in `float32`, by an error-free splitting. Use `step()` as long as `J` fits in memory, and `solver="cg"` if `P²` does not.

`fit_sequential(model, windows, make_residuals, steps=...)` trains over causal time windows. Each window starts from the previous network and takes its initial condition from it. No first-order warm-up is needed. The windows can also be values of a parameter, for continuation in a stiff problem.

## Accuracy

The test suite compares against `torch.func` and nested `torch.autograd` in `float64`, on CPU and CUDA, and requires a relative error below `1e-11` for values, gradients, operators and parameter Jacobians, for every activation, with real and complex output.

The `P × P` and Woodbury steps are required to agree to the same tolerance at moderate damping. As `λ → 0` the *larger* of the two systems becomes singular, and its step loses accuracy like `ε ||J||² / λ`. `solver="auto"` always picks the smaller one, which stays below `1e-11` against an SVD reference down to `λ = 1e-8` for full-rank `J`.

## Limitations

- `step_chunked()` with the default solver holds several `P × P` matrices in `float64`: 19329 parameters are too many for 8 GB. `solver="cg"` avoids this, but its steps are approximate.
- `step_chunked()` cannot refine its solution against `J`. In the worst case its relative error grows like `ε ||J||² / λ`.
- Fixed points are overfitted in high dimension: in 100D, 2048 fixed points gave a loss of 1e-12 and a relative error of 0.66. Draw new ones at every step.
- Not every problem can be trained directly. Allen-Cahn with `ε = 0.0025` ends in a wrong solution (error 0.96); continuation in `ε` with `fit_sequential` solves it on 3 of 3 seeds.
- K-FAC with `scaling="marquardt"` or `"marquardt_decay"` can train much worse than with `"identity"`.
- `AffineModel.from_data` depends on the sample: its worst seed had an error of 9.9e-4, against 6.8e-4 with known scales.
- When the [QR shortcut](https://github.com/PinnSpace/forward-laplacian-torch/blob/main/TUNING_GUIDE.md#input-dimension) is active and the first weights lose full rank, parameter gradients of a loss that contains `grad` are `nan`, and so are second-order gradients of a loss of the value or Laplacian. Pass `lambda x: net(x)` to avoid this.
- More than 64 trainable parameters outside the layers listed above, such as those of `BatchNorm`, require the slower general Jacobian.
- In `float32`, parameters without any effect, such as a common shift of the biases before a `LayerNorm` or the bias of attention keys, have Jacobian columns of up to about 1e-7 relative to the largest instead of zero.
- `torch.func.jvp` and `jacfwd` cannot differentiate through the elementwise rules. For higher-order reverse mode use ordinary execution. Graph replay and fused CUDA kernels support one backward pass through the returned derivatives.

## Development

```bash
pip install -e ".[dev,bench]"
pytest
python examples/helmholtz_4d.py
python examples/schrodinger_oscillator.py --dim 1
python benchmarks/bench.py derivatives   # then lm-step, chunked, convergence, report
python benchmarks/ml_stress.py           # or --cases S7 S9
```

## License

MIT
