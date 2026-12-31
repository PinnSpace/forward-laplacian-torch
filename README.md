# forward-laplacian-torch

Second-order PDE operators and second-order optimisation for small PyTorch networks.

- **Forward Laplacian.** Value, gradient and `Δf`, or any `½ tr(A ∇²f) + b · ∇f`, in one forward pass and without a Hessian. Your `nn.Module` runs unchanged.
- **Levenberg–Marquardt / damped Gauss–Newton.** Exact `P × P`, Woodbury `N × N` or matrix-free conjugate gradients, with adaptive damping. A step that does not lower the loss is undone.
- **Real and complex fields.** Two output channels are read as `ψ = u + iv`, for example for the time-dependent Schrödinger equation.

## Installation

```bash
pip install forward-laplacian-torch
```

Or directly from GitHub:

```bash
pip install git+https://github.com/PinnSpace/forward-laplacian-torch
```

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

## Benchmarks

The baseline tables below use an Intel i7-9700K (8 threads), NVIDIA RTX 2080
8 GB, Windows 11, Python 3.13.5 and PyTorch 2.11.0+cu128. See
[`benchmarks/bench.py`](https://github.com/PinnSpace/forward-laplacian-torch/blob/main/benchmarks/bench.py) and [the recorded tables](https://github.com/PinnSpace/forward-laplacian-torch/blob/main/benchmarks/results/tables.md).
The convergence runs used version 0.1.1 without the mixed-precision solver.
The [CUDA comparisons](https://github.com/PinnSpace/forward-laplacian-torch/blob/main/TUNING_GUIDE.md#benchmark-your-setup) separately measure
graph replay, fused kernels and batched CG products.

### Laplacian

Laplacian of an MLP (4 hidden layers of width 64, `tanh`, `float32`) and the gradient of its mean square in all parameters, as in one PINN training step. Median time in ms / peak allocated memory in MiB.

CPU, 1024 points:

| d | fltorch | double autograd | `torch.func` hessian | `torch.func` jvp of grad |
|---:|---:|---:|---:|---:|
| 2 | **5.4** / 14 | 7.7 / 15 | 13.2 / 14 | 12.3 / 14 |
| 4 | **6.5** / 19 | 13.7 / 27 | 15.4 / 23 | 14.3 / 23 |
| 8 | **9.0** / 29 | 25.7 / 50 | 22.5 / 42 | 21.1 / 41 |
| 16 | **16.5** / 47 | 50.0 / 97 | 43.3 / 78 | 40.5 / 77 |
| 32 | **30.9** / 83 | 100.0 / 192 | 89.1 / 153 | 86.3 / 149 |

CUDA, 16384 points:

| d | fltorch | double autograd | `torch.func` hessian | `torch.func` jvp of grad |
|---:|---:|---:|---:|---:|
| 2 | **6.1** / 224 | 9.8 / 245 | 13.8 / 228 | 13.1 / 228 |
| 4 | **7.6** / 304 | 17.1 / 430 | 16.3 / 373 | 15.6 / 372 |
| 8 | **11.0** / 465 | 31.8 / 804 | 22.4 / 664 | 22.6 / 660 |
| 16 | **17.8** / 749 | 61.1 / 1563 | 39.2 / 1252 | 39.5 / 1236 |
| 32 | **30.3** / 1324 | 120.1 / 3130 | 74.2 / 2452 | 74.0 / 2388 |

![Time and peak memory over the input dimension](https://raw.githubusercontent.com/PinnSpace/forward-laplacian-torch/main/benchmarks/results/derivatives.png)

- Against the faster `torch.func` variant the gain is 2.2 to 2.8 times on the CPU and 2.0 to 2.4 times on the GPU. All methods scale linearly in `d`; the forward Laplacian has the smaller constant.
- With 1024 points on the GPU, kernel launches dominate and the time does not depend on `d` (about 5 ms, against 13 ms for `torch.func`). Double autograd launches kernels per dimension and reaches 108 ms at `d = 32`.
- When only the Laplacian is needed, without parameter gradients, double autograd uses *less* memory (62 against 432 MiB at `d = 32`, 16384 points), because it treats one dimension at a time. It takes three times as long.

### Levenberg–Marquardt step

Time in ms for 512 residuals of the 4D Helmholtz problem, `float64`:

| P | Jacobian CPU | P×P CPU | Woodbury CPU | Jacobian CUDA | P×P CUDA | Woodbury CUDA |
|---:|---:|---:|---:|---:|---:|---:|
| 641 | 4.7 | 2.9 | 2.1 | 6.7 | 4.1 | 3.5 |
| 2305 | 6.4 | 45.8 | 5.3 | 6.7 | 8.1 | 6.6 |
| 4993 | 8.4 | 326.6 | 10.0 | 6.7 | 22.7 | 5.7 |
| 8705 | 10.9 | 1340.0 | 16.7 | 6.7 | 67.4 | 6.1 |

With `N ≫ P` the memory of `step` is set by the Jacobian, that of `step_chunked` by the chunk size (1024 points) and `P²`. One full step on CUDA, `float64`, time in ms / peak allocated memory in MiB:

| N | P | `step` | `step_chunked` |
|---:|---:|---:|---:|
| 4096 | 1249 | 15 / 118 | 37 / 59 |
| 16384 | 1249 | 35 / 469 | 116 / 59 |
| 32768 | 1249 | 66 / 939 | 221 / 59 |
| 4096 | 2641 | 23 / 224 | 86 / 161 |
| 16384 | 2641 | 63 / 893 | 242 / 161 |
| 32768 | 2641 | 118 / 1786 | 449 / 161 |

### Stress tests

[`benchmarks/ml_stress.py`](https://github.com/PinnSpace/forward-laplacian-torch/blob/main/benchmarks/ml_stress.py) runs harder cases, [before](https://github.com/PinnSpace/forward-laplacian-torch/blob/main/benchmarks/results/ml_stress_baseline.json) and [after](https://github.com/PinnSpace/forward-laplacian-torch/blob/main/benchmarks/results/ml_stress_after.json) the changes since version 0.3.0. Time per call or step / peak memory; one seed unless stated otherwise.

| case | before | after |
|---|---:|---:|
| S1: Laplacian and its parameter gradient, `d = 256`, width 64, CPU, 512 points | 188 ms / 453 MiB | 31 ms / 79 MiB |
| S1: the same on CUDA, 2048 points | 32.5 ms / 1819 MiB | 7.7 ms / 348 MiB |
| S2b: `N = 8192`, `P = 25081`, Woodbury, `float64` | 535 ms / 3136 MiB (a) | 272 ms / 1139 MiB |
| S3: `step_chunked`, `N = 32768`, `P = 2641` | 1233 ms / 162 MiB | 449 ms / 162 MiB |
| S5: Boussinesq `(u, v, p, T)`, 5888 residuals, `P = 1964`, CUDA | 46 ms | 26 ms |
| S7: architectures and activations with a fast Jacobian | 2 of 12 | 12 of 12 |
| S8: `step_chunked`, `P = 19329` and `29569`, `N = 32768` | out of memory (b) | 1.3 s / 1.1 GiB and 1.5 s / 2.3 GiB with `solver="cg"` |

(a) Jacobian and solve only; the new number is a whole step. (b) Already at `N = 2048`; the default solver still does.

- **S7.** A step of the `Conv1d` net went from 752 to 7 ms and of the `LayerNorm` MLP from 1122 to 14 ms, compared with nested autograd. The `LayerNorm` rule does not use `F.layer_norm`, whose third derivative is wrong in PyTorch 2.11.
- **S8.** Poisson problems on centered cubes, fresh points at every step, 15 seconds each. Relative error with `solver="cg"`: 7.9e-4 in 20D and 4.9e-5 in 100D; with the Woodbury solver and `tolerance=1e-3` 4.8e-4 and 4.9e-4. Adam with the best of four learning rates, which was the largest one tried: 6.1e-3 and 3.8e-3.
- **S9.** On 3 of 3 seeds, a ring of 100 coupled oscillators reaches 3.0e-2 to 3.1e-2, where the best sum over pairs has 2.7e-2, and a bright soliton of the nonlinear Schrödinger equation 1.8e-4 to 2.3e-4. The tests also compare trained networks with an independent fourth-order split-step solver (Yoshida, `complex128`).
- **S10.** Black-Scholes for 10 and 100 assets with a covariance of rank 5: passing the factor `sigma` instead of `A` makes the residual 3.1 and 27 times faster on CUDA (2.4 and 19 on the CPU), and a whole step in 100D takes 38 instead of 73 ms at the same accuracy (3.4e-3 and 3.3e-3).
- **S11.** Navier-Stokes, 100 steps in 5 to 6 seconds: velocity errors of 9.4e-5 for the 2D Taylor-Green vortex and 1.2e-4 for the 3D Ethier-Steinman flow, pressure errors of 7.7e-4 and 1.8e-4.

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
