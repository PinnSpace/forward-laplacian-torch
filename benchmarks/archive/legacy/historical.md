# Historical measurements

The baseline tables below use an Intel i7-9700K (8 threads), NVIDIA RTX 2080
8 GB, Windows 11, Python 3.13.5 and PyTorch 2.11.0+cu128. See
[`benchmarks/archive/scripts/bench.py`](https://github.com/PinnSpace/forward-laplacian-torch/blob/main/benchmarks/archive/scripts/bench.py) and [the recorded tables](https://github.com/PinnSpace/forward-laplacian-torch/blob/main/benchmarks/archive/legacy/tables.md).
The convergence runs used version 0.1.1 without the mixed-precision solver.
The [CUDA comparisons](https://github.com/PinnSpace/forward-laplacian-torch/blob/main/TUNING_GUIDE.md#benchmark-your-setup) separately measure
graph replay, fused kernels and batched CG products.

### Laplacian

These figures use ordinary execution. See the [updated derivative timings](../audit/audit.md#laplacian-and-parameter-gradients) for fused kernels and graph replay.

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

![Time and peak memory over the input dimension](https://raw.githubusercontent.com/PinnSpace/forward-laplacian-torch/main/benchmarks/archive/legacy/derivatives.png)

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

[`benchmarks/archive/scripts/ml_stress.py`](https://github.com/PinnSpace/forward-laplacian-torch/blob/main/benchmarks/archive/scripts/ml_stress.py) runs harder cases, [before](https://github.com/PinnSpace/forward-laplacian-torch/blob/main/benchmarks/archive/legacy/ml_stress_baseline.json) and [after](https://github.com/PinnSpace/forward-laplacian-torch/blob/main/benchmarks/archive/legacy/ml_stress_after.json) the changes since version 0.3.0. Time per call or step / peak memory; one seed unless stated otherwise.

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

The table and figure below preserve the original v0.1.1 experiment. The
[new comparison](../audit/audit.md#training) also gives Adam a matched
time budget, with a separate seed for learning-rate selection.
The [Adam to L-BFGS comparison](../audit/audit.md#pytorch-adam-followed-by-l-bfgs)
uses nested PyTorch autograd for both stages and Strong Wolfe line search.

Relative `L²` error against the exact solution, median (range) over three seeds; one seed for the 2D problem. Adam uses the same network, sampling distribution, batch size and `float64`, with a fresh batch every step and cosine decay; LM draws new points every 5 or 10 steps. It gets five times the training time of Levenberg–Marquardt (LM). Its learning rate was chosen per problem from `{0.003, 0.01, 0.03, 0.1}` on seed 0; `0.03` was best each time.

| problem | LM | time | Adam + forward Laplacian | Adam + autograd | time |
|---|---:|---:|---:|---:|---:|
| 4D Helmholtz (CUDA) | **1.9e-3** (1.4e-3 to 2.1e-3) | 7 s | 0.20 (0.18 to 0.22) | 0.88 (0.81 to 0.89) | 37 s |
| 1D Schrödinger (CPU) | **2.4e-3** (2.3e-3 to 2.6e-3) | 10 s | 0.23 (0.22 to 0.29) | 0.31 (0.25 to 0.32) | 48 s |
| 2D Schrödinger (CUDA) | **1.9e-2** | 30 s | 0.47 | 0.76 | 151 s |

![Error over training time](https://raw.githubusercontent.com/PinnSpace/forward-laplacian-torch/main/benchmarks/archive/legacy/convergence.png)

The jumps in the Schrödinger curves mark the start of a new time window. Adam is still improving on the Helmholtz problem when its budget ends, so the table compares accuracy at a given time and says nothing about Adam's limit. The networks are small (about 700 to 1300 parameters), which is where a dense second-order method is at its best.
