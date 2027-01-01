# Tuning guide

What to change when the defaults are too slow, run out of memory or do not converge.
Read the first two sections before you tune. The rest is reference, one topic per section.

**Notation.** `N` is the number of scalar residuals in one step, added over all blocks and
output channels. `P` is the number of trainable parameters, `d` the number of input
coordinates and `H` the width of the first hidden layer. LM is Levenberg–Marquardt.

## Where to start

1. Run the template below with the defaults in `float64`. Replace the equation with yours.
2. Check the residual against a known solution before you tune anything.
3. Print `N`, `P` and the error on points that were not used for training.
4. Find your size in the first table. If training misbehaves, use the symptom table.
5. Change one setting at a time and compare the held-out error after equal time.

```python
import math
import torch
import fltorch as fl

torch.manual_seed(0)
torch.set_default_dtype(torch.float64)
net = fl.mlp([2, 32, 32, 1])


def exact(x):
    return torch.sin(math.pi * x).prod(1, keepdim=True)


def sample(n_inside=1024, n_edge=256):
    inside, edge = torch.rand(n_inside, 2), torch.rand(n_edge, 2)
    side = torch.arange(n_edge)
    edge[side, side % 2] = (side // 2 % 2).to(edge)  # the four sides in turn
    return inside, edge


def residuals_on(inside, edge):
    def residuals():  # no sampling in here: a step calls this several times
        lap = fl.forward_laplacian(net, inside, grad=False).lap
        pde = lap + 2 * math.pi**2 * exact(inside)
        return {"pde": pde, "boundary": 10 * net(edge)}  # weight 100, so multiply by 10

    return residuals


test = torch.rand(4096, 2)  # never trained on
N, P = 1024 + 256, sum(p.numel() for p in net.parameters())
print(f"N = {N}, P = {P}")

solver = fl.LevenbergMarquardt(net)
for step in range(60):
    if step % 5 == 0:  # fresh points between steps; use every step if N < P
        residuals = residuals_on(*sample())
    info = solver.step(residuals)
    if step % 10 == 9:
        with torch.no_grad():
            error = (net(test) - exact(test)).norm() / exact(test).norm()
        print(step + 1, f"loss {info.loss:.1e}  error {error:.1e}  trials {info.trials}")
```

### Choose by problem size

| Your problem | First setting to try | Details |
|---|---|---|
| `P` up to a few thousand, high accuracy | `float64`, all defaults | [Precision](#precision-and-tolerance) |
| `N < P`, fresh points, GPU | `float32`, `tolerance=1e-3` | [Precision](#precision-and-tolerance) |
| `P >= 10,000` and thousands of points | `float32`, `solver="cg"` | [Large networks](#large-networks-solvercg) |
| `N` much larger than `P`, `P` up to about 10,000 | `step_chunked` | [Precision](#precision-and-tolerance) |
| `N` and `P` both large | `step_chunked` with `solver="cg"` | [Large networks](#large-networks-solvercg) |

### Choose by symptom

| What you see | Likely cause | What to do |
|---|---|---|
| Loss falls, held-out error does not | Fixed points are overfitted | [Draw fresh points, then increase `N`](#collocation-points) |
| `info.accepted` is `False`, or many `info.trials` | The closure changes within a step, or rounding limits progress | [Sample outside the closure](#collocation-points), then compare with `float64` |
| Converges to a wrong solution | Hard landscape | [Continuation with `fit_sequential`](#hard-landscapes) |
| Inputs or outputs of very different size | Poor scaling | [`AffineModel`](#hard-landscapes) |
| A few bad data points dominate | Outliers | [`loss="cauchy"` or `"huber"` with `loss_scale`](#hard-landscapes) |
| Out of memory | `N * P` or `P * P` storage | [`solver="cg"`, with `step_chunked` if `N` is large](#large-networks-solvercg) |
| Warning about the slower autograd Jacobian | A residual row depends on other points, or unsupported layers | [Known limits](#known-limits) and [unknown coefficients](#unknown-pde-coefficients) |
| `nan` in parameter gradients when `d > H` | Rank-deficient first layer | [Known limits](#known-limits) |
| Derivatives are slow, many inputs | One direction per coordinate | [Input dimension](#input-dimension) |
| Adam on CUDA is slow at small batches | Launching many small GPU operations | [CUDA graphs](#cuda-graphs), then [fused kernels](#fused-cuda-kernels) |
| `step_chunked` with `solver="cg"` is slow on CUDA | Many small chunks | [Batch the CG products](#batching-matrix-free-products-on-cuda) |

CUDA graphs and fused kernels are for training with Adam or similar. Do not use them with LM.

### All topics

- **Training:** [collocation points](#collocation-points) · [precision and tolerance](#precision-and-tolerance) · [large networks](#large-networks-solvercg) · [hard landscapes](#hard-landscapes)
- **Problem structure:** [particles and architectures](#use-the-structure-of-the-problem) · [unknown coefficients](#unknown-pde-coefficients) · [input dimension](#input-dimension) · [correlated diffusion](#correlated-diffusion)
- **Speed on CUDA:** [CUDA graphs](#cuda-graphs) · [fused kernels](#fused-cuda-kernels)
- **Checking:** [known limits](#known-limits) · [benchmark your setup](#benchmark-your-setup) · [where the numbers come from](#where-the-numbers-come-from)

## Collocation points

**Fixed points can be overfitted in high dimension.** With `P > N` a step can fit every point exactly and be wrong everywhere else. S8 after five seconds, 2048 points:

| problem | points | loss on the fixed points | relative error |
|---|---|---:|---:|
| 20D Poisson | fixed | 3.8e-8 | 8.0e-3 |
| | fresh at every step | 1.6e-5 | **1.7e-3** |
| 100D Poisson | fixed | 1.3e-12 | 0.66 |
| | fresh at every step | 1.7e-3 | **2.0e-2** |

These historical S8 runs used test seed 1, also used for the first fresh training
batch. New S8 runs use a disjoint test seed. See [limitations and Adam controls](LIMITATIONS.md#sampling-and-generalisation).

With centered inputs, `solver="cg"` and 15 seconds the 100D error falls to 4.9e-5. A small training loss means nothing here: always test on points that were not trained on.

- **How often.** With `P > N`, at every step. With `N > P`, every 5 to 10 steps is enough. In 4D Helmholtz with 512 points, fresh points give 1.6e-2 and fixed ones 6.1e-2 after 100 steps (S6e). Never draw points inside the closure: a step compares values of one objective.
- **`opt.resampled()`** forgets rejected trials, the progress of the gradient and the preconditioner of `solver="cg"`. It keeps the damping. Call it after a change of the distribution, such as adaptive refinement; fresh points from the same distribution do not need it. `resampled(decay_scaling=0.1)` also shrinks the running maximum of `scaling="marquardt"`. After a change of the *equation* use `opt.reset(damping)`.
- **Blocks have their own means.** Return interior, boundary and initial residuals as separate blocks and choose the number of points of each independently: the number does not change its weight. Multiply a block by the square root of the weight you want.

## Precision and tolerance

**`float64` with `tolerance=0`** solves the linear systems to rounding. The tests require 1e-11 against references. Use it for relative errors below about 1e-5, for stiff problems and to check an implementation.

**`float32` with `tolerance=1e-3` to `1e-2`** suits fresh points on a GPU, where the next step changes the system anyway. The solver stops early, usually somewhat below the tolerance: steps had relative errors of 5e-5 to 4e-4 at `1e-3` and 6e-4 to 9e-3 at `1e-2`, the largest at the smallest damping †. The solve itself stays in `float64` (`solve_dtype`); only the network is in `float32`. `tolerance` has no effect where the mixed-precision solver is not used, that is on the CPU, for small systems and in `step_chunked` without `solver="cg"`.

What happens without any setting:

- `step()` with `N < P` does not store a Jacobian above 64 MiB if its factors are much smaller. The Woodbury matrix is summed over blocks of parameters. With `N = 8192`, `P = 25081`, `float64` a step takes 272 ms and 1.1 GiB, whereas the Jacobian and solve alone took 535 ms and 3.1 GiB before (S2b).
- `step_chunked()` forms `JᵀJ` in `float64` accuracy from `float16` products with `float32` sums on GPUs with tensor cores (an error-free splitting after Ozaki). This made it 1.5 to 2.7 times faster (S3).

## Large networks: `solver="cg"`

`solver="cg"` solves for the step by preconditioned conjugate gradients from products `Jᵀ(J v)`. Neither `JᵀJ` nor `J Jᵀ` is formed.

```python
opt = fl.LevenbergMarquardt(net.float(), solver="cg", min_damping=1e-9)
for _ in range(steps):
    opt.step(residuals_on(sample()))
```

Poisson problem on the centered cube, networks `[d, 128, 128, 1]`, fresh points, relative error after 15 seconds (S8):

| | 20D, `P = 19329` | 100D, `P = 29569` |
|---|---:|---:|
| `solver="cg"` | 7.9e-4 | **4.9e-5** |
| Woodbury, `tolerance=1e-3` | **4.8e-4** | 4.9e-4 |
| Adam, best of four learning rates | 6.1e-3 | 3.8e-3 |

**When it pays off.** The Woodbury solve grows like `N^2 P`, a step of conjugate gradients like `N`. Time per step in ms, one eighth of the points in the interior †:

| `N` | 20D Woodbury | 20D CG | 100D Woodbury | 100D CG |
|---:|---:|---:|---:|---:|
| 1024 | 24 | 35 | 24 | 26 |
| 2048 | 39 | 38 | 47 | 32 |
| 3072 | 45 | 43 | 78 | 46 |
| 5120 | 79 | 74 | 170 | 50 |
| 8192 | 153 | 77 | 690 | 63 |

In 20D the two are level from 2048 to 5120 points; in 100D conjugate gradients win from 2048 on. With fewer points stay with Woodbury, whose steps are more accurate.

**Settings**

| argument | default | advice |
|---|---|---|
| `cg_max_iters` | 16 | 8 to 16. With 8 a step is cheaper and less accurate. |
| `cg_batch_chunks` | `False` | Try `True` for [many small cached CUDA chunks](#batching-matrix-free-products-on-cuda). Check memory and convergence. |
| `cg_precond` | `"auto"` | K-FAC from `P = 4096`, otherwise none. |
| `cg_kfac_damping` | 0.01 | relative to the damping `λ`. The preset with 8 iterations in S8 uses 1.0 and `tolerance=0.05`. |
| `cg_kfac_refresh` | 5 | steps between two factorisations. |
| `trust_radius` | `None` | limits the length of a step (Steihaug); for `solver="cg"` only. |
| `tolerance` | 0 | 0 adapts it to the progress of the gradient. |

- **K-FAC** treats all points, derivative channels and calls of a layer together. It applies to linear and convolution weights; other parameters get the exact diagonal.
- **`cg_precond="nystrom"`** needs no layer structure. Its treatment of the spectrum that is left out and its refresh keep it stable, but it was worse here: 2.4e-3 against 1.4e-3 in 20D and 1.5e-2 against 3.2e-4 in 100D (median of three seeds after 5 seconds †). `"auto"` never picks it.
- **Keep `scaling="identity"`** with K-FAC, and normalise inputs and outputs with `AffineModel` instead. K-FAC can use only the mean of Marquardt's `D` in each layer, so the preconditioner no longer fits the system. In 100D both `"marquardt"` and `"marquardt_decay"` gave 1.8e-2 instead of 3.2e-4 †; in 20D the loss was small (1.7e-3 and 1.8e-3 against 1.4e-3). A variant that folds a separable approximation of `D` into the factors was tried and dropped: it lowered the condition number of synthetic systems a lot, but trained worse on these problems.

**Many points as well.** `step_chunked` with `solver="cg"` needs neither `N * P` nor `P^2` memory (S8, `float32`, chunks of 512 interior points):

| problem | `N` | time per step | peak memory |
|---|---:|---:|---:|
| 20D, `P = 19329` | 2048 | 132 ms | 110 MiB |
| | 32768 | 1.27 s | 1.1 GiB |
| 100D, `P = 29569` | 2048 | 352 ms | 577 MiB |
| | 32768 | 1.53 s | 2.3 GiB |

The default solver runs out of memory on both networks at any `N`. Layer inputs and cotangents of all chunks are kept up to 2 GiB or a quarter of the GPU's memory, whichever is smaller; beyond that every product evaluates the chunks again, which is much slower. If the points fit in memory use `step()`: for `float32` networks on a GPU it stores `J` itself up to 256 MiB, or a quarter of the free memory, which makes the products faster.

### Batching matrix-free products on CUDA

When many small chunks fit in the factor cache, try grouping them for the
conjugate gradient iterations. Keep ordinary `forward_laplacian` inside the
closure so LM can record the layer calls. Reuse the same points for every
trial within a step. This example uses the interior Poisson residual only.

```python
import torch
import fltorch as fl

torch.manual_seed(123)
net = fl.mlp([4, 64, 64, 1]).cuda().float()
x = torch.rand(8192, 4, device="cuda", dtype=torch.float32) - 0.5
opt = fl.LevenbergMarquardt(net, solver="cg", cg_batch_chunks=True, tolerance=1e-3)


def chunks():
    for z in x.split(256):
        yield fl.forward_laplacian(net, z, grad=False).lap + 1


info = opt.step_chunked(chunks)
```

The original chunks still determine differentiation, the initial gradient,
scaling and preconditioning. Inside CG, each product sums the contributions
`J_i.T @ (J_i @ v)` from the row blocks of the Jacobian. Grouping the layer
inputs and cotangents once lets each iteration use fewer matrix products.
The full Jacobian and normal matrix are never assembled by this optimization.

Adjacent cached chunks with one matching residual block and compatible
layer layouts can share a group, including a shorter final chunk. Each new
group holds up to 64 MiB of factors. Extra parameter columns, incompatible
chunks and recomputed factors keep the original path. This option applies
to `step_chunked` on CUDA with more than one CG iteration allowed.

The default is off. Larger products use more temporary memory and change
floating-point summation order. This can change CG iterates, trial counts and
training trajectories, especially in float32. Check convergence on your problem.
On an RTX 2080 with 8192 points in 4D, two hidden layers of width 64, float32
and chunks of 256, median step time fell from 862 to 253 ms. Peak additional
PyTorch allocation rose from 52 to 98 MiB. The comparison used seven paired
steps starting from the same weights and damping after two warmups. The median
relative difference in loss after a step was 0.70%, with a maximum of 1.46%.

Run `python benchmarks/timing/bench_chunked_cg.py` for paired timings and loss differences,
or append `--target` to compare independent runs to a training loss below 1e-4.
In the independent runs, both reached the target in nine steps. Elapsed time
fell from 9.16 s to 2.78 s, with final losses of 4.86e-5 and 5.10e-5 respectively.
The benchmark omits boundary conditions, so these losses measure the interior
residual alone. Check the printed loss if the script reaches its 30-step limit.

## Hard landscapes

**Scales.** With inputs and outputs between 1e-3 and 1e3 neither scaling of the optimiser helps: the relative errors stay at 1 or above. With `AffineModel` both outputs are learned on 3 of 3 seeds (S6d, 300 steps, `scaling="marquardt"`), the worst errors being 6.8e-4 with known scales and 9.9e-4 with `from_data`. Prefer constants from the physics if you know them.

```python
model = fl.AffineModel.from_data(net, x, y)  # or AffineModel(net, x_mean, x_scale, y_mean, y_scale)
opt = fl.LevenbergMarquardt(model, scaling="marquardt")
opt.step(lambda: model.residual(x, y))  # every output counts the same
```

**Stiff saddles.** Allen-Cahn with `eps = 0.0025` ends in a wrong solution when trained directly (relative error 0.96). The same 100 steps with decreasing `eps` give 7e-7 to 8e-6 on 3 of 3 seeds (S6c):

```python
fl.fit_sequential(net, [0.04, 0.01, 0.0025, 0.0025], make_residuals, steps=25)
```

`make_residuals(model, eps, previous)` returns the closure for one stage. If a stage fails, put another one before it.

**Outliers.** Regression with noise of 0.05 and 12% gross outliers, error against the clean function (S6d):

| loss | RMSE |
|---|---:|
| `"l2"` | 0.37 |
| `loss="huber", loss_scale=0.15` | 0.019 |
| `loss="cauchy", loss_scale=0.1` | **0.012** |

`"charbonnier"` is a smooth version of Huber. Set `loss_scale` to two or three times the noise. These losses are for data, not for making a PDE residual look smaller.

**Other options.** None of these has a stress result of its own, so compare with the default on your problem.

- `damping="auto"` starts from a hundredth of the largest entry of `diag(JᵀJ) / D`; useful if the residual has unusual units.
- `scaling="marquardt_decay"` lets the running maximum decay by `scaling_decay=0.9` per step, for problems whose first steps have a very large curvature. Not with K-FAC, see above.
- `geodesic=True` adds a second-order correction, for one more residual evaluation and solve per trial. It suits narrow curved valleys. `step_chunked` does not support it.
- `balance_blocks(net, closure)` returns weights from the neural tangent kernel. Apply their square roots, and keep them fixed for many steps: changing them changes the objective.

## Use the structure of the problem

**Particles and pairs.** Share one small network, with points of shape `(N, pairs, d)`. Every pair is differentiated in its own `d` coordinates only. `PairFeatures()` turns a pair `(a, b)` into `a^2 + b^2` and `a b`, so that exchange and parity hold exactly; `symmetric=False` appends `a - b`.

```python
phi = torch.nn.Sequential(fl.PairFeatures(), fl.mlp([2, 16, 16, 1]))
out = fl.forward_laplacian(phi, torch.stack([x, x.roll(-1, 1)], dim=-1))  # x: (N, D)
```

For a ring, exchange symmetry also fixes a gauge: any `h(a) - h(b)` cancels in the sum over the ring, so a general pair network has directions that no residual sees. In S9 a plain pair network with 16 units per layer solves a ring of 100 coupled oscillators in 2 seconds on 3 of 3 seeds, with errors of 3.0e-2 to 3.1e-2. The best possible sum over neighbours has 2.7e-2: here the ansatz is the limit, not the optimiser.

**Architectures.** `ModifiedMLP([d, 64, 64, 1])` is the gated network of Wang, Teng and Perdikaris; its hidden layers must have equal width. `RWFLinear(in_features, out_features, bias=True, mean=0.5, std=0.1)` is a linear layer with random weight factorisation, `W = exp(s) V`. Both have exact layerwise Jacobians. Gating is not free: in S7 a step takes 34 ms with three gated hidden layers of width 32, and 10 ms with two plain ones.

## Unknown PDE coefficients

For a spatial coefficient expanded in a basis, store the amplitudes together,
for example `net.coeff = nn.Parameter(x.new_zeros(64))` before creating the LM
optimizer. The layerwise Jacobian supports up to 64 scalar entries in total
outside the recognised layers. It computes the extra entries of `J.T @ v` in
one backward pass. Differentiating these entries with respect to `v` yields
the corresponding columns of `J`. Each parameter tensor is processed in groups
of up to 16 entries, falling back to individual columns if batching fails.
Separate scalar parameters cannot share a batch. Both the dense Jacobian and
cached factors use this shortcut.

Run `python benchmarks/timing/bench_coefficients.py` for an inverse reaction problem
with a float32 tanh network of widths 1, 32, 32, 1 and 512 points. The script
alternates the order of the two methods, starting each pair from the same
weights and damping. On an RTX 2080 with PyTorch 2.11.0+cu128, three runs
of nine timed LM steps after two warmups gave **2.24–2.45×** with 32 entries
and **4.97–5.18×** with 64. The initial Jacobians and paired losses matched
exactly in these runs. The speedup depends on how much time the extra columns
take relative to the solve.

## Input dimension

**One hidden layer.** For a plain `mlp([d, H, m])` with `m <= d`, `forward_laplacian` can
compute the Laplacian of each hidden unit as `activation''(z_i) * sum_j W[i,j]**2`,
where the sum runs over `dims`. It then applies the output weights. When you request
the gradient, it multiplies the output weights by the activation derivatives before
applying the input weights. This avoids storing an array of size `N * d * H`.
The shortcut supports the built-in MLP activations in float32 and float64 and skips
networks with hooks on the model or its layers.

**Wide inputs and a constant matrix.** For `forward_operator` with a full constant
matrix `A`, a plain first linear layer can reduce the problem to its output coordinates
`z = W x + b`. The new matrix is `B A B^T`, with `B = W[:, dims]`. The full gradient
is recovered by multiplying the gradient in `z` by `W`. This works for indefinite
matrices and rank-deficient weights. On CPU the same shortcut handles a partial
Laplacian with `grad=True`. Both require at least twice as many propagated directions
as first-layer outputs and use the batch-size threshold below.

**CPU timings.** [`bench_paths.py`](benchmarks/timing/bench_paths.py) used 1,024 points,
float32 and four CPU threads. The table compares the original implementation
at `bb2c9e7` with the shortcuts using the same script. Each median covers 15 runs
after three warmups, including backward through all three outputs and excluding
the optimizer update. The script prints timings for the active revision only.

| Case | Layer widths | Original (ms) | Automatic (ms) |
|---|---|---:|---:|
| One hidden layer | 32, 128, 1 | 15.93 | 1.68 |
| Constant dense diffusion | 256, 32, 32, 32, 1 | 153.13 | 30.54 |
| Laplacian over 255 of 256 coordinates, full gradient | 256, 32, 32, 32, 1 | 90.54 | 32.05 |

### MLP contractions

When the full gradient is needed but the second-order operator uses only a
few directions, pass `sigma` directly to `forward_operator` or select `dims` in
`forward_laplacian`. With `grad=True`, fltorch can push just those directions
forward and multiply the output weights back through the activation derivatives
for all `d` gradient components. This works under `torch.no_grad()` too. For
point-dependent `sigma` it avoids forming a dense covariance at every point.

For example, with `x` of shape `(2048, 100)` and a plain `mlp([100, 128, 128, 1])`:

```python
# S has shape (100, 5) or (2048, 100, 5). Both gradients have shape (2048, 1, 100).
u, du, Lu = fl.forward_operator(net, x, sigma=S, grad=True)
v, dv, lap = fl.forward_laplacian(net, x, dims=range(5), grad=True)
```

For `r` directions, `m` outputs and first hidden width `H`, this path requires
`4 * (r + m) <= d`, `r + m <= H` and at least `2**22` entries in `N * d * H` on
CUDA (`2**17` on CPU). The factor may have at most one column per selected coordinate.

**Two hidden layers.** Even for the full Laplacian, a narrow first layer can
save work. Let `B` be its weight restricted to the selected coordinates, `s`
the first activation's slopes at one point and `v` one row of the next weight.
The squared gradient norm `||(v * s) B||²` is the sum over `i,j` of
`s[i] s[j] v[i] v[j] (B Bᵀ)[i,j]`. Flattening the pairs lets one matrix
multiplication compute those norms for every point and second-layer unit.
This avoids propagating a large array of tangents through the wider layer.
The contraction runs before the QR shortcut on eligible networks.

For widths `[d, H, K, m]`, this requires `H <= 64`, at least `H` selected
coordinates, `2 * H <= K <= N`, `m <= d` and, for `grad=True`, `2 * m <= H`.
The cutoff for `N * H * K` is `2**24` on CUDA or `2**19` on CPU.

Both shortcuts use plain sequential MLPs with supported activations, 2D
float32 or float64 points and no hooks. Pass the network directly and leave
`fused=False`. LM's layer hooks disable these shortcuts during linearisation.
The algebra is exact, but the order of floating-point operations changes.

[`bench_contractions.py`](benchmarks/timing/bench_contractions.py) on an RTX 2080 with
PyTorch 2.11.0+cu128, float32 tanh, `grad=True`. Each median covers 15 calls
after four warmups. The baseline disables only these two contractions, keeping
QR available. Each training measurement includes forward and backward on the
sum of the three mean squares, excluding the optimizer update. Memory is peak
additional PyTorch allocation during that measurement.

| Operator | Points | Widths | Evaluation (ms) | Forward + backward (ms) | Speedup with backward | Peak (MiB) |
|---|---:|---|---:|---:|---:|---:|
| Per-point `sigma`, 5 columns | 2048 | 100, 128, 128, 1 | 12.29 → 1.39 | 25.47 → 5.67 | 4.49× | 773 → 50 |
| Laplacian over 5 coordinates | 2048 | 100, 128, 128, 1 | 5.14 → 1.23 | 13.70 → 5.97 | 2.29× | 553 → 40 |
| Full Laplacian | 8192 | 128, 32, 256, 1 | 9.32 → 1.99 | 25.38 → 7.85 | 3.23× | 959 → 144 |

To include sampling and optimization, run
`python benchmarks/timing/bench_contractions.py --adam`. It starts from identical
weights and draws the same sequence of fresh points for both paths. It minimizes
the mean square of `Lu + x · grad(u) - u + 1`, using `sigma = diag(x) F` with
five columns in the diffusion case. Each run uses five warmup steps and the
median of the following 15 steps with PyTorch's fused Adam on CUDA.

Across three runs on the same GPU the full Laplacian ran **3.44–3.55×**
faster per step (37.45–38.30 ms down to 10.74–10.95 ms). The five-coordinate
Laplacian sped up by **3.59–3.85×** and the diffusion case by **7.37–7.81×**.
The last batch losses agreed within 1e-7. These are separate runs with a
different objective from the table above. Timings vary with system load,
and these short runs measure step cost only.

### General propagation

**General case with `d <= H`.** One direction is propagated per coordinate.
Ask for `grad=False` if you do not need the gradient and use `dims` to leave
coordinates out. With `grad=True`, `dims` restricts the operator but the
returned gradient still covers every input coordinate.

**`d > H`.** The gradient lies in the row space of the first weight matrix, so `forward_laplacian` propagates `H` directions, from a QR factorisation, instead of `d`. This is exact and automatic. At `d = 256`, `H = 64` a training pass went from 188 to 31 ms on the CPU (512 points) and from 32.5 to 7.7 ms on the GPU (2048 points), with less than a fifth of the memory. It is used only if

- the model is an `nn.Sequential` that starts with an `nn.Linear` without hooks. A wrapper such as `lambda x: net(x - 0.5)` turns it off, so shift the points instead;
- the batch has `N` points in a 2D input tensor and the first weights use float32 or float64
- `N * (k - H) * H` reaches `2^18` on CPU or `2^22` on CUDA (`QR_MIN_SAVING`), where `k` counts the propagated coordinates (`d` for a full gradient, or the number selected by `dims` with `grad=False`)
- all coordinates are differentiated, or `grad=False`.

`LevenbergMarquardt` hooks the layers while it linearises, so there it speeds up the trial evaluations only. `forward_operator` does not use it. If the first weights lose full rank, the parameter gradient of a loss that contains `grad` is `nan`; for losses of the value and Laplacian alone only second-order gradients are.

**Center the inputs.** The mean of points in `[0, 1]^d` has length `sqrt(d) / 2` and enters every unit of the first layer. Train on `z = x - 0.5`. Median error of three seeds after 4 seconds, raw → centered †: in 100D 6.5e-3 → 1.3e-3 with Woodbury and 9.2e-4 → 5.2e-4 with `solver="cg"`; in 20D 3.8e-3 → 1.3e-3 with `solver="cg"`, but no gain with Woodbury (1.4e-3 → 2.1e-3).

**Points on the boundary are cheap** in high dimension, because they need no derivatives. The centered runs of S8 use 256 interior and 1792 boundary points.

### Correlated diffusion

If `A = F Fᵀ` has rank `r < d`, pass the factor and `grad=False`. Then `r` directions are propagated instead of `d`, and the drift is part of the last channel. Time is a coordinate without noise and with drift -1, so that its derivative needs no direction either:

```python
# V_t = 1/2 tr(A hess V) + b . grad V - rate V;  columns of X are (y_1, ..., y_d, t)
sigma = torch.nn.functional.pad(F, (0, 0, 0, 1))  # (d + 1, r)
drift = torch.cat([b, b.new_tensor([-1.0])])
V, _, L = fl.forward_operator(net, X, sigma=sigma, drift=drift, grad=False)
residual = rate * V - L
```

Black-Scholes with a covariance of rank 5 (S10), against the full matrix `A`:

| assets | residual, CPU | residual, CUDA | whole LM step, CUDA | error, full / factored |
|---:|---:|---:|---:|---:|
| 10 | 2.4 times faster | 3.1 | 20.6 → 19.6 ms | 3.3e-3 / 3.3e-3 |
| 100 | 19.5 | 27.1 | 72.7 → 38.4 ms | 3.3e-3 / 3.4e-3 |

A factor of full rank, such as a Cholesky factor, saves nothing.

## CUDA graphs

For repeated batches of the same shape, capture once outside the training loop.
Capture before building a loss on the model. Holding an earlier autograd graph
on the default stream can cause a CUDA stream error during backward capture.
Use `torch.no_grad()` for any evaluation before capture.
This example minimizes a PDE residual with fresh points on every step.

```python
import torch
import fltorch as fl

net = fl.mlp([4, 64, 64, 64, 64, 1]).cuda().float()
example = torch.rand(1024, 4, device="cuda", dtype=torch.float32)
derivatives = fl.capture_laplacian(net, example, grad=False)
opt = torch.optim.Adam(net.parameters(), lr=0.001, fused=True)
for _ in range(500):
    x = torch.rand_like(example)
    opt.zero_grad(set_to_none=True)
    u, _, lap = derivatives(x)
    loss = (lap + u - x.sin().sum(1, keepdim=True)).square().mean()
    loss.backward()
    opt.step()
```

Use `grad=True` (the default) to return the spatial gradient as well. For evaluation
only, create **and** call the function inside `torch.no_grad()`. Choose the model's
training or evaluation mode before capture. Capture runs three warmups, so use a
model without side effects. Parameters can change in place. Keep the same modules,
buffers, mode, CUDA stream, point shape, dtype, device and input `requires_grad`.
Finish backward before the next call. Returned values and gradients are copied
out of the graph, so they remain valid after the next call.

If the last batch is shorter, use ordinary `fl.forward_laplacian` for it or
capture that shape separately. If the model changes mode, moves devices or
replaces a parameter, capture again. For a loss that needs several forward
calls on the same model before one backward, use ordinary execution.

Use ordinary `forward_laplacian` for Levenberg-Marquardt, hooks, autocast, variable
shapes, higher-order autograd or models whose control flow depends on the data.
CUDA graphs reserve memory for intermediate results while the callable is alive.

Run `python benchmarks/timing/bench_cuda.py` to compare the same network and inputs with
and without capture. The script checks all outputs, parameter gradients and the
weights after 55 fused Adam steps. It reports setup separately and times the median
of 50 synchronized calls after five warmups. Capture helps most when the cost of
launching many small GPU operations dominates. At 16,384 points the 4D example
already keeps an RTX 2080 busy and replay gives little benefit.

## Fused CUDA kernels

For a plain float32 tanh MLP on NVIDIA CUDA, try `fused=True`. This is independent
of graph replay. You can vary the batch size between calls with the first form.

```python
import torch
import fltorch as fl

net = fl.mlp([4, 64, 64, 64, 64, 1]).cuda().float()
x = torch.rand(1024, 4, device="cuda", dtype=torch.float32)
with torch.no_grad():
    u, du, lap = fl.forward_laplacian(net, x, fused=True)

# For repeated batches of the same shape, combine both optimizations.
derivatives = fl.capture_laplacian(net, x, grad=False, fused=True)
u, _, lap = derivatives(x)
```

Each thread computes the activation, tangent channels and Laplacian of a hidden
unit at one point. The first layer reads the tangent seeds from the weights.
Backward recomputes the local tanh derivatives instead of storing them between
passes. With `grad=False` the last hidden layer omits the outgoing tangents.

Use `fl.mlp([d, ..., m])` with its default tanh, biased linear layers, contiguous
parameters and no hooks. The input must be a nonempty matrix with 1 to 32
coordinates, all of which enter the Laplacian. The kernels support first-order
backward through the returned derivatives. Leave `fused=False` for higher-order
autograd, torch.func, autocast, LM, other models or partial Laplacians.
Compilation happens once per device and input dimension per process. It uses
private PyTorch NVRTC helpers tested on PyTorch 2.11.0+cu128. If unavailable,
the ordinary implementation remains accessible with the default settings.

Run `python benchmarks/timing/bench_fused.py` for separate timings of ordinary execution,
fusion, graph replay and both together. It checks the outputs and gradients before
measuring the median of 50 synchronized calls. Setup and compilation are excluded.
The training measurement differentiates the mean squared Laplacian with respect
to all parameters and excludes the optimizer step.

## Known limits

- `step_chunked` with the default solver needs several `P x P` matrices in `float64`. It runs out of memory at `P = 19329` on 8 GB; use `solver="cg"`.
- Allen-Cahn at small `eps` fails without continuation.
- K-FAC with `"marquardt"` or `"marquardt_decay"` can be far worse than with `"identity"`.
- On the QR path (`d > H`) a rank-deficient first weight matrix gives `nan` in the parameter gradient of a loss that contains `grad`, and in second-order gradients of any loss. `lambda x: net(x)` avoids the path.
- `BatchNorm` works in `eval()` mode only, and its trainable scale and bias count among the at most 64 parameters outside the layers with a fast Jacobian. Above that, the slow autograd Jacobian is used, with a warning. Freeze them or use `LayerNorm`.
- Some parameters have no effect in exact arithmetic: the bias of the keys in softmax attention, and a common shift of the biases right before a `LayerNorm`. In `float32` their columns of `J` are rounding errors of up to about 1e-7 relative to the largest column † (1e-16 in `float64`). Harmless with damping, but `bias=False` in these places is cleaner.
- `solver="cg"` steps are approximate. For the last digits switch to a direct solve in `float64`.

## Benchmark your setup

For a version comparison, see the [benchmark audit](benchmarks/archive/audit/audit.md)
and its [reproduction commands](benchmarks/archive/audit/audit.md#reproduce).
Separate automatic changes from options such as fusion and CUDA graphs.
Compare replay against replay when the alternative also supports capture.

Run from the repository root. Use `python -m pip install -e ".[dev,bench]"` to
install the checkout. Check `python -c "import fltorch; print(fltorch.__file__)"`
if an option is missing. The examples below use this checkout. For comparisons
with older revisions, use the same benchmark script in both working trees.

| Question | Command | What to compare |
|---|---|---|
| How fast are the automatic shortcuts? | `python benchmarks/timing/bench_paths.py` | CPU and available CUDA timings. Run on each revision for a before/after comparison. |
| How much do [MLP contractions](#mlp-contractions) save? | `python benchmarks/timing/bench_contractions.py` | Time, CUDA memory and numerical differences with and without the contractions. Use `--device cpu` for CPU. |
| Does graph setup pay for itself? | `python benchmarks/timing/bench_cuda.py` | Setup time, evaluation, backward and a full Adam step |
| Should I use fusion, replay or both? | `python benchmarks/timing/bench_fused.py` | Four paths on the same network, checked against ordinary execution |
| Should I group CG chunks? | `python benchmarks/timing/bench_chunked_cg.py` | Whole LM steps, peak allocations, trial counts and loss differences |
| Does grouping reach the same loss sooner? | `python benchmarks/timing/bench_chunked_cg.py --target` | Independent runs from the same weights, up to 30 steps |

### CUDA timings

These are [`bench_fused.py`](benchmarks/timing/bench_fused.py) results on an RTX 2080 with
PyTorch 2.11.0+cu128. The network has four inputs, one output and tanh hidden
layers of width 64. All four paths use float32 and `grad=False`. Times are median
milliseconds after warmup, excluding compilation and graph setup. Backward rows
include the forward pass and the parameter gradient of the mean squared Laplacian.

| Work | Points | Hidden layers | Ordinary | Fusion | Replay | Both |
|---|---:|---:|---:|---:|---:|---:|
| Evaluate | 1,024 | 4 | 2.017 | 0.627 | 0.348 | **0.205** |
| Forward + backward | 1,024 | 4 | 4.886 | 1.843 | 0.943 | **0.801** |
| Forward + backward | 1,024 | 8 | 9.025 | 3.014 | 1.665 | **1.107** |
| Forward + backward | 16,384 | 4 | 7.557 | 2.901 | 7.545 | **2.886** |

At 1,024 points, try replay first. At 16,384 points, fusion alone captured
almost all the gain and still allowed variable batch sizes. Compare columns
directly because the two speedups overlap. For a short run, divide setup time
by the time saved per call to estimate how many calls repay setup.

For a full training step, [`bench_cuda.py`](benchmarks/timing/bench_cuda.py) measured
5.384 ms with ordinary derivatives and 1.308 ms with replay at 1,024 points
and four inputs. Both runs sampled fresh points and used PyTorch's fused Adam.
The `fused=True` flag on Adam affects the optimizer only. To enable fltorch
kernel fusion as well, set it separately on `fl.capture_laplacian`.

### Before adopting a setting

1. Start with ordinary derivatives. Record the device, PyTorch version, dtype,
   layer sizes, batch size, `dims`, `grad`, seed and optimizer settings.
2. Compare the value, requested spatial gradient, Laplacian and parameter
   gradients on identical points and weights. Keep the same loss and precision.
3. Measure the whole workload after warmup. Synchronize CUDA before and after
   timing. Record setup time, peak memory and the number of calls per capture.
4. Compare time to the same error on held-out points, including boundary data.
   Check multiple seeds if convergence changes. For LM also record the chunk
   size, damping, tolerance and number of trials.

## Where the numbers come from

Codes such as S8 name cases in [`ml_stress.py`](benchmarks/archive/scripts/ml_stress.py).
The [stress tests](benchmarks/archive/legacy/ml_stress_after.json) and
[baseline tables](benchmarks/archive/legacy/tables.md) ran on an i7-9700K and an RTX 2080
with 8 GB. Results use one seed unless stated otherwise. A dagger (†) marks shorter runs
on the same machine outside those files. Treat the numbers as a guide to relative
cost, not a promise for your hardware.

| Code | Problem |
|---|---|
| S2b | LM step with 8,192 residuals and about 25,000 parameters |
| S3 | `step` against `step_chunked` with 16,384 and 32,768 points |
| S6c | Allen–Cahn with an interior layer, directly and by continuation |
| S6d | Regression with badly scaled data or outliers |
| S6e | Fresh points against fixed points, 4D Helmholtz |
| S7 | Gated networks and other architectures |
| S8 | Poisson in 20 and 100 dimensions with wide networks |
| S9 | Default settings over three seeds, including a ring of 100 coupled oscillators |
| S10 | Black–Scholes for 10 and 100 correlated assets |

Links in this guide are relative to the
[repository](https://github.com/PinnSpace/forward-laplacian-torch). The benchmark scripts
are only there, not in the installed package.
