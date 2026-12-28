# Tuning guide

What to change when the defaults are too slow, run out of memory or do not converge.

Numbers come from [`ml_stress_after.json`](https://github.com/PinnSpace/forward-laplacian-torch/blob/main/benchmarks/results/ml_stress_after.json) (cases S1 to S11 of [`ml_stress.py`](https://github.com/PinnSpace/forward-laplacian-torch/blob/main/benchmarks/ml_stress.py)) and [`tables.md`](https://github.com/PinnSpace/forward-laplacian-torch/blob/main/benchmarks/results/tables.md), measured on an i7-9700K and an RTX 2080 with 8 GB. Those marked † are separate, shorter runs on the same machine that are not in these files. Results are for one seed unless stated otherwise. `N` is the number of residuals, `P` of parameters, `d` of input coordinates and `H` the width of the first layer.

## Where to start

| situation | setting |
|---|---|
| `P` up to a few thousand, high accuracy | `float64`, all defaults |
| `N < P`, fresh points, GPU | `float32`, `tolerance=1e-3` |
| `P >= 10,000` and thousands of points | `float32`, `solver="cg"` |
| `N` much larger than `P`, `P` up to about 10,000 | `step_chunked` |
| `N` and `P` both large | `step_chunked` with `solver="cg"` |
| inputs or outputs of very different size | `AffineModel` |
| outliers in data | `loss="cauchy"` or `"huber"` with `loss_scale` |
| stuck in a wrong solution | continuation with `fit_sequential` |

## Input dimension

**`d <= H`.** One direction is propagated per coordinate; the cost grows linearly in `d`. Ask for `grad=False` if you do not need the gradient, and use `dims` to leave coordinates out.

**`d > H`.** The gradient lies in the row space of the first weight matrix, so `forward_laplacian` propagates `H` directions, from a QR factorisation, instead of `d`. This is exact and automatic. At `d = 256`, `H = 64` a training pass went from 188 to 31 ms on the CPU (512 points) and from 32.5 to 7.7 ms on the GPU (2048 points), with less than a fifth of the memory. It is used only if

- the model is an `nn.Sequential` that starts with an `nn.Linear` without hooks. A wrapper such as `lambda x: net(x - 0.5)` turns it off, so shift the points instead;
- it saves enough: `N * (d - H) * H` of at least `2^18` on the CPU and `2^22` on the GPU (`QR_MIN_SAVING`);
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

## Collocation points

**Fixed points are overfitted in high dimension.** With `P > N` a step can fit every point exactly and be wrong everywhere else. S8 after five seconds, 2048 points:

| problem | points | loss on the fixed points | relative error |
|---|---|---:|---:|
| 20D Poisson | fixed | 3.8e-8 | 8.0e-3 |
| | fresh at every step | 1.6e-5 | **1.7e-3** |
| 100D Poisson | fixed | 1.3e-12 | 0.66 |
| | fresh at every step | 1.7e-3 | **2.0e-2** |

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

## Use the structure of the problem

**Particles and pairs.** Share one small network, with points of shape `(N, pairs, d)`. Every pair is differentiated in its own `d` coordinates only. `PairFeatures()` turns a pair `(a, b)` into `a^2 + b^2` and `a b`, so that exchange and parity hold exactly; `symmetric=False` appends `a - b`.

```python
phi = torch.nn.Sequential(fl.PairFeatures(), fl.mlp([2, 16, 16, 1]))
out = fl.forward_laplacian(phi, torch.stack([x, x.roll(-1, 1)], dim=-1))  # x: (N, D)
```

For a ring, exchange symmetry also fixes a gauge: any `h(a) - h(b)` cancels in the sum over the ring, so a general pair network has directions that no residual sees. In S9 a plain pair network with 16 units per layer solves a ring of 100 coupled oscillators in 2 seconds on 3 of 3 seeds, with errors of 3.0e-2 to 3.1e-2. The best possible sum over neighbours has 2.7e-2: here the ansatz is the limit, not the optimiser.

**Architectures.** `ModifiedMLP([d, 64, 64, 1])` is the gated network of Wang, Teng and Perdikaris; its hidden layers must have equal width. `RWFLinear(in_features, out_features, bias=True, mean=0.5, std=0.1)` is a linear layer with random weight factorisation, `W = exp(s) V`. Both have exact layerwise Jacobians. Gating is not free: in S7 a step takes 34 ms with three gated hidden layers of width 32, and 10 ms with two plain ones.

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

## Known limits

- `step_chunked` with the default solver needs several `P x P` matrices in `float64`. It runs out of memory at `P = 19329` on 8 GB; use `solver="cg"`.
- Allen-Cahn at small `eps` fails without continuation.
- K-FAC with `"marquardt"` or `"marquardt_decay"` can be far worse than with `"identity"`.
- On the QR path (`d > H`) a rank-deficient first weight matrix gives `nan` in the parameter gradient of a loss that contains `grad`, and in second-order gradients of any loss. `lambda x: net(x)` avoids the path.
- `BatchNorm` works in `eval()` mode only, and its trainable scale and bias count among the at most 64 parameters outside the layers with a fast Jacobian. Above that, the slow autograd Jacobian is used, with a warning. Freeze them or use `LayerNorm`.
- Some parameters have no effect in exact arithmetic: the bias of the keys in softmax attention, and a common shift of the biases right before a `LayerNorm`. In `float32` their columns of `J` are rounding errors of up to about 1e-7 relative to the largest column † (1e-16 in `float64`). Harmless with damping, but `bias=False` in these places is cleaner.
- `solver="cg"` steps are approximate. For the last digits switch to a direct solve in `float64`.
