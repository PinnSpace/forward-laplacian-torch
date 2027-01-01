# Working with fltorch

Read the [tuning guide](TUNING_GUIDE.md#where-to-start) and [failure cases](LIMITATIONS.md)
before choosing a solver. Keep the published protocol unchanged when reproducing a result.
Use the choices below for a new problem or a separately labelled tuning experiment.

If using an installed wheel, read `python -m fltorch.guide tuning` and
`python -m fltorch.guide limits`. The benchmark commands below require a checkout
of https://github.com/PinnSpace/forward-laplacian-torch. For an application
using the installed library, work in its own environment and skip checkout-only commands.

## Verify first

From the checkout root, install the appropriate PyTorch build and run
`python -m pip install -e ".[dev,bench]"`. Confirm `python -c "import fltorch; print(fltorch.__file__)"`
points into this checkout. Run `python reproduce.py --check` for the seven reference problems.
For a new PDE, test signs, coordinate ordering, scaling, boundary and initial conditions
against an analytic solution or an independently refined numerical solver. Compare
values, spatial derivatives and parameter gradients with nested autograd on a small FP64 batch.

## Choose a training strategy

Record N, the total number of real scalar residuals in a step, and P, the number
of trainable scalars. Count all blocks and channels. A complex residual contributes
two real rows. Count tied parameters once. Inspect Jacobian rank if a fit looks suspicious.

| Situation | First experiment | What to compare or check |
|---|---|---|
| Small model, high accuracy | FP64, `solver="auto"`, `tolerance=0` | Compare a direct solve with the default. Inspect damping and rejected trials. |
| N below P | `step` with auto or `solver="woodbury"` | Solves in residual space. Try fresh points every step, then increase N. Check held-out error. |
| Many more residuals than parameters | `step_chunked(chunks)` | Try chunks of 512, 1024 and 2048 if memory permits. Compare with an unchunked step on a small batch. |
| Large P or a dense system exceeds memory | `solver="cg"` | Compare 8 and 16 iterations. Try `cg_precond="kfac"` with `scaling="identity"`. Test Woodbury when N is small. |
| Both N and P are large | `solver="cg"` with `step_chunked` | Try `cg_batch_chunks=True` for many small cached CUDA chunks. Measure peak memory and full step time. |
| Fresh batches, throughput matters | FP32, `tolerance=1e-3` | Compare against FP64 on held-out points and gradients. Direct FP64 is the accuracy reference. |
| Jacobian fallback warning | Keep `jacobian="auto"` and examine the warning | Check cross-point dependencies and unsupported layers. Group unknown coefficients in one parameter tensor. |
| Coordinate directions greatly outnumber hidden units | Pass the sequential MLP directly | Check first-layer rank. Use `lambda x: net(x)` as a control if QR gradients are unstable. |
| Only some coordinates diffuse | Restrict `dims` to those coordinates | Retain time and other first derivatives when the PDE needs them. |
| Low-rank covariance | `forward_operator(..., sigma=F, drift=b, grad=False)` | Verify against dense covariance. Request gradients if needed for controls. |
| Repeated first-order CUDA work | [CUDA graphs](TUNING_GUIDE.md#cuda-graphs) | Match replay scope and count capture cost. Check that new inputs and parameters affect outputs. |
| FP32 CUDA tanh network | [Fused kernels](TUNING_GUIDE.md#fused-cuda-kernels) | Verify supported shapes and derivative order before timing. |
| Ill-scaled variables or blocks | Center inputs, try `AffineModel`, `damping="auto"` or `balance_blocks` | Apply square-root weights to residuals. Hold them fixed during trial steps. |
| Outliers or difficult landscapes | [Robust losses and continuation](TUNING_GUIDE.md#hard-landscapes) | Tune `loss_scale` on validation data. Try `fit_sequential` for a sequence of related problems. |

Draw points outside the closure. Keep points, weights and chunk order fixed through
all trials of one step. Supply a callable returning a fresh iterator over the same
chunks. Match block keys across chunks. Chunking the direct solver still costs
order P squared storage and excludes Woodbury and `geodesic=True`.
For N above P, try refreshing every 5–10 steps. If the distribution changes,
see [collocation guidance](TUNING_GUIDE.md#collocation-points) for `resampled()` and `reset()`.

## Compare and report

- Use [the benchmark index](benchmarks/README.md) to locate the relevant script.
  `python reproduce.py` runs the main comparison. `--suite domains` runs applications.
  Keep local outputs in `reproductions/` and publish only deliberately selected artifacts.
- Pair initial weights and data across methods. Keep tuning seeds separate from test
  seeds. Record all configurations, failures, elapsed times, hardware and precision.
  Use synchronized CUDA timing and show setup and replay costs separately when relevant.
- Report held-out relative error and task-specific quantities. Distinguish error ratios
  at a deadline from time ratios at equal accuracy. Include missed targets.
- After code changes run `python -m ruff check .`, `python -m ruff format --check .`
  and relevant tests with `python -m pytest`. Keep timing runs separate from tests.
