# Limitations and negative results

## Sampling and generalisation

N counts real scalar residuals across all blocks and P counts trainable scalars.
When N is smaller than P, the Jacobian has at most N independent rows. Damping
can make the step well defined, but a small residual on fixed points gives no
guarantee away from them. Even N greater than P does not ensure independent constraints.

In a 100D Poisson S8 check, N was 2,048 (1,536 interior and 512 boundary)
and P was 29,569. Both optimisers used the Forward Laplacian, FP32 and
a five-second budget on an RTX 2080. Adam used a starting rate of 0.001.
The table shows one run per setting on 20,000 independent evaluation points.

| Training points | LM relative error | Adam relative error |
|---|---:|---:|
| Fixed | 63.5% | 53.9% |
| Fresh every step | 6.73% | 46.5% |

LM fitted the fixed points to a loss of 1.33e-12 and still lost to Adam on
the test set. Resampling reversed the ordering. This is a diagnostic example,
not a universal crossover rule or the tuned Adam to L-BFGS comparison.

[Raw measurements](benchmarks/archive/studies/s8_sampling.json) ·
[Implementation](benchmarks/archive/scripts/ml_stress.py) ·
[Sampling advice](TUNING_GUIDE.md#collocation-points)

To include these four cases in a full S8 run on CUDA, use
`python benchmarks/archive/scripts/ml_stress.py --cases S8 --out reproductions/s8.json`.
Compare the uncentered 100D rows named fixed or fresh points.
The [original S8 archive](benchmarks/archive/legacy/ml_stress_after.json) used
test seed 1, which overlapped the first fresh training seed. The new test
uses seed 1,000,000,000 outside the training range. Timing differences and
a changed evaluation sample prevent attributing changes solely to this fix.

## Memory, speed and numerical accuracy

- Dense LM stores the Jacobian and/or quadratic workspaces. In the
  [recorded stress tests](TUNING_GUIDE.md#known-limits), direct chunking at
  19,329 parameters exhausted 8 GB. Try Woodbury for few rows or matrix-free
  CG for large systems. CG trades solve accuracy for memory.
- Chunking can be slower. A [32,768-point CUDA run](benchmarks/archive/audit/audit.md#linear-systems)
  reduced peak allocation from 1,787 to 160 MiB while increasing step time
  from 119 to 459 ms. Compare both cost and accuracy at the target precision.
- Check the [QR and layer restrictions](TUNING_GUIDE.md#known-limits) when
  gradients are nonfinite or the fast Jacobian falls back to autograd.
  A full-rank diffusion factor saves no propagation directions.
- A small velocity error can hide poorly determined coefficients. In the
  [stationary vortex control](benchmarks/archive/studies/inverse_ns.json),
  pressure can absorb any convection coefficient. No training duration
  fixes this ambiguity without different observations or dynamics.

## Scope of the comparisons

The [main suite](benchmarks/results/matched.md) and [applications](benchmarks/results/domains.md)
use small networks, short deadlines and three or five paired test seeds.
The chosen baseline is one tuned implementation. Changing both optimiser
and derivatives does not isolate the effect of either. A lower endpoint error
is not a speedup. Compare time to the same target and count failures.

The geometric basket reduces analytically to mean log price. The flows are
laminar. These benchmarks establish neither general high-dimensional scaling
nor performance on turbulent observations or unseen families of PDEs.
The [CPU check](benchmarks/README.md#reproduce) tests analytic
PDE residuals and derivative consistency. Shared errors in boundary data,
sampling or model assumptions still require independent scrutiny.
