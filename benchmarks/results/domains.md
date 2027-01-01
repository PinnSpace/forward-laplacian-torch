# Time to accuracy in quantum mechanics, finance and fluid dynamics

[Training code](../bench_domains.py) · [All runs](domains.json) · [Report generator](../report_domains.py) · [Benchmark index](../README.md)

How long does each method take to reach the same relative field error?
Each run has a five-second training budget. The comparison changes both
the optimiser and the derivative implementation. See the [derivative audit](../archive/audit/audit.md#laplacian-and-parameter-gradients)
for separate timings.

![Field error over training time for three tasks](domains.png)

The curves show relative L² errors on 16,384 unseen points. For each requested
quarter-second checkpoint we use the first measurement on or after that time.
Shading spans the middle half of the five test seeds. Times in the tables use
actual synchronized measurements. The graph connects observations for readability.

## Final field errors

Errors and times are medians. Ranges include all five test seeds. Memory is the
median peak PyTorch allocation in MiB during training and field checks, excluding
the final task-specific diagnostics. This excludes non-PyTorch allocations. Runs
share a process, so live allocations from earlier trials can affect these peaks.
Use separate processes to establish per-method memory requirements.

<!-- results -->
| Task | Method | Final error | Range | Seconds | Peak MiB |
|---|---|---:|---:|---:|---:|
| Schrödinger soliton | Adam → L-BFGS | 1.43% | 1.02% – 2.1% | 5.06 | 198.3 |
| Schrödinger soliton | LM | 0.00312% | 0.0022% – 0.00485% | 5.01 | 227.3 |
| Basket call (5 assets) | Adam → L-BFGS | 3.38% | 2.75% – 3.75% | 5.12 | 410.6 |
| Basket call (5 assets) | LM | 0.119% | 0.0915% – 0.158% | 5.01 | 406.8 |
| Inverse Navier–Stokes | Adam → L-BFGS | 1.22% | 1% – 1.58% | 5.07 | 586.4 |
| Inverse Navier–Stokes | LM | 0.243% | 0.226% – 0.314% | 5.01 | 623.7 |

Selected Adam rate / switch fraction for each task, in order of appearance.

- Schrödinger soliton 0.03 / 50%
- Basket call (5 assets) 0.01 / 50%
- Inverse Navier–Stokes 0.03 / 50%

## Time to accuracy

Each cell shows the median first observed crossing and the count that ever reached the target. A missed target counts as infinity when ranking all five seeds. A dash means fewer than three reached it. A crossing can be temporary.

| Task | Method | 10% | 1% | 0.1% | 0.01% |
|---|---|---:|---:|---:|---:|
| Schrödinger soliton | Adam → L-BFGS | 2.78 s (5/5) | — (1/5) | — (0/5) | — (0/5) |
| Schrödinger soliton | LM | 0.25 s (5/5) | 0.51 s (5/5) | 1.03 s (5/5) | 3.27 s (5/5) |
| Basket call (5 assets) | Adam → L-BFGS | 1.25 s (5/5) | — (0/5) | — (0/5) | — (0/5) |
| Basket call (5 assets) | LM | 0.26 s (5/5) | 0.75 s (5/5) | — (1/5) | — (0/5) |
| Inverse Navier–Stokes | Adam → L-BFGS | 0.76 s (5/5) | — (0/5) | — (0/5) | — (0/5) |
| Inverse Navier–Stokes | LM | 0.26 s (5/5) | 0.26 s (5/5) | — (0/5) | — (0/5) |

## Physical and financial metrics

Medians at the final checkpoint. Higher fidelity is better.

| Task | Metric | Adam → L-BFGS | LM |
|---|---|---:|---:|
| Schrödinger soliton | Final wavefunction error | 2.04% | 0.00431% |
| Schrödinger soliton | Final fidelity ↑ | 0.9996448159 | 0.9999999982 |
| Basket call (5 assets) | Delta error | 11% | 0.875% |
| Inverse Navier–Stokes | Convection error | 18.4% | 0.897% |
| Inverse Navier–Stokes | Viscosity error | 71.1% | 4.56% |
<!-- end -->

The noisy flow illustrates why endpoint error and first crossing matter together.
The LM median velocity error bottoms out near one second and then rises slightly.
The run does not establish whether the cause is noise fitting or another effect.
The test curve was never used for early stopping.

## What the three problems measure

### Quantum mechanics · nonlinear Schrödinger soliton

The focusing equation on $[-6,6]$ with $0\leq t\leq1$ is

$$
i\psi_t + \tfrac12\psi_{xx} + |\psi|^2\psi=0.
$$

The [reference](../ml_stress.py) is $\psi=\mathrm{sech}(x-t)e^{ix}$.
We prescribe the exact initial and endpoint values and fit real and imaginary
channels. The field error includes phase. At $t=1$ we also integrate on 4,097
equally spaced points by the trapezoidal rule. Fidelity is the squared magnitude
of the inner product divided by the product of the squared norms. A constant
global phase changes the field error while leaving fidelity unchanged.

### Finance · five-asset geometric basket call

For five independent assets take $x_i=\log S_i$ in $[-0.4,0.4]$, volatility 0.2,
rate 0.03, strike 1 and time to maturity $\tau$ in $[0,1]$. In log coordinates

$$
V_\tau=0.02\Delta V+0.01\sum_i V_{x_i}-0.03V.
$$

The payoff is $\max(\exp(\bar x)-1,0)$, where $\bar x$ is the mean log price.
At maturity the log geometric average conditional on today's prices is normal
with mean $\bar x+0.01\tau$ and variance $0.008\tau$. We use the discounted
lognormal expectation for boundary values and reference prices. The zero-time-to-maturity
payoff has a kink. Delta error pools all five components $e^{-x_i}V_{x_i}$
computed by autograd on the same test points. This benchmark has a one-dimensional
sufficient statistic and does not establish scaling to general baskets.

### Fluid dynamics · inverse incompressible Navier–Stokes

On $[-1,1]^2$ for $0\leq t\leq 1$ the network predicts two velocities and pressure.

$$
U_t+c(U\cdot\nabla)U+\nabla p=\nu\Delta U,\qquad \nabla\cdot U=0.
$$

The [travelling Taylor–Green vortex](../bench_inverse_ns.py) moves at speed 0.6.
We generate 512 observations of velocity only, adding independent Gaussian noise
with standard deviation 1% of each component's sample standard deviation (divisor 512).
The field score uses clean velocities. We jointly estimate unrestricted coefficients
starting at $(c,\nu)=(0.5,0.25)$ with truth $(1,0.1)$. For each coefficient we
take the median of absolute relative errors. Hyperparameters are selected on
velocity error alone. Pressure is unobserved and has an arbitrary time-dependent offset.

## Experimental controls

- FP64 on an RTX 2080. The saved environment records PyTorch, driver-facing CUDA
  runtime, GPU load and the library Git revision. Use the accompanying scripts
  to reproduce the experiment. Startup CPU utilisation reached 27.4% and GPU
  utilisation was 11%. The machine triggered the 25% CPU warning. Treat times
  as approximate and rerun on an idle machine before making speed claims.
- Two tanh layers of width 24 and a linear output. Both methods start with the
  same weights, 1,024 fixed uniform interior points and 512 labelled points per
  seed. The forward problems use 256 uniformly sampled initial or payoff points
  and 256 points on random faces. Loss is the mean squared Euclidean PDE residual
  plus nine times the mean squared Euclidean data discrepancy.
- On seed 44 each task checks the analytic PDE residual below 1e-10 and compares
  loss and all parameter gradients across derivative implementations with
  relative tolerance 1e-9 and absolute tolerance 1e-11. Warm-up is separate.
- Default fltorch LM uses Forward Laplacian over spatial dimensions. The PyTorch
  baseline uses nested autograd, fused Adam and Strong Wolfe L-BFGS (rate 1,
  history 100, up to five iterations per block). CUDA graphs replay the fixed
  loss and backward pass for both baseline phases.
- We select the best final validation field error on seed 43 over Adam rates
  0.003, 0.01 and 0.03 crossed with switch fractions 20% and 50%. Test seeds
  0–4 change data and weights. We alternate method order and keep every test
  run. Five seeds describe variation and do not establish statistical significance.
- Exclude validation, warm-up, data generation, model creation and evaluation.
  Include optimiser construction and graph capture. Finish the current LM step,
  five-step Adam block or L-BFGS block before checking elapsed time. Actual crossing
  times can precede the first observation. All measurements use the final iterate
  for endpoint metrics. No minimum over test checkpoints is used for selection.
