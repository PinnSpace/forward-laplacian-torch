# PINN training at a fixed time budget

The [README](../../README.md#benchmarks) compares two end-to-end training methods.
[Raw runs](matched.json) include every tuning trial, elapsed times, update counts
and the recovered coefficients. The [training script](../bench_matched.py)
takes graph capture and the exact moving vortex from [shared.py](../shared.py).
The scripts were not committed when these runs were recorded. See
[the note on citing the numbers](../README.md#reproduce).

## Results

Median relative field error on 8,192 unseen points over three test seeds, with the median
training time. Lower is better. Adam rate and switch time were chosen on a separate seed.

<!-- matched:start -->
| Problem | Adam then L-BFGS | fltorch LM | Adam rate | Switch at |
|---|---:|---:|---:|---:|
| Viscous Burgers (1D) | 0.023% (3.08 s) | 4.62e-05% (3.01 s) | 0.01 | 20% |
| Free Schrödinger (1D) | 37% (3.07 s) | 0.0294% (3.02 s) | 0.01 | 50% |
| Poisson (8D) | 3.08% (3.07 s) | 0.201% (3.01 s) | 0.01 | 50% |
| Inverse Navier–Stokes (2D) | 1.96% (3.09 s) | 0.0124% (3.01 s) | 0.003 | 20% |

LM had lower field error in **12 of 12 paired runs**.
<!-- matched:end -->

![Relative field error for both methods on four problems](matched.png)

## Problems

Space is uniform on the box $[-1,1]^d$. Time, where present, is uniform on $[0,1]$.
Each model is a tanh MLP with two hidden layers of width 24 and linear outputs.
Only the spatial coordinates enter the Laplacian.

| Task | Equation and reference | Data |
|---|---|---|
| Viscous Burgers | $u_t+u u_x=0.05 u_{xx}$ with $u=0.5-0.5\tanh(5(x-0.5t))$ | Initial and boundary values |
| Free Schrödinger | $i\psi_t=-\psi_{xx}/2$ with $\psi=\sin(\pi x)\exp(-i\pi^2t/2)$ | Initial and boundary values of both channels |
| Poisson | $s=2\sum_j x_j/\sqrt{8}$, $\Delta u=2-4\sin(s)$ with $u=\sin(s)+\sum_j x_j^2/8$ | Dirichlet values on random faces |
| Inverse Navier–Stokes | $U_t+c(U\cdot\nabla)U+\nabla p=\nu\Delta U$, $\nabla\cdot U=0$ | 256 interior velocity observations without noise or pressure labels |

The inverse problem translates a Taylor–Green vortex at speed 0.6 to the right.
Writing $a=x-0.6t$ and $D=\exp(-0.2t)$ gives
$U=(0.6+D\sin(a)\cos(y),-D\cos(a)\sin(y))$.
The model fits two velocities, pressure and two unrestricted coefficients.
The initial pair $(c,\nu)=(0.5,0.25)$ should approach $(1,0.1)$.
Without translation the convective term is a gradient and pressure can absorb
any change in its coefficient. The separate [noise study](../archive/studies/inverse_ns.json) includes
this negative control and uses resampling and a different data weight.

## Protocol

* Each seed gives both methods the same initial parameters, 1,024 fixed interior
  points and identical data. Forward tasks use 256 boundary points and, where
  applicable, 256 initial points. Both methods minimise the mean squared Euclidean
  PDE residual plus nine times the mean squared Euclidean data error. Initial and
  boundary data share one block. The PDE and data blocks have separate normalisation.
* The metric is the norm of the vector of pointwise errors divided by the norm of
  the reference on 8,192 fresh points. Pool both real channels for Schrödinger and
  both velocities for Navier–Stokes. Pressure has no prescribed gauge.
* Before timing each case, seed 44 checks the exact PDE residual with autograd
  (maximum below 1e-11) and checks equality of initial losses and parameter
  gradients between derivative paths (absolute tolerance 1e-11, relative 1e-9).
  Both methods warm up separately. No warm-up weights enter the timed trials.
* On seed 43 choose the best validation field error over constant Adam rates
  0.003 and 0.01 crossed with 20% and 50% switch targets. LM uses defaults.
  Validation time is excluded. Rebuild both models for each test seed. Alternate
  which method runs first. No test seed selects a checkpoint or configuration.
* Synchronized wall time includes optimiser construction and CUDA graph capture.
  It excludes network construction, point generation and final evaluation.
  Check the deadline after each LM step, five fused Adam steps or one L-BFGS
  block of up to five iterations. Strong Wolfe may need multiple evaluations.
  L-BFGS uses rate 1, history 100 and persistent state. Adam and L-BFGS share
  the same captured nested-autograd loss and backward pass.
  In the JSON, steps counts LM steps or L-BFGS blocks, calls counts L-BFGS
  closure evaluations and adam counts individual Adam updates.

## Interpretation

The experiments measure short-budget accuracy on smooth problems with analytical
solutions. The eight-dimensional example has a low-dimensional ridge plus a
quadratic term. The inverse flow is synthetic and laminar. These data cannot
establish asymptotic convergence, performance on turbulent data or scaling to
large networks. Three seeds give descriptive ranges only. The GPU was shared
with the desktop (11% utilisation at startup). Hardware load and clock changes
can affect how many steps fit. The recorded Git revision identifies the library
checkout. The accompanying scripts contain the experiment code.
