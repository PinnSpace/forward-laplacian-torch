# fltorch benchmark audit

Measured on 31 December 2026 with an RTX 2080 (8 GB), an i7-9700K (eight
threads), Windows 11, Python 3.13.5 and PyTorch 2.11.0+cu128. The checkout was
`8087727`. Each raw file records the machine load at the start. No other
benchmark was scheduled concurrently. Timing variation can still arise from
GPU clocks, the Windows desktop and background work.

Three comparisons answer different questions.

* For training, load v0.1.1 and the checkout in the same Python process.
  Run the unchanged Helmholtz and Schrödinger examples with identical LM step
  counts, seeds and resampling schedules. The README identifies v0.1.1 as the
  original training baseline.
* For the Laplacian table, use the revision that last updated the recorded
  derivative data (`6ac49e2`) as a historical code reference. It is a proxy
  because the archived JSON does not record a Git revision.
* For the most recent change alone, compare `bb2c9e7` with `8087727` on
  identical inputs and weights. Both identify themselves as 0.4.1.

## Training

![Training time and test accuracy by problem](audit_training.png)

FP64, seeds 0–2. The 2D example originally used only seed 0. The other two
seeds are reported separately in the raw data. We alternate which LM version
runs first. Time includes sampling and synchronized optimizer steps. Test
evaluation runs outside the clock. Times and relative L² errors are medians.
The speedup is the ratio of median times to complete the same number of steps.

| Problem | LM steps | v0.1.1 | 8087727 | Speedup | Old error | New error (range) |
|---|---:|---:|---:|---:|---:|---:|
| 4D Helmholtz (GPU) | 150 | 7.39 s | 3.70 s | 2.00× | 0.194% | 0.194% (0.143-0.205%) |
| 1D Schrödinger (CPU) | 6 × 60 | 9.20 s | 7.48 s | 1.23× | 0.237% | 0.237% (0.23-0.258%) |
| 2D Schrödinger (GPU) | 6 × 60 | 30.48 s | 10.82 s | 2.82× | 1.97% | 1.97% (1.89-2.79%) |

For 4D Helmholtz the median first crossing of 1% relative test error moved
from 2.95 s to 1.31 s. This measures the first crossing, which can be temporary.
For Schrödinger the logged curves refer to the current window, so the table
uses the final error across all six windows.

### PyTorch Adam followed by L-BFGS

The main external comparison uses nested `torch.autograd.grad` calls for
all PDE derivatives in **both** stages. The Schrödinger example still uses
the same helper to pair real channels into a complex tensor. Both PyTorch
baselines share the architecture, initial weights, precision, PDE terms and
training distributions of the LM examples. The runs use the measured LM
budget for each seed and window. They were collected separately.

| Problem | LM | Adam, autograd | Adam then L-BFGS, autograd | Hybrid seed range |
|---|---:|---:|---:|---:|
| 4D Helmholtz  ·  GPU | 0.194% in 3.70 s | 99.252% in 3.74 s | 100.473% in 3.71 s | 100.12% to 101.39% |
| 1D Schrödinger  ·  CPU | 0.237% in 7.48 s | 70.223% in 7.77 s | 82.289% in 7.51 s | 78.34% to 82.29% |
| 2D Schrödinger  ·  GPU | 1.974% in 10.82 s | 96.094% in 11.01 s | 96.880% in 10.85 s | 94.08% to 99.53% |

Adam uses fresh samples and cosine decay until half the budget has elapsed,
checked every ten GPU steps or five CPU steps. L-BFGS uses the remaining time
with one new fixed batch per window, a fresh history of up to 100 pairs,
initial step size 1 and Strong Wolfe line search. Timing includes CUDA graph
capture for Adam and for the L-BFGS objective and gradients. PyTorch runs
the line search outside the graph. We check the deadline after each L-BFGS
iteration, allowing the last line search to finish. Actual times include
that overrun. The 50/50 split and L-BFGS settings are fixed, not tuned.

For each problem, each Adam variant independently selected its starting
learning rate on seed 43 by the final solution error of its complete pipeline.
The four candidates and analytical evaluation points are shared. The medians
describe short budgets on three seeds. A ratio of errors is not a speedup.
[Hybrid trials, stage times and counts](audit_hybrid.json) and
[Adam with autograd](audit_autograd.json) include all validation runs.

### Adam with Forward Laplacian


LM and Adam with Forward Laplacian use the same network, precision, equation, batch size and sampling
distribution. LM draws fresh points every five steps for Helmholtz and every
ten for Schrödinger. Adam resamples every step. Its budget is the measured
checkout LM time for that seed and, for Schrödinger, that window. Adam finishes
the last block of 10 GPU or 25 CPU steps. The table reports actual elapsed time.

For each problem we chose the lowest final validation error among learning
rates 0.003, 0.01, 0.03 and 0.1 on training seed 43, using the seed 0 time
budget. The examples use a fixed analytical evaluation grid or point set across
training seeds, including tuning. The cosine schedule ends at 1% of the starting
rate. CPU runs use the example implementation. CUDA runs capture sampling,
forward and backward and use fused Adam. Capture setup is timed. Custom fltorch
kernel fusion only supports FP32, so the training runs do not use it.

| Problem | Adam rate | LM time | Adam time | LM error | Adam error (range) |
|---|---:|---:|---:|---:|---:|
| 4D Helmholtz (GPU) | 0.003 | 3.70 s | 3.72 s | 0.194% | 94.7% (93.2-100%) |
| 1D Schrödinger (CPU) | 0.01 | 7.48 s | 7.71 s | 0.237% | 67.2% (67-72%) |
| 2D Schrödinger (GPU) | 0.003 | 10.82 s | 10.96 s | 1.97% | 93.9% (88.2-95%) |

We also reran 4D Helmholtz with five times the new LM time and the historical
Adam rate of 0.03. Adam reached median error 8.25% in 18.52 s, compared with
20.0% in 37.32 s in the archived experiment. This is a different time budget
and execution mode, not a controlled estimate of a change in Adam. The new LM
median was 0.194% in 3.70 s. Error ratios at a deadline do not measure speedup.

Raw training runs and curves are in [the original seed set](audit_convergence.json),
[Adam tuning and tests](audit_adam.json) and [the extra 2D seeds](audit_more_seeds.json).

## Laplacian and parameter gradients

The derivative workload uses a float32 tanh MLP with four hidden layers of
width 64 and one output. It computes the Laplacian and the parameter gradients
of its mean square, omitting the final bias as in the original benchmark.
All paths use seed 0. The maximum relative L² discrepancy across the Laplacian
and individual parameter gradients was 5.08e-6 or less. We also verified the
value and full spatial gradient of the fused implementation separately.

GPU times in ms are medians of 15 synchronized calls after warmup. **API** uses
`fl.capture_laplacian(net, x, grad=False, fused=True)` with the loss and gradient
call outside the captured function. **Full graph** captures the entire fixed
input calculation, including loss and backward, with fused kernels for fltorch.
**Best alternative** is the fastest full graph among double autograd,
`torch.func.hessian` and JVP of grad. The ratio compares the last two times.
It describes repeated evaluations, excluding setup, sampling and optimizer work.

| N | d | Historical code | Current ordinary | Fused | API | Full graph | Best alternative | Ratio |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 2 | 4.560 | 4.775 | 1.857 | 0.845 | 0.312 | 1.289 | 4.13× |
| 1,024 | 4 | 4.574 | 4.821 | 1.858 | 0.849 | 0.371 | 1.592 | 4.29× |
| 1,024 | 8 | 4.577 | 4.811 | 1.871 | 0.889 | 0.443 | 2.161 | 4.88× |
| 1,024 | 16 | 4.589 | 4.842 | 1.859 | 1.058 | 0.693 | 3.106 | 4.48× |
| 1,024 | 32 | 4.572 | 4.999 | 1.857 | 1.310 | 1.122 | 5.429 | 4.84× |
| 16,384 | 2 | 5.874 | 6.011 | 2.345 | 2.127 | 1.977 | 8.383 | 4.24× |
| 16,384 | 4 | 7.525 | 7.554 | 2.900 | 2.880 | 2.726 | 13.009 | 4.77× |
| 16,384 | 8 | 11.004 | 11.015 | 4.389 | 4.369 | 4.219 | 21.391 | 5.07× |
| 16,384 | 16 | 17.759 | 17.769 | 7.430 | 7.415 | 7.250 | 38.389 | 5.29× |
| 16,384 | 32 | 30.261 | 30.275 | 14.213 | 14.106 | 13.940 | 72.867 | 5.23× |

At 1,024 points the ordinary GPU path was 5–9% slower than the historical
code, while at 16,384 points it was within 3%. The large gains here require
opting in. For variable batch sizes, try fusion alone. For example at 16,384
points in 4D it took 2.90 ms versus 2.88 ms using the captured API. The
historical 7.6 ms README figure remains accurate for ordinary execution.

On CPU with 1,024 points, current ordinary execution took 5.23, 6.34, 8.97,
17.99 and 31.41 ms for 2 through 32 dimensions. The 16D legacy timing was
particularly variable. [Raw data](audit_derivatives.json) include every sample,
maximum per-tensor relative discrepancy, setup times and additional peak CUDA
allocations including capture. Setup varies with kernel cache state and run
order. These measurements use one model per shape, not independent training runs.

## Automatic changes since bb2c9e7

The previous revision and the checkout use identical FP32 tanh networks.
Each call computes all three outputs and differentiates the sum of their
mean squares. We alternate execution order for each pair, discard three pairs
and report medians of the next 15 pairs in ms. No graph or fusion option is set.
The partial Laplacian uses the first five coordinates and returns all 100
gradient components. The factor has five columns per point.

| Work | Widths | N | GPU before → after (ms) | GPU ratio | CPU before → after (ms) | CPU ratio |
|---|---|---:|---:|---:|---:|---:|
| standard | 4, 64, 64, 64, 64, 1 | 1,024 | 5.20 → 5.19 | 1.00× | 6.55 → 6.50 | 1.01× |
| shallow | 32, 128, 1 | 1,024 | 2.23 → 2.26 | 0.99× | 15.82 → 1.74 | 9.09× |
| dense | 256, 32, 32, 32, 1 | 1,024 | 9.57 → 6.36 | 1.51× | 132.67 → 29.85 | 4.44× |
| partial | 100, 128, 128, 1 | 2,048 | 9.10 → 3.92 | 2.32× | 150.34 → 17.37 | 8.66× |
| factor | 100, 128, 128, 1 | 2,048 | 17.76 → 3.88 | 4.57× | 328.76 → 19.62 | 16.75× |
| full | 128, 32, 256, 1 | 8,192 | 18.20 → 5.37 | 3.39× | 312.42 → 80.27 | 3.89× |

The ordinary four-layer control barely changed. The shallow path on GPU
reduced peak allocation from 73 to 6 MiB but did not reduce latency. The
factor case reduced it from 773 to 50 MiB. The maximum relative difference
in any checked output or parameter gradient was 2.74e-5 or less.
[Paired samples and GPU allocations](audit_paths.json).

## Linear systems

The historical Woodbury and chunked timings still describe this GPU well.
With 512 FP64 residuals and 8,705 parameters the dense solve took 66.82 ms
(previous table 67.4 ms) and Woodbury took 6.05 ms (6.1 ms). Those timings
exclude building the Jacobian. CPU Woodbury at that size took 25.0 ms
versus 16.7 ms in the archive. This is a cross-run discrepancy, not an
isolated version effect.

For a full CUDA step with 32,768 points and 2,641 parameters, the checkout
took 119 ms and 1,787 MiB. Chunks of 1,024 took 459 ms and 160 MiB.
The original figures were 118 and 449 ms. The original benchmark checks
the losses agree to relative tolerance 1e-9. [All 28 results](audit_linear.json).

## Reproduce

Run from the repository root with the benchmark dependencies installed and
a Git checkout containing v0.1.1, 6ac49e2 and bb2c9e7. The scripts load the
historical Python files into temporary packages. The working tree stays on
its current revision. Use the commands in order, one at a time. Rerunning
replaces the corresponding audit output and leaves the original data intact.

```sh
python benchmarks/archive/scripts/bench_audit.py convergence
python benchmarks/archive/scripts/bench_audit.py adam
python benchmarks/archive/scripts/bench_audit.py more_seeds
python benchmarks/archive/scripts/bench_audit.py autograd
python benchmarks/archive/scripts/bench_audit.py hybrid
python benchmarks/archive/scripts/bench_audit.py derivatives
python benchmarks/archive/scripts/bench_audit.py paths
python benchmarks/archive/scripts/bench_audit.py linear
python benchmarks/archive/scripts/report_audit.py
```

The last command checks the raw data and regenerates the figure. The tables
here describe the recorded run. For further workloads and restrictions see
the [tuning guide](../../../TUNING_GUIDE.md). This run covers the main README
training examples, derivative training paths and linear solves. The S1–S11
stress suite and the original plots remain historical.
