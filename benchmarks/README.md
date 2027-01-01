# Benchmarks

**Black–Scholes with 100 correlated assets.** On an RTX 2080, fltorch priced
a geometric basket call with **0.343% relative L² error in 4.19 seconds** of
training. Using five common risk factors cut training time from 8.29 s and
made the PDE residual **27.1× faster** to evaluate.

**How quickly can a PINN reach 1% relative error on unseen points?** Across three
applications, fltorch reached that target in **15 of 15 runs**, all within
0.77 seconds. Adam followed by L-BFGS reached it in **1 of 15 runs** within
the five-second budget.

[Black–Scholes](#black-scholes-with-10-and-100-assets) ·
[Time to accuracy](#time-to-accuracy) · [Three-second comparison](#error-after-three-seconds) ·
[Quantum mechanics](#quantum-mechanics) · [Step timing](#step-timing) ·
[When Adam wins](#when-adam-wins) · [Reproduce](#reproduce)

## Black-Scholes with 10 and 100 assets

The network takes every asset's log price and the time to maturity as inputs.
For 100 assets, the covariance matrix is 100 × 100. When five factors drive
the prices, the same covariance can be supplied as a 100 × 5 matrix $F$ with
$A = FF^\top$. This lets fltorch propagate just five diffusion directions.

### Training and pricing accuracy

Both implementations use fltorch and the same rank-five covariance. Each
FP64 run used 100 Levenberg–Marquardt (LM) steps on an RTX 2080. Errors are
relative L² price errors against the analytical solution on 20,000 unseen points.

| Assets | Covariance input | Median LM step | Total training | Price error |
|---:|---|---:|---:|---:|
| 10 | Dense matrix | 20.55 ms | 2.32 s | 0.329% |
| 10 | Five factors | 19.59 ms | 2.22 s | 0.326% |
| 100 | Dense matrix | 72.66 ms | 8.29 s | 0.328% |
| 100 | Five factors | 38.43 ms | 4.19 s | 0.343% |

For 100 assets the median step was **1.89× faster**. A separate **full-rank**
100-asset problem reached **0.212% error in 7.89 s** using the dense matrix.
Each configuration ran once. The geometric payoff admits a reduction to the
mean log price, so these results do not establish performance on arbitrary baskets.

### Cost of evaluating the PDE residual

| Assets | CPU speedup | CUDA speedup | CUDA time, dense → factored | Peak additional CUDA memory |
|---:|---:|---:|---:|---:|
| 10 | 2.4× | 3.1× | 7.35 → 2.40 ms | 126 → 54 MiB |
| 100 | 19.5× | **27.1×** | 72.36 → 2.67 ms | 1,026 → 54 MiB |

This separate test evaluates the residual without backpropagation on 256 CPU
or 2,048 GPU points using two 128-unit hidden layers. Training above uses two
64-unit layers and 1,536 fresh residuals per step, including analytical values
near maturity and at the boundaries. The 100-asset training network has 10,753
parameters. A full step also builds the Jacobian and solves the LM system.

[Archived S10 measurements](archive/legacy/ml_stress_after.json) ·
[Basket model and experiment](archive/scripts/ml_stress.py) ·
[Using the covariance factor](../TUNING_GUIDE.md#correlated-diffusion)

## Time to accuracy

Both main studies pair initial weights and training data on an RTX 2080 in FP64.
**fltorch** uses Forward Laplacian and Levenberg–Marquardt (LM).
**The baseline** uses nested PyTorch autograd and Adam followed by L-BFGS,
with the learning rate and switch time tuned on a separate seed.
Changing both components means these runs measure the complete training methods.

| Application | Median time to 1% with LM | LM hits | Baseline hits | Final error, LM | Final error, baseline |
|---|---:|---:|---:|---:|---:|
| Schrödinger soliton | 0.51 s | 5/5 | 1/5 | 0.00312% | 1.43% |
| Five-asset basket call | 0.75 s | 5/5 | 0/5 | 0.119% | 3.38% |
| Inverse Navier–Stokes, noisy data | 0.26 s | 5/5 | 0/5 | 0.243% | 1.22% |

A hit is the first recorded crossing, which can be temporary. The only baseline
hit came at 4.80 s on the soliton. Final errors are median relative L² errors
on 16,384 unseen points after five seconds, across five test seeds.

![Relative field error over five seconds for the soliton, basket call and flow](results/domains.png)

### What did the networks recover?

- **Quantum mechanics.** At the final simulated time, median wavefunction error
  was 0.00431% with LM and 2.04% with the baseline.
- **Finance.** The median error in option price sensitivity (Delta) was 0.875%
  with LM and 11% with the baseline.
- **Fluid dynamics.** From 512 noisy velocity observations, LM recovered viscosity
  with 4.56% median error versus 71.1% for the baseline. Even the smaller value
  is much larger than the 0.243% velocity error.

[Equations, seed ranges and target crossings](results/domains.md) · [All 48 runs including tuning](results/domains.json)

## Error after three seconds

LM had lower held-out error in **all 12 paired runs**. Each row uses three test
seeds and 8,192 unseen points. The flow problem here uses 256 noise-free velocity
observations, so its scores are separate from the noisy experiment above.

| Problem | LM | Adam → L-BFGS | Baseline error / LM error |
|---|---:|---:|---:|
| Viscous Burgers (1D) | 0.0000462% | 0.023% | 498× |
| Free Schrödinger (1D) | 0.0294% | 37% | 1,258× |
| Poisson (8D) | 0.201% | 3.08% | 15× |
| Inverse Navier–Stokes (2D) | 0.0124% | 1.96% | 157× |

Ratios use unrounded median relative L² errors. They describe accuracy at the
deadline. A 1,258× error ratio does **not** mean training was 1,258× faster.

[Figure](results/matched.png) · [Equations and protocol](results/matched.md) · [All 40 runs including tuning](results/matched.json)

## Quantum mechanics

The archive includes two other questions beyond the short free-particle and soliton tests.

**Can the model follow a moving wave packet?** The harmonic oscillator runs split
the interval from 0 to π into six successive windows, with 60 LM steps per window.
Errors cover all six windows. These are FP64 medians over three seeds from the
[version audit](archive/audit/audit.md#training) at revision `8087727`.

| Harmonic oscillator | LM | Adam → L-BFGS |
|---|---:|---:|
| 1D, CPU | 0.237% in 7.48 s | 82.289% in 7.51 s |
| 2D, GPU | 1.974% in 10.82 s | 96.880% in 10.85 s |

The audit tuned the Adam learning rate and fixed the switch at half the budget.
These runs cover half an oscillation period. They do not establish long-term stability.

**Can the model handle 100 coupled oscillators?** A network shared across
neighbouring pairs estimated the ground state of a ring. Across three seeds,
60 LM steps took a median 2.66 s and gave 3.00% median relative L² error in
the gradient of the log wavefunction. This is a stationary problem.
[Model and training script](archive/scripts/bench_qm_ring.py) · [Raw runs](archive/studies/qm_ring_comparison.json)

## Step timing

To isolate the cost of computing derivatives, the [contraction experiment](../TUNING_GUIDE.md#mlp-contractions)
kept Adam and the sampled points paired and toggled two fltorch optimisations.
These FP32 timings include sampling and the optimiser update on an RTX 2080.

| Operator | Speedup per Adam step across three runs |
|---|---:|
| Full Laplacian | 3.44–3.55× |
| Laplacian over five coordinates | 3.59–3.85× |
| Diffusion with five columns per point | 7.37–7.81× |

Each run used five warmup steps and the median of 15 measured steps.
[Timing script](timing/bench_contractions.py) · [More timing experiments](timing/README.md)

## When Adam wins

On 100D Poisson with fixed training points, LM reached a training loss of
1.33e-12 but had **63.5% test error**, compared with **53.9% for Adam**.
Refreshing points every step changed those errors to **6.73% and 46.5%**.
Both methods used Forward Laplacian in FP32 for five seconds. This was one run
per setting. [Sampling study and limitations](../LIMITATIONS.md#sampling-and-generalisation)

The two main suites use small networks with two hidden layers of 24 units on
one GPU. Three to five seeds give a limited view of variability. The archived
experiments use different protocols and are separate from the 88 runs below.

## Reproduce

```bash
git clone https://github.com/PinnSpace/forward-laplacian-torch
cd forward-laplacian-torch
python -m pip install -e ".[bench]"
python reproduce.py --check      # No training: equations, gradients and saved data
python reproduce.py --suite all  # 88 runs, 6 minutes of training plus overhead
```

It uses an NVIDIA GPU if PyTorch finds one, otherwise the CPU. Choose with `--device cuda` or
`--device cpu`. For the GPU, install the CUDA build of [PyTorch](https://pytorch.org/get-started/locally/) first.

Use `--suite matched` or `--suite domains` to run one of them. Results go to a new folder
in `reproductions/`, with a summary, every run, the hardware, versions, Git revision and
source hashes. The published data is never overwritten. Close other programs first, because
load on the machine changes how many steps fit in the time.

Do not expect identical numbers. On a CPU, the gap can be smaller than in the published GPU
results, because these networks are small and the baseline gains more from cheap steps.

**Before you cite the numbers, rerun from a clean commit.** The published runs used the solver
code in revision `8087727`, but the benchmark scripts were not committed at the time. The
hashes in `matched.json` confirm the solver files and differ from the committed versions of
some scripts. `domains.json` has no source hashes.

## Files

| Path | Contents |
|---|---|
| [results/](results/) | Published results: `.md` to read, `.json` with every run, `.png` figures |
| [bench_matched.py](bench_matched.py) · [report_matched.py](report_matched.py) | Error after 3 seconds: runs, then table and figure |
| [bench_domains.py](bench_domains.py) · [report_domains.py](report_domains.py) | Time to a given error: runs, then tables and figure |
| [shared.py](shared.py) | Exact solutions and helpers used by both |
| [timing/](timing/README.md) | How long single operations take. Not about accuracy |
| [archive/](archive/README.md) | Older studies, including S1–S11 cited in the tuning guide |

Running a `bench_*.py` file in this folder directly **replaces** the published data in
`results/`. Use `reproduce.py` unless that is what you want.
