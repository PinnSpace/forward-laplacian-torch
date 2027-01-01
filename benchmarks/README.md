# Benchmarks

These benchmarks compare two complete ways to train a physics-informed neural network (PINN).

| | Derivatives | Optimiser |
|---|---|---|
| **fltorch** | Forward Laplacian | Levenberg–Marquardt (LM), default settings |
| **Baseline** | Nested PyTorch autograd | Adam, then L-BFGS, tuned on a separate seed |

Both start from the same weights and the same training points. The score is the relative
L² error against a known solution, on points that were never used for training.

## Results

### How much error is left after 3 seconds?

Four problems, three seeds. LM had the lower error in all 12 paired runs.

![Error after three seconds on four problems](results/matched.png)

[Table, equations and protocol](results/matched.md) · [All 40 runs](results/matched.json)

### How long does it take to reach a given error?

Three problems, five seeds, 5 seconds each. LM reached 1% error within 0.8 seconds in all
15 runs. The baseline reached it in 1 of 15.

![Error over training time on three problems](results/domains.png)

[Tables, equations and protocol](results/domains.md) · [All 48 runs](results/domains.json)

## What the results do and do not show

- They show accuracy for a fixed, short training time on small networks (two hidden layers
  of 24 units), smooth or low-dimensional problems and one GPU (RTX 2080, FP64).
- The derivatives **and** the optimiser differ, so the results do not say how much each contributes.
- A lower error after a fixed time is not a speedup factor. Use the time-to-error tables for speed.
- Three or five seeds show the spread. They are not a test of statistical significance.
- LM can also lose. See [a 100-dimensional case where Adam wins](../LIMITATIONS.md#sampling-and-generalisation).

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
