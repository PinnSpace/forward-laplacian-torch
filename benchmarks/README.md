# PINN benchmarks

Start with the [main comparison](../README.md#benchmarks) for the results or
the [tuning guide](../TUNING_GUIDE.md#where-to-start) before adapting a test to your own PDE.
Run commands from the repository root. Each script below links to its source.

## Independent reproduction

Use Python 3.10 or newer in a fresh environment. Install PyTorch for your hardware
and the benchmark extras from the repository root.

```bash
python -m pip install -e ".[dev,bench]"
python reproduce.py --check
python reproduce.py
```

[reproduce.py](../reproduce.py) runs the existing training scripts and validators.
It writes raw runs and Markdown summaries to a new UTC directory under
`reproductions/`. The JSON includes software and hardware details, startup load,
precision, Git revision when available, dirty status and source file hashes.
An interrupted run can leave partial JSON. Only a completed suite produces a report.

| Command | Scope | Training budget before overhead |
|---|---|---:|
| `python reproduce.py --check` | CPU reference PDE residuals, initial loss and parameter gradients, archived row and seed checks | No training |
| `python reproduce.py` | Four tasks, three test seeds, four validation configurations per task | 40 × 3 s |
| `python reproduce.py --suite domains` | Three applications, five test seeds, six validation configurations per task | 48 × 5 s |
| `python reproduce.py --suite all` | Both training suites, sequentially | 360 s |

Use an idle NVIDIA CUDA GPU for timing. Different clocks, loads and software
versions change the number of updates completed. Check actual times, test errors
and seed ranges in the raw runs before drawing conclusions. A CPU check cannot
confirm a GPU speed claim. See [known failure cases](../LIMITATIONS.md).

## Find the experiment behind a result

| Problem | Training code | Results |
|---|---|---|
| Time to accuracy on a Schrödinger soliton, a five-asset basket call and noisy inverse Navier–Stokes | [bench_domains.py](bench_domains.py) · [report_domains.py](report_domains.py) | [Protocol and tables](results/domains.md) · [All runs](results/domains.json) · [Curves](results/domains.png) |
| Viscous Burgers, free Schrödinger, 8D Poisson, inverse Navier–Stokes | [bench_matched.py](bench_matched.py) | [Protocol](results/matched.md) · [40 runs](results/matched.json) · [Figure](results/matched.png) |

## Time to accuracy

Use `python reproduce.py --suite domains` for the [five-seed application study](results/domains.md).
Use `python reproduce.py --suite all` for both comparisons.

## Updating reference data

Only for replacing the published data, run `python benchmarks/bench_matched.py`
then [report_matched.py](report_matched.py) or `python benchmarks/bench_domains.py`
then [report_domains.py](report_domains.py). The matched report updates the main README.
Keep the training script, raw data, figure and methodology together.

[Archived comparisons and stress tests](archive/README.md) include older releases,
the oscillator ring, noisy inverse flow and the original S1–S11 suite.

## Profile individual operations

These timings isolate specific costs. Use the training experiments above for solution accuracy.

| Operation | Script | Run from repository root |
|---|---|---|
| CUDA graph capture | [bench_cuda.py](bench_cuda.py) | `python benchmarks/bench_cuda.py` |
| CUDA fusion and replay | [bench_fused.py](bench_fused.py) | `python benchmarks/bench_fused.py` |
| MLP contractions | [bench_contractions.py](bench_contractions.py) | `python -m benchmarks.bench_contractions` |
| Derivative paths | [bench_paths.py](bench_paths.py) | `python -m benchmarks.bench_paths` |
| Unknown coefficients | [bench_coefficients.py](bench_coefficients.py) | `python -m benchmarks.bench_coefficients` |
| Matrix-free LM | [bench_chunked_cg.py](bench_chunked_cg.py) | `python -m benchmarks.bench_chunked_cg` |
