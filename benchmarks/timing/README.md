# Timing single operations

These scripts show what one fltorch feature costs or saves. They print to the terminal and
save nothing. Install with `python -m pip install -e ".[dev,bench]"` and run from the
repository root.

| Question | Command | Needs CUDA |
|---|---|---|
| How fast are the automatic derivative shortcuts? | `python benchmarks/timing/bench_paths.py` | No |
| How much do MLP contractions save? | `python benchmarks/timing/bench_contractions.py` | No |
| What do unknown PDE coefficients cost? | `python benchmarks/timing/bench_coefficients.py` | No |
| Does CUDA graph capture pay off? | `python benchmarks/timing/bench_cuda.py` | Yes |
| Fused kernels, graph replay or both? | `python benchmarks/timing/bench_fused.py` | Yes |
| Should matrix-free LM group its chunks? | `python benchmarks/timing/bench_chunked_cg.py` | Yes |

The [tuning guide](../../TUNING_GUIDE.md#benchmark-your-setup) has measured numbers and advice.
See the [benchmark overview](../README.md) for accuracy.
