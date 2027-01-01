# Archived experiments

These measurements span different revisions, hardware loads and protocols.
See the [current comparison suites](../README.md) for new runs.
The version audit compares historical code with revision `8087727`.
Its [report generator](scripts/report_audit.py) reads the archived audit files.
The scripts are in [scripts/](scripts/) and write into the corresponding archive folders. Use a separate checkout for reruns.

| Study | Source | Saved results |
|---|---|---|
| 4D Helmholtz and 1D/2D harmonic oscillators | [bench_audit.py](scripts/bench_audit.py) · [Helmholtz](../../examples/helmholtz_4d.py) · [Oscillators](../../examples/schrodinger_oscillator.py) | [Report and reproduction steps](audit/audit.md#reproduce) · [Adam → L-BFGS](audit/audit_hybrid.json) · [Adam alone](audit/audit_autograd.json) |
| Inverse Navier–Stokes with noise and an identifiability control | [bench_inverse_ns.py](scripts/bench_inverse_ns.py) | [256 observations](studies/inverse_ns.json) · [2,048 observations](studies/inverse_ns_dense.json) |
| Oscillator ring (S9) | [bench_qm_ring.py](scripts/bench_qm_ring.py) then [bench_qm_adam.py](scripts/bench_qm_adam.py) | [LM](studies/qm_ring_comparison.json) · [Adam](studies/qm_adam.json) |
| Matched-time solver experiments | [bench_solvers.py](scripts/bench_solvers.py) | [Solver results](studies/solver_comparison.json) |
| Stress tests S1–S11 | [ml_stress.py](scripts/ml_stress.py) | [Summary](legacy/historical.md#stress-tests) · [Before](legacy/ml_stress_baseline.json) · [After](legacy/ml_stress_after.json) |
| Original derivative, linear solve and convergence benchmarks | [bench.py](scripts/bench.py) | [Tables](legacy/tables.md) · [Historical README](legacy/historical.md) |

## Run individual studies

```bash
python benchmarks/archive/scripts/bench_inverse_ns.py
python benchmarks/archive/scripts/bench_inverse_ns.py --dense
python benchmarks/archive/scripts/bench_qm_ring.py
python benchmarks/archive/scripts/bench_qm_adam.py
python benchmarks/archive/scripts/bench_solvers.py
python benchmarks/archive/scripts/ml_stress.py --cases S9 S11
```

The ring Adam script reads the training times saved by the preceding ring LM run.
The stress command prints its measurements without replacing the archived runs.
