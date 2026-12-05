# Benchmark & Validation Suites

This directory contains the benchmark runners, Slurm submission scripts, and
synthetic/cross-implementation validation harnesses for the `jamica` manuscript.
No benchmark results or figures are stored in this repository.

| Subdirectory | Purpose |
|---|---|
| `cc_benchmark/` | Slurm jobs, environment guards, `pins.toml`, lockfiles, and runners for real-EEG (`ds004505`, `ds004504`, `ds004621`), cross-implementation curves, memory checks, interference checks, and block-size sweeps (`fir` CPU & `tamia` GPU). |
| `mne_synthetic/` | MNE-native synthetic ground-truth benchmark (Gaussian-copula non-Gaussian cortical sources, 5 conditions × 20 seeds) and Figure 2C-D shared-init audit. |
| `comparator/` | Cross-implementation AMICA runners (`jamica`, `pyamica`, `scott-huberty/amica`, `pAMICA`, `neuromechanist/pyAMICA`, Fortran AMICA 1.7, MNE ICA), aggregators, and audits. |
| `local_bench/` | Laptop/workstation back-to-back seed and iteration-curve scripts. |
| `zenodo_figures/` | Standalone figure-rendering helpers (consuming external `--results-root` / CSV paths). |

## Notes

- Reusable metric and aggregation libraries live in
  [`amica_python/benchmark/`](../amica_python/benchmark/).
- All results are written outside the repository (`$SCRATCH` during cluster runs,
  archived to `/project` + local storage on completion, and published on Zenodo
  with the manuscript).
- See [`../REPRODUCING.md`](../REPRODUCING.md) and
  [`../BENCHMARKING.md`](../BENCHMARKING.md) for end-to-end instructions.
