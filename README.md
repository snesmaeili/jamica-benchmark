# `jamica-benchmark`

Reproducible benchmark campaign, Fortran AMICA 1.7 parity suite, and paper figure/table producers for [`jamica`](https://github.com/snesmaeili/jamica) (JAX/NumPy AMICA for EEG independent component analysis).

This repository holds **code, configurations, manifests, and environment pins only** — zero benchmark results, generated figures, or generated tables are tracked in git.

---

## Software Pin & Release Policy

- **Single source of truth:** [`benchmark/cc_benchmark/pins.toml`](benchmark/cc_benchmark/pins.toml) pins every AMICA implementation and scientific dependency (`jax`, `jaxlib`, `numpy`, `scipy`, `mne`, `mne-bids`, `nibabel`, `python-picard`, `scikit-learn`, `mne-icalabel`, `onnxruntime`).
- **Pinned `jamica` commit:** `08205729a8cddd27d8b2d010668cc8ca2bcbc769` (`0820572`, `version = "0.3.0"`, `provisional = false`).
- **Release equivalence guarantee:** **Every run records `jamica 0.3.0` plus commit `0820572`; at release, `git diff 0820572 v0.4.0 -- jamica/` must be empty.**
- Every Slurm job enforces `python benchmark/cc_benchmark/check_env.py verify --venv fir --strict` before running.

---

## Results Storage Lifecycle

Benchmark outputs live **outside** this repository and are never committed:

1. **Active cluster runs:** written to `/scratch/$USER/...` on `fir` (CPU) or `/project/aip-kjerbi/$USER/...` / `$SLURM_TMPDIR` on `tamia` (GPU).
2. **Archival & backup:** copied from `/scratch` to `/project` and to local storage promptly — Alliance `/scratch` is purged after ~60 days of inactivity.
3. **Publication:** complete aggregated results and per-fit archives are deposited to Zenodo at publication.

Every figure and table producer under `scripts/paper/figures/` accepts `--results-root` (default from `$JAMICA_BENCH_RESULTS`) and `--out` (default `$JAMICA_BENCH_OUT` or `<results-root>/paper_assets`), both outside the repository.

---

## Timing Validity Policy

Packed multi-fit CPU nodes exhibit cross-slot memory-bandwidth interference, whereas whole-node TamIA GPU jobs isolate one H100 + 12 CPUs per worker. Therefore:

- **CPU speed comparisons** are taken **only** from `fixed_workload` (`itercurve` / `itercurve_extra`: `submit_iter_curve_cpu.sh`, `submit_iter_curve_extra_cpu.sh`, 8/node NUMA-isolated for Python/MNE and Fortran sequentially alone).
- **Real-EEG CPU times** are taken **only** from `realeeg_cpu_timed` (`submit_realeeg_cpu_timed.sh`, 8/node NUMA-isolated, `timing_valid=true`). Packed 48/node real-EEG CPU quality runs (`submit_realeeg_cpu_unified.sh`) stamp `timing_valid=false` and their timing columns are nulled in quality aggregates.
- **GPU times from `tamia`** (whole-node 4× H100 SXM 80 GB, `aip-kjerbi`, `gpubase_bynode_b1`, 1 GPU + 12 CPUs per run, caches in `$SLURM_TMPDIR`, `XLA_PYTHON_CLIENT_PREALLOCATE=false`) are valid.

---

## Repository Layout

```text
amica_python/          Benchmark harness (runner, metrics, dipolarity, comparators, viz)
benchmark/
  cc_benchmark/        Cluster envs, pins.toml, locks, packed runner, Slurm scripts, block-size sweeps
  comparator/          Cross-implementation runners (jamica, amica-python, pyamica, pAMICA, Fortran, MNE)
  mne_synthetic/       Synthetic EEG known-topography & 20-seed recovery benchmark
conf/                  Dataset paths and YAML registry
docs/                  Campaign & Fortran build guides
fortran/               Patched Fortran AMICA 1.7 source & build script
manifests/             Fortran parity cell manifest (parity_cells.csv)
scripts/
  multimodel/          Multi-model synthetic & 4-montage real-EEG protocol
  paper/figures/       Paper figure & LaTeX table producers (--results-root / --out)
  parity/              Fortran AMICA 1.7 parity runner & aggregator
  performance/         MNE-sample full-batch vs blocked agreement check
  validation/          Provenance helpers
slurm/                 Parity Slurm scripts & cluster templates
tests/                 Unit & contract test suite
```

---

## Cluster Execution Targets

| Cluster | Allocation / Partition | Discipline |
|---|---|---|
| **`fir` (CPU)** | `--account=rrg-kjerbi_cpu`, `--exclude=fc30620` | Exclusive 192-core EPYC 9655 nodes (`packed_node_runner.py`), venv `.venv_fir_cuda129_0820572` |
| **`tamia` (GPU)** | `--account=aip-kjerbi`, `--partition=gpubase_bynode_b1` | Whole-node 4× H100 SXM 80 GB (1 GPU + 12 CPUs/run, 3 h wall cap), caches in `$SLURM_TMPDIR`, `XLA_PYTHON_CLIENT_PREALLOCATE=false`, no `JAX_COMPILATION_CACHE_DIR`, venv `.venv_tamia_0820572` |

See [`REPRODUCING.md`](REPRODUCING.md) for the step-by-step campaign runbook and [`BENCHMARKING.md`](BENCHMARKING.md) for study protocols.
