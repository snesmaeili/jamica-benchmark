# `benchmark/cc_benchmark` — Cluster Benchmark Campaign

Slurm submission scripts, environment guards, and lockfiles for the real-EEG,
cross-implementation, memory, and block-size benchmark campaigns.

## Cluster Split & Environment Setup

- **`fir` (CPU):** `--account=rrg-kjerbi_cpu`, `--exclude=fc30620`, whole-node
  exclusive (`192` cores), sources `fir_env.sh`.
- **`tamia` (GPU):** `--account=aip-kjerbi`, `--partition=gpubase_bynode_b1`,
  `--gpus-per-node=h100:4` (`48` CPUs), caches in `$SLURM_TMPDIR`,
  `XLA_PYTHON_CLIENT_PREALLOCATE=false`, no `JAX_COMPILATION_CACHE_DIR`,
  sources `tamia_env.sh`.
- **Pin & release guarantee:** `pins.toml` pins `jamica` to
  `08205729a8cddd27d8b2d010668cc8ca2bcbc769` (`version = "0.3.0"`,
  `provisional = false`). `jamica v0.4.0` will be tagged from this commit with
  zero `jamica/` code changes (`git diff 0820572 v0.4.0 -- jamica/` empty).

One-time setup on a login node:

```bash
cp env.template env.local     # configure accounts, dataset roots, results dir
bash setup_competitors.sh     # pyamica + scott-huberty/amica (py3.11)
bash setup_pamica.sh          # sccn/pAMICA (py3.12)
bash setup_neuromechanist.sh  # optional snapshot
```

## Real-EEG Scripts

### TamIA GPU (`timing_valid=true`)

```bash
sbatch submit_jax_gpu.sh                  # ds004505 (25 subjects, f64)
sbatch submit_jax_gpu_ds004504.sh         # ds004504 (29 subjects, f64)
sbatch submit_jax_gpu_ds004621.sh         # ds004621 (42 subjects, f64)
sbatch submit_jax_gpu_realeeg_mixed.sh    # all 96 recordings, mixed precision
```

### `fir` CPU — Quality-Only (`timing_valid=false`) vs Timed (`timing_valid=true`)

- **Quality-only (48 fits/node, `AMICA_TIMING_VALID=0`, reason `"48 fits per node; 8645355"`):**
  `submit_realeeg_cpu_unified.sh` (preferred unified batch across all 3 cohorts),
  or per-method scripts `submit_{jax,numpy,picard,infomax,fastica}_cpu.sh`,
  `submit_comparators_ds004504.sh`, `submit_comparators_ds004621.sh`.
  `amica_python.benchmark.aggregate` retains quality metrics and nulls runtime
  columns on `timing_valid=false` rows in `benchmark_results.csv`.
- **Valid real-EEG CPU timing (8 fits/node, 1 per NUMA domain, `AMICA_TIMING_VALID=1`):**
  `submit_realeeg_cpu_timed.sh` (5 representative recordings × 6 methods,
  aggregated into `benchmark_timing_results.csv`).

## Cross-Implementation Timing, Memory & Sweeps (`timing_valid=true`)

```bash
# Iteration curves (fir 8/node + Fortran alone; tamia 4x H100)
sbatch submit_iter_curve_cpu.sh
sbatch submit_iter_curve_extra_cpu.sh
sbatch submit_iter_curve_gpu.sh
sbatch submit_iter_curve_extra_gpu.sh

# Memory checks (CPU RSS + GPU VRAM)
sbatch submit_mem_recheck.sh              # fir
sbatch submit_mem_gpu.sh                  # tamia

# Interference verification checks
sbatch submit_interference_check_cpu.sh
sbatch submit_interference_check_cpu_layouts.sh
sbatch submit_interference_check_cpu_numa8.sh
sbatch submit_interference_check_cpu_4c48.sh
sbatch submit_interference_check_gpu.sh

# Block-size & 65k iteration sweeps
cd sweep
sbatch submit_chunk_sweep_cpu.sh
sbatch submit_chunk_sweep_cpu_fortran.sh
sbatch submit_iter_sweep_65k_cpu.sh
sbatch submit_iter_sweep_65k_cpu_fortran.sh
sbatch submit_numpy_sweep_optA_cpu.sh
sbatch submit_chunk_sweep_gpu.sh
sbatch submit_iter_sweep_65k_gpu.sh
```

## Results Storage & Aggregation

Outputs write to `$SCRATCH` (purged after ~60 days idle), should be copied to
`/project` + local storage on completion, and will be archived on Zenodo at
publication. No result files are committed to this repository.

```bash
python -m amica_python.benchmark.aggregate \
  --results-dir "$AMICA_RESULTS_DIR" --output-dir "$AMICA_RESULTS_DIR"
```

## Local Smoke Run (No Slurm)

```bash
AMICA_COMPUTE_DIPOLES=0 \
  python -m amica_python.benchmark.runner \
    --dataset mne --subject 1 \
    --backend jax --device cpu --n-iter 100 \
    --output-dir /tmp/jamica_smoke_out
```
