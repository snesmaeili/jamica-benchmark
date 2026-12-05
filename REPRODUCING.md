# Reproducing the Paper Benchmarks and Figures

This guide describes how to reproduce every campaign, table, and figure in the
`jamica` manuscript from a clean checkout of `snesmaeili/jamica-benchmark`.

> **Repository policy:** This repository holds code, configurations, manifests,
> and Slurm campaign scripts only. **No benchmark results, figures, tables, or
> figure data are committed.** Pass `--results-root` and `--out` to all figure
> and table scripts.

---

## Results Storage Lifecycle

1. **Active runs (`$SCRATCH`):** Slurm jobs write JSONs, `.fif` models, and logs
   to `$SCRATCH` (Alliance `/scratch` purges idle files after ~60 days).
2. **Archival (`/project` + local):** Copy completed campaign outputs off
   `$SCRATCH` to `/project` and local archival storage immediately after
   aggregation and verification.
3. **Publication (Zenodo):** The complete aggregated benchmark outputs and
   figure-data bundle will be archived on Zenodo at publication.

---

## Pinned Software Stack & Release Guarantee

All environments are pinned in
[`benchmark/cc_benchmark/pins.toml`](benchmark/cc_benchmark/pins.toml) and
verified at job start with `check_env.py verify --strict`:

- **`jamica`:** pinned to commit `08205729a8cddd27d8b2d010668cc8ca2bcbc769`
  (`version = "0.3.0"`, `provisional = false`). `jamica v0.4.0` will be tagged
  from this exact commit after paper analysis with zero `jamica/` code changes
  (`git diff 0820572 v0.4.0 -- jamica/` empty; version and changelog only).
- **Competitors:** pinned by exact commit SHA / release (`pyamica`,
  `scott-huberty/amica`, `sccn/pAMICA`, `neuromechanist/pyAMICA`) in
  separate venvs built on the login node via `setup_competitors.sh`,
  `setup_pamica.sh`, and `setup_neuromechanist.sh`.
- **Fortran AMICA 1.7:** pinned by SHA-256 of the compiled binary (`fortran/build.sh`).

### Cluster Split

- **`fir` (CPU):** `--account=rrg-kjerbi_cpu`, exclusive whole-node jobs
  (`192` cores/node, `--exclude=fc30620`), environment sourced from
  `benchmark/cc_benchmark/fir_env.sh`.
- **`tamia` (GPU):** `--account=aip-kjerbi`, `--partition=gpubase_bynode_b1`,
  `--gpus-per-node=h100:4` (`48` CPUs, `12`/GPU), caches in `$SLURM_TMPDIR`,
  `XLA_PYTHON_CLIENT_PREALLOCATE=false`, no `JAX_COMPILATION_CACHE_DIR`,
  environment sourced from `benchmark/cc_benchmark/tamia_env.sh`.

---

## Timing Validity Rules

Every benchmark JSON stamps `timing_valid` (`true` / `false`),
`timing_invalid_reason`, and `is_warmup`:

1. **Real-EEG 48/node CPU runs are quality-only (`timing_valid=false`):**
   `submit_realeeg_cpu_unified.sh`, `submit_{jax,numpy,picard,infomax,fastica}_cpu.sh`,
   and `submit_comparators_ds00450{4,621}.sh` pack 48 4-core fits per node
   (`AMICA_TIMING_VALID=0`, reason `"48 fits per node; 8645355"`). Quality
   aggregators retain MIR, dipolarity, ICLabel, and convergence; `aggregate.py`
   nulls runtime columns on `timing_valid=false` rows in `benchmark_results.csv`.
2. **Valid CPU timings (`timing_valid=true`):** Read CPU wall times **only**
   from:
   - `fixed_workload` (`submit_iter_curve_cpu.sh`, `submit_iter_curve_extra_cpu.sh`
     at 8 fits/node, 1 per NUMA domain, Fortran sequential alone), or
   - `realeeg_cpu_timed` (`submit_realeeg_cpu_timed.sh` at 8 fits/node, 1 per
     NUMA domain, emitting `benchmark_timing_results.csv`), or
   - CPU block sweeps (`sweep/submit_chunk_sweep_cpu*.sh`,
     `sweep/submit_iter_sweep_65k_cpu*.sh`, `sweep/submit_numpy_sweep_optA_cpu.sh`).
3. **Valid GPU timings (`timing_valid=true`):** Run on TamIA 4× H100 whole nodes
   (1 fit per GPU, 12 CPUs/GPU).
4. **Warm-up exclusion:** Every timed script runs an untimed warm-up
   (`AMICA_IS_WARMUP=1`, written under `warmup/`), which all aggregators exclude.

---

## Step 1 — Environment Setup & Datasets

```bash
git clone https://github.com/snesmaeili/jamica-benchmark.git
cd jamica-benchmark

# Local editable install for figure rendering / tests:
pip install -e .

# On clusters (login node, one-time):
cd benchmark/cc_benchmark
cp env.template env.local   # set accounts, dataset paths, and results root
bash setup_competitors.sh
bash setup_pamica.sh
bash setup_neuromechanist.sh

# Download OpenNeuro datasets (~10 GB each; login node):
module load git-annex
bash download_ds004505.sh   # 25 subjects, 120-ch table-tennis EEG
bash download_ds004504.sh   # 29 HC subjects, 19-ch clinical resting EEG
bash download_ds004621.sh   # 42 subjects, 128-ch Nencki-Symfonia resting EEG
```

For MNE sample data (~1.5 GB, used by synthetic benchmarks and smoke tests):

```bash
export MNE_DATASETS_SAMPLE_PATH=/path/to/mne_data
python -c "import mne; print(mne.datasets.sample.data_path())"
```

---

## Step 2 — Campaign Execution

### A. Fortran Parity (`slurm/parity/`)

```bash
# Regenerate 28-cell manifest (27 CPU cells including all 3 Fortran build variants + 1 GPU cell)
python scripts/parity/parity_manifest.py --output manifests/parity_cells.csv

# Submit on fir (CPU) and tamia (GPU)
sbatch slurm/parity/parity_campaign.sbatch
sbatch slurm/parity/parity_gpu.sbatch

# Aggregate and export Fig 2 reference evidence
python scripts/parity/aggregate_manifest.py \
  --manifest manifests/parity_cells.csv --device cpu \
  --input-dir "$RESULTS_ROOT/parity/cells" --output-dir "$RESULTS_ROOT/parity"
python scripts/parity/build_fig2_evidence.py \
  --input-dir "$RESULTS_ROOT/parity/cells" --output-dir "$RESULTS_ROOT/parity/fig2"
```

### B. Real-EEG Quality & Timing (`benchmark/cc_benchmark/`)

```bash
cd benchmark/cc_benchmark

# TamIA GPU: all 3 cohorts (float64 + mixed precision)
sbatch submit_jax_gpu.sh                  # ds004505 (25 subjects, f64)
sbatch submit_jax_gpu_ds004504.sh         # ds004504 (29 subjects, f64)
sbatch submit_jax_gpu_ds004621.sh         # ds004621 (42 subjects, f64)
sbatch submit_jax_gpu_realeeg_mixed.sh    # all 96 recordings, mixed precision

# fir CPU: quality-only unified 48/node batch (timing_valid=false)
sbatch submit_realeeg_cpu_unified.sh

# fir CPU: valid-timing 8/node NUMA-isolated subset (timing_valid=true)
sbatch submit_realeeg_cpu_timed.sh

# Aggregate real-EEG JSONs -> benchmark_results.csv + benchmark_timing_results.csv
python -m amica_python.benchmark.aggregate \
  --results-dir "$AMICA_RESULTS_DIR" --output-dir "$AMICA_RESULTS_DIR"
```

### C. Cross-Implementation Runtime, Memory & Block-Size Sweeps

```bash
cd benchmark/cc_benchmark

# Fixed-workload iteration curves (ds004505 sub-01; ds004504 sub-37 & ds004621 sub-01)
sbatch submit_iter_curve_cpu.sh           # fir (8/node + Fortran alone)
sbatch submit_iter_curve_extra_cpu.sh     # fir
sbatch submit_iter_curve_gpu.sh           # tamia
sbatch submit_iter_curve_extra_gpu.sh     # tamia

# Memory checks (CPU RSS + GPU VRAM)
sbatch submit_mem_recheck.sh              # fir
sbatch submit_mem_gpu.sh                  # tamia

# Block-size & 65k iteration sweeps (25 subjects, T=64 3/node CPU; 4x H100 GPU)
cd sweep
sbatch submit_chunk_sweep_cpu.sh
sbatch submit_chunk_sweep_cpu_fortran.sh
sbatch submit_iter_sweep_65k_cpu.sh
sbatch submit_iter_sweep_65k_cpu_fortran.sh
sbatch submit_numpy_sweep_optA_cpu.sh
sbatch submit_chunk_sweep_gpu.sh
sbatch submit_iter_sweep_65k_gpu.sh
```

### D. MNE-Native Synthetic Ground-Truth Benchmark (`benchmark/mne_synthetic/`)

```bash
cd benchmark/mne_synthetic
mkdir -p logs
sbatch submit_jax_gpu_synthetic.sh        # tamia (5 conditions x 20 seeds)
sbatch submit_picard_synthetic.sh         # fir
sbatch submit_infomax_synthetic.sh        # fir
sbatch submit_fastica_synthetic.sh        # fir
sbatch submit_figure2_topography_20seeds.sh  # tamia (Fig 2C-D shared-init audit)

python aggregate_synthetic.py \
  --results-dir "$SYNTH_RESULTS_DIR" --output-dir "$SYNTH_RESULTS_DIR"
```

### E. Multi-Model Non-Stationarity Protocol (`scripts/multimodel/paper_protocol/`)

```bash
cd scripts/multimodel/paper_protocol
sbatch submit_multimodel_synthetic.sh     # tamia (10-seed synthetic H=1..5)
sbatch submit_multimodel_cohort.sh        # tamia (ds004505 [25], ds004505_ch19 [25], ds004504 [29], ds004621 [42])
```

---

## Step 3 — Generate Paper Figures and Tables

Every rendering script reads from `--results-root` (or `$AMICA_RESULTS_ROOT`) and
writes exclusively to `--out`:

```bash
export AMICA_RESULTS_ROOT=/path/to/downloaded/results
export PAPER_OUT=/path/to/output/figures

python scripts/paper/figures/make_main_figures.py \
  --results-root "$AMICA_RESULTS_ROOT" --out "$PAPER_OUT"

python scripts/paper/figures/make_tab_correctness.py \
  --results-root "$AMICA_RESULTS_ROOT" --out "$PAPER_OUT"
python scripts/paper/figures/make_tab_cross_implementation.py \
  --results-root "$AMICA_RESULTS_ROOT" --out "$PAPER_OUT"
python scripts/paper/figures/make_tab_datasets_configs.py \
  --results-root "$AMICA_RESULTS_ROOT" --out "$PAPER_OUT"
python scripts/paper/figures/make_tab_synthetic_recovery.py \
  --results-root "$AMICA_RESULTS_ROOT" --out "$PAPER_OUT"
python scripts/paper/figures/make_tab_secondary_outcomes.py \
  --results-root "$AMICA_RESULTS_ROOT" --out "$PAPER_OUT"
python scripts/paper/figures/make_tab_stopping_status.py \
  --results-root "$AMICA_RESULTS_ROOT" --out "$PAPER_OUT"
python scripts/paper/figures/make_tab_multimodel_seeds.py \
  --results-root "$AMICA_RESULTS_ROOT" --out "$PAPER_OUT"
python scripts/paper/figures/make_tab_multimodel_summary.py \
  --results-root "$AMICA_RESULTS_ROOT" --out "$PAPER_OUT"
python scripts/paper/figures/emit_table_mir.py \
  --results-root "$AMICA_RESULTS_ROOT" --out "$PAPER_OUT"
python scripts/paper/figures/compute_estimates.py \
  --results-root "$AMICA_RESULTS_ROOT" --out "$PAPER_OUT"
```

See [`scripts/paper/figures/README.md`](scripts/paper/figures/README.md) for the
expected directory layout under `--results-root`.
