# Cross-Implementation AMICA Benchmarking

This guide explains how to run the cross-implementation AMICA benchmarks locally
or on Slurm (`fir` CPU and `tamia` GPU).

## Implementations Compared

All implementations fit the **same** PCA-projected `float64` array for the same
iteration budget in one campaign:

- **`jamica`** (JAX GPU / JAX CPU / NumPy CPU, full-batch, blocked, and mixed precision)
- **`pyamica`** (PyTorch)
- **`scott-huberty/amica`** (PyTorch)
- **`sccn/pAMICA`** (PyTorch)
- **`neuromechanist/pyAMICA`** (optional snapshot)
- **Fortran AMICA 1.7** (pinned binary built via `fortran/build.sh`)
- **MNE ICA comparators** (`picard`, `infomax`, `fastica`) via `run_mne_ica.py`

`pyamica` and Fortran AMICA use fixed initialization (`seed_respected: false`).
Every JSON records `effective_config`, `provenance`, `timing_valid`,
`timing_invalid_reason`, and `is_warmup`.

---

## Pinned Environments

Do **not** install unpinned packages with floating upstream URLs. All packages
are pinned in [`benchmark/cc_benchmark/pins.toml`](benchmark/cc_benchmark/pins.toml):

- `jamica` is pinned to `08205729a8cddd27d8b2d010668cc8ca2bcbc769`
  (`version = "0.3.0"`, `provisional = false`). `jamica v0.4.0` will be tagged
  from this commit after paper analysis with zero `jamica/` code changes
  (`git diff 0820572 v0.4.0 -- jamica/` empty).
- Build the isolated competitor venvs on a login node (one-time):

```bash
cd benchmark/cc_benchmark
bash setup_competitors.sh      # .venv_competitors: pyamica + scott-huberty (py3.11)
bash setup_pamica.sh           # .venv_pamica:      sccn/pAMICA             (py3.12)
bash setup_neuromechanist.sh   # .venv_neuromechanist (optional)
```

Every Slurm job validates its active venv with `check_env.py verify --strict`
before running any fit.

---

## Datasets

| Accession | Description | Used for |
|---|---|---|
| `mne_sample` | MNE sample EEG (~1.5 GB, auto-downloaded) | Local runs & smoke checks |
| `ds004505` | Table tennis, 25 subjects, 120 ch | Primary real-EEG, sweeps, iter curves |
| `ds004504` | Clinical eyes-closed rest, 29 HC, 19 ch | Multi-dataset replication & extra iter curves |
| `ds004621` | Nencki-Symfonia rest, 42 subjects, 128 ch | Multi-dataset replication & extra iter curves |

Download OpenNeuro datasets on a login node (`module load git-annex`):

```bash
cd benchmark/cc_benchmark
cp env.template env.local
bash download_ds004505.sh
bash download_ds004504.sh
bash download_ds004621.sh
```

---

## Local Runs

```bash
cd benchmark/local_bench
export AMICA_PYTHON_VENV=/path/to/jamica/.venv/bin/python
export COMPETITORS_VENV=/path/to/amica-venvs/comp/bin/python
export MNE_DATASETS_SAMPLE_PATH=/path/to/mne_data

bash run_seed_comparison.sh      # 5 seeds x 100 iterations
bash run_iter_curve.sh           # 4 iteration caps, 1 seed
```

Keep the machine idle during local timing campaigns and compare ratios within a
single back-to-back invocation rather than absolute times across separate runs.
See [`benchmark/local_bench/README.md`](benchmark/local_bench/README.md).

---

## Cluster Runs (Slurm)

### `fir` CPU (`--account=rrg-kjerbi_cpu`, `--exclude=fc30620`)

```bash
cd benchmark/cc_benchmark
cp env.template env.local

# Fixed-workload iteration curves (8/node 1-per-NUMA; Fortran sequential alone; timing_valid=true)
sbatch submit_iter_curve_cpu.sh
sbatch submit_iter_curve_extra_cpu.sh

# CPU peak memory (full-batch vs blocked)
sbatch submit_mem_recheck.sh

# CPU block-size & 65k iteration sweeps (T=64 3/node; Fortran 24/node 1/CCD)
cd sweep
sbatch submit_chunk_sweep_cpu.sh
sbatch submit_chunk_sweep_cpu_fortran.sh
sbatch submit_iter_sweep_65k_cpu.sh
sbatch submit_iter_sweep_65k_cpu_fortran.sh
sbatch submit_numpy_sweep_optA_cpu.sh
```

### `tamia` GPU (`--account=aip-kjerbi`, `gpubase_bynode_b1`, 4× H100)

All GPU jobs source `tamia_env.sh` (`$SLURM_TMPDIR` caches,
`XLA_PYTHON_CLIENT_PREALLOCATE=false`, no `JAX_COMPILATION_CACHE_DIR`):

```bash
cd benchmark/cc_benchmark
sbatch submit_iter_curve_gpu.sh
sbatch submit_iter_curve_extra_gpu.sh
sbatch submit_mem_gpu.sh

cd sweep
sbatch submit_chunk_sweep_gpu.sh
sbatch submit_iter_sweep_65k_gpu.sh
```

### Timing Validity & Results Storage

- All timing scripts run an untimed warm-up (`AMICA_IS_WARMUP=1`, `warmup/`)
  before timed fits; aggregators strictly exclude warm-up files and
  `timing_valid=false` rows.
- Results are written to `$SCRATCH` (purged after ~60 days idle), copied to
  `/project` + local storage after completion, and archived on Zenodo at
  publication. No result files are committed to this repository.

---

## Aggregation & Plotting

```bash
python benchmark/comparator/plot_iter_curve.py \
  --panel "Local CPU=$RESULTS_ROOT/comparator/itercurve_local_cpu" \
  --panel "Cluster CPU=$RESULTS_ROOT/comparator/cluster/cpu/itercurve_cpu" \
  --ncols 2 --ybreak "Cluster GPU=250,3" \
  --out "$PAPER_OUT/fig_iter_curve.pdf"

python scripts/paper/figures/make_tab_cross_implementation.py \
  --results-root "$RESULTS_ROOT" --out "$PAPER_OUT"
```

Per-iteration cost is estimated by OLS over actual iterations run (excluding
warm-ups and invalid timings).
