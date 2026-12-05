# Evidence Campaign for the `jamica` Manuscript

This repository holds validation code, campaign manifests, and Slurm submission
scripts for the `jamica` manuscript, separate from the installable `jamica`
package (`snesmaeili/jamica`). Heavy fits must run through Slurm
(`fir_env.sh` on `fir` CPU or `tamia_env.sh` on `tamia` GPU, both gated by
`check_env.py verify --strict`), never on login nodes.

## Software Pin & Results Lifecycle

- **Pinned `jamica`:** `08205729a8cddd27d8b2d010668cc8ca2bcbc769`
  (`version = "0.3.0"`, `provisional = false`) in
  `benchmark/cc_benchmark/pins.toml`. `jamica v0.4.0` will be tagged from this
  commit after paper analysis with zero `jamica/` code changes
  (`git diff 0820572 v0.4.0 -- jamica/` empty).
- **No results in Git:** Campaign outputs live on `$SCRATCH` during runs
  (purged after ~60 days idle), are copied to `/project` + local storage on
  completion, and will be deposited on Zenodo at publication.

## Fortran Parity (`slurm/parity/`)

Generate the prespecified 28-cell parity manifest (`manifests/parity_cells.csv`:
27 CPU cells at indices `1..27`, plus 1 GPU-vs-Fortran cell at index `28`):

```bash
python scripts/parity/parity_manifest.py --output manifests/parity_cells.csv
```

Submit the CPU parity array on `fir` (`--account=rrg-kjerbi_cpu`,
`--exclude=fc30620`, `max_threads=1`, BLAS threads `1`, `do_opt_block 0`,
`dble_data 1`, verified `AMICA17_SHA_EXPECTED`) and the GPU parity job on
`tamia` (`--account=aip-kjerbi`, `gpubase_bynode_b1`):

```bash
sbatch slurm/parity/parity_campaign.sbatch
sbatch slurm/parity/parity_gpu.sbatch
```

Aggregate completed cells and build Fig 2 / Table S8 evidence:

```bash
python scripts/parity/aggregate_manifest.py \
  --manifest manifests/parity_cells.csv --device cpu \
  --input-dir "$RESULTS_ROOT/parity/cells" --output-dir "$RESULTS_ROOT/parity"

python scripts/parity/build_fig2_evidence.py \
  --input-dir "$RESULTS_ROOT/parity/cells" --output-dir "$RESULTS_ROOT/parity/fig2"
```

The 28-cell manifest covers:

- **12 single-model deterministic synthetic cells** (`category=single_model`;
  `K in {1, 3, 5}` × `{Newton, natgrad}` × `{no-reject, reject}`, with
  `single_K3_newton_no-reject` at **2,000 iterations** matching the paper)
- **6 symmetric multi-model cells** (`category=symmetric_single_model_check`;
  `M in {2, 3}` × 3 seeds under `fix_init=1`, reported separately from single-model
  cells; no true multi-model parity claim is made until `jamica` supports
  per-model initialization)
- **1 independent-ZCA sphering + rectangular PCA synthetic cell**
  (`category=single_model`; `8 ch -> pcakeep=4`)
- **5 free-init single-model synthetic cells** (`category=free_init`;
  `seeds 0..4`)
- **1 real-EEG rectangular PCA cell** (`category=single_model`;
  `ds004505 sub-01`, **64 PCs and 100 iterations**, independent ZCA sphering)
- **2 additional Fortran build-variant cells** (`seeding_only` and
  `seeding_reduction_guards`, alongside the default `all_four_changes` variant
  across cells `1..25`, covering all 3 Fortran build variants in the paper)
- **1 GPU-vs-Fortran cell** (`category=gpu`; `slurm/parity/parity_gpu.sbatch`,
  task index `28`, on TamIA H100)

## Real-EEG Timing Policy

- **Quality-only 48/node CPU runs** (`submit_realeeg_cpu_unified.sh`,
  `submit_{jax,numpy,picard,infomax,fastica}_cpu.sh`,
  `submit_comparators_ds00450{4,621}.sh`) record `timing_valid=false`
  (`"48 fits per node; 8645355"`); runtime columns are nulled in
  `benchmark_results.csv`.
- **Valid CPU timings** (`timing_valid=true`) come strictly from
  `fixed_workload` (`submit_iter_curve_cpu.sh`, `submit_iter_curve_extra_cpu.sh`),
  `realeeg_cpu_timed` (`submit_realeeg_cpu_timed.sh` →
  `benchmark_timing_results.csv`), and the CPU sweeps (`sweep/`).
- **Valid GPU timings** (`timing_valid=true`) run on TamIA 4× H100 whole nodes.

## Multi-Model AMICA (`scripts/multimodel/paper_protocol/`)

- **10-seed synthetic multi-model control:**
  `submit_multimodel_synthetic.sh` (TamIA 4× H100, decoupled `--data-seed` /
  `--fit-seed`, aggregated with `run_synthetic_multimodel.py --aggregate-dir`).
- **Real-EEG cohort sweep:**
  `submit_multimodel_cohort.sh` (TamIA 4× H100 packed; `ds004505` 25 subjects,
  `ds004505_ch19` 19-channel montage all 25 subjects, `ds004504` 29 subjects,
  `ds004621` 42 subjects).

## Provenance

Every job embeds software, hardware, Slurm, input-data SHA-256, Fortran binary
SHA-256, and `jamica` package provenance (`scripts/validation/provenance.py` and
`amica_python/benchmark/provenance.py`). Capture a standalone node record with:

```bash
python scripts/validation/provenance.py --output "$RESULTS_ROOT/node_provenance.json"
```
