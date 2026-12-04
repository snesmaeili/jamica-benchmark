# Evidence Campaign for the `jamica` Manuscript

This repository separates validation code, campaign manifests, and result
records from the installable `jamica` package (`snesmaeili/jamica`). Real-data
and cluster validation jobs must run through Slurm (`fir_env.sh` + `check_env.py
verify --venv fir`); do not execute heavy fits on login nodes.

## Fortran Parity

Generate the prespecified 26-cell parity manifest (25 CPU cells at indices
`1..25`, plus 1 GPU-vs-Fortran cell at index `26`):

```bash
python scripts/parity/parity_manifest.py --output manifests/parity_cells.csv
```

Submit the CPU parity array (each task runs one cell with `max_threads=1`, BLAS
threads pinned to `1`, `do_opt_block 0`, `dble_data 1`, and verified
`AMICA17_SHA_EXPECTED`):

```bash
sbatch slurm/parity/parity_campaign.sbatch
```

Aggregate the completed CPU cells (exits non-zero on missing or failed cells and
records verified `jamica` + Fortran binary provenance in `parity_summary.json`):

```bash
python scripts/parity/aggregate_manifest.py \
  --manifest manifests/parity_cells.csv --device cpu \
  --input-dir results/parity/cells --output-dir results/parity
```

Export the validated Fig 2 / Table S8 evidence JSON and aligned density CSV:

```bash
python scripts/parity/build_fig2_evidence.py \
  --input-dir results/parity/cells --output-dir results/parity/fig2
```

The manifest covers:
- 12 single-model deterministic synthetic cells (`category=single_model`; `K in {1, 3, 5}` × `{Newton, natgrad}` × `{no-reject, reject}`)
- 6 symmetric multi-model cells (`category=symmetric_single_model_check`; `M in {2, 3}` × 3 seeds under `fix_init=1` where EM symmetry collapses all `M` models to identical copies). `aggregate_manifest.py` reports these separately (`symmetric_single_model_check_cells=6`, `true_multimodel_parity_cells=0`). **No multi-model parity claim is made until `jamica` supports per-model initialization (`docs/backlog/parity.md:8`).**
- 1 independent-ZCA sphering + rectangular PCA synthetic cell (`category=single_model`; `8 ch -> pcakeep=4`)
- 5 free-init single-model synthetic cells (`category=free_init`; `seeds 0..4`, reporting median/min/max spread)
- 1 real-EEG rectangular PCA cell (`category=single_model`; `ds004505 sub-01`, `pcakeep=32 < n_channels`, independent ZCA sphering)
- 1 GPU-vs-Fortran cell (`category=gpu`; `slurm/parity/parity_gpu.sbatch`, task index 26)

Passing cells support claims only for those explicit configurations; manuscript tables report measured numerical metrics rather than pass counts (see `docs/FORTRAN_VALIDATION_GUIDE.md` §5 for gate calibration disclosure).

## Held-out MIR

Each subject uses five contiguous test blocks. Five-second guard regions around
the test block are removed from training. Filtering and resampling are fixed
recording-level operations; centring, whitening, PCA, ICA, and density parameters
are learned from training samples only. All methods use the same explicit test
samples at 50, 100, and 200 histogram bins.

After all 96 subject records complete:

```bash
python scripts/heldout/aggregate_heldout.py \
  --input-dir results/heldout/subjects --output-dir results/heldout
```

The command refuses incomplete cohorts and verifies that method-level sample
hashes agree within every fold.

## Provenance

Every parity and held-out job embeds machine-readable software, hardware, Slurm,
input-data SHA-256, Fortran binary SHA-256, and `jamica` package provenance
(`scripts/validation/provenance.py` and `amica_python/benchmark/provenance.py`).
A standalone node provenance record can be captured with:

```bash
python scripts/validation/provenance.py --output results/node_provenance.json
```
