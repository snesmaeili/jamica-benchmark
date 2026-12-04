# Evidence campaign for the AMICA manuscript

This repository separates validation code and result records from the installable
`amica` package. Real-data fitting must run through Slurm; the scripts must not be
executed as heavy jobs on a login node.

## Fortran parity

Generate the prespecified 18-cell manifest:

```bash
python scripts/parity/parity_manifest.py --output manifests/parity_cells.csv
```

Each array task runs one cell and writes one JSON record. The aggregate command
requires all 18 records and exits non-zero when any prespecified check fails:

```bash
python scripts/parity/aggregate_manifest.py \
  --input-dir results/parity/cells --output-dir results/parity
```

The campaign covers twelve single-model combinations of density-term count,
optimisation path, and sample rejection, plus six multi-model fixtures. Passing
cells support claims only for those explicit configurations.

## Held-out MIR

Each subject uses five contiguous test blocks. Five-second guard regions around
the test block are removed from training. Filtering and resampling are fixed
recording-level operations; centring, whitening, PCA, ICA, and density parameters
are learned from training samples only. All methods use the same explicit test
samples at 50, 100, and 200 histogram bins.

To avoid holding H100 GPUs idle during CPU comparator fits, held-out CV is split
into GPU AMICA jobs (`--methods amica` on `def-kjerbi_gpu` via
`benchmark/cc_benchmark/submit_heldout_ds00450{4,5,6}.sh`) and companion CPU
comparator jobs (`--methods picard infomax fastica` on `rrg-kjerbi_cpu` via
`benchmark/cc_benchmark/submit_heldout_comparators_ds00450{4,5,6}.sh`), covering
all 96 subjects (`ds004504` `37-65`, `ds004505` `1-25`, `ds004621` `1-42`).

After all 96 subject records complete (both AMICA GPU and comparator CPU halves):

```bash
python -m scripts.heldout.aggregate_heldout \
  --input-dir results/heldout/subjects --output-dir results/heldout
```

The command merges split AMICA/comparator files, refuses incomplete cohorts, and
verifies that method-level sample hashes and test-fold sizes agree within every fold.

## Multi-model AMICA

The B1 Core Paper campaign retains only the 10-seed synthetic multi-model control
(`scripts/multimodel/paper_protocol/submit_multimodel_synthetic.sh`, with
decoupled `--data-seed` / `--fit-seed` and single-archive aggregation via
`run_synthetic_multimodel.py --aggregate-dir`) and the single-subject posterior
demo (`submit_multimodel_demo.sh`). The real-EEG cohort sweep
(`submit_multimodel_cohort.sh`) is removed from the B1 campaign and deferred to
the post-B7 redesign (`docs/backlog/multimodel_heldout.md`).

## Provenance and archive

Every job embeds a provenance record. A standalone node record can be generated
with `scripts/validation/provenance.py`. Build a preview archive without
`--require-complete`; use that flag for the deposit candidate after all evidence
files exist. The archive deliberately excludes raw recordings, fitted FIF files,
credentials, and large full posterior arrays.
