# jamica-benchmark

Validation, benchmarking, and manuscript-reproduction materials for
[`jamica`](https://github.com/snesmaeili/jamica) — a Python/JAX implementation of
AMICA for MNE-Python.

This repository holds the scripts, Slurm jobs, and analysis pipelines used to
validate `jamica` against the reference Fortran AMICA 1.7, to compare it with
other AMICA implementations and with Picard, extended Infomax, and FastICA on
real EEG, and to generate every figure and table in the preprint.

## Start here

| If you want to… | Go to |
|---|---|
| Compare `jamica` against **other AMICA implementations** | `benchmark/comparator/runners/` — one runner each for pyAMICA, pAMICA, neuromechanist/pyAMICA, Scott Huberty's amica-python, Fortran AMICA 1.7, and `jamica` |
| Compare against **Picard / Infomax / FastICA** | `benchmark/cc_benchmark/submit_{picard,infomax,fastica}_cpu_v3.sh` |
| Check **Fortran AMICA 1.7 parity** | `scripts/parity/` — adapters for Fortran, pyAMICA and `jamica`, plus metrics and the run manifest. The patched reference source and its Docker build are in `fortran/` |
| **Regenerate a manuscript figure or table** | `scripts/paper/figures/` — see its README |
| Run the **multi-model** benchmark | `scripts/multimodel/` |
| Reproduce a **cluster campaign** | `benchmark/cc_benchmark/` and `slurm/` |
| Get the **data** | `benchmark/cc_benchmark/download_ds00450{4,5}.sh`, `download_ds004621.sh` |

## Install

```bash
pip install jamica            # the package being benchmarked
pip install -e ".[jax-cpu]"  # this repository's helpers
```

On an Alliance/Compute Canada cluster, `source conf/narval.env` first, then
`make check-env`.

> **Version note.** Every result in the manuscript was produced with `jamica`
> 0.3.0 (tag `v0.3.0`, commit `1d1b227a41`, Zenodo 10.5281/zenodo.22150363);
> `pins.toml` pins that release for the cluster environments and every run
> manifest records the installed version. Reproduction should use the
> dependency versions recorded in the run manifests.

## Datasets

Three openly available OpenNeuro datasets, downloaded by the scripts above:

| Accession | Recording | Reference |
|---|---|---|
| `ds004505` | Table tennis, 120 channels | Studnicki et al. 2022 |
| `ds004504` | Eyes-closed rest, 19 channels | Miltiadous et al. 2023 |
| `ds004621` | Eyes-open rest, 127 channels | Dzianok et al. 2022 |

## What is here, and what is not

Committed here: every producer script, the Slurm jobs, the run manifests, and
the **aggregated** preprint inputs those scripts consume — roughly 28 MB, so a
clone stays usable. Historical exploratory runs and legacy snapshots are
archived at git tag `preprint-v1` (`c3e9dc9`).

Not committed: the bulk fitted objects (`.npy`/`.npz`), the raw per-run trees,
and the large multi-model fits (~485 MB alone). Those live in the Zenodo record
that accompanies the paper. Producers that need them **refuse to run and name
the missing tree** rather than emit a partial table; point `AMICA_BENCH_DATA` at
an extracted archive to supply them. Five of the eight manuscript tables
regenerate byte-identically from a bare clone with no extra data.

## Layout

```
amica_python/    benchmark harness package (amica_python.benchmark.*)
benchmark/       cluster campaigns (cc_benchmark), cross-implementation
                 comparator, local workstation bench, MNE synthetic fixtures,
                 preprint figure renderers (zenodo_figures)
conf/            HPC config (narval.env, datasets.yaml, paths.py)
docs/            evidence-campaign and Fortran validation guides
figdata/         small preprint figure inputs
fortran/         patched AMICA 1.7 source, Dockerfile, build script
manifests/       Fortran parity run manifest
phaseB_figures/  phase-B runtime and robustness preprint inputs
results/         aggregated preprint inputs (mem_compare, mem_multisubj,
                 rt_gpu_100, mne_chunking/summary.json, scaling, v3_50hz CSVs)
scripts/         parity, heldout, multimodel, paper figures, smoke suite
slurm/           campaign Slurm job scripts and templates
tests/           unit and regression tests for the benchmark tooling
```

## License

BSD-3-Clause, matching [`jamica`](https://github.com/snesmaeili/jamica) — see
`LICENSE`. The vendored Fortran in `fortran/` remains under its upstream terms;
see `fortran/LICENSE.upstream`.

## Related

- [`jamica`](https://github.com/snesmaeili/jamica) — the package being benchmarked
- [scott-huberty/amica-benchmark](https://github.com/scott-huberty/amica-benchmark) — an independent benchmark repository
