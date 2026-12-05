# Patched `amica17` Fortran Reference

This directory ships the **patched AMICA 1.7** Fortran source used as the
numerical reference for `jamica`. It is **AMICA 1.7 only** — do not mix in 1.5
sources. Three upstream bugs are fixed:

1. `amica17.f90:1465` (non-MKL path) used `(rho-0.0)` instead of `(rho-1.0)`.
   We always compile with `-DMKL` and provide MKL stubs (`mkl_stubs.f90`,
   `mkl_vml.f90`) so the correct branch runs on machines without Intel MKL.
2. The OMP reduction guard at `amica17.f90:1639-1658` accessed Newton/rho
   thread-local arrays unconditionally even when those features were off.
   Each block is now wrapped in the appropriate `if` guard.
3. The `fix_init` init branch (`amica17_patched.f90` ~L812) set `A` to identity
   but left `comp_list` unset — only the random-init and `load_A` branches
   initialized it. The immediately following `get_unmixing_matrices` then read
   `comp_list` uninitialized under `fix_init=1`, **segfaulting**. We now set
   `comp_list(i,h) = (h-1)*nw + i` in the `fix_init` loop.

Upstream source: <https://github.com/sccn/amica>. Upstream license:
BSD 2-Clause (see `LICENSE.upstream`).

### Upstream Provenance

`sccn/amica` publishes no `v1.7` tag, so "AMICA 1.7" is otherwise unverifiable.
For the record, resolved 2026-08-10:

- upstream repo HEAD: `2b364cd4a995c057a06409de55f0b8ada8a0f1d8`
- last commit to touch `amica17.f90` (the reference source we patch):
  `4976ab53ed7e65781513202b1fb6d0c9a1ee040b` (2024-01-07)

The three patches above were applied on top of that `amica17.f90` state.

### Reference Binary — Build From Source

The benchmark reproduces the Fortran reference **from this vendored source**
(`build.sh`), so it depends on no staged binary. Built on Compute Canada
**fir** (compute node `fc30555`, AMD EPYC 9655, `gcc/12.3` + `openmpi/4.1.5` +
`flexiblas/3.3.1`) with `-O3 -march=native`:

- **sha256:** `a32f75f26dcd4e9d89e70482ef43dbec9a9ea51c0165712a5c843908b5d6589b`
  — pinned in `benchmark/cc_benchmark/pins.toml` (`[fortran]`); both
  `run_fortran.py` and `scripts/parity/adapters/fortran_adapter.py` assert it
  via `AMICA17_SHA_EXPECTED`, and submit scripts default `AMICA17_BIN` to
  `$REPO_ROOT/fortran/amica17`.
- **Baseline `-O2` comparison build (`fir` job `8452383`):** sha256
  `665b577176553c4bb21c4681e135a3af89c65b1851b69f346dc401a8322c6efd`. Both `-O2`
  and `-O3 -march=native` pass all 25/25 CPU parity gates, while
  `-O3 -march=native` delivers 1.3×–2.9× speedup (`48.0 ms/iter` vs
  `140.7 ms/iter` on `ds004505 sub-01` 32 PCs).
- **Patch-sensitivity alternative builds (`fir` job `8657449`, `fc30528`,
  `-O3 -march=native`, `fix_init=0` manifest cells 26–27):**
  - `amica17_seeding_only` (drops Fix #2 reduction guards and Fix #3 `comp_list`
    init): sha256 `cee41f96f4819acfd5b74ee93b1b81dbe20f938dbba31f1eb5d87db311e4b9ec`
  - `amica17_seeding_reduction_guards` (drops Fix #3 `comp_list` init only):
    sha256 `7f1c683f581ae699e28546ac077e6519121faea9a0e0a634bc72fca487452d09`
  See `docs/FORTRAN_VALIDATION_GUIDE.md` §3.1 for exact compile commands and
  `slurm/parity/parity_campaign.sbatch` variant routing.
- Dynamically linked against `fir`'s CVMFS `gentoo/2023` libraries — **runs on
  `fir` compute nodes only**, not a laptop.
- **Binaries are not bit-reproducible across toolchains**, so this SHA is
  site/toolchain-specific: rebuild with `./build.sh` (or `--opt-level O2` for
  A/B checks) and re-verify parity via `slurm/parity/parity_campaign.sbatch`.

---

## Running Locally (Docker or WSL2)

Cluster binaries dynamically linked against `/cvmfs/soft.computecanada.ca/...`
libraries will not run on a laptop. Build natively on Linux/macOS/WSL2 or use
the provided multi-stage Docker image.

### Path A — Docker

```bash
docker build -t amica17 .
docker run --rm -v "$PWD:/work" -w /work amica17 amica17 myparam.param
```

The final image installs `/usr/local/bin/amica17` and copies all source files
(including `mkl_vml.f90` and `build.sh`) into `/usr/local/share/amica/` for
in-container recompilation if needed.

### Path B — Linux / WSL2 Native Build

```bash
sudo apt-get update && sudo apt-get install -y gfortran libopenmpi-dev libopenblas-dev
BLAS=openblas ./build.sh
./amica17 /path/to/myparam.param
```

---

## File Manifest

| File | Purpose |
|---|---|
| `amica17_patched.f90` | Patched AMICA 1.7 source |
| `amica17_header.f90` | Parameter declarations & defaults |
| `funmod2.f90` | Helper module (`gamln`, `psifun`, `matout`) |
| `mkl_stubs.f90`, `mkl_vml.f90` | `vdLn`/`vdExp`/`vdAbs` stubs routing to standard Fortran intrinsics under `-DMKL` |
| `build.sh` | Build script (`-O3 -march=native` default; `--opt-level O2` option; FlexiBLAS or OpenBLAS) |
| `Dockerfile` | Multi-stage Ubuntu 22.04 image with `amica17` and full source archive |
| `LICENSE.upstream` | BSD-2-Clause license from `sccn/amica` |

## Verifying the Build

After building on `fir`, run the unified CPU parity suite:

```bash
sbatch --test-only slurm/parity/parity_campaign.sbatch
sbatch slurm/parity/parity_campaign.sbatch
```

See `docs/FORTRAN_VALIDATION_GUIDE.md` for full verification details.
