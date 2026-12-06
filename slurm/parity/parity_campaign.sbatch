#!/bin/bash
#SBATCH --job-name=amica-parity
#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --exclude=fc30620
#SBATCH --array=1-27
#SBATCH --time=00:30:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=2
#SBATCH --output=parity_%A_%a.out
#SBATCH --error=parity_%A_%a.err

set -eo pipefail

REPO_ROOT="${AMICA_BENCHMARK_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
source "$REPO_ROOT/benchmark/cc_benchmark/fir_env.sh"

# Fortran runtime toolchain (gcc + OpenMPI + FlexiBLAS) layered onto StdEnv/2023
set +u
module load gcc/12.3 openmpi/4.1.5 flexiblas/3.3.1
set -u

PARITY_MANIFEST="${PARITY_MANIFEST:-$REPO_ROOT/manifests/parity_cells.csv}"
PARITY_OUTPUT_DIR="${PARITY_OUTPUT_DIR:-$AMICA_RESULTS_DIR/parity/cells}"
TASK_IDX="${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID must be set}"

# Route each task to its manifest-specified Fortran build variant binary & SHA-256.
BUILD_VARIANT="$(python - "$PARITY_MANIFEST" "$TASK_IDX" <<'PYVAR'
import csv, sys
with open(sys.argv[1], newline="", encoding="utf-8") as fh:
    rows = list(csv.DictReader(fh))
idx = int(sys.argv[2])
if idx < 1 or idx > len(rows):
    raise SystemExit(f"task index {idx} out of range 1..{len(rows)}")
print((rows[idx - 1].get("fortran_build_variant") or "all_four_changes").strip())
PYVAR
)"

case "$BUILD_VARIANT" in
    all_four_changes|"")
        AMICA17_BIN="${AMICA17_BIN:-${AMICA_FORTRAN_BIN:-$REPO_ROOT/fortran/amica17}}"
        AMICA17_SHA_EXPECTED="${AMICA17_SHA_EXPECTED:-$(python "$REPO_ROOT/benchmark/cc_benchmark/check_env.py" fortran-sha)}"
        ;;
    seeding_only)
        AMICA17_BIN="${AMICA17_SEEDING_ONLY_BIN:-$REPO_ROOT/fortran/amica17_seeding_only}"
        AMICA17_SHA_EXPECTED="${AMICA17_SEEDING_ONLY_SHA_EXPECTED:-cee41f96f4819acfd5b74ee93b1b81dbe20f938dbba31f1eb5d87db311e4b9ec}"
        ;;
    seeding_reduction_guards)
        AMICA17_BIN="${AMICA17_SEEDING_GUARDS_BIN:-$REPO_ROOT/fortran/amica17_seeding_reduction_guards}"
        AMICA17_SHA_EXPECTED="${AMICA17_SEEDING_GUARDS_SHA_EXPECTED:-7f1c683f581ae699e28546ac077e6519121faea9a0e0a634bc72fca487452d09}"
        ;;
    *)
        echo "FATAL: unsupported fortran_build_variant='$BUILD_VARIANT' for task $TASK_IDX" >&2
        exit 1
        ;;
esac
export AMICA17_BIN
export AMICA17_SHA_EXPECTED
echo "=== parity_campaign task=${TASK_IDX} variant=${BUILD_VARIANT} bin=${AMICA17_BIN} sha=${AMICA17_SHA_EXPECTED} ==="

# Deterministic single-thread policy for parity runs (R3-06)
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export FLEXIBLAS_NUM_THREADS=1
export BLIS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export JAX_PLATFORMS=cpu
export JAX_PLATFORM_NAME=cpu
export JAX_ENABLE_X64=1
export JAX_COMPILATION_CACHE_DIR="${SLURM_TMPDIR:-/tmp}/amica_jax_cache"
unset XLA_FLAGS

cd "$REPO_ROOT"

python scripts/parity/run_manifest_cell.py \
  --manifest "$PARITY_MANIFEST" \
  --task-index "${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID must be set}" \
  --fortran-binary "$AMICA17_BIN" \
  --output-dir "$PARITY_OUTPUT_DIR"
