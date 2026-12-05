#!/bin/bash
#SBATCH --job-name=amica-parity-diag
#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --exclude=fc30620
#SBATCH --time=00:30:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=2
#SBATCH --output=parity_diag_%j.out
#SBATCH --error=parity_diag_%j.err

set -eo pipefail

REPO_ROOT="${AMICA_BENCHMARK_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
source "$REPO_ROOT/benchmark/cc_benchmark/fir_env.sh"

set +u
module load gcc/12.3 openmpi/4.1.5 flexiblas/3.3.1
set -u

PARITY_MANIFEST="${PARITY_MANIFEST:-$REPO_ROOT/manifests/parity_cells.csv}"
PARITY_DIAGNOSTIC_OUTPUT="${PARITY_DIAGNOSTIC_OUTPUT:-$AMICA_RESULTS_DIR/parity/diagnostic_cell.json}"
AMICA17_BIN="${AMICA17_BIN:-${AMICA_FORTRAN_BIN:-$REPO_ROOT/fortran/amica17}}"
export AMICA17_BIN
export AMICA17_SHA_EXPECTED="${AMICA17_SHA_EXPECTED:-$(python "$REPO_ROOT/benchmark/cc_benchmark/check_env.py" fortran-sha)}"
PARITY_TASK_INDEX="${PARITY_TASK_INDEX:-${SLURM_ARRAY_TASK_ID:-1}}"
PARITY_CHECKPOINTS="${PARITY_CHECKPOINTS:-1,2,3,10,20,49,50,51,60,100,200}"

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

python scripts/parity/diagnose_manifest_cell.py \
  --manifest "$PARITY_MANIFEST" \
  --task-index "$PARITY_TASK_INDEX" \
  --fortran-binary "$AMICA17_BIN" \
  --checkpoints "$PARITY_CHECKPOINTS" \
  --output "$PARITY_DIAGNOSTIC_OUTPUT"
