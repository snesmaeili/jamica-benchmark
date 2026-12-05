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
AMICA17_BIN="${AMICA17_BIN:-${AMICA_FORTRAN_BIN:-$REPO_ROOT/fortran/amica17}}"
export AMICA17_BIN
export AMICA17_SHA_EXPECTED="${AMICA17_SHA_EXPECTED:-$(python "$REPO_ROOT/benchmark/cc_benchmark/check_env.py" fortran-sha)}"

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
