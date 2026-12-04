#!/bin/bash
#SBATCH --job-name=amica-parity-gpu
#SBATCH --account=def-kjerbi_gpu
# GPU allocation: full H100 (paper GPU-vs-Fortran parity cell; def-kjerbi_gpu)
#SBATCH --gres=gpu:h100:1
#SBATCH --time=00:20:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=2
#SBATCH --output=parity_gpu_%j.out
#SBATCH --error=parity_gpu_%j.err

set -eo pipefail

REPO_ROOT="${AMICA_BENCHMARK_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
source "$REPO_ROOT/benchmark/cc_benchmark/fir_env.sh"

set +u
module load gcc/12.3 openmpi/4.1.5 flexiblas/3.3.1
set -u

PARITY_MANIFEST="${PARITY_MANIFEST:-$REPO_ROOT/manifests/parity_cells.csv}"
PARITY_OUTPUT_DIR="${PARITY_OUTPUT_DIR:-$AMICA_RESULTS_DIR/parity/cells}"
AMICA17_BIN="${AMICA17_BIN:-${AMICA_FORTRAN_BIN:-$REPO_ROOT/fortran/amica17}}"
export AMICA17_BIN
export AMICA17_SHA_EXPECTED="${AMICA17_SHA_EXPECTED:-$(python "$REPO_ROOT/benchmark/cc_benchmark/check_env.py" fortran-sha)}"
PARITY_GPU_TASK_INDEX="${PARITY_GPU_TASK_INDEX:-26}"

# Fortran CPU reference remains single-threaded; jamica runs on CUDA GPU
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export FLEXIBLAS_NUM_THREADS=1
export BLIS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export JAX_PLATFORMS=cuda
export JAX_ENABLE_X64=1
export JAX_COMPILATION_CACHE_DIR="${SLURM_TMPDIR:-/tmp}/amica_jax_cache"

cd "$REPO_ROOT"

echo "=== GPU node CPU / GPU provenance ==="
lscpu | grep -E "Model name|Architecture" || true
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true

python scripts/parity/run_manifest_cell.py \
  --manifest "$PARITY_MANIFEST" \
  --task-index "$PARITY_GPU_TASK_INDEX" \
  --fortran-binary "$AMICA17_BIN" \
  --output-dir "$PARITY_OUTPUT_DIR"
