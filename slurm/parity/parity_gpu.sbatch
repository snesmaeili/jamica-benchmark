#!/bin/bash
# TamIA GPU-vs-Fortran AMICA 1.7 parity check (cell 28 by default; whole-node 4x H100).
#
#SBATCH --job-name=amica-parity-gpu
#SBATCH --account=aip-kjerbi
#SBATCH --partition=gpubase_bynode_b1
# GPU allocation: whole-node 4x H100 SXM 80GB on TamIA (aip-kjerbi, gpubase_bynode_b1, 1 GPU + 12 CPUs per run).
#SBATCH --nodes=1
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=48
#SBATCH --time=00:15:00
#SBATCH --output=parity_gpu_%j.out
#SBATCH --error=parity_gpu_%j.err

set -eo pipefail

REPO_ROOT="${AMICA_BENCHMARK_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
source "$REPO_ROOT/benchmark/cc_benchmark/tamia_env.sh"

set +u
module load gcc/12.3 openmpi/4.1.5 flexiblas/3.3.1 2>/dev/null || true
set -u

PARITY_MANIFEST="${PARITY_MANIFEST:-$REPO_ROOT/manifests/parity_cells.csv}"
PARITY_OUTPUT_DIR="${PARITY_OUTPUT_DIR:-/project/aip-kjerbi/$USER/jamica_paper_results/results/parity/cells}"
AMICA17_BIN="${AMICA17_BIN:-${AMICA_FORTRAN_BIN:-$REPO_ROOT/fortran/amica17}}"
export AMICA17_BIN
export AMICA17_SHA_EXPECTED="${AMICA17_SHA_EXPECTED:-$(python "$REPO_ROOT/benchmark/cc_benchmark/check_env.py" fortran-sha)}"
PARITY_GPU_TASK_INDEX="${PARITY_GPU_TASK_INDEX:-28}"
mkdir -p "$PARITY_OUTPUT_DIR"

# Fortran CPU reference remains single-threaded; jamica runs on CUDA GPU 0
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export FLEXIBLAS_NUM_THREADS=1
export BLIS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export JAX_PLATFORMS=cuda
export JAX_ENABLE_X64=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
unset JAX_COMPILATION_CACHE_DIR

cd "$REPO_ROOT"

echo "=== TamIA GPU node CPU / GPU provenance ==="
lscpu | grep -E "Model name|Architecture" || true
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true

python scripts/parity/run_manifest_cell.py \
  --manifest "$PARITY_MANIFEST" \
  --task-index "$PARITY_GPU_TASK_INDEX" \
  --fortran-binary "$AMICA17_BIN" \
  --output-dir "$PARITY_OUTPUT_DIR"
