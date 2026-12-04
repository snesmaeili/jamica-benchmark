#!/bin/bash
# Single-subject guard-banded held-out MIR template (GPU / AMICA by default;
# set HELDOUT_METHODS="amica picard infomax fastica" to run all four in one job).
# Resources, partition, and array may be overridden explicitly at sbatch time.
#SBATCH --job-name=heldout-mir
#SBATCH --account=def-kjerbi_gpu
#SBATCH --partition=gpubase_bygpu_b1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=02:00:00
# GPU allocation: full H100 for uncontended paper timing (smoke jobs use 3g.40gb MIG slice).
#SBATCH --gres=gpu:h100:1
#SBATCH --output=heldout_%A_%a.out
#SBATCH --error=heldout_%A_%a.err

set -euo pipefail

: "${AMICA_BENCHMARK_ROOT:?set AMICA_BENCHMARK_ROOT}"
: "${HELDOUT_DATASET:?set HELDOUT_DATASET}"
: "${HELDOUT_N_COMPONENTS:?set HELDOUT_N_COMPONENTS}"
: "${HELDOUT_OUTPUT_DIR:?set HELDOUT_OUTPUT_DIR}"

# Source the shared fir environment (loads StdEnv/2023 python/3.11 cuda/12.9,
# activates the overridable venv, sets XLA_FLAGS and PYTHONPATH, and verifies pins).
source "$AMICA_BENCHMARK_ROOT/benchmark/cc_benchmark/fir_env.sh"

cd "$AMICA_BENCHMARK_ROOT"
mkdir -p "$HELDOUT_OUTPUT_DIR/$HELDOUT_DATASET"
if [ -n "${AMICA_PACKAGE_REPO:-}" ]; then
  export PYTHONPATH="$AMICA_PACKAGE_REPO:$AMICA_BENCHMARK_ROOT${PYTHONPATH:+:$PYTHONPATH}"
fi

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export JAX_PLATFORMS=cuda
export JAX_PLATFORM_NAME=gpu
export JAX_ENABLE_X64=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
_cuda_dir="${EBROOTCUDA:-${CUDA_HOME:-${CUDA_ROOT:-}}}"
if [ -n "$_cuda_dir" ]; then
  export XLA_FLAGS="--xla_gpu_cuda_data_dir=${_cuda_dir}"
fi

HELDOUT_METHODS="${HELDOUT_METHODS:-amica}"
# shellcheck disable=SC2206
METHODS_ARR=( $HELDOUT_METHODS )

python -m scripts.heldout.run_heldout_cv \
  --dataset "$HELDOUT_DATASET" \
  --subject "${SLURM_ARRAY_TASK_ID:?set SLURM_ARRAY_TASK_ID}" \
  --n-components "$HELDOUT_N_COMPONENTS" \
  --folds 5 \
  --guard-seconds 5 \
  --histogram-bins 50 100 200 \
  --amica-max-iter 3000 \
  --comparator-max-iter 5000 \
  --chunk-size 65536 \
  --methods "${METHODS_ARR[@]}" \
  --device gpu \
  --output "$HELDOUT_OUTPUT_DIR/$HELDOUT_DATASET/sub-${SLURM_ARRAY_TASK_ID}.json"
