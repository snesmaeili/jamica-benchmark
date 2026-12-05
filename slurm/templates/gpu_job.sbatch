#!/bin/bash
#SBATCH --account=aip-kjerbi
#SBATCH --partition=gpubase_bynode_b1
# GPU allocation: whole-node 4x H100 SXM 80GB on TamIA (aip-kjerbi, gpubase_bynode_b1, 1 GPU + 12 CPUs per run).
#SBATCH --nodes=1
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=48
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source benchmark/cc_benchmark/tamia_env.sh
export JAX_PLATFORMS=cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false
unset JAX_COMPILATION_CACHE_DIR

mkdir -p logs

echo "=== $(date) === Job $SLURM_JOB_ID on $(hostname) ==="
echo "Script: $SCRIPT"
echo "Args:   ${ARGS:-}"

python -u "$SCRIPT" ${ARGS:-}

echo "=== $(date) === Done ==="
