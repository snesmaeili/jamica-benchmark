#!/bin/bash
# End-to-end synthetic smoke validation on TamIA: ONE jax_gpu task on (clean, seed 101, 200 iters).
#
#SBATCH --job-name=synth_validate
#SBATCH --account=aip-kjerbi
#SBATCH --partition=gpubase_bynode_b1
# GPU allocation: whole-node 4x H100 SXM 80GB on TamIA (aip-kjerbi, gpubase_bynode_b1, 1 GPU + 12 CPUs per run).
#SBATCH --nodes=1
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=48
#SBATCH --time=00:20:00
#SBATCH --output=logs/synth_validate_%j.out
#SBATCH --error=logs/synth_validate_%j.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs
REPO_ROOT="$(cd "$SLURM_SUBMIT_DIR/../.." && pwd)"
source "$REPO_ROOT/benchmark/cc_benchmark/tamia_env.sh"
source "$REPO_ROOT/benchmark/cc_benchmark/assert_jamica.sh"

export CUDA_VISIBLE_DEVICES=0
export JAX_ENABLE_X64=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
unset JAX_COMPILATION_CACHE_DIR

VALIDATE_DIR="${SLURM_TMPDIR:-/tmp}/synth_validate_run"
rm -rf "$VALIDATE_DIR"
python run_one_synthetic.py \
    --config "${AMICA_SYNTH_CONFIG:-configs/benchmark.json}" \
    --condition clean --seed 101 --method jax_gpu \
    --max-iter 200 \
    --results-dir "$VALIDATE_DIR"
echo "=== VALIDATION COMPLETE ==="
