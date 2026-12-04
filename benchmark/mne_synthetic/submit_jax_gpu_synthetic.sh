#!/bin/bash
#SBATCH --job-name=synth_amica_jax_gpu
#SBATCH --account=def-kjerbi_gpu
#SBATCH --partition=gpubase_bygpu_b1
#SBATCH --array=1-100%20
#SBATCH --time=02:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
# GPU allocation: full H100 for uncontended paper timing (smoke jobs use 3g.40gb MIG slice).
#SBATCH --gres=gpu:h100:1
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err

# Note: create logs/ before sbatch (mkdir -p logs) so Slurm can open log files.
# Default runs v2 (5 conditions x 20 seeds = 100 tasks). For supplementary v1
# (3 distinct conditions x 10 seeds = 30 tasks), override with:
#   sbatch --array=1-30%20 --export=ALL,AMICA_SYNTH_CONFIG=configs/benchmark_v1.json submit_jax_gpu_synthetic.sh

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
mkdir -p logs
source fir_env_synthetic.sh

python run_one_synthetic.py \
    --config "${AMICA_SYNTH_CONFIG:-configs/benchmark_v2.json}" \
    --method jax_gpu \
    --task-index "$SLURM_ARRAY_TASK_ID" \
    --results-dir "$AMICA_SYNTH_RESULTS_DIR"
