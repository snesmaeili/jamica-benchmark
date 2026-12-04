#!/bin/bash
#SBATCH --job-name=synth_amica_numpy_cpu
#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --array=1-50%20
#SBATCH --time=06:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --output=logs/synth_numpy_cpu_%a_%j.out
#SBATCH --error=logs/synth_numpy_cpu_%a_%j.err

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
source fir_env_synthetic.sh

export JAMICA_NO_JAX=1
export JAX_PLATFORMS=cpu
python run_one_synthetic.py \
    --config "${AMICA_SYNTH_CONFIG:-configs/benchmark_v1.json}" \
    --method numpy_cpu \
    --task-index "$SLURM_ARRAY_TASK_ID" \
    --results-dir "$AMICA_SYNTH_RESULTS_DIR"
