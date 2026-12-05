#!/bin/bash
#SBATCH --job-name=synth_fastica
#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --exclude=fc30620
#SBATCH --array=1-100%20
#SBATCH --time=01:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/synth_fastica_%a_%j.out
#SBATCH --error=logs/synth_fastica_%a_%j.err

# Note: create logs/ before sbatch (mkdir -p logs).
set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
mkdir -p logs
source fir_env_synthetic.sh

python run_one_synthetic.py \
    --config "${AMICA_SYNTH_CONFIG:-configs/benchmark.json}" \
    --method fastica \
    --task-index "$SLURM_ARRAY_TASK_ID" \
    --results-dir "$AMICA_SYNTH_RESULTS_DIR"
