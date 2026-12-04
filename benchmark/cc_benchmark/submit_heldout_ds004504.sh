#!/bin/bash
#SBATCH --job-name=heldout_amica_ds004504
#SBATCH --account=def-kjerbi_gpu
#SBATCH --partition=gpubase_bygpu_b1
#SBATCH --array=37-65
#SBATCH --time=00:45:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
# GPU allocation: full H100 for uncontended paper timing (smoke jobs use 3g.40gb MIG slice).
#SBATCH --gres=gpu:h100:1
#SBATCH --output=logs/heldout_amica_ds004504_%a_%j.out
#SBATCH --error=logs/heldout_amica_ds004504_%a_%j.err
#
# Guard-banded 5-fold held-out complete MIR (AMICA GPU half; ds004504 healthy
# controls sub-037..sub-065). Companion CPU comparators (Picard/Infomax/FastICA)
# run separately via submit_heldout_comparators_ds004504.sh on rrg-kjerbi_cpu so
# the H100 is not held idle during CPU fits. Aggregate both output subdirs with:
#   python -m scripts.heldout.aggregate_heldout --input-dir "$HELDOUT_RESULTS_DIR" --output-dir ...
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source fir_env.sh
REPO_ROOT="$(cd "$SLURM_SUBMIT_DIR/../.." && pwd)"
mkdir -p logs

OUT_DIR="${HELDOUT_RESULTS_DIR:-/scratch/$USER/amica_heldout_cv}/ds004504/amica"
mkdir -p "$OUT_DIR"

export JAX_PLATFORMS=cuda
export JAX_ENABLE_X64=1

cd "$REPO_ROOT"
python -m scripts.heldout.run_heldout_cv \
    --dataset ds004504 \
    --subject "$SLURM_ARRAY_TASK_ID" \
    --n-components 15 \
    --folds 5 \
    --guard-seconds 5 \
    --histogram-bins 50 100 200 \
    --amica-max-iter 3000 \
    --chunk-size 65536 \
    --methods amica \
    --device gpu \
    --output "$OUT_DIR/sub-${SLURM_ARRAY_TASK_ID}.json"
