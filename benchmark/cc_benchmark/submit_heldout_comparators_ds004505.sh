#!/bin/bash
#SBATCH --job-name=heldout_comp_ds004505
#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --partition=cpubase_bycore_b2
#SBATCH --array=1-25
#SBATCH --time=02:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/heldout_comp_ds004505_%a_%j.out
#SBATCH --error=logs/heldout_comp_ds004505_%a_%j.err
#
# Guard-banded 5-fold held-out complete MIR (CPU comparators half: Picard,
# Infomax, FastICA; ds004505 sub-01..sub-25). Companion AMICA GPU fits run
# separately via submit_heldout_ds004505.sh on def-kjerbi_gpu. Both halves
# evaluate identical deterministic test fold indices (verified by
# sample_index_sha256 in scripts/heldout/aggregate_heldout.py).
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source fir_env.sh
REPO_ROOT="$(cd "$SLURM_SUBMIT_DIR/../.." && pwd)"
mkdir -p logs

OUT_DIR="${HELDOUT_RESULTS_DIR:-/scratch/$USER/amica_heldout_cv}/ds004505/comparators"
mkdir -p "$OUT_DIR"

cd "$REPO_ROOT"
python -m scripts.heldout.run_heldout_cv \
    --dataset ds004505 \
    --subject "$SLURM_ARRAY_TASK_ID" \
    --n-components 64 \
    --folds 5 \
    --guard-seconds 5 \
    --histogram-bins 50 100 200 \
    --comparator-max-iter 5000 \
    --methods picard infomax fastica \
    --device cpu \
    --output "$OUT_DIR/sub-${SLURM_ARRAY_TASK_ID}.json"
