#!/bin/bash
# Synthetic multi-model controls (Supplementary Table S7, Figure 5 synthetic
# panels): the three-regime non-stationary fixture and its stationary control,
# H = 1..10 at 2,000 iterations, ten seeds (array 0-9), on the released jamica.
# Decouples data generation (--data-seed S) from AMICA initialisation
# (--fit-seed FIT_SEED_OFFSET+S, default offset 1000).
# Seed s writes <MM_RESULTS_DIR>/synthetic/seed<s>/synthetic_summary.json; after
# all 10 array tasks complete, aggregate into one canonical 10-seed archive:
#   python run_synthetic_multimodel.py --aggregate-dir "$MM_RESULTS_DIR/synthetic"
#
# Submit from this directory on the fir login node:
#   sbatch submit_multimodel_synthetic.sh
#
#SBATCH --job-name=mm_synthetic
#SBATCH --account=def-kjerbi_gpu
#SBATCH --partition=gpubase_bygpu_b1
# GPU allocation: full H100 for uncontended paper timing (smoke jobs use 3g.40gb MIG slice).
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:30:00
#SBATCH --array=0-9
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err
set -euo pipefail

cd "$SLURM_SUBMIT_DIR"          # scripts/multimodel/paper_protocol/
REPO_ROOT="$(cd "$SLURM_SUBMIT_DIR/../../.." && pwd)"
source "$REPO_ROOT/benchmark/cc_benchmark/fir_env.sh"

S="$SLURM_ARRAY_TASK_ID"
FIT_SEED_OFFSET="${FIT_SEED_OFFSET:-1000}"
FIT_SEED=$((FIT_SEED_OFFSET + S))
OUT="${MM_RESULTS_DIR:-/scratch/$USER/jamica_v030/multimodel}/synthetic/seed${S}"
mkdir -p "$OUT"
echo "data_seed=$S fit_seed=$FIT_SEED -> $OUT"
JAX_PLATFORMS=cuda python run_synthetic_multimodel.py \
    --n-components 16 --tseg 25000 --n-regimes 3 --max-h 10 --max-iter 2000 \
    --data-seed "$S" --fit-seed "$FIT_SEED" --sfreq 250 --out-dir "$OUT"
echo "=== DONE data_seed=$S fit_seed=$FIT_SEED ==="
