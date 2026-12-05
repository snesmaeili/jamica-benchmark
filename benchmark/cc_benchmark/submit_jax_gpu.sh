#!/bin/bash
#SBATCH --job-name=amica_v3_jax_gpu
#SBATCH --account=def-kjerbi_gpu
#SBATCH --partition=gpubase_bygpu_b1
#SBATCH --array=1-25
#SBATCH --time=02:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
# GPU allocation: full H100 for uncontended paper timing (smoke jobs use 3g.40gb MIG slice).
#SBATCH --gres=gpu:h100:1
#SBATCH --output=%x-%A_%a.out
#SBATCH --error=%x-%A_%a.err

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"

source fir_env.sh

export AMICA_N_ITER="${AMICA_N_ITER:-3000}"
export AMICA_COMPUTE_DIPOLES="${AMICA_COMPUTE_DIPOLES:-1}"
export AMICA_TIMING_VALID=1
export AMICA_RESULTS_DIR="${V3_RESULTS_DIR:-$AMICA_RESULTS_DIR}"
mkdir -p "$AMICA_RESULTS_DIR" "$AMICA_RESULTS_DIR/warmup"

# Untimed lightweight warm-up (5 iters, dipoles off) into warmup/ with is_warmup=True.
AMICA_IS_WARMUP=1 AMICA_COMPUTE_DIPOLES=0 python run_one_subject.py \
    --subject "$SLURM_ARRAY_TASK_ID" \
    --dataset ds004505 \
    --backend jax \
    --device gpu \
    --n-iter 5 \
    --input-level "${AMICA_INPUT_LEVEL:-bids}" \
    --schema-version v3 \
    --chunk-size "${AMICA_CHUNK_SIZE:-auto}" \
    --output-dir "$AMICA_RESULTS_DIR/warmup"

AMICA_IS_WARMUP=0 python run_one_subject.py \
    --subject "$SLURM_ARRAY_TASK_ID" \
    --dataset ds004505 \
    --backend jax \
    --device gpu \
    --n-iter "$AMICA_N_ITER" \
    --input-level "${AMICA_INPUT_LEVEL:-bids}" \
    --schema-version v3 \
    --chunk-size "${AMICA_CHUNK_SIZE:-auto}"
