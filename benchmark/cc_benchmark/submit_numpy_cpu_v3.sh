#!/bin/bash
#SBATCH --job-name=amica_v3_numpy_cpu
#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --partition=cpubase_bycore_b2
# D10 / R4-21: Stratified 8-subject subset spanning the ds004505 cohort by
# recording length (n_samples), selected via evenly spaced quantile ranks
# round(linspace(0, 24, 8)) = [0, 3, 7, 10, 14, 17, 21, 24] ->
# sub-01 (min 785k), sub-05, sub-03, sub-22, sub-13, sub-10, sub-18, sub-02 (max 1.36M).
#SBATCH --array=1,2,3,5,10,13,18,22
#SBATCH --time=12:00:00
#SBATCH --mem=40G
# R4-06: Matched to --cpus-per-task=4 across all real-EEG CPU submit scripts.
#SBATCH --cpus-per-task=4
#SBATCH --output=%x-%A_%a.out
#SBATCH --error=%x-%A_%a.err

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"

source fir_env.sh

export JAMICA_NO_JAX=1
export JAX_PLATFORMS=cpu
export AMICA_N_ITER="${AMICA_N_ITER:-3000}"
export AMICA_COMPUTE_DIPOLES="${AMICA_COMPUTE_DIPOLES:-1}"
export AMICA_RESULTS_DIR="${V3_RESULTS_DIR:-$AMICA_RESULTS_DIR}"
mkdir -p "$AMICA_RESULTS_DIR"

python run_one_subject.py \
    --subject "$SLURM_ARRAY_TASK_ID" \
    --dataset ds004505 \
    --backend numpy \
    --device cpu \
    --n-iter "$AMICA_N_ITER" \
    --input-level "${AMICA_INPUT_LEVEL:-bids}" \
    --schema-version v3 \
    --chunk-size "${AMICA_CHUNK_SIZE:-auto}"
