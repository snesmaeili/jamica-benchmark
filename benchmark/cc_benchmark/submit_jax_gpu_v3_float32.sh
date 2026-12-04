#!/bin/bash
# Tier-2: float32 real-EEG benchmark (the advertised consumer-GPU path). Re-run the 25-subject
# ds004505 GPU benchmark with --dtype float32; compare MIR / runtime / VRAM to the committed
# float64 v3 results (results/v3_paper_stage1_cluster/benchmark_results.csv).
#SBATCH --job-name=amica_v3_float32
#SBATCH --account=def-kjerbi_gpu
#SBATCH --partition=gpubase_bygpu_b1
# GPU allocation: full H100 for uncontended paper timing (smoke jobs use 3g.40gb MIG slice).
#SBATCH --gres=gpu:h100:1
#SBATCH --array=1-25%8
#SBATCH --time=01:30:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=%x-%A_%a.out
#SBATCH --error=%x-%A_%a.err
set -o pipefail

REPO="$(cd "$SLURM_SUBMIT_DIR/../.." && pwd)"   # submitted from benchmark/cc_benchmark/
cd "$REPO/benchmark/cc_benchmark"
module purge
source "$REPO/benchmark/cc_benchmark/fir_env.sh" || exit 1
export AMICA_RESULTS_DIR="${FLOAT32_RESULTS_DIR:-/scratch/$USER/jamica_v030/float32_v3}"
export AMICA_COMPUTE_DIPOLES=0          # MIR/runtime/VRAM are the float32 question, not dipolarity
mkdir -p "$AMICA_RESULTS_DIR"

python run_one_subject.py \
    --subject "$SLURM_ARRAY_TASK_ID" \
    --dataset ds004505 --input-level bids \
    --backend jax --device gpu --dtype float32 \
    --n-iter 3000 --schema-version v3
echo "=== DONE sub-${SLURM_ARRAY_TASK_ID} (float32) ==="
