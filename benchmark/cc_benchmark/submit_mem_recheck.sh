#!/bin/bash
# Peak host RSS across the six paired ds004505 recordings, jamica full-batch vs blocked.
#
# Runs ONLY the two jamica arms (amica_python_jax and amica_python_jax_chunked)
# for 60 iterations with AMICA_DISABLE_EARLYSTOP=1 (R1-10). Does NOT require
# competitor or pAMICA venvs (R1-22).
#
# Cost note (R1-17): 6 tasks x 8 CPUs x ~12 min = ~9.6 core-h expected
# (b0_campaign_cost_list.md previously overestimated this as 27.90 core-h by
# pricing all 6 competitor arms instead of the 2 jamica arms actually run).
#
#SBATCH --job-name=amica_mem_recheck
#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --exclude=fc30620
#SBATCH --time=01:30:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --array=1-6
#SBATCH --output=%x-%A_%a.out
#SBATCH --error=%x-%A_%a.err
set -o pipefail

cd "$SLURM_SUBMIT_DIR"
source fir_env.sh || exit 1

REPO_ROOT="${REPO_ROOT:-$(cd "$SLURM_SUBMIT_DIR/../.." && pwd)}"
export AMICA_PYTHON_VENV="${AMICA_PYTHON_VENV:-${AMICA_BENCH_VENV:-$REPO_ROOT/.venv_fir_cuda129}/bin/python}"
[ -x "$AMICA_PYTHON_VENV" ] || { echo "FATAL: no interpreter at $AMICA_PYTHON_VENV" >&2; exit 1; }
source "$SLURM_SUBMIT_DIR/assert_jamica.sh" || exit 1

export AMICA_THREADS="${AMICA_THREADS:-${SLURM_CPUS_PER_TASK:-8}}"
export AMICA_DISABLE_EARLYSTOP="${AMICA_DISABLE_EARLYSTOP:-1}"

SUBJECT="$SLURM_ARRAY_TASK_ID"
export AMICA_COMPARATOR_RESULTS="${AMICA_MEM_RESULTS:-${AMICA_RESULTS_DIR:-/scratch/$USER/amica_mem}}/mem_recheck"
mkdir -p "$AMICA_COMPARATOR_RESULTS"

echo "=== memory re-check (T=$AMICA_THREADS): ds004505 sub-0${SUBJECT}, 64 components, 60 iterations ==="
srun --cpu-bind=cores python ../comparator/implementation_perf.py \
    --dataset ds004505 \
    --subject "$SUBJECT" \
    --input-level "${AMICA_INPUT_LEVEL:-bids}" \
    --n-components 64 \
    --max-iter 60 \
    --amica-device cpu --competitor-device cpu \
    --amica-chunk-size auto \
    --out-tag "mem_recheck/sub-0${SUBJECT}" \
    --skip amica_python_numpy pyamica_torch scott_huberty_torch scott_huberty_torch_daarem pamica_torch

echo "=== DONE sub-0${SUBJECT}. Results under $AMICA_COMPARATOR_RESULTS/ ==="
