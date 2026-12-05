#!/bin/bash
# Whole-node GPU interference check on TamIA (alone vs 4-GPU fully packed, n=3).
#
# Runs ONE target implementation (default: amica_python_jax_chunked; override via
# INTERF_IMPL) alone on a 4x H100 TamIA node vs on the exact same GPU + 12 CPUs
# while the other 3 GPUs simultaneously execute matched AMICA fits. Interleaved
# paired replicates (alone_r0, packed_r0, ..., alone_r2, packed_r2) rotating the
# target GPU across rounds (GPU 0/cores 0-11, GPU 1/12-23, GPU 2/24-35).
# All caches live in $SLURM_TMPDIR; XLA_PYTHON_CLIENT_PREALLOCATE=false is set.
#
#SBATCH --job-name=amica_interf_gpu
#SBATCH --account=aip-kjerbi
#SBATCH --partition=gpubase_bynode_b1
# GPU allocation: whole-node 4x H100 SXM 80GB on TamIA (aip-kjerbi, gpubase_bynode_b1, 1 GPU + 12 CPUs per run).
#SBATCH --nodes=1
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=48
#SBATCH --time=01:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
set -o pipefail

cd "$SLURM_SUBMIT_DIR"          # benchmark/cc_benchmark/
source tamia_env.sh || exit 1

REPO_ROOT="${REPO_ROOT:-$(cd "$SLURM_SUBMIT_DIR/../.." && pwd)}"
export AMICA_PYTHON_VENV="${AMICA_PYTHON_VENV:-${AMICA_BENCH_VENV}/bin/python}"
source "$SLURM_SUBMIT_DIR/assert_jamica.sh" || exit 1

export AMICA_DISABLE_EARLYSTOP="${AMICA_DISABLE_EARLYSTOP:-1}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false

OUT_DIR="${AMICA_INTERF_DIR:-${AMICA_MEM_RESULTS:-/project/aip-kjerbi/$USER/amica_mem}/interference/gpu_tamia}"
mkdir -p "$OUT_DIR"

echo "=== TamIA GPU alone-vs-packed interference check (n=3, 4x H100) ==="
echo "node: $(hostname)  impl: ${INTERF_IMPL:-amica_python_jax_chunked}  SLURM_TMPDIR: ${SLURM_TMPDIR:-unset}  out: $OUT_DIR"
nvidia-smi --query-gpu=index,name,memory.used,memory.total,compute_mode --format=csv,noheader || true

CACHED_ARGS=()
if [ -n "${INTERF_CACHED_INPUT:-}" ]; then
    CACHED_ARGS+=(--cached-input "$INTERF_CACHED_INPUT")
fi

python "$SLURM_SUBMIT_DIR/interference_check.py" \
    --mode gpu \
    --impl "${INTERF_IMPL:-amica_python_jax_chunked}" \
    --dataset "${AMICA_MEM_DATASET:-ds004505}" \
    --subject "${AMICA_MEM_SUBJECT:-1}" \
    --input-level "${AMICA_INPUT_LEVEL:-bids}" \
    --n-components "${AMICA_MEM_NCOMP:-64}" \
    --max-iter "${INTERF_MAX_ITER:-500}" \
    --n-repeats "${INTERF_REPEATS:-3}" \
    --n-gpus 4 \
    --total-cores 48 \
    --out-dir "$OUT_DIR" \
    "${CACHED_ARGS[@]}"

echo "=== DONE. Summary: $OUT_DIR/interference_summary.json ==="
