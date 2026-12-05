#!/bin/bash
# Whole-node CPU interference check on fir (alone vs 24-CCD fully packed, n=3).
#
# Runs ONE target implementation (default: amica_python_jax_chunked; override via
# INTERF_IMPL) alone on an exclusive fir node vs in the exact same CCD while all
# other 23 CCDs (T=8; or 47 half-CCDs at T=4) simultaneously execute matched AMICA
# fits. Interleaved paired replicates (alone_r0, packed_r0, ..., alone_r2, packed_r2)
# with target CCD rotated across rounds (CCDs 0, 5, 10 -> cores 0-7, 40-47, 80-87).
#
#SBATCH --job-name=amica_interf_cpu
#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --exclude=fc30620
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=01:30:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
set -o pipefail

cd "$SLURM_SUBMIT_DIR"          # benchmark/cc_benchmark/
source fir_env.sh || exit 1

REPO_ROOT="${REPO_ROOT:-$(cd "$SLURM_SUBMIT_DIR/../.." && pwd)}"
export AMICA_PYTHON_VENV="${AMICA_PYTHON_VENV:-${AMICA_BENCH_VENV:-$REPO_ROOT/.venv_fir_cuda129}/bin/python}"
source "$SLURM_SUBMIT_DIR/assert_jamica.sh" || exit 1

export AMICA_THREADS="${AMICA_THREADS:-8}"
export AMICA_DISABLE_EARLYSTOP="${AMICA_DISABLE_EARLYSTOP:-1}"
export GNU_TIME_BIN="${GNU_TIME_BIN:-/usr/bin/time}"

OUT_DIR="${AMICA_INTERF_DIR:-${AMICA_MEM_RESULTS:-/scratch/$USER/amica_mem}/interference/cpu_T${AMICA_THREADS}}"
mkdir -p "$OUT_DIR"

echo "=== fir CPU alone-vs-packed interference check (n=3, T=${AMICA_THREADS}) ==="
echo "node: $(hostname)  cores: $(nproc)  impl: ${INTERF_IMPL:-amica_python_jax_chunked}  out: $OUT_DIR"

python "$SLURM_SUBMIT_DIR/interference_check.py" \
    --mode cpu \
    --impl "${INTERF_IMPL:-amica_python_jax_chunked}" \
    --dataset "${AMICA_MEM_DATASET:-ds004505}" \
    --subject "${AMICA_MEM_SUBJECT:-1}" \
    --input-level "${AMICA_INPUT_LEVEL:-bids}" \
    --n-components "${AMICA_MEM_NCOMP:-64}" \
    --max-iter "${INTERF_MAX_ITER:-100}" \
    --n-repeats "${INTERF_REPEATS:-3}" \
    --threads "${AMICA_THREADS}" \
    --out-dir "$OUT_DIR"

echo "=== DONE. Summary: $OUT_DIR/interference_summary.json ==="
