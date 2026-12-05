#!/bin/bash
# Whole-node CPU interference check at 8 fits/node (1 per NUMA domain, NUMA 0-7)
# with reordered 'alone' rounds putting CCD 0 LAST (target CCDs: 10, 20, 0).
#
# Purpose (follow-up to Stage 2 job 8602022):
#   * Stage 2 showed uneven slowdowns at 24/node (JAX 1.37x, NumPy 1.03x, Fortran 1.37x,
#     pyamica 1.54x). Packing 8/node (1 CCD per 24-core NUMA domain, leaving 2 CCDs idle
#     per NUMA domain) gives every run its own dedicated DDR5 memory controller.
#   * Reordering target CCDs to 10 -> 20 -> 0 (NUMA 3 S0 -> NUMA 6 S1 -> NUMA 0 S0)
#     distinguishes any CCD 0 / NUMA 0 hardware effect from a round-0 warm-up effect.
#   * Same 4 implementations (amica_python_jax_chunked, amica_python_numpy, pyamica_torch,
#     fortran_amica17), ds004505 sub-01, 64 PCs, max_iter=50, n=3 rounds.
#   * Keeps exact a674371 process-group teardown (start_new_session + killpg + ESRCH)
#     and pre_run_process_check / post_cleanup_process_check guards.
#   * DO NOT SUBMIT until Hamza approves (sbatch --test-only only).
#
#SBATCH --job-name=amica_interf_numa8
#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --exclude=fc30620
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=192
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
set -o pipefail

cd "$SLURM_SUBMIT_DIR"          # benchmark/cc_benchmark/
REPO_ROOT="${REPO_ROOT:-$(cd "$SLURM_SUBMIT_DIR/../.." && pwd)}"
export AMICA_BENCH_VENV="${AMICA_BENCH_VENV:-$REPO_ROOT/.venv_fir_cuda129_0820572}"
source fir_env.sh || exit 1
export AMICA_PYTHON_VENV="${AMICA_PYTHON_VENV:-$AMICA_BENCH_VENV/bin/python}"

if [ -z "${COMPETITORS_VENV:-}" ]; then
    if [ -x "$REPO_ROOT/.venv_competitors/bin/python" ]; then
        COMPETITORS_VENV="$REPO_ROOT/.venv_competitors/bin/python"
    else
        COMPETITORS_VENV="/scratch/$USER/jamica/.venv_competitors/bin/python"
    fi
fi
export COMPETITORS_VENV
STRICT_FLAG="--strict"
[ "${AMICA_ALLOW_STACK_DRIFT:-0}" = "1" ] && STRICT_FLAG=""
[ -x "$COMPETITORS_VENV" ] && "$COMPETITORS_VENV" "$SLURM_SUBMIT_DIR/check_env.py" verify --venv competitors $STRICT_FLAG || exit 1
source "$SLURM_SUBMIT_DIR/assert_jamica.sh" || exit 1

export AMICA17_BIN="${AMICA17_BIN:-$REPO_ROOT/fortran/amica17}"
[ -x "$AMICA17_BIN" ] || { echo "FATAL: no Fortran binary at $AMICA17_BIN" >&2; exit 1; }
AMICA17_SHA_EXPECTED="${AMICA17_SHA_EXPECTED:-$("$AMICA_PYTHON_VENV" "$SLURM_SUBMIT_DIR/check_env.py" fortran-sha)}"
export AMICA17_SHA_EXPECTED
_sha=$(sha256sum "$AMICA17_BIN" | awk '{print $1}')
[ "$_sha" = "$AMICA17_SHA_EXPECTED" ] || { echo "FATAL: $AMICA17_BIN sha mismatch" >&2; exit 1; }
module load openmpi/4.1.5 flexiblas 2>/dev/null || true

export AMICA_THREADS="${AMICA_THREADS:-8}"
export AMICA_DISABLE_EARLYSTOP="${AMICA_DISABLE_EARLYSTOP:-1}"
export GNU_TIME_BIN="${GNU_TIME_BIN:-/usr/bin/time}"
export OMP_NUM_THREADS="${AMICA_THREADS}"
export MKL_NUM_THREADS="${AMICA_THREADS}"
export OPENBLAS_NUM_THREADS="${AMICA_THREADS}"
export BLIS_NUM_THREADS="${AMICA_THREADS}"
export FLEXIBLAS_NUM_THREADS="${AMICA_THREADS}"

echo "=== lscpu ==="
lscpu || true
echo "=== numactl -H ==="
numactl -H || true

OUT_DIR="${AMICA_INTERF_DIR:-${AMICA_MEM_RESULTS:-/scratch/$USER/amica_mem}/interference/cpu_numa8_ccd0last}"
mkdir -p "$OUT_DIR"
IMPLS="${INTERF_IMPLS:-amica_python_jax_chunked,amica_python_numpy,pyamica_torch,fortran_amica17}"
LOADS="${INTERF_LOADS:-alone,numa_packed}"
TARGET_SLOTS="${INTERF_TARGET_SLOTS:-10,20,0}"

echo "=== fir CPU 8/node (1-per-NUMA) interference check (n=${INTERF_REPEATS:-3}, T=$AMICA_THREADS, loads=$LOADS, target_slots=$TARGET_SLOTS [CCD 0 last]) ==="
python "$SLURM_SUBMIT_DIR/interference_check.py" \
    --mode cpu \
    --impls "$IMPLS" \
    --loads "$LOADS" \
    --threads "$AMICA_THREADS" \
    --target-slots "$TARGET_SLOTS" \
    --dataset "${AMICA_MEM_DATASET:-ds004505}" \
    --subject "${AMICA_MEM_SUBJECT:-1}" \
    --input-level "${AMICA_INPUT_LEVEL:-bids}" \
    --n-components "${AMICA_MEM_NCOMP:-64}" \
    --max-iter "${INTERF_MAX_ITER:-50}" \
    --n-repeats "${INTERF_REPEATS:-3}" \
    --out-dir "$OUT_DIR"

echo "=== DONE. Summary: $OUT_DIR/interference_summary.json ==="
