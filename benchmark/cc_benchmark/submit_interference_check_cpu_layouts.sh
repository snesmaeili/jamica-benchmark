#!/bin/bash
# Whole-node CPU interference checks for sweep packing layouts (Review A, Decision 46).
# SEPARATE from submit_interference_check_cpu.sh (approved 8-core Stage 2 rerun untouched!).
#
# Two packed sweep layouts tested on exclusive 192-core fir nodes (--array=0-1):
#   * Task 0 (64-core sweep layout): alone (1/3) vs full_packed (3/3 runs/node, each
#     pinned to 8 whole CCDs: 0-63, 64-127, 128-191; rotating target slots 0,1,2 across
#     Socket 0 & Socket 1), n=3 rounds, max_iter=50, jamica JAX CPU + pyamica.
#   * Task 1 (single-threaded Fortran layout): alone (1/24) vs full_packed (24/24 CCDs,
#     T=1 with --ccd-stride 1 -> cores 0, 8, ..., 184; rotating target CCDs 0,10,20 across
#     Socket 0 & Socket 1), n=3 rounds, max_iter=50, fortran_amica17.
#
# Uses the exact same process-group teardown (start_new_session + killpg + wait-until-ESRCH)
# and pre-alone stray-runner guard as commit a674371. Do NOT submit until approved.
#
#SBATCH --job-name=amica_interf_layouts
#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --exclude=fc30620
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=192
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=03:00:00
#SBATCH --array=0-1
#SBATCH --output=%x-%A_%a.out
#SBATCH --error=%x-%A_%a.err
set -o pipefail

cd "$SLURM_SUBMIT_DIR"          # benchmark/cc_benchmark/
REPO_ROOT="${REPO_ROOT:-$(cd "$SLURM_SUBMIT_DIR/../.." && pwd)}"
export AMICA_BENCH_VENV="${AMICA_BENCH_VENV:-$REPO_ROOT/.venv_fir_cuda129_ac8bbc3}"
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

export AMICA_DISABLE_EARLYSTOP="${AMICA_DISABLE_EARLYSTOP:-1}"
export GNU_TIME_BIN="${GNU_TIME_BIN:-/usr/bin/time}"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 BLIS_NUM_THREADS=8 FLEXIBLAS_NUM_THREADS=8

echo "=== lscpu ==="
lscpu || true
echo "=== numactl -H ==="
numactl -H || true

BASE_OUT="${AMICA_INTERF_DIR:-${AMICA_MEM_RESULTS:-/scratch/$USER/amica_mem}/interference_layouts}"
MAX_ITER="${INTERF_LAYOUT_MAX_ITER:-50}"
REPS="${INTERF_REPEATS:-3}"

case "${SLURM_ARRAY_TASK_ID:-0}" in
    0)
        OUT_DIR="${BASE_OUT}/cpu_64core_3pernode"
        mkdir -p "$OUT_DIR"
        IMPLS="${INTERF_64C_IMPLS:-amica_python_jax_chunked,pyamica_torch}"
        echo "=== 64-core sweep interference check (alone vs 3/node, target_slots=0,1,2, max_iter=$MAX_ITER, n=$REPS) ==="
        python "$SLURM_SUBMIT_DIR/interference_check.py" \
            --mode cpu \
            --impls "$IMPLS" \
            --loads "alone,full_packed" \
            --threads 64 \
            --target-slots "0,1,2" \
            --dataset "${AMICA_MEM_DATASET:-ds004505}" \
            --subject "${AMICA_MEM_SUBJECT:-1}" \
            --input-level "${AMICA_INPUT_LEVEL:-bids}" \
            --n-components "${AMICA_MEM_NCOMP:-64}" \
            --max-iter "$MAX_ITER" \
            --warmup \
            --warmup-iters "${INTERF_WARMUP_ITERS:-5}" \
            --n-repeats "$REPS" \
            --out-dir "$OUT_DIR"
        ;;
    1)
        export AMICA17_BIN="${AMICA17_BIN:-$REPO_ROOT/fortran/amica17}"
        [ -x "$AMICA17_BIN" ] || { echo "FATAL: no Fortran binary at $AMICA17_BIN" >&2; exit 1; }
        AMICA17_SHA_EXPECTED="${AMICA17_SHA_EXPECTED:-$("$AMICA_PYTHON_VENV" "$SLURM_SUBMIT_DIR/check_env.py" fortran-sha)}"
        export AMICA17_SHA_EXPECTED
        _sha=$(sha256sum "$AMICA17_BIN" | awk '{print $1}')
        [ "$_sha" = "$AMICA17_SHA_EXPECTED" ] || { echo "FATAL: $AMICA17_BIN sha mismatch" >&2; exit 1; }
        module load openmpi/4.1.5 flexiblas 2>/dev/null || true

        OUT_DIR="${BASE_OUT}/fortran_1core_24pernode"
        mkdir -p "$OUT_DIR"
        echo "=== Single-threaded Fortran interference check (alone vs 24/node, 1/CCD, target_slots=0,10,20, max_iter=$MAX_ITER, n=$REPS) ==="
        python "$SLURM_SUBMIT_DIR/interference_check.py" \
            --mode cpu \
            --impls "fortran_amica17" \
            --loads "alone,full_packed" \
            --threads 1 \
            --ccd-stride 1 \
            --target-slots "0,10,20" \
            --dataset "${AMICA_MEM_DATASET:-ds004505}" \
            --subject "${AMICA_MEM_SUBJECT:-1}" \
            --input-level "${AMICA_INPUT_LEVEL:-bids}" \
            --n-components "${AMICA_MEM_NCOMP:-64}" \
            --max-iter "$MAX_ITER" \
            --warmup \
            --warmup-iters "${INTERF_WARMUP_ITERS:-5}" \
            --n-repeats "$REPS" \
            --out-dir "$OUT_DIR"
        ;;
    *)
        echo "FATAL: unexpected SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID}" >&2
        exit 1
        ;;
esac

echo "=== DONE layout interference check task ${SLURM_ARRAY_TASK_ID:-0}. Results under $OUT_DIR ==="
