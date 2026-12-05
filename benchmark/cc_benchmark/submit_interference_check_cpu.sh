#!/bin/bash
# Whole-node CPU interference check on fir (alone vs half-packed vs full-packed, n=3).
#
# Runs target AMICA implementation(s) (default: amica_python_jax_chunked,
# amica_python_numpy, pyamica_torch, fortran_amica17; override via INTERF_IMPLS)
# across 3 node loads (alone = 1/24 CCDs, half_packed = 12/24 CCDs, full_packed =
# 24/24 CCDs; override via INTERF_LOADS) on an exclusive 192-core fir node.
#
# Interleaved paired replicates (alone, half_packed, full_packed per round, n=3)
# rotate target CCD across both sockets (CCDs 0, 10, 20 -> cores 0-7 Socket 0,
# 80-87 Socket 0, 160-167 Socket 1). Every background peer runs the exact same
# implementation as the target.
# Process-group termination (start_new_session + killpg + wait-until-ESRCH) and
# pre-alone stray-runner process verification guarantee zero orphan peer carryover.
#
#SBATCH --job-name=amica_interf_cpu
#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --exclude=fc30620
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=192
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=03:00:00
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
if [ -z "${PAMICA_VENV:-}" ]; then
    if [ -x "$REPO_ROOT/.venv_pamica/bin/python" ]; then
        PAMICA_VENV="$REPO_ROOT/.venv_pamica/bin/python"
    else
        PAMICA_VENV="/scratch/$USER/jamica-benchmark/.venv_pamica/bin/python"
    fi
fi
export PAMICA_VENV

STRICT_FLAG="--strict"
[ "${AMICA_ALLOW_STACK_DRIFT:-0}" = "1" ] && STRICT_FLAG=""
[ -x "$COMPETITORS_VENV" ] && "$COMPETITORS_VENV" "$SLURM_SUBMIT_DIR/check_env.py" verify --venv competitors $STRICT_FLAG || exit 1
source "$SLURM_SUBMIT_DIR/assert_jamica.sh" || exit 1

export AMICA_THREADS="${AMICA_THREADS:-8}"
export AMICA_DISABLE_EARLYSTOP="${AMICA_DISABLE_EARLYSTOP:-1}"
export GNU_TIME_BIN="${GNU_TIME_BIN:-/usr/bin/time}"
# Keep preprocessing thread count bounded rather than inheriting SLURM_CPUS_PER_TASK=192.
export OMP_NUM_THREADS="${AMICA_THREADS}"
export MKL_NUM_THREADS="${AMICA_THREADS}"
export OPENBLAS_NUM_THREADS="${AMICA_THREADS}"
export BLIS_NUM_THREADS="${AMICA_THREADS}"
export FLEXIBLAS_NUM_THREADS="${AMICA_THREADS}"

IMPLS="${INTERF_IMPLS:-amica_python_jax_chunked,amica_python_numpy,pyamica_torch,fortran_amica17}"
LOADS="${INTERF_LOADS:-alone,half_packed,full_packed}"
TARGET_SLOTS="${INTERF_TARGET_SLOTS:-0,10,20}"

# Fortran AMICA 1.7 reference binary (verified against pins.toml SHA-256).
export AMICA17_BIN="${AMICA17_BIN:-$REPO_ROOT/fortran/amica17}"
if [ -x "${AMICA17_BIN}" ]; then
    AMICA17_SHA_EXPECTED="${AMICA17_SHA_EXPECTED:-$("$AMICA_PYTHON_VENV" "$SLURM_SUBMIT_DIR/check_env.py" fortran-sha)}"
    export AMICA17_SHA_EXPECTED
    _sha=$(sha256sum "$AMICA17_BIN" | awk '{print $1}')
    if [ "$_sha" != "$AMICA17_SHA_EXPECTED" ]; then
        echo "FATAL: $AMICA17_BIN has sha $_sha, expected $AMICA17_SHA_EXPECTED (pins.toml)" >&2
        exit 1
    fi
    echo "Fortran reference binary verified: $AMICA17_BIN (sha ${_sha:0:12}...)"
    module load openmpi/4.1.5 flexiblas 2>/dev/null || true
elif [[ "$IMPLS" == *"fortran"* ]]; then
    echo "FATAL: fortran requested in INTERF_IMPLS=$IMPLS but no binary at $AMICA17_BIN" >&2
    exit 1
fi

OUT_DIR="${AMICA_INTERF_DIR:-${AMICA_MEM_RESULTS:-/scratch/$USER/amica_mem}/interference/cpu_T${AMICA_THREADS}}"
mkdir -p "$OUT_DIR"

echo "=== fir CPU interference check (n=${INTERF_REPEATS:-3}, T=${AMICA_THREADS}, loads=${LOADS}, target_slots=${TARGET_SLOTS}) ==="
echo "node: $(hostname)  cores_visible: $(nproc)  cores_node: $(nproc --all)  slurm_cpus: ${SLURM_CPUS_ON_NODE:-?}  impls: ${IMPLS}  out: $OUT_DIR"
echo "=== lscpu ==="
lscpu || true
echo "=== numactl -H ==="
numactl -H || true

python "$SLURM_SUBMIT_DIR/interference_check.py" \
    --mode cpu \
    --impls "$IMPLS" \
    --loads "$LOADS" \
    --target-slots "$TARGET_SLOTS" \
    --dataset "${AMICA_MEM_DATASET:-ds004505}" \
    --subject "${AMICA_MEM_SUBJECT:-1}" \
    --input-level "${AMICA_INPUT_LEVEL:-bids}" \
    --n-components "${AMICA_MEM_NCOMP:-64}" \
    --max-iter "${INTERF_MAX_ITER:-50}" \
    --n-repeats "${INTERF_REPEATS:-3}" \
    --threads "${AMICA_THREADS}" \
    --out-dir "$OUT_DIR"

echo "=== DONE. Summary: $OUT_DIR/interference_summary.json ==="
