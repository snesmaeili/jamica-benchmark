#!/bin/bash
# Cross-implementation MEMORY comparison — CPU peak RSS (standalone capsule,
# whole-node packed on fir).
#
# DEPRECATION NOTE (R1-17): For the Core Paper Campaign on fir, this standalone
# job is REDUNDANT with `submit_iter_curve_cpu.sh` (its `iter100` task already
# produces the exact same CPU RSS comparison fixture across all implementations,
# saving 6.15 core-h). Kept functional for ad-hoc standalone memory checks only.
#
#SBATCH --job-name=amica_mem_compare
#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --exclude=fc30620
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
set -o pipefail

cd "$SLURM_SUBMIT_DIR"          # benchmark/cc_benchmark/
source fir_env.sh || exit 1
REPO_ROOT="$(cd "$SLURM_SUBMIT_DIR/../.." && pwd)"
export AMICA_PYTHON_VENV="${AMICA_PYTHON_VENV:-${AMICA_BENCH_VENV:-$REPO_ROOT/.venv_fir_cuda129_ac8bbc3}/bin/python}"
source "$SLURM_SUBMIT_DIR/assert_jamica.sh" || exit 1

export AMICA_THREADS="${AMICA_THREADS:-8}"
export AMICA_DISABLE_EARLYSTOP="${AMICA_DISABLE_EARLYSTOP:-1}"
export GNU_TIME_BIN="${GNU_TIME_BIN:-/usr/bin/time}"

COMP_PY="${COMPETITORS_VENV:-$REPO_ROOT/.venv_competitors/bin/python}"
PAM_PY="${PAMICA_VENV:-$REPO_ROOT/.venv_pamica/bin/python}"
export COMPETITORS_VENV="$COMP_PY"
export PAMICA_VENV="$PAM_PY"

STRICT_FLAG="--strict"
[ "${AMICA_ALLOW_STACK_DRIFT:-0}" = "1" ] && STRICT_FLAG=""
for _pair in "competitors:$COMP_PY" "pamica:$PAM_PY"; do
    _venv="${_pair%%:*}"; _py="${_pair#*:}"
    if [ -x "$_py" ]; then
        "$_py" "$SLURM_SUBMIT_DIR/check_env.py" verify --venv "$_venv" $STRICT_FLAG \
            || { echo "FATAL: $_venv venv drifted from pins.toml" >&2; exit 1; }
    fi
done

[ -x "$COMP_PY" ] || \
  echo "WARN: $COMP_PY missing — run setup_competitors.sh; competitor impls will be skipped/error."

export AMICA_COMPARATOR_RESULTS="${AMICA_COMPARATOR_RESULTS:-${AMICA_MEM_RESULTS:-${AMICA_RESULTS_DIR:-/scratch/$USER/amica_mem}}/comparator/cpu}"
mkdir -p "$AMICA_COMPARATOR_RESULTS"

FORTRAN_OPT=""
export AMICA17_BIN="${AMICA17_BIN:-$SLURM_SUBMIT_DIR/../../fortran/amica17}"
if [ -x "${AMICA17_BIN}" ]; then
    AMICA17_SHA_EXPECTED="${AMICA17_SHA_EXPECTED:-$(python "$SLURM_SUBMIT_DIR/check_env.py" fortran-sha)}"
    export AMICA17_SHA_EXPECTED
    _sha=$(sha256sum "$AMICA17_BIN" | awk '{print $1}')
    if [ "$_sha" != "$AMICA17_SHA_EXPECTED" ]; then
        echo "FATAL: $AMICA17_BIN has sha $_sha, expected $AMICA17_SHA_EXPECTED (pins.toml)" >&2
        exit 1
    fi
    module load openmpi/4.1.5 flexiblas 2>/dev/null || true
    FORTRAN_OPT="--include-fortran"
    echo "Fortran amica17 verified ($AMICA17_BIN, sha ${_sha:0:12}...) -> including it."
else
    echo "Fortran amica17 not built / AMICA17_BIN unset -> skipping it (optional)."
fi

TAG_OPT=""; [ -n "${AMICA_MEM_TAG:-}" ] && TAG_OPT="--out-tag ${AMICA_MEM_TAG}"

echo "=== CPU memory comparison (T=$AMICA_THREADS): dataset=${AMICA_MEM_DATASET:-ds004505} subject=${AMICA_MEM_SUBJECT:-1} ==="
srun --nodes=1 --ntasks=1 --cpu-bind=cores python ../comparator/implementation_perf.py \
    --dataset "${AMICA_MEM_DATASET:-ds004505}" \
    --subject "${AMICA_MEM_SUBJECT:-1}" \
    --input-level "${AMICA_INPUT_LEVEL:-bids}" \
    --n-components "${AMICA_MEM_NCOMP:-64}" \
    --max-iter "${AMICA_MEM_ITER:-100}" \
    --amica-device cpu --competitor-device cpu \
    --amica-chunk-size "${AMICA_MEM_CHUNK:-auto}" \
    $FORTRAN_OPT $TAG_OPT \
    --skip scott_huberty_torch_daarem

echo "=== DONE. Results under $AMICA_COMPARATOR_RESULTS/ ==="
