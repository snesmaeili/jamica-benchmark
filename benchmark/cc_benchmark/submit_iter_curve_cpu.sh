#!/bin/bash
# Cluster CPU: runtime as a function of iteration count, every implementation.
#
# Fixed-iteration timing campaign (Decision 7 / R1-10): AMICA_DISABLE_EARLYSTOP=1
# forces every implementation (including Fortran minlrate/min_grad_norm and
# pAMICA keep_best=False) to execute exact iteration caps {100, 400, 700, 1000}.
# Repeats across AMICA_SEEDS (default 0,1,2 per R1-14) enable OLS slope +/- SE/95% CI
# and across-round median/IQR. Also supplies the canonical CPU memory fixture at
# iter100 (retiring redundant submit_mem_compare.sh, R1-17).
#
#SBATCH --job-name=amica_iter_curve_cpu
#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --exclude=fc30620
#SBATCH --time=12:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --array=0-6
#SBATCH --output=%x-%A_%a.out
#SBATCH --error=%x-%A_%a.err
set -o pipefail

cd "$SLURM_SUBMIT_DIR"          # benchmark/cc_benchmark/
source fir_env.sh || exit 1

REPO_ROOT="${REPO_ROOT:-$(cd "$SLURM_SUBMIT_DIR/../.." && pwd)}"
export AMICA_PYTHON_VENV="${AMICA_PYTHON_VENV:-${AMICA_BENCH_VENV:-$REPO_ROOT/.venv_fir_cuda129}/bin/python}"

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
for _v in "$AMICA_PYTHON_VENV" "$COMPETITORS_VENV" "$PAMICA_VENV"; do
    [ -x "$_v" ] || { echo "FATAL: no interpreter at $_v" >&2; exit 1; }
done

STRICT_FLAG="--strict"
[ "${AMICA_ALLOW_STACK_DRIFT:-0}" = "1" ] && STRICT_FLAG=""
"$COMPETITORS_VENV" "$SLURM_SUBMIT_DIR/check_env.py" verify --venv competitors $STRICT_FLAG || exit 1
"$PAMICA_VENV"      "$SLURM_SUBMIT_DIR/check_env.py" verify --venv pamica      $STRICT_FLAG || exit 1
source "$SLURM_SUBMIT_DIR/assert_jamica.sh" || exit 1

export AMICA_THREADS="${AMICA_THREADS:-${SLURM_CPUS_PER_TASK:-8}}"
export AMICA_DISABLE_EARLYSTOP="${AMICA_DISABLE_EARLYSTOP:-1}"

ALL_IMPLS=(amica_python_jax amica_python_jax_chunked pamica_torch \
           scott_huberty_torch scott_huberty_torch_daarem pyamica_torch fortran_amica17)
KEEP="${ALL_IMPLS[$SLURM_ARRAY_TASK_ID]}"

SKIP="amica_python_numpy"
for impl in "${ALL_IMPLS[@]}"; do
    [ "$impl" = "$KEEP" ] && continue
    [ "$impl" = "fortran_amica17" ] && continue
    SKIP="$SKIP $impl"
done

FORTRAN_OPT=""
if [ "$KEEP" = "fortran_amica17" ]; then
    export AMICA17_BIN="${AMICA17_BIN:-$SLURM_SUBMIT_DIR/../../fortran/amica17}"
    AMICA17_SHA_EXPECTED="${AMICA17_SHA_EXPECTED:-$("$AMICA_PYTHON_VENV" "$SLURM_SUBMIT_DIR/check_env.py" fortran-sha)}"
    export AMICA17_SHA_EXPECTED
    if [ -x "${AMICA17_BIN}" ]; then
        _sha=$(sha256sum "$AMICA17_BIN" | awk '{print $1}')
        if [ "$_sha" != "$AMICA17_SHA_EXPECTED" ]; then
            echo "FATAL: $AMICA17_BIN has sha $_sha, expected $AMICA17_SHA_EXPECTED (pins.toml)" >&2
            exit 1
        fi
        echo "Fortran reference binary verified: $AMICA17_BIN (sha ${_sha:0:12}...)"
        module load openmpi/4.1.5 flexiblas 2>/dev/null || true
        export GNU_TIME_BIN="${GNU_TIME_BIN:-/usr/bin/time}"
        FORTRAN_OPT="--include-fortran"
    else
        echo "FATAL: no Fortran binary at $AMICA17_BIN" >&2
        exit 1
    fi
fi

export MNE_DATASETS_SAMPLE_PATH="${MNE_DATASETS_SAMPLE_PATH:-$HOME/mne_data}"
export AMICA_ITER_TAG="${AMICA_ITER_TAG:-itercurve_cpu}"
export AMICA_COMPARATOR_RESULTS="${AMICA_MEM_RESULTS:-${AMICA_RESULTS_DIR:-/scratch/$USER/amica_mem}}/itercurve/${AMICA_ITER_TAG}"
mkdir -p "$AMICA_COMPARATOR_RESULTS"

SEEDS="${AMICA_SEEDS:-0,1,2}"
ITERS="${AMICA_ITERS:-100 400 700 1000}"

echo "=== task $SLURM_ARRAY_TASK_ID: $KEEP (T=$AMICA_THREADS, seeds=$SEEDS, skipping: $SKIP) ==="
python -c "import sys; print('python:', sys.executable, sys.version.split()[0])"

for IT in $ITERS; do
    echo "--- $KEEP @ max_iter=$IT (seeds=$SEEDS) ---"
    srun --cpu-bind=cores python ../comparator/implementation_perf.py \
        --dataset "${AMICA_MEM_DATASET:-ds004505}" \
        --subject "${AMICA_MEM_SUBJECT:-1}" \
        --input-level "${AMICA_INPUT_LEVEL:-bids}" \
        --n-components "${AMICA_MEM_NCOMP:-64}" \
        --max-iter "$IT" \
        --seeds "$SEEDS" \
        --execution-order interleaved \
        --amica-device cpu --competitor-device cpu \
        --amica-chunk-size "${AMICA_MEM_CHUNK:-auto}" \
        $FORTRAN_OPT \
        --out-tag "${AMICA_ITER_TAG}/iter${IT}" \
        --skip $SKIP
done

echo "=== DONE ($KEEP, C=${AMICA_MEM_NCOMP:-64}). Results under $AMICA_COMPARATOR_RESULTS/ ==="
