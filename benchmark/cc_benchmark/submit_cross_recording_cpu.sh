#!/bin/bash
# Cross-implementation agreement on the two replication recordings (Supplementary
# Table S5), CPU half: every implementation fits the same PCA-projected recording
# for 100 iterations with early stopping disabled (R1-10) and shared initial W_0=I
# where supported (Decision 3, --agreement-mode).
#
#   task 0: ds004504 sub-37, 15 components (19-channel eyes-closed rest)
#   task 1: ds004621 sub-01, 64 components (127-channel eyes-open rest)
#
# R1-03: amica_python_jax is NOT skipped so the unchunked JAX-CPU reference exists
# for make_tab_cross_recording.py.
#
#SBATCH --job-name=jamica_crossrec_cpu
#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --exclude=fc30620
#SBATCH --time=04:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --array=0-1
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

case "$SLURM_ARRAY_TASK_ID" in
    0) DS=ds004504; SUBJ=37; NCOMP=15 ;;
    1) DS=ds004621; SUBJ=1;  NCOMP=64 ;;
    *) echo "FATAL: unexpected array index $SLURM_ARRAY_TASK_ID" >&2; exit 1 ;;
esac

export AMICA_COMPARATOR_RESULTS="${CROSSREC_RESULTS_DIR:-/scratch/$USER/jamica_v030/cross_recording}/$DS"
mkdir -p "$AMICA_COMPARATOR_RESULTS"

FORTRAN_OPT=""
if [ "${CROSSREC_FORTRAN:-1}" = "1" ]; then
    export AMICA17_BIN="${AMICA17_BIN:-$SLURM_SUBMIT_DIR/../../fortran/amica17}"
    AMICA17_SHA_EXPECTED="${AMICA17_SHA_EXPECTED:-$("$AMICA_PYTHON_VENV" "$SLURM_SUBMIT_DIR/check_env.py" fortran-sha)}"
    export AMICA17_SHA_EXPECTED
    if [ -x "${AMICA17_BIN}" ]; then
        _sha=$(sha256sum "$AMICA17_BIN" | awk '{print $1}')
        if [ "$_sha" != "$AMICA17_SHA_EXPECTED" ]; then
            echo "FATAL: $AMICA17_BIN has sha $_sha, expected $AMICA17_SHA_EXPECTED (pins.toml)" >&2
            exit 1
        fi
        echo "Fortran reference binary verified: $AMICA17_BIN (sha ${_sha:0:12})"
        module load openmpi/4.1.5 flexiblas 2>/dev/null || true
        export GNU_TIME_BIN="${GNU_TIME_BIN:-/usr/bin/time}"
        FORTRAN_OPT="--include-fortran"
    else
        echo "FATAL: no Fortran binary at $AMICA17_BIN (build it with fortran/build.sh first)" >&2
        exit 1
    fi
fi

echo "=== cross-recording agreement (CPU, T=$AMICA_THREADS): $DS sub-$SUBJ, $NCOMP components, 100 iterations ==="
srun --cpu-bind=cores python ../comparator/implementation_perf.py \
    --dataset "$DS" --subject "$SUBJ" --input-level bids \
    --n-components "$NCOMP" --max-iter 100 \
    --amica-device cpu --competitor-device cpu \
    --amica-chunk-size auto \
    --agreement-mode \
    --out-tag cpu \
    $FORTRAN_OPT \
    --skip amica_python_numpy

echo "=== DONE $DS. Results under $AMICA_COMPARATOR_RESULTS/cpu/ ==="
