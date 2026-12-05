#!/bin/bash
# All-implementation CPU block-size sweep on fir (Decision D3 / R1-04 / R1-17).
#
# Runs ALL implementations (jamica, pAMICA, pyamica, amica-python EM + DAAREM,
# Fortran AMICA 1.7) on the EXACT SAME fir hardware, locked stack (pins.toml),
# and matched AMICA_THREADS (8 cores, NO --exclusive whole-node billing).
# NEVER splices archived Narval (Zen 2) competitor timings against fir (Zen 5).
#
# Deterministic 8-subject length-stratified cohort (matching D10):
#   ds004505 subjects sorted ascending by n_samples @ 250 Hz, evenly-spaced
#   quantile ranks round(linspace(0, 24, 8)) = [0, 3, 7, 10, 14, 17, 21, 24] ->
#   sub-01 (785k min), sub-05 (1.04M), sub-03 (1.10M), sub-22 (1.11M),
#   sub-13 (1.12M), sub-10 (1.14M), sub-18 (1.16M), sub-02 (1.36M max).
#
# Cost reduction (R1-17): drops --exclusive (192-core whole-node billing) and
# scopes 25 -> 8 stratified subjects while running ALL implementations on fir
# (~192 core-h vs 11,200 core-h previously = ~11,008 core-h saved).
#
#SBATCH --job-name=jamica_sweep_cpu
#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --exclude=fc30620
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=08:00:00
#SBATCH --array=1,2,3,5,10,13,18,22
#SBATCH --output=%x-%A_%a.out
#SBATCH --error=%x-%A_%a.err
set -o pipefail

cd "$SLURM_SUBMIT_DIR"          # benchmark/cc_benchmark/sweep/
source ../fir_env.sh || exit 1
REPO_ROOT="${REPO_ROOT:-$(cd "$SLURM_SUBMIT_DIR/../../.." && pwd)}"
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
"$COMPETITORS_VENV" "$SLURM_SUBMIT_DIR/../check_env.py" verify --venv competitors $STRICT_FLAG || exit 1
"$PAMICA_VENV"      "$SLURM_SUBMIT_DIR/../check_env.py" verify --venv pamica      $STRICT_FLAG || exit 1
source ../assert_jamica.sh || exit 1

export AMICA_THREADS="${AMICA_THREADS:-${SLURM_CPUS_PER_TASK:-8}}"
export AMICA_DISABLE_EARLYSTOP="${AMICA_DISABLE_EARLYSTOP:-1}"

# Fortran AMICA 1.7 reference binary (verified against pins.toml SHA-256).
export AMICA17_BIN="${AMICA17_BIN:-$REPO_ROOT/fortran/amica17}"
AMICA17_SHA_EXPECTED="${AMICA17_SHA_EXPECTED:-$("$AMICA_PYTHON_VENV" "$SLURM_SUBMIT_DIR/../check_env.py" fortran-sha)}"
export AMICA17_SHA_EXPECTED
if [ -x "${AMICA17_BIN}" ]; then
    _sha=$(sha256sum "$AMICA17_BIN" | awk '{print $1}')
    if [ "$_sha" != "$AMICA17_SHA_EXPECTED" ]; then
        echo "FATAL: $AMICA17_BIN has sha $_sha, expected $AMICA17_SHA_EXPECTED (pins.toml)" >&2
        exit 1
    fi
    module load openmpi/4.1.5 flexiblas 2>/dev/null || true
    export GNU_TIME_BIN="${GNU_TIME_BIN:-/usr/bin/time}"
else
    echo "FATAL: no Fortran binary at $AMICA17_BIN" >&2
    exit 1
fi

echo "node: $(hostname)  cpus: ${SLURM_CPUS_PER_TASK}  AMICA_THREADS: ${AMICA_THREADS}  mem: $(free -g | awk '/Mem:/{print $2}') GB"

export SWEEP_RESULTS_DIR="${SWEEP_RESULTS_DIR:-/scratch/$USER/jamica_fir_sweep}"
mkdir -p "$SWEEP_RESULTS_DIR"
SWEEP_IMPLS="${SWEEP_IMPLS:-jamica,pamica,pyamica,scott_huberty,scott_huberty_daarem,fortran}"

echo "=== CPU block-size sweep (fir, T=$AMICA_THREADS, impls=$SWEEP_IMPLS): ds004505 sub-$SLURM_ARRAY_TASK_ID ==="
srun --cpu-bind=cores python chunk_sweep_cell.py \
    --dataset ds004505 --subject "$SLURM_ARRAY_TASK_ID" --input-level "${AMICA_INPUT_LEVEL:-bids}" \
    --n-components 64 --device cpu --max-iter 250 \
    --impls "$SWEEP_IMPLS" \
    --chunks 1024,4096,16384,65536,262144,524288,1048576,full \
    --ladder-iters 50,100,500 --ladder-chunk 65536 \
    --out-root "$SWEEP_RESULTS_DIR" --skip-existing
echo "=== DONE sub-$SLURM_ARRAY_TASK_ID. Cells under $SWEEP_RESULTS_DIR/cpu/ ==="
