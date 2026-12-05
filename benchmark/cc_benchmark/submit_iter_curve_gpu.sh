#!/bin/bash
# Cluster GPU: runtime as a function of iteration count, every GPU-capable
# implementation.
#
# Fixed-iteration timing campaign (R1-08, R1-10, R1-14):
#   * Four iteration caps {100, 400, 700, 1000} with AMICA_DISABLE_EARLYSTOP=1
#     and r=3 interleaved repeats (AMICA_SEEDS=0,1,2) so steady-state ms/iter
#     comes from OLS slope +/- SE/95% CI, cleanly separating fixed JIT/init
#     intercept from per-iteration cost without a dead subprocess warm-up (R1-08).
#   * NVML whole-GPU peak + framework allocator peak recorded side-by-side
#     (Decision 9); iter100 also supplies the canonical GPU memory fixture (R1-17).
#
#SBATCH --job-name=amica_iter_curve_gpu
#SBATCH --account=def-kjerbi_gpu
# Partition auto-selected by fir scheduler (04:00:00 exceeds gpubase_bygpu_b1 3h cap).
# GPU allocation: full H100 for uncontended paper timing (smoke jobs use 3g.40gb MIG slice).
#SBATCH --gres=gpu:h100:1
#SBATCH --time=04:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --array=0-3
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

export AMICA_DISABLE_EARLYSTOP="${AMICA_DISABLE_EARLYSTOP:-1}"

ITERS=(100 400 700 1000)
IT="${ITERS[$SLURM_ARRAY_TASK_ID]}"
SEEDS="${AMICA_SEEDS:-0,1,2}"

export AMICA_COMPARATOR_RESULTS="${AMICA_MEM_RESULTS:-${AMICA_RESULTS_DIR:-/scratch/$USER/amica_mem}}/itercurve/gpu"
mkdir -p "$AMICA_COMPARATOR_RESULTS"

echo "=== GPU iteration curve: max_iter=$IT (seeds=$SEEDS, interleaved) ==="
nvidia-smi --query-gpu=name,memory.used,memory.total,compute_mode --format=csv,noheader || true

gpu_check() {
    "$1" - "$2" <<'PYCHK'
import importlib.util as u, sys
label = sys.argv[1]
ok = True
if u.find_spec("jax") is not None:
    import jax
    devs = jax.devices()
    ok = any(getattr(d, "platform", "") in ("gpu", "cuda", "rocm") for d in devs)
    print(f"  {label} jax devices: {devs}")
if u.find_spec("torch") is not None:
    import torch
    ok = torch.cuda.is_available()
    print(f"  {label} torch {torch.__version__} cuda: {ok}")
    if ok:
        torch.zeros(1024, 1024, device="cuda"); torch.cuda.synchronize()
sys.exit(0 if ok else 1)
PYCHK
}
gpu_check "$AMICA_PYTHON_VENV" jamica       || { echo "FATAL: jamica venv cannot see the GPU" >&2; exit 1; }
gpu_check "$COMPETITORS_VENV"  competitors || { echo "FATAL: competitors venv cannot see the GPU" >&2; exit 1; }
gpu_check "$PAMICA_VENV"       pamica      || { echo "FATAL: pamica venv cannot see the GPU" >&2; exit 1; }

echo "--- timed run: max_iter=$IT (OLS slope separates fixed JIT/init intercept from steady-state ms/iter) ---"
python ../comparator/implementation_perf.py \
    --dataset "${AMICA_MEM_DATASET:-ds004505}" \
    --subject "${AMICA_MEM_SUBJECT:-1}" \
    --input-level "${AMICA_INPUT_LEVEL:-bids}" \
    --n-components "${AMICA_MEM_NCOMP:-64}" \
    --max-iter "$IT" \
    --seeds "$SEEDS" \
    --execution-order interleaved \
    --amica-device gpu --competitor-device gpu \
    --amica-chunk-size "${AMICA_MEM_CHUNK:-auto}" \
    --nvml-crosscheck \
    --out-tag "itercurve_gpu/iter${IT}" \
    --skip amica_python_numpy amica_python_jax

echo "=== DONE (max_iter=$IT). Results under $AMICA_COMPARATOR_RESULTS/itercurve_gpu/ ==="
