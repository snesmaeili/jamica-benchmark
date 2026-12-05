#!/bin/bash
# All-implementation GPU block-size sweep on fir H100 (Decision D3 / R1-04 / R1-17).
#
# Runs ALL GPU implementations (jamica, pAMICA, pyamica, amica-python EM + DAAREM)
# on the EXACT SAME fir H100 hardware and locked stack (pins.toml). NEVER reuses
# archived Trillium competitor timings.
#
# Deterministic 8-subject length-stratified cohort (matching D10 & CPU sweep):
#   round(linspace(0, 24, 8)) = [0, 3, 7, 10, 14, 17, 21, 24] ->
#   sub-01, sub-05, sub-03, sub-22, sub-13, sub-10, sub-18, sub-02.
#
# Cost note (R1-17): lowered from 24 CPUs/H100 (Trillium quarter-node rule) to
# 4 CPUs/H100 on fir, and scoped to the 8-subject stratified cohort across all
# 5 GPU implementations.
#
#SBATCH --job-name=jamica_sweep_gpu
#SBATCH --account=def-kjerbi_gpu
# Partition auto-selected by fir scheduler (06:00:00 exceeds gpubase_bygpu_b1 3h cap).
# GPU allocation: full H100 for uncontended paper timing (smoke jobs use 3g.40gb MIG slice).
#SBATCH --gres=gpu:h100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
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

export AMICA_DISABLE_EARLYSTOP="${AMICA_DISABLE_EARLYSTOP:-1}"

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
sys.exit(0 if ok else 1)
PYCHK
}
JAX_PLATFORMS=cuda gpu_check "$AMICA_PYTHON_VENV" jamica      || { echo "FATAL: jamica venv cannot see the GPU" >&2; exit 1; }
gpu_check "$COMPETITORS_VENV"  competitors || { echo "FATAL: competitors venv cannot see the GPU" >&2; exit 1; }
gpu_check "$PAMICA_VENV"       pamica      || { echo "FATAL: pamica venv cannot see the GPU" >&2; exit 1; }
nvidia-smi --query-gpu=name,memory.used,memory.total,compute_mode --format=csv,noheader || true

export JAX_PLATFORMS=cpu
export SWEEP_RESULTS_DIR="${SWEEP_RESULTS_DIR:-/scratch/$USER/jamica_fir_sweep}"
mkdir -p "$SWEEP_RESULTS_DIR"
SWEEP_IMPLS="${SWEEP_IMPLS:-jamica,pamica,pyamica,scott_huberty,scott_huberty_daarem}"

echo "=== GPU block-size sweep (fir H100, impls=$SWEEP_IMPLS): ds004505 sub-$SLURM_ARRAY_TASK_ID ==="
python chunk_sweep_cell.py \
    --dataset ds004505 --subject "$SLURM_ARRAY_TASK_ID" --input-level "${AMICA_INPUT_LEVEL:-bids}" \
    --n-components 64 --device gpu --max-iter 3000 \
    --impls "$SWEEP_IMPLS" \
    --chunks 1024,4096,16384,65536,262144,524288,1048576,full \
    --ladder-iters 100,250,500,1000,2000 --ladder-chunk 65536 \
    --out-root "$SWEEP_RESULTS_DIR" --skip-existing
echo "=== DONE sub-$SLURM_ARRAY_TASK_ID. Cells under $SWEEP_RESULTS_DIR/gpu/ ==="
