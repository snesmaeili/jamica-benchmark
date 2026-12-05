#!/bin/bash
# Cross-implementation MEMORY comparison — GPU peak VRAM (standalone capsule).
#
# DEPRECATION NOTE (R1-17): For the Core Paper Campaign on fir, this standalone
# job is REDUNDANT with `submit_iter_curve_gpu.sh` (its `iter100` task already
# captures both allocator peak and NVML whole-GPU peak on one H100, saving
# 0.06 GPU-h). Kept functional for ad-hoc standalone GPU memory checks only.
#
# Measures framework-neutral whole-GPU peak via NVML (Decision 9, on by default)
# alongside framework allocator peaks (XLA peak_bytes_in_use with preallocation
# off; PyTorch max_memory_allocated + max_memory_reserved with caching allocator ON).
#
#SBATCH --job-name=amica_mem_gpu
#SBATCH --account=def-kjerbi_gpu
#SBATCH --partition=gpubase_bygpu_b1
# GPU allocation: full H100 for uncontended paper timing (smoke jobs use 3g.40gb MIG slice).
#SBATCH --gres=gpu:h100:1
#SBATCH --time=00:45:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
set -o pipefail

cd "$SLURM_SUBMIT_DIR"          # benchmark/cc_benchmark/
source fir_env.sh || exit 1
REPO_ROOT="$(cd "$SLURM_SUBMIT_DIR/../.." && pwd)"
export AMICA_PYTHON_VENV="${AMICA_PYTHON_VENV:-${AMICA_BENCH_VENV:-$REPO_ROOT/.venv_fir_cuda129}/bin/python}"
source "$SLURM_SUBMIT_DIR/assert_jamica.sh" || exit 1

export AMICA_DISABLE_EARLYSTOP="${AMICA_DISABLE_EARLYSTOP:-1}"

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

echo "=== env ==="; echo "amica python: $(which python)"; python --version
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1 | head -1
if [ -x "$COMP_PY" ]; then
    "$COMP_PY" -c "import torch; print('competitors torch', torch.__version__, 'cuda', torch.cuda.is_available())" 2>&1 | tail -1
fi

export AMICA_COMPARATOR_RESULTS="${AMICA_COMPARATOR_RESULTS:-${AMICA_MEM_RESULTS:-${AMICA_RESULTS_DIR:-/scratch/$USER/amica_mem}}/comparator/gpu}"
mkdir -p "$AMICA_COMPARATOR_RESULTS"

# Decision 9: NVML whole-GPU cross-check enabled by default (set AMICA_MEM_NVML=0 to disable).
NVML_OPT=""
[ "${AMICA_MEM_NVML:-1}" = "1" ] && NVML_OPT="--nvml-crosscheck"

TAG_OPT=""; [ -n "${AMICA_MEM_GPU_TAG:-}" ] && TAG_OPT="--out-tag ${AMICA_MEM_GPU_TAG}"

echo "=== GPU memory comparison: dataset=${AMICA_MEM_DATASET:-ds004505} subject=${AMICA_MEM_SUBJECT:-1} ==="
python ../comparator/implementation_perf.py \
    --dataset "${AMICA_MEM_DATASET:-ds004505}" \
    --subject "${AMICA_MEM_SUBJECT:-1}" \
    --input-level "${AMICA_INPUT_LEVEL:-bids}" \
    --n-components "${AMICA_MEM_NCOMP:-64}" \
    --max-iter "${AMICA_MEM_ITER:-100}" \
    --amica-device gpu --competitor-device gpu $NVML_OPT \
    --amica-chunk-size "${AMICA_MEM_CHUNK:-auto}" \
    $TAG_OPT \
    --skip amica_python_jax amica_python_numpy neuromechanist_numpy fortran_amica17

echo "=== DONE. Results under $AMICA_COMPARATOR_RESULTS/ ==="
