#!/bin/bash
# Cross-implementation MEMORY comparison — GPU peak VRAM (standalone capsule on TamIA).
#
# DEPRECATION NOTE (R1-17): For the Core Paper Campaign, this standalone job is
# REDUNDANT with `submit_iter_curve_gpu.sh` (its `iter100` wave already captures
# both allocator peak and NVML whole-GPU peak on TamIA H100). Kept functional
# for ad-hoc standalone GPU memory checks only.
#
# Measures framework-neutral whole-GPU peak via NVML (Decision 9, on by default)
# alongside framework allocator peaks (XLA peak_bytes_in_use with
# XLA_PYTHON_CLIENT_PREALLOCATE=false; PyTorch max_memory_allocated +
# max_memory_reserved with caching allocator ON).
#
#SBATCH --job-name=amica_mem_gpu
#SBATCH --account=aip-kjerbi
#SBATCH --partition=gpubase_bynode_b1
# GPU allocation: whole-node 4x H100 SXM 80GB on TamIA (aip-kjerbi, gpubase_bynode_b1, 1 GPU + 12 CPUs per run).
#SBATCH --nodes=1
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=48
#SBATCH --time=00:45:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
set -o pipefail

cd "$SLURM_SUBMIT_DIR"          # benchmark/cc_benchmark/
source tamia_env.sh || exit 1
REPO_ROOT="$(cd "$SLURM_SUBMIT_DIR/../.." && pwd)"
export AMICA_PYTHON_VENV="${AMICA_PYTHON_VENV:-${AMICA_BENCH_VENV}/bin/python}"
source "$SLURM_SUBMIT_DIR/assert_jamica.sh" || exit 1

export AMICA_DISABLE_EARLYSTOP="${AMICA_DISABLE_EARLYSTOP:-1}"
export AMICA_TIMING_VALID=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false

_TAMIA_USER_ROOT="${TAMIA_BENCH_ROOT:-/project/aip-kjerbi/$USER/jamica_opt_bench}"
COMP_PY="${COMPETITORS_VENV:-$_TAMIA_USER_ROOT/.venv_competitors/bin/python}"
PAM_PY="${PAMICA_VENV:-$_TAMIA_USER_ROOT/.venv_pamica/bin/python}"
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
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader 2>&1 || true

export AMICA_COMPARATOR_RESULTS="${AMICA_COMPARATOR_RESULTS:-${AMICA_MEM_RESULTS:-/project/aip-kjerbi/$USER/amica_mem}/comparator/gpu}"
mkdir -p "$AMICA_COMPARATOR_RESULTS"

NVML_OPT=""
[ "${AMICA_MEM_NVML:-1}" = "1" ] && NVML_OPT="--nvml-crosscheck"
TAG_OPT=""; [ -n "${AMICA_MEM_GPU_TAG:-}" ] && TAG_OPT="--out-tag ${AMICA_MEM_GPU_TAG}"

echo "=== TamIA GPU memory comparison (GPU 0, cores 0-11): dataset=${AMICA_MEM_DATASET:-ds004505} subject=${AMICA_MEM_SUBJECT:-1} ==="
CUDA_VISIBLE_DEVICES=0 taskset -c 0-11 python ../comparator/implementation_perf.py \
    --dataset "${AMICA_MEM_DATASET:-ds004505}" \
    --subject "${AMICA_MEM_SUBJECT:-1}" \
    --input-level "${AMICA_INPUT_LEVEL:-bids}" \
    --n-components "${AMICA_MEM_NCOMP:-64}" \
    --max-iter "${AMICA_MEM_ITER:-100}" \
    --amica-device gpu --competitor-device gpu $NVML_OPT \
    --amica-chunk-size "${AMICA_MEM_CHUNK:-auto}" \
    $TAG_OPT \
    --skip amica_python_jax amica_python_numpy scott_huberty_torch_daarem neuromechanist_numpy fortran_amica17

echo "=== DONE. Results under $AMICA_COMPARATOR_RESULTS/ ==="
