#!/bin/bash
# Cross-implementation MEMORY comparison — GPU peak VRAM (portable capsule version).
#
# AMICA-JAX (chunk_size=auto) vs pyamica vs scott-huberty on ONE GPU. Reports each framework's
# ALLOCATED peak (XLA peak_bytes_in_use / torch.cuda.max_memory_allocated) with preallocation
# and caching disabled, so the numbers are true demand, not the reserved pool. 1 subject, low
# iter (memory is iteration-independent). Aggregate + figure run locally afterwards (see README).
#
# PREREQUISITE: a CUDA-enabled torch in .venv_competitors. On Alliance the module wheel
# (pip install --no-index torch, what setup_competitors.sh uses) is already CUDA-capable.
# The job prints torch.cuda.is_available(); if False, only AMICA-JAX's VRAM is recorded.
#
# The #SBATCH lines are fir defaults; override per-site via submit_all.sh (--account/--partition/--gres).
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
source fir_env.sh || exit 1              # modules (cuda/12.9) + venv + env.local
REPO_ROOT="$(cd "$SLURM_SUBMIT_DIR/../.." && pwd)"
export AMICA_PYTHON_VENV="${AMICA_PYTHON_VENV:-${AMICA_BENCH_VENV:-/scratch/hamza97/jamica_opt_bench/.venv_fir_cuda129}/bin/python}"
source "$SLURM_SUBMIT_DIR/assert_jamica.sh" || exit 1

# installed == intended: assert the pinned competitor + pamica commits before the
# orchestrator's first fit (these venvs are what implementation_perf.py launches).
# Skip a venv that is absent; fail fast only when it exists but drifts from pins.toml.
for _pair in "competitors:${COMPETITORS_VENV:-$REPO_ROOT/.venv_competitors/bin/python}" \
             "pamica:${PAMICA_VENV:-$REPO_ROOT/.venv_pamica/bin/python}"; do
    _venv="${_pair%%:*}"; _py="${_pair#*:}"
    if [ -x "$_py" ]; then
        "$_py" "$SLURM_SUBMIT_DIR/check_env.py" verify --venv "$_venv" \
            || { echo "FATAL: $_venv venv drifted from pins.toml" >&2; exit 1; }
    fi
done

echo "=== env ==="; echo "amica python: $(which python)"; python --version
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1 | head -1
"$REPO_ROOT/.venv_competitors/bin/python" -c "import torch; print('competitors torch', torch.__version__, 'cuda', torch.cuda.is_available())" 2>&1 | tail -1

# GPU results in their own subdir (CPU job uses .../comparator/cpu).
export AMICA_COMPARATOR_RESULTS="${AMICA_COMPARATOR_RESULTS:-${AMICA_MEM_RESULTS:-${AMICA_RESULTS_DIR:-/scratch/$USER/amica_mem}}/comparator/gpu}"
mkdir -p "$AMICA_COMPARATOR_RESULTS"

# Optional NVML whole-GPU cross-check (needs pynvml in BOTH venvs); off by default.
NVML_OPT=""
[ "${AMICA_MEM_NVML:-0}" = "1" ] && NVML_OPT="--nvml-crosscheck"

# Optional custom run tag; default is the orchestrator's '<dataset>_sub-NN'.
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

echo "=== DONE. Results under $AMICA_COMPARATOR_RESULTS/ . Aggregate locally: ==="
echo "  python ../comparator/aggregate_pilot.py --root '$AMICA_COMPARATOR_RESULTS' --impls all"
