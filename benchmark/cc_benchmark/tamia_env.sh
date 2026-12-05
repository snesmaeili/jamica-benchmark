#!/bin/bash
# TamIA cluster environment setup for AMICA GPU benchmarking (DRAC TamIA).
#
# Whole-node 4x H100 SXM 80GB (48 CPUs, 500 GB RAM, ~7 TB $SLURM_TMPDIR),
# allocation aip-kjerbi, partition gpubase_bynode_b1 (3:00:00 walltime cap).
#
# Design invariants:
#   - All runtime/compiler caches live in $SLURM_TMPDIR (never $HOME or shared
#     network scratch, eliminating cross-node/cross-rank cache contention).
#   - XLA_PYTHON_CLIENT_PREALLOCATE=false is exported for all JAX runners so
#     peak VRAM reflects true live demand + NVML cross-check is accurate.
#   - Conservative host BLAS thread defaults (OMP/MKL/OPENBLAS=1) prevent 4
#     concurrent GPU workers from oversubscribing the 48 host CPUs (each worker
#     is pinned to its own 12-CPU slice by packed_node_runner.py).

_amica_had_u=0
case $- in *u*) _amica_had_u=1 ;; esac
set +u

[ -f /cvmfs/soft.computecanada.ca/config/profile/bash.sh ] && \
  source /cvmfs/soft.computecanada.ca/config/profile/bash.sh

# ── Per-user/site overrides (optional gitignored env.local) ──
_ENV_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[ -f "$_ENV_DIR/env.local" ] && source "$_ENV_DIR/env.local"

# ── Node-local caches in $SLURM_TMPDIR (never $HOME or shared scratch) ──
_TAMIA_TMP="${SLURM_TMPDIR:-/tmp/amica_tamia_${USER:-unknown}_$$}"
export TMPDIR="${_TAMIA_TMP}/tmp"
export XDG_CACHE_HOME="${_TAMIA_TMP}/cache/xdg"
export XDG_DATA_HOME="${_TAMIA_TMP}/cache/share"
export PIP_CACHE_DIR="${_TAMIA_TMP}/cache/pip"
export JAX_COMPILATION_CACHE_DIR="${_TAMIA_TMP}/cache/jax"
export TRITON_CACHE_DIR="${_TAMIA_TMP}/cache/triton"
export TORCH_HOME="${_TAMIA_TMP}/cache/torch"
export TORCHINDUCTOR_CACHE_DIR="${_TAMIA_TMP}/cache/torchinductor"
export MPLCONFIGDIR="${_TAMIA_TMP}/cache/mpl"
export JAMICA_NO_CACHE="${JAMICA_NO_CACHE:-1}"
mkdir -p \
  "$TMPDIR" "$XDG_CACHE_HOME" "$XDG_DATA_HOME" "$PIP_CACHE_DIR" \
  "$JAX_COMPILATION_CACHE_DIR" "$TRITON_CACHE_DIR" "$TORCH_HOME" \
  "$TORCHINDUCTOR_CACHE_DIR" "$MPLCONFIGDIR"

# ── Module loads (TamIA StdEnv/2023 + CUDA 12.9 toolchain) ──
module purge && module load StdEnv/2023 python/3.11 "${AMICA_CUDA_MODULE:-cuda/12.9}"

if [ -n "${EBROOTCUDA:-}" ]; then
    export XLA_FLAGS="--xla_gpu_cuda_data_dir=${EBROOTCUDA}"
elif [ -n "${CUDA_HOME:-}" ]; then
    export XLA_FLAGS="--xla_gpu_cuda_data_dir=$CUDA_HOME"
fi

# ── JAX GPU memory discipline ──
export XLA_PYTHON_CLIENT_PREALLOCATE=false

# ── Host CPU threads per GPU worker (12 CPUs pinned per GPU; BLAS=1 avoids oversub) ──
export OMP_NUM_THREADS="${AMICA_GPU_HOST_THREADS:-1}"
export MKL_NUM_THREADS="${AMICA_GPU_HOST_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${AMICA_GPU_HOST_THREADS:-1}"
export BLIS_NUM_THREADS="${AMICA_GPU_HOST_THREADS:-1}"
export FLEXIBLAS_NUM_THREADS="${AMICA_GPU_HOST_THREADS:-1}"

# ── Dataset paths (overridable via env / env.local) ──
_TAMIA_PROJECT="${TAMIA_PROJECT_ROOT:-/project/aip-kjerbi}"
export BIDS_ROOT_DS4505="${BIDS_ROOT_DS4505:-${_TAMIA_PROJECT}/datasets/openneuro/ds004505/raw_bids}"
export BIDS_ROOT_DS4504="${BIDS_ROOT_DS4504:-${_TAMIA_PROJECT}/datasets/openneuro/ds004504}"
export BIDS_ROOT_DS4621="${BIDS_ROOT_DS4621:-${_TAMIA_PROJECT}/datasets/openneuro/ds004621}"
export MNE_DATA="${MNE_DATA:-${_TAMIA_TMP}/mne_data}"
mkdir -p "$MNE_DATA"

# ── Virtual environment resolution (no hardcoded personal username) ──
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
_TAMIA_USER_ROOT="${TAMIA_BENCH_ROOT:-${_TAMIA_PROJECT}/${USER:-unknown}/jamica_opt_bench}"
if [ -n "${AMICA_BENCH_VENV:-}" ]; then
    VENV_PATH="$AMICA_BENCH_VENV"
elif [ -n "${AMICA_VENV:-}" ]; then
    VENV_PATH="$AMICA_VENV"
elif [ -d "$REPO_ROOT/.venv_tamia_ac8bbc3" ]; then
    VENV_PATH="$REPO_ROOT/.venv_tamia_ac8bbc3"
elif [ -d "${_TAMIA_USER_ROOT}/.venv_tamia_ac8bbc3" ]; then
    VENV_PATH="${_TAMIA_USER_ROOT}/.venv_tamia_ac8bbc3"
elif [ -d "$REPO_ROOT/.venv_tamia_cuda129" ]; then
    VENV_PATH="$REPO_ROOT/.venv_tamia_cuda129"
else
    VENV_PATH="${_TAMIA_USER_ROOT}/.venv_tamia_cuda129"
fi
export AMICA_BENCH_VENV="$VENV_PATH"
export AMICA_PYTHON_VENV="${AMICA_PYTHON_VENV:-$VENV_PATH/bin/python}"

if [ -x "$VENV_PATH/bin/python" ] && \
   "$VENV_PATH/bin/python" -c "import numpy, scipy, mne, jamica, jax" >/dev/null 2>&1; then
    echo "tamia_env: activating existing virtual environment at $VENV_PATH"
    source "$VENV_PATH/bin/activate"
else
    echo "tamia_env: FATAL — venv at $VENV_PATH is missing or incomplete (import numpy, scipy, mne, jamica, jax failed)." >&2
    echo "           Set AMICA_BENCH_VENV to a valid TamIA CUDA 12.9 venv." >&2
    [ "$_amica_had_u" = 1 ] && set -u
    return 1 2>/dev/null || exit 1
fi

export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

# Verify JAX sees CUDA GPUs on this TamIA node.
if ! python -c "import jax_cuda12_plugin" >/dev/null 2>&1; then
    echo "tamia_env: FATAL — $VENV_PATH has no jax_cuda12_plugin." >&2
    [ "$_amica_had_u" = 1 ] && set -u
    return 1 2>/dev/null || exit 1
fi

_gpu_log="${TMPDIR}/tamia_env_gpu_check.$$"
if ! JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false python -c \
    "import sys, jax; d = jax.devices(); print('jax devices:', d); sys.exit(0 if any(getattr(x, 'platform', '') in ('gpu', 'cuda', 'rocm') for x in d) else 1)" \
    >"$_gpu_log" 2>&1; then
    echo "tamia_env: FATAL — JAX cannot initialise CUDA on $(hostname)." >&2
    tail -6 "$_gpu_log" >&2
    rm -f "$_gpu_log"
    [ "$_amica_had_u" = 1 ] && set -u
    return 1 2>/dev/null || exit 1
fi
cat "$_gpu_log"; rm -f "$_gpu_log"

# Verify jamica commit against pins.toml unless explicitly bypassed.
if [ "${AMICA_SKIP_PIN_CHECK:-0}" != "1" ]; then
    _STRICT_OPT="--strict"
    [ "${AMICA_ALLOW_STACK_DRIFT:-0}" = "1" ] && _STRICT_OPT=""
    if ! python "$SCRIPT_DIR/check_env.py" verify --venv fir $_STRICT_OPT; then
        echo "tamia_env: FATAL — installed jamica/stack != pins.toml (set AMICA_SKIP_PIN_CHECK=1 to bypass)." >&2
        [ "$_amica_had_u" = 1 ] && set -u
        return 1 2>/dev/null || exit 1
    fi
fi

# ── Provenance banner ──
echo "=== tamia_env provenance ==="
echo "  host: $(hostname) | slurm_job: ${SLURM_JOB_ID:-none} | partition: ${SLURM_JOB_PARTITION:-none}"
echo "  venv: $VENV_PATH | SLURM_TMPDIR: ${SLURM_TMPDIR:-unset} | XLA_PYTHON_CLIENT_PREALLOCATE: ${XLA_PYTHON_CLIENT_PREALLOCATE}"
echo "  benchmark_repo_commit: $(git -C "$REPO_ROOT" rev-parse HEAD 2>/dev/null || echo unknown)"
if command -v nvidia-smi >/dev/null 2>&1; then
    echo "  gpu_list: $(nvidia-smi -L 2>/dev/null | tr '\n' ';' | sed 's/;$//')"
fi
if command -v ptxas >/dev/null 2>&1; then
    echo "  ptxas: $(ptxas --version 2>&1 | tr '\n' ' ' | sed 's/  */ /g')"
fi

[ "$_amica_had_u" = 1 ] && set -u
unset _amica_had_u _TAMIA_TMP _TAMIA_PROJECT _TAMIA_USER_ROOT _STRICT_OPT
