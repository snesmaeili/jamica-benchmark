#!/bin/bash
# FIR cluster environment setup for AMICA benchmarking (Compute Canada fir)
# Ref: https://github.com/BabaSanfour/crash-course/tree/main/module_05_advanced_alliance_ai_workflows

# `set -u` must be OFF from here to the end of the module block. Callers that
# use `set -euo pipefail` otherwise die before any compute runs: the Compute
# Canada profile reads SKIP_CC_CVMFS while unset, and the GPU/partition tests
# below read variables that simply do not exist in a CPU job. Restored at the
# bottom to whatever the caller had.
_amica_had_u=0
case $- in *u*) _amica_had_u=1 ;; esac
set +u

# sbatch and srun give a NON-login shell, in which the `module` function is not
# defined at all. Without this the module loads below silently no-op and the
# job runs against the wrong interpreter.
[ -f /cvmfs/soft.computecanada.ca/config/profile/bash.sh ] && \
  source /cvmfs/soft.computecanada.ca/config/profile/bash.sh

# ── Caches off $HOME (Alliance quota) ──
export XDG_CACHE_HOME="/scratch/$USER/.cache"
export XDG_DATA_HOME="/scratch/$USER/.local/share"
export PIP_CACHE_DIR="/scratch/$USER/.cache/pip"
mkdir -p "$XDG_CACHE_HOME" "$XDG_DATA_HOME" "$PIP_CACHE_DIR"

# ── Per-user/site config: copy env.template -> env.local and edit (env.local is gitignored).
# Sourced here if present so accounts/paths can be overridden without editing this file.
_ENV_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[ -f "$_ENV_DIR/env.local" ] && source "$_ENV_DIR/env.local"

# ── Module loads (fir CUDA 12.9 toolchain) ──
module purge && module load StdEnv/2023 python/3.11 "${AMICA_CUDA_MODULE:-cuda/12.9}"
# Optional legacy scipy-stack module (only if requested explicitly via AMICA_LOAD_SCIPY_STACK=1).
if [ "${AMICA_LOAD_SCIPY_STACK:-0}" = "1" ]; then
    module load scipy-stack/2026a || true
fi

# Export path for XLA to find CUDA (prefer EBROOTCUDA from cuda/12.9 module)
if [ -n "${EBROOTCUDA:-}" ]; then
    export XLA_FLAGS="--xla_gpu_cuda_data_dir=${EBROOTCUDA}"
elif [ -n "${CUDA_HOME:-}" ]; then
    export XLA_FLAGS="--xla_gpu_cuda_data_dir=$CUDA_HOME"
fi

# ── Dataset paths (reuse shared /project datasets; overridable via env) ──
export BIDS_ROOT_DS4505="${BIDS_ROOT_DS4505:-/project/rrg-kjerbi/datasets/openneuro/ds004505/raw_bids}"
export BIDS_ROOT_DS4504="${BIDS_ROOT_DS4504:-/project/rrg-kjerbi/datasets/openneuro/ds004504}"
export BIDS_ROOT_DS4621="${BIDS_ROOT_DS4621:-/project/rrg-kjerbi/datasets/openneuro/ds004621}"

# ── NumPy/MKL/BLAS thread tuning (R4-06) ──
# NOTE: XLA/JAX CPU intra-op thread flags (`XLA_FLAGS` CPU parallelism) will be
# wired through PR #12's `benchmark/comparator/runners/_threads.py` after PR #12 merges.
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"

# ── Results directory ──
RESULTS_DIR="${AMICA_RESULTS_DIR:-/scratch/$USER/amica_python_validation_v3}"
export AMICA_RESULTS_DIR="$RESULTS_DIR"
mkdir -p "$RESULTS_DIR"

# ── Virtual environment (R4-19: no hardcoded personal username fallback) ──
# Resolution order: AMICA_BENCH_VENV -> AMICA_VENV -> $REPO_ROOT/.venv_fir_cuda129
# -> ${SCRATCH:-/scratch/$USER}/jamica_opt_bench/.venv_fir_cuda129.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
_DEFAULT_SCRATCH="${SCRATCH:-/scratch/${USER:-unknown}}"
if [ -n "${AMICA_BENCH_VENV:-}" ]; then
    VENV_PATH="$AMICA_BENCH_VENV"
elif [ -n "${AMICA_VENV:-}" ]; then
    VENV_PATH="$AMICA_VENV"
elif [ -d "$REPO_ROOT/.venv_fir_cuda129_0820572" ]; then
    VENV_PATH="$REPO_ROOT/.venv_fir_cuda129_0820572"
elif [ -d "${_DEFAULT_SCRATCH}/jamica-benchmark/.venv_fir_cuda129_0820572" ]; then
    VENV_PATH="${_DEFAULT_SCRATCH}/jamica-benchmark/.venv_fir_cuda129_0820572"
elif [ -d "$REPO_ROOT/.venv_fir_cuda129" ]; then
    VENV_PATH="$REPO_ROOT/.venv_fir_cuda129"
else
    VENV_PATH="${_DEFAULT_SCRATCH}/jamica_opt_bench/.venv_fir_cuda129"
fi
export AMICA_BENCH_VENV="$VENV_PATH"
export AMICA_PYTHON_VENV="${AMICA_PYTHON_VENV:-$VENV_PATH/bin/python}"

# Is this a GPU job? Both variables are absent in a CPU job, hence the guards.
if [[ "${SLURM_JOB_PARTITION:-}" == *"gpu"* ]] || [ -n "${CUDA_VISIBLE_DEVICES:-}" ] \
   || [ -n "${SLURM_GPUS_ON_NODE:-}" ] || [ -n "${SLURM_JOB_GPUS:-}" ]; then
    AMICA_GPU_JOB=true
else
    AMICA_GPU_JOB=false
fi

AMICA_VENV_PROBE="import numpy, scipy, mne, jamica"
if [ "$AMICA_GPU_JOB" = true ]; then
    AMICA_VENV_PROBE="$AMICA_VENV_PROBE, jax"
fi

if [ -x "$VENV_PATH/bin/python" ] && \
   "$VENV_PATH/bin/python" -c "$AMICA_VENV_PROBE" >/dev/null 2>&1; then
    REINSTALL=false
else
    # Never silently delete a pre-provisioned external venv. Only bootstrap a
    # repo-local venv when explicitly opted in via AMICA_ALLOW_VENV_BOOTSTRAP=1.
    if [ "${AMICA_ALLOW_VENV_BOOTSTRAP:-0}" = "1" ] && [ -n "$REPO_ROOT" ] && [ "$VENV_PATH" = "$REPO_ROOT/.venv_fir_cuda129" ]; then
        REINSTALL=true
        if [ -d "$VENV_PATH" ]; then
            echo "fir_env: venv at $VENV_PATH is incomplete ($AMICA_VENV_PROBE failed); rebuilding."
            rm -rf "$VENV_PATH"
        fi
    else
        echo "fir_env: FATAL — venv at $VENV_PATH is missing or incomplete ($AMICA_VENV_PROBE failed)." >&2
        echo "         Set AMICA_BENCH_VENV to a valid CUDA 12.9 venv (or set AMICA_ALLOW_VENV_BOOTSTRAP=1 with repo-local .venv_fir_cuda129)." >&2
        [ "$_amica_had_u" = 1 ] && set -u
        return 1 2>/dev/null || exit 1
    fi
fi

if [ "$REINSTALL" = true ]; then
    echo "Setting up virtual environment at $VENV_PATH..."
    virtualenv --no-download "$VENV_PATH"
    source "$VENV_PATH/bin/activate"
    pip install --no-index --upgrade pip

    echo "Installing the pinned scientific stack ..."
    while read -r s; do
        [ -n "$s" ] && (pip install --no-index "$s" 2>/dev/null || pip install "$s")
    done < <(python "$SCRIPT_DIR/check_env.py" stack-specs --venv fir)

    echo "Installing the harness with the [jax-gpu] extra (CUDA plugin; inert on CPU nodes)..."
    pip install -e "$REPO_ROOT[jax-gpu]" -f https://storage.googleapis.com/jax-releases/jax_cuda_releases.html
    pip install --no-index nvidia-ml-py 2>/dev/null || pip install nvidia-ml-py
    pip install --no-index "mne-bids==0.19.0" 2>/dev/null || true

    while read -r spec; do
        [ -n "$spec" ] && pip install "$spec"
    done < <(python "$SCRIPT_DIR/check_env.py" specs --venv fir)

    python "$SCRIPT_DIR/check_env.py" lock --venv fir
else
    echo "Activating existing virtual environment at $VENV_PATH"
    source "$VENV_PATH/bin/activate"
fi

# Keep the benchmark harness (amica_python.benchmark.*) importable from this checkout
# without shadowing jamica in the venv. Append, never replace.
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

# A GPU job must not run on a CPU-only venv. Fail loudly instead of falling back to CPU.
if [ "$AMICA_GPU_JOB" = true ] && ! python -c "import jax_cuda12_plugin" >/dev/null 2>&1; then
    echo "fir_env: FATAL — GPU job, but $VENV_PATH has no CUDA plugin (jax_cuda12_plugin); a fit here would silently run on CPU." >&2
    [ "$_amica_had_u" = 1 ] && set -u
    return 1 2>/dev/null || exit 1
fi

# A GPU job must also be able to initialise the CUDA backend on THIS node.
if [ "$AMICA_GPU_JOB" = true ]; then
    _gpu_log="${SLURM_TMPDIR:-/tmp}/fir_env_gpu_check.$$"
    if ! JAX_PLATFORMS=cuda python -c "import sys, jax; d = jax.devices(); print('jax devices:', d); sys.exit(0 if any(getattr(x, 'platform', '') in ('gpu', 'cuda', 'rocm') for x in d) else 1)" >"$_gpu_log" 2>&1; then
        echo "fir_env: FATAL — GPU job on $(hostname) but JAX cannot initialise the CUDA backend (bad node?). Resubmit with --exclude=$(hostname)." >&2
        tail -4 "$_gpu_log" >&2
        rm -f "$_gpu_log"
        [ "$_amica_had_u" = 1 ] && set -u
        return 1 2>/dev/null || exit 1
    fi
    cat "$_gpu_log"; rm -f "$_gpu_log"
fi

# MNE's sample dataset cached on scratch, not quota-limited $HOME.
export MNE_DATA="${MNE_DATA:-/scratch/$USER/mne_data}"
mkdir -p "$MNE_DATA"

# Assert installed jamica == pins.toml on EVERY job unless explicitly bypassed.
if [ "${AMICA_SKIP_PIN_CHECK:-0}" != "1" ]; then
    if ! python "$SCRIPT_DIR/check_env.py" verify --venv fir; then
        echo "fir_env: FATAL — installed jamica != pins.toml (set AMICA_SKIP_PIN_CHECK=1 to bypass)." >&2
        [ "$_amica_had_u" = 1 ] && set -u
        return 1 2>/dev/null || exit 1
    fi
fi

# ── Provenance banner (recorded in every job stdout log) ──
echo "=== fir_env provenance ==="
echo "  host: $(hostname) | slurm_job: ${SLURM_JOB_ID:-none} | venv: $VENV_PATH"
echo "  benchmark_repo_commit: $(git -C "$REPO_ROOT" rev-parse HEAD 2>/dev/null || echo unknown)"
python - <<'PYPROV'
import importlib.metadata as im, json, os, subprocess
import jamica
src = os.path.realpath(jamica.__file__)
commit = "unknown"
try:
    raw = im.distribution("jamica").read_text("direct_url.json")
    if raw:
        info = json.loads(raw)
        commit = (info.get("vcs_info") or {}).get("commit_id") or commit
except Exception:
    pass
if commit == "unknown":
    cp = subprocess.run(["git", "-C", os.path.dirname(src), "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    if cp.returncode == 0 and cp.stdout.strip():
        commit = cp.stdout.strip()
pkgs = []
for name in ("jamica", "jax", "jaxlib", "numpy", "scipy", "mne"):
    try:
        pkgs.append(f"{name}={im.version(name)}")
    except Exception:
        pass
print(f"  jamica.__file__: {src}")
print(f"  jamica_commit:   {commit}")
print(f"  packages:        {', '.join(pkgs)}")
PYPROV
if command -v ptxas >/dev/null 2>&1; then
    echo "  ptxas: $(ptxas --version 2>&1 | tr '\n' ' ' | sed 's/  */ /g')"
else
    echo "  ptxas: unavailable"
fi
if [ "$AMICA_GPU_JOB" = true ] && command -v nvidia-smi >/dev/null 2>&1; then
    echo "  gpu_slice: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -1 || echo unavailable)"
    echo "  gpu_list: $(nvidia-smi -L 2>/dev/null | tr '\n' ';' | sed 's/;$//')"
fi

# Restore the caller's `set -u` (see the top of this file).
[ "$_amica_had_u" = 1 ] && set -u
unset _amica_had_u AMICA_VENV_PROBE
