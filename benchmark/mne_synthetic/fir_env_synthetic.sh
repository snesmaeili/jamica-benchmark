#!/bin/bash
# FIR cluster environment setup for MNE-native synthetic AMICA benchmark.
# Activates the pinned fir CUDA 12.9 venv, verifies required synthetic
# dependencies (nibabel + python-picard pinned in cc_benchmark/pins.toml)
# without racing pip install on compute nodes, and verifies the pre-fetched
# MNE sample dataset (~1.6 GB).
# Ref: https://github.com/BabaSanfour/crash-course/tree/main/module_05_advanced_alliance_ai_workflows

# Caches to scratch
export XDG_CACHE_HOME="/scratch/$USER/.cache"
export XDG_DATA_HOME="/scratch/$USER/.local/share"
export PIP_CACHE_DIR="/scratch/$USER/.cache/pip"
mkdir -p "$XDG_CACHE_HOME" "$XDG_DATA_HOME" "$PIP_CACHE_DIR"

module purge && module load StdEnv/2023 python/3.11 "${AMICA_CUDA_MODULE:-cuda/12.9}"

if [ -n "${EBROOTCUDA:-}" ]; then
    export XLA_FLAGS="--xla_gpu_cuda_data_dir=${EBROOTCUDA}"
elif [ -n "${CUDA_HOME:-}" ]; then
    export XLA_FLAGS="--xla_gpu_cuda_data_dir=$CUDA_HOME"
fi

# MNE sample dataset cache (pre-fetched once on login node; ~1.6 GB)
export MNE_DATA="${MNE_DATA:-/scratch/$USER/mne_data}"
mkdir -p "$MNE_DATA"

# Thread tuning (standardized to SLURM_CPUS_PER_TASK=4 across synthetic jobs)
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"

# Synthetic-specific results dir (do NOT collide with the real-data dir)
export AMICA_SYNTH_RESULTS_DIR="${AMICA_SYNTH_RESULTS_DIR:-/scratch/$USER/amica_python_synthetic_v2}"
mkdir -p "$AMICA_SYNTH_RESULTS_DIR"

# Reuse the fir CUDA 12.9 venv (overridable via AMICA_BENCH_VENV / AMICA_VENV)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
VENV_PATH="${AMICA_BENCH_VENV:-${AMICA_VENV:-/scratch/hamza97/jamica_opt_bench/.venv_fir_cuda129}}"
export AMICA_BENCH_VENV="$VENV_PATH"

if [ ! -d "$VENV_PATH" ]; then
    echo "ERROR: expected venv at $VENV_PATH (set up by cc_benchmark/fir_env.sh)." >&2
    exit 1
fi
source "$VENV_PATH/bin/activate"
# The harness (amica_python/) is vendored at the repo root, not pip-installed
# (pyproject: packages = []); see cc_benchmark/fir_env.sh. Append, never replace.
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

# Fail-fast dependency check (NEVER run pip inside compute-node array jobs;
# provision pinned nibabel + python-picard from benchmark/cc_benchmark/pins.toml
# once during venv setup).
HOST="$(hostname)"
missing_deps=()
for pair in "nibabel:nibabel" "picard:python-picard"; do
    import_name="${pair%%:*}"
    pip_name="${pair##*:}"
    if ! python -c "import $import_name" 2>/dev/null; then
        missing_deps+=("$pip_name")
    fi
done
if [ "${#missing_deps[@]}" -gt 0 ]; then
    echo "ERROR: missing required synthetic dependencies in $VENV_PATH: ${missing_deps[*]}" >&2
    echo "Provision pinned versions from benchmark/cc_benchmark/pins.toml before submitting array jobs:" >&2
    echo "  python benchmark/cc_benchmark/check_env.py stack-specs --venv fir" >&2
    exit 1
fi

# Verify MNE-sample-data (~1.6 GB) is pre-fetched before offline compute jobs run.
if [ "${AMICA_ALLOW_MNE_DOWNLOAD:-0}" != "1" ] && [ ! -d "$MNE_DATA/MNE-sample-data" ]; then
    echo "ERROR: pre-fetched MNE sample dataset (~1.6 GB) not found at $MNE_DATA/MNE-sample-data" >&2
    echo "Pre-fetch once on a node with network access: MNE_DATA=$MNE_DATA python -c 'import mne; mne.datasets.sample.data_path()'" >&2
    echo "(or set AMICA_ALLOW_MNE_DOWNLOAD=1 to allow on-demand download)." >&2
    exit 1
fi

echo "[fir_env_synthetic] venv $VENV_PATH activated on $HOST; AMICA_SYNTH_RESULTS_DIR=$AMICA_SYNTH_RESULTS_DIR"
