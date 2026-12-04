#!/bin/bash
# FIR cluster environment setup for MNE-native synthetic AMICA benchmark.
# Clone of cc_benchmark/fir_env.sh with a synthetic-specific results dir
# and an extra dependency-ensure step for nibabel + python-picard (not in
# the [all,gpu] extras of amica-python).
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

# MNE sample dataset cache (downloaded once per scratch; ~50 MB)
export MNE_DATA="/scratch/$USER/mne_data"
mkdir -p "$MNE_DATA"

# Thread tuning
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"

# Synthetic-specific results dir (do NOT collide with the real-data dir)
export AMICA_SYNTH_RESULTS_DIR="${AMICA_SYNTH_RESULTS_DIR:-/scratch/$USER/amica_python_synthetic_v1}"
mkdir -p "$AMICA_SYNTH_RESULTS_DIR"

# Reuse the fir CUDA 12.9 venv (overridable via AMICA_BENCH_VENV / AMICA_VENV)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
VENV_PATH="${AMICA_BENCH_VENV:-${AMICA_VENV:-/scratch/hamza97/jamica_opt_bench/.venv_fir_cuda129}}"
export AMICA_BENCH_VENV="$VENV_PATH"

if [ ! -d "$VENV_PATH" ]; then
    echo "ERROR: expected venv at $VENV_PATH (set up by cc_benchmark/fir_env.sh on its first run)." >&2
    echo "Submit a CPU job that sources cc_benchmark/fir_env.sh first to provision it." >&2
    exit 1
fi
source "$VENV_PATH/bin/activate"
# The harness (amica_python/) is vendored at the repo root, not pip-installed
# (pyproject: packages = []); see cc_benchmark/fir_env.sh. Append, never replace.
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

# --- Ensure extra deps (nibabel for parcellation surface geometry, python-picard
# for mne.preprocessing.ICA(method='picard')). Only install on compute nodes;
# never on login nodes (Alliance usage policy).
HOST="$(hostname)"
if [[ "$HOST" == login* ]]; then
    for pair in "nibabel:nibabel" "picard:python-picard"; do
        import_name="${pair%%:*}"
        pip_name="${pair##*:}"
        if ! python -c "import $import_name" 2>/dev/null; then
            echo "[fir_env_synthetic] WARN: $pip_name missing on $HOST (login node); will be installed inside the next sbatch job" >&2
        fi
    done
else
    for pair in "nibabel:nibabel" "picard:python-picard"; do
        import_name="${pair%%:*}"
        pip_name="${pair##*:}"
        if ! python -c "import $import_name" 2>/dev/null; then
            echo "[fir_env_synthetic] installing $pip_name on $HOST..."
            pip install --no-index "$pip_name" 2>/dev/null \
                || pip install "$pip_name"
        fi
    done
fi

echo "[fir_env_synthetic] venv $VENV_PATH activated on $HOST; AMICA_SYNTH_RESULTS_DIR=$AMICA_SYNTH_RESULTS_DIR"
