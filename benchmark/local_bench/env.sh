#!/usr/bin/env bash
# Shared configuration for the local-machine benchmark scripts.
#
# The cluster side has fir_env.sh; this is its counterpart for a workstation or
# laptop (POSIX Linux/macOS and Git Bash/MSYS on Windows). Everything is
# overridable from the environment so a collaborator with a different layout
# sets variables rather than editing scripts.
#
# Source it, do not execute it:  source env.sh

: "${BENCH_REPO:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
: "${AMICA_REPO:=$(cd "$BENCH_REPO/../jamica" 2>/dev/null && pwd || echo "$BENCH_REPO")}"

# Portable venv executable suffix (Windows Git Bash/MSYS vs POSIX).
case "${OSTYPE:-$(uname -s)}" in
    msys*|cygwin*|MINGW*|MSYS*) _VENV_PY="Scripts/python.exe" ;;
    *)                          _VENV_PY="bin/python" ;;
esac

# Interpreters. Competitors live in dedicated venvs to isolate JAX vs PyTorch
# and Python 3.11 vs 3.12 (pAMICA requires Python >= 3.12).
: "${AMICA_PYTHON_VENV:=$BENCH_REPO/.venv/$_VENV_PY}"
: "${COMPETITORS_VENV:=$BENCH_REPO/.venv_competitors/$_VENV_PY}"
: "${PAMICA_VENV:=$BENCH_REPO/.venv_pamica/$_VENV_PY}"

# MNE's sample dataset, used as the local fixture.
: "${MNE_DATASETS_SAMPLE_PATH:=$HOME/mne_data}"

# Fixture. 30 components x 166,800 samples is the shape the cross-implementation
# comparison uses, so local numbers stay comparable with the published table.
: "${N_COMPONENTS:=30}"
: "${DATASET:=mne_sample}"

export AMICA_REPO BENCH_REPO AMICA_PYTHON_VENV COMPETITORS_VENV PAMICA_VENV
export MNE_DATASETS_SAMPLE_PATH N_COMPONENTS DATASET

PY="$AMICA_PYTHON_VENV"
export PY

if [ ! -x "$PY" ]; then
    echo "env.sh: no interpreter at $PY" >&2
    echo "  set AMICA_PYTHON_VENV to a python with jamica installed" >&2
    return 1 2>/dev/null || exit 1
fi
