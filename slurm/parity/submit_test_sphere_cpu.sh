#!/bin/bash
#SBATCH --job-name=test-sphere-cpu
#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=logs/test-sphere-cpu-%j.out
#SBATCH --error=logs/test-sphere-cpu-%j.err
source "${AMICA_BENCH_VENV:-${AMICA_BENCH_REPO:-.}/.venv_fir}/bin/activate"
export JAX_PLATFORMS=cpu
python -u scripts/parity/test_fortran_sphere.py
