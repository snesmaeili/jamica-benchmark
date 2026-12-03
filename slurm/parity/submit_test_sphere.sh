#!/bin/bash
#SBATCH --job-name=test-sphere
#SBATCH --account=def-kjerbi_gpu
#SBATCH --time=00:15:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=logs/test-sphere-%j.out
#SBATCH --error=logs/test-sphere-%j.err
module load cuda/12.6
source "${AMICA_BENCH_VENV:-${AMICA_BENCH_REPO:-.}/.venv_fir}/bin/activate"
python -u scripts/parity/test_fortran_sphere.py
