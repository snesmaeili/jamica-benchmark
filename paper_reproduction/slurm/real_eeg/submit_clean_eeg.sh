#!/bin/bash
#SBATCH --job-name=clean-eeg-test
#SBATCH --account=def-kjerbi_gpu
#SBATCH --time=00:30:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=logs/clean-eeg-test-%j.out
#SBATCH --error=logs/clean-eeg-test-%j.err
module load cuda/12.6
source "${AMICA_BENCH_VENV:-${AMICA_BENCH_REPO:-.}/.venv_fir}/bin/activate"
python -u scripts/comparison/test_clean_eeg.py
