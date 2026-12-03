#!/bin/bash
#SBATCH --job-name=test-fix-init
#SBATCH --account=def-kjerbi_gpu
#SBATCH --time=00:30:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=logs/test-fix-init-%j.out
#SBATCH --error=logs/test-fix-init-%j.err
module load cuda/12.6
source "${AMICA_BENCH_VENV:-${AMICA_BENCH_REPO:-.}/.venv_fir}/bin/activate"
python -u scripts/real_eeg/test_fix_init.py
