#!/bin/bash
#SBATCH --job-name=clean-eeg-test
#SBATCH --account=def-kjerbi_gpu
#SBATCH --time=00:30:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=logs/clean-eeg-test-%j.out
#SBATCH --error=logs/clean-eeg-test-%j.err
module purge && module load StdEnv/2023 python/3.11 cuda/12.9
source "${AMICA_BENCH_VENV:-/scratch/hamza97/jamica_opt_bench/.venv_fir_cuda129}/bin/activate"
python -u scripts/comparison/test_clean_eeg.py
