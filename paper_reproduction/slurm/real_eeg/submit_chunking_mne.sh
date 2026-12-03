#!/bin/bash
#SBATCH --job-name=chunking-mne
#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=logs/chunking-mne-%j.out
#SBATCH --error=logs/chunking-mne-%j.err

source "${AMICA_BENCH_VENV:-/scratch/hamza97/jamica_opt_bench/.venv_fir_cuda129}/bin/activate"
export JAX_PLATFORMS=cpu
export OMP_NUM_THREADS=4

python -u scripts/performance/validate_chunking_mne.py
