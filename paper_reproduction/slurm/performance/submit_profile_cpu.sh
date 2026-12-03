#!/bin/bash
#SBATCH --job-name=profile-cpu
#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=logs/profile-cpu-%j.out
#SBATCH --error=logs/profile-cpu-%j.err

source "${AMICA_BENCH_VENV:-/scratch/hamza97/jamica_opt_bench/.venv_fir_cuda129}/bin/activate"
export JAX_PLATFORMS=cpu
export OMP_NUM_THREADS=4

python -u scripts/performance/profile_cpu.py
