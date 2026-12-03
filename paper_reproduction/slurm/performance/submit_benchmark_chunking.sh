#!/bin/bash
#SBATCH --job-name=bench-chunking
#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --output=logs/bench-chunking-%j.out
#SBATCH --error=logs/bench-chunking-%j.err

source "${AMICA_BENCH_VENV:-/scratch/hamza97/jamica_opt_bench/.venv_fir_cuda129}/bin/activate"
export JAX_PLATFORMS=cpu
export OMP_NUM_THREADS=4

python -u scripts/performance/benchmark_chunking.py
