#!/bin/bash
#SBATCH --job-name=bench-cpu
#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=logs/bench-cpu-%j.out
#SBATCH --error=logs/bench-cpu-%j.err

source "${AMICA_BENCH_VENV:-/scratch/hamza97/jamica_opt_bench/.venv_fir_cuda129}/bin/activate"
export JAX_PLATFORMS=cpu
export OMP_NUM_THREADS=4

for SEED in 0 1 2; do
  # MNE sample, full-batch (small enough)
  python -u scripts/performance/benchmark_report.py --dataset mne --device cpu --seed $SEED --chunk_size 0 --max_iter 20
  # MoBI sub-01, chunked (full-batch is 14GB+ RAM)
  python -u scripts/performance/benchmark_report.py --dataset mobi --device cpu --seed $SEED --chunk_size 1024 --max_iter 20
done
