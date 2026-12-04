#!/bin/bash
#SBATCH --job-name=bench-gpu
#SBATCH --account=def-kjerbi_gpu
#SBATCH --time=01:00:00
# GPU allocation: full H100 for uncontended paper timing (smoke jobs use 3g.40gb MIG slice).
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=logs/bench-gpu-%j.out
#SBATCH --error=logs/bench-gpu-%j.err

module purge && module load StdEnv/2023 python/3.11 cuda/12.9
export XLA_FLAGS="--xla_gpu_cuda_data_dir=${EBROOTCUDA}"
source "${AMICA_BENCH_VENV:-/scratch/hamza97/jamica_opt_bench/.venv_fir_cuda129}/bin/activate"
export JAX_PLATFORMS=gpu

for SEED in 0 1 2; do
  python -u scripts/performance/benchmark_report.py --dataset mne  --device gpu --seed $SEED --chunk_size 0 --max_iter 20
  python -u scripts/performance/benchmark_report.py --dataset mobi --device gpu --seed $SEED --chunk_size 0 --max_iter 20
done
