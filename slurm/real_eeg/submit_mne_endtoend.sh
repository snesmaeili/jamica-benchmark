#!/bin/bash
#SBATCH --job-name=mne-endtoend
#SBATCH --account=def-kjerbi_gpu
#SBATCH --time=01:00:00
# GPU allocation: 3g.40gb MIG slice for quick smoke testing (paper timing jobs use full H100).
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3_3g.40gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=logs/mne-endtoend-%j.out
#SBATCH --error=logs/mne-endtoend-%j.err

module purge && module load StdEnv/2023 python/3.11 cuda/12.9
export XLA_FLAGS="--xla_gpu_cuda_data_dir=${EBROOTCUDA}"
source "${AMICA_BENCH_VENV:-/scratch/hamza97/jamica_opt_bench/.venv_fir_cuda129}/bin/activate"
export OMP_NUM_THREADS=4

python -u scripts/real_eeg/test_mne_endtoend.py
