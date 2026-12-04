#!/bin/bash
#SBATCH --job-name=ica-bench-gpu
#SBATCH --account=def-kjerbi_gpu
#SBATCH --time=02:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
# GPU allocation: full H100 for uncontended paper timing (smoke jobs use 3g.40gb MIG slice).
#SBATCH --gres=gpu:h100:1
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

module purge && module load StdEnv/2023 python/3.11 cuda/12.9
export XLA_FLAGS="--xla_gpu_cuda_data_dir=${EBROOTCUDA}"
source "${AMICA_BENCH_VENV:-/scratch/hamza97/jamica_opt_bench/.venv_fir_cuda129}/bin/activate"

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export DS_PATH="${DS_PATH:-${BIDS_ROOT_DS4505:-${AMICA_BENCH_DATA:-/scratch/$USER/datasets}/ds004505}}"

# Let JAX auto-detect the A100 GPU
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export MAX_ITER="${MAX_ITER:-200}"

# Only run 1 Hz HP (skip the 2 Hz sweep for speed)
export HP_FILTERS="1.0"

cd "${AMICA_BENCH_REPO:-${SLURM_SUBMIT_DIR:-.}}"
echo "Starting GPU benchmark: $(date)"
echo "MAX_ITER=$MAX_ITER, GPU=$CUDA_VISIBLE_DEVICES"
nvidia-smi 2>/dev/null || echo "No nvidia-smi"
python -u scripts/comparison/run_highdens_validation.py 2>&1
echo "Done: $(date)"
