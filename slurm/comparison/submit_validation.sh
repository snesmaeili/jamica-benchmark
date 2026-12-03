#!/bin/bash
#SBATCH --job-name=amica-py-valid
#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --time=04:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

module load python/3.11
source "${AMICA_BENCH_VENV:-${AMICA_BENCH_REPO:-.}/.venv_fir}/bin/activate"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export DS_PATH="${DS_PATH:-${BIDS_ROOT_DS4505:-${AMICA_BENCH_DATA:-/scratch/$USER/datasets}/ds004505}}"

cd "${AMICA_BENCH_REPO:-${SLURM_SUBMIT_DIR:-.}}"
python -u scripts/comparison/run_highdens_validation.py
