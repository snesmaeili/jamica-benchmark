#!/bin/bash
#SBATCH --job-name=parity-test
#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=logs/parity-test-%j.out
#SBATCH --error=logs/parity-test-%j.err
module load StdEnv/2023 gcc/12.3 openmpi/4.1.5 flexiblas/3.3.1 2>/dev/null || module load gcc openmpi flexiblas 2>/dev/null || true
source "${AMICA_BENCH_VENV:-/scratch/hamza97/jamica_opt_bench/.venv_fir_cuda129}/bin/activate"
export JAX_PLATFORMS=cpu
export OMP_NUM_THREADS=4
python -u scripts/parity/validate_parity.py
