#!/bin/bash
#SBATCH --job-name=ica-benchmark
#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --time=06:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

module load python/3.11
source "${AMICA_BENCH_VENV:-/scratch/hamza97/jamica_opt_bench/.venv_fir_cuda129}/bin/activate"

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export DS_PATH="${DS_PATH:-${BIDS_ROOT_DS4505:-${AMICA_BENCH_DATA:-/scratch/$USER/datasets}/ds004505}}"

# Use CPU JAX (avoids CUDA issues on Narval CPU nodes)
export JAX_PLATFORMS=cpu

# Override MAX_ITER via: MAX_ITER=2000 sbatch submit_benchmark.sh
export MAX_ITER="${MAX_ITER:-500}"

cd "${AMICA_BENCH_REPO:-${SLURM_SUBMIT_DIR:-.}}"
echo "Starting benchmark: $(date)"
echo "MAX_ITER=$MAX_ITER, SUBJECTS=${SUBJECTS:-sub-01}"
python -u scripts/comparison/run_highdens_validation.py 2>&1
echo "Done: $(date)"
