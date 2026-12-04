#!/bin/bash
#SBATCH --job-name=amica-audit-post-f1
#SBATCH --account=def-kjerbi_gpu
#SBATCH --time=01:00:00
# GPU allocation: 3g.40gb MIG slice for quick smoke testing (paper timing jobs use full H100).
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3_3g.40gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=logs/audit-post-f1-%j.out
#SBATCH --error=logs/audit-post-f1-%j.err

# Validate F1 (lrate state machine) + F2 (invsigmin=1e-8) on the
# production failure mode: sub-01, 2000 iters, num_mix=3.
#
# This calls Amica.fit() DIRECTLY on preprocessed data, bypassing
# the MNE ICA wrapper and the validation pipeline's metric machinery.
# Pure solver-vs-solver comparison with the saved pre-F1 baseline.
#
# Pre-F1 baseline (results/amica_result.pkl):
#   67/90 rho at floor, MIR=-6.13, converged=False, 2-step LL-delta cycle
#
# Time: pre-F1 took 72s for 2000 iters on A100. 1h is plenty.
mkdir -p logs

module purge && module load StdEnv/2023 python/3.11 cuda/12.9
export XLA_FLAGS="--xla_gpu_cuda_data_dir=${EBROOTCUDA}"
source "${AMICA_BENCH_VENV:-/scratch/hamza97/jamica_opt_bench/.venv_fir_cuda129}/bin/activate"

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export DS_PATH="${DS_PATH:-${BIDS_ROOT_DS4505:-${AMICA_BENCH_DATA:-/scratch/$USER/datasets}/ds004505}}"

echo "=== F1+F2 direct-fit audit on sub-01 ==="
echo "  git HEAD:  $(git log --oneline -1)"
echo "  solver changes:"
git diff --stat amica_python/
echo

python -u scripts/real_eeg/audit_post_f1_direct.py
