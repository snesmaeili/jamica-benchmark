#!/bin/bash
#SBATCH --account=def-kjerbi_gpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
# GPU allocation: full H100 for uncontended paper timing (smoke jobs use 3g.40gb MIG slice).
#SBATCH --gres=gpu:h100:1
#SBATCH --time=08:00:00
#SBATCH --array=1-25
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source conf/narval.env
export JAX_PLATFORMS=cuda
# Ensure package-style imports (e.g. `from scripts.parity ...`) resolve when
# invoked as `python -u <script>` (Python sets sys.path[0] to the script's dir,
# not the project root).
export PYTHONPATH="$SLURM_SUBMIT_DIR:${PYTHONPATH:-}"

mkdir -p logs

# Export current array subject ID (e.g. sub-01) for array-aware scripts.
SUBJECT=$(printf "sub-%02d" "$SLURM_ARRAY_TASK_ID")
export SUBJECTS=$SUBJECT
echo "=== $(date) === Job $SLURM_JOB_ID, task $SLURM_ARRAY_TASK_ID ($SUBJECT) ==="
echo "Script: $SCRIPT"

python -u "$SCRIPT" ${ARGS:-}

echo "=== $(date) === Done ==="
