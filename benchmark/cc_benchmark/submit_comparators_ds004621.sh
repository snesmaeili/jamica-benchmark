#!/bin/bash
# Whole-node packed Picard/Infomax/FastICA on ds004621 (42 subjects x 3 methods = 126 fits, T=4, 48 slots/node).
# Unified cpubase_bynode --exclusive --exclude=fc30620 layout (Item 6b).
# Canonical interleaved multi-method campaign driver: submit_realeeg_cpu_unified.sh.
#
#SBATCH --job-name=amica_ds004621_comp
#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --exclude=fc30620
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=192
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=03:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
REPO_ROOT="${REPO_ROOT:-$(cd "$SLURM_SUBMIT_DIR/../.." && pwd)}"
export AMICA_BENCH_VENV="${AMICA_BENCH_VENV:-$REPO_ROOT/.venv_fir_cuda129_ac8bbc3}"
source fir_env.sh

export AMICA_THREADS="${AMICA_THREADS:-4}"
export AMICA_RESULTS_DIR="${DS4621_RESULTS_DIR:-/scratch/$USER/amica_ds004621_v3}"
export AMICA_COMPUTE_DIPOLES="${AMICA_COMPUTE_DIPOLES:-1}"
export AMICA_TIMING_VALID=0
export AMICA_TIMING_INVALID_REASON="48 fits per node; 8645355"
mkdir -p "$AMICA_RESULTS_DIR"

TMP_WORK="${SLURM_TMPDIR:-/tmp}/ds004621_comp_cpu_${SLURM_JOB_ID:-$$}"
mkdir -p "$TMP_WORK"
MANIFEST_JSON="${TMP_WORK}/tasks_ds004621_comp.json"

python - "$MANIFEST_JSON" "$AMICA_RESULTS_DIR" <<'PYGEN'
import json, sys
from pathlib import Path

manifest_out, out_dir = sys.argv[1:3]
py_exe = sys.executable
run_one = str(Path("run_one_subject.py").resolve())
tasks = []
idx = 0
for subj in range(1, 43):
    for meth in ("infomax", "picard", "fastica"):
        tasks.append({
            "task_id": f"ds004621_sub{subj:02d}_{meth}",
            "impl": meth,
            "impl_idx": idx % 48,
            "round_idx": idx // 48,
            "env": {"AMICA_THREADS": "4", "AMICA_TIMING_VALID": "0", "AMICA_TIMING_INVALID_REASON": "48 fits per node; 8645355"},
            "cmd": [
                py_exe, "-m", "amica_python.benchmark.comparators",
                "--subject", str(subj), "--dataset", "ds004621",
                "--method", meth, "--output-dir", out_dir,
                "--n-components", "64", "--random-state", "42", "--max-iter", "5000",
                "--runner-path", run_one,
            ],
        })
        idx += 1
Path(manifest_out).write_text(json.dumps(tasks, indent=2), encoding="utf-8")
PYGEN

python "$SLURM_SUBMIT_DIR/packed_node_runner.py" \
    --mode cpu --threads "$AMICA_THREADS" --schedule pool \
    --manifest "$MANIFEST_JSON" \
    --out-manifest "${AMICA_RESULTS_DIR}/batch_manifest_ds004621_comp_${SLURM_JOB_ID:-local}.json" \
    --log-dir "${AMICA_RESULTS_DIR}/slot_logs_comp" \
    --tmp-root "$TMP_WORK" --fill-idle-slots
