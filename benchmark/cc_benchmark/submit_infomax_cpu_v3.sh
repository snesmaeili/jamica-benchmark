#!/bin/bash
# Whole-node packed Extended Infomax real-EEG CPU run on fir (ds004505, 25 subjects, T=4, 48 slots/node).
# Unified cpubase_bynode --exclusive --exclude=fc30620 layout (Item 6b).
# Canonical interleaved multi-method campaign driver: submit_realeeg_cpu_unified.sh.
#
#SBATCH --job-name=amica_v3_infomax
#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --exclude=fc30620
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=192
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
REPO_ROOT="${REPO_ROOT:-$(cd "$SLURM_SUBMIT_DIR/../.." && pwd)}"
export AMICA_BENCH_VENV="${AMICA_BENCH_VENV:-$REPO_ROOT/.venv_fir_cuda129_ac8bbc3}"
source fir_env.sh

export AMICA_THREADS="${AMICA_THREADS:-4}"
export AMICA_RESULTS_DIR="${V3_RESULTS_DIR:-$AMICA_RESULTS_DIR}"
export AMICA_COMPUTE_DIPOLES="${AMICA_COMPUTE_DIPOLES:-1}"
export AMICA_TIMING_VALID=0
export AMICA_TIMING_INVALID_REASON="48 fits per node; 8645355"
mkdir -p "$AMICA_RESULTS_DIR"

TMP_WORK="${SLURM_TMPDIR:-/tmp}/v3_infomax_cpu_${SLURM_JOB_ID:-$$}"
mkdir -p "$TMP_WORK"
MANIFEST_JSON="${TMP_WORK}/tasks_v3_infomax.json"

python - "$MANIFEST_JSON" "$AMICA_RESULTS_DIR" "${AMICA_INPUT_LEVEL:-bids}" "$BIDS_ROOT_DS4505" <<'PYGEN'
import json, sys
from pathlib import Path

manifest_out, out_dir, input_level, bids_root = sys.argv[1:5]
py_exe = sys.executable
run_one = str(Path("run_one_subject.py").resolve())
tasks = [
    {
        "task_id": f"ds004505_sub{subj:02d}_infomax",
        "impl": "infomax",
        "impl_idx": subj - 1,
        "round_idx": 0,
        "env": {"AMICA_THREADS": "4", "AMICA_TIMING_VALID": "0", "AMICA_TIMING_INVALID_REASON": "48 fits per node; 8645355"},
        "cmd": [
            py_exe, "-m", "amica_python.benchmark.comparators",
            "--subject", str(subj), "--method", "infomax",
            "--bids-root", bids_root, "--output-dir", out_dir,
            "--input-level", input_level, "--n-components", "64",
            "--random-state", "42", "--max-iter", "5000",
            "--runner-path", run_one,
        ],
    }
    for subj in range(1, 26)
]
Path(manifest_out).write_text(json.dumps(tasks, indent=2), encoding="utf-8")
PYGEN

python "$SLURM_SUBMIT_DIR/packed_node_runner.py" \
    --mode cpu --threads "$AMICA_THREADS" --schedule pool \
    --manifest "$MANIFEST_JSON" \
    --out-manifest "${AMICA_RESULTS_DIR}/batch_manifest_v3_infomax_${SLURM_JOB_ID:-local}.json" \
    --log-dir "${AMICA_RESULTS_DIR}/slot_logs_infomax" \
    --tmp-root "$TMP_WORK" --fill-idle-slots
