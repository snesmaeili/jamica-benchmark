#!/bin/bash
# Synthetic multi-model controls (Supplementary Table S7, Figure 7A-C):
# three-regime non-stationary fixture + stationary control, M=1..10 at 2,000 iterations,
# 10 seeds (0..9) packed 4 runs/node onto 1 TamIA whole node (4x H100 SXM 80GB).
#
# After completion, aggregate all 10 seeds:
#   python run_synthetic_multimodel.py --aggregate-dir "$MM_RESULTS_DIR/synthetic"
#
#SBATCH --job-name=mm_synthetic
#SBATCH --account=aip-kjerbi
#SBATCH --partition=gpubase_bynode_b1
# GPU allocation: whole-node 4x H100 SXM 80GB on TamIA (aip-kjerbi, gpubase_bynode_b1, 1 GPU + 12 CPUs per run).
#SBATCH --nodes=1
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=48
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -o pipefail

cd "$SLURM_SUBMIT_DIR"
mkdir -p logs
REPO_ROOT="$(cd "$SLURM_SUBMIT_DIR/../../.." && pwd)"
source "$REPO_ROOT/benchmark/cc_benchmark/tamia_env.sh" || exit 1
source "$REPO_ROOT/benchmark/cc_benchmark/assert_jamica.sh" || exit 1

export XLA_PYTHON_CLIENT_PREALLOCATE=false
unset JAX_COMPILATION_CACHE_DIR

FIT_SEED_OFFSET="${FIT_SEED_OFFSET:-1000}"
OUT_BASE="${MM_RESULTS_DIR:-/project/aip-kjerbi/$USER/jamica_tamia_multimodel}/synthetic"
mkdir -p "$OUT_BASE"

TMP_WORK="${SLURM_TMPDIR:-/tmp}/mm_synthetic_${SLURM_JOB_ID:-$$}"
mkdir -p "$TMP_WORK"
MANIFEST_JSON="${TMP_WORK}/tasks_mm_synthetic.json"

python - "$MANIFEST_JSON" "$OUT_BASE" "$FIT_SEED_OFFSET" <<'PYGEN'
import json, sys
from pathlib import Path

manifest_out, out_base, offset_s = sys.argv[1:4]
offset = int(offset_s)
py_exe = sys.executable
runner = str(Path("run_synthetic_multimodel.py").resolve())
tasks = []
for s in range(10):
    out_dir = str(Path(out_base) / f"seed{s}")
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    tasks.append({
        "task_id": f"mm_synth_seed{s}",
        "impl": "jamica_gpu",
        "impl_idx": s % 4,
        "round_idx": s // 4,
        "env": {
            "JAX_PLATFORMS": "cuda",
            "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
        },
        "cmd": [
            py_exe, runner,
            "--n-components", "16", "--tseg", "25000", "--n-regimes", "3",
            "--max-h", "10", "--max-iter", "2000",
            "--data-seed", str(s), "--fit-seed", str(offset + s),
            "--sfreq", "250", "--out-dir", out_dir,
        ],
    })
Path(manifest_out).write_text(json.dumps(tasks, indent=2), encoding="utf-8")
PYGEN

python "$REPO_ROOT/benchmark/cc_benchmark/packed_node_runner.py" \
    --mode gpu --n-gpus 4 --total-cores 48 --schedule pool \
    --manifest "$MANIFEST_JSON" \
    --out-manifest "${OUT_BASE}/batch_manifest_${SLURM_JOB_ID:-local}.json" \
    --log-dir "${OUT_BASE}/slot_logs" \
    --tmp-root "$TMP_WORK"

python run_synthetic_multimodel.py --aggregate-dir "$OUT_BASE"
echo "=== DONE 10-seed synthetic multi-model controls -> $OUT_BASE ==="
