#!/bin/bash
# Whole-node packed TamIA GPU synthetic benchmark sweep (5 conditions x 20 seeds = 100 tasks,
# packed across 2 TamIA 4x H100 nodes = 50 tasks/node, 1 GPU + 12 CPUs per worker).
# Pass AMICA_SYNTH_CONFIG=configs/benchmark_amica10k.json for the 10,000-iteration sweep.
#
#SBATCH --job-name=synth_jamica_gpu
#SBATCH --account=aip-kjerbi
#SBATCH --partition=gpubase_bynode_b1
# GPU allocation: whole-node 4x H100 SXM 80GB on TamIA (aip-kjerbi, gpubase_bynode_b1, 1 GPU + 12 CPUs per run).
#SBATCH --nodes=1
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=48
#SBATCH --time=02:00:00
#SBATCH --array=0-1
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err
set -o pipefail

cd "$SLURM_SUBMIT_DIR"
mkdir -p logs
REPO_ROOT="$(cd "$SLURM_SUBMIT_DIR/../.." && pwd)"
source "$REPO_ROOT/benchmark/cc_benchmark/tamia_env.sh" || exit 1
source "$REPO_ROOT/benchmark/cc_benchmark/assert_jamica.sh" || exit 1

export JAX_ENABLE_X64=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
unset JAX_COMPILATION_CACHE_DIR

CFG="${AMICA_SYNTH_CONFIG:-configs/benchmark.json}"
OUT_DIR="${AMICA_SYNTH_RESULTS_DIR:-/project/aip-kjerbi/$USER/jamica_paper_results/results/synthetic}"
mkdir -p "$OUT_DIR"

SHARD="${SLURM_ARRAY_TASK_ID:-0}"
TASK_START=$(( SHARD * 50 + 1 ))
TASK_END=$(( TASK_START + 49 ))

TMP_WORK="${SLURM_TMPDIR:-/tmp}/synth_gpu_shard${SHARD}_${SLURM_JOB_ID:-$$}"
mkdir -p "$TMP_WORK"
MANIFEST_JSON="${TMP_WORK}/tasks_synth_gpu_shard${SHARD}.json"

python - "$MANIFEST_JSON" "$CFG" "$OUT_DIR" "$TASK_START" "$TASK_END" <<'PYGEN'
import json, sys
from pathlib import Path

manifest_out, cfg, out_dir, t0_s, t1_s = sys.argv[1:6]
py_exe = sys.executable
runner = str(Path("run_one_synthetic.py").resolve())
tasks = []
for idx, tid in enumerate(range(int(t0_s), int(t1_s) + 1)):
    tasks.append({
        "task_id": f"synth_task{tid:03d}",
        "impl": "jamica_gpu",
        "impl_idx": idx % 4,
        "round_idx": idx // 4,
        "env": {
            "JAX_ENABLE_X64": "1",
            "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
        },
        "cmd": [
            py_exe, runner,
            "--config", cfg,
            "--method", "jax_gpu",
            "--task-index", str(tid),
            "--results-dir", out_dir,
        ],
    })
Path(manifest_out).write_text(json.dumps(tasks, indent=2), encoding="utf-8")
PYGEN

python "$REPO_ROOT/benchmark/cc_benchmark/packed_node_runner.py" \
    --mode gpu --n-gpus 4 --total-cores 48 --schedule pool \
    --manifest "$MANIFEST_JSON" \
    --out-manifest "${OUT_DIR}/batch_manifest_shard${SHARD}_${SLURM_JOB_ID:-local}.json" \
    --log-dir "${OUT_DIR}/slot_logs_shard${SHARD}" \
    --tmp-root "$TMP_WORK"
