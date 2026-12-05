#!/bin/bash
# Whole-node packed Figure 2C controlled known-topography audit over all 20 v2 data seeds
# on TamIA 4x H100 (Review A, Decision 5).
#
# Why required: run_one_synthetic.py uses native MNE PCA/whitening and per-seed random
# initialization, whereas run_figure2_topography.py enforces a single shared external
# covariance-eigendecomposition PCA whitener, do_sphere=False, and shared orthogonal QR
# initial unmixing matrix (FIT_SEED=42) across all methods (jamica 3k/10k, Picard
# ortho=False extended=True, Ext. Infomax, FastICA + strict variants).
#
# Packing: 20 v2 seeds (101, 202, ..., 2020) packed 4 runs/node onto 1 whole TamIA node
# (5 seeds/GPU -> ~15-20 min expected = ~1.20 GPU-h; cap 01:30:00 = 6.00 GPU-h).
#
#SBATCH --job-name=amica_fig2_20seeds
#SBATCH --account=aip-kjerbi
#SBATCH --partition=gpubase_bynode_b1
# GPU allocation: whole-node 4x H100 SXM 80GB on TamIA (aip-kjerbi, gpubase_bynode_b1, 1 GPU + 12 CPUs per run).
#SBATCH --nodes=1
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=48
#SBATCH --time=01:30:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
set -euo pipefail

cd "$SLURM_SUBMIT_DIR"          # benchmark/mne_synthetic/
REPO_ROOT="${REPO_ROOT:-$(cd "$SLURM_SUBMIT_DIR/../.." && pwd)}"
CC="$REPO_ROOT/benchmark/cc_benchmark"
source "$CC/tamia_env.sh"
source "$CC/assert_jamica.sh"

export JAX_ENABLE_X64=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export AMICA_FIG2_CONFIG="${AMICA_FIG2_CONFIG:-$SLURM_SUBMIT_DIR/configs/benchmark_v2.json}"
export AMICA_FIGURE2_RESULTS_DIR="${AMICA_FIGURE2_RESULTS_DIR:-/project/aip-kjerbi/$USER/amica_figure2_topography_20seeds}"
mkdir -p "$AMICA_FIGURE2_RESULTS_DIR"

TMP_WORK="${SLURM_TMPDIR:-/tmp}/fig2_20seeds_${SLURM_JOB_ID:-$$}"
mkdir -p "$TMP_WORK"
MANIFEST_JSON="${TMP_WORK}/tasks_fig2_20seeds.json"

python - "$MANIFEST_JSON" "$AMICA_FIG2_CONFIG" "$AMICA_FIGURE2_RESULTS_DIR" <<'PYGEN'
import json, sys
from pathlib import Path

manifest_out, cfg_path, out_root = sys.argv[1:4]
cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
seeds = [int(s) for s in cfg["seeds"]]
py_exe = sys.executable
script = str(Path("run_figure2_topography.py").resolve())

tasks = []
for idx, seed in enumerate(seeds):
    seed_dir = str(Path(out_root) / f"seed_{seed:04d}")
    tasks.append({
        "task_id": f"fig2_seed{seed:04d}",
        "impl": "figure2_topography",
        "impl_idx": idx,
        "round_idx": idx // 4,
        "env": {
            "JAX_PLATFORMS": "cuda",
            "JAX_ENABLE_X64": "1",
            "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
        },
        "cmd": [
            py_exe, script,
            "--config", cfg_path,
            "--data-seed", str(seed),
            "--output-dir", seed_dir,
        ],
    })

Path(manifest_out).write_text(json.dumps(tasks, indent=2), encoding="utf-8")
print(f"[submit_figure2_topography_20seeds] generated {len(tasks)} packed TamIA GPU tasks -> {manifest_out}")
PYGEN

python "$CC/packed_node_runner.py" \
    --mode gpu \
    --n-gpus 4 \
    --total-cores 48 \
    --schedule pool \
    --manifest "$MANIFEST_JSON" \
    --out-manifest "${AMICA_FIGURE2_RESULTS_DIR}/batch_manifest_fig2_20seeds_${SLURM_JOB_ID:-local}.json" \
    --log-dir "${AMICA_FIGURE2_RESULTS_DIR}/slot_logs" \
    --tmp-root "$TMP_WORK" \
    --fill-idle-slots

echo "=== DONE Figure 2C 20-seed audit on TamIA. Results under $AMICA_FIGURE2_RESULTS_DIR ==="
