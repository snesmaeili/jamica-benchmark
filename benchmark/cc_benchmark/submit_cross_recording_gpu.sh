#!/bin/bash
# ==============================================================================
# STATUS: REMOVED FROM CAMPAIGN (Review A 1.15 — Table S5 deleted)
# ==============================================================================
# Replaced by the 1,000-iteration cross-recording runs in
# submit_iter_curve_extra_gpu.sh. Queued for Phase 2 deletion alongside
# scripts/paper/figures/make_tab_cross_recording.py. Do NOT submit.
# ==============================================================================
# Whole-node packed cross-recording agreement on TamIA (Supplementary Table S5, GPU).
#
# Runs both replication recordings (ds004504 sub-37 15 PCs; ds004621 sub-01 64 PCs)
# across all 5 GPU implementations (10 runs, 100 iters, AMICA_DISABLE_EARLYSTOP=1,
# --agreement-mode shared W_0=I, NVML whole-GPU cross-check) packed onto 1 whole
# TamIA 4x H100 node (aip-kjerbi, gpubase_bynode_b1, 1 GPU + 12 CPUs/run, caches
# in $SLURM_TMPDIR, XLA_PYTHON_CLIENT_PREALLOCATE=false, rotating impl <-> GPU).
#
#SBATCH --job-name=jamica_crossrec_gpu
#SBATCH --account=aip-kjerbi
#SBATCH --partition=gpubase_bynode_b1
# GPU allocation: whole-node 4x H100 SXM 80GB on TamIA (aip-kjerbi, gpubase_bynode_b1, 1 GPU + 12 CPUs per run).
#SBATCH --nodes=1
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=48
#SBATCH --time=01:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
set -o pipefail

cd "$SLURM_SUBMIT_DIR"          # benchmark/cc_benchmark/
source tamia_env.sh || exit 1

REPO_ROOT="${REPO_ROOT:-$(cd "$SLURM_SUBMIT_DIR/../.." && pwd)}"
export AMICA_PYTHON_VENV="${AMICA_PYTHON_VENV:-${AMICA_BENCH_VENV}/bin/python}"
_TAMIA_USER_ROOT="${TAMIA_BENCH_ROOT:-/project/aip-kjerbi/$USER/jamica_opt_bench}"
if [ -z "${COMPETITORS_VENV:-}" ]; then
    if [ -x "$REPO_ROOT/.venv_competitors/bin/python" ]; then
        COMPETITORS_VENV="$REPO_ROOT/.venv_competitors/bin/python"
    else
        COMPETITORS_VENV="${_TAMIA_USER_ROOT}/.venv_competitors/bin/python"
    fi
fi
export COMPETITORS_VENV
if [ -z "${PAMICA_VENV:-}" ]; then
    if [ -x "$REPO_ROOT/.venv_pamica/bin/python" ]; then
        PAMICA_VENV="$REPO_ROOT/.venv_pamica/bin/python"
    else
        PAMICA_VENV="${_TAMIA_USER_ROOT}/.venv_pamica/bin/python"
    fi
fi
export PAMICA_VENV
for _v in "$AMICA_PYTHON_VENV" "$COMPETITORS_VENV" "$PAMICA_VENV"; do
    [ -x "$_v" ] || { echo "FATAL: no interpreter at $_v" >&2; exit 1; }
done

STRICT_FLAG="--strict"
[ "${AMICA_ALLOW_STACK_DRIFT:-0}" = "1" ] && STRICT_FLAG=""
"$COMPETITORS_VENV" "$SLURM_SUBMIT_DIR/check_env.py" verify --venv competitors $STRICT_FLAG || exit 1
"$PAMICA_VENV"      "$SLURM_SUBMIT_DIR/check_env.py" verify --venv pamica      $STRICT_FLAG || exit 1
source "$SLURM_SUBMIT_DIR/assert_jamica.sh" || exit 1

export AMICA_DISABLE_EARLYSTOP="${AMICA_DISABLE_EARLYSTOP:-1}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false

OUT_BASE="${CROSSREC_RESULTS_DIR:-/project/aip-kjerbi/$USER/jamica_v030/cross_recording}"
mkdir -p "$OUT_BASE/ds004504" "$OUT_BASE/ds004621"

AMICA_COMPARATOR_RESULTS="$OUT_BASE/ds004504" JAX_PLATFORMS=cpu python ../comparator/implementation_perf.py \
    --dataset ds004504 --subject 37 --input-level bids --n-components 15 --max-iter 100 \
    --out-tag gpu --prepare-only
AMICA_COMPARATOR_RESULTS="$OUT_BASE/ds004621" JAX_PLATFORMS=cpu python ../comparator/implementation_perf.py \
    --dataset ds004621 --subject 1 --input-level bids --n-components 64 --max-iter 100 \
    --out-tag gpu --prepare-only

TMP_WORK="${SLURM_TMPDIR:-/tmp}/crossrec_gpu_${SLURM_JOB_ID:-$$}"
mkdir -p "$TMP_WORK"
MANIFEST_JSON="${TMP_WORK}/tasks_crossrec_gpu.json"

python - "$MANIFEST_JSON" "$OUT_BASE" <<'PYGEN'
import json, sys
from pathlib import Path

manifest_out, out_base = sys.argv[1:3]
gpu_impls = [
    "amica_python_jax_chunked",
    "amica_python_jax_mixed",
    "pamica_torch",
    "scott_huberty_torch",
    "pyamica_torch",
]
recs = [
    ("ds004504", 37, 15, f"{out_base}/ds004504/gpu/input_sub-37.npz"),
    ("ds004621", 1,  64, f"{out_base}/ds004621/gpu/input_sub-01.npz"),
]
py_exe = sys.executable
script = str((Path("..") / "comparator" / "implementation_perf.py").resolve())

tasks = []
for r_idx, (ds, subj, ncomp, npz) in enumerate(recs):
    for impl_idx, keep in enumerate(gpu_impls):
        skip = ["amica_python_numpy", "amica_python_jax", "scott_huberty_torch_daarem"] + [
            x for x in gpu_impls if x != keep and x != "amica_python_jax_mixed"
        ]
        cmd = [
            py_exe, script,
            "--dataset", ds, "--subject", str(subj), "--input-level", "bids",
            "--n-components", str(ncomp), "--max-iter", "100",
            "--cached-input", npz, "--no-summary",
            "--amica-device", "gpu", "--competitor-device", "gpu",
            "--amica-chunk-size", "auto", "--nvml-crosscheck", "--agreement-mode",
            "--out-tag", "gpu",
            "--skip", *skip,
        ]
        if keep == "amica_python_jax_mixed":
            cmd.append("--include-mixed")
        tasks.append({
            "task_id": f"{ds}_{keep}",
            "impl": keep,
            "impl_idx": impl_idx,
            "round_idx": r_idx,
            "env": {
                "AMICA_COMPARATOR_RESULTS": f"{out_base}/{ds}",
                "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
            },
            "cmd": cmd,
        })

Path(manifest_out).write_text(json.dumps(tasks, indent=2), encoding="utf-8")
print(f"[submit_cross_recording_gpu] generated {len(tasks)} packed TamIA GPU tasks -> {manifest_out}")
PYGEN

python "$SLURM_SUBMIT_DIR/packed_node_runner.py" \
    --mode gpu \
    --n-gpus 4 \
    --total-cores 48 \
    --manifest "$MANIFEST_JSON" \
    --out-manifest "${OUT_BASE}/batch_manifest_crossrec_gpu_${SLURM_JOB_ID:-local}.json" \
    --log-dir "${OUT_BASE}/slot_logs_gpu" \
    --tmp-root "$TMP_WORK" \
    --fill-idle-slots

python "$SLURM_SUBMIT_DIR/../comparator/audit_mixed_vs_f64.py" \
    --mode comparator \
    --root "$OUT_BASE"

echo "=== DONE packed TamIA cross-recording GPU agreement. Results under $OUT_BASE/ ==="
