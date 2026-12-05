#!/bin/bash
# Whole-node packed TamIA GPU iteration-curve on two replication recordings (Review A, Decision 6):
#   * Eyes-closed ds004504 sub-37 (19 ch -> 15 PCs, 50 Hz notch, 250 Hz)
#   * Eyes-open  ds004621 sub-01 (127 ch -> 64 PCs, 50 Hz notch, 250 Hz)
#
# Same protocol as Table S4 (submit_iter_curve_gpu.sh):
#   * 4 GPU implementations (amica_python_jax_chunked, pamica_torch, scott_huberty_torch,
#     pyamica_torch; DAAREM excluded per Decision 14).
#   * 4 iteration budgets {100, 400, 700, 1000} x 3 seeds {0, 1, 2} x 2 recordings = 96 runs
#     packed onto 1 whole TamIA 4x H100 node (24 runs/GPU -> ~0.45 h exp / 2.00 h cap).
#   * NVML 50 ms polling (--nvml-crosscheck), caches in $SLURM_TMPDIR,
#     XLA_PYTHON_CLIENT_PREALLOCATE=false.
#
#SBATCH --job-name=amica_iter_extra_gpu
#SBATCH --account=aip-kjerbi
#SBATCH --partition=gpubase_bynode_b1
# GPU allocation: whole-node 4x H100 SXM 80GB on TamIA (aip-kjerbi, gpubase_bynode_b1, 1 GPU + 12 CPUs per run).
#SBATCH --nodes=1
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=48
#SBATCH --time=02:00:00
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
export AMICA_TIMING_VALID=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false

OUT_BASE="${AMICA_MEM_RESULTS:-/project/aip-kjerbi/$USER/amica_mem}/itercurve_extra/gpu"
mkdir -p "$OUT_BASE/ds004504" "$OUT_BASE/ds004621"
SEEDS="${AMICA_SEEDS:-0,1,2}"
ITERS="${AMICA_ITERS:-100 400 700 1000}"
CHUNK="${AMICA_MEM_CHUNK:-auto}"

AMICA_COMPARATOR_RESULTS="$OUT_BASE/ds004504" JAX_PLATFORMS=cpu python ../comparator/implementation_perf.py \
    --dataset ds004504 --subject 37 --input-level bids --n-components 15 --max-iter 100 \
    --seeds "${SEEDS%%,*}" --out-tag _prep_input --prepare-only
AMICA_COMPARATOR_RESULTS="$OUT_BASE/ds004621" JAX_PLATFORMS=cpu python ../comparator/implementation_perf.py \
    --dataset ds004621 --subject 1 --input-level bids --n-components 64 --max-iter 100 \
    --seeds "${SEEDS%%,*}" --out-tag _prep_input --prepare-only

TMP_WORK="${SLURM_TMPDIR:-/tmp}/iter_extra_gpu_${SLURM_JOB_ID:-$$}"
mkdir -p "$TMP_WORK"
MANIFEST_JSON="${TMP_WORK}/tasks_iter_extra_gpu.json"
WARMUP_MANIFEST_JSON="${TMP_WORK}/warmup_iter_extra_gpu.json"

python - "$MANIFEST_JSON" "$WARMUP_MANIFEST_JSON" "$OUT_BASE" "$CHUNK" "$SEEDS" "$ITERS" <<'PYGEN'
import json, sys
from pathlib import Path

manifest_out, warmup_out, out_base, chunk, seeds_s, iters_s = sys.argv[1:7]
gpu_impls = [
    "amica_python_jax_chunked",
    "amica_python_jax_mixed",
    "pamica_torch",
    "scott_huberty_torch",
    "pyamica_torch",
]
recs = [
    ("ds004621", 1,  64, f"{out_base}/ds004621/_prep_input/input_sub-01.npz"),
    ("ds004504", 37, 15, f"{out_base}/ds004504/_prep_input/input_sub-37.npz"),
]
seeds = [int(s) for s in seeds_s.split(",") if s.strip()]
iters = [int(x) for x in iters_s.split() if x.strip()]
py_exe = sys.executable
script = str((Path("..") / "comparator" / "implementation_perf.py").resolve())

def _build_cmd(ds: str, subj: int, ncomp: int, npz: str, keep: str, max_iter: int, seed: int, out_tag: str) -> list[str]:
    skip = ["amica_python_numpy", "amica_python_jax", "scott_huberty_torch_daarem"] + [
        x for x in gpu_impls if x != keep and x != "amica_python_jax_mixed"
    ]
    cmd = [
        py_exe, script,
        "--dataset", ds, "--subject", str(subj), "--input-level", "bids",
        "--n-components", str(ncomp), "--max-iter", str(max_iter), "--seeds", str(seed),
        "--cached-input", npz, "--no-summary",
        "--amica-device", "gpu", "--competitor-device", "gpu",
        "--amica-chunk-size", chunk, "--nvml-crosscheck",
        "--out-tag", out_tag,
        "--skip", *skip,
    ]
    if keep == "amica_python_jax_mixed":
        cmd.append("--include-mixed")
    return cmd

# Untimed lightweight warm-up: ONE 5-iter fit per GPU impl on this node into warmup/ (is_warmup=True).
w_ds, w_subj, w_ncomp, w_npz = recs[0]
warmup_tasks = []
for impl_idx, keep in enumerate(gpu_impls):
    warmup_tasks.append({
        "task_id": f"warmup_{w_ds}_{keep}",
        "impl": keep,
        "impl_idx": impl_idx,
        "round_idx": 0,
        "is_warmup": True,
        "env": {
            "AMICA_COMPARATOR_RESULTS": f"{out_base}/{w_ds}",
            "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
            "AMICA_IS_WARMUP": "1",
        },
        "cmd": _build_cmd(w_ds, w_subj, w_ncomp, w_npz, keep, 5, 999, "warmup"),
    })

tasks = []
for rec_idx, (ds, subj, ncomp, npz) in enumerate(recs):
    for r_idx, seed in enumerate(seeds):
        for it in sorted(iters, reverse=True):
            for impl_idx, keep in enumerate(gpu_impls):
                tasks.append({
                    "task_id": f"{ds}_{keep}_iter{it}_seed{seed}",
                    "impl": keep,
                    "impl_idx": impl_idx,
                    "round_idx": rec_idx * len(seeds) + r_idx,
                    "env": {
                        "AMICA_COMPARATOR_RESULTS": f"{out_base}/{ds}",
                        "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
                    },
                    "cmd": _build_cmd(ds, subj, ncomp, npz, keep, it, seed, f"iter{it}"),
                })

Path(warmup_out).write_text(json.dumps(warmup_tasks, indent=2), encoding="utf-8")
Path(manifest_out).write_text(json.dumps(tasks, indent=2), encoding="utf-8")
print(f"[submit_iter_curve_extra_gpu] generated {len(warmup_tasks)} warmup + {len(tasks)} timed TamIA GPU tasks -> {manifest_out}")
PYGEN

python "$SLURM_SUBMIT_DIR/packed_node_runner.py" \
    --mode gpu \
    --n-gpus 4 \
    --total-cores 48 \
    --schedule pool \
    --warmup-manifest "$WARMUP_MANIFEST_JSON" \
    --manifest "$MANIFEST_JSON" \
    --out-manifest "${OUT_BASE}/batch_manifest_extra_gpu_${SLURM_JOB_ID:-local}.json" \
    --log-dir "${OUT_BASE}/slot_logs" \
    --tmp-root "$TMP_WORK" \
    --fill-idle-slots

python "$SLURM_SUBMIT_DIR/../comparator/audit_mixed_vs_f64.py" \
    --mode comparator \
    --root "$OUT_BASE"

echo "=== DONE TamIA GPU 1000-iter extra curve (ds004504 sub-37 & ds004621 sub-01). Results under $OUT_BASE ==="
