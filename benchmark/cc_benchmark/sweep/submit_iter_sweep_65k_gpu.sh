#!/bin/bash
# Whole-node packed GPU iteration sweep at fixed 65,536-sample block on TamIA 4x H100
# (Preprint exact design, zenodo.tex:451-456 & 798-806: all 25 ds004505 recordings,
# 64 PCs, block_size=65,536, iteration budgets {100, 250, 500, 1000, 2000, 3000},
# NVML polling every 50 ms).
#
# Execution discipline:
#   * TamIA ONLY: --account=aip-kjerbi, --partition=gpubase_bynode_b1 (3h wall cap),
#     --nodes=1 --gpus-per-node=h100:4 --cpus-per-task=48 (4 runs/node, 1 H100 +
#     12 CPUs each), caches in $SLURM_TMPDIR, XLA_PYTHON_CLIENT_PREALLOCATE=false.
#   * 4 GPU implementations: jamica, pamica, pyamica, scott_huberty (AMICA-Python),
#     with AMICA_NVML_CROSSCHECK=1 (50 ms NVML polling mapped via CUDA_VISIBLE_DEVICES).
#   * All 25 subjects sharded across 3 TamIA nodes (--array=0-2: 9+8+8 subjects):
#       Node 0: subjects 1..9   (~1.5h standalone / ~0.8h incremental reusing i3000)
#       Node 1: subjects 10..17 (~1.3h standalone / ~0.7h incremental)
#       Node 2: subjects 18..25 (~1.3h standalone / ~0.7h incremental)
#   * --skip-existing automatically reuses c65536_i3000 if submit_chunk_sweep_gpu.sh ran first.
#
#SBATCH --job-name=jamica_iter65k_gpu
#SBATCH --account=aip-kjerbi
#SBATCH --partition=gpubase_bynode_b1
# GPU allocation: whole-node 4x H100 SXM 80GB on TamIA (aip-kjerbi, gpubase_bynode_b1, 1 GPU + 12 CPUs per run).
#SBATCH --nodes=1
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=48
#SBATCH --time=03:00:00
#SBATCH --array=0-2
#SBATCH --output=%x-%A_%a.out
#SBATCH --error=%x-%A_%a.err
set -o pipefail

cd "$SLURM_SUBMIT_DIR"          # benchmark/cc_benchmark/sweep/
source ../tamia_env.sh || exit 1
REPO_ROOT="${REPO_ROOT:-$(cd "$SLURM_SUBMIT_DIR/../../.." && pwd)}"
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
"$COMPETITORS_VENV" "$SLURM_SUBMIT_DIR/../check_env.py" verify --venv competitors $STRICT_FLAG || exit 1
"$PAMICA_VENV"      "$SLURM_SUBMIT_DIR/../check_env.py" verify --venv pamica      $STRICT_FLAG || exit 1
source ../assert_jamica.sh || exit 1

export AMICA_DISABLE_EARLYSTOP="${AMICA_DISABLE_EARLYSTOP:-1}"
export AMICA_TIMING_VALID=1
export AMICA_NVML_CROSSCHECK=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false

gpu_check() {
    "$1" - "$2" <<'PYCHK'
import importlib.util as u, sys
label = sys.argv[1]
ok = True
if u.find_spec("jax") is not None:
    import jax
    devs = jax.devices()
    ok = any(getattr(d, "platform", "") in ("gpu", "cuda", "rocm") for d in devs)
    print(f"  {label} jax devices: {devs}")
if u.find_spec("torch") is not None:
    import torch
    ok = torch.cuda.is_available()
    print(f"  {label} torch {torch.__version__} cuda: {ok} (n_gpus={torch.cuda.device_count()})")
sys.exit(0 if ok else 1)
PYCHK
}
JAX_PLATFORMS=cuda gpu_check "$AMICA_PYTHON_VENV" jamica      || { echo "FATAL: jamica venv cannot see GPU" >&2; exit 1; }
gpu_check "$COMPETITORS_VENV"  competitors || { echo "FATAL: competitors venv cannot see GPU" >&2; exit 1; }
gpu_check "$PAMICA_VENV"       pamica      || { echo "FATAL: pamica venv cannot see GPU" >&2; exit 1; }
nvidia-smi --query-gpu=index,name,memory.used,memory.total,compute_mode --format=csv,noheader || true

case "${SLURM_ARRAY_TASK_ID:-0}" in
    0) SUBJECTS="1 2 3 4 5 6 7 8 9" ;;
    1) SUBJECTS="10 11 12 13 14 15 16 17" ;;
    2) SUBJECTS="18 19 20 21 22 23 24 25" ;;
    *) echo "FATAL: unexpected SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID}" >&2; exit 1 ;;
esac

export SWEEP_RESULTS_DIR="${SWEEP_RESULTS_DIR:-/project/aip-kjerbi/$USER/jamica_tamia_sweep}"
mkdir -p "$SWEEP_RESULTS_DIR"
SWEEP_IMPLS="${SWEEP_IMPLS:-jamica,jamica_mixed,pamica,pyamica,scott_huberty}"
ITER_BUDGETS="${SWEEP_ITER_BUDGETS:-3000,2000,1000,500,250,100}"
FIXED_BLOCK="${SWEEP_FIXED_BLOCK:-65536}"

echo "=== Whole-node packed TamIA GPU 65k-block iter sweep on $(hostname) (shard ${SLURM_ARRAY_TASK_ID:-0}, subjects: $SUBJECTS, NVML 50 ms) ==="
for SUBJ in $SUBJECTS; do
    JAX_PLATFORMS=cpu python chunk_sweep_cell.py \
        --dataset ds004505 --subject "$SUBJ" --input-level "${AMICA_INPUT_LEVEL:-bids}" \
        --n-components 64 --device gpu --max-iter 3000 \
        --impls "$SWEEP_IMPLS" --out-root "$SWEEP_RESULTS_DIR" --prepare-only
done

TMP_WORK="${SLURM_TMPDIR:-/tmp}/iter65k_gpu_${SLURM_JOB_ID:-$$}_${SLURM_ARRAY_TASK_ID:-0}"
mkdir -p "$TMP_WORK"
MANIFEST_JSON="${TMP_WORK}/tasks_iter65k_gpu.json"
WARMUP_MANIFEST_JSON="${TMP_WORK}/warmup_iter65k_gpu.json"

python - "$MANIFEST_JSON" "$WARMUP_MANIFEST_JSON" "$SUBJECTS" "$SWEEP_IMPLS" "$ITER_BUDGETS" "$FIXED_BLOCK" "${AMICA_INPUT_LEVEL:-bids}" "$SWEEP_RESULTS_DIR" <<'PYGEN'
import json, sys
from pathlib import Path

manifest_out, warmup_out, subj_s, impls_s, iters_s, block_s, level, out_root = sys.argv[1:9]
subjects = [int(s) for s in subj_s.split() if s.strip()]
impls = [x.strip() for x in impls_s.split(",") if x.strip()]
iters = sorted([int(x) for x in iters_s.split(",") if x.strip()], reverse=True)
py_exe = sys.executable
cell_script = str(Path("chunk_sweep_cell.py").resolve())

# Untimed lightweight warm-up: ONE 5-iter fit per GPU impl on this node into gpu/warmup/ (is_warmup=True).
warmup_tasks = []
for impl_idx, impl in enumerate(impls):
    warmup_tasks.append({
        "task_id": f"warmup_sub{subjects[0]:02d}_{impl}",
        "impl": impl,
        "impl_idx": impl_idx,
        "round_idx": 0,
        "is_warmup": True,
        "env": {
            "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
            "AMICA_NVML_CROSSCHECK": "1",
            "AMICA_IS_WARMUP": "1",
        },
        "cmd": [
            py_exe, cell_script,
            "--dataset", "ds004505", "--subject", str(subjects[0]),
            "--input-level", level, "--n-components", "64",
            "--device", "gpu", "--max-iter", "5", "--seed", "999",
            "--impls", impl, "--chunks", block_s, "--ladder-iters", "",
            "--out-root", out_root, "--no-manifest", "--is-warmup",
        ],
    })

tasks = []
# Slowest iteration budgets first; rotate impl <-> GPU across (subject, budget).
for s_idx, subj in enumerate(subjects):
    for it_idx, it in enumerate(iters):
        for impl_idx, impl in enumerate(impls):
            tasks.append({
                "task_id": f"sub{subj:02d}_{impl}_c{block_s}_i{it}",
                "impl": impl,
                "impl_idx": impl_idx,
                "round_idx": s_idx * len(iters) + it_idx,
                "env": {
                    "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
                    "AMICA_NVML_CROSSCHECK": "1",
                },
                "cmd": [
                    py_exe, cell_script,
                    "--dataset", "ds004505", "--subject", str(subj),
                    "--input-level", level, "--n-components", "64",
                    "--device", "gpu", "--max-iter", str(it),
                    "--impls", impl, "--chunks", block_s, "--ladder-iters", "",
                    "--out-root", out_root, "--skip-existing", "--no-manifest",
                ],
            })

Path(warmup_out).write_text(json.dumps(warmup_tasks, indent=2), encoding="utf-8")
Path(manifest_out).write_text(json.dumps(tasks, indent=2), encoding="utf-8")
print(f"[submit_iter_sweep_65k_gpu] generated {len(warmup_tasks)} warmup + {len(tasks)} timed TamIA GPU tasks -> {manifest_out}")
PYGEN

python "$SLURM_SUBMIT_DIR/../packed_node_runner.py" \
    --mode gpu \
    --n-gpus 4 \
    --total-cores 48 \
    --schedule pool \
    --warmup-manifest "$WARMUP_MANIFEST_JSON" \
    --manifest "$MANIFEST_JSON" \
    --out-manifest "${SWEEP_RESULTS_DIR}/gpu/batch_manifest_iter65k_node${SLURM_ARRAY_TASK_ID:-0}_${SLURM_JOB_ID:-local}.json" \
    --log-dir "${SWEEP_RESULTS_DIR}/gpu/slot_logs_iter65k_node${SLURM_ARRAY_TASK_ID:-0}" \
    --tmp-root "$TMP_WORK" \
    --fill-idle-slots

echo "=== DONE TamIA GPU 65k-block iter sweep shard ${SLURM_ARRAY_TASK_ID:-0}. Cells under $SWEEP_RESULTS_DIR/gpu/ ==="
