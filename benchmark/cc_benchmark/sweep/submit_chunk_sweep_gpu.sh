#!/bin/bash
# Whole-node packed GPU block-size sweep on TamIA 4x H100 (Preprint exact design:
# all 25 ds004505 recordings, 64 PCs, 3,000 iterations, 8 blocks, NVML polling 50 ms).
#
# Execution discipline:
#   * TamIA ONLY: --account=aip-kjerbi, --partition=gpubase_bynode_b1 (3h wall cap),
#     --nodes=1 --gpus-per-node=h100:4 --cpus-per-task=48 (4 runs/node, 1 H100 +
#     12 CPUs each), caches in $SLURM_TMPDIR, XLA_PYTHON_CLIENT_PREALLOCATE=false.
#   * 4 GPU implementations: jamica, pamica, pyamica, scott_huberty (AMICA-Python),
#     with AMICA_NVML_CROSSCHECK=1 (50 ms NVML polling mapped via CUDA_VISIBLE_DEVICES).
#   * Blocks: 1024, 4096, 16384, 65536, 262144, 524288, 1048576 (only recordings strictly
#     longer than the block — 20 of 25 exceed 1,048,576) and full batch (all 25).
#   * All 25 subjects (--array=1-25, 1 subject per 4-GPU TamIA node -> 28-32 cells across
#     4 GPUs via --schedule pool with longest blocks launched first -> ~1.5-2.0 h/node,
#     safely under gpubase_bynode_b1's 3:00:00 cap even on longest sub-02).
#   * Rotates implementation <-> GPU across blocks under full 4-GPU load (--fill-idle-slots).
#   * NEVER reuses archived Trillium timings; all runs use frozen jamica 0820572 + pins.toml.
#
#SBATCH --job-name=jamica_sweep_gpu
#SBATCH --account=aip-kjerbi
#SBATCH --partition=gpubase_bynode_b1
# GPU allocation: whole-node 4x H100 SXM 80GB on TamIA (aip-kjerbi, gpubase_bynode_b1, 1 GPU + 12 CPUs per run).
#SBATCH --nodes=1
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=48
#SBATCH --time=03:00:00
#SBATCH --array=1-25
#SBATCH --output=%x-%A_%a.out
#SBATCH --error=%x-%A_%a.err
set -euo pipefail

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

SUBJ="${SLURM_ARRAY_TASK_ID:-1}"
export SWEEP_RESULTS_DIR="${SWEEP_RESULTS_DIR:-/project/aip-kjerbi/$USER/jamica_tamia_sweep}"
mkdir -p "$SWEEP_RESULTS_DIR"
SWEEP_IMPLS="${SWEEP_IMPLS:-jamica,jamica_mixed,pamica,pyamica,scott_huberty}"
# Launch smallest/slowest blocks first (c=1024 scott_huberty ~1.6-1.9h) so pool finishes <2h.
CHUNKS="${SWEEP_CHUNKS:-1024,4096,16384,65536,262144,524288,1048576,full}"

echo "=== Whole-node packed TamIA GPU block-size sweep on $(hostname) (sub-$(printf '%02d' "$SUBJ"), 4x H100, NVML 50 ms) ==="
# Stage 1: preprocess this subject once into atomic cache.
JAX_PLATFORMS=cpu python chunk_sweep_cell.py \
    --dataset ds004505 --subject "$SUBJ" --input-level "${AMICA_INPUT_LEVEL:-bids}" \
    --n-components 64 --device gpu --max-iter 3000 \
    --impls "$SWEEP_IMPLS" --out-root "$SWEEP_RESULTS_DIR" --prepare-only

TMP_WORK="${SLURM_TMPDIR:-/tmp}/sweep_gpu_${SLURM_JOB_ID:-$$}_sub${SUBJ}"
mkdir -p "$TMP_WORK"
MANIFEST_JSON="${TMP_WORK}/tasks_sweep_gpu_sub${SUBJ}.json"
WARMUP_MANIFEST_JSON="${TMP_WORK}/warmup_sweep_gpu_sub${SUBJ}.json"

python - "$MANIFEST_JSON" "$WARMUP_MANIFEST_JSON" "$SUBJ" "$SWEEP_IMPLS" "$CHUNKS" "${AMICA_INPUT_LEVEL:-bids}" "$SWEEP_RESULTS_DIR" <<'PYGEN'
import json, sys
from pathlib import Path

manifest_out, warmup_out, subj_s, impls_s, chunks_s, level, out_root = sys.argv[1:8]
subj = int(subj_s)
impls = [x.strip() for x in impls_s.split(",") if x.strip()]
chunks = [x.strip() for x in chunks_s.split(",") if x.strip()]
py_exe = sys.executable
cell_script = str(Path("chunk_sweep_cell.py").resolve())

# Untimed lightweight warm-up: ONE 5-iter fit per GPU impl at block=65536 into gpu/warmup/ (is_warmup=True).
warmup_tasks = []
for impl_idx, impl in enumerate(impls):
    warmup_tasks.append({
        "task_id": f"warmup_sub{subj:02d}_{impl}",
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
            "--dataset", "ds004505", "--subject", str(subj),
            "--input-level", level, "--n-components", "64",
            "--device", "gpu", "--max-iter", "5", "--seed", "999",
            "--impls", impl, "--chunks", "65536", "--ladder-iters", "",
            "--out-root", out_root, "--no-manifest", "--is-warmup",
        ],
    })

tasks = []
# Order slowest block first (1024 -> full) and rotate impl <-> GPU across blocks.
for c_idx, ch in enumerate(chunks):
    for impl_idx, impl in enumerate(impls):
        tasks.append({
            "task_id": f"sub{subj:02d}_{impl}_c{ch}_i3000",
            "impl": impl,
            "impl_idx": impl_idx,
            "round_idx": c_idx,
            "env": {
                "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
                "AMICA_NVML_CROSSCHECK": "1",
            },
            "cmd": [
                py_exe, cell_script,
                "--dataset", "ds004505", "--subject", str(subj),
                "--input-level", level, "--n-components", "64",
                "--device", "gpu", "--max-iter", "3000",
                "--impls", impl, "--chunks", ch, "--ladder-iters", "",
                "--out-root", out_root, "--skip-existing", "--no-manifest",
            ],
        })

Path(warmup_out).write_text(json.dumps(warmup_tasks, indent=2), encoding="utf-8")
Path(manifest_out).write_text(json.dumps(tasks, indent=2), encoding="utf-8")
print(f"[submit_chunk_sweep_gpu] generated {len(warmup_tasks)} warmup + {len(tasks)} timed TamIA GPU tasks for sub-{subj:02d} -> {manifest_out}")
PYGEN

python "$SLURM_SUBMIT_DIR/../packed_node_runner.py" \
    --mode gpu \
    --n-gpus 4 \
    --total-cores 48 \
    --schedule pool \
    --warmup-manifest "$WARMUP_MANIFEST_JSON" \
    --manifest "$MANIFEST_JSON" \
    --out-manifest "${SWEEP_RESULTS_DIR}/gpu/batch_manifest_sub$(printf '%02d' "$SUBJ")_${SLURM_JOB_ID:-local}.json" \
    --log-dir "${SWEEP_RESULTS_DIR}/gpu/slot_logs_sub$(printf '%02d' "$SUBJ")" \
    --tmp-root "$TMP_WORK" \
    --fill-idle-slots

# Final output-count gate: verify exact expected non-error timed JSON count (40 for >1M subjects, 35 for <=1M).
JAX_PLATFORMS=cpu python chunk_sweep_cell.py \
    --dataset ds004505 --subject "$SUBJ" --input-level "${AMICA_INPUT_LEVEL:-bids}" \
    --n-components 64 --device gpu --max-iter 3000 \
    --impls "$SWEEP_IMPLS" --chunks "$CHUNKS" --out-root "$SWEEP_RESULTS_DIR" \
    --verify-outputs

echo "=== DONE TamIA GPU block-size sweep sub-$(printf '%02d' "$SUBJ"). Cells under $SWEEP_RESULTS_DIR/gpu/ ==="
