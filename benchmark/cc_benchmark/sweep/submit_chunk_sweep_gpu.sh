#!/bin/bash
# Whole-node packed GPU block-size sweep on TamIA 4x H100 (Decision D3 / R1-04 / R1-17).
#
# Runs ALL 5 GPU implementations (jamica, pAMICA, pyamica, amica-python EM +
# DAAREM) on the EXACT SAME TamIA 4x H100 SXM 80GB hardware and locked stack
# (pins.toml -> frozen jamica ac8bbc3). NEVER reuses archived Trillium timings.
#
# Execution discipline:
#   * TamIA ONLY: --account=aip-kjerbi, --partition=gpubase_bynode_b1 (3h cap),
#     --nodes=1 --gpus-per-node=h100:4 --cpus-per-task=48 (4 runs/node, 1 GPU +
#     12 CPUs each), caches in $SLURM_TMPDIR, XLA_PYTHON_CLIENT_PREALLOCATE=false.
#   * Deterministic 8-subject length-stratified cohort split evenly across 4 nodes
#     (--array=0-3, 2 length-balanced subjects per node -> ~128 cells/node across
#     4 GPUs = ~32 cells/GPU -> ~1.25 h/node expected, 2.4x under 3h cap):
#       Node 0: sub-01 (785k) + sub-02 (1.36M)
#       Node 1: sub-05 (1.04M) + sub-18 (1.16M)
#       Node 2: sub-03 (1.10M) + sub-10 (1.14M)
#       Node 3: sub-22 (1.11M) + sub-13 (1.12M)
#   * Rotates implementation <-> GPU across subjects/chunks under full 4-GPU load.
#
#SBATCH --job-name=jamica_sweep_gpu
#SBATCH --account=aip-kjerbi
#SBATCH --partition=gpubase_bynode_b1
# GPU allocation: whole-node 4x H100 SXM 80GB on TamIA (aip-kjerbi, gpubase_bynode_b1, 1 GPU + 12 CPUs per run).
#SBATCH --nodes=1
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=48
#SBATCH --time=03:00:00
#SBATCH --array=0-3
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
    0) SUBJECTS="1 2" ;;
    1) SUBJECTS="5 18" ;;
    2) SUBJECTS="3 10" ;;
    3) SUBJECTS="22 13" ;;
    *) echo "FATAL: unexpected SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID}" >&2; exit 1 ;;
esac

export SWEEP_RESULTS_DIR="${SWEEP_RESULTS_DIR:-/project/aip-kjerbi/$USER/jamica_tamia_sweep}"
mkdir -p "$SWEEP_RESULTS_DIR"
SWEEP_IMPLS="${SWEEP_IMPLS:-jamica,pamica,pyamica,scott_huberty,scott_huberty_daarem}"
CHUNKS="${SWEEP_CHUNKS:-1024,4096,16384,65536,262144,524288,1048576,full}"
LADDER_ITERS="${SWEEP_LADDER_ITERS:-100,250,500,1000,2000}"

echo "=== Whole-node packed TamIA GPU block-size sweep on $(hostname) (node shard ${SLURM_ARRAY_TASK_ID:-0}, subjects: $SUBJECTS) ==="
# Stage 1: preprocess this node's 2 subjects once into atomic cache.
for SUBJ in $SUBJECTS; do
    JAX_PLATFORMS=cpu python chunk_sweep_cell.py \
        --dataset ds004505 --subject "$SUBJ" --input-level "${AMICA_INPUT_LEVEL:-bids}" \
        --n-components 64 --device gpu --max-iter 3000 \
        --impls "$SWEEP_IMPLS" --out-root "$SWEEP_RESULTS_DIR" --prepare-only
done

TMP_WORK="${SLURM_TMPDIR:-/tmp}/sweep_gpu_${SLURM_JOB_ID:-$$}_${SLURM_ARRAY_TASK_ID:-0}"
mkdir -p "$TMP_WORK"
MANIFEST_JSON="${TMP_WORK}/tasks_sweep_gpu.json"

python - "$MANIFEST_JSON" "$SUBJECTS" "$SWEEP_IMPLS" "$CHUNKS" "$LADDER_ITERS" "${AMICA_INPUT_LEVEL:-bids}" "$SWEEP_RESULTS_DIR" <<'PYGEN'
import json, sys
from pathlib import Path

manifest_out, subj_s, impls_s, chunks_s, ladder_s, level, out_root = sys.argv[1:8]
subjects = [int(s) for s in subj_s.split() if s.strip()]
impls = [x.strip() for x in impls_s.split(",") if x.strip()]
chunks = [x.strip() for x in chunks_s.split(",") if x.strip()]
ladder = [int(x) for x in ladder_s.split(",") if x.strip()]
py_exe = sys.executable
cell_script = str(Path("chunk_sweep_cell.py").resolve())

tasks = []
for s_idx, subj in enumerate(subjects):
    for c_idx, ch in enumerate(chunks):
        for impl_idx, impl in enumerate(impls):
            tasks.append({
                "task_id": f"sub{subj:02d}_{impl}_c{ch}_i3000",
                "impl": impl,
                "impl_idx": impl_idx + c_idx,
                "round_idx": s_idx,
                "env": {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"},
                "cmd": [
                    py_exe, cell_script,
                    "--dataset", "ds004505", "--subject", str(subj),
                    "--input-level", level, "--n-components", "64",
                    "--device", "gpu", "--max-iter", "3000",
                    "--impls", impl, "--chunks", ch, "--ladder-iters", "",
                    "--out-root", out_root, "--skip-existing", "--no-manifest",
                ],
            })
    for l_idx, it in enumerate(sorted(ladder, reverse=True)):
        for impl_idx, impl in enumerate(impls):
            tasks.append({
                "task_id": f"sub{subj:02d}_{impl}_c65536_i{it}",
                "impl": impl,
                "impl_idx": impl_idx + len(chunks) + l_idx,
                "round_idx": s_idx,
                "env": {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"},
                "cmd": [
                    py_exe, cell_script,
                    "--dataset", "ds004505", "--subject", str(subj),
                    "--input-level", level, "--n-components", "64",
                    "--device", "gpu", "--max-iter", str(it),
                    "--impls", impl, "--chunks", "65536", "--ladder-iters", "",
                    "--out-root", out_root, "--skip-existing", "--no-manifest",
                ],
            })

Path(manifest_out).write_text(json.dumps(tasks, indent=2), encoding="utf-8")
print(f"[submit_chunk_sweep_gpu] generated {len(tasks)} packed TamIA GPU sweep tasks -> {manifest_out}")
PYGEN

python "$SLURM_SUBMIT_DIR/../packed_node_runner.py" \
    --mode gpu \
    --n-gpus 4 \
    --total-cores 48 \
    --manifest "$MANIFEST_JSON" \
    --out-manifest "${SWEEP_RESULTS_DIR}/gpu/batch_manifest_node${SLURM_ARRAY_TASK_ID:-0}_${SLURM_JOB_ID:-local}.json" \
    --log-dir "${SWEEP_RESULTS_DIR}/gpu/slot_logs_node${SLURM_ARRAY_TASK_ID:-0}" \
    --tmp-root "$TMP_WORK" \
    --fill-idle-slots

echo "=== DONE TamIA GPU sweep node shard ${SLURM_ARRAY_TASK_ID:-0}. Cells under $SWEEP_RESULTS_DIR/gpu/ ==="
