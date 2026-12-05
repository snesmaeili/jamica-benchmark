#!/bin/bash
# Whole-node packed GPU iteration-curve campaign on TamIA (4x H100 SXM 80GB).
#
# Execution discipline:
#   * TamIA ONLY: --account=aip-kjerbi, --partition=gpubase_bynode_b1 (3h cap),
#     --nodes=1 --gpus-per-node=h100:4 --cpus-per-task=48 (4 runs/node, 1 GPU +
#     12 CPUs each: GPU 0/0-11, GPU 1/12-23, GPU 2/24-35, GPU 3/36-47).
#   * All 48 runs (4 GPU impls excl. DAAREM x 4 iter caps {100, 400, 700, 1000} x
#     3 rounds/seeds {0,1,2}) pack onto 1 whole TamIA node, rotating implementation <->
#     GPU slot across rounds under uniform 4-GPU full-node load (--fill-idle-slots).
#   * All caches live in $SLURM_TMPDIR; XLA_PYTHON_CLIENT_PREALLOCATE=false for
#     JAX runners; NVML whole-GPU peak + framework allocator peak recorded side
#     by side (Decision 9); iter100 supplies canonical GPU memory fixture (R1-17).
#   * Fixed-iter mode (AMICA_DISABLE_EARLYSTOP=1, R1-10) + OLS slope separates
#     fixed JIT/init intercept from steady-state ms/iter without dead warm-up (R1-08).
#
# NOTE: Campaign runs ONLY after jamica-benchmark repins to frozen jamica 0820572.
#
#SBATCH --job-name=amica_iter_curve_gpu
#SBATCH --account=aip-kjerbi
#SBATCH --partition=gpubase_bynode_b1
# GPU allocation: whole-node 4x H100 SXM 80GB on TamIA (aip-kjerbi, gpubase_bynode_b1, 1 GPU + 12 CPUs per run).
#SBATCH --nodes=1
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=48
#SBATCH --time=03:00:00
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

export AMICA_COMPARATOR_RESULTS="${AMICA_MEM_RESULTS:-/project/aip-kjerbi/$USER/amica_mem}/itercurve/gpu"
mkdir -p "$AMICA_COMPARATOR_RESULTS"

echo "=== Whole-node packed TamIA GPU iteration curve (4x H100, 12 CPUs/GPU, caches in SLURM_TMPDIR) ==="
nvidia-smi --query-gpu=index,name,memory.used,memory.total,compute_mode --format=csv,noheader || true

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

DS="${AMICA_MEM_DATASET:-ds004505}"
SUBJ="${AMICA_MEM_SUBJECT:-1}"
NCOMP="${AMICA_MEM_NCOMP:-64}"
CHUNK="${AMICA_MEM_CHUNK:-auto}"
SEEDS="${AMICA_SEEDS:-0,1,2}"
ITERS="${AMICA_ITERS:-100 400 700 1000}"

TMP_WORK="${SLURM_TMPDIR:-/tmp}/itercurve_gpu_${SLURM_JOB_ID:-$$}"
mkdir -p "$TMP_WORK"
PREP_TAG="itercurve_gpu/_prep_input"

JAX_PLATFORMS=cpu python ../comparator/implementation_perf.py \
    --dataset "$DS" --subject "$SUBJ" --input-level "${AMICA_INPUT_LEVEL:-bids}" \
    --n-components "$NCOMP" --max-iter 100 --seeds "${SEEDS%%,*}" \
    --out-tag "$PREP_TAG" --prepare-only

SUBJ_TAG=$(printf "sub-%02d" "$SUBJ")
[ "$DS" = "mne_sample" ] && SUBJ_TAG="mne_sample"
CACHED_NPZ="${AMICA_COMPARATOR_RESULTS}/${PREP_TAG}/input_${SUBJ_TAG}.npz"
[ -f "$CACHED_NPZ" ] || { echo "FATAL: missing preprocessed input $CACHED_NPZ" >&2; exit 1; }

MANIFEST_JSON="${TMP_WORK}/tasks_itercurve_gpu.json"
WARMUP_MANIFEST_JSON="${TMP_WORK}/prewarm_tasks_gpu.json"
python - "$MANIFEST_JSON" "$WARMUP_MANIFEST_JSON" "$CACHED_NPZ" "$DS" "$SUBJ" "${AMICA_INPUT_LEVEL:-bids}" "$NCOMP" "$CHUNK" "$SEEDS" "$ITERS" <<'PYGEN'
import json, sys
from pathlib import Path

manifest_out, warmup_out, cached_npz, ds, subj, level, ncomp, chunk, seeds_s, iters_s = sys.argv[1:11]
gpu_impls = [
    "amica_python_jax_chunked",
    "amica_python_jax_mixed",
    "pamica_torch",
    "scott_huberty_torch",
    "pyamica_torch",
]
seeds = [int(s) for s in seeds_s.split(",") if s.strip()]
iters = [int(x) for x in iters_s.split() if x.strip()]
py_exe = sys.executable
script = str((Path("..") / "comparator" / "implementation_perf.py").resolve())

def _build_cmd(keep: str, max_iter: int, seed: int, out_tag: str) -> list[str]:
    skip = ["amica_python_numpy", "amica_python_jax", "scott_huberty_torch_daarem"] + [
        x for x in gpu_impls if x != keep and x != "amica_python_jax_mixed"
    ]
    cmd = [
        py_exe, script,
        "--dataset", ds,
        "--subject", str(subj),
        "--input-level", level,
        "--n-components", str(ncomp),
        "--max-iter", str(max_iter),
        "--seeds", str(seed),
        "--cached-input", cached_npz,
        "--no-summary",
        "--amica-device", "gpu",
        "--competitor-device", "gpu",
        "--amica-chunk-size", chunk,
        "--nvml-crosscheck",
        "--out-tag", out_tag,
        "--skip", *skip,
    ]
    if keep == "amica_python_jax_mixed":
        cmd.append("--include-mixed")
    return cmd

# Untimed lightweight warm-up: ONE 5-iter fit per GPU impl into itercurve_gpu/warmup (is_warmup=True).
warmup_tasks = []
for impl_idx, keep in enumerate(gpu_impls):
    warmup_tasks.append({
        "task_id": f"warmup_{keep}",
        "impl": keep,
        "impl_idx": impl_idx,
        "round_idx": 0,
        "is_warmup": True,
        "env": {"XLA_PYTHON_CLIENT_PREALLOCATE": "false", "AMICA_IS_WARMUP": "1"},
        "cmd": _build_cmd(keep, 5, 999, "itercurve_gpu/warmup"),
    })

tasks = []
for r_idx, seed in enumerate(seeds):
    for it in sorted(iters, reverse=True):
        for impl_idx, keep in enumerate(gpu_impls):
            tasks.append({
                "task_id": f"{keep}_iter{it}_seed{seed}",
                "impl": keep,
                "impl_idx": impl_idx,
                "round_idx": r_idx,
                "max_iter": it,
                "seed": seed,
                "env": {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"},
                "cmd": _build_cmd(keep, it, seed, f"itercurve_gpu/iter{it}"),
            })

Path(warmup_out).write_text(json.dumps(warmup_tasks, indent=2), encoding="utf-8")
Path(manifest_out).write_text(json.dumps(tasks, indent=2), encoding="utf-8")
print(f"[submit_iter_curve_gpu] generated {len(warmup_tasks)} warmup + {len(tasks)} timed TamIA GPU tasks -> {manifest_out}")
PYGEN

python "$SLURM_SUBMIT_DIR/packed_node_runner.py" \
    --mode gpu \
    --n-gpus 4 \
    --total-cores 48 \
    --warmup-manifest "$WARMUP_MANIFEST_JSON" \
    --manifest "$MANIFEST_JSON" \
    --out-manifest "${AMICA_COMPARATOR_RESULTS}/itercurve_gpu/batch_manifest_gpu_${SLURM_JOB_ID:-local}.json" \
    --log-dir "${AMICA_COMPARATOR_RESULTS}/itercurve_gpu/slot_logs" \
    --tmp-root "$TMP_WORK" \
    --fill-idle-slots

python "$SLURM_SUBMIT_DIR/../comparator/audit_mixed_vs_f64.py" \
    --mode comparator \
    --root "${AMICA_COMPARATOR_RESULTS}/itercurve_gpu"

echo "=== DONE whole-node packed TamIA GPU iter curve. Results under $AMICA_COMPARATOR_RESULTS/itercurve_gpu/ ==="
