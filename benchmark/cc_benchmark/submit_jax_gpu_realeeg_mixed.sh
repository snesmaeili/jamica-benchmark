#!/bin/bash
# Whole-node packed TamIA GPU mixed-precision (dtype="mixed") real-EEG benchmark
# across ALL 96 recordings (ds004505: 25, ds004504: 29, ds004621: 42).
#
# Settings are IDENTICAL to the float64 GPU real-EEG runs except --dtype mixed:
#   * --backend jax --device gpu --dtype mixed --n-iter 3000 --schema-version v3 --chunk-size auto
#   * Dipole fitting ON (AMICA_COMPUTE_DIPOLES=1)
#   * Per-site preprocessing (1-100 Hz FIR, 60/50 Hz notch, 250 Hz resample)
#   * Records per fit (via run_one_subject.py runtime hooks): stop_reason, stop_iter,
#     fit_time_s, NVML peak VRAM polled every 50 ms (nvml_peak_vram_gb / nvml_interval_s=0.05),
#     and E-step path (estep_path: triton_pallas vs jax_fused, triton_estep_used).
#   * Packed 4 runs/node on TamIA 4x H100 (aip-kjerbi, gpubase_bynode_b1, 1 GPU + 12 CPUs
#     per slot, caches in $SLURM_TMPDIR, XLA_PYTHON_CLIENT_PREALLOCATE=false).
#   * Writes outputs under study folder `realeeg_mixed/{ds004505,ds004504,ds004621}`
#     (directly copyable into /project/rrg-kjerbi/shared/jamica_paper_results/results/realeeg_mixed/).
#
# Array shards (3 TamIA whole nodes = 1 cohort per node):
#   * Task 0: ds004505 (sub-01..sub-25, 25 recordings, 64 PCs)
#   * Task 1: ds004504 (sub-37..sub-65, 29 recordings, 15 PCs)
#   * Task 2: ds004621 (sub-01..sub-42, 42 recordings, 64 PCs)
#
#SBATCH --job-name=jamica_realeeg_mixed
#SBATCH --account=aip-kjerbi
#SBATCH --partition=gpubase_bynode_b1
# GPU allocation: whole-node 4x H100 SXM 80GB on TamIA (aip-kjerbi, gpubase_bynode_b1, 1 GPU + 12 CPUs per run).
#SBATCH --nodes=1
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=48
#SBATCH --time=02:00:00
#SBATCH --array=0-2
#SBATCH --output=%x-%A_%a.out
#SBATCH --error=%x-%A_%a.err
set -euo pipefail

cd "$SLURM_SUBMIT_DIR"          # benchmark/cc_benchmark/
source tamia_env.sh || exit 1
source assert_jamica.sh || exit 1

export AMICA_N_ITER="${AMICA_N_ITER:-3000}"
export AMICA_COMPUTE_DIPOLES=1
export AMICA_TIMING_VALID=1
export AMICA_CHUNK_SIZE="${AMICA_CHUNK_SIZE:-auto}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false

case "${SLURM_ARRAY_TASK_ID:-0}" in
    0)
        DS="ds004505"
        SUB_START=1
        SUB_END=25
        NCOMP=64
        INPUT_LEVEL_FLAG="--input-level ${AMICA_INPUT_LEVEL:-bids}"
        ;;
    1)
        DS="ds004504"
        SUB_START=37
        SUB_END=65
        NCOMP=15
        INPUT_LEVEL_FLAG=""
        ;;
    2)
        DS="ds004621"
        SUB_START=1
        SUB_END=42
        NCOMP=64
        INPUT_LEVEL_FLAG=""
        ;;
    *)
        echo "FATAL: unexpected SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID}" >&2
        exit 1
        ;;
esac

STUDY_ROOT="${REALEEG_MIXED_RESULTS_DIR:-/project/aip-kjerbi/$USER/jamica_paper_results/results/realeeg_mixed}"
OUT_DIR="${STUDY_ROOT}/${DS}"
mkdir -p "$OUT_DIR"

TMP_WORK="${SLURM_TMPDIR:-/tmp}/realeeg_mixed_${DS}_${SLURM_JOB_ID:-$$}"
mkdir -p "$TMP_WORK"
MANIFEST_JSON="${TMP_WORK}/tasks_realeeg_mixed_${DS}.json"
WARMUP_MANIFEST_JSON="${TMP_WORK}/warmup_realeeg_mixed_${DS}.json"
WARMUP_OUT="${OUT_DIR}/warmup"
mkdir -p "$WARMUP_OUT"

python - "$MANIFEST_JSON" "$WARMUP_MANIFEST_JSON" "$WARMUP_OUT" "$DS" "$SUB_START" "$SUB_END" "$NCOMP" "$AMICA_N_ITER" "$AMICA_CHUNK_SIZE" "$OUT_DIR" "$INPUT_LEVEL_FLAG" <<'PYGEN'
import json, shlex, sys
from pathlib import Path

manifest_out, warmup_out, warmup_dir, ds, s0_s, s1_s, ncomp_s, niter_s, chunk_s, out_dir, extra_flag = sys.argv[1:12]
s0, s1 = int(s0_s), int(s1_s)
py_exe = sys.executable
runner = str(Path("run_one_subject.py").resolve())
extra_toks = shlex.split(extra_flag) if extra_flag.strip() else []

# Untimed lightweight warm-up: ONE 5-iter mixed-precision fit on this node into warmup/ (is_warmup=True).
warmup_tasks = [{
    "task_id": f"warmup_{ds}_sub{s0:02d}_mixed",
    "impl": "jamica_mixed",
    "impl_idx": 0,
    "round_idx": 0,
    "is_warmup": True,
    "env": {
        "AMICA_COMPUTE_DIPOLES": "0",
        "AMICA_IS_WARMUP": "1",
        "AMICA_RESULTS_DIR": warmup_dir,
        "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
    },
    "cmd": [
        py_exe, runner,
        "--subject", str(s0),
        "--dataset", ds,
        "--backend", "jax",
        "--device", "gpu",
        "--dtype", "mixed",
        "--n-iter", "5",
        "--n-components", ncomp_s,
        "--schema-version", "v3",
        "--chunk-size", chunk_s,
        "--output-dir", warmup_dir,
        *extra_toks,
    ],
}]

tasks = []
for idx, subj in enumerate(range(s0, s1 + 1)):
    cmd = [
        py_exe, runner,
        "--subject", str(subj),
        "--dataset", ds,
        "--backend", "jax",
        "--device", "gpu",
        "--dtype", "mixed",
        "--n-iter", niter_s,
        "--n-components", ncomp_s,
        "--schema-version", "v3",
        "--chunk-size", chunk_s,
        "--output-dir", out_dir,
        *extra_toks,
    ]
    tasks.append({
        "task_id": f"{ds}_sub{subj:02d}_mixed",
        "impl": "jamica_mixed",
        "impl_idx": idx % 4,
        "round_idx": idx // 4,
        "env": {
            "AMICA_COMPUTE_DIPOLES": "1",
            "AMICA_RESULTS_DIR": out_dir,
            "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
        },
        "cmd": cmd,
    })

Path(warmup_out).write_text(json.dumps(warmup_tasks, indent=2), encoding="utf-8")
Path(manifest_out).write_text(json.dumps(tasks, indent=2), encoding="utf-8")
print(f"[submit_jax_gpu_realeeg_mixed] generated {len(warmup_tasks)} warmup + {len(tasks)} timed TamIA GPU tasks for {ds} -> {manifest_out}")
PYGEN

echo "=== Whole-node packed TamIA GPU realeeg_mixed ($DS sub-$SUB_START..$SUB_END, NCOMP=$NCOMP, dipoles=1, NVML 50 ms, warmup=1) ==="
python packed_node_runner.py \
    --mode gpu \
    --n-gpus 4 \
    --total-cores 48 \
    --schedule pool \
    --warmup-manifest "$WARMUP_MANIFEST_JSON" \
    --manifest "$MANIFEST_JSON" \
    --out-manifest "${OUT_DIR}/batch_manifest_${DS}_${SLURM_JOB_ID:-local}.json" \
    --log-dir "${OUT_DIR}/slot_logs_${DS}" \
    --tmp-root "$TMP_WORK" \
    --fill-idle-slots

if [ -n "${F64_RESULTS_ROOT:-}" ] && [ -d "${F64_RESULTS_ROOT}/${DS}" ]; then
    echo "=== Auditing realeeg_mixed vs float64 for ${DS} ==="
    python ../comparator/audit_mixed_vs_f64.py \
        --mode realeeg \
        --f64-root "${F64_RESULTS_ROOT}/${DS}" \
        --mixed-root "$OUT_DIR"
fi

echo "=== DONE realeeg_mixed (${DS}). Results under ${OUT_DIR}/ ==="
