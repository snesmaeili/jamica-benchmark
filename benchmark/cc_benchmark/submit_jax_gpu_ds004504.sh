#!/bin/bash
# Whole-node packed TamIA GPU float64 real-EEG benchmark on ds004504 (29 HC participants
# sub-037..sub-065, 19 ch -> 15 PCs, 50 Hz notch, 3,000 iterations, dipoles ON).
#
#SBATCH --job-name=jamica_ds004504_gpu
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

cd "$SLURM_SUBMIT_DIR"
source tamia_env.sh || exit 1
source assert_jamica.sh || exit 1

export AMICA_N_ITER="${AMICA_N_ITER:-3000}"
export AMICA_COMPUTE_DIPOLES="${AMICA_COMPUTE_DIPOLES:-1}"
export AMICA_TIMING_VALID=1
export AMICA_CHUNK_SIZE="${AMICA_CHUNK_SIZE:-auto}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
unset JAX_COMPILATION_CACHE_DIR

OUT_DIR="${DS4504_RESULTS_DIR:-/project/aip-kjerbi/$USER/jamica_paper_results/results/realeeg_f64/ds004504}"
WARMUP_OUT="${OUT_DIR}/warmup"
mkdir -p "$OUT_DIR" "$WARMUP_OUT"

TMP_WORK="${SLURM_TMPDIR:-/tmp}/realeeg_f64_ds004504_${SLURM_JOB_ID:-$$}"
mkdir -p "$TMP_WORK"
MANIFEST_JSON="${TMP_WORK}/tasks_ds004504_gpu.json"
WARMUP_JSON="${TMP_WORK}/warmup_ds004504_gpu.json"

python - "$MANIFEST_JSON" "$WARMUP_JSON" "$WARMUP_OUT" "$OUT_DIR" "$AMICA_N_ITER" "$AMICA_CHUNK_SIZE" "$AMICA_COMPUTE_DIPOLES" <<'PYGEN'
import json, sys
from pathlib import Path

manifest_out, warmup_out, warmup_dir, out_dir, niter_s, chunk_s, dipoles = sys.argv[1:8]
py_exe = sys.executable
runner = str(Path("run_one_subject.py").resolve())

warmup_tasks = [{
    "task_id": "warmup_ds004504_sub37_f64",
    "impl": "jamica_gpu",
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
        "--subject", "37", "--dataset", "ds004504",
        "--backend", "jax", "--device", "gpu", "--n-iter", "5",
        "--n-components", "15", "--schema-version", "v3",
        "--chunk-size", chunk_s, "--output-dir", warmup_dir,
    ],
}]

tasks = []
for idx, subj in enumerate(range(37, 66)):
    tasks.append({
        "task_id": f"ds004504_sub{subj:02d}_f64",
        "impl": "jamica_gpu",
        "impl_idx": idx % 4,
        "round_idx": idx // 4,
        "env": {
            "AMICA_COMPUTE_DIPOLES": dipoles,
            "AMICA_IS_WARMUP": "0",
            "AMICA_TIMING_VALID": "1",
            "AMICA_RESULTS_DIR": out_dir,
            "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
        },
        "cmd": [
            py_exe, runner,
            "--subject", str(subj), "--dataset", "ds004504",
            "--backend", "jax", "--device", "gpu", "--n-iter", niter_s,
            "--n-components", "15", "--schema-version", "v3",
            "--chunk-size", chunk_s, "--output-dir", out_dir,
        ],
    })

Path(warmup_out).write_text(json.dumps(warmup_tasks, indent=2), encoding="utf-8")
Path(manifest_out).write_text(json.dumps(tasks, indent=2), encoding="utf-8")
PYGEN

python packed_node_runner.py \
    --mode gpu --n-gpus 4 --total-cores 48 --schedule pool \
    --manifest "$WARMUP_JSON" \
    --out-manifest "${WARMUP_OUT}/warmup_manifest_${SLURM_JOB_ID:-local}.json" \
    --log-dir "${WARMUP_OUT}/slot_logs" \
    --tmp-root "${TMP_WORK}/warmup"

python packed_node_runner.py \
    --mode gpu --n-gpus 4 --total-cores 48 --schedule pool \
    --manifest "$MANIFEST_JSON" \
    --out-manifest "${OUT_DIR}/batch_manifest_${SLURM_JOB_ID:-local}.json" \
    --log-dir "${OUT_DIR}/slot_logs" \
    --tmp-root "$TMP_WORK"
