#!/bin/bash
# Whole-node packed JAX-CPU real-EEG campaign on fir (Preprint cross-backend check:
# all 25 ds004505 participants, 3,000 iterations, 64 PCs, seed 42, chunk_size=auto,
# 4 CPUs per run, matched to submit_jax_gpu_v3.sh).
#
# Execution discipline:
#   * --nodes=1 --exclusive --mem=0 on fir EPYC 9655 (192 cores = 48 half-CCDs x 4 cores).
#   * All 25 subjects fit in ONE packed wave at T=4 CPUs/run (48 slots/node), with
#     --fill-idle-slots keeping full-node load uniform across the entire wave.
#   * Default venv pinned to frozen jamica 0820572 (verified by assert_jamica.sh).
#
#SBATCH --job-name=amica_v3_jax_cpu
#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --exclude=fc30620
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=192
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=12:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
REPO_ROOT="${REPO_ROOT:-$(cd "$SLURM_SUBMIT_DIR/../.." && pwd)}"
export AMICA_BENCH_VENV="${AMICA_BENCH_VENV:-$REPO_ROOT/.venv_fir_cuda129_0820572}"
source fir_env.sh
export AMICA_PYTHON_VENV="${AMICA_PYTHON_VENV:-$AMICA_BENCH_VENV/bin/python}"
source "$SLURM_SUBMIT_DIR/assert_jamica.sh"

export AMICA_THREADS="${AMICA_THREADS:-4}"
export AMICA_N_ITER="${AMICA_N_ITER:-3000}"
export AMICA_N_COMPONENTS="${AMICA_N_COMPONENTS:-64}"
export AMICA_SEED="${AMICA_SEED:-42}"
export AMICA_CHUNK_SIZE="${AMICA_CHUNK_SIZE:-auto}"
export AMICA_INPUT_LEVEL="${AMICA_INPUT_LEVEL:-bids}"
export AMICA_COMPUTE_DIPOLES="${AMICA_COMPUTE_DIPOLES:-1}"
export AMICA_TIMING_VALID=0
export AMICA_TIMING_INVALID_REASON="48 fits per node; 8645355"
export AMICA_RESULTS_DIR="${V3_RESULTS_DIR:-$AMICA_RESULTS_DIR}"
mkdir -p "$AMICA_RESULTS_DIR"

TMP_WORK="${SLURM_TMPDIR:-/tmp}/v3_jax_cpu_${SLURM_JOB_ID:-$$}"
mkdir -p "$TMP_WORK"
MANIFEST_JSON="${TMP_WORK}/tasks_v3_jax_cpu.json"
WARMUP_MANIFEST_JSON="${TMP_WORK}/warmup_v3_jax_cpu.json"
WARMUP_OUT="${AMICA_RESULTS_DIR}/warmup"
mkdir -p "$WARMUP_OUT"

python - "$MANIFEST_JSON" "$WARMUP_MANIFEST_JSON" "$WARMUP_OUT" "$AMICA_N_ITER" "$AMICA_N_COMPONENTS" "$AMICA_SEED" "$AMICA_CHUNK_SIZE" "$AMICA_INPUT_LEVEL" <<'PYGEN'
import json, sys
from pathlib import Path

manifest_out, warmup_out, warmup_dir, n_iter, n_comp, seed, chunk_size, input_level = sys.argv[1:9]
py_exe = sys.executable
script = str(Path("run_one_subject.py").resolve())

# Untimed lightweight warm-up: ONE 5-iter JAX-CPU fit on this node into warmup/ (is_warmup=True).
warmup_tasks = [{
    "task_id": "warmup_ds004505_sub01_jax_cpu",
    "impl": "jamica_jax_cpu",
    "impl_idx": 0,
    "round_idx": 0,
    "is_warmup": True,
    "env": {"JAX_PLATFORMS": "cpu", "AMICA_THREADS": "4", "AMICA_IS_WARMUP": "1", "AMICA_COMPUTE_DIPOLES": "0", "AMICA_RESULTS_DIR": warmup_dir},
    "cmd": [
        py_exe, script,
        "--subject", "1", "--dataset", "ds004505",
        "--backend", "jax", "--device", "cpu",
        "--n-iter", "5", "--n-components", str(n_comp),
        "--random-state", "999", "--input-level", input_level,
        "--schema-version", "v3", "--chunk-size", chunk_size,
        "--output-dir", warmup_dir,
    ],
}]

# All 25 ds004505 participants matching the preprint cross-backend design.
tasks = []
for idx, subj in enumerate(range(1, 26)):
    tasks.append({
        "task_id": f"ds004505_sub{subj:02d}_jax_cpu",
        "impl": "jamica_jax_cpu",
        "impl_idx": idx,
        "round_idx": 0,
        "env": {
            "JAX_PLATFORMS": "cpu",
            "AMICA_THREADS": "4",
        },
        "cmd": [
            py_exe, script,
            "--subject", str(subj),
            "--dataset", "ds004505",
            "--backend", "jax",
            "--device", "cpu",
            "--n-iter", str(n_iter),
            "--n-components", str(n_comp),
            "--random-state", str(seed),
            "--input-level", input_level,
            "--schema-version", "v3",
            "--chunk-size", chunk_size,
        ],
    })

Path(warmup_out).write_text(json.dumps(warmup_tasks, indent=2), encoding="utf-8")
Path(manifest_out).write_text(json.dumps(tasks, indent=2), encoding="utf-8")
print(f"[submit_jax_cpu_v3] generated {len(warmup_tasks)} warmup + {len(tasks)} timed JAX-CPU tasks (T=4) -> {manifest_out}")
PYGEN

python "$SLURM_SUBMIT_DIR/packed_node_runner.py" \
    --mode cpu \
    --threads "$AMICA_THREADS" \
    --warmup-manifest "$WARMUP_MANIFEST_JSON" \
    --manifest "$MANIFEST_JSON" \
    --out-manifest "${AMICA_RESULTS_DIR}/batch_manifest_v3_jax_cpu_${SLURM_JOB_ID:-local}.json" \
    --log-dir "${AMICA_RESULTS_DIR}/slot_logs_jax_cpu" \
    --tmp-root "$TMP_WORK" \
    --fill-idle-slots

echo "=== DONE whole-node packed JAX-CPU v3 (25 subjects, 3000 iters, 64 PCs, T=$AMICA_THREADS). Results under $AMICA_RESULTS_DIR ==="
