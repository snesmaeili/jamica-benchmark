#!/bin/bash
# Whole-node packed NumPy-CPU real-EEG campaign on fir (Preprint cross-backend check +
# Item 3c mixed precision: all 25 ds004505 participants in float64 AND dtype="mixed",
# 3,000 iterations, 64 PCs, seed 42, chunk_size=auto, 4 CPUs per run).
#
# Execution discipline (unified cpubase_bynode T=4 layout; canonical interleaved multi-method
# campaign driver is submit_realeeg_cpu_unified.sh):
#   * --nodes=1 --ntasks=1 --cpus-per-task=192 --exclusive --mem=0 on fir EPYC 9655
#     (48 half-CCDs x 4 cores, --exclude=fc30620).
#   * 50 fits (25 float64 + 25 mixed) scheduled via packed_node_runner.py --schedule pool
#     (longest float64 wave first, mixed runs concurrently & backfills freed slots).
#   * Time limit raised from 12:00:00 to 14:00:00 (Item 4 70% rule: <=65% even without LPT
#     overlap, ~41% with LPT pool overlap).
#   * Audits mixed vs float64 NumPy agreement at completion via audit_mixed_vs_f64.py.
#
#SBATCH --job-name=amica_v3_numpy_cpu
#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --exclude=fc30620
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=192
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=14:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
REPO_ROOT="${REPO_ROOT:-$(cd "$SLURM_SUBMIT_DIR/../.." && pwd)}"
export AMICA_BENCH_VENV="${AMICA_BENCH_VENV:-$REPO_ROOT/.venv_fir_cuda129_0820572}"
source fir_env.sh
export AMICA_PYTHON_VENV="${AMICA_PYTHON_VENV:-$AMICA_BENCH_VENV/bin/python}"
source "$SLURM_SUBMIT_DIR/assert_jamica.sh"

export JAMICA_NO_JAX=1
export JAX_PLATFORMS=cpu
export AMICA_THREADS="${AMICA_THREADS:-4}"
export AMICA_N_ITER="${AMICA_N_ITER:-3000}"
export AMICA_N_COMPONENTS="${AMICA_N_COMPONENTS:-64}"
export AMICA_SEED="${AMICA_SEED:-42}"
export AMICA_CHUNK_SIZE="${AMICA_CHUNK_SIZE:-auto}"
export AMICA_INPUT_LEVEL="${AMICA_INPUT_LEVEL:-bids}"
export AMICA_COMPUTE_DIPOLES="${AMICA_COMPUTE_DIPOLES:-1}"
export AMICA_TIMING_VALID=0
export AMICA_TIMING_INVALID_REASON="48 fits per node; 8645355"
export AMICA_DTYPES="${AMICA_DTYPES:-float64,mixed}"
export AMICA_RESULTS_DIR="${V3_RESULTS_DIR:-$AMICA_RESULTS_DIR}"
mkdir -p "$AMICA_RESULTS_DIR"

TMP_WORK="${SLURM_TMPDIR:-/tmp}/v3_numpy_cpu_${SLURM_JOB_ID:-$$}"
mkdir -p "$TMP_WORK"
MANIFEST_JSON="${TMP_WORK}/tasks_v3_numpy_cpu.json"
WARMUP_MANIFEST_JSON="${TMP_WORK}/warmup_v3_numpy_cpu.json"
WARMUP_OUT="${AMICA_RESULTS_DIR}/warmup"
mkdir -p "$WARMUP_OUT"

python - "$MANIFEST_JSON" "$WARMUP_MANIFEST_JSON" "$WARMUP_OUT" "$AMICA_N_ITER" "$AMICA_N_COMPONENTS" "$AMICA_SEED" "$AMICA_CHUNK_SIZE" "$AMICA_INPUT_LEVEL" "$AMICA_DTYPES" <<'PYGEN'
import json, sys
from pathlib import Path

manifest_out, warmup_out, warmup_dir, n_iter, n_comp, seed, chunk_size, input_level, dtypes_s = sys.argv[1:10]
dtypes = [d.strip() for d in dtypes_s.split(",") if d.strip()]
py_exe = sys.executable
script = str(Path("run_one_subject.py").resolve())

# Untimed lightweight warm-up: ONE 5-iter fit per dtype on this node into warmup/ (is_warmup=True).
warmup_tasks = []
for w_idx, dt in enumerate(dtypes):
    impl_tag = "jamica_numpy_mixed" if dt == "mixed" else "jamica_numpy_cpu"
    warmup_tasks.append({
        "task_id": f"warmup_ds004505_sub01_numpy_{dt}_cpu",
        "impl": impl_tag,
        "impl_idx": w_idx,
        "round_idx": 0,
        "is_warmup": True,
        "env": {"JAMICA_NO_JAX": "1", "JAX_PLATFORMS": "cpu", "AMICA_THREADS": "4", "AMICA_IS_WARMUP": "1", "AMICA_COMPUTE_DIPOLES": "0", "AMICA_RESULTS_DIR": warmup_dir},
        "cmd": [
            py_exe, script,
            "--subject", "1", "--dataset", "ds004505",
            "--backend", "numpy", "--device", "cpu", "--dtype", dt,
            "--n-iter", "5", "--n-components", str(n_comp),
            "--random-state", "999", "--input-level", input_level,
            "--schema-version", "v3", "--chunk-size", chunk_size,
            "--output-dir", warmup_dir,
        ],
    })

# All 25 ds004505 participants in float64 and mixed (float64 first so longest fits start at t=0).
tasks = []
idx = 0
for dt in dtypes:
    impl_tag = "jamica_numpy_mixed" if dt == "mixed" else "jamica_numpy_cpu"
    for subj in range(1, 26):
        tasks.append({
            "task_id": f"ds004505_sub{subj:02d}_numpy_{dt}_cpu",
            "impl": impl_tag,
            "impl_idx": idx,
            "round_idx": 0 if dt == "float64" else 1,
            "env": {
                "JAMICA_NO_JAX": "1",
                "JAX_PLATFORMS": "cpu",
                "AMICA_THREADS": "4",
            },
            "cmd": [
                py_exe, script,
                "--subject", str(subj),
                "--dataset", "ds004505",
                "--backend", "numpy",
                "--device", "cpu",
                "--dtype", dt,
                "--n-iter", str(n_iter),
                "--n-components", str(n_comp),
                "--random-state", str(seed),
                "--input-level", input_level,
                "--schema-version", "v3",
                "--chunk-size", chunk_size,
            ],
        })
        idx += 1

Path(warmup_out).write_text(json.dumps(warmup_tasks, indent=2), encoding="utf-8")
Path(manifest_out).write_text(json.dumps(tasks, indent=2), encoding="utf-8")
print(f"[submit_numpy_cpu_v3] generated {len(warmup_tasks)} warmup + {len(tasks)} timed NumPy-CPU tasks (dtypes={dtypes}, T=4) -> {manifest_out}")
PYGEN

python "$SLURM_SUBMIT_DIR/packed_node_runner.py" \
    --mode cpu \
    --threads "$AMICA_THREADS" \
    --schedule pool \
    --warmup-manifest "$WARMUP_MANIFEST_JSON" \
    --manifest "$MANIFEST_JSON" \
    --out-manifest "${AMICA_RESULTS_DIR}/batch_manifest_v3_numpy_cpu_${SLURM_JOB_ID:-local}.json" \
    --log-dir "${AMICA_RESULTS_DIR}/slot_logs_numpy_cpu" \
    --tmp-root "$TMP_WORK" \
    --fill-idle-slots

python "$SLURM_SUBMIT_DIR/../comparator/audit_mixed_vs_f64.py" \
    --mode realeeg \
    --f64-root "$AMICA_RESULTS_DIR" \
    --mixed-root "$AMICA_RESULTS_DIR" \
    --out-json "${AMICA_RESULTS_DIR}/numpy_mixed_vs_f64_agreement.json" \
    --out-csv "${AMICA_RESULTS_DIR}/numpy_mixed_vs_f64_agreement.csv" || true

echo "=== DONE whole-node packed NumPy-CPU v3 (25 subjects x {$AMICA_DTYPES}, 3000 iters, 64 PCs, T=$AMICA_THREADS). Results under $AMICA_RESULTS_DIR ==="
