#!/bin/bash
# Timed real-EEG CPU subset on fir (study folder: realeeg_cpu_timed).
#
# Purpose (post-8645355 NUMA-isolated timed CPU real-EEG subset):
#   * 8645355 proved 48 fits/node (T=4) slows jamica JAX CPU by 2.69x vs alone
#     (NumPy 1.11x, Picard 1.42x, Infomax 1.37x), so the full 363-fit quality job
#     (submit_realeeg_cpu_unified.sh) marks timing_valid=false.
#   * This companion script measures CLEAN, contention-free real-EEG CPU fit times
#     across 5 stratified ds004505 recordings (sub-01, sub-02, sub-04, sub-09, sub-19)
#     x 6 CPU methods = 30 timed fits:
#       - jamica JAX-CPU (float64, 3,000 iters, chunk_size=auto)
#       - jamica NumPy CPU (float64, 3,000 iters, chunk_size=auto)
#       - jamica NumPy CPU mixed (dtype="mixed", 3,000 iters, chunk_size=auto)
#       - Picard, Extended Infomax, FastICA (max_iter=5,000 to convergence)
#   * Hardware isolation: 4 cores/fit (AMICA_THREADS=4), 8 fits/node = 1 per NUMA
#     domain (--threads 4 --ccd-stride 3 -> cores 0-3, 24-27, ..., 168-171 across
#     NUMA 0..7; validated ~1.01-1.02x vs alone in 8631569).
#   * Untimed warm-up fit per method first (--warmup-manifest: 5 iters AMICA /
#     10 iters MNE ICA on sub-01 into warmup/ with is_warmup=True).
#   * AMICA_COMPUTE_DIPOLES=0 (pure timing; dipoles run post-fit), AMICA_TIMING_VALID=1
#     (timing_valid=true stamped on every timed JSON including MNE comparators via
#     --runner-path run_one_subject.py).
#   * Cost: 1 exclusive fir node, expected wall ~3.64 h -> 698.91 exp / 1,536.00 cap
#     fir core-h (45.5% realistic, 57.6% conservative worst-case <= 70% of 08:00:00).
#   * Output study folder: realeeg_cpu_timed (copyable directly into
#     /project/rrg-kjerbi/shared/jamica_paper_results/results/realeeg_cpu_timed/).
#   * DO NOT SUBMIT until Phase 2 pins jamica 0820572 (sbatch --test-only only).
#
#SBATCH --job-name=amica_realeeg_cpu_timed
#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --exclude=fc30620
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=192
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=08:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"          # benchmark/cc_benchmark/
REPO_ROOT="${REPO_ROOT:-$(cd "$SLURM_SUBMIT_DIR/../.." && pwd)}"
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"
export AMICA_BENCH_VENV="${AMICA_BENCH_VENV:-$REPO_ROOT/.venv_fir_cuda129_0820572}"
source fir_env.sh
export AMICA_PYTHON_VENV="${AMICA_PYTHON_VENV:-$AMICA_BENCH_VENV/bin/python}"
source "$SLURM_SUBMIT_DIR/assert_jamica.sh"

export AMICA_THREADS="${AMICA_THREADS:-4}"
export AMICA_N_ITER="${AMICA_N_ITER:-3000}"
export AMICA_SEED="${AMICA_SEED:-42}"
export AMICA_CHUNK_SIZE="${AMICA_CHUNK_SIZE:-auto}"
export AMICA_INPUT_LEVEL="${AMICA_INPUT_LEVEL:-bids}"
export AMICA_COMPUTE_DIPOLES=0
export AMICA_TIMING_VALID=1

OUT_DIR="${REALEEG_CPU_TIMED_RESULTS_DIR:-/scratch/$USER/jamica_paper_results/results/realeeg_cpu_timed}"
WARMUP_OUT="${OUT_DIR}/warmup"
mkdir -p "$OUT_DIR" "$WARMUP_OUT"

TMP_WORK="${SLURM_TMPDIR:-/tmp}/realeeg_cpu_timed_${SLURM_JOB_ID:-$$}"
mkdir -p "$TMP_WORK"
MANIFEST_JSON="${TMP_WORK}/tasks_realeeg_cpu_timed.json"
WARMUP_MANIFEST_JSON="${TMP_WORK}/warmup_realeeg_cpu_timed.json"

python - "$MANIFEST_JSON" "$WARMUP_MANIFEST_JSON" "$OUT_DIR" "$WARMUP_OUT" "$AMICA_N_ITER" "$AMICA_SEED" "$AMICA_CHUNK_SIZE" "$AMICA_INPUT_LEVEL" <<'PYGEN'
import json, os, sys
from pathlib import Path

manifest_out, warmup_out, out_dir, warmup_dir, n_iter, seed, chunk_size, input_level = sys.argv[1:9]
py_exe = sys.executable
run_one = str(Path("run_one_subject.py").resolve())
bids_4505 = os.environ.get("BIDS_ROOT_DS4505", "")

# 5 stratified ds004505 recordings ordered longest -> shortest for optimal 8-slot LPT packing:
# sub-02 (1,364,633), sub-09 (1,146,679), sub-19 (1,117,345), sub-04 (1,057,036), sub-01 (785,328).
subjects = [2, 9, 19, 4, 1]

# Untimed lightweight warm-up: ONE fit per method on sub-01 (5 iters AMICA / 10 iters MNE)
# written strictly into warmup/ with AMICA_IS_WARMUP=1 & dipoles off.
warmup_tasks = [
    {
        "task_id": "warmup_jamica_jax_cpu",
        "impl": "jamica_jax_cpu", "impl_idx": 0, "round_idx": 0, "is_warmup": True,
        "env": {"JAX_PLATFORMS": "cpu", "AMICA_THREADS": "4", "AMICA_IS_WARMUP": "1", "AMICA_COMPUTE_DIPOLES": "0", "AMICA_TIMING_VALID": "1", "AMICA_RESULTS_DIR": warmup_dir},
        "cmd": [py_exe, run_one, "--subject", "1", "--dataset", "ds004505", "--backend", "jax", "--device", "cpu", "--dtype", "float64", "--n-iter", "5", "--n-components", "64", "--random-state", "999", "--input-level", input_level, "--schema-version", "v3", "--chunk-size", chunk_size, "--output-dir", warmup_dir],
    },
    {
        "task_id": "warmup_jamica_numpy_cpu",
        "impl": "jamica_numpy_cpu", "impl_idx": 1, "round_idx": 0, "is_warmup": True,
        "env": {"JAMICA_NO_JAX": "1", "JAX_PLATFORMS": "cpu", "AMICA_THREADS": "4", "AMICA_IS_WARMUP": "1", "AMICA_COMPUTE_DIPOLES": "0", "AMICA_TIMING_VALID": "1", "AMICA_RESULTS_DIR": warmup_dir},
        "cmd": [py_exe, run_one, "--subject", "1", "--dataset", "ds004505", "--backend", "numpy", "--device", "cpu", "--dtype", "float64", "--n-iter", "5", "--n-components", "64", "--random-state", "999", "--input-level", input_level, "--schema-version", "v3", "--chunk-size", chunk_size, "--output-dir", warmup_dir],
    },
    {
        "task_id": "warmup_jamica_numpy_mixed",
        "impl": "jamica_numpy_mixed", "impl_idx": 2, "round_idx": 0, "is_warmup": True,
        "env": {"JAMICA_NO_JAX": "1", "JAX_PLATFORMS": "cpu", "AMICA_THREADS": "4", "AMICA_IS_WARMUP": "1", "AMICA_COMPUTE_DIPOLES": "0", "AMICA_TIMING_VALID": "1", "AMICA_RESULTS_DIR": warmup_dir},
        "cmd": [py_exe, run_one, "--subject", "1", "--dataset", "ds004505", "--backend", "numpy", "--device", "cpu", "--dtype", "mixed", "--n-iter", "5", "--n-components", "64", "--random-state", "999", "--input-level", input_level, "--schema-version", "v3", "--chunk-size", chunk_size, "--output-dir", warmup_dir],
    },
]
for m_i, meth in enumerate(("picard", "infomax", "fastica"), start=3):
    w_cmd = [
        py_exe, "-m", "amica_python.benchmark.comparators",
        "--subject", "1", "--dataset", "ds004505", "--method", meth,
        "--output-dir", warmup_dir, "--input-level", input_level,
        "--n-components", "64", "--random-state", "999", "--max-iter", "10",
        "--runner-path", run_one,
    ]
    if bids_4505:
        w_cmd.extend(["--bids-root", bids_4505])
    warmup_tasks.append({
        "task_id": f"warmup_{meth}",
        "impl": meth, "impl_idx": m_i, "round_idx": 0, "is_warmup": True,
        "env": {"AMICA_THREADS": "4", "AMICA_IS_WARMUP": "1", "AMICA_COMPUTE_DIPOLES": "0", "AMICA_TIMING_VALID": "1", "AMICA_RESULTS_DIR": warmup_dir},
        "cmd": w_cmd,
    })

# Timed tasks (30 fits): LPT order (longest fits first: NumPy f64 -> NumPy mixed -> JAX -> MNE ICA)
tasks = []
idx = 0

def _add(task_id: str, impl: str, cmd: list[str], env: dict[str, str]):
    global idx
    tasks.append({
        "task_id": task_id,
        "impl": impl,
        "impl_idx": idx % 8,
        "round_idx": idx // 8,
        "env": env,
        "cmd": cmd,
    })
    idx += 1

for dt, impl_tag in (("float64", "jamica_numpy_cpu"), ("mixed", "jamica_numpy_mixed")):
    for subj in subjects:
        _add(
            f"ds004505_sub{subj:02d}_{impl_tag}",
            impl_tag,
            [
                py_exe, run_one, "--subject", str(subj), "--dataset", "ds004505",
                "--backend", "numpy", "--device", "cpu", "--dtype", dt,
                "--n-iter", str(n_iter), "--n-components", "64",
                "--random-state", str(seed), "--input-level", input_level,
                "--schema-version", "v3", "--chunk-size", chunk_size,
                "--output-dir", out_dir,
            ],
            {"JAMICA_NO_JAX": "1", "JAX_PLATFORMS": "cpu", "AMICA_THREADS": "4", "AMICA_COMPUTE_DIPOLES": "0", "AMICA_TIMING_VALID": "1", "AMICA_RESULTS_DIR": out_dir},
        )

for subj in subjects:
    _add(
        f"ds004505_sub{subj:02d}_jamica_jax_cpu",
        "jamica_jax_cpu",
        [
            py_exe, run_one, "--subject", str(subj), "--dataset", "ds004505",
            "--backend", "jax", "--device", "cpu", "--dtype", "float64",
            "--n-iter", str(n_iter), "--n-components", "64",
            "--random-state", str(seed), "--input-level", input_level,
            "--schema-version", "v3", "--chunk-size", chunk_size,
            "--output-dir", out_dir,
        ],
        {"JAX_PLATFORMS": "cpu", "AMICA_THREADS": "4", "AMICA_COMPUTE_DIPOLES": "0", "AMICA_TIMING_VALID": "1", "AMICA_RESULTS_DIR": out_dir},
    )

for meth in ("picard", "fastica", "infomax"):
    for subj in subjects:
        cmd = [
            py_exe, "-m", "amica_python.benchmark.comparators",
            "--subject", str(subj), "--dataset", "ds004505", "--method", meth,
            "--output-dir", out_dir, "--input-level", input_level,
            "--n-components", "64", "--random-state", str(seed), "--max-iter", "5000",
            "--runner-path", run_one,
        ]
        if bids_4505:
            cmd.extend(["--bids-root", bids_4505])
        _add(
            f"ds004505_sub{subj:02d}_{meth}",
            meth,
            cmd,
            {"AMICA_THREADS": "4", "AMICA_COMPUTE_DIPOLES": "0", "AMICA_TIMING_VALID": "1", "AMICA_RESULTS_DIR": out_dir},
        )

Path(warmup_out).write_text(json.dumps(warmup_tasks, indent=2), encoding="utf-8")
Path(manifest_out).write_text(json.dumps(tasks, indent=2), encoding="utf-8")
print(f"[submit_realeeg_cpu_timed] generated {len(warmup_tasks)} warmup + {len(tasks)} timed T=4 8/node NUMA-isolated tasks -> {manifest_out}")
PYGEN

# 8 fits/node = 1 per NUMA domain (NUMA 0..7) at T=4 via --threads 4 --ccd-stride 3.
python "$SLURM_SUBMIT_DIR/packed_node_runner.py" \
    --mode cpu \
    --threads "$AMICA_THREADS" \
    --ccd-stride 3 \
    --schedule pool \
    --warmup-manifest "$WARMUP_MANIFEST_JSON" \
    --manifest "$MANIFEST_JSON" \
    --out-manifest "${OUT_DIR}/batch_manifest_realeeg_cpu_timed_${SLURM_JOB_ID:-local}.json" \
    --log-dir "${OUT_DIR}/slot_logs" \
    --tmp-root "$TMP_WORK" \
    --fill-idle-slots

python "$SLURM_SUBMIT_DIR/aggregate_to_csvs.py" \
    --results-dir "$OUT_DIR" \
    --output-dir "$OUT_DIR" || true

echo "=== DONE timed real-EEG CPU subset (5 ds004505 recs x 6 methods = 30 fits, T=4, 8/node NUMA-isolated). Results under $OUT_DIR ==="
