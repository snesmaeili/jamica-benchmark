#!/bin/bash
# Unified interleaved real-EEG CPU campaign on fir (Item 6b + Item 3c).
#
# Runs ALL 363 real-EEG CPU fits across ALL 3 datasets & ALL CPU methods under ONE
# unified layout:
#   * cpubase_bynode (--nodes=1 --ntasks=1 --cpus-per-task=192 --exclusive --mem=0),
#     --account=rrg-kjerbi_cpu, --exclude=fc30620.
#   * 4 cores per fit (AMICA_THREADS=4 -> 48 concurrent fits/node for EVERY method).
#   * Methods interleaved across 2 nodes (--array=0-1, round-robin subject%2 == shard)
#     so both nodes carry an identical interleaved mix of every method and cohort:
#       - ds004505 (25 subj, 64 PCs): jamica JAX CPU f64, jamica NumPy CPU f64,
#         jamica NumPy CPU mixed, Picard, Extended Infomax, FastICA (150 fits)
#       - ds004504 (29 subj, 15 PCs): Picard, Extended Infomax, FastICA (87 fits)
#       - ds004621 (42 subj, 64 PCs): Picard, Extended Infomax, FastICA (126 fits)
#   * Expected wall time: ~5.8 h/node (bounded by longest ds004505 NumPy f64 fit;
#     all shorter comparator & JAX tasks backfill the 48-slot pool concurrently)
#     -> 48.3% of 12:00:00 cap (<= 70% rule).
#   * Note: CPU speed comparisons across methods come ONLY from the matched 8-core
#     fixed-workload runs (submit_iter_curve_cpu.sh & submit_iter_curve_extra_cpu.sh).
#
#SBATCH --job-name=amica_realeeg_cpu_unified
#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --exclude=fc30620
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=192
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=12:00:00
#SBATCH --array=0-1
#SBATCH --output=%x-%A_%a.out
#SBATCH --error=%x-%A_%a.err

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
REPO_ROOT="${REPO_ROOT:-$(cd "$SLURM_SUBMIT_DIR/../.." && pwd)}"
export AMICA_BENCH_VENV="${AMICA_BENCH_VENV:-$REPO_ROOT/.venv_fir_cuda129_0820572}"
source fir_env.sh
export AMICA_PYTHON_VENV="${AMICA_PYTHON_VENV:-$AMICA_BENCH_VENV/bin/python}"
source "$SLURM_SUBMIT_DIR/assert_jamica.sh"

export AMICA_THREADS="${AMICA_THREADS:-4}"
export AMICA_N_ITER="${AMICA_N_ITER:-3000}"
export AMICA_SEED="${AMICA_SEED:-42}"
export AMICA_CHUNK_SIZE="${AMICA_CHUNK_SIZE:-auto}"
export AMICA_INPUT_LEVEL="${AMICA_INPUT_LEVEL:-bids}"
export AMICA_COMPUTE_DIPOLES="${AMICA_COMPUTE_DIPOLES:-1}"
# 8645355 proved 48 fits/node (T=4) slows jamica JAX by 2.69x vs alone (NumPy 1.11x,
# Picard 1.42x, Infomax 1.37x). Mark every record timing_valid=false so timing tables
# drop these fit times while quality tables (MIR, PMI, dipolarity, convergence) keep them.
export AMICA_TIMING_VALID=0
export AMICA_TIMING_INVALID_REASON="48 fits per node; 8645355"

OUT_DS4505="${V3_RESULTS_DIR:-${AMICA_RESULTS_DIR:-/scratch/$USER/amica_ds004505_v3}}"
OUT_DS4504="${DS4504_RESULTS_DIR:-/scratch/$USER/amica_ds004504_v3}"
OUT_DS4621="${DS4621_RESULTS_DIR:-/scratch/$USER/amica_ds004621_v3}"
mkdir -p "$OUT_DS4505" "$OUT_DS4504" "$OUT_DS4621"

SHARD="${SLURM_ARRAY_TASK_ID:-0}"
N_SHARDS="${UNIFIED_N_SHARDS:-2}"
TMP_WORK="${SLURM_TMPDIR:-/tmp}/realeeg_cpu_unified_${SLURM_JOB_ID:-$$}_s${SHARD}"
mkdir -p "$TMP_WORK"
MANIFEST_JSON="${TMP_WORK}/tasks_realeeg_cpu_unified_s${SHARD}.json"
WARMUP_MANIFEST_JSON="${TMP_WORK}/warmup_realeeg_cpu_unified_s${SHARD}.json"
WARMUP_OUT="${OUT_DS4505}/warmup/shard_${SHARD}"
mkdir -p "$WARMUP_OUT"

python - "$MANIFEST_JSON" "$WARMUP_MANIFEST_JSON" "$WARMUP_OUT" "$SHARD" "$N_SHARDS" "$OUT_DS4505" "$OUT_DS4504" "$OUT_DS4621" "$AMICA_N_ITER" "$AMICA_SEED" "$AMICA_CHUNK_SIZE" "$AMICA_INPUT_LEVEL" <<'PYGEN'
import json, os, sys
from pathlib import Path

(
    manifest_out, warmup_out, warmup_dir, shard_s, nshards_s,
    out_4505, out_4504, out_4621,
    n_iter, seed, chunk_size, input_level,
) = sys.argv[1:13]
shard, nshards = int(shard_s), int(nshards_s)
py_exe = sys.executable
run_one = str(Path("run_one_subject.py").resolve())
bids_4505 = os.environ.get("BIDS_ROOT_DS4505", "")

# Untimed lightweight warm-up: ONE fit per method on this node (5 iters AMICA / 10 iters MNE)
# written strictly into warmup/ with AMICA_IS_WARMUP=1 & dipoles disabled so warm-up is fast (~15 s)
# and excluded from every aggregator.
w_subj = 1 if shard == 0 else 2
warmup_tasks = [
    {
        "task_id": f"warmup_jamica_jax_cpu_s{shard}",
        "impl": "jamica_jax_cpu", "impl_idx": 0, "round_idx": 0, "is_warmup": True,
        "env": {"JAX_PLATFORMS": "cpu", "AMICA_THREADS": "4", "AMICA_IS_WARMUP": "1", "AMICA_COMPUTE_DIPOLES": "0", "AMICA_RESULTS_DIR": warmup_dir},
        "cmd": [py_exe, run_one, "--subject", str(w_subj), "--dataset", "ds004505", "--backend", "jax", "--device", "cpu", "--dtype", "float64", "--n-iter", "5", "--n-components", "64", "--random-state", "999", "--input-level", input_level, "--schema-version", "v3", "--chunk-size", chunk_size, "--output-dir", warmup_dir],
    },
    {
        "task_id": f"warmup_jamica_numpy_cpu_s{shard}",
        "impl": "jamica_numpy_cpu", "impl_idx": 1, "round_idx": 0, "is_warmup": True,
        "env": {"JAMICA_NO_JAX": "1", "JAX_PLATFORMS": "cpu", "AMICA_THREADS": "4", "AMICA_IS_WARMUP": "1", "AMICA_COMPUTE_DIPOLES": "0", "AMICA_RESULTS_DIR": warmup_dir},
        "cmd": [py_exe, run_one, "--subject", str(w_subj), "--dataset", "ds004505", "--backend", "numpy", "--device", "cpu", "--dtype", "float64", "--n-iter", "5", "--n-components", "64", "--random-state", "999", "--input-level", input_level, "--schema-version", "v3", "--chunk-size", chunk_size, "--output-dir", warmup_dir],
    },
    {
        "task_id": f"warmup_jamica_numpy_mixed_s{shard}",
        "impl": "jamica_numpy_mixed", "impl_idx": 2, "round_idx": 0, "is_warmup": True,
        "env": {"JAMICA_NO_JAX": "1", "JAX_PLATFORMS": "cpu", "AMICA_THREADS": "4", "AMICA_IS_WARMUP": "1", "AMICA_COMPUTE_DIPOLES": "0", "AMICA_RESULTS_DIR": warmup_dir},
        "cmd": [py_exe, run_one, "--subject", str(w_subj), "--dataset", "ds004505", "--backend", "numpy", "--device", "cpu", "--dtype", "mixed", "--n-iter", "5", "--n-components", "64", "--random-state", "999", "--input-level", input_level, "--schema-version", "v3", "--chunk-size", chunk_size, "--output-dir", warmup_dir],
    },
]
for m_i, meth in enumerate(("picard", "infomax", "fastica"), start=3):
    w_cmd = [
        py_exe, "-m", "amica_python.benchmark.comparators",
        "--subject", str(w_subj), "--dataset", "ds004505", "--method", meth,
        "--output-dir", warmup_dir, "--input-level", input_level,
        "--n-components", "64", "--random-state", "999", "--max-iter", "10",
        "--runner-path", run_one,
    ]
    if bids_4505:
        w_cmd.extend(["--bids-root", bids_4505])
    warmup_tasks.append({
        "task_id": f"warmup_{meth}_s{shard}",
        "impl": meth, "impl_idx": m_i, "round_idx": 0, "is_warmup": True,
        "env": {"AMICA_THREADS": "4", "AMICA_IS_WARMUP": "1", "AMICA_COMPUTE_DIPOLES": "0", "AMICA_RESULTS_DIR": warmup_dir},
        "cmd": w_cmd,
    })

# Longest tasks first (LPT pool order) with methods interleaved across shards (subj % nshards == shard).
tasks = []
idx = 0

def _add(task_id: str, impl: str, cmd: list[str], env: dict[str, str]):
    global idx
    tasks.append({
        "task_id": task_id,
        "impl": impl,
        "impl_idx": idx % 48,
        "round_idx": idx // 48,
        "env": env,
        "cmd": cmd,
    })
    idx += 1

# 1) ds004505 jamica NumPy f64 & mixed (longest fits first so pool overlaps all shorter methods)
for dt, impl_tag in (("float64", "jamica_numpy_cpu"), ("mixed", "jamica_numpy_mixed")):
    for subj in range(1, 26):
        if (subj - 1) % nshards != shard:
            continue
        _add(
            f"ds004505_sub{subj:02d}_{impl_tag}",
            impl_tag,
            [
                py_exe, run_one, "--subject", str(subj), "--dataset", "ds004505",
                "--backend", "numpy", "--device", "cpu", "--dtype", dt,
                "--n-iter", str(n_iter), "--n-components", "64",
                "--random-state", str(seed), "--input-level", input_level,
                "--schema-version", "v3", "--chunk-size", chunk_size,
                "--output-dir", out_4505,
            ],
            {"JAMICA_NO_JAX": "1", "JAX_PLATFORMS": "cpu", "AMICA_THREADS": "4", "AMICA_RESULTS_DIR": out_4505},
        )

# 2) ds004505 jamica JAX CPU f64
for subj in range(1, 26):
    if (subj - 1) % nshards != shard:
        continue
    _add(
        f"ds004505_sub{subj:02d}_jamica_jax_cpu",
        "jamica_jax_cpu",
        [
            py_exe, run_one, "--subject", str(subj), "--dataset", "ds004505",
            "--backend", "jax", "--device", "cpu", "--dtype", "float64",
            "--n-iter", str(n_iter), "--n-components", "64",
            "--random-state", str(seed), "--input-level", input_level,
            "--schema-version", "v3", "--chunk-size", chunk_size,
            "--output-dir", out_4505,
        ],
        {"JAX_PLATFORMS": "cpu", "AMICA_THREADS": "4", "AMICA_RESULTS_DIR": out_4505},
    )

# 3) MNE comparators (Picard, Infomax, FastICA) interleaved across all 3 datasets
for subj in range(1, 26):
    if (subj - 1) % nshards != shard:
        continue
    for meth in ("infomax", "picard", "fastica"):
        cmd = [
            py_exe, "-m", "amica_python.benchmark.comparators",
            "--subject", str(subj), "--dataset", "ds004505", "--method", meth,
            "--output-dir", out_4505, "--input-level", input_level,
            "--n-components", "64", "--random-state", str(seed), "--max-iter", "5000",
            "--runner-path", run_one,
        ]
        if bids_4505:
            cmd.extend(["--bids-root", bids_4505])
        _add(f"ds004505_sub{subj:02d}_{meth}", meth, cmd, {"AMICA_THREADS": "4", "AMICA_RESULTS_DIR": out_4505, "AMICA_TIMING_VALID": "0", "AMICA_TIMING_INVALID_REASON": "48 fits per node; 8645355"})

for subj in range(1, 43):
    if (subj - 1) % nshards != shard:
        continue
    for meth in ("infomax", "picard", "fastica"):
        cmd = [
            py_exe, "-m", "amica_python.benchmark.comparators",
            "--subject", str(subj), "--dataset", "ds004621", "--method", meth,
            "--output-dir", out_4621, "--n-components", "64",
            "--random-state", str(seed), "--max-iter", "5000",
            "--runner-path", run_one,
        ]
        _add(f"ds004621_sub{subj:02d}_{meth}", meth, cmd, {"AMICA_THREADS": "4", "AMICA_RESULTS_DIR": out_4621, "AMICA_TIMING_VALID": "0", "AMICA_TIMING_INVALID_REASON": "48 fits per node; 8645355"})

for subj in range(37, 66):
    if (subj - 37) % nshards != shard:
        continue
    for meth in ("infomax", "picard", "fastica"):
        cmd = [
            py_exe, "-m", "amica_python.benchmark.comparators",
            "--subject", str(subj), "--dataset", "ds004504", "--method", meth,
            "--output-dir", out_4504, "--n-components", "15",
            "--random-state", str(seed), "--max-iter", "5000",
            "--runner-path", run_one,
        ]
        _add(f"ds004504_sub{subj:02d}_{meth}", meth, cmd, {"AMICA_THREADS": "4", "AMICA_RESULTS_DIR": out_4504, "AMICA_TIMING_VALID": "0", "AMICA_TIMING_INVALID_REASON": "48 fits per node; 8645355"})

Path(warmup_out).write_text(json.dumps(warmup_tasks, indent=2), encoding="utf-8")
Path(manifest_out).write_text(json.dumps(tasks, indent=2), encoding="utf-8")
print(f"[submit_realeeg_cpu_unified] shard {shard}/{nshards}: {len(warmup_tasks)} warmup + {len(tasks)} timed interleaved T=4 tasks -> {manifest_out}")
PYGEN

python "$SLURM_SUBMIT_DIR/packed_node_runner.py" \
    --mode cpu \
    --threads "$AMICA_THREADS" \
    --schedule pool \
    --warmup-manifest "$WARMUP_MANIFEST_JSON" \
    --manifest "$MANIFEST_JSON" \
    --out-manifest "${OUT_DS4505}/batch_manifest_realeeg_unified_s${SHARD}_${SLURM_JOB_ID:-local}.json" \
    --log-dir "${OUT_DS4505}/slot_logs_unified_s${SHARD}" \
    --tmp-root "$TMP_WORK" \
    --fill-idle-slots

if [ "$SHARD" = "0" ]; then
    python "$SLURM_SUBMIT_DIR/../comparator/audit_mixed_vs_f64.py" \
        --mode realeeg \
        --f64-root "$OUT_DS4505" \
        --mixed-root "$OUT_DS4505" \
        --out-json "${OUT_DS4505}/numpy_mixed_vs_f64_agreement.json" \
        --out-csv "${OUT_DS4505}/numpy_mixed_vs_f64_agreement.csv" || true
fi

echo "=== DONE unified interleaved real-EEG CPU shard ${SHARD}/${N_SHARDS} (T=$AMICA_THREADS, 48 fits/node) ==="
