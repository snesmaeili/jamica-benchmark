#!/bin/bash
# Whole-node packed CPU sweep for jamica NumPy backend — Option (a) ONLY (Item 12 + Item 3b).
#
# Approved scope (Option (a) ONLY — full 8-block Option (b) is NOT implemented):
#   * Both float64 (`jamica_numpy`) and mixed precision (`jamica_numpy_mixed`, dtype="mixed").
#   * Split across 5 exclusive fir nodes (--array=0-4, --time=10:00:00) at 2/node
#     socket-isolated (Condition C: Slot 0 = 24-95 [NUMA 1-3], Slot 1 = 120-191 [NUMA 5-7],
#     OMP_THREAD_LIMIT=64, --localalloc) so EVERY task stays <= 70% of walltime cap
#     anchored to 8663170 fir EPYC 9655 measured 64-core speed (122.1s / 50 iters f64):
#       - Task 0: chunk_size="auto" ONLY (25 f64 + 25 mixed = 50 fits at 250 iters; ~6.46h = 64.6%)
#       - Task 1: 65,536-block iter sweep f64 sub-01..13 (52 fits; ~6.65h = 66.5%)
#       - Task 2: 65,536-block iter sweep f64 sub-14..25 (48 fits; ~6.64h = 66.4%)
#       - Task 3: 65,536-block iter sweep mixed sub-01..13 (52 fits; ~4.99h = 49.9%)
#       - Task 4: 65,536-block iter sweep mixed sub-14..25 (48 fits; ~4.98h = 49.8%)
#
# Execution discipline:
#   * --account=rrg-kjerbi_cpu, --exclude=fc30620, --nodes=1 --ntasks=1 --cpus-per-task=192
#     --exclusive --mem=0 on fir EPYC 9655.
#   * AMICA_THREADS=64 (2 runs/node socket-isolated via --socket-isolated: 24-95 & 120-191)
#     matching the parallel CPU sweep layout, writing directly into the same study folder
#     ($SWEEP_RESULTS_DIR/cpu/) under cauto_i250_r1/ and c65536_i{50,100,250,500}_r1/.
#   * DO NOT SUBMIT until Hamza approves (sbatch --test-only only).
#
#SBATCH --job-name=jamica_np_sweep_optA
#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --exclude=fc30620
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=192
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=10:00:00
#SBATCH --array=0-4
#SBATCH --output=%x-%A_%a.out
#SBATCH --error=%x-%A_%a.err
set -o pipefail

cd "$SLURM_SUBMIT_DIR"          # benchmark/cc_benchmark/sweep/
REPO_ROOT="${REPO_ROOT:-$(cd "$SLURM_SUBMIT_DIR/../../.." && pwd)}"
export AMICA_BENCH_VENV="${AMICA_BENCH_VENV:-$REPO_ROOT/.venv_fir_cuda129_0820572}"
source ../fir_env.sh || exit 1
export AMICA_PYTHON_VENV="${AMICA_PYTHON_VENV:-$AMICA_BENCH_VENV/bin/python}"
source ../assert_jamica.sh || exit 1

export AMICA_THREADS="${AMICA_THREADS:-64}"
export AMICA_DISABLE_EARLYSTOP="${AMICA_DISABLE_EARLYSTOP:-1}"
export AMICA_TIMING_VALID=1
export GNU_TIME_BIN="${GNU_TIME_BIN:-/usr/bin/time}"

export SWEEP_RESULTS_DIR="${SWEEP_RESULTS_DIR:-/scratch/$USER/jamica_fir_sweep}"
mkdir -p "$SWEEP_RESULTS_DIR"

TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
case "$TASK_ID" in
    0)
        MODE_TAG="auto_block_f64_mixed"
        IMPLS="jamica_numpy,jamica_numpy_mixed"
        CHUNKS="auto"
        ITERS="250"
        SUBJ_START=1
        SUBJ_END=25
        ;;
    1)
        MODE_TAG="iter65k_f64_p1"
        IMPLS="jamica_numpy"
        CHUNKS="65536"
        ITERS="500,250,100,50"
        SUBJ_START=1
        SUBJ_END=13
        ;;
    2)
        MODE_TAG="iter65k_f64_p2"
        IMPLS="jamica_numpy"
        CHUNKS="65536"
        ITERS="500,250,100,50"
        SUBJ_START=14
        SUBJ_END=25
        ;;
    3)
        MODE_TAG="iter65k_mixed_p1"
        IMPLS="jamica_numpy_mixed"
        CHUNKS="65536"
        ITERS="500,250,100,50"
        SUBJ_START=1
        SUBJ_END=13
        ;;
    4)
        MODE_TAG="iter65k_mixed_p2"
        IMPLS="jamica_numpy_mixed"
        CHUNKS="65536"
        ITERS="500,250,100,50"
        SUBJ_START=14
        SUBJ_END=25
        ;;
    *)
        echo "FATAL: unexpected SLURM_ARRAY_TASK_ID=${TASK_ID}" >&2
        exit 1
        ;;
esac

echo "=== Whole-node packed jamica NumPy CPU sweep Option (a) [$MODE_TAG: $IMPLS sub-${SUBJ_START}..${SUBJ_END}] on $(hostname) (T=$AMICA_THREADS, 2/node socket-isolated 24-95 & 120-191) ==="
# Stage 1: ensure cached .npz inputs exist for this task's subjects.
for SUBJ in $(seq "$SUBJ_START" "$SUBJ_END"); do
    srun --nodes=1 --ntasks=1 --cpu-bind=cores python chunk_sweep_cell.py \
        --dataset ds004505 --subject "$SUBJ" --input-level "${AMICA_INPUT_LEVEL:-bids}" \
        --n-components 64 --device cpu --max-iter 250 \
        --impls "$IMPLS" --out-root "$SWEEP_RESULTS_DIR" --prepare-only
done

TMP_WORK="${SLURM_TMPDIR:-/tmp}/np_sweep_optA_${MODE_TAG}_${SLURM_JOB_ID:-$$}"
mkdir -p "$TMP_WORK"
MANIFEST_JSON="${TMP_WORK}/tasks_np_sweep_optA_${MODE_TAG}.json"
WARMUP_MANIFEST_JSON="${TMP_WORK}/warmup_np_sweep_optA_${MODE_TAG}.json"

python - "$MANIFEST_JSON" "$WARMUP_MANIFEST_JSON" "$IMPLS" "$CHUNKS" "$ITERS" "${AMICA_INPUT_LEVEL:-bids}" "$SWEEP_RESULTS_DIR" "$SUBJ_START" "$SUBJ_END" <<'PYGEN'
import json, sys
from pathlib import Path

manifest_out, warmup_out, impls_s, chunks_s, iters_s, level, out_root, s_start_s, s_end_s = sys.argv[1:10]
subj_start, subj_end = int(s_start_s), int(s_end_s)
impls = [x.strip() for x in impls_s.split(",") if x.strip()]
chunks = [x.strip() for x in chunks_s.split(",") if x.strip()]
iters = sorted([int(x) for x in iters_s.split(",") if x.strip()], reverse=True)
py_exe = sys.executable
cell_script = str(Path("chunk_sweep_cell.py").resolve())

# Untimed lightweight warm-up: ONE 5-iter fit per impl on this node into cpu/warmup/ (is_warmup=True).
warmup_tasks = []
for impl_idx, impl in enumerate(impls):
    warmup_tasks.append({
        "task_id": f"warmup_sub{subj_start:02d}_{impl}",
        "impl": impl,
        "impl_idx": impl_idx,
        "round_idx": 0,
        "is_warmup": True,
        "env": {"AMICA_IS_WARMUP": "1"},
        "cmd": [
            py_exe, cell_script,
            "--dataset", "ds004505", "--subject", str(subj_start),
            "--input-level", level, "--n-components", "64",
            "--device", "cpu", "--max-iter", "5", "--seed", "999",
            "--impls", impl, "--chunks", chunks[0], "--ladder-iters", "",
            "--out-root", out_root, "--no-manifest", "--is-warmup",
        ],
    })

tasks = []
idx = 0
for it in iters:
    for ch in chunks:
        for subj in range(subj_start, subj_end + 1):
            for impl in impls:
                tasks.append({
                    "task_id": f"sub{subj:02d}_{impl}_c{ch}_i{it}",
                    "impl": impl,
                    "impl_idx": idx % 2,
                    "round_idx": idx // 2,
                    "cmd": [
                        py_exe, cell_script,
                        "--dataset", "ds004505", "--subject", str(subj),
                        "--input-level", level, "--n-components", "64",
                        "--device", "cpu", "--max-iter", str(it),
                        "--impls", impl, "--chunks", ch, "--ladder-iters", "",
                        "--out-root", out_root, "--skip-existing", "--no-manifest",
                    ],
                })
                idx += 1

Path(warmup_out).write_text(json.dumps(warmup_tasks, indent=2), encoding="utf-8")
Path(manifest_out).write_text(json.dumps(tasks, indent=2), encoding="utf-8")
print(f"[submit_numpy_sweep_optA_cpu] generated {len(warmup_tasks)} warmup + {len(tasks)} timed 64-core socket-isolated NumPy tasks -> {manifest_out}")
PYGEN

python "$SLURM_SUBMIT_DIR/../packed_node_runner.py" \
    --mode cpu \
    --threads "$AMICA_THREADS" \
    --socket-isolated \
    --schedule pool \
    --warmup-manifest "$WARMUP_MANIFEST_JSON" \
    --manifest "$MANIFEST_JSON" \
    --out-manifest "${SWEEP_RESULTS_DIR}/cpu/batch_manifest_numpy_optA_${MODE_TAG}_${SLURM_JOB_ID:-local}.json" \
    --log-dir "${SWEEP_RESULTS_DIR}/cpu/slot_logs_numpy_optA_${MODE_TAG}" \
    --tmp-root "$TMP_WORK" \
    --fill-idle-slots

if [ "$TASK_ID" = "0" ]; then
    python "$SLURM_SUBMIT_DIR/../../comparator/audit_mixed_vs_f64.py" \
        --mode comparator \
        --root "${SWEEP_RESULTS_DIR}/cpu/cauto_i250_r1" || true
fi

echo "=== DONE jamica NumPy CPU sweep Option (a) [$MODE_TAG]. Cells under $SWEEP_RESULTS_DIR/cpu/ ==="
