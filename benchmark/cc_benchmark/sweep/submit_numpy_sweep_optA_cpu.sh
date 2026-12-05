#!/bin/bash
# Whole-node packed CPU sweep for jamica NumPy backend — Option (a) ONLY (Item 12).
#
# Approved scope (Option (a) ONLY — full 8-block Option (b) is NOT implemented):
#   * Task 0 (block-sweep reference point): chunk_size="auto" ONLY (1 point per recording
#     x all 25 ds004505 subjects, 64 PCs, 250 iterations = 25 fits).
#   * Task 1 (65,536-block iteration sweep): block_size=65,536 x {500, 250, 100, 50}
#     iterations x all 25 ds004505 subjects, 64 PCs = 100 fits.
#
# Execution discipline:
#   * --account=rrg-kjerbi_cpu, --exclude=fc30620, --nodes=1 --ntasks=1 --cpus-per-task=192
#     --exclusive --mem=0 on fir EPYC 9655.
#   * AMICA_THREADS=64 (3 runs/node, each pinned to 8 whole CCDs: 0-63, 64-127, 128-191)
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
#SBATCH --time=06:00:00
#SBATCH --array=0-1
#SBATCH --output=%x-%A_%a.out
#SBATCH --error=%x-%A_%a.err
set -o pipefail

cd "$SLURM_SUBMIT_DIR"          # benchmark/cc_benchmark/sweep/
REPO_ROOT="${REPO_ROOT:-$(cd "$SLURM_SUBMIT_DIR/../../.." && pwd)}"
export AMICA_BENCH_VENV="${AMICA_BENCH_VENV:-$REPO_ROOT/.venv_fir_cuda129_ac8bbc3}"
source ../fir_env.sh || exit 1
export AMICA_PYTHON_VENV="${AMICA_PYTHON_VENV:-$AMICA_BENCH_VENV/bin/python}"
source ../assert_jamica.sh || exit 1

export AMICA_THREADS="${AMICA_THREADS:-64}"
export AMICA_DISABLE_EARLYSTOP="${AMICA_DISABLE_EARLYSTOP:-1}"
export GNU_TIME_BIN="${GNU_TIME_BIN:-/usr/bin/time}"

export SWEEP_RESULTS_DIR="${SWEEP_RESULTS_DIR:-/scratch/$USER/jamica_fir_sweep}"
mkdir -p "$SWEEP_RESULTS_DIR"

TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
case "$TASK_ID" in
    0)
        MODE_TAG="auto_block"
        CHUNKS="auto"
        ITERS="250"
        ;;
    1)
        MODE_TAG="iter65k"
        CHUNKS="65536"
        ITERS="500,250,100,50"
        ;;
    *)
        echo "FATAL: unexpected SLURM_ARRAY_TASK_ID=${TASK_ID}" >&2
        exit 1
        ;;
esac

echo "=== Whole-node packed jamica NumPy CPU sweep Option (a) [$MODE_TAG] on $(hostname) (25 subjects, T=$AMICA_THREADS, 3x8-CCD slots) ==="
# Stage 1: ensure cached .npz inputs exist for all 25 ds004505 subjects.
for SUBJ in $(seq 1 25); do
    srun --nodes=1 --ntasks=1 --cpu-bind=cores python chunk_sweep_cell.py \
        --dataset ds004505 --subject "$SUBJ" --input-level "${AMICA_INPUT_LEVEL:-bids}" \
        --n-components 64 --device cpu --max-iter 250 \
        --impls jamica_numpy --out-root "$SWEEP_RESULTS_DIR" --prepare-only
done

TMP_WORK="${SLURM_TMPDIR:-/tmp}/np_sweep_optA_${MODE_TAG}_${SLURM_JOB_ID:-$$}"
mkdir -p "$TMP_WORK"
MANIFEST_JSON="${TMP_WORK}/tasks_np_sweep_optA_${MODE_TAG}.json"

python - "$MANIFEST_JSON" "$CHUNKS" "$ITERS" "${AMICA_INPUT_LEVEL:-bids}" "$SWEEP_RESULTS_DIR" <<'PYGEN'
import json, sys
from pathlib import Path

manifest_out, chunks_s, iters_s, level, out_root = sys.argv[1:6]
chunks = [x.strip() for x in chunks_s.split(",") if x.strip()]
iters = sorted([int(x) for x in iters_s.split(",") if x.strip()], reverse=True)
py_exe = sys.executable
cell_script = str(Path("chunk_sweep_cell.py").resolve())

tasks = []
idx = 0
for it in iters:
    for ch in chunks:
        for subj in range(1, 26):
            tasks.append({
                "task_id": f"sub{subj:02d}_jamica_numpy_c{ch}_i{it}",
                "impl": "jamica_numpy",
                "impl_idx": idx % 3,
                "round_idx": idx // 3,
                "cmd": [
                    py_exe, cell_script,
                    "--dataset", "ds004505", "--subject", str(subj),
                    "--input-level", level, "--n-components", "64",
                    "--device", "cpu", "--max-iter", str(it),
                    "--impls", "jamica_numpy", "--chunks", ch, "--ladder-iters", "",
                    "--out-root", out_root, "--skip-existing", "--no-manifest",
                ],
            })
            idx += 1

Path(manifest_out).write_text(json.dumps(tasks, indent=2), encoding="utf-8")
print(f"[submit_numpy_sweep_optA_cpu] generated {len(tasks)} packed 64-core jamica_numpy tasks -> {manifest_out}")
PYGEN

python "$SLURM_SUBMIT_DIR/../packed_node_runner.py" \
    --mode cpu \
    --threads "$AMICA_THREADS" \
    --schedule pool \
    --manifest "$MANIFEST_JSON" \
    --out-manifest "${SWEEP_RESULTS_DIR}/cpu/batch_manifest_numpy_optA_${MODE_TAG}_${SLURM_JOB_ID:-local}.json" \
    --log-dir "${SWEEP_RESULTS_DIR}/cpu/slot_logs_numpy_optA_${MODE_TAG}" \
    --tmp-root "$TMP_WORK" \
    --fill-idle-slots

echo "=== DONE jamica NumPy CPU sweep Option (a) [$MODE_TAG]. Cells under $SWEEP_RESULTS_DIR/cpu/ ==="
