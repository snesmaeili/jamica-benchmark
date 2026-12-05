#!/bin/bash
# Whole-node packed CPU block-size sweep — Single-threaded Fortran AMICA 1.7 reference
# (Preprint exact design: all 25 ds004505 recordings, 64 PCs, 250 iterations, 8 blocks,
# Fortran single-threaded T=1).
#
# Execution discipline:
#   * --nodes=1 --exclusive --mem=0 on fir EPYC 9655 (192 cores = 24 CCDs x 8 cores).
#   * Packs 24 single-threaded Fortran runs per node (1 core per CCD via --threads 1
#     --ccd-stride 1, giving each run a dedicated 32 MiB L3 cache: cores 0, 8, ..., 184)
#     across 2 whole fir nodes (--array=0-1):
#       Node 0: subjects 1..13 (101 valid cells across 24 CCDs -> ~4.2 cells/CCD -> ~4.5h)
#       Node 1: subjects 14..25 (94 valid cells across 24 CCDs -> ~3.9 cells/CCD -> ~4.2h)
#   * Avoids wasting 63 idle cores per slot on the 64-core sweep nodes (saves >12,000 core-h).
#   * Blocks: 1024, 4096, 16384, 65536, 262144, 524288, 1048576 (only recordings strictly
#     longer than the block) and full batch (all 25).
#
#SBATCH --job-name=jamica_sweep_cpu_fortran
#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --exclude=fc30620
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=08:00:00
#SBATCH --array=0-1
#SBATCH --output=%x-%A_%a.out
#SBATCH --error=%x-%A_%a.err
set -o pipefail

cd "$SLURM_SUBMIT_DIR"          # benchmark/cc_benchmark/sweep/
REPO_ROOT="${REPO_ROOT:-$(cd "$SLURM_SUBMIT_DIR/../../.." && pwd)}"
export AMICA_BENCH_VENV="${AMICA_BENCH_VENV:-$REPO_ROOT/.venv_fir_cuda129_ac8bbc3}"
source ../fir_env.sh || exit 1
export AMICA_PYTHON_VENV="${AMICA_PYTHON_VENV:-$AMICA_BENCH_VENV/bin/python}"
[ -x "$AMICA_PYTHON_VENV" ] || { echo "FATAL: no interpreter at $AMICA_PYTHON_VENV" >&2; exit 1; }
source ../assert_jamica.sh || exit 1

export AMICA_THREADS=1
export AMICA_DISABLE_EARLYSTOP="${AMICA_DISABLE_EARLYSTOP:-1}"
export AMICA_TIMING_VALID=1
export GNU_TIME_BIN="${GNU_TIME_BIN:-/usr/bin/time}"

# Fortran AMICA 1.7 reference binary (verified against pins.toml SHA-256).
export AMICA17_BIN="${AMICA17_BIN:-$REPO_ROOT/fortran/amica17}"
AMICA17_SHA_EXPECTED="${AMICA17_SHA_EXPECTED:-$("$AMICA_PYTHON_VENV" "$SLURM_SUBMIT_DIR/../check_env.py" fortran-sha)}"
export AMICA17_SHA_EXPECTED
if [ -x "${AMICA17_BIN}" ]; then
    _sha=$(sha256sum "$AMICA17_BIN" | awk '{print $1}')
    if [ "$_sha" != "$AMICA17_SHA_EXPECTED" ]; then
        echo "FATAL: $AMICA17_BIN has sha $_sha, expected $AMICA17_SHA_EXPECTED (pins.toml)" >&2
        exit 1
    fi
    echo "Fortran reference binary verified: $AMICA17_BIN (sha ${_sha:0:12}...)"
    module load openmpi/4.1.5 flexiblas 2>/dev/null || true
else
    echo "FATAL: no Fortran binary at $AMICA17_BIN" >&2
    exit 1
fi

case "${SLURM_ARRAY_TASK_ID:-0}" in
    0) SUBJECTS="1 2 3 4 5 6 7 8 9 10 11 12 13" ;;
    1) SUBJECTS="14 15 16 17 18 19 20 21 22 23 24 25" ;;
    *) echo "FATAL: unexpected SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID}" >&2; exit 1 ;;
esac

export SWEEP_RESULTS_DIR="${SWEEP_RESULTS_DIR:-/scratch/$USER/jamica_fir_sweep}"
mkdir -p "$SWEEP_RESULTS_DIR"
CHUNKS="${SWEEP_CHUNKS:-1024,4096,16384,65536,262144,524288,1048576,full}"

echo "=== Whole-node packed Fortran (T=1, 24 CCDs/node) CPU block-size sweep on $(hostname) (shard ${SLURM_ARRAY_TASK_ID:-0}, subjects: $SUBJECTS) ==="
# Stage 1: ensure atomic cached .npz inputs exist for this node's subjects.
for SUBJ in $SUBJECTS; do
    srun --nodes=1 --ntasks=1 --cpu-bind=cores python chunk_sweep_cell.py \
        --dataset ds004505 --subject "$SUBJ" --input-level "${AMICA_INPUT_LEVEL:-bids}" \
        --n-components 64 --device cpu --max-iter 250 \
        --impls fortran --fortran-threads 1 --out-root "$SWEEP_RESULTS_DIR" --prepare-only
done

TMP_WORK="${SLURM_TMPDIR:-/tmp}/sweep_cpu_fortran_${SLURM_JOB_ID:-$$}_${SLURM_ARRAY_TASK_ID:-0}"
mkdir -p "$TMP_WORK"
MANIFEST_JSON="${TMP_WORK}/tasks_sweep_cpu_fortran.json"
WARMUP_MANIFEST_JSON="${TMP_WORK}/warmup_sweep_cpu_fortran.json"

python - "$MANIFEST_JSON" "$WARMUP_MANIFEST_JSON" "$SUBJECTS" "$CHUNKS" "${AMICA_INPUT_LEVEL:-bids}" "$SWEEP_RESULTS_DIR" <<'PYGEN'
import json, sys
from pathlib import Path

manifest_out, warmup_out, subj_s, chunks_s, level, out_root = sys.argv[1:7]
subjects = [int(s) for s in subj_s.split() if s.strip()]
chunks = [x.strip() for x in chunks_s.split(",") if x.strip()]
py_exe = sys.executable
cell_script = str(Path("chunk_sweep_cell.py").resolve())

# Untimed lightweight warm-up: ONE 5-iter Fortran T=1 fit on this node into cpu/warmup/ (is_warmup=True).
warmup_tasks = [{
    "task_id": f"warmup_sub{subjects[0]:02d}_fortran",
    "impl": "fortran",
    "impl_idx": 0,
    "round_idx": 0,
    "is_warmup": True,
    "env": {"AMICA_THREADS": "1", "AMICA_IS_WARMUP": "1"},
    "cmd": [
        py_exe, cell_script,
        "--dataset", "ds004505", "--subject", str(subjects[0]),
        "--input-level", level, "--n-components", "64",
        "--device", "cpu", "--max-iter", "5", "--seed", "999",
        "--impls", "fortran", "--fortran-threads", "1",
        "--chunks", "65536", "--ladder-iters", "",
        "--out-root", out_root, "--no-manifest", "--is-warmup",
    ],
}]

tasks = []
for s_idx, subj in enumerate(subjects):
    for c_idx, ch in enumerate(chunks):
        tasks.append({
            "task_id": f"sub{subj:02d}_fortran_c{ch}_i250",
            "impl": "fortran",
            "impl_idx": c_idx,
            "round_idx": s_idx,
            "env": {"AMICA_THREADS": "1"},
            "cmd": [
                py_exe, cell_script,
                "--dataset", "ds004505", "--subject", str(subj),
                "--input-level", level, "--n-components", "64",
                "--device", "cpu", "--max-iter", "250",
                "--impls", "fortran", "--fortran-threads", "1",
                "--chunks", ch, "--ladder-iters", "",
                "--out-root", out_root, "--skip-existing", "--no-manifest",
            ],
        })

Path(warmup_out).write_text(json.dumps(warmup_tasks, indent=2), encoding="utf-8")
Path(manifest_out).write_text(json.dumps(tasks, indent=2), encoding="utf-8")
print(f"[submit_chunk_sweep_cpu_fortran] generated {len(warmup_tasks)} warmup + {len(tasks)} timed T=1 Fortran tasks -> {manifest_out}")
PYGEN

python "$SLURM_SUBMIT_DIR/../packed_node_runner.py" \
    --mode cpu \
    --threads 1 \
    --ccd-stride 1 \
    --schedule pool \
    --warmup-manifest "$WARMUP_MANIFEST_JSON" \
    --manifest "$MANIFEST_JSON" \
    --out-manifest "${SWEEP_RESULTS_DIR}/cpu/batch_manifest_fortran_node${SLURM_ARRAY_TASK_ID:-0}_${SLURM_JOB_ID:-local}.json" \
    --log-dir "${SWEEP_RESULTS_DIR}/cpu/slot_logs_fortran_node${SLURM_ARRAY_TASK_ID:-0}" \
    --tmp-root "$TMP_WORK" \
    --fill-idle-slots

echo "=== DONE Fortran T=1 CPU block-size sweep shard ${SLURM_ARRAY_TASK_ID:-0}. Cells under $SWEEP_RESULTS_DIR/cpu/ ==="
