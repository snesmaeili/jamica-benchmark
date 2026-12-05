#!/bin/bash
# Whole-node packed CPU iteration sweep at fixed 65,536-sample block — Single-threaded
# Fortran AMICA 1.7 reference (Preprint exact design, zenodo.tex:451-456 & 798-806:
# all 25 ds004505 recordings, 64 PCs, block_size=65,536, iters {50, 100, 250, 500}, T=1).
#
# Execution discipline:
#   * --nodes=1 --exclusive --mem=0 on fir EPYC 9655 (192 cores = 24 CCDs x 8 cores).
#   * Packs 24 single-threaded Fortran runs on 1 whole fir node (1 core per CCD via
#     --threads 1 --ccd-stride 1 --schedule pool --fill-idle-slots).
#   * 25 subjects x 4 budgets = 100 cells (75 incremental if c65536_i250 exists) across
#     24 CCDs -> ~3.2 h standalone (~2.2 h incremental), well under 8h cap.
#
#SBATCH --job-name=jamica_iter65k_cpu_fortran
#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --exclude=fc30620
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=08:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
set -o pipefail

cd "$SLURM_SUBMIT_DIR"          # benchmark/cc_benchmark/sweep/
REPO_ROOT="${REPO_ROOT:-$(cd "$SLURM_SUBMIT_DIR/../../.." && pwd)}"
export AMICA_BENCH_VENV="${AMICA_BENCH_VENV:-$REPO_ROOT/.venv_fir_cuda129_0820572}"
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

export SWEEP_RESULTS_DIR="${SWEEP_RESULTS_DIR:-/scratch/$USER/jamica_fir_sweep}"
mkdir -p "$SWEEP_RESULTS_DIR"
ITER_BUDGETS="${SWEEP_ITER_BUDGETS:-500,250,100,50}"
FIXED_BLOCK="${SWEEP_FIXED_BLOCK:-65536}"

echo "=== Whole-node packed Fortran (T=1, 24 CCDs) 65k-block iter sweep on $(hostname) (all 25 subjects) ==="
for SUBJ in $(seq 1 25); do
    srun --nodes=1 --ntasks=1 --cpu-bind=cores python chunk_sweep_cell.py \
        --dataset ds004505 --subject "$SUBJ" --input-level "${AMICA_INPUT_LEVEL:-bids}" \
        --n-components 64 --device cpu --max-iter 250 \
        --impls fortran --fortran-threads 1 --out-root "$SWEEP_RESULTS_DIR" --prepare-only
done

TMP_WORK="${SLURM_TMPDIR:-/tmp}/iter65k_cpu_fortran_${SLURM_JOB_ID:-$$}"
mkdir -p "$TMP_WORK"
MANIFEST_JSON="${TMP_WORK}/tasks_iter65k_cpu_fortran.json"
WARMUP_MANIFEST_JSON="${TMP_WORK}/warmup_iter65k_cpu_fortran.json"

python - "$MANIFEST_JSON" "$WARMUP_MANIFEST_JSON" "$ITER_BUDGETS" "$FIXED_BLOCK" "${AMICA_INPUT_LEVEL:-bids}" "$SWEEP_RESULTS_DIR" <<'PYGEN'
import json, sys
from pathlib import Path

manifest_out, warmup_out, iters_s, block_s, level, out_root = sys.argv[1:7]
iters = sorted([int(x) for x in iters_s.split(",") if x.strip()], reverse=True)
py_exe = sys.executable
cell_script = str(Path("chunk_sweep_cell.py").resolve())

# Untimed lightweight warm-up: ONE 5-iter Fortran T=1 fit on this node into cpu/warmup/ (is_warmup=True).
warmup_tasks = [{
    "task_id": "warmup_sub01_fortran",
    "impl": "fortran",
    "impl_idx": 0,
    "round_idx": 0,
    "is_warmup": True,
    "env": {"AMICA_THREADS": "1", "AMICA_IS_WARMUP": "1"},
    "cmd": [
        py_exe, cell_script,
        "--dataset", "ds004505", "--subject", "1",
        "--input-level", level, "--n-components", "64",
        "--device", "cpu", "--max-iter", "5", "--seed", "999",
        "--impls", "fortran", "--fortran-threads", "1",
        "--chunks", block_s, "--ladder-iters", "",
        "--out-root", out_root, "--no-manifest", "--is-warmup",
    ],
}]

tasks = []
for it_idx, it in enumerate(iters):
    for s_idx, subj in enumerate(range(1, 26)):
        tasks.append({
            "task_id": f"sub{subj:02d}_fortran_c{block_s}_i{it}",
            "impl": "fortran",
            "impl_idx": s_idx,
            "round_idx": it_idx,
            "env": {"AMICA_THREADS": "1"},
            "cmd": [
                py_exe, cell_script,
                "--dataset", "ds004505", "--subject", str(subj),
                "--input-level", level, "--n-components", "64",
                "--device", "cpu", "--max-iter", str(it),
                "--impls", "fortran", "--fortran-threads", "1",
                "--chunks", block_s, "--ladder-iters", "",
                "--out-root", out_root, "--skip-existing", "--no-manifest",
            ],
        })

Path(warmup_out).write_text(json.dumps(warmup_tasks, indent=2), encoding="utf-8")
Path(manifest_out).write_text(json.dumps(tasks, indent=2), encoding="utf-8")
print(f"[submit_iter_sweep_65k_cpu_fortran] generated {len(warmup_tasks)} warmup + {len(tasks)} timed T=1 Fortran tasks -> {manifest_out}")
PYGEN

python "$SLURM_SUBMIT_DIR/../packed_node_runner.py" \
    --mode cpu \
    --threads 1 \
    --ccd-stride 1 \
    --schedule pool \
    --warmup-manifest "$WARMUP_MANIFEST_JSON" \
    --manifest "$MANIFEST_JSON" \
    --out-manifest "${SWEEP_RESULTS_DIR}/cpu/batch_manifest_iter65k_fortran_${SLURM_JOB_ID:-local}.json" \
    --log-dir "${SWEEP_RESULTS_DIR}/cpu/slot_logs_iter65k_fortran" \
    --tmp-root "$TMP_WORK" \
    --fill-idle-slots

echo "=== DONE Fortran T=1 65k-block iter sweep (25 subjects). Cells under $SWEEP_RESULTS_DIR/cpu/ ==="
