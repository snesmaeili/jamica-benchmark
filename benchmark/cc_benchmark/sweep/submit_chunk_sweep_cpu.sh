#!/bin/bash
# Whole-node packed CPU block-size sweep on fir (Preprint exact design:
# all 25 ds004505 recordings, 64 PCs, 250 iterations, 8 blocks, 64 cores/run).
#
# Execution discipline:
#   * --nodes=1 --exclusive --mem=0 on fir EPYC 9655 (192 cores = 24 CCDs x 8 cores).
#   * 5 parallel CPU implementations: jamica, jamica_mixed, pamica, pyamica, scott_huberty
#     (AMICA-Python), each running with AMICA_THREADS=64 at 2 runs/node socket-isolated
#     (Condition C, verified in fir 8680843: Slot 0 = 24-95 [NUMA 1-3], Slot 1 = 120-191
#     [NUMA 5-7], 72-core mask with OMP_THREAD_LIMIT=64, --localalloc) via
#     packed_node_runner.py --socket-isolated --schedule pool --fill-idle-slots.
#   * Single-threaded Fortran AMICA 1.7 reference runs in its companion packed script
#     submit_chunk_sweep_cpu_fortran.sh (T=1, 24 runs/node on dedicated CCDs across 2 nodes)
#     so single-threaded runs never waste 63 idle cores per slot.
#   * Blocks: 1024, 4096, 16384, 65536, 262144, 524288, 1048576 (only recordings strictly
#     longer than the block — 20 of 25 exceed 1,048,576) and full batch (all 25).
#   * All 25 subjects (--array=1-25, 1 subject/node -> 35-40 cells across 2 socket-isolated
#     slots -> ~2.61 h/node mean, longest sub-02 ~3.29 h [1.35x] / 5.96 h [2.50x]; 06:00:00 cap).
#   * NEVER splices archived Narval timings; all runs use frozen jamica 0820572 + pins.toml.
#
#SBATCH --job-name=jamica_sweep_cpu
#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --exclude=fc30620
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=06:00:00
#SBATCH --array=1-25
#SBATCH --output=%x-%A_%a.out
#SBATCH --error=%x-%A_%a.err
set -o pipefail

cd "$SLURM_SUBMIT_DIR"          # benchmark/cc_benchmark/sweep/
REPO_ROOT="${REPO_ROOT:-$(cd "$SLURM_SUBMIT_DIR/../../.." && pwd)}"
export AMICA_BENCH_VENV="${AMICA_BENCH_VENV:-$REPO_ROOT/.venv_fir_cuda129_0820572}"
source ../fir_env.sh || exit 1
export AMICA_PYTHON_VENV="${AMICA_PYTHON_VENV:-$AMICA_BENCH_VENV/bin/python}"

if [ -z "${COMPETITORS_VENV:-}" ]; then
    if [ -x "$REPO_ROOT/.venv_competitors/bin/python" ]; then
        COMPETITORS_VENV="$REPO_ROOT/.venv_competitors/bin/python"
    else
        COMPETITORS_VENV="/scratch/$USER/jamica/.venv_competitors/bin/python"
    fi
fi
export COMPETITORS_VENV
if [ -z "${PAMICA_VENV:-}" ]; then
    if [ -x "$REPO_ROOT/.venv_pamica/bin/python" ]; then
        PAMICA_VENV="$REPO_ROOT/.venv_pamica/bin/python"
    else
        PAMICA_VENV="/scratch/$USER/jamica-benchmark/.venv_pamica/bin/python"
    fi
fi
export PAMICA_VENV

for _v in "$AMICA_PYTHON_VENV" "$COMPETITORS_VENV" "$PAMICA_VENV"; do
    [ -x "$_v" ] || { echo "FATAL: no interpreter at $_v" >&2; exit 1; }
done

STRICT_FLAG="--strict"
[ "${AMICA_ALLOW_STACK_DRIFT:-0}" = "1" ] && STRICT_FLAG=""
"$COMPETITORS_VENV" "$SLURM_SUBMIT_DIR/../check_env.py" verify --venv competitors $STRICT_FLAG || exit 1
"$PAMICA_VENV"      "$SLURM_SUBMIT_DIR/../check_env.py" verify --venv pamica      $STRICT_FLAG || exit 1
source ../assert_jamica.sh || exit 1

# Preprint CPU sweep: 64 cores per run (3 runs per 192-core fir node = 8 whole CCDs each).
export AMICA_THREADS="${AMICA_THREADS:-64}"
export AMICA_DISABLE_EARLYSTOP="${AMICA_DISABLE_EARLYSTOP:-1}"
export AMICA_TIMING_VALID=1
export GNU_TIME_BIN="${GNU_TIME_BIN:-/usr/bin/time}"

SUBJ="${SLURM_ARRAY_TASK_ID:-1}"
export SWEEP_RESULTS_DIR="${SWEEP_RESULTS_DIR:-/scratch/$USER/jamica_fir_sweep}"
mkdir -p "$SWEEP_RESULTS_DIR"
SWEEP_IMPLS="${SWEEP_IMPLS:-jamica,jamica_mixed,pamica,pyamica,scott_huberty}"
# Slowest blocks first so pool packing minimizes tail latency.
CHUNKS="${SWEEP_CHUNKS:-1024,full,4096,1048576,524288,262144,16384,65536}"

echo "=== Whole-node packed CPU block-size sweep on $(hostname) (sub-$(printf '%02d' "$SUBJ"), T=$AMICA_THREADS, 2/node socket-isolated 24-95 & 120-191) ==="
# Stage 1: build atomic cached .npz input for this subject once.
srun --nodes=1 --ntasks=1 --cpu-bind=cores python chunk_sweep_cell.py \
    --dataset ds004505 --subject "$SUBJ" --input-level "${AMICA_INPUT_LEVEL:-bids}" \
    --n-components 64 --device cpu --max-iter 250 \
    --impls "$SWEEP_IMPLS" --out-root "$SWEEP_RESULTS_DIR" --prepare-only

TMP_WORK="${SLURM_TMPDIR:-/tmp}/sweep_cpu_${SLURM_JOB_ID:-$$}_sub${SUBJ}"
mkdir -p "$TMP_WORK"
MANIFEST_JSON="${TMP_WORK}/tasks_sweep_cpu_sub${SUBJ}.json"
WARMUP_MANIFEST_JSON="${TMP_WORK}/warmup_sweep_cpu_sub${SUBJ}.json"

python - "$MANIFEST_JSON" "$WARMUP_MANIFEST_JSON" "$SUBJ" "$SWEEP_IMPLS" "$CHUNKS" "${AMICA_INPUT_LEVEL:-bids}" "$SWEEP_RESULTS_DIR" <<'PYGEN'
import json, sys
from pathlib import Path

manifest_out, warmup_out, subj_s, impls_s, chunks_s, level, out_root = sys.argv[1:8]
subj = int(subj_s)
impls = [x.strip() for x in impls_s.split(",") if x.strip()]
chunks = [x.strip() for x in chunks_s.split(",") if x.strip()]
py_exe = sys.executable
cell_script = str(Path("chunk_sweep_cell.py").resolve())

# Untimed lightweight warm-up: ONE 5-iter fit per impl at block=65536 into cpu/warmup/ (is_warmup=True).
warmup_tasks = []
for impl_idx, impl in enumerate(impls):
    warmup_tasks.append({
        "task_id": f"warmup_sub{subj:02d}_{impl}",
        "impl": impl,
        "impl_idx": impl_idx,
        "round_idx": 0,
        "is_warmup": True,
        "env": {"AMICA_IS_WARMUP": "1"},
        "cmd": [
            py_exe, cell_script,
            "--dataset", "ds004505", "--subject", str(subj),
            "--input-level", level, "--n-components", "64",
            "--device", "cpu", "--max-iter", "5", "--seed", "999",
            "--impls", impl, "--chunks", "65536", "--ladder-iters", "",
            "--out-root", out_root, "--no-manifest", "--is-warmup",
        ],
    })

tasks = []
# Rotate implementation <-> 64-core (8-CCD) slot across blocks; longest blocks first.
for c_idx, ch in enumerate(chunks):
    for impl_idx, impl in enumerate(impls):
        tasks.append({
            "task_id": f"sub{subj:02d}_{impl}_c{ch}_i250",
            "impl": impl,
            "impl_idx": impl_idx,
            "round_idx": c_idx,
            "cmd": [
                py_exe, cell_script,
                "--dataset", "ds004505", "--subject", str(subj),
                "--input-level", level, "--n-components", "64",
                "--device", "cpu", "--max-iter", "250",
                "--impls", impl, "--chunks", ch, "--ladder-iters", "",
                "--out-root", out_root, "--skip-existing", "--no-manifest",
            ],
        })

Path(warmup_out).write_text(json.dumps(warmup_tasks, indent=2), encoding="utf-8")
Path(manifest_out).write_text(json.dumps(tasks, indent=2), encoding="utf-8")
print(f"[submit_chunk_sweep_cpu] generated {len(warmup_tasks)} warmup + {len(tasks)} timed 64-core CPU tasks for sub-{subj:02d} -> {manifest_out}")
PYGEN

python "$SLURM_SUBMIT_DIR/../packed_node_runner.py" \
    --mode cpu \
    --threads "$AMICA_THREADS" \
    --socket-isolated \
    --schedule pool \
    --warmup-manifest "$WARMUP_MANIFEST_JSON" \
    --manifest "$MANIFEST_JSON" \
    --out-manifest "${SWEEP_RESULTS_DIR}/cpu/batch_manifest_sub$(printf '%02d' "$SUBJ")_${SLURM_JOB_ID:-local}.json" \
    --log-dir "${SWEEP_RESULTS_DIR}/cpu/slot_logs_sub$(printf '%02d' "$SUBJ")" \
    --tmp-root "$TMP_WORK" \
    --fill-idle-slots

echo "=== DONE CPU 64-core block-size sweep sub-$(printf '%02d' "$SUBJ"). Cells under $SWEEP_RESULTS_DIR/cpu/ ==="
