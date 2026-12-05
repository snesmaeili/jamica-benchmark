#!/bin/bash
# Whole-node packed CPU iteration sweep at fixed 65,536-sample block on fir
# (Preprint exact design, zenodo.tex:451-456 & 798-806: all 25 ds004505 recordings,
# 64 PCs, block_size=65,536, iteration budgets {50, 100, 250, 500}, 64 cores/run).
#
# Execution discipline:
#   * --nodes=1 --exclusive --mem=0 on fir EPYC 9655 (192 cores = 24 CCDs x 8 cores).
#   * 5 parallel CPU implementations: jamica, jamica_mixed, pamica, pyamica, scott_huberty
#     (AMICA-Python), each running with AMICA_THREADS=64 at 2 runs/node socket-isolated
#     (Condition C: Slot 0 = 24-95 [NUMA 1-3], Slot 1 = 120-191 [NUMA 5-7], 72-core mask
#     with OMP_THREAD_LIMIT=64, --localalloc) via packed_node_runner.py --socket-isolated
#     --schedule pool --fill-idle-slots.
#   * Single-threaded Fortran reference runs in companion submit_iter_sweep_65k_cpu_fortran.sh
#     (T=1, 24 runs/node on 1 fir node).
#   * All 25 subjects sharded across 9 fir nodes (--array=0-8, 2-3 subjects/node;
#     incremental ~2.7-3.0 h/node mean, max shard <= 3.56 h = 59.3% <= 70% of 06:00:00 cap).
#   * --skip-existing automatically reuses c65536_i250 if submit_chunk_sweep_cpu.sh ran first,
#     or runs all 4 budgets standalone.
#
#SBATCH --job-name=jamica_iter65k_cpu
#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --exclude=fc30620
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=06:00:00
#SBATCH --array=0-8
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

export AMICA_THREADS="${AMICA_THREADS:-64}"
export AMICA_DISABLE_EARLYSTOP="${AMICA_DISABLE_EARLYSTOP:-1}"
export AMICA_TIMING_VALID=1
export GNU_TIME_BIN="${GNU_TIME_BIN:-/usr/bin/time}"

case "${SLURM_ARRAY_TASK_ID:-0}" in
    0) SUBJECTS="1 2 3" ;;
    1) SUBJECTS="4 5 6" ;;
    2) SUBJECTS="7 8 9" ;;
    3) SUBJECTS="10 11 12" ;;
    4) SUBJECTS="13 14 15" ;;
    5) SUBJECTS="16 17 18" ;;
    6) SUBJECTS="19 20 21" ;;
    7) SUBJECTS="22 23" ;;
    8) SUBJECTS="24 25" ;;
    *) echo "FATAL: unexpected SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID}" >&2; exit 1 ;;
esac

export SWEEP_RESULTS_DIR="${SWEEP_RESULTS_DIR:-/scratch/$USER/jamica_fir_sweep}"
mkdir -p "$SWEEP_RESULTS_DIR"
SWEEP_IMPLS="${SWEEP_IMPLS:-jamica,jamica_mixed,pamica,pyamica,scott_huberty}"
ITER_BUDGETS="${SWEEP_ITER_BUDGETS:-500,250,100,50}"
FIXED_BLOCK="${SWEEP_FIXED_BLOCK:-65536}"

echo "=== Whole-node packed CPU 65k-block iter sweep on $(hostname) (shard ${SLURM_ARRAY_TASK_ID:-0}, subjects: $SUBJECTS, T=$AMICA_THREADS) ==="
for SUBJ in $SUBJECTS; do
    srun --nodes=1 --ntasks=1 --cpu-bind=cores python chunk_sweep_cell.py \
        --dataset ds004505 --subject "$SUBJ" --input-level "${AMICA_INPUT_LEVEL:-bids}" \
        --n-components 64 --device cpu --max-iter 250 \
        --impls "$SWEEP_IMPLS" --out-root "$SWEEP_RESULTS_DIR" --prepare-only
done

TMP_WORK="${SLURM_TMPDIR:-/tmp}/iter65k_cpu_${SLURM_JOB_ID:-$$}_${SLURM_ARRAY_TASK_ID:-0}"
mkdir -p "$TMP_WORK"
MANIFEST_JSON="${TMP_WORK}/tasks_iter65k_cpu.json"
WARMUP_MANIFEST_JSON="${TMP_WORK}/warmup_iter65k_cpu.json"

python - "$MANIFEST_JSON" "$WARMUP_MANIFEST_JSON" "$SUBJECTS" "$SWEEP_IMPLS" "$ITER_BUDGETS" "$FIXED_BLOCK" "${AMICA_INPUT_LEVEL:-bids}" "$SWEEP_RESULTS_DIR" <<'PYGEN'
import json, sys
from pathlib import Path

manifest_out, warmup_out, subj_s, impls_s, iters_s, block_s, level, out_root = sys.argv[1:9]
subjects = [int(s) for s in subj_s.split() if s.strip()]
impls = [x.strip() for x in impls_s.split(",") if x.strip()]
iters = sorted([int(x) for x in iters_s.split(",") if x.strip()], reverse=True)
py_exe = sys.executable
cell_script = str(Path("chunk_sweep_cell.py").resolve())

# Untimed lightweight warm-up: ONE 5-iter fit per impl on this node into cpu/warmup/ (is_warmup=True).
warmup_tasks = []
for impl_idx, impl in enumerate(impls):
    warmup_tasks.append({
        "task_id": f"warmup_sub{subjects[0]:02d}_{impl}",
        "impl": impl,
        "impl_idx": impl_idx,
        "round_idx": 0,
        "is_warmup": True,
        "env": {"AMICA_IS_WARMUP": "1"},
        "cmd": [
            py_exe, cell_script,
            "--dataset", "ds004505", "--subject", str(subjects[0]),
            "--input-level", level, "--n-components", "64",
            "--device", "cpu", "--max-iter", "5", "--seed", "999",
            "--impls", impl, "--chunks", block_s, "--ladder-iters", "",
            "--out-root", out_root, "--no-manifest", "--is-warmup",
        ],
    })

tasks = []
# Slowest iteration budgets first; rotate impl <-> 64-core slot across (subject, budget).
for s_idx, subj in enumerate(subjects):
    for it_idx, it in enumerate(iters):
        for impl_idx, impl in enumerate(impls):
            tasks.append({
                "task_id": f"sub{subj:02d}_{impl}_c{block_s}_i{it}",
                "impl": impl,
                "impl_idx": impl_idx,
                "round_idx": s_idx * len(iters) + it_idx,
                "cmd": [
                    py_exe, cell_script,
                    "--dataset", "ds004505", "--subject", str(subj),
                    "--input-level", level, "--n-components", "64",
                    "--device", "cpu", "--max-iter", str(it),
                    "--impls", impl, "--chunks", block_s, "--ladder-iters", "",
                    "--out-root", out_root, "--skip-existing", "--no-manifest",
                ],
            })

Path(warmup_out).write_text(json.dumps(warmup_tasks, indent=2), encoding="utf-8")
Path(manifest_out).write_text(json.dumps(tasks, indent=2), encoding="utf-8")
print(f"[submit_iter_sweep_65k_cpu] generated {len(warmup_tasks)} warmup + {len(tasks)} timed 64-core tasks -> {manifest_out}")
PYGEN

python "$SLURM_SUBMIT_DIR/../packed_node_runner.py" \
    --mode cpu \
    --threads "$AMICA_THREADS" \
    --socket-isolated \
    --schedule pool \
    --warmup-manifest "$WARMUP_MANIFEST_JSON" \
    --manifest "$MANIFEST_JSON" \
    --out-manifest "${SWEEP_RESULTS_DIR}/cpu/batch_manifest_iter65k_node${SLURM_ARRAY_TASK_ID:-0}_${SLURM_JOB_ID:-local}.json" \
    --log-dir "${SWEEP_RESULTS_DIR}/cpu/slot_logs_iter65k_node${SLURM_ARRAY_TASK_ID:-0}" \
    --tmp-root "$TMP_WORK" \
    --fill-idle-slots

echo "=== DONE CPU 65k-block iter sweep shard ${SLURM_ARRAY_TASK_ID:-0}. Cells under $SWEEP_RESULTS_DIR/cpu/ ==="
