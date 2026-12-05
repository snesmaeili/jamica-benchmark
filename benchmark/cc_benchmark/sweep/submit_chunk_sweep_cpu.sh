#!/bin/bash
# Whole-node packed CPU block-size sweep on fir (Decision D3 / R1-04 / R1-17).
#
# Runs ALL 6 CPU implementations (jamica, pAMICA, pyamica, amica-python EM +
# DAAREM, Fortran AMICA 1.7) on the EXACT SAME fir hardware, locked stack
# (pins.toml -> frozen jamica ac8bbc3), and matched AMICA_THREADS, packed onto
# 2 exclusive whole nodes (24 CCDs x 8 cores/node at T=8, or 48 half-CCDs x 4
# cores/node at T=4). NEVER splices archived Narval timings against fir.
#
# Deterministic 8-subject length-stratified cohort (matching D10):
#   ds004505 subjects sorted ascending by n_samples @ 250 Hz, quantile ranks
#   round(linspace(0, 24, 8)) = [0, 3, 7, 10, 14, 17, 21, 24]:
#     Node 0 (--array=0): sub-01 (785k), sub-22 (1.11M), sub-13 (1.12M), sub-02 (1.36M) [4.38M]
#     Node 1 (--array=1): sub-05 (1.04M), sub-03 (1.10M), sub-10 (1.14M), sub-18 (1.16M) [4.44M]
#   Each node packs ~248 valid cells across 24 CCDs (~10 cells/CCD), rotating
#   implementation <-> CCD across subjects/chunks under full-node load.
#
# Cost comparison vs un-packed Narval-era 25-node exclusive sweep (11,200 core-h):
#   2 whole nodes x ~1.25 h expected = 2.50 node-h = 480 core-h (~10,720 core-h saved).
#
#SBATCH --job-name=jamica_sweep_cpu
#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --exclude=fc30620
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=03:00:00
#SBATCH --array=0-1
#SBATCH --output=%x-%A_%a.out
#SBATCH --error=%x-%A_%a.err
set -o pipefail

cd "$SLURM_SUBMIT_DIR"          # benchmark/cc_benchmark/sweep/
source ../fir_env.sh || exit 1
REPO_ROOT="${REPO_ROOT:-$(cd "$SLURM_SUBMIT_DIR/../../.." && pwd)}"
export AMICA_PYTHON_VENV="${AMICA_PYTHON_VENV:-${AMICA_BENCH_VENV:-$REPO_ROOT/.venv_fir_cuda129_ac8bbc3}/bin/python}"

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

export AMICA_THREADS="${AMICA_THREADS:-8}"
export AMICA_DISABLE_EARLYSTOP="${AMICA_DISABLE_EARLYSTOP:-1}"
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
    module load openmpi/4.1.5 flexiblas 2>/dev/null || true
else
    echo "FATAL: no Fortran binary at $AMICA17_BIN" >&2
    exit 1
fi

case "${SLURM_ARRAY_TASK_ID:-0}" in
    0) SUBJECTS="1 22 13 2" ;;
    1) SUBJECTS="5 3 10 18" ;;
    *) echo "FATAL: unexpected SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID}" >&2; exit 1 ;;
esac

export SWEEP_RESULTS_DIR="${SWEEP_RESULTS_DIR:-/scratch/$USER/jamica_fir_sweep}"
mkdir -p "$SWEEP_RESULTS_DIR"
SWEEP_IMPLS="${SWEEP_IMPLS:-jamica,pamica,pyamica,scott_huberty,scott_huberty_daarem,fortran}"
CHUNKS="${SWEEP_CHUNKS:-1024,4096,16384,65536,262144,524288,1048576,full}"
LADDER_ITERS="${SWEEP_LADDER_ITERS:-50,100,500}"

echo "=== Whole-node packed CPU block-size sweep on $(hostname) (node shard ${SLURM_ARRAY_TASK_ID:-0}, subjects: $SUBJECTS, T=$AMICA_THREADS) ==="
# Stage 1: build atomic cached .npz inputs for this node's 4 subjects once.
for SUBJ in $SUBJECTS; do
    srun --nodes=1 --ntasks=1 --cpu-bind=cores python chunk_sweep_cell.py \
        --dataset ds004505 --subject "$SUBJ" --input-level "${AMICA_INPUT_LEVEL:-bids}" \
        --n-components 64 --device cpu --max-iter 250 \
        --impls "$SWEEP_IMPLS" --out-root "$SWEEP_RESULTS_DIR" --prepare-only
done

TMP_WORK="${SLURM_TMPDIR:-/tmp}/sweep_cpu_${SLURM_JOB_ID:-$$}_${SLURM_ARRAY_TASK_ID:-0}"
mkdir -p "$TMP_WORK"
MANIFEST_JSON="${TMP_WORK}/tasks_sweep_cpu.json"

python - "$MANIFEST_JSON" "$SUBJECTS" "$SWEEP_IMPLS" "$CHUNKS" "$LADDER_ITERS" "${AMICA_INPUT_LEVEL:-bids}" "$SWEEP_RESULTS_DIR" <<'PYGEN'
import json, sys
from pathlib import Path

manifest_out, subj_s, impls_s, chunks_s, ladder_s, level, out_root = sys.argv[1:8]
subjects = [int(s) for s in subj_s.split() if s.strip()]
impls = [x.strip() for x in impls_s.split(",") if x.strip()]
chunks = [x.strip() for x in chunks_s.split(",") if x.strip()]
ladder = [int(x) for x in ladder_s.split(",") if x.strip()]
py_exe = sys.executable
cell_script = str(Path("chunk_sweep_cell.py").resolve())

tasks = []
# Each subject forms a rotation round so impl <-> CCD rotates across subjects & chunks.
for s_idx, subj in enumerate(subjects):
    for c_idx, ch in enumerate(chunks):
        for impl_idx, impl in enumerate(impls):
            tasks.append({
                "task_id": f"sub{subj:02d}_{impl}_c{ch}_i250",
                "impl": impl,
                "impl_idx": impl_idx + c_idx,
                "round_idx": s_idx,
                "cmd": [
                    py_exe, cell_script,
                    "--dataset", "ds004505", "--subject", str(subj),
                    "--input-level", level, "--n-components", "64",
                    "--device", "cpu", "--max-iter", "250",
                    "--impls", impl, "--chunks", ch, "--ladder-iters", "",
                    "--out-root", out_root, "--skip-existing", "--no-manifest",
                ],
            })
    for l_idx, it in enumerate(sorted(ladder, reverse=True)):
        for impl_idx, impl in enumerate(impls):
            tasks.append({
                "task_id": f"sub{subj:02d}_{impl}_c65536_i{it}",
                "impl": impl,
                "impl_idx": impl_idx + len(chunks) + l_idx,
                "round_idx": s_idx,
                "cmd": [
                    py_exe, cell_script,
                    "--dataset", "ds004505", "--subject", str(subj),
                    "--input-level", level, "--n-components", "64",
                    "--device", "cpu", "--max-iter", str(it),
                    "--impls", impl, "--chunks", "65536", "--ladder-iters", "",
                    "--out-root", out_root, "--skip-existing", "--no-manifest",
                ],
            })

Path(manifest_out).write_text(json.dumps(tasks, indent=2), encoding="utf-8")
print(f"[submit_chunk_sweep_cpu] generated {len(tasks)} packed CPU sweep tasks -> {manifest_out}")
PYGEN

python "$SLURM_SUBMIT_DIR/../packed_node_runner.py" \
    --mode cpu \
    --threads "$AMICA_THREADS" \
    --manifest "$MANIFEST_JSON" \
    --out-manifest "${SWEEP_RESULTS_DIR}/cpu/batch_manifest_node${SLURM_ARRAY_TASK_ID:-0}_${SLURM_JOB_ID:-local}.json" \
    --log-dir "${SWEEP_RESULTS_DIR}/cpu/slot_logs_node${SLURM_ARRAY_TASK_ID:-0}" \
    --tmp-root "$TMP_WORK" \
    --fill-idle-slots

echo "=== DONE CPU sweep node shard ${SLURM_ARRAY_TASK_ID:-0}. Cells under $SWEEP_RESULTS_DIR/cpu/ ==="
