#!/bin/bash
# ==============================================================================
# STATUS: REMOVED FROM CAMPAIGN (Review A 1.15 — Table S5 deleted)
# ==============================================================================
# Replaced by the 1,000-iteration cross-recording runs in
# submit_iter_curve_extra_cpu.sh. Queued for Phase 2 deletion alongside
# scripts/paper/figures/make_tab_cross_recording.py. Do NOT submit.
# ==============================================================================
# Whole-node packed cross-recording agreement on fir (Supplementary Table S5, CPU).
#
# Runs both replication recordings (ds004504 sub-37 15 PCs; ds004621 sub-01 64 PCs)
# across all 8 CPU implementations incl. amica_python_numpy (16 runs, 100 iters,
# AMICA_DISABLE_EARLYSTOP=1, --agreement-mode shared W_0=I) packed onto 1 exclusive
# fir node (24 CCDs x 8 cores at T=8, or 48 half-CCDs at T=4) with --fill-idle-slots.
#
# R1-03: amica_python_jax is NOT skipped so the unchunked JAX-CPU reference exists
# for make_tab_cross_recording.py. amica_python_numpy runs with package-default
# chunk_size="auto" (recording resolved block_size) and BLAS/OpenMP threads = T.
#
#SBATCH --job-name=jamica_crossrec_cpu
#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --exclude=fc30620
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=01:30:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
set -o pipefail

cd "$SLURM_SUBMIT_DIR"          # benchmark/cc_benchmark/
source fir_env.sh || exit 1

REPO_ROOT="${REPO_ROOT:-$(cd "$SLURM_SUBMIT_DIR/../.." && pwd)}"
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
"$COMPETITORS_VENV" "$SLURM_SUBMIT_DIR/check_env.py" verify --venv competitors $STRICT_FLAG || exit 1
"$PAMICA_VENV"      "$SLURM_SUBMIT_DIR/check_env.py" verify --venv pamica      $STRICT_FLAG || exit 1
source "$SLURM_SUBMIT_DIR/assert_jamica.sh" || exit 1

export AMICA_THREADS="${AMICA_THREADS:-8}"
export AMICA_DISABLE_EARLYSTOP="${AMICA_DISABLE_EARLYSTOP:-1}"
export GNU_TIME_BIN="${GNU_TIME_BIN:-/usr/bin/time}"

INCLUDE_FORTRAN=0
if [ "${CROSSREC_FORTRAN:-1}" = "1" ]; then
    export AMICA17_BIN="${AMICA17_BIN:-$SLURM_SUBMIT_DIR/../../fortran/amica17}"
    AMICA17_SHA_EXPECTED="${AMICA17_SHA_EXPECTED:-$("$AMICA_PYTHON_VENV" "$SLURM_SUBMIT_DIR/check_env.py" fortran-sha)}"
    export AMICA17_SHA_EXPECTED
    if [ -x "${AMICA17_BIN}" ]; then
        _sha=$(sha256sum "$AMICA17_BIN" | awk '{print $1}')
        if [ "$_sha" != "$AMICA17_SHA_EXPECTED" ]; then
            echo "FATAL: $AMICA17_BIN has sha $_sha, expected $AMICA17_SHA_EXPECTED (pins.toml)" >&2
            exit 1
        fi
        echo "Fortran reference binary verified: $AMICA17_BIN (sha ${_sha:0:12})"
        module load openmpi/4.1.5 flexiblas 2>/dev/null || true
        INCLUDE_FORTRAN=1
    else
        echo "FATAL: no Fortran binary at $AMICA17_BIN (build it with fortran/build.sh first)" >&2
        exit 1
    fi
fi

OUT_BASE="${CROSSREC_RESULTS_DIR:-/scratch/$USER/jamica_v030/cross_recording}"
mkdir -p "$OUT_BASE/ds004504" "$OUT_BASE/ds004621"

# Preprocess both recordings once before packed launch.
AMICA_COMPARATOR_RESULTS="$OUT_BASE/ds004504" srun --nodes=1 --ntasks=1 --cpu-bind=cores \
    python ../comparator/implementation_perf.py \
    --dataset ds004504 --subject 37 --input-level bids --n-components 15 --max-iter 100 \
    --out-tag cpu --prepare-only
AMICA_COMPARATOR_RESULTS="$OUT_BASE/ds004621" srun --nodes=1 --ntasks=1 --cpu-bind=cores \
    python ../comparator/implementation_perf.py \
    --dataset ds004621 --subject 1 --input-level bids --n-components 64 --max-iter 100 \
    --out-tag cpu --prepare-only

TMP_WORK="${SLURM_TMPDIR:-/tmp}/crossrec_cpu_${SLURM_JOB_ID:-$$}"
mkdir -p "$TMP_WORK"
MANIFEST_JSON="${TMP_WORK}/tasks_crossrec_cpu.json"

python - "$MANIFEST_JSON" "$OUT_BASE" "$INCLUDE_FORTRAN" <<'PYGEN'
import json, sys
from pathlib import Path

manifest_out, out_base, inc_fort_s = sys.argv[1:4]
inc_fort = int(inc_fort_s) == 1
impls = [
    "amica_python_jax",
    "amica_python_jax_chunked",
    "amica_python_jax_mixed",
    "amica_python_numpy",
    "pamica_torch",
    "scott_huberty_torch",
    "pyamica_torch",
]
if inc_fort:
    impls.append("fortran_amica17")

recs = [
    ("ds004504", 37, 15, f"{out_base}/ds004504/cpu/input_sub-37.npz"),
    ("ds004621", 1,  64, f"{out_base}/ds004621/cpu/input_sub-01.npz"),
]
py_exe = sys.executable
script = str((Path("..") / "comparator" / "implementation_perf.py").resolve())

tasks = []
for r_idx, (ds, subj, ncomp, npz) in enumerate(recs):
    for impl_idx, keep in enumerate(impls):
        # Note R1-03: amica_python_jax is kept as its own task (never omitted from the cohort).
        skip = ["scott_huberty_torch_daarem"] + [
            x for x in impls if x != keep and x not in ("fortran_amica17", "amica_python_jax_mixed")
        ]
        cmd = [
            py_exe, script,
            "--dataset", ds, "--subject", str(subj), "--input-level", "bids",
            "--n-components", str(ncomp), "--max-iter", "100",
            "--cached-input", npz, "--no-summary",
            "--amica-device", "cpu", "--competitor-device", "cpu",
            "--amica-chunk-size", "auto", "--agreement-mode",
            "--out-tag", "cpu",
            "--skip", *skip,
        ]
        if keep == "fortran_amica17":
            cmd.append("--include-fortran")
        if keep == "amica_python_jax_mixed":
            cmd.append("--include-mixed")
        tasks.append({
            "task_id": f"{ds}_{keep}",
            "impl": keep,
            "impl_idx": r_idx * len(impls) + impl_idx,
            "round_idx": 0,
            "env": {"AMICA_COMPARATOR_RESULTS": f"{out_base}/{ds}"},
            "cmd": cmd,
        })

Path(manifest_out).write_text(json.dumps(tasks, indent=2), encoding="utf-8")
print(f"[submit_cross_recording_cpu] generated {len(tasks)} packed CPU tasks -> {manifest_out}")
PYGEN

python "$SLURM_SUBMIT_DIR/packed_node_runner.py" \
    --mode cpu \
    --threads "$AMICA_THREADS" \
    --manifest "$MANIFEST_JSON" \
    --out-manifest "${OUT_BASE}/batch_manifest_crossrec_cpu_${SLURM_JOB_ID:-local}.json" \
    --log-dir "${OUT_BASE}/slot_logs_cpu" \
    --tmp-root "$TMP_WORK" \
    --fill-idle-slots

python "$SLURM_SUBMIT_DIR/../comparator/audit_mixed_vs_f64.py" \
    --mode comparator \
    --root "$OUT_BASE"

echo "=== DONE packed cross-recording CPU agreement. Results under $OUT_BASE/ ==="
