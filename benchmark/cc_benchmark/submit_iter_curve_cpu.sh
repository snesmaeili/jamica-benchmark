#!/bin/bash
# Whole-node packed CPU iteration-curve campaign on fir (24 CCDs x 8 cores, or
# 48 half-CCDs x 4 cores when AMICA_THREADS=4).
#
# Execution discipline:
#   * --nodes=1 --exclusive --mem=0 on fir EPYC 9655 (192 physical cores = 24 CCDs
#     of 8 cores, e.g. cores 8k..8k+7; T=4 packs onto half-CCDs 4k..4k+3).
#   * All 84 runs (7 impls incl. amica_python_numpy, excl. DAAREM x 4 iter caps
#     {100, 400, 700, 1000} x 3 rounds/seeds {0,1,2}) pack onto 1 whole node with
#     implementation <-> CCD slot rotation across rounds (--fill-idle-slots keeps all
#     24 CCDs loaded for uniform thermal/memory-bandwidth envelope).
#   * amica_python_numpy runs on full recordings with package-default chunk_size="auto"
#     (recording resolved block_size) and full BLAS/OpenMP thread propagation = T.
#   * AMICA_DISABLE_EARLYSTOP=1 (Decision 7 / R1-10) forces exact iteration caps;
#     iter100 supplies the canonical CPU memory table (retiring submit_mem_compare.sh).
#
# NOTE: Campaign runs ONLY after jamica-benchmark repins to frozen jamica ac8bbc3.
#
#SBATCH --job-name=amica_iter_curve_cpu
#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --exclude=fc30620
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=06:00:00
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

# Fortran AMICA 1.7 reference binary (verified against pins.toml SHA-256).
export AMICA17_BIN="${AMICA17_BIN:-$SLURM_SUBMIT_DIR/../../fortran/amica17}"
AMICA17_SHA_EXPECTED="${AMICA17_SHA_EXPECTED:-$("$AMICA_PYTHON_VENV" "$SLURM_SUBMIT_DIR/check_env.py" fortran-sha)}"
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

export MNE_DATASETS_SAMPLE_PATH="${MNE_DATASETS_SAMPLE_PATH:-$HOME/mne_data}"
export AMICA_ITER_TAG="${AMICA_ITER_TAG:-itercurve_cpu}"
export AMICA_COMPARATOR_RESULTS="${AMICA_MEM_RESULTS:-${AMICA_RESULTS_DIR:-/scratch/$USER/amica_mem}}/itercurve/${AMICA_ITER_TAG}"
mkdir -p "$AMICA_COMPARATOR_RESULTS"

DS="${AMICA_MEM_DATASET:-ds004505}"
SUBJ="${AMICA_MEM_SUBJECT:-1}"
NCOMP="${AMICA_MEM_NCOMP:-64}"
CHUNK="${AMICA_MEM_CHUNK:-auto}"
SEEDS="${AMICA_SEEDS:-0,1,2}"
ITERS="${AMICA_ITERS:-100 400 700 1000}"

TMP_WORK="${SLURM_TMPDIR:-/tmp}/itercurve_cpu_${SLURM_JOB_ID:-$$}"
mkdir -p "$TMP_WORK"
PREP_TAG="_prep_input"

echo "=== Whole-node packed CPU iteration curve on $(hostname) (T=$AMICA_THREADS, seeds=$SEEDS, iters=$ITERS) ==="
# Preprocess shared input ONCE into AMICA_COMPARATOR_RESULTS/_prep_input/ (pinned to CCD 0).
srun --nodes=1 --ntasks=1 --cpu-bind=cores python ../comparator/implementation_perf.py \
    --dataset "$DS" --subject "$SUBJ" --input-level "${AMICA_INPUT_LEVEL:-bids}" \
    --n-components "$NCOMP" --max-iter 100 --seeds "${SEEDS%%,*}" \
    --out-tag "$PREP_TAG" --prepare-only

SUBJ_TAG=$(printf "sub-%02d" "$SUBJ")
[ "$DS" = "mne_sample" ] && SUBJ_TAG="mne_sample"
CACHED_NPZ="${AMICA_COMPARATOR_RESULTS}/${PREP_TAG}/input_${SUBJ_TAG}.npz"
[ -f "$CACHED_NPZ" ] || { echo "FATAL: missing preprocessed input $CACHED_NPZ" >&2; exit 1; }

MANIFEST_JSON="${TMP_WORK}/tasks_itercurve_cpu.json"
python - "$MANIFEST_JSON" "$CACHED_NPZ" "$DS" "$SUBJ" "${AMICA_INPUT_LEVEL:-bids}" "$NCOMP" "$CHUNK" "$SEEDS" "$ITERS" "$AMICA_ITER_TAG" <<'PYGEN'
import json, sys
from pathlib import Path

manifest_out, cached_npz, ds, subj, level, ncomp, chunk, seeds_s, iters_s, iter_tag = sys.argv[1:11]
all_impls = [
    "amica_python_jax",
    "amica_python_jax_chunked",
    "amica_python_jax_mixed",
    "amica_python_numpy",
    "amica_python_numpy_mixed",
    "pamica_torch",
    "scott_huberty_torch",
    "pyamica_torch",
    "fortran_amica17",
]
mne_ica_impls = ["mne_picard", "mne_infomax", "mne_fastica"]
seeds = [int(s) for s in seeds_s.split(",") if s.strip()]
iters = [int(x) for x in iters_s.split() if x.strip()]
py_exe = sys.executable
script = str((Path("..") / "comparator" / "implementation_perf.py").resolve())

tasks = []
# Order slowest iteration budgets first within each round so LPT packing keeps all 24 CCDs busy.
for r_idx, seed in enumerate(seeds):
    for it in sorted(iters, reverse=True):
        for impl_idx, keep in enumerate(all_impls):
            skip = ["scott_huberty_torch_daarem"] + [
                x for x in all_impls if x != keep and x not in ("fortran_amica17", "amica_python_jax_mixed", "amica_python_numpy_mixed")
            ]
            cmd = [
                py_exe, script,
                "--dataset", ds,
                "--subject", str(subj),
                "--input-level", level,
                "--n-components", str(ncomp),
                "--max-iter", str(it),
                "--seeds", str(seed),
                "--cached-input", cached_npz,
                "--no-summary",
                "--amica-device", "cpu",
                "--competitor-device", "cpu",
                "--amica-chunk-size", chunk,
                "--out-tag", f"{iter_tag}/iter{it}",
                "--skip", *skip,
            ]
            if keep == "fortran_amica17":
                cmd.append("--include-fortran")
            if keep == "amica_python_jax_mixed":
                cmd.append("--include-mixed")
            if keep == "amica_python_numpy_mixed":
                cmd.append("--include-numpy-mixed")
            tasks.append({
                "task_id": f"{keep}_iter{it}_seed{seed}",
                "impl": keep,
                "impl_idx": impl_idx,
                "round_idx": r_idx,
                "max_iter": it,
                "seed": seed,
                "cmd": cmd,
            })
    # Item 6(a): Picard, extended Infomax, and FastICA at exact real-EEG settings (max_iter=5000,
    # run to convergence) on the exact same cached recording, cores/fit, and node layout.
    for m_idx, keep in enumerate(mne_ica_impls):
        skip_mne = ["scott_huberty_torch_daarem", "amica_python_jax", "amica_python_jax_chunked", "amica_python_numpy", "pamica_torch", "scott_huberty_torch", "pyamica_torch"] + [x for x in mne_ica_impls if x != keep]
        cmd = [
            py_exe, script,
            "--dataset", ds,
            "--subject", str(subj),
            "--input-level", level,
            "--n-components", str(ncomp),
            "--max-iter", "5000",
            "--seeds", str(seed),
            "--cached-input", cached_npz,
            "--no-summary",
            "--amica-device", "cpu",
            "--competitor-device", "cpu",
            "--include-mne-ica",
            "--out-tag", f"{iter_tag}/mne_ica",
            "--skip", *skip_mne,
        ]
        tasks.append({
            "task_id": f"{keep}_conv_seed{seed}",
            "impl": keep,
            "impl_idx": len(all_impls) + m_idx,
            "round_idx": r_idx,
            "max_iter": 5000,
            "seed": seed,
            "cmd": cmd,
        })

Path(manifest_out).write_text(json.dumps(tasks, indent=2), encoding="utf-8")
print(f"[submit_iter_curve_cpu] generated {len(tasks)} packed CPU tasks -> {manifest_out}")
PYGEN

python "$SLURM_SUBMIT_DIR/packed_node_runner.py" \
    --mode cpu \
    --threads "$AMICA_THREADS" \
    --manifest "$MANIFEST_JSON" \
    --out-manifest "${AMICA_COMPARATOR_RESULTS}/batch_manifest_cpu_${SLURM_JOB_ID:-local}.json" \
    --log-dir "${AMICA_COMPARATOR_RESULTS}/slot_logs" \
    --tmp-root "$TMP_WORK" \
    --fill-idle-slots

python "$SLURM_SUBMIT_DIR/../comparator/audit_mixed_vs_f64.py" \
    --mode comparator \
    --root "${AMICA_COMPARATOR_RESULTS}/${AMICA_ITER_TAG}"

echo "=== DONE whole-node packed CPU iter curve (T=$AMICA_THREADS). Results under $AMICA_COMPARATOR_RESULTS/ ==="
