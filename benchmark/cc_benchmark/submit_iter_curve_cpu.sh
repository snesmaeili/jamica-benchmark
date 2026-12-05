#!/bin/bash
# Whole-node CPU iteration-curve campaign on fir (8 fits/node, 1 per NUMA domain,
# plus Fortran AMICA 1.7 run sequentially ALONE on the node, plus untimed warm-up).
#
# Execution discipline (post-8631569 NUMA-8 validation):
#   * --nodes=1 --ntasks=1 --cpus-per-task=192 --exclusive --mem=0 on fir EPYC 9655
#     (192 physical cores = 24 CCDs x 8 cores, 8 NUMA domains x 3 CCDs).
#   * Phase 1 (Python AMICA + MNE ICA, 11 impls): packed 8 fits/node (1 CCD per NUMA
#     domain via --threads 8 --ccd-stride 3 -> cores 0-7, 24-31, ..., 168-175 across
#     NUMA 0..7; 8631569 confirmed 1.013-1.022x vs alone across Python impls).
#     Runs ONE untimed warm-up fit per implementation (--warmup-manifest, 5 iters AMICA /
#     10 iters MNE, stored under warmup/ with is_warmup=True) before timed runs.
#   * Phase 2 (Fortran AMICA 1.7 ALONE, < 600 core-h rule): total Fortran alone cost
#     across all 3 recordings is ~248 core-h (< 600 core-h threshold), so every
#     fortran_amica17 fit runs sequentially ALONE on CCD 0 (cores 0-7, T=8, zero peers)
#     after 1 untimed 5-iter warm-up fit, eliminating the 1.084x 8/node slowdown.
#   * AMICA_DISABLE_EARLYSTOP=1 (Decision 7 / R1-10) forces exact iteration caps;
#     iter100 supplies the canonical CPU memory table (retiring submit_mem_compare.sh).
#   * Expected wall ~3.53 h (worst-case ~4.44 h <= 55.5% of 08:00:00 cap, <= 70% rule).
#
# NOTE: Campaign runs ONLY after jamica-benchmark repins to frozen jamica 0820572.
#
#SBATCH --job-name=amica_iter_curve_cpu
#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --exclude=fc30620
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=192
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=08:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
set -o pipefail

cd "$SLURM_SUBMIT_DIR"          # benchmark/cc_benchmark/
source fir_env.sh || exit 1

REPO_ROOT="${REPO_ROOT:-$(cd "$SLURM_SUBMIT_DIR/../.." && pwd)}"
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"
export AMICA_PYTHON_VENV="${AMICA_PYTHON_VENV:-${AMICA_BENCH_VENV:-$REPO_ROOT/.venv_fir_cuda129_0820572}/bin/python}"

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
export AMICA_TIMING_VALID=1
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

echo "=== CPU iteration curve on $(hostname) (Phase 1: 8/node 1-per-NUMA T=$AMICA_THREADS; Phase 2: Fortran ALONE T=$AMICA_THREADS; warmup=1) ==="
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
WARMUP_MANIFEST_JSON="${TMP_WORK}/warmup_itercurve_cpu.json"
python - "$MANIFEST_JSON" "$WARMUP_MANIFEST_JSON" "$CACHED_NPZ" "$DS" "$SUBJ" "${AMICA_INPUT_LEVEL:-bids}" "$NCOMP" "$CHUNK" "$SEEDS" "$ITERS" "$AMICA_ITER_TAG" <<'PYGEN'
import json, sys
from pathlib import Path

manifest_out, warmup_out, cached_npz, ds, subj, level, ncomp, chunk, seeds_s, iters_s, iter_tag = sys.argv[1:12]
# Phase 1 (8/node, 1 CCD per NUMA domain): all Python AMICA & MNE ICA implementations.
# Fortran AMICA 1.7 runs in Phase 2 sequentially ALONE on the node (zero peer contention).
python_amica_impls = [
    "amica_python_jax",
    "amica_python_jax_chunked",
    "amica_python_jax_mixed",
    "amica_python_numpy",
    "amica_python_numpy_mixed",
    "pamica_torch",
    "scott_huberty_torch",
    "pyamica_torch",
]
mne_ica_impls = ["mne_picard", "mne_infomax", "mne_fastica"]
seeds = [int(s) for s in seeds_s.split(",") if s.strip()]
iters = [int(x) for x in iters_s.split() if x.strip()]
py_exe = sys.executable
script = str((Path("..") / "comparator" / "implementation_perf.py").resolve())

def _build_amica_cmd(keep: str, max_iter: int, seed: int, out_tag: str) -> list[str]:
    skip = ["scott_huberty_torch_daarem"] + [
        x for x in python_amica_impls if x != keep and x not in ("amica_python_jax_mixed", "amica_python_numpy_mixed")
    ]
    cmd = [
        py_exe, script,
        "--dataset", ds,
        "--subject", str(subj),
        "--input-level", level,
        "--n-components", str(ncomp),
        "--max-iter", str(max_iter),
        "--seeds", str(seed),
        "--cached-input", cached_npz,
        "--no-summary",
        "--amica-device", "cpu",
        "--competitor-device", "cpu",
        "--amica-chunk-size", chunk,
        "--out-tag", out_tag,
        "--skip", *skip,
    ]
    if keep == "amica_python_jax_mixed":
        cmd.append("--include-mixed")
    if keep == "amica_python_numpy_mixed":
        cmd.append("--include-numpy-mixed")
    return cmd

def _build_mne_cmd(keep: str, max_iter: int, seed: int, out_tag: str) -> list[str]:
    skip_mne = ["scott_huberty_torch_daarem", "amica_python_jax", "amica_python_jax_chunked", "amica_python_numpy", "pamica_torch", "scott_huberty_torch", "pyamica_torch"] + [x for x in mne_ica_impls if x != keep]
    return [
        py_exe, script,
        "--dataset", ds,
        "--subject", str(subj),
        "--input-level", level,
        "--n-components", str(ncomp),
        "--max-iter", str(max_iter),
        "--seeds", str(seed),
        "--cached-input", cached_npz,
        "--no-summary",
        "--amica-device", "cpu",
        "--competitor-device", "cpu",
        "--include-mne-ica",
        "--out-tag", out_tag,
        "--skip", *skip_mne,
    ]

# Untimed lightweight warm-up: ONE fit per implementation (5 iters AMICA / 10 iters MNE) into warmup/.
warmup_tasks = []
for impl_idx, keep in enumerate(python_amica_impls):
    warmup_tasks.append({
        "task_id": f"warmup_{keep}",
        "impl": keep,
        "impl_idx": impl_idx,
        "round_idx": 0,
        "is_warmup": True,
        "env": {"AMICA_IS_WARMUP": "1"},
        "cmd": _build_amica_cmd(keep, 5, 999, f"{iter_tag}/warmup"),
    })
for m_idx, keep in enumerate(mne_ica_impls):
    warmup_tasks.append({
        "task_id": f"warmup_{keep}",
        "impl": keep,
        "impl_idx": len(python_amica_impls) + m_idx,
        "round_idx": 0,
        "is_warmup": True,
        "env": {"AMICA_IS_WARMUP": "1"},
        "cmd": _build_mne_cmd(keep, 10, 999, f"{iter_tag}/warmup"),
    })

# Timed tasks: slowest iteration budgets first (LPT pool packing across 8 NUMA-isolated slots).
tasks = []
for it in sorted(iters, reverse=True):
    for r_idx, seed in enumerate(seeds):
        for impl_idx, keep in enumerate(python_amica_impls):
            tasks.append({
                "task_id": f"{keep}_iter{it}_seed{seed}",
                "impl": keep,
                "impl_idx": impl_idx,
                "round_idx": r_idx,
                "max_iter": it,
                "seed": seed,
                "cmd": _build_amica_cmd(keep, it, seed, f"{iter_tag}/iter{it}"),
            })
for r_idx, seed in enumerate(seeds):
    for m_idx, keep in enumerate(mne_ica_impls):
        tasks.append({
            "task_id": f"{keep}_conv_seed{seed}",
            "impl": keep,
            "impl_idx": len(python_amica_impls) + m_idx,
            "round_idx": r_idx,
            "max_iter": 5000,
            "seed": seed,
            "cmd": _build_mne_cmd(keep, 5000, seed, f"{iter_tag}/mne_ica"),
        })

Path(warmup_out).write_text(json.dumps(warmup_tasks, indent=2), encoding="utf-8")
Path(manifest_out).write_text(json.dumps(tasks, indent=2), encoding="utf-8")
print(f"[submit_iter_curve_cpu] generated {len(warmup_tasks)} warmup + {len(tasks)} timed 8/node NUMA-isolated tasks")
PYGEN

# Phase 1: 8 fits/node (1 CCD per NUMA domain via --ccd-stride 3) with untimed warm-up first.
python "$SLURM_SUBMIT_DIR/packed_node_runner.py" \
    --mode cpu \
    --threads "$AMICA_THREADS" \
    --ccd-stride 3 \
    --schedule pool \
    --warmup-manifest "$WARMUP_MANIFEST_JSON" \
    --manifest "$MANIFEST_JSON" \
    --out-manifest "${AMICA_COMPARATOR_RESULTS}/batch_manifest_cpu_${SLURM_JOB_ID:-local}.json" \
    --log-dir "${AMICA_COMPARATOR_RESULTS}/slot_logs" \
    --tmp-root "$TMP_WORK" \
    --fill-idle-slots

# Phase 2: Fortran AMICA 1.7 ALONE on the node (CCD 0 cores 0-7, T=8, zero peers).
echo "=== Phase 2: Fortran AMICA 1.7 sequentially ALONE on CCD 0 (cores 0-7, T=$AMICA_THREADS, warmup=5 iters) ==="
PIN_CCD0=""
command -v numactl >/dev/null 2>&1 && PIN_CCD0="numactl --physcpubind=0-7 --localalloc"
skip_for_fortran=(amica_python_jax amica_python_jax_chunked amica_python_numpy pamica_torch scott_huberty_torch scott_huberty_torch_daarem pyamica_torch)

# Untimed 5-iter Fortran warm-up fit into warmup/ (is_warmup=True).
AMICA_IS_WARMUP=1 $PIN_CCD0 python ../comparator/implementation_perf.py \
    --dataset "$DS" --subject "$SUBJ" --input-level "${AMICA_INPUT_LEVEL:-bids}" \
    --n-components "$NCOMP" --max-iter 5 --seeds 999 \
    --cached-input "$CACHED_NPZ" --no-summary \
    --amica-device cpu --competitor-device cpu \
    --include-fortran --out-tag "${AMICA_ITER_TAG}/warmup" \
    --skip "${skip_for_fortran[@]}"

IFS=',' read -ra _SEED_ARR <<< "$SEEDS"
for IT in $ITERS; do
    for S in "${_SEED_ARR[@]}"; do
        S_TRIM="${S// /}"
        [ -z "$S_TRIM" ] && continue
        echo "  [fortran-alone] iter=$IT seed=$S_TRIM (cores 0-7, T=$AMICA_THREADS)"
        AMICA_IS_WARMUP=0 $PIN_CCD0 python ../comparator/implementation_perf.py \
            --dataset "$DS" --subject "$SUBJ" --input-level "${AMICA_INPUT_LEVEL:-bids}" \
            --n-components "$NCOMP" --max-iter "$IT" --seeds "$S_TRIM" \
            --cached-input "$CACHED_NPZ" --no-summary \
            --amica-device cpu --competitor-device cpu \
            --include-fortran --out-tag "${AMICA_ITER_TAG}/iter${IT}" \
            --skip "${skip_for_fortran[@]}"
    done
done

python "$SLURM_SUBMIT_DIR/../comparator/audit_mixed_vs_f64.py" \
    --mode comparator \
    --root "${AMICA_COMPARATOR_RESULTS}/${AMICA_ITER_TAG}"

echo "=== DONE CPU iter curve (Phase 1: 8/node NUMA-isolated; Phase 2: Fortran ALONE; T=$AMICA_THREADS). Results under $AMICA_COMPARATOR_RESULTS/ ==="
