#!/bin/bash
# Whole-node packed peak host RSS across 6 paired ds004505 recordings on fir,
# jamica full-batch vs blocked JAX vs NumPy backend (18 runs packed onto 1 exclusive node).
#
# Runs ONLY the three jamica arms (amica_python_jax, amica_python_jax_chunked,
# amica_python_numpy) for 60 iterations with AMICA_DISABLE_EARLYSTOP=1 (R1-10)
# on full recordings (no crop) with package-default chunk_size="auto" for blocked/NumPy.
# Does NOT require competitor or pAMICA venvs (R1-22).
#
# Whole-node packing: all 18 runs (6 subjects x 3 arms) execute simultaneously
# on dedicated CCDs (0..17 at T=8, or half-CCDs at T=4) with --fill-idle-slots
# keeping the full node under constant load (~10-15 min wall -> ~0.25 node-h / 48 core-h).
#
#SBATCH --job-name=amica_mem_recheck
#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --exclude=fc30620
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=01:30:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
set -o pipefail

cd "$SLURM_SUBMIT_DIR"
source fir_env.sh || exit 1

REPO_ROOT="${REPO_ROOT:-$(cd "$SLURM_SUBMIT_DIR/../.." && pwd)}"
export AMICA_PYTHON_VENV="${AMICA_PYTHON_VENV:-${AMICA_BENCH_VENV:-$REPO_ROOT/.venv_fir_cuda129_0820572}/bin/python}"
[ -x "$AMICA_PYTHON_VENV" ] || { echo "FATAL: no interpreter at $AMICA_PYTHON_VENV" >&2; exit 1; }
source "$SLURM_SUBMIT_DIR/assert_jamica.sh" || exit 1

export AMICA_THREADS="${AMICA_THREADS:-8}"
export AMICA_DISABLE_EARLYSTOP="${AMICA_DISABLE_EARLYSTOP:-1}"
export GNU_TIME_BIN="${GNU_TIME_BIN:-/usr/bin/time}"

export AMICA_COMPARATOR_RESULTS="${AMICA_MEM_RESULTS:-${AMICA_RESULTS_DIR:-/scratch/$USER/amica_mem}}/mem_recheck"
mkdir -p "$AMICA_COMPARATOR_RESULTS"

for SUBJ in 1 2 3 4 5 6; do
    srun --nodes=1 --ntasks=1 --cpu-bind=cores python ../comparator/implementation_perf.py \
        --dataset ds004505 --subject "$SUBJ" --input-level "${AMICA_INPUT_LEVEL:-bids}" \
        --n-components 64 --max-iter 60 --out-tag "mem_recheck/sub-0${SUBJ}" --prepare-only
done

TMP_WORK="${SLURM_TMPDIR:-/tmp}/mem_recheck_${SLURM_JOB_ID:-$$}"
mkdir -p "$TMP_WORK"
MANIFEST_JSON="${TMP_WORK}/tasks_mem_recheck.json"

python - "$MANIFEST_JSON" "$AMICA_COMPARATOR_RESULTS" "${AMICA_INPUT_LEVEL:-bids}" <<'PYGEN'
import json, sys
from pathlib import Path

manifest_out, res_root, level = sys.argv[1:4]
py_exe = sys.executable
script = str((Path("..") / "comparator" / "implementation_perf.py").resolve())
arms = ["amica_python_jax", "amica_python_jax_chunked", "amica_python_numpy"]
other_skip = [
    "pyamica_torch", "scott_huberty_torch",
    "scott_huberty_torch_daarem", "pamica_torch",
]

tasks = []
for s_idx, subj in enumerate(range(1, 7)):
    npz = f"{res_root}/mem_recheck/sub-0{subj}/input_sub-0{subj}.npz"
    for a_idx, arm in enumerate(arms):
        skip = other_skip + [x for x in arms if x != arm]
        tasks.append({
            "task_id": f"sub0{subj}_{arm}",
            "impl": arm,
            "impl_idx": s_idx * len(arms) + a_idx,
            "round_idx": 0,
            "cmd": [
                py_exe, script,
                "--dataset", "ds004505", "--subject", str(subj),
                "--input-level", level, "--n-components", "64", "--max-iter", "60",
                "--cached-input", npz, "--no-summary",
                "--amica-device", "cpu", "--competitor-device", "cpu",
                "--amica-chunk-size", "auto",
                "--out-tag", f"mem_recheck/sub-0{subj}",
                "--skip", *skip,
            ],
        })

Path(manifest_out).write_text(json.dumps(tasks, indent=2), encoding="utf-8")
print(f"[submit_mem_recheck] generated {len(tasks)} packed CPU tasks -> {manifest_out}")
PYGEN

python "$SLURM_SUBMIT_DIR/packed_node_runner.py" \
    --mode cpu \
    --threads "$AMICA_THREADS" \
    --manifest "$MANIFEST_JSON" \
    --out-manifest "${AMICA_COMPARATOR_RESULTS}/batch_manifest_mem_recheck_${SLURM_JOB_ID:-local}.json" \
    --log-dir "${AMICA_COMPARATOR_RESULTS}/slot_logs" \
    --tmp-root "$TMP_WORK" \
    --fill-idle-slots

# Review A / Decision 2: compute per-pair |dLL|, ||dW||_F/||W||_F, and worst Hungarian row |r|.
python "$SLURM_SUBMIT_DIR/../comparator/audit_mem_pairs.py" \
    --root "${AMICA_COMPARATOR_RESULTS}/mem_recheck" \
    --out "${AMICA_COMPARATOR_RESULTS}/mem_recheck_pair_parity.json"

echo "=== DONE packed memory re-check + paired parity audit. Results under $AMICA_COMPARATOR_RESULTS/ ==="
