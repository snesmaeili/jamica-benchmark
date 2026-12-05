#!/bin/bash
# Whole-node CPU interference check at 4 cores / 48 fits per node (alone vs 48/48)
# with untimed warm-up fit per method first and CCD 0 LAST (target slots: 20, 40, 0).
#
# Purpose (validates real-EEG T=4 48/node packing in submit_realeeg_cpu_unified.sh):
#   * Measures alone vs 48/48 full_packed contention across the 4 CPU real-EEG methods:
#     amica_python_jax_chunked, amica_python_numpy, mne_picard, mne_infomax.
#   * Runs ONE untimed lightweight warm-up fit per method (into out_dir/warmup/ with
#     is_warmup=True; 5 iters for AMICA, 10 iters for MNE ICA) before round 0 to
#     eliminate first-fit cold-cache bias observed in 8631569.
#   * Target slots 20 -> 40 -> 0 span both sockets and 3 NUMA domains with CCD 0 last:
#     slot 20 = cores 80-83 (CCD 10, NUMA 3, S0), slot 40 = cores 160-163 (CCD 20,
#     NUMA 6, S1), slot 0 = cores 0-3 (CCD 0, NUMA 0, S0).
#   * Uses process-group teardown (start_new_session + killpg + ESRCH), AMICA_MNE_BG_LOOP=1
#     for MNE ICA background peers, and pre/post stray-runner checks.
#   * Priced: 134.40 exp (~0.70 h) / 384 cap core-h on fir (192 cores, --time=02:00:00).
#
#SBATCH --job-name=amica_interf_4c48
#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --exclude=fc30620
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=192
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
set -o pipefail

cd "$SLURM_SUBMIT_DIR"          # benchmark/cc_benchmark/
REPO_ROOT="${REPO_ROOT:-$(cd "$SLURM_SUBMIT_DIR/../.." && pwd)}"
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"
export AMICA_BENCH_VENV="${AMICA_BENCH_VENV:-$REPO_ROOT/.venv_fir_cuda129_0820572}"
source fir_env.sh || exit 1
export AMICA_PYTHON_VENV="${AMICA_PYTHON_VENV:-$AMICA_BENCH_VENV/bin/python}"
source "$SLURM_SUBMIT_DIR/assert_jamica.sh" || exit 1
module load flexiblas 2>/dev/null || true

export AMICA_THREADS="${AMICA_THREADS:-4}"
export AMICA_DISABLE_EARLYSTOP="${AMICA_DISABLE_EARLYSTOP:-1}"
export GNU_TIME_BIN="${GNU_TIME_BIN:-/usr/bin/time}"
export OMP_NUM_THREADS="${AMICA_THREADS}"
export MKL_NUM_THREADS="${AMICA_THREADS}"
export OPENBLAS_NUM_THREADS="${AMICA_THREADS}"
export BLIS_NUM_THREADS="${AMICA_THREADS}"
export FLEXIBLAS_NUM_THREADS="${AMICA_THREADS}"

echo "=== lscpu ==="
lscpu || true
echo "=== numactl -H ==="
numactl -H || true

OUT_DIR="${AMICA_INTERF_DIR:-${AMICA_MEM_RESULTS:-/scratch/$USER/amica_mem}/interference/cpu_4c48_warmup}"
mkdir -p "$OUT_DIR"
IMPLS="${INTERF_IMPLS:-amica_python_jax_chunked,amica_python_numpy,mne_picard,mne_infomax}"
LOADS="${INTERF_LOADS:-alone,full_packed}"
TARGET_SLOTS="${INTERF_TARGET_SLOTS:-20,40,0}"

echo "=== fir CPU 4-core 48/node interference check (n=${INTERF_REPEATS:-3}, T=$AMICA_THREADS, loads=$LOADS, target_slots=$TARGET_SLOTS [CCD 0 last], warmup=1) ==="
python "$SLURM_SUBMIT_DIR/interference_check.py" \
    --mode cpu \
    --impls "$IMPLS" \
    --loads "$LOADS" \
    --threads "$AMICA_THREADS" \
    --target-slots "$TARGET_SLOTS" \
    --dataset "${AMICA_MEM_DATASET:-ds004505}" \
    --subject "${AMICA_MEM_SUBJECT:-1}" \
    --input-level "${AMICA_INPUT_LEVEL:-bids}" \
    --n-components "${AMICA_MEM_NCOMP:-64}" \
    --max-iter "${INTERF_MAX_ITER:-50}" \
    --mne-max-iter "${INTERF_MNE_MAX_ITER:-5000}" \
    --warmup \
    --warmup-iters "${INTERF_WARMUP_ITERS:-5}" \
    --mne-warmup-iters "${INTERF_MNE_WARMUP_ITERS:-10}" \
    --n-repeats "${INTERF_REPEATS:-3}" \
    --out-dir "$OUT_DIR"

echo "=== DONE. Summary: $OUT_DIR/interference_summary.json ==="
