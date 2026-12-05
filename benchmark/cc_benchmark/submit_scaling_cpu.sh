#!/bin/bash
# ==============================================================================
# STATUS: REMOVED FROM CAMPAIGN (Review A, Decision 33)
# ==============================================================================
# Supplementary Figure S2 is CUT (Main Fig 4C plots submit_mem_recheck.sh).
# Stale reference at scripts/paper/figures/make_main_figures.py:3092 is queued
# for Phase 2 deletion/cleanup. Do NOT submit.
# ==============================================================================
# Tier-2 scaling sweep (CPU): peak host RSS vs n_samples (T) for the full-batch E-step (expected
# ~O(T)) and vs chunk_size at full T (expected bounded ~O(B), confirming the O(B*M*C*K) claim).
# AMICA-JAX on CPU, ds004505 sub-01, 60 iter (past the newt_start=50 Newton allocation).
#SBATCH --job-name=amica_scaling_cpu
#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --time=02:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
set -o pipefail

REPO="$(cd "$SLURM_SUBMIT_DIR/../.." && pwd)"   # submitted from benchmark/cc_benchmark/
cd "$REPO/benchmark/cc_benchmark"
module purge
source "$REPO/benchmark/cc_benchmark/fir_env.sh" || exit 1
export AMICA_RESULTS_DIR="${AMICA_SCALING_DIR:-/scratch/$USER/jamica_v030/scaling}/cpu"
mkdir -p "$AMICA_RESULTS_DIR"

# Re-measure instead of resuming: the runner skips a fit whose output JSON already
# exists, so a re-run for a changed measurement needs SCALING_FORCE=1.
FORCE_OPT=""
[ "${SCALING_FORCE:-0}" = "1" ] && FORCE_OPT="--force"

run() {
  local tag="$1"; shift
  echo "--- $tag : $* ---"
  python run_one_subject.py --dataset ds004505 --subject 1 --input-level bids \
    --backend jax --device cpu --schema-version v3 --n-iter 60 \
    --output-dir "$AMICA_RESULTS_DIR/$tag" "$@" $FORCE_OPT
}

echo "=== RSS vs T (C=64, full-batch / chunk=None) ==="
for D in 60 150 300 600; do run "Tsec-${D}_fullbatch" --n-components 64 --duration-sec "$D" --chunk-size none; done
run "Tfull_fullbatch" --n-components 64 --chunk-size none

echo "=== RSS vs chunk_size (full T, C=64) ==="
for CH in 1024 4096 16384 65536; do run "chunk-${CH}_Tfull" --n-components 64 --chunk-size "$CH"; done
# chunk=None (full-batch) at full T == Tfull_fullbatch above

echo "=== DONE ==="; ls -R "$AMICA_RESULTS_DIR" | head -40
