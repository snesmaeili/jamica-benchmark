#!/bin/bash
#SBATCH --job-name=amica17_ds4505_parity
#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --time=01:30:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
set -euo pipefail

# Submit FROM amica_python/benchmark/parity/ (three levels below the repo root).
SUBMIT_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
REPO="$(cd "$SUBMIT_DIR/../../.." && pwd)"
BIN="${AMICA17_BIN:-$REPO/fortran/amica17}"
WORK="${AMICA_PARITY_WORK:-/scratch/$USER/jamica_v030/fortran_parity/ds004505_sub01}"
ENVSH="$REPO/benchmark/cc_benchmark/fir_env.sh"

echo "############ PHASE 0: prep ds004505 sub-01 → PCA-64 (amica-python env) ############"
# Source fir_env.sh FIRST (handles CVMFS profile, set +u around module loads, and pins.toml verify; R3-12).
source "$ENVSH"
export PYTHONPATH="$REPO:${PYTHONPATH:-}"
AMICA17_SHA_EXPECTED="$(python "$REPO/benchmark/cc_benchmark/check_env.py" fortran-sha)"
python -c "import sys, mne, numpy, jamica; print('py', sys.executable, 'mne', mne.__version__, '| jamica', jamica.__version__, jamica.__file__)"
mkdir -p "$WORK"
python -m amica_python.benchmark.parity.run_fortran_parity prep \
    --workdir "$WORK" --dataset ds004505 --subject 1 --k-pca 64 \
    --m 3 --do-newton 1 --max-iter 100 \
    --container-data "$WORK/data" --container-out "$WORK/out"

echo "############ PHASE 1: run archived amica17 (gcc/openmpi env, single-threaded) ############"
set +u
module purge
module load StdEnv/2023 gcc/12.3 openmpi/4.1.5 flexiblas
set -u
export OMP_NUM_THREADS=1
export FLEXIBLAS_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
file "$BIN"
GOT_SHA="$(sha256sum "$BIN" | awk '{print $1}')"
if [ "$GOT_SHA" != "$AMICA17_SHA_EXPECTED" ]; then
    echo "FATAL: $BIN sha256=$GOT_SHA != pins.toml $AMICA17_SHA_EXPECTED" >&2
    exit 1
fi
cd "$WORK"
rm -rf "$WORK/out"
mpirun -np 1 "$BIN" "$WORK/jamica.param"
echo "----- Fortran out.txt (last 3 lines) -----"
tail -3 "$WORK/out/out.txt" || true

echo "############ PHASE 2: amica-python compare (amica-python env) ############"
source "$ENVSH"
export PYTHONPATH="$REPO:${PYTHONPATH:-}"
cd "$WORK"
python -m amica_python.benchmark.parity.run_fortran_parity compare --workdir "$WORK"
cp -f "$WORK/parity.json" "$WORK/parity_ds004505_sub01.json" 2>/dev/null || true
echo "############ DONE ############"
