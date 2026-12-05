#!/bin/bash
#SBATCH --job-name=amica_smoke_mne
#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --exclude=fc30620
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
set -euo pipefail

# Smoke test: MNE sample dataset, NumPy CPU, 50 iterations
# Purpose: validate the full pipeline works before scaling up.

cd "$SLURM_SUBMIT_DIR"

source fir_env.sh || exit 1
# Keep the smoke result out of the campaign result root: its file name
# (benchmark_sub-01_hp1.0hz_numpy_cpu.json) does not carry the dataset and would
# otherwise sit next to the ds004505 sub-01 results the aggregator globs.
export AMICA_RESULTS_DIR="$AMICA_RESULTS_DIR/smoke_cpu"
mkdir -p "$AMICA_RESULTS_DIR"
SMOKE_DATASET="${AMICA_SMOKE_DATASET:-mne}"
SMOKE_SUBJECT="${AMICA_SMOKE_SUBJECT:-1}"
SMOKE_N_ITER="${AMICA_SMOKE_N_ITER:-50}"
SMOKE_EXTRA_ARGS=()
[ -n "${AMICA_SMOKE_DURATION_SEC:-}" ] && SMOKE_EXTRA_ARGS+=(--duration-sec "$AMICA_SMOKE_DURATION_SEC")
[ -n "${AMICA_SMOKE_N_COMPONENTS:-}" ] && SMOKE_EXTRA_ARGS+=(--n-components "$AMICA_SMOKE_N_COMPONENTS")
python run_one_subject.py --subject "$SMOKE_SUBJECT" --dataset "$SMOKE_DATASET" \
    --backend numpy --device cpu --n-iter "$SMOKE_N_ITER" --schema-version v3 \
    --output-dir "$AMICA_RESULTS_DIR" --force "${SMOKE_EXTRA_ARGS[@]}" || exit 1

# Gate: assert a valid v3 result JSON was written, so `submit_all.sh --dependency=afterok`
# only releases the 25-subject arrays if the pipeline genuinely works.
# The result must also carry the pinned jamica release in its provenance block,
# so the very first artifact of a campaign proves which build produced it.
export AMICA_PINNED_VERSION="$(python check_env.py pin --venv fir --name jamica --field version)"
python - <<'PY'
import glob, json, os
d = os.environ.get("AMICA_RESULTS_DIR", ".")
js = sorted(glob.glob(os.path.join(d, "benchmark_sub-*hp*.json")))
assert js, f"SMOKE FAIL: no benchmark JSON written under {d}"
doc = json.load(open(js[-1]))
assert doc.get("_schema_version") == "3.0", f"SMOKE FAIL: schema {doc.get('_schema_version')!r}"
pkgs = ((doc.get("_run") or {}).get("provenance") or {}).get("packages") or {}
got = (pkgs.get("jamica") or {}).get("version")
want = os.environ.get("AMICA_PINNED_VERSION")
assert got == want, f"SMOKE FAIL: result provenance says jamica {got!r}, pins.toml pins {want!r}"
print("SMOKE OK:", js[-1], "| jamica", got, pkgs.get("jamica", {}).get("file", ""))
PY
