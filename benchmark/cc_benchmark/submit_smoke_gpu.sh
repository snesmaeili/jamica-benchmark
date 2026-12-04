#!/bin/bash
#SBATCH --job-name=jamica_smoke_gpu
#SBATCH --account=def-kjerbi_gpu
#SBATCH --partition=gpubase_bygpu_b1
# GPU allocation: 3g.40gb MIG slice for quick smoke testing (paper timing jobs use full H100).
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3_3g.40gb:1
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

# GPU smoke gate for the campaign arrays: the shared venv must expose the H100
# to JAX, a short JAX-GPU fit must complete, and the result JSON must carry the
# pinned jamica release in its provenance block. Runs after submit_smoke_mne.sh
# (which builds the venv) and gates the GPU arrays via --dependency=afterok.
set -o pipefail

cd "$SLURM_SUBMIT_DIR"          # benchmark/cc_benchmark/
source fir_env.sh || exit 1     # refuses a CPU-only venv on a GPU job

export AMICA_RESULTS_DIR="${AMICA_RESULTS_DIR:-/scratch/$USER/jamica_v030/validation_v3}/smoke_gpu"
mkdir -p "$AMICA_RESULTS_DIR"
nvidia-smi --query-gpu=name,memory.total,compute_mode --format=csv,noheader || true

python - <<'PY' || { echo "SMOKE FAIL: JAX does not see the GPU" >&2; exit 1; }
import sys
import jax, jamica
devs = jax.devices()
print("jax", jax.__version__, "devices", devs, "| jamica", jamica.__version__, jamica.__file__)
sys.exit(0 if any(getattr(d, "platform", "") in ("gpu", "cuda", "rocm") for d in devs) else 1)
PY

SMOKE_DATASET="${AMICA_SMOKE_DATASET:-mne}"
SMOKE_SUBJECT="${AMICA_SMOKE_SUBJECT:-1}"
SMOKE_N_ITER="${AMICA_SMOKE_N_ITER:-50}"
SMOKE_EXTRA_ARGS=()
[ -n "${AMICA_SMOKE_DURATION_SEC:-}" ] && SMOKE_EXTRA_ARGS+=(--duration-sec "$AMICA_SMOKE_DURATION_SEC")
[ -n "${AMICA_SMOKE_N_COMPONENTS:-}" ] && SMOKE_EXTRA_ARGS+=(--n-components "$AMICA_SMOKE_N_COMPONENTS")
python run_one_subject.py --subject "$SMOKE_SUBJECT" --dataset "$SMOKE_DATASET" \
    --backend jax --device gpu --n-iter "$SMOKE_N_ITER" --schema-version v3 \
    --output-dir "$AMICA_RESULTS_DIR" --force "${SMOKE_EXTRA_ARGS[@]}" || exit 1

export AMICA_PINNED_VERSION="$(python check_env.py pin --venv fir --name jamica --field version)"
python - <<'PY'
import glob, json, os
d = os.environ["AMICA_RESULTS_DIR"]
js = sorted(glob.glob(os.path.join(d, "benchmark_sub-*hp*.json")))
assert js, f"SMOKE FAIL: no benchmark JSON written under {d}"
doc = json.load(open(js[-1]))
assert doc.get("_schema_version") == "3.0", f"SMOKE FAIL: schema {doc.get('_schema_version')!r}"
pkgs = ((doc.get("_run") or {}).get("provenance") or {}).get("packages") or {}
got = (pkgs.get("jamica") or {}).get("version")
want = os.environ["AMICA_PINNED_VERSION"]
assert got == want, f"SMOKE FAIL: result provenance says jamica {got!r}, pins.toml pins {want!r}"
am = doc.get("amica") or {}
print("SMOKE GPU OK:", js[-1], "| jamica", got, "| backend", am.get("backend"), "device", am.get("device"),
      "| duration_s", am.get("duration_s") or am.get("fit_time_s"))
PY
