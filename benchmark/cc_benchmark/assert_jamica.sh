#!/bin/bash
# Assert WHICH jamica build a comparator job measures, and print its full
# provenance (`jamica.__file__`, git commit SHA, package versions/SHAs,
# benchmark repo SHA, GPU slice, and `ptxas --version`) into the job log.
# Sourced (not executed) by submit scripts after fir_env.sh, with
# AMICA_PYTHON_VENV pointing at the interpreter that runs run_amica_python.py.
#
#   AMICA_SRC unset  -> jamica imported from $AMICA_PYTHON_VENV must match the
#                       pin in pins.toml ([[venv]] fir, package jamica) unless
#                       AMICA_ALLOW_SRC_DRIFT=1, with chunk_size="auto".
#   AMICA_SRC set    -> a source checkout on PYTHONPATH is measured instead. Its
#                       HEAD must equal the commit pinned in pins.toml unless
#                       AMICA_ALLOW_SRC_DRIFT=1, and the worktree must be clean.
#
# Runs on the compute node (importing jamica imports jax). Returns non-zero on
# any mismatch; the caller does `source assert_jamica.sh || exit 1`.
_aj_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_aj_repo="$(cd "$_aj_dir/../.." && pwd)"
_aj_py="${AMICA_PYTHON_VENV:?assert_jamica.sh: AMICA_PYTHON_VENV must be set}"
_aj_fail() { echo "assert_jamica: $*" >&2; return 1; }

if [ -z "${AMICA_SRC:-}" ]; then
    _aj_want_ver=$("$_aj_py" "$_aj_dir/check_env.py" pin --venv fir --name jamica --field version) \
        || _aj_fail "pins.toml has no version pin for jamica in venv fir" || return 1
    _aj_want_commit=$("$_aj_py" "$_aj_dir/check_env.py" pin --venv fir --name jamica --field commit) \
        || _aj_fail "pins.toml has no commit pin for jamica in venv fir" || return 1
    if [ "${AMICA_ALLOW_SRC_DRIFT:-0}" != "1" ] && [ "${AMICA_SKIP_PIN_CHECK:-0}" != "1" ]; then
        "$_aj_py" "$_aj_dir/check_env.py" verify --venv fir || return 1
    fi
    AMICA_WANT_VERSION="$_aj_want_ver" AMICA_WANT_COMMIT="$_aj_want_commit" \
    AMICA_ALLOW_SRC_DRIFT="${AMICA_ALLOW_SRC_DRIFT:-0}" "$_aj_py" - <<'PYCHECK' || return 1
import importlib.metadata as im
import json, os, subprocess, sys
import jamica
from jamica import AmicaConfig

want_ver = os.environ["AMICA_WANT_VERSION"]
want_commit = os.environ["AMICA_WANT_COMMIT"]
allow_drift = os.environ.get("AMICA_ALLOW_SRC_DRIFT") == "1"
src = os.path.realpath(jamica.__file__)
prefix = os.path.realpath(sys.prefix)

if jamica.__version__ != want_ver and not allow_drift:
    sys.exit(f"FATAL: jamica {jamica.__version__} imported, pins.toml pins {want_ver}")

direct_url = {}
try:
    raw = im.distribution("jamica").read_text("direct_url.json")
    if raw:
        direct_url = json.loads(raw)
except Exception:
    pass

is_editable = bool((direct_url.get("dir_info") or {}).get("editable"))
if not is_editable and not src.startswith(prefix) and not allow_drift:
    sys.exit(f"FATAL: jamica imported from {src}, outside the venv {prefix} (PYTHONPATH shadowing?)")

got_commit = (direct_url.get("vcs_info") or {}).get("commit_id")
if not got_commit:
    cp = subprocess.run(
        ["git", "-C", os.path.dirname(src), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=False,
    )
    if cp.returncode == 0:
        got_commit = cp.stdout.strip() or None

if AmicaConfig().chunk_size != "auto":
    sys.exit(f"FATAL: chunk_size default is {AmicaConfig().chunk_size!r}, not 'auto'")

print(
    f"jamica OK: version={jamica.__version__} commit={got_commit or 'unknown'} "
    f"file={src} default_chunk_size={AmicaConfig().chunk_size!r}"
)
PYCHECK
    echo "jamica pin OK: ${_aj_want_ver} @ ${_aj_want_commit:0:12} (installed in venv; AMICA_SRC unset)"
else
    # Source checkout: it must be what the runner imports, and it must be the
    # pinned commit unless drift is allowed on purpose.
    AMICA_SRC="$AMICA_SRC" PYTHONPATH="$AMICA_SRC${PYTHONPATH:+:$PYTHONPATH}" "$_aj_py" - <<'PYCHECK' || return 1
import os, sys
import jamica
from jamica import AmicaConfig
src = os.path.realpath(jamica.__file__)
want = os.path.realpath(os.environ["AMICA_SRC"])
if not src.startswith(want):
    sys.exit(f"FATAL: imported jamica from {src}, expected under {want}")
if AmicaConfig().chunk_size != "auto":
    sys.exit("FATAL: this build predates E-step blocking (chunk_size default is not 'auto')")
print(f"jamica OK (source checkout): version={jamica.__version__} file={src} | default chunk_size={AmicaConfig().chunk_size!r}")
PYCHECK
    if [ "${AMICA_ALLOW_SRC_DRIFT:-0}" != "1" ]; then
        _aj_want=$("$_aj_py" "$_aj_dir/check_env.py" pin --venv fir --name jamica) || return 1
        _aj_got=$(git -C "$AMICA_SRC" rev-parse HEAD 2>/dev/null)
        if [ "$_aj_got" != "$_aj_want" ]; then
            _aj_fail "AMICA_SRC HEAD ${_aj_got:-<none>} != pinned jamica ${_aj_want} (set AMICA_ALLOW_SRC_DRIFT=1 to measure a non-pinned checkout on purpose)" || return 1
        fi
        if ! git -C "$AMICA_SRC" diff --quiet HEAD 2>/dev/null; then
            _aj_fail "AMICA_SRC has uncommitted changes (dirty worktree at pinned HEAD; set AMICA_ALLOW_SRC_DRIFT=1 to measure it on purpose)" || return 1
        fi
        echo "jamica pin OK: AMICA_SRC HEAD == ${_aj_want} (clean)"
    fi
    echo "jamica source commit: $(git -C "$AMICA_SRC" rev-parse HEAD 2>/dev/null) $(git -C "$AMICA_SRC" log -1 --format=%s 2>/dev/null)"
fi

# Emit full hardware/toolchain/benchmark provenance into the job log.
echo "=== provenance ==="
echo "  benchmark_repo_commit: $(git -C "$_aj_repo" rev-parse HEAD 2>/dev/null || echo unknown)"
if command -v ptxas >/dev/null 2>&1; then
    echo "  ptxas: $(ptxas --version 2>&1 | tr '\n' ' ' | sed 's/  */ /g')"
else
    echo "  ptxas: unavailable"
fi
if command -v nvidia-smi >/dev/null 2>&1; then
    echo "  gpu_slice: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -1 || echo unavailable)"
    echo "  gpu_list: $(nvidia-smi -L 2>/dev/null | tr '\n' ';' | sed 's/;$//')"
else
    echo "  gpu_slice: none (CPU node)"
fi
unset _aj_dir _aj_repo _aj_py _aj_want_ver _aj_want_commit _aj_want _aj_got
