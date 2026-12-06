"""Shared runner protocol for the three-implementation perf comparison.

Each runner script:
  - Takes --input (path to .npz with key 'X' = (n_components, n_samples)).
  - Takes --output (path to write the result JSON).
  - Takes --config (JSON string with at minimum: max_iter, n_mix, lrate, seed).
  - Writes a JSON dict with the keys defined in `RESULT_KEYS` below.

Peak-RSS is the process high-water mark: resource.getrusage(RUSAGE_SELF).ru_maxrss
on POSIX (the TRUE peak — captures a transient high that occurred mid-fit, not just
the instantaneous RSS at call time) and psutil peak_wset on Windows. Each runner
records a pre-fit baseline (baseline_rss_gb) right before fit() and reports
delta_rss_gb = peak - baseline (the fit's marginal footprint) next to the absolute
peak. peak_vram_gb is the GPU device peak when on GPU (jax peak_bytes_in_use /
torch max_memory_allocated), else None. All values are GiB (binary, /1024**n) to
match the in-tree benchmark.runner convention.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from importlib import metadata as importlib_metadata
from pathlib import Path

import numpy as np
import psutil

_RUNNERS_DIR = str(Path(__file__).resolve().parent)
if _RUNNERS_DIR not in sys.path:
    sys.path.insert(0, _RUNNERS_DIR)

from _threads import (  # noqa: E402, F401
    BLAS_OMP_ENV_VARS,
    ThreadObserver,
    build_xla_cpu_flags,
    configure_cpu_threads,
    configure_torch_threads,
    resolve_amica_threads,
    start_thread_observer,
    stop_thread_observer,
)

RESULT_KEYS = (
    "implementation", "n_components", "n_samples", "max_iter",
    "fit_time_s", "peak_rss_gb", "baseline_rss_gb", "delta_rss_gb",
    "peak_vram_gb", "nvml_peak_vram_gb", "nvml_post_init_gb",
    "ll_final", "ll_history", "W",
    "device", "dtype", "n_iter",
    "block_size",
    "steady_iter_s", "steady_iter_mean_s", "first_iter_s",
    "pre_first_iter_s", "startup_overhead_s", "iter_timing_source",
    "threads_requested", "threads_observed", "threads_active_est",
    "input_sha256",
    # Written automatically by write_result(); see stack_provenance().
    "provenance",
)

# Distributions whose *identity* (version + VCS commit) we care about — the
# implementations under comparison. Only those actually installed in the runner's
# venv end up in the block, so this one list is safe to probe from every runner.
# (Sina's package is `jamica` from v0.2.0; before the rename it and scott-huberty's
# amica-python both installed under the "amica" dist name. They live in separate
# venvs, so whichever is present is the right one.)
_PROVENANCE_DISTS = ("jamica", "pamica", "pyamica", "amica-python", "amica", "amica_python", "pyAMICA")
_DIST_TO_MODULE = {
    "jamica": "jamica",
    "pamica": "pamica",
    "pyamica": "pyamica",
    "amica-python": "amica",
    "amica": "amica",
}
# Numerical stack: recorded so pamica-vs-pyamica time/memory deltas can be
# decomposed from torch/jax/numpy version deltas (the two venvs carry different
# torch builds). importlib.metadata.version() reports the installed version
# without importing the (heavy) package, so probing jax from the torch venv is
# cheap and simply absent.
_PROVENANCE_STACK = ("torch", "jax", "jaxlib", "numpy", "scipy", "mne")


def _canonical_dist_key(name: str) -> str:
    """PEP 503 normalized name: lowercase, runs of [-_.] collapsed to one '-'.

    So "pyamica", "pyAMICA", "py_amica" and "py.amica" all map to "pyamica" —
    the same rule pip uses to decide two dists are the same project.
    """
    return re.sub(r"[-_.]+", "-", name).lower()


def _dist_vcs(name: str) -> dict:
    """PEP 610 source identity for a dist installed from git: {url, commit}.

    pip records a `git+…` install's origin in the distribution's
    `direct_url.json`: the source `url` (e.g. the github.com/owner/repo link,
    which disambiguates which project a bare import name like `amica` came from)
    and the resolved `vcs_info.commit_id`. A PyPI/wheel install has neither.
    Returns only the keys that are present (empty dict for a non-VCS install).
    """
    try:
        raw = importlib_metadata.distribution(name).read_text("direct_url.json")
        if not raw:
            return {}
        info = json.loads(raw)
        out: dict = {}
        url = info.get("url")
        if url:
            # Strip pip's "git+" scheme prefix so the value reads as the plain
            # repository URL (the resolved rev lives in vcs_info, recorded below).
            out["url"] = url[4:] if url.startswith("git+") else url
        commit = (info.get("vcs_info") or {}).get("commit_id")
        if commit:
            out["commit"] = commit
        return out
    except Exception:
        return {}


def _is_installed_package_path(mod_file: str | Path) -> bool:
    """Return True if raw or resolved ``mod_file`` lies inside site-packages or dist-packages."""
    raw_p = Path(mod_file)
    try:
        res_p = raw_p.resolve()
    except Exception:
        res_p = raw_p
    for p in (raw_p, res_p):
        if any(part in ("site-packages", "dist-packages") for part in p.parts):
            return True
    return False


def _git_checkout_commit(mod_file: str | Path) -> tuple[str | None, bool | None]:
    """Return ``(commit_sha, is_dirty)`` only when ``mod_file`` lives inside a git checkout.

    Never runs git walk-up for paths under ``site-packages`` or
    ``dist-packages``. Otherwise verifies ``rev-parse --show-toplevel``
    contains the resolved module file, and reports ``is_dirty`` from
    ``git -C <toplevel> status --porcelain``.
    """
    import subprocess

    if _is_installed_package_path(mod_file):
        return None, None
    try:
        resolved_mod = Path(mod_file).resolve()
        pkg_dir = resolved_mod.parent
        cp_top = subprocess.run(
            ["git", "-C", str(pkg_dir), "rev-parse", "--show-toplevel"],
            capture_output=True, text=True, timeout=5, check=False,
        )
        if cp_top.returncode != 0 or not cp_top.stdout.strip():
            return None, None
        toplevel = Path(cp_top.stdout.strip()).resolve()
        if not resolved_mod.is_relative_to(toplevel):
            return None, None
        cp_head = subprocess.run(
            ["git", "-C", str(toplevel), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=5, check=False,
        )
        if cp_head.returncode != 0 or not cp_head.stdout.strip():
            return None, None
        commit = cp_head.stdout.strip()
        cp_status = subprocess.run(
            ["git", "-C", str(toplevel), "status", "--porcelain"],
            capture_output=True, text=True, timeout=5, check=False,
        )
        dirty = bool(cp_status.stdout.strip()) if cp_status.returncode == 0 else None
        return commit, dirty
    except Exception:
        return None, None


def _pins_release_commit(dist_names: tuple[str, ...], version: str | None) -> str | None:
    """Resolve upstream commit SHA from ``benchmark/cc_benchmark/pins.toml`` for a pinned PyPI wheel.

    Returns the pinned ``commit`` ONLY when BOTH the normalized distribution name
    AND the installed ``version`` match an exact release entry in ``pins.toml``
    (e.g. ``pyamica==0.3.0 -> a8a4d7e0...``, ``amica-python==0.1.2 -> e15e1588...``).
    Never guesses a commit for unpinned or version-mismatched packages.
    """
    if not version:
        return None
    pins_path = Path(__file__).resolve().parents[2] / "cc_benchmark" / "pins.toml"
    if not pins_path.is_file():
        return None
    try:
        import tomllib
    except ImportError:  # Python < 3.11
        return None
    try:
        data = tomllib.loads(pins_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    wanted = {_canonical_dist_key(n) for n in dist_names if n}
    ver_clean = str(version).strip()
    for venv in data.get("venv", []):
        for pkg in venv.get("packages", []):
            pname = _canonical_dist_key(str(pkg.get("name", "")))
            pver = pkg.get("version")
            pcommit = pkg.get("commit")
            if pname in wanted and pver and pcommit and str(pver).strip() == ver_clean:
                return str(pcommit)
    return None


def package_identity(*dist_names: str, module_name: str | None = None) -> dict[str, object]:
    """Return package version/commit provenance safely.

    Always returns ``{"package_version": str | None, "package_commit": str | None,
    "package_commit_dirty": bool | None}``. When ``AMICA_SRC`` is set for
    ``jamica`` but ``jamica.__file__`` does not resolve inside ``AMICA_SRC``,
    ``AMICA_SRC`` is ignored and ``"amica_src_ignored_reason"`` explains why.

    Probes ``importlib.metadata`` (distribution version + PEP 610
    ``direct_url.json`` VCS commit), optional module ``__version__``, and
    git checkout state ONLY when the module file is outside ``site-packages``/
    ``dist-packages`` and contained within ``git rev-parse --show-toplevel``.
    Never raises if distribution or git metadata is absent.
    """
    version: str | None = None
    commit: str | None = None
    dirty: bool | None = None
    amica_src_ignored_reason: str | None = None

    for dist in dist_names:
        try:
            d = importlib_metadata.distribution(dist)
            if version is None and d.version:
                version = str(d.version)
            vcs = _dist_vcs(dist)
            if commit is None and vcs.get("commit"):
                commit = str(vcs["commit"])
            if version and commit:
                break
        except Exception:
            continue

    mod = sys.modules.get(module_name) if module_name else None
    if version is None and mod is not None:
        v = getattr(mod, "__version__", None)
        if isinstance(v, str) and v.strip():
            version = v.strip()

    mod_file: str | None = None
    if module_name:
        mod_file = getattr(mod, "__file__", None) if mod is not None else None
        if not mod_file:
            try:
                import importlib.util
                spec = importlib.util.find_spec(module_name)
                if spec and spec.origin:
                    mod_file = spec.origin
            except Exception:
                mod_file = None

    # Use AMICA_SRC ONLY if jamica.__file__ actually resolves inside Path(AMICA_SRC).resolve().
    if module_name == "jamica" and os.environ.get("AMICA_SRC"):
        amica_src_raw = os.environ["AMICA_SRC"]
        try:
            amica_src_dir = Path(amica_src_raw).resolve()
        except Exception:
            amica_src_dir = Path(amica_src_raw)
        if not mod_file:
            amica_src_ignored_reason = (
                f"jamica.__file__ is unavailable; cannot verify containment inside AMICA_SRC ({amica_src_dir})"
            )
        else:
            try:
                resolved_mod = Path(mod_file).resolve()
                in_amica_src = resolved_mod.is_relative_to(amica_src_dir)
            except Exception:
                resolved_mod = Path(mod_file)
                in_amica_src = False
            if in_amica_src:
                git_commit, git_dirty = _git_checkout_commit(mod_file)
                if git_commit is not None:
                    commit = git_commit
                    dirty = git_dirty
            else:
                amica_src_ignored_reason = (
                    f"jamica.__file__ ({resolved_mod}) does not resolve inside AMICA_SRC ({amica_src_dir})"
                )

    if commit is None and mod_file:
        git_commit, git_dirty = _git_checkout_commit(mod_file)
        if git_commit is not None:
            commit = git_commit
            dirty = git_dirty

    commit_source: str | None = None
    if commit is None and version:
        pinned_sha = _pins_release_commit(dist_names, version)
        if pinned_sha is not None:
            commit = pinned_sha
            commit_source = "pins.toml"

    out: dict[str, object] = {
        "package_version": version,
        "package_commit": commit,
        "package_commit_dirty": dirty,
    }
    if commit_source is not None:
        out["package_commit_source"] = commit_source
    if amica_src_ignored_reason is not None:
        out["amica_src_ignored_reason"] = amica_src_ignored_reason
    return out


def _apply_amica_src(packages: dict) -> None:
    """If AMICA_SRC is set, the measured `amica` is that source checkout on
    PYTHONPATH — NOT the installed wheel importlib.metadata reports. Override the
    amica entry's commit with the checkout's git HEAD (returncode-gated), mirroring
    amica_python/benchmark/runner.py:_amica_provenance, so a comparator
    amica_python_* result records the build it actually ran. No-op for every other
    runner (no `amica` distribution entry).
    """
    src = os.environ.get("AMICA_SRC")
    if not src:
        return
    key = next((k for k in packages if _canonical_dist_key(k) in ("jamica", "amica")), None)
    if key is None:
        return
    entry = packages[key]
    entry["src"] = src  # record AMICA_SRC was in effect even if git fails
    try:
        import subprocess
        out = subprocess.run(["git", "-C", src, "rev-parse", "HEAD"],
                             capture_output=True, text=True)
        if out.returncode == 0 and out.stdout.strip():
            entry["commit"] = out.stdout.strip()
            entry["commit_source"] = "amica_src"
        else:
            entry["src_git_error"] = (out.stderr or "").strip()[:200] or f"rc={out.returncode}"
    except Exception as exc:
        entry["src_git_error"] = str(exc)[:200]


def _detect_harness_commit() -> str | None:
    """Return full git commit SHA of the jamica-benchmark checkout, or None."""
    try:
        import subprocess
        repo_root = Path(__file__).resolve().parents[3]
        cp = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=10, check=False,
        )
        sha = cp.stdout.strip()
        return sha if cp.returncode == 0 and sha else None
    except Exception:
        return None


def _detect_gpu_slice() -> str | None:
    """Return GPU model / MIG slice string from nvidia-smi + Slurm env, or None."""
    import subprocess
    parts: list[str] = []
    try:
        cp = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10, check=False,
        )
        if cp.returncode == 0:
            lines = [ln.strip() for ln in cp.stdout.splitlines() if ln.strip()]
            if lines:
                parts.append(lines[0])
    except Exception:
        pass
    try:
        cp_l = subprocess.run(
            ["nvidia-smi", "-L"],
            capture_output=True, text=True, timeout=10, check=False,
        )
        if cp_l.returncode == 0:
            mig_lines = [ln.strip() for ln in cp_l.stdout.splitlines() if "MIG" in ln]
            if mig_lines:
                parts.append(mig_lines[0])
    except Exception:
        pass
    if not parts:
        slurm_gpu = (
            os.environ.get("SLURM_JOB_GPUS")
            or os.environ.get("SLURM_GPUS_ON_NODE")
            or os.environ.get("CUDA_VISIBLE_DEVICES")
        )
        if slurm_gpu:
            parts.append(f"env:{slurm_gpu}")
    return " | ".join(parts) if parts else None


def _detect_ptxas_version() -> str | None:
    """Return single-line ``ptxas --version`` summary, or None if unavailable."""
    try:
        import subprocess
        cp = subprocess.run(
            ["ptxas", "--version"],
            capture_output=True, text=True, timeout=10, check=False,
        )
        if cp.returncode != 0:
            return None
        lines = [ln.strip() for ln in (cp.stdout or cp.stderr or "").splitlines() if ln.strip()]
        for ln in lines:
            if "release" in ln.lower() or "v" in ln.lower():
                return ln
        return lines[-1] if lines else None
    except Exception:
        return None


def _detect_cpu_model() -> str | None:
    """Return human-readable CPU model string (Linux /proc/cpuinfo, lscpu, or platform)."""
    try:
        cpuinfo = Path("/proc/cpuinfo")
        if cpuinfo.is_file():
            for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.lower().startswith("model name"):
                    _, _, val = line.partition(":")
                    val = val.strip()
                    if val:
                        return val
    except Exception:
        pass
    try:
        lscpu = shutil.which("lscpu")
        if lscpu:
            cp = subprocess.run([lscpu], capture_output=True, text=True, timeout=5, check=False)
            if cp.returncode == 0:
                for line in cp.stdout.splitlines():
                    if line.lower().startswith("model name:"):
                        val = line.split(":", 1)[1].strip()
                        if val:
                            return val
    except Exception:
        pass
    proc = platform.processor().strip()
    return proc or platform.machine() or None


def detect_flexiblas_backend() -> str | None:
    """Return active FlexiBLAS backend name from ``FLEXIBLAS`` env or ``flexiblas print``."""
    env_val = os.environ.get("FLEXIBLAS", "").strip()
    if env_val:
        return env_val
    flexi_cli = shutil.which("flexiblas")
    if not flexi_cli:
        return None
    try:
        cp = subprocess.run([flexi_cli, "print"], capture_output=True, text=True, timeout=5, check=False)
        if cp.returncode == 0 and cp.stdout:
            m = re.search(r"Active Default:\s*(.+)", cp.stdout)
            if m:
                return m.group(1).strip()
    except Exception:
        pass
    return None


def _detect_slurm_metadata() -> dict[str, str | None]:
    """Capture SLURM job metadata when running inside an allocation."""
    keys = (
        "SLURM_JOB_ID",
        "SLURM_ARRAY_JOB_ID",
        "SLURM_ARRAY_TASK_ID",
        "SLURM_JOB_NODELIST",
        "SLURM_CPUS_PER_TASK",
        "SLURM_JOB_PARTITION",
        "SLURM_CLUSTER_NAME",
    )
    return {k: os.environ.get(k) for k in keys if os.environ.get(k)}


def input_sha256(X: np.ndarray) -> str:
    """Deterministic SHA-256 hex digest of input array shape, dtype, and float64 bytes."""
    arr = np.ascontiguousarray(X, dtype=np.float64)
    h = hashlib.sha256()
    h.update(f"{arr.shape}|{arr.dtype.str}|".encode("ascii"))
    h.update(arr.tobytes(order="C"))
    return h.hexdigest()


def parse_gnu_time_maxrss_gb(stderr_text: str) -> float | None:
    """Parse GNU ``/usr/bin/time -v`` Maximum resident set size (kbytes) -> GiB."""
    m = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", stderr_text or "")
    return float(m.group(1)) / (1024 ** 2) if m else None


def detect_torch_matmul_precision(torch_mod) -> dict[str, object]:
    """Record PyTorch float32 matmul precision & TF32 flags (fair-comparison protocol)."""
    prec: str | None = None
    allow_tf32_matmul: bool | None = None
    allow_tf32_cudnn: bool | None = None
    try:
        if hasattr(torch_mod, "get_float32_matmul_precision"):
            prec = str(torch_mod.get_float32_matmul_precision())
    except Exception:
        prec = None
    try:
        backends = getattr(torch_mod, "backends", None)
        cuda_b = getattr(backends, "cuda", None)
        matmul_b = getattr(cuda_b, "matmul", None)
        if matmul_b is not None and hasattr(matmul_b, "allow_tf32"):
            allow_tf32_matmul = bool(matmul_b.allow_tf32)
        cudnn_b = getattr(backends, "cudnn", None)
        if cudnn_b is not None and hasattr(cudnn_b, "allow_tf32"):
            allow_tf32_cudnn = bool(cudnn_b.allow_tf32)
    except Exception:
        pass
    return {
        "float32_matmul_precision": prec,
        "allow_tf32_matmul": allow_tf32_matmul,
        "allow_tf32_cudnn": allow_tf32_cudnn,
    }


def _module_origin(norm_dist: str) -> str | None:
    """Resolve package ``__file__`` without importing the package."""
    mod_name = _DIST_TO_MODULE.get(norm_dist)
    if not mod_name:
        return None
    try:
        import importlib.util
        spec = importlib.util.find_spec(mod_name)
        if spec and spec.origin:
            return str(Path(spec.origin).resolve())
    except Exception:
        pass
    return None


def stack_provenance(*dist_names: str) -> dict:
    """Self-describing build/env block for a result JSON.

    For each installed distribution in `dist_names` (default: every competitor
    implementation) records its `importlib.metadata.version()`, resolved module
    path, and for git installs the PEP 610 `direct_url.json` commit SHA. Also
    records the Python version, interpreter path, benchmark harness git commit,
    GPU slice, `ptxas --version`, and the numerical-stack versions
    (torch/jax/jaxlib/numpy/scipy/mne) that are installed. Wired into
    write_result() so every runner emits it uniformly and for free.

    Distributions are keyed by their canonical metadata name and de-duplicated:
    importlib.metadata normalizes names (PEP 503), so probing both "pyamica" and
    "pyAMICA" would otherwise report the same installed dist twice.
    """
    names = dist_names or _PROVENANCE_DISTS
    packages: dict = {}
    seen: set = set()
    for name in names:
        # The whole per-name body is guarded: provenance must never be able to
        # crash a result write that would otherwise have succeeded, even on a
        # distribution with malformed/missing metadata.
        try:
            dist = importlib_metadata.distribution(name)
            canonical = (dist.metadata["Name"] or name)
            norm = _canonical_dist_key(canonical)
            if norm in seen:
                continue  # same dist reached via a differently-cased probe name
            seen.add(norm)
            entry: dict = {"version": dist.version}
            entry.update(_dist_vcs(name))  # url + commit, when git-installed
            origin = _module_origin(norm)
            if origin:
                entry["file"] = origin
            packages[canonical] = entry
        except Exception:
            continue  # not installed, or unreadable metadata
    _apply_amica_src(packages)  # measured amica == AMICA_SRC checkout, not the wheel
    stack: dict = {}
    for name in _PROVENANCE_STACK:
        try:
            stack[name] = importlib_metadata.version(name)
        except Exception:
            pass  # not importable in this venv
    block: dict = {
        "python": platform.python_version(),
        "executable": sys.executable,
        "hostname": platform.node() or None,
        "cpu_model": _detect_cpu_model(),
        "slurm": _detect_slurm_metadata(),
        "flexiblas_backend": detect_flexiblas_backend(),
        "harness_commit": _detect_harness_commit(),
        "gpu_slice": _detect_gpu_slice(),
        "ptxas_version": _detect_ptxas_version(),
        "packages": packages,
        "stack": stack,
    }
    # Record when a pin-enforcement opt-out was in effect, so a non-pinned run is
    # distinguishable from a pinned one in the artifact itself (not just the log).
    flags = {k: os.environ[k] for k in ("AMICA_ALLOW_SRC_DRIFT", "AMICA_SKIP_PIN_CHECK")
             if os.environ.get(k)}
    if flags:
        block["env_flags"] = flags
    return block


_LAST_IS_WARMUP: bool = False
_LAST_TIMING_VALID: bool = True
_LAST_TIMING_INVALID_REASON: str | None = None


def resolve_timing_validity(cfg: dict | None = None) -> tuple[bool, str | None]:
    """Resolve ``(timing_valid, timing_invalid_reason)`` from runner config or environment."""
    if isinstance(cfg, dict) and "timing_valid" in cfg:
        valid = bool(cfg["timing_valid"])
        reason = cfg.get("timing_invalid_reason")
        if not valid:
            reason = str(reason).strip() if reason else (
                os.environ.get("AMICA_TIMING_INVALID_REASON", "").strip() or "marked timing_valid=false"
            )
            return False, reason
        return True, None
    raw = os.environ.get("AMICA_TIMING_VALID")
    if raw is not None and raw.strip() != "":
        if raw.strip().lower() in ("0", "false", "no", "off"):
            reason = os.environ.get("AMICA_TIMING_INVALID_REASON", "").strip() or "marked timing_valid=false"
            return False, reason
        return True, None
    return True, None


def is_timing_valid_record(doc: dict | None) -> bool:
    """Return False if a result JSON explicitly marks ``timing_valid=false`` (top-level or nested)."""
    if not isinstance(doc, dict):
        return True
    if "timing_valid" in doc and doc["timing_valid"] is False:
        return False
    for k in ("amica", "picard", "infomax", "fastica"):
        blk = doc.get(k)
        if isinstance(blk, dict) and "timing_valid" in blk and blk["timing_valid"] is False:
            return False
    return True


def is_warmup_artifact(path: Path | str | None = None, doc: dict | None = None) -> bool:
    """Return True if a result file or JSON payload represents an untimed warm-up fit."""
    if isinstance(doc, dict) and bool(doc.get("is_warmup", False)):
        return True
    if path is not None:
        p = Path(path)
        if any(part.lower() in ("warmup", "warmups") for part in p.parts):
            return True
        if p.name.lower().startswith("warmup_"):
            return True
    return False


def parse_runner_args() -> tuple[argparse.Namespace, dict]:
    global _LAST_IS_WARMUP, _LAST_TIMING_VALID, _LAST_TIMING_INVALID_REASON
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help=".npz with key X (n_components, n_samples)")
    parser.add_argument("--output", required=True, help="JSON output path")
    parser.add_argument("--config", required=True, help="JSON-encoded config dict")
    args = parser.parse_args()
    cfg = json.loads(args.config)
    _LAST_IS_WARMUP = bool(cfg.get("is_warmup", False)) or (
        os.environ.get("AMICA_IS_WARMUP", "0").strip() == "1"
    )
    _LAST_TIMING_VALID, _LAST_TIMING_INVALID_REASON = resolve_timing_validity(cfg)
    return args, cfg


def load_data(input_path: str) -> np.ndarray:
    z = np.load(input_path)
    # asarray (not .astype) avoids a needless full copy when X is already float64 —
    # that copy otherwise creates a transient np.load RSS spike that, via the
    # monotonic high-water mark, inflates the pre-fit baseline for every impl.
    X = np.asarray(z["X"], dtype=np.float64)
    return X  # (n_components, n_samples)


def peak_rss_gb() -> float:
    """Process peak resident-set size (high-water mark), in GiB.

    POSIX: resource.getrusage(RUSAGE_SELF).ru_maxrss — the kernel's TRUE
    high-water mark (KiB on Linux, bytes on macOS), so a transient peak that
    occurred mid-fit is captured, unlike the instantaneous psutil rss the old
    code returned on Linux. Windows: psutil peak_wset (also a high-water mark).
    Binary GiB (/1024**n) to match amica_python.benchmark.runner._measure_peak_memory.
    """
    if sys.platform != "win32":
        try:
            import resource
            ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            div = 1024 ** 3 if sys.platform == "darwin" else 1024 ** 2
            return float(ru) / div
        except Exception:
            pass
    info = psutil.Process().memory_info()
    if hasattr(info, "peak_wset"):  # Windows high-water mark (bytes)
        return info.peak_wset / 1024 ** 3
    return info.rss / 1024 ** 3


def baseline_rss_gb() -> float:
    """Pre-fit RSS baseline (GiB) — same high-water source as peak_rss_gb().

    Call right before fit() so the value is the post-import / pre-fit floor that
    runners subtract from peak_rss_gb(). (peak_rss_gb is monotonic, so this is the
    high-water-so-far = interpreter + data + framework import.)
    """
    return peak_rss_gb()


def cgroup_peak_gb() -> "float | None":
    """Best-effort PEAK memory of this job's cgroup (GiB), across the whole process tree.

    ru_maxrss is per-process and folds in the interpreter/import floor; the Slurm job cgroup's
    memory peak is a cleaner "memory this cell needed" figure (still includes any preprocessing in
    the cell, but that's the real footprint). cgroup v2: memory.peak; v1: memory.max_usage_in_bytes.
    Returns None if the cgroup files aren't readable (e.g. off-cluster).
    """
    try:
        rel = ""
        try:
            with open("/proc/self/cgroup") as f:
                # v2 line looks like "0::/slurm/uid_.../job_.../step_.../task_0"
                for line in f:
                    parts = line.strip().split(":")
                    if parts[0] == "0":
                        rel = parts[-1]
                        break
        except Exception:
            pass
        candidates = []
        if rel:
            candidates.append(f"/sys/fs/cgroup{rel}/memory.peak")
        candidates += ["/sys/fs/cgroup/memory.peak",                       # v2 (own cgroup)
                       "/sys/fs/cgroup/memory/memory.max_usage_in_bytes"]  # v1 fallback
        for path in candidates:
            try:
                with open(path) as fh:
                    return int(fh.read().strip()) / 1024 ** 3
            except Exception:
                continue
    except Exception:
        pass
    return None


def compute_iter_timing_breakdown(
    fit_time_s: float | None,
    n_iter: int | None,
    iteration_times: list[float] | None,
    *,
    source: str | None = None,
) -> dict[str, float | str | None]:
    """Separate steady per-iteration time from pre-first-iteration / startup overhead.

    When a package exposes native per-iteration wall timings (``jamica`` via
    ``result.convergence.iteration_times``; ``pyamica`` via ``time_iters=True``
    -> ``model.iter_times_``), compute:
      - ``first_iter_s``: wall time of iteration 0 (includes first-step JIT/warmup
        when compilation happens lazily inside iteration 0).
      - ``steady_iter_s``: median of ``iteration_times[1:]`` (robust steady per-iter
        wall time; falls back to ``iteration_times[0]`` if only 1 iteration ran).
      - ``steady_iter_mean_s``: mean of ``iteration_times[1:]``.
      - ``pre_first_iter_s``: ``max(0.0, fit_time_s - sum(iteration_times))``,
        capturing H2D transfer, pre-loop allocation, eager JIT compile, and post-loop
        sync outside the timed iteration loop.
      - ``startup_overhead_s``: ``max(0.0, fit_time_s - len(iteration_times) * steady_iter_s)``,
        capturing total amortized one-time overhead above steady-state iteration cost.

    For packages that do not expose per-iteration timing hooks (``pamica``,
    ``scott_huberty``, ``neuromechanist``, ``fortran``), every timing field is
    ``None`` and ``iter_timing_source="ols_slope_required"`` so downstream
    aggregators derive steady cost via OLS across the multi-iteration sweep.
    """
    if iteration_times:
        clean = [float(x) for x in iteration_times if x is not None and np.isfinite(float(x))]
        if clean:
            first_iter = float(clean[0])
            steady = clean[1:] if len(clean) > 1 else clean
            steady_med = float(np.median(steady))
            steady_mean = float(np.mean(steady))
            iter_sum = float(np.sum(clean))
            pre_first = (
                max(0.0, float(fit_time_s) - iter_sum)
                if fit_time_s is not None and np.isfinite(float(fit_time_s))
                else None
            )
            startup = (
                max(0.0, float(fit_time_s) - len(clean) * steady_med)
                if fit_time_s is not None and np.isfinite(float(fit_time_s))
                else None
            )
            return {
                "steady_iter_s": steady_med,
                "steady_iter_mean_s": steady_mean,
                "first_iter_s": first_iter,
                "pre_first_iter_s": pre_first,
                "startup_overhead_s": startup,
                "iter_timing_source": source or "package_iteration_times",
            }
    return {
        "steady_iter_s": None,
        "steady_iter_mean_s": None,
        "first_iter_s": None,
        "pre_first_iter_s": None,
        "startup_overhead_s": None,
        "iter_timing_source": "ols_slope_required",
    }


def _resolve_nvml_device_handle(pynvml, gpu_index: int = 0):
    """Map logical ``gpu_index`` through ``CUDA_VISIBLE_DEVICES`` to the physical NVML handle.

    On packed 4-GPU nodes (e.g. TamIA 4x H100 where slot ``g`` sets
    ``CUDA_VISIBLE_DEVICES=g``), NVML ignores ``CUDA_VISIBLE_DEVICES`` and
    indexes physical devices ``0..3``. Resolving through ``CUDA_VISIBLE_DEVICES``
    ensures every slot polls its own assigned physical GPU (supporting integer
    indices as well as ``GPU-...`` / ``MIG-...`` UUIDs).
    """
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if cvd and cvd.lower() not in ("all", "void", "nodevfiles"):
        tokens = [t.strip() for t in cvd.split(",") if t.strip()]
        if tokens:
            idx = min(max(0, int(gpu_index)), len(tokens) - 1)
            tok = tokens[idx]
            if tok.startswith(("GPU-", "MIG-")):
                try:
                    return pynvml.nvmlDeviceGetHandleByUUID(tok)
                except TypeError:
                    return pynvml.nvmlDeviceGetHandleByUUID(tok.encode("ascii"))
            if tok.isdigit():
                return pynvml.nvmlDeviceGetHandleByIndex(int(tok))
    return pynvml.nvmlDeviceGetHandleByIndex(int(gpu_index))


def start_nvml_sampler(enabled: bool, gpu_index: int = 0, interval_s: float = 0.05):
    """Start a background sampler of whole-GPU 'used' VRAM via NVML; return a handle.

    Framework-neutral cross-check: on a DEDICATED GPU (single-GPU allocation or
    packed TamIA 4x H100 slot with ``CUDA_VISIBLE_DEVICES=g``) the whole-GPU used
    peak = our process's total device footprint = allocator tensors
    (peak_bytes_in_use / max_memory_allocated) PLUS the fixed CUDA-context floor
    (cuDNN/cuBLAS, few-hundred-MB) that the per-framework allocator counters omit.
    Polls every 50 ms by default (``interval_s=0.05``).
    Returns None if disabled or pynvml/GPU unavailable (caller treats as no cross-check).
    Pass the handle to stop_nvml_sampler() to read the peak. Requires `pip install
    nvidia-ml-py` in the venv; silently degrades to None otherwise.
    """
    if not enabled:
        return None
    try:
        import threading
        import pynvml
        pynvml.nvmlInit()
        handle_dev = _resolve_nvml_device_handle(pynvml, gpu_index)
        state = {"stop": threading.Event(), "peak": 0.0, "nvml": pynvml, "thread": None}

        def _loop():
            while not state["stop"].is_set():
                try:
                    used = pynvml.nvmlDeviceGetMemoryInfo(handle_dev).used
                    g = float(used) / 1024 ** 3
                    if g > state["peak"]:
                        state["peak"] = g
                except Exception:
                    pass
                state["stop"].wait(interval_s)

        state["thread"] = threading.Thread(target=_loop, daemon=True)
        state["thread"].start()
        return state
    except Exception:
        return None


def stop_nvml_sampler(handle) -> float | None:
    """Stop the sampler and return peak whole-GPU used VRAM in GiB (or None)."""
    if not handle:
        return None
    try:
        handle["stop"].set()
        handle["thread"].join(timeout=1.0)
        handle["nvml"].nvmlShutdown()
        return float(handle["peak"])
    except Exception:
        return None


def nvml_used_gb(enabled: bool, gpu_index: int = 0) -> "float | None":
    """One-shot read of whole-GPU 'used' VRAM (GiB) via NVML.

    Framework-neutral point read, used to bracket the post-init memory FLOOR: call it
    once right after the framework + CUDA context are initialised (a trivial GPU op has
    run) but BEFORE the model/data are allocated. The gap between this floor and the
    sampler's peak is everything the framework's own allocator counter also misses
    (reserved pool, lazily-loaded cuBLAS/cuDNN, compiled executables) plus the live
    tensors. Self-contained init/shutdown so it is safe to call before start_nvml_sampler.
    Returns None if disabled or pynvml/GPU unavailable.
    """
    if not enabled:
        return None
    try:
        import pynvml
        pynvml.nvmlInit()
        try:
            handle_dev = _resolve_nvml_device_handle(pynvml, gpu_index)
            used = pynvml.nvmlDeviceGetMemoryInfo(handle_dev).used
            return float(used) / 1024 ** 3
        finally:
            pynvml.nvmlShutdown()
    except Exception:
        return None


def classify_jamica_stop_reason(
    *,
    n_iter: int | None,
    max_iter: int | None,
    converged: bool | None,
    ll_history=None,
    solver_logs: list[str] | None = None,
    min_dll: float = 1e-9,
    minlrate: float = 1e-8,
    max_incs: int = 2,
) -> str:
    """Classify why a ``jamica`` fit terminated without modifying ``jamica/``.

    Distinguishes:
      - ``"max_iter"``: ran to the configured ``max_iter`` cap without early stop
      - ``"converged_min_dll"``: early convergence with trailing ``dLL < min_dll``
      - ``"converged_minlrate"``: early convergence after learning-rate decay to ``<= minlrate``
      - ``"converged_grad_norm"``: early convergence via small gradient norm
      - ``"converged"``: early convergence without a finer disambiguator
      - ``"non_finite_stop"``: stopped before ``max_iter`` without ``converged=True``
    """
    logs = solver_logs or []
    if any("nan" in m.lower() or "non-finite" in m.lower() or "inf" in m.lower() for m in logs):
        if not converged:
            return "non_finite_stop"

    if converged:
        # Check last logged lrate from jamica.solver ("Iter %4d: LL = ..., lrate = %.2e")
        last_lrate: float | None = None
        for msg in reversed(logs):
            if "lrate =" in msg:
                try:
                    tok = msg.split("lrate =", 1)[1].strip().split()[0].rstrip(",")
                    last_lrate = float(tok)
                    break
                except Exception:
                    pass
        if last_lrate is not None and last_lrate <= max(minlrate * 10.0, 1e-7):
            return "converged_minlrate"
        if ll_history is not None:
            try:
                ll = np.asarray(ll_history, dtype=np.float64).ravel()
                if ll.size >= 2:
                    diffs = np.diff(ll)
                    tail = diffs[-max(1, int(max_incs)):]
                    if np.all(np.isfinite(tail)) and np.all(tail < float(min_dll)):
                        return "converged_min_dll"
                    if np.isfinite(diffs[-1]) and diffs[-1] < 0.0:
                        return "converged_minlrate"
            except Exception:
                pass
        return "converged_grad_norm" if (n_iter is not None and max_iter is not None and int(n_iter) < int(max_iter)) else "converged"

    if n_iter is not None and max_iter is not None and int(n_iter) >= int(max_iter):
        return "max_iter"
    if any("reached max_iter" in m.lower() for m in logs):
        return "max_iter"
    if n_iter is not None and max_iter is not None and int(n_iter) < int(max_iter):
        return "non_finite_stop"
    return "unknown"


class JamicaFitProbe:
    """Context manager recording ``jamica`` E-step path (Triton vs JAX) and solver stop logs.

    Hooks ``jamica.accumulators`` at Python trace/dispatch time only (zero steady-state
    runtime overhead under ``@jax.jit``) and captures ``jamica.solver`` logger records
    without modifying ``jamica/``.
    """

    def __init__(self, *, backend: str = "jax", device: str = "cpu") -> None:
        self.backend = str(backend).lower()
        self.device = str(device).lower()
        self.triton_pallas_called = False
        self.fused_called = False
        self.can_use_pallas_returned: list[bool] = []
        self.solver_logs: list[str] = []
        self._restorers: list = []
        self._log_handler = None
        self._solver_logger = None

    def __enter__(self) -> "JamicaFitProbe":
        import logging

        probe = self

        class _CaptureHandler(logging.Handler):
            def emit(self, record):
                try:
                    probe.solver_logs.append(record.getMessage())
                except Exception:
                    pass

        self._solver_logger = logging.getLogger("jamica.solver")
        self._log_handler = _CaptureHandler(level=logging.INFO)
        self._solver_logger.addHandler(self._log_handler)

        try:
            import jamica.accumulators as acc

            orig_fused = getattr(acc, "fused_component_estep", None)
            if callable(orig_fused):
                def _wrapped_fused(*a, **kw):
                    probe.fused_called = True
                    return orig_fused(*a, **kw)
                acc.fused_component_estep = _wrapped_fused
                self._restorers.append((acc, "fused_component_estep", orig_fused))

            # Hook Pallas/Triton gate & kernel when available on GPU path.
            orig_can_attr = acc.__dict__.get("can_use_pallas_estep")
            orig_pallas_attr = acc.__dict__.get("pallas_fused_component_estep")
            try:
                import jamica._pallas_ggd as pg
                orig_pg_can = getattr(pg, "can_use_pallas_estep", None)
                orig_pg_fn = getattr(pg, "pallas_fused_component_estep", None)
                if callable(orig_pg_can):
                    def _wrapped_can(*a, **kw):
                        ok = bool(orig_pg_can(*a, **kw))
                        probe.can_use_pallas_returned.append(ok)
                        if ok:
                            probe.triton_pallas_called = True
                        return ok
                    pg.can_use_pallas_estep = _wrapped_can
                    self._restorers.append((pg, "can_use_pallas_estep", orig_pg_can))
                    if orig_can_attr is not None:
                        acc.can_use_pallas_estep = _wrapped_can
                        self._restorers.append((acc, "can_use_pallas_estep", orig_can_attr))
                if callable(orig_pg_fn):
                    def _wrapped_pallas(*a, **kw):
                        probe.triton_pallas_called = True
                        return orig_pg_fn(*a, **kw)
                    pg.pallas_fused_component_estep = _wrapped_pallas
                    self._restorers.append((pg, "pallas_fused_component_estep", orig_pg_fn))
                    if orig_pallas_attr is not None:
                        acc.pallas_fused_component_estep = _wrapped_pallas
                        self._restorers.append((acc, "pallas_fused_component_estep", orig_pallas_attr))
            except Exception:
                pass
        except Exception:
            pass
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        for obj, attr, orig in reversed(self._restorers):
            try:
                setattr(obj, attr, orig)
            except Exception:
                pass
        self._restorers.clear()
        if self._solver_logger is not None and self._log_handler is not None:
            try:
                self._solver_logger.removeHandler(self._log_handler)
            except Exception:
                pass

    @property
    def estep_path(self) -> str:
        if self.triton_pallas_called:
            return "triton_pallas"
        if self.fused_called:
            return "numpy_fused" if self.backend == "numpy" else "jax_fused"
        if self.backend == "numpy":
            return "numpy_fused"
        return "jax_fused" if self.device in ("cpu", "gpu") else "unknown"

    @property
    def triton_estep_used(self) -> bool:
        return bool(self.triton_pallas_called)


def write_result(output_path: str, result: dict) -> None:
    # Version-stamp every result at this single choke point so all runners
    # emit a uniform, auditable provenance block, slot/socket metadata,
    # benchmark_commit, is_warmup, and timing_valid tags.
    prov = result.setdefault("provenance", stack_provenance())
    bench_commit = (prov.get("harness_commit") if isinstance(prov, dict) else None) or _detect_harness_commit()
    result.setdefault("benchmark_commit", bench_commit)

    raw_slot = os.environ.get("AMICA_PACKED_SLOT_ID")
    if raw_slot is not None and raw_slot.strip() != "":
        result.setdefault("slot_id", int(raw_slot) if raw_slot.strip().isdigit() else raw_slot.strip())
    raw_cpulist = os.environ.get("AMICA_PACKED_CPU_RANGE")
    if raw_cpulist is not None and raw_cpulist.strip() != "":
        result.setdefault("numactl_cpulist", raw_cpulist.strip())
    raw_sock = os.environ.get("AMICA_PACKED_SOCKET")
    if raw_sock is not None and raw_sock.strip() != "":
        result.setdefault("socket", int(raw_sock) if raw_sock.strip().isdigit() else raw_sock.strip())
    raw_np = os.environ.get("AMICA_PACKED_NUMA_POLICY")
    if raw_np is not None and raw_np.strip() != "":
        result.setdefault("numa_policy", raw_np.strip())
    raw_nn = os.environ.get("AMICA_PACKED_NUMA_NODES")
    if raw_nn is not None and raw_nn.strip() != "":
        result.setdefault("numa_nodes", raw_nn.strip())

    result.setdefault(
        "is_warmup",
        bool(_LAST_IS_WARMUP or os.environ.get("AMICA_IS_WARMUP", "0").strip() == "1"),
    )
    env_tv, env_reason = resolve_timing_validity()
    eff_tv = _LAST_TIMING_VALID if (_LAST_TIMING_VALID is False) else env_tv
    eff_reason = _LAST_TIMING_INVALID_REASON if (_LAST_TIMING_VALID is False) else env_reason
    result.setdefault("timing_valid", bool(eff_tv))
    result.setdefault("timing_invalid_reason", None if result["timing_valid"] else eff_reason)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(result, f, indent=2)
    if "error" in result:
        print(f"[{result.get('implementation', '?')}] ERROR: {result['error']}  -> {output_path}")
        return
    vram = result.get("peak_vram_gb")
    vram_s = f"  vram={vram:.2f}GB" if vram is not None else ""
    ll = result.get("ll_final")
    ll_s = f"ll={ll:.4f}" if isinstance(ll, (int, float)) else "ll=N/A"
    print(f"[{result['implementation']}] {result['fit_time_s']:.2f}s  "
          f"peak={result['peak_rss_gb']:.2f}GB  "
          f"delta={result.get('delta_rss_gb', float('nan')):.2f}GB{vram_s}  "
          f"{ll_s}  -> {output_path}")
