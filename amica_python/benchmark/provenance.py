"""Shared provenance capture and backend enforcement for JAMICA benchmarks.

Every benchmark runner uses this module to:
1. Configure ``JAMICA_NO_JAX`` / ``JAX_PLATFORMS`` before importing ``jamica``
   and verify that the *actual* runtime backend matches the requested arm
   (raising ``RuntimeError`` on any mismatch so a ``numpy`` arm never silently
   runs JAX and a ``gpu`` arm never silently falls back to CPU).
2. Capture ``solver.effective_chunk_size_`` (both for direct ``Amica.fit``
   calls and via :func:`capture_effective_chunk_size` for ``jamica.fit_ica``).
3. Emit a uniform, JSON-serializable provenance dictionary recording the exact
   ``jamica`` version, git commit, source path, source tree SHA-256 digest,
   JAX version, actual backend, device name, and requested/effective chunk size.
"""
from __future__ import annotations

import contextlib
import hashlib
import importlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

_UNSET = object()


def tree_digest(root: str | Path) -> dict[str, Any]:
    """Return ``{"n_py_files": ..., "sha256": ...}`` over sorted ``**/*.py`` files.

    Mirrors the source-tree digest convention used across performance probes:
    every ``*.py`` file under *root* (excluding ``__pycache__``) is sorted by
    its POSIX relative path and hashed as ``relpath + NUL + raw_bytes + NUL``.
    """
    base = Path(root).resolve()
    py_files = sorted(
        (
            p
            for p in base.rglob("*.py")
            if "__pycache__" not in p.parts and p.is_file()
        ),
        key=lambda p: p.relative_to(base).as_posix(),
    )
    digest = hashlib.sha256()
    for path in py_files:
        rel = path.relative_to(base).as_posix()
        digest.update(rel.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return {
        "n_py_files": len(py_files),
        "sha256": digest.hexdigest(),
    }


def _git_head(path: str | Path) -> str | None:
    """Return the full 40-char git HEAD commit for *path*, or ``None``."""
    target = Path(path).resolve()
    if target.is_file():
        target = target.parent
    try:
        completed = subprocess.run(
            ["git", "-C", str(target), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except Exception:
        return None
    sha = completed.stdout.strip()
    return sha if completed.returncode == 0 and sha else None


def detect_jamica_commit(jamica_file: str | Path | None = None) -> tuple[str, str]:
    """Resolve ``(commit_sha, commit_source)`` for the active ``jamica`` package.

    Resolution order:
    1. ``JAMICA_COMMIT`` environment variable (if non-empty).
    2. Git HEAD of the ``jamica`` package directory ONLY when imported from an
       editable/source checkout (not inside ``site-packages``/``dist-packages``,
       where ``git rev-parse`` would otherwise walk up into an enclosing repo
       such as ``jamica-benchmark`` if the venv lives under the repo root).
    3. PEP 610 ``direct_url.json`` VCS commit on the installed ``jamica`` dist.
    4. Git HEAD of ``AMICA_SRC`` (if set).
    5. ``("unknown", "unknown")``.
    """
    env_commit = os.environ.get("JAMICA_COMMIT", "").strip()
    if env_commit:
        return env_commit, "env"

    in_site_packages = False
    if jamica_file is not None:
        parts = set(Path(jamica_file).resolve().parts)
        in_site_packages = bool(parts & {"site-packages", "dist-packages"})

    if jamica_file is not None and not in_site_packages:
        sha = _git_head(jamica_file)
        if sha:
            return sha, "git"

    try:
        raw = importlib.metadata.distribution("jamica").read_text("direct_url.json")
        if raw:
            info = json.loads(raw)
            sha = (info.get("vcs_info") or {}).get("commit_id")
            if sha:
                return str(sha), "direct_url"
            dir_url = info.get("url", "")
            if dir_url.startswith("file://") and (info.get("dir_info") or {}).get("editable"):
                sha = _git_head(dir_url[7:])
                if sha:
                    return sha, "editable_git"
    except Exception:
        pass

    src = os.environ.get("AMICA_SRC", "").strip()
    if src:
        sha = _git_head(src)
        if sha:
            return sha, "amica_src"

    return "unknown", "unknown"


def _gpu_model_name() -> str | None:
    """Return the first GPU model name reported by ``nvidia-smi``, or ``None``."""
    try:
        completed = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except Exception:
        return None
    if completed.returncode != 0:
        return None
    lines = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    return lines[0] if lines else None


def detect_gpu_slice() -> str | None:
    """Return GPU model / MIG slice string from ``nvidia-smi`` + Slurm env, or ``None``."""
    parts: list[str] = []
    try:
        cp = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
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
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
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


def detect_ptxas_version() -> str | None:
    """Return single-line ``ptxas --version`` summary, or ``None`` if unavailable."""
    try:
        cp = subprocess.run(
            ["ptxas", "--version"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except Exception:
        return None
    if cp.returncode != 0:
        return None
    lines = [ln.strip() for ln in (cp.stdout or cp.stderr or "").splitlines() if ln.strip()]
    for ln in lines:
        if "release" in ln.lower():
            return ln
    for ln in lines:
        if "build" in ln.lower():
            return ln
    return lines[-1] if lines else None


def detect_harness_commit() -> str | None:
    """Return the full git commit SHA of the ``jamica-benchmark`` checkout."""
    repo_root = Path(__file__).resolve().parents[2]
    return _git_head(repo_root)


def detect_cpu_model() -> str | None:
    """Return a human-readable CPU model string (Linux /proc/cpuinfo, macOS sysctl, or platform)."""
    try:
        cpuinfo = Path("/proc/cpuinfo")
        if cpuinfo.exists():
            for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.lower().startswith("model name") and ":" in line:
                    val = line.split(":", 1)[1].strip()
                    if val:
                        return val
    except Exception:
        pass
    if sys.platform == "darwin":
        try:
            cp = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if cp.returncode == 0 and cp.stdout.strip():
                return cp.stdout.strip()
        except Exception:
            pass
    proc = platform.processor() or platform.machine()
    return str(proc).strip() or None


def detect_slurm_metadata() -> dict[str, str | None]:
    """Capture standard Slurm environment variables for run traceability (R1-19)."""
    return {
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_array_job_id": os.environ.get("SLURM_ARRAY_JOB_ID"),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
        "slurm_cpus_per_task": os.environ.get("SLURM_CPUS_PER_TASK"),
        "slurm_job_partition": os.environ.get("SLURM_JOB_PARTITION"),
        "slurm_nodelist": os.environ.get("SLURM_NODELIST"),
    }


def file_sha256(path: str | Path | None, *, chunk_bytes: int = 1024 * 1024) -> str | None:
    """Return the hex SHA-256 digest of *path*, or ``None`` if absent/unreadable."""
    if not path:
        return None
    p = Path(path)
    if not p.is_file():
        return None
    try:
        h = hashlib.sha256()
        with p.open("rb") as fh:
            while True:
                buf = fh.read(chunk_bytes)
                if not buf:
                    break
                h.update(buf)
        return h.hexdigest()
    except Exception:
        return None


def array_sha256(arr: Any) -> str:
    """Return the hex SHA-256 digest of a C-contiguous NumPy array view (R1-19)."""
    import numpy as np

    a = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(str(a.dtype).encode("utf-8"))
    h.update(b":")
    h.update(str(a.shape).encode("utf-8"))
    h.update(b":")
    h.update(a.tobytes())
    return h.hexdigest()


def _normalize_expected_backend(
    requested_backend: str | None = None,
    requested_device: str | None = None,
    *,
    arm: str | None = None,
) -> str:
    """Map caller backend/device or arm shorthand to ``'numpy'``, ``'cpu'``, or ``'gpu'``."""
    if arm is not None:
        key = str(arm).strip().lower().replace("_", "-")
        mapping = {
            "numpy": "numpy",
            "numpy-cpu": "numpy",
            "cpu": "cpu",
            "jax-cpu": "cpu",
            "gpu": "gpu",
            "cuda": "gpu",
            "jax-gpu": "gpu",
            "jax-cuda": "gpu",
        }
        if key not in mapping:
            raise ValueError(f"Unknown backend arm {arm!r}")
        return mapping[key]

    b = (requested_backend or "").strip().lower()
    d = (requested_device or "").strip().lower()
    if b in ("numpy", "numpy_cpu", "numpy-cpu"):
        return "numpy"
    if b in ("jax", "jax_cpu", "jax-cpu", "jax_gpu", "jax-gpu", ""):
        if b in ("jax_gpu", "jax-gpu") or d in ("gpu", "cuda", "rocm"):
            return "gpu"
        if b in ("jax_cpu", "jax-cpu") or d in ("cpu", ""):
            return "cpu"
    if b in ("cpu", "gpu", "cuda", "rocm"):
        return "gpu" if b in ("gpu", "cuda", "rocm") else "cpu"
    raise ValueError(
        f"Unsupported backend/device request: backend={requested_backend!r}, device={requested_device!r}"
    )


def detect_actual_backend() -> tuple[str, str]:
    """Inspect the active ``jamica`` backend and return ``(actual_backend, device)``.

    ``actual_backend`` is one of ``"numpy"``, ``"cpu"``, or ``"gpu"`` (or the
    raw JAX backend name if another accelerator such as TPU is active).
    """
    import jamica.backend as jb

    if not jb.HAS_JAX:
        return "numpy", "cpu"

    try:
        import jax

        raw_backend = str(jax.default_backend()).strip().lower()
        devices = jax.devices()
    except Exception as exc:
        raise RuntimeError(
            f"jamica.backend.HAS_JAX is True, but JAX failed to initialize a backend: {exc}"
        ) from exc

    if raw_backend in ("gpu", "cuda", "rocm"):
        gpu_name = _gpu_model_name()
        if gpu_name:
            dev_str = gpu_name
        elif devices:
            dev_str = str(getattr(devices[0], "device_kind", None) or devices[0])
        else:
            dev_str = raw_backend
        return "gpu", dev_str

    actual = "cpu" if raw_backend == "cpu" else raw_backend
    dev_str = str(devices[0]) if devices else actual
    return actual, dev_str


def verify_backend_matches(
    expected_backend: str,
    *,
    requested_device: str | None = None,
    arm: str | None = None,
) -> tuple[str, str]:
    """Verify the active ``jamica`` backend matches the requested arm.

    Raises ``RuntimeError`` if ``jamica`` initialized a different backend or if
    ``jamica.solver.HAS_JAX`` disagrees with ``jamica.backend.HAS_JAX``.
    """
    expected = _normalize_expected_backend(
        None if arm is not None else expected_backend,
        requested_device,
        arm=arm,
    )
    import jamica.backend as jb
    import jamica.solver as js

    if bool(js.HAS_JAX) != bool(jb.HAS_JAX):
        raise RuntimeError(
            "Inconsistent jamica backend state: "
            f"jamica.backend.HAS_JAX={jb.HAS_JAX!r} vs jamica.solver.HAS_JAX={js.HAS_JAX!r}. "
            "Set JAMICA_NO_JAX before importing jamica in a fresh process."
        )

    actual, device = detect_actual_backend()
    if actual != expected:
        raise RuntimeError(
            f"Backend mismatch: requested {expected!r} "
            f"(JAMICA_NO_JAX={os.environ.get('JAMICA_NO_JAX')!r}, "
            f"JAX_PLATFORMS={os.environ.get('JAX_PLATFORMS')!r}), "
            f"but jamica actually initialized {actual!r} "
            f"(HAS_JAX={jb.HAS_JAX}, device={device!r})."
        )
    return actual, device


def configure_and_verify_backend(
    requested_backend: str | None = None,
    requested_device: str | None = None,
    *,
    arm: str | None = None,
) -> tuple[str, str]:
    """Set ``JAMICA_NO_JAX`` / ``JAX_PLATFORMS`` and verify the active backend.

    Must be called *before* ``jamica`` is imported when switching between
    NumPy and JAX or between CPU and GPU. If ``jamica.backend`` was already
    imported in this process with an incompatible backend, raises
    ``RuntimeError`` instead of silently running on the wrong backend.
    """
    expected = _normalize_expected_backend(requested_backend, requested_device, arm=arm)

    if "jamica.backend" not in sys.modules:
        if expected == "numpy":
            os.environ["JAMICA_NO_JAX"] = "1"
            os.environ["JAX_PLATFORMS"] = "cpu"
        elif expected == "cpu":
            os.environ["JAMICA_NO_JAX"] = "0"
            os.environ["JAX_PLATFORMS"] = "cpu"
        elif expected == "gpu":
            os.environ["JAMICA_NO_JAX"] = "0"
            cur_plat = os.environ.get("JAX_PLATFORMS", "").strip().lower()
            if cur_plat not in ("cuda", "gpu", "rocm"):
                os.environ["JAX_PLATFORMS"] = "cuda"

    return verify_backend_matches(expected)


@contextlib.contextmanager
def capture_effective_chunk_size():
    """Capture ``solver.effective_chunk_size_`` from ``jamica.Amica.fit``.

    Works transparently whether the caller invokes ``Amica.fit`` directly,
    ``jamica.fit_ica``, or ``jamica.AmicaICA.fit``. Yields a mutable dict
    populated on exit with ``requested_chunk_size`` and ``effective_chunk_size``.
    """
    import jamica.solver as js

    state: dict[str, Any] = {
        "requested_chunk_size": None,
        "effective_chunk_size": None,
        "captured": False,
    }
    orig_fit = js.Amica.fit

    def _wrapped_fit(self, *args, **kwargs):
        try:
            return orig_fit(self, *args, **kwargs)
        finally:
            cfg = getattr(self, "config", None)
            state["requested_chunk_size"] = (
                getattr(cfg, "chunk_size", None) if cfg is not None else None
            )
            state["effective_chunk_size"] = getattr(self, "effective_chunk_size_", None)
            state["captured"] = True

    js.Amica.fit = _wrapped_fit  # type: ignore[method-assign]
    try:
        yield state
    finally:
        js.Amica.fit = orig_fit  # type: ignore[method-assign]


def collect_jamica_provenance(
    *,
    solver: Any = None,
    requested_chunk_size: Any = _UNSET,
    effective_chunk_size: Any = _UNSET,
    expected_backend: str | None = None,
    expected_device: str | None = None,
    expected_arm: str | None = None,
) -> dict[str, Any]:
    """Collect a uniform JSON-serializable provenance dict for a ``jamica`` fit.

    Keys returned
    -------------
    jamica_version : str
    jamica_commit : str
    jamica_commit_source : str
    jamica_file : str
    jamica_tree_digest : dict[str, Any]
        ``{"n_py_files": int, "sha256": str}`` over ``jamica/**/*.py``.
    jax_version : str | None
        ``jax.__version__`` when ``jamica.backend.HAS_JAX`` is True, else ``None``.
    actual_backend : str
        ``"numpy"``, ``"cpu"``, or ``"gpu"``.
    device : str
        Runtime device string or GPU model name via ``nvidia-smi``.
    requested_chunk_size : int | str | None
    effective_chunk_size : int | None
        Value of ``solver.effective_chunk_size_`` when available.
    """
    import jamica
    import jamica.backend as jb

    if expected_backend is not None or expected_arm is not None:
        actual_backend, device = verify_backend_matches(
            expected_backend or "",
            requested_device=expected_device,
            arm=expected_arm,
        )
    else:
        actual_backend, device = detect_actual_backend()

    jamica_file = str(Path(jamica.__file__).resolve())
    jamica_dir = Path(jamica_file).parent

    try:
        jamica_version = importlib.metadata.version("jamica")
    except Exception:
        jamica_version = str(getattr(jamica, "__version__", "unknown"))

    jamica_commit, commit_source = detect_jamica_commit(jamica_file)
    digest = tree_digest(jamica_dir)

    jax_version: str | None = None
    if jb.HAS_JAX:
        try:
            import jax

            jax_version = str(getattr(jax, "__version__", "unknown"))
        except Exception:
            jax_version = None

    if requested_chunk_size is _UNSET:
        cfg = getattr(solver, "config", None) if solver is not None else None
        req_cs = getattr(cfg, "chunk_size", None) if cfg is not None else None
    else:
        req_cs = requested_chunk_size

    if effective_chunk_size is _UNSET:
        eff_cs = (
            getattr(solver, "effective_chunk_size_", None)
            if solver is not None
            else None
        )
    else:
        eff_cs = effective_chunk_size

    if isinstance(req_cs, (int, float)) and not isinstance(req_cs, bool):
        req_cs = int(req_cs)
    elif req_cs is not None:
        req_cs = str(req_cs)

    if eff_cs is not None:
        eff_cs = int(eff_cs)

    return {
        "jamica_version": jamica_version,
        "jamica_commit": jamica_commit,
        "jamica_commit_source": commit_source,
        "jamica_file": jamica_file,
        "jamica_tree_digest": digest,
        "harness_commit": detect_harness_commit(),
        "hostname": platform.node(),
        "cpu_model": detect_cpu_model(),
        "slurm": detect_slurm_metadata(),
        "jax_version": jax_version,
        "actual_backend": actual_backend,
        "device": device,
        "gpu_slice": detect_gpu_slice(),
        "ptxas_version": detect_ptxas_version(),
        "requested_chunk_size": req_cs,
        "effective_chunk_size": eff_cs,
    }


def stack_versions(
    names: tuple[str, ...] = (
        "jax",
        "jaxlib",
        "numpy",
        "scipy",
        "mne",
        "python-picard",
        "scikit-learn",
        "mne-icalabel",
        "onnxruntime",
    )
) -> dict[str, str]:
    """Return installed versions for the named packages without importing them."""
    out: dict[str, str] = {}
    for name in names:
        try:
            out[name] = importlib.metadata.version(name)
        except Exception:
            pass
    return out


def full_run_provenance(
    *,
    solver: Any = None,
    requested_chunk_size: Any = _UNSET,
    effective_chunk_size: Any = _UNSET,
    expected_backend: str | None = None,
    expected_device: str | None = None,
    expected_arm: str | None = None,
) -> dict[str, Any]:
    """Return a provenance block compatible with both new runners and ``aggregate.py``.

    Contains all flat ``collect_jamica_provenance()`` fields plus ``python``,
    ``executable``, ``packages["jamica"]``, and ``stack`` expected by
    downstream CSV aggregators.
    """
    base = collect_jamica_provenance(
        solver=solver,
        requested_chunk_size=requested_chunk_size,
        effective_chunk_size=effective_chunk_size,
        expected_backend=expected_backend,
        expected_device=expected_device,
        expected_arm=expected_arm,
    )
    pkg_entry: dict[str, Any] = {
        "name": "jamica",
        "version": base["jamica_version"],
        "file": base["jamica_file"],
        "tree_digest": base["jamica_tree_digest"],
    }
    if base["jamica_commit"] and base["jamica_commit"] != "unknown":
        pkg_entry["commit"] = base["jamica_commit"]
        pkg_entry["commit_source"] = base["jamica_commit_source"]
    src = os.environ.get("AMICA_SRC")
    if src:
        pkg_entry["src"] = src
    return {
        **base,
        "python": platform.python_version(),
        "executable": sys.executable,
        "packages": {"jamica": pkg_entry},
        "stack": stack_versions(),
    }
