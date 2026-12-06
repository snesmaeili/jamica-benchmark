"""Uniform CPU thread configuration and lightweight /proc thread observation.

Pure standard-library module (zero numpy/scipy/torch/jax imports) so every
comparator runner can resolve ``AMICA_THREADS`` and populate thread environment
variables (OMP/MKL/OPENBLAS/BLIS/FLEXIBLAS/NUMEXPR and XLA_FLAGS) BEFORE
importing numerical backends whose C/C++ libraries read those variables at
load time.
"""
from __future__ import annotations

import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Mapping, MutableMapping

try:
    import resource as _resource
except ImportError:  # Windows
    _resource = None  # type: ignore[assignment]


# Environment variables controlling OpenMP / BLAS / NumExpr thread pools.
# OMP_THREAD_LIMIT sets OpenMP's hard thread-limit-var ICV at library load time
# (before importing torch/libgomp), capping downstream runtime calls such as
# pyamica/_core.py:916's unconditional torch.set_num_threads(_physical_core_count()).
BLAS_OMP_ENV_VARS: tuple[str, ...] = (
    "OMP_NUM_THREADS",
    "OMP_THREAD_LIMIT",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "FLEXIBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)

# XLA CPU thread-related flag prefixes stripped before appending the requested count.
_XLA_THREAD_FLAG_PREFIXES: tuple[str, ...] = (
    "--xla_cpu_multi_thread_eigen=",
    "--xla_cpu_parallel_codegen_split_count=",
    "intra_op_parallelism_threads=",
    "--intra_op_parallelism_threads=",
    "inter_op_parallelism_threads=",
    "--inter_op_parallelism_threads=",
)


def _parse_positive_int(raw: str, source: str, *, allow_slurm_suffix: bool = False) -> int:
    text = raw.strip()
    if allow_slurm_suffix:
        # SLURM_CPUS_PER_TASK is normally an integer ("32"), occasionally "32(x1)".
        m = re.match(r"^(\d+)(?:\(x\d+\))?$", text)
        if m:
            val = int(m.group(1))
            if val >= 1:
                return val
        raise ValueError(f"Invalid {source}={raw!r}: expected positive integer")
    try:
        val = int(text)
    except ValueError as exc:
        raise ValueError(f"Invalid {source}={raw!r}: expected positive integer") from exc
    if val < 1:
        raise ValueError(f"Invalid {source}={raw!r}: expected >= 1")
    return val


def resolve_amica_threads(env: Mapping[str, str] | None = None) -> int:
    """Resolve the requested CPU thread count from environment variables.

    Precedence:
      1. ``AMICA_THREADS`` (if set and non-empty)
      2. ``SLURM_CPUS_PER_TASK`` (if set and non-empty)
      3. ``1`` (fallback)
    """
    src = os.environ if env is None else env
    raw_amica = src.get("AMICA_THREADS")
    if raw_amica is not None and raw_amica.strip() != "":
        return _parse_positive_int(raw_amica, "AMICA_THREADS")
    raw_slurm = src.get("SLURM_CPUS_PER_TASK")
    if raw_slurm is not None and raw_slurm.strip() != "":
        return _parse_positive_int(raw_slurm, "SLURM_CPUS_PER_TASK", allow_slurm_suffix=True)
    return 1


def build_xla_cpu_flags(n_threads: int, existing_flags: str = "") -> str:
    """Return an ``XLA_FLAGS`` string configuring XLA CPU threading.

    Preserves unrelated existing flags while replacing any prior CPU thread flags.
    On modern JAX/XLA (e.g. jaxlib 0.10.2 with XLA:CPU thunk runtime), runtime
    intra-op execution threads are controlled via ``PJRT_NPROC`` / ``NPROC``
    (see :func:`configure_cpu_threads`), while ``--xla_cpu_parallel_codegen_split_count``
    caps LLVM parallel codegen workers without triggering the legacy
    ``--xla_cpu_multi_thread_eigen=false`` slow-codegen regression or an
    ``Unknown flag`` abort on ``--intra_op_parallelism_threads``.
    """
    if n_threads < 1:
        raise ValueError(f"n_threads must be >= 1, got {n_threads!r}")
    kept = [
        tok for tok in (existing_flags or "").split()
        if not any(tok.startswith(pref) for pref in _XLA_THREAD_FLAG_PREFIXES)
    ]
    kept.append("--xla_cpu_multi_thread_eigen=true")
    kept.append(f"--xla_cpu_parallel_codegen_split_count={min(int(n_threads), 32)}")
    return " ".join(kept)


def configure_cpu_threads(
    n_threads: int | None = None,
    *,
    for_jax: bool = False,
    env: MutableMapping[str, str] | None = None,
) -> int:
    """Resolve and apply unified CPU thread env vars in-place.

    MUST be called before importing numpy/scipy/torch/jax so C/C++ thread pools
    pick up the requested thread count.
    """
    target_env = os.environ if env is None else env
    n = resolve_amica_threads(target_env) if n_threads is None else int(n_threads)
    if n < 1:
        raise ValueError(f"n_threads must be >= 1, got {n!r}")
    n_str = str(n)
    target_env["AMICA_THREADS"] = n_str
    for var in BLAS_OMP_ENV_VARS:
        target_env[var] = n_str
    if for_jax:
        # PjRtCpuClient (jaxlib 0.10.x XLA:CPU thunk runtime) reads PJRT_NPROC / NPROC
        # to size its Eigen intra-op thread pool.
        target_env["PJRT_NPROC"] = n_str
        target_env["NPROC"] = n_str
        target_env["XLA_FLAGS"] = build_xla_cpu_flags(n, target_env.get("XLA_FLAGS", ""))
        target_env["EIGEN_NUM_THREADS"] = n_str
    return n


def configure_torch_threads(torch_mod: Any, n_threads: int) -> None:
    """Apply intra-op and inter-op thread limits to an imported ``torch`` module."""
    n = int(n_threads)
    if n < 1:
        raise ValueError(f"n_threads must be >= 1, got {n_threads!r}")
    if hasattr(torch_mod, "set_num_threads"):
        torch_mod.set_num_threads(n)
    if hasattr(torch_mod, "set_num_interop_threads"):
        try:
            torch_mod.set_num_interop_threads(1)
        except RuntimeError:
            # PyTorch raises RuntimeError if inter-op parallelism was already initialized.
            pass


def format_cpu_affinity_list(cpus: Any | None = None) -> str | None:
    """Return a compact Linux CPU-list string (e.g. ``'0-63'`` or ``'0-3,8-11'``).

    When ``cpus`` is ``None``, queries ``os.sched_getaffinity(0)``; returns
    ``None`` on platforms without ``sched_getaffinity`` (e.g. macOS/Windows).
    """
    if cpus is None:
        get_aff = getattr(os, "sched_getaffinity", None)
        if get_aff is None:
            return None
        try:
            cpus = get_aff(0)
        except Exception:
            return None
    ordered = sorted({int(c) for c in cpus})
    if not ordered:
        return ""
    ranges: list[str] = []
    start = prev = ordered[0]
    for c in ordered[1:]:
        if c == prev + 1:
            prev = c
        else:
            ranges.append(f"{start}-{prev}" if prev > start else str(start))
            start = prev = c
    ranges.append(f"{start}-{prev}" if prev > start else str(start))
    return ",".join(ranges)


def _parse_proc_stat(stat_text: str) -> tuple[str | None, str | None, int | None]:
    """Parse ``(comm, state, ppid)`` from a Linux ``/proc/<pid>/stat`` line."""
    lp = stat_text.find("(")
    rp = stat_text.rfind(")")
    if lp == -1 or rp == -1 or rp <= lp:
        return None, None, None
    comm = stat_text[lp + 1 : rp]
    rest = stat_text[rp + 2 :].split()
    if len(rest) < 2:
        return comm, None, None
    state = rest[0]
    try:
        ppid = int(rest[1])
    except ValueError:
        ppid = None
    return comm, state, ppid


def _count_task_dir(
    task_dir: Path,
    *,
    exclude_tid: str | None = None,
) -> tuple[int | None, int | None]:
    """Return ``(total_threads, runnable_threads)`` for a Linux ``.../task`` dir."""
    try:
        tids = [t for t in os.listdir(task_dir) if t != exclude_tid]
    except OSError:
        return None, None
    n_runnable = 0
    for tid in tids:
        try:
            text = (task_dir / tid / "stat").read_text(encoding="utf-8", errors="ignore")
            _, state, _ = _parse_proc_stat(text)
            if state == "R":
                n_runnable += 1
        except OSError:
            continue
    return len(tids), n_runnable


def _descendant_pids(proc_root: Path, root_pid: int) -> list[tuple[int, str]]:
    """Return ``[(pid, comm), ...]`` for all strict descendants of ``root_pid``."""
    children_map: dict[int, list[tuple[int, str]]] = {}
    try:
        entries = os.listdir(proc_root)
    except OSError:
        return []
    for entry in entries:
        if not entry.isdigit():
            continue
        pid = int(entry)
        try:
            stat_text = (proc_root / entry / "stat").read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        comm, _, ppid = _parse_proc_stat(stat_text)
        if ppid is not None:
            children_map.setdefault(ppid, []).append((pid, comm or ""))

    descendants: list[tuple[int, str]] = []
    queue = list(children_map.get(root_pid, ()))
    seen: set[int] = {root_pid}
    while queue:
        pid, comm = queue.pop(0)
        if pid in seen:
            continue
        seen.add(pid)
        descendants.append((pid, comm))
        queue.extend(children_map.get(pid, ()))
    return descendants


def _get_rusage_cpu_s(children: bool) -> float | None:
    if _resource is None:
        return None
    try:
        who = _resource.RUSAGE_CHILDREN if children else _resource.RUSAGE_SELF
        ru = _resource.getrusage(who)
        return float(ru.ru_utime) + float(ru.ru_stime)
    except Exception:
        return None


class ThreadObserver:
    """Lightweight background sampler of OS thread counts during a fit.

    Samples ``/proc/self/task`` (or descendant ``/proc/<pid>/task`` when
    ``include_children=True``, e.g. for Fortran subprocesses launched through
    ``/usr/bin/time`` + ``mpirun``) every ``interval_s`` seconds, and computes
    ``threads_active_est = (ru_utime + ru_stime) / fit_wall_s``.

    Degrades cleanly on non-Linux hosts where ``/proc`` does not exist
    (``threads_observed`` stays ``None`` while ``threads_active_est`` is still
    recorded whenever ``resource.getrusage`` is available).
    """

    def __init__(
        self,
        *,
        interval_s: float = 0.03,
        include_children: bool = False,
        target_comm: str | None = None,
        root_pid: int | None = None,
        proc_root: str | Path = "/proc",
    ) -> None:
        self.interval_s = max(0.005, float(interval_s))
        self.include_children = bool(include_children)
        self.target_comm = target_comm[:15] if target_comm else None
        self.root_pid = int(os.getpid() if root_pid is None else root_pid)
        self.proc_root = Path(proc_root)

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._observer_tid: str | None = None
        self._ru0_cpu_s: float | None = None
        self._t0: float | None = None

        self._peak_threads: int | None = None
        self._peak_runnable: int | None = None
        self._target_peak_threads: int | None = None
        self._target_peak_runnable: int | None = None
        self._samples: int = 0

    def _sample_once(self, *, exclude_tid: str | None = None) -> None:
        if not self.proc_root.is_dir():
            return
        if not self.include_children:
            task_dir = self.proc_root / "self" / "task"
            if not task_dir.is_dir():
                task_dir = self.proc_root / str(self.root_pid) / "task"
            n_tot, n_run = _count_task_dir(task_dir, exclude_tid=exclude_tid)
            if n_tot is not None:
                self._samples += 1
                if self._peak_threads is None or n_tot > self._peak_threads:
                    self._peak_threads = n_tot
                if n_run is not None and (
                    self._peak_runnable is None or n_run > self._peak_runnable
                ):
                    self._peak_runnable = n_run
            return

        descendants = _descendant_pids(self.proc_root, self.root_pid)
        for pid, comm in descendants:
            n_tot, n_run = _count_task_dir(self.proc_root / str(pid) / "task")
            if n_tot is None:
                continue
            self._samples += 1
            if self._peak_threads is None or n_tot > self._peak_threads:
                self._peak_threads = n_tot
            if n_run is not None and (
                self._peak_runnable is None or n_run > self._peak_runnable
            ):
                self._peak_runnable = n_run
            if self.target_comm and (
                comm == self.target_comm or comm.startswith(self.target_comm)
            ):
                if self._target_peak_threads is None or n_tot > self._target_peak_threads:
                    self._target_peak_threads = n_tot
                if n_run is not None and (
                    self._target_peak_runnable is None or n_run > self._target_peak_runnable
                ):
                    self._target_peak_runnable = n_run

    def _loop(self) -> None:
        try:
            self._observer_tid = str(threading.get_native_id())
        except Exception:
            self._observer_tid = None
        while not self._stop_event.is_set():
            self._sample_once(exclude_tid=self._observer_tid)
            self._stop_event.wait(self.interval_s)

    def start(self) -> "ThreadObserver":
        self._ru0_cpu_s = _get_rusage_cpu_s(self.include_children)
        self._t0 = time.monotonic()
        # Take an initial sample synchronously (no observer thread exists yet).
        self._sample_once(exclude_tid=None)
        if self.proc_root.is_dir():
            self._stop_event.clear()
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        return self

    def stop(self, fit_wall_s: float | None = None) -> dict[str, int | float | None]:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        # Final sample after observer thread joined (so no exclude_tid needed).
        self._sample_once(exclude_tid=None)

        ru1_cpu_s = _get_rusage_cpu_s(self.include_children)
        wall = (
            float(fit_wall_s)
            if (fit_wall_s is not None and fit_wall_s > 0.0)
            else (time.monotonic() - self._t0 if self._t0 is not None else 0.0)
        )
        threads_active_est: float | None = None
        if self._ru0_cpu_s is not None and ru1_cpu_s is not None and wall > 0.0:
            cpu_delta = max(0.0, ru1_cpu_s - self._ru0_cpu_s)
            threads_active_est = round(cpu_delta / wall, 4)

        if self.include_children and self._target_peak_threads is not None:
            obs = self._target_peak_threads
            run_peak = self._target_peak_runnable
        else:
            obs = self._peak_threads
            run_peak = self._peak_runnable

        return {
            "threads_observed": obs,
            "threads_runnable_peak": run_peak,
            "threads_active_est": threads_active_est,
        }


def start_thread_observer(
    *,
    interval_s: float = 0.03,
    include_children: bool = False,
    target_comm: str | None = None,
    root_pid: int | None = None,
    proc_root: str | Path = "/proc",
) -> ThreadObserver:
    """Create and start a ``ThreadObserver``."""
    return ThreadObserver(
        interval_s=interval_s,
        include_children=include_children,
        target_comm=target_comm,
        root_pid=root_pid,
        proc_root=proc_root,
    ).start()


def stop_thread_observer(
    observer: ThreadObserver | None,
    *,
    fit_wall_s: float | None = None,
) -> dict[str, int | float | None]:
    """Stop a ``ThreadObserver`` (safe to call with ``None``)."""
    if observer is None:
        return {
            "threads_observed": None,
            "threads_runnable_peak": None,
            "threads_active_est": None,
        }
    return observer.stop(fit_wall_s=fit_wall_s)
