#!/usr/bin/env python3
"""Alone-vs-packed whole-node interference check (CPU on fir; GPU on TamIA).

Measures the exact runtime impact of running target AMICA implementation(s) alone
on an exclusive node versus running in the EXACT SAME hardware slot (same CCD on
fir CPU; same GPU + 12 CPUs on TamIA GPU) under controlled concurrent node loads:
  - ``alone``       : 0 background peers (1 CCD / 1 GPU busy)
  - ``half_packed`` : n_slots // 2 - 1 background peers (e.g. 12/24 CCDs busy on fir)
  - ``packed`` / ``full_packed`` : n_slots - 1 background peers (24/24 CCDs or 4/4 GPUs busy)

Process-group safety (post-8592105 fix):
  - Every target and background peer is spawned with ``start_new_session=True`` so
    wrappers such as ``/usr/bin/time -v`` and ``mpirun`` cannot leave orphaned
    descendants alive after ``_terminate_procs`` sends process-group SIGTERM/SIGKILL
    and polls ``os.killpg(pgid, 0)`` until ``ProcessLookupError`` (ESRCH).
  - Before EVERY ``alone`` condition, ``check_stray_runner_processes()`` verifies
    no other AMICA runner process is alive on the node, records the check result in
    the output JSON, and aborts loudly if any stray runner is detected.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
COMPARATOR_DIR = REPO_ROOT / "benchmark" / "comparator"
RUNNERS_DIR = COMPARATOR_DIR / "runners"
for _p in (str(HERE), str(REPO_ROOT), str(COMPARATOR_DIR), str(RUNNERS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import implementation_perf as ip  # noqa: E402
from packed_node_runner import (  # noqa: E402
    SlotSpec,
    build_cpu_pinning_map,
    build_gpu_pinning_map,
    build_pin_prefix,
    build_slot_env,
    rotated_slot_index,
    _terminate_procs,
)

RUNNER_PROCESS_TOKENS = (
    "run_amica_python.py",
    "run_pyamica.py",
    "run_pamica.py",
    "run_scott_huberty.py",
    "run_neuromechanist.py",
    "run_fortran.py",
    "run_mne_ica.py",
    "amica17",
    "implementation_perf.py",
    "chunk_sweep_cell.py",
    "run_one_subject.py",
)


def _ancestor_pids(pid: int) -> set[int]:
    """Return ``{pid}`` plus its parent chain (best-effort) so checks never flag self."""
    out = {int(pid)}
    cur = int(pid)
    for _ in range(16):
        stat_p = Path(f"/proc/{cur}/stat")
        if stat_p.exists():
            try:
                raw = stat_p.read_text(encoding="utf-8", errors="ignore")
                rparen = raw.rfind(")")
                ppid = int(raw[rparen + 2 :].split()[1])
                if ppid <= 1 or ppid in out:
                    break
                out.add(ppid)
                cur = ppid
                continue
            except Exception:
                break
        break
    return out


def check_stray_runner_processes(
    own_pid: int | None = None,
    *,
    tokens: Sequence[str] = RUNNER_PROCESS_TOKENS,
) -> dict[str, Any]:
    """Verify no stray AMICA runner processes belonging to this user are alive on the node."""
    me = os.getpid() if own_pid is None else int(own_pid)
    skip_pids = _ancestor_pids(me)
    uid = os.getuid() if hasattr(os, "getuid") else None
    strays: list[dict[str, Any]] = []
    method = "procfs"

    proc_root = Path("/proc")
    if proc_root.is_dir() and (proc_root / str(me) / "cmdline").exists():
        for entry in proc_root.iterdir():
            if not entry.name.isdigit():
                continue
            pid = int(entry.name)
            if pid in skip_pids:
                continue
            try:
                if uid is not None and entry.stat().st_uid != uid:
                    continue
                raw_cmd = (entry / "cmdline").read_bytes()
                if not raw_cmd:
                    continue
                cmdline = " ".join(
                    part.decode("utf-8", errors="replace")
                    for part in raw_cmd.split(b"\x00")
                    if part
                )
            except OSError:
                continue
            if any(tok in cmdline for tok in tokens):
                strays.append({"pid": pid, "cmdline": cmdline[:300]})
    else:
        method = "ps"
        try:
            ps_cmd = ["ps", "-eo", "pid=,uid=,args="]
            cp = subprocess.run(ps_cmd, capture_output=True, text=True, check=False)
            for line in (cp.stdout or "").splitlines():
                parts = line.strip().split(None, 2)
                if len(parts) < 3 or not parts[0].isdigit():
                    continue
                pid = int(parts[0])
                p_uid = int(parts[1]) if parts[1].isdigit() else None
                cmdline = parts[2]
                if pid in skip_pids:
                    continue
                if uid is not None and p_uid is not None and p_uid != uid:
                    continue
                if any(tok in cmdline for tok in tokens):
                    strays.append({"pid": pid, "cmdline": cmdline[:300]})
        except Exception:
            method = "unavailable"

    strays.sort(key=lambda r: r["pid"])
    return {
        "clean": len(strays) == 0,
        "stray_count": len(strays),
        "stray_processes": strays,
        "method": method,
        "checked_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    }


def summarize_interference_pairs(pairs: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute paired alone-vs-packed statistics (ddof=1 sample SD, median, IQR)."""
    if not pairs:
        raise ValueError("pairs must be non-empty")

    alone_vals = np.asarray([float(p["alone_fit_s"]) for p in pairs], dtype=np.float64)
    packed_vals = np.asarray([float(p["packed_fit_s"]) for p in pairs], dtype=np.float64)
    deltas = packed_vals - alone_vals
    ratios = packed_vals / np.where(alone_vals > 0.0, alone_vals, np.nan)
    pct_diffs = 100.0 * (ratios - 1.0)

    def _stats(arr: np.ndarray) -> dict[str, float | None]:
        finite = arr[np.isfinite(arr)]
        if finite.size == 0:
            return {"median": None, "mean": None, "sd": None, "cv": None, "iqr": None, "min": None, "max": None}
        q25, q75 = np.percentile(finite, [25.0, 75.0])
        mean_val = float(np.mean(finite))
        sd_val = float(np.std(finite, ddof=1)) if finite.size >= 2 else None
        cv_val = (float(sd_val / mean_val) if (sd_val is not None and mean_val != 0.0) else None)
        return {
            "median": float(np.median(finite)),
            "mean": mean_val,
            "sd": sd_val,
            "cv": cv_val,
            "iqr": float(q75 - q25),
            "min": float(np.min(finite)),
            "max": float(np.max(finite)),
        }

    return {
        "n_pairs": int(len(pairs)),
        "alone_fit_s": _stats(alone_vals),
        "packed_fit_s": _stats(packed_vals),
        "delta_s": _stats(deltas),
        "ratio": _stats(ratios),
        "pct_diff": _stats(pct_diffs),
    }


def select_target_slot(
    round_idx: int,
    slots: Sequence[SlotSpec],
    explicit_slots: Sequence[int] | None = None,
) -> SlotSpec:
    """Choose the target hardware slot for replicate ``round_idx``.

    - If ``explicit_slots`` is provided (e.g. ``[0, 10, 20]``), cycle through them.
    - Otherwise, on 24-CCD fir nodes (T=8), use stride 10 -> CCDs ``0, 10, 20``
      (cores ``0-7`` Socket 0/NUMA 0, ``80-87`` Socket 0/NUMA 3, ``160-167`` Socket 1/NUMA 6)
      so replicates span both sockets and 3 distinct NUMA domains.
    - On 48-half-CCD fir nodes (T=4), use stride 20 -> slots ``0, 20, 40`` (both sockets).
    - Otherwise fall back to ``rotated_slot_index(0, round_idx, len(slots))``.
    """
    n = len(slots)
    if explicit_slots:
        idx = int(explicit_slots[int(round_idx) % len(explicit_slots)]) % n
        return slots[idx]
    if n == 24:
        return slots[(int(round_idx) * 10) % 24]
    if n == 48:
        return slots[(int(round_idx) * 20) % 48]
    return slots[rotated_slot_index(0, int(round_idx), n)]


def select_peer_slots(
    condition: str,
    target_slot: SlotSpec,
    all_slots: Sequence[SlotSpec],
) -> list[SlotSpec]:
    """Select background peer slots for ``alone``, ``numa_packed`` (1/NUMA), ``half_packed``, or ``full_packed``."""
    others = [s for s in all_slots if s.slot_id != target_slot.slot_id]
    cond = condition.strip().lower()
    if cond == "alone":
        return []
    if cond in ("packed", "full_packed", "full"):
        return others
    if cond in ("numa_packed", "one_per_numa", "8pernode"):
        # One fit per NUMA domain (e.g., 8 fits/node across NUMA 0-7 on fir EPYC 9655),
        # leaving the target's own NUMA domain completely free of peers and picking the
        # first CCD slot of every other NUMA domain.
        seen_numa: set[int] = {target_slot.numa_node}
        picked: list[SlotSpec] = []
        for s in others:
            if s.numa_node not in seen_numa:
                seen_numa.add(s.numa_node)
                picked.append(s)
        return picked
    if cond in ("half_packed", "half"):
        target_total_busy = max(1, len(all_slots) // 2)
        n_peers = max(0, target_total_busy - 1)
        if n_peers >= len(others):
            return others
        # Spread peers evenly across all slots (balancing sockets & NUMA domains).
        indices = np.linspace(0, len(others) - 1, num=n_peers, dtype=int)
        seen: set[int] = set()
        picked: list[SlotSpec] = []
        for idx in indices.tolist():
            s = others[idx]
            if s.slot_id not in seen:
                seen.add(s.slot_id)
                picked.append(s)
        for s in others:
            if len(picked) >= n_peers:
                break
            if s.slot_id not in seen:
                seen.add(s.slot_id)
                picked.append(s)
        return picked
    raise ValueError(f"Unsupported interference load condition {condition!r}")


def _resolve_target_runner(impl: str, device: str, threads: int) -> tuple[Path, Path, dict[str, str]]:
    """Map an implementation key to (python_exe, runner_script, env_extra)."""
    env: dict[str, str] = {
        "AMICA_DISABLE_EARLYSTOP": "1",
        "AMICA_THREADS": str(threads) if device == "cpu" else str(os.environ.get("AMICA_GPU_HOST_THREADS", "1")),
        "AMICA_NVML_CROSSCHECK": "1" if device == "gpu" else "0",
    }
    if impl in ("amica_python_jax_chunked", "jamica"):
        env["JAX_PLATFORMS"] = "cuda" if device == "gpu" else "cpu"
        env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
        env["AMICA_CHUNK_SIZE"] = os.environ.get("AMICA_MEM_CHUNK", "auto")
        return ip.VENV_AMICA, RUNNERS_DIR / "run_amica_python.py", env
    if impl == "amica_python_jax":
        env["JAX_PLATFORMS"] = "cuda" if device == "gpu" else "cpu"
        env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
        env["AMICA_CHUNK_SIZE"] = "none"
        return ip.VENV_AMICA, RUNNERS_DIR / "run_amica_python.py", env
    if impl in ("amica_python_numpy", "jamica_numpy"):
        if device != "cpu":
            raise ValueError("amica_python_numpy is CPU-only")
        env["JAMICA_NO_JAX"] = "1"
        env["JAX_PLATFORMS"] = "cpu"
        env["AMICA_CHUNK_SIZE"] = os.environ.get("AMICA_MEM_CHUNK", "auto")
        return ip.VENV_AMICA, RUNNERS_DIR / "run_amica_python.py", env
    if impl in ("pamica_torch", "pamica"):
        env["TORCH_DEVICE"] = "cuda" if device == "gpu" else "cpu"
        return ip.VENV_PAMICA, RUNNERS_DIR / "run_pamica.py", env
    if impl in ("pyamica_torch", "pyamica"):
        env["TORCH_DEVICE"] = "cuda" if device == "gpu" else "cpu"
        return ip.VENV_COMPETITORS, RUNNERS_DIR / "run_pyamica.py", env
    if impl in ("scott_huberty_torch", "scott_huberty"):
        env["TORCH_DEVICE"] = "cuda" if device == "gpu" else "cpu"
        env["AMICA_SCOTT_OPTIMIZER"] = "em"
        return ip.VENV_COMPETITORS, RUNNERS_DIR / "run_scott_huberty.py", env
    if impl in ("scott_huberty_torch_daarem", "scott_huberty_daarem"):
        env["TORCH_DEVICE"] = "cuda" if device == "gpu" else "cpu"
        env["AMICA_SCOTT_OPTIMIZER"] = "daarem"
        return ip.VENV_COMPETITORS, RUNNERS_DIR / "run_scott_huberty.py", env
    if impl in ("fortran_amica17", "fortran"):
        if device != "cpu":
            raise ValueError("fortran_amica17 is CPU-only")
        return ip.VENV_AMICA, RUNNERS_DIR / "run_fortran.py", env
    if impl in ("mne_picard", "mne_infomax", "mne_fastica"):
        if device != "cpu":
            raise ValueError(f"{impl} is CPU-only")
        env["AMICA_MNE_METHOD"] = impl.removeprefix("mne_")
        return ip.VENV_AMICA, RUNNERS_DIR / "run_mne_ica.py", env
    raise ValueError(f"Unsupported implementation for interference check: {impl!r}")


def _is_mne_impl(impl: str) -> bool:
    return impl in ("mne_picard", "mne_infomax", "mne_fastica")


def _build_runner_cmd(
    python_exe: Path,
    runner_script: Path,
    input_path: Path,
    output_path: Path,
    cfg: dict[str, Any],
    *,
    device: str,
) -> list[str]:
    base = [
        str(python_exe),
        str(runner_script),
        "--input", str(input_path),
        "--output", str(output_path),
        "--config", json.dumps(cfg),
    ]
    gnu_time = os.environ.get("GNU_TIME_BIN", "/usr/bin/time")
    if device == "cpu" and runner_script.name != "run_fortran.py" and os.path.exists(gnu_time):
        return [gnu_time, "-v", *base]
    return base


def _run_warmup_fit(
    *,
    impl_tag: str,
    warmup_slot: SlotSpec,
    python_exe: Path,
    runner_script: Path,
    base_env_extra: dict[str, str],
    input_path: Path,
    out_dir: Path,
    tmp_root: Path,
    warmup_iters: int,
    mne_warmup_iters: int,
    n_mix: int,
) -> dict[str, Any]:
    """Run ONE untimed lightweight warm-up fit for ``impl_tag`` before round 0.

    Writes exclusively into ``out_dir / "warmup"`` with ``is_warmup=True`` so no
    downstream aggregator ever includes warm-up fits in timing summaries.
    """
    device = "gpu" if warmup_slot.mode == "gpu" else "cpu"
    safe_impl = "".join(c if (c.isalnum() or c in "-_") else "_" for c in impl_tag)
    warmup_dir = out_dir / "warmup"
    warmup_dir.mkdir(parents=True, exist_ok=True)
    warmup_json = warmup_dir / f"warmup_{safe_impl}_slot{warmup_slot.slot_id:02d}.json"

    warmup_cfg: dict[str, Any] = {
        "max_iter": int(warmup_iters),
        "n_mix": int(n_mix),
        "seed": 999,
        "do_newton": True,
        "is_warmup": True,
    }
    if _is_mne_impl(impl_tag):
        warmup_cfg["mne_method"] = impl_tag.removeprefix("mne_")
        warmup_cfg["mne_max_iter"] = int(mne_warmup_iters)

    warmup_cmd = build_pin_prefix(warmup_slot) + _build_runner_cmd(
        python_exe, runner_script, input_path, warmup_json, warmup_cfg, device=device
    )
    warmup_env = build_slot_env(
        warmup_slot,
        os.environ,
        tmp_root=tmp_root,
        extra_env={**base_env_extra, "AMICA_IS_WARMUP": "1"},
    )
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        warmup_cmd,
        env=warmup_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        _stdout_s, stderr_s = proc.communicate()
        wall_s = time.perf_counter() - t0
    finally:
        if proc.poll() is None:
            _terminate_procs([proc])

    post_check = check_stray_runner_processes()
    if proc.returncode != 0 or not warmup_json.exists():
        raise RuntimeError(
            f"Interference warm-up failed ({impl_tag} slot={warmup_slot.slot_id}, "
            f"rc={proc.returncode}): {(stderr_s or '')[-1000:]}"
        )
    if not post_check["clean"]:
        raise RuntimeError(
            f"Stray AMICA runner process(es) detected after warm-up ({impl_tag}): "
            f"{post_check['stray_processes']}"
        )
    doc = json.loads(warmup_json.read_text(encoding="utf-8"))
    if not doc.get("is_warmup", False):
        doc["is_warmup"] = True
        warmup_json.write_text(json.dumps(doc, indent=2), encoding="utf-8")

    print(
        f"[interference-warmup impl={impl_tag} slot={warmup_slot.slot_id} cores={warmup_slot.cpu_range}] "
        f"is_warmup=True n_iter={doc.get('n_iter')} fit_s={float(doc['fit_time_s']):.3f}s wall_s={wall_s:.3f}s"
    )
    return {
        "impl": impl_tag,
        "is_warmup": True,
        "slot_id": warmup_slot.slot_id,
        "cpu_range": warmup_slot.cpu_range,
        "ccd": warmup_slot.ccd,
        "numa_node": warmup_slot.numa_node,
        "socket": warmup_slot.socket,
        "gpu_id": warmup_slot.gpu_id,
        "fit_time_s": float(doc["fit_time_s"]),
        "wall_s": round(wall_s, 4),
        "n_iter": doc.get("n_iter"),
        "post_warmup_process_check": post_check,
        "result_json": str(warmup_json),
    }


def _run_one_condition(
    *,
    impl_tag: str,
    condition: str,
    round_idx: int,
    target_slot: SlotSpec,
    all_slots: Sequence[SlotSpec],
    python_exe: Path,
    runner_script: Path,
    base_env_extra: dict[str, str],
    input_path: Path,
    out_dir: Path,
    tmp_root: Path,
    max_iter: int,
    mne_max_iter: int,
    n_mix: int,
    seed: int,
    peer_impls: Sequence[str] | None = None,
    threads: int = 8,
) -> dict[str, Any]:
    device = "gpu" if target_slot.mode == "gpu" else "cpu"

    # Guardrail: before every 'alone' round, verify zero stray runner processes exist on the node.
    pre_check: dict[str, Any] | None = None
    if condition == "alone":
        pre_check = check_stray_runner_processes()
        if not pre_check["clean"]:
            raise RuntimeError(
                f"Stray AMICA runner process(es) detected before alone round r={round_idx} "
                f"({impl_tag}): {pre_check['stray_processes']}"
            )

    safe_impl = "".join(c if (c.isalnum() or c in "-_") else "_" for c in impl_tag)
    target_json = out_dir / f"{safe_impl}_{condition}_r{round_idx}_slot{target_slot.slot_id:02d}_target.json"
    target_cfg: dict[str, Any] = {"max_iter": max_iter, "n_mix": n_mix, "seed": seed, "do_newton": True}
    if _is_mne_impl(impl_tag):
        target_cfg["mne_method"] = impl_tag.removeprefix("mne_")
        target_cfg["mne_max_iter"] = int(mne_max_iter)
    target_cmd = build_pin_prefix(target_slot) + _build_runner_cmd(
        python_exe, runner_script, input_path, target_json, target_cfg, device=device
    )
    target_env = build_slot_env(target_slot, os.environ, tmp_root=tmp_root, extra_env=base_env_extra)

    bg_procs: list[subprocess.Popen] = []
    bg_slots = select_peer_slots(condition, target_slot, all_slots)
    bg_iters = max(max_iter * 2, max_iter + 50)  # keep background peers busy past target completion
    peer_impl_pool = list(peer_impls) if peer_impls else [impl_tag]
    peer_assignments: list[dict[str, Any]] = []
    target_proc: subprocess.Popen | None = None

    try:
        if bg_slots:
            for p_idx, s in enumerate(bg_slots):
                p_impl = peer_impl_pool[p_idx % len(peer_impl_pool)]
                if p_impl == impl_tag:
                    p_py, p_runner, p_extra_base = python_exe, runner_script, base_env_extra
                else:
                    p_py, p_runner, p_extra_base = _resolve_target_runner(p_impl, device, threads)
                safe_p_impl = "".join(c if (c.isalnum() or c in "-_") else "_" for c in p_impl)
                bg_json = tmp_root / f"bg_{safe_impl}_peer_{safe_p_impl}_{condition}_r{round_idx}_slot{s.slot_id:02d}.json"
                bg_cfg: dict[str, Any] = {"max_iter": bg_iters, "n_mix": n_mix, "seed": seed + s.slot_id + 1, "do_newton": True}
                bg_extra = dict(p_extra_base)
                if _is_mne_impl(p_impl):
                    bg_cfg["mne_method"] = p_impl.removeprefix("mne_")
                    bg_cfg["mne_max_iter"] = int(mne_max_iter)
                    bg_extra["AMICA_MNE_BG_LOOP"] = "1"
                bg_cmd = build_pin_prefix(s) + _build_runner_cmd(
                    p_py, p_runner, input_path, bg_json, bg_cfg, device=device
                )
                if peer_impls:
                    # Keep mixed-speed peers (e.g. fast jamica alongside slower PyTorch targets)
                    # continuously loaded for the full target window; killed cleanly via killpg.
                    import shlex
                    quoted = " ".join(shlex.quote(tok) for tok in bg_cmd)
                    bg_cmd = ["bash", "-c", f"trap 'exit 0' TERM INT; while true; do {quoted} || break; done"]
                bg_env = build_slot_env(s, os.environ, tmp_root=tmp_root, extra_env=bg_extra)
                p = subprocess.Popen(
                    bg_cmd,
                    env=bg_env,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    start_new_session=True,
                )
                bg_procs.append(p)
                peer_assignments.append({"slot_id": s.slot_id, "gpu_id": s.gpu_id, "cpu_range": s.cpu_range, "impl": p_impl})
            # Brief ramp so peer processes enter steady-state execution before target starts.
            ramp_s = 3.0 if device == "gpu" else (5.0 if len(bg_slots) >= 20 else 2.0)
            time.sleep(ramp_s)

        peer_active_at_start = sum(1 for p in bg_procs if p.poll() is None)
        t0_utc = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        t0 = time.perf_counter()
        target_proc = subprocess.Popen(
            target_cmd,
            env=target_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        stdout_s, stderr_s = target_proc.communicate()
        wall_s = time.perf_counter() - t0
        t1_utc = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        still_running = sum(1 for p in bg_procs if p.poll() is None)
    finally:
        to_kill = list(bg_procs)
        if target_proc is not None and target_proc.poll() is None:
            to_kill.append(target_proc)
        _terminate_procs(to_kill)

    post_check = check_stray_runner_processes() if bg_slots else None

    if target_proc.returncode != 0 or not target_json.exists():
        raise RuntimeError(
            f"Interference target failed ({impl_tag} {condition} r={round_idx} slot={target_slot.slot_id}, "
            f"rc={target_proc.returncode}): {(stderr_s or '')[-1000:]}"
        )

    doc = json.loads(target_json.read_text(encoding="utf-8"))
    gnu_rss = ip.parse_gnu_time_maxrss_gb(stderr_s or "")
    if gnu_rss is not None and doc.get("gnu_time_max_rss_gb") is None:
        doc["gnu_time_max_rss_gb"] = gnu_rss
        target_json.write_text(json.dumps(doc, indent=2), encoding="utf-8")

    env_omp_lim = target_env.get("OMP_THREAD_LIMIT")
    omp_lim_val = (
        doc.get("omp_thread_limit")
        if doc.get("omp_thread_limit") is not None
        else (int(env_omp_lim) if (env_omp_lim and str(env_omp_lim).isdigit()) else env_omp_lim)
    )
    print(
        f"[interference-fit impl={impl_tag} cond={condition} r={round_idx} slot={target_slot.slot_id} "
        f"numactl={target_slot.cpu_range} aff={doc.get('sched_affinity_cpulist')} "
        f"omp_limit={omp_lim_val} torch_after={doc.get('torch_threads_after_fit')} "
        f"active_est={doc.get('threads_active_est')} "
        f"peer_start={peer_active_at_start} peer_end={still_running} "
        f"fit_s={float(doc['fit_time_s']):.3f}s]"
    )

    it_times = doc.get("iteration_times")
    min_iter_s = float(min(it_times)) if (isinstance(it_times, list) and it_times) else None
    max_iter_s = float(max(it_times)) if (isinstance(it_times, list) and it_times) else None
    n_iter_gt_2s = int(sum(1 for x in it_times if float(x) > 2.0)) if isinstance(it_times, list) else None

    return {
        "impl": impl_tag,
        "condition": condition,
        "round_idx": round_idx,
        "slot_id": target_slot.slot_id,
        "cpu_range": target_slot.cpu_range,
        "numactl_cpulist": target_slot.cpu_range,
        "sched_affinity_cpulist": doc.get("sched_affinity_cpulist"),
        "ccd": target_slot.ccd,
        "numa_node": target_slot.numa_node,
        "socket": target_slot.socket,
        "gpu_id": target_slot.gpu_id,
        "total_slots_busy": 1 + len(bg_slots),
        "bg_peers_launched": len(bg_slots),
        "peer_active_at_start": peer_active_at_start,
        "peer_active_at_end": still_running,
        "bg_peers_active_at_end": still_running,
        "peer_impl": (",".join(a["impl"] for a in peer_assignments) if peer_impls else impl_tag),
        "peer_assignments": peer_assignments,
        "pre_run_process_check": pre_check,
        "post_cleanup_process_check": post_check,
        "fit_time_s": float(doc["fit_time_s"]),
        "steady_iter_s": doc.get("steady_iter_s"),
        "min_iter_s": min_iter_s,
        "max_iter_s": max_iter_s,
        "n_iter_gt_2s": n_iter_gt_2s,
        "pre_first_iter_s": doc.get("pre_first_iter_s"),
        "iter_timing_source": doc.get("iter_timing_source"),
        "wall_s": round(wall_s, 4),
        "n_iter": doc.get("n_iter"),
        "benchmark_commit": doc.get("benchmark_commit"),
        "package_commit": doc.get("package_commit"),
        "threads_requested": doc.get("threads_requested"),
        "threads_observed": doc.get("threads_observed"),
        "threads_active_est": doc.get("threads_active_est"),
        "omp_thread_limit": omp_lim_val,
        "torch_threads_before_fit": doc.get("torch_threads_before_fit"),
        "torch_threads_after_fit": doc.get("torch_threads_after_fit"),
        "gnu_time_max_rss_gb": doc.get("gnu_time_max_rss_gb"),
        "peak_rss_gb": doc.get("peak_rss_gb"),
        "peak_vram_gb": doc.get("peak_vram_gb"),
        "nvml_peak_vram_gb": doc.get("nvml_peak_vram_gb"),
        "start_utc": t0_utc,
        "end_utc": t1_utc,
        "result_json": str(target_json),
    }


def _parse_loads(spec: str) -> list[str]:
    loads = [tok.strip().lower() for tok in spec.split(",") if tok.strip()]
    if "alone" not in loads:
        raise ValueError(f"--loads must include 'alone', got {loads!r}")
    for ld in loads:
        if ld not in ("alone", "numa_packed", "one_per_numa", "8pernode", "half_packed", "half", "packed", "full_packed", "full"):
            raise ValueError(f"Unsupported load {ld!r}; expected alone, numa_packed, half_packed, packed/full_packed")
    return loads


def main() -> int:
    ap = argparse.ArgumentParser(description="Alone-vs-packed whole-node interference check (n=3)")
    ap.add_argument("--mode", choices=("cpu", "gpu"), required=True)
    ap.add_argument("--impl", default="amica_python_jax_chunked",
                    help="Single implementation key (overridden if --impls is given)")
    ap.add_argument("--impls", default=None,
                    help="Optional comma-separated list of implementations to test sequentially")
    ap.add_argument("--loads", default="alone,packed",
                    help="Comma-separated node loads (e.g. 'alone,packed' or 'alone,half_packed,full_packed')")
    ap.add_argument("--dataset", default="ds004505")
    ap.add_argument("--subject", type=int, default=1)
    ap.add_argument("--input-level", default="bids")
    ap.add_argument("--n-components", type=int, default=64)
    ap.add_argument("--duration-sec", type=float, default=None)
    ap.add_argument("--cached-input", type=Path, default=None,
                    help="Optional cached .npz (key 'X') or .npy (n_ch, n_samples) to PCA-project to --n-components.")
    ap.add_argument("--max-iter", type=int, default=100)
    ap.add_argument("--mne-max-iter", type=int, default=5000,
                    help="Max iterations for MNE ICA targets (Picard/Infomax/FastICA; default 5000 to convergence)")
    ap.add_argument("--warmup", action="store_true",
                    help="Run ONE untimed lightweight warm-up fit per implementation before round 0 (stored in out_dir/warmup/ with is_warmup=True)")
    ap.add_argument("--warmup-iters", type=int, default=5,
                    help="Iteration count for untimed AMICA warm-up fit (default: 5)")
    ap.add_argument("--mne-warmup-iters", type=int, default=10,
                    help="Iteration count for untimed MNE ICA warm-up fit (default: 10)")
    ap.add_argument("--n-mix", type=int, default=3)
    ap.add_argument("--n-repeats", type=int, default=3)
    ap.add_argument("--threads", type=int, default=8, help="CPU threads per slot (8=24 CCDs, 4=48 half-CCDs, 64=3x8 CCDs or 2x socket-isolated, 1 w/ --ccd-stride 1=24x1)")
    ap.add_argument("--ccd-stride", type=int, default=None,
                    help="Optional CCD stride per CPU slot (e.g. 1 with --threads 1 -> 24 single-core CCD slots)")
    ap.add_argument("--socket-isolated", action="store_true",
                    help="Place 1 CPU slot per physical socket (e.g. --threads 64 -> slot 0: 24-95, slot 1: 120-191)")
    ap.add_argument("--numa-policy", choices=("localalloc", "interleave"), default="localalloc",
                    help="NUMA memory policy for CPU numactl wrapper (default: localalloc; interleave spans slot NUMA nodes)")
    ap.add_argument("--seed-offset", type=int, default=0,
                    help="Integer offset added to round index for fit RNG seed (default: 0)")
    ap.add_argument("--mixed-peers", action="store_true",
                    help="Run the other implementations from --impls simultaneously on peer slots (rotating target slots across impls & rounds)")
    ap.add_argument("--target-slots", default=None,
                    help="Optional comma-separated target slot IDs per round (default on 24-CCD CPU: 0,10,20)")
    ap.add_argument("--n-gpus", type=int, default=4)
    ap.add_argument("--total-cores", type=int, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--tmp-root", type=Path, default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    impl_list = (
        [x.strip() for x in args.impls.split(",") if x.strip()]
        if args.impls
        else [args.impl]
    )
    loads = _parse_loads(args.loads)
    explicit_target_slots = (
        [int(x.strip()) for x in args.target_slots.split(",") if x.strip()]
        if args.target_slots
        else None
    )

    if args.mode == "cpu":
        slots = build_cpu_pinning_map(
            threads_per_run=args.threads,
            total_cores=args.total_cores or 192,
            ccd_stride=args.ccd_stride,
            socket_isolated=args.socket_isolated,
            mem_policy=args.numa_policy,
        )
    else:
        slots = build_gpu_pinning_map(
            n_gpus=args.n_gpus,
            total_cores=args.total_cores or 48,
        )

    plan = []
    for impl_idx, imp in enumerate(impl_list):
        mixed_peer_list = [x for x in impl_list if x != imp] if (args.mixed_peers and len(impl_list) > 1) else None
        for r in range(args.n_repeats):
            slot_step = (r + impl_idx) if args.mixed_peers else r
            tslot = select_target_slot(slot_step, slots, explicit_target_slots)
            plan.append(
                {
                    "impl": imp,
                    "round_idx": r,
                    "target_slot": tslot.slot_id,
                    "cpu_range": tslot.cpu_range,
                    "ccd": tslot.ccd,
                    "numa_node": tslot.numa_node,
                    "numa_nodes": tslot.numa_nodes,
                    "numa_policy": tslot.mem_policy,
                    "socket": tslot.socket,
                    "gpu_id": tslot.gpu_id,
                    "peer_impls": mixed_peer_list,
                    "order": [f"{ld}_r{r}" for ld in loads],
                    "peer_counts": {
                        ld: len(select_peer_slots(ld, tslot, slots))
                        for ld in loads
                    },
                }
            )

    if args.dry_run:
        print(
            json.dumps(
                {
                    "mode": args.mode,
                    "impls": impl_list,
                    "loads": loads,
                    "n_slots": len(slots),
                    "warmup": bool(args.warmup),
                    "warmup_iters": int(args.warmup_iters),
                    "mne_warmup_iters": int(args.mne_warmup_iters),
                    "plan": plan,
                },
                indent=2,
            )
        )
        return 0

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tmp_root = args.tmp_root or Path(os.environ.get("SLURM_TMPDIR") or tempfile.gettempdir()) / "interference_check"
    tmp_root.mkdir(parents=True, exist_ok=True)

    # Preprocess once into node-local tmp_root so all slots read the exact same float64 array.
    input_path = tmp_root / f"interf_{args.dataset}_sub{args.subject:02d}_c{args.n_components}.npz"
    if args.cached_input is not None:
        cp = Path(args.cached_input)
        if cp.suffix.lower() == ".npz":
            with np.load(cp) as z:
                X = np.asarray(z["X"], dtype=np.float64)
        else:
            raw_arr = np.asarray(np.load(cp), dtype=np.float64)
            if raw_arr.ndim != 2:
                raise ValueError(f"Expected 2D array in {cp}, got shape {raw_arr.shape}")
            if raw_arr.shape[0] > args.n_components:
                # Match comparator PCA + unit-variance scaling (implementation_perf.py:135-145).
                Xc = raw_arr - raw_arr.mean(axis=1, keepdims=True)
                cov = (Xc @ Xc.T) / max(1, Xc.shape[1] - 1)
                eigvals, eigvecs = np.linalg.eigh(cov)
                order = np.argsort(eigvals)[::-1][: args.n_components]
                X = eigvecs[:, order].T @ Xc
                stds = np.std(X, axis=1, keepdims=True)
                X = X / np.where(stds > 0.0, stds, 1.0)
            else:
                X = raw_arr
        meta = {
            "dataset": args.dataset,
            "subject": f"sub-{args.subject:02d}",
            "n_components": int(X.shape[0]),
            "n_samples": int(X.shape[1]),
            "cached_input": str(cp),
        }
    elif args.dataset == "mne_sample":
        X, meta = ip.preprocess_mne_sample(n_components=args.n_components, seed=0)
    else:
        X, meta = ip.preprocess_bids_subject(
            dataset=args.dataset,
            subject_id=args.subject,
            n_components=args.n_components,
            duration_sec=args.duration_sec,
            input_level=args.input_level,
            seed=0,
        )
    np.savez(input_path, X=np.asarray(X, dtype=np.float64))

    by_impl: dict[str, Any] = {}
    for impl_idx, imp in enumerate(impl_list):
        python_exe, runner_script, base_env_extra = _resolve_target_runner(imp, args.mode, args.threads)
        mixed_peer_list = [x for x in impl_list if x != imp] if (args.mixed_peers and len(impl_list) > 1) else None
        warmup_rec: dict[str, Any] | None = None
        if args.warmup:
            warmup_slot = select_target_slot(impl_idx if args.mixed_peers else 0, slots, explicit_target_slots)
            warmup_rec = _run_warmup_fit(
                impl_tag=imp,
                warmup_slot=warmup_slot,
                python_exe=python_exe,
                runner_script=runner_script,
                base_env_extra=base_env_extra,
                input_path=input_path,
                out_dir=args.out_dir,
                tmp_root=tmp_root,
                warmup_iters=args.warmup_iters,
                mne_warmup_iters=args.mne_warmup_iters,
                n_mix=args.n_mix,
            )

        rounds_out: list[dict[str, Any]] = []
        pairs_by_load: dict[str, list[dict[str, Any]]] = {ld: [] for ld in loads if ld != "alone"}

        for r in range(args.n_repeats):
            slot_step = (r + impl_idx) if args.mixed_peers else r
            slot = select_target_slot(slot_step, slots, explicit_target_slots)
            cond_recs: dict[str, dict[str, Any]] = {}
            for ld in loads:
                cond_recs[ld] = _run_one_condition(
                    impl_tag=imp,
                    condition=ld,
                    round_idx=r,
                    target_slot=slot,
                    all_slots=slots,
                    python_exe=python_exe,
                    runner_script=runner_script,
                    base_env_extra=base_env_extra,
                    input_path=input_path,
                    out_dir=args.out_dir,
                    tmp_root=tmp_root,
                    max_iter=args.max_iter,
                    mne_max_iter=args.mne_max_iter,
                    n_mix=args.n_mix,
                    seed=r + args.seed_offset,
                    peer_impls=mixed_peer_list,
                    threads=args.threads,
                )
            alone_rec = cond_recs["alone"]
            round_entry: dict[str, Any] = {
                "impl": imp,
                "round_idx": r,
                "slot_id": slot.slot_id,
                "cpu_range": slot.cpu_range,
                "ccd": slot.ccd,
                "numa_node": slot.numa_node,
                "socket": slot.socket,
                "gpu_id": slot.gpu_id,
                "alone_fit_s": alone_rec["fit_time_s"],
                "alone_steady_iter_s": alone_rec.get("steady_iter_s"),
                "alone": alone_rec,
                "loads": {},
            }
            for ld, rec in cond_recs.items():
                if ld == "alone":
                    continue
                delta_s = rec["fit_time_s"] - alone_rec["fit_time_s"]
                ratio = rec["fit_time_s"] / alone_rec["fit_time_s"]
                pct_diff = 100.0 * (ratio - 1.0)
                pair_obj = {
                    "round_idx": r,
                    "slot_id": slot.slot_id,
                    "cpu_range": slot.cpu_range,
                    "ccd": slot.ccd,
                    "numa_node": slot.numa_node,
                    "gpu_id": slot.gpu_id,
                    "alone_fit_s": alone_rec["fit_time_s"],
                    "packed_fit_s": rec["fit_time_s"],
                    "delta_s": round(delta_s, 4),
                    "ratio": round(ratio, 5),
                    "pct_diff": round(pct_diff, 3),
                    "alone": alone_rec,
                    "packed": rec,
                }
                pairs_by_load[ld].append(pair_obj)
                round_entry["loads"][ld] = {
                    "fit_time_s": rec["fit_time_s"],
                    "delta_s": round(delta_s, 4),
                    "ratio": round(ratio, 5),
                    "pct_diff": round(pct_diff, 3),
                    "record": rec,
                }
                print(
                    f"[interference impl={imp} r={r} slot={slot.slot_id} cores={slot.cpu_range} "
                    f"load={ld}({rec['total_slots_busy']}/{len(slots)})] "
                    f"alone={alone_rec['fit_time_s']:.3f}s {ld}={rec['fit_time_s']:.3f}s "
                    f"ratio={ratio:.4f}x ({pct_diff:+.2f}%)"
                )
            rounds_out.append(round_entry)

        summary_by_load = {
            ld: summarize_interference_pairs(plist)
            for ld, plist in pairs_by_load.items()
            if plist
        }
        by_impl[imp] = {
            "impl": imp,
            "warmup": warmup_rec,
            "rounds": rounds_out,
            "summary_by_load": summary_by_load,
        }

    # Preserve legacy top-level keys ('impl', 'pairs', 'summary') when single-impl & 2-load.
    primary_impl = impl_list[0]
    non_alone = [ld for ld in loads if ld != "alone"]
    if non_alone:
        primary_load = non_alone[-1]
        legacy_pairs = [
            {
                "round_idx": re_["round_idx"],
                "slot_id": re_["slot_id"],
                "cpu_range": re_["cpu_range"],
                "ccd": re_["ccd"],
                "numa_node": re_["numa_node"],
                "gpu_id": re_["gpu_id"],
                "alone_fit_s": re_["alone_fit_s"],
                "packed_fit_s": re_["loads"][primary_load]["fit_time_s"],
                "delta_s": re_["loads"][primary_load]["delta_s"],
                "ratio": re_["loads"][primary_load]["ratio"],
                "pct_diff": re_["loads"][primary_load]["pct_diff"],
                "alone": re_["alone"],
                "packed": re_["loads"][primary_load]["record"],
            }
            for re_ in by_impl[primary_impl]["rounds"]
        ]
        legacy_summary = summarize_interference_pairs(legacy_pairs)
    else:
        legacy_pairs = []
        legacy_summary = None

    summary = {
        "hostname": platform.node(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "mode": args.mode,
        "impl": primary_impl,
        "impls": impl_list,
        "loads": loads,
        "n_slots": len(slots),
        "threads_per_slot": args.threads if args.mode == "cpu" else (slots[0].threads if slots else 12),
        "dataset": args.dataset,
        "subject": args.subject,
        "n_components": int(X.shape[0]),
        "n_samples": int(X.shape[1]),
        "max_iter": args.max_iter,
        "meta": meta,
        "by_impl": by_impl,
        "pairs": legacy_pairs,
        "summary": legacy_summary,
    }
    out_path = args.out_dir / "interference_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for imp, block in by_impl.items():
        for ld, s in block["summary_by_load"].items():
            print(
                f"=== INTERFERENCE SUMMARY ({args.mode}, {imp}, load={ld}, n={s['n_pairs']}): "
                f"alone_med={s['alone_fit_s']['median']:.3f}s, {ld}_med={s['packed_fit_s']['median']:.3f}s, "
                f"ratio_med={s['ratio']['median']:.4f}x ({s['pct_diff']['median']:+.2f}%) -> {out_path} ==="
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
