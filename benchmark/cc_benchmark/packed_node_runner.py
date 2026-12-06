#!/usr/bin/env python3
"""Whole-node packed batch orchestrator for fir CPU (24-CCD) and TamIA GPU (4x H100).

Design goals:
  1. CPU whole-node batches on fir (--exclusive --nodes=1, AMD EPYC 9655: 192 cores,
     24 CCDs of 8 cores, 8 NUMA domains x 3 CCDs, 2 sockets x 96 cores):
       * T=8: 24 slots/node, slot k -> cores 8k..8k+7 (dedicated 32 MiB L3 CCD,
         NUMA node k//3, socket k//12).
       * T=4: 48 slots/node, slot k -> cores 4k..4k+3 (half a CCD: CCD k//2,
         half k%2, NUMA node k//6, socket k//24).
  2. GPU whole-node batches on TamIA (aip-kjerbi, gpubase_bynode_b1, 4x H100 SXM
     80GB, 48 CPUs = 2 sockets x 24 cores, 500 GB RAM, node-local $SLURM_TMPDIR):
       * 4 slots/node, slot g -> CUDA_VISIBLE_DEVICES=g, CPU cores 12g..12g+11
         (Socket 0: GPUs 0-1 / cores 0-23; Socket 1: GPUs 2-3 / cores 24-47).
       * Every worker gets isolated caches inside $SLURM_TMPDIR/slot_<g> and
         XLA_PYTHON_CLIENT_PREALLOCATE=false for JAX runners.
  3. Deterministic implementation <-> slot rotation across rounds (coprime stride)
     so every implementation traverses distinct CCDs/NUMA domains (CPU) or GPUs/
     sockets (GPU) across rounds, and every timing comparison is measured under
     the same full-node load and compared within the batch.
  4. Optional --fill-idle-slots keeps finished or unassigned slots occupied with
     a lightweight matched CPU/GPU soak worker until all timed tasks in the wave
     finish, preventing fast vs slow runs from seeing different node loads.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence


FIR_TOTAL_CORES = 192
FIR_CCD_SIZE = 8
FIR_CCDS_PER_NUMA = 3
FIR_CCDS_PER_SOCKET = 12

TAMIA_N_GPUS = 4
TAMIA_TOTAL_CORES = 48
TAMIA_CPUS_PER_GPU = 12


@dataclass(frozen=True)
class SlotSpec:
    """Hardware pinning descriptor for one slot on a packed compute node."""

    slot_id: int
    mode: str  # "cpu" | "gpu"
    cpu_start: int
    cpu_end: int
    threads: int
    ccd: int | None = None
    ccd_half: int | None = None
    numa_node: int | None = None
    socket: int | None = None
    gpu_id: int | None = None
    numa_nodes: str | None = None
    mem_policy: str = "localalloc"

    @property
    def cpu_range(self) -> str:
        if self.cpu_start == self.cpu_end:
            return str(self.cpu_start)
        return f"{self.cpu_start}-{self.cpu_end}"


def _numa_span(cpu_start: int, cpu_end: int, cores_per_numa: int) -> str | None:
    if cores_per_numa <= 0:
        return None
    n0 = int(cpu_start) // int(cores_per_numa)
    n1 = int(cpu_end) // int(cores_per_numa)
    return str(n0) if n0 == n1 else f"{n0}-{n1}"


def build_cpu_pinning_map(
    threads_per_run: int = 8,
    *,
    total_cores: int = FIR_TOTAL_CORES,
    ccd_size: int = FIR_CCD_SIZE,
    ccds_per_numa: int = FIR_CCDS_PER_NUMA,
    ccds_per_socket: int = FIR_CCDS_PER_SOCKET,
    ccd_stride: int | None = None,
    socket_isolated: bool = False,
    mem_policy: str = "localalloc",
) -> list[SlotSpec]:
    """Build deterministic CCD-aligned CPU pinning slots for a whole fir node.

    Supported layouts on fir EPYC 9655 (192 cores = 24 CCDs x 8 cores,
    2 sockets x 96 cores = 12 CCDs/socket = 4 NUMA domains x 24 cores/socket):
      - ``threads_per_run=64, socket_isolated=True`` -> 2 socket-isolated slots
        aligned to 3 full 24-core NUMA domains per socket (Condition C, verified
        in fir 8680843: slot 0 = ``24-95`` on socket 0 / NUMA 1..3; slot 1 =
        ``120-191`` on socket 1 / NUMA 5..7; 72-core mask with ``threads=64`` /
        ``OMP_THREAD_LIMIT=64`` leaves NUMA 0 ``0-23`` free for OS/parent and
        provides 8 spare cores per socket so 64-thread OpenMP barriers never
        stall; ``--localalloc`` kept).
      - ``threads_per_run=64`` -> 3 multi-CCD slots of 8 whole CCDs each
        (``0-63``, ``64-127``, ``128-191``).
      - ``threads_per_run=8``  -> 24 full-CCD slots (``8k..8k+7``).
      - ``threads_per_run=4``  -> 48 half-CCD slots (``4k..4k+3``).
      - ``threads_per_run=1, ccd_stride=1`` -> 24 single-threaded slots, one per
        CCD (cores ``0, 8, 16, ..., 184``; each gets a dedicated 32 MiB L3).
    """
    t = int(threads_per_run)
    if mem_policy not in ("localalloc", "interleave"):
        raise ValueError(f"Unsupported mem_policy={mem_policy!r}; expected 'localalloc' or 'interleave'")
    if t < 1 or total_cores < t or total_cores % ccd_size != 0:
        raise ValueError(
            f"Invalid CPU layout parameters: threads_per_run={t}, total_cores={total_cores}, ccd_size={ccd_size}"
        )

    n_ccds = total_cores // ccd_size
    cores_per_numa_all = ccds_per_numa * ccd_size
    out: list[SlotSpec] = []

    if socket_isolated:
        if ccd_stride is not None and int(ccd_stride) != ccds_per_socket:
            raise ValueError(
                f"socket_isolated=True conflicts with ccd_stride={ccd_stride} "
                f"(expected None or ccds_per_socket={ccds_per_socket})"
            )
        cores_per_socket = ccds_per_socket * ccd_size
        cores_per_numa = cores_per_numa_all
        if t > cores_per_socket:
            raise ValueError(
                f"Socket-isolated threads_per_run={t} exceeds cores_per_socket={cores_per_socket}"
            )
        n_sockets = n_ccds // ccds_per_socket
        # Condition C (8680843): when at least one full NUMA domain can be left
        # free per socket (e.g. T=64 on 96-core socket with 24-core NUMA -> 72
        # cores remaining across NUMA 1..3 / NUMA 5..7), assign the upper 3 full
        # NUMA domains (24-95 on S0, 120-191 on S1) while keeping threads=t
        # (OMP_THREAD_LIMIT=64) and mem_policy (--localalloc or --interleave=1-3/5-7).
        use_numa_headroom = (cores_per_socket - cores_per_numa) >= t and cores_per_numa > 0
        for s in range(n_sockets):
            sock_base = s * cores_per_socket
            if use_numa_headroom:
                cpu_start = sock_base + cores_per_numa
                cpu_end = sock_base + cores_per_socket - 1
            else:
                cpu_start = sock_base
                cpu_end = sock_base + t - 1
            ccd = cpu_start // ccd_size
            numa_node = ccd // ccds_per_numa
            socket = ccd // ccds_per_socket
            if (cpu_end // cores_per_socket) != socket:
                raise ValueError(
                    f"Socket-isolated slot {s} ({cpu_start}-{cpu_end}) straddles sockets"
                )
            out.append(
                SlotSpec(
                    slot_id=s,
                    mode="cpu",
                    cpu_start=cpu_start,
                    cpu_end=cpu_end,
                    threads=t,
                    ccd=ccd,
                    ccd_half=None,
                    numa_node=numa_node,
                    socket=socket,
                    gpu_id=None,
                    numa_nodes=_numa_span(cpu_start, cpu_end, cores_per_numa),
                    mem_policy=mem_policy,
                )
            )
        return out

    if ccd_stride is not None:
        stride_ccds = int(ccd_stride)
        if stride_ccds < 1 or n_ccds % stride_ccds != 0 or t > stride_ccds * ccd_size:
            raise ValueError(
                f"Invalid ccd_stride={stride_ccds} for threads_per_run={t}, n_ccds={n_ccds}, ccd_size={ccd_size}"
            )
        n_slots = n_ccds // stride_ccds
        for s in range(n_slots):
            ccd = s * stride_ccds
            cpu_start = ccd * ccd_size
            cpu_end = cpu_start + t - 1
            numa_node = ccd // ccds_per_numa
            socket = ccd // ccds_per_socket
            if socket_isolated and (cpu_end // (ccds_per_socket * ccd_size)) != socket:
                raise ValueError(
                    f"Socket-isolated slot {s} ({cpu_start}-{cpu_end}) straddles sockets"
                )
            out.append(
                SlotSpec(
                    slot_id=s,
                    mode="cpu",
                    cpu_start=cpu_start,
                    cpu_end=cpu_end,
                    threads=t,
                    ccd=ccd,
                    ccd_half=None,
                    numa_node=numa_node,
                    socket=socket,
                    gpu_id=None,
                    numa_nodes=_numa_span(cpu_start, cpu_end, cores_per_numa_all),
                    mem_policy=mem_policy,
                )
            )
        return out

    if t > ccd_size:
        if t % ccd_size != 0 or total_cores % t != 0:
            raise ValueError(
                f"Multi-CCD threads_per_run={t} must be a multiple of ccd_size={ccd_size} "
                f"and divide total_cores={total_cores}"
            )
        n_slots = total_cores // t
        for s in range(n_slots):
            cpu_start = s * t
            cpu_end = cpu_start + t - 1
            ccd = cpu_start // ccd_size
            numa_node = ccd // ccds_per_numa
            socket = ccd // ccds_per_socket
            out.append(
                SlotSpec(
                    slot_id=s,
                    mode="cpu",
                    cpu_start=cpu_start,
                    cpu_end=cpu_end,
                    threads=t,
                    ccd=ccd,
                    ccd_half=None,
                    numa_node=numa_node,
                    socket=socket,
                    gpu_id=None,
                    numa_nodes=_numa_span(cpu_start, cpu_end, cores_per_numa_all),
                    mem_policy=mem_policy,
                )
            )
        return out

    if ccd_size % t != 0 or total_cores % t != 0:
        raise ValueError(
            f"threads_per_run={t} must divide ccd_size={ccd_size} and total_cores={total_cores}"
        )
    slots_per_ccd = ccd_size // t
    n_slots = total_cores // t
    for s in range(n_slots):
        cpu_start = s * t
        cpu_end = cpu_start + t - 1
        ccd = cpu_start // ccd_size
        ccd_half = (s % slots_per_ccd) if slots_per_ccd > 1 else None
        numa_node = ccd // ccds_per_numa
        socket = ccd // ccds_per_socket
        out.append(
            SlotSpec(
                slot_id=s,
                mode="cpu",
                cpu_start=cpu_start,
                cpu_end=cpu_end,
                threads=t,
                ccd=ccd,
                ccd_half=ccd_half,
                numa_node=numa_node,
                socket=socket,
                gpu_id=None,
                numa_nodes=_numa_span(cpu_start, cpu_end, cores_per_numa_all),
                mem_policy=mem_policy,
            )
        )
    return out


def build_gpu_pinning_map(
    n_gpus: int = TAMIA_N_GPUS,
    *,
    total_cores: int = TAMIA_TOTAL_CORES,
) -> list[SlotSpec]:
    """Build deterministic GPU+CPU pinning slots for a whole TamIA 4x H100 node.

    4 slots/node: GPU ``g`` pinned to CPU cores ``12g..12g+11`` (Socket 0 owns
    GPUs 0-1 / cores 0-23; Socket 1 owns GPUs 2-3 / cores 24-47).
    """
    ng = int(n_gpus)
    if ng < 1 or total_cores % ng != 0:
        raise ValueError(f"n_gpus={ng} must evenly divide total_cores={total_cores}")
    cpus_per_gpu = total_cores // ng
    gpus_per_socket = max(1, ng // 2)
    out: list[SlotSpec] = []
    for g in range(ng):
        cpu_start = g * cpus_per_gpu
        cpu_end = cpu_start + cpus_per_gpu - 1
        socket = g // gpus_per_socket
        out.append(
            SlotSpec(
                slot_id=g,
                mode="gpu",
                cpu_start=cpu_start,
                cpu_end=cpu_end,
                threads=cpus_per_gpu,
                ccd=None,
                ccd_half=None,
                numa_node=socket,
                socket=socket,
                gpu_id=g,
            )
        )
    return out


def default_rotation_stride(n_slots: int) -> int:
    """Return a coprime rotation stride for ``n_slots`` so rounds visit distinct slots/NUMA."""
    if n_slots <= 1:
        return 1
    if n_slots in (3, 4):
        return 1
    if n_slots == 8:
        return 3  # coprime to 8; hops across NUMA domains and both sockets on fir (1-per-NUMA)
    if n_slots == 24:
        return 5  # coprime to 24 and 3 (hops across both CCDs and NUMA domains)
    if n_slots == 48:
        return 7  # coprime to 48 and 6 (hops across CCD halves and NUMA domains)
    cand = max(1, n_slots // 5)
    while math.gcd(cand, n_slots) != 1:
        cand += 1
    return cand


def rotated_slot_index(
    base_index: int,
    round_idx: int,
    n_slots: int,
    stride: int | None = None,
) -> int:
    """Map ``(base_index, round_idx)`` to a rotated slot in ``[0, n_slots)``."""
    if n_slots < 1:
        raise ValueError("n_slots must be >= 1")
    step = default_rotation_stride(n_slots) if stride is None else int(stride)
    return (int(base_index) + int(round_idx) * step) % int(n_slots)


def assign_rotated_waves(
    tasks: Sequence[dict[str, Any]],
    n_slots: int,
    *,
    stride: int | None = None,
) -> list[list[dict[str, Any]]]:
    """Pack tasks into waves of <= ``n_slots`` concurrent runs with rotated slot assignment.

    Each input task dict may specify:
      - ``round_idx`` (int, default 0): rotation round index
      - ``impl_idx`` (int, optional): implementation ordinal for rotation
      - ``slot_id`` (int, optional): explicit fixed slot override

    Within each round, tasks are grouped into waves where no two tasks share a
    slot, and ``slot_id`` rotates across rounds by ``default_rotation_stride(n_slots)``.
    """
    if n_slots < 1:
        raise ValueError("n_slots must be >= 1")
    by_round: dict[int, list[dict[str, Any]]] = {}
    for idx, t in enumerate(tasks):
        r = int(t.get("round_idx", 0))
        by_round.setdefault(r, []).append({**t, "_orig_idx": idx})

    waves: list[list[dict[str, Any]]] = []
    for r in sorted(by_round.keys()):
        r_tasks = by_round[r]
        # Pack into consecutive waves of up to n_slots tasks.
        for w_start in range(0, len(r_tasks), n_slots):
            chunk = r_tasks[w_start : w_start + n_slots]
            wave_idx = w_start // n_slots
            used: set[int] = set()
            wave: list[dict[str, Any]] = []
            for local_pos, item in enumerate(chunk):
                if item.get("slot_id") is not None:
                    slot = int(item["slot_id"]) % n_slots
                else:
                    base = int(item.get("impl_idx", local_pos)) + wave_idx
                    slot = rotated_slot_index(base, r, n_slots, stride=stride)
                # Resolve any collision deterministically within the wave.
                while slot in used:
                    slot = (slot + 1) % n_slots
                used.add(slot)
                rec = {k: v for k, v in item.items() if k != "_orig_idx"}
                rec["round_idx"] = r
                rec["wave_idx"] = len(waves)
                rec["slot_id"] = slot
                wave.append(rec)
            waves.append(wave)
    return waves


def build_pin_prefix(
    slot: SlotSpec,
    *,
    has_numactl: bool | None = None,
    has_taskset: bool | None = None,
) -> list[str]:
    """Return the OS pinning prefix for ``slot`` (numactl/taskset)."""
    if has_numactl is None:
        has_numactl = shutil.which("numactl") is not None
    if has_taskset is None:
        has_taskset = shutil.which("taskset") is not None
    if slot.mode == "cpu" and has_numactl:
        if slot.mem_policy == "interleave" and slot.numa_nodes:
            return ["numactl", f"--physcpubind={slot.cpu_range}", f"--interleave={slot.numa_nodes}"]
        return ["numactl", f"--physcpubind={slot.cpu_range}", "--localalloc"]
    if has_taskset:
        return ["taskset", "-c", slot.cpu_range]
    return []


def build_slot_env(
    slot: SlotSpec,
    base_env: Mapping[str, str],
    *,
    tmp_root: Path,
    extra_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Construct isolated per-slot environment variables (caches, GPU visibility, threads)."""
    env = dict(base_env)
    slot_tmp = tmp_root / f"packed_{slot.mode}_slot_{slot.slot_id:02d}"
    cache_root = slot_tmp / "cache"
    for sub in ("tmp", "xdg", "share", "pip", "jax", "triton", "torch", "torchinductor", "mpl"):
        (cache_root / sub).mkdir(parents=True, exist_ok=True)

    env["TMPDIR"] = str(cache_root / "tmp")
    env["XDG_CACHE_HOME"] = str(cache_root / "xdg")
    env["XDG_DATA_HOME"] = str(cache_root / "share")
    env["PIP_CACHE_DIR"] = str(cache_root / "pip")
    if slot.mode == "gpu":
        env.pop("JAX_COMPILATION_CACHE_DIR", None)
    else:
        env["JAX_COMPILATION_CACHE_DIR"] = str(cache_root / "jax")
    env["TRITON_CACHE_DIR"] = str(cache_root / "triton")
    env["TORCH_HOME"] = str(cache_root / "torch")
    env["TORCHINDUCTOR_CACHE_DIR"] = str(cache_root / "torchinductor")
    env["MPLCONFIGDIR"] = str(cache_root / "mpl")

    env["AMICA_PACKED_SLOT_ID"] = str(slot.slot_id)
    env["AMICA_PACKED_CPU_RANGE"] = slot.cpu_range
    if slot.socket is not None:
        env["AMICA_PACKED_SOCKET"] = str(slot.socket)
    env["AMICA_PACKED_MODE"] = slot.mode
    if slot.mode == "cpu":
        env["AMICA_PACKED_NUMA_POLICY"] = slot.mem_policy
        if slot.numa_nodes is not None:
            env["AMICA_PACKED_NUMA_NODES"] = slot.numa_nodes

    if slot.mode == "cpu":
        t_str = str(slot.threads)
        env["AMICA_THREADS"] = t_str
        for var in (
            "OMP_NUM_THREADS",
            "OMP_THREAD_LIMIT",
            "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
            "BLIS_NUM_THREADS",
            "FLEXIBLAS_NUM_THREADS",
            "PJRT_NPROC",
            "NPROC",
            "EIGEN_NUM_THREADS",
        ):
            env[var] = t_str
        env.setdefault("JAX_PLATFORMS", "cpu")
        xla_cpu_flags = (
            f"--xla_cpu_multi_thread_eigen=true "
            f"intra_op_parallelism_threads={t_str} "
            f"--xla_force_host_platform_device_count=1"
        )
        env["XLA_FLAGS"] = xla_cpu_flags
    else:
        assert slot.gpu_id is not None
        env["CUDA_VISIBLE_DEVICES"] = str(slot.gpu_id)
        env["AMICA_PACKED_GPU_ID"] = str(slot.gpu_id)
        # Mandatory JAX GPU memory discipline on TamIA packed nodes.
        env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
        # Conservative host BLAS thread cap (12 CPUs/GPU dedicated to this slot).
        host_t = str(env.get("AMICA_GPU_HOST_THREADS", "1"))
        for var in (
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "BLIS_NUM_THREADS",
            "FLEXIBLAS_NUM_THREADS",
        ):
            env[var] = host_t

    if extra_env:
        for k, v in extra_env.items():
            env[str(k)] = str(v)
    return env


def _soak_command(mode: str, python_exe: str) -> list[str]:
    """Lightweight CPU or GPU matched background soak used to keep full-node load constant."""
    if mode == "cpu":
        code = (
            "import signal, sys, numpy as np\n"
            "signal.signal(signal.SIGTERM, lambda *a: sys.exit(0))\n"
            "A = np.ones((512, 512), dtype=np.float64)\n"
            "B = np.ones((512, 512), dtype=np.float64)\n"
            "while True:\n"
            "    C = A @ B\n"
            "    A[0, 0] = float(C[0, 0]) * 1e-12 + 1.0\n"
        )
        return [python_exe, "-c", code]
    code = (
        "import signal, sys\n"
        "signal.signal(signal.SIGTERM, lambda *a: sys.exit(0))\n"
        "try:\n"
        "    import torch\n"
        "    if torch.cuda.is_available():\n"
        "        a = torch.randn((2048, 2048), dtype=torch.float64, device='cuda')\n"
        "        b = torch.randn((2048, 2048), dtype=torch.float64, device='cuda')\n"
        "        while True:\n"
        "            c = a @ b\n"
        "            torch.cuda.synchronize()\n"
        "except Exception:\n"
        "    import time\n"
        "    while True:\n"
        "        time.sleep(0.2)\n"
    )
    return [python_exe, "-c", code]


def _pgid_alive(pgid: int) -> bool:
    """Return True if any process in POSIX process group ``pgid`` still exists."""
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _terminate_procs(
    procs: Sequence[subprocess.Popen],
    *,
    term_timeout_s: float = 5.0,
    kill_timeout_s: float = 10.0,
) -> None:
    """Terminate processes and their ENTIRE process groups (SIGTERM -> SIGKILL) and wait until gone.

    Every task, peer, and soak filler MUST be spawned with ``start_new_session=True`` so
    ``pgid == p.pid`` isolates its entire descendant tree (e.g., ``/usr/bin/time -v`` ->
    ``python`` or ``mpirun`` -> ``amica17``). Polling ``os.killpg(pgid, 0)`` until
    ``ProcessLookupError`` (ESRCH) guarantees no orphaned grandchild survives into the
    next wave or ``alone`` round.
    """
    if not procs:
        return

    pgids: list[tuple[subprocess.Popen, int]] = []
    for p in procs:
        # When spawned with start_new_session=True, pgid == p.pid even after direct child exits.
        pgid = int(p.pid)
        try:
            pgid = os.getpgid(p.pid)
        except ProcessLookupError:
            pass
        except OSError:
            pass
        pgids.append((p, pgid))

    # 1. Send SIGTERM to every process group (fallback to p.terminate on non-POSIX).
    for p, pgid in pgids:
        try:
            os.killpg(pgid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        except (OSError, AttributeError):
            if p.poll() is None:
                try:
                    p.terminate()
                except OSError:
                    pass

    # 2. Wait up to term_timeout_s for all direct children AND process groups to exit.
    deadline = time.monotonic() + float(term_timeout_s)
    while time.monotonic() < deadline:
        any_alive = False
        for p, pgid in pgids:
            if p.poll() is None:
                try:
                    p.wait(timeout=0.05)
                except subprocess.TimeoutExpired:
                    any_alive = True
            if _pgid_alive(pgid):
                any_alive = True
        if not any_alive:
            return
        time.sleep(0.05)

    # 3. Escalate to SIGKILL on any surviving process group or direct child.
    for p, pgid in pgids:
        if p.poll() is None or _pgid_alive(pgid):
            try:
                os.killpg(pgid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            except (OSError, AttributeError):
                try:
                    p.kill()
                except OSError:
                    pass

    # 4. Reap every direct child and poll killpg(pgid, 0) until zero descendants remain.
    kill_deadline = time.monotonic() + float(kill_timeout_s)
    while True:
        still_alive: list[int] = []
        for p, pgid in pgids:
            if p.poll() is None:
                try:
                    p.wait(timeout=0.1)
                except subprocess.TimeoutExpired:
                    still_alive.append(pgid)
                    continue
            if _pgid_alive(pgid):
                still_alive.append(pgid)
        if not still_alive:
            return
        if time.monotonic() >= kill_deadline:
            raise RuntimeError(
                f"_terminate_procs: process group(s) {sorted(set(still_alive))} still alive "
                f"after SIGKILL + {kill_timeout_s}s wait"
            )
        time.sleep(0.05)


def run_packed_pool(
    tasks: Sequence[dict[str, Any]],
    slots: Sequence[SlotSpec],
    *,
    tmp_root: Path,
    log_dir: Path,
    fill_idle_slots: bool = False,
    soak_python: str | None = None,
    dry_run: bool = False,
    stride: int | None = None,
) -> dict[str, Any]:
    """Execute ``tasks`` continuously across ``slots`` (work-stealing pool without wave barriers).

    Eliminates straggler wave-barrier idle time (critical for heterogeneous block-size
    sweeps on TamIA's 3-hour ``gpubase_bynode_b1`` cap) while preserving deterministic
    implementation <-> slot rotation (via preferred rotated slot order) and full-node
    load (soak workers only run on drained slots once the pending queue is empty).
    """
    n_slots = len(slots)
    slot_by_id = {s.slot_id: s for s in slots}
    log_dir.mkdir(parents=True, exist_ok=True)
    tmp_root.mkdir(parents=True, exist_ok=True)
    soak_py = soak_python or sys.executable
    mode = slots[0].mode if slots else "cpu"
    pin_cache = {s.slot_id: build_pin_prefix(s) for s in slots}
    step = default_rotation_stride(n_slots) if stride is None else int(stride)

    # Pre-compute each task's preferred rotated slot.
    pending: list[dict[str, Any]] = []
    for idx, t in enumerate(tasks):
        r = int(t.get("round_idx", 0))
        if t.get("slot_id") is not None:
            pref = int(t["slot_id"]) % n_slots
        else:
            base = int(t.get("impl_idx", idx))
            pref = rotated_slot_index(base, r, n_slots, stride=step)
        pending.append({**t, "_pref_slot": pref, "round_idx": r})

    def _pop_for_slot(slot_id: int) -> dict[str, Any] | None:
        if not pending:
            return None
        for i, item in enumerate(pending):
            if item["_pref_slot"] == slot_id:
                return pending.pop(i)
        return pending.pop(0)

    records: list[dict[str, Any]] = []
    any_failed = False

    if dry_run:
        cursor = 0
        while pending:
            slot = slots[cursor % n_slots]
            item = _pop_for_slot(slot.slot_id)
            assert item is not None
            records.append(
                {
                    "task_id": item.get("task_id", f"pool_{cursor}_s{slot.slot_id}"),
                    "impl": item.get("impl"),
                    "round_idx": item["round_idx"],
                    "wave_idx": cursor // n_slots,
                    "slot_id": slot.slot_id,
                    "cpu_range": slot.cpu_range,
                    "ccd": slot.ccd,
                    "ccd_half": slot.ccd_half,
                    "numa_node": slot.numa_node,
                    "socket": slot.socket,
                    "gpu_id": slot.gpu_id,
                    "cmd": list(pin_cache[slot.slot_id]) + list(item["cmd"]),
                    "concurrent_slots_at_start": n_slots if fill_idle_slots else min(n_slots, len(tasks)),
                    "soak_slots_used": max(0, n_slots - len(tasks)) if fill_idle_slots else 0,
                    "dry_run": True,
                    "returncode": 0,
                }
            )
            cursor += 1
        return {
            "hostname": platform.node(),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "mode": mode,
            "schedule": "pool",
            "n_slots": n_slots,
            "fill_idle_slots": bool(fill_idle_slots),
            "rotation_stride": step,
            "pinning_map": [asdict(s) for s in slots],
            "n_waves": math.ceil(len(records) / max(1, n_slots)),
            "n_tasks": len(records),
            "any_failed": False,
            "tasks": records,
        }

    active: dict[int, tuple[dict[str, Any], SlotSpec, subprocess.Popen, float, str, Path, Path, Any, Any, int]] = {}
    soak_procs: list[subprocess.Popen] = []
    launch_seq = 0

    def _launch_on_slot(slot: SlotSpec, item: dict[str, Any]) -> None:
        nonlocal launch_seq
        tid = str(item.get("task_id", f"p{launch_seq}_s{slot.slot_id}"))
        safe_tid = "".join(c if (c.isalnum() or c in "-_.") else "_" for c in tid)
        out_log = log_dir / f"{safe_tid}_slot{slot.slot_id:02d}.out"
        err_log = log_dir / f"{safe_tid}_slot{slot.slot_id:02d}.err"
        s_env = build_slot_env(slot, os.environ, tmp_root=tmp_root, extra_env=item.get("env"))
        full_cmd = list(pin_cache[slot.slot_id]) + list(item["cmd"])
        fout = open(out_log, "w", encoding="utf-8")
        ferr = open(err_log, "w", encoding="utf-8")
        t0_utc = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        t0 = time.perf_counter()
        proc = subprocess.Popen(
            full_cmd,
            env=s_env,
            stdout=fout,
            stderr=ferr,
            cwd=item.get("cwd"),
            start_new_session=True,
        )
        start_conc = len(active) + 1 + len(soak_procs)
        active[slot.slot_id] = (item, slot, proc, t0, t0_utc, out_log, err_log, fout, ferr, start_conc)
        launch_seq += 1

    try:
        # Initial fill of all slots; soak any immediately idle slots if len(tasks) < n_slots.
        unassigned: list[SlotSpec] = []
        for s in slots:
            item = _pop_for_slot(s.slot_id)
            if item is not None:
                _launch_on_slot(s, item)
            else:
                unassigned.append(s)
        if fill_idle_slots and unassigned and active:
            soak_base_cmd = _soak_command(mode, soak_py)
            for s in unassigned:
                s_env = build_slot_env(s, os.environ, tmp_root=tmp_root)
                p = subprocess.Popen(
                    list(pin_cache[s.slot_id]) + soak_base_cmd,
                    env=s_env,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    start_new_session=True,
                )
                soak_procs.append(p)

        while active:
            done_slots: list[int] = []
            for sid, tup in active.items():
                item, slot, proc, t0, t0_utc, out_log, err_log, fout, ferr, start_conc = tup
                rc = proc.poll()
                if rc is not None:
                    wall_s = time.perf_counter() - t0
                    t1_utc = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
                    fout.close()
                    ferr.close()
                    end_conc = len(active) + len(soak_procs)
                    if rc != 0:
                        any_failed = True
                    records.append(
                        {
                            "task_id": item.get("task_id", f"s{slot.slot_id}"),
                            "impl": item.get("impl"),
                            "round_idx": item["round_idx"],
                            "wave_idx": 0,
                            "slot_id": slot.slot_id,
                            "cpu_range": slot.cpu_range,
                            "ccd": slot.ccd,
                            "ccd_half": slot.ccd_half,
                            "numa_node": slot.numa_node,
                            "socket": slot.socket,
                            "gpu_id": slot.gpu_id,
                            "concurrent_slots_at_start": max(start_conc, end_conc),
                            "concurrent_slots_at_end": end_conc,
                            "soak_slots_used": len(soak_procs),
                            "start_utc": t0_utc,
                            "end_utc": t1_utc,
                            "wall_s": round(wall_s, 4),
                            "returncode": int(rc),
                            "stdout_log": str(out_log),
                            "stderr_log": str(err_log),
                        }
                    )
                    done_slots.append(sid)
            for sid in done_slots:
                _, slot, *_ = active.pop(sid)
                nxt = _pop_for_slot(slot.slot_id)
                if nxt is not None:
                    _launch_on_slot(slot, nxt)
                elif fill_idle_slots and active:
                    s_env = build_slot_env(slot, os.environ, tmp_root=tmp_root)
                    p = subprocess.Popen(
                        list(pin_cache[slot.slot_id]) + _soak_command(mode, soak_py),
                        env=s_env,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        start_new_session=True,
                    )
                    soak_procs.append(p)
            if active:
                time.sleep(0.2)
    finally:
        active_procs = [tup[2] for tup in active.values()]
        for tup in active.values():
            for fh in (tup[7], tup[8]):
                try:
                    fh.close()
                except Exception:
                    pass
        _terminate_procs([*soak_procs, *active_procs])

    return {
        "hostname": platform.node(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "mode": mode,
        "schedule": "pool",
        "n_slots": n_slots,
        "fill_idle_slots": bool(fill_idle_slots),
        "rotation_stride": step,
        "pinning_map": [asdict(s) for s in slots],
        "n_waves": 1,
        "n_tasks": len(records),
        "any_failed": any_failed,
        "tasks": records,
    }


def run_packed_waves(
    tasks: Sequence[dict[str, Any]],
    slots: Sequence[SlotSpec],
    *,
    tmp_root: Path,
    log_dir: Path,
    fill_idle_slots: bool = False,
    soak_python: str | None = None,
    dry_run: bool = False,
    stride: int | None = None,
) -> dict[str, Any]:
    """Execute ``tasks`` in rotated packed waves across ``slots`` and return provenance manifest."""
    n_slots = len(slots)
    slot_by_id = {s.slot_id: s for s in slots}
    waves = assign_rotated_waves(tasks, n_slots, stride=stride)
    log_dir.mkdir(parents=True, exist_ok=True)
    tmp_root.mkdir(parents=True, exist_ok=True)

    soak_py = soak_python or sys.executable
    mode = slots[0].mode if slots else "cpu"
    pin_cache = {
        s.slot_id: build_pin_prefix(s)
        for s in slots
    }

    records: list[dict[str, Any]] = []
    any_failed = False

    for w_idx, wave in enumerate(waves):
        wave_slot_ids = {int(t["slot_id"]) for t in wave}
        idle_slots = [s for s in slots if s.slot_id not in wave_slot_ids]
        soak_procs: list[subprocess.Popen] = []

        if dry_run:
            for t in wave:
                slot = slot_by_id[int(t["slot_id"])]
                records.append(
                    {
                        "task_id": t.get("task_id", f"w{w_idx}_s{slot.slot_id}"),
                        "impl": t.get("impl"),
                        "round_idx": t["round_idx"],
                        "wave_idx": w_idx,
                        "slot_id": slot.slot_id,
                        "cpu_range": slot.cpu_range,
                        "ccd": slot.ccd,
                        "ccd_half": slot.ccd_half,
                        "numa_node": slot.numa_node,
                        "socket": slot.socket,
                        "gpu_id": slot.gpu_id,
                        "cmd": list(pin_cache[slot.slot_id]) + list(t["cmd"]),
                        "concurrent_slots_at_start": n_slots if fill_idle_slots else len(wave),
                        "soak_slots_used": len(idle_slots) if fill_idle_slots else 0,
                        "dry_run": True,
                        "returncode": 0,
                    }
                )
            continue

        active: dict[int, tuple[dict[str, Any], SlotSpec, subprocess.Popen, float, str, Path, Path, Any, Any]] = {}
        try:
            # Start soak workers on unassigned slots BEFORE timed wave launch so node load is steady.
            if fill_idle_slots and idle_slots:
                soak_base_cmd = _soak_command(mode, soak_py)
                for s in idle_slots:
                    s_env = build_slot_env(s, os.environ, tmp_root=tmp_root)
                    p = subprocess.Popen(
                        list(pin_cache[s.slot_id]) + soak_base_cmd,
                        env=s_env,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        start_new_session=True,
                    )
                    soak_procs.append(p)
                time.sleep(0.5)

            start_concurrency = len(wave) + len(soak_procs)
            for t in wave:
                slot = slot_by_id[int(t["slot_id"])]
                tid = str(t.get("task_id", f"w{w_idx}_s{slot.slot_id}"))
                safe_tid = "".join(c if (c.isalnum() or c in "-_.") else "_" for c in tid)
                out_log = log_dir / f"{safe_tid}_slot{slot.slot_id:02d}.out"
                err_log = log_dir / f"{safe_tid}_slot{slot.slot_id:02d}.err"
                s_env = build_slot_env(slot, os.environ, tmp_root=tmp_root, extra_env=t.get("env"))
                full_cmd = list(pin_cache[slot.slot_id]) + list(t["cmd"])
                fout = open(out_log, "w", encoding="utf-8")
                ferr = open(err_log, "w", encoding="utf-8")
                t0_utc = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
                t0 = time.perf_counter()
                proc = subprocess.Popen(
                    full_cmd,
                    env=s_env,
                    stdout=fout,
                    stderr=ferr,
                    cwd=t.get("cwd"),
                    start_new_session=True,
                )
                active[slot.slot_id] = (t, slot, proc, t0, t0_utc, out_log, err_log, fout, ferr)

            # Poll until every timed task in this wave finishes; optionally keep finished slots soaked.
            while active:
                done_slots: list[int] = []
                for sid, tup in active.items():
                    t, slot, proc, t0, t0_utc, out_log, err_log, fout, ferr = tup
                    rc = proc.poll()
                    if rc is not None:
                        wall_s = time.perf_counter() - t0
                        t1_utc = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
                        fout.close()
                        ferr.close()
                        end_concurrency = len(active) + len(soak_procs)
                        if rc != 0:
                            any_failed = True
                        records.append(
                            {
                                "task_id": t.get("task_id", f"w{w_idx}_s{slot.slot_id}"),
                                "impl": t.get("impl"),
                                "round_idx": t["round_idx"],
                                "wave_idx": w_idx,
                                "slot_id": slot.slot_id,
                                "cpu_range": slot.cpu_range,
                                "ccd": slot.ccd,
                                "ccd_half": slot.ccd_half,
                                "numa_node": slot.numa_node,
                                "socket": slot.socket,
                                "gpu_id": slot.gpu_id,
                                "concurrent_slots_at_start": start_concurrency,
                                "concurrent_slots_at_end": end_concurrency,
                                "soak_slots_used": len(soak_procs),
                                "start_utc": t0_utc,
                                "end_utc": t1_utc,
                                "wall_s": round(wall_s, 4),
                                "returncode": int(rc),
                                "stdout_log": str(out_log),
                                "stderr_log": str(err_log),
                            }
                        )
                        done_slots.append(sid)
                for sid in done_slots:
                    _, slot, *_ = active.pop(sid)
                    # Keep the finished slot loaded if other timed tasks in this wave are still running.
                    if fill_idle_slots and active:
                        s_env = build_slot_env(slot, os.environ, tmp_root=tmp_root)
                        p = subprocess.Popen(
                            list(pin_cache[slot.slot_id]) + _soak_command(mode, soak_py),
                            env=s_env,
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                            start_new_session=True,
                        )
                        soak_procs.append(p)
                if active:
                    time.sleep(0.2)
        finally:
            active_procs = [tup[2] for tup in active.values()]
            for tup in active.values():
                for fh in (tup[7], tup[8]):
                    try:
                        fh.close()
                    except Exception:
                        pass
            _terminate_procs([*soak_procs, *active_procs])

    return {
        "hostname": platform.node(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "mode": mode,
        "n_slots": n_slots,
        "fill_idle_slots": bool(fill_idle_slots),
        "rotation_stride": default_rotation_stride(n_slots) if stride is None else int(stride),
        "pinning_map": [asdict(s) for s in slots],
        "n_waves": len(waves),
        "n_tasks": len(records),
        "any_failed": any_failed,
        "tasks": records,
    }


def format_layout_table(slots: Sequence[SlotSpec]) -> str:
    lines = []
    if slots and slots[0].mode == "cpu":
        lines.append("slot | cores   | threads | ccd | half | numa | socket")
        lines.append("-----+---------+---------+-----+------+------+-------")
        for s in slots:
            half = "-" if s.ccd_half is None else str(s.ccd_half)
            lines.append(
                f"{s.slot_id:4d} | {s.cpu_range:7s} | {s.threads:7d} | "
                f"{s.ccd:3d} | {half:4s} | {s.numa_node:4d} | {s.socket:6d}"
            )
    else:
        lines.append("slot | gpu | cores | cpus | socket")
        lines.append("-----+-----+-------+------+-------")
        for s in slots:
            lines.append(
                f"{s.slot_id:4d} | {s.gpu_id:3d} | {s.cpu_range:5s} | "
                f"{s.threads:4d} | {s.socket:6d}"
            )
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="Whole-node packed batch runner (fir CPU / TamIA GPU)")
    ap.add_argument("--mode", choices=("cpu", "gpu"), required=True)
    ap.add_argument("--threads", type=int, default=8,
                    help="CPU threads per run (64=8 CCDs, 8=1 CCD, 4=half CCD, 1 with --ccd-stride 1=1/CCD)")
    ap.add_argument("--ccd-stride", type=int, default=None,
                    help="Optional CCD stride per CPU slot (e.g. 1 with --threads 1 -> 24 slots, 1 core/CCD)")
    ap.add_argument("--socket-isolated", action="store_true",
                    help="Place 1 CPU slot per physical socket (e.g. --threads 64 -> 24-95 on S0, 120-191 on S1)")
    ap.add_argument("--numa-policy", choices=("localalloc", "interleave"), default="localalloc",
                    help="NUMA memory policy for CPU numactl wrapper (default: localalloc; interleave spans each slot's NUMA domains)")
    ap.add_argument("--total-cores", type=int, default=None)
    ap.add_argument("--ccd-size", type=int, default=FIR_CCD_SIZE)
    ap.add_argument("--n-gpus", type=int, default=TAMIA_N_GPUS)
    ap.add_argument("--manifest", type=Path, help="Input JSON list of task dicts")
    ap.add_argument("--warmup-manifest", type=Path, default=None,
                    help="Optional JSON list of untimed warm-up tasks run once per impl before --manifest (AMICA_IS_WARMUP=1)")
    ap.add_argument("--out-manifest", type=Path, help="Output batch provenance JSON path")
    ap.add_argument("--log-dir", type=Path, default=None)
    ap.add_argument("--tmp-root", type=Path, default=None)
    ap.add_argument("--fill-idle-slots", action="store_true")
    ap.add_argument("--soak-python", type=str, default=None)
    ap.add_argument("--stride", type=int, default=None)
    ap.add_argument("--schedule", choices=("waves", "pool"), default="waves",
                    help="waves=barrier-synchronized rounds; pool=continuous work-stealing across slots")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--print-layout", action="store_true")
    args = ap.parse_args()

    if args.mode == "cpu":
        slots = build_cpu_pinning_map(
            threads_per_run=args.threads,
            total_cores=args.total_cores or FIR_TOTAL_CORES,
            ccd_size=args.ccd_size,
            ccd_stride=args.ccd_stride,
            socket_isolated=args.socket_isolated,
            mem_policy=args.numa_policy,
        )
    else:
        slots = build_gpu_pinning_map(
            n_gpus=args.n_gpus,
            total_cores=args.total_cores or TAMIA_TOTAL_CORES,
        )

    if args.print_layout:
        print(format_layout_table(slots))
        return 0

    if not args.manifest:
        ap.error("--manifest is required unless --print-layout is passed")

    tasks = json.loads(args.manifest.read_text(encoding="utf-8"))
    if not isinstance(tasks, list):
        raise ValueError("manifest JSON must be a list of task objects")

    tmp_root = args.tmp_root or Path(os.environ.get("SLURM_TMPDIR") or tempfile.gettempdir()) / "packed_slots"
    log_dir = args.log_dir or (args.out_manifest.parent / "slot_logs" if args.out_manifest else tmp_root / "logs")

    warmup_summary = None
    if args.warmup_manifest is not None:
        raw_warmup = json.loads(args.warmup_manifest.read_text(encoding="utf-8"))
        if not isinstance(raw_warmup, list):
            raise ValueError("warmup manifest JSON must be a list of task objects")
        warmup_tasks = []
        for wt in raw_warmup:
            wt_copy = dict(wt)
            wt_env = dict(wt_copy.get("env") or {})
            wt_env["AMICA_IS_WARMUP"] = "1"
            wt_copy["env"] = wt_env
            wt_copy["is_warmup"] = True
            warmup_tasks.append(wt_copy)
        warmup_summary = run_packed_waves(
            warmup_tasks,
            slots,
            tmp_root=tmp_root / "warmup",
            log_dir=log_dir / "warmup",
            fill_idle_slots=False,
            soak_python=args.soak_python,
            dry_run=args.dry_run,
            stride=args.stride,
        )
        print(
            f"[packed_node_runner] warmup mode={warmup_summary['mode']} slots={warmup_summary['n_slots']} "
            f"tasks={warmup_summary['n_tasks']} failed={warmup_summary['any_failed']}"
        )
        if warmup_summary["any_failed"] and not args.dry_run:
            if args.out_manifest:
                args.out_manifest.parent.mkdir(parents=True, exist_ok=True)
                args.out_manifest.write_text(
                    json.dumps({"warmup": warmup_summary, "any_failed": True, "tasks": []}, indent=2),
                    encoding="utf-8",
                )
            return 1

    runner_fn = run_packed_pool if args.schedule == "pool" else run_packed_waves
    summary = runner_fn(
        tasks,
        slots,
        tmp_root=tmp_root,
        log_dir=log_dir,
        fill_idle_slots=args.fill_idle_slots,
        soak_python=args.soak_python,
        dry_run=args.dry_run,
        stride=args.stride,
    )
    if warmup_summary is not None:
        summary["warmup"] = warmup_summary
    if args.out_manifest:
        args.out_manifest.parent.mkdir(parents=True, exist_ok=True)
        args.out_manifest.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[packed_node_runner] mode={summary['mode']} slots={summary['n_slots']} "
        f"waves={summary['n_waves']} tasks={summary['n_tasks']} failed={summary['any_failed']}"
    )
    return 1 if summary["any_failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
