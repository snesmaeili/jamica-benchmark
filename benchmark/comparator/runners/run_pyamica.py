"""Runner for DerAndereJohannes/pyamica (PyTorch).

Pyamica's AMICA accepts (T, n_components) tensors and applies its own
sphering when do_sphere=True. Our orchestrator pre-PCA-projects, so we
pass do_sphere=False and feed already-whitened data.

Timing boundary (Decision 5 / R1-09): host-to-device transfer ``Xt_cpu.to(device)``
occurs INSIDE ``t0..elapsed`` alongside ``model.fit(Xt)`` and
``torch.cuda.synchronize()``, matching all other GPU runners.

CPU threading cap (fair-comparison protocol): upstream ``pyamica/_core.py:916``
unconditionally executes ``torch.set_num_threads(_physical_core_count())`` inside
``AMICA.fit()`` on CPU, attempting to expand OpenMP to the node's full physical
core count (e.g. 192 on fir). Calling ``configure_cpu_threads(for_jax=False)``
BEFORE importing ``torch`` sets ``OMP_THREAD_LIMIT=T`` (OpenMP ``thread-limit-var``
hard ceiling read by ``libgomp.so.1`` at load time) alongside ``OMP_NUM_THREADS=T``
and ``FLEXIBLAS_NUM_THREADS=T``, capping ``pyamica`` to ``T`` active threads
without modifying upstream ``pyamica`` (verified on fir via ``/proc/self/task``:
``threads_observed`` drops 195->7 at T=4 and 201->15 at T=8; ``threads_active_est``
matches ``T`` at 3.99 / 7.75).
"""
from __future__ import annotations

import inspect
import os
import platform
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _threads import (
    configure_cpu_threads,
    configure_torch_threads,
    format_cpu_affinity_list,
    start_thread_observer,
    stop_thread_observer,
)


def _auto_cpu_chunk_t(n_comp: int, n_mix: int, elem_bytes: int = 8) -> int:
    """Mirror pyamica/_core.py:919-921 auto-L3 CPU chunk_t (~32 MiB target)."""
    bps = 1 * int(n_comp) * int(n_mix) * int(elem_bytes)
    raw = max(256, (32 * 1024 * 1024) // max(1, bps))
    return 1 << (raw.bit_length() - 1)


def main() -> None:
    # Configure CPU thread env vars BEFORE importing numpy/torch so BLAS/OpenMP
    # thread pools initialize with the requested count.
    threads_requested = configure_cpu_threads(for_jax=False)

    import numpy as np
    import psutil
    from _common import (
        baseline_rss_gb,
        cgroup_peak_gb,
        compute_iter_timing_breakdown,
        detect_flexiblas_backend,
        detect_torch_matmul_precision,
        input_sha256,
        load_data,
        nvml_used_gb,
        package_identity,
        parse_runner_args,
        peak_rss_gb,
        start_nvml_sampler,
        stop_nvml_sampler,
        write_result,
    )

    args, cfg = parse_runner_args()
    X = load_data(args.input)  # (n_components, n_samples)
    n_comp, n_samples = X.shape
    data_sha = input_sha256(X)

    import torch
    configure_torch_threads(torch, threads_requested)
    from pyamica import AMICA

    device = os.environ.get("TORCH_DEVICE", "cpu")
    is_cuda = device == "cuda" and torch.cuda.is_available()

    # NVML post-init floor (harness-only): force the CUDA context, read whole-GPU used BEFORE
    # data/model are on device. peak - floor = pool + lazily-loaded libs + live tensors.
    _use_nvml = os.environ.get("AMICA_NVML_CROSSCHECK", "0") == "1" and device == "cuda"
    nvml_post_init_gb = None
    if _use_nvml and is_cuda:
        torch.zeros(1, device="cuda")
        torch.cuda.synchronize()
        nvml_post_init_gb = nvml_used_gb(True)

    # Keep input tensor on HOST before t0 so H2D transfer is timed inside t0..elapsed (Decision 5).
    Xt_cpu = torch.from_numpy(X.T)  # (n_samples, n_components) on CPU

    # Chunk override: env AMICA_PYAMICA_CHUNK -> cfg["chunk_t"] -> cfg["block_size"] -> None (package default).
    raw_chunk = os.environ.get("AMICA_PYAMICA_CHUNK")
    if raw_chunk is None or not str(raw_chunk).strip():
        raw_chunk = cfg.get("chunk_t")
    if raw_chunk is None or not str(raw_chunk).strip():
        raw_chunk = cfg.get("block_size")
    requested_chunk_t: int | None = None
    if raw_chunk is not None:
        _chunk_tok = str(raw_chunk).strip().lower()
        if _chunk_tok in ("full", "fullbatch"):
            requested_chunk_t = int(n_samples)
        elif _chunk_tok not in ("", "none"):
            requested_chunk_t = int(_chunk_tok)

    # Iteration-matched mode: pyamica has THREE stop families (use_min_dll, use_grad_norm, minlrate);
    # disable all so the fit runs the full max_iter.
    _disable_es = os.environ.get("AMICA_DISABLE_EARLYSTOP", "0") == "1"
    _es_kw = dict(use_min_dll=False, use_grad_norm=False, minlrate=0.0, min_nd=0.0) if _disable_es else {}
    n_mix = cfg.get("n_mix", 3)
    seed = int(cfg.get("seed", 0))
    shared_init_req = bool(cfg.get("shared_init", False))

    use_time_iters = "time_iters" in inspect.signature(AMICA.__init__).parameters
    _time_kw: dict[str, object] = {"time_iters": True} if use_time_iters else {}

    model = AMICA(
        n_components=n_comp,
        n_models=1,
        n_mix=n_mix,
        max_iter=cfg["max_iter"],
        lrate=cfg.get("lrate", 0.1),
        lrate0=cfg.get("lrate", 0.1),
        do_newton=cfg.get("do_newton", True),
        newt_start=50,
        newt_ramp=10,
        rho0=1.5,
        minrho=1.0,
        maxrho=2.0,
        rholrate=0.05,
        invsigmin=1e-8,
        invsigmax=100.0,
        do_sphere=False,
        doscaling=True,
        verbose=False,
        dtype=torch.float64,
        device=device,
        fix_init=True,
        **({"chunk_t": requested_chunk_t} if requested_chunk_t is not None else {}),
        **_time_kw,
        **_es_kw,
    )

    torch_threads_before = int(torch.get_num_threads()) if hasattr(torch, "get_num_threads") else None
    phys_cores = psutil.cpu_count(logical=False) or 1

    _nvml = start_nvml_sampler(_use_nvml)
    if is_cuda:
        torch.cuda.reset_peak_memory_stats()
    baseline = baseline_rss_gb()
    _thr_obs = start_thread_observer()
    elapsed: float | None = None
    try:
        t0 = time.perf_counter()
        Xt = Xt_cpu.to(device) if device != "cpu" else Xt_cpu
        model.fit(Xt)
        if is_cuda:
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
    finally:
        _thr_stats = stop_thread_observer(_thr_obs, fit_wall_s=elapsed)

    torch_threads_after = int(torch.get_num_threads()) if hasattr(torch, "get_num_threads") else None

    # Torch device peak: bytes in live tensors (max_memory_allocated = true demand, NOT the
    # cached/reserved pool). The caching allocator stays ON so this counter is tracked.
    peak_vram_gb = None
    peak_vram_reserved_gb = None
    if is_cuda:
        peak_vram_gb = torch.cuda.max_memory_allocated() / 1024 ** 3
        peak_vram_reserved_gb = torch.cuda.max_memory_reserved() / 1024 ** 3
    nvml_peak_vram_gb = stop_nvml_sampler(_nvml)

    W = model.W_[0].cpu().numpy()
    ll = model.LL_.cpu().numpy().tolist()

    iteration_times = None
    _raw_it = getattr(model, "iter_times_", None)
    if _raw_it is not None:
        try:
            _arr = _raw_it.cpu().numpy() if hasattr(_raw_it, "cpu") else np.asarray(_raw_it)
            iteration_times = [float(x) for x in np.asarray(_arr).ravel().tolist()]
        except Exception:
            iteration_times = None
    iter_timing = compute_iter_timing_breakdown(
        elapsed,
        int(len(ll)),
        iteration_times,
        source="pyamica_iter_times",
    )

    # Effective block size (Decision 6): on CPU with chunk_t=None, pyamica/_core.py:917-922
    # auto-selects a ~32 MiB L3 power-of-2 chunk_t (and restores self.chunk_t=None afterwards).
    if requested_chunk_t is not None:
        effective_block_size: int | None = requested_chunk_t
    elif device == "cpu":
        effective_block_size = _auto_cpu_chunk_t(n_comp, n_mix, elem_bytes=8)
    else:
        effective_block_size = getattr(model, "chunk_t", None)

    # Surface upstream pyamica/_core.py:916 set_num_threads(_physical_core_count())
    # alongside the pre-import OMP_THREAD_LIMIT=T hard cap enforced by configure_cpu_threads.
    omp_thread_limit = os.environ.get("OMP_THREAD_LIMIT")
    omp_cap_enforced = bool(device == "cpu" and omp_thread_limit == str(int(threads_requested)))
    thread_override_detected = bool(
        device == "cpu" and phys_cores != int(threads_requested) and not omp_cap_enforced
    )
    thread_override_caveat = (
        f"Upstream pyamica/_core.py:916 calls torch.set_num_threads(_physical_core_count()={phys_cores}) "
        f"inside AMICA.fit() on CPU; pre-import OMP_THREAD_LIMIT={omp_thread_limit} caps libgomp "
        f"to T={threads_requested} without modifying upstream pyamica."
        if device == "cpu"
        else None
    )

    peak = peak_rss_gb()
    pkg_id = package_identity("pyamica", module_name="pyamica")
    matmul_prec = detect_torch_matmul_precision(torch)
    torch_cuda_ver = getattr(getattr(torch, "version", None), "cuda", None)

    out = {
        "implementation": "pyamica_torch",
        "package_version": pkg_id["package_version"],
        "package_commit": pkg_id["package_commit"],
        "python_version": platform.python_version(),
        "torch_version": getattr(torch, "__version__", None),
        "torch_cuda_version": torch_cuda_ver,
        "float32_matmul_precision": matmul_prec["float32_matmul_precision"],
        "allow_tf32_matmul": matmul_prec["allow_tf32_matmul"],
        "allow_tf32_cudnn": matmul_prec["allow_tf32_cudnn"],
        "flexiblas_backend": detect_flexiblas_backend(),
        "n_components": int(n_comp),
        "n_samples": int(n_samples),
        "max_iter": cfg["max_iter"],
        "fit_time_s": float(elapsed),
        "iteration_times": iteration_times,
        **iter_timing,
        "peak_rss_gb": peak,
        "baseline_rss_gb": baseline,
        "delta_rss_gb": peak - baseline,
        "gnu_time_max_rss_gb": None,
        "cgroup_peak_gb": cgroup_peak_gb(),
        "peak_vram_gb": peak_vram_gb,
        "peak_vram_reserved_gb": peak_vram_reserved_gb,
        "nvml_peak_vram_gb": nvml_peak_vram_gb,
        "nvml_post_init_gb": nvml_post_init_gb,
        "earlystop_disabled": _disable_es,
        "ll_final": float(ll[-1]) if ll else float("nan"),
        "ll_history": ll,
        "W": W.tolist(),
        "device": device,
        "dtype": "float64",
        "n_iter": int(len(ll)),
        "block_size": effective_block_size,
        "threads_requested": int(threads_requested),
        "threads_observed": _thr_stats["threads_observed"],
        "threads_active_est": _thr_stats["threads_active_est"],
        "torch_threads_before_fit": torch_threads_before,
        "torch_threads_after_fit": torch_threads_after,
        "omp_thread_limit": int(omp_thread_limit) if (omp_thread_limit and omp_thread_limit.isdigit()) else None,
        "sched_affinity_cpulist": format_cpu_affinity_list(),
        "omp_cap_enforced": omp_cap_enforced,
        "physical_core_count": int(phys_cores),
        "thread_override_detected": thread_override_detected,
        "thread_override_caveat": thread_override_caveat,
        "seed_respected": False,
        "init": "fix_init",
        "shared_init_requested": shared_init_req,
        "shared_init_applied": True,
        "requested_seed": seed,
        "seed_used": seed,
        "input_sha256": data_sha,
        "effective_config": {
            "n_mix": n_mix,
            "max_iter": cfg["max_iter"],
            "lrate": cfg.get("lrate", 0.1),
            "do_newton": cfg.get("do_newton", True),
            "newt_start": 50,
            "newt_ramp": 10,
            "rho0": 1.5,
            "minrho": 1.0,
            "maxrho": 2.0,
            "rholrate": 0.05,
            "invsigmin": 1e-8,
            "invsigmax": 100.0,
            "do_sphere": False,
            "doscaling": True,
            "fix_init": True,
            "chunk_t": requested_chunk_t,
            "effective_chunk_t": effective_block_size,
            "block_size": effective_block_size,
            "use_min_dll": not _disable_es,
            "use_grad_norm": not _disable_es,
            "minlrate": 0.0 if _disable_es else 1e-8,
            "min_nd": 0.0 if _disable_es else 1e-6,
            "time_iters": use_time_iters,
        },
    }
    write_result(args.output, out)


if __name__ == "__main__":
    main()
