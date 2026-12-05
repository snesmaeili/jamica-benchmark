"""Runner for scott-huberty/amica-python (PyTorch, sklearn-style).

The amica-python `amica.AMICA` is sklearn-compatible: fit(X) where X is
(n_samples, n_features). We pass already-PCA-projected data and disable
its internal whitening via whiten=None / mean_center=False.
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
    start_thread_observer,
    stop_thread_observer,
)


def main() -> None:
    # Configure CPU thread env vars BEFORE importing numpy/torch so BLAS/OpenMP
    # thread pools initialize with the requested count.
    threads_requested = configure_cpu_threads(for_jax=False)

    import numpy as np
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
    from amica import AMICA  # amica-python sklearn-style class

    device = os.environ.get("TORCH_DEVICE", "cpu")
    is_cuda = device == "cuda" and torch.cuda.is_available()
    # sklearn fits on (n_samples, n_features); transpose on host before t0
    Xt = X.T

    # NVML post-init floor (harness-only, no impl change): force the CUDA context, then read
    # whole-GPU used BEFORE the model/data are on device. peak - this floor = allocator pool +
    # lazily-loaded cuBLAS/cuDNN + live tensors.
    _use_nvml = os.environ.get("AMICA_NVML_CROSSCHECK", "0") == "1" and device == "cuda"
    nvml_post_init_gb = None
    if _use_nvml and is_cuda:
        torch.zeros(1, device="cuda")
        torch.cuda.synchronize()
        nvml_post_init_gb = nvml_used_gb(True)

    # Iteration-matched mode: amica-python's use_min_dll is a module constant that raises if flipped;
    # its single public `tol` sets BOTH the ΔLL and grad-norm thresholds (min_dll = min_nd = tol), so a
    # large-negative tol makes neither stop fire -> runs the full max_iter.
    _disable_es = os.environ.get("AMICA_DISABLE_EARLYSTOP", "0") == "1"
    _es_kw = dict(tol=-1e30) if _disable_es else {}
    optimizer = (
        os.environ.get("AMICA_SCOTT_OPTIMIZER")
        or str(cfg.get("optimizer", "em"))
    ).strip().lower()
    if optimizer not in ("em", "daarem"):
        raise ValueError(f"Unsupported amica-python optimizer {optimizer!r}; expected 'em' or 'daarem'")

    _init_params = inspect.signature(AMICA.__init__).parameters
    _opt_kw: dict = {}
    if "optimizer" in _init_params:
        _opt_kw["optimizer"] = optimizer
    elif optimizer != "em":
        raise RuntimeError(
            f"Requested amica-python optimizer={optimizer!r}, but installed amica.AMICA "
            "does not expose an `optimizer` parameter (upgrade to amica-python>=0.1.2 @ e15e158)."
        )

    # Batch-size override: env AMICA_SCOTT_BATCH -> cfg["batch_size"] -> cfg["block_size"] -> None (package default).
    raw_batch = os.environ.get("AMICA_SCOTT_BATCH")
    if raw_batch is None or not str(raw_batch).strip():
        raw_batch = cfg.get("batch_size")
    if raw_batch is None or not str(raw_batch).strip():
        raw_batch = cfg.get("block_size")
    requested_batch_size: int | None = None
    if raw_batch is not None and str(raw_batch).strip().lower() not in ("", "none", "full", "fullbatch"):
        requested_batch_size = int(str(raw_batch).strip())
    elif raw_batch is not None and str(raw_batch).strip().lower() in ("full", "fullbatch"):
        requested_batch_size = int(n_samples)

    # Decision 3: agreement runs start every impl from the same initial W (W_0 = I).
    seed = int(cfg.get("seed", 0))
    shared_init_req = bool(cfg.get("shared_init", False))
    _init_kw: dict = {}
    shared_init_applied = False
    if shared_init_req and "w_init" in _init_params:
        _init_kw["w_init"] = np.eye(n_comp, dtype=np.float64)
        shared_init_applied = True

    impl_name = "scott_huberty_torch_daarem" if optimizer == "daarem" else "scott_huberty_torch"
    model = AMICA(
        n_components=n_comp,
        n_mixtures=cfg.get("n_mix", 3),
        device=device,
        n_models=1,
        mean_center=False,
        whiten=None,                     # already projected
        max_iter=cfg["max_iter"],
        lrate=cfg.get("lrate", 0.1),
        do_newton=cfg.get("do_newton", True),
        newt_start=50,
        random_state=seed,
        verbose=0,
        **({"batch_size": requested_batch_size} if requested_batch_size is not None else {}),
        **_init_kw,
        **_opt_kw,
        **_es_kw,
    )

    _nvml = start_nvml_sampler(_use_nvml)
    if is_cuda:
        torch.cuda.reset_peak_memory_stats()
    baseline = baseline_rss_gb()
    torch_threads_before = int(torch.get_num_threads()) if hasattr(torch, "get_num_threads") else None
    _thr_obs = start_thread_observer()
    elapsed: float | None = None
    try:
        t0 = time.perf_counter()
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

    W = np.asarray(model.components_)
    if W.ndim == 3:
        W = W[0]
    ll = np.asarray(model.ll_).flatten().tolist()
    n_iter = int(model.n_iter_)

    # Effective batch_size (Decision 6): probe runtime config or choose_batch_size() when None.
    effective_batch_size = requested_batch_size
    if effective_batch_size is None:
        effective_batch_size = getattr(model, "batch_size_", None)
    if effective_batch_size is None:
        _cfg_obj = getattr(model, "_config", None) or getattr(model, "config_", None)
        if _cfg_obj is not None:
            effective_batch_size = getattr(_cfg_obj, "batch_size", None)
    if effective_batch_size is None:
        try:
            from amica._batching import choose_batch_size
            effective_batch_size = int(
                choose_batch_size(
                    N=n_samples,
                    n_comps=n_comp,
                    n_mix=cfg.get("n_mix", 3),
                )
            )
        except Exception:
            effective_batch_size = getattr(model, "batch_size", None)

    peak = peak_rss_gb()
    pkg_id = package_identity("amica-python", "amica", module_name="amica")
    matmul_prec = detect_torch_matmul_precision(torch)
    torch_cuda_ver = getattr(getattr(torch, "version", None), "cuda", None)

    out = {
        "implementation": impl_name,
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
        "iteration_times": None,
        **compute_iter_timing_breakdown(elapsed, n_iter, None),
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
        "W": W.tolist() if W is not None else None,
        "device": device,
        "dtype": str(np.asarray(W).dtype) if W is not None else "float64",
        "n_iter": n_iter,
        "block_size": effective_batch_size,
        "threads_requested": int(threads_requested),
        "threads_observed": _thr_stats["threads_observed"],
        "threads_active_est": _thr_stats["threads_active_est"],
        "torch_threads_before_fit": torch_threads_before,
        "torch_threads_after_fit": torch_threads_after,
        "seed_respected": not shared_init_applied,
        "init": "fix_init" if shared_init_applied else "seeded_random",
        "shared_init_requested": shared_init_req,
        "shared_init_applied": shared_init_applied,
        "requested_seed": seed,
        "seed_used": seed,
        "input_sha256": data_sha,
        "effective_config": {
            "n_mixtures": cfg.get("n_mix", 3),
            "max_iter": cfg["max_iter"],
            "lrate": cfg.get("lrate", 0.1),
            "do_newton": cfg.get("do_newton", True),
            "newt_start": 50,
            "mean_center": False,
            "whiten": None,
            "optimizer": optimizer,
            "batch_size": requested_batch_size,
            "effective_batch_size": effective_batch_size,
            "block_size": effective_batch_size,
            "tol": -1e30 if _disable_es else 1e-7,
            "w_init": "identity" if shared_init_applied else None,
            "random_state": seed,
        },
    }
    write_result(args.output, out)


if __name__ == "__main__":
    main()
