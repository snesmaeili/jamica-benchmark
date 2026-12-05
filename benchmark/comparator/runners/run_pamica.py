"""Runner for sccn/pAMICA (PyTorch natural-gradient EM).

pAMICA is the SCCN implementation by Shirazi, Delorme and Makeig. It is the
same project as the repository previously benchmarked here as
``neuromechanist/pyAMICA`` -- that URL now redirects to ``sccn/pAMICA`` (same
GitHub repository id) -- but the package renamed to ``pamica``, moved to the
PyTorch backend, and gained CUDA and Fortran-parity work. Pin the install; see
``setup_pamica.sh``.

``AMICA.fit`` takes ``(n_channels, n_samples)``, which is already the
orchestrator's layout, so unlike run_pyamica there is no transpose. The
orchestrator pre-PCA-projects, hence ``do_mean=False, do_sphere=False``.

Design decisions enforced here:
- Decision 2: record all pAMICA effective defaults in ``effective_config``.
- Decision 6 / R1-05: read ``block_size`` from ``AMICA_PAMICA_BLOCK_SIZE`` or
  ``cfg["block_size"]`` (falling back to pAMICA's package default 8192) and
  record effective ``block_size`` in top-level JSON and ``effective_config``.
- Decision 7 / R1-10: when ``AMICA_DISABLE_EARLYSTOP=1``, disable all stop
  families (``use_min_dll=False, use_grad_norm=False, minlrate=0.0, min_nd=0.0``).
- Decision 10: in fixed-iteration runs (``AMICA_DISABLE_EARLYSTOP=1``), pass
  ``keep_best=False`` so pAMICA returns its literal final iterate (matching all
  other runners); overridable explicitly via ``cfg["keep_best"]``.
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

# Package default in sccn/pAMICA AMICATorchNG.__init__ (v0.4.1.dev2 @ d2edec8).
_PAMICA_DEFAULT_BLOCK_SIZE = 8192


def _resolve_pamica_block_size(cfg: dict) -> tuple[int | None, int]:
    """Return ``(override_or_None, expected_effective_block_size)``.

    Precedence (R1-05): ``AMICA_PAMICA_BLOCK_SIZE`` env -> ``cfg["block_size"]``
    -> package default (8192).
    """
    raw = os.environ.get("AMICA_PAMICA_BLOCK_SIZE")
    if raw is None or not str(raw).strip():
        raw = cfg.get("block_size")
    if raw is not None and str(raw).strip().lower() not in ("", "none", "default"):
        val = int(str(raw).strip())
        return val, val
    return None, _PAMICA_DEFAULT_BLOCK_SIZE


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
    X = load_data(args.input)  # (n_components, n_samples) -- pamica's own layout
    n_comp, n_samples = X.shape
    data_sha = input_sha256(X)

    import torch
    configure_torch_threads(torch, threads_requested)
    from pamica import AMICA

    device = os.environ.get("TORCH_DEVICE", "cpu")
    is_cuda = device == "cuda" and torch.cuda.is_available()

    # NVML post-init floor (harness-only): force the CUDA context, read whole-GPU used BEFORE
    # the model/data are on device. peak - floor = pool + lazily-loaded libs + live tensors.
    _use_nvml = os.environ.get("AMICA_NVML_CROSSCHECK", "0") == "1" and device == "cuda"
    nvml_post_init_gb = None
    if _use_nvml and is_cuda:
        torch.zeros(1, device="cuda")
        torch.cuda.synchronize()
        nvml_post_init_gb = nvml_used_gb(True)

    # Decision 7 / R1-10: Iteration-matched mode disables all pAMICA early stops.
    _disable_es = os.environ.get("AMICA_DISABLE_EARLYSTOP", "0") == "1"
    _es_kw = (
        dict(use_min_dll=False, use_grad_norm=False, minlrate=0.0, min_nd=0.0)
        if _disable_es else {}
    )
    # Decision 10: keep_best=False in fixed-iter comparison runs (overridable via cfg).
    keep_best = bool(cfg["keep_best"]) if "keep_best" in cfg else (not _disable_es)

    # R1-05 / Decision 6: support BOTH env AMICA_PAMICA_BLOCK_SIZE and cfg["block_size"].
    block_size_override, default_effective_bs = _resolve_pamica_block_size(cfg)

    # Decision 3: probe whether installed AMICATorchNG exposes fix_init in its public API.
    seed = int(cfg.get("seed", 0))
    shared_init_req = bool(cfg.get("shared_init", False))
    shared_init_applied = False
    shared_init_note: str | None = None
    _init_kw: dict[str, object] = {}
    if shared_init_req:
        try:
            from pamica.torch_impl.core import AMICATorchNG
            if "fix_init" in inspect.signature(AMICATorchNG.__init__).parameters:
                _init_kw["fix_init"] = True
                shared_init_applied = True
            else:
                shared_init_note = (
                    "pamica.AMICATorchNG does not expose fix_init/w_init in its public API; "
                    "ran seeded random initialization"
                )
        except Exception:
            shared_init_note = (
                "pamica.AMICATorchNG init signature unavailable; ran seeded random initialization"
            )

    newt_start = cfg.get("newt_start", 20)
    newt_ramp = cfg.get("newt_ramp", 10)
    newtrate = cfg.get("newtrate", 0.5)
    rho0 = cfg.get("rho0", 1.5)
    minrho = cfg.get("minrho", 1.0)
    maxrho = cfg.get("maxrho", 2.0)
    rholrate = cfg.get("rholrate", 0.05)
    invsigmin = cfg.get("invsigmin", 1e-4)
    invsigmax = cfg.get("invsigmax", 1000.0)
    doscaling = cfg.get("doscaling", True)

    model = AMICA(n_models=1, n_mix=cfg.get("n_mix", 3), device=device, verbose=False)

    torch_threads_before = int(torch.get_num_threads()) if hasattr(torch, "get_num_threads") else None
    omp_thread_limit = os.environ.get("OMP_THREAD_LIMIT")
    sched_affinity_cpulist = format_cpu_affinity_list()

    _nvml = start_nvml_sampler(_use_nvml)
    if is_cuda:
        torch.cuda.reset_peak_memory_stats()
    baseline = baseline_rss_gb()
    _thr_obs = start_thread_observer()
    elapsed: float | None = None
    try:
        t0 = time.perf_counter()
        model.fit(
            X,
            max_iter=cfg["max_iter"],
            lrate=cfg.get("lrate", 0.1),
            do_mean=False,             # orchestrator already centred
            do_sphere=False,           # orchestrator already PCA-projected
            do_newton=cfg.get("do_newton", True),
            newt_start=newt_start,
            newt_ramp=newt_ramp,
            rho0=rho0,
            minrho=minrho,
            maxrho=maxrho,
            rholrate=rholrate,
            invsigmin=invsigmin,
            invsigmax=invsigmax,
            doscaling=doscaling,
            keep_best=keep_best,
            seed=seed,
            dtype=torch.float64,
            **({"block_size": block_size_override} if block_size_override is not None else {}),
            **_init_kw,
            **_es_kw,
        )
        if is_cuda:
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
    finally:
        _thr_stats = stop_thread_observer(_thr_obs, fit_wall_s=elapsed)

    torch_threads_after = int(torch.get_num_threads()) if hasattr(torch, "get_num_threads") else None

    peak_vram_gb = None
    peak_vram_reserved_gb = None
    if is_cuda:
        peak_vram_gb = torch.cuda.max_memory_allocated() / 1024 ** 3
        peak_vram_reserved_gb = torch.cuda.max_memory_reserved() / 1024 ** 3
    nvml_peak_vram_gb = stop_nvml_sampler(_nvml)

    # Probe actual effective block_size from model / backend after fit.
    backend_obj = getattr(model, "_backend", None) or getattr(model, "model_", None) or model
    effective_block_size = (
        block_size_override
        if block_size_override is not None
        else getattr(backend_obj, "block_size", default_effective_bs)
    )
    if effective_block_size is not None:
        effective_block_size = int(effective_block_size)

    ll = [float(v) for v in np.asarray(model.ll_history_, dtype=float).ravel()]
    ll_final = float(model.final_ll_) if model.final_ll_ is not None else (
        ll[-1] if ll else float("nan"))

    stop_reason = model.stop_reason_
    usable = bool(model.converged_)
    converged_before_cap = usable and stop_reason != "max_iter"

    pkg_id = package_identity("pamica", module_name="pamica")
    pamica_ver = pkg_id["package_version"] or _pamica_version()
    matmul_prec = detect_torch_matmul_precision(torch)
    torch_cuda_ver = getattr(getattr(torch, "version", None), "cuda", None)

    if not usable:
        write_result(args.output, {
            "implementation": "pamica_torch",
            "error": f"degenerate fit (stop_reason={stop_reason!r})",
            "n_components": int(n_comp),
            "n_samples": int(n_samples),
            "max_iter": cfg["max_iter"],
            "fit_time_s": float(elapsed),
            "ll_history": ll,
            "n_iter": int(len(ll)),
            "stop_reason": stop_reason,
            "device": device,
            "block_size": effective_block_size,
            "keep_best": keep_best,
            "threads_requested": int(threads_requested),
            "threads_observed": _thr_stats["threads_observed"],
            "threads_active_est": _thr_stats["threads_active_est"],
            "torch_threads_before_fit": torch_threads_before,
            "torch_threads_after_fit": torch_threads_after,
            "omp_thread_limit": int(omp_thread_limit) if (omp_thread_limit and omp_thread_limit.isdigit()) else None,
            "sched_affinity_cpulist": sched_affinity_cpulist,
            "pamica_version": pamica_ver,
            "package_version": pkg_id["package_version"],
            "package_commit": pkg_id["package_commit"],
            "python_version": platform.python_version(),
            "torch_version": getattr(torch, "__version__", None),
            "torch_cuda_version": torch_cuda_ver,
            "input_sha256": data_sha,
            "requested_seed": seed,
            "seed_used": seed,
        })
        return

    W = np.asarray(model.get_unmixing_matrix(model_idx=0), dtype=float)

    peak = peak_rss_gb()
    out = {
        "implementation": "pamica_torch",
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
        **compute_iter_timing_breakdown(elapsed, int(len(ll)), None),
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
        "keep_best": keep_best,
        "ll_final": ll_final,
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
        "sched_affinity_cpulist": sched_affinity_cpulist,
        "ll_last_iterate": ll[-1] if ll else None,
        "stop_reason": stop_reason,
        "converged_before_cap": converged_before_cap,
        "pamica_version": pamica_ver,
        "seed_respected": not shared_init_applied,
        "init": "fix_init" if shared_init_applied else "seeded_random",
        "shared_init_requested": shared_init_req,
        "shared_init_applied": shared_init_applied,
        "shared_init_note": shared_init_note,
        "requested_seed": seed,
        "seed_used": seed,
        "input_sha256": data_sha,
        # Decision 2: complete pAMICA effective defaults & overrides serialized in every row.
        "effective_config": {
            "n_mix": cfg.get("n_mix", 3),
            "max_iter": cfg["max_iter"],
            "lrate": cfg.get("lrate", 0.1),
            "lratefact": getattr(backend_obj, "lratefact", 0.5),
            "do_newton": cfg.get("do_newton", True),
            "newt_start": newt_start,
            "newt_ramp": newt_ramp,
            "newtrate": getattr(backend_obj, "newtrate", newtrate),
            "rho0": rho0,
            "minrho": minrho,
            "maxrho": maxrho,
            "rholrate": rholrate,
            "rholratefact": getattr(backend_obj, "rholratefact", 0.1),
            "invsigmin": invsigmin,
            "invsigmax": invsigmax,
            "doscaling": doscaling,
            "do_mean": False,
            "do_sphere": False,
            "do_opt_block": getattr(backend_obj, "do_opt_block", False),
            "block_size": effective_block_size,
            "keep_best": keep_best,
            "use_min_dll": not _disable_es,
            "use_grad_norm": not _disable_es,
            "minlrate": 0.0 if _disable_es else getattr(backend_obj, "minlrate", 1e-12),
            "min_nd": 0.0 if _disable_es else getattr(backend_obj, "min_nd", 1e-7),
            "seed": seed,
        },
    }
    write_result(args.output, out)


def _pamica_version() -> str:
    """Recorded per run: the parity and performance claims are version-specific."""
    try:
        from importlib.metadata import version
        return version("pamica")
    except Exception:
        return "unknown"


if __name__ == "__main__":
    main()
