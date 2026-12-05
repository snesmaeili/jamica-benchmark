"""Runner for jamica (JAX or NumPy depending on JAMICA_NO_JAX).

Reads (n_components, n_samples) from --input. jamica expects
data in (n_channels=n_components, n_samples) shape since the orchestrator
already PCA-projected.
"""
from __future__ import annotations

import dataclasses
import os
import platform
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parents[2]
for _p in (str(_HERE), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _threads import (
    configure_cpu_threads,
    start_thread_observer,
    stop_thread_observer,
)

# Lazily imported inside main() AFTER configure_cpu_threads() so importing
# amica_python.benchmark.* cannot load numpy/libblis/libgomp before CPU thread
# environment variables (including OMP_THREAD_LIMIT/BLIS_NUM_THREADS) are set.
collect_jamica_provenance = None
configure_and_verify_backend = None


def _detect_jax_matmul_precision(no_jax: bool) -> dict[str, object]:
    if no_jax:
        return {"float32_matmul_precision": None, "jax_enable_x64": None}
    prec = os.environ.get("JAX_DEFAULT_MATMUL_PRECISION")
    x64 = None
    try:
        import jax

        cfg = getattr(jax, "config", None)
        if cfg is not None:
            if prec is None:
                val = getattr(cfg, "jax_default_matmul_precision", None)
                prec = str(val) if val is not None else "default"
            x64_val = getattr(cfg, "jax_enable_x64", None)
            if x64_val is not None:
                x64 = bool(x64_val)
    except Exception:
        pass
    return {"float32_matmul_precision": prec or "default", "jax_enable_x64": x64}


def main() -> None:
    no_jax = os.environ.get("JAMICA_NO_JAX", "0") == "1"
    _plat = os.environ.get("JAX_PLATFORMS", "cpu").strip().lower()
    req_backend = "numpy" if no_jax else "jax"
    req_device = "gpu" if (not no_jax and _plat in ("cuda", "gpu", "rocm")) else "cpu"

    # Configure CPU thread env vars (including XLA_FLAGS on CPU JAX) BEFORE
    # importing numpy/jax/amica_python so C++/BLAS/XLA runtimes read the requested count.
    threads_requested = configure_cpu_threads(for_jax=(not no_jax and req_device == "cpu"))

    global collect_jamica_provenance, configure_and_verify_backend
    if collect_jamica_provenance is None or configure_and_verify_backend is None:
        from amica_python.benchmark.provenance import (
            collect_jamica_provenance as _collect_jamica_provenance,
            configure_and_verify_backend as _configure_and_verify_backend,
        )
        if collect_jamica_provenance is None:
            collect_jamica_provenance = _collect_jamica_provenance
        if configure_and_verify_backend is None:
            configure_and_verify_backend = _configure_and_verify_backend

    import numpy as np
    from _common import (
        JamicaFitProbe,
        baseline_rss_gb,
        cgroup_peak_gb,
        classify_jamica_stop_reason,
        compute_iter_timing_breakdown,
        detect_flexiblas_backend,
        input_sha256,
        load_data,
        nvml_used_gb,
        package_identity,
        parse_runner_args,
        peak_rss_gb,
        stack_provenance,
        start_nvml_sampler,
        stop_nvml_sampler,
        write_result,
    )

    args, cfg = parse_runner_args()
    X = load_data(args.input)  # (n_components, n_samples)
    n_comp, n_samples = X.shape
    data_sha = input_sha256(X)

    # chunk_size from env or cfg: "auto" (VRAM/RAM-aware) or an integer;
    # explicit "none"/"full"/"fullbatch" -> None (full-batch).
    # When unset: jamica's NumPy backend defaults to the package-default "auto"
    # block size (recording the resolved block_size), while JAX full-batch stays None.
    _chunk_env = os.environ.get("AMICA_CHUNK_SIZE", "").strip()
    if not _chunk_env and cfg.get("chunk_size") is not None:
        _chunk_env = str(cfg["chunk_size"]).strip()
    if _chunk_env.lower() == "auto":
        chunk_size: int | str | None = "auto"
    elif _chunk_env.lower() in ("none", "full", "fullbatch"):
        chunk_size = None
    elif _chunk_env:
        chunk_size = int(_chunk_env)
    else:
        chunk_size = "auto" if no_jax else None

    dtype = str(cfg.get("dtype") or os.environ.get("AMICA_DTYPE", "float64")).strip().lower()
    _impl_override = os.environ.get("AMICA_IMPL_NAME", "").strip()
    if _impl_override:
        impl = _impl_override
    elif no_jax:
        impl = "amica_python_numpy_mixed" if dtype == "mixed" else "amica_python_numpy"
    elif dtype == "mixed":
        impl = "amica_python_jax_mixed_chunked" if chunk_size is not None else "amica_python_jax_mixed"
    elif chunk_size is not None:
        impl = "amica_python_jax_chunked"
    else:
        impl = "amica_python_jax"

    # Fail loudly if jamica disagrees with requested backend/device.
    actual_backend, runtime_device = configure_and_verify_backend(req_backend, req_device)
    device = "gpu" if actual_backend == "gpu" else "cpu"

    from jamica import Amica, AmicaConfig

    # NVML post-init floor (harness-only): force the XLA/CUDA context, read whole-GPU used
    # BEFORE the model/data are on device. peak - floor = XLA pool + executables + live tensors.
    _use_nvml = (os.environ.get("AMICA_NVML_CROSSCHECK", "0") == "1"
                 and not no_jax and device == "gpu")
    nvml_post_init_gb = None
    if _use_nvml:
        try:
            import jax.numpy as jnp
            jnp.zeros(1).block_until_ready()
            nvml_post_init_gb = nvml_used_gb(True)
        except Exception:
            nvml_post_init_gb = None

    # Decision 7 / R1-10: Iteration-matched mode disables every early-stop trigger
    # (ΔLL/patience, grad-norm, and ungated lrate<=minlrate).
    _disable_es = os.environ.get("AMICA_DISABLE_EARLYSTOP", "0") == "1"
    _cfg_fields: set[str] | None = None
    if dataclasses.is_dataclass(AmicaConfig):
        _cfg_fields = {f.name for f in dataclasses.fields(AmicaConfig)}
    _es_kw: dict[str, object] = {}
    if _disable_es:
        _es_kw["use_min_dll"] = False
        _es_kw["minlrate"] = 0.0
        if _cfg_fields is None or "use_grad_norm" in _cfg_fields:
            _es_kw["use_grad_norm"] = False
        if _cfg_fields is not None and "min_grad_norm" in _cfg_fields:
            _es_kw["min_grad_norm"] = 0.0

    # Decision 3: agreement runs start every impl from the same initial W (W_0 = I via fix_init).
    shared_init_req = bool(cfg.get("shared_init", False))
    fix_init = bool(cfg.get("fix_init", shared_init_req))
    _init_kw: dict[str, object] = {}
    if _cfg_fields is None or "fix_init" in _cfg_fields:
        _init_kw["fix_init"] = fix_init

    seed = int(cfg.get("seed", 0))
    config = AmicaConfig(
        max_iter=cfg["max_iter"],
        num_mix_comps=cfg.get("n_mix", 3),
        lrate=cfg.get("lrate", 0.1),
        do_newton=cfg.get("do_newton", True),
        do_sphere=False,    # already PCA-projected by orchestrator
        do_mean=False,
        dtype=dtype,
        chunk_size=chunk_size,   # None = full-batch; "auto"/int = chunked (lower peak memory)
        **_init_kw,
        **_es_kw,
    )
    model = Amica(config, random_state=seed)

    _nvml = start_nvml_sampler(_use_nvml)
    baseline = baseline_rss_gb()
    _thr_obs = start_thread_observer()
    _fit_probe = JamicaFitProbe(backend=("numpy" if no_jax else "jax"), device=device)
    elapsed: float | None = None
    try:
        with _fit_probe:
            t0 = time.perf_counter()
            result = model.fit(X)
            # R1-09: Block on async JAX dispatch for BOTH CPU and GPU before stopping the timer.
            if not no_jax:
                try:
                    import jax
                    jax.block_until_ready((result.unmixing_matrix_white_, result.log_likelihood))
                except Exception:
                    pass
            elapsed = time.perf_counter() - t0
    finally:
        _thr_stats = stop_thread_observer(_thr_obs, fit_wall_s=elapsed)

    # GPU device peak: XLA's high-water of live-buffer bytes (peak_bytes_in_use), prealloc disabled.
    # R1-24: also populate peak_vram_reserved_gb from XLA BFC pool bytes (peak_pool_bytes) so
    # runner JSONs agree with aggregate_chunk_sweep.py / v030_gpumem_decomp.csv.
    peak_vram_gb = None
    peak_vram_reserved_gb = None
    vram_stats = None
    if not no_jax and device == "gpu":
        try:
            import jax
            gpus = [d for d in jax.devices()
                    if getattr(d, "platform", "") in ("gpu", "cuda", "rocm")]
            if gpus:
                stats = gpus[0].memory_stats() or {}
                vram_stats = {k: (float(v) if isinstance(v, (int, float)) else v)
                              for k, v in stats.items()}
                pk = stats.get("peak_bytes_in_use")   # require the true peak; NO fallback
                if pk is not None:
                    peak_vram_gb = float(pk) / 1024 ** 3
                pool_pk = stats.get("peak_pool_bytes")
                if pool_pk is not None:
                    peak_vram_reserved_gb = float(pool_pk) / 1024 ** 3
        except Exception:
            peak_vram_gb = None
            peak_vram_reserved_gb = None
    nvml_peak_vram_gb = stop_nvml_sampler(_nvml)

    W = np.asarray(result.unmixing_matrix_white_)
    ll_history = np.asarray(result.log_likelihood).tolist()

    iteration_times = None
    for _src in (result, getattr(result, "convergence", None)):
        if _src is None:
            continue
        for _attr in ("iteration_times", "iter_times", "per_iter_times"):
            _v = getattr(_src, _attr, None)
            if _v is not None:
                try:
                    iteration_times = [float(x) for x in np.asarray(_v).ravel().tolist()]
                except Exception:
                    iteration_times = None
                break
        if iteration_times is not None:
            break

    peak = peak_rss_gb()
    jamica_prov = collect_jamica_provenance(
        solver=model,
        requested_chunk_size=chunk_size,
        expected_backend=req_backend,
        expected_device=req_device,
    )
    provenance = {**stack_provenance(), **jamica_prov}
    pkg_id = package_identity("jamica", module_name="jamica")
    pkg_ver = jamica_prov.get("jamica_version") or pkg_id["package_version"]
    pkg_commit = jamica_prov.get("jamica_commit") or pkg_id["package_commit"]
    effective_block_size = jamica_prov.get("effective_chunk_size")
    matmul_prec = _detect_jax_matmul_precision(no_jax)

    iter_timing = compute_iter_timing_breakdown(
        elapsed,
        int(result.n_iter),
        iteration_times,
        source="jamica_convergence_iteration_times",
    )

    out = {
        "implementation": impl,
        "package_version": pkg_ver,
        "package_commit": pkg_commit,
        "python_version": platform.python_version(),
        "n_components": int(n_comp),
        "n_samples": int(n_samples),
        "max_iter": cfg["max_iter"],
        "fit_time_s": float(elapsed),
        **iter_timing,
        "peak_rss_gb": peak,
        "baseline_rss_gb": baseline,
        "delta_rss_gb": peak - baseline,
        "gnu_time_max_rss_gb": None,  # populated by orchestrator on CPU when /usr/bin/time -v wraps this process
        "cgroup_peak_gb": cgroup_peak_gb(),
        "peak_vram_gb": peak_vram_gb,
        "peak_vram_reserved_gb": peak_vram_reserved_gb,
        "nvml_peak_vram_gb": nvml_peak_vram_gb,
        "nvml_post_init_gb": nvml_post_init_gb,
        "earlystop_disabled": _disable_es,
        "vram_stats": vram_stats,
        "ll_final": float(ll_history[-1]) if ll_history else float("nan"),
        "ll_history": ll_history,
        "iteration_times": iteration_times,
        "W": W.tolist(),
        "device": device,
        "runtime_device": runtime_device,
        "actual_backend": actual_backend,
        "requested_chunk_size": jamica_prov["requested_chunk_size"],
        "effective_chunk_size": effective_block_size,
        "block_size": effective_block_size,
        "dtype": dtype,
        "estep_path": _fit_probe.estep_path,
        "triton_estep_used": _fit_probe.triton_estep_used,
        "stop_iter": int(result.n_iter),
        "stop_reason": classify_jamica_stop_reason(
            n_iter=int(result.n_iter),
            max_iter=int(cfg["max_iter"]),
            converged=bool(getattr(result, "converged", False)),
            ll_history=ll_history,
            solver_logs=_fit_probe.solver_logs,
        ),
        "float32_matmul_precision": matmul_prec["float32_matmul_precision"],
        "jax_enable_x64": matmul_prec["jax_enable_x64"],
        "flexiblas_backend": detect_flexiblas_backend(),
        "n_iter": int(result.n_iter),
        "threads_requested": int(threads_requested),
        "threads_observed": _thr_stats["threads_observed"],
        "threads_active_est": _thr_stats["threads_active_est"],
        "seed_respected": not fix_init,
        "init": "fix_init" if fix_init else "seeded_random",
        "shared_init_requested": shared_init_req,
        "shared_init_applied": bool(fix_init) if shared_init_req else False,
        "requested_seed": seed,
        "seed_used": seed,
        "input_sha256": data_sha,
        "effective_config": {
            "max_iter": cfg["max_iter"],
            "num_mix_comps": cfg.get("n_mix", 3),
            "lrate": cfg.get("lrate", 0.1),
            "do_newton": cfg.get("do_newton", True),
            "do_sphere": False,
            "do_mean": False,
            "chunk_size": chunk_size,
            "effective_chunk_size": effective_block_size,
            "block_size": effective_block_size,
            "dtype": dtype,
            "fix_init": fix_init,
            "use_min_dll": not _disable_es,
            "use_grad_norm": not _disable_es,
            "minlrate": 0.0 if _disable_es else 1e-8,
            "random_state": seed,
        },
        "provenance": provenance,
    }
    write_result(args.output, out)


if __name__ == "__main__":
    main()
