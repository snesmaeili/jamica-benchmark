"""Runner for neuromechanist/pyAMICA (pure NumPy).

The orchestrator pre-PCA-projects data, so we pass do_sphere=False and
do_mean=False. fit(data) expects (n_channels, n_samples), which matches
the orchestrator's (n_components, n_samples) layout — no transpose.
"""
from __future__ import annotations

import os
import platform
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _threads import (
    configure_cpu_threads,
    start_thread_observer,
    stop_thread_observer,
)


def main() -> None:
    # Configure CPU thread env vars BEFORE importing numpy/pyAMICA so BLAS/OpenMP
    # thread pools initialize with the requested count.
    threads_requested = configure_cpu_threads(for_jax=False)

    import numpy as np
    from _common import (
        baseline_rss_gb,
        cgroup_peak_gb,
        compute_iter_timing_breakdown,
        detect_flexiblas_backend,
        input_sha256,
        load_data,
        package_identity,
        parse_runner_args,
        peak_rss_gb,
        write_result,
    )

    args, cfg = parse_runner_args()
    X = load_data(args.input)  # (n_components, n_samples)
    n_comp, n_samples = X.shape
    data_sha = input_sha256(X)

    from pyAMICA import AMICA  # neuromechanist's class

    # Decision 7 / R1-10: pyAMICA.py:881 also exits early if numdecs >= max_decs;
    # neutralize use_min_dll, use_grad_norm, minlrate, min_grad_norm, AND max_decs.
    _disable_es = os.environ.get("AMICA_DISABLE_EARLYSTOP", "0") == "1"
    max_iter = int(cfg["max_iter"])
    _es_kw = (
        dict(
            use_min_dll=False,
            use_grad_norm=False,
            minlrate=0.0,
            min_grad_norm=0.0,
            max_decs=max(max_iter + 10, 1_000_000),
        )
        if _disable_es else {}
    )

    # Optional block_size override (default 128 in neuromechanist pyAMICA).
    raw_bs = os.environ.get("AMICA_NEURO_BLOCK")
    if raw_bs is None or not str(raw_bs).strip():
        raw_bs = cfg.get("block_size")
    _bs_kw = (
        {"block_size": int(str(raw_bs).strip())}
        if raw_bs is not None and str(raw_bs).strip().lower() not in ("", "none", "default")
        else {}
    )

    # Decision 3: shared_init -> fix_init=True (W_0 = I).
    seed = int(cfg.get("seed", 0))
    shared_init_req = bool(cfg.get("shared_init", False))
    fix_init = bool(cfg.get("fix_init", shared_init_req))

    model = AMICA(
        num_models=1,
        num_mix=cfg.get("n_mix", 3),
        num_comps=n_comp,
        max_iter=max_iter,
        lrate=cfg.get("lrate", 0.1),
        do_newton=cfg.get("do_newton", True),
        newt_start=50,
        do_sphere=False,            # already PCA-projected by orchestrator
        do_mean=False,
        do_opt_block=False,         # skip block-size optimization (would steal wall time)
        do_history=False,
        do_reject=False,
        share_comps=False,
        fix_init=fix_init,
        seed=seed,
        verbose=False,
        use_tqdm=False,
        **_bs_kw,
        **_es_kw,
    )

    baseline = baseline_rss_gb()
    _thr_obs = start_thread_observer()
    elapsed: float | None = None
    try:
        t0 = time.perf_counter()
        model.fit(X)
        elapsed = time.perf_counter() - t0
    finally:
        _thr_stats = stop_thread_observer(_thr_obs, fit_wall_s=elapsed)

    # model.W has shape (n_components, n_components, n_models); take first model
    W = np.asarray(model.W[:, :, 0], dtype=float)
    ll = list(np.asarray(model.ll, dtype=float).flatten())
    effective_block_size = int(getattr(model, "block_size", _bs_kw.get("block_size", 128)))

    peak = peak_rss_gb()
    pkg_id = package_identity("pyAMICA", "pyamica", module_name="pyAMICA")
    out = {
        "implementation": "neuromechanist_numpy",
        "package_version": pkg_id["package_version"],
        "package_commit": pkg_id["package_commit"],
        "python_version": platform.python_version(),
        "flexiblas_backend": detect_flexiblas_backend(),
        "n_components": int(n_comp),
        "n_samples": int(n_samples),
        "max_iter": max_iter,
        "fit_time_s": float(elapsed),
        "iteration_times": None,
        **compute_iter_timing_breakdown(elapsed, int(len(ll)), None),
        "peak_rss_gb": peak,
        "baseline_rss_gb": baseline,
        "delta_rss_gb": peak - baseline,
        "gnu_time_max_rss_gb": None,
        "cgroup_peak_gb": cgroup_peak_gb(),
        "peak_vram_gb": None,
        "peak_vram_reserved_gb": None,
        "nvml_peak_vram_gb": None,
        "nvml_post_init_gb": None,
        "earlystop_disabled": _disable_es,
        "ll_final": float(ll[-1]) if ll else float("nan"),
        "ll_history": ll,
        "W": W.tolist(),
        "device": "cpu",
        "dtype": "float64",
        "n_iter": int(len(ll)),
        "block_size": effective_block_size,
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
            "num_models": 1,
            "num_mix": cfg.get("n_mix", 3),
            "num_comps": n_comp,
            "max_iter": max_iter,
            "lrate": cfg.get("lrate", 0.1),
            "do_newton": cfg.get("do_newton", True),
            "newt_start": 50,
            "do_sphere": False,
            "do_mean": False,
            "do_opt_block": False,
            "do_history": False,
            "do_reject": False,
            "share_comps": False,
            "block_size": effective_block_size,
            "fix_init": fix_init,
            "use_min_dll": not _disable_es,
            "use_grad_norm": not _disable_es,
            "minlrate": 0.0 if _disable_es else 1e-12,
            "max_decs": _es_kw.get("max_decs", 3),
            "seed": seed,
        },
    }
    write_result(args.output, out)


if __name__ == "__main__":
    main()
