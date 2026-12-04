"""Runner for neuromechanist/pyAMICA (pure NumPy).

The orchestrator pre-PCA-projects data, so we pass do_sphere=False and
do_mean=False. fit(data) expects (n_channels, n_samples), which matches
the orchestrator's (n_components, n_samples) layout — no transpose.
"""
from __future__ import annotations

import os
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
        load_data,
        package_identity,
        parse_runner_args,
        peak_rss_gb,
        write_result,
    )

    args, cfg = parse_runner_args()
    X = load_data(args.input)  # (n_components, n_samples)
    n_comp, n_samples = X.shape

    from pyAMICA import AMICA  # neuromechanist's class

    _disable_es = os.environ.get("AMICA_DISABLE_EARLYSTOP", "0") == "1"
    _es_kw = (
        dict(use_min_dll=False, use_grad_norm=False, minlrate=0.0)
        if _disable_es else {}
    )
    model = AMICA(
        num_models=1,
        num_mix=cfg.get("n_mix", 3),
        num_comps=n_comp,
        max_iter=cfg["max_iter"],
        lrate=cfg.get("lrate", 0.1),
        do_newton=cfg.get("do_newton", True),
        newt_start=50,
        do_sphere=False,            # already PCA-projected by orchestrator
        do_mean=False,
        do_opt_block=False,         # skip block-size optimization (would steal wall time)
        do_history=False,
        do_reject=False,
        share_comps=False,
        seed=cfg.get("seed", 0),
        verbose=False,
        use_tqdm=False,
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

    peak = peak_rss_gb()
    pkg_id = package_identity("pyAMICA", "pyamica", module_name="pyAMICA")
    out = {
        "implementation": "neuromechanist_numpy",
        "package_version": pkg_id["package_version"],
        "package_commit": pkg_id["package_commit"],
        "n_components": int(n_comp),
        "n_samples": int(n_samples),
        "max_iter": cfg["max_iter"],
        "fit_time_s": float(elapsed),
        "peak_rss_gb": peak,
        "baseline_rss_gb": baseline,
        "delta_rss_gb": peak - baseline,
        "cgroup_peak_gb": cgroup_peak_gb(),
        "peak_vram_gb": None,
        "earlystop_disabled": _disable_es,
        "ll_final": float(ll[-1]) if ll else float("nan"),
        "ll_history": ll,
        "W": W.tolist(),
        "device": "cpu",
        "dtype": "float64",
        "n_iter": int(len(ll)),
        "threads_requested": int(threads_requested),
        "threads_observed": _thr_stats["threads_observed"],
        "threads_active_est": _thr_stats["threads_active_est"],
        # neuromechanist's pyAMICA takes seed=, so the seed is honored per sweep.
        "seed_respected": True,
        "requested_seed": cfg.get("seed", 0),
        "effective_config": {
            "num_models": 1, "num_mix": cfg.get("n_mix", 3), "num_comps": n_comp,
            "max_iter": cfg["max_iter"], "lrate": cfg.get("lrate", 0.1),
            "do_newton": cfg.get("do_newton", True), "newt_start": 50,
            "do_sphere": False, "do_mean": False,
            # perf-relevant switches this runner also freezes (were omitted):
            "do_opt_block": False, "do_history": False, "do_reject": False,
            "share_comps": False, "seed": cfg.get("seed", 0),
        },
    }
    write_result(args.output, out)


if __name__ == "__main__":
    main()
