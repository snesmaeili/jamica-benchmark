#!/usr/bin/env python3
"""Comparator runner for MNE Picard, Extended Infomax, and FastICA on CPU (Item 6a).

Runs Picard, extended Infomax, or FastICA at the EXACT hyperparameters of the
real-EEG benchmark (``amica_python.benchmark.comparators.fit_mne_ica``:
``max_iter=5000``, run to convergence with MNE's own stopping criteria and
log-parsed true iteration count for Infomax) on the exact same cached PCA
``.npz`` recording, core count (``AMICA_THREADS``), and packed-node layout as
the AMICA implementations in ``submit_iter_curve_cpu.sh`` and
``submit_iter_curve_extra_cpu.sh``.

These fixed-workload CPU runs are the ONLY source of CPU speed comparisons
across AMICA and Picard/Infomax/FastICA in the paper.
"""
from __future__ import annotations

import os
import platform
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
for _p in (str(HERE), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _threads import configure_cpu_threads, start_thread_observer, stop_thread_observer  # noqa: E402


def main() -> None:
    threads_requested = configure_cpu_threads(for_jax=False)

    import mne
    import numpy as np

    from amica_python.benchmark.comparators import (
        DEFAULT_MAX_ITER,
        fit_mne_ica,
    )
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
        stack_provenance,
        write_result,
    )

    args, cfg = parse_runner_args()
    method = str(cfg.get("mne_method") or os.environ.get("AMICA_MNE_METHOD", "picard")).strip().lower()
    if method not in ("picard", "infomax", "fastica"):
        raise ValueError(f"Unsupported MNE ICA method {method!r}; expected picard, infomax, or fastica")

    X = load_data(args.input)  # (n_components, n_samples) float64
    n_comp, n_samples = X.shape
    data_sha = input_sha256(X)
    seed = int(cfg.get("seed", 0))
    # Run to convergence at the exact real-EEG benchmark ceiling (5,000 iters).
    max_iter = int(cfg.get("mne_max_iter", DEFAULT_MAX_ITER))
    is_warmup = bool(cfg.get("is_warmup", False))

    sfreq = float(cfg.get("sfreq", 250.0))
    ch_names = [f"PC{i:03d}" for i in range(n_comp)]
    info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types="eeg")
    raw = mne.io.RawArray(X, info, verbose="ERROR")

    # Background interference peer mode: loop fits indefinitely until the parent
    # terminates this process group (prevents peers from exiting early when MNE
    # ICA converges faster than the timed target).
    if os.environ.get("AMICA_MNE_BG_LOOP", "0").strip() == "1":
        loop_seed = seed
        while True:
            fit_mne_ica(
                raw,
                method,
                n_components=n_comp,
                random_state=loop_seed,
                max_iter=max_iter,
            )
            loop_seed += 1

    baseline = baseline_rss_gb()
    _thr_obs = start_thread_observer()
    elapsed: float | None = None
    try:
        t0 = time.perf_counter()
        ica, fit_elapsed, fit_params = fit_mne_ica(
            raw,
            method,
            n_components=n_comp,
            random_state=seed,
            max_iter=max_iter,
        )
        elapsed = time.perf_counter() - t0
    finally:
        _thr_stats = stop_thread_observer(_thr_obs, fit_wall_s=elapsed)

    peak = peak_rss_gb()
    n_iter = int(getattr(ica, "n_iter_", max_iter))
    stop_reason = getattr(ica, "_stopping_reason_", None) or (
        "iteration cap" if n_iter >= max_iter else f"{method} tolerance"
    )
    W = np.asarray(ica.unmixing_matrix_, dtype=np.float64)

    pkg_name = {"picard": "python-picard", "fastica": "scikit-learn", "infomax": "mne"}[method]
    mod_name = {"picard": "picard", "fastica": "sklearn", "infomax": "mne"}[method]
    pkg_id = package_identity(pkg_name, module_name=mod_name)
    iter_timing = compute_iter_timing_breakdown(float(fit_elapsed), n_iter, None)

    out = {
        "implementation": f"mne_{method}",
        "is_warmup": is_warmup,
        "package_version": pkg_id["package_version"],
        "package_commit": pkg_id["package_commit"],
        "python_version": platform.python_version(),
        "n_components": int(n_comp),
        "n_samples": int(n_samples),
        "max_iter": int(max_iter),
        "fit_time_s": float(fit_elapsed),
        "wall_time_s": float(elapsed),
        **iter_timing,
        "peak_rss_gb": peak,
        "baseline_rss_gb": baseline,
        "delta_rss_gb": peak - baseline,
        "gnu_time_max_rss_gb": None,
        "cgroup_peak_gb": cgroup_peak_gb(),
        "peak_vram_gb": None,
        "peak_vram_reserved_gb": None,
        "nvml_peak_vram_gb": None,
        "nvml_post_init_gb": None,
        "earlystop_disabled": False,
        "vram_stats": None,
        "ll_final": None,
        "ll_history": None,
        "iteration_times": None,
        "W": W.tolist(),
        "device": "cpu",
        "runtime_device": "cpu",
        "actual_backend": f"mne_{method}",
        "requested_chunk_size": None,
        "effective_chunk_size": None,
        "block_size": None,
        "dtype": "float64",
        "estep_path": None,
        "triton_estep_used": False,
        "stop_iter": int(n_iter),
        "stop_reason": str(stop_reason),
        "converged_before_cap": bool(n_iter < max_iter),
        "float32_matmul_precision": None,
        "jax_enable_x64": None,
        "flexiblas_backend": detect_flexiblas_backend(),
        "n_iter": int(n_iter),
        "threads_requested": int(threads_requested),
        "threads_observed": _thr_stats["threads_observed"],
        "threads_active_est": _thr_stats["threads_active_est"],
        "seed_respected": True,
        "init": "seeded_random",
        "shared_init_requested": False,
        "shared_init_applied": False,
        "requested_seed": seed,
        "seed_used": seed,
        "input_sha256": data_sha,
        "effective_config": {
            "method": method,
            "max_iter": int(max_iter),
            "fit_params": fit_params,
            "random_state": seed,
        },
        "provenance": stack_provenance(),
    }
    write_result(args.output, out)


if __name__ == "__main__":
    main()
