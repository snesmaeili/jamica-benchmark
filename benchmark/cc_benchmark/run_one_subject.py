"""Thin shim: re-exports from ``amica_python.benchmark.runner`` with 50 ms NVML VRAM polling.

CLI:
    python -m amica_python.benchmark.runner --subject 1 --dataset ds004505 ...
    # or, equivalently (cluster sbatch scripts):
    python benchmark/cc_benchmark/run_one_subject.py --subject 1 ...

Review A / Decision 50: wraps ``amica_python.benchmark.runner._measure_peak_memory``
and ``run_benchmark`` on GPU runs so deployment GPU jobs (``submit_jax_gpu_v3.sh``,
``submit_jax_gpu_ds004504.sh``, ``submit_jax_gpu_ds004621.sh``) poll whole-GPU VRAM
via NVML every 50 ms (mapped through ``CUDA_VISIBLE_DEVICES``) and record
``nvml_peak_vram_gb``, ``nvml_post_init_gb``, and ``nvml_interval_s`` directly in
the v3 JSON without modifying ``amica_python/benchmark/runner.py``.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from amica_python.benchmark import runner as _runner
from amica_python.benchmark.runner import *  # noqa: F401,F403

_RUNNERS_DIR = str(Path(__file__).resolve().parents[1] / "comparator" / "runners")
if _RUNNERS_DIR not in sys.path:
    sys.path.insert(0, _RUNNERS_DIR)


def _install_nvml_50ms_hook() -> None:
    """Wrap ``_runner._measure_peak_memory`` and ``run_benchmark`` for 50 ms NVML polling,
    stop-reason / stop-iteration logging, and E-step path (Triton vs JAX) detection."""
    if getattr(_runner._measure_peak_memory, "_nvml_50ms_wrapped", False):
        return
    from _common import (
        JamicaFitProbe,
        classify_jamica_stop_reason,
        nvml_used_gb,
        start_nvml_sampler,
        stop_nvml_sampler,
    )

    orig_measure = _runner._measure_peak_memory
    orig_run_benchmark = _runner.run_benchmark
    last_fit: dict[str, object] = {
        "nvml_peak_vram_gb": None,
        "nvml_post_init_gb": None,
        "nvml_interval_s": None,
        "estep_path": None,
        "triton_estep_used": False,
        "solver_logs": [],
    }

    def _wrapped_measure(backend, device, fn, /, *args, **kwargs):
        use_nvml = (str(device).lower() == "gpu")
        nvml_post_init_gb = None
        if use_nvml:
            if str(backend).lower() == "jax":
                try:
                    import jax.numpy as jnp
                    jnp.zeros(1).block_until_ready()
                except Exception:
                    pass
            try:
                nvml_post_init_gb = nvml_used_gb(True)
            except Exception:
                nvml_post_init_gb = None
        handle = start_nvml_sampler(use_nvml, interval_s=0.05)
        probe = JamicaFitProbe(backend=str(backend), device=str(device))
        try:
            with probe:
                res = orig_measure(backend, device, fn, *args, **kwargs)
        finally:
            nvml_peak_vram_gb = stop_nvml_sampler(handle)
        last_fit["nvml_peak_vram_gb"] = nvml_peak_vram_gb
        last_fit["nvml_post_init_gb"] = nvml_post_init_gb
        last_fit["nvml_interval_s"] = 0.05 if use_nvml else None
        last_fit["estep_path"] = probe.estep_path
        last_fit["triton_estep_used"] = probe.triton_estep_used
        last_fit["solver_logs"] = list(probe.solver_logs)
        if isinstance(res, dict):
            res["nvml_peak_vram_gb"] = nvml_peak_vram_gb
            res["nvml_post_init_gb"] = nvml_post_init_gb
            res["nvml_interval_s"] = last_fit["nvml_interval_s"]
            res["estep_path"] = probe.estep_path
            res["triton_estep_used"] = probe.triton_estep_used
        return res

    def _wrapped_run_benchmark(*args, **kwargs):
        out = orig_run_benchmark(*args, **kwargs)
        metrics_dict = out[0] if isinstance(out, tuple) else out
        ica_obj = out[1] if (isinstance(out, tuple) and len(out) > 1) else None
        if isinstance(metrics_dict, dict):
            metrics_dict["is_warmup"] = os.environ.get("AMICA_IS_WARMUP", "0").strip() == "1"
            metrics_dict.setdefault("nvml_peak_vram_gb", last_fit["nvml_peak_vram_gb"])
            metrics_dict.setdefault("nvml_post_init_gb", last_fit["nvml_post_init_gb"])
            metrics_dict.setdefault("nvml_interval_s", last_fit["nvml_interval_s"])
            metrics_dict.setdefault("estep_path", last_fit["estep_path"])
            metrics_dict.setdefault("triton_estep_used", last_fit["triton_estep_used"])
            if "runtime_s" in metrics_dict:
                metrics_dict.setdefault("fit_time_s", metrics_dict["runtime_s"])
            n_iter_actual = metrics_dict.get("n_iter")
            max_iter = metrics_dict.get("max_iter")
            metrics_dict.setdefault("stop_iter", int(n_iter_actual) if n_iter_actual is not None else None)
            amica_res = getattr(ica_obj, "amica_result_", None) if ica_obj is not None else None
            ll_hist = getattr(amica_res, "log_likelihood", None) if amica_res is not None else None
            if ll_hist is None and isinstance(metrics_dict.get("convergence"), dict):
                ll_hist = metrics_dict["convergence"].get("log_likelihood")
            conv_flag = (
                bool(getattr(amica_res, "converged", False))
                if amica_res is not None
                else bool(metrics_dict.get("converged", metrics_dict.get("converged_before_cap", False)))
            )
            metrics_dict.setdefault(
                "stop_reason",
                classify_jamica_stop_reason(
                    n_iter=n_iter_actual,
                    max_iter=max_iter,
                    converged=conv_flag,
                    ll_history=ll_hist,
                    solver_logs=last_fit.get("solver_logs") or [],
                ),
            )
            # Persist square whitened unmixing matrix for direct mixed-vs-float64 pairing
            if "unmixing_matrix_white" not in metrics_dict and ica_obj is not None:
                import numpy as np
                W_src = getattr(amica_res, "unmixing_matrix_white_", None) if amica_res is not None else None
                if W_src is None:
                    W_src = getattr(ica_obj, "unmixing_matrix_", None)
                if W_src is not None:
                    try:
                        metrics_dict["unmixing_matrix_white"] = np.asarray(W_src, dtype=float).tolist()
                    except Exception:
                        pass
        return out

    _wrapped_measure._nvml_50ms_wrapped = True  # type: ignore[attr-defined]
    _runner._measure_peak_memory = _wrapped_measure
    _runner.run_benchmark = _wrapped_run_benchmark


def main() -> None:
    _install_nvml_50ms_hook()
    _runner.main()


if __name__ == "__main__":
    main()
