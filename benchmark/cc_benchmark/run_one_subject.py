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

import sys
from pathlib import Path

from amica_python.benchmark import runner as _runner
from amica_python.benchmark.runner import *  # noqa: F401,F403

_RUNNERS_DIR = str(Path(__file__).resolve().parents[1] / "comparator" / "runners")
if _RUNNERS_DIR not in sys.path:
    sys.path.insert(0, _RUNNERS_DIR)


def _install_nvml_50ms_hook() -> None:
    """Wrap ``_runner._measure_peak_memory`` and ``run_benchmark`` for 50 ms NVML polling."""
    if getattr(_runner._measure_peak_memory, "_nvml_50ms_wrapped", False):
        return
    from _common import nvml_used_gb, start_nvml_sampler, stop_nvml_sampler

    orig_measure = _runner._measure_peak_memory
    orig_run_benchmark = _runner.run_benchmark
    last_nvml: dict[str, float | None] = {
        "nvml_peak_vram_gb": None,
        "nvml_post_init_gb": None,
        "nvml_interval_s": None,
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
        try:
            res = orig_measure(backend, device, fn, *args, **kwargs)
        finally:
            nvml_peak_vram_gb = stop_nvml_sampler(handle)
        last_nvml["nvml_peak_vram_gb"] = nvml_peak_vram_gb
        last_nvml["nvml_post_init_gb"] = nvml_post_init_gb
        last_nvml["nvml_interval_s"] = 0.05 if use_nvml else None
        if isinstance(res, dict):
            res["nvml_peak_vram_gb"] = nvml_peak_vram_gb
            res["nvml_post_init_gb"] = nvml_post_init_gb
            res["nvml_interval_s"] = last_nvml["nvml_interval_s"]
        return res

    def _wrapped_run_benchmark(*args, **kwargs):
        out = orig_run_benchmark(*args, **kwargs)
        metrics_dict = out[0] if isinstance(out, tuple) else out
        if isinstance(metrics_dict, dict):
            metrics_dict.setdefault("nvml_peak_vram_gb", last_nvml["nvml_peak_vram_gb"])
            metrics_dict.setdefault("nvml_post_init_gb", last_nvml["nvml_post_init_gb"])
            metrics_dict.setdefault("nvml_interval_s", last_nvml["nvml_interval_s"])
        return out

    _wrapped_measure._nvml_50ms_wrapped = True  # type: ignore[attr-defined]
    _runner._measure_peak_memory = _wrapped_measure
    _runner.run_benchmark = _wrapped_run_benchmark


def main() -> None:
    _install_nvml_50ms_hook()
    _runner.main()


if __name__ == "__main__":
    main()
