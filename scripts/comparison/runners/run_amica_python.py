"""Runner for jamica (JAX or NumPy depending on JAMICA_NO_JAX).

Reads (n_components, n_samples) from --input. jamica expects
data in (n_channels=n_components, n_samples) shape since the orchestrator
already PCA-projected.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parents[2]
for _p in (str(_HERE), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _common import load_data, parse_runner_args, peak_rss_gb, write_result
from amica_python.benchmark.provenance import (
    collect_jamica_provenance,
    configure_and_verify_backend,
)


def main() -> None:
    args, cfg = parse_runner_args()
    X = load_data(args.input)  # (n_components, n_samples)
    n_comp, n_samples = X.shape

    no_jax = os.environ.get("JAMICA_NO_JAX", "0") == "1"
    impl = "amica_python_numpy" if no_jax else "amica_python_jax"

    _plat = os.environ.get("JAX_PLATFORMS", "cpu").strip().lower()
    req_backend = "numpy" if no_jax else "jax"
    req_device = "gpu" if (not no_jax and _plat in ("cuda", "gpu", "rocm")) else "cpu"
    actual_backend, runtime_device = configure_and_verify_backend(req_backend, req_device)

    # Import after RSS-baseline measurement
    _ = peak_rss_gb()
    from jamica import Amica, AmicaConfig

    config = AmicaConfig(
        max_iter=cfg["max_iter"],
        num_mix_comps=cfg.get("n_mix", 3),
        lrate=cfg.get("lrate", 0.1),
        do_newton=cfg.get("do_newton", True),
        do_sphere=False,    # already PCA-projected by orchestrator
        do_mean=False,
    )
    model = Amica(config, random_state=cfg.get("seed", 0))

    t0 = time.perf_counter()
    result = model.fit(X)
    elapsed = time.perf_counter() - t0

    W = np.asarray(result.unmixing_matrix_white_)
    ll_history = np.asarray(result.log_likelihood).tolist()
    prov = collect_jamica_provenance(
        solver=model,
        expected_backend=req_backend,
        expected_device=req_device,
    )

    out = {
        "implementation": impl,
        "n_components": int(n_comp),
        "n_samples": int(n_samples),
        "max_iter": cfg["max_iter"],
        "fit_time_s": float(elapsed),
        "peak_rss_gb": peak_rss_gb(),
        "ll_final": float(ll_history[-1]) if ll_history else float("nan"),
        "ll_history": ll_history,
        "W": W.tolist(),
        "device": "gpu" if actual_backend == "gpu" else "cpu",
        "runtime_device": runtime_device,
        "actual_backend": actual_backend,
        "dtype": "float64",
        "n_iter": int(result.n_iter),
        "provenance": prov,
    }
    write_result(args.output, out)


if __name__ == "__main__":
    main()
