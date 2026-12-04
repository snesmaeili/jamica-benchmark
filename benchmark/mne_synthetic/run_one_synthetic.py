"""Entry-point for one synthetic (condition, seed, method) fit.

Generates / loads the cached MNE-native synthetic Raw + ground-truth
bundle, dispatches to the chosen ICA method (AMICA-Python via ``jamica.fit_ica``
OR ``mne.preprocessing.ICA`` with picard/infomax/fastica), scores against
ground truth, and writes:

  synth_<condition>_seed-NNNN_<method>.json     (v3-extended schema)
  synth_<condition>_seed-NNNN_<method>_ica.fif  (mne.preprocessing.ICA sidecar)

Protocol note
-------------
``run_one_synthetic.py`` uses each library's native MNE-integration path
(``jamica.fit_ica`` with MNE PCA + component scaling + ``do_sphere=False`` and
``mne.preprocessing.ICA.fit`` for comparators), whereas
``run_figure2_topography.py`` applies a single shared external PCA whitener
and orthogonal QR ``w0`` across all solvers.

Usage
-----
    python benchmark/mne_synthetic/run_one_synthetic.py \\
        --config benchmark/mne_synthetic/configs/benchmark_v2.json \\
        --condition clean --seed 101 --method jax_gpu \\
        --results-dir results/v2

Slurm
-----
    Array task index 1..N maps to (condition, seed):
      condition_idx = (task - 1) // n_seeds
      seed_idx      = (task - 1) %  n_seeds
    Pass --task-index instead of --condition/--seed inside the submit script.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
for _p in (str(THIS_DIR), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from generate_synthetic_raw import generate, load_config  # noqa: E402
from run_figure2_topography import (  # noqa: E402
    _block_jax_result,
    _collect_logger,
    _infomax_stop_from_log,
)
from score_ground_truth import score_one_fit  # noqa: E402


# ----------------------------- Helpers -----------------------------

def _dist_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except Exception:
        return None


def _collect_library_versions() -> dict[str, str | None]:
    return {
        "mne": _dist_version("mne"),
        "scipy": _dist_version("scipy"),
        "numpy": _dist_version("numpy"),
        "sklearn": _dist_version("scikit-learn"),
        "picard": _dist_version("python-picard"),
        "nibabel": _dist_version("nibabel"),
        "jamica": _dist_version("jamica"),
        "jax": _dist_version("jax"),
    }


def _sha256_file_if_exists(path: Path | None) -> str | None:
    if path is None or not Path(path).is_file():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ----------------------------- Dispatchers -----------------------------

def fit_amica(raw, *, backend: str, device: str, n_components: int,
              max_iter: int, random_state: int = 42,
              dtype: str = "float64", num_mix: int = 3,
              chunk_size: int | str | None = None):
    """Fit jamica on the given Raw with explicit dtype, num_mix, and chunk_size."""
    from amica_python.benchmark.provenance import (
        capture_effective_chunk_size,
        collect_jamica_provenance,
        configure_and_verify_backend,
    )

    actual_backend, runtime_device = configure_and_verify_backend(backend, device)
    from jamica import fit_ica

    amica_fit_params = {"dtype": str(dtype), "chunk_size": chunk_size}
    with capture_effective_chunk_size() as cs:
        t0 = time.perf_counter()
        ica = fit_ica(
            raw,
            n_components=int(n_components),
            max_iter=int(max_iter),
            num_mix=int(num_mix),
            random_state=int(random_state),
            fit_params=amica_fit_params,
        )
        _block_jax_result(getattr(ica, "amica_result_", None))
        elapsed = time.perf_counter() - t0

    prov = collect_jamica_provenance(
        requested_chunk_size=cs["requested_chunk_size"] if cs["captured"] else chunk_size,
        effective_chunk_size=cs["effective_chunk_size"],
        expected_backend=backend,
        expected_device=device,
    )
    amica_result = getattr(ica, "amica_result_", None)
    converged_flag = bool(getattr(amica_result, "converged", False)) if amica_result is not None else False
    actual_n_components = int(getattr(ica, "n_components_", n_components))
    return {
        "ica": ica,
        "elapsed_s": float(elapsed),
        "n_iter_actual": int(getattr(ica, "n_iter_", 0)),
        "max_iter": int(max_iter),
        "converged_before_cap": bool(
            converged_flag and int(getattr(ica, "n_iter_", 0)) < int(max_iter)),
        "n_components": actual_n_components,
        "random_state": int(random_state),
        "fit_params": {
            "backend": backend,
            "actual_backend": actual_backend,
            "device": device,
            "runtime_device": runtime_device,
            "dtype": str(dtype),
            "num_mix": int(num_mix),
            "chunk_size": chunk_size,
            "requested_chunk_size": prov["requested_chunk_size"],
            "effective_chunk_size": prov["effective_chunk_size"],
            "protocol": "jamica.fit_ica (native MNE PCA + comp_stds + do_sphere=False)",
        },
        "provenance": prov,
    }


def fit_comparator(raw, *, method: str, method_cfg: dict, n_components: int,
                   random_state: int = 42):
    """Fit mne.preprocessing.ICA for Picard / Infomax / FastICA.

    For ``method == 'infomax'``, MNE's ``infomax`` overwrites ``step = max_iter``
    on early convergence, making ``ica.n_iter_ == max_iter`` even when it stopped
    early. We enable ``verbose=True`` inside ``fit_params`` while capturing the
    ``mne`` logger and parse the true iteration count and stopping criterion via
    ``_infomax_stop_from_log``.
    """
    from amica_python.benchmark.comparators import fit_mne_ica

    max_iter = int(method_cfg.get("max_iter", 5000))
    kwargs: dict = {"max_iter": max_iter}
    fp_override: dict = {}
    if method == "picard":
        kwargs["tol"] = float(method_cfg.get("tol", 1e-6))
        fp_override.update({k: method_cfg[k] for k in ("ortho", "extended") if k in method_cfg})
    elif method == "fastica":
        kwargs["tol"] = float(method_cfg.get("tol", 1e-6))
        fp_override.update({k: method_cfg[k] for k in ("fun",) if k in method_cfg})
    elif method == "infomax":
        w_change = float(method_cfg.get("w_change", 1e-7))
        kwargs["w_change"] = w_change
        fp_override.update({k: method_cfg[k] for k in ("extended", "n_small_angle", "anneal_deg") if k in method_cfg})
        fp_override["verbose"] = True
    else:
        raise ValueError(f"Unknown comparator method: {method!r}")

    if fp_override:
        kwargs["fit_params_override"] = fp_override

    extra_outcome: dict = {}
    if method == "infomax":
        with _collect_logger("mne") as log_messages:
            ica, elapsed, used_fp = fit_mne_ica(
                raw, method, int(n_components), int(random_state), **kwargs
            )
        w_change_eff = float(used_fp.get("w_change", kwargs["w_change"]))
        anneal_deg_eff = float(used_fp.get("anneal_deg", 60.0))
        n_small_angle_eff = used_fp.get("n_small_angle", 20)
        if log_messages:
            actual_n_iter, stopping_reason, final_change, final_angle = _infomax_stop_from_log(
                log_messages,
                max_iter=max_iter,
                w_change=w_change_eff,
                anneal_deg=anneal_deg_eff,
                n_small_angle=n_small_angle_eff,
            )
            library_returned = int(getattr(ica, "_library_returned_n_iter_", getattr(ica, "n_iter_", 0)))
        elif hasattr(ica, "_stopping_reason_"):
            # fit_mne_ica (PR E / R2-06) captured MNE's logger internally and
            # attached true n_iter_, _library_returned_n_iter_, _stopping_reason_.
            actual_n_iter = int(getattr(ica, "n_iter_", max_iter))
            stopping_reason = str(getattr(ica, "_stopping_reason_"))
            library_returned = int(getattr(ica, "_library_returned_n_iter_", actual_n_iter))
            final_change = None
            final_angle = None
        else:
            actual_n_iter, stopping_reason, final_change, final_angle = _infomax_stop_from_log(
                log_messages,
                max_iter=max_iter,
                w_change=w_change_eff,
                anneal_deg=anneal_deg_eff,
                n_small_angle=n_small_angle_eff,
            )
            library_returned = int(getattr(ica, "n_iter_", 0))
        hit_cap = stopping_reason == "iteration cap"
        converged = (not hit_cap) and ("not recoverable" not in stopping_reason) and ("unresolved" not in stopping_reason)
        n_iter_actual = int(actual_n_iter)
        extra_outcome = {
            "library_returned_n_iter": library_returned,
            "stopping_reason": stopping_reason,
            "final_weight_change": final_change,
            "final_angle_degrees": final_angle,
        }
        # Strip internal logging toggle from recorded fit_params
        used_fp = {k: v for k, v in used_fp.items() if k != "verbose"}
    else:
        ica, elapsed, used_fp = fit_mne_ica(
            raw, method, int(n_components), int(random_state), **kwargs
        )
        n_iter_actual = int(getattr(ica, "n_iter_", 0))
        converged = bool(n_iter_actual < max_iter)

    actual_n_components = int(getattr(ica, "n_components_", n_components))
    out = {
        "ica": ica,
        "elapsed_s": float(elapsed),
        "n_iter_actual": n_iter_actual,
        "max_iter": max_iter,
        "converged_before_cap": bool(converged),
        "n_components": actual_n_components,
        "random_state": int(random_state),
        "fit_params": used_fp,
    }
    out.update(extra_outcome)
    return out


# ----------------------------- Unmixing extraction -----------------------------

def extract_sensor_space_matrices(ica, raw):
    """Return (A_hat (n_ch, n_comp), S_hat (n_comp, n_samples), W_hat (n_comp, n_ch))."""
    A_hat = np.asarray(ica.get_components(), dtype=np.float64)
    S_hat = np.asarray(ica.get_sources(raw).get_data(), dtype=np.float64)
    n_comp = int(ica.n_components_) if hasattr(ica, "n_components_") else A_hat.shape[1]
    W_hat = np.asarray(ica.unmixing_matrix_, dtype=np.float64) @ np.asarray(
        ica.pca_components_[:n_comp], dtype=np.float64)
    return A_hat, S_hat, W_hat


# ----------------------------- Task-index mapping -----------------------------

def resolve_task_index(config: dict, task_index: int) -> tuple[str, int]:
    """Slurm array index 1..N -> (condition_id, seed)."""
    conditions = [c["id"] for c in config["conditions"]]
    seeds = list(config["seeds"])
    n_conditions = len(conditions)
    n_seeds = len(seeds)
    total = n_conditions * n_seeds
    if not (1 <= int(task_index) <= total):
        raise ValueError(
            f"--task-index must be in [1, {total}]; got {task_index}")
    idx = int(task_index) - 1
    cond_idx = idx // n_seeds
    seed_idx = idx % n_seeds
    return conditions[cond_idx], int(seeds[seed_idx])


# ----------------------------- Output -----------------------------

def output_filename(condition: str, seed: int, method_tag: str) -> str:
    return f"synth_{condition}_seed-{int(seed):04d}_{method_tag}.json"


def build_document(*, raw, gt_bundle, condition_id, seed, method_tag,
                   method_cfg, fit_summary, ground_truth_block,
                   config_path: Path, fingerprint: str,
                   random_state: int | None = None):
    """Assemble the v3-schema-compatible JSON for one synthetic fit."""
    from amica_python.benchmark.provenance import detect_harness_commit, detect_jamica_commit

    fit_runtime = float(fit_summary["elapsed_s"])
    n_iter_actual = int(fit_summary["n_iter_actual"])
    family = method_cfg.get("family")
    backend = method_cfg.get("backend") if family == "amica" else method_tag
    device = method_cfg.get("device") if family == "amica" else "cpu"

    ica_obj = fit_summary.get("ica")
    actual_n_components = int(
        getattr(
            ica_obj,
            "n_components_",
            fit_summary.get("n_components", gt_bundle["A_true"].shape[1]),
        )
    )
    eff_random_state = (
        int(random_state)
        if random_state is not None
        else fit_summary.get("random_state")
    )

    gt_meta = gt_bundle.get("meta") or {}
    cfg_rel = gt_meta.get("config_relevant") or {}
    highpass_hz = (cfg_rel.get("preprocess") or {}).get("highpass_hz")
    if highpass_hz is None:
        highpass_hz = raw.info.get("highpass")
    if highpass_hz is not None:
        highpass_hz = float(highpass_hz)

    lib_versions = _collect_library_versions()
    harness_commit = detect_harness_commit()
    jamica_commit, jamica_commit_source = detect_jamica_commit()
    config_sha256 = _sha256_file_if_exists(config_path)
    data_sha256 = gt_bundle.get("raw_sha256") or gt_meta.get("raw_sha256")

    common_prov = {
        "harness_commit": harness_commit,
        "jamica_commit": jamica_commit,
        "jamica_commit_source": jamica_commit_source,
        "library_versions": lib_versions,
        "config_sha256": config_sha256,
        "data_sha256": data_sha256,
    }
    if "provenance" in fit_summary and isinstance(fit_summary["provenance"], dict):
        merged_prov = {**common_prov, **fit_summary["provenance"]}
    else:
        merged_prov = {
            **common_prov,
            "actual_backend": backend,
            "device": device,
        }

    doc = {
        "_schema_version": "3.0",
        "_run": {
            "timestamp": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "hostname": platform.node(),
            "pipeline_script": "benchmark/mne_synthetic/run_one_synthetic.py",
            "python_version": sys.version.split()[0],
            "slurm_job_id": os.environ.get("SLURM_JOB_ID", "local"),
            "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
            "slurm_cpus_per_task": os.environ.get("SLURM_CPUS_PER_TASK"),
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
            "mkl_num_threads": os.environ.get("MKL_NUM_THREADS"),
            "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
            "harness_commit": harness_commit,
            "jamica_commit": merged_prov.get("jamica_commit", jamica_commit),
            "jamica_commit_source": merged_prov.get("jamica_commit_source", jamica_commit_source),
            "library_versions": lib_versions,
            "provenance": merged_prov,
        },
        "_data": {
            "dataset": "mne_sample_synth",
            "subject": "sample",
            "modality": "eeg",
            "n_channels": int(len(raw.ch_names)),
            "n_samples": int(raw.n_times),
            "sfreq": float(raw.info["sfreq"]),
            "duration_s": float(raw.n_times) / float(raw.info["sfreq"]),
            "highpass_hz": highpass_hz,
            "reference": "average",
            "data_sha256": data_sha256,
        },
        "_synthetic": {
            "schema_version": gt_meta.get("schema_version"),
            "condition_id": condition_id,
            "seed": int(seed),
            "random_state": eff_random_state,
            "method_tag": method_tag,
            "n_true_sources": int(gt_bundle["A_true"].shape[1]),
            "fingerprint": fingerprint,
            "config_path": str(config_path),
            "config_sha256": config_sha256,
            "data_sha256": data_sha256,
            "label_random_state_resolved": gt_meta.get("label_random_state_resolved"),
            "vertex_records": gt_bundle["vertex_records"],
            "source_waveform_spec": gt_bundle.get("source_waveform_spec") or gt_meta.get("source_waveform_spec", []),
            "source_statistics": gt_meta.get("source_statistics"),
            "contamination": gt_meta.get("contamination"),
        },
    }
    method_payload = {
        "method": method_tag,
        "backend": backend,
        "device": device,
        "family": family,
        "runtime_s": fit_runtime,
        "time": fit_runtime,
        "n_iter": n_iter_actual,
        "actual_n_iter": n_iter_actual,
        "max_iter": int(fit_summary["max_iter"]),
        "converged_before_cap": bool(fit_summary["converged_before_cap"]),
        "n_components": actual_n_components,
        "random_state": eff_random_state,
        "n_channels": int(len(raw.ch_names)),
        "n_samples": int(raw.n_times),
        "sfreq": float(raw.info["sfreq"]),
        "hostname": platform.node(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", "local"),
        "fit_params": dict(fit_summary.get("fit_params") or {}),
        "library_versions": lib_versions,
        "provenance": merged_prov,
        "ground_truth": ground_truth_block,
    }
    for extra_key in ("library_returned_n_iter", "stopping_reason", "final_weight_change", "final_angle_degrees"):
        if extra_key in fit_summary:
            method_payload[extra_key] = fit_summary[extra_key]
    doc[method_tag] = method_payload
    return doc


# ----------------------------- Main -----------------------------

def main():
    parser = argparse.ArgumentParser(
        description="One (condition, seed, method) fit for the MNE-native synthetic benchmark.")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--method", required=True, type=str,
                        help="Method tag (key into config.methods).")
    parser.add_argument("--results-dir", required=True, type=Path,
                        help="Directory where the JSON + .fif sidecar are written.")
    parser.add_argument("--cache-dir", default=None, type=Path,
                        help="Cache dir for generated Raw + GT. "
                             "Default: <results-dir>/cache")
    parser.add_argument("--condition", default=None, type=str,
                        help="Condition id from config.conditions; mutually exclusive with --task-index.")
    parser.add_argument("--seed", default=None, type=int,
                        help="Seed (must be in config.seeds); mutually exclusive with --task-index.")
    parser.add_argument("--task-index", default=None, type=int,
                        help="Slurm array index 1..N. Derives (condition, seed) via the mapping in resolve_task_index.")
    parser.add_argument("--random-state", default=None, type=int,
                        help="Per-fit random state (ICA init seed). Defaults to simulation seed when "
                             "config.preprocess.ica_random_state_mode=='seed', else 42.")
    parser.add_argument("--max-iter", default=None, type=int,
                        help="Override config.methods.<method>.max_iter.")
    parser.add_argument("--force-regenerate", action="store_true",
                        help="Ignore Raw + GT cache, regenerate.")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.method not in config["methods"]:
        sys.exit(f"--method must be one of {list(config['methods'])}; got {args.method!r}")
    method_cfg = dict(config["methods"][args.method])
    if args.max_iter is not None:
        method_cfg["max_iter"] = int(args.max_iter)

    # Resolve (condition, seed)
    if args.task_index is not None:
        if args.condition is not None or args.seed is not None:
            sys.exit("Pass either --task-index OR (--condition AND --seed), not both.")
        condition_id, seed_val = resolve_task_index(config, args.task_index)
    else:
        if args.condition is None or args.seed is None:
            sys.exit("Must pass either --task-index OR (--condition AND --seed).")
        condition_id = args.condition
        seed_val = int(args.seed)
        if condition_id not in {c["id"] for c in config["conditions"]}:
            sys.exit(f"Unknown condition {condition_id!r}.")

    cond_cfg = next(c for c in config["conditions"] if c["id"] == condition_id)
    if args.random_state is not None:
        fit_random_state = int(args.random_state)
    elif str(config.get("preprocess", {}).get("ica_random_state_mode", "")).lower() == "seed":
        fit_random_state = int(seed_val)
    else:
        fit_random_state = 42

    results_dir = args.results_dir
    results_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.cache_dir or (results_dir / "cache")

    print(f"[{args.method}] condition={condition_id} seed={seed_val} "
          f"random_state={fit_random_state} results={results_dir}", flush=True)

    # --- Generate / load synthetic Raw + GT ---
    gt_bundle = generate(config, condition_id, seed_val, cache_dir,
                         force=args.force_regenerate, verbose=True)
    raw = gt_bundle["raw"]
    n_components = int(cond_cfg.get("pca_n_components", config["preprocess"]["pca_n_components"]))

    # --- Dispatch the fit ---
    family = method_cfg.get("family")
    if family == "amica":
        fit_summary = fit_amica(
            raw,
            backend=method_cfg["backend"],
            device=method_cfg["device"],
            n_components=n_components,
            max_iter=int(method_cfg["max_iter"]),
            random_state=fit_random_state,
            dtype=str(method_cfg.get("dtype", "float64")),
            num_mix=int(method_cfg.get("num_mix", 3)),
            chunk_size=method_cfg.get("chunk_size", None),
        )
    elif family == "comparator":
        fit_summary = fit_comparator(
            raw,
            method=method_cfg["method"],
            method_cfg=method_cfg,
            n_components=n_components,
            random_state=fit_random_state,
        )
    else:
        sys.exit(f"Unknown method family {family!r} for {args.method!r}")

    ica = fit_summary["ica"]
    print(f"  fit took {fit_summary['elapsed_s']:.2f}s; "
          f"n_comp={fit_summary['n_components']}; "
          f"n_iter={fit_summary['n_iter_actual']}/{fit_summary['max_iter']}; "
          f"converged={fit_summary['converged_before_cap']}", flush=True)

    # --- Extract sensor-space matrices ---
    A_hat, S_hat, W_hat = extract_sensor_space_matrices(ica, raw)
    A_true = np.asarray(gt_bundle["A_true"], dtype=np.float64)
    S_true = np.asarray(gt_bundle["S_true"], dtype=np.float64)

    # --- Score against ground truth ---
    sfreq = float(raw.info["sfreq"])
    ground_truth_block = score_one_fit(
        A_true=A_true, A_hat=A_hat, S_true=S_true, S_hat=S_hat,
        W_hat=W_hat, sfreq=sfreq, X_observed=raw.get_data())
    if "mir_vs_truth_error" in ground_truth_block:
        print(f"  [ERROR] mir_vs_truth failed: {ground_truth_block['mir_vs_truth_error']}", flush=True)
    print(f"  GT: r_topo_median={ground_truth_block['r_topo_median']:.4f} "
          f"r_topo_min={ground_truth_block['r_topo_min']:.4f} "
          f"amari={ground_truth_block['amari_index']:.4f}", flush=True)

    # --- Build JSON document ---
    doc = build_document(
        raw=raw, gt_bundle=gt_bundle, condition_id=condition_id, seed=seed_val,
        method_tag=args.method, method_cfg=method_cfg,
        fit_summary=fit_summary, ground_truth_block=ground_truth_block,
        config_path=args.config,
        fingerprint=gt_bundle["cache_paths"]["fingerprint"],
        random_state=fit_random_state)

    json_path = results_dir / output_filename(condition_id, seed_val, args.method)
    fif_path = json_path.with_name(json_path.stem + "_ica.fif")
    json_path.write_text(json.dumps(doc, indent=4), encoding="utf-8")
    try:
        ica.save(fif_path, overwrite=True, verbose="WARNING")
    except Exception as exc:
        print(f"  [warn] failed to save .fif sidecar {fif_path}: {exc}", flush=True)

    print(f"  wrote {json_path}", flush=True)


if __name__ == "__main__":
    main()
