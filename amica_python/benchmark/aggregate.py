"""Aggregate per-run v3 JSONs into the canonical benchmark CSVs.

Reads:
  - benchmark_sub-XX_hp*_<method>.json (v3 schema, written by runner / comparators)
  - benchmark_sub-XX_hp*_<method>_ica.fif sidecars (optional)

Writes:
  - <output_dir>/benchmark_results.csv      (one row per (subject, method))
  - <output_dir>/component_metrics.csv      (one row per (subject, method, component))
  - <output_dir>/iteration_trace.csv        (one row per (subject, method, iteration))

CLI:
  python -m amica_python.benchmark.aggregate \\
      --results-dir results/v3_pilot_2000 \\
      --output-dir  results/v3_pilot_2000

Python:
  from amica_python.benchmark.aggregate import discover_runs, benchmark_row
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .schema import (
    BENCHMARK_RESULTS_COLUMNS,
    COMPONENT_METRICS_COLUMNS,
    ITERATION_TRACE_COLUMNS,
    SCHEMA_VERSION,
    RunPayload,
    schema_major,
)


METHOD_DISPLAY = {
    "jax_gpu": "AMICA-Python (JAX-GPU)",
    "jax_cpu": "AMICA-Python (JAX-CPU)",
    "numpy_cpu": "AMICA-Python (NumPy-CPU)",
    "picard_cpu": "Picard",
    "fastica_cpu": "FastICA",
    "infomax_cpu": "Infomax",
}


def _content_run_id(subject, tag, payload, data_block) -> str:
    """Content-derived run identity: `subject__tag` + a short hash of the fields
    that distinguish variants (seed / iteration cap / components / dtype / chunk /
    input), so two seeds or two iteration caps do NOT collapse onto one run_id and
    silently mix in the component and iteration CSVs.
    """
    ident = {
        "dataset": data_block.get("dataset"),
        "subject": subject,
        "backend": payload.get("backend"),
        "device": payload.get("device"),
        "seed": _recorded_seed(payload, data_block),
        "max_iter": payload.get("max_iter"),
        "n_iter": payload.get("actual_n_iter") or payload.get("n_iter"),
        "n_components": payload.get("n_components"),
        "dtype": payload.get("dtype"),
        "chunk_size": payload.get("chunk_size"),
        "input_file": data_block.get("input_file"),
    }
    digest = hashlib.sha1(
        json.dumps(ident, sort_keys=True, default=str).encode()
    ).hexdigest()[:10]
    return f"{subject}__{tag}__{digest}"


def discover_runs(results_dir: Path):
    """Yield RunPayload for each method JSON found in results_dir."""
    for json_path in sorted(results_dir.glob("benchmark_sub-*.json")):
        if "_ica.fif" in json_path.name:
            continue
        try:
            doc = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"WARN: skipping {json_path.name}: {exc}")
            continue
        # Compare on MAJOR version so a compatible minor bump (3.1) is not
        # silently warn-and-dropped like an incompatible schema. Only a differing
        # major (or an absent version) is a hard skip.
        doc_version = doc.get("_schema_version")
        if schema_major(doc_version) != schema_major(SCHEMA_VERSION):
            print(f"WARN: skipping {json_path.name}: schema {doc_version!r} "
                  f"incompatible with v{SCHEMA_VERSION}")
            continue
        if doc_version != SCHEMA_VERSION:
            print(f"NOTE: {json_path.name}: schema {doc_version!r} "
                  f"(minor differs from v{SCHEMA_VERSION}; accepted)")
        data_block = doc.get("_data", {})
        run_block = doc.get("_run", {}) if isinstance(doc.get("_run"), dict) else {}
        # The first non-underscore dict is the method payload.
        payload = None
        method_key = None
        for k, v in doc.items():
            if k.startswith("_") or not isinstance(v, dict):
                continue
            payload = v
            method_key = k
            break
        if payload is None:
            print(f"WARN: skipping {json_path.name}: no method payload")
            continue
        # Derive the method tag from PAYLOAD fields (backend+device), not by
        # splitting the filename on the "hp1.0hz_" literal. The literal collapsed
        # every backend and any non-1.0 Hz high-pass into a single label; the
        # payload carries the true backend/device that produced the row.
        backend = payload.get("backend")
        device = payload.get("device")
        if backend and device:
            tag = f"{backend}_{device}"
        elif backend:
            tag = str(backend)
        else:
            tag = method_key
        stem = json_path.stem
        ica_fif = json_path.with_name(stem + "_ica.fif")
        ica_fif_path = ica_fif if ica_fif.exists() else None

        run_id = _content_run_id(data_block.get("subject", "?"), tag, payload, data_block)
        method_label = METHOD_DISPLAY.get(tag, payload.get("method") or tag)
        hardware = _resolve_hardware(device, payload, run_block)
        yield RunPayload(
            dataset=data_block.get("dataset", "?"),
            subject=data_block.get("subject", "?"),
            run_id=run_id,
            method=method_label,
            backend=backend,
            device=device,
            hardware=hardware,
            json_path=json_path,
            ica_fif_path=ica_fif_path,
            payload=payload,
            data_block=data_block,
            run_block=run_block,
            schema_version=doc_version,
        )


def _safe_get(d, *keys, default=None):
    cur = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur or cur[k] is None:
            return default
        cur = cur[k]
    return cur


def _resolve_hardware(device: str | None, payload: dict, run_block: dict) -> str | None:
    """Resolve compute hardware (GPU model or CPU model) instead of cluster hostname (R4-13)."""
    dev_lower = str(device or "").strip().lower()
    prov = run_block.get("provenance") if isinstance(run_block, dict) else None
    if dev_lower in ("gpu", "cuda", "rocm"):
        for cand in (
            payload.get("runtime_device"),
            _safe_get(prov, "device"),
            _safe_get(prov, "gpu_slice"),
        ):
            if cand and str(cand).strip().lower() not in ("gpu", "cuda"):
                return str(cand)
    else:
        for cand in (
            _safe_get(prov, "cpu_model"),
            run_block.get("cpu_model") if isinstance(run_block, dict) else None,
            payload.get("cpu_model"),
            payload.get("runtime_device"),
            _safe_get(prov, "device"),
        ):
            if cand and str(cand).strip().lower() not in ("cpu", "tfrt_cpu_0"):
                return str(cand)
    # Fallback for legacy JSONs lacking device/CPU model strings
    return payload.get("hostname") or (run_block.get("hostname") if isinstance(run_block, dict) else None)


def _git_commit(cwd: Path) -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(cwd), "rev-parse", "HEAD"],
                             capture_output=True, text=True)
        return out.stdout.strip() or None
    except Exception:
        return None


def aggregator_meta() -> dict:
    """When/where THIS CSV was aggregated — stamped identically onto every row."""
    return {
        "aggregated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "aggregator_commit": _git_commit(Path(__file__).resolve().parent),
    }


def _recorded_seed(p: dict, d: dict):
    """The seed actually recorded for this run, or None (never a constant).

    The runner records `random_state` in the method payload for exactly this
    purpose (seed-robustness sweeps); older/comparator payloads may carry `seed`
    or a nested `fit_params.random_state`. A hard-coded constant here collapsed
    every seed of a sweep into fake duplicates.
    """
    for value in (p.get("random_state"), p.get("seed"),
                  _safe_get(p, "fit_params", "random_state"), d.get("random_seed")):
        if value is not None:
            return value
    return None


# Which library IS each MNE comparator, so a Picard row is not labelled with a
# stray sklearn/picard version that merely happens to be installed.
_METHOD_LIBRARY = {"picard": "picard", "fastica": "sklearn", "infomax": "mne"}


def _impl_identity(run: RunPayload):
    """(version, commit, commit_source) of the implementation that produced this row.

    Comparator rows are checked FIRST: they carry `library_versions`, and their
    identity is that library — not the `amica` package. Only a row whose backend
    is NOT a known comparator method may adopt the `_run.provenance` package
    identity, so a legacy Picard doc (comparator backend, missing
    library_versions, carrying a stray amica provenance block from the old
    build_v3_document) is never mislabelled as the amica build.
    """
    backend = str(run.backend or run.payload.get("method") or "").lower()
    libs = run.payload.get("library_versions")
    if isinstance(libs, dict) and libs:
        lib_key = _METHOD_LIBRARY.get(backend)
        if lib_key and libs.get(lib_key):
            return libs[lib_key], None, None
        for key in ("picard", "sklearn", "mne"):  # deterministic best-effort
            if libs.get(key):
                return libs[key], None, None
    if backend not in _METHOD_LIBRARY:  # never adopt amica provenance for a comparator row
        prov = run.run_block.get("provenance") if isinstance(run.run_block, dict) else None
        if isinstance(prov, dict):
            for entry in (prov.get("packages") or {}).values():
                if isinstance(entry, dict) and entry.get("version"):
                    return entry.get("version"), entry.get("commit"), entry.get("commit_source")
            if prov.get("jamica_version"):
                commit = prov.get("jamica_commit")
                if commit == "unknown":
                    commit = None
                return prov.get("jamica_version"), commit, prov.get("jamica_commit_source")
    return None, None, None


def benchmark_row(
    run: RunPayload,
    agg_meta: dict | None = None,
    *,
    n_subjects: int = 1,
) -> dict:
    p = run.payload
    d = run.data_block
    if agg_meta is None:
        agg_meta = aggregator_meta()
    seed = _recorded_seed(p, d)
    if seed is None:
        print(f"WARN: {run.run_id}: no recorded seed in payload; random_seed=None")
    impl_version, impl_commit, impl_commit_source = _impl_identity(run)
    rb = run.run_block if isinstance(run.run_block, dict) else {}
    duration_s = d.get("duration_s")
    duration_min = float(duration_s) / 60.0 if duration_s is not None else None
    # Best-effort iclabel percentages (skip if onnxruntime errored).
    iclabel = p.get("iclabel") if isinstance(p.get("iclabel"), dict) else {}
    has_icl = isinstance(iclabel, dict) and "error" not in iclabel
    n_comp = int(p.get("n_components") or 0) or None

    def _pct(count):
        if not has_icl or count is None or not n_comp:
            return None
        return 100.0 * float(count) / float(n_comp)

    return {
        "dataset": run.dataset,
        "subject": run.subject,
        "run_id": run.run_id,
        "method": run.method,
        "backend": run.backend,
        "device": run.device,
        "hardware": run.hardware,
        "n_samples": d.get("n_samples"),
        "duration_min": duration_min,
        "sfreq": d.get("analysis_sfreq"),
        "n_channels_input": d.get("n_loaded_channels"),
        "n_channels_ica": d.get("n_channels"),
        "n_components": p.get("n_components"),
        "rank": p.get("rank") or d.get("rank"),
        "kappa_channels": d.get("kappa_channels"),
        "kappa_effective": d.get("kappa_effective"),
        "highpass": p.get("highpass_hz") or d.get("highpass_hz") or d.get("hp_freq"),
        "lowpass": p.get("lowpass_hz") if p.get("lowpass_hz") is not None else d.get("lowpass_hz"),
        "notch": p.get("notch_hz") if p.get("notch_hz") is not None else d.get("notch_hz"),
        "reference": p.get("reference") or d.get("reference"),
        "random_seed": seed,
        "n_iter_requested": p.get("max_iter") or p.get("n_iter"),
        "n_iter_actual": p.get("actual_n_iter") or p.get("n_iter"),
        "max_iter": p.get("max_iter"),
        "tol": p.get("tol") if p.get("tol") is not None else p.get("w_change"),
        "converged_before_cap": p.get("converged_before_cap"),
        "fit_runtime_s": p.get("runtime_s"),
        "total_runtime_s": p.get("total_runtime_s"),
        "jit_compile_s": p.get("jit_compile_s"),
        "steady_iter_s": p.get("steady_iter_s"),
        "dtype": p.get("dtype"),
        "peak_memory_gb": p.get("peak_memory_gb"),
        "peak_cpu_ram_gb": p.get("peak_cpu_ram_gb"),
        "peak_vram_gb": p.get("peak_vram_gb"),
        "mir_bits_per_sample": _safe_get(p, "complete_mir", "bits_per_sample"),
        "mir_kbits_s": _safe_get(p, "complete_mir", "kbits_per_sec"),
        "pmi_input_mean_bits": _safe_get(p, "pmi", "scalp_PMI_mean"),
        "pmi_source_mean_bits": _safe_get(p, "pmi", "source_PMI_mean"),
        "remnant_pmi_percent": _safe_get(p, "pmi", "remnant_PMI_percent"),
        "nd_5_percent": _safe_get(p, "dipolarity", "nd_5_percent"),
        "nd_10_percent": _safe_get(p, "dipolarity", "nd_10_percent"),
        "iclabel_brain_percent": _pct(iclabel.get("brain") if has_icl else None),
        "iclabel_eye_percent": _pct(iclabel.get("eye") if has_icl else None),
        "iclabel_muscle_percent": _pct(iclabel.get("muscle") if has_icl else None),
        "reconstruction_error": p.get("reconstruction_error"),
        "schema_version": run.schema_version,
        "run_timestamp": rb.get("timestamp"),
        "harness_commit": rb.get("harness_commit") or _safe_get(rb, "provenance", "harness_commit"),
        "implementation_version": impl_version,
        "implementation_commit": impl_commit,
        # Flags when version (installed dist) and commit (AMICA_SRC checkout) can
        # describe different builds: 'amica_src' | 'direct_url' | None.
        "implementation_commit_source": impl_commit_source,
        "aggregated_at": agg_meta.get("aggregated_at"),
        "aggregator_commit": agg_meta.get("aggregator_commit"),
        # POSIX forward-slashes so a row aggregated on Windows still points
        # somewhere resolvable (the committed paper CSVs had broken Windows paths).
        "result_path": run.json_path.as_posix(),
        "figure_status": "ok",
        "claims_allowed": _claims_for_one_row(d, p, n_subjects=n_subjects),
        "notes": "",
    }


def _claims_for_one_row(data_block: dict, payload: dict, *, n_subjects: int = 1) -> str:
    """Claims verdict using the dataset's aggregated subject count (R4-13)."""
    from .schema import claims_allowed_for
    k_ch = data_block.get("kappa_channels")
    return claims_allowed_for(k_ch, n_subjects=int(n_subjects))


def component_rows(run: RunPayload):
    """Per-component rows for ``component_metrics.csv``.

    When ``iclabel.class_probs`` is recorded (full 7-class probability matrix),
    ``iclabel_brain`` / ``iclabel_muscle`` / ``iclabel_eye`` carry the true
    per-component probability for every component (R4-13). For legacy JSONs
    recording only 1-D argmax ``probs``, non-argmax classes are ``None`` and
    ``notes`` explicitly records ``iclabel_argmax_only``.
    """
    p = run.payload
    iclabel = p.get("iclabel") if isinstance(p.get("iclabel"), dict) else {}
    has_icl = isinstance(iclabel, dict) and "error" not in iclabel
    labels = iclabel.get("labels") if has_icl else None
    probs = iclabel.get("probs") if has_icl else None
    class_probs = iclabel.get("class_probs") if (has_icl and isinstance(iclabel.get("class_probs"), dict)) else None
    kurt_vals = _safe_get(p, "kurtosis", "kurtosis_values")
    dipolarity = p.get("dipolarity") if isinstance(p.get("dipolarity"), dict) else {}
    rho_per_ic = dipolarity.get("rho_per_ic") if isinstance(dipolarity, dict) and "error" not in dipolarity else None
    dipole_x_arr = dipolarity.get("dipole_x") if isinstance(dipolarity, dict) else None
    dipole_y_arr = dipolarity.get("dipole_y") if isinstance(dipolarity, dict) else None
    dipole_z_arr = dipolarity.get("dipole_z") if isinstance(dipolarity, dict) else None
    n_comp = int(p.get("n_components") or 0)
    rows = []

    def _cls_prob(cls_key: str, aliases: tuple[str, ...], idx: int, label_i, prob_i):
        if class_probs is not None:
            arr = class_probs.get(cls_key)
            if arr is not None and idx < len(arr) and arr[idx] is not None:
                return float(arr[idx])
        if label_i in aliases and prob_i is not None:
            return float(prob_i)
        return None

    row_note = "" if (not has_icl or class_probs is not None) else "iclabel_argmax_only"
    for i in range(n_comp):
        label_i = (labels[i] if labels and i < len(labels) else None)
        prob_i = (probs[i] if probs and i < len(probs) else None)
        rv_i = (rho_per_ic[i] if rho_per_ic and i < len(rho_per_ic) else None)
        rows.append({
            "run_id": run.run_id,
            "method": run.method,
            "subject": run.subject,
            "component": i,
            "dipole_residual_variance_percent": float(rv_i) if rv_i is not None else None,
            "dipole_x": float(dipole_x_arr[i]) if dipole_x_arr and i < len(dipole_x_arr) and dipole_x_arr[i] is not None else None,
            "dipole_y": float(dipole_y_arr[i]) if dipole_y_arr and i < len(dipole_y_arr) and dipole_y_arr[i] is not None else None,
            "dipole_z": float(dipole_z_arr[i]) if dipole_z_arr and i < len(dipole_z_arr) and dipole_z_arr[i] is not None else None,
            "iclabel_brain": _cls_prob("brain", ("brain",), i, label_i, prob_i),
            "iclabel_muscle": _cls_prob("muscle", ("muscle", "muscle artifact"), i, label_i, prob_i),
            "iclabel_eye": _cls_prob("eye", ("eye", "eye blink"), i, label_i, prob_i),
            "kurtosis": float(kurt_vals[i]) if (kurt_vals and i < len(kurt_vals) and kurt_vals[i] is not None) else None,
            "variance_explained": None,
            "topomap_path": None,
            "notes": row_note,
        })
    return rows


def iteration_trace_rows(run: RunPayload):
    """AMICA per-iteration log-likelihood + cumulative elapsed_s (R4-13).

    Uses ``convergence.elapsed_times`` when available; otherwise computes
    cumulative sums of ``convergence.iteration_times`` so ``elapsed_s`` is
    always monotonic cumulative wall time rather than per-step durations.
    """
    conv = run.payload.get("convergence")
    if not isinstance(conv, dict):
        return []
    ll = conv.get("log_likelihood") or []
    elapsed_times = conv.get("elapsed_times") or []
    iter_times = conv.get("iteration_times") or []

    cum_elapsed: list[float | None] = []
    if elapsed_times and len(elapsed_times) >= len(ll):
        cum_elapsed = [float(x) if x is not None else None for x in elapsed_times[: len(ll)]]
    elif iter_times:
        running = 0.0
        for idx in range(len(ll)):
            if idx < len(iter_times) and iter_times[idx] is not None:
                running += float(iter_times[idx])
                cum_elapsed.append(running)
            else:
                cum_elapsed.append(None)
    else:
        cum_elapsed = [None] * len(ll)

    rows = []
    for i, ll_i in enumerate(ll):
        rows.append({
            "run_id": run.run_id,
            "method": run.method,
            "subject": run.subject,
            "iteration": i + 1,
            "log_likelihood": float(ll_i) if ll_i is not None else None,
            "mir_kbits_s": None,
            "pmi_source_mean_bits": None,
            "remnant_pmi_percent": None,
            "step_size": None,
            "gradient_norm": None,
            "elapsed_s": cum_elapsed[i] if i < len(cum_elapsed) else None,
        })
    return rows


def summary_table(results_dir, subject=None, *, prefer_fixed=True):
    """Quick 4-way comparison table from a results directory.

    Loads every ``benchmark_sub-XX_hp*_<method>.json`` (or the matching
    ``_fixed.json`` when ``prefer_fixed=True``), pulls the headline columns,
    and returns a tidy DataFrame ready for ``DataFrame.to_string`` or
    ``display``.

    Parameters
    ----------
    results_dir : path-like
        Directory containing the per-method JSONs.
    subject : int, optional
        Filter to a single subject. Default: all subjects in the directory.
    prefer_fixed : bool, default True
        When both ``*.json`` and ``*_fixed.json`` exist for a method, use the
        ``_fixed`` variant.

    Returns
    -------
    pandas.DataFrame
        Columns: ``method, subject, kappa_effective, runtime_s, n_iter,
        mir_kbits_s, log2_abs_det_W, remnant_pmi_percent, brain, muscle, eye,
        other, channel_noise``.
    """
    results_dir = Path(results_dir)
    json_paths = sorted(results_dir.glob("benchmark_sub-*.json"))
    if prefer_fixed:
        fixed_stems = {p.stem.removesuffix("_fixed") for p in json_paths if p.stem.endswith("_fixed")}
        json_paths = [p for p in json_paths if not (p.stem in fixed_stems and not p.stem.endswith("_fixed"))]
    rows = []
    for jp in json_paths:
        if "_ica.fif" in jp.name:
            continue
        try:
            doc = json.loads(jp.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        data = doc.get("_data", {}) or {}
        sub = data.get("subject")
        if subject is not None and sub not in (f"sub-{int(subject):02d}", f"sub-{int(subject):03d}"):
            continue
        method_key = next(
            (k for k in ("amica", "picard", "fastica", "infomax") if k in doc),
            None,
        )
        if method_key is None:
            continue
        block = doc.get(method_key, {}) or {}
        cm = block.get("complete_mir", {}) or {}
        pmi = block.get("pmi", {}) or {}
        icl = block.get("iclabel", {}) or {}
        method_label = METHOD_DISPLAY.get(f"{block.get('backend', method_key)}_{block.get('device', 'cpu')}", method_key)
        rows.append({
            "method": method_label,
            "subject": sub,
            "kappa_effective": float(data.get("kappa_effective", float("nan"))),
            "runtime_s": float(block.get("runtime_s", float("nan"))),
            "n_iter": int(block.get("n_iter", 0) or 0),
            "mir_kbits_s": cm.get("kbits_per_sec", float("nan")) if "error" not in cm else float("nan"),
            "log2_abs_det_W": cm.get("log2_abs_det_W", float("nan")) if "error" not in cm else float("nan"),
            "remnant_pmi_percent": pmi.get("remnant_PMI_percent", float("nan")) if "error" not in pmi else float("nan"),
            "brain": int(icl.get("brain", 0)) if "error" not in icl else 0,
            "muscle": int(icl.get("muscle", 0)) if "error" not in icl else 0,
            "eye": int(icl.get("eye", 0)) if "error" not in icl else 0,
            "other": int(icl.get("other", 0)) if "error" not in icl else 0,
            "channel_noise": int(icl.get("channel_noise", 0)) if "error" not in icl else 0,
        })
    return pd.DataFrame(rows).sort_values(["subject", "method"]).reset_index(drop=True)


def kappa_subsampling_table(
    results_root,
    *,
    backend: str = "jax",
    device: str = "gpu",
    nd_cutoffs=(5.0, 10.0),
):
    """Long-format DataFrame for Frank 2025 Fig 3 (MIR/dipolarity vs kappa).

    Walks ``results_root/dur_*/benchmark_sub-*_hp*_<backend>_<device>.json`` and
    returns one row per (subject, duration) pair with:

      subject, duration_sec, n_samples, kappa_channels, kappa_effective,
      n_iter, mir_kbits_s, mir_bits_per_sample, remnant_pmi_percent,
      nd_5_percent, nd_10_percent

    The expected layout (produced by ``submit_jax_gpu_kappa_v3.sh``) is::

      results_root/
        dur_0288/
          benchmark_sub-01_hp1.0hz_jax_gpu.json
          benchmark_sub-01_hp1.0hz_jax_gpu_ica.fif
          ...
        dur_0576/
          ...

    Parameters
    ----------
    results_root : path-like
        Top-level dir containing ``dur_<seconds>/`` subdirectories.
    backend, device : str
        Which AMICA backend to aggregate. Defaults match the canonical
        H100 paper-mode run (jax / gpu).
    nd_cutoffs : tuple of float, optional
        Residual-variance cutoffs at which to compute near-dipolar
        component share. Each cutoff produces an ``nd_<X>_percent`` column.

    Returns
    -------
    pandas.DataFrame
        One row per (subject, duration_sec) pair.
    """
    results_root = Path(results_root)
    if not results_root.exists():
        return pd.DataFrame()
    suffix = f"_{backend}_{device}.json"
    rows = []
    for dur_dir in sorted(results_root.glob("dur_*")):
        if not dur_dir.is_dir():
            continue
        try:
            duration_sec = int(dur_dir.name.removeprefix("dur_"))
        except ValueError:
            continue
        for json_path in sorted(dur_dir.glob(f"benchmark_sub-*{suffix}")):
            if "_ica.fif" in json_path.name:
                continue
            try:
                doc = json.loads(json_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue
            data = doc.get("_data", {}) or {}
            method_key = next(
                (k for k in ("amica", "picard", "fastica", "infomax") if k in doc),
                None,
            )
            if method_key is None:
                continue
            block = doc.get(method_key, {}) or {}
            cm = block.get("complete_mir", {}) or {}
            pmi = block.get("pmi", {}) or {}
            dip = block.get("dipolarity", {}) or {}
            rho_per_ic = dip.get("rho_per_ic") if isinstance(dip, dict) else None
            row = {
                "subject": data.get("subject"),
                "duration_sec": duration_sec,
                "duration_min": duration_sec / 60.0,
                "n_samples": int(data.get("n_samples", 0) or 0),
                "n_channels": int(data.get("n_channels", 0) or 0),
                "n_components": int(block.get("n_components", 0) or 0),
                "kappa_channels": float(data.get("kappa_channels", float("nan"))),
                "kappa_effective": float(data.get("kappa_effective", float("nan"))),
                "n_iter": int(block.get("n_iter", 0) or 0),
                "runtime_s": float(block.get("runtime_s", float("nan"))),
                "mir_bits_per_sample": cm.get("bits_per_sample", float("nan")) if "error" not in cm else float("nan"),
                "mir_kbits_s": cm.get("kbits_per_sec", float("nan")) if "error" not in cm else float("nan"),
                "remnant_pmi_percent": pmi.get("remnant_PMI_percent", float("nan")) if "error" not in pmi else float("nan"),
            }
            # Near-dipolar % at each requested RV cutoff, counting failed/None fits
            # as non-dipolar in the denominator (R4-08).
            if rho_per_ic:
                n_total_ic = len(rho_per_ic)
                rv = np.asarray([r for r in rho_per_ic if r is not None], dtype=float)
                for c in nd_cutoffs:
                    key = f"nd_{int(c) if float(c).is_integer() else c}_percent"
                    row[key] = float(100.0 * int((rv <= c).sum()) / n_total_ic) if n_total_ic else float("nan")
            else:
                for c in nd_cutoffs:
                    key = f"nd_{int(c) if float(c).is_integer() else c}_percent"
                    row[key] = float("nan")
            rows.append(row)
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(["subject", "duration_sec"]).reset_index(drop=True)
    return df


def aggregate_runs(runs, agg_meta: dict | None = None):
    """Aggregate a list/iterable of RunPayload into (bench_df, comp_df, iter_df).

    Computes dataset-level subject counts so ``claims_allowed`` emits
    ``paper_grade`` whenever ``kappa_channels >= 50`` and ``n_subjects >= 2``
    for that dataset (R4-13).
    """
    run_list = list(runs)
    if agg_meta is None:
        agg_meta = aggregator_meta()
    subjects_by_dataset: dict[str, set[str]] = {}
    for run in run_list:
        subjects_by_dataset.setdefault(run.dataset, set()).add(run.subject)

    bench_rows = []
    comp_rows = []
    iter_rows = []
    seen_run_ids: dict = {}
    for run in run_list:
        # A content-derived run_id should be unique per artifact. A collision means
        # two files describe the same identity (dataset/subject/seed/iters/…) — a
        # genuine duplicate that would silently mix in the CSVs. Surface it loudly.
        prior = seen_run_ids.get(run.run_id)
        if prior is not None:
            print(f"WARN: duplicate run_id {run.run_id}: {run.json_path.name} "
                  f"collides with {prior} — both kept; de-duplicate the inputs.")
        else:
            seen_run_ids[run.run_id] = run.json_path.name
        n_subj = len(subjects_by_dataset.get(run.dataset, ()))
        bench_rows.append(benchmark_row(run, agg_meta, n_subjects=n_subj))
        comp_rows.extend(component_rows(run))
        iter_rows.extend(iteration_trace_rows(run))

    bench_df = pd.DataFrame(bench_rows, columns=BENCHMARK_RESULTS_COLUMNS)
    comp_df = pd.DataFrame(comp_rows, columns=COMPONENT_METRICS_COLUMNS)
    iter_df = pd.DataFrame(iter_rows, columns=ITERATION_TRACE_COLUMNS)
    return bench_df, comp_df, iter_df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    # Stamp one aggregation timestamp + aggregator commit onto every row so a
    # later reader can tell which aggregator vintage produced this CSV.
    agg_meta = aggregator_meta()
    bench_df, comp_df, iter_df = aggregate_runs(discover_runs(args.results_dir), agg_meta=agg_meta)

    bench_path = args.output_dir / "benchmark_results.csv"
    comp_path = args.output_dir / "component_metrics.csv"
    iter_path = args.output_dir / "iteration_trace.csv"
    bench_df.to_csv(bench_path, index=False)
    comp_df.to_csv(comp_path, index=False)
    iter_df.to_csv(iter_path, index=False)
    print(f"wrote {bench_path}  ({len(bench_df)} rows)")
    print(f"wrote {comp_path}   ({len(comp_df)} rows)")
    print(f"wrote {iter_path}   ({len(iter_df)} rows)")


if __name__ == "__main__":
    main()
