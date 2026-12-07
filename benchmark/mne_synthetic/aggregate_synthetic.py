"""Aggregate per-(condition, seed, method) synthetic JSONs into CSVs.

Walks ``--results-dir`` for files named
``synth_<condition>_seed-NNNN_<method>.json`` and writes:
  - synthetic_results.csv           one row per (condition, seed, method)
  - synthetic_ground_truth_long.csv one row per (condition, seed, method,
                                    source) with per-source ``source_kind``

Fails loudly on corrupt or unreadable JSON files (pass ``--allow-corrupt`` to
downgrade to a warning for debugging).

Usage
-----
    python benchmark/mne_synthetic/aggregate_synthetic.py \\
        --results-dir benchmark/mne_synthetic/results/v2 \\
        --output-dir  benchmark/mne_synthetic/results/v2
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


METHOD_DISPLAY = {
    "jax_gpu": "AMICA-Python (JAX-GPU)",
    "jax_cpu": "AMICA-Python (JAX-CPU)",
    "numpy_cpu": "AMICA-Python (NumPy-CPU)",
    "picard": "Picard",
    "fastica": "FastICA",
    "infomax": "Infomax",
}


def _flatten_one(json_path: Path) -> tuple[dict, list[dict]]:
    """Return (summary_row, list_of_per_source_rows) for one JSON."""
    doc = json.loads(json_path.read_text(encoding="utf-8"))
    synth = doc.get("_synthetic", {}) or {}
    data = doc.get("_data", {}) or {}
    method_key = None
    payload = None
    for k, v in doc.items():
        if k.startswith("_") or not isinstance(v, dict):
            continue
        method_key = k
        payload = v
        break
    if payload is None:
        raise ValueError(f"No method payload object found in {json_path.name}")
    gt = payload.get("ground_truth", {}) or {}
    method_tag = method_key
    backend = payload.get("backend") or method_tag
    device = payload.get("device") or "cpu"
    method_display = METHOD_DISPLAY.get(method_tag, method_tag)

    contam = synth.get("contamination") or {}
    post_snr = (contam.get("post_preprocess") or {}).get("empirical_snr_db")

    timing_valid = True
    timing_invalid_reason = None
    for obj in (doc, payload):
        if isinstance(obj, dict) and "timing_valid" in obj:
            timing_valid = bool(obj["timing_valid"])
            timing_invalid_reason = None if timing_valid else (
                obj.get("timing_invalid_reason") or "marked timing_valid=false"
            )
            break

    prov = payload.get("provenance") if isinstance(payload.get("provenance"), dict) else {}
    schema_version = synth.get("schema_version")
    jamica_commit = prov.get("jamica_commit") or ""

    row = {
        "schema_version": schema_version,
        "jamica_commit": jamica_commit,
        "condition": synth.get("condition_id"),
        "seed": synth.get("seed"),
        "random_state": payload.get("random_state") if payload.get("random_state") is not None else synth.get("random_state"),
        "method": method_display,
        "method_tag": method_tag,
        "backend": backend,
        "device": device,
        "n_components": payload.get("n_components"),
        "n_channels": data.get("n_channels") or payload.get("n_channels"),
        "n_samples": data.get("n_samples") or payload.get("n_samples"),
        "sfreq": data.get("sfreq") or payload.get("sfreq"),
        "duration_s": synth.get("duration_s") or data.get("duration_s"),
        "n_iter_actual": payload.get("actual_n_iter") if payload.get("actual_n_iter") is not None else payload.get("n_iter"),
        "max_iter": payload.get("max_iter"),
        "converged_before_cap": payload.get("converged_before_cap"),
        "stop_reason": payload.get("stop_reason"),
        "timing_valid": timing_valid,
        "timing_invalid_reason": timing_invalid_reason,
        "fit_runtime_s": (payload.get("runtime_s") if timing_valid else None),
        "hostname": payload.get("hostname"),
        "slurm_job_id": payload.get("slurm_job_id"),
        "empirical_snr_db": post_snr,
        # Ground-truth scoring (synthetic-specific)
        "gt_n_true_sources": gt.get("n_true_sources"),
        "gt_r_topo_median": gt.get("r_topo_median"),
        "gt_r_topo_min": gt.get("r_topo_min"),
        "gt_frac_r_topo_gt_0p95": gt.get("frac_r_topo_gt_0p95"),
        "gt_frac_r_topo_gt_0p99": gt.get("frac_r_topo_gt_0p99"),
        "gt_r_source_median": gt.get("r_source_median"),
        "gt_r_source_min": gt.get("r_source_min"),
        "gt_rmse_source_normalised_median": gt.get("rmse_source_normalised_median"),
        "gt_sir_db_median": gt.get("sir_db_median"),
        "gt_symmetric_kl_median": gt.get("symmetric_kl_median"),
        "gt_amari_index": gt.get("amari_index"),
        "gt_amari_index_full": gt.get("amari_index_full"),
        "gt_mir_vs_truth_kbits_s": gt.get("mir_vs_truth_kbits_s"),
        "gt_mir_vs_truth_bits_per_sample": gt.get("mir_vs_truth_bits_per_sample"),
        "gt_mir_vs_truth_cond_W_sub": gt.get("mir_vs_truth_cond_W_sub"),
        "gt_mir_vs_truth_error": gt.get("mir_vs_truth_error"),
        "gt_mir_observed_kbits_s": gt.get("mir_observed_kbits_s"),
        "result_path": str(json_path),
        "fingerprint": synth.get("fingerprint"),
    }

    long_rows = []
    r_topo_abs = gt.get("r_topo_abs") or []
    r_src_abs = gt.get("r_source_abs") or []
    rmse_norm = gt.get("rmse_source_normalised") or []
    sir_list = gt.get("sir_db") or []
    skl_list = gt.get("symmetric_kl_pdf") or []
    matched_cols = gt.get("matched_col_indices") or []
    spec_list = synth.get("source_waveform_spec") or []
    n_src = len(r_topo_abs)
    for i in range(n_src):
        spec_i = spec_list[i] if i < len(spec_list) and isinstance(spec_list[i], dict) else {}
        long_rows.append({
            "condition": row["condition"],
            "seed": row["seed"],
            "method": method_display,
            "method_tag": method_tag,
            "source_index": i,
            "source_kind": spec_i.get("kind"),
            "matched_component_index": matched_cols[i] if i < len(matched_cols) else None,
            "r_topo_abs": float(r_topo_abs[i]) if i < len(r_topo_abs) else float("nan"),
            "r_source_abs": float(r_src_abs[i]) if i < len(r_src_abs) else float("nan"),
            "rmse_source_normalised": float(rmse_norm[i]) if i < len(rmse_norm) else float("nan"),
            "sir_db": float(sir_list[i]) if (i < len(sir_list) and sir_list[i] is not None) else float("nan"),
            "symmetric_kl_pdf": float(skl_list[i]) if (i < len(skl_list) and skl_list[i] is not None) else float("nan"),
        })
    return row, long_rows


def aggregate(
    results_dir: Path,
    output_dir: Path,
    *,
    allow_corrupt: bool = False,
    expected_rows: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_rows = []
    long_rows = []
    corrupt_files: list[str] = []
    for json_path in sorted(results_dir.glob("synth_*.json")):
        if "_ica.fif" in json_path.name:
            continue
        try:
            row, lr = _flatten_one(json_path)
        except Exception as exc:
            if not allow_corrupt:
                raise RuntimeError(
                    f"Failed to parse synthetic result JSON {json_path}: {exc}"
                ) from exc
            print(f"WARN: skipping corrupt {json_path.name}: {exc}")
            corrupt_files.append(json_path.name)
            continue
        summary_rows.append(row)
        long_rows.extend(lr)

    if expected_rows is not None and len(summary_rows) != int(expected_rows):
        raise RuntimeError(
            f"Expected {expected_rows} synthetic result rows in {results_dir}, "
            f"found {len(summary_rows)} (corrupt skipped: {len(corrupt_files)})."
        )

    summary_df = pd.DataFrame(summary_rows)
    long_df = pd.DataFrame(long_rows)

    summary_path = output_dir / "synthetic_results.csv"
    long_path = output_dir / "synthetic_ground_truth_long.csv"
    summary_df.to_csv(summary_path, index=False)
    long_df.to_csv(long_path, index=False)
    print(f"wrote {summary_path}  ({len(summary_df)} rows)")
    print(f"wrote {long_path}     ({len(long_df)} rows)")
    return summary_df, long_df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", required=True, type=Path)
    parser.add_argument("--output-dir", default=None, type=Path)
    parser.add_argument("--allow-corrupt", action="store_true",
                        help="Warn and skip corrupt JSONs instead of failing loudly.")
    parser.add_argument("--expected-rows", default=None, type=int,
                        help="Fail if aggregated row count differs from this expected total.")
    args = parser.parse_args()
    out = args.output_dir or args.results_dir
    aggregate(
        args.results_dir,
        out,
        allow_corrupt=args.allow_corrupt,
        expected_rows=args.expected_rows,
    )


if __name__ == "__main__":
    main()
