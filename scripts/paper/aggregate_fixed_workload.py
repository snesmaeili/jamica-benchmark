#!/usr/bin/env python3
"""Check completeness and aggregate the fixed-workload cross-implementation table.

Reads ``iter<N>/*_result.json`` runs across CPU and GPU fixtures (``ds004505``,
``ds004504``, ``ds004621``), enforces hardware homogeneity within each device,
computes OLS per-iteration slopes + headline 1000-iteration agreement against
float64 JAX-CPU, and writes:
  * ``<out_dir>/fixed_workload_summary.csv``
  * ``<out_dir>/fixed_workload_audit.json``
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from scripts.paper.aggregate_comparator_studies import load_iter_curve_runs, summarize_iter_curve

DEFAULT_EXPECTED_CPU_IMPLS = (
    "amica_python_jax",
    "amica_python_jax_chunked",
    "amica_python_jax_mixed",
    "amica_python_numpy",
    "amica_python_numpy_mixed",
    "scott_huberty_torch",
    "pyamica_torch",
    "pamica_torch",
    "fortran_amica17",
)

DEFAULT_EXPECTED_GPU_IMPLS = (
    "amica_python_jax",
    "amica_python_jax_chunked",
    "amica_python_jax_mixed",
    "scott_huberty_torch",
    "pyamica_torch",
    "pamica_torch",
)


def audit_fixed_workload(
    rows: list[dict],
    *,
    headline_iter: int = 1000,
    expected_cpu_impls: tuple[str, ...] = DEFAULT_EXPECTED_CPU_IMPLS,
    expected_gpu_impls: tuple[str, ...] = DEFAULT_EXPECTED_GPU_IMPLS,
) -> tuple[list[dict], dict]:
    """Summarize fixed-workload runs and return ``(summary_rows, audit_report)``."""
    summary = summarize_iter_curve(rows)
    present_by_dev_fixture: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    for r in summary:
        if r["headline_iter"] == headline_iter:
            present_by_dev_fixture[(r["device"], r["dataset"], r["subject"])].add(r["implementation"])

    fixtures = sorted({(r["dataset"], r["subject"]) for r in summary})
    missing_cells: list[dict] = []
    for ds, sub in fixtures:
        for dev, expected in (("cpu", expected_cpu_impls), ("gpu", expected_gpu_impls)):
            found = present_by_dev_fixture.get((dev, ds, sub), set())
            if not found and not any(r["device"] == dev for r in summary):
                continue
            for impl in expected:
                if impl not in found:
                    missing_cells.append({
                        "device": dev,
                        "dataset": ds,
                        "subject": sub,
                        "implementation": impl,
                        "headline_iter": headline_iter,
                    })

    for r in summary:
        r["complete_flag"] = bool(r["headline_iter"] == headline_iter and r["n_points"] >= 2)

    audit = {
        "headline_iter": headline_iter,
        "n_total_runs": len(rows),
        "n_summary_rows": len(summary),
        "fixtures": [{"dataset": ds, "subject": sub} for ds, sub in fixtures],
        "missing_cells": missing_cells,
        "all_expected_present": len(missing_cells) == 0,
    }
    return summary, audit


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--roots", type=Path, nargs="+", required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--headline-iter", type=int, default=1000)
    args = ap.parse_args(argv)

    rows = load_iter_curve_runs(args.roots)
    summary, audit = audit_fixed_workload(rows, headline_iter=args.headline_iter)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.out_dir / "fixed_workload_summary.csv"
    fields = [
        "device", "dataset", "subject", "implementation", "dtype", "n_points",
        "headline_iter", "headline_fit_time_s", "ms_per_iter_ols", "startup_s_ols",
        "peak_rss_gb", "gnu_time_max_rss_gb", "peak_vram_gb", "nvml_peak_vram_gb",
        "ll_final", "abs_ll_diff_vs_ref", "worst_matched_corr_vs_ref", "complete_flag",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        for r in summary:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in fields})

    audit_path = args.out_dir / "fixed_workload_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
