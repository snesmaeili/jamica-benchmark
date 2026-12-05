"""Real-EEG v3 aggregator shim with ``timing_valid`` enforcement.

Wraps ``amica_python.benchmark.aggregate`` (without modifying it) so that:
  * Quality outputs (``benchmark_results.csv``, ``component_metrics.csv``,
    ``iteration_trace.csv``) **KEEP** runs marked ``timing_valid=false``
    (preserving iteration counts, stop reason, MIR, remnant pairwise dependence,
    near-dipolarity, convergence, and ICLabel metrics), stamp ``timing_valid``
    and ``timing_invalid_reason``, and **NULL OUT** every fit-time, wall-time,
    and per-iteration-time column (``fit_runtime_s``, ``total_runtime_s``,
    ``jit_compile_s``, ``steady_iter_s``, ``elapsed_s``, etc.) on those rows.
  * Timing output (``benchmark_timing_results.csv`` via
    :func:`filter_timing_valid_rows`) **DROPS** every record with
    ``timing_valid=false`` (e.g., 48-fits/node real-EEG CPU runs per 8645355).
  * Warm-up artifacts (``is_warmup=true`` or under ``warmup/``) are always excluded.

CLI: ``python benchmark/cc_benchmark/aggregate_to_csvs.py --results-dir ... --output-dir ...``
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from amica_python.benchmark import aggregate as _base_agg
from amica_python.benchmark.aggregate import *  # noqa: F401,F403

TIMING_COLUMNS = (
    "fit_runtime_s",
    "fit_time_s",
    "total_runtime_s",
    "wall_time_s",
    "jit_compile_s",
    "steady_iter_s",
    "steady_iter_mean_s",
    "first_iter_s",
    "pre_first_iter_s",
    "startup_overhead_s",
    "ms_per_iter",
    "s_per_iter",
    "elapsed_s",
)


def _run_is_warmup(run) -> bool:
    p = getattr(run, "json_path", None)
    if p is not None:
        pp = Path(p)
        if any(part.lower() in ("warmup", "warmups") for part in pp.parts) or pp.name.lower().startswith("warmup_"):
            return True
    payload = getattr(run, "payload", None)
    if isinstance(payload, dict) and bool(payload.get("is_warmup", False)):
        return True
    if p is not None and Path(p).exists():
        try:
            raw = json.loads(Path(p).read_text(encoding="utf-8"))
            if bool(raw.get("is_warmup", False)):
                return True
        except Exception:
            pass
    return False


def _extract_run_timing_validity(run) -> tuple[bool, str | None]:
    """Read ``(timing_valid, timing_invalid_reason)`` from a RunPayload or its JSON file."""
    payload = getattr(run, "payload", None)
    if isinstance(payload, dict) and "timing_valid" in payload:
        tv = bool(payload["timing_valid"])
        return tv, (None if tv else (payload.get("timing_invalid_reason") or "marked timing_valid=false"))
    p = getattr(run, "json_path", None)
    if p is not None and Path(p).exists():
        try:
            raw = json.loads(Path(p).read_text(encoding="utf-8"))
            if "timing_valid" in raw:
                tv = bool(raw["timing_valid"])
                return tv, (None if tv else (raw.get("timing_invalid_reason") or "marked timing_valid=false"))
            for k in ("amica", "picard", "infomax", "fastica"):
                blk = raw.get(k)
                if isinstance(blk, dict) and "timing_valid" in blk:
                    tv = bool(blk["timing_valid"])
                    return tv, (None if tv else (blk.get("timing_invalid_reason") or "marked timing_valid=false"))
        except Exception:
            pass
    return True, None


def _null_timing_columns_where(df: pd.DataFrame, invalid_mask: pd.Series) -> None:
    """In-place set all fit/wall/per-iteration timing columns to NaN where ``invalid_mask`` is True."""
    if df.empty or not bool(invalid_mask.any()):
        return
    for col in TIMING_COLUMNS:
        if col in df.columns:
            df.loc[invalid_mask, col] = np.nan


def aggregate_runs(runs, agg_meta: dict | None = None):
    """Aggregate quality & timing tables; keeps ``timing_valid=false`` for quality
    with every timing column nulled to NaN (preserving iteration counts, stop reasons,
    and quality metrics)."""
    run_list = [r for r in runs if not _run_is_warmup(r)]
    bench_df, comp_df, iter_df = _base_agg.aggregate_runs(run_list, agg_meta=agg_meta)
    tv_vals: list[bool] = []
    tv_reasons: list[str | None] = []
    stop_reasons: list[str | None] = []
    for run in run_list:
        tv, reason = _extract_run_timing_validity(run)
        tv_vals.append(tv)
        tv_reasons.append(reason)
        payload = getattr(run, "payload", None)
        sr = payload.get("stop_reason") if isinstance(payload, dict) else None
        stop_reasons.append(str(sr) if sr is not None else None)
    bench_df["timing_valid"] = tv_vals
    bench_df["timing_invalid_reason"] = tv_reasons
    if "stop_reason" not in bench_df.columns:
        bench_df["stop_reason"] = stop_reasons

    # Null out every timing column on timing_valid=false rows across ALL quality tables.
    if not bench_df.empty:
        invalid_bench = ~bench_df["timing_valid"].fillna(True).astype(bool)
        _null_timing_columns_where(bench_df, invalid_bench)
        invalid_run_ids = set(bench_df.loc[invalid_bench, "run_id"].tolist())
        if invalid_run_ids:
            if not iter_df.empty and "run_id" in iter_df.columns:
                _null_timing_columns_where(iter_df, iter_df["run_id"].isin(invalid_run_ids))
            if not comp_df.empty and "run_id" in comp_df.columns:
                _null_timing_columns_where(comp_df, comp_df["run_id"].isin(invalid_run_ids))
    return bench_df, comp_df, iter_df


def filter_timing_valid_rows(bench_df: pd.DataFrame) -> pd.DataFrame:
    """Return only rows eligible for timing tables/figures (drops ``timing_valid=false``)."""
    if bench_df.empty or "timing_valid" not in bench_df.columns:
        return bench_df.copy()
    mask = bench_df["timing_valid"].fillna(True).astype(bool)
    return bench_df.loc[mask].reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    agg_meta = _base_agg.aggregator_meta()
    bench_df, comp_df, iter_df = aggregate_runs(_base_agg.discover_runs(args.results_dir), agg_meta=agg_meta)
    timing_df = filter_timing_valid_rows(bench_df)

    bench_path = args.output_dir / "benchmark_results.csv"
    timing_path = args.output_dir / "benchmark_timing_results.csv"
    comp_path = args.output_dir / "component_metrics.csv"
    iter_path = args.output_dir / "iteration_trace.csv"
    bench_df.to_csv(bench_path, index=False)
    timing_df.to_csv(timing_path, index=False)
    comp_df.to_csv(comp_path, index=False)
    iter_df.to_csv(iter_path, index=False)
    print(f"wrote {bench_path}  ({len(bench_df)} quality rows; invalid fit times nulled)")
    print(f"wrote {timing_path} ({len(timing_df)} timing-valid rows; dropped {len(bench_df) - len(timing_df)})")
    print(f"wrote {comp_path}   ({len(comp_df)} rows)")
    print(f"wrote {iter_path}   ({len(iter_df)} rows)")


if __name__ == "__main__":
    main()
