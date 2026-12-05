"""Real-EEG v3 aggregator shim with ``timing_valid`` enforcement.

Wraps ``amica_python.benchmark.aggregate`` (without modifying it) so that:
  * Quality outputs (``benchmark_results.csv``, ``component_metrics.csv``,
    ``iteration_trace.csv``) **KEEP** runs marked ``timing_valid=false``
    (preserving MIR, remnant pairwise dependence, near-dipolarity, convergence,
    and stop reason) while stamping ``timing_valid`` and
    ``timing_invalid_reason`` columns onto ``benchmark_results.csv``.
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

import pandas as pd

from amica_python.benchmark import aggregate as _base_agg
from amica_python.benchmark.aggregate import *  # noqa: F401,F403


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


def aggregate_runs(runs, agg_meta: dict | None = None):
    """Aggregate quality & timing metadata; keeps ``timing_valid=false`` for quality tables."""
    run_list = [r for r in runs if not _run_is_warmup(r)]
    bench_df, comp_df, iter_df = _base_agg.aggregate_runs(run_list, agg_meta=agg_meta)
    tv_vals: list[bool] = []
    tv_reasons: list[str | None] = []
    for run in run_list:
        tv, reason = _extract_run_timing_validity(run)
        tv_vals.append(tv)
        tv_reasons.append(reason)
    bench_df["timing_valid"] = tv_vals
    bench_df["timing_invalid_reason"] = tv_reasons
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
    print(f"wrote {bench_path}  ({len(bench_df)} quality rows)")
    print(f"wrote {timing_path} ({len(timing_df)} timing-valid rows; dropped {len(bench_df) - len(timing_df)})")
    print(f"wrote {comp_path}   ({len(comp_df)} rows)")
    print(f"wrote {iter_path}   ({len(iter_df)} rows)")


if __name__ == "__main__":
    main()
