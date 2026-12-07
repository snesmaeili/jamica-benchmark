#!/usr/bin/env python3
"""Aggregate ``iter_curve`` and ``memory_pairs`` comparator studies.

Produces publication-ready CSV tables under:
  * ``<out_dir>/iter_curve/aggregated/iter_curve_per_run.csv``
  * ``<out_dir>/iter_curve/aggregated/iter_curve_slopes.csv``
  * ``<out_dir>/memory_pairs/aggregated/memory_pairs_summary.csv``

Warm-up records (``is_warmup=true`` or under ``warmup/``) and records marked
``timing_valid=false`` or containing an ``error`` field are excluded.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

ITER_DIR_RE = re.compile(r"^iter(?P<budget>\d+)$")


def _f(val) -> float | None:
    try:
        if val is None:
            return None
        x = float(val)
        return x if np.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def _is_warmup(path: Path, doc: dict | None = None) -> bool:
    if any(p.lower() in ("warmup", "warmups") for p in path.parts) or path.name.lower().startswith("warmup_"):
        return True
    return bool(isinstance(doc, dict) and doc.get("is_warmup", False))


def _matched_corr_worst(ref_w, cand_w) -> float | None:
    if ref_w is None or cand_w is None:
        return None
    from scipy.optimize import linear_sum_assignment

    a = np.asarray(ref_w, dtype=float)
    b = np.asarray(cand_w, dtype=float)
    if a.ndim != 2 or a.shape != b.shape:
        return None
    an = np.linalg.norm(a, axis=1, keepdims=True)
    bn = np.linalg.norm(b, axis=1, keepdims=True)
    if np.any(an == 0) or np.any(bn == 0):
        return None
    corr = np.abs((a / an) @ (b / bn).T)
    r, c = linear_sum_assignment(-corr)
    return float(np.min(corr[r, c]))


def _infer_dataset_subject(path: Path, doc: dict) -> tuple[str, str]:
    dataset = str(doc.get("dataset") or "")
    subject = str(doc.get("subject") or "")
    joined = "/".join(path.parts)
    if not dataset:
        for ds in ("ds004505", "ds004504", "ds004621"):
            if ds in joined:
                dataset = ds
                break
        else:
            dataset = "ds004505"
    if not subject:
        m = re.search(r"(sub-\d+)", path.name) or re.search(r"(sub-\d+)", joined)
        subject = m.group(1) if m else "unknown"
    return dataset, subject


def load_iter_curve_runs(roots: list[Path]) -> list[dict]:
    """Discover all valid ``iter<N>/*_result.json`` records under ``roots``."""
    rows: list[dict] = []
    for root in roots:
        if not root.exists():
            continue
        for f in sorted(root.rglob("*_result.json")):
            if _is_warmup(f):
                continue
            m = ITER_DIR_RE.match(f.parent.name)
            if not m:
                continue
            try:
                d = json.loads(f.read_text(encoding="utf-8"))
            except Exception:
                continue
            if _is_warmup(f, d) or d.get("timing_valid") is False or d.get("error"):
                continue
            fit_s = _f(d.get("fit_time_s"))
            n_iter = int(d.get("n_iter") or d.get("max_iter") or m["budget"])
            if fit_s is None or n_iter <= 0:
                continue
            dataset, subject = _infer_dataset_subject(f, d)
            prov = d.get("provenance") if isinstance(d.get("provenance"), dict) else {}
            rows.append({
                "device": str(d.get("device") or ("gpu" if "gpu" in str(f).lower() else "cpu")),
                "dataset": dataset,
                "subject": subject,
                "implementation": str(d.get("implementation") or ""),
                "dtype": str(d.get("dtype") or ("mixed" if "mixed" in str(d.get("implementation", "")) else "float64")),
                "budget": int(m["budget"]),
                "n_iter": n_iter,
                "n_components": int(d.get("n_components") or 0),
                "n_samples": int(d.get("n_samples") or 0),
                "fit_time_s": fit_s,
                "steady_iter_s": _f(d.get("steady_iter_s")),
                "ll_final": _f(d.get("ll_final")),
                "peak_rss_gb": _f(d.get("peak_rss_gb")),
                "gnu_time_max_rss_gb": _f(d.get("gnu_time_max_rss_gb")),
                "peak_vram_gb": _f(d.get("peak_vram_gb")),
                "nvml_peak_vram_gb": _f(d.get("nvml_peak_vram_gb")),
                "benchmark_commit": str(d.get("benchmark_commit") or prov.get("harness_commit") or ""),
                "W": d.get("W"),
                "file": str(f),
            })
    return rows


def summarize_iter_curve(rows: list[dict], reference_impl: str = "amica_python_jax") -> list[dict]:
    """Compute OLS per-iteration slope (ms/it), startup intercept (s), and agreement."""
    groups: dict[tuple[str, str, str, str], list[dict]] = defaultdict(list)
    for r in rows:
        groups[(r["device"], r["dataset"], r["subject"], r["implementation"])].append(r)

    # Index reference runs by (dataset, subject, n_iter) preferring CPU reference
    refs: dict[tuple[str, str, int], dict] = {}
    for r in rows:
        if r["implementation"] == reference_impl:
            key = (r["dataset"], r["subject"], r["n_iter"])
            if key not in refs or r["device"] == "cpu":
                refs[key] = r

    out: list[dict] = []
    for (device, dataset, subject, impl), grp in sorted(groups.items()):
        by_iter: dict[int, list[dict]] = defaultdict(list)
        for r in grp:
            by_iter[r["n_iter"]].append(r)
        xs = np.array(sorted(by_iter), dtype=float)
        ys = np.array([float(np.median([x["fit_time_s"] for x in by_iter[int(i)]])) for i in xs], dtype=float)
        if len(xs) >= 2:
            slope, intercept = np.polyfit(xs, ys, 1)
            ms_per_iter: float | None = float(slope * 1000.0)
            startup_s: float | None = float(intercept)
        else:
            ms_per_iter = None
            startup_s = None

        max_it = int(xs[-1])
        head = by_iter[max_it][0]
        ref = refs.get((dataset, subject, max_it))
        abs_ll_diff = (
            abs(head["ll_final"] - ref["ll_final"])
            if (ref is not None and head["ll_final"] is not None and ref["ll_final"] is not None)
            else None
        )
        worst_r = _matched_corr_worst(ref["W"], head["W"]) if ref is not None else None

        out.append({
            "device": device,
            "dataset": dataset,
            "subject": subject,
            "implementation": impl,
            "dtype": head["dtype"],
            "n_points": int(len(xs)),
            "headline_iter": max_it,
            "headline_fit_time_s": float(np.median([x["fit_time_s"] for x in by_iter[max_it]])),
            "ms_per_iter_ols": ms_per_iter,
            "startup_s_ols": startup_s,
            "peak_rss_gb": head["peak_rss_gb"],
            "gnu_time_max_rss_gb": head["gnu_time_max_rss_gb"],
            "peak_vram_gb": head["peak_vram_gb"],
            "nvml_peak_vram_gb": head["nvml_peak_vram_gb"],
            "ll_final": head["ll_final"],
            "abs_ll_diff_vs_ref": abs_ll_diff,
            "worst_matched_corr_vs_ref": worst_r,
        })
    return out


def aggregate_memory_pairs(mem_recheck_dir: Path) -> list[dict]:
    """Aggregate paired full-batch vs chunked memory runs and pair parity."""
    parity_by_sub: dict[str, dict] = {}
    parity_json = mem_recheck_dir / "mem_recheck_pair_parity.json"
    if parity_json.is_file():
        doc = json.loads(parity_json.read_text(encoding="utf-8"))
        entries = doc.get("pairs") if isinstance(doc, dict) else doc
        if isinstance(entries, list):
            for e in entries:
                sub = str(e.get("subject") or "")
                if sub:
                    parity_by_sub[sub] = e
        elif isinstance(doc, dict):
            for k, v in doc.items():
                if isinstance(v, dict) and k.startswith("sub-"):
                    parity_by_sub[k] = v

    by_sub: dict[str, dict[str, dict]] = defaultdict(dict)
    for f in sorted(mem_recheck_dir.rglob("*_result.json")):
        if _is_warmup(f):
            continue
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        if _is_warmup(f, d) or d.get("error"):
            continue
        _, sub = _infer_dataset_subject(f, d)
        impl = str(d.get("implementation") or "")
        mode = "chunked" if "chunked" in impl else "fullbatch"
        by_sub[sub][mode] = d

    rows: list[dict] = []
    for sub in sorted(by_sub):
        fb = by_sub[sub].get("fullbatch")
        ch = by_sub[sub].get("chunked")
        if fb is None and ch is None:
            continue
        fb_rss = _f((fb or {}).get("gnu_time_max_rss_gb") or (fb or {}).get("peak_rss_gb"))
        ch_rss = _f((ch or {}).get("gnu_time_max_rss_gb") or (ch or {}).get("peak_rss_gb"))
        ratio = (fb_rss / ch_rss) if (fb_rss and ch_rss and ch_rss > 0) else None

        par = parity_by_sub.get(sub, {})
        abs_ll = _f(par.get("abs_ll_diff") or par.get("abs_norm_ll_diff"))
        if abs_ll is None and fb and ch and _f(fb.get("ll_final")) is not None and _f(ch.get("ll_final")) is not None:
            abs_ll = abs(float(fb["ll_final"]) - float(ch["ll_final"]))
        worst_r = _f(par.get("worst_matched_corr") or par.get("min_matched_corr"))
        if worst_r is None and fb and ch:
            worst_r = _matched_corr_worst(fb.get("W"), ch.get("W"))

        rows.append({
            "subject": sub,
            "n_components": int((fb or ch or {}).get("n_components") or 0),
            "n_samples": int((fb or ch or {}).get("n_samples") or 0),
            "fullbatch_rss_gb": fb_rss,
            "chunked_rss_gb": ch_rss,
            "rss_reduction_ratio": ratio,
            "fullbatch_fit_time_s": _f((fb or {}).get("fit_time_s")),
            "chunked_fit_time_s": _f((ch or {}).get("fit_time_s")),
            "abs_ll_diff": abs_ll,
            "amari_distance": _f(par.get("amari_distance")),
            "worst_matched_corr": worst_r,
        })
    return rows


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in fieldnames})


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--iter-curve-roots", type=Path, nargs="*", default=[])
    ap.add_argument("--mem-recheck-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args(argv)

    if args.iter_curve_roots:
        per_run = load_iter_curve_runs(args.iter_curve_roots)
        slopes = summarize_iter_curve(per_run)
        ic_dir = args.out_dir / "iter_curve" / "aggregated"
        _write_csv(
            ic_dir / "iter_curve_per_run.csv",
            [
                "device", "dataset", "subject", "implementation", "dtype", "budget", "n_iter",
                "n_components", "n_samples", "fit_time_s", "steady_iter_s", "ll_final",
                "peak_rss_gb", "gnu_time_max_rss_gb", "peak_vram_gb", "nvml_peak_vram_gb",
                "benchmark_commit", "file",
            ],
            per_run,
        )
        _write_csv(
            ic_dir / "iter_curve_slopes.csv",
            [
                "device", "dataset", "subject", "implementation", "dtype", "n_points",
                "headline_iter", "headline_fit_time_s", "ms_per_iter_ols", "startup_s_ols",
                "peak_rss_gb", "gnu_time_max_rss_gb", "peak_vram_gb", "nvml_peak_vram_gb",
                "ll_final", "abs_ll_diff_vs_ref", "worst_matched_corr_vs_ref",
            ],
            slopes,
        )

    if args.mem_recheck_dir is not None and args.mem_recheck_dir.exists():
        mp_rows = aggregate_memory_pairs(args.mem_recheck_dir)
        mp_dir = args.out_dir / "memory_pairs" / "aggregated"
        _write_csv(
            mp_dir / "memory_pairs_summary.csv",
            [
                "subject", "n_components", "n_samples", "fullbatch_rss_gb", "chunked_rss_gb",
                "rss_reduction_ratio", "fullbatch_fit_time_s", "chunked_fit_time_s",
                "abs_ll_diff", "amari_distance", "worst_matched_corr",
            ],
            mp_rows,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
