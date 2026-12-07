#!/usr/bin/env python3
"""Aggregate the ``iter_curve`` comparator study (including ``itercurve_extra``).

Recursively discovers ``iter<N>/*_result.json`` records under every passed root
(covering both ``itercurve/`` and ``itercurve_extra/`` when given a comparator
root, while ignoring ``mne_ica/`` and ``warmup/``) and produces publication-ready
CSV tables under:
  * ``<out_dir>/iter_curve/aggregated/iter_curve_per_run.csv``
  * ``<out_dir>/iter_curve/aggregated/iter_curve_slopes.csv``

Warm-up records (``is_warmup=true`` or under ``warmup/``) and records marked
``timing_valid=false`` or containing an ``error`` field are excluded.
PyTorch ``device="cuda"`` records are normalized to ``"gpu"``.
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


def _normalize_device(raw_device: object, path: Path) -> str:
    dev = str(raw_device or "").strip().lower()
    if not dev:
        return "gpu" if "gpu" in str(path).lower() else "cpu"
    if dev == "cuda" or dev.startswith("cuda:") or dev == "gpu":
        return "gpu"
    return dev


def _median_or_none(vals: list[float | None]) -> float | None:
    clean = [v for v in vals if v is not None]
    return float(np.median(clean)) if clean else None


def _extract_seed(path: Path, doc: dict) -> int:
    for key in ("seed_used", "requested_seed", "seed"):
        val = doc.get(key)
        if val is not None:
            try:
                return int(val)
            except (TypeError, ValueError):
                pass
    m = re.search(r"seed(\d+)", path.name)
    return int(m.group(1)) if m else 0


def _infer_dataset_subject(path: Path, doc: dict) -> tuple[str, str]:
    dataset = str(doc.get("dataset") or "").strip()
    subject = str(doc.get("subject") or "").strip()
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
        if m:
            subject = m.group(1)
        else:
            m2 = re.search(r"sub(\d+)", joined)
            subject = f"sub-{m2.group(1)}" if m2 else "unknown"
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
            dev = _normalize_device(d.get("device"), f)
            budget = int(m["budget"])
            nvml_vram = _f(d.get("nvml_peak_vram_gb"))
            if dev == "gpu" and (budget == 1000 or n_iter == 1000) and nvml_vram is None:
                raise ValueError(
                    f"{f}: missing required finite 'nvml_peak_vram_gb' for GPU 1000-iteration run"
                )
            dataset, subject = _infer_dataset_subject(f, d)
            seed = _extract_seed(f, d)
            prov = d.get("provenance") if isinstance(d.get("provenance"), dict) else {}
            rows.append({
                "device": dev,
                "dataset": dataset,
                "subject": subject,
                "seed": seed,
                "implementation": str(d.get("implementation") or ""),
                "dtype": str(d.get("dtype") or ("mixed" if "mixed" in str(d.get("implementation", "")) else "float64")),
                "budget": budget,
                "n_iter": n_iter,
                "n_components": int(d.get("n_components") or 0),
                "n_samples": int(d.get("n_samples") or 0),
                "fit_time_s": fit_s,
                "steady_iter_s": _f(d.get("steady_iter_s")),
                "ll_final": _f(d.get("ll_final")),
                "peak_rss_gb": _f(d.get("peak_rss_gb")),
                "gnu_time_max_rss_gb": _f(d.get("gnu_time_max_rss_gb")),
                "peak_vram_gb": _f(d.get("peak_vram_gb")),
                "nvml_peak_vram_gb": nvml_vram,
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

    # Index reference runs by (dataset, subject, n_iter, seed) preferring CPU reference
    refs: dict[tuple[str, str, int, int], dict] = {}
    for r in rows:
        if r["implementation"] == reference_impl:
            key = (r["dataset"], r["subject"], r["n_iter"], int(r.get("seed", 0)))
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
        head_rows = sorted(by_iter[max_it], key=lambda x: int(x.get("seed", 0)))
        head = head_rows[0]
        # Pair each run with the same-seed reference so CPU jamica vs itself is identically 0
        seed_ll_diffs: list[float] = []
        seed_worst_rs: list[float] = []
        for hr in head_rows:
            ref = refs.get((dataset, subject, max_it, int(hr.get("seed", 0))))
            if ref is None:
                continue
            if hr["ll_final"] is not None and ref["ll_final"] is not None:
                seed_ll_diffs.append(abs(hr["ll_final"] - ref["ll_final"]))
            wr = _matched_corr_worst(ref["W"], hr["W"])
            if wr is not None:
                seed_worst_rs.append(wr)
        abs_ll_diff = float(np.median(seed_ll_diffs)) if seed_ll_diffs else None
        worst_r = float(np.median(seed_worst_rs)) if seed_worst_rs else None

        nvml_med = _median_or_none([x["nvml_peak_vram_gb"] for x in head_rows])
        if device == "gpu" and max_it == 1000 and nvml_med is None:
            raise ValueError(
                f"Missing required 'nvml_peak_vram_gb' for GPU 1000-iteration group "
                f"(dataset={dataset!r}, subject={subject!r}, implementation={impl!r})"
            )

        out.append({
            "device": device,
            "dataset": dataset,
            "subject": subject,
            "implementation": impl,
            "dtype": head["dtype"],
            "n_points": int(len(xs)),
            "headline_iter": max_it,
            "headline_fit_time_s": float(np.median([x["fit_time_s"] for x in head_rows])),
            "ms_per_iter_ols": ms_per_iter,
            "startup_s_ols": startup_s,
            "peak_rss_gb": _median_or_none([x["peak_rss_gb"] for x in head_rows]),
            "gnu_time_max_rss_gb": _median_or_none([x["gnu_time_max_rss_gb"] for x in head_rows]),
            "peak_vram_gb": _median_or_none([x["peak_vram_gb"] for x in head_rows]),
            "nvml_peak_vram_gb": nvml_med,
            "ll_final": head["ll_final"],
            "abs_ll_diff_vs_ref": abs_ll_diff,
            "worst_matched_corr_vs_ref": worst_r,
        })
    return out


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in fieldnames})


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--iter-curve-roots", type=Path, nargs="+", required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args(argv)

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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
