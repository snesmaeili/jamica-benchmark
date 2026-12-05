"""Statistical analysis of multi-seed local-machine comparator runs (R1-14).

Reads per-seed ``*_result.json`` files from a run directory, reports per-implementation
median, IQR, min/max, and peak RSS, separates/footnotes implementations that do NOT
respect ``cfg["seed"]`` (``seed_respected=False``, e.g. ``pyamica_torch`` and
``fortran_amica17`` whose spread reflects runtime noise rather than initialization
variance), and tests pairwise differences against the fastest implementation using:

  - Paired Wilcoxon signed-rank test (matched on seed when n_paired >= 5)
  - Percentile bootstrap 95% CI on the median runtime ratio (competitor / fastest)
  - Holm-Bonferroni family-wise error correction across pairwise comparisons
"""
from __future__ import annotations

import glob
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

_SEED_RE = re.compile(r"_seed(\d+)_result\.json$")


def _extract_seed(rec: dict, path: str) -> int | None:
    for key in ("seed_used", "requested_seed"):
        if rec.get(key) is not None:
            return int(rec[key])
    m = _SEED_RE.search(os.path.basename(path))
    return int(m.group(1)) if m else None


def _holm_adjust(p_values: list[float | None]) -> list[float | None]:
    """Holm-Bonferroni step-down adjustment preserving None/NaN entries."""
    indexed = [
        (idx, float(p))
        for idx, p in enumerate(p_values)
        if p is not None and np.isfinite(p)
    ]
    out: list[float | None] = [None] * len(p_values)
    m = len(indexed)
    if m == 0:
        return out
    indexed.sort(key=lambda kv: kv[1])
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        adj = min(1.0, p * (m - rank))
        running_max = max(running_max, adj)
        out[orig_idx] = running_max
    return out


def _bootstrap_ratio_ci(
    t_fast: np.ndarray,
    t_other: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap 95% CI on median(t_other) / median(t_fast)."""
    rng = np.random.default_rng(seed)
    n_f, n_o = len(t_fast), len(t_other)
    if n_f == 0 or n_o == 0:
        return (float("nan"), float("nan"))
    if n_f == n_o:
        # Paired bootstrap when arrays are seed-aligned
        idx = rng.integers(0, n_f, size=(n_boot, n_f))
        med_f = np.median(t_fast[idx], axis=1)
        med_o = np.median(t_other[idx], axis=1)
    else:
        idx_f = rng.integers(0, n_f, size=(n_boot, n_f))
        idx_o = rng.integers(0, n_o, size=(n_boot, n_o))
        med_f = np.median(t_fast[idx_f], axis=1)
        med_o = np.median(t_other[idx_o], axis=1)
    ratios = np.where(med_f > 0.0, med_o / med_f, np.nan)
    lo, hi = np.nanpercentile(ratios, [2.5, 97.5])
    return (float(lo), float(hi))


def analyse_directory(root: str | Path, *, n_boot: int = 2000) -> dict:
    """Analyse all per-seed ``*_result.json`` files under ``root``."""
    root_path = Path(root)
    by_impl_seed: dict[str, dict[int, float]] = defaultdict(dict)
    times: dict[str, list[float]] = defaultdict(list)
    mems: dict[str, list[float]] = defaultdict(list)
    seed_respected_map: dict[str, bool] = {}
    errors: list[tuple[str, str]] = []

    for f in sorted(glob.glob(str(root_path / "*_result.json"))):
        if os.path.basename(f).startswith("implementation_perf"):
            continue
        d = json.loads(Path(f).read_text(encoding="utf-8"))
        if "error" in d:
            errors.append((os.path.basename(f), str(d["error"])[:80]))
            continue
        impl = str(d["implementation"])
        t = float(d["fit_time_s"])
        times[impl].append(t)
        mems[impl].append(float(d.get("peak_rss_gb", float("nan"))))
        seed = _extract_seed(d, f)
        if seed is not None:
            by_impl_seed[impl][seed] = t
        if "seed_respected" in d:
            seed_respected_map[impl] = bool(d["seed_respected"])
        elif impl not in seed_respected_map:
            seed_respected_map[impl] = impl not in ("pyamica_torch", "fortran_amica17")

    if not times:
        raise ValueError(f"no valid results under {root_path}")

    summary_rows = []
    for impl, ts_list in times.items():
        ts = np.asarray(ts_list, dtype=float)
        ms = np.asarray(mems[impl], dtype=float)
        med = float(np.median(ts))
        p25, p75 = np.percentile(ts, [25, 75])
        summary_rows.append({
            "implementation": impl,
            "n": int(len(ts)),
            "median_s": med,
            "iqr_s": float(p75 - p25),
            "min_s": float(ts.min()),
            "max_s": float(ts.max()),
            "spread_pct": float((ts.max() - ts.min()) / med * 100.0) if med else 0.0,
            "peak_rss_median_gb": float(np.nanmedian(ms)),
            "seed_respected": bool(seed_respected_map.get(impl, True)),
        })
    summary_rows.sort(key=lambda r: r["median_s"])

    seed_not_respected = sorted(
        r["implementation"] for r in summary_rows if not r["seed_respected"]
    )

    comparisons = []
    if len(summary_rows) >= 2:
        fastest = summary_rows[0]["implementation"]
        fast_seed_map = by_impl_seed[fastest]
        fast_arr = np.asarray(times[fastest], dtype=float)

        raw_ps: list[float | None] = []
        for row in summary_rows[1:]:
            other = row["implementation"]
            other_seed_map = by_impl_seed[other]
            common_seeds = sorted(set(fast_seed_map) & set(other_seed_map))
            if common_seeds:
                tf = np.asarray([fast_seed_map[s] for s in common_seeds], dtype=float)
                to = np.asarray([other_seed_map[s] for s in common_seeds], dtype=float)
            else:
                tf = fast_arr
                to = np.asarray(times[other], dtype=float)

            ci_lo, ci_hi = _bootstrap_ratio_ci(tf, to, n_boot=n_boot, seed=0)
            p_val: float | None = None
            if len(common_seeds) >= 5:
                diffs = to - tf
                if np.any(diffs != 0.0):
                    try:
                        _, p = stats.wilcoxon(diffs, alternative="two-sided")
                        p_val = float(p)
                    except Exception:
                        p_val = None
            raw_ps.append(p_val)
            ratio = float(row["median_s"] / summary_rows[0]["median_s"]) if summary_rows[0]["median_s"] else float("nan")
            comparisons.append({
                "fastest": fastest,
                "compared": other,
                "n_paired": len(common_seeds),
                "median_ratio": ratio,
                "bootstrap_ci95_ratio": [ci_lo, ci_hi],
                "wilcoxon_p": p_val,
                "holm_p": None,
                "compared_seed_respected": row["seed_respected"],
            })

        holm_ps = _holm_adjust(raw_ps)
        for comp, hp in zip(comparisons, holm_ps):
            comp["holm_p"] = hp

    return {
        "root": str(root_path),
        "errors": errors,
        "summary": summary_rows,
        "seed_not_respected": seed_not_respected,
        "comparisons": comparisons,
    }


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    default_root = os.environ.get("AMICA_LOCAL_SEEDS_DIR", "results/comparator/local_seeds/mne_sample")
    root = args[0] if args else default_root

    try:
        rep = analyse_directory(root)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    for fname, err in rep["errors"]:
        print(f"  ! {fname}: {err}")

    print(
        f"{'implementation':28} {'n':>2} {'seed?':>5} {'median s':>9} "
        f"{'IQR s':>7} {'min':>8} {'max':>8} {'peak GiB':>9}"
    )
    print("-" * 86)
    for r in rep["summary"]:
        sr = "yes" if r["seed_respected"] else "no*"
        print(
            f"{r['implementation']:28} {r['n']:2d} {sr:>5} {r['median_s']:9.1f} "
            f"{r['iqr_s']:7.1f} {r['min_s']:8.1f} {r['max_s']:8.1f} {r['peak_rss_median_gb']:9.2f}"
        )

    if rep["seed_not_respected"]:
        print()
        print(
            f"* Note: {', '.join(rep['seed_not_respected'])} have seed_respected=False "
            "(fix_init=True); spread reflects runtime noise, not initialization variance."
        )

    if rep["comparisons"]:
        print()
        print("Pairwise comparisons vs fastest (paired Wilcoxon + Holm-Bonferroni + 95% bootstrap ratio CI):")
        for c in rep["comparisons"]:
            lo, hi = c["bootstrap_ci95_ratio"]
            p_txt = f"p={c['wilcoxon_p']:.4g}" if c["wilcoxon_p"] is not None else "p=n/a (n<5)"
            hp_txt = f"holm_p={c['holm_p']:.4g}" if c["holm_p"] is not None else "holm_p=n/a"
            flag = "" if c["compared_seed_respected"] else " [seed_respected=False]"
            print(
                f"  {c['compared']:28} ratio={c['median_ratio']:.2f}x "
                f"95% CI [{lo:.2f}x, {hi:.2f}x]  {p_txt}  {hp_txt}{flag}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
