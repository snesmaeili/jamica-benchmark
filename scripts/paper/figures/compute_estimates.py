"""Paired contrast estimates for the real-EEG single-model benchmark (Fig. 3 & Table 1).

From completed subject-level CSVs under ``--results-root`` (default:
``$JAMICA_BENCH_RESULTS``), computes paired within-subject differences
(``jamica`` JAX-GPU minus Picard / extended Infomax / FastICA), 10,000-resample
bootstrap 95% CIs, Cohen's d_z, paired-t and Wilcoxon p-values, and
Holm-adjusted p-values across the 9 dataset x comparator cells.

Writes ``estimates_realeeg.csv`` to ``--out``. Performs no model fitting.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sstats

from _paths import add_path_args, configure_paths, study_agg

AMICA = "AMICA-Python (JAX-GPU)"
AMICA_ALIASES = ("AMICA-Python (JAX-GPU)", "jamica (JAX-GPU)", "jamica")
COMPARATORS = ["Picard", "Infomax", "FastICA"]
METRICS = {
    "mir_kbits_s": +1,
    "remnant_pmi_percent": -1,
    "nd_5_percent": +1,
    "nd_10_percent": +1,
}


def _load_realeeg_by_dataset() -> dict[str, pd.DataFrame]:
    """Load real-EEG quality tables from ``results/realeeg/aggregated/``."""
    agg = study_agg("realeeg")
    out: dict[str, pd.DataFrame] = {}
    for ds in ("ds004505", "ds004504", "ds004621"):
        p = agg / ds / "benchmark_results.csv"
        if p.is_file():
            out[ds] = pd.read_csv(p)
    if out:
        return out
    unified = agg / "benchmark_results.csv"
    if unified.is_file():
        df = pd.read_csv(unified)
        if "dataset" in df.columns:
            for ds, sub in df.groupby("dataset", sort=False):
                out[str(ds)] = sub.copy()
            return out
        return {"ds004505": df}
    raise FileNotFoundError(
        f"No real-EEG benchmark_results.csv under {agg} "
        "(expected results/realeeg/aggregated/<dataset>/benchmark_results.csv or benchmark_results.csv)"
    )


def _bootstrap_ci(
    vals: np.ndarray,
    *,
    statistic=np.mean,
    n_boot: int = 10_000,
    seed: int = 42,
) -> tuple[float, float, float]:
    arr = np.asarray(vals, dtype=float)
    arr = arr[np.isfinite(arr)]
    est = float(statistic(arr))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    boots = statistic(arr[idx], axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return est, float(lo), float(hi)


def _cohens_dz(diff: np.ndarray, *, n_boot: int = 10_000, seed: int = 42) -> tuple[float, float, float]:
    arr = np.asarray(diff, dtype=float)
    arr = arr[np.isfinite(arr)]
    sd = float(np.std(arr, ddof=1))
    dz = float(np.mean(arr) / sd) if sd > 0 else float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    samples = arr[idx]
    s_sd = np.std(samples, axis=1, ddof=1)
    s_dz = np.where(s_sd > 0, np.mean(samples, axis=1) / s_sd, np.nan)
    lo, hi = np.nanpercentile(s_dz, [2.5, 97.5])
    return dz, float(lo), float(hi)


def _holm(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    m = p.size
    order = np.argsort(p)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(p[idx]) * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def _paired(amica: pd.Series, comp: pd.Series) -> tuple[np.ndarray, int]:
    j = pd.concat([amica.rename("a"), comp.rename("c")], axis=1).dropna()
    return (j["a"] - j["c"]).to_numpy(), len(j)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    add_path_args(ap)
    args = ap.parse_args(argv)
    data_root, out_root = configure_paths(args.results_root, args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    datasets = _load_realeeg_by_dataset()

    rows = []
    for ds, raw_df in datasets.items():
        df = raw_df[["subject", "method", *METRICS]].copy()
        for metric, hib in METRICS.items():
            a = df[df.method.isin(AMICA_ALIASES)].set_index("subject")[metric]
            for comp in COMPARATORS:
                c = df[df.method == comp].set_index("subject")[metric]
                diff, n = _paired(a, c)
                if n < 3 or not np.isfinite(diff).any():
                    continue
                mean, lo, hi = _bootstrap_ci(diff, statistic=np.mean)
                dz, dzlo, dzhi = _cohens_dz(diff)
                t_p = float(sstats.ttest_rel(diff, np.zeros_like(diff)).pvalue)
                try:
                    w_p = float(sstats.wilcoxon(diff).pvalue)
                except ValueError:
                    w_p = np.nan
                favours = int(np.sum(np.sign(diff) == np.sign(hib)))
                rows.append(
                    dict(
                        dataset=ds,
                        comparator=comp,
                        metric=metric,
                        n=n,
                        mean_diff=mean,
                        ci_lo=lo,
                        ci_hi=hi,
                        dz=dz,
                        dz_lo=dzlo,
                        dz_hi=dzhi,
                        t_p=t_p,
                        wilcoxon_p=w_p,
                        favours_amica=favours,
                        higher_is_better=hib,
                    )
                )
    out = pd.DataFrame(rows)
    out["holm_p"] = np.nan
    for metric in METRICS:
        m = out.metric == metric
        out.loc[m, "holm_p"] = _holm(out.loc[m, "t_p"].to_numpy())
    out_path = out_root / "estimates_realeeg.csv"
    out.to_csv(out_path, index=False)
    print(f"wrote {out_path} ({len(out)} contrast rows)")


if __name__ == "__main__":
    main()
