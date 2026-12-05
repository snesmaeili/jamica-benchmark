"""Shared quantitative comparison metrics for the AMICA implementation benchmark.

Consolidates unmixing-matrix similarity matching, per-iteration OLS cost estimation
(with standard error and 95% confidence interval), log-likelihood deltas, and
speedup ratios into a single tested module (Review 1 / R1-13 & R1-14).

Similarity definition
---------------------
By default, :func:`matched_row_similarity` computes **centered Pearson |r|**
between rows of two unmixing matrices ``Wa`` and ``Wb`` after Hungarian linear
assignment (invariant to component permutation and sign flips). Callers that
explicitly need uncentered cosine similarity (``|a . b| / (||a|| ||b||)``) must
pass ``metric="cosine"`` explicitly so the two definitions are never silently
mixed.
"""
from __future__ import annotations

import math
from typing import Literal, Sequence

import numpy as np
from scipy import stats
from scipy.optimize import linear_sum_assignment

SimilarityMetric = Literal["pearson", "cosine"]


def _normalize_rows(W: np.ndarray, *, center: bool) -> np.ndarray:
    arr = np.asarray(W, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2-D matrix (n_components, n_features), got shape {arr.shape}")
    if center:
        arr = arr - np.mean(arr, axis=1, keepdims=True)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms > 0.0, norms, 1.0)
    out = arr / safe_norms
    out = np.where(norms > 0.0, out, 0.0)
    return out


def matched_row_similarity(
    Wa: np.ndarray,
    Wb: np.ndarray,
    *,
    metric: SimilarityMetric = "pearson",
) -> dict[str, object]:
    """Compute Hungarian-matched unsigned row similarity between ``Wa`` and ``Wb``.

    Parameters
    ----------
    Wa, Wb : array-like of shape (n_components, n_features)
        Unmixing (or spatial-map) matrices to compare row-by-row.
    metric : {"pearson", "cosine"}, default="pearson"
        ``"pearson"`` mean-centers each row before unit-norm scaling (exact
        unsigned Pearson correlation ``|r|``). ``"cosine"`` skips mean-centering
        (unsigned cosine similarity ``|a . b| / (||a|| ||b||)``).

    Returns
    -------
    dict
        ``{"metric", "mean", "min", "median", "row_ind", "col_ind", "matched"}``.
        If shapes disagree or matrices are empty, ``mean``/``min``/``median`` are
        ``float("nan")``.
    """
    if metric not in ("pearson", "cosine"):
        raise ValueError(f"Unsupported similarity metric {metric!r}; expected 'pearson' or 'cosine'")
    a = np.asarray(Wa, dtype=np.float64)
    b = np.asarray(Wb, dtype=np.float64)
    if a.ndim != 2 or b.ndim != 2 or a.shape != b.shape or a.shape[0] == 0:
        return {
            "metric": metric,
            "mean": float("nan"),
            "min": float("nan"),
            "median": float("nan"),
            "row_ind": [],
            "col_ind": [],
            "matched": [],
        }

    center = metric == "pearson"
    an = _normalize_rows(a, center=center)
    bn = _normalize_rows(b, center=center)
    sim = np.abs(an @ bn.T)
    sim = np.where(np.isfinite(sim), np.clip(sim, 0.0, 1.0), 0.0)

    row_ind, col_ind = linear_sum_assignment(-sim)
    matched = sim[row_ind, col_ind]
    return {
        "metric": metric,
        "mean": float(np.mean(matched)),
        "min": float(np.min(matched)),
        "median": float(np.median(matched)),
        "row_ind": row_ind.tolist(),
        "col_ind": col_ind.tolist(),
        "matched": matched.tolist(),
    }


def matched_mean_corr(
    Wa: np.ndarray,
    Wb: np.ndarray,
    *,
    metric: SimilarityMetric = "pearson",
) -> float:
    """Mean Hungarian-matched unsigned row correlation (default: centered Pearson |r|)."""
    return float(matched_row_similarity(Wa, Wb, metric=metric)["mean"])


def matched_min_corr(
    Wa: np.ndarray,
    Wb: np.ndarray,
    *,
    metric: SimilarityMetric = "pearson",
) -> float:
    """Worst (minimum) Hungarian-matched unsigned row correlation (default: centered Pearson |r|)."""
    return float(matched_row_similarity(Wa, Wb, metric=metric)["min"])


def ols_iter_cost(
    iters: Sequence[float | int],
    times_s: Sequence[float],
    *,
    confidence: float = 0.95,
) -> dict[str, float | int | None]:
    """Fit ``time_s = intercept_s + s_per_iter * n_iter`` by OLS with SE and t-CI.

    Returns NaN/None inference fields cleanly when ``n < 2`` or variance in ``iters``
    is zero, and returns ``slope_se_s = None`` when ``df = n - 2 <= 0``.
    """
    x = np.asarray(iters, dtype=np.float64)
    y = np.asarray(times_s, dtype=np.float64)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    n = int(x.size)
    if n < 2 or float(np.ptp(x)) == 0.0:
        return {
            "n": n,
            "df": max(0, n - 2),
            "s_per_iter": float("nan"),
            "ms_per_iter": float("nan"),
            "intercept_s": float("nan"),
            "slope_se_s": None,
            "ms_per_iter_se": None,
            "ms_per_iter_ci95_low": None,
            "ms_per_iter_ci95_high": None,
            "r2": float("nan"),
        }

    xm = float(np.mean(x))
    ym = float(np.mean(y))
    dx = x - xm
    dy = y - ym
    sxx = float(np.dot(dx, dx))
    sxy = float(np.dot(dx, dy))
    syy = float(np.dot(dy, dy))
    slope = sxy / sxx
    intercept = ym - slope * xm
    resid = y - (intercept + slope * x)
    sse = float(np.dot(resid, resid))
    r2 = 1.0 - (sse / syy) if syy > 0.0 else 1.0

    df = n - 2
    slope_se: float | None = None
    ms_se: float | None = None
    ci_lo: float | None = None
    ci_hi: float | None = None
    if df > 0:
        s2 = sse / df
        slope_se = math.sqrt(max(0.0, s2 / sxx))
        ms_se = slope_se * 1000.0
        alpha = 1.0 - float(confidence)
        t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df))
        ci_lo = (slope - t_crit * slope_se) * 1000.0
        ci_hi = (slope + t_crit * slope_se) * 1000.0

    return {
        "n": n,
        "df": df,
        "s_per_iter": float(slope),
        "ms_per_iter": float(slope * 1000.0),
        "intercept_s": float(intercept),
        "slope_se_s": slope_se,
        "ms_per_iter_se": ms_se,
        "ms_per_iter_ci95_low": ci_lo,
        "ms_per_iter_ci95_high": ci_hi,
        "r2": float(r2),
    }


def delta_ll(ll_candidate: float, ll_reference: float) -> float:
    """Absolute log-likelihood discrepancy ``|ll_candidate - ll_reference|``."""
    return float(abs(float(ll_candidate) - float(ll_reference)))


def speedup_ratio(baseline_cost: float, candidate_cost: float) -> float:
    """Speedup factor ``baseline_cost / candidate_cost`` (> 1 means candidate is faster)."""
    b = float(baseline_cost)
    c = float(candidate_cost)
    if not (math.isfinite(b) and math.isfinite(c)) or c <= 0.0:
        return float("nan")
    return float(b / c)
