"""Ground-truth scoring for the MNE-native synthetic source-recovery benchmark.

Given the true mixing matrix ``A_true`` (channels x n_true_sources, in
sensor space after the same preprocessing the ICA saw), the true source
waveforms ``S_true`` (n_true_sources x n_samples, after the same
resampling/filtering as the Raw the ICA saw), and a fitted
``mne.preprocessing.ICA``, compute:

  - Hungarian-matched topography correlations |r_topo_i| (shared strict helper)
  - Hungarian-matched source-time-course correlations |r_source_i|
  - Signal-to-interference ratio (SIR, dB) and symmetric KL of source PDFs
  - Normalised Amari index on the matched square W_hat[matched] @ A_true
  - Complete MIR (mutual information reduction) in matched subspace coordinates

This module is self-contained: it imports only numpy + scipy and does
not pull in mne (the caller passes plain arrays).

The dispatch / saving logic lives in ``run_one_synthetic.py``; the
aggregator (``aggregate_synthetic.py``) reads the JSON fields this writes.
"""
from __future__ import annotations

from pathlib import Path
import sys
import warnings

import numpy as np
from scipy.optimize import linear_sum_assignment

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from amica_python.benchmark.metrics import knn_1d_distances, knn_1d_entropy  # noqa: E402


def _zero_mean(arr, axis):
    return arr - arr.mean(axis=axis, keepdims=True)


def _as_finite_matrix(value: np.ndarray, *, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError(f"{name} must be two-dimensional; got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains non-finite values")
    return array


def centre_normalise_topographies(matrix: np.ndarray, *, name: str = "topography matrix") -> np.ndarray:
    """Centre and L2-normalise each sensor-space topography column.

    Strictly rejects non-2D arrays, NaN/Inf entries, and constant or zero columns.
    """
    matrix = _as_finite_matrix(matrix, name=name)
    centred = matrix - matrix.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(centred, axis=0, keepdims=True)
    if np.any(norms <= np.finfo(np.float64).eps):
        raise ValueError(f"{name} contains a constant or zero column")
    return centred / norms


def hungarian_match_topographies(A_true, A_hat):
    """Permute & sign-flip columns of A_hat to align with A_true.

    Shared strict Hungarian topography matcher used by both synthetic
    benchmark scoring and the Figure 2 topography audit.

    Parameters
    ----------
    A_true : ndarray (n_channels, n_true_sources)
        True mixing matrix in sensor space (average-referenced if the
        downstream pipeline uses average reference).
    A_hat : ndarray (n_channels, n_components)
        Recovered topographies in sensor space (e.g.
        ``ica.get_components()`` from mne.preprocessing.ICA).

    Returns
    -------
    match : dict with keys
        col_idx_in_hat     : (n_true_sources,) index into A_hat columns
        signs              : (n_true_sources,) +/-1 int8 to flip A_hat columns
        r_topo             : (n_true_sources,) signed correlations
        r_topo_abs         : (n_true_sources,) |r| of matched pairs in [0, 1]
        correlation_matrix : (n_true_sources, n_components) signed correlations
    """
    A_true = _as_finite_matrix(A_true, name="A_true")
    A_hat = _as_finite_matrix(A_hat, name="A_hat")
    if A_true.shape[0] != A_hat.shape[0]:
        raise ValueError(
            "A_true and A_hat must have the same sensor dimension; "
            f"got {A_true.shape[0]} and {A_hat.shape[0]}"
        )
    n_true = A_true.shape[1]
    n_hat = A_hat.shape[1]
    if n_hat < n_true:
        raise ValueError(
            f"Need at least n_true ({n_true}) recovered components, "
            f"got {n_hat}."
        )

    true_z = centre_normalise_topographies(A_true, name="A_true")
    hat_z = centre_normalise_topographies(A_hat, name="A_hat")
    correlations = true_z.T @ hat_z  # (n_true, n_hat)
    row_idx, col_idx = linear_sum_assignment(-np.abs(correlations))
    order = np.argsort(row_idx)
    row_idx = row_idx[order]
    col_idx = col_idx[order]
    if not np.array_equal(row_idx, np.arange(n_true)):
        raise AssertionError("Hungarian assignment did not cover every planted source")

    r_signed = np.clip(correlations[row_idx, col_idx], -1.0, 1.0)
    signs = np.where(r_signed >= 0.0, 1, -1).astype(np.int8)
    r_abs = np.clip(np.abs(r_signed), 0.0, 1.0)
    if not np.all(np.isfinite(r_abs)):
        raise AssertionError("matched correlations contain non-finite values")
    return {
        "col_idx_in_hat": col_idx.astype(int),
        "signs": signs,
        "r_topo": r_signed.astype(float),
        "r_topo_abs": r_abs.astype(float),
        "correlation_matrix": correlations,
    }


def score_source_timecourses(S_true, S_hat, col_idx, signs):
    """Per-matched-pair |corr| between true and recovered source signals.

    Parameters
    ----------
    S_true : ndarray (n_true_sources, n_samples)
        True source waveforms (after same resampling/filtering as the
        Raw the ICA was fit on).
    S_hat : ndarray (n_components, n_samples)
        Recovered sources, e.g. ``ica.get_sources(raw).get_data()``.
    col_idx, signs : from ``hungarian_match_topographies``.

    Returns
    -------
    dict
        r_source        : (n_true,) signed correlations
        r_source_abs    : (n_true,) |r|
        rmse_normalised : (n_true,) ||S_true - sign * scale * S_hat[matched]||
                          / ||S_true||  per source
    """
    S_true = np.asarray(S_true, dtype=np.float64)
    S_hat = np.asarray(S_hat, dtype=np.float64)
    n_true = S_true.shape[0]
    if S_hat.shape[1] != S_true.shape[1]:
        raise ValueError(
            f"Sample count mismatch: S_true has {S_true.shape[1]}, "
            f"S_hat has {S_hat.shape[1]}. Run them through the same "
            f"resample/filter chain first."
        )
    S_true_c = _zero_mean(S_true, axis=1)
    S_hat_picked = S_hat[col_idx] * signs[:, None]
    S_hat_c = _zero_mean(S_hat_picked, axis=1)

    s_true_norm = np.linalg.norm(S_true_c, axis=1)
    s_hat_norm = np.linalg.norm(S_hat_c, axis=1)
    denom = s_true_norm * s_hat_norm
    safe = denom > 0
    r_signed = np.zeros(n_true)
    r_signed[safe] = (S_true_c[safe] * S_hat_c[safe]).sum(axis=1) / denom[safe]
    r_signed = np.clip(r_signed, -1.0, 1.0)

    # Scale-match (LS) then RMSE: scale = <S_true, S_hat> / <S_hat, S_hat>
    scale = np.zeros(n_true)
    s_hat_sq = (S_hat_c * S_hat_c).sum(axis=1)
    scale_safe = s_hat_sq > 0
    scale[scale_safe] = (S_true_c[scale_safe] * S_hat_c[scale_safe]).sum(
        axis=1) / s_hat_sq[scale_safe]
    resid = S_true_c - scale[:, None] * S_hat_c
    rmse_norm = np.zeros(n_true)
    rmse_norm[s_true_norm > 0] = (
        np.linalg.norm(resid[s_true_norm > 0], axis=1) /
        s_true_norm[s_true_norm > 0])

    return {
        "r_source": r_signed,
        "r_source_abs": np.abs(r_signed),
        "rmse_normalised": rmse_norm,
    }


def sir_db(S_true, S_hat, col_idx, signs, max_db=100.0):
    """Signal-to-interference ratio (dB) per matched source.

    For correlation ``r`` between true source and scale-matched estimate,
    signal power is proportional to ``r^2`` and residual interference power
    is proportional to ``1 - r^2``, giving::

        SIR_i = 10 * log10(r_i^2 / (1 - r_i^2))

    Identical signals (``r^2 -> 1``) clip at ``+max_db``; orthogonal signals
    (``r = 0``) return ``-inf``. Higher is better. Returns ``(n_true,)`` array.
    """
    sc = score_source_timecourses(S_true, S_hat, col_idx, signs)
    r2 = np.clip(sc["r_source_abs"] ** 2, 0.0, 1.0)
    out = np.empty_like(r2, dtype=np.float64)
    for i, val in enumerate(r2):
        if val <= 0.0:
            out[i] = -np.inf
        elif val >= 1.0 - 1e-12:
            out[i] = float(max_db)
        else:
            out[i] = min(float(10.0 * np.log10(val / (1.0 - val))), float(max_db))
    return out


def symmetric_kl_pdf(S_true, S_hat, col_idx, signs, n_bins=100, clip_sd=5.0, eps=1e-6):
    """Symmetric KL divergence between true and recovered source PDFs per pair.

    Each matched/sign-flipped pair is z-scored, clipped to ``[-clip_sd, clip_sd]``
    so heavy tails are counted in the boundary bins rather than dropped, binned
    into empirical probabilities, and smoothed in probability space (sample-size
    independent): ``p = (p_emp + eps) / (1 + n_bins * eps)``. Low = recovered
    density matches truth. Returns ``(n_true,)`` array.
    """
    S_true = np.asarray(S_true, dtype=np.float64)
    S_hat = np.asarray(S_hat, dtype=np.float64)
    n_true = S_true.shape[0]
    picked = S_hat[col_idx] * signs[:, None]
    grid = np.linspace(-clip_sd, clip_sd, n_bins + 1)
    out = np.full(n_true, np.nan)
    for i in range(n_true):
        a = S_true[i] - S_true[i].mean()
        b = picked[i] - picked[i].mean()
        sa, sb = a.std(), b.std()
        if sa <= 0 or sb <= 0:
            continue
        za = np.clip(a / sa, -clip_sd, clip_sd)
        zb = np.clip(b / sb, -clip_sd, clip_sd)
        pa, _ = np.histogram(za, bins=grid)
        pb, _ = np.histogram(zb, bins=grid)
        p_emp = pa.astype(np.float64) / float(pa.sum())
        q_emp = pb.astype(np.float64) / float(pb.sum())
        p = (p_emp + eps) / (1.0 + n_bins * eps)
        q = (q_emp + eps) / (1.0 + n_bins * eps)
        out[i] = float(np.sum(p * np.log(p / q)) + np.sum(q * np.log(q / p)))
    return out


def amari_index(W_hat, A_true):
    """Normalised Amari index of ``P = |W_hat @ A_true|``.

    Lower is better; ``0.0`` = perfect recovery (up to permutation, sign, and
    scale). Returns ``nan`` if inputs are non-finite, shape is ``< 2``, or any
    row/column of ``P`` is identically zero (preventing negative bogus scores).
    For rectangular ``W_hat`` (``n_components > n_true``), callers evaluating
    cortical recovery should pass the matched square subset
    ``W_hat[col_idx_in_hat]``.
    """
    W_hat = np.asarray(W_hat, dtype=np.float64)
    A_true = np.asarray(A_true, dtype=np.float64)
    if not (np.all(np.isfinite(W_hat)) and np.all(np.isfinite(A_true))):
        return float("nan")
    P = np.abs(W_hat @ A_true)
    n_rows, n_cols = P.shape
    if n_rows < 2 or n_cols < 2:
        return float("nan")
    row_max = P.max(axis=1, keepdims=True)
    col_max = P.max(axis=0, keepdims=True)
    if np.any(row_max <= 0.0) or np.any(col_max <= 0.0):
        return float("nan")
    row_term = (P / row_max).sum(axis=1) - 1.0
    col_term = (P / col_max).sum(axis=0) - 1.0
    val = float(
        0.5 * (row_term.sum() / (n_cols - 1) +
               col_term.sum() / (n_rows - 1)) /
        max(n_rows, n_cols)
    )
    return max(0.0, val)


def mir_kbits_per_sec(X_input, X_sources, sfreq, *, W=None, max_samples=20_000,
                     k_neighbors=5, random_state=0):
    """Complete Mutual Information Reduction (Kozachenko-Leonenko kNN entropy).

    Computes Frank 2022 eq. (5) in matched coordinates::

        MIR = sum_i h(x_i) - sum_i h(y_i) + log2|det W|

    When ``X_input`` has more channels than ``X_sources`` (e.g. 59 sensors vs
    32 retained components), centred ``X_c`` and ``W`` are projected onto the
    orthonormal ``n_comp``-dimensional PCA subspace of ``X_input`` so that the
    subspace unmixing matrix ``W_sub = W @ U`` is square, channel-permutation
    invariant, translation-invariant (affine subspaces with nonzero orthogonal
    mean are accepted), and scale-invariant without arbitrary ``[:n_comp]``
    slicing.
    """
    if W is None:
        raise ValueError(
            "W is required to compute complete MIR with the log2|det W| term."
        )
    X_input = np.asarray(X_input, dtype=np.float64)
    X_sources = np.asarray(X_sources, dtype=np.float64)
    W = np.asarray(W, dtype=np.float64)
    if X_input.ndim != 2 or X_sources.ndim != 2 or W.ndim != 2:
        raise ValueError("X_input, X_sources, and W must be 2-D arrays.")
    n_in, n_t_in = X_input.shape
    n_comp, n_t_src = X_sources.shape
    if W.shape != (n_comp, n_in):
        raise ValueError(
            f"W shape {W.shape} does not match (n_components={n_comp}, n_channels={n_in})."
        )
    if n_in < n_comp:
        raise ValueError(
            f"Need n_channels ({n_in}) >= n_components ({n_comp}) for subspace MIR."
        )
    n_samples = min(n_t_in, n_t_src)

    if n_in == n_comp:
        X_proj = X_input[:, :n_samples]
        W_sub = W
        subspace_mode = False
    else:
        # Project centred X_c onto the orthonormal top-n_comp PCA subspace of X_input.
        X_slice = X_input[:, :n_samples]
        X_c = X_slice - X_slice.mean(axis=1, keepdims=True)
        cov = (X_c @ X_c.T) / max(n_samples - 1, 1)
        _, evecs = np.linalg.eigh(cov)
        U = evecs[:, -n_comp:][:, ::-1]  # (n_in, n_comp), U.T @ U = I
        X_proj = U.T @ X_c
        norm_xc = float(np.linalg.norm(X_c))
        if norm_xc > 0.0:
            proj_resid = float(np.linalg.norm(X_c - U @ X_proj) / norm_xc)
            if proj_resid > 1e-8:
                raise ValueError(
                    f"Input X_input does not lie in the {n_comp}-D retained subspace "
                    f"(||X_c - U U^T X_c|| / ||X_c|| = {proj_resid:.3e} > 1e-8); "
                    "subspace log2|det W| MIR formula is invalid for out-of-subspace data."
                )
        W_sub = W @ U  # (n_comp, n_comp)
        subspace_mode = True

    sign, logabsdet = np.linalg.slogdet(W_sub)
    if sign == 0 or not np.isfinite(logabsdet):
        raise ValueError("Subspace unmixing matrix W is singular (det = 0).")
    log2_abs_det_W = float(logabsdet / np.log(2.0))
    cond_W_sub = float(np.linalg.cond(W_sub))

    if n_samples > max_samples:
        rng = np.random.default_rng(random_state)
        idx = rng.choice(n_samples, max_samples, replace=False)
        idx.sort()
        Xi = X_proj[:, idx]
        Xs = X_sources[:, idx]
        n_used = max_samples
    else:
        Xi = X_proj
        Xs = X_sources[:, :n_samples]
        n_used = n_samples

    h_input_bits = float(
        sum(knn_1d_entropy(Xi[i], k=k_neighbors, unit="bits") for i in range(n_comp))
    )
    h_sources_bits = float(
        sum(knn_1d_entropy(Xs[i], k=k_neighbors, unit="bits") for i in range(n_comp))
    )
    bits_per_sample = h_input_bits - h_sources_bits + log2_abs_det_W
    kbits_per_sec = (bits_per_sample * float(sfreq)) / 1000.0
    return {
        "bits_per_sample": float(bits_per_sample),
        "kbits_per_sec": float(kbits_per_sec),
        "h_input_bits": float(h_input_bits),
        "h_sources_bits": float(h_sources_bits),
        "log2_abs_det_W": float(log2_abs_det_W),
        "cond_W_sub": cond_W_sub,
        "n_used_components": int(n_comp),
        "n_used_samples": int(n_used),
        "subspace_mode": bool(subspace_mode),
    }


def _observed_subspace_mir(X_observed, W_hat, sfreq):
    """Complete MIR on the top-n_comp retained PCA subspace of observed noisy data."""
    X_obs = np.asarray(X_observed, dtype=np.float64)
    W_hat = np.asarray(W_hat, dtype=np.float64)
    n_comp = W_hat.shape[0]
    X_c = X_obs - X_obs.mean(axis=1, keepdims=True)
    cov = (X_c @ X_c.T) / max(X_c.shape[1] - 1, 1)
    _, evecs = np.linalg.eigh(cov)
    U = evecs[:, -n_comp:][:, ::-1]  # (n_ch, n_comp)
    X_pca = U.T @ X_c               # (n_comp, n_samples)
    W_pca = W_hat @ U               # (n_comp, n_comp)
    Y_pca = W_pca @ X_pca
    return mir_kbits_per_sec(X_pca, Y_pca, sfreq, W=W_pca)


def score_one_fit(A_true, A_hat, S_true, S_hat, W_hat, sfreq, *,
                  X_observed=None, raise_on_mir_error=False):
    """Compute the full ground-truth scoring block for one fit.

    All arrays must already be in the SAME preprocessing state:
      - ``A_true``, ``A_hat`` in sensor space, average-referenced if pipeline uses average ref.
      - ``S_true``, ``S_hat`` at the same sampling rate (after resampling), same filter, same length.
      - ``W_hat`` is the recovered unmixing matrix in the same sensor space as ``A_true``.
      - Optional ``X_observed`` (n_channels, n_samples): actual observed noisy/artifact
        sensor data to compute retained-PCA-subspace MIR alongside noiseless cortical MIR.

    Returns a JSON-serialisable dict.
    """
    A_true = np.asarray(A_true, dtype=np.float64)
    A_hat = np.asarray(A_hat, dtype=np.float64)
    S_true = np.asarray(S_true, dtype=np.float64)
    S_hat = np.asarray(S_hat, dtype=np.float64)
    W_hat = np.asarray(W_hat, dtype=np.float64)

    topo = hungarian_match_topographies(A_true, A_hat)
    col_idx = topo["col_idx_in_hat"]
    signs = topo["signs"]
    src = score_source_timecourses(S_true, S_hat, col_idx, signs)
    sir_vals = sir_db(S_true, S_hat, col_idx, signs)
    skl_vals = symmetric_kl_pdf(S_true, S_hat, col_idx, signs)

    # Compute Amari index on the matched square W_hat[col_idx] so extra artifact
    # components (n_components > n_true) do not prevent perfect 0.0 recovery.
    W_matched = W_hat[col_idx]
    amari = amari_index(W_matched, A_true)
    amari_full = amari_index(W_hat, A_true) if W_hat.shape[0] != A_true.shape[1] else amari

    try:
        X_clean = A_true @ S_true
        Y_matched = W_matched @ X_clean
        mir = mir_kbits_per_sec(X_clean, Y_matched, sfreq, W=W_matched)
        mir_block = {
            "mir_vs_truth_bits_per_sample": mir["bits_per_sample"],
            "mir_vs_truth_kbits_s": mir["kbits_per_sec"],
            "mir_vs_truth_log2_abs_det_W": mir["log2_abs_det_W"],
            "mir_vs_truth_cond_W_sub": mir["cond_W_sub"],
            "mir_vs_truth_subspace_mode": mir["subspace_mode"],
        }
    except Exception as exc:
        if raise_on_mir_error:
            raise
        warnings.warn(f"mir_vs_truth failed in score_one_fit: {exc}", RuntimeWarning, stacklevel=2)
        mir_block = {"mir_vs_truth_error": str(exc)}

    if X_observed is not None:
        try:
            mir_obs = _observed_subspace_mir(X_observed, W_hat, sfreq)
            mir_block.update({
                "mir_observed_bits_per_sample": mir_obs["bits_per_sample"],
                "mir_observed_kbits_s": mir_obs["kbits_per_sec"],
                "mir_observed_log2_abs_det_W": mir_obs["log2_abs_det_W"],
                "mir_observed_cond_W_sub": mir_obs["cond_W_sub"],
            })
        except Exception as exc:
            if raise_on_mir_error:
                raise
            warnings.warn(f"mir_observed failed in score_one_fit: {exc}", RuntimeWarning, stacklevel=2)
            mir_block["mir_observed_error"] = str(exc)

    r_topo = topo["r_topo_abs"]
    r_src = src["r_source_abs"]
    sir_finite_or_clipped = [float(v) if np.isfinite(v) else None for v in sir_vals]
    sir_med = float(np.median(sir_vals)) if np.all(np.isfinite(sir_vals)) else float(np.nanmedian(np.where(np.isfinite(sir_vals), sir_vals, np.nan)))
    skl_med = float(np.nanmedian(skl_vals)) if np.any(np.isfinite(skl_vals)) else float("nan")

    block = {
        "n_true_sources": int(A_true.shape[1]),
        "n_components_recovered": int(A_hat.shape[1]),
        "matched_col_indices": col_idx.tolist(),
        "matched_signs": signs.tolist(),
        "r_topo": topo["r_topo"].tolist(),
        "r_topo_abs": r_topo.tolist(),
        "r_topo_median": float(np.median(r_topo)),
        "r_topo_min": float(r_topo.min()),
        "r_topo_max": float(r_topo.max()),
        "frac_r_topo_gt_0p95": float((r_topo > 0.95).mean()),
        "frac_r_topo_gt_0p99": float((r_topo > 0.99).mean()),
        "r_source": src["r_source"].tolist(),
        "r_source_abs": r_src.tolist(),
        "r_source_median": float(np.median(r_src)),
        "r_source_min": float(r_src.min()),
        "rmse_source_normalised": src["rmse_normalised"].tolist(),
        "rmse_source_normalised_median": float(np.median(src["rmse_normalised"])),
        "sir_db": sir_finite_or_clipped,
        "sir_db_median": sir_med if np.isfinite(sir_med) else None,
        "symmetric_kl_pdf": [float(v) if np.isfinite(v) else None for v in skl_vals],
        "symmetric_kl_median": skl_med if np.isfinite(skl_med) else None,
        "amari_index": amari,
        "amari_index_full": amari_full,
    }
    block.update(mir_block)
    return block
