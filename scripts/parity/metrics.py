"""Comparison metrics for AMICA parity testing."""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import gammaln, logsumexp


def cosine_similarity_matrix(M1: np.ndarray, M2: np.ndarray) -> np.ndarray:
    """Return signed row-wise cosine similarity ``(n, m)`` with finite safety.

    Non-finite values are replaced with zero before normalization; zero-norm
    rows yield similarity 0.0 so Hungarian matching never receives NaN/Inf.
    """
    a = np.nan_to_num(np.asarray(M1, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    b = np.nan_to_num(np.asarray(M2, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    norm_a = np.linalg.norm(a, axis=1, keepdims=True)
    norm_b = np.linalg.norm(b, axis=1, keepdims=True)
    a_unit = np.divide(a, norm_a, out=np.zeros_like(a), where=norm_a > 0.0)
    b_unit = np.divide(b, norm_b, out=np.zeros_like(b), where=norm_b > 0.0)
    sim = a_unit @ b_unit.T
    return np.clip(np.nan_to_num(sim, nan=0.0, posinf=0.0, neginf=0.0), -1.0, 1.0)


def match_rows_cosine(
    reference: np.ndarray, candidate: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Match rows of ``candidate`` to ``reference`` by ``|cos(a, b)|``.

    Returns ``(col_ind, signs, abs_cos)`` where ``signs`` are strictly in
    ``{-1.0, +1.0}`` (orthogonal/zero rows map to ``+1.0`` rather than zeroing
    out the row).
    """
    sim = cosine_similarity_matrix(reference, candidate)
    row_ind, col_ind = linear_sum_assignment(-np.abs(sim))
    raw = sim[row_ind, col_ind]
    signs = np.where(raw < 0.0, -1.0, 1.0)
    return col_ind, signs, np.abs(raw)


def match_and_align(M1: np.ndarray, M2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Match rows of ``M2`` to ``M1`` by cosine similarity, then sign-align.

    Returns ``(M2_aligned, row_abs_cos)``.
    """
    col_ind, signs, abs_cos = match_rows_cosine(M1, M2)
    M2_aligned = np.asarray(M2, dtype=np.float64)[col_ind].copy()
    M2_aligned *= signs[:, None]
    return M2_aligned, abs_cos


def as_model_array(value) -> np.ndarray:
    """Normalise a single-model or multi-model matrix to ``(M, C, D)``."""
    array = np.asarray(value, dtype=np.float64)
    return array[None, ...] if array.ndim == 2 else array


def match_models(
    reference: np.ndarray, candidate: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Align candidate models by mean Hungarian-matched row cosine similarity."""
    ref = as_model_array(reference)
    cand = as_model_array(candidate)
    if ref.shape != cand.shape:
        raise ValueError(f"model matrix shape mismatch: {ref.shape} vs {cand.shape}")
    score = np.zeros((ref.shape[0], cand.shape[0]), dtype=np.float64)
    for left in range(ref.shape[0]):
        for right in range(cand.shape[0]):
            _, _, similarities = match_rows_cosine(ref[left], cand[right])
            score[left, right] = float(similarities.mean())
    rows, columns = linear_sum_assignment(-score)
    if not np.array_equal(rows, np.arange(ref.shape[0])):
        raise AssertionError("unexpected model assignment order")
    return columns, score[rows, columns]


def rejection_metrics(
    reference_mask, candidate_mask, planted_outliers=None
) -> dict:
    """Compare rejection masks using counts, Jaccard overlap, and outlier recall.

    When neither solver rejects any sample (``union == 0``), Jaccard is ``0.0``
    so a ``do_reject=True`` cell can never vacuously pass with zero rejections.
    """
    reference = np.asarray(reference_mask, dtype=bool)
    candidate = np.asarray(candidate_mask, dtype=bool)
    if reference.shape != candidate.shape:
        raise ValueError("rejection mask shape mismatch")
    ref_rejected = ~reference
    cand_rejected = ~candidate
    union = int(np.sum(ref_rejected | cand_rejected))
    intersection = int(np.sum(ref_rejected & cand_rejected))
    jaccard = 0.0 if union == 0 else float(intersection / union)
    out = {
        "reference_rejected": int(ref_rejected.sum()),
        "candidate_rejected": int(cand_rejected.sum()),
        "rejected_count_difference": int(abs(ref_rejected.sum() - cand_rejected.sum())),
        "rejection_jaccard": jaccard,
    }
    if planted_outliers is not None:
        idx = np.asarray(planted_outliers, dtype=int)
        if idx.size > 0:
            out["planted_outlier_count"] = int(idx.size)
            out["planted_outlier_recall_reference"] = float(np.mean(ref_rejected[idx]))
            out["planted_outlier_recall_candidate"] = float(np.mean(cand_rejected[idx]))
            out["planted_outlier_recall"] = min(
                out["planted_outlier_recall_reference"],
                out["planted_outlier_recall_candidate"],
            )
    return out


def normalized_rmse(reference, candidate) -> float:
    """RMSE divided by reference IQR, with a stable zero-IQR fallback."""
    reference = np.asarray(reference, dtype=np.float64)
    candidate = np.asarray(candidate, dtype=np.float64)
    rmse = float(np.sqrt(np.mean((reference - candidate) ** 2)))
    scale = float(np.subtract(*np.percentile(reference, (75, 25))))
    if scale <= np.finfo(float).eps:
        scale = max(float(np.std(reference)), 1.0)
    return rmse / scale


def compute_final_posteriors(data: np.ndarray, result: dict) -> np.ndarray:
    """Compute exact multi-model posteriors ``p(h|t)`` from final saved parameters.

    Evaluates the AMICA generalized-Gaussian mixture log-joint on ``data`` using
    ``(sphere, mean, W, c, alpha, mu, beta, rho, gm)`` so both Fortran and
    Python posteriors are compared at the exact same final iterate (avoiding
    Fortran's 1-iteration pre-update ``LLt`` write offset).
    """
    sphere = np.asarray(result["sphere"], dtype=np.float64)
    mean = np.asarray(result["mean"], dtype=np.float64)
    W_all = as_model_array(result["W"])  # (M, C, C)
    n_models, n_comp, _ = W_all.shape
    c_arr = np.asarray(result["c"], dtype=np.float64)
    c_all = c_arr[None, :] if c_arr.ndim == 1 else c_arr  # (M, C)
    alpha_all = as_model_array(result["alpha"])  # (M, K, C)
    mu_all = as_model_array(result["mu"])
    beta_all = as_model_array(result["beta"])
    rho_all = as_model_array(result["rho"])
    gm = np.atleast_1d(np.asarray(result["gm"], dtype=np.float64))

    data_white = sphere @ (np.asarray(data, dtype=np.float64) - mean[:, None])  # (C, T)
    n_samples = data_white.shape[1]
    log_joint = np.empty((n_models, n_samples), dtype=np.float64)

    for h in range(n_models):
        y = W_all[h] @ (data_white - c_all[h][:, None])  # (C, T)
        _, log_abs_det = np.linalg.slogdet(W_all[h])
        # (K, C) constants: log(alpha) + log(beta) - log(2 * Gamma(1 + 1/rho))
        log_coeff = (
            np.log(np.maximum(alpha_all[h], 1e-300))
            + np.log(np.maximum(beta_all[h], 1e-300))
            - np.log(2.0)
            - gammaln(1.0 + 1.0 / rho_all[h])
        )
        # Accumulate sum over components i of logsumexp_j log p_{i,j}(y_{i,t})
        src_ll = np.zeros(n_samples, dtype=np.float64)
        for i in range(n_comp):
            z = np.abs(beta_all[h, :, i : i + 1] * (y[i : i + 1, :] - mu_all[h, :, i : i + 1]))
            log_terms = log_coeff[:, i : i + 1] - np.power(z, rho_all[h, :, i : i + 1])
            src_ll += logsumexp(log_terms, axis=0)
        log_joint[h] = src_ll + log_abs_det + np.log(max(float(gm[h]), 1e-300))

    log_norm = logsumexp(log_joint, axis=0, keepdims=True)
    return np.exp(log_joint - log_norm)
