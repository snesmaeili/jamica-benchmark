#!/usr/bin/env python
"""Run and audit one prespecified Python/Fortran AMICA parity cell."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from scripts.parity.adapters import AmicaPythonAdapter, FortranAdapter
from scripts.parity.metrics import (
    as_model_array,
    compute_final_posteriors,
    match_models,
    match_rows_cosine,
    normalized_rmse,
    rejection_metrics,
)
from scripts.validation.provenance import collect_provenance


# Pass/fail gates calibrated from empirical fir CPU A/B validation job 8452383
# (node fc30555, AMD EPYC 9655, max_threads=1, BLAS threads=1, do_opt_block=0,
# dble_data=1, jamica fa1fe4b) comparing -O2 (sha256 665b5771...) vs
# -O3 -march=native (sha256 a32f75f2...).
#
# IMPORTANT CALIBRATION DISCLOSURE:
#   1. THRESHOLDS below were calibrated from fir job 8452383's own worst
#      observed values across both builds, so job 8452383's 25/25 PASS is BY
#      CONSTRUCTION (these gates serve as future regression guards, not an
#      independent pass-count benchmark).
#   2. Paper tables report measured numerical values (ΔLL/LL, min |r|, W Frob,
#      density nRMSE), NOT pass counts.
#   3. Every continuous gate enforces a >= 2x safety margin over the worst
#      observed value in job 8452383 (gate / worst_obs for upper bounds;
#      (1 - gate) / (1 - worst_obs) for correlation lower bounds). Bounded
#      [0, 1] scores (rejection_jaccard, planted_outlier_recall) hit their 1.0
#      ceiling in 8452383; rejected_count_difference observed 0 (discrete tol 1).
#
# Exact gate margins vs fir job 8452383 worst observed (O2 & O3 combined):
#   single_ll_relative             : obs 2.873e-06 (O2:K3_newt_rej)  | gate 1.0e-05 | 3.48x
#   single_ll_traj_max_abs         : obs 1.843e-04 (O2:K3_newt_rej)  | gate 5.0e-04 | 2.71x
#   single_worst_row_correlation   : obs 0.99999962 (O2:real_eeg)    | gate 0.99999 | 26.24x
#   single_w_frobenius_rel         : obs 3.216e-04 (O3:real_eeg)     | gate 1.0e-03 | 3.11x
#   single_row_scale_tol           : obs 2.271e-04 (O2:indep_pca4)   | gate 1.0e-03 | 4.40x
#   single_c_max_abs               : obs 6.567e-17 (O2:real_eeg)     | gate 1.0e-06 | 1.52e10x
#   density_nrmse                  : obs 5.411e-03 (O2:M2_seed0:a)   | gate 1.5e-02 | 2.77x
#   reject_k5_ll_relative          : obs 1.410e-04 (O3:K5_newt_rej)  | gate 5.0e-04 | 3.55x
#   reject_k5_ll_traj_max_abs      : obs 4.167e-02 (O2:K5_newt_rej)  | gate 1.0e-01 | 2.40x
#   reject_k5_worst_row_correlation: obs 0.9999880 (O2:K5_newt_rej)  | gate 0.9999  | 8.34x
#   reject_k5_w_frobenius_rel      : obs 1.752e-03 (O2:K5_newt_rej)  | gate 5.0e-03 | 2.85x
#   reject_k5_row_scale_tol        : obs 3.481e-03 (O2:K5_newt_rej)  | gate 1.0e-02 | 2.87x
#   reject_k5_density_nrmse        : obs 5.740e-01 (O2:K5_newt_rej)  | gate 1.20    | 2.09x
#   free_init_ll_relative          : obs 3.786e-05 (O3:free_seed3)   | gate 1.0e-04 | 2.64x
#   free_init_worst_row_correlation: obs 0.9996351 (O3:free_seed2)   | gate 0.999   | 2.74x
#   free_init_w_frobenius_rel      : obs 4.821e-03 (O3:free_seed2)   | gate 2.0e-02 | 4.15x
#   free_init_density_nrmse        : obs 2.035e-01 (O3:free_seed2:b) | gate 0.50    | 2.46x
#   rejection_jaccard              : obs 1.000000  (all 6 reject)    | gate 0.99    | ceiling 1.0 (inf)
#   rejected_count_difference      : obs 0         (all 6 reject)    | gate 1       | discrete count (obs=0)
#   planted_outlier_recall         : obs 1.000000  (all 6 reject)    | gate 0.90    | ceiling 1.0 (inf)
#   multi_ll_relative              : obs 1.804e-06 (O2:M3_seed2)     | gate 1.0e-05 | 5.54x
#   multi_ll_traj_max_abs          : obs 1.128e-04 (O3:M2_seed0)     | gate 5.0e-04 | 4.43x
#   multi_worst_row_correlation    : obs 0.99999928 (O3:M3_seed2)    | gate 0.99999 | 13.82x
#   multi_w_frobenius_rel          : obs 5.642e-04 (O3:M3_seed2)     | gate 2.0e-03 | 3.54x
#   multi_row_scale_tol            : obs 1.878e-04 (O3:M3_seed2)     | gate 1.0e-03 | 5.32x
#   multi_c_max_abs                : obs 4.678e-17 (O3:M2_seed2)     | gate 1.0e-06 | 2.14e10x
#   model_weight_mean_absolute     : obs 7.216e-16 (O2:M3_seed0)     | gate 1.0e-04 | 1.39e11x
#   posterior_mean_absolute        : obs 5.551e-20 (O3:M3_seed2)     | gate 1.0e-04 | 1.80e15x
THRESHOLDS = {
    # Deterministic fix_init=True single-model gates (no-reject & K<=3 reject)
    "single_ll_relative": 1e-5,
    "single_ll_traj_max_abs": 5e-4,
    "single_worst_row_correlation": 0.99999,
    "single_w_frobenius_rel": 1e-3,
    "single_row_scale_tol": 1e-3,
    "single_c_max_abs": 1e-6,
    "density_nrmse": 1.5e-2,
    # Deterministic fix_init=True over-parameterized K>3 + outlier rejection gates
    "reject_k5_ll_relative": 5e-4,
    "reject_k5_ll_traj_max_abs": 0.1,
    "reject_k5_worst_row_correlation": 0.9999,
    "reject_k5_w_frobenius_rel": 5e-3,
    "reject_k5_row_scale_tol": 1e-2,
    "reject_k5_density_nrmse": 1.20,
    # Free-init (fix_init=False) converged-solution gates
    "free_init_ll_relative": 1e-4,
    "free_init_worst_row_correlation": 0.999,
    "free_init_w_frobenius_rel": 2e-2,
    "free_init_density_nrmse": 0.50,
    # Sample-rejection gates (non-vacuous: reference_rejected > 0 required)
    "rejection_jaccard": 0.99,
    "rejected_count_difference": 1,
    "planted_outlier_recall": 0.90,
    # Symmetric multi-model check gates (fix_init=True; see docs/backlog/parity.md:8)
    "multi_ll_relative": 1e-5,
    "multi_ll_traj_max_abs": 5e-4,
    "multi_worst_row_correlation": 0.99999,
    "multi_w_frobenius_rel": 2e-3,
    "multi_row_scale_tol": 1e-3,
    "multi_c_max_abs": 1e-6,
    "model_weight_mean_absolute": 1e-4,
    "posterior_mean_absolute": 1e-4,
}


DEFAULT_PARAMS = {
    "lrate": 0.01,
    "newtrate": 1.0,
    "newt_start": 50,
    "newt_ramp": 10,
    "rho0": 1.5,
    "pdftype": 0,
    "minrho": 1.0,
    "maxrho": 2.0,
    "rholrate": 0.05,
    "invsigmin": 1e-8,
    "invsigmax": 100.0,
    "max_decs": 3,
    "min_dll": 1e-9,
    "use_min_dll": False,
    "min_grad_norm": 1e-7,
    "use_grad_norm": False,
    "minlrate": 1e-8,
    "lratefact": 0.5,
    "rholratefact": 0.5,
    "fix_init": True,
    "doscaling": True,
    "sphere_type": "zca",
    "chunk_size": None,
    "dble_data": True,
    "rejsig": 3.0,
    "rejstart": 2,
    "rejint": 3,
    "numrej": 5,
    "threads": 1,
}


def load_cell(path: Path, task_index: int) -> dict:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if task_index < 1 or task_index > len(rows):
        raise IndexError(f"task index {task_index} outside 1..{len(rows)}")
    row = dict(rows[task_index - 1])
    for key in ("num_models", "num_mix", "do_newton", "do_reject", "seed", "max_iter"):
        row[key] = int(row[key])
    row["do_newton"] = bool(row["do_newton"])
    row["do_reject"] = bool(row["do_reject"])
    row["fixture_type"] = row.get("fixture_type") or "synthetic"
    row["fix_init"] = bool(int(row["fix_init"])) if "fix_init" in row and row["fix_init"] != "" else True
    row["shared_sphere"] = (
        bool(int(row["shared_sphere"]))
        if "shared_sphere" in row and row["shared_sphere"] != ""
        else True
    )
    row["pcakeep"] = int(row["pcakeep"]) if "pcakeep" in row and row["pcakeep"] != "" else 0
    row["device"] = (row.get("device") or "cpu").strip().lower()
    if not row.get("category"):
        if row["device"] == "gpu":
            row["category"] = "gpu"
        elif not row["fix_init"]:
            row["category"] = "free_init"
        elif row["num_models"] > 1:
            row["category"] = "symmetric_single_model_check"
        else:
            row["category"] = "single_model"
    return row


def _make_synthetic_fixture(cell: dict, n_channels: int = 6):
    rng = np.random.default_rng(int(cell["seed"]) + 20260716)
    n_samples = 12_000
    regimes = np.array_split(np.arange(n_samples), int(cell["num_models"]))
    data = np.empty((n_channels, n_samples), dtype=np.float64)
    for regime_index, indices in enumerate(regimes):
        base_sources = [
            rng.laplace(size=len(indices)),
            rng.standard_t(df=5, size=len(indices)),
            rng.normal(size=len(indices)),
            rng.logistic(size=len(indices)),
            rng.uniform(-np.sqrt(3), np.sqrt(3), size=len(indices)),
            rng.laplace(scale=0.6, size=len(indices)),
        ]
        if n_channels == 8:
            # Make top-4 subspace strongly separated in variance from bottom-4
            # so rectangular PCA (pcakeep=4 < 8) has a clean spectral gap.
            extra = [
                0.25 * rng.laplace(size=len(indices)),
                0.20 * rng.uniform(-np.sqrt(3), np.sqrt(3), size=len(indices)),
            ]
            sources = np.vstack(
                [
                    2.5 * base_sources[0],
                    2.2 * base_sources[1],
                    2.0 * base_sources[3],
                    1.8 * base_sources[4],
                    0.35 * base_sources[2],
                    0.30 * base_sources[5],
                    extra[0],
                    extra[1],
                ]
            )
            mixing = rng.normal(size=(n_channels, n_channels))
            mixing += (2.0 + 0.2 * regime_index) * np.eye(n_channels)
        else:
            sources = np.vstack(base_sources[:n_channels])
            mixing = rng.normal(size=(n_channels, n_channels))
            mixing += (1.5 + 0.2 * regime_index) * np.eye(n_channels)
        data[:, indices] = mixing @ sources
    data -= data.mean(axis=1, keepdims=True)
    if n_channels == 6:
        data /= data.std(axis=1, keepdims=True)
    else:
        data /= float(np.sqrt(np.mean(data ** 2)))
    outlier_indices = np.array([], dtype=int)
    if cell["do_reject"]:
        outlier_indices = np.linspace(200, n_samples - 201, 36, dtype=int)
        data[:, outlier_indices] += rng.normal(
            0.0, 35.0, size=(n_channels, len(outlier_indices))
        )
    return data, outlier_indices


def _make_real_eeg_fixture(dataset: str, subject_id: int):
    from amica_python.benchmark.runner import DATASET_LINE_FREQ, load_data, preprocess

    raw = load_data(dataset, int(subject_id), input_level="bids")
    raw.load_data()
    if abs(float(raw.info["sfreq"]) - 250.0) > 1e-6:
        raw.resample(250.0)
    preprocess(raw, line_freq=DATASET_LINE_FREQ.get(dataset, 60.0))
    data = np.asarray(raw.get_data(), dtype=np.float64)
    n_samples_cap = int(os.environ.get("AMICA_PARITY_EEG_SAMPLES", "30000"))
    if n_samples_cap > 0 and data.shape[1] > n_samples_cap:
        data = data[:, :n_samples_cap]
    # Scale by a single global RMS factor so channel covariance eigenvalues are
    # O(1) (matching Fortran's absolute mineig=1e-12 to jamica's relative mineig)
    # without altering relative channel variances or rank.
    rms = float(np.sqrt(np.mean(data ** 2)))
    if rms > 0.0:
        data = data / rms
    return np.ascontiguousarray(data, dtype=np.float64), np.array([], dtype=int)


def make_fixture(cell: dict):
    """Generate or load the deterministic parity fixture for ``cell``."""
    fixture_type = str(cell.get("fixture_type", "synthetic")).strip().lower()
    if fixture_type == "synthetic":
        return _make_synthetic_fixture(cell, n_channels=6)
    if fixture_type == "synthetic_8ch":
        return _make_synthetic_fixture(cell, n_channels=8)
    if fixture_type == "ds004505_sub01":
        return _make_real_eeg_fixture("ds004505", 1)
    if fixture_type == "ds004504_sub37":
        return _make_real_eeg_fixture("ds004504", 37)
    raise ValueError(f"Unknown fixture_type: {fixture_type!r}")


def align_python_iteration_params(params: dict, cell: dict) -> dict:
    """Return iteration controls aligned with Fortran's 1-based schedule.

    Both Fortran AMICA 1.7 and ``jamica._schedule`` (``step = iteration + 1``)
    evaluate ``newt_start`` and ``rejstart`` in 1-based iteration counts, so
    identical values are passed to both solvers without an off-by-1 shift.
    """
    aligned = dict(params)
    if cell.get("do_newton") and "newt_start" in aligned:
        aligned["newt_start"] = int(aligned["newt_start"])
    if cell.get("do_reject") and "rejstart" in aligned:
        aligned["rejstart"] = int(aligned["rejstart"])
    return aligned


def _sensor_models(result: dict) -> np.ndarray:
    models = as_model_array(result["W"])
    sphere = np.asarray(result["sphere"], dtype=np.float64)
    return np.stack([matrix @ sphere for matrix in models])


def _row_assignment(reference: np.ndarray, candidate: np.ndarray):
    return match_rows_cosine(reference, candidate)


def _density_metrics_and_alignment(
    reference: dict,
    candidate: dict,
    model_assignment: np.ndarray,
    sensor_alignments: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[dict, dict]:
    """Align density parameters using the shared sensor-space row assignment
    and compute pooled ``nRMSE/IQR``, ``max_abs_diff``, and Pearson ``r`` over
    all ``M * C * K`` terms (matching ``make_main_figures.py`` &
    ``make_tab_correctness.py``).
    """
    names = ("alpha", "mu", "beta", "rho")
    pooled_ref = {name: [] for name in names}
    pooled_cand = {name: [] for name in names}

    for ref_model, cand_model in enumerate(model_assignment):
        components, signs = sensor_alignments[ref_model]
        for ref_component, cand_component in enumerate(components):
            ref_vectors = {
                name: (
                    np.asarray(reference[name], dtype=np.float64)[ref_model, :, ref_component]
                    if np.asarray(reference[name]).ndim == 3
                    else np.asarray(reference[name], dtype=np.float64)[:, ref_component]
                )
                for name in names
            }
            cand_vectors = {
                name: (
                    np.asarray(candidate[name], dtype=np.float64)[cand_model, :, cand_component]
                    if np.asarray(candidate[name]).ndim == 3
                    else np.asarray(candidate[name], dtype=np.float64)[:, cand_component]
                )
                for name in names
            }
            cand_vectors["mu"] = cand_vectors["mu"] * float(signs[ref_component])
            scale = {
                name: max(float(np.ptp(ref_vectors[name])), 1e-6)
                for name in names
            }
            n_mix = len(ref_vectors["mu"])
            cost = np.zeros((n_mix, len(cand_vectors["mu"])), dtype=np.float64)
            for left in range(n_mix):
                for right in range(cost.shape[1]):
                    cost[left, right] = sum(
                        abs(ref_vectors[name][left] - cand_vectors[name][right])
                        / scale[name]
                        for name in names
                    )
            rows, columns = linear_sum_assignment(cost)
            for name in names:
                pooled_ref[name].extend(ref_vectors[name][rows].tolist())
                pooled_cand[name].extend(cand_vectors[name][columns].tolist())

    summary = {}
    alignment = {}
    for name in names:
        r_arr = np.asarray(pooled_ref[name], dtype=np.float64)
        c_arr = np.asarray(pooled_cand[name], dtype=np.float64)
        alignment[f"{name}_fortran"] = r_arr.tolist()
        alignment[f"{name}_python"] = c_arr.tolist()
        summary[f"{name}_nrmse"] = float(normalized_rmse(r_arr, c_arr))
        summary[f"{name}_max_abs_diff"] = float(np.max(np.abs(r_arr - c_arr))) if r_arr.size else 0.0
        if r_arr.size > 1 and np.std(r_arr) > 0.0 and np.std(c_arr) > 0.0:
            summary[f"{name}_pearson_r"] = float(np.corrcoef(r_arr, c_arr)[0, 1])
        else:
            summary[f"{name}_pearson_r"] = 1.0 if np.allclose(r_arr, c_arr) else 0.0
    return summary, alignment


def _preprocessing_metrics(reference: dict, candidate: dict) -> dict:
    ref_mean = np.asarray(reference["mean"], dtype=np.float64)
    cand_mean = np.asarray(candidate["mean"], dtype=np.float64)
    ref_s = np.asarray(reference["sphere"], dtype=np.float64)
    cand_s = np.asarray(candidate["sphere"], dtype=np.float64)
    # Compare row-space (PCA/ZCA subspace) via principal angles of orthonormal row bases
    q_ref, _ = np.linalg.qr(ref_s.T)
    q_cand, _ = np.linalg.qr(cand_s.T)
    singular_vals = np.clip(np.linalg.svd(q_ref.T @ q_cand, compute_uv=False), 0.0, 1.0)
    subspace_sin_max = float(np.sqrt(max(0.0, 1.0 - float(np.min(singular_vals)) ** 2)))
    return {
        "mean_max_abs_diff": float(np.max(np.abs(ref_mean - cand_mean))),
        "sphere_subspace_sin_max": subspace_sin_max,
    }


def compare(
    reference: dict,
    candidate: dict,
    cell: dict,
    planted_outliers=None,
    data: np.ndarray | None = None,
) -> dict:
    ref_sensor = _sensor_models(reference)
    cand_sensor = _sensor_models(candidate)
    model_assignment, model_scores = match_models(ref_sensor, cand_sensor)

    row_correlations = []
    sensor_alignments = []
    frob_num_sq = 0.0
    frob_den_sq = 0.0
    row_scales = []
    for ref_model, cand_model in enumerate(model_assignment):
        cols, signs, correlations = _row_assignment(
            ref_sensor[ref_model], cand_sensor[cand_model]
        )
        sensor_alignments.append((cols, signs))
        row_correlations.extend(correlations.tolist())
        ref_mat = ref_sensor[ref_model]
        cand_aligned = cand_sensor[cand_model][cols] * signs[:, None]
        frob_num_sq += float(np.sum((cand_aligned - ref_mat) ** 2))
        frob_den_sq += float(np.sum(ref_mat ** 2))
        ref_norms = np.linalg.norm(ref_mat, axis=1)
        cand_norms = np.linalg.norm(cand_aligned, axis=1)
        valid_norms = ref_norms > 0.0
        if np.any(valid_norms):
            row_scales.extend((cand_norms[valid_norms] / ref_norms[valid_norms]).tolist())

    w_frobenius_rel = float(np.sqrt(frob_num_sq) / max(np.sqrt(frob_den_sq), np.finfo(float).eps))

    ref_ll_hist = np.asarray(reference["ll_history"], dtype=np.float64)
    cand_ll_hist = np.asarray(candidate["ll_history"], dtype=np.float64)
    ref_n_iter = int(reference.get("n_iter", ref_ll_hist.size))
    cand_n_iter = int(candidate.get("n_iter", cand_ll_hist.size))
    expected_max_iter = int(cell.get("max_iter", max(ref_n_iter, cand_n_iter)))

    n_common = int(min(ref_ll_hist.size, cand_ll_hist.size))
    if n_common > 0:
        ll_delta_traj = np.abs(cand_ll_hist[:n_common] - ref_ll_hist[:n_common])
        ll_traj_max = float(np.max(ll_delta_traj))
        ll_traj_mean = float(np.mean(ll_delta_traj))
    else:
        ll_traj_max = float("nan")
        ll_traj_mean = float("nan")

    ref_ll = float(ref_ll_hist[-1])
    cand_ll = float(cand_ll_hist[-1])
    ll_abs = abs(ref_ll - cand_ll)
    ll_relative = ll_abs / max(abs(ref_ll), np.finfo(float).eps)

    ref_c = np.asarray(reference["c"], dtype=np.float64)
    cand_c = np.asarray(candidate["c"], dtype=np.float64)
    ref_c_2d = ref_c[None, :] if ref_c.ndim == 1 else ref_c
    cand_c_2d = (cand_c[None, :] if cand_c.ndim == 1 else cand_c)[model_assignment]
    c_max_abs = float(np.max(np.abs(ref_c_2d - cand_c_2d)))

    output = {
        "reference_n_iter": ref_n_iter,
        "candidate_n_iter": cand_n_iter,
        "expected_max_iter": expected_max_iter,
        "n_iter_match": bool(ref_n_iter == cand_n_iter == expected_max_iter),
        "reference_final_ll": ref_ll,
        "candidate_final_ll": cand_ll,
        "final_ll_absolute_difference": ll_abs,
        "final_ll_relative_difference": ll_relative,
        "ll_traj_max_abs_diff": ll_traj_max,
        "ll_traj_mean_abs_diff": ll_traj_mean,
        "model_assignment": model_assignment.tolist(),
        "model_assignment_correlations": model_scores.tolist(),
        "worst_matched_row_correlation": float(np.min(row_correlations)),
        "mean_matched_row_correlation": float(np.mean(row_correlations)),
        "W_aligned_frobenius_rel": w_frobenius_rel,
        "row_scale_min": float(np.min(row_scales)) if row_scales else float("nan"),
        "row_scale_max": float(np.max(row_scales)) if row_scales else float("nan"),
        "c_max_abs_diff": c_max_abs,
    }
    output.update(_preprocessing_metrics(reference, candidate))

    density_summary, density_alignment = _density_metrics_and_alignment(
        reference, candidate, model_assignment, sensor_alignments
    )
    output.update(density_summary)
    output["density_alignment"] = density_alignment

    if int(cell["num_models"]) > 1:
        ref_gm = np.asarray(reference["gm"], dtype=np.float64)
        cand_gm = np.asarray(candidate["gm"], dtype=np.float64)[model_assignment]
        output["model_weight_mean_absolute_difference"] = float(
            np.mean(np.abs(ref_gm - cand_gm))
        )
        # Evaluate posteriors at matching final iterates when data is supplied
        # (eliminates Fortran's 1-iteration pre-update LLt lag; R3-07).
        if data is not None:
            ref_post = compute_final_posteriors(data, reference)
            cand_post = compute_final_posteriors(data, candidate)[model_assignment]
            output["posterior_comparison_mode"] = "final_iterate_recomputed"
        else:
            ref_post = np.asarray(reference["model_posteriors"], dtype=np.float64)
            cand_post = np.asarray(candidate["model_posteriors"], dtype=np.float64)[model_assignment]
            output["posterior_comparison_mode"] = "solver_reported"
        valid = np.all(np.isfinite(ref_post), axis=0) & np.all(
            np.isfinite(cand_post), axis=0
        )
        output["posterior_mean_absolute_difference"] = float(
            np.mean(np.abs(ref_post[:, valid] - cand_post[:, valid]))
        )
        # Explicit R3-02 degeneracy diagnostics (effective model count & max
        # deviation from uniform 1/M).
        n_m = int(cell["num_models"])
        mean_gm = np.maximum(ref_gm, 1e-300)
        mean_gm = mean_gm / np.sum(mean_gm)
        output["effective_model_count"] = float(np.exp(-np.sum(mean_gm * np.log(mean_gm))))
        max_dev = float(np.max(np.abs(ref_post[:, valid] - (1.0 / n_m)))) if np.any(valid) else 0.0
        output["max_posterior_deviation_from_uniform"] = max_dev
        output["symmetry_collapsed"] = bool(max_dev < 1e-6)

    if cell["do_reject"]:
        output.update(
            rejection_metrics(
                reference["sample_mask"],
                candidate["sample_mask"],
                planted_outliers=planted_outliers,
            )
        )
    return output


def pass_fail(metrics: dict, cell: dict) -> dict[str, bool]:
    multi = int(cell["num_models"]) > 1
    free_init = not bool(cell.get("fix_init", True))
    if free_init:
        checks = {
            "n_iter": bool(metrics["n_iter_match"]),
            "final_ll": metrics["final_ll_relative_difference"]
            <= THRESHOLDS["free_init_ll_relative"],
            "unmixing": metrics["worst_matched_row_correlation"]
            >= THRESHOLDS["free_init_worst_row_correlation"],
            "w_frobenius": metrics["W_aligned_frobenius_rel"]
            <= THRESHOLDS["free_init_w_frobenius_rel"],
            "density": all(
                metrics[f"{name}_nrmse"] <= THRESHOLDS["free_init_density_nrmse"]
                for name in ("alpha", "mu", "beta", "rho")
            ),
        }
    else:
        reject_high_k = (not multi) and bool(cell.get("do_reject", False)) and int(cell.get("num_mix", 3)) > 3
        if multi:
            ll_rel_tol = THRESHOLDS["multi_ll_relative"]
            ll_traj_tol = THRESHOLDS["multi_ll_traj_max_abs"]
            r_tol = THRESHOLDS["multi_worst_row_correlation"]
            frob_tol = THRESHOLDS["multi_w_frobenius_rel"]
            scale_tol = THRESHOLDS["multi_row_scale_tol"]
            c_tol = THRESHOLDS["multi_c_max_abs"]
            dens_tol = THRESHOLDS["density_nrmse"]
        elif reject_high_k:
            ll_rel_tol = THRESHOLDS["reject_k5_ll_relative"]
            ll_traj_tol = THRESHOLDS["reject_k5_ll_traj_max_abs"]
            r_tol = THRESHOLDS["reject_k5_worst_row_correlation"]
            frob_tol = THRESHOLDS["reject_k5_w_frobenius_rel"]
            scale_tol = THRESHOLDS["reject_k5_row_scale_tol"]
            c_tol = THRESHOLDS["single_c_max_abs"]
            dens_tol = THRESHOLDS["reject_k5_density_nrmse"]
        else:
            ll_rel_tol = THRESHOLDS["single_ll_relative"]
            ll_traj_tol = THRESHOLDS["single_ll_traj_max_abs"]
            r_tol = THRESHOLDS["single_worst_row_correlation"]
            frob_tol = THRESHOLDS["single_w_frobenius_rel"]
            scale_tol = THRESHOLDS["single_row_scale_tol"]
            c_tol = THRESHOLDS["single_c_max_abs"]
            dens_tol = THRESHOLDS["density_nrmse"]
        checks = {
            "n_iter": bool(metrics["n_iter_match"]),
            "final_ll": metrics["final_ll_relative_difference"] <= ll_rel_tol,
            "ll_trajectory": metrics["ll_traj_max_abs_diff"] <= ll_traj_tol,
            "unmixing": metrics["worst_matched_row_correlation"] >= r_tol,
            "w_frobenius": metrics["W_aligned_frobenius_rel"] <= frob_tol,
            "row_scale": (
                abs(metrics["row_scale_min"] - 1.0) <= scale_tol
                and abs(metrics["row_scale_max"] - 1.0) <= scale_tol
            ),
            "center_c": metrics["c_max_abs_diff"] <= c_tol,
            "density": all(
                metrics[f"{name}_nrmse"] <= dens_tol
                for name in ("alpha", "mu", "beta", "rho")
            ),
        }
    if multi:
        checks.update(
            {
                "model_weights": metrics["model_weight_mean_absolute_difference"]
                <= THRESHOLDS["model_weight_mean_absolute"],
                "posteriors": metrics["posterior_mean_absolute_difference"]
                <= THRESHOLDS["posterior_mean_absolute"],
            }
        )
    if cell["do_reject"]:
        checks.update(
            {
                "rejection_nonempty": (
                    metrics["reference_rejected"] > 0 and metrics["candidate_rejected"] > 0
                ),
                "rejection_jaccard": metrics["rejection_jaccard"]
                >= THRESHOLDS["rejection_jaccard"],
                "rejection_count": metrics["rejected_count_difference"]
                <= THRESHOLDS["rejected_count_difference"],
            }
        )
        if "planted_outlier_recall" in metrics:
            checks["planted_outlier_recall"] = (
                metrics["planted_outlier_recall"] >= THRESHOLDS["planted_outlier_recall"]
            )
    return checks


def run(args):
    task_index = args.task_index or int(os.environ.get("SLURM_ARRAY_TASK_ID", "1"))
    cell = load_cell(args.manifest, task_index)
    data, planted_outliers = make_fixture(cell)
    dble_data = not bool(getattr(args, "float32_input", False))
    if dble_data:
        data = np.ascontiguousarray(data, dtype=np.float64)
        input_dtype_desc = "float64 (dble_data=1)"
    else:
        data = np.ascontiguousarray(np.asarray(data, dtype=np.float32), dtype=np.float64)
        input_dtype_desc = "float32 values up-cast to float64 (dble_data=0)"
    data_sha256 = hashlib.sha256(data.tobytes()).hexdigest()

    pcakeep = int(cell["pcakeep"]) if int(cell.get("pcakeep", 0)) > 0 else int(data.shape[0])
    params = {
        **DEFAULT_PARAMS,
        **cell,
        "pcakeep": pcakeep,
        "dble_data": dble_data,
    }
    fortran = FortranAdapter(args.fortran_binary)
    if not fortran.available:
        raise FileNotFoundError(f"Fortran binary unavailable: {fortran._binary}")
    fortran_result = fortran.run(data, params, cell["max_iter"])

    python_params = align_python_iteration_params(params, cell)
    shared_sphere = fortran_result["sphere"] if cell["shared_sphere"] else None
    shared_mean = fortran_result["mean"] if cell["shared_sphere"] else None
    python_result = AmicaPythonAdapter().run(
        data,
        python_params,
        cell["max_iter"],
        shared_sphere=shared_sphere,
        shared_mean=shared_mean,
    )
    metrics = compare(
        fortran_result,
        python_result,
        cell,
        planted_outliers=planted_outliers,
        data=data,
    )
    checks = pass_fail(metrics, cell)
    payload = {
        "schema_version": 2,
        "cell": cell,
        "fixture": {
            "fixture_type": cell["fixture_type"],
            "n_channels": int(data.shape[0]),
            "n_samples": int(data.shape[1]),
            "pcakeep": pcakeep,
            "max_iter": int(cell["max_iter"]),
            "data_sha256": data_sha256,
            "planted_outlier_indices": planted_outliers.tolist(),
            "input_dtype_seen_by_both_solvers": input_dtype_desc,
            "fixed_initialisation": bool(cell["fix_init"]),
            "shared_fortran_mean_and_sphere": bool(cell["shared_sphere"]),
            "fortran_rejstart": int(params["rejstart"]),
            "python_effective_rejstart": int(python_params["rejstart"]),
            "fortran_newt_start": int(params["newt_start"]),
            "python_effective_newt_start": int(python_params["newt_start"]),
        },
        "timing": {
            "fortran_elapsed_s": float(fortran_result["elapsed"]),
            "fortran_ms_per_iter": float(fortran_result["ms_per_iter"]),
            "python_elapsed_s": float(python_result["elapsed"]),
            "python_ms_per_iter": float(python_result["ms_per_iter"]),
        },
        "fortran_bin": fortran_result["fortran_bin"],
        "fortran_sha256": fortran_result["fortran_sha256"],
        "thresholds": THRESHOLDS,
        "metrics": metrics,
        "checks": checks,
        "passed": bool(all(checks.values())),
        "jamica_provenance": python_result.get("provenance"),
        "provenance": collect_provenance(
            command=sys.argv,
            repositories=[Path(__file__).resolve().parents[2]],
        ),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / f"{cell['cell_id']}.json"
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "cell_id": cell["cell_id"],
                "output": str(output),
                "passed": payload["passed"],
                "fortran_ms_per_iter": payload["timing"]["fortran_ms_per_iter"],
                "python_ms_per_iter": payload["timing"]["python_ms_per_iter"],
            }
        )
    )
    return payload


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--task-index", type=int)
    parser.add_argument("--fortran-binary", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--float32-input",
        action="store_true",
        help="Use legacy float32 .fdt input (dble_data=0) instead of float64 (dble_data=1).",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    run(parse_args())
