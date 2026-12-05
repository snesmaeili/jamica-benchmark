"""Regression & unit tests for PR E (Review 4 real-EEG quality + shared benchmark code).

Covers:
  - R4-02 / R4-04: validate_chunking_mne Frobenius error, subprocess RSS, platform scaling, provenance
  - R4-05 / D11:   unified PMI in bits (metrics.py + runner.py), no +-5 SD clip, Miller-Madow zero-MI Gaussian bias
  - R4-06 / R4-21: matched CPU cores across real-EEG CPU scripts + 8-subject stratified CPU array (D10)
  - R4-07:         ICLabel on CAR copy without silencing warnings; valid 3D-positioned EEG channel selection (ds004621)
  - R4-08:         bad-channel picks in complete_mir_from_ica, dipolarity.fit_ic_dipoles, runner.py; CAR cov; failed-fit ND% denominator
  - R4-09:         no duplicate ICLabel call or scalar overwrite in runner.run_benchmark
  - R4-10:         compute_pairwise_mi passes max_samples=None and records exact sample/bin counts
  - R4-12:         no tracemalloc during timed AMICA runs; identical peak_rss_gb in comparators.py
  - R4-13:         aggregate.py cumulative elapsed_s, dataset-level paper_grade, full class_probs, hardware, total_runtime_s
  - R4-17 / R1-19: pins.toml comparator/ICLabel pins, provenance cpu_model/slurm/sha256, 3-digit ds004504 BIDS IDs, actual montage
  - R4-19:         fir_env.sh no personal path fallback, strict shell mode, comparators --bids-root env mapping
  - R4-20:         submit_seed_robustness.sh defaults AMICA_COMPUTE_DIPOLES=0
  - R4-22 / R5-09: analytical Gaussian complete_mir & entropy_histogram scale invariance
  - R2-06:         comparators.py Infomax true actual_n_iter from MNE logger
  - R3-04 / R3-12: run_fortran_parity.py use_grad_norm/chunk_size & parity sbatch fir conventions
  - R5-07 / R5-08: stationarity.py debounce consistency & classify_trial_type/mi_argmax_vs_label edge cases
"""
from __future__ import annotations

import importlib.util
import json
import re
import sys
import tracemalloc
import types
import warnings
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# R4-05 / D11: PMI in bits, unified metrics.py/runner.py, Miller-Madow bias
# ---------------------------------------------------------------------------

def test_r4_05_pmi_independent_gaussians_miller_madow_near_zero():
    """D11 / R4-05: Independent Gaussians (N=20,000, n=10, B=32 quantile bins) must give
    Miller-Madow-corrected PMI near 0 bits.

    Tolerance derivation:
      Under H0 (independence) with B=32 equal-frequency bins per axis,
      2*N*I_MLE_nats ~ chi2_df with df = (B-1)^2 = 961 (Miller 1955; Paninski 2003).
      Expected count per cell is N/B^2 = 20000/1024 = 19.53 >> 1 (well-sampled regime).
      Single-pair SD of I_MM_bits is sqrt(2*df) / (2*N*ln 2) = 31 / (sqrt(2)*20000*ln 2)
      = 0.001581 bits. Across P = 10*9/2 = 45 pairs, SE_mean = 0.001581 / sqrt(45)
      = 0.000236 bits. A tolerance of |mean PMI| < 0.002 bits is ~8.5 sigma above SE_mean
      and >10x tighter than the legacy unadjusted bias (0.018-0.137 bits).
    """
    from amica_python.benchmark.metrics import mean_pairwise_mi, pairwise_mi_matrix

    rng = np.random.default_rng(123)
    X = rng.standard_normal((10, 20_000))
    pmi_mat = pairwise_mi_matrix(X)
    assert pmi_mat.shape == (10, 10)
    assert np.allclose(np.diag(pmi_mat), 0.0)
    assert np.allclose(pmi_mat, pmi_mat.T)
    mean_bits = mean_pairwise_mi(X)
    assert abs(mean_bits) < 0.002, f"Independent Gaussian mean PMI too biased: {mean_bits:.6f} bits"


def test_r4_05_pmi_bits_units_and_no_5sd_clipping_artifact():
    """D11 / R4-05: PMI is in bits (matching -0.5*log2(1-rho^2)) and has no +-5 SD clipping artifact."""
    from amica_python.benchmark.metrics import mean_pairwise_mi, remnant_pmi
    from amica_python.benchmark import runner

    rng = np.random.default_rng(7)
    n_t = 20_000
    rho = 0.8
    true_mi_bits = -0.5 * np.log2(1.0 - rho ** 2)  # 0.736966 bits (nats would be 0.5108)
    z1 = rng.standard_normal(n_t)
    z2 = rho * z1 + np.sqrt(1.0 - rho ** 2) * rng.standard_normal(n_t)
    est_bits = mean_pairwise_mi(np.vstack([z1, z2]), max_samples=None)
    assert abs(est_bits - true_mi_bits) < 0.03, (
        f"Expected ~{true_mi_bits:.4f} bits (not nats {true_mi_bits * np.log(2):.4f}), got {est_bits:.4f}"
    )

    # Heavy-tailed independent Laplace + injected >12 SD outliers must remain near 0 bits
    L = rng.laplace(size=(8, n_t))
    L[:, :20] *= 15.0  # extreme outliers far beyond +-5 SD
    heavy_mean = mean_pairwise_mi(L, max_samples=None)
    assert abs(heavy_mean) < 0.0025, f"Heavy-tailed independent PMI inflated by clipping: {heavy_mean:.6f}"

    # runner.compute_v3_artifacts must use the SAME metrics.py estimator in bits!
    info = mne.create_info(["EEG0", "EEG1"], 250.0, "eeg")
    raw = mne.io.RawArray(np.vstack([z1, z2]) * 1e-5, info, verbose="ERROR")
    S_indep = rng.standard_normal((2, n_t))

    class _MockICA:
        n_components_ = 2
        n_iter_ = 5
        ch_names = ["EEG0", "EEG1"]
        pca_components_ = np.eye(2)
        unmixing_matrix_ = np.eye(2)
        pre_whitener_ = np.ones((2, 1))
        pca_mean_ = np.zeros(2)

        def get_sources(self, r):
            return mne.io.RawArray(S_indep, mne.create_info(["IC0", "IC1"], 250.0, "misc"), verbose="ERROR")

        def get_components(self):
            return np.eye(2)

        def apply(self, r, verbose=False):
            return r

    art = runner.compute_v3_artifacts(_MockICA(), raw)
    pmi = art["pmi"]
    assert pmi.get("units") == "bits"
    assert pmi.get("bias_correction") == "miller_madow"
    assert pmi.get("clip_sd") is None
    assert abs(pmi["scalp_PMI_mean"] - est_bits) < 1e-9, (
        f"runner PMI ({pmi['scalp_PMI_mean']}) diverges from metrics.py ({est_bits})"
    )
    direct = remnant_pmi(np.vstack([z1, z2]), S_indep, max_samples=20_000)
    assert abs(pmi["scalp_PMI_mean"] - direct["pmi_input_mean_bits"]) < 1e-9
    assert abs(pmi["source_PMI_mean"] - direct["pmi_source_mean_bits"]) < 1e-9


# ---------------------------------------------------------------------------
# R4-22 & R5-09: Analytical Gaussian complete_mir & entropy_histogram invariance
# ---------------------------------------------------------------------------

def test_r4_22_complete_mir_analytical_gaussian_and_scale_invariance():
    """R4-22 / R5-09 / D11: complete_mir matches -0.5*log2(det R), entropy_histogram uses
    unclipped Miller-Madow bits and is scale-invariant."""
    from amica_python.benchmark.metrics import complete_mir, entropy_histogram

    rng = np.random.default_rng(2026)
    x = rng.standard_normal(40_000) * 3.5 + 1.2
    h1 = entropy_histogram(x, n_bins=100)
    h2 = entropy_histogram(7.25 * x, n_bins=100)
    assert np.isclose(h2 - h1, np.log2(7.25), atol=1e-12)

    # D11: Miller-Madow bias correction is strictly positive (K_nz - 1) / (2 * N * ln 2)
    h_mle = entropy_histogram(x, n_bins=100, bias_correction="none")
    assert h1 > h_mle
    lo, hi = float(x.min()), float(x.max())
    counts, _ = np.histogram(x, bins=np.linspace(lo, hi, 101))
    k_nz = int(np.count_nonzero(counts))
    expected_mm = (k_nz - 1) / (2.0 * x.size * np.log(2.0))
    assert np.isclose(h1 - h_mle, expected_mm, rtol=0, atol=1e-14)

    # D11: No +-5 SD clipping (clip_sd arg ignored; heavy tails change unclipped range)
    assert np.isclose(entropy_histogram(x, n_bins=100, clip_sd=5.0), h1, rtol=0, atol=1e-15)

    A = np.array([[1.0, 0.7, 0.2], [0.4, 1.0, -0.5], [-0.3, 0.6, 1.0]])
    W = np.linalg.inv(A)
    S = rng.standard_normal((3, 50_000))
    X = A @ S
    cov_X = A @ A.T
    d = np.sqrt(np.diag(cov_X))
    R = cov_X / np.outer(d, d)
    true_mir = -0.5 * np.log2(np.linalg.det(R))

    res = complete_mir(X, W @ X, W, sfreq_hz=250.0, n_bins=100, max_samples=None)
    assert abs(res.bits_per_sample - true_mir) < 0.015, (
        f"Analytical MIR={true_mir:.5f} bits, estimated={res.bits_per_sample:.5f} bits"
    )
    assert np.isclose(res.kbits_per_sec, res.bits_per_sample * 250.0 / 1000.0)


def test_d11_heldout_and_benchmark_complete_mir_exact_match():
    """D11: scripts/heldout/core.py::complete_mir_from_fitted_ica and
    amica_python/benchmark/metrics.py::complete_mir_from_ica produce the exact same MIR."""
    from amica_python.benchmark.metrics import complete_mir_from_ica
    from scripts.heldout.core import complete_mir_from_fitted_ica

    rng = np.random.default_rng(42)
    n_ch, n_comp, n_t = 8, 5, 6_000
    A = rng.standard_normal((n_ch, n_comp))
    S = rng.laplace(size=(n_comp, n_t))
    X = (A @ S + 0.05 * rng.standard_normal((n_ch, n_t))) * 1e-5
    info = mne.create_info([f"EEG{i:02d}" for i in range(n_ch)], 250.0, "eeg")
    raw = mne.io.RawArray(X, info, verbose="ERROR")

    ica = mne.preprocessing.ICA(n_components=n_comp, method="fastica", random_state=0, max_iter=300, verbose="ERROR")
    ica.fit(raw, verbose="ERROR")

    # Compare on the exact same all-sample indices (no subsampling divergence)
    bench_mir = complete_mir_from_ica(raw, ica, n_bins=100, max_samples=None)
    heldout_mir = complete_mir_from_fitted_ica(
        raw, ica, indices=np.arange(n_t, dtype=np.int64), n_bins=100
    )

    assert np.isclose(bench_mir.bits_per_sample, heldout_mir["bits_per_sample"], rtol=0, atol=1e-12), (
        f"MIR mismatch: benchmark={bench_mir.bits_per_sample} vs heldout={heldout_mir['bits_per_sample']}"
    )
    assert np.isclose(bench_mir.kbits_per_sec, heldout_mir["kbits_per_sec"], rtol=0, atol=1e-12)
    assert np.isclose(bench_mir.h_input_bits, heldout_mir["h_input_bits"], rtol=0, atol=1e-12)
    assert np.isclose(bench_mir.h_sources_bits, heldout_mir["h_sources_bits"], rtol=0, atol=1e-12)
    assert np.isclose(bench_mir.log2_abs_det_W, heldout_mir["log2_abs_det_w"], rtol=0, atol=1e-12)


# ---------------------------------------------------------------------------
# R4-08: Bad-channel picks in metrics.py, runner.py, dipolarity.py + ND% denom
# ---------------------------------------------------------------------------

def test_r4_08_complete_mir_and_runner_with_bad_channels():
    """R4-08: complete_mir_from_ica, entropy_separation_proxy, reconstruction_error must pick ica.ch_names."""
    from amica_python.benchmark.metrics import complete_mir_from_ica
    from amica_python.benchmark import runner

    rng = np.random.default_rng(11)
    n_ch, n_t = 10, 3000
    ch_names = [f"EEG{i:02d}" for i in range(n_ch)]
    good_names = ch_names[1:]
    X = rng.standard_normal((n_ch, n_t)) * 1e-5
    info = mne.create_info(ch_names, 250.0, "eeg")
    info["bads"] = ["EEG00"]
    raw_clean = mne.io.RawArray(X.copy(), info.copy(), verbose="ERROR")

    X_corrupt = X.copy()
    X_corrupt[0] *= 1e4  # corrupt excluded bad channel heavily
    raw_corrupt = mne.io.RawArray(X_corrupt, info.copy(), verbose="ERROR")

    ica = mne.preprocessing.ICA(n_components=5, method="fastica", random_state=0, max_iter=200, verbose="ERROR")
    ica.fit(raw_clean, verbose="ERROR")
    assert ica.ch_names == good_names

    mir_a = complete_mir_from_ica(raw_clean, ica)
    mir_b = complete_mir_from_ica(raw_corrupt, ica)
    assert np.isfinite(mir_a.bits_per_sample)
    assert np.isclose(mir_a.bits_per_sample, mir_b.bits_per_sample, rtol=1e-12, atol=1e-12)

    art_a = runner.compute_v3_artifacts(ica, raw_clean)
    art_b = runner.compute_v3_artifacts(ica, raw_corrupt)
    assert np.isclose(art_a["reconstruction_error"], art_b["reconstruction_error"], rtol=1e-12, atol=1e-12)
    assert np.isclose(
        art_a["entropy_separation_proxy"]["value"],
        art_b["entropy_separation_proxy"]["value"],
        rtol=1e-12,
        atol=1e-12,
    )


def test_r4_08_dipolarity_bad_channel_car_cov_and_failed_fit_denominator(monkeypatch):
    """R4-08: fit_ic_dipoles picks ica.ch_names, uses CAR cov, and summarize_near_dipolar counts failed fits."""
    from amica_python.benchmark import dipolarity

    montage = mne.channels.make_standard_montage("standard_1020")
    ch_names = montage.ch_names[:16]
    rng = np.random.default_rng(5)
    info = mne.create_info(ch_names, 250.0, "eeg")
    info.set_montage(montage)
    info["bads"] = [ch_names[-1]]  # 16th channel bad -> ICA sees 15 channels
    raw = mne.io.RawArray(rng.standard_normal((16, 2000)) * 1e-5, info, verbose="ERROR")
    ica = mne.preprocessing.ICA(n_components=2, method="fastica", random_state=0, max_iter=200, verbose="ERROR")
    ica.fit(raw, verbose="ERROR")
    assert len(ica.ch_names) == 15

    captured_covs = []
    orig_fit_dipole = mne.fit_dipole

    def spy_fit_dipole(evoked, cov, bem, trans=None, **kwargs):
        captured_covs.append(cov)
        return orig_fit_dipole(evoked, cov=cov, bem=bem, trans=trans, **kwargs)

    monkeypatch.setattr(mne, "fit_dipole", spy_fit_dipole)

    rv_df = dipolarity.fit_ic_dipoles(ica, info=raw.info)
    assert len(rv_df) == 2
    assert rv_df["ok"].all(), f"Dipole fit failed with bad channel: {rv_df['error'].tolist()}"
    assert captured_covs, "mne.fit_dipole was not called"
    # Verify cov has CAR projector matching evoked
    proj_descs = [p.get("desc", "").lower() for p in captured_covs[0]["projs"]]
    assert any("average eeg reference" in d for d in proj_descs), f"Missing CAR proj on cov: {proj_descs}"

    # Failed fits MUST count in denominator (as non-dipolar), NOT be dropped!
    fake_rv = pd.DataFrame([
        {"component": 0, "residual_variance_percent": 3.0, "ok": True},
        {"component": 1, "residual_variance_percent": None, "ok": False},
        {"component": 2, "residual_variance_percent": None, "ok": False},
        {"component": 3, "residual_variance_percent": None, "ok": False},
    ])
    summ = dipolarity.summarize_near_dipolar(fake_rv, thresholds=(5.0, 10.0))
    assert summ["n_components"] == 4
    assert summ["n_ok"] == 1
    assert summ["n_failed"] == 3
    assert np.isclose(summ["nd_5_percent"], 25.0), f"Expected 25.0%, got {summ['nd_5_percent']}"
    assert np.isclose(summ["nd_10_percent"], 25.0), f"Expected 25.0%, got {summ['nd_10_percent']}"


# ---------------------------------------------------------------------------
# R4-07 & R4-09: ICLabel CAR copy without silencing warnings, no duplicate call, ds004621 picks
# ---------------------------------------------------------------------------

def test_r4_07_iclabel_runs_on_car_copy_without_silencing_warnings_and_ds004621_picks(monkeypatch):
    """R4-07: ICLabel receives a CAR copy without mutating raw or silencing RuntimeWarning;
    select_eeg_channels_with_positions prunes non-EEG and missing-position channels."""
    from amica_python.benchmark import runner

    rng = np.random.default_rng(19)
    ch_names = ["Fp1", "Fp2", "Cz", "Oz"]
    X = rng.standard_normal((4, 2000)) * 1e-5 + 5e-5  # non-zero mean across channels (non-CAR!)
    info = mne.create_info(ch_names, 250.0, "eeg")
    raw = mne.io.RawArray(X.copy(), info, verbose="ERROR")
    raw_orig_data = raw.get_data().copy()

    ica = mne.preprocessing.ICA(n_components=3, method="fastica", random_state=0, max_iter=200, verbose="ERROR")
    ica.fit(raw, verbose="ERROR")

    seen = {}

    def fake_iclabel_label_components(inst, ica_obj, inplace=False, backend=None):
        seen["mean_across_ch"] = float(np.max(np.abs(inst.get_data().mean(axis=0))))
        seen["custom_ref_applied"] = inst.info.get("custom_ref_applied")
        warnings.warn("ICLabel sentinel warning", RuntimeWarning)
        # 3 components x 7 classes
        return np.array([
            [0.80, 0.05, 0.05, 0.02, 0.02, 0.03, 0.03],
            [0.10, 0.70, 0.05, 0.05, 0.03, 0.04, 0.03],
            [0.60, 0.10, 0.15, 0.05, 0.03, 0.04, 0.03],
        ])

    fake_iclabel_mod = types.ModuleType("mne_icalabel.iclabel")
    fake_iclabel_mod.iclabel_label_components = fake_iclabel_label_components
    fake_pkg = types.ModuleType("mne_icalabel")
    fake_pkg.iclabel = fake_iclabel_mod
    monkeypatch.setitem(sys.modules, "mne_icalabel", fake_pkg)
    monkeypatch.setitem(sys.modules, "mne_icalabel.iclabel", fake_iclabel_mod)
    monkeypatch.setenv("AMICA_COMPUTE_DIPOLES", "0")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        art = runner.compute_v3_artifacts(ica, raw)

    assert seen["mean_across_ch"] < 1e-12, f"Raw passed to ICLabel was not CAR! max|mean|={seen['mean_across_ch']}"
    assert np.allclose(raw.get_data(), raw_orig_data), "Original raw was mutated in place!"
    assert any("ICLabel sentinel warning" in str(w.message) for w in caught), (
        "ICLabel RuntimeWarning was silenced instead of surfaced!"
    )
    icl = art["iclabel"]
    assert icl["brain"] == 2
    assert icl["muscle"] == 1
    assert "class_probs" in icl
    assert np.allclose(icl["class_probs"]["brain"], [0.80, 0.10, 0.60])
    assert np.isclose(icl["class_mean_probs"]["brain"], np.mean([0.80, 0.10, 0.60]))

    # ds004621 valid 3D-positioned EEG selection helper
    montage = mne.channels.make_standard_montage("standard_1005")
    mix_names = ["Fp1", "Cz", "UNKNOWN_EEG", "MISC01"]
    mix_types = ["eeg", "eeg", "eeg", "misc"]
    mix_info = mne.create_info(mix_names, 250.0, mix_types)
    mix_raw = mne.io.RawArray(rng.standard_normal((4, 500)) * 1e-5, mix_info, verbose="ERROR")
    mix_raw.set_montage(montage, match_case=False, on_missing="warn")
    sel_meta = runner.select_eeg_channels_with_positions(mix_raw)
    assert mix_raw.ch_names == ["Fp1", "Cz"]
    assert sel_meta["dropped_non_eeg_channels"] == ["MISC01"]
    assert sel_meta["dropped_missing_position_channels"] == ["UNKNOWN_EEG"]


def test_r4_09_run_benchmark_no_duplicate_iclabel_or_tracemalloc(monkeypatch):
    """R4-09 & R4-12: run_benchmark calls ICLabel at most once and never runs tracemalloc during fit."""
    from amica_python.benchmark import runner

    rng = np.random.default_rng(3)
    info = mne.create_info(["Fp1", "Fp2", "Cz", "Oz"], 250.0, "eeg")
    raw = mne.io.RawArray(rng.standard_normal((4, 1000)) * 1e-5, info, verbose="ERROR")

    # R4-12: tracemalloc must NOT be active inside _measure_peak_memory
    was_tracing = []

    def probe_fn():
        was_tracing.append(tracemalloc.is_tracing())
        return "ok"

    mem = runner._measure_peak_memory("numpy", "cpu", probe_fn)
    assert was_tracing == [False], "tracemalloc was running during timed fit!"
    assert mem["peak_rss_gb"] is not None and mem["peak_rss_gb"] > 0

    # R4-09: run_benchmark with include_artifacts=True invokes ICLabel exactly once
    call_count = {"n": 0}

    def fake_iclabel_label_components(inst, ica_obj, inplace=False, backend=None):
        call_count["n"] += 1
        return np.array([
            [0.9, 0.02, 0.02, 0.02, 0.02, 0.01, 0.01],
            [0.2, 0.70, 0.02, 0.02, 0.02, 0.02, 0.02],
            [0.5, 0.10, 0.30, 0.02, 0.02, 0.03, 0.03],
        ])

    fake_iclabel_mod = types.ModuleType("mne_icalabel.iclabel")
    fake_iclabel_mod.iclabel_label_components = fake_iclabel_label_components
    fake_pkg = types.ModuleType("mne_icalabel")
    fake_pkg.iclabel = fake_iclabel_mod
    monkeypatch.setitem(sys.modules, "mne_icalabel", fake_pkg)
    monkeypatch.setitem(sys.modules, "mne_icalabel.iclabel", fake_iclabel_mod)
    monkeypatch.setenv("AMICA_COMPUTE_DIPOLES", "0")

    ica_fit = mne.preprocessing.ICA(n_components=3, method="fastica", random_state=0, max_iter=200, verbose="ERROR")
    ica_fit.fit(raw, verbose="ERROR")
    ica_fit.amica_result_ = types.SimpleNamespace(
        converged=False,
        log_likelihood=[-1.5, -1.2],
        iteration_times=[0.3, 0.1],
        elapsed_times=[0.3, 0.4],
        alpha_=np.ones((3, 3)) / 3.0,
        mu_=np.zeros((3, 3)),
        rho_=np.full((3, 3), 1.5),
        sbeta_=np.ones((3, 3)),
    )

    import jamica
    monkeypatch.setattr(jamica, "fit_ica", lambda *a, **kw: ica_fit)
    from amica_python.benchmark import provenance
    monkeypatch.setattr(provenance, "configure_and_verify_backend", lambda b, d: ("cpu", "cpu"))
    monkeypatch.setattr(provenance, "full_run_provenance", lambda **kw: {"actual_backend": "cpu", "device": "cpu"})

    metrics = runner.run_benchmark(raw, backend="jax", device="cpu", n_iter=2, n_components=3, include_artifacts=True)
    assert call_count["n"] == 1, f"ICLabel called {call_count['n']} times (expected 1)!"
    assert "iclabel_brain_mean_prob" not in metrics or np.isclose(
        metrics["iclabel_brain_mean_prob"], np.mean([0.9, 0.2, 0.5])
    )
    assert metrics["total_runtime_s"] >= metrics["runtime_s"]


# ---------------------------------------------------------------------------
# R4-10: compute_pairwise_mi.py no double subsampling
# ---------------------------------------------------------------------------

def test_r4_10_compute_pairwise_mi_no_double_subsampling(monkeypatch, tmp_path):
    """R4-10: compute_pairwise_mi passes max_samples=None and records exact n_samples & n_bins."""
    mod = _load_module("compute_pairwise_mi", REPO / "benchmark" / "cc_benchmark" / "compute_pairwise_mi.py")

    seen_calls = []

    def spy_pmi(X, **kwargs):
        seen_calls.append((X.shape, kwargs))
        return np.zeros((X.shape[0], X.shape[0]))

    monkeypatch.setattr(mod, "pairwise_mi_matrix", spy_pmi)

    rng = np.random.default_rng(0)
    X = rng.standard_normal((4, 25_000))
    Y = rng.standard_normal((3, 25_000))
    out_npz = tmp_path / "pmi.npz"
    mod.compute_and_save_pairwise_mi(X, Y, out_npz, dataset="ds004505", subject=1, max_samples=25_000, n_bins=32)

    assert len(seen_calls) == 2
    for shape, kwargs in seen_calls:
        assert shape[1] == 25_000
        assert kwargs.get("max_samples") is None, f"Double subsampling! kwargs={kwargs}"
        assert kwargs.get("n_bins") == 32

    saved = np.load(out_npz)
    assert int(saved["n_samples"]) == 25_000
    assert int(saved["n_bins"]) == 32


# ---------------------------------------------------------------------------
# R2-06, R4-12, R4-17, R4-19: comparators.py
# ---------------------------------------------------------------------------

def test_r2_06_and_r4_12_comparators_infomax_true_n_iter_and_peak_rss():
    """R2-06 & R4-12: Infomax early convergence reports true actual_n_iter < max_iter,
    converged_before_cap=True, and comparators record peak_rss_gb + full library_versions."""
    from amica_python.benchmark import comparators, runner

    rng = np.random.default_rng(0)
    S = rng.laplace(size=(4, 4000))
    A = rng.standard_normal((4, 4))
    X = (A @ S) * 1e-5
    info = mne.create_info([f"EEG{i}" for i in range(4)], 250.0, "eeg")
    raw = mne.io.RawArray(X, info, verbose="ERROR")

    ica, elapsed, fp = comparators.fit_mne_ica(
        raw, "infomax", n_components=4, random_state=0, max_iter=500, w_change=1e-4
    )
    assert ica.n_iter_ < 500, f"MNE infomax returned cap {ica.n_iter_} instead of true actual_n_iter!"

    metrics = comparators.build_metrics(
        runner, raw, ica, "infomax", elapsed, 4,
        max_iter=500, w_change=1e-4, fit_params=fp, random_state=0,
    )
    assert metrics["actual_n_iter"] < 500
    assert metrics["converged_before_cap"] is True
    assert metrics["peak_rss_gb"] is not None and metrics["peak_rss_gb"] > 0
    assert metrics["peak_memory_gb"] == metrics["peak_rss_gb"]
    assert metrics["total_runtime_s"] >= metrics["runtime_s"]
    assert "mne" in metrics["library_versions"]


def test_r4_19_comparators_bids_root_env_mapping(monkeypatch):
    """R4-19: comparators maps --bids-root to dataset-specific BIDS_ROOT_* env var."""
    from amica_python.benchmark import comparators

    assert comparators.DATASET_BIDS_ENV["ds004505"] == "BIDS_ROOT_DS4505"
    assert comparators.DATASET_BIDS_ENV["ds004504"] == "BIDS_ROOT_DS4504"
    assert comparators.DATASET_BIDS_ENV["ds004621"] == "BIDS_ROOT_DS4621"

    monkeypatch.delenv("BIDS_ROOT_DS4504", raising=False)
    monkeypatch.delenv("BIDS_ROOT_DS4505", raising=False)
    comparators._apply_bids_root_env("ds004504", "/tmp/my_ds004504")
    assert Path(str(comparators.os.environ.get("BIDS_ROOT_DS4504"))) == Path("/tmp/my_ds004504")
    assert "BIDS_ROOT_DS4505" not in comparators.os.environ


# ---------------------------------------------------------------------------
# R4-13: aggregate.py fixes
# ---------------------------------------------------------------------------

def test_r4_13_aggregate_cumulative_elapsed_paper_grade_class_probs_hardware_total_runtime(tmp_path):
    """R4-13: cumulative elapsed_s, dataset-level paper_grade, full class_probs, hardware, total_runtime_s."""
    from amica_python.benchmark import aggregate

    def _make_doc(subject, hw_device, cpu_model):
        return {
            "_schema_version": "3.0",
            "_run": {
                "timestamp": "2026-12-04T00:00:00Z",
                "hostname": "fc10411",
                "cpu_model": cpu_model,
                "provenance": {
                    "jamica_version": "0.3.0",
                    "jamica_commit": "a" * 40,
                    "device": hw_device,
                    "cpu_model": cpu_model,
                    "packages": {"jamica": {"version": "0.3.0", "commit": "a" * 40}},
                },
            },
            "_data": {
                "dataset": "ds004505",
                "subject": subject,
                "n_samples": 1_000_000,
                "analysis_sfreq": 250.0,
                "kappa_channels": 69.4,
                "kappa_effective": 244.1,
            },
            "amica": {
                "method": "amica",
                "backend": "jax",
                "device": "gpu",
                "runtime_device": hw_device,
                "runtime_s": 120.0,
                "total_runtime_s": 185.0,
                "n_iter": 3,
                "max_iter": 3000,
                "n_components": 2,
                "random_state": 42,
                "convergence": {
                    "log_likelihood": [-2.0, -1.5, -1.2],
                    "iteration_times": [1.5, 0.5, 0.5],
                    "elapsed_times": [1.5, 2.0, 2.5],
                },
                "iclabel": {
                    "brain": 1, "muscle": 1, "eye": 0, "heart": 0,
                    "line_noise": 0, "channel_noise": 0, "other": 0,
                    "labels": ["brain", "muscle"],
                    "probs": [0.85, 0.72],
                    "class_probs": {
                        "brain": [0.85, 0.12],
                        "muscle": [0.06, 0.72],
                        "eye": [0.04, 0.05],
                    },
                },
            },
        }

    (tmp_path / "benchmark_sub-01_hp1.0hz_jax_gpu.json").write_text(
        json.dumps(_make_doc("sub-01", "NVIDIA H100 80GB HBM3", "AMD EPYC 9655")), encoding="utf-8"
    )
    (tmp_path / "benchmark_sub-02_hp1.0hz_jax_gpu.json").write_text(
        json.dumps(_make_doc("sub-02", "NVIDIA H100 80GB HBM3", "AMD EPYC 9655")), encoding="utf-8"
    )

    runs = list(aggregate.discover_runs(tmp_path))
    assert len(runs) == 2
    assert runs[0].hardware == "NVIDIA H100 80GB HBM3"
    assert runs[0].hardware != "fc10411"

    bench_df, comp_df, iter_df = aggregate.aggregate_runs(runs, agg_meta={"aggregated_at": "T", "aggregator_commit": "c"})
    assert (bench_df["claims_allowed"] == "paper_grade").all(), f"Expected paper_grade, got {bench_df['claims_allowed'].tolist()}"
    assert np.allclose(bench_df["fit_runtime_s"], 120.0)
    assert np.allclose(bench_df["total_runtime_s"], 185.0)

    # Full class probabilities populated even for non-argmax classes!
    c0 = comp_df[(comp_df["subject"] == "sub-01") & (comp_df["component"] == 0)].iloc[0]
    assert np.isclose(c0["iclabel_brain"], 0.85)
    assert np.isclose(c0["iclabel_muscle"], 0.06)
    assert np.isclose(c0["iclabel_eye"], 0.04)

    # Cumulative elapsed_s (1.5, 2.0, 2.5), NOT per-step [1.5, 0.5, 0.5]
    sub1_iter = iter_df[iter_df["subject"] == "sub-01"].sort_values("iteration")
    assert np.allclose(sub1_iter["elapsed_s"].to_numpy(), [1.5, 2.0, 2.5])

    # Also test fallback to cumsum(iteration_times) when elapsed_times is absent
    run_no_et = runs[0]
    run_no_et.payload["convergence"].pop("elapsed_times")
    rows_fallback = aggregate.iteration_trace_rows(run_no_et)
    assert np.allclose([r["elapsed_s"] for r in rows_fallback], [1.5, 2.0, 2.5])


# ---------------------------------------------------------------------------
# R4-02 & R4-04: validate_chunking_mne.py
# ---------------------------------------------------------------------------

def test_r4_02_and_r4_04_validate_chunking_mne_frobenius_and_subprocess_rss(monkeypatch, tmp_path):
    """R4-02 & R4-04: Frobenius vs max-abs error, platform-correct RSS, subprocess isolation, provenance."""
    mod = _load_module("validate_chunking_mne", REPO / "scripts" / "performance" / "validate_chunking_mne.py")

    # R4-02: Frobenius != max-element ratio
    W_f = np.eye(10)
    W_c = W_f.copy()
    W_c[0, 1] = 1e-3  # Frobenius diff = 1e-3 / sqrt(10) = 3.162e-4; max-abs ratio = 1e-3 / 1.0 = 1e-3
    frob = mod.frobenius_rel_error(W_c, W_f)
    linf = mod.max_abs_rel_error(W_c, W_f)
    assert np.isclose(frob, 1e-3 / np.sqrt(10.0), rtol=1e-12)
    assert np.isclose(linf, 1e-3, rtol=1e-12)
    assert not np.isclose(frob, linf)

    # R4-04: Platform-correct ru_maxrss scaling
    fake_ru = types.SimpleNamespace(ru_maxrss=1024 ** 3)  # 1 GiB in bytes on darwin; 1 TiB in KiB on linux
    monkeypatch.setattr(mod.resource, "getrusage", lambda _: fake_ru)
    monkeypatch.setattr(mod.sys, "platform", "darwin")
    assert np.isclose(mod.peak_rss_gb(), 1.0)
    monkeypatch.setattr(mod.sys, "platform", "linux")
    assert np.isclose(mod.peak_rss_gb(), 1024.0)

    # Verify source uses time.perf_counter, subprocess isolation, no artificial 0.01 RSS floor
    src = (REPO / "scripts" / "performance" / "validate_chunking_mne.py").read_text(encoding="utf-8")
    assert "time.perf_counter" in src
    assert "subprocess.run" in src
    assert "full_run_provenance" in src
    assert "max(r_chunk['rss_delta'], 0.01)" not in src


# ---------------------------------------------------------------------------
# R4-17 & R1-19: pins.toml, provenance, 3-digit ds004504 IDs, actual montage
# ---------------------------------------------------------------------------

def test_r4_17_and_r1_19_provenance_pins_and_v3_document(tmp_path):
    """R4-17 & R1-19: pins.toml pins comparator/ICLabel stack, provenance includes cpu_model/slurm/sha256,
    build_v3_document records actual montage, preprocessing fields, input_file_sha256, and 3-digit ds004504 IDs."""
    import tomllib
    from amica_python.benchmark import provenance, runner

    pins = tomllib.loads((REPO / "benchmark" / "cc_benchmark" / "pins.toml").read_text(encoding="utf-8"))
    fir_venv = next(v for v in pins["venv"] if v["name"] == "fir")
    for pkg in ("python-picard", "scikit-learn", "mne-icalabel", "onnxruntime"):
        assert pkg in fir_venv["stack"], f"pins.toml fir stack missing {pkg}"

    assert provenance.detect_cpu_model() is not None
    slurm = provenance.detect_slurm_metadata()
    assert "slurm_job_id" in slurm
    dummy_file = tmp_path / "dummy.bin"
    dummy_file.write_bytes(b"hello-jamica")
    sha = provenance.file_sha256(dummy_file)
    assert sha is not None and len(sha) == 64

    assert runner.format_subject_id("ds004504", 37) == "sub-037"
    assert runner.format_subject_id("ds004505", 1) == "sub-01"

    rng = np.random.default_rng(1)
    info = mne.create_info(["Fp1", "Fp2", "Cz"], 250.0, "eeg")
    raw = mne.io.RawArray(rng.standard_normal((3, 500)) * 1e-5, info, verbose="ERROR")
    in_meta = runner.build_input_metadata(
        raw, {"input_file": str(dummy_file), "montage": "standard_1020", "line_freq": 50.0}
    )
    doc = runner.build_v3_document(
        raw=raw,
        input_metadata=in_meta,
        method_metrics={"method": "picard", "n_components": 3, "runtime_s": 1.0, "library_versions": {"picard": "0.8.2"}},
        dataset="ds004504",
        subject=37,
        backend="picard",
        device="cpu",
    )
    assert doc["_data"]["subject"] == "sub-037"
    assert doc["_data"]["montage"] == "standard_1020"
    assert doc["_data"]["input_file_sha256"] == sha
    assert doc["_data"]["highpass_hz"] == 1.0
    assert doc["_data"]["lowpass_hz"] == 100.0
    assert doc["_data"]["notch_hz"] == 50.0
    assert "reference" in doc["_data"]
    assert "bad_channels" in doc["_data"]
    assert "rank" in doc["_data"]
    assert "provenance" not in doc["_run"]  # comparator doc must NOT attach amica provenance
    assert doc["_run"].get("comparator_versions") == {"picard": "0.8.2"}
    assert doc["_run"].get("cpu_model") is not None


# ---------------------------------------------------------------------------
# R4-06, R4-19, R4-20, R4-21 (D10), R3-12: Slurm scripts & fir_env.sh
# ---------------------------------------------------------------------------

def test_r4_06_r4_19_r4_20_r4_21_r3_12_cluster_scripts():
    """Verify Slurm script policies for R4-06, R4-19, R4-20, R4-21 (D10), and R3-12."""
    cc = REPO / "benchmark" / "cc_benchmark"

    # R4-06 & Item 6(b): ALL real-EEG CPU submit scripts run under one unified layout:
    # cpubase_bynode (--nodes=1 --ntasks=1 --cpus-per-task=192 --exclusive --mem=0),
    # --exclude=fc30620, AMICA_THREADS=4 (4 cores/fit, 48 fits/node) via packed_node_runner.py.
    unified_real_eeg_cpu_scripts = [
        "submit_realeeg_cpu_unified.sh",
        "submit_jax_cpu_v3.sh",
        "submit_numpy_cpu_v3.sh",
        "submit_picard_cpu_v3.sh",
        "submit_infomax_cpu_v3.sh",
        "submit_fastica_cpu_v3.sh",
        "submit_comparators_ds004504.sh",
        "submit_comparators_ds004621.sh",
    ]
    for name in unified_real_eeg_cpu_scripts:
        txt = (cc / name).read_text(encoding="utf-8")
        assert "#SBATCH --nodes=1" in txt and "#SBATCH --exclusive" in txt, f"{name}: must be exclusive bynode"
        assert "#SBATCH --exclude=fc30620" in txt, f"{name}: missing --exclude=fc30620"
        assert "cpubase_bycore" not in txt, f"{name}: must not use shared cpubase_bycore partition"
        assert 'AMICA_THREADS="${AMICA_THREADS:-4}"' in txt, f"{name}: must use 4 cores/fit"
        assert "packed_node_runner.py" in txt, f"{name}: must use packed_node_runner.py"

    # Preprint alignment: submit_{jax,numpy}_cpu_v3.sh run all 25 ds004505 subjects,
    # 3000 iters, 64 PCs, seed 42, T=4 CPUs/run, packed on exclusive fir node.
    for name in ("submit_jax_cpu_v3.sh", "submit_numpy_cpu_v3.sh"):
        txt = (cc / name).read_text(encoding="utf-8")
        assert "range(1, 26)" in txt
        assert 'AMICA_N_ITER="${AMICA_N_ITER:-3000}"' in txt
        assert 'AMICA_N_COMPONENTS="${AMICA_N_COMPONENTS:-64}"' in txt
        assert 'AMICA_SEED="${AMICA_SEED:-42}"' in txt

    # R4-19: no hardcoded /scratch/hamza97 in fir_env.sh or submit_v030_tests.sh; strict mode in shell scripts
    for name in ("fir_env.sh", "submit_v030_tests.sh"):
        txt = (cc / name).read_text(encoding="utf-8")
        assert "/scratch/hamza97" not in txt, f"Personal path still in {name}"
    for name in ("submit_v030_tests.sh", "submit_jax_gpu_v3_float32.sh", "submit_reval_chunking.sh"):
        txt = (cc / name).read_text(encoding="utf-8")
        assert "set -euo pipefail" in txt, f"Missing set -euo pipefail in {name}"

    # R4-20: seed robustness disables dipoles by default
    seed_txt = (cc / "submit_seed_robustness.sh").read_text(encoding="utf-8")
    assert 'AMICA_COMPUTE_DIPOLES="${AMICA_COMPUTE_DIPOLES:-0}"' in seed_txt

    # R3-12: parity sbatch scripts source fir_env.sh before module purge, default AMICA17_BIN, verify SHA
    parity_dir = REPO / "amica_python" / "benchmark" / "parity"
    for name in ("submit_ds004505_parity.sbatch", "submit_mklfix_parity.sbatch"):
        txt = (parity_dir / name).read_text(encoding="utf-8")
        assert "check_env.py" in txt and "fortran-sha" in txt, f"{name} missing fortran SHA check"
        idx_source = txt.find('source "$ENVSH"')
        idx_purge = txt.find("module purge")
        assert idx_source != -1 and (idx_purge == -1 or idx_source < idx_purge), (
            f"{name} calls module purge before sourcing fir_env.sh!"
        )
    ds_txt = (parity_dir / "submit_ds004505_parity.sbatch").read_text(encoding="utf-8")
    assert "$REPO/fortran/amica17" in ds_txt


# ---------------------------------------------------------------------------
# R3-04: run_fortran_parity.py passes use_grad_norm=False, min_grad_norm=0.0, chunk_size=None
# ---------------------------------------------------------------------------

def test_r3_04_run_fortran_parity_config_matches_fortran(monkeypatch, tmp_path):
    """R3-04: cmd_compare configures AmicaConfig with use_grad_norm=False, min_grad_norm=0.0, chunk_size=None."""
    from amica_python.benchmark.parity import run_fortran_parity as rfp

    nc, m, n_t = 3, 2, 100
    (tmp_path / "data").mkdir()
    (tmp_path / "out").mkdir()
    X = np.random.default_rng(0).laplace(size=(nc, n_t)).astype(np.float32)
    X.ravel(order="F").tofile(tmp_path / "data" / "data.fdt")
    (tmp_path / "meta.json").write_text(json.dumps({
        "n_channels": nc, "n_samples": n_t, "m": m, "max_iter": 5, "do_newton": 0, "seed": 0, "dataset": "synth6"
    }))

    fake_fr = {
        "mean": np.zeros(nc), "S": np.eye(nc), "W": np.eye(nc), "A": np.eye(nc),
        "c": np.zeros((nc, 1)), "LL_clean": np.linspace(-2.0, -1.5, 5), "n_iter": 5,
        "alpha": np.full((nc, m), 0.5), "sbeta": np.ones((nc, m)),
        "mu": np.zeros((nc, m)), "rho": np.full((nc, m), 1.5),
    }
    monkeypatch.setattr(rfp.fio, "read_fortran_results", lambda *a, **kw: fake_fr)

    captured_cfg = {}

    class _FakeAmica:
        def __init__(self, cfg, random_state=0):
            captured_cfg["cfg"] = cfg
            self.config = cfg
            self.effective_chunk_size_ = None

        def fit(self, X_in, init_mean=None, init_sphere=None):
            return types.SimpleNamespace(
                unmixing_matrix_white_=np.eye(nc),
                log_likelihood=np.linspace(-2.0, -1.5, 5),
                alpha_=np.full((m, nc), 0.5),
                mu_=np.zeros((m, nc)),
                sbeta_=np.ones((m, nc)),
                rho_=np.full((m, nc), 1.5),
            )

    import jamica
    monkeypatch.setattr(jamica, "Amica", _FakeAmica)
    from amica_python.benchmark import provenance
    monkeypatch.setattr(provenance, "configure_and_verify_backend", lambda b, d: ("cpu", "cpu"))
    monkeypatch.setattr(provenance, "collect_jamica_provenance", lambda **kw: {"jamica_version": "0.3.0", "jamica_file": "x"})

    rfp.cmd_compare(types.SimpleNamespace(workdir=str(tmp_path)))
    cfg = captured_cfg["cfg"]
    assert cfg.use_grad_norm is False
    assert cfg.min_grad_norm == 0.0
    assert cfg.chunk_size is None
    assert cfg.use_min_dll is False


# ---------------------------------------------------------------------------
# R5-07 & R5-08: stationarity.py debounce consistency + classify/MI edge cases
# ---------------------------------------------------------------------------

def test_r5_07_and_r5_08_stationarity_debounce_and_classification():
    """R5-07 & R5-08: mean_dwell_s uses same min_dwell_s debounce as switching_rate_hz;
    classify_trial_type handles small minority class cleanly; mi_argmax_vs_label is exact."""
    from amica_python.benchmark import stationarity as st

    sfreq = 250.0
    n_t = 2500  # 10 seconds
    # Model 0 dominates, with 2-sample jitter blips to model 1 every 100 samples
    v = np.zeros((2, n_t))
    v[0, :] = 0.99
    v[1, :] = 0.01
    for t in range(100, n_t, 100):
        v[0, t : t + 2] = 0.01
        v[1, t : t + 2] = 0.99
    gm = np.array([0.98, 0.02])

    summ = st.stationarity_summary(gm, v, sfreq, min_dwell_s=0.25)
    assert summ["switching_rate_hz"] == 0.0
    assert np.isclose(summ["mean_dwell_s"], 10.0), (
        f"Contradiction: switching_rate_hz=0.0 yet mean_dwell_s={summ['mean_dwell_s']}"
    )
    assert summ["mean_dwell_raw_s"] < 1.0

    # R5-08: minority class with < n_splits trials returns None cleanly instead of ValueError
    onsets = np.linspace(0.0, 8.0, 12)
    labels = ["A"] * 10 + ["B"] * 2  # only 2 samples in class B, n_splits=5
    res = st.classify_trial_type(v, sfreq, onsets, labels, window_s=0.5, n_splits=5, n_perm=10)
    assert res is None

    # R5-08: mi_argmax_vs_label exactness (bijection -> 1.0, constant -> 0.0)
    assert np.isclose(st.mi_argmax_vs_label(np.array([0, 0, 1, 1]), np.array([1, 1, 0, 0])), 1.0, atol=1e-12)
    assert np.isclose(st.mi_argmax_vs_label(np.array([0, 1, 0, 1]), np.array([0, 0, 0, 0])), 0.0, atol=1e-12)


def test_comparator_v3_doc_records_jamica_commit_and_scoped_onnxruntime_threads(monkeypatch):
    """Comparator v3 JSONs record _run.jamica_commit without attaching _run.provenance;
    _scoped_onnxruntime_threads bounds intra/inter-op threads from SLURM_CPUS_PER_TASK and restores cleanly."""
    import sys
    import types
    from amica_python.benchmark import provenance, runner

    fake_sha = "ac8bbc3b0232d8d109f2380f8cdd3ee59b12f54c"
    monkeypatch.setattr(provenance, "detect_jamica_commit", lambda jamica_file=None: (fake_sha, "direct_url"))

    rng = np.random.default_rng(2)
    info = mne.create_info(["Fp1", "Fp2", "Cz"], 250.0, "eeg")
    raw = mne.io.RawArray(rng.standard_normal((3, 500)) * 1e-5, info, verbose="ERROR")
    in_meta = runner.build_input_metadata(raw, {"montage": "standard_1020", "line_freq": 60.0})
    doc = runner.build_v3_document(
        raw=raw,
        input_metadata=in_meta,
        method_metrics={"method": "picard", "n_components": 3, "runtime_s": 0.5, "library_versions": {"picard": "0.8.2"}},
        dataset="ds004505",
        subject=1,
        backend="picard",
        device="cpu",
    )
    assert doc["_run"]["jamica_commit"] == fake_sha
    assert doc["_run"]["jamica_commit_source"] == "direct_url"
    assert "provenance" not in doc["_run"]

    # Hermetic test for _scoped_onnxruntime_threads with a fake onnxruntime module
    captured = []

    class _FakeSessionOptions:
        def __init__(self):
            self.intra_op_num_threads = 0
            self.inter_op_num_threads = 0

    def _fake_session(model, sess_options=None, *args, **kwargs):
        captured.append((model, sess_options))
        return "session"

    fake_ort = types.ModuleType("onnxruntime")
    fake_ort.SessionOptions = _FakeSessionOptions
    fake_ort.InferenceSession = _fake_session
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "4")
    monkeypatch.delenv("AMICA_THREADS", raising=False)

    with runner._scoped_onnxruntime_threads():
        fake_ort.InferenceSession("ICLabelNet.onnx")
        explicit = _FakeSessionOptions()
        explicit.intra_op_num_threads = 2
        fake_ort.InferenceSession("ICLabelNet.onnx", sess_options=explicit)

    # Restored after context exit
    assert fake_ort.InferenceSession is _fake_session
    assert len(captured) == 2
    assert captured[0][1].intra_op_num_threads == 4
    assert captured[0][1].inter_op_num_threads == 1
    assert captured[1][1] is explicit and captured[1][1].intra_op_num_threads == 2

    # Restoration holds even on exception, and AMICA_THREADS works when SLURM_CPUS_PER_TASK is unset
    monkeypatch.delenv("SLURM_CPUS_PER_TASK", raising=False)
    monkeypatch.setenv("AMICA_THREADS", "6")
    with pytest.raises(RuntimeError, match="boom"):
        with runner._scoped_onnxruntime_threads():
            fake_ort.InferenceSession("ICLabelNet.onnx")
            raise RuntimeError("boom")
    assert fake_ort.InferenceSession is _fake_session
    assert captured[2][1].intra_op_num_threads == 6
    assert captured[2][1].inter_op_num_threads == 1
