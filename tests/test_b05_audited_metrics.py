"""Regression tests for B0.5 audited metric fixes (`bench/fix-audited-metrics`)."""
from __future__ import annotations

import mne
import numpy as np
import pytest


def test_item1_dipolarity_conductivity_order(monkeypatch):
    """Item 1: Inside-out radii (71, 72, 79, 85) mm must pair CSF=1.0 with 72 mm and skull=0.0042 with 79 mm."""
    from amica_python.benchmark import dipolarity

    captured = {}
    orig_make_sphere = mne.bem.make_sphere_model

    def spy_make_sphere_model(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        return orig_make_sphere(*args, **kwargs)

    monkeypatch.setattr(mne.bem, "make_sphere_model", spy_make_sphere_model)

    # Build a minimal info with a standard montage so _make_sphere_bem works
    # both before (no-arg) and after (info-accepting) Item 2.
    import inspect
    sig = inspect.signature(dipolarity._make_sphere_bem)
    if "info" in sig.parameters:
        montage = mne.channels.make_standard_montage("standard_1020")
        info = mne.create_info(montage.ch_names[:16], 250.0, "eeg")
        info.set_montage(montage)
        bem = dipolarity._make_sphere_bem(info=info)
    else:
        bem = dipolarity._make_sphere_bem()

    rel_radii = tuple(captured["kwargs"]["relative_radii"])
    sigmas = tuple(captured["kwargs"]["sigmas"])
    expected_radii = (71 / 85, 72 / 85, 79 / 85, 1.0)
    expected_sigmas = (0.33, 1.0, 0.0042, 0.33)  # brain, CSF, skull, scalp

    assert np.allclose(rel_radii, expected_radii), f"Unexpected relative_radii: {rel_radii}"
    assert np.allclose(sigmas, expected_sigmas), (
        f"Conductivities {sigmas} do not match inside-out brain/CSF/skull/scalp "
        f"order {expected_sigmas} for radii {rel_radii}"
    )
    # Also verify MNE's constructed ConductorModel layer table directly
    layers = bem["layers"]
    assert len(layers) == 4
    assert np.isclose(layers[1]["rel_rad"], 72 / 85)
    assert np.isclose(layers[1]["sigma"], 1.0), f"72 mm CSF shell got sigma={layers[1]['sigma']}"
    assert np.isclose(layers[2]["rel_rad"], 79 / 85)
    assert np.isclose(layers[2]["sigma"], 0.0042), f"79 mm skull shell got sigma={layers[2]['sigma']}"


def test_item2_dipolarity_montage_fitted_sphere(monkeypatch):
    """Item 2: Sphere BEM must use montage-fitted r0='auto', head_radius='auto' and achieve RV < 1% on shifted montage."""
    from amica_python.benchmark import dipolarity

    # Build a 64-electrode spherical montage centred at a shifted head origin
    shift = np.array([0.0, 0.015, 0.045])
    radius = 0.092
    n_ch = 64
    idx = np.arange(n_ch) + 0.5
    phi = np.arccos(1.0 - 1.25 * idx / n_ch)
    theta = np.pi * (1.0 + 5.0**0.5) * idx
    pts = np.column_stack([
        radius * np.sin(phi) * np.cos(theta),
        radius * np.sin(phi) * np.sin(theta),
        radius * np.cos(phi),
    ]) + shift
    ch_names = [f"E{i + 1}" for i in range(n_ch)]
    montage = mne.channels.make_dig_montage(
        ch_pos={name: pts[i] for i, name in enumerate(ch_names)},
        coord_frame="head",
    )
    info = mne.create_info(ch_names, 250.0, "eeg")
    info.set_montage(montage)
    with info._unlock():
        info["dev_head_t"] = mne.transforms.Transform("meg", "head", np.eye(4))

    # Forward-simulate an exact single dipole inside the true shifted sphere
    bem_true = mne.bem.make_sphere_model(
        r0=tuple(shift),
        head_radius=radius,
        relative_radii=(71 / 85, 72 / 85, 79 / 85, 1.0),
        sigmas=(0.33, 1.0, 0.0042, 0.33),
        verbose="ERROR",
    )
    dip_pos = shift + np.array([0.02, -0.01, 0.03])
    dip_ori = np.array([0.0, 0.0, 1.0])
    fwd = mne.make_forward_solution(
        info,
        trans=None,
        src=mne.setup_volume_source_space(pos={"rr": dip_pos[None], "nn": dip_ori[None]}),
        bem=bem_true,
        meg=False,
        eeg=True,
        verbose="ERROR",
    )
    topo = (fwd["sol"]["data"] @ np.array([0.0, 0.0, 100e-9])).ravel()

    class _FakeICA:
        def __init__(self, comp):
            self._comp = comp
            self.info = None

        def get_components(self):
            return self._comp

    captured = {}
    orig_make_sphere = mne.bem.make_sphere_model

    def spy_make_sphere_model(*args, **kwargs):
        captured["kwargs"] = kwargs
        return orig_make_sphere(*args, **kwargs)

    monkeypatch.setattr(mne.bem, "make_sphere_model", spy_make_sphere_model)

    rv_df = dipolarity.fit_ic_dipoles(_FakeICA(topo[:, None]), info=info)
    assert rv_df.loc[0, "ok"], f"Dipole fit failed: {rv_df.loc[0, 'error']}"
    rv_pct = float(rv_df.loc[0, "residual_variance_percent"])
    assert captured["kwargs"].get("r0") == "auto", f"Expected r0='auto', got {captured['kwargs'].get('r0')!r}"
    assert captured["kwargs"].get("head_radius") == "auto", (
        f"Expected head_radius='auto', got {captured['kwargs'].get('head_radius')!r}"
    )
    assert rv_pct < 1.0, f"Synthetic single dipole on shifted montage gave RV={rv_pct:.3f}% (expected < 1.0%)"


def test_item3_remnant_pmi_channel_permutation_invariant(monkeypatch):
    """Item 3: remnant_pmi must use all scalp channels (not [:n_components]) and be invariant to channel permutation."""
    from amica_python.benchmark import comparators, runner

    rng = np.random.default_rng(12345)
    n_ch, n_comp, n_t = 12, 6, 4000
    # First 6 channels share a strong common driver (high pairwise MI);
    # last 6 channels are independent (near-zero pairwise MI).
    # Slicing [:6] vs reversing channels will give wildly different scalp PMI!
    common = rng.standard_normal(n_t)
    X_block1 = common[None, :] + 0.15 * rng.standard_normal((6, n_t))
    X_block2 = rng.standard_normal((6, n_t))
    X = np.vstack([X_block1, X_block2])

    ch_names = [f"EEG{i:02d}" for i in range(n_ch)]
    info = mne.create_info(ch_names, 250.0, "eeg")
    raw = mne.io.RawArray(X, info, verbose="ERROR")

    perm = np.arange(n_ch)[::-1]
    info_perm = mne.create_info([ch_names[i] for i in perm], 250.0, "eeg")
    raw_perm = mne.io.RawArray(X[perm], info_perm, verbose="ERROR")

    # Build a deterministic fixed source array & lightweight mock ICA
    S_fixed = rng.standard_normal((n_comp, n_t))
    pca_basis = np.eye(n_ch)
    unmix = np.eye(n_comp)

    class _MockICA:
        def __init__(self, pca_mat, fitted_ch_names):
            self.n_components_ = n_comp
            self.n_iter_ = 10
            self.ch_names = list(fitted_ch_names)
            self.pca_components_ = pca_mat
            self.unmixing_matrix_ = unmix
            self.pre_whitener_ = np.ones((len(fitted_ch_names), 1))
            self.pca_mean_ = np.zeros(len(fitted_ch_names))

        def get_sources(self, r):
            src_info = mne.create_info([f"ICA{i:03d}" for i in range(n_comp)], 250.0, "misc")
            return mne.io.RawArray(S_fixed, src_info, verbose="ERROR")

        def get_components(self):
            return np.eye(len(self.ch_names), n_comp)

        def apply(self, r, verbose=False):
            return r

    ica_orig = _MockICA(pca_basis, ch_names)
    ica_perm = _MockICA(pca_basis[:, perm], [ch_names[i] for i in perm])

    # 1) runner.compute_v3_artifacts
    monkeypatch.setenv("AMICA_COMPUTE_DIPOLES", "0")
    art_orig = runner.compute_v3_artifacts(ica_orig, raw)
    art_perm = runner.compute_v3_artifacts(ica_perm, raw_perm)
    pmi_orig = art_orig["pmi"]
    pmi_perm = art_perm["pmi"]

    assert pmi_orig["n_pairs"] == n_ch * (n_ch - 1) // 2, (
        f"Expected all {n_ch * (n_ch - 1) // 2} scalp pairs, got {pmi_orig['n_pairs']}"
    )
    assert np.isclose(pmi_orig["scalp_PMI_mean"], pmi_perm["scalp_PMI_mean"], rtol=1e-9, atol=1e-9), (
        f"scalp_PMI_mean changed under channel permutation: {pmi_orig['scalp_PMI_mean']} vs {pmi_perm['scalp_PMI_mean']}"
    )
    assert np.isclose(pmi_orig["remnant_PMI_percent"], pmi_perm["remnant_PMI_percent"], rtol=1e-9, atol=1e-9), (
        f"remnant_PMI_percent changed under channel permutation: "
        f"{pmi_orig['remnant_PMI_percent']} vs {pmi_perm['remnant_PMI_percent']}"
    )

    # 2) comparators.run_tolerance_sweep
    def fake_fit_mne_ica(r, method, n_components, random_state, **kwargs):
        return (
            (_MockICA(pca_basis, ch_names) if r is raw else _MockICA(pca_basis[:, perm], [ch_names[i] for i in perm])),
            0.01,
            {"tol": 1e-4},
        )

    monkeypatch.setattr(comparators, "fit_mne_ica", fake_fit_mne_ica)
    df_orig = comparators.run_tolerance_sweep(raw, "picard", n_components=n_comp, tols=(1e-4,), max_iter=100)
    df_perm = comparators.run_tolerance_sweep(raw_perm, "picard", n_components=n_comp, tols=(1e-4,), max_iter=100)
    r1 = float(df_orig.loc[0, "remnant_pmi_percent"])
    r2 = float(df_perm.loc[0, "remnant_pmi_percent"])
    assert np.isclose(r1, r2, rtol=1e-9, atol=1e-9), (
        f"comparators.run_tolerance_sweep remnant_pmi_percent changed under channel permutation: {r1} vs {r2}"
    )


def test_item3_remnant_pmi_excludes_bad_channels_via_ica_ch_names(monkeypatch):
    """Item 3 follow-up: scalp PMI must use raw.get_data(picks=ica.ch_names), excluding bad channels not in ICA."""
    from amica_python.benchmark import comparators, runner

    rng = np.random.default_rng(77)
    n_ch, n_comp, n_t = 8, 4, 4000
    ch_names = [f"EEG{i:02d}" for i in range(n_ch)]
    good_ch_names = ch_names[1:]  # EEG00 marked bad and excluded from ICA
    n_good = len(good_ch_names)

    common = rng.standard_normal(n_t)
    X_clean = np.vstack([
        rng.standard_normal((1, n_t)),  # EEG00 (bad)
        common[None, :] + 0.3 * rng.standard_normal((n_good, n_t)),
    ])
    # Corrupt EEG00 to be an exact noiseless duplicate of EEG01 (maximally inflating PMI if included!)
    X_corrupt = X_clean.copy()
    X_corrupt[0] = X_clean[1] * 1e3

    info_a = mne.create_info(ch_names, 250.0, "eeg")
    info_a["bads"] = ["EEG00"]
    raw_a = mne.io.RawArray(X_clean, info_a, verbose="ERROR")

    info_b = mne.create_info(ch_names, 250.0, "eeg")
    info_b["bads"] = ["EEG00"]
    raw_b = mne.io.RawArray(X_corrupt, info_b, verbose="ERROR")

    S_fixed = rng.standard_normal((n_comp, n_t))

    class _MockICA:
        n_components_ = n_comp
        n_iter_ = 10
        ch_names = list(good_ch_names)
        pca_components_ = np.eye(n_good)
        unmixing_matrix_ = np.eye(n_comp)
        pre_whitener_ = np.ones((n_good, 1))
        pca_mean_ = np.zeros(n_good)

        def get_sources(self, r):
            src_info = mne.create_info([f"ICA{i:03d}" for i in range(n_comp)], 250.0, "misc")
            return mne.io.RawArray(S_fixed, src_info, verbose="ERROR")

        def get_components(self):
            return np.eye(n_good, n_comp)

        def apply(self, r, verbose=False):
            return r

    ica = _MockICA()
    monkeypatch.setenv("AMICA_COMPUTE_DIPOLES", "0")
    art_a = runner.compute_v3_artifacts(ica, raw_a)
    art_b = runner.compute_v3_artifacts(ica, raw_b)
    pmi_a = art_a["pmi"]
    pmi_b = art_b["pmi"]

    expected_pairs = n_good * (n_good - 1) // 2
    assert pmi_a["n_pairs"] == expected_pairs, (
        f"Expected {expected_pairs} pairs from ica.ch_names (excluding bad channel), got {pmi_a['n_pairs']}"
    )
    assert np.isclose(pmi_a["scalp_PMI_mean"], pmi_b["scalp_PMI_mean"], rtol=1e-12, atol=1e-12), (
        f"Corrupting excluded bad channel changed scalp_PMI_mean: {pmi_a['scalp_PMI_mean']} vs {pmi_b['scalp_PMI_mean']}"
    )
    assert np.isclose(pmi_a["remnant_PMI_percent"], pmi_b["remnant_PMI_percent"], rtol=1e-12, atol=1e-12), (
        f"Corrupting excluded bad channel changed remnant_PMI_percent: "
        f"{pmi_a['remnant_PMI_percent']} vs {pmi_b['remnant_PMI_percent']}"
    )

    monkeypatch.setattr(
        comparators,
        "fit_mne_ica",
        lambda r, method, n_components, random_state, **kw: (_MockICA(), 0.01, {"tol": 1e-4}),
    )
    df_a = comparators.run_tolerance_sweep(raw_a, "picard", n_components=n_comp, tols=(1e-4,), max_iter=100)
    df_b = comparators.run_tolerance_sweep(raw_b, "picard", n_components=n_comp, tols=(1e-4,), max_iter=100)
    assert np.isclose(
        float(df_a.loc[0, "remnant_pmi_percent"]),
        float(df_b.loc[0, "remnant_pmi_percent"]),
        rtol=1e-12,
        atol=1e-12,
    ), (
        f"comparators.run_tolerance_sweep changed when excluded bad channel was corrupted: "
        f"{df_a.loc[0, 'remnant_pmi_percent']} vs {df_b.loc[0, 'remnant_pmi_percent']}"
    )


def test_item4_exact_knn_1d_and_runner_entropy(monkeypatch):
    """Item 4: Exact 1D k-th NN distance helper in metrics.py and runner.py entropy_separation_proxy."""
    from amica_python.benchmark import metrics, runner

    # 1) Runner compute_v3_artifacts on standard normal channels must estimate h ≈ 0.5*ln(2*pi*e) nats
    rng = np.random.default_rng(7)
    n_ch, n_t = 2, 10_000
    X = rng.standard_normal((n_ch, n_t))
    info = mne.create_info([f"EEG{i}" for i in range(n_ch)], 250.0, "eeg")
    raw = mne.io.RawArray(X, info, verbose="ERROR")

    class _MockICA:
        n_components_ = n_ch
        pca_components_ = np.eye(n_ch)
        unmixing_matrix_ = np.eye(n_ch)
        pre_whitener_ = np.ones((n_ch, 1))
        pca_mean_ = np.zeros(n_ch)

        def get_sources(self, r):
            src_info = mne.create_info([f"ICA{i}" for i in range(n_ch)], 250.0, "misc")
            return mne.io.RawArray(X.copy(), src_info, verbose="ERROR")

        def get_components(self):
            return np.eye(n_ch)

        def apply(self, r, verbose=False):
            return r

    monkeypatch.setenv("AMICA_COMPUTE_DIPOLES", "0")
    art = runner.compute_v3_artifacts(_MockICA(), raw)
    h_per_ch_nats = art["entropy_separation_proxy"]["h_channels"] / n_ch
    true_nats = 0.5 * np.log(2.0 * np.pi * np.e)
    assert abs(h_per_ch_nats - true_nats) < 0.05, (
        f"runner kNN 1D entropy on N(0,1) was {h_per_ch_nats:.4f} nats (expected {true_nats:.4f} ± 0.05)"
    )

    # 2) Shared exact 1D k-th NN helper on small array and N(0,1)
    assert hasattr(metrics, "knn_1d_distances"), "metrics.knn_1d_distances helper missing"
    assert hasattr(metrics, "knn_1d_entropy"), "metrics.knn_1d_entropy helper missing"
    arr = np.arange(11, dtype=float)
    d5 = metrics.knn_1d_distances(arr, k=5)
    expected = np.array([
        np.sort(np.abs(np.delete(arr, i) - arr[i]))[4]
        for i in range(len(arr))
    ])
    assert np.allclose(d5, expected, atol=1e-12)
    assert d5[5] == 3.0

    x_norm = np.random.default_rng(11).standard_normal(20_000)
    h_nats = metrics.knn_1d_entropy(x_norm, k=5, unit="nats")
    assert abs(h_nats - true_nats) < 0.05, f"Got {h_nats:.4f} nats vs {true_nats:.4f}"


def test_item5_synthetic_mir_logdet_and_subspace():
    """Item 5: Synthetic MIR must include +log2|det W| in matched subspace coordinates without [:n_comp] slicing."""
    from benchmark.mne_synthetic import score_ground_truth as sgt

    rng = np.random.default_rng(2026)
    n_t = 4000
    sfreq = 250.0

    # 1) Identity transform W = I => MIR == 0 exactly
    m = 4
    S_id = rng.laplace(size=(m, n_t))
    I_m = np.eye(m)
    res_id = sgt.score_one_fit(I_m, I_m, S_id, S_id, I_m, sfreq)
    assert abs(res_id["mir_vs_truth_kbits_s"]) < 1e-12, (
        f"Identity W=I gave MIR={res_id['mir_vs_truth_kbits_s']} (expected 0.0)"
    )

    # 2) Rectangular sensor space (n_ch=16 > n_true=6) with realistic Volt/nAm scale mismatch:
    #    A_true in V/(A*m) (~1e6), S_true in nAm (~50), S_hat dimensionless (~1).
    n_ch, n_true = 16, 6
    A_true = rng.standard_normal((n_ch, n_true)) * 1e6
    A_true -= A_true.mean(axis=0, keepdims=True)
    S_true = rng.laplace(scale=50.0, size=(n_true, n_t))
    W_pinv = np.linalg.pinv(A_true)  # (n_true, n_ch)
    # Dimensionless S_hat (as MNE get_sources returns) vs Volt-scale A_true @ S_true
    S_hat = S_true / np.std(S_true, axis=1, keepdims=True)

    res_base = sgt.score_one_fit(A_true, A_true, S_true, S_hat, W_pinv, sfreq)
    res_scaled = sgt.score_one_fit(A_true, A_true, S_true, 10.0 * S_hat, 10.0 * W_pinv, sfreq)
    assert "mir_vs_truth_kbits_s" in res_base and "mir_vs_truth_kbits_s" in res_scaled, (
        f"Missing MIR key: {res_base} / {res_scaled}"
    )
    assert np.isclose(
        res_base["mir_vs_truth_kbits_s"], res_scaled["mir_vs_truth_kbits_s"], rtol=1e-6, atol=1e-6
    ), (
        f"Synthetic MIR is not scale-invariant under S_hat*=10, W_hat*=10: "
        f"{res_base['mir_vs_truth_kbits_s']:.6f} vs {res_scaled['mir_vs_truth_kbits_s']:.6f}"
    )

    # Direct mir_kbits_per_sec scale invariance (square case with W)
    X_mix = rng.standard_normal((m, m)) @ S_id
    W_sq = np.linalg.inv(rng.standard_normal((m, m)) + 2.0 * np.eye(m))
    Y_sq = W_sq @ X_mix
    m1 = sgt.mir_kbits_per_sec(X_mix, Y_sq, sfreq, W=W_sq)
    m2 = sgt.mir_kbits_per_sec(X_mix, 10.0 * Y_sq, sfreq, W=10.0 * W_sq)
    assert np.isclose(m1["kbits_per_sec"], m2["kbits_per_sec"], rtol=1e-6, atol=1e-6), (
        f"mir_kbits_per_sec not scale-invariant: {m1['kbits_per_sec']} vs {m2['kbits_per_sec']}"
    )

    # 3) Channel-permutation invariance (proves no silent [:n_true] slicing)
    perm = rng.permutation(n_ch)
    res_perm = sgt.score_one_fit(A_true[perm], A_true[perm], S_true, S_hat, W_pinv[:, perm], sfreq)
    assert np.isclose(
        res_base["mir_vs_truth_kbits_s"], res_perm["mir_vs_truth_kbits_s"], rtol=1e-6, atol=1e-6
    ), (
        f"Synthetic MIR changed under channel permutation: "
        f"{res_base['mir_vs_truth_kbits_s']:.6f} vs {res_perm['mir_vs_truth_kbits_s']:.6f}"
    )


def test_item5_synthetic_mir_subspace_residual_guard():
    """Item 5 follow-up: mir_kbits_per_sec must allow strictly in-subspace X and raise ValueError when ||X - U U^T X|| / ||X|| > 1e-8."""
    from benchmark.mne_synthetic import score_ground_truth as sgt

    rng = np.random.default_rng(99)
    n_ch, n_comp, n_t = 12, 4, 2000
    A = rng.standard_normal((n_ch, n_comp))
    S = rng.laplace(size=(n_comp, n_t))
    W = np.linalg.pinv(A)

    # (a) Strictly in the n_comp-dimensional subspace -> passes and returns valid MIR
    X_in_subspace = A @ S
    Y_in = W @ X_in_subspace
    res_ok = sgt.mir_kbits_per_sec(X_in_subspace, Y_in, sfreq=250.0, W=W)
    assert res_ok["subspace_mode"] is True
    assert np.isfinite(res_ok["kbits_per_sec"])

    # (b) Add an orthogonal out-of-subspace component (||X - U U^T X|| / ||X|| >> 1e-8) -> must raise ValueError
    Q, _ = np.linalg.qr(A, mode="complete")
    u_orth = Q[:, n_comp]  # unit vector strictly orthogonal to col(A)
    X_noisy = X_in_subspace + 0.05 * u_orth[:, None] * rng.standard_normal((1, n_t))
    Y_noisy = W @ X_noisy
    with pytest.raises(ValueError, match="subspace"):
        sgt.mir_kbits_per_sec(X_noisy, Y_noisy, sfreq=250.0, W=W)


def test_item6_synthetic_knn_uses_shared_exact_helper():
    """Item 6: score_ground_truth must use the shared exact 1D k-NN helper (not min(d_fwd, d_bwd))."""
    from amica_python.benchmark import metrics
    from benchmark.mne_synthetic import score_ground_truth as sgt

    # 1) N(0,1) entropy via mir_kbits_per_sec must be within ±0.05 bits of 2.0471
    rng = np.random.default_rng(42)
    x = rng.standard_normal((1, 20_000))
    res = sgt.mir_kbits_per_sec(x, x, sfreq=1000.0, W=np.eye(1), k_neighbors=5)
    true_bits = 0.5 * np.log2(2.0 * np.pi * np.e)  # 2.047095585...
    assert abs(res["h_input_bits"] - true_bits) < 0.05, (
        f"Synthetic k-NN entropy on N(0,1) was {res['h_input_bits']:.4f} bits "
        f"(expected {true_bits:.4f} ± 0.05)"
    )

    # 2) Shared exact 1D k-NN helper wired directly in score_ground_truth
    assert getattr(sgt, "knn_1d_distances", None) is metrics.knn_1d_distances, (
        "score_ground_truth must import shared knn_1d_distances from amica_python.benchmark.metrics"
    )
    assert getattr(sgt, "knn_1d_entropy", None) is metrics.knn_1d_entropy, (
        "score_ground_truth must import shared knn_1d_entropy from amica_python.benchmark.metrics"
    )
    assert sgt.knn_1d_distances(np.arange(11, dtype=float), k=5)[5] == 3.0


def test_item9_comparator_labels_loaded_from_pins_toml(tmp_path):
    """Item 9: Comparator labels must come from each result file, warn on pins.toml mismatch, and runners must record version+commit."""
    import importlib.util
    import json
    import sys
    import tomllib
    import types
    import warnings
    from pathlib import Path

    import amica_python

    repo_root = Path(amica_python.__file__).resolve().parents[1]
    fig_dir = repo_root / "scripts" / "paper" / "figures"
    fig_py = fig_dir / "make_main_figures.py"
    pins_path = repo_root / "benchmark" / "cc_benchmark" / "pins.toml"

    src = fig_py.read_text(encoding="utf-8")
    for stale in ("pAMICA 0.3.1", "pAMICA\\n0.3.1", "amica-python 0.1.1", "AMICA-Python\\n0.1.1"):
        assert stale not in src, f"Stale hardcoded comparator version label {stale!r} still in {fig_py}"

    if str(fig_dir) not in sys.path:
        sys.path.insert(0, str(fig_dir))
    spec = importlib.util.spec_from_file_location("_make_main_figures_test", fig_py)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    assert hasattr(mod, "resolve_comparator_label"), (
        "make_main_figures.py must define resolve_comparator_label(impl_key, record, ...)"
    )

    # 1) Fake result file recording pAMICA 0.3.1 while pins.toml says 0.4.1.dev2:
    #    MUST label as "pAMICA 0.3.1" AND emit a warning naming BOTH 0.3.1 and 0.4.1.dev2.
    fake_pamica_031 = {"implementation": "pamica_torch", "pamica_version": "0.3.1"}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        disp, axis_lbl = mod.resolve_comparator_label("pamica_torch", fake_pamica_031, pins_path=pins_path)
    assert disp == "pAMICA 0.3.1", f"Expected 'pAMICA 0.3.1', got {disp!r}"
    assert "0.3.1" in axis_lbl
    mismatch_msgs = [str(w.message) for w in caught]
    assert any("0.3.1" in m and "0.4.1.dev2" in m for m in mismatch_msgs), (
        f"Expected warning naming both '0.3.1' and '0.4.1.dev2', got {mismatch_msgs!r}"
    )

    # 2) Result file with NO recorded version -> must say "version not recorded" (never guess from pins.toml)
    fake_no_ver = {"implementation": "pyamica_torch"}
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        disp_nv, axis_nv = mod.resolve_comparator_label("pyamica_torch", fake_no_ver, pins_path=pins_path)
    assert "version not recorded" in disp_nv.lower(), f"Expected 'version not recorded' in {disp_nv!r}"
    assert "0.3.0" not in disp_nv, f"Must not guess pins.toml version '0.3.0' when unrecorded: {disp_nv!r}"
    assert "version not recorded" in axis_nv.lower(), f"Expected 'version not recorded' in {axis_nv!r}"

    # 3) Matching version produces exact label and NO mismatch warning
    fake_match = {"implementation": "pamica_torch", "package_version": "0.4.1.dev2"}
    with warnings.catch_warnings(record=True) as caught_ok:
        warnings.simplefilter("always")
        disp_ok, _ = mod.resolve_comparator_label("pamica_torch", fake_match, pins_path=pins_path)
    assert disp_ok == "pAMICA 0.4.1.dev2"
    assert not [w for w in caught_ok if "differs from pins.toml" in str(w.message)]

    # 4) End-to-end load_fixed_workload_runtime_audit uses result-recorded labels
    audit_cpu = tmp_path / "cpu"
    audit_gpu = tmp_path / "gpu"
    audit_cpu.mkdir()
    audit_gpu.mkdir()
    W_eye = np.eye(64).tolist()
    base_rec = {
        "n_components": 64,
        "n_samples": 785328,
        "n_iter": 100,
        "max_iter": 100,
        "fit_time_s": 10.0,
        "ll_final": -100.0,
        "W": W_eye,
        "device": "cpu",
    }
    (audit_gpu / "amica_python_jax_chunked_sub-01_seed0_result.json").write_text(
        json.dumps({**base_rec, "implementation": "amica_python_jax_chunked", "device": "gpu", "package_version": "0.3.0"})
    )
    (audit_cpu / "amica_python_jax_sub-01_seed0_result.json").write_text(
        json.dumps({**base_rec, "implementation": "amica_python_jax", "package_version": "0.3.0"})
    )
    (audit_cpu / "scott_huberty_torch_sub-01_seed0_result.json").write_text(
        json.dumps({**base_rec, "implementation": "scott_huberty_torch"})  # no version -> version not recorded
    )
    (audit_cpu / "pyamica_torch_sub-01_seed0_result.json").write_text(
        json.dumps({**base_rec, "implementation": "pyamica_torch", "package_version": "0.3.0"})
    )
    (audit_cpu / "pamica_torch_sub-01_seed0_result.json").write_text(
        json.dumps({**base_rec, "implementation": "pamica_torch", "pamica_version": "0.3.1"})
    )
    (audit_cpu / "fortran_amica17_sub-01_seed0_result.json").write_text(
        json.dumps({**base_rec, "implementation": "fortran_amica17", "package_version": "1.7"})
    )
    orig_cpu = mod.FIXED_WORKLOAD_CPU_ROOT
    orig_gpu = mod.RUNTIME_GPU_ROOTS
    try:
        mod.FIXED_WORKLOAD_CPU_ROOT = audit_cpu
        mod.RUNTIME_GPU_ROOTS = {100: audit_gpu}
        with warnings.catch_warnings(record=True) as audit_warns:
            warnings.simplefilter("always")
            df = mod.load_fixed_workload_runtime_audit(write_output=False)
    finally:
        mod.FIXED_WORKLOAD_CPU_ROOT = orig_cpu
        mod.RUNTIME_GPU_ROOTS = orig_gpu

    by_impl = df.set_index("implementation")["display"].to_dict()
    assert by_impl["pamica_torch"] == "pAMICA 0.3.1"
    assert "version not recorded" in by_impl["scott_huberty_torch"].lower()
    assert by_impl["pyamica_torch"] == "PyAMICA 0.3.0"
    assert any("0.3.1" in str(w.message) and "0.4.1.dev2" in str(w.message) for w in audit_warns)


def test_item9_comparator_runners_record_version_and_commit(tmp_path, monkeypatch):
    """Item 9: Every comparator runner must record package version and commit (or Fortran sha256) in result JSON."""
    import importlib.util
    import json
    import sys
    import types
    from pathlib import Path

    import amica_python

    repo_root = Path(amica_python.__file__).resolve().parents[1]
    runners_dir = repo_root / "benchmark" / "comparator" / "runners"
    if str(runners_dir) not in sys.path:
        sys.path.insert(0, str(runners_dir))

    npz_path = tmp_path / "x.npz"
    np.savez(npz_path, X=np.random.default_rng(0).standard_normal((3, 50)))
    cfg_json = json.dumps({"max_iter": 2, "n_mix": 3, "lrate": 0.1, "seed": 0})

    def _load_runner(filename: str):
        p = runners_dir / filename
        spec = importlib.util.spec_from_file_location(f"_test_{p.stem}", p)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m

    import _common

    # Provide deterministic package_identity when mocking packages without real git metadata
    assert hasattr(_common, "package_identity"), "_common.py must define package_identity()"

    # Fake torch module (CPU) for the 3 PyTorch runners
    class _FakeTensor:
        def __init__(self, arr):
            self._arr = np.asarray(arr, dtype=np.float64)

        def to(self, device):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self._arr

    fake_torch = types.ModuleType("torch")
    fake_torch.Tensor = _FakeTensor
    fake_torch.float64 = "float64"
    fake_torch.from_numpy = lambda a: _FakeTensor(a)
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setenv("TORCH_DEVICE", "cpu")

    # 1) run_pyamica.py
    fake_pyamica = types.ModuleType("pyamica")

    class _FakePyAmica:
        def __init__(self, **kw):
            self.n_components = kw["n_components"]

        def fit(self, Xt):
            self.W_ = [_FakeTensor(np.eye(self.n_components))]
            self.LL_ = _FakeTensor(np.array([-1.0, -0.5]))

    fake_pyamica.AMICA = _FakePyAmica
    monkeypatch.setitem(sys.modules, "pyamica", fake_pyamica)
    out_pya = tmp_path / "pyamica.json"
    monkeypatch.setattr(sys, "argv", ["run_pyamica.py", "--input", str(npz_path), "--output", str(out_pya), "--config", cfg_json])
    _load_runner("run_pyamica.py").main()
    rec_pya = json.loads(out_pya.read_text())
    assert "package_version" in rec_pya and "package_commit" in rec_pya, f"run_pyamica missing version/commit keys: {rec_pya.keys()}"

    # 2) run_scott_huberty.py
    fake_amica = types.ModuleType("amica")

    class _FakeScottAmica:
        def __init__(self, **kw):
            self.n_components = kw["n_components"]

        def fit(self, Xt):
            self.components_ = np.eye(self.n_components)
            self.ll_ = np.array([-1.0, -0.5])
            self.n_iter_ = 2

    fake_amica.AMICA = _FakeScottAmica
    monkeypatch.setitem(sys.modules, "amica", fake_amica)
    out_scott = tmp_path / "scott.json"
    monkeypatch.setattr(sys, "argv", ["run_scott_huberty.py", "--input", str(npz_path), "--output", str(out_scott), "--config", cfg_json])
    _load_runner("run_scott_huberty.py").main()
    rec_scott = json.loads(out_scott.read_text())
    assert "package_version" in rec_scott and "package_commit" in rec_scott, f"run_scott_huberty missing version/commit keys: {rec_scott.keys()}"

    # 3) run_pamica.py
    fake_pamica = types.ModuleType("pamica")

    class _FakePAmica:
        def __init__(self, **kw):
            pass

        def fit(self, X, **kw):
            self._c = X.shape[0]
            self.ll_history_ = np.array([-1.0, -0.5])
            self.final_ll_ = -0.5
            self.stop_reason_ = "max_iter"
            self.converged_ = True

        def get_unmixing_matrix(self, model_idx=0):
            return np.eye(self._c)

    fake_pamica.AMICA = _FakePAmica
    monkeypatch.setitem(sys.modules, "pamica", fake_pamica)
    out_pam = tmp_path / "pamica.json"
    monkeypatch.setattr(sys, "argv", ["run_pamica.py", "--input", str(npz_path), "--output", str(out_pam), "--config", cfg_json])
    _load_runner("run_pamica.py").main()
    rec_pam = json.loads(out_pam.read_text())
    assert "pamica_version" in rec_pam and "package_version" in rec_pam and "package_commit" in rec_pam, (
        f"run_pamica missing version/commit keys: {rec_pam.keys()}"
    )

    # 4) run_amica_python.py
    out_jam = tmp_path / "jamica.json"
    monkeypatch.setenv("JAMICA_NO_JAX", "1")
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setattr(sys, "argv", ["run_amica_python.py", "--input", str(npz_path), "--output", str(out_jam), "--config", cfg_json])
    _load_runner("run_amica_python.py").main()
    rec_jam = json.loads(out_jam.read_text())
    assert "package_version" in rec_jam and "package_commit" in rec_jam, f"run_amica_python missing version/commit keys: {rec_jam.keys()}"
    assert rec_jam["package_version"] is not None

    # 5) run_fortran.py
    fake_bin = tmp_path / "amica17"
    fake_bin.write_bytes(b"fake-fortran-binary-content")
    monkeypatch.setenv("AMICA17_BIN", str(fake_bin))
    monkeypatch.delenv("AMICA17_SHA_EXPECTED", raising=False)
    rf = _load_runner("run_fortran.py")

    class _FakeCP:
        returncode = 0
        stdout = ""
        stderr = "Maximum resident set size (kbytes): 1024\n"

    monkeypatch.setattr(rf.subprocess, "run", lambda *a, **k: _FakeCP())
    monkeypatch.setattr(rf.fio, "read_fortran_results", lambda *a, **k: {"W": np.eye(3), "LL_clean": [-1.0, -0.5]})
    out_fort = tmp_path / "fortran.json"
    monkeypatch.setattr(sys, "argv", ["run_fortran.py", "--input", str(npz_path), "--output", str(out_fort), "--config", cfg_json])
    rf.main()
    rec_fort = json.loads(out_fort.read_text())
    assert rec_fort.get("fortran_sha256") is not None and len(rec_fort["fortran_sha256"]) == 64
    assert rec_fort.get("package_version") == "1.7"
    assert rec_fort.get("package_commit") == rec_fort["fortran_sha256"]



def test_metrics_docstring_no_false_bias_claim():
    """Metrics docstring cleanup: remove false claim that bias is reported alongside point estimate."""
    from amica_python.benchmark import metrics

    normalized_doc = " ".join((metrics.__doc__ or "").split())
    assert "Bias is reported alongside the point estimate" not in normalized_doc, (
        "metrics.py docstring still falsely claims 'Bias is reported alongside the point estimate'"
    )


@pytest.mark.parametrize(
    "runner_name",
    ["run_pyamica.py", "run_pamica.py", "run_scott_huberty.py", "run_amica_python.py"],
)
def test_gpu_runners_sync_before_perf_counter_end(runner_name, tmp_path, monkeypatch):
    """GPU runners must call torch.cuda.synchronize() / jax.block_until_ready() BEFORE capturing end perf_counter()."""
    import importlib.util
    import json
    import sys
    import types
    from pathlib import Path

    import amica_python

    repo_root = Path(amica_python.__file__).resolve().parents[1]
    runners_dir = repo_root / "benchmark" / "comparator" / "runners"
    if str(runners_dir) not in sys.path:
        sys.path.insert(0, str(runners_dir))

    npz_path = tmp_path / "x.npz"
    np.savez(npz_path, X=np.random.default_rng(0).standard_normal((3, 50)))
    out_path = tmp_path / f"{runner_name}.json"
    cfg_json = json.dumps({"max_iter": 2, "n_mix": 3, "lrate": 0.1, "seed": 0})

    events: list[str] = []
    perf_calls = {"n": 0}

    def fake_perf_counter():
        perf_calls["n"] += 1
        if perf_calls["n"] == 1:
            events.append("perf_counter_start")
            return 100.0
        events.append("perf_counter_end")
        return 101.25

    monkeypatch.setenv("AMICA_NVML_CROSSCHECK", "0")
    monkeypatch.setattr(
        sys,
        "argv",
        [runner_name, "--input", str(npz_path), "--output", str(out_path), "--config", cfg_json],
    )

    p = runners_dir / runner_name
    spec = importlib.util.spec_from_file_location(f"_test_sync_{p.stem}", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod.time, "perf_counter", fake_perf_counter)

    if runner_name == "run_amica_python.py":
        monkeypatch.setenv("JAMICA_NO_JAX", "0")
        monkeypatch.setenv("JAX_PLATFORMS", "cuda")
        monkeypatch.setattr(mod, "configure_and_verify_backend", lambda b, d: ("gpu", "cuda:0"))
        monkeypatch.setattr(
            mod,
            "collect_jamica_provenance",
            lambda **kw: {
                "requested_chunk_size": None,
                "effective_chunk_size": None,
                "jamica_version": "0.3.0",
                "jamica_commit": "deadbeef",
            },
        )
        fake_jax = types.ModuleType("jax")

        def fake_block_until_ready(x):
            events.append("block_until_ready")
            return x

        fake_jax.block_until_ready = fake_block_until_ready
        fake_jax.devices = lambda: []
        monkeypatch.setitem(sys.modules, "jax", fake_jax)

        fake_jamica = types.ModuleType("jamica")

        class _FakeConfig:
            def __init__(self, **kw):
                self.kw = kw

        class _FakeAmica:
            def __init__(self, config, random_state=0):
                self.config = config

            def fit(self, X):
                events.append("fit")
                return types.SimpleNamespace(
                    unmixing_matrix_white_=np.eye(X.shape[0]),
                    log_likelihood=np.array([-1.0, -0.5]),
                    n_iter=2,
                )

        fake_jamica.AmicaConfig = _FakeConfig
        fake_jamica.Amica = _FakeAmica
        monkeypatch.setitem(sys.modules, "jamica", fake_jamica)

        mod.main()
        assert events == ["perf_counter_start", "fit", "block_until_ready", "perf_counter_end"], (
            f"{runner_name} call order was {events!r}; expected block_until_ready BEFORE perf_counter_end"
        )
        return

    # CUDA PyTorch runners: run_pyamica.py, run_pamica.py, run_scott_huberty.py
    class _FakeTensor:
        def __init__(self, arr):
            self._arr = np.asarray(arr, dtype=np.float64)

        def to(self, device):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self._arr

    fake_torch = types.ModuleType("torch")
    fake_torch.Tensor = _FakeTensor
    fake_torch.float64 = "float64"
    fake_torch.from_numpy = lambda a: _FakeTensor(a)
    fake_torch.cuda = types.SimpleNamespace(
        is_available=lambda: True,
        reset_peak_memory_stats=lambda: None,
        synchronize=lambda: events.append("sync"),
        max_memory_allocated=lambda: 1024**3,
        max_memory_reserved=lambda: 2 * 1024**3,
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setenv("TORCH_DEVICE", "cuda")

    if runner_name == "run_pyamica.py":
        fake_pkg = types.ModuleType("pyamica")

        class _FakeModel:
            def __init__(self, **kw):
                self.n_components = kw["n_components"]

            def fit(self, Xt):
                events.append("fit")
                self.W_ = [_FakeTensor(np.eye(self.n_components))]
                self.LL_ = _FakeTensor(np.array([-1.0, -0.5]))

        fake_pkg.AMICA = _FakeModel
        monkeypatch.setitem(sys.modules, "pyamica", fake_pkg)
    elif runner_name == "run_pamica.py":
        fake_pkg = types.ModuleType("pamica")

        class _FakeModel:
            def __init__(self, **kw):
                pass

            def fit(self, X, **kw):
                events.append("fit")
                self._c = X.shape[0]
                self.ll_history_ = np.array([-1.0, -0.5])
                self.final_ll_ = -0.5
                self.stop_reason_ = "max_iter"
                self.converged_ = True

            def get_unmixing_matrix(self, model_idx=0):
                return np.eye(self._c)

        fake_pkg.AMICA = _FakeModel
        monkeypatch.setitem(sys.modules, "pamica", fake_pkg)
    elif runner_name == "run_scott_huberty.py":
        fake_pkg = types.ModuleType("amica")

        class _FakeModel:
            def __init__(self, **kw):
                self.n_components = kw["n_components"]

            def fit(self, Xt):
                events.append("fit")
                self.components_ = np.eye(self.n_components)
                self.ll_ = np.array([-1.0, -0.5])
                self.n_iter_ = 2

        fake_pkg.AMICA = _FakeModel
        monkeypatch.setitem(sys.modules, "amica", fake_pkg)

    mod.main()
    assert "fit" in events and "sync" in events and "perf_counter_end" in events, f"Missing events: {events!r}"
    fit_idx = events.index("fit")
    sync_idx = events.index("sync")
    end_idx = events.index("perf_counter_end")
    assert fit_idx < sync_idx < end_idx, (
        f"{runner_name} call order was {events!r}; expected torch.cuda.synchronize() AFTER fit and BEFORE perf_counter_end"
    )


def test_package_identity_guards(tmp_path, monkeypatch):
    """package_identity() must skip site-packages git walk-up, check toplevel containment & dirty state, and guard AMICA_SRC."""
    import subprocess
    import sys
    import types
    from pathlib import Path

    import amica_python

    repo_root = Path(amica_python.__file__).resolve().parents[1]
    runners_dir = repo_root / "benchmark" / "comparator" / "runners"
    if str(runners_dir) not in sys.path:
        sys.path.insert(0, str(runners_dir))
    import _common

    def _init_git_repo(repo_dir: Path, rel_file: str, content: str = "x = 1\n") -> str:
        repo_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "-C", str(repo_dir), "init", "-q"], check=True)
        subprocess.run(["git", "-C", str(repo_dir), "config", "user.email", "test@example.com"], check=True)
        subprocess.run(["git", "-C", str(repo_dir), "config", "user.name", "Test User"], check=True)
        target = repo_dir / rel_file
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        subprocess.run(["git", "-C", str(repo_dir), "add", rel_file], check=True)
        subprocess.run(["git", "-C", str(repo_dir), "commit", "-q", "-m", "init"], check=True)
        return subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()

    # (a) Fake package inside <tmp_git_repo>/.venv/lib/python3.11/site-packages/fakepkg/__init__.py
    #     Must NOT pick up <tmp_git_repo>'s HEAD!
    host_repo = tmp_path / "host_repo"
    host_sha = _init_git_repo(host_repo, "README.md", "host repo\n")
    site_pkg_init = host_repo / ".venv" / "lib" / "python3.11" / "site-packages" / "fakepkg_b05" / "__init__.py"
    site_pkg_init.parent.mkdir(parents=True, exist_ok=True)
    site_pkg_init.write_text("__version__ = '0.0.9'\n", encoding="utf-8")
    fake_site_mod = types.ModuleType("fakepkg_b05")
    fake_site_mod.__file__ = str(site_pkg_init)
    fake_site_mod.__version__ = "0.0.9"
    monkeypatch.setitem(sys.modules, "fakepkg_b05", fake_site_mod)

    id_site = _common.package_identity("fakepkg_b05_nonexistent_dist", module_name="fakepkg_b05")
    assert id_site["package_version"] == "0.0.9"
    assert id_site["package_commit"] is None, (
        f"site-packages module leaked host repo HEAD {host_sha!r}: got {id_site!r}"
    )

    # (b) Editable source checkout in its own git repo: clean -> dirty=False, modified -> dirty=True
    edit_repo = tmp_path / "editable_pkg_repo"
    edit_sha = _init_git_repo(edit_repo, "editpkg_b05/__init__.py", "__version__ = '1.2.3'\n")
    edit_init = edit_repo / "editpkg_b05" / "__init__.py"
    fake_edit_mod = types.ModuleType("editpkg_b05")
    fake_edit_mod.__file__ = str(edit_init)
    fake_edit_mod.__version__ = "1.2.3"
    monkeypatch.setitem(sys.modules, "editpkg_b05", fake_edit_mod)

    id_clean = _common.package_identity("editpkg_b05_nonexistent_dist", module_name="editpkg_b05")
    assert id_clean["package_commit"] == edit_sha, f"Expected editable repo SHA {edit_sha!r}, got {id_clean!r}"
    assert id_clean.get("package_commit_dirty") is False, f"Expected package_commit_dirty=False, got {id_clean!r}"

    # Dirty the editable repo
    edit_init.write_text("__version__ = '1.2.3'\n# dirty edit\n", encoding="utf-8")
    id_dirty = _common.package_identity("editpkg_b05_nonexistent_dist", module_name="editpkg_b05")
    assert id_dirty["package_commit"] == edit_sha
    assert id_dirty.get("package_commit_dirty") is True, f"Expected package_commit_dirty=True, got {id_dirty!r}"

    # (c) AMICA_SRC pointing to a DIFFERENT repo than where jamica.__file__ resolves ->
    #     AMICA_SRC must NOT be used, and ignore reason must be recorded.
    other_amica_src = tmp_path / "other_amica_src"
    other_sha = _init_git_repo(other_amica_src, "jamica/__init__.py", "__version__ = '9.9.9'\n")
    real_jamica_site = host_repo / ".venv" / "lib" / "python3.11" / "site-packages" / "jamica" / "__init__.py"
    real_jamica_site.parent.mkdir(parents=True, exist_ok=True)
    real_jamica_site.write_text("__version__ = '0.3.0'\n", encoding="utf-8")
    fake_jamica_mod = types.ModuleType("jamica")
    fake_jamica_mod.__file__ = str(real_jamica_site)
    fake_jamica_mod.__version__ = "0.3.0"
    monkeypatch.setitem(sys.modules, "jamica", fake_jamica_mod)
    monkeypatch.setenv("AMICA_SRC", str(other_amica_src))

    id_mismatch = _common.package_identity("jamica_nonexistent_dist", module_name="jamica")
    assert id_mismatch["package_commit"] != other_sha, (
        f"AMICA_SRC commit {other_sha!r} was erroneously used even though jamica.__file__ resolved outside AMICA_SRC: {id_mismatch!r}"
    )
    assert id_mismatch["package_commit"] is None
    assert id_mismatch.get("amica_src_ignored_reason"), (
        f"Expected amica_src_ignored_reason when AMICA_SRC does not contain jamica.__file__, got {id_mismatch!r}"
    )









