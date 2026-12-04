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
        def __init__(self, pca_mat):
            self.n_components_ = n_comp
            self.n_iter_ = 10
            self.pca_components_ = pca_mat
            self.unmixing_matrix_ = unmix
            self.pre_whitener_ = np.ones((n_ch, 1))
            self.pca_mean_ = np.zeros(n_ch)

        def get_sources(self, r):
            src_info = mne.create_info([f"ICA{i:03d}" for i in range(n_comp)], 250.0, "misc")
            return mne.io.RawArray(S_fixed, src_info, verbose="ERROR")

        def get_components(self):
            return np.eye(n_ch, n_comp)

        def apply(self, r, verbose=False):
            return r

    ica_orig = _MockICA(pca_basis)
    ica_perm = _MockICA(pca_basis[:, perm])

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
        return (_MockICA(pca_basis) if r is raw else _MockICA(pca_basis[:, perm])), 0.01, {"tol": 1e-4}

    monkeypatch.setattr(comparators, "fit_mne_ica", fake_fit_mne_ica)
    df_orig = comparators.run_tolerance_sweep(raw, "picard", n_components=n_comp, tols=(1e-4,), max_iter=100)
    df_perm = comparators.run_tolerance_sweep(raw_perm, "picard", n_components=n_comp, tols=(1e-4,), max_iter=100)
    r1 = float(df_orig.loc[0, "remnant_pmi_percent"])
    r2 = float(df_perm.loc[0, "remnant_pmi_percent"])
    assert np.isclose(r1, r2, rtol=1e-9, atol=1e-9), (
        f"comparators.run_tolerance_sweep remnant_pmi_percent changed under channel permutation: {r1} vs {r2}"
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
    """Item 9: Comparator version labels in make_main_figures.py must load from pins.toml with no stale 0.3.1/0.1.1 strings."""
    import importlib.util
    import sys
    import tomllib
    from pathlib import Path

    # Resolve repo root from this test file (or PYTHONPATH override when run against fe3f8c7)
    import amica_python

    repo_root = Path(amica_python.__file__).resolve().parents[1]
    fig_dir = repo_root / "scripts" / "paper" / "figures"
    fig_py = fig_dir / "make_main_figures.py"
    pins_path = repo_root / "benchmark" / "cc_benchmark" / "pins.toml"

    src = fig_py.read_text(encoding="utf-8")
    for stale in ("pAMICA 0.3.1", "pAMICA\\n0.3.1", "amica-python 0.1.1", "AMICA-Python\\n0.1.1"):
        assert stale not in src, f"Stale hardcoded comparator version label {stale!r} still in {fig_py}"

    # Import make_main_figures cleanly and verify dynamic resolution against pins.toml
    if str(fig_dir) not in sys.path:
        sys.path.insert(0, str(fig_dir))
    spec = importlib.util.spec_from_file_location("_make_main_figures_test", fig_py)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    assert hasattr(mod, "load_comparator_version_labels"), (
        "make_main_figures.py must define load_comparator_version_labels(pins_path=...)"
    )
    labels = mod.load_comparator_version_labels(pins_path)
    pins = tomllib.loads(pins_path.read_text(encoding="utf-8"))
    pkg_index = {}
    for venv in pins.get("venv", []):
        for pkg in venv.get("packages", []):
            pkg_index[pkg["name"]] = (pkg, venv)

    pam_pkg, pam_venv = pkg_index["pamica"]
    scott_pkg, _ = pkg_index["amica-python"]
    pya_pkg, _ = pkg_index["pyamica"]

    assert labels["pamica"]["version"] == pam_venv["tag"] == "0.4.1.dev2"
    assert labels["pamica"]["commit_short"] == pam_pkg["commit"][:7] == "d2edec8"
    assert labels["pamica"]["display"] == "pAMICA 0.4.1.dev2"
    assert labels["scott_huberty"]["version"] == scott_pkg["version"] == "0.1.2"
    assert labels["scott_huberty"]["commit_short"] == scott_pkg["commit"][:7] == "e15e158"
    assert labels["scott_huberty"]["display"] == "Scott–Huberty amica-python 0.1.2"
    assert labels["pyamica"]["version"] == pya_pkg["version"] == "0.3.0"
    assert labels["pyamica"]["commit_short"] == pya_pkg["commit"][:7] == "a8a4d7e"

    # Prove labels are read dynamically from pins.toml (not hardcoded)
    custom_pins = tmp_path / "pins.toml"
    custom_pins.write_text(
        pins_path.read_text(encoding="utf-8")
        .replace('tag = "0.4.1.dev2"', 'tag = "9.9.9"')
        .replace('version = "0.1.2"', 'version = "8.8.8"'),
        encoding="utf-8",
    )
    custom_labels = mod.load_comparator_version_labels(custom_pins)
    assert custom_labels["pamica"]["display"] == "pAMICA 9.9.9"
    assert custom_labels["scott_huberty"]["display"] == "Scott–Huberty amica-python 8.8.8"


def test_item8_metrics_docstring_no_false_bias_claim():
    """Metrics docstring cleanup: remove false claim that bias is reported alongside point estimate."""
    from amica_python.benchmark import metrics

    normalized_doc = " ".join((metrics.__doc__ or "").split())
    assert "Bias is reported alongside the point estimate" not in normalized_doc, (
        "metrics.py docstring still falsely claims 'Bias is reported alongside the point estimate'"
    )







