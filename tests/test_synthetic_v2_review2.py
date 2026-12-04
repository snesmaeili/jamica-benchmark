"""Regression tests for PR C — Synthetic Ground Truth v2 (Review 2).

Every S1/S2 finding fixed in PR C has a dedicated regression test here that
was verified to FAIL on origin/main (d13100a) before the fix and PASS after.
All tests are self-contained and run offline without downloading the 1.6 GB
MNE sample dataset.
"""
from __future__ import annotations

import json
import os
import re
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace

import mne
import numpy as np
import pandas as pd
import pytest
import scipy.stats as stats

REPO = Path(__file__).resolve().parents[1]
SYNTH_DIR = REPO / "benchmark" / "mne_synthetic"
if str(SYNTH_DIR) not in sys.path:
    sys.path.insert(0, str(SYNTH_DIR))
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def _make_eeg_raw_with_montage(n_samples: int = 2000, sfreq: float = 250.0, seed: int = 0):
    """Create a realistic EEG-only MNE Raw with 3D standard electrode positions."""
    ch_names = [
        "Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8",
        "T7", "C3", "Cz", "C4", "T8",
        "P7", "P3", "Pz", "P4", "P8", "O1", "O2",
    ]
    info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types="eeg")
    montage = mne.channels.make_standard_montage("standard_1020")
    info.set_montage(montage, verbose=False)
    rng = np.random.default_rng(seed)
    data = rng.standard_normal((len(ch_names), n_samples)) * 1e-5
    raw = mne.io.RawArray(data, info, verbose=False)
    return raw


# ---------------------------------------------------------------------------
# R2-01 (S1): Real EEG-projected ECG artifact, loud failure on artifact error,
#             and v1 configs restricted to the 3 distinct conditions (D6)
# ---------------------------------------------------------------------------

def test_r2_01_eeg_ecg_artifact_changes_eeg_data_and_fails_loudly():
    import generate_synthetic_raw as gsr

    assert hasattr(gsr, "add_eeg_ecg_artifact"), (
        "generate_synthetic_raw must provide add_eeg_ecg_artifact for EEG-only Raw"
    )
    raw_base = _make_eeg_raw_with_montage(n_samples=3000, sfreq=250.0, seed=11)
    raw_ecg = raw_base.copy()
    info_ecg = gsr.add_eeg_ecg_artifact(raw_ecg, random_state=101, peak_uV=25.0)
    delta = raw_ecg.get_data() - raw_base.get_data()
    rms_uV = float(np.sqrt(np.mean(delta ** 2)) * 1e6)
    assert not np.array_equal(raw_ecg.get_data(), raw_base.get_data())
    assert rms_uV > 0.2, f"ECG RMS delta too small: {rms_uV:.4f} uV"
    assert info_ecg["ecg_rms_uV"] > 0.2

    # Missing electrode positions must raise loudly, never silently pass.
    bad_info = mne.create_info(["E1", "E2", "E3", "E4"], sfreq=250.0, ch_types="eeg")
    bad_raw = mne.io.RawArray(np.zeros((4, 1000)), bad_info, verbose=False)
    with pytest.raises((RuntimeError, ValueError)):
        gsr.add_eeg_ecg_artifact(bad_raw, random_state=101)

    # Source must NOT silently swallow add_eog / add_ecg exceptions.
    src = (SYNTH_DIR / "generate_synthetic_raw.py").read_text(encoding="utf-8")
    assert "add_eog failed:" not in src
    assert "add_ecg failed:" not in src


def test_r2_01_ecg_topography_is_far_field_linear_and_avg_referenced():
    import generate_synthetic_raw as gsr

    raw_base = _make_eeg_raw_with_montage(n_samples=3000, sfreq=250.0, seed=21)
    raw_ecg = raw_base.copy()
    info_ecg = gsr.add_eeg_ecg_artifact(raw_ecg, random_state=101, peak_uV=25.0)

    assert info_ecg["ecg_method"] == "far_field_linear"
    axis = np.asarray(info_ecg["ecg_cardiac_axis_ras"], dtype=np.float64)
    assert axis.shape == (3,) and np.isclose(np.linalg.norm(axis), 1.0, atol=1e-12)
    assert np.allclose(axis, gsr.CARDIAC_FAR_FIELD_AXIS_RAS, atol=1e-12)

    # Extract spatial topography directly from injected EEG delta (rank-1 field)
    delta = raw_ecg.get_data() - raw_base.get_data()
    assert np.isclose(np.max(np.abs(delta)) * 1e6, 25.0, atol=1e-6)
    # Average-referenced at every time point
    assert float(np.max(np.abs(delta.mean(axis=0)))) < 1e-18

    u, s, _ = np.linalg.svd(delta, full_matrices=False)
    # Strictly rank-1 spatial topography
    assert s[1] / s[0] < 1e-12
    topo = u[:, 0]
    assert abs(float(topo.mean())) < 1e-12

    # Linear fit against 3D electrode coordinates [x, y, z, 1] must achieve R^2 > 0.9999
    eeg_picks = mne.pick_types(raw_ecg.info, meg=False, eeg=True, exclude="bads")
    locs = np.array([raw_ecg.info["chs"][p]["loc"][:3] for p in eeg_picks], dtype=np.float64)
    X_design = np.column_stack([locs, np.ones(len(locs), dtype=np.float64)])
    coef, *_ = np.linalg.lstsq(X_design, topo, rcond=None)
    pred = X_design @ coef
    ss_res = float(np.sum((topo - pred) ** 2))
    ss_tot = float(np.sum((topo - topo.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot
    assert r2 > 0.9999, f"Expected linear far-field ECG topography R^2 > 0.9999, got {r2:.8f}"

    # Verify reported unit-peak topography also matches linear model and zero-mean
    reported_topo = np.asarray(info_ecg["ecg_topography_unit_peak"], dtype=np.float64)
    assert abs(float(reported_topo.mean())) < 1e-12
    assert np.isclose(np.max(np.abs(reported_topo)), 1.0, atol=1e-12)


def test_r2_01_d6_v1_configs_have_only_3_distinct_conditions():
    for name in (
        "benchmark_v1.json",
        "benchmark_v1_mixed.json",
        "benchmark_v1_lap_amica10k.json",
        "benchmark_v1_mixed_amica10k.json",
    ):
        cfg = json.loads((SYNTH_DIR / "configs" / name).read_text(encoding="utf-8"))
        cond_ids = [c["id"] for c in cfg["conditions"]]
        assert cond_ids == ["clean", "noise", "noise_eog"], (
            f"{name} must keep only the 3 distinct v1 conditions, got {cond_ids}"
        )


# ---------------------------------------------------------------------------
# R2-02 (S1): _run_infomax and run_figure2_topography must never mutate w0
#             and must assert w0 immutability & orthogonality
# ---------------------------------------------------------------------------

def test_r2_02_run_infomax_does_not_mutate_w0_and_run_guards_w0():
    import run_figure2_topography as f2

    rng = np.random.default_rng(7)
    n_ch, n_comp, n_t = 6, 4, 2000
    A = rng.standard_normal((n_ch, n_comp))
    S = rng.laplace(size=(n_comp, n_t))
    _, whitener, dewhitener, x_white, _ = f2.common_whitening(A @ S, n_comp)
    w0 = f2.common_initial_weights(n_comp, seed=42)
    w0_ref = w0.copy()

    f2._run_infomax(
        x_white,
        w0,
        whitener,
        dewhitener,
        max_iter=5,
        w_change=1e-7,
        n_small_angle=20,
    )
    assert np.array_equal(w0, w0_ref), "_run_infomax mutated caller w0 in place!"

    src = (SYNTH_DIR / "run_figure2_topography.py").read_text(encoding="utf-8")
    assert "array_equal(w0, w0_ref)" in src or "np.array_equal(w0, w0_ref)" in src


# ---------------------------------------------------------------------------
# R2-04 (S1): v2 Gaussian-copula waveforms (target kurtosis/skew, sub-Gaussian
#             ar1, skewed exponential, <=1 near-Gaussian) + calibrated noise_scale/SNR
# ---------------------------------------------------------------------------

def test_r2_04_v2_copula_waveforms_preserve_kurtosis_skew_and_identifiability():
    import generate_synthetic_raw as gsr

    v2_cfg = json.loads((SYNTH_DIR / "configs" / "benchmark_v2.json").read_text(encoding="utf-8"))
    wf_cfg = v2_cfg["sources"]["waveform"]
    assert wf_cfg.get("marginal_matching") == "gaussian_copula"

    sfreq_sim = 600.0
    sfreq_final = 250.0
    duration_s = 60.0
    n_sim = int(round(duration_s * sfreq_sim))
    n_true = int(v2_cfg["sources"]["n_true"])

    src_Am, spec_list = gsr._build_source_waveforms(
        n_true=n_true,
        n_samples_sim=n_sim,
        sfreq_sim=sfreq_sim,
        bandpass_hz=wf_cfg["bandpass_hz"],
        amplitude_nAm=wf_cfg["amplitude_nAm"],
        seed=101,
        waveform_cfg=wf_cfg,
    )
    # Apply the exact downstream resample + 1 Hz HP that produces S_true
    S_res = mne.filter.resample(
        src_Am / 1e-9, up=sfreq_final, down=sfreq_sim, npad="auto", verbose=False
    )
    S_post = mne.filter.filter_data(
        S_res.astype(np.float64), sfreq=sfreq_final, l_freq=1.0, h_freq=None, verbose=False
    )

    kurts = np.array([float(stats.kurtosis(S_post[i], fisher=True)) for i in range(n_true)])
    skews = np.array([float(stats.skew(S_post[i])) for i in range(n_true)])
    kinds = [s["kind"] for s in spec_list]

    # At most 1 near-Gaussian source (Comon's theorem)
    n_near_gauss = int(np.sum(np.abs(kurts) < 0.2))
    assert n_near_gauss <= 1, f"Found {n_near_gauss} near-Gaussian sources: {list(zip(kinds, kurts))}"

    by_kind: dict[str, list[tuple[float, float]]] = {}
    for k, ku, sk in zip(kinds, kurts, skews):
        by_kind.setdefault(k, []).append((ku, sk))

    assert np.median([x[0] for x in by_kind["laplacian"]]) > 1.5
    assert np.median([x[0] for x in by_kind["student_t"]]) > 3.0
    assert np.median([x[0] for x in by_kind["uniform"]]) < -0.8
    assert np.median([x[0] for x in by_kind["ar1"]]) < -0.8, "ar1 must be truly sub-Gaussian in v2"
    assert np.median([x[0] for x in by_kind["sinusoid"]]) < -1.0
    exp_key = "exponential_skewed" if "exponential_skewed" in by_kind else "exponential"
    assert exp_key in by_kind
    assert np.median([abs(x[1]) for x in by_kind[exp_key]]) > 1.2, "exponential must be truly skewed in v2"


def test_r2_04_calibrated_sensor_noise_reads_noise_scale_and_hits_target_snr():
    import generate_synthetic_raw as gsr

    assert hasattr(gsr, "add_calibrated_sensor_noise"), (
        "generate_synthetic_raw must provide add_calibrated_sensor_noise"
    )
    raw_clean = _make_eeg_raw_with_montage(n_samples=3000, sfreq=250.0, seed=5)
    raw_clean.set_eeg_reference("average", projection=False, verbose=False)

    # Target SNR = 10 dB with noise_scale=1.0
    raw_n1 = raw_clean.copy()
    info1 = gsr.add_calibrated_sensor_noise(
        raw_n1,
        iir_filter=[1.0, -0.5, 0.1],
        noise_scale=1.0,
        target_snr_db=10.0,
        random_state=101,
    )
    assert abs(info1["empirical_snr_db"] - 10.0) < 0.5

    # Doubling noise_scale must double noise RMS (~ -6 dB SNR shift)
    raw_n2 = raw_clean.copy()
    info2 = gsr.add_calibrated_sensor_noise(
        raw_n2,
        iir_filter=[1.0, -0.5, 0.1],
        noise_scale=2.0,
        target_snr_db=10.0,
        random_state=101,
    )
    assert np.isclose(info2["noise_rms_uV"], 2.0 * info1["noise_rms_uV"], rtol=1e-2)
    assert abs((info1["empirical_snr_db"] - info2["empirical_snr_db"]) - 6.0206) < 0.2

    # noise_scale=0.0 must add zero noise
    raw_n0 = raw_clean.copy()
    gsr.add_calibrated_sensor_noise(
        raw_n0,
        iir_filter=[1.0, -0.5, 0.1],
        noise_scale=0.0,
        target_snr_db=10.0,
        random_state=101,
    )
    assert np.array_equal(raw_n0.get_data(), raw_clean.get_data())


# ---------------------------------------------------------------------------
# R2-05 (S2): build_document logs actual n_components (not n_true) and
#             v2 artifact conditions allocate pca_n_components > n_true
# ---------------------------------------------------------------------------

def test_r2_05_build_document_logs_actual_n_components_and_v2_avoids_truncation():
    import run_one_synthetic as ros

    raw = _make_eeg_raw_with_montage(n_samples=200, sfreq=250.0, seed=1)
    gt_bundle = {
        "A_true": np.ones((len(raw.ch_names), 10)),
        "S_true": np.ones((10, 200)),
        "vertex_records": [{"hemi": "lh", "vertex_id": i, "src_col_index": i, "label_name": f"l{i}"} for i in range(10)],
        "source_waveform_spec": [{"kind": "laplacian", "params": {}}] * 10,
        "meta": {"config_relevant": {"preprocess": {"highpass_hz": 1.0}}},
        "raw_sha256": "deadbeef",
    }
    fake_ica = SimpleNamespace(n_components_=14)
    fit_summary = {
        "ica": fake_ica,
        "elapsed_s": 0.5,
        "n_iter_actual": 10,
        "max_iter": 100,
        "converged_before_cap": True,
        "n_components": 14,
        "fit_params": {},
    }
    doc = ros.build_document(
        raw=raw,
        gt_bundle=gt_bundle,
        condition_id="noise_eog",
        seed=101,
        method_tag="picard",
        method_cfg={"family": "comparator", "method": "picard"},
        fit_summary=fit_summary,
        ground_truth_block={"r_topo_median": 0.9},
        config_path=SYNTH_DIR / "configs" / "benchmark_v2.json",
        fingerprint="abc123",
    )
    assert doc["picard"]["n_components"] == 14, (
        f"Expected actual n_components=14, got {doc['picard']['n_components']}"
    )
    assert doc["_synthetic"]["n_true_sources"] == 10

    v2_cfg = json.loads((SYNTH_DIR / "configs" / "benchmark_v2.json").read_text(encoding="utf-8"))
    n_true = int(v2_cfg["sources"]["n_true"])
    for cond in v2_cfg["conditions"]:
        if cond.get("add_eog") or cond.get("add_ecg"):
            pca_n = int(cond.get("pca_n_components", v2_cfg["preprocess"]["pca_n_components"]))
            n_art = (2 if cond.get("add_eog") else 0) + (1 if cond.get("add_ecg") else 0)
            assert pca_n >= n_true + n_art, (
                f"v2 condition {cond['id']} has pca_n_components={pca_n} < n_true({n_true})+n_art({n_art})"
            )


# ---------------------------------------------------------------------------
# R2-06 (S2): Early-converged MNE Infomax reports true actual_n_iter and
#             converged_before_cap=True in run_one_synthetic.fit_comparator
# ---------------------------------------------------------------------------

def test_r2_06_infomax_early_convergence_reports_true_n_iter_and_converged():
    import run_one_synthetic as ros

    rng = np.random.default_rng(0)
    X = rng.laplace(size=(4, 4000))
    raw = mne.io.RawArray(X, mne.create_info(["E1", "E2", "E3", "E4"], 250.0, "eeg"), verbose=False)
    res = ros.fit_comparator(
        raw,
        method="infomax",
        method_cfg={"max_iter": 500, "w_change": 1e-3, "extended": True},
        n_components=4,
        random_state=0,
    )
    assert res["n_iter_actual"] < 500, f"Expected actual_n_iter < 500, got {res['n_iter_actual']}"
    assert res["converged_before_cap"] is True, "Early-converged Infomax falsely marked cap-hit"

    # Also verify MNE's "%8.8f" rounding boundary (e.g. 9.7e-8 printed as 0.00000010 == 1e-7)
    from run_figure2_topography import _infomax_stop_from_log
    actual, reason, _, _ = _infomax_stop_from_log(
        ["step 71 - lrate 0.000001, wchange 0.00000010, angledelta 79.2 deg"],
        max_iter=300,
        w_change=1e-7,
        anneal_deg=60.0,
        n_small_angle=20,
    )
    assert actual == 71 and reason == "extended Infomax weight-change criterion"


# ---------------------------------------------------------------------------
# R2-07 (S2): _run_amica blocks on JAX before stopping timer, and
#             method_configuration.csv includes device and threads columns
# ---------------------------------------------------------------------------

def test_r2_07_run_amica_blocks_jax_before_timer_and_config_csv_has_device_threads(tmp_path, monkeypatch):
    import figure2_topography_analysis as f2a
    import run_figure2_topography as f2

    # Behavioral check: _block_jax_result invokes jax.block_until_ready on JAX arrays
    called = []

    class _FakeJaxArr:
        def block_until_ready(self):
            return self

    import jax
    monkeypatch.setattr(jax, "block_until_ready", lambda x: called.append(x) or x)
    f2._block_jax_result(SimpleNamespace(unmixing_matrix_white_=_FakeJaxArr(), log_likelihood=None))
    assert len(called) == 1, "_block_jax_result must invoke jax.block_until_ready"

    src = (SYNTH_DIR / "run_figure2_topography.py").read_text(encoding="utf-8")
    m = re.search(r"def _run_amica\(.*?return a_sensor", src, re.S)
    assert m is not None
    body = m.group(0)
    idx_block = body.find("_block_jax_result")
    idx_stop = body.find("runtime = time.perf_counter() - started")
    assert idx_block != -1 and idx_block < idx_stop, (
        "_run_amica must call _block_jax_result before capturing runtime"
    )

    # Verify method_configuration.csv emits device and threads columns
    manifest = {
        "provenance": {"git_commit": "abc"},
        "shared_input": {
            "initialization_id": "w0",
            "n_components": 4,
            "whitening_strategy": "external",
            "input_data_hash": "h1",
            "whitener_hash": "h2",
            "initial_weights_hash": "h3",
        },
        "fits": {
            m_name: {
                "display_name": m_name,
                "software_package": "pkg",
                "software_version": "1.0",
                "configuration": {
                    "random_seed": 42,
                    "max_iter": 100,
                    "internal_whitening_enabled": False,
                    "stopping_parameter_name": "tol",
                    "stopping_parameter_value": 1e-6,
                    "secondary_stopping_parameters": {},
                },
                "outcome": {
                    "actual_n_iter": 10,
                    "runtime_seconds": 1.0,
                    "stopping_reason": "tol",
                    "hit_iteration_cap": False,
                    "converged_flag": True,
                    "device": "gpu" if m_name.startswith("amica") else "cpu",
                    "threads": 4,
                },
                "result_file": "dummy.npz",
                "notes": "",
            }
            for m_name in f2a.PRIMARY_METHODS
        },
    }
    df = f2a._configuration_rows(manifest)
    assert "device" in df.columns and "threads" in df.columns
    assert set(df.loc[df["method"].str.startswith("amica"), "device"]) == {"gpu"}
    assert (df["threads"] == 4).all()


# ---------------------------------------------------------------------------
# R2-08 (S2): Standardized 4-CPU allocation & thread env vars logged in _run
# ---------------------------------------------------------------------------

def test_r2_08_standardized_cpu_threads_and_run_thread_logging(monkeypatch):
    import run_one_synthetic as ros

    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    monkeypatch.setenv("MKL_NUM_THREADS", "4")
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "4")
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "4")

    raw = _make_eeg_raw_with_montage(n_samples=100, sfreq=250.0, seed=2)
    gt_bundle = {
        "A_true": np.ones((len(raw.ch_names), 4)),
        "S_true": np.ones((4, 100)),
        "vertex_records": [],
        "source_waveform_spec": [],
        "meta": {"config_relevant": {"preprocess": {"highpass_hz": 1.0}}},
        "raw_sha256": "abc",
    }
    fit_summary = {
        "ica": SimpleNamespace(n_components_=4),
        "elapsed_s": 0.1,
        "n_iter_actual": 5,
        "max_iter": 10,
        "converged_before_cap": True,
        "n_components": 4,
        "fit_params": {},
    }
    doc = ros.build_document(
        raw=raw,
        gt_bundle=gt_bundle,
        condition_id="clean",
        seed=101,
        method_tag="fastica",
        method_cfg={"family": "comparator", "method": "fastica"},
        fit_summary=fit_summary,
        ground_truth_block={},
        config_path=SYNTH_DIR / "configs" / "benchmark_v2.json",
        fingerprint="fp",
    )
    run_meta = doc["_run"]
    for key in ("omp_num_threads", "mkl_num_threads", "openblas_num_threads", "slurm_cpus_per_task"):
        assert run_meta.get(key) == "4", f"_run missing or wrong {key}: {run_meta}"

    # All kept synthetic submit scripts must use --cpus-per-task=4
    for sh in sorted(SYNTH_DIR.glob("submit_*_synthetic.sh")):
        txt = sh.read_text(encoding="utf-8")
        assert "--cpus-per-task=4" in txt, f"{sh.name} does not use --cpus-per-task=4"


# ---------------------------------------------------------------------------
# R2-09 (S2): fit_amica explicitly passes & logs dtype, num_mix, chunk_size
# ---------------------------------------------------------------------------

def test_r2_09_fit_amica_explicitly_passes_and_logs_dtype_num_mix_chunk_size(monkeypatch):
    import run_one_synthetic as ros
    import jamica

    captured = {}

    def fake_fit_ica(raw, *, n_components, max_iter, random_state, num_mix=None, fit_params=None, **kw):
        captured["num_mix"] = num_mix
        captured["fit_params"] = dict(fit_params or {})
        return SimpleNamespace(
            n_iter_=3,
            n_components_=n_components,
            amica_result_=SimpleNamespace(converged=True),
        )

    monkeypatch.setattr(jamica, "fit_ica", fake_fit_ica)
    from amica_python.benchmark import provenance as prov_mod

    monkeypatch.setattr(prov_mod, "configure_and_verify_backend", lambda b, d: ("cpu", "cpu"))
    monkeypatch.setattr(
        prov_mod,
        "collect_jamica_provenance",
        lambda **kw: {
            "requested_chunk_size": kw.get("requested_chunk_size"),
            "effective_chunk_size": kw.get("effective_chunk_size"),
            "jamica_version": "0.3.0",
        },
    )

    raw = _make_eeg_raw_with_montage(n_samples=200, sfreq=250.0, seed=3)
    res = ros.fit_amica(
        raw,
        backend="jax",
        device="cpu",
        n_components=4,
        max_iter=10,
        random_state=42,
        dtype="float64",
        num_mix=3,
        chunk_size=128,
    )
    assert captured["num_mix"] == 3
    assert captured["fit_params"].get("dtype") == "float64"
    assert captured["fit_params"].get("chunk_size") == 128
    assert res["fit_params"]["dtype"] == "float64"
    assert res["fit_params"]["num_mix"] == 3
    assert res["fit_params"]["chunk_size"] == 128


# ---------------------------------------------------------------------------
# R2-10 (S2): Centered subspace residual guard + cond_W_sub + X_observed MIR
# ---------------------------------------------------------------------------

def test_r2_10_mir_subspace_guard_centers_X_and_logs_cond_and_observed_mir():
    import score_ground_truth as sgt

    rng = np.random.default_rng(19)
    n_ch, n_comp, n_t = 10, 4, 2000
    A = rng.standard_normal((n_ch, n_comp))
    S = rng.laplace(size=(n_comp, n_t))
    W = np.linalg.pinv(A)

    X_base = A @ S
    Q, _ = np.linalg.qr(A, mode="complete")
    u_orth = Q[:, n_comp]
    # Pure DC shift in orthogonal complement has zero out-of-subspace variance
    X_affine = X_base + 2.5 * u_orth[:, None]

    res_base = sgt.mir_kbits_per_sec(X_base, W @ X_base, sfreq=250.0, W=W)
    res_aff = sgt.mir_kbits_per_sec(X_affine, W @ X_affine, sfreq=250.0, W=W)
    assert np.isclose(res_base["kbits_per_sec"], res_aff["kbits_per_sec"], rtol=1e-6, atol=1e-6)
    assert "cond_W_sub" in res_base and np.isfinite(res_base["cond_W_sub"])

    # Observed MIR on noisy sensor data via score_one_fit
    X_obs = X_base + 0.1 * rng.standard_normal((n_ch, n_t))
    scored = sgt.score_one_fit(A, A, S, W @ X_obs, W, sfreq=250.0, X_observed=X_obs)
    assert "mir_vs_truth_cond_W_sub" in scored and np.isfinite(scored["mir_vs_truth_cond_W_sub"])
    assert "mir_observed_kbits_s" in scored and np.isfinite(scored["mir_observed_kbits_s"])


# ---------------------------------------------------------------------------
# R2-11 (S2): amari_index never returns negative error; square matched in
#             rectangular score_one_fit; unit tests for matching & timecourses
# ---------------------------------------------------------------------------

def test_r2_11_amari_index_nonnegative_nan_on_dead_rows_and_rectangular_score():
    import score_ground_truth as sgt

    # Zero matrix or dead row must return nan (never negative error < 0.0!)
    assert np.isnan(sgt.amari_index(np.zeros((4, 4)), np.eye(4)))
    W_dead = np.eye(4)
    W_dead[0, :] = 0.0
    assert np.isnan(sgt.amari_index(W_dead, np.eye(4)))

    # Perfect permutation + sign + scale -> exactly 0.0
    rng = np.random.default_rng(123)
    A = rng.standard_normal((8, 4))
    perm = np.array([2, 0, 3, 1])
    W_perf = np.diag([2.0, -3.0, 0.5, -1.5]) @ np.linalg.pinv(A)[perm]
    assert np.isclose(sgt.amari_index(W_perf, A), 0.0, atol=1e-12)

    # Rectangular W_hat (n_comp=6 > n_true=4) with 4 perfect cortical rows + 2 extra artifact rows
    W_extra = np.vstack([W_perf, rng.standard_normal((2, 8))])
    A_hat_extra = np.hstack([A[:, perm], rng.standard_normal((8, 2))])
    S = rng.laplace(size=(4, 1000))
    S_hat = W_extra @ (A @ S)
    scored = sgt.score_one_fit(A, A_hat_extra, S, S_hat, W_extra, sfreq=250.0)
    assert np.isclose(scored["amari_index"], 0.0, atol=1e-10)
    assert np.allclose(scored["r_topo_abs"], 1.0, atol=1e-10)
    assert np.allclose(scored["r_source_abs"], 1.0, atol=1e-10)


# ---------------------------------------------------------------------------
# R2-12 (S4): Fixed sir_db = 10*log10(r^2/(1-r^2)) and clipped/prob-smoothed
#             symmetric_kl_pdf
# ---------------------------------------------------------------------------

def test_r2_12_sir_db_and_symmetric_kl_pdf_math():
    import score_ground_truth as sgt

    rng = np.random.default_rng(42)
    n_t = 20_000
    s1 = rng.standard_normal(n_t)
    s2 = rng.standard_normal(n_t)
    # Orthogonalize s2 against s1 exactly
    s2 = s2 - (np.dot(s2, s1) / np.dot(s1, s1)) * s1
    s1 = s1 / np.std(s1)
    s2 = s2 / np.std(s2)

    # Construct exact r = 0.5 mixture: true SIR = 10*log10(0.25/0.75) = -4.7712 dB
    S_true = np.vstack([s1, s2])
    S_hat = np.vstack([0.5 * s1 + np.sqrt(0.75) * s2, s1])  # row 0 has r=0.5, row 1 has r=0.0
    sir = sgt.sir_db(S_true, S_hat, np.array([0, 1]), np.array([1, 1]))
    assert np.isclose(sir[0], 10.0 * np.log10(0.25 / 0.75), atol=1e-3), f"Wrong SIR at r=0.5: {sir[0]}"
    assert np.isneginf(sir[1]) or sir[1] < -50.0, f"Wrong SIR at r=0: {sir[1]}"

    # symmetric_kl_pdf must be ~0 for identical heavy-tailed Student-t distributions and
    # sample-size independent in smoothing
    t_sig = rng.standard_t(df=3.0, size=(2, 20_000))
    kl_same = sgt.symmetric_kl_pdf(t_sig, t_sig, np.array([0, 1]), np.array([1, 1]))
    assert np.allclose(kl_same, 0.0, atol=1e-12)
    # Tails beyond +/-5 SD must be clipped into edge bins, not silently dropped
    u_sig = rng.uniform(-1, 1, size=(2, 20_000))
    kl_diff = sgt.symmetric_kl_pdf(t_sig, u_sig, np.array([0, 1]), np.array([1, 1]))
    assert np.all(kl_diff > 0.5)


# ---------------------------------------------------------------------------
# R2-13 (S2) & R2-14 (S3): v2 varies cortical layout per seed & uses 20 seeds
# ---------------------------------------------------------------------------

def test_r2_13_and_r2_14_v2_label_random_state_per_seed_and_20_seeds():
    import generate_synthetic_raw as gsr

    assert hasattr(gsr, "resolve_label_random_state"), (
        "generate_synthetic_raw must expose resolve_label_random_state"
    )
    assert gsr.resolve_label_random_state("seed", seed=101) == 101
    assert gsr.resolve_label_random_state("seed", seed=202) == 202
    assert gsr.resolve_label_random_state(0, seed=101) == 0
    assert gsr.resolve_label_random_state(0, seed=202) == 0

    for name in ("benchmark_v2.json", "benchmark_v2_amica10k.json"):
        cfg = json.loads((SYNTH_DIR / "configs" / name).read_text(encoding="utf-8"))
        assert cfg["sources"]["label_random_state"] == "seed"
        assert len(cfg["seeds"]) == 20
        assert len(set(cfg["seeds"])) == 20


# ---------------------------------------------------------------------------
# R2-15 (S2): Atomic raw.save via .tmp{pid} + float64 S_true cache identity
# ---------------------------------------------------------------------------

def test_r2_15_atomic_raw_save_and_float64_S_true_cache_identity(tmp_path):
    import generate_synthetic_raw as gsr

    src = (SYNTH_DIR / "generate_synthetic_raw.py").read_text(encoding="utf-8")
    assert "S_true=S_true.astype(np.float64)" in src, "S_true must be persisted as float64"
    assert "os.replace(" in src and "raw_tmp" in src, "raw.save must write to a tmp file then os.replace"


# ---------------------------------------------------------------------------
# R2-18 (S3): pins.toml pins nibabel & python-picard; fir_env_synthetic.sh
#             has no runtime pip install and checks MNE sample data
# ---------------------------------------------------------------------------

def test_r2_18_pins_toml_and_fail_fast_fir_env_synthetic():
    pins = tomllib.loads((REPO / "benchmark" / "cc_benchmark" / "pins.toml").read_text(encoding="utf-8"))
    fir_venv = next(v for v in pins["venv"] if v["name"] == "fir")
    stack = fir_venv["stack"]
    assert "nibabel" in stack and stack["nibabel"]
    assert "python-picard" in stack and stack["python-picard"]

    env_sh = (SYNTH_DIR / "fir_env_synthetic.sh").read_text(encoding="utf-8")
    non_comment = "\n".join(
        ln for ln in env_sh.splitlines() if not ln.lstrip().startswith("#")
    )
    assert "pip install" not in non_comment, "fir_env_synthetic.sh must not run pip install at job runtime"
    assert "~50 MB" not in env_sh
    assert "MNE-sample-data" in env_sh


# ---------------------------------------------------------------------------
# R2-19 (S2): CI workflow runs benchmark/mne_synthetic/tests/
# ---------------------------------------------------------------------------

def test_r2_19_ci_runs_mne_synthetic_tests():
    ci_yml = (REPO / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "benchmark/mne_synthetic/tests" in ci_yml, (
        ".github/workflows/ci.yml must run benchmark/mne_synthetic/tests/"
    )


# ---------------------------------------------------------------------------
# R2-20 (S3): All kept submit scripts create logs/ and aggregate fails loudly
# ---------------------------------------------------------------------------

def test_r2_20_submit_scripts_mkdir_logs_and_aggregate_fails_loudly(tmp_path):
    import aggregate_synthetic as agg

    for sh in sorted(SYNTH_DIR.glob("submit_*.sh")):
        txt = sh.read_text(encoding="utf-8")
        if "--output=logs/" in txt:
            assert "mkdir -p logs" in txt, f"{sh.name} writes to logs/ without mkdir -p logs"

    bad_json = tmp_path / "synth_clean_seed-0101_picard.json"
    bad_json.write_text("{corrupt json", encoding="utf-8")
    with pytest.raises((RuntimeError, json.JSONDecodeError)):
        agg.aggregate(tmp_path, tmp_path / "out")


# ---------------------------------------------------------------------------
# R2-22 (S4): Dead _build_laplacian_sources removed & stale paths fixed
# ---------------------------------------------------------------------------

def test_r2_22_dead_code_and_stale_paths_removed():
    import generate_synthetic_raw as gsr

    assert not hasattr(gsr, "_build_laplacian_sources")
    ros_src = (SYNTH_DIR / "run_one_synthetic.py").read_text(encoding="utf-8")
    assert "scripts/mne_synthetic/" not in ros_src
    agg_src = (SYNTH_DIR / "aggregate_synthetic.py").read_text(encoding="utf-8")
    assert "v1_pil1ot" not in agg_src
    assert "scripts/mne_synthetic/" not in agg_src


# ---------------------------------------------------------------------------
# R2-24 (S4): Shared strict topography matcher rejects NaN/zero columns
# ---------------------------------------------------------------------------

def test_r2_24_shared_strict_topography_matching():
    import score_ground_truth as sgt

    A = np.random.default_rng(0).standard_normal((8, 4))
    A_zero = A.copy()
    A_zero[:, 0] = 0.0
    with pytest.raises(ValueError):
        sgt.hungarian_match_topographies(A, A_zero)
    A_nan = A.copy()
    A_nan[0, 0] = np.nan
    with pytest.raises(ValueError):
        sgt.hungarian_match_topographies(A, A_nan)


# ---------------------------------------------------------------------------
# R2-25 (S2): submit_jax_cpu_synthetic.sh & submit_numpy_cpu_synthetic.sh dropped
# ---------------------------------------------------------------------------

def test_r2_25_d8_cpu_amica_synthetic_submit_scripts_dropped():
    assert not (SYNTH_DIR / "submit_jax_cpu_synthetic.sh").exists()
    assert not (SYNTH_DIR / "submit_numpy_cpu_synthetic.sh").exists()
    assert (SYNTH_DIR / "submit_jax_gpu_synthetic.sh").exists()


# ---------------------------------------------------------------------------
# R2-16 (S3): Uniform provenance for comparators & source_kind in long CSV
# ---------------------------------------------------------------------------

def test_r2_16_uniform_provenance_and_source_kind_in_long_csv(tmp_path):
    import aggregate_synthetic as agg
    import run_one_synthetic as ros

    raw = _make_eeg_raw_with_montage(n_samples=200, sfreq=250.0, seed=4)
    specs = [{"kind": "laplacian", "params": {}}, {"kind": "uniform", "params": {}}]
    gt_bundle = {
        "A_true": np.ones((len(raw.ch_names), 2)),
        "S_true": np.ones((2, 200)),
        "vertex_records": [],
        "source_waveform_spec": specs,
        "meta": {"schema_version": "v2", "config_relevant": {"preprocess": {"highpass_hz": 1.0}}},
        "raw_sha256": "abc123",
    }
    fit_summary = {
        "ica": SimpleNamespace(n_components_=2),
        "elapsed_s": 0.2,
        "n_iter_actual": 8,
        "max_iter": 100,
        "converged_before_cap": True,
        "n_components": 2,
        "random_state": 101,
        "fit_params": {},
    }
    gt_block = {
        "n_true_sources": 2,
        "r_topo_abs": [0.99, 0.95],
        "r_source_abs": [0.98, 0.94],
        "rmse_source_normalised": [0.1, 0.2],
        "matched_col_indices": [0, 1],
        "r_topo_median": 0.97,
        "r_topo_min": 0.95,
        "amari_index": 0.02,
    }
    doc = ros.build_document(
        raw=raw,
        gt_bundle=gt_bundle,
        condition_id="clean",
        seed=101,
        method_tag="picard",
        method_cfg={"family": "comparator", "method": "picard"},
        fit_summary=fit_summary,
        ground_truth_block=gt_block,
        config_path=SYNTH_DIR / "configs" / "benchmark_v2.json",
        fingerprint="fp123",
        random_state=101,
    )
    assert doc["_run"]["pipeline_script"] == "benchmark/mne_synthetic/run_one_synthetic.py"
    assert doc["_data"]["highpass_hz"] == 1.0
    assert "provenance" in doc["picard"] and "library_versions" in doc["picard"]
    assert doc["picard"]["random_state"] == 101
    assert doc["_synthetic"]["config_sha256"]
    assert doc["_synthetic"]["data_sha256"] == "abc123"

    (tmp_path / "synth_clean_seed-0101_picard.json").write_text(json.dumps(doc), encoding="utf-8")
    _, long_df = agg.aggregate(tmp_path, tmp_path / "agg")
    assert list(long_df["source_kind"]) == ["laplacian", "uniform"]


# ---------------------------------------------------------------------------
# R2-21 (S3): Figure 2 scripts derive component/sample shapes from config
# ---------------------------------------------------------------------------

def test_r2_21_figure2_scripts_do_not_hardcode_59_300000_shape():
    f2_src = (SYNTH_DIR / "run_figure2_topography.py").read_text(encoding="utf-8")
    f2t_src = (SYNTH_DIR / "run_topography_trajectory.py").read_text(encoding="utf-8")
    assert "(59, 300000)" not in f2_src
    assert "(59, 300000)" not in f2t_src

