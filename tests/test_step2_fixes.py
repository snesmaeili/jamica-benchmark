"""Unit tests for Stage 2 Step 2 fixes:
- Item 4: dipolarity NaN dig sanitization & ds004505-only overlay
- Item 5: pyamica true full-batch chunk_t=n_samples enforcement & overlay
- Item 14: deferred cosmetic checks on Figs 1, 4, 5, and 6
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = REPO_ROOT / "scripts" / "paper" / "figures"


def _load_mod(path: Path, name: str):
    if str(path.parent) not in sys.path:
        sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Item 4: Dipolarity NaN digitization sanitization & ds004505-only overlay
# ---------------------------------------------------------------------------
def test_dipolarity_sanitize_info_dig_strips_nan_without_mutating_caller() -> None:
    mne = pytest.importorskip("mne")
    from amica_python.benchmark.dipolarity import _make_sphere_bem, _sanitize_info_dig

    ch_names = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2", "Fz", "Cz", "Pz"]
    info_clean = mne.create_info(ch_names, sfreq=250.0, ch_types="eeg")
    info_clean.set_montage("standard_1020")

    # Sanity: clean info already has all-finite dig points
    orig_clean_len = len(info_clean["dig"])
    sanitized_clean = _sanitize_info_dig(info_clean)
    assert len(sanitized_clean["dig"]) == orig_clean_len

    # Inject NaN FIFFV_POINT_EEG entries (simulating unlocalized ds004505 auxiliary channels)
    info_nan = info_clean.copy()
    eeg_pts = [d for d in info_clean["dig"] if d["kind"] == mne.io.constants.FIFF.FIFFV_POINT_EEG]
    assert eeg_pts, "expected EEG dig points in standard_1020 montage"
    nan_pt = dict(eeg_pts[-1])
    nan_pt["ident"] = 999
    nan_pt["r"] = np.array([np.nan, np.nan, np.nan], dtype=float)
    with info_nan._unlock():
        info_nan["dig"] = list(info_nan["dig"]) + [nan_pt, dict(nan_pt, ident=1000)]
    len_before = len(info_nan["dig"])

    # Caller's info_nan must NOT be mutated
    cleaned = _sanitize_info_dig(info_nan)
    assert len(info_nan["dig"]) == len_before
    assert len(cleaned["dig"]) == orig_clean_len

    # Sphere model fitted on info_nan must match clean info identically
    bem_clean = _make_sphere_bem(info=info_clean)
    bem_nan = _make_sphere_bem(info=info_nan)
    np.testing.assert_allclose(bem_nan["r0"], bem_clean["r0"], atol=1e-12)
    for l_nan, l_clean in zip(bem_nan["layers"], bem_clean["layers"]):
        assert l_nan["rad"] == pytest.approx(l_clean["rad"], abs=1e-12)
        assert l_nan["sigma"] == pytest.approx(l_clean["sigma"], abs=1e-12)


def test_dipolarity_overlay_applies_strictly_to_ds004505_only(tmp_path: Path) -> None:
    agg = _load_mod(REPO_ROOT / "benchmark/cc_benchmark/aggregate_to_csvs.py", "_test_agg_overlay")

    bench_df = pd.DataFrame([
        {"dataset": "ds004505", "subject": "sub-01", "method": "AMICA-Python (JAX-GPU)", "run_id": "r1", "result_path": "/x/a.json", "nd_5_percent": np.nan, "nd_10_percent": np.nan},
        {"dataset": "ds004504", "subject": "sub-37", "method": "AMICA-Python (JAX-GPU)", "run_id": "r2", "result_path": "/x/b.json", "nd_5_percent": 26.67, "nd_10_percent": 53.33},
        {"dataset": "ds004621", "subject": "sub-01", "method": "AMICA-Python (JAX-GPU)", "run_id": "r3", "result_path": "/x/c.json", "nd_5_percent": 7.81, "nd_10_percent": 15.62},
    ])
    ov_path = tmp_path / "ds004505_overlay.csv"
    pd.DataFrame([
        {"dataset": "ds004505", "subject": "sub-01", "method": "AMICA-Python (JAX-GPU)", "run_id": "r1", "json_name": "a.json", "nd_5_percent": 3.125, "nd_10_percent": 10.9375},
    ]).to_csv(ov_path, index=False)

    out = agg.apply_dipolarity_overlay(bench_df, ov_path, target_dataset="ds004505")
    assert out.loc[0, "nd_5_percent"] == pytest.approx(3.125)
    assert out.loc[0, "nd_10_percent"] == pytest.approx(10.9375)
    # ds004504 and ds004621 MUST remain identically untouched
    assert out.loc[1, "nd_5_percent"] == pytest.approx(26.67)
    assert out.loc[1, "nd_10_percent"] == pytest.approx(53.33)
    assert out.loc[2, "nd_5_percent"] == pytest.approx(7.81)
    assert out.loc[2, "nd_10_percent"] == pytest.approx(15.62)

    # Overlay containing non-ds004505 rows must fail closed when restricted to ds004505
    bad_ov = tmp_path / "bad_overlay.csv"
    pd.DataFrame([
        {"dataset": "ds004504", "subject": "sub-37", "method": "AMICA-Python (JAX-GPU)", "nd_5_percent": 99.0, "nd_10_percent": 99.0},
    ]).to_csv(bad_ov, index=False)
    with pytest.raises(ValueError, match="ds004505"):
        agg.apply_dipolarity_overlay(bench_df, bad_ov, target_dataset="ds004505")

    # Default 3-dataset overlay updates all three datasets (ds004505, ds004504, ds004621) consistently
    ov3_path = tmp_path / "all3_overlay.csv"
    pd.DataFrame([
        {"dataset": "ds004505", "subject": "sub-01", "method": "AMICA-Python (JAX-GPU)", "run_id": "r1", "json_name": "a.json", "nd_5_percent": 3.125, "nd_10_percent": 10.9375},
        {"dataset": "ds004504", "subject": "sub-37", "method": "AMICA-Python (JAX-GPU)", "run_id": "r2", "json_name": "b.json", "nd_5_percent": 26.67, "nd_10_percent": 53.33},
        {"dataset": "ds004621", "subject": "sub-01", "method": "AMICA-Python (JAX-GPU)", "run_id": "r3", "json_name": "c.json", "nd_5_percent": 7.8125, "nd_10_percent": 15.625},
    ]).to_csv(ov3_path, index=False)
    out3 = agg.apply_dipolarity_overlay(bench_df, ov3_path)
    assert out3.loc[0, "nd_5_percent"] == pytest.approx(3.125)
    assert out3.loc[1, "nd_5_percent"] == pytest.approx(26.67)
    assert out3.loc[2, "nd_10_percent"] == pytest.approx(15.625)


# ---------------------------------------------------------------------------
# Item 5: pyamica true full-batch chunk_t=n_samples enforcement & overlay
# ---------------------------------------------------------------------------
def test_pyamica_fullbatch_spec_and_fail_closed_gate(tmp_path: Path) -> None:
    csc = _load_mod(REPO_ROOT / "benchmark/cc_benchmark/sweep/chunk_sweep_cell.py", "_test_csc_pyamica")
    acs = _load_mod(REPO_ROOT / "benchmark/cc_benchmark/sweep/aggregate_chunk_sweep.py", "_test_acs_pyamica")

    key, _py, _runner, env, skip = csc._resolve_impl_spec(
        "pyamica", device="cpu", chunk="full", n_samples=1_117_345, threads=64
    )
    assert key == "pyamica_torch"
    assert skip is None
    assert env["AMICA_PYAMICA_CHUNK"] == "1117345"

    # Fail-closed gate accepts true full batch and rejects 16,384 fallback
    csc.verify_pyamica_fullbatch_result(
        {"block_size": 1_117_345, "effective_config": {"effective_chunk_t": 1_117_345}},
        n_samples=1_117_345,
    )
    with pytest.raises(ValueError, match="effective_chunk_t"):
        csc.verify_pyamica_fullbatch_result(
            {"block_size": 16384, "effective_config": {"effective_chunk_t": 16384}},
            n_samples=1_117_345,
        )
    with pytest.raises(ValueError, match="effective_chunk_t"):
        csc.verify_pyamica_fullbatch_result(
            {"block_size": None, "effective_config": {"effective_chunk_t": None}},
            n_samples=1_117_345,
        )

    # Overlay replaces old broken CPU pyamica FB cells and rejects invalid overlay cells
    base_rows = [{
        "device": "cpu", "cell": "cfull_i250_r1", "raw_impl": "pyamica_torch", "impl": "pyamica",
        "chunk": "fullbatch", "effective_chunk_t": 16384, "rep": 1, "subject": "sub-01",
        "fit_time_s": 320.0, "s_per_iter": 1.28, "s_per_iter_per_1m": 1.63, "ll_final": -1.1,
        "n_iter": 250, "max_iter": 250, "n_samples": 785328, "rss_gb": 2.7, "gnu_time_rss_gb": 2.7,
        "nvml_gb": None, "alloc_gb": None, "pool_gb": None, "ctx_gb": None, "clamped": 0,
        "budget": 250, "cpu_model": "EPYC", "gpu_slice": None, "threads_requested": 64,
        "hostname": "fc1", "source_run": "r1", "file": "old.json",
    }]
    ov_dir = tmp_path / "ov_good" / "cpu" / "cfull_i250_r1"
    ov_dir.mkdir(parents=True)
    (ov_dir / "pyamica_torch_sub-01_seed0_result.json").write_text(
        json.dumps({
            "implementation": "pyamica_torch", "device": "cpu", "n_samples": 785328,
            "n_iter": 250, "max_iter": 250, "fit_time_s": 880.0, "steady_iter_s": 3.5,
            "peak_rss_gb": 22.5, "gnu_time_max_rss_gb": 22.5, "ll_final": -1.1,
            "block_size": 785328, "threads_requested": 64,
            "effective_config": {"chunk_t": 785328, "effective_chunk_t": 785328},
            "provenance": {"cpu_model": "EPYC", "hostname": "fc2"},
        }),
        encoding="utf-8",
    )
    new_rows, new_r1 = acs.apply_pyamica_fullbatch_overlay(base_rows, base_rows, tmp_path / "ov_good")
    assert len(new_rows) == 1 and new_rows[0]["effective_chunk_t"] == 785328
    assert new_rows[0]["rss_gb"] == pytest.approx(22.5)
    assert new_r1[0]["source_run"] == "pyamica_fullbatch_rerun"

    # Bad overlay (effective_chunk_t=16384 != n_samples) must fail closed
    ov_bad = tmp_path / "ov_bad" / "cpu" / "cfull_i250_r1"
    ov_bad.mkdir(parents=True)
    (ov_bad / "pyamica_torch_sub-01_seed0_result.json").write_text(
        json.dumps({
            "implementation": "pyamica_torch", "device": "cpu", "n_samples": 785328,
            "n_iter": 250, "max_iter": 250, "fit_time_s": 320.0, "steady_iter_s": 1.28,
            "peak_rss_gb": 2.7, "ll_final": -1.1, "block_size": 16384, "threads_requested": 64,
            "effective_config": {"chunk_t": None, "effective_chunk_t": 16384},
        }),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="effective_chunk_t"):
        acs.apply_pyamica_fullbatch_overlay(base_rows, base_rows, tmp_path / "ov_bad")


# ---------------------------------------------------------------------------
# Item 14: Deferred cosmetics hygiene assertions
# ---------------------------------------------------------------------------
def test_item14_cosmetics_rules() -> None:
    pcs_src = (FIG_DIR / "plot_chunk_sweep.py").read_text(encoding="utf-8")
    # Decision 43: no 24/40/80 GiB horizontal reference lines in Fig 4 Panel B
    assert "for gib in (24, 40, 80)" not in pcs_src

    mmf_src = (FIG_DIR / "make_main_figures.py").read_text(encoding="utf-8")
    # Decision 38: Figure 6 must never use jamica blue for any dataset/control,
    # and must spell out "channels" rather than "ch".
    f6_start = mmf_src.index("def make_figure5_multimodel_published(")
    f6_end = mmf_src.index("def _rebind_paths(", f6_start)
    f6_code_lines = [
        ln for ln in mmf_src[f6_start:f6_end].splitlines()
        if not ln.lstrip().startswith("#")
    ]
    f6_code = "\n".join(f6_code_lines)
    assert 'impl_color("jamica")' not in f6_code
    assert "#257de0" not in f6_code.lower()
    assert "— 120 channels" in f6_code
    assert "— 19 channels" in f6_code
    assert "— 127 channels" in f6_code
    assert '— 120 ch"' not in f6_code and '— 19 ch"' not in f6_code and '— 127 ch"' not in f6_code

    # Figure 1 Panel B: legends placed cleanly above axes (off density peaks)
    f1_start = mmf_src.index("def make_figure1(")
    f1_end = mmf_src.index("def load_real_benchmarks(", f1_start)
    f1_body = mmf_src[f1_start:f1_end]
    assert 'bbox_to_anchor=(0.5, 1.02)' in f1_body
    assert "x_tick_global" in f1_body


def test_fig5_cpu_dll_ylim_from_100_and_offscale_marker(tmp_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pcs = _load_mod(FIG_DIR / "plot_chunk_sweep.py", "_test_pcs_offscale")
    cpu_csv = tmp_path / "cpu_iter.csv"
    rows = [
        {"impl": "jamica", "max_iter": 50, "t_subj_median": 66.0, "ll_median": -1.2227},
        {"impl": "jamica", "max_iter": 100, "t_subj_median": 127.0, "ll_median": -1.1152},
        {"impl": "jamica", "max_iter": 250, "t_subj_median": 310.0, "ll_median": -1.1050},
        {"impl": "jamica", "max_iter": 500, "t_subj_median": 624.0, "ll_median": -1.1014},
        {"impl": "pamica", "max_iter": 50, "t_subj_median": 284.0, "ll_median": -1.1710},   # +0.0517 off-scale!
        {"impl": "pamica", "max_iter": 100, "t_subj_median": 560.0, "ll_median": -1.1193},  # -0.0041
        {"impl": "pamica", "max_iter": 250, "t_subj_median": 1350.0, "ll_median": -1.1065}, # -0.0015
        {"impl": "pamica", "max_iter": 500, "t_subj_median": 2724.0, "ll_median": -1.1039}, # -0.0025
        {"impl": "pyamica", "max_iter": 50, "t_subj_median": 320.0, "ll_median": -1.2262},
        {"impl": "pyamica", "max_iter": 100, "t_subj_median": 650.0, "ll_median": -1.1141}, # +0.0011
        {"impl": "pyamica", "max_iter": 250, "t_subj_median": 1580.0, "ll_median": -1.1050},
        {"impl": "pyamica", "max_iter": 500, "t_subj_median": 3225.0, "ll_median": -1.1005},
    ]
    pd.DataFrame(rows).to_csv(cpu_csv, index=False)

    fig, axes = plt.subplots(2, 2)
    pcs.plot_iter_sweep_axes(axes, cpu_csv, None)
    ax_dll = axes[1][1]
    ylo, yhi = ax_dll.get_ylim()
    # Y-axis must be zoomed to >=100 iters (NOT stretched to +0.052)
    assert yhi < 0.01, f"CPU ΔLL y_hi={yhi} should be zoomed to >=100 iters"
    assert ylo < -0.004
    # Must have an off-scale upward-triangle marker at (50, yhi)
    tri_lines = [ln for ln in ax_dll.get_lines() if ln.get_marker() == "^" and not ln.get_clip_on()]
    assert len(tri_lines) == 1
    assert list(tri_lines[0].get_xdata()) == [50]
    assert list(tri_lines[0].get_ydata())[0] == pytest.approx(yhi)
    plt.close(fig)

