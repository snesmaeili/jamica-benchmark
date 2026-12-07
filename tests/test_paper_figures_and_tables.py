"""Unit tests for style.py, all rewired paper figure/table scripts, and new scripts (#18, #19, #20).

Every test operates strictly on small synthetic fixtures under ``tmp_path`` in the
archive ``results/<study>/aggregated/`` layout and writes outputs strictly to
``tmp_path / "out"`` (never touching the git working tree or campaign data).
"""
from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
FIG_DIR = REPO / "scripts" / "paper" / "figures"
COMP_DIR = REPO / "benchmark" / "comparator"


def _load_script(path: Path, mod_name: str):
    if str(FIG_DIR) not in sys.path:
        sys.path.insert(0, str(FIG_DIR))
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. style.py tests
# ---------------------------------------------------------------------------
def test_style_publication_constants_rcparams_and_encodings(tmp_path: Path) -> None:
    st = _load_script(FIG_DIR / "style.py", "_test_style")

    assert st.WIDTH_SINGLE_IN == pytest.approx(3.42)
    assert st.WIDTH_DOUBLE_IN == pytest.approx(7.09)
    assert st.PANEL_HEIGHT_IN == pytest.approx(2.85)
    assert st.SAVEFIG_DPI == 400
    assert st.INK == "#0b0b0b"
    assert st.INK_SECONDARY == "#52514e"
    assert st.INK_MUTED == "#9a9992"
    assert st.SURFACE == "#ffffff"

    # Figure-group-scoped palettes + Fortran INK reference line outside palette
    assert len(st.AMICA_GROUP_COLORS) == 4
    assert st.FORTRAN_REFERENCE_COLOR == "#0b0b0b"
    assert len(st.COMPARATOR_GROUP_COLORS) == 4
    assert st.COMPARATOR_GROUP_COLORS["picard"] == "#6b21a8"
    assert len(st.IMPL_ORDER) == 8
    assert len(st.IMPL_COLORS) == 8
    assert len(set(st.IMPL_COLORS.values())) == 8

    # Precision = solid/filled vs dashed/open; backend = JAX o / NumPy s
    assert st.precision_linestyle("jamica") == "-"
    assert st.precision_linestyle("jamica_mixed") == "--"
    assert st.precision_linestyle("jamica", dtype="mixed") == "--"
    assert st.marker_face_kwargs("jamica")["markerfacecolor"] == st.IMPL_COLORS["jamica"]
    assert st.marker_face_kwargs("jamica_mixed")["markerfacecolor"] == "#ffffff"
    assert st.marker_face_kwargs("jamica_mixed")["markeredgecolor"] == st.IMPL_COLORS["jamica"]
    assert st.backend_marker("amica_python_jax_chunked") == "o"
    assert st.backend_marker("amica_python_numpy_mixed") == "s"
    assert st.backend_marker("jamica", backend="numpy") == "s"
    assert st.format_plain_decimal(0.03) == "0.03"
    assert st.format_plain_decimal(0.06) == "0.06"
    assert st.format_plain_decimal(0.1) == "0.1"
    assert st.format_plain_decimal(1.0) == "1"
    assert st.format_plain_decimal(2.0) == "2"

    s_np_m = st.series_style("jamica_numpy_mixed")
    assert s_np_m["color"] == st.IMPL_COLORS["jamica"]
    assert s_np_m["linestyle"] == "--"
    assert s_np_m["marker"] == "s"
    assert s_np_m["markerfacecolor"] == "#ffffff"

    # Scoped rcParams do not leak
    orig_dpi = plt.rcParams["savefig.dpi"]
    with st.apply_publication_style():
        assert plt.rcParams["pdf.fonttype"] == 42
        assert plt.rcParams["axes.spines.top"] is False
        assert plt.rcParams["axes.spines.right"] is False
        assert plt.rcParams["xtick.major.size"] == 0
        assert plt.rcParams["ytick.major.size"] == 0
        assert plt.rcParams["savefig.dpi"] == 400
        assert plt.rcParams["figure.facecolor"] == "#ffffff"
        assert plt.rcParams["font.sans-serif"][:3] == ["Liberation Sans", "Arial", "DejaVu Sans"]

        fig, axes = st.figure_grid(1, 2, width="double")
        assert axes.shape == (1, 2)
        assert fig.get_figwidth() == pytest.approx(7.09)
        assert fig.get_figheight() == pytest.approx(2.85)
        st.panel_label(axes[0, 0], "A")
        axes[0, 0].plot([0, 1], [0, 1], color=st.impl_color("jamica"))
        pdf_p, png_p = st.save_figure_pair(fig, tmp_path / "out", "style_smoke")
        assert pdf_p.is_file() and pdf_p.stat().st_size > 0
        assert png_p.is_file() and png_p.stat().st_size > 0
    assert plt.rcParams["savefig.dpi"] == orig_dpi


# ---------------------------------------------------------------------------
# Shared synthetic archive fixture (results/<study>/aggregated/)
# ---------------------------------------------------------------------------
@pytest.fixture
def synthetic_archive(tmp_path: Path) -> Path:
    root = tmp_path / "archive"
    results = root / "results"

    # 1) realeeg + realeeg_mixed (3 datasets, 4 subjects each, 4 methods)
    realeeg_fields = [
        "subject", "method", "mir_kbits_s", "remnant_pmi_percent", "nd_5_percent", "nd_10_percent",
        "iclabel_brain_pct", "fit_runtime_s", "fit_time_s", "peak_vram_gb", "n_iter", "converged",
        "stopping_reason", "timing_valid", "n_channels", "n_samples",
        "n_components", "sfreq",
    ]
    comp_fields = ["subject", "method", "component", "dipole_residual_variance_percent"]
    rng = np.random.default_rng(7)
    for ds, nch, ncomp, t_scale, v_base in [
        ("ds004505", 120, 64, 1.00, 2.6),
        ("ds004504", 19, 19, 0.45, 1.3),
        ("ds004621", 127, 64, 1.18, 2.9),
    ]:
        rows_f64 = []
        rows_mix = []
        comp_rows = []
        for s_idx in range(1, 13):
            sub = f"sub-{s_idx:02d}"
            for meth, mir_b, rpmi, dip5, dip10, brain, t_s, n_it, conv, reason in [
                ("AMICA-Python (JAX-GPU)", 10.5, 4.2, 42.0, 58.0, 35.0, 48.0, 620, True, "converged"),
                ("Picard", 9.8, 5.1, 39.0, 54.0, 33.0, 12.0, 80, True, "converged"),
                ("Infomax", 9.5, 5.5, 37.0, 52.0, 31.0, 28.0, 512, False, "max_iter"),
                ("FastICA", 9.1, 6.3, 34.0, 49.0, 28.0, 9.0, 200, True, "converged"),
            ]:
                jitter = float(rng.normal(0.0, 0.08))
                ft = round(t_s * t_scale * (0.85 + 0.03 * s_idx + abs(jitter) * 0.4), 3)
                vr = round(v_base * (0.92 + 0.015 * s_idx + abs(jitter) * 0.2), 3)
                row = {
                    "subject": sub, "method": meth,
                    "mir_kbits_s": round(mir_b + jitter, 4),
                    "remnant_pmi_percent": round(rpmi + abs(jitter), 3),
                    "nd_5_percent": round(dip5 + jitter * 5, 2),
                    "nd_10_percent": round(dip10 + jitter * 5, 2),
                    "iclabel_brain_pct": round(brain + jitter * 4, 2),
                    "fit_runtime_s": ft, "fit_time_s": ft, "peak_vram_gb": vr,
                    "n_iter": n_it, "converged": conv, "stopping_reason": reason,
                    "timing_valid": True, "n_channels": nch, "n_samples": 120000,
                    "n_components": ncomp, "sfreq": 250.0,
                }
                rows_f64.append(row)
                if meth == "AMICA-Python (JAX-GPU)":
                    row_m = dict(row)
                    row_m["mir_kbits_s"] = round(row["mir_kbits_s"] + float(rng.normal(-0.001, 0.0025)), 4)
                    row_m["fit_runtime_s"] = round(ft * float(rng.uniform(0.58, 0.66)), 3)
                    row_m["fit_time_s"] = row_m["fit_runtime_s"]
                    row_m["peak_vram_gb"] = round(vr * float(rng.uniform(0.62, 0.70)), 3)
                    rows_mix.append(row_m)
                for c_idx in range(5):
                    comp_rows.append({
                        "subject": sub, "method": meth, "component": c_idx,
                        "dipole_residual_variance_percent": round(float(c_idx * 12.0 + (2.0 if "AMICA" in meth else 6.0)), 2),
                    })
        _write_csv(results / "realeeg/aggregated" / ds / "benchmark_results.csv", realeeg_fields, rows_f64)
        _write_csv(results / "realeeg/aggregated" / ds / "component_metrics.csv", comp_fields, comp_rows)
        _write_csv(results / "realeeg_mixed/aggregated" / ds / "benchmark_results.csv", realeeg_fields, rows_mix)

    # STUDY.md files for #19 package settings table
    (results / "block_sweep_cpu/STUDY.md").parent.mkdir(parents=True, exist_ok=True)
    (results / "block_sweep_cpu/STUDY.md").write_text(
        "# Study: block_sweep_cpu\n\n## Settings\n"
        "- `jamica`: float64/mixed, 64 threads, min_dll=1e-9, early_stop=off\n"
        "- `pAMICA`: float64, 64 threads, max_iter=250\n"
        "- `Fortran AMICA`: float64, 64 threads, max_iter=250\n",
        encoding="utf-8",
    )

    # realeeg_cpu_timed
    _write_csv(
        results / "realeeg_cpu_timed/aggregated/benchmark_timing_results.csv",
        ["subject", "method", "fit_time_s", "timing_valid"],
        [
            {"subject": "sub-01", "method": "jamica", "fit_time_s": 310.0, "timing_valid": True},
            {"subject": "sub-01", "method": "Picard", "fit_time_s": 14.0, "timing_valid": True},
            {"subject": "sub-01", "method": "Infomax", "fit_time_s": 31.0, "timing_valid": True},
            {"subject": "sub-01", "method": "FastICA", "fit_time_s": 9.5, "timing_valid": True},
        ],
    )

    # Fig 1 empirical densities
    _write_csv(
        results / "realeeg/aggregated/fig1_empirical_densities.csv",
        ["subject", "component", "rho", "kurtosis"],
        [{"subject": "sub-01", "component": 0, "rho": 0.85, "kurtosis": 4.2}],
    )
    _write_json(
        results / "realeeg/aggregated/fig1_empirical_densities_audit.json",
        {"subject": "sub-01", "source": "synthetic_fixture"},
    )

    # 2) parity_fortran
    _write_csv(
        results / "parity_fortran/aggregated/parity_summary.csv",
        ["cell_id", "abs_ll_diff", "max_abs_w_diff", "min_matched_corr", "status"],
        [
            {"cell_id": "single_model_f64", "abs_ll_diff": 1.2e-11, "max_abs_w_diff": 3.4e-10, "min_matched_corr": 0.999999, "status": "PASS"},
            {"cell_id": "chunked_65k_f64", "abs_ll_diff": 2.1e-11, "max_abs_w_diff": 4.0e-10, "min_matched_corr": 0.999999, "status": "PASS"},
        ],
    )

    # 3) synthetic_v2 (includes a planted MIR row to assert omission!)
    _write_csv(
        results / "synthetic_v2/aggregated/synthetic_summary.csv",
        ["condition", "method", "metric", "n_seeds", "corr_median", "corr_iqr", "n_recovered_median", "map_error_median"],
        [
            {"condition": "Laplacian_3k", "method": "jamica", "metric": "recovery", "n_seeds": 20, "corr_median": 0.992, "corr_iqr": 0.004, "n_recovered_median": 16, "map_error_median": 0.012},
            {"condition": "Laplacian_3k", "method": "Picard", "metric": "recovery", "n_seeds": 20, "corr_median": 0.985, "corr_iqr": 0.008, "n_recovered_median": 15, "map_error_median": 0.021},
            {"condition": "Laplacian_3k", "method": "jamica", "metric": "planted_mir", "n_seeds": 20, "corr_median": 0.500, "corr_iqr": 0.010, "n_recovered_median": 0, "map_error_median": 0.999},
        ],
    )

    # 4) fixed_workload + iter_curve + memory_pairs
    _write_csv(
        results / "fixed_workload/aggregated/fixed_workload_summary.csv",
        ["implementation", "device", "n_iter", "fit_time_s", "ms_per_iter", "peak_rss_gb", "abs_ll_diff_vs_ref", "worst_matched_corr_vs_ref"],
        [
            {"implementation": "amica_python_jax", "device": "cpu", "n_iter": 100, "fit_time_s": 10.0, "ms_per_iter": 100.0, "peak_rss_gb": 2.4, "abs_ll_diff_vs_ref": 0.0, "worst_matched_corr_vs_ref": 1.0},
            {"implementation": "pyamica_torch", "device": "cpu", "n_iter": 100, "fit_time_s": 18.0, "ms_per_iter": 180.0, "peak_rss_gb": 3.1, "abs_ll_diff_vs_ref": 1.0e-5, "worst_matched_corr_vs_ref": 0.9998},
            {"implementation": "fortran_amica17", "device": "cpu", "n_iter": 100, "fit_time_s": 22.0, "ms_per_iter": 220.0, "peak_rss_gb": 1.9, "abs_ll_diff_vs_ref": 1.0e-6, "worst_matched_corr_vs_ref": 0.9999},
        ],
    )
    _write_csv(
        results / "iter_curve/aggregated/iter_curve_per_run.csv",
        ["device", "dataset", "subject", "n_iter", "implementation", "fit_time_s", "peak_rss_gb", "ll_final"],
        [
            {"device": "cpu", "dataset": "ds004505", "subject": "sub-01", "n_iter": 100, "implementation": "amica_python_jax", "fit_time_s": 12.0, "peak_rss_gb": 2.0, "ll_final": -1.1},
            {"device": "cpu", "dataset": "ds004505", "subject": "sub-01", "n_iter": 1000, "implementation": "amica_python_jax", "fit_time_s": 102.0, "peak_rss_gb": 2.0, "ll_final": -1.0},
            {"device": "cpu", "dataset": "ds004505", "subject": "sub-01", "n_iter": 100, "implementation": "pyamica_torch", "fit_time_s": 25.0, "peak_rss_gb": 2.8, "ll_final": -1.1},
            {"device": "cpu", "dataset": "ds004505", "subject": "sub-01", "n_iter": 1000, "implementation": "pyamica_torch", "fit_time_s": 215.0, "peak_rss_gb": 2.8, "ll_final": -1.0},
            {"device": "gpu", "dataset": "ds004505", "subject": "sub-01", "n_iter": 100, "implementation": "amica_python_jax_chunked", "fit_time_s": 4.0, "peak_rss_gb": 1.5, "ll_final": -1.1},
            {"device": "gpu", "dataset": "ds004505", "subject": "sub-01", "n_iter": 1000, "implementation": "amica_python_jax_chunked", "fit_time_s": 22.0, "peak_rss_gb": 1.5, "ll_final": -1.0},
        ],
    )
    _write_csv(
        results / "memory_pairs/aggregated/memory_pairs_summary.csv",
        ["subject", "fullbatch_rss_gb", "chunked_rss_gb", "rss_reduction_ratio", "amari_distance", "worst_matched_corr"],
        [
            {"subject": "sub-01", "fullbatch_rss_gb": 11.2, "chunked_rss_gb": 2.4, "rss_reduction_ratio": 4.67, "amari_distance": 0.001, "worst_matched_corr": 0.99999},
            {"subject": "sub-02", "fullbatch_rss_gb": 10.8, "chunked_rss_gb": 2.3, "rss_reduction_ratio": 4.70, "amari_distance": 0.002, "worst_matched_corr": 0.99998},
        ],
    )

    # 5) multimodel
    _write_csv(
        results / "multimodel/aggregated/multimodel_cohort_summary.csv",
        ["cohort", "M", "n_subjects", "delta_ll_vs_M1_median", "delta_ll_vs_M1_iqr", "effective_models_median", "converged_frac"],
        [
            {"cohort": "mmbench_ds004505", "M": 1, "n_subjects": 10, "delta_ll_vs_M1_median": 0.0, "delta_ll_vs_M1_iqr": 0.0, "effective_models_median": 1.0, "converged_frac": 1.0},
            {"cohort": "mmbench_ds004505", "M": 3, "n_subjects": 10, "delta_ll_vs_M1_median": 0.042, "delta_ll_vs_M1_iqr": 0.011, "effective_models_median": 2.6, "converged_frac": 0.9},
            {"cohort": "mmbench_ds004505_surr", "M": 1, "n_subjects": 10, "delta_ll_vs_M1_median": 0.0, "delta_ll_vs_M1_iqr": 0.0, "effective_models_median": 1.0, "converged_frac": 1.0},
            {"cohort": "mmbench_ds004505_surr", "M": 3, "n_subjects": 10, "delta_ll_vs_M1_median": 0.003, "delta_ll_vs_M1_iqr": 0.002, "effective_models_median": 1.1, "converged_frac": 1.0},
        ],
    )
    _write_csv(
        results / "multimodel/aggregated/multimodel_synthetic_summary.csv",
        ["seed", "regime", "H", "ll_final", "delta_ll", "sir_db", "map_error", "recovered"],
        [
            {"seed": 0, "regime": "stationary", "H": 1, "ll_final": -1.20, "delta_ll": 0.0, "sir_db": 21.0, "map_error": 0.01, "recovered": True},
            {"seed": 0, "regime": "stationary", "H": 3, "ll_final": -1.199, "delta_ll": 0.001, "sir_db": 19.5, "map_error": 0.02, "recovered": True},
            {"seed": 0, "regime": "non_stationary", "H": 1, "ll_final": -1.35, "delta_ll": 0.0, "sir_db": 11.0, "map_error": 0.14, "recovered": False},
            {"seed": 0, "regime": "non_stationary", "H": 3, "ll_final": -1.12, "delta_ll": 0.23, "sir_db": 20.4, "map_error": 0.015, "recovered": True},
        ],
    )

    # 6) node_sharing_check (#18)
    _write_csv(
        results / "node_sharing_check/aggregated/node_sharing_summary.csv",
        ["cluster", "layout", "implementation", "n_alone", "n_packed", "alone_median_s", "packed_median_s", "slowdown_ratio", "job_ids"],
        [
            {"cluster": "fir", "layout": "cpu_64c_2socket", "implementation": "amica_python_jax_chunked", "n_alone": 3, "n_packed": 3, "alone_median_s": 1.00, "packed_median_s": 1.01, "slowdown_ratio": 1.01, "job_ids": "8732288"},
            {"cluster": "tamia", "layout": "gpu_4h100_packed", "implementation": "amica_python_jax_chunked", "n_alone": 3, "n_packed": 3, "alone_median_s": 0.041, "packed_median_s": 0.042, "slowdown_ratio": 1.024, "job_ids": "476001"},
        ],
    )

    # 7) sweep_cpu + sweep_gpu (exact SUMMARY_HEADER schema from aggregate_chunk_sweep.py)
    sweep_fields = [
        "device", "max_iter", "impl", "chunk", "n_cells", "n_subjects",
        "t_subj_median", "t_subj_iqr", "mem_median", "ll_median",
        "s_per_iter_per_1m_median", "s_per_iter_per_1m_p25_selected", "s_per_iter_per_1m_p75_selected", "s_per_iter_per_1m_iqr_selected",
        "s_per_iter_per_1m_p25_r1", "s_per_iter_per_1m_p75_r1", "s_per_iter_per_1m_iqr_r1",
    ]
    cpu_block_rows = []
    for impl, base_s, rss in [
        ("jamica", 0.95, 2.2),
        ("jamica_mixed", 0.58, 1.7),
        ("jamica_numpy_mixed", 5.20, 2.5),
        ("pamica", 2.40, 3.4),
        ("pyamica", 1.08, 2.9),
        ("amica_python", 1.85, 3.1),
        ("fortran", 1.45, 1.8),
    ]:
        for ch_idx, ch in enumerate(["4096", "16384", "65536", "262144", "fullbatch"]):
            if impl == "jamica_numpy_mixed" and ch != "65536":
                continue
            val = round(base_s * (1.0 + 0.04 * abs(ch_idx - 2)), 4)
            cpu_block_rows.append({
                "device": "cpu", "max_iter": 250, "impl": impl, "chunk": ch,
                "n_cells": 25, "n_subjects": 25, "t_subj_median": round(val * 250, 2), "t_subj_iqr": 12.0,
                "mem_median": round(rss * (1.0 + 0.35 * ch_idx), 3), "ll_median": -1.12,
                "s_per_iter_per_1m_median": val,
                "s_per_iter_per_1m_p25_selected": round(val * 0.94, 4),
                "s_per_iter_per_1m_p75_selected": round(val * 1.06, 4),
                "s_per_iter_per_1m_iqr_selected": round(val * 0.12, 4),
                "s_per_iter_per_1m_p25_r1": round(val * 0.92, 4),
                "s_per_iter_per_1m_p75_r1": round(val * 1.15, 4),
                "s_per_iter_per_1m_iqr_r1": round(val * 0.23, 4),
            })
    # Add NumPy f64 at auto ONLY (65536 dropped)
    cpu_block_rows.append({
        "device": "cpu", "max_iter": 250, "impl": "jamica_numpy", "chunk": "auto",
        "n_cells": 25, "n_subjects": 25, "t_subj_median": 930.0, "t_subj_iqr": 40.0,
        "mem_median": 2.9, "ll_median": -1.12,
        "s_per_iter_per_1m_median": 3.72,
        "s_per_iter_per_1m_p25_selected": 3.50, "s_per_iter_per_1m_p75_selected": 3.95, "s_per_iter_per_1m_iqr_selected": 0.45,
        "s_per_iter_per_1m_p25_r1": 3.50, "s_per_iter_per_1m_p75_r1": 3.95, "s_per_iter_per_1m_iqr_r1": 0.45,
    })
    _write_csv(results / "block_sweep_cpu/aggregated/fir_cpu_block_sweep_summary.csv", sweep_fields, cpu_block_rows)

    gpu_block_rows = []
    decomp_rows = []
    for impl, base_s, vram in [
        ("jamica", 0.042, 4.2),
        ("jamica_mixed", 0.026, 2.8),
        ("pamica", 0.115, 9.5),
        ("pyamica", 0.088, 7.2),
        ("amica_python", 0.140, 8.4),
    ]:
        for ch_idx, ch in enumerate(["4096", "16384", "65536", "262144", "1048576"]):
            val = round(base_s * (1.0 + 0.08 * abs(ch_idx - 2)), 5)
            act = round(vram * (0.4 + 0.45 * ch_idx), 3)
            tot = round(act * 1.45, 3)
            gpu_block_rows.append({
                "device": "gpu", "max_iter": 3000, "impl": impl, "chunk": ch,
                "n_cells": 25, "n_subjects": 25, "t_subj_median": round(val * 3000, 2), "t_subj_iqr": 4.0,
                "mem_median": tot, "ll_median": -1.10,
                "s_per_iter_per_1m_median": val,
                "s_per_iter_per_1m_p25_selected": round(val * 0.96, 5),
                "s_per_iter_per_1m_p75_selected": round(val * 1.04, 5),
                "s_per_iter_per_1m_iqr_selected": round(val * 0.08, 5),
                "s_per_iter_per_1m_p25_r1": round(val * 0.96, 5),
                "s_per_iter_per_1m_p75_r1": round(val * 1.04, 5),
                "s_per_iter_per_1m_iqr_r1": round(val * 0.08, 5),
            })
            decomp_rows.append({
                "impl": impl, "chunk": ch,
                "active_gb_median": act, "total_nvml_gb_median": tot,
                "total_over_active": round(tot / act, 3),
            })
    _write_csv(results / "block_sweep_gpu/aggregated/tamia_gpu_block_sweep_summary.csv", sweep_fields, gpu_block_rows)
    _write_csv(
        results / "block_sweep_gpu/aggregated/tamia_gpu_gpumem_decomp.csv",
        ["impl", "chunk", "active_gb_median", "total_nvml_gb_median", "total_over_active"],
        decomp_rows,
    )

    # iter_sweep_cpu & iter_sweep_gpu at c65536 (distinct ll_median offsets so ΔLL vs jamica f64 separates clearly)
    cpu_iter_rows = []
    gpu_iter_rows = []
    for mi in (50, 100, 250, 500):
        base_ll = -1.25 + 0.0003 * mi
        for impl, rate, ll_off in [
            ("jamica", 0.95, 0.0),
            ("jamica_mixed", 0.58, -0.0004),
            ("jamica_numpy_mixed", 5.20, -0.0007),
            ("pyamica", 1.08, 0.0012),
        ]:
            cpu_iter_rows.append({
                "device": "cpu", "max_iter": mi, "impl": impl, "chunk": "65536",
                "n_cells": 25, "n_subjects": 25, "t_subj_median": round(rate * mi + 3.0, 2), "t_subj_iqr": 5.0,
                "mem_median": 2.4, "ll_median": round(base_ll + ll_off, 5),
                "s_per_iter_per_1m_median": rate,
                "s_per_iter_per_1m_p25_selected": rate * 0.95, "s_per_iter_per_1m_p75_selected": rate * 1.05, "s_per_iter_per_1m_iqr_selected": rate * 0.10,
                "s_per_iter_per_1m_p25_r1": rate * 0.95, "s_per_iter_per_1m_p75_r1": rate * 1.05, "s_per_iter_per_1m_iqr_r1": rate * 0.10,
            })
    for mi in (250, 1000, 2000, 3000):
        base_ll = -1.20 + 0.00004 * mi
        for impl, rate, ll_off in [
            ("jamica", 0.042, 0.0),
            ("jamica_mixed", 0.026, -0.0003),
            ("pamica", 0.115, -0.0018),
        ]:
            gpu_iter_rows.append({
                "device": "gpu", "max_iter": mi, "impl": impl, "chunk": "65536",
                "n_cells": 25, "n_subjects": 25, "t_subj_median": round(rate * mi + 1.5, 2), "t_subj_iqr": 1.0,
                "mem_median": 6.5, "ll_median": round(base_ll + ll_off, 5),
                "s_per_iter_per_1m_median": rate,
                "s_per_iter_per_1m_p25_selected": rate * 0.96, "s_per_iter_per_1m_p75_selected": rate * 1.04, "s_per_iter_per_1m_iqr_selected": rate * 0.08,
                "s_per_iter_per_1m_p25_r1": rate * 0.96, "s_per_iter_per_1m_p75_r1": rate * 1.04, "s_per_iter_per_1m_iqr_r1": rate * 0.08,
            })
    _write_csv(results / "iter_sweep_cpu/aggregated/fir_cpu_iter_sweep_summary.csv", sweep_fields, cpu_iter_rows)
    _write_csv(results / "iter_sweep_gpu/aggregated/tamia_gpu_iter_sweep_summary.csv", sweep_fields, gpu_iter_rows)

    return root


# ---------------------------------------------------------------------------
# 2. All rewired figure scripts emit BOTH PDF and PNG
# ---------------------------------------------------------------------------
def test_plot_chunk_sweep_emits_pdf_and_png(synthetic_archive: Path, tmp_path: Path) -> None:
    mod = _load_script(FIG_DIR / "plot_chunk_sweep.py", "_test_plot_chunk_sweep")
    assert mod.CLAB[262144] == "256K"
    assert mod.CLAB[524288] == "512K"
    assert mod.CLAB[1048576] == "1M"
    assert mod.AUTO_BLOCK_DEFAULT == 512
    out_dir = tmp_path / "out_sweep"
    assert mod.main(["--results-root", str(synthetic_archive), "--out", str(out_dir)]) == 0
    for stem in ("fig_chunk_time_memory", "fig_iterations", "fig_gpu_memory_decomp"):
        assert (out_dir / f"{stem}.pdf").is_file() and (out_dir / f"{stem}.pdf").stat().st_size > 0
        assert (out_dir / f"{stem}.png").is_file() and (out_dir / f"{stem}.png").stat().st_size > 0


def test_plot_iter_curve_reads_aggregated_and_emits_pdf_and_png(synthetic_archive: Path, tmp_path: Path) -> None:
    mod = _load_script(COMP_DIR / "plot_iter_curve.py", "_test_plot_iter_curve")
    out_dir = tmp_path / "out_ic"
    assert mod.main(["--results-root", str(synthetic_archive), "--out", str(out_dir)]) == 0
    assert (out_dir / "fig_iter_curve.pdf").is_file() and (out_dir / "fig_iter_curve.pdf").stat().st_size > 0
    assert (out_dir / "fig_iter_curve.png").is_file() and (out_dir / "fig_iter_curve.png").stat().st_size > 0


def test_make_main_figures_reads_aggregated_and_emits_all_pairs(synthetic_archive: Path, tmp_path: Path) -> None:
    mod = _load_script(FIG_DIR / "make_main_figures.py", "_test_make_main_figures")
    out_dir = tmp_path / "out_main"
    mod.main(["--results-root", str(synthetic_archive), "--out", str(out_dir)])
    for stem in (
        "fig2_reference_agreement",
        "fig3_real_eeg_benchmark",
        "fig4_realeeg_runtime",
        "fig4b_fixed_workload_speed",
        "fig5_multimodel_stationarity",
        "figS1_dipolarity_sensitivity",
        "figS3_convergence",
    ):
        assert (out_dir / f"{stem}.pdf").is_file() and (out_dir / f"{stem}.pdf").stat().st_size > 0
        assert (out_dir / f"{stem}.png").is_file() and (out_dir / f"{stem}.png").stat().st_size > 0
    stats = json.loads((out_dir / "main_figure_stats.json").read_text(encoding="utf-8"))
    assert stats["layout"] == "results/<study>/aggregated/"


def test_make_main_figures_rebind_paths_all_under_results_root(tmp_path: Path) -> None:
    """Every data path constant must rebind strictly under --results-root (and outputs under --out)."""
    import re

    mod = _load_script(FIG_DIR / "make_main_figures.py", "_test_rebind_paths")
    custom_results = (tmp_path / "custom_results").resolve()
    custom_out = (tmp_path / "custom_out").resolve()
    mod._rebind_paths(custom_results, custom_out)

    single_data_paths = [
        "WORKSPACE", "CAMPAIGN_ROOT", "REFERENCE_EVIDENCE", "REFERENCE_DENSITY",
        "REFERENCE_BACKEND", "FIG2_TOPOGRAPHY_ROOT", "FIG2_TOPOGRAPHY_MATCHED",
        "FIG2_TOPOGRAPHY_SUMMARY", "FIG2_TOPOGRAPHY_SELECTED", "FIG2_TOPOGRAPHY_CONFIG",
        "FIG2_TOPOGRAPHY_MAPS", "FIG2_TOPOGRAPHY_MANIFEST", "FIG1_EMPIRICAL_DENSITIES",
        "FIG1_EMPIRICAL_AUDIT", "FIG3_SYNTHETIC_AUDIT", "FIG5_TWO_REGIME",
        "BENCH_505", "BENCH_505_TIMED", "BENCH_504", "BENCH_621", "ITER_TRACE",
        "CONVERGENCE_AUDIT_CSV", "CONVERGENCE_AUDIT_JSON",
        "MEMORY_CSV", "MEMORY_JSON_ROOT", "MEMORY_MULTISUBJECT_ROOT", "MEMORY_RECHECK_ROOT",
        "FIXED_WORKLOAD_CPU_ROOT", "SYNTHETIC_JSON",
        "MULTIMODEL_AUDIT_CSV", "MULTIMODEL_AUDIT_JSON", "MM_ROOT",
    ]
    for name in single_data_paths:
        val = getattr(mod, name).resolve()
        assert val == custom_results or custom_results in val.parents, f"{name}={val} not under {custom_results}"

    for mapping_name in (
        "RUNTIME_GPU_ROOTS", "MM_ROOTS", "SURR_ROOTS",
        "SINGLE_MODEL_SYNTHETIC_ROOTS", "COMPONENT_METRICS",
    ):
        mapping = getattr(mod, mapping_name)
        assert len(mapping) > 0
        for k, v in mapping.items():
            rv = Path(v).resolve()
            assert custom_results in rv.parents, f"{mapping_name}[{k!r}]={rv} not under {custom_results}"

    for out_name in ("FIG_DIR", "FIG4_RUNTIME_AUDIT"):
        ov = getattr(mod, out_name).resolve()
        assert ov == custom_out or custom_out in ov.parents, f"{out_name}={ov} not under {custom_out}"

    # Verify typography and colour alias hygiene in make_main_figures.py
    src = (FIG_DIR / "make_main_figures.py").read_text(encoding="utf-8")
    assert not re.search(r"\b(BLUE|LIGHT_BLUE|GREEN|ORANGE|MAGENTA)\b|#004B73", src)
    sub_75 = [
        m.group(0)
        for m in re.finditer(r"\b(?:fontsize|labelsize|label_fontsize)\s*=\s*([0-9]+(?:\.[0-9]+)?)\b", src)
        if float(m.group(1)) < 7.5
    ]
    assert sub_75 == [], f"Found sub-7.5pt font sizes: {sub_75}"


def test_fig1_workflow_and_empirical_densities(synthetic_archive: Path, tmp_path: Path) -> None:
    out_dir = tmp_path / "out_fig1"
    m_svg = _load_script(FIG_DIR / "make_amica_fig1.py", "_test_make_amica_fig1")
    svg_path = m_svg.main(["--results-root", str(synthetic_archive), "--out", str(out_dir)])
    assert svg_path.is_file() and "<svg" in svg_path.read_text(encoding="utf-8")

    m_emp = _load_script(FIG_DIR / "extract_fig1_empirical_densities.py", "_test_extract_fig1")
    m_emp.main(["--results-root", str(synthetic_archive), "--out", str(out_dir)])
    assert (out_dir / "fig1_empirical_densities.csv").is_file()
    assert (out_dir / "fig1_empirical_densities_audit.json").is_file()


# ---------------------------------------------------------------------------
# 3. All rewired table / estimate scripts
# ---------------------------------------------------------------------------
def test_all_rewired_table_scripts(synthetic_archive: Path, tmp_path: Path) -> None:
    out_dir = tmp_path / "out_tables"
    argv = ["--results-root", str(synthetic_archive), "--out", str(out_dir)]

    # Estimates first (feeds emit_table_mir & make_tab_secondary_outcomes if written into aggregated)
    m_est = _load_script(FIG_DIR / "compute_estimates.py", "_test_compute_estimates")
    m_est.main(argv)
    est_csv = out_dir / "estimates_realeeg.csv"
    assert est_csv.is_file()
    # Mirror generated estimates into results/realeeg/aggregated/ for downstream table scripts
    agg_est = synthetic_archive / "results/realeeg/aggregated/estimates_realeeg.csv"
    agg_est.write_bytes(est_csv.read_bytes())

    for script_name, expected_tex in [
        ("emit_table_mir.py", "tab_mir_effects.tex"),
        ("make_tab_secondary_outcomes.py", "tab_secondary_outcomes.tex"),
        ("make_tab_stopping_status.py", "tab_stopping_status.tex"),
        ("make_tab_datasets_configs.py", "tab_datasets_configs.tex"),
        ("make_tab_correctness.py", "tab_correctness.tex"),
        ("make_tab_synthetic_recovery.py", "tab_synthetic_recovery.tex"),
        ("make_tab_multimodel_summary.py", "tab_multimodel_summary.tex"),
        ("make_tab_multimodel_seeds.py", "tab_multimodel_seeds.tex"),
        ("make_tab_cross_implementation.py", "tab_cross_implementation.tex"),
    ]:
        mod = _load_script(FIG_DIR / script_name, f"_test_{script_name[:-3]}")
        mod.main(argv)
        tex_path = out_dir / expected_tex
        assert tex_path.is_file() and r"\begin{table" in tex_path.read_text(encoding="utf-8"), script_name

    # Synthetic recovery table must omit planted-source MIR row
    syn_tex = (out_dir / "tab_synthetic_recovery.tex").read_text(encoding="utf-8")
    assert "0.999" not in syn_tex and "planted_mir" not in syn_tex
    body_rows = [ln for ln in syn_tex.splitlines() if ln.strip().endswith(r"\\") and "Condition &" not in ln]
    assert len(body_rows) == 2


# ---------------------------------------------------------------------------
# 4. Three NEW scripts (#18 node-sharing, #19 package settings, #20 mixed precision)
# ---------------------------------------------------------------------------
def test_new_script_18_node_sharing_table(synthetic_archive: Path, tmp_path: Path) -> None:
    out_dir = tmp_path / "out_new18"
    mod = _load_script(FIG_DIR / "make_tab_node_sharing.py", "_test_tab_node_sharing")
    mod.main(["--results-root", str(synthetic_archive), "--out", str(out_dir)])
    tex = (out_dir / "tab_node_sharing.tex").read_text(encoding="utf-8")
    assert r"\label{tab:node-sharing}" in tex
    assert "8732288" in tex
    assert "476001" in tex


def test_new_script_19_package_settings_table(synthetic_archive: Path, tmp_path: Path) -> None:
    out_dir = tmp_path / "out_new19"
    mod = _load_script(FIG_DIR / "make_tab_package_settings.py", "_test_tab_package_settings")
    mod.main(["--results-root", str(synthetic_archive), "--out", str(out_dir)])
    tex = (out_dir / "tab_package_settings.tex").read_text(encoding="utf-8")
    assert r"\label{tab:package-settings}" in tex
    assert "jamica" in tex and "pAMICA" in tex and "Fortran" in tex


def test_new_script_20_mixed_precision_comparison(synthetic_archive: Path, tmp_path: Path) -> None:
    out_dir = tmp_path / "out_new20"
    mod = _load_script(FIG_DIR / "make_mixed_precision_comparison.py", "_test_mixed_precision")
    mod.main(["--results-root", str(synthetic_archive), "--out", str(out_dir)])
    assert (out_dir / "fig_mixed_precision_comparison.pdf").is_file()
    assert (out_dir / "fig_mixed_precision_comparison.png").is_file()
    assert (out_dir / "mixed_precision_summary.csv").is_file()
    tex = (out_dir / "tab_mixed_precision_comparison.tex").read_text(encoding="utf-8")
    assert r"\label{tab:mixed-precision}" in tex
    assert "ds004505" in tex or "Table tennis" in tex
