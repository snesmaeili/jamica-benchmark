"""Unit tests for style.py, all rewired paper figure/table scripts, and new scripts (#18, #19, #20).

Every test operates strictly on synthetic fixtures under ``tmp_path`` in the
archive ``results/<study>/aggregated/`` layout and writes outputs strictly to
``tmp_path / "out"`` (never touching the git working tree or campaign data).
"""
from __future__ import annotations

import csv
import gzip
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
        st.add_panel_letters(fig, [[("A", "First", axes[0, 0]), ("B", "Second", axes[0, 1])]])
        axes[0, 0].plot([0, 1], [0, 1], color=st.impl_color("jamica"))
        pdf_p, png_p = st.save_figure_pair(fig, tmp_path / "out", "style_smoke")
        assert pdf_p.is_file() and pdf_p.stat().st_size > 0
        assert png_p.is_file() and png_p.stat().st_size > 0
    assert plt.rcParams["savefig.dpi"] == orig_dpi


# ---------------------------------------------------------------------------
# Full-panel synthetic archive fixture (results/<study>/aggregated/)
# ---------------------------------------------------------------------------
@pytest.fixture
def synthetic_archive(tmp_path: Path) -> Path:
    root = tmp_path / "archive"
    results = root / "results"
    rng = np.random.default_rng(7)

    # 1) realeeg + realeeg_mixed (ds004505=25 subj, ds004504=12, ds004621=12)
    realeeg_fields = [
        "dataset", "subject", "method", "backend", "device", "random_seed",
        "n_channels_input", "n_channels_ica", "n_components", "rank",
        "n_channels", "n_samples", "sfreq", "duration_min",
        "kappa_channels", "kappa_effective",
        "max_iter", "n_iter_actual", "n_iter", "converged", "converged_before_cap",
        "stopping_reason", "timing_valid",
        "mir_kbits_s", "remnant_pmi_percent", "nd_5_percent", "nd_10_percent",
        "iclabel_brain_percent", "iclabel_brain_pct",
        "fit_runtime_s", "fit_time_s", "peak_vram_gb",
    ]
    ds_specs = [
        ("ds004505", 25, 120, 64, 1.00, 2.6, 52.0),
        ("ds004504", 12, 19, 15, 0.45, 1.3, 13.5),
        ("ds004621", 12, 127, 64, 1.18, 2.9, 60.0),
    ]
    for ds, n_subj, nch, ncomp, t_scale, v_base, dur_base_min in ds_specs:
        rows_f64 = []
        rows_mix = []
        for s_idx in range(1, n_subj + 1):
            sub = f"sub-{s_idx:02d}"
            dur_min = round(dur_base_min + 0.8 * s_idx, 2)
            n_samp = int(round(dur_min * 60.0 * 250.0))
            k_ch = round(n_samp / (nch ** 2), 2)
            k_ef = round(n_samp / (ncomp ** 2), 2)
            for meth, backend, dev, mir_b, rpmi, dip5, dip10, brain, t_s, max_it, n_it, conv, reason in [
                ("AMICA-Python (JAX-GPU)", "jax", "gpu", 10.5, 4.2, 42.0, 58.0, 35.0, 38.0, 3000, 3000, False, "max_iter"),
                ("Picard", "cpu", "cpu", 9.8, 5.1, 39.0, 54.0, 33.0, 175.0, 5000, 63, True, "converged"),
                ("Infomax", "cpu", "cpu", 9.5, 5.5, 37.0, 52.0, 31.0, 60.0, 5000, 82, True, "converged"),
                ("FastICA", "cpu", "cpu", 9.1, 6.3, 34.0, 49.0, 28.0, 96.0, 5000, 195, True, "converged"),
            ]:
                jitter = float(rng.normal(0.0, 0.08))
                ft = round(t_s * t_scale * (0.85 + 0.015 * s_idx + abs(jitter) * 0.4), 3)
                vr = round(v_base * (0.92 + 0.01 * s_idx + abs(jitter) * 0.2), 3)
                row = {
                    "dataset": ds, "subject": sub, "method": meth, "backend": backend,
                    "device": dev, "random_seed": 42,
                    "n_channels_input": nch, "n_channels_ica": nch,
                    "n_components": ncomp, "rank": ncomp,
                    "n_channels": nch, "n_samples": n_samp, "sfreq": 250.0,
                    "duration_min": dur_min, "kappa_channels": k_ch, "kappa_effective": k_ef,
                    "max_iter": max_it, "n_iter_actual": n_it, "n_iter": n_it,
                    "converged": conv, "converged_before_cap": conv,
                    "stopping_reason": reason, "timing_valid": True,
                    "mir_kbits_s": round(mir_b + jitter, 4),
                    "remnant_pmi_percent": round(rpmi + abs(jitter), 3),
                    "nd_5_percent": "" if ds == "ds004505" else round(dip5 + jitter * 5, 2),
                    "nd_10_percent": "" if ds == "ds004505" else round(dip10 + jitter * 5, 2),
                    "iclabel_brain_percent": round(brain + jitter * 4, 2),
                    "iclabel_brain_pct": round(brain + jitter * 4, 2),
                    "fit_runtime_s": ft, "fit_time_s": ft, "peak_vram_gb": vr,
                }
                rows_f64.append(row)
                if meth == "AMICA-Python (JAX-GPU)":
                    row_m = dict(row)
                    row_m["mir_kbits_s"] = round(row["mir_kbits_s"] + float(rng.normal(-0.001, 0.0025)), 4)
                    row_m["fit_runtime_s"] = round(ft * float(rng.uniform(0.58, 0.66)), 3)
                    row_m["fit_time_s"] = row_m["fit_runtime_s"]
                    row_m["peak_vram_gb"] = round(vr * float(rng.uniform(0.62, 0.70)), 3)
                    rows_mix.append(row_m)
        _write_csv(results / "realeeg/aggregated" / ds / "benchmark_results.csv", realeeg_fields, rows_f64)
        _write_csv(results / "realeeg_mixed/aggregated" / ds / "benchmark_results.csv", realeeg_fields, rows_mix)

    # realeeg_cpu_timed (5 paired timing-valid CPU recordings for Fig 4A)
    cpu_timed_rows = []
    for s_idx, sub, scale in [
        (1, "sub-01", 0.78),
        (2, "sub-02", 1.22),
        (4, "sub-04", 0.96),
        (9, "sub-09", 1.02),
        (19, "sub-19", 1.05),
    ]:
        for meth, base_t, max_it, n_it in [
            ("Infomax", 60.0, 5000, 82),
            ("FastICA", 96.0, 5000, 195),
            ("Picard", 175.0, 5000, 63),
            ("AMICA-Python (JAX-CPU)", 4200.0, 3000, 3000),
        ]:
            rt = round(base_t * scale * float(rng.uniform(0.92, 1.08)), 3)
            cpu_timed_rows.append({
                "subject": sub, "method": meth,
                "max_iter": max_it, "n_iter_actual": n_it,
                "fit_runtime_s": rt, "fit_time_s": rt,
                "timing_valid": True,
            })
    _write_csv(
        results / "realeeg_cpu_timed/aggregated/benchmark_timing_results.csv",
        ["subject", "method", "max_iter", "n_iter_actual", "fit_runtime_s", "fit_time_s", "timing_valid"],
        cpu_timed_rows,
    )

    # Uncompressed iteration_trace.csv for Fig S3 (matches aggregate_to_csvs.py on main)
    trace_path = results / "realeeg/aggregated/ds004505/iteration_trace.csv"
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    iters = np.arange(1, 3001, dtype=int)
    with trace_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["subject", "method", "iteration", "log_likelihood", "step_size", "gradient_norm"])
        for s_idx in range(1, 26):
            sub = f"sub-{s_idx:02d}"
            if s_idx <= 22:
                # Terminal median delta > 1e-9 (e.g. ~5e-7 to 2e-5)
                tail_slope = 5e-7 * (1.0 + 0.4 * s_idx)
                base_curve = -1.6 + 0.35 * (1.0 - np.exp(-iters / 120.0)) + tail_slope * iters
            else:
                # Terminal median delta <= 1e-9 without 4 consecutive increments < 1e-9:
                # smooth climb to iter 2700 (all increments > 1e-8), then 2-down / 1-up oscillation
                step_inc = np.where(iters <= 2700, 1e-4 * np.exp(-iters / 400.0) + 5e-8, np.where((iters % 3) == 0, 2e-9, -5e-10))
                base_curve = -1.6 + np.cumsum(step_inc)
            for it, ll_v in zip(iters, base_curve):
                w.writerow([sub, "AMICA-Python (JAX-GPU)", int(it), f"{ll_v:.12f}", "", ""])

    # Fig 1 empirical densities (3 ICs x 41 bins for make_figure1)
    xs_grid = np.linspace(-4.0, 4.0, 41)
    fig1_rows = []
    for comp, mean_rho in [(3, 1.08), (11, 1.45), (27, 1.92)]:
        pdf_fit = np.exp(-np.abs(xs_grid) ** mean_rho)
        pdf_fit /= pdf_fit.sum() * (xs_grid[1] - xs_grid[0])
        pdf_emp = np.clip(pdf_fit * rng.uniform(0.88, 1.12, size=xs_grid.size), 1e-4, None)
        for xv, ev, fv in zip(xs_grid, pdf_emp, pdf_fit):
            fig1_rows.append({
                "component": comp, "mean_rho": mean_rho,
                "activation": round(float(xv), 6),
                "empirical_density": round(float(ev), 6),
                "fitted_density": round(float(fv), 6),
            })
    _write_csv(
        results / "realeeg/aggregated/fig1_empirical_densities.csv",
        ["component", "mean_rho", "activation", "empirical_density", "fitted_density"],
        fig1_rows,
    )
    _write_json(
        results / "realeeg/aggregated/fig1_empirical_densities_audit.json",
        {"subject": "sub-01", "source": "synthetic_fixture"},
    )

    # STUDY.md files for #19 package settings table
    (results / "block_sweep_cpu/STUDY.md").parent.mkdir(parents=True, exist_ok=True)
    (results / "block_sweep_cpu/STUDY.md").write_text(
        "# Study: block_sweep_cpu\n\n## Settings\n"
        "- `jamica`: float64/mixed, 64 threads, min_dll=1e-9, early_stop=off\n"
        "- `pAMICA`: float64, 64 threads, max_iter=250\n"
        "- `Fortran AMICA`: float64, 64 threads, max_iter=250\n",
        encoding="utf-8",
    )

    # 2) parity_fortran (Fig 2 Panels A & B + tab_correctness)
    _write_csv(
        results / "parity_fortran/aggregated/parity_summary.csv",
        ["cell_id", "abs_ll_diff", "max_abs_w_diff", "min_matched_corr", "status"],
        [
            {"cell_id": "single_model_f64", "abs_ll_diff": 1.2e-11, "max_abs_w_diff": 3.4e-10, "min_matched_corr": 0.999999, "status": "PASS"},
            {"cell_id": "chunked_65k_f64", "abs_ll_diff": 2.1e-11, "max_abs_w_diff": 4.0e-10, "min_matched_corr": 0.999999, "status": "PASS"},
        ],
    )
    _write_json(
        results / "parity_fortran/aggregated/fig2_reference_evidence.json",
        {
            "complete": True,
            "panel_a": [
                {
                    "label": "Synthetic 6 ch\n(K=1, Newton)",
                    "relative_ll_difference_pct": 1.2e-6,
                    "worst_row_correlation": 0.99999999,
                    "fixture": {"max_iter": 1000, "n_samples": 20000},
                    "source": "fixture/k1_newton",
                },
                {
                    "label": "Synthetic 6 ch\n(K=3, Newton)",
                    "relative_ll_difference_pct": 2.8e-6,
                    "worst_row_correlation": 0.99999995,
                    "fixture": {"max_iter": 1000, "n_samples": 20000},
                    "source": "fixture/k3_newton",
                },
                {
                    "label": "Synthetic 6 ch\n(K=3, natural gradient)",
                    "relative_ll_difference_pct": 3.5e-6,
                    "worst_row_correlation": 0.99999992,
                    "fixture": {"max_iter": 1000, "n_samples": 20000},
                    "source": "fixture/k3_ng",
                },
                {
                    "label": "ds004505 sub-01 (64 PCs)",
                    "absolute_ll_difference": 6.4e-7,
                    "relative_ll_difference_pct": 4.5e-5,
                    "mean_row_correlation": 0.99999,
                    "worst_row_correlation": 0.9999991,
                    "source": "fixture/real_sub01",
                },
            ],
            "backend": {
                "n_subjects": 25,
                "median_worst_row_correlation": {
                    "jax_gpu_vs_jax_cpu": 0.999998,
                    "jax_gpu_vs_numpy": 0.999995,
                },
                "maximum_absolute_mir_difference_kbits_s": 0.0004,
                "source": "fixture/backend",
            },
            "chunking": {
                "n_components": 64,
                "n_samples": 166800,
                "max_iter": 100,
                "chunk_size": 65536,
                "absolute_final_ll_difference": 1.42e-11,
                "unmixing_frobenius_relative_error": 3.18e-10,
                "source": "fixture/chunking",
            },
            "mne": {
                "tests_selected": 42,
                "python_ci_versions": "3.10-3.13",
                "ci_operating_systems": 3,
                "transform_inverse_frobenius_relative_residual": 1.8e-15,
                "source": "fixture/mne",
            },
            "free_init_summary": {
                "n_seeds": 5,
                "seeds": [0, 1, 2, 3, 4],
                "max_iter": 500,
                "relative_ll_difference_pct": {
                    "median": 2.45e-4,
                    "min": 8.10e-5,
                    "max": 9.30e-4,
                },
                "worst_row_correlation": {
                    "median": 0.9999821,
                    "min": 0.9994120,
                    "max": 0.9999985,
                },
                "all_passed": True,
                "sources": [f"fixture/free_init_K3_newton_seed{i}.json" for i in range(5)],
            },
            "limitations": ["Synthetic fixture for automated figure verification."],
        },
    )
    dens_rows = []
    for k in range(18):
        a = round(0.15 + 0.03 * k, 4)
        mu = round(-0.4 + 0.05 * k, 4)
        beta = round(0.6 + 0.08 * k, 4)
        rho = round(1.05 + 0.05 * k, 4)
        dens_rows.append({
            "alpha_fortran": a, "alpha_python": round(a + 1e-5, 6),
            "mu_fortran": mu, "mu_python": round(mu - 1e-5, 6),
            "beta_fortran": beta, "beta_python": round(beta + 2e-5, 6),
            "rho_fortran": rho, "rho_python": round(rho - 1e-5, 6),
        })
    _write_csv(
        results / "parity_fortran/aggregated/fig2_reference_density.csv",
        ["alpha_fortran", "alpha_python", "mu_fortran", "mu_python", "beta_fortran", "beta_python", "rho_fortran", "rho_python"],
        dens_rows,
    )

    # 3) synthetic_v2 (Fig 2 Panels C & D with 20 seeds + v2-only tab_synthetic_recovery)
    synth_csv_fields = [
        "schema_version", "jamica_commit", "condition", "seed", "method_tag",
        "gt_r_topo_median", "gt_r_source_median", "gt_amari_index", "gt_mir_vs_truth_kbits_s",
    ]
    for subdir, regime_off, bud_boost in [
        ("synthetic_v2_mixed", -0.02, 0.0),
        ("synthetic_v2_mixed_amica10k", -0.02, 0.03),
    ]:
        s_rows = []
        for cond, c_pen in [("clean", 0.0), ("noise", 0.08), ("noise_eog", 0.10), ("noise_ecg", 0.09), ("full", 0.14)]:
            for seed in range(10):
                for mtag, base_r, base_amari, base_mir in [
                    ("jax_gpu", 0.96 + bud_boost, 0.04, 109.2),
                    ("picard", 0.91, 0.08, 108.9),
                    ("infomax", 0.87, 0.11, 111.5),
                    ("fastica", 0.84, 0.14, 109.0),
                ]:
                    jit = 0.002 * (seed - 4.5)
                    r_top = min(0.999, max(0.3, base_r + regime_off - c_pen + jit))
                    r_src = min(0.999, max(0.1, base_r - 1.5 * c_pen + jit))
                    amari = max(0.005, base_amari + 0.5 * c_pen - jit)
                    s_rows.append({
                        "schema_version": "v2",
                        "jamica_commit": "08205729a8cddd27d8b2d010668cc8ca2bcbc769",
                        "condition": cond,
                        "seed": seed,
                        "method_tag": mtag,
                        "gt_r_topo_median": round(r_top, 4),
                        "gt_r_source_median": round(r_src, 4),
                        "gt_amari_index": round(amari, 4),
                        "gt_mir_vs_truth_kbits_s": round(base_mir + jit * 10.0, 2),
                    })
        _write_csv(results / "synthetic_v2/aggregated" / subdir / "synthetic_results.csv", synth_csv_fields, s_rows)
    topo_dir = results / "synthetic_v2/aggregated/fig2_topography_data"
    topo_methods = [
        ("amica_3000", "AMICA 3,000", 3000, "max_iter", 0.95),
        ("amica_10000", "AMICA 10,000", 10000, "max_iter", 0.97),
        ("picard", "Picard", 120, "converged", 0.91),
        ("extended_infomax", "Ext. Infomax", 512, "max_iter", 0.87),
        ("fastica", "FastICA", 200, "converged", 0.82),
    ]
    matched_rows = []
    for seed_idx in range(1, 21):
        data_seed = seed_idx * 101
        seed_shift = float(rng.normal(0.0, 0.008))
        for src_idx in range(32):
            difficulty = 0.0 if src_idx < 29 else 0.14
            for m_key, _, _, _, base_r in topo_methods:
                val = float(np.clip(base_r + seed_shift - difficulty + rng.normal(0.0, 0.025), 0.35, 0.998))
                matched_rows.append({
                    "data_seed": data_seed,
                    "planted_source_index": src_idx,
                    "method": m_key,
                    "abs_r": round(val, 5),
                })
    _write_csv(
        topo_dir / "matched_topographies.csv",
        ["data_seed", "planted_source_index", "method", "abs_r"],
        matched_rows,
    )
    _write_csv(
        topo_dir / "topography_recovery_summary.csv",
        ["method", "median_abs_r"],
        [{"method": m[0], "median_abs_r": m[4]} for m in topo_methods],
    )
    _write_csv(
        topo_dir / "panel_d_selected_sources.csv",
        ["rank", "planted_source_index", "source_label", "source_hemi", "q_best_method"],
        [
            {"rank": 1, "planted_source_index": 29, "source_label": "deep_lh", "source_hemi": "lh", "q_best_method": 0.81},
            {"rank": 2, "planted_source_index": 30, "source_label": "deep_rh", "source_hemi": "rh", "q_best_method": 0.79},
            {"rank": 3, "planted_source_index": 31, "source_label": "occ_mid", "source_hemi": "lh", "q_best_method": 0.76},
        ],
    )
    _write_csv(
        topo_dir / "method_configuration.csv",
        ["method", "display_name", "actual_n_iter", "stopping_reason"],
        [{"method": m[0], "display_name": m[1], "actual_n_iter": m[2], "stopping_reason": m[3]} for m in topo_methods],
    )
    _write_json(topo_dir / "figure2_topography_manifest.json", {"simulation": {"n_sources": 32, "n_sensors": 32}})
    # 32 scalp 2D sensor positions on a disk + smooth dipole-like fields
    angles = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    radii = np.where(np.arange(32) % 2 == 0, 0.075, 0.042)
    pos_2d = np.column_stack([radii * np.cos(angles), radii * np.sin(angles)])
    A_true = np.zeros((32, 32), dtype=float)
    for j in range(32):
        cx, cy = pos_2d[j]
        A_true[:, j] = np.exp(-((pos_2d[:, 0] - cx) ** 2 + (pos_2d[:, 1] - cy) ** 2) / 0.004) - 0.35
    np.savez(
        topo_dir / "figure2_topography_maps.npz",
        sensor_positions=pos_2d,
        A_true=A_true,
        A_est_aligned_amica_3000=A_true + rng.normal(0, 0.04, A_true.shape),
        A_est_aligned_amica_10000=A_true + rng.normal(0, 0.03, A_true.shape),
        A_est_aligned_picard=A_true + rng.normal(0, 0.07, A_true.shape),
        A_est_aligned_extended_infomax=A_true + rng.normal(0, 0.09, A_true.shape),
        A_est_aligned_fastica=A_true + rng.normal(0, 0.12, A_true.shape),
    )

    # 4) fixed_workload + iter_curve + memory_pairs (for Fig 4 Panels B & C + iter_curve)
    _write_csv(
        results / "fixed_workload/aggregated/fixed_workload_summary.csv",
        ["implementation", "device", "n_iter", "fit_time_s", "ms_per_iter", "peak_rss_gb", "abs_ll_diff_vs_ref", "worst_matched_corr_vs_ref"],
        [
            {"implementation": "amica_python_jax", "device": "cpu", "n_iter": 100, "fit_time_s": 110.0, "ms_per_iter": 1100.0, "peak_rss_gb": 2.4, "abs_ll_diff_vs_ref": 0.0, "worst_matched_corr_vs_ref": 1.0},
            {"implementation": "pyamica_torch", "device": "cpu", "n_iter": 100, "fit_time_s": 180.0, "ms_per_iter": 1800.0, "peak_rss_gb": 3.1, "abs_ll_diff_vs_ref": 1.0e-5, "worst_matched_corr_vs_ref": 0.9998},
            {"implementation": "fortran_amica17", "device": "cpu", "n_iter": 100, "fit_time_s": 220.0, "ms_per_iter": 2200.0, "peak_rss_gb": 1.9, "abs_ll_diff_vs_ref": 1.0e-6, "worst_matched_corr_vs_ref": 0.9999},
        ],
    )
    W_eye = np.eye(64, dtype=float).tolist()
    for impl, dev, t_s, ver in [
        ("amica_python_jax_chunked", "gpu", 28.5, "0.3.0"),
        ("amica_python_jax", "cpu", 112.0, "0.3.0"),
        ("scott_huberty_torch", "cpu", 320.0, "0.1.2"),
        ("pyamica_torch", "cpu", 195.0, "0.3.0"),
        ("pamica_torch", "cpu", 260.0, "0.4.1.dev2"),
        ("fortran_amica17", "cpu", 215.0, "1.7"),
    ]:
        _write_json(
            results / f"fixed_workload/aggregated/{impl}_sub-01_seed0_result.json",
            {
                "implementation": impl, "device": dev, "package_version": ver,
                "n_components": 64, "n_samples": 785328, "n_iter": 100, "max_iter": 100,
                "fit_time_s": t_s, "ll_final": -1.12, "W": W_eye,
            },
        )

    # Paired fullbatch vs chunked host RSS (sub-01..sub-06) + mem_comparison_table.csv
    mem_table_rows = []
    for s_idx, (nsamp, rss_fb, rss_ch) in enumerate(
        [(785328, 12.4, 2.5), (890000, 14.1, 2.8), (1020000, 16.5, 3.1), (1140000, 18.8, 3.4), (1250000, 21.4, 3.7), (1360000, 24.6, 4.0)],
        start=1,
    ):
        sub = f"sub-{s_idx:02d}"
        _write_json(
            results / f"memory_pairs/aggregated/{sub}/amica_python_jax_{sub}_seed0_result.json",
            {"implementation": "amica_python_jax", "device": "cpu", "n_components": 64, "n_samples": nsamp, "n_iter": 60, "max_iter": 60, "peak_rss_gb": rss_fb},
        )
        _write_json(
            results / f"memory_pairs/aggregated/{sub}/amica_python_jax_chunked_{sub}_seed0_result.json",
            {"implementation": "amica_python_jax_chunked", "device": "cpu", "n_components": 64, "n_samples": nsamp, "n_iter": 60, "max_iter": 60, "peak_rss_gb": rss_ch},
        )
    # 1-subject memory_rows cross-check JSON + CSV
    _write_json(
        results / "memory_pairs/aggregated/cpu/sub01/amica_python_jax_result.json",
        {"implementation": "amica_python_jax", "device": "cpu", "n_components": 64, "n_samples": 785328, "max_iter": 100, "n_iter": 100, "peak_rss_gb": 12.4, "baseline_rss_gb": 0.5, "delta_rss_gb": 11.9, "peak_vram_gb": None},
    )
    mem_table_rows.append({"implementation": "amica_python_jax", "device": "cpu", "peak_rss_gb": 12.4, "peak_vram_gb": ""})
    _write_csv(results / "memory_pairs/aggregated/mem_comparison_table.csv", ["implementation", "device", "peak_rss_gb", "peak_vram_gb"], mem_table_rows)

    ic_per_run_rows = []
    ic_slope_rows = []
    # Three synthetic recordings spanning all three benchmark cohorts (purely synthetic FIXTURE numbers)
    for ds_id, subj_id, n_c, n_s, scale in [
        ("ds004505", "sub-01", 64, 700000, 1.00),
        ("ds004504", "sub-037", 15, 180000, 0.14),
        ("ds004621", "sub-01", 64, 175000, 0.32),
    ]:
        for dev, impl, dtype, n_pts, base_t, base_rss, base_vram, d_ll, w_r in [
            ("cpu", "amica_python_jax", "float64", 4, 180.0, 2.2, "", 0.0, 1.0),
            ("cpu", "amica_python_jax_chunked", "float64", 4, 120.0, 1.4, "", 2.0e-6, 0.9999),
            ("cpu", "amica_python_jax_mixed", "mixed", 4, 55.0, 1.1, "", 5.0e-5, 0.9995),
            ("cpu", "fortran_amica17", "float64", 4, 150.0, 1.8, "", 1.0e-5, 0.9998),
            ("cpu", "pyamica_torch", "float64", 4, 290.0, 2.9, "", 1.0e-4, 0.9994),
            ("cpu", "scott_huberty_torch", "float64", 3, 340.0, 3.3, "", 2.0e-4, 0.9988),
            ("cpu", "pamica_torch", "float64", 4, 370.0, 3.5, "", 3.0e-4, 0.9985),
            ("gpu", "amica_python_jax_chunked", "float64", 4, 18.0, 1.5, 2.4, 1.0e-5, 0.9999),
            ("gpu", "amica_python_jax_mixed", "mixed", 4, 12.0, 1.4, 1.7, 4.0e-5, 0.9996),
            ("gpu", "scott_huberty_torch", "float64", 4, 48.0, 2.1, 3.6, 2.0e-4, 0.9989),
        ]:
            t1000 = round(base_t * scale, 2)
            t100 = round(t1000 * 0.12, 2)
            ms_it = round((t1000 - t100) / 900.0 * 1000.0, 2)
            ic_per_run_rows.append({
                "device": dev, "dataset": ds_id, "subject": subj_id,
                "n_components": n_c, "n_samples": n_s, "n_iter": 100,
                "implementation": impl, "fit_time_s": t100, "peak_rss_gb": base_rss, "ll_final": -1.1,
            })
            ic_per_run_rows.append({
                "device": dev, "dataset": ds_id, "subject": subj_id,
                "n_components": n_c, "n_samples": n_s, "n_iter": 1000,
                "implementation": impl, "fit_time_s": t1000, "peak_rss_gb": base_rss, "ll_final": -1.0,
            })
            ic_slope_rows.append({
                "device": dev, "dataset": ds_id, "subject": subj_id,
                "implementation": impl, "dtype": dtype, "n_points": n_pts,
                "headline_iter": 1000, "headline_fit_time_s": t1000,
                "ms_per_iter_ols": ms_it, "startup_s_ols": round(t100 * 0.2, 2),
                "peak_rss_gb": base_rss, "gnu_time_max_rss_gb": base_rss,
                "peak_vram_gb": base_vram, "nvml_peak_vram_gb": base_vram,
                "ll_final": round(-1.0 - d_ll, 6),
                "abs_ll_diff_vs_ref": d_ll, "worst_matched_corr_vs_ref": w_r,
            })
    _write_csv(
        results / "iter_curve/aggregated/iter_curve_per_run.csv",
        ["device", "dataset", "subject", "n_components", "n_samples", "n_iter", "implementation", "fit_time_s", "peak_rss_gb", "ll_final"],
        ic_per_run_rows,
    )
    _write_csv(
        results / "iter_curve/aggregated/iter_curve_slopes.csv",
        [
            "device", "dataset", "subject", "implementation", "dtype", "n_points",
            "headline_iter", "headline_fit_time_s", "ms_per_iter_ols", "startup_s_ols",
            "peak_rss_gb", "gnu_time_max_rss_gb", "peak_vram_gb", "nvml_peak_vram_gb",
            "ll_final", "abs_ll_diff_vs_ref", "worst_matched_corr_vs_ref",
        ],
        ic_slope_rows,
    )

    # 5) multimodel (ALL 4 real-EEG datasets + BOTH phase surrogates + synthetic_summary.json + DEMO_NPZ for 6-panel Fig 5!)
    mm_dir = results / "multimodel/aggregated"
    mm_cohorts = [
        ("mmbench_ds004505", 120, 0.048, False),
        ("mmbench_ds004505_ch19", 19, 0.036, False),
        ("mmbench_ds004504", 19, 0.025, False),
        ("mmbench_ds004621", 127, 0.030, False),
        ("mmbench_ds004505_surr", 120, 0.012, True),
        ("mmbench_ds004504_surr", 19, 0.009, True),
    ]
    mm_per_fit_rows = []
    for cohort_dir, n_ch, gain_scale, is_surr in mm_cohorts:
        cpath = mm_dir / cohort_dir
        cpath.mkdir(parents=True, exist_ok=True)
        for s_idx in (1, 2, 3):
            for M in range(1, 11):
                ll_v = -1.45 + gain_scale * np.log1p(M - 1) / np.log1p(9) + float(rng.normal(0.0, 0.0015))
                gm = np.linspace(1.3, 0.7, M)
                gm = gm / gm.sum()
                neff_v = float(np.exp(-(gm * np.log(gm + 1e-300)).sum()))
                post = np.tile(gm[:, None], (1, 20))
                npz_file = cpath / f"{cohort_dir}_sub-{s_idx:02d}_M{M}.npz"
                np.savez(
                    npz_file,
                    subject=np.array(s_idx),
                    num_models=np.array(M),
                    skipped_underpowered=np.array(False),
                    gm=gm,
                    model_posteriors_ds=post,
                    sfreq=np.array(250.0),
                    post_downsample_step=np.array(25),
                    ll_final=np.array(ll_v),
                    n_iter=np.array(2000),
                    max_iter=np.array(2000),
                    n_components=np.array(16),
                    n_samples=np.array(150000),
                    device=np.array("gpu"),
                    ch_names=np.array([f"Ch{i}" for i in range(n_ch)]),
                )
                mm_per_fit_rows.append({
                    "cohort": cohort_dir,
                    "subject": f"sub-{s_idx:02d}",
                    "n_components": 16,
                    "M": M,
                    "is_surrogate": is_surr,
                    "ll_final": round(ll_v, 8),
                    "effective_models": round(neff_v, 6),
                    "fit_time_s": 10.0 * M,
                    "converged": True,
                    "harness_commit": "5bb00f3",
                    "jamica_commit": "0820572",
                    "file": str(npz_file),
                })
    _write_csv(
        mm_dir / "multimodel_per_fit.csv",
        ["cohort", "subject", "n_components", "M", "is_surrogate", "ll_final",
         "effective_models", "fit_time_s", "converged", "harness_commit", "jamica_commit", "file"],
        mm_per_fit_rows,
    )
    # synthetic_summary.json for Panels A-C AND 10 seeds under multimodel/aggregated/synthetic/seed0..seed9
    for seed_idx in range(10):
        stat_list = []
        nonstat_list = []
        failed_seed = (seed_idx == 7)
        for H in range(1, 11):
            gm = (np.ones(H) / H).tolist()
            stat_ll = -1.25 + (0.00004 + 0.000002 * seed_idx) * (H - 1)
            stat_list.append({
                "H": H, "ll": stat_ll, "gm": gm, "n_eff": 1.0 + 0.08 * (H - 1),
                "switching_rate_hz": 0.02, "model_error": 0.03 + 0.002 * (H - 1), "sir_db": 22.0 - 0.1 * (H - 1),
            })
            if failed_seed and H == 3:
                gain_ns = 0.18
                sir_ns = 14.2
                err_ns = 0.045
                neff_ns = 2.15
            else:
                gain_ns = 0.24 * (1.0 - np.exp(-0.85 * min(H - 1, 2))) + 0.0001 * max(0, H - 3) + 0.0002 * seed_idx
                sir_ns = 11.5 + 10.5 * (1.0 if H >= 3 else (H - 1) / 2.0) - 0.15 * max(0, H - 3)
                err_ns = 0.24 if H == 1 else (0.11 if H == 2 else 0.00012 + 0.00001 * seed_idx)
                neff_ns = float(min(H, 3.0) + 0.02 * max(0, H - 3))
            nonstat_list.append({
                "H": H, "ll": -1.45 + gain_ns, "gm": gm, "n_eff": neff_ns,
                "switching_rate_hz": 0.08, "model_error": err_ns, "sir_db": sir_ns,
            })
        s_base = stat_list[0]["ll"]
        seed_doc = {
            "config": {"max_iter": 2000, "seed": seed_idx, "tseg": 50000, "n_regimes": 3, "sfreq": 250.0},
            "stationary": stat_list,
            "non_stationary": nonstat_list,
            "delta_ll_stationary": {
                str(e["H"]): {"delta": e["ll"] - s_base} for e in stat_list if e["H"] > 1
            },
        }
        _write_json(mm_dir / f"synthetic/seed{seed_idx}/synthetic_summary.json", seed_doc)
        if seed_idx == 0:
            _write_json(mm_dir / "synthetic_summary.json", seed_doc)

    # Aggregated multimodel CSVs for table scripts
    _write_csv(
        mm_dir / "multimodel_cohort_summary.csv",
        ["cohort", "M", "n_subjects", "delta_ll_vs_M1_median", "delta_ll_vs_M1_iqr", "effective_models_median", "converged_frac"],
        [
            {"cohort": "mmbench_ds004505", "M": 1, "n_subjects": 10, "delta_ll_vs_M1_median": 0.0, "delta_ll_vs_M1_iqr": 0.0, "effective_models_median": 1.0, "converged_frac": 1.0},
            {"cohort": "mmbench_ds004505", "M": 3, "n_subjects": 10, "delta_ll_vs_M1_median": 0.042, "delta_ll_vs_M1_iqr": 0.011, "effective_models_median": 2.6, "converged_frac": 0.9},
            {"cohort": "mmbench_ds004505_surr", "M": 1, "n_subjects": 10, "delta_ll_vs_M1_median": 0.0, "delta_ll_vs_M1_iqr": 0.0, "effective_models_median": 1.0, "converged_frac": 1.0},
            {"cohort": "mmbench_ds004505_surr", "M": 3, "n_subjects": 10, "delta_ll_vs_M1_median": 0.003, "delta_ll_vs_M1_iqr": 0.002, "effective_models_median": 1.1, "converged_frac": 1.0},
        ],
    )
    _write_csv(
        mm_dir / "multimodel_synthetic_summary.csv",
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

    # 7) sweep_cpu + sweep_gpu (exact 26-column SUMMARY_HEADER schema from aggregate_chunk_sweep.py)
    sweep_fields = [
        "device", "max_iter", "impl", "chunk", "n_cells", "n_subjects", "subjects",
        "t_pooled_median", "t_subj_median", "t_subj_p25", "t_subj_p75", "mem_median",
        "s_per_iter_median", "ll_median", "n_iter_min", "n_iter_median", "n_iter_max",
        "n_samples_min", "n_samples_max",
        "s_per_iter_per_1m_median",
        "s_per_iter_per_1m_p25_selected", "s_per_iter_per_1m_p75_selected", "s_per_iter_per_1m_iqr_selected",
        "s_per_iter_per_1m_p25_r1", "s_per_iter_per_1m_p75_r1", "s_per_iter_per_1m_iqr_r1",
    ]

    def _make_sweep_row(
        device: str,
        max_iter: int,
        impl: str,
        chunk: str,
        val: float,
        mem: float,
        ll: float = -1.12,
        r1_lo_scale: float = 0.92,
        r1_hi_scale: float = 1.15,
        n_subjects: int = 25,
    ) -> dict[str, object]:
        t_med = round(val * max_iter, 2)
        p25_sel = round(val * 0.95, 5)
        p75_sel = round(val * 1.05, 5)
        p25_r1 = round(val * r1_lo_scale, 5)
        p75_r1 = round(val * r1_hi_scale, 5)
        return {
            "device": device, "max_iter": max_iter, "impl": impl, "chunk": chunk,
            "n_cells": n_subjects, "n_subjects": n_subjects, "subjects": "sub-01|sub-02",
            "t_pooled_median": t_med, "t_subj_median": t_med,
            "t_subj_p25": round(t_med * 0.92, 2), "t_subj_p75": round(t_med * 1.08, 2),
            "mem_median": mem, "s_per_iter_median": round(val * 0.85, 5), "ll_median": ll,
            "n_iter_min": max_iter, "n_iter_median": max_iter, "n_iter_max": max_iter,
            "n_samples_min": 785328, "n_samples_max": 1360000,
            "s_per_iter_per_1m_median": val,
            "s_per_iter_per_1m_p25_selected": p25_sel,
            "s_per_iter_per_1m_p75_selected": p75_sel,
            "s_per_iter_per_1m_iqr_selected": round(p75_sel - p25_sel, 5),
            "s_per_iter_per_1m_p25_r1": p25_r1,
            "s_per_iter_per_1m_p75_r1": p75_r1,
            "s_per_iter_per_1m_iqr_r1": round(p75_r1 - p25_r1, 5),
        }

    # Real fir CPU block sweep has chunks 1024..1048576 + fullbatch for JAX/comparators
    # (with 1048576 partial-cohort n=20 faster than 524288 n=25 to test full-cohort filter!),
    # and chunk="auto" ONLY for jamica_numpy and jamica_numpy_mixed (NO JAX auto row!).
    cpu_block_rows = []
    cpu_chunks = ["1024", "4096", "16384", "65536", "262144", "524288", "1048576", "fullbatch"]
    for impl, base_s, rss in [
        ("jamica", 0.95, 2.2),
        ("jamica_mixed", 0.58, 1.7),
        ("jamica_numpy_mixed", 5.20, 2.5),
        ("pamica", 2.40, 3.4),
        ("pyamica", 1.08, 2.9),
        ("amica_python", 1.85, 3.1),
        ("fortran", 1.45, 1.8),
    ]:
        for ch_idx, ch in enumerate(cpu_chunks):
            if impl == "jamica_numpy_mixed" and ch != "65536":
                continue
            if ch == "524288":
                # Fastest full-cohort (n=25) block
                val = round(base_s * 0.90, 4)
                n_sub = 25
            elif ch == "1048576":
                # Even faster partial-cohort (n=20) block that make_tab_numpy_cpu MUST exclude
                val = round(base_s * 0.82, 4)
                n_sub = 20
            else:
                val = round(base_s * (1.0 + 0.05 * abs(ch_idx - 3)), 4)
                n_sub = 25
            cpu_block_rows.append(
                _make_sweep_row("cpu", 250, impl, ch, val, round(rss * (1.0 + 0.25 * ch_idx), 3), n_subjects=n_sub)
            )
    # cauto_i250_r1 contains ONLY jamica_numpy and jamica_numpy_mixed
    cpu_block_rows.append(_make_sweep_row("cpu", 250, "jamica_numpy", "auto", 3.72, 2.9, r1_lo_scale=0.94, r1_hi_scale=1.06))
    cpu_block_rows.append(_make_sweep_row("cpu", 250, "jamica_numpy_mixed", "auto", 2.44, 2.1, r1_lo_scale=0.93, r1_hi_scale=1.08))
    # 500-iter distractor row that must be excluded by max_iter == 250 filter in make_tab_numpy_cpu.py
    cpu_block_rows.append(_make_sweep_row("cpu", 500, "jamica", "65536", 0.011, 9.99))
    _write_csv(results / "block_sweep_cpu/aggregated/fir_cpu_block_sweep_summary.csv", sweep_fields, cpu_block_rows)

    gpu_block_rows = []
    decomp_rows = []
    for impl, base_s, vram, ov_ratio in [
        ("jamica", 0.042, 4.2, 1.32),
        ("jamica_mixed", 0.026, 2.8, 1.38),
        ("pamica", 0.115, 9.5, 1.62),
        ("pyamica", 0.088, 7.2, 1.48),
        ("amica_python", 0.140, 8.4, 1.55),
    ]:
        for ch_idx, ch in enumerate(["4096", "16384", "65536", "262144", "1048576"]):
            val = round(base_s * (1.0 + 0.08 * abs(ch_idx - 2)), 5)
            act = round(vram * (0.4 + 0.45 * ch_idx), 3)
            tot = round(act * (ov_ratio - 0.03 * ch_idx), 3)
            gpu_block_rows.append(
                _make_sweep_row("gpu", 3000, impl, ch, val, tot, ll=-1.10, r1_lo_scale=0.96, r1_hi_scale=1.04)
            )
            decomp_rows.append({
                "impl": impl, "chunk": ch, "n": 25,
                "context_nvml_post_init_gb": 0.45,
                "live_alloc_gb": act,
                "reserved_gb": round(act * 1.25, 3),
                "nvml_total_gb": tot,
            })
    _write_csv(results / "block_sweep_gpu/aggregated/tamia_gpu_block_sweep_summary.csv", sweep_fields, gpu_block_rows)
    _write_csv(
        results / "block_sweep_gpu/aggregated/tamia_gpu_gpumem_decomp.csv",
        ["impl", "chunk", "n", "context_nvml_post_init_gb", "live_alloc_gb", "reserved_gb", "nvml_total_gb"],
        decomp_rows,
    )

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
            cpu_iter_rows.append(
                _make_sweep_row("cpu", mi, impl, "65536", rate, 2.4, ll=round(base_ll + ll_off, 5), r1_lo_scale=0.95, r1_hi_scale=1.05)
            )
    for mi in (250, 1000, 2000, 3000):
        base_ll = -1.20 + 0.00004 * mi
        for impl, rate, ll_off in [
            ("jamica", 0.042, 0.0),
            ("jamica_mixed", 0.026, -0.0003),
            ("pamica", 0.115, -0.0018),
        ]:
            gpu_iter_rows.append(
                _make_sweep_row("gpu", mi, impl, "65536", rate, 6.5, ll=round(base_ll + ll_off, 5), r1_lo_scale=0.96, r1_hi_scale=1.04)
            )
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
    assert "jamica_numpy" not in mod.CPU_IMPLS
    assert "jamica_numpy_mixed" not in mod.CPU_IMPLS
    out_dir = tmp_path / "out_sweep"
    assert mod.main(["--results-root", str(synthetic_archive), "--out", str(out_dir)]) == 0
    for stem in ("fig4_block_size_sweep", "figS2_gpu_memory"):
        assert (out_dir / f"{stem}.pdf").is_file() and (out_dir / f"{stem}.pdf").stat().st_size > 0
        assert (out_dir / f"{stem}.png").is_file() and (out_dir / f"{stem}.png").stat().st_size > 0
    assert not (out_dir / "fig_iterations.png").exists()
    assert not (out_dir / "fig_chunk_time_memory.png").exists()


def test_plot_iter_curve_reads_aggregated_and_emits_pdf_and_png(synthetic_archive: Path, tmp_path: Path) -> None:
    mod = _load_script(COMP_DIR / "plot_iter_curve.py", "_test_plot_iter_curve")
    out_dir = tmp_path / "out_ic"
    assert mod.main(["--results-root", str(synthetic_archive), "--out", str(out_dir)]) == 0
    assert (out_dir / "fig_iter_curve.pdf").is_file() and (out_dir / "fig_iter_curve.pdf").stat().st_size > 0
    assert (out_dir / "fig_iter_curve.png").is_file() and (out_dir / "fig_iter_curve.png").stat().st_size > 0


def test_make_main_figures_runs_original_manuscript_functions(synthetic_archive: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _load_script(FIG_DIR / "make_main_figures.py", "_test_make_main_figures")
    # Provide a local AmicaConfig stub only if jamica is not installed in the host interpreter
    if mod.AMICA_CONFIG_SOURCE is None or not mod.AMICA_CONFIG_SOURCE.exists():
        cfg_stub = tmp_path / "jamica_config_stub.py"
        cfg_stub.write_text(
            "class AmicaConfig:\n"
            "    lrate: float = 0.05\n"
            "    minlrate: float = 1e-8\n"
            "    lratefact: float = 0.5\n"
            "    rholrate: float = 0.05\n"
            "    rholratefact: float = 0.5\n"
            "    do_newton: bool = True\n"
            "    newt_start: int = 50\n"
            "    newt_ramp: int = 10\n"
            "    newtrate: float = 1.0\n"
            "    min_dll: float = 1e-9\n"
            "    use_min_dll: bool = True\n"
            "    max_decs: int = 3\n"
            "    max_incs: int = 3\n",
            encoding="utf-8",
        )
        monkeypatch.setattr(mod, "AMICA_CONFIG_SOURCE", cfg_stub)

    out_dir = tmp_path / "out_main"
    mod.main(["--results-root", str(synthetic_archive), "--out", str(out_dir)])
    for stem in (
        "fig_amica_workflow",
        "fig2_reference_agreement",
        "fig3_realeeg_benchmark",
        "fig5_runtime_iterations",
        "fig6_multimodel_stationarity",
        "figS1_convergence",
        "figS3_memory_scaling",
    ):
        assert (out_dir / f"{stem}.pdf").is_file() and (out_dir / f"{stem}.pdf").stat().st_size > 0, stem
        assert (out_dir / f"{stem}.png").is_file() and (out_dir / f"{stem}.png").stat().st_size > 0, stem
    assert not (out_dir / "fig4_runtime_memory.png").exists()
    assert not (out_dir / "figS1_dipolarity_sensitivity.png").exists()
    assert not (out_dir / "figS3_convergence.png").exists()
    stats = json.loads((out_dir / "main_figure_stats.json").read_text(encoding="utf-8"))
    assert set(stats.keys()) == {
        "figure2", "figure3", "figure5_runtime_iterations", "figure6",
        "supplementary_figure1", "supplementary_figure3",
    }
    assert len(stats["figure2"]["known_topography_recovery"]) == 5
    assert stats["figure2"]["known_topography_recovery"]["amica_3000"]["n_seeds"] == 20
    assert stats["figure2"]["known_topography_recovery"]["amica_3000"]["display_name"] == "jamica, 3,000 iterations"
    assert stats["figure2"]["known_topography_recovery"]["extended_infomax"]["display_name"] == "extended Infomax"
    assert stats["figure2"]["known_topography_recovery"]["amica_3000"]["median_mismatch_1_minus_r"] > 0.0
    assert list(stats["figure5_runtime_iterations"]["paired_fit_time_medians_s"].keys()) == [
        "jamica JAX (GPU, mixed)",
        "jamica JAX (GPU, float64)",
        "extended Infomax (CPU)",
        "FastICA (CPU)",
        "Picard (CPU)",
        "jamica JAX (CPU, float64)",
    ]
    assert len(stats["figure5_runtime_iterations"]["paired_recordings"]) == 5
    assert stats["supplementary_figure3"]["paired_chunking_memory"]["max_peak_rss_gib"] >= 24.0
    assert len(stats["figure6"]["main_figure_panels"]) == 5
    assert stats["figure6"]["selected_layout"] == "five_panel"


def test_make_figure4_paired_panel_a_fails_closed(synthetic_archive: Path, tmp_path: Path) -> None:
    """Figure 4A must fail closed on missing CSV, missing column, or missing paired subject."""
    mod = _load_script(FIG_DIR / "make_main_figures.py", "_test_fig4_fail_closed")
    out_dir = tmp_path / "out_fig4_fail"
    mod._rebind_paths(synthetic_archive, out_dir)

    # 1. Missing required paired subject (drop sub-19 from CPU timed CSV)
    timed_path = mod.BENCH_505_TIMED
    orig_timed = timed_path.read_text(encoding="utf-8")
    filtered = "\n".join(line for line in orig_timed.splitlines() if not line.startswith("sub-19,")) + "\n"
    timed_path.write_text(filtered, encoding="utf-8")
    with pytest.raises(ValueError, match="sub-19"):
        mod.make_figure4()
    timed_path.write_text(orig_timed, encoding="utf-8")

    # 2. Missing mixed-precision GPU CSV
    mix_path = mod.BENCH_505_MIXED
    orig_mix = mix_path.read_text(encoding="utf-8")
    mix_path.unlink()
    with pytest.raises(FileNotFoundError, match="realeeg_mixed"):
        mod.make_figure4()
    mix_path.write_text(orig_mix, encoding="utf-8")

    # 3. Missing fit_runtime_s column in CPU timed CSV
    timed_path.write_text("subject,method,timing_valid\nsub-01,Picard,True\n", encoding="utf-8")
    with pytest.raises(KeyError, match="fit_runtime_s"):
        mod.make_figure4()
    timed_path.write_text(orig_timed, encoding="utf-8")


def test_make_figure2_missing_parity_column_fails_closed(synthetic_archive: Path, tmp_path: Path) -> None:
    """Missing parity key or density column must fail closed naming both path and key/column."""
    mod = _load_script(FIG_DIR / "make_main_figures.py", "_test_fail_closed_parity")
    out_dir = tmp_path / "out_fail"
    mod._rebind_paths(synthetic_archive, out_dir)

    # 1. Drop a required column from fig2_reference_density.csv
    dens_path = mod.REFERENCE_DENSITY
    orig_dens = dens_path.read_text(encoding="utf-8")
    lines = orig_dens.splitlines()
    # Remove the last column (rho_python)
    trimmed = "\n".join(",".join(row.split(",")[:-1]) for row in lines) + "\n"
    dens_path.write_text(trimmed, encoding="utf-8")
    with pytest.raises(KeyError) as exc_col:
        mod.make_figure2_reference()
    assert str(dens_path) in str(exc_col.value)
    assert "rho_python" in str(exc_col.value)
    dens_path.write_text(orig_dens, encoding="utf-8")

    # 2. Drop a required key from fig2_reference_evidence.json
    ev_path = mod.REFERENCE_EVIDENCE
    orig_ev = ev_path.read_text(encoding="utf-8")
    ev_obj = json.loads(orig_ev)
    del ev_obj["panel_a"][0]["worst_row_correlation"]
    ev_path.write_text(json.dumps(ev_obj), encoding="utf-8")
    with pytest.raises(KeyError) as exc_key:
        mod.make_figure2_reference()
    assert str(ev_path) in str(exc_key.value)
    assert "worst_row_correlation" in str(exc_key.value)
    ev_path.write_text(orig_ev, encoding="utf-8")

    # 3. Panel C fails closed when data_seed is missing or fewer than 20 seeds are present
    matched_path = mod.FIG2_TOPOGRAPHY_MATCHED
    orig_matched = matched_path.read_text(encoding="utf-8")
    # 3a. Missing data_seed column
    lines_m = orig_matched.splitlines()
    no_seed = "\n".join(",".join(r.split(",")[1:]) for r in lines_m) + "\n"
    matched_path.write_text(no_seed, encoding="utf-8")
    with pytest.raises(KeyError, match="data_seed"):
        mod.make_figure2_reference()
    # 3b. Fewer than 20 seeds (only 1 seed)
    header_m = lines_m[0]
    one_seed_rows = [r for r in lines_m[1:] if r.startswith("101,")]
    matched_path.write_text("\n".join([header_m, *one_seed_rows]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="20 seeds"):
        mod.make_figure2_reference()
    matched_path.write_text(orig_matched, encoding="utf-8")


def test_make_main_figures_rebind_paths_all_under_results_root(tmp_path: Path) -> None:
    """Every data path constant must rebind strictly under --results-root (and outputs under --out)."""
    import re

    mod = _load_script(FIG_DIR / "make_main_figures.py", "_test_rebind_paths")
    custom_results = (tmp_path / "custom_results").resolve()
    custom_out = (tmp_path / "custom_out").resolve()
    mod._rebind_paths(custom_results, custom_out)

    single_data_paths = [
        "WORKSPACE", "CAMPAIGN_ROOT", "REFERENCE_EVIDENCE", "REFERENCE_DENSITY",
        "FIG2_TOPOGRAPHY_ROOT", "FIG2_TOPOGRAPHY_MATCHED",
        "FIG2_TOPOGRAPHY_SUMMARY", "FIG2_TOPOGRAPHY_SELECTED", "FIG2_TOPOGRAPHY_CONFIG",
        "FIG2_TOPOGRAPHY_MAPS", "FIG2_TOPOGRAPHY_MANIFEST", "FIG1_EMPIRICAL_DENSITIES",
        "FIG1_EMPIRICAL_AUDIT", "FIG3_SYNTHETIC_AUDIT",
        "BENCH_505", "BENCH_505_MIXED", "BENCH_505_TIMED", "BENCH_504", "BENCH_621", "ITER_TRACE",
        "MEMORY_CSV", "MEMORY_JSON_ROOT", "MEMORY_MULTISUBJECT_ROOT", "MEMORY_RECHECK_ROOT",
        "FIXED_WORKLOAD_CPU_ROOT", "SYNTHETIC_JSON",
        "MM_ROOT",
    ]
    for name in single_data_paths:
        val = getattr(mod, name).resolve()
        assert val == custom_results or custom_results in val.parents, f"{name}={val} not under {custom_results}"

    for mapping_name in (
        "RUNTIME_GPU_ROOTS", "MM_ROOTS", "SURR_ROOTS",
        "SINGLE_MODEL_SYNTHETIC_ROOTS",
    ):
        mapping = getattr(mod, mapping_name)
        assert len(mapping) > 0
        for k, v in mapping.items():
            rv = Path(v).resolve()
            assert custom_results in rv.parents, f"{mapping_name}[{k!r}]={rv} not under {custom_results}"

    for meta_key, meta in mod.MULTIMODEL_META.items():
        rv = Path(meta["root"]).resolve()
        assert custom_results in rv.parents, f"MULTIMODEL_META[{meta_key!r}]={rv} not under {custom_results}"

    for out_name in ("FIG_DIR", "FIG4_RUNTIME_AUDIT"):
        ov = getattr(mod, out_name).resolve()
        assert ov == custom_out or custom_out in ov.parents, f"{out_name}={ov} not under {custom_out}"

    # Verify typography, colour alias hygiene, and absence of deleted stubs & unused constants
    src = (FIG_DIR / "make_main_figures.py").read_text(encoding="utf-8")
    assert "_build_fig" not in src and "build_figures_from_aggregated" not in src
    for dead_const in (
        "MULTIMODEL_AUDIT_CSV", "MULTIMODEL_AUDIT_JSON", "FIG5_TWO_REGIME",
        "CONVERGENCE_AUDIT_CSV", "CONVERGENCE_AUDIT_JSON", "iteration_trace.csv.gz",
        "REFERENCE_BACKEND", "DEMO_NPZ", "COMPONENT_METRICS",
        "make_supplementary_figure1", "figS1_dipolarity_sensitivity",
    ):
        assert dead_const not in src, f"Removed symbol/path still present: {dead_const}"
    corr_src = (FIG_DIR / "make_tab_correctness.py").read_text(encoding="utf-8")
    assert "nearstock_parity_v030.json" not in corr_src
    assert not re.search(r"\b(BLUE|LIGHT_BLUE|GREEN|ORANGE|MAGENTA)\b|#004B73", src)
    sub_75 = [
        m.group(0)
        for m in re.finditer(r"\b(?:fontsize|labelsize|label_fontsize)\s*=\s*([0-9]+(?:\.[0-9]+)?)\b", src)
        if float(m.group(1)) < 7.5
    ]
    assert sub_75 == [], f"Found sub-7.5pt font sizes: {sub_75}"


def test_fig1_workflow_and_empirical_densities(synthetic_archive: Path, tmp_path: Path) -> None:
    # Deprecated standalone make_amica_fig1.py must be deleted (Decision 29)
    assert not (FIG_DIR / "make_amica_fig1.py").exists()

    out_dir = tmp_path / "out_fig1"
    mmf = _load_script(FIG_DIR / "make_main_figures.py", "_test_fig1_main")
    mmf._rebind_paths(synthetic_archive, out_dir)
    mmf.make_figure1()
    for ext in ("pdf", "png", "svg"):
        p = out_dir / f"fig_amica_workflow.{ext}"
        assert p.is_file() and p.stat().st_size > 0, f"Missing {p.name}"
    svg_text = (out_dir / "fig_amica_workflow.svg").read_text(encoding="utf-8")
    assert "<svg" in svg_text
    # Forbidden titles/sentences from old Figure 1 and make_amica_fig1.py
    for banned in (
        "increasing scope + confidence",
        "Generative AMICA model",
        "Optimisation path",
        "Validation ladder",
        "Software architecture",
        "model h",
    ):
        assert banned not in svg_text, f"Unexpected removed text in Figure 1 SVG: {banned!r}"
    # Verify single shared "Density" y-label and identical backend box styling in source
    mmf_src = (FIG_DIR / "make_main_figures.py").read_text(encoding="utf-8")
    assert 'if idx == 0:\n            ax.set_ylabel("Density"' in mmf_src
    assert 'backend_boxes = (("JAX GPU", 0.250), ("JAX CPU", 0.400), ("NumPy CPU", 0.550))' in mmf_src
    assert 'Inverse squared scale' in mmf_src
    assert '"jamica\\n3,000 iterations"' in mmf_src and '"jamica\\n10,000 iterations"' in mmf_src
    assert '"6 channels, synthetic"' in mmf_src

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

    m_est = _load_script(FIG_DIR / "compute_estimates.py", "_test_compute_estimates")
    m_est.main(argv)
    est_csv = out_dir / "estimates_realeeg.csv"
    assert est_csv.is_file()
    agg_est = synthetic_archive / "results/realeeg/aggregated/estimates_realeeg.csv"
    agg_est.write_bytes(est_csv.read_bytes())

    for script_name, expected_tex, extra_args in [
        ("emit_table_mir.py", "tab_mir_effects.tex", []),
        ("make_tab_secondary_outcomes.py", "tab_secondary_outcomes.tex", []),
        ("make_tab_stopping_status.py", "tab_stopping_status.tex", []),
        ("make_tab_datasets_configs.py", "tab_datasets_configs.tex", ["--write"]),
        ("make_tab_correctness.py", "tab_correctness.tex", ["--write"]),
        ("make_tab_synthetic_recovery.py", "tab_synthetic_recovery.tex", []),
        ("make_tab_multimodel_summary.py", "tab_multimodel_summary.tex", ["--write"]),
        ("make_tab_multimodel_seeds.py", "tab_multimodel_seeds.tex", []),
        ("make_tab_cross_implementation.py", "tab_cross_implementation.tex", []),
    ]:
        mod = _load_script(FIG_DIR / script_name, f"_test_{script_name[:-3]}")
        mod.main(argv + extra_args)
        tex_path = out_dir / expected_tex
        assert tex_path.is_file() and r"\begin{table" in tex_path.read_text(encoding="utf-8"), script_name

    # Verify restored 5bb00f3 structure & labels across all 6 restored tables + Decision 20 terminology
    corr_tex = (out_dir / "tab_correctness.tex").read_text(encoding="utf-8")
    assert r"\label{tab:parity}" in corr_tex and r"\multirow{6}{=}{Fortran AMICA~1.7 parity}" in corr_tex
    assert "5 seeds, 500 iterations" in corr_tex
    assert "One participant; single model" in corr_tex
    assert "One subject" not in corr_tex
    assert "PASS" not in corr_tex and "CHECK" not in corr_tex

    mir_tex = (out_dir / "tab_mir_effects.tex").read_text(encoding="utf-8")
    assert "within-participant" in mir_tex
    assert "within-subject" not in mir_tex and "subjects" not in mir_tex

    # Fail closed if free_init_summary is missing from fig2_reference_evidence.json
    ev_p = synthetic_archive / "results/parity_fortran/aggregated/fig2_reference_evidence.json"
    orig_ev = ev_p.read_text(encoding="utf-8")
    ev_no_fi = json.loads(orig_ev)
    del ev_no_fi["free_init_summary"]
    ev_p.write_text(json.dumps(ev_no_fi), encoding="utf-8")
    m_corr = _load_script(FIG_DIR / "make_tab_correctness.py", "_test_corr_fail_free_init")
    with pytest.raises(KeyError, match="free_init_summary"):
        m_corr.main(["--results-root", str(synthetic_archive), "--out", str(tmp_path / "out_bad_corr"), "--write"])
    ev_p.write_text(orig_ev, encoding="utf-8")

    cross_tex = (out_dir / "tab_cross_implementation.tex").read_text(encoding="utf-8")
    assert r"\label{tab:cross-implementation}" in cross_tex
    assert "AMICA-Python (PyTorch)" in cross_tex and r"\texttt{jamica}" in cross_tex
    assert "Table tennis sub-01" not in cross_tex  # no hardcoded single-recording caption
    assert r"Peak GPU memory,\\NVML (GiB)" in cross_tex
    assert "allocator counter" not in cross_tex and "1.2" not in cross_tex
    for cohort_name in ("Table tennis", "Eyes-closed rest", "Eyes-open rest"):
        assert cohort_name in cross_tex, f"Missing recording block for {cohort_name!r}"
    assert "sub-037" in cross_tex

    ds_tex = (out_dir / "tab_datasets_configs.tex").read_text(encoding="utf-8")
    assert r"\label{tab:datasets-configs}" in ds_tex
    assert r"\texttt{jamica}" in ds_tex and r"\texttt{amica}" not in ds_tex

    mm_sum_tex = (out_dir / "tab_multimodel_summary.tex").read_text(encoding="utf-8")
    assert r"\label{tab:multimodel-summary}" in mm_sum_tex and "Synthetic stationary control" in mm_sum_tex
    assert r"$|N_{\mathrm{eff}}(3) - 3| \le 0.1$, $\mathrm{SIR} \ge 20\text{ dB}$, and map error $< 10^{-3}$" in mm_sum_tex
    assert r"\Delta\mathrm{LL}(3)/\Delta\mathrm{LL}(10) \ge 0.99" in mm_sum_tex

    mm_seed_tex = (out_dir / "tab_multimodel_seeds.tex").read_text(encoding="utf-8")
    assert r"\label{tab:multimodel-seeds}" in mm_seed_tex and "9 of 10 seeds" in mm_seed_tex

    syn_tex = (out_dir / "tab_synthetic_recovery.tex").read_text(encoding="utf-8")
    assert r"\label{tab:synthetic-recovery}" in syn_tex
    assert "jamica@3k & jamica@10k" in syn_tex
    assert "Laplacian" not in syn_tex and "v1" not in syn_tex
    assert "Matched topography" in syn_tex and "Amari index" in syn_tex

    # Table S9 accepts both "v2" and "v2-amica10k", while failing closed on non-v2 or non-0820572
    syn_10k_csv = synthetic_archive / "results/synthetic_v2/aggregated/synthetic_v2_mixed_amica10k/synthetic_results.csv"
    orig_syn_10k = syn_10k_csv.read_text(encoding="utf-8")
    syn_10k_csv.write_text(orig_syn_10k.replace("v2,08205729a8", "v2-amica10k,08205729a8"), encoding="utf-8")
    m_syn_ok = _load_script(FIG_DIR / "make_tab_synthetic_recovery.py", "_test_syn_v2_amica10k")
    out_syn_ok = tmp_path / "out_ok_syn_10k"
    assert m_syn_ok.main(["--results-root", str(synthetic_archive), "--out", str(out_syn_ok)]) == 0
    assert (out_syn_ok / "tab_synthetic_recovery.tex").is_file()
    syn_10k_csv.write_text(orig_syn_10k, encoding="utf-8")

    syn_csv = synthetic_archive / "results/synthetic_v2/aggregated/synthetic_v2_mixed/synthetic_results.csv"
    orig_syn = syn_csv.read_text(encoding="utf-8")
    syn_csv.write_text(orig_syn.replace("v2,08205729a8", "v1,08205729a8", 1), encoding="utf-8")
    m_syn = _load_script(FIG_DIR / "make_tab_synthetic_recovery.py", "_test_syn_fail_v1")
    with pytest.raises(ValueError, match="schema_version"):
        m_syn.main(["--results-root", str(synthetic_archive), "--out", str(tmp_path / "out_bad_syn1")])
    syn_csv.write_text(orig_syn.replace("08205729a8cddd27d8b2d010668cc8ca2bcbc769", "deadbeef0000", 1), encoding="utf-8")
    with pytest.raises(ValueError, match="jamica_commit"):
        m_syn.main(["--results-root", str(synthetic_archive), "--out", str(tmp_path / "out_bad_syn2")])
    syn_csv.write_text(orig_syn, encoding="utf-8")

    # Table S4 negative OLS slope must render ---^{\dagger} with footnote
    neg_ci = tmp_path / "neg_slope_ci"
    _write_csv(
        neg_ci / "results/iter_curve/aggregated/iter_curve_slopes.csv",
        ["dataset", "subject", "device", "implementation", "n_points", "headline_iter", "headline_fit_time_s",
         "ms_per_iter_ols", "peak_rss_gb", "nvml_peak_vram_gb", "abs_ll_diff_vs_ref", "worst_matched_corr_vs_ref"],
        [{"dataset": "ds004504", "subject": "sub-37", "device": "gpu", "implementation": "amica_python_jax_mixed",
          "n_points": 4, "headline_iter": 1000, "headline_fit_time_s": 4.0, "ms_per_iter_ols": -0.18,
          "peak_rss_gb": 1.1, "nvml_peak_vram_gb": 1.5, "abs_ll_diff_vs_ref": 3e-5, "worst_matched_corr_vs_ref": 0.9999}],
    )
    _write_csv(
        neg_ci / "results/iter_curve/aggregated/iter_curve_per_run.csv",
        ["dataset", "subject", "device", "implementation", "n_components", "n_samples"],
        [{"dataset": "ds004504", "subject": "sub-37", "device": "gpu", "implementation": "amica_python_jax_mixed",
          "n_components": 15, "n_samples": 180000}],
    )
    m_ci_neg = _load_script(FIG_DIR / "make_tab_cross_implementation.py", "_test_ci_neg_slope")
    out_neg = tmp_path / "out_neg_ci"
    m_ci_neg.main(["--results-root", str(neg_ci), "--out", str(out_neg)])
    neg_tex = (out_neg / "tab_cross_implementation.tex").read_text(encoding="utf-8")
    assert r"---$^{\dagger}$" in neg_tex and "negative OLS slope" in neg_tex

    # build_fig2_evidence.py must emit "limitations" directly in repository code
    b_src = (FIG_DIR.parents[2] / "scripts/parity/build_fig2_evidence.py").read_text(encoding="utf-8")
    assert '"limitations": list(DEFAULT_LIMITATIONS)' in b_src


def test_fail_closed_on_missing_columns_or_empty_dataset(synthetic_archive: Path, tmp_path: Path) -> None:
    # 1) plot_chunk_sweep.py fails closed if live_alloc_gb is missing from gpumem_decomp.csv
    bad_decomp = tmp_path / "bad_gpumem_decomp.csv"
    _write_csv(bad_decomp, ["impl", "chunk", "alloc_gb", "nvml_gb"], [{"impl": "jamica", "chunk": "4096", "alloc_gb": 1.0, "nvml_gb": 1.5}])
    pcs = _load_script(FIG_DIR / "plot_chunk_sweep.py", "_test_pcs_fail")
    with pytest.raises(KeyError, match="live_alloc_gb"):
        pcs.build_gpu_decomp_figure(bad_decomp, tmp_path / "out_pcs")

    # 2) make_tab_stopping_status.py fails closed on empty dataset in unified CSV (never defaults to ds004505)
    bad_root = tmp_path / "bad_stopping_root"
    _write_csv(
        bad_root / "results/realeeg/aggregated/benchmark_results.csv",
        ["dataset", "method", "n_iter_actual", "max_iter", "converged_before_cap"],
        [{"dataset": "", "method": "Picard", "n_iter_actual": 80, "max_iter": 500, "converged_before_cap": True}],
    )
    mts = _load_script(FIG_DIR / "make_tab_stopping_status.py", "_test_mts_fail")
    with pytest.raises(ValueError, match="empty 'dataset'"):
        mts.main(["--results-root", str(bad_root), "--out", str(tmp_path / "out_mts")])

    # 3) make_tab_datasets_configs.py fails closed when kappa_effective is missing
    bad_ds_root = tmp_path / "bad_ds_root"
    _write_csv(
        bad_ds_root / "results/realeeg/aggregated/ds004505/benchmark_results.csv",
        ["dataset", "subject", "duration_min", "kappa_channels"],
        [{"dataset": "ds004505", "subject": "sub-01", "duration_min": 50.0, "kappa_channels": 55.0}],
    )
    mtd = _load_script(FIG_DIR / "make_tab_datasets_configs.py", "_test_mtd_fail")
    with pytest.raises(KeyError, match="kappa_effective"):
        mtd.main(["--results-root", str(bad_ds_root), "--out", str(tmp_path / "out_mtd"), "--write"])

    # 4) make_tab_cross_implementation.py fails closed when peak_rss_gb, nvml_peak_vram_gb, or dataset is missing
    bad_ci_root = tmp_path / "bad_ci_root"
    _write_csv(
        bad_ci_root / "results/iter_curve/aggregated/iter_curve_slopes.csv",
        ["dataset", "subject", "device", "implementation", "n_points", "headline_iter", "headline_fit_time_s",
         "ms_per_iter_ols", "gnu_time_max_rss_gb", "nvml_peak_vram_gb", "abs_ll_diff_vs_ref", "worst_matched_corr_vs_ref"],
        [{"dataset": "ds004505", "subject": "sub-01", "device": "cpu", "implementation": "amica_python_jax",
          "n_points": 4, "headline_iter": 1000, "headline_fit_time_s": 100.0, "ms_per_iter_ols": 98.0,
          "gnu_time_max_rss_gb": 2.0, "nvml_peak_vram_gb": "", "abs_ll_diff_vs_ref": 0.0, "worst_matched_corr_vs_ref": 1.0}],
    )
    _write_csv(
        bad_ci_root / "results/iter_curve/aggregated/iter_curve_per_run.csv",
        ["dataset", "subject", "device", "implementation", "n_components", "n_samples"],
        [{"dataset": "ds004505", "subject": "sub-01", "device": "cpu", "implementation": "amica_python_jax",
          "n_components": 64, "n_samples": 700000}],
    )
    mtc = _load_script(FIG_DIR / "make_tab_cross_implementation.py", "_test_mtc_fail")
    with pytest.raises(KeyError, match="peak_rss_gb"):
        mtc.main(["--results-root", str(bad_ci_root), "--out", str(tmp_path / "out_mtc")])

    # Missing nvml_peak_vram_gb value on a GPU row must fail closed (Decision 50)
    bad_ci_nvml = tmp_path / "bad_ci_nvml"
    _write_csv(
        bad_ci_nvml / "results/iter_curve/aggregated/iter_curve_slopes.csv",
        ["dataset", "subject", "device", "implementation", "n_points", "headline_iter", "headline_fit_time_s",
         "ms_per_iter_ols", "peak_rss_gb", "nvml_peak_vram_gb", "abs_ll_diff_vs_ref", "worst_matched_corr_vs_ref"],
        [{"dataset": "ds004505", "subject": "sub-01", "device": "gpu", "implementation": "amica_python_jax_chunked",
          "n_points": 4, "headline_iter": 1000, "headline_fit_time_s": 18.0, "ms_per_iter_ols": 17.5,
          "peak_rss_gb": 1.5, "nvml_peak_vram_gb": "", "abs_ll_diff_vs_ref": 1e-5, "worst_matched_corr_vs_ref": 0.9999}],
    )
    _write_csv(
        bad_ci_nvml / "results/iter_curve/aggregated/iter_curve_per_run.csv",
        ["dataset", "subject", "device", "implementation", "n_components", "n_samples"],
        [{"dataset": "ds004505", "subject": "sub-01", "device": "gpu", "implementation": "amica_python_jax_chunked",
          "n_components": 64, "n_samples": 700000}],
    )
    with pytest.raises(ValueError, match="nvml_peak_vram_gb"):
        mtc.main(["--results-root", str(bad_ci_nvml), "--out", str(tmp_path / "out_mtc_nvml")])

    # Missing dataset/subject column must also fail closed
    bad_ci_nods = tmp_path / "bad_ci_nods"
    _write_csv(
        bad_ci_nods / "results/iter_curve/aggregated/iter_curve_slopes.csv",
        ["device", "implementation", "n_points", "headline_iter", "headline_fit_time_s",
         "ms_per_iter_ols", "peak_rss_gb", "nvml_peak_vram_gb", "abs_ll_diff_vs_ref", "worst_matched_corr_vs_ref"],
        [{"device": "cpu", "implementation": "amica_python_jax", "n_points": 4, "headline_iter": 1000,
          "headline_fit_time_s": 100.0, "ms_per_iter_ols": 98.0, "peak_rss_gb": 2.0,
          "nvml_peak_vram_gb": "", "abs_ll_diff_vs_ref": 0.0, "worst_matched_corr_vs_ref": 1.0}],
    )
    _write_csv(
        bad_ci_nods / "results/iter_curve/aggregated/iter_curve_per_run.csv",
        ["dataset", "subject", "device", "implementation", "n_components", "n_samples"],
        [{"dataset": "ds004505", "subject": "sub-01", "device": "cpu", "implementation": "amica_python_jax",
          "n_components": 64, "n_samples": 700000}],
    )
    with pytest.raises(KeyError, match="dataset"):
        mtc.main(["--results-root", str(bad_ci_nods), "--out", str(tmp_path / "out_mtc_nods")])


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
    # Standard paper build emits table + CSV only (no fig_mixed_precision_comparison figure)
    assert not (out_dir / "fig_mixed_precision_comparison.pdf").exists()
    assert not (out_dir / "fig_mixed_precision_comparison.png").exists()
    assert (out_dir / "mixed_precision_summary.csv").is_file()
    tex = (out_dir / "tab_mixed_precision_comparison.tex").read_text(encoding="utf-8")
    assert r"\label{tab:mixed-precision}" in tex
    assert "kbits/s" in tex
    assert "ds004505" in tex or "Table tennis" in tex


def test_new_script_numpy_cpu_table_and_fail_closed(synthetic_archive: Path, tmp_path: Path) -> None:
    # Verify fixture mirrors real campaign layout: block_sweep_cpu has NO JAX auto row,
    # and legacy chunk_sweep_cpu study does not exist.
    assert not (synthetic_archive / "results/chunk_sweep_cpu").exists()
    block_csv = synthetic_archive / "results/block_sweep_cpu/aggregated/fir_cpu_block_sweep_summary.csv"
    with block_csv.open("r", encoding="utf-8", newline="") as fh:
        fixture_rows = list(csv.DictReader(fh))
    assert not any(r["impl"] in ("jamica", "jamica_mixed") and r["chunk"] == "auto" for r in fixture_rows)

    out_dir = tmp_path / "out_numpy_cpu"
    mod = _load_script(FIG_DIR / "make_tab_numpy_cpu.py", "_test_tab_numpy_cpu")
    assert mod.main(["--results-root", str(synthetic_archive), "--out", str(out_dir)]) == 0
    tex = (out_dir / "tab_numpy_cpu.tex").read_text(encoding="utf-8")
    assert r"\label{tab:numpy-cpu}" in tex
    assert r"\texttt{jamica} NumPy (CPU, float64) & auto (512)" in tex
    assert r"\texttt{jamica} NumPy (CPU, mixed) & auto (512)" in tex
    assert r"\texttt{jamica} JAX (CPU, float64) & 1{,}024 & $25$" in tex
    assert r"\texttt{jamica} JAX (CPU, float64) & fastest (524{,}288) & $25$" in tex
    assert r"\texttt{jamica} JAX (CPU, mixed) & 1{,}024 & $25$" in tex
    assert r"\texttt{jamica} JAX (CPU, mixed) & fastest (524{,}288) & $25$" in tex
    # Partial-cohort 1,048,576 (n=20) must NEVER be selected in the table body over full-cohort 524,288 (n=25)
    body = tex.split(r"\begin{tabular}", 1)[1]
    assert "1{,}048{,}576" not in body
    assert "& $20$ &" not in body
    # JAX at auto must NEVER appear
    assert r"\texttt{jamica} JAX (CPU, float64) & auto" not in tex
    assert r"\texttt{jamica} JAX (CPU, mixed) & auto" not in tex
    # NumPy mixed at 65,536 (5.20 s/iter) and 500-iter distractor (0.011) must NEVER appear
    assert "5.200" not in tex
    assert "0.011" not in tex

    # Fail closed on missing required column
    bad_root = tmp_path / "bad_numpy_root"
    _write_csv(
        bad_root / "results/block_sweep_cpu/aggregated/fir_cpu_block_sweep_summary.csv",
        ["max_iter", "impl", "chunk", "n_subjects", "s_per_iter_per_1m_median", "mem_median"],
        [{"max_iter": 250, "impl": "jamica_numpy", "chunk": "auto", "n_subjects": 25, "s_per_iter_per_1m_median": 3.72, "mem_median": 2.9}],
    )
    with pytest.raises(KeyError, match="s_per_iter_per_1m_p25_r1"):
        mod.main(["--results-root", str(bad_root), "--out", str(tmp_path / "out_bad_np")])

    # Fail closed when required 1,024 row is missing for jamica
    bad_row_root = tmp_path / "bad_numpy_row_root"
    _write_csv(
        bad_row_root / "results/block_sweep_cpu/aggregated/fir_cpu_block_sweep_summary.csv",
        ["max_iter", "impl", "chunk", "n_subjects", "s_per_iter_per_1m_median",
         "s_per_iter_per_1m_p25_r1", "s_per_iter_per_1m_p75_r1", "mem_median"],
        [
            {"max_iter": 250, "impl": "jamica_numpy", "chunk": "auto", "n_subjects": 25, "s_per_iter_per_1m_median": 3.72, "s_per_iter_per_1m_p25_r1": 3.50, "s_per_iter_per_1m_p75_r1": 3.95, "mem_median": 2.9},
            {"max_iter": 250, "impl": "jamica_numpy_mixed", "chunk": "auto", "n_subjects": 25, "s_per_iter_per_1m_median": 2.44, "s_per_iter_per_1m_p25_r1": 2.28, "s_per_iter_per_1m_p75_r1": 2.65, "mem_median": 2.1},
            {"max_iter": 250, "impl": "jamica", "chunk": "65536", "n_subjects": 25, "s_per_iter_per_1m_median": 0.95, "s_per_iter_per_1m_p25_r1": 0.87, "s_per_iter_per_1m_p75_r1": 1.09, "mem_median": 2.2},
            {"max_iter": 250, "impl": "jamica_mixed", "chunk": "1024", "n_subjects": 25, "s_per_iter_per_1m_median": 0.67, "s_per_iter_per_1m_p25_r1": 0.62, "s_per_iter_per_1m_p75_r1": 0.77, "mem_median": 1.7},
        ],
    )
    with pytest.raises(KeyError, match="1024"):
        mod.main(["--results-root", str(bad_row_root), "--out", str(tmp_path / "out_bad_np_row")])

    # Fail closed on missing summary CSV
    with pytest.raises(FileNotFoundError):
        mod.main(["--results-root", str(tmp_path / "empty_root"), "--out", str(tmp_path / "out_empty_np")])


def test_build_archive_manifest_study_md_records_figures_commit(tmp_path: Path) -> None:
    """STUDY.md template records 'Figures built from' from CLI or spec without fabricating a SHA."""
    from scripts.paper import build_archive_manifest as bam

    archive_root = tmp_path / "archive"
    _write_json(archive_root / "fir/sweep_cpu/res.json", {"benchmark_commit": "5c5f5dc"})
    studies_json = tmp_path / "studies.json"
    studies_json.write_text(
        json.dumps([
            {
                "study": "block_sweep_cpu",
                "summary": "CPU block sweep",
                "clusters": ["fir"],
                "job_ids": ["8771813"],
                "jamica_commit": "0820572",
                "benchmark_commits": ["5c5f5dc"],
                "settings": {"n_iter": 250},
            },
            {
                "study": "realeeg",
                "summary": "Real EEG benchmark",
                "clusters": ["tamia", "fir"],
                "job_ids": ["906756"],
                "jamica_commit": "0820572",
                "benchmark_commits": ["5c5f5dc"],
                "figures_commit": "deadbeef1234",
                "settings": {"n_iter": 3000},
            },
        ]),
        encoding="utf-8",
    )

    # 1. With CLI --figures-commit (per-study figures_commit overrides CLI; others inherit CLI)
    res_with_cli = tmp_path / "results_cli"
    assert bam.main([
        "--root", str(archive_root),
        "--out-manifest", str(tmp_path / "MANIFEST_cli.tsv"),
        "--studies-json", str(studies_json),
        "--study-results-root", str(res_with_cli),
        "--figures-commit", "568a0397353f",
    ]) == 0
    md_cpu = (res_with_cli / "block_sweep_cpu/STUDY.md").read_text(encoding="utf-8")
    md_real = (res_with_cli / "realeeg/STUDY.md").read_text(encoding="utf-8")
    assert "- **Figures built from:** `568a0397353f`" in md_cpu
    assert "- **Figures built from:** `deadbeef1234`" in md_real

    # 2. Without CLI --figures-commit (omitted study defaults cleanly without fabricating a SHA)
    res_no_cli = tmp_path / "results_nocli"
    assert bam.main([
        "--root", str(archive_root),
        "--out-manifest", str(tmp_path / "MANIFEST_nocli.tsv"),
        "--studies-json", str(studies_json),
        "--study-results-root", str(res_no_cli),
    ]) == 0
    md_cpu_default = (res_no_cli / "block_sweep_cpu/STUDY.md").read_text(encoding="utf-8")
    assert "- **Figures built from:** (not yet built)" in md_cpu_default
