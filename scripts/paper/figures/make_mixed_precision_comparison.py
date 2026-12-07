#!/usr/bin/env python3
"""Generate the mixed-precision vs float64 comparison across all 96 recordings (README item #20).

Reads:
  * ``results/realeeg/aggregated/{ds004505,ds004504,ds004621}/benchmark_results.csv`` (or unified CSV)
  * ``results/realeeg_mixed/aggregated/{ds004505,ds004504,ds004621}/benchmark_results.csv`` (or unified CSV)

Figure design:
  * Never connects lines across datasets.
  * Plots one point per recording (96 total on the full cohort), grouped by
    dataset (``ds004504``, ``ds004505``, ``ds004621``), with ``float64`` (filled
    marker) vs ``mixed`` (open white-filled, coloured-edge marker) side by side
    and each group's median clearly marked.

Emits to ``--out``:
  * ``fig_mixed_precision_comparison.{pdf,png}`` (styled via :mod:`style`)
  * ``mixed_precision_summary.csv``
  * ``tab_mixed_precision_comparison.tex`` (MIR, remnant PMI, ND-5%, stopped iter, speedup, matched |r|)
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from _paths import add_path_args, configure_paths, study_agg
from style import (
    INK,
    INK_MUTED,
    SINGLE_POINT_MS,
    SURFACE,
    add_panel_letters,
    apply_publication_style,
    figure_grid,
    impl_color,
    marker_face_kwargs,
    save_figure_pair,
)

JAMICA_GPU_LABELS = (
    "AMICA-Python (JAX-GPU)",
    "jamica (JAX-GPU)",
    "jamica",
    "amica_python_jax",
    "amica_python_jax_mixed",
)
METRICS = [
    ("mir_kbits_s", "MIR (kbits/s)"),
    ("remnant_pmi_percent", "Remnant PMI (%)"),
    ("nd_5_percent", "Near-dipolar 5% (%)"),
    ("fit_runtime_s", "Fit time (s)"),
    ("peak_vram_gb", "Peak GPU VRAM (GiB)"),
    ("n_iter_actual", "Stopped iteration"),
    ("n_iter", "Stopped iteration"),
]


def _load_study_df(study: str) -> pd.DataFrame:
    agg = study_agg(study)
    frames: list[pd.DataFrame] = []
    for ds in ("ds004504", "ds004505", "ds004621"):
        p = agg / ds / "benchmark_results.csv"
        if p.is_file():
            df = pd.read_csv(p)
            if "dataset" not in df.columns:
                df["dataset"] = ds
            frames.append(df)
    if frames:
        return pd.concat(frames, ignore_index=True)
    unified = agg / "benchmark_results.csv"
    if unified.is_file():
        df = pd.read_csv(unified)
        if "dataset" not in df.columns:
            df["dataset"] = "ds004505"
        return df
    raise FileNotFoundError(f"No benchmark_results.csv under {agg}")


def _filter_jamica(df: pd.DataFrame) -> pd.DataFrame:
    if "method" not in df.columns:
        return df
    sub = df[df["method"].isin(JAMICA_GPU_LABELS)]
    return sub if not sub.empty else df


def _deterministic_jitter(n: int, *, half_width: float = 0.065, seed: int = 0) -> np.ndarray:
    if n <= 1:
        return np.zeros(n, dtype=float)
    rng = np.random.default_rng(seed)
    return rng.uniform(-half_width, half_width, size=n)


def _plot_recording_strip(
    ax,
    x_center: float,
    values: np.ndarray,
    *,
    dtype: str,
    seed: int,
    bar_half_w: float = 0.11,
) -> None:
    vals = values[np.isfinite(values)]
    if vals.size == 0:
        return
    col = impl_color("jamica")
    mfk = marker_face_kwargs("jamica", dtype=dtype)
    xs = x_center + _deterministic_jitter(vals.size, half_width=0.06, seed=seed)
    ax.scatter(
        xs,
        vals,
        s=SINGLE_POINT_MS**2,
        marker="o",
        facecolors=mfk["markerfacecolor"],
        edgecolors=mfk["markeredgecolor"],
        linewidths=mfk["markeredgewidth"],
        alpha=0.85,
        zorder=3,
    )
    med = float(np.median(vals))
    ax.plot(
        [x_center - bar_half_w, x_center + bar_half_w],
        [med, med],
        color=INK,
        linewidth=2.2,
        solid_capstyle="round",
        zorder=5,
    )


def build_mixed_comparison(
    f64_df: pd.DataFrame,
    mix_df: pd.DataFrame,
    out_root: Path,
    *,
    write_figure: bool = False,
) -> list[dict]:
    f64 = _filter_jamica(f64_df).copy()
    mix = _filter_jamica(mix_df).copy()
    merged = pd.merge(
        f64, mix, on=["dataset", "subject"], suffixes=("_f64", "_mixed"), how="inner"
    )
    if merged.empty:
        raise ValueError("No paired (dataset, subject) recordings matched between realeeg and realeeg_mixed")

    datasets = sorted(merged["dataset"].astype(str).unique().tolist())
    summary_rows: list[dict] = []
    for ds in datasets:
        grp = merged[merged["dataset"].astype(str) == ds]
        row: dict[str, object] = {"dataset": ds, "n_recordings": int(len(grp))}
        for col, _ in METRICS:
            c1, c2 = f"{col}_f64", f"{col}_mixed"
            if c1 in grp.columns and c2 in grp.columns:
                a = pd.to_numeric(grp[c1], errors="coerce")
                b = pd.to_numeric(grp[c2], errors="coerce")
                diff = (b - a).dropna()
                row[f"{col}_f64_median"] = float(a.median()) if a.notna().any() else None
                row[f"{col}_mixed_median"] = float(b.median()) if b.notna().any() else None
                row[f"{col}_diff_median"] = float(diff.median()) if not diff.empty else None
        if "matched_corr_vs_f64" in grp.columns:
            mc = pd.to_numeric(grp["matched_corr_vs_f64"], errors="coerce").dropna()
            row["matched_corr_median"] = float(mc.median()) if not mc.empty else None
        elif "matched_corr_vs_f64_mixed" in grp.columns:
            mc = pd.to_numeric(grp["matched_corr_vs_f64_mixed"], errors="coerce").dropna()
            row["matched_corr_median"] = float(mc.median()) if not mc.empty else None
        else:
            row["matched_corr_median"] = None
        summary_rows.append(row)

    # Write CSV
    csv_path = out_root / "mixed_precision_summary.csv"
    fieldnames = list(summary_rows[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, lineterminator="\n")
        w.writeheader()
        for r in summary_rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in fieldnames})

    # Write LaTeX table (MIR, remnant PMI, ND-5%, stopped iter, speedup, matched |r|)
    tex_lines = [
        "% Generated by scripts/paper/figures/make_mixed_precision_comparison.py -- do not hand-edit.",
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{\textbf{Mixed-precision vs float64 \texttt{jamica} on GPU across all recordings.} "
        r"Paired within-recording differences ($\mathrm{mixed} - \mathrm{float64}$), stopped iteration, speedup, and matched component $|r|$.}",
        r"\label{tab:mixed-precision}",
        r"\footnotesize",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"Dataset & $N$ & $\Delta$MIR (kbits/s) & $\Delta$Remnant PMI & $\Delta$ND-5\% & $\Delta$Stop iter & Speedup ($\times$) & Matched $|r|$ \\",
        r"\midrule",
    ]
    for r in summary_rows:
        t_f64 = r.get("fit_runtime_s_f64_median")
        t_mix = r.get("fit_runtime_s_mixed_median")
        spd = f"${t_f64 / t_mix:.2f}$" if (t_f64 and t_mix and t_mix > 0) else "--"
        dmir = f"${r['mir_kbits_s_diff_median']:+.4f}$" if r.get("mir_kbits_s_diff_median") is not None else "--"
        dpmi = f"${r['remnant_pmi_percent_diff_median']:+.3f}$" if r.get("remnant_pmi_percent_diff_median") is not None else "--"
        dnd = f"${r['nd_5_percent_diff_median']:+.2f}$" if r.get("nd_5_percent_diff_median") is not None else "--"
        diter_val = r.get("n_iter_actual_diff_median")
        if diter_val is None:
            diter_val = r.get("n_iter_diff_median")
        diter = f"${diter_val:+.1f}$" if diter_val is not None else "--"
        mc = f"${r['matched_corr_median']:.4f}$" if r.get("matched_corr_median") is not None else "--"
        tex_lines.append(f"{r['dataset']} & ${r['n_recordings']}$ & {dmir} & {dpmi} & {dnd} & {diter} & {spd} & {mc} \\\\")
    tex_lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    (out_root / "tab_mixed_precision_comparison.tex").write_text("\n".join(tex_lines), encoding="utf-8", newline="\n")

    if not write_figure:
        return summary_rows

    # Optional per-recording grouped scatter figure (disabled in standard paper build)
    col_jamica = impl_color("jamica")
    pair_offset = 0.16
    with apply_publication_style():
        fig, axes = figure_grid(1, 3, width="double", panel_height_in=2.85)
        x_centers = np.arange(len(datasets), dtype=float)
        ax0, ax1, ax2 = axes[0, 0], axes[0, 1], axes[0, 2]

        for idx, ds in enumerate(datasets):
            grp = merged[merged["dataset"].astype(str) == ds]
            xc = x_centers[idx]

            # Panel A: Within-recording delta MIR (mixed - float64), one point per recording
            if {"mir_kbits_s_f64", "mir_kbits_s_mixed"}.issubset(grp.columns):
                dmir_arr = (
                    pd.to_numeric(grp["mir_kbits_s_mixed"], errors="coerce")
                    - pd.to_numeric(grp["mir_kbits_s_f64"], errors="coerce")
                ).to_numpy(float)
                _plot_recording_strip(ax0, xc, dmir_arr, dtype="mixed", seed=100 + idx, bar_half_w=0.16)

            # Panel B: Fit time (s) — float64 (filled, left) vs mixed (open, right)
            if {"fit_runtime_s_f64", "fit_runtime_s_mixed"}.issubset(grp.columns):
                t_f64_arr = pd.to_numeric(grp["fit_runtime_s_f64"], errors="coerce").to_numpy(float)
                t_mix_arr = pd.to_numeric(grp["fit_runtime_s_mixed"], errors="coerce").to_numpy(float)
                _plot_recording_strip(ax1, xc - pair_offset, t_f64_arr, dtype="float64", seed=200 + idx)
                _plot_recording_strip(ax1, xc + pair_offset, t_mix_arr, dtype="mixed", seed=300 + idx)

            # Panel C: Peak GPU VRAM (GiB) — float64 (filled, left) vs mixed (open, right)
            if {"peak_vram_gb_f64", "peak_vram_gb_mixed"}.issubset(grp.columns):
                v_f64_arr = pd.to_numeric(grp["peak_vram_gb_f64"], errors="coerce").to_numpy(float)
                v_mix_arr = pd.to_numeric(grp["peak_vram_gb_mixed"], errors="coerce").to_numpy(float)
                _plot_recording_strip(ax2, xc - pair_offset, v_f64_arr, dtype="float64", seed=400 + idx)
                _plot_recording_strip(ax2, xc + pair_offset, v_mix_arr, dtype="mixed", seed=500 + idx)

        ax0.axhline(0.0, color=INK_MUTED, lw=0.8, ls="--", zorder=1)
        ax0.set_ylabel("Delta MIR (kbits/s)")

        ax1.set_ylabel("Fit time (s)")

        ax2.set_ylabel("Peak GPU VRAM (GiB)")

        for ax in (ax0, ax1, ax2):
            ax.set_xticks(x_centers)
            ax.set_xticklabels(datasets, rotation=20, ha="right")
            ax.set_xlim(-0.5, len(datasets) - 0.5)

        f64_kw = marker_face_kwargs("jamica", dtype="float64")
        mix_kw = marker_face_kwargs("jamica", dtype="mixed")
        handles = [
            Line2D(
                [0], [0], marker="o", linestyle="none", markersize=SINGLE_POINT_MS,
                color=col_jamica, label="jamica JAX (GPU, float64)", **f64_kw,
            ),
            Line2D(
                [0], [0], marker="o", linestyle="none", markersize=SINGLE_POINT_MS,
                color=col_jamica, label="jamica JAX (GPU, mixed)", **mix_kw,
            ),
            Line2D(
                [0], [0], color=INK, linewidth=2.2, label="Dataset median",
            ),
        ]
        fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False, fontsize=8.2)
        add_panel_letters(
            fig,
            [[("A", "MIR (mixed − float64)", ax0), ("B", "GPU fit time", ax1), ("C", "GPU peak memory", ax2)]],
        )
        save_figure_pair(fig, out_root, "fig_mixed_precision_comparison")
    return summary_rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    add_path_args(ap)
    ap.add_argument(
        "--with-figure",
        action="store_true",
        help="Also render optional fig_mixed_precision_comparison.{pdf,png} (off by default).",
    )
    args, _ = ap.parse_known_args(argv)
    _, out_root = configure_paths(args.results_root, args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    f64_df = _load_study_df("realeeg")
    mix_df = _load_study_df("realeeg_mixed")
    rows = build_mixed_comparison(f64_df, mix_df, out_root, write_figure=bool(args.with_figure))
    print(f"wrote mixed-precision comparison outputs to {out_root} ({len(rows)} datasets)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
