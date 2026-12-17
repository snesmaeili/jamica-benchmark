#!/usr/bin/env python3
"""Generate publication runtime & memory figures from ``results/<study>/aggregated/``.

Reads strictly from:
  * ``results/{block_sweep_cpu,sweep_cpu}/aggregated/*_block_sweep_summary.csv``
  * ``results/{block_sweep_gpu,sweep_gpu}/aggregated/*_block_sweep_summary.csv``
  * ``results/{iter_sweep_cpu,sweep_cpu}/aggregated/*_iter_sweep_summary.csv``
  * ``results/{iter_sweep_gpu,sweep_gpu}/aggregated/*_iter_sweep_summary.csv``
  * ``results/{block_sweep_gpu,sweep_gpu}/aggregated/*_gpumem_decomp.csv``

Encodings (via :mod:`style`, never matplotlib's default cycler):
  * Colour = AMICA group (``jamica``, ``pAMICA``, ``pyamica``, ``AMICA-Python``).
    Fortran AMICA is excluded from the 64-core CPU block-size and iteration
    sweeps because ``sweep_cpu_fortran`` ran single-threaded
    (``threads_requested=1``) vs 64 cores for the Python packages; matched
    8-thread CPU Fortran performance is reported in Table S4
    (``make_tab_cross_implementation.py``).
  * Precision = ``float64`` solid line + **filled** marker; ``mixed`` dashed
    line + **open** (white-filled, coloured-edge) marker, using identical
    marker size across all single points.
  * Backend = ``JAX`` circle (``o``), ``NumPy`` square (``s``).
  * CPU/GPU rate bands show post-selection median with unselected ``r1`` Q25--Q75 IQR.
  * ``auto`` resolves to ``512`` samples at ``C = 64`` per ``jamica @ 0820572``
    ``_numpy_target_block(C)`` (verified across 50/50 ``cauto_i250_r1`` JSONs).

Emits vector PDF + 400-dpi PNG to ``--out``:
  * ``fig4_block_size_sweep.{pdf,png}`` (Main Figure 4; includes verified true
    full-batch ``pyamica`` CPU fits when present, automatically skipping
    fallback ``chunk_t=16,384`` rows)
  * ``figS2_gpu_memory.{pdf,png}`` (Supplementary Figure S2: active, total NVML,
    total/active ratio)

The 4-panel iteration-sweep helper :func:`plot_iter_sweep_axes` is imported by
``make_main_figures.py`` to assemble Main Figure 5 (``fig5_runtime_iterations``).
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from _paths import add_path_args, configure_paths, study_agg
from style import (
    INK,
    INK_MUTED,
    INK_SECONDARY,
    SINGLE_POINT_MS,
    SURFACE,
    add_panel_letters,
    apply_plain_log_ticks,
    apply_publication_style,
    figure_grid,
    save_figure_pair,
    series_style,
)

# True auto block size resolved by jamica @ 0820572 _numpy_target_block(C=64):
# clamp(largest power of 2 <= 32768 // 64, 512, 4096) == 512.
AUTO_BLOCK_DEFAULT = 512

CHUNKS = [1024, 4096, 16384, 65536, 262144, 524288, 1048576]
CLAB = {
    1024: "1K",
    4096: "4K",
    16384: "16K",
    65536: "64K",
    262144: "256K",
    524288: "512K",
    1048576: "1M",
}
X_POS = {c: math.log2(c) for c in CHUNKS}
X_FB = math.log2(1048576) + 1.5

GPU_IMPLS = ["jamica", "jamica_mixed", "amica_python", "pamica", "pyamica"]
# NumPy CPU backend is reported in the dedicated supplementary table
# (make_tab_numpy_cpu.py) rather than plotted on the JAX/comparator sweep curves.
# Fortran AMICA is excluded from the 64-core CPU sweeps because sweep_cpu_fortran
# ran single-threaded (threads_requested=1); matched 8-thread CPU Fortran timing
# is reported in Table S4 (make_tab_cross_implementation.py).
CPU_IMPLS = [
    "jamica",
    "jamica_mixed",
    "amica_python",
    "pamica",
    "pyamica",
]

_PLAIN_LOG_CANDIDATES = (
    0.005, 0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 0.3, 0.5,
    1.0, 2.0, 3.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0, 2000.0, 5000.0,
)


def _f(val) -> float | None:
    try:
        return None if val in (None, "", "nan") else float(val)
    except (TypeError, ValueError):
        return None


def _auto_block_size(row: dict) -> int:
    for key in ("effective_chunk_size", "block_size"):
        v = _f(row.get(key))
        if v is not None and v >= 1:
            return int(round(v))
    return AUTO_BLOCK_DEFAULT


def _find_csv(study: str, suffix: str) -> Path | None:
    agg = study_agg(study)
    if not agg.is_dir():
        return None
    matches = sorted(agg.glob(f"*{suffix}"))
    return matches[0] if matches else None


def _load_summary_by_impl_chunk(path: Path) -> dict[str, dict[object, dict]]:
    out: dict[str, dict[object, dict]] = {}
    with path.open("r", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            impl = r["impl"]
            ch_raw = r["chunk"]
            ch: object = ch_raw if ch_raw in ("fullbatch", "auto") else int(ch_raw)
            out.setdefault(impl, {})[ch] = r
    return out


def _load_iter_summary(path: Path) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    with path.open("r", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            out.setdefault(r["impl"], []).append(r)
    for impl in out:
        out[impl].sort(key=lambda row: int(row["max_iter"]))
    return out


def _nice_plain_log_ticks(ax) -> list[float]:
    ylo, yhi = ax.get_ylim()
    in_range = [t for t in _PLAIN_LOG_CANDIDATES if ylo * 0.99 <= t <= yhi * 1.01]
    if len(in_range) >= 6:
        # Thin densely packed decades (prefer 1-2-5 or 3-6-10 cadence)
        preferred = [t for t in in_range if any(abs(t / (10.0 ** math.floor(math.log10(t))) - m) < 1e-6 for m in (1.0, 2.0, 3.0, 5.0, 6.0))]
        if len(preferred) > 6:
            preferred = [t for t in in_range if any(abs(t / (10.0 ** math.floor(math.log10(t))) - m) < 1e-6 for m in (1.0, 2.0, 5.0))]
        if len(preferred) >= 3:
            return preferred
    return in_range if len(in_range) >= 2 else [ylo, yhi]


def _style_chunk_axis(ax, *, show_fb: bool = True, auto_block: int | None = None) -> None:
    ticks: list[float] = []
    labels: list[str] = []
    if auto_block is not None:
        ticks.append(math.log2(auto_block))
        labels.append(f"auto={auto_block}")
    ticks.extend(X_POS[c] for c in CHUNKS)
    labels.extend(CLAB[c] for c in CHUNKS)
    if show_fb:
        ticks.append(X_FB)
        labels.append("FB")
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, rotation=42, ha="right", fontsize=7.8)
    ax.set_xlabel("Block size (samples)")
    x_left = (math.log2(auto_block) - 0.7) if auto_block is not None else (X_POS[1024] - 0.6)
    x_right = (X_FB + 0.7) if show_fb else (X_POS[1048576] + 0.6)
    ax.set_xlim(x_left, x_right)
    if show_fb:
        ax.axvline((X_POS[1048576] + X_FB) / 2.0, color=INK_MUTED, lw=0.7, ls=":", zorder=0)


def _plot_block_series(
    ax,
    data: dict[str, dict[object, dict]],
    impls: list[str],
    metric: str,
    lo_col: str | None = None,
    hi_col: str | None = None,
    logy: bool = False,
    skip_fb_impls: set[str] | frozenset[str] = frozenset(),
) -> int | None:
    """Plot chunk curves + single points; returns resolved ``auto`` block if plotted."""
    auto_seen: int | None = None
    for impl in impls:
        pts = data.get(impl, {})
        if not pts:
            continue
        st = series_style(impl)
        marker_kw = {
            "marker": st["marker"],
            "markerfacecolor": st["markerfacecolor"],
            "markeredgecolor": st["markeredgecolor"],
            "markeredgewidth": st["markeredgewidth"],
        }
        xs = [X_POS[c] for c in CHUNKS if c in pts and _f(pts[c].get(metric)) is not None]
        ys = [_f(pts[c].get(metric)) for c in CHUNKS if c in pts and _f(pts[c].get(metric)) is not None]
        if xs:
            is_single = len(xs) == 1
            ax.plot(
                xs,
                ys,
                color=st["color"],
                linestyle="none" if is_single else st["linestyle"],
                markersize=SINGLE_POINT_MS if is_single else 4.5,
                label=st["label"],
                zorder=3,
                **marker_kw,
            )
            if not is_single and lo_col and hi_col:
                bxs = [X_POS[c] for c in CHUNKS if c in pts and _f(pts[c].get(lo_col)) is not None and _f(pts[c].get(hi_col)) is not None]
                bls = [_f(pts[c].get(lo_col)) for c in CHUNKS if c in pts and _f(pts[c].get(lo_col)) is not None and _f(pts[c].get(hi_col)) is not None]
                bhs = [_f(pts[c].get(hi_col)) for c in CHUNKS if c in pts and _f(pts[c].get(lo_col)) is not None and _f(pts[c].get(hi_col)) is not None]
                if bxs:
                    ax.fill_between(bxs, bls, bhs, color=st["color"], alpha=0.14, lw=0, zorder=1)

        # Full-batch single point (same SINGLE_POINT_MS; filled for float64, open for mixed).
        # Skip implementations whose "fullbatch" run actually fell back to a fixed chunk
        # (e.g. pyamica on CPU resolved block_size=None to effective_chunk_t=16,384).
        if impl not in skip_fb_impls:
            fb_row = pts.get("fullbatch")
            if fb_row is None and impl == "jamica":
                fb_row = data.get("jamica_fullbatch", {}).get("fullbatch")
            elif fb_row is None and impl == "jamica_mixed":
                fb_row = data.get("jamica_mixed_fullbatch", {}).get("fullbatch")
            if fb_row is not None and _f(fb_row.get(metric)) is not None:
                ax.plot(
                    [X_FB],
                    [_f(fb_row.get(metric))],
                    marker="*",
                    color=st["color"],
                    markerfacecolor=st["markerfacecolor"],
                    markeredgecolor=st["markeredgecolor"],
                    markeredgewidth=st["markeredgewidth"],
                    markersize=SINGLE_POINT_MS,
                    linestyle="none",
                    zorder=4,
                )

        # Auto block single point plotted at its true resolved block size (512 at C=64)
        auto_row = pts.get("auto")
        if auto_row is not None and _f(auto_row.get(metric)) is not None:
            ab = _auto_block_size(auto_row)
            auto_seen = ab
            ax.plot(
                [math.log2(ab)],
                [_f(auto_row.get(metric))],
                color=st["color"],
                markersize=SINGLE_POINT_MS,
                linestyle="none",
                zorder=4,
                label=f"{st['label']} (auto = {ab})",
                **marker_kw,
            )

    if logy:
        ax.set_yscale("log")
        apply_plain_log_ticks(ax, "y", ticks=_nice_plain_log_ticks(ax))
    return auto_seen


def _cpu_skip_fb_impls(cpu: dict[str, dict[object, dict]]) -> set[str]:
    """Return CPU impls whose ``fullbatch`` row actually fell back to a small chunk.

    In the initial 0820572 sweep, ``pyamica`` CPU ``block_size=None`` silently
    resolved to ``effective_chunk_t=16,384`` (peak RSS ~2.74 GiB vs ~17.37 GiB
    at 524,288). After the verified ``chunk_t=n_samples`` rerun (peak RSS
    ~28 GiB >= 524,288), ``pyamica`` full-batch is automatically plotted.
    """
    pts = cpu.get("pyamica", {})
    fb_row = pts.get("fullbatch")
    if fb_row is None:
        return set()
    mem_fb = _f(fb_row.get("mem_median"))
    ref_row = pts.get(524288) or pts.get(1048576) or pts.get(262144)
    mem_ref = _f(ref_row.get("mem_median")) if ref_row else None
    if mem_fb is not None and mem_ref is not None and mem_ref > 0 and mem_fb < 0.75 * mem_ref:
        return {"pyamica"}
    return set()


def build_chunk_figure(cpu_csv: Path | None, gpu_csv: Path | None, out_dir: Path) -> tuple[Path, Path]:
    cpu = _load_summary_by_impl_chunk(cpu_csv) if cpu_csv else {}
    gpu = _load_summary_by_impl_chunk(gpu_csv) if gpu_csv else {}
    cpu_skip_fb = _cpu_skip_fb_impls(cpu)

    with apply_publication_style():
        fig, axes = figure_grid(2, 2, width="double", panel_height_in=2.85)
        a00, a01 = axes[0, 0], axes[0, 1]
        a10, a11 = axes[1, 0], axes[1, 1]

        auto_a00 = _plot_block_series(
            a00, gpu, GPU_IMPLS, "s_per_iter_per_1m_median",
            "s_per_iter_per_1m_p25_r1", "s_per_iter_per_1m_p75_r1", logy=True,
        )
        a00.set_ylabel("s/iter per 1M samples")

        auto_a01 = _plot_block_series(a01, gpu, GPU_IMPLS, "mem_median")
        # Decision 43: no 24/40/80 GiB horizontal reference lines; fit y-limit cleanly to data.
        gpu_mems = [
            _f(row.get("mem_median"))
            for im in (*GPU_IMPLS, "jamica_fullbatch", "jamica_mixed_fullbatch")
            for row in gpu.get(im, {}).values()
            if _f(row.get("mem_median")) is not None
        ]
        if gpu_mems:
            a01.set_ylim(0.0, max(gpu_mems) * 1.08)
        a01.set_ylabel("NVML peak VRAM (GiB)")

        auto_a10 = _plot_block_series(
            a10, cpu, CPU_IMPLS, "s_per_iter_per_1m_median",
            "s_per_iter_per_1m_p25_r1", "s_per_iter_per_1m_p75_r1", logy=True,
            skip_fb_impls=cpu_skip_fb,
        )
        a10.set_ylabel("s/iter per 1M samples")

        auto_a11 = _plot_block_series(a11, cpu, CPU_IMPLS, "mem_median", skip_fb_impls=cpu_skip_fb)
        a11.set_ylabel("Peak RSS (GiB)")

        _style_chunk_axis(a00, show_fb=True, auto_block=auto_a00)
        _style_chunk_axis(a01, show_fb=True, auto_block=auto_a01)
        _style_chunk_axis(a10, show_fb=True, auto_block=auto_a10)
        _style_chunk_axis(a11, show_fb=True, auto_block=auto_a11)

        handles: list[Line2D] = []
        for im in CPU_IMPLS:
            if im not in cpu and im not in gpu:
                continue
            dev_label = "GPU / CPU" if (im in gpu and im in cpu) else ("GPU" if im in gpu else "CPU")
            st = series_style(im, device=dev_label)
            handles.append(
                Line2D(
                    [0], [0],
                    color=st["color"],
                    linestyle=st["linestyle"],
                    marker=st["marker"],
                    markerfacecolor=st["markerfacecolor"],
                    markeredgecolor=st["markeredgecolor"],
                    markeredgewidth=st["markeredgewidth"],
                    markersize=SINGLE_POINT_MS,
                    label=str(st["label"]),
                )
            )
        handles.append(
            Line2D(
                [0], [0], color=INK_SECONDARY, marker="*",
                markerfacecolor=INK_SECONDARY, markeredgecolor=INK_SECONDARY,
                markersize=SINGLE_POINT_MS, linestyle="none", label="Full batch (FB)",
            )
        )
        fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False, fontsize=8.2)
        add_panel_letters(
            fig,
            [
                [("A", "GPU speed vs block size", a00), ("B", "GPU peak memory", a01)],
                [("C", "CPU speed vs block size", a10), ("D", "CPU peak memory", a11)],
            ],
        )
        return save_figure_pair(fig, out_dir, "fig4_block_size_sweep")


def plot_iter_sweep_axes(
    axes_2x2,
    cpu_iter_csv: Path | None,
    gpu_iter_csv: Path | None,
) -> list[Line2D]:
    """Populate a 2x2 axes grid with GPU/CPU iteration-budget runtime & ΔLL panels.

    Returns the AMICA-group legend handles for placement by the caller.
    """
    cpu = _load_iter_summary(cpu_iter_csv) if cpu_iter_csv else {}
    gpu = _load_iter_summary(gpu_iter_csv) if gpu_iter_csv else {}

    def _ref_ll_by_budget(data: dict[str, list[dict]]) -> dict[int, float]:
        ref: dict[int, float] = {}
        for r in data.get("jamica", []):
            v = _f(r.get("ll_median"))
            if v is not None:
                ref[int(r["max_iter"])] = v
        return ref

    panels = [
        (axes_2x2[0][0], gpu, GPU_IMPLS, "t_subj_median", "Fit time (s)", False, "GPU"),
        (axes_2x2[0][1], gpu, GPU_IMPLS, "ll_median", r"$\Delta$LL vs jamica JAX (GPU)", True, "GPU"),
        (axes_2x2[1][0], cpu, CPU_IMPLS, "t_subj_median", "Fit time (s)", False, "CPU"),
        (axes_2x2[1][1], cpu, CPU_IMPLS, "ll_median", r"$\Delta$LL vs jamica JAX (CPU)", True, "CPU"),
    ]
    for ax, data, impls, col, ylab, diff_vs_ref, dev in panels:
        ref_ll = _ref_ll_by_budget(data) if diff_vs_ref else {}
        if diff_vs_ref:
            ax.axhline(0.0, color=INK_MUTED, lw=0.9, ls=":", zorder=1)
        plotted_series: list[tuple[dict[str, object], list[int], list[float]]] = []
        for im in impls:
            rows = data.get(im, [])
            xs: list[int] = []
            ys: list[float] = []
            for r in rows:
                v = _f(r.get(col))
                if v is None:
                    continue
                mi = int(r["max_iter"])
                if diff_vs_ref:
                    if mi not in ref_ll:
                        continue
                    v = v - ref_ll[mi]
                xs.append(mi)
                ys.append(v)
            if xs:
                st = series_style(im, device=dev)
                ax.plot(
                    xs,
                    ys,
                    color=st["color"],
                    linestyle=st["linestyle"],
                    marker=st["marker"],
                    markerfacecolor=st["markerfacecolor"],
                    markeredgecolor=st["markeredgecolor"],
                    markeredgewidth=st["markeredgewidth"],
                    markersize=4.5,
                    label=st["label"],
                )
                plotted_series.append((st, xs, ys))
        # CPU ΔLL panel: set y-limits from 100 iterations upward so the pAMICA 50-iter
        # outlier does not compress 100..500 curves, and mark off-scale points at the edge.
        if diff_vs_ref and dev == "CPU" and plotted_series:
            ge100_vals = [
                y
                for _, xs, ys in plotted_series
                for x, y in zip(xs, ys)
                if x >= 100
            ]
            if ge100_vals:
                lo_100 = min(min(ge100_vals), 0.0)
                hi_100 = max(max(ge100_vals), 0.0)
                span = hi_100 - lo_100
                pad = max(5e-4, 0.28 * span)
                y_lo = lo_100 - pad
                y_hi = hi_100 + pad
                ax.set_ylim(y_lo, y_hi)
                for st, xs, ys in plotted_series:
                    for x, y in zip(xs, ys):
                        if y > y_hi:
                            ax.plot(
                                [x],
                                [y_hi],
                                marker="^",
                                markersize=5.8,
                                color=st["color"],
                                markerfacecolor=st["markerfacecolor"],
                                markeredgecolor=INK,
                                markeredgewidth=0.7,
                                linestyle="none",
                                clip_on=False,
                                zorder=6,
                            )
                        elif y < y_lo:
                            ax.plot(
                                [x],
                                [y_lo],
                                marker="v",
                                markersize=5.8,
                                color=st["color"],
                                markerfacecolor=st["markerfacecolor"],
                                markeredgecolor=INK,
                                markeredgewidth=0.7,
                                linestyle="none",
                                clip_on=False,
                                zorder=6,
                            )
        ax.set_xlabel("Iteration budget")
        ax.set_ylabel(ylab)

    handles: list[Line2D] = []
    for im in CPU_IMPLS:
        if im not in cpu and im not in gpu:
            continue
        dev_label = "GPU / CPU" if (im in gpu and im in cpu) else ("GPU" if im in gpu else "CPU")
        st = series_style(im, device=dev_label)
        handles.append(
            Line2D(
                [0], [0],
                color=st["color"],
                linestyle=st["linestyle"],
                marker=st["marker"],
                markerfacecolor=st["markerfacecolor"],
                markeredgecolor=st["markeredgecolor"],
                markeredgewidth=st["markeredgewidth"],
                markersize=SINGLE_POINT_MS,
                label=str(st["label"]),
            )
        )
    return handles


def build_iter_figure(cpu_iter_csv: Path | None, gpu_iter_csv: Path | None, out_dir: Path) -> tuple[Path, Path]:
    with apply_publication_style():
        fig, axes = figure_grid(2, 2, width="double", panel_height_in=2.85)
        handles = plot_iter_sweep_axes(axes, cpu_iter_csv, gpu_iter_csv)
        fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False, fontsize=8.2)
        add_panel_letters(
            fig,
            [
                [("A", "GPU fit time vs iterations", axes[0, 0]), ("B", "GPU log-likelihood diff", axes[0, 1])],
                [("C", "CPU fit time vs iterations", axes[1, 0]), ("D", "CPU log-likelihood diff", axes[1, 1])],
            ],
        )
        return save_figure_pair(fig, out_dir, "fig_iterations")


def build_gpu_decomp_figure(decomp_csv: Path, out_dir: Path) -> tuple[Path, Path]:
    """3-panel GPU memory decomposition: active, total NVML, and total/active ratio."""
    required_cols = ("impl", "chunk", "live_alloc_gb", "nvml_total_gb")
    by_impl: dict[str, dict[int, tuple[float | None, float | None, float | None]]] = {}
    with decomp_csv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        cols = set(reader.fieldnames or [])
        missing = [c for c in required_cols if c not in cols]
        if missing:
            raise KeyError(f"{decomp_csv}: missing required column(s) {missing}")
        for r in reader:
            ch_raw = r["chunk"]
            if ch_raw in ("fullbatch", "auto"):
                continue
            active = _f(r["live_alloc_gb"])
            total = _f(r["nvml_total_gb"])
            ratio = (total / active) if (active is not None and total is not None and active > 0) else None
            by_impl.setdefault(r["impl"], {})[int(ch_raw)] = (active, total, ratio)

    with apply_publication_style():
        fig, axes = figure_grid(1, 3, width="double", panel_height_in=2.85)
        specs = [
            (axes[0, 0], 0, "Active VRAM (GiB)", "Active memory", "A"),
            (axes[0, 1], 1, "Total NVML VRAM (GiB)", "Total GPU memory", "B"),
            (axes[0, 2], 2, "Total / active ratio (x)", "Allocator overhead", "C"),
        ]
        for ax, idx, ylab, _title, _letter in specs:
            for im in GPU_IMPLS:
                pts = by_impl.get(im, {})
                xs = [X_POS[c] for c in CHUNKS if c in pts and pts[c][idx] is not None]
                ys = [pts[c][idx] for c in CHUNKS if c in pts and pts[c][idx] is not None]
                if xs:
                    st = series_style(im, device="GPU")
                    ax.plot(
                        xs,
                        ys,
                        color=st["color"],
                        linestyle=st["linestyle"],
                        marker=st["marker"],
                        markerfacecolor=st["markerfacecolor"],
                        markeredgecolor=st["markeredgecolor"],
                        markeredgewidth=st["markeredgewidth"],
                        markersize=4.5,
                        label=st["label"],
                    )
            _style_chunk_axis(ax, show_fb=False)
            ax.set_ylabel(ylab)
            if idx == 2:
                ax.yaxis.get_major_formatter().set_useOffset(False)

        handles = [
            Line2D(
                [0], [0],
                color=series_style(im, device="GPU")["color"],
                linestyle=series_style(im, device="GPU")["linestyle"],
                marker=series_style(im, device="GPU")["marker"],
                markerfacecolor=series_style(im, device="GPU")["markerfacecolor"],
                markeredgecolor=series_style(im, device="GPU")["markeredgecolor"],
                markeredgewidth=series_style(im, device="GPU")["markeredgewidth"],
                markersize=SINGLE_POINT_MS,
                label=series_style(im, device="GPU")["label"],
            )
            for im in GPU_IMPLS if im in by_impl
        ]
        fig.legend(handles=handles, loc="outside lower center", ncol=max(1, len(handles)), frameon=False, fontsize=8.0)
        add_panel_letters(
            fig,
            [[("A", "Active memory", axes[0, 0]), ("B", "Total GPU memory", axes[0, 1]), ("C", "Allocator overhead", axes[0, 2])]],
        )
        return save_figure_pair(fig, out_dir, "figS2_gpu_memory")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    add_path_args(ap)
    args, _ = ap.parse_known_args(argv)
    _, out_root = configure_paths(args.results_root, args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    cpu_block = _find_csv("block_sweep_cpu", "_block_sweep_summary.csv") or _find_csv("sweep_cpu", "_block_sweep_summary.csv")
    gpu_block = _find_csv("block_sweep_gpu", "_block_sweep_summary.csv") or _find_csv("sweep_gpu", "_block_sweep_summary.csv")
    cpu_iter = _find_csv("iter_sweep_cpu", "_iter_sweep_summary.csv") or _find_csv("sweep_cpu", "_iter_sweep_summary.csv")
    gpu_iter = _find_csv("iter_sweep_gpu", "_iter_sweep_summary.csv") or _find_csv("sweep_gpu", "_iter_sweep_summary.csv")
    gpu_decomp = _find_csv("block_sweep_gpu", "_gpumem_decomp.csv") or _find_csv("sweep_gpu", "_gpumem_decomp.csv")

    if not any((cpu_block, gpu_block, gpu_decomp)):
        raise FileNotFoundError(
            f"No aggregated sweep CSVs found under {study_agg('block_sweep_cpu').parent.parent}"
        )

    if cpu_block or gpu_block:
        build_chunk_figure(cpu_block, gpu_block, out_root)
    if gpu_decomp:
        build_gpu_decomp_figure(gpu_decomp, out_root)
    print(f"wrote sweep figures to {out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
