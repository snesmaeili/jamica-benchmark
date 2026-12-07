#!/usr/bin/env python3
"""Generate publication runtime & memory figures from ``results/<study>/aggregated/``.

Reads strictly from:
  * ``results/block_sweep_cpu/aggregated/*_block_sweep_summary.csv``
  * ``results/block_sweep_gpu/aggregated/*_block_sweep_summary.csv``
  * ``results/iter_sweep_cpu/aggregated/*_iter_sweep_summary.csv``
  * ``results/iter_sweep_gpu/aggregated/*_iter_sweep_summary.csv``
  * ``results/block_sweep_gpu/aggregated/*_gpumem_decomp.csv``

Encodings (via :mod:`style`, never matplotlib's default cycler):
  * Colour = implementation (8-implementation validated palette)
  * Line style = precision (float64 solid, mixed dashed)
  * Marker = backend (JAX ``o``, NumPy ``s``)
  * CPU/GPU rate bands show post-selection median with unselected ``r1`` Q25--Q75 IQR.

Emits vector PDF + 400-dpi PNG to ``--out``:
  * ``fig_chunk_time_memory.{pdf,png}``
  * ``fig_iterations.{pdf,png}``
  * ``fig_gpu_memory_decomp.{pdf,png}`` (active, total NVML, total/active ratio; reserved panel dropped)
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
    apply_publication_style,
    figure_grid,
    panel_label,
    save_figure_pair,
    series_style,
)

CHUNKS = [1024, 4096, 16384, 65536, 262144, 524288, 1048576]
CLAB = {
    1024: "1K",
    4096: "4K",
    16384: "16K",
    65536: "64K",
    262144: "262K",
    524288: "512K",
    1048576: "1M",
}
X_POS = {c: math.log2(c) for c in CHUNKS}
X_FB = math.log2(1048576) + 1.2

GPU_IMPLS = ["jamica", "jamica_mixed", "amica_python", "pamica", "pyamica"]
CPU_IMPLS = ["jamica", "jamica_mixed", "jamica_numpy", "jamica_numpy_mixed", "amica_python", "pamica", "pyamica", "fortran"]


def _f(val) -> float | None:
    try:
        return None if val in (None, "", "nan") else float(val)
    except (TypeError, ValueError):
        return None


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
        out[impl].sort(key=lambda r: int(r["max_iter"]))
    return out


def _style_chunk_axis(ax, show_fb: bool = True) -> None:
    ticks = [X_POS[c] for c in CHUNKS] + ([X_FB] if show_fb else [])
    labels = [CLAB[c] for c in CHUNKS] + (["FB"] if show_fb else [])
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_xlabel("Block size (samples)")
    if show_fb:
        ax.axvline((X_POS[1048576] + X_FB) / 2.0, color=INK_MUTED, lw=0.7, ls=":", zorder=0)


def _plot_block_series(ax, data: dict[str, dict[object, dict]], impls: list[str], metric: str,
                       lo_col: str | None = None, hi_col: str | None = None, logy: bool = False) -> None:
    for impl in impls:
        pts = data.get(impl, {})
        if not pts:
            continue
        st = series_style(impl)
        xs = [X_POS[c] for c in CHUNKS if c in pts and _f(pts[c].get(metric)) is not None]
        ys = [_f(pts[c].get(metric)) for c in CHUNKS if c in pts and _f(pts[c].get(metric)) is not None]
        if xs:
            ax.plot(xs, ys, color=st["color"], linestyle=st["linestyle"], marker=st["marker"],
                    label=st["label"], zorder=3)
            if lo_col and hi_col:
                bxs = [X_POS[c] for c in CHUNKS if c in pts and _f(pts[c].get(lo_col)) is not None and _f(pts[c].get(hi_col)) is not None]
                bls = [_f(pts[c].get(lo_col)) for c in CHUNKS if c in pts and _f(pts[c].get(lo_col)) is not None and _f(pts[c].get(hi_col)) is not None]
                bhs = [_f(pts[c].get(hi_col)) for c in CHUNKS if c in pts and _f(pts[c].get(lo_col)) is not None and _f(pts[c].get(hi_col)) is not None]
                if bxs:
                    ax.fill_between(bxs, bls, bhs, color=st["color"], alpha=0.14, lw=0, zorder=1)
        # Full-batch marker (including jamica_fullbatch / jamica_mixed_fullbatch mapped onto jamica)
        fb_row = pts.get("fullbatch")
        if fb_row is None and impl == "jamica":
            fb_row = data.get("jamica_fullbatch", {}).get("fullbatch")
        elif fb_row is None and impl == "jamica_mixed":
            fb_row = data.get("jamica_mixed_fullbatch", {}).get("fullbatch")
        if fb_row is not None and _f(fb_row.get(metric)) is not None:
            ax.plot([X_FB], [_f(fb_row.get(metric))], marker="*", color=st["color"], ms=8, lw=0, zorder=4)
        # Auto block point (e.g. jamica_numpy at auto)
        auto_row = pts.get("auto")
        if auto_row is not None and _f(auto_row.get(metric)) is not None:
            ax.plot([X_POS[4096]], [_f(auto_row.get(metric))], marker=st["marker"], color=st["color"],
                    ms=6, lw=0, zorder=4, label=f"{st['label']} (auto)")
    if logy:
        ax.set_yscale("log")


def build_chunk_figure(cpu_csv: Path | None, gpu_csv: Path | None, out_dir: Path) -> tuple[Path, Path]:
    cpu = _load_summary_by_impl_chunk(cpu_csv) if cpu_csv else {}
    gpu = _load_summary_by_impl_chunk(gpu_csv) if gpu_csv else {}

    with apply_publication_style():
        fig, axes = figure_grid(2, 2, width="double", panel_height_in=2.85)
        a00, a01 = axes[0, 0], axes[0, 1]
        a10, a11 = axes[1, 0], axes[1, 1]

        _plot_block_series(a00, gpu, GPU_IMPLS, "s_per_iter_per_1m_median",
                           "s_per_iter_per_1m_p25_r1", "s_per_iter_per_1m_p75_r1", logy=True)
        a00.set_title("GPU speed vs block size")
        a00.set_ylabel("s/iter per 1M samples (log)")
        panel_label(a00, "A")

        _plot_block_series(a01, gpu, GPU_IMPLS, "mem_median")
        for gib in (24, 40, 80):
            a01.axhline(gib, color=INK_MUTED, lw=0.7, ls="--", zorder=0)
        a01.set_title("GPU peak memory vs block size")
        a01.set_ylabel("NVML peak VRAM (GiB)")
        panel_label(a01, "B")

        _plot_block_series(a10, cpu, CPU_IMPLS, "s_per_iter_per_1m_median",
                           "s_per_iter_per_1m_p25_r1", "s_per_iter_per_1m_p75_r1", logy=True)
        a10.set_title("CPU speed vs block size (64 cores)")
        a10.set_ylabel("s/iter per 1M samples (log)")
        panel_label(a10, "C")

        _plot_block_series(a11, cpu, CPU_IMPLS, "mem_median")
        a11.set_title("CPU peak memory vs block size")
        a11.set_ylabel("Peak RSS (GiB)")
        panel_label(a11, "D")

        for ax in (a00, a01, a10, a11):
            _style_chunk_axis(ax, show_fb=True)

        handles = [
            Line2D([0], [0], color=series_style(im)["color"], linestyle=series_style(im)["linestyle"],
                   marker=series_style(im)["marker"], label=series_style(im)["label"])
            for im in CPU_IMPLS if im in cpu or im in gpu
        ]
        handles.append(Line2D([0], [0], color=INK_SECONDARY, marker="*", ms=8, lw=0, label="Full batch (FB)"))
        fig.legend(handles=handles, loc="outside lower center", ncol=4, frameon=False)
        return save_figure_pair(fig, out_dir, "fig_chunk_time_memory")


def build_iter_figure(cpu_iter_csv: Path | None, gpu_iter_csv: Path | None, out_dir: Path) -> tuple[Path, Path]:
    cpu = _load_iter_summary(cpu_iter_csv) if cpu_iter_csv else {}
    gpu = _load_iter_summary(gpu_iter_csv) if gpu_iter_csv else {}

    with apply_publication_style():
        fig, axes = figure_grid(2, 2, width="double", panel_height_in=2.85)
        panels = [
            (axes[0, 0], gpu, GPU_IMPLS, "t_subj_median", "Fit time (s)", "GPU fit time vs iterations", "A"),
            (axes[0, 1], gpu, GPU_IMPLS, "ll_median", "Final log-likelihood", "GPU convergence vs iterations", "B"),
            (axes[1, 0], cpu, CPU_IMPLS, "t_subj_median", "Fit time (s)", "CPU fit time vs iterations", "C"),
            (axes[1, 1], cpu, CPU_IMPLS, "ll_median", "Final log-likelihood", "CPU convergence vs iterations", "D"),
        ]
        for ax, data, impls, col, ylab, title, letter in panels:
            for im in impls:
                rs = data.get(im, [])
                xs = [int(r["max_iter"]) for r in rs if _f(r.get(col)) is not None]
                ys = [_f(r.get(col)) for r in rs if _f(r.get(col)) is not None]
                if xs:
                    st = series_style(im)
                    ax.plot(xs, ys, color=st["color"], linestyle=st["linestyle"], marker=st["marker"], label=st["label"])
            ax.set_xlabel("Iterations (block size 65,536)")
            ax.set_ylabel(ylab)
            ax.set_title(title)
            panel_label(ax, letter)

        handles = [
            Line2D([0], [0], color=series_style(im)["color"], linestyle=series_style(im)["linestyle"],
                   marker=series_style(im)["marker"], label=series_style(im)["label"])
            for im in CPU_IMPLS if im in cpu or im in gpu
        ]
        fig.legend(handles=handles, loc="outside lower center", ncol=4, frameon=False)
        return save_figure_pair(fig, out_dir, "fig_iterations")


def build_gpu_decomp_figure(decomp_csv: Path, out_dir: Path) -> tuple[Path, Path]:
    """3-panel GPU memory decomposition (active, total NVML, ratio; reserved dropped)."""
    by_impl: dict[str, dict[int, tuple[float | None, float | None, float | None]]] = {}
    with decomp_csv.open("r", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            try:
                ch = int(r["chunk"])
            except ValueError:
                continue
            active = _f(r.get("live_alloc_gb") or r.get("active_gib"))
            total = _f(r.get("nvml_total_gb") or r.get("total_gib"))
            ratio = (total / active) if (active and total and active > 0) else _f(r.get("ratio_total_over_active"))
            by_impl.setdefault(r["impl"], {})[ch] = (active, total, ratio)

    with apply_publication_style():
        fig, axes = figure_grid(1, 3, width="double", panel_height_in=2.85)
        specs = [
            (axes[0, 0], 0, "Active VRAM (GiB)", "Active memory", "A"),
            (axes[0, 1], 1, "Total NVML VRAM (GiB)", "Total GPU memory", "B"),
            (axes[0, 2], 2, "Total / active ratio (x)", "Allocator overhead ratio", "C"),
        ]
        for ax, idx, ylab, title, letter in specs:
            for im in GPU_IMPLS:
                pts = by_impl.get(im, {})
                xs = [X_POS[c] for c in CHUNKS if c in pts and pts[c][idx] is not None]
                ys = [pts[c][idx] for c in CHUNKS if c in pts and pts[c][idx] is not None]
                if xs:
                    st = series_style(im)
                    ax.plot(xs, ys, color=st["color"], linestyle=st["linestyle"], marker=st["marker"], label=st["label"])
            _style_chunk_axis(ax, show_fb=False)
            ax.set_ylabel(ylab)
            ax.set_title(title)
            panel_label(ax, letter)

        handles = [
            Line2D([0], [0], color=series_style(im)["color"], linestyle=series_style(im)["linestyle"],
                   marker=series_style(im)["marker"], label=series_style(im)["label"])
            for im in GPU_IMPLS if im in by_impl
        ]
        fig.legend(handles=handles, loc="outside lower center", ncol=len(handles) or 1, frameon=False)
        return save_figure_pair(fig, out_dir, "fig_gpu_memory_decomp")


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

    if not any((cpu_block, gpu_block, cpu_iter, gpu_iter, gpu_decomp)):
        raise FileNotFoundError(
            f"No aggregated sweep CSVs found under {study_agg('block_sweep_cpu').parent.parent}"
        )

    if cpu_block or gpu_block:
        build_chunk_figure(cpu_block, gpu_block, out_root)
    if cpu_iter or gpu_iter:
        build_iter_figure(cpu_iter, gpu_iter, out_root)
    if gpu_decomp:
        build_gpu_decomp_figure(gpu_decomp, out_root)
    print(f"wrote sweep figures to {out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
