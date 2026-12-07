#!/usr/bin/env python3
"""Plot iteration-curve scaling (fit time vs iterations) using publication ``style.py``.

Supports BOTH:
  1. New shared README layout: ``--results-root <root> --out <dir>`` reading
     ``results/iter_curve/aggregated/iter_curve_per_run.csv``.
  2. Legacy raw-directory mode: ``--panel "LABEL=ROOT" --out <file.pdf>``.

Writes both vector PDF and 400-dpi PNG.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np

_FIG_DIR = Path(__file__).resolve().parents[2] / "scripts" / "paper" / "figures"
if str(_FIG_DIR) not in sys.path:
    sys.path.insert(0, str(_FIG_DIR))

from _paths import add_path_args, configure_paths, study_agg
from style import (
    add_panel_letters,
    apply_publication_style,
    figure_grid,
    save_figure_pair,
    series_style,
)


def _load_from_aggregated(csv_path: Path) -> list[tuple[str, dict[str, dict[int, float]]]]:
    required_cols = ("device", "dataset", "subject", "implementation", "n_iter", "fit_time_s")
    by_panel: dict[str, dict[str, dict[int, list[float]]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        cols = set(reader.fieldnames or [])
        missing = [c for c in required_cols if c not in cols]
        if missing:
            raise KeyError(f"{csv_path}: missing required column(s) {missing}")
        for r in reader:
            panel = f"{r['device'].upper()} ({r['dataset']} {r['subject']})"
            impl = r["implementation"]
            n_it = int(float(r["n_iter"]))
            fit_s = float(r["fit_time_s"])
            by_panel[panel][impl][n_it].append(fit_s)
    panels: list[tuple[str, dict[str, dict[int, float]]]] = []
    for panel in sorted(by_panel):
        impl_map = {
            impl: {it: float(np.median(vals)) for it, vals in sorted(it_map.items())}
            for impl, it_map in by_panel[panel].items()
        }
        panels.append((panel, impl_map))
    return panels


def _load_from_raw_panel(root: Path) -> dict[str, dict[int, float]]:
    by_impl: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    for fp in sorted(root.rglob("*_result.json")):
        if "warmup" in fp.parts or fp.name.startswith("warmup_"):
            continue
        d = json.loads(fp.read_text(encoding="utf-8"))
        if bool(d.get("is_warmup", False)):
            continue
        if "error" in d and d["error"] is not None:
            continue
        if "fit_time_s" not in d or d["fit_time_s"] is None:
            continue
        if "n_iter" not in d or d["n_iter"] is None:
            raise KeyError(f"{fp}: missing required key 'n_iter'")
        if "implementation" not in d or not str(d["implementation"]).strip():
            raise KeyError(f"{fp}: missing required key 'implementation'")
        n_it = int(d["n_iter"])
        if n_it <= 0:
            raise ValueError(f"{fp}: non-positive 'n_iter' value {n_it}")
        by_impl[str(d["implementation"])][n_it].append(float(d["fit_time_s"]))
    return {
        impl: {it: float(np.median(vals)) for it, vals in sorted(it_map.items())}
        for impl, it_map in by_impl.items()
    }


def render_iter_curve(panels: list[tuple[str, dict[str, dict[int, float]]]], out_dir: Path, stem: str = "fig_iter_curve") -> tuple[Path, Path]:
    n = max(1, len(panels))
    n_cols = min(2, n)
    n_rows = (n + n_cols - 1) // n_cols
    with apply_publication_style():
        fig, axes = figure_grid(n_rows, n_cols, width="double", panel_height_in=2.85)
        flat = axes.ravel()
        panel_grid: list[list[object]] = [[None for _ in range(n_cols)] for _ in range(n_rows)]
        for idx, (title, impl_map) in enumerate(panels):
            ax = flat[idx]
            dev = "GPU" if "GPU" in title.upper() else ("CPU" if "CPU" in title.upper() else None)
            for impl, pts in sorted(impl_map.items()):
                xs = sorted(pts)
                ys = [pts[x] for x in xs]
                st = series_style(impl, device=dev)
                ax.plot(
                    xs,
                    ys,
                    color=st["color"],
                    linestyle=st["linestyle"],
                    marker=st["marker"],
                    markerfacecolor=st["markerfacecolor"],
                    markeredgecolor=st["markeredgecolor"],
                    markeredgewidth=st["markeredgewidth"],
                    label=st["label"],
                )
            ax.set_xlabel("Iterations")
            ax.set_ylabel("Fit time (s)")
            ax.legend(frameon=False, loc="upper left", fontsize=8.0)
            panel_grid[idx // n_cols][idx % n_cols] = (chr(ord("A") + idx), title, ax)
        for j in range(len(panels), len(flat)):
            flat[j].set_visible(False)
        add_panel_letters(fig, panel_grid)
        return save_figure_pair(fig, out_dir, stem)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    add_path_args(ap)
    ap.add_argument("--panel", action="append", default=[], help="Optional legacy LABEL=ROOT specification")
    args = ap.parse_args(argv)

    if args.panel:
        panels = []
        for spec in args.panel:
            label, root_s = spec.split("=", 1)
            panels.append((label, _load_from_raw_panel(Path(root_s))))
        out_p = Path(args.out) if args.out is not None else Path("fig_iter_curve.pdf")
        if out_p.suffix.lower() in (".pdf", ".png"):
            out_dir, stem = out_p.parent, out_p.stem
        else:
            out_dir, stem = out_p, "fig_iter_curve"
        render_iter_curve(panels, out_dir, stem=stem)
        return 0

    _, out_root = configure_paths(args.results_root, args.out)
    src = study_agg("iter_curve", "iter_curve_per_run.csv")
    if not src.is_file():
        raise FileNotFoundError(f"Missing aggregated iter_curve table: {src}")
    panels = _load_from_aggregated(src)
    render_iter_curve(panels, out_root, stem="fig_iter_curve")
    print(f"wrote {out_root / 'fig_iter_curve.pdf'} and .png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
