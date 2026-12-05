#!/usr/bin/env python3
"""Convert generated fig_amica_workflow.svg to PDF + PNG preview outside the repo."""
from __future__ import annotations

import argparse
from pathlib import Path
import cairosvg
from _paths import add_path_args, configure_paths


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    add_path_args(ap)
    ap.add_argument("--svg", type=Path, default=None, help="Input SVG (default: <out>/fig_amica_workflow.svg)")
    args = ap.parse_args(argv)
    _, out_root = configure_paths(args.results_root, args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    svg = args.svg or (out_root / "fig_amica_workflow.svg")
    cairosvg.svg2pdf(url=str(svg), write_to=str(out_root / "fig_amica_workflow.pdf"))
    cairosvg.svg2png(url=str(svg), write_to=str(out_root / "fig_amica_workflow_preview.png"), output_width=2700)
    print("Wrote PDF & PNG to", out_root)


if __name__ == "__main__":
    main()
