"""Shared path resolution for paper figure and table generators.

All benchmark results and generated manuscript outputs live OUTSIDE this git
repository. Configure via CLI flags (``--results-root`` and ``--out``) or via
environment variables:

``JAMICA_BENCH_RESULTS`` (fallback: ``AMICA_BENCH_DATA``)
    Directory containing completed benchmark results from the cluster campaign
    (on the cluster during runs: ``/scratch/$USER/...``; archived to
    ``/project`` and local storage, and published to Zenodo at release).

``JAMICA_BENCH_OUT`` (fallback: ``AMICA_BENCH_TEX_OUT``)
    Output directory for emitted PDFs, PNGs, and ``.tex`` tables. Defaults to
    ``<results-root>/paper_assets`` so generated files never land inside the
    repository tree.
"""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

# scripts/paper/figures/_paths.py -> figures -> paper -> scripts -> repo root
REPO_ROOT = Path(__file__).resolve().parents[3]


def _first_env(*names: str) -> str | None:
    for name in names:
        val = os.environ.get(name)
        if val:
            return val
    return None


def _default_results_root() -> Path:
    env_val = _first_env("JAMICA_BENCH_RESULTS", "AMICA_BENCH_DATA")
    if env_val:
        return Path(env_val).expanduser().resolve()
    return (Path(tempfile.gettempdir()) / "jamica_bench_results").resolve()


def _default_out_root(results_root: Path) -> Path:
    env_val = _first_env("JAMICA_BENCH_OUT", "AMICA_BENCH_TEX_OUT")
    if env_val:
        return Path(env_val).expanduser().resolve()
    return (results_root / "paper_assets").resolve()


DATA_ROOT = _default_results_root()
OUT_ROOT = _default_out_root(DATA_ROOT)


def configure_paths(
    results_root: str | Path | None = None,
    out_root: str | Path | None = None,
) -> tuple[Path, Path]:
    """Update module-level ``DATA_ROOT`` and ``OUT_ROOT`` from CLI arguments."""
    global DATA_ROOT, OUT_ROOT
    if results_root is not None:
        DATA_ROOT = Path(results_root).expanduser().resolve()
    if out_root is not None:
        OUT_ROOT = Path(out_root).expanduser().resolve()
    elif results_root is not None and _first_env("JAMICA_BENCH_OUT", "AMICA_BENCH_TEX_OUT") is None:
        OUT_ROOT = (DATA_ROOT / "paper_assets").resolve()
    return DATA_ROOT, OUT_ROOT


def add_path_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Attach standard ``--results-root`` and ``--out`` options to a CLI parser."""
    parser.add_argument(
        "--results-root",
        type=Path,
        default=None,
        help="Root directory of benchmark results outside the repo (default: $JAMICA_BENCH_RESULTS).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output directory for emitted figures/tables outside the repo (default: $JAMICA_BENCH_OUT or <results-root>/paper_assets).",
    )
    return parser


def data(*parts: str) -> Path:
    """Resolve a relative data path against ``DATA_ROOT``."""
    return DATA_ROOT.joinpath(*parts)


def study_agg(study: str, *parts: str) -> Path:
    """Resolve ``<DATA_ROOT>/results/<study>/aggregated/<parts...>``."""
    return DATA_ROOT / "results" / study / "aggregated" / Path(*parts) if parts else (DATA_ROOT / "results" / study / "aggregated")


def study_md(study: str) -> Path:
    """Resolve ``<DATA_ROOT>/results/<study>/STUDY.md``."""
    return DATA_ROOT / "results" / study / "STUDY.md"


def out(name: str) -> Path:
    """Resolve an emitted asset name against ``OUT_ROOT``, creating the dir."""
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    return OUT_ROOT / name
