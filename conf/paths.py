"""Shared environment-configurable path helpers for all benchmark scripts.

All site-specific locations (datasets, scratch space, results, virtual
environments, manuscript output, Fortran reference binary) are resolved from
environment variables with portable repository-relative or user-scoped
defaults so no script embeds personal home/drive paths.
"""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(
    os.environ.get("AMICA_BENCH_REPO") or Path(__file__).resolve().parents[1]
).resolve()
SCRIPTS_DIR = REPO_ROOT / "scripts"
CONF_DIR = REPO_ROOT / "conf"
SLURM_DIR = REPO_ROOT / "slurm"

DATA_ROOT = Path(os.environ.get("AMICA_BENCH_DATA") or REPO_ROOT).resolve()
RESULTS_DIR = Path(
    os.environ.get("AMICA_BENCH_RESULTS")
    or os.environ.get("AMICA_RESULTS_DIR")
    or REPO_ROOT / "results"
).resolve()
TEX_OUT_DIR = Path(
    os.environ.get("AMICA_BENCH_TEX_OUT") or REPO_ROOT / "results" / "paper_assets"
).resolve()

_USER = os.environ.get("USER") or os.environ.get("USERNAME") or "user"
SCRATCH_ROOT = Path(
    os.environ.get("AMICA_BENCH_SCRATCH")
    or os.environ.get("SCRATCH")
    or (REPO_ROOT / "scratch")
).resolve()

VENV_DIR = Path(
    os.environ.get("AMICA_BENCH_VENV") or (REPO_ROOT / ".venv_fir")
).resolve()


def dataset_root(dataset_name: str) -> Path:
    """Resolve the BIDS root for a named dataset from env vars or ``DATA_ROOT``."""
    name = dataset_name.strip().lower()
    if name == "ds004505":
        env_val = os.environ.get("BIDS_ROOT_DS4505") or os.environ.get("DS_PATH")
        if env_val:
            return Path(env_val)
        return DATA_ROOT / "datasets" / "ds004505" / "raw_bids"
    if name == "ds004504":
        env_val = os.environ.get("BIDS_ROOT_DS4504")
        if env_val:
            return Path(env_val)
        return DATA_ROOT / "datasets" / "ds004504"
    if name == "ds004621":
        env_val = os.environ.get("BIDS_ROOT_DS4621")
        if env_val:
            return Path(env_val)
        return DATA_ROOT / "datasets" / "ds004621"
    raise ValueError(f"Unknown dataset name: {dataset_name!r}")


def fortran_binary() -> Path:
    """Resolve the Fortran AMICA reference binary from env or PATH fallback."""
    env_val = os.environ.get("AMICA17_BIN") or os.environ.get("AMICA_FORTRAN_BIN")
    if env_val:
        return Path(env_val)
    return Path("amica17")


def data_path(*parts: str) -> Path:
    """Resolve a path relative to ``DATA_ROOT``."""
    return DATA_ROOT.joinpath(*parts)


def results_path(*parts: str) -> Path:
    """Resolve a path relative to ``RESULTS_DIR``."""
    return RESULTS_DIR.joinpath(*parts)
