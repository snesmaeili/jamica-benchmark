"""Shared environment-configurable path helpers for all benchmark scripts.

All site-specific locations (datasets, scratch space, results, virtual
environments, manuscript output, Fortran reference binary) are resolved from
environment variables with portable repository-relative or cluster-configured
defaults so no script embeds stale personal paths.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

REPO_ROOT = Path(
    os.environ.get("AMICA_BENCH_REPO") or Path(__file__).resolve().parents[1]
).resolve()
SCRIPTS_DIR = REPO_ROOT / "scripts"
CONF_DIR = REPO_ROOT / "conf"
SLURM_DIR = REPO_ROOT / "slurm"
DATASETS_YAML = CONF_DIR / "datasets.yaml"

DEFAULT_FIR_CUDA129_VENV = "/scratch/hamza97/jamica_opt_bench/.venv_fir_cuda129"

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
    os.environ.get("AMICA_BENCH_VENV")
    or os.environ.get("AMICA_VENV")
    or DEFAULT_FIR_CUDA129_VENV
)


def load_datasets_config(path: Path | None = None) -> dict[str, dict[str, Any]]:
    """Load ``conf/datasets.yaml`` (empty dict if PyYAML is unavailable)."""
    cfg_path = path or DATASETS_YAML
    if not cfg_path.exists():
        return {}
    try:
        import yaml

        loaded = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        return loaded if isinstance(loaded, dict) else {}
    except Exception:
        return {}


def dataset_root(dataset_name: str) -> Path:
    """Resolve the BIDS root for a named dataset from env vars, ``datasets.yaml``, or ``DATA_ROOT``.

    Resolution priority:
    1. Dataset-specific environment variable(s) (``BIDS_ROOT_DS4505`` / ``DS_PATH``,
       ``BIDS_ROOT_DS4504``, ``BIDS_ROOT_DS4621``).
    2. ``AMICA_BENCH_DATA`` when explicitly set in the environment.
    3. Configured ``path`` from ``conf/datasets.yaml`` if present on disk.
    4. Repository-relative ``DATA_ROOT / "datasets" / ...`` fallback.
    """
    name = dataset_name.strip().lower()
    env_map: dict[str, tuple[str, ...]] = {
        "ds004505": ("BIDS_ROOT_DS4505", "DS_PATH"),
        "ds004504": ("BIDS_ROOT_DS4504",),
        "ds004621": ("BIDS_ROOT_DS4621",),
    }
    rel_map: dict[str, tuple[str, ...]] = {
        "ds004505": ("datasets", "ds004505", "raw_bids"),
        "ds004504": ("datasets", "ds004504"),
        "ds004621": ("datasets", "ds004621"),
    }
    if name not in env_map:
        raise ValueError(f"Unknown dataset name: {dataset_name!r}")

    for var in env_map[name]:
        env_val = os.environ.get(var)
        if env_val:
            return Path(env_val)

    explicit_data_root = os.environ.get("AMICA_BENCH_DATA")
    if explicit_data_root:
        return Path(explicit_data_root).joinpath(*rel_map[name])

    cfg = load_datasets_config().get(name) or {}
    yaml_path = cfg.get("path")
    if yaml_path:
        candidate = Path(str(yaml_path))
        if candidate.exists():
            return candidate

    return DATA_ROOT.joinpath(*rel_map[name])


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
