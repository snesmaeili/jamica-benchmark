#!/usr/bin/env python
"""Regenerate the coordinated final figures for the AMICA preprint.

The script is intentionally local and analysis-only. It reads completed benchmark
artifacts from the validation workspace, performs no model fitting, and writes the
main and supplementary vector PDFs (including Supplementary Figure S4) used by
``zenodo.tex`` plus PNG previews.
"""
from __future__ import annotations

import ast
import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys
import tomllib
import warnings

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy import stats as scipy_stats

# NumPy 2 archives refer to ``numpy._core`` when they contain object arrays.
# Alias that private module path when regenerating figures under NumPy 1.x.
if "numpy._core" not in sys.modules:
    sys.modules["numpy._core"] = np.core
    sys.modules["numpy._core.multiarray"] = np.core.multiarray
    sys.modules["numpy._core.numeric"] = np.core.numeric
    sys.modules["numpy._core.umath"] = np.core.umath


from _paths import DATA_ROOT, OUT_ROOT, REPO_ROOT, add_path_args, configure_paths, data, study_agg
import style as pubstyle
from style import finish_axes, panel_title

HERE = Path(__file__).resolve().parent
FIG_DIR = OUT_ROOT
WORKSPACE = DATA_ROOT
REFERENCE_EVIDENCE = study_agg("parity_fortran", "fig2_reference_evidence.json")
REFERENCE_DENSITY = study_agg("parity_fortran", "fig2_reference_density.csv")
FIG2_TOPOGRAPHY_ROOT = study_agg("synthetic_v2", "fig2_topography_data")
FIG2_TOPOGRAPHY_MATCHED = FIG2_TOPOGRAPHY_ROOT / "matched_topographies.csv"
FIG2_TOPOGRAPHY_SUMMARY = FIG2_TOPOGRAPHY_ROOT / "topography_recovery_summary.csv"
FIG2_TOPOGRAPHY_SELECTED = FIG2_TOPOGRAPHY_ROOT / "panel_d_selected_sources.csv"
FIG2_TOPOGRAPHY_CONFIG = FIG2_TOPOGRAPHY_ROOT / "method_configuration.csv"
FIG2_TOPOGRAPHY_MAPS = FIG2_TOPOGRAPHY_ROOT / "figure2_topography_maps.npz"
FIG2_TOPOGRAPHY_MANIFEST = FIG2_TOPOGRAPHY_ROOT / "figure2_topography_manifest.json"
FIG1_EMPIRICAL_DENSITIES = study_agg("realeeg", "fig1_empirical_densities.csv")
FIG1_EMPIRICAL_AUDIT = study_agg("realeeg", "fig1_empirical_densities_audit.json")
FIG3_SYNTHETIC_AUDIT = study_agg("synthetic_v2", "fig3_synthetic_recovery_audit.csv")

CAMPAIGN_ROOT = WORKSPACE
BENCH_505 = study_agg("realeeg", "ds004505", "benchmark_results.csv")
BENCH_505_MIXED = study_agg("realeeg_mixed", "ds004505", "benchmark_results.csv")
BENCH_505_TIMED = study_agg("realeeg_cpu_timed", "benchmark_timing_results.csv")
BENCH_504 = study_agg("realeeg", "ds004504", "benchmark_results.csv")
BENCH_621 = study_agg("realeeg", "ds004621", "benchmark_results.csv")
FIG4A_PAIRED_SUBJECTS = ("sub-01", "sub-02", "sub-04", "sub-09", "sub-19")
ITER_TRACE = BENCH_505.with_name("iteration_trace.csv")
def _resolve_jamica_src() -> Path | None:
    """Locate the installed ``jamica`` package directory without importing JAX."""
    spec = importlib.util.find_spec("jamica")
    if spec is not None and spec.origin:
        return Path(spec.origin).resolve().parent
    return None


def _rel_path(path: Path) -> str:
    """Return a POSIX path relative to WORKSPACE or REPO_ROOT when possible."""
    resolved = path.resolve()
    for base in (WORKSPACE.resolve(), REPO_ROOT.resolve()):
        try:
            return resolved.relative_to(base).as_posix()
        except ValueError:
            continue
    return resolved.as_posix()


def _installed_jamica_provenance() -> dict:
    """Describe the installed ``jamica`` package without importing JAX."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from amica_python.benchmark.provenance import detect_jamica_commit, tree_digest

    src = _resolve_jamica_src()
    try:
        version = importlib.metadata.version("jamica")
    except Exception:
        version = "unknown"
    commit, commit_source = detect_jamica_commit(src / "__init__.py" if src else None)
    return {
        "package": "jamica",
        "version": version,
        "commit": commit,
        "commit_source": commit_source,
        "source_dir": str(src) if src is not None else None,
        "tree_digest": tree_digest(src) if src is not None and src.exists() else None,
    }


JAMICA_SRC = _resolve_jamica_src()
JAMICA_RELEASE = _installed_jamica_provenance()
AMICA_CONFIG_SOURCE = (JAMICA_SRC / "config.py") if JAMICA_SRC is not None else None
AMICA_GPU_SUBMISSION = REPO_ROOT / "benchmark/cc_benchmark/submit_jax_gpu.sh"
PINS_TOML = REPO_ROOT / "benchmark/cc_benchmark/pins.toml"


def load_comparator_version_labels(pins_path: Path | None = None) -> dict[str, dict[str, str]]:
    """Resolve comparator display/axis version labels from ``pins.toml``."""
    path = Path(pins_path) if pins_path is not None else PINS_TOML
    pins = tomllib.loads(path.read_text(encoding="utf-8"))
    pkg_meta: dict[str, tuple[dict, dict]] = {}
    for venv in pins.get("venv", []):
        for pkg in venv.get("packages", []):
            pkg_meta[str(pkg["name"])] = (pkg, venv)

    def _resolve_pkg(pkg_name: str) -> tuple[str, str]:
        pkg, venv = pkg_meta[pkg_name]
        commit = str(pkg["commit"]) if "commit" in pkg and pkg["commit"] is not None else ""
        commit_short = commit[:7] if commit else ""
        if "version" in pkg and pkg["version"]:
            version = str(pkg["version"])
        elif "tag" in venv and venv["tag"]:
            version = str(venv["tag"])
        elif commit_short:
            version = commit_short
        else:
            raise KeyError(f"{path}: package {pkg_name!r} missing 'version', venv 'tag', and 'commit'")
        return version, commit_short

    scott_ver, scott_sha = _resolve_pkg("amica-python")
    pya_ver, pya_sha = _resolve_pkg("pyamica")
    pam_ver, pam_sha = _resolve_pkg("pamica")
    fortran_name = str(pins.get("fortran", {}).get("name", "amica17"))
    fortran_ver = "1.7" if fortran_name.endswith("17") else fortran_name

    return {
        "scott_huberty": {
            "version": scott_ver,
            "commit_short": scott_sha,
            "display": f"Scott–Huberty amica-python {scott_ver}",
            "axis": f"AMICA-Python\n{scott_ver} CPU",
        },
        "pyamica": {
            "version": pya_ver,
            "commit_short": pya_sha,
            "display": f"PyAMICA {pya_ver}",
            "axis": f"pyamica\n{pya_ver} CPU",
        },
        "pamica": {
            "version": pam_ver,
            "commit_short": pam_sha,
            "display": f"pAMICA {pam_ver}",
            "axis": f"pAMICA\n{pam_ver} CPU",
        },
        "fortran": {
            "version": fortran_ver,
            "commit_short": str(pins.get("fortran", {}).get("sha256", ""))[:7],
            "display": f"Fortran AMICA {fortran_ver}",
            "axis": f"Fortran AMICA\n{fortran_ver} CPU",
        },
    }


COMPARATOR_LABELS = load_comparator_version_labels()

_IMPL_LABEL_SPEC: dict[str, dict[str, object]] = {
    "amica_python_jax_chunked": {
        "pins_key": None,
        "display_base": "jamica JAX (GPU, chunked)",
        "axis_base": "jamica JAX (GPU)\n(chunked)",
        "include_version": False,
        "version_keys": ("package_version", "jamica_version", "version"),
        "prov_dists": ("jamica",),
    },
    "amica_python_jax": {
        "pins_key": None,
        "display_base": "jamica JAX (CPU)",
        "axis_base": "jamica JAX (CPU)",
        "include_version": False,
        "version_keys": ("package_version", "jamica_version", "version"),
        "prov_dists": ("jamica",),
    },
    "scott_huberty_torch": {
        "pins_key": "scott_huberty",
        "display_base": "Scott–Huberty amica-python",
        "axis_base": "AMICA-Python",
        "device_suffix": "CPU",
        "include_version": True,
        "version_keys": ("package_version", "version"),
        "prov_dists": ("amica-python", "amica"),
    },
    "pyamica_torch": {
        "pins_key": "pyamica",
        "display_base": "PyAMICA",
        "axis_base": "pyamica",
        "device_suffix": "CPU",
        "include_version": True,
        "version_keys": ("package_version", "version"),
        "prov_dists": ("pyamica",),
    },
    "pamica_torch": {
        "pins_key": "pamica",
        "display_base": "pAMICA",
        "axis_base": "pAMICA",
        "device_suffix": "CPU",
        "include_version": True,
        "version_keys": ("pamica_version", "package_version", "version"),
        "prov_dists": ("pamica",),
    },
    "fortran_amica17": {
        "pins_key": "fortran",
        "display_base": "Fortran AMICA",
        "axis_base": "Fortran AMICA",
        "device_suffix": "CPU",
        "include_version": True,
        "version_keys": ("package_version", "fortran_version", "version"),
        "prov_dists": (),
    },
}


def _extract_recorded_version(impl_key: str, record: dict) -> str | None:
    """Extract the comparator package version actually recorded in a result JSON."""
    spec = _IMPL_LABEL_SPEC.get(impl_key, {})
    for key in spec.get("version_keys", ("package_version", "version")):
        val = record.get(key)
        if isinstance(val, str) and val.strip() and val.strip().lower() != "unknown":
            return val.strip()
    prov = record.get("provenance")
    if isinstance(prov, dict):
        if impl_key.startswith("amica_python_") and isinstance(prov.get("jamica_version"), str):
            v = prov["jamica_version"].strip()
            if v and v.lower() != "unknown":
                return v
        pkgs = prov.get("packages")
        if isinstance(pkgs, dict):
            lower_pkgs = {k.lower(): v for k, v in pkgs.items() if isinstance(v, dict)}
            for dist in spec.get("prov_dists", ()):
                entry = lower_pkgs.get(dist.lower())
                if entry and isinstance(entry.get("version"), str):
                    v = entry["version"].strip()
                    if v and v.lower() != "unknown":
                        return v
    return None


def resolve_comparator_label(
    impl_key: str,
    record: dict,
    *,
    pins_path: Path | None = None,
) -> tuple[str, str]:
    """Build ``(display_label, axis_label)`` from the version recorded in ``record``.

    Never guesses an unrecorded version from ``pins.toml``: if ``record`` has no
    recorded version, emits ``"<Name> (version not recorded)"``. If a recorded
    version differs from ``pins.toml``, emits a warning naming both versions and
    still labels the figure with the recorded version from ``record``.
    """
    spec = _IMPL_LABEL_SPEC[impl_key]
    display_base = str(spec["display_base"])
    axis_base = str(spec["axis_base"])
    if not spec.get("include_version", True):
        return display_base, axis_base

    dev_suffix = str(spec.get("device_suffix", "CPU"))
    recorded = _extract_recorded_version(impl_key, record)
    pins_key = spec.get("pins_key")
    pinned = None
    if pins_key is not None:
        try:
            pinned = load_comparator_version_labels(pins_path)[str(pins_key)]["version"]
        except Exception:
            pinned = None

    if not recorded:
        return (
            f"{display_base} (version not recorded)",
            f"{axis_base}\n(version not recorded)",
        )

    if pinned and recorded != pinned:
        warnings.warn(
            f"Result file for {display_base} ({impl_key}) records version {recorded!r}, "
            f"which differs from pins.toml version {pinned!r}; labeling figure with "
            f"recorded version {recorded!r}.",
            UserWarning,
            stacklevel=2,
        )
    return f"{display_base} {recorded}", f"{axis_base}\n{recorded} {dev_suffix}"
# Cross-implementation memory, fixed-workload, multimodel, and synthetic paths
# resolved strictly through results/<study>/aggregated/.
MEMORY_CSV = study_agg("memory_pairs", "mem_comparison_table.csv")
MEMORY_JSON_ROOT = study_agg("memory_pairs")
MEMORY_MULTISUBJECT_ROOT = study_agg("memory_pairs", "mem_multisubj")
MEMORY_RECHECK_ROOT = study_agg("memory_pairs")
FIXED_WORKLOAD_CPU_ROOT = study_agg("fixed_workload")
RUNTIME_GPU_ROOTS = {
    100: study_agg("fixed_workload"),
}
FIG4_RUNTIME_AUDIT = FIG_DIR / "fig4_fixed_workload_runtime_audit.csv"
RUNTIME_RUNNER = REPO_ROOT / "amica_python/benchmark/runner.py"
MEMORY_MEASUREMENT = REPO_ROOT / "benchmark/comparator/runners/_common.py"
MEMORY_AMICA_RUNNER = REPO_ROOT / "benchmark/comparator/runners/run_amica_python.py"
MEMORY_SCOTT_RUNNER = REPO_ROOT / "benchmark/comparator/runners/run_scott_huberty.py"
MEMORY_PYAMICA_RUNNER = REPO_ROOT / "benchmark/comparator/runners/run_pyamica.py"
SYNTHETIC_JSON = study_agg("multimodel", "synthetic_summary.json")
MULTIMODEL_PROTOCOL = REPO_ROOT / "scripts/multimodel/paper_protocol"
MULTIMODEL_RUNNER = MULTIMODEL_PROTOCOL / "run_multimodel_benchmark.py"
MULTIMODEL_SUBMISSION = MULTIMODEL_PROTOCOL / "submit_multimodel_cohort.sh"
MULTIMODEL_SYNTHETIC_RUNNER = MULTIMODEL_PROTOCOL / "run_synthetic_multimodel.py"
CONVERGENCE_ROLLING_WINDOW = 25
CONVERGENCE_TERMINAL_START = 2751
CONVERGENCE_TERMINAL_END = 3000
MM_ROOT = study_agg("multimodel")
MM_ROOTS = {
    "ds004505 task (120 ch)": MM_ROOT / "mmbench_ds004505",
    "ds004505 task (19 ch)": MM_ROOT / "mmbench_ds004505_ch19",
    "ds004504 rest (19 ch)": MM_ROOT / "mmbench_ds004504",
    "ds004621 rest (127 ch)": MM_ROOT / "mmbench_ds004621",
}
SURR_ROOTS = {
    "ds004505 phase surrogate": MM_ROOT / "mmbench_ds004505_surr",
    "ds004504 phase surrogate": MM_ROOT / "mmbench_ds004504_surr",
}
SINGLE_MODEL_SYNTHETIC_ROOTS = {
    ("Heterogeneous mixture", "3,000"): study_agg("synthetic_v2", "synthetic_v2_mixed"),
    ("Heterogeneous mixture", "10,000"): study_agg("synthetic_v2", "synthetic_v2_mixed_amica10k"),
}


# Neutral inks from style.py; implementation colours come strictly from pubstyle.impl_color(...).
GREY = pubstyle.INK_SECONDARY
LIGHT_GREY = pubstyle.INK_MUTED
VERY_LIGHT_GREY = "#F4F5F6"
INK = pubstyle.INK

COMPARATOR_COLORS = {
    "Picard": pubstyle.impl_color("picard"),
    "Infomax": pubstyle.impl_color("infomax"),
    "FastICA": pubstyle.impl_color("fastica"),
}
COMPARATOR_MARKERS = {"Picard": "o", "Infomax": "s", "FastICA": "D"}
COMPARATOR_LABELS = {"Picard": "Picard", "Infomax": "Ext. Infomax", "FastICA": "FastICA"}
DATASET_ORDER = ["ds004505", "ds004504", "ds004621"]
# Accessions stay the join key everywhere; these task-descriptive names are the only
# thing a reader ever sees, so no figure has to be decoded against the config table.
DATASET_DISPLAY = {
    "ds004505": "Table tennis",
    "ds004504": "Eyes-closed rest",
    "ds004621": "Eyes-open rest",
}


def dataset_display(text: str) -> str:
    """Swap accessions for reader-facing names in a string that is about to be drawn.

    Render-time only: archived audit/provenance records keep their accessions.
    """
    for accession, name in DATASET_DISPLAY.items():
        text = text.replace(accession, name)
    return text
COMPARATOR_ORDER = ["Picard", "Infomax", "FastICA"]
REAL_CONTRAST_Y = np.asarray([0.0, 1.0, 2.0, 3.8, 4.8, 5.8, 7.6, 8.6, 9.6])
AMICA_BENCHMARK_METHOD = "AMICA-Python (JAX-GPU)"


def set_style() -> None:
    rc = dict(pubstyle._PUBLICATION_RC)
    # Multi-panel manuscript figures here use explicit add_gridspec/subplots_adjust geometry.
    rc["figure.constrained_layout.use"] = False
    mpl.rcParams.update(rc)


def _require_columns(df: pd.DataFrame, columns: list[str] | tuple[str, ...], path: Path) -> None:
    """Fail closed naming both the file path and any missing columns."""
    missing = [col for col in columns if col not in df.columns]
    if missing:
        raise KeyError(f"{path}: missing required columns {missing}")


def _require_keys(mapping: dict, keys: list[str] | tuple[str, ...], path: Path) -> None:
    """Fail closed naming both the file path and any missing keys."""
    missing = [key for key in keys if key not in mapping]
    if missing:
        raise KeyError(f"{path}: missing required keys {missing}")


def save_figure(
    fig: mpl.figure.Figure,
    stem: str,
    *,
    svg: bool = False,
    png_dpi: int = pubstyle.SAVEFIG_DPI,
) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    if svg:
        fig.savefig(FIG_DIR / f"{stem}.svg", bbox_inches="tight", facecolor=pubstyle.SURFACE)
    pubstyle.save_figure_pair(fig, FIG_DIR, stem)


def _box(
    ax: mpl.axes.Axes,
    xy: tuple[float, float],
    width: float,
    height: float,
    text: str,
    *,
    fc: str = "white",
    ec: str = INK,
    fontsize: float = 7.5,
    weight: str = "normal",
    radius: float = 0.025,
    text_color: str = INK,
) -> FancyBboxPatch:
    x, y = xy
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle=f"round,pad=0.012,rounding_size={radius}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=0.9,
        clip_on=False,
    )
    ax.add_patch(patch)
    ax.text(
        x + width / 2,
        y + height / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight=weight,
        color=text_color,
        linespacing=1.18,
    )
    return patch


def _arrow(
    ax: mpl.axes.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    color: str = INK,
    lw: float = 1.0,
    connectionstyle: str = "arc3",
) -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=8,
            linewidth=lw,
            color=color,
            connectionstyle=connectionstyle,
        )
    )


# ---------------------------------------------------------------------------
# Figure 1: conceptual model, workflow, implementation, validation
# ---------------------------------------------------------------------------
def make_figure1() -> None:
    """Build Figure 1: jamica architecture (Panel A) and empirical adaptive densities (Panel B)."""
    set_style()
    empirical = pd.read_csv(FIG1_EMPIRICAL_DENSITIES)
    _require_columns(
        empirical,
        ("component", "mean_rho", "activation", "empirical_density", "fitted_density"),
        FIG1_EMPIRICAL_DENSITIES,
    )
    components = (
        empirical[["component", "mean_rho"]]
        .drop_duplicates()
        .sort_values("mean_rho")
        .reset_index(drop=True)
    )
    if components.empty:
        raise ValueError(f"{FIG1_EMPIRICAL_DENSITIES}: no empirical density components found")

    jamica_blue = pubstyle.impl_color("jamica")
    fig = plt.figure(figsize=(7.4, 4.55))
    outer = fig.add_gridspec(
        2,
        1,
        left=0.095,
        right=0.985,
        bottom=0.115,
        top=0.935,
        height_ratios=[0.95, 1.05],
        hspace=0.44,
    )

    # Panel A: jamica architecture diagram (box labels <= 4 words; Decision-20 notation D, m)
    ax_a = fig.add_subplot(outer[0, 0])
    ax_a.set_xlim(-0.02, 1.02)
    ax_a.set_ylim(-0.02, 1.02)
    ax_a.axis("off")

    # Left column: inputs
    box_fs = pubstyle.ANNOTATION_PT
    in_x, in_w, in_h = 0.012, 0.172, 0.215
    for label, y0 in (("NumPy array", 0.725), ("MNE Raw", 0.395), ("MNE Epochs", 0.065)):
        _box(ax_a, (in_x, y0), in_w, in_h, label, fc="#F4F7FB", ec=INK, fontsize=box_fs, weight="bold")
        _arrow(ax_a, (in_x + in_w + 0.008, y0 + in_h / 2.0), (0.216, 0.50), color=INK, lw=0.95)

    # Center container: shared AMICA EM core, block-wise E-step, and three identically styled backends
    ax_a.add_patch(
        FancyBboxPatch(
            (0.226, 0.04),
            0.468,
            0.92,
            boxstyle="round,pad=0.010,rounding_size=0.025",
            facecolor="#FAFCFF",
            edgecolor="#B9C5D4",
            linewidth=0.95,
            linestyle="--",
            zorder=1,
        )
    )
    _box(
        ax_a,
        (0.250, 0.72),
        0.420,
        0.195,
        r"AMICA EM ($D$, $m$)",
        fc="#EAF3FD",
        ec=jamica_blue,
        fontsize=box_fs,
        weight="bold",
        text_color=INK,
    )
    _box(
        ax_a,
        (0.250, 0.425),
        0.222,
        0.19,
        "Block-wise E-step",
        fc=pubstyle.SURFACE,
        ec=jamica_blue,
        fontsize=box_fs,
        weight="bold",
        text_color=INK,
    )
    _box(
        ax_a,
        (0.510, 0.425),
        0.160,
        0.19,
        r"Block size $B$",
        fc="#F4F7FB",
        ec=pubstyle.INK_MUTED,
        fontsize=box_fs,
        weight="normal",
        text_color=INK,
    )
    _arrow(ax_a, (0.502, 0.520), (0.480, 0.520), color=pubstyle.INK_SECONDARY, lw=0.9)
    _arrow(ax_a, (0.361, 0.710), (0.361, 0.625), color=jamica_blue, lw=0.9)

    # All three backend boxes share one identical visual style (same fill, border, font)
    backend_boxes = (("JAX GPU", 0.250), ("JAX CPU", 0.400), ("NumPy CPU", 0.550))
    backend_w, backend_h = 0.120, 0.19
    ax_a.plot([0.361, 0.361], [0.413, 0.358], color=pubstyle.INK_SECONDARY, linewidth=0.9, zorder=2)
    ax_a.plot(
        [backend_boxes[0][1] + backend_w / 2.0, backend_boxes[-1][1] + backend_w / 2.0],
        [0.358, 0.358],
        color=pubstyle.INK_SECONDARY,
        linewidth=0.9,
        zorder=2,
    )
    for label, bx in backend_boxes:
        _box(
            ax_a,
            (bx, 0.095),
            backend_w,
            backend_h,
            label,
            fc="#F4F7FB",
            ec=INK,
            fontsize=box_fs,
            weight="bold",
            text_color=INK,
        )
        _arrow(ax_a, (bx + backend_w / 2.0, 0.358), (bx + backend_w / 2.0, 0.298), color=pubstyle.INK_SECONDARY, lw=0.85)

    # Right column: outputs
    out_x, out_w, out_h = 0.742, 0.246, 0.245
    for label, y0 in (("mne.preprocessing.ICA", 0.58), ("Multi-model result", 0.175)):
        _box(ax_a, (out_x, y0), out_w, out_h, label, fc="#F4F7FB", ec=INK, fontsize=box_fs, weight="bold")
        _arrow(ax_a, (0.704, 0.50), (out_x - 0.008, y0 + out_h / 2.0), color=INK, lw=0.95)

    # Panel B: empirical adaptive densities — ONE shared y-axis label "Density", no stray ticks
    n_comp = len(components)
    b_grid = outer[1, 0].subgridspec(1, n_comp, wspace=0.18)
    b_axes: list[mpl.axes.Axes] = []
    for idx in range(n_comp):
        ax = fig.add_subplot(b_grid[0, idx], sharey=b_axes[0] if b_axes else None)
        b_axes.append(ax)
    ymax_global = max(
        float(empirical["fitted_density"].max()),
        float(empirical["empirical_density"].max()),
        1.0,
    )
    # Consistent symmetric x-limits and x-ticks across all Panel B subplots.
    act_abs_max = float(np.max(np.abs(empirical["activation"].to_numpy(float))))
    x_tick_global = max(1, int(round(act_abs_max)))
    x_bound_global = max(act_abs_max, float(x_tick_global)) * 1.04
    for idx, row in enumerate(components.itertuples(index=False)):
        ax = b_axes[idx]
        values = empirical[empirical.component == row.component].sort_values("activation")
        act = values["activation"].to_numpy(float)
        emp_d = np.clip(values["empirical_density"].to_numpy(float), 1e-4, None)
        fit_d = np.clip(values["fitted_density"].to_numpy(float), 1e-4, None)
        width = float(np.median(np.diff(act))) if act.size > 1 else 0.2
        ax.bar(
            act,
            emp_d,
            width=width,
            color="#D7D9DC",
            edgecolor="none",
            rasterized=True,
            label="Empirical",
        )
        ax.plot(
            act,
            fit_d,
            color=jamica_blue,
            linewidth=1.5,
            label=rf"IC {int(row.component)} ($\bar{{\rho}}={row.mean_rho:.2f}$)",
        )
        ax.set_yscale("log")
        ax.set_ylim(1e-4, max(2.0, ymax_global * 2.5))
        ax.set_yticks([1e-4, 1e-2, 1e0])
        ax.set_xlim(-x_bound_global, x_bound_global)
        ax.set_xticks([-x_tick_global, 0, x_tick_global])
        ax.minorticks_off()
        ax.set_xlabel("Activation (SD)")
        if idx == 0:
            ax.set_ylabel("Density")
        else:
            ax.tick_params(labelleft=False)
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.02),
            frameon=False,
            fontsize=pubstyle.DENSE_PT,
            handlelength=1.2,
            borderaxespad=0.0,
            labelspacing=0.20,
        )
        finish_axes(ax, None)

    pubstyle.add_panel_letters(
        fig,
        [
            [("A", "", ax_a)],
            [("B", "", b_axes)],
        ],
    )
    save_figure(fig, "fig_amica_workflow", svg=True)


# ---------------------------------------------------------------------------
# Figure 3: single-model real-EEG benchmark
# ---------------------------------------------------------------------------
def load_real_benchmarks() -> pd.DataFrame:
    frames = []
    for ds, path in zip(DATASET_ORDER, [BENCH_505, BENCH_504, BENCH_621]):
        d = pd.read_csv(path)
        d["dataset"] = ds
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def bootstrap_ci(values: np.ndarray, statistic: str, seed: int = 0) -> tuple[float, float]:
    """Return a deterministic percentile-bootstrap interval over subjects."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    samples = values[rng.integers(0, values.size, size=(10_000, values.size))]
    if statistic == "mean":
        boot = samples.mean(axis=1)
    elif statistic == "dz":
        sd = samples.std(axis=1, ddof=1)
        boot = np.divide(samples.mean(axis=1), sd, out=np.full_like(sd, np.nan), where=sd > 0)
    else:
        raise ValueError(statistic)
    return tuple(np.nanpercentile(boot, [2.5, 97.5]).tolist())


def real_contrasts(df: pd.DataFrame) -> list[dict]:
    rows: list[dict] = []
    always_required = ["mir_kbits_s", "remnant_pmi_percent"]
    dip_metrics = ["nd_5_percent", "nd_10_percent"]
    for ds in DATASET_ORDER:
        d = df[df["dataset"] == ds]
        amica = d[d["method"] == AMICA_BENCHMARK_METHOD].set_index("subject")
        if amica.empty or not amica.index.is_unique:
            raise ValueError(f"{ds}: expected one {AMICA_BENCHMARK_METHOD} row per subject")
        for comparator in COMPARATOR_ORDER:
            comp = d[d["method"] == comparator].set_index("subject")
            if comp.empty or not comp.index.is_unique:
                raise ValueError(f"{ds}: expected one {comparator} row per subject")
            subject_mismatch = amica.index.symmetric_difference(comp.index)
            if len(subject_mismatch):
                raise ValueError(f"{ds}/{comparator}: unmatched subjects: {subject_mismatch.tolist()}")
            # Uniqueness is checked above; omit the newer pandas ``validate``
            # keyword so the archived figure environment can render the set.
            paired = amica.join(comp, lsuffix="_a", rsuffix="_c", how="inner")
            req_always = [f"{metric}_{suffix}" for metric in always_required for suffix in ("a", "c")]
            if not np.isfinite(paired[req_always].to_numpy(float)).all():
                raise ValueError(f"{ds}/{comparator}: non-finite Figure 3 MIR/PMI metric")
            req_dip = [f"{metric}_{suffix}" for metric in dip_metrics for suffix in ("a", "c")]
            dip_available = (
                all(col in paired.columns for col in req_dip)
                and bool(np.isfinite(paired[req_dip].to_numpy(float)).all())
            )
            if ds != "ds004505" and not dip_available:
                raise ValueError(f"{ds}/{comparator}: non-finite Figure 3 dipolarity metric")
            mir = (paired["mir_kbits_s_a"] - paired["mir_kbits_s_c"]).to_numpy(float)
            pmi = (paired["remnant_pmi_percent_a"] - paired["remnant_pmi_percent_c"]).to_numpy(float)
            dz = float(np.mean(mir) / np.std(mir, ddof=1))
            if dip_available:
                rv5 = (paired["nd_5_percent_a"] - paired["nd_5_percent_c"]).to_numpy(float)
                rv10 = (paired["nd_10_percent_a"] - paired["nd_10_percent_c"]).to_numpy(float)
                rv5_mean: float | None = float(np.mean(rv5))
                rv5_ci: tuple[float | None, float | None] = bootstrap_ci(rv5, "mean")
                rv10_mean: float | None = float(np.mean(rv10))
                rv10_ci: tuple[float | None, float | None] = bootstrap_ci(rv10, "mean")
            else:
                rv5 = np.array([], dtype=float)
                rv10 = np.array([], dtype=float)
                rv5_mean = None
                rv5_ci = (None, None)
                rv10_mean = None
                rv10_ci = (None, None)
            row = {
                "dataset": ds,
                "comparator": comparator,
                "n": len(mir),
                "has_dipolarity": dip_available,
                "same_sign": int(np.sum(mir > 0)),
                "paired_t_p": float(scipy_stats.ttest_1samp(mir, popmean=0.0).pvalue),
                "wilcoxon_p": float(scipy_stats.wilcoxon(mir, alternative="two-sided").pvalue),
                "mir": mir,
                "mir_mean": float(np.mean(mir)),
                "mir_ci": bootstrap_ci(mir, "mean"),
                "dz": dz,
                "dz_ci": bootstrap_ci(mir, "dz"),
                "pmi": pmi,
                "pmi_mean": float(np.mean(pmi)),
                "pmi_ci": bootstrap_ci(pmi, "mean"),
                "rv5": rv5,
                "rv5_mean": rv5_mean,
                "rv5_ci": rv5_ci,
                "rv10": rv10,
                "rv10_mean": rv10_mean,
                "rv10_ci": rv10_ci,
            }
            rows.append(row)
    if len(rows) != len(DATASET_ORDER) * len(COMPARATOR_ORDER):
        raise ValueError("Figure 3 requires nine dataset-by-comparator contrasts")
    p_values = np.asarray([row["paired_t_p"] for row in rows], dtype=float)
    order = np.argsort(p_values)
    running_max = 0.0
    adjusted = np.empty_like(p_values)
    for rank, index in enumerate(order):
        running_max = max(running_max, (len(p_values) - rank) * p_values[index])
        adjusted[index] = min(running_max, 1.0)
    for row, p_holm in zip(rows, adjusted):
        row["holm_adjusted_p"] = float(p_holm)
    return rows


def add_dataset_bands(
    ax: mpl.axes.Axes,
    contrasts: list[dict],
    *,
    label_mode: str | None,
    label_offset: float = 0.95,
    label_x: float = 0.02,
    label_ha: str = "left",
    label_fontsize: float = 7.5,
    show_dataset_labels: bool = True,
) -> None:
    dataset_ns = {row["dataset"]: row["n"] for row in contrasts}
    for idx, ds in enumerate(DATASET_ORDER):
        group_y = REAL_CONTRAST_Y[idx * len(COMPARATOR_ORDER) : (idx + 1) * len(COMPARATOR_ORDER)]
        if idx % 2 == 0:
            ax.axhspan(group_y[0] - 0.45, group_y[-1] + 0.45, color="#F1F3F5", zorder=-20)
        if show_dataset_labels:
            ax.text(
                label_x,
                group_y[0] - label_offset,
                f"{DATASET_DISPLAY[ds]} ($n={dataset_ns[ds]}$)",
                transform=ax.get_yaxis_transform(),
                ha=label_ha,
                va="center",
                fontsize=label_fontsize,
                fontweight="bold",
                color=INK_SECONDARY if "INK_SECONDARY" in globals() else GREY,
            )
    ax.set_ylim(REAL_CONTRAST_Y[-1] + 0.55, -1.55)
    ax.set_yticks(REAL_CONTRAST_Y)
    if label_mode == "mir_counts":
        labels = [
            f"{COMPARATOR_LABELS[row['comparator']]}  {row['same_sign']}/{row['n']}"
            for row in contrasts
        ]
    elif label_mode == "methods":
        labels = [COMPARATOR_LABELS[row["comparator"]] for row in contrasts]
    elif label_mode is None:
        labels = [""] * len(contrasts)
    else:
        raise ValueError(f"Unknown label_mode={label_mode!r}")
    ax.set_yticklabels(labels)


def _figure3_integrity_stats(df: pd.DataFrame, contrasts: list[dict]) -> dict:
    input_paths = {"ds004505": BENCH_505, "ds004504": BENCH_504, "ds004621": BENCH_621}
    configs: dict[str, dict] = {}
    for ds in DATASET_ORDER:
        d = df[df["dataset"] == ds]
        amica = d[d["method"] == AMICA_BENCHMARK_METHOD]
        configs[ds] = {
            "n_subjects": int(amica["subject"].nunique()),
            "subjects": sorted(amica["subject"].astype(str).tolist()),
            "input_channel_count_range": [int(d["n_channels_input"].min()), int(d["n_channels_input"].max())],
            "analysis_channel_counts": sorted(d["n_channels_ica"].astype(int).unique().tolist()),
            "retained_component_counts": sorted(d["n_components"].astype(int).unique().tolist()),
            "rank_metadata": sorted(d["rank"].astype(int).unique().tolist()),
            "iclabel_complete_rows": int(d["iclabel_brain_percent"].notna().sum()),
            "total_method_rows": int(len(d)),
        }
    reports = []
    for row in contrasts:
        reports.append(
            {
                "dataset": row["dataset"],
                "comparator": row["comparator"],
                "n": int(row["n"]),
                "positive_delta_mir": int(row["same_sign"]),
                "paired_t_p": row["paired_t_p"],
                "holm_adjusted_p_across_nine_mir_contrasts": row["holm_adjusted_p"],
                "wilcoxon_p": row["wilcoxon_p"],
                "delta_mir_mean_kbits_s": row["mir_mean"],
                "delta_mir_bootstrap_95_ci": list(row["mir_ci"]),
                "cohen_dz": row["dz"],
                "cohen_dz_bootstrap_95_ci": list(row["dz_ci"]),
                "delta_remnant_pmi_mean_percentage_points": row["pmi_mean"],
                "delta_remnant_pmi_bootstrap_95_ci": list(row["pmi_ci"]),
                "delta_near_dipolar_rv5_mean_percentage_points": row["rv5_mean"],
                "delta_near_dipolar_rv5_bootstrap_95_ci": list(row["rv5_ci"]),
                "delta_near_dipolar_rv10_mean_percentage_points": row["rv10_mean"],
                "delta_near_dipolar_rv10_bootstrap_95_ci": list(row["rv10_ci"]),
            }
        )
    n_subjects = sum(configs[ds]["n_subjects"] for ds in DATASET_ORDER)
    n_subject_comparator = sum(row["n"] for row in contrasts)
    n_positive = sum(row["same_sign"] for row in contrasts)
    return {
        "input_files": {
            ds: {
                "path": _rel_path(path),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
            for ds, path in input_paths.items()
        },
        "amica_reference_row": AMICA_BENCHMARK_METHOD,
        "comparators": COMPARATOR_ORDER,
        "dataset_configuration": configs,
        "n_subjects": int(n_subjects),
        "n_dataset_by_comparator_contrasts": int(len(contrasts)),
        "n_subject_comparator_contrasts": int(n_subject_comparator),
        "positive_subject_comparator_contrasts": int(n_positive),
        "all_mir_contrasts_positive": bool(n_positive == n_subject_comparator),
        "sign_convention": "amica minus comparator in every panel",
        "endpoint_scope": (
            "Complete MIR was evaluated in-sample on the recordings used to fit "
            "each decomposition, under the prespecified method configurations and "
            "optimisation budgets."
        ),
        "units": {
            "mir": "kbits/s",
            "remnant_pmi": "percentage points (difference of percentages)",
            "near_dipolar_fraction": "percentage points (difference of percentages)",
        },
        "metric_definitions": {
            "complete_mir": (
                "sum marginal input entropies - sum marginal source entropies + "
                "log2|det(W)| in retained PCA-rank space; 100-bin histograms, "
                "+/-5 SD clipping, 20,000 samples, seed 42; converted from "
                "bits/sample to kbits/s with the sampling frequency"
            ),
            "remnant_pmi": (
                "100 * mean off-diagonal source pairwise MI / mean off-diagonal "
                "input pairwise MI; 32-bin two-dimensional histograms on row-wise "
                "z-scored data clipped to +/-5 SD, 20,000 samples, seed 42"
            ),
            "dipolarity": (
                "percentage of fitted component maps with equivalent-dipole residual "
                "variance <=5% or <=10%, using the Frank et al. four-shell sphere"
            ),
        },
        "bootstrap": {
            "resampling_unit": "paired subjects within each dataset-by-comparator contrast",
            "resamples": 10_000,
            "interval": "2.5th and 97.5th percentiles",
            "rng_seed": 0,
        },
        "contrasts": reports,
    }


def make_figure2_reference() -> dict:
    """Build reference-parity and clean known-topography recovery panels."""
    set_style()
    evidence = json.loads(REFERENCE_EVIDENCE.read_text(encoding="utf-8"))
    _require_keys(evidence, ("panel_a", "limitations"), REFERENCE_EVIDENCE)
    if not isinstance(evidence["panel_a"], list) or not evidence["panel_a"]:
        raise ValueError(f"{REFERENCE_EVIDENCE}: 'panel_a' must be a non-empty list")
    for idx_row, row in enumerate(evidence["panel_a"]):
        _require_keys(
            row,
            ("label", "relative_ll_difference_pct", "worst_row_correlation"),
            REFERENCE_EVIDENCE,
        )
    density = pd.read_csv(REFERENCE_DENSITY)
    _require_columns(
        density,
        [f"{k}_{side}" for k in ("alpha", "mu", "beta", "rho") for side in ("fortran", "python")],
        REFERENCE_DENSITY,
    )
    matched = pd.read_csv(FIG2_TOPOGRAPHY_MATCHED)
    _require_columns(
        matched,
        ("data_seed", "planted_source_index", "method", "abs_r"),
        FIG2_TOPOGRAPHY_MATCHED,
    )
    matched["data_seed"] = matched["data_seed"].astype(int)
    seed_order = np.sort(matched["data_seed"].unique())
    if len(seed_order) < 20:
        raise ValueError(
            f"{FIG2_TOPOGRAPHY_MATCHED}: Panel C requires 20 seeds in 'data_seed', found {len(seed_order)}"
        )
    if 101 not in set(int(s) for s in seed_order):
        raise ValueError(
            f"{FIG2_TOPOGRAPHY_MATCHED}: Panel D requires seed 101 in 'data_seed'"
        )
    recovery_summary = pd.read_csv(FIG2_TOPOGRAPHY_SUMMARY)
    selected = pd.read_csv(FIG2_TOPOGRAPHY_SELECTED).sort_values("rank")
    _require_columns(
        selected,
        ("rank", "planted_source_index", "source_label", "source_hemi", "q_best_method"),
        FIG2_TOPOGRAPHY_SELECTED,
    )
    method_configuration = pd.read_csv(FIG2_TOPOGRAPHY_CONFIG)
    _require_columns(
        method_configuration,
        ("method", "display_name", "actual_n_iter", "stopping_reason"),
        FIG2_TOPOGRAPHY_CONFIG,
    )
    topography_manifest = json.loads(
        FIG2_TOPOGRAPHY_MANIFEST.read_text(encoding="utf-8")
    )
    _require_keys(topography_manifest, ("simulation",), FIG2_TOPOGRAPHY_MANIFEST)
    topography_maps = np.load(FIG2_TOPOGRAPHY_MAPS, allow_pickle=False)

    fig = plt.figure(figsize=(7.2, 8.75))
    outer = fig.add_gridspec(
        3,
        1,
        left=0.115,
        right=0.985,
        bottom=0.045,
        top=0.968,
        height_ratios=[1.05, 0.92, 1.15],
        hspace=0.42,
    )
    top = outer[0, 0].subgridspec(1, 2, width_ratios=[1.06, 0.94], wspace=0.30)

    # a: two aligned logarithmic axes expose both objective and matrix agreement.
    a_grid = top[0, 0].subgridspec(1, 2, width_ratios=[1.05, 1.0], wspace=0.40)
    ax_a_ll = fig.add_subplot(a_grid[0, 0])
    ax_a_w = fig.add_subplot(a_grid[0, 1], sharey=ax_a_ll)
    parity = evidence["panel_a"]
    y = np.arange(len(parity))[::-1]
    ll = np.asarray([row["relative_ll_difference_pct"] for row in parity], dtype=float)
    mismatch = 1.0 - np.asarray([row["worst_row_correlation"] for row in parity], dtype=float)

    def _fig2a_label(raw: str) -> str:
        s = dataset_display(raw)
        s = re.sub(r"\bSynthetic\s+6\s+ch(?:annels)?\b", "6 channels, synthetic", s)
        s = re.sub(r"\b6[- ]ch\s+synthetic\b", "6 channels, synthetic", s)
        return s

    labels = [_fig2a_label(row["label"]) for row in parity]
    pos_mm = mismatch[mismatch > 0]
    min_mm = float(pos_mm.min()) if pos_mm.size else 1e-16
    x_lo_w = min(8e-12, max(1e-16, 10.0 ** np.floor(np.log10(min_mm) - 0.5)))
    mismatch_plot = np.maximum(mismatch, x_lo_w * 1.4)
    ax_a_ll.hlines(y, 1e-8, ll, color=LIGHT_GREY, linewidth=1.0)
    ax_a_ll.scatter(ll, y, s=33, c=pubstyle.impl_color("jamica"), edgecolors=INK, linewidths=0.6, zorder=4)
    ax_a_w.hlines(y, x_lo_w, mismatch_plot, color=LIGHT_GREY, linewidth=1.0)
    ax_a_w.scatter(mismatch_plot, y, s=33, c=GREY, edgecolors=INK, linewidths=0.6, zorder=4)
    ax_a_ll.set_xscale("log")
    ax_a_w.set_xscale("log")
    ax_a_ll.set_xlim(8e-8, 2e-1)
    ax_a_w.set_xlim(x_lo_w, 2e-3)
    ax_a_ll.set_yticks(y, labels)
    ax_a_w.tick_params(labelleft=False)
    ax_a_ll.set_xlabel("Relative final LL\ndifference (%)", fontsize=7.8)
    ax_a_w.set_xlabel("Worst-row mismatch\n" + r"$1-r_W^{\min}$", fontsize=7.8)
    finish_axes(ax_a_ll, "x")
    finish_axes(ax_a_w, "x")
    ax_a_ll.set_ylim(-0.45, 3.55)

    # b: aligned density terms with one shared x-label ("Fortran") and one shared y-label ("jamica JAX (CPU)").
    ax_b_frame = fig.add_subplot(top[0, 1], frameon=False)
    ax_b_frame.set_xticks([])
    ax_b_frame.set_yticks([])
    ax_b_frame.set_xlabel("Fortran", labelpad=16)
    ax_b_frame.set_ylabel("jamica JAX (CPU)", labelpad=28)
    b_grid = top[0, 1].subgridspec(2, 2, wspace=0.34, hspace=0.44)
    density_axes = [fig.add_subplot(b_grid[i, j]) for i in range(2) for j in range(2)]
    parameter_specs = [
        ("alpha", r"Weight, $\alpha$"),
        ("mu", r"Location, $\mu$"),
        ("beta", r"Inverse squared scale, $\beta$"),
        ("rho", r"Shape, $\rho$"),
    ]
    density_stats: dict[str, dict[str, float]] = {}
    for idx, (key, title) in enumerate(parameter_specs):
        ax = density_axes[idx]
        x = density[f"{key}_fortran"].to_numpy(float)
        yy = density[f"{key}_python"].to_numpy(float)
        lo = float(min(x.min(), yy.min()))
        hi = float(max(x.max(), yy.max()))
        pad = max((hi - lo) * 0.09, 1e-4)
        corr = float(np.corrcoef(x, yy)[0, 1])
        iqr = float(np.subtract(*np.percentile(x, [75, 25])))
        nrmse = float(np.sqrt(np.mean((yy - x) ** 2)) / iqr)
        medae = float(np.median(np.abs(yy - x)))
        density_stats[key] = {"pearson_r": corr, "nrmse_over_iqr": nrmse, "median_absolute_error": medae}
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=GREY, linestyle="--", linewidth=0.9)
        ax.scatter(x, yy, s=18, color=pubstyle.impl_color("jamica"), alpha=0.78, edgecolors=INK, linewidths=0.35)
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_title(title, fontsize=8.2, pad=4, color=INK)
        finish_axes(ax, None)

    # c: 20-seed spread of 1 - per-seed median matched |r| on a log y-axis (styled like Panel A mismatch).
    ax_c = fig.add_subplot(outer[1, 0])
    method_order = [
        "amica_3000",
        "amica_10000",
        "picard",
        "extended_infomax",
        "fastica",
    ]
    decision20_display = {
        "amica_3000": "jamica, 3,000 iterations",
        "amica_10000": "jamica, 10,000 iterations",
        "picard": "Picard",
        "extended_infomax": "extended Infomax",
        "fastica": "FastICA",
    }
    method_labels = [
        "jamica\n3,000 iterations",
        "jamica\n10,000 iterations",
        "Picard",
        "extended Infomax",
        "FastICA",
    ]
    method_colours = [
        pubstyle.impl_color("jamica"),
        pubstyle.impl_color("jamica"),
        pubstyle.impl_color("picard"),
        pubstyle.impl_color("infomax"),
        pubstyle.impl_color("fastica"),
    ]

    seed_medians_df = (
        matched[matched["method"].isin(method_order)]
        .groupby(["data_seed", "method"], as_index=False)["abs_r"]
        .median()
    )
    seed_piv = seed_medians_df.pivot(index="data_seed", columns="method", values="abs_r")
    missing_methods = [m for m in method_order if m not in seed_piv.columns]
    if missing_methods or seed_piv[method_order].isna().any().any():
        raise ValueError(
            f"{FIG2_TOPOGRAPHY_MATCHED}: incomplete (data_seed, method) grid for Panel C"
        )

    mismatch_piv = np.maximum(1.0 - seed_piv[method_order], 1e-12)
    seed_jitter = np.linspace(-0.15, 0.15, len(seed_order))
    jitter_lookup = {int(s): float(j) for s, j in zip(seed_order, seed_jitter)}

    for seed in seed_order:
        s_int = int(seed)
        values = mismatch_piv.loc[s_int, method_order].to_numpy(float)
        x_values = np.arange(len(method_order), dtype=float) + jitter_lookup[s_int]
        ax_c.plot(x_values, values, color=GREY, linewidth=0.45, alpha=0.14, zorder=1)

    recovery_stats: dict[str, dict[str, float | int | str]] = {}
    config_lookup = method_configuration.set_index("method")
    for index, (method, colour) in enumerate(zip(method_order, method_colours)):
        r_vals = seed_piv.loc[seed_order, method].to_numpy(float)
        m_vals = mismatch_piv.loc[seed_order, method].to_numpy(float)
        x_values = np.asarray([index + jitter_lookup[int(s)] for s in seed_order], dtype=float)
        is_10k = method == "amica_10000"
        ax_c.scatter(
            x_values,
            m_vals,
            s=18,
            facecolors=pubstyle.SURFACE if is_10k else colour,
            edgecolors=colour if is_10k else "white",
            alpha=0.88 if is_10k else 0.72,
            linewidths=0.95 if is_10k else 0.35,
            zorder=3,
        )
        q1_m, med_m, q3_m = np.quantile(m_vals, [0.25, 0.50, 0.75])
        ax_c.vlines(index, q1_m, q3_m, color=INK, linewidth=2.0, zorder=6)
        ax_c.scatter(
            index,
            med_m,
            s=44,
            marker="D",
            facecolors=pubstyle.SURFACE if is_10k else colour,
            edgecolors=colour if is_10k else INK,
            linewidths=1.2 if is_10k else 0.7,
            zorder=7,
        )
        q1_r, med_r, q3_r = np.quantile(r_vals, [0.25, 0.50, 0.75])
        recovery_stats[method] = {
            "display_name": decision20_display[method],
            "n_seeds": int(r_vals.size),
            "median_of_seed_medians_abs_r": float(med_r),
            "q1_of_seed_medians_abs_r": float(q1_r),
            "q3_of_seed_medians_abs_r": float(q3_r),
            "min_of_seed_medians_abs_r": float(r_vals.min()),
            "max_of_seed_medians_abs_r": float(r_vals.max()),
            "median_mismatch_1_minus_r": float(med_m),
            "actual_n_iter": int(config_lookup.loc[method, "actual_n_iter"]),
            "stopping_reason": str(config_lookup.loc[method, "stopping_reason"]),
        }
    all_mm = mismatch_piv[method_order].to_numpy(float)
    ax_c.set_yscale("log")
    ax_c.set_xlim(-0.55, len(method_order) - 0.45)
    ax_c.set_ylim(max(1e-7, float(all_mm.min()) * 0.65), min(1.0, float(all_mm.max()) * 1.65))
    ax_c.set_xticks(np.arange(len(method_order)), method_labels, rotation=0, ha="center", fontsize=pubstyle.ANNOTATION_PT)
    ax_c.set_ylabel("1 \u2212 median matched $|r|$")
    finish_axes(ax_c, "y")

    # d: the same three prespecified minimax sources from seed 101 across all configurations.
    import mne

    d_grid = outer[2, 0].subgridspec(3, 6, wspace=0.10, hspace=0.28)
    d_axes = [[fig.add_subplot(d_grid[row, col]) for col in range(6)] for row in range(3)]
    column_titles = ["Ground\ntruth", "jamica,\n3,000 it.", "jamica,\n10,000 it.", "Picard", "extended\nInfomax", "FastICA"]
    map_keys = [
        "A_true",
        "A_est_aligned_amica_3000",
        "A_est_aligned_amica_10000",
        "A_est_aligned_picard",
        "A_est_aligned_extended_infomax",
        "A_est_aligned_fastica",
    ]
    sensor_positions = np.asarray(topography_maps["sensor_positions"], dtype=float)
    matched_seed101 = matched.loc[matched["data_seed"] == 101]
    matched_lookup = matched_seed101.set_index(["method", "planted_source_index"])
    selected_records: list[dict[str, object]] = []
    for row, selected_row in enumerate(selected.itertuples(index=False)):
        source = int(selected_row.planted_source_index)
        selected_record = {
            "rank": int(selected_row.rank),
            "planted_source_index": source,
            "source_label": str(selected_row.source_label),
            "source_hemi": str(selected_row.source_hemi),
            "q_best_method": float(selected_row.q_best_method),
        }
        selected_records.append(selected_record)
        for col, (title, key) in enumerate(zip(column_titles, map_keys)):
            ax = d_axes[row][col]
            values = np.asarray(topography_maps[key][:, source], dtype=float)
            values = values - values.mean()
            scale = float(np.max(np.abs(values)))
            if not np.isfinite(scale) or scale <= np.finfo(float).eps:
                raise ValueError(f"invalid topography scale for {key}, source {source}")
            values /= scale
            mne.viz.plot_topomap(
                values,
                sensor_positions,
                axes=ax,
                show=False,
                contours=0,
                cmap="RdBu_r",
                vlim=(-1.0, 1.0),
                sensors=False,
                outlines="head",
                extrapolate="head",
                sphere=None,
            )
            if row == 0:
                ax.set_title(title, fontsize=pubstyle.DENSE_PT, fontweight="bold", pad=3)
            if col == 0:
                ax.text(
                    -0.15,
                    0.5,
                    f"Example {row + 1}\nsource {source + 1}",
                    transform=ax.transAxes,
                    ha="right",
                    va="center",
                    fontsize=pubstyle.DENSE_PT,
                    color=INK,
                )
            else:
                method = method_order[col - 1]
                correlation = float(matched_lookup.loc[(method, source), "abs_r"])
                mm_val = max(0.0, 1.0 - correlation)
                if mm_val <= 0.0:
                    mm_tex = r"$1-|r|=0$"
                else:
                    mant_s, exp_s = f"{mm_val:.1e}".split("e")
                    mm_tex = rf"$1{{-}}|r|={mant_s}{{\times}}10^{{{int(exp_s)}}}$"
                ax.text(
                    0.5,
                    -0.03,
                    mm_tex,
                    transform=ax.transAxes,
                    ha="center",
                    va="top",
                    fontsize=pubstyle.DENSE_PT,
                    color=INK,
                )

    pubstyle.add_panel_letters(
        fig,
        [
            [
                ("A", "Fortran reference parity", [ax_a_ll, ax_a_w]),
                ("B", "Density-parameter agreement", [*density_axes, ax_b_frame]),
            ],
            [
                ("C", "Known-topography recovery", [ax_c]),
            ],
            [
                ("D", "Example maps (seed 101)", [ax for r in d_axes for ax in r]),
            ],
        ],
    )
    save_figure(fig, "fig2_reference_agreement", png_dpi=600)
    return {
        "inputs": {
            "evidence": str(REFERENCE_EVIDENCE.resolve()),
            "density": str(REFERENCE_DENSITY.resolve()),
            "topography_manifest": str(FIG2_TOPOGRAPHY_MANIFEST.resolve()),
            "topography_matches": str(FIG2_TOPOGRAPHY_MATCHED.resolve()),
            "topography_maps": str(FIG2_TOPOGRAPHY_MAPS.resolve()),
        },
        "panel_a": parity,
        "density_parameter_agreement": density_stats,
        "known_topography_recovery": recovery_stats,
        "selected_common_difficult_sources": selected_records,
        "topography_simulation": topography_manifest["simulation"],
        "topography_recovery_summary": recovery_summary.to_dict(orient="records"),
        "limitations": evidence["limitations"],
    }


def _summary_errorbar(ax, x: float, ci: tuple[float, float], y: float, color: str, marker: str, *, size: float = 5.8) -> None:
    ax.errorbar(
        x,
        y,
        xerr=[[x - ci[0]], [ci[1] - x]],
        fmt=marker,
        markersize=size,
        markerfacecolor=color,
        markeredgecolor="black",
        markeredgewidth=0.65,
        ecolor="black",
        elinewidth=1.1,
        capsize=0,
        zorder=8,
    )


SYNTHETIC_CONDITIONS = ["clean", "noise", "noise_eog"]
SYNTHETIC_METHODS = ["amica 3k", "amica 10k", "Picard", "Infomax", "FastICA"]
SYNTHETIC_METHOD_STYLE = {
    "amica 3k": (pubstyle.impl_color("jamica"), "o", "-"),
    "amica 10k": (pubstyle.impl_color("jamica"), "s", "--"),
    "Picard": (pubstyle.impl_color("picard"), "^", "-"),
    "Infomax": (pubstyle.impl_color("infomax"), "D", "-"),
    "FastICA": (pubstyle.impl_color("fastica"), "P", "-"),
}


def _load_single_model_synthetic() -> pd.DataFrame:
    rows: list[dict] = []
    method_names = {
        "jax_gpu": "amica 3k",
        "picard": "Picard",
        "infomax": "Infomax",
        "fastica": "FastICA",
    }
    for (regime, budget), root in SINGLE_MODEL_SYNTHETIC_ROOTS.items():
        for path in sorted(root.glob("synth_*.json")):
            with path.open(encoding="utf-8") as handle:
                record = json.load(handle)
            metadata = record["_synthetic"]
            condition = str(metadata["condition_id"])
            method_tag = str(metadata["method_tag"])
            if condition not in SYNTHETIC_CONDITIONS:
                continue
            if budget == "10,000" and method_tag != "jax_gpu":
                continue
            if budget == "3,000" and method_tag not in method_names:
                continue
            method = "amica 10k" if budget == "10,000" else method_names[method_tag]
            method_record = record[method_tag]
            truth = method_record["ground_truth"]
            rows.append(
                {
                    "regime": regime,
                    "condition": condition,
                    "method": method,
                    "seed": int(metadata["seed"]),
                    "iteration_budget": int(method_record["max_iter"]),
                    "r_topo_median": float(truth["r_topo_median"]),
                    "r_source_median": float(truth["r_source_median"]),
                    "amari_index": float(truth["amari_index"]),
                    "source_file": _rel_path(path),
                    "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
            )
    data = pd.DataFrame(rows)
    expected = pd.MultiIndex.from_product(
        [
            ["Homogeneous Laplacian", "Heterogeneous mixture"],
            SYNTHETIC_CONDITIONS,
            SYNTHETIC_METHODS,
        ],
        names=["regime", "condition", "method"],
    )
    counts = data.groupby(["regime", "condition", "method"]).size().reindex(expected)
    if counts.isna().any() or not (counts == 10).all():
        raise ValueError(f"Incomplete single-model synthetic archive:\n{counts}")
    data.to_csv(FIG3_SYNTHETIC_AUDIT, index=False, float_format="%.17g")
    return data


def _plot_synthetic_conditions(
    ax: mpl.axes.Axes,
    data: pd.DataFrame,
    metric: str,
    *,
    show_ylabel: bool,
) -> None:
    labels = ["clean", "noise", "noise +\nEOG"]
    offsets = np.linspace(-0.22, 0.22, len(SYNTHETIC_METHODS))
    for method, offset in zip(SYNTHETIC_METHODS, offsets):
        color, marker, linestyle = SYNTHETIC_METHOD_STYLE[method]
        medians = []
        for x, condition in enumerate(SYNTHETIC_CONDITIONS):
            values = data[(data.method == method) & (data.condition == condition)][metric].to_numpy(float)
            q1, median, q3 = np.quantile(values, [0.25, 0.5, 0.75])
            rng = np.random.default_rng(3100 + x + SYNTHETIC_METHODS.index(method) * 11)
            ax.scatter(
                x + offset + rng.normal(0, 0.012, len(values)),
                values,
                s=5.5,
                color=color,
                alpha=0.18,
                linewidths=0,
                rasterized=True,
            )
            ax.errorbar(
                x + offset,
                median,
                yerr=[[median - q1], [q3 - median]],
                fmt=marker,
                color=color,
                markeredgecolor=INK,
                markeredgewidth=0.35,
                markersize=3.8,
                elinewidth=0.9,
                capsize=0,
                zorder=5,
            )
            medians.append(median)
        ax.plot(np.arange(3) + offset, medians, color=color, linestyle=linestyle, linewidth=1.0, alpha=0.88)
    ax.set_xticks(range(3), labels)
    ax.set_xlim(-0.48, 2.48)
    ax.set_ylim(0.10 if metric == "r_source_median" else 0.28, 1.015)
    if not show_ylabel:
        ax.tick_params(labelleft=False)
    finish_axes(ax, "y")


def make_figure3_combined_archive() -> dict:
    set_style()
    benchmark_df = load_real_benchmarks()
    contrasts = real_contrasts(benchmark_df)
    integrity = _figure3_integrity_stats(benchmark_df, contrasts)
    synthetic = _load_single_model_synthetic()
    seed = pd.read_csv(SEED_ROBUSTNESS_CSV)
    median_seed_sd = float(seed.mir_sd.median())

    fig = plt.figure(figsize=(7.2, 7.20))
    gs = fig.add_gridspec(
        2,
        14,
        left=0.075,
        right=0.988,
        bottom=0.075,
        top=0.82,
        wspace=1.75,
        hspace=0.68,
        height_ratios=[0.96, 1.04],
    )
    outer_a = fig.add_subplot(gs[0, 0:7])
    outer_b = fig.add_subplot(gs[0, 7:14])
    ax_c = fig.add_subplot(gs[1, 0:6])
    ax_d = fig.add_subplot(gs[1, 6:10])
    ax_e = fig.add_subplot(gs[1, 10:14])
    fig.suptitle("Single-model source separation in simulations and real EEG", fontsize=10.5, fontweight="bold", y=0.985)
    fig.text(0.075, 0.93, "KNOWN-SOURCE SIMULATIONS", fontsize=7.5, color=GREY, fontweight="bold")
    fig.text(0.075, 0.475, "REAL EEG: PRIMARY ENDPOINT AND DESCRIPTIVE QUALIFICATIONS", fontsize=7.5, color=GREY, fontweight="bold")
    fig.text(
        0.988,
        0.446,
        rf"{integrity['n_subject_comparator_contrasts']}/{integrity['n_subject_comparator_contrasts']} positive MIR contrasts; "
        rf"five-seed median SD {median_seed_sd:.4f} kbits/s",
        ha="right",
        fontsize=pubstyle.DENSE_PT,
        color=GREY,
    )

    outer_a.axis("off")
    panel_title(outer_a, "A", "Topographic recovery", y=1.04)
    for index, regime in enumerate(["Homogeneous Laplacian", "Heterogeneous mixture"]):
        inset = outer_a.inset_axes([0.02 + 0.50 * index, 0.03, 0.46, 0.84])
        _plot_synthetic_conditions(
            inset,
            synthetic[synthetic.regime == regime],
            "r_topo_median",
            show_ylabel=index == 0,
        )
        inset.set_title(regime, fontsize=pubstyle.DENSE_PT, fontweight="bold", pad=4)
        if index == 0:
            inset.set_ylabel("Matched topography $|r|$", fontsize=pubstyle.DENSE_PT)

    outer_b.axis("off")
    panel_title(outer_b, "B", "Source-time-course recovery", y=1.04)
    ax_b = outer_b.inset_axes([0.0, 0.42, 1.0, 0.53])
    _plot_synthetic_conditions(
        ax_b,
        synthetic[synthetic.regime == "Heterogeneous mixture"],
        "r_source_median",
        show_ylabel=True,
    )
    ax_b.set_ylabel("Matched source time-course $|r|$", fontsize=pubstyle.DENSE_PT)
    ax_b.text(0.02, 0.97, "heterogeneous source-density mixture", transform=ax_b.transAxes, va="top", fontsize=pubstyle.DENSE_PT, color=GREY)
    inset = outer_b.inset_axes([0.26, 0.02, 0.72, 0.22])
    inset.set_facecolor("white")
    paired = synthetic[synthetic.method.isin(["amica 3k", "amica 10k"])].pivot_table(
        index=["regime", "condition", "seed"],
        columns="method",
        values="r_topo_median",
    )
    paired["delta"] = paired["amica 10k"] - paired["amica 3k"]
    regime_specs = [
        ("Homogeneous Laplacian", GREY, "o", -0.12, "homog."),
        ("Heterogeneous mixture", INK, "s", 0.12, "heterog."),
    ]
    for regime, color, marker, offset, label in regime_specs:
        for y, condition in enumerate(SYNTHETIC_CONDITIONS):
            values = paired.loc[(regime, condition), "delta"].to_numpy(float)
            q1, median, q3 = np.quantile(values, [0.25, 0.5, 0.75])
            inset.plot([q1, q3], [y + offset, y + offset], color=color, linewidth=1.15)
            inset.plot(
                median,
                y + offset,
                marker,
                color=color,
                markeredgecolor=INK,
                markeredgewidth=0.35,
                markersize=3.4,
                label=label if y == 0 else None,
            )
    inset.axvline(0, color=INK, linewidth=0.6)
    inset.set_yticks([])
    inset.set_ylim(2.45, -0.75)
    for y, label in enumerate(["clean", "noise", "+EOG"]):
        inset.text(
            0.02,
            y,
            label,
            transform=inset.get_yaxis_transform(),
            ha="left",
            va="center",
            fontsize=pubstyle.DENSE_PT,
            color=INK,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.84, "pad": 0.25},
        )
    inset.text(
        0.02,
        0.98,
        r"10k $-$ 3k topography gain",
        transform=inset.transAxes,
        ha="left",
        va="top",
        fontsize=pubstyle.DENSE_PT,
        fontweight="bold",
    )
    inset.tick_params(axis="x", labelsize=pubstyle.DENSE_PT)
    inset.legend(
        loc="upper right",
        frameon=False,
        fontsize=pubstyle.DENSE_PT,
        ncol=2,
        handletextpad=0.25,
        columnspacing=0.55,
        borderaxespad=0.1,
    )
    finish_axes(inset, "x")

    panel_title(ax_c, "C", "Participant-level MIR advantage", y=1.04)
    for y, row in zip(REAL_CONTRAST_Y, contrasts):
        color = COMPARATOR_COLORS[row["comparator"]]
        marker = COMPARATOR_MARKERS[row["comparator"]]
        rng = np.random.default_rng(500 + int(round(10 * y)))
        ax_c.scatter(row["mir"], y + rng.normal(0, 0.075, size=row["n"]), s=7, color=color, alpha=0.34, linewidths=0, rasterized=True)
        _summary_errorbar(ax_c, row["mir_mean"], row["mir_ci"], y, color, marker, size=5.4)
    ax_c.axvline(0, color=INK, linewidth=0.8)
    ax_c.set_xlabel(r"$\Delta$MIR = amica $-$ comparator (kbits/s)")
    add_dataset_bands(ax_c, contrasts, label_mode="methods")
    mir_max = max(max(np.max(row["mir"]), row["mir_ci"][1]) for row in contrasts)
    ax_c.set_xlim(-0.08, mir_max + 0.08)
    finish_axes(ax_c)

    panel_title(ax_d, "D", "Residual pairwise MI", y=1.04)
    for y, row in zip(REAL_CONTRAST_Y, contrasts):
        color = COMPARATOR_COLORS[row["comparator"]]
        marker = COMPARATOR_MARKERS[row["comparator"]]
        rng = np.random.default_rng(700 + int(round(10 * y)))
        ax_d.scatter(row["pmi"], y + rng.normal(0, 0.075, size=row["n"]), s=6, color=color, alpha=0.26, linewidths=0, rasterized=True)
        _summary_errorbar(ax_d, row["pmi_mean"], row["pmi_ci"], y, color, marker, size=4.8)
    ax_d.axvline(0, color=INK, linewidth=0.8)
    ax_d.set_xlabel("$\\Delta$ remnant PMI\n(percentage points)")
    ax_d.text(0.97, 0.025, "negative favours amica", transform=ax_d.transAxes, ha="right", fontsize=pubstyle.DENSE_PT, color=GREY)
    add_dataset_bands(ax_d, contrasts, label_mode=None)
    finish_axes(ax_d)

    panel_title(ax_e, "E", "Dipolarity", y=1.04)
    for y, row in zip(REAL_CONTRAST_Y, contrasts):
        color = COMPARATOR_COLORS[row["comparator"]]
        rng = np.random.default_rng(900 + int(round(10 * y)))
        jit = rng.normal(0, 0.045, size=row["n"])
        ax_e.scatter(row["rv5"], y - 0.12 + jit, s=5.5, color=color, alpha=0.22, marker="o", linewidths=0, rasterized=True)
        ax_e.scatter(row["rv10"], y + 0.12 + jit, s=5.5, color=color, alpha=0.22, marker="D", linewidths=0, rasterized=True)
        _summary_errorbar(ax_e, row["rv5_mean"], row["rv5_ci"], y - 0.12, color, "o", size=4.2)
        _summary_errorbar(ax_e, row["rv10_mean"], row["rv10_ci"], y + 0.12, color, "D", size=4.0)
    ax_e.axvline(0, color=INK, linewidth=0.8)
    ax_e.set_xlabel("$\\Delta$ near-dipolar fraction\n(percentage points)")
    ax_e.text(0.97, 0.025, "positive = more near-dipolar maps", transform=ax_e.transAxes, ha="right", fontsize=pubstyle.DENSE_PT, color=GREY)
    add_dataset_bands(ax_e, contrasts, label_mode=None)
    finish_axes(ax_e)
    ax_e.legend(
        handles=[
            Line2D([0], [0], marker="o", color="none", markerfacecolor=INK, label="RV <5%", markersize=4.2),
            Line2D([0], [0], marker="D", color="none", markerfacecolor=INK, label="RV <10%", markersize=4.0),
        ],
        loc="lower right",
        bbox_to_anchor=(1.0, 1.06),
        frameon=False,
        ncol=2,
        fontsize=pubstyle.DENSE_PT,
        handletextpad=0.3,
        columnspacing=0.6,
    )

    method_handles = [
        Line2D([0], [0], color=SYNTHETIC_METHOD_STYLE[m][0], marker=SYNTHETIC_METHOD_STYLE[m][1], linestyle=SYNTHETIC_METHOD_STYLE[m][2], linewidth=1.25, markersize=3.8, label=m.replace("3k", "3,000").replace("10k", "10,000"))
        for m in SYNTHETIC_METHODS
    ]
    fig.legend(handles=method_handles, loc="upper center", bbox_to_anchor=(0.57, 0.89), ncol=5, frameon=False, fontsize=pubstyle.DENSE_PT, columnspacing=0.9, handlelength=1.8)

    save_figure(fig, "fig3_single_model_source_separation", png_dpi=600)
    integrity["synthetic"] = {
        "audit_csv": str(FIG3_SYNTHETIC_AUDIT.resolve()),
        "n_runs_displayed": int(len(synthetic)),
        "regimes": sorted(synthetic.regime.unique().tolist()),
        "conditions": SYNTHETIC_CONDITIONS,
        "methods": SYNTHETIC_METHODS,
    }
    integrity["seed_robustness"] = {
        "source": str(SEED_ROBUSTNESS_CSV.resolve()),
        "median_mir_sd_kbits_s": median_seed_sd,
    }
    return integrity


def make_figure3() -> dict:
    """Build the real-EEG benchmark figure used by the current manuscript."""
    set_style()
    benchmark_df = load_real_benchmarks()
    contrasts = real_contrasts(benchmark_df)
    integrity = _figure3_integrity_stats(benchmark_df, contrasts)

    fig, axes = plt.subplots(1, 4, figsize=(7.55, 3.55), sharey=False)
    fig.subplots_adjust(
        left=0.115,
        right=0.99,
        bottom=0.19,
        top=0.87,
        wspace=0.38,
    )

    # A: subject-level MIR contrasts.
    ax = axes[0]
    for y, row in zip(REAL_CONTRAST_Y, contrasts):
        color = COMPARATOR_COLORS[row["comparator"]]
        marker = COMPARATOR_MARKERS[row["comparator"]]
        rng = np.random.default_rng(500 + int(round(10 * y)))
        ax.scatter(
            row["mir"],
            y + rng.normal(0, 0.075, size=row["n"]),
            s=8,
            color=color,
            alpha=0.38,
            linewidths=0,
            rasterized=True,
            zorder=3,
        )
        _summary_errorbar(
            ax, row["mir_mean"], row["mir_ci"], y, color, marker, size=6.2
        )
    ax.axvline(0, color=INK, linewidth=0.8)
    ax.set_xlabel(
        r"$\Delta$MIR (kbits/s)" "\n" r"jamica JAX (GPU) $-$ comparator",
        fontsize=7.8,
    )
    add_dataset_bands(
        ax,
        contrasts,
        label_mode="methods",
        label_offset=0.72,
        label_x=0.08,
        label_ha="left",
        label_fontsize=pubstyle.DENSE_PT,
        show_dataset_labels=True,
    )
    mir_max = max(max(np.max(row["mir"]), row["mir_ci"][1]) for row in contrasts)
    ax.set_xlim(-0.08, mir_max + 0.08)
    finish_axes(ax)

    # B: standardised paired effects.
    ax = axes[1]
    for y, row in zip(REAL_CONTRAST_Y, contrasts):
        color = COMPARATOR_COLORS[row["comparator"]]
        marker = COMPARATOR_MARKERS[row["comparator"]]
        _summary_errorbar(ax, row["dz"], row["dz_ci"], y, color, marker, size=5.8)
    ax.axvline(0, color=INK, linewidth=0.8)
    ax.set_xlabel(r"Cohen's $d_z$" "\n(95% CI)", fontsize=7.8)
    add_dataset_bands(
        ax,
        contrasts,
        label_mode=None,
        show_dataset_labels=False,
    )
    finish_axes(ax)

    # C: remnant pairwise MI.
    ax = axes[2]
    for y, row in zip(REAL_CONTRAST_Y, contrasts):
        color = COMPARATOR_COLORS[row["comparator"]]
        marker = COMPARATOR_MARKERS[row["comparator"]]
        rng = np.random.default_rng(700 + int(round(10 * y)))
        ax.scatter(
            row["pmi"],
            y + rng.normal(0, 0.075, size=row["n"]),
            s=8,
            color=color,
            alpha=0.30,
            linewidths=0,
            rasterized=True,
            zorder=3,
        )
        _summary_errorbar(
            ax, row["pmi_mean"], row["pmi_ci"], y, color, marker, size=5.8
        )
    ax.axvline(0, color=INK, linewidth=0.8)
    ax.set_xlabel(
        "$\\Delta$ remnant PMI\n(percentage points)",
        fontsize=7.8,
    )
    add_dataset_bands(
        ax,
        contrasts,
        label_mode=None,
        show_dataset_labels=False,
    )
    finish_axes(ax)

    # D: paired differences in near-dipolar fractions (plots every dataset with finite
    # dipolarity; if Table tennis dipolarity is unavailable it stays blank with no text).
    ax = axes[3]
    for y, row in zip(REAL_CONTRAST_Y, contrasts):
        if not row.get("has_dipolarity", False):
            continue
        color = COMPARATOR_COLORS[row["comparator"]]
        rng = np.random.default_rng(900 + int(round(10 * y)))
        jitter = rng.normal(0, 0.045, size=row["n"])
        ax.scatter(
            row["rv5"],
            y - 0.12 + jitter,
            s=6.5,
            color=color,
            alpha=0.24,
            marker="o",
            linewidths=0,
            rasterized=True,
        )
        ax.scatter(
            row["rv10"],
            y + 0.12 + jitter,
            s=6.5,
            color=color,
            alpha=0.24,
            marker="D",
            linewidths=0,
            rasterized=True,
        )
        _summary_errorbar(
            ax, row["rv5_mean"], row["rv5_ci"], y - 0.12, color, "o", size=4.9
        )
        _summary_errorbar(
            ax, row["rv10_mean"], row["rv10_ci"], y + 0.12, color, "D", size=4.7
        )
    ax.axvline(0, color=INK, linewidth=0.8)
    ax.set_xlabel(
        "$\\Delta$ near-dipolar fraction\n(percentage points)",
        fontsize=7.8,
    )
    ax.legend(
        handles=[
            Line2D([0], [0], marker="o", color="none", markerfacecolor=INK, markeredgecolor=INK, markersize=4.6, label="RV \u22645%"),
            Line2D([0], [0], marker="D", color="none", markerfacecolor=INK, markeredgecolor=INK, markersize=4.2, label="RV \u226410%"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.30),
        ncol=2,
        frameon=False,
        fontsize=pubstyle.DENSE_PT,
        handletextpad=0.3,
        columnspacing=1.0,
    )
    add_dataset_bands(
        ax,
        contrasts,
        label_mode=None,
        show_dataset_labels=False,
    )
    finish_axes(ax)

    pubstyle.add_panel_letters(
        fig,
        [[
            ("A", "MIR advantage", axes[0]),
            ("B", "Standardized effect", axes[1]),
            ("C", "Pairwise dependence", axes[2]),
            ("D", "Dipolarity", axes[3]),
        ]],
    )
    save_figure(fig, "fig3_realeeg_benchmark", png_dpi=600)
    return integrity


# ---------------------------------------------------------------------------
# Figure 4: runtime feasibility and memory control
# ---------------------------------------------------------------------------
def load_memory_rows() -> pd.DataFrame:
    """Load the one-subject memory fixture from per-implementation JSONs.

    The compact CSV is retained as a cross-check, but the plotted values come
    from the archived JSON records so fixture metadata and unrounded values are
    verified together.
    """
    rows = []
    for path in sorted(MEMORY_JSON_ROOT.glob("*/*/*.json")):
        with path.open(encoding="utf-8") as fh:
            record = json.load(fh)
        device = "gpu" if record.get("device") in {"gpu", "cuda"} else "cpu"
        rows.append(
            {
                "implementation": record["implementation"],
                "device": device,
                "n_components": int(record["n_components"]),
                "n_samples": int(record["n_samples"]),
                "max_iter": int(record["max_iter"]),
                "n_iter": int(record["n_iter"]),
                "peak_rss_gib": float(record["peak_rss_gb"]),
                "baseline_rss_gib": float(record.get("baseline_rss_gb", np.nan)),
                "delta_rss_gib": float(record.get("delta_rss_gb", np.nan)),
                "peak_vram_gib": float(record["peak_vram_gb"])
                if record.get("peak_vram_gb") is not None
                else np.nan,
                "source_path": path,
            }
        )
    memory = pd.DataFrame(rows)

    table = pd.read_csv(MEMORY_CSV)
    table["device"] = table["device"].replace({"cuda": "gpu"})
    for row in memory.itertuples(index=False):
        match = table[
            (table.implementation == row.implementation)
            & (table.device == row.device)
        ]
        if len(match) != 1:
            raise ValueError(
                f"Memory table does not uniquely match {row.implementation}/{row.device}"
            )
        tab = match.iloc[0]
        if not np.isclose(row.peak_rss_gib, float(tab.peak_rss_gb), atol=0.011):
            raise ValueError(f"Peak RSS mismatch for {row.implementation}/{row.device}")
        if np.isfinite(row.peak_vram_gib) and not np.isclose(
            row.peak_vram_gib, float(tab.peak_vram_gb), atol=0.011
        ):
            raise ValueError(f"Peak VRAM mismatch for {row.implementation}/{row.device}")
    return memory


def load_valid_timing_rows(bench: pd.DataFrame) -> pd.DataFrame:
    """Return strictly paired timing-valid real-EEG fit times for Figure 4A.

    Timing policy (same quantity = fit time on all 6 rows, 5 paired ds004505
    recordings ``sub-01, sub-02, sub-04, sub-09, sub-19``):
      * ``jamica JAX (GPU, mixed)`` from ``BENCH_505_MIXED`` (H100 ``amica.fit_time_s`` -> ``fit_runtime_s``)
      * ``jamica JAX (GPU, float64)`` from ``BENCH_505`` (H100 ``amica.fit_time_s`` -> ``fit_runtime_s``)
      * ``Infomax``, ``FastICA``, ``Picard``, and ``AMICA-Python (JAX-CPU)``
        EXCLUSIVELY from ``BENCH_505_TIMED`` (``realeeg_cpu_timed/aggregated/benchmark_timing_results.csv``,
        64-core EPYC 9655 ``fit_runtime_s``, ``timing_valid == True``).

    Fails closed if any required CSV, column, method, or paired subject is missing.
    """
    required_cols = ("subject", "method", "fit_runtime_s")

    def _load_valid(df: pd.DataFrame, source_path: Path) -> pd.DataFrame:
        _require_columns(df, required_cols, source_path)
        out = df.copy()
        if "timing_valid" in out.columns:
            mask = out["timing_valid"].isna() | out["timing_valid"].map(
                lambda v: str(v).strip().lower() not in {"false", "0", "no"}
            )
            out = out.loc[mask].copy()
        out["fit_runtime_s"] = pd.to_numeric(out["fit_runtime_s"], errors="coerce")
        out = out.dropna(subset=["fit_runtime_s"]).copy()
        return out

    if not BENCH_505_MIXED.is_file():
        raise FileNotFoundError(f"Missing required mixed-precision GPU CSV for Figure 4A: {BENCH_505_MIXED}")
    if not BENCH_505_TIMED.is_file():
        raise FileNotFoundError(f"Missing required CPU timed CSV for Figure 4A: {BENCH_505_TIMED}")

    f64_df = _load_valid(bench, BENCH_505)
    mix_df = _load_valid(pd.read_csv(BENCH_505_MIXED), BENCH_505_MIXED)
    cpu_df = _load_valid(pd.read_csv(BENCH_505_TIMED), BENCH_505_TIMED)

    target_set = set(FIG4A_PAIRED_SUBJECTS)

    def _slice_paired(df: pd.DataFrame, src_method: str, out_method: str, src_path: Path) -> pd.DataFrame:
        sub = df[(df["method"] == src_method) & (df["subject"].isin(target_set))].copy()
        present = set(sub["subject"].astype(str))
        missing_subs = [s for s in FIG4A_PAIRED_SUBJECTS if s not in present]
        if missing_subs:
            raise ValueError(
                f"{src_path}: missing paired Figure 4A subject(s) {missing_subs} for method {src_method!r}"
            )
        sub = sub.drop_duplicates(subset=["subject"], keep="first").copy()
        sub["method"] = out_method
        return sub

    parts = [
        _slice_paired(mix_df, "AMICA-Python (JAX-GPU)", "AMICA-Python (JAX-GPU, mixed)", BENCH_505_MIXED),
        _slice_paired(f64_df, "AMICA-Python (JAX-GPU)", "AMICA-Python (JAX-GPU)", BENCH_505),
        _slice_paired(cpu_df, "Infomax", "Infomax", BENCH_505_TIMED),
        _slice_paired(cpu_df, "FastICA", "FastICA", BENCH_505_TIMED),
        _slice_paired(cpu_df, "Picard", "Picard", BENCH_505_TIMED),
        _slice_paired(cpu_df, "AMICA-Python (JAX-CPU)", "AMICA-Python (JAX-CPU)", BENCH_505_TIMED),
    ]
    return pd.concat(parts, ignore_index=True)


def _matched_unmixing_summary(reference: np.ndarray, candidate: np.ndarray) -> tuple[float, float]:
    """Median and minimum unsigned row correlation after Hungarian matching."""
    reference = np.asarray(reference, dtype=float)
    candidate = np.asarray(candidate, dtype=float)
    reference = reference / np.linalg.norm(reference, axis=1, keepdims=True)
    candidate = candidate / np.linalg.norm(candidate, axis=1, keepdims=True)
    correlation = np.abs(reference @ candidate.T)
    row, col = linear_sum_assignment(-correlation)
    matched = correlation[row, col]
    return float(np.median(matched)), float(np.min(matched))


def load_fixed_workload_runtime_audit(*, write_output: bool = True) -> pd.DataFrame:
    """Load the archived ds004505 sub-01, 100-iteration timing audit.

    The Python rows time the model ``fit`` call after loading the shared
    PCA-projected array. The Fortran row times the external executable after
    its input files have been written. The records are therefore a controlled
    fixed-workload audit with an explicitly different Fortran timing boundary,
    not repeated process-level benchmark estimates.
    """
    cpu_root = FIXED_WORKLOAD_CPU_ROOT
    paths = {
        "amica_python_jax_chunked": RUNTIME_GPU_ROOTS[100]
        / "amica_python_jax_chunked_sub-01_seed0_result.json",
        "amica_python_jax": cpu_root / "amica_python_jax_sub-01_seed0_result.json",
        "scott_huberty_torch": cpu_root / "scott_huberty_torch_sub-01_seed0_result.json",
        "pyamica_torch": cpu_root / "pyamica_torch_sub-01_seed0_result.json",
        "pamica_torch": cpu_root / "pamica_torch_sub-01_seed0_result.json",
        "fortran_amica17": cpu_root / "fortran_amica17_sub-01_seed0_result.json",
    }
    # pAMICA was benchmarked after this audit's archive was written, so its
    # record is absent from older result trees. Tolerate the miss rather than
    # failing the whole figure run: every other implementation predates it and
    # is required, so only paths that postdate the archive may be skipped.
    _OPTIONAL = {"pamica_torch"}
    missing = [impl for impl, p in paths.items() if not p.exists()]
    if any(impl not in _OPTIONAL for impl in missing):
        raise FileNotFoundError(
            "fixed-workload audit is missing required records: "
            + ", ".join(impl for impl in missing if impl not in _OPTIONAL)
        )
    for impl in missing:
        print(f"  fixed-workload audit: {impl} absent, omitted from the comparison")
        paths.pop(impl)
    records = {impl: json.loads(path.read_text(encoding="utf-8")) for impl, path in paths.items()}
    reference = records["amica_python_jax"]
    rows = []
    for impl, record in records.items():
        label, axis_label = resolve_comparator_label(impl, record)
        if int(record["n_components"]) != 64 or int(record["n_samples"]) != 785328:
            raise ValueError(f"Fixed-workload metadata mismatch for {label}")
        if int(record["n_iter"]) != 100 or int(record["max_iter"]) != 100:
            raise ValueError(f"Fixed-workload iteration mismatch for {label}")
        median_r, minimum_r = _matched_unmixing_summary(reference["W"], record["W"])
        rows.append(
            {
                "display": label,
                "axis_label": axis_label,
                "implementation": record["implementation"],
                "device": "gpu" if record.get("device") in {"gpu", "cuda"} else "cpu",
                "n_components": int(record["n_components"]),
                "n_samples": int(record["n_samples"]),
                "n_iter": int(record["n_iter"]),
                "fit_time_s": float(record["fit_time_s"]),
                "ll_final": float(record["ll_final"]),
                "abs_ll_difference_vs_amica_jax_cpu": abs(
                    float(record["ll_final"]) - float(reference["ll_final"])
                ),
                "median_matched_row_correlation_vs_amica_jax_cpu": median_r,
                "minimum_matched_row_correlation_vs_amica_jax_cpu": minimum_r,
                "timing_boundary": (
                    "external executable; input serialisation excluded; initialisation and output writing included"
                    if record["implementation"] == "fortran_amica17"
                    else "model.fit after shared PCA-array loading; first-use compilation included"
                ),
                "n_process_repetitions": 1,
                "source_path": paths[impl],
            }
        )
    audit = pd.DataFrame(rows)
    if write_output:
        exported = audit.drop(columns=["source_path"])
        exported.to_csv(FIG4_RUNTIME_AUDIT, index=False)
    return audit


def load_paired_chunking_memory() -> pd.DataFrame:
    """Load paired full/chunked CPU RSS for ds004505 sub-01--sub-06."""
    # The re-measured campaign is the one the manuscript reports. Falling back to
    # the archived trees would silently redraw the panel with numbers the text no
    # longer states, so a missing campaign is an error rather than a fallback.
    roots = sorted(MEMORY_RECHECK_ROOT.glob("sub-*"))
    if not roots:
        raise FileNotFoundError(
            f"No re-measured paired memory under {MEMORY_RECHECK_ROOT}. "
            "Run benchmark/cc_benchmark/submit_mem_recheck.sh (six subjects, "
            "~10 min each) and sync its results before regenerating Figure 4."
        )
    rows = []
    for root in roots:
        # Archived trees were named ds004505_sub-01_mem; the re-check writes sub-01.
        subject = root.name if root.name.startswith("sub-") else root.name.split("_")[1]
        records = {}
        for path in root.glob("*_result.json"):
            record = json.loads(path.read_text(encoding="utf-8"))
            records[record.get("implementation")] = (record, path)
        required = {"amica_python_jax", "amica_python_jax_chunked"}
        if not required.issubset(records):
            raise ValueError(f"Missing paired full/chunked records for {subject}")
        full, full_path = records["amica_python_jax"]
        chunked, chunked_path = records["amica_python_jax_chunked"]
        for key in ("n_components", "n_samples", "n_iter", "max_iter"):
            if full[key] != chunked[key]:
                raise ValueError(f"Paired memory metadata mismatch for {subject}: {key}")
        if int(full["n_components"]) != 64:
            raise ValueError("Paired chunking audit must use 64 retained components")
        full_peak = float(full["peak_rss_gb"])
        chunked_peak = float(chunked["peak_rss_gb"])
        rows.append(
            {
                "subject": subject,
                "n_samples": int(full["n_samples"]),
                "n_iter": int(full["n_iter"]),
                "full_peak_rss_gib": full_peak,
                "chunked_peak_rss_gib": chunked_peak,
                "total_peak_reduction_pct": 100.0 * (1.0 - chunked_peak / full_peak),
                "full_source_path": full_path,
                "chunked_source_path": chunked_path,
            }
        )
    memory = pd.DataFrame(rows).sort_values("n_samples").reset_index(drop=True)
    if len(memory) != 6 or set(memory.subject) != {f"sub-{index:02d}" for index in range(1, 7)}:
        raise ValueError("Expected paired memory records for ds004505 sub-01--sub-06")
    return memory


def _figure4_integrity_stats(
    timing_bench: pd.DataFrame,
    memory: pd.DataFrame,
) -> dict:
    method_order = [
        "AMICA-Python (JAX-GPU, mixed)",
        "AMICA-Python (JAX-GPU)",
        "Infomax",
        "FastICA",
        "Picard",
        "AMICA-Python (JAX-CPU)",
    ]
    present = [m for m in method_order if m in set(timing_bench.method)]
    if not present:
        raise ValueError("No valid timing rows available for Figure 4A")
    if timing_bench.fit_runtime_s.isna().any():
        raise ValueError("Missing runtime values in timing-valid Figure 4A table")

    runtime = {}
    for method in present:
        rows = timing_bench[timing_bench.method == method]
        q1, median, q3 = rows.fit_runtime_s.quantile([0.25, 0.5, 0.75])
        runtime[method] = {
            "n_subjects": int(rows.subject.nunique()),
            "median_s": float(median),
            "iqr_s": [float(q1), float(q3)],
            "requested_iteration_cap": int(rows.max_iter.iloc[0]) if "max_iter" in rows.columns else None,
            "actual_iteration_range": [
                int(rows.n_iter_actual.min()),
                int(rows.n_iter_actual.max()),
            ] if "n_iter_actual" in rows.columns else None,
            "n_reaching_cap": int((rows.n_iter_actual == rows.max_iter).sum())
            if {"n_iter_actual", "max_iter"}.issubset(rows.columns) else None,
            "hostnames": sorted(rows.hardware.dropna().astype(str).unique().tolist())
            if "hardware" in rows.columns else [],
        }

    def file_record(path: Path) -> dict:
        return {
            "path": _rel_path(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None,
        }

    memory_values = {}
    for row in memory.itertuples(index=False):
        key = f"{row.implementation}/{row.device}"
        memory_values[key] = {
            "peak_process_rss_gib": float(row.peak_rss_gib),
            "baseline_process_rss_gib": float(row.baseline_rss_gib) if np.isfinite(row.baseline_rss_gib) else None,
            "incremental_process_rss_gib": float(row.delta_rss_gib) if np.isfinite(row.delta_rss_gib) else None,
            "peak_vram_gib": float(row.peak_vram_gib) if np.isfinite(row.peak_vram_gib) else None,
        }

    return {
        "input_files": {
            "runtime_gpu_f64_csv": file_record(BENCH_505),
            "runtime_gpu_mixed_csv": file_record(BENCH_505_MIXED),
            "runtime_cpu_timed_csv": file_record(BENCH_505_TIMED),
            "memory_summary_csv": file_record(MEMORY_CSV),
            "memory_jsons": [file_record(p) for p in memory.source_path],
            "chunking_agreement": file_record(REFERENCE_EVIDENCE),
        },
        "producer_files": {
            "runtime_measurement": file_record(RUNTIME_RUNNER),
            "jamica_package": JAMICA_RELEASE,
            "rss_measurement": file_record(MEMORY_MEASUREMENT),
            "jax_vram_measurement": file_record(MEMORY_AMICA_RUNNER),
            "scott_vram_measurement": file_record(MEMORY_SCOTT_RUNNER),
            "pyamica_vram_measurement": file_record(MEMORY_PYAMICA_RUNNER),
        },
        "runtime": runtime,
        "runtime_source_policy": (
            "CPU real-EEG fit times come exclusively from realeeg_cpu_timed "
            "(benchmark_timing_results.csv, timing_valid=true); fixed-workload CPU "
            "comparisons come exclusively from itercurve/itercurve_extra; GPU times "
            "come from TamIA (timing_valid=true)."
        ),
        "memory_values": memory_values,
    }


def _file_record(path: Path) -> dict:
    return {
        "path": _rel_path(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def _amica_config_defaults() -> dict:
    """Read relevant AmicaConfig defaults from installed jamica without importing JAX."""
    wanted = {
        "lrate",
        "minlrate",
        "lratefact",
        "rholrate",
        "rholratefact",
        "do_newton",
        "newt_start",
        "newt_ramp",
        "newtrate",
        "min_dll",
        "use_min_dll",
        "max_decs",
        "max_incs",
    }
    if AMICA_CONFIG_SOURCE is None or not AMICA_CONFIG_SOURCE.exists():
        raise FileNotFoundError(
            "Could not locate installed jamica/config.py; install jamica or add it to PYTHONPATH."
        )
    tree = ast.parse(AMICA_CONFIG_SOURCE.read_text(encoding="utf-8"))
    defaults: dict[str, object] = {}
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "AmicaConfig":
            for item in node.body:
                if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                    if item.target.id in wanted and item.value is not None:
                        defaults[item.target.id] = ast.literal_eval(item.value)
    missing = wanted.difference(defaults)
    if missing:
        raise ValueError(f"Could not read AmicaConfig defaults: {sorted(missing)}")
    return defaults


def _max_true_run(values: np.ndarray) -> int:
    longest = current = 0
    for value in values.astype(bool):
        current = current + 1 if value else 0
        longest = max(longest, current)
    return int(longest)


def _first_gain_crossing(iterations: np.ndarray, gain: np.ndarray, fraction: float) -> int:
    target = fraction * float(gain[-1])
    indices = np.flatnonzero(gain >= target)
    return int(iterations[indices[0]]) if indices.size else -1


def _load_convergence_audit(*, write_outputs: bool) -> dict:
    config = _amica_config_defaults()
    tol = float(config["min_dll"])
    required_consecutive = int(config["max_incs"]) + 1

    trace_all = pd.read_csv(ITER_TRACE)
    trace = trace_all.loc[trace_all.method == AMICA_BENCHMARK_METHOD].copy()
    trace = trace.sort_values(["subject", "iteration"])
    summary = pd.read_csv(BENCH_505)
    summary = summary.loc[summary.method == AMICA_BENCHMARK_METHOD].copy()

    if trace.subject.nunique() != 25 or summary.subject.nunique() != 25:
        raise ValueError("Figure 4 requires all 25 ds004505 JAX-GPU subjects")
    if trace.duplicated(["subject", "iteration"]).any():
        raise ValueError("Duplicate subject/iteration records in convergence trace")
    if set(trace.subject) != set(summary.subject):
        raise ValueError("Trace and benchmark summary subject sets differ")
    if not np.isfinite(trace.log_likelihood.to_numpy(float)).all():
        raise ValueError("Non-finite likelihood values in Figure 4 trace")
    if trace[["step_size", "gradient_norm"]].notna().any().any():
        raise ValueError("Unexpected per-iteration optimiser fields; update the audit")

    counts = trace.groupby("subject").iteration.agg(["min", "max", "count"])
    if not ((counts["min"] == 1) & (counts["max"] == 3000) & (counts["count"] == 3000)).all():
        raise ValueError("Each JAX-GPU history must contain archived iterations 1-3000")

    pivot = trace.pivot(index="iteration", columns="subject", values="log_likelihood").sort_index()
    delta = pivot.diff().iloc[1:]
    cumulative = pivot - pivot.iloc[0]
    rolling = delta.rolling(
        window=CONVERGENCE_ROLLING_WINDOW,
        min_periods=CONVERGENCE_ROLLING_WINDOW,
    ).median()
    terminal_delta = delta.loc[CONVERGENCE_TERMINAL_START:CONVERGENCE_TERMINAL_END]
    if len(terminal_delta) != 250:
        raise ValueError("Terminal diagnostic must contain 250 increments")
    terminal = terminal_delta.median(axis=0)

    trace_hash = hashlib.sha256(ITER_TRACE.read_bytes()).hexdigest()
    summary_hash = hashlib.sha256(BENCH_505.read_bytes()).hexdigest()
    rows: list[dict] = []
    summary_by_subject = summary.set_index("subject")
    for subject in pivot.columns:
        ll = pivot[subject].to_numpy(float)
        iterations = pivot.index.to_numpy(int)
        dll = np.diff(ll)
        dll_iterations = iterations[1:]
        terminal_mask = (
            (dll_iterations >= CONVERGENCE_TERMINAL_START)
            & (dll_iterations <= CONVERGENCE_TERMINAL_END)
        )
        terminal_values = dll[terminal_mask]
        total_gain = float(ll[-1] - ll[0])
        gain = ll - ll[0]
        info = summary_by_subject.loc[subject]
        reached_cap = int(info.n_iter_actual) == int(info.max_iter)
        converged_before_cap = bool(info.converged_before_cap)
        if reached_cap and not converged_before_cap:
            stopping_reason = "max_iter"
        elif converged_before_cap:
            stopping_reason = "configured_stopping_rule"
        else:
            stopping_reason = "unknown"
        rows.append(
            {
                "subject": subject,
                "dataset": str(info.dataset),
                "method": str(info.method),
                "backend": str(info.backend),
                "device": str(info.device),
                "random_seed": int(info.random_seed),
                "n_components": int(info.n_components),
                "n_iterations": int(len(ll)),
                "max_iter": int(info.max_iter),
                "stopping_reason": stopping_reason,
                "stopping_reason_source": "derived from n_iter_actual, max_iter, and converged_before_cap",
                "first_archived_iteration": int(iterations[0]),
                "last_archived_iteration": int(iterations[-1]),
                "initial_likelihood": float(ll[0]),
                "final_likelihood": float(ll[-1]),
                "total_gain": total_gain,
                "median_delta_last_250": float(np.median(terminal_values)),
                "fraction_last_250_below_tol": float(np.mean(terminal_values < tol)),
                "min_delta": float(np.min(dll)),
                "max_delta": float(np.max(dll)),
                "number_negative_deltas": int(np.sum(dll < 0)),
                "number_zero_deltas": int(np.sum(dll == 0)),
                "number_nonfinite_values": int(np.sum(~np.isfinite(ll))),
                "iteration_95pct_gain": _first_gain_crossing(iterations, gain, 0.95),
                "iteration_99pct_gain": _first_gain_crossing(iterations, gain, 0.99),
                "final_250_gain": float(np.sum(terminal_values)),
                "final_250_gain_fraction": float(np.sum(terminal_values) / total_gain),
                "max_consecutive_below_tol": _max_true_run(dll < tol),
                "formal_consecutive_required": required_consecutive,
                "tolerance": tol,
                "newton_start_solver_iteration": int(config["newt_start"]),
                "source_trace_sha256": trace_hash,
                "source_summary_sha256": summary_hash,
            }
        )
    audit = pd.DataFrame(rows).sort_values("subject").reset_index(drop=True)

    if set(audit.stopping_reason) != {"max_iter"}:
        raise ValueError("All main convergence fits should stop at max_iter")
    if int(audit.max_consecutive_below_tol.max()) >= required_consecutive:
        raise ValueError("A trace appears to meet the configured persistence rule")

    cohort = {
        "n_subjects": int(len(audit)),
        "n_reaching_max_iter": int((audit.stopping_reason == "max_iter").sum()),
        "n_terminal_medians_above_tolerance": int((audit.median_delta_last_250 > tol).sum()),
        "terminal_median_cohort": float(audit.median_delta_last_250.median()),
        "terminal_median_iqr": [
            float(audit.median_delta_last_250.quantile(0.25)),
            float(audit.median_delta_last_250.quantile(0.75)),
        ],
        "median_iteration_95pct_gain": float(audit.iteration_95pct_gain.median()),
        "iqr_iteration_95pct_gain": [
            float(audit.iteration_95pct_gain.quantile(0.25)),
            float(audit.iteration_95pct_gain.quantile(0.75)),
        ],
        "median_iteration_99pct_gain": float(audit.iteration_99pct_gain.median()),
        "iqr_iteration_99pct_gain": [
            float(audit.iteration_99pct_gain.quantile(0.25)),
            float(audit.iteration_99pct_gain.quantile(0.75)),
        ],
        "median_solver_iteration_99pct_gain": float(audit.iteration_99pct_gain.median() - 1),
        "iqr_solver_iteration_99pct_gain": [
            float(audit.iteration_99pct_gain.quantile(0.25) - 1),
            float(audit.iteration_99pct_gain.quantile(0.75) - 1),
        ],
        "n_subjects_with_negative_raw_increments": int((audit.number_negative_deltas > 0).sum()),
        "n_negative_raw_increments": int(audit.number_negative_deltas.sum()),
        "n_subjects_with_negative_rolling_median": int(((rolling < 0).sum(axis=0) > 0).sum()),
        "n_negative_rolling_medians": int((rolling < 0).sum().sum()),
        "maximum_consecutive_below_tolerance": int(audit.max_consecutive_below_tol.max()),
        "median_final_250_gain_fraction": float(audit.final_250_gain_fraction.median()),
        "iqr_final_250_gain_fraction": [
            float(audit.final_250_gain_fraction.quantile(0.25)),
            float(audit.final_250_gain_fraction.quantile(0.75)),
        ],
    }
    integrity = {
        "input_files": {
            "iteration_trace": _file_record(ITER_TRACE),
            "benchmark_summary": _file_record(BENCH_505),
        },
        "producer_files": {
            "jamica_package": JAMICA_RELEASE,
            "gpu_submission": _file_record(AMICA_GPU_SUBMISSION),
        },
        "configuration": {
            **config,
            "benchmark_max_iter": int(summary.max_iter.iloc[0]),
            "retained_components": int(summary.n_components.iloc[0]),
            "random_seed": int(summary.random_seed.iloc[0]),
        },
        "likelihood_definition": {
            "normalisation": "mean log-likelihood divided by retained component count",
            "unit": "nats per retained component per sample",
            "iteration_numbering": "archive is 1-based; solver index is archive iteration minus one",
            "iteration_zero": "the first stored objective is solver iteration 0 after its update; no separate pre-update objective is archived",
            "delta": "raw signed difference between consecutive stored objectives",
        },
        "stopping_rule": {
            "primary": f"raw delta_ll < {tol:g} for {required_consecutive} consecutive stored increments",
            "implementation_detail": f"numincs increments when raw delta_ll < min_dll and stops when numincs > max_incs ({int(config['max_incs'])})",
            "reset": "numincs resets to zero when raw delta_ll >= min_dll",
            "negative_increments": "count as below tolerance; no absolute value or relative normalisation is used",
            "separate_learning_rate_stop": f"after a preceding likelihood decrease, stop if lrate <= minlrate ({float(config['minlrate']):g})",
            "newton_effect": "the configured Newton onset does not change the stopping criterion",
            "cap_order": "the stopping checks occur inside each loop iteration; max_iter is reported only after the loop ends without a stop",
        },
        "display_statistics": {
            "rolling_window": CONVERGENCE_ROLLING_WINDOW,
            "rolling_definition": "trailing subject-level median of signed raw increments; first 24 values omitted",
            "cohort_line": "median across subjects",
            "cohort_band": "interquartile range across subjects",
            "terminal_window": f"archived iterations {CONVERGENCE_TERMINAL_START}-{CONVERGENCE_TERMINAL_END} inclusive",
            "terminal_statistic": "within-subject median of signed raw increments",
            "nonpositive_display": "retained without clipping or absolute value on symmetric-log axes",
        },
        "cohort": cohort,
        "archive_limitations": [
            "The iteration archive contains likelihood and timing only; step size, gradient norm, Newton-use flags, learning rates, and the live convergence counter are not retained.",
            "The benchmark summary does not contain an explicit stopping_reason field; max_iter status is derived from n_iter_actual, max_iter, and converged_before_cap.",
        ],
    }

    return {
        "pivot": pivot,
        "cumulative": cumulative,
        "delta": delta,
        "rolling": rolling,
        "terminal": terminal,
        "audit": audit,
        "integrity": integrity,
        "tol": tol,
        "newton_start": int(config["newt_start"]),
    }


def _signed_sci_tick(value: float, _position: int | None = None) -> str:
    if value == 0:
        return "0"
    exponent = int(np.round(np.log10(abs(value))))
    sign = "-" if value < 0 else ""
    return rf"${sign}10^{{{exponent}}}$"


def _terminal_strip_offsets(values: np.ndarray) -> np.ndarray:
    """Deterministic one-category strip offsets; y has no quantitative meaning."""
    pattern = np.array([0.0, 0.075, -0.075, 0.15, -0.15, 0.225, -0.225])
    offsets = np.empty(values.size, dtype=float)
    order = np.argsort(values)
    for rank, index in enumerate(order):
        offsets[index] = pattern[rank % len(pattern)]
    return offsets


def make_figure5(
    *,
    layout: str = "equal",
    output_dir: Path | None = None,
    stem: str = "fig5_convergence",
    write_audit: bool = True,
) -> dict:
    set_style()
    data = _load_convergence_audit(write_outputs=write_audit)
    cumulative = data["cumulative"]
    rolling = data["rolling"]
    terminal = data["terminal"]
    integrity = data["integrity"]
    tol = data["tol"]
    newton_start = data["newton_start"]

    if layout == "equal":
        width_ratios = [1.0, 1.0, 1.0]
        wspace = 0.56
    elif layout == "wide_trajectory":
        width_ratios = [1.45, 0.95, 0.95]
        wspace = 0.50
    else:
        raise ValueError("layout must be 'equal' or 'wide_trajectory'")

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(7.2, 2.75),
        gridspec_kw={"width_ratios": width_ratios},
    )
    fig.subplots_adjust(left=0.085, right=0.955, bottom=0.22, top=0.84, wspace=wspace)

    # The aggregate archive is one-based. Plot solver indices 0-2999 so the
    # configured newt_start=50 aligns with the solver's actual iteration index.
    solver_iteration = cumulative.index.to_numpy(float) - 1
    subject_color = "#78909C"

    ax = axes[0]
    for subject in cumulative.columns:
        ax.plot(
            solver_iteration,
            cumulative[subject],
            color=subject_color,
            linewidth=0.55,
            alpha=0.22,
        )
    med = cumulative.median(axis=1)
    q1 = cumulative.quantile(0.25, axis=1)
    q3 = cumulative.quantile(0.75, axis=1)
    ax.fill_between(solver_iteration, q1, q3, color=GREY, alpha=0.25, linewidth=0)
    ax.plot(solver_iteration, med, color=pubstyle.impl_color("jamica"), linewidth=2.1, label="jamica JAX (GPU)")
    ax.axvline(newton_start, color=GREY, linestyle=":", linewidth=1.0)
    ax.set_xlim(0, 3000)
    ax.set_xticks([0, 1000, 2000, 3000])
    ax.set_xlabel("Iteration")
    ax.set_ylabel(
        "Likelihood gain from iter 0\n(nats per component per sample)",
        fontsize=7.7,
    )
    ax.legend(frameon=False, loc="lower right", fontsize=pubstyle.DENSE_PT, handlelength=1.4)
    finish_axes(ax, "both")

    ax = axes[1]
    rolling_iteration = rolling.index.to_numpy(float) - 1
    for subject in rolling.columns:
        ax.plot(
            rolling_iteration,
            rolling[subject],
            color=subject_color,
            linewidth=0.5,
            alpha=0.11,
        )
    med = rolling.median(axis=1)
    q1 = rolling.quantile(0.25, axis=1)
    q3 = rolling.quantile(0.75, axis=1)
    ax.fill_between(rolling_iteration, q1, q3, color=pubstyle.impl_color("jamica"), alpha=0.14, linewidth=0)
    ax.plot(rolling_iteration, med, color=pubstyle.impl_color("jamica"), linewidth=2.1)
    ax.axhline(0, color="#B8BDC3", linewidth=0.75)
    ax.axhline(tol, color=INK_SECONDARY if "INK_SECONDARY" in globals() else GREY, linestyle="--", linewidth=1.1)
    ax.axvline(newton_start, color=GREY, linestyle=":", linewidth=1.0)
    ax.set_yscale("symlog", linthresh=1e-10, linscale=0.8, base=10)
    ax.set_yticks([-1e-5, -1e-7, -1e-9, 0, 1e-9, 1e-7, 1e-5, 1e-3])
    ax.yaxis.set_major_formatter(FuncFormatter(_signed_sci_tick))
    ax.set_xlim(0, 3000)
    ax.set_xticks([0, 1000, 2000, 3000])
    ax.set_xlabel("Iteration")
    ax.set_ylabel(
        "25-iter rolling median $\\Delta\\ell$\n(nats per component per sample)",
        fontsize=7.7,
    )
    finish_axes(ax, "both")

    ax = axes[2]
    terminal_values = terminal.to_numpy(float)
    offsets = _terminal_strip_offsets(terminal_values)
    above = terminal_values > tol
    ax.scatter(
        terminal_values[above],
        offsets[above],
        s=19,
        color=pubstyle.impl_color("jamica"),
        edgecolor="white",
        linewidth=0.45,
        alpha=0.85,
        marker="o",
        zorder=4,
    )
    ax.scatter(
        terminal_values[~above],
        offsets[~above],
        s=22,
        color=pubstyle.SURFACE,
        edgecolor=INK,
        linewidth=0.9,
        alpha=0.9,
        marker="D",
        zorder=5,
    )
    tq1, tmed, tq3 = np.quantile(terminal_values, [0.25, 0.5, 0.75])
    summary_y = -0.31
    ax.plot([tq1, tq3], [summary_y, summary_y], color=INK, linewidth=1.9, zorder=6)
    ax.plot(
        tmed,
        summary_y,
        "s",
        color=pubstyle.impl_color("jamica"),
        markeredgecolor=INK,
        markeredgewidth=0.65,
        markersize=6.0,
        zorder=7,
    )
    ax.axvline(tol, color=GREY, linestyle="--", linewidth=1.1)
    ax.set_xscale("symlog", linthresh=1e-10, linscale=0.75, base=10)
    ax.set_xlim(-2e-8, 1e-4)
    ax.set_xticks([-1e-8, 0, 1e-7, 1e-4])
    ax.xaxis.set_major_formatter(FuncFormatter(_signed_sci_tick))
    ax.tick_params(axis="x", labelsize=pubstyle.DENSE_PT)
    ax.set_ylim(-0.43, 0.52)
    ax.set_yticks([])
    ax.set_yticklabels([])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel(
        "Median $\\Delta\\ell$, iter 2751–3000\n"
        "(nats per component per sample)",
        fontsize=7.7,
    )
    finish_axes(ax, "x")

    pubstyle.add_panel_letters(
        fig,
        [[("A", "Cumulative gain", axes[0]), ("B", "Per-iteration gain", axes[1]), ("C", "Terminal gain", axes[2])]],
    )
    target_dir = FIG_DIR if output_dir is None else output_dir
    pubstyle.save_figure_pair(fig, target_dir, stem)

    integrity["selected_layout"] = layout
    integrity["output_files"] = {
        "pdf": str((target_dir / f"{stem}.pdf").resolve()),
        "png": str((target_dir / f"{stem}.png").resolve()),
        "png_dpi": pubstyle.SAVEFIG_DPI,
    }
    return integrity


def _find_iter_sweep_csv(device: str) -> Path | None:
    """Locate aggregated ``*_iter_sweep_summary.csv`` for ``cpu`` or ``gpu``."""
    for study in (f"iter_sweep_{device}", f"block_sweep_{device}", f"sweep_{device}"):
        agg = study_agg(study)
        if agg.is_dir():
            matches = sorted(agg.glob("*_iter_sweep_summary.csv"))
            if matches:
                return matches[0]
    return None


def make_figure5_runtime_iterations() -> dict:
    """Build Main Figure 5 (Review Decision 1, Option A): paired fit time + iteration sweep."""
    set_style()
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    import plot_chunk_sweep as pcs

    bench = pd.read_csv(BENCH_505)
    timing_bench = load_valid_timing_rows(bench)
    cpu_iter_csv = _find_iter_sweep_csv("cpu")
    gpu_iter_csv = _find_iter_sweep_csv("gpu")
    if cpu_iter_csv is None and gpu_iter_csv is None:
        raise FileNotFoundError(
            f"Missing aggregated iteration-sweep CSVs under {study_agg('iter_sweep_cpu').parent.parent}"
        )

    fig = plt.figure(figsize=(7.45, 8.35))
    outer = fig.add_gridspec(
        2,
        1,
        left=0.225,
        right=0.98,
        bottom=0.105,
        top=0.955,
        height_ratios=[0.84, 1.56],
        hspace=0.30,
    )
    ax_a = fig.add_subplot(outer[0, 0])
    iter_grid = outer[1, 0].subgridspec(2, 2, wspace=0.38, hspace=0.62)
    axes_iter = [
        [fig.add_subplot(iter_grid[0, 0]), fig.add_subplot(iter_grid[0, 1])],
        [fig.add_subplot(iter_grid[1, 0]), fig.add_subplot(iter_grid[1, 1])],
    ]

    # Panel A: paired fit time across the 5 timed Table tennis recordings
    # (sub-01, sub-02, sub-04, sub-09, sub-19), top to bottom.
    # All non-ink colours remain strictly inside the 4-slot Comparator palette
    # (#257de0, #6b21a8, #15803d, #d9468f).
    methods_a = [
        "AMICA-Python (JAX-GPU, mixed)",
        "AMICA-Python (JAX-GPU)",
        "Infomax",
        "FastICA",
        "Picard",
        "AMICA-Python (JAX-CPU)",
    ]
    display_a = {
        "AMICA-Python (JAX-GPU, mixed)": "jamica JAX (GPU, mixed)",
        "AMICA-Python (JAX-GPU)": "jamica JAX (GPU, float64)",
        "Infomax": "extended Infomax (CPU)",
        "FastICA": "FastICA (CPU)",
        "Picard": "Picard (CPU)",
        "AMICA-Python (JAX-CPU)": "jamica JAX (CPU, float64)",
    }
    jamica_col = pubstyle.impl_color("jamica")
    row_style_a = {
        "AMICA-Python (JAX-GPU, mixed)": {
            "marker": "o",
            "markerfacecolor": pubstyle.SURFACE,
            "markeredgecolor": jamica_col,
            "markeredgewidth": 1.15,
            "markersize": 5.0,
        },
        "AMICA-Python (JAX-GPU)": {
            "marker": "o",
            "markerfacecolor": jamica_col,
            "markeredgecolor": INK,
            "markeredgewidth": 0.55,
            "markersize": 5.0,
        },
        "Infomax": {
            "marker": COMPARATOR_MARKERS["Infomax"],
            "markerfacecolor": pubstyle.impl_color("infomax"),
            "markeredgecolor": INK,
            "markeredgewidth": 0.55,
            "markersize": 4.8,
        },
        "FastICA": {
            "marker": COMPARATOR_MARKERS["FastICA"],
            "markerfacecolor": pubstyle.impl_color("fastica"),
            "markeredgecolor": INK,
            "markeredgewidth": 0.55,
            "markersize": 4.8,
        },
        "Picard": {
            "marker": COMPARATOR_MARKERS["Picard"],
            "markerfacecolor": pubstyle.impl_color("picard"),
            "markeredgecolor": INK,
            "markeredgewidth": 0.55,
            "markersize": 5.0,
        },
        "AMICA-Python (JAX-CPU)": {
            "marker": "o",
            "markerfacecolor": jamica_col,
            "markeredgecolor": INK,
            "markeredgewidth": 0.55,
            "markersize": 5.0,
        },
    }

    pivoted = timing_bench.pivot(index="subject", columns="method", values="fit_runtime_s")
    ys_a = np.arange(len(methods_a), dtype=float)
    for sub in FIG4A_PAIRED_SUBJECTS:
        xs_sub = [float(pivoted.loc[sub, m]) for m in methods_a]
        ax_a.plot(
            xs_sub,
            ys_a,
            color=pubstyle.INK_MUTED,
            linewidth=0.75,
            alpha=0.75,
            zorder=2,
        )
    all_vals_a: list[float] = []
    medians_a: dict[str, float] = {}
    for y, method in enumerate(methods_a):
        vals = [float(pivoted.loc[sub, method]) for sub in FIG4A_PAIRED_SUBJECTS]
        all_vals_a.extend(vals)
        medians_a[display_a[method]] = float(np.median(vals))
        st_kw = row_style_a[method]
        ax_a.plot(
            vals,
            [y] * len(vals),
            linestyle="none",
            zorder=4,
            **st_kw,
        )
    ax_a.set_xscale("log")
    x_lo = min(14.0, min(all_vals_a) * 0.72)
    x_hi = max(6500.0, max(all_vals_a) * 1.45)
    ax_a.set_xlim(x_lo, x_hi)
    pubstyle.apply_plain_log_ticks(ax_a, "x", ticks=[20, 100, 1000])
    ax_a.set_yticks(range(len(methods_a)), [display_a[m] for m in methods_a], fontsize=pubstyle.DENSE_PT)
    ax_a.set_ylim(len(methods_a) - 0.5, -0.5)
    ax_a.set_xlabel("Fit time per recording (s)", fontsize=pubstyle.DENSE_PT)
    finish_axes(ax_a, "y")

    # Panels B-E: GPU and CPU iteration-budget runtime and ΔLL sweeps (AMICA palette)
    iter_handles = pcs.plot_iter_sweep_axes(axes_iter, cpu_iter_csv, gpu_iter_csv)
    for row_axes in axes_iter:
        for ax in row_axes:
            finish_axes(ax, "both")

    if iter_handles:
        fig.legend(
            handles=iter_handles,
            loc="lower center",
            bbox_to_anchor=(0.58, 0.008),
            ncol=3,
            frameon=False,
            fontsize=8.0,
            columnspacing=1.0,
            handlelength=1.8,
        )

    pubstyle.add_panel_letters(fig, [[("A", "Paired fit time", ax_a)]])
    pubstyle.add_panel_letters(
        fig,
        [
            [("B", "GPU fit time vs iterations", axes_iter[0][0]), ("C", "GPU log-likelihood diff", axes_iter[0][1])],
            [("D", "CPU fit time vs iterations", axes_iter[1][0]), ("E", "CPU log-likelihood diff", axes_iter[1][1])],
        ],
    )
    save_figure(fig, "fig5_runtime_iterations", png_dpi=600)
    return {
        "paired_fit_time_medians_s": medians_a,
        "paired_recordings": list(FIG4A_PAIRED_SUBJECTS),
        "iter_sweep_inputs": {
            "cpu": str(cpu_iter_csv.resolve()) if cpu_iter_csv else None,
            "gpu": str(gpu_iter_csv.resolve()) if gpu_iter_csv else None,
        },
    }


def make_supplementary_figure3_memory() -> dict:
    """Build Supplementary Figure S3: paired CPU full-batch vs chunked peak RSS scaling."""
    set_style()
    paired_memory = load_paired_chunking_memory()
    jamica_col = pubstyle.impl_color("jamica")

    fig, ax = plt.subplots(figsize=(4.6, 3.25))
    fig.subplots_adjust(left=0.16, right=0.96, bottom=0.17, top=0.92)
    x = paired_memory.n_samples.to_numpy(float) / 1e6
    ax.plot(
        x,
        paired_memory.full_peak_rss_gib,
        "o-",
        color=jamica_col,
        markerfacecolor=jamica_col,
        markeredgecolor=INK,
        markeredgewidth=0.5,
        linewidth=1.8,
        label="jamica JAX (CPU) full",
    )
    ax.plot(
        x,
        paired_memory.chunked_peak_rss_gib,
        "o--",
        color=jamica_col,
        markerfacecolor=jamica_col,
        markeredgecolor=INK,
        markeredgewidth=0.5,
        linewidth=1.8,
        label="jamica JAX (CPU) chunked",
    )
    median_reduction = float(np.median(paired_memory.total_peak_reduction_pct))
    max_rss = float(
        max(
            paired_memory.full_peak_rss_gib.max(),
            paired_memory.chunked_peak_rss_gib.max(),
        )
    )
    ax.set_xlim(min(0.74, float(x.min()) - 0.05), max(1.41, float(x.max()) + 0.05))
    # Dynamic ceiling guarantees every recording (including sub-06 at ~24.6 GiB) is visible.
    ax.set_ylim(0.0, max(21.0, max_rss * 1.12))
    ax.set_xlabel(r"Samples, $T$ ($\times10^6$)")
    ax.set_ylabel("Peak process RSS (GiB)")
    ax.legend(
        frameon=False,
        fontsize=pubstyle.DENSE_PT,
        loc="upper left",
        handlelength=2.0,
        handletextpad=0.45,
    )
    finish_axes(ax, "both")
    save_figure(fig, "figS3_memory_scaling", png_dpi=600)

    paired_export = paired_memory.drop(
        columns=["full_source_path", "chunked_source_path"]
    )
    return {
        "paired_chunking_memory": {
            "records": paired_export.to_dict(orient="records"),
            "median_total_peak_reduction_pct": median_reduction,
            "range_total_peak_reduction_pct": [
                float(paired_memory.total_peak_reduction_pct.min()),
                float(paired_memory.total_peak_reduction_pct.max()),
            ],
            "max_peak_rss_gib": max_rss,
            "memory_unit": "GiB (binary process RSS high-water mark)",
        },
    }


def make_figure4() -> dict:
    """Backwards-compatible wrapper delegating to Main Fig 5 + Supp Fig S3."""
    s5 = make_figure5_runtime_iterations()
    s3 = make_supplementary_figure3_memory()
    return {**s5, **s3}


# ---------------------------------------------------------------------------
# Figure 5: native six-panel multi-model validation figure
# ---------------------------------------------------------------------------
MULTIMODEL_META = {
    "ds004505 task (120 ch)": {
        "root": MM_ROOTS["ds004505 task (120 ch)"],
        "cohort_id": "ds004505_task_120ch",
        "dataset": "ds004505",
        "display": "Table tennis — 120 ch",
        "source_type": "real_eeg",
        "surrogate_type": "none",
        "recorded_channel_count": 120,
    },
    "ds004505 task (19 ch)": {
        "root": MM_ROOTS["ds004505 task (19 ch)"],
        "cohort_id": "ds004505_task_19ch",
        "dataset": "ds004505",
        "display": "Table tennis — 19 ch",
        "source_type": "real_eeg",
        "surrogate_type": "none",
        "recorded_channel_count": 120,
    },
    "ds004504 rest (19 ch)": {
        "root": MM_ROOTS["ds004504 rest (19 ch)"],
        "cohort_id": "ds004504_rest_19ch",
        "dataset": "ds004504",
        "display": "Eyes-closed rest — 19 ch",
        "source_type": "real_eeg",
        "surrogate_type": "none",
        "recorded_channel_count": 19,
    },
    "ds004621 rest (127 ch)": {
        "root": MM_ROOTS["ds004621 rest (127 ch)"],
        "cohort_id": "ds004621_rest_127ch",
        "dataset": "ds004621",
        "display": "Eyes-open rest — 123 ch",
        "source_type": "real_eeg",
        "surrogate_type": "none",
        "recorded_channel_count": 128,
    },
    "ds004505 phase surrogate": {
        "root": SURR_ROOTS["ds004505 phase surrogate"],
        "cohort_id": "ds004505_phase_surrogate",
        "dataset": "ds004505",
        "display": "Table tennis phase surrogate",
        "source_type": "phase_surrogate",
        "surrogate_type": "common_phase_fourier",
        "recorded_channel_count": 120,
    },
    "ds004504 phase surrogate": {
        "root": SURR_ROOTS["ds004504 phase surrogate"],
        "cohort_id": "ds004504_phase_surrogate",
        "dataset": "ds004504",
        "display": "Eyes-closed rest phase surrogate",
        "source_type": "phase_surrogate",
        "surrogate_type": "common_phase_fourier",
        "recorded_channel_count": 19,
    },
}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _git_head(path: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip() or None


def _scalar(z: np.lib.npyio.NpzFile, key: str, default=None):
    if key not in z.files:
        return default
    value = np.asarray(z[key])
    return value.item() if value.size == 1 else value


def _posterior_switch_rate(post: np.ndarray, step: int, sfreq: float) -> float:
    if post.shape[0] == 1 or post.shape[1] < 2:
        return 0.0
    hard = np.argmax(post, axis=0)
    duration = (hard.size - 1) * float(step) / float(sfreq)
    return float(np.count_nonzero(np.diff(hard)) / duration) if duration > 0 else np.nan


def _load_multimodel_audit() -> tuple[pd.DataFrame, dict, pd.DataFrame, pd.DataFrame]:
    rows: list[dict] = []
    source_hashes: dict[str, str] = {}

    for meta in MULTIMODEL_META.values():
        root = meta["root"]
        actual_subjects: set[int] = set()
        actual_orders: dict[int, set[int]] = {}
        for path in sorted(root.glob("*.npz")):
            with np.load(path, allow_pickle=True) as z:
                subject = int(_scalar(z, "subject"))
                model_order = int(_scalar(z, "num_models"))
                actual_subjects.add(subject)
                actual_orders.setdefault(subject, set()).add(model_order)
                skipped = bool(_scalar(z, "skipped_underpowered", False))
                gm = np.atleast_1d(np.asarray(z["gm"], dtype=float)) if "gm" in z.files else np.array([])
                if gm.size:
                    gm = gm / gm.sum()
                    neff = float(np.exp(-np.sum(gm * np.log(np.clip(gm, 1e-30, None)))))
                else:
                    neff = np.nan
                post = (
                    np.asarray(z["model_posteriors_ds"], dtype=float)
                    if "model_posteriors_ds" in z.files
                    else np.ones((model_order, 1), dtype=float) / model_order
                )
                sfreq = float(_scalar(z, "sfreq", np.nan))
                post_step = int(_scalar(z, "post_downsample_step", 1))
                final_ll = float(_scalar(z, "ll_final", np.nan))
                n_iter = int(_scalar(z, "n_iter", 0))
                max_iter = int(_scalar(z, "max_iter", 2000))
                finite = bool(np.isfinite(final_ll) and np.isfinite(gm).all())
                weight_collapse = bool(model_order > 1 and np.isfinite(neff) and neff < 1.05)
                path_key = str(path.resolve())
                source_hashes[path_key] = _sha256_file(path)
                rows.append(
                    {
                        "source_type": meta["source_type"],
                        "cohort_id": meta["cohort_id"],
                        "dataset": meta["dataset"],
                        "subject": f"sub-{subject:02d}",
                        "channel_count": int(len(z["ch_names"])) if "ch_names" in z.files else np.nan,
                        "recorded_channel_count": meta["recorded_channel_count"],
                        "retained_pca_rank": int(_scalar(z, "n_components", 16)),
                        "model_order": model_order,
                        "iteration_budget": max_iter,
                        "n_iterations": n_iter,
                        "stopping_status": (
                            "iteration_cap" if n_iter >= max_iter else "stopped_before_cap_reason_not_archived"
                        ),
                        "backend": f"jax_{str(_scalar(z, 'device', 'unknown')).lower()}",
                        "seed": 0,
                        "seed_source": "runner default; submission did not override",
                        "n_samples": int(_scalar(z, "n_samples", 0)),
                        "sfreq_hz": sfreq,
                        "final_ll_per_sample": final_ll,
                        "likelihood_normalisation": "nats_per_retained_component_per_sample",
                        "delta_ll_vs_m1": np.nan,
                        "model_weights": json.dumps(gm.tolist()),
                        "neff": neff,
                        "switch_rate": _posterior_switch_rate(post, post_step, sfreq),
                        "switch_rate_definition": "hard-posterior transitions per second after 10-Hz block averaging",
                        "fit_success": bool(not skipped and finite),
                        "missing_or_degenerate_flag": bool(skipped or not finite or weight_collapse),
                        "flag_reason": (
                            "weight_collapse_neff_lt_1.05"
                            if weight_collapse
                            else ("skipped_underpowered" if skipped else ("nonfinite" if not finite else ""))
                        ),
                        "surrogate_type": meta["surrogate_type"],
                        "source_map_error": np.nan,
                        "SIR": np.nan,
                        "true_regime": "unknown_real_eeg" if meta["source_type"] == "real_eeg" else "stationary_reference",
                        "posterior_sum_max_abs_error": float(np.max(np.abs(post.sum(axis=0) - 1.0))),
                        "source_file": path_key,
                        "source_file_sha256": source_hashes[path_key],
                    }
                )

        # Missing archives are explicit audit rows rather than silently dropped.
        for subject in sorted(actual_subjects):
            for model_order in sorted(set(range(1, 11)) - actual_orders.get(subject, set())):
                rows.append(
                    {
                        "source_type": meta["source_type"],
                        "cohort_id": meta["cohort_id"],
                        "dataset": meta["dataset"],
                        "subject": f"sub-{subject:02d}",
                        "channel_count": np.nan,
                        "recorded_channel_count": meta["recorded_channel_count"],
                        "retained_pca_rank": 16,
                        "model_order": model_order,
                        "iteration_budget": 2000,
                        "n_iterations": np.nan,
                        "stopping_status": "missing_archive",
                        "backend": "jax_gpu",
                        "seed": 0,
                        "seed_source": "runner default; submission did not override",
                        "n_samples": np.nan,
                        "sfreq_hz": 250.0,
                        "final_ll_per_sample": np.nan,
                        "likelihood_normalisation": "nats_per_retained_component_per_sample",
                        "delta_ll_vs_m1": np.nan,
                        "model_weights": "",
                        "neff": np.nan,
                        "switch_rate": np.nan,
                        "switch_rate_definition": "hard-posterior transitions per second after 10-Hz block averaging",
                        "fit_success": False,
                        "missing_or_degenerate_flag": True,
                        "flag_reason": "missing_archive",
                        "surrogate_type": meta["surrogate_type"],
                        "source_map_error": np.nan,
                        "SIR": np.nan,
                        "true_regime": "unknown_real_eeg" if meta["source_type"] == "real_eeg" else "stationary_reference",
                        "posterior_sum_max_abs_error": np.nan,
                        "source_file": "",
                        "source_file_sha256": "",
                    }
                )

    audit = pd.DataFrame(rows)
    for (cohort_id, subject), group in audit[audit["fit_success"]].groupby(["cohort_id", "subject"]):
        base = group.loc[group["model_order"] == 1, "final_ll_per_sample"]
        if base.empty:
            continue
        mask = (audit["cohort_id"] == cohort_id) & (audit["subject"] == subject) & audit["fit_success"]
        audit.loc[mask, "delta_ll_vs_m1"] = audit.loc[mask, "final_ll_per_sample"] - float(base.iloc[0])

    with SYNTHETIC_JSON.open(encoding="utf-8") as handle:
        synth = json.load(handle)
    stationary = pd.DataFrame(synth["stationary"]).rename(columns={"H": "M"})
    nonstationary = pd.DataFrame(synth["non_stationary"]).rename(columns={"H": "M"})
    synthetic_hash = _sha256_file(SYNTHETIC_JSON)
    for frame, source_type, dataset, true_regime in (
        (stationary, "synthetic_stationary", "synthetic_stationary", "stationary_single_mixture"),
        (nonstationary, "synthetic_nonstationary", "synthetic_nonstationary", "M_true=3"),
    ):
        frame["delta_ll"] = frame.ll - frame.loc[frame.M == 1, "ll"].iloc[0]
        for row in frame.itertuples():
            audit.loc[len(audit)] = {
                "source_type": source_type,
                "cohort_id": dataset,
                "dataset": dataset,
                "subject": "seed-0",
                "channel_count": 16,
                "recorded_channel_count": np.nan,
                "retained_pca_rank": 16,
                "model_order": int(row.M),
                "iteration_budget": int(synth["config"]["max_iter"]),
                "n_iterations": np.nan,
                "stopping_status": "not_archived",
                "backend": "not_archived",
                "seed": int(synth["config"]["seed"]),
                "seed_source": "synthetic JSON configuration",
                "n_samples": int(synth["config"]["tseg"] * synth["config"]["n_regimes"]),
                "sfreq_hz": float(synth["config"]["sfreq"]),
                "final_ll_per_sample": float(row.ll),
                "likelihood_normalisation": "nats_per_component_per_sample",
                "delta_ll_vs_m1": float(row.delta_ll),
                "model_weights": json.dumps(list(row.gm)),
                "neff": float(row.n_eff),
                "switch_rate": float(row.switching_rate_hz),
                "switch_rate_definition": "hard-posterior transitions per second",
                "fit_success": True,
                "missing_or_degenerate_flag": False,
                "flag_reason": "",
                "surrogate_type": "none",
                "source_map_error": float(row.model_error),
                "SIR": float(row.sir_db),
                "true_regime": true_regime,
                "posterior_sum_max_abs_error": np.nan,
                "source_file": str(SYNTHETIC_JSON.resolve()),
                "source_file_sha256": synthetic_hash,
            }

    valid = audit[audit["fit_success"]].copy()
    real = valid[valid["source_type"] == "real_eeg"]
    phase = valid[valid["source_type"] == "phase_surrogate"]
    subject_counts = {
        cohort: {str(int(m)): int(n) for m, n in group.groupby("model_order")["subject"].nunique().items()}
        for cohort, group in real.groupby("cohort_id")
    }
    m10_medians = {
        cohort: float(group.loc[group["model_order"] == 10, "delta_ll_vs_m1"].median())
        for cohort, group in real.groupby("cohort_id")
    }
    phase_m10_medians = {
        cohort: float(group.loc[group["model_order"] == 10, "delta_ll_vs_m1"].median())
        for cohort, group in phase.groupby("cohort_id")
    }
    early = real[real["n_iterations"] < real["iteration_budget"]]
    collapsed = real[real["flag_reason"] == "weight_collapse_neff_lt_1.05"]
    missing = audit[audit["flag_reason"] == "missing_archive"]
    archived_failed = audit[
        audit["source_type"].isin(["real_eeg", "phase_surrogate"])
        & (audit["flag_reason"] != "missing_archive")
        & ~audit["fit_success"]
    ]
    integrity = {
        "notation_consistency": {
            "final_model_order": "M",
            "true_generating_order": "M_true",
            "posterior": "p(m | t)",
            "model_prior": "pi_m",
            "density_mixture_count": "K (only for adaptive source-density terms)",
            "archived_legacy_notation": "The source JSON and runner use H; the final figure and manuscript translate this to M without altering values.",
        },
        "dataset_channel_rank_audit": {
            "ds004505_task_120ch": "120 selected scalp-EEG channels, reduced to 16 PCs for the model-order sweep.",
            "ds004505_task_19ch": "19 name-matched 10-20 channels selected from ds004505, reduced to 16 PCs.",
            "ds004504_rest_19ch": "19 EEG channels, reduced to 16 PCs.",
            "ds004621_rest_127ch": "A nominal 128-channel system with 127 stored EEG channels because FCz was the online reference; the 123 channels with standard_1005 positions were retained and reduced to 16 PCs.",
        },
        "surrogate_method_audit": {
            "stage": "Applied after PCA and per-component variance normalisation.",
            "method": "One seed-0 Fourier surrogate per recording; a common random phase is applied at each positive frequency to every retained component, with DC and Nyquist unchanged and inverse rFFT preserving a real signal.",
            "preserved": "Each component amplitude spectrum and the full cross-spectral matrix are preserved exactly up to floating-point error.",
            "changed": "Fourier phase, and therefore the original temporal organisation, is randomised.",
            "realisations": "Five ds004505 recordings and five ds004504 recordings; one surrogate realisation per recording, reused across M through the same seed/preprocessed input.",
        },
        "aggregation": {
            "real_and_phase_curves": "median across recordings",
            "uncertainty": "interquartile range across recordings",
            "synthetic": "single seed-0 simulation; no uncertainty available",
            "likelihood_normalisation": "nats per retained component per sample",
            "model_order_range": [1, 10],
            "maximum_iterations": 2000,
        },
        "cohort_subject_counts_by_model_order": subject_counts,
        "m10_real_delta_ll_medians": m10_medians,
        "m10_phase_surrogate_delta_ll_medians": phase_m10_medians,
        "fit_integrity": {
            "real_fit_rows": int(len(real)),
            "phase_surrogate_fit_rows": int(len(phase)),
            "real_fits_stopping_before_2000": int(len(early)),
            "early_stop_records": early[["dataset", "subject", "model_order", "n_iterations"]].to_dict("records"),
            "missing_archives": int(len(missing)),
            "missing_records": missing[["dataset", "subject", "model_order"]].to_dict("records"),
            "weight_collapse_diagnostics": int(len(collapsed)),
            "weight_collapse_records": collapsed[["dataset", "subject", "model_order", "neff"]].to_dict("records"),
            "failed_or_nonfinite_archived_fits": int(len(archived_failed)),
            "posterior_normalisation_max_error": float(real["posterior_sum_max_abs_error"].max()),
        },
        "model_complexity_audit": "No archived held-out or complexity-corrected likelihood result corresponds to these real-EEG model-order sweeps; panels D-E therefore retain explicitly labelled in-sample quantities.",
        "task_decoding_audit": "Decoding utilities exist, but no committed cohort-level, leakage-audited decoding result with uncertainty was found for these fit archives; decoding is not promoted.",
        "provenance": {
            "multimodel_generator_commit": _git_head(REPO_ROOT),
            "demo_package_release": JAMICA_RELEASE,
            "producer_repository_commit": _git_head(REPO_ROOT),
            "synthetic_json": {"path": str(SYNTHETIC_JSON.resolve()), "sha256": synthetic_hash},
            "runner": {"path": str(MULTIMODEL_RUNNER.resolve()), "sha256": _sha256_file(MULTIMODEL_RUNNER)},
            "submission": {"path": str(MULTIMODEL_SUBMISSION.resolve()), "sha256": _sha256_file(MULTIMODEL_SUBMISSION)},
            "synthetic_runner": {"path": str(MULTIMODEL_SYNTHETIC_RUNNER.resolve()), "sha256": _sha256_file(MULTIMODEL_SYNTHETIC_RUNNER)},
        },
        "unresolved_issues": [
            "The per-fit NPZ files do not store the random seed or exact early stopping reason; seed 0 is inferred from the unmodified runner/submission defaults, and early stops are labelled reason-not-archived.",
            "Model labels are not aligned across recordings; only label-invariant cohort quantities are aggregated.",
        ],
    }
    return audit, integrity, stationary, nonstationary


def _summary_by_model(data: pd.DataFrame, metric: str) -> pd.DataFrame:
    return (
        data.groupby("model_order", as_index=False)
        .agg(
            median=(metric, "median"),
            q1=(metric, lambda x: x.quantile(0.25)),
            q3=(metric, lambda x: x.quantile(0.75)),
            n=(metric, "count"),
        )
        .rename(columns={"model_order": "M"})
    )


def make_figure5_multimodel_published(
    *,
    layout: str = "five_panel",
    output_dir: Path | None = None,
    stem: str = "fig6_multimodel_stationarity",
    write_audit: bool = True,
) -> dict:
    """Five-panel multi-model figure (Panels A--E; Panel F dropped per Decision 33).

    Despite the ``fig6_`` stem this is *Figure 5* in the paper -- the stem is
    historical and is kept because ``zenodo.tex`` includes it by name.
    """
    if layout != "five_panel":
        raise ValueError(f"Unsupported multi-model layout {layout!r}; only 'five_panel' is supported.")
    set_style()
    audit, integrity, stationary, nonstationary = _load_multimodel_audit()
    valid = audit[audit["fit_success"]].copy()

    fig = plt.figure(figsize=(7.5, 5.65))
    gs_top = fig.add_gridspec(
        1,
        3,
        left=0.115,
        right=0.965,
        bottom=0.625,
        top=0.915,
        wspace=0.46,
    )
    gs_bot = fig.add_gridspec(
        1,
        2,
        left=0.115,
        right=0.965,
        bottom=0.215,
        top=0.48,
        wspace=0.34,
    )
    axes_top = [fig.add_subplot(gs_top[0, j]) for j in range(3)]
    axes_bot = [fig.add_subplot(gs_bot[0, j]) for j in range(2)]

    # Decision 38: datasets and synthetic controls are distinguished strictly by
    # line style + neutral greys (never jamica blue #257de0).
    synthetic_specs = [
        ("delta_ll", r"$\Delta LL$ relative to $M=1$" "\n" r"(nats per component" "\n" r"per sample)", "Likelihood gain"),
        ("sir_db", "SIR (dB)", "Source recovery"),
        ("model_error", "Map error, $1-|r|$", "Map recovery"),
    ]
    for idx, (key, ylabel, _title) in enumerate(synthetic_specs):
        ax = axes_top[idx]
        ax.plot(
            nonstationary.M,
            nonstationary[key],
            marker="o",
            linestyle="-",
            color=pubstyle.INK,
            markerfacecolor=pubstyle.INK,
            markeredgecolor=pubstyle.INK,
            markeredgewidth=0.5,
            linewidth=1.85,
            label="three regimes",
        )
        ax.plot(
            stationary.M,
            stationary[key],
            marker="s",
            linestyle="--",
            color=pubstyle.INK_SECONDARY,
            markerfacecolor=pubstyle.SURFACE,
            markeredgecolor=pubstyle.INK_SECONDARY,
            markeredgewidth=0.95,
            linewidth=1.45,
            label="stationary control",
        )
        ax.axvline(3, color=pubstyle.INK_MUTED, linestyle=":", linewidth=0.95)
        ax.set_xticks([1, 3, 5, 7, 10])
        ax.set_xlabel(r"Number of fitted models, $M$")
        ax.set_ylabel(ylabel)
        finish_axes(ax, "both")
    axes_top[1].legend(
        frameon=False,
        loc="lower right",
        fontsize=pubstyle.DENSE_PT,
        handlelength=1.2,
        labelspacing=0.3,
    )

    real_styles = {
        "ds004505_task_120ch": ("#0072B2", "o", "-", "#0072B2", "Table tennis — 120 channels"),
        "ds004505_task_19ch": ("#56B4E9", "s", "--", pubstyle.SURFACE, "Table tennis — 19 channels"),
        "ds004504_rest_19ch": ("#D55E00", "^", "-.", "#D55E00", "Eyes-closed rest — 19 channels"),
        "ds004621_rest_127ch": ("#009E73", "D", ":", pubstyle.SURFACE, "Eyes-open rest — 123 channels"),
    }
    phase_styles = {
        "ds004505_phase_surrogate": (pubstyle.INK_SECONDARY, (0, (4, 2)), "Table tennis phase surrogate"),
        "ds004504_phase_surrogate": (pubstyle.INK_MUTED, (0, (3, 1.5, 1, 1.5)), "Eyes-closed rest phase surrogate"),
    }
    legend_handles: list[Line2D] = []
    for j, (metric, ylabel, _title) in enumerate(
        [
            ("delta_ll_vs_m1", r"$\Delta LL$ relative to $M=1$" "\n" r"(nats per component" "\n" r"per sample)", "Likelihood gain"),
            ("neff", r"Effective models, $N_{\mathrm{eff}}$", "Effective model count"),
        ]
    ):
        ax = axes_bot[j]
        for cohort_id, (color, marker, linestyle, mfc, label) in real_styles.items():
            cohort = valid[(valid["cohort_id"] == cohort_id) & (valid["source_type"] == "real_eeg")]
            summary = _summary_by_model(cohort, metric)
            ax.fill_between(summary.M, summary.q1, summary.q3, color=color, alpha=0.10, linewidth=0)
            ax.plot(
                summary.M,
                summary["median"],
                color=color,
                marker=marker,
                linestyle=linestyle,
                linewidth=1.7,
                markersize=4.0,
                markerfacecolor=mfc,
                markeredgecolor=color,
                markeredgewidth=0.9,
            )
            if j == 0:
                legend_handles.append(
                    Line2D(
                        [0],
                        [0],
                        color=color,
                        linestyle=linestyle,
                        marker=marker,
                        markerfacecolor=mfc,
                        markeredgecolor=color,
                        markeredgewidth=0.9,
                        linewidth=1.7,
                        markersize=4.0,
                        label=label,
                    )
                )
        for cohort_id, (color, linestyle, label) in phase_styles.items():
            cohort = valid[(valid["cohort_id"] == cohort_id) & (valid["source_type"] == "phase_surrogate")]
            summary = _summary_by_model(cohort, metric)
            ax.fill_between(summary.M, summary.q1, summary.q3, color=color, alpha=0.10, linewidth=0)
            ax.plot(summary.M, summary["median"], color=color, linestyle=linestyle, linewidth=1.3)
            if j == 0:
                legend_handles.append(Line2D([0], [0], color=color, linestyle=linestyle, linewidth=1.3, label=label))
        stationary_metric = "delta_ll" if metric == "delta_ll_vs_m1" else "n_eff"
        ax.plot(stationary.M, stationary[stationary_metric], color=pubstyle.INK_SECONDARY, linestyle=(0, (1, 1.5)), linewidth=1.35)
        ax.set_xticks([1, 3, 5, 7, 10])
        ax.set_xlabel(r"Number of fitted models, $M$")
        ax.set_ylabel(ylabel)
        finish_axes(ax, "both")
        if metric == "delta_ll_vs_m1":
            ax.axhline(0, color="#BFC3C7", linewidth=0.7, zorder=0)
        else:
            ax.plot([1, 10], [1, 10], color="#D4D7DA", linestyle=":", linewidth=0.9, zorder=0)
            ax.set_ylim(0.75, 10.35)
    legend_handles.append(
        Line2D([0], [0], color=pubstyle.INK_SECONDARY, linestyle=(0, (1, 1.5)), linewidth=1.35, label="Stationary control")
    )

    fig.legend(
        handles=legend_handles,
        title="jamica JAX (GPU)",
        title_fontsize=pubstyle.DENSE_PT,
        loc="lower center",
        bbox_to_anchor=(0.54, 0.008),
        ncol=3,
        frameon=False,
        fontsize=pubstyle.DENSE_PT,
        handlelength=2.1,
        columnspacing=1.1,
        labelspacing=0.42,
    )

    # Top row has 3 columns and bottom row has 2 columns, so place panel letters
    # per row to avoid aligning panel E to panel B's column x0.
    pubstyle.add_panel_letters(
        fig,
        [[("A", "Simulation: likelihood gain", axes_top[0]), ("B", "Source recovery", axes_top[1]), ("C", "Map recovery", axes_top[2])]],
    )
    pubstyle.add_panel_letters(
        fig,
        [[("D", "Real EEG: likelihood gain", axes_bot[0]), ("E", "Effective model count", axes_bot[1])]],
    )
    target_dir = FIG_DIR if output_dir is None else output_dir
    pubstyle.save_figure_pair(fig, target_dir, stem)

    integrity["selected_layout"] = layout
    integrity["output_files"] = {
        "pdf": str((target_dir / f"{stem}.pdf").resolve()),
        "png": str((target_dir / f"{stem}.png").resolve()),
        "png_dpi": pubstyle.SAVEFIG_DPI,
    }
    integrity["main_figure_panels"] = [
        "synthetic likelihood gain",
        "synthetic source recovery",
        "synthetic ground-truth map recovery",
        "real and stationary-reference likelihood gain",
        "real and surrogate effective model count",
    ]
    return integrity


def _rebind_paths(results_root: Path | None, out_root: Path | None) -> None:
    global WORKSPACE, CAMPAIGN_ROOT, FIG_DIR, REFERENCE_EVIDENCE, REFERENCE_DENSITY
    global FIG2_TOPOGRAPHY_ROOT, FIG2_TOPOGRAPHY_MATCHED
    global FIG2_TOPOGRAPHY_SUMMARY, FIG2_TOPOGRAPHY_SELECTED, FIG2_TOPOGRAPHY_CONFIG
    global FIG2_TOPOGRAPHY_MAPS, FIG2_TOPOGRAPHY_MANIFEST, FIG1_EMPIRICAL_DENSITIES
    global FIG1_EMPIRICAL_AUDIT, FIG3_SYNTHETIC_AUDIT
    global BENCH_505, BENCH_505_MIXED, BENCH_505_TIMED, BENCH_504, BENCH_621, ITER_TRACE
    global FIG4_RUNTIME_AUDIT
    global MEMORY_CSV, MEMORY_JSON_ROOT, MEMORY_MULTISUBJECT_ROOT, MEMORY_RECHECK_ROOT
    global FIXED_WORKLOAD_CPU_ROOT, RUNTIME_GPU_ROOTS, SYNTHETIC_JSON
    global MM_ROOT, MM_ROOTS
    global SURR_ROOTS, SINGLE_MODEL_SYNTHETIC_ROOTS

    data_root, out_dir = configure_paths(results_root, out_root)
    WORKSPACE = data_root
    CAMPAIGN_ROOT = data_root
    FIG_DIR = out_dir
    REFERENCE_EVIDENCE = study_agg("parity_fortran", "fig2_reference_evidence.json")
    REFERENCE_DENSITY = study_agg("parity_fortran", "fig2_reference_density.csv")
    FIG2_TOPOGRAPHY_ROOT = study_agg("synthetic_v2", "fig2_topography_data")
    FIG2_TOPOGRAPHY_MATCHED = FIG2_TOPOGRAPHY_ROOT / "matched_topographies.csv"
    FIG2_TOPOGRAPHY_SUMMARY = FIG2_TOPOGRAPHY_ROOT / "topography_recovery_summary.csv"
    FIG2_TOPOGRAPHY_SELECTED = FIG2_TOPOGRAPHY_ROOT / "panel_d_selected_sources.csv"
    FIG2_TOPOGRAPHY_CONFIG = FIG2_TOPOGRAPHY_ROOT / "method_configuration.csv"
    FIG2_TOPOGRAPHY_MAPS = FIG2_TOPOGRAPHY_ROOT / "figure2_topography_maps.npz"
    FIG2_TOPOGRAPHY_MANIFEST = FIG2_TOPOGRAPHY_ROOT / "figure2_topography_manifest.json"
    FIG1_EMPIRICAL_DENSITIES = study_agg("realeeg", "fig1_empirical_densities.csv")
    FIG1_EMPIRICAL_AUDIT = study_agg("realeeg", "fig1_empirical_densities_audit.json")
    FIG3_SYNTHETIC_AUDIT = study_agg("synthetic_v2", "fig3_synthetic_recovery_audit.csv")
    BENCH_505 = study_agg("realeeg", "ds004505", "benchmark_results.csv")
    BENCH_505_MIXED = study_agg("realeeg_mixed", "ds004505", "benchmark_results.csv")
    BENCH_505_TIMED = study_agg("realeeg_cpu_timed", "benchmark_timing_results.csv")
    BENCH_504 = study_agg("realeeg", "ds004504", "benchmark_results.csv")
    BENCH_621 = study_agg("realeeg", "ds004621", "benchmark_results.csv")
    ITER_TRACE = BENCH_505.with_name("iteration_trace.csv")
    MEMORY_CSV = study_agg("memory_pairs", "mem_comparison_table.csv")
    MEMORY_JSON_ROOT = study_agg("memory_pairs")
    MEMORY_MULTISUBJECT_ROOT = study_agg("memory_pairs", "mem_multisubj")
    MEMORY_RECHECK_ROOT = study_agg("memory_pairs")
    FIG4_RUNTIME_AUDIT = FIG_DIR / "fig4_fixed_workload_runtime_audit.csv"
    FIXED_WORKLOAD_CPU_ROOT = study_agg("fixed_workload")
    RUNTIME_GPU_ROOTS = {100: study_agg("fixed_workload")}
    SYNTHETIC_JSON = study_agg("multimodel", "synthetic_summary.json")
    MM_ROOT = study_agg("multimodel")
    MM_ROOTS = {
        "ds004505 task (120 ch)": MM_ROOT / "mmbench_ds004505",
        "ds004505 task (19 ch)": MM_ROOT / "mmbench_ds004505_ch19",
        "ds004504 rest (19 ch)": MM_ROOT / "mmbench_ds004504",
        "ds004621 rest (127 ch)": MM_ROOT / "mmbench_ds004621",
    }
    SURR_ROOTS = {
        "ds004505 phase surrogate": MM_ROOT / "mmbench_ds004505_surr",
        "ds004504 phase surrogate": MM_ROOT / "mmbench_ds004504_surr",
    }
    for key, root_path in {**MM_ROOTS, **SURR_ROOTS}.items():
        if key in MULTIMODEL_META:
            MULTIMODEL_META[key]["root"] = root_path
    SINGLE_MODEL_SYNTHETIC_ROOTS = {
        ("Heterogeneous mixture", "3,000"): study_agg("synthetic_v2", "synthetic_v2_mixed"),
        ("Heterogeneous mixture", "10,000"): study_agg("synthetic_v2", "synthetic_v2_mixed_amica10k"),
    }


def main(argv: list[str] | None = None) -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Generate main and supplementary manuscript figures.")
    add_path_args(parser)
    args = parser.parse_args(argv)
    _rebind_paths(args.results_root, args.out)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    required = [
        REFERENCE_EVIDENCE,
        REFERENCE_DENSITY,
        FIG2_TOPOGRAPHY_MATCHED,
        FIG2_TOPOGRAPHY_SUMMARY,
        FIG2_TOPOGRAPHY_SELECTED,
        FIG2_TOPOGRAPHY_CONFIG,
        FIG2_TOPOGRAPHY_MAPS,
        FIG2_TOPOGRAPHY_MANIFEST,
        FIG1_EMPIRICAL_DENSITIES,
        FIG1_EMPIRICAL_AUDIT,
        BENCH_505,
        BENCH_505_MIXED,
        BENCH_505_TIMED,
        BENCH_504,
        BENCH_621,
        ITER_TRACE,
        AMICA_GPU_SUBMISSION,
        MEMORY_RECHECK_ROOT,
        SYNTHETIC_JSON,
        MULTIMODEL_RUNNER,
        MULTIMODEL_SUBMISSION,
        MULTIMODEL_SYNTHETIC_RUNNER,
        *MM_ROOTS.values(),
        *SURR_ROOTS.values(),
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing required figure inputs:\n" + "\n".join(missing))
    make_figure1()
    stats = {"figure2": make_figure2_reference()}
    stats["figure3"] = make_figure3()
    stats["figure5_runtime_iterations"] = make_figure5_runtime_iterations()
    stats["figure6"] = make_figure5_multimodel_published(layout="five_panel")
    stats["supplementary_figure1"] = make_figure5(
        layout="equal",
        stem="figS1_convergence",
        write_audit=True,
    )
    stats["supplementary_figure3"] = make_supplementary_figure3_memory()
    (FIG_DIR / "main_figure_stats.json").write_text(
        json.dumps(stats, indent=2) + "\n", encoding="utf-8"
    )
    print("Wrote coordinated main figures to", FIG_DIR)


if __name__ == "__main__":
    main()
