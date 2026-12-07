"""Shared palette, rcParams, and panel geometry for jamica manuscript figures.

Ported from ``meg-tokens/meg_tokens/reports/style.py`` with figure-group-scoped
colours, precision-encoded line/marker styles, and backend-encoded markers.

**Encoding rules (never rely on matplotlib's default cycler):**
  * **Colour = implementation**, validated **per figure group** (never mixing
    groups in the same panel):
      1. **AMICA group** (sweep / iteration-curve / fixed-workload figures):
         ``jamica`` (``#257de0``), ``pAMICA`` (``#d97706``),
         ``pyamica`` (``#008f7a``), ``AMICA-Python`` (``#9e1b32``).
      2. **Fortran AMICA reference line (outside categorical palette):**
         rendered in ``INK`` (``#0b0b0b``), matching ``meg-tokens``' pooled
         ``"all"`` reference line.
      3. **Comparator group** (real-EEG / synthetic ICA figures):
         ``jamica`` (``#257de0``), ``Picard`` (``#6b21a8``),
         ``extended Infomax`` (``#15803d``), ``FastICA`` (``#d9468f``).
  * **Precision encoding:** ``float64`` = solid line (``"-"``) & **filled**
    marker; ``mixed`` = dashed line (``"--"``) & **open** marker
    (``markerfacecolor="#ffffff"``, coloured edge), using identical marker size.
  * **Backend encoding:** ``JAX`` = circle (``"o"``), ``NumPy`` = square (``"s"``).

Verbatim ``validate_palette.js`` output (``--mode light --pairs all``)::

    --- AMICA GROUP: node scripts/validate_palette.js "#257de0,#d97706,#008f7a,#9e1b32" --mode light --pairs all ---

    Palette (light, surface #ffffff, categorical): 4 slots
      [PASS] Lightness band         all 4 inside L 0.43–0.78
      [PASS] Chroma floor           all 4 >= 0.1
      [PASS] CVD separation         worst all-pairs #008f7a↔#d97706 ΔE 10.8 (protan) · tritan 4.0
      [PASS] Normal-vision floor    worst all-pairs #008f7a↔#257de0 ΔE 18.1 (normal)
      [PASS] Contrast vs surface    all 4 >= 3:1

      → ALL CHECKS PASS  (CVD in the 6–8 floor band is legal ONLY with secondary encoding: direct labels, gaps, or texture)
      scope: categorical palettes only. For a lone status/text color check text contrast with this script's apca() or contrast(); for a sequential ramp, lightness monotonicity.

    --- COMPARATOR GROUP: node scripts/validate_palette.js "#257de0,#6b21a8,#15803d,#d9468f" --mode light --pairs all ---

    Palette (light, surface #ffffff, categorical): 4 slots
      [PASS] Lightness band         all 4 inside L 0.43–0.78
      [PASS] Chroma floor           all 4 >= 0.1
      [PASS] CVD separation         worst all-pairs #d9468f↔#15803d ΔE 12.0 (deutan) · tritan 9.2
      [PASS] Normal-vision floor    worst all-pairs #6b21a8↔#257de0 ΔE 21.8 (normal)
      [PASS] Contrast vs surface    all 4 >= 3:1

      → ALL CHECKS PASS  (CVD in the 6–8 floor band is legal ONLY with secondary encoding: direct labels, gaps, or texture)
      scope: categorical palettes only. For a lone status/text color check text contrast with this script's apca() or contrast(); for a sequential ramp, lightness monotonicity.
"""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Final, Iterator, Literal, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, NullFormatter

# ---------------------------------------------------------------------------
# Ink, surface, and geometry constants (87 / 180 mm, 2.85 in panels, 400 dpi)
# ---------------------------------------------------------------------------
INK: Final[str] = "#0b0b0b"
INK_SECONDARY: Final[str] = "#52514e"
INK_MUTED: Final[str] = "#9a9992"
SURFACE: Final[str] = "#ffffff"
OBSERVED: Final[str] = INK_SECONDARY
SUBJECT_LINE: Final[str] = INK_MUTED
SUBJECT_ALPHA: Final[float] = 0.30
DIVERGING: Final[tuple[str, str, str]] = ("#257de0", "#f0efec", "#9e1b32")

WIDTH_SINGLE_IN: Final[float] = 3.42  # 87 mm, single column
WIDTH_DOUBLE_IN: Final[float] = 7.09  # 180 mm, double column
PANEL_HEIGHT_IN: Final[float] = 2.85
SAVEFIG_DPI: Final[int] = 400

SIGNIFICANCE_PT: Final[float] = 10.0
ANNOTATION_PT: Final[float] = 9.0
DENSE_PT: Final[float] = 7.5
PANEL_LETTER_PT: Final[float] = 12.0
SINGLE_POINT_MS: Final[float] = 5.5

# ---------------------------------------------------------------------------
# Figure-group-scoped palettes + Fortran INK reference line outside palette
# ---------------------------------------------------------------------------
AMICA_GROUP_COLORS: Final[Mapping[str, str]] = {
    "jamica": "#257de0",        # royal blue
    "pamica": "#d97706",        # amber-orange
    "pyamica": "#008f7a",       # teal
    "amica_python": "#9e1b32",  # crimson
}

# Fortran AMICA is drawn as an INK reference line outside the categorical
# palette (matching meg-tokens' pooled "all" reference line).
FORTRAN_REFERENCE_COLOR: Final[str] = INK

COMPARATOR_GROUP_COLORS: Final[Mapping[str, str]] = {
    "jamica": "#257de0",   # royal blue
    "picard": "#6b21a8",   # deep royal purple (5/5 PASS, zero warnings)
    "infomax": "#15803d",  # forest green
    "fastica": "#d9468f",  # magenta-rose
}

IMPL_ORDER: Final[tuple[str, ...]] = (
    "jamica",
    "pamica",
    "pyamica",
    "amica_python",
    "fortran",
    "picard",
    "infomax",
    "fastica",
)

IMPL_COLORS: Final[Mapping[str, str]] = {
    **AMICA_GROUP_COLORS,
    "fortran": FORTRAN_REFERENCE_COLOR,
    "picard": COMPARATOR_GROUP_COLORS["picard"],
    "infomax": COMPARATOR_GROUP_COLORS["infomax"],
    "fastica": COMPARATOR_GROUP_COLORS["fastica"],
}

IMPL_LABELS: Final[Mapping[str, str]] = {
    "jamica": "jamica",
    "pamica": "pAMICA",
    "pyamica": "pyamica",
    "amica_python": "AMICA-Python",
    "fortran": "Fortran AMICA",
    "picard": "Picard",
    "infomax": "extended Infomax",
    "fastica": "FastICA",
}

PRECISION_LINESTYLES: Final[Mapping[str, str]] = {
    "float64": "-",
    "mixed": "--",
}

BACKEND_MARKERS: Final[Mapping[str, str]] = {
    "jax": "o",
    "numpy": "s",
}

_IMPL_ALIASES: Final[Mapping[str, str]] = {
    "jamica": "jamica",
    "jamica_fullbatch": "jamica",
    "jamica_mixed": "jamica",
    "jamica_mixed_fullbatch": "jamica",
    "jamica_numpy": "jamica",
    "jamica_numpy_mixed": "jamica",
    "amica": "jamica",
    "amica_python_jax": "jamica",
    "amica_python_jax_chunked": "jamica",
    "amica_python_jax_mixed": "jamica",
    "amica_python_jax_mixed_chunked": "jamica",
    "amica_python_numpy": "jamica",
    "amica_python_numpy_mixed": "jamica",
    "jax_gpu": "jamica",
    "jax_cpu": "jamica",
    "numpy_cpu": "jamica",
    "pamica": "pamica",
    "pamica_torch": "pamica",
    "pyamica": "pyamica",
    "pyamica_torch": "pyamica",
    "amica_python": "amica_python",
    "amica-python": "amica_python",
    "scott_huberty_torch": "amica_python",
    "scott_huberty_torch_daarem": "amica_python",
    "amica_python_daarem": "amica_python",
    "fortran": "fortran",
    "fortran_amica17": "fortran",
    "fortran amica": "fortran",
    "picard": "picard",
    "infomax": "infomax",
    "extended infomax": "infomax",
    "ext_infomax": "infomax",
    "fastica": "fastica",
}


def canonical_impl(key: str) -> str:
    """Map any runner/CSV implementation tag to one of the 8 canonical keys."""
    norm = key.strip().lower()
    if norm in _IMPL_ALIASES:
        return _IMPL_ALIASES[norm]
    for prefix, target in (
        ("amica_python_jax", "jamica"),
        ("amica_python_numpy", "jamica"),
        ("jamica", "jamica"),
        ("pamica", "pamica"),
        ("pyamica", "pyamica"),
        ("scott_huberty", "amica_python"),
        ("fortran", "fortran"),
        ("picard", "picard"),
        ("infomax", "infomax"),
        ("fastica", "fastica"),
    ):
        if norm.startswith(prefix):
            return target
    raise KeyError(f"Unknown implementation key: {key!r}")


def impl_color(key: str) -> str:
    """Explicit implementation hex colour (never uses matplotlib's cycler)."""
    return IMPL_COLORS[canonical_impl(key)]


def impl_label(key: str) -> str:
    """Canonical manuscript display label for an implementation."""
    return IMPL_LABELS[canonical_impl(key)]


def is_mixed_precision(key: str, *, dtype: str | None = None) -> bool:
    """Return True when the series represents mixed-precision compute."""
    d = "" if dtype is None else dtype.strip().lower()
    return d == "mixed" or "mixed" in key.strip().lower()


def precision_linestyle(key: str, *, dtype: str | None = None) -> str:
    """Solid ``'-'`` for float64, dashed ``'--'`` for mixed precision."""
    return PRECISION_LINESTYLES["mixed"] if is_mixed_precision(key, dtype=dtype) else PRECISION_LINESTYLES["float64"]


def backend_marker(key: str, *, backend: str | None = None) -> str:
    """``'o'`` for JAX (and default), ``'s'`` for NumPy."""
    b = "" if backend is None else backend.strip().lower()
    k = key.strip().lower()
    if b == "numpy" or "numpy" in k:
        return BACKEND_MARKERS["numpy"]
    return BACKEND_MARKERS["jax"]


def marker_face_kwargs(key: str, *, dtype: str | None = None) -> dict[str, object]:
    """Filled marker for float64; open white-filled marker with coloured edge for mixed."""
    col = impl_color(key)
    if is_mixed_precision(key, dtype=dtype):
        return {
            "markerfacecolor": SURFACE,
            "markeredgecolor": col,
            "markeredgewidth": 1.35,
        }
    return {
        "markerfacecolor": col,
        "markeredgecolor": col,
        "markeredgewidth": 0.9,
    }


def series_style(
    key: str,
    *,
    dtype: str | None = None,
    backend: str | None = None,
) -> dict[str, object]:
    """Return explicit ``{color, linestyle, marker, markerfacecolor, markeredgecolor, markeredgewidth, label}`` kwargs."""
    base_label = impl_label(key)
    k = key.strip().lower()
    b = "" if backend is None else backend.strip().lower()
    suffix_parts: list[str] = []
    if b == "numpy" or "numpy" in k:
        suffix_parts.append("NumPy")
    elif canonical_impl(key) == "jamica" and ("jax" in k or b == "jax"):
        suffix_parts.append("JAX")
    if is_mixed_precision(key, dtype=dtype):
        suffix_parts.append("mixed")
    label = f"{base_label} ({', '.join(suffix_parts)})" if suffix_parts else base_label
    return {
        "color": impl_color(key),
        "linestyle": precision_linestyle(key, dtype=dtype),
        "marker": backend_marker(key, backend=backend),
        **marker_face_kwargs(key, dtype=dtype),
        "label": label,
    }


def format_plain_decimal(val: float, _pos: int | None = None) -> str:
    """Format positive log-axis ticks as plain decimals (``0.03``, ``0.1``, ``1``, ``2``)."""
    if val <= 0 or not np.isfinite(val):
        return ""
    if val >= 100:
        return f"{val:.0f}"
    if val >= 1:
        return f"{val:g}"
    s = f"{val:.4f}".rstrip("0").rstrip(".")
    return s


def apply_plain_log_ticks(ax: Axes, axis: Literal["x", "y"] = "y", *, ticks: Sequence[float] | None = None) -> None:
    """Set plain-decimal tick labels on a log axis (never ``6 x 10^-2``)."""
    ax_obj = ax.yaxis if axis == "y" else ax.xaxis
    if ticks is not None:
        ax_obj.set_ticks(list(ticks))
    ax_obj.set_major_formatter(FuncFormatter(format_plain_decimal))
    ax_obj.set_minor_formatter(NullFormatter())
    ax.tick_params(axis=axis, which="both", length=0)


_PUBLICATION_RC: Final[dict[str, object]] = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
    "font.size": 9,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9,
    "savefig.dpi": SAVEFIG_DPI,
    "axes.linewidth": 0.8,
    "axes.edgecolor": INK,
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "lines.linewidth": 1.6,
    "lines.markersize": 4.5,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "figure.constrained_layout.use": True,
    "savefig.bbox": "tight",
    "savefig.transparent": False,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
}


@contextmanager
def apply_publication_style() -> Iterator[None]:
    """Scoped publication rcParams. Never leaks into the caller's session."""
    with plt.rc_context(_PUBLICATION_RC):
        yield


def figure_grid(
    n_rows: int = 1,
    n_cols: int = 1,
    *,
    width: Literal["single", "double"] | float = "double",
    panel_height_in: float = PANEL_HEIGHT_IN,
    width_ratios: Sequence[float] | None = None,
    height_ratios: Sequence[float] | None = None,
) -> tuple[Figure, np.ndarray]:
    """Create a styled figure and a 2-D ``(n_rows, n_cols)`` Axes array."""
    if isinstance(width, str):
        fig_width = WIDTH_DOUBLE_IN if width == "double" else WIDTH_SINGLE_IN
    else:
        fig_width = float(width)
    fig_height = panel_height_in * n_rows
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(fig_width, fig_height),
        squeeze=False,
        gridspec_kw={
            "width_ratios": width_ratios,
            "height_ratios": height_ratios,
        },
    )
    return fig, axes


def finish_axes(ax: Axes, grid_axis: Literal["x", "y", "both"] | None = None) -> None:
    """Apply publication spine/tick cleanup with optional faint reference grid."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(which="both", length=0)
    if grid_axis:
        ax.grid(axis=grid_axis, color="#D9DCE0", linewidth=0.5, alpha=0.8)
        ax.set_axisbelow(True)


def panel_title(ax: Axes, label: str, title: str, y: float = 1.04) -> None:
    """Place bold panel letter and title aligned above an axes in INK."""
    ax.text(
        0.0,
        y,
        label,
        transform=ax.transAxes,
        fontsize=PANEL_LETTER_PT,
        fontweight="bold",
        ha="left",
        va="bottom",
        color=INK,
    )
    ax.text(
        0.13,
        y,
        title,
        transform=ax.transAxes,
        fontsize=10.0,
        fontweight="bold",
        ha="left",
        va="bottom",
        color=INK,
    )


def panel_label(
    ax: Axes, letter: str, *, offset_points: tuple[float, float] = (-26.0, 8.0)
) -> None:
    """Stamp a bold panel letter (A, B, C...) cleanly above the axes' top-left."""
    ax.annotate(
        letter,
        xy=(0.0, 1.0),
        xycoords="axes fraction",
        xytext=offset_points,
        textcoords="offset points",
        fontsize=PANEL_LETTER_PT,
        fontweight="bold",
        va="bottom",
        ha="left",
        color=INK,
        annotation_clip=False,
    )


def save_figure_pair(fig: Figure, out_dir: Path, stem: str) -> tuple[Path, Path]:
    """Save both vector PDF and 400-dpi raster PNG using publication defaults."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / f"{stem}.pdf"
    png_path = out_dir / f"{stem}.png"
    fig.savefig(pdf_path, dpi=SAVEFIG_DPI, bbox_inches="tight", facecolor=SURFACE)
    fig.savefig(png_path, dpi=SAVEFIG_DPI, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return pdf_path, png_path
