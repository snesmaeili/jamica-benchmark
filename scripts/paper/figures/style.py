"""Shared palette, rcParams, and panel geometry for jamica manuscript figures.

Ported from ``meg-tokens/meg_tokens/reports/style.py`` with implementation-scoped
colours, precision-encoded line styles, and backend-encoded markers.

**Encoding rules (never rely on matplotlib's default cycler):**
  * **Colour = implementation** (8 implementations: ``jamica``, ``pAMICA``,
    ``pyamica``, ``AMICA-Python``, ``Fortran AMICA``, ``Picard``,
    ``extended Infomax``, ``FastICA``). Every series MUST request its colour
    explicitly via :func:`impl_color` or :func:`series_style`.
  * **Line style = precision** (``float64`` solid ``"-"``, ``mixed`` dashed ``"--"``).
  * **Marker = backend** (``JAX`` ``"o"``, ``NumPy`` ``"s"``).

Palette verification (light mode ``#ffffff``, ``--pairs all``, CIEDE2000 +
Machado 2009 protan/deutan/tritan CVD + WCAG 2.1 contrast):
  * All 8 implementations pass ``>= 3.0:1`` WCAG contrast on white (min ``3.19:1``).
  * Co-occurring AMICA-5 sweep/iter panel: min normal ``dE00 = 33.52``,
    protan ``17.52``, deutan ``21.85``, tritan ``9.43``.
  * Co-occurring ICA-4 real-EEG/synthetic panel: min normal ``dE00 = 32.23``,
    protan ``15.02``, deutan ``21.09``, tritan ``14.47``.
  * All-8 ``--pairs all``: min normal ``dE00 = 14.59``, protan ``9.66``,
    deutan ``5.60``, tritan ``7.58``.
"""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Final, Iterator, Literal, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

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

# ---------------------------------------------------------------------------
# Scoped implementation palette + precision/backend orthogonal encodings
# ---------------------------------------------------------------------------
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
    "jamica": "#257de0",        # royal blue (CR 4.13:1)
    "pamica": "#d97706",        # vivid amber-orange (CR 3.19:1)
    "pyamica": "#008f7a",       # teal-aqua (CR 4.03:1)
    "amica_python": "#9e1b32",  # deep crimson (CR 7.90:1)
    "fortran": "#0b0b0b",       # ink reference (CR 19.68:1)
    "picard": "#4c1d95",        # deep indigo-violet (CR 10.95:1)
    "infomax": "#15803d",       # forest green (CR 5.02:1)
    "fastica": "#d9468f",       # bright magenta-rose (CR 4.02:1)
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


def precision_linestyle(key: str, *, dtype: str | None = None) -> str:
    """Solid ``'-'`` for float64, dashed ``'--'`` for mixed precision."""
    d = (dtype or "").strip().lower()
    if d == "mixed" or "mixed" in key.strip().lower():
        return PRECISION_LINESTYLES["mixed"]
    return PRECISION_LINESTYLES["float64"]


def backend_marker(key: str, *, backend: str | None = None) -> str:
    """``'o'`` for JAX (and default), ``'s'`` for NumPy."""
    b = (backend or "").strip().lower()
    k = key.strip().lower()
    if b == "numpy" or "numpy" in k:
        return BACKEND_MARKERS["numpy"]
    return BACKEND_MARKERS["jax"]


def series_style(
    key: str,
    *,
    dtype: str | None = None,
    backend: str | None = None,
) -> dict[str, object]:
    """Return explicit ``{color, linestyle, marker, label}`` kwargs for matplotlib."""
    base_label = impl_label(key)
    k = key.strip().lower()
    suffix_parts: list[str] = []
    if (backend or "").strip().lower() == "numpy" or "numpy" in k:
        suffix_parts.append("NumPy")
    elif canonical_impl(key) == "jamica" and ("jax" in k or (backend or "").strip().lower() == "jax"):
        suffix_parts.append("JAX")
    if (dtype or "").strip().lower() == "mixed" or "mixed" in k:
        suffix_parts.append("mixed")
    label = f"{base_label} ({', '.join(suffix_parts)})" if suffix_parts else base_label
    return {
        "color": impl_color(key),
        "linestyle": precision_linestyle(key, dtype=dtype),
        "marker": backend_marker(key, backend=backend),
        "label": label,
    }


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
    "lines.markersize": 4,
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
