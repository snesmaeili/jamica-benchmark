"""Cross-implementation cost table: CPU and GPU across recordings at 1,000 iterations.

Rebuilt against the aggregated iteration-curve campaigns under
``results/iter_curve/aggregated/`` (including ``itercurve`` and
``itercurve_extra`` across all benchmark cohorts). Emits one block per
``(dataset, subject)`` recording keyed strictly by ``(dataset, subject, device,
implementation)`` — failing closed if any required column or dimension is
missing.

Run:  python scripts/paper/figures/make_tab_cross_implementation.py --results-root <root> --out <dir>
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from _paths import add_path_args, configure_paths, out, study_agg

HEADLINE_ITER = 1000

# Exact cohort display names matching scripts/paper/figures/make_tab_datasets_configs.py (Decision 20)
DATASET_DISPLAY: dict[str, str] = {
    "ds004505": "Table tennis",
    "ds004504": "Eyes-closed rest",
    "ds004621": "Eyes-open rest",
}
DATASET_ORDER: tuple[str, ...] = ("ds004505", "ds004504", "ds004621")

DISPLAY = {
    "amica_python_jax": r"\texttt{jamica} (JAX, full batch, float64)",
    "amica_python_jax_chunked": r"\texttt{jamica} (JAX, chunked, float64)",
    "amica_python_jax_mixed": r"\texttt{jamica} (JAX, mixed)",
    "amica_python_numpy": r"\texttt{jamica} (NumPy, float64)",
    "amica_python_numpy_mixed": r"\texttt{jamica} (NumPy, mixed)",
    "scott_huberty_torch": r"AMICA-Python (PyTorch)",
    "pyamica_torch": r"\texttt{pyamica} (PyTorch)",
    "pamica_torch": r"\texttt{pAMICA} (PyTorch)",
    "fortran_amica17": r"Fortran AMICA~1.7",
}
REFERENCE = "amica_python_jax"  # agreement is quoted against the full-batch CPU run

REQUIRED_SLOPE_COLS = (
    "dataset",
    "subject",
    "device",
    "implementation",
    "n_points",
    "headline_iter",
    "headline_fit_time_s",
    "ms_per_iter_ols",
    "peak_rss_gb",
    "nvml_peak_vram_gb",
    "abs_ll_diff_vs_ref",
    "worst_matched_corr_vs_ref",
)

REQUIRED_PER_RUN_COLS = (
    "dataset",
    "subject",
    "device",
    "implementation",
    "n_components",
    "n_samples",
)


def _require_columns(fieldnames: list[str] | None, required: tuple[str, ...], path: Path) -> None:
    cols = set(fieldnames or [])
    missing = [c for c in required if c not in cols]
    if missing:
        raise KeyError(f"{path}: missing required column(s) {missing}")


def _parse_float(raw: str | None, col: str, path: Path) -> float | None:
    if raw is None:
        return None
    s = str(raw).strip()
    if s == "" or s.lower() == "nan":
        return None
    try:
        v = float(s)
    except ValueError as exc:
        raise ValueError(f"{path}: non-numeric value {raw!r} in column {col!r}") from exc
    return v if np.isfinite(v) else None


def _normalize_device(raw: str) -> str:
    dev = raw.strip().lower()
    if dev == "cuda" or dev.startswith("cuda:"):
        return "gpu"
    return dev


def _recording_sort_key(rec: tuple[str, str]) -> tuple[int, str, str]:
    ds, subj = rec
    rank = DATASET_ORDER.index(ds) if ds in DATASET_ORDER else len(DATASET_ORDER)
    return (rank, ds, subj)


def _dataset_display(dataset: str) -> str:
    if dataset not in DATASET_DISPLAY:
        raise KeyError(
            f"Unknown dataset accession {dataset!r}; expected one of {sorted(DATASET_DISPLAY)}"
        )
    return DATASET_DISPLAY[dataset]


def load_slopes(slopes_csv: Path) -> dict[tuple[str, str], dict[str, dict[str, dict]]]:
    """Load aggregated CPU/GPU slope rows keyed strictly by ``(dataset, subject)``."""
    if not slopes_csv.is_file():
        raise FileNotFoundError(f"Missing aggregated iter_curve slopes table: {slopes_csv}")
    records: dict[tuple[str, str], dict[str, dict[str, dict]]] = defaultdict(
        lambda: {"cpu": {}, "gpu": {}}
    )
    with slopes_csv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        _require_columns(reader.fieldnames, REQUIRED_SLOPE_COLS, slopes_csv)
        for idx, row in enumerate(reader, start=2):
            ds = str(row["dataset"] or "").strip()
            subj = str(row["subject"] or "").strip()
            dev = _normalize_device(str(row["device"] or ""))
            impl = str(row["implementation"] or "").strip()
            if not ds or not subj:
                raise ValueError(f"{slopes_csv}: row {idx} has empty 'dataset' or 'subject': {row!r}")
            if not dev or not impl:
                raise ValueError(f"{slopes_csv}: row {idx} has empty 'device' or 'implementation': {row!r}")
            if dev not in ("cpu", "gpu"):
                continue
            key = (ds, subj)
            if impl in records[key][dev]:
                raise ValueError(
                    f"{slopes_csv}: duplicate row for (dataset={ds!r}, subject={subj!r}, "
                    f"device={dev!r}, implementation={impl!r})"
                )
            records[key][dev][impl] = {
                "n_points": int(row["n_points"]),
                "headline_iter": int(row["headline_iter"]),
                "headline_fit_time_s": _parse_float(row["headline_fit_time_s"], "headline_fit_time_s", slopes_csv),
                "ms_per_iter_ols": _parse_float(row["ms_per_iter_ols"], "ms_per_iter_ols", slopes_csv),
                "peak_rss_gb": _parse_float(row["peak_rss_gb"], "peak_rss_gb", slopes_csv),
                "nvml_peak_vram_gb": _parse_float(row["nvml_peak_vram_gb"], "nvml_peak_vram_gb", slopes_csv),
                "abs_ll_diff_vs_ref": _parse_float(row["abs_ll_diff_vs_ref"], "abs_ll_diff_vs_ref", slopes_csv),
                "worst_matched_corr_vs_ref": _parse_float(
                    row["worst_matched_corr_vs_ref"], "worst_matched_corr_vs_ref", slopes_csv
                ),
            }
    return dict(records)


def load_fixture_dims(per_run_csv: Path) -> dict[tuple[str, str], tuple[int, int]]:
    """Read matched recording ``(n_components, n_samples)`` keyed by ``(dataset, subject)``."""
    if not per_run_csv.is_file():
        raise FileNotFoundError(f"Missing aggregated iter_curve per-run table: {per_run_csv}")
    dims: dict[tuple[str, str], tuple[int, int]] = {}
    with per_run_csv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        _require_columns(reader.fieldnames, REQUIRED_PER_RUN_COLS, per_run_csv)
        for idx, row in enumerate(reader, start=2):
            ds = str(row["dataset"] or "").strip()
            subj = str(row["subject"] or "").strip()
            if not ds or not subj:
                raise ValueError(f"{per_run_csv}: row {idx} has empty 'dataset' or 'subject': {row!r}")
            nc = int(row["n_components"])
            ns = int(row["n_samples"])
            if nc <= 0 or ns <= 0:
                raise ValueError(
                    f"{per_run_csv}: invalid recording dimensions for ({ds}, {subj}): "
                    f"n_components={nc}, n_samples={ns}"
                )
            key = (ds, subj)
            if key in dims and dims[key] != (nc, ns):
                raise ValueError(
                    f"{per_run_csv}: inconsistent dimensions for ({ds}, {subj}): "
                    f"{dims[key]} vs {(nc, ns)}"
                )
            dims[key] = (nc, ns)
    if not dims:
        raise ValueError(f"{per_run_csv}: no recording rows found to determine array dimensions")
    return dims


def sci(value: float, digits: int = 1) -> str:
    if value == 0:
        return "$0$"
    mantissa, exponent = f"{value:.{digits}e}".split("e")
    return rf"${mantissa}{{\times}}10^{{{int(exponent)}}}$"


def build_rows(
    rows_by_impl: dict[str, dict],
    *,
    vram: bool,
    skipped: list[str],
    source_path: Path,
    context_tag: str = "",
) -> list[str]:
    """Rows ordered by per-iteration cost, this package bolded wherever it lands."""
    built = []
    for impl, rec in rows_by_impl.items():
        if impl not in DISPLAY:
            continue
        n_points = rec["n_points"]
        per = rec["ms_per_iter_ols"]
        has_head = rec["headline_iter"] == HEADLINE_ITER and rec["headline_fit_time_s"] is not None
        if not has_head:
            tag = f"{context_tag}:" if context_tag else ""
            skipped.append(f"{tag}{impl}@{HEADLINE_ITER}")
            time_cell, sort_key = "--", float("inf")
        else:
            time_cell = f"${rec['headline_fit_time_s']:.1f}$"
            if per is not None and not np.isnan(per) and per >= 0:
                sort_key = per
            else:
                sort_key = rec["headline_fit_time_s"]
        if per is None or np.isnan(per):
            per_cell = "--"
        elif per < 0:
            per_cell = r"---$^{\dagger}$"
        else:
            per_cell = f"${per:.0f}$" + (r"$^{*}$" if n_points < 4 else "")

        if rec["peak_rss_gb"] is None:
            raise ValueError(f"{source_path}: missing required 'peak_rss_gb' value for {impl!r}")
        rss = f"${rec['peak_rss_gb']:.2f}$"

        if vram:
            v = rec["nvml_peak_vram_gb"]
            if v is None:
                raise ValueError(
                    f"{source_path}: missing required 'nvml_peak_vram_gb' value for GPU row "
                    f"{context_tag or 'gpu'}/{impl!r}"
                )
            vram_cell = f"${v:.2f}$"
        else:
            vram_cell = "--"

        # The label only. Bolding a row's numbers would put a thumb on the
        # comparison the table exists to make.
        label = DISPLAY[impl]
        if impl.startswith("amica_python_"):
            label = rf"\textbf{{{label}}}"

        abs_ll = rec["abs_ll_diff_vs_ref"]
        worst_r = rec["worst_matched_corr_vs_ref"]
        if abs_ll is None or worst_r is None:
            agree_cells = "-- & --"
        else:
            agree_cells = f"{sci(abs_ll)} & ${worst_r:.4f}$"
        built.append((
            sort_key,
            f"{label} & {time_cell} & {per_cell} & {rss} & {vram_cell} & {agree_cells} \\\\",
        ))
    built.sort(key=lambda b: b[0])
    return [line for _, line in built]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    add_path_args(ap)
    args, _ = ap.parse_known_args(argv)
    configure_paths(args.results_root, args.out)

    slopes_csv = study_agg("iter_curve", "iter_curve_slopes.csv")
    per_run_csv = study_agg("iter_curve", "iter_curve_per_run.csv")
    dest = out("tab_cross_implementation.tex")

    by_recording = load_slopes(slopes_csv)
    if not by_recording:
        raise SystemExit(f"no campaign rows in {slopes_csv}")
    dims_by_recording = load_fixture_dims(per_run_csv)

    ordered_recordings = sorted(by_recording.keys(), key=_recording_sort_key)
    for rec_key in ordered_recordings:
        if rec_key not in dims_by_recording:
            raise KeyError(
                f"{per_run_csv}: missing dimensions for recording {rec_key!r} present in {slopes_csv}"
            )
        _dataset_display(rec_key[0])  # fail closed on unknown accession

    skipped: list[str] = []
    o: list[str] = []
    add = o.append
    add(r"% Generated by scripts/paper/figures/make_tab_cross_implementation.py -- do not hand-edit.")
    add(r"\begin{table}[htbp]")
    add(r"\centering")
    add(r"\caption{")
    add(r"\textbf{Cross-implementation cost and agreement across recordings at a 1{,}000-iteration")
    add(r"budget.}")
    add(r"Each recording block compares implementations fitted to the same")
    add(r"PCA-projected EEG array (dimensions listed in each block header) across")
    add(r"100, 400, 700 and 1{,}000 iterations. Fit time is quoted at 1{,}000")
    add(r"iterations because AMICA requires on the order of a thousand iterations")
    add(r"to converge, so a shorter budget measures start-up and compilation as")
    add(r"much as it measures the algorithm. Per-iteration cost is the slope of a")
    add(r"least-squares fit through all four points, the same estimator in every")
    add(r"row, with the intercept absorbing fixed start-up cost.")
    add(r"CPU rows ran on eight cores of a dual-socket AMD EPYC~9655 node with")
    add(r"thread counts bound to the allocation; GPU rows on one H100. Within each")
    add(r"recording and device block, component count, sample count, iteration")
    add(r"budget and hardware are identical across rows, ordered by per-iteration")
    add(r"cost with \texttt{jamica} set in bold wherever that ordering places it.")
    add(r"The two right-hand columns compare each decomposition with the")
    add(r"\texttt{jamica} JAX-CPU fit on the same recording at the same budget,")
    add(r"Hungarian-matched and sign-aligned.")
    add(r"Timing boundaries are not identical across languages: the Python rows")
    add(r"time the model-fit call including first-use compilation, whereas the")
    add(r"Fortran row times the external executable including initialisation and")
    add(r"output writing but excluding input serialisation. Fixed start-up cost")
    add(r"falls in the intercept rather than the per-iteration column, so it")
    add(r"affects the fit-time column only.")
    add(r"\texttt{pAMICA} is run with its own algorithm constants and the shared")
    add(r"protocol (iteration budget, mixture count, learning rate, Newton")
    add(r"enabled). Each implementation ran at its own block-size setting, which")
    add(r"is a first-order determinant of cost rather than a detail: a separate")
    add(r"sweep archived with the benchmark code moves \texttt{pAMICA}'s fit time")
    add(r"by more than an order of magnitude across the range of block sizes these")
    add(r"packages expose, so no row here is that implementation's best achievable")
    add(r"cost.")
    add(r"Peak GPU memory is whole-device NVML usage sampled at 50~ms (median")
    add(r"across seeds at 1{,}000 iterations), reported identically across")
    add(r"frameworks.")
    add(r"These measurements predate the Anderson-accelerated variant of")
    add(r"AMICA-Python, so this is a descriptive comparison of one configuration")
    add(r"rather than a durable ranking of implementations.")
    add(r"}")
    add(r"\label{tab:cross-implementation}")
    add(r"\footnotesize")
    add(r"\setlength{\tabcolsep}{3.5pt}")
    add(r"\begin{tabular}{lcccccc}")
    add(r"\toprule")
    add(r"Implementation & \shortstack{Fit time\\(s, 1000 it.)} & "
        r"\shortstack{Per iteration\\(ms)} & \shortstack{Peak host\\RSS (GiB)} & "
        r"\shortstack{Peak GPU memory,\\NVML (GiB)} & "
        r"\shortstack{$|\Delta$ final $\ell|$\\vs JAX-CPU} & "
        r"\shortstack{Worst matched\\row $|r|$} \\")

    for rec_idx, rec_key in enumerate(ordered_recordings):
        ds, subj = rec_key
        ds_label = _dataset_display(ds)
        nc, ns = dims_by_recording[rec_key]
        dim_tex = rf"${nc}\times{ns:,}$".replace(",", "{,}")
        cpu = by_recording[rec_key]["cpu"]
        gpu = by_recording[rec_key]["gpu"]
        if not cpu and not gpu:
            continue

        add(r"\midrule")
        if cpu:
            add(
                rf"\multicolumn{{7}}{{l}}{{\textbf{{{ds_label}}} (\texttt{{{subj}}}, {dim_tex}) --- "
                r"\emph{CPU, eight cores}}\\"
            )
            add(r"\addlinespace[1pt]")
            for line in build_rows(
                cpu, vram=False, skipped=skipped, source_path=slopes_csv, context_tag=f"{ds}/{subj}/cpu"
            ):
                add(line)
        if gpu:
            if cpu:
                add(r"\addlinespace[3pt]")
            add(
                rf"\multicolumn{{7}}{{l}}{{\textbf{{{ds_label}}} (\texttt{{{subj}}}, {dim_tex}) --- "
                r"\emph{GPU, one H100}}\\"
            )
            add(r"\addlinespace[1pt]")
            for line in build_rows(
                gpu, vram=True, skipped=skipped, source_path=slopes_csv, context_tag=f"{ds}/{subj}/gpu"
            ):
                add(line)

    add(r"\bottomrule")
    add(r"\end{tabular}")
    thin = any("$^{*}$" in line for line in o)
    neg_slope = any(r"$^{\dagger}$" in line for line in o)
    notes: list[str] = []
    if thin:
        notes.append(r"$^{*}$ fitted from fewer than four iteration budgets.")
    if neg_slope:
        notes.append(
            r"$^{\dagger}$ omitted where first-use compilation variability exceeds the "
            r"100--1{,}000-iteration runtime increment, yielding a negative OLS slope."
        )
    if notes:
        add(r"")
        add(r"\vspace{2pt}")
        add(r"{\footnotesize " + " ".join(notes) + r"}")
    add(r"\end{table}")

    dest.write_text("\n".join(o) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {dest}")
    for rec_key in ordered_recordings:
        ds, subj = rec_key
        ds_label = _dataset_display(ds)
        for label, campaign in (("CPU", by_recording[rec_key]["cpu"]), ("GPU", by_recording[rec_key]["gpu"])):
            if not campaign:
                continue
            print(f"  --- {ds_label} ({ds} {subj}) {label}")
            for impl, rec in sorted(
                campaign.items(),
                key=lambda kv: (
                    kv[1]["ms_per_iter_ols"] if kv[1]["ms_per_iter_ols"] is not None else float("inf")
                ),
            ):
                per = rec["ms_per_iter_ols"]
                n = rec["n_points"]
                has_head = rec["headline_iter"] == HEADLINE_ITER and rec["headline_fit_time_s"] is not None
                disp = DISPLAY[impl] if impl in DISPLAY else impl
                if has_head:
                    print(f"  {disp:40} T{HEADLINE_ITER}={rec['headline_fit_time_s']:8.1f}s  ", end="")
                else:
                    print(f"  {disp:40} T{HEADLINE_ITER}=      --  ", end="")
                per_s = f"{per:8.1f}ms" if per is not None else "      --ms"
                print(f"per-iter={per_s} ({n} pts)")
    if skipped:
        print("  measurements absent, cells omitted: " + ", ".join(skipped))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
