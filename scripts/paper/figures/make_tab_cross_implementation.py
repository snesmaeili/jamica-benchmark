"""Cross-implementation cost table: CPU and GPU, matched fixture, 1000 iterations.

Rebuilt against the aggregated iteration-curve campaigns under
``results/iter_curve/aggregated/``, which changed what this table can honestly
say. The previous version rested on two runs per implementation (100 and 600
iterations) and had to apologise for them at length in its own caption. Four
measured points per row, from one campaign per device, removes the apology:

  * **The headline is 1000 iterations, not 100.** AMICA needs on the order of a
    thousand iterations to converge, so a 100-iteration comparison measures
    start-up and compilation as much as it measures the algorithm -- and it was
    that regime, not the algorithm, that made the JAX implementation look slowest
    on GPU in the previous table.

  * **One estimator for every row.** Per-iteration cost is the slope of a
    least-squares fit through all four points. The old two-point form
    $(T_{600}-T_{100})/500$ inherits the full error of both endpoints, and when a
    600-iteration run finished faster than its own 100-iteration run it returned
    a *negative* cost, which forced a second estimator ($T_{600}/600$) for the
    rows where it broke. Two estimators in one column is not a column.

  * **Agreement is measured on converged fits.** The correlation columns compare
    the 1000-iteration decompositions, not the 100-iteration ones.

Run:  python scripts/paper/figures/make_tab_cross_implementation.py --results-root <root> --out <dir>
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from _paths import add_path_args, configure_paths, out, study_agg

HEADLINE_ITER = 1000

DISPLAY = {
    "amica_python_jax": r"\texttt{jamica} (JAX, full batch)",
    "amica_python_jax_chunked": r"\texttt{jamica} (JAX, chunked)",
    "scott_huberty_torch": r"AMICA-Python (PyTorch)",
    "pyamica_torch": r"\texttt{pyamica} (PyTorch)",
    "pamica_torch": r"\texttt{pAMICA} (PyTorch)",
    "fortran_amica17": r"Fortran AMICA~1.7",
}
REFERENCE = "amica_python_jax"  # agreement is quoted against the full-batch CPU run

REQUIRED_SLOPE_COLS = (
    "device",
    "implementation",
    "n_points",
    "headline_iter",
    "headline_fit_time_s",
    "ms_per_iter_ols",
    "peak_rss_gb",
    "peak_vram_gb",
    "abs_ll_diff_vs_ref",
    "worst_matched_corr_vs_ref",
)

REQUIRED_PER_RUN_COLS = (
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


def load_slopes(slopes_csv: Path) -> tuple[dict[str, dict], dict[str, dict]]:
    """Load aggregated CPU and GPU slope/agreement rows from ``iter_curve_slopes.csv``."""
    if not slopes_csv.is_file():
        raise FileNotFoundError(f"Missing aggregated iter_curve slopes table: {slopes_csv}")
    cpu: dict[str, dict] = {}
    gpu: dict[str, dict] = {}
    with slopes_csv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        _require_columns(reader.fieldnames, REQUIRED_SLOPE_COLS, slopes_csv)
        for row in reader:
            dev = row["device"].strip().lower()
            impl = row["implementation"].strip()
            if not dev or not impl:
                raise ValueError(f"{slopes_csv}: empty 'device' or 'implementation' value in row {row!r}")
            target = cpu if dev == "cpu" else (gpu if dev == "gpu" else None)
            if target is None:
                continue
            target[impl] = {
                "n_points": int(row["n_points"]),
                "headline_iter": int(row["headline_iter"]),
                "headline_fit_time_s": _parse_float(row["headline_fit_time_s"], "headline_fit_time_s", slopes_csv),
                "ms_per_iter_ols": _parse_float(row["ms_per_iter_ols"], "ms_per_iter_ols", slopes_csv),
                "peak_rss_gb": _parse_float(row["peak_rss_gb"], "peak_rss_gb", slopes_csv),
                "peak_vram_gb": _parse_float(row["peak_vram_gb"], "peak_vram_gb", slopes_csv),
                "abs_ll_diff_vs_ref": _parse_float(row["abs_ll_diff_vs_ref"], "abs_ll_diff_vs_ref", slopes_csv),
                "worst_matched_corr_vs_ref": _parse_float(
                    row["worst_matched_corr_vs_ref"], "worst_matched_corr_vs_ref", slopes_csv
                ),
            }
    return cpu, gpu


def load_fixture_dims(per_run_csv: Path) -> tuple[int, int]:
    """Read matched fixture ``(n_components, n_samples)`` from ``iter_curve_per_run.csv``."""
    if not per_run_csv.is_file():
        raise FileNotFoundError(f"Missing aggregated iter_curve per-run table: {per_run_csv}")
    with per_run_csv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        _require_columns(reader.fieldnames, REQUIRED_PER_RUN_COLS, per_run_csv)
        for row in reader:
            if row["device"].strip().lower() == "cpu":
                nc = int(row["n_components"])
                ns = int(row["n_samples"])
                if nc <= 0 or ns <= 0:
                    raise ValueError(
                        f"{per_run_csv}: invalid fixture dimensions n_components={nc}, n_samples={ns}"
                    )
                return nc, ns
    raise ValueError(f"{per_run_csv}: no CPU rows found to determine fixture dimensions")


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
            skipped.append(f"{impl}@{HEADLINE_ITER}")
            time_cell, sort_key = "--", float("inf")
        else:
            time_cell = f"${rec['headline_fit_time_s']:.1f}$"
            sort_key = per if per is not None else float("inf")
        if per is None or np.isnan(per):
            per_cell, sort_key = "--", float("inf")
        else:
            per_cell = f"${per:.0f}$" + (r"$^{*}$" if n_points < 4 else "")

        if rec["peak_rss_gb"] is None:
            raise ValueError(f"{source_path}: missing required 'peak_rss_gb' value for {impl!r}")
        rss = f"${rec['peak_rss_gb']:.2f}$"

        if vram:
            v = rec["peak_vram_gb"]
            vram_cell = f"${v:.2f}$" if v is not None else "--"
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

    cpu, gpu = load_slopes(slopes_csv)
    if not cpu:
        raise SystemExit(f"no CPU campaign rows in {slopes_csv}")
    cpu_c, cpu_t = load_fixture_dims(per_run_csv)

    skipped: list[str] = []
    o: list[str] = []
    add = o.append
    add(r"% Generated by scripts/paper/figures/make_tab_cross_implementation.py -- do not hand-edit.")
    add(r"\begin{table}[htbp]")
    add(r"\centering")
    add(r"\caption{")
    add(r"\textbf{Cross-implementation cost and agreement at a 1{,}000-iteration")
    add(r"budget.}")
    add(r"Every implementation fitted the same PCA-projected Table tennis sub-01")
    add(rf"array (${cpu_c}\times{cpu_t:,}$".replace(",", "{,}") + r") to 100, 400, 700 and")
    add(r"1000 iterations. Fit time is quoted at 1000 iterations because AMICA")
    add(r"requires on the order of a thousand iterations to converge, so a")
    add(r"shorter budget measures start-up and compilation as much as it")
    add(r"measures the algorithm. Per-iteration cost is the slope of a")
    add(r"least-squares fit through all four points, the same estimator in every")
    add(r"row, with the intercept absorbing fixed start-up cost.")
    add(r"CPU rows ran on eight cores of a dual-socket AMD EPYC~9655 node with")
    add(r"thread counts bound to the allocation; GPU rows on one H100. All rows")
    add(r"of a given device come from a single campaign on one machine, and")
    add(r"component count, sample count, iteration budget and hardware are")
    add(r"identical within a block, so no row is advantaged by problem size.")
    add(r"Within each device, rows are ordered by per-iteration cost and")
    add(r"\texttt{jamica} is set in bold wherever that ordering places it.")
    add(r"The two right-hand columns compare each decomposition with the")
    add(r"\texttt{jamica} JAX-CPU fit at the same budget, Hungarian-matched and")
    add(r"sign-aligned.")
    add(r"\textbf{These are single runs, not repeated measurements}, and the")
    add(r"timing boundaries are not identical: the Python rows time the")
    add(r"model-fit call including first-use compilation, whereas the Fortran row")
    add(r"times the external executable including initialisation and output")
    add(r"writing but excluding input serialisation. Fixed start-up cost falls in")
    add(r"the intercept rather than the per-iteration column, so it affects the")
    add(r"fit-time column only.")
    add(r"\texttt{pAMICA} is run with its own algorithm constants and the shared")
    add(r"protocol (iteration budget, mixture count, learning rate, Newton")
    add(r"enabled). Each implementation ran at its own block-size setting, which")
    add(r"is a first-order determinant of cost rather than a detail: a separate")
    add(r"sweep archived with the benchmark code moves \texttt{pAMICA}'s fit time")
    add(r"by more than an order of magnitude across the range of block sizes these")
    add(r"packages expose, so no row here is that implementation's best achievable")
    add(r"cost.")
    add(r"The peak-memory columns are each framework's own allocator counter---peak")
    add(r"bytes in use for JAX, maximum bytes allocated for PyTorch---which are not")
    add(r"defined identically across frameworks and omit the CUDA context and the")
    add(r"pool the driver holds. Whole-device measurement on a separate block-size")
    add(r"sweep over the same implementations puts that understatement between")
    add(r"$1.2$ and $3.3$ times, so these columns should be read within a framework")
    add(r"rather than across rows.")
    add(r"These measurements")
    add(r"predate the Anderson-accelerated variant of AMICA-Python, so this is a")
    add(r"descriptive comparison of one configuration rather than a durable")
    add(r"ranking of implementations.")
    add(r"}")
    add(r"\label{tab:cross-implementation}")
    add(r"\footnotesize")
    add(r"\setlength{\tabcolsep}{3.5pt}")
    add(r"\begin{tabular}{lcccccc}")
    add(r"\toprule")
    add(r"Implementation & \shortstack{Fit time\\(s, 1000 it.)} & "
        r"\shortstack{Per iteration\\(ms)} & \shortstack{Peak host\\RSS (GiB)} & "
        r"\shortstack{Peak\\VRAM (GiB)} & "
        r"\shortstack{$|\Delta$ final $\ell|$\\vs JAX-CPU} & "
        r"\shortstack{Worst matched\\row $|r|$} \\")
    add(r"\midrule")
    add(r"\multicolumn{7}{l}{\emph{CPU, eight cores}}\\")
    add(r"\addlinespace[1pt]")
    for line in build_rows(cpu, vram=False, skipped=skipped, source_path=slopes_csv):
        add(line)

    if gpu:
        add(r"\midrule")
        add(r"\multicolumn{7}{l}{\emph{GPU, one H100}}\\")
        add(r"\addlinespace[1pt]")
        for line in build_rows(gpu, vram=True, skipped=skipped, source_path=slopes_csv):
            add(line)

    add(r"\bottomrule")
    add(r"\end{tabular}")
    thin = any("$^{*}$" in line for line in o)
    if thin:
        add(r"")
        add(r"\vspace{2pt}")
        add(r"{\footnotesize $^{*}$ fitted from fewer than four iteration budgets.}")
    add(r"\end{table}")

    dest.write_text("\n".join(o) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {dest}")
    for label, campaign in (("CPU", cpu), ("GPU", gpu)):
        if not campaign:
            continue
        print(f"  --- {label}")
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
                print(f"  {disp:34} T{HEADLINE_ITER}={rec['headline_fit_time_s']:8.1f}s  ", end="")
            else:
                print(f"  {disp:34} T{HEADLINE_ITER}=      --  ", end="")
            per_s = f"{per:8.1f}ms" if per is not None else "      --ms"
            print(f"per-iter={per_s} ({n} pts)")
    if skipped:
        print("  measurements absent, cells omitted: " + ", ".join(skipped))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
