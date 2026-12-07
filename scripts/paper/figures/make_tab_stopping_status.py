"""Generate the stopping-status table (YOR15) from the archived run manifests.

Reports stopping status (criterion, iteration cap, median completed iterations,
and count reaching the cap) for every estimator and dataset side by side, with
the caption summary derived directly from the archived counts.

Run from figures/src/:  python make_tab_stopping_status.py
"""
from __future__ import annotations

import csv
import statistics
from pathlib import Path

from _paths import add_path_args, configure_paths, study_agg

DATASET_DISPLAY = {
    "ds004505": "Table tennis",
    "ds004504": "Eyes-closed rest",
    "ds004621": "Eyes-open rest",
}

# Rule wording is taken verbatim from the archived convergence-sensitivity
# record so the table cannot describe a criterion the runs did not use.
RULES = {
    "AMICA-Python (JAX-GPU)": (r"\texttt{jamica} (JAX-GPU)",
        r"\texttt{min\_dll} with consecutive-increment rule", r"$10^{-9}$"),
    "AMICA-Python (JAX-CPU)": (r"\texttt{jamica} (JAX-CPU)",
        r"\texttt{min\_dll} with consecutive-increment rule", r"$10^{-9}$"),
    "AMICA-Python (NumPy-CPU)": (r"\texttt{jamica} (NumPy-CPU)",
        r"\texttt{min\_dll} with consecutive-increment rule", r"$10^{-9}$"),
    "Picard": ("Picard", "gradient tolerance", r"$10^{-6}$"),
    "Infomax": ("Extended Infomax",
                "weight change and small-angle criteria", r"$10^{-7}$"),
    "FastICA": ("FastICA", "unmixing convergence tolerance", r"$10^{-6}$"),
}
ORDER = ["AMICA-Python (JAX-GPU)", "AMICA-Python (JAX-CPU)",
         "AMICA-Python (NumPy-CPU)", "Picard", "Infomax", "FastICA"]


REQUIRED_COLUMNS = ("method", "n_iter_actual", "max_iter", "converged_before_cap")


def _summarise_rows(rows: list[dict], source: Path) -> dict[str, dict]:
    by: dict[str, list[dict]] = {}
    for r in rows:
        by.setdefault(r["method"], []).append(r)
    out = {}
    for method, rs in by.items():
        iters = [int(float(r["n_iter_actual"])) for r in rs
                 if r["n_iter_actual"] not in (None, "", "nan")]
        caps = {int(float(r["max_iter"])) for r in rs if r["max_iter"] not in (None, "", "nan")}
        at_cap = sum(1 for r in rs
                     if str(r["converged_before_cap"]).lower() in ("false", "0"))
        out[method] = {
            "n": len(rs),
            "median_iter": int(statistics.median(iters)) if iters else None,
            "cap": sorted(caps)[0] if caps else None,
            "at_cap": at_cap,
        }
    return out


def _read_checked_csv(path: Path, required: tuple[str, ...]) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        cols = set(reader.fieldnames or [])
        missing = [c for c in required if c not in cols]
        if missing:
            raise KeyError(f"{path}: missing required column(s) {missing}")
        return list(reader)


def summarise(path: Path) -> dict[str, dict]:
    return _summarise_rows(_read_checked_csv(path, REQUIRED_COLUMNS), path)


def _load_stopping_by_dataset() -> dict[str, dict[str, dict]]:
    agg = study_agg("realeeg")
    out: dict[str, dict[str, dict]] = {}
    for ds in ("ds004505", "ds004504", "ds004621"):
        p = agg / ds / "benchmark_results.csv"
        if p.is_file():
            out[ds] = summarise(p)
    if out:
        return out
    unified = agg / "benchmark_results.csv"
    if unified.is_file():
        all_rows = _read_checked_csv(unified, ("dataset",) + REQUIRED_COLUMNS)
        by_ds: dict[str, list[dict]] = {}
        for idx, r in enumerate(all_rows, start=2):
            ds_raw = r["dataset"]
            if ds_raw is None or not str(ds_raw).strip():
                raise ValueError(f"{unified}: row {idx} has empty 'dataset' value")
            by_ds.setdefault(str(ds_raw).strip(), []).append(r)
        return {ds: _summarise_rows(rs, unified) for ds, rs in by_ds.items()}
    raise FileNotFoundError(f"No benchmark_results.csv under {agg}")


def main(argv: list[str] | None = None) -> None:
    import argparse
    ap = argparse.ArgumentParser()
    add_path_args(ap)
    args, _ = ap.parse_known_args(argv)
    _, out_root = configure_paths(args.results_root, args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    dest = out_root / "tab_stopping_status.tex"
    data = _load_stopping_by_dataset()

    ds_order = [ds for ds in ("ds004505", "ds004504", "ds004621") if ds in data]

    def _agg_method(method_key: str) -> tuple[int, int, list[int]]:
        at_cap_sum = 0
        n_sum = 0
        meds: list[int] = []
        for ds in ds_order:
            s = data[ds].get(method_key)
            if s:
                at_cap_sum += s["at_cap"]
                n_sum += s["n"]
                if s["median_iter"] is not None:
                    meds.append(s["median_iter"])
        return at_cap_sum, n_sum, meds

    j_cap, j_tot, _ = _agg_method("AMICA-Python (JAX-GPU)")
    p_cap, p_tot, _ = _agg_method("Picard")
    i_cap, i_tot, i_meds = _agg_method("Infomax")
    f_cap, f_tot, _ = _agg_method("FastICA")
    comp_cap = p_cap + i_cap + f_cap
    comp_tot = p_tot + i_tot + f_tot
    i_med_str = "/".join(str(m) for m in i_meds) if i_meds else "--"

    out_lines: list[str] = []
    add = out_lines.append
    add(r"% Generated by scripts/paper/figures/make_tab_stopping_status.py -- do not hand-edit.")
    add(r"\begin{table}[htbp]")
    add(r"\centering")
    add(r"\caption{")
    add(r"\textbf{Stopping status for every estimator and dataset.} ``Reached")
    add(r"cap'' counts fits that stopped because the iteration budget was")
    add(r"exhausted rather than because the configured criterion was satisfied.")
    add(r"\texttt{jamica} and the comparators were run under different budgets")
    add(r"(3{,}000 and 5{,}000 iterations respectively), so the counts describe each")
    add(r"estimator against its own configuration and are not a convergence")
    add(r"ranking. Across all datasets, \texttt{jamica} (JAX-GPU) reached its")
    add(rf"3{{,}}000-iteration cap in {j_cap}/{j_tot} fits, whereas Picard ({p_cap}/{p_tot}),")
    add(rf"extended Infomax ({i_cap}/{i_tot}; cohort medians {i_med_str} iterations),")
    add(rf"and FastICA ({f_cap}/{f_tot}) satisfied their stopping criteria before")
    add(rf"the 5{{,}}000-iteration cap in {comp_tot - comp_cap}/{comp_tot} comparator fits.")
    add(r"Reported decompositions are therefore fixed-budget results for")
    add(r"\texttt{jamica} and criterion-terminated results for Picard, extended")
    add(r"Infomax, and FastICA.")
    add(r"}")
    add(r"\label{tab:stopping-status}")
    add(r"\footnotesize")
    add(r"\setlength{\tabcolsep}{2.8pt}")
    add(r"\begin{tabular}{llccc}")
    add(r"\toprule")
    add(r"Method & Stopping criterion (tolerance) & \shortstack{Iteration\\cap} & "
        r"\shortstack{Median completed\\iterations} & \shortstack{Reached cap\\$n/N$} \\")

    for ds in ("ds004505", "ds004504", "ds004621"):
        if ds not in data:
            continue
        summary = data[ds]
        n_any = next(iter(summary.values()))["n"]
        add(r"\midrule")
        add(rf"\multicolumn{{5}}{{l}}{{\emph{{{DATASET_DISPLAY[ds]} "
            rf"($N={n_any}$ participants)}}}}\\")
        add(r"\addlinespace[1pt]")
        for method in ORDER:
            if method not in summary:
                continue
            display, rule, tol = RULES[method]
            s = summary[method]
            cap_str = f"${s['cap']:,}$" if s["cap"] is not None else "--"
            med_str = f"${s['median_iter']:,}$" if s["median_iter"] is not None else "--"
            add(f"{display} & {rule} ({tol}) & {cap_str} & "
                f"{med_str} & ${s['at_cap']}/{s['n']}$ \\\\"
                .replace(",", "{,}"))

    add(r"\bottomrule")
    add(r"\end{tabular}")
    add(r"\end{table}")

    dest.write_text("\n".join(out_lines) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {dest}")


if __name__ == "__main__":
    main()
