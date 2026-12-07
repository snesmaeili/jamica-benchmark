"""Synthetic known-source recovery table (v2 heterogeneous-mixture cohort).

Every number is recomputed from the aggregated v2 per-seed CSVs written by
``benchmark/mne_synthetic/aggregate_synthetic.py`` under:
  * ``results/synthetic_v2/aggregated/synthetic_v2_mixed/synthetic_results.csv``
  * ``results/synthetic_v2/aggregated/synthetic_v2_mixed_amica10k/synthetic_results.csv``

Fails closed if any required file or column is missing, or if any row has
``schema_version`` not equal to ``"v2"`` / ``"v2-*"`` (e.g. ``"v2-amica10k"``)
or a ``jamica_commit`` not starting with ``0820572``.

Run:  python scripts/paper/figures/make_tab_synthetic_recovery.py --results-root <root> --out <dir>
"""
from __future__ import annotations

import argparse
import csv
import statistics as st
from pathlib import Path

from _paths import add_path_args, configure_paths, out, study_agg

EXPECTED_SCHEMA_VERSION = "v2"
EXPECTED_JAMICA_COMMIT_PREFIX = "0820572"

ROOTS = {
    "3k": ("synthetic_v2_mixed", "synthetic_results.csv"),
    "10k": ("synthetic_v2_mixed_amica10k", "synthetic_results.csv"),
}
CONDITIONS = [
    ("clean", "clean"),
    ("noise", "noise"),
    ("noise_eog", "noise+EOG"),
    ("noise_ecg", "noise+ECG"),
    ("full", "full"),
]
# (column label, budget key, method_tag in synthetic_results.csv)
COLUMNS = [
    ("jamica@3k", "3k", "jax_gpu"),
    ("jamica@10k", "10k", "jax_gpu"),
    ("Picard", "3k", "picard"),
    ("extended Infomax", "3k", "infomax"),
    ("FastICA", "3k", "fastica"),
]
METRICS = [
    ("gt_r_topo_median", r"Matched topography $|r|$ (higher is better)", 3),
    ("gt_r_source_median", r"Matched-source time-course $|r|$ (higher is better)", 3),
    ("gt_amari_index", r"Amari index (lower is better)", 3),
    ("gt_mir_vs_truth_kbits_s", r"Planted-source MIR, kbits/s (higher is better)", 1),
]
REQUIRED_COLUMNS = (
    "schema_version",
    "jamica_commit",
    "condition",
    "method_tag",
    "gt_r_topo_median",
    "gt_r_source_median",
    "gt_amari_index",
    "gt_mir_vs_truth_kbits_s",
)


def _load_tables() -> dict[str, list[dict[str, str]]]:
    loaded: dict[str, list[dict[str, str]]] = {}
    missing_files: list[Path] = []
    paths = {key: study_agg("synthetic_v2", sub, fname) for key, (sub, fname) in ROOTS.items()}
    for p in paths.values():
        if not p.is_file():
            missing_files.append(p)
    if missing_files:
        detail = "\n".join(f"  ! {p}" for p in sorted(set(missing_files)))
        raise FileNotFoundError(
            f"Missing {len(set(missing_files))} synthetic v2 aggregated CSV(s):\n{detail}"
        )
    for key, p in paths.items():
        with p.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            cols = set(reader.fieldnames or [])
            missing_cols = [c for c in REQUIRED_COLUMNS if c not in cols]
            if missing_cols:
                raise KeyError(f"{p}: missing required column(s) {missing_cols}")
            rows = list(reader)
            if not rows:
                raise ValueError(f"{p}: synthetic v2 CSV has zero rows")
            for idx, row in enumerate(rows, start=2):
                sv = str(row["schema_version"] or "").strip()
                if not (sv == EXPECTED_SCHEMA_VERSION or sv.startswith(f"{EXPECTED_SCHEMA_VERSION}-")):
                    raise ValueError(
                        f"{p}: row {idx} has schema_version={sv!r}, "
                        f"expected {EXPECTED_SCHEMA_VERSION!r} or '{EXPECTED_SCHEMA_VERSION}-*'"
                    )
                jc = str(row["jamica_commit"] or "").strip()
                if not jc.startswith(EXPECTED_JAMICA_COMMIT_PREFIX):
                    raise ValueError(
                        f"{p}: row {idx} has jamica_commit={jc!r}, expected prefix {EXPECTED_JAMICA_COMMIT_PREFIX!r}"
                    )
            loaded[key] = rows
    return loaded


def collect(
    tables: dict[str, list[dict[str, str]]],
    budget: str,
    jkey: str,
    cond: str,
    metric: str,
) -> list[float]:
    vals = []
    for row in tables[budget]:
        if row["condition"].strip() != cond or row["method_tag"].strip() != jkey:
            continue
        raw = row[metric].strip()
        if raw and raw.lower() != "nan":
            vals.append(float(raw))
    return vals


def cell(vals: list[float], digits: int) -> str:
    """Median with interquartile range, or an em-dash when nothing is archived."""
    if not vals:
        return "--"
    med = st.median(vals)
    if len(vals) < 4:
        return f"${med:.{digits}f}$"
    q = st.quantiles(vals, n=4, method="inclusive")
    return f"${med:.{digits}f}$ (${q[2] - q[0]:.{digits}f}$)"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    add_path_args(ap)
    args, _ = ap.parse_known_args(argv)
    configure_paths(args.results_root, args.out)
    dest = out("tab_synthetic_recovery.tex")

    tables = _load_tables()
    seeds_3k = {
        str(r.get("seed", "")).strip()
        for r in tables["3k"]
        if str(r.get("seed", "")).strip()
    }
    n_seeds_label = f"{len(seeds_3k)} seeds" if seeds_3k else "all archived seeds"

    lines: list[str] = []
    add = lines.append
    add(r"% Generated by scripts/paper/figures/make_tab_synthetic_recovery.py -- do not hand-edit.")
    add(r"\begin{table}[htbp]")
    add(r"\centering")
    add(rf"\caption{{\textbf{{Known-source recovery in v2 heterogeneous-mixture simulation ({n_seeds_label}).}} Medians")
    add(r"with interquartile range in parentheses, recomputed from the archived")
    add(r"v2 per-seed fits (\texttt{jamica} commit \texttt{0820572}). \texttt{jamica} appears at")
    add(r"both iteration caps (3{,}000 and 10{,}000) and the comparators at their default")
    add(r"budgets across all five contamination conditions.}")
    add(r"\label{tab:synthetic-recovery}")
    add(r"\scriptsize")
    add(r"\setlength{\tabcolsep}{3.5pt}")
    add(r"\resizebox{\textwidth}{!}{%")
    add(r"\begin{tabular}{lccccc}")
    add(r"\toprule")
    add("Condition & " + " & ".join(c[0] for c in COLUMNS) + r" \\")

    n_cells = 0
    for metric, title, digits in METRICS:
        add(r"\midrule")
        add(r"\multicolumn{6}{l}{\emph{" + title + r"}}\\")
        for ckey, clabel in CONDITIONS:
            cells = []
            for _, budget, jkey in COLUMNS:
                vals = collect(tables, budget, jkey, ckey, metric)
                n_cells += bool(vals)
                cells.append(cell(vals, digits))
            add(f"{clabel} & " + " & ".join(cells) + r" \\")

    add(r"\bottomrule")
    add(r"\end{tabular}}")
    add(r"\end{table}")

    dest.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(
        f"wrote {dest}  ({n_cells} populated cells of "
        f"{len(METRICS) * len(CONDITIONS) * len(COLUMNS)})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
