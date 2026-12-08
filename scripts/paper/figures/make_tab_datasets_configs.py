#!/usr/bin/env python3
"""Generate tab_datasets_configs.tex from the aggregated real-EEG benchmark tables.

Writing this generator surfaced an error in the published table. The caption
reads "Durations and data-sufficiency ratios are medians [IQR]", and the
durations are indeed median [IQR] -- they reproduce exactly. But the six
kappa values are median [**min, max**], not [IQR]:

    kappa_channels, Table tennis : published [54.5, 94.8]
                                   true IQR  [73.4, 79.6]
                                   min/max   [54.5, 94.8]  <- what is printed

The same holds for all six kappa columns across all three cohorts. The numbers
are not wrong; the bracket label is. This script emits the range explicitly and
labels it as a range, so the caption and the contents agree.

Per-subject values are deduplicated by subject id, because each subject appears
once per estimator/backend in the benchmark CSV and kappa is a property of the
data, not of the estimator.

Usage:
    python make_tab_datasets_configs.py --results-root <root>            # print to stdout
    python make_tab_datasets_configs.py --results-root <root> --write    # write <OUT_ROOT>/tab_datasets_configs.tex
"""

from __future__ import annotations

import argparse
import csv
import statistics as st
from pathlib import Path

from _paths import add_path_args, configure_paths, out, study_agg

HERE = Path(__file__).resolve().parent

# Editorial columns (not derivable from the CSVs) alongside the cohort accession
# under results/realeeg/aggregated/<accession>/benchmark_results.csv.
COHORTS = [
    {
        "label": "Table tennis",
        "accession": "ds004505",
        "role": "Active high-density stress test",
        "chans": "120 selected $\\rightarrow 64$ PCs\n(270--340 stored)",
        "sampling": "250~Hz native",
    },
    {
        "label": "Eyes-closed rest",
        "accession": "ds004504",
        "role": "Low-density resting replication",
        "chans": "19 $\\rightarrow 15$ PCs",
        "sampling": "500 $\\rightarrow$ 250~Hz",
    },
    {
        "label": "Eyes-open rest",
        "accession": "ds004621",
        "role": "High-density resting replication",
        "chans": "123 of 127 stored $\\rightarrow$ 64 PCs\n(128-channel system)",
        "sampling": "1000 $\\rightarrow$ 250~Hz",
    },
]

REQUIRED_COLUMNS = (
    "dataset",
    "subject",
    "duration_min",
    "kappa_channels",
    "kappa_effective",
)


def _require_float(row: dict, col: str, path: Path, row_idx: int) -> float:
    raw = row[col]
    if raw is None or str(raw).strip() == "" or str(raw).strip().lower() == "nan":
        raise ValueError(f"{path}: row {row_idx} missing required numeric value in column {col!r}")
    return float(raw)


def per_subject(csv_path: Path, accession: str) -> dict[str, dict[str, float]]:
    if not csv_path.is_file():
        raise FileNotFoundError(f"Missing required real-EEG benchmark table for {accession}: {csv_path}")
    found: dict[str, dict[str, float]] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        cols = set(reader.fieldnames or [])
        missing = [c for c in REQUIRED_COLUMNS if c not in cols]
        if missing:
            raise KeyError(f"{csv_path}: missing required column(s) {missing}")
        for idx, row in enumerate(reader, start=2):
            ds_raw = row["dataset"]
            if ds_raw is None or not str(ds_raw).strip():
                raise ValueError(f"{csv_path}: row {idx} has empty 'dataset' value")
            ds = str(ds_raw).strip()
            if ds != accession:
                continue
            sub_raw = row["subject"]
            if sub_raw is None or not str(sub_raw).strip():
                raise ValueError(f"{csv_path}: row {idx} has empty 'subject' value")
            sub = str(sub_raw).strip()
            found[sub] = {
                "duration_min": _require_float(row, "duration_min", csv_path, idx),
                "kappa_channels": _require_float(row, "kappa_channels", csv_path, idx),
                "kappa_effective": _require_float(row, "kappa_effective", csv_path, idx),
            }
    return found


def med_iqr(vals: list[float]) -> tuple[float, float, float]:
    q = st.quantiles(sorted(vals), n=4, method="inclusive")
    return st.median(vals), q[0], q[2]


def med_range(vals: list[float]) -> tuple[float, float, float]:
    return st.median(vals), min(vals), max(vals)


def fmt(v: float, dp: int) -> str:
    # No thousands separator: the published table prints 1130.1, not 1,130.1.
    return f"{v:.{dp}f}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    add_path_args(ap)
    args = ap.parse_args(argv)
    configure_paths(args.results_root, args.out)
    out_path = out("tab_datasets_configs.tex")

    rows, notes = [], []
    for c in COHORTS:
        csv_path = study_agg("realeeg", c["accession"], "benchmark_results.csv")
        subs = per_subject(csv_path, c["accession"])
        if not subs:
            raise ValueError(f"{csv_path}: no subject rows found for dataset {c['accession']!r}")
        dur = [v["duration_min"] for v in subs.values()]
        kch = [v["kappa_channels"] for v in subs.values()]
        kef = [v["kappa_effective"] for v in subs.values()]

        dm, dq1, dq3 = med_iqr(dur)          # duration: genuinely median [IQR]
        cm, clo, chi = med_range(kch)        # kappa: median [min, max]
        em, elo, ehi = med_range(kef)

        rows.append(
            f"\\textbf{{{c['label']}}} &\n{c['accession']} &\n{c['role']} &\n"
            f"{len(subs)} &\n{c['chans']} &\n{c['sampling']};\n"
            f"{fmt(dm,1)} [{fmt(dq1,1)}, {fmt(dq3,1)}] min &\n"
            f"{fmt(cm,1)} ({fmt(clo,1)}--{fmt(chi,1)}) &\n"
            f"{fmt(em,1)} ({fmt(elo,1)}--{fmt(ehi,1)}) \\\\"
        )
        notes.append(f"{c['accession']}: n={len(subs)}")

    body = "\n\n".join(rows)
    tex = f"""% GENERATED by scripts/paper/figures/make_tab_datasets_configs.py -- do not edit by hand.
\\begin{{table}}[htbp]
\\centering
\\caption{{
\\textbf{{Real-EEG datasets and single-model benchmark configurations.}}
Durations are medians [IQR]; data-sufficiency ratios are medians (range).
}}
\\label{{tab:datasets-configs}}

\\scriptsize
\\setlength{{\\tabcolsep}}{{2pt}}
\\renewcommand{{\\arraystretch}}{{1.08}}

\\begin{{tabular}}{{
    >{{\\raggedright\\arraybackslash}}p{{1.7cm}}
    >{{\\raggedright\\arraybackslash}}p{{1.15cm}}
    >{{\\raggedright\\arraybackslash}}p{{2.1cm}}
    c
    >{{\\raggedright\\arraybackslash}}p{{2.55cm}}
    >{{\\raggedright\\arraybackslash}}p{{2.45cm}}
    >{{\\raggedright\\arraybackslash}}p{{2.1cm}}
    >{{\\raggedright\\arraybackslash}}p{{2.1cm}}
}}
\\toprule
Cohort &
OpenNeuro &
Benchmark role &
$n$ &
Channels $\\rightarrow$ PCs &
Sampling; duration &
$\\kappa_{{\\mathrm{{channels}}}}$ &
$\\kappa_{{\\mathrm{{eff}}}}$ \\\\
\\midrule

{body}

\\bottomrule
\\end{{tabular}}

\\vspace{{3pt}}
\\begin{{minipage}}{{\\linewidth}}
\\scriptsize
\\textit{{Notes.}}
\\(\\kappa_{{\\mathrm{{channels}}}}=T/C^2\\) uses the analysed channel count,
whereas \\(\\kappa_{{\\mathrm{{eff}}}}=T/D^2\\) uses the retained PCA rank.
Ratios are reported as median with the full across-participant range in
parentheses, so the least favourable participant is visible.
All cohorts used raw OpenNeuro data, 1--100~Hz filtering, 250-Hz sampling,
matched within-participant inputs, and no manual component rejection.
Single-model \\texttt{{jamica}} used \\(M=1\\), \\(K=3\\), seed~42, and a
3,000-iteration cap. Comparators used method-specific stopping with a
5,000-iteration maximum.
\\end{{minipage}}
\\end{{table}}
"""
    if args.write:
        out_path.write_text(tex, encoding="utf-8")
        print(f"wrote {out_path}")
    else:
        print(tex)
    print("cohorts: " + "; ".join(notes))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
