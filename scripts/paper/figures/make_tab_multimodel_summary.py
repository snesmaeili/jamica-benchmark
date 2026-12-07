#!/usr/bin/env python3
"""Generate tab_multimodel_summary.tex from the aggregated multi-model tables.

Definitions were recovered by reproducing the published table rather than
assumed, because two plausible ones disagree:

    N_eff(10), Table tennis   published            8.761
               perplexity  exp(-sum g log g)       8.761   <- this one
               inverse-Simpson  1 / sum(g^2)       8.072

All of dLL(2), dLL(5), dLL(10) and N_eff(10) reproduce to the published number
of digits for the Table tennis cohort under the perplexity definition.

dLL(M) is ll_final(M) - ll_final(1) per participant, then the cohort median.
The "missing or flagged" column is derived, not transcribed: participants whose
M-series has gaps or weight collapse are detected from ``multimodel_per_fit.csv``.

Usage:
    python make_tab_multimodel_summary.py --results-root <root>           # print
    python make_tab_multimodel_summary.py --results-root <root> --write   # write <OUT_ROOT>/tab_multimodel_summary.tex
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics as st
from pathlib import Path

from _paths import add_path_args, configure_paths, out, study_agg

HERE = Path(__file__).resolve().parent

M_COLUMNS = (2, 5, 10)
M_EXPECTED = tuple(range(1, 11))

COHORTS = [
    {"label": "Table tennis, 120 channels", "cohort": "mmbench_ds004505", "group": "real"},
    {"label": "Table tennis, 19 channels", "cohort": "mmbench_ds004505_ch19", "group": "real"},
    {"label": "Eyes-closed rest, 19 channels", "cohort": "mmbench_ds004504", "group": "real"},
    {"label": "Eyes-open rest, 127 channels", "cohort": "mmbench_ds004621", "group": "real"},
    {"label": "Table tennis phase surrogate", "cohort": "mmbench_ds004505_surr", "group": "surrogate"},
    {"label": "Eyes-closed rest phase surrogate", "cohort": "mmbench_ds004504_surr", "group": "surrogate"},
]

REQUIRED_PER_FIT_COLS = ("cohort", "subject", "M", "ll_final", "effective_models")

# A fit whose model weights collapse onto a single model has N_eff == 1 exactly.
# Verified against the published flag: eyes-closed sub-38 gives N_eff 1.000 at
# M=8 and M=10 (flagged) but 1.200 at M=7 and 2.550 at M=9 (not flagged).
COLLAPSE_NEFF = 1.01


def math_m(values) -> str:
    r"""Render an M list as inline math, e.g. \(M=8,10\).

    Built by concatenation rather than in an f-string: the manuscript uses
    \(...\) delimiters, and those braces and backslashes are painful to escape
    inside a format string.
    """
    return "\\(M=" + ",".join(str(v) for v in values) + "\\)"


def _strip_sub_prefix(subject: str) -> str:
    return subject.removeprefix("sub-")


def load_per_fit(csv_path: Path) -> dict[str, dict[str, dict[int, tuple[float, float]]]]:
    """Load ``cohort -> subject_id -> M -> (ll_final, effective_models)``."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"Missing aggregated multi-model per-fit CSV: {csv_path}")
    by_cohort: dict[str, dict[str, dict[int, tuple[float, float]]]] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        cols = set(reader.fieldnames or [])
        missing = [c for c in REQUIRED_PER_FIT_COLS if c not in cols]
        if missing:
            raise KeyError(f"{csv_path}: missing required column(s) {missing}")
        for idx, row in enumerate(reader, start=2):
            cohort = row["cohort"].strip()
            subj = _strip_sub_prefix(row["subject"].strip())
            if not cohort or not subj:
                raise ValueError(f"{csv_path}: row {idx} has empty 'cohort' or 'subject'")
            m_val = int(row["M"])
            ll_raw = row["ll_final"].strip()
            neff_raw = row["effective_models"].strip()
            if not ll_raw or not neff_raw:
                raise ValueError(
                    f"{csv_path}: row {idx} ({cohort} sub-{subj} M={m_val}) "
                    "missing 'll_final' or 'effective_models'"
                )
            by_cohort.setdefault(cohort, {}).setdefault(subj, {})[m_val] = (
                float(ll_raw),
                float(neff_raw),
            )
    return by_cohort


def summarise(subs: dict[str, dict[int, tuple[float, float]]]) -> dict | None:
    if not subs:
        return None
    dll: dict[int, list[float]] = {m: [] for m in M_COLUMNS}
    neffs: list[float] = []
    gaps: list[str] = []
    for s, by_m in sorted(subs.items()):
        missing = [m for m in M_EXPECTED if m not in by_m]
        if missing and missing != list(M_EXPECTED):
            gaps.append("sub-%s absent at %s" % (s, math_m(missing)))
        collapsed = [m for m in sorted(by_m) if by_m[m][1] < COLLAPSE_NEFF and m > 1]
        if collapsed:
            gaps.append("sub-%s weight collapse at %s" % (s, math_m(collapsed)))
        if 1 not in by_m:
            continue
        base = by_m[1][0]
        for m in M_COLUMNS:
            if m in by_m:
                dll[m].append(by_m[m][0] - base)
        if 10 in by_m:
            neffs.append(by_m[10][1])
    return {
        "n": len(subs),
        "dll": {m: (st.median(v) if v else float("nan")) for m, v in dll.items()},
        "neff": st.median(neffs) if neffs else float("nan"),
        "gaps": gaps,
    }


def synthetic_row(synth_json: Path) -> dict | None:
    """The stationary control: one archived seed, a different archive shape."""
    if not synth_json.is_file():
        return None
    d = json.loads(synth_json.read_text(encoding="utf-8"))
    if "delta_ll_stationary" not in d:
        raise KeyError(f"{synth_json}: missing required key 'delta_ll_stationary'")
    if "stationary" not in d:
        raise KeyError(f"{synth_json}: missing required key 'stationary'")
    dll_stat = d["delta_ll_stationary"]
    dll = {}
    for m in M_COLUMNS:
        if str(m) not in dll_stat or "delta" not in dll_stat[str(m)]:
            raise KeyError(f"{synth_json}: missing delta_ll_stationary[{str(m)!r}]['delta']")
        dll[m] = float(dll_stat[str(m)]["delta"])
    ten = [e for e in d["stationary"] if int(e["H"]) == 10]
    if not ten or "n_eff" not in ten[0]:
        raise KeyError(f"{synth_json}: missing stationary H=10 entry with 'n_eff'")
    return {"n": "1 seed", "dll": dll, "neff": float(ten[0]["n_eff"]), "gaps": []}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument(
        "--allow-missing",
        action="store_true",
        help="emit the table even if archive inputs are absent; "
             "each missing input silently drops a row",
    )
    add_path_args(ap)
    args = ap.parse_args(argv)
    configure_paths(args.results_root, args.out)

    per_fit_csv = study_agg("multimodel", "multimodel_per_fit.csv")
    synth_json = study_agg("multimodel", "synthetic", "seed0", "synthetic_summary.json")
    out_path = out("tab_multimodel_summary.tex")

    by_cohort = load_per_fit(per_fit_csv)

    rows: dict[str, list[str]] = {"real": [], "surrogate": []}
    missing_inputs: list[str] = []

    def emit(label: str, s: dict, group: str, dp: int) -> None:
        flag = "; ".join(s["gaps"]) if s["gaps"] else "None"
        rows[group].append(
            f"{label}\n& {s['n']}\n"
            + "".join(f"& {s['dll'][m]:.{dp}f}\n" for m in M_COLUMNS)
            + f"& {s['neff']:.3f}\n& {flag} \\\\"
        )
        print(
            f"  {label:34s} n={str(s['n']):>6s}  "
            + "  ".join(f"dLL({m})={s['dll'][m]:.{dp}f}" for m in M_COLUMNS)
            + f"  Neff={s['neff']:.3f}  flags={flag}"
        )

    for c in COHORTS:
        s = summarise(by_cohort.get(c["cohort"], {}))
        if s is None:
            missing_inputs.append(f"{per_fit_csv} (cohort={c['cohort']})")
            continue
        # Published precision differs by magnitude: real cohorts print 5 dp,
        # surrogate and synthetic rows print 6 (0.000019 would render 0.00002).
        emit(c["label"], s, c["group"], 5 if c["group"] == "real" else 6)

    syn = synthetic_row(synth_json)
    if syn:
        emit("Synthetic stationary control", syn, "surrogate", 6)
    else:
        missing_inputs.append(str(synth_json))

    if missing_inputs:
        detail = "\n".join(f"  ! {d}" for d in missing_inputs)
        if not args.allow_missing:
            raise SystemExit(
                f"refusing to write {out_path.name}: {len(missing_inputs)} archive "
                f"input(s) missing, and each one silently drops a row.\n"
                f"{detail}\n"
                "Point --results-root / JAMICA_BENCH_RESULTS at a tree that has them, "
                "or pass --allow-missing to accept a partial table."
            )
        print("\nMISSING archive inputs (row omitted):")
        print(detail)

    body = "\n\n".join(rows["real"]) + "\n\n\\midrule\n\n" + "\n\n".join(rows["surrogate"])
    tex = f"""% GENERATED by scripts/paper/figures/make_tab_multimodel_summary.py -- do not edit by hand.
\\begin{{table}}[htbp]
\\centering
\\caption{{
\\textbf{{Multi-model numerical summary.}}
Cohort medians of in-sample likelihood gain relative to \\(M=1\\) and effective
model count at \\(M=10\\).
}}
\\label{{tab:multimodel-summary}}

\\scriptsize
\\setlength{{\\tabcolsep}}{{3.5pt}}
\\renewcommand{{\\arraystretch}}{{1.08}}

\\begin{{tabular}}{{
    >{{\\raggedright\\arraybackslash}}p{{4.0cm}}
    c
    ccc
    c
    >{{\\raggedright\\arraybackslash}}p{{3.0cm}}
}}
\\toprule
Cohort / reference &
\\(n\\) &
\\(\\Delta LL(2)\\) &
\\(\\Delta LL(5)\\) &
\\(\\Delta LL(10)\\) &
\\(N_{{\\mathrm{{eff}}}}(10)\\) &
Missing or flagged fits \\\\
\\midrule

{body}

\\bottomrule
\\end{{tabular}}

\\vspace{{3pt}}
\\begin{{minipage}}{{\\linewidth}}
\\scriptsize
\\textit{{Notes.}}
\\(\\Delta LL(M)\\) is the in-sample likelihood gain relative to \\(M=1\\), in
nats per retained component per sample. \\(N_{{\\mathrm{{eff}}}}\\) is the
perplexity of the estimated model weights, \\(\\exp(-\\sum_m \\pi_m \\log \\pi_m)\\).
Real and phase-surrogate fits used 16 retained PCs and a 2,000-iteration
maximum. One phase-randomized surrogate was generated per listed
participant; the synthetic stationary control used one archived seed.
\\(N_{{\\mathrm{{eff}}}}\\) is not a specific stationarity index because it also
increased in the surrogate cohorts.
\\end{{minipage}}
\\end{{table}}
"""
    if args.write:
        out_path.write_text(tex, encoding="utf-8")
        print(f"\nwrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
