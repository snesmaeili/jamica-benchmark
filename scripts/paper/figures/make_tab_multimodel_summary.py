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


def _load_synthetic_seeds(seeds_dir: Path) -> dict[int, dict]:
    """Load all archived synthetic multi-model seeds under ``synthetic/seedN/synthetic_summary.json``."""
    runs: dict[int, dict] = {}
    if seeds_dir.is_dir():
        for p in sorted(seeds_dir.glob("seed*/synthetic_summary.json")):
            stem = p.parent.name
            if not stem.startswith("seed"):
                continue
            try:
                seed_num = int(stem.removeprefix("seed"))
            except ValueError:
                continue
            runs[seed_num] = json.loads(p.read_text(encoding="utf-8"))
    if not runs:
        fallback = seeds_dir.parent / "synthetic_summary.json"
        if fallback.is_file():
            runs[0] = json.loads(fallback.read_text(encoding="utf-8"))
    return runs


def _by_h(run: dict, cond: str) -> dict[int, dict]:
    return {int(r["H"]): r for r in run[cond]}


def _dll(run: dict, cond: str, H: int) -> float:
    d = _by_h(run, cond)
    return float(d[H]["ll"]) - float(d[1]["ll"])


def _sci(value: float, digits: int = 2) -> str:
    mantissa, exponent = f"{value:.{digits}e}".split("e")
    return rf"{mantissa}{{\times}}10^{{{int(exponent)}}}"


def _is_seed_recovered(row: dict) -> bool:
    """Evaluate three-regime recovery using actual separation criteria (N_eff, SIR, map error)."""
    return (
        abs(float(row["neff"]) - 3.0) <= 0.10
        and float(row["sir"]) >= 20.0
        and float(row["err"]) < 1e-3
    )


def synthetic_stationary_summary(runs: dict[int, dict]) -> dict | None:
    """Median across all archived seeds (typically 10) for the synthetic stationary control."""
    if not runs:
        return None
    dll_vals: dict[int, list[float]] = {m: [] for m in M_COLUMNS}
    neff10_vals: list[float] = []
    for seed_num in sorted(runs):
        d = runs[seed_num]
        if "stationary" not in d:
            raise KeyError(f"seed{seed_num}: missing required key 'stationary'")
        st_by_h = _by_h(d, "stationary")
        if 1 not in st_by_h or 10 not in st_by_h:
            raise KeyError(f"seed{seed_num}: stationary entries missing H=1 or H=10")
        base_ll = float(st_by_h[1]["ll"])
        for m in M_COLUMNS:
            if m in st_by_h:
                dll_vals[m].append(float(st_by_h[m]["ll"]) - base_ll)
            elif "delta_ll_stationary" in d and str(m) in d["delta_ll_stationary"]:
                dll_vals[m].append(float(d["delta_ll_stationary"][str(m)]["delta"]))
            else:
                raise KeyError(f"seed{seed_num}: missing stationary H={m}")
        neff10_vals.append(float(st_by_h[10]["n_eff"]))
    n_seeds = len(runs)
    n_label = f"{n_seeds} seed" if n_seeds == 1 else f"{n_seeds} seeds"
    return {
        "n": n_label,
        "n_seeds": n_seeds,
        "dll": {m: st.median(v) for m, v in dll_vals.items()},
        "neff": st.median(neff10_vals),
        "gaps": [],
    }


def synthetic_seed_rows(runs: dict[int, dict]) -> list[dict]:
    """Per-seed non-stationary (M_true=3) vs stationary control rows for Panel B."""
    seed_rows: list[dict] = []
    for s in sorted(runs):
        r = runs[s]
        if "non_stationary" not in r or "stationary" not in r:
            continue
        ns3, ns10 = _dll(r, "non_stationary", 3), _dll(r, "non_stationary", 10)
        st3 = _dll(r, "stationary", 3)
        rec = _by_h(r, "non_stationary")[3]
        seed_rows.append(
            dict(
                seed=s,
                dll3=ns3,
                frac=ns3 / ns10,
                sir=float(rec["sir_db"]),
                err=float(rec["model_error"]),
                neff=float(rec["n_eff"]),
                stat3=st3,
            )
        )
    return seed_rows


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
    seeds_dir = study_agg("multimodel", "synthetic")
    out_path = out("tab_multimodel_summary.tex")

    by_cohort = load_per_fit(per_fit_csv)
    synth_runs = _load_synthetic_seeds(seeds_dir)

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
            f"  {label:34s} n={str(s['n']):>8s}  "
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

    syn = synthetic_stationary_summary(synth_runs)
    if syn:
        emit("Synthetic stationary control", syn, "surrogate", 6)
    else:
        missing_inputs.append(str(seeds_dir / "seed*/synthetic_summary.json"))

    seed_rows = synthetic_seed_rows(synth_runs)
    if not seed_rows:
        missing_inputs.append(str(seeds_dir / "seed*/synthetic_summary.json (Panel B)"))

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

    panel_a_body = "\n\n".join(rows["real"]) + "\n\n\\midrule\n\n" + "\n\n".join(rows["surrogate"])

    # Panel B: per-seed synthetic multi-model control table (merged per Decision 34)
    panel_b_block = ""
    recovery_note = ""
    panel_b_caption_sentence = ""
    if seed_rows:
        med_b = {
            k: st.median([r[k] for r in seed_rows])
            for k in ("dll3", "sir", "err", "neff", "stat3")
        }
        n_ok = sum(1 for r in seed_rows if _is_seed_recovered(r))
        min_sir = min(r["sir"] for r in seed_rows)
        max_sir = max(r["sir"] for r in seed_rows)
        max_err = max(r["err"] for r in seed_rows)
        sub99 = [r for r in seed_rows if _is_seed_recovered(r) and r["frac"] < 0.99]
        if sub99:
            s_ids = [str(r["seed"]) for r in sub99]
            if len(s_ids) == 1:
                seed_list_str = f"seed {s_ids[0]}"
                verb = "falls"
            elif len(s_ids) == 2:
                seed_list_str = f"seeds {s_ids[0]} and {s_ids[1]}"
                verb = "fall"
            else:
                seed_list_str = "seeds " + ", ".join(s_ids[:-1]) + f", and {s_ids[-1]}"
                verb = "fall"
            lo_f = min(r["frac"] for r in sub99)
            hi_f = max(r["frac"] for r in sub99)
            range_str = f"{lo_f:.3f}" if f"{lo_f:.3f}" == f"{hi_f:.3f}" else f"{lo_f:.3f}--{hi_f:.3f}"
            panel_b_caption_sentence = (
                " In Panel~B, regime recovery is defined by "
                "$|N_{\\mathrm{eff}}(3) - 3| \\le 0.1$, $\\mathrm{SIR} \\ge 20\\text{ dB}$, "
                "and map error $< 10^{-3}$; under the preprint criterion "
                "($\\Delta\\mathrm{LL}(3)/\\Delta\\mathrm{LL}(10) \\ge 0.99$), "
                f"{seed_list_str} {verb} just below ({range_str})."
            )
        else:
            panel_b_caption_sentence = (
                " In Panel~B, regime recovery is defined by "
                "$|N_{\\mathrm{eff}}(3) - 3| \\le 0.1$, $\\mathrm{SIR} \\ge 20\\text{ dB}$, "
                "and map error $< 10^{-3}$ (rather than the preprint "
                "$\\Delta\\mathrm{LL}(3)/\\Delta\\mathrm{LL}(10) \\ge 0.99$ cutoff)."
            )
        b_lines: list[str] = []
        for r in seed_rows:
            flag = "" if _is_seed_recovered(r) else r"$^{*}$"
            b_lines.append(
                f"{r['seed']}{flag} & ${r['dll3']:.4f}$ & ${r['frac']:.3f}$ & "
                f"${r['sir']:.1f}$ & ${_sci(r['err'])}$ & ${r['neff']:.2f}$ & "
                f"${r['stat3']:.4f}$ \\\\"
            )
        b_lines.append(r"\midrule")
        b_lines.append(
            f"Median & ${med_b['dll3']:.4f}$ & -- & ${med_b['sir']:.1f}$ & "
            f"${_sci(med_b['err'])}$ & ${med_b['neff']:.2f}$ & "
            f"${med_b['stat3']:.4f}$ \\\\"
        )
        panel_b_rows = "\n".join(b_lines)
        panel_b_block = (
            "\n\\vspace{6pt}\n\n"
            "\\noindent\\textbf{Panel B: Ten-seed synthetic three-regime ($M_{\\mathrm{true}}=3$) "
            "and stationary controls}\\\\[2pt]\n"
            "\\begin{tabular}{ccccccc}\n"
            "\\toprule\n"
            "Seed & \\shortstack{$\\Delta LL(3)$\\\\non-stationary} & "
            "\\shortstack{Fraction of\\\\$\\Delta LL(10)$} & "
            "\\shortstack{SIR\\\\(dB)} & \\shortstack{Matched\\\\map error} & "
            "$N_{\\mathrm{eff}}(3)$ & \\shortstack{$\\Delta LL(3)$\\\\stationary} \\\\\n"
            "\\midrule\n"
            f"{panel_b_rows}\n"
            "\\bottomrule\n"
            "\\end{tabular}\n"
        )
        if n_ok == len(seed_rows):
            recovery_note = (
                f"In Panel~B, all {n_ok} of {len(seed_rows)} seeds cleanly recovered all three "
                f"generating regimes at \\(M=3\\) (\\(N_{{\\mathrm{{eff}}}}(3)={med_b['neff']:.2f}\\), "
                f"SIR {min_sir:.1f}--{max_sir:.1f}~dB, matched map error "
                f"\\(\\le {_sci(max_err)}\\)), and separation from the stationary control "
                "held in every seed."
            )
        else:
            recovery_note = (
                f"In Panel~B, {n_ok} of {len(seed_rows)} seeds recovered all three generating regimes "
                f"at \\(M=3\\) (\\(|N_{{\\mathrm{{eff}}}}(3)-3|\\le 0.1\\), SIR \\(\\ge 20\\)~dB, "
                f"matched map error \\(<10^{{-3}}\\)); seed(s) marked with $^{{*}}$ did not "
                "separate all three regimes."
            )

    n_stat_seeds = syn["n_seeds"] if syn else 0
    stat_seed_phrase = (
        f"{n_stat_seeds} archived seeds" if n_stat_seeds != 1 else "one archived seed"
    )
    tex = f"""% GENERATED by scripts/paper/figures/make_tab_multimodel_summary.py -- do not edit by hand.
\\begin{{table}}[htbp]
\\centering
\\caption{{
\\textbf{{Multi-model numerical summary and ten-seed synthetic control breakdown.}}
Panel~A reports cohort medians of in-sample likelihood gain relative to \\(M=1\\) and effective
model count at \\(M=10\\) across real-EEG cohorts, phase-randomized surrogates, and the
synthetic stationary control ({stat_seed_phrase}). Panel~B reports per-seed recovery metrics
for the synthetic three-regime non-stationary control (\\(M_{{\\mathrm{{true}}}}=3\\)) alongside
its matched stationary counterpart.{panel_b_caption_sentence}
}}
\\label{{tab:multimodel-summary}}

\\scriptsize
\\setlength{{\\tabcolsep}}{{3.5pt}}
\\renewcommand{{\\arraystretch}}{{1.08}}

\\noindent\\textbf{{Panel A: Real-EEG cohorts, phase surrogates, and synthetic stationary control}}\\\\[2pt]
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

{panel_a_body}

\\bottomrule
\\end{{tabular}}
{panel_b_block}
\\vspace{{3pt}}
\\begin{{minipage}}{{\\linewidth}}
\\scriptsize
\\textit{{Notes.}}
\\(\\Delta LL(M)\\) is the in-sample likelihood gain relative to \\(M=1\\), in
nats per retained component per sample. \\(N_{{\\mathrm{{eff}}}}\\) is the
perplexity of the estimated model weights, \\(\\exp(-\\sum_m \\pi_m \\log \\pi_m)\\).
Real and phase-surrogate fits used 16 retained PCs and a 2,000-iteration
maximum. One phase-randomized surrogate was generated per listed
participant; the synthetic stationary control in Panel~A is the median across
{stat_seed_phrase}.
\\(N_{{\\mathrm{{eff}}}}\\) is not a specific stationarity index because it also
increased in the surrogate cohorts. {recovery_note}
\\end{{minipage}}
\\end{{table}}
"""
    if args.write:
        out_path.write_text(tex, encoding="utf-8")
        print(f"\nwrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
