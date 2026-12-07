#!/usr/bin/env python3
"""Generate tab_correctness.tex (Supplementary Table S8) from the campaign evidence files.

Sources, all produced from raw arrays of the jamica campaign under
``results/parity_fortran/aggregated/``:

* ``fig2_reference_evidence.json`` and ``fig2_reference_density.csv``, built by
  ``scripts/parity/build_fig2_evidence.py`` from the Fortran-parity cell JSONs
  (including the five free-initialisation ``free_init_K3_newton_seed{0..4}.json``
  cells aggregated into ``free_init_summary``), the cross-backend agreement
  tables, the full-batch/chunked pair, and MNE interoperability outputs.

The density statistics (Pearson r, nRMSE/IQR per parameter) are recomputed here from the
density CSV with the same formulas as make_main_figures.py, so the table never depends on
the order in which the figure and the table are regenerated. A partial evidence file
(``complete: false``) is refused.

Usage:
    python make_tab_correctness.py --results-root <root>            # print
    python make_tab_correctness.py --results-root <root> --write    # write <OUT_ROOT>/tab_correctness.tex
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from _paths import add_path_args, configure_paths, out, study_agg

HERE = Path(__file__).resolve().parent


def _require_key(obj: dict, key: str, source: Path) -> object:
    if key not in obj:
        raise KeyError(f"{source}: missing required key {key!r}")
    return obj[key]


def sci(x: float, sig: int = 2) -> str:
    """Render a number as LaTeX, using scientific notation when it is small."""
    if x == 0:
        return "0"
    exp = math.floor(math.log10(abs(x)))
    if -3 < exp < 4:
        s = f"{x:.{max(0, sig - 1 - exp)}f}".rstrip("0").rstrip(".")
        return f"\\({s}\\)"
    mant = x / (10 ** exp)
    m = f"{mant:.{sig - 1}f}".rstrip("0").rstrip(".")
    return f"\\({m}\\times10^{{{exp}}}\\)" if m != "1" else f"\\(10^{{{exp}}}\\)"


def pct(x: float, sig: int = 2) -> str:
    if x == 0:
        return "\\(0\\%\\)"
    exp = math.floor(math.log10(abs(x)))
    if -3 < exp < 3:
        s = f"{x:.{max(0, sig - 1 - exp)}f}".rstrip("0").rstrip(".")
        return f"\\({s}\\%\\)"
    mant = x / (10 ** exp)
    m = f"{mant:.{sig - 1}f}".rstrip("0").rstrip(".")
    return f"\\({m}\\times10^{{{exp}}}\\%\\)"


def r(x: float, dp: int) -> str:
    return f"\\({x:.{dp}f}\\)"


def rmin(x: float) -> str:
    """A correlation close to one, with enough decimals to show its distance from one."""
    if x >= 1.0:
        return r(1.0, 4)
    dp = int(min(11, max(4, math.ceil(-math.log10(1.0 - x)) + 1)))
    return r(x, dp)


def density_stats(csv_path: Path) -> tuple[dict[str, dict[str, float]], int]:
    """Pearson r and nRMSE/IQR per density parameter (same formulas as make_main_figures)."""
    import pandas as pd

    if not csv_path.is_file():
        raise FileNotFoundError(f"Missing required density CSV: {csv_path}")
    density = pd.read_csv(csv_path)
    required = [
        f"{key}_{side}"
        for key in ("alpha", "mu", "beta", "rho")
        for side in ("fortran", "python")
    ]
    missing = [col for col in required if col not in density.columns]
    if missing:
        raise KeyError(f"{csv_path}: missing required column(s) {missing}")

    stats = {}
    for key in ("alpha", "mu", "beta", "rho"):
        x = density[f"{key}_fortran"].to_numpy(float)
        y = density[f"{key}_python"].to_numpy(float)
        iqr = float(np.subtract(*np.percentile(x, [75, 25])))
        stats[key] = {
            "pearson_r": float(np.corrcoef(x, y)[0, 1]),
            "nrmse_over_iqr": float(np.sqrt(np.mean((y - x) ** 2)) / iqr),
        }
    return stats, len(density)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    add_path_args(ap)
    args = ap.parse_args(argv)
    configure_paths(args.results_root, args.out)

    evidence_path = study_agg("parity_fortran", "fig2_reference_evidence.json")
    density_path = study_agg("parity_fortran", "fig2_reference_density.csv")
    out_path = out("tab_correctness.tex")

    for req in (evidence_path, density_path):
        if not req.is_file():
            raise FileNotFoundError(f"Missing required correctness table input: {req}")

    ev = json.loads(evidence_path.read_text(encoding="utf-8"))
    if not bool(_require_key(ev, "complete", evidence_path)):
        raise SystemExit(
            f"{evidence_path.name} is a partial build (complete=false); rebuild it "
            "once every campaign input exists"
        )
    free_init = _require_key(ev, "free_init_summary", evidence_path)
    if not isinstance(free_init, dict):
        raise ValueError(f"{evidence_path}: 'free_init_summary' must be an object")
    for k in ("n_seeds", "max_iter", "relative_ll_difference_pct", "worst_row_correlation"):
        _require_key(free_init, k, evidence_path)
    for k in ("median", "min", "max"):
        _require_key(free_init["relative_ll_difference_pct"], k, evidence_path)
        _require_key(free_init["worst_row_correlation"], k, evidence_path)

    panel_rows = _require_key(ev, "panel_a", evidence_path)
    panel = {}
    for e in panel_rows:
        lbl = str(_require_key(e, "label", evidence_path)).replace("\n", " ")
        panel[lbl] = e
    dens, n_terms = density_stats(density_path)
    back = _require_key(ev, "backend", evidence_path)
    chunk = _require_key(ev, "chunking", evidence_path)
    mne = _require_key(ev, "mne", evidence_path)

    def p(label: str) -> dict:
        for k, v in panel.items():
            if label in k:
                return v
        raise KeyError(f"{evidence_path}: panel_a row not found: {label!r}")

    k1, k3n, k3g = p("K=1, Newton"), p("K=3, Newton"), p("natural gradient")
    real = p("ds004505 sub-01")
    fixture_iters = int(_require_key(_require_key(k3n, "fixture", evidence_path), "max_iter", evidence_path))
    fixture_samples = int(_require_key(k3n["fixture"], "n_samples", evidence_path))

    for row_obj in (k1, k3n, k3g, real):
        _require_key(row_obj, "relative_ll_difference_pct", evidence_path)
        _require_key(row_obj, "worst_row_correlation", evidence_path)
    _require_key(real, "absolute_ll_difference", evidence_path)
    _require_key(real, "mean_row_correlation", evidence_path)

    for k in ("n_subjects", "median_worst_row_correlation", "maximum_absolute_mir_difference_kbits_s"):
        _require_key(back, k, evidence_path)
    for k in ("n_components", "n_samples", "max_iter", "chunk_size",
              "absolute_final_ll_difference", "unmixing_frobenius_relative_error"):
        _require_key(chunk, k, evidence_path)
    for k in ("tests_selected", "python_ci_versions", "ci_operating_systems",
              "transform_inverse_frobenius_relative_residual"):
        _require_key(mne, k, evidence_path)

    dr = min(v["pearson_r"] for v in dens.values())
    nl = min(v["nrmse_over_iqr"] for v in dens.values())
    nh = max(v["nrmse_over_iqr"] for v in dens.values())
    bmed = list(back["median_worst_row_correlation"].values())
    mir = float(back["maximum_absolute_mir_difference_kbits_s"])

    rows = [
        ("\\multirow{6}{=}{Fortran AMICA~1.7 parity}\n& 6-channel Laplacian, \\(K=1\\), Newton, fixed initialization",
         "Relative \\(\\Delta LL\\); \\(r_W^{\\min}\\)",
         f"{pct(k1['relative_ll_difference_pct'])}; {rmin(k1['worst_row_correlation'])}",
         f"Matched sources; {fixture_samples:,}-sample fixture, {fixture_iters:,} iterations"),
        ("& 6-channel Laplacian, \\(K=3\\), Newton, fixed initialization",
         "Relative \\(\\Delta LL\\); \\(r_W^{\\min}\\)",
         f"{pct(k3n['relative_ll_difference_pct'], 3)}; {rmin(k3n['worst_row_correlation'])}",
         f"Shared sphering and mean; {fixture_iters:,} iterations"),
        ("& 6-channel Laplacian, \\(K=3\\), natural gradient, fixed initialization",
         "Relative \\(\\Delta LL\\); \\(r_W^{\\min}\\)",
         f"{pct(k3g['relative_ll_difference_pct'])}; {rmin(k3g['worst_row_correlation'])}",
         "Matched sources; single fixture"),
        ("& 6-channel, \\(K=3\\), density parameters",
         "Matched \\(r\\); nRMSE/IQR for \\(\\alpha,\\mu,\\beta,\\rho\\)",
         f"\\(r\\geq{dr:.8f}\\);\n{sci(nl)}--{sci(nh)}",
         f"{n_terms} aligned density terms"),
        ("& 6-channel Laplacian, \\(K=3\\), Newton, free initialization on both sides",
         "Relative \\(\\Delta LL\\); \\(r_W^{\\min}\\)",
         f"{pct(float(free_init['relative_ll_difference_pct']['median']))} "
         f"({pct(float(free_init['relative_ll_difference_pct']['min']))}--"
         f"{pct(float(free_init['relative_ll_difference_pct']['max']))}); "
         f"{rmin(float(free_init['worst_row_correlation']['median']))} "
         f"(min {rmin(float(free_init['worst_row_correlation']['min']))})",
         f"Converged solutions in sensor space; {int(free_init['n_seeds'])} seeds, "
         f"{int(free_init['max_iter']):,} iterations"),
        ("& Table tennis sub-01, 64 PCs, 100 iterations",
         "Absolute \\(\\Delta LL\\) (relative);\n\\(\\bar r_W\\) (\\(r_W^{\\min}\\))",
         f"{sci(real['absolute_ll_difference'])}\n({pct(real['relative_ll_difference_pct'])});\n"
         f"{r(real['mean_row_correlation'], 5)} ({rmin(real['worst_row_correlation'])})",
         "One participant; single model"),
    ]

    body = "\n\n".join(f"{a}\n& {b}\n& {c}\n& {d} \\\\" for a, b, c, d in rows)

    body += f"""

\\midrule

Cross-backend agreement
& Table tennis, {back['n_subjects']} participants; JAX-GPU, JAX-CPU, NumPy-CPU
& Median \\(r_W^{{\\min}}\\);
\\(\\lvert\\Delta\\mathrm{{MIR}}\\rvert_{{\\max}}\\)
& \\({min(bmed):.6f}\\)--\\({max(bmed):.6f}\\);
\\({mir:.4f}\\)~kbits/s
& Benchmark-level consistency \\\\

\\midrule

Full-batch/chunked agreement
& MNE sample; {chunk['n_components']} PCs; {chunk['n_samples']:,} samples; {chunk['max_iter']} iterations; \\texttt{{float64}}; \\(B={chunk['chunk_size']:,}\\)
& Absolute final \\(\\Delta LL\\);
\\(\\lVert\\Delta W\\rVert_F/\\lVert W\\rVert_F\\)
& {sci(chunk['absolute_final_ll_difference'], 3)};
{sci(chunk['unmixing_frobenius_relative_error'], 3)}
& Separate agreement fixture \\\\

\\midrule

MNE-Python interoperability
& \\texttt{{Raw}}/\\texttt{{Epochs}}, sources, exclusion, reconstruction,
reordering, rank reduction, model access, and ICLabel
& Direct tests ({mne['tests_selected']} passed); CI on Python~{mne['python_ci_versions'].replace('-', '--')} and \
{'three' if mne['ci_operating_systems'] == 3 else mne['ci_operating_systems']} operating systems
& All tested workflows passed; reconstruction residual
{sci(mne['transform_inverse_frobenius_relative_residual'])}
& Not a universal conformance claim \\\\"""

    tex = f"""% GENERATED by scripts/paper/figures/make_tab_correctness.py -- do not edit by hand.
% Sources: results/parity_fortran/aggregated/fig2_reference_evidence.json and
% results/parity_fortran/aggregated/fig2_reference_density.csv.
% Supplementary numerical audit supporting main Figure~\\ref{{fig:reference-agreement}}.
\\begin{{table}}[htbp]
\\centering
\\caption{{
\\textbf{{Numerical agreement and tested software interoperability.}}
Results are reported for the listed fixtures and configurations only.
}}
\\label{{tab:parity}}

\\scriptsize
\\setlength{{\\tabcolsep}}{{3pt}}
\\renewcommand{{\\arraystretch}}{{1.08}}

\\begin{{tabular}}{{
    >{{\\raggedright\\arraybackslash}}p{{1.85cm}}
    >{{\\raggedright\\arraybackslash}}p{{3.35cm}}
    >{{\\raggedright\\arraybackslash}}p{{2.85cm}}
    >{{\\raggedright\\arraybackslash}}p{{3.05cm}}
    >{{\\raggedright\\arraybackslash}}p{{2.55cm}}
}}
\\toprule
Boundary & Fixture / configuration & Metric & Result & Scope \\\\
\\midrule

{body}

\\bottomrule
\\end{{tabular}}

\\vspace{{3pt}}
\\begin{{minipage}}{{\\linewidth}}
\\scriptsize
\\textit{{Notes.}}
\\(\\Delta LL\\) denotes either a relative percentage or an absolute difference
in normalized log-likelihood, as indicated. The normalized objective is
expressed in nats per retained component per sample.
\\(r_W^{{\\min}}\\) is the lowest Hungarian-matched, sign-aligned correlation
between unmixing rows within a fit. Parity results apply to single-model
AMICA (\\(M=1\\)) and to the listed fixtures only.
\\end{{minipage}}
\\end{{table}}
"""
    if args.write:
        out_path.write_text(tex, encoding="utf-8")
        print(f"wrote {out_path}")
    else:
        print(tex)

    print("\nrow sources:")
    for lbl, e in panel.items():
        src = str(e["source"])[:70] if "source" in e else "(unrecorded)"
        print(f"  {lbl:44s} <- {src}")
    free_srcs = free_init.get("sources") or []
    print(f"  {'free-initialisation row':44s} <- {evidence_path} ({len(free_srcs)} seeds)")
    for name, block in (("cross-backend", back), ("full-batch/chunked", chunk), ("MNE interoperability", mne)):
        src = str(block["source"])[:70] if "source" in block else "(unrecorded)"
        print(f"  {name:44s} <- {src}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
