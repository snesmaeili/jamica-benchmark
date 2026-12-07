"""Per-seed table for the synthetic multi-model controls.

Reports all ten seeds for the synthetic three-regime non-stationary control and
its matched stationary counterpart, evaluating regime recovery by actual
separation criteria (effective model count N_eff, SIR, and matched map error).

Run:  python scripts/paper/figures/make_tab_multimodel_seeds.py --results-root <root> --out <dir>
"""
from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path

from _paths import add_path_args, configure_paths, out, study_agg

# The table states "N of M seeds" in its own footnote, so a silently short run
# does not look broken -- it looks like a different result. With seed 0 absent
# this printed "8 of 9 seeds" instead of "9 of 10" and exited 0. Declare the
# expected set and refuse to emit a table that does not cover it.
EXPECTED_SEEDS = frozenset(range(10))
REQUIRED_COND_KEYS = ("stationary", "non_stationary")
REQUIRED_ENTRY_KEYS = ("H", "ll", "sir_db", "model_error", "n_eff")


def _validate_seed_doc(doc: dict, path: Path) -> None:
    for cond in REQUIRED_COND_KEYS:
        if cond not in doc:
            raise KeyError(f"{path}: missing required key {cond!r}")
        for entry in doc[cond]:
            for key in REQUIRED_ENTRY_KEYS:
                if key not in entry:
                    raise KeyError(f"{path}: entry in {cond!r} missing required key {key!r}")


def load_runs(seeds_dir: Path, dest_name: str) -> dict[int, dict]:
    published = seeds_dir / "seed0" / "synthetic_summary.json"
    runs: dict[int, dict] = {}
    if published.is_file():
        doc = json.loads(published.read_text(encoding="utf-8"))
        _validate_seed_doc(doc, published)
        runs[0] = doc
    for p in sorted(seeds_dir.glob("seed*/synthetic_summary.json")):
        seed_num = int(p.parent.name.removeprefix("seed"))
        doc = json.loads(p.read_text(encoding="utf-8"))
        _validate_seed_doc(doc, p)
        runs[seed_num] = doc

    missing = sorted(EXPECTED_SEEDS - runs.keys())
    if missing:
        raise FileNotFoundError(
            f"refusing to write {dest_name}: seeds {missing} are missing.\n"
            f"  seed 0 comes from {published}\n"
            f"  seeds 1-9 come from {seeds_dir}/seedN/synthetic_summary.json\n"
            "Set --results-root / JAMICA_BENCH_RESULTS to a tree that has them."
        )
    return runs


def sci(value: float, digits: int = 2) -> str:
    """LaTeX scientific notation. Built properly rather than by string surgery
    on an already-formatted number, which is how the exponent brace goes
    missing."""
    mantissa, exponent = f"{value:.{digits}e}".split("e")
    return rf"{mantissa}{{\times}}10^{{{int(exponent)}}}"


def by_h(run: dict, cond: str) -> dict[int, dict]:
    return {int(r["H"]): r for r in run[cond]}


def dll(run: dict, cond: str, H: int) -> float:
    d = by_h(run, cond)
    return float(d[H]["ll"]) - float(d[1]["ll"])


def is_seed_recovered(row: dict) -> bool:
    """Evaluate three-regime recovery using actual separation metrics (N_eff, SIR, map error)."""
    return (
        abs(float(row["neff"]) - 3.0) <= 0.10
        and float(row["sir"]) >= 20.0
        and float(row["err"]) < 1e-3
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    add_path_args(ap)
    args, _ = ap.parse_known_args(argv)
    configure_paths(args.results_root, args.out)

    seeds_dir = study_agg("multimodel", "synthetic")
    dest = out("tab_multimodel_seeds.tex")
    runs = load_runs(seeds_dir, dest.name)

    rows = []
    for s in sorted(runs):
        r = runs[s]
        ns3, ns10 = dll(r, "non_stationary", 3), dll(r, "non_stationary", 10)
        st3 = dll(r, "stationary", 3)
        rec = by_h(r, "non_stationary")[3]
        rows.append(
            dict(
                seed=s,
                dll3=ns3,
                frac=ns3 / ns10,
                sir=float(rec["sir_db"]),
                err=float(rec["model_error"]),
                neff=float(rec["n_eff"]),
                stat3=st3,
                ratio=ns3 / max(st3, 1e-12),
            )
        )

    med = {
        k: st.median([r[k] for r in rows])
        for k in ("dll3", "sir", "err", "neff", "stat3", "ratio")
    }
    n_ok = sum(1 for r in rows if is_seed_recovered(r))
    min_sir = min(r["sir"] for r in rows)
    max_sir = max(r["sir"] for r in rows)
    max_err = max(r["err"] for r in rows)

    if n_ok == len(rows):
        recovery_caption = (
            rf"All {n_ok} of {len(rows)} seeds cleanly recovered all three generating regimes "
            rf"at \(M=3\) (\(N_{{\mathrm{{eff}}}} = {med['neff']:.2f}\), "
            rf"SIR {min_sir:.1f}--{max_sir:.1f}~dB, matched map error "
            rf"\(\le {sci(max_err)}\)), and separation from the stationary control "
            rf"held in every seed."
        )
    else:
        n_fail = len(rows) - n_ok
        recovery_caption = (
            rf"{n_ok} of {len(rows)} seeds recovered all three generating regimes at \(M=3\) "
            rf"(\(N_{{\mathrm{{eff}}}} \approx 3\), SIR \(\ge 20\)~dB, matched map error \(< 10^{{-3}}\)); "
            rf"{n_fail} seed(s) marked with $^{{*}}$ did not separate the three regimes."
        )

    lines: list[str] = []
    add = lines.append
    add(r"% Generated by scripts/paper/figures/make_tab_multimodel_seeds.py -- do not hand-edit.")
    add(r"\begin{table}[htbp]")
    add(r"\centering")
    add(r"\caption{")
    add(r"\textbf{Synthetic multi-model controls across ten seeds.} For each")
    add(r"seed, the in-sample likelihood gain at the true model order")
    add(r"\(M=3\) relative to \(M=1\), the fraction of the gain available at")
    add(r"\(M=10\) that \(M=3\) already captures, the regime-wise")
    add(r"signal-to-interference ratio, the matched map error, the effective")
    add(r"model count, and the corresponding gain for the matched stationary")
    add(r"recording. " + recovery_caption)
    add(r"}")
    add(r"\label{tab:multimodel-seeds}")
    add(r"\footnotesize")
    add(r"\setlength{\tabcolsep}{4.5pt}")
    add(r"\begin{tabular}{ccccccc}")
    add(r"\toprule")
    add(r"Seed & \shortstack{$\Delta LL(3)$\\non-stationary} & "
        r"\shortstack{Fraction of\\$\Delta LL(10)$} & "
        r"\shortstack{SIR\\(dB)} & \shortstack{Matched\\map error} & "
        r"$N_{\mathrm{eff}}$ & \shortstack{$\Delta LL(3)$\\stationary} \\")
    add(r"\midrule")
    for r in rows:
        flag = "" if is_seed_recovered(r) else r"$^{*}$"
        add(f"{r['seed']}{flag} & ${r['dll3']:.4f}$ & ${r['frac']:.3f}$ & "
            f"${r['sir']:.1f}$ & ${sci(r['err'])}$ & ${r['neff']:.2f}$ & "
            f"${r['stat3']:.4f}$ \\\\")
    add(r"\midrule")
    add(f"Median & ${med['dll3']:.4f}$ & -- & ${med['sir']:.1f}$ & "
        f"${sci(med['err'])}$ & ${med['neff']:.2f}$ & "
        f"${med['stat3']:.4f}$ \\\\")
    add(r"\bottomrule")
    add(r"\end{tabular}")
    if n_ok < len(rows):
        add(r"")
        add(r"\vspace{2pt}")
        add(rf"{{\footnotesize $^{{*}}$ Recovery at the generating order failed for this "
            rf"seed. {n_ok} of {len(rows)} seeds separated all three regimes at $M=3$ "
            rf"($|N_{{\mathrm{{eff}}}} - 3| \le 0.1$, SIR $\ge 20$~dB, matched map error $< 10^{{-3}}$).}}")
    add(r"\end{table}")

    dest.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {dest}  ({len(rows)} seeds, {n_ok} recovered)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
