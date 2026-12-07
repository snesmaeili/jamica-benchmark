#!/usr/bin/env python3
"""Generate supplementary CPU NumPy vs JAX comparison table (tab_numpy_cpu.tex).

Reads strictly from ``results/block_sweep_cpu/aggregated/*_cpu_block_sweep_summary.csv``
(PR #23 ``aggregate_chunk_sweep.py`` output, the exact same file read by
``plot_chunk_sweep.py``) at the 250-iteration CPU block-sweep budget
(``max_iter == 250``), reporting six rows:

  * ``jamica NumPy (CPU, float64)`` at block ``auto (512)``
  * ``jamica NumPy (CPU, mixed)`` at block ``auto (512)``
  * ``jamica JAX (CPU, float64)`` at block ``1,024`` (smallest block run) and at its fastest block
  * ``jamica JAX (CPU, mixed)`` at block ``1,024`` (smallest block run) and at its fastest block

NumPy mixed at block 65,536 is intentionally excluded everywhere (never shown in
this table or in any figure). Every cell reports the selected median
(``s_per_iter_per_1m_median``) and the unselected ``r1`` 25th--75th percentiles
(``s_per_iter_per_1m_p25_r1``, ``s_per_iter_per_1m_p75_r1``) across recordings.

Usage:
    python scripts/paper/figures/make_tab_numpy_cpu.py --results-root <root> --out <dir>
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from _paths import add_path_args, configure_paths, out, study_agg

TARGET_BUDGET = 250
AUTO_BLOCK_DEFAULT = 512
JAX_SMALLEST_BLOCK = "1024"

REQUIRED_COLUMNS = (
    "max_iter",
    "impl",
    "chunk",
    "n_subjects",
    "s_per_iter_per_1m_median",
    "s_per_iter_per_1m_p25_r1",
    "s_per_iter_per_1m_p75_r1",
    "mem_median",
)


def _find_cpu_block_sweep_csv() -> Path:
    """Locate ``results/block_sweep_cpu/aggregated/*_cpu_block_sweep_summary.csv``, failing closed."""
    agg = study_agg("block_sweep_cpu")
    if not agg.is_dir():
        raise FileNotFoundError(f"Missing required CPU block-sweep aggregated directory: {agg}")
    matches = sorted(agg.glob("*_cpu_block_sweep_summary.csv"))
    if not matches:
        raise FileNotFoundError(
            f"Missing required CPU block-sweep summary CSV (*_cpu_block_sweep_summary.csv) in {agg}"
        )
    if len(matches) > 1:
        raise ValueError(
            f"Ambiguous CPU block-sweep summary CSVs in {agg}: {[p.name for p in matches]}"
        )
    return matches[0]


def _require_float(row: dict[str, str], col: str, path: Path, row_idx: int) -> float:
    raw = row[col]
    if raw is None or not str(raw).strip() or str(raw).strip().lower() == "nan":
        raise ValueError(f"{path}: row {row_idx} missing numeric value in required column {col!r}")
    return float(raw)


def _format_block_label(chunk_raw: str) -> str:
    if chunk_raw == "auto":
        return f"auto ({AUTO_BLOCK_DEFAULT})"
    if chunk_raw == "fullbatch":
        return "full batch"
    val = int(chunk_raw)
    return f"{val:,}".replace(",", "{,}")


def load_250_rows(summary_csv: Path) -> list[dict[str, object]]:
    """Load strictly ``max_iter == 250`` rows, failing closed on missing files/columns."""
    if not summary_csv.is_file():
        raise FileNotFoundError(f"Missing required CPU block-sweep summary CSV: {summary_csv}")
    parsed: list[dict[str, object]] = []
    with summary_csv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        cols = set(reader.fieldnames or [])
        missing = [c for c in REQUIRED_COLUMNS if c not in cols]
        if missing:
            raise KeyError(f"{summary_csv}: missing required column(s) {missing}")
        for idx, row in enumerate(reader, start=2):
            if int(float(row["max_iter"])) != TARGET_BUDGET:
                continue
            impl = row["impl"].strip()
            chunk = row["chunk"].strip()
            if not impl or not chunk:
                raise ValueError(f"{summary_csv}: row {idx} has empty 'impl' or 'chunk'")
            parsed.append(
                {
                    "impl": impl,
                    "chunk": chunk,
                    "n_subjects": int(float(row["n_subjects"])),
                    "median": _require_float(row, "s_per_iter_per_1m_median", summary_csv, idx),
                    "p25_r1": _require_float(row, "s_per_iter_per_1m_p25_r1", summary_csv, idx),
                    "p75_r1": _require_float(row, "s_per_iter_per_1m_p75_r1", summary_csv, idx),
                    "mem_gb": _require_float(row, "mem_median", summary_csv, idx),
                }
            )
    if not parsed:
        raise ValueError(f"{summary_csv}: no rows found with max_iter == {TARGET_BUDGET}")
    return parsed


def _select_exact(rows: list[dict[str, object]], impl: str, chunk: str, path: Path) -> dict[str, object]:
    matches = [r for r in rows if r["impl"] == impl and r["chunk"] == chunk]
    if not matches:
        raise KeyError(
            f"{path}: missing required 250-iteration row for impl={impl!r}, chunk={chunk!r}"
        )
    return matches[0]


def _select_fastest(rows: list[dict[str, object]], impl: str, path: Path) -> dict[str, object]:
    """Select the fastest block evaluated on the full cohort (``n_subjects == max_n``).

    Excludes partial-cohort blocks (e.g., ``1,048,576`` evaluated on only 20 of 25
    recordings because shorter recordings have fewer than ``1,048,576`` samples).
    """
    candidates = [r for r in rows if r["impl"] == impl]
    if not candidates:
        raise KeyError(f"{path}: no 250-iteration rows found for impl={impl!r}")
    full_n = max(int(r["n_subjects"]) for r in rows)
    full_candidates = [r for r in candidates if int(r["n_subjects"]) == full_n]
    if not full_candidates:
        raise KeyError(
            f"{path}: no full-cohort (n_subjects == {full_n}) 250-iteration rows found for impl={impl!r}"
        )
    return min(full_candidates, key=lambda r: float(r["median"]))


def build_numpy_cpu_table(summary_csv: Path, dest: Path) -> str:
    rows = load_250_rows(summary_csv)

    jax_f64_fast = _select_fastest(rows, "jamica", summary_csv)
    jax_mix_fast = _select_fastest(rows, "jamica_mixed", summary_csv)

    selected_specs: list[tuple[str, str, dict[str, object]]] = [
        (
            r"\texttt{jamica} NumPy (CPU, float64)",
            f"auto ({AUTO_BLOCK_DEFAULT})",
            _select_exact(rows, "jamica_numpy", "auto", summary_csv),
        ),
        (
            r"\texttt{jamica} NumPy (CPU, mixed)",
            f"auto ({AUTO_BLOCK_DEFAULT})",
            _select_exact(rows, "jamica_numpy_mixed", "auto", summary_csv),
        ),
        (
            r"\texttt{jamica} JAX (CPU, float64)",
            _format_block_label(JAX_SMALLEST_BLOCK),
            _select_exact(rows, "jamica", JAX_SMALLEST_BLOCK, summary_csv),
        ),
        (
            r"\texttt{jamica} JAX (CPU, float64)",
            f"fastest ({_format_block_label(str(jax_f64_fast['chunk']))})",
            jax_f64_fast,
        ),
        (
            r"\texttt{jamica} JAX (CPU, mixed)",
            _format_block_label(JAX_SMALLEST_BLOCK),
            _select_exact(rows, "jamica_mixed", JAX_SMALLEST_BLOCK, summary_csv),
        ),
        (
            r"\texttt{jamica} JAX (CPU, mixed)",
            f"fastest ({_format_block_label(str(jax_mix_fast['chunk']))})",
            jax_mix_fast,
        ),
    ]

    lines: list[str] = [
        r"% Generated by scripts/paper/figures/make_tab_numpy_cpu.py -- do not hand-edit.",
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{",
        r"\textbf{CPU throughput of the \texttt{jamica} NumPy and JAX backends at 250 iterations.}",
        r"Table tennis recordings fitted on 64 CPU cores (AMD EPYC~9655) at a 250-iteration budget.",
        r"The NumPy backend is evaluated at its default \texttt{auto} block size ($B=512$ at 64 cores);",
        r"the JAX CPU backend is shown at its smallest evaluated block size ($B=1{,}024$) and at its",
        r"fastest full-cohort block size (evaluated across all $N=25$ recordings, excluding partial",
        r"blocks such as $1{,}048{,}576$ with $N=20$). Per-iteration times are normalised to $10^6$",
        r"samples and report the selected cohort median alongside the unselected",
        r"first-run (\texttt{r1}) 25th--75th percentiles across recordings.",
        r"}",
        r"\label{tab:numpy-cpu}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{llcccc}",
        r"\toprule",
        r"Backend \& precision & Block size & $N$ & "
        r"\shortstack{Median\\(s/iter per 1M)} & "
        r"\shortstack{Unselected \texttt{r1} Q25--Q75\\(s/iter per 1M)} & "
        r"\shortstack{Peak RSS\\(GiB)} \\",
        r"\midrule",
    ]
    for idx, (label, block_desc, rec) in enumerate(selected_specs):
        if idx == 2:
            lines.append(r"\midrule")
        lines.append(
            f"{label} & {block_desc} & ${int(rec['n_subjects'])}$ & "
            f"${float(rec['median']):.3f}$ & "
            f"$[{float(rec['p25_r1']):.3f},\\, {float(rec['p75_r1']):.3f}]$ & "
            f"${float(rec['mem_gb']):.2f}$ \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    tex = "\n".join(lines)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(tex, encoding="utf-8", newline="\n")
    return tex


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    add_path_args(ap)
    args, _ = ap.parse_known_args(argv)
    configure_paths(args.results_root, args.out)
    summary_csv = _find_cpu_block_sweep_csv()
    dest = out("tab_numpy_cpu.tex")
    build_numpy_cpu_table(summary_csv, dest)
    print(f"wrote {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
