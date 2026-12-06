#!/usr/bin/env python3
"""Post-sweep slow-fit quality control for CPU block-size sweeps.

Detects occasional whole-fit slow outliers in PyTorch/OpenMP runners
(``pyamica_torch`` and ``pamica_torch``) on multi-NUMA CPU nodes by comparing
each subject/implementation cell against the median of the same subject's
neighbouring block sizes:

- ``pyamica_torch``: uses ``steady_iter_s`` (per-iteration steady timing)
- ``pamica_torch``: uses ``fit_time_s / n_iter`` (mean per-iteration wall time)

A cell is flagged when ``metric_value > threshold * neighbour_median``
(default ``threshold = 1.2``). Outputs a structured JSON report, an optional
TSV table, and an actionable stdout list of cells to delete and rerun.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import sys
from pathlib import Path
from typing import Any, Sequence

CANONICAL_BLOCK_ORDER: tuple[str, ...] = (
    "1024",
    "4096",
    "16384",
    "65536",
    "262144",
    "524288",
    "1048576",
    "full",
)

DEFAULT_TARGET_IMPLS: tuple[str, ...] = (
    "pyamica_torch",
    "pamica_torch",
)

IMPL_TO_SWEEP_CLI: dict[str, str] = {
    "pyamica_torch": "pyamica",
    "pamica_torch": "pamica",
    "scott_huberty_torch": "scott_huberty",
    "amica_python_jax_chunked": "jamica",
    "amica_python_jax": "jamica",
    "amica_python_jax_mixed_chunked": "jamica_mixed",
    "amica_python_jax_mixed": "jamica_mixed",
    "amica_python_numpy_chunked": "jamica_numpy",
    "amica_python_numpy": "jamica_numpy",
    "amica_python_numpy_mixed_chunked": "jamica_numpy_mixed",
    "amica_python_numpy_mixed": "jamica_numpy_mixed",
    "fortran_amica17": "fortran",
}

_CELL_DIR_RE = re.compile(r"^c(?P<chunk>[0-9]+|full|auto)_i(?P<iters>[0-9]+)_r(?P<rep>[0-9]+)$")
_RESULT_FILE_RE = re.compile(
    r"^(?P<impl>.+)_sub-(?P<subj>[0-9]+)_seed(?P<seed>[0-9]+)_result\.json$"
)


def block_sort_key(chunk_size: str) -> tuple[int, int, str]:
    """Deterministic ascending order of block sizes with ``full`` last."""
    ch = str(chunk_size).strip().lower()
    if ch in CANONICAL_BLOCK_ORDER:
        return (0, CANONICAL_BLOCK_ORDER.index(ch), ch)
    if ch.isdigit():
        return (1, int(ch), ch)
    if ch == "full":
        return (2, 0, ch)
    return (3, 0, ch)


def extract_per_iter_metric(doc: dict[str, Any], impl: str) -> tuple[str, float] | None:
    """Return ``(metric_name, seconds_per_iter)`` for ``impl`` or ``None`` if unusable."""
    if doc.get("is_warmup") is True or doc.get("error"):
        return None
    if impl == "pyamica_torch":
        val = doc.get("steady_iter_s")
        if val is not None and float(val) > 0.0:
            return ("steady_iter_s", float(val))
        return None
    if impl == "pamica_torch":
        fit_s = doc.get("fit_time_s")
        n_iter = doc.get("n_iter")
        if fit_s is not None and n_iter is not None and float(fit_s) > 0.0 and int(n_iter) > 0:
            return ("fit_time_s/n_iter", float(fit_s) / int(n_iter))
        return None
    val = doc.get("steady_iter_s")
    if val is not None and float(val) > 0.0:
        return ("steady_iter_s", float(val))
    fit_s = doc.get("fit_time_s")
    n_iter = doc.get("n_iter")
    if fit_s is not None and n_iter is not None and float(fit_s) > 0.0 and int(n_iter) > 0:
        return ("fit_time_s/n_iter", float(fit_s) / int(n_iter))
    return None


def scan_sweep_cells(
    root: Path,
    *,
    device: str = "cpu",
    max_iter: int = 250,
    rep: int = 1,
    impls: Sequence[str] = DEFAULT_TARGET_IMPLS,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Scan ``<root>/<device>/c<chunk>_i<max_iter>_r<rep>/`` for valid target cells."""
    root = Path(root)
    dev_dir = root / device if (root / device).is_dir() else root
    wanted = set(impls)
    cells: list[dict[str, Any]] = []
    if not dev_dir.is_dir():
        return cells

    for cell_dir in sorted(dev_dir.iterdir()):
        if not cell_dir.is_dir() or cell_dir.name == "warmup":
            continue
        dm = _CELL_DIR_RE.match(cell_dir.name)
        if not dm:
            continue
        if int(dm.group("iters")) != int(max_iter) or int(dm.group("rep")) != int(rep):
            continue
        chunk_str = dm.group("chunk")
        if chunk_str == "auto":
            continue

        for jf in sorted(cell_dir.glob("*_result.json")):
            fm = _RESULT_FILE_RE.match(jf.name)
            if not fm:
                continue
            impl = fm.group("impl")
            if impl not in wanted:
                continue
            if int(fm.group("seed")) != int(seed):
                continue
            subj_id = int(fm.group("subj"))
            try:
                doc = json.loads(jf.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(doc, dict):
                continue
            metric = extract_per_iter_metric(doc, impl)
            if metric is None:
                continue
            metric_name, metric_value = metric
            cells.append(
                {
                    "subject": f"sub-{subj_id:02d}",
                    "subject_id": subj_id,
                    "impl": impl,
                    "chunk_size": chunk_str,
                    "metric_name": metric_name,
                    "metric_value": metric_value,
                    "fit_time_s": float(doc["fit_time_s"]) if doc.get("fit_time_s") is not None else None,
                    "n_iter": int(doc["n_iter"]) if doc.get("n_iter") is not None else None,
                    "slot_id": doc.get("slot_id"),
                    "numactl_cpulist": doc.get("numactl_cpulist"),
                    "result_path": str(jf),
                }
            )
    return cells


def detect_slow_fits(
    cells: Sequence[dict[str, Any]],
    *,
    threshold: float = 1.2,
    neighbour_window: int = 1,
) -> dict[str, Any]:
    """Flag cells whose per-iteration time exceeds ``threshold * neighbour_median``.

    For each ``(subject, impl)`` group sorted by canonical block size, each block
    at position ``i`` is compared against the median of its immediate available
    neighbours within ``neighbour_window`` steps on either side (excluding ``i``
    itself). Edge blocks (smallest and largest available chunk for that subject)
    use their available one-sided neighbour(s).
    """
    if threshold <= 1.0:
        raise ValueError(f"threshold must be > 1.0, got {threshold}")
    if neighbour_window < 1:
        raise ValueError(f"neighbour_window must be >= 1, got {neighbour_window}")

    grouped: dict[tuple[int, str], list[dict[str, Any]]] = {}
    for c in cells:
        grouped.setdefault((int(c["subject_id"]), str(c["impl"])), []).append(c)

    flagged: list[dict[str, Any]] = []
    evaluated_count = 0
    skipped_singleton_groups = 0

    for (subj_id, impl), grp in sorted(grouped.items()):
        ordered = sorted(grp, key=lambda r: block_sort_key(str(r["chunk_size"])))
        k = len(ordered)
        if k < 2:
            skipped_singleton_groups += 1
            continue
        for i, row in enumerate(ordered):
            nbr_indices = [
                j
                for j in range(max(0, i - neighbour_window), min(k, i + neighbour_window + 1))
                if j != i
            ]
            if not nbr_indices:
                continue
            evaluated_count += 1
            nbr_rows = [ordered[j] for j in nbr_indices]
            nbr_vals = [float(r["metric_value"]) for r in nbr_rows]
            nbr_med = float(statistics.median(nbr_vals))
            val = float(row["metric_value"])
            ratio = val / nbr_med
            if ratio > threshold:
                impl_cli = IMPL_TO_SWEEP_CLI.get(impl, impl)
                flagged.append(
                    {
                        "subject": row["subject"],
                        "subject_id": subj_id,
                        "impl": impl,
                        "chunk_size": str(row["chunk_size"]),
                        "metric_name": row["metric_name"],
                        "metric_value": round(val, 6),
                        "neighbour_chunks": [str(r["chunk_size"]) for r in nbr_rows],
                        "neighbour_median": round(nbr_med, 6),
                        "ratio": round(ratio, 4),
                        "threshold": threshold,
                        "fit_time_s": row.get("fit_time_s"),
                        "n_iter": row.get("n_iter"),
                        "slot_id": row.get("slot_id"),
                        "numactl_cpulist": row.get("numactl_cpulist"),
                        "result_path": row["result_path"],
                        "rerun_target": {
                            "subject_id": subj_id,
                            "impl_cli": impl_cli,
                            "chunk": str(row["chunk_size"]),
                            "remove_path": row["result_path"],
                        },
                    }
                )

    affected_subjects = sorted({f["subject_id"] for f in flagged})
    return {
        "threshold": threshold,
        "neighbour_window": neighbour_window,
        "total_cells_scanned": len(cells),
        "total_cells_evaluated": evaluated_count,
        "skipped_singleton_groups": skipped_singleton_groups,
        "n_flagged": len(flagged),
        "affected_subjects": affected_subjects,
        "flagged_cells": flagged,
    }


def write_tsv(report: dict[str, Any], out_path: Path) -> None:
    """Write flagged cells as a tab-separated table for easy filtering."""
    cols = [
        "subject",
        "impl",
        "chunk_size",
        "metric_name",
        "metric_value",
        "neighbour_chunks",
        "neighbour_median",
        "ratio",
        "slot_id",
        "numactl_cpulist",
        "rerun_impl_cli",
        "result_path",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(cols)
        for item in report["flagged_cells"]:
            w.writerow(
                [
                    item["subject"],
                    item["impl"],
                    item["chunk_size"],
                    item["metric_name"],
                    f"{item['metric_value']:.6f}",
                    ",".join(item["neighbour_chunks"]),
                    f"{item['neighbour_median']:.6f}",
                    f"{item['ratio']:.4f}",
                    "" if item["slot_id"] is None else item["slot_id"],
                    "" if item["numactl_cpulist"] is None else item["numactl_cpulist"],
                    item["rerun_target"]["impl_cli"],
                    item["result_path"],
                ]
            )


def format_summary(report: dict[str, Any]) -> str:
    """Render a concise human-readable QC table and actionable rerun hints."""
    lines = [
        f"[qc_slow_fits] scanned={report['total_cells_scanned']} "
        f"evaluated={report['total_cells_evaluated']} "
        f"flagged={report['n_flagged']} "
        f"(threshold>{report['threshold']:.2f}x, window={report['neighbour_window']})"
    ]
    if not report["flagged_cells"]:
        lines.append("  All evaluated cells within threshold; no reruns needed.")
        return "\n".join(lines)

    lines.append(
        f"  {'subject':7s} {'impl':15s} {'chunk':8s} {'metric':17s} "
        f"{'value':>8s} {'nbr_med':>8s} {'ratio':>6s}  neighbours"
    )
    for item in report["flagged_cells"]:
        nbrs = ",".join(item["neighbour_chunks"])
        lines.append(
            f"  {item['subject']:7s} {item['impl']:15s} {item['chunk_size']:8s} "
            f"{item['metric_name']:17s} {item['metric_value']:8.4f} "
            f"{item['neighbour_median']:8.4f} {item['ratio']:6.3f}  [{nbrs}]"
        )
    subj_csv = ",".join(str(s) for s in report["affected_subjects"])
    lines.append("")
    lines.append("Actionable rerun steps:")
    lines.append("  1) Remove only the flagged result JSONs listed in result_path:")
    for item in report["flagged_cells"]:
        lines.append(f"     rm -f {item['result_path']}")
    lines.append(
        f"  2) Re-run only the affected subject shard(s) (--skip-existing preserves all clean cells):"
    )
    lines.append(
        f"     sbatch --account=rrg-kjerbi_cpu --exclude=fc30620 --array={subj_csv} submit_chunk_sweep_cpu.sh"
    )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Post-sweep slow-fit QC for pyamica_torch and pamica_torch CPU sweep cells."
    )
    ap.add_argument("--root", type=Path, required=True, help="Sweep results root (or <root>/<device>)")
    ap.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    ap.add_argument("--max-iter", type=int, default=250)
    ap.add_argument("--rep", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--impls",
        default=",".join(DEFAULT_TARGET_IMPLS),
        help="Comma-separated result implementation keys to check (default: pyamica_torch,pamica_torch)",
    )
    ap.add_argument("--threshold", type=float, default=1.2)
    ap.add_argument("--neighbour-window", type=int, default=1)
    ap.add_argument("--json-out", type=Path, default=None)
    ap.add_argument("--tsv-out", type=Path, default=None)
    ap.add_argument("--fail-on-flagged", action="store_true")
    args = ap.parse_args(argv)

    impls = [x.strip() for x in args.impls.split(",") if x.strip()]
    cells = scan_sweep_cells(
        args.root,
        device=args.device,
        max_iter=args.max_iter,
        rep=args.rep,
        impls=impls,
        seed=args.seed,
    )
    report = detect_slow_fits(
        cells,
        threshold=args.threshold,
        neighbour_window=args.neighbour_window,
    )
    print(format_summary(report))
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.tsv_out is not None:
        write_tsv(report, args.tsv_out)
    if args.fail_on_flagged and report["n_flagged"] > 0:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
