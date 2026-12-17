#!/usr/bin/env python3
"""Consolidate CPU and GPU node-sharing interference checks into one summary table.

Reads ``interference_summary.json`` and/or per-run ``*_alone_*_target.json`` and
``*_packed_*_target.json`` records emitted by ``interference_check.py``.

Output: ``<out_dir>/node_sharing_summary.csv``
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

TARGET_RE = re.compile(
    r"^(?P<impl>.+?)_(?P<mode>alone|packed|full_packed)_r(?P<rep>\d+)_slot(?P<slot>\d+)_target\.json$"
)


def _metric_s(doc: dict) -> float | None:
    for k in ("steady_iter_s", "fit_time_s"):
        v = doc.get(k)
        if v is not None:
            try:
                x = float(v)
                if np.isfinite(x):
                    return x
            except (TypeError, ValueError):
                pass
    return None


def _extract_job_id(doc: dict, path: Path) -> str:
    prov = doc.get("provenance") if isinstance(doc.get("provenance"), dict) else {}
    sl = prov.get("slurm") if isinstance(prov.get("slurm"), dict) else {}
    jid = sl.get("SLURM_ARRAY_JOB_ID") or sl.get("SLURM_JOB_ID") or doc.get("slurm_job_id")
    if jid:
        return str(jid)
    m = re.search(r"(\d{6,8})", str(path))
    return m.group(1) if m else ""


def _fallback_dir_job_ids(root: Path) -> set[str]:
    """Infer Slurm job ID(s) from sibling Slurm log filenames when JSON provenance lacks one."""
    found: set[str] = set()
    for base in (root, root.parent):
        if not base.is_dir():
            continue
        for log_p in sorted(base.glob("*.out")):
            m = re.search(r"-(\d{6,8})\.out$", log_p.name)
            if m:
                found.add(m.group(1))
        if found:
            break
    return found


def consolidate_node_sharing(entries: list[tuple[str, str, Path]]) -> list[dict]:
    """Consolidate ``(cluster, layout, results_dir)`` entries into summary rows."""
    out: list[dict] = []
    for cluster, layout, root in entries:
        if not root.exists():
            continue
        grouped: dict[str, dict[str, list[float]]] = defaultdict(lambda: {"alone": [], "packed": []})
        job_ids: dict[str, set[str]] = defaultdict(set)
        all_root_jids: set[str] = set()
        metric_name: dict[str, str] = {}

        for fp in sorted(root.rglob("*_target.json")):
            if "warmup" in fp.parts or fp.name.startswith("warmup_"):
                continue
            m = TARGET_RE.match(fp.name)
            if not m:
                continue
            d = json.loads(fp.read_text(encoding="utf-8"))
            if d.get("is_warmup") or d.get("error"):
                continue
            val = _metric_s(d)
            if val is None:
                continue
            impl = str(d.get("implementation") or m["impl"])
            bucket = "alone" if m["mode"] == "alone" else "packed"
            grouped[impl][bucket].append(val)
            metric_name[impl] = "steady_iter_s" if d.get("steady_iter_s") is not None else "fit_time_s"
            jid = _extract_job_id(d, fp)
            if jid:
                job_ids[impl].add(jid)
                all_root_jids.add(jid)

        dir_fallback_jids = all_root_jids or _fallback_dir_job_ids(root)
        for impl in sorted(grouped):
            alone = grouped[impl]["alone"]
            packed = grouped[impl]["packed"]
            a_med = float(np.median(alone)) if alone else None
            p_med = float(np.median(packed)) if packed else None
            ratio = (p_med / a_med) if (a_med and p_med and a_med > 0) else None
            row_jids = job_ids[impl] or dir_fallback_jids
            out.append({
                "cluster": cluster,
                "layout": layout,
                "implementation": impl,
                "metric": metric_name.get(impl, ""),
                "n_alone": len(alone),
                "n_packed": len(packed),
                "alone_median_s": a_med,
                "packed_median_s": p_med,
                "slowdown_ratio": ratio,
                "job_ids": ",".join(sorted(row_jids)),
            })
    return out


def parse_entry_spec(spec: str) -> tuple[str, str, Path]:
    parts = spec.split(":", 2)
    if len(parts) != 3:
        raise argparse.ArgumentTypeError(f"Expected CLUSTER:LAYOUT:PATH, got {spec!r}")
    return parts[0], parts[1], Path(parts[2])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--entry",
        action="append",
        required=True,
        type=parse_entry_spec,
        help="Repeatable CLUSTER:LAYOUT:PATH specification",
    )
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args(argv)

    rows = consolidate_node_sharing(args.entry)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = args.out_dir / "node_sharing_summary.csv"
    fields = [
        "cluster", "layout", "implementation", "metric", "n_alone", "n_packed",
        "alone_median_s", "packed_median_s", "slowdown_ratio", "job_ids",
    ]
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in fields})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
