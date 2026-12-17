#!/usr/bin/env python3
"""Build ``MANIFEST.tsv`` and per-study ``STUDY.md`` files for the paper archive.

``MANIFEST.tsv`` follows the exact schema in ``jamica_paper_results/README.md``:
    path, sha256, jamica_version, jamica_commit, benchmark_commit, cluster, job_id, date

Commit resolution order for JSON files:
  1. Top-level ``benchmark_commit``
  2. ``provenance.harness_commit`` / ``provenance.benchmark_commit`` / nested ``provenance.{full_batch,chunked}.harness_commit``
  3. ``_run.harness_commit`` / ``_run.provenance.harness_commit``
  4. Optional ``commit_map.tsv`` fallback (columns: ``path, commit, evidence``)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

MANIFEST_COLUMNS = [
    "path",
    "sha256",
    "jamica_version",
    "jamica_commit",
    "benchmark_commit",
    "cluster",
    "job_id",
    "date",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_commit_map(path: Path | None) -> dict[str, str]:
    if path is None or not path.is_file():
        return {}
    out: dict[str, str] = {}
    with path.open("r", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            p = (r.get("path") or "").strip()
            c = (r.get("commit") or "").strip()
            if p and c:
                out[p] = c
    return out


def extract_json_metadata(path: Path, rel_path: str, commit_map: dict[str, str]) -> dict[str, str]:
    meta = {
        "jamica_version": "",
        "jamica_commit": "",
        "benchmark_commit": "",
        "cluster": "",
        "job_id": "",
        "date": "",
    }
    if path.suffix.lower() == ".json":
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            d = {}
        if isinstance(d, dict):
            prov = d.get("provenance") if isinstance(d.get("provenance"), dict) else {}
            run = d.get("_run") if isinstance(d.get("_run"), dict) else {}
            run_prov = run.get("provenance") if isinstance(run.get("provenance"), dict) else {}
            fb_prov = prov.get("full_batch") if isinstance(prov.get("full_batch"), dict) else {}
            sl = prov.get("slurm") if isinstance(prov.get("slurm"), dict) else {}
            if not sl and isinstance(d.get("slurm"), dict):
                sl = d["slurm"]
            if not sl and isinstance(run.get("slurm"), dict):
                sl = run["slurm"]

            bm = (
                d.get("benchmark_commit")
                or d.get("harness_commit")
                or prov.get("harness_commit")
                or prov.get("benchmark_commit")
                or run.get("harness_commit")
                or run.get("benchmark_commit")
                or run_prov.get("harness_commit")
                or fb_prov.get("harness_commit")
                or ""
            )
            jv = (
                d.get("jamica_version")
                or d.get("package_version")
                or prov.get("jamica_version")
                or run_prov.get("jamica_version")
                or ""
            )
            jc = (
                d.get("jamica_commit")
                or d.get("package_commit")
                or prov.get("jamica_commit")
                or run.get("jamica_commit")
                or run_prov.get("jamica_commit")
                or ""
            )
            cl = (
                sl.get("SLURM_CLUSTER_NAME")
                or sl.get("slurm_cluster_name")
                or ""
            )
            jid = (
                sl.get("SLURM_ARRAY_JOB_ID")
                or sl.get("SLURM_JOB_ID")
                or sl.get("slurm_array_job_id")
                or sl.get("slurm_job_id")
                or run.get("slurm_job_id")
                or d.get("slurm_job_id")
                or ""
            )
            ts = str(run.get("timestamp") or d.get("timestamp") or "")
            meta["jamica_version"] = str(jv)
            meta["jamica_commit"] = str(jc)
            meta["benchmark_commit"] = str(bm)
            meta["cluster"] = str(cl)
            meta["job_id"] = str(jid)
            meta["date"] = ts[:10] if len(ts) >= 10 else ""

    if not meta["benchmark_commit"] and rel_path in commit_map:
        meta["benchmark_commit"] = commit_map[rel_path]
    if not meta["cluster"]:
        low = rel_path.lower()
        if low.startswith("fir/") or "/fir/" in low:
            meta["cluster"] = "fir"
        elif low.startswith("tamia/") or "/tamia/" in low:
            meta["cluster"] = "tamia"
    if not meta["job_id"]:
        m = re.search(r"(\d{6,8})", path.name)
        if m:
            meta["job_id"] = m.group(1)
    if not meta["date"]:
        mtime = os.lstat(path).st_mtime
        meta["date"] = datetime.fromtimestamp(mtime, tz=timezone.utc).strftime("%Y-%m-%d")
    return meta


def build_manifest(root: Path, out_tsv: Path, commit_map_path: Path | None = None) -> list[dict[str, str]]:
    """Walk ``root`` and emit ``MANIFEST.tsv``."""
    cmap = load_commit_map(commit_map_path)
    rows: list[dict[str, str]] = []
    for fp in sorted(root.rglob("*")):
        if not fp.is_file() or fp == out_tsv:
            continue
        rel = fp.relative_to(root).as_posix()
        meta = extract_json_metadata(fp, rel, cmap)
        rows.append({
            "path": rel,
            "sha256": sha256_file(fp),
            **meta,
        })
    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    with out_tsv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=MANIFEST_COLUMNS, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return rows


def render_study_md(spec: dict, figures_commit: str | None = None) -> str:
    """Render a standardized ``STUDY.md`` from a study metadata dict."""
    fig_commit = str(spec.get("figures_commit") or figures_commit or "").strip()
    figures_line = (
        f"- **Figures built from:** `{fig_commit}`"
        if fig_commit
        else "- **Figures built from:** (not yet built)"
    )
    lines = [
        f"# Study: `{spec['study']}`",
        "",
        f"- **Summary:** {spec.get('summary', '')}",
        f"- **Cluster(s):** {', '.join(spec.get('clusters', []))}",
        f"- **Job ID(s):** {', '.join(str(j) for j in spec.get('job_ids', []))}",
        f"- **jamica commit:** `{spec.get('jamica_commit', '')}`",
        f"- **jamica-benchmark commit(s):** {', '.join(f'`{c}`' for c in spec.get('benchmark_commits', []))}",
        figures_line,
        "",
        "## Settings",
        "",
    ]
    for k, v in (spec.get("settings") or {}).items():
        lines.append(f"- `{k}`: {v}")
    lines.extend(["", "## Flagged or Excluded Runs", ""])
    flagged = spec.get("flagged_runs") or []
    if flagged:
        for item in flagged:
            lines.append(f"- {item}")
    else:
        lines.append("- None.")
    lines.append("")
    return "\n".join(lines)


def write_study_docs(
    studies_json: Path,
    results_root: Path,
    figures_commit: str | None = None,
) -> list[Path]:
    """Write ``<results_root>/<study>/STUDY.md`` for each entry in ``studies_json``."""
    specs = json.loads(studies_json.read_text(encoding="utf-8"))
    written: list[Path] = []
    for spec in specs:
        target = results_root / spec["study"] / "STUDY.md"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(render_study_md(spec, figures_commit=figures_commit), encoding="utf-8")
        written.append(target)
    return written


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True, help="Root directory to index into MANIFEST.tsv")
    ap.add_argument("--out-manifest", type=Path, required=True)
    ap.add_argument("--commit-map", type=Path, default=None)
    ap.add_argument("--studies-json", type=Path, default=None)
    ap.add_argument("--study-results-root", type=Path, default=None)
    ap.add_argument(
        "--figures-commit",
        type=str,
        default=None,
        help="Git commit SHA used to build figures/tables, recorded in each STUDY.md under 'Figures built from'.",
    )
    args = ap.parse_args(argv)

    build_manifest(args.root, args.out_manifest, commit_map_path=args.commit_map)
    if args.studies_json is not None and args.study_results_root is not None:
        write_study_docs(args.studies_json, args.study_results_root, figures_commit=args.figures_commit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
