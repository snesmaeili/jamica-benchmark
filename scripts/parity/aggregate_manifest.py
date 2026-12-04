#!/usr/bin/env python
"""Aggregate the parity campaign and fail on missing or failed cells."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.parity.parity_manifest import manifest_rows


def _load_expected_rows(manifest_path: Path | None, device_filter: str | None) -> list[dict]:
    if manifest_path is not None:
        with manifest_path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
    else:
        rows = list(manifest_rows())
    if device_filter:
        target = device_filter.strip().lower()
        rows = [row for row in rows if (row.get("device") or "cpu").strip().lower() == target]
    return rows


def _collect_provenance_summary(records: dict[str, dict]) -> dict:
    fortran_shas = sorted(
        {
            str(p["fortran_sha256"])
            for p in records.values()
            if p.get("fortran_sha256")
        }
    )
    jamica_commits = sorted(
        {
            str((p.get("jamica_provenance") or {}).get("jamica_commit"))
            for p in records.values()
            if (p.get("jamica_provenance") or {}).get("jamica_commit")
        }
    )
    jamica_versions = sorted(
        {
            str((p.get("jamica_provenance") or {}).get("jamica_version"))
            for p in records.values()
            if (p.get("jamica_provenance") or {}).get("jamica_version")
        }
    )
    harness_commits = sorted(
        {
            str(repo["commit"])
            for p in records.values()
            for repo in (p.get("provenance") or {}).get("repositories", [])
            if repo.get("commit")
        }
    )
    consistent = (
        len(fortran_shas) <= 1
        and len(jamica_commits) <= 1
        and len(harness_commits) <= 1
    )
    return {
        "fortran_sha256s": fortran_shas,
        "jamica_commits": jamica_commits,
        "jamica_versions": jamica_versions,
        "harness_commits": harness_commits,
        "provenance_consistent": consistent,
    }


def _summarize_free_init(records: dict[str, dict]) -> dict | None:
    free = [
        p
        for p in records.values()
        if not bool(p.get("cell", {}).get("fix_init", True))
    ]
    if not free:
        return None
    rel_ll = [float(p["metrics"]["final_ll_relative_difference"]) for p in free]
    worst_r = [float(p["metrics"]["worst_matched_row_correlation"]) for p in free]
    return {
        "n_seeds": len(free),
        "seeds": sorted(int(p["cell"]["seed"]) for p in free),
        "final_ll_relative_difference": {
            "median": float(np.median(rel_ll)),
            "min": float(np.min(rel_ll)),
            "max": float(np.max(rel_ll)),
        },
        "worst_matched_row_correlation": {
            "median": float(np.median(worst_r)),
            "min": float(np.min(worst_r)),
            "max": float(np.max(worst_r)),
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--device", type=str, default=None, help="Optional filter: cpu or gpu")
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    expected_rows = _load_expected_rows(args.manifest, args.device)
    expected = {row["cell_id"] for row in expected_rows}
    records = {}
    for path in sorted(args.input_dir.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        cell_id = payload.get("cell", {}).get("cell_id")
        if cell_id in expected:
            records[cell_id] = payload
    missing = sorted(expected - records.keys())
    if missing:
        raise RuntimeError(f"missing parity cells: {missing}")

    rows = []
    for cell_id in sorted(expected):
        payload = records[cell_id]
        scalar_metrics = {
            k: v
            for k, v in payload["metrics"].items()
            if not isinstance(v, (dict, list))
        }
        timing = payload.get("timing") or {}
        rows.append(
            {
                **payload["cell"],
                **scalar_metrics,
                **timing,
                "fortran_sha256": payload.get("fortran_sha256"),
                "passed": payload["passed"],
                "failed_checks": ",".join(
                    name for name, passed in payload["checks"].items() if not passed
                ),
            }
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(args.output_dir / "parity_cells.csv", index=False)

    summary = {
        "schema_version": 2,
        "manifest": str(args.manifest) if args.manifest else "scripts.parity.parity_manifest",
        "device_filter": args.device,
        "expected_cells": len(expected),
        "passing_cells": int(frame.passed.sum()),
        "all_passed": bool(frame.passed.all()),
        "failed_cells": frame.loc[~frame.passed, "cell_id"].tolist(),
        "provenance": _collect_provenance_summary(records),
    }
    free_summary = _summarize_free_init(records)
    if free_summary is not None:
        summary["free_init_summary"] = free_summary

    (args.output_dir / "parity_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary))
    if not summary["all_passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
