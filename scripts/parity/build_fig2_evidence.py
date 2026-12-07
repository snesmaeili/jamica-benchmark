#!/usr/bin/env python
"""Build validated Fig 2 / Table S8 parity evidence from raw parity campaign JSONs.

Produces:
  - ``fig2_reference_evidence.json`` (schema v2, with pinned ``jamica`` and
    Fortran SHA-256 provenance, structured ``fixture`` metadata on every
    ``panel_a`` row, and multi-seed ``free_init_summary`` spread)
  - ``fig2_reference_density.csv`` (component- and mixture-aligned density
    parameters ``alpha, mu, beta, rho`` for the ``K=3`` Newton fixed-init cell)

``complete`` is set to ``True`` ONLY when all required campaign sections
(parity ``panel_a`` + density + free-init + optional external ``backend``,
``chunking``, ``mne``, ``seed_robustness`` JSONs) are supplied and provenance
is consistent. Consumer scripts under ``scripts/paper/figures/`` will be wired
to this producer in B7-S1.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

DENSITY_COLUMNS = [
    "alpha_fortran",
    "alpha_python",
    "mu_fortran",
    "mu_python",
    "beta_fortran",
    "beta_python",
    "rho_fortran",
    "rho_python",
]

PANEL_A_CELL_SPEC = (
    ("single_K1_newton_no-reject", "6 channels, synthetic\nK=1, Newton"),
    ("single_K3_newton_no-reject", "6 channels, synthetic\nK=3, Newton"),
    ("single_K3_natgrad_no-reject", "6 channels, synthetic\nK=3, natural gradient"),
    ("real_ds004505_sub01_pca64_newton", "ds004505 sub-01\n64 PCs, 100 iterations"),
)

DEFAULT_LIMITATIONS = [
    "Parity comparisons apply to single-model AMICA (M=1) on the listed fixed- and free-initialisation fixtures only.",
    "Real-EEG Fortran parity covers one Table tennis recording (sub-01, 64 PCs, 100 iterations) rather than full-cohort fits.",
]


def _load_cell_jsons(input_dir: Path) -> dict[str, dict]:
    records: dict[str, dict] = {}
    for path in sorted(input_dir.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        cell_id = (payload.get("cell") or {}).get("cell_id")
        if cell_id:
            payload["_source_file"] = str(path)
            records[cell_id] = payload
    return records


def _provenance_block(records: list[dict]) -> dict:
    fortran_shas = sorted({str(r["fortran_sha256"]) for r in records if r.get("fortran_sha256")})
    jamica_commits = sorted(
        {
            str((r.get("jamica_provenance") or {}).get("jamica_commit"))
            for r in records
            if (r.get("jamica_provenance") or {}).get("jamica_commit")
        }
    )
    jamica_versions = sorted(
        {
            str((r.get("jamica_provenance") or {}).get("jamica_version"))
            for r in records
            if (r.get("jamica_provenance") or {}).get("jamica_version")
        }
    )
    return {
        "fortran_sha256s": fortran_shas,
        "jamica_commits": jamica_commits,
        "jamica_versions": jamica_versions,
        "consistent": len(fortran_shas) == 1 and len(jamica_commits) == 1,
    }


def _panel_a_row(payload: dict, label: str) -> dict:
    m = payload["metrics"]
    fx = payload.get("fixture") or {}
    cell = payload["cell"]
    rel_pct = 100.0 * float(m["final_ll_relative_difference"])
    return {
        "cell_id": cell["cell_id"],
        "label": label,
        "relative_ll_difference_pct": rel_pct,
        "absolute_ll_difference": float(m.get("final_ll_absolute_difference", 0.0)),
        "worst_row_correlation": float(m["worst_matched_row_correlation"]),
        "mean_row_correlation": float(m["mean_matched_row_correlation"]),
        "w_aligned_frobenius_rel": float(m.get("W_aligned_frobenius_rel", 0.0)),
        "fixture": {
            "fixture_type": cell.get("fixture_type", "synthetic"),
            "n_channels": int(fx.get("n_channels", cell.get("pcakeep", 6))),
            "n_samples": int(fx.get("n_samples", 12000)),
            "pcakeep": int(fx.get("pcakeep", cell.get("pcakeep", 6))),
            "max_iter": int(cell["max_iter"]),
            "seed": int(cell["seed"]),
            "fix_init": bool(cell.get("fix_init", True)),
        },
        "fortran_sha256": payload.get("fortran_sha256"),
        "jamica_commit": (payload.get("jamica_provenance") or {}).get("jamica_commit"),
        "source": payload.get("_source_file", cell["cell_id"]),
    }


def _write_density_csv(density_alignment: dict, csv_path: Path) -> int:
    n_rows = len(density_alignment["alpha_fortran"])
    for col in DENSITY_COLUMNS:
        if len(density_alignment.get(col, [])) != n_rows:
            raise ValueError(f"density column {col!r} length mismatch (expected {n_rows})")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(DENSITY_COLUMNS)
        for idx in range(n_rows):
            writer.writerow([density_alignment[col][idx] for col in DENSITY_COLUMNS])
    return n_rows


def build_evidence(
    input_dir: Path,
    output_dir: Path,
    *,
    backend_json: Path | None = None,
    chunking_json: Path | None = None,
    mne_json: Path | None = None,
    seed_robustness_json: Path | None = None,
) -> dict:
    records = _load_cell_jsons(input_dir)
    if not records:
        raise RuntimeError(f"no parity cell JSONs found in {input_dir}")

    panel_a = []
    used_records = []
    missing_panel_cells = []
    for cell_id, label in PANEL_A_CELL_SPEC:
        if cell_id in records:
            panel_a.append(_panel_a_row(records[cell_id], label))
            used_records.append(records[cell_id])
        else:
            missing_panel_cells.append(cell_id)

    # Free-init multi-seed summary
    free_records = sorted(
        (r for r in records.values() if not bool(r["cell"].get("fix_init", True))),
        key=lambda r: int(r["cell"]["seed"]),
    )
    free_init_summary = None
    if free_records:
        used_records.extend(free_records)
        rel_pcts = [100.0 * float(r["metrics"]["final_ll_relative_difference"]) for r in free_records]
        worst_rs = [float(r["metrics"]["worst_matched_row_correlation"]) for r in free_records]
        free_init_summary = {
            "n_seeds": len(free_records),
            "seeds": [int(r["cell"]["seed"]) for r in free_records],
            "max_iter": int(free_records[0]["cell"]["max_iter"]),
            "relative_ll_difference_pct": {
                "median": float(np.median(rel_pcts)),
                "min": float(np.min(rel_pcts)),
                "max": float(np.max(rel_pcts)),
            },
            "worst_row_correlation": {
                "median": float(np.median(worst_rs)),
                "min": float(np.min(worst_rs)),
                "max": float(np.max(worst_rs)),
            },
            "all_passed": all(bool(r.get("passed")) for r in free_records),
            "sources": [r.get("_source_file", r["cell"]["cell_id"]) for r in free_records],
        }

    # Optional GPU-vs-Fortran cell
    gpu_row = None
    if "gpu_K3_newton_no-reject" in records:
        gpu_rec = records["gpu_K3_newton_no-reject"]
        used_records.append(gpu_rec)
        gpu_row = _panel_a_row(gpu_rec, "6-ch synthetic\nK=3, Newton (GPU)")

    # Density CSV from K=3 Newton fixed-init cell
    density_cell = records.get("single_K3_newton_no-reject")
    if density_cell is None:
        raise RuntimeError("missing single_K3_newton_no-reject cell required for density CSV")
    density_alignment = density_cell["metrics"].get("density_alignment")
    if not density_alignment:
        raise RuntimeError("single_K3_newton_no-reject JSON missing metrics.density_alignment")

    output_dir.mkdir(parents=True, exist_ok=True)
    density_csv = output_dir / "fig2_reference_density.csv"
    n_aligned_terms = _write_density_csv(density_alignment, density_csv)

    density_meta = {
        "file": density_csv.name,
        "n_aligned_terms": n_aligned_terms,
        "cell_id": "single_K3_newton_no-reject",
        "fixture": density_cell.get("fixture"),
        "package_commit": (density_cell.get("jamica_provenance") or {}).get("jamica_commit"),
        "fortran_sha256": density_cell.get("fortran_sha256"),
        "row_scale_min": float(density_cell["metrics"].get("row_scale_min", 1.0)),
        "row_scale_max": float(density_cell["metrics"].get("row_scale_max", 1.0)),
        "source": density_cell.get("_source_file", "single_K3_newton_no-reject.json"),
    }

    external_sections = {}
    for name, path in (
        ("backend", backend_json),
        ("chunking", chunking_json),
        ("mne", mne_json),
        ("seed_robustness", seed_robustness_json),
    ):
        if path is not None:
            external_sections[name] = json.loads(path.read_text(encoding="utf-8"))

    prov = _provenance_block(used_records)
    complete = (
        not missing_panel_cells
        and free_init_summary is not None
        and free_init_summary["n_seeds"] >= 5
        and prov["consistent"]
        and all(k in external_sections for k in ("backend", "chunking", "mne"))
    )

    evidence = {
        "schema_version": 2,
        "figure": "Reference-implementation agreement and numerical interoperability",
        "complete": bool(complete),
        "missing_panel_cells": missing_panel_cells,
        "provenance": prov,
        "panel_a": panel_a,
        "density": density_meta,
        "free_init_summary": free_init_summary,
        "limitations": list(DEFAULT_LIMITATIONS),
        **({"gpu_vs_fortran": gpu_row} if gpu_row is not None else {}),
        **external_sections,
    }
    evidence_path = output_dir / "fig2_reference_evidence.json"
    evidence_path.write_text(
        json.dumps(evidence, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return evidence


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--backend-json", type=Path, default=None)
    parser.add_argument("--chunking-json", type=Path, default=None)
    parser.add_argument("--mne-json", type=Path, default=None)
    parser.add_argument("--seed-robustness-json", type=Path, default=None)
    args = parser.parse_args(argv)
    ev = build_evidence(
        args.input_dir,
        args.output_dir,
        backend_json=args.backend_json,
        chunking_json=args.chunking_json,
        mne_json=args.mne_json,
        seed_robustness_json=args.seed_robustness_json,
    )
    print(
        json.dumps(
            {
                "output": str(args.output_dir / "fig2_reference_evidence.json"),
                "density_csv": str(args.output_dir / "fig2_reference_density.csv"),
                "complete": ev["complete"],
                "panel_a_rows": len(ev["panel_a"]),
            }
        )
    )


if __name__ == "__main__":
    main()
