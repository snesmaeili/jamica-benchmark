#!/usr/bin/env python3
"""Aggregate the 20-seed Figure 2 known-topography recovery study.

Reads the 20 seed directories ``seed_0101`` .. ``seed_2020`` under a
``figure2_topography_20seeds`` campaign root, fails closed if any seed folder
is missing or records a ``jamica`` commit other than ``0820572``, and writes
the combined outputs under::

    <out_dir>/synthetic_v2/aggregated/fig2_topography_data/
        matched_topographies.csv          (combined across all 20 seeds, with ``data_seed``)
        topography_recovery_summary.csv   (20-seed summary per primary method)
        figure2_topography_maps.npz       (seed 101 scalp topographies for Panel D)
        figure2_topography_manifest.json  (seed 101 simulation & fit manifest)
        panel_d_selected_sources.csv      (seed 101 common difficult sources)
        method_configuration.csv          (seed 101 method configuration table)
        aggregation_audit.json            (20-seed provenance & summary audit)
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

import numpy as np

DEFAULT_EXPECTED_JAMICA_COMMIT = "0820572"
EXPECTED_SEED_PAIRS: tuple[tuple[str, int], ...] = tuple(
    (f"seed_{idx:02d}{idx:02d}", idx * 101) for idx in range(1, 21)
)
PRIMARY_METHODS: tuple[str, ...] = (
    "amica_3000",
    "amica_10000",
    "picard",
    "extended_infomax",
    "fastica",
)
PANEL_D_SEED_DIR = "seed_0101"
PANEL_D_COPY_FILES: tuple[str, ...] = (
    "figure2_topography_maps.npz",
    "figure2_topography_manifest.json",
    "panel_d_selected_sources.csv",
    "method_configuration.csv",
)
REQUIRED_MATCHED_COLS: tuple[str, ...] = ("method", "planted_source_index", "abs_r")


def _extract_jamica_commit(manifest: dict, manifest_path: Path) -> str:
    prov = manifest.get("provenance")
    if not isinstance(prov, dict):
        raise ValueError(f"{manifest_path}: missing 'provenance' mapping")
    jamica_prov = prov.get("jamica")
    commit = ""
    if isinstance(jamica_prov, dict):
        commit = str(jamica_prov.get("jamica_commit") or "").strip()
    if not commit:
        commit = str(prov.get("jamica_commit") or "").strip()
    if not commit:
        raise ValueError(f"{manifest_path}: missing 'provenance.jamica.jamica_commit'")
    return commit


def _extract_data_seed(manifest: dict, manifest_path: Path) -> int:
    sim = manifest.get("simulation")
    if not isinstance(sim, dict):
        raise ValueError(f"{manifest_path}: missing 'simulation' mapping")
    raw = sim.get("data_seed")
    if raw is None:
        raw = sim.get("seed")
    if raw is None:
        raise ValueError(f"{manifest_path}: missing 'simulation.data_seed'")
    try:
        return int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{manifest_path}: invalid 'simulation.data_seed'={raw!r}") from exc


def aggregate_fig2_topography(
    input_dir: Path,
    out_dir: Path,
    *,
    expected_jamica_commit: str = DEFAULT_EXPECTED_JAMICA_COMMIT,
) -> dict:
    """Validate and aggregate all 20 seed folders into ``fig2_topography_data``."""
    input_dir = Path(input_dir)
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Missing 20-seed topography input directory: {input_dir}")

    missing_dirs = [name for name, _ in EXPECTED_SEED_PAIRS if not (input_dir / name).is_dir()]
    if missing_dirs:
        raise FileNotFoundError(
            f"{input_dir}: missing {len(missing_dirs)} of {len(EXPECTED_SEED_PAIRS)} "
            f"expected seed folder(s): {missing_dirs}"
        )

    combined_rows: list[dict[str, object]] = []
    source_fieldnames: list[str] | None = None
    seed_commits: dict[str, str] = {}
    per_method_seed_medians: dict[str, list[float]] = {m: [] for m in PRIMARY_METHODS}
    per_method_all_abs_r: dict[str, list[float]] = {m: [] for m in PRIMARY_METHODS}

    for seed_name, expected_seed in EXPECTED_SEED_PAIRS:
        seed_dir = input_dir / seed_name
        manifest_path = seed_dir / "figure2_topography_manifest.json"
        matched_path = seed_dir / "matched_topographies.csv"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Missing manifest in {seed_dir}: {manifest_path}")
        if not matched_path.is_file():
            raise FileNotFoundError(f"Missing matched topographies CSV in {seed_dir}: {matched_path}")

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        commit = _extract_jamica_commit(manifest, manifest_path)
        if not commit.startswith(expected_jamica_commit):
            raise ValueError(
                f"{manifest_path}: jamica_commit {commit!r} does not match expected "
                f"{expected_jamica_commit!r}"
            )
        data_seed = _extract_data_seed(manifest, manifest_path)
        if data_seed != expected_seed:
            raise ValueError(
                f"{manifest_path}: simulation.data_seed={data_seed} does not match "
                f"folder {seed_name!r} (expected {expected_seed})"
            )
        seed_commits[seed_name] = commit

        by_method: dict[str, list[float]] = {m: [] for m in PRIMARY_METHODS}
        with matched_path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            cols = list(reader.fieldnames or [])
            missing_cols = [c for c in REQUIRED_MATCHED_COLS if c not in cols]
            if missing_cols:
                raise KeyError(f"{matched_path}: missing required column(s) {missing_cols}")
            if source_fieldnames is None:
                source_fieldnames = [c for c in cols if c != "data_seed"]
            for idx, row in enumerate(reader, start=2):
                method = str(row["method"]).strip()
                try:
                    abs_r = float(row["abs_r"])
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"{matched_path}: row {idx} has non-numeric abs_r={row['abs_r']!r}") from exc
                if not np.isfinite(abs_r):
                    raise ValueError(f"{matched_path}: row {idx} has non-finite abs_r={row['abs_r']!r}")
                out_row: dict[str, object] = {"data_seed": data_seed}
                for col in source_fieldnames:
                    out_row[col] = row.get(col, "")
                combined_rows.append(out_row)
                if method in by_method:
                    by_method[method].append(abs_r)

        for method in PRIMARY_METHODS:
            vals = by_method[method]
            if not vals:
                raise ValueError(f"{matched_path}: missing rows for primary method {method!r}")
            per_method_seed_medians[method].append(float(np.median(vals)))
            per_method_all_abs_r[method].extend(vals)

    # Verify seed 101 Panel-D files before writing anything
    seed101_dir = input_dir / PANEL_D_SEED_DIR
    for fname in PANEL_D_COPY_FILES:
        src = seed101_dir / fname
        if not src.is_file():
            raise FileNotFoundError(f"Missing seed-101 Panel D artifact: {src}")

    dest_dir = Path(out_dir) / "synthetic_v2" / "aggregated" / "fig2_topography_data"
    dest_dir.mkdir(parents=True, exist_ok=True)

    # Write combined matched_topographies.csv with data_seed column
    assert source_fieldnames is not None
    matched_out = dest_dir / "matched_topographies.csv"
    with matched_out.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["data_seed", *source_fieldnames],
            extrasaction="ignore",
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(combined_rows)

    # Copy seed-101 Panel-D files
    for fname in PANEL_D_COPY_FILES:
        shutil.copy2(seed101_dir / fname, dest_dir / fname)

    # Read seed-101 method_configuration.csv for display_name / actual_n_iter / stopping_reason
    cfg_lookup: dict[str, dict[str, str]] = {}
    with (seed101_dir / "method_configuration.csv").open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            cfg_lookup[str(row["method"]).strip()] = row

    summary_rows: list[dict[str, object]] = []
    summary_by_method: dict[str, dict[str, float]] = {}
    for method in PRIMARY_METHODS:
        seed_meds = np.asarray(per_method_seed_medians[method], dtype=float)
        all_vals = np.asarray(per_method_all_abs_r[method], dtype=float)
        sq1, smed, sq3 = np.quantile(seed_meds, [0.25, 0.50, 0.75])
        pq1, pmed, pq3 = np.quantile(all_vals, [0.25, 0.50, 0.75])
        cfg = cfg_lookup.get(method, {})
        summary_by_method[method] = {
            "n_seeds": int(seed_meds.size),
            "median_of_seed_medians_abs_r": float(smed),
            "q1_of_seed_medians_abs_r": float(sq1),
            "q3_of_seed_medians_abs_r": float(sq3),
            "min_of_seed_medians_abs_r": float(seed_meds.min()),
            "max_of_seed_medians_abs_r": float(seed_meds.max()),
        }
        summary_rows.append({
            "method": method,
            "display_name": cfg.get("display_name", method),
            "n_seeds": int(seed_meds.size),
            "n_planted_maps": int(all_vals.size),
            "median_of_seed_medians_abs_r": float(smed),
            "q1_of_seed_medians_abs_r": float(sq1),
            "q3_of_seed_medians_abs_r": float(sq3),
            "min_of_seed_medians_abs_r": float(seed_meds.min()),
            "max_of_seed_medians_abs_r": float(seed_meds.max()),
            "median_abs_r": float(pmed),
            "q1_abs_r": float(pq1),
            "q3_abs_r": float(pq3),
            "minimum_abs_r": float(all_vals.min()),
            "actual_n_iter": cfg.get("actual_n_iter", ""),
            "stopping_reason": cfg.get("stopping_reason", ""),
        })

    summary_out = dest_dir / "topography_recovery_summary.csv"
    with summary_out.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=list(summary_rows[0].keys()),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    audit = {
        "input_dir": str(input_dir.resolve()),
        "output_dir": str(dest_dir.resolve()),
        "expected_jamica_commit": expected_jamica_commit,
        "n_seeds": len(EXPECTED_SEED_PAIRS),
        "seed_dirs": [name for name, _ in EXPECTED_SEED_PAIRS],
        "data_seeds": [seed for _, seed in EXPECTED_SEED_PAIRS],
        "jamica_commits": seed_commits,
        "all_jamica_commits_match": all(c.startswith(expected_jamica_commit) for c in seed_commits.values()),
        "panel_d_seed": 101,
        "per_method_seed_median_summary": summary_by_method,
    }
    (dest_dir / "aggregation_audit.json").write_text(
        json.dumps(audit, indent=2) + "\n",
        encoding="utf-8",
    )
    return audit


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Path to figure2_topography_20seeds directory containing seed_0101..seed_2020.",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Results root where synthetic_v2/aggregated/fig2_topography_data/ will be written.",
    )
    ap.add_argument(
        "--expected-jamica-commit",
        default=DEFAULT_EXPECTED_JAMICA_COMMIT,
        help=f"Required jamica commit prefix (default: {DEFAULT_EXPECTED_JAMICA_COMMIT}).",
    )
    args = ap.parse_args(argv)
    audit = aggregate_fig2_topography(
        args.input_dir,
        args.out_dir,
        expected_jamica_commit=args.expected_jamica_commit,
    )
    print(f"Aggregated {audit['n_seeds']} seeds -> {audit['output_dir']}")
    for method in PRIMARY_METHODS:
        rec = audit["per_method_seed_median_summary"][method]
        print(
            f"  {method:18s}: median={rec['median_of_seed_medians_abs_r']:.6f} "
            f"[IQR {rec['q1_of_seed_medians_abs_r']:.6f}..{rec['q3_of_seed_medians_abs_r']:.6f}]"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
