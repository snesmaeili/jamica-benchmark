#!/usr/bin/env python3
"""Compute Hungarian-matched |r| between paired float64 and mixed-precision ICA fits.

Reads saved MNE ``*_ica.fif`` pairs across all real-EEG cohorts (``ds004505``,
``ds004504``, ``ds004621``) with zero ICA refits and computes:
  * Sensor-space unmixing row cosine ``|r|`` (exact definition from
    ``scripts/paper/build_parity_external_jsons.py``:
    ``W = ica.unmixing_matrix_ @ ica.pca_components_[:n_components]``,
    row-normalized, ``scipy.optimize.linear_sum_assignment(-np.abs(Wa @ Wb.T))``)
  * Centered sensor-space scalp-map Pearson ``|r|``
    (``A = ica.get_components()``, column-centered and normalized, Hungarian-matched)

Writes ``mixed_precision_matched_r.csv`` to ``--out-csv``.
"""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import mne
import numpy as np
from scipy.optimize import linear_sum_assignment

DATASETS = ("ds004505", "ds004504", "ds004621")
SUBJECT_RE = re.compile(r"benchmark_(sub-[^_]+)_")


def _subject_from_name(path: Path) -> str:
    m = SUBJECT_RE.search(path.name)
    if not m:
        raise ValueError(f"Cannot parse subject ID from filename: {path.name}")
    return m.group(1)


def compute_pair_matched_r(f64_fif: Path, mixed_fif: Path) -> dict[str, object]:
    """Compute Hungarian-matched |r| summaries for one (float64, mixed) ICA FIF pair."""
    ia = mne.preprocessing.read_ica(f64_fif, verbose="ERROR")
    ib = mne.preprocessing.read_ica(mixed_fif, verbose="ERROR")

    if ia.n_components_ != ib.n_components_:
        raise ValueError(
            f"Component count mismatch between {f64_fif.name} ({ia.n_components_}) "
            f"and {mixed_fif.name} ({ib.n_components_})"
        )

    # 1. Sensor-space unmixing rows W (matching build_parity_external_jsons.py)
    Wa = np.asarray(ia.unmixing_matrix_, dtype=float) @ np.asarray(
        ia.pca_components_[: ia.n_components_], dtype=float
    )
    Wb = np.asarray(ib.unmixing_matrix_, dtype=float) @ np.asarray(
        ib.pca_components_[: ib.n_components_], dtype=float
    )
    if Wa.shape != Wb.shape:
        raise ValueError(f"Sensor-space W shape mismatch: {Wa.shape} vs {Wb.shape}")
    Wa = Wa / np.maximum(np.linalg.norm(Wa, axis=1, keepdims=True), 1e-30)
    Wb = Wb / np.maximum(np.linalg.norm(Wb, axis=1, keepdims=True), 1e-30)
    corr_W = np.abs(Wa @ Wb.T)
    rw, cw = linear_sum_assignment(-corr_W)
    mw = corr_W[rw, cw]

    # 2. Sensor-space scalp topographies A = get_components() (centered Pearson |r|)
    Aa = np.asarray(ia.get_components(), dtype=float)
    Ab = np.asarray(ib.get_components(), dtype=float)
    if Aa.shape != Ab.shape:
        raise ValueError(f"Topography A shape mismatch: {Aa.shape} vs {Ab.shape}")
    Aa = Aa - Aa.mean(axis=0, keepdims=True)
    Ab = Ab - Ab.mean(axis=0, keepdims=True)
    Aa = Aa / np.maximum(np.linalg.norm(Aa, axis=0, keepdims=True), 1e-30)
    Ab = Ab / np.maximum(np.linalg.norm(Ab, axis=0, keepdims=True), 1e-30)
    corr_A = np.abs(Aa.T @ Ab)
    ra, ca = linear_sum_assignment(-corr_A)
    ma = corr_A[ra, ca]

    return {
        "n_components": int(ia.n_components_),
        "n_channels": int(Aa.shape[0]),
        "matched_corr_vs_f64": float(np.median(mw)),
        "matched_r_W_median": float(np.median(mw)),
        "matched_r_W_q25": float(np.percentile(mw, 25)),
        "matched_r_W_q75": float(np.percentile(mw, 75)),
        "matched_r_W_min": float(np.min(mw)),
        "matched_r_topo_median": float(np.median(ma)),
        "matched_r_topo_q25": float(np.percentile(ma, 25)),
        "matched_r_topo_q75": float(np.percentile(ma, 75)),
        "matched_r_topo_min": float(np.min(ma)),
        "f64_fif": str(f64_fif),
        "mixed_fif": str(mixed_fif),
    }


def compute_all_pairs(
    f64_root: Path,
    mixed_root: Path,
    out_csv: Path,
    *,
    datasets: tuple[str, ...] = DATASETS,
) -> list[dict[str, object]]:
    mne.set_log_level("ERROR")
    rows: list[dict[str, object]] = []
    for ds in datasets:
        f64_dir = f64_root / ds
        mix_dir = mixed_root / ds
        if not f64_dir.is_dir() or not mix_dir.is_dir():
            raise FileNotFoundError(f"Missing directory for {ds}: {f64_dir} / {mix_dir}")
        f64_by_sub = {
            _subject_from_name(p): p
            for p in sorted(f64_dir.glob("benchmark_*jax_gpu_ica.fif"))
        }
        mix_by_sub = {
            _subject_from_name(p): p
            for p in sorted(mix_dir.glob("benchmark_*_ica.fif"))
        }
        missing_f64 = sorted(set(mix_by_sub) - set(f64_by_sub))
        missing_mix = sorted(set(f64_by_sub) - set(mix_by_sub))
        if missing_f64 or missing_mix:
            raise FileNotFoundError(
                f"{ds}: unpaired subjects (missing f64={missing_f64}, missing mixed={missing_mix})"
            )
        for sub in sorted(f64_by_sub):
            metrics = compute_pair_matched_r(f64_by_sub[sub], mix_by_sub[sub])
            rows.append({"dataset": ds, "subject": sub, **metrics})

    if not rows:
        raise ValueError(f"No (float64, mixed) ICA FIF pairs found under {f64_root} / {mixed_root}")

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "dataset",
        "subject",
        "n_components",
        "n_channels",
        "matched_corr_vs_f64",
        "matched_r_W_median",
        "matched_r_W_q25",
        "matched_r_W_q75",
        "matched_r_W_min",
        "matched_r_topo_median",
        "matched_r_topo_q25",
        "matched_r_topo_q75",
        "matched_r_topo_min",
        "f64_fif",
        "mixed_fif",
    ]
    with out_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--f64-root", type=Path, required=True, help="Root containing realeeg_f64/{ds004505,ds004504,ds004621}")
    ap.add_argument("--mixed-root", type=Path, required=True, help="Root containing realeeg_mixed/{ds004505,ds004504,ds004621}")
    ap.add_argument("--out-csv", type=Path, required=True, help="Destination CSV path (e.g. mixed_precision_matched_r.csv)")
    args = ap.parse_args(argv)
    rows = compute_all_pairs(args.f64_root, args.mixed_root, args.out_csv)
    for ds in DATASETS:
        sub = [float(r["matched_corr_vs_f64"]) for r in rows if r["dataset"] == ds]
        if sub:
            arr = np.asarray(sub, dtype=float)
            print(
                f"  {ds} (n={len(arr)}): matched |r| median={np.median(arr):.6f} "
                f"[{np.percentile(arr, 25):.6f}, {np.percentile(arr, 75):.6f}] min={arr.min():.6f}"
            )
    print(f"wrote {args.out_csv} ({len(rows)} paired recordings)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
