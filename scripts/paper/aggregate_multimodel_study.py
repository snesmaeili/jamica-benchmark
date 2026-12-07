#!/usr/bin/env python3
"""Aggregate the 7-substudy multi-model campaign into ``multimodel/aggregated/``.

Covers all 6 real/surrogate cohorts (``mmbench_ds004504``, ``mmbench_ds004505``,
``mmbench_ds004505_ch19``, ``mmbench_ds004621``, ``mmbench_ds004504_surr``,
``mmbench_ds004505_surr``) plus the 10-seed ``synthetic/`` control study.

Outputs:
  * ``multimodel_per_fit.csv``
  * ``multimodel_cohort_summary.csv``
  * ``multimodel_synthetic_summary.csv``
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

REAL_SUBSTUDIES = (
    "mmbench_ds004504",
    "mmbench_ds004505",
    "mmbench_ds004505_ch19",
    "mmbench_ds004621",
    "mmbench_ds004504_surr",
    "mmbench_ds004505_surr",
)

NPZ_RE = re.compile(
    r"^mmbench_(?P<ds>ds\d+)(?:_ch\d+)?_(?P<subject>sub-\d+)_N(?P<ncomp>\d+)_M(?P<M>\d+)(?P<surr>_surr[a-z]+)?\.npz$"
)


def _scalar(arr) -> float | None:
    if arr is None:
        return None
    a = np.asarray(arr)
    if a.size == 0:
        return None
    v = float(a.reshape(-1)[-1])
    return v if np.isfinite(v) else None


def _effective_models(npz_obj) -> float | None:
    for key in ("model_weights", "gm", "weights"):
        if key in npz_obj.files:
            w = np.asarray(npz_obj[key], dtype=float).reshape(-1)
            w = w[w > 0]
            if w.size:
                w = w / w.sum()
                return float(np.exp(-np.sum(w * np.log(w))))
    return None


def load_real_multimodel(mm_root: Path) -> list[dict]:
    """Read per-fit ``.npz`` + sibling ``.provenance.json`` across the 6 real/surrogate sub-studies."""
    rows: list[dict] = []
    for cohort in REAL_SUBSTUDIES:
        cdir = mm_root / cohort
        if not cdir.is_dir():
            continue
        for npz_path in sorted(cdir.glob("*.npz")):
            m = NPZ_RE.match(npz_path.name)
            if not m:
                continue
            prov_path = npz_path.with_suffix(".provenance.json")
            prov = json.loads(prov_path.read_text(encoding="utf-8")) if prov_path.is_file() else {}
            with np.load(npz_path, allow_pickle=False) as z:
                ll_final = None
                for key in ("ll_final", "ll_history", "ll"):
                    if key in z.files:
                        ll_final = _scalar(z[key])
                        if ll_final is not None:
                            break
                fit_time_s = _scalar(z["fit_time_s"]) if "fit_time_s" in z.files else prov.get("fit_time_s")
                n_eff = _effective_models(z)
            rows.append({
                "cohort": cohort,
                "subject": m["subject"],
                "n_components": int(m["ncomp"]),
                "M": int(m["M"]),
                "is_surrogate": bool(m["surr"] or cohort.endswith("_surr")),
                "ll_final": ll_final,
                "effective_models": n_eff,
                "fit_time_s": float(fit_time_s) if fit_time_s is not None else None,
                "converged": prov.get("converged"),
                "harness_commit": prov.get("benchmark_commit") or prov.get("harness_commit") or "",
                "jamica_commit": prov.get("jamica_commit") or "",
                "file": str(npz_path),
            })
    return rows


def summarize_real_multimodel(per_fit: list[dict]) -> list[dict]:
    """Aggregate median/IQR log-likelihood and delta-LL vs M=1 per ``(cohort, M)``."""
    m1_ll: dict[tuple[str, str], float] = {}
    for r in per_fit:
        if r["M"] == 1 and r["ll_final"] is not None:
            m1_ll[(r["cohort"], r["subject"])] = float(r["ll_final"])

    grouped: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for r in per_fit:
        grouped[(r["cohort"], r["M"])].append(r)

    out: list[dict] = []
    for (cohort, M), rs in sorted(grouped.items()):
        lls = [r["ll_final"] for r in rs if r["ll_final"] is not None]
        dlls = [
            r["ll_final"] - m1_ll[(cohort, r["subject"])]
            for r in rs
            if r["ll_final"] is not None and (cohort, r["subject"]) in m1_ll
        ]
        neffs = [r["effective_models"] for r in rs if r["effective_models"] is not None]
        conv = [bool(r["converged"]) for r in rs if r["converged"] is not None]
        out.append({
            "cohort": cohort,
            "M": M,
            "n_fits": len(rs),
            "n_subjects": len({r["subject"] for r in rs}),
            "ll_median": float(np.median(lls)) if lls else None,
            "ll_iqr": float(np.percentile(lls, 75) - np.percentile(lls, 25)) if lls else None,
            "delta_ll_vs_M1_median": float(np.median(dlls)) if dlls else None,
            "delta_ll_vs_M1_iqr": float(np.percentile(dlls, 75) - np.percentile(dlls, 25)) if dlls else None,
            "effective_models_median": float(np.median(neffs)) if neffs else None,
            "converged_rate": (sum(conv) / len(conv)) if conv else None,
        })
    return out


def load_synthetic_multimodel(mm_root: Path) -> list[dict]:
    """Parse ``synthetic/seed*/synthetic_summary.json`` into tidy rows."""
    synth_root = mm_root / "synthetic"
    if not synth_root.is_dir():
        return []
    rows: list[dict] = []
    for sp in sorted(synth_root.glob("seed*/synthetic_summary.json")):
        seed_label = sp.parent.name
        d = json.loads(sp.read_text(encoding="utf-8"))
        for regime_key, regime_name in (("stationary_by_H", "stationary"), ("non_stationary_by_H", "non_stationary")):
            block = d.get(regime_key) or {}
            if isinstance(block, dict):
                for h_key, vals in sorted(block.items(), key=lambda kv: int(str(kv[0]))):
                    if not isinstance(vals, dict):
                        continue
                    rows.append({
                        "seed": seed_label,
                        "regime": regime_name,
                        "H": int(str(h_key)),
                        "ll_final": vals.get("ll_final"),
                        "delta_ll": vals.get("delta_ll"),
                        "sir_db": vals.get("sir_db", vals.get("sir")),
                        "map_error": vals.get("map_error", vals.get("matched_map_error")),
                        "recovered": vals.get("recovered"),
                    })
    return rows


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in fieldnames})


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mm-root", type=Path, required=True, help="Root of multimodel results (contains mmbench_* and synthetic/)")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output aggregated directory")
    args = ap.parse_args(argv)

    per_fit = load_real_multimodel(args.mm_root)
    summary = summarize_real_multimodel(per_fit)
    synth = load_synthetic_multimodel(args.mm_root)

    _write_csv(
        args.out_dir / "multimodel_per_fit.csv",
        [
            "cohort", "subject", "n_components", "M", "is_surrogate", "ll_final",
            "effective_models", "fit_time_s", "converged", "harness_commit", "jamica_commit", "file",
        ],
        per_fit,
    )
    _write_csv(
        args.out_dir / "multimodel_cohort_summary.csv",
        [
            "cohort", "M", "n_fits", "n_subjects", "ll_median", "ll_iqr",
            "delta_ll_vs_M1_median", "delta_ll_vs_M1_iqr", "effective_models_median", "converged_rate",
        ],
        summary,
    )
    _write_csv(
        args.out_dir / "multimodel_synthetic_summary.csv",
        ["seed", "regime", "H", "ll_final", "delta_ll", "sir_db", "map_error", "recovered"],
        synth,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
