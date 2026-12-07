#!/usr/bin/env python3
"""Aggregate the 6 real/surrogate multi-model cohorts into ``multimodel_per_fit.csv``.

Covers all 6 real/surrogate cohorts (``mmbench_ds004504``, ``mmbench_ds004505``,
``mmbench_ds004505_ch19``, ``mmbench_ds004621``, ``mmbench_ds004504_surr``,
``mmbench_ds004505_surr``).

Output:
  * ``<out_dir>/multimodel_per_fit.csv``
"""
from __future__ import annotations

import argparse
import csv
import json
import re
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
    r"^mmbench_(?P<ds>ds\d+)(?:_ch\d+)?_(?P<subject>sub-\d+)_N(?P<ncomp>\d+)_M(?P<M>\d+)(?:_tentwenty)?(?P<surr>_surr[a-z]+)?\.npz$"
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


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in fieldnames})


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mm-root", type=Path, required=True, help="Root of multimodel results (contains mmbench_*)")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output aggregated directory")
    args = ap.parse_args(argv)

    per_fit = load_real_multimodel(args.mm_root)
    _write_csv(
        args.out_dir / "multimodel_per_fit.csv",
        [
            "cohort", "subject", "n_components", "M", "is_surrogate", "ll_final",
            "effective_models", "fit_time_s", "converged", "harness_commit", "jamica_commit", "file",
        ],
        per_fit,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
