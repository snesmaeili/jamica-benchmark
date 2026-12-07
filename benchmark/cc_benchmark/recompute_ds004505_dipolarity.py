#!/usr/bin/env python3
"""Recompute Table tennis (``ds004505``) dipolarity from saved ``*_ica.fif`` files.

Uses the fixed :func:`amica_python.benchmark.dipolarity.fit_ic_dipoles` (which
strips non-finite ``info["dig"]`` points left behind by unlocalized auxiliary
EEGLAB channels) without modifying any raw campaign files or refitting ICA.

Writes a single provenance-stamped CSV (e.g.
``results/realeeg/dipolarity_recompute/ds004505_dipolarity_recomputed.csv``)
recording ``source_path``, ``jamica_commit``, ``benchmark_commit``,
``mne_version``, ``nd_5_percent``, ``nd_10_percent``, and per-IC residual
variances.

Optionally verifies unchanged-dataset parity on saved ``ds004504`` / ``ds004621``
``*_ica.fif`` + ``benchmark_*.json`` pairs, failing closed if ``nd_5_percent``
or ``nd_10_percent`` differs from the archived JSON.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


CSV_COLUMNS = [
    "dataset",
    "subject",
    "run_id",
    "method",
    "json_name",
    "source_path",
    "fif_path",
    "jamica_commit",
    "benchmark_commit",
    "mne_version",
    "n_components",
    "n_ok",
    "n_failed",
    "nd_5_percent",
    "nd_10_percent",
    "mean_residual_variance_percent",
    "median_residual_variance_percent",
    "rho_per_ic_json",
    "fit_wall_s",
]


def _git_head(repo_root: Path) -> str:
    try:
        cp = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return cp.stdout.strip()
    except Exception:
        return "unknown"


def _extract_run_meta(json_path: Path) -> dict[str, Any]:
    """Extract dataset, subject, run_id, method label, and jamica_commit from a v3 JSON."""
    from amica_python.benchmark import aggregate as _agg

    doc = json.loads(json_path.read_text(encoding="utf-8"))
    data_block = doc.get("_data") or {}
    run_block = doc.get("_run") or {}
    prov = run_block.get("provenance") or {}
    method_key = next(
        (k for k, v in doc.items() if not k.startswith("_") and isinstance(v, dict)),
        None,
    )
    if method_key is None:
        raise ValueError(f"{json_path}: no method payload dict found")
    payload = doc[method_key]
    if method_key == "amica":
        backend = str(payload.get("backend") or "jax").lower()
        device = str(payload.get("device") or "cpu").lower()
        tag = f"{backend}_{device}"
    else:
        tag = method_key
    subject = str(data_block.get("subject") or "")
    dataset = str(data_block.get("dataset") or "")
    run_id = _agg._content_run_id(subject or "?", tag, payload, data_block)
    method_label = _agg.METHOD_DISPLAY.get(tag, payload.get("method") or tag)
    jamica_commit = (
        payload.get("jamica_commit")
        or prov.get("jamica_commit")
        or prov.get("package_commit")
        or prov.get("amica_commit")
        or ""
    )
    return {
        "dataset": dataset,
        "subject": subject,
        "run_id": run_id,
        "method": method_label,
        "jamica_commit": str(jamica_commit),
        "orig_dipolarity": payload.get("dipolarity") if isinstance(payload.get("dipolarity"), dict) else {},
    }


def _fit_one_pair(task: tuple[str, str, str]) -> dict[str, Any]:
    """Worker: fit IC dipoles for one ``(json_path, fif_path, benchmark_commit)``."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

    import mne
    from amica_python.benchmark.dipolarity import fit_ic_dipoles, summarize_near_dipolar

    json_path = Path(task[0])
    fif_path = Path(task[1])
    benchmark_commit = task[2]

    meta = _extract_run_meta(json_path)
    t0 = time.perf_counter()
    ica = mne.preprocessing.read_ica(fif_path, verbose="ERROR")
    rv_df = fit_ic_dipoles(ica, info=ica.info, sfreq=float(ica.info["sfreq"]), verbose="ERROR")
    summary = summarize_near_dipolar(rv_df, thresholds=(5.0, 10.0))
    wall_s = time.perf_counter() - t0

    if summary["n_ok"] != summary["n_components"] or summary["n_components"] <= 0:
        raise RuntimeError(
            f"{fif_path.name}: dipole fit incomplete (n_ok={summary['n_ok']}/{summary['n_components']})"
        )
    rho_list = [
        None if v is None or (isinstance(v, float) and v != v) else round(float(v), 6)
        for v in rv_df["residual_variance_percent"].tolist()
    ]
    return {
        "dataset": meta["dataset"] or "ds004505",
        "subject": meta["subject"],
        "run_id": meta["run_id"],
        "method": meta["method"],
        "json_name": json_path.name,
        "source_path": str(json_path.resolve()),
        "fif_path": str(fif_path.resolve()),
        "jamica_commit": meta["jamica_commit"],
        "benchmark_commit": benchmark_commit,
        "mne_version": str(mne.__version__),
        "n_components": int(summary["n_components"]),
        "n_ok": int(summary["n_ok"]),
        "n_failed": int(summary["n_failed"]),
        "nd_5_percent": float(summary["nd_5_percent"]),
        "nd_10_percent": float(summary["nd_10_percent"]),
        "mean_residual_variance_percent": float(summary["mean_residual_variance_percent"]),
        "median_residual_variance_percent": float(summary["median_residual_variance_percent"]),
        "rho_per_ic_json": json.dumps(rho_list),
        "fit_wall_s": round(float(wall_s), 3),
    }


def verify_unchanged_pair(json_path: Path, *, tol: float = 1e-9) -> dict[str, Any]:
    """Verify fixed ``fit_ic_dipoles`` reproduces archived ``nd_5_percent`` / ``nd_10_percent``."""
    fif_path = json_path.with_name(json_path.stem + "_ica.fif")
    if not fif_path.is_file():
        raise FileNotFoundError(f"Missing companion ICA fif for verification: {fif_path}")
    meta = _extract_run_meta(json_path)
    orig = meta["orig_dipolarity"]
    orig_nd5 = orig.get("nd_5_percent")
    orig_nd10 = orig.get("nd_10_percent")
    if orig_nd5 is None or orig_nd10 is None:
        raise ValueError(f"{json_path}: original JSON lacks finite nd_5_percent/nd_10_percent")
    row = _fit_one_pair((str(json_path), str(fif_path), _git_head(REPO_ROOT)))
    diff5 = abs(float(row["nd_5_percent"]) - float(orig_nd5))
    diff10 = abs(float(row["nd_10_percent"]) - float(orig_nd10))
    if diff5 > tol or diff10 > tol:
        raise AssertionError(
            f"Unchanged-dataset verification FAILED for {json_path.name}: "
            f"nd_5={row['nd_5_percent']} vs orig={orig_nd5} (diff={diff5:.3e}), "
            f"nd_10={row['nd_10_percent']} vs orig={orig_nd10} (diff={diff10:.3e})"
        )
    return {
        "dataset": meta["dataset"],
        "subject": meta["subject"],
        "method": meta["method"],
        "source_path": str(json_path.resolve()),
        "orig_nd_5_percent": float(orig_nd5),
        "new_nd_5_percent": float(row["nd_5_percent"]),
        "diff_nd_5_percent": diff5,
        "orig_nd_10_percent": float(orig_nd10),
        "new_nd_10_percent": float(row["nd_10_percent"]),
        "diff_nd_10_percent": diff10,
        "n_ok": row["n_ok"],
        "n_components": row["n_components"],
        "fit_wall_s": row["fit_wall_s"],
    }


def discover_ds004505_pairs(results_dirs: list[Path]) -> list[tuple[Path, Path]]:
    """Discover all ``(benchmark_*.json, *_ica.fif)`` pairs across ``results_dirs``."""
    pairs: list[tuple[Path, Path]] = []
    for d in results_dirs:
        if not d.is_dir():
            raise FileNotFoundError(f"Results directory not found: {d}")
        for jp in sorted(d.glob("benchmark_sub-*.json")):
            if jp.name.endswith("_ica.fif") or "warmup" in jp.name.lower():
                continue
            fif = jp.with_name(jp.stem + "_ica.fif")
            if not fif.is_file():
                raise FileNotFoundError(f"Missing companion ICA fif for {jp}: {fif}")
            pairs.append((jp, fif))
    if not pairs:
        raise FileNotFoundError(f"No benchmark_sub-*.json pairs found in {results_dirs}")
    return pairs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--results-dir",
        type=Path,
        action="append",
        required=True,
        help="Directory containing ds004505 benchmark_sub-*.json and *_ica.fif files (repeatable).",
    )
    ap.add_argument(
        "--out-csv",
        type=Path,
        required=True,
        help="Output CSV path (e.g. .../dipolarity_recompute/ds004505_dipolarity_recomputed.csv).",
    )
    ap.add_argument(
        "--verify-unchanged",
        type=Path,
        action="append",
        default=[],
        help="Optional ds004504/ds004621 benchmark_*.json to verify exact unchanged dipolarity (repeatable).",
    )
    ap.add_argument(
        "--verify-json-out",
        type=Path,
        default=None,
        help="Optional path to write JSON report of unchanged-dataset verification checks.",
    )
    ap.add_argument("--workers", type=int, default=16, help="Parallel worker processes (default: 16).")
    ap.add_argument("--expected-count", type=int, default=None, help="Optional fail-closed expected pair count.")
    args = ap.parse_args(argv)

    benchmark_commit = _git_head(REPO_ROOT)
    pairs = discover_ds004505_pairs(args.results_dir)
    if args.expected_count is not None and len(pairs) != int(args.expected_count):
        raise RuntimeError(
            f"Expected {args.expected_count} ds004505 pairs, discovered {len(pairs)}"
        )

    print(
        f"[dipolarity-recompute] fitting {len(pairs)} ds004505 recordings x methods "
        f"with {args.workers} workers (benchmark_commit={benchmark_commit[:12]})"
    )
    t0 = time.perf_counter()
    tasks = [(str(jp), str(fif), benchmark_commit) for jp, fif in pairs]
    rows: list[dict[str, Any]] = []
    if args.workers <= 1:
        for task in tasks:
            rows.append(_fit_one_pair(task))
    else:
        with ProcessPoolExecutor(max_workers=int(args.workers)) as pool:
            futs = {pool.submit(_fit_one_pair, t): t[0] for t in tasks}
            done = 0
            for fut in as_completed(futs):
                rows.append(fut.result())
                done += 1
                if done % 25 == 0 or done == len(tasks):
                    print(f"[dipolarity-recompute] completed {done}/{len(tasks)} ({time.perf_counter() - t0:.1f}s)")

    # Fail closed if any row is not ds004505
    non_target = [r["dataset"] for r in rows if r["dataset"] != "ds004505"]
    if non_target:
        raise ValueError(f"Refusing to write non-ds004505 rows in ds004505 overlay: {set(non_target)}")

    rows.sort(key=lambda r: (r["subject"], r["method"], r["json_name"]))
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    tmp_csv = args.out_csv.with_suffix(".csv.tmp")
    with tmp_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp_csv, args.out_csv)
    print(f"[dipolarity-recompute] wrote {args.out_csv} ({len(rows)} rows in {time.perf_counter() - t0:.1f}s)")

    if args.verify_unchanged:
        ver_results = []
        for jp in args.verify_unchanged:
            res = verify_unchanged_pair(jp)
            ver_results.append(res)
            print(
                f"[dipolarity-verify] PASS {res['dataset']} {res['subject']} ({res['method']}): "
                f"nd_5={res['new_nd_5_percent']:.6f} (orig={res['orig_nd_5_percent']:.6f}), "
                f"nd_10={res['new_nd_10_percent']:.6f} (orig={res['orig_nd_10_percent']:.6f})"
            )
        if args.verify_json_out is not None:
            args.verify_json_out.parent.mkdir(parents=True, exist_ok=True)
            args.verify_json_out.write_text(json.dumps(ver_results, indent=2) + "\n", encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
