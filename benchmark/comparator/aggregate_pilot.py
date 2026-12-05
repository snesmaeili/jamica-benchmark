"""Aggregate the comparator-benchmark pilot results into a tidy CSV + summary.

Walks `results/comparison/ds004505_sub-XX/` directories that the orchestrator
(`benchmark/comparator/implementation_perf.py`) writes, builds:

  results/comparison/comparator_pilot.csv          (tidy: one row per impl x subject x seed)
  results/comparison/comparator_pilot_summary.json (compact human-readable summary)
  results/comparison/comparator_pilot_parity.csv   (per-subject, per-seed Hungarian-matched |r|)

Usage:
  python benchmark/comparator/aggregate_pilot.py \
      --root results/comparison [--subjects 1,4,9]
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from metrics import matched_mean_corr, matched_min_corr  # noqa: E402

PER_IMPL_KEYS = (
    "implementation",
    "n_components",
    "n_samples",
    "max_iter",
    "n_iter",
    "fit_time_s",
    "peak_rss_gb",
    "baseline_rss_gb",
    "delta_rss_gb",
    "gnu_time_max_rss_gb",
    "peak_vram_gb",
    "peak_vram_reserved_gb",
    "nvml_peak_vram_gb",
    "nvml_post_init_gb",
    "ll_final",
    "device",
    "dtype",
    "block_size",
    "threads_requested",
    "seed_used",
    "input_sha256",
)

SUBJECT_RE = re.compile(r"sub-(\d+)")
SEED_RE = re.compile(r"_seed(\d+)_result\.json$")


def _is_warmup(path: Path, doc: dict | None = None) -> bool:
    if any(part.lower() in ("warmup", "warmups") for part in path.parts) or path.name.lower().startswith("warmup_"):
        return True
    return bool(isinstance(doc, dict) and doc.get("is_warmup", False))


def discover_subject_dirs(root: Path, subjects: list[int] | None) -> list[Path]:
    out = []
    if not root.exists():
        return out
    for child in sorted(root.iterdir()):
        if not child.is_dir() or child.name.lower() in ("warmup", "warmups"):
            continue
        if not any(child.glob("*_result.json")):
            continue
        m = SUBJECT_RE.search(child.name)
        if m:
            sid = int(m.group(1))
            if subjects is None or sid in subjects:
                out.append(child)
        elif subjects is None:
            out.append(child)
    return out


def discover_impl_jsons(subject_dir: Path) -> list[Path]:
    """All per-impl result JSONs (excludes aggregated implementation_perf_*.json and warm-up files)."""
    return sorted(
        p for p in subject_dir.glob("*_result.json")
        if not p.name.startswith("implementation_perf") and not _is_warmup(p)
    )


def load_impl_result(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    return data


def _extract_seed(res: dict, path: Path) -> int | None:
    """Resolve seed from result JSON (seed_used -> requested_seed -> filename, R1-19)."""
    for key in ("seed_used", "requested_seed"):
        if res.get(key) is not None:
            return int(res[key])
    m = SEED_RE.search(path.name)
    return int(m.group(1)) if m else None


def hungarian_match(a: np.ndarray, b: np.ndarray) -> float:
    """Mean Hungarian-matched unsigned centered Pearson |r| (shared helper, R1-13)."""
    return matched_mean_corr(a, b, metric="pearson")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        default="results/comparison",
        help="Root directory containing ds004505_sub-XX/ subdirs (default: results/comparison)",
    )
    parser.add_argument(
        "--subjects",
        default=None,
        help="Comma-separated subject ids to include (default: all discovered).",
    )
    parser.add_argument(
        "--out-prefix",
        default="comparator_pilot",
        help="Output filename prefix (default: comparator_pilot).",
    )
    parser.add_argument(
        "--impls",
        default="amica_python_jax,amica_python_jax_chunked,scott_huberty_torch,scott_huberty_torch_daarem,pamica_torch,pyamica_torch,neuromechanist_numpy,fortran_amica17",
        help="Comma-separated implementations to include. Pass 'all' to include every *_result.json found.",
    )
    args = parser.parse_args()

    include_impls = None
    if args.impls and args.impls.strip().lower() != "all":
        include_impls = {s.strip() for s in args.impls.split(",") if s.strip()}

    root = Path(args.root)
    subjects = None
    if args.subjects:
        subjects = [int(s.strip()) for s in args.subjects.split(",") if s.strip()]

    subject_dirs = discover_subject_dirs(root, subjects)
    if not subject_dirs:
        raise SystemExit(f"No subject directories found under {root}")

    tidy_rows: list[dict] = []
    parity_rows: list[dict] = []
    summary: dict = {"subjects": {}}
    for sd in subject_dirs:
        m = SUBJECT_RE.search(sd.name)
        if m:
            sid = int(m.group(1))
            subject_tag = f"sub-{sid:02d}"
        else:
            sid = 0
            subject_tag = sd.name

        # R1-23: key by (impl, seed) so multi-seed runs never overwrite earlier seeds.
        by_seed: dict[int | None, dict[str, dict]] = defaultdict(dict)
        seen_impls: set[str] = set()
        n_samples_any = None
        n_components_any = None

        for jp in discover_impl_jsons(sd):
            res = load_impl_result(jp)
            if _is_warmup(jp, res):
                continue
            impl = res.get("implementation", jp.stem)
            if include_impls is not None and impl not in include_impls:
                print(f"  skip {subject_tag}/{impl} (not in --impls allowlist)")
                continue
            seed = _extract_seed(res, jp)
            by_seed[seed][impl] = res
            seen_impls.add(impl)
            if n_samples_any is None and "n_samples" in res:
                n_samples_any = res.get("n_samples")
            if n_components_any is None and "n_components" in res:
                n_components_any = res.get("n_components")

            # Timing tables drop records explicitly marked timing_valid=false;
            # quality/parity tables (by_seed -> parity_rows below) keep them.
            if res.get("timing_valid") is False:
                print(f"  drop {subject_tag}/{impl} from timing table (timing_valid=false: {res.get('timing_invalid_reason')})")
                continue

            row = {"subject": subject_tag, "subject_id": sid}
            for k in PER_IMPL_KEYS:
                if k == "seed_used":
                    row[k] = seed
                else:
                    row[k] = res.get(k)
            row["timing_valid"] = True
            tidy_rows.append(row)

        # 2) Per-seed parity: Hungarian-matched centered Pearson |r| vs amica_python_jax.
        for seed in sorted(by_seed.keys(), key=lambda x: (-1 if x is None else x)):
            seed_map = by_seed[seed]
            ref = seed_map.get("amica_python_jax")
            if ref is None or ref.get("W") is None:
                continue
            ref_W = np.asarray(ref["W"], dtype=float)
            for impl, res in sorted(seed_map.items()):
                if impl == "amica_python_jax":
                    continue
                W = res.get("W")
                if W is None:
                    continue
                W_arr = np.asarray(W, dtype=float)
                mean_r = matched_mean_corr(ref_W, W_arr, metric="pearson")
                min_r = matched_min_corr(ref_W, W_arr, metric="pearson")
                parity_rows.append(
                    {
                        "subject": subject_tag,
                        "seed": seed,
                        "reference": "amica_python_jax",
                        "compared": impl,
                        "matched_mean_abs_corr": mean_r,
                        "matched_min_abs_corr": min_r,
                    }
                )

        summary["subjects"][subject_tag] = {
            "n_implementations": len(seen_impls),
            "implementations": sorted(seen_impls),
            "n_seeds": len(by_seed),
            "n_samples": n_samples_any,
            "n_components": n_components_any,
        }

    if not tidy_rows and not parity_rows:
        raise SystemExit(f"No per-impl JSONs found under {root}")

    if tidy_rows:
        tidy_out = root / f"{args.out_prefix}.csv"
        keys = ["subject", "subject_id"] + list(PER_IMPL_KEYS) + ["timing_valid"]
        with tidy_out.open("w", encoding="utf-8", newline="\n") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(tidy_rows)
        print(f"wrote {tidy_out}  ({len(tidy_rows)} timing-valid rows)")

        bench_rows = []
        for r in tidy_rows:
            bench_rows.append({
                "method": r["implementation"],
                "subject": r["subject"],
                "subject_id": r["subject_id"],
                "fit_runtime_s": r["fit_time_s"],
                "peak_memory_gb": r["peak_rss_gb"],
                "baseline_memory_gb": r.get("baseline_rss_gb"),
                "delta_memory_gb": r.get("delta_rss_gb"),
                "gnu_time_max_rss_gb": r.get("gnu_time_max_rss_gb"),
                "peak_vram_gb": r.get("peak_vram_gb"),
                "peak_vram_reserved_gb": r.get("peak_vram_reserved_gb"),
                "nvml_peak_vram_gb": r.get("nvml_peak_vram_gb"),
                "nvml_post_init_gb": r.get("nvml_post_init_gb"),
                "block_size": r.get("block_size"),
                "n_iter_actual": r["n_iter"],
                "max_iter": r["max_iter"],
                "n_components_actual": r["n_components"],
                "n_samples": r["n_samples"],
                "backend": "torch" if "torch" in str(r.get("implementation", "")) else (
                    "jax" if "jax" in str(r.get("implementation", "")) else "numpy"
                ),
                "device": r["device"],
                "ll_final": r["ll_final"],
                "seed": r["seed_used"],
                "timing_valid": r.get("timing_valid", True),
                "converged_before_cap": (
                    None if r["n_iter"] is None or r["max_iter"] is None
                    else int(r["n_iter"]) < int(r["max_iter"])
                ),
            })
        bench_out = root / f"{args.out_prefix}_bench.csv"
        with bench_out.open("w", encoding="utf-8", newline="\n") as f:
            w = csv.DictWriter(f, fieldnames=list(bench_rows[0].keys()))
            w.writeheader()
            w.writerows(bench_rows)
        print(f"wrote {bench_out}  (bench_df-shape)")

    if parity_rows:
        parity_out = root / f"{args.out_prefix}_parity.csv"
        with parity_out.open("w", encoding="utf-8", newline="\n") as f:
            w = csv.DictWriter(
                f,
                fieldnames=[
                    "subject", "seed", "reference", "compared",
                    "matched_mean_abs_corr", "matched_min_abs_corr",
                ],
            )
            w.writeheader()
            w.writerows(parity_rows)
        print(f"wrote {parity_out}  ({len(parity_rows)} pairs)")

    summary_out = root / f"{args.out_prefix}_summary.json"
    summary["totals"] = {
        "n_subjects": len(summary["subjects"]),
        "n_per_impl_results": len(tidy_rows),
        "n_parity_pairs": len(parity_rows),
    }
    summary_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"wrote {summary_out}")


if __name__ == "__main__":
    main()
