#!/usr/bin/env python
"""Aggregate complete held-out MIR records with subject-level inference."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from scripts.heldout.run_heldout_cv import ALL_METHODS, COMPARATORS, EXPECTED_SUBJECTS


def _percentile_interval(values, alpha=0.05):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not values.size:
        return np.asarray([np.nan, np.nan])
    return np.quantile(values, (alpha / 2.0, 1.0 - alpha / 2.0))


def _contrast_seed(base_seed: int, dataset: str, comparator: str, n_bins: int) -> int:
    """Derive a deterministic, independent RNG seed per (dataset, comparator, n_bins)."""
    digest = hashlib.sha256(
        f"{int(base_seed)}|{dataset}|{comparator}|{int(n_bins)}".encode("utf-8")
    ).digest()
    return int.from_bytes(digest[:8], "little")


def _bootstrap(values: np.ndarray, n_resamples: int, seed: int):
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        empty = np.full(n_resamples, np.nan, dtype=float)
        return empty, empty
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(n_resamples, len(values)))
    samples = values[indices]
    means = samples.mean(axis=1)
    sd = samples.std(axis=1, ddof=1)
    dz = np.divide(means, sd, out=np.full_like(means, np.nan), where=sd > 0)
    return means, dz


def _holm(p_values: list[float]) -> list[float]:
    p = np.asarray(p_values, dtype=float)
    adjusted = np.full_like(p, np.nan, dtype=float)
    finite_idx = np.flatnonzero(np.isfinite(p))
    if not finite_idx.size:
        return adjusted.tolist()
    p_fin = p[finite_idx]
    order = np.argsort(p_fin)
    adjusted_sorted = np.maximum.accumulate(
        (len(p_fin) - np.arange(len(p_fin))) * p_fin[order]
    )
    adjusted_fin = np.empty_like(adjusted_sorted)
    adjusted_fin[order] = np.minimum(adjusted_sorted, 1.0)
    adjusted[finite_idx] = adjusted_fin
    return adjusted.tolist()


def load_records(
    input_dir: Path | Sequence[Path], allow_incomplete: bool = False
) -> pd.DataFrame:
    """Load and merge held-out MIR JSON records (combined or split GPU/CPU outputs)."""
    input_dirs = (
        [Path(input_dir)]
        if isinstance(input_dir, (str, Path))
        else [Path(p) for p in input_dir]
    )
    rows = []
    seen = set()
    seen_cells: dict[tuple, str] = {}
    for root in input_dirs:
        for path in sorted(root.rglob("*.json")):
            payload = json.loads(path.read_text())
            if payload.get("analysis") != "post-hoc guard-banded held-out complete MIR":
                continue
            key = (payload["dataset"], int(payload["subject"]))
            seen.add(key)
            if payload.get("status") != "complete" and not allow_incomplete:
                raise RuntimeError(f"incomplete record: {path}")
            requested_methods = payload.get("methods_requested")
            expected_file_methods = (
                set(requested_methods) if requested_methods else None
            )
            for fold in payload.get("folds", []):
                methods = fold.get("methods", [])
                present_in_file = {item["method"] for item in methods}
                if (
                    not allow_incomplete
                    and expected_file_methods is not None
                    and present_in_file != expected_file_methods
                ):
                    raise RuntimeError(
                        f"missing requested method(s) in {path}, fold {fold['fold']}: "
                        f"got {sorted(present_in_file)}, expected {sorted(expected_file_methods)}"
                    )
                for method in methods:
                    for bins, score in method["heldout_mir"].items():
                        cell_key = (
                            payload["dataset"],
                            int(payload["subject"]),
                            int(fold["fold"]),
                            method["method"],
                            int(bins),
                        )
                        if cell_key in seen_cells:
                            raise RuntimeError(
                                f"duplicate held-out cell {cell_key}: "
                                f"{seen_cells[cell_key]} vs {path}"
                            )
                        seen_cells[cell_key] = str(path)
                        rows.append(
                            {
                                "dataset": payload["dataset"],
                                "subject": int(payload["subject"]),
                                "fold": int(fold["fold"]),
                                "n_test": int(fold["n_test"]),
                                "method": method["method"],
                                "n_bins": int(bins),
                                "heldout_mir_kbits_s": float(score["kbits_per_sec"]),
                                "sample_index_sha256": score["sample_index_sha256"],
                                "source": str(path),
                            }
                        )
    if not rows:
        raise FileNotFoundError(f"no held-out records under {input_dirs}")
    frame = pd.DataFrame(rows)
    if not allow_incomplete:
        expected = {
            (dataset, subject)
            for dataset, subjects in EXPECTED_SUBJECTS.items()
            for subject in subjects
        }
        missing = sorted(expected - seen)
        if missing:
            raise RuntimeError(f"missing {len(missing)} subject records: {missing[:10]}")
        required_methods = set(ALL_METHODS)
        for (dataset, subject, fold), group in frame.groupby(
            ["dataset", "subject", "fold"]
        ):
            present = set(group["method"].unique())
            if present != required_methods:
                missing_methods = sorted(required_methods - present)
                raise RuntimeError(
                    f"missing method(s) {missing_methods} for {dataset} sub-{subject} fold {fold}"
                )
    hash_counts = frame.groupby(["dataset", "subject", "fold", "n_bins"])[
        "sample_index_sha256"
    ].nunique()
    if (hash_counts != 1).any():
        raise RuntimeError("methods did not use identical held-out sample indices")
    ntest_counts = frame.groupby(["dataset", "subject", "fold"])["n_test"].nunique()
    if (ntest_counts != 1).any():
        raise RuntimeError("methods did not evaluate identical fold n_test counts")
    return frame


def aggregate(frame: pd.DataFrame, n_bootstrap: int, seed: int):
    weighted_rows = []
    for keys, group in frame.groupby(["dataset", "subject", "method", "n_bins"]):
        dataset, subject, method, n_bins = keys
        value = np.average(group.heldout_mir_kbits_s, weights=group.n_test)
        weighted_rows.append(
            {
                "dataset": dataset,
                "subject": int(subject),
                "method": method,
                "n_bins": int(n_bins),
                "heldout_mir_kbits_s": float(value),
            }
        )
    subjects = pd.DataFrame(weighted_rows)
    contrasts = []
    for (dataset, n_bins), group in subjects.groupby(["dataset", "n_bins"]):
        pivot = group.pivot(index="subject", columns="method", values="heldout_mir_kbits_s")
        for comparator in COMPARATORS:
            if "amica" in pivot.columns and comparator in pivot.columns:
                values = (pivot["amica"] - pivot[comparator]).dropna().to_numpy(dtype=float)
            else:
                values = np.asarray([], dtype=float)
            n_val = int(len(values))
            if n_val == 0:
                mean_delta = float("nan")
                mean_ci = np.asarray([np.nan, np.nan])
                dz = float("nan")
                dz_ci = np.asarray([np.nan, np.nan])
                paired_t_p = float("nan")
                wilcoxon_p = float("nan")
            elif n_val == 1:
                mean_delta = float(values[0])
                mean_ci = np.asarray([np.nan, np.nan])
                dz = float("nan")
                dz_ci = np.asarray([np.nan, np.nan])
                paired_t_p = float("nan")
                wilcoxon_p = float("nan")
            else:
                contrast_seed = _contrast_seed(seed, str(dataset), comparator, int(n_bins))
                boot_mean, boot_dz = _bootstrap(values, n_bootstrap, contrast_seed)
                mean_delta = float(values.mean())
                mean_ci = _percentile_interval(boot_mean)
                sd = float(values.std(ddof=1))
                dz = float(mean_delta / sd) if sd > 0 else float("nan")
                dz_ci = _percentile_interval(boot_dz)
                paired_t_p = float(stats.ttest_1samp(values, 0.0).pvalue) if sd > 0 else float("nan")
                try:
                    wilcoxon_p = float(stats.wilcoxon(values, alternative="two-sided").pvalue)
                except ValueError:
                    wilcoxon_p = float("nan")
            contrasts.append(
                {
                    "dataset": dataset,
                    "comparator": comparator,
                    "n_bins": int(n_bins),
                    "n_subjects": n_val,
                    "mean_delta_mir_kbits_s": mean_delta,
                    "mean_ci_low": float(mean_ci[0]),
                    "mean_ci_high": float(mean_ci[1]),
                    "dz": dz,
                    "dz_ci_low": float(dz_ci[0]),
                    "dz_ci_high": float(dz_ci[1]),
                    "paired_t_p": paired_t_p,
                    "wilcoxon_p": wilcoxon_p,
                    "positive_n": int(np.sum(values > 0)),
                    "negative_n": int(np.sum(values < 0)),
                }
            )
    contrast_frame = pd.DataFrame(contrasts)
    primary = contrast_frame.n_bins == 100
    contrast_frame.loc[primary, "holm_p_paired_t"] = _holm(
        contrast_frame.loc[primary, "paired_t_p"].tolist()
    )
    contrast_frame.loc[primary, "holm_p_wilcoxon"] = _holm(
        contrast_frame.loc[primary, "wilcoxon_p"].tolist()
    )
    return subjects, contrast_frame


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input-dir",
        type=Path,
        nargs="+",
        required=True,
        help="one or more directories containing held-out JSONs (combined or split GPU/CPU outputs)",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20260716)
    parser.add_argument("--allow-incomplete", action="store_true")
    args = parser.parse_args(argv)
    input_dirs = args.input_dir[0] if len(args.input_dir) == 1 else args.input_dir
    frame = load_records(input_dirs, args.allow_incomplete)
    subjects, contrasts = aggregate(frame, args.bootstrap, args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    subjects.to_csv(args.output_dir / "heldout_mir_subjects.csv", index=False)
    contrasts.to_csv(args.output_dir / "heldout_mir_contrasts.csv", index=False)
    summary = {
        "schema_version": 1,
        "analysis": "post-hoc guard-banded held-out complete MIR",
        "n_bootstrap": args.bootstrap,
        "bootstrap_seed": args.seed,
        "complete": not args.allow_incomplete,
        "primary_n_bins": 100,
        "contrasts": contrasts.to_dict(orient="records"),
    }
    (args.output_dir / "heldout_mir_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    print(args.output_dir)


if __name__ == "__main__":
    main()
