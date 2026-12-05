#!/usr/bin/env python3
"""Audit paired full-batch vs chunked jamica fits for numerical parity (Review A, Decision 2).

Reads the paired ``amica_python_jax`` (full-batch) and ``amica_python_jax_chunked``
(auto-chunked) runner JSONs produced by ``submit_mem_recheck.sh`` (6 ds004505 recordings),
verifies that both fits saved their unmixing matrix ``W`` and ``ll_history``, and outputs
per pair:
  1. ``abs_final_ll_diff``: ``|ll_full[-1] - ll_chunked[-1]|`` (normalized log-likelihood)
  2. ``rel_frobenius_w_diff``: ``||W_chunked_aligned - W_full||_F / ||W_full||_F`` after
     optimal Hungarian row-permutation and sign alignment
  3. ``worst_hungarian_row_abs_r``: minimum Hungarian-matched row Pearson ``|r|``
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from metrics import _normalize_rows, matched_min_corr  # noqa: E402


def compute_pair_parity(full_doc: dict[str, Any], chunked_doc: dict[str, Any]) -> dict[str, Any]:
    """Compute exact LL and W parity metrics between paired full-batch and chunked fits."""
    for label, doc in (("full_batch", full_doc), ("chunked", chunked_doc)):
        if "error" in doc:
            raise ValueError(f"{label} fit errored: {doc['error']}")
        if not doc.get("W"):
            raise ValueError(f"{label} result JSON missing unmixing matrix 'W'")
        if not doc.get("ll_history"):
            raise ValueError(f"{label} result JSON missing 'll_history'")

    ll_full = np.asarray(full_doc["ll_history"], dtype=np.float64).ravel()
    ll_chunk = np.asarray(chunked_doc["ll_history"], dtype=np.float64).ravel()
    abs_final_ll_diff = float(abs(ll_full[-1] - ll_chunk[-1]))

    W_full = np.asarray(full_doc["W"], dtype=np.float64)
    W_chunk = np.asarray(chunked_doc["W"], dtype=np.float64)
    if W_full.shape != W_chunk.shape:
        raise ValueError(f"Unmixing matrix shape mismatch: {W_full.shape} vs {W_chunk.shape}")

    # Optimal Hungarian row matching on centered Pearson |r| (invariant to row permutation & sign).
    corr_mat = _normalize_rows(W_full, center=True) @ _normalize_rows(W_chunk, center=True).T
    corr_mat = np.where(np.isfinite(corr_mat), np.clip(corr_mat, -1.0, 1.0), 0.0)
    r_idx, c_idx = linear_sum_assignment(-np.abs(corr_mat))
    # Reorder & sign-align W_chunk rows to match W_full rows.
    order = np.argsort(r_idx)
    r_idx = r_idx[order]
    c_idx = c_idx[order]
    signs = np.where(corr_mat[r_idx, c_idx] >= 0.0, 1.0, -1.0)
    W_chunk_aligned = W_chunk[c_idx] * signs[:, None]

    frob_ref = float(np.linalg.norm(W_full, ord="fro"))
    rel_frob_aligned = float(np.linalg.norm(W_chunk_aligned - W_full, ord="fro") / frob_ref) if frob_ref > 0 else float("nan")
    rel_frob_raw = float(np.linalg.norm(W_chunk - W_full, ord="fro") / frob_ref) if frob_ref > 0 else float("nan")
    worst_abs_r = float(matched_min_corr(W_full, W_chunk, metric="pearson"))

    full_rss = full_doc.get("gnu_time_max_rss_gb") or full_doc.get("peak_rss_gb")
    chunk_rss = chunked_doc.get("gnu_time_max_rss_gb") or chunked_doc.get("peak_rss_gb")
    rss_red_pct = (
        float(100.0 * (1.0 - float(chunk_rss) / float(full_rss)))
        if (full_rss and chunk_rss and float(full_rss) > 0)
        else None
    )

    return {
        "n_components": int(W_full.shape[0]),
        "n_samples": int(full_doc.get("n_samples", 0)),
        "full_n_iter": int(len(ll_full)),
        "chunked_n_iter": int(len(ll_chunk)),
        "full_block_size": full_doc.get("block_size"),
        "chunked_block_size": chunked_doc.get("block_size"),
        "full_ll_final": float(ll_full[-1]),
        "chunked_ll_final": float(ll_chunk[-1]),
        "abs_final_ll_diff": abs_final_ll_diff,
        "rel_frobenius_w_diff": rel_frob_aligned,
        "rel_frobenius_w_diff_raw": rel_frob_raw,
        "worst_hungarian_row_abs_r": worst_abs_r,
        "full_peak_rss_gb": float(full_rss) if full_rss is not None else None,
        "chunked_peak_rss_gb": float(chunk_rss) if chunk_rss is not None else None,
        "rss_reduction_pct": rss_red_pct,
    }


def audit_mem_recheck_dir(root: Path, *, seed: int = 0) -> dict[str, Any]:
    """Audit all paired ``sub-*`` directories under ``root``."""
    pairs: list[dict[str, Any]] = []
    for sub_dir in sorted(root.glob("sub-*")):
        if not sub_dir.is_dir() or sub_dir.name.lower() in ("warmup", "warmups"):
            continue
        subj = sub_dir.name
        full_p = sub_dir / f"amica_python_jax_{subj}_seed{seed}_result.json"
        chunk_p = sub_dir / f"amica_python_jax_chunked_{subj}_seed{seed}_result.json"
        if not full_p.exists() or not chunk_p.exists():
            continue
        full_doc = json.loads(full_p.read_text(encoding="utf-8"))
        chunk_doc = json.loads(chunk_p.read_text(encoding="utf-8"))
        if full_doc.get("is_warmup", False) or chunk_doc.get("is_warmup", False):
            continue
        rec = compute_pair_parity(full_doc, chunk_doc)
        rec["subject"] = subj
        rec["full_json"] = str(full_p)
        rec["chunked_json"] = str(chunk_p)
        pairs.append(rec)

    if not pairs:
        raise FileNotFoundError(f"No paired full/chunked JSONs found under {root}")

    return {
        "root": str(root),
        "n_pairs": len(pairs),
        "max_abs_final_ll_diff": float(max(p["abs_final_ll_diff"] for p in pairs)),
        "max_rel_frobenius_w_diff": float(max(p["rel_frobenius_w_diff"] for p in pairs)),
        "min_worst_hungarian_row_abs_r": float(min(p["worst_hungarian_row_abs_r"] for p in pairs)),
        "pairs": pairs,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True, help="mem_recheck root containing sub-01..sub-06/")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None, help="Output summary JSON path")
    args = ap.parse_args()

    report = audit_mem_recheck_dir(args.root, seed=args.seed)
    out_path = args.out or (args.root / "mem_recheck_pair_parity.json")
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"=== Paired full-batch vs chunked parity ({report['n_pairs']} pairs) -> {out_path} ===")
    for p in report["pairs"]:
        print(
            f"  {p['subject']}: |dLL|={p['abs_final_ll_diff']:.3e}  "
            f"||dW||_F/||W||_F={p['rel_frobenius_w_diff']:.3e}  "
            f"min|r|={p['worst_hungarian_row_abs_r']:.6f}  "
            f"RSS_red={p['rss_reduction_pct']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
