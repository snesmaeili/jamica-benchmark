#!/usr/bin/env python3
"""Compare mixed-precision (dtype="mixed") vs float64 jamica fits on matched recordings.

Supports two pairing modes:
  1. ``--mode realeeg``: pairs v3 real-EEG GPU JSONs (``realeeg_mixed``) against their
     matching ``float64`` v3 JSONs (with automatic sibling ``*_ica.fif`` fallback for
     ``unmixing_matrix_`` when ``unmixing_matrix_white`` is absent in legacy float64 JSONs).
  2. ``--mode comparator``: pairs fixed-workload comparator JSONs
     (``amica_python_jax_mixed_*_result.json`` vs ``amica_python_jax_chunked_*_result.json``
     or ``amica_python_jax_*_result.json``) inside the same study directory tree.

Outputs per matched pair (JSON summary + tidy CSV):
  - ``signed_norm_ll_diff`` & ``abs_norm_ll_diff``: normalized final log-likelihood difference
  - ``amari_distance``: normalized Amari error between unmixing matrices ``W_mixed`` and ``W_f64``
  - ``matched_corr_median`` & ``matched_corr_worst``: Hungarian-matched component Pearson ``|r|``
    (reusing :func:`metrics.matched_row_similarity`, the same matcher used by ``audit_mem_pairs.py``)
  - Mixed fit diagnostics when present: ``stop_reason``, ``stop_iter``, ``fit_time_s``,
    ``nvml_peak_vram_gb``, ``estep_path``, ``triton_estep_used``.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from metrics import matched_row_similarity  # noqa: E402

_SUBJ_RE = re.compile(r"(sub-\d+|mne_sample)")
_COMP_MIXED_RE = re.compile(
    r"^amica_python_(?P<backend>jax|numpy)_mixed(?:_chunked)?_(?P<subject>sub-\d+|mne_sample)_seed(?P<seed>\d+)_result\.json$"
)


def amari_distance(W_ref: np.ndarray, W_test: np.ndarray) -> float:
    """Compute normalized Amari distance in ``[0, 1]`` between two unmixing matrices.

    Uses ``P = W_test @ inv(W_ref)`` for square ``(n, n)`` unmixing matrices (falling back
    to ``pinv(W_ref)`` if singular or rectangular). Returns ``0.0`` when ``W_test`` equals
    ``W_ref`` up to row permutation and nonzero row scaling/sign flips.
    """
    Wa = np.asarray(W_ref, dtype=np.float64)
    Wb = np.asarray(W_test, dtype=np.float64)
    if Wa.ndim != 2 or Wb.ndim != 2 or Wa.shape != Wb.shape:
        raise ValueError(f"Shape mismatch for Amari distance: {Wa.shape} vs {Wb.shape}")
    n = Wa.shape[0]
    if n < 2:
        return 0.0
    if Wa.shape[0] == Wa.shape[1]:
        try:
            W_inv = np.linalg.inv(Wa)
        except np.linalg.LinAlgError:
            W_inv = np.linalg.pinv(Wa)
    else:
        W_inv = np.linalg.pinv(Wa)
    P = np.abs(Wb @ W_inv)
    row_max = np.max(P, axis=1)
    col_max = np.max(P, axis=0)
    row_terms = np.where(row_max > 0.0, np.sum(P, axis=1) / np.where(row_max > 0.0, row_max, 1.0) - 1.0, 0.0)
    col_terms = np.where(col_max > 0.0, np.sum(P, axis=0) / np.where(col_max > 0.0, col_max, 1.0) - 1.0, 0.0)
    return float((np.sum(row_terms) + np.sum(col_terms)) / (2.0 * n * (n - 1)))


def compute_agreement_metrics(
    *,
    W_f64: np.ndarray,
    W_mixed: np.ndarray,
    ll_f64: float | None,
    ll_mixed: float | None,
) -> dict[str, Any]:
    """Compute LL difference, Amari distance, and Hungarian-matched component |r|."""
    Wa = np.asarray(W_f64, dtype=np.float64)
    Wb = np.asarray(W_mixed, dtype=np.float64)
    sim = matched_row_similarity(Wa, Wb, metric="pearson")
    amari = amari_distance(Wa, Wb)
    if ll_f64 is not None and ll_mixed is not None and np.isfinite(ll_f64) and np.isfinite(ll_mixed):
        signed_dll = float(ll_mixed - ll_f64)
        abs_dll = float(abs(signed_dll))
    else:
        signed_dll = None
        abs_dll = None
    return {
        "n_components": int(Wa.shape[0]),
        "f64_ll_final": float(ll_f64) if ll_f64 is not None else None,
        "mixed_ll_final": float(ll_mixed) if ll_mixed is not None else None,
        "signed_norm_ll_diff": signed_dll,
        "abs_norm_ll_diff": abs_dll,
        "amari_distance": float(amari),
        "matched_corr_median": float(sim["median"]),
        "matched_corr_worst": float(sim["min"]),
        "matched_corr_mean": float(sim["mean"]),
    }


def _extract_v3_block(doc: dict[str, Any]) -> dict[str, Any]:
    return doc["amica"] if ("amica" in doc and isinstance(doc["amica"], dict)) else doc


def _extract_v3_ll_final(block: dict[str, Any]) -> float | None:
    conv = block.get("convergence")
    if isinstance(conv, dict) and conv.get("log_likelihood"):
        arr = np.asarray(conv["log_likelihood"], dtype=np.float64).ravel()
        if arr.size > 0 and np.isfinite(arr[-1]):
            return float(arr[-1])
    if block.get("ll_history"):
        arr = np.asarray(block["ll_history"], dtype=np.float64).ravel()
        if arr.size > 0 and np.isfinite(arr[-1]):
            return float(arr[-1])
    if block.get("ll_final") is not None:
        return float(block["ll_final"])
    return None


def _extract_v3_unmixing(json_path: Path, block: dict[str, Any]) -> tuple[np.ndarray, str]:
    """Load unmixing matrix ``W`` from JSON ``unmixing_matrix_white``/``W``, sibling ``_ica.fif``, or topographies."""
    for key in ("unmixing_matrix_white", "W", "unmixing_matrix"):
        val = block.get(key)
        if val is not None:
            arr = np.asarray(val, dtype=np.float64)
            if arr.ndim == 2 and arr.size > 0:
                return arr, f"json:{key}"

    fif_path = json_path.with_name(json_path.stem + "_ica.fif")
    if fif_path.exists():
        import mne
        ica = mne.preprocessing.read_ica(str(fif_path), verbose="ERROR")
        if getattr(ica, "unmixing_matrix_", None) is not None:
            return np.asarray(ica.unmixing_matrix_, dtype=np.float64), "ica_fif:unmixing_matrix_"

    topo = block.get("topographies")
    if topo is not None:
        arr = np.asarray(topo, dtype=np.float64)
        if arr.ndim == 2 and arr.size > 0:
            return arr, "json:topographies_fallback"

    raise ValueError(f"Could not find unmixing matrix W (or sibling _ica.fif) for {json_path}")


def _subject_key_from_v3(path: Path, doc: dict[str, Any]) -> tuple[str, str, str, str]:
    blk = _extract_v3_block(doc)
    ds = str(doc.get("dataset") or blk.get("dataset") or path.parent.name)
    subj = str(doc.get("subject") or blk.get("subject") or "")
    if not subj:
        m = _SUBJ_RE.search(path.name)
        subj = m.group(1) if m else path.stem
    backend = str(blk.get("backend") or doc.get("backend") or ("numpy" if "_numpy_" in path.name else "jax")).lower()
    device = str(blk.get("device") or doc.get("device") or ("gpu" if "_gpu.json" in path.name else "cpu")).lower()
    return ds, subj, backend, device


def _is_warmup(path: Path, doc: dict[str, Any] | None = None) -> bool:
    if any(part.lower() in ("warmup", "warmups") for part in path.parts) or path.name.lower().startswith("warmup_"):
        return True
    if isinstance(doc, dict):
        if bool(doc.get("is_warmup", False)):
            return True
        blk = doc.get("amica")
        if isinstance(blk, dict) and bool(blk.get("is_warmup", False)):
            return True
    return False


def _record_timing_valid(doc: dict[str, Any], blk: dict[str, Any] | None = None) -> tuple[bool, str | None]:
    for obj in (doc, blk):
        if isinstance(obj, dict) and "timing_valid" in obj:
            tv = bool(obj["timing_valid"])
            return tv, (None if tv else (obj.get("timing_invalid_reason") or "marked timing_valid=false"))
    return True, None


def audit_realeeg_dirs(f64_root: Path, mixed_root: Path) -> dict[str, Any]:
    """Pair all v3 mixed-precision JSONs (JAX GPU or NumPy CPU) against matching ``float64`` v3 JSONs."""
    f64_map: dict[tuple[str, str, str, str], Path] = {}
    for p in sorted(f64_root.rglob("benchmark_*.json")):
        if _is_warmup(p) or "_mixed_" in p.name or "_f32_" in p.name:
            continue
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if _is_warmup(p, doc):
            continue
        blk = _extract_v3_block(doc)
        if str(blk.get("dtype", "float64")).lower() != "float64":
            continue
        f64_map[_subject_key_from_v3(p, doc)] = p

    pairs: list[dict[str, Any]] = []
    unmatched_mixed: list[str] = []
    for mp in sorted(mixed_root.rglob("benchmark_*.json")):
        if _is_warmup(mp):
            continue
        try:
            mdoc = json.loads(mp.read_text(encoding="utf-8"))
        except Exception:
            continue
        if _is_warmup(mp, mdoc):
            continue
        mblk = _extract_v3_block(mdoc)
        if str(mblk.get("dtype", "")).lower() != "mixed" and "_mixed_" not in mp.name:
            continue
        key = _subject_key_from_v3(mp, mdoc)
        fp = f64_map.get(key)
        if fp is None:
            # Allow matching by (subject, backend, device) when roots point to one dataset folder
            sub_matches = [v for (_, s, b, dv), v in f64_map.items() if (s, b, dv) == key[1:]]
            fp = sub_matches[0] if len(sub_matches) == 1 else None
        if fp is None:
            unmatched_mixed.append(str(mp))
            continue

        fdoc = json.loads(fp.read_text(encoding="utf-8"))
        fblk = _extract_v3_block(fdoc)
        W_f64, src_f64 = _extract_v3_unmixing(fp, fblk)
        W_mix, src_mix = _extract_v3_unmixing(mp, mblk)
        metrics = compute_agreement_metrics(
            W_f64=W_f64,
            W_mixed=W_mix,
            ll_f64=_extract_v3_ll_final(fblk),
            ll_mixed=_extract_v3_ll_final(mblk),
        )
        f_tv, f_reason = _record_timing_valid(fdoc, fblk)
        m_tv, m_reason = _record_timing_valid(mdoc, mblk)
        pairs.append({
            "dataset": key[0],
            "subject": key[1],
            "backend": key[2],
            "device": key[3],
            "f64_json": str(fp),
            "mixed_json": str(mp),
            "w_source_f64": src_f64,
            "w_source_mixed": src_mix,
            "f64_timing_valid": f_tv,
            "mixed_timing_valid": m_tv,
            "timing_invalid_reason": f_reason or m_reason,
            "f64_fit_time_s": (fblk.get("fit_time_s", fblk.get("runtime_s")) if f_tv else None),
            "mixed_fit_time_s": (mblk.get("fit_time_s", mblk.get("runtime_s")) if m_tv else None),
            "f64_n_iter": fblk.get("n_iter"),
            "mixed_stop_iter": mblk.get("stop_iter", mblk.get("n_iter")),
            "mixed_stop_reason": mblk.get("stop_reason"),
            "mixed_nvml_peak_vram_gb": mblk.get("nvml_peak_vram_gb"),
            "mixed_estep_path": mblk.get("estep_path"),
            "mixed_triton_estep_used": mblk.get("triton_estep_used"),
            **metrics,
        })

    if not pairs:
        raise FileNotFoundError(
            f"No matched float64/mixed v3 pairs found between f64={f64_root} and mixed={mixed_root}"
        )

    return _summarize_pairs("realeeg", pairs, extra={"f64_root": str(f64_root), "mixed_root": str(mixed_root), "unmatched_mixed": unmatched_mixed})


def audit_comparator_dir(root: Path) -> dict[str, Any]:
    """Pair ``amica_python_{jax,numpy}_mixed*`` vs matching ``float64`` results in ``root``."""
    pairs: list[dict[str, Any]] = []
    unmatched_mixed: list[str] = []
    for mp in sorted(root.rglob("*_result.json")):
        if _is_warmup(mp):
            continue
        m = _COMP_MIXED_RE.match(mp.name)
        if not m:
            continue
        backend = m.group("backend")
        subj = m.group("subject")
        seed = int(m.group("seed"))
        if backend == "numpy":
            cand_np = mp.parent / f"amica_python_numpy_{subj}_seed{seed}_result.json"
            fp = cand_np if cand_np.exists() else None
        else:
            # Prefer chunked float64 pair; fall back to full-batch float64 pair in same directory.
            cand_chunked = mp.parent / f"amica_python_jax_chunked_{subj}_seed{seed}_result.json"
            cand_full = mp.parent / f"amica_python_jax_{subj}_seed{seed}_result.json"
            fp = cand_chunked if cand_chunked.exists() else (cand_full if cand_full.exists() else None)
        if fp is None:
            unmatched_mixed.append(str(mp))
            continue

        fdoc = json.loads(fp.read_text(encoding="utf-8"))
        mdoc = json.loads(mp.read_text(encoding="utf-8"))
        if _is_warmup(fp, fdoc) or _is_warmup(mp, mdoc):
            continue
        if "error" in fdoc or "error" in mdoc:
            continue
        if not fdoc.get("W") or not mdoc.get("W"):
            continue
        metrics = compute_agreement_metrics(
            W_f64=np.asarray(fdoc["W"], dtype=np.float64),
            W_mixed=np.asarray(mdoc["W"], dtype=np.float64),
            ll_f64=float(fdoc["ll_final"]) if fdoc.get("ll_final") is not None else None,
            ll_mixed=float(mdoc["ll_final"]) if mdoc.get("ll_final") is not None else None,
        )
        f_tv, f_reason = _record_timing_valid(fdoc)
        m_tv, m_reason = _record_timing_valid(mdoc)
        pairs.append({
            "study_subdir": str(mp.parent.relative_to(root)),
            "backend": backend,
            "subject": subj,
            "seed": seed,
            "device": mdoc.get("device"),
            "max_iter": mdoc.get("max_iter"),
            "f64_json": str(fp),
            "mixed_json": str(mp),
            "f64_timing_valid": f_tv,
            "mixed_timing_valid": m_tv,
            "timing_invalid_reason": f_reason or m_reason,
            "f64_fit_time_s": (fdoc.get("fit_time_s") if f_tv else None),
            "mixed_fit_time_s": (mdoc.get("fit_time_s") if m_tv else None),
            "f64_n_iter": fdoc.get("n_iter"),
            "mixed_stop_iter": mdoc.get("stop_iter", mdoc.get("n_iter")),
            "mixed_stop_reason": mdoc.get("stop_reason"),
            "mixed_nvml_peak_vram_gb": mdoc.get("nvml_peak_vram_gb"),
            "mixed_estep_path": mdoc.get("estep_path"),
            "mixed_triton_estep_used": mdoc.get("triton_estep_used"),
            **metrics,
        })

    if not pairs:
        raise FileNotFoundError(f"No matched float64/mixed comparator pairs found under {root}")

    return _summarize_pairs("comparator", pairs, extra={"root": str(root), "unmatched_mixed": unmatched_mixed})


def _summarize_pairs(mode: str, pairs: list[dict[str, Any]], *, extra: dict[str, Any]) -> dict[str, Any]:
    dlls = [p["abs_norm_ll_diff"] for p in pairs if p.get("abs_norm_ll_diff") is not None]
    amaris = [p["amari_distance"] for p in pairs if p.get("amari_distance") is not None]
    med_rs = [p["matched_corr_median"] for p in pairs if p.get("matched_corr_median") is not None]
    min_rs = [p["matched_corr_worst"] for p in pairs if p.get("matched_corr_worst") is not None]
    return {
        "mode": mode,
        **extra,
        "n_pairs": len(pairs),
        "median_abs_norm_ll_diff": float(np.median(dlls)) if dlls else None,
        "max_abs_norm_ll_diff": float(np.max(dlls)) if dlls else None,
        "median_amari_distance": float(np.median(amaris)) if amaris else None,
        "max_amari_distance": float(np.max(amaris)) if amaris else None,
        "median_matched_corr_median": float(np.median(med_rs)) if med_rs else None,
        "min_matched_corr_worst": float(np.min(min_rs)) if min_rs else None,
        "pairs": pairs,
    }


def write_csv(pairs: list[dict[str, Any]], out_csv: Path) -> None:
    if not pairs:
        return
    cols = list(pairs[0].keys())
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(pairs)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["realeeg", "comparator"], required=True)
    ap.add_argument("--f64-root", type=Path, default=None, help="Root of float64 v3 JSONs (--mode realeeg)")
    ap.add_argument("--mixed-root", type=Path, default=None, help="Root of mixed v3 JSONs (--mode realeeg)")
    ap.add_argument("--root", type=Path, default=None, help="Study directory containing both float64 and mixed comparator JSONs (--mode comparator)")
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--out-csv", type=Path, default=None)
    args = ap.parse_args()

    if args.mode == "realeeg":
        if args.f64_root is None or args.mixed_root is None:
            ap.error("--mode realeeg requires --f64-root and --mixed-root")
        summary = audit_realeeg_dirs(args.f64_root, args.mixed_root)
        default_dir = args.mixed_root
    else:
        if args.root is None:
            ap.error("--mode comparator requires --root")
        summary = audit_comparator_dir(args.root)
        default_dir = args.root

    out_json = args.out_json or (default_dir / "mixed_vs_f64_agreement.json")
    out_csv = args.out_csv or (default_dir / "mixed_vs_f64_agreement.csv")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_csv(summary["pairs"], out_csv)

    print(
        f"[audit_mixed_vs_f64:{args.mode}] {summary['n_pairs']} pairs | "
        f"med |dLL|={summary['median_abs_norm_ll_diff']} max={summary['max_abs_norm_ll_diff']} | "
        f"med Amari={summary['median_amari_distance']:.4e} | "
        f"med |r|={summary['median_matched_corr_median']:.6f} worst |r|={summary['min_matched_corr_worst']:.6f} "
        f"-> {out_json}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
