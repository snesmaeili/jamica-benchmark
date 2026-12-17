#!/usr/bin/env python3
"""Build external parity sections (backend, chunking, MNE interop) from raw campaign outputs.

Produces ``backend.json``, ``chunking.json``, and ``mne.json`` for consumption by
``scripts/parity/build_fig2_evidence.py`` inside an automated rebuild job.
"""
from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import mne
import numpy as np
from scipy.optimize import linear_sum_assignment


def _extract_mir_kbits_s(doc: dict, path: Path) -> float:
    amica = doc.get("amica") or {}
    cm = amica.get("complete_mir")
    if isinstance(cm, dict) and cm.get("kbits_per_sec") is not None:
        return float(cm["kbits_per_sec"])
    if amica.get("mir_kbits_s") is not None:
        return float(amica["mir_kbits_s"])
    raise KeyError(f"{path}: missing amica.complete_mir.kbits_per_sec (and amica.mir_kbits_s)")


def _load_W_and_mir(json_path: Path) -> tuple[np.ndarray, float]:
    doc = json.loads(json_path.read_text(encoding="utf-8"))
    mir = _extract_mir_kbits_s(doc, json_path)
    fif_path = json_path.with_name(json_path.stem + "_ica.fif")
    if not fif_path.is_file():
        raise FileNotFoundError(f"Missing ICA FIF alongside {json_path}: {fif_path}")
    ica = mne.preprocessing.read_ica(fif_path)
    W = np.asarray(ica.unmixing_matrix_, dtype=float) @ np.asarray(
        ica.pca_components_[: ica.n_components_], dtype=float
    )
    norms = np.linalg.norm(W, axis=1, keepdims=True)
    W = W / np.maximum(norms, 1e-30)
    return W, mir


def _worst_matched_r(Wa: np.ndarray, Wb: np.ndarray) -> float:
    corr = np.abs(Wa @ Wb.T)
    r, c = linear_sum_assignment(-corr)
    return float(np.min(corr[r, c]))


def build_external_jsons(
    *,
    gpu_dir: Path,
    cpu_dir: Path,
    chunking_summary: Path,
    mne_junit_xml: Path,
    out_dir: Path,
) -> tuple[Path, Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    mne.set_log_level("ERROR")

    pair_worst_rs: dict[str, list[float]] = {
        "JAX-GPU vs JAX-CPU": [],
        "JAX-GPU vs NumPy-CPU": [],
        "JAX-CPU vs NumPy-CPU": [],
    }
    max_abs_mir_diff = 0.0
    n_subjects = 0
    for idx in range(1, 26):
        sub = f"sub-{idx:02d}"
        gpu_matches = sorted(gpu_dir.glob(f"benchmark_{sub}_hp1.0hz_*_f64_jax_gpu.json"))
        jcpu_matches = sorted(cpu_dir.glob(f"benchmark_{sub}_hp1.0hz_*_f64_jax_cpu.json"))
        ncpu_matches = sorted(cpu_dir.glob(f"benchmark_{sub}_hp1.0hz_*_f64_numpy_cpu.json"))
        if not (gpu_matches and jcpu_matches and ncpu_matches):
            raise FileNotFoundError(f"Missing backend parity JSON for {sub} under {gpu_dir} / {cpu_dir}")
        W_gpu, m_gpu = _load_W_and_mir(gpu_matches[0])
        W_jcpu, m_jcpu = _load_W_and_mir(jcpu_matches[0])
        W_ncpu, m_ncpu = _load_W_and_mir(ncpu_matches[0])
        pair_worst_rs["JAX-GPU vs JAX-CPU"].append(_worst_matched_r(W_gpu, W_jcpu))
        pair_worst_rs["JAX-GPU vs NumPy-CPU"].append(_worst_matched_r(W_gpu, W_ncpu))
        pair_worst_rs["JAX-CPU vs NumPy-CPU"].append(_worst_matched_r(W_jcpu, W_ncpu))
        max_abs_mir_diff = max(
            max_abs_mir_diff,
            abs(m_gpu - m_jcpu),
            abs(m_gpu - m_ncpu),
            abs(m_jcpu - m_ncpu),
        )
        n_subjects += 1

    backend_obj = {
        "n_subjects": n_subjects,
        "pairs": list(pair_worst_rs.keys()),
        "median_worst_row_correlation": {k: float(np.median(v)) for k, v in pair_worst_rs.items()},
        "min_worst_row_correlation": {k: float(np.min(v)) for k, v in pair_worst_rs.items()},
        "maximum_absolute_mir_difference_kbits_s": float(max_abs_mir_diff),
        "source": f"{gpu_dir} + {cpu_dir} (25 ds004505 participants, jamica @ 0820572)",
    }
    backend_json = out_dir / "backend.json"
    backend_json.write_text(json.dumps(backend_obj, indent=2) + "\n", encoding="utf-8")

    chunk_raw = json.loads(chunking_summary.read_text(encoding="utf-8"))
    chunking_obj = {
        "n_components": int(chunk_raw["n_components"]),
        "n_samples": int(chunk_raw["n_samples"]),
        "max_iter": int(chunk_raw["max_iter"]),
        "chunk_size": int(chunk_raw["chunked"]["chunk_size"]),
        "absolute_final_ll_difference": float(chunk_raw["parity"]["ll_diff_final"]),
        "unmixing_frobenius_relative_error": float(chunk_raw["parity"]["W_frobenius_rel_err"]),
        "sensor_unmixing_frobenius_relative_error": float(chunk_raw["parity"]["W_sensor_frobenius_rel_err"]),
        "source": str(chunking_summary),
    }
    chunking_json = out_dir / "chunking.json"
    chunking_json.write_text(json.dumps(chunking_obj, indent=2) + "\n", encoding="utf-8")

    tree = ET.parse(mne_junit_xml)
    ts = tree.find(".//testsuite")
    tests_selected = int(ts.attrib["tests"]) if ts is not None else 0
    failures = int(ts.attrib.get("failures", "0")) if ts is not None else -1
    errors = int(ts.attrib.get("errors", "0")) if ts is not None else -1
    if failures != 0 or errors != 0 or tests_selected <= 0:
        raise RuntimeError(
            f"MNE interop XML failed: tests={tests_selected}, failures={failures}, errors={errors}"
        )
    recon_errs = []
    for p in sorted(gpu_dir.glob("benchmark_sub-*_f64_jax_gpu.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        val = (d.get("amica") or {}).get("reconstruction_error")
        if val is not None:
            recon_errs.append(float(val))
    if not recon_errs:
        raise ValueError(f"No reconstruction_error values found in {gpu_dir}")
    mne_obj = {
        "tests_selected": tests_selected,
        "tests_passed": tests_selected - failures - errors,
        "python_ci_versions": "3.10-3.13",
        "ci_operating_systems": 3,
        "transform_inverse_frobenius_relative_residual": float(np.median(recon_errs)),
        "source": str(mne_junit_xml),
    }
    mne_json = out_dir / "mne.json"
    mne_json.write_text(json.dumps(mne_obj, indent=2) + "\n", encoding="utf-8")
    return backend_json, chunking_json, mne_json


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gpu-dir", type=Path, required=True)
    ap.add_argument("--cpu-dir", type=Path, required=True)
    ap.add_argument("--chunking-summary", type=Path, required=True)
    ap.add_argument("--mne-junit-xml", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args(argv)
    b, c, m = build_external_jsons(
        gpu_dir=args.gpu_dir,
        cpu_dir=args.cpu_dir,
        chunking_summary=args.chunking_summary,
        mne_junit_xml=args.mne_junit_xml,
        out_dir=args.out_dir,
    )
    print(f"wrote {b}, {c}, {m}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
