"""Unit tests for benchmark/cc_benchmark/sweep/qc_slow_fits.py."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
QC_SCRIPT = REPO / "benchmark" / "cc_benchmark" / "sweep" / "qc_slow_fits.py"


def _load_qc():
    spec = importlib.util.spec_from_file_location("_test_qc_slow_fits", QC_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def _write_cell(
    root: Path,
    *,
    chunk: str,
    impl: str,
    subj: int,
    fit_time_s: float,
    n_iter: int = 250,
    steady_iter_s: float | None = None,
    is_warmup: bool = False,
    slot_id: int = 0,
    cpulist: str = "24-95",
) -> Path:
    d = root / "cpu" / f"c{chunk}_i{n_iter}_r1"
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{impl}_sub-{subj:02d}_seed0_result.json"
    payload = {
        "implementation": impl,
        "fit_time_s": fit_time_s,
        "n_iter": n_iter,
        "steady_iter_s": steady_iter_s,
        "is_warmup": is_warmup,
        "slot_id": slot_id,
        "numactl_cpulist": cpulist,
    }
    p.write_text(json.dumps(payload), encoding="utf-8")
    return p


def test_qc_flags_pyamica_steady_iter_slow_fit(tmp_path):
    """Interior pyamica_torch cell >1.2x neighbour median on steady_iter_s is flagged."""
    qc = _load_qc()
    blocks = [
        ("1024", 0.90),
        ("4096", 0.85),
        ("16384", 0.84),
        ("65536", 1.15),   # neighbours: 16384 (0.84) & 262144 (0.86) -> med 0.85 -> ratio 1.353 > 1.2
        ("262144", 0.86),
        ("524288", 0.85),
        ("1048576", 0.84),
        ("full", 0.85),
    ]
    for ch, st in blocks:
        _write_cell(tmp_path, chunk=ch, impl="pyamica_torch", subj=2, fit_time_s=st * 250, steady_iter_s=st)

    cells = qc.scan_sweep_cells(tmp_path)
    report = qc.detect_slow_fits(cells, threshold=1.2)
    assert report["total_cells_scanned"] == 8
    assert report["n_flagged"] == 1
    hit = report["flagged_cells"][0]
    assert hit["subject"] == "sub-02"
    assert hit["impl"] == "pyamica_torch"
    assert hit["chunk_size"] == "65536"
    assert hit["metric_name"] == "steady_iter_s"
    assert hit["neighbour_chunks"] == ["16384", "262144"]
    assert hit["neighbour_median"] == pytest.approx(0.85, rel=1e-4)
    assert hit["ratio"] == pytest.approx(1.15 / 0.85, rel=1e-3)
    assert hit["rerun_target"]["impl_cli"] == "pyamica"
    assert hit["rerun_target"]["subject_id"] == 2
    assert hit["rerun_target"]["chunk"] == "65536"


def test_qc_flags_pamica_fit_time_per_iter_slow_fit(tmp_path):
    """pamica_torch (steady_iter_s=None) uses fit_time_s / n_iter and flags >1.2x outliers."""
    qc = _load_qc()
    blocks = [
        ("1024", 1.60),
        ("4096", 1.62),
        ("16384", 2.20),   # neighbours: 4096 (1.62) & 65536 (1.60) -> med 1.61 -> ratio 1.366 > 1.2
        ("65536", 1.60),
        ("262144", 1.58),
        ("524288", 1.61),
        ("full", 1.60),
    ]
    for ch, s_per_it in blocks:
        _write_cell(
            tmp_path,
            chunk=ch,
            impl="pamica_torch",
            subj=5,
            fit_time_s=s_per_it * 250.0,
            n_iter=250,
            steady_iter_s=None,
            slot_id=1,
            cpulist="120-191",
        )

    cells = qc.scan_sweep_cells(tmp_path)
    report = qc.detect_slow_fits(cells, threshold=1.2)
    assert report["n_flagged"] == 1
    hit = report["flagged_cells"][0]
    assert hit["subject"] == "sub-05"
    assert hit["impl"] == "pamica_torch"
    assert hit["chunk_size"] == "16384"
    assert hit["metric_name"] == "fit_time_s/n_iter"
    assert hit["neighbour_chunks"] == ["4096", "65536"]
    assert hit["neighbour_median"] == pytest.approx(1.61, rel=1e-4)
    assert hit["ratio"] == pytest.approx(2.20 / 1.61, rel=1e-3)
    assert hit["rerun_target"]["impl_cli"] == "pamica"
    assert hit["slot_id"] == 1 and hit["numactl_cpulist"] == "120-191"


def test_qc_edge_block_sizes_smallest_largest_and_short_subject(tmp_path):
    """Edge chunks (1024 and full) compare against their single nearest available neighbour."""
    qc = _load_qc()
    # Long subject (8 blocks): flag smallest (1024) and largest (full, neighbour=1048576)
    long_blocks = [
        ("1024", 1.25),    # vs 4096 (0.90) -> 1.389 > 1.2 -> FLAGGED
        ("4096", 0.90),
        ("16384", 0.88),
        ("65536", 0.87),
        ("262144", 0.88),
        ("524288", 0.86),
        ("1048576", 0.85),
        ("full", 1.15),    # vs 1048576 (0.85) -> 1.353 > 1.2 -> FLAGGED
    ]
    for ch, st in long_blocks:
        _write_cell(tmp_path, chunk=ch, impl="pyamica_torch", subj=2, fit_time_s=st * 250, steady_iter_s=st)

    # Short subject (7 blocks, skips 1048576): flag full (neighbour must be 524288)
    short_blocks = [
        ("1024", 1.60),
        ("4096", 1.58),
        ("16384", 1.55),
        ("65536", 1.56),
        ("262144", 1.54),
        ("524288", 1.55),
        ("full", 2.10),    # vs 524288 (1.55) -> 1.355 > 1.2 -> FLAGGED
    ]
    for ch, s_it in short_blocks:
        _write_cell(tmp_path, chunk=ch, impl="pamica_torch", subj=1, fit_time_s=s_it * 250, steady_iter_s=None)

    report = qc.detect_slow_fits(qc.scan_sweep_cells(tmp_path), threshold=1.2)
    assert report["n_flagged"] == 3
    by_key = {(f["subject"], f["impl"], f["chunk_size"]): f for f in report["flagged_cells"]}
    assert by_key[("sub-02", "pyamica_torch", "1024")]["neighbour_chunks"] == ["4096"]
    assert by_key[("sub-02", "pyamica_torch", "full")]["neighbour_chunks"] == ["1048576"]
    assert by_key[("sub-01", "pamica_torch", "full")]["neighbour_chunks"] == ["524288"]


def test_qc_ignores_normal_cells_warmup_and_other_impls(tmp_path):
    """Cells <= 1.2x (including exact 1.20x), warmup files, and non-target impls are never flagged."""
    qc = _load_qc()
    # Normal cells including exact 1.20x boundary (strict > 1.2)
    for ch, st in [("1024", 1.00), ("4096", 1.00), ("16384", 1.20), ("65536", 1.00)]:
        _write_cell(tmp_path, chunk=ch, impl="pyamica_torch", subj=3, fit_time_s=st * 250, steady_iter_s=st)
    # Warmup cell with huge outlier must be ignored
    _write_cell(tmp_path, chunk="262144", impl="pyamica_torch", subj=3, fit_time_s=9999.0, steady_iter_s=40.0, is_warmup=True)
    # Non-target impl (jamica) with huge outlier must be ignored by default
    for ch, st in [("1024", 0.80), ("4096", 3.00), ("16384", 0.80)]:
        _write_cell(tmp_path, chunk=ch, impl="amica_python_jax_chunked", subj=3, fit_time_s=st * 250, steady_iter_s=st)

    cells = qc.scan_sweep_cells(tmp_path)
    report = qc.detect_slow_fits(cells, threshold=1.2)
    assert report["total_cells_scanned"] == 4
    assert report["n_flagged"] == 0
    assert report["flagged_cells"] == []
    assert "no reruns needed" in qc.format_summary(report)


def test_qc_cli_outputs_json_tsv_and_stdout(tmp_path):
    """CLI emits structured JSON, TSV, actionable stdout, and honors --fail-on-flagged."""
    for ch, st in [("4096", 0.85), ("16384", 1.20), ("65536", 0.85)]:
        _write_cell(tmp_path, chunk=ch, impl="pyamica_torch", subj=7, fit_time_s=st * 250, steady_iter_s=st)

    json_out = tmp_path / "qc_report.json"
    tsv_out = tmp_path / "qc_report.tsv"
    proc = subprocess.run(
        [
            sys.executable,
            str(QC_SCRIPT),
            "--root",
            str(tmp_path),
            "--json-out",
            str(json_out),
            "--tsv-out",
            str(tsv_out),
            "--fail-on-flagged",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 2
    assert "sub-07" in proc.stdout and "pyamica_torch" in proc.stdout and "--array=7" in proc.stdout
    jdoc = json.loads(json_out.read_text(encoding="utf-8"))
    assert jdoc["n_flagged"] == 1 and jdoc["affected_subjects"] == [7]
    tsv_lines = tsv_out.read_text(encoding="utf-8").strip().splitlines()
    assert len(tsv_lines) == 2
    assert tsv_lines[0].startswith("subject\timpl\tchunk_size\tmetric_name\t")
    assert "sub-07\tpyamica_torch\t16384\tsteady_iter_s\t" in tsv_lines[1]
