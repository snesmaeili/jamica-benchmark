"""Unit tests for the 6 archive/paper study aggregators on synthetic fixtures."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from benchmark.cc_benchmark.sweep import aggregate_chunk_sweep as acs
from scripts.paper import (
    aggregate_comparator_studies as acmp,
    aggregate_fixed_workload as afw,
    aggregate_multimodel_study as amm,
    aggregate_node_sharing as ans,
    build_archive_manifest as bam,
)


def _write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. slow_fit_selection.tsv overlay in aggregate_chunk_sweep.py
# ---------------------------------------------------------------------------
def test_slow_fit_selection_overlay_keeps_r1_files_untouched(tmp_path: Path) -> None:
    r1_root = tmp_path / "sweep_cpu"
    r2_root = tmp_path / "sweep_cpu_r2"

    def make_rec(sub: str, fit_s: float) -> dict:
        return {
            "implementation": "pamica_torch",
            "device": "cpu",
            "dtype": "float64",
            "fit_time_s": fit_s,
            "steady_iter_s": None,
            "n_iter": 250,
            "max_iter": 250,
            "n_samples": 1_000_000,
            "ll_final": -1.1,
            "peak_rss_gb": 2.0,
            "gnu_time_max_rss_gb": 2.0,
            "threads_requested": 64,
            "timing_valid": True,
            "is_warmup": False,
            "provenance": {"cpu_model": "EPYC 9655", "hostname": "fc20001"},
        }

    # r1: sub-01 normal (2.0 s/it), sub-02 slow (3.5 s/it), sub-03 slow (3.4 s/it)
    _write_json(r1_root / "cpu/c4096_i250_r1/pamica_torch_sub-01_seed0_result.json", make_rec("sub-01", 500.0))
    _write_json(r1_root / "cpu/c4096_i250_r1/pamica_torch_sub-02_seed0_result.json", make_rec("sub-02", 875.0))
    _write_json(r1_root / "cpu/c4096_i250_r1/pamica_torch_sub-03_seed0_result.json", make_rec("sub-03", 850.0))

    # r2: sub-02 improved (2.1 s/it -> chosen=r2); sub-03 repeated slow (3.6 s/it -> chosen=r1)
    _write_json(r2_root / "cpu/c4096_i250_r1/pamica_torch_sub-02_seed0_result.json", make_rec("sub-02", 525.0))
    _write_json(r2_root / "cpu/c4096_i250_r1/pamica_torch_sub-03_seed0_result.json", make_rec("sub-03", 900.0))

    sel_tsv = tmp_path / "slow_fit_selection.tsv"
    sel_tsv.write_text(
        "cell\timpl\tsubject\tr1_value\tr2_value\tchosen\treason\n"
        "c4096_i250_r1\tpamica_torch\tsub-02\t3.500000\t2.100000\tr2\tUSE r2\n"
        "c4096_i250_r1\tpamica_torch\tsub-03\t3.400000\t3.600000\tr1\tfaster r1\n",
        encoding="utf-8",
    )

    r1_before_bytes = (r1_root / "cpu/c4096_i250_r1/pamica_torch_sub-02_seed0_result.json").read_bytes()
    out_dir = tmp_path / "agg"
    rc = acs.main([
        "--root", str(r1_root),
        "--tag", "test",
        "--out-dir", str(out_dir),
        "--slow-fit-selection", str(sel_tsv),
        "--rerun-root", str(r2_root),
    ])
    assert rc == 0
    # Original r1 file on disk must be untouched
    assert (r1_root / "cpu/c4096_i250_r1/pamica_torch_sub-02_seed0_result.json").read_bytes() == r1_before_bytes

    percell = list(csv.DictReader((out_dir / "test_cpu_percell.csv").open(encoding="utf-8")))
    by_sub = {r["subject"]: r for r in percell}
    assert by_sub["sub-01"]["source_run"] == "r1"
    assert by_sub["sub-02"]["source_run"] == "r2"
    assert float(by_sub["sub-02"]["s_per_iter_per_1m"]) == pytest.approx(2.1)
    assert by_sub["sub-03"]["source_run"] == "r1"
    assert float(by_sub["sub-03"]["s_per_iter_per_1m"]) == pytest.approx(3.4)

    summary = list(csv.DictReader((out_dir / "test_cpu_i250_summary.csv").open(encoding="utf-8")))
    assert len(summary) == 1
    assert int(summary[0]["max_iter"]) == 250
    # Selected sample: [2.0, 2.1, 3.4] -> median=2.1, Q25=2.05, Q75=2.75, IQR=0.70
    assert float(summary[0]["s_per_iter_per_1m_median"]) == pytest.approx(2.1)
    assert float(summary[0]["s_per_iter_per_1m_p25_selected"]) == pytest.approx(2.05)
    assert float(summary[0]["s_per_iter_per_1m_p75_selected"]) == pytest.approx(2.75)
    assert float(summary[0]["s_per_iter_per_1m_iqr_selected"]) == pytest.approx(0.7)
    # Unselected r1 sample: [2.0, 3.4, 3.5] -> Q25=2.70, Q75=3.45, IQR=0.75
    assert float(summary[0]["s_per_iter_per_1m_p25_r1"]) == pytest.approx(2.70)
    assert float(summary[0]["s_per_iter_per_1m_p75_r1"]) == pytest.approx(3.45)
    assert float(summary[0]["s_per_iter_per_1m_iqr_r1"]) == pytest.approx(0.75)


def test_chunk_sweep_groups_by_budget_and_excludes_numpy_f64_65536(tmp_path: Path) -> None:
    root = tmp_path / "sweep_cpu"

    def rec(impl: str, n_iter: int, fit_s: float) -> dict:
        return {
            "implementation": impl,
            "device": "cpu",
            "dtype": "mixed" if "mixed" in impl else "float64",
            "fit_time_s": fit_s,
            "steady_iter_s": fit_s / n_iter,
            "n_iter": n_iter,
            "max_iter": n_iter,
            "n_samples": 1_000_000,
            "ll_final": -1.1,
            "peak_rss_gb": 1.5,
            "gnu_time_max_rss_gb": 1.5,
            "threads_requested": 64,
            "timing_valid": True,
            "is_warmup": False,
            "provenance": {"cpu_model": "EPYC 9655", "hostname": "fc20001"},
        }

    # Block-sweep (i250) cells at c4096, c65536, cauto
    _write_json(root / "cpu/c4096_i250_r1/amica_python_jax_chunked_sub-01_seed0_result.json", rec("amica_python_jax_chunked", 250, 250.0))
    _write_json(root / "cpu/c65536_i250_r1/amica_python_jax_chunked_sub-01_seed0_result.json", rec("amica_python_jax_chunked", 250, 275.0))
    _write_json(root / "cpu/c65536_i250_r1/amica_python_numpy_mixed_sub-01_seed0_result.json", rec("amica_python_numpy_mixed", 250, 1400.0))
    _write_json(root / "cpu/cauto_i250_r1/amica_python_numpy_sub-01_seed0_result.json", rec("amica_python_numpy", 250, 825.0))

    # Other iteration budgets at c65536 (i50 and i500), plus dropped amica_python_numpy at c65536_i500
    _write_json(root / "cpu/c65536_i50_r1/amica_python_jax_chunked_sub-01_seed0_result.json", rec("amica_python_jax_chunked", 50, 60.0))
    _write_json(root / "cpu/c65536_i500_r1/amica_python_jax_chunked_sub-01_seed0_result.json", rec("amica_python_jax_chunked", 500, 560.0))
    _write_json(root / "cpu/c65536_i500_r1/amica_python_numpy_sub-01_seed0_result.json", rec("amica_python_numpy", 500, 5500.0))
    _write_json(root / "cpu/c65536_i500_r1/amica_python_numpy_mixed_sub-01_seed0_result.json", rec("amica_python_numpy_mixed", 500, 2900.0))

    out_dir = tmp_path / "agg"
    assert acs.main(["--root", str(root), "--tag", "cpu", "--out-dir", str(out_dir)]) == 0

    # 1. Dropped amica_python_numpy at c65536 must NOT appear anywhere, while cauto & numpy_mixed remain
    percell = list(csv.DictReader((out_dir / "cpu_cpu_percell.csv").open(encoding="utf-8")))
    assert not any(r["impl"] == "jamica_numpy" and r["chunk"] == "65536" for r in percell)
    assert any(r["impl"] == "jamica_numpy" and r["chunk"] == "auto" for r in percell)
    assert any(r["impl"] == "jamica_numpy_mixed" and r["chunk"] == "65536" for r in percell)

    # 2. Block-sweep summary must contain ONLY max_iter=250 rows (never mixing i50/i500)
    block_rows = list(csv.DictReader((out_dir / "cpu_cpu_block_sweep_summary.csv").open(encoding="utf-8")))
    assert {int(r["max_iter"]) for r in block_rows} == {250}
    c65k_block = [r for r in block_rows if r["chunk"] == "65536" and r["impl"] == "jamica"]
    assert len(c65k_block) == 1
    assert int(c65k_block[0]["n_cells"]) == 1
    assert float(c65k_block[0]["t_subj_median"]) == pytest.approx(275.0)

    # 3. Iteration-sweep summary must group c65536 strictly per budget (50, 250, 500) with zero mixing
    iter_rows = list(csv.DictReader((out_dir / "cpu_cpu_iter_sweep_summary.csv").open(encoding="utf-8")))
    assert all(r["chunk"] == "65536" for r in iter_rows)
    assert not any(r["impl"] == "jamica_numpy" for r in iter_rows)
    jamica_budgets = {int(r["max_iter"]): float(r["t_subj_median"]) for r in iter_rows if r["impl"] == "jamica"}
    assert jamica_budgets == {50: pytest.approx(60.0), 250: pytest.approx(275.0), 500: pytest.approx(560.0)}


def test_slow_fit_selection_overlay_missing_r2_fails_closed(tmp_path: Path) -> None:
    r1_root = tmp_path / "r1"
    r2_root = tmp_path / "r2"
    _write_json(
        r1_root / "cpu/c4096_i250_r1/pamica_torch_sub-02_seed0_result.json",
        {"implementation": "pamica_torch", "fit_time_s": 500.0, "n_iter": 250, "n_samples": 1_000_000},
    )
    sel_tsv = tmp_path / "sel.tsv"
    sel_tsv.write_text("cell\timpl\tsubject\tchosen\nc4096_i250_r1\tpamica_torch\tsub-02\tr2\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        acs.apply_slow_fit_selection(acs.load_cells(r1_root), sel_tsv, r2_root)


# ---------------------------------------------------------------------------
# 2. iter_curve + memory_pairs aggregator
# ---------------------------------------------------------------------------
def test_aggregate_comparator_iter_curve_and_memory_pairs(tmp_path: Path) -> None:
    w_ref = [[1.0, 0.0], [0.0, 1.0]]
    w_perm = [[0.0, -1.0], [1.0, 0.0]]

    ic_root = tmp_path / "comparator/itercurve/itercurve_cpu"
    for n_it, t_ref, t_cand in [(100, 12.0, 25.0), (1000, 102.0, 205.0)]:
        _write_json(
            ic_root / f"iter{n_it}/amica_python_jax_sub-01_seed0_result.json",
            {
                "implementation": "amica_python_jax",
                "device": "cpu",
                "fit_time_s": t_ref,
                "n_iter": n_it,
                "n_components": 2,
                "n_samples": 10000,
                "ll_final": -1.25,
                "peak_rss_gb": 1.2,
                "W": w_ref,
                "provenance": {"harness_commit": "8fc06adb04b5"},
            },
        )
        _write_json(
            ic_root / f"iter{n_it}/pyamica_torch_sub-01_seed0_result.json",
            {
                "implementation": "pyamica_torch",
                "device": "cpu",
                "fit_time_s": t_cand,
                "n_iter": n_it,
                "n_components": 2,
                "n_samples": 10000,
                "ll_final": -1.24,
                "peak_rss_gb": 1.8,
                "W": w_perm,
                "provenance": {"harness_commit": "8fc06adb04b5"},
            },
        )
    # Warmup must be excluded
    _write_json(
        ic_root / "iter100/warmup_amica_python_jax_sub-01_seed0_result.json",
        {"implementation": "amica_python_jax", "fit_time_s": 999.0, "n_iter": 100, "is_warmup": True},
    )

    mem_dir = tmp_path / "comparator/mem_recheck"
    _write_json(
        mem_dir / "sub-01/amica_python_jax_sub-01_seed0_result.json",
        {"implementation": "amica_python_jax", "n_components": 2, "n_samples": 10000, "gnu_time_max_rss_gb": 10.0, "fit_time_s": 50.0, "ll_final": -1.2, "W": w_ref},
    )
    _write_json(
        mem_dir / "sub-01/amica_python_jax_chunked_sub-01_seed0_result.json",
        {"implementation": "amica_python_jax_chunked", "n_components": 2, "n_samples": 10000, "gnu_time_max_rss_gb": 2.5, "fit_time_s": 52.0, "ll_final": -1.2001, "W": w_perm},
    )
    _write_json(
        mem_dir / "mem_recheck_pair_parity.json",
        {"pairs": [{"subject": "sub-01", "amari_distance": 0.002}]},
    )

    out_dir = tmp_path / "out"
    assert acmp.main(["--iter-curve-roots", str(ic_root), "--mem-recheck-dir", str(mem_dir), "--out-dir", str(out_dir)]) == 0

    slopes = list(csv.DictReader((out_dir / "iter_curve/aggregated/iter_curve_slopes.csv").open(encoding="utf-8")))
    by_impl = {r["implementation"]: r for r in slopes}
    assert float(by_impl["amica_python_jax"]["ms_per_iter_ols"]) == pytest.approx(100.0)
    assert float(by_impl["amica_python_jax"]["startup_s_ols"]) == pytest.approx(2.0)
    assert float(by_impl["pyamica_torch"]["ms_per_iter_ols"]) == pytest.approx(200.0)
    assert float(by_impl["pyamica_torch"]["worst_matched_corr_vs_ref"]) == pytest.approx(1.0)
    assert float(by_impl["pyamica_torch"]["abs_ll_diff_vs_ref"]) == pytest.approx(0.01)

    mp = list(csv.DictReader((out_dir / "memory_pairs/aggregated/memory_pairs_summary.csv").open(encoding="utf-8")))
    assert len(mp) == 1
    assert float(mp[0]["rss_reduction_ratio"]) == pytest.approx(4.0)
    assert float(mp[0]["amari_distance"]) == pytest.approx(0.002)
    assert float(mp[0]["worst_matched_corr"]) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 3. multimodel 7-substudy aggregator
# ---------------------------------------------------------------------------
def test_aggregate_multimodel_all_seven_substudies(tmp_path: Path) -> None:
    mm_root = tmp_path / "multimodel"
    for cohort in amm.REAL_SUBSTUDIES:
        cdir = mm_root / cohort
        cdir.mkdir(parents=True, exist_ok=True)
        surr_suffix = "_surrphase" if cohort.endswith("_surr") else ""
        ds = cohort.split("_")[1]
        for M, ll in [(1, -1.5), (2, -1.4)]:
            npz_p = cdir / f"mmbench_{ds}_sub-01_N16_M{M}{surr_suffix}.npz"
            np.savez(npz_p, ll_final=np.array(ll), model_weights=np.ones(M) / M, fit_time_s=np.array(10.0 * M))
            _write_json(
                npz_p.with_suffix(".provenance.json"),
                {"converged": True, "harness_commit": "8fc06adb04b5", "jamica_commit": "08205729a8cd"},
            )
    _write_json(
        mm_root / "synthetic/seed0/synthetic_summary.json",
        {
            "stationary_by_H": {"1": {"ll_final": -1.2, "delta_ll": 0.0, "sir_db": 20.0, "map_error": 0.01, "recovered": True}},
            "non_stationary_by_H": {"2": {"ll_final": -1.1, "delta_ll": 0.1, "sir_db": 18.5, "map_error": 0.02, "recovered": True}},
        },
    )

    out_dir = tmp_path / "mm_agg"
    assert amm.main(["--mm-root", str(mm_root), "--out-dir", str(out_dir)]) == 0

    per_fit = list(csv.DictReader((out_dir / "multimodel_per_fit.csv").open(encoding="utf-8")))
    assert len(per_fit) == 12
    summary = list(csv.DictReader((out_dir / "multimodel_cohort_summary.csv").open(encoding="utf-8")))
    assert len(summary) == 12
    m2_rows = [r for r in summary if int(r["M"]) == 2]
    assert all(float(r["delta_ll_vs_M1_median"]) == pytest.approx(0.1) for r in m2_rows)
    assert all(float(r["effective_models_median"]) == pytest.approx(2.0) for r in m2_rows)
    synth = list(csv.DictReader((out_dir / "multimodel_synthetic_summary.csv").open(encoding="utf-8")))
    assert len(synth) == 2


# ---------------------------------------------------------------------------
# 4. node_sharing_check consolidator
# ---------------------------------------------------------------------------
def test_consolidate_node_sharing(tmp_path: Path) -> None:
    d_cpu = tmp_path / "cpu_64c_2socket"
    for rep, val in [(0, 1.00), (1, 1.02)]:
        _write_json(
            d_cpu / f"amica_python_jax_chunked_alone_r{rep}_slot00_target.json",
            {"implementation": "amica_python_jax_chunked", "steady_iter_s": val, "provenance": {"slurm": {"SLURM_JOB_ID": "8732288"}}},
        )
    for rep, val in [(0, 1.01), (1, 1.03)]:
        _write_json(
            d_cpu / f"amica_python_jax_chunked_packed_r{rep}_slot01_target.json",
            {"implementation": "amica_python_jax_chunked", "steady_iter_s": val, "provenance": {"slurm": {"SLURM_JOB_ID": "8732288"}}},
        )
    out_dir = tmp_path / "ns_agg"
    assert ans.main(["--entry", f"fir:cpu_64c_2socket:{d_cpu}", "--out-dir", str(out_dir)]) == 0
    rows = list(csv.DictReader((out_dir / "node_sharing_summary.csv").open(encoding="utf-8")))
    assert len(rows) == 1
    assert rows[0]["cluster"] == "fir"
    assert rows[0]["job_ids"] == "8732288"
    assert float(rows[0]["slowdown_ratio"]) == pytest.approx(1.02 / 1.01)


# ---------------------------------------------------------------------------
# 5. fixed_workload check / aggregator
# ---------------------------------------------------------------------------
def test_aggregate_fixed_workload_reports_missing_cells(tmp_path: Path) -> None:
    fw_root = tmp_path / "itercurve_cpu"
    for n_it, t in [(100, 10.0), (1000, 100.0)]:
        _write_json(
            fw_root / f"iter{n_it}/amica_python_jax_sub-01_seed0_result.json",
            {"implementation": "amica_python_jax", "device": "cpu", "fit_time_s": t, "n_iter": n_it, "ll_final": -1.0, "W": [[1.0, 0.0], [0.0, 1.0]]},
        )
    out_dir = tmp_path / "fw_agg"
    assert afw.main(["--roots", str(fw_root), "--out-dir", str(out_dir)]) == 0
    audit = json.loads((out_dir / "fixed_workload_audit.json").read_text(encoding="utf-8"))
    assert audit["all_expected_present"] is False
    missing_impls = {m["implementation"] for m in audit["missing_cells"]}
    assert "amica_python_jax" not in missing_impls
    assert "fortran_amica17" in missing_impls


# ---------------------------------------------------------------------------
# 6. STUDY.md + MANIFEST.tsv builder
# ---------------------------------------------------------------------------
def test_build_archive_manifest_and_study_md(tmp_path: Path) -> None:
    archive_root = tmp_path / "archive"
    _write_json(
        archive_root / "fir/sweep_cpu/res1.json",
        {
            "benchmark_commit": "5bb00f3a424c",
            "package_version": "0.3.0",
            "package_commit": "08205729a8cd",
            "provenance": {"slurm": {"SLURM_ARRAY_JOB_ID": "8771813", "SLURM_CLUSTER_NAME": "fir"}},
        },
    )
    # Commit-less file resolved via commit_map.tsv fallback
    _write_json(
        archive_root / "tamia/fig2/analysis_audit.json",
        {"selected_sources": [0, 1]},
    )
    cmap = tmp_path / "commit_map.tsv"
    cmap.write_text(
        "path\tcommit\tevidence\n"
        "tamia/fig2/analysis_audit.json\t8fc06adb04b5\tsacct 906013\n",
        encoding="utf-8",
    )
    studies_json = tmp_path / "studies.json"
    studies_json.write_text(
        json.dumps([
            {
                "study": "block_sweep_cpu",
                "summary": "25-subject CPU block sweep on fir",
                "clusters": ["fir"],
                "job_ids": ["8771813", "8778457"],
                "jamica_commit": "08205729a8cd",
                "benchmark_commits": ["5bb00f3a424c"],
                "settings": {"threads": 64, "n_iter": 250},
                "flagged_runs": ["NumPy f64 at B=65536 dropped"],
            }
        ]),
        encoding="utf-8",
    )

    out_manifest = tmp_path / "MANIFEST.tsv"
    study_root = tmp_path / "results"
    assert (
        bam.main([
            "--root", str(archive_root),
            "--out-manifest", str(out_manifest),
            "--commit-map", str(cmap),
            "--studies-json", str(studies_json),
            "--study-results-root", str(study_root),
        ])
        == 0
    )

    rows = list(csv.DictReader(out_manifest.open(encoding="utf-8"), delimiter="\t"))
    assert list(rows[0].keys()) == bam.MANIFEST_COLUMNS
    by_path = {r["path"]: r for r in rows}
    assert by_path["fir/sweep_cpu/res1.json"]["benchmark_commit"] == "5bb00f3a424c"
    assert by_path["fir/sweep_cpu/res1.json"]["job_id"] == "8771813"
    assert len(by_path["fir/sweep_cpu/res1.json"]["sha256"]) == 64
    assert by_path["tamia/fig2/analysis_audit.json"]["benchmark_commit"] == "8fc06adb04b5"
    assert by_path["tamia/fig2/analysis_audit.json"]["cluster"] == "tamia"

    study_md = (study_root / "block_sweep_cpu/STUDY.md").read_text(encoding="utf-8")
    assert "# Study: `block_sweep_cpu`" in study_md
    assert "8771813" in study_md
    assert "NumPy f64 at B=65536 dropped" in study_md
