"""Regression tests for Review 5 multi-model fixes (D4, R5-06, R5-07, R5-08, R5-11, R5-14, R5-16, R5-19, R5-20)."""
from __future__ import annotations

import ast
import json
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
PAPER_PROTO = REPO / "scripts" / "multimodel" / "paper_protocol"
if str(PAPER_PROTO) not in sys.path:
    sys.path.insert(0, str(PAPER_PROTO))


def test_r5_06_synthetic_runner_no_toplevel_jamica_and_explicit_config():
    """R5-06: No top-level jamica import in run_synthetic_multimodel; all runners set float64 + do_reject=False."""
    synth_path = PAPER_PROTO / "run_synthetic_multimodel.py"
    synth_src = synth_path.read_text(encoding="utf-8")
    tree = ast.parse(synth_src)
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name != "jamica", "jamica must not be imported at module top-level before backend check"
        elif isinstance(node, ast.ImportFrom):
            assert node.module != "jamica", "jamica must not be imported at module top-level before backend check"

    assert "configure_and_verify_backend" in synth_src

    for fname in ("run_synthetic_multimodel.py", "run_multimodel_benchmark.py", "run_multimodel_demo.py"):
        src = (PAPER_PROTO / fname).read_text(encoding="utf-8")
        assert 'dtype="float64"' in src or "dtype='float64'" in src, f"{fname} missing explicit dtype='float64'"
        assert "do_reject=False" in src, f"{fname} missing explicit do_reject=False"
        assert "stop_reason" in src, f"{fname} missing stop_reason logging"
        assert "converged" in src, f"{fname} missing converged logging"


def test_r5_07_per_model_sources_subtracts_model_center_c():
    """R5-07: _per_model_sources must subtract per-model centers c_ in whitened space."""
    import run_synthetic_multimodel as rsm

    rng = np.random.default_rng(7)
    n, T = 4, 200
    X = rng.standard_normal((n, T))
    mean_ = rng.standard_normal(n)
    whitener = np.eye(n) * 1.5
    W_white = np.stack([np.eye(n), -np.eye(n)], axis=0)
    W_sensor = np.stack([W_white[h] @ whitener for h in range(2)], axis=0)
    c_ = np.array([[5.0, -3.0, 2.0, -1.0], [-4.0, 6.0, -2.0, 3.0]])

    fake_res = SimpleNamespace(
        mean_=mean_,
        whitener_=whitener,
        unmixing_matrix_white_=W_white,
        unmixing_matrix_sensor_=W_sensor,
        c_=c_,
        data_scale=1.0,
    )
    got = rsm._per_model_sources(fake_res, X)
    Xw = whitener @ (X - mean_[:, None])
    expected = np.stack([W_white[h] @ (Xw - c_[h][:, None]) for h in range(2)], axis=0)
    np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-12)


def test_r5_07_score_fit_uses_injective_hungarian_and_reports_regime_metrics():
    """R5-07: Injective Hungarian matching exposes collapse; reports accuracy, ARI, boundary F1, unmatched mass."""
    import run_synthetic_multimodel as rsm

    rng = np.random.default_rng(11)
    n, Tseg, K = 4, 300, 3
    X, regimes = rsm.gen_nonstationary(n, Tseg, K, seed=11)
    T = X.shape[1]

    # Case 1: H=3 collapsed fit where regimes 0 and 1 BOTH peak on model 0,
    # model 1 matches regime 2, and model 2 is garbage/unused.
    v_collapsed = np.full((3, T), 0.01)
    v_collapsed[0, 0 : 2 * Tseg] = 0.98
    v_collapsed[1, 2 * Tseg : 3 * Tseg] = 0.98
    v_collapsed /= v_collapsed.sum(axis=0, keepdims=True)

    garbage_A = rng.standard_normal((n, n))
    mix = np.stack([regimes[0]["A"], regimes[2]["A"], garbage_A], axis=0)
    W = np.stack([np.linalg.inv(mix[h]) for h in range(3)], axis=0)
    res_collapsed = SimpleNamespace(
        gm_=np.array([0.66, 0.33, 0.01]),
        log_likelihood=np.array([-2.0, -1.5]),
        model_posteriors_=v_collapsed,
        mixing_matrix_sensor_=mix,
        unmixing_matrix_sensor_=W,
        unmixing_matrix_white_=W,
        whitener_=np.eye(n),
        mean_=np.zeros(n),
        c_=np.zeros((3, n)),
        data_scale=1.0,
        n_iter=100,
        converged=False,
    )
    row = rsm._score_fit(res_collapsed, X, regimes, sfreq=100.0)
    assert "matched_regime_to_model" in row
    # Strictly injective: 3 regimes mapped to 3 DISTINCT models!
    assert len(set(row["matched_regime_to_model"].values())) == 3
    assert "regime_accuracy" in row and row["regime_accuracy"] < 0.75
    assert "regime_ari" in row and row["regime_ari"] < 0.8
    assert "transition_boundary_f1" in row
    assert "unmatched_model_mass" in row
    assert row["weight_collapse"] is True  # min_prior = 0.01 < 0.02

    # Case 2: H=4 > K=3 where extra model 3 steals 20% mass -> unmatched_model_mass > 0.15
    v_over = np.full((4, T), 0.01)
    for k in range(3):
        v_over[k, regimes[k]["sl"]] = 0.77
    v_over[3, :] = 0.20
    v_over /= v_over.sum(axis=0, keepdims=True)
    mix4 = np.stack([regimes[0]["A"], regimes[1]["A"], regimes[2]["A"], garbage_A], axis=0)
    W4 = np.stack([np.linalg.inv(mix4[h]) for h in range(4)], axis=0)
    res_over = SimpleNamespace(
        gm_=np.array([0.27, 0.27, 0.26, 0.20]),
        log_likelihood=np.array([-2.0, -1.2]),
        model_posteriors_=v_over,
        mixing_matrix_sensor_=mix4,
        unmixing_matrix_sensor_=W4,
        unmixing_matrix_white_=W4,
        whitener_=np.eye(n),
        mean_=np.zeros(n),
        c_=np.zeros((4, n)),
        data_scale=1.0,
        n_iter=100,
        converged=True,
    )
    row_over = rsm._score_fit(res_over, X, regimes, sfreq=100.0)
    assert row_over["unmatched_model_mass"] == pytest.approx(0.20, abs=1e-6)
    assert row_over["regime_accuracy"] == pytest.approx(1.0, abs=1e-6)
    assert row_over["transition_boundary_f1"] == pytest.approx(1.0, abs=1e-6)


def test_r5_08_r5_14_runners_embed_collapse_metadata_and_provenance():
    """R5-08 & R5-14: paper_protocol runners record ll_definition, collapse flags, collect_provenance, data sha256."""
    for fname in ("run_synthetic_multimodel.py", "run_multimodel_benchmark.py", "run_multimodel_demo.py"):
        src = (PAPER_PROTO / fname).read_text(encoding="utf-8")
        assert "collect_provenance" in src, f"{fname} missing collect_provenance"
        assert "input_data_sha256" in src, f"{fname} missing input_data_sha256"
        assert "ll_definition" in src, f"{fname} missing ll_definition"
        assert "weight_collapse" in src, f"{fname} missing weight_collapse"


def test_r5_11_synthetic_decoupled_seeds_and_archive_aggregator(tmp_path):
    """R5-11: --data-seed and --fit-seed are separate; 10-seed archive producer aggregates median/IQR/failures."""
    import run_synthetic_multimodel as rsm

    args = rsm.parse_args(["--data-seed", "3", "--fit-seed", "1003", "--out-dir", str(tmp_path)])
    assert args.data_seed == 3
    assert args.fit_seed == 1003

    submit_src = (PAPER_PROTO / "submit_multimodel_synthetic.sh").read_text(encoding="utf-8")
    assert "--data-seed" in submit_src and "--fit-seed" in submit_src

    # Write 3 synthetic seed summaries (1 collapsed/failed at H=3, 2 healthy) and aggregate
    for s, err3, collapsed in ((0, 0.02, False), (1, 0.03, False), (2, 0.45, True)):
        sdir = tmp_path / f"seed{s}"
        sdir.mkdir()
        payload = {
            "config": {"data_seed": s, "fit_seed": 1000 + s, "n_regimes": 3, "max_h": 3},
            "stationary": [
                {"H": 1, "ll": -5.0, "model_error": 0.01, "sir_db": 35.0, "n_eff": 1.0, "weight_collapse": False},
                {"H": 3, "ll": -5.0, "model_error": 0.01, "sir_db": 35.0, "n_eff": 1.02, "weight_collapse": True},
            ],
            "non_stationary": [
                {"H": 1, "ll": -6.0, "model_error": 0.50, "sir_db": 2.0, "n_eff": 1.0, "weight_collapse": False},
                {"H": 3, "ll": -5.2 if not collapsed else -5.8, "model_error": err3, "sir_db": 30.0 if not collapsed else 5.0, "n_eff": 2.98 if not collapsed else 1.01, "weight_collapse": collapsed},
            ],
        }
        (sdir / "synthetic_summary.json").write_text(json.dumps(payload), encoding="utf-8")

    archive = rsm.aggregate_seed_archive(tmp_path)
    assert archive["n_seeds"] == 3
    ns_h3 = next(r for r in archive["non_stationary_by_H"] if r["H"] == 3)
    assert ns_h3["model_error_median"] == pytest.approx(0.03)
    assert ns_h3["n_weight_collapse"] == 1


def test_r5_16_r5_20_broken_harmonized_and_dead_code_removed_while_stage1_heldout_kept():
    """R5-16 & R5-20: Harmonized pipeline & dead scripts deleted; stage1/heldout.py kept."""
    mm_dir = REPO / "scripts" / "multimodel"
    for removed in (
        mm_dir / "run_harmonized_multimodel.py",
        mm_dir / "aggregate_harmonized_multimodel.py",
        mm_dir / "audit_harmonized_pilot.py",
        mm_dir / "make_harmonized_manifest.py",
        mm_dir / "conditional_mir.py",
        mm_dir / "slurm_harmonized_multimodel.sh",
        mm_dir / "manifests" / "main.csv",
        mm_dir / "make_stage1_synthetic_manifest.py",
        mm_dir / "paper_protocol" / "compute_multimodel_metrics.py",
        mm_dir / "stage1" / "diagnostics.py",
        mm_dir / "stage1" / "protocol.py",
        mm_dir / "stage1" / "synthetic_data.py",
        mm_dir / "stage1" / "synthetic_metrics.py",
    ):
        assert not removed.exists(), f"Dead/broken file must be removed: {removed}"

    # stage1/heldout.py MUST be kept for post-B7 redesign
    assert (mm_dir / "stage1" / "heldout.py").exists()


def test_d4_r5_19_cohort_tamia_packed_and_load_events_warning(monkeypatch, tmp_path):
    """Review A Decision 4 & R5-19: Cohort script re-enabled on TamIA 4x H100 packed; _load_events warns if missing."""
    cohort_src = (PAPER_PROTO / "submit_multimodel_cohort.sh").read_text(encoding="utf-8")
    assert "OUT OF B1 CAMPAIGN" not in cohort_src.upper()
    assert "REMOVED FROM B1" not in cohort_src.upper()
    assert "aip-kjerbi" in cohort_src
    assert "gpubase_bynode_b1" in cohort_src
    assert "XLA_PYTHON_CLIENT_PREALLOCATE=false" in cohort_src
    assert "SLURM_TMPDIR" in cohort_src
    assert "NSUB=42" in cohort_src  # ds004621 full 42-subject cohort
    assert "NSUB=25" in cohort_src  # ds004505 + ds004505_ch19
    assert "NSUB=29" in cohort_src  # ds004504
    assert "--skip-underpowered" in cohort_src

    import run_multimodel_benchmark as rmb

    monkeypatch.setenv("BIDS_ROOT_DS4505", str(tmp_path / "nonexistent_bids"))
    with pytest.warns(RuntimeWarning, match="events.tsv"):
        on, du, ty = rmb._load_events("ds004505", 1, None)
    assert on.size == 0 and du.size == 0 and ty.size == 0
