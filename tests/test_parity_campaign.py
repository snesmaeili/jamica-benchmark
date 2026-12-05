import csv
import hashlib
import json
import os
import stat
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from scripts.parity.adapters.amica_python_adapter import AmicaPythonAdapter
from scripts.parity.adapters.fortran_adapter import FortranAdapter
from scripts.parity.metrics import (
    match_and_align,
    match_models,
    normalized_rmse,
    rejection_metrics,
)
from scripts.parity.parity_manifest import manifest_rows
from scripts.parity.run_manifest_cell import (
    DEFAULT_PARAMS,
    THRESHOLDS,
    align_python_iteration_params,
    compare,
    load_cell,
    pass_fail,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# R3-10: Expanded manifest coverage and CSV synchronization
# ---------------------------------------------------------------------------


def test_expanded_manifest_covers_real_eeg_free_init_and_gpu_and_matches_csv():
    rows = list(manifest_rows())
    ids = [row["cell_id"] for row in rows]
    assert len(ids) == len(set(ids))
    # Original 12 single-model + 6 symmetric multi-model check cells retained
    assert sum(row["cell_id"].startswith("single_") for row in rows) >= 12
    sym_rows = [row for row in rows if row.get("category") == "symmetric_single_model_check"]
    assert len(sym_rows) == 6
    assert all(int(row["num_models"]) > 1 and int(row["fix_init"]) == 1 for row in sym_rows)
    # R3-10 additions: real-EEG pcakeep < n_channels, >=5 free-init seeds, 1 GPU cell
    real_eeg_cells = [row for row in rows if row.get("fixture_type", "").startswith("ds004")]
    assert len(real_eeg_cells) >= 1
    assert all(int(row["pcakeep"]) > 0 for row in real_eeg_cells)
    free_init_cells = [row for row in rows if not bool(int(row.get("fix_init", 1)))]
    assert len(free_init_cells) >= 5
    assert len({int(row["seed"]) for row in free_init_cells}) >= 5
    gpu_cells = [row for row in rows if row.get("device", "cpu") == "gpu"]
    assert len(gpu_cells) == 1

    # CSV on disk must match manifest_rows() 1-to-1
    csv_path = REPO_ROOT / "manifests" / "parity_cells.csv"
    with csv_path.open(newline="", encoding="utf-8") as handle:
        csv_rows = list(csv.DictReader(handle))
    assert len(csv_rows) == len(rows)
    assert [r["cell_id"] for r in csv_rows] == ids


# ---------------------------------------------------------------------------
# R3-03: 1-based schedule alignment with jamica._schedule
# ---------------------------------------------------------------------------


def test_python_iteration_controls_match_jamica_one_based_schedule():
    from jamica._schedule import newton_active, rejection_due

    params = {"newt_start": 50, "rejstart": 2}
    cell = {"do_newton": True, "do_reject": True}
    aligned = align_python_iteration_params(params, cell)
    assert aligned["newt_start"] == 50
    assert aligned["rejstart"] == 2
    assert params == {"newt_start": 50, "rejstart": 2}

    # Fortran 1-based iter=49 (0-based 48) is before Newton; iter=50 (0-based 49) activates it.
    assert not bool(newton_active(True, 48, aligned["newt_start"]))
    assert bool(newton_active(True, 49, aligned["newt_start"]))

    # Fortran 1-based rejection fires at steps 2, 5, 8, 11, 14.
    fired_steps = []
    rej_count = 0
    for iteration in range(20):
        if rejection_due(True, iteration, aligned["rejstart"], 3, rej_count, 5):
            fired_steps.append(iteration + 1)
            rej_count += 1
    assert fired_steps == [2, 5, 8, 11, 14]


# ---------------------------------------------------------------------------
# R3-04 & R3-07: AmicaPythonAdapter parameter forwarding & sphere_type default
# ---------------------------------------------------------------------------


def test_default_params_single_thread_zca_and_no_early_stop():
    assert DEFAULT_PARAMS["threads"] == 1
    assert DEFAULT_PARAMS["sphere_type"] == "zca"
    assert DEFAULT_PARAMS["use_grad_norm"] is False
    assert DEFAULT_PARAMS["use_min_dll"] is False
    assert DEFAULT_PARAMS["min_grad_norm"] == pytest.approx(1e-7)
    assert DEFAULT_PARAMS["chunk_size"] is None


def test_amica_python_adapter_forwards_grad_norm_chunk_size_and_sphere_type(monkeypatch):
    captured = {}

    class _FakeResult:
        unmixing_matrix_white_ = np.eye(3)
        mixing_matrix_white_ = np.eye(3)
        alpha_ = np.ones((2, 3)) / 2
        mu_ = np.zeros((2, 3))
        sbeta_ = np.ones((2, 3))
        rho_ = np.full((2, 3), 1.5)
        c_ = np.zeros(3)
        log_likelihood = np.array([-2.0, -1.5])
        whitener_ = np.eye(3)
        mean_ = np.zeros(3)
        n_iter = 2
        gm_ = np.array([1.0])
        model_posteriors_ = None
        sample_mask_ = None
        n_rejected_ = 0

    class _FakeAmica:
        def __init__(self, cfg, random_state=None):
            captured["cfg"] = cfg
            captured["random_state"] = random_state

        def fit(self, data, **kwargs):
            captured["fit_kwargs"] = kwargs
            return _FakeResult()

    import jamica

    monkeypatch.setattr(jamica, "Amica", _FakeAmica)
    import amica_python.benchmark.provenance as prov_mod

    monkeypatch.setattr(prov_mod, "collect_jamica_provenance", lambda **kw: {"fake": True})

    params = {
        **DEFAULT_PARAMS,
        "num_models": 1,
        "num_mix": 2,
        "do_newton": True,
        "do_reject": False,
        "seed": 7,
        "use_grad_norm": False,
        "min_grad_norm": 2.5e-7,
        "chunk_size": None,
        "sphere_type": "zca",
    }
    data = np.ones((3, 20), dtype=np.float64)
    AmicaPythonAdapter().run(data, params, n_iters=2)

    cfg = captured["cfg"]
    assert cfg.use_grad_norm is False
    assert cfg.min_grad_norm == pytest.approx(2.5e-7)
    assert cfg.chunk_size is None
    assert cfg.sphere_type == "zca"


# ---------------------------------------------------------------------------
# D1, R3-04, R3-06, R3-07, R3-11: FortranAdapter param file, float64 FDT,
# single-thread BLAS, mpirun, and SHA-256 verification gate
# ---------------------------------------------------------------------------


def _sample_params(**overrides):
    base = {
        **DEFAULT_PARAMS,
        "num_models": 3,
        "num_mix": 5,
        "do_reject": True,
        "do_newton": False,
    }
    base.update(overrides)
    return base


def test_fortran_param_file_exposes_d1_r304_r306_r307_controls(tmp_path):
    params = _sample_params(
        min_grad_norm=1e-7,
        minlrate=2e-8,
        lratefact=0.6,
        rholratefact=0.4,
        sphere_type="zca",
    )
    output = tmp_path / "run.param"
    FortranAdapter._write_param_file(
        output,
        Path("data.fdt"),
        Path("out"),
        6,
        1000,
        6,
        params,
        200,
    )
    text = output.read_text()
    assert "num_models 3" in text
    assert "num_mix_comps 5" in text
    assert "pdftype 0" in text
    assert "do_reject 1" in text
    assert "do_newton 0" in text
    assert "write_LLt 1" in text
    # D1: float64 input by default
    assert "dble_data 1" in text
    # R3-06: single thread and deterministic block size
    assert "max_threads 1" in text
    assert "do_opt_block 0" in text
    # R3-04 & R3-07: templated min_grad_norm, minlrate, lratefact, rholratefact
    assert "min_grad_norm 0.0000001" in text
    assert "minlrate 2.000000e-08" in text
    assert "lratefact 0.6" in text
    assert "rholratefact 0.4" in text
    assert "do_approx_sphere 1" in text


def _make_fake_fortran_binary(tmp_path: Path) -> Path:
    """Create a tiny fake amica17 script that captures inputs/env and writes valid outputs."""
    script = tmp_path / "fake_amica17.py"
    script.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "import numpy as np\n"
        "param_path = Path(sys.argv[1])\n"
        "kv = {}\n"
        "for line in param_path.read_text().splitlines():\n"
        "    parts = line.strip().split(None, 1)\n"
        "    if len(parts) == 2:\n"
        "        kv[parts[0]] = parts[1]\n"
        "fdt_path = Path(kv['files'])\n"
        "outdir = Path(kv['outdir'])\n"
        "outdir.mkdir(parents=True, exist_ok=True)\n"
        "record_path = os.environ.get('FAKE_FORTRAN_RECORD')\n"
        "if record_path:\n"
        "    Path(record_path).write_text(json.dumps({\n"
        "        'fdt_bytes': fdt_path.stat().st_size,\n"
        "        'fdt_head_f64': np.fromfile(fdt_path, dtype=np.float64, count=4).tolist(),\n"
        "        'dble_data': kv.get('dble_data'),\n"
        "        'OMP_NUM_THREADS': os.environ.get('OMP_NUM_THREADS'),\n"
        "        'OPENBLAS_NUM_THREADS': os.environ.get('OPENBLAS_NUM_THREADS'),\n"
        "        'MKL_NUM_THREADS': os.environ.get('MKL_NUM_THREADS'),\n"
        "        'FLEXIBLAS_NUM_THREADS': os.environ.get('FLEXIBLAS_NUM_THREADS'),\n"
        "    }))\n"
        "nx = int(kv['data_dim'])\n"
        "ns = int(kv['field_dim'])\n"
        "nw = int(kv['pcakeep'])\n"
        "nm = int(kv['num_models'])\n"
        "k = int(kv['num_mix_comps'])\n"
        "it = int(kv['max_iter'])\n"
        "np.full(it, -1.5, dtype=np.float64).tofile(outdir / 'LL')\n"
        "np.stack([np.eye(nw) for _ in range(nm)], axis=-1).ravel(order='F').astype(np.float64).tofile(outdir / 'W')\n"
        "np.zeros((nw, nm), dtype=np.float64).ravel(order='F').tofile(outdir / 'c')\n"
        "np.full(nm, 1.0 / nm, dtype=np.float64).tofile(outdir / 'gm')\n"
        "cl = np.arange(1, nw * nm + 1, dtype=np.int32).reshape((nw, nm), order='F')\n"
        "cl.ravel(order='F').tofile(outdir / 'comp_list')\n"
        "ng = nw * nm\n"
        "np.tile(np.eye(nw), (1, nm)).ravel(order='F').astype(np.float64).tofile(outdir / 'A')\n"
        "np.full((k, ng), 1.0 / k, dtype=np.float64).ravel(order='F').tofile(outdir / 'alpha')\n"
        "np.zeros((k, ng), dtype=np.float64).ravel(order='F').tofile(outdir / 'mu')\n"
        "np.ones((k, ng), dtype=np.float64).ravel(order='F').tofile(outdir / 'sbeta')\n"
        "np.full((k, ng), 1.5, dtype=np.float64).ravel(order='F').tofile(outdir / 'rho')\n"
        "np.eye(nx, dtype=np.float64).ravel(order='F').tofile(outdir / 'S')\n"
        "np.zeros(nx, dtype=np.float64).tofile(outdir / 'mean')\n"
        "llt = np.full((ns, nm + 1), -1.0, dtype=np.float64)\n"
        "llt.tofile(outdir / 'LLt')\n",
        encoding="utf-8",
    )
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return script


def test_fortran_adapter_writes_float64_sets_blas_threads_and_uses_mpirun(tmp_path, monkeypatch):
    fake_bin = _make_fake_fortran_binary(tmp_path)
    # Create a fake mpirun wrapper that logs invocation and delegates to python3
    fake_mpirun = tmp_path / "fake_mpirun"
    mpirun_log = tmp_path / "mpirun_args.json"
    fake_mpirun.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, subprocess, sys\n"
        f"open({str(mpirun_log)!r}, 'w').write(json.dumps(sys.argv[1:]))\n"
        "assert sys.argv[1:3] == ['-np', '1'], sys.argv\n"
        "rc = subprocess.call([sys.executable] + sys.argv[3:])\n"
        "sys.exit(rc)\n",
        encoding="utf-8",
    )
    fake_mpirun.chmod(fake_mpirun.stat().st_mode | stat.S_IEXEC)

    record_file = tmp_path / "record.json"
    monkeypatch.setenv("FAKE_FORTRAN_RECORD", str(record_file))
    monkeypatch.setenv("MPIRUN_BIN", str(fake_mpirun))
    monkeypatch.delenv("AMICA17_SHA_EXPECTED", raising=False)

    data = np.array(
        [[1.0 + 1e-12, 2.0 + 3e-12, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]],
        dtype=np.float64,
    )
    params = _sample_params(num_models=1, num_mix=2, do_reject=False, do_newton=True)
    adapter = FortranAdapter(fake_bin)
    res = adapter.run(data, params, n_iters=3)

    rec = json.loads(record_file.read_text())
    # D1: exact float64 bytes (8 bytes * 2 * 4 = 64) and precision preserved beyond float32
    assert rec["dble_data"] == "1"
    assert rec["fdt_bytes"] == data.size * 8
    assert rec["fdt_head_f64"][0] == pytest.approx(1.0 + 1e-12, rel=0, abs=1e-15)
    # R3-06: all thread vars pinned to 1
    assert rec["OMP_NUM_THREADS"] == "1"
    assert rec["OPENBLAS_NUM_THREADS"] == "1"
    assert rec["MKL_NUM_THREADS"] == "1"
    assert rec["FLEXIBLAS_NUM_THREADS"] == "1"
    # R3-07: mpirun -np 1 used
    mpirun_args = json.loads(mpirun_log.read_text())
    assert mpirun_args[:2] == ["-np", "1"]
    # R3-11: binary SHA-256 recorded in result
    expected_sha = hashlib.sha256(fake_bin.read_bytes()).hexdigest()
    assert res["fortran_sha256"] == expected_sha
    assert res["ms_per_iter"] >= 0.0


def test_fortran_adapter_sha256_gate_rejects_mismatch_and_short_prefix(tmp_path, monkeypatch):
    fake_bin = _make_fake_fortran_binary(tmp_path)
    data = np.ones((2, 4), dtype=np.float64)
    params = _sample_params(num_models=1, num_mix=2, do_reject=False)

    monkeypatch.setenv("AMICA17_SHA_EXPECTED", "deadbeefdeadbeef")
    with pytest.raises(RuntimeError, match="sha"):
        FortranAdapter(fake_bin).run(data, params, n_iters=2)

    monkeypatch.setenv("AMICA17_SHA_EXPECTED", "deadbeef")  # too short (<16 hex)
    with pytest.raises(RuntimeError, match="short"):
        FortranAdapter(fake_bin).run(data, params, n_iters=2)


# ---------------------------------------------------------------------------
# R3-08 & R3-09: Cosine matching, NaN/zero safety, pooled density nRMSE,
# n_iter / scale / Fro / trajectory / non-vacuous rejection checks
# ---------------------------------------------------------------------------


def test_model_matching_handles_model_permutation_and_row_signs():
    rng = np.random.default_rng(4)
    reference = np.stack([rng.normal(size=(4, 4)) for _ in range(3)])
    candidate = reference[[2, 0, 1]].copy()
    candidate[:, [1, 3]] *= -1
    assignment, correlations = match_models(reference, candidate)
    np.testing.assert_array_equal(assignment, [1, 2, 0])
    np.testing.assert_allclose(correlations, 1.0)


def test_cosine_matching_handles_zero_orthogonal_and_nan_rows():
    # Orthogonal rows (dot product == 0) must NOT be zeroed out by sign==0.
    M1 = np.eye(3, dtype=float)
    M2 = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=float)
    aligned, sims = match_and_align(M1, M2)
    assert np.all(np.isfinite(sims))
    # Row with a constant offset should NOT look identical under cosine similarity (unlike corrcoef)
    A = np.array([[1.0, -1.0, 0.5, -0.5], [0.5, 0.5, -0.5, -0.5]], dtype=float)
    B = A + 10.0
    _, sims_offset = match_and_align(A, B)
    assert float(np.min(sims_offset)) < 0.5
    # NaN row must not crash linear_sum_assignment
    M_nan = M1.copy()
    M_nan[2, 0] = np.nan
    aligned_nan, sims_nan = match_and_align(M1, M_nan)
    assert aligned_nan.shape == M1.shape
    assert np.all(np.isfinite(sims_nan))


def test_rejection_metrics_rejects_vacuous_zero_union():
    reference = np.array([True, True, False, False, True])
    candidate = np.array([True, True, False, True, True])
    metrics = rejection_metrics(reference, candidate)
    assert metrics["reference_rejected"] == 2
    assert metrics["candidate_rejected"] == 1
    assert metrics["rejected_count_difference"] == 1
    assert metrics["rejection_jaccard"] == 0.5

    # Both reject 0 samples -> MUST NOT return jaccard == 1.0!
    all_good = np.ones(10, dtype=bool)
    vacuous = rejection_metrics(all_good, all_good)
    assert vacuous["reference_rejected"] == 0
    assert vacuous["rejection_jaccard"] == 0.0


def _make_mock_solver_result(n_comp=6, n_mix=3, n_iter=20, seed=0):
    rng = np.random.default_rng(seed)
    W = np.eye(n_comp) + 0.1 * rng.normal(size=(n_comp, n_comp))
    sphere = np.eye(n_comp) + 0.05 * rng.normal(size=(n_comp, n_comp))
    alpha = rng.dirichlet(np.ones(n_mix), size=n_comp).T  # (K, C)
    mu = np.linspace(-1.0, 1.0, n_mix)[:, None] + 0.2 * rng.normal(size=(n_mix, n_comp))
    beta = 1.0 + 0.3 * rng.random((n_mix, n_comp))
    rho = 1.2 + 0.5 * rng.random((n_mix, n_comp))
    c = 0.01 * rng.normal(size=(n_comp,))
    ll = np.linspace(-3.0, -1.0, n_iter)
    return {
        "W": W,
        "A": np.linalg.inv(W),
        "alpha": alpha,
        "mu": mu,
        "beta": beta,
        "rho": rho,
        "c": c,
        "ll_history": ll,
        "sphere": sphere,
        "mean": np.zeros(n_comp),
        "n_iter": n_iter,
        "gm": np.array([1.0]),
        "model_posteriors": None,
        "sample_mask": np.ones(100, dtype=bool),
    }


def test_density_nrmse_pooled_formula_for_k1_k3_k5():
    for k in (1, 3, 5):
        ref = _make_mock_solver_result(n_comp=6, n_mix=k, n_iter=10, seed=k)
        cand = {key: (val.copy() if isinstance(val, np.ndarray) else val) for key, val in ref.items()}
        # Perturb mu by +0.05 everywhere; pooled IQR over C*K terms differs from K=1 fallback=1.0
        cand["mu"] = ref["mu"] + 0.05
        cell = {"num_models": 1, "num_mix": k, "do_newton": True, "do_reject": False, "fix_init": True, "max_iter": 10}
        m = compare(ref, cand, cell)
        expected_iqr = float(np.subtract(*np.percentile(ref["mu"].ravel(), [75, 25])))
        assert expected_iqr > 1e-6
        assert m["mu_nrmse"] == pytest.approx(0.05 / expected_iqr, rel=1e-6)
        assert m["mu_max_abs_diff"] == pytest.approx(0.05, rel=1e-6)
        assert "density_alignment" in m
        assert len(m["density_alignment"]["mu_fortran"]) == 6 * k


def test_compare_and_pass_fail_catch_n_iter_scale_traj_and_vacuous_rejection():
    ref = _make_mock_solver_result(n_comp=6, n_mix=3, n_iter=20, seed=1)
    cell = {"num_models": 1, "num_mix": 3, "do_newton": True, "do_reject": False, "fix_init": True, "max_iter": 20}

    # 1) Exact copy passes everything
    cand_ok = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in ref.items()}
    m_ok = compare(ref, cand_ok, cell)
    c_ok = pass_fail(m_ok, cell)
    assert all(c_ok.values()), c_ok

    # 2) Early-stopped candidate fails n_iter_match
    cand_short = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in ref.items()}
    cand_short["ll_history"] = ref["ll_history"][:15]
    cand_short["n_iter"] = 15
    c_short = pass_fail(compare(ref, cand_short, cell), cell)
    assert c_short["n_iter"] is False

    # 3) 100x scaled W has cosine |r|=1.0 but MUST fail Frobenius & row_scale checks
    cand_scaled = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in ref.items()}
    cand_scaled["W"] = ref["W"] * 100.0
    m_scaled = compare(ref, cand_scaled, cell)
    assert m_scaled["worst_matched_row_correlation"] == pytest.approx(1.0)
    assert m_scaled["W_aligned_frobenius_rel"] > 10.0
    assert m_scaled["row_scale_max"] == pytest.approx(100.0)
    c_scaled = pass_fail(m_scaled, cell)
    assert c_scaled["w_frobenius"] is False
    assert c_scaled["row_scale"] is False

    # 4) Trajectory divergence with matching final LL fails ll_trajectory
    cand_traj = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in ref.items()}
    cand_traj["ll_history"] = ref["ll_history"].copy()
    cand_traj["ll_history"][5] += 0.5
    c_traj = pass_fail(compare(ref, cand_traj, cell), cell)
    assert c_traj["ll_trajectory"] is False

    # 5) Vacuous 0-rejected samples on do_reject=True cell MUST fail
    rej_cell = {**cell, "do_reject": True}
    planted = np.array([10, 20, 30, 40, 50], dtype=int)
    m_vac = compare(ref, cand_ok, rej_cell, planted_outliers=planted)
    c_vac = pass_fail(m_vac, rej_cell)
    assert c_vac["rejection_nonempty"] is False
    assert c_vac["rejection_jaccard"] is False
    assert c_vac["planted_outlier_recall"] is False


# ---------------------------------------------------------------------------
# R3-11: aggregate_manifest reads --manifest CSV and embeds provenance
# ---------------------------------------------------------------------------


def test_aggregate_manifest_reads_manifest_csv_and_embeds_provenance(tmp_path):
    from scripts.parity import aggregate_manifest

    manifest_csv = tmp_path / "mini.csv"
    manifest_csv.write_text(
        "cell_id,fixture_type,num_models,num_mix,do_newton,do_reject,fix_init,shared_sphere,pcakeep,device,seed,max_iter\n"
        "cell_a,synthetic,1,3,1,0,1,1,6,cpu,42,200\n",
        encoding="utf-8",
    )
    in_dir = tmp_path / "in"
    in_dir.mkdir()
    out_dir = tmp_path / "out"
    (in_dir / "cell_a.json").write_text(
        json.dumps(
            {
                "cell": {"cell_id": "cell_a", "num_models": 1, "num_mix": 3, "device": "cpu"},
                "metrics": {"final_ll_relative_difference": 1e-9, "worst_matched_row_correlation": 1.0},
                "checks": {"final_ll": True, "unmixing": True},
                "passed": True,
                "fortran_sha256": "a" * 64,
                "jamica_provenance": {"jamica_commit": "fa1fe4b", "jamica_version": "0.3.0"},
                "provenance": {"repositories": [{"commit": "d13100a"}]},
            }
        ),
        encoding="utf-8",
    )

    aggregate_manifest.main(
        ["--manifest", str(manifest_csv), "--input-dir", str(in_dir), "--output-dir", str(out_dir)]
    )
    summary = json.loads((out_dir / "parity_summary.json").read_text())
    assert summary["expected_cells"] == 1
    assert summary["all_passed"] is True
    assert summary["provenance"]["fortran_sha256s"] == ["a" * 64]
    assert summary["provenance"]["jamica_commits"] == ["fa1fe4b"]
    assert summary["provenance"]["provenance_consistent"] is True


def test_aggregate_manifest_separates_symmetric_checks_from_true_multimodel(tmp_path):
    from scripts.parity import aggregate_manifest

    manifest_csv = tmp_path / "mini_multi.csv"
    manifest_csv.write_text(
        "cell_id,category,fixture_type,num_models,num_mix,do_newton,do_reject,fix_init,shared_sphere,pcakeep,device,seed,max_iter\n"
        "single_ok,single_model,synthetic,1,3,1,0,1,1,6,cpu,42,200\n"
        "sym_m2,symmetric_single_model_check,synthetic,2,3,1,0,1,1,6,cpu,0,300\n"
        "free_s0,free_init,synthetic,1,3,1,0,0,0,6,cpu,0,500\n",
        encoding="utf-8",
    )
    in_dir = tmp_path / "in"
    in_dir.mkdir()
    out_dir = tmp_path / "out"

    def _write(cid, num_models, fix_init, category, collapsed=False):
        (in_dir / f"{cid}.json").write_text(
            json.dumps(
                {
                    "cell": {
                        "cell_id": cid,
                        "category": category,
                        "num_models": num_models,
                        "num_mix": 3,
                        "fix_init": fix_init,
                        "seed": 0,
                        "device": "cpu",
                    },
                    "metrics": {
                        "final_ll_relative_difference": 1e-8,
                        "worst_matched_row_correlation": 0.999999,
                        **({"symmetry_collapsed": collapsed} if num_models > 1 else {}),
                    },
                    "checks": {"final_ll": True, "unmixing": True},
                    "passed": True,
                    "fortran_sha256": "a" * 64,
                    "jamica_provenance": {"jamica_commit": "fa1fe4b", "jamica_version": "0.3.0"},
                    "provenance": {"repositories": [{"commit": "d13100a"}]},
                }
            ),
            encoding="utf-8",
        )

    _write("single_ok", 1, True, "single_model")
    _write("sym_m2", 2, True, "symmetric_single_model_check", collapsed=True)
    _write("free_s0", 1, False, "free_init")

    aggregate_manifest.main(
        ["--manifest", str(manifest_csv), "--input-dir", str(in_dir), "--output-dir", str(out_dir)]
    )
    summary = json.loads((out_dir / "parity_summary.json").read_text())
    assert summary["expected_cells"] == 3
    assert summary["single_model_cells"] == 1
    assert summary["symmetric_single_model_check_cells"] == 1
    assert summary["true_multimodel_parity_cells"] == 0
    assert summary["free_init_cells"] == 1
    assert summary["gpu_cells"] == 0
    assert summary["symmetry_collapsed_count"] == 1
    assert "No true multi-model parity claim" in summary["multimodel_parity_note"]



# ---------------------------------------------------------------------------
# R3-01 & R3-05: Parity-side producer of fig2_reference_evidence.json & CSV
# ---------------------------------------------------------------------------


def test_build_fig2_evidence_produces_validated_json_and_density_csv(tmp_path):
    from scripts.parity import build_fig2_evidence

    in_dir = tmp_path / "cells"
    in_dir.mkdir()
    out_dir = tmp_path / "fig2"

    def _write_cell(cell_id, **extra):
        payload = {
            "cell": {
                "cell_id": cell_id,
                "fixture_type": extra.get("fixture_type", "synthetic"),
                "num_models": 1,
                "num_mix": extra.get("num_mix", 3),
                "do_newton": extra.get("do_newton", True),
                "do_reject": False,
                "fix_init": extra.get("fix_init", True),
                "pcakeep": extra.get("pcakeep", 6),
                "seed": extra.get("seed", 42),
                "max_iter": extra.get("max_iter", 200),
            },
            "fixture": {
                "n_channels": extra.get("n_channels", 6),
                "n_samples": extra.get("n_samples", 12000),
                "pcakeep": extra.get("pcakeep", 6),
                "max_iter": extra.get("max_iter", 200),
            },
            "metrics": {
                "final_ll_relative_difference": 1e-8,
                "final_ll_absolute_difference": 2e-8,
                "worst_matched_row_correlation": 0.9999999,
                "mean_matched_row_correlation": 0.99999995,
                "row_scale_min": 0.999999,
                "row_scale_max": 1.000001,
                "density_alignment": {
                    "alpha_fortran": [0.2, 0.5, 0.3, 0.25, 0.5, 0.25],
                    "alpha_python": [0.2, 0.5, 0.3, 0.25, 0.5, 0.25],
                    "mu_fortran": [-1.0, 0.0, 1.0, -0.8, 0.1, 0.9],
                    "mu_python": [-1.0, 0.0, 1.0, -0.8, 0.1, 0.9],
                    "beta_fortran": [1.0, 1.5, 1.1, 0.9, 1.6, 1.0],
                    "beta_python": [1.0, 1.5, 1.1, 0.9, 1.6, 1.0],
                    "rho_fortran": [1.1, 1.3, 1.2, 1.15, 1.25, 1.2],
                    "rho_python": [1.1, 1.3, 1.2, 1.15, 1.25, 1.2],
                },
            },
            "passed": True,
            "fortran_sha256": "b" * 64,
            "jamica_provenance": {"jamica_commit": "fa1fe4b", "jamica_version": "0.3.0"},
        }
        (in_dir / f"{cell_id}.json").write_text(json.dumps(payload), encoding="utf-8")

    _write_cell("single_K1_newton_no-reject", num_mix=1)
    _write_cell("single_K3_newton_no-reject", num_mix=3)
    _write_cell("single_K3_natgrad_no-reject", num_mix=3, do_newton=False)
    _write_cell("real_ds004505_sub01_pca64_newton", fixture_type="ds004505_sub01", n_channels=128, pcakeep=64, n_samples=30000)
    for s in range(5):
        _write_cell(f"free_init_K3_newton_seed{s}", fix_init=False, seed=s, max_iter=500)

    build_fig2_evidence.main(["--input-dir", str(in_dir), "--output-dir", str(out_dir)])
    ev_path = out_dir / "fig2_reference_evidence.json"
    csv_path = out_dir / "fig2_reference_density.csv"
    assert ev_path.exists()
    assert csv_path.exists()

    ev = json.loads(ev_path.read_text())
    assert ev["provenance"]["jamica_commits"] == ["fa1fe4b"]
    assert ev["provenance"]["fortran_sha256s"] == ["b" * 64]
    assert len(ev["panel_a"]) >= 4
    assert all("fixture" in row for row in ev["panel_a"])
    assert ev["free_init_summary"]["n_seeds"] == 5
    # Without backend/chunking/mne external inputs, complete must be False
    assert ev["complete"] is False

    # Density CSV has exact expected columns
    with csv_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == [
            "alpha_fortran",
            "alpha_python",
            "mu_fortran",
            "mu_python",
            "beta_fortran",
            "beta_python",
            "rho_fortran",
            "rho_python",
        ]
        assert len(list(reader)) == 6


# ---------------------------------------------------------------------------
# D2, R3-12, R3-16: Build script, Dockerfile, and Slurm parity script guards
# ---------------------------------------------------------------------------


def test_fortran_build_script_defaults_to_o3_march_native_with_o2_option():
    text = (REPO_ROOT / "fortran" / "build.sh").read_text(encoding="utf-8")
    assert "-O3 -march=native" in text
    assert "OPT_FLAGS" in text


def test_fortran_dockerfile_copies_mkl_vml_to_runtime_stage():
    text = (REPO_ROOT / "fortran" / "Dockerfile").read_text(encoding="utf-8")
    assert "COPY --from=build /src/mkl_vml.f90 /usr/local/share/amica/" in text


def test_parity_sbatch_scripts_follow_fir_conventions():
    campaign = (REPO_ROOT / "slurm" / "parity" / "parity_campaign.sbatch").read_text(encoding="utf-8")
    diag = (REPO_ROOT / "slurm" / "parity" / "parity_diagnostic.sbatch").read_text(encoding="utf-8")
    for text in (campaign, diag):
        assert "fir_env.sh" in text
        assert "cpubase_bycore_b2" not in text
        assert "AMICA_PACKAGE_REPO" not in text
        assert "OMP_NUM_THREADS=1" in text
        assert "AMICA17_SHA_EXPECTED" in text
    assert "#SBATCH --array=" in campaign
    assert "--cpus-per-task=2" in campaign
    assert "--time=00:30:00" in campaign


def test_compute_final_posteriors_matches_jamica_and_eliminates_llt_lag():
    from jamica.multimodel import compute_model_posteriors
    from scripts.parity.metrics import compute_final_posteriors

    rng = np.random.default_rng(123)
    n_models, n_comp, n_mix, n_samples = 2, 4, 3, 200
    data = rng.normal(size=(n_comp, n_samples))
    sphere = np.eye(n_comp)
    mean = np.zeros(n_comp)
    W = np.stack([np.eye(n_comp) + 0.1 * rng.normal(size=(n_comp, n_comp)) for _ in range(n_models)])
    c = 0.2 * rng.normal(size=(n_models, n_comp))
    alpha = np.full((n_models, n_mix, n_comp), 1.0 / n_mix)
    mu = np.linspace(-1.0, 1.0, n_mix)[None, :, None] + 0.1 * rng.normal(size=(n_models, n_mix, n_comp))
    beta = 1.0 + 0.2 * rng.random((n_models, n_mix, n_comp))
    rho = np.full((n_models, n_mix, n_comp), 1.5)
    gm = np.array([0.4, 0.6])

    res = {
        "W": W,
        "c": c,
        "alpha": alpha,
        "mu": mu,
        "beta": beta,
        "rho": rho,
        "gm": gm,
        "sphere": sphere,
        "mean": mean,
        "ll_history": np.array([-2.0, -1.5]),
        "n_iter": 2,
        # Deliberately stale/wrong pre-update LLt on reference to prove data-based recomputation fixes lag
        "model_posteriors": np.full((n_models, n_samples), 0.5),
    }
    p_local = compute_final_posteriors(data, res)
    p_jamica = np.asarray(
        compute_model_posteriors(data, W, c, alpha, mu, beta, rho, gm, 0.0)
    )
    np.testing.assert_allclose(p_local, p_jamica, atol=1e-12, rtol=1e-12)

    cand = {**res, "model_posteriors": p_jamica}
    cell = {"num_models": 2, "num_mix": 3, "do_newton": True, "do_reject": False, "fix_init": True, "max_iter": 2}
    m = compare(res, cand, cell, data=data)
    assert m["posterior_comparison_mode"] == "final_iterate_recomputed"
    assert m["posterior_mean_absolute_difference"] < 1e-12


def test_fortran_read_posteriors_handles_rejected_rows(tmp_path):
    # 4 samples, 2 models -> (4, 3) float64 rows; row 2 is all zeros (rejected)
    raw = np.array(
        [
            [-1.0, -2.0, -0.7],
            [-3.0, -1.0, -0.9],
            [0.0, 0.0, 0.0],
            [-2.0, -2.0, -1.3],
        ],
        dtype=np.float64,
    )
    llt = tmp_path / "LLt"
    raw.tofile(llt)
    post, mask = FortranAdapter._read_posteriors(llt, n_samples=4, n_models=2)
    np.testing.assert_array_equal(mask, [True, True, False, True])
    assert np.all(np.isnan(post[:, 2]))
    np.testing.assert_allclose(post[:, 3], [0.5, 0.5])
    np.testing.assert_allclose(post[:, mask].sum(axis=0), 1.0)


def test_build_variant_cells_use_fix_init_zero_and_sbatch_routes_variants():
    rows = list(manifest_rows())
    by_id = {r["cell_id"]: r for r in rows}
    for variant in ("seeding_only", "seeding_reduction_guards"):
        cid = f"single_K3_newton_build_{variant}"
        assert cid in by_id
        assert int(by_id[cid]["fix_init"]) == 0
        assert int(by_id[cid]["max_iter"]) == 2000
        assert by_id[cid]["fortran_build_variant"] == variant

    # CSV matches manifest_rows() fix_init values for cells 26-27
    csv_path = REPO_ROOT / "manifests" / "parity_cells.csv"
    with csv_path.open(newline="", encoding="utf-8") as handle:
        csv_by_id = {r["cell_id"]: r for r in csv.DictReader(handle)}
    for variant in ("seeding_only", "seeding_reduction_guards"):
        cid = f"single_K3_newton_build_{variant}"
        assert int(csv_by_id[cid]["fix_init"]) == 0

    # parity_campaign.sbatch routes all 3 variants + pins their recorded SHA-256s
    sbatch_txt = (REPO_ROOT / "slurm" / "parity" / "parity_campaign.sbatch").read_text(encoding="utf-8")
    for tok in (
        "fortran_build_variant",
        "all_four_changes",
        "seeding_only",
        "seeding_reduction_guards",
        "AMICA17_SEEDING_ONLY_BIN",
        "AMICA17_SEEDING_GUARDS_BIN",
        "cee41f96f4819acfd5b74ee93b1b81dbe20f938dbba31f1eb5d87db311e4b9ec",
        "7f1c683f581ae699e28546ac077e6519121faea9a0e0a634bc72fca487452d09",
    ):
        assert tok in sbatch_txt, f"parity_campaign.sbatch missing {tok!r}"


