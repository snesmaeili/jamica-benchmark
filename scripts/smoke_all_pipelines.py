#!/usr/bin/env python
"""End-to-end tiny smoke suite covering every ported JAMICA benchmark pipeline.

Exercises all eight pipelines on tiny synthetic data (3-5 iterations) without
requiring external datasets or network access:
  1. Main single-model runner (jax-cpu AND numpy-cpu via JAMICA_NO_JAX=1)
  2. Comparator runner (run_amica_python.py jax-cpu & numpy-cpu + MNE comparators)
  3. Parity adapter (AmicaPythonAdapter + verifying no amica_python.solver fallback)
  4. Synthetic recovery (run_one_synthetic.py CLI with pre-populated tiny cache)
  5. Topography / Fig 2 C-D (run_figure2_topography + run_topography_trajectory)
  6. Heldout CV (scripts/heldout/run_heldout_cv + benchmark/cc_benchmark/run_heldout_cv)
  7. Multimodel paper protocol (run_synthetic_multimodel.py CLI, M=1..2, 5 iters)
  8. make_main_figures.py syntax/import, provenance, and S4 rendering check

Usage:
    python scripts/smoke_all_pipelines.py [--work-dir /tmp/jamica_smoke]
"""
from __future__ import annotations

import argparse
import importlib.util
import inspect
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import mne
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

REQUIRED_PROV_KEYS = (
    "jamica_version",
    "jamica_commit",
    "jamica_file",
    "jamica_tree_digest",
    "harness_commit",
    "jax_version",
    "actual_backend",
    "device",
    "gpu_slice",
    "ptxas_version",
    "requested_chunk_size",
    "effective_chunk_size",
)


def _assert_provenance(prov: dict, *, expected_backend: str | None = None, context: str = "") -> None:
    assert isinstance(prov, dict), f"{context}: provenance is not a dict ({type(prov)})"
    missing = [k for k in REQUIRED_PROV_KEYS if k not in prov]
    assert not missing, f"{context}: missing provenance keys {missing}"
    digest = prov["jamica_tree_digest"]
    assert isinstance(digest, dict) and digest.get("n_py_files", 0) > 0
    assert isinstance(digest.get("sha256"), str) and len(digest["sha256"]) == 64
    if expected_backend is not None:
        assert prov["actual_backend"] == expected_backend, (
            f"{context}: expected actual_backend={expected_backend!r}, got {prov['actual_backend']!r}"
        )
        if expected_backend == "numpy":
            assert prov["jax_version"] is None, f"{context}: numpy arm must record jax_version=None"
        else:
            assert prov["jax_version"] is not None, f"{context}: jax arm must record jax_version"


def _subproc_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    parts = [str(REPO_ROOT)] + ([existing] if existing else [])
    env["PYTHONPATH"] = os.pathsep.join(parts)
    if extra:
        env.update(extra)
    return env


def _run_py(cmd: list[str], *, env_extra: dict[str, str] | None = None, label: str) -> subprocess.CompletedProcess:
    cp = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        env=_subproc_env(env_extra),
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    if cp.returncode != 0:
        raise RuntimeError(
            f"[{label}] subprocess exited {cp.returncode}\n"
            f"CMD: {' '.join(cmd)}\nSTDOUT:\n{cp.stdout[-2000:]}\nSTDERR:\n{cp.stderr[-2000:]}"
        )
    return cp


def _make_tiny_raw(n_channels: int = 6, n_samples: int = 600, sfreq: float = 100.0, seed: int = 0) -> mne.io.RawArray:
    rng = np.random.default_rng(seed)
    sources = rng.laplace(scale=1.0, size=(n_channels, n_samples))
    mixing = rng.standard_normal((n_channels, n_channels)) + 2.0 * np.eye(n_channels)
    data = (mixing @ sources) * 1e-5
    info = mne.create_info([f"EEG{i:02d}" for i in range(n_channels)], sfreq=sfreq, ch_types="eeg")
    return mne.io.RawArray(data, info, verbose="ERROR")


def smoke_1_main_runner(work_dir: Path) -> dict:
    """Pipeline 1: Main single-model runner on jax-cpu AND numpy-cpu (JAMICA_NO_JAX=1)."""
    out_dir = work_dir / "p1_main_runner"
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = _make_tiny_raw(n_channels=6, n_samples=600, sfreq=100.0, seed=1)
    raw_fif = out_dir / "tiny_raw.fif"
    raw.save(raw_fif, overwrite=True, verbose="ERROR")

    code = (
        "import json, sys, mne\n"
        "from pathlib import Path\n"
        "from amica_python.benchmark import runner\n"
        "raw = mne.io.read_raw_fif(sys.argv[1], preload=True, verbose='ERROR')\n"
        "backend = sys.argv[2]\n"
        "out_json = Path(sys.argv[3])\n"
        "metrics, ica = runner.run_benchmark(\n"
        "    raw, backend=backend, device='cpu', n_iter=4, n_components=4,\n"
        "    chunk_size=128, dtype='float64', random_state=0,\n"
        "    include_artifacts=True, return_ica=True,\n"
        ")\n"
        "meta = runner.build_input_metadata(raw)\n"
        "doc = runner.build_v3_document(\n"
        "    raw=raw, input_metadata=meta, method_metrics=metrics,\n"
        "    dataset='smoke', subject=1, backend=backend, device='cpu',\n"
        ")\n"
        "out_json.write_text(json.dumps(doc, indent=2), encoding='utf-8')\n"
    )

    samples = {}
    for arm, backend, env_extra, expected_backend in (
        ("jax_cpu", "jax", {"JAMICA_NO_JAX": "0", "JAX_PLATFORMS": "cpu"}, "cpu"),
        ("numpy_cpu", "numpy", {"JAMICA_NO_JAX": "1", "JAX_PLATFORMS": "cpu"}, "numpy"),
    ):
        out_json = out_dir / f"v3_{arm}.json"
        _run_py([sys.executable, "-c", code, str(raw_fif), backend, str(out_json)], env_extra=env_extra, label=f"p1_{arm}")
        doc = json.loads(out_json.read_text(encoding="utf-8"))
        prov = doc["_run"]["provenance"]
        _assert_provenance(prov, expected_backend=expected_backend, context=f"p1_{arm}")
        assert prov["requested_chunk_size"] == 128
        assert prov["effective_chunk_size"] == 128
        assert doc["amica"]["n_iter"] == 4
        samples[arm] = {
            "n_iter": doc["amica"]["n_iter"],
            "runtime_s": round(doc["amica"]["runtime_s"], 4),
            "provenance": {k: prov[k] for k in REQUIRED_PROV_KEYS},
        }
    return samples


def smoke_2_comparator(work_dir: Path) -> dict:
    """Pipeline 2: Comparator runner (run_amica_python.py jax & numpy + FastICA/Picard/Infomax)."""
    out_dir = work_dir / "p2_comparator"
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2)
    X = rng.laplace(size=(4, 600))
    npz_path = out_dir / "input.npz"
    np.savez(npz_path, X=X)
    cfg = json.dumps({"max_iter": 4, "n_mix": 2, "lrate": 0.1, "seed": 0})
    runner_py = REPO_ROOT / "benchmark" / "comparator" / "runners" / "run_amica_python.py"

    out_jax = out_dir / "jamica_jax.json"
    _run_py(
        [sys.executable, str(runner_py), "--input", str(npz_path), "--output", str(out_jax), "--config", cfg],
        env_extra={"JAMICA_NO_JAX": "0", "JAX_PLATFORMS": "cpu", "AMICA_CHUNK_SIZE": "128"},
        label="p2_jamica_jax",
    )
    doc_jax = json.loads(out_jax.read_text(encoding="utf-8"))
    _assert_provenance(doc_jax["provenance"], expected_backend="cpu", context="p2_jamica_jax")
    assert doc_jax["effective_chunk_size"] == 128
    assert np.isfinite(doc_jax["ll_final"])

    out_np = out_dir / "jamica_numpy.json"
    _run_py(
        [sys.executable, str(runner_py), "--input", str(npz_path), "--output", str(out_np), "--config", cfg],
        env_extra={"JAMICA_NO_JAX": "1", "JAX_PLATFORMS": "cpu"},
        label="p2_jamica_numpy",
    )
    doc_np = json.loads(out_np.read_text(encoding="utf-8"))
    _assert_provenance(doc_np["provenance"], expected_backend="numpy", context="p2_jamica_numpy")
    assert doc_np["effective_chunk_size"] is None
    assert np.isfinite(doc_np["ll_final"])

    # MNE comparators (FastICA + Picard + Infomax) on tiny Raw
    from amica_python.benchmark import comparators

    raw = _make_tiny_raw(n_channels=6, n_samples=600, sfreq=100.0, seed=2)
    written = comparators.fit_all_on_raw(
        raw,
        subject=1,
        n_components=4,
        random_state=0,
        methods=("fastica", "picard", "infomax"),
        max_iter=15,
        out_dir=out_dir / "mne_comparators",
        force=True,
    )
    assert set(written) == {"fastica", "picard", "infomax"}
    return {
        "jamica_jax_ll": round(doc_jax["ll_final"], 4),
        "jamica_numpy_ll": round(doc_np["ll_final"], 4),
        "mne_comparators": sorted(written.keys()),
        "provenance_sample": {k: doc_jax["provenance"][k] for k in REQUIRED_PROV_KEYS},
    }


def smoke_3_parity_adapter(work_dir: Path) -> dict:
    """Pipeline 3: Parity adapter (JAMICA side + verifying no amica_python.solver fallback)."""
    from scripts.parity.adapters.amica_python_adapter import AmicaPythonAdapter
    from scripts.parity.run_manifest_cell import DEFAULT_PARAMS

    try:
        __import__("amica_python.solver")
        raise AssertionError("amica_python.solver must not exist")
    except ModuleNotFoundError:
        pass

    rng = np.random.default_rng(3)
    X = rng.laplace(size=(4, 500)).astype(np.float64)
    params = {**DEFAULT_PARAMS, "num_models": 1, "num_mix": 2, "seed": 0, "pcakeep": 4}
    res = AmicaPythonAdapter().run(X, params, n_iters=4)
    _assert_provenance(res["provenance"], expected_backend="cpu", context="p3_parity")
    assert res["W"].shape == (4, 4) and np.all(np.isfinite(res["W"]))
    assert len(res["ll_history"]) == 4
    return {
        "n_iter": res["n_iter"],
        "ll_final": round(float(res["ll_history"][-1]), 4),
        "provenance": {k: res["provenance"][k] for k in REQUIRED_PROV_KEYS},
    }


def smoke_4_synthetic_recovery(work_dir: Path) -> dict:
    """Pipeline 4: Synthetic recovery (run_one_synthetic.py CLI, 1 tiny seed, 5 iters)."""
    out_dir = work_dir / "p4_synthetic"
    cache_dir = out_dir / "cache"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    synth_dir = REPO_ROOT / "benchmark" / "mne_synthetic"
    if str(synth_dir) not in sys.path:
        sys.path.insert(0, str(synth_dir))
    import generate_synthetic_raw as gsr

    # Build a minimal config + pre-populated cache so the real CLI runs offline
    cfg = {
        "schema_version": "smoke-v1",
        "forward": {"filename": "smoke_fwd.fif", "orientation": "fixed", "pick": "eeg"},
        "sources": {"n_true": 4, "waveform": {"kind": "laplacian"}},
        "recording": {"sfreq_sim_hz": 100.0, "sfreq_final_hz": 100.0, "duration_s": 6.0},
        "preprocess": {"highpass_hz": 1.0, "reference": "average", "pca_n_components": 4},
        "conditions": [{"id": "clean", "add_noise": False}],
        "seeds": [101],
        "methods": {
            "jax_cpu": {"family": "amica", "backend": "jax", "device": "cpu", "max_iter": 5},
            "numpy_cpu": {"family": "amica", "backend": "numpy", "device": "cpu", "max_iter": 5},
            "fastica": {"family": "comparator", "method": "fastica", "max_iter": 50, "tol": 1e-4, "fun": "logcosh"},
        },
    }
    cfg_path = out_dir / "smoke_config.json"
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    rng = np.random.default_rng(101)
    n_ch, n_src, n_samp = 6, 4, 600
    S_true = rng.laplace(size=(n_src, n_samp))
    A_true = rng.standard_normal((n_ch, n_src))
    A_true -= A_true.mean(axis=0, keepdims=True)
    X_sens = (A_true @ S_true) * 1e-5
    info = mne.create_info([f"EEG{i:02d}" for i in range(n_ch)], sfreq=100.0, ch_types="eeg")
    raw = mne.io.RawArray(X_sens, info, verbose="ERROR")
    raw.set_eeg_reference("average", projection=False, verbose="ERROR")

    paths = gsr.cache_paths(cfg, "clean", 101, cache_dir)
    raw.save(paths["raw_fif"], overwrite=True, verbose="ERROR")
    np.savez_compressed(
        paths["ground_truth"],
        A_true=A_true.astype(np.float64),
        S_true=S_true.astype(np.float32),
        src_col_indices=np.arange(n_src, dtype=np.int64),
    )
    paths["meta"].write_text(
        json.dumps(
            {
                "condition_id": "clean",
                "seed": 101,
                "fingerprint": paths["fingerprint"],
                "ch_names": list(raw.ch_names),
                "n_channels": n_ch,
                "n_samples": n_samp,
                "sfreq_final": 100.0,
                "vertex_records": [
                    {"hemi": "lh", "vertex_id": i, "src_col_index": i, "label_name": f"src-{i}"}
                    for i in range(n_src)
                ],
                "n_true_sources": n_src,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    script = synth_dir / "run_one_synthetic.py"
    _run_py(
        [
            sys.executable,
            str(script),
            "--config", str(cfg_path),
            "--condition", "clean",
            "--seed", "101",
            "--method", "jax_cpu",
            "--max-iter", "5",
            "--results-dir", str(out_dir),
            "--cache-dir", str(cache_dir),
        ],
        env_extra={"JAMICA_NO_JAX": "0", "JAX_PLATFORMS": "cpu"},
        label="p4_synthetic_jax_cpu",
    )
    doc = json.loads((out_dir / "synth_clean_seed-0101_jax_cpu.json").read_text(encoding="utf-8"))
    prov = doc["_run"]["provenance"]
    _assert_provenance(prov, expected_backend="cpu", context="p4_synthetic")
    assert doc["jax_cpu"]["n_iter"] == 5
    gt_amica = doc["jax_cpu"]["ground_truth"]
    assert np.isfinite(gt_amica["r_topo_median"])
    assert "mir_vs_truth_error" not in gt_amica
    assert np.isfinite(gt_amica["mir_vs_truth_kbits_s"])

    # Also exercise comparator arm (FastICA) end-to-end through run_one_synthetic.py
    _run_py(
        [
            sys.executable,
            str(script),
            "--config", str(cfg_path),
            "--condition", "clean",
            "--seed", "101",
            "--method", "fastica",
            "--max-iter", "50",
            "--results-dir", str(out_dir),
            "--cache-dir", str(cache_dir),
        ],
        label="p4_synthetic_fastica",
    )
    doc_fi = json.loads((out_dir / "synth_clean_seed-0101_fastica.json").read_text(encoding="utf-8"))
    gt_fi = doc_fi["fastica"]["ground_truth"]
    assert np.isfinite(gt_fi["r_topo_median"])
    assert "mir_vs_truth_error" not in gt_fi
    assert np.isfinite(gt_fi["mir_vs_truth_kbits_s"])
    return {
        "n_iter": doc["jax_cpu"]["n_iter"],
        "r_topo_median": round(gt_amica["r_topo_median"], 4),
        "amari_index": round(gt_amica["amari_index"], 4),
        "mir_vs_truth_kbits_s": round(gt_amica["mir_vs_truth_kbits_s"], 4),
        "fastica_r_topo_median": round(gt_fi["r_topo_median"], 4),
        "provenance": {k: prov[k] for k in REQUIRED_PROV_KEYS},
    }


def smoke_5_topography(work_dir: Path) -> dict:
    """Pipeline 5: Topography / Fig 2 C-D (run_figure2_topography + run_topography_trajectory)."""
    out_dir = work_dir / "p5_topography"
    snap_dir = out_dir / "snapshots"
    snap_dir.mkdir(parents=True, exist_ok=True)

    synth_dir = REPO_ROOT / "benchmark" / "mne_synthetic"
    cc_dir = REPO_ROOT / "benchmark" / "cc_benchmark"
    for p in (str(synth_dir), str(cc_dir)):
        if p not in sys.path:
            sys.path.insert(0, p)

    import run_figure2_topography as f2
    import run_topography_trajectory as f2t
    from amica_python.benchmark.provenance import collect_jamica_provenance
    from jamica import Amica, AmicaConfig

    rng = np.random.default_rng(5)
    n_ch, n_comp, n_samp = 36, f2.N_COMPONENTS, 400
    A_true = rng.standard_normal((n_ch, n_comp))
    S_true = rng.laplace(size=(n_comp, n_samp))
    X_sens = A_true @ S_true
    _, whitener, dewhitener, x_white, _ = f2.common_whitening(X_sens, n_comp)
    w0 = f2.common_initial_weights(n_comp, seed=42)
    w0_ref = w0.copy()

    a_est, w_est, cfg_rec, outcome = f2._run_amica(
        x_white, w0.copy(), whitener, dewhitener, max_iter=4
    )
    assert np.array_equal(w0, w0_ref), "_run_amica mutated w0"
    _assert_provenance(outcome["provenance"], expected_backend="cpu", context="p5_fig2_topo")
    assert a_est.shape == (n_ch, n_comp) and w_est.shape == (n_comp, n_ch)
    assert outcome["actual_n_iter"] == 4

    # Verify _run_infomax does not mutate caller's w0 in place (R2-02 / R2-26)
    f2._run_infomax(
        x_white, w0, whitener, dewhitener, max_iter=4, w_change=1e-7, n_small_angle=20
    )
    assert np.array_equal(w0, w0_ref), "_run_infomax mutated w0 in place"

    # Trajectory checkpoint path
    written = f2t.install_numbered_checkpoints(snap_dir)
    cfg = AmicaConfig(
        max_iter=4,
        num_models=1,
        num_mix_comps=2,
        dtype="float64",
        do_mean=False,
        do_sphere=False,
        pcakeep=None,
        do_reject=False,
        writestep=2,
        outdir=snap_dir,
    )
    solver = Amica(cfg, random_state=42)
    res = solver.fit(x_white, init_weights=w0.copy())
    prov_t = collect_jamica_provenance(solver=solver)
    _assert_provenance(prov_t, expected_backend="cpu", context="p5_topo_traj")
    snaps = sorted({d for d in written if d.exists()}, key=lambda d: d.name)
    assert len(snaps) >= 1
    snap = f2t.read_snapshot(snaps[-1], n_comp, n_ch)
    a_snap, _, _ = f2._sensor_matrices(snap["W_white"], whitener, dewhitener, x_white)
    score = f2t.score_maps(A_true, a_snap)
    assert np.isfinite(score["median_abs_r"])
    return {
        "fig2_n_iter": outcome["actual_n_iter"],
        "traj_n_iter": int(res.n_iter),
        "n_snapshots": len(snaps),
        "median_abs_r": round(score["median_abs_r"], 4),
        "provenance": {k: prov_t[k] for k in REQUIRED_PROV_KEYS},
    }


def smoke_6_heldout_cv(work_dir: Path) -> dict:
    """Pipeline 6: Heldout CV (scripts/heldout/run_heldout_cv.py core + _amica_fit)."""
    from types import SimpleNamespace
    from scripts.heldout import core as hcore
    from scripts.heldout import run_heldout_cv as hrun

    raw = _make_tiny_raw(n_channels=6, n_samples=1000, sfreq=100.0, seed=6)
    data = raw.get_data()
    folds = hcore.contiguous_folds(data.shape[1], n_folds=2, guard_samples=20)
    args = SimpleNamespace(
        n_components=4,
        amica_max_iter=4,
        comparator_max_iter=15,
        chunk_size=128,
        random_state=0,
    )
    fold = folds[0]
    train_raw = mne.io.RawArray(data[:, fold.train_indices], raw.info.copy(), verbose="ERROR")
    ica, elapsed, pkg, fit_params, prov = hrun._amica_fit(train_raw, args)
    assert pkg == "jamica"
    _assert_provenance(prov, expected_backend="cpu", context="p6_heldout_cv")
    assert prov["requested_chunk_size"] == 128
    assert prov["effective_chunk_size"] == 128

    test_idx = fold.test_indices[hcore.evaluation_indices(len(fold.test_indices), 400, 0)]
    ho = hcore.complete_mir_from_fitted_ica(raw, ica, indices=test_idx, n_bins=50)
    assert np.isfinite(ho["kbits_per_sec"])

    ica_fast, _, _, _ = hrun._comparator_fit(train_raw, "fastica", args)
    ho_fast = hcore.complete_mir_from_fitted_ica(raw, ica_fast, indices=test_idx, n_bins=50)
    assert np.isfinite(ho_fast["kbits_per_sec"])
    return {
        "jamica_heldout_kbits_s": round(float(ho["kbits_per_sec"]), 4),
        "fastica_heldout_kbits_s": round(float(ho_fast["kbits_per_sec"]), 4),
        "fit_seconds": round(float(elapsed), 4),
        "provenance": {k: prov[k] for k in REQUIRED_PROV_KEYS},
    }


def smoke_7_multimodel_protocol(work_dir: Path) -> dict:
    """Pipeline 7: Multimodel paper protocol (run_synthetic_multimodel.py CLI, M=1..2, 5 iters)."""
    out_dir = work_dir / "p7_multimodel"
    script = REPO_ROOT / "scripts" / "multimodel" / "paper_protocol" / "run_synthetic_multimodel.py"
    _run_py(
        [
            sys.executable,
            str(script),
            "--n-components", "4",
            "--tseg", "300",
            "--n-regimes", "2",
            "--max-h", "2",
            "--max-iter", "5",
            "--seed", "0",
            "--out-dir", str(out_dir),
        ],
        env_extra={"JAMICA_NO_JAX": "0", "JAX_PLATFORMS": "cpu"},
        label="p7_multimodel",
    )
    summary_path = out_dir / "synthetic_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    prov = summary["provenance"]
    _assert_provenance(prov, expected_backend="cpu", context="p7_multimodel")
    assert len(summary["stationary"]) == 2
    assert len(summary["non_stationary"]) == 2
    assert summary["non_stationary"][-1]["H"] == 2
    return {
        "stationary_H2_ll": round(summary["stationary"][-1]["ll"], 4),
        "non_stationary_H2_ll": round(summary["non_stationary"][-1]["ll"], 4),
        "provenance": {k: prov[k] for k in REQUIRED_PROV_KEYS},
    }


def smoke_8_make_main_figures(work_dir: Path) -> dict:
    """Pipeline 8: make_main_figures.py syntax/import, provenance, and S4 rendering check."""
    out_dir = work_dir / "p8_figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = REPO_ROOT / "scripts" / "paper" / "figures"
    script_path = fig_dir / "make_main_figures.py"
    if str(fig_dir) not in sys.path:
        sys.path.insert(0, str(fig_dir))

    spec = importlib.util.spec_from_file_location("smoke_make_main_figures", script_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)

    defaults = mod._amica_config_defaults()
    assert defaults["min_dll"] == 1e-9
    main_src = inspect.getsource(mod.main)
    assert "make_supplementary_figure4()" in main_src

    # Render S4 cleanly on a tiny synthetic DEMO_NPZ into work_dir
    demo_npz = out_dir / "mm_demo_smoke.npz"
    T = 1000
    t = np.linspace(0.0, 1.0, T)
    post = np.vstack([0.6 * (1 - t) + 0.1, 0.3 * np.ones(T), 0.6 * t + 0.1])
    post /= post.sum(axis=0, keepdims=True)
    np.savez(
        demo_npz,
        model_posteriors=post.astype(np.float32),
        sfreq=np.float64(10.0),
        event_onsets=np.asarray([40.0, 50.0, 60.0]),
        event_types=np.asarray(["cooperative", "cooperative", "cooperative"], dtype=object),
        n_components=np.int64(4),
        num_models=np.int64(3),
    )
    mod.DEMO_NPZ = demo_npz
    mod.FIG_DIR = out_dir
    s4_info = mod.make_supplementary_figure4()
    assert (out_dir / "figS4_posterior_dynamics.pdf").exists()
    assert (out_dir / "figS4_posterior_dynamics.png").exists()
    return {
        "jamica_release": mod.JAMICA_RELEASE,
        "s4_wired_in_main": True,
        "s4_rendered_pdf": str(out_dir / "figS4_posterior_dynamics.pdf"),
        "s4_info": s4_info,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, default=None)
    args = parser.parse_args()

    pipelines = [
        ("1_main_runner", smoke_1_main_runner),
        ("2_comparator", smoke_2_comparator),
        ("3_parity_adapter", smoke_3_parity_adapter),
        ("4_synthetic_recovery", smoke_4_synthetic_recovery),
        ("5_topography", smoke_5_topography),
        ("6_heldout_cv", smoke_6_heldout_cv),
        ("7_multimodel_protocol", smoke_7_multimodel_protocol),
        ("8_make_main_figures", smoke_8_make_main_figures),
    ]

    tmp_ctx = None
    if args.work_dir is None:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="jamica_smoke_")
        work_dir = Path(tmp_ctx.name)
    else:
        work_dir = args.work_dir
        work_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, dict] = {}
    t_all = time.perf_counter()
    try:
        for name, fn in pipelines:
            t0 = time.perf_counter()
            print(f"[smoke] running {name} ...", flush=True)
            res = fn(work_dir)
            dt = time.perf_counter() - t0
            summary[name] = {"status": "PASS", "elapsed_s": round(dt, 2), "result": res}
            print(f"[smoke] PASS {name} ({dt:.2f}s)", flush=True)
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()

    total_s = time.perf_counter() - t_all
    report = {"status": "ALL_PASS", "total_elapsed_s": round(total_s, 2), "pipelines": summary}
    print("\n" + json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
