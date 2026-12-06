"""Regression test suite for PR B — Runner Design & Implementation Comparison (Review 1).

Covers every S1/S2/S3/S4 finding fixed in PR B plus mandatory B0 design decisions:
- D1 / R1-07: Fortran float64 `.fdt` input (`dble_data 1`) in `_fortran_io.py` & `run_fortran.py`
- D3 / R1-04 / R1-17: All-impl `fir` chunk sweep (no `--exclusive`, 8-subj stratified cohort,
  hardware-homogeneity guard in `aggregate_chunk_sweep.py`, 4-CPU GPU sweep)
- R1-03: `submit_cross_recording_cpu.sh` does not skip `amica_python_jax`
- R1-05: `controls_pamica.py --control blocks` & `run_pamica.py` honor `cfg["block_size"]`
- R1-06: `run_fortran.py` sets `writestep=-1` (no per-iter disk I/O + DGEMMs)
- R1-08: `submit_iter_curve_gpu.sh` removes dead subprocess warm-up
- R1-09 / Decision 5: `run_pyamica.py` times `.to(device)` inside `t0..elapsed`; `run_amica_python.py`
  calls `jax.block_until_ready()` on CPU JAX as well as GPU JAX
- R1-10 / Decision 7: Fixed-iter scripts export `AMICA_DISABLE_EARLYSTOP=1`; all 6 runners
  disable early stopping (incl. Fortran `minlrate=0.0`, `min_grad_norm=0.0`, jamica `use_grad_norm=False`,
  neuromechanist `max_decs`)
- R1-13: Shared similarity & metric helpers in `benchmark/comparator/metrics.py` (permutation/sign
  invariance, Pearson vs cosine distinction, OLS slope/intercept/SE/CI, delta_ll, speedup, build_mem_table)
- R1-14: `ddof=1` (None at n=1) & interleaved execution in `implementation_perf.py`; paired Wilcoxon /
  bootstrap CI / Holm correction / `seed_respected=False` handling in `analyse_seeds.py`
- R1-19 / Decisions 2, 6, 8, 9, 10: Complete runner schema (`effective_config`, `block_size`,
  `input_sha256`, `python_version`, `torch_version`, `flexiblas_backend`, `fortran_build_flags`,
  `float32_matmul_precision`, `gnu_time_max_rss_gb`, `keep_best=False` in fixed-iter pAMICA,
  `pyamica` 192-thread override telemetry, shared-init agreement mode)
- R1-20: `--strict` on `check_env.py verify` in campaign scripts; no hardcoded `/scratch/hamza97` paths
- R1-21: All 6 runners emit every key in `RESULT_KEYS`; macOS `ru_maxrss` divisor; `smoke_pamica` cleanup
- R1-22: Atomic `.npz` cache in `chunk_sweep_cell.py`; no spurious venv checks in `submit_mem_recheck.sh`;
  `$COMPETITORS_VENV` respected in `submit_mem_{compare,gpu}.sh`
- R1-23: Multi-seed parity in `aggregate_pilot.py`; portable `local_bench/env.sh`; `amica-python` in
  `local_bench/README.md`; no stale `PYTORCH_NO_CUDA_MEMORY_CACHING=1` comments
- R1-24: `run_amica_python.py` populates `peak_vram_reserved_gb` from `peak_pool_bytes`
- R1-26: Dead comparator helpers removed
"""
from __future__ import annotations

import importlib.util
import inspect
import json
import os
import re
import subprocess
import sys
import time
import types
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
COMPARATOR = REPO / "benchmark" / "comparator"
RUNNERS = COMPARATOR / "runners"
CC_BENCH = REPO / "benchmark" / "cc_benchmark"
SWEEP = CC_BENCH / "sweep"
LOCAL_BENCH = REPO / "benchmark" / "local_bench"


def _load_mod(name: str, path: Path, extra_sys_paths: tuple[Path, ...] = ()):
    for p in (path.parent, *extra_sys_paths):
        sp = str(p)
        if sp not in sys.path:
            sys.path.insert(0, sp)
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# D1 / R1-07 & R1-06 & R1-10: Fortran float64 .fdt, writestep=-1, earlystop off
# ---------------------------------------------------------------------------


def test_d1_r1_07_fortran_io_writes_float64_and_dble_data(tmp_path):
    fio = _load_mod("_prb_fio", RUNNERS / "_fortran_io.py")
    rng = np.random.default_rng(42)
    # Include fine float64 precision that float32 would destroy.
    X = rng.standard_normal((4, 32)).astype(np.float64) + 1e-9
    fdt = tmp_path / "data.fdt"
    fio.write_fdt(X, fdt)
    assert fdt.stat().st_size == X.size * 8, "write_fdt must default to float64 (8 bytes/sample)"
    loaded = np.fromfile(fdt, dtype="<f8").reshape(X.shape, order="F")
    np.testing.assert_array_equal(loaded, X)

    param = tmp_path / "amica.param"
    fio.write_param(param, files=str(fdt), outdir=str(tmp_path) + "/", n_channels=4, n_samples=32)
    text = param.read_text(encoding="utf-8")
    assert "dble_data 1" in text
    assert "byte_size 4" in text  # amica17 uses recl = 2 * nbyte * datsize when dble_data=1


def test_r1_06_r1_07_r1_10_run_fortran_params_and_schema(monkeypatch, tmp_path):
    rf = _load_mod("_prb_rf", RUNNERS / "run_fortran.py")
    common = _load_mod("_prb_common_rf", RUNNERS / "_common.py")
    X = np.random.default_rng(7).standard_normal((4, 65536))
    npz = tmp_path / "in.npz"
    np.savez(npz, X=X)
    out = tmp_path / "out.json"
    fake_bin = tmp_path / "amica17"
    fake_bin.write_bytes(b"fake-bin")

    captured: dict = {}
    orig_write_param = rf.fio.write_param
    orig_write_fdt = rf.fio.write_fdt

    def spy_write_fdt(arr, path, **kw):
        p = orig_write_fdt(arr, path, **kw)
        captured["fdt_bytes"] = Path(p).stat().st_size
        return p

    def spy_write_param(path, **kw):
        p = orig_write_param(path, **kw)
        captured["param_kw"] = dict(kw)
        captured["param_text"] = Path(p).read_text(encoding="utf-8")
        return p

    class _FakeCP:
        returncode = 0
        stdout = ""
        stderr = "Maximum resident set size (kbytes): 8192\n"

    monkeypatch.setenv("AMICA_THREADS", "4")
    monkeypatch.setenv("AMICA_DISABLE_EARLYSTOP", "1")
    monkeypatch.setenv("AMICA17_BIN", str(fake_bin))
    monkeypatch.delenv("AMICA17_SHA_EXPECTED", raising=False)
    monkeypatch.setattr(rf.fio, "write_fdt", spy_write_fdt)
    monkeypatch.setattr(rf.fio, "write_param", spy_write_param)
    monkeypatch.setattr(rf.subprocess, "run", lambda *a, **k: _FakeCP())
    monkeypatch.setattr(rf.fio, "read_fortran_results", lambda *a, **k: {"W": np.eye(4), "LL_clean": [-1.2, -1.1]})
    monkeypatch.setattr(
        sys,
        "argv",
        ["run_fortran.py", "--input", str(npz), "--output", str(out), "--config", json.dumps({"max_iter": 2, "n_mix": 3, "seed": 2})],
    )
    rf.main()
    doc = json.loads(out.read_text(encoding="utf-8"))

    # D1 / R1-07: float64 .fdt + dble_data 1
    assert captured["fdt_bytes"] == X.size * 8
    assert "dble_data 1" in captured["param_text"]
    assert doc["effective_config"]["dble_data"] == 1
    # R1-06: writestep=-1
    assert captured["param_kw"]["writestep"] == -1
    assert "writestep -1" in captured["param_text"]
    assert doc["effective_config"]["writestep"] == -1
    # R1-10 / Decision 7: minlrate=0.0, min_grad_norm=0.0 when AMICA_DISABLE_EARLYSTOP=1
    assert doc["earlystop_disabled"] is True
    assert float(captured["param_kw"]["minlrate"]) == 0.0
    assert float(captured["param_kw"]["min_grad_norm"]) == 0.0
    assert doc["effective_config"]["minlrate"] == 0.0
    assert doc["effective_config"]["min_grad_norm"] == 0.0
    # R1-21: all RESULT_KEYS present including nvml_post_init_gb & cgroup_peak_gb
    for key in common.RESULT_KEYS:
        assert key in doc, f"run_fortran missing RESULT_KEY {key!r}"
    assert "cgroup_peak_gb" in doc
    assert "fortran_build_flags" in doc
    assert "gnu_time_max_rss_gb" in doc
    assert doc["input_sha256"] and len(doc["input_sha256"]) == 64
    assert doc["seed_used"] == 2


def test_r1_21_fortran_macos_getrusage_divisor(monkeypatch, tmp_path):
    """On macOS (darwin), getrusage(RUSAGE_CHILDREN).ru_maxrss is in BYTES, not KiB."""
    rf = _load_mod("_prb_rf_mac", RUNNERS / "run_fortran.py")
    X = np.random.default_rng(1).standard_normal((3, 5000))
    npz = tmp_path / "in.npz"
    np.savez(npz, X=X)
    out = tmp_path / "out.json"
    fake_bin = tmp_path / "amica17"
    fake_bin.write_bytes(b"fake-bin")

    class _FakeCP:
        returncode = 0
        stdout = ""
        stderr = ""

    class _FakeRU:
        ru_maxrss = 2 * 1024**3  # 2.0 GiB in bytes on darwin

    monkeypatch.setenv("AMICA_THREADS", "1")
    monkeypatch.setenv("AMICA17_BIN", str(fake_bin))
    monkeypatch.setenv("GNU_TIME_BIN", str(tmp_path / "nonexistent_time"))
    monkeypatch.delenv("AMICA17_SHA_EXPECTED", raising=False)
    monkeypatch.setattr(rf.sys, "platform", "darwin")
    monkeypatch.setattr(rf.resource, "getrusage", lambda _who: _FakeRU())
    monkeypatch.setattr(rf.subprocess, "run", lambda *a, **k: _FakeCP())
    monkeypatch.setattr(rf.fio, "read_fortran_results", lambda *a, **k: {"W": np.eye(3), "LL_clean": [-1.0]})
    monkeypatch.setattr(
        sys,
        "argv",
        ["run_fortran.py", "--input", str(npz), "--output", str(out), "--config", json.dumps({"max_iter": 1, "n_mix": 3})],
    )
    rf.main()
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert abs(doc["peak_rss_gb"] - 2.0) < 1e-6


# ---------------------------------------------------------------------------
# R1-03, R1-08, R1-10, R1-17, R1-20, R1-22: Submit scripts & sweep scripts
# ---------------------------------------------------------------------------


def test_r1_03_cross_recording_scripts_deleted():
    assert not (CC_BENCH / "submit_cross_recording_cpu.sh").exists()
    assert not (CC_BENCH / "submit_cross_recording_gpu.sh").exists()


def test_r1_08_iter_curve_gpu_has_no_dead_subprocess_warmup():
    text = (CC_BENCH / "submit_iter_curve_gpu.sh").read_text(encoding="utf-8")
    assert "warmup_iter" not in text, "R1-08: dead subprocess warm-up must be removed"
    assert not re.search(r"--max-iter\s+10\b", text), "R1-08: dead --max-iter 10 warm-up must be removed"


def test_r1_10_fixed_iter_submit_scripts_disable_earlystop_and_bind_cores():
    cpu_scripts = [
        CC_BENCH / "submit_iter_curve_cpu.sh",
        CC_BENCH / "submit_iter_curve_extra_cpu.sh",
        CC_BENCH / "submit_mem_recheck.sh",
        CC_BENCH / "submit_interference_check_cpu.sh",
        SWEEP / "submit_chunk_sweep_cpu.sh",
    ]
    gpu_scripts = [
        CC_BENCH / "submit_iter_curve_gpu.sh",
        CC_BENCH / "submit_iter_curve_extra_gpu.sh",
        CC_BENCH / "submit_interference_check_gpu.sh",
        SWEEP / "submit_chunk_sweep_gpu.sh",
    ]
    for path in cpu_scripts + gpu_scripts:
        text = path.read_text(encoding="utf-8")
        assert "AMICA_DISABLE_EARLYSTOP" in text, f"{path.name} must export AMICA_DISABLE_EARLYSTOP"
    for path in cpu_scripts:
        text = path.read_text(encoding="utf-8")
        assert "--exclusive" in text and "--nodes=1" in text, f"{path.name} must run as whole-node packed batch on fir"
        assert "--exclude=fc30620" in text, f"{path.name} must exclude fc30620"
        assert ("packed_node_runner.py" in text or "interference_check.py" in text), f"{path.name} must use CCD-pinned packed runner"
    for path in gpu_scripts:
        text = path.read_text(encoding="utf-8")
        assert "#SBATCH --account=aip-kjerbi" in text, f"{path.name} must target TamIA aip-kjerbi"
        assert "#SBATCH --partition=gpubase_bynode_b1" in text, f"{path.name} must target TamIA gpubase_bynode_b1"
        assert "#SBATCH --gpus-per-node=h100:4" in text, f"{path.name} must request whole-node 4x H100"
        assert "#SBATCH --cpus-per-task=48" in text, f"{path.name} must request 48 CPUs (12 per GPU)"
        assert "XLA_PYTHON_CLIENT_PREALLOCATE=false" in text, f"{path.name} must disable JAX preallocation"
        assert "tamia_env.sh" in text, f"{path.name} must source tamia_env.sh (SLURM_TMPDIR caches)"


def test_r1_04_r1_17_chunk_sweep_packed_fir_cpu_and_tamia_gpu_all_impls():
    cpu_sh = (SWEEP / "submit_chunk_sweep_cpu.sh").read_text(encoding="utf-8")
    fort_sh = (SWEEP / "submit_chunk_sweep_cpu_fortran.sh").read_text(encoding="utf-8")
    gpu_sh = (SWEEP / "submit_chunk_sweep_gpu.sh").read_text(encoding="utf-8")
    assert "#SBATCH --nodes=1" in cpu_sh and "#SBATCH --exclusive" in cpu_sh
    assert "#SBATCH --array=1-25" in cpu_sh, "Preprint CPU block sweep runs all 25 ds004505 subjects"
    assert 'AMICA_THREADS="${AMICA_THREADS:-64}"' in cpu_sh, "Preprint CPU sweep uses 64 cores/run (3 runs/node)"
    assert "--max-iter\", \"250\"" in cpu_sh and "--n-components\", \"64\"" in cpu_sh
    assert "pamica" in cpu_sh and "pyamica" in cpu_sh and "scott_huberty" in cpu_sh and "packed_node_runner.py" in cpu_sh

    assert "#SBATCH --nodes=1" in fort_sh and "#SBATCH --exclusive" in fort_sh and "#SBATCH --array=0-1" in fort_sh
    assert "export AMICA_THREADS=1" in fort_sh and "--threads 1" in fort_sh and "--ccd-stride 1" in fort_sh
    assert "--fortran-threads\", \"1\"" in fort_sh and "packed_node_runner.py" in fort_sh

    assert "#SBATCH --account=aip-kjerbi" in gpu_sh and "#SBATCH --partition=gpubase_bynode_b1" in gpu_sh
    assert "#SBATCH --gpus-per-node=h100:4" in gpu_sh and "#SBATCH --cpus-per-task=48" in gpu_sh
    assert "#SBATCH --array=1-25" in gpu_sh, "Preprint GPU block sweep runs all 25 ds004505 subjects (1 subj/node under 3h cap)"
    assert "AMICA_NVML_CROSSCHECK=1" in gpu_sh and "XLA_PYTHON_CLIENT_PREALLOCATE=false" in gpu_sh
    assert "--max-iter\", \"3000\"" in gpu_sh and "--n-components\", \"64\"" in gpu_sh
    assert "pamica" in gpu_sh and "pyamica" in gpu_sh and "scott_huberty" in gpu_sh and "packed_node_runner.py" in gpu_sh


def test_r1_04_aggregate_chunk_sweep_rejects_mixed_hardware():
    agg = _load_mod("_prb_agg_sweep", SWEEP / "aggregate_chunk_sweep.py")
    assert hasattr(agg, "verify_provenance_homogeneity"), "R1-04: aggregate_chunk_sweep must check hardware homogeneity"
    rows_mixed = [
        {"device": "cpu", "impl": "jamica", "cpu_model": "AMD EPYC 9655", "threads_requested": 8},
        {"device": "cpu", "impl": "pamica", "cpu_model": "AMD EPYC 7532", "threads_requested": 64},
    ]
    with pytest.raises(ValueError, match="hardware|CPU|thread|cluster"):
        agg.verify_provenance_homogeneity(rows_mixed)
    rows_clean = [
        {"device": "cpu", "impl": "jamica", "cpu_model": "AMD EPYC 9655", "threads_requested": 8},
        {"device": "cpu", "impl": "pamica", "cpu_model": "AMD EPYC 9655", "threads_requested": 8},
    ]
    agg.verify_provenance_homogeneity(rows_clean)


def test_r1_20_strict_verify_and_no_personal_hamza97_paths():
    scripts = [
        CC_BENCH / "submit_iter_curve_cpu.sh",
        CC_BENCH / "submit_iter_curve_gpu.sh",
        CC_BENCH / "submit_iter_curve_extra_cpu.sh",
        CC_BENCH / "submit_iter_curve_extra_gpu.sh",
        CC_BENCH / "submit_mem_gpu.sh",
        CC_BENCH / "submit_mem_recheck.sh",
        SWEEP / "submit_chunk_sweep_cpu.sh",
        SWEEP / "submit_chunk_sweep_gpu.sh",
        SWEEP / "build_sweep_venv.sh",
        COMPARATOR / "implementation_perf.py",
    ]
    for path in scripts:
        text = path.read_text(encoding="utf-8")
        assert "/scratch/hamza97" not in text, f"R1-20: hardcoded /scratch/hamza97 in {path.name}"
    for path in (
        CC_BENCH / "submit_iter_curve_cpu.sh",
        CC_BENCH / "submit_iter_curve_gpu.sh",
        CC_BENCH / "submit_iter_curve_extra_cpu.sh",
        CC_BENCH / "submit_iter_curve_extra_gpu.sh",
        SWEEP / "submit_chunk_sweep_cpu.sh",
        SWEEP / "submit_chunk_sweep_gpu.sh",
    ):
        text = path.read_text(encoding="utf-8")
        assert "--strict" in text, f"R1-20: {path.name} must pass --strict to check_env.py verify"


def test_r1_22_submit_mem_recheck_and_mem_gpu_fixes():
    recheck = (CC_BENCH / "submit_mem_recheck.sh").read_text(encoding="utf-8")
    assert "COMPETITORS_VENV" not in recheck, "R1-22: submit_mem_recheck.sh must not fail on absent COMPETITORS_VENV"
    assert "PAMICA_VENV" not in recheck, "R1-22: submit_mem_recheck.sh must not fail on absent PAMICA_VENV"

    assert not (CC_BENCH / "submit_mem_compare.sh").exists()
    mem_gpu = (CC_BENCH / "submit_mem_gpu.sh").read_text(encoding="utf-8")
    assert 'COMPETITORS_VENV:-' in mem_gpu
    assert '"$REPO_ROOT/.venv_competitors/bin/python" -c' not in mem_gpu


def test_r1_22_chunk_sweep_atomic_cache_keyed_with_metadata(tmp_path, monkeypatch):
    csc = _load_mod("_prb_csc", SWEEP / "chunk_sweep_cell.py", extra_sys_paths=(REPO, COMPARATOR))
    assert hasattr(csc, "load_or_build_cached_input"), "R1-22: chunk_sweep_cell must provide atomic cache helper"

    calls = []

    def fake_preproc(**kw):
        calls.append(dict(kw))
        return np.ones((kw["n_components"], 100), dtype=np.float64), {
            "dataset": kw["dataset"],
            "n_components": kw["n_components"],
            "sfreq": kw["resample_sfreq"],
            "input_level": kw["input_level"],
        }

    inputs_dir = tmp_path / "inputs"
    p1, meta1, n1 = csc.load_or_build_cached_input(
        inputs_dir=inputs_dir,
        dataset="ds004505",
        subject=1,
        n_components=16,
        resample_sfreq=250.0,
        input_level="bids",
        seed=0,
        preprocess_fn=fake_preproc,
    )
    assert len(calls) == 1 and n1 == 100 and p1.exists()
    # Second call with identical params reuses cache without recomputing
    p2, meta2, n2 = csc.load_or_build_cached_input(
        inputs_dir=inputs_dir,
        dataset="ds004505",
        subject=1,
        n_components=16,
        resample_sfreq=250.0,
        input_level="bids",
        seed=0,
        preprocess_fn=fake_preproc,
    )
    assert len(calls) == 1 and p2 == p1
    # Different n_components gets a distinct cache key and does NOT silently reuse wrong shape
    p3, meta3, n3 = csc.load_or_build_cached_input(
        inputs_dir=inputs_dir,
        dataset="ds004505",
        subject=1,
        n_components=32,
        resample_sfreq=250.0,
        input_level="bids",
        seed=0,
        preprocess_fn=fake_preproc,
    )
    assert len(calls) == 2 and p3 != p1


# ---------------------------------------------------------------------------
# R1-05 & Decisions 2, 6, 8, 10: run_pamica block_size, keep_best=False, config
# ---------------------------------------------------------------------------


def test_r1_05_decision10_run_pamica_reads_cfg_block_size_and_keep_best(monkeypatch, tmp_path):
    rp = _load_mod("_prb_rp", RUNNERS / "run_pamica.py")
    common = _load_mod("_prb_common_rp", RUNNERS / "_common.py")

    X = np.random.default_rng(0).standard_normal((4, 200))
    npz = tmp_path / "in.npz"
    np.savez(npz, X=X)

    fit_calls: list[dict] = []

    fake_torch = types.ModuleType("torch")
    fake_torch.__version__ = "2.13.0"
    fake_torch.float64 = "float64"
    fake_torch.version = types.SimpleNamespace(cuda=None)
    fake_torch.cuda = types.SimpleNamespace(
        is_available=lambda: False,
        synchronize=lambda: None,
        reset_peak_memory_stats=lambda: None,
    )
    fake_torch.set_num_threads = lambda n: None
    fake_torch.set_num_interop_threads = lambda n: None
    fake_torch.get_float32_matmul_precision = lambda: "highest"

    fake_pamica = types.ModuleType("pamica")

    class _FakePamica:
        def __init__(self, **kw):
            self.init_kw = kw

        def fit(self, data, **kw):
            fit_calls.append(dict(kw))
            self.ll_history_ = [-1.5, -1.2]
            self.final_ll_ = -1.2
            self.stop_reason_ = "max_iter"
            self.converged_ = True
            self.block_size = kw.get("block_size", 8192)
            return self

        def get_unmixing_matrix(self, model_idx=0):
            return np.eye(4)

    fake_pamica.AMICA = _FakePamica
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "pamica", fake_pamica)
    monkeypatch.delenv("AMICA_PAMICA_BLOCK_SIZE", raising=False)
    monkeypatch.setenv("AMICA_DISABLE_EARLYSTOP", "1")
    monkeypatch.setenv("TORCH_DEVICE", "cpu")

    for bs in (512, 4096, 16384, 65536):
        out = tmp_path / f"out_{bs}.json"
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "run_pamica.py",
                "--input", str(npz),
                "--output", str(out),
                "--config", json.dumps({"max_iter": 2, "n_mix": 3, "block_size": bs, "seed": 1}),
            ],
        )
        rp.main()
        doc = json.loads(out.read_text(encoding="utf-8"))
        assert fit_calls[-1]["block_size"] == bs, f"R1-05: run_pamica ignored cfg['block_size']={bs}"
        assert fit_calls[-1]["keep_best"] is False, "Decision 10: fixed-iter run must pass keep_best=False"
        assert doc["block_size"] == bs
        assert doc["effective_config"]["block_size"] == bs
        assert doc["effective_config"]["keep_best"] is False
        assert doc["torch_version"] == "2.13.0"
        assert doc["python_version"]
        for key in common.RESULT_KEYS:
            assert key in doc, f"run_pamica missing RESULT_KEY {key!r}"


# ---------------------------------------------------------------------------
# R1-09 / Decision 5 & pyamica 192-thread override telemetry
# ---------------------------------------------------------------------------


def test_r1_09_decision5_run_pyamica_h2d_inside_timer_and_thread_override_telemetry(monkeypatch, tmp_path):
    rpy = _load_mod("_prb_rpy", RUNNERS / "run_pyamica.py")
    common = _load_mod("_prb_common_rpy", RUNNERS / "_common.py")

    X = np.random.default_rng(0).standard_normal((4, 200))
    npz = tmp_path / "in.npz"
    np.savez(npz, X=X)
    out = tmp_path / "out.json"

    events: list[str] = []

    class _FakeTensor:
        def __init__(self, arr):
            self._arr = np.asarray(arr)

        def to(self, dev):
            events.append(f"to:{dev}")
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self._arr

    fake_torch = types.ModuleType("torch")
    fake_torch.__version__ = "2.12.0"
    fake_torch.float64 = "float64"
    fake_torch.version = types.SimpleNamespace(cuda="12.9")
    fake_torch.from_numpy = lambda arr: _FakeTensor(arr)
    fake_torch.cuda = types.SimpleNamespace(
        is_available=lambda: True,
        synchronize=lambda: events.append("cuda_sync"),
        reset_peak_memory_stats=lambda: None,
        max_memory_allocated=lambda: 1024**3,
        max_memory_reserved=lambda: 2 * 1024**3,
    )
    fake_torch.backends = types.SimpleNamespace(
        cuda=types.SimpleNamespace(matmul=types.SimpleNamespace(allow_tf32=False)),
        cudnn=types.SimpleNamespace(allow_tf32=False),
    )
    fake_torch.get_float32_matmul_precision = lambda: "highest"
    fake_torch.set_num_threads = lambda n: None
    fake_torch.set_num_interop_threads = lambda n: None
    fake_torch.get_num_threads = lambda: 4

    fake_pyamica = types.ModuleType("pyamica")

    class _FakePyAMICA:
        def __init__(self, **kw):
            self.chunk_t = kw.get("chunk_t")
            self.init_kw = kw

        def fit(self, Xt):
            events.append("fit")
            self.W_ = [_FakeTensor(np.eye(4))]
            self.LL_ = _FakeTensor(np.array([-1.2, -1.0]))
            return self

    fake_pyamica.AMICA = _FakePyAMICA

    def fake_perf_counter():
        events.append("perf_counter")
        return float(len(events)) * 0.1

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "pyamica", fake_pyamica)
    monkeypatch.setattr(rpy.time, "perf_counter", fake_perf_counter)
    monkeypatch.setenv("TORCH_DEVICE", "cuda")
    monkeypatch.setenv("AMICA_THREADS", "4")
    monkeypatch.setenv("AMICA_DISABLE_EARLYSTOP", "1")
    monkeypatch.delenv("AMICA_PYAMICA_CHUNK", raising=False)
    monkeypatch.setattr(
        sys,
        "argv",
        ["run_pyamica.py", "--input", str(npz), "--output", str(out), "--config", json.dumps({"max_iter": 2, "n_mix": 3})],
    )
    rpy.main()
    doc = json.loads(out.read_text(encoding="utf-8"))

    # H2D `.to(cuda)` MUST occur AFTER first perf_counter (t0) and BEFORE fit()
    i_t0 = events.index("perf_counter")
    i_to = events.index("to:cuda")
    i_fit = events.index("fit")
    assert i_t0 < i_to < i_fit, f"Decision 5/R1-09: expected t0 < to:cuda < fit, got {events}"
    assert doc["torch_version"] == "2.12.0"
    assert doc["float32_matmul_precision"] == "highest"
    assert "block_size" in doc
    for key in common.RESULT_KEYS:
        assert key in doc, f"run_pyamica missing RESULT_KEY {key!r}"

    # CPU run must surface pyamica/_core.py:916 thread-override caveat telemetry
    out_cpu = tmp_path / "out_cpu.json"
    monkeypatch.setenv("TORCH_DEVICE", "cpu")
    monkeypatch.setenv("AMICA_THREADS", "4")
    monkeypatch.setattr(
        sys,
        "argv",
        ["run_pyamica.py", "--input", str(npz), "--output", str(out_cpu), "--config", json.dumps({"max_iter": 2, "n_mix": 3})],
    )
    rpy.main()
    doc_cpu = json.loads(out_cpu.read_text(encoding="utf-8"))
    assert "thread_override_caveat" in doc_cpu
    assert "pyamica/_core.py:916" in str(doc_cpu["thread_override_caveat"])


# ---------------------------------------------------------------------------
# R1-09 (CPU JAX sync), R1-10 (use_grad_norm), R1-24 (peak_vram_reserved_gb)
# ---------------------------------------------------------------------------


def test_r1_09_r1_10_r1_24_run_amica_python_cpu_sync_and_reserved_vram(monkeypatch, tmp_path):
    rap = _load_mod("_prb_rap", RUNNERS / "run_amica_python.py", extra_sys_paths=(REPO,))
    common = _load_mod("_prb_common_rap", RUNNERS / "_common.py")

    X = np.random.default_rng(0).standard_normal((4, 200))
    npz = tmp_path / "in.npz"
    np.savez(npz, X=X)

    blocked = []

    class _FakeDev:
        platform = "gpu"

        def memory_stats(self):
            return {
                "peak_bytes_in_use": 2 * 1024**3,
                "peak_pool_bytes": 4 * 1024**3,
            }

    fake_jax = types.ModuleType("jax")
    fake_jax.block_until_ready = lambda x: blocked.append("blocked") or x
    fake_jax.devices = lambda: [_FakeDev()]
    fake_jax.config = types.SimpleNamespace(jax_default_matmul_precision="default", jax_enable_x64=True)

    captured_cfgs: list[dict] = []

    fake_jamica = types.ModuleType("jamica")

    class _FakeCfg:
        def __init__(self, **kw):
            captured_cfgs.append(dict(kw))
            self.__dict__.update(kw)

    class _FakeAmica:
        def __init__(self, config, random_state=0):
            self.config = config
            self.random_state = random_state

        def fit(self, arr):
            return types.SimpleNamespace(
                unmixing_matrix_white_=np.eye(4),
                log_likelihood=np.array([-1.0, -0.9]),
                n_iter=2,
            )

    fake_jamica.AmicaConfig = _FakeCfg
    fake_jamica.Amica = _FakeAmica

    monkeypatch.setitem(sys.modules, "jax", fake_jax)
    monkeypatch.setitem(sys.modules, "jamica", fake_jamica)
    monkeypatch.setenv("JAMICA_NO_JAX", "0")
    monkeypatch.setenv("AMICA_DISABLE_EARLYSTOP", "1")
    monkeypatch.setattr(rap, "collect_jamica_provenance", lambda **kw: {
        "jamica_version": "0.3.0",
        "jamica_commit": "fa1fe4b",
        "requested_chunk_size": kw.get("requested_chunk_size"),
        "effective_chunk_size": 128,
    })

    # 1. CPU JAX must call jax.block_until_ready() and pass use_grad_norm=False + fix_init in agreement mode
    out_cpu = tmp_path / "out_cpu.json"
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setattr(rap, "configure_and_verify_backend", lambda req_b, req_d: ("cpu", "CpuDevice(0)"))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_amica_python.py",
            "--input", str(npz),
            "--output", str(out_cpu),
            "--config", json.dumps({"max_iter": 2, "n_mix": 3, "shared_init": True}),
        ],
    )
    rap.main()
    doc_cpu = json.loads(out_cpu.read_text(encoding="utf-8"))
    assert len(blocked) == 1, "R1-09: CPU JAX must call jax.block_until_ready() before elapsed"
    assert captured_cfgs[-1].get("use_grad_norm") is False, "R1-10: jamica must disable use_grad_norm when earlystop off"
    assert captured_cfgs[-1].get("fix_init") is True, "Decision 3: shared_init must enable fix_init=True"
    assert doc_cpu["block_size"] == 128
    for key in common.RESULT_KEYS:
        assert key in doc_cpu, f"run_amica_python missing RESULT_KEY {key!r}"

    # 2. GPU JAX must populate peak_vram_reserved_gb from vram_stats['peak_pool_bytes'] (R1-24)
    out_gpu = tmp_path / "out_gpu.json"
    monkeypatch.setenv("JAX_PLATFORMS", "cuda")
    monkeypatch.setattr(rap, "configure_and_verify_backend", lambda req_b, req_d: ("gpu", "CudaDevice(0)"))
    monkeypatch.setattr(
        sys,
        "argv",
        ["run_amica_python.py", "--input", str(npz), "--output", str(out_gpu), "--config", json.dumps({"max_iter": 2, "n_mix": 3})],
    )
    rap.main()
    doc_gpu = json.loads(out_gpu.read_text(encoding="utf-8"))
    assert doc_gpu["peak_vram_gb"] == pytest.approx(2.0)
    assert doc_gpu["peak_vram_reserved_gb"] == pytest.approx(4.0), "R1-24: peak_vram_reserved_gb must read peak_pool_bytes"


def test_r1_21_r1_10_run_neuromechanist_schema_and_earlystop(monkeypatch, tmp_path):
    rn = _load_mod("_prb_rn", RUNNERS / "run_neuromechanist.py")
    common = _load_mod("_prb_common_rn", RUNNERS / "_common.py")

    X = np.random.default_rng(0).standard_normal((3, 100))
    npz = tmp_path / "in.npz"
    np.savez(npz, X=X)
    out = tmp_path / "out.json"

    captured_kw: dict = {}
    fake_pkg = types.ModuleType("pyAMICA")

    class _FakeNeuro:
        def __init__(self, **kw):
            captured_kw.update(kw)
            self.block_size = kw.get("block_size", 128)
            self.n_comp = kw["num_comps"]

        def fit(self, data):
            self.W = np.eye(self.n_comp)[:, :, None]
            self.ll = np.array([-1.0, -0.8])

    fake_pkg.AMICA = _FakeNeuro
    monkeypatch.setitem(sys.modules, "pyAMICA", fake_pkg)
    monkeypatch.setenv("AMICA_DISABLE_EARLYSTOP", "1")
    monkeypatch.setenv("AMICA_THREADS", "2")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_neuromechanist.py",
            "--input", str(npz),
            "--output", str(out),
            "--config", json.dumps({"max_iter": 5, "n_mix": 3, "shared_init": True}),
        ],
    )
    rn.main()
    doc = json.loads(out.read_text(encoding="utf-8"))
    for key in common.RESULT_KEYS:
        assert key in doc, f"R1-21: run_neuromechanist missing RESULT_KEY {key!r}"
    assert doc["nvml_peak_vram_gb"] is None
    assert doc["nvml_post_init_gb"] is None
    assert captured_kw.get("max_decs", 0) > 5, "R1-10: neuromechanist must neutralize max_decs early stop"
    assert captured_kw.get("fix_init") is True, "Decision 3: shared_init must enable fix_init=True"
    assert doc["block_size"] == 128


# ---------------------------------------------------------------------------
# R1-13: Shared similarity & metric helpers in benchmark/comparator/metrics.py
# ---------------------------------------------------------------------------


def test_r1_13_shared_metrics_similarity_ols_delta_ll_speedup():
    m = _load_mod("_prb_metrics", COMPARATOR / "metrics.py")
    rng = np.random.default_rng(123)
    W = rng.standard_normal((8, 8)) + 2.5  # non-zero row means so Pearson != cosine

    # Exact permutation and sign invariance for both Pearson and cosine
    perm = np.array([3, 0, 7, 1, 5, 2, 6, 4])
    signs = np.array([1, -1, 1, -1, -1, 1, -1, 1])[:, None]
    W_perm = W[perm] * signs

    res_p = m.matched_row_similarity(W, W_perm, metric="pearson")
    assert res_p["mean"] == pytest.approx(1.0, abs=1e-12)
    assert res_p["min"] == pytest.approx(1.0, abs=1e-12)
    assert m.matched_mean_corr(W, W_perm) == pytest.approx(1.0, abs=1e-12)
    assert m.matched_min_corr(W, W_perm) == pytest.approx(1.0, abs=1e-12)

    # Pearson |r| vs uncentered cosine MUST differ systematically on non-zero-mean perturbed rows
    W_noisy = W + 0.5 * rng.standard_normal((8, 8))
    r_pearson = m.matched_row_similarity(W, W_noisy, metric="pearson")["mean"]
    r_cosine = m.matched_row_similarity(W, W_noisy, metric="cosine")["mean"]
    assert abs(r_cosine - r_pearson) > 0.05

    # OLS slope / intercept / SE / 95% CI
    iters = [100, 400, 700, 1000, 100, 400, 700, 1000]
    times = [2.0 + 0.05 * x + (0.01 if i < 4 else -0.01) for i, x in enumerate(iters)]
    ols = m.ols_iter_cost(iters, times)
    assert ols["s_per_iter"] == pytest.approx(0.05, abs=1e-6)
    assert ols["ms_per_iter"] == pytest.approx(50.0, abs=1e-3)
    assert ols["intercept_s"] == pytest.approx(2.0, abs=1e-4)
    assert ols["df"] == 6
    assert ols["slope_se_s"] > 0.0
    assert ols["ms_per_iter_ci95_low"] < ols["ms_per_iter"] < ols["ms_per_iter_ci95_high"]

    # delta_ll & speedup_ratio
    assert m.delta_ll(-1.25, -1.10) == pytest.approx(0.15)
    assert m.speedup_ratio(100.0, 25.0) == pytest.approx(4.0)


def test_r1_13_decision9_build_mem_table_columns(tmp_path, monkeypatch):
    bmt = _load_mod("_prb_bmt", COMPARATOR / "build_mem_table.py")
    assert "nvml_peak_vram_gb" in bmt.COLUMNS, "Decision 9: build_mem_table must include NVML peak alongside allocator peak"
    assert "block_size" in bmt.COLUMNS, "Decision 6: build_mem_table must include block_size"


# ---------------------------------------------------------------------------
# R1-14: ddof=1, interleaved execution, analyse_seeds Holm/bootstrap/seed_respected
# ---------------------------------------------------------------------------


def test_r1_14_implementation_perf_ddof1_and_interleaved_order():
    ip = _load_mod("_prb_ip", COMPARATOR / "implementation_perf.py", extra_sys_paths=(REPO,))
    # n=1 -> std must be None (not 0.0)
    agg1 = ip._aggregate_per_impl([{"fit_time_s": 10.0, "peak_rss_gb": 2.0, "ll_final": -1.0, "n_iter": 50}])
    assert agg1["fit_time_s_std"] is None, "R1-14: n=1 sample SD must be None, not ddof=0 0.0"
    # n=2 -> sample SD (ddof=1)
    agg2 = ip._aggregate_per_impl([
        {"fit_time_s": 10.0, "peak_rss_gb": 2.0, "ll_final": -1.0, "n_iter": 50},
        {"fit_time_s": 12.0, "peak_rss_gb": 3.0, "ll_final": -1.0, "n_iter": 50},
    ])
    assert agg2["fit_time_s_std"] == pytest.approx(np.std([10.0, 12.0], ddof=1))
    assert "fit_time_s_median" in agg2

    # Interleaved schedule generator
    schedule = ip._build_execution_schedule(["implA", "implB"], [0, 1, 2], order="interleaved")
    assert schedule == [
        ("implA", 0), ("implB", 0),
        ("implA", 1), ("implB", 1),
        ("implA", 2), ("implB", 2),
    ]


def test_r1_14_analyse_seeds_paired_wilcoxon_holm_and_seed_respected(tmp_path):
    ans = _load_mod("_prb_ans", LOCAL_BENCH / "analyse_seeds.py")
    assert hasattr(ans, "analyse_directory"), "R1-14: analyse_seeds.py must expose analyse_directory()"

    for seed, (ta, tb, tc) in enumerate([
        (10.0, 14.0, 20.0),
        (10.2, 14.5, 20.1),
        (9.8, 13.9, 19.9),
        (10.1, 14.2, 20.0),
        (10.3, 14.8, 20.2),
        (9.9, 14.1, 20.0),
    ]):
        for impl, t, sr in [
            ("amica_python_jax_chunked", ta, True),
            ("pamica_torch", tb, True),
            ("pyamica_torch", tc, False),
        ]:
            (tmp_path / f"{impl}_mne_sample_seed{seed}_result.json").write_text(
                json.dumps({
                    "implementation": impl,
                    "fit_time_s": t,
                    "peak_rss_gb": 2.0,
                    "requested_seed": seed,
                    "seed_respected": sr,
                }),
                encoding="utf-8",
            )
    rep = ans.analyse_directory(tmp_path)
    assert "pyamica_torch" in rep["seed_not_respected"]
    assert rep["comparisons"], "expected pairwise comparisons with bootstrap CI & Holm p"
    comp0 = rep["comparisons"][0]
    assert "bootstrap_ci95_ratio" in comp0
    assert "holm_p" in comp0


# ---------------------------------------------------------------------------
# R1-23 & R1-26: aggregate_pilot multi-seed parity, local_bench, dead code
# ---------------------------------------------------------------------------


def test_r1_23_aggregate_pilot_multi_seed_parity_does_not_overwrite(tmp_path, monkeypatch):
    ap_mod = _load_mod("_prb_agg_pilot", COMPARATOR / "aggregate_pilot.py")
    sd = tmp_path / "ds004505_sub-01"
    sd.mkdir()
    for seed in (0, 1):
        W_ref = np.eye(4) if seed == 0 else np.roll(np.eye(4), 1, axis=0)
        for impl, W in [("amica_python_jax", W_ref), ("pamica_torch", W_ref)]:
            (sd / f"{impl}_sub-01_seed{seed}_result.json").write_text(
                json.dumps({
                    "implementation": impl,
                    "n_components": 4,
                    "n_samples": 100,
                    "max_iter": 10,
                    "n_iter": 10,
                    "fit_time_s": 1.0,
                    "peak_rss_gb": 1.0,
                    "baseline_rss_gb": 0.5,
                    "delta_rss_gb": 0.5,
                    "peak_vram_gb": None,
                    "nvml_peak_vram_gb": None,
                    "ll_final": -1.0,
                    "device": "cpu",
                    "dtype": "float64",
                    "requested_seed": seed,
                    "block_size": 128,
                    "W": W.tolist(),
                }),
                encoding="utf-8",
            )
    monkeypatch.setattr(sys, "argv", ["aggregate_pilot.py", "--root", str(tmp_path), "--impls", "all"])
    ap_mod.main()
    parity_csv = (tmp_path / "comparator_pilot_parity.csv").read_text(encoding="utf-8").splitlines()
    # Header + 2 rows (one per seed: seed 0 and seed 1), NOT overwritten to 1 row
    assert len(parity_csv) == 3, f"R1-23: expected 2 per-seed parity rows + header, got {parity_csv}"
    tidy_csv = (tmp_path / "comparator_pilot.csv").read_text(encoding="utf-8")
    assert "block_size" in tidy_csv.splitlines()[0]


def test_r1_23_local_bench_portable_and_no_stale_comments():
    env_sh = (LOCAL_BENCH / "env.sh").read_text(encoding="utf-8")
    readme = (LOCAL_BENCH / "README.md").read_text(encoding="utf-8")
    ip_txt = (COMPARATOR / "implementation_perf.py").read_text(encoding="utf-8")
    mem_gpu = (CC_BENCH / "submit_mem_gpu.sh").read_text(encoding="utf-8")

    assert "C:/amica-venvs" not in env_sh and "E:/mne_data" not in env_sh, "R1-23: env.sh must be portable"
    assert "amica-python" in readme and "pip install pyamica pamica jamica" not in readme
    assert "PYTORCH_NO_CUDA_MEMORY_CACHING=1" not in ip_txt
    assert "caching disabled" not in mem_gpu.lower()


def test_r1_26_dead_code_removed_in_comparator():
    ip_txt = (COMPARATOR / "implementation_perf.py").read_text(encoding="utf-8")
    assert "def preprocess_ds004505_subject" not in ip_txt

    py_txt = (RUNNERS / "run_pyamica.py").read_text(encoding="utf-8")
    assert py_txt.count("_use_nvml =") == 1, "R1-26: duplicate _use_nvml assignment in run_pyamica.py"

    sc_txt = (RUNNERS / "run_scott_huberty.py").read_text(encoding="utf-8")
    assert sc_txt.count("_use_nvml =") == 1, "R1-26: duplicate _use_nvml assignment in run_scott_huberty.py"

    assert not (COMPARATOR / "results").exists(), "Stored comparator results must not exist in repo"


def test_r1_21_smoke_pamica_uses_temporary_directory():
    sp_txt = (COMPARATOR / "smoke_pamica.py").read_text(encoding="utf-8")
    assert "TemporaryDirectory" in sp_txt and "mkdtemp(" not in sp_txt


def test_r1_19_r1_21_decision3_run_scott_huberty_schema_and_shared_init(monkeypatch, tmp_path):
    rsh = _load_mod("_prb_rsh", RUNNERS / "run_scott_huberty.py")
    common = _load_mod("_prb_common_rsh", RUNNERS / "_common.py")

    X = np.random.default_rng(0).standard_normal((4, 200))
    npz = tmp_path / "in.npz"
    np.savez(npz, X=X)
    out = tmp_path / "out.json"

    captured_init: dict = {}

    fake_torch = types.ModuleType("torch")
    fake_torch.__version__ = "2.12.0"
    fake_torch.float64 = "float64"
    fake_torch.version = types.SimpleNamespace(cuda=None)
    fake_torch.cuda = types.SimpleNamespace(
        is_available=lambda: False,
        synchronize=lambda: None,
        reset_peak_memory_stats=lambda: None,
    )
    fake_torch.get_float32_matmul_precision = lambda: "highest"
    fake_torch.set_num_threads = lambda n: None
    fake_torch.set_num_interop_threads = lambda n: None

    fake_amica = types.ModuleType("amica")

    class _FakeScottAMICA:
        def __init__(
            self,
            n_components=None,
            n_mixtures=3,
            device="cpu",
            n_models=1,
            mean_center=False,
            whiten=None,
            max_iter=100,
            lrate=0.1,
            do_newton=True,
            newt_start=50,
            random_state=0,
            verbose=0,
            batch_size=None,
            optimizer="em",
            w_init=None,
            tol=1e-7,
        ):
            captured_init["w_init"] = w_init
            captured_init["tol"] = tol
            captured_init["batch_size"] = batch_size
            self.n_components = n_components
            self.batch_size = batch_size

        def fit(self, Xt):
            self.components_ = np.eye(self.n_components)
            self.ll_ = np.array([-1.5, -1.2])
            self.n_iter_ = 2
            return self

    fake_amica.AMICA = _FakeScottAMICA
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "amica", fake_amica)
    monkeypatch.setenv("TORCH_DEVICE", "cpu")
    monkeypatch.setenv("AMICA_DISABLE_EARLYSTOP", "1")
    monkeypatch.setenv("AMICA_THREADS", "4")
    monkeypatch.delenv("AMICA_SCOTT_BATCH", raising=False)
    monkeypatch.delenv("AMICA_SCOTT_OPTIMIZER", raising=False)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_scott_huberty.py",
            "--input", str(npz),
            "--output", str(out),
            "--config", json.dumps({"max_iter": 2, "n_mix": 3, "shared_init": True, "batch_size": 128}),
        ],
    )
    rsh.main()
    doc = json.loads(out.read_text(encoding="utf-8"))
    for key in common.RESULT_KEYS:
        assert key in doc, f"run_scott_huberty missing RESULT_KEY {key!r}"
    np.testing.assert_array_equal(captured_init["w_init"], np.eye(4))
    assert captured_init["tol"] == -1e30
    assert doc["block_size"] == 128
    assert doc["torch_version"] == "2.12.0"
    assert doc["shared_init_applied"] is True

    # Also verify default batch_size=None resolves via amica._batching.choose_batch_size(N=..., n_comps=..., n_mix=...)
    fake_batching = types.ModuleType("amica._batching")
    fake_batching.choose_batch_size = lambda *, N, n_comps, n_mix: min(N, 65536)
    monkeypatch.setitem(sys.modules, "amica._batching", fake_batching)
    out2 = tmp_path / "out_default_bs.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_scott_huberty.py",
            "--input", str(npz),
            "--output", str(out2),
            "--config", json.dumps({"max_iter": 2, "n_mix": 3}),
        ],
    )
    rsh.main()
    doc2 = json.loads(out2.read_text(encoding="utf-8"))
    assert doc2["block_size"] == 200
    assert doc2["effective_config"]["block_size"] == 200


# ---------------------------------------------------------------------------
# Whole-node packed CPU (fir 24-CCD / 48-half-CCD), TamIA GPU (4x H100),
# alone-vs-packed interference check, and pyamica OMP_THREAD_LIMIT forcing
# ---------------------------------------------------------------------------


def test_packed_node_cpu_and_gpu_pinning_maps_and_rotation(tmp_path):
    pnr = _load_mod("_prb_pnr", CC_BENCH / "packed_node_runner.py")

    # fir EPYC 9655 T=8: 24 full CCDs of 8 cores (8k..8k+7)
    cpu8 = pnr.build_cpu_pinning_map(threads_per_run=8)
    assert len(cpu8) == 24
    assert cpu8[0].cpu_range == "0-7" and cpu8[0].ccd == 0 and cpu8[0].numa_node == 0 and cpu8[0].socket == 0
    assert cpu8[3].cpu_range == "24-31" and cpu8[3].ccd == 3 and cpu8[3].numa_node == 1 and cpu8[3].socket == 0
    assert cpu8[23].cpu_range == "184-191" and cpu8[23].ccd == 23 and cpu8[23].numa_node == 7 and cpu8[23].socket == 1

    # fir EPYC 9655 T=4: 48 half-CCD slots of 4 cores (4k..4k+3)
    cpu4 = pnr.build_cpu_pinning_map(threads_per_run=4)
    assert len(cpu4) == 48
    assert cpu4[0].cpu_range == "0-3" and cpu4[0].ccd == 0 and cpu4[0].ccd_half == 0
    assert cpu4[1].cpu_range == "4-7" and cpu4[1].ccd == 0 and cpu4[1].ccd_half == 1
    assert cpu4[47].cpu_range == "188-191" and cpu4[47].ccd == 23 and cpu4[47].ccd_half == 1

    # TamIA 4x H100: 4 slots, 1 GPU + 12 CPUs each
    gpu4 = pnr.build_gpu_pinning_map(n_gpus=4, total_cores=48)
    assert len(gpu4) == 4
    assert [(s.gpu_id, s.cpu_range, s.socket) for s in gpu4] == [
        (0, "0-11", 0),
        (1, "12-23", 0),
        (2, "24-35", 1),
        (3, "36-47", 1),
    ]

    # Rotation across 3 rounds visits distinct CCDs & distinct GPUs
    cpu_slots_r = [pnr.rotated_slot_index(2, r, 24) for r in range(3)]
    assert len(set(cpu_slots_r)) == 3
    gpu_slots_r = [pnr.rotated_slot_index(1, r, 4) for r in range(3)]
    assert gpu_slots_r == [1, 2, 3]

    # Slot environment enforces SLURM_TMPDIR caches + XLA_PYTHON_CLIENT_PREALLOCATE=false on GPU
    g_env = pnr.build_slot_env(gpu4[2], {}, tmp_root=tmp_path)
    assert g_env["CUDA_VISIBLE_DEVICES"] == "2"
    assert g_env["XLA_PYTHON_CLIENT_PREALLOCATE"] == "false"
    assert str(tmp_path) in g_env["XDG_CACHE_HOME"]
    assert "JAX_COMPILATION_CACHE_DIR" not in g_env
    assert str(tmp_path) in g_env["TRITON_CACHE_DIR"]

    c_env = pnr.build_slot_env(cpu8[5], {}, tmp_root=tmp_path)
    assert str(tmp_path) in c_env["JAX_COMPILATION_CACHE_DIR"]
    assert c_env["AMICA_THREADS"] == "8"
    assert c_env["OMP_THREAD_LIMIT"] == "8"
    assert c_env["PJRT_NPROC"] == "8"

    # Dry-run wave scheduling packs cleanly with zero slot collisions
    tasks = [
        {"task_id": f"i{i}_r{r}", "impl": f"impl{i}", "impl_idx": i, "round_idx": r, "cmd": ["true"]}
        for r in range(3) for i in range(4)
    ]
    summary = pnr.run_packed_waves(tasks, gpu4, tmp_root=tmp_path, log_dir=tmp_path / "logs", fill_idle_slots=True, dry_run=True)
    assert summary["n_waves"] == 3 and summary["n_tasks"] == 12 and not summary["any_failed"]
    # Verify impl0 rotated across GPUs 0, 1, 2 across rounds 0, 1, 2
    impl0_gpus = [t["gpu_id"] for t in summary["tasks"] if t["impl"] == "impl0"]
    assert impl0_gpus == [0, 1, 2]


def test_interference_check_summary_stats_and_dry_run_plan():
    ic = _load_mod("_prb_ic", CC_BENCH / "interference_check.py", extra_sys_paths=(CC_BENCH, REPO))
    pairs = [
        {"alone_fit_s": 10.0, "packed_fit_s": 10.5},
        {"alone_fit_s": 10.2, "packed_fit_s": 10.8},
        {"alone_fit_s": 9.8,  "packed_fit_s": 10.2},
    ]
    res = ic.summarize_interference_pairs(pairs)
    assert res["n_pairs"] == 3
    assert res["alone_fit_s"]["median"] == pytest.approx(10.0)
    assert res["packed_fit_s"]["median"] == pytest.approx(10.5)
    assert res["delta_s"]["median"] == pytest.approx(0.5)
    assert res["pct_diff"]["median"] == pytest.approx(5.0)
    assert res["pct_diff"]["sd"] == pytest.approx(
        float(np.std([5.0, 100.0 * (10.8 / 10.2 - 1.0), 100.0 * (10.2 / 9.8 - 1.0)], ddof=1))
    )


def test_pyamica_omp_thread_limit_set_before_import():
    thr = _load_mod("_prb_thr_omp", RUNNERS / "_threads.py")
    assert "OMP_THREAD_LIMIT" in thr.BLAS_OMP_ENV_VARS
    env: dict[str, str] = {"AMICA_THREADS": "4"}
    n = thr.configure_cpu_threads(for_jax=False, env=env)
    assert n == 4
    assert env["OMP_THREAD_LIMIT"] == "4"
    assert env["OMP_NUM_THREADS"] == "4"
    assert env["FLEXIBLAS_NUM_THREADS"] == "4"

    py_txt = (RUNNERS / "run_pyamica.py").read_text(encoding="utf-8")
    assert py_txt.index("configure_cpu_threads") < py_txt.index("import torch")
    assert "omp_thread_limit" in py_txt and "omp_cap_enforced" in py_txt

    # Prevent AOCL-BLIS SIGABRT (bli_l3_decor_openmp.c:244) when AMICA_THREADS < SLURM_CPUS_PER_TASK:
    # 1) run_amica_python.py must NOT eagerly import amica_python.benchmark.provenance before configure_cpu_threads
    rap_txt = (RUNNERS / "run_amica_python.py").read_text(encoding="utf-8")
    assert rap_txt.index("configure_cpu_threads(") < rap_txt.index("from amica_python.benchmark.provenance import")


def test_run_subprocess_propagates_consistent_blas_omp_threads_when_t_lt_slurm_cpus(monkeypatch, tmp_path):
    """Regression: setting OMP_THREAD_LIMIT=4 while inheriting OMP_NUM_THREADS=8 causes libblis SIGABRT."""
    ip = _load_mod("_prb_ip_omp_sync", COMPARATOR / "implementation_perf.py", extra_sys_paths=(REPO,))
    captured_env: dict[str, str] = {}

    class _FakeCP:
        returncode = 0
        stdout = ""
        stderr = ""

    def _fake_run(cmd, env=None, **kw):
        captured_env.update(env or {})
        out_path = Path(cmd[cmd.index("--output") + 1])
        out_path.write_text(json.dumps({"fit_time_s": 1.0}), encoding="utf-8")
        return _FakeCP()

    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "8")
    monkeypatch.setenv("OMP_NUM_THREADS", "8")
    monkeypatch.setenv("BLIS_NUM_THREADS", "8")
    monkeypatch.setenv("AMICA_THREADS", "4")
    monkeypatch.setattr(ip.subprocess, "run", _fake_run)

    inp = tmp_path / "x.npz"
    inp.write_bytes(b"")
    out = tmp_path / "out.json"
    ip.run_subprocess(
        Path(sys.executable),
        RUNNERS / "run_amica_python.py",
        inp,
        out,
        {"max_iter": 1},
        measure_gnu_time=True,
    )
    for var in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "BLIS_NUM_THREADS", "FLEXIBLAS_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        assert captured_env.get(var) == "4", f"{var}={captured_env.get(var)!r}, expected '4' (must match OMP_THREAD_LIMIT)"


# ---------------------------------------------------------------------------
# Preprint alignment (Tasks 2, 3, 4): amica_python_numpy in CPU scripts,
# 64-core / 1-per-CCD packed layouts, pool scheduling, 65k iter sweeps,
# oversized block skipping, NVML CUDA_VISIBLE_DEVICES mapping, iter timing
# ---------------------------------------------------------------------------


def test_task2_amica_python_numpy_included_in_cpu_scripts_with_auto_block():
    for rel in (
        "submit_iter_curve_cpu.sh",
        "submit_iter_curve_extra_cpu.sh",
        "submit_mem_recheck.sh",
    ):
        txt = (CC_BENCH / rel).read_text(encoding="utf-8")
        assert '"amica_python_numpy"' in txt, f"{rel} must include amica_python_numpy"
        assert 'skip = ["amica_python_numpy"]' not in txt, f"{rel} must not hardcode-skip amica_python_numpy"

    # implementation_perf.py sets AMICA_CHUNK_SIZE=auto for amica_python_numpy
    ip_txt = (COMPARATOR / "implementation_perf.py").read_text(encoding="utf-8")
    assert '_amica_numpy_env["AMICA_CHUNK_SIZE"] = str(args.amica_chunk_size)' in ip_txt

    # run_amica_python.py defaults chunk_size to "auto" when JAMICA_NO_JAX=1 and unset
    rap_txt = (RUNNERS / "run_amica_python.py").read_text(encoding="utf-8")
    assert 'chunk_size = "auto" if no_jax else None' in rap_txt


def test_task3_packed_node_64core_1per_ccd_and_pool_schedule(tmp_path):
    pnr = _load_mod("_prb_pnr_t3", CC_BENCH / "packed_node_runner.py")

    # 64 cores/run on fir 192 cores -> 3 disjoint 8-CCD slots
    cpu64 = pnr.build_cpu_pinning_map(threads_per_run=64)
    assert len(cpu64) == 3
    assert [s.cpu_range for s in cpu64] == ["0-63", "64-127", "128-191"]
    assert [s.ccd for s in cpu64] == [0, 8, 16]
    assert pnr.default_rotation_stride(3) == 1

    # Single-threaded Fortran packed 1 core per CCD -> 24 slots with dedicated L3
    cpu1_ccd = pnr.build_cpu_pinning_map(threads_per_run=1, ccd_stride=1)
    assert len(cpu1_ccd) == 24
    assert cpu1_ccd[0].cpu_range == "0" and cpu1_ccd[0].ccd == 0 and cpu1_ccd[0].threads == 1
    assert cpu1_ccd[1].cpu_range == "8" and cpu1_ccd[1].ccd == 1
    assert cpu1_ccd[23].cpu_range == "184" and cpu1_ccd[23].ccd == 23

    # CPU slot env sets XLA_FLAGS intra_op_parallelism_threads
    env64 = pnr.build_slot_env(cpu64[1], {}, tmp_root=tmp_path)
    assert env64["AMICA_THREADS"] == "64"
    assert "intra_op_parallelism_threads=64" in env64["XLA_FLAGS"]

    # Pool scheduler dry-run distributes tasks across all 3 slots without failure
    tasks = [
        {"task_id": f"c{c}_i{i}", "impl": f"impl{i}", "impl_idx": i, "round_idx": c, "cmd": ["true"]}
        for c in range(4) for i in range(4)
    ]
    summ = pnr.run_packed_pool(tasks, cpu64, tmp_root=tmp_path, log_dir=tmp_path / "logs", fill_idle_slots=True, dry_run=True)
    assert summ["schedule"] == "pool" and summ["n_tasks"] == 16 and not summ["any_failed"]
    assert {t["slot_id"] for t in summ["tasks"]} == {0, 1, 2}


def test_task3_chunk_sweep_oversized_block_skip_and_65k_iter_sweep_scripts():
    csc = _load_mod("_prb_csc_t3", SWEEP / "chunk_sweep_cell.py", extra_sys_paths=(REPO, COMPARATOR))
    # Preprint rule: numeric blocks >= n_samples must be skipped for ALL implementations, while 'full' runs.
    for impl in ("jamica", "pamica", "pyamica", "scott_huberty", "fortran"):
        _, _, _, _, skip_big = csc._resolve_impl_spec(
            impl, device="cpu", chunk=1048576, n_samples=785328, threads=64, fortran_threads=1
        )
        assert skip_big is not None, f"{impl} must skip chunk=1048576 when n_samples=785328"
        _, _, _, _, skip_eq = csc._resolve_impl_spec(
            impl, device="cpu", chunk=785328, n_samples=785328, threads=64, fortran_threads=1
        )
        assert skip_eq is not None, f"{impl} must skip chunk == n_samples (only strictly longer recordings)"
        _, _, _, _, skip_ok = csc._resolve_impl_spec(
            impl, device="cpu", chunk=65536, n_samples=785328, threads=64, fortran_threads=1
        )
        assert skip_ok is None, f"{impl} should allow chunk=65536 on 785328-sample recording"
        _, _, _, env_full, skip_full = csc._resolve_impl_spec(
            impl, device="cpu", chunk="full", n_samples=785328, threads=64, fortran_threads=1
        )
        assert skip_full is None, f"{impl} must allow full batch"
        if impl == "fortran":
            assert env_full["AMICA_THREADS"] == "1"

    # Verify new 65,536-sample-block iteration sweep scripts exist and match preprint budgets
    cpu65 = (SWEEP / "submit_iter_sweep_65k_cpu.sh").read_text(encoding="utf-8")
    fort65 = (SWEEP / "submit_iter_sweep_65k_cpu_fortran.sh").read_text(encoding="utf-8")
    gpu65 = (SWEEP / "submit_iter_sweep_65k_gpu.sh").read_text(encoding="utf-8")
    assert "#SBATCH --array=0-8" in cpu65 and "500,250,100,50" in cpu65 and "65536" in cpu65
    assert 'AMICA_THREADS="${AMICA_THREADS:-64}"' in cpu65 and "--skip-existing" in cpu65
    assert "#SBATCH --nodes=1" in fort65 and "export AMICA_THREADS=1" in fort65 and "--ccd-stride 1" in fort65
    assert "#SBATCH --array=0-2" in gpu65 and "3000,2000,1000,500,250,100" in gpu65 and "65536" in gpu65
    assert "#SBATCH --account=aip-kjerbi" in gpu65 and "AMICA_NVML_CROSSCHECK=1" in gpu65

    # aggregate_chunk_sweep allows single-threaded Fortran (T=1) alongside matched 64-core parallel impls
    agg = _load_mod("_prb_agg_sweep_t3", SWEEP / "aggregate_chunk_sweep.py")
    agg.verify_provenance_homogeneity([
        {"device": "cpu", "impl": "jamica", "cpu_model": "AMD EPYC 9655", "threads_requested": 64},
        {"device": "cpu", "impl": "pamica", "cpu_model": "AMD EPYC 9655", "threads_requested": 64},
        {"device": "cpu", "impl": "fortran", "cpu_model": "AMD EPYC 9655", "threads_requested": 1},
    ])


def test_task4_iter_timing_breakdown_and_nvml_cuda_visible_devices(monkeypatch):
    common = _load_mod("_prb_common_t4", RUNNERS / "_common.py")

    # Native per-iteration times (jamica / pyamica): separate pre-first-iter compile from steady per-iter
    bd = common.compute_iter_timing_breakdown(
        fit_time_s=13.43,
        n_iter=5,
        iteration_times=[0.38, 0.06, 0.058, 0.062, 0.06],
        source="jamica_convergence_iteration_times",
    )
    assert bd["first_iter_s"] == pytest.approx(0.38)
    assert bd["steady_iter_s"] == pytest.approx(0.06)
    assert bd["steady_iter_mean_s"] == pytest.approx(0.06)
    assert bd["pre_first_iter_s"] == pytest.approx(13.43 - 0.62)
    assert bd["startup_overhead_s"] == pytest.approx(13.43 - 5 * 0.06)
    assert bd["iter_timing_source"] == "jamica_convergence_iteration_times"

    # Packages without per-iteration hooks mark ols_slope_required
    bd_none = common.compute_iter_timing_breakdown(fit_time_s=10.0, n_iter=50, iteration_times=None)
    assert bd_none["steady_iter_s"] is None and bd_none["pre_first_iter_s"] is None
    assert bd_none["iter_timing_source"] == "ols_slope_required"

    # run_pyamica enables native time_iters=True when supported
    py_txt = (RUNNERS / "run_pyamica.py").read_text(encoding="utf-8")
    assert '"time_iters"' in py_txt and "iter_times_" in py_txt and "compute_iter_timing_breakdown" in py_txt

    # NVML handle resolver respects CUDA_VISIBLE_DEVICES (integer index and UUID)
    seen: list[tuple[str, object]] = []

    class _FakeNVML:
        def nvmlDeviceGetHandleByIndex(self, idx):
            seen.append(("idx", idx))
            return f"dev-{idx}"

        def nvmlDeviceGetHandleByUUID(self, uuid):
            seen.append(("uuid", uuid))
            return f"dev-{uuid}"

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    assert common._resolve_nvml_device_handle(_FakeNVML(), 0) == "dev-2"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1,3")
    assert common._resolve_nvml_device_handle(_FakeNVML(), 1) == "dev-3"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-deadbeef-1234")
    assert common._resolve_nvml_device_handle(_FakeNVML(), 0) == "dev-GPU-deadbeef-1234"
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert common._resolve_nvml_device_handle(_FakeNVML(), 0) == "dev-0"


def test_terminate_procs_kills_gnu_time_wrapped_descendant_process_group(tmp_path):
    """Post-8592105 regression: terminating a /usr/bin/time-wrapped child must kill its descendant too."""
    pnr = _load_mod("_prb_pnr_killpg", CC_BENCH / "packed_node_runner.py")
    pid_file = tmp_path / "grandchild.pid"
    child_code = (
        f"import os, pathlib, time\n"
        f"pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid()))\n"
        f"time.sleep(60)\n"
    )
    time_bin = "/usr/bin/time"
    assert Path(time_bin).exists(), "/usr/bin/time required for wrapper descendant test"
    cmd = [time_bin, sys.executable, "-c", child_code]

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    try:
        # Wait up to 5s for the grandchild python process to write its own PID.
        deadline = time.monotonic() + 5.0
        while not pid_file.exists() or not pid_file.read_text().strip():
            assert time.monotonic() < deadline, "grandchild never wrote PID file"
            time.sleep(0.05)
        grandchild_pid = int(pid_file.read_text().strip())
        assert grandchild_pid != proc.pid, "expected /usr/bin/time to fork a distinct grandchild PID"
        # Confirm grandchild is alive before termination.
        os.kill(grandchild_pid, 0)

        # Terminate via _terminate_procs (process-group SIGTERM/SIGKILL + wait-until-ESRCH).
        pnr._terminate_procs([proc], term_timeout_s=2.0, kill_timeout_s=5.0)
        assert proc.poll() is not None, "direct /usr/bin/time parent was not reaped"

        # Assert NO descendant process survives.
        with pytest.raises(ProcessLookupError):
            os.kill(grandchild_pid, 0)
    finally:
        pnr._terminate_procs([proc], term_timeout_s=1.0, kill_timeout_s=3.0)


def test_interference_check_stray_runner_detection_and_multiload_plan(tmp_path):
    """Verify stray-runner guard before 'alone' rounds and 4-impl x 3-load peer selection."""
    pnr = _load_mod("_prb_pnr_ic", CC_BENCH / "packed_node_runner.py")
    ic = _load_mod("_prb_ic_ml", CC_BENCH / "interference_check.py", extra_sys_paths=(CC_BENCH, REPO))

    slots24 = pnr.build_cpu_pinning_map(threads_per_run=8)
    assert len(ic.select_peer_slots("alone", slots24[0], slots24)) == 0
    half_peers = ic.select_peer_slots("half_packed", slots24[0], slots24)
    assert len(half_peers) == 11  # 1 target + 11 peers = 12/24 CCDs busy
    assert all(s.slot_id != 0 for s in half_peers)
    full_peers = ic.select_peer_slots("full_packed", slots24[0], slots24)
    assert len(full_peers) == 23  # 1 target + 23 peers = 24/24 CCDs busy

    # Launch a dummy sleeper whose argv includes a runner token, verify detector catches it,
    # then verify cleanup via _terminate_procs leaves zero strays.
    fake_runner = tmp_path / "run_amica_python.py"
    fake_runner.write_text("import time; time.sleep(60)\n", encoding="utf-8")
    p = subprocess.Popen(
        [sys.executable, str(fake_runner)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    try:
        time.sleep(0.2)
        chk_dirty = ic.check_stray_runner_processes()
        assert not chk_dirty["clean"], f"expected stray detector to flag PID {p.pid}: {chk_dirty}"
        assert any(r["pid"] == p.pid for r in chk_dirty["stray_processes"])
    finally:
        pnr._terminate_procs([p], term_timeout_s=2.0, kill_timeout_s=5.0)

    chk_clean = ic.check_stray_runner_processes()
    assert not any(r["pid"] == p.pid for r in chk_clean["stray_processes"])

    # Verify dry-run plan for 4-impl x 3-load x n=3 rerun
    cp = subprocess.run(
        [
            sys.executable, str(CC_BENCH / "interference_check.py"),
            "--mode", "cpu",
            "--impls", "amica_python_jax_chunked,amica_python_numpy,pyamica_torch,fortran_amica17",
            "--loads", "alone,half_packed,full_packed",
            "--n-repeats", "3",
            "--threads", "8",
            "--out-dir", str(tmp_path / "out"),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    plan_doc = json.loads(cp.stdout)
    assert len(plan_doc["impls"]) == 4
    assert plan_doc["loads"] == ["alone", "half_packed", "full_packed"]
    assert len(plan_doc["plan"]) == 12
    # Default 24-CCD CPU rotation visits CCDs 0, 10, 20 (cores 0-7, 80-87, 160-167; spans Socket 0 & Socket 1).
    first_impl_plan = plan_doc["plan"][:3]
    assert [p["target_slot"] for p in first_impl_plan] == [0, 10, 20]
    assert [p["cpu_range"] for p in first_impl_plan] == ["0-7", "80-87", "160-167"]
    assert [p["socket"] for p in first_impl_plan] == [0, 0, 1]
    assert first_impl_plan[0]["peer_counts"] == {"alone": 0, "half_packed": 11, "full_packed": 23}

    # Verify submit_interference_check_cpu.sh fixes 'cores: 1', prints lscpu + numactl -H, and uses 0,10,20
    sh_txt = (CC_BENCH / "submit_interference_check_cpu.sh").read_text(encoding="utf-8")
    assert "#SBATCH --cpus-per-task=192" in sh_txt and "#SBATCH --ntasks=1" in sh_txt
    assert "lscpu" in sh_txt and "numactl -H" in sh_txt
    assert 'TARGET_SLOTS="${INTERF_TARGET_SLOTS:-0,10,20}"' in sh_txt


# ---------------------------------------------------------------------------
# Review A campaign changes (Items 1-8, 14-15)
# ---------------------------------------------------------------------------


def test_reviewA_item1_multimodel_cohort_tamia_packed():
    mm_sh = (REPO / "scripts" / "multimodel" / "paper_protocol" / "submit_multimodel_cohort.sh").read_text(encoding="utf-8")
    assert "OUT OF B1 CAMPAIGN" not in mm_sh.upper()
    assert "aip-kjerbi" in mm_sh and "gpubase_bynode_b1" in mm_sh
    assert "XLA_PYTHON_CLIENT_PREALLOCATE=false" in mm_sh
    assert "SLURM_TMPDIR" in mm_sh
    assert "packed_node_runner.py" in mm_sh
    assert "NSUB=42" in mm_sh and "NSUB=25" in mm_sh and "NSUB=29" in mm_sh
    assert "--skip-underpowered" in mm_sh


def test_reviewA_item2_fig2c_20seeds_tamia_and_data_seed_flag():
    f2_src = (REPO / "benchmark" / "mne_synthetic" / "run_figure2_topography.py").read_text(encoding="utf-8")
    assert "--data-seed" in f2_src
    assert "data_seed: int = DATA_SEED" in f2_src
    s20 = (REPO / "benchmark" / "mne_synthetic" / "submit_figure2_topography_20seeds.sh").read_text(encoding="utf-8")
    assert "#SBATCH --account=aip-kjerbi" in s20
    assert "#SBATCH --partition=gpubase_bynode_b1" in s20
    assert "XLA_PYTHON_CLIENT_PREALLOCATE=false" in s20
    assert "packed_node_runner.py" in s20
    assert "101" in s20 and "2020" in s20


def test_reviewA_item3_14_15_iter_curve_extra_and_daarem_removed():
    # Extra 1,000-iter cross-recording scripts on ds004504 sub-37 (15 PCs) and ds004621 sub-01 (64 PCs)
    ex_cpu = (CC_BENCH / "submit_iter_curve_extra_cpu.sh").read_text(encoding="utf-8")
    ex_gpu = (CC_BENCH / "submit_iter_curve_extra_gpu.sh").read_text(encoding="utf-8")
    for txt in (ex_cpu, ex_gpu):
        assert "ds004504" in txt and "sub-37" in txt and "15" in txt
        assert "ds004621" in txt and "sub-01" in txt and "64" in txt
        assert "100, 400, 700, 1000" in txt
        assert "0, 1, 2" in txt
        # DAAREM must be explicitly skipped (never scheduled as an active impl)
        assert '"scott_huberty_torch_daarem"' in txt
        assert 'skip = ["scott_huberty_torch_daarem"]' in txt or '"scott_huberty_torch_daarem"]' in txt
    assert '"amica_python_numpy"' in ex_cpu
    assert "#SBATCH --account=rrg-kjerbi_cpu" in ex_cpu and "--exclude=fc30620" in ex_cpu
    assert "#SBATCH --account=aip-kjerbi" in ex_gpu and "--nvml-crosscheck" in ex_gpu

    # Item 14: DAAREM must be explicitly skipped and NEVER in any active impl list
    for rel in (
        "submit_iter_curve_cpu.sh",
        "submit_iter_curve_gpu.sh",
        "submit_iter_curve_extra_cpu.sh",
        "submit_iter_curve_extra_gpu.sh",
        "submit_mem_gpu.sh",
    ):
        txt = (CC_BENCH / rel).read_text(encoding="utf-8")
        # Every line mentioning scott_huberty_torch_daarem must be a comment or a --skip / skip = line
        for ln in txt.splitlines():
            if "scott_huberty_torch_daarem" in ln:
                s = ln.lstrip()
                assert s.startswith("#") or "skip" in s.lower(), (
                    f"Item 14: active scott_huberty_torch_daarem in {rel}: {ln!r}"
                )
    ic_cpu = (CC_BENCH / "submit_iter_curve_cpu.sh").read_text(encoding="utf-8")
    ic_gpu = (CC_BENCH / "submit_iter_curve_gpu.sh").read_text(encoding="utf-8")
    assert 'SEEDS="${AMICA_SEEDS:-0,1,2}"' in ic_cpu and 'SEEDS="${AMICA_SEEDS:-0,1,2}"' in ic_gpu


def test_reviewA_item4_separate_cpu_layouts_interference_script(tmp_path):
    sh = (CC_BENCH / "submit_interference_check_cpu_layouts.sh").read_text(encoding="utf-8")
    assert "#SBATCH --array=0-1" in sh
    assert "#SBATCH --account=rrg-kjerbi_cpu" in sh and "--exclude=fc30620" in sh
    assert "--threads 64" in sh and '--target-slots "0,1,2"' in sh
    assert "--threads 1" in sh and "--ccd-stride 1" in sh and "fortran_amica17" in sh

    # Dry-run 64-core 3/node layout
    cp64 = subprocess.run(
        [
            sys.executable, str(CC_BENCH / "interference_check.py"),
            "--mode", "cpu", "--impls", "amica_python_jax_chunked",
            "--loads", "alone,full_packed", "--n-repeats", "3",
            "--threads", "64", "--target-slots", "0,1,2",
            "--out-dir", str(tmp_path / "out64"), "--dry-run",
        ],
        capture_output=True, text=True, check=True,
    )
    p64 = json.loads(cp64.stdout)
    assert p64["n_slots"] == 3
    assert [r["cpu_range"] for r in p64["plan"]] == ["0-63", "64-127", "128-191"]
    assert p64["plan"][0]["peer_counts"] == {"alone": 0, "full_packed": 2}

    # Dry-run single-threaded Fortran 24/node (1 core per CCD) layout
    cp1 = subprocess.run(
        [
            sys.executable, str(CC_BENCH / "interference_check.py"),
            "--mode", "cpu", "--impls", "fortran_amica17",
            "--loads", "alone,full_packed", "--n-repeats", "3",
            "--threads", "1", "--ccd-stride", "1", "--target-slots", "0,10,20",
            "--out-dir", str(tmp_path / "out1"), "--dry-run",
        ],
        capture_output=True, text=True, check=True,
    )
    p1 = json.loads(cp1.stdout)
    assert p1["n_slots"] == 24
    assert [r["cpu_range"] for r in p1["plan"]] == ["0", "80", "160"]
    assert p1["plan"][0]["peer_counts"] == {"alone": 0, "full_packed": 23}


def test_reviewA_items5_6_removed_scripts_deleted():
    for path in (
        CC_BENCH / "submit_seed_robustness.sh",
        CC_BENCH / "submit_scaling_gpu.sh",
        CC_BENCH / "submit_scaling_cpu.sh",
        CC_BENCH / "submit_cross_recording_cpu.sh",
        CC_BENCH / "submit_cross_recording_gpu.sh",
        REPO / "scripts" / "multimodel" / "paper_protocol" / "submit_multimodel_demo.sh",
    ):
        assert not path.exists(), f"{path.name} was cut from the campaign and must be deleted"


def test_reviewA_item7_audit_mem_pairs_metrics_and_submit_hook(tmp_path):
    amp = _load_mod("_prb_amp", COMPARATOR / "audit_mem_pairs.py", extra_sys_paths=(REPO, COMPARATOR))
    rng = np.random.default_rng(7)
    W_full = rng.standard_normal((6, 6))
    # Permute & sign-flip rows plus small perturbation
    perm = [2, 0, 5, 1, 4, 3]
    signs = np.array([1, -1, 1, -1, -1, 1])[:, None]
    W_chunk = W_full[perm] * signs + 1e-4 * rng.standard_normal((6, 6))

    sub_dir = tmp_path / "sub-01"
    sub_dir.mkdir()
    (sub_dir / "amica_python_jax_sub-01_seed0_result.json").write_text(json.dumps({
        "W": W_full.tolist(),
        "ll_history": [-2.0, -1.5, -1.25],
        "ll_final": -1.25,
        "block_size": 785328,
        "fit_time_s": 10.0,
        "peak_rss_gb": 4.0,
        "n_samples": 785328,
    }), encoding="utf-8")
    (sub_dir / "amica_python_jax_chunked_sub-01_seed0_result.json").write_text(json.dumps({
        "W": W_chunk.tolist(),
        "ll_history": [-2.0, -1.5, -1.25002],
        "ll_final": -1.25002,
        "block_size": 16384,
        "fit_time_s": 10.5,
        "peak_rss_gb": 1.2,
        "n_samples": 785328,
    }), encoding="utf-8")

    summary = amp.audit_mem_recheck_dir(tmp_path, seed=0)
    assert summary["n_pairs"] == 1
    row = summary["pairs"][0]
    assert row["subject"] == "sub-01"
    assert row["abs_final_ll_diff"] == pytest.approx(2e-5, abs=1e-10)
    assert row["rel_frobenius_w_diff"] < 1e-3
    assert row["worst_hungarian_row_abs_r"] > 0.9999
    assert row["rss_reduction_pct"] == pytest.approx(70.0)

    sh = (CC_BENCH / "submit_mem_recheck.sh").read_text(encoding="utf-8")
    assert "audit_mem_pairs.py" in sh


def test_reviewA_item8_run_one_subject_nvml_50ms_hook(monkeypatch):
    ros = _load_mod("_prb_ros", CC_BENCH / "run_one_subject.py", extra_sys_paths=(REPO, COMPARATOR, RUNNERS))

    fake_runner = types.ModuleType("amica_python.benchmark.runner")
    fake_runner._measure_peak_memory = lambda backend, device, fn, *a, **kw: {"peak_mem_gb": 1.23, "result": fn()}

    def _fake_run_benchmark(*args, **kwargs):
        mem = fake_runner._measure_peak_memory("jax", kwargs.get("device", "gpu"), lambda: "ok")
        return {
            "device": kwargs.get("device", "gpu"),
            "peak_mem_gb": mem["peak_mem_gb"],
            "runtime_s": 12.5,
            "n_iter": 3000,
            "max_iter": 3000,
        }

    fake_runner.run_benchmark = _fake_run_benchmark

    real_common = _load_mod("_prb_common_item8", RUNNERS / "_common.py")
    fake_common = types.ModuleType("_common")
    captured_interval = {}
    fake_common.nvml_used_gb = lambda enabled: 0.50 if enabled else None
    fake_common.start_nvml_sampler = lambda enabled, interval_s=0.05: (
        captured_interval.update({"interval_s": interval_s}) or ("handle" if enabled else None)
    )
    fake_common.stop_nvml_sampler = lambda handle: 3.75 if handle is not None else None
    fake_common.JamicaFitProbe = real_common.JamicaFitProbe
    fake_common.classify_jamica_stop_reason = real_common.classify_jamica_stop_reason

    monkeypatch.setattr(ros, "_runner", fake_runner)
    monkeypatch.setitem(sys.modules, "_common", fake_common)

    ros._install_nvml_50ms_hook()
    res = fake_runner.run_benchmark(device="gpu")
    assert captured_interval["interval_s"] == pytest.approx(0.05)
    assert res["nvml_peak_vram_gb"] == pytest.approx(3.75)
    assert res["nvml_post_init_gb"] == pytest.approx(0.50)
    assert res["nvml_interval_s"] == pytest.approx(0.05)
    assert res["stop_reason"] == "max_iter"
    assert res["stop_iter"] == 3000
    assert res["fit_time_s"] == pytest.approx(12.5)
    assert "estep_path" in res and "triton_estep_used" in res


# ---------------------------------------------------------------------------
# Mixed-precision (dtype="mixed") campaign addition (Items 1-9)
# ---------------------------------------------------------------------------


def test_mixed_precision_reaches_run_amica_python_and_distinct_filenames(monkeypatch, tmp_path):
    """Item 8: dtype='mixed' reaches AmicaConfig in run_amica_python.py AND produces distinct filenames."""
    rap = _load_mod("_prb_rap_mixed", RUNNERS / "run_amica_python.py")
    csc = _load_mod("_prb_csc_mixed", SWEEP / "chunk_sweep_cell.py", extra_sys_paths=(REPO, COMPARATOR))

    X = np.random.default_rng(1).standard_normal((4, 160))
    npz = tmp_path / "in.npz"
    np.savez(npz, X=X)

    captured_cfgs: list[dict] = []
    fake_jax = types.ModuleType("jax")
    fake_jax.config = types.SimpleNamespace(jax_enable_x64=True, jax_default_matmul_precision="highest")
    fake_jax.devices = lambda: [types.SimpleNamespace(platform="cpu")]
    fake_jax.block_until_ready = lambda x: x

    fake_jamica = types.ModuleType("jamica")

    class _FakeCfg:
        def __init__(self, **kw):
            captured_cfgs.append(dict(kw))
            self.__dict__.update(kw)

    class _FakeAmica:
        def __init__(self, config, random_state=0):
            self.config = config
            self.random_state = random_state

        def fit(self, arr):
            return types.SimpleNamespace(
                unmixing_matrix_white_=np.eye(4),
                log_likelihood=np.array([-1.2, -1.0]),
                n_iter=2,
                converged=False,
            )

    fake_jamica.AmicaConfig = _FakeCfg
    fake_jamica.Amica = _FakeAmica
    monkeypatch.setitem(sys.modules, "jax", fake_jax)
    monkeypatch.setitem(sys.modules, "jamica", fake_jamica)
    monkeypatch.setenv("JAMICA_NO_JAX", "0")
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("AMICA_DISABLE_EARLYSTOP", "1")
    monkeypatch.setattr(rap, "configure_and_verify_backend", lambda req_b, req_d: ("cpu", "CpuDevice(0)"))
    monkeypatch.setattr(rap, "collect_jamica_provenance", lambda **kw: {
        "jamica_version": "0.3.0",
        "jamica_commit": "0820572",
        "requested_chunk_size": kw.get("requested_chunk_size"),
        "effective_chunk_size": 160,
    })

    # 1) Direct cfg={"dtype": "mixed"} reaches AmicaConfig(dtype="mixed")
    out_mixed = tmp_path / "amica_python_jax_mixed_sub-01_seed0_result.json"
    out_f64 = tmp_path / "amica_python_jax_chunked_sub-01_seed0_result.json"
    monkeypatch.setenv("AMICA_CHUNK_SIZE", "auto")
    monkeypatch.delenv("AMICA_DTYPE", raising=False)
    monkeypatch.delenv("AMICA_IMPL_NAME", raising=False)
    monkeypatch.setattr(
        sys, "argv",
        ["run_amica_python.py", "--input", str(npz), "--output", str(out_mixed),
         "--config", json.dumps({"max_iter": 2, "n_mix": 3, "dtype": "mixed"})],
    )
    rap.main()
    doc_m = json.loads(out_mixed.read_text(encoding="utf-8"))
    assert captured_cfgs[-1]["dtype"] == "mixed"
    assert doc_m["dtype"] == "mixed"
    assert doc_m["implementation"] == "amica_python_jax_mixed_chunked"
    assert doc_m["stop_reason"] == "max_iter" and doc_m["stop_iter"] == 2
    assert "estep_path" in doc_m and "triton_estep_used" in doc_m

    # 2) Float64 run has distinct implementation key and dtype
    monkeypatch.setattr(
        sys, "argv",
        ["run_amica_python.py", "--input", str(npz), "--output", str(out_f64),
         "--config", json.dumps({"max_iter": 2, "n_mix": 3, "dtype": "float64"})],
    )
    rap.main()
    doc_f = json.loads(out_f64.read_text(encoding="utf-8"))
    assert captured_cfgs[-1]["dtype"] == "float64"
    assert doc_f["implementation"] == "amica_python_jax_chunked"
    assert doc_m["implementation"] != doc_f["implementation"]

    # 3) Sweep chunk_sweep_cell._resolve_impl_spec produces distinct filenames & AMICA_DTYPE=mixed
    for ch in (65536, "full"):
        k_f64, _, _, env_f64, _ = csc._resolve_impl_spec("jamica", device="gpu", chunk=ch, n_samples=785328, threads=64)
        k_mix, _, _, env_mix, _ = csc._resolve_impl_spec("jamica_mixed", device="gpu", chunk=ch, n_samples=785328, threads=64)
        assert k_mix != k_f64, f"mixed and float64 sweep keys must differ for chunk={ch}"
        assert env_mix.get("AMICA_DTYPE") == "mixed"
        assert env_f64.get("AMICA_DTYPE") is None

    # 4) v3 real-EEG output_filename strictly differs between float64 and mixed
    from amica_python.benchmark.runner import output_filename
    fn_f64 = output_filename("ds004505", 1, "jax", "gpu", schema_version="v3", seed=42, n_iter=3000, n_components=64, chunk_size="auto", dtype="float64")
    fn_mix = output_filename("ds004505", 1, "jax", "gpu", schema_version="v3", seed=42, n_iter=3000, n_components=64, chunk_size="auto", dtype="mixed")
    assert fn_mix != fn_f64 and "_mixed_" in fn_mix and "_f64_" in fn_f64


def test_mixed_precision_aggregate_chunk_sweep_keeps_jamica_and_jamica_mixed_separate(tmp_path):
    agg = _load_mod("_prb_agg_mixed", SWEEP / "aggregate_chunk_sweep.py")

    def _write_cell(cell: str, fname: str, dtype: str, fit_s: float):
        d = tmp_path / "gpu" / cell
        d.mkdir(parents=True, exist_ok=True)
        (d / fname).write_text(json.dumps({
            "fit_time_s": fit_s,
            "ll_final": -1.2,
            "n_iter": 3000,
            "max_iter": 3000,
            "n_samples": 785328,
            "nvml_peak_vram_gb": 2.0,
            "peak_vram_gb": 1.0,
            "dtype": dtype,
            "estep_path": "triton_pallas",
            "provenance": {"gpu_slice": "H100 80GB"},
        }), encoding="utf-8")

    _write_cell("c65536_i3000_r1", "amica_python_jax_chunked_sub-01_seed0_result.json", "float64", 40.0)
    _write_cell("c65536_i3000_r1", "amica_python_jax_mixed_chunked_sub-01_seed0_result.json", "mixed", 22.0)
    _write_cell("cfull_i3000_r1", "amica_python_jax_sub-01_seed0_result.json", "float64", 42.0)
    _write_cell("cfull_i3000_r1", "amica_python_jax_mixed_sub-01_seed0_result.json", "mixed", 24.0)

    rows = agg.load_cells(tmp_path)
    agg.verify_provenance_homogeneity(rows)
    impls_seen = {r["impl"] for r in rows}
    assert impls_seen == {"jamica", "jamica_mixed", "jamica_fullbatch", "jamica_mixed_fullbatch"}
    summ = agg.summarize(rows)
    assert len(summ) == 4


def test_mixed_precision_audit_mixed_vs_f64_realeeg_and_comparator(tmp_path):
    amf = _load_mod("_prb_amf", COMPARATOR / "audit_mixed_vs_f64.py", extra_sys_paths=(REPO, COMPARATOR))
    rng = np.random.default_rng(11)
    W_ref, _ = np.linalg.qr(rng.standard_normal((8, 8)))
    perm = [3, 0, 7, 1, 5, 2, 6, 4]
    scales = np.array([2.0, -0.5, 1.5, -3.0, 0.8, -1.2, 2.5, -0.7])[:, None]
    W_exact = W_ref[perm] * scales
    assert amf.amari_distance(W_ref, W_exact) == pytest.approx(0.0, abs=1e-12)

    W_mix = W_exact + 1e-3 * rng.standard_normal((8, 8))
    assert 0.0 < amf.amari_distance(W_ref, W_mix) < 0.05

    # 1) Comparator mode
    cdir = tmp_path / "comp" / "iter1000"
    cdir.mkdir(parents=True)
    (cdir / "amica_python_jax_chunked_sub-01_seed0_result.json").write_text(json.dumps({
        "W": W_ref.tolist(), "ll_final": -1.2500, "fit_time_s": 50.0, "n_iter": 1000, "max_iter": 1000, "device": "gpu",
    }), encoding="utf-8")
    (cdir / "amica_python_jax_mixed_sub-01_seed0_result.json").write_text(json.dumps({
        "W": W_mix.tolist(), "ll_final": -1.2503, "fit_time_s": 28.0, "n_iter": 1000, "max_iter": 1000, "device": "gpu",
        "stop_reason": "max_iter", "stop_iter": 1000, "nvml_peak_vram_gb": 1.8, "estep_path": "triton_pallas",
    }), encoding="utf-8")
    csum = amf.audit_comparator_dir(tmp_path / "comp")
    assert csum["n_pairs"] == 1
    assert csum["pairs"][0]["abs_norm_ll_diff"] == pytest.approx(3e-4, abs=1e-10)
    assert csum["pairs"][0]["amari_distance"] < 0.05
    assert csum["pairs"][0]["matched_corr_median"] > 0.999
    assert csum["pairs"][0]["matched_corr_worst"] > 0.999

    # 2) Real-EEG v3 mode
    f64_dir = tmp_path / "f64" / "ds004505"
    mix_dir = tmp_path / "realeeg_mixed" / "ds004505"
    f64_dir.mkdir(parents=True)
    mix_dir.mkdir(parents=True)
    (f64_dir / "benchmark_sub-01_hp1.0hz_s42_it3000_c64_chunkauto_f64_jax_gpu.json").write_text(json.dumps({
        "dataset": "ds004505", "subject": "sub-01",
        "amica": {"dtype": "float64", "runtime_s": 60.0, "n_iter": 3000, "unmixing_matrix_white": W_ref.tolist(),
                  "convergence": {"log_likelihood": [-2.0, -1.25]}},
    }), encoding="utf-8")
    (mix_dir / "benchmark_sub-01_hp1.0hz_s42_it3000_c64_chunkauto_mixed_jax_gpu.json").write_text(json.dumps({
        "dataset": "ds004505", "subject": "sub-01",
        "amica": {"dtype": "mixed", "runtime_s": 32.0, "n_iter": 2890, "stop_iter": 2890,
                  "stop_reason": "converged_minlrate", "nvml_peak_vram_gb": 2.1, "estep_path": "triton_pallas",
                  "triton_estep_used": True, "unmixing_matrix_white": W_mix.tolist(),
                  "convergence": {"log_likelihood": [-2.0, -1.2504]}},
    }), encoding="utf-8")
    rsum = amf.audit_realeeg_dirs(tmp_path / "f64", tmp_path / "realeeg_mixed")
    assert rsum["n_pairs"] == 1
    assert rsum["pairs"][0]["mixed_stop_reason"] == "converged_minlrate"
    assert rsum["pairs"][0]["mixed_stop_iter"] == 2890
    assert rsum["pairs"][0]["mixed_estep_path"] == "triton_pallas"
    assert rsum["pairs"][0]["abs_norm_ll_diff"] == pytest.approx(4e-4, abs=1e-10)


def test_mixed_precision_scripts_and_stop_reason_classifier():
    common = _load_mod("_prb_common_stop", RUNNERS / "_common.py")
    assert common.classify_jamica_stop_reason(n_iter=3000, max_iter=3000, converged=False) == "max_iter"
    assert common.classify_jamica_stop_reason(n_iter=2654, max_iter=3000, converged=True, ll_history=[-1.0, -1.0, -1.0]) == "converged_min_dll"
    assert common.classify_jamica_stop_reason(n_iter=2890, max_iter=3000, converged=True, solver_logs=["Iter 2880: LL = -1.2, lrate = 1.00e-08"]) == "converged_minlrate"
    assert common.classify_jamica_stop_reason(n_iter=50, max_iter=3000, converged=False) == "non_finite_stop"

    # Real-EEG mixed script: all 96 recordings, dipoles ON, TamIA packed, realeeg_mixed folder
    rm_sh = (CC_BENCH / "submit_jax_gpu_realeeg_mixed.sh").read_text(encoding="utf-8")
    assert "#SBATCH --account=aip-kjerbi" in rm_sh
    assert "#SBATCH --partition=gpubase_bynode_b1" in rm_sh
    assert "#SBATCH --array=0-2" in rm_sh
    assert "AMICA_COMPUTE_DIPOLES=1" in rm_sh
    assert '"--dtype", "mixed"' in rm_sh
    assert "realeeg_mixed" in rm_sh
    assert "ds004505" in rm_sh and "ds004504" in rm_sh and "ds004621" in rm_sh
    assert "XLA_PYTHON_CLIENT_PREALLOCATE=false" in rm_sh

    # All 4 sweep scripts include jamica_mixed
    for rel in (
        "submit_chunk_sweep_cpu.sh",
        "submit_chunk_sweep_gpu.sh",
        "submit_iter_sweep_65k_cpu.sh",
        "submit_iter_sweep_65k_gpu.sh",
    ):
        txt = (SWEEP / rel).read_text(encoding="utf-8")
        assert "jamica_mixed" in txt, f"{rel} must include jamica_mixed"

    # All 4 fixed-workload scripts include amica_python_jax_mixed + audit_mixed_vs_f64.py
    for rel in (
        "submit_iter_curve_cpu.sh",
        "submit_iter_curve_gpu.sh",
        "submit_iter_curve_extra_cpu.sh",
        "submit_iter_curve_extra_gpu.sh",
    ):
        txt = (CC_BENCH / rel).read_text(encoding="utf-8")
        assert '"amica_python_jax_mixed"' in txt and "--include-mixed" in txt, f"{rel} missing amica_python_jax_mixed"
        assert "audit_mixed_vs_f64.py" in txt, f"{rel} missing audit_mixed_vs_f64.py"


# ---------------------------------------------------------------------------
# Stage 2 follow-up: 8/node (1-per-NUMA) + CCD 0 last interference check,
# jamica NumPy CPU sweep Option (a) ONLY, and submit_scaling_cpu.sh removal
# ---------------------------------------------------------------------------


def test_numa8_interference_one_per_numa_and_ccd0_last(tmp_path):
    pnr = _load_mod("_prb_pnr_numa8", CC_BENCH / "packed_node_runner.py")
    ic = _load_mod("_prb_ic_numa8", CC_BENCH / "interference_check.py", extra_sys_paths=(CC_BENCH, REPO))

    slots24 = pnr.build_cpu_pinning_map(threads_per_run=8)
    for target_id in (10, 20, 0):
        tslot = slots24[target_id]
        peers = ic.select_peer_slots("numa_packed", tslot, slots24)
        assert len(peers) == 7, f"expected 7 peers (8/node = 1 per NUMA), got {len(peers)}"
        peer_numas = [p.numa_node for p in peers]
        assert len(set(peer_numas)) == 7, "every peer must occupy a distinct NUMA domain"
        assert tslot.numa_node not in peer_numas, "target's own NUMA domain must have zero peers"
        assert set(peer_numas) | {tslot.numa_node} == set(range(8))

    # Dry-run with CCD 0 LAST (10, 20, 0)
    cp = subprocess.run(
        [
            sys.executable, str(CC_BENCH / "interference_check.py"),
            "--mode", "cpu",
            "--impls", "amica_python_jax_chunked,amica_python_numpy,pyamica_torch,fortran_amica17",
            "--loads", "alone,numa_packed",
            "--n-repeats", "3",
            "--threads", "8",
            "--target-slots", "10,20,0",
            "--out-dir", str(tmp_path / "out_numa8"),
            "--dry-run",
        ],
        capture_output=True, text=True, check=True,
    )
    plan = json.loads(cp.stdout)
    first3 = plan["plan"][:3]
    assert [p["target_slot"] for p in first3] == [10, 20, 0], "CCD 0 must run LAST"
    assert [p["cpu_range"] for p in first3] == ["80-87", "160-167", "0-7"]
    assert first3[0]["peer_counts"] == {"alone": 0, "numa_packed": 7}

    sh = (CC_BENCH / "submit_interference_check_cpu_numa8.sh").read_text(encoding="utf-8")
    assert "#SBATCH --account=rrg-kjerbi_cpu" in sh and "--exclude=fc30620" in sh
    assert 'LOADS="${INTERF_LOADS:-alone,numa_packed}"' in sh
    assert 'TARGET_SLOTS="${INTERF_TARGET_SLOTS:-10,20,0}"' in sh
    assert "lscpu" in sh and "numactl -H" in sh


def test_numpy_cpu_sweep_option_a_only_and_scaling_cpu_removed(tmp_path):
    csc = _load_mod("_prb_csc_npa", SWEEP / "chunk_sweep_cell.py", extra_sys_paths=(REPO, COMPARATOR))
    agg = _load_mod("_prb_agg_npa", SWEEP / "aggregate_chunk_sweep.py")

    assert csc._parse_chunks("auto,65536") == ["auto", 65536]
    k_auto, _, _, env_auto, skip_auto = csc._resolve_impl_spec("jamica_numpy", device="cpu", chunk="auto", n_samples=785328, threads=64)
    assert k_auto == "amica_python_numpy" and env_auto["JAMICA_NO_JAX"] == "1" and env_auto["AMICA_CHUNK_SIZE"] == "auto" and skip_auto is None
    k_65, _, _, env_65, skip_65 = csc._resolve_impl_spec("jamica_numpy", device="cpu", chunk=65536, n_samples=785328, threads=64)
    assert k_65 == "amica_python_numpy" and env_65["AMICA_CHUNK_SIZE"] == "65536" and skip_65 is None

    # Aggregator parses cauto_i250_r1 + amica_python_numpy -> jamica_numpy
    d = tmp_path / "cpu" / "cauto_i250_r1"
    d.mkdir(parents=True)
    (d / "amica_python_numpy_sub-01_seed0_result.json").write_text(json.dumps({
        "fit_time_s": 300.0, "ll_final": -1.2, "n_iter": 250, "max_iter": 250, "n_samples": 785328,
        "peak_rss_gb": 1.1, "threads_requested": 64, "provenance": {"cpu_model": "AMD EPYC 9655"},
    }), encoding="utf-8")
    rows = agg.load_cells(tmp_path)
    assert len(rows) == 1 and rows[0]["impl"] == "jamica_numpy" and rows[0]["chunk"] == "auto"

    # Option (a) script ONLY (auto + 65536 iter sweep; NOT full 8-block Option b; includes jamica_numpy_mixed)
    sh = (SWEEP / "submit_numpy_sweep_optA_cpu.sh").read_text(encoding="utf-8")
    assert "#SBATCH --account=rrg-kjerbi_cpu" in sh and "--exclude=fc30620" in sh
    assert "#SBATCH --array=0-4" in sh and "#SBATCH --time=10:00:00" in sh and "--socket-isolated" in sh
    assert 'CHUNKS="auto"' in sh and 'CHUNKS="65536"' in sh and 'ITERS="500,250,100,50"' in sh
    assert "jamica_numpy_mixed" in sh
    assert "1048576" not in sh and "524288" not in sh

    # Item 6: submit_scaling_cpu.sh deleted from the cleaned repo
    assert not (CC_BENCH / "submit_scaling_cpu.sh").exists()


# ---------------------------------------------------------------------------
# Items 3, 4, 5, 6: jamica_numpy_mixed, 70% time-limit raises, Table S5 deletion,
# Picard/Infomax/FastICA in fixed-workload CPU runs, unified T=4 real-EEG CPU
# ---------------------------------------------------------------------------


def test_item3_jamica_numpy_mixed_sweep_aggregator_and_audit(tmp_path):
    csc = _load_mod("_prb_csc_npm", SWEEP / "chunk_sweep_cell.py", extra_sys_paths=(REPO, COMPARATOR))
    agg = _load_mod("_prb_agg_npm", SWEEP / "aggregate_chunk_sweep.py")
    amf = _load_mod("_prb_amf_npm", COMPARATOR / "audit_mixed_vs_f64.py", extra_sys_paths=(REPO, COMPARATOR))

    k_np, _, _, env_np, skip_np = csc._resolve_impl_spec("jamica_numpy", device="cpu", chunk="auto", n_samples=785328, threads=64)
    k_nm, _, _, env_nm, skip_nm = csc._resolve_impl_spec("jamica_numpy_mixed", device="cpu", chunk="auto", n_samples=785328, threads=64)
    assert k_np == "amica_python_numpy" and k_nm == "amica_python_numpy_mixed" and k_np != k_nm
    assert env_nm["JAMICA_NO_JAX"] == "1" and env_nm["AMICA_DTYPE"] == "mixed" and skip_nm is None and skip_np is None

    # Aggregator keeps jamica_numpy and jamica_numpy_mixed strictly separate
    d = tmp_path / "sweep" / "cpu" / "cauto_i250_r1"
    d.mkdir(parents=True)
    rng = np.random.default_rng(19)
    W_ref, _ = np.linalg.qr(rng.standard_normal((6, 6)))
    W_mix = W_ref + 1e-4 * rng.standard_normal((6, 6))
    (d / "amica_python_numpy_sub-01_seed0_result.json").write_text(json.dumps({
        "fit_time_s": 300.0, "ll_final": -1.2000, "n_iter": 250, "max_iter": 250, "n_samples": 785328,
        "peak_rss_gb": 1.1, "threads_requested": 64, "dtype": "float64", "W": W_ref.tolist(),
        "provenance": {"cpu_model": "AMD EPYC 9655"},
    }), encoding="utf-8")
    (d / "amica_python_numpy_mixed_sub-01_seed0_result.json").write_text(json.dumps({
        "fit_time_s": 220.0, "ll_final": -1.2002, "n_iter": 250, "max_iter": 250, "n_samples": 785328,
        "peak_rss_gb": 0.9, "threads_requested": 64, "dtype": "mixed", "W": W_mix.tolist(),
        "provenance": {"cpu_model": "AMD EPYC 9655"},
    }), encoding="utf-8")
    rows = agg.load_cells(tmp_path / "sweep")
    assert {r["impl"] for r in rows} == {"jamica_numpy", "jamica_numpy_mixed"}

    # audit_mixed_vs_f64 pairs NumPy mixed with NumPy float64 in BOTH comparator and realeeg modes
    csum = amf.audit_comparator_dir(d)
    assert csum["n_pairs"] == 1 and csum["pairs"][0]["backend"] == "numpy"
    assert csum["pairs"][0]["abs_norm_ll_diff"] == pytest.approx(2e-4, abs=1e-10)

    v3dir = tmp_path / "v3"
    v3dir.mkdir()
    (v3dir / "benchmark_sub-01_hp1.0hz_s42_it3000_c64_chunkauto_f64_numpy_cpu.json").write_text(json.dumps({
        "dataset": "ds004505", "subject": "sub-01",
        "amica": {"backend": "numpy", "device": "cpu", "dtype": "float64", "runtime_s": 500.0, "n_iter": 3000,
                  "unmixing_matrix_white": W_ref.tolist(), "convergence": {"log_likelihood": [-2.0, -1.20]}},
    }), encoding="utf-8")
    (v3dir / "benchmark_sub-01_hp1.0hz_s42_it3000_c64_chunkauto_mixed_numpy_cpu.json").write_text(json.dumps({
        "dataset": "ds004505", "subject": "sub-01",
        "amica": {"backend": "numpy", "device": "cpu", "dtype": "mixed", "runtime_s": 360.0, "n_iter": 3000,
                  "unmixing_matrix_white": W_mix.tolist(), "convergence": {"log_likelihood": [-2.0, -1.2003]}},
    }), encoding="utf-8")
    rsum = amf.audit_realeeg_dirs(v3dir, v3dir)
    assert rsum["n_pairs"] == 1 and rsum["pairs"][0]["backend"] == "numpy" and rsum["pairs"][0]["device"] == "cpu"


def test_items4_5_6_caps_table_s5_deleted_mne_ica_and_unified_realeeg_cpu(tmp_path, monkeypatch):
    # Item 4: raised time caps for 70% rule (Condition C 2/node socket-isolated CPU sweep -> 12h)
    assert "#SBATCH --time=12:00:00" in (SWEEP / "submit_chunk_sweep_cpu.sh").read_text(encoding="utf-8")
    assert "#SBATCH --time=14:00:00" in (CC_BENCH / "submit_numpy_cpu.sh").read_text(encoding="utf-8")

    # Item 5: Table S5 scripts deleted
    for rel in ("submit_cross_recording_cpu.sh", "submit_cross_recording_gpu.sh"):
        assert not (CC_BENCH / rel).exists()

    # Item 6(a): Picard, Infomax, FastICA + jamica_numpy_mixed in fixed-workload CPU scripts (layout T=8 frozen per Item 7)
    for rel in ("submit_iter_curve_cpu.sh", "submit_iter_curve_extra_cpu.sh"):
        txt = (CC_BENCH / rel).read_text(encoding="utf-8")
        assert '"amica_python_numpy_mixed"' in txt and "--include-numpy-mixed" in txt
        assert '"mne_picard"' in txt and '"mne_infomax"' in txt and '"mne_fastica"' in txt
        assert "--include-mne-ica" in txt
        assert 'AMICA_THREADS="${AMICA_THREADS:-8}"' in txt  # Item 7 layout freeze

    # Smoke-test run_mne_ica.py schema on tiny synthetic array
    rmi = _load_mod("_prb_rmi", RUNNERS / "run_mne_ica.py", extra_sys_paths=(REPO, RUNNERS))
    common = _load_mod("_prb_common_rmi", RUNNERS / "_common.py")
    rng = np.random.default_rng(3)
    X = rng.standard_normal((3, 300))
    npz = tmp_path / "x.npz"
    np.savez(npz, X=X)
    out = tmp_path / "mne_fastica_sub-01_seed0_result.json"
    monkeypatch.setenv("AMICA_THREADS", "2")
    monkeypatch.setenv("AMICA_MNE_METHOD", "fastica")
    monkeypatch.setattr(sys, "argv", [
        "run_mne_ica.py", "--input", str(npz), "--output", str(out),
        "--config", json.dumps({"seed": 0, "mne_method": "fastica", "mne_max_iter": 50}),
    ])
    rmi.main()
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert doc["implementation"] == "mne_fastica" and doc["fit_time_s"] >= 0.0
    for key in common.RESULT_KEYS:
        assert key in doc, f"run_mne_ica missing RESULT_KEY {key!r}"

    # Item 6(b): Unified interleaved real-EEG CPU script
    uni = (CC_BENCH / "submit_realeeg_cpu_unified.sh").read_text(encoding="utf-8")
    assert "#SBATCH --exclusive" in uni and "#SBATCH --exclude=fc30620" in uni
    assert "#SBATCH --array=0-1" in uni and 'AMICA_THREADS="${AMICA_THREADS:-4}"' in uni
    for tok in ("ds004505", "ds004504", "ds004621", "jamica_numpy_mixed", "jamica_jax_cpu", "picard", "infomax", "fastica"):
        assert tok in uni, f"submit_realeeg_cpu_unified.sh missing {tok}"


def test_numa8_iter_curve_fortran_alone_warmup_and_4c48_interference(tmp_path):
    """Items 1-4: 8/node NUMA-isolated iter curves, Fortran alone, untimed warm-up exclusion in all aggregators, and 4c48 interference."""
    pnr = _load_mod("_prb_pnr_numa8_items", CC_BENCH / "packed_node_runner.py")
    ic = _load_mod("_prb_ic_4c48", CC_BENCH / "interference_check.py", extra_sys_paths=(CC_BENCH, REPO))
    agg_sweep = _load_mod("_prb_agg_sweep_wu", SWEEP / "aggregate_chunk_sweep.py")
    agg_pilot = _load_mod("_prb_agg_pilot_wu", COMPARATOR / "aggregate_pilot.py", extra_sys_paths=(COMPARATOR,))
    amf = _load_mod("_prb_amf_wu", COMPARATOR / "audit_mixed_vs_f64.py", extra_sys_paths=(COMPARATOR,))
    amp = _load_mod("_prb_amp_wu", COMPARATOR / "audit_mem_pairs.py", extra_sys_paths=(COMPARATOR,))
    bmt = _load_mod("_prb_bmt_wu", COMPARATOR / "build_mem_table.py")

    # 1) packed_node_runner --threads 8 --ccd-stride 3 yields exact 8 NUMA-isolated slots (1 CCD per NUMA domain)
    numa8 = pnr.build_cpu_pinning_map(threads_per_run=8, ccd_stride=3)
    assert len(numa8) == 8
    assert [s.cpu_range for s in numa8] == [
        "0-7", "24-31", "48-55", "72-79", "96-103", "120-127", "144-151", "168-175"
    ]
    assert [s.numa_node for s in numa8] == list(range(8))
    assert pnr.default_rotation_stride(8) == 3

    # 2) submit_iter_curve_cpu.sh & submit_iter_curve_extra_cpu.sh use 8/node (--ccd-stride 3),
    #    run Fortran sequentially ALONE in Phase 2, and run untimed warm-up first.
    for rel, expected_time in (
        ("submit_iter_curve_cpu.sh", "#SBATCH --time=08:00:00"),
        ("submit_iter_curve_extra_cpu.sh", "#SBATCH --time=03:00:00"),
    ):
        txt = (CC_BENCH / rel).read_text(encoding="utf-8")
        assert expected_time in txt, f"{rel} missing {expected_time}"
        assert "--ccd-stride 3" in txt, f"{rel} must use 1-per-NUMA --ccd-stride 3"
        assert "--warmup-manifest" in txt, f"{rel} must run untimed warm-up manifest"
        assert "Phase 2: Fortran AMICA 1.7" in txt and "--physcpubind=0-7" in txt
        assert "AMICA_IS_WARMUP=1" in txt

    # 3) Every active timing script invokes untimed warm-up before timed fits
    for p in (
        CC_BENCH / "submit_iter_curve_gpu.sh",
        CC_BENCH / "submit_iter_curve_extra_gpu.sh",
        CC_BENCH / "submit_realeeg_cpu_unified.sh",
        CC_BENCH / "submit_jax_gpu.sh",
        CC_BENCH / "submit_jax_gpu_ds004504.sh",
        CC_BENCH / "submit_jax_gpu_ds004621.sh",
        CC_BENCH / "submit_jax_gpu_realeeg_mixed.sh",
        CC_BENCH / "submit_jax_cpu.sh",
        CC_BENCH / "submit_numpy_cpu.sh",
        SWEEP / "submit_chunk_sweep_cpu.sh",
        SWEEP / "submit_chunk_sweep_cpu_fortran.sh",
        SWEEP / "submit_chunk_sweep_gpu.sh",
        SWEEP / "submit_iter_sweep_65k_cpu.sh",
        SWEEP / "submit_iter_sweep_65k_cpu_fortran.sh",
        SWEEP / "submit_iter_sweep_65k_gpu.sh",
        SWEEP / "submit_numpy_sweep_optA_cpu.sh",
    ):
        txt = p.read_text(encoding="utf-8")
        assert "--warmup-manifest" in txt and "AMICA_IS_WARMUP" in txt, f"{p.name} missing untimed warm-up"

    # 4) Aggregators MUST strictly exclude warm-up files (both warmup/ dirs AND is_warmup=True JSONs!)
    W = np.eye(4)
    # 4a) aggregate_chunk_sweep.py
    sw_root = tmp_path / "sw"
    (sw_root / "cpu" / "warmup").mkdir(parents=True)
    (sw_root / "cpu" / "c65536_i250_r1").mkdir(parents=True)
    (sw_root / "cpu" / "warmup" / "amica_python_jax_chunked_sub-01_seed999_result.json").write_text(json.dumps({
        "fit_time_s": 999.0, "ll_final": -9.0, "n_iter": 5, "max_iter": 5, "n_samples": 1000,
        "peak_rss_gb": 1.0, "threads_requested": 64, "is_warmup": True, "provenance": {"cpu_model": "EPYC"},
    }), encoding="utf-8")
    (sw_root / "cpu" / "c65536_i250_r1" / "amica_python_jax_chunked_sub-01_seed999_result.json").write_text(json.dumps({
        "fit_time_s": 888.0, "ll_final": -9.0, "n_iter": 5, "max_iter": 5, "n_samples": 1000,
        "peak_rss_gb": 1.0, "threads_requested": 64, "is_warmup": True, "provenance": {"cpu_model": "EPYC"},
    }), encoding="utf-8")
    (sw_root / "cpu" / "c65536_i250_r1" / "amica_python_jax_chunked_sub-01_seed0_result.json").write_text(json.dumps({
        "fit_time_s": 42.0, "ll_final": -1.2, "n_iter": 250, "max_iter": 250, "n_samples": 1000,
        "peak_rss_gb": 1.0, "threads_requested": 64, "is_warmup": False, "provenance": {"cpu_model": "EPYC"},
    }), encoding="utf-8")
    sw_rows = agg_sweep.load_cells(sw_root)
    assert len(sw_rows) == 1 and sw_rows[0]["fit_time_s"] == pytest.approx(42.0)

    # 4b) aggregate_pilot.py + build_mem_table.py
    pil_root = tmp_path / "pilot"
    (pil_root / "warmup").mkdir(parents=True)
    (pil_root / "ds004505_sub-01").mkdir(parents=True)
    (pil_root / "warmup" / "amica_python_jax_sub-01_seed999_result.json").write_text(json.dumps({
        "implementation": "amica_python_jax", "fit_time_s": 999.0, "is_warmup": True,
    }), encoding="utf-8")
    (pil_root / "ds004505_sub-01" / "warmup_amica_python_jax_sub-01_seed999_result.json").write_text(json.dumps({
        "implementation": "amica_python_jax", "fit_time_s": 888.0, "is_warmup": True,
    }), encoding="utf-8")
    (pil_root / "ds004505_sub-01" / "amica_python_jax_sub-01_seed0_result.json").write_text(json.dumps({
        "implementation": "amica_python_jax", "fit_time_s": 50.0, "is_warmup": False, "peak_rss_gb": 1.5, "n_iter": 100,
    }), encoding="utf-8")
    assert len(agg_pilot.discover_subject_dirs(pil_root, None)) == 1
    assert len(agg_pilot.discover_impl_jsons(pil_root / "ds004505_sub-01")) == 1
    bmt_loaded = bmt.load(pil_root / "ds004505_sub-01")
    assert set(bmt_loaded.keys()) == {"amica_python_jax"} and bmt_loaded["amica_python_jax"]["fit_time_s"] == 50.0

    # 4c) audit_mixed_vs_f64.py (comparator & realeeg) + audit_mem_pairs.py ignore warm-ups
    mix_dir = tmp_path / "mix"
    (mix_dir / "warmup").mkdir(parents=True)
    (mix_dir / "iter100").mkdir(parents=True)
    for dsub, is_wu, ll_m in ((mix_dir / "warmup", True, -9.0), (mix_dir / "iter100", False, -1.201)):
        (dsub / "amica_python_jax_chunked_sub-01_seed0_result.json").write_text(json.dumps({
            "fit_time_s": 10.0, "ll_final": -1.2, "W": W.tolist(), "is_warmup": is_wu,
        }), encoding="utf-8")
        (dsub / "amica_python_jax_mixed_sub-01_seed0_result.json").write_text(json.dumps({
            "fit_time_s": 7.0, "ll_final": ll_m, "W": W.tolist(), "is_warmup": is_wu,
        }), encoding="utf-8")
    csum = amf.audit_comparator_dir(mix_dir)
    assert csum["n_pairs"] == 1 and csum["pairs"][0]["mixed_ll_final"] == pytest.approx(-1.201)

    mp_dir = tmp_path / "memp"
    (mp_dir / "sub-01").mkdir(parents=True)
    (mp_dir / "sub-02").mkdir(parents=True)
    (mp_dir / "sub-01" / "amica_python_jax_sub-01_seed0_result.json").write_text(json.dumps({
        "W": W.tolist(), "ll_history": [-2.0, -1.2], "is_warmup": True,
    }), encoding="utf-8")
    (mp_dir / "sub-01" / "amica_python_jax_chunked_sub-01_seed0_result.json").write_text(json.dumps({
        "W": W.tolist(), "ll_history": [-2.0, -1.2], "is_warmup": True,
    }), encoding="utf-8")
    (mp_dir / "sub-02" / "amica_python_jax_sub-02_seed0_result.json").write_text(json.dumps({
        "W": W.tolist(), "ll_history": [-2.0, -1.2], "is_warmup": False,
    }), encoding="utf-8")
    (mp_dir / "sub-02" / "amica_python_jax_chunked_sub-02_seed0_result.json").write_text(json.dumps({
        "W": W.tolist(), "ll_history": [-2.0, -1.2], "is_warmup": False,
    }), encoding="utf-8")
    mp_res = amp.audit_mem_recheck_dir(mp_dir)
    assert mp_res["n_pairs"] == 1 and mp_res["pairs"][0]["subject"] == "sub-02"

    # 5) Item 4: 4c48 interference check script & MNE ICA support + warm-up
    s48 = (CC_BENCH / "submit_interference_check_cpu_4c48.sh").read_text(encoding="utf-8")
    assert "#SBATCH --account=rrg-kjerbi_cpu" in s48 and "#SBATCH --exclude=fc30620" in s48
    assert "#SBATCH --time=02:00:00" in s48 and 'AMICA_THREADS="${AMICA_THREADS:-4}"' in s48
    assert "--warmup" in s48 and "20,40,0" in s48
    for tok in ("amica_python_jax_chunked", "amica_python_numpy", "mne_picard", "mne_infomax", "lscpu", "numactl -H"):
        assert tok in s48
    assert "run_mne_ica.py" in ic.RUNNER_PROCESS_TOKENS
    _, runner_p, env_p = ic._resolve_target_runner("mne_picard", "cpu", 4)
    assert runner_p.name == "run_mne_ica.py" and env_p["AMICA_MNE_METHOD"] == "picard"
    _, runner_i, env_i = ic._resolve_target_runner("mne_infomax", "cpu", 4)
    assert runner_i.name == "run_mne_ica.py" and env_i["AMICA_MNE_METHOD"] == "infomax"


def test_timing_valid_flags_in_runners_and_submit_scripts(tmp_path, monkeypatch):
    """Items 1-2: 48/node real-EEG CPU scripts record timing_valid=false; valid timing scripts record timing_valid=true."""
    # 1) 48/node real-EEG CPU scripts set AMICA_TIMING_VALID=0 + reason
    for rel in (
        "submit_realeeg_cpu_unified.sh",
        "submit_jax_cpu.sh",
        "submit_numpy_cpu.sh",
        "submit_picard_cpu.sh",
        "submit_infomax_cpu.sh",
        "submit_fastica_cpu.sh",
        "submit_comparators_ds004504.sh",
        "submit_comparators_ds004621.sh",
    ):
        txt = (CC_BENCH / rel).read_text(encoding="utf-8")
        assert "export AMICA_TIMING_VALID=0" in txt, f"{rel} must export AMICA_TIMING_VALID=0"
        assert 'AMICA_TIMING_INVALID_REASON="48 fits per node; 8645355"' in txt, f"{rel} missing invalid reason"
        if "amica_python.benchmark.comparators" in txt:
            assert "--runner-path" in txt, f"{rel} must pass --runner-path run_one_subject.py to comparators"

    # 2) Valid timing scripts explicitly export AMICA_TIMING_VALID=1
    for p in (
        CC_BENCH / "submit_iter_curve_cpu.sh",
        CC_BENCH / "submit_iter_curve_extra_cpu.sh",
        CC_BENCH / "submit_iter_curve_gpu.sh",
        CC_BENCH / "submit_iter_curve_extra_gpu.sh",
        CC_BENCH / "submit_jax_gpu_realeeg_mixed.sh",
        CC_BENCH / "submit_jax_gpu.sh",
        CC_BENCH / "submit_jax_gpu_ds004504.sh",
        CC_BENCH / "submit_jax_gpu_ds004621.sh",
        CC_BENCH / "submit_mem_gpu.sh",
        SWEEP / "submit_chunk_sweep_cpu.sh",
        SWEEP / "submit_chunk_sweep_cpu_fortran.sh",
        SWEEP / "submit_chunk_sweep_gpu.sh",
        SWEEP / "submit_iter_sweep_65k_cpu.sh",
        SWEEP / "submit_iter_sweep_65k_cpu_fortran.sh",
        SWEEP / "submit_iter_sweep_65k_gpu.sh",
        SWEEP / "submit_numpy_sweep_optA_cpu.sh",
    ):
        txt = p.read_text(encoding="utf-8")
        assert "export AMICA_TIMING_VALID=1" in txt, f"{p.name} must export AMICA_TIMING_VALID=1"

    # 3) _common.write_result stamps timing_valid and timing_invalid_reason from env
    common = _load_mod("_prb_common_tv", RUNNERS / "_common.py")
    monkeypatch.setenv("AMICA_TIMING_VALID", "0")
    monkeypatch.setenv("AMICA_TIMING_INVALID_REASON", "48 fits per node; 8645355")
    out_inv = tmp_path / "inv.json"
    common.write_result(str(out_inv), {"implementation": "amica_python_jax_chunked", "fit_time_s": 100.0, "peak_rss_gb": 1.0})
    d_inv = json.loads(out_inv.read_text(encoding="utf-8"))
    assert d_inv["timing_valid"] is False
    assert d_inv["timing_invalid_reason"] == "48 fits per node; 8645355"

    monkeypatch.setenv("AMICA_TIMING_VALID", "1")
    monkeypatch.delenv("AMICA_TIMING_INVALID_REASON", raising=False)
    out_val = tmp_path / "val.json"
    common.write_result(str(out_val), {"implementation": "amica_python_jax_chunked", "fit_time_s": 40.0, "peak_rss_gb": 1.0})
    d_val = json.loads(out_val.read_text(encoding="utf-8"))
    assert d_val["timing_valid"] is True
    assert d_val["timing_invalid_reason"] is None

    # 4) run_one_subject._resolve_timing_validity mirrors env flags
    ros = _load_mod("_prb_ros_tv", CC_BENCH / "run_one_subject.py", extra_sys_paths=(REPO, RUNNERS))
    monkeypatch.setenv("AMICA_TIMING_VALID", "0")
    monkeypatch.setenv("AMICA_TIMING_INVALID_REASON", "48 fits per node; 8645355")
    assert ros._resolve_timing_validity() == (False, "48 fits per node; 8645355")
    monkeypatch.setenv("AMICA_TIMING_VALID", "1")
    assert ros._resolve_timing_validity() == (True, None)


def test_timing_aggregators_drop_invalid_while_quality_aggregators_keep_them(tmp_path, monkeypatch):
    """Item 1: Timing aggregators drop timing_valid=false records; quality aggregators keep them."""
    agg_sweep = _load_mod("_prb_agg_sweep_tv", SWEEP / "aggregate_chunk_sweep.py")
    agg_pilot = _load_mod("_prb_agg_pilot_tv", COMPARATOR / "aggregate_pilot.py", extra_sys_paths=(COMPARATOR,))
    bmt = _load_mod("_prb_bmt_tv", COMPARATOR / "build_mem_table.py")
    amf = _load_mod("_prb_amf_tv", COMPARATOR / "audit_mixed_vs_f64.py", extra_sys_paths=(COMPARATOR,))
    agg_v3 = _load_mod("_prb_agg_v3_tv", CC_BENCH / "aggregate_to_csvs.py", extra_sys_paths=(REPO,))

    W_ref = np.eye(4)
    W_mix = np.eye(4) + 1e-4

    # 1) Sweep timing aggregator (aggregate_chunk_sweep.py) DROPS timing_valid=false
    sw_root = tmp_path / "sweep"
    cell = sw_root / "cpu" / "c65536_i250_r1"
    cell.mkdir(parents=True)
    (cell / "amica_python_jax_chunked_sub-01_seed0_result.json").write_text(json.dumps({
        "fit_time_s": 50.0, "ll_final": -1.2, "n_iter": 250, "max_iter": 250, "n_samples": 1000,
        "peak_rss_gb": 1.0, "threads_requested": 64, "timing_valid": True, "provenance": {"cpu_model": "EPYC"},
    }), encoding="utf-8")
    (cell / "amica_python_numpy_sub-01_seed0_result.json").write_text(json.dumps({
        "fit_time_s": 999.0, "ll_final": -1.2, "n_iter": 250, "max_iter": 250, "n_samples": 1000,
        "peak_rss_gb": 1.0, "threads_requested": 64, "timing_valid": False,
        "timing_invalid_reason": "48 fits per node; 8645355", "provenance": {"cpu_model": "EPYC"},
    }), encoding="utf-8")
    sw_rows = agg_sweep.load_cells(sw_root)
    assert len(sw_rows) == 1 and sw_rows[0]["impl"] == "jamica"

    # 2) Memory/cost timing table (build_mem_table.py) DROPS timing_valid=false
    mem_dir = tmp_path / "mem"
    mem_dir.mkdir()
    (mem_dir / "amica_python_jax_sub-01_seed0_result.json").write_text(json.dumps({
        "implementation": "amica_python_jax", "fit_time_s": 40.0, "peak_rss_gb": 2.0, "n_iter": 100, "timing_valid": True,
    }), encoding="utf-8")
    (mem_dir / "amica_python_jax_chunked_sub-01_seed0_result.json").write_text(json.dumps({
        "implementation": "amica_python_jax_chunked", "fit_time_s": 120.0, "peak_rss_gb": 1.5, "n_iter": 100,
        "timing_valid": False, "timing_invalid_reason": "48 fits per node; 8645355",
    }), encoding="utf-8")
    mem_loaded = bmt.load(mem_dir)
    assert set(mem_loaded.keys()) == {"amica_python_jax"}

    # 3) Pilot aggregator (aggregate_pilot.py): timing CSV drops timing_valid=false; parity CSV (quality) KEEPS it
    pil_root = tmp_path / "pilot"
    sd = pil_root / "ds004505_sub-01"
    sd.mkdir(parents=True)
    (sd / "amica_python_jax_sub-01_seed0_result.json").write_text(json.dumps({
        "implementation": "amica_python_jax", "fit_time_s": 40.0, "peak_rss_gb": 2.0,
        "n_iter": 100, "max_iter": 100, "n_components": 4, "n_samples": 200, "device": "cpu",
        "ll_final": -1.2, "W": W_ref.tolist(), "timing_valid": True,
    }), encoding="utf-8")
    (sd / "amica_python_jax_chunked_sub-01_seed0_result.json").write_text(json.dumps({
        "implementation": "amica_python_jax_chunked", "fit_time_s": 120.0, "peak_rss_gb": 1.5,
        "n_iter": 100, "max_iter": 100, "n_components": 4, "n_samples": 200, "device": "cpu",
        "ll_final": -1.2, "W": W_mix.tolist(), "timing_valid": False,
        "timing_invalid_reason": "48 fits per node; 8645355",
    }), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["aggregate_pilot.py", "--root", str(pil_root), "--impls", "all"])
    agg_pilot.main()
    timing_csv = (pil_root / "comparator_pilot.csv").read_text(encoding="utf-8")
    parity_csv = (pil_root / "comparator_pilot_parity.csv").read_text(encoding="utf-8")
    assert "amica_python_jax," in timing_csv
    assert "amica_python_jax_chunked" not in timing_csv
    assert "amica_python_jax_chunked" in parity_csv

    # 4) Quality agreement audit (audit_mixed_vs_f64.py) KEEPS timing_valid=false for quality/agreement
    #    while nulling out invalid fit times
    v3dir = tmp_path / "v3_quality"
    v3dir.mkdir()
    (v3dir / "benchmark_sub-01_hp1.0hz_s42_it3000_c64_chunkauto_f64_numpy_cpu.json").write_text(json.dumps({
        "dataset": "ds004505", "subject": "sub-01",
        "timing_valid": False, "timing_invalid_reason": "48 fits per node; 8645355",
        "amica": {
            "backend": "numpy", "device": "cpu", "dtype": "float64", "runtime_s": 500.0, "n_iter": 3000,
            "timing_valid": False, "timing_invalid_reason": "48 fits per node; 8645355",
            "unmixing_matrix_white": W_ref.tolist(), "convergence": {"log_likelihood": [-2.0, -1.20]},
        },
    }), encoding="utf-8")
    (v3dir / "benchmark_sub-01_hp1.0hz_s42_it3000_c64_chunkauto_mixed_numpy_cpu.json").write_text(json.dumps({
        "dataset": "ds004505", "subject": "sub-01",
        "timing_valid": False, "timing_invalid_reason": "48 fits per node; 8645355",
        "amica": {
            "backend": "numpy", "device": "cpu", "dtype": "mixed", "runtime_s": 360.0, "n_iter": 3000,
            "stop_iter": 3000, "stop_reason": "iteration cap",
            "timing_valid": False, "timing_invalid_reason": "48 fits per node; 8645355",
            "unmixing_matrix_white": W_mix.tolist(), "convergence": {"log_likelihood": [-2.0, -1.2002]},
        },
    }), encoding="utf-8")
    rsum = amf.audit_realeeg_dirs(v3dir, v3dir)
    assert rsum["n_pairs"] == 1
    pair0 = rsum["pairs"][0]
    assert pair0["f64_timing_valid"] is False and pair0["mixed_timing_valid"] is False
    assert pair0["f64_fit_time_s"] is None and pair0["mixed_fit_time_s"] is None
    assert pair0["timing_invalid_reason"] == "48 fits per node; 8645355"
    assert pair0["abs_norm_ll_diff"] == pytest.approx(2e-4, abs=1e-10)

    # 5) Real-EEG v3 aggregator (aggregate_to_csvs.py): quality CSV keeps timing_valid=false
    #    (MIR, PMI, dipolarity, convergence, iteration counts, stop reason) with EVERY timing
    #    column nulled to NaN across benchmark_results.csv and iteration_trace.csv;
    #    timing CSV drops timing_valid=false completely.
    real_dir = tmp_path / "realeeg_v3"
    out_dir = tmp_path / "realeeg_out"
    real_dir.mkdir()

    def _v3_doc(method_key: str, backend: str, device: str, tv: bool, reason: str | None, runtime_s: float) -> dict:
        payload = {
            "backend": backend, "device": device, "runtime_s": runtime_s, "total_runtime_s": runtime_s + 5.0,
            "jit_compile_s": 4.2, "steady_iter_s": 0.45,
            "n_iter": 3000, "actual_n_iter": 3000, "max_iter": 3000, "n_components": 4,
            "converged": False, "stop_reason": "iteration cap",
            "random_state": 42, "timing_valid": tv, "timing_invalid_reason": reason,
            "complete_mir": {"kbits_per_sec": 12.5, "bits_per_sample": 0.05},
            "pmi": {"remnant_PMI_percent": 3.2, "scalp_PMI_mean": 1.0, "source_PMI_mean": 0.032},
            "dipolarity": {"nd_5_percent": 40.0, "nd_10_percent": 65.0},
            "convergence": {"log_likelihood": [-2.0, -1.5], "elapsed_s": [0.5, 1.0]},
            "iteration_trace": [
                {"iteration": 1, "log_likelihood": -2.0, "elapsed_s": 0.5},
                {"iteration": 2, "log_likelihood": -1.5, "elapsed_s": 1.0},
            ],
        }
        return {
            "_schema_version": "3.0",
            "timing_valid": tv,
            "timing_invalid_reason": reason,
            "_run": {"host": "fc20329", "timestamp": "2026-12-05T00:00:00Z"},
            "_data": {"dataset": "ds004505", "subject": "sub-01", "n_samples": 10000, "sfreq": 250.0, "n_channels": 8},
            method_key: payload,
        }

    (real_dir / "benchmark_sub-01_hp1.0hz_jax_gpu.json").write_text(
        json.dumps(_v3_doc("amica", "jax", "gpu", True, None, 130.0)), encoding="utf-8"
    )
    (real_dir / "benchmark_sub-01_hp1.0hz_picard_cpu.json").write_text(
        json.dumps(_v3_doc("picard", "picard", "cpu", False, "48 fits per node; 8645355", 180.0)), encoding="utf-8"
    )
    monkeypatch.setattr(sys, "argv", ["aggregate_to_csvs.py", "--results-dir", str(real_dir), "--output-dir", str(out_dir)])
    agg_v3.main()
    import pandas as pd
    q_df = pd.read_csv(out_dir / "benchmark_results.csv")
    t_df = pd.read_csv(out_dir / "benchmark_timing_results.csv")
    it_df = pd.read_csv(out_dir / "iteration_trace.csv")

    assert len(q_df) == 2, f"Quality CSV must KEEP timing_valid=false rows; got {len(q_df)}"
    assert set(q_df["timing_valid"].tolist()) == {True, False}
    inv_rows = q_df.loc[~q_df["timing_valid"]]
    val_rows = q_df.loc[q_df["timing_valid"]]
    assert inv_rows["timing_invalid_reason"].iloc[0] == "48 fits per node; 8645355"
    # Every timing column on timing_valid=false rows in quality CSV MUST be NaN/empty
    for tcol in agg_v3.TIMING_COLUMNS:
        if tcol in q_df.columns:
            assert inv_rows[tcol].isna().all(), f"timing_valid=false row leaked non-NaN {tcol}={inv_rows[tcol].tolist()}"
    # Iteration counts, stop reason, and quality metrics MUST remain intact on timing_valid=false rows
    assert int(inv_rows["n_iter_actual"].iloc[0]) == 3000
    assert int(inv_rows["max_iter"].iloc[0]) == 3000
    assert inv_rows["stop_reason"].iloc[0] == "iteration cap"
    assert float(inv_rows["mir_kbits_s"].iloc[0]) == pytest.approx(12.5)
    assert float(inv_rows["remnant_pmi_percent"].iloc[0]) == pytest.approx(3.2)
    assert float(inv_rows["nd_5_percent"].iloc[0]) == pytest.approx(40.0)
    # Valid GPU row retains its fit_runtime_s
    assert float(val_rows["fit_runtime_s"].iloc[0]) == pytest.approx(130.0)

    # iteration_trace.csv MUST null elapsed_s on timing_valid=false run_ids while keeping log_likelihood
    inv_run_id = inv_rows["run_id"].iloc[0]
    val_run_id = val_rows["run_id"].iloc[0]
    inv_it = it_df[it_df["run_id"] == inv_run_id]
    val_it = it_df[it_df["run_id"] == val_run_id]
    assert len(inv_it) >= 2 and inv_it["elapsed_s"].isna().all(), "iteration_trace.csv leaked elapsed_s on timing_valid=false"
    assert inv_it["log_likelihood"].notna().all()
    if len(val_it) > 0 and val_it["elapsed_s"].notna().any():
        assert float(val_it["elapsed_s"].dropna().iloc[0]) > 0.0

    # Timing CSV drops timing_valid=false completely
    assert len(t_df) == 1, f"Timing CSV must DROP timing_valid=false rows; got {len(t_df)}"
    assert bool(t_df["timing_valid"].iloc[0]) is True
    assert t_df["device"].iloc[0] == "gpu"

    # 6) Synthetic quality aggregator (aggregate_synthetic.py) nulls fit_runtime_s when timing_valid=false
    #    while preserving iteration counts, stop_reason, and ground-truth recovery quality metrics.
    agg_syn = _load_mod("_prb_agg_syn_tv", REPO / "benchmark" / "mne_synthetic" / "aggregate_synthetic.py")
    syn_inv = tmp_path / "syn_inv.json"
    syn_inv.write_text(json.dumps({
        "_synthetic": {"condition_id": "condA", "seed": 0, "duration_s": 60.0},
        "_data": {"n_channels": 19, "n_samples": 15000, "sfreq": 250.0},
        "timing_valid": False, "timing_invalid_reason": "48 fits per node; 8645355",
        "amica": {
            "backend": "jax", "device": "cpu", "n_components": 15, "n_iter": 1000, "max_iter": 1000,
            "converged_before_cap": False, "stop_reason": "iteration cap", "runtime_s": 250.0,
            "timing_valid": False, "timing_invalid_reason": "48 fits per node; 8645355",
            "ground_truth": {"n_true_sources": 5, "r_topo_median": 0.99},
        },
    }), encoding="utf-8")
    syn_row, _ = agg_syn._flatten_one(syn_inv)
    assert syn_row["timing_valid"] is False
    assert syn_row["fit_runtime_s"] is None
    assert syn_row["n_iter_actual"] == 1000 and syn_row["stop_reason"] == "iteration cap"
    assert syn_row["gt_r_topo_median"] == pytest.approx(0.99)


def test_submit_realeeg_cpu_timed_script_and_numa8_layout():
    """Item 2 & Item 3: realeeg_cpu_timed subset script (5 recs x 6 methods, T=4, 8/node NUMA-isolated) + Phase 2 notes."""
    pnr = _load_mod("_prb_pnr_realeeg_timed", CC_BENCH / "packed_node_runner.py")
    slots = pnr.build_cpu_pinning_map(threads_per_run=4, ccd_stride=3)
    assert len(slots) == 8
    assert [s.cpu_range for s in slots] == [
        "0-3", "24-27", "48-51", "72-75", "96-99", "120-123", "144-147", "168-171"
    ]
    assert [s.numa_node for s in slots] == list(range(8))
    assert all(s.threads == 4 for s in slots)

    txt = (CC_BENCH / "submit_realeeg_cpu_timed.sh").read_text(encoding="utf-8")
    for tok in (
        "#SBATCH --account=rrg-kjerbi_cpu",
        "#SBATCH --exclude=fc30620",
        "#SBATCH --exclusive",
        "#SBATCH --time=08:00:00",
        "realeeg_cpu_timed",
        "export AMICA_COMPUTE_DIPOLES=0",
        "export AMICA_TIMING_VALID=1",
        'AMICA_THREADS="${AMICA_THREADS:-4}"',
        "--ccd-stride 3",
        "--warmup-manifest",
        "subjects = [2, 9, 19, 4, 1]",
        "jamica_numpy_cpu",
        "jamica_numpy_mixed",
        "jamica_jax_cpu",
        "picard",
        "infomax",
        "fastica",
        "--runner-path",
    ):
        assert tok in txt, f"submit_realeeg_cpu_timed.sh missing {tok!r}"

    # Phase 2 timing rules enforced: handoff note & cut scripts deleted; kept figure scripts filter timing_valid
    assert not (CC_BENCH / "PHASE2_HANDOFF_NOTES.md").exists()
    assert not (REPO / "benchmark" / "zenodo_figures" / "render_fig_runtime_combined.py").exists()
    assert not (REPO / "benchmark" / "zenodo_figures" / "render_fig4_performance.py").exists()
    assert not (REPO / "scripts" / "paper" / "figures" / "make_tab_cross_recording.py").exists()

    mmf_txt = (REPO / "scripts" / "paper" / "figures" / "make_main_figures.py").read_text(encoding="utf-8")
    assert "load_valid_timing_rows" in mmf_txt and "realeeg_cpu_timed" in mmf_txt
    assert "load_scaling_rows" not in mmf_txt

    pf_txt = (REPO / "amica_python" / "benchmark" / "viz" / "paper_figures.py").read_text(encoding="utf-8")
    assert "_valid_timing_rows" in pf_txt and "timing_valid" in pf_txt


def test_socket_isolated_64core_layout_and_interference_dry_runs(tmp_path):
    """2/node socket-isolated 64-core CPU layout (Condition C: 24-95 / 120-191) + mixed GPU peers."""
    pnr = _load_mod("_prb_pnr_sock2", CC_BENCH / "packed_node_runner.py")

    slots = pnr.build_cpu_pinning_map(threads_per_run=64, socket_isolated=True)
    assert len(slots) == 2
    assert (slots[0].slot_id, slots[0].cpu_range, slots[0].ccd, slots[0].numa_node, slots[0].socket, slots[0].threads) == (
        0, "24-95", 3, 1, 0, 64,
    )
    assert (slots[1].slot_id, slots[1].cpu_range, slots[1].ccd, slots[1].numa_node, slots[1].socket, slots[1].threads) == (
        1, "120-191", 15, 5, 1, 64,
    )
    # Zero cross-socket straddling: 24..95 in socket 0 (NUMA 1-3), 120..191 in socket 1 (NUMA 5-7)
    assert slots[0].cpu_start == 24 and slots[0].cpu_end == 95 and slots[1].cpu_start == 120 and slots[1].cpu_end == 191
    assert pnr.build_pin_prefix(slots[0], has_numactl=True) == ["numactl", "--physcpubind=24-95", "--localalloc"]
    assert pnr.build_pin_prefix(slots[1], has_numactl=True) == ["numactl", "--physcpubind=120-191", "--localalloc"]
    env0 = pnr.build_slot_env(slots[0], {}, tmp_root=tmp_path)
    assert env0["OMP_THREAD_LIMIT"] == "64" and env0["AMICA_THREADS"] == "64"
    assert env0["AMICA_PACKED_SLOT_ID"] == "0" and env0["AMICA_PACKED_CPU_RANGE"] == "24-95" and env0["AMICA_PACKED_SOCKET"] == "0"
    for forbidden in ("OMP_PROC_BIND", "OMP_PLACES", "GOMP_SPINCOUNT"):
        assert forbidden not in env0

    # Invalid cases rejected cleanly
    with pytest.raises(ValueError):
        pnr.build_cpu_pinning_map(threads_per_run=104, socket_isolated=True)
    with pytest.raises(ValueError):
        pnr.build_cpu_pinning_map(threads_per_run=64, ccd_stride=8, socket_isolated=True)

    # CLI --print-layout
    cp_layout = subprocess.run(
        [sys.executable, str(CC_BENCH / "packed_node_runner.py"), "--mode", "cpu", "--threads", "64", "--socket-isolated", "--print-layout"],
        capture_output=True, text=True, check=True,
    )
    assert "24-95" in cp_layout.stdout and "120-191" in cp_layout.stdout and "64-127" not in cp_layout.stdout

    # interference_check.py --socket-isolated dry-run (all 5 CPU impls)
    cp_cpu = subprocess.run(
        [
            sys.executable, str(CC_BENCH / "interference_check.py"),
            "--mode", "cpu", "--threads", "64", "--socket-isolated",
            "--impls", "amica_python_jax_chunked,amica_python_numpy,pyamica_torch,pamica_torch,scott_huberty_torch",
            "--loads", "alone,full_packed", "--n-repeats", "3", "--warmup",
            "--out-dir", str(tmp_path / "cpu2"), "--dry-run",
        ],
        capture_output=True, text=True, check=True,
    )
    plan_cpu = json.loads(cp_cpu.stdout)
    assert plan_cpu["n_slots"] == 2
    assert len(plan_cpu["plan"]) == 15
    assert {p["cpu_range"] for p in plan_cpu["plan"]} == {"24-95", "120-191"}
    assert all(p["peer_counts"] == {"alone": 0, "full_packed": 1} for p in plan_cpu["plan"])

    # interference_check.py --mixed-peers GPU dry-run (4 impls rotating across 4 GPUs)
    cp_gpu = subprocess.run(
        [
            sys.executable, str(CC_BENCH / "interference_check.py"),
            "--mode", "gpu", "--mixed-peers",
            "--impls", "amica_python_jax_chunked,pamica_torch,pyamica_torch,scott_huberty_torch",
            "--loads", "alone,packed", "--n-repeats", "3", "--warmup",
            "--out-dir", str(tmp_path / "gpu4"), "--dry-run",
        ],
        capture_output=True, text=True, check=True,
    )
    plan_gpu = json.loads(cp_gpu.stdout)
    assert plan_gpu["n_slots"] == 4
    assert len(plan_gpu["plan"]) == 12
    for entry in plan_gpu["plan"]:
        assert entry["peer_counts"] == {"alone": 0, "packed": 3}
        assert len(entry["peer_impls"]) == 3
        assert entry["impl"] not in entry["peer_impls"]
    # Round 0 places each of the 4 impls on a distinct GPU (0, 1, 2, 3)
    r0_gpus = [e["gpu_id"] for e in plan_gpu["plan"] if e["round_idx"] == 0]
    assert sorted(r0_gpus) == [0, 1, 2, 3]


def test_per_fit_thread_and_peer_diagnostics():
    """Verify per-fit affinity/thread/peer diagnostics and CV statistic."""
    thr = _load_mod("_prb_thr_aff", RUNNERS / "_threads.py")
    assert thr.format_cpu_affinity_list(range(0, 64)) == "0-63"
    assert thr.format_cpu_affinity_list(list(range(0, 8)) + list(range(96, 104))) == "0-7,96-103"
    assert thr.format_cpu_affinity_list([5]) == "5"
    assert thr.format_cpu_affinity_list([]) == ""

    for runner_name in ("run_pyamica.py", "run_pamica.py"):
        txt = (RUNNERS / runner_name).read_text(encoding="utf-8")
        for key in (
            "torch_threads_before_fit",
            "torch_threads_after_fit",
            "omp_thread_limit",
            "sched_affinity_cpulist",
            "threads_active_est",
        ):
            assert key in txt, f"{runner_name} missing {key}"

    ic_txt = (CC_BENCH / "interference_check.py").read_text(encoding="utf-8")
    for key in (
        "numactl_cpulist",
        "sched_affinity_cpulist",
        "omp_thread_limit",
        "torch_threads_after_fit",
        "peer_active_at_start",
        "peer_active_at_end",
    ):
        assert key in ic_txt, f"interference_check.py missing {key}"

    ic = _load_mod("_prb_ic_cv", CC_BENCH / "interference_check.py", extra_sys_paths=(CC_BENCH, REPO))
    res = ic.summarize_interference_pairs([
        {"alone_fit_s": 10.0, "packed_fit_s": 10.5},
        {"alone_fit_s": 12.0, "packed_fit_s": 12.6},
        {"alone_fit_s": 8.0,  "packed_fit_s": 8.4},
    ])
    assert res["alone_fit_s"]["cv"] == pytest.approx(float(np.std([10.0, 12.0, 8.0], ddof=1) / 10.0))


def test_gpu_speed_metric_rule_and_compile_label():
    """GPU speed outputs use steady_iter_s + iter-budget slope and label fit_time_s as including compilation."""
    comp_dir = REPO / "benchmark" / "comparator"
    bmt = _load_mod("_prb_bmt_gpu_rule", comp_dir / "build_mem_table.py")
    assert "steady_iter_s" in bmt.COLUMNS
    assert "fit_time_s_includes_compile" in bmt.COLUMNS
    assert "gpu_speed_metric" in bmt.COLUMNS
    rows = bmt.build_rows(
        cpu={},
        gpu={
            "amica_python_jax_chunked": {
                "implementation": "amica_python_jax_chunked",
                "block_size": 65536,
                "peak_rss_gb": 1.2,
                "peak_vram_gb": 0.4,
                "peak_vram_reserved_gb": 0.5,
                "nvml_peak_vram_gb": 1.1,
                "nvml_post_init_gb": 0.6,
                "steady_iter_s": 0.0123,
                "fit_time_s": 7.01,
                "n_iter": 100,
            }
        },
    )
    assert len(rows) == 1
    assert rows[0]["steady_iter_s"] == "0.0123"
    assert rows[0]["fit_time_s_includes_compile"] == "true"
    assert rows[0]["gpu_speed_metric"] == "steady_iter_s_and_iter_budget_slope"

    for path in (comp_dir / "implementation_perf.py", CC_BENCH / "sweep" / "chunk_sweep_cell.py"):
        txt = path.read_text(encoding="utf-8")
        assert "steady_iter_s_and_iter_budget_slope" in txt
        assert "total_fit_time_includes_jax_compilation" in txt


def test_condition_c_socket_isolated_sweep_scripts_and_provenance(tmp_path, monkeypatch):
    """Option (a) Condition C (24-95 / 120-191) across all 3 CPU sweep scripts + result JSON provenance."""
    # 1) All 3 CPU sweep scripts use Option (a) 2/node socket-isolated + exact node counts & walltime caps
    chunk_sh = (SWEEP / "submit_chunk_sweep_cpu.sh").read_text(encoding="utf-8")
    assert "#SBATCH --array=1-25" in chunk_sh and "#SBATCH --time=12:00:00" in chunk_sh and "--socket-isolated" in chunk_sh

    iter_sh = (SWEEP / "submit_iter_sweep_65k_cpu.sh").read_text(encoding="utf-8")
    assert "#SBATCH --array=0-8" in iter_sh and "#SBATCH --time=06:00:00" in iter_sh and "--socket-isolated" in iter_sh

    np_sh = (SWEEP / "submit_numpy_sweep_optA_cpu.sh").read_text(encoding="utf-8")
    assert "#SBATCH --array=0-4" in np_sh and "#SBATCH --time=10:00:00" in np_sh and "--socket-isolated" in np_sh

    # 2) write_result() stamps slot_id, numactl_cpulist, socket, and benchmark_commit
    common = _load_mod("_prb_common_prov", RUNNERS / "_common.py")
    monkeypatch.setenv("AMICA_PACKED_SLOT_ID", "1")
    monkeypatch.setenv("AMICA_PACKED_CPU_RANGE", "120-191")
    monkeypatch.setenv("AMICA_PACKED_SOCKET", "1")
    out_json = tmp_path / "sample_result.json"
    common.write_result(str(out_json), {"implementation": "pyamica_torch", "fit_time_s": 42.0, "peak_rss_gb": 1.5})
    rec = json.loads(out_json.read_text(encoding="utf-8"))
    assert rec["slot_id"] == 1
    assert rec["numactl_cpulist"] == "120-191"
    assert rec["socket"] == 1
    assert isinstance(rec["benchmark_commit"], str) and len(rec["benchmark_commit"]) >= 7

    # 3) _pins_release_commit resolves pinned PyPI releases without fabricating commits for unpinned packages
    assert common._pins_release_commit(("pyamica",), "0.3.0") == "a8a4d7e0ad14a88cf2cabeff5094cd0c8a262536"
    assert common._pins_release_commit(("amica-python",), "0.1.2") == "e15e15888a5f6d366c6b16b1884bd373c319c085"
    assert common._pins_release_commit(("pyamica",), "9.9.9") is None
    assert common._pins_release_commit(("fakepkg",), "0.3.0") is None


def test_chunk_sweep_gpu_set_euo_and_output_count_gate(tmp_path):
    """submit_chunk_sweep_gpu.sh uses set -euo pipefail and dynamically verifies exact subject output count."""
    gpu_sh = (SWEEP / "submit_chunk_sweep_gpu.sh").read_text(encoding="utf-8")
    assert "set -euo pipefail" in gpu_sh
    assert "--verify-outputs" in gpu_sh

    csc = _load_mod("_prb_csc_verify", SWEEP / "chunk_sweep_cell.py", extra_sys_paths=(CC_BENCH, REPO))
    impls = ["jamica", "jamica_mixed", "pamica", "pyamica", "scott_huberty"]
    chunks = ["1024", "4096", "16384", "65536", "262144", "524288", "1048576", "full"]

    def _populate(root: Path, subj: int, n_samples: int, drop_n: int = 0) -> None:
        written = 0
        paths = []
        for ch in chunks:
            parsed = csc._parse_chunks(ch)[0]
            for imp in impls:
                key, _py, _r, _e, skip = csc._resolve_impl_spec(imp, device="gpu", threads=1, chunk=parsed, n_samples=n_samples)
                if skip:
                    continue
                p = root / "gpu" / f"c{parsed}_i3000_r1" / f"{key}_sub-{subj:02d}_seed0_result.json"
                paths.append(p)
        for p in paths[: len(paths) - drop_n]:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps({"n_iter": 3000, "is_warmup": False}), encoding="utf-8")
            written += 1

    # Long subject (> 1,048,576 samples): expects 40 cells
    r_long = tmp_path / "long"
    _populate(r_long, subj=2, n_samples=1_200_000, drop_n=0)
    rep_ok = csc.verify_sweep_subject_outputs(
        r_long, device="gpu", subject=2, impls=impls, chunks=chunks, max_iter=3000, n_samples=1_200_000
    )
    assert rep_ok["ok"] is True and rep_ok["expected"] == 40 and rep_ok["valid"] == 40

    # Short subject (<= 1,048,576 samples): expects 35 cells (c1048576 skipped)
    r_short = tmp_path / "short"
    _populate(r_short, subj=1, n_samples=785_328, drop_n=0)
    rep_short = csc.verify_sweep_subject_outputs(
        r_short, device="gpu", subject=1, impls=impls, chunks=chunks, max_iter=3000, n_samples=785_328
    )
    assert rep_short["ok"] is True and rep_short["expected"] == 35 and rep_short["valid"] == 35 and rep_short["skipped_constraints"] == 5

    # Silent-exit regression check (0/40 or 39/40 must fail!)
    r_empty = tmp_path / "empty"
    rep_empty = csc.verify_sweep_subject_outputs(
        r_empty, device="gpu", subject=13, impls=impls, chunks=chunks, max_iter=3000, n_samples=1_120_666
    )
    assert rep_empty["ok"] is False and rep_empty["expected"] == 40 and rep_empty["valid"] == 0

    r_miss1 = tmp_path / "miss1"
    _populate(r_miss1, subj=13, n_samples=1_120_666, drop_n=1)
    rep_miss1 = csc.verify_sweep_subject_outputs(
        r_miss1, device="gpu", subject=13, impls=impls, chunks=chunks, max_iter=3000, n_samples=1_120_666
    )
    assert rep_miss1["ok"] is False and rep_miss1["expected"] == 40 and rep_miss1["valid"] == 39


def test_numa_interleave_policy_for_condition_c_slots_and_interference_dry_run(tmp_path, monkeypatch):
    """Condition C --numa-policy interleave emits --interleave=1-3 (slot 0) and --interleave=5-7 (slot 1)."""
    pnr = _load_mod("_prb_pnr_interleave", CC_BENCH / "packed_node_runner.py")
    common = _load_mod("_prb_common_interleave", RUNNERS / "_common.py")

    slots_l = pnr.build_cpu_pinning_map(threads_per_run=64, socket_isolated=True, mem_policy="localalloc")
    slots_i = pnr.build_cpu_pinning_map(threads_per_run=64, socket_isolated=True, mem_policy="interleave")
    assert (slots_i[0].cpu_range, slots_i[0].numa_nodes, slots_i[0].mem_policy) == ("24-95", "1-3", "interleave")
    assert (slots_i[1].cpu_range, slots_i[1].numa_nodes, slots_i[1].mem_policy) == ("120-191", "5-7", "interleave")
    assert pnr.build_pin_prefix(slots_l[0], has_numactl=True) == ["numactl", "--physcpubind=24-95", "--localalloc"]
    assert pnr.build_pin_prefix(slots_i[0], has_numactl=True) == ["numactl", "--physcpubind=24-95", "--interleave=1-3"]
    assert pnr.build_pin_prefix(slots_i[1], has_numactl=True) == ["numactl", "--physcpubind=120-191", "--interleave=5-7"]

    env_i = pnr.build_slot_env(slots_i[1], {}, tmp_root=tmp_path / "tmp")
    assert env_i["AMICA_PACKED_NUMA_POLICY"] == "interleave"
    assert env_i["AMICA_PACKED_NUMA_NODES"] == "5-7"
    assert "OMP_PROC_BIND" not in env_i and "OMP_PLACES" not in env_i and "GOMP_SPINCOUNT" not in env_i

    monkeypatch.setenv("AMICA_PACKED_NUMA_POLICY", "interleave")
    monkeypatch.setenv("AMICA_PACKED_NUMA_NODES", "5-7")
    out_j = tmp_path / "res_i.json"
    common.write_result(str(out_j), {"implementation": "pyamica_torch", "fit_time_s": 1.0, "peak_rss_gb": 1.0})
    doc = json.loads(out_j.read_text(encoding="utf-8"))
    assert doc["numa_policy"] == "interleave" and doc["numa_nodes"] == "5-7"

    proc = subprocess.run(
        [
            sys.executable,
            str(CC_BENCH / "interference_check.py"),
            "--mode", "cpu", "--threads", "64", "--socket-isolated",
            "--numa-policy", "interleave", "--seed-offset", "4",
            "--impls", "pyamica_torch,pamica_torch", "--loads", "alone",
            "--n-repeats", "2", "--target-slots", "0,1",
            "--out-dir", str(tmp_path / "ic_i"), "--dry-run",
        ],
        capture_output=True, text=True, check=True,
    )
    payload = json.loads(proc.stdout)
    assert all(p["numa_policy"] == "interleave" for p in payload["plan"])
    assert [p["numa_nodes"] for p in payload["plan"][:2]] == ["1-3", "5-7"]


def test_submit_jax_gpu_synthetic_per_budget_outdir_and_collision_guard(tmp_path):
    """submit_jax_gpu_synthetic.sh isolates output dirs by jax_gpu max_iter and refuses collisions."""
    synth_dir = REPO / "benchmark" / "mne_synthetic"
    sh_path = synth_dir / "submit_jax_gpu_synthetic.sh"
    sh_txt = sh_path.read_text(encoding="utf-8")
    assert "set -euo pipefail" in sh_txt
    assert "PYDIR" in sh_txt and "PYGUARD" in sh_txt

    # Extract and execute the PYDIR snippet directly against both configs
    pydir_src = sh_txt.split("<<'PYDIR'\n", 1)[1].split("\nPYDIR", 1)[0]
    pyguard_src = sh_txt.split("<<'PYGUARD'\n", 1)[1].split("\nPYGUARD", 1)[0]

    def _run_pydir(cfg_rel: str, override: str) -> tuple[int, str]:
        res = subprocess.run(
            [sys.executable, "-c", pydir_src, str(synth_dir / cfg_rel), override, "testuser"],
            capture_output=True, text=True, check=True,
        )
        mi_s, out_s = res.stdout.strip().split(" ", 1)
        return int(mi_s), out_s

    mi3, out3 = _run_pydir("configs/benchmark.json", "")
    mi10, out10 = _run_pydir("configs/benchmark_amica10k.json", "")
    assert mi3 == 3000 and out3.endswith("/results/synthetic")
    assert mi10 == 10000 and out10.endswith("/results/synthetic_amica10k")
    assert out3 != out10

    # Even if a shared base override (.../results/synthetic) is exported, 10k redirects to synthetic_amica10k
    mi10_ov, out10_ov = _run_pydir("configs/benchmark_amica10k.json", str(tmp_path / "results" / "synthetic"))
    assert mi10_ov == 10000 and out10_ov == str(tmp_path / "results" / "synthetic_amica10k")
    mi3_ov, out3_ov = _run_pydir("configs/benchmark.json", str(tmp_path / "results" / "synthetic"))
    assert mi3_ov == 3000 and out3_ov == str(tmp_path / "results" / "synthetic")

    # Collision guard refuses mismatched existing synth_*.json and accepts matching max_iter
    d = tmp_path / "guard_dir"
    d.mkdir()
    (d / "synth_clean_seed-0101_jax_gpu.json").write_text(
        json.dumps({"jax_gpu": {"max_iter": 10000}}), encoding="utf-8"
    )
    bad = subprocess.run([sys.executable, "-c", pyguard_src, str(d), "3000"], capture_output=True, text=True)
    assert bad.returncode == 1 and "refusing to overwrite" in bad.stderr
    ok = subprocess.run([sys.executable, "-c", pyguard_src, str(d), "10000"], capture_output=True, text=True)
    assert ok.returncode == 0

















