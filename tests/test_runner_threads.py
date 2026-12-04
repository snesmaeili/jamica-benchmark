"""Unit tests for unified AMICA_THREADS plumbing and /proc thread observation.

Hermetic: no cluster, no real /proc dependency (uses a mock procfs directory in
tmp_path so tests pass identically on macOS and Linux).
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
RUNNERS = REPO / "benchmark" / "comparator" / "runners"


def _load_module(name: str, filename: str):
    if str(RUNNERS) not in sys.path:
        sys.path.insert(0, str(RUNNERS))
    path = RUNNERS / filename
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_resolve_amica_threads_precedence():
    threads = _load_module("_test_threads_mod", "_threads.py")

    # 1. Explicit AMICA_THREADS overrides SLURM_CPUS_PER_TASK.
    assert threads.resolve_amica_threads({"AMICA_THREADS": "8", "SLURM_CPUS_PER_TASK": "32"}) == 8
    # 2. Unset / blank AMICA_THREADS falls back to SLURM_CPUS_PER_TASK.
    assert threads.resolve_amica_threads({"SLURM_CPUS_PER_TASK": "16"}) == 16
    assert threads.resolve_amica_threads({"AMICA_THREADS": "  ", "SLURM_CPUS_PER_TASK": "4"}) == 4
    # 3. SLURM compact notation ("32(x1)") is handled cleanly.
    assert threads.resolve_amica_threads({"SLURM_CPUS_PER_TASK": "32(x1)"}) == 32
    # 4. Neither set -> fallback 1.
    assert threads.resolve_amica_threads({}) == 1


@pytest.mark.parametrize(
    "bad_env",
    [
        {"AMICA_THREADS": "0"},
        {"AMICA_THREADS": "-4"},
        {"AMICA_THREADS": "abc"},
        {"SLURM_CPUS_PER_TASK": "0"},
        {"SLURM_CPUS_PER_TASK": "invalid"},
    ],
)
def test_resolve_amica_threads_rejects_invalid_values(bad_env):
    threads = _load_module("_test_threads_bad", "_threads.py")
    with pytest.raises(ValueError):
        threads.resolve_amica_threads(bad_env)


def test_configure_cpu_threads_sets_blas_omp_and_xla_flags():
    threads = _load_module("_test_threads_cfg", "_threads.py")

    env_blas: dict[str, str] = {"SLURM_CPUS_PER_TASK": "12"}
    n = threads.configure_cpu_threads(for_jax=False, env=env_blas)
    assert n == 12
    assert env_blas["AMICA_THREADS"] == "12"
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
        assert env_blas[var] == "12"
    assert "XLA_FLAGS" not in env_blas

    env_jax: dict[str, str] = {
        "AMICA_THREADS": "8",
        "XLA_FLAGS": "--xla_dump_to=/tmp/x --xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2",
    }
    n_jax = threads.configure_cpu_threads(for_jax=True, env=env_jax)
    assert n_jax == 8
    assert env_jax["PJRT_NPROC"] == "8"
    assert env_jax["NPROC"] == "8"
    tokens = env_jax["XLA_FLAGS"].split()
    assert "--xla_dump_to=/tmp/x" in tokens
    assert "--xla_cpu_multi_thread_eigen=true" in tokens
    assert "--xla_cpu_parallel_codegen_split_count=8" in tokens
    assert "intra_op_parallelism_threads=2" not in tokens

    # 1 thread sets PJRT_NPROC=1/NPROC=1 and codegen split=1 while preserving unrelated flags.
    env_jax1: dict[str, str] = {
        "AMICA_THREADS": "1",
        "XLA_FLAGS": "--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=16 --other_flag=1",
    }
    assert threads.configure_cpu_threads(for_jax=True, env=env_jax1) == 1
    assert env_jax1["PJRT_NPROC"] == "1"
    assert env_jax1["NPROC"] == "1"
    assert "--other_flag=1" in env_jax1["XLA_FLAGS"]
    assert "--xla_cpu_parallel_codegen_split_count=1" in env_jax1["XLA_FLAGS"]
    assert "intra_op_parallelism_threads=16" not in env_jax1["XLA_FLAGS"]


def test_configure_torch_threads_calls_api_and_handles_runtime_error():
    threads = _load_module("_test_threads_torch", "_threads.py")

    calls: list[tuple[str, int]] = []

    class _FakeTorch:
        def set_num_threads(self, n: int) -> None:
            calls.append(("intra", n))

        def set_num_interop_threads(self, n: int) -> None:
            calls.append(("inter", n))

    threads.configure_torch_threads(_FakeTorch(), 6)
    assert calls == [("intra", 6), ("inter", 1)]

    class _LockedInteropTorch:
        def set_num_threads(self, n: int) -> None:
            calls.append(("intra2", n))

        def set_num_interop_threads(self, n: int) -> None:
            raise RuntimeError("cannot set interop threads after parallel work")

    threads.configure_torch_threads(_LockedInteropTorch(), 4)
    assert ("intra2", 4) in calls


def _make_fake_proc(proc_root: Path, pid: int, ppid: int, comm: str, thread_states: list[str]) -> None:
    pdir = proc_root / str(pid)
    pdir.mkdir(parents=True, exist_ok=True)
    (pdir / "stat").write_text(f"{pid} ({comm}) S {ppid} 1 1 0 -1 0\n")
    tdir = pdir / "task"
    tdir.mkdir(exist_ok=True)
    for idx, state in enumerate(thread_states):
        tid = pid * 100 + idx
        (tdir / str(tid)).mkdir(exist_ok=True)
        (tdir / str(tid) / "stat").write_text(f"{tid} ({comm}) {state} {ppid} 1 1 0 -1 0\n")


def test_thread_observer_self_mode_with_mock_proc(tmp_path):
    threads = _load_module("_test_threads_obs_self", "_threads.py")
    proc_root = tmp_path / "proc"
    _make_fake_proc(proc_root, pid=1000, ppid=1, comm="python", thread_states=["R", "R", "S", "R"])
    # Symlink /proc/self -> 1000
    (proc_root / "self").symlink_to(proc_root / "1000")

    obs = threads.start_thread_observer(interval_s=0.01, proc_root=proc_root)
    stats = threads.stop_thread_observer(obs, fit_wall_s=0.5)
    assert stats["threads_observed"] == 4
    assert stats["threads_runnable_peak"] == 3
    if sys.platform != "win32":
        assert stats["threads_active_est"] is not None
        assert stats["threads_active_est"] >= 0.0


def test_thread_observer_children_mode_targets_amica_descendant(tmp_path):
    threads = _load_module("_test_threads_obs_child", "_threads.py")
    proc_root = tmp_path / "proc"
    # Parent (100) -> /usr/bin/time (200, 1 thr) -> mpirun (300, 4 thr) -> amica17 (400, 8 thr)
    _make_fake_proc(proc_root, pid=100, ppid=1, comm="python", thread_states=["S"])
    _make_fake_proc(proc_root, pid=200, ppid=100, comm="time", thread_states=["S"])
    _make_fake_proc(proc_root, pid=300, ppid=200, comm="mpirun", thread_states=["S", "S", "S", "S"])
    _make_fake_proc(
        proc_root, pid=400, ppid=300, comm="amica17",
        thread_states=["R", "R", "R", "R", "R", "R", "S", "S"],
    )
    # Unrelated process (999) with 64 threads must NOT be counted.
    _make_fake_proc(proc_root, pid=999, ppid=1, comm="amica17", thread_states=["R"] * 64)

    obs = threads.start_thread_observer(
        interval_s=0.01,
        include_children=True,
        target_comm="amica17",
        root_pid=100,
        proc_root=proc_root,
    )
    stats = threads.stop_thread_observer(obs, fit_wall_s=1.0)
    assert stats["threads_observed"] == 8
    assert stats["threads_runnable_peak"] == 6


def test_thread_observer_degrades_cleanly_without_proc(tmp_path):
    threads = _load_module("_test_threads_obs_noproc", "_threads.py")
    missing_proc = tmp_path / "no_such_proc"
    obs = threads.start_thread_observer(interval_s=0.01, proc_root=missing_proc)
    stats = threads.stop_thread_observer(obs, fit_wall_s=0.25)
    assert stats["threads_observed"] is None
    assert stats["threads_runnable_peak"] is None


def test_run_fortran_passes_amica_threads_to_param_and_env(monkeypatch, tmp_path):
    rf = _load_module("_test_run_fortran_threads", "run_fortran.py")
    X = np.random.default_rng(0).standard_normal((3, 50000))
    npz = tmp_path / "in.npz"
    np.savez(npz, X=X)
    out = tmp_path / "out.json"
    fake_bin = tmp_path / "amica17"
    fake_bin.write_bytes(b"fake-amica17")

    captured: dict = {}

    orig_write_param = rf.fio.write_param

    def spy_write_param(path, **kw):
        captured["param_kw"] = dict(kw)
        return orig_write_param(path, **kw)

    class _FakeCP:
        returncode = 0
        stdout = ""
        stderr = "Maximum resident set size (kbytes): 2048\n"

    def spy_run(cmd, **kw):
        if any("amica.param" in str(a) for a in cmd):
            captured["cmd"] = list(cmd)
            captured["env"] = dict(kw.get("env") or {})
        return _FakeCP()

    monkeypatch.setenv("AMICA_THREADS", "8")
    monkeypatch.setenv("FLEXIBLAS", "aocl")
    monkeypatch.setenv("AMICA17_BIN", str(fake_bin))
    monkeypatch.delenv("AMICA17_SHA_EXPECTED", raising=False)
    monkeypatch.delenv("AMICA_FORTRAN_BLOCK", raising=False)
    monkeypatch.setattr(rf.fio, "write_param", spy_write_param)
    monkeypatch.setattr(rf.subprocess, "run", spy_run)
    monkeypatch.setattr(rf.fio, "read_fortran_results", lambda *a, **k: {"W": np.eye(3), "LL_clean": [-1.0, -0.5]})
    monkeypatch.setattr(
        sys, "argv",
        ["run_fortran.py", "--input", str(npz), "--output", str(out), "--config", json.dumps({"max_iter": 2, "n_mix": 3})],
    )

    rf.main()
    doc = json.loads(out.read_text())
    assert captured["param_kw"]["max_threads"] == 8
    assert captured["param_kw"]["block_size"] == rf.DEFAULT_FORTRAN_BLOCK_SIZE
    assert "--bind-to" in captured["cmd"] and "none" in captured["cmd"]
    assert captured["env"]["OMP_NUM_THREADS"] == "8"
    assert captured["env"]["AMICA_THREADS"] == "8"
    # Fortran calls DGEMM inside !$OMP PARALLEL -> BLAS threads must be pinned to 1.
    for blas_var in (
        "FLEXIBLAS_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        assert captured["env"][blas_var] == "1", f"{blas_var} should be '1' for Fortran"
    assert doc["threads_requested"] == 8
    assert doc["effective_config"]["max_threads"] == 8
    assert doc["block_size"] == rf.DEFAULT_FORTRAN_BLOCK_SIZE
    assert doc["num_blocks"] == 50000 // (8 * rf.DEFAULT_FORTRAN_BLOCK_SIZE)
    assert doc["N1"] == 2 * rf.DEFAULT_FORTRAN_BLOCK_SIZE * 8
    assert doc["flexiblas_backend"] == "aocl"
    assert "threads_observed" in doc
    assert "threads_active_est" in doc


@pytest.mark.parametrize("n_threads", [1, 2, 4, 8, 16, 32])
def test_run_fortran_block_params_valid_across_thread_sweep(monkeypatch, tmp_path, n_threads):
    """For n_samples=785_328 (ds004505 sub-01), all T in {1,2,4,8,16,32} must satisfy
    num_blocks >= 1 with fixed per-thread block_size, N1 == 2 * block_size * T,
    and record all three fields in the result JSON."""
    rf = _load_module(f"_test_run_fortran_sweep_{n_threads}", "run_fortran.py")
    n_samples = 785_328

    monkeypatch.setenv("AMICA_THREADS", str(n_threads))
    monkeypatch.delenv("AMICA_FORTRAN_BLOCK", raising=False)
    bs, nb, n1 = rf._resolve_block_params(n_samples, n_threads, {})
    assert bs == rf.DEFAULT_FORTRAN_BLOCK_SIZE
    assert nb == n_samples // (n_threads * bs)
    assert nb >= 1
    assert n1 == 2 * bs * n_threads

    # End-to-end JSON recording check via mocked load_data/write_fdt/subprocess.
    out = tmp_path / f"out_t{n_threads}.json"
    fake_bin = tmp_path / "amica17"
    fake_bin.write_bytes(b"fake-amica17")

    class _FakeShape:
        shape = (3, n_samples)

    class _FakeCP:
        returncode = 0
        stdout = ""
        stderr = "Maximum resident set size (kbytes): 4096\n"

    monkeypatch.setenv("AMICA17_BIN", str(fake_bin))
    monkeypatch.delenv("AMICA17_SHA_EXPECTED", raising=False)
    monkeypatch.setattr(rf, "load_data", lambda _p: _FakeShape())
    monkeypatch.setattr(rf.fio, "write_fdt", lambda _x, p: Path(p).write_bytes(b""))
    monkeypatch.setattr(rf.subprocess, "run", lambda *a, **k: _FakeCP())
    monkeypatch.setattr(rf.fio, "read_fortran_results", lambda *a, **k: {"W": np.eye(3), "LL_clean": [-1.0, -0.5]})
    monkeypatch.setattr(
        sys, "argv",
        ["run_fortran.py", "--input", "unused.npz", "--output", str(out), "--config", json.dumps({"max_iter": 2, "n_mix": 3})],
    )
    rf.main()
    doc = json.loads(out.read_text())
    assert doc["block_size"] == bs
    assert doc["num_blocks"] == nb and doc["num_blocks"] >= 1
    assert doc["N1"] == 2 * bs * n_threads
    assert doc["effective_config"]["block_size"] == bs
    assert doc["effective_config"]["num_blocks"] == nb
    assert doc["effective_config"]["N1"] == 2 * bs * n_threads


def test_run_fortran_rejects_zero_num_blocks(monkeypatch):
    rf = _load_module("_test_run_fortran_zero_nb", "run_fortran.py")
    monkeypatch.setenv("AMICA_FORTRAN_BLOCK", "100000")
    with pytest.raises(ValueError, match="num_blocks"):
        rf._resolve_block_params(785_328, 8, {})


def test_run_neuromechanist_records_threads(monkeypatch, tmp_path):
    rn = _load_module("_test_run_neuro_threads", "run_neuromechanist.py")
    X = np.random.default_rng(0).standard_normal((3, 50))
    npz = tmp_path / "in.npz"
    np.savez(npz, X=X)
    out = tmp_path / "out.json"

    fake_pkg = types.ModuleType("pyAMICA")

    class _FakeNeuroAMICA:
        def __init__(self, **kw):
            self.n_comp = kw["num_comps"]

        def fit(self, data):
            self.W = np.eye(self.n_comp)[:, :, None]
            self.ll = np.array([-1.0, -0.5])

    fake_pkg.AMICA = _FakeNeuroAMICA
    monkeypatch.setitem(sys.modules, "pyAMICA", fake_pkg)
    monkeypatch.setenv("AMICA_THREADS", "4")
    monkeypatch.setattr(
        sys, "argv",
        ["run_neuromechanist.py", "--input", str(npz), "--output", str(out), "--config", json.dumps({"max_iter": 2, "n_mix": 3})],
    )
    rn.main()
    doc = json.loads(out.read_text())
    assert doc["threads_requested"] == 4
    assert os.environ["OMP_NUM_THREADS"] == "4"
    assert os.environ["OPENBLAS_NUM_THREADS"] == "4"
    assert "threads_observed" in doc
    assert "threads_active_est" in doc
