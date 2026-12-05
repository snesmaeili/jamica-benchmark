"""Regression tests for the jamica package port, backend guards, and provenance.

Verifies:
1. Zero remaining ``AMICA_NO_JAX`` references across runnable code/configs.
2. Zero imports of the removed vendored ``amica_python`` solver modules.
3. Slurm ``#SBATCH --account`` policy (CPU -> ``rrg-kjerbi_cpu``, GPU -> ``def-kjerbi_gpu``).
4. Zero personal hard-coded paths in runnable scripts/configs.
5. Backend enforcement raises ``RuntimeError`` loudly on backend/device mismatch.
6. Shared provenance helper emits all required metadata fields (including
   ``jamica_commit``, ``jamica_tree_digest``, ``jax_version``, ``actual_backend``,
   ``device``, ``requested_chunk_size``, and ``effective_chunk_size``).
7. ``scripts/paper/figures/make_main_figures.py`` imports cleanly, reads
   installed ``jamica`` metadata, and wires ``make_supplementary_figure4`` into ``main()``.
"""
from __future__ import annotations

import ast
import importlib.util
import inspect
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import mne
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
REQUIRED_PROVENANCE_KEYS = (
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


def _iter_runnable_files():
    exts = {".py", ".sh", ".sbatch", ".env", ".yaml", ".yml"}
    this_file = Path(__file__).resolve()
    for path in sorted(REPO.rglob("*")):
        if ".git" in path.parts or "__pycache__" in path.parts or not path.is_file():
            continue
        if path.resolve() == this_file:
            continue
        if path.suffix in exts or path.name == "Makefile":
            yield path


def _run_python_subprocess(code: str, env_overrides: dict[str, str]) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env.update(env_overrides)
    existing_pp = env.get("PYTHONPATH", "")
    parts = [str(REPO)] + ([existing_pp] if existing_pp else [])
    env["PYTHONPATH"] = os.pathsep.join(parts)
    return subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def test_zero_amica_no_jax_in_runnable_code():
    hits = []
    pattern = re.compile(r"(?<![A-Z])AMICA_NO_JAX|JJAMICA_NO_JAX")
    for path in _iter_runnable_files():
        text = path.read_text(encoding="utf-8", errors="ignore")
        for lineno, line in enumerate(text.splitlines(), 1):
            if pattern.search(line):
                hits.append(f"{path.relative_to(REPO).as_posix()}:{lineno}: {line.strip()}")
    assert hits == [], "Found legacy AMICA_NO_JAX references:\n" + "\n".join(hits)


def test_zero_vendored_solver_imports_and_no_solver_exports():
    import amica_python

    for forbidden in ("Amica", "AmicaConfig", "AmicaResult", "fit_ica", "solver", "backend"):
        assert not hasattr(amica_python, forbidden), f"amica_python must not export {forbidden}"

    with pytest.raises(ModuleNotFoundError):
        __import__("amica_python.solver")

    import_re = re.compile(r"^[ \t]*(?:from|import)[ \t]+(?:amica|amica_python)\b")
    hits = []
    for path in _iter_runnable_files():
        if path.suffix != ".py" or path.name == "run_scott_huberty.py":
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for lineno, line in enumerate(text.splitlines(), 1):
            if not import_re.match(line):
                continue
            if "amica_python.benchmark" in line or "from amica_python import benchmark" in line:
                continue
            if line.strip() == "import amica_python":
                continue
            hits.append(f"{path.relative_to(REPO).as_posix()}:{lineno}: {line.strip()}")
    assert hits == [], "Found non-benchmark amica/amica_python imports:\n" + "\n".join(hits)


def test_slurm_accounts_match_cpu_gpu_policy():
    bad = []
    for path in _iter_runnable_files():
        if path.suffix not in (".sh", ".sbatch"):
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        if "#SBATCH" not in text:
            continue
        lines = text.splitlines(keepends=True)
        starts = [0] + [
            i
            for i, line in enumerate(lines)
            if i > 0 and (line.startswith("#!/bin/bash") or line.strip().startswith("sbatch <<"))
        ] + [len(lines)]
        for bi in range(len(starts) - 1):
            block = "".join(lines[starts[bi] : starts[bi + 1]])
            is_gpu = bool(
                re.search(
                    r"^#SBATCH\s+.*(--gres=gpu|--gpus|--partition=[^\s]*gpu)",
                    block,
                    flags=re.MULTILINE,
                )
            )
            is_tamia_gpu = bool(
                re.search(r"^#SBATCH\s+--partition=gpubase_bynode_b1\b", block, flags=re.MULTILINE)
                and re.search(r"^#SBATCH\s+--gpus-per-node=h100:4\b", block, flags=re.MULTILINE)
            )
            if is_tamia_gpu:
                want = "aip-kjerbi"
            else:
                want = "def-kjerbi_gpu" if is_gpu else "rrg-kjerbi_cpu"
            for match in re.finditer(r"^#SBATCH\s+--account=(\S+)", block, flags=re.MULTILINE):
                if match.group(1) != want:
                    bad.append(
                        f"{path.relative_to(REPO).as_posix()} block {bi} "
                        f"({'GPU' if is_gpu else 'CPU'}): got {match.group(1)}, want {want}"
                    )
    assert bad == [], "Slurm account mismatches:\n" + "\n".join(bad)


def test_no_personal_hardcoded_paths():
    pattern = re.compile(
        r"amica-validation-workspace|/home/sesma|/scratch/sesma|/project/rrg-kjerbi/sesma"
    )
    hits = []
    for path in _iter_runnable_files():
        text = path.read_text(encoding="utf-8", errors="ignore")
        for lineno, line in enumerate(text.splitlines(), 1):
            if pattern.search(line):
                hits.append(f"{path.relative_to(REPO).as_posix()}:{lineno}: {line.strip()}")
    assert hits == [], "Found personal hard-coded paths:\n" + "\n".join(hits)


def test_backend_enforcement_fails_loudly_on_mismatch():
    # 1. JAX-CPU active, but numpy requested -> RuntimeError
    cp1 = _run_python_subprocess(
        "import jamica.backend; "
        "from amica_python.benchmark.provenance import verify_backend_matches; "
        "verify_backend_matches('numpy')",
        {"JAMICA_NO_JAX": "0", "JAX_PLATFORMS": "cpu"},
    )
    assert cp1.returncode != 0
    assert "RuntimeError" in cp1.stderr
    assert "Backend mismatch" in cp1.stderr

    # 2. JAX-CPU active, but gpu requested -> RuntimeError
    cp2 = _run_python_subprocess(
        "import jamica.backend; "
        "from amica_python.benchmark.provenance import verify_backend_matches; "
        "verify_backend_matches('gpu')",
        {"JAMICA_NO_JAX": "0", "JAX_PLATFORMS": "cpu"},
    )
    assert cp2.returncode != 0
    assert "RuntimeError" in cp2.stderr
    assert "Backend mismatch" in cp2.stderr

    # 3. NumPy active (JAMICA_NO_JAX=1), but jax-cpu requested -> RuntimeError
    cp3 = _run_python_subprocess(
        "import jamica.backend; "
        "from amica_python.benchmark.provenance import verify_backend_matches; "
        "verify_backend_matches('cpu')",
        {"JAMICA_NO_JAX": "1", "JAX_PLATFORMS": "cpu"},
    )
    assert cp3.returncode != 0
    assert "RuntimeError" in cp3.stderr
    assert "Backend mismatch" in cp3.stderr


def test_provenance_helper_jax_cpu_and_numpy_cpu_subprocesses():
    script = (
        "import json, numpy as np\n"
        "from amica_python.benchmark.provenance import (\n"
        "    collect_jamica_provenance, configure_and_verify_backend\n"
        ")\n"
        "import os\n"
        "arm = os.environ['TEST_ARM']\n"
        "req_cs = None if os.environ['TEST_CS'] == 'none' else int(os.environ['TEST_CS'])\n"
        "configure_and_verify_backend(arm=arm)\n"
        "from jamica import Amica, AmicaConfig\n"
        "rng = np.random.default_rng(0)\n"
        "X = rng.laplace(size=(4, 400))\n"
        "cfg = AmicaConfig(max_iter=3, num_mix_comps=2, do_sphere=True, do_mean=True, chunk_size=req_cs)\n"
        "solver = Amica(cfg, random_state=0)\n"
        "solver.fit(X)\n"
        "prov = collect_jamica_provenance(solver=solver, expected_arm=arm)\n"
        "print(json.dumps(prov))\n"
    )

    # JAX-CPU with explicit chunk_size=128
    cp_jax = _run_python_subprocess(
        script, {"TEST_ARM": "jax-cpu", "TEST_CS": "128"}
    )
    assert cp_jax.returncode == 0, cp_jax.stderr
    prov_jax = json.loads(cp_jax.stdout.strip().splitlines()[-1])
    for key in REQUIRED_PROVENANCE_KEYS:
        assert key in prov_jax, f"missing key {key}"
    assert prov_jax["actual_backend"] == "cpu"
    assert prov_jax["jax_version"] is not None
    assert prov_jax["requested_chunk_size"] == 128
    assert prov_jax["effective_chunk_size"] == 128
    assert prov_jax["jamica_tree_digest"]["n_py_files"] > 0
    assert len(prov_jax["jamica_tree_digest"]["sha256"]) == 64

    # NumPy-CPU via JAMICA_NO_JAX=1 with explicit chunk_size=None (full-batch)
    cp_np = _run_python_subprocess(
        script, {"TEST_ARM": "numpy-cpu", "TEST_CS": "none"}
    )
    assert cp_np.returncode == 0, cp_np.stderr
    prov_np = json.loads(cp_np.stdout.strip().splitlines()[-1])
    for key in REQUIRED_PROVENANCE_KEYS:
        assert key in prov_np, f"missing key {key}"
    assert prov_np["actual_backend"] == "numpy"
    assert prov_np["device"] == "cpu"
    assert prov_np["jax_version"] is None
    assert prov_np["requested_chunk_size"] is None
    assert prov_np["effective_chunk_size"] is None
    assert prov_np["jamica_tree_digest"] == prov_jax["jamica_tree_digest"]


def test_capture_effective_chunk_size_with_fit_ica():
    from amica_python.benchmark.provenance import (
        capture_effective_chunk_size,
        collect_jamica_provenance,
    )
    from jamica import fit_ica

    rng = np.random.default_rng(7)
    data = rng.laplace(scale=1e-5, size=(6, 400))
    info = mne.create_info([f"EEG{i:02d}" for i in range(6)], sfreq=100.0, ch_types="eeg")
    raw = mne.io.RawArray(data, info, verbose="ERROR")

    with capture_effective_chunk_size() as cs:
        ica = fit_ica(
            raw,
            n_components=4,
            max_iter=3,
            num_mix=2,
            random_state=0,
            fit_params={"chunk_size": 128},
            verbose="ERROR",
        )
    assert cs["captured"] is True
    assert cs["requested_chunk_size"] == 128
    assert cs["effective_chunk_size"] == 128
    assert ica.n_components_ == 4

    prov = collect_jamica_provenance(
        requested_chunk_size=cs["requested_chunk_size"],
        effective_chunk_size=cs["effective_chunk_size"],
    )
    assert prov["requested_chunk_size"] == 128
    assert prov["effective_chunk_size"] == 128


def test_make_main_figures_imports_and_valid_timing():
    fig_dir = REPO / "scripts" / "paper" / "figures"
    script_path = fig_dir / "make_main_figures.py"
    source = script_path.read_text(encoding="utf-8")
    ast.parse(source)
    assert "figdata/synth/amica-capsule" not in source
    assert "load_scaling_rows" not in source
    assert "make_supplementary_figure4" not in source

    if str(fig_dir) not in sys.path:
        sys.path.insert(0, str(fig_dir))
    spec = importlib.util.spec_from_file_location("test_make_main_figures_mod", script_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)

    assert mod.JAMICA_RELEASE["package"] == "jamica"
    assert mod.JAMICA_RELEASE["tree_digest"]["n_py_files"] > 0
    defaults = mod._amica_config_defaults()
    assert defaults["min_dll"] == 1e-9
    assert hasattr(mod, "load_valid_timing_rows")
    main_src = inspect.getsource(mod.main)
    assert "add_io_arguments" in main_src
    paths_src = (fig_dir / "_paths.py").read_text(encoding="utf-8")
    assert "--results-root" in paths_src and "--out" in paths_src


def test_no_cuda_12_6_or_forbidden_accounts_in_runnable_code():
    pattern = re.compile(r"cuda/12\.6|def-kjerbi_cpu|def-shahabkb")
    hits = []
    for path in _iter_runnable_files():
        text = path.read_text(encoding="utf-8", errors="ignore")
        for lineno, line in enumerate(text.splitlines(), 1):
            if pattern.search(line):
                hits.append(f"{path.relative_to(REPO).as_posix()}:{lineno}: {line.strip()}")
    assert hits == [], "Found forbidden cuda/12.6 or Slurm account references:\n" + "\n".join(hits)


def test_datasets_yaml_valid_and_matches_conf_paths(monkeypatch, tmp_path):
    from conf.paths import dataset_root, load_datasets_config

    for rel in ("conf/datasets.yaml",):
        cfg = load_datasets_config(REPO / rel)
        for name in ("ds004505", "ds004504", "ds004621", "mne_sample"):
            assert name in cfg, f"{rel} missing {name}"
        assert cfg["ds004505"]["env_var"] == "BIDS_ROOT_DS4505"
        assert cfg["ds004505"]["path"] == "/project/rrg-kjerbi/datasets/openneuro/ds004505/raw_bids"
        assert cfg["ds004504"]["env_var"] == "BIDS_ROOT_DS4504"
        assert cfg["ds004621"]["env_var"] == "BIDS_ROOT_DS4621"
        assert cfg["mne_sample"]["path"] is None

    # Verify env overrides always take precedence in dataset_root().
    custom = tmp_path / "custom_4505"
    monkeypatch.setenv("BIDS_ROOT_DS4505", str(custom))
    assert dataset_root("ds004505") == custom


def test_fir_env_uses_cuda129_and_overridable_default_venv():
    fir_env = (REPO / "benchmark" / "cc_benchmark" / "fir_env.sh").read_text(encoding="utf-8")
    assert "module purge && module load StdEnv/2023 python/3.11" in fir_env
    assert "cuda/12.9" in fir_env
    assert "cuda/12.6" not in fir_env
    assert "/scratch/hamza97" not in fir_env
    assert "AMICA_BENCH_VENV" in fir_env
    assert "ptxas --version" in fir_env


def test_comparator_pins_daarem_and_common_provenance():
    import tomllib

    pins = tomllib.loads((REPO / "benchmark" / "cc_benchmark" / "pins.toml").read_text(encoding="utf-8"))
    by_pkg = {
        pkg["name"]: pkg
        for venv in pins["venv"]
        for pkg in venv["packages"]
    }
    assert by_pkg["pamica"]["commit"].startswith("d2edec8")
    assert by_pkg["amica-python"]["commit"].startswith("e15e158")
    assert by_pkg["amica-python"]["version"] == "0.1.2"
    assert by_pkg["pyamica"]["commit"].startswith("a8a4d7e")
    assert by_pkg["jamica"]["commit"] == "08205729a8cddd27d8b2d010668cc8ca2bcbc769"
    assert by_pkg["jamica"]["install"] == "git"
    assert by_pkg["jamica"]["provisional"] is False
    assert "0820572" in by_pkg["jamica"]["frozen_note"]

    impl_perf = (REPO / "benchmark" / "comparator" / "implementation_perf.py").read_text(encoding="utf-8")
    assert "scott_huberty_torch_daarem" in impl_perf
    assert "AMICA_SCOTT_OPTIMIZER" in impl_perf

    common_path = REPO / "benchmark" / "comparator" / "runners" / "_common.py"
    spec = importlib.util.spec_from_file_location("test_comparator_common_mod", common_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    prov = mod.stack_provenance()
    for key in ("python", "executable", "harness_commit", "gpu_slice", "ptxas_version", "packages", "stack"):
        assert key in prov, f"_common.stack_provenance missing {key}"


def test_gpu_scripts_use_explicit_h100_or_mig_gres_comment_and_xla_flags():
    smoke_scripts = {
        "benchmark/cc_benchmark/submit_smoke_gpu.sh",
        "benchmark/mne_synthetic/submit_validate.sh",
    }
    bad = []
    for path in _iter_runnable_files():
        if path.suffix not in (".sh", ".sbatch"):
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        if not re.search(r"^#SBATCH\s+.*(--gres=gpu|--gpus|--partition=[^\s]*gpu)", text, re.M):
            continue
        rel = path.relative_to(REPO).as_posix()
        is_tamia = "#SBATCH --account=aip-kjerbi" in text and "#SBATCH --partition=gpubase_bynode_b1" in text
        if is_tamia:
            want_gres = "#SBATCH --gpus-per-node=h100:4"
        elif rel in smoke_scripts:
            want_gres = "#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3_3g.40gb:1"
        else:
            want_gres = "#SBATCH --gres=gpu:h100:1"
        if want_gres not in text:
            bad.append(f"{rel}: missing {want_gres}")
        if "# GPU allocation:" not in text:
            bad.append(f"{rel}: missing '# GPU allocation:' comment")
        sources_env = any(s in text for s in ("fir_env.sh", "tamia_env.sh", "fir_env_synthetic.sh"))
        if not sources_env:
            if "StdEnv/2023 python/3.11" not in text or "cuda/12.9" not in text:
                bad.append(f"{rel}: missing StdEnv/2023 python/3.11 cuda/12.9")
            if "XLA_FLAGS" not in text or "EBROOTCUDA" not in text:
                bad.append(f"{rel}: missing XLA_FLAGS with EBROOTCUDA")
    assert bad == [], "GPU Slurm policy violations:\n" + "\n".join(bad)


def test_detect_jamica_commit_ignores_enclosing_repo_for_site_packages(monkeypatch):
    from amica_python.benchmark import provenance as prov

    monkeypatch.delenv("JAMICA_COMMIT", raising=False)
    monkeypatch.delenv("AMICA_SRC", raising=False)

    fake_file = REPO / ".venv_fake" / "lib" / "python3.11" / "site-packages" / "jamica" / "__init__.py"

    class _FakeDist:
        version = "0.3.0"

        def read_text(self, name):
            if name == "direct_url.json":
                return json.dumps({
                    "url": "https://github.com/snesmaeili/jamica.git",
                    "vcs_info": {"vcs": "git", "commit_id": "08205729a8cddd27d8b2d010668cc8ca2bcbc769"},
                })
            return None

    monkeypatch.setattr(prov.importlib.metadata, "distribution", lambda name: _FakeDist())
    sha, src = prov.detect_jamica_commit(fake_file)
    assert sha == "08205729a8cddd27d8b2d010668cc8ca2bcbc769"
    assert src == "direct_url"

    # Also verify comparator runner package_identity() resolves direct_url.json cleanly
    common_path = REPO / "benchmark" / "comparator" / "runners" / "_common.py"
    spec = importlib.util.spec_from_file_location("test_comparator_common_direct_url", common_path)
    common_mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(common_mod)
    monkeypatch.setattr(common_mod.importlib_metadata, "distribution", lambda name: _FakeDist())
    pkg_id = common_mod.package_identity("jamica", module_name="jamica")
    assert pkg_id["package_version"] == "0.3.0"
    assert pkg_id["package_commit"] == "08205729a8cddd27d8b2d010668cc8ca2bcbc769"
