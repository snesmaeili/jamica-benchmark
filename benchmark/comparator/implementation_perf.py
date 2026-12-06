"""Implementation perf comparison across Python & Fortran AMICA backends.

Runs configurations side-by-side on a shared PCA-projected input:
  - jamica (JAX full-batch, JAX chunked, and NumPy fallback via JAMICA_NO_JAX=1)
  - pyamica (DerAndereJohannes, PyTorch)
  - amica-python (Scott Huberty, PyTorch sklearn-style, EM + DAAREM)
  - pAMICA (SCCN, PyTorch natural-gradient EM)
  - optional: pyAMICA (neuromechanist March-2025 NumPy snapshot)
  - optional: Fortran AMICA 1.7 reference binary

Each runs in a SEPARATE subprocess with its own venv to avoid the
JAX/Torch import-order conflict and to keep peak-RSS measurements clean.
On CPU Linux hosts, every Python runner subprocess is wrapped with GNU
``/usr/bin/time -v`` (matching ``run_fortran.py``) so ``gnu_time_max_rss_gb``
is recorded uniformly across all CPU implementations.

Supports four datasets:
  --dataset mne_sample   - 60-ch EEG, ~1 min (smoke + dev)
  --dataset ds004505     - 120-ch scalp EEG (Table tennis)
  --dataset ds004504     - 19-ch eyes-closed rest
  --dataset ds004621     - 127-ch eyes-open rest

Outputs:
  results/comparison/<run_tag>/implementation_perf_<subject>.json  (aggregated)
  results/comparison/<run_tag>/<impl>_<subject>_seed{N}_result.json (per-runner)
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]  # jamica-benchmark repo root
COMPARATOR_DIR = Path(__file__).resolve().parent
RESULTS_DIR = Path(os.environ.get("AMICA_COMPARATOR_RESULTS", str(ROOT / "results" / "comparator")))
RUNNERS_DIR = COMPARATOR_DIR / "runners"

for _p in (str(ROOT), str(COMPARATOR_DIR), str(RUNNERS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _common import input_sha256, parse_gnu_time_maxrss_gb  # noqa: E402
from metrics import matched_mean_corr, matched_min_corr  # noqa: E402


def _harness_commit() -> str | None:
    """Full SHA of the benchmark harness checkout that produced this summary."""
    try:
        out = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
            capture_output=True, text=True,
        )
        return out.stdout.strip() or None
    except Exception:
        return None


def _orchestrator_run_block() -> dict:
    """Wall-clock + build identity of the orchestrator run itself."""
    from amica_python.benchmark.provenance import detect_gpu_slice, detect_ptxas_version

    return {
        "timestamp": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "hostname": platform.node(),
        "harness_commit": _harness_commit(),
        "python_version": platform.python_version(),
        "executable": sys.executable,
        "gpu_slice": detect_gpu_slice(),
        "ptxas_version": detect_ptxas_version(),
    }


# Venv pythons (portable defaults; override via env vars for cluster/site layouts, R1-20):
#   AMICA_PYTHON_VENV   — path to jamica's venv python
#   AMICA_BENCH_VENV    — path to jamica's venv dir (default $REPO_ROOT/.venv_fir_cuda129)
#   COMPETITORS_VENV    — path to competitors venv python (pyamica + scott EM/DAAREM)
#   PAMICA_VENV         — path to pAMICA py3.12 venv python
#   NEUROMECHANIST_VENV — path to the isolated pyAMICA-snapshot venv
_is_win = sys.platform == "win32"
_bench_venv_dir = Path(
    os.environ.get("AMICA_BENCH_VENV", str(ROOT / ".venv_fir_cuda129"))
)
_amica_default = (
    ROOT / ".venv311" / "Scripts" / "python.exe" if _is_win
    else _bench_venv_dir / "bin" / "python"
)
_competitors_default = (
    ROOT / ".venv_competitors" / "Scripts" / "python.exe" if _is_win
    else ROOT / ".venv_competitors" / "bin" / "python"
)
_pamica_default = (
    ROOT / ".venv_pamica" / "Scripts" / "python.exe" if _is_win
    else ROOT / ".venv_pamica" / "bin" / "python"
)
_neuromechanist_default = (
    ROOT / ".venv_neuromechanist" / "Scripts" / "python.exe" if _is_win
    else ROOT / ".venv_neuromechanist" / "bin" / "python"
)
VENV_AMICA = Path(os.environ.get("AMICA_PYTHON_VENV", str(_amica_default)))
VENV_COMPETITORS = Path(os.environ.get("COMPETITORS_VENV", str(_competitors_default)))
VENV_PAMICA = Path(os.environ.get("PAMICA_VENV", str(_pamica_default)))
VENV_NEUROMECHANIST = Path(os.environ.get("NEUROMECHANIST_VENV", str(_neuromechanist_default)))


def preprocess_bids_subject(
    dataset: str,
    subject_id: int,
    n_components: int = 64,
    duration_sec: float | None = None,
    resample_sfreq: float | None = 250.0,
    seed: int = 0,
    input_level: str = "bids",
) -> tuple[np.ndarray, dict]:
    """Mirror benchmark runner preprocessing for one BIDS subject -> (n_comp, n_samples)."""
    from amica_python.benchmark import runner as amica_runner  # type: ignore
    from sklearn.decomposition import PCA

    raw, metadata = amica_runner.load_data(
        dataset, subject_id, input_level=input_level, return_metadata=True
    )
    if duration_sec is not None or resample_sfreq is not None:
        amica_runner.apply_analysis_window(
            raw, duration_sec=duration_sec, resample_sfreq=resample_sfreq
        )
    line_freq = amica_runner.DATASET_LINE_FREQ.get(dataset, 60.0)
    raw = amica_runner.preprocess(raw, line_freq=line_freq)

    data = raw.get_data().astype(np.float64)  # (n_ch, n_samples)
    n_ch, n_samples = data.shape
    n_comp = min(n_components, n_ch)

    pca = PCA(n_components=n_comp, whiten=False, random_state=seed)
    projected = pca.fit_transform(data.T).T  # (n_comp, n_samples)

    stds = np.std(projected, axis=1, keepdims=True)
    stds[stds == 0] = 1.0
    projected = projected / stds

    meta = {
        "dataset": dataset,
        "subject": f"sub-{subject_id:02d}",
        "subject_id": int(subject_id),
        "n_channels": int(n_ch),
        "n_samples": int(n_samples),
        "n_components": int(n_comp),
        "sfreq": float(raw.info["sfreq"]),
        "line_freq": float(line_freq),
        "input_file": str(metadata.get("input_file", "")),
        "input_level": str(metadata.get("input_level", "")),
        "n_loaded_channels": int(metadata.get("n_loaded_channels", n_ch)),
    }
    return projected, meta


def preprocess_mne_sample(n_components: int = 30, seed: int = 0) -> tuple[np.ndarray, dict]:
    """Pick EEG, 1 Hz HP, average ref, then sklearn PCA -> (n_components, n_samples)."""
    import mne
    from sklearn.decomposition import PCA

    sample_path = mne.datasets.sample.data_path()
    raw_fname = sample_path / "MEG" / "sample" / "sample_audvis_raw.fif"
    raw = mne.io.read_raw_fif(raw_fname, preload=True, verbose=False)
    raw.pick_types(eeg=True, exclude="bads")
    raw.filter(1.0, None, verbose=False)
    raw.set_eeg_reference("average", verbose=False)

    data = raw.get_data().astype(np.float64)  # (n_ch, n_samples)
    n_ch, n_samples = data.shape
    n_comp = min(n_components, n_ch)

    pca = PCA(n_components=n_comp, whiten=False, random_state=seed)
    projected = pca.fit_transform(data.T).T  # (n_comp, n_samples)

    stds = np.std(projected, axis=1, keepdims=True)
    stds[stds == 0] = 1.0
    projected = projected / stds

    meta = {
        "dataset": "mne_sample_audvis",
        "n_channels": int(n_ch),
        "n_samples": int(n_samples),
        "n_components": int(n_comp),
        "sfreq": float(raw.info["sfreq"]),
        "filter_l_freq": 1.0,
        "reference": "average",
    }
    return projected, meta


def _write_json_atomic(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def run_subprocess(
    python_exe: Path,
    runner: Path,
    input_path: Path,
    output_path: Path,
    config: dict,
    env_extra: dict | None = None,
    timeout_s: float = 3600.0,
    *,
    measure_gnu_time: bool = True,
) -> dict:
    env = os.environ.copy()
    env["JAX_PLATFORMS"] = "cpu"
    if env_extra:
        env.update(env_extra)
    # Propagate the full OpenMP/BLAS thread set consistently into the child
    # process's initial environment so libgomp and AOCL-BLIS (libblis) never
    # see OMP_THREAD_LIMIT < OMP_NUM_THREADS / BLIS_NUM_THREADS (which causes
    # libblis bli_l3_decor_openmp.c to SIGABRT when T < SLURM_CPUS_PER_TASK).
    if measure_gnu_time:
        _t = env.get("AMICA_THREADS") or env.get("SLURM_CPUS_PER_TASK")
        if _t and str(_t).strip().isdigit():
            _t_str = str(_t).strip()
            for _var in (
                "OMP_NUM_THREADS",
                "OMP_THREAD_LIMIT",
                "MKL_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS",
                "BLIS_NUM_THREADS",
                "FLEXIBLAS_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
            ):
                env[_var] = _t_str

    base_cmd = [
        str(python_exe), str(runner),
        "--input", str(input_path),
        "--output", str(output_path),
        "--config", json.dumps(config),
    ]
    # Fair-comparison protocol: wrap every CPU Python runner with GNU `/usr/bin/time -v`
    # when available (run_fortran.py already wraps mpirun+amica17 internally).
    gnu_time = os.environ.get("GNU_TIME_BIN", "/usr/bin/time")
    use_gnu_time = (
        measure_gnu_time
        and runner.name != "run_fortran.py"
        and os.path.exists(gnu_time)
    )
    cmd = ([gnu_time, "-v"] if use_gnu_time else []) + base_cmd
    print(f"[orchestrator] {python_exe.name} {runner.name} {env_extra or ''}")
    t0 = time.perf_counter()
    try:
        cp = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        return {"error": "timeout", "wall_s": float(timeout_s)}
    wall = time.perf_counter() - t0

    if cp.returncode != 0:
        return {
            "error": "nonzero_exit",
            "returncode": cp.returncode,
            "stdout": cp.stdout[-2000:],
            "stderr": cp.stderr[-2000:],
            "wall_s": wall,
        }
    if not output_path.exists():
        return {
            "error": "no_output_file",
            "stdout": cp.stdout[-2000:],
            "stderr": cp.stderr[-2000:],
            "wall_s": wall,
        }
    with open(output_path, encoding="utf-8") as f:
        result = json.load(f)

    # Stamp /usr/bin/time -v max RSS and seed_used onto the on-disk JSON (R1-19 / fair protocol).
    changed = False
    if use_gnu_time and result.get("gnu_time_max_rss_gb") is None:
        gt_rss = parse_gnu_time_maxrss_gb(cp.stderr)
        if gt_rss is not None:
            result["gnu_time_max_rss_gb"] = float(gt_rss)
            changed = True
    if "seed" in config and result.get("seed_used") is None:
        result["seed_used"] = int(config["seed"])
        changed = True
    if changed:
        _write_json_atomic(output_path, result)
    return result


def _sample_std(vals: list[float]) -> float | None:
    """Unbiased sample SD (ddof=1); returns None when n < 2 (R1-14)."""
    if len(vals) < 2:
        return None
    return float(np.std(vals, ddof=1))


def _aggregate_per_impl(seed_results: list[dict]) -> dict:
    """Compute mean, unbiased sample SD (ddof=1), median, and IQR across seeds."""
    valid = [r for r in seed_results if "error" not in r]
    out: dict = {"n_seeds_ok": len(valid), "n_seeds_total": len(seed_results)}
    if not valid:
        out["error"] = "all seeds failed"
        return out
    for key in (
        "fit_time_s", "steady_iter_s", "pre_first_iter_s", "startup_overhead_s",
        "peak_rss_gb", "baseline_rss_gb", "delta_rss_gb",
        "gnu_time_max_rss_gb", "peak_vram_gb", "nvml_peak_vram_gb", "ll_final", "n_iter",
    ):
        vals = [float(r[key]) for r in valid if key in r and r[key] is not None]
        if vals:
            out[f"{key}_mean"] = float(np.mean(vals))
            out[f"{key}_std"] = _sample_std(vals)
            out[f"{key}_median"] = float(np.median(vals))
            p25, p75 = np.percentile(vals, [25, 75])
            out[f"{key}_p25"] = float(p25)
            out[f"{key}_p75"] = float(p75)
            out[f"{key}_iqr"] = float(p75 - p25)
    return out


def _build_execution_schedule(
    impl_names: list[str],
    seeds: list[int],
    *,
    order: str = "interleaved",
) -> list[tuple[str, int]]:
    """Build the (impl, seed) execution order (R1-14).

    ``"interleaved"`` alternates across implementations within each seed/round so
    node thermal or load drift does not confound one implementation against another.
    """
    if order == "interleaved":
        return [(impl, seed) for seed in seeds for impl in impl_names]
    if order == "blocked":
        return [(impl, seed) for impl in impl_names for seed in seeds]
    raise ValueError(f"Unsupported execution order {order!r}; expected 'interleaved' or 'blocked'")


def _matched_mean_corr(Wa: np.ndarray, Wb: np.ndarray) -> float:
    """Mean unsigned centered Pearson |r| after Hungarian permutation matching (R1-13)."""
    return matched_mean_corr(Wa, Wb, metric="pearson")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-iter", type=int, default=100)
    parser.add_argument("--n-components", type=int, default=30)
    parser.add_argument("--n-mix", type=int, default=3)
    parser.add_argument("--seeds", default="0",
                        help="Comma-separated seed list (e.g. '0,1,2'). Default '0' for single-seed.")
    parser.add_argument("--lrate", type=float, default=0.1)
    parser.add_argument("--skip", nargs="*", default=[],
                        help="implementations to skip (e.g. --skip pyamica_torch scott_huberty_torch)")
    parser.add_argument("--amica-device", choices=["cpu", "gpu"], default="cpu",
                        help="Device for the amica_python_jax run. 'gpu' sets JAX_PLATFORMS=cuda.")
    parser.add_argument("--competitor-device", choices=["cpu", "gpu"], default="cpu",
                        help="Device for the PyTorch competitors (pyamica, scott_huberty, pamica). "
                             "'gpu' sets TORCH_DEVICE=cuda with PyTorch's caching allocator ON so "
                             "torch.cuda.max_memory_allocated() tracks live-tensor peak alongside "
                             "max_memory_reserved() and NVML whole-GPU peak. neuromechanist and "
                             "fortran always run on CPU. Default 'cpu'.")
    parser.add_argument("--include-fortran", action="store_true",
                        help="Also run Fortran AMICA 1.7 (run_fortran.py) on the same projected input "
                             "for the CPU/RSS comparison. Requires AMICA17_BIN + mpirun (cluster only).")
    parser.add_argument("--runner-timeout", type=float, default=None,
                        help="Per-runner wall-clock cap in seconds. Default scales with --max-iter "
                             "(3600 s per 100 iterations).")
    parser.add_argument("--include-neuromechanist-snapshot", action="store_true",
                        help="Also run the March-2025 pure-NumPy snapshot of neuromechanist/pyAMICA.")
    parser.add_argument("--nvml-crosscheck", action="store_true",
                        help="On GPU runs, sample whole-GPU 'used' VRAM via NVML (framework-neutral "
                             "cross-check incl. CUDA-context floor). Valid on a dedicated GPU.")
    parser.add_argument("--agreement-mode", action="store_true",
                        help="Decision 3: start every implementation that supports shared init from "
                             "the identical initial W_0 = I (fix_init=True / w_init=I). Off by "
                             "default so speed sweeps keep native initialization.")
    parser.add_argument("--execution-order", choices=["interleaved", "blocked"], default="interleaved",
                        help="R1-14: 'interleaved' alternates implementations per seed/round to "
                             "mitigate thermal/load drift; 'blocked' runs all seeds of each impl "
                             "consecutively. Default 'interleaved'.")
    parser.add_argument("--amica-chunk-size", default="auto",
                        help="chunk_size for amica_python_jax_chunked ('auto' or int). Default 'auto'.")
    parser.add_argument("--include-mixed", action="store_true",
                        help="Include mixed-precision jamica JAX variant (amica_python_jax_mixed, dtype='mixed') "
                             "alongside float64 jamica in the same study directory.")
    parser.add_argument("--include-numpy-mixed", action="store_true",
                        help="Include mixed-precision jamica NumPy variant (amica_python_numpy_mixed, "
                             "JAMICA_NO_JAX=1, dtype='mixed') alongside float64 NumPy.")
    parser.add_argument("--include-mne-ica", action="store_true",
                        help="Include MNE Picard, Extended Infomax, and FastICA (real-EEG settings, "
                             "run to convergence) on the same recording and CPU slot layout.")
    parser.add_argument("--dataset",
                        choices=["mne_sample", "ds004505", "ds004504", "ds004621"],
                        default="mne_sample")
    parser.add_argument("--subject", type=int, default=4,
                        help="BIDS subject id (ignored for mne_sample)")
    parser.add_argument("--input-level", choices=["bids", "merged"], default="bids")
    parser.add_argument("--duration-sec", type=float, default=None,
                        help="Optional crop of BIDS input to first N seconds")
    parser.add_argument("--resample-sfreq", type=float, default=250.0)
    parser.add_argument("--out-tag", default=None)
    parser.add_argument("--cached-input", type=Path, default=None,
                        help="Pre-built PCA-projected .npz (skips MNE/PCA preprocessing in packed-node workers).")
    parser.add_argument("--prepare-only", action="store_true",
                        help="Preprocess and write input_<subject>.npz then exit (for packed-node batches).")
    parser.add_argument("--no-summary", action="store_true",
                        help="Skip writing implementation_perf_<subject>.json (avoids races across packed workers).")
    args = parser.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    if not seeds:
        raise SystemExit("--seeds must contain at least one integer")

    if args.out_tag:
        run_tag = args.out_tag
    elif args.dataset != "mne_sample":
        run_tag = f"{args.dataset}_sub-{args.subject:02d}"
    else:
        run_tag = "mne_sample"
    run_dir = RESULTS_DIR / run_tag
    run_dir.mkdir(parents=True, exist_ok=True)

    # 1. Build or load the shared input (PCA seed = first seed for determinism)
    subject_tag = f"sub-{args.subject:02d}" if args.dataset != "mne_sample" else "mne_sample"
    if args.cached_input is not None:
        input_path = Path(args.cached_input)
        with np.load(input_path) as z:
            X = np.asarray(z["X"], dtype=np.float64)
            meta = {
                "dataset": args.dataset,
                "subject": subject_tag,
                "n_components": int(X.shape[0]),
                "n_samples": int(X.shape[1]),
                "sfreq": float(z["sfreq"]) if "sfreq" in z.files else float(args.resample_sfreq),
            }
        meta_sidecar = input_path.with_suffix(".meta.json")
        if meta_sidecar.exists():
            try:
                meta.update(json.loads(meta_sidecar.read_text(encoding="utf-8")))
            except Exception:
                pass
        meta["input_sha256"] = input_sha256(X)
        print(f"[orchestrator] loaded cached input {input_path} X={X.shape}, sha256={meta['input_sha256'][:12]}...")
    else:
        if args.dataset != "mne_sample":
            print(f"[orchestrator] preprocessing {args.dataset} sub-{args.subject:02d} "
                  f"(n_comp={args.n_components}, resample={args.resample_sfreq} Hz, PCA seed={seeds[0]})...")
            X, meta = preprocess_bids_subject(
                dataset=args.dataset,
                subject_id=args.subject,
                n_components=args.n_components,
                duration_sec=args.duration_sec,
                resample_sfreq=args.resample_sfreq,
                seed=seeds[0],
                input_level=args.input_level,
            )
        else:
            print(f"[orchestrator] preprocessing MNE sample (n_comp={args.n_components}, PCA seed={seeds[0]})...")
            X, meta = preprocess_mne_sample(n_components=args.n_components, seed=seeds[0])

        meta["input_sha256"] = input_sha256(X)
        input_path = run_dir / f"input_{subject_tag}.npz"
        tmp_npz = run_dir / f".input_{subject_tag}.{os.getpid()}.npz"
        np.savez(tmp_npz, X=X, **{k: v for k, v in meta.items() if isinstance(v, (int, float))})
        os.replace(tmp_npz, input_path)
        _write_json_atomic(input_path.with_suffix(".meta.json"), meta)
        print(f"[orchestrator]   X={X.shape}, sfreq={meta['sfreq']} Hz, sha256={meta['input_sha256'][:12]}...")

    if args.prepare_only:
        print(f"[orchestrator] prepare-only complete -> {input_path}")
        return

    runner_timeout = (args.runner_timeout if args.runner_timeout is not None
                      else 3600.0 * max(1.0, args.max_iter / 100.0))
    print(f"[orchestrator]   per-runner timeout {runner_timeout:.0f}s  order={args.execution_order}  "
          f"agreement_mode={args.agreement_mode}")

    base_cfg = dict(
        max_iter=args.max_iter,
        n_mix=args.n_mix,
        lrate=args.lrate,
        do_newton=True,
        shared_init=bool(args.agreement_mode),
    )

    _amica_env: dict = {}
    if args.amica_device == "gpu":
        _amica_env = {"JAX_PLATFORMS": "cuda", "XLA_PYTHON_CLIENT_PREALLOCATE": "false"}
    _torch_env: dict = {}
    if args.competitor_device == "gpu":
        _torch_env = {"TORCH_DEVICE": "cuda"}
    if args.nvml_crosscheck:
        _amica_env["AMICA_NVML_CROSSCHECK"] = "1"
        _torch_env["AMICA_NVML_CROSSCHECK"] = "1"
    _amica_src = os.environ.get("AMICA_SRC")
    if _amica_src:
        _existing = os.environ.get("PYTHONPATH", "")
        _amica_env["PYTHONPATH"] = (
            f"{_amica_src}{os.pathsep}{_existing}" if _existing else _amica_src
        )

    _amica_fb_env = dict(_amica_env) or None
    _amica_chunked_env = dict(_amica_env)
    _amica_chunked_env["AMICA_CHUNK_SIZE"] = str(args.amica_chunk_size)
    _amica_mixed_env = dict(_amica_chunked_env)
    _amica_mixed_env["AMICA_DTYPE"] = "mixed"
    _amica_mixed_env["AMICA_IMPL_NAME"] = "amica_python_jax_mixed"
    _amica_numpy_env = dict(_amica_env)
    _amica_numpy_env["JAMICA_NO_JAX"] = "1"
    _amica_numpy_env["JAX_PLATFORMS"] = "cpu"
    _amica_numpy_env["AMICA_CHUNK_SIZE"] = str(args.amica_chunk_size)
    _amica_numpy_mixed_env = dict(_amica_numpy_env)
    _amica_numpy_mixed_env["AMICA_DTYPE"] = "mixed"
    _amica_numpy_mixed_env["AMICA_IMPL_NAME"] = "amica_python_numpy_mixed"
    _torch_daarem_env = dict(_torch_env or {}, AMICA_SCOTT_OPTIMIZER="daarem")
    _torch_env = _torch_env or None

    runs = [
        ("amica_python_jax",           VENV_AMICA,        RUNNERS_DIR / "run_amica_python.py",   _amica_fb_env,      args.amica_device == "cpu"),
        ("amica_python_jax_chunked",   VENV_AMICA,        RUNNERS_DIR / "run_amica_python.py",   _amica_chunked_env, args.amica_device == "cpu"),
        ("amica_python_numpy",         VENV_AMICA,        RUNNERS_DIR / "run_amica_python.py",   _amica_numpy_env,   True),
        ("pyamica_torch",              VENV_COMPETITORS,  RUNNERS_DIR / "run_pyamica.py",        _torch_env,         args.competitor_device == "cpu"),
        ("scott_huberty_torch",        VENV_COMPETITORS,  RUNNERS_DIR / "run_scott_huberty.py",  _torch_env,         args.competitor_device == "cpu"),
        ("scott_huberty_torch_daarem", VENV_COMPETITORS,  RUNNERS_DIR / "run_scott_huberty.py",  _torch_daarem_env,  args.competitor_device == "cpu"),
        ("pamica_torch",               VENV_PAMICA,       RUNNERS_DIR / "run_pamica.py",         _torch_env,         args.competitor_device == "cpu"),
    ]
    if args.include_mixed:
        runs.insert(
            2,
            ("amica_python_jax_mixed", VENV_AMICA, RUNNERS_DIR / "run_amica_python.py", _amica_mixed_env, args.amica_device == "cpu"),
        )
    if args.include_numpy_mixed:
        runs.append(
            ("amica_python_numpy_mixed", VENV_AMICA, RUNNERS_DIR / "run_amica_python.py", _amica_numpy_mixed_env, True)
        )
    if args.include_mne_ica:
        for _m in ("picard", "infomax", "fastica"):
            runs.append(
                (f"mne_{_m}", VENV_AMICA, RUNNERS_DIR / "run_mne_ica.py", {"AMICA_MNE_METHOD": _m}, True)
            )
    if args.include_neuromechanist_snapshot:
        runs.append(
            ("neuromechanist_numpy", VENV_NEUROMECHANIST, RUNNERS_DIR / "run_neuromechanist.py", None, True)
        )
    if args.include_fortran:
        runs.append(
            ("fortran_amica17",      VENV_AMICA,          RUNNERS_DIR / "run_fortran.py",        None, True)
        )

    # Filter skipped / missing venvs upfront so interleaved schedule only runs valid arms.
    summary: dict = {
        "_run": _orchestrator_run_block(),
        "meta": meta,
        "config": base_cfg,
        "seeds": seeds,
        "execution_order": args.execution_order,
        "agreement_mode": bool(args.agreement_mode),
        "gpu_speed_metric": (
            "steady_iter_s_and_iter_budget_slope"
            if (args.amica_device == "gpu" or args.competitor_device == "gpu")
            else None
        ),
        "fit_time_s_label": (
            "total_fit_time_includes_jax_compilation"
            if (args.amica_device == "gpu" or args.competitor_device == "gpu")
            else "total_fit_time"
        ),
        "results": {},
        "aggregated": {},
        "pairwise_W_correlation": {},
        "pairwise_W_min_correlation": {},
    }

    active_runs: dict[str, tuple[Path, Path, dict | None, bool]] = {}
    active_names: list[str] = []
    for name, py, runner, env_extra, is_cpu in runs:
        if name in args.skip:
            print(f"[orchestrator] SKIPPING {name}")
            continue
        if not py.exists():
            summary["results"][name] = [{"error": f"venv python not found at {py}"}]
            summary["aggregated"][name] = _aggregate_per_impl(summary["results"][name])
            print(f"[orchestrator] FAIL {name}: venv python missing at {py}")
            continue
        active_runs[name] = (py, runner, env_extra, is_cpu)
        active_names.append(name)
        summary["results"][name] = []

    schedule = _build_execution_schedule(active_names, seeds, order=args.execution_order)
    for name, seed in schedule:
        py, runner, env_extra, is_cpu = active_runs[name]
        cfg_seeded = dict(base_cfg, seed=seed)
        if name in ("amica_python_jax_mixed", "amica_python_numpy_mixed"):
            cfg_seeded["dtype"] = "mixed"
        if name.startswith("mne_"):
            cfg_seeded["mne_method"] = name[len("mne_"):]
            cfg_seeded["mne_max_iter"] = 5000
        out_json = run_dir / f"{name}_{subject_tag}_seed{seed}_result.json"
        if out_json.exists():
            out_json.unlink()
        print(f"[orchestrator] {name} seed={seed} ...")
        result = run_subprocess(
            py, runner, input_path, out_json, cfg_seeded, env_extra,
            timeout_s=runner_timeout,
            measure_gnu_time=is_cpu,
        )
        result["seed_used"] = seed
        summary["results"][name].append(result)

    for name in active_names:
        summary["aggregated"][name] = _aggregate_per_impl(summary["results"][name])

    # 4. Per-impl aggregated table
    print()
    print(f"{'impl':<26} {'time s':>9} {'peak GB':>9} {'gtime GB':>9} "
          f"{'vram GB':>9} {'nvml GB':>9} {'iters':>7}")
    print("-" * 86)
    for name, agg in summary["aggregated"].items():
        if agg.get("error"):
            print(f"{name:<26} {'(all seeds failed)':>18}")
            continue
        t = f"{agg.get('fit_time_s_mean', 0):.2f}"
        r = f"{agg.get('peak_rss_gb_mean', 0):.2f}"
        gt = f"{agg['gnu_time_max_rss_gb_mean']:.2f}" if agg.get("gnu_time_max_rss_gb_mean") is not None else "-"
        v = f"{agg['peak_vram_gb_mean']:.2f}" if agg.get("peak_vram_gb_mean") is not None else "-"
        nv = f"{agg['nvml_peak_vram_gb_mean']:.2f}" if agg.get("nvml_peak_vram_gb_mean") is not None else "-"
        it = f"{agg.get('n_iter_mean', 0):.0f}"
        print(f"{name:<26} {t:>9} {r:>9} {gt:>9} {v:>9} {nv:>9} {it:>7}")

    # 5. Pairwise W correlations per seed (centered Pearson |r|, R1-13 & ddof=1, R1-14)
    impl_names = sorted(summary["results"].keys())
    if len(impl_names) >= 2:
        print()
        print("Pairwise W correlation (Hungarian-matched centered Pearson |r|), per seed:")
        for i, a in enumerate(impl_names):
            for b in impl_names[i + 1:]:
                pair_key = f"{a}__vs__{b}"
                per_seed_mean: dict = {}
                per_seed_min: dict = {}
                a_by_seed = {
                    r.get("seed_used", idx): r
                    for idx, r in enumerate(summary["results"].get(a) or [])
                }
                b_by_seed = {
                    r.get("seed_used", idx): r
                    for idx, r in enumerate(summary["results"].get(b) or [])
                }
                for seed in sorted(set(a_by_seed) & set(b_by_seed)):
                    ar, br = a_by_seed[seed], b_by_seed[seed]
                    if ar.get("error") or br.get("error"):
                        continue
                    if not ar.get("W") or not br.get("W"):
                        continue
                    Wa = np.asarray(ar["W"], dtype=float)
                    Wb = np.asarray(br["W"], dtype=float)
                    per_seed_mean[f"seed_{seed}"] = matched_mean_corr(Wa, Wb, metric="pearson")
                    per_seed_min[f"seed_{seed}"] = matched_min_corr(Wa, Wb, metric="pearson")
                if per_seed_mean:
                    vals = list(per_seed_mean.values())
                    per_seed_mean["mean"] = float(np.mean(vals))
                    per_seed_mean["std"] = _sample_std(vals)
                    min_vals = list(per_seed_min.values())
                    per_seed_min["mean"] = float(np.mean(min_vals))
                    per_seed_min["std"] = _sample_std(min_vals)
                summary["pairwise_W_correlation"][pair_key] = per_seed_mean
                summary["pairwise_W_min_correlation"][pair_key] = per_seed_min
                if per_seed_mean:
                    sd_txt = f"±{per_seed_mean['std']:.3f}" if per_seed_mean["std"] is not None else "n=1"
                    print(f"  {a:<26} vs {b:<26}  mean|r|={per_seed_mean['mean']:.3f} ({sd_txt}) "
                          f"min|r|={per_seed_min['mean']:.3f}")

    if not args.no_summary:
        out = run_dir / f"implementation_perf_{subject_tag}.json"
        _write_json_atomic(out, summary)
        print(f"\n[orchestrator] aggregated -> {out}")


if __name__ == "__main__":
    main()
