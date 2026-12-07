#!/usr/bin/env python3
"""All-implementation block-size / iteration-budget sweep on matched hardware (D3 / R1-04).

One invocation = one subject on one device. The recording is preprocessed once
with the comparator pipeline (BIDS load, analysis window / resample, 1-100 Hz plus
mains notch, PCA to --n-components, unit variance per component), cached atomically
under ``<out-root>/inputs/`` keyed by ``(dataset, subject, n_components, sfreq,
input_level, seed)`` with sidecar metadata validation (R1-22), and every requested
``(impl, chunk, max_iter)`` cell is then fitted in a fresh subprocess through the
comparator runners with early stopping disabled (``AMICA_DISABLE_EARLYSTOP=1``)
and matched ``AMICA_THREADS``.

NEVER reuses archived Narval/Trillium competitor rows: all implementations run
on the exact same ``fir`` hardware, locked stack (``pins.toml``), and thread count.

Layout:
    <out-root>/inputs/input_<dataset>_<subj>_c<C>_sr<sfreq>_<level>_s<seed>.npz
    <out-root>/<device>/c<chunk>_i<iter>_r<rep>/<key>_<subj>_seed<seed>_result.json
    <out-root>/<device>/manifest_<subj>.json
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
COMPARATOR = REPO_ROOT / "benchmark" / "comparator"
RUNNERS = COMPARATOR / "runners"
for p in (str(REPO_ROOT), str(COMPARATOR), str(RUNNERS)):
    if p not in sys.path:
        sys.path.insert(0, p)

import implementation_perf as ip  # noqa: E402
from _common import input_sha256, resolve_amica_threads  # noqa: E402

FULL = "full"
AUTO = "auto"

DEFAULT_CPU_IMPLS = ("jamica", "jamica_mixed", "jamica_numpy", "jamica_numpy_mixed", "pamica", "pyamica", "scott_huberty", "scott_huberty_daarem", "fortran")
DEFAULT_GPU_IMPLS = ("jamica", "jamica_mixed", "pamica", "pyamica", "scott_huberty", "scott_huberty_daarem")


def _parse_chunks(spec: str) -> list[int | str]:
    out: list[int | str] = []
    for tok in spec.split(","):
        tok = tok.strip().lower()
        if not tok:
            continue
        if tok in (FULL, "fullbatch", "none"):
            out.append(FULL)
        elif tok == AUTO:
            out.append(AUTO)
        else:
            out.append(int(tok))
    return out


def _parse_ints(spec: str) -> list[int]:
    return [int(t) for t in spec.split(",") if t.strip()]


def _parse_impls(spec: str | None, device: str) -> list[str]:
    if not spec or not spec.strip():
        return list(DEFAULT_GPU_IMPLS if device == "gpu" else DEFAULT_CPU_IMPLS)
    valid = set(DEFAULT_CPU_IMPLS)
    out = [t.strip().lower() for t in spec.split(",") if t.strip()]
    unknown = [t for t in out if t not in valid]
    if unknown:
        raise ValueError(f"Unknown --impls entries {unknown}; valid: {sorted(valid)}")
    if device == "gpu":
        out = [t for t in out if t not in ("fortran", "jamica_numpy", "jamica_numpy_mixed")]
    return out


def load_or_build_cached_input(
    *,
    inputs_dir: Path,
    dataset: str,
    subject: int,
    n_components: int,
    resample_sfreq: float,
    input_level: str,
    seed: int,
    preprocess_fn=None,
) -> tuple[Path, dict, int]:
    """Atomically load or build a keyed preprocessed ``.npz`` cache (R1-22).

    Cache filenames include ``(dataset, subject, n_components, sfreq, input_level,
    seed)`` and a validated ``.meta.json`` sidecar, written via temp file +
    ``os.replace()`` so concurrent CPU/GPU tasks sharing ``SWEEP_RESULTS_DIR``
    never observe torn ``.npz`` reads or mismatched dimensions.
    """
    inputs_dir.mkdir(parents=True, exist_ok=True)
    subject_tag = f"sub-{subject:02d}" if dataset != "mne_sample" else "mne_sample"
    sr_tag = int(round(float(resample_sfreq)))
    stem = f"input_{dataset}_{subject_tag}_c{n_components}_sr{sr_tag}_{input_level}_s{seed}"
    input_path = inputs_dir / f"{stem}.npz"
    meta_path = inputs_dir / f"{stem}.meta.json"

    expected = {
        "dataset": dataset,
        "subject": int(subject),
        "n_components": int(n_components),
        "sfreq": float(resample_sfreq),
        "input_level": str(input_level),
        "seed": int(seed),
    }

    if input_path.exists() and meta_path.exists():
        try:
            cached_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if (
                cached_meta.get("dataset") == expected["dataset"]
                and int(cached_meta.get("n_components", -1)) == expected["n_components"]
                and abs(float(cached_meta.get("sfreq", -1.0)) - expected["sfreq"]) < 1e-3
                and str(cached_meta.get("input_level", "")) == expected["input_level"]
            ):
                with np.load(input_path) as z:
                    X = z["X"]
                    if X.ndim == 2 and X.shape[0] <= expected["n_components"]:
                        n_samples = int(X.shape[1])
                        print(f"[sweep] cached input {input_path.name} X={X.shape}")
                        return input_path, cached_meta, n_samples
        except Exception as exc:
            print(f"[sweep] cache check failed for {input_path.name} ({exc}); rebuilding")

    t0 = time.perf_counter()
    if preprocess_fn is not None:
        X, meta = preprocess_fn(
            dataset=dataset,
            subject_id=subject,
            n_components=n_components,
            resample_sfreq=resample_sfreq,
            input_level=input_level,
            seed=seed,
        )
    elif dataset == "mne_sample":
        X, meta = ip.preprocess_mne_sample(n_components=n_components, seed=seed)
    else:
        X, meta = ip.preprocess_bids_subject(
            dataset=dataset,
            subject_id=subject,
            n_components=n_components,
            duration_sec=None,
            resample_sfreq=resample_sfreq,
            seed=seed,
            input_level=input_level,
        )
    X = np.asarray(X, dtype=np.float64)
    n_samples = int(X.shape[1])
    meta_full = {
        **meta,
        "dataset": dataset,
        "subject": int(subject),
        "n_components": int(X.shape[0]),
        "n_samples": n_samples,
        "sfreq": float(meta.get("sfreq", resample_sfreq)),
        "input_level": str(input_level),
        "seed": int(seed),
        "input_sha256": input_sha256(X),
    }

    tok = f"{os.getpid()}_{uuid.uuid4().hex[:8]}"
    tmp_npz = inputs_dir / f".{stem}.{tok}.npz"
    tmp_meta = inputs_dir / f".{stem}.{tok}.meta.json"
    np.savez(tmp_npz, X=X, **{k: v for k, v in meta_full.items() if isinstance(v, (int, float))})
    tmp_meta.write_text(json.dumps(meta_full, indent=2), encoding="utf-8")
    os.replace(tmp_npz, input_path)
    os.replace(tmp_meta, meta_path)
    print(f"[sweep] preprocessed {subject_tag} X={X.shape} in {time.perf_counter() - t0:.1f}s -> {input_path.name}")
    return input_path, meta_full, n_samples


def _resolve_impl_spec(
    impl: str,
    *,
    device: str,
    chunk: int | str,
    n_samples: int,
    threads: int,
    fortran_threads: int | None = None,
) -> tuple[str, Path, Path, dict[str, str], str | None]:
    """Return ``(result_key, python_exe, runner_path, env_extra, skip_reason)``."""
    eff_threads = int(fortran_threads) if (impl == "fortran" and fortran_threads is not None) else int(threads)
    base: dict[str, str] = {
        "AMICA_DISABLE_EARLYSTOP": "1",
        "AMICA_THREADS": str(eff_threads),
    }
    if device == "gpu":
        base["AMICA_NVML_CROSSCHECK"] = "1"
    else:
        base["AMICA_NVML_CROSSCHECK"] = "0"

    # Preprint rule: numeric blocks only run on recordings strictly longer than the block
    # (full-batch and auto run on all 25 recordings).
    _oversized_reason: str | None = None
    if chunk not in (FULL, AUTO) and int(chunk) >= int(n_samples):
        _oversized_reason = (
            f"chunk={chunk} >= n_samples={n_samples} "
            "(preprint: numeric blocks run only on recordings strictly longer than the block)"
        )

    if impl in ("jamica_numpy", "jamica_numpy_mixed"):
        is_mixed = (impl == "jamica_numpy_mixed")
        key = "amica_python_numpy_mixed" if is_mixed else "amica_python_numpy"
        if device == "gpu":
            return key, ip.VENV_AMICA, ip.RUNNERS_DIR / "run_amica_python.py", dict(base), f"{impl} is CPU-only"
        env = dict(base)
        env["JAMICA_NO_JAX"] = "1"
        env["JAX_PLATFORMS"] = "cpu"
        env["AMICA_IMPL_NAME"] = key
        if is_mixed:
            env["AMICA_DTYPE"] = "mixed"
        if chunk == AUTO:
            env["AMICA_CHUNK_SIZE"] = "auto"
            return key, ip.VENV_AMICA, ip.RUNNERS_DIR / "run_amica_python.py", env, None
        if chunk == FULL:
            env["AMICA_CHUNK_SIZE"] = "none"
            return key, ip.VENV_AMICA, ip.RUNNERS_DIR / "run_amica_python.py", env, None
        env["AMICA_CHUNK_SIZE"] = str(int(chunk))
        return key, ip.VENV_AMICA, ip.RUNNERS_DIR / "run_amica_python.py", env, _oversized_reason

    if impl in ("jamica", "jamica_mixed"):
        env = dict(base)
        env["JAX_PLATFORMS"] = "cuda" if device == "gpu" else "cpu"
        env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
        is_mixed = (impl == "jamica_mixed")
        if is_mixed:
            env["AMICA_DTYPE"] = "mixed"
        if chunk == FULL:
            key = "amica_python_jax_mixed" if is_mixed else "amica_python_jax"
            env["AMICA_IMPL_NAME"] = key
            return key, ip.VENV_AMICA, ip.RUNNERS_DIR / "run_amica_python.py", env, None
        env["AMICA_CHUNK_SIZE"] = str(chunk)
        key = "amica_python_jax_mixed_chunked" if is_mixed else "amica_python_jax_chunked"
        env["AMICA_IMPL_NAME"] = key
        return key, ip.VENV_AMICA, ip.RUNNERS_DIR / "run_amica_python.py", env, _oversized_reason

    if impl == "pamica":
        env = dict(base, TORCH_DEVICE="cuda" if device == "gpu" else "cpu")
        bs = n_samples if chunk == FULL else int(chunk)
        env["AMICA_PAMICA_BLOCK_SIZE"] = str(bs)
        return "pamica_torch", ip.VENV_PAMICA, ip.RUNNERS_DIR / "run_pamica.py", env, _oversized_reason

    if impl == "pyamica":
        env = dict(base, TORCH_DEVICE="cuda" if device == "gpu" else "cpu")
        # Pass n_samples explicitly for FULL so pyamica/_core.py:917 does NOT
        # silently fall back to its CPU ~32 MiB L3 auto chunk_t (= 16,384 at C=64).
        env["AMICA_PYAMICA_CHUNK"] = str(n_samples if chunk == FULL else int(chunk))
        return "pyamica_torch", ip.VENV_COMPETITORS, ip.RUNNERS_DIR / "run_pyamica.py", env, _oversized_reason

    if impl in ("scott_huberty", "scott_huberty_daarem"):
        env = dict(base, TORCH_DEVICE="cuda" if device == "gpu" else "cpu")
        if impl == "scott_huberty_daarem":
            env["AMICA_SCOTT_OPTIMIZER"] = "daarem"
            key = "scott_huberty_torch_daarem"
        else:
            env["AMICA_SCOTT_OPTIMIZER"] = "em"
            key = "scott_huberty_torch"
        if chunk == FULL:
            env["AMICA_SCOTT_BATCH"] = str(n_samples)
            return key, ip.VENV_COMPETITORS, ip.RUNNERS_DIR / "run_scott_huberty.py", env, None
        env["AMICA_SCOTT_BATCH"] = str(int(chunk))
        return key, ip.VENV_COMPETITORS, ip.RUNNERS_DIR / "run_scott_huberty.py", env, _oversized_reason

    if impl == "fortran":
        env = dict(base)
        # Fortran block_size is PER-THREAD (amica17_patched.f90:1227); enforce num_blocks >= 1.
        if chunk == FULL:
            bs = max(1, n_samples // max(1, eff_threads))
        else:
            if _oversized_reason is not None:
                return "fortran_amica17", ip.VENV_AMICA, ip.RUNNERS_DIR / "run_fortran.py", env, _oversized_reason
            bs = int(chunk)
            if n_samples // (max(1, eff_threads) * bs) < 1:
                return "fortran_amica17", ip.VENV_AMICA, ip.RUNNERS_DIR / "run_fortran.py", env, (
                    f"num_blocks=0 for Fortran per-thread block_size={bs} at threads={eff_threads}, n_samples={n_samples}"
                )
        env["AMICA_FORTRAN_BLOCK"] = str(bs)
        return "fortran_amica17", ip.VENV_AMICA, ip.RUNNERS_DIR / "run_fortran.py", env, None

    raise ValueError(f"Unsupported impl {impl!r}")


def verify_pyamica_fullbatch_result(doc: dict, *, n_samples: int) -> None:
    """Fail closed if a pyamica ``full`` cell did not execute true full batch."""
    eff_cfg = doc.get("effective_config") or {}
    eff_chunk = eff_cfg.get("effective_chunk_t", doc.get("block_size"))
    if eff_chunk is None or int(eff_chunk) != int(n_samples):
        raise ValueError(
            f"pyamica full-batch check FAILED: effective_chunk_t={eff_chunk!r} != n_samples={int(n_samples)}"
        )


def verify_sweep_subject_outputs(
    out_root: Path,
    *,
    device: str,
    subject: int,
    impls: list[str],
    chunks: list[int | str],
    max_iter: int,
    n_samples: int,
    seed: int = 0,
    rep: int = 1,
    threads: int = 1,
    fortran_threads: int = 1,
) -> dict:
    """Verify exact expected non-error timed result JSON count for one sweep subject.

    Uses ``_resolve_impl_spec`` directly so skipped-constraint cells (e.g.
    ``chunk=1048576`` on the 5 shorter ``ds004505`` recordings with
    ``n_samples <= 1,048,576`` -> 35 cells instead of 40) are computed
    dynamically without false failures while catching 0/40 or any missing cell.
    """
    dev_dir = Path(out_root) / device
    subject_tag = f"sub-{int(subject):02d}"
    expected_paths: list[Path] = []
    skipped_cells: list[str] = []
    for ch in chunks:
        parsed = _parse_chunks(str(ch))[0]
        for impl in impls:
            key, _py, _runner, _env, skip_reason = _resolve_impl_spec(
                impl,
                device=device,
                chunk=parsed,
                n_samples=int(n_samples),
                threads=threads,
                fortran_threads=fortran_threads,
            )
            if skip_reason:
                skipped_cells.append(f"{impl}:c{parsed} ({skip_reason})")
                continue
            p = dev_dir / f"c{parsed}_i{int(max_iter)}_r{int(rep)}" / f"{key}_{subject_tag}_seed{int(seed)}_result.json"
            expected_paths.append(p)

    valid: list[str] = []
    missing_or_bad: list[str] = []
    for p in expected_paths:
        if not p.is_file():
            missing_or_bad.append(f"MISSING:{p}")
            continue
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:
            missing_or_bad.append(f"CORRUPT:{p} ({exc})")
            continue
        if doc.get("is_warmup") or "error" in doc or doc.get("n_iter") != int(max_iter):
            missing_or_bad.append(
                f"INVALID:{p} (is_warmup={doc.get('is_warmup')}, error={doc.get('error')}, n_iter={doc.get('n_iter')})"
            )
            continue
        if p.name.startswith("pyamica_torch_") and p.parent.name.startswith("cfull_"):
            if device == "cpu" or ("effective_config" in doc or "block_size" in doc):
                try:
                    verify_pyamica_fullbatch_result(doc, n_samples=int(n_samples))
                except ValueError as exc:
                    missing_or_bad.append(f"INVALID_FULLBATCH:{p} ({exc})")
                    continue
        valid.append(str(p))

    return {
        "ok": len(valid) == len(expected_paths) and len(missing_or_bad) == 0,
        "subject": subject_tag,
        "device": device,
        "n_samples": int(n_samples),
        "expected": len(expected_paths),
        "valid": len(valid),
        "skipped_constraints": len(skipped_cells),
        "missing_or_bad": missing_or_bad,
    }


def _venv_identity(py: Path) -> dict:
    """Version + file of jamica in the runner venv."""
    code = ("import json, jamica, jax; print(json.dumps({'jamica_version': jamica.__version__, "
            "'jamica_file': jamica.__file__, 'jax_version': jax.__version__, "
            "'jax_devices': [str(d) for d in jax.devices()]}))")
    env = dict(os.environ, JAX_PLATFORMS=os.environ.get("SWEEP_JAX_PLATFORMS", "cpu"))
    cp = subprocess.run([str(py), "-c", code], capture_output=True, text=True, env=env)
    if cp.returncode != 0:
        return {"error": cp.stderr[-500:]}
    return json.loads(cp.stdout.strip().splitlines()[-1])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="ds004505", choices=["ds004505", "ds004504", "ds004621", "mne_sample"])
    ap.add_argument("--subject", type=int, default=1)
    ap.add_argument("--n-components", type=int, default=64)
    ap.add_argument("--device", choices=["cpu", "gpu"], required=True)
    ap.add_argument("--impls", default=None,
                    help="Comma-separated implementations to run (default: all device-capable impls).")
    ap.add_argument("--chunks", default="1024,4096,16384,65536,262144,524288,1048576,full",
                    help="comma list of chunk sizes; 'full' = full-batch key")
    ap.add_argument("--max-iter", type=int, required=True, help="iteration budget of the chunk sweep")
    ap.add_argument("--ladder-iters", default="", help="extra budgets at --ladder-chunk (comma list)")
    ap.add_argument("--ladder-chunk", type=int, default=65536)
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-mix", type=int, default=3)
    ap.add_argument("--lrate", type=float, default=0.1)
    ap.add_argument("--input-level", default="bids", choices=["bids", "merged"])
    ap.add_argument("--resample-sfreq", type=float, default=250.0)
    ap.add_argument("--out-root", type=Path,
                    default=Path(os.environ.get(
                        "SWEEP_RESULTS_DIR",
                        str(Path(os.environ.get("AMICA_BENCH_SCRATCH", os.environ.get("SCRATCH", str(REPO_ROOT / "scratch")))) / "jamica_sweep"),
                    )))
    ap.add_argument("--cell-timeout", type=float, default=None,
                    help="seconds per cell (default 4 h on GPU, 6 h on CPU)")
    ap.add_argument("--fortran-threads", type=int, default=None,
                    help="Optional thread override for Fortran reference (e.g. 1 for single-threaded).")
    ap.add_argument("--skip-existing", action="store_true", help="skip cells whose result JSON exists without error")
    ap.add_argument("--prepare-only", action="store_true", help="only build/verify the cached input .npz and exit")
    ap.add_argument("--verify-outputs", action="store_true",
                    help="verify exact expected non-error timed JSON count for this subject and exit 0/1")
    ap.add_argument("--no-manifest", action="store_true", help="skip writing manifest_<subj>.json (for packed parallel workers)")
    ap.add_argument("--is-warmup", action="store_true",
                    help="Mark fit as untimed warm-up (writes into <out-root>/<device>/warmup/ with is_warmup=True)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    chunks = _parse_chunks(args.chunks)
    ladder = _parse_ints(args.ladder_iters)
    impls = _parse_impls(args.impls, args.device)
    threads = resolve_amica_threads()
    timeout = args.cell_timeout or (4 * 3600.0 if args.device == "gpu" else 6 * 3600.0)
    if os.environ.get("AMICA_SRC"):
        sys.exit("FATAL: AMICA_SRC is set; this sweep measures the pinned release only")

    subject_tag = f"sub-{args.subject:02d}" if args.dataset != "mne_sample" else "mne_sample"
    dev_dir = args.out_root / args.device
    dev_dir.mkdir(parents=True, exist_ok=True)
    inputs_dir = args.out_root / "inputs"

    input_path, meta, n_samples = load_or_build_cached_input(
        inputs_dir=inputs_dir,
        dataset=args.dataset,
        subject=args.subject,
        n_components=args.n_components,
        resample_sfreq=args.resample_sfreq,
        input_level=args.input_level,
        seed=args.seed,
    )
    if args.prepare_only:
        print(f"[sweep] prepare-only complete -> {input_path}")
        return 0

    if args.verify_outputs:
        report = verify_sweep_subject_outputs(
            args.out_root,
            device=args.device,
            subject=args.subject,
            impls=impls,
            chunks=chunks,
            max_iter=args.max_iter,
            n_samples=n_samples,
            seed=args.seed,
            rep=args.reps,
            threads=threads,
            fortran_threads=args.fortran_threads,
        )
        print(
            f"[sweep-verify] {report['subject']} {report['device']} (n_samples={report['n_samples']}): "
            f"valid={report['valid']}/{report['expected']} (skipped_constraints={report['skipped_constraints']})"
        )
        if not report["ok"]:
            for item in report["missing_or_bad"][:20]:
                print(f"  FAIL: {item}", file=sys.stderr)
            return 1
        return 0

    cells: list[tuple[int | str, int]] = [(c, args.max_iter) for c in chunks]
    cells += [(args.ladder_chunk, it) for it in ladder if it != args.max_iter]

    os.environ["SWEEP_JAX_PLATFORMS"] = "cuda" if args.device == "gpu" else "cpu"
    identity = _venv_identity(ip.VENV_AMICA) if any(x in impls for x in ("jamica", "jamica_mixed")) and ip.VENV_AMICA.exists() else {}

    manifest = {
        "_run": ip._orchestrator_run_block(),
        "sweep": {
            "dataset": args.dataset,
            "subject": args.subject,
            "subject_tag": subject_tag,
            "device": args.device,
            "impls": impls,
            "threads_requested": threads,
            "n_components": args.n_components,
            "n_samples": n_samples,
            "chunks": [str(c) for c in chunks],
            "max_iter": args.max_iter,
            "ladder_iters": ladder,
            "ladder_chunk": args.ladder_chunk,
            "reps": args.reps,
            "seed": args.seed,
            "n_mix": args.n_mix,
            "lrate": args.lrate,
            "earlystop_disabled": True,
            "jit_included_in_fit_time": True,
            "gpu_speed_metric": ("steady_iter_s_and_iter_budget_slope" if args.device == "gpu" else None),
            "fit_time_s_label": (
                "total_fit_time_includes_jax_compilation" if args.device == "gpu" else "total_fit_time"
            ),
        },
        "runner_identity": identity,
        "input_meta": meta,
        "slurm": {
            k: os.environ.get(k)
            for k in (
                "SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID",
                "SLURM_JOB_NODELIST", "SLURM_CPUS_PER_TASK", "SLURM_GPUS_ON_NODE",
            )
        },
        "cells": [],
    }
    manifest_path = dev_dir / f"manifest_{subject_tag}.json"

    def save_manifest() -> None:
        if args.no_manifest:
            return
        manifest["updated"] = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        tmp = manifest_path.with_suffix(f".json.tmp.{os.getpid()}")
        tmp.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
        os.replace(tmp, manifest_path)

    is_warmup = bool(args.is_warmup) or (os.environ.get("AMICA_IS_WARMUP", "0").strip() == "1")
    for rep in range(1, args.reps + 1):
        for chunk, it in cells:
            for impl in impls:
                key, py, runner, env_extra, skip_reason = _resolve_impl_spec(
                    impl,
                    device=args.device,
                    chunk=chunk,
                    n_samples=n_samples,
                    threads=threads,
                    fortran_threads=args.fortran_threads,
                )
                if is_warmup:
                    env_extra = {**env_extra, "AMICA_IS_WARMUP": "1"}
                    cell_dir = dev_dir / "warmup"
                    cell_dir.mkdir(parents=True, exist_ok=True)
                    out_json = cell_dir / f"warmup_{key}_{subject_tag}_c{chunk}_i{it}_seed{args.seed}_result.json"
                else:
                    cell_dir = dev_dir / f"c{chunk}_i{it}_r{rep}"
                    cell_dir.mkdir(parents=True, exist_ok=True)
                    out_json = cell_dir / f"{key}_{subject_tag}_seed{args.seed}_result.json"
                entry: dict = {
                    "impl": impl, "chunk": str(chunk), "max_iter": it, "rep": rep,
                    "key": key, "result": str(out_json), "is_warmup": is_warmup,
                }
                if skip_reason:
                    print(f"[sweep] skip {impl} chunk={chunk}: {skip_reason}")
                    entry["status"] = "skipped_constraint"
                    entry["reason"] = skip_reason
                    manifest["cells"].append(entry)
                    continue
                if args.skip_existing and out_json.exists():
                    try:
                        prev = json.loads(out_json.read_text(encoding="utf-8"))
                        if "error" not in prev and prev.get("n_iter") == it:
                            print(f"[sweep] skip existing {out_json.name} (chunk={chunk}, iter={it})")
                            entry["status"] = "skipped_existing"
                            manifest["cells"].append(entry)
                            continue
                    except Exception:
                        pass
                if not py.exists():
                    entry["status"] = "error"
                    entry["error"] = f"venv python missing at {py}"
                    manifest["cells"].append(entry)
                    continue
                timing_valid = os.environ.get("AMICA_TIMING_VALID", "1").strip().lower() not in ("0", "false", "no", "off")
                timing_invalid_reason = None if timing_valid else (
                    os.environ.get("AMICA_TIMING_INVALID_REASON", "").strip() or "marked timing_valid=false"
                )
                cfg = dict(
                    max_iter=it,
                    n_mix=args.n_mix,
                    lrate=args.lrate,
                    do_newton=True,
                    seed=args.seed,
                    dtype=("mixed" if impl in ("jamica_mixed", "jamica_numpy_mixed") else "float64"),
                    is_warmup=is_warmup,
                    timing_valid=timing_valid,
                    timing_invalid_reason=timing_invalid_reason,
                )
                print(f"[sweep] cell impl={impl} chunk={chunk} iter={it} rep={rep} -> {out_json.name}")
                if args.dry_run:
                    entry["status"] = "dry_run"
                    manifest["cells"].append(entry)
                    continue
                if out_json.exists():
                    out_json.unlink()
                t0 = time.perf_counter()
                result = ip.run_subprocess(
                    py, runner, input_path, out_json, cfg, env_extra,
                    timeout_s=timeout,
                    measure_gnu_time=(args.device == "cpu"),
                )
                wall = time.perf_counter() - t0
                entry["wall_s"] = wall
                if "error" in result:
                    entry["status"] = "error"
                    entry["error"] = result.get("error")
                    print(f"[sweep]   FAILED after {wall:.0f}s: {result.get('error')} {result.get('stderr', '')[-300:]}")
                else:
                    if impl == "pyamica" and chunk == FULL:
                        try:
                            verify_pyamica_fullbatch_result(result, n_samples=n_samples)
                        except ValueError as exc:
                            entry["status"] = "error"
                            entry["error"] = str(exc)
                            print(f"[sweep]   FAILED full-batch gate: {exc}")
                            manifest["cells"].append(entry)
                            save_manifest()
                            continue
                    entry["status"] = "ok"
                    entry.update({
                        k: result.get(k)
                        for k in (
                            "fit_time_s", "steady_iter_s", "first_iter_s",
                            "pre_first_iter_s", "startup_overhead_s", "iter_timing_source",
                            "n_iter", "ll_final", "peak_rss_gb",
                            "gnu_time_max_rss_gb", "peak_vram_gb", "nvml_peak_vram_gb",
                            "nvml_post_init_gb", "block_size",
                            "slot_id", "numactl_cpulist", "socket",
                            "benchmark_commit", "package_commit",
                        )
                    })
                    print(
                        f"[sweep]   ok: fit {result.get('fit_time_s', float('nan')):.1f}s, "
                        f"n_iter {result.get('n_iter')}, ll {result.get('ll_final', float('nan')):.5f}, "
                        f"rss {result.get('peak_rss_gb')} GiB, nvml {result.get('nvml_peak_vram_gb')} GiB"
                    )
                manifest["cells"].append(entry)
                save_manifest()

    save_manifest()
    n_ok = sum(1 for c in manifest["cells"] if c.get("status") in ("ok", "skipped_existing", "skipped_constraint", "dry_run"))
    print(f"[sweep] DONE {subject_tag} {args.device}: {n_ok}/{len(manifest['cells'])} cells ok -> {manifest_path}")
    return 0 if n_ok == len(manifest["cells"]) else 2


if __name__ == "__main__":
    raise SystemExit(main())
