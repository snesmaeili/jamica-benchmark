#!/usr/bin/env python3
"""Alone-vs-packed whole-node interference check (CPU on fir; GPU on TamIA).

Measures the exact runtime impact of running a target AMICA implementation alone
on an exclusive node versus running it in the EXACT SAME hardware slot (same CCD
on fir CPU; same GPU + 12 CPUs on TamIA GPU) while every other slot on the node
is simultaneously running matched AMICA workloads (24/24 CCDs on fir CPU at T=8,
48/48 half-CCDs at T=4; 4/4 GPUs on TamIA).

Protocol:
  - Interleaved paired replicates on one exclusive node:
      alone_r0, packed_r0, alone_r1, packed_r1, ..., alone_r{n-1}, packed_r{n-1}
  - Default n = 3 replicates.
  - Target slot rotates across replicates using packed_node_runner's coprime
    rotation stride so the alone-vs-packed delta is not tied to one CCD or GPU.
  - Reports per-round alone_s, packed_s, delta_s, ratio, pct_diff, plus median,
    mean, sample SD (ddof=1), and IQR across replicates in interference_summary.json.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
COMPARATOR_DIR = REPO_ROOT / "benchmark" / "comparator"
RUNNERS_DIR = COMPARATOR_DIR / "runners"
for _p in (str(HERE), str(REPO_ROOT), str(COMPARATOR_DIR), str(RUNNERS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import implementation_perf as ip  # noqa: E402
from packed_node_runner import (  # noqa: E402
    SlotSpec,
    build_cpu_pinning_map,
    build_gpu_pinning_map,
    build_pin_prefix,
    build_slot_env,
    rotated_slot_index,
    _soak_command,
    _terminate_procs,
)


def summarize_interference_pairs(pairs: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute paired alone-vs-packed statistics (ddof=1 sample SD, median, IQR)."""
    if not pairs:
        raise ValueError("pairs must be non-empty")

    alone_vals = np.asarray([float(p["alone_fit_s"]) for p in pairs], dtype=np.float64)
    packed_vals = np.asarray([float(p["packed_fit_s"]) for p in pairs], dtype=np.float64)
    deltas = packed_vals - alone_vals
    ratios = packed_vals / np.where(alone_vals > 0.0, alone_vals, np.nan)
    pct_diffs = 100.0 * (ratios - 1.0)

    def _stats(arr: np.ndarray) -> dict[str, float | None]:
        finite = arr[np.isfinite(arr)]
        if finite.size == 0:
            return {"median": None, "mean": None, "sd": None, "iqr": None, "min": None, "max": None}
        q25, q75 = np.percentile(finite, [25.0, 75.0])
        return {
            "median": float(np.median(finite)),
            "mean": float(np.mean(finite)),
            "sd": float(np.std(finite, ddof=1)) if finite.size >= 2 else None,
            "iqr": float(q75 - q25),
            "min": float(np.min(finite)),
            "max": float(np.max(finite)),
        }

    return {
        "n_pairs": int(len(pairs)),
        "alone_fit_s": _stats(alone_vals),
        "packed_fit_s": _stats(packed_vals),
        "delta_s": _stats(deltas),
        "ratio": _stats(ratios),
        "pct_diff": _stats(pct_diffs),
    }


def _resolve_target_runner(impl: str, device: str, threads: int) -> tuple[Path, Path, dict[str, str]]:
    """Map an implementation key to (python_exe, runner_script, env_extra)."""
    env: dict[str, str] = {
        "AMICA_DISABLE_EARLYSTOP": "1",
        "AMICA_THREADS": str(threads) if device == "cpu" else str(os.environ.get("AMICA_GPU_HOST_THREADS", "1")),
        "AMICA_NVML_CROSSCHECK": "1" if device == "gpu" else "0",
    }
    if impl in ("amica_python_jax_chunked", "jamica"):
        env["JAX_PLATFORMS"] = "cuda" if device == "gpu" else "cpu"
        env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
        env["AMICA_CHUNK_SIZE"] = os.environ.get("AMICA_MEM_CHUNK", "auto")
        return ip.VENV_AMICA, RUNNERS_DIR / "run_amica_python.py", env
    if impl == "amica_python_jax":
        env["JAX_PLATFORMS"] = "cuda" if device == "gpu" else "cpu"
        env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
        env["AMICA_CHUNK_SIZE"] = "none"
        return ip.VENV_AMICA, RUNNERS_DIR / "run_amica_python.py", env
    if impl in ("pamica_torch", "pamica"):
        env["TORCH_DEVICE"] = "cuda" if device == "gpu" else "cpu"
        return ip.VENV_PAMICA, RUNNERS_DIR / "run_pamica.py", env
    if impl in ("pyamica_torch", "pyamica"):
        env["TORCH_DEVICE"] = "cuda" if device == "gpu" else "cpu"
        return ip.VENV_COMPETITORS, RUNNERS_DIR / "run_pyamica.py", env
    if impl in ("scott_huberty_torch", "scott_huberty"):
        env["TORCH_DEVICE"] = "cuda" if device == "gpu" else "cpu"
        env["AMICA_SCOTT_OPTIMIZER"] = "em"
        return ip.VENV_COMPETITORS, RUNNERS_DIR / "run_scott_huberty.py", env
    if impl in ("scott_huberty_torch_daarem", "scott_huberty_daarem"):
        env["TORCH_DEVICE"] = "cuda" if device == "gpu" else "cpu"
        env["AMICA_SCOTT_OPTIMIZER"] = "daarem"
        return ip.VENV_COMPETITORS, RUNNERS_DIR / "run_scott_huberty.py", env
    if impl in ("fortran_amica17", "fortran"):
        if device != "cpu":
            raise ValueError("fortran_amica17 is CPU-only")
        return ip.VENV_AMICA, RUNNERS_DIR / "run_fortran.py", env
    raise ValueError(f"Unsupported implementation for interference check: {impl!r}")


def _build_runner_cmd(
    python_exe: Path,
    runner_script: Path,
    input_path: Path,
    output_path: Path,
    cfg: dict[str, Any],
    *,
    device: str,
) -> list[str]:
    base = [
        str(python_exe),
        str(runner_script),
        "--input", str(input_path),
        "--output", str(output_path),
        "--config", json.dumps(cfg),
    ]
    gnu_time = os.environ.get("GNU_TIME_BIN", "/usr/bin/time")
    if device == "cpu" and runner_script.name != "run_fortran.py" and os.path.exists(gnu_time):
        return [gnu_time, "-v", *base]
    return base


def _run_one_condition(
    *,
    condition: str,
    round_idx: int,
    target_slot: SlotSpec,
    all_slots: Sequence[SlotSpec],
    python_exe: Path,
    runner_script: Path,
    base_env_extra: dict[str, str],
    input_path: Path,
    out_dir: Path,
    tmp_root: Path,
    max_iter: int,
    n_mix: int,
    seed: int,
) -> dict[str, Any]:
    device = "gpu" if target_slot.mode == "gpu" else "cpu"
    target_json = out_dir / f"{condition}_r{round_idx}_slot{target_slot.slot_id:02d}_target.json"
    target_cfg = {"max_iter": max_iter, "n_mix": n_mix, "seed": seed, "do_newton": True}
    target_cmd = build_pin_prefix(target_slot) + _build_runner_cmd(
        python_exe, runner_script, input_path, target_json, target_cfg, device=device
    )
    target_env = build_slot_env(target_slot, os.environ, tmp_root=tmp_root, extra_env=base_env_extra)

    bg_procs: list[subprocess.Popen] = []
    bg_slots = [s for s in all_slots if s.slot_id != target_slot.slot_id] if condition == "packed" else []
    bg_iters = max(max_iter * 2, max_iter + 50)  # keep background peers busy past target completion

    try:
        if bg_slots:
            for s in bg_slots:
                bg_json = tmp_root / f"bg_{condition}_r{round_idx}_slot{s.slot_id:02d}.json"
                bg_cfg = {"max_iter": bg_iters, "n_mix": n_mix, "seed": seed + s.slot_id + 1, "do_newton": True}
                bg_cmd = build_pin_prefix(s) + _build_runner_cmd(
                    python_exe, runner_script, input_path, bg_json, bg_cfg, device=device
                )
                bg_env = build_slot_env(s, os.environ, tmp_root=tmp_root, extra_env=base_env_extra)
                p = subprocess.Popen(bg_cmd, env=bg_env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                bg_procs.append(p)
            # Brief ramp so peer processes enter steady-state execution before target starts.
            time.sleep(2.0 if device == "cpu" else 3.0)

        t0_utc = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        t0 = time.perf_counter()
        cp = subprocess.run(target_cmd, env=target_env, capture_output=True, text=True)
        wall_s = time.perf_counter() - t0
        t1_utc = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        still_running = sum(1 for p in bg_procs if p.poll() is None)
    finally:
        _terminate_procs(bg_procs)

    if cp.returncode != 0 or not target_json.exists():
        raise RuntimeError(
            f"Interference target failed ({condition} r={round_idx} slot={target_slot.slot_id}, "
            f"rc={cp.returncode}): {cp.stderr[-1000:]}"
        )

    doc = json.loads(target_json.read_text(encoding="utf-8"))
    gnu_rss = ip.parse_gnu_time_maxrss_gb(cp.stderr)
    if gnu_rss is not None and doc.get("gnu_time_max_rss_gb") is None:
        doc["gnu_time_max_rss_gb"] = gnu_rss
        target_json.write_text(json.dumps(doc, indent=2), encoding="utf-8")

    return {
        "condition": condition,
        "round_idx": round_idx,
        "slot_id": target_slot.slot_id,
        "cpu_range": target_slot.cpu_range,
        "ccd": target_slot.ccd,
        "numa_node": target_slot.numa_node,
        "gpu_id": target_slot.gpu_id,
        "bg_peers_launched": len(bg_slots),
        "bg_peers_active_at_end": still_running,
        "fit_time_s": float(doc["fit_time_s"]),
        "wall_s": round(wall_s, 4),
        "n_iter": doc.get("n_iter"),
        "threads_requested": doc.get("threads_requested"),
        "threads_observed": doc.get("threads_observed"),
        "threads_active_est": doc.get("threads_active_est"),
        "gnu_time_max_rss_gb": doc.get("gnu_time_max_rss_gb"),
        "peak_rss_gb": doc.get("peak_rss_gb"),
        "peak_vram_gb": doc.get("peak_vram_gb"),
        "nvml_peak_vram_gb": doc.get("nvml_peak_vram_gb"),
        "start_utc": t0_utc,
        "end_utc": t1_utc,
        "result_json": str(target_json),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Alone-vs-packed whole-node interference check (n=3)")
    ap.add_argument("--mode", choices=("cpu", "gpu"), required=True)
    ap.add_argument("--impl", default="amica_python_jax_chunked")
    ap.add_argument("--dataset", default="ds004505")
    ap.add_argument("--subject", type=int, default=1)
    ap.add_argument("--input-level", default="bids")
    ap.add_argument("--n-components", type=int, default=64)
    ap.add_argument("--duration-sec", type=float, default=None)
    ap.add_argument("--max-iter", type=int, default=100)
    ap.add_argument("--n-mix", type=int, default=3)
    ap.add_argument("--n-repeats", type=int, default=3)
    ap.add_argument("--threads", type=int, default=8, help="CPU threads per slot (8=24 CCDs, 4=48 half-CCDs)")
    ap.add_argument("--n-gpus", type=int, default=4)
    ap.add_argument("--total-cores", type=int, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--tmp-root", type=Path, default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.mode == "cpu":
        slots = build_cpu_pinning_map(
            threads_per_run=args.threads,
            total_cores=args.total_cores or 192,
        )
    else:
        slots = build_gpu_pinning_map(
            n_gpus=args.n_gpus,
            total_cores=args.total_cores or 48,
        )

    plan = [
        {
            "round_idx": r,
            "target_slot": slots[rotated_slot_index(0, r, len(slots))].slot_id,
            "cpu_range": slots[rotated_slot_index(0, r, len(slots))].cpu_range,
            "gpu_id": slots[rotated_slot_index(0, r, len(slots))].gpu_id,
            "order": [f"alone_r{r}", f"packed_r{r}"],
            "packed_peer_count": len(slots) - 1,
        }
        for r in range(args.n_repeats)
    ]

    if args.dry_run:
        print(json.dumps({"mode": args.mode, "impl": args.impl, "n_slots": len(slots), "plan": plan}, indent=2))
        return 0

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tmp_root = args.tmp_root or Path(os.environ.get("SLURM_TMPDIR") or tempfile.gettempdir()) / "interference_check"
    tmp_root.mkdir(parents=True, exist_ok=True)

    # Preprocess once into node-local tmp_root so all slots read the exact same float64 array.
    input_path = tmp_root / f"interf_{args.dataset}_sub{args.subject:02d}_c{args.n_components}.npz"
    if args.dataset == "mne_sample":
        X, meta = ip.preprocess_mne_sample(n_components=args.n_components, seed=0)
    else:
        X, meta = ip.preprocess_bids_subject(
            dataset=args.dataset,
            subject_id=args.subject,
            n_components=args.n_components,
            duration_sec=args.duration_sec,
            input_level=args.input_level,
            seed=0,
        )
    np.savez(input_path, X=np.asarray(X, dtype=np.float64))

    python_exe, runner_script, base_env_extra = _resolve_target_runner(args.impl, args.mode, args.threads)

    pairs: list[dict[str, Any]] = []
    for r in range(args.n_repeats):
        slot = slots[rotated_slot_index(0, r, len(slots))]
        alone_rec = _run_one_condition(
            condition="alone",
            round_idx=r,
            target_slot=slot,
            all_slots=slots,
            python_exe=python_exe,
            runner_script=runner_script,
            base_env_extra=base_env_extra,
            input_path=input_path,
            out_dir=args.out_dir,
            tmp_root=tmp_root,
            max_iter=args.max_iter,
            n_mix=args.n_mix,
            seed=r,
        )
        packed_rec = _run_one_condition(
            condition="packed",
            round_idx=r,
            target_slot=slot,
            all_slots=slots,
            python_exe=python_exe,
            runner_script=runner_script,
            base_env_extra=base_env_extra,
            input_path=input_path,
            out_dir=args.out_dir,
            tmp_root=tmp_root,
            max_iter=args.max_iter,
            n_mix=args.n_mix,
            seed=r,
        )
        delta_s = packed_rec["fit_time_s"] - alone_rec["fit_time_s"]
        ratio = packed_rec["fit_time_s"] / alone_rec["fit_time_s"]
        pct_diff = 100.0 * (ratio - 1.0)
        pairs.append(
            {
                "round_idx": r,
                "slot_id": slot.slot_id,
                "cpu_range": slot.cpu_range,
                "ccd": slot.ccd,
                "numa_node": slot.numa_node,
                "gpu_id": slot.gpu_id,
                "alone_fit_s": alone_rec["fit_time_s"],
                "packed_fit_s": packed_rec["fit_time_s"],
                "delta_s": round(delta_s, 4),
                "ratio": round(ratio, 5),
                "pct_diff": round(pct_diff, 3),
                "alone": alone_rec,
                "packed": packed_rec,
            }
        )
        print(
            f"[interference r={r} slot={slot.slot_id} cores={slot.cpu_range} gpu={slot.gpu_id}] "
            f"alone={alone_rec['fit_time_s']:.3f}s packed={packed_rec['fit_time_s']:.3f}s "
            f"delta={delta_s:+.3f}s ({pct_diff:+.2f}%)"
        )

    summary = {
        "hostname": platform.node(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "mode": args.mode,
        "impl": args.impl,
        "n_slots": len(slots),
        "threads_per_slot": args.threads if args.mode == "cpu" else (slots[0].threads if slots else 12),
        "dataset": args.dataset,
        "subject": args.subject,
        "n_components": int(X.shape[0]),
        "n_samples": int(X.shape[1]),
        "max_iter": args.max_iter,
        "meta": meta,
        "pairs": pairs,
        "summary": summarize_interference_pairs(pairs),
    }
    out_path = args.out_dir / "interference_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    s = summary["summary"]
    print(
        f"=== INTERFERENCE SUMMARY ({args.mode}, {args.impl}, n={s['n_pairs']}): "
        f"alone_med={s['alone_fit_s']['median']:.3f}s, packed_med={s['packed_fit_s']['median']:.3f}s, "
        f"pct_diff_med={s['pct_diff']['median']:+.2f}% (mean={s['pct_diff']['mean']:+.2f}%, "
        f"sd={s['pct_diff']['sd']:.2f}%) -> {out_path} ==="
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
