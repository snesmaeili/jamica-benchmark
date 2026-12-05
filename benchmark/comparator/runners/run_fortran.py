"""Runner for the reference Fortran AMICA 1.7 binary (CPU; memory + W-parity).

Writes the comparator's already-projected X (.npz key 'X') to the Fortran on-disk
format (data.fdt float64 col-major with ``dble_data 1`` per Decision D1 / R1-07
+ amica.param) via the vendored _fortran_io, runs
``/usr/bin/time -v mpirun --bind-to none -np 1 $AMICA17_BIN amica.param``, and
parses the child's peak RSS from GNU time ("Maximum resident set size (kbytes)").
The final W is read back for Hungarian-parity sanity. Fortran is CPU-only and
allocates its working arrays up front with a ~zero import baseline, so absolute
peak RSS ~= delta RSS; peak_vram_gb is None.

amica17 runs its standard sphere/mean/PCA path (do_sphere=1/do_mean=1/doPCA=1,
pcakeep=n_comp) on the comparator's pre-projected input — PCA there is just a
rotation, and this is the validated parity config (do_sphere=0/doPCA=0 makes
amica17 exit at init with 0 iterations). Same hyperparameters as the Python
runners are passed in --config. ``writestep=-1`` disables mid-loop output writes
(R1-06); amica17 still writes final outputs unconditionally after the loop.

Environment (cluster):
  AMICA17_BIN   path to amica17 (default the validated reference build below)
  MPIRUN_BIN    mpi launcher (default 'mpirun')
  GNU_TIME_BIN  GNU time with -v (default '/usr/bin/time')
mpirun + the binary's BLAS/OpenMP modules must be loaded by the sbatch wrapper.
"""
from __future__ import annotations

import hashlib
import os
import platform
import re
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _fortran_io as fio
from _common import (
    cgroup_peak_gb,
    compute_iter_timing_breakdown,
    detect_flexiblas_backend,
    input_sha256,
    load_data,
    parse_runner_args,
    resolve_amica_threads,
    start_thread_observer,
    stop_thread_observer,
    write_result,
)

_DEFAULT_BIN = "amica17"  # portable default: set AMICA17_BIN to an absolute path, or have amica17 on PATH
# Fixed per-thread E-step block size (selected via fir calibration over {256, 1024, 4096}:
# 4096 achieves the fastest T=32 scaling at 13.3x vs T=1 while keeping num_blocks >= 5 on
# ds004505 sub-01 and peak RSS < 2 GiB). Override via AMICA_FORTRAN_BLOCK or cfg["block_size"].
DEFAULT_FORTRAN_BLOCK_SIZE = 4096

# BLAS libraries called inside amica17's !$OMP PARALLEL loop must stay single-threaded
# so OpenMP T x BLAS T nested oversubscription never occurs.
_FORTRAN_BLAS_THREAD_VARS: tuple[str, ...] = (
    "FLEXIBLAS_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def _parse_maxrss_kb(stderr_text: str) -> float | None:
    """Peak RSS (KiB) from GNU `/usr/bin/time -v` 'Maximum resident set size (kbytes)'."""
    m = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", stderr_text or "")
    return float(m.group(1)) if m else None


def _resolve_bin(amica_bin: str) -> str:
    """Absolute path of the amica17 binary (resolve a bare name via PATH)."""
    if os.path.sep in amica_bin or os.path.isabs(amica_bin):
        return os.path.abspath(amica_bin)
    found = shutil.which(amica_bin)
    return found or amica_bin


def _sha256(path: str) -> str | None:
    """SHA-256 of the resolved binary, so a row is tied to the exact build.

    Two different amica17 builds produced a matched |r| of 0.94 vs 0.28 on the
    same input — the digest is the only thing that tells those rows apart.
    """
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except Exception:
        return None


def _detect_flexiblas_backend() -> str | None:
    """Return the active FlexiBLAS backend name (delegates to _common)."""
    return detect_flexiblas_backend()


def _detect_fortran_build_flags(fortran_sha: str | None) -> dict[str, str | None]:
    """Return Fortran compiler/linker flags from env override or pins.toml [fortran]."""
    env_flags = os.environ.get("AMICA17_BUILD_FLAGS", "").strip()
    if env_flags:
        return {
            "build_flags": env_flags,
            "link_flags": os.environ.get("AMICA17_LINK_FLAGS", "").strip() or None,
            "source": "env",
        }
    pins_path = Path(__file__).resolve().parents[2] / "cc_benchmark" / "pins.toml"
    if pins_path.is_file():
        try:
            import tomllib

            doc = tomllib.loads(pins_path.read_text(encoding="utf-8"))
            fsec = doc.get("fortran") or {}
            pin_sha = (fsec.get("sha256") or "").lower()
            got_sha = (fortran_sha or "").lower()
            matched = bool(pin_sha and got_sha and (got_sha == pin_sha or got_sha.startswith(pin_sha)))
            return {
                "build_flags": fsec.get("build_flags"),
                "link_flags": fsec.get("link_flags"),
                "built_from": fsec.get("built_from"),
                "source": "pins.toml:matched" if matched else "pins.toml:unmatched_sha",
            }
        except Exception:
            pass
    return {"build_flags": None, "link_flags": None, "source": None}


def _resolve_block_params(n_samples: int, threads_requested: int, cfg: dict) -> tuple[int, int, int]:
    """Compute ``(block_size, num_blocks, N1)`` and assert ``num_blocks >= 1``.

    ``amica17`` computes ``num_blocks = n_samples / (num_thrds * block_size)``
    (integer division) and skips the entire E-step when ``num_blocks == 0``, while
    allocating ``N1 = 2 * block_size * num_thrds`` working buffers. Keeping a fixed
    per-thread ``block_size`` across all ``T`` ensures every thread count executes
    the full E-step with bounded memory.
    """
    raw_bs = os.environ.get("AMICA_FORTRAN_BLOCK")
    if raw_bs is None or not str(raw_bs).strip():
        raw_bs = cfg.get("block_size")
    if raw_bs is not None and str(raw_bs).strip():
        block_size = int(str(raw_bs).strip())
    else:
        block_size = min(DEFAULT_FORTRAN_BLOCK_SIZE, int(n_samples))
    if block_size < 1:
        raise ValueError(f"Invalid Fortran block_size={block_size!r}: expected >= 1")
    num_blocks = int(n_samples) // (int(threads_requested) * int(block_size))
    if num_blocks < 1:
        raise ValueError(
            f"Fortran amica17 requires num_blocks = n_samples // (threads * block_size) >= 1, "
            f"got 0 (n_samples={n_samples}, threads={threads_requested}, block_size={block_size}); "
            "otherwise amica17 skips the E-step."
        )
    n1_buffer = 2 * int(block_size) * int(threads_requested)
    return block_size, num_blocks, n1_buffer


def main() -> None:
    args, cfg = parse_runner_args()
    X = load_data(args.input)  # (n_components, n_samples)
    n_comp, n_samples = X.shape
    data_sha = input_sha256(X) if isinstance(X, np.ndarray) else None
    n_mix = cfg.get("n_mix", 3)

    amica_bin = _resolve_bin(os.environ.get("AMICA17_BIN", _DEFAULT_BIN))
    mpirun = os.environ.get("MPIRUN_BIN", "mpirun")
    gnu_time = os.environ.get("GNU_TIME_BIN", "/usr/bin/time")
    threads_requested = resolve_amica_threads()
    block_size, num_blocks, n1_buffer = _resolve_block_params(n_samples, threads_requested, cfg)
    flexiblas_backend = _detect_flexiblas_backend()

    # Decision 7 / R1-10: amica17_patched.f90:1066-1070 exits whenever LL decreases and
    # (lrate <= minlrate or ndtmpsum <= min_nd), even when use_min_dll=0 and use_grad_norm=0.
    # Force minlrate=0.0 and min_grad_norm=0.0 whenever AMICA_DISABLE_EARLYSTOP=1.
    _disable_es = os.environ.get("AMICA_DISABLE_EARLYSTOP", "0") == "1"
    minlrate = 0.0 if _disable_es else float(cfg.get("minlrate", 1.0e-8))
    min_grad_norm = 0.0 if _disable_es else float(cfg.get("min_grad_norm", 1.0e-7))
    # R1-06: writestep=-1 disables per-iteration write_output (2 DGEMMs + 12 file opens/iter);
    # amica17 unconditionally runs final write_output once after the loop (L1156).
    writestep = int(cfg.get("writestep", -1))
    # Decision D1 / R1-07: native float64 .fdt input (dble_data=1, byte_size=4).
    dble_data = int(bool(cfg.get("dble_data", 1)))
    fdt_dtype = "<f8" if dble_data else "<f4"
    seed = int(cfg.get("seed", 0))
    shared_init_req = bool(cfg.get("shared_init", False))

    effective_config = {
        "num_mix_comps": n_mix,
        "max_iter": cfg["max_iter"],
        "do_newton": int(bool(cfg.get("do_newton", True))),
        "newt_start": 50,
        "newt_ramp": 10,
        "lrate": cfg.get("lrate", 0.1),
        "rholrate": 0.05,
        "rho0": 1.5,
        "minrho": 1.0,
        "maxrho": 2.0,
        "pdftype": 0,
        "num_models": 1,
        "do_sphere": 1,
        "do_mean": 1,
        "doPCA": 1,
        "pcakeep": n_comp,
        "max_threads": threads_requested,
        "block_size": block_size,
        "num_blocks": num_blocks,
        "N1": n1_buffer,
        "blas_threads": 1,
        "dble_data": dble_data,
        "input_dtype": "float64" if dble_data else "float32",
        "writestep": writestep,
        "use_min_dll": 0,
        "use_grad_norm": 0,
        "minlrate": minlrate,
        "min_grad_norm": min_grad_norm,
        "fix_init": 1,
    }
    fortran_sha = _sha256(amica_bin)
    build_info = _detect_fortran_build_flags(fortran_sha)
    identity = {
        "fortran_bin": amica_bin,
        "fortran_sha256": fortran_sha,
        "fortran_build_flags": build_info.get("build_flags"),
        "fortran_build_info": build_info,
        "package_version": "1.7",
        "package_commit": fortran_sha,
        "python_version": platform.python_version(),
        "seed_respected": False,
        "init": "fix_init",
        "shared_init_requested": shared_init_req,
        "shared_init_applied": True,
        "requested_seed": seed,
        "seed_used": seed,
        "earlystop_disabled": _disable_es,
        "threads_requested": int(threads_requested),
        "block_size": int(block_size),
        "num_blocks": int(num_blocks),
        "N1": int(n1_buffer),
        "flexiblas_backend": flexiblas_backend,
        "input_sha256": data_sha,
        "effective_config": effective_config,
    }

    # Gate 0: verify binary SHA-256 against pins.toml before running.
    _expected_sha = os.environ.get("AMICA17_SHA_EXPECTED", "").strip().lower()
    if _expected_sha:
        _got_sha = (identity["fortran_sha256"] or "").lower()
        if len(_expected_sha) < 16:
            write_result(args.output, {
                "implementation": "fortran_amica17",
                "error": f"expected_sha_too_short ({_expected_sha!r}; use the full sha or >=16 hex)",
                **identity,
            })
            return
        if not _got_sha or not (_got_sha == _expected_sha or _got_sha.startswith(_expected_sha)):
            write_result(args.output, {
                "implementation": "fortran_amica17",
                "error": f"binary_sha_mismatch (got {_got_sha or None}, expected {_expected_sha})",
                **identity,
            })
            return

    workdir = Path(tempfile.mkdtemp(prefix="fortran_amica_"))

    def _cleanup():
        if os.environ.get("AMICA_KEEP_WORKDIR") != "1":
            shutil.rmtree(workdir, ignore_errors=True)

    try:
        data_dir = workdir / "data"
        out_dir = workdir / "out"
        data_dir.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)

        if isinstance(X, np.ndarray):
            fio.write_fdt(X, data_dir / "data.fdt", dtype=fdt_dtype)
        else:
            fio.write_fdt(X, data_dir / "data.fdt")
        fio.write_param(
            workdir / "amica.param",
            files=str(data_dir / "data.fdt"),
            outdir=str(out_dir) + "/",
            n_channels=n_comp,
            n_samples=n_samples,
            block_size=block_size,
            do_sphere=1,
            do_mean=1,
            doPCA=1,
            pcakeep=n_comp,
            num_mix_comps=n_mix,
            max_iter=cfg["max_iter"],
            do_newton=int(bool(cfg.get("do_newton", True))),
            newt_start=50,
            newt_ramp=10,
            lrate=cfg.get("lrate", 0.1),
            rholrate=0.05,
            rho0=1.5,
            minrho=1.0,
            maxrho=2.0,
            pdftype=0,
            num_models=1,
            max_threads=threads_requested,
            writestep=writestep,
            write_LLt=0,
            fix_init=1,
            dble_data=dble_data,
            use_min_dll=0,
            use_grad_norm=0,
            minlrate=minlrate,
            min_grad_norm=min_grad_norm,
        )

        use_gnu_time = os.path.exists(gnu_time)
        mpi_cmd = [mpirun, "--bind-to", "none", "-np", "1", amica_bin, str(workdir / "amica.param")]
        cmd = ([gnu_time, "-v"] if use_gnu_time else []) + mpi_cmd
        run_env = dict(os.environ)
        run_env["AMICA_THREADS"] = str(threads_requested)
        run_env["OMP_NUM_THREADS"] = str(threads_requested)
        for _blas_var in _FORTRAN_BLAS_THREAD_VARS:
            run_env[_blas_var] = "1"
        _thr_obs = start_thread_observer(
            include_children=True,
            target_comm=os.path.basename(amica_bin),
        )
        elapsed: float | None = None
        try:
            t0 = time.perf_counter()
            cp = subprocess.run(cmd, capture_output=True, text=True, env=run_env)
            elapsed = time.perf_counter() - t0
        finally:
            _thr_stats = stop_thread_observer(_thr_obs, fit_wall_s=elapsed)
    except BaseException:
        _cleanup()
        raise

    def _error(reason: str):
        row = {
            "implementation": "fortran_amica17",
            "error": reason,
            "returncode": cp.returncode,
            "cmd": " ".join(cmd),
            "fit_time_s": float(elapsed),
            "stderr": (cp.stderr or "")[-2000:],
            "stdout": (cp.stdout or "")[-1000:],
        }
        row.update(identity)
        write_result(args.output, row)
        _cleanup()

    if cp.returncode != 0:
        _error(f"nonzero_exit (returncode={cp.returncode})")
        return

    gnu_time_max_rss_gb: float | None = None
    if use_gnu_time:
        maxrss_kb = _parse_maxrss_kb(cp.stderr)
        if maxrss_kb is None:
            _error("no_maxrss (GNU /usr/bin/time -v did not print Maximum resident set size)")
            return
        peak_gb = maxrss_kb / (1024 ** 2)  # KiB -> GiB
        gnu_time_max_rss_gb = float(peak_gb)
    else:
        ru_raw = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss or None
        if ru_raw is None:
            _error("no_maxrss (neither GNU /usr/bin/time -v nor getrusage returned a value)")
            return
        # R1-21: macOS (darwin) reports ru_maxrss in bytes; Linux reports KiB.
        div = 1024 ** 3 if sys.platform == "darwin" else 1024 ** 2
        peak_gb = float(ru_raw) / div

    try:
        res = fio.read_fortran_results(out_dir, n_components=n_comp, n_mixtures=n_mix)
        W = np.asarray(res["W"], dtype=float)
        ll = list(np.asarray(res.get("LL_clean", []), dtype=float).flatten())
    except Exception as exc:
        _error(f"output_read_failed ({type(exc).__name__}: {exc})")
        return
    if W is None or W.shape != (n_comp, n_comp):
        _error(f"bad_W_shape (got {None if W is None else W.shape}, expected {(n_comp, n_comp)})")
        return
    if not np.isfinite(W).all():
        _error("nonfinite_W (unmixing matrix has NaN/Inf entries)")
        return
    if not ll or not np.all(np.isfinite(ll)):
        _error("no_finite_ll (log-likelihood trace missing or non-finite)")
        return

    out = {
        "implementation": "fortran_amica17",
        "n_components": int(n_comp),
        "n_samples": int(n_samples),
        "max_iter": cfg["max_iter"],
        "fit_time_s": float(elapsed),
        "iteration_times": None,
        **compute_iter_timing_breakdown(elapsed, int(len(ll)), None),
        "peak_rss_gb": float(peak_gb),
        "baseline_rss_gb": 0.0,
        "delta_rss_gb": float(peak_gb),
        "gnu_time_max_rss_gb": gnu_time_max_rss_gb,
        "cgroup_peak_gb": cgroup_peak_gb(),
        "peak_vram_gb": None,
        "peak_vram_reserved_gb": None,
        "nvml_peak_vram_gb": None,
        "nvml_post_init_gb": None,
        "ll_final": float(ll[-1]) if ll else float("nan"),
        "ll_history": ll,
        "W": W.tolist() if W is not None else None,
        "device": "cpu",
        "dtype": "float64",  # AMICA 1.7 computes in float64 (float64 .fdt input when dble_data=1)
        "n_iter": int(len(ll)),
        "threads_observed": _thr_stats["threads_observed"],
        "threads_active_est": _thr_stats["threads_active_est"],
    }
    out.update(identity)
    write_result(args.output, out)
    _cleanup()


if __name__ == "__main__":
    main()
