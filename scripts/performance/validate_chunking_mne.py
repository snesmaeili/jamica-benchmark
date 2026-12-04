"""Validate chunked E-step on MNE sample dataset (clean EEG).

Runs AMICA with ``chunk_size=None`` (full-batch) and ``chunk_size=1024``
(chunked) in TWO SEPARATE FRESH SUBPROCESSES on the SAME data, SAME random
seed, and SAME ``max_iter`` (R4-04), so ``ru_maxrss`` is measured per-mode
without high-water-mark contamination or warm XLA/MNE cache leakage.

Reports (R4-02 / R4-04):
  - monotonic wall time (``time.perf_counter`` + ``jax.block_until_ready``)
  - platform-correct process peak RSS (bytes on macOS, KiB on Linux) & VRAM
  - LL trajectory per iteration (side by side)
  - true Frobenius relative error ``||W_chunk - W_full||_F / ||W_full||_F``
    AND separate max-element (l_inf) relative ratio in both whitened and
    sensor spaces
  - topoplot agreement
  - full ``jamica`` / environment provenance in ``summary.json``
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def peak_rss_gb() -> float:
    """Platform-correct process high-water RSS in GiB (bytes on macOS, KiB on Linux)."""
    ru = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    scale = 1.0 if sys.platform == "darwin" else 1024.0
    return ru * scale / (1024.0 ** 3)


def frobenius_rel_error(W_chunk: np.ndarray, W_full: np.ndarray) -> float:
    """True Frobenius relative error ||W_chunk - W_full||_F / ||W_full||_F (R4-02)."""
    denom = float(np.linalg.norm(W_full, ord="fro"))
    return float(np.linalg.norm(W_chunk - W_full, ord="fro") / max(denom, 1e-20))


def max_abs_rel_error(W_chunk: np.ndarray, W_full: np.ndarray) -> float:
    """Max-element (l_inf) relative error max|W_chunk - W_full| / max|W_full| (R4-02)."""
    denom = float(np.max(np.abs(W_full)))
    return float(np.max(np.abs(W_chunk - W_full)) / max(denom, 1e-20))


def sensor_W(ica) -> np.ndarray:
    """Construct sensor-space unmixing: W @ pca_components[:n_comp] @ diag(1/pre_whitener)."""
    pw = np.asarray(ica.pre_whitener_, dtype=float).flatten()
    pca = np.asarray(ica.pca_components_[: ica.n_components_], dtype=float)
    return np.asarray(ica.unmixing_matrix_, dtype=float) @ pca / pw[None, :]


def _load_and_preprocess_raw(raw_path: str | None = None):
    import mne

    if raw_path:
        raw = mne.io.read_raw_fif(raw_path, preload=True, verbose=False)
    else:
        sample_path = mne.datasets.sample.data_path()
        raw = mne.io.read_raw_fif(
            str(sample_path / "MEG" / "sample" / "sample_audvis_raw.fif"),
            preload=True,
            verbose=False,
        )
    raw.pick_types(eeg=True, exclude="bads")
    raw.filter(1, 40, verbose=False)
    raw.set_eeg_reference("average", verbose=False)
    return raw


def _sync_jax(ica) -> None:
    """Block until JAX device work completes so perf_counter captures full fit time."""
    if "jax" not in sys.modules:
        return
    try:
        import jax

        res = getattr(ica, "amica_result_", None)
        if res is not None:
            for attr in ("unmixing_matrix_white_", "W_", "log_likelihood"):
                val = getattr(res, attr, None)
                if val is not None:
                    jax.block_until_ready(val)
    except Exception:
        pass


def _peak_vram_gb() -> float | None:
    if "jax" not in sys.modules:
        return None
    try:
        import jax

        gpus = jax.devices("gpu")
        if gpus:
            stats = gpus[0].memory_stats()
            if stats and "peak_bytes_in_use" in stats:
                return float(stats["peak_bytes_in_use"]) / (1024.0 ** 3)
    except Exception:
        pass
    return None


def _run_worker(args: argparse.Namespace) -> int:
    """Execute ONE mode (full_batch or chunked) inside an isolated process."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from jamica import fit_ica
    from amica_python.benchmark.provenance import (
        capture_effective_chunk_size,
        full_run_provenance,
    )

    chunk_size = None if args.mode == "full" else int(args.chunk_size)
    label = "FULL-BATCH" if chunk_size is None else f"CHUNKED (chunk={chunk_size})"
    print(f"\n{'='*60}\n{label} (chunk_size={chunk_size}, pid={os.getpid()})\n{'='*60}")

    raw = _load_and_preprocess_raw(args.raw_path)
    n_comp = min(int(args.n_components), raw.info["nchan"] - 1)
    print(f"Data: {raw.info['nchan']} EEG ch, {raw.n_times} samples, {raw.info['sfreq']} Hz")
    print(f"Using {n_comp} components")

    gc.collect()
    rss_before = peak_rss_gb()
    t0 = time.perf_counter()
    with capture_effective_chunk_size() as cs:
        ica = fit_ica(
            raw,
            n_components=n_comp,
            max_iter=int(args.max_iter),
            num_mix=3,
            random_state=int(args.seed),
            fit_params={"lrate": 0.01, "chunk_size": chunk_size},
        )
        _sync_jax(ica)
    wall = time.perf_counter() - t0
    rss_peak = peak_rss_gb()
    rss_delta = max(0.0, rss_peak - rss_before)
    vram_peak = _peak_vram_gb()

    ll = np.asarray(ica.amica_result_.log_likelihood, dtype=float)
    rho = np.asarray(ica.amica_result_.rho_, dtype=float)
    W = np.asarray(ica.unmixing_matrix_, dtype=float)
    Ws = sensor_W(ica)

    print(f"  wall: {wall:.2f}s")
    print(f"  peak RSS: {rss_peak:.3f} GiB (before={rss_before:.3f}, delta=+{rss_delta:.3f})")
    if vram_peak is not None:
        print(f"  peak VRAM: {vram_peak:.3f} GiB")
    print(f"  LL trajectory: first={ll[0]:.6f} final={ll[-1]:.6f}")
    print(f"  n_iter: {ica.amica_result_.n_iter} | converged: {ica.amica_result_.converged}")
    print(f"  rho range: [{rho.min():.3f}, {rho.max():.3f}]")
    print(f"  rho floor: {int(np.sum(np.isclose(rho, 1.0, atol=1e-6)))}/{rho.size}")

    if args.topo_png:
        try:
            fig = ica.plot_components(picks=range(min(20, n_comp)), show=False)
            if isinstance(fig, list):
                fig = fig[0]
            fig.savefig(args.topo_png, dpi=120)
            plt.close(fig)
        except Exception as exc:
            print(f"  warning: topoplot skipped ({exc})")

    np.savez(args.out_npz, W=W, Ws=Ws, ll=ll, rho=rho)

    prov = full_run_provenance(
        requested_chunk_size=cs["requested_chunk_size"],
        effective_chunk_size=cs["effective_chunk_size"],
    )
    payload = {
        "mode": args.mode,
        "pid": int(os.getpid()),
        "chunk_size": chunk_size,
        "effective_chunk_size": cs["effective_chunk_size"],
        "n_components": int(n_comp),
        "n_samples": int(raw.n_times),
        "n_channels": int(raw.info["nchan"]),
        "sfreq": float(raw.info["sfreq"]),
        "max_iter": int(args.max_iter),
        "seed": int(args.seed),
        "wall_s": float(wall),
        "rss_before_gb": float(rss_before),
        "peak_rss_gb": float(rss_peak),
        "rss_delta_gb": float(rss_delta),
        "peak_vram_gb": float(vram_peak) if vram_peak is not None else None,
        "ll_first": float(ll[0]),
        "ll_final": float(ll[-1]),
        "n_iter": int(ica.amica_result_.n_iter),
        "converged": bool(ica.amica_result_.converged),
        "provenance": prov,
    }
    Path(args.out_json).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0


def run_validation(
    *,
    out_dir: str | Path,
    raw_path: str | None = None,
    max_iter: int = 100,
    n_components: int = 30,
    chunk_size: int = 1024,
    seed: int = 42,
    skip_plots: bool = False,
) -> dict:
    """Spawn two fresh subprocesses (full-batch and chunked) and write summary.json."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    script_path = Path(__file__).resolve()

    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = os.pathsep.join([str(REPO_ROOT)] + ([existing_pp] if existing_pp else []))

    results = {}
    arrays = {}
    for mode in ("full", "chunked"):
        sub_json = out_path / f"_worker_{mode}.json"
        sub_npz = out_path / f"_worker_{mode}.npz"
        cmd = [
            sys.executable,
            str(script_path),
            "--worker",
            "--mode", mode,
            "--max-iter", str(int(max_iter)),
            "--n-components", str(int(n_components)),
            "--chunk-size", str(int(chunk_size)),
            "--seed", str(int(seed)),
            "--out-json", str(sub_json),
            "--out-npz", str(sub_npz),
        ]
        if raw_path:
            cmd.extend(["--raw-path", str(raw_path)])
        if not skip_plots:
            topo_name = "topoplots_full.png" if mode == "full" else "topoplots_chunk.png"
            cmd.extend(["--topo-png", str(out_path / topo_name)])

        cp = subprocess.run(cmd, env=env, check=False)
        if cp.returncode != 0:
            raise RuntimeError(f"Worker subprocess for mode={mode!r} failed with exit code {cp.returncode}")
        results[mode] = json.loads(sub_json.read_text(encoding="utf-8"))
        arrays[mode] = dict(np.load(sub_npz))
        sub_json.unlink(missing_ok=True)
        sub_npz.unlink(missing_ok=True)

    r_full = results["full"]
    r_chunk = results["chunked"]
    W_full, Ws_full, ll_full = arrays["full"]["W"], arrays["full"]["Ws"], arrays["full"]["ll"]
    W_chunk, Ws_chunk, ll_chunk = arrays["chunked"]["W"], arrays["chunked"]["Ws"], arrays["chunked"]["ll"]

    w_frob = frobenius_rel_error(W_chunk, W_full)
    ws_frob = frobenius_rel_error(Ws_chunk, Ws_full)
    w_linf = max_abs_rel_error(W_chunk, W_full)
    ws_linf = max_abs_rel_error(Ws_chunk, Ws_full)
    n_common = min(len(ll_full), len(ll_chunk))
    ll_diff_final = float(abs(ll_chunk[-1] - ll_full[-1]))
    ll_traj_max = float(np.max(np.abs(ll_chunk[:n_common] - ll_full[:n_common]))) if n_common else float("nan")

    peak_rss_ratio = (
        float(r_full["peak_rss_gb"] / r_chunk["peak_rss_gb"])
        if r_chunk["peak_rss_gb"] > 0
        else None
    )
    delta_rss_ratio = (
        float(r_full["rss_delta_gb"] / r_chunk["rss_delta_gb"])
        if r_chunk["rss_delta_gb"] > 0
        else None
    )
    wall_ratio = float(r_chunk["wall_s"] / r_full["wall_s"]) if r_full["wall_s"] > 0 else None

    print(f"\n{'='*60}\nCOMPARISON (isolated subprocesses: full pid={r_full['pid']}, chunked pid={r_chunk['pid']})\n{'='*60}")
    print(f"||W_chunk - W_full||_F   / ||W_full||_F    = {w_frob:.3e}")
    print(f"||Ws_chunk - Ws_full||_F / ||Ws_full||_F   = {ws_frob:.3e}")
    print(f"max|W_chunk - W_full|    / max|W_full|     = {w_linf:.3e}")
    print(f"max|Ws_chunk - Ws_full|  / max|Ws_full|    = {ws_linf:.3e}")
    print(f"|LL_final chunk - full|                    = {ll_diff_final:.3e}")
    print(f"Wall ratio (chunk/full):                   {wall_ratio:.2f}x" if wall_ratio is not None else "Wall ratio: N/A")
    print(f"Peak RSS ratio (full/chunk):               {peak_rss_ratio:.2f}x" if peak_rss_ratio is not None else "Peak RSS ratio: N/A")
    if delta_rss_ratio is not None:
        print(f"Incremental RSS ratio (full/chunk):        {delta_rss_ratio:.2f}x")
    else:
        print(f"Incremental RSS ratio (full/chunk):        N/A (chunk rss_delta_gb={r_chunk['rss_delta_gb']:.4f})")

    if not skip_plots:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(ll_full, "b-", label="full-batch (chunk_size=None)", lw=2)
        ax.plot(ll_chunk, "r--", label=f"chunked (chunk={chunk_size})", lw=2)
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Log-likelihood")
        ax.set_title("Full-batch vs chunked E-step on MNE sample dataset")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.savefig(out_path / "ll_trajectory.png", dpi=120, bbox_inches="tight")
        plt.close(fig)

    summary = {
        "max_iter": int(max_iter),
        "n_components": int(r_full["n_components"]),
        "n_samples": int(r_full["n_samples"]),
        "n_channels": int(r_full["n_channels"]),
        "sfreq": float(r_full["sfreq"]),
        "seed": int(seed),
        "isolated_subprocesses": True,
        "full_batch": {k: v for k, v in r_full.items() if k != "provenance"},
        "chunked": {k: v for k, v in r_chunk.items() if k != "provenance"},
        "parity": {
            "W_frobenius_rel_err": float(w_frob),
            "W_sensor_frobenius_rel_err": float(ws_frob),
            "W_max_abs_rel_err": float(w_linf),
            "W_sensor_max_abs_rel_err": float(ws_linf),
            "W_rel_err": float(w_frob),
            "W_sensor_rel_err": float(ws_frob),
            "ll_diff_final": float(ll_diff_final),
            "ll_traj_max_abs_diff": float(ll_traj_max),
        },
        "speed": {
            "wall_ratio_chunk_over_full": wall_ratio,
            "peak_rss_ratio_full_over_chunk": peak_rss_ratio,
            "rss_delta_ratio_full_over_chunk": delta_rss_ratio,
        },
        "provenance": {
            "full_batch": r_full["provenance"],
            "chunked": r_chunk["provenance"],
        },
    }
    (out_path / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nFiles saved to {out_path}/")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--mode", choices=("full", "chunked"), default="full", help=argparse.SUPPRESS)
    parser.add_argument("--out-json", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--out-npz", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--topo-png", type=str, default=None, help=argparse.SUPPRESS)

    parser.add_argument("--out-dir", type=str, default=os.environ.get("AMICA_CHUNKING_OUT", "results/mne_chunking_release"))
    parser.add_argument("--raw-path", type=str, default=None, help="Optional .fif path (default: MNE sample dataset)")
    parser.add_argument("--max-iter", type=int, default=100)
    parser.add_argument("--n-components", type=int, default=30)
    parser.add_argument("--chunk-size", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-plots", action="store_true")
    args = parser.parse_args(argv)

    if args.worker:
        return _run_worker(args)
    run_validation(
        out_dir=args.out_dir,
        raw_path=args.raw_path,
        max_iter=args.max_iter,
        n_components=args.n_components,
        chunk_size=args.chunk_size,
        seed=args.seed,
        skip_plots=args.skip_plots,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
