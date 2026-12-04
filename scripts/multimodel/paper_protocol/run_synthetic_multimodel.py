"""Synthetic tier: stationary vs non-stationary multi-model AMICA (Table S7, Fig 5).

Paper protocol ported from the archived `amica-mm` campaign to the released
`jamica` package. Generates a STATIONARY single-ICA-mixture and a NON-STATIONARY
concatenation of K distinct mixtures (known switch times + ground-truth A_k / S_k),
fits AMICA for H = 1..Hmax on each, and computes per H:
  - LL(H), N_eff(H), switching/dwell  (stationarity signature; amica_python.benchmark.stationarity)
  - ground-truth model error (1 - mean matched |r_topo|), SIR (dB), symmetric-KL
    of source PDFs using injective one-to-one Hungarian regime-to-model alignment
    and per-model whitened centers c_[h]
  - regime assignment accuracy, Adjusted Rand Index (ARI), transition-boundary F1
    (+/-1 s tolerance), unmatched extra-model posterior mass (for H > K), and
    unified weight-collapse indicators (N_eff < 1.05 or min_prior < 0.02)

Expectation (Hsu et al. 2018): non-stationary -> error/SIR/KL/ARI improve up to H=K
then flatten, N_eff>1, switching present; stationary -> flat in H, N_eff~1, ~no switching.
Saves synthetic_summary.json (+ a contrast figure when matplotlib is available).

Published protocol (10 seeds, decoupled data_seed and fit_seed):
  python run_synthetic_multimodel.py --n-components 16 --tseg 25000 --n-regimes 3 \
      --max-h 10 --max-iter 2000 --data-seed 0 --fit-seed 1000 --out-dir <root>/synthetic/seed0

Aggregate all seed summaries into one canonical 10-seed archive:
  python run_synthetic_multimodel.py --aggregate-dir <root>/synthetic
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score

_REPO_ROOT = Path(__file__).resolve().parents[3]
for _p in (str(_REPO_ROOT), str(_REPO_ROOT / "benchmark" / "mne_synthetic")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import score_ground_truth as sgt  # noqa: E402  (benchmark/mne_synthetic/score_ground_truth.py)
from amica_python.benchmark import stationarity as st  # noqa: E402  (harness metrics)
from amica_python.benchmark.provenance import (  # noqa: E402
    collect_jamica_provenance,
    configure_and_verify_backend,
)
from scripts.validation.provenance import collect_provenance  # noqa: E402

WEIGHT_COLLAPSE_NEFF_THRESHOLD = 1.05
WEIGHT_COLLAPSE_MIN_PRIOR_THRESHOLD = 0.02
LL_DEFINITION = "pre_update_last_history_entry"


def _harness_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(_REPO_ROOT), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
        )
        return out.stdout.strip() if out.returncode == 0 and out.stdout.strip() else None
    except Exception:
        return None


def _sha256_array(arr: np.ndarray) -> str:
    norm = np.ascontiguousarray(np.asarray(arr, dtype="<f8"))
    header = f"{norm.dtype.str}|{norm.shape}".encode("ascii")
    return hashlib.sha256(header + norm.tobytes(order="C")).hexdigest()


def _infer_stop_reason(result, max_iter: int) -> str:
    explicit = getattr(result, "stop_reason", None)
    if explicit:
        return str(explicit)
    converged = bool(getattr(result, "converged", False))
    n_iter = int(getattr(result, "n_iter", 0))
    if converged:
        return "converged"
    if n_iter >= int(max_iter):
        return "max_iter"
    return "early_stop"


def _gen_regime(n, T, rng):
    """One stationary ICA regime: distinct random mixing of Laplacian sources."""
    A = rng.standard_normal((n, n))
    S = rng.laplace(size=(n, T))
    return A, S


def gen_stationary(n, T, seed):
    rng = np.random.default_rng(seed)
    A, S = _gen_regime(n, T, rng)
    X = A @ S
    regimes = [{"A": A, "S": S, "sl": slice(0, T)}]
    return X, regimes


def gen_nonstationary(n, Tseg, K, seed):
    rng = np.random.default_rng(seed + 100)
    blocks, regimes = [], []
    for k in range(K):
        A, S = _gen_regime(n, Tseg, rng)
        blocks.append(A @ S)
        regimes.append({"A": A, "S": S, "sl": slice(k * Tseg, (k + 1) * Tseg)})
    X = np.concatenate(blocks, axis=1)
    return X, regimes


def _per_model_sources(result, X):
    """Recovered sources per model: shape ``(H, n, T)``.

    Matches ``jamica.solver._compute_sources`` by applying ``data_scale``,
    subtracting ``mean_``, projecting through ``whitener_``, subtracting each
    model's whitened center ``c_[h]``, and applying ``unmixing_matrix_white_[h]``.
    Falls back to sensor-space unmixing only for simplified mocks lacking
    ``whitener_`` / ``unmixing_matrix_white_``.
    """
    data_scale = float(getattr(result, "data_scale", 1.0))
    mean_ = np.asarray(result.mean_, dtype=np.float64)
    Xc = np.asarray(X, dtype=np.float64) * data_scale - mean_[:, None]

    whitener = getattr(result, "whitener_", None)
    W_white = getattr(result, "unmixing_matrix_white_", None)
    c_raw = getattr(result, "c_", None)
    if whitener is not None and W_white is not None:
        Xw = np.asarray(whitener, dtype=np.float64) @ Xc
        Ww = np.asarray(W_white, dtype=np.float64)
        if Ww.ndim == 2:
            Ww = Ww[None]
        if c_raw is not None:
            c = np.asarray(c_raw, dtype=np.float64)
            if c.ndim == 1:
                c = c[None]
            return np.stack([Ww[h] @ (Xw - c[h][:, None]) for h in range(Ww.shape[0])])
        return np.stack([Ww[h] @ Xw for h in range(Ww.shape[0])])

    Wsens = np.asarray(result.unmixing_matrix_sensor_, dtype=np.float64)
    if Wsens.ndim == 2:
        Wsens = Wsens[None]
    if c_raw is not None:
        c = np.asarray(c_raw, dtype=np.float64)
        if c.ndim == 1:
            c = c[None]
        return np.stack([Wsens[h] @ (Xc - c[h][:, None]) for h in range(Wsens.shape[0])])
    return np.stack([Wsens[h] @ Xc for h in range(Wsens.shape[0])])


def _transition_boundaries(labels: np.ndarray) -> np.ndarray:
    labels = np.asarray(labels, dtype=np.int64)
    if labels.size < 2:
        return np.empty(0, dtype=np.int64)
    return np.flatnonzero(labels[1:] != labels[:-1]).astype(np.int64) + 1


def _transition_boundary_metrics(
    true_labels: np.ndarray,
    pred_labels: np.ndarray,
    tolerance_samples: int,
) -> dict[str, float | int]:
    """One-to-one transition-boundary precision/recall/F1 within tolerance_samples."""
    true_b = _transition_boundaries(true_labels)
    pred_b = _transition_boundaries(pred_labels)
    n_matched = 0
    if true_b.size and pred_b.size:
        dists = np.abs(true_b[:, None] - pred_b[None, :])
        n_assign = min(true_b.size, pred_b.size)
        invalid = n_assign * (tolerance_samples + 1) + 1
        costs = np.where(dists <= tolerance_samples, dists, invalid)
        r_idx, c_idx = linear_sum_assignment(costs)
        n_matched = sum(
            1 for ri, ci in zip(r_idx, c_idx) if dists[ri, ci] <= tolerance_samples
        )
    if true_b.size == 0 and pred_b.size == 0:
        precision = recall = f1 = 1.0
    elif true_b.size == 0 or pred_b.size == 0:
        precision = recall = f1 = 0.0
    else:
        precision = float(n_matched / pred_b.size)
        recall = float(n_matched / true_b.size)
        f1 = float(2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "transition_boundary_precision": precision,
        "transition_boundary_recall": recall,
        "transition_boundary_f1": f1,
        "n_true_transitions": int(true_b.size),
        "n_pred_transitions": int(pred_b.size),
    }


def _score_fit(result, X, regimes, sfreq, *, max_iter: int = 2000):
    """Ground-truth + stationarity metrics for one fitted H-model result."""
    gm = np.atleast_1d(np.asarray(result.gm_, dtype=float))
    H = gm.shape[0]
    K = len(regimes)
    ll_arr = np.asarray(result.log_likelihood, dtype=float)
    ll = float(ll_arr[-1]) if ll_arr.size else float("nan")

    # posteriors p(h|t): (H, T); single-model -> a row of ones
    v = result.model_posteriors_
    T = X.shape[1]
    v = np.ones((1, T), dtype=float) if v is None else np.asarray(v, dtype=float)
    if v.ndim == 1:
        v = v[None, :]

    mix = np.asarray(result.mixing_matrix_sensor_, dtype=float)
    if mix.ndim == 2:
        mix = mix[None]
    src = _per_model_sources(result, X)  # (H, n, T)

    # Strictly injective one-to-one Hungarian regime-to-model alignment
    # maximising posterior mass of model h inside true regime k.
    mass = np.zeros((K, H), dtype=float)
    true_labels = np.empty(T, dtype=np.int64)
    for k, reg in enumerate(regimes):
        sl = reg["sl"]
        true_labels[sl] = k
        mass[k, :] = v[:, sl].sum(axis=1)
    row_ind, col_ind = linear_sum_assignment(-mass)
    regime_to_model = {int(k): int(h) for k, h in zip(row_ind, col_ind)}
    matched_models = set(regime_to_model.values())

    errs, sirs, kls = [], [], []
    for k in sorted(regime_to_model):
        reg = regimes[k]
        h = regime_to_model[k]
        sl = reg["sl"]
        topo = sgt.hungarian_match_topographies(reg["A"], mix[h])
        col, sgn = topo["col_idx_in_hat"], topo["signs"]
        S_hat_reg = src[h][:, sl]
        errs.append(1.0 - float(np.mean(topo["r_topo_abs"])))
        sirs.append(float(np.median(sgt.sir_db(reg["S"], S_hat_reg, col, sgn))))
        kls.append(float(np.nanmedian(sgt.symmetric_kl_pdf(reg["S"], S_hat_reg, col, sgn))))

    pred_labels = np.argmax(v, axis=0).astype(np.int64)
    expected_model_for_t = np.array(
        [regime_to_model.get(int(k), -1) for k in true_labels], dtype=np.int64
    )
    regime_accuracy = float(np.mean(pred_labels == expected_model_for_t))
    regime_ari = float(adjusted_rand_score(true_labels, pred_labels))
    boundary_tol = max(1, int(round(1.0 * float(sfreq))))
    boundary_metrics = _transition_boundary_metrics(
        true_labels, pred_labels, tolerance_samples=boundary_tol
    )

    unmatched_models = [h for h in range(H) if h not in matched_models]
    unmatched_model_mass = float(sum(gm[h] for h in unmatched_models))
    unmatched_posterior_mass = (
        float(v[unmatched_models, :].sum() / float(T)) if unmatched_models else 0.0
    )

    summ = st.stationarity_summary(gm, v, sfreq)
    n_eff = float(summ["n_eff"])
    min_prior = float(np.min(gm)) if gm.size else float("nan")
    weight_collapse = bool(
        H > 1
        and (
            (np.isfinite(n_eff) and n_eff < WEIGHT_COLLAPSE_NEFF_THRESHOLD)
            or (np.isfinite(min_prior) and min_prior < WEIGHT_COLLAPSE_MIN_PRIOR_THRESHOLD)
        )
    )
    converged = bool(getattr(result, "converged", False))
    stop_reason = _infer_stop_reason(result, max_iter)

    return {
        "H": H,
        "ll": ll,
        "ll_definition": LL_DEFINITION,
        "model_error": float(np.mean(errs)),  # 1 - mean matched |r_topo| across injective pairs
        "sir_db": float(np.mean(sirs)),
        "symmetric_kl": float(np.mean(kls)),
        "matched_regime_to_model": {str(k): int(h) for k, h in sorted(regime_to_model.items())},
        "n_matched_regimes": int(len(regime_to_model)),
        "n_unmatched_regimes": int(max(0, K - len(regime_to_model))),
        "unmatched_model_mass": unmatched_model_mass,
        "unmatched_posterior_mass": unmatched_posterior_mass,
        "regime_accuracy": regime_accuracy,
        "regime_ari": regime_ari,
        **boundary_metrics,
        "n_eff": n_eff,
        "min_prior": min_prior,
        "weight_collapse": weight_collapse,
        "switching_rate_hz": summ["switching_rate_hz"],
        "mean_dwell_s": summ["mean_dwell_s"],
        "posterior_entropy_mean": summ["posterior_entropy_mean"],
        "gm": gm.tolist(),
        "n_iter": int(result.n_iter),
        "max_iter": int(max_iter),
        "converged": converged,
        "stop_reason": stop_reason,
    }


def _configure_backend() -> tuple[str, str, str, str]:
    no_jax = os.environ.get("JAMICA_NO_JAX", "0") == "1"
    plat = os.environ.get("JAX_PLATFORMS", "cpu").strip().lower()
    req_backend = "numpy" if no_jax else "jax"
    req_device = "gpu" if (not no_jax and plat in ("cuda", "gpu", "rocm")) else "cpu"
    os.environ.setdefault("JAX_ENABLE_X64", "1")
    actual_backend, runtime_device = configure_and_verify_backend(req_backend, req_device)
    return req_backend, req_device, actual_backend, runtime_device


def run_dataset(name, X, regimes, max_h, max_iter, fit_seed, sfreq):
    from jamica import Amica, AmicaConfig

    print(f"\n=== {name}: X={X.shape}, regimes={len(regimes)}, fit_seed={fit_seed} ===")
    rows = []
    last_solver = None
    for H in range(1, max_h + 1):
        cfg = AmicaConfig(
            num_models=H,
            max_iter=max_iter,
            num_mix_comps=3,
            dtype="float64",
            do_reject=False,
            do_newton=True,
            do_sphere=True,
            do_mean=True,
        )
        solver = Amica(cfg, random_state=fit_seed)
        res = solver.fit(X)
        last_solver = solver
        row = _score_fit(res, X, regimes, sfreq, max_iter=max_iter)
        row["fit_seed"] = int(fit_seed)
        row["requested_chunk_size"] = cfg.chunk_size
        row["effective_chunk_size"] = getattr(solver, "effective_chunk_size_", None)
        rows.append(row)
        print(
            f"  H={H}: LL={row['ll']:.4f}  err={row['model_error']:.3f}  "
            f"SIR={row['sir_db']:.1f}dB  acc={row['regime_accuracy']:.3f}  "
            f"ARI={row['regime_ari']:.3f}  F1={row['transition_boundary_f1']:.3f}  "
            f"N_eff={row['n_eff']:.2f}  stop={row['stop_reason']} ({row['n_iter']})"
        )
    return rows, last_solver


def aggregate_seed_archive(seeds_root: Path, output_path: Path | None = None) -> dict:
    """Aggregate all ``seed*/synthetic_summary.json`` files into one canonical archive."""
    seed_files = sorted(Path(seeds_root).glob("seed*/synthetic_summary.json"))
    if not seed_files:
        raise FileNotFoundError(f"no seed*/synthetic_summary.json under {seeds_root}")

    records = [json.loads(p.read_text(encoding="utf-8")) for p in seed_files]
    metrics = (
        "ll",
        "model_error",
        "sir_db",
        "symmetric_kl",
        "regime_accuracy",
        "regime_ari",
        "transition_boundary_f1",
        "unmatched_model_mass",
        "n_eff",
    )

    def _summarize(branch: str) -> list[dict]:
        by_h: dict[int, list[dict]] = {}
        for rec in records:
            for row in rec.get(branch, []):
                by_h.setdefault(int(row["H"]), []).append(row)
        summary_rows = []
        for H in sorted(by_h):
            h_rows = by_h[H]
            entry: dict[str, object] = {
                "H": H,
                "n_seeds": len(h_rows),
                "n_weight_collapse": int(
                    sum(1 for r in h_rows if bool(r.get("weight_collapse", False)))
                ),
            }
            for key in metrics:
                vals = np.asarray(
                    [float(r[key]) for r in h_rows if key in r and r[key] is not None],
                    dtype=float,
                )
                vals = vals[np.isfinite(vals)]
                if vals.size:
                    q25, med, q75 = np.quantile(vals, (0.25, 0.50, 0.75))
                    entry[f"{key}_median"] = float(med)
                    entry[f"{key}_q25"] = float(q25)
                    entry[f"{key}_q75"] = float(q75)
                    entry[f"{key}_iqr"] = float(q75 - q25)
                    entry[f"{key}_min"] = float(np.min(vals))
                    entry[f"{key}_max"] = float(np.max(vals))
            summary_rows.append(entry)
        return summary_rows

    archive = {
        "schema_version": 1,
        "n_seeds": len(records),
        "seed_files": [str(p) for p in seed_files],
        "data_seeds": [
            r.get("config", {}).get("data_seed", r.get("config", {}).get("seed"))
            for r in records
        ],
        "fit_seeds": [
            r.get("config", {}).get("fit_seed", r.get("config", {}).get("seed"))
            for r in records
        ],
        "stationary_by_H": _summarize("stationary"),
        "non_stationary_by_H": _summarize("non_stationary"),
    }
    target = output_path or (Path(seeds_root) / "synthetic_10seed_summary.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(archive, indent=2) + "\n", encoding="utf-8")
    return archive


def _plot(stat_rows, ns_rows, out_dir, n_regimes):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # the figure is a convenience; the JSON is the deliverable
        print(f"[synthetic] matplotlib unavailable ({exc}); skipping the contrast figure")
        return None
    Hs = [r["H"] for r in ns_rows]
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.2))

    def series(rows, key):
        return [r[key] for r in rows]

    panels = [
        ("ll", "log-likelihood", "A. LL vs H"),
        ("model_error", "model error (1-|r_topo|)", "B. Model error vs H"),
        ("sir_db", "SIR (dB)", "C. SIR vs H"),
        ("symmetric_kl", "symmetric KL", "D. Source-PDF KL vs H"),
        ("n_eff", "N_eff (active models)", "E. N_eff vs H"),
        ("regime_ari", "Adjusted Rand Index", "F. Regime ARI vs H"),
    ]
    for ax, (key, ylab, title) in zip(axes.ravel(), panels):
        ax.plot(Hs, series(ns_rows, key), "o-", color="#e6550d", label="non-stationary")
        ax.plot(Hs, series(stat_rows, key), "s--", color="#3182bd", label="stationary")
        ax.axvline(n_regimes, color="#888", ls=":", lw=1, label=f"K={n_regimes}")
        ax.set_xlabel("Number of models, M")
        ax.set_ylabel(ylab)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=8, loc="best")
    fig.suptitle(
        f"Synthetic multi-model AMICA: stationary vs non-stationary (K={n_regimes} regimes)",
        fontweight="bold",
        y=1.0,
    )
    fig.subplots_adjust(left=0.06, right=0.98, top=0.9, bottom=0.08, wspace=0.28, hspace=0.35)
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / "fig_synthetic_stationarity_contrast.png"
    fig.savefig(p, dpi=160, bbox_inches="tight")
    fig.savefig(p.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    return p


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-components", type=int, default=16)
    ap.add_argument("--tseg", type=int, default=25000)
    ap.add_argument("--n-regimes", type=int, default=3)
    ap.add_argument("--max-h", type=int, default=10)
    ap.add_argument("--max-iter", type=int, default=2000)
    ap.add_argument(
        "--seed",
        type=int,
        default=0,
        help="legacy fallback seed used when --data-seed or --fit-seed is omitted",
    )
    ap.add_argument(
        "--data-seed",
        type=int,
        default=None,
        help="RNG seed for synthetic data generation (defaults to --seed)",
    )
    ap.add_argument(
        "--fit-seed",
        type=int,
        default=None,
        help="RNG seed for AMICA initialisation (defaults to --seed; decouple from --data-seed)",
    )
    ap.add_argument("--sfreq", type=float, default=250.0)
    ap.add_argument("--out-dir", type=Path, default=Path("results/multimodel_synthetic"))
    ap.add_argument(
        "--aggregate-dir",
        type=Path,
        default=None,
        help="aggregate all seed*/synthetic_summary.json under this dir into one 10-seed archive and exit",
    )
    args = ap.parse_args(argv)
    if args.data_seed is None:
        args.data_seed = int(args.seed)
    if args.fit_seed is None:
        args.fit_seed = int(args.seed)
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.aggregate_dir is not None:
        archive = aggregate_seed_archive(args.aggregate_dir)
        out = args.aggregate_dir / "synthetic_10seed_summary.json"
        print(f"[synthetic] aggregated {archive['n_seeds']} seeds -> {out}")
        return

    req_backend, req_device, actual_backend, runtime_device = _configure_backend()
    import jamica
    from jamica import AmicaConfig

    print(
        f"[synthetic] jamica {jamica.__version__} from {jamica.__file__} "
        f"(backend={actual_backend}, device={runtime_device}, "
        f"data_seed={args.data_seed}, fit_seed={args.fit_seed})"
    )
    n, K = args.n_components, args.n_regimes
    T_total = args.tseg * K
    X_stat, reg_stat = gen_stationary(n, T_total, args.data_seed)
    X_ns, reg_ns = gen_nonstationary(n, args.tseg, K, args.data_seed)
    input_data_sha256 = {
        "stationary": _sha256_array(X_stat),
        "non_stationary": _sha256_array(X_ns),
    }

    stat_rows, _ = run_dataset(
        "STATIONARY (single mixture)", X_stat, reg_stat, args.max_h, args.max_iter, args.fit_seed, args.sfreq
    )
    ns_rows, last_solver = run_dataset(
        f"NON-STATIONARY ({K} regimes)", X_ns, reg_ns, args.max_h, args.max_iter, args.fit_seed, args.sfreq
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    jamica_prov = collect_jamica_provenance(
        solver=last_solver,
        expected_backend=req_backend,
        expected_device=req_device,
    )
    repositories = [_REPO_ROOT]
    package_repo = os.environ.get("AMICA_PACKAGE_REPO")
    if package_repo:
        repositories.append(Path(package_repo))
    system_prov = collect_provenance(command=sys.argv, repositories=repositories)
    summary = {
        "config": {
            "n_components": args.n_components,
            "tseg": args.tseg,
            "n_regimes": args.n_regimes,
            "max_h": args.max_h,
            "max_iter": args.max_iter,
            "seed": args.seed,
            "data_seed": args.data_seed,
            "fit_seed": args.fit_seed,
            "sfreq": args.sfreq,
            "out_dir": str(args.out_dir),
            "dtype": "float64",
            "do_reject": False,
        },
        "provenance": {
            **jamica_prov,
            "harness_commit": _harness_commit(),
            "chunk_size": str(AmicaConfig().chunk_size),
            "num_mix_comps": 3,
            "input_data_sha256": input_data_sha256,
            "ll_definition": LL_DEFINITION,
            "weight_collapse_thresholds": {
                "n_eff_lt": WEIGHT_COLLAPSE_NEFF_THRESHOLD,
                "min_prior_lt": WEIGHT_COLLAPSE_MIN_PRIOR_THRESHOLD,
            },
            "system": system_prov,
        },
        "stationary": stat_rows,
        "non_stationary": ns_rows,
        "delta_ll_stationary": st.delta_ll({r["H"]: r["ll"] for r in stat_rows}),
        "delta_ll_non_stationary": st.delta_ll({r["H"]: r["ll"] for r in ns_rows}),
    }
    (args.out_dir / "synthetic_summary.json").write_text(
        json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8"
    )
    p = _plot(stat_rows, ns_rows, args.out_dir, K)
    print(f"\n[synthetic] wrote {args.out_dir / 'synthetic_summary.json'}" + (f" and {p}" if p else ""))
    if K <= args.max_h:
        print(
            f"[synthetic] dLL(H=K) NS={summary['delta_ll_non_stationary'][K]['delta']:.3f} "
            f"vs stationary={summary['delta_ll_stationary'][K]['delta']:.3f}"
        )


if __name__ == "__main__":
    main()
