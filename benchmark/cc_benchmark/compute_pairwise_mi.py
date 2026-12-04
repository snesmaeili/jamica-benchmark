"""Pairwise mutual-information matrices for an illustrative subject (supplementary S2).

Loads the committed AMICA fit (_ica.fif), re-loads + preprocesses the SAME subject through the
benchmark runner (load_data -> apply_analysis_window(250) -> preprocess(filter 1-100 Hz + site
notch)) so ica.get_sources is valid, then computes the pairwise MI matrix for the AMICA component
activations and for the input scalp channels (contrast: input has structured off-diagonal MI,
AMICA components collapse toward the diagonal). CPU-only, single subject. Saves an npz.
"""
import argparse

import mne
import numpy as np

from amica_python.benchmark import runner
from amica_python.benchmark.metrics import pairwise_mi_matrix


def compute_and_save_pairwise_mi(
    X: np.ndarray,
    Y: np.ndarray,
    out_path,
    *,
    dataset: str,
    subject: int,
    max_samples: int | None = 200_000,
    n_bins: int = 32,
):
    """Subsample (X, Y) once, compute Miller-Madow PMI in bits without double subsampling (R4-10)."""
    X_arr = np.asarray(X, dtype=float)
    Y_arr = np.asarray(Y, dtype=float)
    n_t = min(X_arr.shape[1], Y_arr.shape[1])
    X_arr, Y_arr = X_arr[:, :n_t], Y_arr[:, :n_t]
    if max_samples and n_t > max_samples:
        idx = np.linspace(0, n_t - 1, max_samples).astype(int)
        Y_arr, X_arr = Y_arr[:, idx], X_arr[:, idx]

    # Pass max_samples=None so pairwise_mi_matrix uses ALL subsampled points
    # rather than silently double-subsampling down to 20,000 (R4-10).
    mi_amica = pairwise_mi_matrix(
        Y_arr,
        n_bins=int(n_bins),
        clip_sd=None,
        max_samples=None,
        binning="quantile",
        bias_correction="miller_madow",
    )
    mi_input = pairwise_mi_matrix(
        X_arr,
        n_bins=int(n_bins),
        clip_sd=None,
        max_samples=None,
        binning="quantile",
        bias_correction="miller_madow",
    )
    np.savez(
        out_path,
        mi_amica=mi_amica,
        mi_input=mi_input,
        n_comp=int(Y_arr.shape[0]),
        n_ch=int(X_arr.shape[0]),
        dataset=str(dataset),
        subject=int(subject),
        n_samples=int(Y_arr.shape[1]),
        n_bins=int(n_bins),
        binning="quantile",
        bias_correction="miller_madow",
        units="bits",
    )
    return mi_amica, mi_input


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fif", required=True, help="committed AMICA _ica.fif")
    ap.add_argument("--dataset", default="ds004505")
    ap.add_argument("--subject", type=int, default=1)
    ap.add_argument("--max-samples", type=int, default=200000,
                    help="subsample columns for the MI histograms (speed)")
    ap.add_argument("--n-bins", type=int, default=32,
                    help="quantile histogram bins per axis (default 32, matching metrics.py)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    raw, meta = runner.load_data(a.dataset, a.subject, return_metadata=True)
    ica = mne.preprocessing.read_ica(a.fif)
    # Match the exact channels + preprocessing the fit used, without depending on the
    # runner.preprocess() signature (it varies across package versions).
    raw.load_data()
    keep = [c for c in ica.ch_names if c in raw.ch_names]
    raw.pick(keep)                               # exactly the channels the ICA was fit on
    if abs(float(raw.info["sfreq"]) - 250.0) > 1e-6:
        raw.resample(250.0)
    raw.filter(1.0, 100.0, method="fir", fir_design="firwin")
    nf = {"ds004505": 60.0, "ds004504": 50.0, "ds004621": 50.0}.get(a.dataset, 60.0)
    raw.notch_filter(nf, method="fir", fir_design="firwin")

    Y = ica.get_sources(raw).get_data()          # AMICA component activations (C x T)
    X = raw.get_data()                           # input scalp channels (Nch x T)
    mi_amica, mi_input = compute_and_save_pairwise_mi(
        X, Y, a.out,
        dataset=a.dataset,
        subject=a.subject,
        max_samples=a.max_samples,
        n_bins=a.n_bins,
    )
    od = float(mi_amica[~np.eye(mi_amica.shape[0], dtype=bool)].mean())
    oi = float(mi_input[~np.eye(mi_input.shape[0], dtype=bool)].mean())
    print(f"saved {a.out}: mi_amica {mi_amica.shape} mean-offdiag {od:.4f} bits; "
          f"mi_input {mi_input.shape} mean-offdiag {oi:.4f} bits")


if __name__ == "__main__":
    main()
