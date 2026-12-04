"""Generate one (condition, seed) of the MNE-native synthetic benchmark.

Builds and caches:
  - The contaminated synthetic Raw (.fif) at ``recording.sfreq_final_hz``
    after the configured preprocessing chain.
  - A ground-truth bundle (.npz) containing:
      A_true   : channels x n_true_sources (sensor space, average-ref to match preprocess)
      S_true   : n_true_sources x n_samples (float64, same sfreq + filter as Raw)
      src_col_indices : int64 column indices in the forward solution
  - A JSON metadata commit marker (``_meta.json``) written last after atomic
    renames of the ``.fif`` and ``.npz`` artifacts, recording provenance,
    source waveform specs, post-filter kurtosis/skewness, identifiability
    checks, calibrated noise SNR, and artifact-injection diagnostics.

Designed to be run as a CLI or imported as a function. Deterministic:
given the same config + (condition, seed), the on-disk artifacts are
bit-identical, and atomic temp-file + ``os.replace`` writes make concurrent
jobs racing to generate the same cache safe.

Usage
-----
    python benchmark/mne_synthetic/generate_synthetic_raw.py \\
        --config benchmark/mne_synthetic/configs/benchmark_v2.json \\
        --condition clean --seed 101 \\
        --cache-dir results/v2/cache
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy import signal as sp_signal
from scipy import stats as sp_stats


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    """Write `payload` to `path` via a tmp file + rename (atomic on POSIX/NTFS)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    tmp.write_bytes(payload)
    os.replace(tmp, path)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_label_random_state(label_random_state, seed: int) -> int:
    """Resolve cortical parcellation seed: ``'seed'``/``None`` varies per seed."""
    if label_random_state is None:
        return int(seed)
    if isinstance(label_random_state, str) and label_random_state.strip().lower() == "seed":
        return int(seed)
    return int(label_random_state)


def _config_fingerprint(config: dict, condition_id: str, seed: int) -> str:
    """Stable hash for cache invalidation if config-relevant fields change."""
    relevant = {
        "forward": config["forward"],
        "sources": config["sources"],
        "recording": config["recording"],
        "preprocess": config["preprocess"],
        "condition": next(c for c in config["conditions"] if c["id"] == condition_id),
        "seed": int(seed),
        "schema_version": config.get("schema_version", "v1"),
    }
    blob = json.dumps(relevant, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha1(blob).hexdigest()[:12]


def load_config(path: str | Path) -> dict:
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8"))


def cache_paths(config: dict, condition_id: str, seed: int,
                cache_dir: str | Path) -> dict:
    """Compute the deterministic cache filenames for this (condition, seed)."""
    cache_dir = Path(cache_dir)
    fp = _config_fingerprint(config, condition_id, seed)
    stem = f"synth_{condition_id}_seed-{int(seed):04d}_{fp}"
    return {
        "raw_fif": cache_dir / f"{stem}_raw.fif",
        "ground_truth": cache_dir / f"{stem}_groundtruth.npz",
        "meta": cache_dir / f"{stem}_meta.json",
        "stem": stem,
        "fingerprint": fp,
    }


def _select_source_vertices(subjects_dir, n_true, parcellation,
                            exclude_label_prefixes, label_random_state, src,
                            verbose=False):
    """Pick `n_true` source dipoles via Desikan-Killiany parcellation labels.

    For each chosen label, place the source at the label's center-of-mass
    vertex (snapped to a vertex actually present in the forward source
    space). Requires ``nibabel`` so MNE can read the FreeSurfer surface
    geometry.

    Returns
    -------
    vertex_records : list of dicts with keys
        hemi              : 'lh' or 'rh'
        vertex_id         : int (FreeSurfer vertex id)
        src_col_index     : int (column in fwd['sol']['data'])
        label_name        : str (e.g. 'lh.precentral')
    """
    import mne
    rng = np.random.default_rng(label_random_state)
    labels = mne.read_labels_from_annot(
        "sample", parc=parcellation, subjects_dir=subjects_dir, verbose=False)

    def _ok(label):
        name = label.name.lower()
        for prefix in exclude_label_prefixes:
            if name.startswith(prefix.lower()):
                return False
        return True

    labels = [lab for lab in labels if _ok(lab)]
    if len(labels) < n_true:
        raise ValueError(
            f"Only {len(labels)} usable labels in parc={parcellation!r}, "
            f"need n_true={n_true}.")

    # Stable random ordering: same label_random_state -> same selection.
    order = rng.permutation(len(labels))
    chosen = [labels[i] for i in order[:n_true]]

    # Map src vertex_no -> column index in the forward leadfield.
    lh_verts = src[0]["vertno"]
    rh_verts = src[1]["vertno"]
    n_lh = len(lh_verts)
    lh_lookup = {int(v): int(i) for i, v in enumerate(lh_verts)}
    rh_lookup = {int(v): int(i + n_lh) for i, v in enumerate(rh_verts)}

    records = []
    for lab in chosen:
        lookup = lh_lookup if lab.hemi == "lh" else rh_lookup
        try:
            com = int(lab.center_of_mass(
                subjects_dir=subjects_dir, restrict_vertices=True))
        except Exception:
            com = int(lab.vertices[0])
        if com not in lookup:
            cand = [int(v) for v in lab.vertices if int(v) in lookup]
            if not cand:
                if verbose:
                    print(f"  [warn] no usable {lab.hemi.upper()} vertex in "
                          f"label {lab.name}; skipping", flush=True)
                continue
            com = cand[0]
        records.append({
            "hemi": lab.hemi,
            "vertex_id": com,
            "src_col_index": lookup[com],
            "label_name": lab.name,
        })

    if len(records) < n_true:
        raise RuntimeError(
            f"After source-space filtering only {len(records)}/{n_true} "
            f"vertices remain. Loosen exclude_label_prefixes or pick a "
            f"denser parcellation.")
    if verbose:
        print(f"  [select] {n_true} parcellation labels "
              f"(parc={parcellation}, seed={label_random_state})", flush=True)
    return records[:n_true]


def _draw_one_source(rng, kind: str, n_samples: int, sfreq: float, params: dict) -> np.ndarray:
    """Generate one raw v1 (legacy) source signal of the requested kind. Returns 1D array."""
    if kind == "laplacian":
        return rng.laplace(loc=0.0, scale=1.0, size=n_samples)
    if kind == "student_t":
        df = float(params.get("df", 3.0))
        return rng.standard_t(df=df, size=n_samples)
    if kind == "uniform":
        return rng.uniform(low=-1.0, high=1.0, size=n_samples)
    if kind == "exponential_signed":
        # Legacy v1 formula (symmetric Laplace; retained for v1 back-comparison only).
        signs = rng.choice([-1.0, 1.0], size=n_samples)
        return signs * rng.exponential(scale=1.0, size=n_samples)
    if kind == "sinusoid":
        freq = float(params.get("freq_hz", 10.0))
        t = np.arange(n_samples) / float(sfreq)
        noise_amp = float(params.get("noise_amp", 0.1))
        return np.sin(2.0 * np.pi * freq * t) + noise_amp * rng.standard_normal(n_samples)
    if kind == "ar1":
        # Legacy v1 Gaussian AR(1) (retained for v1 back-comparison only).
        alpha = float(params.get("alpha", 0.95))
        innov = rng.standard_normal(n_samples)
        return sp_signal.lfilter([1.0], [1.0, -alpha], innov)
    raise ValueError(f"Unknown source kind: {kind!r}")


def _draw_one_copula_source(
    rng: np.random.Generator,
    kind: str,
    n_samples: int,
    sfreq: float,
    bandpass_hz: tuple[float, float],
    params: dict,
    *,
    sinusoid_slot: tuple[int, int] = (0, 1),
) -> tuple[np.ndarray, dict]:
    """Generate one v2 spectrally coloured source with exact target marginal.

    Constructs a band-passed Gaussian carrier ``g(t)`` in ``bandpass_hz``,
    maps ``u(t) = Phi(g(t))`` via the Gaussian CDF, and applies the target
    inverse CDF ``F^{-1}(u(t))`` so post-filter marginal kurtosis and skewness
    are preserved instead of collapsing toward Gaussian under narrowband FIR
    filtering.

    Returns ``(signal_1d_unit_rms, resolved_params)``.
    """
    import mne

    low, high = float(bandpass_hz[0]), float(bandpass_hz[1])
    resolved = dict(params)

    if kind == "sinusoid":
        # Assign distinct non-colliding frequencies across sinusoid sources so
        # multiple sinusoidal sources remain statistically independent.
        idx, total = sinusoid_slot
        if "freq_hz" in params and params["freq_hz"] is not None:
            freq = float(params["freq_hz"])
        else:
            f_lo, f_hi = params.get("freq_hz_range", [7.0, 25.0])
            f_lo, f_hi = float(f_lo), float(f_hi)
            if total > 1:
                step = (f_hi - f_lo) / float(total)
                base = f_lo + (idx + 0.5) * step
                freq = float(base + rng.uniform(-0.25 * step, 0.25 * step))
            else:
                freq = float(rng.uniform(f_lo, f_hi))
        phase = float(params.get("phase", rng.uniform(0.0, 2.0 * np.pi)))
        noise_amp = float(params.get("noise_amp", 0.1))
        t = np.arange(n_samples, dtype=np.float64) / float(sfreq)
        sig = np.sin(2.0 * np.pi * freq * t + phase) + noise_amp * rng.standard_normal(n_samples)
        sig = mne.filter.filter_data(
            sig[None, :], sfreq=float(sfreq), l_freq=low, h_freq=high, verbose=False
        )[0]
        resolved["freq_hz"] = round(freq, 4)
        resolved["phase_rad"] = round(phase, 4)
        resolved["noise_amp"] = noise_amp
        sig = sig - sig.mean()
        sd = float(sig.std())
        return (sig / sd if sd > 0 else sig), resolved

    # Band-pass Gaussian carrier
    if kind == "ar1":
        alpha = float(params.get("alpha", 0.95))
        innov = rng.standard_normal(n_samples)
        carrier = sp_signal.lfilter([1.0], [1.0, -alpha], innov)
        carrier = mne.filter.filter_data(
            carrier[None, :], sfreq=float(sfreq), l_freq=low, h_freq=high, verbose=False
        )[0]
        resolved["alpha"] = alpha
    else:
        z = rng.standard_normal((1, n_samples))
        carrier = mne.filter.filter_data(
            z, sfreq=float(sfreq), l_freq=low, h_freq=high, verbose=False
        )[0]

    carrier = carrier - carrier.mean()
    c_sd = float(carrier.std())
    if c_sd <= 0:
        raise RuntimeError(f"Zero-variance Gaussian carrier for source kind {kind!r}")
    g = carrier / c_sd
    u = np.clip(sp_stats.norm.cdf(g), 1e-7, 1.0 - 1e-7)

    if kind == "laplacian":
        x = sp_stats.laplace.ppf(u)
    elif kind == "student_t":
        df = float(params.get("df", 5.0))
        x = sp_stats.t.ppf(u, df=df)
        resolved["df"] = df
    elif kind == "uniform":
        x = sp_stats.uniform.ppf(u, loc=-1.0, scale=2.0)
    elif kind in ("exponential_skewed", "exponential"):
        # Constant sign per source (NOT per-sample Rademacher), giving genuine
        # skewness +/-2.0 and excess kurtosis +6.0.
        sign = float(params["sign"]) if "sign" in params else float(rng.choice([-1.0, 1.0]))
        x = sign * (sp_stats.expon.ppf(u) - 1.0)
        resolved["sign"] = sign
    elif kind == "ar1":
        # Truly sub-Gaussian bounded Beta(a, a) marginal on an AR(1) carrier
        # (for a=0.6, theoretical excess kurtosis ~ -1.36).
        beta_a = float(params.get("beta_a", 0.6))
        x = 2.0 * sp_stats.beta.ppf(u, beta_a, beta_a) - 1.0
        resolved["beta_a"] = beta_a
    else:
        raise ValueError(f"Unknown v2 copula source kind: {kind!r}")

    x = x - x.mean()
    sd = float(x.std())
    if sd <= 0 or not np.all(np.isfinite(x)):
        raise RuntimeError(f"Invalid copula source waveform for kind {kind!r}")
    return (x / sd).astype(np.float64), resolved


def _build_source_waveforms(n_true, n_samples_sim, sfreq_sim, bandpass_hz,
                            amplitude_nAm, seed, waveform_cfg):
    """Build per-source waveforms with either homogeneous or heterogeneous kinds.

    Supports two waveform generation regimes via ``waveform_cfg["marginal_matching"]``:
      - ``None`` / ``"legacy_v1"``: original v1 white-draw-then-FIR-bandpass
        behaviour (retained for honest v1 back-comparison).
      - ``"gaussian_copula"`` (v2): band-pass Gaussian carrier followed by
        exact inverse-CDF marginal transform so post-filter marginal kurtosis
        and skewness match the declared source families.

    All sources are normalised to unit RMS, then scaled to ``amplitude_nAm``
    and converted to A*m for MNE.
    """
    import mne
    rng = np.random.default_rng(seed)
    kind = waveform_cfg.get("kind", "laplacian")
    if kind == "laplacian":
        base_specs = [{"kind": "laplacian", "params": {}}] * n_true
    elif kind == "mixture":
        mix = list(waveform_cfg.get("mixture_kinds", []))
        if not mix:
            raise ValueError("mixture waveform requires 'mixture_kinds' list")
        assignment = [
            {"kind": mix[i % len(mix)]["kind"], "params": dict(mix[i % len(mix)].get("params", {}))}
            for i in range(n_true)
        ]
        order = rng.permutation(n_true)
        base_specs = [assignment[i] for i in order]
    else:
        raise ValueError(f"Unknown waveform.kind: {kind!r}")

    marginal_mode = waveform_cfg.get("marginal_matching")
    low, high = float(bandpass_hz[0]), float(bandpass_hz[1])

    if marginal_mode == "gaussian_copula":
        sin_total = sum(1 for s in base_specs if s["kind"] == "sinusoid")
        sin_seen = 0
        out_signals = np.zeros((n_true, n_samples_sim), dtype=np.float64)
        spec_list = []
        for i, spec in enumerate(base_specs):
            slot = (sin_seen, max(sin_total, 1))
            if spec["kind"] == "sinusoid":
                sin_seen += 1
            sig, resolved_params = _draw_one_copula_source(
                rng,
                spec["kind"],
                n_samples_sim,
                float(sfreq_sim),
                (low, high),
                dict(spec.get("params", {})),
                sinusoid_slot=slot,
            )
            out_signals[i] = sig
            spec_list.append({"kind": spec["kind"], "params": resolved_params})
        return (out_signals * float(amplitude_nAm) * 1e-9).astype(np.float64), spec_list

    # Legacy v1 behaviour
    raw_signals = np.zeros((n_true, n_samples_sim), dtype=np.float64)
    for i, spec in enumerate(base_specs):
        sig = _draw_one_source(
            rng, spec["kind"], n_samples_sim, sfreq_sim,
            params=dict(spec.get("params", {})))
        sd = sig.std()
        raw_signals[i] = sig / sd if sd > 0 else sig

    filtered = mne.filter.filter_data(
        raw_signals, sfreq=float(sfreq_sim),
        l_freq=low, h_freq=high, verbose=False)
    sd = filtered.std(axis=1, keepdims=True)
    sd = np.where(sd == 0, 1.0, sd)
    filtered = filtered / sd
    return (filtered * float(amplitude_nAm) * 1e-9).astype(np.float64), base_specs


def _avg_ref_rms(data: np.ndarray) -> float:
    """RMS of (n_channels, n_samples) sensor data after average-reference centring."""
    arr = np.asarray(data, dtype=np.float64)
    avg_ref = arr - arr.mean(axis=0, keepdims=True)
    return float(np.sqrt(np.mean(avg_ref ** 2)))


def add_calibrated_sensor_noise(
    raw,
    *,
    iir_filter=None,
    noise_scale: float = 1.0,
    target_snr_db: float | None = None,
    random_state: int = 0,
) -> dict:
    """Add coloured sensor noise to ``raw`` in place, honouring ``noise_scale`` and ``target_snr_db``.

    Parameters
    ----------
    raw : mne.io.Raw
        Loaded EEG Raw containing the clean cortical signal (modified in place).
    iir_filter : list[float] | None
        AR denominator coefficients passed to ``mne.simulation.add_noise``.
        In v2, use a unit-leading filter (e.g. ``[1.0, -0.5, 0.1]``).
    noise_scale : float
        Multiplicative scale applied to sensor noise RMS. ``0.0`` adds zero noise.
    target_snr_db : float | None
        When provided, calibrates unit-scale noise RMS to
        ``signal_rms * 10**(-target_snr_db / 20)`` in average-referenced sensor
        space, then multiplies by ``noise_scale``. When ``None``, scales MNE's
        ad-hoc covariance noise directly by ``noise_scale``.
    random_state : int
        Seed passed to ``mne.simulation.add_noise``.

    Returns
    -------
    dict
        Diagnostics including ``signal_rms_uV``, ``noise_rms_uV``,
        ``empirical_snr_db``, ``target_snr_db``, ``noise_scale``, ``iir_filter``.
    """
    import mne

    noise_scale = float(noise_scale)
    if noise_scale < 0.0 or not np.isfinite(noise_scale):
        raise ValueError(f"noise_scale must be finite and >= 0, got {noise_scale}")

    sig_data = raw.get_data()
    sig_rms = _avg_ref_rms(sig_data)
    if noise_scale == 0.0:
        return {
            "noise_added": False,
            "signal_rms_uV": float(sig_rms * 1e6),
            "noise_rms_uV": 0.0,
            "empirical_snr_db": float("inf"),
            "target_snr_db": float(target_snr_db) if target_snr_db is not None else None,
            "noise_scale": noise_scale,
            "iir_filter": list(iir_filter) if iir_filter is not None else None,
        }

    # Generate noise on a zero-filled Raw so we can scale accurately before adding.
    noise_raw = mne.io.RawArray(
        np.zeros_like(sig_data, dtype=np.float64), raw.info.copy(), verbose=False
    )
    cov = mne.make_ad_hoc_cov(noise_raw.info, verbose=False)
    mne.simulation.add_noise(
        noise_raw,
        cov,
        iir_filter=iir_filter,
        random_state=int(random_state),
        verbose=False,
    )
    noise_data = noise_raw.get_data()
    raw_noise_rms = _avg_ref_rms(noise_data)
    if raw_noise_rms <= 0.0 or not np.isfinite(raw_noise_rms):
        raise RuntimeError("add_noise produced zero or non-finite sensor noise")

    if target_snr_db is not None:
        if sig_rms <= 0.0:
            raise ValueError("Cannot calibrate target_snr_db on a zero-amplitude signal")
        desired_noise_rms = sig_rms * (10.0 ** (-float(target_snr_db) / 20.0)) * noise_scale
        noise_data = noise_data * (desired_noise_rms / raw_noise_rms)
    else:
        noise_data = noise_data * noise_scale

    actual_noise_rms = _avg_ref_rms(noise_data)
    raw._data[:] = sig_data + noise_data
    empirical_snr_db = float(20.0 * np.log10(sig_rms / actual_noise_rms)) if actual_noise_rms > 0 else float("inf")
    return {
        "noise_added": True,
        "signal_rms_uV": float(sig_rms * 1e6),
        "noise_rms_uV": float(actual_noise_rms * 1e6),
        "empirical_snr_db": empirical_snr_db,
        "target_snr_db": float(target_snr_db) if target_snr_db is not None else None,
        "noise_scale": noise_scale,
        "iir_filter": list(iir_filter) if iir_filter is not None else None,
    }


def _synthesize_cardiac_qrs_waveform(
    n_samples: int,
    sfreq: float,
    rng: np.random.Generator,
    heart_rate_bpm: float = 65.0,
) -> tuple[np.ndarray, int]:
    """Synthesize a physiological QRS+T cardiac dipole time course (zero-mean, unit peak)."""
    duration_s = float(n_samples) / float(sfreq)
    mean_rr = 60.0 / float(heart_rate_bpm)
    t_beat = float(rng.uniform(0.15, mean_rr))
    beat_times = []
    while t_beat < duration_s:
        beat_times.append(t_beat)
        rr = float(np.clip(rng.normal(mean_rr, 0.045), 0.60, 1.40))
        t_beat += rr
    if not beat_times:
        beat_times.append(0.5 * duration_s)

    wave = np.zeros(n_samples, dtype=np.float64)
    half_win = int(round(0.35 * sfreq))
    dt = np.arange(-half_win, half_win + 1, dtype=np.float64) / float(sfreq)
    # P-Q-R-S-T template (dominated by sharp super-Gaussian R-peak)
    template = (
        0.12 * np.exp(-0.5 * ((dt + 0.14) / 0.025) ** 2)   # P wave
        - 0.18 * np.exp(-0.5 * ((dt + 0.024) / 0.008) ** 2)  # Q trough
        + 1.00 * np.exp(-0.5 * (dt / 0.011) ** 2)            # R peak
        - 0.26 * np.exp(-0.5 * ((dt - 0.024) / 0.009) ** 2)  # S trough
        + 0.25 * np.exp(-0.5 * ((dt - 0.21) / 0.042) ** 2)   # T wave
    )
    for tb in beat_times:
        center = int(round(tb * sfreq))
        amp = float(rng.uniform(0.85, 1.15))
        s0 = max(0, center - half_win)
        s1 = min(n_samples, center + half_win + 1)
        t0 = s0 - (center - half_win)
        t1 = t0 + (s1 - s0)
        if s1 > s0:
            wave[s0:s1] += amp * template[t0:t1]

    wave -= wave.mean()
    peak = float(np.max(np.abs(wave)))
    if peak <= 0.0:
        raise RuntimeError("Failed to synthesize non-zero cardiac QRS waveform")
    return wave / peak, len(beat_times)


# Far-field cardiac electrical axis in MNE head coordinates (FIFFV_COORD_HEAD:
# +x Right, +y Anterior, +z Superior). Corresponds to the textbook normal
# frontal-plane Einthoven mean QRS vector (~+60 deg: leftward [-x] and inferior
# [-z], arctan2(0.85, 0.50) = 59.5 deg) with mild anterior tilt (+y, ~8.6 deg),
# normalized to unit length: [-0.50125471, +0.15037641, -0.85213301].
# Biophysical basis: the heart is an extracranial thoracic dipole at distance
# R ~ 30-40 cm >> r_head ~ 9 cm, so the volume-conducted cardiac field across
# the scalp is quasi-uniform and produces a smooth linear potential gradient
# across 3D EEG electrode coordinates (Malmivuo & Plonsey 1995, Bioelectromagnetism,
# Ch. 15; Dirlich et al. 1997, Electroencephalogr. Clin. Neurophysiol. 102(4):307-315;
# Pion-Tonachini et al. 2019, NeuroImage 198:181-197, ICLabel "Heart" class).
_CARDIAC_AXIS_RAW = np.array([-0.50, 0.15, -0.85], dtype=np.float64)
CARDIAC_FAR_FIELD_AXIS_RAS = _CARDIAC_AXIS_RAW / float(np.linalg.norm(_CARDIAC_AXIS_RAW))


def add_eeg_ecg_artifact(
    raw,
    *,
    random_state: int = 0,
    peak_uV: float = 25.0,
    heart_rate_bpm: float = 65.0,
    cardiac_axis: np.ndarray | list[float] | tuple[float, float, float] | None = None,
) -> dict:
    """Add an extracranial far-field cardiac QRS+T artifact to EEG sensors.

    MNE's built-in ``mne.simulation.add_ecg`` only simulates MEG channels and
    unconditionally raises ``RuntimeError`` on EEG-only ``Raw``. Because the
    heart sits in the thorax (~30-40 cm inferior to the scalp, far outside the
    cranial volume conductor), its volume-conducted field across the head is
    quasi-uniform rather than an intracranial dipole: the scalp potential is
    linear in 3D EEG electrode coordinates along the mean cardiac electrical
    axis ``u_cardiac`` (Malmivuo & Plonsey 1995, Ch. 15; Dirlich et al. 1997,
    *Electroencephalogr. Clin. Neurophysiol.* 102(4):307-315; Pion-Tonachini
    et al. 2019, *NeuroImage* 198:181-197).

    In MNE head/RAS coordinates (``+x`` Right, ``+y`` Anterior, ``+z`` Superior),
    the default unit axis is ``CARDIAC_FAR_FIELD_AXIS_RAS``
    (``[-0.50, +0.15, -0.85] / norm = [-0.501255, +0.150376, -0.852133]``),
    matching Einthoven's ~+60 deg frontal-plane mean QRS axis (leftward and
    inferior, with mild anterior tilt). The linear scalp potential
    ``locs @ u_cardiac`` is average-referenced across EEG electrodes, normalised
    to unit peak, multiplied by a jittered physiological QRS+T waveform, and
    calibrated to ``peak_uV`` across average-referenced EEG channels.

    Raises loudly if EEG channels or valid 3D electrode coordinates are missing
    or degenerate.
    """
    import mne

    eeg_picks = mne.pick_types(raw.info, meg=False, eeg=True, exclude="bads")
    if len(eeg_picks) == 0:
        raise ValueError("add_eeg_ecg_artifact requires at least one EEG channel")

    locs = np.array([raw.info["chs"][p]["loc"][:3] for p in eeg_picks], dtype=np.float64)
    if not np.all(np.isfinite(locs)) or np.allclose(locs, 0.0):
        raise ValueError(
            "EEG channels lack valid 3D sensor coordinates; cannot construct "
            "far-field linear EEG cardiac topography."
        )
    if float(np.linalg.norm(locs - locs.mean(axis=0, keepdims=True))) < 1e-3:
        raise ValueError("Degenerate EEG sensor positions; cannot project far-field ECG topography.")

    if cardiac_axis is None:
        u_cardiac = CARDIAC_FAR_FIELD_AXIS_RAS.copy()
    else:
        u_arr = np.asarray(cardiac_axis, dtype=np.float64).reshape(-1)
        if u_arr.shape != (3,) or not np.all(np.isfinite(u_arr)):
            raise ValueError(f"cardiac_axis must be a finite 3-vector; got {cardiac_axis!r}")
        u_norm = float(np.linalg.norm(u_arr))
        if u_norm <= 0.0:
            raise ValueError("cardiac_axis must have nonzero norm")
        u_cardiac = u_arr / u_norm

    # Far-field scalp potential linear in 3D electrode coordinates, average-referenced.
    phi_raw = locs @ u_cardiac
    phi_avg_ref = phi_raw - float(phi_raw.mean())
    phi_peak = float(np.max(np.abs(phi_avg_ref)))
    if not np.all(np.isfinite(phi_avg_ref)) or phi_peak <= 0.0:
        raise RuntimeError(
            "Far-field linear cardiac projection produced zero or non-finite EEG topography"
        )
    lead_ecg = phi_avg_ref / phi_peak  # strictly zero-mean, unit max |value|

    rng = np.random.default_rng(int(random_state))
    s_ecg, n_beats = _synthesize_cardiac_qrs_waveform(
        raw.n_times, float(raw.info["sfreq"]), rng, heart_rate_bpm=float(heart_rate_bpm)
    )
    # Calibrate average-referenced peak across channels to target peak_uV
    target_peak_V = float(peak_uV) * 1e-6
    ecg_sensor = (lead_ecg[:, None] * s_ecg[None, :]) * target_peak_V
    ecg_rms_uV = float(_avg_ref_rms(ecg_sensor) * 1e6)
    if ecg_rms_uV <= 0.0 or not np.isfinite(ecg_rms_uV):
        raise RuntimeError("Calibrated EEG ECG artifact has zero or non-finite RMS")

    raw._data[eeg_picks] = raw._data[eeg_picks] + ecg_sensor
    return {
        "ecg_added": True,
        "ecg_method": "far_field_linear",
        "ecg_rms_uV": ecg_rms_uV,
        "ecg_peak_uV": float(peak_uV),
        "heart_rate_bpm": float(heart_rate_bpm),
        "n_beats": int(n_beats),
        "ecg_cardiac_axis_ras": [float(v) for v in u_cardiac],
        "ecg_topography_unit_peak": [float(v) for v in lead_ecg],
    }


def _summarize_source_statistics(S_true: np.ndarray, spec_list: list[dict]) -> dict:
    """Compute per-source post-filter excess kurtosis, skewness, and near-Gaussian count."""
    n_src = S_true.shape[0]
    kurts = [float(sp_stats.kurtosis(S_true[i], fisher=True)) for i in range(n_src)]
    skews = [float(sp_stats.skew(S_true[i])) for i in range(n_src)]
    n_near_gaussian = int(sum(1 for k in kurts if abs(k) < 0.2))
    by_kind: dict[str, dict[str, list[float]]] = {}
    for spec, ku, sk in zip(spec_list, kurts, skews):
        k_name = spec["kind"]
        by_kind.setdefault(k_name, {"kurtosis": [], "skewness": []})
        by_kind[k_name]["kurtosis"].append(ku)
        by_kind[k_name]["skewness"].append(sk)
    summary_by_kind = {
        k_name: {
            "count": len(vals["kurtosis"]),
            "kurtosis_median": float(np.median(vals["kurtosis"])),
            "kurtosis_min": float(np.min(vals["kurtosis"])),
            "kurtosis_max": float(np.max(vals["kurtosis"])),
            "skewness_median": float(np.median(vals["skewness"])),
            "abs_skewness_median": float(np.median(np.abs(vals["skewness"]))),
        }
        for k_name, vals in by_kind.items()
    }
    return {
        "per_source_excess_kurtosis": kurts,
        "per_source_skewness": skews,
        "n_near_gaussian_sources": n_near_gaussian,
        "near_gaussian_threshold_abs_kurt": 0.2,
        "summary_by_kind": summary_by_kind,
    }


def generate(config: dict, condition_id: str, seed: int, cache_dir: Path,
             force: bool = False, verbose: bool = True) -> dict:
    """Generate (or load cached) synthetic Raw + ground truth for one (condition, seed).

    Returns
    -------
    dict
        Keys: ``raw`` (mne.io.Raw), ``A_true`` (n_channels, n_true_sources, float64),
        ``S_true`` (n_true_sources, n_samples, float64), ``ch_names``,
        ``vertex_records``, ``source_waveform_spec``, ``meta``, ``raw_sha256``,
        ``sfreq_final`` (Hz), ``cache_paths``, ``cache_hit`` (bool).
    """
    import mne
    paths = cache_paths(config, condition_id, seed, cache_dir)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    if (not force and paths["raw_fif"].exists()
            and paths["ground_truth"].exists()
            and paths["meta"].exists()):
        if verbose:
            print(f"[cache hit] {paths['stem']}", flush=True)
        raw = mne.io.read_raw_fif(paths["raw_fif"], preload=True, verbose=False)
        gt = np.load(paths["ground_truth"], allow_pickle=True)
        meta = json.loads(paths["meta"].read_text(encoding="utf-8"))
        raw_sha256 = meta.get("raw_sha256") or _sha256_file(paths["raw_fif"])
        return {
            "raw": raw,
            "A_true": np.asarray(gt["A_true"], dtype=np.float64),
            "S_true": np.asarray(gt["S_true"], dtype=np.float64),
            "ch_names": meta["ch_names"],
            "vertex_records": meta["vertex_records"],
            "source_waveform_spec": meta.get("source_waveform_spec", []),
            "meta": meta,
            "raw_sha256": raw_sha256,
            "sfreq_final": meta["sfreq_final"],
            "cache_paths": paths,
            "cache_hit": True,
        }

    if verbose:
        print(f"[generate] {paths['stem']}", flush=True)
    cond = next(c for c in config["conditions"] if c["id"] == condition_id)
    fwd_filename = config["forward"]["filename"]
    sfreq_final = float(config["recording"]["sfreq_final_hz"])
    duration_s = float(config["recording"]["duration_s"])
    highpass_hz = float(config["preprocess"]["highpass_hz"])
    n_true = int(config["sources"]["n_true"])
    waveform_cfg = config["sources"]["waveform"]
    amplitude_nAm = float(waveform_cfg["amplitude_nAm"])
    bandpass_hz = waveform_cfg["bandpass_hz"]
    parcellation = config["sources"]["parcellation"]
    label_rs = resolve_label_random_state(config["sources"].get("label_random_state", 0), int(seed))
    exclude_prefixes = config["sources"]["exclude_label_prefixes"]

    # ---- MNE sample dataset, forward, info ----
    sample_data = mne.datasets.sample.data_path()
    subjects_dir = sample_data / "subjects"
    fwd_path = sample_data / "MEG" / "sample" / fwd_filename
    fwd = mne.read_forward_solution(fwd_path, verbose=False)
    fwd = mne.pick_types_forward(fwd, meg=False, eeg=True, exclude="bads")
    fwd_fixed = mne.convert_forward_solution(
        fwd, surf_ori=True, force_fixed=True, use_cps=True, verbose=False)

    info = mne.io.read_info(
        sample_data / "MEG" / "sample" / "sample_audvis_raw.fif", verbose=False)
    info = mne.pick_info(
        info, mne.pick_types(info, meg=False, eeg=True, exclude="bads"))
    # Native sfreq of sample_audvis_raw.fif (~600.615 Hz); resampled to sfreq_final below.
    sfreq_sim = float(info["sfreq"])

    # ---- Source-vertex selection (fixed in v1, per-seed in v2) ----
    vertex_records = _select_source_vertices(
        subjects_dir, n_true, parcellation, exclude_prefixes,
        label_rs, fwd_fixed["src"], verbose=verbose)

    n_samples_sim = int(round(duration_s * sfreq_sim))
    # ---- Build per-source waveforms ----
    src_waveforms_Am, spec_list = _build_source_waveforms(
        n_true, n_samples_sim, sfreq_sim, bandpass_hz, amplitude_nAm, seed,
        waveform_cfg)

    # ---- Build SourceEstimate with chosen vertices ----
    lh_set = sorted({r["vertex_id"] for r in vertex_records if r["hemi"] == "lh"})
    rh_set = sorted({r["vertex_id"] for r in vertex_records if r["hemi"] == "rh"})
    lh_pos = {v: i for i, v in enumerate(lh_set)}
    rh_pos = {v: i + len(lh_set) for i, v in enumerate(rh_set)}

    stc_data = np.zeros((len(lh_set) + len(rh_set), n_samples_sim), dtype=np.float64)
    for k, rec in enumerate(vertex_records):
        if rec["hemi"] == "lh":
            stc_data[lh_pos[rec["vertex_id"]]] += src_waveforms_Am[k]
        else:
            stc_data[rh_pos[rec["vertex_id"]]] += src_waveforms_Am[k]
    stc = mne.SourceEstimate(
        data=stc_data,
        vertices=[np.asarray(lh_set, dtype=np.int64),
                  np.asarray(rh_set, dtype=np.int64)],
        tmin=0.0, tstep=1.0 / sfreq_sim, subject="sample")

    # ---- simulate_raw ----
    raw = mne.simulation.simulate_raw(
        info, stc, forward=fwd_fixed, verbose=False)
    raw.load_data()

    # ---- contamination per condition (loud failures, explicit calibration & logging) ----
    noise_info: dict = {
        "noise_added": False,
        "signal_rms_uV": float(_avg_ref_rms(raw.get_data()) * 1e6),
        "noise_rms_uV": 0.0,
        "empirical_snr_db": float("inf"),
        "target_snr_db": cond.get("target_snr_db"),
        "noise_scale": float(cond.get("noise_scale", 0.0)),
        "iir_filter": cond.get("iir_filter"),
    }
    if cond.get("add_noise", False):
        noise_info = add_calibrated_sensor_noise(
            raw,
            iir_filter=cond.get("iir_filter"),
            noise_scale=float(cond.get("noise_scale", 1.0)),
            target_snr_db=cond.get("target_snr_db"),
            random_state=int(seed) + 1,
        )

    eog_info: dict = {"eog_added": False, "eog_rms_uV": 0.0}
    if cond.get("add_eog", False):
        before_eog = raw.get_data().copy()
        mne.simulation.add_eog(raw, random_state=int(seed) + 2, verbose=False)
        eog_delta = raw.get_data() - before_eog
        eog_rms_uV = float(_avg_ref_rms(eog_delta) * 1e6)
        if eog_rms_uV <= 0.0 or not np.isfinite(eog_rms_uV):
            raise RuntimeError("add_eog produced zero or non-finite change on EEG data")
        eog_info = {"eog_added": True, "eog_rms_uV": eog_rms_uV}

    ecg_info: dict = {"ecg_added": False, "ecg_rms_uV": 0.0}
    if cond.get("add_ecg", False):
        ecg_info = add_eeg_ecg_artifact(
            raw,
            random_state=int(seed) + 3,
            peak_uV=float(cond.get("ecg_peak_uV", 25.0)),
            heart_rate_bpm=float(cond.get("ecg_heart_rate_bpm", 65.0)),
        )

    # ---- preprocess (match the chain ICA will see) ----
    raw.resample(sfreq_final, npad="auto", verbose=False)
    raw.filter(highpass_hz, None, verbose=False)
    raw.set_eeg_reference("average", projection=False, verbose=False)

    # ---- build A_true in the SAME sensor space (EEG-only, after average ref) ----
    A_fwd = fwd_fixed["sol"]["data"]
    fwd_ch_names = fwd_fixed["info"]["ch_names"]
    name_to_fwd_idx = {n: i for i, n in enumerate(fwd_ch_names)}
    raw_eeg_names = list(raw.ch_names)
    fwd_idx_for_raw = [name_to_fwd_idx[n] for n in raw_eeg_names if n in name_to_fwd_idx]
    raw_idx_keep = [i for i, n in enumerate(raw_eeg_names) if n in name_to_fwd_idx]
    if len(raw_idx_keep) != len(raw_eeg_names):
        if verbose:
            print(f"  [info] dropping {len(raw_eeg_names) - len(raw_idx_keep)} "
                  f"channels not in forward")
        raw.pick(picks=[raw_eeg_names[i] for i in raw_idx_keep])
        raw_eeg_names = list(raw.ch_names)
    A_fwd_aligned = A_fwd[fwd_idx_for_raw, :]
    src_col_indices = [r["src_col_index"] for r in vertex_records]
    A_true_raw = A_fwd_aligned[:, src_col_indices]
    A_true = (A_true_raw - A_true_raw.mean(axis=0, keepdims=True)).astype(np.float64)

    # ---- S_true at sfreq_final, post-highpass (float64) ----
    src_waveforms_nAm = src_waveforms_Am / 1e-9
    S_resampled = mne.filter.resample(
        src_waveforms_nAm, up=sfreq_final, down=sfreq_sim, npad="auto", verbose=False)
    if S_resampled.shape[1] > raw.n_times:
        S_resampled = S_resampled[:, :raw.n_times]
    elif S_resampled.shape[1] < raw.n_times:
        S_resampled = np.pad(S_resampled,
                             ((0, 0), (0, raw.n_times - S_resampled.shape[1])),
                             mode="edge")
    S_true = mne.filter.filter_data(
        S_resampled.astype(np.float64), sfreq=float(sfreq_final),
        l_freq=highpass_hz, h_freq=None, verbose=False).astype(np.float64)

    # ---- Post-filter source statistics & identifiability guard (v2) ----
    source_stats = _summarize_source_statistics(S_true, spec_list)
    if waveform_cfg.get("marginal_matching") == "gaussian_copula":
        max_near_g = int(waveform_cfg.get("max_near_gaussian_sources", 1))
        if source_stats["n_near_gaussian_sources"] > max_near_g:
            raise RuntimeError(
                f"v2 identifiability guard failed: {source_stats['n_near_gaussian_sources']} "
                f"near-Gaussian sources (|excess_kurtosis| < 0.2), max allowed is {max_near_g}."
            )

    # ---- Post-preprocess empirical SNR (signal vs total residual) ----
    X_clean_post = (A_true * 1e-9) @ S_true
    X_total_post = raw.get_data()
    post_sig_rms = _avg_ref_rms(X_clean_post)
    post_resid_rms = _avg_ref_rms(X_total_post - X_clean_post)
    if post_resid_rms > 1e-18:
        post_snr_db = float(20.0 * np.log10(post_sig_rms / post_resid_rms))
    else:
        post_snr_db = float("inf")

    # ---- write cache atomically (raw -> ground_truth -> meta commit marker) ----
    raw_tmp = paths["raw_fif"].with_name(
        f"{paths['raw_fif'].stem}.tmp{os.getpid()}_raw.fif"
    )
    raw.save(raw_tmp, overwrite=True, verbose=False)
    os.replace(raw_tmp, paths["raw_fif"])
    raw_sha256 = _sha256_file(paths["raw_fif"])

    npz_tmp = paths["ground_truth"].with_name(
        paths["ground_truth"].name + f".tmp{os.getpid()}"
    )
    with open(npz_tmp, "wb") as _gtfh:
        np.savez_compressed(
            _gtfh,
            A_true=A_true.astype(np.float64),
            S_true=S_true.astype(np.float64),
            src_col_indices=np.asarray(src_col_indices, dtype=np.int64),
        )
    os.replace(npz_tmp, paths["ground_truth"])

    meta = {
        "schema_version": config.get("schema_version", "v1"),
        "condition_id": condition_id,
        "seed": int(seed),
        "fingerprint": paths["fingerprint"],
        "raw_sha256": raw_sha256,
        "ch_names": list(raw.ch_names),
        "n_channels": len(raw.ch_names),
        "n_samples": int(raw.n_times),
        "sfreq_sim_native": float(sfreq_sim),
        "sfreq_final": float(raw.info["sfreq"]),
        "label_random_state_resolved": int(label_rs),
        "vertex_records": vertex_records,
        "source_waveform_spec": spec_list,
        "source_statistics": source_stats,
        "n_true_sources": int(n_true),
        "contamination": {
            "sensor_noise": noise_info,
            "eog": eog_info,
            "ecg": ecg_info,
            "post_preprocess": {
                "signal_rms_uV": float(post_sig_rms * 1e6),
                "residual_rms_uV": float(post_resid_rms * 1e6),
                "empirical_snr_db": post_snr_db if np.isfinite(post_snr_db) else None,
            },
        },
        "config_relevant": {
            "forward": config["forward"],
            "sources": config["sources"],
            "recording": config["recording"],
            "preprocess": config["preprocess"],
            "condition": cond,
        },
    }
    _atomic_write_bytes(paths["meta"], json.dumps(meta, indent=2).encode("utf-8"))

    return {
        "raw": raw,
        "A_true": A_true,
        "S_true": S_true,
        "ch_names": list(raw.ch_names),
        "vertex_records": vertex_records,
        "source_waveform_spec": spec_list,
        "meta": meta,
        "raw_sha256": raw_sha256,
        "sfreq_final": float(raw.info["sfreq"]),
        "cache_paths": paths,
        "cache_hit": False,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--condition", required=True, type=str)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--cache-dir", required=True, type=Path)
    parser.add_argument("--force", action="store_true",
                        help="Regenerate even if cache files exist.")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    valid_conditions = {c["id"] for c in config["conditions"]}
    if args.condition not in valid_conditions:
        sys.exit(f"Unknown condition {args.condition!r}; valid: {sorted(valid_conditions)}")
    if args.seed not in config["seeds"]:
        print(f"  [info] seed {args.seed} not in config seeds list, "
              f"but proceeding anyway.", flush=True)

    out = generate(config, args.condition, args.seed, args.cache_dir,
                   force=args.force, verbose=not args.quiet)
    paths = out["cache_paths"]
    print(json.dumps({
        "stem": paths["stem"],
        "fingerprint": paths["fingerprint"],
        "raw_fif": str(paths["raw_fif"]),
        "ground_truth": str(paths["ground_truth"]),
        "meta": str(paths["meta"]),
        "raw_sha256": out["raw_sha256"],
        "n_channels": int(len(out["ch_names"])),
        "n_samples": int(out["raw"].n_times),
        "sfreq_final": float(out["sfreq_final"]),
        "cache_hit": bool(out["cache_hit"]),
    }, indent=2))


if __name__ == "__main__":
    main()
