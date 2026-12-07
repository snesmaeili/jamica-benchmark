"""Equivalent-dipole residual variance per ICA component.

Implements the Delorme 2012 / Frank 2022 dipolarity metric: for each IC scalp
map, fit a single equivalent dipole with `mne.fit_dipole` against a spherical
4-shell BEM head model and report ``residual_variance_percent = 100 - GOF``.

This is the **true** dipolarity (not ICLabel-proxy). Frank 2022 uses
radii 71/72/79/85 mm and conductances 0.33/1.0/0.0042/0.33 S/m
(brain/CSF/skull/scalp, inside-out) for the 4-shell sphere; those are
the defaults below.

Usage (Python)::

    from amica_python.benchmark.dipolarity import fit_ic_dipoles
    rv_df = fit_ic_dipoles(ica, info=raw.info, sfreq=raw.info["sfreq"])
    # rv_df.columns = ['component', 'dipole_x', 'dipole_y', 'dipole_z',
    #                  'gof', 'residual_variance_percent', 'ok']

Performance: ~5-10 sec per IC × 64 ICs = ~5-10 min total. Acceptable as a
post-fit one-shot in `runner.compute_v3_artifacts` when the user opts in via
``--compute-dipoles`` (default off in pilot mode, on in paper mode).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


# Frank 2022 spherical 4-shell BEM parameters (montage-fitted centre & radius)
SPHERE_FRANK_2022 = dict(
    r0="auto",
    head_radius="auto",
    relative_radii=(71/85, 72/85, 79/85, 1.0),
    sigmas=(0.33, 1.0, 0.0042, 0.33),   # brain / CSF / skull / scalp (S/m)
)


@dataclass
class ICDipoleFit:
    component: int
    dipole_x: float | None
    dipole_y: float | None
    dipole_z: float | None
    gof: float | None
    residual_variance_percent: float | None
    ok: bool
    error: str | None = None


def _sanitize_info_dig(info):
    """Return a copy of ``info`` with non-finite digitization points stripped.

    EEGLAB ``.set`` files that contain unlocalized auxiliary channels (such as
    ``ds004505`` noise, EMG, and IMU channels) leave ``[nan, nan, nan]``
    ``FIFFV_POINT_EEG`` entries in ``info["dig"]`` even after ``raw.pick()``
    drops those channels. ``mne.bem.fit_sphere_to_headshape`` feeds every EEG
    digitization point to ``np.linalg.lstsq``, which fails in LAPACK with
    ``SVD did not converge in Linear Least Squares`` if any entry is non-finite.

    The caller's ``info`` is never mutated. When all digitization points are
    already finite (e.g. ``ds004504`` and ``ds004621``), ``info["dig"]`` is left
    identically unchanged.
    """
    info_clean = info.copy()
    dig = info_clean.get("dig")
    if dig:
        clean_dig = [
            d for d in dig
            if d is not None and np.all(np.isfinite(np.asarray(d["r"], dtype=float)))
        ]
        if len(clean_dig) != len(dig):
            with info_clean._unlock():
                info_clean["dig"] = clean_dig
    return info_clean


def _make_sphere_bem(info=None):
    """Build the Frank 2022 spherical 4-shell BEM fitted to the sensor montage."""
    import mne
    if info is None:
        raise ValueError(
            "info with sensor positions/digitization points is required for "
            "montage-fitted sphere model (r0='auto', head_radius='auto')."
        )
    info_clean = _sanitize_info_dig(info)
    return mne.bem.make_sphere_model(
        r0=SPHERE_FRANK_2022["r0"],
        head_radius=SPHERE_FRANK_2022["head_radius"],
        info=info_clean,
        relative_radii=SPHERE_FRANK_2022["relative_radii"],
        sigmas=SPHERE_FRANK_2022["sigmas"],
        verbose="ERROR",
    )


def _evoked_from_topomap(topomap: np.ndarray, info, sfreq: float, picks_with_loc=None):
    """Wrap a single IC scalp map as a 1-sample mne.EvokedArray.

    Sets the average EEG reference + an identity dev_head_t (required by
    mne.fit_dipole for EEG-only data). When `picks_with_loc` is provided,
    drops channels lacking 3D positions so mne.fit_dipole doesn't reject the
    whole evoked.

    `topomap` shape: (n_channels,). Output is an Evoked with one time point.
    """
    import mne
    data = np.asarray(topomap, dtype=float).reshape(-1, 1)
    info_copy = info.copy()
    # EEG-only Info often lacks dev_head_t; identity transform is correct
    # because EEG sensors are typically defined in head coords already.
    if info_copy.get("dev_head_t") is None:
        with info_copy._unlock():
            info_copy["dev_head_t"] = mne.transforms.Transform("meg", "head", np.eye(4))
    evoked = mne.EvokedArray(data, info=info_copy, tmin=0.0, nave=1, verbose="ERROR")
    if picks_with_loc is not None:
        evoked = evoked.pick(picks_with_loc, verbose="ERROR")
    evoked = evoked.set_eeg_reference("average", projection=True, verbose="ERROR")
    evoked.apply_proj(verbose="ERROR")
    return evoked


def _channels_with_known_positions(info) -> list[str]:
    """Return the subset of EEG channel names that have finite 3-D locations."""
    import numpy as np
    keep = []
    chs = info["chs"] if isinstance(info, dict) else info.get("chs", [])
    for ch in chs:
        loc = ch.get("loc") if isinstance(ch, dict) else getattr(ch, "loc", None)
        if loc is None:
            continue
        xyz = np.asarray(loc)[:3]
        if np.all(np.isfinite(xyz)) and np.any(xyz != 0):
            keep.append(ch["ch_name"] if isinstance(ch, dict) else getattr(ch, "ch_name", None))
    return [c for c in keep if c]


def fit_ic_dipoles(
    ica,
    *,
    info=None,
    cov=None,
    bem=None,
    trans=None,
    sfreq: float | None = None,
    components: list[int] | None = None,
    verbose: str = "ERROR",
):
    """Fit one equivalent dipole per ICA component, return a DataFrame.

    Parameters
    ----------
    ica : mne.preprocessing.ICA
        Fitted ICA whose ``get_components()`` returns the per-IC scalp maps.
    info : mne.Info, optional
        Channel info. Required if `ica` does not carry one.
    cov : mne.Covariance, optional
        Noise covariance. Defaults to identity if not provided.
    bem : mne.bem.ConductorModel, optional
        Head conductor model. Defaults to the Frank 2022 4-shell sphere.
    trans : str | mne.Transform, optional
        Head ↔ MRI transform. Pass ``None`` (default) for the sphere model;
        the sphere lives in head coordinates so no MRI is required.
    sfreq : float, optional
        Used only to construct the 1-sample EvokedArray; defaults to 250.
    components : list[int], optional
        Subset of IC indices to fit. Defaults to all.

    Returns
    -------
    pandas.DataFrame with columns
        component, dipole_x, dipole_y, dipole_z, gof,
        residual_variance_percent, ok, error
    """
    import mne
    import pandas as pd

    if info is None:
        info = ica.info
    if info is None:
        raise ValueError("info must be provided (mne.Info with EEG channels + montage)")
    # Strip any non-finite digitization points on a copy (never mutates caller).
    info = _sanitize_info_dig(info)
    # Restrict info to the exact channels (and order) fitted by `ica` so bad or
    # non-EEG channels excluded from ICA cannot misalign `ica.get_components()`.
    ica_ch_names = getattr(ica, "ch_names", None)
    if ica_ch_names:
        ica_ch_list = list(ica_ch_names)
        missing_chs = [c for c in ica_ch_list if c not in info["ch_names"]]
        if missing_chs:
            raise ValueError(
                f"ICA channels missing from `info`: {missing_chs[:10]}"
            )
        pick_idx = [info["ch_names"].index(c) for c in ica_ch_list]
        info = mne.pick_info(info, pick_idx, copy=True)
    if sfreq is None:
        sfreq = float(info["sfreq"]) if info.get("sfreq") else 250.0
    # mne.fit_dipole rejects an evoked if ANY of its EEG channels lacks a 3-D
    # position. Restrict every fit to the subset of channels that DO have a
    # known location.
    picks_with_loc = _channels_with_known_positions(info)
    if not picks_with_loc:
        raise ValueError(
            "No EEG channels with finite 3-D positions found in `info`. "
            "Call `raw.set_montage('standard_1005')` (or similar) before "
            "passing `raw.info` to fit_ic_dipoles."
        )
    if bem is None:
        bem = _make_sphere_bem(info=info)
    if cov is None:
        n_keep = len(picks_with_loc)
        # Build a CAR projector matching the one `_evoked_from_topomap` adds
        # so the noise covariance and evoked share identical EEG reference projs.
        loc_idx = [info["ch_names"].index(c) for c in picks_with_loc]
        info_loc = mne.pick_info(info, loc_idx, copy=True)
        evoked_ref = mne.EvokedArray(
            np.zeros((n_keep, 1), dtype=float),
            info=info_loc,
            tmin=0.0,
            nave=1,
            verbose="ERROR",
        )
        evoked_ref = evoked_ref.set_eeg_reference("average", projection=True, verbose="ERROR")
        cov = mne.Covariance(
            np.eye(n_keep), picks_with_loc,
            [b for b in info_loc["bads"] if b in picks_with_loc],
            evoked_ref.info["projs"], nfree=1, verbose="ERROR",
        )

    topographies = np.asarray(ica.get_components(), dtype=float)   # (n_ch, n_components)
    n_ch, n_components = topographies.shape
    if n_ch != len(info["ch_names"]):
        raise ValueError(
            f"Topography channel count ({n_ch}) does not match info ({len(info['ch_names'])})."
        )
    if components is None:
        components = list(range(n_components))

    rows: list[ICDipoleFit] = []
    for k in components:
        topo_full = topographies[:, k]
        try:
            evoked = _evoked_from_topomap(
                topo_full, info=info, sfreq=sfreq, picks_with_loc=picks_with_loc,
            )
            dip, residual = mne.fit_dipole(
                evoked, cov=cov, bem=bem, trans=trans, verbose=verbose,
            )
            gof = float(dip.gof[0]) if dip is not None and len(dip.gof) else None
            pos = dip.pos[0] if dip is not None and len(dip.pos) else (None, None, None)
            rows.append(ICDipoleFit(
                component=int(k),
                dipole_x=float(pos[0]) if pos[0] is not None else None,
                dipole_y=float(pos[1]) if pos[1] is not None else None,
                dipole_z=float(pos[2]) if pos[2] is not None else None,
                gof=gof,
                residual_variance_percent=(100.0 - gof) if gof is not None else None,
                ok=True,
            ))
        except Exception as exc:
            rows.append(ICDipoleFit(
                component=int(k),
                dipole_x=None, dipole_y=None, dipole_z=None,
                gof=None, residual_variance_percent=None,
                ok=False, error=str(exc),
            ))

    return pd.DataFrame([r.__dict__ for r in rows])


def summarize_near_dipolar(rv_df, thresholds=(5.0, 10.0)) -> dict:
    """ND_X% = percent of ALL components with successful fit and residual variance <= X.

    Failed fits (``ok == False`` or NaN RV) are counted as non-dipolar in the
    denominator (``n_components``) rather than dropped, preventing failed fits
    from artificially inflating ``nd_5_percent`` / ``nd_10_percent`` (R4-08).

    Returns a dict {nd_5_percent: ..., nd_10_percent: ..., n_components: ...,
    n_ok: ..., n_failed: ..., mean/median_residual_variance_percent: ...}
    suitable for inclusion in the per-method JSON's `dipolarity` block.
    """
    n_total = int(len(rv_df))
    out: dict = {"n_components": n_total}
    rv_col = rv_df["residual_variance_percent"]
    if "ok" in rv_df.columns:
        valid_mask = rv_df["ok"].astype(bool) & rv_col.notna()
    else:
        valid_mask = rv_col.notna()
    rv = rv_col[valid_mask].astype(float)
    n_ok = int(valid_mask.sum())
    out["n_ok"] = n_ok
    out["n_failed"] = int(n_total - n_ok)
    for thr in thresholds:
        key = f"nd_{int(thr)}_percent"
        out[key] = float(100.0 * int((rv <= thr).sum()) / n_total) if n_total > 0 else None
    out["mean_residual_variance_percent"] = float(rv.mean()) if n_ok else None
    out["median_residual_variance_percent"] = float(rv.median()) if n_ok else None
    return out
