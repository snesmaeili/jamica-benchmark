"""Regression tests for B0.5 audited metric fixes (`bench/fix-audited-metrics`)."""
from __future__ import annotations

import mne
import numpy as np
import pytest


def test_item1_dipolarity_conductivity_order(monkeypatch):
    """Item 1: Inside-out radii (71, 72, 79, 85) mm must pair CSF=1.0 with 72 mm and skull=0.0042 with 79 mm."""
    from amica_python.benchmark import dipolarity

    captured = {}
    orig_make_sphere = mne.bem.make_sphere_model

    def spy_make_sphere_model(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        return orig_make_sphere(*args, **kwargs)

    monkeypatch.setattr(mne.bem, "make_sphere_model", spy_make_sphere_model)

    # Build a minimal info with a standard montage so _make_sphere_bem works
    # both before (no-arg) and after (info-accepting) Item 2.
    import inspect
    sig = inspect.signature(dipolarity._make_sphere_bem)
    if "info" in sig.parameters:
        montage = mne.channels.make_standard_montage("standard_1020")
        info = mne.create_info(montage.ch_names[:16], 250.0, "eeg")
        info.set_montage(montage)
        bem = dipolarity._make_sphere_bem(info=info)
    else:
        bem = dipolarity._make_sphere_bem()

    rel_radii = tuple(captured["kwargs"]["relative_radii"])
    sigmas = tuple(captured["kwargs"]["sigmas"])
    expected_radii = (71 / 85, 72 / 85, 79 / 85, 1.0)
    expected_sigmas = (0.33, 1.0, 0.0042, 0.33)  # brain, CSF, skull, scalp

    assert np.allclose(rel_radii, expected_radii), f"Unexpected relative_radii: {rel_radii}"
    assert np.allclose(sigmas, expected_sigmas), (
        f"Conductivities {sigmas} do not match inside-out brain/CSF/skull/scalp "
        f"order {expected_sigmas} for radii {rel_radii}"
    )
    # Also verify MNE's constructed ConductorModel layer table directly
    layers = bem["layers"]
    assert len(layers) == 4
    assert np.isclose(layers[1]["rel_rad"], 72 / 85)
    assert np.isclose(layers[1]["sigma"], 1.0), f"72 mm CSF shell got sigma={layers[1]['sigma']}"
    assert np.isclose(layers[2]["rel_rad"], 79 / 85)
    assert np.isclose(layers[2]["sigma"], 0.0042), f"79 mm skull shell got sigma={layers[2]['sigma']}"


def test_item2_dipolarity_montage_fitted_sphere(monkeypatch):
    """Item 2: Sphere BEM must use montage-fitted r0='auto', head_radius='auto' and achieve RV < 1% on shifted montage."""
    from amica_python.benchmark import dipolarity

    # Build a 64-electrode spherical montage centred at a shifted head origin
    shift = np.array([0.0, 0.015, 0.045])
    radius = 0.092
    n_ch = 64
    idx = np.arange(n_ch) + 0.5
    phi = np.arccos(1.0 - 1.25 * idx / n_ch)
    theta = np.pi * (1.0 + 5.0**0.5) * idx
    pts = np.column_stack([
        radius * np.sin(phi) * np.cos(theta),
        radius * np.sin(phi) * np.sin(theta),
        radius * np.cos(phi),
    ]) + shift
    ch_names = [f"E{i + 1}" for i in range(n_ch)]
    montage = mne.channels.make_dig_montage(
        ch_pos={name: pts[i] for i, name in enumerate(ch_names)},
        coord_frame="head",
    )
    info = mne.create_info(ch_names, 250.0, "eeg")
    info.set_montage(montage)
    with info._unlock():
        info["dev_head_t"] = mne.transforms.Transform("meg", "head", np.eye(4))

    # Forward-simulate an exact single dipole inside the true shifted sphere
    bem_true = mne.bem.make_sphere_model(
        r0=tuple(shift),
        head_radius=radius,
        relative_radii=(71 / 85, 72 / 85, 79 / 85, 1.0),
        sigmas=(0.33, 1.0, 0.0042, 0.33),
        verbose="ERROR",
    )
    dip_pos = shift + np.array([0.02, -0.01, 0.03])
    dip_ori = np.array([0.0, 0.0, 1.0])
    fwd = mne.make_forward_solution(
        info,
        trans=None,
        src=mne.setup_volume_source_space(pos={"rr": dip_pos[None], "nn": dip_ori[None]}),
        bem=bem_true,
        meg=False,
        eeg=True,
        verbose="ERROR",
    )
    topo = (fwd["sol"]["data"] @ np.array([0.0, 0.0, 100e-9])).ravel()

    class _FakeICA:
        def __init__(self, comp):
            self._comp = comp
            self.info = None

        def get_components(self):
            return self._comp

    captured = {}
    orig_make_sphere = mne.bem.make_sphere_model

    def spy_make_sphere_model(*args, **kwargs):
        captured["kwargs"] = kwargs
        return orig_make_sphere(*args, **kwargs)

    monkeypatch.setattr(mne.bem, "make_sphere_model", spy_make_sphere_model)

    rv_df = dipolarity.fit_ic_dipoles(_FakeICA(topo[:, None]), info=info)
    assert rv_df.loc[0, "ok"], f"Dipole fit failed: {rv_df.loc[0, 'error']}"
    rv_pct = float(rv_df.loc[0, "residual_variance_percent"])
    assert captured["kwargs"].get("r0") == "auto", f"Expected r0='auto', got {captured['kwargs'].get('r0')!r}"
    assert captured["kwargs"].get("head_radius") == "auto", (
        f"Expected head_radius='auto', got {captured['kwargs'].get('head_radius')!r}"
    )
    assert rv_pct < 1.0, f"Synthetic single dipole on shifted montage gave RV={rv_pct:.3f}% (expected < 1.0%)"

