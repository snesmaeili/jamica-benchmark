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
