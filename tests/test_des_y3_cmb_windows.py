"""Regression checks for the standalone DES × Planck example's windows."""

from pathlib import Path
import runpy

import numpy as np
import pytest


@pytest.fixture
def example(monkeypatch):
    examples = Path(__file__).resolve().parents[1] / "examples"
    monkeypatch.syspath_prepend(str(examples))
    return runpy.run_path(str(examples / "des_y3_6x2pt_cmb.py"))


def test_baseline_mask_and_synthetic_windows(example):
    example["cl"].initialize(n_threads=1)
    example["raw"].init_binning(30, 0.25, 250.)
    _, rows = example["measured_pairs"]()
    ell = np.arange(2., 2501.)
    pixel_window, cross_filter, bands, offsets = example["cmb_windows"](ell)
    mask = example["scale_cuts"](rows, bands @ ell)["mask"]

    # The project baseline uses the first 4 MagLim bins for the galaxy
    # observables. All source bins and nine CMB auto bands remain.
    starts = (
        [10]*20 + np.repeat([20, 19, 17, 16, 30, 30], 4).tolist()
        + [21, 20, 18, 18, 30, 30] + [20, 19, 18, 17, 30, 30] + [18]*4
    )
    expected = np.arange(30)[None, :] >= np.asarray(starts)[:, None]
    np.testing.assert_array_equal(mask, np.r_[expected.ravel(), np.ones(9, bool)])
    assert mask.size == 1809
    assert mask.sum() == 738
    np.testing.assert_array_equal(ell[cross_filter > 0], np.arange(8, 2049))
    pixel_sigma2 = 4*np.pi/(12*1024**2)/12
    beam_sigma2 = np.deg2rad(7./60)**2/(8*np.log(2))
    np.testing.assert_allclose(pixel_window, np.exp(-0.5*ell*(ell+1)*pixel_sigma2))
    expected_filter = np.exp(-0.5*ell*(ell+1)*(pixel_sigma2+beam_sigma2))
    expected_filter[(ell < 8) | (ell > 2048)] = 0.
    np.testing.assert_allclose(cross_filter, expected_filter)
    np.testing.assert_allclose(bands.sum(axis=1), 1.)
    np.testing.assert_array_equal(offsets, np.zeros(9))
    for band, lo, hi in zip(bands, example["CMB_BAND_FIRST"], example["CMB_BAND_LAST"]):
        active = (ell >= lo) & (ell <= hi)
        np.testing.assert_array_equal(band > 0, active)
        np.testing.assert_allclose(band[active], (2*ell[active]+1)/(2*ell[active]+1).sum())
