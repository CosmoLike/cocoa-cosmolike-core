"""Run the standalone three-probe predictions on the likelihood grids."""

from pathlib import Path

import numpy as np
import pytest

import cosmolike_core as cl


def test_real_projection_limit_checks_the_active_nonlimber_range():
    cl.initialize(n_threads=2)
    cl.raw.init_lmax_nonlimber(225)
    cl.raw.init_ntable_lmax(65000)
    for bad in (0, 224, 2**31-1):
        with pytest.raises(ValueError):
            cl.raw.init_ntable_lmax(bad)
    with pytest.raises(ValueError):
        cl.raw.init_lmax_nonlimber(65001)
    cl.initialize(n_threads=2)
    cl.raw.init_lmax_nonlimber(65001)
    cl.initialize(n_threads=2)


@pytest.mark.parametrize("survey_name", ["lsst_y1", "roman_real", "roman_fourier"])
def test_three_probe_mcmc_projection(monkeypatch, survey_name):
    """Check sampling, bin order and calibration before building a covariance."""
    pytest.importorskip("camb")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    from _optical import prediction
    from lsst_y1_3x2pt import survey_inputs
    import roman_fourier_3x2pt
    import roman_real_3x2pt

    if survey_name == "lsst_y1":
        survey, excluded = survey_inputs(), []
        angles = np.geomspace(2.5, 900., 27)
    elif survey_name == "roman_real":
        survey, excluded = roman_real_3x2pt.survey_inputs()
        angles = np.geomspace(2.5, 250., 16)
    else:
        survey, excluded = roman_fourier_3x2pt.survey_inputs()
        angles = None

    signal, scale, tables = prediction(2, survey, excluded, angles)
    assert signal.size == {"lsst_y1": 1560, "roman_real": 2115,
                           "roman_fourier": 1485}[survey_name]
    assert np.all(np.isfinite(signal))
    if angles is None:
        # The MCMC observable is evaluated at log centers. Averaging
        # over integer multipoles would change even the first entry.
        edges = np.geomspace(30., 4000., 16)
        np.testing.assert_allclose(scale, np.sqrt(edges[:-1]*edges[1:]), rtol=2.e-14)
        expected = cl.raw.C_ss_tomo_limber(scale)[0][:, 0, 0]
        dimensions = (1750, 837)
    else:
        # Each source contributes one multiplicative shear calibration.
        m = survey.get("calibration", np.zeros(len(survey["bias"])))
        expected = cl.raw.xi_pm_tomo()[0][:, 0, 0] * ((1. + m[0]) * (1. + m[0]))
        dimensions = (1500, 210)
    np.testing.assert_array_equal(signal[0], expected)
    assert (len(tables["log10k_2D"]), len(tables["z_2D"])) == dimensions


def test_cmb_signal_readers_require_their_inputs():
    cl.initialize(n_threads=1)
    with pytest.raises(RuntimeError):
        cl.raw.C_kk_limber_table([10., 100.])
    with pytest.raises(RuntimeError):
        cl.raw.w_gk_tomo()
    for tau in [-0.1, float("nan")]:
        with pytest.raises(ValueError, match="tau"):
            cl.get_camb_cosmology(omegam=0.3, omegab=0.05, H0=70., ns=0.96,
                                  As_1e9=2.1, tau=tau)
