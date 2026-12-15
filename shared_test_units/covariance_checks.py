"""Catch row permutations, invalid covariance sums and false FoM plateaus.

These unit tests exercise the covariance bookkeeping in covariance_fom.py
and covariance_metrics.py on matrices small enough to check by hand. A
survey covariance arrives as three components: the Gaussian part, the
super-sample part (SSC) and the connected non-Gaussian part (cNG); their
sum is the total matrix a forecast inverts. A figure of merit (FoM) is
the inverse square root of the determinant of a marginalized parameter
covariance block, so a larger FoM means a tighter forecast.

The convergence check behind compare_trials evaluates the forecast at
four settings (TRIALS): the default, a finer quadrature, denser tables,
and both refinements together. A setting is accepted only when every
strictly finer trial moves each FoM by less than the limit, so a flat
step in one direction cannot certify the other direction.

Run with pytest; no cosmological model is built.
"""

import numpy as np
import pytest

from shared_test_units.covariance_fom import TRIALS, compare_trials, validate_matrix
from shared_test_units.covariance_metrics import forecast_metrics


def small_matrices():
    """Two observables in two angular bins, with a signed connected term."""
    layout = {"observables": [[0, 1, 1], [3, 0, 0]], "size": 4, "coordinate": [3., 6.]}
    gaussian = np.diag([2., 3., 4., 5.])
    ssc = np.ones((4, 4)) * 0.1
    cng = np.diag([-0.1, 0.1, 0.2, 0.1])
    return layout, {
        "rows": np.array(layout["observables"]),
        "coordinate": np.array(layout["coordinate"]),
        "gaussian": gaussian, "ssc": ssc, "cng": cng, "total": gaussian + ssc + cng,
    }


@pytest.mark.parametrize("field", ["rows", "coordinate", "total", "ssc", "cng"])
def test_corrupt_covariance(field):
    """validate_matrix must refuse each corrupted field of a saved covariance.

    One field is damaged per case: the row table and bin coordinates are
    reversed (a permutation the layout no longer matches), the total is
    made inconsistent with the sum of its parts, the SSC part is made
    asymmetric, and the cNG part receives a NaN entry.
    """
    layout, arrays = small_matrices()
    validate_matrix(matrices=arrays, layout=layout)
    if field in ("rows", "coordinate"):
        arrays[field] = arrays[field][::-1]
    elif field == "total":
        arrays[field][0, 0] += 1.
    elif field == "ssc":
        arrays[field][0, 1] += 1.
    else:
        arrays[field][2, 1] = np.nan
    with pytest.raises((AssertionError, ValueError)):
        validate_matrix(matrices=arrays, layout=layout)


def test_indefinite_even_with_positive_diagonal():
    """An indefinite total must be refused although every diagonal is positive.

    The off-diagonal cNG entry 9 makes the total matrix indefinite, so a
    positive diagonal alone must not pass the validation: the Cholesky
    factorization inside validate_matrix has to fail.
    """
    layout, arrays = small_matrices()
    arrays["cng"][0, 1] = arrays["cng"][1, 0] = 9.
    arrays["total"] = arrays["gaussian"] + arrays["ssc"] + arrays["cng"]
    with pytest.raises((ValueError, np.linalg.LinAlgError)):
        validate_matrix(matrices=arrays, layout=layout)


def _example(scale):
    """Build forecast metrics for a diagonal toy covariance scaled by `scale`.

    The identity derivatives make every parameter width sqrt(scale), so a
    chosen sequence of scales translates directly into FoM shifts between
    the four convergence trials.
    """
    return forecast_metrics(
        total=np.eye(4) * scale,
        rows=np.arange(4),
        derivatives=np.eye(4),
        names=["As_1e9", "omegam", "w", "w0pwa"],
        gaussian_width=np.full(4, np.nan),
    )


def test_combined_change_cannot_hide_behind_small_steps():
    """Small per-direction shifts must not pass when their combination is large.

    Each single refinement moves the FoM by less than the limit, but the
    both-refinements trial moves it past the limit, so no setting may be
    selected and the finest trial stays unscored (passed is None: nothing
    stricter exists to compare it against).
    """
    results = dict(zip(TRIALS, map(_example, (1., 1.006, 1.007, 1.014)), strict=True))
    report = compare_trials(metrics=results)
    assert report["trials"]["default"]["passed"] is False
    assert report["trials"]["both"]["passed"] is None
    assert report["selected"] is None


def test_one_flat_direction_does_not_certify_the_other():
    """A flat quadrature direction must not certify the table direction.

    The quadrature refinement changes nothing (max_fraction 0) while the
    table refinement moves the FoM, so the quadrature trial has no
    stricter both-directions comparison that passes and nothing is
    selected.
    """
    results = dict(zip(TRIALS, map(_example, (1., 1.2, 1., 1.2)), strict=True))
    report = compare_trials(metrics=results)
    assert report["selected"] is None
    assert report["trials"]["quadrature"]["max_fraction"] == pytest.approx(0.)
    assert report["trials"]["quadrature"]["passed"] is None


def test_default_meets_full_screen():
    """When every refinement barely moves the FoM, the default is selected."""
    metrics = dict(zip(TRIALS, map(_example, (1., 1.001, 1.002, 1.003)), strict=True))
    assert compare_trials(metrics=metrics)["selected"] == "default"


def test_no_qualifying_setting():
    """No trial passes when the shifts exceed the limit, and a missing
    trial is an error: the comparison needs the complete set of four."""
    results = dict(zip(TRIALS, map(_example, (1., 1.02, 1.03, 1.1)), strict=True))
    assert compare_trials(metrics=results)["selected"] is None
    del results["both"]
    with pytest.raises(ValueError):
        compare_trials(metrics=results)


def test_mask_before_solve_and_marginalize():
    """Masked rows must leave the forecast before the covariance is inverted.

    The six-row matrix correlates row 0 with the excluded row 1. Inverting
    first and masking after would let that correlation sharpen the As_1e9
    width; masking first gives exactly sigma = sqrt(1.5) and the matching
    (A_s, Omega_m) FoM, which the test requires.
    """
    # Row 1 is excluded. Its correlation with row 0 must not add information.
    matrix = np.eye(6)
    matrix[0, 1] = matrix[1, 0] = 0.8
    jacobian = np.eye(5)
    jacobian[0, 4] = 1.
    metrics = forecast_metrics(
        total=matrix,
        rows=np.array([0, 2, 3, 4, 5]),
        derivatives=jacobian,
        names=["As_1e9", "omegam", "w", "w0pwa", "bias"],
        gaussian_width=np.array([np.nan] * 4 + [1.]),
    )
    assert metrics["sigma"]["As_1e9"] == pytest.approx(np.sqrt(1.5))
    assert metrics["fom"]["As_Om_lcdm"] == pytest.approx(1 / np.sqrt(1.5))
