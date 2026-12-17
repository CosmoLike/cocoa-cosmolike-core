"""Tests for shared_test_units/covariance_metrics.py, the forecast algebra.

What the tested code does in the pipeline
-----------------------------------------
forecast_metrics turns a survey covariance and the data vector's
parameter derivatives into Fisher forecasts. The Fisher matrix is
F = J^T C^-1 J, where J holds one derivative column per parameter and
C is the covariance restricted to the retained (active) rows; a
Gaussian prior on a nuisance parameter adds 1/width^2 to its diagonal.
The inverse of F is the forecast parameter covariance, from which the
code reports: marginalized errors (sigma), the (w0, wa) dark energy
plane — projecting (w, w0 + wa) coordinates onto (w0, wa) when the
example samples the sum — the (A_s, Omega_m) planes with dark energy
marginalized and with it fixed (the LCDM target), and figures of merit
FoM = 1/sqrt(det plane), the inverse area of each two-parameter
contour. metric_shifts compares two such forecasts: signed relative
changes of FoM and sigma, and the generalized eigenvalues of the two
planes ("modes"), which detect a rotation of the contour that leaves
its area unchanged.

Why these tests exist, and how they work
----------------------------------------
Every FoM ladder and covariance comparison in the projects reads these
numbers, so the algebra is checked against the same linear algebra
written out directly in the test, on matrices small enough to verify by
hand. The example's active rows are deliberately out of order, so a
wrong mask or a reordered derivative changes the result. The refusal
tests pin the validations: a covariance that is not positive definite
(even in rows the selection excludes), derivative directions the data
cannot resolve, a missing CPL coordinate, malformed rows and prior
widths, and mismatched targets in a comparison. All results must be
JSON-serializable without NaN, because they go into committed records.

A failure points at forecast_metrics or metric_shifts; the expected
values in the tests are computed independently in the test body.
"""

import json

import numpy as np
import pytest

from shared_test_units.covariance_metrics import forecast_metrics, metric_shifts


def _example():
    """Build a small correlated forecast input with one Gaussian nuisance.

    The full covariance is built as L L^T from a lower-triangular mixing
    matrix, so it is positive definite by construction. The selected rows
    [4, 1, 3, 0] are deliberately out of full-survey order: an incorrect
    mask or an accidental derivative reorder changes the result. The
    parameter set has the sampled (w, w0 + wa) dark energy coordinates
    and one nuisance with a Gaussian prior width (NaN width means no
    prior).

    Returns:
      (full covariance [5, 5], active row indices [4], derivatives
      [4 rows, 5 parameters], parameter names, Gaussian widths [5]);
      all values are dimensionless test coordinates.
    """
    mixing = np.array([
        [2.0, 0.0, 0.0, 0.0, 0.0],
        [0.3, 1.5, 0.0, 0.0, 0.0],
        [0.1, 0.2, 1.8, 0.0, 0.0],
        [0.0, 0.2, 0.3, 1.4, 0.0],
        [0.2, 0.1, 0.0, 0.1, 1.2],
    ])
    total = mixing @ mixing.T
    rows = np.array([4, 1, 3, 0])
    derivatives = np.array([
        [1.2, 0.1, 0.2, -0.4, 0.6],
        [0.2, 1.1, 0.1, 0.3, -0.5],
        [0.1, 0.3, 1.2, 0.2, 0.4],
        [-0.1, 0.2, 0.1, 1.3, 0.2],
    ])
    names = ["As_1e9", "omegam", "w", "w0pwa", "nuisance"]
    widths = np.array([np.nan, np.nan, np.nan, np.nan, 0.7])
    return total, rows, derivatives, names, widths


def test_forecast_matches_direct_gaussian_algebra():
    """Check every reported quantity against the algebra written out here.

    The test recomputes the Fisher matrix, adds the nuisance prior,
    inverts, projects the (w, w0 + wa) block onto (w0, wa), and builds
    the LCDM plane by dropping the dark energy rows from the information
    matrix before inverting (fixing, not marginalizing). Each reported
    marginal plane, sigma and FoM must match; fixing dark energy can
    only tighten the (A_s, Omega_m) plane, so the LCDM FoM must not be
    smaller than the w0wa one; and the record must serialize to JSON
    without NaN.
    """
    total, rows, derivatives, names, widths = _example()
    result = forecast_metrics(
        total=total,
        rows=rows,
        derivatives=derivatives,
        names=names,
        gaussian_width=widths,
    )
    active = total[np.ix_(rows, rows)]
    information = derivatives.T @ np.linalg.solve(active, derivatives)
    information[4, 4] += 1.0 / widths[4] ** 2
    expected = np.linalg.inv(information)
    dark = expected[np.ix_([2, 3], [2, 3])]
    projection = np.array([[1.0, 0.0], [-1.0, 1.0]])
    expected_dark = projection @ dark @ projection.T
    expected_amplitude = expected[np.ix_([0, 1], [0, 1])]
    expected_lcdm = np.linalg.inv(information[np.ix_([0, 1, 4], [0, 1, 4])])[:2, :2]

    np.testing.assert_allclose(result["marginal"]["w0_wa"], expected_dark)
    np.testing.assert_allclose(result["marginal"]["As_Om_w0wa"], expected_amplitude)
    np.testing.assert_allclose(result["marginal"]["As_Om_lcdm"], expected_lcdm)
    np.testing.assert_allclose(result["sigma"]["wa"], np.sqrt(expected_dark[1, 1]))
    np.testing.assert_allclose(result["sigma"]["nuisance"], np.sqrt(expected[4, 4]))
    for target, plane in result["marginal"].items():
        np.testing.assert_allclose(result["fom"][target], 1.0 / np.sqrt(np.linalg.det(plane)))
    assert result["fom"]["As_Om_lcdm"] >= result["fom"]["As_Om_w0wa"]
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("dark_names", [("w0", "wa"), ("w", "wa")])
def test_direct_dark_energy_coordinates(dark_names):
    """Check the no-projection path for directly sampled CPL coordinates.

    When the example samples (w0, wa) directly — or names w0 as w — no
    coordinate change is needed: with identity inputs the dark energy
    plane must be the identity and both FoMs 1. This pins the naming
    convention so a renamed coordinate does not silently go through the
    (w, w0 + wa) projection.
    """
    names = ["As_1e9", "omegam", dark_names[0], dark_names[1]]
    derivatives = np.eye(4)
    result = forecast_metrics(
        total=np.eye(4),
        rows=np.arange(4),
        derivatives=derivatives,
        names=names,
        gaussian_width=[np.nan] * 4,
    )
    np.testing.assert_array_equal(result["marginal"]["w0_wa"], np.eye(2))
    assert 1.0 == result["fom"]["w0_wa"]
    assert 1.0 == result["fom"]["As_Om_lcdm"]


def test_lcdm_only_target():
    """Check that a fixed-dark-energy forecast reports only the LCDM target.

    With no sampled dark energy coordinate there is no (w0, wa) plane to
    report; inventing one would quote a FoM the forecast never measured.
    Only the (A_s, Omega_m) LCDM entries may appear.
    """
    result = forecast_metrics(
        total=np.eye(3),
        rows=np.array([2, 0]),
        derivatives=np.eye(2),
        names=["As_1e9", "omegam"],
        gaussian_width=[np.nan, np.nan],
    )
    assert list(result["fom"]) == ["As_Om_lcdm"]
    assert list(result["marginal"]) == ["As_Om_lcdm"]
    assert 1.0 == result["fom"]["As_Om_lcdm"]


def test_bad_covariance_and_fisher_directions_fail():
    """Check the covariance and derivative validations.

    A negative diagonal and a non-positive-definite off-diagonal must
    both be refused — the second even though the bad entry sits in a row
    the selection excludes, because the delivered full matrix must be a
    valid covariance before any selection. A derivative matrix with a
    zero or numerically negligible direction must be refused too: such a
    parameter is unconstrained, and inverting its Fisher matrix would
    produce huge, meaningless errors instead of an error message.
    """
    total = np.eye(3)
    total[1, 1] = -1.0
    with pytest.raises(ValueError, match="Full covariance"):
        forecast_metrics(
            total=total,
            rows=[0, 2],
            derivatives=np.eye(2),
            names=["As_1e9", "omegam"],
            gaussian_width=[np.nan, np.nan],
        )
    # A positive diagonal is insufficient: the excluded full-survey row
    # still participates in the delivered matrix's validity check.
    total = np.eye(3)
    total[0, 1] = 2.0
    total[1, 0] = 2.0
    with pytest.raises(ValueError, match="Full covariance is not positive definite"):
        forecast_metrics(
            total=total,
            rows=[0, 2],
            derivatives=np.eye(2),
            names=["As_1e9", "omegam"],
            gaussian_width=[np.nan, np.nan],
        )
    with pytest.raises(ValueError, match="cannot resolve"):
        forecast_metrics(
            total=np.eye(2),
            rows=[0, 1],
            derivatives=np.array([[1.0, 1.0], [0.0, 0.0]]),
            names=["As_1e9", "omegam"],
            gaussian_width=[np.nan, np.nan],
        )
    with pytest.raises(ValueError, match="cannot resolve"):
        forecast_metrics(
            total=np.eye(2),
            rows=[0, 1],
            derivatives=np.array([[1.0, 1.0], [0.0, 1.0e-7]]),
            names=["As_1e9", "omegam"],
            gaussian_width=[np.nan, np.nan],
        )


def test_incomplete_dark_pair_and_derivative_shape_fail():
    """Check that an incomplete CPL pair or wrong derivative shape is refused.

    Sampling w without its companion coordinate leaves the (w0, wa)
    projection undefined, and a derivative matrix whose row count does
    not match the selected covariance rows cannot form J^T C^-1 J. Both
    must raise with messages naming the problem.
    """
    with pytest.raises(ValueError, match="exactly one"):
        forecast_metrics(
            total=np.eye(3),
            rows=[0, 1, 2],
            derivatives=np.eye(3),
            names=["As_1e9", "omegam", "w"],
            gaussian_width=[np.nan] * 3,
        )
    with pytest.raises(ValueError, match="Derivative"):
        forecast_metrics(
            total=np.eye(3),
            rows=[2, 0],
            derivatives=np.eye(3, 2),
            names=["As_1e9", "omegam"],
            gaussian_width=[np.nan] * 2,
        )


@pytest.mark.parametrize("rows, widths", [
    ([0, 0], [np.nan, np.nan]),
    ([0.0, 1.0], [np.nan, np.nan]),
    ([0, 1], [0.0, np.nan]),
    ([0, 1], [np.inf, np.nan]),
])
def test_invalid_selection_and_prior_fail(rows, widths):
    """Check the malformed-input refusals for rows and prior widths.

    A duplicated row index, a float row index, a zero prior width and an
    infinite prior width each have no sensible meaning (a width of zero
    would add infinite information; NaN is the only way to say "no
    prior"). Each must raise instead of being coerced.
    """
    with pytest.raises(ValueError):
        forecast_metrics(
            total=np.eye(2),
            rows=rows,
            derivatives=np.eye(2),
            names=["As_1e9", "omegam"],
            gaussian_width=widths,
        )


def test_metric_shifts_and_rotated_modes():
    """Check the shift report between two forecasts, including rotated contours.

    The comparison plane is built from the reference's Cholesky factor
    with the two principal directions scaled by 2 and 0.5, so its area
    (and FoM shift arithmetic) alone would miss part of the change. The
    scalar shifts must be signed relative changes (FoM -0.5, sigma +0.1
    and -0.1), and the mode entries must be the generalized eigenvalues
    [0.5, 2.0] that expose the per-direction scaling. The record must
    serialize to JSON without NaN.
    """
    reference_plane = np.array([[2.0, 0.4], [0.4, 1.0]])
    factor = np.linalg.cholesky(reference_plane)
    comparison_plane = factor @ np.diag([2.0, 0.5]) @ factor.T
    base = {
        "fom": {"As_Om_lcdm": 2.0},
        "sigma": {"As_1e9": 1.0, "omegam": 1.0},
        "marginal": {"As_Om_lcdm": reference_plane.tolist()},
    }
    other = {
        "fom": {"As_Om_lcdm": 1.0},
        "sigma": {"As_1e9": 1.1, "omegam": 0.9},
        "marginal": {"As_Om_lcdm": comparison_plane.tolist()},
    }
    shifts = metric_shifts(base=base, other=other)
    assert -0.5 == shifts["fom"]["As_Om_lcdm"]
    np.testing.assert_allclose(shifts["sigma"]["As_1e9"], 0.1)
    np.testing.assert_allclose(shifts["sigma"]["omegam"], -0.1)
    np.testing.assert_allclose(
        shifts["modes"]["As_Om_lcdm"],
        [0.5, 2.0],
    )
    json.dumps(shifts, allow_nan=False)


def test_metric_shifts_refuse_mismatched_targets():
    """Check that two forecasts of different targets cannot be compared.

    The base reports an LCDM plane and the other a w0wa plane; a shift
    between planes of different parameters is meaningless, so
    metric_shifts must raise that the keys must match rather than
    pairing them by position.
    """
    base = {
        "fom": {"As_Om_lcdm": 1.0},
        "sigma": {"As_1e9": 1.0},
        "marginal": {"As_Om_lcdm": [[1.0, 0.0], [0.0, 1.0]]},
    }
    other = {
        "fom": {"As_Om_w0wa": 1.0},
        "sigma": {"As_1e9": 1.0},
        "marginal": {"As_Om_w0wa": [[1.0, 0.0], [0.0, 1.0]]},
    }
    with pytest.raises(ValueError, match="keys must match"):
        metric_shifts(base=base, other=other)
