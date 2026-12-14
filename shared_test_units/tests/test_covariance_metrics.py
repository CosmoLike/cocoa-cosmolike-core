"""Check covariance forecasts with small analytic Gaussian models."""

import json

import numpy as np
import pytest

from shared_test_units.covariance_metrics import forecast_metrics, metric_shifts


def _example():
    """Build a full covariance and ordered active-row Jacobian with a nuisance.

    The selected rows are deliberately out of full-survey order. That makes
    an incorrect mask or an accidental derivative reorder change the result.

    Arguments:
      none.

    Returns:
      (full covariance [5,5], row indices [4], derivatives [4,5], names,
      Gaussian widths [5]); all values are dimensionless test coordinates.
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
    """Prior, nuisance marginalization, CPL projection and fixing must agree."""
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
    """Direct CPL coordinates use their own marginalized two-dimensional plane."""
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
    """A Fisher file with fixed dark energy supplies only its LCDM target."""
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
    """A full-matrix failure and an unconstrained parameter cannot get an FoM."""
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
    """A missing CPL coordinate or a mismatched row count has no forecast."""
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
    """Rows and saved prior widths must preserve their explicit meaning."""
    with pytest.raises(ValueError):
        forecast_metrics(
            total=np.eye(2),
            rows=rows,
            derivatives=np.eye(2),
            names=["As_1e9", "omegam"],
            gaussian_width=widths,
        )


def test_metric_shifts_and_rotated_modes():
    """Generalized eigenvalues detect axis changes, with signed scalar shifts."""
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
    """Comparing different parameter planes must fail before reporting modes."""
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
