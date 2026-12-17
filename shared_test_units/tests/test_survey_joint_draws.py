"""Check complete joint Fisher draws for a synthetic free-bias survey.

The focused bank must measure its 68% and 68–95% groups in the full
cosmology, linear-bias and quadratic-bias metric. The broad bank uses the
Cobaya prior separately. These small inputs test the draw contract without
constructing a likelihood model.
"""

import numpy as np
import pytest

from shared_test_units.common import focused_limits
from shared_test_units.survey_joint_draws import draw_joint_points


def _joint_input():
    """Build a coupled three-parameter Fisher region and hard-cut prior.

    Returns:
      (info, names, center, precision, bounds) for a toy survey with one
      cosmology coordinate, one linear bias and one quadratic bias.
    """
    names = ["omegam", "lens_B1_1", "lens_B2_1"]
    info = {
        "likelihood": {"toy.clustering": {}},
        "params": {
            "omegam": {"prior": {"min": 0.2, "max": 0.45}},
            "lens_B1_1": {"prior": {"min": 0.4, "max": 2.6}},
            "lens_B2_1": {"prior": {"min": -1.0, "max": 1.0}},
        },
        "prior": {
            "bias_cut": (
                "lambda lens_B1_1, lens_B2_1: "
                "0.0 if lens_B1_1 + lens_B2_1 < 2.4 else -np.inf"
            ),
        },
    }
    center = np.array([0.31, 1.4, 0.2])
    precision = np.array([
        [10000.0, -50.0, 30.0],
        [-50.0, 25.0, -18.0],
        [30.0, -18.0, 25.0],
    ])
    bounds = (
        np.array([0.25, 0.8, -0.55]),
        np.array([0.36, 2.0, 0.65]),
    )
    return info, names, center, precision, bounds


def test_joint_draws_cover_all_coordinates_and_full_fisher_shell():
    """Require complete, deterministic focused and separate broad banks."""
    info, names, center, precision, bounds = _joint_input()
    focused, broad = draw_joint_points(
        info=info, names=names, center=center, covariance=np.linalg.inv(precision),
        bounds=bounds, seed=37,
    )
    assert len(focused) == len(broad) == 25
    assert (focused, broad) == draw_joint_points(
        info=info, names=names, center=center, covariance=np.linalg.inv(precision),
        bounds=bounds, seed=37,
    )

    for bank in (focused, broad):
        for point in bank:
            assert set(point) == set(names)
            assert 0.2 < point["omegam"] < 0.45
            assert 0.4 <= point["lens_B1_1"] <= 2.6
            assert -1.0 <= point["lens_B2_1"] <= 1.0
            assert point["lens_B1_1"] + point["lens_B2_1"] < 2.4
        for name in names:
            assert len({point[name] for point in bank}) > 1

    rows = np.asarray([[point[name] for name in names] for point in focused])
    assert np.all(rows >= bounds[0])
    assert np.all(rows <= bounds[1])
    offsets = rows - center
    radius2 = np.einsum("ni,ij,nj->n", offsets, precision, offsets)
    inner_limit, outer_limit = focused_limits(dimension=len(names))
    assert np.count_nonzero(radius2 <= inner_limit) == 13
    assert np.count_nonzero((radius2 > inner_limit) & (radius2 <= outer_limit)) == 12
    assert np.all(radius2 <= outer_limit)

    focused_rows = {tuple(point[name] for name in names) for point in focused}
    broad_rows = {tuple(point[name] for name in names) for point in broad}
    assert focused_rows.isdisjoint(broad_rows)
    assert any(
        point[name] < bounds[0][column] or point[name] > bounds[1][column]
        for point in broad for column, name in enumerate(names)
    )

    changed_precision = precision.copy()
    changed_precision[1, 2] = changed_precision[2, 1] = -10.0
    changed_focused, changed_broad = draw_joint_points(
        info=info, names=names, center=center, covariance=np.linalg.inv(changed_precision),
        bounds=bounds, seed=37,
    )
    assert changed_broad == broad
    assert changed_focused != focused


@pytest.mark.parametrize("change", [
    "missing_b2", "duplicate_name", "unknown_name", "short_center",
    "nonfinite_center", "short_covariance", "nonfinite_covariance",
    "nonsymmetric_covariance", "singular_covariance", "short_bounds",
    "nonfinite_bounds", "reversed_bounds",
])
def test_joint_draw_rejects_incomplete_or_invalid_fisher(change):
    """Refuse malformed joint inputs before any sample can be accepted."""
    info, names, center, precision, bounds = _joint_input()
    covariance = np.linalg.inv(precision)
    if change == "missing_b2":
        names = names[:2]
        center = center[:2]
        covariance = covariance[:2, :2]
        bounds = (bounds[0][:2], bounds[1][:2])
    elif change == "duplicate_name":
        names[2] = names[1]
    elif change == "unknown_name":
        names[2] = "unlisted_B2_1"
    elif change == "short_center":
        center = center[:2]
    elif change == "nonfinite_center":
        center[2] = np.nan
    elif change == "short_covariance":
        covariance = covariance[:2, :2]
    elif change == "nonfinite_covariance":
        covariance[1, 2] = np.inf
    elif change == "nonsymmetric_covariance":
        covariance[1, 2] = 0.0
    elif change == "singular_covariance":
        covariance[2] = covariance[1]
        covariance[:, 2] = covariance[:, 1]
        covariance[2, 2] = -1.0
    elif change == "short_bounds":
        bounds = (bounds[0][:2], bounds[1])
    elif change == "nonfinite_bounds":
        bounds[0][2] = np.nan
    elif change == "reversed_bounds":
        bounds[0][2] = bounds[1][2]
    with pytest.raises(ValueError):
        draw_joint_points(
            info=info, names=names, center=center, covariance=covariance,
            bounds=bounds, seed=37,
        )
