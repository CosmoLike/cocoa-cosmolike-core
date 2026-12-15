"""Regression checks for the optional second pair of shear references."""

import json

import numpy as np
import pytest

from shared_test_units.survey_projections import variants
from shared_test_units.survey_refinement import choose_grids, grid_scores
from shared_test_units.tests.test_survey_projections import FakeInterface, FakeLike


KEY = "integration_accuracy_ss"


def test_only_shear_gets_the_extra_reference_pair():
    """Exercise the native setter path, including exact restoration."""
    like = FakeLike()
    ci = FakeInterface(like)
    start = ci.read_vector().copy()
    for extended in (False, True):
        trials = variants(
            like=like, ci=ci, read_vector=ci.read_vector, active=("ss", "gg"),
            extend_shear_quadrature=extended,
        )
        for level in (16, 32):
            assert (f"grid:{KEY}={level}" in trials) == extended
            assert f"grid:integration_accuracy_gg={level}" not in trials
            assert f"grid:fastpt_refinement={level}" not in trials
        np.testing.assert_array_equal(ci.read_vector(), start)


def test_extended_grid_distances():
    """Use different values on every row so swapped references are visible."""
    vectors = {"ordinary": np.zeros(1)}
    for level in (2, 4, 8, 16, 32):
        vectors[f"grid:{KEY}={level}"] = np.array([level])
    row = grid_scores(vectors=vectors, precision=np.eye(1))[KEY]
    assert row["x16_to_x32"] == 16**2
    assert row["ordinary_to_x16"] == 16**2
    assert row["x2_to_x32"] == 30**2
    del vectors[f"grid:{KEY}=16"]
    with pytest.raises(ValueError):
        grid_scores(vectors=vectors, precision=np.eye(1))


def test_reference_pair_is_common_to_the_whole_bank(tmp_path):
    """A bad broad row triggers a stronger comparison at all 50 points."""
    vectors = {"ordinary": np.zeros(1)}
    for level in (2, 4, 8, 16, 32):
        vectors[f"grid:{KEY}={level}"] = np.zeros(1)
    rows = [grid_scores(vectors=vectors, precision=np.eye(1)) for _ in range(50)]
    first = choose_grids(rows=rows)
    assert first["reference_pairs"][KEY] == ["x4", "x8"]

    rows[34][KEY]["x4_to_x8"] = 0.35875
    rows[34][KEY]["ordinary_to_x32"] = 9.0
    choice = choose_grids(rows=rows)
    assert choice["reference_pairs"][KEY] == ["x16", "x32"]
    assert choice["selected"][KEY] == 1
    assert choice["broad_failures"][KEY] == [34]
    assert choice["scores"][KEY]["x4_to_x8"][34] == 0.35875

    rows[2][KEY]["ordinary_to_x16"] = 0.2
    assert choose_grids(rows=rows)["selected"][KEY] == 2
    rows[3][KEY]["x2_to_x32"] = 0.2
    assert choose_grids(rows=rows)["unresolved"][KEY]["points"] == [3]
    rows[42][KEY]["x16_to_x32"] = 0.2
    refused = choose_grids(rows=rows)
    assert refused["selected"][KEY] is None
    assert refused["unresolved"][KEY]["reason"] == "x16_to_x32_unstable"
    assert refused["unresolved"][KEY]["points"] == [42]

    from shared_test_units.survey_accuracy import report_projection

    records = [{"grid_scores": row, "distances": {"example": 0.1}} for row in rows]
    with pytest.raises(ValueError, match="cannot certify"):
        report_projection(rows=records, folder=tmp_path, identity="example")
    saved = json.loads((tmp_path / "grid_selection.json").read_text())
    assert saved == refused
    checks = json.loads((tmp_path / "projection_checks.json").read_text())
    assert checks["scores"]["example"] == [0.1] * 50
