"""Regression checks for the additional shear and CMB-lensing references."""

import json

import numpy as np
import pytest

from shared_test_units.survey_projections import variants
from shared_test_units.survey_blocks import projection_responses
from shared_test_units.survey_refinement import choose_grids, grid_scores
from shared_test_units.tests.test_survey_projections import FakeInterface, FakeLike


KEY = "integration_accuracy_ss"
KS_KEY = "integration_accuracy_ks"


def test_only_shear_gets_the_extra_reference_pair():
    """Keep ordinary trials and the shear-only option separate from joint trials."""
    cases = (
        (("ss", "gg", "ks"), False, (2, 4, 8), (2, 4, 8)),
        (("ss", "gg"), True, (2, 4, 8, 16, 32), ()),
        (("ss", "gg", "ks"), True, (2, 4, 8, 16, 32, 64, 128, 256),
         (2, 4, 8, 16, 32)),
    )
    for active, extended, ss_levels, ks_levels in cases:
        like = FakeLike()
        ci = FakeInterface(like)
        start = ci.read_vector().copy()
        trials = variants(
            like=like, ci=ci, read_vector=ci.read_vector, active=active,
            extend_shear_quadrature=extended,
        )
        for control, expected in ((KEY, ss_levels), (KS_KEY, ks_levels)):
            actual = {
                int(label.rsplit("=", 1)[1])
                for label in trials if label.startswith(f"grid:{control}=")
            }
            assert actual == set(expected)
        for level in (16, 32, 64, 128, 256):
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


def test_joint_grid_distances_require_all_reference_levels():
    """Score the joint endpoint pairs and reject an incomplete probe ladder."""
    vectors = {"ordinary": np.zeros(1)}
    for control, levels in (
        (KEY, (2, 4, 8, 16, 32, 64, 128, 256)),
        (KS_KEY, (2, 4, 8, 16, 32)),
    ):
        for level in levels:
            vectors[f"grid:{control}={level}"] = np.array([level])
    scores = grid_scores(vectors=vectors, precision=np.eye(1))
    assert scores[KEY]["x128_to_x256"] == 128**2
    assert scores[KEY]["ordinary_to_x128"] == 128**2
    assert scores[KEY]["x2_to_x256"] == 254**2
    assert scores[KS_KEY]["x16_to_x32"] == 16**2
    assert scores[KS_KEY]["ordinary_to_x32"] == 32**2

    for missing in (f"grid:{KEY}=256", f"grid:{KS_KEY}=16"):
        incomplete = dict(vectors)
        del incomplete[missing]
        with pytest.raises(ValueError):
            grid_scores(vectors=incomplete, precision=np.eye(1))


def _joint_rows():
    """Build 25 focused and 25 broad zero-distance joint probe rows."""
    vectors = {"ordinary": np.zeros(1)}
    for control, levels in (
        (KEY, (2, 4, 8, 16, 32, 64, 128, 256)),
        (KS_KEY, (2, 4, 8, 16, 32)),
    ):
        for level in levels:
            vectors[f"grid:{control}={level}"] = np.zeros(1)
    return [grid_scores(vectors=vectors, precision=np.eye(1)) for _ in range(50)]


def test_joint_reference_pairs_follow_broad_instability():
    """Use one stable pair per probe across all rows; report broad misses."""
    rows = _joint_rows()
    first = choose_grids(rows=rows)
    assert first["reference_pairs"][KEY] == ["x4", "x8"]
    assert first["reference_pairs"][KS_KEY] == ["x4", "x8"]

    rows[34][KEY]["x4_to_x8"] = 0.3
    second = choose_grids(rows=rows)
    assert second["reference_pairs"][KEY] == ["x16", "x32"]
    assert second["reference_pairs"][KS_KEY] == ["x4", "x8"]

    rows[34][KEY]["x16_to_x32"] = 0.3
    rows[34][KEY]["ordinary_to_x128"] = 0.3
    rows[35][KS_KEY]["x4_to_x8"] = 0.3
    rows[35][KS_KEY]["ordinary_to_x32"] = 0.3
    choice = choose_grids(rows=rows)
    assert choice["reference_pairs"][KEY] == ["x128", "x256"]
    assert choice["reference_pairs"][KS_KEY] == ["x16", "x32"]
    assert choice["selected"][KEY] == 1
    assert choice["selected"][KS_KEY] == 1
    assert choice["broad_failures"][KEY] == [34]
    assert choice["broad_failures"][KS_KEY] == [35]
    assert choice["scores"][KEY]["x16_to_x32"][34] == 0.3


def test_each_joint_refinement_stays_in_its_own_block():
    """A high-order shear trial must leave every other observable unchanged."""
    layout = {"ss": (0, 1, 1), "ks": (1, 2, 1)}
    mask = np.ones(2, dtype=int)
    vectors = {"ordinary": np.zeros(2)}
    for n in (2, 4, 8, 16, 32, 64, 128, 256):
        vectors[f"grid:{KEY}={n}"] = np.array([float(n), 0.0])
        if n <= 32:
            vectors[f"grid:{KS_KEY}={n}"] = np.array([0.0, float(n)])
    counts = projection_responses(vectors=vectors, layout=layout, mask=mask)
    assert len(counts) == 13
    assert all(count == 1 for count in counts.values())
    vectors[f"grid:{KEY}=256"][1] = 0.5
    with pytest.raises(AssertionError, match="changed a later block"):
        projection_responses(vectors=vectors, layout=layout, mask=mask)


def test_joint_grid_rejects_changed_or_nonfinite_rows():
    """A common pair must not hide a malformed intermediate measurement."""
    rows = _joint_rows()
    rows[25][KEY]["values"]["x64"] = 65.0
    with pytest.raises(ValueError, match="values change at point 25"):
        choose_grids(rows=rows)
    rows[25][KEY]["values"]["x64"] = 64.0
    rows[27][KEY]["x64_to_x128"] = np.nan
    with pytest.raises(ValueError, match="x64_to_x128 at point 27"):
        choose_grids(rows=rows)


def test_joint_selection_checks_both_reference_endpoints():
    """Require ordinary and doubled settings to pass near and far references."""
    rows = _joint_rows()
    rows[34][KEY]["x4_to_x8"] = 0.3
    rows[34][KEY]["x16_to_x32"] = 0.3
    rows[35][KS_KEY]["x4_to_x8"] = 0.3

    rows[2][KEY]["ordinary_to_x128"] = 0.2
    rows[3][KS_KEY]["ordinary_to_x32"] = 0.2
    choice = choose_grids(rows=rows)
    assert choice["selected"][KEY] == 2
    assert choice["selected"][KS_KEY] == 2

    rows[4][KEY]["x2_to_x256"] = 0.2
    rows[5][KS_KEY]["x2_to_x16"] = 0.2
    refused = choose_grids(rows=rows)
    assert refused["unresolved"][KEY] == {
        "reason": "x2_fails_focused", "points": [4],
    }
    assert refused["unresolved"][KS_KEY] == {
        "reason": "x2_fails_focused", "points": [5],
    }


def test_joint_unstable_final_pairs_are_refused():
    """Reject unstable finest pairs even when ordinary vectors agree."""
    rows = _joint_rows()
    rows[34][KEY]["x4_to_x8"] = 0.3
    rows[34][KEY]["x16_to_x32"] = 0.3
    rows[35][KS_KEY]["x4_to_x8"] = 0.3
    rows[42][KEY]["x128_to_x256"] = 0.2
    rows[43][KS_KEY]["x16_to_x32"] = 0.2
    choice = choose_grids(rows=rows)
    assert choice["selected"][KEY] is None
    assert choice["selected"][KS_KEY] is None
    assert choice["unresolved"][KEY] == {
        "reason": "x128_to_x256_unstable", "points": [42],
    }
    assert choice["unresolved"][KS_KEY] == {
        "reason": "x16_to_x32_unstable", "points": [43],
    }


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
