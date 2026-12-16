"""Check full-precision survey block distances with small masked vectors.

Run with ``python -m pytest shared_test_units/tests/test_survey_block_scores.py``.
"""

import json

import numpy as np
import pytest

from shared_test_units.survey_block_scores import breakdown
from shared_test_units.survey_blocks import (
    CLUSTER_BLOCKS,
    block_layout,
    projection_responses,
)


def _inputs():
    """Build two blocks with a gap and a negative signed cross term.

    Returns:
      rows, precision, totals for two matched points. The second setting is
      a cached reference without layout; the target is a cached finer row.
    """
    layout = {"ss": (0, 2, 1), "gg": (3, 5, 2)}
    precision = np.eye(5)
    precision[0, 3] = -0.25
    precision[3, 0] = -0.25
    zero = np.zeros(5)
    first = np.array([2.0, 0.0, 0.0, 1.0, 0.0])
    second = np.array([1.0, 0.0, 0.0, -1.0, 0.0])
    rows = {
        "ordinary": [
            {"vector": first, "block_layout": layout},
            {"vector": second, "block_layout": layout},
        ],
        "reference": [{"vector": zero}, {"vector": zero}],
        "finer": [{"vector": zero}, {"vector": zero}],
    }
    totals = {
        "ordinary": [4.0, 2.5],
        "reference": [0.0, 0.0],
    }
    return rows, precision, totals


def test_signed_cross_reconstructs_full_masked_distance():
    """A negative cross term retains its sign and cached rows need no layout."""
    rows, precision, totals = _inputs()
    report = breakdown(
        rows=rows,
        target="finer",
        precision=precision,
        totals=totals,
        focused_count=1,
    )
    assert report["group_sizes"] == {"focused": 1, "broad": 1}
    assert report["layout"]["ss"] == {
        "start": 0,
        "stop": 2,
        "retained_count": 1,
    }
    assert [point["group"] for point in report["points"]] == ["focused", "broad"]
    first = report["points"][0]["settings"]["ordinary"]
    assert first["diagonal"] == {"ss": 4.0, "gg": 1.0}
    assert first["cross"] == {"ss:gg": -1.0}
    assert first["total"] == 4.0
    second = report["points"][1]["settings"]["ordinary"]
    assert second["cross"] == {"ss:gg": 0.5}
    assert second["total"] == 2.5
    assert report["points"][0]["settings"]["reference"]["total"] == 0.0
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("change, message", [
    ("missing_layout", "No fresh row"),
    ("different_layout", "differs"),
    ("missing_point_layout", "no fresh block layout"),
    ("none_layout", "nonempty mapping"),
    ("overlap", "overlaps"),
    ("bad_count", "retained count"),
    ("outside", "outside active blocks"),
    ("wrong_total", "must agree"),
    ("short_vector", "vector shape"),
    ("nonfinite_precision", "square and finite"),
    ("missing_setting_total", "Totals must name"),
])
def test_refuses_inconsistent_inputs(change, message):
    """Malformed geometry and changed score identities fail before reporting."""
    rows, precision, totals = _inputs()
    if change == "missing_layout":
        for row in rows["ordinary"]:
            del row["block_layout"]
    elif change == "different_layout":
        rows["ordinary"][1]["block_layout"] = {"ss": (0, 1, 1), "gg": (3, 5, 2)}
    elif change == "missing_point_layout":
        del rows["ordinary"][1]["block_layout"]
    elif change == "none_layout":
        rows["ordinary"][1]["block_layout"] = None
    elif change == "overlap":
        layout = {"ss": (0, 4, 1), "gg": (3, 5, 2)}
        for row in rows["ordinary"]:
            row["block_layout"] = layout
    elif change == "bad_count":
        layout = {"ss": (0, 2, 3), "gg": (3, 5, 2)}
        for row in rows["ordinary"]:
            row["block_layout"] = layout
    elif change == "outside":
        rows["ordinary"][0]["vector"][2] = 1.0
    elif change == "wrong_total":
        totals["ordinary"][0] = 2.0
    elif change == "short_vector":
        rows["ordinary"][0]["vector"] = np.ones(4)
    elif change == "nonfinite_precision":
        precision[0, 0] = np.nan
    elif change == "missing_setting_total":
        del totals["reference"]
    with pytest.raises(ValueError, match=message):
        breakdown(
            rows=rows,
            target="finer",
            precision=precision,
            totals=totals,
            focused_count=1,
        )


def test_refuses_asymmetric_cross_identity():
    """The signed 2 d_b P_bc d_c expression must reproduce the direct score."""
    rows, precision, totals = _inputs()
    precision[3, 0] = 0.0
    with pytest.raises(ValueError, match="asymmetric"):
        breakdown(
            rows=rows,
            target="finer",
            precision=precision,
            totals=totals,
            focused_count=1,
        )


def _cluster_projection_inputs(active):
    """Build seven native slices with one retained row per active block."""
    starts = np.arange(0, 14, 2)
    mask = np.zeros(14, dtype=int)
    for index, name in enumerate(CLUSTER_BLOCKS):
        if name in active:
            mask[starts[index]] = 1

    def read_sizes():
        return np.full(7, 2, dtype=int)

    def read_starts():
        return starts

    layout = block_layout(
        names=CLUSTER_BLOCKS,
        active=active,
        read_sizes=read_sizes,
        read_starts=read_starts,
        mask=mask,
    )
    vectors = {"ordinary": np.zeros(14)}
    for name in active:
        index = CLUSTER_BLOCKS.index(name)
        key = f"grid:integration_accuracy_{name.lower()}"
        for multiplier in (2, 4, 8):
            trial = np.zeros(14)
            if multiplier != 4:
                trial[starts[index]] = multiplier
            vectors[f"{key}={multiplier}"] = trial
        if name in ("gg", "gs", "cc", "cg"):
            vectors[f"{name}:non-Limber; matched"] = np.zeros(14)
            limber = np.zeros(14)
            limber[starts[index]] = 1
            vectors[f"{name}:Limber; matched"] = limber
    if "gg" in active:
        vectors["gg:FKEM; matched"] = np.zeros(14)
        svd = np.zeros(14)
        svd[starts[CLUSTER_BLOCKS.index("gg")]] = 1
        vectors["gg:SVD; matched"] = svd
    return vectors, layout, mask


@pytest.mark.parametrize("active", [
    ("gg", "cg", "N", "cc", "cs"),
    CLUSTER_BLOCKS,
])
def test_projected_controls_cover_active_cluster_blocks(active):
    """Every local factor and supported engine pair stays in its native slice."""
    vectors, layout, mask = _cluster_projection_inputs(active)
    counts = projection_responses(vectors=vectors, layout=layout, mask=mask)
    for name in active:
        key = f"grid:integration_accuracy_{name.lower()}"
        assert counts[f"{key}=2"] == 1
        assert counts[f"{key}=4"] == 0
        assert counts[f"{key}=8"] == 1
    for name in ("gg", "cg", "cc"):
        assert counts[f"{name}:Limber; matched"] == 1
    assert counts["gg:SVD; matched"] == 1


@pytest.mark.parametrize("label", [
    "grid:integration_accuracy_n=2",
    "gg:SVD; matched",
])
def test_projected_controls_reject_cross_block_changes(label):
    """A local trial or an engine pair cannot alter a second active block."""
    vectors, layout, mask = _cluster_projection_inputs(CLUSTER_BLOCKS)
    vectors[label] = vectors[label].copy()
    vectors[label][0] = 1
    with pytest.raises(AssertionError, match="changed an earlier block"):
        projection_responses(vectors=vectors, layout=layout, mask=mask)


def test_projected_controls_reject_removed_rows():
    """A changed masked row cannot be hidden by an active block's raw slice."""
    vectors, layout, mask = _cluster_projection_inputs(CLUSTER_BLOCKS)
    vectors["grid:integration_accuracy_ss=2"][1] = 1
    with pytest.raises(AssertionError, match="invalid masked prediction"):
        projection_responses(vectors=vectors, layout=layout, mask=mask)


def test_roundoff_across_different_probe_units():
    """A tiny normalized asymmetry near a zero cross term must not fail."""
    rows, precision, totals = _inputs()
    precision[0, 0] = 1.e10
    precision[3, 3] = 1.e10
    precision[0, 3] = 2.e-5
    precision[3, 0] = 1.e-5
    for i, row in enumerate(rows["ordinary"]):
        delta = row["vector"] - rows["finer"][i]["vector"]
        totals["ordinary"][i] = float(delta @ precision @ delta)
    report = breakdown(
        rows=rows,
        target="finer",
        precision=precision,
        totals=totals,
        focused_count=1,
    )
    terms = report["points"][0]["settings"]["ordinary"]
    assert terms["cross"]["ss:gg"] == pytest.approx(2.0 * (2.e-5 + 1.e-5))


@pytest.mark.parametrize("pair", ["cc:Limber", "gg:SVD", "cg:non-Limber"])
def test_missing_engine_trial_is_not_a_pass(pair):
    """Every supported engine pair must be present at a shared resolution."""
    vectors, layout, mask = _cluster_projection_inputs(CLUSTER_BLOCKS)
    del vectors[pair + "; matched"]
    with pytest.raises(ValueError, match="Expected one|missing matched"):
        projection_responses(vectors=vectors, layout=layout, mask=mask)
