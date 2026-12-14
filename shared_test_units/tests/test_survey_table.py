"""Check paired survey table arithmetic and score reconciliation without models."""

from pathlib import Path

import numpy as np
import pytest

from shared_test_units.survey_accuracy import Case, COUNT
from shared_test_units.survey_table import (
    _assemble_pair,
    _evaluate_pair,
    _markdown,
    _overhead_summary,
    _summaries,
)


def _fixture():
    """Build two chosen settings with known full-covariance distances.

    Returns:
      (saved, settings, recorded), with 25 focused and 25 broad rows.
    """
    selected = {"native": {"level": 1}, "camb": {"AccuracyBoost": 1}}
    post = {"native": {"level": 2}, "camb": {"AccuracyBoost": 2}}
    points = {
        "focused": [{"row": -1 - i} for i in range(COUNT)],
        "broad": [{"row": i} for i in range(COUNT)],
    }
    scores = {
        "ordinary": [1.0] * (2 * COUNT),
        "post": [0.25] * (2 * COUNT),
    }
    saved = {
        "label": "6x2pt",
        "points": points,
        "result": {
            "survey": "survey-id",
            "inputs": "score-id",
            "selected": "ordinary",
            "postprocessing": "post",
            "scores": scores,
        },
        "finer": np.zeros((2 * COUNT, 2)),
    }
    settings = {"selected": selected, "postprocessing": post}
    recorded = {"selected": scores["ordinary"][COUNT:],
                "postprocessing": scores["post"][COUNT:]}
    return saved, settings, recorded


def test_paired_rows_use_separate_warmup_and_saved_finer_vectors():
    """The two settings evaluate each broad row and recover saved Δχ²."""
    saved, settings, recorded = _fixture()
    calls = []

    def evaluate_fn(project, case, info, setting, points, warmup, mode):
        """Return deterministic vectors and two component times for one level."""
        calls.append((setting["native"]["level"], points, warmup, mode))
        amplitude = 1.0 if setting["native"]["level"] == 1 else 0.5
        rows = []
        for point in points:
            rows.append({
                "vector": np.array([amplitude, 0.0]),
                "time": [0.1 * setting["native"]["level"], 0.2],
            })
        return rows, "survey-id", np.eye(2)

    rows = _evaluate_pair(
        comm=None,
        project=Path("survey"),
        case=Case(example=1, probe="combo_6x2pt", reference="."),
        info={},
        saved=saved,
        settings=settings,
        recorded=recorded,
        offset=0,
        evaluate_fn=evaluate_fn,
    )
    assert len(calls) == 2
    for _, points, warmup, mode in calls:
        assert points == saved["points"]["broad"]
        assert warmup == saved["points"]["focused"][0]
        assert mode == "table"
    assert [row["delta_chi2"] for row in rows["selected"]] == [1.0] * COUNT
    assert [row["delta_chi2"] for row in rows["postprocessing"]] == [0.25] * COUNT
    summary = _summaries(saved=saved, broad=rows)
    assert summary["paired"]["broad_median_gain_delta_chi2"] == 0.75
    assert summary["paired"]["broad_points_improved"] == COUNT
    assert summary["selected"]["focused_max_delta_chi2"] == 1.0
    assert summary["postprocessing"]["mean_total_seconds"] == pytest.approx(0.4)
    text = _markdown({
        "cases": {"6x2pt": {"summary": summary}},
        "lcdm_overhead": {},
    })
    assert "6x2pt" in text
    assert "CosmoLike" in text and "CAMB" in text


def test_recomputed_score_mismatch_blocks_table():
    """A changed prediction cannot silently inherit the prior score."""
    saved, settings, recorded = _fixture()
    recorded["selected"][7] = 0.9

    def evaluate_fn(project, case, info, setting, points, warmup, mode):
        """Supply a complete but inconsistent selected prediction."""
        amplitude = 1.0 if setting["native"]["level"] == 1 else 0.5
        rows = []
        for point in points:
            rows.append({"vector": np.array([amplitude, 0.0]), "time": [0.1, 0.2]})
        return rows, "survey-id", np.eye(2)

    with pytest.raises(ValueError, match="selected broad row 7"):
        _evaluate_pair(
            comm=None,
            project=Path("survey"),
            case=Case(example=1, probe="combo_6x2pt", reference="."),
            info={},
            saved=saved,
            settings=settings,
            recorded=recorded,
            offset=0,
            evaluate_fn=evaluate_fn,
        )


def test_equal_settings_share_one_model_evaluation():
    """A selected setting that is already the post setting costs one model."""
    saved, settings, recorded = _fixture()
    settings["postprocessing"] = settings["selected"]
    recorded["postprocessing"] = recorded["selected"]
    calls = []

    def evaluate_fn(project, case, info, setting, points, warmup, mode):
        """Count complete model evaluations while returning a valid vector."""
        calls.append(setting)
        rows = []
        for point in points:
            rows.append({"vector": np.array([1.0, 0.0]), "time": [0.1, 0.2]})
        return rows, "survey-id", np.eye(2)

    rows = _evaluate_pair(
        comm=None,
        project=Path("survey"),
        case=Case(example=1, probe="combo_6x2pt", reference="."),
        info={},
        saved=saved,
        settings=settings,
        recorded=recorded,
        offset=0,
        evaluate_fn=evaluate_fn,
    )
    assert len(calls) == 1
    assert rows["selected"] == rows["postprocessing"]


def test_lcdm_overhead_uses_its_own_paired_rows():
    """The overhead ratio is a per-point LCDM ratio, not a w0wa-point cost."""
    baseline = []
    adopted = []
    for index in range(COUNT):
        baseline.append({
            "index": index,
            "delta_chi2": 0.1,
            "cosmolike_seconds": 1.0 + index,
            "camb_seconds": 2.0 + index,
            "total_seconds": 3.0 + 2 * index,
        })
        adopted.append({
            "index": index,
            "delta_chi2": 0.05,
            "cosmolike_seconds": 2.0 * (1.0 + index),
            "camb_seconds": 3.0 * (2.0 + index),
            "total_seconds": 2.0 * (1.0 + index) + 3.0 * (2.0 + index),
        })
    summary = _overhead_summary(
        label="w0wa_6x2pt",
        lcdm_label="6x2pt",
        baseline_setting="ordinary",
        adopted_setting="higher_multipoles",
        rows={"baseline": baseline, "adopted": adopted},
    )
    assert summary["lcdm_label"] == "6x2pt"
    assert summary["median_paired_ratio"][:2] == [2.0, 3.0]
    assert summary["baseline_broad_rows"][12]["index"] == 12


def test_mpi_packets_restore_original_order():
    """Per-rank packets cannot duplicate or reorder the report's broad points."""
    saved, settings, recorded = _fixture()
    first = []
    second = []
    for index in range(COUNT):
        row = {
            "index": index,
            "delta_chi2": 1.0,
            "cosmolike_seconds": 0.1,
            "camb_seconds": 0.2,
            "total_seconds": 0.3,
        }
        if index % 2:
            second.append(row)
        else:
            first.append(row)
    packets = [
        ([row["index"] for row in first], {"key": first}, "survey-id", np.eye(2)),
        ([row["index"] for row in second], {"key": second}, "survey-id", np.eye(2)),
    ]
    output = _assemble_pair(
        packets=packets,
        saved=saved,
        aliases={"selected": "key"},
        recorded={"selected": recorded["selected"]},
    )
    assert [row["index"] for row in output["selected"]] == list(range(COUNT))
    packets[1][1]["key"][0]["index"] = 0
    with pytest.raises(ValueError, match="duplicate row"):
        _assemble_pair(
            packets=packets,
            saved=saved,
            aliases={"selected": "key"},
            recorded={"selected": recorded["selected"]},
        )
