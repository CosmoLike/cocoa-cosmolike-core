"""Tests for shared_test_units/survey_table.py, the paired broad-point table.

What the tested code does in the pipeline
-----------------------------------------
After the accuracy run selects an MCMC setting and a postprocessing
setting, the table step re-evaluates the 25 broad points under both
settings on the same machine and builds the committed comparison table:
per-point Delta chi^2 against the saved finer reference, paired
CosmoLike and CAMB seconds, summary gains and a Markdown rendering. The
recomputed scores must reconcile with the scores the selection saved —
if they differ, the predictions changed since the selection and the
table would describe a different code.

Why these tests exist, and how they work
----------------------------------------
The table is a committed record read by people, so three silent
failures matter: a recomputed prediction inheriting a saved score it no
longer matches, double model evaluations when the two settings are the
same (hours wasted), and MPI packets reassembled out of order. The
tests inject toy evaluate functions whose vectors and times are
deterministic, so the Delta chi^2 arithmetic against the saved finer
vectors (here zeros) is checkable by hand; no model runs.

Each test's docstring names the rule it pins; a failure points at the
matching helper in survey_table.py.
"""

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
    """Build a saved accuracy result with two chosen settings.

    The saved record holds 25 focused and 25 broad points, the selected
    and postprocessing setting names with their scores (1.0 and 0.25 at
    every point), and a zero finer reference vector. With the identity
    precision the toy evaluators use, a prediction of amplitude a gives
    Delta chi^2 = a^2 against that reference, so the expected scores are
    exact.

    Returns:
      (saved record, settings by role, recorded broad scores by role).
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
    """Check the paired evaluation, the summaries and the Markdown table.

    Both settings must evaluate exactly the broad points, with the same
    focused warm-up point and in table mode; the recomputed Delta chi^2
    must reproduce the saved scores (1.0 and 0.25, from amplitudes 1 and
    0.5 against the zero reference). The summaries must report the
    median broad gain (0.75), every improved point, the focused maximum
    and the mean total seconds, and the Markdown rendering must name the
    case and both timed codes.
    """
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
    """Check that a score mismatch at any row blocks the table.

    The recorded selected score of broad row 7 is changed to 0.9 while
    the toy evaluator still predicts the score 1.0. The pair evaluation
    must raise, naming the row: publishing the table anyway would pair
    today's timings with scores computed by a different code state.
    """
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
    """Check that identical settings are evaluated once, not twice.

    When the selected setting is also the postprocessing setting, their
    predictions are the same by construction, so the pair evaluation
    must run one model pass and reuse the rows for both roles. A second
    pass would double the cost of the table step for nothing.
    """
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
    """Check the LCDM overhead summary of a w0wa-adopted setting.

    The overhead question is: how much slower would the LCDM example run
    if it adopted the w0wa selection? The summary must therefore form
    per-point ratios between the paired LCDM rows (CosmoLike 2x, CAMB
    3x in this fixture) and report their medians, keeping the baseline
    rows for the record — never a cost read off the w0wa points, whose
    workload differs.
    """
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
    """Check the reassembly of per-rank table packets.

    Two packets hold the even and odd broad rows; the assembly must
    return them in original index order under the caller's alias, and
    must raise on a duplicated row index instead of overwriting the row
    it already has. The committed table depends on row i meaning point i.
    """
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
