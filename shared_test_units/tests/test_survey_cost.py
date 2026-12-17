"""Tests for shared_test_units/survey_cost.py, the cost diagnostic step.

What the tested code does in the pipeline
-----------------------------------------
The cost step asks, at one fixed broad point: which control still
matters above the postprocessing setting, and what does raising it
cost? build_trials turns a saved accuracy ladder into the trial list:
the ordinary and postprocessing settings, the postprocessing setting
with one control raised alone per active data vector block, the same
with every control raised (all_raised), and the reference and finer
targets. _record scores each trial's prediction against both targets
with Delta chi^2 = delta_d^T C^-1 delta_d and stores the paired
timings. These costs are descriptive diagnostics: the record carries
costs_select = False, because rule 1's committed candidate times, not
this step, decide selections.

Why these tests exist, and how they work
----------------------------------------
Two silent mistakes would mislead the diagnostic. Raising a control of
a block the probe never computes (or missing one it does) would show
expensive trials that teach nothing, so the one-key trials must cover
exactly the active blocks, each differing from the base in exactly its
own key. And trials that coincide (ordinary equal to the base, or
all_raised equal to the reference) must collapse into one model case,
or the step would pay twice for the same evaluation. The scoring test
pins the Delta chi^2 algebra on two-entry vectors against both targets
with one shared precision, and that a changed survey identity blocks
the record. No model runs.

A failure points at build_trials or _record in survey_cost.py.
"""

from copy import deepcopy

import numpy as np
import pytest

from shared_test_units.survey_accuracy import Case
from shared_test_units.survey_cost import _record, build_trials


def _saved():
    """Build a compact saved ladder covering every per-block control.

    The base setting holds one integration control per data vector
    block (galaxy, CMB-cross and cluster blocks) plus the global boost
    and one CAMB control; the reference raises all of them to 2, and the
    ordinary setting differs from the base only in the global boost.
    This is the smallest record on which trial construction can show
    both coverage and de-duplication.
    """
    base = {
        "native": {
            "integration_accuracy_ss": 1.0,
            "integration_accuracy_gs": 1.0,
            "integration_accuracy_gg": 1.0,
            "integration_accuracy_gk": 1.0,
            "integration_accuracy_ks": 1.0,
            "integration_accuracy_kk": 1.0,
            "integration_accuracy_cg": 1.0,
            "integration_accuracy_n": 1.0,
            "integration_accuracy_cc": 1.0,
            "integration_accuracy_cs": 1.0,
            "accuracyboost": 1.0,
        },
        "camb": {"AccuracyBoost": 1.05},
    }
    reference = deepcopy(base)
    for key in reference["native"]:
        reference["native"][key] = 2.0
    reference["camb"]["AccuracyBoost"] = 2.0
    ordinary = deepcopy(base)
    ordinary["native"]["accuracyboost"] = 0.5
    return {
        "settings": {
            "ordinary": ordinary,
            "post": deepcopy(base),
            "reference": reference,
            "finer": deepcopy(reference),
        },
        "postprocessing": "post",
    }


@pytest.mark.parametrize(
    "probe,expected,excluded",
    [
        ("combo_6x2pt", {"gk", "ks", "kk"}, {"cg", "n", "cc", "cs"}),
        ("combo_6x2pt_N", {"cg", "n", "cc", "cs"}, {"gk", "ks", "kk"}),
    ],
)
def test_one_key_trials_cover_active_probe_controls(probe, expected, excluded):
    """Check that one-key trials exist exactly for the active blocks.

    For each active block of the probe there must be a trial that
    differs from the postprocessing base in that block's integration
    control and nothing else; for each inactive block there must be no
    trial, and even all_raised must leave its control at the base value.
    The two 6x2pt variants swap which blocks are active, so a coverage
    rule keyed to the wrong probe fails one of them. The CAMB control
    gets its own trial, and the ordinary setting stays a distinct case.
    """
    saved = _saved()
    case = Case(example=1, probe=probe, reference=".")
    trials = build_trials(saved=saved, case=case)
    base = trials["postprocessing"]
    for block in expected:
        name = f"postprocessing + native.integration_accuracy_{block}"
        assert name in trials
        changed = trials[name]
        differences = []
        for key, value in changed["native"].items():
            if value != base["native"][key]:
                differences.append(key)
        assert differences == [f"integration_accuracy_{block}"]
    for block in excluded:
        name = f"postprocessing + native.integration_accuracy_{block}"
        assert name not in trials
        key = f"integration_accuracy_{block}"
        assert trials["all_raised"]["native"][key] == base["native"][key]
    assert "postprocessing + camb.AccuracyBoost" in trials
    assert trials["ordinary"] != base


def test_identical_baseline_and_reference_are_not_double_counted():
    """Check that coinciding settings collapse into one model case.

    When the ordinary setting equals the postprocessing base, the
    ordinary trial disappears; when raising every remaining control
    reproduces the reference, the all_raised trial disappears. Each
    duplicate kept would cost one full model evaluation to measure a
    difference known to be zero.
    """
    saved = _saved()
    saved["settings"]["ordinary"] = deepcopy(saved["settings"]["post"])
    case = Case(example=1, probe="cosmic_shear", reference=".")
    trials = build_trials(saved=saved, case=case)
    assert "ordinary" not in trials
    assert "all_raised" in trials
    for group in ("native", "camb"):
        for key in saved["settings"]["post"][group]:
            if (key.startswith("integration_accuracy_")
                    and key != "integration_accuracy_ss"):
                saved["settings"]["post"][group][key] = 2.0
    saved["settings"]["post"]["native"]["accuracyboost"] = 2.0
    saved["settings"]["post"]["camb"]["AccuracyBoost"] = 2.0
    trials = build_trials(saved=saved, case=case)
    assert "all_raised" not in trials


def test_record_uses_same_precision_for_reference_and_finer():
    """Check the double scoring and the survey-identity guard of the record.

    With prediction [1, 0], reference [0, 0], finer [0, 1] and the
    shared precision, the ordinary trial must score 2.0 against the
    reference and 4.0 against the finer target, and the reference itself
    3.0 against finer — all three follow from delta_d^T C^-1 delta_d by
    hand. The paired base seconds pass through, costs_select stays
    False (these timings never select settings), and a measurement taken
    under another survey identity must be refused: its scores would not
    be comparable.
    """
    saved = _saved()
    case = Case(example=1, probe="cosmic_shear", reference=".")
    trials = build_trials(saved=saved, case=case)
    item = {
        "label": "shear",
        "broad_index": 4,
        "ordinary_score": 4.0,
        "saved": {
            "survey": "survey-id",
            "inputs": "score-id",
            "reference_to_finer": [3.0] * 50,
        },
        "trials": trials,
    }
    measured = {}
    for name in trials:
        measured[name] = {
            "vector": np.array([1.0, 0.0]),
            "native_seconds": 0.2,
            "camb_seconds": 0.3,
            "paired_base": [0.1, 0.2],
        }
    measured["reference"]["vector"] = np.array([0.0, 0.0])
    measured["finer"]["vector"] = np.array([0.0, 1.0])
    precision = np.array([[2.0, 0.5], [0.5, 3.0]])
    record = _record(
        item=item,
        measurements=measured,
        identity="survey-id",
        precision=precision,
    )
    assert record["results"]["ordinary"]["delta_chi2"] == pytest.approx(2.0)
    assert record["results"]["ordinary"]["delta_chi2_finer"] == pytest.approx(4.0)
    assert record["results"]["reference"]["delta_chi2_finer"] == pytest.approx(3.0)
    assert record["results"]["ordinary"]["paired_base_seconds"] == [0.1, 0.2]
    assert record["costs_select"] is False
    with pytest.raises(ValueError, match="survey changed"):
        _record(item=item, measurements=measured, identity="other", precision=precision)
