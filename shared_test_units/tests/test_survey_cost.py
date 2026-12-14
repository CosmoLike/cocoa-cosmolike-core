"""Check diagnostic control coverage and fixed-point scoring without model runs."""

from copy import deepcopy

import numpy as np
import pytest

from shared_test_units.survey_accuracy import Case
from shared_test_units.survey_cost import _record, build_trials


def _saved():
    """Supply a compact saved ladder with optical, CMB and cluster controls."""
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
    """Each required local block changes alone; inactive local blocks stay fixed."""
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
    """A coincident ordinary/base or all-raised/reference is one model case."""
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
    """A control trial is scored against both targets; costs remain descriptive."""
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
