"""Test survey Fisher configuration and point replay without loading a likelihood."""

from copy import deepcopy

from cobaya.yaml import yaml_dump
import numpy as np
import pytest

from shared_test_units import survey_accuracy, survey_bias, survey_joint


def _model():
    """One varying lens bin plus a fixed, masked bin with nonzero b1."""
    return {
        "likelihood": {
            "toy.combo_3x2pt": {
                "accuracyboost": 1.0,
                "integration_accuracy": 0,
                "nonlimber_accuracyboost": 1,
                "nonlimber_tolerance_gg": 0.002,
                "nonlimber_tolerance_gs": 0.01,
                "IA_model": 0,
            },
        },
        "sampler": {
            "evaluate": {"override": {"omegam": 0.31, "toy_B1_1": 1.4}},
        },
        "params": {
            "omegam": {"prior": {"min": 0.2, "max": 0.45}},
            "toy_B1_1": {"prior": {"min": 0.5, "max": 2.5}},
            "toy_B1_2": {"value": 1.9},
            "toy_B2_1": {"value": 0.0},
            "toy_B2_2": {"value": 0.0},
        },
        "theory": {
            "camb": {
                "extra_args": {
                    "AccuracyBoost": 1.05,
                    "k_per_logint": 10,
                    "kmax": 10.0,
                },
            },
        },
    }


def test_free_bias_is_an_independent_fisher_column():
    """The b1 relation sets the center and never ties b2 to b1 in the prior."""
    info = _model()
    # The published configuration pins the computed center, including
    # its last bit. Integer powers may use a platform-specific libm.
    assert -0.47680293802113793 == survey_bias.quadratic_bias_center(1.72716)
    assert ["toy_B2_1"] == survey_bias.free_bias_model(info)
    assert {"min": -3., "max": 3.} == info["params"]["toy_B2_1"]["prior"]
    assert {"value": 0.} == info["params"]["toy_B2_2"]
    untouched = deepcopy(info)
    derivative, center, cuts = survey_joint.fisher_inputs(survey_joint.refined(info))
    assert set(center) == {"omegam", "toy_B1_1", "toy_B2_1"}
    assert 0 < abs(center["toy_B2_1"]) < 3
    assert not cuts
    assert untouched == info
    likelihood, = derivative["likelihood"].values()
    assert 0 == likelihood["nonlimber_tolerance_gg"]
    assert 0 == likelihood["nonlimber_tolerance_gs"]
    with pytest.raises(ValueError, match="fixed zero"):
        survey_bias.free_bias_model(info)


def _reference(folder, info):
    folder.mkdir(parents=True)
    (folder / "benchmark.yaml").write_text(yaml_dump(info))
    center = survey_joint.sampled_center(info)
    np.savez(
        folder / "fisher.npz",
        names=list(center),
        center=list(center.values()),
        lower=[0.2, 0.5],
        upper=[0.45, 2.5],
        fisher=[[10000., 65.], [65., 100.]],
    )
    survey_joint.export_reference(folder=folder, info=info)


def test_joint_replay_rejects_prior_and_reference_drift(tmp_path):
    """Only numerical settings selected after drawing may change on replay."""
    case = survey_accuracy.Case(example=2, probe="combo_3x2pt", reference=".")
    folder = tmp_path / "survey_fisher/3x2pt/point_reference"
    info = _model()
    _reference(folder=folder, info=survey_joint.refined(info))
    args = dict(
        project=tmp_path,
        case=case,
        info=info,
        label="3x2pt",
        run=tmp_path,
    )
    original = survey_accuracy.sample(**args)
    assert 13 == sum(original["focused_inner"])
    assert 25 == len(original["focused"]) == len(original["broad"])
    info["likelihood"]["toy.combo_3x2pt"]["integration_accuracy"] = 1
    assert survey_accuracy.sample(**args) == original
    info["params"]["toy_B1_1"]["prior"]["min"] = 0.1
    with pytest.raises(ValueError, match="prior"):
        survey_accuracy.sample(**args)
    info["params"]["toy_B1_1"]["prior"]["min"] = 0.5
    (folder / "fisher.txt").write_text("# omegam toy_B1_1\n1 0\n0 1\n")
    with pytest.raises(ValueError, match="fisher.txt"):
        survey_accuracy.sample(**args)


def test_old_point_bank_cannot_supply_new_bias_rows(tmp_path):
    info = _model()
    _reference(folder=tmp_path / "old", info=info)
    survey_bias.free_bias_model(info)
    with pytest.raises(ValueError, match="every sampled coordinate"):
        survey_joint.read_joint(folder=tmp_path / "old", info=info)


def test_prior_box_sets_the_focus_metric_and_replay_checks_the_covariance(tmp_path):
    """A wide Gaussian truncated to a narrow bin has nearly uniform variance."""
    info = _model()
    folder = tmp_path / "reference"
    folder.mkdir()
    # The second direction has sigma 100 before the prior [0.5, 2.5].
    np.savez(
        folder / "fisher.npz",
        names=["omegam", "toy_B1_1"],
        center=[0.31, 1.4],
        lower=[0.2, 0.5],
        upper=[0.45, 2.5],
        fisher=[[10000., 0.], [0., 0.0001]],
    )
    survey_joint.export_reference(folder=folder, info=info)
    names = ["omegam", "toy_B1_1"]
    covariance = survey_joint.read_covariance(folder=folder, names=names)
    assert covariance[1, 1] == pytest.approx(2.0**2 / 12.0, rel=0.002)
    assert not (folder / "bounded_samples.npz").exists()
    focused, broad, radii, inner = survey_joint.joint_draws(
        folder=folder,
        info=info,
        seed=10137,
    )
    assert 25 == len(focused) == len(broad)
    assert 13 == sum(inner)
    values = np.array([[point[name] for name in names] for point in focused])
    delta = values - [0.31, 1.4]
    np.testing.assert_allclose(radii, np.sum(delta * (delta @ np.linalg.inv(covariance)), axis=1))
    path = folder / "bounded_covariance.txt"
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="bounded covariance"):
        survey_joint.joint_draws(folder=folder, info=info, seed=10137)
