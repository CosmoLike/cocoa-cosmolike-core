"""Check joint Fisher and prior draws without a likelihood evaluation.

Toy saved forecasts exercise conditional fixed coordinates, correlated
nuisance draws, actual Cobaya hard cuts, and mismatched reference failures.
Run with pytest in Cocoa's activated Python environment.
"""

import json

import numpy as np
import pytest

from shared_test_units.survey_points import (
    _inside_test_region,
    draw_points,
    fisher_region,
    point_source,
)


def _fixture(tmp_path, *, missing=False, malformed=False):
    """Write a small correlated Fisher reference and its Evaluate input.

    A fixed dark-energy coordinate differs from its saved Fisher center,
    so the sampled conditional mean differs from the saved mean. The
    Evaluate override states that conditional mean exactly.

    Arguments:
      tmp_path = pytest's temporary directory.
      missing = omit one sampled Fisher coordinate when true.
      malformed = give the Fisher file one fewer matrix row when true.

    Returns:
      (info, directory, expected_center, conditional_precision).
    Side effects: writes reference.json and fisher.txt under tmp_path.
    """
    matrix = np.array([
        [100.0, 20.0, 10.0],
        [20.0, 100.0, 0.0],
        [10.0, 0.0, 50.0],
    ])
    saved_center = np.array([0.5, 0.5, -0.8])
    names = ["x", "y", "w"]
    if missing:
        names = ["x", "w"]
        matrix = matrix[np.ix_([0, 2], [0, 2])]
        saved_center = saved_center[[0, 2]]
    sampled_count = 1 if missing else 2
    sampled_matrix = matrix[:sampled_count, :sampled_count]
    conditional_center = saved_center[:sampled_count] - np.linalg.solve(
        sampled_matrix, matrix[:sampled_count, sampled_count]
        * (-1.0 - saved_center[sampled_count])
    )
    metadata = {
        "names": names,
        "center": saved_center.tolist(),
        "lower": [0.2, 0.2, -2.0] if not missing else [0.2, -2.0],
        "upper": [0.8, 0.8, -0.01] if not missing else [0.8, -0.01],
    }
    directory = tmp_path / "reference"
    directory.mkdir()
    (directory / "reference.json").write_text(json.dumps(metadata))
    (directory / "benchmark.yaml").write_text("likelihood:\n  toy.shear: {}\n")
    bounded_covariance = 0.5 * np.linalg.inv(matrix)
    np.savetxt(
        directory / "bounded_covariance.txt",
        bounded_covariance,
        header=" ".join(names),
    )
    if malformed:
        matrix = matrix[:-1]
    np.savetxt(directory / "fisher.txt", matrix, header=" ".join(names))
    info = {
        "likelihood": {"toy.shear": {}},
        "params": {
            "x": {"prior": {"min": 0.0, "max": 1.0}},
            "y": {"prior": {"min": 0.0, "max": 1.0}},
            "w": {"value": -1.0},
        },
        "prior": {
            "joint_cut": "lambda x, y: 0.0 if x + y < 1.2 else -np.inf",
        },
        "sampler": {
            "evaluate": {
                "override": {
                    "x": float(conditional_center[0]),
                    "y": float(conditional_center[1]) if not missing else 0.5,
                    "w": -1.0,
                },
            },
        },
    }
    return info, directory, conditional_center, sampled_matrix


def test_joint_points_use_conditional_fisher_and_full_prior(tmp_path):
    """Focused points retain correlation, and broad points use full priors."""
    info, directory, expected_center, precision = _fixture(tmp_path)
    names, center, covariance = fisher_region(info, directory)
    assert names == ["x", "y"]
    np.testing.assert_array_equal(center, expected_center)
    np.testing.assert_allclose(covariance, np.linalg.inv(precision))

    focused, broad = draw_points(info, directory, count=25, seed=31)
    assert len(focused) == len(broad) == 25
    assert focused == draw_points(info, directory, count=25, seed=31)[0]
    assert broad == draw_points(info, directory, count=25, seed=31)[1]
    for point in focused:
        assert 0.2 <= point["x"] <= 0.8
        assert 0.2 <= point["y"] <= 0.8
        assert point["x"] + point["y"] < 1.2
    for point in broad:
        assert 0.0 <= point["x"] <= 1.0
        assert 0.0 <= point["y"] <= 1.0
        assert point["x"] + point["y"] < 1.2
    assert any(point["x"] < 0.2 or point["x"] > 0.8 for point in broad)


def test_missing_nuisance_draws_from_prior_and_is_labeled(tmp_path):
    """A borrowed proposal labels and draws a missing nuisance coordinate."""
    info, directory, _, _ = _fixture(tmp_path, missing=True)
    focused, broad = draw_points(info, directory, count=2)
    assert len(focused) == len(broad) == 2
    assert all(set(point) == {"x", "y"} for point in focused + broad)
    source = point_source(info, directory)
    assert source["proposal_only"]
    assert source["prior_only_parameters"] == ["y"]
    assert source["conditioned_fixed_parameters"] == ["w"]


def test_mismatched_fisher_shape_fails_before_drawing(tmp_path):
    """A truncated matrix cannot define a joint Gaussian."""
    info, directory, _, _ = _fixture(tmp_path, malformed=True)
    with pytest.raises(ValueError, match="matrix shape"):
        draw_points(info, directory, count=2)


def test_mismatched_fiducial_fails_before_drawing(tmp_path):
    """A center shift requires an explicit, labeled proposal request."""
    info, directory, _, _ = _fixture(tmp_path)
    info["sampler"]["evaluate"]["override"]["x"] += 0.01
    with pytest.raises(ValueError, match="conditional Fisher center x"):
        draw_points(info, directory, count=2)
    source = point_source(info, directory, recenter=True)
    assert source["proposal_only"]
    assert source["recentered_parameters"] == ["x"]
    assert "not a forecast" in source["approximation_label"]
    assert source["proposal_center"][0] == info["sampler"]["evaluate"]["override"]["x"]
    assert source["saved_conditional_center"][0] != source["proposal_center"][0]
    focused, broad = draw_points(info, directory, count=2, recenter=True)
    assert len(focused) == len(broad) == 2


def test_reference_only_nuisance_is_marginalized(tmp_path):
    """A larger probe's nuisance response reduces projected precision."""
    info, directory, expected_center, _ = _fixture(tmp_path)
    del info["params"]["y"]
    del info["sampler"]["evaluate"]["override"]["y"]
    info["prior"] = {}
    names, center, covariance = fisher_region(info, directory)
    assert names == ["x"]
    np.testing.assert_array_equal(center, expected_center[:1])
    np.testing.assert_allclose(covariance, [[1.0 / 96.0]])
    source = point_source(info, directory)
    assert source["proposal_only"]
    assert source["marginalized_reference_parameters"] == ["y"]


def test_missing_cosmology_is_not_a_prior_only_nuisance(tmp_path):
    """A reference lacking a sampled cosmology cannot be borrowed."""
    info, directory, _, _ = _fixture(tmp_path)
    info["params"]["omegam"] = {"prior": {"min": 0.2, "max": 0.4}}
    info["sampler"]["evaluate"]["override"]["omegam"] = 0.3
    with pytest.raises(ValueError, match="lacks cosmological coordinates.*omegam"):
        point_source(info, directory)


def test_joint_test_region_keeps_emulator_boundaries():
    """Cosmology box cuts are applied after the project prior draw."""
    point = {
        "omegam": 0.3,
        "As_1e9": 2.1,
        "H0": 70.0,
        "ns": 0.96,
        "omegab": 0.05,
        "mnu": 0.06,
        "w": -1.0,
        "w0pwa": -1.0,
    }
    assert _inside_test_region(point, use_emulator=True)
    assert _inside_test_region(point, use_emulator=False)
    point["w"] = -1.5
    assert not _inside_test_region(point, use_emulator=True)
    assert _inside_test_region(point, use_emulator=False)
    point["omegam"] = 0.475
    assert not _inside_test_region(point, use_emulator=False)


def test_bounded_covariance_is_an_explicit_alternative(tmp_path):
    """The bounded joint covariance changes contours only when requested."""
    info, directory, _, _ = _fixture(tmp_path)
    _, _, unbounded = fisher_region(info, directory)
    _, _, bounded = fisher_region(info, directory, bounded=True)
    np.testing.assert_allclose(bounded, 0.5 * unbounded)
    source = point_source(info, directory, bounded=True)
    assert source["bounded"]
    assert source["proposal_matrix_path"].endswith("bounded_covariance.txt")
    focused, broad = draw_points(info, directory, count=2, bounded=True)
    assert len(focused) == len(broad) == 2
