"""Tests for shared_test_units/survey_points.py, the joint point draws.

What the tested code does in the pipeline
-----------------------------------------
The accuracy tests need 25 focused and 25 broad points with cosmology
and nuisance parameters varied together. survey_points.py draws them
from a saved Fisher reference (reference.json, fisher.txt and the
bounded covariance of a committed forecast):

- fisher_region builds the Gaussian the focused points come from. When
  the example fixes a coordinate the forecast sampled (here w, dark
  energy, fixed at -1 while the saved center sits at -0.8), the Gaussian
  is conditioned on that value: the sampled coordinates' mean shifts by
  the correlation with the fixed one, and the example's fiducial must
  state that conditional mean exactly.
- draw_points draws the focused points from that Gaussian and the broad
  points from the full priors, both respecting the saved bounds and the
  example's actual Cobaya hard cuts, with a fixed seed.
- point_source records the provenance: whether the matrix is only an
  approximate proposal, which nuisance parameters had to be drawn from
  the prior alone, which were marginalized away, which coordinates were
  conditioned or recentered.

Why these tests exist, and how they work
----------------------------------------
The focused sample defines the minimum MCMC accuracy, so a wrong draw
region silently certifies settings in the wrong place. The tests write
a small correlated Fisher fixture and check: the conditional mean and
covariance against the hand-computed linear algebra, reproducibility at
a fixed seed, the bounds and joint cut on both samples, the labeling of
every approximation (borrowed proposal, recentering, marginalized
nuisance, bounded covariance), the shared emulator box cuts, and the
refusals (a truncated matrix, a fiducial that disagrees with the
conditional center, a reference lacking a sampled cosmology). No
likelihood is evaluated.

A failure points at survey_points.py; the fixture docstring below gives
the numbers the conditional algebra is checked against.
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

    The 3 by 3 Fisher matrix couples the sampled coordinates x and y to
    the dark-energy coordinate w, and the example fixes w = -1 while the
    saved center has w = -0.8. Conditioning a Gaussian on a fixed
    coordinate shifts the mean of the others by the cross term: the
    fixture computes that conditional mean with numpy.linalg.solve and
    writes it into the Evaluate override, so the drawing code must
    reproduce exactly this algebra to accept the fiducial. A bounded
    covariance (half the inverse) is saved as the explicit alternative
    proposal.

    Arguments:
      tmp_path = pytest's temporary directory.
      missing = omit the sampled coordinate y from the reference, so it
                can only be drawn from its prior.
      malformed = save the Fisher file with one matrix row missing.

    Returns:
      (info, directory, expected conditional center, conditional
      precision of the sampled block).

    Side effects: writes reference.json, benchmark.yaml, fisher.txt and
    bounded_covariance.txt under tmp_path.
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
    """Check the conditional Gaussian, the seeded draws and both regions.

    fisher_region must return the hand-computed conditional center and
    the inverse of the sampled Fisher block. The focused draws must obey
    the saved bounds and the example's joint hard cut and repeat exactly
    at the same seed; the broad draws must obey the full priors and the
    same cut, and must actually reach beyond the saved bounds —
    otherwise they would not probe anything the focused sample misses.
    """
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
    """Check the labeling when the reference lacks a sampled nuisance.

    The example samples y but the borrowed reference never did, so y can
    only be drawn from its prior. The draws must still produce complete
    points, and the source record must declare the approximation:
    proposal_only, y listed as prior-only, and w as the conditioned
    fixed coordinate. The labels are what stops a reader from mistaking
    the borrowed proposal for a genuine forecast of this example.
    """
    info, directory, _, _ = _fixture(tmp_path, missing=True)
    focused, broad = draw_points(info, directory, count=2)
    assert len(focused) == len(broad) == 2
    assert all(set(point) == {"x", "y"} for point in focused + broad)
    source = point_source(info, directory)
    assert source["proposal_only"]
    assert source["prior_only_parameters"] == ["y"]
    assert source["conditioned_fixed_parameters"] == ["w"]


def test_mismatched_fisher_shape_fails_before_drawing(tmp_path):
    """Check that a Fisher file with the wrong shape is refused.

    A matrix with one row missing cannot define the joint Gaussian its
    names claim; the draw must raise naming the matrix shape before any
    point is produced, instead of letting numpy broadcast or crop it
    into something that samples the wrong region.
    """
    info, directory, _, _ = _fixture(tmp_path, malformed=True)
    with pytest.raises(ValueError, match="matrix shape"):
        draw_points(info, directory, count=2)


def test_mismatched_fiducial_fails_before_drawing(tmp_path):
    """Check that a fiducial off the conditional center needs an explicit choice.

    The example's override moves x by 0.01 away from the conditional
    Fisher center, so the saved region no longer describes this
    fiducial. The plain draw must refuse, naming the coordinate. Only an
    explicit recenter=True proceeds, and the source record then labels
    the result: proposal_only, the recentered coordinate, the proposal
    center next to the saved one, and an approximation label saying this
    is not a forecast. A silent recenter would hide that the contours no
    longer mean what the forecast computed.
    """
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
    """Check the marginalization of a reference coordinate the example drops.

    The example no longer samples y, but the reference measured it with
    correlation to x. Dropping y means marginalizing over it, which must
    reduce the precision on x: the test checks the exact projected value
    (1/96 instead of 1/100 from the diagonal alone) and that the source
    record lists y as marginalized. Simply deleting the row and column
    would overstate the focused region's tightness.
    """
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
    """Check that a missing cosmological coordinate blocks the borrow.

    A nuisance parameter absent from the reference may fall back to its
    prior, but a sampled cosmology (here omegam) may not: a proposal
    that never measured the cosmology cannot place focused points in the
    cosmological directions at all. point_source must refuse and name
    the missing coordinate.
    """
    info, directory, _, _ = _fixture(tmp_path)
    info["params"]["omegam"] = {"prior": {"min": 0.2, "max": 0.4}}
    info["sampler"]["evaluate"]["override"]["omegam"] = 0.3
    with pytest.raises(ValueError, match="lacks cosmological coordinates.*omegam"):
        point_source(info, directory)


def test_joint_test_region_keeps_emulator_boundaries():
    """Check the shared test-region cuts on one hand-built point.

    _inside_test_region applies the box every test point must stay in.
    With use_emulator the EMUL2 caps apply (w = -1.5 is outside); the
    CAMB region allows that w but still cuts the shared Omega_m boundary
    (0.475 is out in both modes). These cuts keep every drawn point
    inside the region the emulators and the analysis priors support.
    """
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
    """Check that the bounded covariance is opt-in and recorded.

    The saved bounded covariance (here half the plain inverse) describes
    the forecast with its bounds applied. fisher_region must use it only
    when bounded=True, the source record must say so and name the file,
    and the draws must still work. Switching proposals silently would
    change every committed focused sample without a trace.
    """
    info, directory, _, _ = _fixture(tmp_path)
    _, _, unbounded = fisher_region(info, directory)
    _, _, bounded = fisher_region(info, directory, bounded=True)
    np.testing.assert_allclose(bounded, 0.5 * unbounded)
    source = point_source(info, directory, bounded=True)
    assert source["bounded"]
    assert source["proposal_matrix_path"].endswith("bounded_covariance.txt")
    focused, broad = draw_points(info, directory, count=2, bounded=True)
    assert len(focused) == len(broad) == 2
