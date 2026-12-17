"""Check the bounded conditional metric used by new native survey draws."""

import numpy as np
import pytest

from shared_test_units.fisher import _bounded_native_covariance


def _toy_input():
    """Return a coupled amplitude and bias forecast with finite prior bounds."""
    names = ["As_1e9", "toy_B1_1"]
    center = np.array([2.1, 1.4])
    lower = np.array([1.0, 0.4])
    upper = np.array([3.5, 3.0])
    precision = np.array([[9.0, -2.0], [-2.0, 4.0]])
    info = {
        "params": {
            "As_1e9": {"prior": {"min": 1.0, "max": 3.5}},
            "toy_B1_1": {"prior": {"min": 0.4, "max": 3.0}},
        },
        "prior": {},
    }
    return info, names, center, lower, upper, precision


def test_bounded_covariance_uses_bounds_and_amplitude_cut():
    """A joint hard cut must alter the covariance without changing Fisher input."""
    info, names, center, lower, upper, precision = _toy_input()
    original_precision = precision.copy()
    uncut = _bounded_native_covariance(
        info=info, names=names, center=center, lower=lower,
        upper=upper, precision=precision, sample_power=12,
    )
    info["prior"]["amplitude_cut_toy_B1_1"] = (
        "lambda As_1e9, toy_B1_1: 0.0 if "
        "(As_1e9/2.1)*(toy_B1_1/1.4)**2 <= 1.0 else -np.inf"
    )
    cut = _bounded_native_covariance(
        info=info, names=names, center=center, lower=lower,
        upper=upper, precision=precision, sample_power=12,
    )
    np.testing.assert_array_equal(precision, original_precision)
    assert cut.shape == (2, 2)
    assert np.linalg.eigvalsh(cut)[0] > 0.0
    assert cut[1, 1] < uncut[1, 1]
    assert not np.allclose(cut, np.linalg.inv(precision), rtol=0.02)


def test_bounded_covariance_uses_saved_center_and_rejects_unknown_cut():
    """The integration must use the supplied center and refuse missing cuts."""
    info, names, center, lower, upper, precision = _toy_input()
    reference = _bounded_native_covariance(
        info=info, names=names, center=center, lower=lower,
        upper=upper, precision=precision, sample_power=12,
    )
    shifted = center.copy()
    shifted[1] = 2.7
    moved = _bounded_native_covariance(
        info=info, names=names, center=shifted, lower=lower,
        upper=upper, precision=precision, sample_power=12,
    )
    assert not np.allclose(reference, moved, rtol=0.02)
    info["prior"]["unknown_cut"] = "lambda toy_B1_1: 0.0 if toy_B1_1 < 2 else -np.inf"
    with pytest.raises(ValueError, match="cannot represent external cuts"):
        _bounded_native_covariance(
            info=info, names=names, center=center, lower=lower,
            upper=upper, precision=precision, sample_power=12,
        )


def test_combined_amplitude_cut_is_integrated_as_joint_bin_cuts():
    """The combined example prior must affect all sampled lens biases."""
    info, names, center, lower, upper, precision = _toy_input()
    names.append("toy_B1_2")
    center = np.append(center, 1.6)
    lower = np.append(lower, 0.4)
    upper = np.append(upper, 3.0)
    precision = np.array([
        [9.0, -2.0, -1.0],
        [-2.0, 4.0, 0.5],
        [-1.0, 0.5, 4.0],
    ])
    info["params"]["toy_B1_2"] = {"prior": {"min": 0.4, "max": 3.0}}
    uncut = _bounded_native_covariance(
        info=info, names=names, center=center, lower=lower,
        upper=upper, precision=precision, sample_power=12,
    )
    info["prior"]["amplitude_cut"] = (
        "lambda As_1e9, toy_B1_1, toy_B1_2: 0.0 if "
        "(As_1e9/2.1)*max((toy_B1_1/1.4)**2, (toy_B1_2/1.6)**2) "
        "<= 1.0 else -np.inf"
    )
    cut = _bounded_native_covariance(
        info=info, names=names, center=center, lower=lower,
        upper=upper, precision=precision, sample_power=12,
    )
    assert cut[1, 1] < uncut[1, 1]
    assert cut[2, 2] < uncut[2, 2]
