"""Check how Fisher inputs represent a bounded clustering amplitude.

A joint external prior limits the largest amplitude across sampled lens
bins. With positive primordial amplitude, one hard cut per bin selects
exactly the same points, including points on the inclusive boundary.
The Fisher preparation step makes that representation change on its
private input dictionary before a model is built.
"""

from copy import deepcopy

import pytest

from shared_test_units.fisher import prepare_amplitude_bias_cuts


JOINT_CUT = (
    "lambda As_1e9, lens_B1_1, lens_B1_2: 0.0 if "
    "(As_1e9/2.0)*max((lens_B1_1/1.0)**2, "
    "(lens_B1_2/1.5)**2) <= 8 else -np.inf"
)
SPLIT_CUT = (
    "lambda As_1e9, lens_B1_1: 0.0 if "
    "(As_1e9/2.0)*(lens_B1_1/1.0)**2 <= 8 else -np.inf"
)


def _input_with_joint_cut(
    expression=JOINT_CUT,  # maximum over the sampled lens bins
    amplitude_minimum=0.5,  # lower bound on positive As_1e9
):
    """Build a small Fisher input with two sampled linear biases.

    The unrelated likelihood value lets a test detect mutation outside
    the external-prior block.

    Arguments:
      expression        = joint external-prior lambda text.
      amplitude_minimum = lower edge of the sampled amplitude prior.

    Returns:
      Dictionary with sampled parameter priors and one external prior.
    """
    return {
        "params": {
            "As_1e9": {"prior": {"min": amplitude_minimum, "max": 4.0}},
            "lens_B1_1": {"prior": {"min": 0.4, "max": 4.0}},
            "lens_B1_2": {"prior": {"min": 0.4, "max": 4.0}},
        },
        "prior": {"amplitude_cut": expression},
        "likelihood": {"probe": {"use_emulator": 2}},
    }


def test_joint_cut_becomes_equivalent_per_bin_cuts():
    """Check tuples and accepted points on both sides of the boundary.

    The source lambda remains a maximum over bins. The Fisher copy gains
    individual cuts, whose conjunction must agree at exact equality too.

    Returns:
      Nothing; assertions check the prior dictionary and cut decisions.
    """
    info = _input_with_joint_cut()
    params = info["params"]
    likelihood = info["likelihood"]
    cuts = prepare_amplitude_bias_cuts(info=info, declared={})
    prior = info["prior"]

    assert info["params"] is params
    assert info["likelihood"] is likelihood
    assert "amplitude_cut" not in prior
    assert cuts == {
        "amplitude_cut_lens_B1_1": ("As_1e9", "lens_B1_1", 2.0, 1.0, 8.0),
        "amplitude_cut_lens_B1_2": ("As_1e9", "lens_B1_2", 2.0, 1.5, 8.0),
    }
    assert set(prior) == set(cuts)

    from cobaya.tools import get_external_function

    source_rule = get_external_function(JOINT_CUT)
    split_rules = []
    for expression in prior.values():
        split_rules.append(get_external_function(expression))
    points = [
        (2.0, 1.0, 1.5, True),
        (4.0, 2.0, 1.5, True),
        (4.0, 1.0, 3.0, True),
        (4.0, 2.01, 1.5, False),
        (4.0, 1.0, 3.01, False),
        (1.0, 2.0, 2.0, True),
    ]
    for amplitude, first_bias, second_bias, expected in points:
        source_accepts = 0.0 == source_rule(amplitude, first_bias, second_bias)
        split_accepts = all([
            0.0 == split_rules[0](amplitude, first_bias),
            0.0 == split_rules[1](amplitude, second_bias),
        ])
        assert source_accepts is expected
        assert split_accepts is expected


@pytest.mark.parametrize("minimum", [0.0, -0.1])
def test_joint_cut_requires_positive_sampled_amplitude(minimum):
    """Reject an amplitude prior that permits the algebra to change.

    Arguments:
      minimum = nonpositive lower bound of sampled As_1e9.

    Returns:
      Nothing; assertions check rejection before mutation.
    """
    info = _input_with_joint_cut(amplitude_minimum=minimum)
    original = deepcopy(info)
    with pytest.raises(ValueError, match="As_1e9|amplitude"):
        prepare_amplitude_bias_cuts(info=info, declared={})
    assert info == original


def test_joint_cut_requires_all_sampled_linear_biases():
    """Refuse a maximum that omits a sampled lens bias.

    Returns:
      Nothing; assertions check rejection before mutation.
    """
    info = _input_with_joint_cut()
    info["params"]["lens_B1_3"] = {"prior": {"min": 0.4, "max": 4.0}}
    original = deepcopy(info)
    with pytest.raises(ValueError, match="bias|B1|sampled"):
        prepare_amplitude_bias_cuts(info=info, declared={})
    assert info == original


@pytest.mark.parametrize(
    "expression",
    [
        JOINT_CUT.replace(" <= 8", " < 8"),
        JOINT_CUT.replace("max(", "min("),
        JOINT_CUT.replace("**2", "**3"),
        JOINT_CUT.replace("(lens_B1_2/1.5)**2", "(lens_B1_1/1.5)**2"),
        JOINT_CUT.replace("/2.0", "/-2.0"),
    ],
)
def test_unsupported_joint_cut_is_rejected_without_mutation(expression):
    """Refuse changed inequalities, terms, powers and nonpositive scales.

    Arguments:
      expression = unsupported joint-prior lambda text.

    Returns:
      Nothing; assertions check rejection before mutation.
    """
    info = _input_with_joint_cut(expression=expression)
    original = deepcopy(info)
    with pytest.raises(ValueError):
        prepare_amplitude_bias_cuts(info=info, declared={})
    assert info == original


def test_existing_declared_cut_is_preserved():
    """Leave an already separate external prior and its declaration intact.

    Returns:
      Nothing; assertions check identity and tuple values.
    """
    info = _input_with_joint_cut()
    info["prior"] = {"amplitude_cut_lens_B1_1": SPLIT_CUT}
    original = deepcopy(info)
    declared = {
        "amplitude_cut_lens_B1_1": ("As_1e9", "lens_B1_1", 2.0, 1.0, 8.0),
    }
    assert prepare_amplitude_bias_cuts(info=info, declared=declared) == declared
    assert info == original


def test_shear_prior_without_joint_cut_is_preserved():
    """Leave an unrelated shear prior untouched when no split is needed.

    Returns:
      Nothing; assertions check the source expression survives.
    """
    info = _input_with_joint_cut()
    info["prior"] = {"shear_prior": "lambda shear_m: 0.0 if shear_m < 0.1 else -np.inf"}
    original = deepcopy(info)
    assert prepare_amplitude_bias_cuts(info=info, declared={}) == {}
    assert info == original


def test_unrelated_prior_cannot_disappear_during_conversion():
    """Refuse an unknown prior beside a joint amplitude cut.

    Returns:
      Nothing; assertions check that an unsupported prior never vanishes.
    """
    info = _input_with_joint_cut()
    info["prior"]["other_bound"] = "lambda x: 0.0 if x < 1 else -np.inf"
    original = deepcopy(info)
    with pytest.raises(ValueError, match="other_bound"):
        prepare_amplitude_bias_cuts(info=info, declared={})
    assert info == original


def test_mixed_joint_and_declared_cuts_are_rejected():
    """Refuse inputs that combine two representations of the same bound.

    Returns:
      Nothing; assertions check rejection before mutation.
    """
    info = _input_with_joint_cut()
    info["prior"]["amplitude_cut_lens_B1_1"] = SPLIT_CUT
    original = deepcopy(info)
    declared = {
        "amplitude_cut_lens_B1_1": ("As_1e9", "lens_B1_1", 2.0, 1.0, 8.0),
    }
    with pytest.raises(ValueError):
        prepare_amplitude_bias_cuts(info=info, declared=declared)
    assert info == original
