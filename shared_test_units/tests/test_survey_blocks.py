"""Exercise native block checks with small deterministic masked vectors.

The fake survey keeps a raw five-row vector with one removed row in a live
block and one wholly removed block. These tests verify that the shared check
sees both raw and retained layout errors without loading a compiled survey.
Run with ``python -m unittest shared_test_units.tests.test_survey_blocks``.
"""

import unittest

import numpy as np

from shared_test_units.survey_blocks import (
    CLUSTER_BLOCKS,
    DESY1XPLANCK_BLOCKS,
    SURVEY_CASES,
    check_blocks,
    check_block_sensitivity,
)


class FakeSurvey:
    """A small survey produces isolated block changes from trial factors.

    Its three blocks have lengths 2, 2 and 1. The first two contain
    retained rows; the last is entirely removed. A scale-cut row within the
    first block tests the difference between raw and retained indexing.

    Side effects: configure stores factor values in this instance only.
    """

    def __init__(self, leak=False, converged=False, reset_fails=False):
        """Set optional failure modes for the pure layout checks.

        Arguments:
          leak = whether the first control also changes the second block.
          converged = whether the first block is insensitive to its control.
          reset_fails = whether a changed trial leaves a stale value after reset.

        Returns:
          None.

        Side effects: creates local factor and state dictionaries.
        """
        self.leak = leak
        self.converged = converged
        self.reset_fails = reset_fails
        self.factors = {"ss": 1.0, "gg": 1.0, "N": 1.0}
        self.stale = False

    def read_sizes(self):
        """Return the three raw block lengths before masking.

        Arguments: none.
        Returns: a list of three positive integer row counts.
        Side effects: none.
        """
        return [2, 2, 1]

    def read_starts(self):
        """Return the first raw row of each block.

        Arguments: none.
        Returns: a list of three zero-based row indices.
        Side effects: none.
        """
        return [0, 2, 4]

    def read_wrong_starts(self):
        """Return a start that disagrees with the raw block sizes.

        Arguments: none.
        Returns: a list of three zero-based row indices.
        Side effects: none.
        """
        return [0, 1, 4]

    def read_mask(self):
        """Return a mask with two active blocks and one inactive block.

        Arguments: none.
        Returns: a list of five binary flags in raw row order.
        Side effects: none.
        """
        return [1, 0, 1, 1, 0]

    def read_invalid_mask(self):
        """Return a nonbinary scale-cut flag for a refusal test.

        Arguments: none.
        Returns: a list of five flags, including one invalid value.
        Side effects: none.
        """
        return [1, 0.5, 1, 1, 0]

    def read_short_mask(self):
        """Return too few flags for the raw block lengths.

        Arguments: none.
        Returns: a list of four binary flags.
        Side effects: none.
        """
        return [1, 0, 1, 1]

    def configure(self, factors):
        """Apply the complete set of independent quadrature factors.

        Arguments:
          factors = mapping of all three probe names to positive multipliers.

        Returns: None.
        Side effects: changes local factors and, optionally, stale state.
        """
        if self.reset_fails and self.factors["ss"] > 1.0:
            self.stale = True
        self.factors = dict(factors)

    def read_vector(self):
        """Return a full masked vector responding to local controls.

        Arguments: none.
        Returns: a float array of five rows in raw block order.
        Side effects: none.
        """
        first_response = self.factors["ss"] - 1.0
        if self.converged:
            first_response = 0.0
        second_response = self.factors["gg"] - 1.0
        if self.leak:
            second_response += first_response
        if self.stale:
            first_response += 0.5
        return np.array([1.0 + first_response, 0.0, 2.0 + second_response, 3.0, 0.0])


class FakeJointLike:
    """A joint likelihood supplies pinned values for all seven factors."""

    def __init__(self):
        """Set the starting accuracy values to their ordinary levels.

        Arguments: none.
        Returns: None.
        Side effects: sets local likelihood attributes.
        """
        self.accuracyboost = 1.0
        self.integration_accuracy = 0
        for name in CLUSTER_BLOCKS:
            key = f"integration_accuracy_{name.lower()}"
            setattr(self, key, 1.0)


class FakeJointInterface:
    """A seven-block native interface exposes the joint getter signatures."""

    def __init__(self):
        """Start each block's response multiplier at one.

        Arguments: none.
        Returns: None.
        Side effects: creates local factor state.
        """
        self.factors = {}
        for name in CLUSTER_BLOCKS:
            self.factors[name] = 1.0

    def compute_data_vector_cluster_sizes(self):
        """Return one raw row for every joint observable.

        Arguments: none.
        Returns: seven positive integer lengths.
        Side effects: none.
        """
        return [1, 1, 1, 1, 1, 1, 1]

    def compute_data_vector_cluster_starts(self):
        """Return the first raw row of every joint observable.

        Arguments: none.
        Returns: seven zero-based integer starts.
        Side effects: none.
        """
        return [0, 1, 2, 3, 4, 5, 6]

    def get_mask_cluster(self):
        """Remove shear and galaxy-shear rows as in 4x2pt+N.

        Arguments: none.
        Returns: seven binary mask values.
        Side effects: none.
        """
        return [0, 0, 1, 1, 1, 1, 1]

    def init_accuracy_boost(self, accuracy_boost, integration_accuracy, **factors):
        """Receive the global controls and active local multipliers.

        Arguments:
          accuracy_boost = native table-size factor, held at one.
          integration_accuracy = global quadrature level, held at zero.
          factors = named multipliers supplied by check_blocks.

        Returns: None.
        Side effects: updates local factor state.
        """
        for name in CLUSTER_BLOCKS:
            key = f"integration_accuracy_{name.lower()}"
            self.factors[name] = factors[key]

    def compute_data_vector_cluster_masked(self):
        """Return a full vector with one response per retained block.

        Arguments: none.
        Returns: seven float values in raw joint order.
        Side effects: none.
        """
        result = []
        mask = self.get_mask_cluster()
        for index, name in enumerate(CLUSTER_BLOCKS):
            if 0 == mask[index]:
                result.append(0.0)
            else:
                result.append(self.factors[name])
        return result


class TestSurveyBlocks(unittest.TestCase):
    """The pure cases check layout, response isolation and reset behavior."""

    def check_fake(self, survey, **overrides):
        """Run the shared checker against one fake native survey.

        Arguments:
          survey = a FakeSurvey instance supplying native-like functions.
          overrides = optional named arguments replacing normal inputs.

        Returns: changed retained-row counts for both active blocks.
        Raises: the same validation errors as check_block_sensitivity.
        Side effects: calls survey.configure and survey.read_vector.
        """
        arguments = {
            "block_names": ("ss", "gg", "N"),
            "expected_active": ("ss", "gg"),
            "read_sizes": survey.read_sizes,
            "read_starts": survey.read_starts,
            "read_mask": survey.read_mask,
            "configure_factors": survey.configure,
            "read_vector": survey.read_vector,
        }
        arguments.update(overrides)
        return check_block_sensitivity(**arguments)

    def test_counts_and_restore(self):
        """A local response changes one retained row per active block.

        Arguments: none.
        Returns: None.
        Side effects: configures only the fake survey.
        """
        survey = FakeSurvey()
        counts = self.check_fake(survey)
        self.assertEqual(counts, {"ss": 1, "gg": 1})
        self.assertEqual(survey.factors, {"ss": 1.0, "gg": 1.0, "N": 1.0})

    def test_nonunit_baseline(self):
        """A trial multiplies the supplied factors and restores them.

        Arguments: none.
        Returns: None.
        Side effects: configures only the fake survey.
        """
        survey = FakeSurvey()
        base = {"ss": 1.5, "gg": 1.25, "N": 2.0}
        counts = self.check_fake(survey, base_factors=base)
        self.assertEqual(counts, {"ss": 1, "gg": 1})
        self.assertEqual(survey.factors, base)

    def test_converged_block_is_reported(self):
        """A bitwise unchanged active block returns a zero count.

        Arguments: none.
        Returns: None.
        Side effects: configures only the fake survey.
        """
        survey = FakeSurvey(converged=True)
        counts = self.check_fake(survey)
        self.assertEqual(counts, {"ss": 0, "gg": 1})

    def test_cross_block_leak_fails(self):
        """A first-block control cannot alter a later block.

        Arguments: none.
        Returns: None.
        Side effects: configures only the fake survey.
        """
        survey = FakeSurvey(leak=True)
        with self.assertRaisesRegex(AssertionError, "changed a later block"):
            self.check_fake(survey)
        self.assertEqual(survey.factors["ss"], 1.0)

    def test_native_starts_must_match_sizes(self):
        """Native starts must follow the cumulative raw lengths.

        Arguments: none.
        Returns: None.
        Side effects: none.
        """
        survey = FakeSurvey()
        with self.assertRaisesRegex(AssertionError, "native starts"):
            self.check_fake(survey, read_starts=survey.read_wrong_starts)

    def test_active_mask_must_match_case(self):
        """A case definition refuses retained rows in an inactive block.

        Arguments: none.
        Returns: None.
        Side effects: none.
        """
        survey = FakeSurvey()
        with self.assertRaisesRegex(AssertionError, "inactive block gg"):
            self.check_fake(survey, expected_active=("ss",))

    def test_mask_must_match_raw_layout(self):
        """The mask must cover all raw rows and contain only binary flags.

        Arguments: none.
        Returns: None.
        Side effects: none.
        """
        survey = FakeSurvey()
        with self.assertRaisesRegex(AssertionError, "raw block total"):
            self.check_fake(survey, read_mask=survey.read_short_mask)
        with self.assertRaisesRegex(AssertionError, "only 0 and 1"):
            self.check_fake(survey, read_mask=survey.read_invalid_mask)

    def test_round_trip_detects_stale_state(self):
        """A trial must reproduce the baseline after resetting factors.

        Arguments: none.
        Returns: None.
        Side effects: configures only the fake survey.
        """
        survey = FakeSurvey(reset_fails=True)
        with self.assertRaisesRegex(AssertionError, "round trip"):
            self.check_fake(survey)

    def test_survey_definitions(self):
        """The joint surveys retain their native probe orders.

        Arguments: none.
        Returns: None.
        Side effects: none.
        """
        self.assertEqual(DESY1XPLANCK_BLOCKS, ("ss", "gs", "gg", "gk", "ks", "kk"))
        self.assertEqual(CLUSTER_BLOCKS, ("ss", "gs", "gg", "cg", "N", "cc", "cs"))
        y6_blocks, y6_active = SURVEY_CASES[("des_y6", "observed_4x2ptN")]
        self.assertEqual(y6_blocks, CLUSTER_BLOCKS)
        self.assertEqual(y6_active, ("gg", "cg", "N", "cc", "cs"))

    def test_joint_wrapper_uses_native_cluster_getters(self):
        """The wrapper probes the measured 4x2pt+N mask and restores it.

        Arguments: none.
        Returns: None.
        Side effects: changes only the fake joint interface.
        """
        like = FakeJointLike()
        ci = FakeJointInterface()
        original = ci.compute_data_vector_cluster_masked()
        counts = check_blocks(
            like,
            ci,
            ci.compute_data_vector_cluster_masked,
            "des_y6",
            "observed_4x2ptN",
        )
        self.assertEqual(counts, {"gg": 1, "cg": 1, "N": 1, "cc": 1, "cs": 1})
        self.assertEqual(ci.compute_data_vector_cluster_masked(), original)


if __name__ == "__main__":
    unittest.main()
