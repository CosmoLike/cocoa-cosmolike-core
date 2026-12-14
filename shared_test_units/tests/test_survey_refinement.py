"""Check independent grid decisions and fixed-CAMB native post trials.

The tests use small deterministic vectors and settings. Run with
``python -m unittest shared_test_units.tests.test_survey_refinement``.
"""

import unittest

import numpy as np

from shared_test_units.survey_refinement import (
    choose_grids, grid_scores, native_post_trials,
)


class TestSurveyRefinement(unittest.TestCase):
    """Synthetic covariance distances expose grid selection boundaries."""

    def test_grid_scores_use_full_covariance(self):
        """A control's x4 and x8 vectors provide two independent targets.

        Arguments: none.
        Returns: None.
        Side effects: none.
        """
        vectors = {
            "ordinary": np.array([0.0, 0.0]),
            "grid:pk_z_refinement=2": np.array([1.0, 0.0]),
            "grid:pk_z_refinement=4": np.array([2.0, 0.0]),
            "grid:pk_z_refinement=8": np.array([3.0, 0.0]),
            "grid:integration_accuracy_gk=2": np.array([0.0, 1.0]),
            "grid:integration_accuracy_gk=4": np.array([0.0, 2.0]),
            "grid:integration_accuracy_gk=8": np.array([0.0, 3.0]),
        }
        precision = np.array([[2.0, 0.5], [0.5, 3.0]])
        scores = grid_scores(vectors=vectors, precision=precision)
        self.assertEqual(scores["pk_z_refinement"]["ordinary_to_x8"], 18.0)
        self.assertEqual(scores["integration_accuracy_gk"]["x4_to_x8"], 3.0)
        self.assertEqual(scores["pk_z_refinement"]["values"]["ordinary"], 1.0)

    def test_choose_grids_keeps_broad_failures_separate(self):
        """Focused x2 passes while a broad point remains explicitly listed.

        Arguments: none.
        Returns: None.
        Side effects: none.
        """
        score = {
            "values": {"ordinary": 1, "x2": 2, "x4": 4, "x8": 8},
            "ordinary_to_x4": 0.3,
            "ordinary_to_x8": 0.35,
            "x2_to_x4": 0.08,
            "x2_to_x8": 0.09,
            "x4_to_x8": 0.01,
        }
        rows = [{"fastpt_refinement": dict(score)} for _ in range(50)]
        rows[25]["fastpt_refinement"]["x2_to_x8"] = 0.21
        choice = choose_grids(rows=rows)
        self.assertEqual(choice["selected"]["fastpt_refinement"], 2)
        self.assertEqual(choice["broad_failures"]["fastpt_refinement"], [25])
        self.assertFalse(choice["unresolved"])

    def test_choose_grids_reports_unstable_reference(self):
        """A failed x4-to-x8 check prevents any MCMC certification.

        Arguments: none.
        Returns: None.
        Side effects: none.
        """
        score = {
            "values": {"ordinary": 1, "x2": 2, "x4": 4, "x8": 8},
            "ordinary_to_x4": 0.01,
            "ordinary_to_x8": 0.01,
            "x2_to_x4": 0.01,
            "x2_to_x8": 0.01,
            "x4_to_x8": 0.01,
        }
        rows = [{"pk_k_refinement": dict(score)} for _ in range(50)]
        rows[3]["pk_k_refinement"]["x4_to_x8"] = 0.2
        choice = choose_grids(rows=rows)
        self.assertIsNone(choice["selected"]["pk_k_refinement"])
        self.assertEqual(choice["unresolved"]["pk_k_refinement"]["points"], [3])

    def test_native_trials_keep_camb_extra_args(self):
        """The LCDM floor applies while requested CAMB kmax may rise.

        Arguments: none.
        Returns: None.
        Side effects: none.
        """
        native = {
            "accuracyboost": 1.0,
            "kmax_boltzmann": 10.0,
            "integration_accuracy_gk": 1.0,
            "pk_z_refinement": 1,
            "pk_k_refinement": 1,
            "lensing_efficiency_refinement": 1,
            "fastpt_refinement": 1,
        }
        selected = {"native": native, "camb": {
            "AccuracyBoost": 1, "kmax": 10, "k_per_logint": 10,
        }}
        reference = dict(native)
        reference.update(accuracyboost=2.0, kmax_boltzmann=40.0,
                         integration_accuracy_gk=4.0, pk_z_refinement=4)
        finer = dict(reference)
        finer["pk_z_refinement"] = 8
        ladder = {
            "ordinary": selected,
            "reference": {"native": reference, "camb": {"kmax": 50}},
            "finer": {"native": finer, "camb": {"kmax": 70}},
        }
        floor = dict(native)
        floor["integration_accuracy_gk"] = 2.0
        trials = native_post_trials(
            selected=selected, lcdm_floor=floor, ladder=ladder, active=("gk",)
        )
        self.assertEqual(trials["selected_mcmc"]["native"]["integration_accuracy_gk"], 1)
        self.assertEqual(trials["mcmc_floor"]["native"]["integration_accuracy_gk"], 2)
        self.assertEqual(trials["native_reference"]["native"]["kmax_boltzmann"], 40)
        for setting in trials.values():
            self.assertEqual(setting["camb"], selected["camb"])


if __name__ == "__main__":
    unittest.main()
