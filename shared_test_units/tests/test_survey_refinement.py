"""Tests for shared_test_units/survey_refinement.py, the grid decisions.

What the tested code does in the pipeline
-----------------------------------------
The one-at-a-time grid checks raise each grid control to x2, x4 and x8
and record the data vectors. grid_scores turns them into prediction
distances Delta chi^2 = delta_d^T C^-1 delta_d between pairs of levels
(ordinary against x4 and x8, x2 against x4 and x8, x4 against x8), with
the full covariance. choose_grids then decides each control
independently over the 50 points: a level is certified when its
distances to both refined targets stay below the limit at every focused
point; broad failures are listed separately (they guide postprocessing,
not the MCMC choice); and a control whose x4-to-x8 comparison itself
fails has an unstable reference, so no level can be certified at all.
native_post_trials builds the fixed-CAMB trial set of the native
postprocessing step, starting from the LCDM floor.

Why these tests exist, and how they work
----------------------------------------
Each decision boundary is pinned with hand-sized vectors and scores: the
distance algebra against two independent targets, a focused pass with
one listed broad failure, the unstable-reference refusal, and that the
native trials keep the example's own CAMB block (the step varies native
controls only) while applying the LCDM floor. Deterministic numbers
make every threshold crossing explicit. No model runs.

Run with ``python -m unittest shared_test_units.tests.test_survey_refinement``.
"""

import unittest

import numpy as np

from shared_test_units.survey_refinement import (
    choose_grids, grid_scores, native_post_trials,
)


class TestSurveyRefinement(unittest.TestCase):
    """Synthetic covariance distances expose grid selection boundaries."""

    def test_grid_scores_use_full_covariance(self):
        """Check the pairwise distances and the stored control values.

        Two controls move the vector along different axes, so a mixed-up
        key would change an exact number: the ordinary-to-x8 distance of
        pk_z_refinement is 2 * 3^2 = 18 with this precision, and the
        x4-to-x8 distance of the gk control is 3. The values entry
        stores each trial's control value (ordinary = 1), which the
        reports print next to the distances.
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
        """Check that a broad exceedance is reported, not a veto.

        The x2 level passes at every focused point, so it is selected;
        one broad point (index 25, in the broad half of the 50 rows)
        exceeds the limit and must appear in broad_failures instead of
        blocking the selection. Broad failures inform the postprocessing
        decision, which the user makes; hiding them, or letting them veto
        the MCMC choice, would both misuse them.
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
        """Check that an unstable reference certifies nothing.

        When x4 and x8 disagree at a point, the refined target itself has
        not converged, so a small distance to it proves nothing. The
        control must come back unselected, with the offending point
        listed under unresolved, and the caller (grid_choice) will refuse
        to run with an unresolved control.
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
        """Check that the native post trials vary native controls only.

        The trial set must keep the example's own CAMB block in every
        trial — the step isolates the native (CosmoLike) controls, so a
        drifting CAMB setting would mix two causes. The selected MCMC
        setting stays as it is, the mcmc_floor trial applies the LCDM
        floor (gk raised to 2), and the native reference may raise
        native controls such as kmax_boltzmann from the ladder.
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
