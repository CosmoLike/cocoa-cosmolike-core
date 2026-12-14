"""Check live projection trials with a deterministic in-memory survey.

The fake interface records native setter values while the fake likelihood
holds the P(k,z) grids. Its vector encodes both, so a missed restoration or
an unmatched engine pair changes the test result. Run with
``python -m unittest shared_test_units.tests.test_survey_projections``.
"""

import unittest

import numpy as np

from shared_test_units.survey_projections import variants
from shared_test_units.survey_refinement import grid_scores


class FakeLike:
    """A CAMB-backed likelihood holds simple two-segment sample grids."""

    def __init__(self):
        """Initialize the small grids and pinned numerical settings.

        Arguments: none.
        Returns: None.
        Side effects: sets local likelihood attributes only.
        """
        self.use_emulator = 0
        self.provider = object()
        self.accuracyboost = 1.0
        self.integration_accuracy = 0
        self.lensing_efficiency_refinement = 1
        self.fastpt_refinement = 1
        self.nonlimber_accuracyboost = 1.0
        self.lmax_nonlimber = 150
        self.nonlimber_tolerance_gg = 0.002
        self.nonlimber_tolerance_gs = 0.01
        self.adopt_limber_gg = 0
        self.adopt_limber_gs = 1
        self.cluster_adopt_limber_cc = 0
        self.cluster_adopt_limber_cg = 0
        self.nonlimber_lowrank_gg = 0
        self.nonlimber_lowrank_rank = 5
        self.nonlimber_lowrank_lmax = 150
        self.pk_z_refinement = 1
        self.pk_k_refinement = 1
        self.include_HOD_GX = 0
        self.z_interp_2D = np.array([0.0, 1.5, 3.0, 5.0, 7.0])
        self.log10k_interp_2D = np.array([-2.0, -1.0, 0.0])
        self.len_z_interp_2D = len(self.z_interp_2D)
        self.len_log10k_interp_2D = len(self.log10k_interp_2D)
        self.refills = 0

    def set_cosmo_related(self):
        """Record a refill from the already loaded provider.

        Arguments: none.
        Returns: None.
        Side effects: increments a local count of table refills.
        """
        self.refills += 1


class FakeInterface:
    """A native-like interface records every numerical setter call."""

    def __init__(self, like):
        """Start every native control at the fake likelihood's values.

        Arguments:
          like = FakeLike instance whose grids the vector encodes.

        Returns: None.
        Side effects: stores local native state and a likelihood reference.
        """
        self.like = like
        self.state = {
            "accuracy_boost": 1.0,
            "integration_accuracy": 0,
            "lensing_refinement": 1,
            "fastpt_refinement": 1,
            "nonlimber_boost": 1.0,
            "gg_tol": 0.002,
            "gs_tol": 0.01,
            "lmax_nonlimber": 150,
            "adopt_gg": 0,
            "adopt_gs": 1,
            "lowrank_flag": 0,
            "lowrank_rank": 5,
            "lowrank_lmax": 150,
            "adopt_cc": 0,
            "adopt_cg": 0,
        }
        for probe in ("ss", "gs", "gg", "gk", "ks", "kk", "cg", "n", "cc", "cs"):
            self.state[f"integration_accuracy_{probe}"] = 1.0

    def init_accuracy_boost(self, accuracy_boost, integration_accuracy, **factors):
        """Store the global and complete local integration controls.

        Arguments:
          accuracy_boost = factor for native table sizes.
          integration_accuracy = global quadrature level.
          factors = named local integration multipliers.

        Returns: None.
        Side effects: changes local native state.
        """
        self.state["accuracy_boost"] = accuracy_boost
        self.state["integration_accuracy"] = integration_accuracy
        self.state.update(factors)

    def init_lensing_efficiency_refinement(self, refinement):
        """Store the lensing-efficiency grid factor.

        Arguments: refinement = positive integer interval factor.
        Returns: None.
        Side effects: changes local native state.
        """
        self.state["lensing_refinement"] = refinement

    def init_fastpt_refinement(self, refinement):
        """Store the FAST-PT output-grid factor.

        Arguments: refinement = positive integer interval factor.
        Returns: None.
        Side effects: changes local native state.
        """
        self.state["fastpt_refinement"] = refinement

    def init_nonlimber_accuracy_boost(self, nonlimber_boost):
        """Store the non-Limber radial interval factor.

        Arguments: nonlimber_boost = positive radial factor.
        Returns: None.
        Side effects: changes local native state.
        """
        self.state["nonlimber_boost"] = nonlimber_boost

    def init_nonlimber_tolerance(self, gg_tol, gs_tol):
        """Store both early-exit thresholds.

        Arguments:
          gg_tol = clustering threshold.
          gs_tol = galaxy-shear threshold.

        Returns: None.
        Side effects: changes local native state.
        """
        self.state["gg_tol"] = gg_tol
        self.state["gs_tol"] = gs_tol

    def init_lmax_nonlimber(self, lmax):
        """Store the exact-projection multipole cap.

        Arguments: lmax = positive integer cap.
        Returns: None.
        Side effects: changes local native state.
        """
        self.state["lmax_nonlimber"] = lmax

    def init_adopt_limber_gg(self, adopt_limber_gg):
        """Store the clustering Limber flag.

        Arguments: adopt_limber_gg = zero or one.
        Returns: None.
        Side effects: changes local native state.
        """
        self.state["adopt_gg"] = adopt_limber_gg

    def init_adopt_limber_gs(self, adopt_limber_gs):
        """Store the galaxy-shear Limber flag.

        Arguments: adopt_limber_gs = zero or one.
        Returns: None.
        Side effects: changes local native state.
        """
        self.state["adopt_gs"] = adopt_limber_gs

    def init_lowrank_nonlimber_gg(self, flag, nrank, lmax):
        """Store the gg engine, SVD rank and its multipole cap.

        Arguments:
          flag = zero for FKEM or one for SVD.
          nrank = positive SVD rank.
          lmax = positive SVD multipole cap.

        Returns: None.
        Side effects: changes local native state.
        """
        self.state["lowrank_flag"] = flag
        self.state["lowrank_rank"] = nrank
        self.state["lowrank_lmax"] = lmax

    def init_cluster_adopt_limber(self, adopt_limber_cc, adopt_limber_cg):
        """Store both cluster correlation Limber flags.

        Arguments:
          adopt_limber_cc = zero or one for cluster clustering.
          adopt_limber_cg = zero or one for cluster-galaxy correlations.

        Returns: None.
        Side effects: changes local native state.
        """
        self.state["adopt_cc"] = adopt_limber_cc
        self.state["adopt_cg"] = adopt_limber_cg

    def read_vector(self):
        """Encode native controls and P(k,z) dimensions in one vector.

        Arguments: none.
        Returns: a full float vector whose entries expose restored settings.
        Side effects: none.
        """
        values = []
        for key in sorted(self.state):
            values.append(float(self.state[key]))
        values.append(float(self.like.len_z_interp_2D))
        values.append(float(self.like.len_log10k_interp_2D))
        return np.asarray(values)


class TestSurveyProjections(unittest.TestCase):
    """A complete fake state exposes trial labels and restoration errors."""

    def test_variants_and_restoration(self):
        """Independent controls and engine pairs restore all starting state.

        Arguments: none.
        Returns: None.
        Side effects: changes only fake native and likelihood objects.
        """
        like = FakeLike()
        ci = FakeInterface(like)
        start = ci.read_vector().copy()
        results = variants(like, ci, ci.read_vector, ("ss", "gg"))
        self.assertTrue(np.array_equal(results["ordinary"], start))
        self.assertIn("integration_accuracy_ss=2", results)
        self.assertIn("joint integration factors ss=2,gg=2", results)
        self.assertIn("pk_z_refinement=2", results)
        self.assertIn("pk_k_refinement=2", results)
        self.assertIn("grid:pk_z_refinement=4", results)
        self.assertIn("grid:pk_z_refinement=8", results)
        self.assertIn("grid:integration_accuracy_ss=8", results)
        self.assertIn("grid:lensing_efficiency_refinement=8", results)
        self.assertTrue(any(key.startswith("gg:Limber;") for key in results))
        self.assertTrue(any(key.startswith("gg:non-Limber;") for key in results))
        self.assertTrue(any(key.startswith("gg:FKEM;") for key in results))
        self.assertTrue(any(key.startswith("gg:SVD;") for key in results))
        self.assertTrue(np.array_equal(ci.read_vector(), start))
        self.assertEqual(like.refills, 12)
        precision = np.eye(start.size)
        scores = grid_scores(vectors=results, precision=precision)
        for control in (
            "integration_accuracy_ss", "integration_accuracy_gg",
            "pk_z_refinement", "pk_k_refinement",
            "lensing_efficiency_refinement", "fastpt_refinement",
        ):
            self.assertIn(control, scores)

    def test_cluster_pairs(self):
        """Cluster cc and cg each receive a matched Limber pair.

        Arguments: none.
        Returns: None.
        Side effects: changes only fake native and likelihood objects.
        """
        like = FakeLike()
        ci = FakeInterface(like)
        results = variants(like, ci, ci.read_vector, ("gg", "cg", "N", "cc", "cs"))
        self.assertTrue(any(key.startswith("cc:Limber;") for key in results))
        self.assertTrue(any(key.startswith("cg:non-Limber;") for key in results))
        self.assertIn("integration_accuracy_n=2", results)
        for probe in ("gg", "cg", "n", "cc", "cs"):
            self.assertIn(f"grid:integration_accuracy_{probe}=8", results)

    def test_emulator_is_refused(self):
        """A non-CAMB model cannot masquerade as a loaded CAMB diagnostic.

        Arguments: none.
        Returns: None.
        Side effects: none.
        """
        like = FakeLike()
        like.use_emulator = 2
        ci = FakeInterface(like)
        with self.assertRaisesRegex(ValueError, "CAMB provider"):
            variants(like, ci, ci.read_vector, ("gg",))

    def test_native_grid_limit_precedes_any_trial(self):
        """An x8 trial outside the C limit leaves all native state untouched.

        Arguments: none.
        Returns: None.
        Side effects: changes only local fake objects.
        """
        like = FakeLike()
        like.fastpt_refinement = 4
        ci = FakeInterface(like)
        before = ci.read_vector().copy()
        with self.assertRaisesRegex(ValueError, "native 1-16 limit"):
            variants(like, ci, ci.read_vector, ("ss",))
        self.assertTrue(np.array_equal(before, ci.read_vector()))
        self.assertEqual(like.refills, 0)


if __name__ == "__main__":
    unittest.main()
