"""Tests for the projection trials of shared_test_units/survey_projections.py.

What the tested code does in the pipeline
-----------------------------------------
variants(like, ci, read_vector, probes) runs the one-at-a-time grid
checks of the accuracy suite: starting from a likelihood's current
numerical settings, it raises one control at a time (per-block
integration factors, P(k, z) grid refinements, lensing efficiency,
FAST-PT, the non-Limber controls), evaluates the data vector for each
trial, and restores the starting state after every one. It also builds
matched engine pairs for galaxy clustering (Limber versus non-Limber,
FKEM versus the low-rank SVD engine) and for the cluster blocks.
grid_scores then turns the trial vectors into per-control Delta chi^2
scores against the ordinary vector.

Why these tests exist, and how they work
----------------------------------------
Two silent failures matter here. A control that variants() fails to
restore would leak a raised setting into every later trial and into the
run itself. And an engine pair built with mismatched companion settings
would compare more than the engine. The tests therefore replace the
survey with two deterministic stand-ins (classes below): a fake
likelihood holding the P(k, z) grid attributes, and a fake compiled
interface that records every native setter value in a dictionary. The
"data vector" is simply that dictionary flattened into numbers, so any
control left un-restored, and any unmatched pair, changes an array the
test compares exactly. No CAMB and no compiled code run.

A failure points at variants() or grid_scores() in
survey_projections.py / survey_refinement.py. Run this file with
``python -m unittest shared_test_units.tests.test_survey_projections``.
"""

import unittest

import numpy as np

from shared_test_units.survey_projections import _refine_redshift_grid, variants
from shared_test_units.survey_refinement import grid_scores


class FakeLike:
    """A stand-in for a CAMB-backed survey likelihood object.

    It carries exactly the attributes variants() reads and writes: the
    numerical controls a real likelihood holds, the P(k, z) sample grids
    (z_interp_2D, log10k_interp_2D) whose lengths the grid refinements
    change, use_emulator = 0 with a provider (so the CAMB guard passes),
    and a refills counter in place of the expensive table refill that
    set_cosmo_related performs in a real run. It computes nothing.
    """

    def __init__(self):
        """Set the small grids and every pinned numerical control."""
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
        self.z_interp_2D = np.concatenate(
            (
                np.linspace(0.0, 5.0, 175, endpoint=False),
                np.linspace(5.0, 49.99, 35),
            )
        )
        self.log10k_interp_2D = np.array([-2.0, -1.0, 0.0])
        self.len_z_interp_2D = len(self.z_interp_2D)
        self.len_log10k_interp_2D = len(self.log10k_interp_2D)
        self.refills = 0

    def set_cosmo_related(self):
        """Count a table refill instead of performing one.

        In a real likelihood this call rebuilds the P(k, z) tables from
        the provider; the count lets a test assert how many refills a
        sequence of trials caused.
        """
        self.refills += 1


class FakeInterface:
    """A stand-in for the compiled CosmoLike interface module.

    The real interface exposes init_* setters that push numerical
    controls into the C code. This stand-in stores each setter's values
    in a plain dictionary and, through read_vector, exposes the whole
    dictionary (plus the likelihood's grid lengths) as the "data
    vector". Any control that variants() changes and fails to restore
    therefore changes the vector, which the tests compare exactly. No
    physics is imitated.
    """

    def __init__(self, like):
        """Start every native control at the fake likelihood's values.

        Arguments:
          like = FakeLike instance whose grid lengths enter the vector.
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
        """Store the global boost, the quadrature level and every local factor.

        The real setter scales the native table sizes by accuracy_boost,
        sets the global quadrature level, and applies one integration
        multiplier per data vector block; here all of them land in the
        state dictionary.
        """
        self.state["accuracy_boost"] = accuracy_boost
        self.state["integration_accuracy"] = integration_accuracy
        self.state.update(factors)

    def init_lensing_efficiency_refinement(self, refinement):
        """Store the lensing-efficiency grid factor (a positive integer)."""
        self.state["lensing_refinement"] = refinement

    def init_fastpt_refinement(self, refinement):
        """Store the FAST-PT output-grid factor (a positive integer)."""
        self.state["fastpt_refinement"] = refinement

    def init_nonlimber_accuracy_boost(self, nonlimber_boost):
        """Store the non-Limber radial interval factor."""
        self.state["nonlimber_boost"] = nonlimber_boost

    def init_nonlimber_tolerance(self, gg_tol, gs_tol):
        """Store both non-Limber early-exit thresholds (clustering, galaxy-shear)."""
        self.state["gg_tol"] = gg_tol
        self.state["gs_tol"] = gs_tol

    def init_lmax_nonlimber(self, lmax):
        """Store the non-Limber multipole cap (a positive integer)."""
        self.state["lmax_nonlimber"] = lmax

    def init_adopt_limber_gg(self, adopt_limber_gg):
        """Store the clustering Limber flag (zero or one)."""
        self.state["adopt_gg"] = adopt_limber_gg

    def init_adopt_limber_gs(self, adopt_limber_gs):
        """Store the galaxy-shear Limber flag (zero or one)."""
        self.state["adopt_gs"] = adopt_limber_gs

    def init_lowrank_nonlimber_gg(self, flag, nrank, lmax):
        """Store the gg engine choice (0 FKEM, 1 SVD), the SVD rank and its cap."""
        self.state["lowrank_flag"] = flag
        self.state["lowrank_rank"] = nrank
        self.state["lowrank_lmax"] = lmax

    def init_cluster_adopt_limber(self, adopt_limber_cc, adopt_limber_cg):
        """Store both cluster Limber flags (clustering cc, cluster-galaxy cg)."""
        self.state["adopt_cc"] = adopt_limber_cc
        self.state["adopt_cg"] = adopt_limber_cg

    def read_vector(self):
        """Flatten every native control and both grid lengths into one vector.

        The entries are the state dictionary's values in sorted key order
        plus the likelihood's grid lengths, so the "data vector" changes
        whenever any control or grid changes. This is what lets the tests
        prove restoration by comparing two vectors exactly.

        Returns:
          One float64 vector, one entry per control plus two grid lengths.
        """
        values = []
        for key in sorted(self.state):
            values.append(float(self.state[key]))
        values.append(float(self.like.len_z_interp_2D))
        values.append(float(self.like.len_log10k_interp_2D))
        return np.asarray(values)


class TestSurveyProjections(unittest.TestCase):
    """Drive variants() on the fake survey and check labels and restoration."""

    def test_redshift_refinement_nests_at_five(self):
        """Preserve the internal z=5 join and every original table node."""
        original = FakeLike().z_interp_2D
        for factor in (2, 4, 8):
            with self.subTest(factor=factor):
                refined = _refine_redshift_grid(grid=original, factor=factor)
                self.assertEqual(len(refined), 209 * factor + 1)
                self.assertEqual(refined[175 * factor], 5.0)
                self.assertEqual(refined[-1], 49.99)
                np.testing.assert_array_equal(refined[::factor], original)
                np.testing.assert_array_equal(
                    refined[:175 * factor],
                    np.linspace(0.0, 5.0, 175 * factor, endpoint=False),
                )
                np.testing.assert_array_equal(
                    refined[175 * factor:],
                    np.linspace(5.0, 49.99, 34 * factor + 1),
                )

    def test_redshift_refinement_rejects_three_join(self):
        """Refuse the CAMB-shaped z=3 grid as an internal table grid."""
        camb_grid = np.concatenate(
            (
                np.linspace(0.0, 3.0, 105, endpoint=False),
                np.linspace(3.0, 49.99, 35),
            )
        )
        with self.assertRaisesRegex(ValueError, "join at z=5"):
            _refine_redshift_grid(grid=camb_grid, factor=2)

    def test_variants_and_restoration(self):
        """Check the trial list, the engine pairs and the full restoration.

        For a shear plus clustering probe set, variants() must produce
        the ordinary vector, one trial per raised control (with its
        labeled key), the x4 and x8 grid trials, and labeled Limber/
        non-Limber and FKEM/SVD pairs for gg. Afterwards the interface
        vector must equal the starting vector exactly — nothing leaked —
        and the refill count must match the number of evaluations that
        rebuilt tables. grid_scores must then report one score per grid
        control.
        """
        like = FakeLike()
        ci = FakeInterface(like)
        start = ci.read_vector().copy()
        original_redshifts = like.z_interp_2D.copy()
        results = variants(like, ci, ci.read_vector, ("ss", "gg"))
        self.assertTrue(np.array_equal(results["ordinary"], start))
        self.assertIn("integration_accuracy_ss=2", results)
        self.assertIn("joint integration factors ss=2,gg=2", results)
        self.assertIn("pk_z_refinement=2", results)
        self.assertIn("pk_k_refinement=2", results)
        self.assertIn("grid:pk_z_refinement=4", results)
        self.assertIn("grid:pk_z_refinement=8", results)
        self.assertEqual(results["grid:pk_z_refinement=4"][-2], 837.0)
        self.assertEqual(results["grid:pk_z_refinement=8"][-2], 1673.0)
        self.assertIn("grid:integration_accuracy_ss=8", results)
        self.assertIn("grid:lensing_efficiency_refinement=8", results)
        self.assertTrue(any(key.startswith("gg:Limber;") for key in results))
        self.assertTrue(any(key.startswith("gg:non-Limber;") for key in results))
        self.assertTrue(any(key.startswith("gg:FKEM;") for key in results))
        self.assertTrue(any(key.startswith("gg:SVD;") for key in results))
        self.assertTrue(np.array_equal(ci.read_vector(), start))
        np.testing.assert_array_equal(like.z_interp_2D, original_redshifts)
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
        """Check that the cluster blocks get their own pairs and controls.

        With cluster probes active, variants() must build Limber pairs
        for cluster clustering (cc) and cluster-galaxy (cg), raise the
        cluster-count control (integration_accuracy_n), and include every
        cluster block in the x8 grid trials. A cluster block skipped here
        would never have its accuracy floor measured.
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
        """Check that an emulator-backed likelihood cannot run these trials.

        The grid checks are defined against a CAMB provider; a likelihood
        with use_emulator = 2 must be refused with an error naming the
        CAMB provider, because its grid controls mean different things and
        the resulting scores would be read as CAMB accuracy floors.
        """
        like = FakeLike()
        like.use_emulator = 2
        ci = FakeInterface(like)
        with self.assertRaisesRegex(ValueError, "CAMB provider"):
            variants(like, ci, ci.read_vector, ("gg",))

    def test_native_grid_limit_precedes_any_trial(self):
        """Check that an impossible trial is refused before any state changes.

        Starting from fastpt_refinement = 4, the x8 grid trial would
        exceed the native 1-16 limit of the C code. variants() must raise
        before running or changing anything: the vector is untouched and
        no refill happened. Failing mid-sequence would leave the
        interface in a half-raised state for the rest of the run.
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
