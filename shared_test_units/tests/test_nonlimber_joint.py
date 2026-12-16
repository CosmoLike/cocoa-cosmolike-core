"""Exercise the joint refinement's settings, points and scores without a model.

The settings come from small read-back dictionaries, the boundary points
from a fixed toy table and the scores from a three-block toy vector with a
diagonal precision. Run with
``python -m unittest shared_test_units.tests.test_nonlimber_joint``.
"""

import unittest

import numpy as np

from shared_test_units.nonlimber_joint import (
    DETAIL_CAPS,
    JointRefinement,
    REFERENCE_CAP,
    REFERENCE_LEVEL,
    block_masks,
    changed_blocks,
    check_unsplit_blocks,
    detail_pairs,
    edge_points,
    resolve_settings,
    setting_names,
    split_score,
    stored_names,
)


# A read-back of an MCMC setting: level 0, cap 225, radial boost 4.
MCMC = {
    "integration_accuracy": 0,
    "lmax_nonlimber": 225,
    "nonlimber_tolerance_gg": 0.001,
    "nonlimber_tolerance_gs": 0.0002,
    "nonlimber_accuracyboost": 4.0,
}


class FakeInterface:
    """A compiled interface that only reports three block sizes."""

    def sizes(self):
        """Return the block sizes 2, 3 and 1 (six entries)."""
        return [2, 3, 1]


class SettingsTest(unittest.TestCase):
    """The evaluated settings follow the read-back MCMC values."""

    def test_names_and_values(self):
        """The candidate is the read-back; the boosts are 1x and 2x the MCMC boost."""
        settings = resolve_settings(mcmc=MCMC)
        expected = ["b1_c225", "b1_c400", "b1_c500", "b1_c600", "b2_c400",
                    "b2_c600", "l7_b1_c225", "l7_b1_c400"]
        self.assertEqual(list(settings), expected)
        self.assertEqual(settings["b1_c225"], {"level": 0, "cap": 225, "gg_tol": 0.001,
                                               "gs_tol": 0.0002, "boost": 4.0})
        self.assertEqual(settings["b2_c600"]["boost"], 8.0)
        self.assertEqual(settings["l7_b1_c225"]["gg_tol"], 0.001)
        reference = settings[f"l{REFERENCE_LEVEL}_b1_c{REFERENCE_CAP}"]
        self.assertEqual(reference, {"level": REFERENCE_LEVEL, "cap": REFERENCE_CAP,
                                     "gg_tol": 0.0, "gs_tol": 0.0, "boost": 4.0})

    def test_roles_pairs_and_store(self):
        """Every role, detail pair and stored name is an evaluated setting."""
        settings = resolve_settings(mcmc=MCMC)
        names = setting_names(mcmc=MCMC)
        for name in names.values():
            self.assertIn(name, settings)
        for a, b in detail_pairs(mcmc=MCMC):
            self.assertIn(a, settings)
            self.assertIn(b, settings)
            self.assertEqual(settings[a]["level"], settings[b]["level"])
        self.assertEqual(stored_names(mcmc=MCMC), ("l7_b1_c225", "l7_b1_c400"))

    def test_cap_at_or_above_detail_caps_is_refused(self):
        """An MCMC cap that is not below every detail cap raises."""
        mcmc = dict(MCMC, lmax_nonlimber=DETAIL_CAPS[0])
        with self.assertRaises(ValueError):
            resolve_settings(mcmc=mcmc)


class BoundaryTest(unittest.TestCase):
    """The default boundary rule picks and moves the drawn points."""

    def test_largest_drawn_omegam(self):
        """Held points are skipped, ties keep the earlier row, the edge is the prior's."""
        info = {"params": {"omegam": {"prior": {"min": 0.2, "max": 0.475}}}}
        points = [
            {"omegam": 0.40, "ns": 0.96},
            {"omegam": 0.45, "ns": 0.95},
            {"omegam": 0.46, "ns": 0.97},
            {"omegam": 0.44, "ns": 0.98},
            {"omegam": 0.45, "ns": 0.99},
        ]
        held = np.array([False, False, True, False, False])
        boundary = edge_points(info=info, points=points, held=held)
        self.assertEqual([point["omegam"] for point in boundary], [0.473, 0.474, 0.475])
        # 0-based rows 1 and 4 (both 0.45, the earlier first), then row 3 (0.44)
        self.assertEqual([point["ns"] for point in boundary], [0.95, 0.99, 1.0399])
        self.assertEqual(points[1]["omegam"], 0.45)


class ScoreTest(unittest.TestCase):
    """The split scores add up and the block check names a stray block."""

    def setUp(self):
        """Build the masks of a three-block toy vector (ss 2, gs 3, gg 1)."""
        study = JointRefinement(project="toy", probe="3x2pt", space="real",
                                sizes_getter="sizes", blocks=("ss", "gs", "gg"),
                                split=("gs", "gg"), projection={})
        self.masks = block_masks(ci=FakeInterface(), study=study, n_data=6)
        self.precision = np.diag([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        self.precision[2, 5] = self.precision[5, 2] = 0.5

    def test_split_adds_up(self):
        """With the ss entries unchanged, full = gs + gg + cross."""
        difference = np.array([0.0, 0.0, 0.1, -0.2, 0.3, 0.4])
        split = {"gs": self.masks["gs"], "gg": self.masks["gg"]}
        score = split_score(difference=difference, precision=self.precision,
                            masks=split)
        self.assertAlmostEqual(score["full"],
                               score["gs"] + score["gg"] + score["cross"], places=14)
        self.assertAlmostEqual(score["cross"], 2.0 * 0.1 * 0.5 * 0.4, places=14)

    def test_stray_block_raises(self):
        """A detail pair that changes ss is refused; gs and gg are reported."""
        a = np.zeros(6)
        b = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
        results = {0: ({"x": a, "y": b}, {})}
        changed = check_unsplit_blocks(results=results, pairs=(("x", "y"),),
                                       masks=self.masks, split=("gs", "gg"))
        self.assertEqual(changed, ["gg"])
        b[0] = 1.0
        with self.assertRaises(AssertionError):
            check_unsplit_blocks(results=results, pairs=(("x", "y"),),
                                 masks=self.masks, split=("gs", "gg"))
        self.assertEqual(changed_blocks(results=results, pairs=(("x", "y"),),
                                        masks=self.masks), ["ss", "gg"])

    def test_wrong_sizes_raise(self):
        """Block sizes that do not add up to the vector length raise."""
        study = JointRefinement(project="toy", probe="3x2pt", space="real",
                                sizes_getter="sizes", blocks=("ss", "gs", "gg"),
                                split=("gs", "gg"), projection={})
        with self.assertRaises(AssertionError):
            block_masks(ci=FakeInterface(), study=study, n_data=7)


if __name__ == "__main__":
    unittest.main()
