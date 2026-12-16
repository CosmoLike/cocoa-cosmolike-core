"""Check the dominant projection allocation estimates without building a model.

The fixed dimensions come from the C accuracy ladder: six lens and four
source bins, 800/1600 exact multipoles, and one or two Gauss-Legendre panels.
The tests pin byte counts of the arrays that dominate the memory advice.
Run with ``python -m unittest shared_test_units.tests.test_projection_memory``.
"""

import unittest

from shared_test_units.projection_memory import estimate


def _native():
    """Build a resolved finer-setting dictionary for a small source-only test.

    Returns:
      Dictionary of the native controls the projection estimator reads.
    """
    return {
        "accuracyboost": 3.0,
        "adopt_limber_gg": 0,
        "adopt_limber_gs": 0,
        "integration_accuracy": 10,
        "integration_accuracy_gg": 4.0,
        "integration_accuracy_gs": 4.0,
        "integration_accuracy_ss": 4.0,
        "integration_accuracy_gk": 4.0,
        "integration_accuracy_ks": 4.0,
        "lensing_efficiency_refinement": 8,
        "lmax_nonlimber": 1600,
        "nonlimber_accuracyboost": 8.0,
        "nonlimber_lowrank_gg": 0,
    }


class TestProjectionMemory(unittest.TestCase):
    """Exact C array dimensions and optional branches control the estimate."""

    def test_finer_nonlimber_batches(self):
        """Pin the padded bytes of the two large full-cap Limber calls."""
        result = estimate(
            native=_native(),
            active=("ss", "gs", "gg"),
            nlens=6,
            nsource=4,
            nonlinear_bias=False,
        )
        self.assertEqual(result["scratch"]["gs_nonlimber_limber_batch"], 50332416640)
        self.assertEqual(result["scratch"]["gg_nonlimber_limber_batch"], 20132966656)
        self.assertEqual(result["persistent"]["gs_fkem_full_cap"], 8376832512)
        self.assertEqual(result["persistent"]["gg_fkem_full_cap"], 6282624384)
        self.assertGreater(
            result["scratch"]["gs_nonlimber_limber_batch"],
            result["scratch"]["gs_limber_table"],
        )

    def test_fourier_band_centers(self):
        """The temporary batch is sparse while the retained FFTLog tables are dense."""
        result = estimate(
            native=_native(),
            active=("gs",),
            nlens=6,
            nsource=4,
            nonlinear_bias=False,
            centers=[20.3, 20.6, 21.2, 2000.0],
        )
        # Only 20, 21 and 22 need the non-Limber correction.
        size = result["scratch"]["gs_nonlimber_limber_batch"]
        self.assertLess(size, result["scratch"]["gs_limber_table"])
        self.assertEqual(result["persistent"]["gs_fkem_full_cap"], 8376832512)

    def test_reference_grid_and_one_panel(self):
        """A lower ladder level and one lens panel reduce distinct axes."""
        native = _native()
        native["lmax_nonlimber"] = 800
        native["nonlimber_accuracyboost"] = 4.0
        native["lensing_efficiency_refinement"] = 4
        native["integration_accuracy_gs"] = 2.0
        native["integration_accuracy_gg"] = 2.0
        native["integration_accuracy_ss"] = 2.0
        result = estimate(
            native=native,
            active=("ss", "gs", "gg"),
            nlens=6,
            nsource=4,
            nonlinear_bias=False,
            panels=2,
        )
        self.assertEqual(result["scratch"]["gs_nonlimber_limber_batch"], 12583296640)
        self.assertEqual(result["persistent"]["gs_fkem_full_cap"], 2095360512)
        one_panel = estimate(
            native=native,
            active=("ss", "gs", "gg"),
            nlens=6,
            nsource=4,
            nonlinear_bias=False,
            panels=1,
        )
        self.assertLess(
            one_panel["scratch"]["gs_nonlimber_limber_batch"],
            result["scratch"]["gs_nonlimber_limber_batch"],
        )
        self.assertEqual(
            one_panel["persistent"]["gs_fkem_full_cap"],
            result["persistent"]["gs_fkem_full_cap"],
        )

    def test_one_loop_bias_and_limber_switch(self):
        """The bias table adds GG scratch, while Limber omits FKEM caches."""
        native = _native()
        plain = estimate(
            native=native,
            active=("gs", "gg"),
            nlens=6,
            nsource=4,
            nonlinear_bias=False,
        )
        biased = estimate(
            native=native,
            active=("gs", "gg"),
            nlens=6,
            nsource=4,
            nonlinear_bias=True,
        )
        self.assertGreater(
            biased["scratch"]["gg_nonlimber_limber_batch"],
            plain["scratch"]["gg_nonlimber_limber_batch"],
        )
        self.assertEqual(
            biased["scratch"]["gs_nonlimber_limber_batch"],
            plain["scratch"]["gs_nonlimber_limber_batch"],
        )
        native["adopt_limber_gg"] = 1
        native["adopt_limber_gs"] = 1
        limber = estimate(
            native=native,
            active=("gs", "gg"),
            nlens=6,
            nsource=4,
            nonlinear_bias=False,
        )
        self.assertNotIn("gg_fkem_full_cap", limber["persistent"])
        self.assertNotIn("gs_fkem_full_cap", limber["persistent"])
        self.assertNotIn("gs_nonlimber_limber_batch", limber["scratch"])

    def test_lowrank_uses_its_own_cap_and_pools(self):
        """The low-rank path must not report the standard FKEM allocation."""
        native = _native()
        native["nonlimber_lowrank_gg"] = 1
        native["nonlimber_lowrank_rank"] = 5
        native["nonlimber_lowrank_lmax"] = 225
        result = estimate(
            native=native,
            active=("gg",),
            nlens=6,
            nsource=0,
            nonlinear_bias=False,
        )
        self.assertIn("gg_lowrank_pools_upper", result["persistent"])
        self.assertIn("gg_lowrank_limber_batch", result["scratch"])
        self.assertNotIn("gg_fkem_full_cap", result["persistent"])
        self.assertNotIn("gg_nonlimber_limber_batch", result["scratch"])
        self.assertEqual(result["scratch"]["gg_lowrank_limber_batch"], 2831198656)

    def test_shell_tables_and_extra_probes(self):
        """Persistent lensing samples and CMB cross probes use their own axes."""
        native = _native()
        result = estimate(
            native=native,
            active=("ss", "gk", "ks", "kk"),
            nlens=6,
            nsource=4,
            nonlinear_bias=False,
        )
        self.assertGreater(result["persistent"]["source_lensing_trapezoids"], 0)
        self.assertGreater(result["persistent"]["lens_lensing_trapezoids"], 0)
        self.assertGreater(result["scratch"]["gk_limber_table"], 0)
        self.assertGreater(result["scratch"]["ks_limber_table"], 0)
        self.assertNotIn("gs_nonlimber_limber_batch", result["scratch"])

    def test_requires_resolved_controls(self):
        """A missing per-probe multiplier cannot silently become the C default."""
        native = _native()
        del native["integration_accuracy_gs"]
        with self.assertRaisesRegex(ValueError, "integration_accuracy_gs"):
            estimate(
                native=native,
                active=("gs",),
                nlens=6,
                nsource=4,
                nonlinear_bias=False,
            )


if __name__ == "__main__":
    unittest.main()
