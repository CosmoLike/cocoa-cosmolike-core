"""Bind independent covariance-kernel checks to a survey's C interface.

How to read this module
-----------------------

Read ``build_halo`` for mass-integrated halo moments, ``build_perturbation``
for connected non-Gaussian tree terms, ``build_primitives`` for Gaussian
pairings and angular projection, and ``build_ssc`` for modes wider than the
survey. Each factory returns tests that a project module exposes to pytest;
its local reference calculation is compared with the compiled C kernel.
The halo group is deliberately slower and uses ``COCOA_HALO_SLOW=1``.

Glossary: a covariance measures how two observables fluctuate together.
Gaussian covariance comes from pairings of two-point spectra. Connected
non-Gaussian (cNG) terms measure correlations those pairings omit. Halo
moments integrate halo abundance and profiles over mass. Super-sample
covariance (SSC) measures the response to density modes beyond the footprint.
``ctypes`` declares C function signatures and passes NumPy array addresses;
the Python arrays must stay alive until each C call returns.

With Cocoa's Python environment active, from Cocoa run a focused example::

  python -m pytest -q \
    projects/lsst_y1/tests/covariance/test_covariance_primitives.py \
    -k connected_blocks
"""

import os
from pathlib import Path
import unittest
import ctypes

import numpy as np
import pytest

from ..worker_process import omp_max_threads
from .. import assert_aborts
from . import preserve_omp_threads, reference


# Check halo integrals and their contributions to the non-Gaussian covariance.
#
# The halo moments I11(k) and the five pair moments (halo_inputs.py
# explains them) are mass integrals of the halo abundance, bias and
# profile; halo_moments_cov computes them in C. The physical sigma,
# multiplicity, bias, concentration and profile samples are shared inputs
# from public core readers. The NumPy reference performs its own
# quadrature construction and moment contraction. These tests do not
# independently calibrate the halo fits or a massive-neutrino response.
# Wavenumbers are in units of H0/c: k [h/Mpc] times c/H0 = 2997.92458
# Mpc/h.


# The halo checks are the fleet's opt-in tier (dozens of full mass
# integrations): they run only when COCOA_HALO_SLOW=1 is set, the
# same flag the halo-model suites of every project read.
RUN_SLOW = "1" == os.environ.get("COCOA_HALO_SLOW", "0")


def rows(array):
    """Return C row pointers for live, possibly padded NumPy storage."""
    pointer = ctypes.POINTER(ctypes.c_double)
    output = (pointer*len(array))()
    for row in range(len(array)):
        output[row] = array[row].ctypes.data_as(pointer)
    return output


def power(k):
    """A regular linear test spectrum with a turnover near k=1.

    Arguments:
      k = wavenumber (arbitrary units).

    Returns:
      k/(1 + k^2)^2.
    """
    return k/(1+k*k)**2


def build_halo(
    ci,  # compiled survey interface
    setup,  # project input helpers
):
    """Bind the halo checks to one survey.

    Arguments:
      ci = compiled survey interface.
      setup = two-bin test input helpers bound to this project.

    Returns:
      tuple, in positional order:
        1. HaloCovariance
        2. NonGaussianCovariance
    """
    # These mass integrals are slow enough to be an explicit test tier;
    # ordinary covariance preflights keep the faster kernel checks available.
    @unittest.skipUnless(
        RUN_SLOW,
        "slow halo covariance checks; set "
        "COCOA_HALO_SLOW=1 to run",
    )
    class HaloCovariance(unittest.TestCase):
        """Check all five moments, low-mass completion and high-k convergence."""

        @classmethod
        def setUpClass(cls):
            """Initialize the pinned massless input and explicitly selected library."""
            import tempfile
            from cosmolike_notebook_utils import covariance as cov

            temporary = tempfile.TemporaryDirectory(prefix="cocoa_covariance_")
            cls.addClassCleanup(temporary.cleanup)
            directory = Path(temporary.name)
            setup.create_inputs(directory=directory/"inputs")
            cls.ci = ci
            cls.reference = reference
            cls.configuration = setup.initialize(ci=ci, directory=directory/"inputs")
            from . import inputs_and_svd as adapter
            cls.inputs = adapter.HaloInputs(
                project_library=ci.__file__,
                covariance_library=ci.__file__,
            )
            cls.original_threads = omp_max_threads(cls.inputs.core)
            # three scale factors and seven wavenumbers, 0 to 300 h/Mpc,
            # converted to H0/c units; every scale factor uses the same row
            cls.a = np.array([
                0.35,
                0.7,
                0.95,
            ])
            wave = np.array([
                0.,
                0.01,
                0.1,
                1.,
                10.,
                100.,
                300.,
            ])*2997.92458
            cls.k = np.tile(wave, (len(cls.a), 1))
            cls.edges = cov.halo_mass_edges()

        @classmethod
        def tearDownClass(cls):
            """Restore the caller's OpenMP setting after the reproducibility sweep."""
            cls.ci.set_omp_threads(cls.original_threads)

        def test_public_notebook_halo_components(self):
            """Public owned arrays preserve moments and assemble finite responses.

            The C moment sums already have an independent NumPy oracle below.
            This check exercises the C++ shapes and the shared Python batching,
            including finite-difference responses and all angular halo terms.
            """
            from cosmolike_notebook_utils import covariance as cov

            # The notebook wrapper must preserve the C moment arrays exactly
            # before any finite-difference response or angular contraction.
            single, moments = self.inputs.compute(
                a=self.a,
                k=self.k,
                edges=self.edges,
                nquad=64,
            )
            public = self.ci.covariance_halo_moments(
                a=self.a,
                k=self.k,
                lnm_edges=self.edges,
                nquad=64,
            )
            np.testing.assert_array_equal(x=public[0], y=single)
            np.testing.assert_array_equal(x=public[1], y=moments)

            # Raising only the integration boost probes numerical stability
            # of the halo power response on the same scale-factor/k grid.
            response = cov.halo_power_response(
                interface=self.ci,
                a=self.a,
                k=self.k[:, 1:4],
                lnm_edges=self.edges,
                accuracy_boost=1,
                mnu=0.0,
            )
            refined = cov.halo_power_response(
                interface=self.ci,
                a=self.a,
                k=self.k[:, 1:4],
                lnm_edges=self.edges,
                accuracy_boost=2,
                mnu=0.0,
            )
            self.assertEqual(response.shape, (3, 3))
            self.assertTrue(np.all(np.isfinite(response)))
            np.testing.assert_allclose(
                actual=response,
                desired=refined,
                rtol=5.e-4,
            )

            # Five halo terms across six ordered k pairs are the ingredients
            # of the connected non-Gaussian covariance for three k nodes.
            trispectrum = cov.halo_trispectrum(
                interface=self.ci,
                a=0.7,
                k=self.k[1, 1:4],
                lnm_edges=self.edges,
                accuracy_boost=1,
                mnu=0.0,
            )
            self.assertEqual(trispectrum["terms"].shape, (5, 6))
            self.assertTrue(np.all(np.isfinite(trispectrum["terms"])))
            with self.assertRaises(ValueError):
                cov.halo_power_response(
                    interface=self.ci,
                    a=self.a,
                    k=self.k[:, 1:4],
                    lnm_edges=self.edges,
                    accuracy_boost=1,
                    mnu=0.06,
                )

        def test_power_vector_and_matrix_axes(self):
            """A singleton matrix axis stays a matrix; a vector stays 1D."""
            # The wrapper must preserve each input axis, including singleton dimensions.
            wave = self.k[1, 1:4].copy()
            vector = self.ci.covariance_power(
                a=0.7,
                k=wave,
                linear=True,
            )
            self.assertEqual(vector.shape, (3,))
            for grid in (wave[None, :], wave[:, None]):
                matrix = self.ci.covariance_power(
                    a=0.7,
                    k=grid,
                    linear=True,
                )
                self.assertEqual(matrix.shape, grid.shape)
                np.testing.assert_array_equal(matrix.ravel(), vector)

        def test_i11_only_batches_preserve_mass_sums(self):
            """Omitting pair moments preserves I11, including zero k and SIMD tails.

            Response derivatives need nearby one-profile integrals only. Grouping
            redshifts or wavenumbers must preserve their mass sums and unresolved
            low-mass completion, regardless of which worker computes a row.
            .view(np.uint64) compares the 64-bit patterns: bitwise equality.
            """

            # The full I11 result at one thread is the bitwise reference for truncated
            # wavenumber batches.
            self.ci.set_omp_threads(1)
            expected, unused = self.ci.covariance_halo_moments(
                a=self.a,
                k=self.k,
                lnm_edges=self.edges,
                nquad=64,
            )

            # Changing both thread count and requested width checks batching without
            # pair-moment work.
            for threads in (
                1,
                2,
                4,
                8,
            ):
                self.ci.set_omp_threads(threads)
                for count in (
                    1,
                    2,
                    3,
                    7,
                ):
                    actual, omitted = self.ci.covariance_halo_moments(
                        a=self.a,
                        k=self.k[:, :count].copy(),
                        lnm_edges=self.edges,
                        nquad=64,
                        pair_moments=False,
                    )
                    self.assertIsNone(omitted)
                    self.assertFalse(np.shares_memory(actual, self.k))
                    np.testing.assert_array_equal(
                        x=actual.view(np.uint64),
                        y=expected[:, :count].view(np.uint64),
                    )

        def test_response_endpoint_batching(self):
            """The two derivative endpoints match separate three-point requests.

            The central I11 value is not used by a centered logarithmic slope.
            Compare retained endpoints after grouping them by redshift against
            independent calls with a repeated redshift for each wavenumber.
            """

            # Build independent three-point calls before comparing batched derivative
            # endpoints.
            shift = np.exp(np.array([
                -0.01,
                0.0,
                0.01,
            ]))
            expected = np.empty((
                len(self.a),
                6,
                2,
            ))
            self.ci.set_omp_threads(1)
            for row, a in enumerate(self.a):
                shifted = self.k[row, 1:, None]*shift
                single, unused = self.ci.covariance_halo_moments(
                    a=np.full(6, a),
                    k=shifted,
                    lnm_edges=self.edges,
                    nquad=64,
                )
                expected[row] = single[:, [0, 2]]

            # The grouped call omits the unused central point and must preserve endpoint
            # bits.
            endpoints = self.k[:, 1:, None]*shift[[0, 2]]
            for threads in (
                1,
                2,
                4,
                8,
            ):
                self.ci.set_omp_threads(threads)
                actual, unused = self.ci.covariance_halo_moments(
                    a=self.a,
                    k=endpoints.reshape(len(self.a), -1),
                    lnm_edges=self.edges,
                    nquad=64,
                    pair_moments=False,
                )
                np.testing.assert_array_equal(
                    x=actual.reshape(expected.shape).view(np.uint64),
                    y=expected.view(np.uint64),
                )

        def test_log_power_tree_uses_the_same_pairs(self):
            """An odd last pair must give the same three angular averages."""
            # One grid for both paths isolates the row lookup and the
            # two-pair contraction from the choice of angular quadrature.
            api = self.ci.covariance
            k = np.array([[1., 2., 3.], [1., 4., 8.]])
            corner = np.linspace(0.05, 1.95, 17)
            weight = np.full(corner.size, 1.0 / corner.size)
            logk = np.log10(np.sqrt(
                (k[0] - k[1])[:, None]**2 + (2*k[0]*k[1])[:, None]*corner
            ))
            for a, shift in ((0.4, -0.5), (0.9, 0.2)):
                pairs = dict(
                    k=k, pk=api.covariance_power(a=a, k=k, linear=True),
                    corner=corner, weight=weight,
                )
                power = api.covariance_power_logk(a=a, log10k=logk, shift=shift)
                expected = api.covariance_tree_averages(**pairs, ps=power)
                for threads in (1, 4):
                    self.ci.set_omp_threads(threads)
                    actual = api.covariance_tree_averages_logk(
                        **pairs, a=a, log10s=logk, shift=shift,
                    )
                    np.testing.assert_array_equal(
                        expected.view(np.uint64), actual.view(np.uint64)
                    )

        def ratio_tree_case(self):
            """Return an odd upper triangle and odd angular rule on a log grid."""
            from cosmolike_notebook_utils.covariance.survey import _tree_ratio_geometry

            modes = 3000.0*np.exp(0.2*np.arange(5))
            first, second = np.triu_indices(5)  # 15 pairs, including K=Q
            k = np.ascontiguousarray([modes[first], modes[second]])
            corner = np.array([1.e-6, 0.05, 0.25, 0.75, 1.25, 1.75, 2.0])
            weight = np.full(corner.size, 1.0/corner.size)
            relative, geometry = _tree_ratio_geometry(modes-0.5, corner)
            magnitude = np.sqrt((k[0]-k[1])[:, None]**2
                                +2.0*(k[0]*k[1])[:, None]*corner)
            log10s = np.log10(magnitude)
            inputs = dict(
                k=k,
                pk=self.ci.covariance.covariance_power(a=0.7, k=k, linear=True),
                corner=corner,
                weight=weight,
            )
            return inputs, log10s, relative, geometry

        def test_ratio_tree_geometry_and_absolute_reader(self):
            """The equal, nearly opposite limit and general log reader agree."""
            inputs, log10s, relative, geometry = self.ratio_tree_case()
            corner = inputs["corner"]
            np.testing.assert_allclose(relative[0, 0],
                                       0.5*np.log10(2.0*corner[0]), rtol=1.e-14)
            np.testing.assert_allclose(geometry[2][0, 0],
                                       13.0/14.0-5.0*corner[0]/7.0, rtol=1.e-14)
            np.testing.assert_allclose(
                relative, np.log10(np.sqrt(
                    (geometry[0][:, None]-1.0)**2
                    +2.0*geometry[0][:, None]*corner,
                )), rtol=1.e-12, atol=1.e-12,
            )
            api = self.ci.covariance
            ps = api.covariance_power_logk(a=0.7, log10k=log10s, shift=0.0)
            expected = api.covariance_tree_averages(**inputs, ps=ps)
            actual = api.covariance_tree_averages_logk(
                **inputs, a=0.7, log10s=log10s, shift=0.0,
            )
            np.testing.assert_array_equal(expected.view(np.uint64),
                                          actual.view(np.uint64))

        def test_ratio_tree_binding_matches_absolute_reader(self):
            """Relative rows and cached F2 geometry preserve all odd-pair tails."""
            api = self.ci.covariance
            ratio_reader = getattr(api, "covariance_tree_averages_ratio", None)
            if ratio_reader is None:
                self.skipTest("this production binding has no ratio reader")
            inputs, log10s, relative, geometry = self.ratio_tree_case()
            expected = api.covariance_tree_averages_logk(
                **inputs, a=0.7, log10s=log10s, shift=0.0,
            )
            for cached in (None, geometry):
                actual = ratio_reader(
                    **inputs, a=0.7, log10s=relative, shift=0.0,
                    ratio_geometry=cached,
                )
                np.testing.assert_allclose(actual, expected,
                                           rtol=1.e-10, atol=1.e-12)

        def test_ratio_tree_batch_is_bitwise_single_shell(self):
            """Distinct shell spectra, odd pair groups and partial batches."""
            from cosmolike_notebook_utils.covariance.survey import _tree_ratio_geometry

            api = self.ci.covariance
            batch_reader = getattr(api, "covariance_tree_averages_ratio_batch", None)
            if batch_reader is None:
                self.skipTest("this production binding has no batched ratio reader")

            # Each shell owns a different physical scale and redshift.
            # Both angle and mode counts exercise SIMD tails, including
            # one-mode (one-pair) input and large Q/K ratios.
            corner = np.array([1.e-6, 0.05, 0.25, 0.75, 1.25, 1.75, 2.0])
            weight = np.full(corner.size, 1.0/corner.size)
            a = np.linspace(0.35, 0.95, 8)
            distance = np.geomspace(0.2, 1.1, len(a))
            for nk in (1, 5, 9):
                modes = 200.0*np.exp(1.2*np.arange(max(2, nk)))
                log10s, geometry = _tree_ratio_geometry(modes-0.5, corner)
                log10s = log10s[:nk].copy()
                geometry = tuple(array[:nk].copy() for array in geometry)
                wave = np.ascontiguousarray(modes[None, :nk]/distance[:, None])
                linear = np.stack([
                    api.covariance_power(a=shell, k=k, linear=True)
                    for shell, k in zip(a, wave)
                ])
                first, second = np.triu_indices(nk)
                for shift in (0.0, -0.17):
                    shared = dict(
                        corner=corner, weight=weight, log10s=log10s,
                        shift=shift, ratio_geometry=geometry,
                    )
                    self.ci.set_omp_threads(1)
                    expected = np.stack([
                        api.covariance_tree_averages_ratio(
                            a=shell,
                            k=np.array([k[first], k[second]]),
                            pk=np.array([p[first], p[second]]),
                            **shared,
                        )
                        for shell, k, p in zip(a, wave, linear)
                    ])
                    for threads in (1, 4, 8):
                        self.ci.set_omp_threads(threads)
                        for nshell in (1, 3, 8):
                            actual = batch_reader(
                                a=a[:nshell], k=wave[:nshell], pk=linear[:nshell],
                                **shared,
                            )
                            self.assertEqual(actual.shape, expected[:nshell].shape)
                            np.testing.assert_array_equal(
                                actual.view(np.uint64),
                                expected[:nshell].view(np.uint64),
                            )

        def test_ratio_tree_shift_and_group_order(self):
            """Check the compact power cells and the original pair ordering."""
            api = self.ci.covariance
            read = getattr(api, "covariance_tree_averages_ratio", None)
            if read is None:
                self.skipTest("This production binding has no ratio reader")
            inputs, log10s, relative, geometry = self.ratio_tree_case()

            # The large shifts exercise continuation beyond the supplied
            # power grid. The unshifted call uses interior interpolation.
            # Use the absolute power reader as an independent check on AvgP.
            for shift in (-6.0, 0.0, 4.0):
                ps = api.covariance_power_logk(a=0.7, log10k=log10s, shift=shift)
                expected = ps @ inputs["weight"]
                first = None
                for threads in (1, 4, 8):
                    self.ci.set_omp_threads(threads)
                    current = read(
                        **inputs, a=0.7, log10s=relative, shift=shift,
                        ratio_geometry=geometry,
                    )
                    np.testing.assert_allclose(current[0], expected, rtol=2.e-13, atol=0.)
                    if first is None:
                        first = current.copy()
                    else:
                        # Each pair sums nodes in the same order under
                        # every schedule, even in groups with <4 lanes.
                        np.testing.assert_array_equal(
                            current.view(np.uint64), first.view(np.uint64),
                        )

        def test_native_log_power_rejects_invalid_scale(self):
            """Direct C callers must stop before looking up an invalid shell."""
            power_rows = self.inputs.core.linear_power_logk_rows_cov
            row_pointer = ctypes.POINTER(ctypes.POINTER(ctypes.c_double))
            power_rows.argtypes = [
                ctypes.c_double, ctypes.c_int, ctypes.c_int,
                row_pointer, ctypes.c_double, row_pointer,
            ]
            power_rows.restype = None
            logk = np.zeros((1, 1))
            output = np.empty_like(logk)
            self.ci.set_omp_threads(1)
            power_rows(0.7, 1, 1, rows(logk), 0., rows(output))
            self.assertTrue(np.isfinite(output[0, 0]))
            for a, shift in ((1., 0.), (np.nan, 0.), (0.7, np.inf)):
                with self.subTest(a=a, shift=shift):
                    assert_aborts(lambda: power_rows(
                        a, 1, 1, rows(logk), shift, rows(output),
                    ), "a_min <= a < 1 and a finite log shift")

        def test_power_row_batch(self):
            """Batched reads preserve serial interpolation bits at every thread count."""

            # The flat power-table read is the reference for two-dimensional row
            # batches.
            wave = np.geomspace(
                0.001,
                1.e6,
                39,
            ).reshape(3, 13)
            for linear in (True, False):
                expected = self.ci.covariance_power(
                    a=0.7,
                    k=wave.ravel(),
                    linear=linear,
                ).reshape(wave.shape)

                # Both linear and nonlinear spectra must survive reshaping and OpenMP
                # scheduling unchanged.
                for threads in (
                    1,
                    2,
                    4,
                    8,
                ):
                    self.ci.set_omp_threads(threads)
                    actual = self.ci.covariance_power(
                        a=0.7,
                        k=wave,
                        linear=linear,
                    )
                    np.testing.assert_array_equal(
                        actual.view(np.uint64),
                        expected.view(np.uint64),
                    )

        def test_independent_mass_contraction(self):
            """Use NumPy GL nodes and independent sums of supplied physical samples."""
            # Split the first panel to request ordinary finite integrals.
            # This retains the strict contraction test across the deep domain;
            # Wynn extrapolation has a separate convergence test below.
            midpoint = (self.edges[0]+self.edges[1])/2
            edges = np.sort(np.append(self.edges, midpoint))
            actual = self.inputs.compute(
                a=self.a,
                k=self.k,
                edges=edges,
                nquad=64,
            )
            samples = self.inputs.sample(
                a=self.a,
                k=self.k,
                edges=edges,
                nquad=64,
            )
            expected = self.reference.moments(**samples)
            for measured, reference in zip(actual, expected):
                np.testing.assert_allclose(
                    measured,
                    reference,
                    rtol=2.e-11,
                )

        def test_wynn_tail_against_resolved_integral(self):
            """Check extrapolation against deep finite sums, including zero k.

            The control uses 256 nodes in every panel and the existing additive
            completion. The default has 32-node tail panels and Wynn followed
            by a small residual completion. These are different numerical
            methods, so compare their convergence instead of demanding bits.
            """
            midpoint = (self.edges[0]+self.edges[1])/2
            edges = np.sort(np.append(self.edges, midpoint))
            expected = self.inputs.compute(
                a=self.a,
                k=self.k,
                edges=edges,
                nquad=256,
            )
            for nquad in (
                96,
                128,
                256,
            ):
                actual = self.inputs.compute(
                    a=self.a,
                    k=self.k,
                    edges=self.edges,
                    nquad=nquad,
                )
                np.testing.assert_allclose(
                    actual[0][:, 0],
                    1,
                    rtol=0,
                    atol=4.e-15,
                )
                # At k <= 10 h/Mpc the normal mass quadrature is converged.
                # The existing high-k test separately refines oscillatory NFW
                # profiles with 512/1024 nodes, leaving its tolerance intact.
                np.testing.assert_allclose(
                    actual[0][:, :5],
                    expected[0][:, :5],
                    rtol=1.e-6,
                    atol=0,
                )
                # Hold the upper quadrature fixed when checking the cheap
                # tail's effect on pair moments. Otherwise differences in the
                # resolved halo quadrature would obscure this test's purpose.
                finite = self.inputs.compute(
                    a=self.a,
                    k=self.k,
                    edges=edges,
                    nquad=nquad,
                )
                np.testing.assert_allclose(
                    actual[1],
                    finite[1],
                    rtol=2.e-11,
                    atol=0,
                )

        def test_unresolved_mass_and_diagonal_identity(self):
            """I11(0)=1 and the two I13 orderings agree for identical wavenumbers."""

            # Move the lower mass edge to test whether unresolved low-mass completion
            # keeps I11 at unity.
            for minimum in (
                1.e6,
                1.e9,
                1.e11,
            ):
                edges = np.linspace(
                    np.log(minimum),
                    np.log(1.e17),
                    9,
                )
                single, moments = self.inputs.compute(
                    a=self.a,
                    k=self.k,
                    edges=edges,
                    nquad=128,
                )
                np.testing.assert_allclose(
                    single[:, 0],
                    1.0,
                    rtol=0,
                    atol=4.e-15,
                )

                # For equal wavenumbers, swapping the I13 roles must return the same
                # moment.
                pair = 0
                for first in range(self.k.shape[1]):
                    for second in range(first, self.k.shape[1]):
                        if first == second:
                            np.testing.assert_array_equal(
                                moments[2, :, pair],
                                moments[3, :, pair],
                            )
                        pair += 1

        def test_mass_refinement_at_large_wavenumber(self):
            """Resolve profile oscillations through 300 h/Mpc before choosing a rule."""
            # A high-k comparison isolates the mass quadrature error from the power table.
            coarse = self.inputs.compute(
                a=self.a,
                k=self.k,
                edges=self.edges,
                nquad=512,
            )
            fine = self.inputs.compute(
                a=self.a,
                k=self.k,
                edges=self.edges,
                nquad=1024,
            )
            for first, second in zip(coarse, fine):
                relative = np.max(np.abs(first/second-1))
                print(f"  halo moment mass refinement: {relative:.9e}", flush=True)
                self.assertLess(relative, 1.e-6)

        def test_reference_length_dimensions(self):
            """Shared samples preserve each moment's dimension under length conversion."""
            samples = self.inputs.sample(
                a=self.a,
                k=self.k,
                edges=self.edges,
                nquad=64,
            )
            original = self.reference.moments(**samples)
            # c/H0 in Mpc for h = 0.7 (2997.92458/0.7): a change of length unit
            # divides the densities by scale^3 and multiplies the moments by
            # scale to their length powers 3, 3, 6, 6, 9
            scale = 4282.7494
            converted = dict(samples)
            converted["number_density"] = samples["number_density"]/scale**3
            converted["rho_cb"] = samples["rho_cb"]/scale**3
            result = self.reference.moments(**converted)
            np.testing.assert_allclose(
                original[0],
                result[0],
                rtol=1.e-13,
            )
            for role, exponent in enumerate((
                3,
                3,
                6,
                6,
                9,
            )):
                np.testing.assert_allclose(
                    original[1][role],
                    result[1][role]/scale**exponent,
                    rtol=1.e-13,
                )

        def test_small_batches_match_shared_tables(self):
            """Small k batches retain the corresponding complete-table moments.

            These small calls expose loops with too few outer iterations for
            eight workers. One, two and three k rows exercise different mass
            partitions, including an uneven split among workers. Every mass
            sum and the completion at zero wavenumber must stay bitwise equal.
            """
            self.ci.set_omp_threads(1)
            single, moments = self.inputs.compute(
                a=self.a,
                k=self.k,
                edges=self.edges,
                nquad=128,
            )
            # the pair order of the moments: (first, second) runs over the
            # upper triangle of the k grid, diagonal included
            first, second = np.triu_indices(n=self.k.shape[1])
            for threads in (
                1,
                2,
                4,
                8,
            ):
                self.ci.set_omp_threads(threads)
                for nk in (
                    1,
                    2,
                    3,
                ):
                    selected_pairs = np.flatnonzero(a=(first < nk) & (second < nk))
                    for row in range(len(self.a)):
                        actual_single, actual_moments = self.inputs.compute(
                            a=self.a[row:row+1],
                            k=self.k[row:row+1, :nk],
                            edges=self.edges,
                            nquad=128,
                        )
                        expected_single = single[row:row+1, :nk]
                        expected_moments = moments[:, row:row+1, selected_pairs]
                        np.testing.assert_array_equal(
                            x=actual_single.view(np.uint64),
                            y=expected_single.view(np.uint64),
                        )
                        np.testing.assert_array_equal(
                            x=actual_moments.view(np.uint64),
                            y=expected_moments.view(np.uint64),
                        )

        def test_repeated_threads_and_state_refresh(self):
            """Repeat complete builds at 1/4/8 threads; no static covariance state."""

            # Cycle team sizes before changing inputs to expose static or
            # thread-local state left from an earlier call.
            original = None
            for threads in (
                1,
                4,
                8,
                1,
                8,
            ):
                self.ci.set_omp_threads(threads)
                actual = self.inputs.compute(
                    a=self.a,
                    k=self.k,
                    edges=self.edges,
                    nquad=128,
                )
                if original is None:
                    original = actual
                for measured, reference in zip(actual, original):
                    np.testing.assert_array_equal(measured, reference)

            # A changed scale factor must alter moments; restoring the original must
            # recover exact bits.
            changed = self.inputs.compute(
                a=self.a*0.99,
                k=self.k,
                edges=self.edges,
                nquad=128,
            )
            self.assertFalse(np.array_equal(changed[1], original[1]))
            restored = self.inputs.compute(
                a=self.a,
                k=self.k,
                edges=self.edges,
                nquad=128,
            )
            for measured, reference in zip(restored, original):
                np.testing.assert_array_equal(measured, reference)


    # Validate halo response conventions and the five trispectrum partitions.
    #
    # Two C routines of cosmolike/covariances/nongaussian_cov.c are checked:
    #
    #   halo_trispectrum_cov: the connected matter trispectrum T(k, q) (the
    #     four-point function the non-Gaussian covariance needs) as five
    #     halo-model terms, by how the four density legs (k, -k, q, -q) are
    #     shared among halos: one halo (T_1h), two halos as 1+3 (T_13) or 2+2
    #     (T_22), three halos (T_3h) and four halos (T_4h, the tree-level
    #     perturbation-theory term);
    #   halo_response_cov: the response D = dP/d(delta_b) of the power spectrum
    #     to a long-wavelength background density mode delta_b, which the
    #     super-sample covariance (SSC) needs; growth and dilation are the
    #     coefficients of D = (growth - dilation x slope) P_2h + I12.
    #
    # Independent checks use explicit labelled halo partitions and EdS
    # (Einstein-de Sitter perturbation theory) Wick diagrams. The response test
    # differentiates a specified halo-power model; it does not certify that
    # model's nonlinear calibration. The C routines are called through ctypes
    # (argtypes and restype declare their C signatures).


    class NonGaussianCovariance(unittest.TestCase):
        """Check assembly independently of the mass and angular integrators."""

        @classmethod
        def setUpClass(cls):
            """Load the repository references and project C symbols.

            Declares halo_response_cov(n, growth, dilation, fractional,
            inputs[][], output[][]) and halo_trispectrum_cov(n, pk[][],
            i11[][], moments[][], tree[][], output[][]), and saves the
            caller's OpenMP thread count.
            """
            # Bind the C pointer shapes once so later halo comparisons test values, not calling conventions.
            cls.reference = reference
            cls.library = ctypes.CDLL(ci.__file__)
            integer = ctypes.c_int
            real = ctypes.c_double
            pointer = ctypes.POINTER(ctypes.POINTER(real))
            cls.library.halo_response_cov.argtypes = [
                integer,
                real,
                real,
                integer,
                pointer,
                pointer,
            ]
            cls.library.halo_response_cov.restype = None
            cls.library.halo_trispectrum_cov.argtypes = [integer]+[pointer]*5
            cls.library.halo_trispectrum_cov.restype = None
            cls.library.omp_set_num_threads.argtypes = [integer]
            cls.library.omp_set_num_threads.restype = None
            cls.original_threads = omp_max_threads(cls.library)

        @classmethod
        def tearDownClass(cls):
            """Restore the caller's thread setting after repeated evaluations."""
            cls.library.omp_set_num_threads(cls.original_threads)

        def response(
            self,
            inputs,  # rows of linear and target power, I11, I02, I12 and log slope
            growth,  # growth coefficient in the power response
            dilation,  # dilation coefficient in the power response
            fractional,  # True rescales the halo response to the target power
        ):
            """Call the C response builder and check padded output canaries.

            The output gets three extra NaN columns (canaries) the C code
            must not touch.

            Arguments:
              inputs           = six rows [P_lin, P_target, I11, I02, I12, slope], slope =
                                 dlnP/dlnk.
              growth, dilation = the response coefficients.
              fractional       = True rescales the halo response to P_target.

            Returns:
              array [2, n]: P_halo and the response D.
            """
            count = inputs.shape[1]
            output = np.full((2, count+3), np.nan)
            self.library.halo_response_cov(
                count,
                growth,
                dilation,
                int(fractional),
                rows(inputs),
                rows(output),
            )
            self.assertTrue(np.all(np.isnan(output[:, count:])))
            return output[:, :count].copy()

        def trispectrum(
            self,
            pk,  # linear powers at K and Q [2, n]
            i11,  # I11 halo moments at K and Q [2, n]
            moments,  # I02, I12, two I13 permutations and I04 [5, n]
            tree,  # angle-averaged tree power, bispectrum and trispectrum [3, n]
        ):
            """Call the C assembler, retaining all five contributions separately.

            Arguments:
              pk      = linear power at K and Q [2, n].
              i11     = the halo moment I11 at K and Q [2, n].
              moments = rows I02, I12, I13(K,Q,Q), I13(K,K,Q), I04 [5, n].
              tree    = angle-averaged tree-level power, bispectrum and trispectrum [3,
                        n].

            Returns:
              array [5, n]: T_1h, T_13, T_22, T_3h, T_4h.
            """
            count = pk.shape[1]
            output = np.full((5, count+3), np.nan)
            self.library.halo_trispectrum_cov(
                count,
                rows(pk),
                rows(i11),
                rows(moments),
                rows(tree),
                rows(output),
            )
            self.assertTrue(np.all(np.isnan(output[:, count:])))
            return output[:, :count].copy()

        def test_labelled_halo_partitions(self):
            """Enumerate the four 1+3 partitions and every other halo grouping."""
            # three labelled halo species: number density, volume (mass over
            # mean density), bias and radius of a Gaussian profile
            # u(k) = exp(-k^2 r^2/2); the moments below are the halo-model
            # mass integrals written as sums over the species
            count = np.array([
                0.2,
                0.3,
                0.1,
            ])
            volume = np.array([
                0.7,
                1.1,
                1.8,
            ])
            bias = np.array([
                0.8,
                1.3,
                1.9,
            ])
            radii = np.array([
                0.1,
                0.3,
                0.5,
            ])
            for first, second in (
                (0.3, 0.7),
                (1., 1.),
                (0.7, 0.3),
            ):
                uk = np.exp(-first**2*radii**2/2)
                uq = np.exp(-second**2*radii**2/2)
                product = uk*uq
                moments = np.array(
                    [
                        np.sum(count*volume**2*product),
                        np.sum(count*bias*volume**2*product),
                        np.sum(count*bias*volume**3*product*uq),
                        np.sum(count*bias*volume**3*product*uk),
                        np.sum(count*volume**4*product**2),
                    ],
                )[:, None]
                i11 = np.array([np.sum(count*bias*volume*uk),
                                np.sum(count*bias*volume*uq)])[:, None]
                pk = np.array([power(first), power(second)])[:, None]
                tree = self.reference.reduced_averages(
                    first_k=first,
                    second_k=second,
                    power=power,
                )[:, None]
                actual = self.trispectrum(
                    pk=pk,
                    i11=i11,
                    moments=moments,
                    tree=tree,
                )
                expected = self.reference.partition_terms(
                    first_k=first,
                    second_k=second,
                    power=power,
                    count=count,
                    volume=volume,
                    bias=bias,
                    profile_k=uk,
                    profile_q=uq,
                    nquad=256,
                )
                np.testing.assert_allclose(
                    actual[:, 0],
                    expected,
                    rtol=2.e-12,
                )

        def test_response_by_power_differentiation(self):
            """Use the published two-halo slope, including the I11 scale dependence.

            growth = 47/21 and dilation = 1/3 are the isotropic halo response
            of Takada & Hu (2013). The expected derivative is a centered finite
            difference (step 1e-5) of the power after a background mode
            delta: amplitude exp(47 delta/21), wavenumbers dilated by
            exp(-delta/3), one-halo term shifted by delta I12.
            """
            k = np.geomspace(
                0.1,
                2.,
                13,
            )
            exponent = -1.3
            halo_exponent = -0.15
            linear = k**exponent
            i11 = k**halo_exponent
            one_halo = np.full(len(k), 0.07)
            biased_one_halo = np.full(len(k), 0.11)
            target = linear+0.8
            slope = np.full(len(k), exponent+2*halo_exponent)
            inputs = np.array([
                linear,
                target,
                i11,
                one_halo,
                biased_one_halo,
                slope,
            ])
            # The synthetic power law makes growth and dilation slopes
            # explicit, including the scale dependence of halo bias I11.
            actual = self.response(
                inputs=inputs,
                growth=47/21,
                dilation=1/3,
                fractional=False,
            )
            # The centered difference in background density is an oracle
            # for the C response rather than another call to its formula.
            step = 1.e-5
            values = []
            for sign in (-1, 1):
                delta = sign*step
                shifted_k = k*np.exp(-delta/3)
                values.append(
                    np.exp(47*delta/21)*shifted_k**(exponent+2*halo_exponent)
                              +one_halo+delta*biased_one_halo,
                )
            derivative = (values[1]-values[0])/(2*step)
            np.testing.assert_allclose(
                actual[1],
                derivative,
                rtol=3.e-9,
            )
            np.testing.assert_allclose(
                actual[0],
                i11**2*linear+one_halo,
                rtol=2.e-15,
            )
            fractional = self.response(
                inputs=inputs,
                growth=47/21,
                dilation=1/3,
                fractional=True,
            )
            np.testing.assert_allclose(
                fractional[1],
                actual[1]/actual[0]*target,
                rtol=3.e-15,
            )

        def test_projected_tree_limit(self):
            """R1+RK/6 equals 17/7-n/2 in the linear regime, independently of code.

            R1 = 1 + 26/21 - n/3 (isotropic) and RK = 8/7 - n (tidal) are the
            tree-level responses for a spectrum of slope n; with growth 17/7
            and dilation 1/2 the C response must reproduce R1 + RK/6.
            """

            # Vary only the power-spectrum slope so the projected response has a closed
            # tree-level value.
            slopes = np.array([
                -2.5,
                -2.,
                -1.5,
                -1.,
                0.,
                1.,
                2.,
            ])
            pk = np.linspace(
                0.1,
                1.,
                len(slopes),
            )
            inputs = np.array(
                [
                    pk,
                    pk,
                    np.ones_like(pk),
                    np.zeros_like(pk),
                    np.zeros_like(pk),
                    slopes,
                ],
            )

            # The isotropic and tidal response pieces combine as R1 + RK/6 in this
            # projection.
            actual = self.response(
                inputs=inputs,
                growth=17/7,
                dilation=1/2,
                fractional=False,
            )
            isotropic = 1+26/21-slopes/3
            tidal = 8/7-slopes
            np.testing.assert_allclose(
                actual[1]/pk,
                isotropic+tidal/6,
                rtol=3.e-15,
            )

        def test_length_dimensions_and_negative_terms(self):
            """All halo terms have length^9, and a negative tree term is retained.

            scale = 4282.7494 is c/H0 in Mpc for h = 0.7 (2997.92458/0.7): a
            change of length unit multiplies each input by scale to its length
            power (P: 3; moments: 3, 3, 6, 6, 9; tree: 3, 6, 9), and every
            trispectrum term must then change by scale^9. The seeds of this
            test and the next only fix the random draws.
            """

            # Independent random inputs exercise every contribution, including a signed
            # tree term.
            generator = np.random.default_rng(seed=1302699425)
            pk = generator.uniform(
                0.1,
                0.9,
                size=(2, 17),
            )
            i11 = generator.uniform(
                0.5,
                1.1,
                size=(2, 17),
            )
            moments = generator.uniform(
                0.01,
                0.1,
                size=(5, 17),
            )
            tree = generator.normal(size=(3, 17))
            actual = self.trispectrum(
                pk=pk,
                i11=i11,
                moments=moments,
                tree=tree,
            )
            self.assertTrue(np.any(0.0 > actual[4]))

            # Changing length units must multiply the complete trispectrum by the ninth
            # power of the scale.
            scale = 4282.7494
            converted_moments = moments.copy()
            for role, exponent in enumerate((
                3,
                3,
                6,
                6,
                9,
            )):
                converted_moments[role] *= scale**exponent
            converted_tree = tree.copy()
            for role, exponent in enumerate((
                3,
                6,
                9,
            )):
                converted_tree[role] *= scale**exponent

            # Rescale powers and halo moments by their dimensions before calling the
            # same C contraction.
            converted = self.trispectrum(
                pk=pk*scale**3,
                i11=i11,
                moments=converted_moments,
                tree=converted_tree,
            )
            np.testing.assert_allclose(
                converted/scale**9,
                actual,
                rtol=1.e-12,
            )

        def test_repeated_threads(self):
            """Odd SIMD groups and all five terms are bitwise stable across threads."""

            # Odd array length exercises SIMD tail lanes; repeating thread counts tests
            # state reuse as well as parallel order.
            generator = np.random.default_rng(seed=2026100325)
            pk = generator.uniform(
                0.1,
                1.,
                size=(2, 65),
            )
            i11 = generator.uniform(
                0.5,
                1.,
                size=(2, 65),
            )
            moments = generator.uniform(
                0.01,
                1.,
                size=(5, 65),
            )
            tree = generator.normal(size=(3, 65))
            inputs = generator.uniform(
                0.2,
                1.,
                size=(6, 65),
            )

            # The first run is the bitwise reference for all later OpenMP team sizes.
            original = None
            for threads in (
                1,
                4,
                8,
                1,
                8,
            ):
                self.library.omp_set_num_threads(threads)
                response = self.response(
                    inputs=inputs,
                    growth=17/7,
                    dilation=1/2,
                    fractional=True,
                )
                terms = self.trispectrum(
                    pk=pk,
                    i11=i11,
                    moments=moments,
                    tree=tree,
                )
                if original is None:
                    original = (response, terms)
                for actual, expected in zip((response, terms), original):
                    np.testing.assert_array_equal(actual, expected)

    return (
        HaloCovariance,
        NonGaussianCovariance,
    )


# Validate cNG tree-level angular averages before adding halo moments.
#
# The covariance of the power spectrum at wavenumbers k and q depends only
# on their magnitudes K and Q, so the connected non-Gaussian (cNG) terms
# are averaged over the angle between k and q. tree_averages_cov
# (cosmolike/covariances/nongaussian_cov.c) returns three such averages
# of tree-level perturbation theory: the power term (AvgP), the
# bispectrum term (AvgB) and the trispectrum term (AvgT), built from the
# second- and third-order kernels F2 and F3.
#
# The independent reference enumerates Wick diagrams (the pairings of
# Gaussian fields) and the EdS (Einstein-de Sitter) recursion for the
# kernels. The C code uses reduced formulas, precomputed input powers and
# SIMDe (portable vector instructions). No halo or full covariance
# prediction is certified by these angular tests. The C function is called
# through ctypes (argtypes and restype declare its C signature).


def perturbation_row_pointers(array):
    """Return ctypes pointers to live float64 rows, allowing padding."""
    pointer = ctypes.POINTER(ctypes.c_double)
    rows = (pointer*len(array))()
    for row in range(len(array)):
        rows[row] = array[row].ctypes.data_as(pointer)
    return rows


def perturbation_power(k):
    """A positive test spectrum with a finite peak and regular small-k limit."""
    return k/(1+k*k)**2


def build_perturbation(ci):
    """Bind the perturbation checks to one survey.

    Arguments:
      ci = compiled survey interface.

    Returns:
      PerturbationCovariance: project-bound unittest.TestCase class.
    """
    class PerturbationCovariance(unittest.TestCase):
        """Check diagram multiplicity, diagonal limits, angular accuracy and units."""

        @classmethod
        def setUpClass(cls):
            """Load explicitly supplied independent reference and project C library.

            Declares tree_averages_cov(npair, nangle, k[][], pk[][],
            corner[], weights[], ps[][], output[][]) and saves the caller's
            OpenMP thread count.
            """
            # Use the same compiled library for all connected-kernel reference comparisons.

            cls.reference = reference
            cls.library = ctypes.CDLL(ci.__file__)
            integer = ctypes.c_int
            pointer = ctypes.POINTER(ctypes.c_double)
            rows = ctypes.POINTER(pointer)
            cls.library.tree_averages_cov.argtypes = [
                integer,
                integer,
                rows,
                rows,
                pointer,
                pointer,
                rows,
                rows,
            ]
            cls.library.tree_averages_cov.restype = None
            cls.library.omp_set_num_threads.argtypes = [integer]
            cls.library.omp_set_num_threads.restype = None
            cls.original_threads = omp_max_threads(cls.library)

        @classmethod
        def tearDownClass(cls):
            """Restore the caller's thread count after the reproducibility sweep."""
            cls.library.omp_set_num_threads(cls.original_threads)

        def averages(
            self,
            pairs,  # positive wavenumber pairs (K, Q) [n_pair, 2]
            nquad=64,  # quadrature nodes per angular panel
            npanel=16,  # number of angular integration panels
            scale=1.0,  # distance factor rescaling k by 1/scale and P by scale^3
        ):
            """Prepare supplied power samples, then call only the C angular algebra.

            Arguments: pairs [npair,2] positive K,Q; rule sizes; distance scale
                converts k -> k/scale and P -> P*scale^3 for the units check.
            Returns: [3,npair] P/B/T averages, with input/output canaries checked.
            """
            pairs = np.asarray(pairs, dtype=float)
            # angle nodes theta in (0, pi), weights dtheta/pi, and
            # corner = 1 + cos(theta), computed without cancellation
            (
                theta,
                weights,
                corner,
            ) = self.reference.angle_rule(nquad=nquad, npanel=npanel)
            k = np.ascontiguousarray(pairs.T/scale)
            pk = np.ascontiguousarray(perturbation_power(pairs.T)*scale**3)
            # magnitude [npair, nangle] = |k + q| = sqrt((K - Q)^2 +
            # 2 K Q (1 + cos theta)), the internal wavenumber of the averages;
            # the [:, None] indexing turns each column into a column vector so
            # it combines with the row of angles
            magnitude = np.sqrt(
                (pairs[:, 0, None]-pairs[:, 1, None])**2
                                +2*pairs[:, 0, None]*pairs[:, 1, None]*corner,
            )
            ps = perturbation_power(magnitude)*scale**3
            # three extra NaN columns (canaries) must survive the call
            output = np.full((3, len(pairs)+3), np.nan)
            pointer = ctypes.POINTER(ctypes.c_double)
            self.library.tree_averages_cov(
                len(pairs),
                len(theta),
                perturbation_row_pointers(k),
                perturbation_row_pointers(pk),
                corner.ctypes.data_as(pointer),
                weights.ctypes.data_as(pointer),
                perturbation_row_pointers(ps),
                perturbation_row_pointers(output),
            )
            self.assertTrue(np.all(np.isnan(output[:, len(pairs):])))
            return output[:, :len(pairs)].copy()

        def test_explicit_wick_diagrams(self):
            """Direct F2/F3 diagrams reproduce each of the three C averages."""
            # Enumerate Wick pairings explicitly to catch missing or duplicated Gaussian terms.
            pairs = np.array([
                [0.2, 0.3],
                [1., 1.],
                [2., 0.3],
                [10., 10.],
                [0.3, 2.],
            ])
            actual = self.averages(pairs=pairs)
            for index, (first, second) in enumerate(pairs):
                expected = self.reference.direct_averages(
                    first_k=first,
                    second_k=second,
                    power=perturbation_power,
                    nquad=256,
                )
                np.testing.assert_allclose(
                    actual[:, index],
                    expected,
                    rtol=2.e-12,
                )

        def test_closed_planar_f3(self):
            """The closed F3 average agrees with the six-permutation EdS recursion."""

            # The angular rule supplies independent weights for the recursion average.
            (
                theta,
                weights,
                unused,
            ) = self.reference.angle_rule(nquad=512, npanel=1)

            # Use a unit vector so ratio directly sets the length of the third wavevector.
            paired = np.array([1.0, 0.0])

            # Sweep both squeezed and comparable triangle scales.
            for ratio in (
                0.01,
                0.3,
                1.0,
                2.0,
                100.0,
            ):
                total = 0.0

                # Accumulate all six-permutation recursion values before using the closed
                # form.
                for angle, weight in zip(theta, weights):
                    other = ratio*np.array([np.cos(angle), np.sin(angle)])
                    total += weight*self.reference.third_order(
                        vectors=np.array([
                            paired,
                            -paired,
                            other,
                        ]),
                    )

                # The ratio should be unity at each scale, not only after averaging
                # scales.
                expected = self.reference.paired_f3_average(paired_k=1.0, other_k=ratio)
                self.assertAlmostEqual(
                    total/expected,
                    1.0,
                    delta=1.e-12,
                )

        def test_corner_against_high_precision(self):
            """Resolve the narrow internal-power peak on and near the diagonal."""
            import mpmath as mp

            pairs = np.array([
                [1000., 1000.],
                [1000., 1000.001],
                [1., 1.0001],
            ])
            actual = self.averages(
                pairs=pairs,
                nquad=64,
                npanel=20,
            )
            refined = self.averages(
                pairs=pairs,
                nquad=128,
                npanel=20,
            )
            np.testing.assert_allclose(
                actual,
                refined,
                rtol=1.e-12,
            )
            with mp.workdps(60):
                for index, (first, second) in enumerate(pairs):
                    k = mp.mpf(first)
                    q = mp.mpf(second)
                    pk = k/(1+k*k)**2
                    pq = q/(1+q*q)**2

                    def integrand(
                        gap,  # angular distance from antiparallel wavevectors [radians]
                        role,  # power of the F2-weighted bracket in the integrand
                    ):
                        """Evaluate the F2 bracket for angular separation pi - gap."""
                        # Integrate the original vector F2 bracket at high precision,
                        # not the rearranged double-precision expression used by C.
                        mu = -mp.cos(gap)
                        s2 = (k-q)**2+4*k*q*mp.sin(gap/2)**2
                        if 0 == s2:
                            return mp.mpf(0)  # P(0)=0; bracket has a finite limit
                        ps = mp.sqrt(s2)/(1+s2)**2
                        dot_k = -(k*k+k*q*mu)
                        dot_q = -(q*q+k*q*mu)
                        f_k = mp.mpf(5)/7+dot_k*(1/s2+1/(k*k))/2
                        f_k += mp.mpf(2)/7*dot_k**2/(s2*k*k)
                        f_q = mp.mpf(5)/7+dot_q*(1/s2+1/(q*q))/2
                        f_q += mp.mpf(2)/7*dot_q**2/(s2*q*q)
                        bracket = f_k*pk+f_q*pq
                        return ps*bracket**role/mp.pi

                    edges = [
                        0,
                        mp.mpf("0.000001"),
                        mp.mpf("0.001"),
                        mp.mpf("0.01"),
                        mp.mpf("0.1"),
                        mp.pi,
                    ]
                    integrals = []
                    for role in range(3):
                        # mp.quad varies the angular gap at fixed bracket power.
                        def angular_term(gap):
                            """Evaluate one power of the bracket at this angle."""
                            return integrand(gap=gap, role=role)

                        integrals.append(mp.quad(angular_term, edges))
                    # Closed F3 is independently checked against the recursion above.
                    f3_k = self.reference.paired_f3_average(paired_k=first, other_k=second)
                    f3_q = self.reference.paired_f3_average(paired_k=second, other_k=first)
                    expected = np.array(
                        [
                            float(integrals[0]),
                            float(12*pk*pq/7+2*integrals[1]),
                            float(12*f3_k*pk*pk*pq+12*f3_q*pq*pq*pk+8*integrals[2]),
                        ],
                    )
                    np.testing.assert_allclose(
                        actual[:, index],
                        expected,
                        rtol=2.e-11,
                    )

        def test_units_and_pair_exchange(self):
            """P,B,T transform with length^3, length^6, length^9, and K,Q exchange."""
            pairs = np.array([
                [0.1, 0.3],
                [0.3, 0.1],
                [1., 1.0001],
                [10., 0.5],
            ])
            actual = self.averages(pairs=pairs)
            np.testing.assert_allclose(
                actual[:, 0],
                actual[:, 1],
                rtol=2.e-13,
            )
            # c/H0 in Mpc for h = 0.7 (2997.92458/0.7): an arbitrary change of
            # length unit
            scale = 4282.7494
            converted = self.averages(pairs=pairs, scale=scale)
            for role in range(3):
                np.testing.assert_allclose(
                    converted[role]/scale**(3*(role+1)),
                    actual[role],
                    rtol=1.e-12,
                )

        def test_thread_and_repeat_determinism(self):
            """Retain the same angular-node summation order for odd pair counts."""
            # Exact repeats across thread counts expose reductions with unstable ordering.
            first = np.geomspace(
                0.01,
                1000.,
                41,
            )
            pairs = np.column_stack([first, first*(1+1.e-4*np.cos(first))])
            original = None
            for threads in (
                1,
                4,
                8,
                1,
                8,
            ):
                self.library.omp_set_num_threads(threads)
                actual = self.averages(pairs=pairs)
                if original is None:
                    original = actual
                np.testing.assert_array_equal(actual, original)


    return PerturbationCovariance


# Check Gaussian covariance primitives and connected covariance projection.
#
# The Gaussian covariance of two angular power spectra at one multipole is
# the Wick (Gaussian-field) pairing
#
#     Cov[C_AB, C_CD](l) = [S_AC S_BD + S_AD S_BC]/((2l + 1) f_sky),
#     S_XY = C_XY + N_X delta_XY  (signal plus shot or shape noise),
#
# computed by gaussian_wick_cov; include_nn chooses whether the pure noise
# product N N stays in (the real-space covariance takes it instead from
# pair counts, gaussian_noise_pair_cov and annulus_pair_area_cov).
# gaussian_project_cov projects a harmonic covariance onto bins,
# Cov_ij = sum_l K_i(l) Cov(l) K_j(l). The functions live in
# cosmolike/covariances/gaussian_cov.c and are called through ctypes
# (argtypes and restype declare their C signatures).
#
# The repository supplies independent NumPy and mpmath (arbitrary
# precision) oracles. Tests call symbols from the normally built project
# interface, including padded output checks at the C boundary. No separate
# development library is required.


def row_pointers(array):
    """Return C double row pointers for a live float64 2D NumPy array.

    Arguments:
        array = float64 [nrow, ncolumn], with contiguous individual rows. Distinct rows
                may be separated by padding.
    Returns:
        ctypes array of nrow double pointers; the caller retains array.
    """
    double_pointer = ctypes.POINTER(ctypes.c_double)
    pointer_array = (double_pointer*array.shape[0])()
    for row in range(array.shape[0]):
        pointer_array[row] = array[row].ctypes.data_as(double_pointer)
    return pointer_array


def connected_inputs(
    nbin,  # number of bins per probe
    nnode,  # number of radial integration nodes
    one_probe=False,  # True selects only the first observable
):
    """Return mixed probe groups and signed windows/trispectrum samples.

    The three nontrivial group lengths are 1, 3 and 5, exercising incomplete
    four-row SIMD tiles (SIMD = vector instructions that process four
    rows at once). Probe order is intentionally different from matrix
    row order. With one_probe, three groups are empty. All dimensions are
    small so the independent per-entry check is inexpensive.

    Arguments:
      nbin      = bins per probe.
      nnode     = radial nodes.
      one_probe = True keeps only the first observable.

    Returns:
      (probes [n_obs] int32, window [n_obs, nnode], projected
      [4 nbin, 4 nbin, nnode], symmetric in its first two axes,
      measure [nnode]).
    """
    # probes[o] = the probe (0-3) of observable row o; the seed 721 only
    # fixes the random draws
    probes = np.array([
        3,
        0,
        2,
        1,
        0,
        0,
        2,
        2,
        2,
        2,
    ], dtype=np.int32)
    if one_probe:
        probes = probes[:1].copy()
    rng = np.random.default_rng(seed=721)
    window = rng.normal(size=(len(probes), nnode))
    projected = rng.normal(size=(
        4*nbin,
        4*nbin,
        nnode,
    ))
    # adding the transpose of the first two axes makes the table
    # symmetric, like a covariance
    projected = projected+projected.transpose(
        1,
        0,
        2,
    )
    measure = np.linspace(
        0.3,
        1.1,
        nnode,
    )
    return (
        probes,
        window,
        projected,
        measure,
    )


def connected_block_reference(
    interface,  # compiled project interface
    probes,  # probe index for each observable row
    window,  # radial window for each observable row
    projected,  # trispectrum samples indexed by two probe-bin pairs and node
    measure,  # integration weight at each radial node
):
    """Assemble the matrix block by block with the covariance_project primitive.

    One call per (probe, bin) block pair, with the primitive's upper
    triangle convention for diagonal blocks. This keeps the C primitive's
    tested fused sums, allowing a bitwise scheduling comparison. It does
    not use the complete-matrix function covariance_project_connected.

    Arguments:
      interface = the compiled module the compiled survey library.
      probes, window, projected, measure = as connected_inputs returns.

    Returns:
      the symmetric matrix [n_obs nbin, n_obs nbin].
    """
    nbin = projected.shape[0]//4
    result = np.empty((len(probes)*nbin, len(probes)*nbin))
    # groups[p] = the observable rows of probe p (np.flatnonzero lists
    # the positions where the condition is true)
    groups = []
    for probe in range(4):
        groups.append(np.flatnonzero(probes == probe))
    for left_probe in range(4):
        left_rows = groups[left_probe]
        if 0 == len(left_rows):
            continue
        for right_probe in range(left_probe, 4):
            right_rows = groups[right_probe]
            if 0 == len(right_rows):
                continue
            for first in range(nbin):
                start = first if left_probe == right_probe else 0
                for second in range(start, nbin):
                    weight = measure*projected[
                        left_probe*nbin+first, right_probe*nbin+second
                    ]
                    block = interface.covariance_project(
                        left=window[left_rows].copy(),
                        right=window[right_rows].copy(),
                        weight=weight,
                    )
                    # a diagonal block is symmetric: rebuild it from its
                    # upper triangle (np.triu with k=1 excludes the
                    # diagonal, so it is not counted twice)
                    if left_probe == right_probe and first == second:
                        block = np.triu(block)+np.triu(block, k=1).T
                    i = left_rows*nbin+first
                    j = right_rows*nbin+second
                    # np.ix_(i, j) selects the submatrix with rows i and
                    # columns j; the transposed block fills the mirror
                    result[np.ix_(i, j)] = block
                    result[np.ix_(j, i)] = block.T
    return result


def build_primitives(ci):
    """Bind the primitives checks to one survey.

    Arguments:
      ci = compiled survey interface.

    Returns:
      tuple, in positional order:
        1. CovariancePrimitives
        2. test_connected_blocks_and_threads
        3. test_connected_rejects_invalid_inputs
    """
    class CovariancePrimitives(unittest.TestCase):
        """Compare the C primitives with closed forms and independent NumPy algebra."""

        @classmethod
        def setUpClass(cls):
            """Load the repository oracle and normally built project interface.

            Declares the C signatures of gaussian_wick_cov,
            gaussian_project_cov, annulus_pair_area_cov and
            gaussian_noise_pair_cov, and saves the caller's OpenMP thread
            count.
            """

            # Declare pointer depth and scalar types explicitly before calling the
            # Gaussian C kernels.

            cls.reference = reference
            cls.library = ctypes.CDLL(ci.__file__)
            double_pointer = ctypes.POINTER(ctypes.c_double)
            row_pointer = ctypes.POINTER(double_pointer)
            cls.library.gaussian_wick_cov.argtypes = [
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_double,
                row_pointer,
                double_pointer,
                ctypes.c_int,
                double_pointer,
            ]
            cls.library.gaussian_wick_cov.restype = None

            # The projection kernel takes row pointers for both inputs and outputs;
            # arrays remain live during calls.
            cls.library.gaussian_project_cov.argtypes = [
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                row_pointer,
                row_pointer,
                double_pointer,
                row_pointer,
                row_pointer,
            ]
            cls.library.gaussian_project_cov.restype = None
            cls.library.annulus_pair_area_cov.argtypes = [ctypes.c_double]*3
            cls.library.annulus_pair_area_cov.restype = ctypes.c_double
            cls.library.gaussian_noise_pair_cov.argtypes = [
                ctypes.c_int,
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_int),
                double_pointer,
                ctypes.c_double,
            ]
            cls.library.gaussian_noise_pair_cov.restype = ctypes.c_double
            cls.library.omp_set_num_threads.argtypes = [ctypes.c_int]
            cls.library.omp_set_num_threads.restype = None
            cls.original_threads = omp_max_threads(cls.library)

        @classmethod
        def tearDownClass(cls):
            """Restore the caller's OpenMP setting after the thread-count sweep."""
            cls.library.omp_set_num_threads(cls.original_threads)

        def wick(
            self,
            signal,  # signal spectra [n_field, n_field, n_ell]
            noise,  # diagonal noise power per field
            left,  # first pair of catalog field indices
            right,  # second pair of catalog field indices
            ell_min=0,  # first multipole in the signal tables
            include_nn=False,  # include the product of the two noise powers
        ):
            """Call the C Wick primitive for two catalog pairs at fsky=0.2.

            Arguments: signal [nfield,nfield,nell], diagonal noise [nfield],
                left/right catalog pairs, first multipole, and noise-product switch.
            Returns: float64 [nell], with the supplied signal arrays unchanged.
            """
            field_a, field_b = left
            field_c, field_d = right
            cross_signal = np.ascontiguousarray(
                [
                    signal[field_a, field_c],
                    signal[field_b, field_d],
                    signal[field_a, field_d],
                    signal[field_b, field_c],
                ],
            )
            noise_matrix = np.diag(noise)
            cross_noise = np.array(
                [
                    noise_matrix[field_a, field_c],
                    noise_matrix[field_b, field_d],
                    noise_matrix[field_a, field_d],
                    noise_matrix[field_b, field_c],
                ],
            )
            output = np.empty(signal.shape[-1])
            pointer = ctypes.POINTER(ctypes.c_double)
            # ctypes follows the C signature positionally: grid, sky fraction,
            # four signal rows, four noise powers, NN switch, output buffer.
            self.library.gaussian_wick_cov(
                ell_min,
                len(output),
                0.2,
                row_pointers(cross_signal),
                cross_noise.ctypes.data_as(pointer),
                int(include_nn),
                output.ctypes.data_as(pointer),
            )
            return output

        def project(
            self,
            left,  # left projection rows [n_left, n_ell]
            right,  # right projection rows [n_right, n_ell]
            harmonic,  # harmonic covariance weight for each multipole
        ):
            """Return the C projection using padded scratch and output rows.

            Arguments: left [nleft,nell], right [nright,nell], harmonic [nell].
            Returns: float64 [nleft,nright]. Padding canaries (three NaN
                columns after each row) are checked to detect writes beyond
                the physical columns.
            """
            # Guard padding catches writes beyond the projected matrix dimensions.
            nleft, nell = left.shape
            nright = len(right)
            scratch = np.full((nleft, nell+3), np.nan)
            output = np.full((nleft, nright+3), np.nan)
            pointer = ctypes.POINTER(ctypes.c_double)
            self.library.gaussian_project_cov(
                nleft,
                nright,
                nell,
                row_pointers(left),
                row_pointers(right),
                harmonic.ctypes.data_as(pointer),
                row_pointers(scratch),
                row_pointers(output),
            )
            self.assertTrue(np.all(np.isnan(scratch[:, nell:])))
            self.assertTrue(np.all(np.isnan(output[:, nright:])))
            return output[:, :nright].copy()

        def test_all_pairs_wick_and_psd(self):
            """Keep every field pair, signed correlations, both NN choices, and PSD."""
            # the seeds of this file only fix the random draws. signal[i, j, l]
            # = sum_k F[i, k, l] F[j, k, l] (np.einsum spells out the index
            # sum) is a positive-semidefinite 4 x 4 field matrix at every l
            generator = np.random.default_rng(seed=60105779)
            factors = generator.normal(size=(
                4,
                4,
                37,
            ))
            signal = np.einsum(
                "ikl,jkl->ijl",
                factors,
                factors,
            )*1.e-8
            noise = np.array([
                2.e-8,
                3.e-8,
                4.e-9,
                7.e-9,
            ])
            pairs = []
            for first in range(4):
                for second in range(first, 4):
                    pairs.append((first, second))
            for include_nn in (False, True):
                expected = self.reference.harmonic_covariance(
                    signal=signal,
                    noise=noise,
                    pairs=pairs,
                    ell_min=2,
                    fsky=0.2,
                    include_nn=include_nn,
                )
                actual = np.empty_like(expected)
                for left, pair_left in enumerate(pairs):
                    for right, pair_right in enumerate(pairs):
                        actual[left, right] = self.wick(
                            signal=signal,
                            noise=noise,
                            left=pair_left,
                            right=pair_right,
                            ell_min=2,
                            include_nn=include_nn,
                        )
                np.testing.assert_allclose(
                    actual,
                    expected,
                    rtol=3.e-14,
                    atol=1.e-29,
                )
                np.testing.assert_allclose(
                    actual,
                    actual.swapaxes(0, 1),
                    rtol=3.e-14,
                    atol=1.e-29,
                )
                # positive semidefinite at every multipole: the smallest
                # eigenvalue of the unit-diagonal (correlation) matrix is not
                # negative beyond rounding
                for node in range(signal.shape[-1]):
                    matrix = actual[:, :, node]
                    scale = np.sqrt(np.outer(np.diag(matrix), np.diag(matrix)))
                    minimum = np.linalg.eigvalsh(matrix/scale)[0]
                    self.assertGreaterEqual(minimum, -1.e-12)

        def test_integer_band_mode_count(self):
            """Disjoint bands recover the Gaussian variance from their exact mode counts."""
            signal = np.full((
                1,
                1,
                30,
            ), 2.e-7)
            noise = np.array([3.e-8])
            harmonic = self.wick(
                signal=signal,
                noise=noise,
                left=(0, 0),
                right=(0, 0),
                ell_min=2,
                include_nn=True,
            )
            # two disjoint bands with (2l+1) weights: each band's variance is
            # 2 (S + N)^2/(f_sky x number of modes), and the bands are
            # uncorrelated
            ell = np.arange(2, 32)
            operators = np.zeros((2, len(ell)))
            expected_diagonal = []
            for row, (low, high) in enumerate(((2, 9), (10, 31))):
                selected = (ell >= low) & (ell <= high)
                mode_weights = 2*ell[selected]+1
                mode_count = np.sum(mode_weights)
                operators[row, selected] = mode_weights/mode_count
                expected_diagonal.append(2*(2.e-7+3.e-8)**2/(0.2*mode_count))
            actual = self.project(
                left=operators,
                right=operators,
                harmonic=harmonic,
            )
            np.testing.assert_allclose(
                actual,
                np.diag(expected_diagonal),
                rtol=3.e-15,
            )

        def test_projection_shapes_and_threads(self):
            """Exercise signed operators, SIMD edge groups, padding, and 1/4/8 workers."""
            generator = np.random.default_rng(seed=201208568)
            for (
                nleft,
                nright,
                nell,
            ) in (
                (
                    1,
                    1,
                    1,
                ),
                (
                    3,
                    5,
                    7,
                ),
                (
                    9,
                    7,
                    103,
                ),
                # The first partial second tile must resume every
                # accumulation, even in the last, incomplete SIMD group.
                (3, 5, 2048),
                (3, 5, 2049),
                (
                    20,
                    20,
                    50001,
                ),
            ):
                left = generator.normal(size=(nleft, nell))
                right = generator.normal(size=(nright, nell))
                harmonic = generator.normal(size=nell)*1.e-12
                expected = self.reference.project_block(
                    kernel_left=left,
                    kernel_right=right,
                    harmonic=harmonic,
                )
                first = None
                for threads in (
                    1,
                    4,
                    8,
                ):
                    self.library.omp_set_num_threads(threads)
                    actual = self.project(
                        left=left,
                        right=right,
                        harmonic=harmonic,
                    )
                    # Cancellation can make one element nearly zero. Bound the
                    # error by the absolute sum of its products, not by that zero.
                    absolute_sum = self.reference.project_block(
                        kernel_left=np.abs(left),
                        kernel_right=np.abs(right),
                        harmonic=np.abs(harmonic),
                    )
                    self.assertTrue(np.all(np.abs(actual-expected) <= 3.e-13*absolute_sum))
                    if first is None:
                        first = actual
                    else:
                        np.testing.assert_array_equal(actual, first)
                    repeated = self.project(
                        left=left,
                        right=right,
                        harmonic=harmonic,
                    )
                    np.testing.assert_array_equal(actual, repeated)

        def test_pure_noise_catalogs_and_components(self):
            """Audit ordered pairs, shear components, reversed pairs and zero cross blocks."""
            pointer = ctypes.POINTER(ctypes.c_double)
            # noise N = sigma^2/n for two catalogs, pair area [sr^2], and the
            # catalog IDs A, B, C, D of the two observables (2 and 3 are two
            # different catalogs; the probe indices 0-3 are xi+, xi-,
            # gamma_t, w)
            noise = np.array([0.09/2.e7, 0.04/3.e7])
            area = 2.e-6
            direct_ids = np.array([
                2,
                3,
                2,
                3,
            ], dtype=np.int32)
            reversed_ids = np.array([
                2,
                3,
                3,
                2,
            ], dtype=np.int32)
            auto_ids = np.array([
                2,
                2,
                2,
                2,
            ], dtype=np.int32)
            # The coefficients count independent shear components and catalog
            # pairings: xi+/- has two components, gamma_t one, and w no shear.
            direct_coefficients = (
                2,
                2,
                1,
                1,
            )
            reversed_coefficients = (
                2,
                2,
                0,
                1,
            )
            auto_coefficients = (
                4,
                4,
                1,
                2,
            )
            for ids, coefficients in (
                (direct_ids, direct_coefficients),
                (reversed_ids, reversed_coefficients),
                (auto_ids, auto_coefficients),
            ):
                pair_noise = noise.copy()
                if ids[0] == ids[1]:
                    pair_noise[1] = pair_noise[0]
                for left in range(4):
                    for right in range(4):
                        # An auto pair cannot have both a lens and a source ID.
                        # gamma_t is only defined with lens-first/source-second IDs.
                        if np.array_equal(ids, auto_ids) and (2 == left or 2 == right):
                            continue
                        actual = self.library.gaussian_noise_pair_cov(
                            left,
                            right,
                            ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                            pair_noise.ctypes.data_as(pointer),
                            area,
                        )
                        expected = 0.0
                        if left == right:
                            expected = coefficients[left]*np.prod(pair_noise)/area
                        coefficient = actual/np.prod(pair_noise)*area
                        expected_coefficient = expected/np.prod(pair_noise)*area
                        self.assertAlmostEqual(coefficient, expected_coefficient)

        def test_noise_dominated_signal_survives(self):
            """Compare with arbitrary precision when subtracting NN would erase signal."""
            import mpmath as mp

            # Tiny positive signals expose cancellation when the noise-noise piece is
            # removed.
            for signal_value in (
                0.0,
                1.e-30,
                1.e-15,
                1.e-7,
            ):
                signal = np.full((
                    1,
                    1,
                    5,
                ), signal_value)
                noise = np.array([1.e-4])
                actual = self.wick(
                    signal=signal,
                    noise=noise,
                    left=(0, 0),
                    right=(0, 0),
                    ell_min=0,
                    include_nn=False,
                )

                # Use high precision for the subtraction so the reference retains signal
                # below double precision noise.
                with mp.workdps(70):
                    total = mp.mpf(signal_value) + mp.mpf(noise[0])
                    moment = 2*(total**2 - mp.mpf(noise[0])**2)
                    expected = []
                    for ell in range(5):
                        expected.append(float(moment/((2*ell+1)*mp.mpf(0.2))))
                np.testing.assert_allclose(
                    actual,
                    expected,
                    rtol=5.e-15,
                    atol=0.0,
                )

        def test_spherical_white_noise_completeness(self):
            """A resolved integer-ell sum approaches the analytic clustering noise."""
            # Broad rings converge quickly enough to test the all-ell identity.
            # Small production bins require many more ell modes: their noise
            # should therefore use the analytic term, not this truncated sum.
            edges = np.array([
                0.2,
                0.35,
                0.6,
            ])
            kernels = self.reference.spherical_annulus_kernel(edges_rad=edges, ell_max=40000)
            ell = np.arange(kernels.shape[1])
            harmonic = 2.0/((2.0*ell+1)*0.2)
            projected = self.project(
                left=kernels,
                right=kernels,
                harmonic=harmonic,
            )
            expected_diagonal = []
            for lower, upper in zip(edges[:-1], edges[1:]):
                area = self.library.annulus_pair_area_cov(
                    4*np.pi*0.2,
                    lower,
                    upper,
                )
                expected_diagonal.append(2.0/area)
            # A finite cutoff misses positive tail power. This check is a
            # completeness/convention test at 0.03%, not an ell-default choice.
            np.testing.assert_allclose(
                np.diag(projected),
                expected_diagonal,
                rtol=3.e-4,
            )
            scale = np.sqrt(np.outer(expected_diagonal, expected_diagonal))
            self.assertLess(abs(projected[0, 1])/scale[0, 1], 3.e-4)

        def test_annulus_area_units_and_narrow_bins(self):
            """Check solid-angle geometry against high precision, including tiny annuli."""
            import mpmath as mp

            # Check spherical and narrow-ring geometry before converting a realistic
            # annulus to sky units.
            with mp.workdps(60):
                for lower, upper in (
                    (0.0, np.pi),
                    (1.e-8, 1.000001e-8),
                    (0.01, 0.02),
                ):
                    actual = self.library.annulus_pair_area_cov(
                        0.7,
                        lower,
                        upper,
                    )
                    expected = 0.7*2*mp.pi*(mp.cos(lower)-mp.cos(upper))
                    self.assertLess(abs(actual/float(expected)-1), 1.e-14)

            # The steradian and square-arcminute pair counts must describe the same
            # ordered pairs.
            degree_to_rad = np.pi/180
            area_sr = 1200*degree_to_rad**2
            lower_rad = 2.5*degree_to_rad/60
            upper_rad = 3.0*degree_to_rad/60
            pair_area = self.library.annulus_pair_area_cov(
                area_sr,
                lower_rad,
                upper_rad,
            )
            density_per_arcmin2 = 3.7
            density_per_sr = density_per_arcmin2/(degree_to_rad/60)**2
            ordered_pairs_sr = density_per_sr**2*pair_area
            annulus_arcmin2 = pair_area/area_sr/(degree_to_rad/60)**2
            ordered_pairs_arcmin = density_per_arcmin2**2*(1200*60**2)*annulus_arcmin2
            self.assertLess(abs(ordered_pairs_sr/ordered_pairs_arcmin-1), 1.e-12)


    # Check complete connected projections with supplied signed radial tables.
    #
    # The connected (non-Gaussian) covariance between two observable rows is a
    # sum over radial integration nodes,
    #
    #     C[left, right] = sum_n window[o_left, n] window[o_right, n]
    #                      projected[p_left*nbin + b_left, p_right*nbin + b_right, n]
    #                      measure[n],
    #
    # where o is the observable a row belongs to, p its probe, b its bin,
    # window the row's radial weight, projected the projected trispectrum of
    # the two (probe, bin) pairs, and measure the quadrature weight. The block
    # reference calls the weighted-sum primitive covariance_project once per
    # angular block. A separate NumPy contraction checks the equation itself.
    # No cosmology initialization is needed: random but fixed inputs isolate
    # catalog/bin mapping, sum order, symmetry and thread scheduling from halo
    # modeling.


    # pytest runs the test once for every combination of these values
    # (2 x 2 x 3 = 12 runs); 1, 7 and 8 nodes cover the scalar path, an
    # incomplete SIMD tile and a complete one
    @pytest.mark.parametrize("one_probe", [False, True])
    @pytest.mark.parametrize("nbin", [1, 3])
    @pytest.mark.parametrize("nnode", [
        1,
        7,
        8,
    ])
    @preserve_omp_threads(ci)
    def test_connected_blocks_and_threads(
        one_probe,  # True selects only the first observable
        nbin,  # number of bins per probe
        nnode,  # number of radial integration nodes
    ):
        """Whole matrices equal the block-by-block sums bit for bit, at any thread count."""
        from cosmolike_notebook_utils.covariance.survey import project_connected

        (
            probes,
            window,
            projected,
            measure,
        ) = connected_inputs(
            nbin=nbin,
            nnode=nnode,
            one_probe=one_probe,
        )
        ci.set_omp_threads(n=1)
        expected = connected_block_reference(
            interface=ci,
            probes=probes,
            window=window,
            projected=projected,
            measure=measure,
        )

        # Evaluate the covariance equation independently with NumPy sums.
        # Their rounding need not equal the C fused sums, so use a tight
        # absolute scale based on this entire supplied matrix.
        direct = np.empty_like(expected)
        for left in range(len(probes)*nbin):
            # divmod returns (quotient, remainder): row = observable*nbin + bin
            observable_left, bin_left = divmod(left, nbin)
            first = probes[observable_left]*nbin+bin_left
            for right in range(len(probes)*nbin):
                observable_right, bin_right = divmod(right, nbin)
                second = probes[observable_right]*nbin+bin_right
                integrand = window[observable_left]*window[observable_right]
                integrand *= projected[first, second]*measure
                direct[left, right] = np.sum(integrand)
        np.testing.assert_allclose(
            actual=expected,
            desired=direct,
            rtol=1.e-14,
            atol=1.e-14*np.max(np.abs(direct)),
        )

        # the rows table of project_connected: column 0 = probe (the bin
        # columns stay 0 here)
        rows = np.zeros((len(probes), 3), dtype=np.int32)
        rows[:, 0] = probes
        # .view(np.uint64) reinterprets each double's 64 bits as an
        # integer, so the comparison below demands identical bit patterns
        for threads in (
            1,
            2,
            4,
            8,
        ):
            ci.set_omp_threads(n=threads)
            actual = project_connected(
                interface=ci,
                rows=rows,
                pair_window=window,
                projected=projected,
                measure=measure,
            )
            np.testing.assert_array_equal(
                x=actual.view(np.uint64),
                y=expected.view(np.uint64),
            )
            np.testing.assert_array_equal(x=actual, y=actual.T)
            # CARMA (the library converting the C++ Armadillo matrices to
            # numpy) hands back an array whose memory is held by a Python
            # capsule object. NumPy's OWNDATA flag need not be set;
            # independence from the inputs is the contract.
            assert not np.shares_memory(actual, window)
            assert not np.shares_memory(actual, projected)

        # Later calls cannot change an already returned owned matrix.
        changed = ci.covariance_project_connected(
            probes=probes,
            pair_window=window,
            projected=projected*2,
            measure=measure,
        )
        assert not np.array_equal(changed, actual)
        np.testing.assert_array_equal(x=actual, y=expected)


    def test_connected_rejects_invalid_inputs():
        """Array shapes and invalid values fail before parallel pointer access."""
        from cosmolike_notebook_utils.covariance.survey import project_connected

        (
            probes,
            window,
            projected,
            measure,
        ) = connected_inputs(nbin=3, nnode=7)
        valid = {
            "probes": probes,
            "pair_window": window,
            "projected": projected,
            "measure": measure,
        }
        invalid = [
            ("probes", np.full(
                len(probes),
                4,
                dtype=np.int32,
            ), "connected probe IDs must lie in 0..3"),
            ("pair_window", window[:, :-1].copy(),
             "inconsistent connected projection axes"),
            ("projected", projected[:-1].copy(),
             "inconsistent connected projection axes"),
            ("measure", np.full(7, np.nan),
             "inconsistent connected projection axes"),
        ]
        for name, value, message in invalid:
            arguments = dict(valid)
            arguments[name] = value
            def attempt():
                """Pass invalid connected projection inputs to the native binding."""
                ci.covariance_project_connected(**arguments)
            assert_aborts(attempt, message)

        # The production binding must inspect the Python object before
        # pybind11's typed-array conversion removes its mask subclass.
        for name in valid:
            arguments = dict(valid)
            value = np.ma.array(
                valid[name],
                mask=np.zeros_like(valid[name], dtype=bool),
            )
            value.mask.flat[0] = True
            arguments[name] = value
            def attempt():
                """Pass masked inputs to the nested production binding."""
                ci.covariance.covariance_project_connected(**arguments)
            assert_aborts(attempt, f"{name} must be an aligned")

        # The high-level helper must not truncate fractional or overflowing
        # probe IDs while converting an integer array to the C int32 type.
        for dtype, value, message in (
            (float, 0.5, "rows must be an integer"),
            (np.int64, 2**32, "row probe IDs must lie in 0..3"),
        ):
            rows = np.zeros((len(probes), 3), dtype=dtype)
            rows[:, 0] = value
            def attempt():
                """Pass an invalid probe identifier through the high-level helper."""
                project_connected(
                    interface=ci,
                    rows=rows,
                    pair_window=window,
                    projected=projected,
                    measure=measure,
                )
            assert_aborts(attempt, message)

    return (
        CovariancePrimitives,
        test_connected_blocks_and_threads,
        test_connected_rejects_invalid_inputs,
    )


# Check the mask normalization and supplied-response SSC calculation.
#
# Super-sample covariance (SSC): density modes larger than the survey
# change the mean density delta_b inside the footprint, and every measured
# power spectrum responds to it coherently. In the Limber form,
#
#     Cov_SSC[A, B] = integral dchi R_A(chi) R_B(chi) sigma_b^2(chi),
#
# with R the response of each observable to delta_b in a radial shell and
# sigma_b^2 the variance of delta_b over the footprint, computed from the
# harmonic spectrum C_L of the mask (ssc_mask_variance_cov). Galaxy
# statistics are normalized by the measured mean density, which subtracts
# -(b_A + b_B) P from their response (ssc_shell_response_cov). The
# projection reuses gaussian_project_cov; a general background covariance
# between shells (S K S^T) is checked as well. The C functions live in
# cosmolike/covariances/nongaussian_cov.c and are called through ctypes (argtypes
# and restype declare their C signatures).
#
# The independent NumPy/mpmath reference is independent of the compiled code.
# These checks validate mask and response algebra, including a correlated
# radial-kernel hook. They do not certify a halo response, nonlinear tidal
# model, non-Limber background calculation, or production survey accuracy.


def ssc_row_pointers(array):
    """Return ctypes pointers to live, possibly padded float64 array rows."""
    pointer = ctypes.POINTER(ctypes.c_double)
    rows = (pointer*len(array))()
    for index in range(len(array)):
        rows[index] = array[index].ctypes.data_as(pointer)
    return rows


def vector_pointer(array):
    """Return a double pointer; the caller keeps the NumPy array alive."""
    return array.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def build_ssc(
    ci,  # compiled survey interface
    area_deg2,  # survey area in square degrees
):
    """Bind the ssc checks to one survey.

    Arguments:
      ci = compiled survey interface.
      area_deg2 = area in square degrees of the analytic cap test.

    Returns:
      SuperSampleCovariance: project-bound unittest.TestCase class.
    """
    class SuperSampleCovariance(unittest.TestCase):
        """Independent normalization, estimator differentiation and matrix checks."""

        @classmethod
        def setUpClass(cls):
            """Load only explicitly supplied independent reference and C library.

            Declares the C signatures of ssc_mask_variance_cov,
            ssc_shell_response_cov and gaussian_project_cov, and saves the
            caller's OpenMP thread count.
            """

            cls.reference = reference
            cls.library = ctypes.CDLL(ci.__file__)

            # The C signatures distinguish flat double arrays from arrays of row
            # pointers.
            integer = ctypes.c_int
            real = ctypes.c_double
            pointer = ctypes.POINTER(real)
            rows = ctypes.POINTER(pointer)
            cls.library.ssc_mask_variance_cov.argtypes = [
                integer,
                integer,
                real,
                pointer,
                pointer,
                rows,
                pointer,
            ]
            cls.library.ssc_mask_variance_cov.restype = None

            # The shell response and projection use live row buffers that must outlast
            # each C call.
            cls.library.ssc_shell_response_cov.argtypes = [
                integer,
                integer,
                pointer,
                pointer,
                rows,
                rows,
                rows,
                rows,
            ]
            cls.library.ssc_shell_response_cov.restype = None
            cls.library.gaussian_project_cov.argtypes = [
                integer,
                integer,
                integer,
                rows,
                rows,
                pointer,
                rows,
                rows,
            ]
            cls.library.gaussian_project_cov.restype = None
            cls.library.omp_set_num_threads.argtypes = [integer]
            cls.library.omp_set_num_threads.restype = None
            cls.original_threads = omp_max_threads(cls.library)

        @classmethod
        def tearDownClass(cls):
            """Restore the thread setting that was active before these tests."""
            cls.library.omp_set_num_threads(cls.original_threads)

        def variance(
            self,
            mask,  # mask power spectrum from the monopole upward
            area,  # survey footprint area [sr]
            distance,  # comoving distance of each radial node
            power,  # linear power at (L + 1/2)/chi for each node and multipole
        ):
            """Call C for an explicit power table and preserve an output canary.

            Arguments:
              mask     = harmonic spectrum C_L of the mask, L = 0..L_max.
              area     = footprint area [sr].
              distance = comoving distance of each radial node.
              power    = linear power [n_node, L_max + 1] at k = (L + 1/2)/chi.

            Returns:
              sigma_b^2 at each node; two extra NaN slots must survive.
            """
            output = np.full(len(distance)+2, np.nan)
            self.library.ssc_mask_variance_cov(
                len(distance),
                len(mask),
                area,
                vector_pointer(mask),
                vector_pointer(distance),
                ssc_row_pointers(power),
                vector_pointer(output),
            )
            self.assertTrue(np.all(np.isnan(output[len(distance):])))
            return output[:len(distance)].copy()

        def response(
            self,
            distance,  # comoving distance of each radial node
            signal,  # projected signal for each observable row
            pair,  # pair windows [n_row, n_node]
            mean,  # sum of the mean-density windows of the two galaxy legs
            dp,  # power response dP/d(delta_b) [n_row, n_node]
        ):
            """Call C with padded writable rows; return only the physical entries.

            Arguments:
              distance = comoving distance of each radial node [n_node].
              signal   = the projected signal of each row [n_row].
              pair     = pair window of each row [n_row, n_node].
              mean     = mean-density window, sum of the two galaxy legs.
              dp       = power response dP/d(delta_b) [n_row, n_node].

            Returns:
              the shell response [n_row, n_node].
            """
            output = np.full((len(signal), len(distance)+3), np.nan)
            self.library.ssc_shell_response_cov(
                len(signal),
                len(distance),
                vector_pointer(distance),
                vector_pointer(signal),
                ssc_row_pointers(pair),
                ssc_row_pointers(mean),
                ssc_row_pointers(dp),
                ssc_row_pointers(output),
            )
            self.assertTrue(np.all(np.isnan(output[:, len(distance):])))
            return output[:, :len(distance)].copy()

        def project(
            self,
            left,  # left response rows [n_left, n_node]
            right,  # right response rows [n_right, n_node]
            weights,  # integration weight at each radial node
        ):
            """Reuse the production SIMD projection for any common integration axis.

            Arguments: left/right [nrow,nnode], weights [nnode].
            Returns: integral left_i * right_j * weights, with no BLAS call.
            """
            scratch = np.empty_like(left)
            output = np.empty((len(left), len(right)))
            self.library.gaussian_project_cov(
                len(left),
                len(right),
                len(weights),
                ssc_row_pointers(left),
                ssc_row_pointers(right),
                vector_pointer(weights),
                ssc_row_pointers(scratch),
                ssc_row_pointers(output),
            )
            return output

        def test_cap_harmonics_and_raw_normalization(self):
            """Check the cap coefficients against 60-digit direct angular integrals."""
            import mpmath as mp

            # A spherical cap with the diagnostic area converted to sr. Its
            # mask harmonics are C_L = pi [integral_edge^1 P_L(x) dx]^2, with
            # edge = cos(cap radius); mp.workdps(60) sets mpmath to 60 digits
            area = area_deg2*(np.pi/180)**2
            mask = self.reference.cap_mask(area_sr=area, ell_max=128)
            # Include the production harmonics used by the survey forecasts.
            from cosmolike_notebook_utils import covariance as cov

            np.testing.assert_allclose(
                actual=cov.cap_mask(area_sr=area, ell_max=128),
                desired=mask,
                rtol=1.e-13,
                atol=1.e-15 * mask[0],
            )
            with mp.workdps(60):
                edge = 1-mp.mpf(area)/(2*mp.pi)
                for ell in (
                    0,
                    1,
                    2,
                    7,
                    31,
                    64,
                    128,
                ):
                    def legendre(x):
                        """Hold the multipole fixed while integrating over cos(theta)."""
                        return mp.legendre(ell, x)

                    integral = mp.quad(legendre, [edge, 1])
                    expected = float(mp.pi*integral**2)
                    self.assertAlmostEqual(
                        mask[ell]/expected,
                        1.0,
                        delta=1.e-10,
                    )
            distance = np.array([
                0.2,
                0.5,
                1.1,
            ])
            power = np.ones((3, len(mask)))
            actual = self.variance(
                mask=mask,
                area=area,
                distance=distance,
                power=power,
            )
            expected = self.reference.mask_variance(
                mask_cl=mask,
                area_sr=area,
                distance=distance,
                power=power,
            )
            np.testing.assert_allclose(
                actual,
                expected,
                rtol=3.e-14,
            )
            # Multiplying W by c multiplies both C_L by c^2 and area by c.
            # The normalized survey average and its variance must not change.
            rescaled = self.variance(
                mask=mask*9,
                area=area*3,
                distance=distance,
                power=power,
            )
            np.testing.assert_allclose(
                actual,
                rescaled,
                rtol=3.e-14,
            )

        def test_white_power_mask_closed_form_and_units(self):
            """A band-limited mask has an exact sky integral of W^2.

            W=1+alpha*P_2 has only L=0 and L=2. With constant P the spherical
            mask sum is P*integral(W^2)/[area^2*f_K^2]. This tests the (2L+1)
            multiplicity independently of the cap recurrence.
            """

            # A white power spectrum gives a closed mask-variance sum with a known
            # multipole weight.
            alpha = 0.6
            area = 4*np.pi
            mask = np.array([
                4*np.pi,
                0.0,
                4*np.pi*alpha**2/25,
            ])
            distance = np.array([
                0.1,
                0.6,
                1.0,
                1.2,
                1.7,
            ])
            power = np.full((len(distance), 3), 0.004)
            actual = self.variance(
                mask=mask,
                area=area,
                distance=distance,
                power=power,
            )
            expected = 0.004*(1+alpha**2/5)/(4*np.pi*distance**2)
            np.testing.assert_allclose(
                actual,
                expected,
                rtol=3.e-15,
            )

            # Converting distance and power units must leave the physical variance
            # transformation consistent.
            scale = 4282.7494  # example c/H0 in Mpc
            converted = self.variance(
                mask=mask,
                area=area,
                distance=distance*scale,
                power=power*scale**3,
            )
            np.testing.assert_allclose(
                converted/scale,
                actual,
                rtol=3.e-15,
            )

        def test_estimator_derivative_and_unit_invariance(self):
            """Differentiate an actual projected estimator, including its two means."""
            generator = np.random.default_rng(seed=13026994)
            nrow = 7
            nnode = 19  # exercises the scalar tail and padded output
            distance = np.linspace(
                0.1,
                1.4,
                nnode,
            )
            weights = np.full(nnode, 0.07)
            pair = generator.normal(size=(nrow, nnode))
            mean_a = generator.normal(size=(nrow, nnode))
            mean_b = generator.normal(size=(nrow, nnode))
            mean = mean_a+mean_b
            power = generator.uniform(
                0.1,
                0.3,
                size=(nrow, nnode),
            )
            dp = generator.uniform(
                0.2,
                0.8,
                size=(nrow, nnode),
            )
            signal = np.sum(pair*power/distance**2*weights, axis=1)
            actual = self.response(
                distance=distance,
                signal=signal,
                pair=pair,
                mean=mean,
                dp=dp,
            )
            expected = self.reference.shell_response(
                distance=distance,
                signal=signal,
                pair_window=pair,
                mean_window=mean,
                response_power=dp,
            )
            np.testing.assert_allclose(
                actual,
                expected,
                rtol=1.e-13,
                atol=1.e-14,
            )
            direction = generator.normal(size=nnode)
            step = 1.e-5
            values = []
            for sign in (-1, 1):
                delta = sign*step*direction
                numerator = np.sum(pair*(power+dp*delta)/distance**2*weights, axis=1)
                normalization_a = 1+np.sum(mean_a*weights*delta, axis=1)
                normalization_b = 1+np.sum(mean_b*weights*delta, axis=1)
                values.append(numerator/(normalization_a*normalization_b))
            finite_difference = (values[1]-values[0])/(2*step)
            predicted = np.sum(actual*weights*direction, axis=1)
            np.testing.assert_allclose(
                predicted,
                finite_difference,
                rtol=2.e-8,
            )
            # a change of length unit (c/H0 in Mpc for h = 0.7) rescales each
            # input by its length dimension; the response must follow
            scale = 4282.7494
            converted = self.response(
                distance=distance*scale,
                signal=signal,
                pair=pair/scale**2,
                mean=mean/scale,
                dp=dp*scale**3,
            )
            np.testing.assert_allclose(
                converted*scale,
                actual,
                rtol=2.e-13,
                atol=1.e-13,
            )

        def test_narrow_slice_mean_subtraction(self):
            """Two biased galaxies in one constant slice recover -(b_A+b_B)*P."""
            # The narrow slice makes the mean-density subtraction large enough to test directly.
            width = 0.15
            distance = np.full(9, 0.7)
            bias_a = 1.4
            bias_b = 1.8
            power = 0.004
            dp = np.full((1, 9), 0.013)
            pair = np.full((1, 9), bias_a*bias_b/width**2)
            mean = np.full((1, 9), (bias_a+bias_b)/width)
            signal = np.array([bias_a*bias_b*power/(distance[0]**2*width)])
            actual = self.response(
                distance=distance,
                signal=signal,
                pair=pair,
                mean=mean,
                dp=dp,
            )
            expected = pair*(dp-(bias_a+bias_b)*power)/distance**2
            np.testing.assert_allclose(
                actual,
                expected,
                rtol=2.e-14,
            )

        def test_limber_and_correlated_projection(self):
            """Check S K S^T, signed correlations and non-Limber-compatible factors."""
            generator = np.random.default_rng(seed=171107467)
            response = generator.normal(size=(13, 31))
            radial = generator.uniform(
                0.01,
                0.03,
                size=31,
            )
            sigma2 = generator.uniform(
                0.02,
                0.04,
                size=31,
            )
            weights = radial*sigma2
            actual = self.project(
                left=response,
                right=response,
                weights=weights,
            )
            expected = self.reference.project_limber(
                response=response,
                radial_weights=radial,
                sigma2=sigma2,
            )
            np.testing.assert_allclose(
                actual,
                expected,
                rtol=2.e-13,
                atol=1.e-16,
            )
            # The diagonal shell kernel has sigma^2/dchi, not sigma^2*dchi:
            # both radial integrations are explicit in the general formula.
            general = self.reference.project_correlated(
                response=response,
                radial_weights=radial,
                background=np.diag(sigma2/radial),
            )
            np.testing.assert_allclose(
                actual,
                general,
                rtol=2.e-13,
                atol=1.e-16,
            )
            factor = generator.normal(size=(17, 31))  # K = factor.T @ factor
            modes = self.project(
                left=response,
                right=factor,
                weights=radial,
            )
            correlated = self.project(
                left=modes,
                right=modes,
                weights=np.ones(17),
            )
            expected = self.reference.project_correlated(
                response=response,
                radial_weights=radial,
                background=factor.T @ factor,
            )
            np.testing.assert_allclose(
                correlated,
                expected,
                rtol=2.e-13,
                atol=1.e-16,
            )
            # both matrices are positive semidefinite correlation matrices
            # that still contain negative (anti-correlated) entries
            for covariance in (actual, correlated):
                scale = np.sqrt(np.diag(covariance))
                correlation = covariance/np.outer(scale, scale)
                self.assertGreaterEqual(np.linalg.eigvalsh(correlation)[0], -1.e-12)
                self.assertLess(np.min(correlation), 0.0)

        def test_subblocks_preserve_cross_correlations(self):
            """Separate rectangular calls must reconstruct one common SSC matrix.

            A Python survey driver may assign these blocks to different MPI
            processes. The C projection receives ordinary arrays and uses only
            OpenMP. Uneven block boundaries exercise the SIMD edge groups.
            Cross blocks must be computed even if their catalogs differ.
            """
            generator = np.random.default_rng(seed=20261004)
            response = generator.normal(size=(13, 31))
            weights = generator.uniform(
                low=0.01,
                high=0.03,
                size=31,
            )
            expected = self.reference.project_limber(
                response=response,
                radial_weights=weights,
                sigma2=np.ones(shape=31),
            )
            boundaries = (
                0,
                3,
                7,
                13,
            )
            for threads in (
                1,
                2,
                4,
                8,
            ):
                self.library.omp_set_num_threads(threads)
                complete = self.project(
                    left=response,
                    right=response,
                    weights=weights,
                )
                assembled = np.full_like(a=complete, fill_value=np.nan)

                # Both covariance indices need full coverage. Computing only
                # matching diagonal blocks discards shared background modes.
                for left in range(len(boundaries)-1):
                    rows = slice(boundaries[left], boundaries[left+1])
                    for right in range(len(boundaries)-1):
                        columns = slice(boundaries[right], boundaries[right+1])
                        assembled[rows, columns] = self.project(
                            left=response[rows],
                            right=response[columns],
                            weights=weights,
                        )
                np.testing.assert_array_equal(x=assembled, y=complete)
                np.testing.assert_allclose(
                    actual=assembled,
                    desired=expected,
                    rtol=2.e-13,
                    atol=1.e-16,
                )
                # the Cholesky factorization exists only for a positive
                # definite matrix; numpy raises LinAlgError otherwise
                np.linalg.cholesky(a=assembled)

        def test_repetition_and_threads(self):
            """Odd shapes exercise SIMD tails; all outputs are bitwise repeatable."""

            # Odd distance and row counts exercise tails in the variance, response and
            # projection kernels.
            generator = np.random.default_rng(seed=20261003)
            mask = self.reference.cap_mask(area_sr=1.7, ell_max=1024)
            distance = np.linspace(
                0.05,
                1.3,
                33,
            )
            power = generator.uniform(
                0.01,
                0.03,
                size=(33, len(mask)),
            )
            pair = generator.normal(size=(11, 33))
            mean = generator.normal(size=(11, 33))
            dp = generator.uniform(
                0.01,
                0.03,
                size=(11, 33),
            )
            signal = generator.uniform(
                0.01,
                0.03,
                size=11,
            )

            # Compare complete output tuples after cycling thread counts, including a
            # return to earlier sizes.
            first = None
            for threads in (
                1,
                4,
                8,
                1,
                8,
            ):
                self.library.omp_set_num_threads(threads)

                # The three kernels run in sequence because the projected covariance
                # consumes the variance and response.
                sigma = self.variance(
                    mask=mask,
                    area=1.7,
                    distance=distance,
                    power=power,
                )
                phi = self.response(
                    distance=distance,
                    signal=signal,
                    pair=pair,
                    mean=mean,
                    dp=dp,
                )
                cov = self.project(
                    left=phi,
                    right=phi,
                    weights=sigma*0.01,
                )
                result = (
                    sigma,
                    phi,
                    cov,
                )

                # Array equality detects even a one-bit change after the OpenMP team
                # size changes.
                if first is None:
                    first = result
                for actual, expected in zip(result, first):
                    np.testing.assert_array_equal(actual, expected)


    return SuperSampleCovariance


def build_masked_array_rejection(ci):
    """Bind the mask rejection check to a cluster-enabled interface.

    The native input validator terminates the process. Each array position
    therefore runs in a child process, where the diagnostic must name the
    rejected argument. Other inputs have the right dtype, so conversion
    cannot hide a missing mask check behind a binding error.

    Arguments:
      ci = compiled survey interface with cluster covariance bindings.

    Returns:
      One parametrized pytest function covering all array arguments of the
      29 production covariance functions and the catalog handoff in Python.
    """
    from ..worker_process import run_worker
    import json
    import sys

    # A and J mean float64 and int32 arrays. Lowercase letters mean scalar
    # int, float and bool arguments. Each token keeps the Python argument
    # name next to its type so the child can identify one masked position.
    cases = {
        "covariance_project": "A:left A:right A:weight",
        "covariance_gaussian_wick": (
            "A:cross_spectra A:cross_noise i:ell_min f:fsky "
            "b:include_noise_noise"),
        "covariance_realspace_operator": "A:edges_rad i:ell_max i:nquad",
        "covariance_bandpower_operator": (
            "J:first J:last i:ell_min i:nell"),
        "covariance_noise_pair": (
            "i:probe_left i:probe_right J:fields A:noise_ab "
            "f:pair_area_sr2"),
        "covariance_mask_pair_area": (
            "A:edges_rad A:mask_cl f:area_sr A:scalar_kernel"),
        "covariance_gaussian_real": (
            "A:spectra A:noise J:rows A:operators i:ell_min "
            "f:area_sr A:pair_area_sr2 A:b_spectra"),
        "covariance_gaussian_fourier": (
            "A:spectra A:noise J:pairs A:operators i:ell_min "
            "f:area_sr"),
        "covariance_ssc_mask_variance": (
            "A:mask_cl f:area_sr A:distance A:power"),
        "covariance_ssc_shell_response": (
            "A:distance A:signal A:pair_window A:mean_window "
            "A:power_response"),
        "covariance_halo_moments": (
            "A:a A:k A:lnm_edges i:nquad b:pair_moments"),
        "covariance_power": "f:a A:k b:linear",
        "covariance_power_logk": "f:a A:log10k f:shift",
        "covariance_tree_averages": (
            "A:k A:pk A:corner A:weight A:ps"),
        "covariance_tree_averages_logk": (
            "A:k A:pk A:corner A:weight f:a A:log10s f:shift"),
        "covariance_halo_trispectrum": (
            "A:pk A:i11 A:moments A:tree"),
        "covariance_halo_response": (
            "A:inputs f:growth_coefficient f:dilation_coefficient "
            "b:fractional"),
        "covariance_project_connected": (
            "J:probes A:pair_window A:projected A:measure"),
        "covariance_limber_spectra": (
            "A:ell A:a_edges i:nquad i:nwindow b:include_ia "
            "b:include_rsd b:linear i:nonlimber_lmax "
            "i:nonlimber_nchi f:nonlimber_chi_min b:include_oneloop "
            "i:nonlimber_lowrank_rank"),
        "covariance_counts_shell": (
            "A:distance A:density A:derivative f:area_sr"),
        "covariance_cluster_spectra": (
            "A:ell A:distance A:dchi A:base A:window A:bias "
            "A:power A:profile J:richness i:nlens"),
        "covariance_cluster_moments": "A:weight A:bias A:profile",
        "covariance_cluster_all_pairs": (
            "A:ell A:a A:distance A:dchi A:base A:window A:bias "
            "J:richness i:nlens A:result"),
        "covariance_cluster_halo_samples": "A:a A:k A:lnm A:dlnm",
        "covariance_cluster_nonlimber": (
            "A:a_edges i:nquad i:nwindow b:include_rsd "
            "i:nonlimber_lmax i:nonlimber_nchi f:nonlimber_chi_min"),
        "phi_cluster": "A:z",
        "ncl_richness": "A:a",
        "bcl_richness": "A:a",
        "pcm_1h_richness": "A:k A:a",
    }
    assert 29 == len(cases)
    parameters = []
    for binding, text in cases.items():
        tokens = [part.split(":") for part in text.split()]
        for kind, argument in tokens:
            if kind in ("A", "J"):
                parameters.append((binding, argument, tokens))
    # The Python forecast must also preserve both original catalog masks
    # before they reach the new all-pairs binding.
    for field in ("window", "bias"):
        parameters.append(("all_pairs_spectra", field, []))

    program = """\
import importlib.util
import json
import sys
import numpy as np

name, path, binding, target, encoded = sys.argv[1:]
spec = importlib.util.spec_from_file_location(name, path)
interface = importlib.util.module_from_spec(spec)
spec.loader.exec_module(interface)
if binding == "all_pairs_spectra":
    from cosmolike_notebook_utils.covariance.forecast_cluster import all_pairs_spectra

    snapshot = dict(geometry=np.ones((4, 1)), nlens=1,
                    windows=np.ones((3, 1, 1)), spectra=np.ones((1, 1, 1)))
    catalogs = dict(window=np.ones((1, 1)), bias=np.ones((1, 1)),
                    nrichness=1, ncluster_z=1)
    catalogs[target] = np.ma.masked_array(catalogs[target], mask=False)
    all_pairs_spectra(interface.covariance, np.array([2.]), snapshot, catalogs)
    raise AssertionError("the forecast discarded a catalog mask")
arguments = []
for kind, argument in json.loads(encoded):
    if kind in ('A', 'J'):
        dtype = np.float64 if kind == 'A' else np.int32
        value = np.ones(1, dtype=dtype)
        if argument == target:
            value = np.ma.masked_array(value, mask=[True])
    elif kind == 'i':
        value = 2
    elif kind == 'f':
        value = 0.5
    else:
        value = False
    arguments.append(value)
getattr(interface.covariance, binding)(*arguments)
"""

    @pytest.mark.parametrize(
        "binding,argument,tokens", parameters,
        ids=[f"{name}-{field}" for name, field, _ in parameters],
    )
    def test_masked_array_storage_cov(binding, argument, tokens):
        """Each borrowed array retains its mask until storage_cov rejects it.

        Arguments:
          binding = production covariance function name.
          argument = name of the masked input under test.
          tokens = ordered argument names and dtype markers.

        Returns:
          Nothing; the child process must exit with a storage diagnostic.
        """
        result = run_worker(
            args=[sys.executable, "-c", program, ci.__name__, ci.__file__,
                  binding, argument, json.dumps(tokens)],
            capture_output=True, text=True, timeout=30,
        )
        output = result.stdout + result.stderr
        assert 0 != result.returncode, (binding, argument, output)
        assert "storage_cov" in output, (binding, argument, output)
        assert f"{argument} must be" in output, output

    return test_masked_array_storage_cov


def build_covariance_count_boundaries(ci):
    """Bind tiny-input tests for C covariance dimension overflow guards.

    C receives large integer counts with null data pointers. A production
    binding receives a zero-byte NumPy array whose shape exceeds int range.
    Each case must fail at its entry guard before reading or allocating;
    a child process contains any native abort.

    Arguments:
      ci = compiled cluster-enabled survey interface.

    Returns:
      One parametrized pytest function for axis, pair and row limits.
    """
    import sys
    from ..worker_process import run_worker

    program = """\
import ctypes
import sys

path, case = sys.argv[1:]
library = ctypes.CDLL(path)
integer = ctypes.c_int
pointer = ctypes.c_void_p
if case == 'limber_pairs':
    function = library.limber_cluster_cov
    function.argtypes = [integer, pointer, integer, pointer, pointer,
                         integer, integer, pointer, integer, pointer,
                         pointer, pointer, pointer, pointer, pointer]
    function(1, None, 1, None, None, 1, 0, None, 65535,
             None, None, None, None, None, None)
else:
    function = library.moments_cluster_cov
    function.argtypes = [integer, integer, integer, integer,
                         pointer, pointer, pointer, pointer,
                         pointer, pointer]
    if case == 'moment_rows':
        function(46341, 46341, 1, 1, None, None, None,
                 None, None, None)
    else:
        function(1, 1, 65536, 1, None, None, None,
                 None, None, None)
"""

    binding_program = """\
import importlib.util
import sys
import numpy as np

name, path = sys.argv[1:]
spec = importlib.util.spec_from_file_location(name, path)
interface = importlib.util.module_from_spec(spec)
spec.loader.exec_module(interface)
large = 2**31
weight = np.empty((large, 0, 0), dtype=np.float64)
bias = np.empty((large, 0), dtype=np.float64)
profile = np.empty((large, 0, 0), dtype=np.float64)
interface.covariance.covariance_cluster_moments(weight, bias, profile)
"""

    @pytest.mark.parametrize(
        "case,diagnostic", [
            ("limber_pairs", "limber_cluster_cov pair count"),
            ("moment_rows", "moments_cluster_cov row or pair count"),
            ("moment_pairs", "moments_cluster_cov row or pair count"),
            ("binding_states", "states: dimension exceeds int range"),
        ],
    )
    def test_covariance_count_boundaries(case, diagnostic):
        """Overflowing counts stop before allocations or pointer reads.

        Arguments:
          case = integer count combination to test.
          diagnostic = required C rejection message prefix.

        Returns:
          Nothing; each child must exit with the named diagnostic.
        """
        command = ([sys.executable, "-c", binding_program,
                    ci.__name__, ci.__file__]
                   if "binding_states" == case
                   else [sys.executable, "-c", program, ci.__file__, case])
        result = run_worker(
            args=command, capture_output=True, text=True, timeout=30,
        )
        output = result.stdout + result.stderr
        assert 0 != result.returncode, (case, output)
        assert diagnostic in output, (case, output)

    return test_covariance_count_boundaries
