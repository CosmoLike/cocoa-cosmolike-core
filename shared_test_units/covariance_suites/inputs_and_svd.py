"""Check the inputs and radial operators used by survey covariance kernels.

How to read this module
-----------------------

Start with ``build_fftlog`` for the radial Bessel transform and ``HaloInputs``
for the C-facing mass and power tables. The IA and mask sections check
intrinsic-alignment spectra and sky geometry. The non-Limber and operator
sections test angular projection directly; ``build_svd`` checks a compressed
power-table approximation, followed by the low-mass extrapolation check.
Project modules bind these factories to their compiled interface and expose
the returned tests to pytest.

Glossary: a radial kernel weights matter along the line of sight. A Bessel
transform projects it to angular multipoles; FFTLog evaluates that transform
using a Fourier expansion in log distance. Limber is a simpler angular
approximation; the non-Limber tests compare with direct Bessel sums. SVD
compresses a table into a small number of orthogonal modes. IA means
intrinsic alignment of galaxy shapes. ``ctypes`` passes live NumPy arrays
to C, so their shape, stride and lifetime matter at that boundary.

With Cocoa's Python environment active, from Cocoa run a focused example::

  python -m pytest -q \
    projects/lsst_y1/tests/covariance/test_covariance_nonlimber.py \
    -k direct_bessel_reference
"""

import ctypes
from pathlib import Path
import unittest
from contextlib import contextmanager
import sys

import numpy as np
import pytest
from scipy.special import (
    hyp1f1,
    spherical_jn,
    eval_legendre,
)
from cosmolike_notebook_utils.covariance import halo_mass_edges

from ..worker_process import omp_max_threads, run_worker
from .. import assert_aborts
from . import preserve_omp_threads, reference
from shared_test_units.covariance_fom_and_checks import (
    direct_nonlinear_gg,
    gg_relative_error,
)


# Check covariance spectra and the radial transforms used in their projection.
#
# The non-Limber covariance projects radial functions f(chi) onto
# spherical Bessel functions,
#
#     T_l(k) = integral dln(chi) f(chi) j_l(k chi)         (power 0),
#     T_l(k) = integral dln(chi) f(chi) j_l(k chi)/(k chi)^2   (power 2,
#              the lensing form, where f carries a factor chi^2),
#
# computed with FFTLog (cosmolike/covariances/spectra_cov.c): f is Fourier
# transformed in ln(chi), and each Fourier mode's Bessel integral is known
# analytically. For f(chi) = chi^(l+3+p) exp(-alpha (chi^2 - 1)) the
# integral has a closed form, which the first test compares with; the
# second checks the lensing kernel near the observer (chi -> 0).
#
# These tests use the project's ordinary compiled C library, called through
# ctypes (Python's interface to C functions: argtypes and restype declare
# each function's C signature). They do not need survey inputs, CAMB, a
# developer's external library, or an FFT reference.


def row_addresses(values):
    """Expose contiguous NumPy rows only for this test of the public C API.

    Arguments:
      values = 2D float64 C-ordered array (kept alive by the caller).

    Returns:
      ctypes array of pointers, one to the first element of each row
      (the C type double**).
    """
    pointer = ctypes.POINTER(ctypes.c_double)
    result = (pointer*len(values))()
    for index, row in enumerate(values):
        result[index] = row.ctypes.data_as(pointer)
    return result


def build_fftlog(
    ci,  # compiled survey interface
    setup,  # project input helpers
):
    """Bind the fftlog checks to one survey.

    Arguments:
      ci = compiled survey interface.
      setup = two-bin test input helpers bound to this project.

    Returns:
      tuple, in positional order:
        1. transform_library: test setup exposing the bound native FFTLog calls.
        2. test_gaussian_bessel_integrals
        3. test_lensing_observer_endpoint
        4. CovarianceSpectra
    """
    @pytest.fixture
    def transform_library():
        """Describe the C array boundary and restore the caller's OpenMP team.

        A pytest setup: a test that names transform_library as an argument
        receives the value at the yield; the lines after the yield run when
        that test ends, restoring the OpenMP thread count.

        Yields:
          the compiled library opened with ctypes, with the signatures of
          fftlog_create_cov, fftlog_execute_cov and fftlog_free_cov declared.
        """

        # Bind the native transform once so the test calls its C entry points with exact
        # types.
        library = ctypes.CDLL(ci.__file__)
        double_pointer = ctypes.POINTER(ctypes.c_double)
        rows = ctypes.POINTER(double_pointer)

        # Pointer signatures specify the array nesting expected by the native transform.
        library.fftlog_create_cov.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            rows,
        ]

        # Creation returns an opaque native handle that execute and free both reuse.
        library.fftlog_create_cov.restype = ctypes.c_void_p
        library.fftlog_execute_cov.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            rows,
            ctypes.POINTER(rows),
        ]
        library.fftlog_free_cov.argtypes = [ctypes.c_void_p]

        # Restore the original OpenMP limit even when a transform check raises.
        original = omp_max_threads(library)
        try:
            yield library
        finally:
            ci.set_omp_threads(original)


    def project(
        library,  # native transform library initialized for this check
        chi,  # log-spaced radial grid
        radial,  # radial functions [n_field, n_chi]
        powers,  # kernel denominator power per field: 0 or 2
        first,  # first multipole of the block
        count,  # number of consecutive multipoles
        threads,  # OpenMP thread count for the transform
    ):
        """Execute twice with one workspace; outputs remain owned by NumPy.

        Arguments:
          library = compiled library supplied by transform_library.
          chi     = log-spaced radial grid.
          radial  = 2D array [n_field, len(chi)] of radial functions f(chi).
          powers  = per field, 0 (j_l kernel) or 2 (j_l/(k chi)^2 kernel).
          first   = first multipole of the block.
          count   = number of consecutive multipoles, first to first + count - 1.
          threads = OpenMP thread count for the call.

        Returns:
          (wave [count, nk], transfer [count, n_field, nk]): the k grid and
          T_l(k) of every field, one row per multipole.
        """
        ci.set_omp_threads(threads)
        # FFTLog layout: the physical interval is padded by as many empty
        # samples on each side (zeros separating periodic copies), the FFT
        # length is 4x the interval count, and `extra` k samples are read
        # beyond each end of the physical range
        intervals = len(chi)-1
        padding = intervals
        extra = intervals//4
        nfft = 4*intervals
        nk = len(chi)+2*extra
        spacing = np.log(chi[1]/chi[0])
        powers = np.asarray(powers, dtype=np.int32)
        workspace = library.fftlog_create_cov(
            len(chi),
            padding,
            nfft,
            extra,
            chi[0],
            spacing,
            len(radial),
            powers.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            row_addresses(values=radial),
        )
        wave = np.empty((count, nk))
        transfer = np.empty((
            count,
            len(radial),
            nk,
        ))
        rows = ctypes.POINTER(ctypes.POINTER(ctypes.c_double))
        planes = (rows*count)()
        owners = []
        for index in range(count):
            addresses = row_addresses(values=transfer[index])
            owners.append(addresses)
            planes[index] = addresses
        try:
            # A different preceding multipole must not leave its kernels in
            # the workspace, and inverse FFTs must not overwrite saved forwards.
            library.fftlog_execute_cov(
                workspace,
                first+19,
                count,
                row_addresses(values=wave),
                planes,
            )
            library.fftlog_execute_cov(
                workspace,
                first,
                count,
                row_addresses(values=wave),
                planes,
            )
        finally:
            library.fftlog_free_cov(workspace)
        return wave, transfer


    # pytest runs the test once per value of first (three multipole blocks)
    @pytest.mark.parametrize("first", [
        2,
        32,
        96,
    ])
    def test_gaussian_bessel_integrals(
        transform_library,  # native transform library initialized for this check
        first,  # first multipole of the block
    ):
        """Check normalization, both kernels, parity recurrence and team reuse.

        "Parity recurrence": the C code computes the Bessel-integral factors
        of the first even and odd multipoles and steps two multipoles at a
        time, so l = first, first + 1 and first + 15 test both sequences.
        "Team reuse": the result at 8 threads must equal the 1-thread result
        bit for bit. The pass limit 1e-8 of the peak is the accuracy of the
        FFTLog sampling (2049 nodes over eight decades).
        """
        chi = np.geomspace(
            1.e-4,
            1.e4,
            2049,
        )
        count = 16
        multipoles = (
            first,
            first+1,
            first+15,
        )
        radial = []
        powers = []
        for ell in multipoles:
            for power in (0, 2):
                alpha = (ell+3+power)/2
                radial.append(np.exp((ell+3+power)*np.log(chi)-alpha*(chi**2-1)))
                powers.append(power)
        radial = np.asarray(radial)
        reference = None
        for threads in (1, 8):
            wave, transfer = project(
                library=transform_library,
                chi=chi,
                radial=radial,
                powers=powers,
                first=first,
                count=count,
                threads=threads,
            )
            if reference is None:
                reference = transfer.copy()
            else:
                np.testing.assert_array_equal(transfer, reference)
            field = 0
            for ell in multipoles:
                for power in (0, 2):
                    k = wave[ell-first]
                    alpha = (ell+3+power)/2
                    # the closed form of the integral, written as a
                    # logarithm to avoid overflow at large l
                    logarithm = (
                        alpha+0.5*np.log(np.pi)+(ell-power)*np.log(k)
                        -(ell+2)*np.log(2)-(ell+1.5)*np.log(alpha)
                        -k**2/(4*alpha)
                    )
                    exact = np.exp(logarithm)
                    error = np.max(np.abs(transfer[ell-first, field]-exact))
                    print(
                        f"ell={ell}, p={power}: peak-scaled error {error/np.max(exact):.3e}",
                    )
                    assert 1.e-8 > error/np.max(exact)
                    field += 1


    def test_lensing_observer_endpoint(transform_library):
        """A chi^2 lensing weight stays regular when the Bessel kernel holds x^-2.

        The radial function chi^2 exp(-chi^2) with the j_l/(k chi)^2 kernel
        at l = 2 integrates to the confluent hypergeometric function
        1F1(1; 7/2; -k^2/4)/30 (scipy's hyp1f1); the grid starts at
        chi = 1e-6, close to the observer, where a chi^-2 factor would blow
        up if the kernel and the weight were not combined.
        """
        # The analytic endpoint exposes any loss of the observer contribution.
        chi = np.geomspace(
            1.e-6,
            10.0,
            2049,
        )
        radial = (chi**2*np.exp(-chi**2))[None, :]
        wave, transfer = project(
            library=transform_library,
            chi=chi,
            radial=radial,
            powers=[2],
            first=2,
            count=1,
            threads=8,
        )
        exact = hyp1f1(
            1.0,
            3.5,
            -wave[0]**2/4,
        )/30
        assert 2.e-9 > np.max(np.abs(transfer[0, 0]-exact))/np.max(exact)


    # Validate covariance-owned all-pairs Limber spectra on shared survey inputs.
    #
    # The Gaussian covariance needs the Limber angular spectrum of every pair of
    # fields, C_l^AB = integral dchi W_A(chi) W_B(chi) P((l + 1/2)/chi)/chi^2
    # (with the radial windows W of galaxy density, magnification, lensing,
    # intrinsic alignment and, optionally, redshift-space distortions, RSD).
    # covariance_limber_spectra computes all ten pairs of the four fields
    # (fields 0-1 lenses, 2-3 sources) on one shared set of radial nodes.
    #
    # Tests create a two-lens, two-source artificial survey and its CAMB tables
    # in a temporary directory (survey_and_cli.py). This exposes overlapping
    # lens bins independently of the full forecast configuration. The
    # independent reference (reference.py in
    # shared_test_units/covariance_suites/) receives the archived CAMB
    # tables and the C window samples; quadrature refinement is checked
    # separately. A few core C functions are called directly through ctypes
    # (argtypes and restype declare their C signatures).

    class CovarianceSpectra(unittest.TestCase):
        """Audit shared-node integration, signed weights, units, and determinism."""

        @classmethod
        def setUpClass(cls):
            """Install the archived fiducial through the normal project setters."""
            import tempfile

            # a temporary folder removed by the class cleanup (addClassCleanup
            # runs it after the last test of the class, pass or fail)
            temporary = tempfile.TemporaryDirectory(prefix="cocoa_covariance_")
            cls.addClassCleanup(temporary.cleanup)
            directory = Path(temporary.name)
            setup.create_inputs(directory=directory/"inputs")
            cls.ci = ci
            cls.reference = reference
            cls.configuration = setup.initialize(ci=ci, directory=directory/"inputs")
            cls.edges = setup.panel_edges(configuration=cls.configuration)
            with np.load(directory/"inputs/camb.npz") as archive:
                cls.tables = {}
                for name in archive.files:
                    cls.tables[name] = archive[name].copy()
            # The exact shared input readers are public C APIs, not diagnostic
            # wrappers added to the core. They supply an independent RSD input.
            cls.library = ctypes.CDLL(ci.__file__)
            cls.library.W_RSD.argtypes = [ctypes.c_double]*3+[ctypes.c_int]
            cls.library.W_RSD.restype = ctypes.c_double
            cls.library.a_chi.argtypes = [ctypes.c_double]
            cls.library.a_chi.restype = ctypes.c_double
            cls.library.chi.argtypes = [ctypes.c_double]
            cls.library.chi.restype = ctypes.c_double
            for name in ("nz_lens_photoz", "nz_source_photoz"):
                function = getattr(cls.library, name)
                function.argtypes = [ctypes.c_double, ctypes.c_int]
                function.restype = ctypes.c_double
            cls.original_threads = omp_max_threads(cls.library)
            cls.ell = np.array([
                1.,
                2.,
                3.,
                10.,
                30.,
                100.,
                1000.,
                10000.,
                50000.,
            ])

        @classmethod
        def tearDownClass(cls):
            """Restore the caller's requested OpenMP worker count."""
            cls.ci.set_omp_threads(cls.original_threads)

        def compute(
            self,
            nquad=128,  # Gauss-Legendre nodes per scale-factor panel
            include_rsd=False,  # include redshift-space distortions
            linear=False,  # use the linear matter power spectrum
        ):
            """Return the public covariance spectrum snapshot for this configuration."""
            return self.ci.covariance_limber_spectra(
                ell=self.ell,
                a_edges=self.edges,
                nquad=nquad,
                include_ia=True,
                include_rsd=include_rsd,
                linear=linear,
            )

        def test_independent_contraction_and_units(self):
            """Check all ten pairs, both P choices, RSD, and a length-unit change."""
            for linear in (False, True):
                for include_rsd in (False, True):
                    result = self.compute(linear=linear, include_rsd=include_rsd)
                    geometry = result["geometry"]
                    power = self.reference.power_at_nodes(
                        archive=self.tables,
                        ell=self.ell,
                        geometry=geometry,
                        linear=linear,
                    )
                    rsd = None
                    # the RSD window of each lens at each multipole and node,
                    # read from the core: W_RSD(l + 1/2, a, a_shift, lens),
                    # with a_shift the scale factor at chi (l + 3/2)/(l + 1/2)
                    if include_rsd:
                        rsd = np.empty((
                            len(self.ell),
                            2,
                            geometry.shape[1],
                        ))
                        for index, ell in enumerate(self.ell):
                            for node, a in enumerate(geometry[0]):
                                shifted_chi = geometry[1, node]*(ell+1.5)/(ell+0.5)
                                a_shift = self.library.a_chi(shifted_chi)
                                for lens in range(2):
                                    rsd[index, lens, node] = self.library.W_RSD(
                                        ell+0.5,
                                        a,
                                        a_shift,
                                        lens,
                                    )
                    expected = self.reference.limber_matrix(
                        ell=self.ell,
                        geometry=geometry,
                        windows=result["windows"],
                        nlens=2,
                        power=power,
                        rsd=rsd,
                    )
                    # scale[l, i, j] = sqrt(C_ii C_jj) at each multipole (the
                    # einsum is an outer product per l): the errors are relative
                    # to the auto spectra, so near-zero crosses do not inflate them
                    scale = np.sqrt(
                        np.einsum(
                            "ei,ej->eij",
                            np.diagonal(
                                expected,
                                axis1=1,
                                axis2=2,
                            ),
                            np.diagonal(
                                expected,
                                axis1=1,
                                axis2=2,
                            ),
                        ),
                    )
                    np.testing.assert_array_less(
                        np.abs(result["spectra"]-expected),
                        2.e-12*scale+1.e-30,
                    )
                    # the same reference in Mpc (c/H0 = 2997.92458/0.7 Mpc for
                    # h = 0.7): the dimensionless C_l must not change
                    converted = self.reference.limber_matrix(
                        ell=self.ell,
                        geometry=geometry,
                        windows=result["windows"],
                        nlens=2,
                        power=power,
                        rsd=rsd,
                        distance_unit=2997.92458/0.7,
                    )
                    np.testing.assert_array_less(
                        np.abs(converted-expected),
                        1.e-12*scale+1.e-30,
                    )

        def test_extended_radial_rules(self):
            """All field pairs accept native GSL rules and match direct contraction."""

            # Check several native quadrature orders without changing the physical
            # windows.
            for count in (
                2048,
                4096,
                8192,
            ):

                # The direct contraction is an independent reference for each generated
                # grid.
                result = self.compute(nquad=count, linear=True)
                self.assertEqual(result["geometry"].shape[1], count*(len(self.edges)-1))
                power = self.reference.power_at_nodes(
                    archive=self.tables,
                    ell=self.ell,
                    geometry=result["geometry"],
                    linear=True,
                )
                expected = self.reference.limber_matrix(
                    ell=self.ell,
                    geometry=result["geometry"],
                    windows=result["windows"],
                    nlens=2,
                    power=power,
                )

                # Scale the error by the geometric mean of the two diagonal spectra.
                diagonal = np.diagonal(
                    expected,
                    axis1=1,
                    axis2=2,
                )
                scale = np.sqrt(np.einsum(
                    "ei,ej->eij",
                    diagonal,
                    diagonal,
                ))

                # The bound applies to all field pairs, including cross spectra.
                np.testing.assert_array_less(
                    np.abs(result["spectra"]-expected),
                    2.e-12*scale+1.e-30,
                )

        def test_thread_counts_symmetry_and_psd(self):
            """Require bitwise repetition and PSD before adding positive noise."""
            reference = None
            for threads in (
                1,
                4,
                8,
                4,
            ):
                self.ci.set_omp_threads(threads)
                spectra = self.compute(include_rsd=True)["spectra"]
                np.testing.assert_array_equal(spectra, spectra.swapaxes(1, 2))
                if reference is None:
                    reference = spectra.copy()
                else:
                    np.testing.assert_array_equal(spectra, reference)
                # ell=1 has identically zero shear; inspect only nonzero fields.
                for matrix in spectra:
                    # np.ix_(active, active) keeps the rows and columns of the
                    # fields with nonzero auto spectra
                    active = 0.0 < np.diag(matrix)
                    selected = matrix[np.ix_(active, active)]
                    normalization = np.sqrt(np.outer(np.diag(selected), np.diag(selected)))
                    self.assertGreaterEqual(
                        np.linalg.eigvalsh(selected/normalization)[0],
                        -1.e-12,
                    )

        def test_signed_foreground_and_overlapping_lenses(self):
            """Retain foreground magnification and a nonzero cross-lens spectrum."""
            result = self.compute()
            redshift = 1.0/result["geometry"][0]-1.0
            foreground = 0.2 > redshift
            self.assertTrue(np.any(0.0 > result["windows"][1, 0, foreground]))
            self.assertTrue(np.any(0.0 < result["windows"][1, 1, foreground]))
            self.assertTrue(np.all(0.0 < result["spectra"][:, 0, 1]))
            self.assertEqual(result["spectra"].shape, (
                len(self.ell),
                4,
                4,
            ))

        def test_refinement(self):
            """Measure the radial-rule floor on the archived piecewise input tables."""
            coarse = self.compute(nquad=256, include_rsd=True)["spectra"]
            fine = self.compute(nquad=512, include_rsd=True)["spectra"]
            diagonal = np.diagonal(
                fine,
                axis1=1,
                axis2=2,
            )
            scale = np.sqrt(np.einsum(
                "ei,ej->eij",
                diagonal,
                diagonal,
            ))
            error = np.max(np.abs(coarse-fine)/(scale+1.e-30))
            print(f"  common-node 256 -> 512 normalized spectrum change = {error:.6e}")
            # This checks the spectra alone; it is not the covariance
            # convergence contract or a production node setting.
            self.assertLess(error, 2.e-5)

        def test_lensing_efficiency_and_window_refinement(self):
            """Compare cumulative efficiencies with direct integration, including z<0.003."""
            result = self.compute(nquad=128)
            fine = self.ci.covariance_limber_spectra(
                ell=self.ell,
                a_edges=self.edges,
                nquad=128,
                nwindow=8193,
                include_ia=True,
                include_rsd=False,
            )
            delta = np.max(np.abs(fine["windows"][1]-result["windows"][1]))
            scale = np.max(np.abs(fine["windows"][1]))
            self.assertLess(delta/scale, 2.e-6)

            nodes, weights = np.polynomial.legendre.leggauss(128)
            geometry = fine["geometry"]
            redshift = 1.0/geometry[0]-1.0
            for target_z in (
                0.0001,
                0.002,
                0.1,
                0.5,
            ):
                node = np.argmin(np.abs(redshift-target_z))
                foreground_z = redshift[node]
                distance = geometry[1, node]
                # lensing-window prefactor (3/2) Omega_m chi/a in c/H0 units,
                # Omega_m = 0.3 of survey_and_cli.py; a lens window carries its
                # magnification coefficient on top. The expected efficiency
                # integrates n(z) on 24 panels of 128 Gauss-Legendre nodes.
                prefactor = 1.5*0.3*distance/geometry[0, node]
                for field in range(4):
                    sample = "source"
                    catalog = field-2
                    amplitude = 1.0
                    reader = self.library.nz_source_photoz
                    if 2 > field:
                        sample = "lens"
                        catalog = field
                        amplitude = self.configuration["survey"]["magnification"][field]
                        reader = self.library.nz_lens_photoz
                    support = self.configuration["survey"][f"{sample}_support_z"][catalog]
                    low = max(foreground_z, support[0]-0.005)
                    high = support[1]+0.005
                    edges = np.linspace(
                        low,
                        high,
                        25,
                    )
                    expected = 0.0
                    for lower, upper in zip(edges[:-1], edges[1:]):
                        z = (lower+upper)/2+(upper-lower)*nodes/2
                        dz = weights*(upper-lower)/2
                        density = np.array([reader(value, catalog) for value in z])
                        source_chi = np.array([self.library.chi(1/(1+value)) for value in z])
                        expected += self.reference.lensing_efficiency(
                            distance=distance,
                            source_distance=source_chi,
                            source_density=density,
                            redshift_weights=dz,
                        )
                    actual = fine["windows"][1, field, node]/(prefactor*amplitude)
                    self.assertLess(abs(actual-expected), 3.e-6)

        def test_invalid_arrays_raise(self):
            """Reject malformed Python input before entering the C allocation path."""

            # Each tuple corrupts one input before native allocation begins.
            for (
                ell,
                edges,
                nquad,
                message,
            ) in (
                (
                    np.array([np.nan]),
                    self.edges,
                    128,
                    "ell must contain finite values",
                ),

                # Reversed scale-factor edges must be rejected before entering C.
                (
                    self.ell,
                    self.edges[::-1].copy(),
                    128,
                    "a_edges must increase strictly",
                ),

                # An unsupported quadrature order must fail by the same boundary.
                (
                    self.ell,
                    self.edges,
                    63,
                    "unsupported quadrature rule",
                ),
            ):
                def attempt():
                    """Pass invalid Limber spectrum inputs to the native boundary."""
                    self.ci.covariance_limber_spectra(
                        ell=ell,
                        a_edges=edges,
                        nquad=nquad,
                    )

                # A child process is needed because native rejection may terminate Python.
                assert_aborts(attempt, message)

        def test_native_limber_blocks_keep_the_last_multipole(self):
            """Use a complete pair of 256-mode blocks and a one-mode tail."""
            from cosmolike_notebook_utils.covariance.kernels import limber_spectra

            api = self.ci.covariance
            ell = np.geomspace(2., 1.e5, 513)[::-1].copy()
            args = dict(ell=ell, a_edges=self.edges, nquad=64, nwindow=1025,
                        include_ia=True, include_rsd=True, linear=False)
            # Project the same physical nodes in a different partition.
            # Neither the absolute ell ordering nor the sum may change.
            self.ci.set_omp_threads(n=1)
            expected = limber_spectra(interface=api, batch_size=127, **args)
            self.ci.set_omp_threads(n=8)
            actual = limber_spectra(interface=api, **args)
            for field in ("spectra", "geometry", "windows"):
                np.testing.assert_array_equal(
                    actual[field].view(np.uint64), expected[field].view(np.uint64),
                )

        def test_multipole_batches_preserve_every_spectrum(self):
            """Batch boundaries and worker counts leave all radial sums unchanged."""
            from cosmolike_notebook_utils.covariance.kernels import limber_spectra

            for linear in (False, True):
                for include_rsd in (False, True):
                    self.ci.set_omp_threads(n=1)
                    expected = self.ci.covariance_limber_spectra(
                        ell=self.ell,
                        a_edges=self.edges,
                        nquad=64,
                        nwindow=1025,
                        include_ia=True,
                        include_rsd=include_rsd,
                        linear=linear,
                    )
                    for threads in (1, 8):
                        self.ci.set_omp_threads(n=threads)
                        for batch_size in (
                            1,
                            4,
                            len(self.ell)+1,
                        ):
                            actual = limber_spectra(
                                interface=self.ci,
                                ell=self.ell,
                                a_edges=self.edges,
                                nquad=64,
                                nwindow=1025,
                                include_ia=True,
                                include_rsd=include_rsd,
                                linear=linear,
                                batch_size=batch_size,
                            )
                            # .view(np.uint64) compares the 64-bit patterns:
                            # bit-for-bit equality
                            for name in (
                                "spectra",
                                "windows",
                                "geometry",
                            ):
                                np.testing.assert_array_equal(
                                    actual[name].view(np.uint64),
                                    expected[name].view(np.uint64),
                                )
                            self.assertEqual(actual["nlens"], expected["nlens"])
                            self.assertEqual(actual["nsource"], expected["nsource"])

    return (
        transform_library,
        test_gaussian_bessel_integrals,
        test_lensing_observer_endpoint,
        CovarianceSpectra,
    )


# Read explicitly supplied core physics and call the covariance moment builder.
#
# The halo model writes the matter trispectrum that the non-Gaussian
# covariance needs as integrals over halo mass M of the halo abundance
# dn/dlnM, the linear halo bias b(M) and the Fourier transform u(k|M) of
# the halo density profile (NFW). The C function halo_moments_cov
# (cosmolike/covariances/nongaussian_cov.c) computes these mass integrals, the
# moments I11(k) and the five pair moments I02, I12, I13 (two orderings)
# and I04, on a Gauss-Legendre rule in ln M.
#
# This is an input adapter, not the independent reference. HaloInputs.compute
# calls the C builder; HaloInputs.sample reads the same physical inputs
# (abundance, bias, profile) from the core at the nodes of a mass rule
# built here with NumPy. The independent NumPy calculation in
# reference.py (shared_test_units/covariance_suites/)
# receives only those numeric arrays and recomputes the moment sums, so
# the sums are computed twice while the inputs are shared.
#
# ctypes is Python's interface to C shared libraries: ctypes.CDLL(path)
# opens a compiled library, library.name finds its C function called
# name, and the function's argtypes and restype attributes declare the C
# argument and return types, so Python converts numbers and pointers
# correctly. A wrong declaration is not detected; it corrupts the call.


def row_pointers(array):
    """Return double row pointers while the caller retains the NumPy storage.

    Builds the C type double** for a 2D array: a ctypes array whose entry
    r points at the first element of row r of array's own memory, so C
    code reads and writes the numpy array directly. The caller must keep
    array alive, C-contiguous and float64 while the pointers are used.

    Arguments:
      array = 2D float64 numpy array in C (row-major) order.

    Returns:
      ctypes array of len(array) pointers to double.
    """
    pointer = ctypes.POINTER(ctypes.c_double)
    rows = (pointer*len(array))()
    for row in range(len(array)):
        rows[row] = array[row].ctypes.data_as(pointer)
    return rows


class CosmologyPrefix(ctypes.Structure):
    """Read-only prefix of the public cosmology struct, through rho_crit.

    A ctypes.Structure lays its _fields_ out in memory like a C struct
    with the same members, so CosmologyPrefix.in_dll(library,
    "cosmology") reads the live values of cosmolike's global variable
    `cosmology`. Only the first members are declared (a prefix); their
    order and types must match the struct in cosmolike/structs.h.
    rho_crit is the critical density, stored per (c/H0)^3.
    """

    _fields_ = [
        ("random", ctypes.c_uint64),
        ("Omega_b", ctypes.c_double),
        ("Omega_m", ctypes.c_double),
        ("Omega_v", ctypes.c_double),
        ("h0", ctypes.c_double),
        ("Omega_nu", ctypes.c_double),
        ("coverH0", ctypes.c_double),
        ("rho_crit", ctypes.c_double),
    ]


class HaloInputs:
    """Keep the explicitly supplied project and covariance C symbols."""

    def __init__(
        self,
        project_library,  # path to the compiled interface containing the core readers
        covariance_library,  # path to the library containing halo_moments_cov
    ):
        """Bind public core readers and the new moment entry, without setters.

        Declares the C signatures: halo_moments_cov(na, a[], nk, k[][],
        npanel, lnm_edges[], nquad, i11[][], moments[][][]) returns
        nothing; the core readers sigma2, dlognudlogm, fnu, hb1nu and
        conc take two doubles (mass or peak height, scale factor) and
        return a double; u_nfw_c takes four doubles (concentration, k,
        mass, scale factor). No setter is bound: the cosmology must
        already be installed in the library.

        Arguments:
          project_library    = path of the compiled project interface (the core
                               readers and the cosmology struct).
          covariance_library = path of the library holding halo_moments_cov (the
                               same file in this project).
        """

        # Load both native libraries before assigning any function signatures.
        self.core = ctypes.CDLL(str(project_library))
        self.library = ctypes.CDLL(str(covariance_library))

        # These pointer levels match the nested arrays passed to halo moments.
        pointer = ctypes.POINTER(ctypes.c_double)
        rows = ctypes.POINTER(pointer)
        cube = ctypes.POINTER(rows)
        integer = ctypes.c_int

        # Bind halo-moment arguments before the first native call can enter C.
        self.library.halo_moments_cov.argtypes = [
            integer,
            pointer,
            integer,
            rows,
            integer,
            pointer,
            integer,
            rows,
            cube,
        ]
        self.library.halo_moments_cov.restype = None

        # The profile functions share one scalar signature across the tested variants.
        for name in (
            "sigma2",
            "dlognudlogm",
            "fnu",
            "hb1nu",
            "conc",
        ):
            function = getattr(self.core, name)
            function.argtypes = [ctypes.c_double, ctypes.c_double]
            function.restype = ctypes.c_double
        self.core.u_nfw_c.argtypes = [ctypes.c_double]*4
        self.core.u_nfw_c.restype = ctypes.c_double
        self.cosmology = CosmologyPrefix.in_dll(self.core, "cosmology")

    def compute(
        self,
        a,  # scale factors [na]
        k,  # wavenumbers in H0/c units [na, nk]
        edges,  # panel edges in ln(M/[Msun/h])
        nquad,  # Gauss-Legendre nodes per mass panel
    ):
        """Return production I11 and pair moments, checking padded output rows.

        The output arrays get three extra columns filled with NaN; the C
        function must leave them untouched, so any number found there
        reveals a write past the end of a row.

        Arguments:
          a     = 1D float64 array of scale factors [na].
          k     = 2D float64 array of wavenumbers [na, nk], one grid per scale
                  factor, in units of H0/c (k in h/Mpc times c/H0 = 2997.92458
                  Mpc/h).
          edges = ln(M/[Msun/h]) panel edges [npanel + 1].
          nquad = Gauss-Legendre nodes per mass panel.

        Returns:
          (I11 [na, nk], moments [5, na, npair]) with npair =
          nk(nk+1)/2 pairs in the order (0,0), (0,1), ..., (1,1), ...

        Raises:
          AssertionError when the C function wrote into a padding column.
        """
        na, nk = k.shape
        npair = nk*(nk+1)//2
        single = np.full((na, nk+3), np.nan)
        moments = np.full((
            5,
            na,
            npair+3,
        ), np.nan)
        pointer = ctypes.POINTER(ctypes.c_double)
        rows = ctypes.POINTER(pointer)
        # cube = the C type double***: five row-pointer arrays, one per
        # moment role
        cube = (rows*5)()
        for role in range(5):
            cube[role] = row_pointers(moments[role])
        self.library.halo_moments_cov(
            len(a),
            a.ctypes.data_as(pointer),
            nk,
            row_pointers(k),
            len(edges)-1,
            edges.ctypes.data_as(pointer),
            nquad,
            row_pointers(single),
            cube,
        )
        if not np.all(np.isnan(single[:, nk:])):
            raise AssertionError("I11 wrote beyond its physical rows")
        if not np.all(np.isnan(moments[:, :, npair:])):
            raise AssertionError("moments wrote beyond their physical rows")
        return single[:, :nk].copy(), moments[:, :, :npair].copy()

    def sample(
        self,
        a,  # scale factors [na]
        k,  # wavenumbers in H0/c units [na, nk]
        edges,  # panel edges in ln(M/[Msun/h])
        nquad,  # Gauss-Legendre nodes per mass panel
    ):
        """Sample physical halo inputs on an independently generated NumPy rule.

        Returns a dict consumable by reference.moments. Public core
        readers are shared physics inputs, not a second moment algorithm.
        The mass rule maps nquad Gauss-Legendre nodes from [-1, 1] onto
        each ln M panel [lower, upper]: ln M = lower + (upper -
        lower)(x + 1)/2, weight (upper - lower) w/2. At each node the
        abundance is dn/dlnM = (rho_cb/M) f(nu) nu dln(nu)/dlnM with the
        peak height nu = 1.686/sigma_cb(M, a) (cold dark matter +
        baryon field, rho_cb = rho_crit (Omega_m - Omega_nu)).

        Arguments:
          a, k, edges, nquad = as in compute.

        Returns:
          {"mass": M at the nodes [n_node], "dlnmass": quadrature
          weights in ln M [n_node], "number_density": dn/dlnM
          [na, n_node], "bias": b [na, n_node], "profile": u(k|M)
          [na, nk, n_node], "profile_min": u(k|M_min) at the lowest
          edge [na, nk], "rho_cb": the density above}. u = 1 at k = 0.
        """

        # Map each Gauss-Legendre node from its standard interval into every log-mass
        # panel.
        nodes, measure = np.polynomial.legendre.leggauss(nquad)
        masses = []
        measures = []
        for lower, upper in zip(edges[:-1], edges[1:]):
            masses.extend(np.exp(lower+(upper-lower)*(nodes+1)/2))
            measures.extend((upper-lower)*measure/2)
        mass = np.array(masses)
        weights = np.array(measures)

        # The cold-dark-matter-plus-baryon density excludes the neutrino fraction in the
        # halo abundance.
        density = self.cosmology.rho_crit*(self.cosmology.Omega_m
                                          -self.cosmology.Omega_nu)
        abundance = np.empty((len(a), len(mass)))
        bias = np.empty_like(abundance)
        profile = np.empty((
            len(a),
            k.shape[1],
            len(mass),
        ))
        profile_min = np.empty_like(k)
        mass_min = np.exp(edges[0])

        # The C readers supply physical sigma, bias and profile inputs; this function
        # constructs an independent mass rule.
        for row, scale_factor in enumerate(a):
            for node, halo_mass in enumerate(mass):
                nu = 1.686/np.sqrt(self.core.sigma2(halo_mass, scale_factor))
                slope = self.core.dlognudlogm(halo_mass, scale_factor)
                abundance[row, node] = (density/halo_mass)*nu*slope
                abundance[row, node] *= self.core.fnu(nu, scale_factor)
                bias[row, node] = self.core.hb1nu(nu, scale_factor)
                concentration = self.core.conc(halo_mass, scale_factor)

                # At k = 0 the normalized halo profile is exactly one, avoiding an
                # unnecessary C evaluation.
                for index, wavenumber in enumerate(k[row]):
                    value = 1.0
                    if 0 < wavenumber:
                        value = self.core.u_nfw_c(
                            concentration,
                            wavenumber,
                            halo_mass,
                            scale_factor,
                        )
                    profile[row, index, node] = value

            # Sample the lowest mass edge separately for the low-mass completion term.
            concentration = self.core.conc(mass_min, scale_factor)
            for index, wavenumber in enumerate(k[row]):
                value = 1.0
                if 0 < wavenumber:
                    value = self.core.u_nfw_c(
                        concentration,
                        wavenumber,
                        mass_min,
                        scale_factor,
                    )
                profile_min[row, index] = value

        # Keep the node, weight and profile arrays together so the reference moment
        # integrator sees one consistent rule.
        return {
            "mass": mass,
            "dlnmass": weights,
            "number_density": abundance,
            "bias": bias,
            "profile": profile,
            "profile_min": profile_min,
            "rho_cb": density,
        }


# Gaussian NLA/TATT spectra and parity-aware real-space covariance checks.
#
# Intrinsic alignments (IA) add to the shear spectra. NLA (nonlinear
# alignment) adds E-mode power only; TATT (tidal alignment and tidal
# torquing) also adds B-mode power through its quadratic (A2) and
# density-weighting (B_TA) terms, and reduces to NLA when both are zero.
# In real space xi+ combines E + B power and xi- combines E - B, so B-mode
# power enters the covariance with sign +1 in the (xi+, xi+) and (xi-, xi-)
# blocks and -1 in the cross block. The survey setup and the spectra
# helper come from the same non-Limber setup as the direct spectrum tests.


def build_ia(
    ci,  # compiled survey interface
    spectra,  # spectrum evaluator bound to the survey
):
    """Bind the ia checks to one survey.

    Arguments:
      ci = compiled survey interface.
      spectra = non-Limber spectra reader using this interface.

    Returns:
      tuple, in positional order:
        1. test_tatt_nla_limit_and_nonlimber
        2. test_tatt_against_data_vector_projection
        3. test_b_covariance_signs_and_noise_once
        4. test_gaussian_options_leave_ssc_cng_unchanged
    """
    def set_alignment(
        model,  # alignment model: 0 for NLA, 1 for TATT
        a2=(0.0, 0.0),  # tidal-torquing amplitude per source bin
        bta=(0.0, 0.0),  # tidal-alignment density-weighting amplitude per source bin
    ):
        """Use independent per-bin amplitudes in the core's established convention.

        ia_redshift_evolution = 2 is one amplitude per source bin; ia_code =
        0 is the C FAST-PT; A1 = (0.6, 0.8) are the NLA amplitudes of
        survey_and_cli.py.

        Arguments:
          model   = 0 (NLA) or 1 (TATT).
          a2, bta = per-bin TATT amplitudes A2 and B_TA.

        Returns:
          nothing; cosmolike's IA state is changed.
        """
        ci.init_IA(
            ia_model=model,
            ia_redshift_evolution=2,
            ia_code=0,
        )
        ci.set_nuisance_ia(
            A1=[0.6, 0.8],
            A2=list(a2),
            B_TA=list(bta),
        )

    @contextmanager
    def restore_alignment(reset_accuracy=False):
        """Return to the survey's NLA setup after each IA comparison.

        A failed assertion must not leave the next test using TATT amplitudes
        or the refined quadrature selected for the projection comparison.

        Arguments:
          reset_accuracy = whether to restore the baseline integration level.

        Returns:
          context manager that yields nothing and resets native state on exit.
        """
        try:
            yield
        finally:
            set_alignment(model=0)
            if reset_accuracy:
                ci.init_accuracy_boost(accuracy_boost=1, integration_accuracy=0)


    @restore_alignment()
    def test_tatt_nla_limit_and_nonlimber(survey):
        """Zero quadratic/density-weighting amplitudes recover NLA exactly."""
        # At the NLA limit the TATT B mode must vanish without changing the E spectra.
        edges, unused = survey
        ell = [
            2.,
            8.,
            30.,
            1000.,
        ]
        set_alignment(model=0)
        nla = spectra(
            edges=edges,
            ell=ell,
            cutoff=30,
        )
        set_alignment(model=1)
        tatt = spectra(
            edges=edges,
            ell=ell,
            cutoff=30,
        )
        np.testing.assert_array_equal(tatt["spectra"], nla["spectra"])
        np.testing.assert_array_equal(tatt["b_spectra"], 0.0)


    @restore_alignment(reset_accuracy=True)
    @preserve_omp_threads(ci)
    def test_tatt_against_data_vector_projection(survey):
        """Compare E corrections and B power with the independent data-vector integrator."""
        edges, library = survey
        ell = np.array([
            10.,
            50.,
            200.,
            1000.,
            5000.,
        ])
        ci.init_accuracy_boost(accuracy_boost=2, integration_accuracy=2)
        # the data-vector integrator, called through ctypes:
        # C_ss_tomo_limber_nointerp_ells(ell[], n_ell, n_pairs, EE[][], BB[][])
        pointer = ctypes.POINTER(ctypes.c_double)
        library.C_ss_tomo_limber_nointerp_ells.argtypes = [
            pointer,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(pointer),
            ctypes.POINTER(pointer),
        ]
        library.C_ss_tomo_limber_nointerp_ells.restype = None
        base = None
        for a2, bta in (([0., 0.], [0., 0.]), ([0.4, -0.3], [0.7, 1.1])):
            set_alignment(
                model=1,
                a2=a2,
                bta=bta,
            )
            actual = spectra(
                edges=edges,
                ell=ell,
                nquad=256,
            )
            ee = np.empty((3, len(ell)))
            bb = np.empty_like(ee)
            library.C_ss_tomo_limber_nointerp_ells(
                ell.ctypes.data_as(pointer),
                len(ell),
                3,
                row_addresses(values=ee),
                row_addresses(values=bb),
            )
            # the three source pairs, as field indices of the covariance
            # spectra (lenses are fields 0-1, sources 2-3); the comparison
            # error is relative to each pair's largest |value| (5e-4 allows
            # for the different radial grids of the two integrators)
            source_pairs = (
                (2, 2),
                (2, 3),
                (3, 3),
            )
            measured_e = np.array([actual["spectra"][:, i, j] for i, j in source_pairs])
            measured_b = np.array([actual["b_spectra"][:, i, j] for i, j in source_pairs])
            if base is None:
                base = (measured_e.copy(), ee.copy())
            else:
                # Subtract NLA from both projections to isolate the TATT
                # contribution, independently of their lensing-window grids.
                expected_e = ee-base[1]
                change_e = measured_e-base[0]
                scale = np.max(np.abs(expected_e), axis=1)[:, None]
                error = np.max(np.abs(change_e-expected_e)/scale)
                print(f"TATT E correction vs data vector: {error:.3e}")
                assert 5.e-4 > error
                scale_b = np.max(np.abs(bb), axis=1)[:, None]
                error_b = np.max(np.abs(measured_b-bb)/scale_b)
                print(f"TATT BB vs data vector: {error_b:.3e}")
                assert 5.e-4 > error_b
                ci.set_omp_threads(1)
                repeated = spectra(
                    edges=edges,
                    ell=ell,
                    nquad=256,
                    backend=ci.covariance,
                )
                np.testing.assert_array_equal(repeated["spectra"], actual["spectra"])
                np.testing.assert_array_equal(repeated["b_spectra"], actual["b_spectra"])


    def test_b_covariance_signs_and_noise_once():
        """Compare the added BB Wick covariance with a direct finite ell sum.

        B-mode power B_l adds 2 (B_l^2 + 2 B_l N)/((2l+1) f_sky) per multipole
        (the Gaussian, or Wick, covariance of a B field with shape noise N;
        f_sky = area/4pi), projected by the angular-bin operators with sign +1
        in the (xi+, xi+) and (xi-, xi-) blocks and -1 across. The pure-noise
        N^2 term belongs to the E part and must not be added a second time
        ("noise once").
        """
        ell = np.arange(
            2,
            21,
            dtype=float,
        )
        spectra_e = np.zeros((
            len(ell),
            3,
            3,
        ))
        spectra_b = np.zeros_like(spectra_e)
        spectra_e[:, 1, 1] = 2.e-5/(ell+1)
        spectra_b[:, 1, 1] = 3.e-6/(ell+1)
        noise = np.array([
            1.e-8,
            4.e-7,
            5.e-7,
        ])
        # rows (probe, A, B): xi+ and xi- of field 1 (a source), and gamma_t
        # of field 0 (a lens) with field 1; operators = per-probe angular-bin
        # weights [probe, angular bin, multipole]
        rows = np.array([
            [
                0,
                1,
                1,
            ],
            [
                1,
                1,
                1,
            ],
            [
                2,
                0,
                1,
            ],
        ], dtype=np.int32)
        operators = np.ones((
            4,
            2,
            len(ell),
        ))
        operators[:, 1] *= np.linspace(
            0.5,
            1.2,
            len(ell),
        )
        area = 2.0
        kwargs = dict(
            spectra=spectra_e,
            noise=noise,
            rows=rows,
            operators=operators,
            ell_min=2,
            area_sr=area,
            pair_area_sr2=np.array([0.01, 0.02]),
        )
        baseline = ci.covariance_gaussian_real(**kwargs)
        actual = ci.covariance_gaussian_real(**kwargs, b_spectra=spectra_b)
        production = ci.covariance.covariance_gaussian_real(**kwargs, b_spectra=spectra_b)
        np.testing.assert_array_equal(production, actual)
        production_empty = ci.covariance.covariance_gaussian_real(**kwargs)
        production_none = ci.covariance.covariance_gaussian_real(
            **kwargs, b_spectra=None,
        )
        production_zero = ci.covariance.covariance_gaussian_real(
            **kwargs, b_spectra=np.zeros_like(spectra_b),
        )
        np.testing.assert_array_equal(production_empty, baseline)
        np.testing.assert_array_equal(production_none, baseline)
        np.testing.assert_array_equal(production_zero, baseline)
        for bad_b in (
            spectra_b.astype(np.float32),
            spectra_b[:, ::-1, :],
        ):
            with pytest.raises(TypeError, match="b_spectra"):
                ci.covariance.covariance_gaussian_real(**kwargs, b_spectra=bad_b)
        b = spectra_b[:, 1, 1]
        harmonic = 2*(b*b+2*b*noise[1])/((2*ell+1)*area/(4*np.pi))
        expected = np.zeros_like(actual)
        for first in range(2):
            for second in range(2):
                sign = 1 if first == second else -1
                block = (operators[first]*harmonic) @ operators[second].T
                expected[2*first:2*first+2, 2*second:2*second+2] = sign*block
        np.testing.assert_allclose(
            actual-baseline,
            expected,
            rtol=2.e-12,
            atol=1.e-25,
        )
        zero_b = ci.covariance_gaussian_real(**kwargs, b_spectra=np.zeros_like(spectra_b))
        np.testing.assert_array_equal(zero_b, baseline)


    @restore_alignment()
    def test_gaussian_options_leave_ssc_cng_unchanged(survey):
        """The full assembler changes only G when its Gaussian model is changed."""
        from cosmolike_notebook_utils.covariance.kernels import covariance_accuracy
        from cosmolike_notebook_utils.covariance.forecast import gaussian_model
        from cosmolike_notebook_utils.covariance.survey import realspace_covariance

        edges, unused = survey
        ci.set_nuisance_bias(
            B1=[1.4, 1.8],
            B2=[0., 0.],
            B_MAG=[0., 0.],
            B3nl=[0., 0.],
            BK=[0., 0.],
        )
        settings = covariance_accuracy(
            ell_max=64,
            mask_ell_max=64,
            ng_ell_intervals=3,
        )
        settings.update(
            {
                "mnu": 0.0,
                "a_edges": edges,
                "lnm_edges": np.linspace(
                    np.log(1.e6),
                    np.log(1.e17),
                    3,
                ),
                "area_sr": 2.0,
                "edges_rad": np.geomspace(
                    0.001,
                    0.01,
                    4,
                ),
                "nonlimber_lmax": 30,
            },
        )
        rows = np.array([
            [
                0,
                2,
                2,
            ],
            [
                1,
                2,
                2,
            ],
            [
                2,
                0,
                2,
            ],
            [
                3,
                0,
                0,
            ],
        ], dtype=np.int32)
        noise = np.full(4, 1.e-7)
        reference = None
        choices = (
            {"nonlimber": False, "ia": "none"},
            {
                "nonlimber": True,
                "ia": "NLA",
                "A1": [0.6, 0.8],
            },
            {
                "nonlimber": True,
                "ia": "TATT",
                "A1": [0.6, 0.8],
                "A2": [0.4, -0.3],
                "B_TA": [0.7, 1.1],
            },
        )
        for choice in choices:
            model = gaussian_model(gaussian=choice, nsource=2)
            settings["gaussian"] = model
            ci.init_IA(
                ia_model=1 if "TATT" == model["ia"] else 0,
                ia_redshift_evolution=2,
                ia_code=0,
            )
            ci.set_nuisance_ia(
                A1=model["A1"],
                A2=model["A2"],
                B_TA=model["B_TA"],
            )
            actual = realspace_covariance(
                interface=ci.covariance,
                settings=settings,
                rows=rows,
                noise=noise,
            )
            if reference is None:
                reference = actual
            else:
                np.testing.assert_array_equal(actual["ssc"], reference["ssc"])
                np.testing.assert_array_equal(actual["cng"], reference["cng"])
                np.testing.assert_array_equal(
                    actual["ssc_normalization_signal"],
                    reference["ssc_normalization_signal"],
                )
                assert np.any(actual["gaussian"] != reference["gaussian"])
            # the total, normalized to unit diagonal (a correlation matrix),
            # must be positive definite: its smallest eigenvalue is positive
            scale = np.sqrt(np.outer(np.diag(actual["total"]), np.diag(actual["total"])))
            assert 0.0 < np.linalg.eigvalsh(actual["total"]/scale)[0]

    return (
        test_tatt_nla_limit_and_nonlimber,
        test_tatt_against_data_vector_projection,
        test_b_covariance_signs_and_noise_once,
        test_gaussian_options_leave_ssc_cng_unchanged,
    )


# Check mask-derived pair counts against direct spherical geometry.
#
# The pure shot/shape-noise part of the Gaussian covariance of a
# correlation function is inversely proportional to the pair area of its
# angular bin: the area, in sr^2, of all ordered pairs of points inside the
# survey footprint whose separation falls in the bin. On the full sky it is
# 4 pi x 2 pi (cos theta_low - cos theta_high); a finite footprint loses
# the pairs that cross its boundary, which mask_pair_area_cov
# (cosmolike/covariances/gaussian_cov.c) computes from the harmonic spectrum of
# the mask. The tests compare it with the full-sky formula and with an
# independent high-precision calculation for a spherical cap (a circular
# footprint) in shared_test_units/covariance_suites/. The C
# functions are called through ctypes (argtypes and restype declare each
# function's C signature).


def mask_row_pointers(array):
    """Expose each independently addressable double row to the C interface."""
    pointer = ctypes.POINTER(ctypes.c_double)
    result = (pointer*len(array))()
    for row in range(len(array)):
        result[row] = array[row].ctypes.data_as(pointer)
    return result


def build_mask(
    ci,  # compiled survey interface
    area_deg2,  # survey area in square degrees
):
    """Bind the mask checks to one survey.

    Arguments:
      ci = compiled survey interface.
      area_deg2 = area in square degrees of the analytic cap test.

    Returns:
      CovarianceMask: project-bound unittest.TestCase class.
    """
    class CovarianceMask(unittest.TestCase):
        """Use the same raw mask convention as SSC, with a separate geometric oracle."""

        @classmethod
        def setUpClass(cls):
            """Load the repository references and project C symbols.

            Declares the C signatures of mask_pair_area_cov,
            gaussian_noise_pair_cov and realspace_operator_cov, and starts
            with four OpenMP threads.
            """
            # Fix C signatures before calling mask kernels; pointer mistakes can mimic physics errors.
            cls.reference = reference
            cls.library = ctypes.CDLL(ci.__file__)
            cls.operators = cls.library
            integer = ctypes.c_int
            real = ctypes.c_double
            pointer = ctypes.POINTER(real)
            rows = ctypes.POINTER(pointer)
            cls.library.mask_pair_area_cov.argtypes = [
                integer,
                integer,
                real,
                pointer,
                pointer,
                rows,
                pointer,
            ]
            cls.library.mask_pair_area_cov.restype = None
            cls.library.gaussian_noise_pair_cov.argtypes = [
                integer,
                integer,
                ctypes.POINTER(integer),
                pointer,
                real,
            ]
            cls.library.gaussian_noise_pair_cov.restype = real
            cls.operators.realspace_operator_cov.argtypes = [
                integer,
                pointer,
                integer,
                integer,
                rows,
            ]
            cls.operators.realspace_operator_cov.restype = None
            cls.library.omp_set_num_threads.argtypes = [integer]
            cls.library.omp_set_num_threads.restype = None
            cls.original_threads = omp_max_threads(cls.library)
            cls.library.omp_set_num_threads(4)

        @classmethod
        def tearDownClass(cls):
            """Restore the OpenMP team that was active before the mask checks."""
            cls.library.omp_set_num_threads(cls.original_threads)

        def kernels(
            self,
            edges,  # angular bin edges [radians]
            ell_max,  # largest multipole of the angular operators
        ):
            """Build scalar bin operators with mask monopole and dipole retained.

            realspace_operator_cov writes four blocks of nbin rows (one per
            probe; 256 quadrature nodes per bin); the last block is the
            scalar (spin-0) bin average that the pair area needs.

            Arguments:
              edges   = angular bin edges [radians].
              ell_max = largest multipole of the operators.

            Returns:
              array [nbin, ell_max + 1].
            """
            edges = np.ascontiguousarray(edges, dtype=float)
            nbin = len(edges)-1
            output = np.empty((4*nbin, ell_max+1))
            self.operators.realspace_operator_cov(
                nbin,
                edges.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ell_max,
                256,
                mask_row_pointers(output),
            )
            return output[3*nbin:].copy()

        def pair_areas(
            self,
            area,  # survey footprint area [sr]
            edges,  # angular bin edges [radians]
            mask,  # mask power spectrum from the monopole upward
            kernel,  # scalar binning operators indexed by angular bin and multipole
        ):
            """Return C pair areas with sentinel-protected output and live inputs.

            The output array has three more slots than bins, prefilled with
            the sentinel 887.5 (a value the C function never writes); they
            must keep it, which detects a write past the last bin.

            Arguments:
              area   = footprint area [sr].
              edges  = angular bin edges [radians].
              mask   = harmonic spectrum of the mask, multipoles 0..L.
              kernel = the scalar operators of kernels().

            Returns:
              pair areas [sr^2], one per bin.
            """
            # Guard cells after the bin areas reveal writes beyond the requested output.
            pointer = ctypes.POINTER(ctypes.c_double)
            edges = np.ascontiguousarray(edges, dtype=float)
            mask = np.ascontiguousarray(mask, dtype=float)
            output = np.full(len(edges)+2, 887.5)
            self.library.mask_pair_area_cov(
                len(edges)-1,
                len(mask),
                area,
                edges.ctypes.data_as(pointer),
                mask.ctypes.data_as(pointer),
                mask_row_pointers(kernel),
                output.ctypes.data_as(pointer),
            )
            np.testing.assert_array_equal(output[len(edges)-1:], 887.5)
            return output[:len(edges)-1].copy()

        def test_full_sky_and_noise_normalization(self):
            """All-sky pair area and the auto-clustering Wick factor are analytic."""
            edges = np.array([
                0.0,
                0.001,
                0.002,
                0.1,
                0.5,
                np.pi,
            ])
            kernel = self.kernels(edges=edges, ell_max=2)
            # the full-sky mask spectrum: monopole 4 pi, nothing else; then
            # pair area = 8 pi^2 (cos lower - cos upper), written as
            # 2 sin(mid) sin(width/2) to avoid cancellation
            actual = self.pair_areas(
                area=4*np.pi,
                edges=edges,
                mask=np.array([
                    4*np.pi,
                    0.0,
                    0.0,
                ]),
                kernel=kernel,
            )
            width = 2*np.sin((edges[1:]+edges[:-1])/2)*np.sin(np.diff(edges)/2)
            expected = 8*np.pi**2*width
            np.testing.assert_allclose(
                actual,
                expected,
                rtol=3.e-15,
            )
            # one lens catalog (all four field IDs 0): the auto-clustering
            # noise covariance is 2 N^2/pair area (two Wick pairings)
            fields = np.zeros(4, dtype=np.int32)
            noise = np.array([2.e-7, 2.e-7])
            result = self.library.gaussian_noise_pair_cov(
                3,
                3,
                fields.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                noise.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                actual[1],
            )
            self.assertAlmostEqual(
                result/(2*noise[0]**2/expected[1]),
                1.0,
                places=14,
            )

        def test_cap_geometry_and_mask_refinement(self):
            """Harmonic mask sums converge to independent 60-digit cap intersections."""
            # 20 log-spaced bins from 2.5 to 250 arcmin, in radians, and the
            # The diagnostic area in steradians. The error must fall below
            # 2e-7 and 100 times below its value at L = 1024 as the mask's
            # multipole cutoff L grows
            edges = np.geomspace(
                2.5,
                250.0,
                21,
            )*np.pi/(180*60)
            area = area_deg2*(np.pi/180)**2
            kernel = self.kernels(edges=edges, ell_max=32768)
            full_mask = self.reference.cap_mask(area_sr=area, ell_max=32768)
            expected = np.empty(len(edges)-1)
            for bin_index in range(len(expected)):
                expected[bin_index] = self.reference.cap_pair_area(
                    area_sr=area,
                    lower=edges[bin_index],
                    upper=edges[bin_index+1],
                )
            errors = []
            for ell_max in (
                1024,
                4096,
                16384,
                32768,
            ):
                actual = self.pair_areas(
                    area=area,
                    edges=edges,
                    mask=full_mask[:ell_max+1],
                    kernel=kernel,
                )
                error = float(np.max(np.abs(actual/expected-1)))
                errors.append(error)
                print(f"  mask Lmax={ell_max}: direct cap pair error {error:.9e}")
            self.assertLess(errors[-1], 2.e-7)
            self.assertLess(errors[-1], errors[0]/100)

        def test_thread_determinism_and_mask_roundtrip(self):
            """Odd bin counts, repeated calls and a changed footprint remain deterministic."""

            # Fix the geometry and mask so only thread count changes across evaluations.
            edges = np.geomspace(
                0.001,
                0.07,
                12,
            )
            kernel = self.kernels(edges=edges, ell_max=4096)
            area = 3.0
            mask = self.reference.cap_mask(area_sr=area, ell_max=4096)

            # Retain every thread result for bitwise comparison against the first run.
            outputs = []
            for threads in (
                1,
                4,
                8,
            ):
                self.library.omp_set_num_threads(threads)
                outputs.append(
                    self.pair_areas(
                        area=area,
                        edges=edges,
                        mask=mask,
                        kernel=kernel,
                    ),
                )

            # Changing the mask must change the result; restoring it must recover exact
            # bits.
            for output in outputs[1:]:
                np.testing.assert_array_equal(output, outputs[0])
            changed_mask = self.reference.cap_mask(
                area_sr=4.0,
                ell_max=4096,
            )
            changed = self.pair_areas(
                area=4.0,
                edges=edges,
                mask=changed_mask,
                kernel=kernel,
            )

            # The altered mask must measurably change the result before restoration is
            # tested.
            self.assertGreater(np.max(np.abs(changed/outputs[0]-1)), 0.3)
            restored = self.pair_areas(
                area=area,
                edges=edges,
                mask=mask,
                kernel=kernel,
            )
            np.testing.assert_array_equal(restored, outputs[0])
            self.library.omp_set_num_threads(4)


    return CovarianceMask


# Validate all-pairs Gaussian non-Limber spectra with direct Bessel sums.
#
# The Gaussian covariance needs the angular power spectrum C_l of every
# pair of fields (here the two lens and two source bins of
# survey_and_cli.py, fields 0-1 lenses, 2-3 sources). The Limber
# approximation is poor at low l, so below the cutoff nonlimber_lmax the
# covariance spectra add a non-Limber correction: the exact projection of
# the linear power spectrum,
#
#     C_l^AB = (2/pi) integral dk k^2 P_lin(k) T_l^A(k) T_l^B(k),
#     T_l(k) = integral dchi W(chi) D(chi) j_l(k chi) (times the l factors
#              of the lensing and magnification terms),
#
# minus its Limber value. The survey setup builds the test survey once
# per module; spectra calls the covariance spectrum function;
# direct_projection recomputes the correction with scipy's spherical
# Bessel functions on an explicit k grid (no FFTLog).


def build_spectrum_inputs(
    ci,  # compiled survey interface
    survey_inputs,  # two-bin survey inputs
):
    """Share non-Limber spectra across the IA and projection tests.

    Arguments:
      ci = compiled survey interface.
      survey_inputs = two-bin input helpers bound to this project.

    Returns:
      tuple, in positional order:
        1. survey: module-scoped test setup with panel edges and native library.
        2. spectra: helper that evaluates all field-pair angular spectra.
    """
    # Share one initialized survey across spectrum tests so their inputs remain identical.
    @pytest.fixture(scope="module")
    def survey(tmp_path_factory):
        """Prepare overlapping lenses, signed magnification and nonzero NLA.

        A module-scoped setup: built once, handed to every test of
        this module (and of test_covariance_ia.py, which imports it) that
        names survey as an argument; the lines after the yield restore the
        OpenMP thread count when the module's tests end.

        Yields:
          (edges, library): the scale-factor panel edges of panel_edges and
          the compiled library opened with ctypes, with the C signatures of
          growfac(a) and p_lin_at_a(a, k[], n, out[]) declared.
        """
        # Keep the C library and input arrays alive for every test using this test setup.
        directory = tmp_path_factory.mktemp("nonlimber")/"inputs"
        survey_inputs.create_inputs(directory=directory)
        configuration = survey_inputs.initialize(ci=ci, directory=directory)
        edges = survey_inputs.panel_edges(configuration=configuration)
        library = ctypes.CDLL(ci.__file__)
        library.growfac.argtypes = [ctypes.c_double]
        library.growfac.restype = ctypes.c_double
        pointer = ctypes.POINTER(ctypes.c_double)
        library.p_lin_at_a.argtypes = [
            ctypes.c_double,
            pointer,
            ctypes.c_int,
            pointer,
        ]
        original = omp_max_threads(library)
        try:
            yield edges, library
        finally:
            ci.set_omp_threads(original)


    def spectra(
        edges,  # scale-factor panel edges
        ell,  # multipoles of the requested spectra
        cutoff=0,  # upper non-Limber threshold; 0 uses only Limber
        nchi=4097,  # radial samples in the non-Limber transform
        nquad=128,  # Gauss-Legendre nodes per radial panel
        backend=ci,  # notebook or production covariance bindings
    ):
        """Use the shared production/notebook API with RSD explicitly disabled.

        Arguments:
          edges   = scale-factor panel edges.
          ell     = multipoles.
          cutoff  = nonlimber_lmax: below it the non-Limber correction is added;
                    0 = Limber only.
          nchi    = radial samples of the non-Limber FFTLog.
          nquad   = Gauss-Legendre nodes per radial panel.
          backend = ci (notebook binding) or ci.covariance (production binding);
                    both run the same C code.

        Returns:
          the spectrum snapshot: spectra [n_ell, n_field, n_field],
          b_spectra, geometry [4, n_radial] (rows a, chi, f_K, dchi; chi in
          c/H0), windows [3, n_field, n_radial] (rows density, lensing or
          magnification, signed NLA).
        """
        return backend.covariance_spectra(
            ell=np.asarray(ell, dtype=float),
            a_edges=edges,
            nquad=nquad,
            nwindow=16385,
            include_ia=True,
            include_rsd=False,
            linear=False,
            nonlimber_lmax=cutoff,
            nonlimber_nchi=nchi,
        )

    return (
        survey,
        spectra,
    )


def direct_projection(
    snapshot,  # radial geometry and field windows from the native spectra
    library,  # native library supplying growth and linear matter power
    ell,  # multipole of the projected spectrum
    nk,  # number of log-spaced wavenumbers in the direct integral
):
    """Integrate spherical Bessels directly; no FFT or Mellin kernel is used.

    Input windows carry the tested cosmology/catalog conventions. This
    reference independently integrates them in both distance and k and
    constructs the matched subtraction from P(k,1)*D(a)^2.
    """
    geometry = snapshot["geometry"]
    windows = snapshot["windows"]
    distance = geometry[1]
    growth = np.array([library.growfac(float(a)) for a in geometry[0]])
    # measure = dchi D(a) at each radial node (linear growth carries P(k,
    # a=1) to the node's time)
    measure = geometry[3]*growth
    # k grid in units of H0/c (distances are in c/H0)
    wave = np.geomspace(
        0.001,
        3000.0,
        nk,
    )
    power = np.empty_like(wave)
    pointer = ctypes.POINTER(ctypes.c_double)
    library.p_lin_at_a(
        1.0,
        wave.ctypes.data_as(pointer),
        nk,
        power.ctypes.data_as(pointer),
    )
    argument = wave[:, None]*distance[None, :]
    bessel = spherical_jn(ell, argument)
    # transfers [nk, n_field]: lens fields = density term plus the
    # magnification term (l(l+1) j_l/x^2); source fields = lensing plus
    # NLA times the spin-2 factor sqrt((l-1)l(l+1)(l+2)) j_l/x^2
    density = (bessel*measure) @ windows[0, :2].T
    spin = ((bessel/argument**2)*measure) @ (windows[1]+windows[2]).T
    transfers = spin*np.sqrt((ell-1)*ell*(ell+1)*(ell+2))
    transfers[:, :2] = density+ell*(ell+1)*spin[:, :2]
    # trapezoid weights in ln k for (2/pi) integral dk k^2 P(k) =
    # (2/pi) integral dlnk k^3 P(k); the two end points get half weight
    weights = (2/np.pi)*np.log(wave[1]/wave[0])*wave**3*power
    weights[[0, -1]] *= 0.5
    exact = transfers.T @ (weights[:, None]*transfers)

    # Matched Limber prediction of this same separable field, including
    # the geometric spin and magnification factors before pairing fields.
    wave_limber = np.ascontiguousarray((ell+0.5)/distance)
    power_limber = np.empty_like(wave_limber)
    library.p_lin_at_a(
        1.0,
        wave_limber.ctypes.data_as(pointer),
        len(distance),
        power_limber.ctypes.data_as(pointer),
    )
    lens = windows[0, :2]+ell*(ell+1)/(ell+0.5)**2*windows[1, :2]
    source = ((windows[1, 2:]+windows[2, 2:])
              *np.sqrt((ell-1)*ell*(ell+1)*(ell+2))/(ell+0.5)**2)
    fields = np.concatenate((lens, source), axis=0)
    weight_limber = geometry[3]*growth**2*power_limber/distance**2
    matched = (fields*weight_limber) @ fields.T
    return exact-matched


def build_nonlimber(
    ci,  # compiled survey interface
    spectra,  # spectrum evaluator bound to the survey
):
    """Bind the nonlimber checks to one survey.

    Arguments:
      ci = compiled survey interface.
      spectra = non-Limber spectra reader using this interface.

    Returns:
      tuple, in positional order:
        1. test_direct_bessel_reference
        2. test_backends_threads_and_high_ell
    """
    def test_direct_bessel_reference(survey):
        """Refine the independent k sum before comparing signed crossed pairs.

        The errors are measured in units of sqrt(C_ii C_jj) (scale below), so
        cross spectra near zero do not inflate them. Lens rows only ([:2])
        enter the direct comparison; the source-source block must not change
        at all (the correction applies to galaxy clustering and galaxy-galaxy
        lensing only).
        """
        edges, library = survey
        ell = np.array([
            2.,
            8.,
            30.,
        ])
        # The baseline is the Limber-only spectrum; the difference after
        # enabling a cap isolates the non-Limber correction through ell=30.
        baseline = spectra(
            edges=edges,
            ell=ell,
            nquad=256,
        )
        actual = spectra(
            edges=edges,
            ell=ell,
            cutoff=30,
            nquad=256,
        )
        # Double the radial resolution while holding the other controls
        # fixed to bound error in the nested line-of-sight integration.
        fine = spectra(
            edges=edges,
            ell=ell,
            cutoff=30,
            nchi=8193,
            nquad=256,
        )
        diagonal = np.diagonal(
            baseline["spectra"],
            axis1=1,
            axis2=2,
        )
        scale = np.sqrt(diagonal[:, :, None]*diagonal[:, None, :])
        error = np.max(np.abs(actual["spectra"]-fine["spectra"])/scale)
        print(f"non-Limber nested chi refinement: {error:.3e}")
        assert 2.e-4 > error
        # For each multipole, compare two explicit k sums first; only a
        # converged direct sum is a useful reference for the production path.
        for index, mode in enumerate(ell):
            coarse = direct_projection(
                snapshot=baseline,
                library=library,
                ell=mode,
                nk=2049,
            )
            reference = direct_projection(
                snapshot=baseline,
                library=library,
                ell=mode,
                nk=4097,
            )
            change = np.max(np.abs(reference[:2]-coarse[:2])/scale[index, :2])
            assert 2.e-5 > change
            correction = actual["spectra"][index]-baseline["spectra"][index]
            error = np.max(np.abs(correction[:2]-reference[:2])/scale[index, :2])
            print(f"ell={mode:g}, direct Bessel comparison: {error:.3e}")
            assert 2.e-4 > error
        # Shear-shear rows do not receive this non-Limber correction, so
        # even roundoff-level changes there signal a block-placement error.
        np.testing.assert_array_equal(
            actual["spectra"][:, 2:, 2:],
            baseline["spectra"][:, 2:, 2:],
        )


    def test_backends_threads_and_high_ell(survey):
        """Preserve all crosses, model limits, symmetry and immutable snapshots.

        The production and notebook bindings agree bit for bit; each C_l
        matrix is symmetric and, normalized to unit diagonal, positive
        definite (its smallest eigenvalue, from np.linalg.eigvalsh, is
        positive); l = 400, above the cutoff 300, is pure Limber.
        """

        # Use an explicit high-ell grid to expose backend differences near the cap.
        edges, unused = survey
        ell = np.array([
            2.,
            8.,
            30.,
            100.,
            300.,
            400.,
        ])

        # The ordinary backend supplies a reference for the changed high-ell path.
        baseline = spectra(edges=edges, ell=ell)

        # Compare the notebook calculation at one thread with production at eight threads.
        ci.set_omp_threads(1)
        result = spectra(
            edges=edges,
            ell=ell,
            cutoff=300,
        )
        ci.set_omp_threads(8)
        production = spectra(
            edges=edges,
            ell=ell,
            cutoff=300,
            backend=ci.covariance,
        )

        # Exact equality checks thread determinism and symmetry before accuracy bounds.
        np.testing.assert_array_equal(result["spectra"], production["spectra"])
        np.testing.assert_array_equal(result["spectra"], result["spectra"].swapaxes(1, 2))
        np.testing.assert_array_equal(result["spectra"][-1], baseline["spectra"][-1])
        assert np.any(result["spectra"][:3, 0, 1] != baseline["spectra"][:3, 0, 1])
        assert np.any(result["spectra"][:3, :2, 2:] != baseline["spectra"][:3, :2, 2:])

        # Each covariance spectrum must remain a valid symmetric matrix.
        for matrix in result["spectra"]:
            norm = np.sqrt(np.outer(np.diag(matrix), np.diag(matrix)))
            assert 0.0 < np.linalg.eigvalsh(matrix/norm)[0]

        # Normalize the residual by diagonal power so weak bins do not dominate.
        norm = np.sqrt(
            np.outer(
                np.diag(baseline["spectra"][-2]),
                np.diag(baseline["spectra"][-2]),
            ),
        )
        assert 0.01 > np.max(np.abs(result["spectra"][-2]-baseline["spectra"][-2])/norm)

    return (
        test_direct_bessel_reference,
        test_backends_threads_and_high_ell,
    )


# Independent checks of full-sky spin-bin and discrete Fourier operators.
#
# An operator turns harmonic quantities into binned observables. The
# real-space operator K_l(bin) gives a bin-averaged correlation function
# from the angular power spectrum, xi(bin) = sum_l K_l(bin) C_l; its four
# probes use spin-weighted functions of the angle with spin pairs (2, 2)
# for xi+, (2, -2) for xi-, (2, 0) for gamma_t and (0, 0) for w(theta),
# written as Jacobi polynomials. The bandpower operator averages C_l over
# an integer band [first, last] with weights (2l + 1)/sum(2l + 1). The
# same operators project the harmonic covariance onto binned observables.
#
# The independent reference integrates Jacobi polynomials and independently
# checks their spin convention with high-precision factorial rotation sums.
# This test does not certify a survey covariance or its ell cutoff. The C
# functions are called through ctypes (argtypes and restype declare their
# C signatures).


def operators_row_pointers(array):
    """Address each live padded NumPy row without assuming flat storage."""
    pointer = ctypes.POINTER(ctypes.c_double)
    result = (pointer*len(array))()
    for index in range(len(array)):
        result[index] = array[index].ctypes.data_as(pointer)
    return result


def build_operators(
    ci,  # compiled survey interface
    angular_bins,  # outer angle in arcminutes and edge count
):
    """Bind the operators checks to one survey.

    Arguments:
      ci = compiled survey interface.
      angular_bins = maximum angle in arcminutes and number of bin edges.

    Returns:
      CovarianceOperators: project-bound unittest.TestCase class.
    """
    class CovarianceOperators(unittest.TestCase):
        """Check actual production operators, including output-row padding."""

        @classmethod
        def setUpClass(cls):
            """Load the project C symbols and independent reference."""

            cls.reference = reference
            cls.library = ctypes.CDLL(ci.__file__)
            integer = ctypes.c_int
            real_pointer = ctypes.POINTER(ctypes.c_double)
            integer_pointer = ctypes.POINTER(integer)
            rows = ctypes.POINTER(real_pointer)
            cls.library.realspace_operator_cov.argtypes = [
                integer,
                real_pointer,
                integer,
                integer,
                rows,
            ]
            cls.library.realspace_operator_cov.restype = None
            cls.library.bandpower_operator_cov.argtypes = [
                integer,
                integer,
                integer,
                integer_pointer,
                integer_pointer,
                rows,
            ]
            cls.library.bandpower_operator_cov.restype = None
            cls.library.omp_set_num_threads.argtypes = [integer]
            cls.library.omp_set_num_threads.restype = None
            # This suite compares each thread sweep with its four-thread
            # baseline. Give the calling test process its own team back.
            original = omp_max_threads(cls.library)
            cls.addClassCleanup(cls.library.omp_set_num_threads, original)
            cls.library.omp_set_num_threads(4)

        def angular(
            self,
            edges,  # angular bin edges [radians]
            ell_max,  # largest multipole of the angular operators
            nquad,  # Gauss-Legendre nodes per angular integration panel
        ):
            """Build four operators with sentinel columns after every output row.

            Each output row has three extra columns prefilled with the sentinel
            713.25, which the C code must leave in place (a write past the row
            would overwrite it).

            Arguments:
              edges   = angular bin edges [radians].
              ell_max = largest multipole.
              nquad   = Gauss-Legendre nodes per angular integration panel.

            Returns:
              array [4 probes, nbin, ell_max + 1], probes in the order xi+,
              xi-, gamma_t, w.
            """
            # Guard columns after the angular operators reveal a stride or length mismatch.
            edges = np.ascontiguousarray(edges, dtype=float)
            nbin = len(edges)-1
            storage = np.full((4*nbin, ell_max+4), 713.25)
            self.library.realspace_operator_cov(
                nbin,
                edges.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ell_max,
                nquad,
                operators_row_pointers(storage),
            )
            np.testing.assert_array_equal(storage[:, ell_max+1:], 713.25)
            return storage[:, :ell_max+1].reshape(
                4,
                nbin,
                ell_max+1,
            ).copy()

        def bands(
            self,
            first,  # first multipole of each band, inclusive
            last,  # last multipole of each band, inclusive
            ell_min,  # multipole of column zero
            nell,  # number of multipole columns
        ):
            """Build inclusive integer bands, preserving padding and input arrays.

            Arguments:
              first, last = first and last multipole of each band (inclusive).
              ell_min     = the multipole of column 0.
              nell        = number of multipole columns.

            Returns:
              array [n_band, nell] of band weights; the three sentinel
              columns (-719.5) must survive the call.
            """
            first = np.ascontiguousarray(first, dtype=np.int32)
            last = np.ascontiguousarray(last, dtype=np.int32)
            storage = np.full((len(first), nell+3), -719.5)
            pointer = ctypes.POINTER(ctypes.c_int)
            self.library.bandpower_operator_cov(
                len(first),
                ell_min,
                nell,
                first.ctypes.data_as(pointer),
                last.ctypes.data_as(pointer),
                operators_row_pointers(storage),
            )
            np.testing.assert_array_equal(storage[:, nell:], -719.5)
            return storage[:, :nell].copy()

        def test_factorial_rotation_averages(self):
            """Check low degrees, tiny xi- and broad bins at 60-digit precision."""
            edges = np.array([
                0.0007,
                0.001,
                0.1,
                0.5,
            ])
            actual = self.angular(
                edges=edges,
                ell_max=9,
                nquad=64,
            )
            # the spin pairs of the four probes: xi+, xi-, gamma_t, w
            pairs = [
                (2, 2),
                (2, -2),
                (2, 0),
                (0, 0),
            ]
            for probe, (first, second) in enumerate(pairs):
                for row in range(3):
                    for ell in (
                        2,
                        3,
                        5,
                        9,
                    ):
                        expected = self.reference.high_precision_bin(
                            lower=edges[row],
                            upper=edges[row+1],
                            ell=ell,
                            first=first,
                            second=second,
                        )
                        np.testing.assert_allclose(
                            actual[probe, row, ell],
                            expected,
                            rtol=5.e-13,
                            atol=0,
                        )
            # spin-2 probes have no l = 0, 1 modes; the scalar monopole of a
            # bin average is 1/(4 pi)
            np.testing.assert_array_equal(actual[:3, :, :2], 0.0)
            np.testing.assert_allclose(
                actual[3, :, 0],
                1/(4*np.pi),
                rtol=3.e-15,
            )

        def test_high_ell_independent_polynomials(self):
            """Check every bin through ell=50000 with SciPy's polynomial evaluator."""
            # 20 log-spaced bins from 2.5 to 250 arcmin, in radians; errors
            # are measured relative to the mode density (2l+1)/(4 pi)
            edges = np.geomspace(
                2.5,
                250.0,
                21,
            )*np.pi/(180*60)
            multipoles = np.array([
                2,
                3,
                10,
                100,
                1000,
                10000,
                30000,
                50000,
            ])
            actual = self.angular(
                edges=edges,
                ell_max=50000,
                nquad=512,
            )
            expected = self.reference.angular_operator(
                edges=edges,
                multipoles=multipoles,
                nquad=512,
            )
            normalization = (2*multipoles+1)/(4*np.pi)
            error = np.abs(actual[:, :, multipoles]-expected)/normalization
            print(f"  spin-bin polynomial error / mode density: {error.max():.9e}")
            self.assertLess(error.max(), 1.e-10)

        def test_narrow_bins_and_endpoints(self):
            """Retain tiny-angle shear and resolve endpoints without edge subtraction."""
            edges = np.array([
                0.0,
                1.e-8,
                1.e-8+1.e-14,
                np.pi,
            ])
            actual = self.angular(
                edges=edges,
                ell_max=7,
                nquad=64,
            )
            pairs = [
                (2, 2),
                (2, -2),
                (2, 0),
                (0, 0),
            ]
            for probe, (first, second) in enumerate(pairs):
                for row in range(3):
                    expected = self.reference.high_precision_bin(
                        lower=edges[row],
                        upper=edges[row+1],
                        ell=7,
                        first=first,
                        second=second,
                    )
                    # The first two bins have tiny but nonzero xi-: an absolute
                    # tolerance would hide losing it. The almost full-sky last
                    # bin can instead have a vanishing scalar integral.
                    absolute_tolerance = 0.0
                    if 2 == row:
                        absolute_tolerance = 5.e-15
                    np.testing.assert_allclose(
                        actual[probe, row, 7],
                        expected,
                        rtol=2.e-12,
                        atol=absolute_tolerance,
                    )

        def test_angular_refinement(self):
            """Measure quadrature separately from polynomial recurrence error."""
            # Normalize by mode density so quadrature error is comparable across multipoles.
            edges = np.geomspace(
                2.5,
                250.0,
                21,
            )*np.pi/(180*60)
            coarse = self.angular(
                edges=edges,
                ell_max=50000,
                nquad=256,
            )
            fine = self.angular(
                edges=edges,
                ell_max=50000,
                nquad=512,
            )
            normalization = (2*np.arange(50001)+1)/(4*np.pi)
            error = np.abs(coarse-fine)/normalization
            print(f"  spin-bin 256 -> 512 / mode density: {error.max():.9e}")
            self.assertLess(error.max(), 2.e-10)

        def test_high_multipole_wide_bin_against_antiderivative(self):
            """Resolve the widest angular bin through ell=100000 independently of GL."""
            # The last logarithmic bin of this angular grid, in radians.
            upper_arcmin, edge_count = angular_bins
            edges = np.geomspace(
                2.5,
                upper_arcmin,
                edge_count,
            )[-2:]*np.pi/(180*60)
            ell = np.arange(
                20000,
                100001,
                500,
            )
            lower, upper = np.cos(edges)
            # Integrate P_ell(x) analytically between the two cosines. The
            # antiderivative is (P_(ell+1)-P_(ell-1))/(2*ell+1); multiplying by
            # the harmonic mode density cancels its denominator. These large
            # angles avoid the small-angle endpoint cancellation of xi-.
            expected = (
                eval_legendre(ell+1, lower)-eval_legendre(ell-1, lower)
                -eval_legendre(ell+1, upper)+eval_legendre(ell-1, upper)
            )/(4*np.pi*(lower-upper))
            for count in (
                64,
                96,
                128,
            ):
                actual = self.angular(
                    edges=edges,
                    ell_max=100000,
                    nquad=count,
                )[3, 0, ell]
                error = np.max(np.abs(actual-expected))/np.max(np.abs(expected))
                self.assertLess(error, 1.e-6)

        def test_precomputed_rule_floor_and_polynomial_integrals(self):
            """Check tabulated rules and the supported native GSL rules."""
            # Each Gauss-Legendre rule on [-1, 1] must integrate
            # x^degree exactly: 2/(degree+1) for even degrees; other node
            # counts are refused. Stored rules reach roundoff precision.
            # Generated high-order GSL rules have ~1e-10 normalization error;
            # Allow 1e-9 absolute error for those integrals; a relative check
            # would amplify the same weight error for small moments.
            for count in (
                64,
                96,
                128,
                256,
                512,
                1024,
                2048,
                4096,
                8192,
            ):
                nodes, weights = ci.covariance_integration_rule(nquad=count)
                self.assertTrue(np.all(0.0 < np.diff(nodes)))
                self.assertTrue(np.all(0.0 < weights))
                for degree in (
                    0,
                    2,
                    10,
                    20,
                ):
                    integral = np.dot(weights, nodes**degree)
                    np.testing.assert_allclose(
                        integral,
                        2/(degree+1),
                        rtol=2.e-14 if 1024 >= count else 0.,
                        atol=0. if 1024 >= count else 1.e-9,
                    )
            for count in (
                16,
                32,
                65,
                384,
                2049,
                8193,
            ):
                def attempt():
                    """Pass an unsupported quadrature count to the native boundary."""
                    ci.covariance_integration_rule(nquad=count)
                assert_aborts(attempt, "unsupported quadrature rule")

        def test_thread_and_geometry_roundtrip(self):
            """Bitwise outputs at 1/4/8 threads, with changed/restored angular bins."""

            # Keep the angular grid fixed while checking multiple native thread counts.
            edges = np.array([
                0.001,
                0.003,
                0.01,
                0.07,
            ])

            # Store each thread result before perturbing the geometry.
            outputs = []
            for threads in (
                1,
                4,
                8,
            ):
                self.library.omp_set_num_threads(threads)
                outputs.append(self.angular(
                    edges=edges,
                    ell_max=2048,
                    nquad=128,
                ))

            # The shifted geometry should matter, while restoring it should recover the
            # baseline.
            for output in outputs[1:]:
                np.testing.assert_array_equal(output, outputs[0])
            shifted = self.angular(
                edges=edges*1.01,
                ell_max=2048,
                nquad=128,
            )
            self.assertGreater(np.max(np.abs(shifted-outputs[0])), 1.e-3)
            restored = self.angular(
                edges=edges,
                ell_max=2048,
                nquad=128,
            )
            np.testing.assert_array_equal(restored, outputs[0])
            self.library.omp_set_num_threads(4)

        def test_discrete_band_gaussian_and_connected(self):
            """Exact mode count, overlapping-band covariance and constant cNG."""
            first = np.array([
                2,
                5,
                11,
                8,
            ])
            last = np.array([
                4,
                10,
                11,
                15,
            ])
            ell = np.arange(2, 19)
            operators = self.bands(
                first=first,
                last=last,
                ell_min=2,
                nell=len(ell),
            )
            expected = np.zeros_like(operators)
            counts = np.empty(len(first))
            for band in range(len(first)):
                inside = (ell >= first[band]) & (ell <= last[band])
                counts[band] = np.sum(2*ell[inside]+1)
                expected[band, inside] = (2*ell[inside]+1)/counts[band]
            # SIMD multiplies by the shared reciprocal; NumPy divides directly.
            # Their one-rounding difference can reach one binary64 ulp.
            np.testing.assert_allclose(
                operators,
                expected,
                rtol=5.e-16,
                atol=0,
            )
            np.testing.assert_allclose(
                operators.sum(axis=1),
                1,
                rtol=3.e-16,
            )
            # a Gaussian harmonic covariance wick/((2l+1) f_sky) projected
            # onto the bands: np.einsum("il,l,jl->ij", A, w, A) is
            # sum_l A[i,l] w[l] A[j,l], the matrix A diag(w) A^T (optimize=False
            # keeps a fixed summation order). Bands that share no multipole
            # (bands 0 and 1) are uncorrelated; overlapping ones (1 and 3)
            # are positively correlated.
            fsky = 0.3
            wick = 7.0
            covariance = np.einsum(
                "il,l,jl->ij",
                operators,
                wick/((2*ell+1)*fsky),
                operators,
                optimize=False,
            )
            np.testing.assert_allclose(
                np.diag(covariance),
                wick/(fsky*counts),
                rtol=3.e-16,
            )
            self.assertEqual(covariance[0, 1], 0.0)
            self.assertGreater(covariance[1, 3], 0.0)
            # a constant connected covariance (2.5 for every l, m) stays 2.5
            # after projection, because every band's weights sum to one
            connected = np.einsum(
                "il,lm,jm->ij",
                operators,
                np.full((len(ell), len(ell)), 2.5),
                operators,
            )
            np.testing.assert_allclose(
                connected,
                2.5,
                rtol=6.e-16,
            )


    return CovarianceOperators


# Check nonlinear galaxy spectra reconstructed from a low-rank SVD.
#
# The non-Limber correction projects three-dimensional power onto angular
# multipoles with spherical Bessel functions. For galaxy pairs, a singular
# value decomposition (SVD) compresses the nonlinear radial power into a
# chosen number of modes. These project-bound checks compare the compressed
# result with direct Bessel sums, compare notebook and production bindings,
# and run fatal native-input checks in child processes. Project test modules
# call ``build_svd`` and publish its returned test setups and tests to pytest.


def build_svd(
    ci,  # compiled survey interface
    survey_inputs,  # two-bin survey inputs
    script,  # project test script used for invalid calls
):
    """Bind the svd checks to one survey.

    Arguments:
      ci = compiled survey interface.
      survey_inputs = two-bin input helpers bound to this project.
      script = path of the project script for invalid-input workers.

    Returns:
      tuple, in positional order:
        1. survey: module-scoped test setup with panel edges, library and inputs.
        2. spectra: helper that requests a selected SVD rank and multipoles.
        3. test_direct_nonlinear_gg
        4. test_signed_lens_window_cross
        5. test_rank_cap_and_unchanged_fields
        6. test_production_binding_and_threads
        7. test_rejected_combinations
        8. invalid_attempt: worker entry that makes one malformed native call.
    """
    @pytest.fixture(scope="module")
    def survey(tmp_path_factory):
        """Install the overlapping two-lens survey with zero magnification.

        The setup writes one CAMB archive, initializes the compiled core,
        and restores the caller's OpenMP thread count after this module.
        """
        # Restore the process-wide OpenMP team after the SVD setup finishes.
        directory = tmp_path_factory.mktemp("svd")/"inputs"
        survey_inputs.create_inputs(directory=directory)
        configuration = survey_inputs.initialize(ci=ci, directory=directory)
        ci.set_nuisance_bias(
            B1=configuration["survey"]["bias"],
            B2=[0.0, 0.0],
            B_MAG=[0.0, 0.0],
            B3nl=[0.0, 0.0],
            BK=[0.0, 0.0],
        )
        edges = survey_inputs.panel_edges(configuration=configuration)
        library = ctypes.CDLL(ci.__file__)
        original_threads = omp_max_threads(library)
        try:
            yield (
                edges,
                library,
                directory,
            )
        finally:
            ci.set_omp_threads(original_threads)


    def spectra(
        edges,  # scale-factor panel edges
        ell,  # requested angular multipoles
        rank,  # zero for FKEM, 1..16 for nonlinear gg SVD
        cutoff=32,  # last corrected integer multipole
        nquad=256,  # Gaussian radial nodes per panel
        nchi=4097,  # logarithmic distance samples for FFTLog
        backend=ci,  # notebook or production covariance binding
    ):
        """Calculate all field pairs with explicit SVD and FKEM controls.

        Arguments:
          edges   = scale-factor panel edges of the synthetic survey.
          ell     = requested multipoles, with integer values through cutoff.
          rank    = 0 for FKEM gg, 1..16 for nonlinear SVD gg.
          cutoff  = last corrected integer multipole.
          nquad   = Gaussian radial nodes per panel.
          nchi    = logarithmic distance samples for FFTLog.
          backend = notebook or production covariance binding.

        Returns:
            Native snapshot with spectra [nell, 4, 4], geometry and windows.
        """
        return backend.covariance_spectra(
            ell=np.asarray(ell, dtype=float),
            a_edges=edges,
            nquad=nquad,
            nwindow=4097,
            include_ia=False,
            include_rsd=False,
            linear=False,
            nonlimber_lmax=cutoff,
            nonlimber_nchi=nchi,
            nonlimber_lowrank_rank=rank,
        )


    def test_direct_nonlinear_gg(survey):
        """Resolve the direct integral before testing every auto and cross pair."""
        (
            edges,
            library,
            unused,
        ) = survey
        ell = np.array([
            2.0,
            9.0,
            32.0,
        ])
        actual = spectra(
            edges=edges,
            ell=ell,
            rank=16,
        )
        reference = direct_nonlinear_gg(
            snapshot=actual,
            library=library,
            multipoles=ell,
            nk=2049,
            nlens=2,
        )
        coarse_k = direct_nonlinear_gg(
            snapshot=actual,
            library=library,
            multipoles=ell,
            nk=1025,
            nlens=2,
        )
        shorter_k = direct_nonlinear_gg(
            snapshot=actual,
            library=library,
            multipoles=ell,
            nk=2049,
            nlens=2,
            kmax=1500.0,
        )
        lower_start = direct_nonlinear_gg(
            snapshot=actual,
            library=library,
            multipoles=ell,
            nk=2049,
            nlens=2,
            kmin=0.0005,
        )
        diagonal = np.diagonal(
            actual["spectra"][:, :2, :2],
            axis1=1,
            axis2=2,
        )
        step_error = gg_relative_error(
            left=reference,
            right=coarse_k,
            diagonal=diagonal,
        )
        tail_error = gg_relative_error(
            left=reference,
            right=shorter_k,
            diagonal=diagonal,
        )
        low_k_error = gg_relative_error(
            left=reference,
            right=lower_start,
            diagonal=diagonal,
        )
        svd_error = gg_relative_error(
            left=actual["spectra"][:, :2, :2],
            right=reference,
            diagonal=diagonal,
        )
        print(
            f"nonlinear gg direct: k step {step_error:.3e}, "
            f"high/low k tails {tail_error:.3e}/{low_k_error:.3e}, "
            f"SVD {svd_error:.3e}"
        )
        # The first two fields are the lens bins. The [:, :2, :2] block
        # therefore contains two gg auto spectra and both cross entries.
        # Resolve the direct k integral a factor of ten more tightly than
        # the SVD comparison so its integration error cannot hide a failure.
        assert step_error < 2.e-7
        assert tail_error < 2.e-7
        assert low_k_error < 2.e-7
        assert svd_error < 2.e-6

        lower_quadrature = spectra(
            edges=edges,
            ell=ell,
            rank=16,
            nquad=128,
        )
        lower_reference = direct_nonlinear_gg(
            snapshot=lower_quadrature,
            library=library,
            multipoles=ell,
            nk=2049,
            nlens=2,
        )
        quadrature_error = gg_relative_error(
            left=reference,
            right=lower_reference,
            diagonal=diagonal,
        )
        print(f"nonlinear gg direct quadrature 128 to 256 nodes: {quadrature_error:.3e}")
        assert quadrature_error < 2.e-6

        coarse_radial = spectra(
            edges=edges,
            ell=ell,
            rank=16,
            nchi=2049,
        )
        fine_radial = spectra(
            edges=edges,
            ell=ell,
            rank=16,
            nchi=8193,
        )
        radial_error = gg_relative_error(
            left=actual["spectra"][:, :2, :2],
            right=coarse_radial["spectra"][:, :2, :2],
            diagonal=diagonal,
        )
        fine_error = gg_relative_error(
            left=actual["spectra"][:, :2, :2],
            right=fine_radial["spectra"][:, :2, :2],
            diagonal=diagonal,
        )
        print(
            f"nonlinear gg FFTLog distance 2049/8193 vs 4097: "
            f"{radial_error:.3e}, {fine_error:.3e}"
        )
        # The coarse distance grid has a looser bound. Refinement must
        # reduce the discrepancy and meet the direct comparison's tolerance.
        assert radial_error < 2.e-5
        assert fine_error < radial_error
        assert fine_error < 2.e-6


    def test_signed_lens_window_cross(survey):
        """A negative linear bias reverses the cross spectrum in both routes."""
        (
            edges,
            library,
            unused_directory,
        ) = survey
        ci.set_nuisance_bias(
            B1=[1.4, -1.8],
            B2=[0.0, 0.0],
            B_MAG=[0.0, 0.0],
            B3nl=[0.0, 0.0],
            BK=[0.0, 0.0],
        )

        # Native bias is shared state; try/finally restores it on success or failure.
        try:
            ell = np.array([2.0, 9.0])
            actual = spectra(
                edges=edges,
                ell=ell,
                rank=16,
            )
            reference = direct_nonlinear_gg(
                snapshot=actual,
                library=library,
                multipoles=ell,
                nk=2049,
                nlens=2,
            )

            # The cross block must reverse sign while the diagonal normalizes its
            # comparison with the direct integral.
            diagonal = np.diagonal(
                actual["spectra"][:, :2, :2],
                axis1=1,
                axis2=2,
            )
            error = gg_relative_error(
                left=actual["spectra"][:, :2, :2],
                right=reference,
                diagonal=diagonal,
            )
            print(f"signed nonlinear gg cross: {error:.3e}")
            assert np.all(actual["spectra"][:, 0, 1] < 0.0)
            assert error < 2.e-6
        finally:
            # Reset all five bias fields so later tests start from the same native
            # nuisance state.
            ci.set_nuisance_bias(
                B1=[1.4, 1.8],
                B2=[0.0, 0.0],
                B_MAG=[0.0, 0.0],
                B3nl=[0.0, 0.0],
                BK=[0.0, 0.0],
            )


    def test_rank_cap_and_unchanged_fields(survey):
        """Check rank convergence, inclusive cap and unmodified gs/shear."""
        (
            edges,
            unused_library,
            unused_directory,
        ) = survey
        ell = [
            2.0,
            9.0,
            32.0,
            33.0,
            40.0,
        ]
        fkem = spectra(
            edges=edges,
            ell=ell,
            rank=0,
        )
        rank_two = spectra(
            edges=edges,
            ell=ell,
            rank=2,
        )
        rank_eight = spectra(
            edges=edges,
            ell=ell,
            rank=8,
        )
        rank_sixteen = spectra(
            edges=edges,
            ell=ell,
            rank=16,
        )
        diagonal = np.diagonal(
            rank_sixteen["spectra"][:, :2, :2],
            axis1=1,
            axis2=2,
        )
        # Only the first three multipoles (2, 9, 32) are within the
        # non-Limber cutoff. The other two must keep their Limber values.
        error_two = gg_relative_error(
            left=rank_two["spectra"][:3, :2, :2],
            right=rank_sixteen["spectra"][:3, :2, :2],
            diagonal=diagonal[:3],
        )
        error_eight = gg_relative_error(
            left=rank_eight["spectra"][:3, :2, :2],
            right=rank_sixteen["spectra"][:3, :2, :2],
            diagonal=diagonal[:3],
        )
        print(f"nonlinear gg rank 2/8 vs 16: {error_two:.3e}, {error_eight:.3e}")
        assert error_eight < error_two
        assert error_eight < 2.e-6
        assert np.any(rank_sixteen["spectra"][:3, 0, 1] != fkem["spectra"][:3, 0, 1])
        assert rank_sixteen["spectra"][2, 0, 1] != fkem["spectra"][2, 0, 1]
        for result in (
            rank_two,
            rank_eight,
            rank_sixteen,
        ):
            np.testing.assert_array_equal(
                result["spectra"][:, :2, 2:], fkem["spectra"][:, :2, 2:],
            )
            np.testing.assert_array_equal(
                result["spectra"][:, 2:, 2:], fkem["spectra"][:, 2:, 2:],
            )
            np.testing.assert_array_equal(
                result["spectra"][3:, :2, :2], fkem["spectra"][3:, :2, :2],
            )
            np.testing.assert_array_equal(
                result["spectra"], result["spectra"].swapaxes(1, 2),
            )
            for matrix in result["spectra"][:3, :2, :2]:
                assert np.linalg.eigvalsh(matrix)[0] > 0.0


    def test_production_binding_and_threads(survey):
        """Require exact agreement across bindings and one or eight threads."""

        # Read the saved survey inputs used by both notebook and production routes.
        (
            edges,
            unused_library,
            unused_directory,
        ) = survey
        ell = [
            2.0,
            9.0,
            32.0,
            33.0,
        ]

        # The one-thread evaluations must agree across the two bindings.
        ci.set_omp_threads(1)
        notebook = spectra(
            edges=edges,
            ell=ell,
            rank=8,
        )
        production_one = spectra(
            edges=edges,
            ell=ell,
            rank=8,
            backend=ci.covariance,
        )

        # Repeat both bindings at eight threads to expose shared-state races.
        ci.set_omp_threads(8)
        production = spectra(
            edges=edges,
            ell=ell,
            rank=8,
            backend=ci.covariance,
        )
        notebook_eight = spectra(
            edges=edges,
            ell=ell,
            rank=8,
        )

        # Bitwise equality is required because the same native calculation is reused.
        np.testing.assert_array_equal(production_one["spectra"], notebook["spectra"])
        np.testing.assert_array_equal(production["spectra"], notebook["spectra"])
        np.testing.assert_array_equal(notebook_eight["spectra"], notebook["spectra"])


    # The command parser and the rejection tests share exactly the same
    # cases. Each value identifies the error from the intended C check.
    rejection_messages = {
        "magnification": "zero lens magnification bias",
        "linear": "linear=false",
        "one_loop": "include_oneloop=false",
        "rsd": "include_rsd=false",
        "no_cutoff": "nonlimber_lmax>=2",
        "rank_negative": "nonlimber_lowrank_rank must be",
        "rank_large": "nonlimber_lowrank_rank must be",
        "fractional_ell": "requires integer ell",
    }

    @pytest.mark.parametrize(("case", "message"), rejection_messages.items())
    def test_rejected_combinations(
        survey,  # initialized two-lens setup
        case,  # unsupported option selected for the child process
        message,  # expected native rejection text
    ):
        """Run fatal compiled-input checks in fresh processes and inspect why."""
        (
            unused_edges,
            unused_library,
            directory,
        ) = survey
        # A typo in --invalid must stop before the worker reaches a valid C call.
        with pytest.raises(ValueError, match="Unknown native rejection case"):
            invalid_attempt(case="unknown_case", directory=directory)
        command = [
            sys.executable,
            str(Path(script).resolve()),
            "--invalid",
            case,
            str(directory),
        ]
        process = run_worker(
            args=command,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        output = process.stdout+process.stderr
        assert 1 == process.returncode, output
        assert "[critical] covariance_limber_spectra:" in output
        assert message in output


    def invalid_attempt(
        case,  # unsupported option to pass to the native interface
        directory,  # saved synthetic survey and cosmology inputs
    ):
        """Pass one known malformed option to the initialized native interface.

        The dispatch rejects unknown names before loading survey inputs. That
        prevents a typo in the worker's --invalid argument from reaching a
        scientifically valid native call and appearing as a native rejection.

        Arguments:
          case      = one of the eight native rejection cases below.
          directory = folder holding saved survey and cosmology inputs.

        Returns:
          nothing; a supported case is expected to terminate the worker.

        Raises:
          ValueError when case does not name a supported rejection check.
        """

        # Reject an unknown case before initialization, so the worker tests the intended
        # failure.
        if case not in rejection_messages:
            supported = ", ".join(rejection_messages)
            raise ValueError(
                f"Unknown native rejection case {case!r}; expected one of "
                f"{supported}. Select a supported case to test the intended "
                "invalid input."
            )

        # Initialize the same survey inputs as a valid covariance call.
        configuration = survey_inputs.initialize(ci=ci, directory=directory)
        survey = configuration["survey"]
        magnification = [0.0, 0.0]

        # Only the magnification case needs the survey's nonzero magnification values.
        if "magnification" == case:
            magnification = survey["magnification"]
        ci.set_nuisance_bias(
            B1=survey["bias"],
            B2=[0.0, 0.0],
            B_MAG=magnification,
            B3nl=[0.0, 0.0],
            BK=[0.0, 0.0],
        )

        # Start with a valid small spectrum call and change one rejected control below.
        options = {
            "ell": np.array([2.0]),
            "a_edges": survey_inputs.panel_edges(configuration=configuration),
            "nquad": 64,
            "nwindow": 257,
            "include_ia": False,
            "include_rsd": "rsd" == case,
            "linear": "linear" == case,
            "include_oneloop": "one_loop" == case,
            "nonlimber_lmax": 2,
            "nonlimber_nchi": 1025,
            "nonlimber_lowrank_rank": 17 if "rank_large" == case else 2,
        }

        # Each case isolates a single invalid rank, cutoff, or multipole input.
        if "rank_negative" == case:
            options["nonlimber_lowrank_rank"] = -1
        if "no_cutoff" == case:
            options["nonlimber_lmax"] = 0
        if "fractional_ell" == case:
            options["ell"] = np.array([2.5])
            options["nonlimber_lmax"] = 3
        ci.covariance.covariance_spectra(**options)

    return (
        survey,
        spectra,
        test_direct_nonlinear_gg,
        test_signed_lens_window_cross,
        test_rank_cap_and_unchanged_fields,
        test_production_binding_and_threads,
        test_rejected_combinations,
        invalid_attempt,
    )


# Check low-mass extrapolation away from the fiducial cosmology.
#
# The halo moment I11(k) is a mass integral down to M -> 0. The default
# mass panels (halo_mass_edges) end in eleven four-decade panels below
# 10^4 Msun/h, and the Wynn epsilon algorithm (a sequence-acceleration
# method) extrapolates their partial integrals to the full integral. A
# high-order Wynn estimate can be finite but unstable. Comparing against
# deep finite integrals exposes that failure; checking only I11(0)=1 does
# not, because the additive completion enforces that identity by construction.


# three cosmologies: the fiducial, a low-amplitude one, and a
# high-amplitude one with w = -0.8 (pytest runs the test once for each)


def build_wynn_cosmologies(
    ci,  # compiled survey interface
    survey,  # project survey adapter
):
    """Bind the wynn cosmologies checks to one survey.

    Arguments:
      ci = compiled survey interface.
      survey = survey adapter with the forecast configuration.

    Returns:
      test_wynn_against_deep_finite_integral: project-bound pytest test function.
    """
    @pytest.mark.parametrize(
        "changes",
        [
            {},
            {
                "omegam": 0.25,
                "ns": 0.92,
                "As_1e9": 1.7,
            },
            {
                "omegam": 0.35,
                "ns": 1.0,
                "As_1e9": 2.5,
                "w": -0.8,
                "w0pwa": -0.8,
            },
        ],
    )
    def test_wynn_against_deep_finite_integral(changes):
        """Retain the 1e-5 diagnostic tolerance through z=39 and k=300 h/Mpc.

        Split the first tail panel to request the ordinary finite integral.
        Both paths retain the same mass interval and zero-k completion. The
        split-edge control runs with a 256-node rule, and the unsplit Wynn
        extrapolation is compared against it at 96, 128 and 256 nodes.
        Where the Wynn extrapolation fails, extra nodes do not cure it, so
        this comparison is the check.
        """
        settings = survey.configuration(gaussian={"nonlimber": False, "ia": "none"})
        settings["cosmology"].update(changes)
        survey.initialize(interface=ci, settings=settings)

        # six redshifts up to z = 39 and k from 0 to 300 h/Mpc, converted to
        # H0/c units (times c/H0 = 2997.92458 Mpc/h); np.r_ joins the 0 and
        # the log-spaced values into one array, np.tile repeats the row per a
        a = 1/(1+np.array([
            0.01,
            0.5,
            1.0,
            3.0,
            10.0,
            39.0,
        ]))
        wave = np.r_[0.0, np.geomspace(
            start=0.001,
            stop=300,
            num=31,
        )]
        k = np.tile(wave*2997.92458, (len(a), 1))
        edges = halo_mass_edges()
        finite_edges = np.sort(np.r_[edges, (edges[0]+edges[1])/2])
        expected, unused = ci.covariance.covariance_halo_moments(
            a=a,
            k=k,
            lnm_edges=finite_edges,
            nquad=256,
            pair_moments=False,
        )

        for nquad in (
            96,
            128,
            256,
        ):
            actual, unused = ci.covariance.covariance_halo_moments(
                a=a,
                k=k,
                lnm_edges=edges,
                nquad=nquad,
                pair_moments=False,
            )
            np.testing.assert_allclose(
                actual=actual[:, 0],
                desired=1.0,
                rtol=0,
                atol=4.e-15,
            )
            np.testing.assert_allclose(
                actual=actual,
                desired=expected,
                rtol=1.e-5,
                atol=0,
            )

    return test_wynn_against_deep_finite_integral
