"""Shared n(z) cache and sample-node checks for survey interfaces.

Live n(z) selection changes must behave like any other cache
invalidation. Flipping the z-column reading (Z_LOW left edges, Z_MID
sample points), the reconstruction (midpoint curve, histogram plus
Akima), the preparation factor or the stage-1 interpolant must take
effect on the very next query, move the fiducial means together with
the curves, and restore every value bit for bit when the original
selection returns.

The cache checks compare readouts and fiducial means bitwise on
synthetic histograms without evaluating cosmology. The means matter
because the lens means are the pivot of the photo-z stretch. A
separate sample-node check compares the production readers with an
analytic linear density.

Each project's tests/data_vector/test_nz_cache_roundtrip.py is a thin
stub. It resolves its compiled interface and binds the three common
cache checks returned by build_nz_cache_tests. DESI and DES Y6 also bind
the sample-node check.
"""
import ctypes
import os
from pathlib import Path

import numpy as np
import pytest

# How many trailing entries of _state() hold fiducial means (two lens
# bins, then two source bins); the rest are dense reader samples.
NMEANS = 4


def _compiled_readers(ci):
    """The production C readers and mean accessors inside the module.

    ci is the project's compiled interface module; the shared C
    symbols are reached through the same loaded library with ctypes,
    exactly as the projects' reader regressions do.
    """
    library = ctypes.CDLL(str(Path(ci.__file__).resolve()))
    for name in ("nz_source_photoz", "nz_lens_photoz"):
        getattr(library, name).argtypes = [ctypes.c_double, ctypes.c_int]
        getattr(library, name).restype = ctypes.c_double
    for name in ("zmean", "zmean_source"):
        getattr(library, name).argtypes = [ctypes.c_int]
        getattr(library, name).restype = ctypes.c_double
    return library


def _write_histogram(tmp_path, irregular):
    """A two-bin synthetic histogram file, uniform or irregular in z."""
    z = np.arange(9, dtype=float) * .1 + .05
    if irregular:
        z = np.array([.05, .11, .18, .24, .39, .42, .61, .76, .85])
    heights = np.array([0., .2, .7, 1., .4, .6, .1, 0., 0.])
    table = np.column_stack((z, heights, heights[::-1]))
    filename = tmp_path / "histogram.nz"
    np.savetxt(fname=filename, X=table)
    return filename


def _load_sample(ci, filename):
    """Load the two-bin test histogram as both lens and source n(z)."""
    ci.init_redshift_distributions_from_files(
        lens_multihisto_file=str(filename), lens_ntomo=2,
        source_multihisto_file=str(filename), source_ntomo=2)


def _write_ss_endpoint_histogram(tmp_path, terminal_bins, late_second=False):
    """Write two compact source bins, optionally reaching the last sample.

    The long zero tail after the second bin makes its natural-cubic
    interpolation smaller than machine precision well before the final row.

    Arguments:
      tmp_path      = pytest temporary directory for the histogram.
      terminal_bins = bin indices with a nonzero final density sample.
      late_second   = whether bin 1 also has support near the final row.

    Returns:
      Path to the two-bin histogram on a uniform redshift grid.
    """
    z = .05 + np.arange(161, dtype=float) * .01
    heights = np.zeros((z.size, 2))
    heights[18:29, 0] = 1.
    heights[42:53, 1] = 1.
    if late_second:
        heights[-9:-4, 1] = 1.
    for tomo in terminal_bins:
        heights[-1, tomo] = 1.
    filename = tmp_path / "ss_endpoint.nz"
    np.savetxt(fname=filename, X=np.column_stack((z, heights)))
    return filename


def _ss_endpoint_reader(ci):
    """Resolve the shear and full-source endpoints from the loaded library.

    Arguments:
      ci = compiled project interface containing the shared C library.

    Returns:
      Two ctypes functions returning endpoints in redshift.
    """
    library = _compiled_readers(ci)
    endpoint = library.zmax_ss_limber
    endpoint.argtypes = []
    endpoint.restype = ctypes.c_double
    library.zmax_source_photoz.argtypes = []
    library.zmax_source_photoz.restype = ctypes.c_double
    return endpoint, library.zmax_source_photoz


def _state(library):
    """Everything one n(z) selection owns: curves plus fiducial means.

    The dense samples watch the reconstructed curves; the means watch
    the derived state only the sample loaders compute.
    """
    query = np.linspace(start=.025, stop=1.0, num=2001)
    values = []
    for sample in ("source", "lens"):
        reader = getattr(library, "nz_" + sample + "_photoz")
        for tomo in range(2):
            values.append(np.fromiter(
                (reader(float(x), tomo) for x in query),
                dtype=float, count=query.size))
    means = [library.zmean(tomo) for tomo in range(2)]
    means += [library.zmean_source(tomo) for tomo in range(2)]
    return np.concatenate([np.asarray(values).ravel(), np.asarray(means)])


def build_nz_cache_tests(ci):
    """Build the reader checks against one compiled interface.

    Returns a dict of pytest test callables. The project stub assigns
    each to a module-level name, which is how pytest collects them:

        _suite = build_nz_cache_tests(ci)
        test_zmid_convention_round_trip = _suite["zmid_convention"]
        test_density_at_sample_nodes = _suite["sample_nodes"]
        test_reconstruction_round_trip = _suite["reconstruction"]
        test_interpolant_round_trip = _suite["interpolant"]
        test_histogram_reader_refinement = _suite["histogram_refinement"]
    """

    @pytest.mark.parametrize("mode,factor", ((0, 3), (1, 3), (1, 7)))
    @pytest.mark.parametrize("irregular", (False, True))
    def test_zmid_convention_round_trip(irregular, mode, factor, tmp_path):
        """Z_LOW <-> Z_MID flips rebuild curves and means, and restore bitwise."""
        library = _compiled_readers(ci)
        filename = _write_histogram(tmp_path, irregular)
        try:
            ci.initial_setup()
            ci.init_accuracy_boost(accuracy_boost=1, integration_accuracy=0)
            ci.init_photoz_conventions(interpolation_type=0, zmid_convention=0)
            ci.init_photoz_histogram_akima(enabled=mode,
                                           preparation_factor=factor)
            _load_sample(ci, filename)
            base = _state(library)

            # Repeating the same selection must not move a single bit.
            ci.init_photoz_conventions(interpolation_type=0, zmid_convention=0)
            np.testing.assert_array_equal(_state(library), base)

            # The flip reads the same z column as sample points instead
            # of left edges, which moves every histogram edge by half a
            # cell: the curves and the fiducial means must change
            # together, on the very next query.
            ci.init_photoz_conventions(interpolation_type=0, zmid_convention=1)
            flipped = _state(library)
            assert np.all(np.isfinite(flipped))
            assert not np.array_equal(flipped[:-NMEANS], base[:-NMEANS])
            assert not np.array_equal(flipped[-NMEANS:], base[-NMEANS:])

            # Returning to the original reading restores the original
            # state exactly; no residue of the visited selection may
            # survive.
            ci.init_photoz_conventions(interpolation_type=0, zmid_convention=0)
            np.testing.assert_array_equal(_state(library), base)
            print("  PASS left edges -> sample points -> left edges: "
                  "curves and mean redshifts change, then return bit for bit",
                  flush=True)
        finally:
            ci.initial_setup()

    @pytest.mark.parametrize("zmid", (0, 1))
    def test_density_at_sample_nodes(zmid, tmp_path):
        """Both readers retain a linear density at each interior input node."""
        library = _compiled_readers(ci)
        z = .05017 + np.arange(257, dtype=float) * .0041
        heights = np.column_stack((1. + 3.*z, 2. - z))
        dz = (z[-1] - z[0]) / (len(z) - 1)
        filename = tmp_path / "linear_density.nz"
        np.savetxt(filename, np.column_stack((z, heights)))

        # The two-stage spline represents a line exactly. Its endpoint
        # padding is outside this check, so query interior sample nodes only.
        query = z[1:-1]
        if zmid == 0:
            # A Z_LOW input is tabulated at the left edge of each cell.
            query = query + .5*dz
        expected = heights[1:-1] / (heights.sum(axis=0) * dz)
        try:
            ci.initial_setup()
            ci.init_accuracy_boost(accuracy_boost=1, integration_accuracy=0)
            ci.init_photoz_histogram_akima(enabled=0, preparation_factor=3)
            ci.init_photoz_conventions(interpolation_type=0, zmid_convention=zmid)
            _load_sample(ci, filename)
            for reader in (library.nz_source_photoz, library.nz_lens_photoz):
                for tomo in range(2):
                    actual = np.array([reader(value, tomo) for value in query])
                    np.testing.assert_allclose(actual, expected[:, tomo], rtol=2e-12, atol=0)
        finally:
            ci.initial_setup()

    @pytest.mark.parametrize("first,second", (
        ((0, 3), (1, 3)),   # midpoint curve <-> Akima reconstruction
        ((1, 3), (1, 7)),   # Akima preparation factor
        ((1, 7), (0, 3)),   # Akima back to the midpoint curve
    ))
    def test_reconstruction_round_trip(first, second, tmp_path):
        """Reconstruction and factor switches take effect and restore bitwise."""
        library = _compiled_readers(ci)
        filename = _write_histogram(tmp_path, irregular=True)
        try:
            ci.initial_setup()
            ci.init_accuracy_boost(accuracy_boost=1, integration_accuracy=0)
            ci.init_photoz_conventions(interpolation_type=0, zmid_convention=0)
            ci.init_photoz_histogram_akima(enabled=first[0],
                                           preparation_factor=first[1])
            _load_sample(ci, filename)
            base = _state(library)

            ci.init_photoz_histogram_akima(enabled=second[0],
                                           preparation_factor=second[1])
            switched = _state(library)
            assert np.all(np.isfinite(switched))
            assert not np.array_equal(switched, base)

            ci.init_photoz_histogram_akima(enabled=first[0],
                                           preparation_factor=first[1])
            np.testing.assert_array_equal(_state(library), base)
            print(f"  PASS reconstruction (Akima enabled, preparation factor) "
                  f"{first} -> {second} -> {first}: "
                  "changed n(z) state and exact restoration", flush=True)
        finally:
            ci.initial_setup()

    def test_interpolant_round_trip(tmp_path):
        """The midpoint curve's stage-1 interpolant switch restores bitwise."""
        library = _compiled_readers(ci)
        filename = _write_histogram(tmp_path, irregular=True)
        try:
            ci.initial_setup()
            ci.init_accuracy_boost(accuracy_boost=1, integration_accuracy=0)
            ci.init_photoz_histogram_akima(enabled=0, preparation_factor=3)
            ci.init_photoz_conventions(interpolation_type=0, zmid_convention=0)
            _load_sample(ci, filename)
            base = _state(library)

            # cspline (0) to linear (1) changes the midpoint curve.
            ci.init_photoz_conventions(interpolation_type=1, zmid_convention=0)
            switched = _state(library)
            assert np.all(np.isfinite(switched))
            assert not np.array_equal(switched, base)

            ci.init_photoz_conventions(interpolation_type=0, zmid_convention=0)
            np.testing.assert_array_equal(_state(library), base)
            print("  PASS cubic spline -> linear -> cubic spline: "
                  "changed n(z) state and exact restoration", flush=True)
        finally:
            ci.initial_setup()

    @pytest.mark.parametrize("zmid", (0, 1))
    def test_ss_terminal_endpoint(zmid, tmp_path):
        """A terminal bin sets the shifted last-center endpoint for either z column."""
        endpoint, full_endpoint = _ss_endpoint_reader(ci)
        filename = _write_ss_endpoint_histogram(tmp_path, terminal_bins=(0,))
        z_last = np.loadtxt(filename)[-1, 0]
        # Z_LOW stores left cell edges; its density samples sit half a
        # 0.01-wide cell above the input z value.
        last_center = z_last + (.005 if 0 == zmid else 0.)
        shifts = (
            (.07, .30),   # earlier-completed bin has the larger positive shift
            (-.06, .30),  # the terminal bin controls even with a negative shift
            (-.06, -.12),  # all source shifts are negative
        )
        try:
            ci.initial_setup()
            ci.init_accuracy_boost(accuracy_boost=1, integration_accuracy=0)
            ci.init_photoz_histogram_akima(enabled=0, preparation_factor=3)
            ci.init_photoz_conventions(interpolation_type=0, zmid_convention=zmid)
            _load_sample(ci, filename)
            base = None
            for terminal_shift, earlier_shift in shifts:
                ci.set_nuisance_shear_photoz(bias=[terminal_shift, earlier_shift])
                actual = endpoint()
                expected = last_center + terminal_shift
                np.testing.assert_allclose(actual, expected, rtol=0, atol=5e-13)
                assert actual < full_endpoint()
                if base is None:
                    base = actual
                else:
                    ci.set_nuisance_shear_photoz(bias=list(shifts[0]))
                    assert endpoint() == base

            ci.init_photoz_conventions(interpolation_type=0,
                                       zmid_convention=1 - zmid)
            assert endpoint() != base
            ci.init_photoz_conventions(interpolation_type=0,
                                       zmid_convention=zmid)
            assert endpoint() == base
        finally:
            ci.initial_setup()

    @pytest.mark.parametrize("case", ("late_support", "akima", "no_terminal"))
    def test_ss_endpoint_fallback(case, tmp_path):
        """Keep the full range when a terminal shortcut could lose source support."""
        endpoint, full_endpoint = _ss_endpoint_reader(ci)
        terminal_bins = () if "no_terminal" == case else (0,)
        late_second = "late_support" == case
        filename = _write_ss_endpoint_histogram(
            tmp_path, terminal_bins=terminal_bins, late_second=late_second)
        try:
            ci.initial_setup()
            ci.init_accuracy_boost(accuracy_boost=1, integration_accuracy=0)
            ci.init_photoz_conventions(interpolation_type=0, zmid_convention=1)
            mode = 1 if "akima" == case else 0
            ci.init_photoz_histogram_akima(enabled=mode, preparation_factor=3)
            _load_sample(ci, filename)
            ci.set_nuisance_shear_photoz(bias=[0., .4])
            if "late_support" == case:
                library = _compiled_readers(ci)
                # Bin 1 has substantial density near its shifted last
                # nonzero sample, beyond the terminal edge of bin 0.
                assert library.nz_source_photoz(1.99, 1) > 0.
            assert endpoint() == full_endpoint()
            ci.set_nuisance_shear_photoz(bias=[0., 0.])
            if late_second:
                # Without the shift the last center covers both bins again.
                np.testing.assert_allclose(endpoint(), 1.65, rtol=0, atol=5e-13)
            else:
                assert endpoint() == full_endpoint()
            ci.set_nuisance_shear_photoz(bias=[0., .4])
            assert endpoint() == full_endpoint()
        finally:
            ci.initial_setup()

    def test_ss_multiple_terminal_bins(tmp_path):
        """The shear endpoint retains the support of every terminal bin."""
        endpoint, _ = _ss_endpoint_reader(ci)
        filename = _write_ss_endpoint_histogram(tmp_path, terminal_bins=(0, 1))
        try:
            ci.initial_setup()
            ci.init_accuracy_boost(accuracy_boost=1, integration_accuracy=0)
            ci.init_photoz_conventions(interpolation_type=0, zmid_convention=1)
            ci.init_photoz_histogram_akima(enabled=0, preparation_factor=3)
            _load_sample(ci, filename)
            ci.set_nuisance_shear_photoz(bias=[.02, .25])
            np.testing.assert_allclose(endpoint(), 1.65 + .25, rtol=0, atol=5e-13)
        finally:
            ci.initial_setup()

    @pytest.mark.parametrize("preparation_factor", (
        3,
        5,
        7,
    ))
    @pytest.mark.parametrize("irregular", (False, True))
    def test_histogram_reader_refinement(
        irregular,  # True uses irregularly spaced redshift bin centers
        preparation_factor,  # refinement factor for the redshift histogram reconstruction
        tmp_path,  # temporary directory supplied by pytest
    ):
        """Lookup refinement and thread count preserve the same reconstructed curve.

        Each trial loads the same two-bin histogram as source and lens sample
        and reads both curves at 2001 redshifts with the production C
        readers. accuracy_boost 2, 3 and 4 may refine the lookup, never the
        reconstruction, so their curves must equal the boost-1 curve up to
        rounding (2e-13). The parallel trial must equal the one-thread trial
        bit for bit: the reconstruction must not depend on how OpenMP splits
        the work.

        Arguments:
          irregular          = True uses the irregular redshift nodes below,
                               False nine nodes 0.1 apart.
          preparation_factor = constant cells per input cell of the Akima
                               reconstruction (3, 5 or 7).
          tmp_path           = a new empty folder for the histogram file
                               (pytest fixture).

        Side effects:
          changes the OpenMP thread count and the redshift tables of the
          compiled library; the finally block restores the thread count and
          calls initial_setup.
        """
        # ctypes.CDLL opens the compiled interface (the .so file that Python
        # imported as ci) a second time. The dynamic loader returns the copy
        # already in memory, so the C functions reached through library work
        # on the same global tables that ci fills.
        library = ctypes.CDLL(str(Path(ci.__file__).resolve()))
        # omp_set_num_threads and omp_get_max_threads belong to the OpenMP
        # runtime the library links to. argtypes and restype tell ctypes the
        # C types of the arguments and of the return value.
        library.omp_set_num_threads.argtypes = [ctypes.c_int]
        library.omp_get_max_threads.restype = ctypes.c_int
        previous_threads = library.omp_get_max_threads()
        parallel_threads = int(os.environ.get("OMP_NUM_THREADS", "8"))
        # the z column of the histogram file: nine nodes 0.1 apart
        z = np.arange(9, dtype=float) * .1 + .05
        if irregular:
            z = np.array([
                .05,
                .11,
                .18,
                .24,
                .39,
                .42,
                .61,
                .76,
                .85,
            ])
        heights = np.array([
            0.,
            .2,
            .7,
            1.,
            .4,
            .6,
            .1,
            0.,
            0.,
        ])
        # The file layout of a histogram: column 0 holds z, then one column
        # per tomographic bin. Bin 1 is bin 0 reversed (heights[::-1]), so
        # the two bins differ.
        table = np.column_stack((
            z,
            heights,
            heights[::-1],
        ))
        filename = tmp_path / "histogram.nz"
        np.savetxt(fname=filename, X=table)
        # query redshifts from below the first node to beyond the last one,
        # so the reader is also checked at the edges of the table
        query = np.linspace(
            start=.025,
            stop=1.0,
            num=2001,
        )
        results = {}
        try:
            # (accuracy_boost, OpenMP threads): four lookup refinements on one
            # thread, then boost 1 on parallel_threads threads. Each trial
            # starts from a fresh setup and loads the histogram again.
            for boost, threads in (
                (1, 1),
                (2, 1),
                (3, 1),
                (4, 1),
                (1, parallel_threads),
            ):
                ci.initial_setup()
                library.omp_set_num_threads(threads)
                ci.init_accuracy_boost(accuracy_boost=boost, integration_accuracy=0)
                ci.init_photoz_histogram_akima(
                    enabled=1,
                    preparation_factor=preparation_factor,
                )
                ci.init_redshift_distributions_from_files(
                    lens_multihisto_file=str(filename),
                    lens_ntomo=2,
                    source_multihisto_file=str(filename),
                    source_ntomo=2,
                )
                values = []
                for sample in ("source", "lens"):
                    # the C reader nz_source_photoz or nz_lens_photoz, found by
                    # name in the library; its C signature is
                    # double f(double z, int bin)
                    reader = getattr(library, "nz_" + sample + "_photoz")
                    reader.argtypes = [ctypes.c_double, ctypes.c_int]
                    reader.restype = ctypes.c_double
                    for tomo in range(2):
                        # np.fromiter fills a float array from a generator: the
                        # expression in parentheses calls the C reader once per
                        # query redshift; count lets numpy allocate it at once
                        values.append(
                            np.fromiter(
                                (reader(float(x), tomo) for x in query),
                                dtype=float,
                                count=query.size,
                            ),
                        )
                # shape (4, 2001): source bins 0 and 1, then lens bins 0 and 1
                results[boost, threads] = np.asarray(values)
            for boost in (
                2,
                3,
                4,
            ):
                np.testing.assert_allclose(
                    actual=results[boost, 1],
                    desired=results[1, 1],
                    rtol=2.e-13,
                    atol=2.e-13,
                )
            np.testing.assert_array_equal(results[1, parallel_threads], results[1, 1])
            print(f"  PASS {'irregular' if irregular else 'uniform'} histogram: "
                  f"preparation factor {preparation_factor}, lookup refinements agree "
                  f"at rtol=atol=2e-13; requested thread limits 1 and "
                  f"{parallel_threads} give exactly equal results",
                  flush=True)
        finally:
            # the next test starts with the thread count and the default state
            # it had before this one
            library.omp_set_num_threads(previous_threads)
            ci.initial_setup()

    return {
        "zmid_convention": test_zmid_convention_round_trip,
        "histogram_refinement": test_histogram_reader_refinement,
        "sample_nodes": test_density_at_sample_nodes,
        "reconstruction": test_reconstruction_round_trip,
        "interpolant": test_interpolant_round_trip,
        "ss_terminal_endpoint": test_ss_terminal_endpoint,
        "ss_endpoint_fallback": test_ss_endpoint_fallback,
        "ss_multiple_terminal_bins": test_ss_multiple_terminal_bins,
    }
