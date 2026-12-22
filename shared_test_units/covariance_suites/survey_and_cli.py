"""Check a survey covariance from selected inputs through saved matrices.

How to read this module
-----------------------

Read ``make_command_line_tests`` for YAML validation before any model starts.
``build_gaussian_limber`` checks radial integration; ``build_notebook_tools``
checks the interactive interface against independent arithmetic. ``build_survey``
checks matrix layout and assembly, ``create_inputs`` supplies a small
two-lens/two-source survey, and ``build_wrappers`` checks the public matrix
functions. Each factory returns tests for a project module to expose to
pytest, using that project's compiled interface.

Glossary: a covariance is a matrix of correlated observable errors. Limber
replaces a full radial Bessel projection with a local approximation. A mask
selects retained observable rows. YAML names the model and accuracy controls;
the reader must reject misspellings before a long run starts. ``tmp_path``
is a private output folder supplied by pytest. A named setup supplies its
data when a test declares it as an argument.

With Cocoa's Python environment active, from Cocoa run a focused example::

  python -m pytest -q \
    projects/lsst_y1/tests/covariance/test_command_line.py \
    -k separate_covariance_integration_levels
"""

import ctypes
import json
from pathlib import Path
import tempfile
import unittest

import pytest
import numpy as np
from cosmolike_notebook_utils import covariance as cov
from cosmolike_notebook_utils.covariance.forecast_cluster import compute_forecast
from cosmolike_notebook_utils.covariance.kernels import (
    non_gaussian_multipoles, realspace_block, refine_power_tables,
)
from cosmolike_notebook_utils.covariance.survey import (
    compress_operators,
    observable_rows,
    project_connected,
)
from cosmolike_notebook_utils.covariance.likelihood import (
    read_likelihood_covariance,
    select_likelihood_entries,
)
from scipy.interpolate import CubicSpline

from ..worker_process import (
    assert_clean_array_shutdown,
    omp_max_threads,
    required_omp_threads,
)
from .. import assert_aborts
from . import preserve_omp_threads, reference


# Reusable production command-line checks for project covariance drivers.
#
# The caller supplies its YAML reader, survey adapter, compiled interface, and
# survey-specific Gaussian layout expectations. Project modules bind the returned
# functions under their original pytest names.


def make_command_line_tests(
    input_info,  # reader of the example YAML
    write_input,  # write the test input in a temporary directory
    load_run_configuration,  # resolve all covariance options
    survey,  # survey adapter
    interface,  # compiled interface
    expected_nonlimber_nchi,  # expected radial grid length
    gaussian_choice,  # Gaussian covariance model
    check_gaussian,  # check the selected model settings
    expected_space,  # real or Fourier space
    expected_nonlimber_lmax,  # last corrected multipole
    joint=False,  # use the joint cluster reader
):
    """Build six command-line checks for one survey adapter.

    Returns:
      tuple, in positional order:
        1. test_fixed_cosmology_and_independent_boosts
        2. test_separate_covariance_integration_levels
        3. test_evaluate_override_is_explicit
        4. test_unsupported_physics_or_misspelled_options_fail
        5. test_gaussian_choices_and_environment_threads
        6. test_production_array_ownership_and_layout
    """
    def read_configuration(filename, survey):
        """Apply the selected-cluster reader mode when the project needs it."""
        return load_run_configuration(filename=filename, survey=survey, joint=joint)

    def test_fixed_cosmology_and_independent_boosts(tmp_path):
        """Theory, numerical refinements and the requested point retain their meaning."""
        info = input_info()
        info["params"]["H0"] = {"value": 68.0, "latex": "H_0"}
        info["params"]["w0pwa"] = {"value": "lambda w: w+0.2"}
        info["theory"]["camb"]["extra_args"]["AccuracyBoost"] = 1.5
        info["covariance"]["accuracy_boost"] = 2
        info["covariance"]["window_accuracyboost"] = 3
        info["covariance"]["integration_accuracy"] = 1
        settings, run = read_configuration(
            filename=write_input(tmp_path=tmp_path, info=info),
            survey=survey,
        )
        assert 68.0 == settings["cosmology"]["H0"]
        assert -0.8 == settings["cosmology"]["w0pwa"]
        assert 1.5 == settings["cosmology"]["CAMBAccuracyBoost"]
        # covariance_accuracy's rules: nwindow = 16384 x window boost (3) x
        # global boost (2) + 1 samples; integration_accuracy 1 selects the
        # 128-node quadrature rule
        assert settings["nwindow"] == 16384*3*2+1
        assert 128 == settings["radial_nquad"]
        assert expected_space == run["space"]
        assert run["threads"] == required_omp_threads()

    def test_separate_covariance_integration_levels(tmp_path):
        """The production YAML reader keeps both overrides separate from binning."""
        # Distinct integration controls must survive YAML parsing independently.
        info = input_info()
        info["covariance"].update(
            integration_accuracy=0,
            integration_accuracy_limber=3,
            integration_accuracy_halo=1,
        )
        settings, _ = read_configuration(
            filename=write_input(tmp_path=tmp_path, info=info),
            survey=survey,
        )
        assert 512 == settings["limber_nquad"]
        assert 128 == settings["halo_mass_nquad"] == settings["radial_nquad"]
        assert 128 == settings["tree_nquad"]
        assert 21 == settings["tree_npanel"]
        assert 96 == settings["angle_nquad"]
        assert expected_nonlimber_nchi == settings["nonlimber_nchi"]

    def test_evaluate_override_is_explicit(tmp_path):
        """A prior parameter takes its specified override, never a random ref draw."""
        info = input_info()
        info["params"]["H0"] = {"prior": {"min": 55, "max": 91}, "ref": 70}
        filename = write_input(tmp_path=tmp_path, info=info)
        with pytest.raises(ValueError, match="override must supply"):
            read_configuration(filename=filename, survey=survey)
        info["sampler"]["evaluate"]["override"] = {"H0": 67.0}
        settings, run = read_configuration(
            filename=write_input(tmp_path=tmp_path, info=info),
            survey=survey,
        )
        assert 67.0 == settings["cosmology"]["H0"]

    def test_unsupported_physics_or_misspelled_options_fail(tmp_path):
        """Unsupported theory and sampled cosmologies fail before numerical setup."""
        # Reject unsupported physics and misspellings before a covariance run begins.
        info = input_info()
        info["params"]["mnu"] = 0.06
        with pytest.raises(ValueError, match="requires mnu: 0"):
            read_configuration(
                filename=write_input(tmp_path=tmp_path, info=info),
                survey=survey,
            )
        info = input_info()
        info["theory"]["camb"]["extra_args"]["AccuracyBost"] = 2
        with pytest.raises(ValueError, match="unsupported CAMB options"):
            read_configuration(
                filename=write_input(tmp_path=tmp_path, info=info),
                survey=survey,
            )
        info = input_info()
        info["sampler"] = {"mcmc": {}}
        with pytest.raises(ValueError, match="sampler: evaluate"):
            read_configuration(
                filename=write_input(tmp_path=tmp_path, info=info),
                survey=survey,
            )

        # A copied YAML must still target the project of the loaded survey.
        info = input_info()
        project = Path(survey.__file__).resolve().parents[1]
        info["output"] = str(project / "chains" / ".." / "covariance" / "matrix.npz")
        filename = write_input(tmp_path=tmp_path, info=info)
        with pytest.raises(ValueError, match="chains"):
            read_configuration(filename=filename, survey=survey)
        destination = tmp_path / "explicit.npz"
        # An override is sufficient even when the YAML omits output entirely.
        del info["output"]
        _, run = load_run_configuration(
            filename=write_input(tmp_path=tmp_path, info=info),
            survey=survey,
            joint=joint,
            output_override=tmp_path / ".." / tmp_path.name / destination.name,
        )
        assert destination.resolve() == run["output"]
        assert not destination.exists()

        # A CLI mistake must stop before initialization, with argparse status 2.
        from cosmolike_notebook_utils.covariance.command_line import run_covariance

        misplaced = tmp_path / "missing" / "matrix.npz"
        with pytest.raises(SystemExit) as error:
            run_covariance(
                interface=interface,
                survey=survey,
                joint=joint,
                default_space=expected_space,
                argv=[str(filename), "--output", str(misplaced)],
            )
        assert 2 == error.value.code
        assert not misplaced.parent.exists()

    def test_gaussian_choices_and_environment_threads(tmp_path):
        """Keep Gaussian physics and shell resource choices explicit in the YAML."""
        info = input_info()
        info["covariance"]["gaussian"] = gaussian_choice.copy()
        info["covariance"]["accuracy_boost"] = 2
        info["covariance"]["nonlimber_accuracyboost"] = 2
        settings, unused = read_configuration(
            filename=write_input(tmp_path=tmp_path, info=info),
            survey=survey,
        )
        # Global and non-Limber boosts refine the radial grid independently.
        check_gaussian(settings["gaussian"])
        assert settings["nonlimber_nchi"] == 4096*2*2+1
        assert expected_nonlimber_lmax == settings["nonlimber_lmax"]
        info["covariance"]["threads"] = 8
        with pytest.raises(ValueError, match="OMP_NUM_THREADS"):
            read_configuration(
                filename=write_input(tmp_path=tmp_path, info=info),
                survey=survey,
            )

    def test_production_array_ownership_and_layout():
        """The direct boundary borrows C-order inputs and returns independent values."""
        import numpy as np
        import pytest

        left = np.arange(24, dtype=np.float64).reshape(4, 6)/10.0
        right = np.arange(18, dtype=np.float64).reshape(3, 6)/7.0
        weight = np.linspace(
            0.2,
            1.0,
            6,
        )
        saved = left.copy()
        left.flags.writeable = False
        result = interface.covariance.covariance_project(
            left=left,
            right=right,
            weight=weight,
        )
        expected = (left*weight) @ right.T
        np.testing.assert_allclose(
            result,
            expected,
            rtol=5.e-16,
        )
        np.testing.assert_array_equal(left, saved)
        interface.covariance.covariance_project(
            left=right,
            right=left,
            weight=weight,
        )
        np.testing.assert_allclose(
            result,
            expected,
            rtol=5.e-16,
        )
        assert result.flags.c_contiguous
        assert result.flags.owndata

        # No hidden layout copy in production. Notebook wrappers still accept
        # Fortran and sliced arrays; callers of this direct path must pack them.
        with pytest.raises(TypeError):
            interface.covariance.covariance_project(
                left=np.asfortranarray(left),
                right=right,
                weight=weight,
            )

    return (
        test_fixed_cosmology_and_independent_boosts,
        test_separate_covariance_integration_levels,
        test_evaluate_override_is_explicit,
        test_unsupported_physics_or_misspelled_options_fail,
        test_gaussian_choices_and_environment_threads,
        test_production_array_ownership_and_layout,
    )


# Check Gaussian Limber spectra and independent integration controls.
#
# The Limber approximation turns radial projections into one-dimensional
# integrals at each angular multipole. Gaussian covariance uses those spectra;
# halo covariance uses separate mass and radial integrals. This module checks
# that increasing one quadrature level changes only its intended calculation,
# then compares compiled spectra with the independent data-vector integrator.
# Project test modules call ``build_gaussian_limber`` to bind the checks to
# their survey inputs and compiled interface.


def _settings(**levels):
    """Build a small fixed survey whose integration levels can be varied.

    The same mask, multipole bands and two-bin geometry are reused in each
    comparison so a changed covariance component comes from its quadrature.

    Arguments:
      levels = keyword overrides for the Limber or halo integration level.

    Returns:
      dictionary of forecast inputs and resolved quadrature settings.
    """
    settings = cov.covariance_accuracy(
        ell_max=24,
        mask_ell_max=32,
        ng_ell_intervals=8,
        integration_accuracy=0,
        **levels,
    )
    settings.update({
        "mnu": 0.0,
        "a_edges": np.array([0.3, 0.65, 1.0-1.e-6]),
        "nwindow": 257,
        "lnm_edges": np.linspace(np.log(1.e6), np.log(1.e17), 5),
        "response_step": 0.005,
        "area_sr": 1.0,
        "mask_cl": cov.cap_mask(area_sr=1.0, ell_max=32),
        "band_first": np.array([2, 9], dtype=np.int32),
        "band_last": np.array([8, 24], dtype=np.int32),
        "gaussian": {"nonlimber": True, "ia": "none", "rsd": False},
    })
    # Vary the mask power above the dipole while keeping the area
    # (monopole) fixed. The factor 0.7 defines a synthetic test mask.
    settings["mask_cl"][2:] *= 0.7
    return settings


def build_gaussian_limber(
    ci,  # compiled survey interface
    setup,  # project input helpers
):
    """Bind the gaussian limber checks to one survey.

    Arguments:
      ci = compiled survey interface.
      setup = two-bin test input helpers bound to this project.

    Returns:
      tuple, in positional order:
        1. test_resolved_levels_are_independent
        2. test_cluster_rejects_unresolved_levels_before_using_interface
        3. native_threads: test setup that restores the entering OpenMP setting.
        4. test_gaussian_and_halo_changes_stay_in_their_components
        5. test_limber_spectra_against_data_vector
    """
    def test_resolved_levels_are_independent():
        """Check that Limber and halo overrides resolve to separate rules."""

        # The base level should not invent per-family refinements.
        baseline = cov.covariance_accuracy(integration_accuracy=1)
        assert "limber_nquad" not in baseline
        assert "integration_accuracy_limber" not in baseline["accuracy_parameters"]
        assert "integration_accuracy_halo" not in baseline["accuracy_parameters"]

        # Raising only the Limber level must leave halo and angular rules at baseline.
        limber = cov.covariance_accuracy(
            integration_accuracy=1,
            integration_accuracy_limber=3,
        )
        assert 512 == limber["limber_nquad"]
        assert 128 == limber["radial_nquad"]
        assert 128 == limber["angle_nquad"]
        assert 128 == limber["halo_mass_nquad"]
        assert 512 != limber["radial_nquad"]
        assert 3 == limber["accuracy_parameters"]["integration_accuracy_limber"]

        # Raising only the halo level must leave the Limber rule at baseline.
        halo = cov.covariance_accuracy(
            integration_accuracy=1,
            integration_accuracy_halo=2,
        )
        assert 128 == halo["limber_nquad"]
        assert 128 == halo["angle_nquad"]
        assert 256 == halo["radial_nquad"]
        assert 256 == halo["halo_mass_nquad"]
        assert 256 == halo["tree_nquad"]
        assert 22 == halo["tree_npanel"]
        assert 2 == halo["accuracy_parameters"]["integration_accuracy_halo"]

        # Combined settings retain both independent controls in the receipt.
        both = cov.covariance_accuracy(
            integration_accuracy=0,
            integration_accuracy_limber=1,
            integration_accuracy_halo=2,
        )
        assert 128 == both["limber_nquad"]
        assert 256 == both["radial_nquad"]
        assert 96 == both["angle_nquad"]
        for key in ("integration_accuracy_limber", "integration_accuracy_halo"):
            for value in (-1, 8, 1.0, True, None):
                with pytest.raises(ValueError, match=key):
                    cov.covariance_accuracy(**{key: value})


    def test_cluster_rejects_unresolved_levels_before_using_interface():
        """Reject integration labels that bypass the settings resolver."""
        for key in ("integration_accuracy_limber", "integration_accuracy_halo"):
            settings = {key: 0}
            with pytest.raises(ValueError, match=key):
                compute_forecast(interface=None, settings=settings)


    @pytest.fixture
    def native_threads():
        """Restore the caller's OpenMP team after the one- and two-thread checks."""

        runtime = ctypes.CDLL(ci.__file__)
        original = omp_max_threads(runtime)
        try:
            yield ci
        finally:
            ci.set_omp_threads(original)


    def test_gaussian_and_halo_changes_stay_in_their_components(tmp_path, native_threads):
        """Refine each sector alone and together, including the non-Limber splice."""

        ci = native_threads
        setup.create_inputs(directory=tmp_path)
        setup.initialize(ci=ci, directory=tmp_path)
        ci.set_omp_threads(2)
        ci.set_nuisance_bias(
            B1=[1.4, 1.8],
            B2=[0.0, 0.0],
            B_MAG=[0.0, 0.0],
            B3nl=[0.0, 0.0],
            BK=[0.0, 0.0],
        )
        rows = np.array([[0, 2, 2], [2, 0, 2], [3, 0, 0]], dtype=np.int32)
        noise = cov.noise_powers(
            lens_density=[3.0, 4.0],
            source_density=[5.0, 6.0],
            sigma_component=[0.26, 0.29],
        )
        baseline = cov.fourier_covariance(
            interface=ci,
            settings=_settings(),
            rows=rows,
            noise=noise,
        )
        limber = cov.fourier_covariance(
            interface=ci,
            settings=_settings(integration_accuracy_limber=1),
            rows=rows,
            noise=noise,
        )
        halo = cov.fourier_covariance(
            interface=ci,
            settings=_settings(integration_accuracy_halo=1),
            rows=rows,
            noise=noise,
        )
        combined = cov.fourier_covariance(
            interface=ci,
            settings=_settings(
                integration_accuracy_limber=1,
                integration_accuracy_halo=1,
            ),
            rows=rows,
            noise=noise,
        )
        for key in ("ssc", "cng", "ssc_normalization_signal", "geometry"):
            np.testing.assert_array_equal(limber[key], baseline[key])
        for key in ("gaussian", "signal"):
            np.testing.assert_array_equal(halo[key], baseline[key])
            np.testing.assert_array_equal(combined[key], limber[key])
        for key in ("ssc", "cng", "ssc_normalization_signal", "geometry"):
            np.testing.assert_array_equal(combined[key], halo[key])
        for result in (baseline, limber, halo, combined):
            np.linalg.cholesky(result["total"])
        assert np.any(limber["signal"] != baseline["signal"])
        assert np.any(halo["ssc"] != baseline["ssc"])
        assert np.any(halo["cng"] != baseline["cng"])

        # Exercise the survey's halo ladder at the fixed Postprocessing Limber order.
        for level in (0, 1, 2):
            trial = cov.fourier_covariance(
                interface=ci,
                settings=_settings(
                    integration_accuracy_limber=3,
                    integration_accuracy_halo=level,
                ),
                rows=rows,
                noise=noise,
            )
            np.linalg.cholesky(trial["total"])
            if level == 0:
                gaussian = trial["gaussian"].copy()
            np.testing.assert_array_equal(trial["gaussian"], gaussian)
            for key in ("ssc", "cng"):
                if level == 0:
                    np.testing.assert_array_equal(trial[key], baseline[key])
                elif level == 1:
                    np.testing.assert_array_equal(trial[key], halo[key])
                else:
                    assert np.any(trial[key] != halo[key])

        ci.set_omp_threads(1)
        single_thread = cov.fourier_covariance(
            interface=ci,
            settings=_settings(integration_accuracy_limber=1),
            rows=rows,
            noise=noise,
        )
        for key in ("gaussian", "ssc", "cng", "signal"):
            np.testing.assert_array_equal(single_thread[key], limber[key])

        # The first band contains only low multipoles, including the matched
        # exact-minus-Limber correction for every field pair.
        settings = _settings(integration_accuracy_limber=1)
        low = ci.covariance_spectra(
            ell=np.arange(2., 9.),
            a_edges=np.ascontiguousarray(settings["a_edges"]),
            nquad=settings["limber_nquad"],
            nwindow=settings["nwindow"],
            include_ia=False,
            include_rsd=False,
            linear=False,
            nonlimber_lmax=8,
            nonlimber_nchi=settings["nonlimber_nchi"],
        )
        multipoles = np.arange(2., 9.)
        weights = 2*multipoles+1
        weights /= np.sum(weights)
        expected = np.sum(low["spectra"][:, 0, 0]*weights)
        np.testing.assert_allclose(limber["signal"][2, 0], expected, rtol=2.e-13)


    def compare_linear_bias(tmp_path):
        """Compare gg, gs and ss with alignment and magnification off."""
        # Only galaxy clustering includes redshift-space distortions (RSD).
        survey = setup.initialize(ci=ci, directory=tmp_path)
        edges = setup.panel_edges(configuration=survey)
        ci.init_accuracy_boost(accuracy_boost=2, integration_accuracy=2)
        zero = [0.0, 0.0]
        ci.set_nuisance_ia(A1=zero, A2=zero, B_TA=zero)
        ci.set_nuisance_bias(
            B1=[1.4, 1.8],
            B2=zero,
            B_MAG=zero,
            B3nl=zero,
            BK=zero,
        )
        ell = np.array([10., 50., 200., 1000., 5000.])
        snapshots = {}
        for rsd in (False, True):
            snapshot = ci.covariance_spectra(
                ell=ell,
                a_edges=edges,
                nquad=256,
                nwindow=16385,
                include_ia=False,
                include_rsd=rsd,
                linear=False,
            )
            snapshots[rsd] = snapshot["spectra"]
        library = ctypes.CDLL(ci.__file__)
        # Covariance fields 0,1 are lenses and 2,3 are sources. Native source
        # indices start at zero. The last shear argument selects the E mode.
        cases = (
            ("gg", True, (0, 0), 0, 0),
            ("gs", False, (0, 1), 0, 3),
            ("ss", False, (0, 1, 1), 2, 3),
        )
        for probe, rsd, bins, first, second in cases:
            spectrum = getattr(library, f"C_{probe}_tomo_limber_nointerp")
            spectrum.argtypes = [ctypes.c_double] + [ctypes.c_int] * len(bins)
            spectrum.restype = ctypes.c_double
            reference = np.array([spectrum(value, *bins) for value in ell])
            signal = snapshots[rsd]
            # A signed cross-spectrum can vanish. Use the same per-pair
            # scale and projection tolerance as the independent TATT check.
            scale = np.max(np.abs(reference))
            assert 0 < scale
            error = np.max(np.abs(signal[:, first, second] - reference)) / scale
            assert error < 5.e-4, (probe, error)

    def compare_source_edges(directory, shift):
        """Compare all shear and galaxy-shear pairs with IA and magnification."""
        # Reload the nonzero alignment and magnification amplitudes. The
        # magnification term sees foreground matter below the first source.
        config = setup.initialize(ci=ci, directory=directory)
        ci.set_nuisance_shear_photoz(bias=[shift, shift])
        ci.init_accuracy_boost(accuracy_boost=2, integration_accuracy=2)

        # Put a panel boundary at each shifted kink in the reference integral.
        survey = config["survey"]
        survey["source_support_z"] = [
            [lo + shift, hi + shift] for lo, hi in survey["source_support_z"]
        ]
        # Stay inside the cached shear table, which starts near ell = 20.
        ell = np.array([30., 100., 1000., 5000.])
        spectra = ci.covariance_spectra(
            ell=ell,
            a_edges=setup.panel_edges(configuration=config),
            nquad=256,
            nwindow=16385,
            include_ia=True,
            include_rsd=False,
            linear=False,
        )["spectra"]
        ee, _ = ci.C_ss_tomo_limber(l=ell)
        gs = ci.C_gs_tomo_limber(l=ell)

        # Real-space xi uses an interpolated table. The two Python calls
        # above integrate directly, so test the table at the same multipoles.
        cached = ctypes.CDLL(ci.__file__).C_ss_tomo_limber
        cached.argtypes = [ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        cached.restype = ctypes.c_double
        # Three times the largest relative error on the two fixed grids
        # (4.905e-4), rounded up to one significant digit.
        limit = 2.e-3
        for i in range(2):
            for j in range(2):
                # Lenses precede the sources in the covariance field order.
                pairs = [("gs", gs[:, i, j], spectra[:, i, 2+j])]
                if i <= j:
                    reference = spectra[:, 2+i, 2+j]
                    table = np.array([cached(float(l), i, j, 1) for l in ell])
                    pairs.append(("ss", ee[:, i, j], reference))
                    pairs.append(("cached ss", table, reference))
                for probe, values, expected in pairs:
                    assert np.all(expected > 0.), (probe, i, j, shift)
                    error = np.abs(values / expected - 1.)
                    assert np.max(error) < limit, (probe, i, j, shift, ell, error)


    def test_limber_spectra_against_data_vector(tmp_path, native_threads):
        """Check the projection both below and above the tabulated source rows."""
        try:
            setup.create_inputs(directory=tmp_path)
            compare_linear_bias(tmp_path)
            compare_source_edges(directory=tmp_path, shift=0.)

            # A late first row must not remove foreground lenses. The positive
            # shift also moves galaxies beyond the last row at z = 2.
            shifted = tmp_path / "shifted"
            shifted.mkdir()
            for name in ("configuration.json", "lens.nz", "camb.npz"):
                (shifted / name).write_bytes((tmp_path / name).read_bytes())
            source = np.loadtxt(tmp_path / "source.nz")
            z = source[:, 0]
            cropped = source[(z >= 0.35 - 1.e-12) & (z <= 2. + 1.e-12)]
            assert 1651 == len(cropped)
            np.savetxt(shifted / "source.nz", cropped, fmt="%.17e")
            compare_source_edges(directory=shifted, shift=0.3)
        finally:
            native_threads.initial_setup()

    return (
        test_resolved_levels_are_independent,
        test_cluster_rejects_unresolved_levels_before_using_interface,
        native_threads,
        test_gaussian_and_halo_changes_stay_in_their_components,
        test_limber_spectra_against_data_vector,
    )


# Test the portable notebook boundary and shared plotting conventions.
#
# The notebook boundary is the set of functions EXAMPLE_EVALUATE_COVARIANCE
# calls: the Python helpers of cosmolike_notebook_utils.covariance (cov
# below: accuracy settings, mass panels, Gaussian blocks, tables), the
# covariance_* bindings of the compiled module (ci), and the plots of
# cosmolike_notebook_utils.plot_covariances. Numeric references use direct
# NumPy sums, analytic polynomials and explicit Wick contractions. Figures
# are drawn with a noninteractive canvas (matplotlib's "Agg" backend,
# chosen before pyplot is imported) so their artists and masked ratios can
# be inspected without opening a window.


def build_notebook_tools(ci):
    """Bind the notebook tools checks to one survey.

    Arguments:
      ci = compiled survey interface.

    Returns:
      tuple, in positional order:
        1. NotebookCovariance
        2. test_forecast_archive_preserves_arrays_and_resolved_settings
    """
    from ..plot_style import use_agg

    # Only notebook checks need a plotting backend.
    use_agg()
    from matplotlib import pyplot as plt
    from cosmolike_notebook_utils import plot_covariances as plots

    class NotebookCovariance(unittest.TestCase):
        """Check owned-array bindings and the physical meaning of plotted values."""

        def tearDown(self):
            """Release figures so independent test runs do not accumulate canvases."""
            plt.close("all")

        def test_low_mass_extension_preserves_upper_panels(self):
            """Adding small halos must not move the established mass quadrature.

            halo_mass_edges: 22 edges in ln(M/[Msun/h]) from 10^-40; the first
            eleven panels span four decades each (the low-mass tail), and the
            last nine edges are the linear-in-ln M panels from 10^6 to 10^17.
            """
            # Extend the low-mass tail without shifting the upper halo integration panels.
            edges = cov.halo_mass_edges()
            self.assertEqual(len(edges), 22)
            self.assertEqual(edges[0], np.log(1.e-40))
            np.testing.assert_allclose(
                np.diff(edges[:12]),
                4*np.log(10),
                rtol=0,
                atol=2.e-14,
            )
            upper = np.linspace(
                start=np.log(1.e6),
                stop=np.log(1.e17),
                num=9,
            )
            np.testing.assert_array_equal(edges[13:], upper)
            self.assertTrue(np.all(0.0 < np.diff(edges)))

        def test_single_accuracy_boost(self):
            """Refinement keeps every old interpolation node, even as cutoffs grow.

            Each doubling of accuracy_boost doubles the multipole cutoffs and
            the window intervals, halves the ln(l + 1/2) step of the
            non-Gaussian multipole grid (keeping every coarser node) and the
            response step, and leaves the quadrature rules alone; only
            boosts 1, 2, 4 and 8 are accepted.
            """
            # Each accepted boost must nest the previous log-multipole grid;
            # shifting its nodes would change interpolation error in old bins.
            previous = cov.covariance_accuracy(accuracy_boost=1)
            for boost in (
                2,
                4,
                8,
            ):
                current = cov.covariance_accuracy(accuracy_boost=boost)
                for key in (
                    "ell_max",
                    "mask_ell_max",
                    "core_accuracyboost",
                ):
                    self.assertEqual(current[key], 2*previous[key])
                old_grid = previous["ng_ell"]
                new_grid = current["ng_ell"]
                np.testing.assert_array_equal(old_grid, new_grid[:2*len(old_grid):2])
                self.assertGreaterEqual(new_grid[-1], current["ell_max"])
                # The grid is uniform in ln(ell+1/2), so halving this step
                # doubles resolution while keeping the coarse nodes.
                old_steps = np.diff(np.log(old_grid+0.5))
                new_steps = np.diff(np.log(new_grid+0.5))
                np.testing.assert_allclose(
                    new_steps,
                    old_steps[0]/2,
                    rtol=1.e-12,
                )
                self.assertEqual(current["nwindow"]-1, 2*(previous["nwindow"]-1))
                # These quadrature rules are independent controls; changing
                # the global boost must not silently raise their cost.
                for key in (
                    "radial_nquad",
                    "angle_nquad",
                    "halo_mass_nquad",
                    "tree_nquad",
                ):
                    self.assertEqual(current[key], previous[key])
                self.assertEqual(current["tree_npanel"], previous["tree_npanel"])
                self.assertEqual(current["response_step"], previous["response_step"]/2)
                previous = current
            # Non-dyadic boosts would break that nesting and cannot be used
            # as interchangeable levels of the covariance ladder.
            for value in (
                0,
                3,
                16,
                1.5,
            ):
                with self.assertRaises(ValueError):
                    cov.covariance_accuracy(accuracy_boost=value)

        def test_global_boost_multiplies_internal_refinements(self):
            """Project factors survive global refinement, including a factor three."""

            # Choose explicit internal refinements to test multiplication by the global
            # boost.
            internal = {
                "ell_max": 75000,
                "non_gaussian_accuracyboost": 3,
                "window_accuracyboost": 3,
                "core_accuracyboost": 3,
                "integration_accuracy": 2,
            }

            # Compare identical internal controls under boosts one and two.
            base = cov.covariance_accuracy(accuracy_boost=1.0, **internal)
            refined = cov.covariance_accuracy(accuracy_boost=2.0, **internal)

            # Grid counts scale, while fixed caps and the selected integration level do
            # not.
            for name in (
                "radial_nquad",
                "angle_nquad",
                "halo_mass_nquad",
                "tree_nquad",
            ):
                self.assertEqual(base[name], 256)
                self.assertEqual(refined[name], 256)

            # Only boost-controlled limits and steps should scale with the global boost.
            for name in ("ell_max", "mask_ell_max"):
                self.assertEqual(refined[name], 2*base[name])
            self.assertEqual(refined["nwindow"]-1, 2*(base["nwindow"]-1))
            self.assertEqual(refined["response_step"], base["response_step"]/2)
            self.assertEqual(refined["core_accuracyboost"], 2*base["core_accuracyboost"])
            self.assertEqual(base["integration_accuracy"], 2)
            self.assertEqual(refined["integration_accuracy"], 2)
            self.assertEqual(refined["tree_npanel"], base["tree_npanel"])

            # The resolved accuracy receipt must still record the original internal
            # controls.
            np.testing.assert_array_equal(
                base["ng_ell"],
                refined["ng_ell"][:2*len(base["ng_ell"]):2],
            )
            self.assertEqual(base["accuracy_parameters"], refined["accuracy_parameters"])

        def test_yaml_accuracy_baseline_and_explicit_overrides(self):
            """Changing just the global control retains the file's tuned baseline."""
            # Explicit overrides must change only their named accuracy control.
            with tempfile.TemporaryDirectory() as directory:
                filename = Path(directory)/"default.yaml"
                filename.write_text(
                    "accuracy_boost: 1\nell_max: 100000\n"
                    "non_gaussian_accuracyboost: 3\nwindow_accuracyboost: 2\n"
                    "integration_accuracy: 1\n",
                )
                base = cov.load_covariance_accuracy(filename=filename)
                refined = cov.load_covariance_accuracy(filename=filename, accuracy_boost=2)
                self.assertEqual(refined["radial_nquad"], base["radial_nquad"])
                self.assertEqual(refined["angle_nquad"], base["angle_nquad"])
                restored = cov.covariance_accuracy(
                    accuracy_boost=refined["accuracy_boost"],
                    **refined["accuracy_parameters"],
                )
                np.testing.assert_array_equal(restored["ng_ell"], refined["ng_ell"])
                with self.assertRaises(TypeError):
                    cov.load_covariance_accuracy(filename=filename, radial_boost_typo=2)
                with self.assertRaises(ValueError):
                    cov.load_covariance_accuracy(filename=filename, window_accuracyboost=0)

        def test_integration_level_is_independent_of_global_boost(self):
            """Every integrated sector follows the native GSL rule ladder only."""

            # Scan every integration level under more than one global boost.
            for level, count in enumerate((
                96,
                128,
                256,
                512,
                1024,
                2048,
                4096,
                8192,
            )):

                # Nest boosts within levels so each requested level is checked
                # independently.
                for boost in (
                    1,
                    2,
                    4,
                    8,
                ):
                    settings = cov.covariance_accuracy(
                        accuracy_boost=boost,
                        integration_accuracy=level,
                    )

                    # The internal rule count should depend on level, regardless of boost.
                    for name in (
                        "radial_nquad",
                        "angle_nquad",
                        "halo_mass_nquad",
                        "tree_nquad",
                    ):
                        self.assertEqual(settings[name], count)

            # Changing the boost must not silently replace the requested integration
            # level.
            for level in (
                -1,
                8,
                0.5,
                True,
            ):
                with self.assertRaises(ValueError):
                    cov.covariance_accuracy(integration_accuracy=level)

        def test_quadrature_array_at_shutdown(self):
            """A fresh notebook can keep the entire two-row rule until exit."""
            # Retain the original allocation. A copy or an intervening
            # native call can hide the failure when Python frees the rule.
            assert_clean_array_shutdown(ci=ci, calculation="""
rule = ci.covariance_integration_rule(nquad=64)
nodes, weights = rule
np.testing.assert_equal(rule.shape, (2, 64))
np.testing.assert_allclose(nodes, -nodes[::-1], atol=1.e-14)
np.testing.assert_allclose(weights.sum(), 2., rtol=1.e-13)
np.testing.assert_allclose(weights @ (nodes**2), 2./3., rtol=1.e-13)
""")

        def test_extended_quadrature_moments(self):
            """Higher levels integrate analytic functions with positive weights.

            GSL generates the higher orders with ~1e-10 normalization error.
            Check them at 1e-9. Polynomial
            moments and exp(x) test their normalization and interval mapping
            independently of a cosmological model or an n(z) representation.
            """

            # Check high-order rule symmetry and positive weights before its moments.
            for count in (
                2048,
                4096,
                8192,
            ):
                nodes, weights = ci.covariance_integration_rule(nquad=count)
                self.assertEqual(nodes.size, count)
                self.assertTrue(np.all(0 < np.diff(nodes)))
                self.assertTrue(np.all(0 < weights))
                np.testing.assert_array_equal(nodes, -nodes[::-1])
                np.testing.assert_array_equal(weights, weights[::-1])

                # Polynomial moments test normalization independently of survey inputs.
                for degree in (
                    0,
                    1,
                    2,
                    7,
                    12,
                    31,
                    60,
                ):
                    exact = 0.0 if degree % 2 else 2.0/(degree+1)
                    self.assertLess(abs(weights @ nodes**degree-exact), 1.e-9)

                # The exponential integral also tests mapping away from the native
                # interval.
                lo = -0.7
                hi = 2.3
                mapped = (lo+hi)/2+(hi-lo)*nodes/2
                integral = (hi-lo)/2*(weights @ np.exp(mapped))
                np.testing.assert_allclose(
                    integral,
                    np.exp(hi)-np.exp(lo),
                    rtol=1.e-9,
                    atol=0,
                )

        def test_unboosted_grid_stops_at_the_requested_multipole(self):
            """An integer number of intervals can round just above that integer."""
            for cutoff, intervals in ((10000, 127), (100000, 63), (200000, 127)):
                grid = cov.covariance_accuracy(
                    ell_max=cutoff, ng_ell_intervals=intervals,
                )["ng_ell"]
                self.assertEqual(len(grid), intervals + 1)
                self.assertEqual(grid[-1], cutoff)

        def test_dense_non_gaussian_interpolation(self):
            """Check log-linear interpolation at both ends of a tightly spaced grid."""
            for boost, factor in ((8, 4), (8, 8), (4, 8)):
                samples = cov.covariance_accuracy(
                    accuracy_boost=boost,
                    non_gaussian_accuracyboost=factor,
                )["ng_ell"]
                # The global boost changes the upper endpoint independently
                # of the density multiplier used for the non-Gaussian table.
                ell = np.array([2., 101., 100000., 100000. * boost])
                kernels = np.ones((4, 1, len(ell)))
                grid = non_gaussian_multipoles(samples=samples, ell_max=ell[-1])
                weights = compress_operators(
                    operators=kernels,
                    ell=ell,
                    coarse_ell=grid,
                    source_factor=np.ones_like(ell),
                )
                # Linear interpolation is exact for a constant and for log(ell + 1/2).
                np.testing.assert_allclose(weights.sum(axis=-1), len(ell), rtol=1.e-13)
                np.testing.assert_allclose(
                    weights @ np.log(grid + 0.5),
                    np.log(ell + 0.5).sum(),
                    rtol=1.e-13,
                )

                # A displaced interior node must still fail at both entry points.
                grid[len(grid) // 2] *= 1. + 1.e-10
                with self.assertRaisesRegex(ValueError, "uniform"):
                    non_gaussian_multipoles(samples=grid, ell_max=ell[-1])
                with self.assertRaisesRegex(ValueError, "uniform"):
                    compress_operators(
                        operators=kernels,
                        ell=ell,
                        coarse_ell=grid,
                    )

        def test_non_gaussian_grid_does_not_move_band_endpoints(self):
            """A fixed measured cutoff trims the table without stretching cells."""

            # The generated grid is a fixed table; a cutoff selects a prefix without
            # moving its cell endpoints.
            for boost in (
                1,
                2,
                4,
                8,
            ):
                settings = cov.covariance_accuracy(accuracy_boost=boost)
                grid = settings["ng_ell"]

                # Check the lowest band, an interior cutoff and the configured upper end
                # at each accuracy boost.
                for cutoff in (
                    2,
                    4000,
                    settings["ell_max"],
                ):
                    retained = non_gaussian_multipoles(samples=grid, ell_max=cutoff)
                    np.testing.assert_array_equal(retained, grid[:len(retained)])
                    self.assertGreaterEqual(retained[-1], cutoff)
                    self.assertGreaterEqual(len(retained), 2)
                    if 2 < cutoff:
                        self.assertLess(retained[-2], cutoff)
                    self.assertFalse(np.shares_memory(retained, grid))

            # Reject malformed grids instead of silently interpolating across missing or
            # unordered nodes.
            for bad in (
                [2.0],
                [
                    2.,
                    3.,
                    np.nan,
                ],
                [
                    2.,
                    4.,
                    3.,
                ],
                [
                    2.,
                    4.,
                    10.,
                ],
            ):
                with self.assertRaises(ValueError):
                    non_gaussian_multipoles(samples=bad, ell_max=3)
            with self.assertRaises(ValueError):
                non_gaussian_multipoles(samples=[2., 3.], ell_max=4)

        def test_public_wick_and_rectangular_blocks(self):
            """Cross-bin spectra and mixed-noise terms match a separate contraction."""
            random = np.random.default_rng(seed=2026)
            factors = random.normal(size=(
                17,
                4,
                4,
            ))
            # einsum labels l=ell and a,b=field. A A^T is a physical PSD
            # field matrix, with nonzero cross spectra on every multipole.
            spectra = np.einsum(
                "lak,lbk->lab",
                factors,
                factors,
            )
            noise = np.array([
                0.1,
                0.3,
                0.2,
                0.4,
            ])
            left = random.normal(size=(3, 17))
            right = random.normal(size=(5, 17))
            pairs = np.array([[0, 1], [1, 3]])
            harmonic = reference.harmonic_covariance(
                signal=np.moveaxis(
                    a=spectra,
                    source=0,
                    destination=-1,
                ),
                noise=noise,
                pairs=pairs,
                ell_min=2,
                fsky=0.2,
                include_nn=True,
            )
            expected = reference.project_block(
                kernel_left=left,
                kernel_right=right,
                harmonic=harmonic[0, 1],
            )
            result = cov.gaussian_block(
                interface=ci,
                spectra=spectra,
                noise=noise,
                fields=[
                    0,
                    1,
                    1,
                    3,
                ],
                left=left,
                right=right,
                ell_min=2,
                area_sr=0.8*np.pi,
            )
            np.testing.assert_allclose(
                actual=result,
                desired=expected,
                rtol=2.e-14,
            )
            saved = result.copy()
            cov.gaussian_block(
                interface=ci,
                spectra=spectra*2,
                noise=noise,
                fields=[
                    0,
                    1,
                    1,
                    3,
                ],
                left=left,
                right=right,
                ell_min=2,
                area_sr=0.8*np.pi,
            )
            np.testing.assert_array_equal(x=result, y=saved)
            def attempt():
                """Pass a truncated right projection to the native boundary."""
                ci.covariance_project(
                    left=left,
                    right=np.ascontiguousarray(right[:, :-1]),
                    weight=np.ones(shape=17),
                )
            assert_aborts(attempt, "columns must match weight length")

        def test_public_operators_and_pair_noise(self):
            """The Python operator ordering gives analytic full-sky pair variance."""
            edges = np.array([
                0.02,
                0.04,
                0.08,
            ])
            operators = ci.covariance_realspace_operator(
                edges_rad=edges,
                ell_max=30,
                nquad=128,
            )
            area = 4*np.pi
            mask = cov.cap_mask(area_sr=area, ell_max=30)
            pair_area = ci.covariance_mask_pair_area(
                edges_rad=edges,
                mask_cl=mask,
                area_sr=area,
                scalar_kernel=np.ascontiguousarray(operators[3]),
            )
            expected_area = area*2*np.pi*(np.cos(edges[:-1])-np.cos(edges[1:]))
            np.testing.assert_allclose(
                actual=pair_area,
                desired=expected_area,
                rtol=1.e-12,
            )
            # pure shape noise of an auto xi+: variance 4 N^2/pair area (two
            # shear components and two catalog pairings)
            result = cov.realspace_block(
                interface=ci,
                spectra=np.zeros(shape=(
                    29,
                    1,
                    1,
                )),
                noise=np.array([0.3]),
                fields=[
                    0,
                    0,
                    0,
                    0,
                ],
                operators=operators,
                probe_left=0,
                probe_right=0,
                pair_area_sr2=pair_area,
                area_sr=area,
            )
            np.testing.assert_allclose(actual=result, desired=np.diag(4*0.3**2/pair_area))
            bands = ci.covariance_bandpower_operator(
                first=np.array([2, 8], dtype=np.int32),
                last=np.array([7, 30], dtype=np.int32),
                ell_min=2,
                nell=29,
            )
            np.testing.assert_allclose(actual=bands.sum(axis=1), desired=1.0)

        def test_observed_shear_and_units(self):
            """Apply one spin factor per source leg, leaving independent noise alone."""
            ell = np.array([2.0, 10.0])
            spectra = np.ones(shape=(
                2,
                2,
                2,
            ))
            converted = cov.observed_spectra(
                spectra=spectra,
                ell=ell,
                nlens=1,
            )
            spin_squared = (ell-1)*(ell+2)/(ell*(ell+1))
            np.testing.assert_allclose(actual=converted[:, 1, 1], desired=spin_squared)
            np.testing.assert_allclose(
                actual=converted[:, 0, 1],
                desired=np.sqrt(spin_squared),
            )
            np.testing.assert_array_equal(x=spectra, y=1.0)
            # white noise N_g = 1/n_g and N_s = sigma_e^2/n_s, with the
            # densities per arcmin^2 converted to per sr
            white = cov.noise_powers(
                lens_density=[3.6],
                source_density=[2.0],
                sigma_component=[0.26],
            )
            radians_per_arcmin = np.pi/(180*60)
            expected = np.array([1/3.6, 0.26**2/2])*radians_per_arcmin**2
            np.testing.assert_allclose(actual=white, desired=expected)

        def test_dense_linear_lookup_off_grid(self):
            """A cubic ln-k function isolates dense linear error from coarse error.

            DenseLogTable resamples a coarse table (21 nodes) onto ndense
            nodes uniform in ln k and then interpolates linearly; doubling
            ndense must cut the error by more than three (linear
            interpolation error falls as the square of the spacing). A query
            outside the tabulated k range is refused.
            """

            # A cubic function of log k has a known off-grid answer and exposes linear
            # interpolation error.
            k = np.geomspace(
                start=0.01,
                stop=10,
                num=21,
            )
            x = np.log(k)
            values = 2+x-0.3*x**2+0.02*x**3
            query = np.geomspace(
                start=0.011,
                stop=9.9,
                num=251,
            )
            coordinate = np.log(query)
            expected = 2+coordinate-0.3*coordinate**2+0.02*coordinate**3

            # Doubling dense nodes should reduce second-order interpolation error by
            # more than a factor of three.
            table = cov.DenseLogTable(
                k=k,
                values=values,
                ndense=1025,
            )
            finer = cov.DenseLogTable(
                k=k,
                values=values,
                ndense=2049,
            )
            error = np.max(np.abs(table(k=query)-expected))
            fine_error = np.max(np.abs(finer(k=query)-expected))
            self.assertLess(error, 1.e-5)
            self.assertLess(fine_error, error/3)

            # Queries outside the table range must fail; positive power-law data also
            # check logarithmic interpolation.
            with self.assertRaises(ValueError):
                table(k=np.array([0.001]))
            positive = cov.DenseLogTable(
                k=k,
                values=k**1.5,
                ndense=1025,
                logarithmic=True,
            )
            np.testing.assert_allclose(
                actual=positive(k=query),
                desired=query**1.5,
                rtol=3.e-15,
            )

        def test_ssc_public_projection_and_negative_modes(self):
            """A shared response preserves PSD; deleting a cross block can break it."""
            distance = np.array([
                0.2,
                0.5,
                0.9,
            ])
            power = np.ones(shape=(3, 3))*0.2
            mask = cov.cap_mask(area_sr=1.0, ell_max=2)
            variance = ci.covariance_ssc_mask_variance(
                mask_cl=mask,
                area_sr=1.0,
                distance=distance,
                power=power,
            )
            expected = reference.mask_variance(
                mask_cl=mask,
                area_sr=1.0,
                distance=distance,
                power=power,
            )
            np.testing.assert_allclose(actual=variance, desired=expected)
            # a covariance built as R R^T is positive definite; "bad" (an
            # arbitrary symmetric matrix) has a negative eigenvalue; the
            # generalized eigenvalues of (1.001 C, C) are all 1.001
            response = np.array([
                [
                    1.,
                    1.,
                    0.,
                ],
                [
                    1.,
                    0.,
                    1.,
                ],
                [
                    0.,
                    1.,
                    1.,
                ],
            ])
            matrix = ci.covariance_project(
                left=response,
                right=response,
                weight=np.ones(shape=3),
            )
            self.assertTrue(cov.covariance_modes(matrix=matrix)["positive_definite"])
            bad = np.array([
                [
                    1.,
                    .9,
                    .9,
                ],
                [
                    .9,
                    1.,
                    0.,
                ],
                [
                    .9,
                    0.,
                    1.,
                ],
            ])
            self.assertLess(cov.covariance_modes(matrix=bad)["eigenvalues"][0], 0)
            comparison = cov.compare_covariances(matrix=1.001*matrix, reference=matrix)
            np.testing.assert_allclose(
                actual=comparison["generalized_eigenvalues"],
                desired=1.001,
            )

        def test_positivity_is_independent_of_observable_units(self):
            """A unit change cannot create a mode or hide a real negative one."""
            # This correlation has one eigenvalue 1.6 and three eigenvalues 0.8.
            # Vastly different units imitate joint shear/count/cluster blocks;
            # they also expose overflow in multiplying two variances first.
            correlation = 0.8*np.eye(N=4)+0.2*np.ones(shape=(4, 4))
            for deviation in (np.ones(shape=4),
                              np.array([
                                  1.e-90,
                                  1.e-30,
                                  1.e30,
                                  1.e90,
                              ])):
                matrix = deviation[:, None]*correlation*deviation[None, :]
                saved = matrix.copy()
                result = cov.covariance_modes(matrix=matrix)
                self.assertTrue(result["positive_definite"])
                np.testing.assert_allclose(
                    actual=result["correlation_eigenvalues"],
                    desired=[
                        0.8,
                        0.8,
                        0.8,
                        1.6,
                    ],
                    rtol=2.e-14,
                )
                np.testing.assert_array_equal(x=matrix, y=saved)

                # Correlation > 1 violates Cauchy-Schwarz. Rescaling must not
                # turn this physically negative mode into an accepted matrix.
                negative = correlation.copy()
                negative[0, 1] = 1.2
                negative[1, 0] = 1.2
                matrix = deviation[:, None]*negative*deviation[None, :]
                result = cov.covariance_modes(matrix=matrix)
                self.assertFalse(result["positive_definite"])
                self.assertLess(result["correlation_eigenvalues"][0], -0.19)

            for diagonal in ([0., 1.], [-1., 1.]):
                result = cov.covariance_modes(matrix=np.diag(v=diagonal))
                self.assertFalse(result["positive_definite"])
                self.assertIsNone(result["correlation_eigenvalues"])

        def test_plot_ratio_masks_and_returned_artists(self):
            """Undefined ratios stay masked; signed correlations and labels survive."""
            # show=None makes each plotting function return (figure, axes)
            # instead of drawing; the checks read back the drawn arrays
            matrix = np.array([[2., -0.2], [-0.2, 1.]])
            figure, axis = plots.plot_correlation(
                covariance=matrix,
                covariance_ref=np.eye(N=2),
                block_sizes=[1, 1],
                block_labels=["A", "B"],
                show=None,
            )
            figure.canvas.draw()
            image = axis.images[0].get_array()
            self.assertLess(image[1, 0], 0)
            self.assertEqual(image[0, 1], 0)
            figure, axes = plots.plot_covariance_components(
                total=np.eye(N=2),
                components={"Half": 0.5*np.eye(N=2)},
                normalization="element",
                show=None,
            )
            figure.canvas.draw()
            image = axes["maps"][0].images[0].get_array()
            self.assertEqual(np.count_nonzero(np.ma.getmaskarray(image)), 2)
            figure, axes = plots.plot_covariance_diagonal(
                theta_arcmin=np.array([1., 2.]),
                covariances={"Test": matrix},
                panel_labels=["Shear"],
                covariance_ref=matrix,
                show=None,
                coordinate_label=r"$\ell$",
            )
            figure.canvas.draw()
            self.assertEqual(axes[0].get_xlabel(), r"$\ell$")
            np.testing.assert_array_equal(x=axes[0].lines[0].get_ydata(), y=0.0)
            with self.assertRaises(ValueError):
                plots.plot_correlation(covariance=np.diag([1., -1.]), show=None)


    def test_forecast_archive_preserves_arrays_and_resolved_settings(tmp_path):
        """A saved forecast loads without pickle or substitution of current defaults."""
        from cosmolike_notebook_utils.covariance.forecast import save_forecast

        matrix = np.array([[2., -0.2], [-0.2, 1.]])
        result = {
            "gaussian": matrix,
            "ssc": 0.2*matrix,
            "cng": 0.1*matrix,
            "total": 1.3*matrix,
            "signal": np.array([[1., 2.]]),
            "ssc_normalization_signal": np.array([[0.9, 1.8]]),
            "rows": np.array([[
                0,
                1,
                1,
            ]], dtype=np.int32),
            "coordinate": np.array([10., 20.]),
            "coordinate_label": r"$\ell$",
            "geometry": np.ones((4, 3)),
            "coarse_ell": np.array([2., 40.]),
            "pair_area_sr2": np.empty(0),
            "stages_s": {"total": 1.0},
            "settings": {
                "accuracy_boost": 2,
                "band_first": np.array([5, 15], dtype=np.int32),
                "cosmology": {"mnu": 0.0},
                "space": "fourier",
            },
        }
        # allow_pickle=False refuses stored Python objects: every entry must
        # be a plain array, and the settings travel as JSON text
        output = tmp_path/"forecast.npz"
        save_forecast(result=result, filename=output)
        with np.load(output, allow_pickle=False) as saved:
            for name in (
                "gaussian",
                "ssc",
                "cng",
                "total",
                "signal",
                "rows",
                "ssc_normalization_signal",
            ):
                np.testing.assert_array_equal(saved[name], result[name])
            settings = json.loads(str(saved["settings_json"]))
            assert settings["band_first"] == [5, 15]
            assert 0.0 == settings["cosmology"]["mnu"]
            assert "fourier" == settings["space"]
            assert 2 == settings["accuracy_boost"]

        del result["ssc_normalization_signal"]
        save_forecast(result=result, filename=output)
        with np.load(output, allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved["ssc_normalization_signal"],
                                          saved["signal"])


    return (
        NotebookCovariance,
        test_forecast_archive_preserves_arrays_and_resolved_settings,
    )


# Check real-space and Fourier covariance assembly and comparison to likelihood data.
#
# The survey assembly (cosmolike_notebook_utils/covariance/survey.py) lays
# out the observable rows (probe, A, B) of the data vector, compresses the
# angular operators onto a coarse multipole grid for the connected term,
# and projects the connected covariance onto every pair of rows. These
# checks test interpolation, angular/radial contraction and row coverage.
# They do not establish numerical convergence of a physical survey forecast.


def build_survey(
    ci,  # compiled survey interface
    setup,  # project input helpers
):
    """Bind the survey checks to one survey.

    Arguments:
      ci = compiled survey interface.
      setup = two-bin test input helpers bound to this project.

    Returns:
      tuple, in positional order:
        1. test_compressed_transform
        2. test_complete_connected_projection
        3. test_band_rebinning_and_thread_determinism
        4. test_supplied_formats_and_cuts
        5. test_defined_null_rows_require_a_physical_mask
        6. test_bad_file_indices_fail_before_selection
    """
    def test_compressed_transform():
        """Compare B T B^T with a dense explicitly interpolated signed spectrum.

        The connected trispectrum T is tabulated on a coarse multipole grid
        and interpolated linearly in ln(l + 1/2) to every integer l.
        compress_operators folds that interpolation, and the spin factor
        (l-1)(l+2)/(l+1/2)^2 (twice for xi+ and xi-, once for gamma_t, never
        for w), into the angular operators B, so that B T B^T equals the
        projection of the densely interpolated trispectrum.
        """
        # the seeds of this file only fix the random draws; 7 coarse nodes
        # log-spaced in l + 1/2, with the end nodes on the first and last l
        rng = np.random.default_rng(seed=729)
        ell = np.arange(2., 60.)
        coarse = np.exp(np.linspace(
            np.log(2.5),
            np.log(59.5),
            7,
        ))-0.5
        coarse[[0, -1]] = ell[[0, -1]]
        kernels = rng.normal(size=(
            4,
            3,
            len(ell),
        ))
        raw = rng.normal(size=(7, 7))
        trispectrum = raw+raw.T
        # hats[:, node] = the linear-interpolation "hat" function of one
        # coarse node evaluated at every l (1 at the node, 0 at the others)
        hats = np.empty((len(ell), len(coarse)))
        for node in range(len(coarse)):
            basis = np.zeros(len(coarse))
            basis[node] = 1.0
            hats[:, node] = np.interp(
                np.log(ell+0.5),
                np.log(coarse+0.5),
                basis,
            )
        dense = hats @ trispectrum @ hats.T
        spin = (ell-1)*(ell+2)/(ell+0.5)**2
        physical = kernels.copy()
        for probe, count in enumerate((
            2,
            2,
            1,
            0,
        )):
            physical[probe] *= spin**count
        physical = physical.reshape(12, -1)
        expected = physical @ dense @ physical.T
        compressed = compress_operators(
            operators=kernels,
            ell=ell,
            coarse_ell=coarse,
        ).reshape(12, -1)
        actual = compressed @ trispectrum @ compressed.T
        np.testing.assert_allclose(
            actual,
            expected,
            rtol=3.e-12,
            atol=2.e-12,
        )


    @preserve_omp_threads(ci)
    def test_complete_connected_projection():
        """All cross-lens and angular blocks agree with one NumPy tensor sum."""

        rng = np.random.default_rng(seed=829)
        rows = observable_rows(nlens=2, nsource=2)
        ntheta = 3
        nradial = 9
        pair = rng.uniform(size=(len(rows), nradial))
        raw = rng.normal(size=(
            4*ntheta,
            4*ntheta,
            nradial,
        ))
        projected = raw+raw.transpose(
            1,
            0,
            2,
        )
        measure = rng.uniform(size=nradial)
        expected = np.empty((len(rows)*ntheta, len(rows)*ntheta))
        # Expand one observable at a time, independently of the grouped C calls.
        for first, left in enumerate(rows):
            for second, right in enumerate(rows):
                for i in range(ntheta):
                    for j in range(ntheta):
                        integrand = projected[left[0]*ntheta+i, right[0]*ntheta+j]
                        value = np.sum(pair[first]*pair[second]*measure*integrand)
                        expected[first*ntheta+i, second*ntheta+j] = value
        baseline = None
        for threads in (
            1,
            2,
            4,
            8,
        ):
            ci.set_omp_threads(threads)
            actual = project_connected(
                interface=ci,
                rows=rows,
                pair_window=pair,
                projected=projected,
                measure=measure,
            )
            np.testing.assert_allclose(
                actual,
                expected,
                rtol=1.e-12,
                atol=1.e-14,
            )
            np.testing.assert_array_equal(actual, actual.T)
            if baseline is None:
                baseline = actual
            # .view(np.uint64) compares the 64-bit patterns: every thread
            # count must give the same bits
            np.testing.assert_array_equal(actual.view(np.uint64), baseline.view(np.uint64))


    # Check complete bandpower forecasts and the linearity of band averaging.
    #
    # The synthetic survey has overlapping lens bins and distinct source windows.
    # Combining two adjacent measured bands is an independent check of the whole
    # G/SSC/cNG projection: covariance must transform on both matrix axes.
    # These small grids test assembly, not numerical accuracy for a survey.
    # G = Gaussian, SSC = super-sample covariance, cNG = connected
    # non-Gaussian; a bandpower is the (2l+1)-weighted average of C_l over an
    # integer multipole band [band_first, band_last].

    @preserve_omp_threads(ci)
    def test_band_rebinning_and_thread_determinism(tmp_path):
        """Every component obeys band rebinning and repeats at one/eight threads."""

        # tmp_path = a fresh temporary folder pytest creates for this test
        setup.create_inputs(directory=tmp_path)
        configuration = setup.initialize(ci=ci, directory=tmp_path)
        # the survey's magnification coefficients are set to zero here
        ci.set_nuisance_bias(
            B1=configuration["survey"]["bias"],
            B2=[0., 0.],
            B_MAG=[0., 0.],
            B3nl=[0., 0.],
            BK=[0., 0.],
        )
        # deliberately small numerical settings (few nodes, two bands
        # [10, 39] and [40, 120]): the test checks assembly, not convergence
        settings = {
            "mnu": 0.0,
            "ell_max": 120,
            "ng_ell": np.geomspace(
                2.5,
                120.5,
                16,
            )-0.5,
            "mask_ell_max": 128,
            "radial_nquad": 64,
            "angle_nquad": 64,
            "nwindow": 1025,
            "halo_mass_nquad": 64,
            "tree_nquad": 64,
            "tree_npanel": 16,
            "response_step": 0.005,
            "area_sr": 1.0,
            "a_edges": np.linspace(
                0.25,
                1.-1.e-6,
                3,
            ),
            "lnm_edges": np.linspace(
                np.log(1.e6),
                np.log(1.e17),
                5,
            ),
            "band_first": np.array([10, 40], dtype=np.int32),
            "band_last": np.array([39, 120], dtype=np.int32),
        }
        # observable rows (probe, A, B) with probe 0 xi+, 1 xi-, 2 gamma_t,
        # 3 w; Fourier space has one shear spectrum per pair, so the xi-
        # rows (probe 1) are dropped
        rows = cov.observable_rows(nlens=2, nsource=2)
        rows = np.ascontiguousarray(rows[1 != rows[:, 0]])
        noise = cov.noise_powers(
            lens_density=[3., 4.],
            source_density=[5., 6.],
            sigma_component=[0.26, 0.29],
        )
        baseline = None
        for threads in (1, 8):
            ci.set_omp_threads(threads)
            result = cov.fourier_covariance(
                interface=ci,
                settings=settings,
                rows=rows,
                noise=noise,
            )
            for name in (
                "gaussian",
                "ssc",
                "cng",
                "total",
            ):
                assert np.all(np.isfinite(result[name]))
                np.testing.assert_array_equal(result[name], result[name].T)
                # .view(np.uint64) compares the 64-bit patterns: the 8-thread
                # matrices must equal the 1-thread ones bit for bit
                if baseline is not None:
                    np.testing.assert_array_equal(
                        result[name].view(np.uint64),
                        baseline[name].view(np.uint64),
                    )
            baseline = result
        # Fourier means must average the C spectra directly with (2l+1)
        # weights; the conversion of the source leg that the real-space
        # kernels apply is not part of the Fourier mean.
        ell = np.arange(2., 121.)
        snapshot = ci.covariance_limber_spectra(
            ell=ell,
            a_edges=settings["a_edges"],
            nquad=settings["radial_nquad"],
            nwindow=settings["nwindow"],
            include_ia=False,
            include_rsd=False,
            linear=False,
        )
        for band, (first, last) in enumerate(
            zip(
                settings["band_first"],
                settings["band_last"],
            ),
        ):
            selected = (ell >= first) & (ell <= last)
            weights = 2*ell[selected]+1
            weights /= np.sum(weights)
            for row, (
                probe,
                a,
                b,
            ) in enumerate(rows):
                expected = np.sum(snapshot["spectra"][selected, a, b]*weights)
                np.testing.assert_allclose(
                    result["signal"][row, band],
                    expected,
                    rtol=3.e-14,
                    atol=0.,
                )
        assert 0 == result["pair_area_sr2"].size
        assert cov.covariance_modes(matrix=result["total"])["positive_definite"]

        # A band's normalization is its number of harmonic modes. Averaging
        # adjacent band estimates therefore uses these mode-count fractions,
        # not the geometric centers or equal weights for the two bands.
        # sum of (2l+1) from l = first to last = (last+1)^2 - first^2.
        # np.kron(identity, weights row) builds the matrix that averages the
        # two bands of every row: shape [n_rows, 2 n_rows]
        modes = (settings["band_last"]+1)**2-settings["band_first"]**2
        weights = modes/np.sum(modes)
        transform = np.kron(np.eye(len(rows)), weights[None, :])
        merged = dict(settings)
        merged["band_first"] = np.array([10], dtype=np.int32)
        merged["band_last"] = np.array([120], dtype=np.int32)
        combined = cov.fourier_covariance(
            interface=ci,
            settings=merged,
            rows=rows,
            noise=noise,
        )
        for name in (
            "gaussian",
            "ssc",
            "cng",
            "total",
        ):
            expected = transform @ result[name] @ transform.T
            np.testing.assert_allclose(
                combined[name],
                expected,
                rtol=3.e-12,
                atol=0.,
            )
        expected_signal = result["signal"] @ weights
        np.testing.assert_allclose(
            combined["signal"][:, 0],
            expected_signal,
            rtol=3.e-13,
            atol=0.,
        )


    # Check file conventions and identical scale selection in notebook comparisons.
    #
    # The notebooks compare a computed covariance with the one a likelihood
    # reads (the cov_file of its ".dataset" file). read_likelihood_covariance
    # reads the supported file formats; select_likelihood_entries keeps the
    # same unmasked rows (the mask_file) in every covariance component, so the
    # comparison is made on identical entries.

    # the four file formats: text rows (i, j, value); text rows (i, j,
    # Gaussian part, non-Gaussian part), summed on reading; ten-column text
    # rows with the two parts in columns 8 and 9; a packed .npy upper
    # triangle. pytest runs the test once per format; tmp_path is a fresh
    # temporary folder per run.
    @pytest.mark.parametrize("format", [
        "three",
        "four",
        "ten",
        "packed",
    ])
    def test_supplied_formats_and_cuts(
        tmp_path,  # temporary directory supplied by pytest
        format,  # covariance representation: packed, three, four or ten columns
    ):
        """All supported files preserve a negative cross and the same row cuts."""
        expected = np.array([
            [
                4.,
                -1.,
                0.5,
            ],
            [
                -1.,
                9.,
                0.2,
            ],
            [
                0.5,
                0.2,
                16.,
            ],
        ])
        # np.triu_indices(n=3) lists the (row, column) indices of the upper
        # triangle, diagonal included, row by row
        first, second = np.triu_indices(n=3)
        values = expected[first, second]
        filename = "cov.txt"
        if "packed" == format:
            filename = "cov.npy"
            np.save(file=tmp_path/filename, arr=values)
        else:
            if "three" == format:
                table = np.column_stack(tup=(
                    first,
                    second,
                    values,
                ))
            elif "four" == format:
                table = np.column_stack(tup=(
                    first,
                    second,
                    values*0.25,
                    values*0.75,
                ))
            else:
                table = np.zeros(shape=(len(values), 10))
                table[:, 0] = first
                table[:, 1] = second
                table[:, 8] = values*0.25
                table[:, 9] = values*0.75
            np.savetxt(fname=tmp_path/filename, X=table)
        # selected.dataset takes its keys from base.dataset through getdist's
        # DEFAULT(...) include; the mask (index, 0/1) cuts row 2
        (tmp_path/"base.dataset").write_text(f"cov_file = {filename}\nmask_file = cut.mask\n")
        (tmp_path/"selected.dataset").write_text("DEFAULT(base.dataset)\n")
        np.savetxt(fname=tmp_path/"cut.mask", X=[
            [0, 1],
            [1, 1],
            [2, 0],
        ])

        supplied = read_likelihood_covariance(dataset=tmp_path/"selected.dataset")
        np.testing.assert_array_equal(supplied["total"], expected)
        forecast = {
            "total": expected*2,
            "gaussian": expected,
            "ssc": expected*0.75,
            "cng": expected*0.25,
        }
        selected = select_likelihood_entries(
            forecast=forecast,
            supplied=supplied,
            block_sizes=[2, 1],
            block_labels=["shear", "clustering"],
        )
        np.testing.assert_array_equal(selected["supplied"], expected[:2, :2])
        np.testing.assert_array_equal(selected["total"], expected[:2, :2]*2)
        np.testing.assert_array_equal(selected["indices"], [0, 1])
        assert selected["block_sizes"] == [2]
        assert selected["block_labels"] == ["shear"]
        assert forecast["total"].shape == (3, 3)
        np.testing.assert_array_equal(supplied["total"], expected)

        # A leading submatrix supports the galaxy/shear block in a joint CMB
        # file. It must preserve the original file size in the saved metadata.
        prefix = read_likelihood_covariance(dataset=tmp_path/"selected.dataset", size=2)
        assert 3 == prefix["file_size"]
        np.testing.assert_array_equal(prefix["total"], expected[:2, :2])


    def test_defined_null_rows_require_a_physical_mask():
        """A selected Y null row is an error, never a diagonal regularization.

        A forecast can mark rows it cannot define (here row 2 is missing
        from valid_indices: a null row of the cluster-lensing Y statistic,
        which has no covariance). If the likelihood's mask keeps such a row,
        the selection must stop instead of inventing a variance for it.
        """
        # A declared null row cannot substitute for a physical likelihood mask.
        forecast = {
            "total": np.eye(3),
            "gaussian": np.eye(3),
            "ssc": np.zeros(shape=(3, 3)),
            "cng": np.zeros(shape=(3, 3)),
            "valid_indices": np.array([0, 1]),
        }
        supplied = {"total": np.eye(3), "mask": np.array([
            True,
            False,
            True,
        ])}
        with pytest.raises(ValueError, match="Y null row"):
            select_likelihood_entries(
                forecast=forecast,
                supplied=supplied,
                block_sizes=[3],
                block_labels=["cluster lensing"],
            )


    def test_bad_file_indices_fail_before_selection(tmp_path):
        """Fractional file indices cannot silently become integer row labels."""
        # File indices must be validated before selecting rows from the saved matrix.
        (tmp_path/"example.dataset").write_text("cov_file = cov.txt\nmask_file = cut.mask\n")
        np.savetxt(fname=tmp_path/"cut.mask", X=[[0, 1], [1, 1]])
        np.savetxt(fname=tmp_path/"cov.txt", X=[
            [
                0,
                0,
                1,
            ],
            [
                0.5,
                1,
                0.2,
            ],
            [
                1,
                1,
                2,
            ],
        ])
        with pytest.raises(ValueError, match="covariance indices"):
            read_likelihood_covariance(dataset=tmp_path/"example.dataset")

    return (
        test_compressed_transform,
        test_complete_connected_projection,
        test_band_rebinning_and_thread_determinism,
        test_supplied_formats_and_cuts,
        test_defined_null_rows_require_a_physical_mask,
        test_bad_file_indices_fail_before_selection,
    )


# Pin a two-lens, two-source covariance configuration for independent integration tests.
#
# The two lens distributions overlap in redshift, and their magnification
# coefficients have opposite signs. This exposes cross-bin terms that would
# vanish for separated lenses or zero magnification. CAMB runs only when the
# input archive is generated. Tests reuse those exact arrays through the
# ordinary project setters. This setup module is separate from the independent
# NumPy integration in reference.py
# (shared_test_units/covariance_suites/).
#
# Tests create these files in a temporary directory and remove them afterward.
# The order of use: each test calls create_inputs once, into its own
# temporary directory; initialize installs them in the compiled
# interface, and panel_edges returns the radial integration panels the
# spectrum tests share.


def create_inputs(
    directory,  # record directory
    area_deg2,  # survey area in square degrees
):
    """Write the fully specified configuration, n(z), and one CAMB archive.

    Arguments:
        directory = temporary destination Path chosen by the test.
        area_deg2 = area of the synthetic survey in square degrees.
    Returns:
        Nothing; writes configuration.json, lens.nz, source.nz, camb.npz.
    """
    from cosmolike_notebook_utils.camb_cosmology import get_camb_cosmology

    # The common forecast cosmology uses massless neutrinos and w = -1.
    configuration = {
        "omegam": 0.3,
        "omegab": 0.05,
        "H0": 70.0,
        "ns": 0.965,
        "As_1e9": 2.1,
        "w": -1.0,
        "w0pwa": -1.0,
        "mnu": 0.0,
        "AccuracyBoost": 1.0,
        "CLAccuracyBoost": 1.0,
        "CAMBAccuracyBoost": 1.0,
        "kmax": 20.0,
        "k_per_logint": 20,
        "non_linear_emul": 2,
        "lens_potential_accuracy": 1.0,
        "halofit_version": "mead2020",
    }
    # The test survey, two bins per sample. *_support_z = the [z_low,
    # z_high] range where each bin's n(z) is nonzero (the lens ranges
    # overlap); bias = linear bias per lens bin; magnification = the
    # magnification-bias coefficient per lens bin (opposite signs);
    # ia_amplitude = NLA amplitude per source bin; densities in objects
    # per arcmin^2; sigma_e_per_component = shape noise per ellipticity
    # component; area_deg2 = the area of the test survey; 20 log-spaced angular
    # bins between 2.5 and 250 arcmin; linear n(z) interpolation with
    # the z column read as sample points; nz_profile documents the
    # n(z) shape written below, tabulated every nz_step up to nz_max.
    survey = {
        "lens_support_z": [[0.2, 0.7], [0.4, 0.9]],
        "source_support_z": [[0.35, 1.1], [0.75, 2.0]],
        "bias": [1.4, 1.8],
        "magnification": [-0.6, 1.2],
        "ia_amplitude": [0.6, 0.8],
        "density_lens_arcmin2": [3.0, 4.0],
        "density_source_arcmin2": [5.0, 6.0],
        "sigma_e_per_component": [0.26, 0.29],
        "area_deg2": area_deg2,
        "theta_edges_arcmin": np.geomspace(
            2.5,
            250.0,
            21,
        ).tolist(),
        "ell_max": 50000,
        "photoz_interpolation_type": 1,
        "photoz_zmid_convention": 1,
        "nz_profile": "30 t^2 (1-t)^2/(zhi-zlo), 0<t<1",
        "nz_step": 0.001,
        "nz_max": 3.0,
    }
    # The compact beta(3,3) density has zero value and slope at both
    # support edges. Its normalization is analytic, so there is no fitted
    # normalization hidden in the generated files.
    z = np.arange(
        0.0,
        survey["nz_max"]+survey["nz_step"]/2,
        survey["nz_step"],
    )
    directory.mkdir(parents=True, exist_ok=True)
    for sample in ("lens", "source"):
        columns = [z]
        for lower, upper in survey[f"{sample}_support_z"]:
            fraction = (z-lower)/(upper-lower)
            density = np.zeros_like(z)
            inside = (0.0 < fraction) & (1.0 > fraction)
            t = fraction[inside]
            density[inside] = 30*t**2*(1-t)**2/(upper-lower)
            columns.append(density)
        # one z column, then one n(z) column per bin; "%.17e" (17
        # significant digits) writes every double exactly, so the file
        # reads back bit for bit
        np.savetxt(
            directory/f"{sample}.nz",
            np.column_stack(columns),
            fmt="%.17e",
        )

    # **configuration passes the dictionary entries as keyword
    # arguments; names lists get_camb_cosmology's returned tuple in
    # order, under the keyword names set_cosmology expects
    tables = get_camb_cosmology(**configuration)
    names = (
        "log10k_2D",
        "z_2D",
        "lnP_linear",
        "lnP_nonlinear",
        "G",
        "z_G",
        "z_1D",
        "chi",
        "omegan2",
        "lnP_linear_cb",
    )
    arrays = {}
    for name, values in zip(names, tables):
        arrays[name] = values
    np.savez(directory/"camb.npz", **arrays)
    document = {"cosmology": configuration, "survey": survey}
    (directory/"configuration.json").write_text(
        json.dumps(document, indent=2)+"\n",
        encoding="utf-8",
    )


def initialize(
    ci,  # compiled survey interface
    lens_stretch,  # optional unit stretch of the two lens bins
    directory,  # directory holding the archived survey and cosmology inputs
):
    """Install the archived fiducial through an explicitly supplied interface.

    Arguments:
        ci        = imported project interface; no interface is imported here.
        directory = Path containing the four generated input files.
        lens_stretch = the two unit stretches, or None for shift-only setters.
    Returns:
        The resolved configuration dict. Mutates the supplied core state.
    """
    configuration = json.loads(
        (directory/"configuration.json").read_text(encoding="utf-8"),
    )
    survey = configuration["survey"]
    cosmology = configuration["cosmology"]
    ci.initial_setup()
    ci.init_probes(possible_probes="3x2pt")
    ci.init_IA(
        ia_model=0,
        ia_redshift_evolution=2,
        ia_code=0,
    )
    ci.init_bias(bias_model=[
        0,
        0,
        0,
        0,
        0,
    ])
    ci.init_photoz_conventions(
        interpolation_type=survey["photoz_interpolation_type"],
        zmid_convention=survey["photoz_zmid_convention"],
    )
    ci.init_cosmo_runmode(is_linear=False)
    ci.init_redshift_distributions_from_files(
        lens_multihisto_file=str(directory/"lens.nz"),
        lens_ntomo=2,
        source_multihisto_file=str(directory/"source.nz"),
        source_ntomo=2,
    )
    # copy every array out of the .npz archive before the with-block
    # closes the file
    with np.load(directory/"camb.npz") as archive:
        inputs = {}
        for name in archive.files:
            inputs[name] = archive[name].copy()
    inputs["omegam"] = cosmology["omegam"]
    inputs["omegab"] = cosmology["omegab"]
    inputs["H0"] = cosmology["H0"]
    inputs["omegan2"] = float(inputs["omegan2"])
    ci.set_cosmology(**inputs)
    ci.set_nuisance_bias(
        B1=survey["bias"],
        B2=[0.0, 0.0],
        B_MAG=survey["magnification"],
        B3nl=[0.0, 0.0],
        BK=[0.0, 0.0],
    )
    ci.set_nuisance_ia(
        A1=survey["ia_amplitude"],
        A2=[0.0, 0.0],
        B_TA=[0.0, 0.0],
    )
    ci.set_nuisance_shear_photoz(bias=[0.0, 0.0])
    if lens_stretch is None:
        ci.set_nuisance_clustering_photoz(bias=[0.0, 0.0])
    else:
        ci.set_nuisance_clustering_photoz(
            bias=np.zeros(2), stretch=np.asarray(lens_stretch),
        )
    ci.set_nuisance_shear_calib(M=[0.0, 0.0])
    return configuration


def panel_edges(configuration):
    """Return common scale-factor edges including every sample support edge.

    The radial integrals are split into panels at a = 1/(1+z) for
    z = 1e-5 (just short of the observer), z = 3, and the lower edge,
    midpoint and upper edge of every bin's support, so no panel straddles
    the kink of an n(z) edge. np.unique sorts the values and removes
    repeats.

    Arguments: configuration = fully specified dict from initialize.
    Returns: ascending float64 edges, with a foreground endpoint at z=1e-5.
    """
    redshifts = [1.e-5, 3.0]
    for sample in ("lens", "source"):
        for lower, upper in configuration["survey"][f"{sample}_support_z"]:
            redshifts.extend([
                lower,
                (lower+upper)/2.0,
                upper,
            ])
    return np.unique(1.0/(1.0+np.array(redshifts)))


# Check Gaussian covariance wrappers and refinement of their input power tables.
#
# The whole-matrix functions covariance_gaussian_real and
# covariance_gaussian_fourier of the compiled module must equal the
# block-by-block assembly of the same Gaussian covariance. Real-space
# checks retain the already tested analytic pair-noise primitive. Fourier
# checks explicitly form the Wick products and band sums in NumPy. The
# arrays contain complete internal cross spectra, while the measured
# observable list contains only a subset of field pairs.


def inputs():
    """Return positive field spectra, white noise and a small multipole grid.

    Returns:
      (spectra [n_ell, 4, 4], noise [4], ell [n_ell]): four fields with
      a positive-definite field matrix (outer product plus 0.2 on the
      diagonal) falling as 1/(l + 1), for l = 2..40.
    """
    # Use a positive field covariance so wrapper checks isolate shape and pairing rules.
    ell = np.arange(2., 41.)
    amplitude = np.array([
        1.0,
        0.7,
        0.5,
        0.9,
    ])
    field_power = np.outer(amplitude, amplitude)+0.2*np.eye(4)
    spectra = np.ascontiguousarray(field_power[None, :, :]/(ell[:, None, None]+1))
    noise = np.array([
        0.02,
        0.03,
        0.01,
        0.015,
    ])
    return (
        spectra,
        noise,
        ell,
    )


def notebook_layout(
    values,  # array whose physical values and axes are retained
    layout,  # memory layout: c, fortran, sliced or readonly
):
    """Represent the same physical axes in common notebook array layouts.

    Arguments:
      values = numpy array.
      layout = "c" (row-major copy), "fortran" (column-major copy), "sliced" (a
               strided view taking every second element of a larger array) or
               "readonly" (a row-major copy marked not writable).

    Returns:
      an array with the values of values in the requested memory layout.
    """

    # A Fortran copy changes strides while preserving every indexed value.
    if 'fortran' == layout:
        return np.array(
            values,
            order='F',
            copy=True,
        )

    # A sliced view tests noncontiguous notebook input without changing its values.
    if 'sliced' == layout:
        shape = tuple(2*size for size in values.shape)
        parent = np.zeros(shape=shape, dtype=values.dtype)
        selection = tuple(slice(
            None,
            None,
            2,
        ) for size in values.shape)
        view = parent[selection]
        view[...] = values
        return view

    # The default C copy provides owned storage for the readonly variant.
    result = np.array(
        values,
        order='C',
        copy=True,
    )
    if 'readonly' == layout:
        result.setflags(write=False)
    return result


def build_wrappers(ci):
    """Bind the wrappers checks to one survey.

    Arguments:
      ci = compiled survey interface.

    Returns:
      tuple, in positional order:
        1. test_realspace_wrapper_matches_blocks
        2. test_fourier_wrapper_matches_numpy
        3. test_wrapper_rejects_invalid_shapes_and_fields
        4. test_armadillo_axes_and_input_ownership
        5. tables: test setup supplying input power tables for refinement checks.
        6. test_refinement_one_preserves_every_input
        7. test_nested_natural_cubic_all_fields
        8. test_refinement_keeps_inputs_and_boost_eight_nodes
    """
    @pytest.mark.parametrize("nobs", [1, 5])
    @pytest.mark.parametrize("nbin", [
        1,
        3,
        5,
        20,
    ])
    @preserve_omp_threads(ci)
    def test_realspace_wrapper_matches_blocks(
        nobs,  # number of observable rows retained
        nbin,  # angular bins per observable
    ):
        """The whole-matrix call preserves per-block arithmetic at every thread count."""

        (
            spectra,
            noise,
            ell,
        ) = inputs()
        # observable rows (probe, A, B): xi+ of field 2, xi- of field 3,
        # gamma_t of fields 0 and 2, w of field 1, w of field 0
        rows = np.array([
            [
                0,
                2,
                2,
            ],
            [
                1,
                3,
                3,
            ],
            [
                2,
                0,
                2,
            ],
            [
                3,
                1,
                1,
            ],
            [
                3,
                0,
                0,
            ],
        ], dtype=np.int32)[:nobs].copy()
        operators = ci.covariance_realspace_operator(
            edges_rad=np.geomspace(
                0.01,
                0.08,
                nbin+1,
            ),
            ell_max=int(ell[-1]),
            nquad=64,
        )
        kernels = np.ascontiguousarray(operators[:, :, 2:])
        pair_area = np.geomspace(
            0.001,
            0.016,
            nbin,
        )
        area_sr = 0.8
        expected = np.empty((nobs*nbin, nobs*nbin))

        # One observable exercises C's bin-level threading; several observables
        # exercise whole-block threading. Bin counts cover full and partial
        # four-bin SIMD tiles, including the ordinary survey's twenty bins.
        for first, (
            left_probe,
            a,
            b,
        ) in enumerate(rows):
            for second in range(first, len(rows)):
                (
                    right_probe,
                    c,
                    d,
                ) = rows[second]
                block = realspace_block(
                    interface=ci,
                    spectra=spectra,
                    noise=noise,
                    fields=np.array([
                        a,
                        b,
                        c,
                        d,
                    ], dtype=np.int32),
                    operators=operators,
                    probe_left=left_probe,
                    probe_right=right_probe,
                    pair_area_sr2=pair_area,
                    area_sr=area_sr,
                )
                # a diagonal block is symmetric: rebuild it from its upper
                # triangle (np.triu with 1 excludes the diagonal)
                if first == second:
                    block = np.triu(block)+np.triu(block, 1).T
                i = slice(first*nbin, (first+1)*nbin)
                j = slice(second*nbin, (second+1)*nbin)
                expected[i, j] = block
                expected[j, i] = block.T

        # .view(np.uint64) compares the 64-bit patterns: bit-for-bit equality
        # with the block assembly and across thread counts
        baseline = None
        for threads in (
            1,
            2,
            4,
            8,
        ):
            ci.set_omp_threads(n=threads)
            actual = ci.covariance_gaussian_real(
                spectra=spectra,
                noise=noise,
                rows=rows,
                operators=kernels,
                ell_min=2,
                area_sr=area_sr,
                pair_area_sr2=pair_area,
            )
            np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))
            if baseline is None:
                baseline = actual.copy()
            np.testing.assert_array_equal(actual.view(np.uint64), baseline.view(np.uint64))
            np.testing.assert_array_equal(actual, actual.T)

        # A subsequent call cannot mutate a previously returned owned matrix.
        noise *= 2
        changed = ci.covariance_gaussian_real(
            spectra=spectra,
            noise=noise,
            rows=rows,
            operators=kernels,
            ell_min=2,
            area_sr=area_sr,
            pair_area_sr2=pair_area,
        )
        assert not np.array_equal(changed, baseline)
        np.testing.assert_array_equal(actual, baseline)


    @preserve_omp_threads(ci)
    def test_fourier_wrapper_matches_numpy():
        """Check overlapping bands, all Wick crossings and harmonic pure noise."""

        (
            spectra,
            noise,
            ell,
        ) = inputs()
        # four field pairs and three overlapping bands [2, 15], [12, 31],
        # [20, 40]; the expected covariance is the Wick product of the
        # observed spectra (signal plus noise on the diagonal) divided by
        # (2l+1) f_sky, projected onto the bands
        pairs = np.array([
            [2, 2],
            [2, 3],
            [0, 2],
            [1, 1],
        ], dtype=np.int32)
        operators = ci.covariance_bandpower_operator(
            first=np.array([
                2,
                12,
                20,
            ], dtype=np.int32),
            last=np.array([
                15,
                31,
                40,
            ], dtype=np.int32),
            ell_min=2,
            nell=len(ell),
        )
        area_sr = 0.8
        observed = spectra+np.diag(noise)[None, :, :]
        expected = np.empty((12, 12))
        for first, (a, b) in enumerate(pairs):
            for second, (c, d) in enumerate(pairs):
                wick = observed[:, a, c]*observed[:, b, d]
                wick += observed[:, a, d]*observed[:, b, c]
                harmonic = wick/((2*ell+1)*area_sr/(4*np.pi))
                block = (operators*harmonic) @ operators.T
                i = slice(first*3, (first+1)*3)
                j = slice(second*3, (second+1)*3)
                expected[i, j] = block
        baseline = None
        for threads in (
            1,
            2,
            4,
            8,
        ):
            ci.set_omp_threads(threads)
            actual = ci.covariance_gaussian_fourier(
                spectra=spectra,
                noise=noise,
                pairs=pairs,
                operators=operators,
                ell_min=2,
                area_sr=area_sr,
            )
            np.testing.assert_allclose(
                actual,
                expected,
                rtol=3.e-15,
                atol=1.e-18,
            )
            np.testing.assert_array_equal(actual, actual.T)
            if baseline is None:
                baseline = actual.copy()
            np.testing.assert_array_equal(actual.view(np.uint64), baseline.view(np.uint64))


    def test_wrapper_rejects_invalid_shapes_and_fields():
        """Reject malformed notebook arrays before the C calculation."""
        # Invalid dimensions and fields must be rejected before the C call.
        (
            spectra,
            noise,
            ell,
        ) = inputs()
        kwargs = {
            "spectra": spectra,
            "noise": noise,
            "pairs": np.array([[0, 2]], dtype=np.int32),
            "operators": np.ones((2, len(ell))),
            "ell_min": 2,
            "area_sr": 0.8,
        }
        masked_pair = np.ma.array([[0, 2]], mask=[[True, False]])
        invalid_noise = "need finite inputs and nonnegative noise"
        for key, value, message in (
            ("pairs", np.array([[0, np.nan]]), "require an integer dtype"),
            ("pairs", np.array([[0, 2**32]], dtype=np.int64), "exceeds int32 range"),
            ("pairs", masked_pair, "masked values"),
            ("spectra", spectra.astype(complex) + 1j, "real numeric dtype"),
            ("pairs", np.array([[0, 4]], dtype=np.int32), "field ID exceeds spectra"),
            ("operators", np.ones((2, len(ell)-1)), "inconsistent spectra"),
            ("noise", np.array([-1., 0., 0., 0.]), invalid_noise),
            ("area_sr", 0.0, "invalid ell_min or survey area"),
            ("spectra", np.full_like(spectra, np.nan), invalid_noise),
        ):
            invalid = dict(kwargs)
            invalid[key] = value
            assert_aborts(lambda: ci.covariance_gaussian_fourier(**invalid), message)

        # A length-one axis can have a different stride without
        # changing any address. Keep the sign of the cross spectrum.
        single = ci.covariance_gaussian_fourier(
            spectra=np.array([[[1., -0.2], [-0.2, 1.]]]),
            noise=np.zeros(2),
            pairs=[[0, 1]],
            operators=np.ones((1, 1)),
            ell_min=2,
            area_sr=1.,
        )
        np.testing.assert_allclose(single, [[4*np.pi*(1. + 0.2**2)/5]])

        # Production arrays are borrowed. Reject an unaligned pointer
        # before reading the four noise powers.
        noise = np.frombuffer(bytearray(33), dtype=np.float64, count=4, offset=1)
        assert not noise.flags.aligned
        assert_aborts(
            lambda: ci.covariance.covariance_gaussian_wick(
                np.ones((4, 1)), noise, 2, 0.5, True,
            ),
            "cross_noise must be an aligned, ordinary NumPy array",
        )

        first = np.array([2, 3], dtype=np.int32)
        last = np.array([2, 3], dtype=np.int32)
        fields = np.array([0, 1, 0, 1], dtype=np.int32)
        noise_ab = np.array([0.1, 0.2])
        for masked_first, masked_last, name in (
            (np.ma.array(first, mask=[True, False]), last, "first"),
            (first, np.ma.array(last, mask=[False, True]), "last"),
        ):
            assert_aborts(
                lambda: ci.covariance.covariance_bandpower_operator(
                    masked_first, masked_last, 2, 2,
                ),
                f"{name} must be an aligned, ordinary NumPy array",
            )
        for masked_fields, masked_noise, name in (
            (np.ma.array(fields, mask=[True, False, False, False]), noise_ab, "fields"),
            (fields, np.ma.array(noise_ab, mask=[False, True]), "noise_ab"),
        ):
            assert_aborts(
                lambda: ci.covariance.covariance_noise_pair(
                    3, 3, masked_fields, masked_noise, 1.0,
                ),
                f"{name} must be an aligned, ordinary NumPy array",
            )


    @pytest.mark.parametrize('layout', [
        'c',
        'fortran',
        'sliced',
        'readonly',
    ])
    def test_armadillo_axes_and_input_ownership(layout):
        """Conversions retain axes and leave both arrays and existing views intact.

        The compiled functions convert numpy arrays to Armadillo (the C++
        matrix library) objects; whatever the memory layout of the input,
        the result must use the same axes, the inputs must stay unchanged,
        and the output must not share memory with them.
        """

        left = notebook_layout(np.arange(14.).reshape(2, 7), layout)
        right = notebook_layout(np.arange(21.).reshape(3, 7)-4.0, layout)
        weight = notebook_layout(np.linspace(
            0.1,
            0.7,
            7,
        ), layout)
        old_left = left.copy()
        left_view = left[:, ::2]
        old_view = left_view.copy()
        strides = left.strides
        expected = (left*weight) @ right.T
        actual = ci.covariance_project(
            left=left,
            right=right,
            weight=weight,
        )
        np.testing.assert_allclose(
            actual,
            expected,
            rtol=3.e-15,
            atol=1.e-14,
        )
        np.testing.assert_array_equal(left, old_left)
        np.testing.assert_array_equal(left_view, old_view)
        assert left.strides == strides
        assert not np.shares_memory(actual, left)
        assert not np.shares_memory(actual, right)

        # A cube of 48 elements exercises Armadillo's small-cube storage.
        # Its two transform axes differ from its three radial nodes.
        rng = np.random.default_rng(seed=772)
        matter = rng.normal(size=(
            4,
            4,
            3,
        ))
        matter += matter.transpose(
            1,
            0,
            2,
        ).copy()
        matter = notebook_layout(matter, layout)
        windows = notebook_layout(rng.normal(size=(2, 3)), layout)
        measure = notebook_layout(np.array([
            0.2,
            0.5,
            0.3,
        ]), layout)
        probes = notebook_layout(np.array([0, 3], dtype=np.int32), layout)
        saved_matter = matter.copy()
        projected = ci.covariance_project_connected(
            probes=probes,
            pair_window=windows,
            projected=matter,
            measure=measure,
        )
        expected = np.empty(shape=(2, 2))
        for first in range(2):
            for second in range(2):
                expected[first, second] = np.sum(
                    windows[first]*windows[second]*measure
                    *matter[probes[first], probes[second]],
                )
        np.testing.assert_allclose(
            projected,
            expected,
            rtol=3.e-15,
            atol=1.e-15,
        )
        np.testing.assert_array_equal(matter, saved_matter)
        assert not np.shares_memory(projected, matter)


    # Check the covariance-only preparation of globally dense power tables.
    #
    # The preparation interpolates existing CAMB log powers; it must not change
    # redshifts, distances or the original samples. These small array tests check
    # nested nodes, field/axis conventions and input ownership without running
    # CAMB or a covariance calculation. Survey tests separately exercise the
    # prepared arrays through production and notebook interfaces.

    @pytest.fixture
    def tables():
        """Return distinct linear, nonlinear and cb rows in CAMB's interchange layout.

        Each field has a different shape in k and redshift. Using unequal axis
        lengths exposes accidental transposes or replacing cb with matter power.
        The actual halo prescription is irrelevant to this interpolation test.
        """
        # ln P tables on 3 redshifts x 7 log10 k nodes, flattened in Fortran
        # order (ravel(order="F"): redshift index fastest), the layout
        # set_cosmology reads; np.log1p(z) = ln(1 + z)
        log10k = np.linspace(
            -4.0,
            1.0,
            7,
        )
        redshift = np.array([
            0.0,
            0.5,
            2.0,
        ])
        growth = -2*np.log1p(redshift[:, None])
        linear = 8+0.9*log10k[None, :]-0.12*log10k[None, :]**2+growth
        nonlinear = linear+0.3*np.exp(log10k[None, :]/2)/(1+redshift[:, None])
        cb = linear+0.02*np.sin(log10k[None, :])*(1+redshift[:, None])
        return {
            "log10k_2D": log10k,
            "z_2D": redshift,
            "lnP_linear": linear.ravel(order="F"),
            "lnP_nonlinear": nonlinear.ravel(order="F"),
            "lnP_linear_cb": cb.ravel(order="F"),
            "G": np.array([
                1.0,
                1.1,
                1.2,
                1.3,
            ]),
            "z_G": np.array([
                0.0,
                0.5,
                1.0,
                2.0,
            ]),
            "z_1D": np.array([
                0.0,
                0.5,
                1.0,
                2.0,
            ]),
            "chi": np.array([
                0.0,
                1200.0,
                2400.0,
                3600.0,
            ]),
            "omegan2": 0.0,
        }


    def test_refinement_one_preserves_every_input(tables):
        """Disabling densification retains the original arrays and scalar values."""
        result = refine_power_tables(tables=tables, refinement=1)
        assert set(result) == set(tables)
        for name in tables:
            np.testing.assert_array_equal(result[name], tables[name])


    @pytest.mark.parametrize("refinement", [8, 16])
    def test_nested_natural_cubic_all_fields(
        tables,  # power spectra and background tables used in the refinement check
        refinement,  # number of subdivisions of each original wavenumber interval
    ):
        """Every original node survives, and only the inserted powers use cubics."""
        original_k = tables["log10k_2D"]
        original_nk = len(original_k)
        nz = len(tables["z_2D"])
        result = refine_power_tables(tables=tables, refinement=refinement)
        dense_k = result["log10k_2D"]
        # refinement r splits each k interval into r: r (n - 1) + 1 nodes,
        # and every r-th node ([::refinement]) is an original node
        assert len(dense_k) == refinement*(original_nk-1)+1
        np.testing.assert_array_equal(dense_k[::refinement], original_k)
        for name in (
            "lnP_linear",
            "lnP_nonlinear",
            "lnP_linear_cb",
        ):
            original = tables[name].reshape((nz, original_nk), order="F")
            actual = result[name].reshape((nz, len(dense_k)), order="F")
            spline = CubicSpline(
                x=original_k,
                y=original,
                axis=1,
                bc_type="natural",
            )
            expected = spline(dense_k)
            np.testing.assert_array_equal(actual[:, ::refinement], original)
            np.testing.assert_allclose(
                actual,
                expected,
                rtol=2.e-15,
                atol=2.e-15,
            )
        for name in (
            "z_2D",
            "G",
            "z_G",
            "z_1D",
            "chi",
            "omegan2",
        ):
            np.testing.assert_array_equal(result[name], tables[name])


    def test_refinement_keeps_inputs_and_boost_eight_nodes(tables):
        """Repeated preparation neither mutates its inputs nor moves coarser nodes."""
        # Nested grids must preserve old nodes and leave the caller's tables untouched.
        before = {}
        for name, value in tables.items():
            before[name] = np.array(value, copy=True)
        coarse = refine_power_tables(tables=tables, refinement=8)
        fine = refine_power_tables(tables=tables, refinement=16)
        for name in tables:
            np.testing.assert_array_equal(tables[name], before[name])
        np.testing.assert_array_equal(fine["log10k_2D"][::2], coarse["log10k_2D"])
        nz = len(tables["z_2D"])
        for name in (
            "lnP_linear",
            "lnP_nonlinear",
            "lnP_linear_cb",
        ):
            coarse_values = coarse[name].reshape((nz, -1), order="F")
            fine_values = fine[name].reshape((nz, -1), order="F")
            np.testing.assert_array_equal(fine_values[:, ::2], coarse_values)

    return (
        test_realspace_wrapper_matches_blocks,
        test_fourier_wrapper_matches_numpy,
        test_wrapper_rejects_invalid_shapes_and_fields,
        test_armadillo_axes_and_input_ownership,
        tables,
        test_refinement_one_preserves_every_input,
        test_nested_natural_cubic_all_fields,
        test_refinement_keeps_inputs_and_boost_eight_nodes,
    )
