"""Reusable production command-line checks for project covariance drivers.

The caller supplies its YAML reader, survey adapter, compiled interface, and
survey-specific Gaussian layout expectations. Project modules bind the returned
functions under their original pytest names.
"""

import os

import pytest


def make_command_line_tests(
    input_info,
    write_input,
    load_run_configuration,
    survey,
    interface,
    expected_nonlimber_nchi,
    gaussian_choice,
    check_gaussian,
    expected_space,
    expected_nonlimber_lmax,
    joint=False,
):
    """Build the six command-line checks for a single survey adapter."""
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
        assert run["threads"] == int(os.environ["OMP_NUM_THREADS"])

    def test_separate_covariance_integration_levels(tmp_path):
        """The production YAML reader keeps both overrides separate from binning."""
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
