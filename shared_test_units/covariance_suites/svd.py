"""Check nonlinear SVD galaxy spectra against direct spherical Bessel sums."""

import ctypes
from pathlib import Path
import sys

import numpy as np
import pytest


from shared_test_units.worker_process import run_worker
from shared_test_units.covariance_svd_checks import (
    direct_nonlinear_gg,
    gg_relative_error,
)


def build_svd(ci, survey_inputs, script):
    """Bind the svd checks to one survey.

    Arguments:
      ci = compiled survey interface.
      survey_inputs = two-bin input helpers bound to this project.
      script = path of the project script for invalid-input workers.

    Returns the project-bound tests and their pytest fixtures.
    """
    @pytest.fixture(scope="module")
    def survey(tmp_path_factory):
        """Install the overlapping two-lens survey with zero magnification.

        The fixture writes one CAMB archive, initializes the compiled core,
        and restores the caller's OpenMP thread count after this module.
        """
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
        library.omp_get_max_threads.restype = ctypes.c_int
        original_threads = library.omp_get_max_threads()
        yield (
            edges,
            library,
            directory,
        )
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
            edges: scale-factor panel edges of the synthetic survey.
            ell: requested multipoles, with integer values through cutoff.
            rank: 0 for FKEM gg, 1..16 for nonlinear SVD gg.
            cutoff: last corrected integer multipole.
            nquad: Gaussian radial nodes per panel.
            nchi: logarithmic distance samples for FFTLog.
            backend: notebook or production covariance binding.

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
        np.testing.assert_array_equal(production_one["spectra"], notebook["spectra"])
        np.testing.assert_array_equal(production["spectra"], notebook["spectra"])
        np.testing.assert_array_equal(notebook_eight["spectra"], notebook["spectra"])


    @pytest.mark.parametrize(
        ("case", "message"),
        [
            ("magnification", "zero lens magnification bias"),
            ("linear", "linear=false"),
            ("one_loop", "include_oneloop=false"),
            ("rsd", "include_rsd=false"),
            ("no_cutoff", "nonlimber_lmax>=2"),
            ("rank_negative", "nonlimber_lowrank_rank must be"),
            ("rank_large", "nonlimber_lowrank_rank must be"),
            ("fractional_ell", "requires integer ell"),
        ],
    )
    def test_rejected_combinations(
        survey,  # initialized two-lens fixture
        case,  # unsupported option selected for the child process
        message,  # expected native rejection text
    ):
        """Run fatal compiled-input checks in fresh processes and inspect why."""
        (
            unused_edges,
            unused_library,
            directory,
        ) = survey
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
        assert process.returncode == 1, output
        assert "[critical] covariance_limber_spectra:" in output
        assert message in output


    def invalid_attempt(
        case,  # unsupported option to pass to the native interface
        directory,  # saved synthetic survey and cosmology inputs
    ):
        """Make one malformed native call in a child process initialized from disk."""
        configuration = survey_inputs.initialize(ci=ci, directory=directory)
        survey = configuration["survey"]
        magnification = [0.0, 0.0]
        if case == "magnification":
            magnification = survey["magnification"]
        ci.set_nuisance_bias(
            B1=survey["bias"],
            B2=[0.0, 0.0],
            B_MAG=magnification,
            B3nl=[0.0, 0.0],
            BK=[0.0, 0.0],
        )
        options = {
            "ell": np.array([2.0]),
            "a_edges": survey_inputs.panel_edges(configuration=configuration),
            "nquad": 64,
            "nwindow": 257,
            "include_ia": False,
            "include_rsd": case == "rsd",
            "linear": case == "linear",
            "include_oneloop": case == "one_loop",
            "nonlimber_lmax": 2,
            "nonlimber_nchi": 1025,
            "nonlimber_lowrank_rank": 17 if case == "rank_large" else 2,
        }
        if case == "rank_negative":
            options["nonlimber_lowrank_rank"] = -1
        if case == "no_cutoff":
            options["nonlimber_lmax"] = 0
        if case == "fractional_ell":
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
