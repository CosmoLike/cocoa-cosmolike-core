"""Run against an installed wheel outside the source tree.

Only the analytic samples shipped with the package are used. Exercise
both the Python boundary and the underlying numerical implementations.
"""
from importlib import metadata
import os
import subprocess
import sys

import numpy as np
import pytest
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from scipy.integrate import trapezoid

import cosmolike_core as cl
from cosmolike_core.examples import lsst_y1_fourier_cl_and_fisher as y1

raw = cl.raw


def test_package_boundary():
    for name in ("IP", "DataVectorLayout", "compute_chi2", "covariance",
                 "compute_baryon_pcas", "production"):
        assert not hasattr(raw, name)
    assert not hasattr(raw.threepcf, "production")
    assert not any(name.startswith(("compute_data_vector", "init_data_", "compute_add_fpm"))
                   for name in dir(raw))
    assert callable(raw.threepcf.notebook.aperture_from_grid)
    assert callable(raw.covariance_gaussian_fourier)
    assert callable(raw.rept_spectra)


def test_supported_versions():
    # Read the built distribution. An edited source file alone cannot
    # establish which interpreters and libraries pip will accept.
    package = metadata.distribution("cosmolike-core")
    python = SpecifierSet(package.metadata["Requires-Python"])
    assert "3.10" in python and "3.12.1" in python
    assert "3.9" not in python and "3.13" not in python
    for spec in package.requires:
        requirement = Requirement(spec)
        assert any(rule.operator in ("<", "<=", "==") for rule in requirement.specifier)
        if requirement.name in ("numpy", "camb"):
            assert "2.0" not in requirement.specifier


@pytest.mark.parametrize("first", [True, False])
def test_independent_imports(tmp_path, first):
    # Import each native library first in a new interpreter. A crash at
    # Python shutdown is a failure even when all imports succeeded.
    modules = ["numpy", "scipy", "h5py", "camb"]
    modules.insert(0 if first else len(modules), "cosmolike_core")
    script = "import " + ", ".join(modules) + "\ncosmolike_core.initialize(1)"
    env = {k: v for k, v in os.environ.items() if k not in ("ROOTDIR", "PYTHONPATH")}
    subprocess.run([sys.executable, "-I", "-c", script], env=env, cwd=tmp_path, check=True)


def test_errors_leave_the_notebook_usable():
    cl.initialize(1)
    with pytest.raises(RuntimeError):
        raw.growfac(0.8)
    with pytest.raises(RuntimeError):
        raw.get_cfastpt_IA_table()
    with pytest.raises(ValueError):
        raw.init_accuracy_boost(internal_accuracyboost=1.e-15)
    with pytest.raises(ValueError):
        raw.init_cfastpt_diagnostic_grid(0.0, 1, 0)
    with pytest.raises(ValueError):
        raw.init_gg_cross_pairs([1, 1])
    with pytest.raises(ValueError):
        raw.set_distances([0, 1, 1, 3, 4], [0, 10, 20, 30, 40])
    with pytest.raises(ValueError):
        raw.set_distances(np.arange(5), [0, 10, np.nan, 30, 40])
    with pytest.raises(ValueError):
        raw.init_baryons_contamination("unknown")
    with pytest.raises(TypeError):
        cl.initialize(1, integration_accuracy_ms=1)
    raw.init_binning_fourier_ells([10., 80., 130.], 1000)
    np.testing.assert_array_equal(raw.get_binning_fourier_space(), [10., 80., 130.])


def test_samples_and_owning_arrays():
    cl.initialize(1)
    z = np.linspace(0.01, 3., 300)
    nz = cl.analytic_nz.smail_tomographic_nz(z, 0.2, 0.8, 0.05, n_equal_bins=3)
    np.testing.assert_allclose(trapezoid(nz[:, 1:], z, axis=0), 1.)
    raw.init_photoz_conventions(1, 1)
    raw.init_lens_sample_size(3)
    raw.init_source_sample_size(3)
    lens = nz.tolist()
    sources = np.asfortranarray(nz)
    raw.set_lens_sample(lens)
    raw.set_source_sample(sources)
    raw.init_ntomo_powerspectra()
    raw.set_nuisance_clustering_photoz([0.] * 3)
    raw.set_nuisance_clustering_photoz([0.] * 3, [1.] * 3)
    with pytest.raises(ValueError):
        raw.set_nuisance_clustering_photoz([0.] * 3, [1., 0., 1.])
    with pytest.raises(ValueError):
        raw.set_source_sample(nz[::-1])
    with pytest.raises(ValueError):
        raw.set_source_sample(nz[:, :2])
    # Mutate the actual caller-owned buffers before requesting the means.
    # The source mean integrates the smoothed n(z) directly. The lens
    # mean divides by its integral, so compare each tracer with itself.
    sources[:] = 0.
    lens.clear()
    source_mean, lens_mean = raw.zmean_source(), raw.zmean_lens()
    assert np.all(np.diff(source_mean) > 0) and np.all(np.diff(lens_mean) > 0)
    cl.initialize(1)
    raw.init_photoz_conventions(1, 1)
    raw.init_lens_sample_size(3)
    raw.init_source_sample_size(3)
    raw.set_lens_sample(nz)
    raw.set_source_sample(nz)
    raw.init_ntomo_powerspectra()
    np.testing.assert_array_equal(source_mean, raw.zmean_source())
    np.testing.assert_array_equal(lens_mean, raw.zmean_lens())


def test_native_spectra_and_reset():
    _, _, tables = y1.setup_lsst_y1_analytic(
        y1.FIDUCIAL_COSMOLOGY, ia_model="TATT", A2=0.4, B_TA=0.7,
        n_threads=2, power_refinement=1,
    )
    ell = np.geomspace(20., 2000., 38)[::2]
    ee, bb = raw.C_ss_tomo_limber(ell.tolist())
    for values in (ee, bb, raw.C_gg_tomo(ell), raw.C_gs_tomo_limber(ell)):
        assert values.shape == (19, 5, 5)
        assert np.all(np.isfinite(values))
    assert np.all(ee[:, 4, 4] > 0.)
    assert np.any(bb[:, 4, 4] != 0.)
    np.testing.assert_array_equal(ee, raw.C_ss_tomo_limber(ell)[0])
    raw.init_binning(8, 2., 250.)
    for result in (*raw.xi_pm_tomo(), raw.w_gg_tomo(), raw.w_gammat_tomo()):
        assert np.all(np.isfinite(result))
    original = ee.copy()
    # The 3PCF binding reads the same OpenMP runtime as the spectra.
    # Check the requested count too. Identical signals alone would
    # miss a setter that silently left every calculation serial.
    assert raw.threepcf.get_omp_threads() == 2
    cl.set_omp_threads(1)
    assert raw.threepcf.get_omp_threads() == 1
    first = raw.C_ss_tomo_limber(ell)[0]
    cl.set_omp_threads(4)
    assert raw.threepcf.get_omp_threads() == 4
    np.testing.assert_array_equal(first, raw.C_ss_tomo_limber(ell)[0])
    parameters = {k: y1.FIDUCIAL_COSMOLOGY[k] for k in ("omegam", "omegab", "H0")}
    with pytest.raises(ValueError):
        raw.set_cosmology(**parameters, **{**tables, "z_2D": tables["z_2D"][::-1]})
    np.testing.assert_array_equal(ee, raw.C_ss_tomo_limber(ell)[0])
    cl.initialize(1)
    np.testing.assert_array_equal(ee, original)
    with pytest.raises(RuntimeError):
        raw.C_ss_tomo_limber(ell)


@pytest.mark.parametrize("connected", [False, True])
def test_analytic_forecast(connected):
    # Six bands suffice for a smoke test of all ten derivative directions.
    # The example's command line uses the full multipole range.
    fisher, posterior, data = y1.run_lsst_y1_fisher(
        connected, n_threads=2, ell_max=60, n_bands=6,
    )
    assert fisher.shape == posterior.shape == (10, 10)
    for matrix in (fisher, posterior, data):
        assert np.all(np.isfinite(matrix))
        np.testing.assert_allclose(matrix, matrix.T, rtol=1.e-9, atol=1.e-24)
        np.linalg.cholesky(matrix)
    np.testing.assert_allclose(fisher @ posterior, np.eye(10), atol=1.e-6)


def test_bihalofit_and_threepcf():
    from cosmolike_core.examples.lsst_y1_cfastpt_and_3pcf import run_lsst_y1_threepcf

    diagnostics, matter, projected, real, imag, aperture = run_lsst_y1_threepcf(2)
    for name in ("ia_table", "bias_table"):
        table = diagnostics[name]
        assert np.all(np.diff(table["k"]) > 0)
        assert np.all(np.isfinite(table["P_lin"]))
    for value in (matter, projected, real, imag, aperture):
        assert np.all(np.isfinite(value))
        assert np.any(np.asarray(value) != 0.)


def test_baryons_reject_malformed_library_without_changing_power(tmp_path):
    import h5py

    cl.initialize(1)
    path = tmp_path / "test.h5"
    with h5py.File(path, "w") as library:
        group = library.create_group("owls_AGN")
        group.create_dataset("zBins", data=[1., 0.]).attrs["Na_bins"] = 2
        group.create_dataset("logkBins", data=[-2., 0.]).attrs["Nk_bins"] = 2
        group.create_dataset("logPkR/sim2", data=np.full((2, 2), np.log10(0.8)))
        group.create_dataset("logPkR/sim3", data=np.ones((2, 3)))
    raw.init_baryons_contamination("owls_AGN_T85", str(path))
    k = 2997.92458 * 0.1
    valid = raw.baryon_ratio(k, 0.75)
    np.testing.assert_allclose(valid, 0.8, rtol=1.e-6)
    for scenario in ("owls_AGN-3", "owls_AGN-bad", "missing-1"):
        with pytest.raises(ValueError):
            raw.init_baryons_contamination(scenario, str(path))
        assert raw.baryon_ratio(k, 0.75) == valid
    raw.reset_bary_struct()
    assert raw.baryon_ratio(k, 0.75) == 1.0
