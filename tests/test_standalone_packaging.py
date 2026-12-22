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


@pytest.mark.parametrize("version", ["1.5", "1.5.0", "1.6.7", "1.6.7+local"])
def test_supported_camb_releases(version):
    """A local build of a supported release can provide the same tables."""
    cl._check_camb_version(version)


@pytest.mark.parametrize("version", [
    "1.4.9",
    "1.5.dev0",
    "1.5a1",
    "1.5b1",
    "1.5rc1",
    "1.5foo",
    "1.x",
    "2.0rc1",
    "2.0",
])
def test_unsupported_camb_versions(version):
    """Reject unsupported or malformed versions before requesting any tables."""
    with pytest.raises(RuntimeError, match=r"camb>=1[.]5,<2"):
        cl._check_camb_version(version)


@pytest.mark.parametrize("first", [True, False])
def test_independent_imports(tmp_path, first):
    # Import each native library first in a new interpreter. A crash at
    # Python shutdown is a failure even when all imports succeeded.
    modules = ["numpy", "scipy", "h5py", "camb"]
    modules.insert(0 if first else len(modules), "cosmolike_core")
    script = "import " + ", ".join(modules) + "\ncosmolike_core.initialize(1)"
    env = {k: v for k, v in os.environ.items() if k not in ("ROOTDIR", "PYTHONPATH")}
    subprocess.run([sys.executable, "-I", "-c", script], env=env, cwd=tmp_path, check=True)


def test_installed_fastpt_plots_do_not_import_test_helpers(tmp_path):
    """Draw all three figures outside the checkout, without shared_test_units."""
    pytest.importorskip("matplotlib")
    script = """
import sys
import numpy as np
from matplotlib import pyplot as plt
from cosmolike_notebook_utils import plot_fastpt as plots

# The curves only need to exercise the axes, styles and residual panels.
k = np.geomspace(1.e-4, 20., 16)
power = {"k": k, "k_cutoff": 10.}
residuals = {}
for name in (*plots._IA_LABELS, *plots._BIAS_LABELS, "P_d2d2_subtracted"):
    power[name] = k**0.5
    residuals[name] = {"relative": k*0., "peak_normalized": k*0.}
table = dict(c=power, python=power, residuals=residuals,
             sigma4=dict(c=1., python=1., relative=0.))
comparison = dict(requested=dict(ia=table, bias=table, internal_boost=1.),
                  exact_internal=None, p13_kernels=None)
for plot, options, shape in (
    (plots.plot_ia_comparison, {}, (5, 2, 2)),
    (plots.plot_bias_comparison, {"subtract_sigma4": False}, (2, 3, 2)),
    (plots.plot_internal_boost_and_p13_kernels, {}, (2, 2)),
):
    figure, axes = plot(comparison, **options)
    assert axes.shape == shape
    plt.close(figure)
assert "shared_test_units" not in sys.modules
"""
    env = {key: value for key, value in os.environ.items()
           if key not in ("ROOTDIR", "PYTHONPATH")}
    env["MPLBACKEND"] = "Agg"
    subprocess.run(
        [sys.executable, "-I", "-c", script],
        env=env, cwd=tmp_path, check=True,
    )


def test_notebook_accuracy_forwards_internal_boost():
    """The native grid validator must see the notebook's FAST-PT fraction."""
    from cosmolike_notebook_utils import set_notebook_accuracy

    cl.initialize(1)
    # A positive fraction can still give fewer than three internal nodes.
    # Only the native grid check knows the output grid size. Dropping this
    # argument would silently install the default and accept the request.
    with pytest.raises(ValueError, match="Invalid internal FAST-PT resolution"):
        set_notebook_accuracy(
            raw, accuracy_boost=1., integration_accuracy=0,
            internal_accuracyboost=1.e-15,
        )
    set_notebook_accuracy(
        raw, accuracy_boost=1., integration_accuracy=0,
        internal_accuracyboost=1., integration_accuracy_ss=2.,
    )


def test_notebook_accuracy_rejects_unsupported_boost_before_setter():
    """DESI-like interfaces accept None and refuse a requested FAST-PT grid."""
    from cosmolike_notebook_utils import set_notebook_accuracy

    class Interface:
        def __init__(self):
            self.calls = []

        def init_accuracy_boost(self, *, accuracy_boost, integration_accuracy):
            self.calls.append((accuracy_boost, integration_accuracy))

    interface = Interface()
    with pytest.raises(TypeError, match="internal_accuracyboost"):
        set_notebook_accuracy(
            interface, accuracy_boost=1.0, integration_accuracy=0,
            internal_accuracyboost=1.0,
        )
    assert interface.calls == []
    set_notebook_accuracy(
        interface, accuracy_boost=1.0, integration_accuracy=0,
        internal_accuracyboost=None,
    )
    assert interface.calls == [(1.0, 0)]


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


def test_covariance_refusal_then_success():
    with pytest.raises(ValueError, match="unsupported quadrature rule"):
        raw.covariance_integration_rule(100)
    rule = raw.covariance_integration_rule(64)
    assert rule.shape == (2, 64)
    assert np.isfinite(rule).all()


def test_threepcf_refusal_then_success():
    coupling = raw.threepcf.notebook.legendre_coupling
    with pytest.raises(ValueError, match="rank"):
        coupling(np.array([[0.1, 0.2]]), lmax=2, mmax=2, npsi=0)
    result = coupling(np.array([0.1, 0.2]), lmax=2, mmax=2, npsi=0)
    assert result.size > 0
    assert np.isfinite(result).all()


def test_excluded_pairs_respect_the_two_sample_sizes():
    """A bad lens or source bin must raise before the native state changes."""
    cl.initialize(1)
    raw.init_lens_sample_size(2)
    raw.init_source_sample_size(3)
    raw.init_ggl_exclude([1, 2])
    for pair in ([-1, 0], [0, -1], [2, 0], [0, 3]):
        with pytest.raises(ValueError):
            raw.init_ggl_exclude(pair)
    raw.init_ggl_exclude([])
    with pytest.raises(ValueError, match="Too many bias"):
        raw.init_bias([0]*7)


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


@pytest.mark.parametrize("interpolation, akima", [(0, 0), (1, 0), (2, 0), (1, 1)])
def test_means_follow_the_shifted_distribution(interpolation, akima):
    """A uniform bin makes clipping and normalization analytically visible."""
    cl.initialize(1)
    raw.init_photoz_conventions(interpolation, 1)
    raw.init_photoz_histogram_akima(akima)
    nz = np.column_stack((np.linspace(.4, .6, 21), np.ones(21)))
    raw.init_lens_sample_size(1)
    raw.init_source_sample_size(1)
    raw.set_lens_sample(nz)
    raw.set_source_sample(nz)
    raw.set_nuisance_shear_photoz([.05])
    raw.set_nuisance_clustering_photoz([.05], [1.1])
    np.testing.assert_allclose(raw.zmean_lens(), [.55], atol=1.e-12, rtol=0.)
    np.testing.assert_allclose(raw.zmean_source(), [.55], atol=1.e-12, rtol=0.)
    # Shift the center to z = 0. Only the upper half remains. Akima
    # reconstructs the full cells, extending the last center by half a bin.
    raw.set_nuisance_clustering_photoz([-.5], [1.])
    expected = .0525 if akima else .05
    np.testing.assert_allclose(raw.zmean_lens(), [expected], atol=1.e-12, rtol=0.)
    raw.set_nuisance_clustering_photoz([-1.])
    with pytest.raises(ValueError, match="no finite mean"):
        raw.zmean_lens()
    raw.set_nuisance_clustering_photoz([0.])
    np.testing.assert_allclose(raw.zmean_lens(), [.5], atol=1.e-12, rtol=0.)


def test_bias_requires_consistent_tidal_model():
    """Free and derived tidal bias are distinct parameterizations."""
    cl.initialize(1)
    raw.init_lens_sample_size(2)
    b1, b2, zero = [1.2, .8], [.5, .5], [0., 0.]
    for model in (3, 4):
        raw.init_bias([model, 0, 0, 1, 0, 0])
        raw.set_nuisance_bias(b1, zero, zero, zero, zero)
        with pytest.raises(ValueError, match="bs2 code"):
            raw.set_nuisance_bias(b1, b2, zero, zero, zero)
        raw.set_nuisance_bias_tidal(b1, b2, zero, zero, zero, zero)
        raw.init_bias([model, 1, 0, 1, 0, 0])
        with pytest.raises(ValueError, match="bs2 code"):
            raw.set_nuisance_bias(b1, zero, zero, zero, zero)
        raw.init_bias([model, 0, 1, 1, 0, 0])
        with pytest.raises(ValueError, match="per-bin tidal"):
            raw.set_nuisance_bias_tidal(b1, b2, zero, zero, zero, zero)
        raw.set_nuisance_bias(b1, b2, zero, zero, zero)


def test_default_reader_rejects_irregular_histograms_and_mode_flip():
    """An uneven z grid fails at input and before a loaded mode switch."""
    cl.initialize(1)
    raw.init_lens_sample_size(1)
    raw.init_source_sample_size(1)
    regular = np.array([[0.0, 0.0], [0.1, 1.0],
                        [0.2, 1.0], [0.3, 0.0]])
    irregular = regular.copy()
    irregular[1, 0] = 0.05
    with pytest.raises(ValueError, match="uniform z rows"):
        raw.set_lens_sample(irregular)
    with pytest.raises(ValueError, match="uniform z rows"):
        raw.set_source_sample(irregular)
    raw.set_lens_sample(regular)
    raw.set_source_sample(regular)
    raw.init_photoz_histogram_akima(1, 3)
    raw.set_lens_sample(irregular)
    raw.set_source_sample(irregular)
    with pytest.raises(ValueError, match="uniform z rows"):
        raw.init_photoz_histogram_akima(0, 3)
    raw.set_lens_sample(irregular)
    raw.set_source_sample(irregular)


@pytest.mark.parametrize("bins", [4, 6])
@pytest.mark.parametrize("sample", ["source", "lens"])
def test_reader_change_requires_replacement_histogram(bins, sample):
    """The z row follows the five stored bins until new data arrive."""
    cl.initialize(1)
    size = getattr(raw, f"init_{sample}_sample_size")
    load = getattr(raw, f"set_{sample}_sample")
    size(5)
    raw.init_photoz_histogram_akima(1, 3)
    z = np.arange(8)*0.1
    density = np.array([0., 0.1, 0.3, 0.9, 0.8, 0.4, 0.1, 0.])
    load(np.column_stack([z] + [density]*5))
    size(bins)
    raw.init_photoz_histogram_akima(1, 3)
    with pytest.raises(ValueError, match="Load the new n"):
        raw.init_photoz_histogram_akima(0)
    with pytest.raises(ValueError, match="Load the new n"):
        raw.init_photoz_histogram_akima(1, 5)
    load(np.column_stack([z] + [density]*bins))
    raw.init_photoz_histogram_akima(0)
    cl.initialize(1)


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
    # With 65536 modes the upper triangle no longer fits a signed 32-bit
    # count. I11 uses only the individual modes, so it remains computable.
    k = np.tile([[0., 110.]], (1, 32768))
    i11, pairs = raw.covariance_halo_moments(
        a=np.array([0.75]), k=k, lnm_edges=np.log([1.e8, 1.e15]),
        nquad=64, pair_moments=False,
    )
    assert pairs is None and i11.shape == k.shape and np.all(np.isfinite(i11))
    np.testing.assert_array_equal(i11, np.tile(i11[:, :2], (1, 32768)))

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


def test_source_only_shear_and_scale_cut():
    """Dropping every lens bin must leave the same shear calculation."""
    c = y1.FIDUCIAL_COSMOLOGY
    _, sources, tables = y1.setup_lsst_y1_analytic(
        c, n_threads=1, power_refinement=1,
    )
    ell = [20., 100., 350.]
    raw.init_binning_fourier_ells(ell, 1500)
    full = raw.C_ss_kwindow_tomo(.35)

    cl.initialize(1)
    raw.init_probes("xi")
    raw.init_cosmo_runmode(False)
    raw.init_binning_fourier_ells(ell, 1500)
    raw.init_photoz_conventions(1, 1)
    raw.init_source_sample_size(y1.NSOURCE)
    raw.set_source_sample(sources)
    raw.init_ntomo_powerspectra()
    raw.init_IA(0, 3, 0)
    raw.set_cosmology(**{k: c[k] for k in ("omegam", "omegab", "H0")}, **tables)
    raw.set_nuisance_ia([.5, 0.], [0., 0.], [0.])
    np.testing.assert_array_equal(full, raw.C_ss_kwindow_tomo(.35))
    high = raw.C_ss_kwindow_tomo(.35, 0)
    np.testing.assert_allclose(full + high, raw.C_ss_kwindow_tomo(0.), rtol=3.e-13)
    raw.init_probes("3x2pt")
    with pytest.raises(ValueError, match="lens sample"):
        raw.init_ntomo_powerspectra()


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
