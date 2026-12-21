"""The LSST Y1 and Roman three-probe examples.

The project's MCMC settings govern the prediction. The covariance is a
separate calculation at a fixed fiducial model. They share the survey's
redshift samples, measurement order and bin boundaries.
"""

import numpy as np
import cosmolike_core as cl
from cosmolike_notebook_utils.covariance.forecast import compute_forecast

from _common import COSMOLOGY, install_mcmc_cosmology, setup_optical


# EXAMPLE_EVALUATE2 in all three projects gives a point at which to
# evaluate the MCMC model. The synthetic histograms are generated locally.
POINT = dict(omegam=0.30, omegab=0.04, H0=67.32, ns=0.96605, As_1e9=2.1,
             mnu=0.06, w=-1., wa=0.)


def roman_sample(z0, alpha, scatter):
    """Split an analytic galaxy population into eight equal photo-z bins."""
    return cl.analytic_nz.smail_tomographic_nz(
        np.arange(0.005, 4.0, 0.01), z0=z0, alpha=alpha, sigma_z0=scatter,
        n_equal_bins=8,
    )


def _left_edges(sample):
    """The project likelihoods expect left edges for the same bin heights."""
    result = sample.copy()
    dz = np.diff(sample[:, 0])
    np.testing.assert_allclose(dz, dz[0], rtol=1.e-11)
    result[:, 0] = np.arange(len(sample)) * dz[0]
    np.testing.assert_allclose(result[:, 0] + dz[0]/2, sample[:, 0], rtol=1.e-11)
    return result


def prediction(threads, survey, excluded, theta_edges):
    """Evaluate the real- or Fourier-space model in the MCMC row order."""
    raw = cl.raw
    fourier = theta_edges is None
    boost = 2. if fourier else 1.
    cl.initialize(n_threads=threads, accuracy_boost=boost, internal_accuracyboost=1.,
                  integration_accuracy=0)
    raw.init_probes("3x2pt")
    raw.init_survey_parameters(survey["name"], survey["area"], survey["sigma_e"])
    raw.init_cosmo_runmode(False)
    if fourier:
        raw.init_binning_fourier(15, 30, 4000, 4000)
    else:
        raw.init_binning(len(theta_edges)-1, theta_edges[0], theta_edges[-1])
        raw.init_ntable_lmax(survey["lmax"])

    # Both galaxy probes use FKEM at low multipoles. The denser Roman
    # Fourier grid extends to z=5 and has no early exit in ell.
    raw.init_nonlimber_accuracy_boost(4. if fourier else 1.)
    raw.init_nonlimber_zmax(5. if fourier else 4.5)
    raw.init_lmax_nonlimber(225)
    tolerances = (0.002, 0.01) if fourier else (0.001, 0.0002)
    raw.init_nonlimber_tolerance(*tolerances)
    raw.init_adopt_limber_gg(0)
    raw.init_adopt_limber_gs(0)
    raw.init_photoz_conventions(interpolation_type=0, zmid_convention=0)
    if excluded:
        raw.init_ggl_exclude(np.asarray(excluded, dtype=np.int32).ravel())
    n = len(survey["bias"])
    raw.init_lens_sample_size(n)
    raw.init_source_sample_size(n)
    raw.set_lens_sample(_left_edges(survey["lens"]))
    raw.set_source_sample(_left_edges(survey["sources"]))
    raw.init_ntomo_powerspectra()
    raw.init_IA(ia_model=0, ia_redshift_evolution=3, ia_code=0)
    raw.init_bias([0, 0, 0, 1, 0, 0])
    tables = install_mcmc_cosmology(
        threads, cosmology=POINT, accuracy_boost=boost,
        pk_z_refinement=2 if fourier else 1, kmax=20. if fourier else 10.,
    )
    zero = np.zeros(n)
    raw.set_nuisance_bias(B1=survey["bias"], B2=zero, B_MAG=zero, B3nl=zero, BK=zero)
    raw.set_nuisance_ia(A1=survey["A1"], A2=np.zeros(2), B_TA=np.zeros(1))
    raw.set_nuisance_clustering_photoz(survey.get("dz_lens", zero))
    raw.set_nuisance_shear_photoz(survey.get("dz_source", zero))
    m = survey.get("calibration", zero)
    raw.set_nuisance_shear_calib(m)

    # The raw spectra and angular correlations precede shear calibration.
    # Each source leg contributes one (1 + m) factor. Point masses vanish
    # at these parameter points.
    if fourier:
        scale = np.asarray(raw.get_binning_fourier_space()).ravel()
        shear = [raw.C_ss_tomo_limber(scale)[0]]
        gs, gg = raw.C_gs_tomo(scale), raw.C_gg_tomo(scale)
    else:
        scale = (2./3.) * np.diff(theta_edges**3) / np.diff(theta_edges**2)
        shear = raw.xi_pm_tomo()
        gs, gg = raw.w_gammat_tomo(), raw.w_gg_tomo()
    i, j = np.triu_indices(n)
    lens, source = np.asarray(raw.gs_bins(), dtype=int).T
    g = np.arange(n)
    blocks = [(x[:, i, j] * ((1+m[i])*(1+m[j]))).T for x in shear]
    blocks.append((gs[:, lens, source] * (1+m[source])).T)
    blocks.append(gg[:, g, g].T)
    return np.concatenate(blocks), scale, tables


def three_probes(threads, survey, excluded=(), theta_edges=None):
    """Pair the MCMC prediction with the project's fixed forecast covariance."""
    print("Computing the 3x2pt prediction at the MCMC settings", flush=True)
    signal, scale, tables = prediction(threads, survey, excluded, theta_edges)
    fourier = theta_edges is None
    n = len(survey["bias"])
    lens, sources = survey["lens"], survey["sources"]

    # Reset the native state before the independent massless-neutrino,
    # zero-IA covariance calculation. The survey fixes the noise levels.
    print("Computing Gaussian, SSC and connected covariance terms", flush=True)
    accuracy = cl.covariance.covariance_accuracy(nonlimber_accuracyboost=survey["cov_radial"])
    setup_optical(threads, survey["name"], survey["area"], survey["sigma_e"],
                  lens, sources, survey["bias"], ia_amplitude=0.,
                  power_refinement=accuracy["power_refinement"])
    if fourier:
        # The likelihood evaluates C_ell at logarithmic centers. The
        # variance counts all integer modes within each associated band.
        edges = np.rint(np.geomspace(30, 4001, 16)).astype(np.int32)
        binning = dict(band_first=edges[:-1], band_last=edges[1:]-1)
    else:
        binning = dict(theta_edges_arcmin=theta_edges)
    density_l = np.full(n, survey["lens_density"] / n)
    density_s = np.full(n, survey["source_density"] / n)
    sigma = np.full(n, survey["sigma_e"])
    redshifts = np.array([survey["zmax"], 2., 1.5, 1., 0.7, 0.4, 0.2, 1.e-5])
    settings = dict(
        **accuracy, **binning, cosmology=COSMOLOGY, area_deg2=survey["area"],
        bias=survey["bias"], lens_density_arcmin2=density_l,
        source_density_arcmin2=density_s, sigma_e_component=sigma,
        excluded_gammat=excluded, a_edges=1./(1.+redshifts),
        lnm_edges=cl.covariance.halo_mass_edges(),
        gaussian=dict(nonlimber=True, ia="none", rsd=False),
    )
    result = compute_forecast(interface=cl.raw, settings=settings,
                              space="fourier" if fourier else "real")
    rows = result["rows"]
    if signal.shape != result["signal"].shape:
        raise ValueError("MCMC and covariance layouts differ")

    # One row denotes an entire spectrum. Scale runs fastest within a
    # row. Global source IDs start just after the n lens fields.
    labels = ["EE", "", "gE", "gg"] if fourier else ["xi_plus", "xi_minus", "gamma_t", "w"]
    pairs = np.repeat(rows, len(scale), axis=0)
    fields = pairs[:, 1:]
    data = dict(
        signal=signal.ravel(), covariance=result["total"], gaussian=result["gaussian"],
        ssc=result["ssc"], cng=result["cng"], probe=np.asarray(labels)[pairs[:, 0]],
        bins=np.where(fields < n, fields, fields-n), lens_nz=lens, source_nz=sources,
        area_deg2=survey["area"], linear_galaxy_bias=survey["bias"],
        lens_density_arcmin2=density_l, source_density_arcmin2=density_s,
        sigma_e_component=sigma, cosmology_parameter=np.array(list(POINT)),
        cosmology_value=np.array(list(POINT.values())),
        covariance_cosmology_value=np.array([COSMOLOGY[k] for k in POINT]),
        A1=survey["A1"], calibration=survey.get("calibration", np.zeros(n)),
        dz_lens=survey.get("dz_lens", np.zeros(n)), dz_source=survey.get("dz_source", np.zeros(n)),
    )
    if fourier:
        data.update(ell=np.tile(scale, len(rows)), band_edges=edges)
    else:
        data.update(theta_arcmin=np.tile(scale, len(rows)), theta_edges_arcmin=theta_edges)
    return data, tables


def roman_survey(nz, bias):
    """The same Roman galaxy population supplies both lens and source samples."""
    return dict(name="Synthetic Roman", area=2415., sigma_e=0.30, lens=nz,
                sources=nz, bias=np.array(bias), A1=np.array([0.6, -1.5]),
                lens_density=41.3, source_density=41.3, cov_radial=2,
                zmax=4., lmax=100000)
