"""Shared physics and scale cuts for the two synthetic DES Y6-like cluster examples."""

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.special import ndtr

import cosmolike_core as cl
from cosmolike_core import covariance as cov
from cosmolike_core.analytic_nz import smail_tomographic_nz
from cosmolike_notebook_utils.covariance.forecast_cluster import (
    compute_forecast, observable_layout,
)

from _common import install_cosmology, install_mcmc_cosmology


# DES cluster synthetic Y6-like likelihood fiducial and survey parameters.
MEAN_COSMOLOGY = dict(omegam=0.3, omegab=0.048, H0=69.0, ns=0.96859,
                      As_1e9=2.19, mnu=0.06, w=-1.0, wa=0.0)
# The joint halo covariance currently supports massless neutrinos only.
COVARIANCE_COSMOLOGY = dict(MEAN_COSMOLOGY, mnu=0.0)

AREA_DEG2 = 4143.0
THETA_EDGES = np.geomspace(2.5, 250.0, 21)  # arcminutes
LENS_EDGES = np.array([0.2, 0.4, 0.55, 0.7, 0.85, 0.95, 1.05])
CLUSTER_EDGES = np.array([0.2, 0.4, 0.55, 0.65])
RICHNESS_EDGES = np.array([20., 30., 45., 60., 500.])
MATCHED_LENS = np.array([0, 1, 2])
LENS_DENSITY = np.array([0.1380, 0.1016, 0.1071, 0.1381, 0.1054, 0.1045])
SOURCE_DENSITY = np.array([2.1402, 2.14455, 2.1518, 2.11845])
SIGMA_E = np.full(4, 0.384666/np.sqrt(2.0))  # per ellipticity component
GALAXY_BIAS = np.array([1.42, 1.66, 1.70, 1.62, 1.78, 1.75])
GALAXY_MAGNIFICATION = np.array([-1.57, -1.70, -0.25, 1.50, 2.22, 2.80])
LENS_SHIFT = np.array([0.005, 0.003, 0.001, -0.002, 0.001, 0.008])
SOURCE_SHIFT = np.array([0.034, 0.028, 0.011, -0.010])
# Lognormal MOR parameters in order ln(lambda0), mass slope, scatter,
# redshift slope. Selection parameters are b_s1, b_s2, r0 [Mpc/h], b_sz.
MASS_OBSERVABLE = np.array([4.26, 0.943, 0.15, 0.207])
SELECTION = np.array([1.1, 0.2, 30., 0.])

# DES Y6 angular cuts in arcminutes, per unordered source pair
# (0,0), (0,1), ... (3,3), from the project's "8_6_0.5" cut table.
XIP_MIN = np.array([2.9697, 4.7066, 7.4595, 7.4595, 4.7066,
                    9.3910, 9.3910, 18.7374, 29.6968, 18.7374])
XIM_MIN = np.array([23.5890, 47.0663, 74.5950, 74.5950, 47.0663,
                    118.2251, 118.2251, 118.2251, 148.8366, 118.2251])


def analytic_catalogs():
    """Build galaxy n(z) and the absolute cluster assignment probabilities."""
    # The smallest true redshift must exceed the magnitude of the negative
    # fiducial source shift so each shifted distribution is zero at z=0.
    # The covariance's lensing-efficiency integral requires this endpoint.
    z = np.linspace(0.015, 3.1, 618)
    # The parent distribution is z^2 exp[-(z/z0)^alpha]. Select photometric
    # bins with Gaussian scatter, then normalize each true-redshift shape.
    lens = smail_tomographic_nz(
        z, z0=0.3, alpha=1.5, sigma_z0=0.035, bin_edges=LENS_EDGES,
    )
    source = smail_tomographic_nz(
        z, z0=0.5, alpha=1.5, sigma_z0=0.06, n_equal_bins=4,
    )

    # A cluster has photometric redshift drawn from N(z, [0.006(1+z)]^2).
    # Integrate this Gaussian over each observed cluster redshift bin.
    # Truncate at six widths around the bin edges, as in the DES setup.
    z = np.arange(0.15, 0.721, 0.0005)
    lo, hi = CLUSTER_EDGES[:-1], CLUSTER_EDGES[1:]
    sigma = 0.006*(1 + z[:, None])
    left, right = (lo - z[:, None])/sigma, (hi - z[:, None])/sigma
    phi = np.where(left > 0, ndtr(-left) - ndtr(-right),
                   ndtr(right) - ndtr(left))
    support = ((z[:, None] >= lo - 6*0.006*(1 + lo))
               & (z[:, None] <= hi + 6*0.006*(1 + hi)))
    phi = np.where(support, phi, 0.0)
    # Integrate the absolute selection with the halo abundance and volume.
    cluster = np.column_stack((z, phi))
    return lens, source, cluster


def initialize_catalogs(threads, lens, source, cluster, *, n_probes, covariance=False):
    """Install the chosen mean-model or halo-covariance physics and accuracy."""
    raw = cl.raw
    cl.initialize(n_threads=threads)
    if not covariance:
        # Production data-vector quadrature: CL+GC uses level 1, while
        # CL+3x2pt uses level 2 with finer shear and galaxy-shear integrals.
        raw.init_ntable_lmax(lmax=75000)
        raw.init_accuracy_boost(
            accuracy_boost=1., integration_accuracy=1 if n_probes == 4 else 2,
            integration_accuracy_ss=1. if n_probes == 4 else 4.,
            integration_accuracy_gs=1. if n_probes == 4 else 2.,
            internal_accuracyboost=1.,
        )
        raw.init_nonlimber_accuracy_boost(1.)
        raw.init_nonlimber_zmax(4.)
        raw.init_lmax_nonlimber(lmax=150)
        raw.init_nonlimber_tolerance(gg_tol=0.002, gs_tol=0.01)
        raw.init_lowrank_nonlimber_gg(flag=0, nrank=5, lmax=150)
    raw.init_cosmo_runmode(is_linear=False)
    raw.init_survey_parameters(surveyname="Synthetic DES Y6-like clusters",
                               area=AREA_DEG2, sigma_e=float(SIGMA_E[0]))
    raw.init_probes_cluster(possible_probes="6x2pt_N" if covariance else f"{n_probes}x2pt_N")
    raw.init_binning(ntheta_bins=len(THETA_EDGES)-1,
                     theta_min_arcmin=THETA_EDGES[0],
                     theta_max_arcmin=THETA_EDGES[-1])

    # The analytic tables contain sample positions (Z_MID). The likelihood
    # files store left edges (Z_LOW), which locate the sample at a half-cell
    # offset. Both models use cubic interpolation.
    raw.init_photoz_histogram_akima(enabled=0)
    raw.init_photoz_conventions(interpolation_type=0, zmid_convention=1)
    raw.init_lens_sample_size(len(LENS_DENSITY))
    raw.set_lens_sample(lens)
    raw.init_source_sample_size(len(SOURCE_DENSITY))
    raw.set_source_sample(source)
    raw.init_ntomo_powerspectra()
    raw.init_adopt_limber_gg(int(covariance))
    raw.init_adopt_limber_gs(1)
    raw.init_include_HOD_GX(0)
    raw.init_include_halo_IA(0)
    raw.init_IA(ia_model=0, ia_redshift_evolution=3, ia_code=0)
    raw.init_bias(bias_model=[0, 0, 0, 0 if covariance else 1, 0])

    if covariance:
        install_cosmology(threads, cosmology=COVARIANCE_COSMOLOGY)
    else:
        install_mcmc_cosmology(threads, cosmology=MEAN_COSMOLOGY)

    zero = np.zeros_like(GALAXY_BIAS)
    raw.set_nuisance_bias(B1=GALAXY_BIAS, B2=zero,
                          B_MAG=zero if covariance else GALAXY_MAGNIFICATION,
                          B3nl=zero, BK=zero)
    raw.set_nuisance_clustering_photoz(bias=LENS_SHIFT, stretch=np.ones_like(zero))
    raw.set_nuisance_shear_photoz(bias=SOURCE_SHIFT)
    # NLA has zero fiducial A1 and eta1. Fiducial shear calibration
    # and galaxy-shear point masses are also zero.
    raw.set_nuisance_ia(A1=np.zeros(4), A2=np.zeros(4), B_TA=[1., 0., 0., 0.])
    raw.set_nuisance_shear_calib(M=np.zeros_like(SOURCE_DENSITY))

    # The mean uses the DES volume-only window, scale-dependent selection
    # correction and magnification. The joint covariance uses abundance-
    # weighted windows with zero selection and magnification.
    raw.init_cluster_model(mor_model=0, kernel_mode=int(covariance),
                           selection_model=0 if covariance else 2,
                           ytransform=1, include_ia=0 if covariance else 1,
                           magnification=0. if covariance else -2.)
    raw.init_cluster_hmf_alpha_mode(hmf_alpha_mode=0)
    raw.init_cluster_adopt_limber(adopt_limber_cc=int(covariance),
                                 adopt_limber_cg=int(covariance))
    raw.init_cluster_richness_bins(lambda_min=RICHNESS_EDGES[:-1].copy(),
                                   lambda_max=RICHNESS_EDGES[1:].copy())
    raw.set_cluster_zdist(nofz=cluster,
                          zbin_min=CLUSTER_EDGES[:-1].copy(),
                          zbin_max=CLUSTER_EDGES[1:].copy(),
                          zmid_convention=1)
    raw.init_cluster_pairs(cg_lens_bin=MATCHED_LENS)
    raw.set_nuisance_cluster_mor(MOR=MASS_OBSERVABLE)
    if not covariance:
        raw.set_nuisance_cluster_selection(SEL=SELECTION)


def native_signal(layout, n_probes):
    """Read the same native real-space observables as the MCMC likelihood."""
    if n_probes not in (4, 6):
        raise ValueError(f"n_probes={n_probes!r} must be 4 or 6")
    raw = cl.raw
    nl = len(LENS_DENSITY)
    nr = len(RICHNESS_EDGES)-1
    nc = len(layout["count_positions"])
    ntheta = len(THETA_EDGES)-1
    signal = np.zeros(len(layout["two_point_positions"])+nc)
    positions = layout["two_point_positions"].reshape(-1, ntheta)

    # Wrappers return arrays with angle first, then bin indices. The raw
    # cg and cc tables are uncalibrated: the likelihood applies the cluster
    # selection factor to cg and its square to cc. w_sigma includes the
    # Y transformation, selection and shear calibration already.
    gg = raw.w_gg_tomo()
    selection = raw.get_cluster_selection_factor()
    cg = raw.w_cg_tomo(limber=0)
    cc = raw.w_cc_tomo(limber=0)
    cs = raw.w_sigma_cluster_tomo()
    if n_probes == 6:
        xp, xm = raw.xi_pm_tomo()
        gs = raw.w_gammat_tomo()
    first_source = nl + nc
    end = first_source + len(SOURCE_DENSITY)
    for (kind, i, j), indices in zip(layout["rows"], positions, strict=True):
        # Both examples use the full covariance layout. Optical shear and
        # galaxy-shear rows are removed from the four-probe result below.
        if not (0 <= i < end and 0 <= j < end):
            raise ValueError(f"Field indices outside the catalog in row {(kind, i, j)}")
        if kind == 3 and i < nl and j < nl:
            signal[indices] = gg[:, i, j]
        elif kind == 2 and i < nl and j >= first_source:
            if n_probes == 6:
                signal[indices] = gs[:, i, j-first_source]
        elif kind in (0, 1) and min(i, j) >= first_source:
            if n_probes == 6:
                shear = xp if kind == 0 else xm
                signal[indices] = shear[:, i-first_source, j-first_source]
        elif nl <= i < first_source:
            z, richness = divmod(i-nl, nr)
            if kind == 2 and j >= first_source:
                signal[indices] = cs[:, richness, z, j-first_source]
            elif kind == 3 and j < nl:
                signal[indices] = selection[z]*cg[:, richness, z, j]
            elif kind == 3 and nl <= j < first_source:
                other_z, other_richness = divmod(j-nl, nr)
                if other_z != z:
                    raise ValueError(f"Cluster pair {(i, j)} crosses redshift bins")
                signal[indices] = selection[z]**2*cc[:, richness, other_richness, z]
            else:
                raise ValueError(f"Unexpected cluster row {(kind, i, j)}")
        else:
            raise ValueError(f"Unexpected forecast row {(kind, i, j)}")
    signal[layout["count_positions"]] = raw.N_cluster_tomo().T.ravel()
    return signal


def forecast_settings(cluster):
    """Use the independent production covariance resolution and halo model."""
    # Integrate each radial panel separately. Place boundaries at the
    # cluster bin edges and support edges to resolve the narrow selection.
    support = np.any(cluster[:, 1:] > 0, axis=1)
    survey_edges = cluster[support, 0][[0, -1]]
    z_panels = np.sort(np.r_[1e-5, 0.1, survey_edges, CLUSTER_EDGES,
                             1.0, 1.5, 2.0, 3.2])[::-1]
    return {
        **cov.covariance_accuracy(),
        "cosmology": COVARIANCE_COSMOLOGY,
        "area_deg2": AREA_DEG2,
        "lens_density_arcmin2": LENS_DENSITY,
        "source_density_arcmin2": SOURCE_DENSITY,
        "sigma_e_component": SIGMA_E,
        "bias": GALAXY_BIAS,
        "theta_edges_arcmin": THETA_EDGES,
        "a_edges": 1/(1 + z_panels),
        "lnm_edges": cov.halo_mass_edges(),
        "gaussian": {"nonlimber": True, "rsd": True, "ia": "none"},
        "cg_lens_bin": MATCHED_LENS,
        "excluded_gammat": [],
        "cluster_lnm_bounds": np.log([1e12, 1e16]),  # Msun/h
        "cluster_ytransform": True,
    }


def mean_redshift(table):
    """Mean true redshift of each galaxy distribution on the uniform grid."""
    z, nz = table[:, 0], table[:, 1:]
    return (z[:, None]*nz).sum(axis=0)/nz.sum(axis=0)


def mask_geometry(z):
    """DES mask-generator fiducial geometry, with lengths in Mpc/h."""
    omega_m = MEAN_COSMOLOGY["omegam"]
    omega_gamma = 2.473e-5/(MEAN_COSMOLOGY["H0"]/100)**2

    def hubble(z):
        return np.sqrt(omega_m*(1+z)**3 + omega_gamma*(1+z)**4 +
                       1-omega_m-omega_gamma)

    zfine = np.linspace(0., np.max(z), 20001)
    chi = 2997.92458*cumulative_trapezoid(1/hubble(zfine), x=zfine, initial=0.)
    return np.interp(z, zfine, chi), hubble(z)


def scale_mask(layout, lens, source, cluster):
    """Label all entries and apply the Y6 likelihood's physical scale cuts."""
    nl, ns = lens.shape[1]-1, source.shape[1]-1
    nr = len(RICHNESS_EDGES)-1
    nc = (len(CLUSTER_EDGES)-1)*nr
    # The fixed analysis cuts use the unshifted n(z) and volume-weighted
    # mean redshift for clusters, with the mask generator's fiducial geometry.
    z = cluster[:, 0]
    distance, expansion = mask_geometry(z)
    volume_weight = distance**2/expansion
    volume_nz = np.column_stack((z, cluster[:, 1:]*volume_weight[:, None]))
    zl, zs, zc = map(mean_redshift, (lens, source, volume_nz))
    lens_distance, _ = mask_geometry(zl)
    cluster_distance, _ = mask_geometry(zc)
    # Use the area-weighted theta centers of DES real-space measurements.
    lo, hi = THETA_EDGES[:-1], THETA_EDGES[1:]
    theta = (2/3)*(hi**3 - lo**3)/(hi**2 - lo**2)
    theta_rad = theta*np.pi/10800

    ndata = len(layout["two_point_positions"])+len(layout["count_positions"])
    probe = np.full(ndata, "N", dtype="U12")
    mask = np.ones(ndata, dtype=bool)
    coordinate = np.zeros(ndata)  # counts have no angular coordinate
    bins = np.full((ndata, 2), -1, dtype=int)
    ntheta = len(theta)
    positions = layout["two_point_positions"].reshape(-1, ntheta)
    pairs = list(zip(*np.triu_indices(ns)))
    # Convert an angular separation to a comoving length with chi*theta.
    # The lengths 6, 8, 16 and 2 below are all in Mpc/h.
    # Native forecast field IDs are [galaxies, clusters, sources].
    # Cluster category ID is redshift_bin * nr + richness_bin.
    for (kind, i, j), indices in zip(layout["rows"], positions, strict=True):
        coordinate[indices] = theta
        bins[indices] = (i, j)
        if kind in (0, 1):
            probe[indices] = "xi_plus" if kind == 0 else "xi_minus"
            pair = pairs.index((i-nl-nc, j-nl-nc))
            cut = (XIP_MIN if kind == 0 else XIM_MIN)[pair]
            mask[indices] = theta > cut
        elif kind == 2 and i < nl:
            probe[indices] = "gamma_t_gs"
            mask[indices] = theta_rad*lens_distance[i] > 6
        elif kind == 3 and i < nl:
            probe[indices] = "w_gg"
            mask[indices] = theta_rad*lens_distance[i] > 8
        elif kind == 3 and j < nl:
            probe[indices] = "w_cg"
            redshift = (i-nl)//nr
            mask[indices] = theta_rad*cluster_distance[redshift] > 8
        elif kind == 3:
            probe[indices] = "w_cc"
            redshift = (i-nl)//nr
            mask[indices] = theta_rad*cluster_distance[redshift] > 16
        elif kind == 2:
            # Y combines tangential shear values from this radius out to
            # the largest measured radius, removing sensitivity to the
            # mass profile inside the chosen scale cut.
            probe[indices] = "Y_cs"
            redshift = (i-nl)//nr
            source_bin = j-nl-nc
            behind = zs[source_bin] > CLUSTER_EDGES[redshift+1]
            mask[indices] = behind & (theta_rad*cluster_distance[redshift] > 2)
            # Y at R_max is identically zero and has zero variance.
            mask[indices[-1]] = False
        else:
            raise ValueError(f"Unexpected forecast row {(kind, i, j)}")

    # Counts use one cluster field ID and no second field.
    bins[layout["count_positions"], 0] = nl + np.arange(nc)
    return mask, probe, coordinate, bins


def joint_forecast(threads, n_probes):
    """Compute the likelihood mean and an analytic covariance of its layout."""
    lens, source, cluster = analytic_catalogs()
    nl, ns = lens.shape[1]-1, source.shape[1]-1
    nr, nz = len(RICHNESS_EDGES)-1, len(CLUSTER_EDGES)-1
    nc = nr*nz
    layout = observable_layout(nlens=nl, nsource=ns, ncluster_z=nz,
                               nrichness=nr, cg_lens_bin=MATCHED_LENS,
                               nbin=len(THETA_EDGES)-1)
    mask, probe, theta, bins = scale_mask(layout, lens, source, cluster)

    initialize_catalogs(threads, lens, source, cluster, n_probes=n_probes)
    signal = native_signal(layout, n_probes)

    # Reinitialize at the independent covariance accuracy and supported
    # physical model. The forecast supplies G, SSC and cNG for the same
    # angular observables, bin IDs and Y operator. Selection bias and
    # magnification of the mean have no matching joint halo covariance
    # implementation yet.
    initialize_catalogs(threads, lens, source, cluster,
                        n_probes=n_probes, covariance=True)
    settings = forecast_settings(cluster)

    def progress(stage, elapsed):
        if not stage.startswith("Matter shell"):
            print(f"{stage} in {elapsed:.1f} s (cumulative)", flush=True)

    joint = compute_forecast(interface=cl.raw, settings=settings, progress=progress)
    for key in ("rows", "two_point_positions", "count_positions"):
        np.testing.assert_array_equal(layout[key], joint[key])
    valid = np.zeros(len(signal), dtype=bool)
    valid[joint["valid_indices"]] = True
    if np.any(mask & ~valid):
        raise ValueError("Scale cuts must remove the null Y modes")

    # CL+GC retains the three matched lens bins for w_gg. CL+3x2pt uses all
    # six lens bins and both optical shear observables.
    selected = slice(None)
    covariance_slice = np.s_[:, :]
    if n_probes == 4:
        selected = np.isin(probe, ["w_cg", "w_cc", "Y_cs", "N"])
        selected |= (probe == "w_gg") & np.isin(bins[:, 0], MATCHED_LENS)
        covariance_slice = np.ix_(selected, selected)

    # Save field numbering and physical categories so each entry of
    # the vector and matrices can be traced to its native bin indices.
    return dict(
        signal=signal[selected],
        covariance=joint["total"][covariance_slice],
        gaussian=joint["gaussian"][covariance_slice],
        ssc=joint["ssc"][covariance_slice],
        cng=joint["cng"][covariance_slice],
        mask=mask[selected], probe=probe[selected], theta_arcmin=theta[selected],
        bins=bins[selected], theta_edges_arcmin=THETA_EDGES,
        lens_nz=lens, source_nz=source, cluster_selection=cluster,
        cluster_redshift_edges=CLUSTER_EDGES, richness_edges=RICHNESS_EDGES,
        lens_photoz_edges=LENS_EDGES,
        cluster_mass_observable=MASS_OBSERVABLE,
        cluster_selection_parameters=SELECTION,
        galaxy_magnification=GALAXY_MAGNIFICATION,
        cluster_magnification=-2.,
        lens_photoz_shift=LENS_SHIFT, source_photoz_shift=SOURCE_SHIFT,
        cosmology_parameter=np.array(list(MEAN_COSMOLOGY)),
        cosmology_value=np.array(list(MEAN_COSMOLOGY.values())),
        covariance_cosmology_parameter=np.array(list(COVARIANCE_COSMOLOGY)),
        covariance_cosmology_value=np.array(list(COVARIANCE_COSMOLOGY.values())),
        covariance_cluster_kernel="abundance weighted",
        mean_cluster_kernel="volume only",
        mean_integration_accuracy=1 if n_probes == 4 else 2,
        mean_integration_accuracy_ss=1. if n_probes == 4 else 4.,
        mean_integration_accuracy_gs=1. if n_probes == 4 else 2.,
        mean_lmax=75000, mean_lmax_nonlimber=150,
        covariance_ell_max=settings["ell_max"],
        covariance_nonlimber_lmax=settings["nonlimber_lmax"],
        lens_density_arcmin2=LENS_DENSITY, source_density_arcmin2=SOURCE_DENSITY,
        sigma_e_component=SIGMA_E, linear_galaxy_bias=GALAXY_BIAS,
        area_deg2=AREA_DEG2,
        field_type=np.array(["galaxy"]*nl + ["cluster"]*nc + ["source"]*ns),
        field_redshift_bin=np.r_[np.arange(nl), np.repeat(np.arange(nz), nr),
                                 np.arange(ns)],
        field_richness_bin=np.r_[np.full(nl, -1), np.tile(np.arange(nr), nz),
                                 np.full(ns, -1)],
        cluster_cng_model=joint["settings"]["cluster_cng_model"],
        count_cross_model=joint["settings"]["count_cross_model"],
        omitted_covariance_terms=np.array(joint["settings"]["omitted_terms"] + [
            "massive-neutrino effects",
            "galaxy and cluster magnification",
            "scale-dependent cluster selection correction",
            "volume-only cluster kernels",
        ]),
    )
