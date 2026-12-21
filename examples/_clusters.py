"""Shared physics and scale cuts for the two synthetic DES Y3 cluster examples."""

import numpy as np
from scipy.integrate import trapezoid
from scipy.special import ndtr

import cosmolike_core as cl
from cosmolike_core import covariance as cov
from cosmolike_core.analytic_nz import smail_tomographic_nz
from cosmolike_notebook_utils.covariance.forecast_cluster import compute_forecast

from _common import (
    COSMOLOGY, Y3_LENS_DENSITY, Y3_SOURCE_DENSITY, Y3_SIGMA_E, setup_optical,
)


AREA_DEG2 = 4143.0
THETA_EDGES = np.geomspace(2.5, 250.0, 21)  # arcminutes
LENS_EDGES = np.array([0.2, 0.4, 0.55, 0.7, 0.85])
CLUSTER_EDGES = np.array([0.2, 0.4, 0.55, 0.65])
RICHNESS_EDGES = np.array([20., 30., 45., 60., 500.])
MATCHED_LENS = np.array([0, 1, 2])
LENS_DENSITY = Y3_LENS_DENSITY[:4]  # arcmin^-2
SOURCE_DENSITY = Y3_SOURCE_DENSITY
SIGMA_E = Y3_SIGMA_E  # one ellipticity component per source bin
GALAXY_BIAS = np.array([1.42, 1.66, 1.70, 1.62])
# Lognormal mass-observable parameters in order ln(lambda0), mass slope, scatter,
# redshift slope. These are the values of the DES cluster forecast.
MASS_OBSERVABLE = np.array([4.26, 0.943, 0.15, 0.207])

# The DES Y3 angular cuts in arcminutes, per unordered source pair
# (0,0), (0,1), ... (3,3). These are fixed analysis choices.
XIP_MIN = np.array([2.475, 6.217, 6.217, 4.938, 6.217,
                    6.217, 6.217, 6.217, 6.217, 4.938])
XIM_MIN = np.array([24.75, 62.169, 62.169, 49.383, 62.169,
                    78.266, 78.266, 78.266, 78.266, 62.169])


def analytic_catalogs():
    """Build galaxy n(z) and the absolute cluster assignment probabilities."""
    z = np.linspace(0.005, 3.1, 620)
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
    # Do not normalize phi. The halo abundance times dV/dz times phi is
    # integrated by CosmoLike to predict absolute cluster counts.
    cluster = np.column_stack((z, phi))
    return lens, source, cluster


def initialize_catalogs(threads, lens, source, cluster):
    """Install the samples, nuisance parameters and selected halo model."""
    raw = cl.raw
    setup_optical(threads, "Synthetic DES Y3 clusters", AREA_DEG2,
                  SIGMA_E, lens, source, GALAXY_BIAS, ia_amplitude=0.0)
    raw.init_cluster_probes(N=1, cs=1, cc=1, cg=1)
    raw.init_binning(ntheta_bins=len(THETA_EDGES)-1,
                     theta_min_arcmin=THETA_EDGES[0],
                     theta_max_arcmin=THETA_EDGES[-1])
    # The joint covariance supports the abundance-weighted lognormal MOR
    # model, with no extra environment-dependent selection correction.
    # Enable the Y localization to suppress unresolved inner halo lensing.
    raw.init_cluster_model(mor_model=0, kernel_mode=1, selection_model=0,
                           ytransform=1, include_ia=0, magnification=0.0)
    raw.init_cluster_hmf_alpha_mode(hmf_alpha_mode=0)
    raw.init_cluster_richness_bins(lambda_min=RICHNESS_EDGES[:-1].copy(),
                                   lambda_max=RICHNESS_EDGES[1:].copy())
    raw.set_cluster_zdist(nofz=cluster,
                          zbin_min=CLUSTER_EDGES[:-1].copy(),
                          zbin_max=CLUSTER_EDGES[1:].copy(),
                          zmid_convention=1)
    raw.init_cluster_pairs(cg_lens_bin=MATCHED_LENS)
    raw.set_nuisance_cluster_mor(MOR=MASS_OBSERVABLE)


def forecast_settings(cluster):
    """Use the production default covariance resolution and full halo model."""
    # Integrate each radial panel separately. Place boundaries at the
    # cluster bin edges and support edges to resolve the narrow selection.
    support = np.any(cluster[:, 1:] > 0, axis=1)
    survey_edges = cluster[support, 0][[0, -1]]
    z_panels = np.sort(np.r_[1e-5, 0.1, survey_edges, CLUSTER_EDGES,
                             1.0, 1.5, 2.0, 3.1])[::-1]
    return {
        **cov.covariance_accuracy(),
        "cosmology": COSMOLOGY,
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
    """Mean true redshift of each normalized galaxy distribution."""
    z, nz = table[:, 0], table[:, 1:]
    return trapezoid(z[:, None]*nz, x=z, axis=0)/trapezoid(nz, x=z, axis=0)


def scale_mask(result, lens, source, cluster):
    """Label all entries and select angles and tomography for the analysis."""
    nl, ns = lens.shape[1]-1, source.shape[1]-1
    nr = len(RICHNESS_EDGES)-1
    nc = (len(CLUSTER_EDGES)-1)*nr
    # This example follows the project's volume-weighted mean redshift
    # for cluster scale cuts. dV/dz is proportional to chi^2/E(z).
    z = cluster[:, 0]
    a = 1/(1 + z)
    volume_weight = cl.raw.chi(a)**2/cl.raw.hoverh0(a)
    volume_nz = np.column_stack((z, cluster[:, 1:]*volume_weight[:, None]))
    zl, zs, zc = map(mean_redshift, (lens, source, volume_nz))
    # Convert dimensionless native chi to Mpc/h.
    lens_distance = 2997.92458*cl.raw.chi(1/(1 + zl))
    cluster_distance = 2997.92458*cl.raw.chi(1/(1 + zc))
    # Use the area-weighted theta centers of DES real-space measurements.
    lo, hi = THETA_EDGES[:-1], THETA_EDGES[1:]
    theta = (2/3)*(hi**3 - lo**3)/(hi**2 - lo**2)
    theta_rad = theta*np.pi/10800

    ndata = len(result["joint_signal"])
    probe = np.full(ndata, "N", dtype="U12")
    mask = np.ones(ndata, dtype=bool)
    coordinate = np.zeros(ndata)  # counts have no angular coordinate
    bins = np.full((ndata, 2), -1, dtype=int)
    ntheta = len(theta)
    positions = result["two_point_positions"].reshape(-1, ntheta)
    pairs = list(zip(*np.triu_indices(ns)))
    # Convert an angular separation to a comoving length with chi*theta.
    # The lengths 6, 8, 16 and 2 below are all in Mpc/h.
    # Native forecast field IDs are [galaxies, clusters, sources].
    # Cluster category ID is redshift_bin * nr + richness_bin.
    for (kind, i, j), indices in zip(result["rows"], positions, strict=True):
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
            mask[indices] = (theta_rad*cluster_distance[redshift] > 16) & (theta < 180)
        elif kind == 2:
            # Y combines tangential shear values from this radius out to
            # the largest measured radius, removing sensitivity to the
            # mass profile inside the chosen scale cut.
            probe[indices] = "Y_cs"
            redshift = (i-nl)//nr
            source_bin = j-nl-nc
            behind = zs[source_bin] > CLUSTER_EDGES[redshift+1]
            mask[indices] = behind & (theta_rad*cluster_distance[redshift] > 2)
        else:
            raise ValueError(f"Unexpected forecast row {(kind, i, j)}")

    # Counts use one cluster field ID and no second field.
    bins[result["count_positions"], 0] = nl + np.arange(nc)
    # Y at R_max is identically zero. Remove these rows before any
    # inverse or Cholesky factorization, as required by the Y definition.
    valid = np.zeros(ndata, dtype=bool)
    valid[result["valid_indices"]] = True
    return mask & valid, probe, coordinate, bins


def joint_forecast(threads):
    """Generate all six two-point functions, counts and a separate scale mask."""
    lens, source, cluster = analytic_catalogs()
    initialize_catalogs(threads, lens, source, cluster)
    settings = forecast_settings(cluster)

    def progress(stage, elapsed):
        if not stage.startswith("Matter shell"):
            print(f"{stage} in {elapsed:.1f} s (cumulative)", flush=True)

    # Native projections provide the means and the Gaussian covariance of
    # all field pairs. A common halo-model radial integration adds SSC and
    # connected non-Gaussian terms, with count-count Poisson noise and
    # count-spectrum SSC. Y is applied to the mean and both matrix axes.
    joint = compute_forecast(interface=cl.raw, settings=settings, progress=progress)
    mask, probe, theta, bins = scale_mask(joint, lens, source, cluster)

    # Save the native field numbering and physical category definitions to
    # make each entry of the vector and covariance independently readable.
    nl, ns = lens.shape[1]-1, source.shape[1]-1
    nr, nz = len(RICHNESS_EDGES)-1, len(CLUSTER_EDGES)-1
    nc = nr*nz
    return dict(
        signal=joint["joint_signal"],
        covariance=joint["total"],
        gaussian=joint["gaussian"],
        ssc=joint["ssc"],
        cng=joint["cng"],
        mask=mask, probe=probe, theta_arcmin=theta, bins=bins,
        theta_edges_arcmin=THETA_EDGES,
        lens_nz=lens, source_nz=source, cluster_selection=cluster,
        cluster_redshift_edges=CLUSTER_EDGES, richness_edges=RICHNESS_EDGES,
        lens_photoz_edges=LENS_EDGES,
        cluster_mass_observable=MASS_OBSERVABLE,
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
        omitted_covariance_terms=np.array(joint["settings"]["omitted_terms"]),
    )
