"""The two Roman examples share a survey and differ in how they bin scales."""

import numpy as np
from scipy.integrate import trapezoid

import cosmolike_core as cl
from cosmolike_notebook_utils.covariance.forecast import compute_forecast

from _common import COSMOLOGY, setup_optical


AREA_DEG2 = 2415.0
DENSITY = 41.3   # galaxies per square arcminute in each parent catalog
SIGMA_E = 0.30   # rms ellipticity per component
BIAS = np.array([1.18, 1.40, 1.55, 1.71, 1.90, 2.15, 2.52, 2.44])
NBIN = len(BIAS)


def roman_sample(z0, alpha, scatter):
    """Split an analytic galaxy population into eight equal photo-z bins."""
    # True redshifts are the centers of 0.01-wide bins from 0 to 4.
    # The Smail parent is proportional to z^2 exp[-(z/z0)^alpha].
    # Scattering photo-z by scatter*(1+z) makes neighboring bins overlap.
    return cl.analytic_nz.smail_tomographic_nz(
        np.arange(0.005, 4.0, 0.01), z0=z0, alpha=alpha, sigma_z0=scatter,
        n_equal_bins=NBIN,
    )


def forecast(threads, nz, space, excluded_pairs, **binning):
    """Project the mean and G + SSC + cNG with the same measurement bins."""
    # The two catalogs have the same analytic shape, with independent
    # positional shot noise and ellipticity noise. No intrinsic alignments.
    accuracy = cl.covariance.covariance_accuracy(nonlimber_accuracyboost=2)
    tables = setup_optical(
        threads, "Synthetic Roman", AREA_DEG2, SIGMA_E, nz, nz, BIAS,
        ia_amplitude=0., power_refinement=accuracy["power_refinement"],
    )

    # Remove the specified lens-source pairs only from the measured list.
    # Their cross-spectra still enter the covariance of the retained pairs.
    # The Gaussian term and mean include non-Limber corrections to galaxy
    # spectra. The halo terms use the Limber approximation and linear bias.
    redshifts = np.array([4.0, 2.0, 1.5, 1.0, 0.7, 0.4, 0.2, 1.e-5])
    settings = dict(
        **accuracy, **binning,
        cosmology=COSMOLOGY, area_deg2=AREA_DEG2, bias=BIAS,
        lens_density_arcmin2=np.full(NBIN, DENSITY / NBIN),
        source_density_arcmin2=np.full(NBIN, DENSITY / NBIN),
        sigma_e_component=np.full(NBIN, SIGMA_E),
        excluded_gammat=excluded_pairs,
        a_edges=1.0 / (1.0 + redshifts),
        lnm_edges=cl.covariance.halo_mass_edges(),
        gaussian=dict(nonlimber=True, ia="none", rsd=False),
    )
    print("Projecting the signal and Gaussian, SSC and cNG terms", flush=True)
    result = compute_forecast(interface=cl.raw, settings=settings, space=space)
    return result, tables


def lens_distances(nz, tables):
    """Angular diameter distance at the mean redshift of each lens bin."""
    # Each n_i(z) integrates to one. CAMB's chi table is in comoving Mpc/h.
    z = nz[:, 0]
    mean_z = trapezoid(z[:, None] * nz[:, 1:], z, axis=0)
    chi = np.interp(mean_z, tables["z_1D"], tables["chi"])
    return chi / (1.0 + mean_z)


def measurements(result, nz, labels):
    """Expand one row per field pair into one label per data-vector entry."""
    # Angular scale runs fastest. In the native layout the first eight
    # field IDs are lenses and the next eight are sources. Subtract the
    # offset for sources to give both catalogs bin numbers 0 through 7.
    pairs = np.repeat(result["rows"], len(result["coordinate"]), axis=0)
    fields = pairs[:, 1:]
    bins = np.where(fields < NBIN, fields, fields - NBIN)
    return dict(
        signal=result["signal"].ravel(), covariance=result["total"],
        gaussian=result["gaussian"], ssc=result["ssc"], cng=result["cng"],
        probe=np.asarray(labels)[pairs[:, 0]], bins=bins,
        lens_nz=nz, source_nz=nz, area_deg2=AREA_DEG2, linear_galaxy_bias=BIAS,
        lens_density_arcmin2=np.full(NBIN, DENSITY / NBIN),
        source_density_arcmin2=np.full(NBIN, DENSITY / NBIN),
        sigma_e_component=np.full(NBIN, SIGMA_E),
    )
