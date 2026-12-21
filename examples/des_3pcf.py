"""Synthetic DES-like tomographic third-order aperture-mass measurement.

Four analytic source samples, a DES-sized survey area, and four aperture
radii define a vector of 80 third moments. A native BiHalofit bispectrum
supplies the lensing mean. The disconnected Gaussian covariance is computed
from the lensing cross-spectra, shape noise, and a circular center window.
This is a Gaussian approximation to the scatter of a non-Gaussian signal,
so the connected non-Gaussian covariance terms are omitted.
We keep the full compensated-Gaussian aperture estimator throughout, so the
mean and covariance describe the same observable. The released DES Y3
triangle selection is a different estimator.

Run with python examples/des_3pcf.py after installing cosmolike-core[camb].
"""

from itertools import combinations_with_replacement

import numpy as np
from numpy.polynomial.legendre import leggauss

import cosmolike_core as cl
from cosmolike_core.analytic_nz import smail_tomographic_nz
from cosmolike_core.theory.bihalofit.model import (
    BiHalofitProducer, bispectrum_axes, fit_redshifts,
)

from _common import (
    COSMOLOGY, Y3_SIGMA_E, Y3_SOURCE_DENSITY, install_cosmology, run_example,
)


NSOURCE = 4
AREA_DEG2 = 4143.0
RADII_ARCMIN = np.array([7.0, 14.0, 25.0, 40.0])
MIN_RADIUS_ARCMIN = 14.0
ARCMIN_TO_RAD = np.pi / (180.0 * 60.0)
C_OVER_H0 = 2997.92458  # Mpc/h

# Pure gravitational lensing. Use the tabulated nonlinear P(k,z) for the
# power spectrum entering the covariance, with zero IA and feedback.
PARAMETERS = {"power_mode": 2}


def make_model(source_nz, tables, threads):
    """Prepare BiHalofit from CAMB and construct the owning lensing model."""
    k = 10.0 ** tables["log10k_2D"]  # h/Mpc
    z_power = np.asarray(tables["z_2D"])
    # Cover the complete source redshift support in the model.
    last = np.searchsorted(z_power, source_nz[-1, 0], side="right") + 1
    z = z_power[:last]
    a = 1.0 / (1.0 + z)
    linear0 = np.exp(np.asarray(tables["lnP_linear"]).reshape(k.size, -1)[:, 0])
    nonlinear = np.exp(
        np.asarray(tables["lnP_nonlinear"]).reshape(k.size, -1)[:, :last].T
    )  # [z, k], (Mpc/h)^3

    # The raw core returns dimensionless background distances. Convert
    # to Mpc/h and dz/dchi in h/Mpc for the 3PCF physics interface.
    chi = np.asarray(cl.raw.chi(a)).ravel() * C_OVER_H0
    dz_dchi = np.asarray(cl.raw.hoverh0(a)).ravel() / C_OVER_H0
    growth = np.asarray(cl.raw.growfac(a)).ravel()
    omega_m = COSMOLOGY["omegam"]
    # For the massless-neutrino cosmology, rho_m scales as (1+z)^3.
    omega_m_z = omega_m * (1.0 + z)**3 / (dz_dchi * C_OVER_H0)**2

    # BiHalofit needs the nonlinear radius and local spectral slope as
    # well as sigma8 at each fit redshift. The raw core computes these
    # from the installed linear spectrum. Use its standard fit/grid nodes.
    fit_z = fit_redshifts(z[-1])
    fit = np.array([
        cl.raw.bihalofit_background(1.0 / (1.0 + redshift)) for redshift in fit_z
    ])
    sigma8 = fit[0, 2]
    producer = BiHalofitProducer(
        **bispectrum_axes(z[-1]), use_native_table=True, omp_threads=threads,
    )
    baseline = producer.prepare(
        tables={
            "k": k, "p_linear0": linear0, "z": z, "growth": growth,
            "omega_m_z": omega_m_z, "ns": COSMOLOGY["ns"], "sigma8": sigma8,
        },
        variance={"z": fit_z, "rnl": fit[:, 0], "neff": fit[:, 1], "sigma8": fit[:, 2]},
    )
    if baseline["metadata"]["table_builder"] != "native":
        raise RuntimeError("This example requires the native BiHalofit table builder")

    # The model owns the physical tables and lensing kernels for all
    # four source samples. It remains valid independently of raw state.
    return cl.raw.threepcf.notebook.PhysicsModelWithBispectrum(
        k=k, p_linear0=linear0, z=z, p_nonlinear=nonlinear,
        chi=chi, dz_dchi=dz_dchi, growth=growth,
        sources=source_nz[:, 1:].T, source_z=source_nz[:, 0],
        omega_m=omega_m, sigma8=sigma8,
        omega_m_z=baseline["background_omega_m_z"], baseline=baseline["native"],
        los_zmin=0.005, nlos=129, kernel_nz=401, table_boost=8,
    )


def aperture_mean(model, triplets, ell_count=64, phi_count=32):
    """Integrate the projected BiHalofit bispectrum over Fourier triangles."""
    # Integrate d ell on log-spaced bins. The filter is
    # U_R(ell) = (ell R)^2 exp[-(ell R)^2 / 2] / 2.
    # The native contraction supplies the ell1*ell2/(2*pi)^3 measure,
    # evaluates the third leg by triangle closure, and applies U_R to
    # all three legs. Use equal radii on every leg of a triplet.
    edges = np.geomspace(5.0, 6000.0, ell_count + 1)
    ell = np.sqrt(edges[:-1] * edges[1:])
    dell = np.diff(edges)
    # The integrand is unchanged by phi -> 2*pi-phi. Integrate half
    # the circle with a Gauss-Legendre rule and double its weights.
    x, w = leggauss(phi_count)
    phi = 0.5 * np.pi * (x + 1.0)
    dphi = np.pi * w
    filters = np.repeat((RADII_ARCMIN * ARCMIN_TO_RAD)[:, None], 3, axis=1)
    return np.concatenate([
        model.aperture_full_notebook(
            ell, dell, phi, dphi, filters, bins, parameters=PARAMETERS,
        ) for bins in triplets
    ])


def aperture_covariance(model, bins, radius_index, ell_step=1.0, radial_count=640):
    """Compute all fifteen Gaussian Wick pairings for each row pair."""
    notebook = cl.raw.threepcf.notebook
    # The low-level notebook kernels accept an array of filtered fields.
    # Each field label identifies one source bin and one aperture radius.
    # Build the lensing C_ell matrix once for all source-bin pairs. A fine
    # linear multipole quadrature resolves J0(ell*r) out to the survey
    # diameter. The exponential filters suppress the upper endpoint.
    ell = np.arange(0.5 * ell_step, 5000.0, ell_step)
    dell = np.full_like(ell, ell_step)
    power = np.empty((NSOURCE, NSOURCE, ell.size))
    for i, j in combinations_with_replacement(range(NSOURCE), 2):
        power[i, j] = model.nla_power_notebook(ell, [i, j], parameters=PARAMETERS)
        power[j, i] = power[i, j]

    # Disjoint photometric bins have independent white shape noise.
    # Convert the galaxy density from arcmin^-2 to sr^-1. The same
    # shape noise is present at different radii of a given source bin.
    for i in range(NSOURCE):
        density_sr = Y3_SOURCE_DENSITY[i] / ARCMIN_TO_RAD**2
        power[i, i] += Y3_SIGMA_E[i]**2 / density_sr

    field_bin = np.tile(np.arange(NSOURCE), RADII_ARCMIN.size)
    field_radius = np.repeat(RADII_ARCMIN * ARCMIN_TO_RAD, NSOURCE)
    x = (field_radius[:, None] * ell[None, :])**2
    filters = 0.5 * x * np.exp(-0.5 * x)
    field_power = power[field_bin[:, None], field_bin[None, :], :]

    # A uniform circular center window of area A has radius sqrt(A/pi).
    # The normalized overlap density of two shifted circles is
    # g(r)=2/(pi*A) [acos(t)-t*sqrt(1-t^2)], t=r/(2*survey_radius).
    # Multiplication by 2*pi*r*dr integrates over center separations.
    area = AREA_DEG2 * (np.pi / 180.0)**2
    diameter = 2.0 * np.sqrt(area / np.pi)
    edges = np.r_[0.0, np.geomspace(1.0e-6, diameter, radial_count + 1)]
    radius = 0.5 * (edges[1:] + edges[:-1])
    t = radius / diameter
    overlap = 2.0 / (np.pi * area) * (np.arccos(t) - t * np.sqrt(1.0 - t**2))
    radial_weights = 2.0 * np.pi * radius * np.diff(edges) * overlap

    # The native pair integral evaluates
    # K_ab(r) = integral d ell ell/(2*pi) U_a(ell) U_b(ell) C_ab(ell) J0(ell*r).
    # The Gaussian six-field moment comprises six all-cross and nine
    # one-cross pairings. The latter also need K(0). This covariance is
    # for raw aperture-map products, averaged over the circular window.
    pair = notebook.filtered_pair(
        ell, dell, np.r_[0.0, radius], filters, field_power,
    )
    triplet_fields = bins + radius_index[:, None] * NSOURCE
    return notebook.gaussian_aperture_covariance(
        triplet_fields, pair[:, :, 1:], pair[:, :, 0], radial_weights,
    )


def compute(threads=4):
    """Return the complete pre-cut signal, covariance and scale mask."""
    # Smail n(z) proportional to z^2 exp[-(z/0.48)^1.5], with Gaussian
    # photometric errors sigma_z=0.05(1+z). Split by equal expected
    # photometric counts and normalize each true-redshift distribution.
    source_nz = smail_tomographic_nz(
        np.linspace(0.005, 2.8, 560), z0=0.48, alpha=1.5,
        sigma_z0=0.05, n_equal_bins=NSOURCE,
    )
    cl.initialize(n_threads=threads)
    cl.raw.init_cosmo_runmode(is_linear=False)
    # The 3PCF model refines the CAMB table internally by a factor of
    # eight, so provide the standard CAMB table to it.
    tables = install_cosmology(threads, power_refinement=1)
    print("Building the native BiHalofit bispectrum table", flush=True)
    model = make_model(source_nz, tables, threads)

    # A sorted triplet is unique for equal filter radii. There are 20
    # combinations with replacement of four source bins and three legs.
    # Within each triplet, the radius varies fastest in the data vector.
    triplets = np.array(list(combinations_with_replacement(range(NSOURCE), 3)))
    bins = np.repeat(triplets, RADII_ARCMIN.size, axis=0)
    radius_index = np.tile(np.arange(RADII_ARCMIN.size), triplets.shape[0])
    theta_arcmin = RADII_ARCMIN[radius_index]
    print("Projecting third-order aperture moments", flush=True)
    signal = aperture_mean(model, triplets)
    print("Integrating the Gaussian aperture covariance", flush=True)
    covariance = aperture_covariance(model, bins, radius_index)

    # Discard the smallest aperture radius, since small angular scales
    # are more sensitive to uncertain nonlinear matter physics. This
    # illustrative radius cut is inspired by the DES 3PCF analysis.
    mask = theta_arcmin >= MIN_RADIUS_ARCMIN
    return dict(
        signal=signal, covariance=covariance, mask=mask,
        probe=np.full(signal.size, "Map3"), bins=bins, theta_arcmin=theta_arcmin,
        source_nz=source_nz, source_density_arcmin2=Y3_SOURCE_DENSITY,
        sigma_e_component=Y3_SIGMA_E, area_deg2=AREA_DEG2,
    )


if __name__ == "__main__":
    run_example(compute, __doc__)
