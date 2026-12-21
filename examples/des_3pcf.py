"""Synthetic DES-like tomographic third-order aperture-mass prediction.

Four analytic source samples, a DES-sized survey area, and four aperture
radii define a vector of 80 third moments. A native BiHalofit bispectrum
supplies the lensing mean using the finite side-angle-side triangle
selection and numerical settings of the DES likelihood. The example
produces the data vector and its plots.

Run with python examples/des_3pcf.py after installing cosmolike-core[camb].
"""

from itertools import combinations_with_replacement

import numpy as np

import cosmolike_core as cl
from cosmolike_core.analytic_nz import smail_tomographic_nz
from cosmolike_core.theory.bihalofit.model import (
    BiHalofitProducer, bispectrum_axes,
)
from cosmolike_core.theory.bihalofit.variance import ReferenceVariance

from _common import (
    MCMC_COSMOLOGY, Y3_SIGMA_E, Y3_SOURCE_DENSITY, run_example,
)


NSOURCE = 4
AREA_DEG2 = 4143.0
RADII_ARCMIN = np.array([7.0, 14.0, 25.0, 40.0])
ARCMIN_TO_RAD = np.pi / (180.0 * 60.0)

# Pure gravitational lensing with zero IA and feedback.
PARAMETERS = {"power_mode": 2}


# Numerical settings from DES 3PCF's likelihood/joint_shear.yaml and
# mcmc/EXAMPLE_EMUL2_MCMC3.yaml. Use CAMB in this standalone example.
DES_COSMOLOGY = dict(MCMC_COSMOLOGY, tau=0.0697186)
ZMAX = 3.1
POWER_NZ = 125
POWER_NK = 256
SOURCE_NZ = 9601
SAS_EDGES_ARCMIN = np.geomspace(0.5, 80.0, 21)
SAS_LOWER_CUT_ARCMIN = 8.0
PHI_BINS = 63
MAP_LMAX = 20
MAP_MMAX = 20
PROJECTION_SETTINGS = dict(
    ell_min=0.001, ell_max=300000.0, epmu=0.0001,
    nr=32, nu=24, nv=24, np=32, npu_log=24, npu_linear=24,
    nell=64, npsi_log=32, npsi_linear=32, nmu_log=32, nmu_linear=32,
    lmax=MAP_LMAX, reference_mode=False, table_boost=2,
    multipole_boost=2, npsi=80, nshape=160, shape_stretch=10.1062201,
    signed_baseline=1, residual_scaling=1, psi_scale=0.02,
    prepare_multipoles=1,
)


def make_des_model(source_nz, threads):
    """Build the DES MCMC physics tables directly from a single CAMB run."""
    import camb

    # Match the DES likelihood's P(k,z) and background sampling before
    # the model's internal table refinement. CAMB supplies the power
    # rather than the MCMC emulator, including the massive neutrino.
    cosmology = DES_COSMOLOGY
    h = cosmology["H0"] / 100.0
    z = np.linspace(0.0, ZMAX, POWER_NZ)
    k = np.geomspace(1.0e-5, 1.0e3, POWER_NK)  # h/Mpc
    k_physical = k * h
    omnuh2 = cosmology["mnu"] * (3.046 / 3.0)**0.75 / 94.0708
    pars = camb.set_params(
        H0=cosmology["H0"], ombh2=cosmology["omegab"] * h**2,
        omch2=(cosmology["omegam"] - cosmology["omegab"]) * h**2 - omnuh2,
        mnu=cosmology["mnu"], omk=0.0, tau=cosmology["tau"],
        As=cosmology["As_1e9"] * 1.0e-9, ns=cosmology["ns"],
        w=cosmology["w"], wa=cosmology["wa"], dark_energy_model="ppf",
        halofit_version="mead2020", AccuracyBoost=1.0,
        num_massive_neutrinos=1, nnu=3.046, standard_neutrino_neff=3.046,
        neutrino_hierarchy="degenerate", accurate_massive_neutrino_transfers=False,
        bbn_predictor="PRIMAT_Yp_DH_ErrorMC_2021.dat", WantCls=False,
        lAccuracyBoost=1.0, lSampleBoost=1.0, DoLateRadTruncation=True,
    )
    pars.set_matter_power(redshifts=z, kmax=5.0, k_per_logint=0, silent=True)
    pars.NonLinear = camb.model.NonLinear_both
    results = camb.get_results(pars)
    # Read total-matter power. The likelihood extrapolates the CAMB
    # interpolator to 1.01 times the largest requested physical k.
    options = dict(var1="delta_tot", var2="delta_tot", hubble_units=False,
                   k_hunit=False, extrap_kmax=1.01 * k_physical[-1])
    linear = results.get_matter_power_interpolator(nonlinear=False, **options)
    nonlinear = results.get_matter_power_interpolator(nonlinear=True, **options)
    p_linear0 = linear.P(0.0, k_physical) * h**3
    p_nonlinear = nonlinear.P(z, k_physical) * h**3
    growth_power = linear.P(z, 0.05)  # growth_k, in 1/Mpc
    growth = np.sqrt(growth_power / growth_power[0])
    chi = results.comoving_radial_distance(z) * h  # Mpc/h
    dz_dchi = results.hubble_parameter(z) / (299792.458 * h)
    omega_m_z = sum(results.get_Omega(species, z) for species in ("baryon", "cdm", "nu"))
    sigma8 = results.get_sigma8_0()

    # The project uses the local BiHalofit variance fit, including its
    # scalar normalization for the reference finite-k sigma8 integral.
    # Keep the resulting normalized linear spectrum and fit anchors in
    # the model while the nonlinear spectrum remains the CAMB prediction.
    fit_settings = dict(fit_nz=33, table_boost=8, source_readers=False,
                        variance_nodes=1000, slope_nodes=2000, radius_rtol=1.0e-5)
    tables = dict(k=k, p_linear0=p_linear0, z=z, growth=growth,
                  omega_m_z=omega_m_z, ns=cosmology["ns"], sigma8=sigma8)
    variance, normalization, _ = ReferenceVariance().prepare(tables, **fit_settings)
    tables["p_linear0"] = p_linear0 * normalization
    print("Building the native DES BiHalofit table", flush=True)
    producer = BiHalofitProducer(
        **bispectrum_axes(ZMAX), use_native_table=True, omp_threads=threads,
    )
    baseline = producer.prepare(tables=tables, variance=variance, **fit_settings)
    if baseline["metadata"]["table_builder"] != "native":
        raise RuntimeError("This example requires the native BiHalofit table builder")
    model = cl.raw.threepcf.notebook.PhysicsModelWithBispectrum(
        k=k, p_linear0=tables["p_linear0"], z=z, p_nonlinear=p_nonlinear,
        chi=chi, dz_dchi=dz_dchi, growth=growth,
        sources=source_nz[:, 1:].T, source_z=source_nz[:, 0],
        omega_m=float(omega_m_z[0]), sigma8=sigma8,
        omega_m_z=omega_m_z, baseline=baseline["native"],
        los_zmin=0.005, nlos=129, kernel_nz=401, table_boost=8,
        source_readers=False,
    )
    return model, dict(
        power_z=z, power_k_hmpc=k,
        bihalofit_grid_shape=np.array([baseline["native"][axis].size
                                      for axis in ("z", "logk", "logu", "v")]),
    )


def finite_sas_mean(model, triplets):
    """Project the finite side-angle-side triangle estimator of DES Y3."""
    threepcf = cl.raw.threepcf
    notebook = threepcf.notebook
    # Apply the same cut as the DES likelihood to the lower edges of
    # the two measured triangle sides. Their third side follows from
    # the opening angle. Keep every one of the four aperture radii.
    lower = SAS_EDGES_ARCMIN[:-1]
    theta = lower[lower >= SAS_LOWER_CUT_ARCMIN] * ARCMIN_TO_RAD
    dlnt = np.log(SAS_EDGES_ARCMIN[1] / SAS_EDGES_ARCMIN[0])
    dphi = np.pi / PHI_BINS
    phi = (np.arange(PHI_BINS) + 0.5) * dphi
    ell, indices = threepcf.aligned_fft_grid(theta, dlnt, 0.01, 100000.0, 512)
    # The standalone notebook bindings expose the same transform and
    # projection kernels as the DES likelihood. Build the plan and its
    # weights explicitly using the likelihood's geometric representative.
    plan = notebook.TransformPlan(
        ell, phi, indices, lmax=MAP_LMAX, mmax=MAP_MMAX,
        dlnt=dlnt, window=False, npsi=200, padding=0,
        projection="centroid", ordered_legs=True,
    )
    sides = theta * np.exp(0.5 * dlnt)
    filters = np.repeat((RADII_ARCMIN * ARCMIN_TO_RAD)[:, None], 3, axis=1)
    wr, wi = notebook.aperture_weights(sides, sides, phi, dlnt, dphi, filters)
    settings = threepcf.accuracy_projection_settings(
        accuracy=threepcf.init_3pcf_accuracy(), baseline=PROJECTION_SETTINGS,
    )
    # Prepare all twenty ordered source triplets in one batch, sharing
    # the physical triangle and line-of-sight work. Zero IA and
    # calibration offsets define the illustrative gravity-only mean.
    print("Projecting DES finite-SAS aperture moments", flush=True)
    grids = model.projection_grids_notebook(triplets, parameters=PARAMETERS,
                                            settings=settings)
    signal = np.concatenate([plan.aperture_from_grid(grid, wr, wi) for grid in grids])
    return signal, dict(fft_ell=ell, phi=phi, sas_theta_lower_arcmin=theta/ARCMIN_TO_RAD)


def compute(threads=4):
    """Return the finite-SAS prediction using DES MCMC numerical settings."""
    source_nz = smail_tomographic_nz(
        np.linspace(0.0, ZMAX, SOURCE_NZ), z0=0.48, alpha=1.5,
        sigma_z0=0.05, n_equal_bins=NSOURCE,
    )
    cl.initialize(n_threads=threads)
    model, physics_grids = make_des_model(source_nz, threads)
    triplets = np.array(list(combinations_with_replacement(range(NSOURCE), 3)), dtype=np.int32)
    bins = np.repeat(triplets, RADII_ARCMIN.size, axis=0)
    theta_arcmin = np.tile(RADII_ARCMIN, triplets.shape[0])
    signal, transform_grids = finite_sas_mean(model, triplets)
    if signal.shape != theta_arcmin.shape or not np.isfinite(signal).all():
        raise ValueError("Invalid DES finite-SAS prediction")
    # All eighty DES Map3 rows survive. The triangle selection was
    # performed inside the projection rather than by rejecting radii.
    return dict(
        signal=signal, mask=np.ones(signal.size, dtype=bool),
        probe=np.full(signal.size, "Map3"), bins=bins, theta_arcmin=theta_arcmin,
        source_nz=source_nz, source_density_arcmin2=Y3_SOURCE_DENSITY,
        sigma_e_component=Y3_SIGMA_E, area_deg2=AREA_DEG2,
        aperture_estimator="finite_sas", sas_edges_arcmin=SAS_EDGES_ARCMIN,
        sas_side_keep=SAS_EDGES_ARCMIN[:-1] >= SAS_LOWER_CUT_ARCMIN,
        cosmology_parameter=np.array(list(DES_COSMOLOGY)),
        cosmology_value=np.array(list(DES_COSMOLOGY.values())),
        **physics_grids, **transform_grids,
    )


if __name__ == "__main__":
    run_example(compute, __doc__)
