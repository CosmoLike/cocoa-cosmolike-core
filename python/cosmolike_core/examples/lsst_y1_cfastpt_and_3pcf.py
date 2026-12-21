"""C-FAST-PT, halo-model and lensing three-point demonstration.

Run with python -m cosmolike_core.examples.lsst_y1_cfastpt_and_3pcf.
Requires the optional CAMB dependency and the native BiHalofit extension.
The analytic LSST Y1 redshift samples are shared with the Fourier example.
This example prepares a full native matter-bispectrum grid and evaluates
one source-bin triplet, so it can take time and memory.
"""

import argparse

import numpy as np

from cosmolike_core import raw
from cosmolike_core.theory.bihalofit.model import BiHalofitProducer, bispectrum_axes, fit_redshifts
from cosmolike_core.examples.lsst_y1_fourier_cl_and_fisher import FIDUCIAL_COSMOLOGY, setup_lsst_y1_analytic


# The distance and power wrappers use c/H0 units. The BiHalofit model
# uses k in h/Mpc, P in (Mpc/h)^3, and distances in Mpc/h.
C_OVER_H0 = 2997.92458


def cfastpt_and_halo():
    """Return native FAST-PT tables and representative halo diagnostics."""
    ia = raw.get_cfastpt_IA_table()
    bias = raw.get_cfastpt_bias_table()
    a = 1.0 / 1.3
    kh = np.geomspace(0.01, 10.0, 40)
    k = kh * C_OVER_H0
    masses = np.geomspace(1e11, 1e15, 40)
    variance = np.asarray(raw.sigma2_field(masses, a, 1)).ravel()
    nu = 1.686 / np.sqrt(variance)
    mass = 1e13
    concentration = raw.conc(mass, a)

    # The built-in Coupon et al. example occupations are illustrative;
    # this is a separate halo-model diagnostic, not a fitted LSST HOD.
    for bin_index in range(5):
        raw.set_HOD(bin_index)
    return {
        "ia_table": ia,
        "bias_table": bias,
        "k_hmpc": kh,
        "p_linear": np.asarray(raw.p_lin(k, a)).ravel() * C_OVER_H0**3,
        "p_nonlinear": np.asarray(raw.Pdelta(k, a)).ravel() * C_OVER_H0**3,
        "mass_msun_h": masses,
        "sigma2_cb": variance,
        "fnu": np.asarray(raw.fnu(nu, a)).ravel(),
        "halo_bias": np.asarray(raw.hb1nu(nu, a)).ravel(),
        "nfw": np.asarray(raw.u_nfw_c(concentration, k, mass, a)).ravel(),
        "p_gm": np.asarray(raw.p_gm(k, a, 0)).ravel() * C_OVER_H0**3,
        "p_gg": np.asarray(raw.p_gg(k, a, 0, 0)).ravel() * C_OVER_H0**3,
        "baryon_ratio": np.asarray(raw.baryon_ratio(k, a)).ravel(),
    }


def make_threepcf_model(source_nz, camb_tables, n_threads=None):
    """Build a native BiHalofit baseline and an owning notebook model."""
    k = 10.0 ** camb_tables["log10k_2D"]
    z_power = np.asarray(camb_tables["z_2D"])
    # Include the entire analytic source support in the background model.
    last = np.searchsorted(z_power, source_nz[-1, 0], side="right") + 1
    z = z_power[:last]
    a = 1.0 / (1.0 + z)
    linear0 = np.exp(np.asarray(camb_tables["lnP_linear"]).reshape(k.size, -1)[:, 0])
    nonlinear = np.exp(
        np.asarray(camb_tables["lnP_nonlinear"]).reshape(k.size, -1)[:, :last].T
    )
    chi = np.asarray(raw.chi(a)).ravel() * C_OVER_H0
    dz_dchi = np.asarray(raw.hoverh0(a)).ravel() / C_OVER_H0
    growth = np.asarray(raw.growfac(a)).ravel()
    omega_m = FIDUCIAL_COSMOLOGY["omegam"]
    # The fiducial has massless neutrinos, so the pressureless matter
    # density scales as (1+z)^3 with the CAMB expansion history.
    omega_m_z = omega_m * (1.0 + z)**3 / (dz_dchi * C_OVER_H0)**2

    # Use the same linear-power amplitude and the core variance fit
    # quantities, with the producer's standard 33 fit nodes.
    fit_z = fit_redshifts(z[-1])
    fit_values = np.array([
        raw.bihalofit_background(1.0 / (1.0 + redshift)) for redshift in fit_z
    ])
    sigma8 = fit_values[0, 2]
    producer = BiHalofitProducer(
        **bispectrum_axes(z[-1]), use_native_table=True, omp_threads=n_threads,
    )
    baseline = producer.prepare(
        tables={
            "k": k, "p_linear0": linear0, "z": z, "growth": growth,
            "omega_m_z": omega_m_z, "ns": FIDUCIAL_COSMOLOGY["ns"],
            "sigma8": sigma8,
        },
        variance={
            "z": fit_z, "rnl": fit_values[:, 0], "neff": fit_values[:, 1],
            "sigma8": fit_values[:, 2],
        },
    )
    if baseline["metadata"]["table_builder"] != "native":
        raise RuntimeError("The native BiHalofit extension is required")
    model = raw.threepcf.notebook.PhysicsModelWithBispectrum(
        k=k, p_linear0=linear0, z=z, p_nonlinear=nonlinear,
        chi=chi, dz_dchi=dz_dchi, growth=growth, sources=source_nz[:, 1:].T,
        source_z=source_nz[:, 0], omega_m=omega_m, sigma8=sigma8,
        omega_m_z=baseline["background_omega_m_z"], baseline=baseline["native"],
        los_zmin=0.005, nlos=129, kernel_nz=401, table_boost=8,
    )
    return model


def run_lsst_y1_threepcf(n_threads=4):
    """Evaluate a projected bispectrum, natural components and aperture mean."""
    _, source_nz, camb_tables = setup_lsst_y1_analytic(
        FIDUCIAL_COSMOLOGY, use_nonlimber_gg=False, n_threads=n_threads,
        # Use the standard CAMB sampling. The Fourier Fisher example
        # inserts extra k nodes for its connected covariance cancellation.
        # The 3PCF physics table already has its own boost of eight.
        power_refinement=1,
    )
    diagnostics = cfastpt_and_halo()
    print("C-FAST-PT IA table:", sorted(diagnostics["ia_table"]), flush=True)
    print("C-FAST-PT bias table:", sorted(diagnostics["bias_table"]), flush=True)
    for name in ("p_linear", "p_nonlinear", "sigma2_cb", "fnu", "halo_bias",
                 "nfw", "p_gm", "p_gg", "baryon_ratio"):
        print(f"{name}: {diagnostics[name][0]:.8g}", flush=True)

    model = make_threepcf_model(source_nz, camb_tables, n_threads=n_threads)
    ia = {"a1": 0.5}
    bins = np.array([4, 4, 4], dtype=np.int32)
    matter = model.matter_notebook(np.array([[0.1, 0.1, 0.1]]), np.array([0.5]))
    projected = model.projected_notebook(
        np.array([[100.0, 100.0, 100.0]]), bins, ia
    )

    # Evaluate the standard native projected interpolation grid and two
    # FFTLog observables for one ordered source triplet. The requested
    # side bins use radians, and the geometry and weights share a grid.
    ell = np.geomspace(0.1, 1e5, 512)
    grid = model.projection_grid_notebook(bins, parameters=ia)
    multipoles = grid.multipoles_notebook(ell)
    theta_full = 1.0 / ell[::-1]
    arcmin = np.pi / (180.0 * 60.0)
    indices = np.flatnonzero((theta_full >= 0.5*arcmin) & (theta_full <= 80*arcmin))
    phi_count = 63
    dphi = np.pi / phi_count
    phi = (np.arange(phi_count) + 0.5) * dphi
    dlnt = np.log(ell[1] / ell[0])
    filters = np.array([[10.0, 10.0, 10.0]]) * arcmin

    notebook = raw.threepcf.notebook
    plan = notebook.TransformPlan(
        ell, phi, indices, lmax=20, mmax=20, dlnt=dlnt, dphi=dphi,
        convention="treecorr",
    )
    real, imag = notebook.natural_components(plan, multipoles)
    theta_representative = plan.theta * np.exp(0.5 * dlnt)
    wr, wi = notebook.aperture_weights(
        theta_representative, theta_representative, phi, dlnt, dphi, filters,
    )
    aperture = notebook.aperture_from_grid(plan, grid, wr, wi)
    for name, value in (
        ("BiHalofit B_m(0.1, 0.1, 0.1; z=0.5)", matter),
        ("Projected B_EEE(100, 100, 100)", projected),
        ("Natural components (real)", real),
        ("Natural components (imaginary)", imag),
        ("10 arcmin finite-bin aperture moment", aperture),
    ):
        if not np.all(np.isfinite(value)):
            raise RuntimeError(f"Nonfinite {name}")
        print(f"{name}: {np.asarray(value).ravel()[0]:.8g}")
    return diagnostics, matter, projected, real, imag, aperture


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=4)
    arguments = parser.parse_args()
    run_lsst_y1_threepcf(arguments.threads)
