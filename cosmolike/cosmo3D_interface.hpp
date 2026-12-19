#pragma once

#include <carma.h>
#include <armadillo>

namespace cosmolike_interface
{
// The setters below copy Cobaya's tables into the C struct cosmology and
// bump cosmology.random when a value changed. The tables keep the units
// they arrive in (Mpc/h, h/Mpc, (Mpc/h)^3); the cosmo3D.c readers return
// c/H0 units.

// true selects the linear P(k) in Pdelta, false the nonlinear one
void init_cosmo_runmode(const bool is_linear);

// omega_nu_h2 = omega_nu h^2 of the massive neutrinos (CAMB's omnuh2);
// the default 0 keeps a three-argument caller compiling
void set_cosmological_parameters(
    const double omega_matter, // Omega_m today, massive neutrinos included
    const double omega_baryon, // Omega_b today (0 = not provided)
    const double hubble,       // H0 in km/s/Mpc
    const double omega_nu_h2 = 0.0
  );

// comoving distance table chi(z): both columns have the same length
// (at least 5 nodes)
void set_distances(
    arma::Col<double> io_z,  // redshift nodes
    arma::Col<double> io_chi // chi(z) in Mpc/h
  );

// growth table G(z), with D = G*a (at least 5 nodes)
void set_growth(
    arma::Col<double> io_z, // redshift nodes
    arma::Col<double> io_G  // G(z), dimensionless
  );

// linear P(k, z): io_lnP(i*nz + j) = ln P(k_i, z_j), P in (Mpc/h)^3; the
// log10 k axis must be uniform
void set_linear_power_spectrum(
    arma::Col<double> io_log10k, // log10 of k in h/Mpc, nk nodes
    arma::Col<double> io_z,      // redshift nodes, nz nodes
    arma::Col<double> io_lnP     // nk*nz values, z index fastest
  );

// ln P_cb (cold dark matter + baryons) on the grid of the linear P(k);
// call after set_linear_power_spectrum. Same layout and units.
void set_linear_power_spectrum_cb(
    arma::Col<double> io_log10k,
    arma::Col<double> io_z,
    arma::Col<double> io_lnP
  );

// remove the P_cb table; for a caller without a cb spectrum
void clear_linear_power_spectrum_cb();

// nonlinear P(k, z): same layout and units as set_linear_power_spectrum
void set_non_linear_power_spectrum(
    arma::Col<double> io_log10k,
    arma::Col<double> io_z,
    arma::Col<double> io_lnP
  );

// Rescale the Gaussian variance and inverse-variance grids. The caller
// bumps Ntable.random afterwards (finalize_accuracy_boost).
void apply_cosmo3D_accuracy_boost(const double accuracy_boost);

// forget the unboosted grid sizes, so the next boost captures them again
void reset_cosmo3D_accuracy_baseline();

} // namespace cosmolike_interface
