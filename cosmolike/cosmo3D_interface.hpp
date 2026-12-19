#pragma once

#include <span>

namespace cosmolike_interface
{
// The setters below copy Cobaya's tables into the C struct cosmology and
// bump cosmology.random when a value changed. The tables keep the units
// they arrive in (Mpc/h, h/Mpc, (Mpc/h)^3); the cosmo3D.c readers return
// c/H0 units.
//
// Ownership: each std::span views the caller's array (for example a
// NumPy column from cosmology_column, generic_interface.hpp) only during
// the call. The setters copy what they keep into the C tables, which own
// their memory until the next install or reset_cosmology_struct.

// true selects the linear P(k) in Pdelta, false the nonlinear one
void init_cosmo_runmode(const bool is_linear);

// omega_nu_h2 = omega_nu h^2 of the massive neutrinos (CAMB's omnuh2);
// the default 0 keeps a three-argument caller compiling
void set_cosmological_parameters(
    const double omega_matter,      // present total matter fraction
    const double omega_baryon,      // present baryon fraction
    const double hubble,            // H0 [km/s/Mpc]
    const double omega_nu_h2 = 0.0  // massive-neutrino density times h^2
  );

// comoving distance table chi(z): both columns have the same length
// (at least 5 nodes)
void set_distances(
    std::span<const double> io_z,  // redshift nodes
    std::span<const double> io_chi // chi(z) in Mpc/h
  );

// growth table G(z), with D = G*a (at least 5 nodes)
void set_growth(
    std::span<const double> io_z, // redshift nodes
    std::span<const double> io_G  // G(z), dimensionless
  );

// linear P(k, z): io_lnP(i*nz + j) = ln P(k_i, z_j), P in (Mpc/h)^3; the
// log10 k axis must be uniform
void set_linear_power_spectrum(
    std::span<const double> io_log10k, // log10 of k in h/Mpc, nk nodes
    std::span<const double> io_z,      // redshift grid [nz]
    std::span<const double> io_lnP     // nk*nz values, z index fastest
  );

// ln P_cb (cold dark matter + baryons) on the grid of the linear P(k);
// call after set_linear_power_spectrum. Same layout and units. An empty
// io_lnP removes the P_cb table.
void set_linear_power_spectrum_cb(
    std::span<const double> io_log10k, // log10 wavenumber [h/Mpc], nk nodes
    std::span<const double> io_z,      // redshift grid [nz]
    std::span<const double> io_lnP     // ln P [(Mpc/h)^3], z varies fastest
  );

// nonlinear P(k, z): same layout and units as set_linear_power_spectrum
void set_non_linear_power_spectrum(
    std::span<const double> io_log10k, // log10 wavenumber [h/Mpc], nk nodes
    std::span<const double> io_z,      // redshift grid [nz]
    std::span<const double> io_lnP     // ln P [(Mpc/h)^3], z varies fastest
  );

// Rescale the Gaussian variance and inverse-variance grids from their
// sizes at the first call of this setup. The caller bumps Ntable.random
// afterwards.
void apply_cosmo3D_accuracy_boost(const double accuracy_boost);

} // namespace cosmolike_interface
