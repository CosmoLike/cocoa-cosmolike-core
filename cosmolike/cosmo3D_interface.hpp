#pragma once

#include <carma.h>
#include <armadillo>

namespace cosmolike_interface
{
void init_ntable_nm_internal(const int nm_internal);

void init_cosmo_runmode(const bool is_linear);

// omega_nu_h2 = omega_nu h^2 of the massive neutrinos (CAMB's omnuh2);
// the default 0 keeps a three-argument caller compiling
void set_cosmological_parameters(
    const double omega_matter,
    const double omega_baryon,
    const double hubble,
    const double omega_nu_h2 = 0.0
  );

void set_distances(
    arma::Col<double> io_z,
    arma::Col<double> io_chi
  );

void set_growth(
    arma::Col<double> io_z,
    arma::Col<double> io_G
  );

void set_linear_power_spectrum(
    arma::Col<double> io_log10k,
    arma::Col<double> io_z,
    arma::Col<double> io_lnP
  );

// ln P_cb (cold dark matter + baryons) on the grid of the linear P(k);
// call after set_linear_power_spectrum
void set_linear_power_spectrum_cb(
    arma::Col<double> io_log10k,
    arma::Col<double> io_z,
    arma::Col<double> io_lnP
  );

void clear_linear_power_spectrum_cb();

void set_non_linear_power_spectrum(
    arma::Col<double> io_log10k,
    arma::Col<double> io_z,
    arma::Col<double> io_lnP
  );

// Rescale the Gaussian variance and inverse-variance grids.
void apply_cosmo3D_accuracy_boost(const double accuracy_boost);
void reset_cosmo3D_accuracy_baseline();

} // namespace cosmolike_interface
