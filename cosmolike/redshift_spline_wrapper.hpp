#ifndef COSMOLIKE_REDSHIFT_SPLINE_WRAPPER_HPP
#define COSMOLIKE_REDSHIFT_SPLINE_WRAPPER_HPP

#include <armadillo>

namespace cosmolike_interface
{
// Reconstructed, photo-z-shifted densities per unit redshift.
double zdistr_photoz_cpp(double z, int ni);
arma::Col<double> zdistr_photoz_cpp(const arma::Col<double>& z, int ni);
double pf_photoz_cpp(double z, int ni);
arma::Col<double> pf_photoz_cpp(const arma::Col<double>& z, int ni);

// Dimensionless lensing efficiencies at scale factor a.
double g_tomo_cpp(double a, int ni);
arma::Col<double> g_tomo_cpp(const arma::Col<double>& a, int ni);
double g_cmb_cpp(double a);
arma::Col<double> g_cmb_cpp(const arma::Col<double>& a);

// Current sample's mean redshifts, in tomographic bin order.
arma::Col<double> zmean_source_cpp();
arma::Col<double> zmean_lens_cpp();
}
#endif
