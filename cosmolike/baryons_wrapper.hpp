#ifndef COSMOLIKE_BARYONS_WRAPPER_HPP
#define COSMOLIKE_BARYONS_WRAPPER_HPP

#include <armadillo>

namespace cosmolike_interface
{
// P_hydro / P_DMO at wavenumber k [(c/H0)^-1] and scale factor a.
// For two vector axes, the returned matrix has shape (len(k), len(a)).
double baryon_ratio_cpp(double k, double a);
arma::Col<double> baryon_ratio_cpp(const arma::Col<double>& k, double a);
arma::Col<double> baryon_ratio_cpp(double k, const arma::Col<double>& a);
arma::Mat<double> baryon_ratio_cpp(const arma::Col<double>& k, const arma::Col<double>& a);
}
#endif
