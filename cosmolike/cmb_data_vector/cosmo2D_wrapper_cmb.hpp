#ifndef COSMOLIKE_COSMO2D_WRAPPER_CMB_HPP
#define COSMOLIKE_COSMO2D_WRAPPER_CMB_HPP
#include <carma.h>
#include <armadillo>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

namespace cosmolike_interface
{
arma::Mat<double> w_ks_tomo_cpp();
double C_gk_tomo_limber_cpp(
    const double l,
    const int ni
  );
arma::Mat<double> C_gk_tomo_limber_cpp(
    const arma::Col<double> l
  );
double C_ks_tomo_limber_cpp(
    const double l,
    const int ni
  );
arma::Mat<double> C_ks_tomo_limber_cpp(
    const arma::Col<double> l
  );
double C_kk_limber_cpp(
    const double l
  );
arma::Col<double> C_kk_limber_cpp(
    const arma::Col<double> l
  );
}
#endif
