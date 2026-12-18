#ifndef COSMOLIKE_COSMO2D_SCUTS_WRAPPER_CMB_HPP
#define COSMOLIKE_COSMO2D_SCUTS_WRAPPER_CMB_HPP
#include <carma.h>
#include <armadillo>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

namespace cosmolike_interface
{
arma::Mat<double> dlnw_ks_dlnk_tomo_cpp(const double k);
pybind11::array_t<double,pybind11::array::f_style> dlnw_ks_dlnk_tomo_cpp(
    const arma::Col<double> k
  );
double dlnC_ks_dlnk_tomo_limber_cpp(
    const double k,
    const double l,
    const int ni
  );
pybind11::array_t<double,pybind11::array::f_style> dlnC_ks_dlnk_tomo_limber_cpp(
    const arma::Col<double> k,
    const arma::Col<double> l
  );
double RF_w_ks_tomo_cpp(
    const double k,
    const int nt,
    const int ni
  );
pybind11::array_t<double,pybind11::array::f_style> RF_w_ks_tomo_cpp(
    const arma::Col<double> k
  );
double RF_C_ks_tomo_limber_cpp(
    const double k,
    const double l,
    const int ni
  );
pybind11::array_t<double,pybind11::array::f_style> RF_C_ks_tomo_limber_cpp(
    const arma::Col<double> k,
    const arma::Col<double> l
  );
}
#endif
