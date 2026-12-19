#ifndef COSMOLIKE_COSMO2D_WRAPPER_CMB_HPP
#define COSMOLIKE_COSMO2D_WRAPPER_CMB_HPP
#include <carma.h>
#include <armadillo>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

// ---------------------------------------------------------------------------
// Python diagnostics of the CMB-lensing Limber correlations and spectra
// of cmb_data_vector/cosmo2D_cmb.c. Headers in
// cmb_data_vector/cosmo2D_wrapper_cmb.cpp.
// ---------------------------------------------------------------------------
namespace cosmolike_interface
{
// w_ks at every angular and source bin: (Ntheta, shear_nbin)
arma::Mat<double> w_ks_tomo_cpp();

// C_l^gk: one (l, ni) entry; (nell, clustering_nbin) at many l
double C_gk_tomo_limber_cpp(
    const double l, // angular multipole
    const int ni    // galaxy lens bin
  );
arma::Mat<double> C_gk_tomo_limber_cpp(
    const arma::Col<double> l
  );

// C_l^ks: one (l, ni) entry; (nell, shear_nbin) at many l
double C_ks_tomo_limber_cpp(
    const double l, // angular multipole
    const int ni    // source redshift bin
  );
arma::Mat<double> C_ks_tomo_limber_cpp(
    const arma::Col<double> l
  );

// C_l^kk: one value at one l; one value per l at many l
double C_kk_limber_cpp(
    const double l
  );
arma::Col<double> C_kk_limber_cpp(
    const arma::Col<double> l
  );
}
#endif
