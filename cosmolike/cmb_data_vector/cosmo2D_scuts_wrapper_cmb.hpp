#ifndef COSMOLIKE_COSMO2D_SCUTS_WRAPPER_CMB_HPP
#define COSMOLIKE_COSMO2D_SCUTS_WRAPPER_CMB_HPP
#include <carma.h>
#include <armadillo>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

// ---------------------------------------------------------------------------
// Python diagnostics of the CMB-lensing x shear (ks) scale cuts of
// cmb_data_vector/cosmo2D_scuts_cmb.c. Each quantity has an overload at
// one k (a whole batch per call) and an array overload (one batch for
// every k, returned to numpy). Headers in
// cmb_data_vector/cosmo2D_scuts_wrapper_cmb.cpp.
// ---------------------------------------------------------------------------
namespace cosmolike_interface
{
// dlnw_ks/dlnk: (Ntheta, shear_nbin) at one k; (nk, Ntheta, shear_nbin)
arma::Mat<double> dlnw_ks_dlnk_tomo_cpp(const double k);
pybind11::array_t<double,pybind11::array::f_style> dlnw_ks_dlnk_tomo_cpp(
    const arma::Col<double> k
  );

// dlnC_ks/dlnk: one (k, l, ni) entry; (nk, nl, shear_nbin)
double dlnC_ks_dlnk_tomo_limber_cpp(
    const double k, // wavenumber [h/Mpc]
    const double l, // angular multipole
    const int ni    // source redshift bin
  );
pybind11::array_t<double,pybind11::array::f_style> dlnC_ks_dlnk_tomo_limber_cpp(
    const arma::Col<double> k,
    const arma::Col<double> l
  );

// response function of w_ks: one (kmax, nt, ni) entry; (nk, Ntheta, shear_nbin)
double RF_w_ks_tomo_cpp(
    const double k, // wavenumber [h/Mpc]
    const int nt,   // angular-bin index
    const int ni    // source redshift bin
  );
pybind11::array_t<double,pybind11::array::f_style> RF_w_ks_tomo_cpp(
    const arma::Col<double> k
  );

// response function of C_ks: one (kmax, l, ni) entry; (nk, nl, shear_nbin)
double RF_C_ks_tomo_limber_cpp(
    const double k, // wavenumber [h/Mpc]
    const double l, // angular multipole
    const int ni    // source redshift bin
  );
pybind11::array_t<double,pybind11::array::f_style> RF_C_ks_tomo_limber_cpp(
    const arma::Col<double> k,
    const arma::Col<double> l
  );
}
#endif
