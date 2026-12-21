#ifndef COSMOLIKE_COSMO3D_WRAPPER_HPP
#define COSMOLIKE_COSMO3D_WRAPPER_HPP

#include <armadillo>
#include <tuple>

namespace cosmolike_interface
{
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// HALO-MODEL INPUTS FROM cosmo3D.c (the reference values of the unit
// tests' large-scale limits)
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// Each reader exits on a missing table or an input outside k > 0,
// 0 < a <= 1 (headers in cosmo3D_wrapper.cpp).

// linear growth factor D(a), D(1) = 1
double growfac_cpp(const double a);

// linear matter power P_lin(k, a): k in (c/H0)^-1, result in (c/H0)^3
double p_lin_cpp(
    const double k, // wavenumber [(c/H0)^-1]
    const double a  // scale factor, 0 < a <= 1
  );

// matter power spectrum of the run mode (nonlinear unless the run mode is
// "linear"; the 2-halo term of p_gm/p_gg uses it); units as p_lin_cpp
double Pdelta_cpp(
    const double k, // wavenumber [(c/H0)^-1]
    const double a  // scale factor, 0 < a <= 1
  );


// Vector diagnostics, retaining the scalar names used by survey interfaces.
arma::Col<double> growfac_vec_cpp(const arma::Col<double>& a);
arma::Col<double> p_lin_vec_cpp(const arma::Col<double>& k, double a);
arma::Col<double> Pdelta_vec_cpp(const arma::Col<double>& k, double a);

// Distances in c/H0 units; hoverh0 is dimensionless.
double chi_cpp(double a);
arma::Col<double> chi_cpp(const arma::Col<double>& a);
double a_chi_cpp(double distance);
arma::Col<double> a_chi_cpp(const arma::Col<double>& distance);
double f_K_cpp(double distance);
arma::Col<double> f_K_cpp(const arma::Col<double>& distance);
double hoverh0_cpp(double a);
arma::Col<double> hoverh0_cpp(const arma::Col<double>& a);

// Dimensionless variances: M in M_sun/h, R in Mpc/h.
// field 0 is total matter, field 1 is cold matter (cb).
double sigma2_field_cpp(double M, double a, int field);
arma::Col<double> sigma2_field_cpp(const arma::Col<double>& M, double a, int field);
double sigma2_gauss_cpp(double R, double a);
arma::Col<double> sigma2_gauss_cpp(const arma::Col<double>& R, double a);

// R_NL [Mpc/h], effective spectral index, and sigma8 at a.
std::tuple<double, double, double> bihalofit_background_cpp(double a);

}  // namespace cosmolike_interface
#endif
