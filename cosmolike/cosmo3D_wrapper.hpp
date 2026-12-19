#ifndef COSMOLIKE_COSMO3D_WRAPPER_HPP
#define COSMOLIKE_COSMO3D_WRAPPER_HPP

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

}  // namespace cosmolike_interface
#endif
