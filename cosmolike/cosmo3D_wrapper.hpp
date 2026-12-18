#ifndef COSMOLIKE_COSMO3D_WRAPPER_HPP
#define COSMOLIKE_COSMO3D_WRAPPER_HPP
#include <carma.h>
#include <armadillo>
#include <pybind11/pytypes.h>

namespace cosmolike_interface
{
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// HALO-MODEL INPUTS FROM cosmo3D.c (the reference values of the unit
// tests' large-scale limits)
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// linear growth factor D(a), D(1) = 1
double growfac_cpp(const double a);

// linear matter power spectrum
double p_lin_cpp(const double k, const double a);

// nonlinear matter power spectrum (the 2-halo term of p_gm/p_gg uses it)
double Pdelta_cpp(const double k, const double a);

double compute_sigma2(const double M, const double a, const int field);

}  // namespace cosmolike_interface
#endif
