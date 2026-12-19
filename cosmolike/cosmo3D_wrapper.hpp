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

// linear growth factor D(a), D(1) = 1
double growfac_cpp(const double a);

// linear matter power spectrum P_lin(k, a); k in (c/H0)^-1 units, result
// in (c/H0)^3 units
double p_lin_cpp(const double k, const double a);

// matter power spectrum of the run mode (nonlinear unless the run mode is
// "linear"; the 2-halo term of p_gm/p_gg uses it); units as p_lin_cpp
double Pdelta_cpp(const double k, const double a);

// linear variance sigma_field^2(M, a), dimensionless; M in M_sun/h,
// field = HALO_FIELD_MATTER (0, total matter) or HALO_FIELD_CB (1, cold
// dark matter + baryons)
double compute_sigma2(const double M, const double a, const int field);

}  // namespace cosmolike_interface
#endif
