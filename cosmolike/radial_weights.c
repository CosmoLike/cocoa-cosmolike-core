#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "log.c/src/log.h"

#include "basics.h"
#include "bias.h"
#include "cosmo3D.h"
#include "redshift_spline.h"
#include "structs.h"

// ---------------------------------------------------------------------------
// Lensing convergence projection kernel for source tomographic bin nz.
//
//   W_kappa(a, nz) = 1.5 * Omega_m * (H0/c)^2 * fK(chi(a))/a * g_tomo(a, nz)
//
// where g_tomo is the cumulative lensing efficiency of the source n(z)
// (see redshift_spline.c). Distances are in c/H0 units, so (H0/c)^2 = 1
// and the code prefactor reduces to 1.5*Omega_m.
//
// Parameters:
//   a  - scale factor, 0 < a < 1
//   fK - comoving angular diameter distance f_K(chi(a)) in c/H0 units
//   nz - source tomographic bin index (0 .. shear_nbin-1)
//
// Returns:
//   convergence kernel value at (a, nz).
// ---------------------------------------------------------------------------
double W_kappa(const double a, const double fK, const int nz) 
{
  if (!(a>0) || !(a<1)) {
    log_fatal("a>0 and a<1 not true");
    exit(1);
  }
  if (nz < 0 || nz > redshift.shear_nbin - 1) {
    log_fatal("invalid bin input ni = %d", nz);
    exit(1);
  }
  return (1.5*cosmology.Omega_m*fK/a) * g_tomo(a, nz);
}

// ---------------------------------------------------------------------------
// Squared-efficiency convergence kernel for source tomographic bin nz.
//
//   W2_kappa(a, nz) = (1.5 * Omega_m * fK(chi(a))/a)^2 * g2_tomo(a, nz)
//
// g2_tomo is the integral of the squared lensing efficiency over the
// source n(z), not the square of the integral, so W2_kappa differs from
// W_kappa^2: both of its lensing factors belong to the same source
// galaxy (see g2_tomo in redshift_spline.c).
//
// Nothing in this library calls W2_kappa, and radial_weights.h does not
// declare it. Distances in c/H0 units.
//
// Parameters:
//   a  - scale factor, 0 < a < 1
//   fK - comoving angular diameter distance f_K(chi(a)) in c/H0 units
//   nz - source tomographic bin index (0 .. shear_nbin-1)
//
// Returns:
//   squared-kernel weight at (a, nz).
// ---------------------------------------------------------------------------
double W2_kappa(double a, double fK, int nz) 
{
  if (!(a>0) || !(a<1)) {
    log_fatal("a>0 and a<1 not true");
    exit(1);
  }
  if (nz < 0 || nz > redshift.shear_nbin - 1) {
    log_fatal("invalid bin input ni = %d", nz);
    exit(1);
  }
  const double tmp = (1.5*cosmology.Omega_m*fK/a);
  return tmp*tmp*g2_tomo(a, nz);
}

// ---------------------------------------------------------------------------
// Magnification convergence kernel for lens tomographic bin nz.
//
//   W_mag(a, nz) = 1.5 * Omega_m * fK(chi(a))/a * g_lens(a, nz)
//
// Same convergence prefactor as W_kappa, with the lensing efficiency
// g_lens integrated over the lens-sample n(z): the magnified galaxies are
// the lenses of bin nz. The magnification bias amplitude (gbmag) is
// applied by the callers, not here. Distances in c/H0 units.
//
// Parameters:
//   a  - scale factor, 0 < a < 1
//   fK - comoving angular diameter distance f_K(chi(a)) in c/H0 units
//   nz - lens tomographic bin index (0 .. clustering_nbin-1)
//
// Returns:
//   magnification kernel value at (a, nz).
// ---------------------------------------------------------------------------
double W_mag(double a, double fK, int nz) 
{
  if (!(a>0) || !(a<1)) {
    log_fatal("a>0 and a<1 not true");
    exit(1);
  }
  if (nz < 0 || nz > redshift.clustering_nbin - 1) {
    log_fatal("invalid bin input ni = %d", nz);
    exit(1);
  }
  return (1.5 * cosmology.Omega_m * fK / a) * g_lens(a, nz);
}

// ---------------------------------------------------------------------------
// Radial galaxy density kernel for lens tomographic bin ni.
//
//   W_gal(a, ni) = n_i(z(a)) * dz/dchi = nz_lens_photoz(1/a - 1, ni) * H/H0
//
// The hoverh0 factor converts the normalized redshift distribution into a
// distribution in comoving distance (chi in c/H0 units gives dz/dchi =
// H(z)/H0). Galaxy bias is applied by the callers, not here.
//
// Parameters:
//   a       - scale factor, 0 < a < 1
//   ni      - lens tomographic bin index (0 .. clustering_nbin-1)
//   hoverh0 - H(a)/H0, supplied by the caller (avoids recomputation)
//
// Returns:
//   n_i(chi(a)), the lens density per unit comoving distance.
// ---------------------------------------------------------------------------
double W_gal(double a, int ni, double hoverh0) {
  if (!(a>0) || !(a<1)) {
    log_fatal("a>0 and a<1 not true"); exit(1);
  }
  if (ni < 0 || ni > redshift.clustering_nbin - 1) {
    log_fatal("invalid bin input ni = %d", ni); exit(1);
  }
  const double z = 1. / a - 1;
  return nz_lens_photoz(z, ni) * hoverh0;
}

// ---------------------------------------------------------------------------
// Radial galaxy density kernel for source tomographic bin ni.
//
//   W_source(a, ni) = n_i(z(a)) * dz/dchi
//                   = nz_source_photoz(1/a - 1, ni) * H/H0
//
// Same construction as W_gal with the source photo-z distribution; it
// enters the intrinsic alignment and source-clustering terms.
//
// Parameters:
//   a       - scale factor, 0 < a < 1
//   ni      - source tomographic bin index (0 .. shear_nbin-1)
//   hoverh0 - H(a)/H0, supplied by the caller (avoids recomputation)
//
// Returns:
//   n_i(chi(a)), the source density per unit comoving distance.
// ---------------------------------------------------------------------------
double W_source(double a, int ni, double hoverh0)
{
  if (!(a>0) || !(a<1)) {
    log_fatal("a>0 and a<1 not true"); exit(1);
  }
  if (ni < 0 || ni > redshift.shear_nbin - 1) {
    log_fatal("invalid bin input ni = %d", ni); exit(1);
  }
  const double z = 1.0 / a - 1.0;
  return nz_source_photoz(z, ni) * hoverh0;
}

// ---------------------------------------------------------------------------
// Logarithmic growth rate at scale factor a.
//
//   f_rsd(a) = f_growth(z = 1/a - 1) = dln D / dln a
//
// Thin wrapper converting a to redshift for the RSD kernel below.
//
// Parameters:
//   a - scale factor, 0 < a < 1
//
// Returns:
//   linear growth rate f(z(a)) (dimensionless).
// ---------------------------------------------------------------------------
double f_rsd(double a) 
{
  if (!(a>0) || !(a<1)) {
    log_fatal("a>0 and a<1 not true"); exit(1);
  }
  const double z = 1.0 / a - 1.0;
  return f_growth(z);
}

// ---------------------------------------------------------------------------
// Linear redshift-space distortion kernel for lens tomographic bin ni.
//
// A radial peculiar velocity shifts a galaxy's apparent redshift, so at
// linear order the observed density gains the Kaiser term f mu^2 delta
// (Kaiser 1987).
//
// Here delta is the matter density contrast, f = dln D/dln a the growth
// rate (D the linear growth factor) and mu the cosine between the
// wavevector and the line of sight.
//
// In the full radial projection the mu^2 becomes -j_l''(k chi), the second
// derivative of the spherical Bessel function with respect to its whole
// argument (k the comoving wavenumber, chi the comoving distance). The
// non-Limber engines keep that exact Bessel-derivative transfer.
//
// W_RSD is the two-point Limber approximation to the same contribution:
// it combines the growth-weighted density f * n_i * H/H0 at the two
// Bessel-peak points below instead of integrating against -j_l''. The
// two evaluations sample the kernel where the approximation needs it -
// they are not a finite-difference derivative of n_i(z).
//
// References: the Limber treatment of the RSD term follows Padmanabhan
// et al. 2007 (arXiv:astro-ph/0605302); the formula below is the Limber
// RSD transfer function of Fang et al. 2020 (arXiv:1911.11947, Sec. 4.1),
// derived from the Bessel recurrence relations.
//
//   W_RSD = (1 + 8*l)/(2*l + 1)^2 * n_i(z(a0)) * (H/H0)(a0) * f_rsd(a0)
//         - 4/(2*l + 3) * sqrt((2*l + 1)/(2*l + 3))
//              * n_i(z(a1)) * (H/H0)(a1) * f_rsd(a1)
//
// with n_i = nz_lens_photoz. The Limber callers pass l = ell + 0.5 (a
// half-integer) and the scale factors of the two Bessel-peak points,
// a0 = a(chi) at chi = l/k and a1 = a(chi') at chi' = (l + 1)/k.
//
// Parameters:
//   l  - multipole argument of the RSD prefactors (callers pass ell + 0.5)
//   a0 - scale factor of the first evaluation point, 0 < a0 < 1
//   a1 - scale factor of the second evaluation point, 0 < a1 < 1
//   ni - lens tomographic bin index (0 .. clustering_nbin-1)
//
// Returns:
//   RSD kernel value.
// ---------------------------------------------------------------------------
double W_RSD(double l, double a0, double a1, int ni) 
{
  if (!(a0>0) || !(a0<1)) {
    log_fatal("a>0 and a<1 not true"); exit(1);
  }
  if (!(a1>0) || !(a1<1)) {
    log_fatal("a>0 and a<1 not true"); exit(1);
  }
  if (ni < 0 || ni > redshift.clustering_nbin - 1) {
    log_fatal("invalid bin input ni = %d", ni); exit(1);
  }
  double w = (1 + 8. * l) / ((2. * l + 1.) * (2. * l + 1.)) *
    nz_lens_photoz(1. / a0 - 1., ni) * hoverh0(a0) * f_rsd(a0);
  
  w -= 4. / (2 * l + 3.) * sqrt((2 * l + 1.) / (2 * l + 3.)) *
    nz_lens_photoz(1./a1 - 1., ni) * hoverh0(a1) * f_rsd(a1);
  
  return w;
}

// ---------------------------------------------------------------------------
// W_RSD with a unit growth rate: the same two-point Limber
// approximation for a density term c mu^2 delta with c = 1 instead of
// the growth rate f. The orientation-dependent selection (gsel in
// bias.c) is such a term; its caller multiplies by A_sel.
//
// Parameters and units as W_RSD.
//
// Returns:
//   the kernel value.
// ---------------------------------------------------------------------------
double W_RSD_unit(double l, double a0, double a1, int ni)
{
  if (!(a0>0) || !(a0<1)) {
    log_fatal("a>0 and a<1 not true"); exit(1);
  }
  if (!(a1>0) || !(a1<1)) {
    log_fatal("a>0 and a<1 not true"); exit(1);
  }
  if (ni < 0 || ni > redshift.clustering_nbin - 1) {
    log_fatal("invalid bin input ni = %d", ni); exit(1);
  }
  double w = (1 + 8. * l) / ((2. * l + 1.) * (2. * l + 1.)) *
    nz_lens_photoz(1. / a0 - 1., ni) * hoverh0(a0);

  w -= 4. / (2 * l + 3.) * sqrt((2 * l + 1.) / (2 * l + 3.)) *
    nz_lens_photoz(1./a1 - 1., ni) * hoverh0(a1);

  return w;
}

// ---------------------------------------------------------------------------
// Compton-y projection kernel (thermal Sunyaev-Zeldovich).
//
//   W_y(a) = sigma_Th / (m_e c^2 * a^2)      (Eq. D9 of arXiv:2005.00009)
//
// evaluated in code units: sigma_Th converted from Mpc^2 to (c/H0)^2 and
// the electron rest energy from MeV to G*(M_solar/h)^2/(c/H0). No range
// check is applied to a.
//
// Conversion constants of the body:
//   - 7.012e-74 Mpc^2 is the Thomson cross section, 6.652e-29 m^2, with
//     1 Mpc = 3.08e22 m (3.0857e22 m gives 6.987e-74);
//   - 0.511 MeV is the electron rest energy m_e c^2;
//   - 5.6131e-38 h converts 1 MeV to G (M_solar/h)^2/(c/H0), the energy
//     unit set by G M_solar^2/Mpc and c/H0 = 2997.92/h Mpc.
//
// Parameters:
//   a - scale factor
//
// Returns:
//   kernel value; units [c/H0]^2 / [G*(M_solar/h)^2/(c/H0)].
// ---------------------------------------------------------------------------
double W_y(double a) // efficiency weight function for Compton-y
{ // sigma_Th /(m_e*c^2) / a^2 , see Eq.D9 of 2005.00009.
  if (!isfinite(a) || a <= 0) {
    log_fatal("Invalid scale factor %g for W_y", a);
    exit(1);
  }
  // c/H0 in Mpc (coverH0 is in Mpc/h)
  const double real_coverH0 = cosmology.coverH0 / cosmology.h0;

  // Thomson cross section, from Mpc^2 to (c/H0)^2
  const double sigma_Th = 7.012e-74 / (real_coverH0*real_coverH0);

  // electron rest energy, from MeV to [G(M_solar/h)^2/(c/H0)]
  const double E_e = 0.511*cosmology.h0*5.6131e-38;

  // dim = [comoving L]^2 / [Energy],
  // units = [c/H0]^2 / [G(M_solar/h)^2/(c/H0)]
  return sigma_Th/(E_e*a*a);
}
