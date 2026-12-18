#include <string>
#include <vector>
#include <numeric>
#include <algorithm>
#include <iostream>
#include <fstream>
#include <stdio.h>
#include <cmath>
#include <stdexcept>
#include <array>
#include <random>
#include <variant>
#include <cmath>

// SPDLOG
#define SPDLOG_ACTIVE_LEVEL SPDLOG_LEVEL_DEBUG
#include <spdlog/spdlog.h>
#include <spdlog/sinks/basic_file_sink.h>
#include <spdlog/cfg/env.h>

// ARMADILLO LIB AND PYBIND WRAPPER (CARMA)
#include <carma.h>
#include <armadillo>

// Python Binding
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>
#include <pybind11/pytypes.h>
namespace py = pybind11;

// cosmolike
#include "cosmolike/basics.h"
#include "cosmolike/cosmo3D.h"
#include "cosmolike/halo_model/halo.h"
#include "cosmolike/redshift_spline.h"
#include "cosmolike/structs.h"
#include "cosmolike/generic_interface.hpp"
#include "cosmolike/halo_model/halo_wrapper.hpp"

// ---------------------------------------------------------------------------
// Pybind wrappers of the halo model (halo.c). The header
// (halo_wrapper.hpp) documents the call chain, the units and the
// warm-up once; each function below says which C function it calls and
// what comes back.
//
// Conventions shared by every wrapper here:
//
//   scalar overload = one C call, one number back
//   array overload  = the same C call in a serial loop over the k array,
//                     one number per k, returned as arma::Col<double>
//   bad input       = spdlog::critical + exit(1), the same way the C
//                     code itself fails (a bad bin or k <= 0 would
//                     otherwise index a table out of bounds or take
//                     log(0))
//
// carma converts at the pybind11 boundary: a numpy array handed to an
// arma::Col<double> parameter arrives as an armadillo column (a copy),
// and a returned arma::Col<double> reaches Python as a numpy array of
// shape (n, 1) - np.ravel gives the flat (n,) array.
// ---------------------------------------------------------------------------
namespace cosmolike_interface
{

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// INPUT CHECKS (PRIVATE)
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Abort unless ni names a lens (clustering) tomographic bin.
//
// The HOD tables are indexed [ni][...], so a bin outside
// [0, clustering_nbin) would read unrelated memory rather than fail.
//
// Parameters:
//   fname - name of the calling wrapper, for the message
//   ni    - lens bin to check
//
// Returns:
//   nothing; an invalid bin aborts (spdlog::critical + exit)
// ---------------------------------------------------------------------------
static void check_lens_bin(const char* fname, const int ni)
{
  if (ni < 0 || ni > redshift.clustering_nbin - 1) {
    spdlog::critical("{}: invalid bin input ni = {} (clustering_nbin = {})",
                     fname, ni, redshift.clustering_nbin);
    exit(1);
  }
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// PEAK-BACKGROUND SPLIT KERNELS (Tinker et al. 2010) AND CONCENTRATION
//
// The halo model labels a halo of mass M by its peak height
//
//   nu = delta_c / sigma(M, a),   sigma(M, a) = sqrt(sigma2(M,a))
//
// (delta_c = 1.686 the collapse threshold, sigma the rms linear cb
// density fluctuation at a in a sphere holding mass M). Rare, massive
// halos have nu >> 1. In this variable the Tinker et al. 2010 fits (the
// defaults) are nearly universal:
//
//   f(nu) dnu = fraction of all matter in halos with peak height in
//               [nu, nu + dnu]            (Eqs. 8-12, Table 4)
//   b(nu)     = linear bias of those halos (Eq. 6, Table 2)
//
// and the mass function follows as dn/dlnM = (rho_cb/M) f(nu) nu
// dln nu/dln M - which is where dlognudlogm enters.
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Halo bias b(nu) of the peak-background split: Tinker et al. 2010 Eq. 6
// with the Table 2 coefficients at Delta = 200 (the default), or Sheth,
// Mo & Tormen 2001 Eq. 8.
//
// Calls halo.c hb1nu (fit selected by like.halo_model[1]). A closed form,
// no table.
//
// Parameters:
//   nu - peak height delta_c/sigma(M, a)
//   a  - scale factor (the Delta = 200 fit does not evolve; kept for the
//        halo.c signature)
//
// Returns:
//   b(nu), dimensionless
// ---------------------------------------------------------------------------
double hb1nu_cpp(
    const double nu,  // peak height
    const double a    // scale factor
  )
{
  return hb1nu(nu, a);
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Multiplicity function f(nu) of the Tinker et al. 2010 mass function
// (the default), Eqs. 8-12 with the Table 4 parameters at Delta = 200;
// the redshift evolution of the parameters is frozen beyond z = 3, as
// the paper recommends (its simulations span 0 <= z <= 2.5). The
// amplitude alpha of f(nu) is set at every a by Eq. 7 of the paper,
// int b f dnu = 1 over all nu (matter is unbiased with respect to
// itself). HMF_TINKER_2008 evaluates Tinker et al. 2008 instead, with
// that paper's own amplitude and no table.
//
// Calls halo.c fnu (fit selected by like.halo_model[0]): a closed form
// in nu whose alpha is read from a table in a (halo.c tinker_alpha,
// rebuilt when like.halo_model[0..1] or Ntable.random change).
//
// Parameters:
//   nu - peak height delta_c/sigma(M, a)
//   a  - scale factor, 0 < a < 1 (halo.c aborts otherwise)
//
// Returns:
//   f(nu), dimensionless (per unit nu)
// ---------------------------------------------------------------------------
double fnu_cpp(
    const double nu,  // peak height
    const double a    // scale factor
  )
{
  return fnu(nu, a);
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Halo concentration c = r_Delta/r_s at Delta = 200 times the mean
// matter density. The default is Bhattacharya et al. 2013 Table 2,
//
//   c = 9.0 nu^-0.29 D^1.15,   nu = delta_c/sigma_cb(m,a),
//
// with D = sigma_cb(m,a)/sigma_cb(m,1) read from the cached sigma2(m,a)
// table of cosmo3D.c; CONCENTRATION_DUFFY_2008 gives Duffy et al. 2008,
// c = 10.14 (m/2e12)^-0.081 a^1.01, with no sigma2 read.
//
// Calls halo.c conc (fit selected by like.halo_model[2]).
//
// Parameters:
//   m         - halo mass in M_sun/h
//   a         - scale factor
//
// Returns:
//   c(m), dimensionless
// ---------------------------------------------------------------------------
double conc_cpp(
    const double m,          // halo mass in M_sun/h
    const double a          // scale factor
  )
{
  return conc(m, a);
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Logarithmic slope d ln nu / d ln M of the peak height.
//
// Massive neutrinos give mass-dependent growth, so the cb slope must
// be evaluated at the requested scale factor:
//
//   d ln nu/d ln M = -(1/2) d ln sigma2(M,a)/d ln M at fixed a
//
// Calls halo.c dlognudlogm, which reads the FFTLog slope table by
// bilinear interpolation in ln M and a. The mass grid contains
// Ntable.N_M[NODES_DENSE] nodes between limits.halo_m's endpoints, with
// additional lower-mass nodes at the same spacing for the covariance tail.
//
// Parameters:
//   M - halo mass in M_sun/h
//   a - scale factor at which the mass slope is evaluated
//
// Returns:
//   d ln nu/d ln M at fixed a, dimensionless
// ---------------------------------------------------------------------------
double dlognudlogm_cpp(
    const double M,  // halo mass in M_sun/h
    const double a   // scale factor
  )
{
  return dlognudlogm(M, a);
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Share of the halo-bias consistency relation that the tabulated mass
// range covers:
//
//   bias_norm(a) = int_{nu(M_min)}^{nu(M_max)} b(nu) f(nu) dnu
//
// with M_min, M_max = limits.halo_m[RANGE_MIN], limits.halo_m[RANGE_MAX].
// Over all nu the integral is 1 by construction for the default mass
// function: the amplitude alpha of f(nu) is set at every a by Tinker et
// al. 2010 Eq. 7, int b f dnu = 1 (matter is unbiased with respect to
// itself; halo.c tinker_alpha). Over the tabulated mass range it is
// below 1, 0.83 at z = 0 and 0.72 at z = 1 with the defaults, because
// the light halos under M_min hold a sizable share of the matter. The
// HMx 2-halo matter integral runs over the tabulated range and adds
// the missing 1 - bias_norm(a) back as halos of mass exactly M_min,
// the additive correction of Mead et al. 2020 (2005.00009 App. A), so
// that P_2h -> P_lin as k -> 0 with the mass function left as fitted.
//
// Calls halo.c bias_norm: a cached table on Ntable.N_a nodes in a over
// [limits.a_min, 0.9999999], filled by one threaded Gauss-Legendre pass
// and read by linear interpolation (constant extrapolation past the
// last node).
//
// Parameters:
//   a - scale factor
//
// Returns:
//   bias_norm(a), dimensionless
// ---------------------------------------------------------------------------
double bias_norm_cpp(
    const double a   // scale factor
  )
{
  return bias_norm(a);
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// HALO PROFILES
//
// A profile enters the halo model through its Fourier transform
// normalized by the enclosed mass, u(k|m): u -> 1 as k -> 0 (on scales
// much larger than the halo it is a point mass) and u falls off once
// k r_Delta/c ~ 1 (the halo is resolved).
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Fourier transform of the NFW density profile truncated at r_Delta,
// normalized to 1 at k = 0 (Cooray & Sheth 2002, analytic form in the
// sine and cosine integrals Si, Ci):
//
//   r_Delta = (3 m/(4 pi Delta rho_m))^(1/3)   (Delta = 200)
//   x       = k r_Delta/c                      (k times the scale radius)
//
// Calls halo.c u_nfw_c: a cached table in ln t of the smooth auxiliary
// functions f, g of Si, Ci (Ntable.halo_nfw_n nodes), built once and
// rebuilt only when Ntable changes.
//
// Parameters:
//   c - concentration r_Delta/r_s
//   k - wavenumber in (c/H0)^-1
//   m - halo mass in M_sun/h
//   a - scale factor (unused by the NFW form; kept for the halo.c
//       signature)
//
// Returns:
//   u(k|m), dimensionless; equals 1 at k = 0
// ---------------------------------------------------------------------------
double u_nfw_c_cpp(
    const double c,   // concentration
    const double k,   // wavenumber in (c/H0)^-1
    const double m,   // halo mass in M_sun/h
    const double a    // scale factor
  )
{
  return u_nfw_c(c, k, m, a);
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// HOD INTEGRALS
//
// The halo occupation distribution (Zehavi et al. 2011 form) gives the
// mean number of galaxies of lens bin ni in a halo of mass M,
//
//   <N|M> = f_c N_c(M) + N_s(M)   (centrals + satellites)
//
// with the six parameters nuisance.hod[ni][0..5] = {lg M_min, sigma_lgM,
// lg M_1, lg M_0, alpha, f_c}. Each quantity below integrates a weight
// times <N|M> over the mass function dn/dlnM, from
// 10^(nuisance.hod[ni][0] - 2) to limits.halo_m[RANGE_MAX] in M_sun/h:
//
//   ngal  = int dlnM dn/dlnM <N|M>                 (number density)
//   bgal  = int dlnM dn/dlnM <N|M> b(M) / ngal     (mean galaxy bias)
//
// halo.c aborts on a bin whose lg M_min lies outside [10, 16]. The
// ngal/bgal tables build all bins at once, so table reads (ngal, bgal,
// p_gm, p_gg) need every lens bin set first.
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Galaxy number density of lens bin ni.
//
// Calls halo.c ngal: a cached table over (bin, a) on Ntable.N_a nodes in
// a across the whole lens redshift range, rebuilt when the cosmology,
// the numerical settings (Ntable.random), the HOD
// (nuisance.random_galaxy_bias), the lens n(z), the lens photo-z or the
// source n(z) change (the source edge bounds the magnification a
// range); 0 outside that range.
//
// Parameters:
//   ni - lens bin
//   a  - scale factor
//
// Returns:
//   ngal in (c/H0)^-3 (multiply by coverH0^-3 for (h/Mpc)^3)
// ---------------------------------------------------------------------------
double ngal_cpp(
    const int ni,     // lens bin
    const double a    // scale factor
  )
{
  check_lens_bin("ngal_cpp", ni);
  return ngal(ni, a);
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Number-weighted mean galaxy bias of lens bin ni (the bgal line of
// the banner above).
//
// Calls halo.c bgal: a cached (bin, a) table like ngal's, rebuilt on the
// same keys; 0 outside the lens redshift range.
//
// Parameters:
//   ni - lens bin
//   a  - scale factor
//
// Returns:
//   bgal, dimensionless (order unity)
// ---------------------------------------------------------------------------
double bgal_cpp(
    const int ni,     // lens bin
    const double a    // scale factor
  )
{
  check_lens_bin("bgal_cpp", ni);
  return bgal(ni, a);
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// HALO-MODEL POWER SPECTRA
//
// Every wrapped spectrum is a 1-halo term (both points in the same
// halo) plus a 2-halo term (points in two different halos, correlated
// through the galaxy bias):
//
//   P_gm(k) = bgal P_delta(k) + (1-halo HOD integral)/ngal
//   P_gg(k) = bgal^2 P_delta(k) + (1-halo HOD integral)/ngal^2
//
// with bgal the number-weighted mean galaxy bias and P_delta the full
// nonlinear matter power: halo.c approximates the 2-halo term of these
// galaxy spectra by bias times P_delta, not by the bias-weighted
// profile integrals I_X(k) I_Y(k) P(k) it uses for its own matter
// spectrum (halo.c POWER SPECTRA banner).
//
// halo.c tabulates ln P on a uniform (a, ln k) grid - per lens bin,
// Ntable.halo_na_lens nodes over that bin's a-range times
// Ntable.N_k_nlin nodes over [limits.k_cH0[RANGE_MIN],
// limits.k_cH0[RANGE_MAX]] in k - and interpolates bilinearly. The
// first call pays the whole table build (a mass integral per node);
// later calls are lookups.
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Galaxy-matter power spectrum of lens bin ni at one (k, a):
//
//   P_gm = bgal Pdelta + (1-halo HOD integral)/ngal
//
// Calls halo.c p_gm: one table per lens bin over that bin's a-range
// [amin_lens(ni), amax_lens(ni)] (0 outside it), rebuilt on ngal's
// keys plus the OpenMP max thread count (it sizes the thread-private
// scratch).
//
// Parameters:
//   k  - wavenumber in (c/H0)^-1; k <= 0 aborts (spdlog::critical + exit)
//   a  - scale factor
//   ni - lens bin; outside [0, clustering_nbin) aborts
//
// Returns:
//   P_gm(k, a) in (c/H0)^3
// ---------------------------------------------------------------------------
double p_gm_cpp(
    const double k,   // wavenumber in (c/H0)^-1
    const double a,   // scale factor
    const int ni      // lens bin
  )
{
  check_wavenumber("p_gm_cpp", k);
  check_lens_bin("p_gm_cpp", ni);
  return p_gm(k, a, ni);
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Galaxy-matter power spectrum of lens bin ni at many k, one a (serial
// loop over the scalar call).
//
// Parameters:
//   k  - wavenumbers in (c/H0)^-1; an empty array or any k(i) <= 0
//        aborts
//   a  - scale factor
//   ni - lens bin; outside [0, clustering_nbin) aborts
//
// Returns:
//   arma::Col of P_gm(k(i), a) in (c/H0)^3, same length and order as k
// ---------------------------------------------------------------------------
arma::Col<double> p_gm_cpp(
    const arma::Col<double> k,   // wavenumbers in (c/H0)^-1
    const double a,              // scale factor
    const int ni                 // lens bin
  )
{
  check_wavenumbers("p_gm_cpp", k);
  check_lens_bin("p_gm_cpp", ni);
  arma::Col<double> res(k.n_elem, arma::fill::zeros);
  for (arma::uword i=0; i<k.n_elem; i++) {
    res(i) = p_gm(k(i), a, ni);
  }
  return res;
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Galaxy-galaxy power spectrum of lens bin ni at one (k, a):
//
//   P_gg = bgal^2 Pdelta + (1-halo HOD integral)/ngal^2
//
// Calls halo.c p_gg, tabulated like p_gm. Only the auto spectrum exists:
// halo.c aborts when ni != nj.
//
// Parameters:
//   k  - wavenumber in (c/H0)^-1; k <= 0 aborts (spdlog::critical + exit)
//   a  - scale factor
//   ni - lens bin; outside [0, clustering_nbin) aborts
//   nj - second lens bin; must equal ni
//
// Returns:
//   P_gg(k, a) in (c/H0)^3
// ---------------------------------------------------------------------------
double p_gg_cpp(
    const double k,   // wavenumber in (c/H0)^-1
    const double a,   // scale factor
    const int ni,     // lens bin
    const int nj      // second lens bin (= ni)
  )
{
  check_wavenumber("p_gg_cpp", k);
  check_lens_bin("p_gg_cpp", ni);
  check_lens_bin("p_gg_cpp", nj);
  return p_gg(k, a, ni, nj);
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Galaxy-galaxy power spectrum of lens bin ni at many k, one a (serial
// loop over the scalar call).
//
// Parameters:
//   k  - wavenumbers in (c/H0)^-1; an empty array or any k(i) <= 0
//        aborts
//   a  - scale factor
//   ni - lens bin; outside [0, clustering_nbin) aborts
//   nj - second lens bin; must equal ni
//
// Returns:
//   arma::Col of P_gg(k(i), a) in (c/H0)^3, same length and order as k
// ---------------------------------------------------------------------------
arma::Col<double> p_gg_cpp(
    const arma::Col<double> k,   // wavenumbers in (c/H0)^-1
    const double a,              // scale factor
    const int ni,                // lens bin
    const int nj                 // second lens bin (= ni)
  )
{
  check_wavenumbers("p_gg_cpp", k);
  check_lens_bin("p_gg_cpp", ni);
  check_lens_bin("p_gg_cpp", nj);
  arma::Col<double> res(k.n_elem, arma::fill::zeros);
  for (arma::uword i=0; i<k.n_elem; i++) {
    res(i) = p_gg(k(i), a, ni, nj);
  }
  return res;
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// HOD PARAMETER SETTERS
//
// halo.c reads its galaxy parameters from the nuisance struct, and its
// tables remember which parameters they were built with through a cache
// key:
//
//   nuisance.random_galaxy_bias -> ngal, bgal, p_gm, p_gg tables
//
// A setter that changes a parameter must therefore draw a new key
// (RandomNumber, generic_interface.hpp), or the next call would return
// a table built for the old values.
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Load halo.c's built-in HOD for lens bin ni: the Coupon et al. 2012
// fits for all galaxies with M_g - 5 log h < -21.8 (1107.0616 Table
// B.1) that halo.c set_HOD hard-codes for bins 0-4, one redshift slice
// of width 0.2 each from z = 0.2 to 1.2. set_HOD also sets the galaxy
// concentration factor nuisance.gc[ni] = 1 and stores the resulting
// mean galaxy bias in nuisance.gb[0][ni].
//
// Cache invalidation:
// draws a new nuisance.random_galaxy_bias before calling set_HOD.
// set_HOD integrates the HOD directly (no table reads), but it writes
// nuisance.hod, gc and gb, so the fresh key makes every HOD-keyed
// table rebuild on its next read and the galaxy-bias caches of
// cosmo2D.c see a changed key too.
//
// Parameters:
//   ni - lens bin; outside [0, clustering_nbin) aborts (halo.c itself
//        has values for bins 0-4 only)
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void set_HOD_cpp(
    const int ni   // lens bin
  )
{
  check_lens_bin("set_HOD_cpp", ni);
  nuisance.random_galaxy_bias = RandomNumber::get_instance().get();
  set_HOD(ni);
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Set the HOD of lens bin ni from explicit values (unit tests and
// notebooks use this instead of set_HOD's built-in table):
//
//   hod(0) = lg M_min    (M_sun/h; centrals switch on around M_min)
//   hod(1) = sigma_lgM   (width of that switch)
//   hod(2) = lg M_1      (mass scale of the satellite power law)
//   hod(3) = lg M_0      (satellite cutoff mass)
//   hod(4) = alpha       (satellite power-law slope)
//   hod(5) = f_c         (central fraction; 0 is read as 1)
//   gc     = f_g         (galaxy concentration = f_g x halo
//                         concentration)
//
// written into nuisance.hod[ni][0..5] and nuisance.gc[ni].
//
// Cache invalidation:
// draws a new nuisance.random_galaxy_bias when any value changed (fdiff);
// unchanged input leaves the key alone.
//
// Parameters:
//   ni  - lens bin; outside [0, clustering_nbin) aborts
//   hod - the six HOD parameters above; any other length or a NaN
//         entry aborts (spdlog::critical + exit)
//   gc  - galaxy concentration factor f_g
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void set_nuisance_hod_cpp(
    const int ni,                  // lens bin
    const arma::Col<double> hod,   // {lgMmin, sigma_lgM, lgM1, lgM0,
                                   //  alpha, f_c}
    const double gc                // galaxy concentration factor
  )
{
  check_lens_bin("set_nuisance_hod_cpp", ni);
  if (6 != hod.n_elem) {
    spdlog::critical("{}: hod array size = {} (!= 6)",
                     "set_nuisance_hod_cpp", hod.n_elem);
    exit(1);
  }
  int cache_update = 0;
  for (int j=0; j<6; j++) {
    if (std::isnan(hod(j))) {
      spdlog::critical("{}: NaN found on index {}",
                       "set_nuisance_hod_cpp", j);
      exit(1);
    }
    if (fdiff(nuisance.hod[ni][j], hod(j))) {
      cache_update = 1;
      nuisance.hod[ni][j] = hod(j);
    }
  }
  if (std::isnan(gc)) {
    spdlog::critical("{}: gc is NaN", "set_nuisance_hod_cpp");
    exit(1);
  }
  if (fdiff(nuisance.gc[ni], gc)) {
    cache_update = 1;
    nuisance.gc[ni] = gc;
  }
  if (1 == cache_update) {
    nuisance.random_galaxy_bias = RandomNumber::get_instance().get();
  }
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

}  // namespace cosmolike_interface
