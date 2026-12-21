#include <cmath>
#include <cstdlib>
#include <spdlog/spdlog.h>

#include "cosmolike/basics.h"
#include "cosmolike/basics_interface.hpp"
#include "cosmolike/halo_model/halo.h"
#include "cosmolike/standalone_checks.hpp"
#include "cosmolike/structs.h"
#include "cosmolike/halo_model/halo_wrapper.hpp"

// ---------------------------------------------------------------------------
// Pybind wrappers of the halo model (halo.c). The header
// (halo_wrapper.hpp) documents the call chain, the units and the
// warm-up once; each function below says which C function it calls and
// what comes back.
//
// The project interface.cpp bindings for standalone halo diagnostics
// still call the scalar C readers directly. The general-purpose module
// uses the validated scalar and array adapters at the end of this file.
//
// Conventions shared by every wrapper here:
//
//   scalar overload = one C call, one number back
//   array overload  = the same C call in a serial loop over the k array,
//                     one number per k, returned as arma::Col<double>
//   bad input       = spdlog::critical + exit(1), the same way the C
//                     code itself fails (a bad bin or k <= 0 would
//                     otherwise index a table out of bounds or take
//                     log(0)); the spectra also refuse a nonfinite k and
//                     a scale factor outside 0 < a <= 1
//
// carma converts at the pybind11 boundary. A float64 numpy array that is
// aligned and contiguous reaches an arma::Col<double> parameter as a
// borrowed view of its buffer, valid during the call; a list or another
// dtype arrives as a copy. A returned arma::Col<double> reaches Python
// as a numpy array of shape (n, 1): np.ravel gives the flat (n,) array.
// ---------------------------------------------------------------------------
namespace cosmolike_interface
{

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
// nonlinear matter power. ngal and bgal are HOD integrals over the mass
// function dn/dlnM (halo.c ngal and bgal):
//
//   ngal = int dlnM dn/dlnM <N|M>               (number density)
//   bgal = int dlnM dn/dlnM <N|M> b(M) / ngal   (mean galaxy bias)
//
// with <N|M> the mean galaxy count of lens bin ni in a halo of mass M.
// Their tables build all lens bins at once, so p_gm and p_gg need the
// HOD of every lens bin set first (halo.c aborts on a bin whose
// lg M_min lies outside [10, 16]).
//
// halo.c approximates the 2-halo term of these galaxy spectra by bias
// times P_delta, not by the bias-weighted profile integrals
// I11_X(k) I11_Y(k) P_lin(k) of the halo-model template (halo.c POWER
// SPECTRA banner), which no compiled spectrum evaluates.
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
// Galaxy-matter power spectrum of lens bin ni at one (k, a):
//
//   P_gm = bgal Pdelta + (1-halo HOD integral)/ngal
//
// Calls halo.c p_gm: one table per lens bin over that bin's a-range
// [amin_lens(ni), amax_lens(ni)] (0 outside it). The table rebuilds when
// the cosmology, the numerical settings (Ntable.random), the HOD
// (nuisance.random_galaxy_bias), the lens n(z), the lens photo-z, the
// source n(z) or the OpenMP max thread count (it sizes the
// thread-private scratch) changes.
//
// Parameters:
//   k  - wavenumber in (c/H0)^-1; a nonfinite k or k <= 0 aborts
//        (spdlog::critical + exit)
//   a  - scale factor; outside 0 < a <= 1 (or nonfinite) aborts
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
  if (!std::isfinite(a) || !(a > 0.0 && a <= 1.0)) {
    spdlog::critical("p_gm_cpp: invalid scale factor a = {}", a);
    exit(1);
  }
  if (!std::isfinite(k) || !(k > 0.0)) {
    spdlog::critical("p_gm_cpp: invalid wavenumber k = {}", k);
    exit(1);
  }
  if (ni < 0 || ni >= redshift.clustering_nbin) {
    spdlog::critical("p_gm_cpp: invalid bin input ni = {}", ni);
    exit(1);
  }
  return p_gm(k, a, ni);
}

// ---------------------------------------------------------------------------
// Galaxy-matter power spectrum of lens bin ni at many k, one a (serial
// loop over the scalar call).
//
// Parameters:
//   k  - wavenumbers in (c/H0)^-1; an empty array, or any nonfinite or
//        nonpositive k(i), aborts
//   a  - scale factor; outside 0 < a <= 1 (or nonfinite) aborts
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
  if (!std::isfinite(a) || !(a > 0.0 && a <= 1.0)) {
    spdlog::critical("p_gm_cpp: invalid scale factor a = {}", a);
    exit(1);
  }
  if (k.empty() || !k.is_finite() || !arma::all(k > 0.0)) {
    spdlog::critical("p_gm_cpp: wavenumbers must be finite and > 0");
    exit(1);
  }
  if (ni < 0 || ni >= redshift.clustering_nbin) {
    spdlog::critical("p_gm_cpp: invalid bin input ni = {}", ni);
    exit(1);
  }
  arma::Col<double> res(k.n_elem, arma::fill::zeros);
  for (arma::uword i=0; i<k.n_elem; i++) {
    res(i) = p_gm(k(i), a, ni);
  }
  return res;
}

// ---------------------------------------------------------------------------
// Galaxy-galaxy power spectrum of lens bin ni at one (k, a):
//
//   P_gg = bgal^2 Pdelta + (1-halo HOD integral)/ngal^2
//
// Calls halo.c p_gg, tabulated like p_gm. Only the auto spectrum exists:
// halo.c aborts when ni != nj.
//
// Parameters:
//   k  - wavenumber in (c/H0)^-1; a nonfinite k or k <= 0 aborts
//        (spdlog::critical + exit)
//   a  - scale factor; outside 0 < a <= 1 (or nonfinite) aborts
//   ni - lens bin; outside [0, clustering_nbin) aborts
//   nj - second lens bin; outside [0, clustering_nbin) aborts here, and
//        halo.c aborts unless nj = ni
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
  if (!std::isfinite(a) || !(a > 0.0 && a <= 1.0)) {
    spdlog::critical("p_gg_cpp: invalid scale factor a = {}", a);
    exit(1);
  }
  if (!std::isfinite(k) || !(k > 0.0)) {
    spdlog::critical("p_gg_cpp: invalid wavenumber k = {}", k);
    exit(1);
  }
  if (ni < 0 || ni >= redshift.clustering_nbin) {
    spdlog::critical("p_gg_cpp: invalid bin input ni = {}", ni);
    exit(1);
  }
  if (nj < 0 || nj >= redshift.clustering_nbin) {
    spdlog::critical("p_gg_cpp: invalid bin input nj = {}", nj);
    exit(1);
  }
  return p_gg(k, a, ni, nj);
}

// ---------------------------------------------------------------------------
// Galaxy-galaxy power spectrum of lens bin ni at many k, one a (serial
// loop over the scalar call).
//
// Parameters:
//   k  - wavenumbers in (c/H0)^-1; an empty array, or any nonfinite or
//        nonpositive k(i), aborts
//   a  - scale factor; outside 0 < a <= 1 (or nonfinite) aborts
//   ni - lens bin; outside [0, clustering_nbin) aborts
//   nj - second lens bin; as for the scalar overload, it must equal ni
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
  if (!std::isfinite(a) || !(a > 0.0 && a <= 1.0)) {
    spdlog::critical("p_gg_cpp: invalid scale factor a = {}", a);
    exit(1);
  }
  if (k.empty() || !k.is_finite() || !arma::all(k > 0.0)) {
    spdlog::critical("p_gg_cpp: wavenumbers must be finite and > 0");
    exit(1);
  }
  if (ni < 0 || ni >= redshift.clustering_nbin) {
    spdlog::critical("p_gg_cpp: invalid bin input ni = {}", ni);
    exit(1);
  }
  if (nj < 0 || nj >= redshift.clustering_nbin) {
    spdlog::critical("p_gg_cpp: invalid bin input nj = {}", nj);
    exit(1);
  }
  arma::Col<double> res(k.n_elem, arma::fill::zeros);
  for (arma::uword i=0; i<k.n_elem; i++) {
    res(i) = p_gg(k(i), a, ni, nj);
  }
  return res;
}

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
// (RandomNumber, basics_interface.hpp), or the next call would return
// a table built for the old values.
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
// set_HOD draws a new nuisance.random_galaxy_bias after integrating the
// HOD and writing nuisance.hod, gc and gb, so the fresh key makes every
// HOD-keyed table rebuild on its next read and the galaxy-bias caches of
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
  if (ni < 0 || ni >= redshift.clustering_nbin) {
    spdlog::critical("set_HOD_cpp: invalid bin input ni = {}", ni);
    exit(1);
  }
  set_HOD(ni);
}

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
// Validation, each failure spdlog::critical + exit(1) before any value
// changes: ni in [0, clustering_nbin); hod of length 6 with every entry
// finite and sigma_lgM = hod(1) > 0; gc finite and > 0.
//
// Parameters:
//   ni  - lens bin; outside [0, clustering_nbin) aborts
//   hod - the six HOD parameters above
//   gc  - galaxy concentration factor f_g (> 0)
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
  if (ni < 0 || ni >= redshift.clustering_nbin) {
    spdlog::critical("set_nuisance_hod_cpp: invalid bin input ni = {}", ni);
    exit(1);
  }
  if (6 != hod.n_elem) {
    spdlog::critical("{}: hod array size = {} (!= 6)",
                     "set_nuisance_hod_cpp", hod.n_elem);
    exit(1);
  }

  for (arma::uword j=0; j<hod.n_elem; j++) {
    if (!std::isfinite(hod(j))) {
      spdlog::critical("set_nuisance_hod_cpp: nonfinite hod at index {}", j);
      exit(1);
    }
  }
  if (!(hod(1) > 0.0) || !std::isfinite(gc) || !(gc > 0.0)) {
    spdlog::critical(
        "set_nuisance_hod_cpp: sigma_lgM and gc must be finite and > 0");
    exit(1);
  }
  if (!(hod(0) >= 10.0 && hod(0) <= 16.0) || !(hod(5) >= 0.0)) {
    spdlog::critical("set_nuisance_hod_cpp: lg M_min must be in [10, 16] "
                     "and f_c must be >= 0");
    exit(1);
  }

  // write each changed HOD value (checked above) and note the change
  int cache_update = 0;
  for (int j=0; j<6; j++) {
    if (fdiff(nuisance.hod[ni][j], hod(j))) {
      cache_update = 1;
      nuisance.hod[ni][j] = hod(j);
    }
  }

  // the galaxy concentration factor f_g follows the same rule
  if (fdiff(nuisance.gc[ni], gc)) {
    cache_update = 1;
    nuisance.gc[ni] = gc;
  }

  // a new key only on a change: unchanged input keeps every HOD-keyed table
  if (1 == cache_update || 1 == force_cache_update_test) {
    nuisance.random_galaxy_bias = RandomNumber::get_instance().get();
  }
}


double hb1nu_cpp(double nu, double a)
{
  standalone::positive(nu, "nu");
  standalone::scale(a);
  return hb1nu(nu, a);
}

double fnu_cpp(double nu, double a)
{
  standalone::positive(nu, "nu");
  standalone::scale(a);
  standalone::accuracy();
  if (a == 1.0) {
    throw std::invalid_argument("fnu requires 0 < a < 1");
  }
  return fnu(nu, a);
}

double conc_cpp(double m, double a)
{
  standalone::positive(m, "m");
  standalone::scale(a);
  if (like.halo_model[2] == CONCENTRATION_BHATTACHARYA_2013) {
    standalone::variance(a, 1);
  }
  return conc(m, a);
}

double dlognudlogm_cpp(double M, double a)
{
  standalone::positive(M, "M");
  standalone::variance(a, 1);
  return dlognudlogm(M, a);
}

double bias_norm_cpp(double a)
{
  standalone::scale(a);
  standalone::variance(1.0, 1);
  return bias_norm(a);
}

double u_nfw_c_cpp(double c, double k, double m, double a)
{
  standalone::positive(c, "c");
  standalone::wavenumber(k);
  standalone::positive(m, "m");
  standalone::scale(a);
  standalone::accuracy();
  standalone::matter_density();
  return u_nfw_c(c, k, m, a);
}

double ngal_cpp(int ni, double a)
{
  standalone::scale(a);
  standalone::hod();
  standalone::bin(ni, redshift.clustering_nbin);
  return ngal(ni, a);
}

double bgal_cpp(int ni, double a)
{
  standalone::scale(a);
  standalone::hod();
  standalone::bin(ni, redshift.clustering_nbin);
  return bgal(ni, a);
}

arma::Col<double> hb1nu_cpp(const arma::Col<double>& nu, double a)
{
  return standalone::evaluate(nu, [a](double value) {
    return hb1nu_cpp(value, a);
  });
}

arma::Col<double> fnu_cpp(const arma::Col<double>& nu, double a)
{
  return standalone::evaluate(nu, [a](double value) {
    return fnu_cpp(value, a);
  });
}

arma::Col<double> conc_cpp(const arma::Col<double>& m, double a)
{
  return standalone::evaluate(m, [a](double value) {
    return conc_cpp(value, a);
  });
}

arma::Col<double> dlognudlogm_cpp(const arma::Col<double>& M, double a)
{
  return standalone::evaluate(M, [a](double value) {
    return dlognudlogm_cpp(value, a);
  });
}

arma::Col<double> bias_norm_cpp(const arma::Col<double>& a)
{
  return standalone::evaluate(a, [](double value) {
    return bias_norm_cpp(value);
  });
}

arma::Col<double> u_nfw_c_cpp(double c, const arma::Col<double>& k, double m, double a)
{
  return standalone::evaluate(k, [c, m, a](double value) {
    return u_nfw_c_cpp(c, value, m, a);
  });
}

arma::Col<double> u_nfw_c_cpp(double c, double k, const arma::Col<double>& m, double a)
{
  return standalone::evaluate(m, [c, k, a](double value) {
    return u_nfw_c_cpp(c, k, value, a);
  });
}

arma::Col<double> ngal_cpp(int ni, const arma::Col<double>& a)
{
  return standalone::evaluate(a, [ni](double value) {
    return ngal_cpp(ni, value);
  });
}

arma::Col<double> bgal_cpp(int ni, const arma::Col<double>& a)
{
  return standalone::evaluate(a, [ni](double value) {
    return bgal_cpp(ni, value);
  });
}

}  // namespace cosmolike_interface
