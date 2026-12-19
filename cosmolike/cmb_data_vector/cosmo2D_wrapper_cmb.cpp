#include "cosmolike/cmb_data_vector/cosmo2D_wrapper_cmb.hpp"
#include <cstdlib>
#include <cmath>
#include <climits>
#include <spdlog/spdlog.h>

#include "cosmolike/basics.h"
#include "cosmolike/structs.h"
#include "cosmolike/cmb_data_vector/cosmo2D_cmb.h"

namespace cosmolike_interface
{

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// CMB lensing x shear w_ks at every angular bin and source bin (CMB
// lensing has a single source plane, the last-scattering surface, so
// kappa carries no bin index: one column per source bin).
//
// Engine: w_ks_tomo(nt, nz, limber = 1) (full Limber, the only
// supported option) over all source bins. Serial loop: the first engine
// call computes and caches the whole (bin, theta) table.
//
// Parameters:
//   none (reads Ntable.Ntheta, redshift.shear_nbin; either unset aborts:
//   spdlog::critical + exit)
//
// Returns:
//   arma::Mat (Ntheta, shear_nbin): rows = angular bin, columns =
//   source bin
// ---------------------------------------------------------------------------
arma::Mat<double> w_ks_tomo_cpp()
{
  if (Ntable.Ntheta <= 0 || redshift.shear_nbin <= 0) {
    spdlog::critical("w_ks_tomo_cpp: angular or source bins not set");
    exit(1);
  }
  arma::Mat<double> result(Ntable.Ntheta,
                           redshift.shear_nbin,
                           arma::fill::zeros);
  for (int nz=0; nz<redshift.shear_nbin; nz++) {
    for (int i=0; i<Ntable.Ntheta; i++) {
      result(i, nz) = w_ks_tomo(i, nz, 1);
    }
  }
  return result;
}


// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Galaxy x CMB-lensing Limber C_l at one multipole and lens bin: a
// direct C_gk_tomo_limber_nointerp call.
//
// Point diagnostic: the engine runs the full batch of
// C_gk_tomo_limber_nointerp_ells at a single multipole and reads one
// entry, so it pays the whole-tomography batch cost per call. Loops
// over (l, ni) should call the array overload once and index the
// returned matrix instead.
//
// Parameters:
//   l  - multipole; a negative or non-finite l, or unset lens bins,
//        abort (spdlog::critical + exit)
//   ni - lens redshift bin; validated by the engine (log_fatal + exit
//        outside [0, clustering_nbin))
//
// Returns:
//   C_l^gk of lens bin ni
// ---------------------------------------------------------------------------
double C_gk_tomo_limber_cpp(
    const double l,   // multipole
    const int ni      // lens redshift bin
  )
{
  if (!std::isfinite(l) || l < 0.0 || redshift.clustering_nbin <= 0) {
    spdlog::critical("C_gk_tomo_limber_cpp: invalid l or lens bins");
    exit(1);
  }
  return C_gk_tomo_limber_nointerp(l, ni);
}


// ---------------------------------------------------------------------------
// Galaxy x CMB-lensing Limber C_l at every lens bin and many
// multipoles: a single batched C_gk_tomo_limber_nointerp_ells call
// fills every lens bin at every multipole (the CMB is a single source
// plane, so one spectrum per lens bin).
//
// Parameters:
//   l - multipole values (need not be integers); an empty array, a
//       negative or non-finite entry, more than INT_MAX entries or unset
//       bins abort (spdlog::critical + exit)
//
// Returns:
//   arma::Mat (nell, clustering_nbin): rows = multipole, columns =
//   lens bin
// ---------------------------------------------------------------------------
arma::Mat<double> C_gk_tomo_limber_cpp(
    const arma::Col<double> l    // multipoles
  )
{
  if (l.n_elem == 0) {
    spdlog::critical("{}: l array size = {}",
                     "C_gk_tomo_limber_cpp",
                     l.n_elem);
    exit(1);
  }
  if (redshift.clustering_nbin <= 0 || l.n_elem > INT_MAX ||
      !l.is_finite() || arma::any(l < 0.0)) {
    spdlog::critical("C_gk_tomo_limber_cpp: invalid l or lens bins");
    exit(1);
  }
  arma::Mat<double> result(l.n_elem, redshift.clustering_nbin);
  const int nell = (int) l.n_elem;
  const int NSIZE = redshift.clustering_nbin;
  double** tmp = (double**) malloc2d(NSIZE, nell);
  C_gk_tomo_limber_nointerp_ells(l.memptr(), nell, NSIZE, tmp);
  for (int nz=0; nz<NSIZE; nz++) {
    for (int i=0; i<nell; i++) {
      result(i, nz) = tmp[nz][i];
    }
  }
  free(tmp);
  return result;
}


// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// CMB-lensing x shear Limber C_l at one multipole and source bin.
//
// Point diagnostic: runs the full batch of
// C_ks_tomo_limber_nointerp_ells at a single multipole and reads one
// entry, so it pays the whole-tomography batch cost per call. Loops
// over (l, ni) should call the array overload once and index the
// returned matrix instead.
//
// Parameters:
//   l  - multipole; a negative or non-finite l aborts
//   ni - source redshift bin; outside [0, shear_nbin) aborts
//        (spdlog::critical + exit)
//
// Returns:
//   C_l^ks of source bin ni
// ---------------------------------------------------------------------------
double C_ks_tomo_limber_cpp(
    const double l,   // multipole
    const int ni      // source redshift bin
  )
{
  if (ni < 0 || ni > redshift.shear_nbin - 1) {
    spdlog::critical("{}: invalid bin input ni = {}",
                     "C_ks_tomo_limber_cpp", ni);
    exit(1);
  }
  if (!std::isfinite(l) || l < 0.0 || redshift.shear_nbin <= 0) {
    spdlog::critical("C_ks_tomo_limber_cpp: invalid l or source bins");
    exit(1);
  }
  const int NSIZE = redshift.shear_nbin;
  double** tmp = (double**) malloc2d(NSIZE, 1);
  double ell[1] = {l};
  C_ks_tomo_limber_nointerp_ells(ell, 1, NSIZE, tmp);
  const double res = tmp[ni][0];
  free(tmp);
  return res;
}


// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// CMB-lensing x shear Limber C_l at every source bin and many
// multipoles: a single batched C_ks_tomo_limber_nointerp_ells call
// fills every source bin at every multipole (CMB lensing has a single
// source plane, so one spectrum per source bin).
//
// Parameters:
//   l - multipole values (need not be integers); an empty array, a
//       negative or non-finite entry, more than INT_MAX entries or unset
//       bins abort (spdlog::critical + exit)
//
// Returns:
//   arma::Mat (nell, shear_nbin): rows = multipole, columns = source
//   bin
// ---------------------------------------------------------------------------
arma::Mat<double> C_ks_tomo_limber_cpp(
    const arma::Col<double> l    // multipoles
  )
{
  if (!(l.n_elem > 0)) {
    spdlog::critical("{}: l array size = {}",
                     "C_ks_tomo_limber_cpp",
                     l.n_elem);
    exit(1);
  }
  if (redshift.shear_nbin <= 0 || l.n_elem > INT_MAX ||
      !l.is_finite() || arma::any(l < 0.0)) {
    spdlog::critical("C_ks_tomo_limber_cpp: invalid l or source bins");
    exit(1);
  }
  arma::Mat<double> result(l.n_elem, redshift.shear_nbin);
  const int nell = (int) l.n_elem;
  const int NSIZE = redshift.shear_nbin;
  double** tmp = (double**) malloc2d(NSIZE, nell);
  C_ks_tomo_limber_nointerp_ells(l.memptr(), nell, NSIZE, tmp);
  for (int nz=0; nz<NSIZE; nz++) {
    for (int i=0; i<nell; i++) {
      result(i, nz) = tmp[nz][i];
    }
  }
  free(tmp);
  return result;
}


// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// CMB-lensing auto Limber C_l at one multipole: a direct
// C_kk_limber_nointerp(l, init = 0) call (init = 0 computes).
//
// Parameters:
//   l - multipole; a negative or non-finite l aborts (spdlog::critical +
//       exit)
//
// Returns:
//   C_l^kk at multipole l
// ---------------------------------------------------------------------------
double C_kk_limber_cpp(
    const double l    // multipole
  )
{
  if (!std::isfinite(l) || l < 0.0) {
    spdlog::critical("C_kk_limber_cpp: invalid l");
    exit(1);
  }
  return C_kk_limber_nointerp(l, 0);
}


// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// CMB-lensing auto Limber C_l at many multipoles. The serial init = 1
// warmup call populates lazily initialized statics down the call chain
// so the OpenMP (omp parallel for) loop of init = 0 calls is race-free.
//
// Parameters:
//   l - multipole values; an empty array, a negative or non-finite entry
//       or more than INT_MAX entries abort (spdlog::critical + exit)
//
// Returns:
//   arma::Col of length nell: entry i = C_l^kk at l(i)
// ---------------------------------------------------------------------------
arma::Col<double> C_kk_limber_cpp(
    const arma::Col<double> l    // multipoles
  )
{
  if (l.n_elem == 0) {
    spdlog::critical("{}: l array size = {}",
                     "C_kk_limber_cpp",
                     l.n_elem);
    exit(1);
  }
  if (l.n_elem > INT_MAX || !l.is_finite() || arma::any(l < 0.0)) {
    spdlog::critical("C_kk_limber_cpp: invalid l");
    exit(1);
  }
  arma::Col<double> result(l.n_elem);
  (void) C_kk_limber_nointerp(l(0), 1);  // init static vars
  #pragma omp parallel for schedule(static)
  for (int i=0; i<static_cast<int>(l.n_elem); i++) {
    result(i) = C_kk_limber_nointerp(l(i), 0);
  }
  return result;
}

} // end namespace cosmolike_interface
