#include <string>
#include <vector>
#include <algorithm>
#include <stdio.h>
#include <cmath>
#include <stdexcept>
#include <memory>
#include <cstdlib>

// SPDLOG
#define SPDLOG_ACTIVE_LEVEL SPDLOG_LEVEL_DEBUG
#include <spdlog/spdlog.h>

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
#include "cosmolike/bias.h"
#include "cosmolike/IA.h"
#include "cosmolike/cosmo2D_wrapper.hpp"
#include "cosmolike/cosmo2D_scuts_wrapper.hpp"
#include "cosmolike/cosmo2D_scuts.h"
#include "cosmolike/cosmo2D.h"
#include "cosmolike/nonlimber/cosmo2D_nonlimber_svd.h"
#include "cosmolike/redshift_spline.h"
#include "cosmolike/structs.h"

using vector = arma::Col<double>;
using matrix = arma::Mat<double>;
using cube = arma::Cube<double>;

// ---------------------------------------------------------------------------
// Pybind wrappers of the scale-cut ("scuts") diagnostics: two tool
// families over each observable X in {xi_pm (real space); C_ss
// (Fourier space)},
//
//   dlnX/dlnk  - where in wavenumber the signal comes from
//   RF_X(kmax) - what fraction of it comes from below kmax
//
// (definitions restated at the family banners below; engines in
// cosmo2D_scuts.c), plus the UV-fraction scale-cut family
// (arXiv:2603.13031): the k-window spectra and scale-cut dictionaries
// of C_gg, C_ss, C_gs and w_gg, from C_gg_kwindow_tomo_cpp on.
//
// Same batching and layout conventions as cosmo2D_wrapper.cpp: array
// overloads are the batch tools, scalar overloads are point
// diagnostics that pay the full batch cost. The CMB-lensing wrappers
// (w_ks, C_ks) are in cmb_data_vector/cosmo2D_scuts_wrapper_cmb.cpp.
// ---------------------------------------------------------------------------
namespace cosmolike_interface
{

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// DERIVATIVE dlnX/dlnk (2011.06469 eq 17) - REAL SPACE
//
// The Limber projections are integrals over the matter power spectrum;
// rewritten per log-wavenumber, X = int dlnk (dX/dlnk). The quantity
//
//   dlnX/dlnk = (dX/dlnk) / X
//
// is the observable's log-response: the fractional contribution to X
// per unit ln k. It says which wavenumbers a given data point actually
// measures - the raw material of the scale cuts. The RESPONSE FUNCTION
// banners below integrate |dlnX/dlnk| in ln k to decide how much of a
// point rides on untrusted small-scale power.
//
// This family: X = xi_pm(theta), Legendre sums of the dC_ss/dlnk rows
// (engines in cosmo2D_scuts.c).
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Shared engine of the two dlnxi_dlnk_pm_tomo_limber_cpp overloads: one
// dlnxi_dlnk_pm_tomo_nointerp call at wavenumber k (which computes every
// tomographic pair and angular bin at once), scattered into the
// (theta, ni, nj) cubes with both bin orderings filled (xi is symmetric).
//
// Parameters:
//   k  - wavenumber in (Mpc/h)^-1; a k that is NaN, infinite or <= 0
//        aborts (spdlog::critical + exit), as does a tomography with no
//        shear spectra
//   XP - output xi+ cube (Ntheta, shear_nbin, shear_nbin)
//   XM - output xi- cube (Ntheta, shear_nbin, shear_nbin)
//
// Returns:
//   nothing; the result is written into XP and XM
// ---------------------------------------------------------------------------
static void dlnxi_dlnk_cubes(
    const double k,           // wavenumber in (Mpc/h)^-1
    arma::Cube<double>& XP,   // output xi+ (Ntheta, shear_nbin, shear_nbin)
    arma::Cube<double>& XM    // output xi- (Ntheta, shear_nbin, shear_nbin)
  )
{
  if (!std::isfinite(k) || k <= 0.0) {
    spdlog::critical("{}: k = {} not positive",
                     "dlnxi_dlnk_pm_tomo_limber_cpp", k);
    exit(1);
  }

  // one batch call, then each (pair, angular bin) entry scattered into
  // both bin orderings
  const int NSIZE = tomo.shear_Npowerspectra;
  if (NSIZE <= 0) {
    spdlog::critical("no shear spectra: initialize source tomography");
    exit(1);
  }
  double** tmp = dlnxi_dlnk_pm_tomo_nointerp(k);
  const std::unique_ptr<void, decltype(&std::free)> tmp_guard(tmp, &std::free);
  for (int nz=0; nz<NSIZE; nz++) {
    const int z1 = Z1(nz);
    const int z2 = Z2(nz);
    for (int i=0; i<Ntable.Ntheta; i++) {
      const int q = nz * Ntable.Ntheta + i;
      XP(i,z1,z2) = tmp[0][q];
      XP(i,z2,z1) = tmp[0][q];
      XM(i,z1,z2) = tmp[1][q];
      XM(i,z2,z1) = tmp[1][q];
    }
  }
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// dlnxi_pm/dlnk at one wavenumber, every tomographic pair and angular bin
// (one wavenumber is already a full batch: dlnxi_dlnk_cubes computes all
// pairs and bins in one call).
//
// Parameters:
//   k - wavenumber in (Mpc/h)^-1; dlnxi_dlnk_cubes aborts on a k that is
//       NaN, infinite or <= 0
//
// Returns:
//   (xi+, xi-) tuple of numpy arrays of shape
//   (Ntheta, shear_nbin, shear_nbin): rows = angular bin, both bin
//   orderings filled (xi is symmetric)
// ---------------------------------------------------------------------------
py::tuple dlnxi_dlnk_pm_tomo_limber_cpp(
    const double k    // wavenumber in (Mpc/h)^-1
  )
{
  arma::Cube<double> dlnxp_dlnk(Ntable.Ntheta,
                                redshift.shear_nbin,
                                redshift.shear_nbin,
                                arma::fill::zeros);
  arma::Cube<double> dlnxm_dlnk(Ntable.Ntheta,
                                redshift.shear_nbin,
                                redshift.shear_nbin,
                                arma::fill::zeros);
  dlnxi_dlnk_cubes(k, dlnxp_dlnk, dlnxm_dlnk);
  return py::make_tuple(carma::cube_to_arr(dlnxp_dlnk),
                        carma::cube_to_arr(dlnxm_dlnk));
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// dlnxi_pm/dlnk at many wavenumbers, stacked by to_np4d from one
// dlnxi_dlnk_cubes call per k (serial loop; each call is already a full
// batch over pairs and bins).
//
// Parameters:
//   k - wavenumbers in (Mpc/h)^-1; an empty array, or any k(m) that is
//       NaN, infinite or <= 0, aborts (spdlog::critical + exit)
//
// Returns:
//   (xi+, xi-) tuple of numpy arrays of shape
//   (nk, Ntheta, shear_nbin, shear_nbin): leading axis = wavenumber,
//   both bin orderings filled (xi is symmetric)
// ---------------------------------------------------------------------------
py::tuple dlnxi_dlnk_pm_tomo_limber_cpp(
    const arma::Col<double> k    // wavenumbers in (Mpc/h)^-1
  )
{
  const int nk = static_cast<int>(k.n_elem);
  if (!(nk > 0)) {
    spdlog::critical("{}: k array size = {}",
                     "dlnxi_dlnk_pm_tomo_limber_cpp", nk);
    exit(1);
  }

  // one (Ntheta, nbin, nbin) cube per wavenumber, each from one full
  // batch over pairs and angular bins
  arma::field<arma::Cube<double>> dlnxp_dlnk(nk);
  arma::field<arma::Cube<double>> dlnxm_dlnk(nk);
  for (int m=0; m<nk; m++) {
    arma::Cube<double> tdlnxp_dlnk(Ntable.Ntheta,
                                   redshift.shear_nbin,
                                   redshift.shear_nbin,
                                   arma::fill::zeros);
    arma::Cube<double> tdlnxm_dlnk(Ntable.Ntheta,
                                   redshift.shear_nbin,
                                   redshift.shear_nbin,
                                   arma::fill::zeros);
    dlnxi_dlnk_cubes(k(m), tdlnxp_dlnk, tdlnxm_dlnk);
    dlnxp_dlnk(m) = tdlnxp_dlnk;
    dlnxm_dlnk(m) = tdlnxm_dlnk;
  }

  // conversion: the cubes stacked along a leading wavenumber axis
  return py::make_tuple(to_np4d(dlnxp_dlnk), to_np4d(dlnxm_dlnk));
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// DERIVATIVE dlnX/dlnk (2011.06469 eq 17) - FOURIER SPACE
//
// The same log-response dlnX/dlnk = (dX/dlnk)/X as the REAL SPACE
// banner above, for X = C_l^ss.
//
// In Limber each (k, l) pair maps onto one line-of-sight node
// chi = (l + 1/2)/k, so dC/dlnk is a single evaluation of the C_l
// integrand at that node (see dC_ss_dlnk_tomo_limber in
// cosmo2D_scuts.c); the value is 0 when the node falls outside the
// source support.
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Shared batch engine of the two dlnC_ss_dlnk_tomo_limber_cpp overloads:
// dlnC = dC/C computed exactly on the (ln k, ell) grid by the normalized
// mode of dC_ss_dlnk_tomo_limber_work, indexed [2][NSIZE][nk][nl] with
// row nz the pair (Z1(nz), Z2(nz)). The caller owns (and frees) the
// returned array.
//
// Parameters:
//   lnkx  - ln k grid values (length nk), k in (Mpc/h)^-1
//   nk    - number of k values
//   lx    - multipole values (length nl)
//   nl    - number of multipole values
//   NSIZE - number of tomo shear power spectra
//
// Returns:
//   malloc4d array [2][NSIZE][nk][nl] ([0] = EE, [1] = BB)
// ---------------------------------------------------------------------------
static double**** dlnC_ss_dlnk_grid(
    const double* lnkx, // ln k grid values (length nk), k in (Mpc/h)^-1
    const int nk,       // number of k values
    const double* lx,   // multipole values (length nl)
    const int nl,       // number of multipole values
    const int NSIZE     // number of tomo shear power spectra
  )
{
  double**** dlnC = (double****) malloc4d(2, NSIZE, nk, nl);
  dC_ss_dlnk_tomo_limber_work(lnkx, nk, lx, nl, NSIZE, 1, dlnC);
  return dlnC;
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// dlnC_ss/dlnk at one (k, l) for the (ni, nj) source pair in either
// ordering; 0 when the Limber node chi = (l + 1/2)/k falls outside the
// source support.
//
// Point diagnostic: runs the full batch of dlnC_ss_dlnk_grid at a
// single (k, l) and reads one entry, so it pays the whole-tomography
// batch cost per call. Loops over (k, l, ni, nj) should call the array
// overload once and index the returned arrays instead.
//
// Parameters:
//   k  - wavenumber in (Mpc/h)^-1; a k that is NaN, infinite or <= 0
//        aborts (spdlog::critical + exit)
//   l  - multipole; an l that is NaN, infinite or <= 0 aborts
//   ni - first source redshift bin; outside [0, shear_nbin) aborts
//   nj - second source redshift bin; same validation as ni
//
// Returns:
//   (EE, BB) tuple of doubles
// ---------------------------------------------------------------------------
py::tuple dlnC_ss_dlnk_tomo_limber_cpp(
    const double k,   // wavenumber in (Mpc/h)^-1
    const double l,   // multipole
    const int ni,     // first source redshift bin
    const int nj      // second source redshift bin
  )
{
  // validation: the engine takes ln k and ln l, and the pair must lie
  // inside the tomography
  if (!std::isfinite(k) || k <= 0.0) {
    spdlog::critical("{}: k = {} not positive",
                     "dlnC_ss_dlnk_tomo_limber_cpp", k);
    exit(1);
  }
  if (!std::isfinite(l) || l <= 0.0) {
    spdlog::critical("{}: l = {} not positive",
                     "dlnC_ss_dlnk_tomo_limber_cpp", l);
    exit(1);
  }
  if (ni < 0 || ni > redshift.shear_nbin - 1 ||
      nj < 0 || nj > redshift.shear_nbin - 1) {
    spdlog::critical("{}: invalid bin input (ni, nj) = ({}, {})",
                     "dlnC_ss_dlnk_tomo_limber_cpp", ni, nj);
    exit(1);
  }

  // computation: a one-point (k, l) batch over every pair, then the
  // entry of the requested pair
  const int NSIZE = tomo.shear_Npowerspectra;
  if (NSIZE <= 0) {
    spdlog::critical("no shear spectra: initialize source tomography");
    exit(1);
  }
  const double lnkx = std::log(k);
  const double lx = l;
  double**** dlnC = dlnC_ss_dlnk_grid(&lnkx, 1, &lx, 1, NSIZE);
  const std::unique_ptr<void, decltype(&std::free)> dlnC_guard(dlnC, &std::free);
  const int q = N_shear(ni, nj); // symmetric: any (ni, nj) ordering works
  const double CEE = dlnC[0][q][0][0];
  const double CBB = dlnC[1][q][0][0];
  return py::make_tuple(CEE, CBB);
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// dlnC_ss/dlnk on a (k, l) grid, scattered from one dlnC_ss_dlnk_grid
// call; only the enumerated Z1 <= Z2 ordering is filled, the reversed
// entries stay zero.
//
// Parameters:
//   k - wavenumbers in (Mpc/h)^-1; an empty array, or any k(m) that is
//       NaN, infinite or <= 0, aborts (spdlog::critical + exit)
//   l - multipoles; an empty array, or any l(i) that is NaN, infinite
//       or <= 0, aborts
//
// Returns:
//   (EE, BB) tuple of numpy arrays of shape
//   (nk, nl, shear_nbin, shear_nbin): leading axis = wavenumber, then
//   multipole, then the source bin pair
// ---------------------------------------------------------------------------
py::tuple dlnC_ss_dlnk_tomo_limber_cpp(
    const arma::Col<double> k,   // wavenumbers in (Mpc/h)^-1
    const arma::Col<double> l    // multipoles
  )
{
  // validation: both arrays nonempty
  const int nl = static_cast<int>(l.n_elem);
  const int nk = static_cast<int>(k.n_elem);
  if (!(nl > 0)) {
    spdlog::critical("{}: l array size = {}",
                     "dlnC_ss_dlnk_tomo_limber_cpp", nl);
    exit(1);
  }
  if (!(nk > 0)) {
    spdlog::critical("{}: k array size = {}",
                     "dlnC_ss_dlnk_tomo_limber_cpp", nk);
    exit(1);
  } 

  // C copies of the grid, ln k and l, each entry checked finite and
  // positive (the engine takes logarithms)
  const int NSIZE = tomo.shear_Npowerspectra;
  if (NSIZE <= 0) {
    spdlog::critical("no shear spectra: initialize source tomography");
    exit(1);
  }
  double* lnkx = (double*) malloc1d(nk);
  const std::unique_ptr<void, decltype(&std::free)> lnkx_guard(lnkx, &std::free);
  for (int m=0; m<nk; m++) {
    if (!std::isfinite(k(m)) || k(m) <= 0.0) {
      spdlog::critical("{}: k({}) = {} not positive",
                       "dlnC_ss_dlnk_tomo_limber_cpp", m, k(m));
      exit(1);
    }
    lnkx[m] = std::log(k(m));
  }
  double* lx = (double*) malloc1d(nl);
  const std::unique_ptr<void, decltype(&std::free)> lx_guard(lx, &std::free);
  for (int i=0; i<nl; i++) {
    if (!std::isfinite(l(i)) || l(i) <= 0.0) {
      spdlog::critical("{}: l({}) = {} not positive",
                       "dlnC_ss_dlnk_tomo_limber_cpp", i, l(i));
      exit(1);
    }
    lx[i] = l(i);
  }

  // computation: one batch over the whole (k, l) grid
  double**** dlnC = dlnC_ss_dlnk_grid(lnkx, nk, lx, nl, NSIZE);
  const std::unique_ptr<void, decltype(&std::free)> dlnC_guard(dlnC, &std::free);

  // conversion: one (nl, nbin, nbin) cube per k, stacked along a
  // leading wavenumber axis
  arma::field<arma::Cube<double>> dlnCEEdlnk(nk);
  arma::field<arma::Cube<double>> dlnCBBdlnk(nk);
  for (int m=0; m<nk; m++) {
    arma::Cube<double> EE(l.n_elem,
                          redshift.shear_nbin,
                          redshift.shear_nbin,
                          arma::fill::zeros);
    arma::Cube<double> BB(l.n_elem,
                          redshift.shear_nbin,
                          redshift.shear_nbin,
                          arma::fill::zeros);
    for (int nz=0; nz<NSIZE; nz++) {
      for (int i=0; i<nl; i++) {
        EE(i, Z1(nz), Z2(nz)) = dlnC[0][nz][m][i];
        BB(i, Z1(nz), Z2(nz)) = dlnC[1][nz][m][i];
      }
    }
    dlnCEEdlnk(m) = EE;
    dlnCBBdlnk(m) = BB;
  }

  return py::make_tuple(to_np4d(dlnCEEdlnk), to_np4d(dlnCBBdlnk));
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// RESPONSE FUNCTION RF (2011.06469 eq 17) - REAL SPACE
//
// The scale-cut statistic. For a data point of observable X,
//
//   RF(kmax) = int_{-inf}^{ln kmax} dlnk |dlnX/dlnk|
//              / int_{-inf}^{+inf} dlnk |dlnX/dlnk|
//
// is the fraction of the point's total log-k response accumulated
// below kmax; 1 - RF(kmax) is the share riding on scales above kmax,
// where the power-spectrum modeling (nonlinearity, baryons) is not
// trusted.
//
// Per-point cuts come from solving RF(kk) = alpha downstream of these
// exports (neither this file nor cosmo2D_scuts.c root-finds; see the
// cosmo2D_scuts.c preamble). kk is the wavenumber below which the
// point has accumulated fraction alpha of its response, and 2011.06469
// keeps the point when kk <= kmax.
//
// This family: X = xi_pm(theta).
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Shared batch engine of the two RF_xi_tomo_limber_cpp overloads:
// RF computed by RF_xi_tomo_limber_work on the ln kmax grid, indexed
// [2][NSIZE][nk][Ntheta] with row nz the pair (Z1(nz), Z2(nz)). The
// caller owns (and frees) the returned array.
//
// Parameters:
//   lnkmaxx - ln kmax values (length nk), k in (Mpc/h)^-1
//   nk      - number of kmax values
//   NSIZE   - number of tomo shear power spectra
//
// Returns:
//   malloc4d array [2][NSIZE][nk][Ntheta] ([0] = xi+, [1] = xi-)
// ---------------------------------------------------------------------------
static double**** RF_xi_grid(
    const double* lnkmaxx, // ln kmax values (length nk), k in (Mpc/h)^-1
    const int nk,          // number of kmax values
    const int NSIZE        // number of tomo shear power spectra
  )
{
  double**** RF = (double****) malloc4d(2, NSIZE, nk, Ntable.Ntheta);
  RF_xi_tomo_limber_work(lnkmaxx, nk, NSIZE, RF);
  return RF;
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Real-space response function RF(kmax, theta_nt) (2011.06469 eq 17)
// for the (ni, nj) source pair in either ordering.
//
// Point diagnostic: runs the full batch of RF_xi_grid at a single kmax
// and reads one entry, so it pays the whole-tomography batch cost per
// call. Loops over (kmax, nt, ni, nj) should call the array overload
// once and index the returned arrays instead.
//
// Parameters:
//   k  - cutoff wavenumber kmax in (Mpc/h)^-1; a k that is NaN,
//        infinite or <= 0 aborts (spdlog::critical + exit)
//   nt - angular bin index; outside [0, Ntheta) aborts
//   ni - first source redshift bin; outside [0, shear_nbin) aborts
//   nj - second source redshift bin; same validation as ni
//
// Returns:
//   (RF for xi+, RF for xi-) tuple of doubles
// ---------------------------------------------------------------------------
py::tuple RF_xi_tomo_limber_cpp(
    const double k,   // cutoff wavenumber kmax in (Mpc/h)^-1
    const int nt,     // angular bin index (0..Ntheta-1)
    const int ni,     // first source redshift bin
    const int nj      // second source redshift bin
  )
{
  // validation: the engine takes ln kmax, and the angular bin and the
  // pair must exist
  if (!std::isfinite(k) || k <= 0.0) {
    spdlog::critical("{}: k = {} not positive",
                     "RF_xi_tomo_limber_cpp", k);
    exit(1);
  }
  if (nt < 0 || nt > Ntable.Ntheta - 1) {
    spdlog::critical("{}: invalid angular bin input nt = {}",
                     "RF_xi_tomo_limber_cpp", nt);
    exit(1);
  }
  if (ni < 0 || ni > redshift.shear_nbin - 1 ||
      nj < 0 || nj > redshift.shear_nbin - 1) {
    spdlog::critical("{}: invalid bin input (ni, nj) = ({}, {})",
                     "RF_xi_tomo_limber_cpp", ni, nj);
    exit(1);
  }

  // computation: a one-kmax batch over every pair and angular bin, then
  // the entry of the requested (nt, pair)
  const int NSIZE = tomo.shear_Npowerspectra;
  if (NSIZE <= 0) {
    spdlog::critical("no shear spectra: initialize source tomography");
    exit(1);
  }
  const double lnkmax = std::log(k);
  double**** RF = RF_xi_grid(&lnkmax, 1, NSIZE);
  const std::unique_ptr<void, decltype(&std::free)> RF_guard(RF, &std::free);
  const int q = N_shear(ni, nj); // symmetric: any (ni, nj) ordering works
  const double RFXIP = RF[0][q][0][nt];
  const double RFXIM = RF[1][q][0][nt];
  return py::make_tuple(RFXIP, RFXIM);
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Real-space response function RF(kmax, theta) (2011.06469 eq 17) on a
// kmax grid, scattered from one RF_xi_grid call with both bin orderings
// filled (xi is symmetric).
//
// Parameters:
//   k - cutoff wavenumbers kmax in (Mpc/h)^-1; an empty array, or any
//       k(m) that is NaN, infinite or <= 0, aborts (spdlog::critical +
//       exit)
//
// Returns:
//   (xi+, xi-) tuple of numpy arrays of shape
//   (nk, Ntheta, shear_nbin, shear_nbin): leading axis = kmax, then
//   angular bin, then the source bin pair
// ---------------------------------------------------------------------------
py::tuple RF_xi_tomo_limber_cpp(
    const arma::Col<double> k    // cutoff wavenumbers kmax in (Mpc/h)^-1
  )
{
  // validation: a nonempty kmax array
  const int nk = static_cast<int>(k.n_elem);
  if (!(nk > 0)) {
    spdlog::critical("{}: k array size = {}", "RF_xi_tomo_limber_cpp", nk);
    exit(1);
  }

  // C copy of ln kmax, each kmax checked finite and positive
  const int NSIZE = tomo.shear_Npowerspectra;
  if (NSIZE <= 0) {
    spdlog::critical("no shear spectra: initialize source tomography");
    exit(1);
  }
  double* lnkmaxx = (double*) malloc1d(nk);
  const std::unique_ptr<void, decltype(&std::free)> lnkmaxx_guard(lnkmaxx, &std::free);
  for (int m=0; m<nk; m++) {
    if (!std::isfinite(k(m)) || k(m) <= 0.0) {
      spdlog::critical("{}: k({}) = {} not positive",
                       "RF_xi_tomo_limber_cpp", m, k(m));
      exit(1);
    }
    lnkmaxx[m] = std::log(k(m));
  }

  // computation: one batch over every kmax
  double**** RF = RF_xi_grid(lnkmaxx, nk, NSIZE);
  const std::unique_ptr<void, decltype(&std::free)> RF_guard(RF, &std::free);

  // conversion: one (Ntheta, nbin, nbin) cube per kmax, both bin
  // orderings filled, stacked along a leading kmax axis
  arma::field<arma::Cube<double>> RFXIP(nk);
  arma::field<arma::Cube<double>> RFXIM(nk);
  for (int m=0; m<nk; m++) {
    arma::Cube<double> XP(Ntable.Ntheta,
                          redshift.shear_nbin,
                          redshift.shear_nbin,
                          arma::fill::zeros);
    arma::Cube<double> XM(Ntable.Ntheta,
                          redshift.shear_nbin,
                          redshift.shear_nbin,
                          arma::fill::zeros);
    for (int nz=0; nz<NSIZE; nz++) {
      const int z1 = Z1(nz);
      const int z2 = Z2(nz);
      for (int i=0; i<Ntable.Ntheta; i++) {
        XP(i,z1,z2) = RF[0][nz][m][i];
        XP(i,z2,z1) = XP(i,z1,z2);
        XM(i,z1,z2) = RF[1][nz][m][i];
        XM(i,z2,z1) = XM(i,z1,z2);
      }
    }
    RFXIP(m) = XP;
    RFXIM(m) = XM;
  }

  return py::make_tuple(to_np4d(RFXIP), to_np4d(RFXIM));
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// RESPONSE FUNCTION RF (2011.06469 eq 17) - FOURIER SPACE
//
// The same statistic as the REAL SPACE banner above - RF(kmax) =
// (response below kmax) / (total response), from integrating
// |dlnX/dlnk| in ln k - for X = C_l^ss per multipole.
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Shared batch engine of the two RF_C_ss_tomo_limber_cpp overloads:
// RF computed by RF_C_ss_tomo_limber_work on the (ln kmax, ell) grid,
// indexed [2][NSIZE][nk][nl] with row nz the pair (Z1(nz), Z2(nz)).
// The caller owns (and frees) the returned array.
//
// Parameters:
//   lnkmaxx - ln kmax values (length nk), k in (Mpc/h)^-1
//   nk      - number of kmax values
//   lx      - multipole values (length nl)
//   nl      - number of multipole values
//   NSIZE   - number of tomo shear power spectra
//
// Returns:
//   malloc4d array [2][NSIZE][nk][nl] ([0] = EE, [1] = BB)
// ---------------------------------------------------------------------------
static double**** RF_C_ss_grid(
    const double* lnkmaxx, // ln kmax values (length nk), k in (Mpc/h)^-1
    const int nk,          // number of kmax values
    const double* lx,      // multipole values (length nl)
    const int nl,          // number of multipole values
    const int NSIZE        // number of tomo shear power spectra
  )
{
  double**** RF = (double****) malloc4d(2, NSIZE, nk, nl);
  RF_C_ss_tomo_limber_work(lnkmaxx, nk, lx, nl, NSIZE, RF);
  return RF;
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Fourier-space response function RF(kmax, l) (2011.06469 eq 17) for
// the (ni, nj) source pair in either ordering.
//
// Point diagnostic: runs the full batch of RF_C_ss_grid at a single
// (kmax, l) and reads one entry, so it pays the whole-tomography batch
// cost per call. Loops over (kmax, l, ni, nj) should call the array
// overload once and index the returned arrays instead.
//
// Parameters:
//   k  - cutoff wavenumber kmax in (Mpc/h)^-1; a k that is NaN,
//        infinite or <= 0 aborts (spdlog::critical + exit)
//   l  - multipole; an l that is NaN, infinite or <= 0 aborts
//   ni - first source redshift bin; outside [0, shear_nbin) aborts
//   nj - second source redshift bin; same validation as ni
//
// Returns:
//   (RF for EE, RF for BB) tuple of doubles
// ---------------------------------------------------------------------------
py::tuple RF_C_ss_tomo_limber_cpp(
    const double k,   // cutoff wavenumber kmax in (Mpc/h)^-1
    const double l,   // multipole
    const int ni,     // first source redshift bin
    const int nj      // second source redshift bin
  )
{
  // validation: the engine takes ln kmax and ln l, and the pair must lie
  // inside the tomography
  if (!std::isfinite(k) || k <= 0.0) {
    spdlog::critical("{}: k = {} not positive",
                     "RF_C_ss_tomo_limber_cpp", k);
    exit(1);
  }
  if (!std::isfinite(l) || l <= 0.0) {
    spdlog::critical("{}: l = {} not positive",
                     "RF_C_ss_tomo_limber_cpp", l);
    exit(1);
  }
  if (ni < 0 || ni > redshift.shear_nbin - 1 ||
      nj < 0 || nj > redshift.shear_nbin - 1) {
    spdlog::critical("{}: invalid bin input (ni, nj) = ({}, {})",
                     "RF_C_ss_tomo_limber_cpp", ni, nj);
    exit(1);
  }

  // computation: a one-point (kmax, l) batch over every pair, then the
  // entry of the requested pair
  const int NSIZE = tomo.shear_Npowerspectra;
  if (NSIZE <= 0) {
    spdlog::critical("no shear spectra: initialize source tomography");
    exit(1);
  }
  const double lnkmax = std::log(k);
  const double lx = l;
  double**** RF = RF_C_ss_grid(&lnkmax, 1, &lx, 1, NSIZE);
  const std::unique_ptr<void, decltype(&std::free)> RF_guard(RF, &std::free);
  const int q = N_shear(ni, nj); // symmetric: any (ni, nj) ordering works
  const double RFEE = RF[0][q][0][0];
  const double RFBB = RF[1][q][0][0];
  return py::make_tuple(RFEE, RFBB);
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Fourier-space response function RF(kmax, l) (2011.06469 eq 17) on a
// (kmax, l) grid, scattered from one RF_C_ss_grid call; only the
// enumerated Z1 <= Z2 ordering is filled, the reversed entries stay
// zero.
//
// Parameters:
//   k - cutoff wavenumbers kmax in (Mpc/h)^-1; an empty array, or any
//       k(m) that is NaN, infinite or <= 0, aborts (spdlog::critical +
//       exit)
//   l - multipoles; an empty array, or any l(i) that is NaN, infinite
//       or <= 0, aborts
//
// Returns:
//   (EE, BB) tuple of numpy arrays of shape
//   (nk, nl, shear_nbin, shear_nbin): leading axis = kmax, then
//   multipole, then the source bin pair
// ---------------------------------------------------------------------------
py::tuple RF_C_ss_tomo_limber_cpp(
    const arma::Col<double> k,   // cutoff wavenumbers kmax in (Mpc/h)^-1
    const arma::Col<double> l    // multipoles
  )
{
  // validation: both arrays nonempty
  const int nl = static_cast<int>(l.n_elem);
  const int nk = static_cast<int>(k.n_elem);
  if (!(nl > 0)) {
    spdlog::critical("{}: l array size = {}",
                     "RF_C_ss_tomo_limber_cpp", nl);
    exit(1);
  }
  if (!(nk > 0)) {
    spdlog::critical("{}: k array size = {}",
                     "RF_C_ss_tomo_limber_cpp", nk);
    exit(1);
  } 

  // C copies of the grid, ln kmax and l, each entry checked finite and
  // positive (the engine takes logarithms)
  const int NSIZE = tomo.shear_Npowerspectra;
  if (NSIZE <= 0) {
    spdlog::critical("no shear spectra: initialize source tomography");
    exit(1);
  }
  double* lnkmaxx = (double*) malloc1d(nk);
  const std::unique_ptr<void, decltype(&std::free)> lnkmaxx_guard(lnkmaxx, &std::free);
  for (int m=0; m<nk; m++) {
    if (!std::isfinite(k(m)) || k(m) <= 0.0) {
      spdlog::critical("{}: k({}) = {} not positive",
                       "RF_C_ss_tomo_limber_cpp", m, k(m));
      exit(1);
    }
    lnkmaxx[m] = std::log(k(m));
  }
  double* lx = (double*) malloc1d(nl);
  const std::unique_ptr<void, decltype(&std::free)> lx_guard(lx, &std::free);
  for (int i=0; i<nl; i++) {
    if (!std::isfinite(l(i)) || l(i) <= 0.0) {
      spdlog::critical("{}: l({}) = {} not positive",
                       "RF_C_ss_tomo_limber_cpp", i, l(i));
      exit(1);
    }
    lx[i] = l(i);
  }

  // computation: one batch over the whole (kmax, l) grid
  double**** RF = RF_C_ss_grid(lnkmaxx, nk, lx, nl, NSIZE);
  const std::unique_ptr<void, decltype(&std::free)> RF_guard(RF, &std::free);

  // conversion: one (nl, nbin, nbin) cube per kmax, stacked along a
  // leading kmax axis
  arma::field<arma::Cube<double>> RFEE(nk);
  arma::field<arma::Cube<double>> RFBB(nk);
  for (int m=0; m<nk; m++) {
    arma::Cube<double> EE(l.n_elem,
                          redshift.shear_nbin,
                          redshift.shear_nbin,
                          arma::fill::zeros);
    arma::Cube<double> BB(l.n_elem,
                          redshift.shear_nbin,
                          redshift.shear_nbin,
                          arma::fill::zeros);
    for (int nz=0; nz<NSIZE; nz++) {
      for (int i=0; i<nl; i++) {
        EE(i, Z1(nz), Z2(nz)) = RF[0][nz][m][i];
        BB(i, Z1(nz), Z2(nz)) = RF[1][nz][m][i];
      }
    }
    RFEE(m) = EE;
    RFBB(m) = BB;
  }

  return py::make_tuple(to_np4d(RFEE), to_np4d(RFBB));
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// UV-FRACTION SCALE CUT: FOURIER C_gg (arXiv:2603.13031)
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// The Fourier gg spectra at the data-vector band centers (like.ell)
// with the k window of the UV-fraction scale cuts (arXiv:2603.13031):
// the IR part (keep_ir = 1, modes k <= kmax/D(z)) or the UV part
// (keep_ir = 0), or the full spectra for kmax <= 0. Engine:
// C_gg_kwindow_tomo_ells (cosmo2D_scuts.c). The two parts add up to
// the full spectra; this is the diagnostic that checks it.
//
// Parameters:
//   kmax    - cut at z = 0 in h/Mpc; kmax <= 0 = no window; a NaN or
//             infinite kmax aborts (spdlog::critical + exit)
//   keep_ir - 1 = IR part, 0 = UV part; anything else aborts
//
// Returns:
//   (autos, pairs) tuple of numpy arrays, shapes
//   (clustering_Npowerspectra, nell) and (gg_cross_npairs, nell)
// ---------------------------------------------------------------------------
py::tuple C_gg_kwindow_tomo_cpp(
    const double kmax,   // cut at z = 0 in h/Mpc (<= 0: no window)
    const int keep_ir    // 1 = IR part, 0 = UV part
  )
{
  // validation: a finite kmax, keep_ir a flag, and the multipoles must
  // exist
  if (!std::isfinite(kmax)) {
    spdlog::critical("kmax = {} (must be finite)", kmax);
    exit(1);
  }
  if (keep_ir != 0 && keep_ir != 1) {
    spdlog::critical("{}: keep_ir = {} (0 or 1)",
                     "C_gg_kwindow_tomo_cpp", keep_ir);
    exit(1);
  }
  const int nell = like.Ncl;
  if (nell < 1 || NULL == like.ell) {
    spdlog::critical("{}: no Fourier band centers (init_binning_fourier"
                     " or init_binning_fourier_ells)", "C_gg_kwindow_tomo_cpp");
    exit(1);
  }

  // computation: autos, then the cross pairs when a pair list is set
  const int nautos = tomo.clustering_Npowerspectra;
  const int npairs = get_gg_cross_npairs();
  double** ca = (double**) malloc2d(nautos, nell);
  const std::unique_ptr<void, decltype(&std::free)> ca_guard(ca, &std::free);
  double** cx = (npairs > 0) ? (double**) malloc2d(npairs, nell) : NULL;
  const std::unique_ptr<void, decltype(&std::free)> cx_guard(cx, &std::free);
  C_gg_kwindow_tomo_ells(kmax, keep_ir, like.ell, nell, ca, cx);

  matrix auto_spectra(nautos, nell);
  matrix cross_spectra(npairs, nell);
  for (int i=0; i<nell; i++) {
    for (int s=0; s<nautos; s++) {
      auto_spectra(s, i) = ca[s][i];
    }
    for (int n=0; n<npairs; n++) {
      cross_spectra(n, i) = cx[n][i];
    }
  }

  return py::make_tuple(carma::mat_to_arr(auto_spectra),
                        carma::mat_to_arr(cross_spectra));
}

// ---------------------------------------------------------------------------
// The white-noise correction alone, at the data-vector band centers:
// what C_gg_kwindow_white_noise_ells (nonlimber/cosmo2D_nonlimber_svd.c)
// adds to the low-rank IR spectra at this kmax - the one-loop constant's
// finite-k IR projection minus its Limber-step one.
//
// C_gg_kwindow_tomo_cpp already applies it; this export isolates it for
// notebooks and the scale-cut tests, which compare it against an
// independent quadrature. Zero unless the low-rank engine runs with
// one-loop galaxies. For the model of the last evaluation.
//
// Side effects: turns the global k window gg_kwin on around the call
// and off again before it returns.
//
// Parameters:
//   kmax - the cut at z = 0 in h/Mpc; must be finite and > 0
//
// Returns:
//   (autos, pairs) tuple of numpy arrays, shapes
//   (clustering_Npowerspectra, nell) and (gg_cross_npairs, nell)
// ---------------------------------------------------------------------------
py::tuple C_gg_kwindow_white_noise_cpp(
    const double kmax    // cut at z = 0 in h/Mpc
  )
{
  // validation: a finite, positive cut (the correction exists only
  // under the window) and the Fourier band centers
  if (!std::isfinite(kmax)) {
    spdlog::critical("kmax = {} (must be finite)", kmax);
    exit(1);
  }
  if (!(kmax > 0.0)) {
    spdlog::critical("{}: kmax = {} (h/Mpc, must be > 0)",
                     "C_gg_kwindow_white_noise_cpp", kmax);
    exit(1);
  }
  const int nell = like.Ncl;
  if (nell < 1 || NULL == like.ell) {
    spdlog::critical("{}: no Fourier band centers (init_binning_fourier"
                     " or init_binning_fourier_ells)", "C_gg_kwindow_white_noise_cpp");
    exit(1);
  }

  // zeroed outputs: the engine adds the correction into them and leaves
  // them at zero when none applies
  const int nautos = tomo.clustering_Npowerspectra;
  const int npairs = get_gg_cross_npairs();
  double** ca = (double**) malloc2d(nautos, nell);
  const std::unique_ptr<void, decltype(&std::free)> ca_guard(ca, &std::free);
  double** cx = (npairs > 0) ? (double**) malloc2d(npairs, nell) : NULL;
  const std::unique_ptr<void, decltype(&std::free)> cx_guard(cx, &std::free);
  zero2d(ca, nautos, nell);
  if (cx != NULL) {
    zero2d(cx, npairs, nell);
  }

  // computation: the engine requires the IR window; only the non-Limber
  // gg path carries the correction
  set_gg_kwindow(kmax, 1);
  if (0 == like.adopt_limber[LIMBER_GG]) {
    C_gg_kwindow_white_noise_ells(like.ell, nell, ca, cx);
  }
  unset_gg_kwindow();

  // conversion to (autos, pairs) matrices
  matrix auto_correction(nautos, nell);
  matrix cross_correction(npairs, nell);
  for (int i=0; i<nell; i++) {
    for (int s=0; s<nautos; s++) {
      auto_correction(s, i) = ca[s][i];
    }
    for (int n=0; n<npairs; n++) {
      cross_correction(n, i) = cx[n][i];
    }
  }

  return py::make_tuple(carma::mat_to_arr(auto_correction),
                        carma::mat_to_arr(cross_correction));
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// The UV-fraction scale cuts (arXiv:2603.13031) of the Fourier gg
// spectra at the data-vector band centers (like.ell): per band power
// the fraction |C_l^UV|/(|C_l^UV| + |C_l^IR|) of signal above the cut
// kmax/D(z), and the bands kept below alpha, for the cosmology and
// nuisances of the model's last evaluation. The engine is
// gg_scale_cuts_tomo_ells_work (cosmo2D_scuts.c, where the criterion
// is explained); this wrapper validates, allocates and converts.
//
// The cuts are a diagnostic of that evaluated model: downstream
// analysis fixes the selected data and covariance rows and evaluates
// the full theory on them. The k window is never applied to measured
// spectra, and ordinary data-vector evaluations run without it.
//
// Spectrum rows s: the autos 0 .. clustering_Npowerspectra - 1, then
// the cross pairs in the order of the gg-cross block. Row s, column i
// is therefore entry nell*s + i counted from the first entry of the gg
// block of the data vector (the gg-cross block follows the gg block).
//
// Parameters:
//   kmax  - cuts at z = 0 in h/Mpc, strictly ascending; an empty array,
//           or any kmax that is NaN, infinite or <= 0, aborts
//           (spdlog::critical + exit); the engine checks the order
//   alpha - allowed UV fraction, in (0, 1)
//
// Returns:
//   dict of numpy arrays; kmax and ell come out of CARMA as one-column
//   arrays (np.ravel gives the 1d arrays):
//     kmax        (nk, 1)              the cuts, as passed
//     alpha       float
//     ell         (nell, 1)            the band centers
//     nautos      int                  rows 0 .. nautos - 1 are autos
//     lmax        (nspec, nk)          center of the last band kept
//                                      (0 when no band survives)
//     mask        (nspec, nell, nk)    1 = band kept, 0 = cut
//     uv_fraction (nspec, nell, nk)    |C^UV|/(|C^UV| + |C^IR|)
//     full        (nspec, nell)        the full spectra
//     ir          (nspec, nell, nk)    the IR parts
// ---------------------------------------------------------------------------
py::dict gg_scale_cuts_tomo_cpp(
    const arma::Col<double> kmax,   // cuts at z = 0 in h/Mpc
    const double alpha              // allowed UV fraction
  )
{
  // validation: every kmax finite and positive, a nonempty kmax array
  // and the Fourier band centers (the engine checks the kmax order
  // and alpha)
  for (arma::uword i = 0; i < kmax.n_elem; i++) {
    if (!std::isfinite(kmax(i)) || kmax(i) <= 0.0) {
      spdlog::critical("kmax[{}] = {} (must be finite and > 0)", i, kmax(i));
      exit(1);
    }
  }
  const int nk = static_cast<int>(kmax.n_elem);
  if (nk < 1) {
    spdlog::critical("{}: empty kmax array", "gg_scale_cuts_tomo_cpp");
    exit(1);
  }
  const int nell = like.Ncl;
  if (nell < 1 || NULL == like.ell) {
    spdlog::critical("{}: no Fourier band centers (init_binning_fourier"
                     " or init_binning_fourier_ells)", "gg_scale_cuts_tomo_cpp");
    exit(1);
  }
  const int nautos = tomo.clustering_Npowerspectra;
  const int nspec  = nautos + get_gg_cross_npairs();

  // allocation: a C copy of the cuts and the engine's output arrays
  // (layouts in the gg_scale_cuts_tomo_ells_work header)
  double* kv = (double*) malloc1d(nk);
  const std::unique_ptr<void, decltype(&std::free)> kv_guard(kv, &std::free);
  for (int m=0; m<nk; m++) {
    kv[m] = kmax(m);
  }

  double** full    = (double**) malloc2d(nspec, nell);
  const std::unique_ptr<void, decltype(&std::free)> full_guard(full, &std::free);
  double*** ir     = (double***) malloc3d(nk, nspec, nell);
  const std::unique_ptr<void, decltype(&std::free)> ir_guard(ir, &std::free);
  double*** uvfrac = (double***) malloc3d(nk, nspec, nell);
  const std::unique_ptr<void, decltype(&std::free)> uvfrac_guard(uvfrac, &std::free);
  int** nkeep      = (int**) malloc2d_int(nk, nspec);
  const std::unique_ptr<void, decltype(&std::free)> nkeep_guard(nkeep, &std::free);

  gg_scale_cuts_tomo_ells_work(kv, nk, alpha, like.ell, nell,
                               full, ir, uvfrac, nkeep);

  // conversion: (spectrum, band, cut) arrays; the kept bands of each
  // spectrum and cut are the prefix of length nkeep
  vector ell(nell);
  for (int i=0; i<nell; i++) {
    ell(i) = like.ell[i];
  }

  matrix full_spectra(nspec, nell);
  matrix last_kept_ell(nspec, nk);
  cube ir_spectra(nspec, nell, nk);
  cube uv_fraction(nspec, nell, nk);
  cube keep_mask(nspec, nell, nk);
  for (int s=0; s<nspec; s++) {
    for (int i=0; i<nell; i++) {
      full_spectra(s, i) = full[s][i];
    }
  }

  for (int m=0; m<nk; m++) {
    for (int s=0; s<nspec; s++) {
      last_kept_ell(s, m) = (nkeep[m][s] > 0) ? like.ell[nkeep[m][s] - 1] : 0.0;
      for (int i=0; i<nell; i++) {
        ir_spectra(s, i, m) = ir[m][s][i];
        uv_fraction(s, i, m) = uvfrac[m][s][i];
        keep_mask(s, i, m)  = (i < nkeep[m][s]) ? 1.0 : 0.0;
      }
    }
  }


  vector cut_wavenumbers = kmax;
  py::dict out;
  out["kmax"]        = carma::col_to_arr(cut_wavenumbers);
  out["alpha"]       = alpha;
  out["ell"]         = carma::col_to_arr(ell);
  out["nautos"]      = nautos;
  out["lmax"]        = carma::mat_to_arr(last_kept_ell);
  out["mask"]        = carma::cube_to_arr(keep_mask);
  out["uv_fraction"] = carma::cube_to_arr(uv_fraction);
  out["full"]        = carma::mat_to_arr(full_spectra);
  out["ir"]          = carma::cube_to_arr(ir_spectra);
  return out;
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// The Fourier gg spectra with the k window at multipoles the caller
// chooses: C_gg_kwindow_tomo_cpp with ells in place of the data-vector
// band centers like.ell, which a real-space project never sets. Same
// engine (C_gg_kwindow_tomo_ells, cosmo2D_scuts.c), same outputs. The
// scale-cut tests of w(theta) use it at every integer l as an
// independent reference for the real-space driver.
//
// Parameters:
//   kmax    - cut at z = 0 in h/Mpc; kmax <= 0 = no window; a NaN or
//             infinite kmax aborts (spdlog::critical + exit)
//   keep_ir - 1 = IR part, 0 = UV part; anything else aborts
//   ells    - the multipoles (length nell >= 1; need not be integers);
//             an ells(i) that is NaN, infinite or <= 0 aborts
//
// Returns:
//   (autos, pairs) tuple of numpy arrays, shapes
//   (clustering_Npowerspectra, nell) and (gg_cross_npairs, nell)
// ---------------------------------------------------------------------------
py::tuple C_gg_kwindow_tomo_ells_cpp(
    const double kmax,             // cut at z = 0 in h/Mpc (<= 0: no window)
    const int keep_ir,             // 1 = IR part, 0 = UV part
    const arma::Col<double> ells   // multipoles
  )
{
  // validation: a finite kmax, keep_ir a flag, and the multipoles must
  // exist
  if (!std::isfinite(kmax)) {
    spdlog::critical("kmax = {} (must be finite)", kmax);
    exit(1);
  }
  if (keep_ir != 0 && keep_ir != 1) {
    spdlog::critical("{}: keep_ir = {} (0 or 1)",
                     "C_gg_kwindow_tomo_ells_cpp", keep_ir);
    exit(1);
  }
  const int nell = static_cast<int>(ells.n_elem);
  if (nell < 1) {
    spdlog::critical("{}: empty ells array", "C_gg_kwindow_tomo_ells_cpp");
    exit(1);
  }

  // a C copy of the multipoles, each checked finite and positive
  double* lv = (double*) malloc1d(nell);
  const std::unique_ptr<void, decltype(&std::free)> lv_guard(lv, &std::free);
  for (int i=0; i<nell; i++) {
    if (!std::isfinite(ells(i)) || ells(i) <= 0.0) {
      spdlog::critical("ells[{}] = {} (must be finite and > 0)", i, ells(i));
      exit(1);
    }
    lv[i] = ells(i);
  }

  // computation at the caller's multipoles: autos, then the cross pairs
  // when a pair list is set
  const int nautos = tomo.clustering_Npowerspectra;
  const int npairs = get_gg_cross_npairs();
  double** ca = (double**) malloc2d(nautos, nell);
  const std::unique_ptr<void, decltype(&std::free)> ca_guard(ca, &std::free);
  double** cx = (npairs > 0) ? (double**) malloc2d(npairs, nell) : NULL;
  const std::unique_ptr<void, decltype(&std::free)> cx_guard(cx, &std::free);
  C_gg_kwindow_tomo_ells(kmax, keep_ir, lv, nell, ca, cx);

  matrix auto_spectra(nautos, nell);
  matrix cross_spectra(npairs, nell);
  for (int i=0; i<nell; i++) {
    for (int s=0; s<nautos; s++) {
      auto_spectra(s, i) = ca[s][i];
    }
    for (int n=0; n<npairs; n++) {
      cross_spectra(n, i) = cx[n][i];
    }
  }
  return py::make_tuple(carma::mat_to_arr(auto_spectra),
                        carma::mat_to_arr(cross_spectra));
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// UV-FRACTION SCALE CUT: FOURIER C_ss AND C_gs (arXiv:2603.13031)
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// The Fourier cosmic-shear EE spectra at the data-vector band centers
// (like.ell) with the k window of the UV-fraction scale cuts
// (arXiv:2603.13031): the IR part (keep_ir = 1, modes k <= kmax/D(z))
// or the UV part (keep_ir = 0), or the full spectra for kmax <= 0.
// Engine: C_ss_kwindow_tomo_ells (cosmo2D_scuts.c), the Limber engine of
// the data vector. The values are the spectra before the shear
// calibration and the mask of the data vector.
//
// Parameters:
//   kmax    - cut at z = 0 in h/Mpc; kmax <= 0 = no window; a NaN or
//             infinite kmax aborts (spdlog::critical + exit)
//   keep_ir - 1 = IR part, 0 = UV part; anything else aborts
//
// Returns:
//   arma::Mat (shear_Npowerspectra, nell): row s = the source pair
//   (Z1(s), Z2(s)), the order of the ss block of the data vector
// ---------------------------------------------------------------------------
arma::Mat<double> C_ss_kwindow_tomo_cpp(
    const double kmax,   // cut at z = 0 in h/Mpc (<= 0: no window)
    const int keep_ir    // 1 = IR part, 0 = UV part
  )
{
  // validation: a finite kmax, keep_ir a flag, and the band centers
  // must exist
  if (!std::isfinite(kmax)) {
    spdlog::critical("kmax = {} (must be finite)", kmax);
    exit(1);
  }
  if (keep_ir != 0 && keep_ir != 1) {
    spdlog::critical("{}: keep_ir = {} (0 or 1)",
                     "C_ss_kwindow_tomo_cpp", keep_ir);
    exit(1);
  }
  const int nell = like.Ncl;
  if (nell < 1 || NULL == like.ell) {
    spdlog::critical("{}: no Fourier band centers (init_binning_fourier"
                     " or init_binning_fourier_ells)", "C_ss_kwindow_tomo_cpp");
    exit(1);
  }

  // computation at the data-vector band centers
  const int nspec = tomo.shear_Npowerspectra;
  double** cs = (double**) malloc2d(nspec, nell);
  const std::unique_ptr<void, decltype(&std::free)> cs_guard(cs, &std::free);
  C_ss_kwindow_tomo_ells(kmax, keep_ir, like.ell, nell, cs);

  // conversion: row s = spectrum s of the data-vector block
  matrix shear_spectra(nspec, nell);
  for (int s=0; s<nspec; s++) {
    for (int i=0; i<nell; i++) {
      shear_spectra(s, i) = cs[s][i];
    }
  }
  return shear_spectra;
}

// ---------------------------------------------------------------------------
// The Fourier galaxy-galaxy lensing spectra at the data-vector band
// centers (like.ell) with the k window of the UV-fraction scale cuts:
// the IR part (keep_ir = 1) or the UV part (keep_ir = 0), or the full
// spectra for kmax <= 0.
//
// Engine: C_gs_kwindow_tomo_ells (cosmo2D_scuts.c), with the projection
// the likelihood selected (like.adopt_limber[LIMBER_GS]: Limber, or FKEM
// below LMAX_NOLIMBER). The values are the spectra before the shear
// calibration and the mask of the data vector.
//
// Parameters:
//   kmax    - cut at z = 0 in h/Mpc; kmax <= 0 = no window; a NaN or
//             infinite kmax aborts (spdlog::critical + exit)
//   keep_ir - 1 = IR part, 0 = UV part; anything else aborts
//
// Returns:
//   arma::Mat (ggl_Npowerspectra, nell): row s = the ggl pair
//   (ZL(s), ZS(s)) kept after init_ggl_exclude, the order of the gs
//   block of the data vector
// ---------------------------------------------------------------------------
arma::Mat<double> C_gs_kwindow_tomo_cpp(
    const double kmax,   // cut at z = 0 in h/Mpc (<= 0: no window)
    const int keep_ir    // 1 = IR part, 0 = UV part
  )
{
  // validation: a finite kmax, keep_ir a flag, and the band centers
  // must exist
  if (!std::isfinite(kmax)) {
    spdlog::critical("kmax = {} (must be finite)", kmax);
    exit(1);
  }
  if (keep_ir != 0 && keep_ir != 1) {
    spdlog::critical("{}: keep_ir = {} (0 or 1)",
                     "C_gs_kwindow_tomo_cpp", keep_ir);
    exit(1);
  }
  const int nell = like.Ncl;
  if (nell < 1 || NULL == like.ell) {
    spdlog::critical("{}: no Fourier band centers (init_binning_fourier"
                     " or init_binning_fourier_ells)", "C_gs_kwindow_tomo_cpp");
    exit(1);
  }

  // computation at the data-vector band centers
  const int nspec = tomo.ggl_Npowerspectra;
  double** cs = (double**) malloc2d(nspec, nell);
  const std::unique_ptr<void, decltype(&std::free)> cs_guard(cs, &std::free);
  C_gs_kwindow_tomo_ells(kmax, keep_ir, like.ell, nell, cs);

  // conversion: row s = spectrum s of the data-vector block
  matrix ggl_spectra(nspec, nell);
  for (int s=0; s<nspec; s++) {
    for (int i=0; i<nell; i++) {
      ggl_spectra(s, i) = cs[s][i];
    }
  }
  return ggl_spectra;
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// The UV-fraction scale cuts (arXiv:2603.13031) of the Fourier
// cosmic-shear EE spectra at the data-vector band centers (like.ell):
// per band power the fraction |C_l^UV|/(|C_l^UV| + |C_l^IR|) of signal
// above the cut kmax/D(z), and the bands kept below alpha.
//
// The values hold for the cosmology and nuisances (intrinsic alignment
// included) of the model's last evaluation. The engine is
// ss_scale_cuts_tomo_ells_work (cosmo2D_scuts.c); this wrapper
// validates, allocates and converts, as gg_scale_cuts_tomo_cpp does.
//
// The cuts are a diagnostic of that evaluated model: downstream
// analysis fixes the selected data and covariance rows and evaluates
// the full theory on them. The k window is never applied to measured
// spectra, and ordinary data-vector evaluations run without it.
//
// Spectrum rows s are the source pairs of the ss block of the data
// vector; row s, column i is entry nell*s + i counted from the first
// entry of that block. pairs names the two source bins of each row.
//
// Parameters:
//   kmax  - cuts at z = 0 in h/Mpc, strictly ascending; an empty array,
//           or any kmax that is NaN, infinite or <= 0, aborts
//           (spdlog::critical + exit); the engine checks the order
//   alpha - allowed UV fraction, in (0, 1)
//
// Returns:
//   dict of numpy arrays (nspec = shear_Npowerspectra, nell = band
//   centers, nk = number of cuts); kmax and ell come out of CARMA as
//   one-column arrays (np.ravel gives the 1d arrays):
//     kmax        (nk, 1)              the cuts, as passed
//     alpha       float
//     ell         (nell, 1)            the band centers
//     pairs       (nspec, 2) int       (z_i, z_j), z_i <= z_j, per row
//     lmax        (nspec, nk)          center of the last band kept
//                                      (0 when no band survives)
//     mask        (nspec, nell, nk)    1 = band kept, 0 = cut
//     uv_fraction (nspec, nell, nk)    |C^UV|/(|C^UV| + |C^IR|)
//     full        (nspec, nell)        the full spectra
//     ir          (nspec, nell, nk)    the IR parts
// ---------------------------------------------------------------------------
py::dict ss_scale_cuts_tomo_cpp(
    const arma::Col<double> kmax,   // cuts at z = 0 in h/Mpc
    const double alpha              // allowed UV fraction
  )
{
  // validation: every kmax finite and positive, a nonempty kmax array
  // and the Fourier band centers (the engine checks the kmax order
  // and alpha)
  for (arma::uword i = 0; i < kmax.n_elem; i++) {
    if (!std::isfinite(kmax(i)) || kmax(i) <= 0.0) {
      spdlog::critical("kmax[{}] = {} (must be finite and > 0)", i, kmax(i));
      exit(1);
    }
  }
  const int nk = static_cast<int>(kmax.n_elem);
  if (nk < 1) {
    spdlog::critical("{}: empty kmax array", "ss_scale_cuts_tomo_cpp");
    exit(1);
  }
  const int nell = like.Ncl;
  if (nell < 1 || NULL == like.ell) {
    spdlog::critical("{}: no Fourier band centers (init_binning_fourier"
                     " or init_binning_fourier_ells)", "ss_scale_cuts_tomo_cpp");
    exit(1);
  }
  const int nspec = tomo.shear_Npowerspectra;

  // allocation: a C copy of the cuts and the engine's output arrays
  // (layouts in the ss_scale_cuts_tomo_ells_work header)
  double* kv = (double*) malloc1d(nk);
  const std::unique_ptr<void, decltype(&std::free)> kv_guard(kv, &std::free);
  for (int m=0; m<nk; m++) {
    kv[m] = kmax(m);
  }

  double** full    = (double**) malloc2d(nspec, nell);
  const std::unique_ptr<void, decltype(&std::free)> full_guard(full, &std::free);
  double*** ir     = (double***) malloc3d(nk, nspec, nell);
  const std::unique_ptr<void, decltype(&std::free)> ir_guard(ir, &std::free);
  double*** uvfrac = (double***) malloc3d(nk, nspec, nell);
  const std::unique_ptr<void, decltype(&std::free)> uvfrac_guard(uvfrac, &std::free);
  int** nkeep      = (int**) malloc2d_int(nk, nspec);
  const std::unique_ptr<void, decltype(&std::free)> nkeep_guard(nkeep, &std::free);

  ss_scale_cuts_tomo_ells_work(kv, nk, alpha, like.ell, nell,
                               full, ir, uvfrac, nkeep);

  // conversion: (spectrum, band, cut) arrays as in
  // gg_scale_cuts_tomo_cpp, plus P(s, 0..1) = the two source bins of row s
  vector ell(nell);
  for (int i=0; i<nell; i++) {
    ell(i) = like.ell[i];
  }

  arma::Mat<int> P(nspec, 2);
  matrix full_spectra(nspec, nell);
  matrix last_kept_ell(nspec, nk);
  cube ir_spectra(nspec, nell, nk);
  cube uv_fraction(nspec, nell, nk);
  cube keep_mask(nspec, nell, nk);
  for (int s=0; s<nspec; s++) {
    P(s, 0) = Z1(s);
    P(s, 1) = Z2(s);
    for (int i=0; i<nell; i++) {
      full_spectra(s, i) = full[s][i];
    }
  }

  for (int m=0; m<nk; m++) {
    for (int s=0; s<nspec; s++) {
      last_kept_ell(s, m) = (nkeep[m][s] > 0) ? like.ell[nkeep[m][s] - 1] : 0.0;
      for (int i=0; i<nell; i++) {
        ir_spectra(s, i, m) = ir[m][s][i];
        uv_fraction(s, i, m) = uvfrac[m][s][i];
        keep_mask(s, i, m)  = (i < nkeep[m][s]) ? 1.0 : 0.0;
      }
    }
  }


  vector cut_wavenumbers = kmax;
  py::dict out;
  out["kmax"]        = carma::col_to_arr(cut_wavenumbers);
  out["alpha"]       = alpha;
  out["ell"]         = carma::col_to_arr(ell);
  out["pairs"]       = carma::mat_to_arr(P);
  out["lmax"]        = carma::mat_to_arr(last_kept_ell);
  out["mask"]        = carma::cube_to_arr(keep_mask);
  out["uv_fraction"] = carma::cube_to_arr(uv_fraction);
  out["full"]        = carma::mat_to_arr(full_spectra);
  out["ir"]          = carma::cube_to_arr(ir_spectra);
  return out;
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// The UV-fraction scale cuts (arXiv:2603.13031) of the Fourier
// galaxy-galaxy lensing spectra at the data-vector band centers
// (like.ell), with the projection the likelihood selected
// (like.adopt_limber[LIMBER_GS]): ss_scale_cuts_tomo_cpp above, key
// for key, with the ggl pairs as rows. The engine is
// gs_scale_cuts_tomo_ells_work (cosmo2D_scuts.c).
//
// Spectrum rows s are the ggl pairs of the gs block of the data vector,
// the ones the project keeps after init_ggl_exclude; row s, column i is
// entry nell*s + i counted from the first entry of that block. That
// pair list cannot be rebuilt in a notebook without the exclusion rule,
// so pairs names the lens and source bin of each row.
//
// Parameters:
//   kmax  - cuts at z = 0 in h/Mpc, strictly ascending; an empty array,
//           or any kmax that is NaN, infinite or <= 0, aborts
//           (spdlog::critical + exit); the engine checks the order
//   alpha - allowed UV fraction, in (0, 1)
//
// Returns:
//   dict of numpy arrays (nspec = ggl_Npowerspectra, nell = band
//   centers, nk = number of cuts); kmax and ell come out of CARMA as
//   one-column arrays (np.ravel gives the 1d arrays):
//     kmax        (nk, 1)              the cuts, as passed
//     alpha       float
//     ell         (nell, 1)            the band centers
//     pairs       (nspec, 2) int       (lens bin, source bin) per row
//     lmax        (nspec, nk)          center of the last band kept
//                                      (0 when no band survives)
//     mask        (nspec, nell, nk)    1 = band kept, 0 = cut
//     uv_fraction (nspec, nell, nk)    |C^UV|/(|C^UV| + |C^IR|)
//     full        (nspec, nell)        the full spectra
//     ir          (nspec, nell, nk)    the IR parts
// ---------------------------------------------------------------------------
py::dict gs_scale_cuts_tomo_cpp(
    const arma::Col<double> kmax,   // cuts at z = 0 in h/Mpc
    const double alpha              // allowed UV fraction
  )
{
  // validation: every kmax finite and positive, a nonempty kmax array
  // and the Fourier band centers (the engine checks the kmax order
  // and alpha)
  for (arma::uword i = 0; i < kmax.n_elem; i++) {
    if (!std::isfinite(kmax(i)) || kmax(i) <= 0.0) {
      spdlog::critical("kmax[{}] = {} (must be finite and > 0)", i, kmax(i));
      exit(1);
    }
  }
  const int nk = static_cast<int>(kmax.n_elem);
  if (nk < 1) {
    spdlog::critical("{}: empty kmax array", "gs_scale_cuts_tomo_cpp");
    exit(1);
  }
  const int nell = like.Ncl;
  if (nell < 1 || NULL == like.ell) {
    spdlog::critical("{}: no Fourier band centers (init_binning_fourier"
                     " or init_binning_fourier_ells)", "gs_scale_cuts_tomo_cpp");
    exit(1);
  }
  const int nspec = tomo.ggl_Npowerspectra;

  // allocation: a C copy of the cuts and the engine's output arrays
  // (layouts in the gs_scale_cuts_tomo_ells_work header)
  double* kv = (double*) malloc1d(nk);
  const std::unique_ptr<void, decltype(&std::free)> kv_guard(kv, &std::free);
  for (int m=0; m<nk; m++) {
    kv[m] = kmax(m);
  }

  double** full    = (double**) malloc2d(nspec, nell);
  const std::unique_ptr<void, decltype(&std::free)> full_guard(full, &std::free);
  double*** ir     = (double***) malloc3d(nk, nspec, nell);
  const std::unique_ptr<void, decltype(&std::free)> ir_guard(ir, &std::free);
  double*** uvfrac = (double***) malloc3d(nk, nspec, nell);
  const std::unique_ptr<void, decltype(&std::free)> uvfrac_guard(uvfrac, &std::free);
  int** nkeep      = (int**) malloc2d_int(nk, nspec);
  const std::unique_ptr<void, decltype(&std::free)> nkeep_guard(nkeep, &std::free);

  gs_scale_cuts_tomo_ells_work(kv, nk, alpha, like.ell, nell,
                               full, ir, uvfrac, nkeep);

  // conversion: (spectrum, band, cut) arrays as in
  // gg_scale_cuts_tomo_cpp, plus P(s, 0..1) = the lens and source bin of row s
  vector ell(nell);
  for (int i=0; i<nell; i++) {
    ell(i) = like.ell[i];
  }

  arma::Mat<int> P(nspec, 2);
  matrix full_spectra(nspec, nell);
  matrix last_kept_ell(nspec, nk);
  cube ir_spectra(nspec, nell, nk);
  cube uv_fraction(nspec, nell, nk);
  cube keep_mask(nspec, nell, nk);
  for (int s=0; s<nspec; s++) {
    P(s, 0) = ZL(s);
    P(s, 1) = ZS(s);
    for (int i=0; i<nell; i++) {
      full_spectra(s, i) = full[s][i];
    }
  }

  for (int m=0; m<nk; m++) {
    for (int s=0; s<nspec; s++) {
      last_kept_ell(s, m) = (nkeep[m][s] > 0) ? like.ell[nkeep[m][s] - 1] : 0.0;
      for (int i=0; i<nell; i++) {
        ir_spectra(s, i, m) = ir[m][s][i];
        uv_fraction(s, i, m) = uvfrac[m][s][i];
        keep_mask(s, i, m)  = (i < nkeep[m][s]) ? 1.0 : 0.0;
      }
    }
  }


  vector cut_wavenumbers = kmax;
  py::dict out;
  out["kmax"]        = carma::col_to_arr(cut_wavenumbers);
  out["alpha"]       = alpha;
  out["ell"]         = carma::col_to_arr(ell);
  out["pairs"]       = carma::mat_to_arr(P);
  out["lmax"]        = carma::mat_to_arr(last_kept_ell);
  out["mask"]        = carma::cube_to_arr(keep_mask);
  out["uv_fraction"] = carma::cube_to_arr(uv_fraction);
  out["full"]        = carma::mat_to_arr(full_spectra);
  out["ir"]          = carma::cube_to_arr(ir_spectra);
  return out;
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// UV-FRACTION SCALE CUT: REAL-SPACE w_gg (arXiv:2603.13031)
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// w(theta) of every lens bin with the k window of the UV-fraction scale
// cuts (arXiv:2603.13031): the IR part (keep_ir = 1, modes
// k <= kmax/D(z)) or the UV part (keep_ir = 0), or the full w(theta)
// for kmax <= 0.
//
// Engine: w_gg_kwindow_tomo (cosmo2D_scuts.c), with the projection the
// likelihood selected. With like.adopt_limber[LIMBER_GG] = 1 the full
// w(theta) equals the data vector's w_gg_tomo bit for bit; on the
// non-Limber engines it differs by the early-exit step of w_gg_tomo
// (see the engine's header).
//
// The IR and UV parts add up to the full w(theta); the scale-cut tests
// verify that partition through this function.
//
// Parameters:
//   kmax    - cut at z = 0 in h/Mpc; kmax <= 0 = no window; a NaN or
//             infinite kmax aborts (spdlog::critical + exit)
//   keep_ir - 1 = IR part, 0 = UV part; anything else aborts
//
// Returns:
//   arma::Mat (clustering_Npowerspectra, Ntheta): row = lens bin,
//   column = angular bin (ascending theta)
// ---------------------------------------------------------------------------
arma::Mat<double> w_gg_kwindow_tomo_cpp(
    const double kmax,   // cut at z = 0 in h/Mpc (<= 0: no window)
    const int keep_ir    // 1 = IR part, 0 = UV part
  )
{
  // validation: a finite kmax, keep_ir a flag, and the angular binning
  // must exist
  if (!std::isfinite(kmax)) {
    spdlog::critical("kmax = {} (must be finite)", kmax);
    exit(1);
  }
  if (keep_ir != 0 && keep_ir != 1) {
    spdlog::critical("{}: keep_ir = {} (0 or 1)",
                     "w_gg_kwindow_tomo_cpp", keep_ir);
    exit(1);
  }
  if (Ntable.Ntheta < 1) {
    spdlog::critical("{}: no real-space binning (init_binning)",
                     "w_gg_kwindow_tomo_cpp");
    exit(1);
  }

  // computation: one flat vector, entry nz*ntheta + i
  const int nbins  = tomo.clustering_Npowerspectra;
  const int ntheta = Ntable.Ntheta;
  double* wv = (double*) malloc1d(nbins*ntheta);
  const std::unique_ptr<void, decltype(&std::free)> wv_guard(wv, &std::free);
  w_gg_kwindow_tomo(kmax, keep_ir, wv);

  // conversion: row = lens bin, column = angular bin
  matrix window_correlation(nbins, ntheta);
  for (int s=0; s<nbins; s++) {
    for (int i=0; i<ntheta; i++) {
      window_correlation(s, i) = wv[s*ntheta + i];
    }
  }
  return window_correlation;
}

// ---------------------------------------------------------------------------
// The UV-fraction scale cuts (arXiv:2603.13031) of w(theta), per lens
// bin, at the real-space angular bins: per bin the fraction
// |w_UV|/(|w_UV| + |w_IR|) of the correlation from modes above the cut
// kmax/D(z), the bins kept below alpha, and the smallest kept angle
// theta_min.
//
// The values hold for the cosmology and nuisances of the model's last
// evaluation. The engine is w_gg_scale_cuts_tomo_work (cosmo2D_scuts.c,
// where the criterion and the suffix rule are explained); this wrapper
// validates, allocates and converts.
//
// The cuts are a diagnostic of that evaluated model: downstream
// analysis fixes the selected data and covariance rows and evaluates
// the full theory on them. The k window is never applied to measured
// correlation functions, and ordinary data-vector evaluations run
// without it. Only the clustering autos are cut.
//
// theta_min is the center of the smallest kept bin, in the convention
// of get_binning_real_space (cosmo2D_wrapper.cpp): the area-weighted
// mean angle of the bin, in arcmin. When no bin survives, theta_min is
// the upper edge of the angular range (a value no measured bin
// reaches), and the all-zero row of mask is the authoritative
// statement.
//
// Parameters:
//   kmax  - cuts at z = 0 in h/Mpc, strictly ascending; an empty array,
//           or any kmax that is NaN, infinite or <= 0, aborts
//           (spdlog::critical + exit); the engine checks the order
//   alpha - allowed UV fraction, in (0, 1)
//
// Returns:
//   dict of numpy arrays (nbin = clustering_nbin, nt = Ntheta,
//   nk = number of cuts); kmax and theta come out of CARMA as
//   one-column arrays, as the Fourier dict's kmax and ell:
//     kmax        (nk, 1)            the cuts, as passed
//     alpha       float
//     theta       (nt, 1)            angular bin centers in arcmin
//     nbins       int                lens bins (autos only)
//     theta_min   (nbin, nk)         smallest kept bin center, arcmin
//                                    (the range's upper edge when no
//                                    bin survives)
//     mask        (nbin, nt, nk)     1 = bin kept, 0 = cut
//     uv_fraction (nbin, nt, nk)     |w_UV|/(|w_UV| + |w_IR|)
//     full        (nbin, nt)         the full w(theta)
//     ir          (nbin, nt, nk)     the IR parts
// ---------------------------------------------------------------------------
py::dict w_gg_scale_cuts_tomo_cpp(
    const arma::Col<double> kmax,   // cuts at z = 0 in h/Mpc
    const double alpha              // allowed UV fraction
  )
{
  // validation: every kmax finite and positive, a nonempty kmax array
  // and the real-space binning (the engine checks the kmax order and
  // alpha)
  for (arma::uword i = 0; i < kmax.n_elem; i++) {
    if (!std::isfinite(kmax(i)) || kmax(i) <= 0.0) {
      spdlog::critical("kmax[{}] = {} (must be finite and > 0)", i, kmax(i));
      exit(1);
    }
  }
  const int nk = static_cast<int>(kmax.n_elem);
  if (nk < 1) {
    spdlog::critical("{}: empty kmax array", "w_gg_scale_cuts_tomo_cpp");
    exit(1);
  }
  if (Ntable.Ntheta < 1) {
    spdlog::critical("{}: no real-space binning (init_binning)",
                     "w_gg_scale_cuts_tomo_cpp");
    exit(1);
  }
  const int nbins  = tomo.clustering_Npowerspectra;
  const int ntheta = Ntable.Ntheta;

  double* kv = (double*) malloc1d(nk);
  const std::unique_ptr<void, decltype(&std::free)> kv_guard(kv, &std::free);
  for (int m=0; m<nk; m++) {
    kv[m] = kmax(m);
  }

  double** full    = (double**) malloc2d(nbins, ntheta);
  const std::unique_ptr<void, decltype(&std::free)> full_guard(full, &std::free);
  double*** ir     = (double***) malloc3d(nk, nbins, ntheta);
  const std::unique_ptr<void, decltype(&std::free)> ir_guard(ir, &std::free);
  double*** uvfrac = (double***) malloc3d(nk, nbins, ntheta);
  const std::unique_ptr<void, decltype(&std::free)> uvfrac_guard(uvfrac, &std::free);
  int** nkeep      = (int**) malloc2d_int(nk, nbins);
  const std::unique_ptr<void, decltype(&std::free)> nkeep_guard(nkeep, &std::free);

  w_gg_scale_cuts_tomo_work(kv, nk, alpha, full, ir, uvfrac, nkeep);

  // the bin centers and the upper edge of the angular range, in arcmin;
  // Ntable.vt holds the range in radians
  const double arcmin = ARCMIN_TO_RAD;  // pi/10800, radians
  const double theta_edge = Ntable.vt[RANGE_MAX]/arcmin;
  vector theta = get_binning_real_space();

  matrix full_correlation(nbins, ntheta);
  matrix first_kept_theta(nbins, nk);
  cube ir_correlation(nbins, ntheta, nk);
  cube uv_fraction(nbins, ntheta, nk);
  cube keep_mask(nbins, ntheta, nk);
  for (int s=0; s<nbins; s++) {
    for (int i=0; i<ntheta; i++) {
      full_correlation(s, i) = full[s][i];
    }
  }
  for (int m=0; m<nk; m++) {
    for (int s=0; s<nbins; s++) {
      // the kept bins are ntheta - nkeep .. ntheta - 1
      const int first_kept = ntheta - nkeep[m][s];
      first_kept_theta(s, m) = (nkeep[m][s] > 0) ?
                               theta(first_kept) : theta_edge;
      for (int i=0; i<ntheta; i++) {
        ir_correlation(s, i, m) = ir[m][s][i];
        uv_fraction(s, i, m) = uvfrac[m][s][i];
        keep_mask(s, i, m)  = (i >= first_kept) ? 1.0 : 0.0;
      }
    }
  }

  vector cut_wavenumbers = kmax;
  py::dict out;
  out["kmax"]        = carma::col_to_arr(cut_wavenumbers);
  out["alpha"]       = alpha;
  out["theta"]       = carma::col_to_arr(theta);
  out["nbins"]       = nbins;
  out["theta_min"]   = carma::mat_to_arr(first_kept_theta);
  out["mask"]        = carma::cube_to_arr(keep_mask);
  out["uv_fraction"] = carma::cube_to_arr(uv_fraction);
  out["full"]        = carma::mat_to_arr(full_correlation);
  out["ir"]          = carma::cube_to_arr(ir_correlation);
  return out;
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

} // end namespace cosmolike_interface

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
