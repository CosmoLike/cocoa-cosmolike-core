#include "dimensions_cov.hpp"
#include <carma.h>
#include "notebook_bindings_cov.hpp"
#include <armadillo>
#include <cmath>
#include <cstdlib>
#include <spdlog/spdlog.h>
#include "nongaussian_wrapper_cov.hpp"
#include "cosmolike/IA.h"
#include "cosmolike/basics.h"
#include "cosmolike/cosmo3D.h"
#include "cosmolike/halo_model/halo.h"
#include "cosmolike/structs.h"
#include "gaussian_cov.h"
#include "gaussian_wrapper_cov.hpp"
#include "nongaussian_cov.h"
#include "spectra_cov.h"

// Abort on invalid input like the data-vector layer: print through
// the shared logger, then end the process. No C++ exceptions.
using spdlog::critical;
using std::exit;
namespace py = pybind11;

namespace cosmolike_interface {

// ---------------------------------------------------------------------------
// Armadillo notebook wrappers of the non-Gaussian covariance components:
// super-sample covariance (SSC, from density modes larger than the
// survey), halo-model moments and trispectra, and the connected
// non-Gaussian (cNG) matrix.
//
// They follow the boundary path described at the top of
// covariances/gaussian_wrapper_cov.cpp. The binding copies each NumPy
// argument into an owning Armadillo container (notebook_input_cov).
//
// The wrapper checks it and copies it into contiguous C rows; the shared
// C routine does every integral; CARMA exports the result as a
// self-contained NumPy array. Checks print through the shared logger and
// end the process.
//
// Several wrappers read the initialized linear power, growth and halo
// tables, and check first that those tables exist. Core units: distances
// in c/H0, wavenumbers in (c/H0)^-1 and matter power in (c/H0)^3.
// ---------------------------------------------------------------------------


// ---------------------------------------------------------------------------
// Long-mode background strength of each radial shell for SSC.
//
// delta_b is the density mode averaged over the survey footprint, and
// sigma_b^2 its variance; C_L^W is the angular power spectrum of the mask
// and f_K the transverse comoving distance of the shell.
//
// The output describes the background power of a radial shell in the
// long-mode Limber approximation. It has units of length; the radial
// quadrature weight is applied later when the observable responses meet.
// The C routine ssc_mask_variance_cov sums the footprint's angular modes,
//
//   sigma_b^2(chi) = sum_L (2L+1) C_L^W P_lin((L+1/2)/f_K, a)
//                    / (area_sr^2 f_K^2),
//
// with mask_cl an arma::Col [nmask] of raw C_L^W from L=0, distance an
// arma::Col [nnode] of f_K, and power an arma::Mat [nnode,nmask] of P_lin
// at k=(L+1/2)/f_K and the shell's a. The result is an arma::Col [nnode]
// in the length unit of distance (c/H0), not a dimensionless variance.
// ---------------------------------------------------------------------------
arma::Col<double> covariance_ssc_mask_variance_cpp(
    const arma::Col<double>& mask_cl, // raw footprint spectrum
    const double area_sr,    // footprint area in steradians
    const arma::Col<double>& distance,// positive transverse distances, c/H0
    const arma::Mat<double>& power   // [nnode,nmask], linear power, (c/H0)^3
  )
{
  raw_mask_cov(mask_cl, area_sr);
  vector_cov(distance, "distance");
  matrix_cov(power, "power");
  if (power.n_rows != distance.n_elem
      || power.n_cols != mask_cl.n_elem) {
    critical("{}: power must have shape [nnode,nmask]",
      "covariance_ssc_mask_variance_cpp");
    exit(1);
  }
  for (arma::uword node=0; node<distance.n_elem; node++) {
    if (distance(node) <= 0.0) {
      critical("{}: distance must be positive",
        "covariance_ssc_mask_variance_cpp");
      exit(1);
    }
  }
  checked_count_cov(distance.n_elem, "radial nodes");
  checked_count_cov(mask_cl.n_elem, "mask multipoles");

  // C reads one contiguous row of mask multipoles per radial shell.
  arma::Col<double> output(distance.n_elem);
  double** powers = (double**) malloc2d(distance.n_elem, mask_cl.n_elem);
  for (arma::uword node=0; node<distance.n_elem; node++) {
    for (arma::uword ell=0; ell<mask_cl.n_elem; ell++) {
      powers[node][ell] = power(node, ell);
    }
  }
  ssc_mask_variance_cov(distance.n_elem, mask_cl.n_elem, area_sr,
      mask_cl.memptr(), distance.memptr(), powers, output.memptr());
  free(powers);
  return output;
}

// ---------------------------------------------------------------------------
// Radial SSC response of projected spectra.
//
// Each row describes one observable at one multipole. Its shell response
// includes the change of matter clustering and, when present, the change
// in the catalog mean used to define observed galaxy density. With
// D = dP/d(delta_b), the C routine ssc_shell_response_cov returns
//
//   Phi(row,chi) = W_A W_B D((ell+1/2)/f_K)/f_K^2 - (U_A+U_B) C_AB(ell),
//
// so that delta C_AB = integral dchi Phi delta_b(chi).
//
// Inputs:
//   distance        arma::Col [nnode], f_K in c/H0
//   signal          arma::Col [nrow], the full C_AB of each row
//   pair_window     arma::Mat [nrow,nnode], W_A W_B in (c/H0)^-2, with the
//                   spin convention of the spectra
//   mean_window     arma::Mat [nrow,nnode], U_A+U_B in (c/H0)^-1; zero for
//                   a field not normalized by its catalog mean
//   power_response  arma::Mat [nrow,nnode], D in (c/H0)^3
//
// The result is an arma::Mat [nrow,nnode] in (c/H0)^-1.
// ---------------------------------------------------------------------------
arma::Mat<double> covariance_ssc_shell_response_cpp(
    const arma::Col<double>& distance,       // [nnode], transverse distances
    const arma::Col<double>& signal, // [nrow], full projected spectra
    const arma::Mat<double>& pair_window,    // [nrow,nnode], W_A*W_B
    const arma::Mat<double>& mean_window,    // [nrow,nnode], U_A+U_B
    const arma::Mat<double>& power_response  // [nrow,nnode], dP/d(delta_b)
  )
{
  vector_cov(distance, "distance");
  vector_cov(signal, "signal");
  matrix_cov(pair_window, "pair_window");
  matrix_cov(mean_window, "mean_window");
  matrix_cov(power_response, "power_response");
  const arma::uword nrow = signal.n_elem;
  const arma::uword nnode = distance.n_elem;

  if (pair_window.n_rows != nrow
      || mean_window.n_rows != nrow
      || power_response.n_rows != nrow
      || pair_window.n_cols != nnode
      || mean_window.n_cols != nnode
      || power_response.n_cols != nnode) {
    critical("{}: response inputs must have shape [nrow,nnode]",
      "covariance_ssc_shell_response_cpp");
    exit(1);
  }
  for (arma::uword node=0; node<nnode; node++) {
    if (distance(node) <= 0.0) {
      critical("{}: distance must be positive",
        "covariance_ssc_shell_response_cpp");
      exit(1);
    }
  }
  checked_count_cov(nrow, "response rows");
  checked_count_cov(nnode, "radial nodes");

  arma::Mat<double> output(nrow, nnode);
  double*** work = (double***) malloc3d(4, nrow, nnode);

  // Group the three supplied functions and the C result in one workspace.
  // Their rows refer to the same observable and radial shell throughout.
  for (arma::uword row=0; row<nrow; row++) {
    for (arma::uword node=0; node<nnode; node++) {
      work[0][row][node] = pair_window(row, node);
      work[1][row][node] = mean_window(row, node);
      work[2][row][node] = power_response(row, node);
    }
  }
  ssc_shell_response_cov(nrow, nnode, distance.memptr(), signal.memptr(),
      work[0], work[1], work[2], work[3]);

  for (arma::uword row=0; row<nrow; row++) {
    for (arma::uword node=0; node<nnode; node++) {
      output(row, node) = work[3][row][node];
    }
  }
  free(work);
  return output;
}

// ---------------------------------------------------------------------------
// Halo-model mass moments of the cold-matter-plus-baryon (cb) field.
//
// The C routine halo_moments_cov integrates, on the supplied mass panels,
//
//   I_mu^beta(k1..k_mu; a) = integral dlnM (dn/dlnM) b_beta
//                            (M/rho_cb)^mu u(k1|M) ... u(k_mu|M),
//
// with b_0 = 1 and b_1 the linear halo bias; covariances/nongaussian_cov.c
// derives it and cites its sources. I11 receives the low-mass completion
// that gives I11(k->0) = 1.
//
// Return the one-profile moment and the five pair moments as a matrix and
// a cube. A response slope may need I11 alone; pair_moments=false omits
// the pair integration and returns None as the second tuple member.
//
// Tuple: I11 arma::Mat [na,nk], dimensionless; moments arma::Cube
// [5,na,nk(nk+1)/2] with roles I02(K,Q), I12(K,Q), I13(K,Q,Q),
// I13(K,K,Q) and I04(K,K,Q,Q), in (c/H0)^3, ^3, ^6, ^6, ^9. Its last axis
// lists the k pairs (0,0),(0,1),...,(1,1),... of each row of k.
// ---------------------------------------------------------------------------
py::tuple covariance_halo_moments_cpp(
    const arma::Col<double>& a,         // [na], scale factors
    const arma::Mat<double>& k,         // [na,nk], inverse c/H0
    const arma::Col<double>& lnm_edges, // ln(M/[Msun/h]) mass-panel edges
    const int nquad,           // Gauss-Legendre mass nodes per panel
    const bool pair_moments    // also compute the five pair-moment roles
  )
{
  vector_cov(a, "a");
  matrix_cov(k, "k");
  vector_cov(lnm_edges, "lnm_edges");
  notebook_quadrature_cov(nquad);
  if (k.n_rows != a.n_elem
      || lnm_edges.n_elem < 2) {
    critical("{}: k needs na rows and lnm_edges needs two edges",
      "covariance_halo_moments_cpp");
    exit(1);
  }

  // The C routine reads the linear power, growth, sigma(M) and NFW
  // (Navarro-Frenk-White) halo profile tables.
  if (nullptr == cosmology.lnPL
      || nullptr == cosmology.G
      || like.halo_model[3] != HALO_PROFILE_NFW) {
    critical("{}: initialize cosmology and NFW halo profiles",
      "covariance_halo_moments_cpp");
    exit(1);
  }

  // a must lie in the initialized range [a_min,1) of those tables, and k
  // is nonnegative (k=0 is the large-scale limit, u=1).
  for (arma::uword row=0; row<a.n_elem; row++) {
    if (a(row) < limits.a_min
        || a(row) >= 1.0) {
      critical("{}: a must lie in the initialized halo range",
        "covariance_halo_moments_cpp");
      exit(1);
    }
  }
  for (arma::uword index=0; index<k.n_elem; index++) {
    if (k(index) < 0.0) {
      critical("{}: halo wavenumbers must be nonnegative",
        "covariance_halo_moments_cpp");
      exit(1);
    }
  }

  // The mass panels increase inside [halo_sigma_min, halo_m[RANGE_MAX]].
  for (arma::uword edge=0; edge<lnm_edges.n_elem; edge++) {
    if (lnm_edges(edge) < std::log(limits.halo_sigma_min)
        || lnm_edges(edge) > std::log(limits.halo_m[RANGE_MAX])
        || (edge > 0
            && lnm_edges(edge) <= lnm_edges(edge-1))) {
      critical("{}: mass edges must increase inside halo limits",
        "covariance_halo_moments_cpp");
      exit(1);
    }
  }

  const arma::uword na = a.n_elem;
  const arma::uword nk = k.n_cols;
  checked_count_cov(na, "states");
  checked_count_cov(nk, "wavenumbers");
  checked_count_cov(lnm_edges.n_elem-1, "mass panels");
  // Packed pair moments index the k pairs with an int. nk = 65535 is the
  // largest count whose pair count nk*(nk+1)/2 still fits INT_MAX.
  if (pair_moments && nk > 65535) {
    critical("{}: packed mode count exceeds int range", "covariance");
    exit(1);
  }
  const arma::uword npair = nk*(nk+1)/2;
  arma::Mat<double> i11(na, nk);
  arma::Cube<double> moments;
  double*** pairs = nullptr; // omitted when only I11 is requested
  if (pair_moments) {
    moments.set_size(5, na, npair);
    pairs = (double***) malloc3d(5, na, npair);
  }
  double*** work = (double***) malloc3d(2, na, nk);

  // Work role 0 contains the requested k values; role 1 receives I11.
  // The five pair moments use a separate triangular k-pair axis.
  for (arma::uword row=0; row<na; row++) {
    for (arma::uword mode=0; mode<nk; mode++) {
      work[0][row][mode] = k(row, mode);
    }
  }
  halo_moments_cov(na, a.memptr(), nk, work[0], lnm_edges.n_elem-1,
      lnm_edges.memptr(), nquad, work[1], pairs);

  for (arma::uword row=0; row<na; row++) {
    for (arma::uword mode=0; mode<nk; mode++) {
      i11(row, mode) = work[1][row][mode];
    }
  }
  if (pair_moments) {
    for (int role=0; role<5; role++) {
      for (arma::uword row=0; row<na; row++) {
        for (arma::uword pair=0; pair<npair; pair++) {
          moments(role, row, pair) = pairs[role][row][pair];
        }
      }
    }
    free(pairs);
  }
  free(work);

  // make_tuple builds the Python tuple (I11, moments), with None in place
  // of the moments when only I11 was requested.
  //
  // mat_to_arr and cube_to_arr bind the non-const locals by reference and
  // move them into heap objects owned by the new NumPy arrays.
  if (!pair_moments) {
    return py::make_tuple(carma::mat_to_arr(i11), py::none());
  }
  return py::make_tuple(carma::mat_to_arr(i11), carma::cube_to_arr(moments));
}

// ---------------------------------------------------------------------------
// Matter power spectrum at one scale factor on a caller-chosen k grid.
//
// Read one vector or a matrix of physical wavenumbers at a shared a.
// Matrix rows are independent batches of table reads distributed by C
// over OpenMP workers; a vector is a single row, read in order by one
// worker.
//
// The C routine power_rows_cov calls the core readers: linear selects the
// linear total-matter p_lin(k,a), otherwise the configured nonlinear
// Pdelta(k,a).
//
// k is an arma::Mat in (c/H0)^-1; the result is an arma::Mat of the same
// shape in (c/H0)^3. The k grid belongs to the caller; no Ntable setting
// changes.
// ---------------------------------------------------------------------------
arma::Mat<double> covariance_power_cpp(
    const double a,      // scale factor inside the initialized range
    const arma::Mat<double>& k,  // physical wavenumbers in inverse c/H0
    const bool linear   // linear total-matter P or the configured Pdelta
  )
{
  matrix_cov(k, "k");
  if (!std::isfinite(a)
      || a < limits.a_min
      || a >= 1.0
      || nullptr == cosmology.lnPL
      || (!linear
          && nullptr == cosmology.lnP)) {
    critical("{}: initialize power tables and use a_min<=a<1",
      "covariance_power_cpp");
    exit(1);
  }
  for (arma::uword index=0; index<k.n_elem; index++) {
    if (k(index) <= 0.0) {
      critical("{}: power wavenumbers must be positive",
        "covariance_power_cpp");
      exit(1);
    }
  }
  checked_count_cov(k.n_rows, "k rows");
  checked_count_cov(k.n_cols, "k columns");

  // Workspace role 0 holds the wavenumbers and role 1 receives the power;
  // each row is contiguous, as the C reader requires.
  arma::Mat<double> output(k.n_rows, k.n_cols);
  double*** work = (double***) malloc3d(2, k.n_rows, k.n_cols);
  for (arma::uword row=0; row<k.n_rows; row++) {
    for (arma::uword col=0; col<k.n_cols; col++) {
      work[0][row][col] = k(row, col);
    }
  }
  power_rows_cov(a, k.n_rows, k.n_cols, work[0], linear, work[1]);
  for (arma::uword row=0; row<k.n_rows; row++) {
    for (arma::uword col=0; col<k.n_cols; col++) {
      output(row, col) = work[1][row][col];
    }
  }
  free(work);
  return output;
}


// A column vector is one requested k grid. Transpose it into a one-row
// matrix, reuse the same validation and core batch as the matrix
// overload, then return that single row as an arma::Col [nk], (c/H0)^3.
arma::Col<double> covariance_power_vector_cpp(
    const double a,             // scale factor
    const arma::Col<double>& k, // wavenumbers in inverse c/H0
    const bool linear          // linear or configured nonlinear power
  )
{
  const arma::Mat<double> grid = k.t();
  const arma::Mat<double> power = covariance_power_cpp(a, grid, linear);
  return power.row(0).t();
}


// ---------------------------------------------------------------------------
// Linear power for a matrix of base-10 log wavenumbers plus one shift.
//
// The connected-covariance angle grid keeps the same log wavenumbers at
// every radial shell; only the scalar shift -log10(f_K) changes with the
// shell.
//
// This wrapper reaches linear_power_logk_rows_cov, which skips the
// per-sample log10 of the standard reader (covariances/spectra_cov.h
// documents the mechanism).
//
// The result is not bitwise the standard reader at k = 10^(log10k+shift):
// the shifted sum rounds differently in the last bits. log10k is an
// arma::Mat of finite values of either sign; the result has its shape, in
// (c/H0)^3.
// ---------------------------------------------------------------------------
arma::Mat<double> covariance_power_logk_cpp(
    const double a,                   // scale factor
    const arma::Mat<double>& log10k, // base-10 logs before the shift
    const double shift               // common addend to every sample
  )
{
  matrix_cov(log10k, "log10k");
  if (!std::isfinite(a)
      || a < limits.a_min
      || a >= 1.0
      || !std::isfinite(shift)
      || nullptr == cosmology.lnPL) {
    critical("{}: initialize power tables and use a_min<=a<1",
      "covariance_power_logk_cpp");
    exit(1);
  }

  // Two finite addends can still overflow: every shifted log
  // wavenumber log10k + shift must itself be finite.
  require_finite_shift_cov(
      log10k.memptr(), log10k.n_elem, shift, "covariance_power_logk_cpp");
  checked_count_cov(log10k.n_rows, "log10k rows");
  checked_count_cov(log10k.n_cols, "log10k columns");

  // Workspace role 0 holds the log wavenumbers and role 1 receives the
  // power; each row is contiguous, as the C reader requires.
  arma::Mat<double> output(log10k.n_rows, log10k.n_cols);
  double*** work = (double***) malloc3d(2, log10k.n_rows, log10k.n_cols);
  for (arma::uword row=0; row<log10k.n_rows; row++) {
    for (arma::uword col=0; col<log10k.n_cols; col++) {
      work[0][row][col] = log10k(row, col);
    }
  }
  linear_power_logk_rows_cov(a, log10k.n_rows, log10k.n_cols, work[0],
      shift, work[1]);
  for (arma::uword row=0; row<log10k.n_rows; row++) {
    for (arma::uword col=0; col<log10k.n_cols; col++) {
      output(row, col) = work[1][row][col];
    }
  }
  free(work);
  return output;
}


// ---------------------------------------------------------------------------
// Tree-level averages fed by the log-domain reader, pair by pair.
//
// Bit-for-bit covariance_power_logk_cpp followed by
// covariance_tree_averages_cpp.
//
// The npair x nangle power table never exists in full:
// tree_averages_logk_cov (covariances/spectra_cov.c) runs one fused
// OpenMP team with two angle rows per worker.
//
// log10s is the run-constant [npair,nangle] base-10 log of the internal
// momenta and shift is -log10(f_K); the result is an arma::Mat [3,npair]
// with rows AvgP, AvgB, AvgT.
// ---------------------------------------------------------------------------
arma::Mat<double> covariance_tree_averages_logk_cpp(
    const arma::Mat<double>& k,      // [2,npair], positive K and Q
    const arma::Mat<double>& pk,     // [2,npair], matching linear power
    const arma::Col<double>& corner, // [nangle], stable 1+cos(theta)
    const arma::Col<double>& weight, // [nangle], normalized dtheta/pi weights
    const double a,                   // scale factor of the shell
    const arma::Mat<double>& log10s, // [npair,nangle], logs before shift
    const double shift               // common addend to every sample
  )
{
  matrix_cov(k, "k");
  matrix_cov(pk, "pk");
  matrix_cov(log10s, "log10s");
  vector_cov(corner, "corner");
  vector_cov(weight, "weight");
  if (2 != k.n_rows
      || 2 != pk.n_rows
      || pk.n_cols != k.n_cols
      || log10s.n_rows != k.n_cols
      || log10s.n_cols != corner.n_elem
      || corner.n_elem != weight.n_elem) {
    critical("{}: tree input pair and angle dimensions disagree",
      "covariance_tree_averages_logk_cpp");
    exit(1);
  }

  // Power-reader inputs, checked as in covariance_power_logk_cpp.
  if (!std::isfinite(a)
      || a < limits.a_min
      || a >= 1.0
      || !std::isfinite(shift)
      || nullptr == cosmology.lnPL) {
    critical("{}: initialize power tables and use a_min<=a<1",
      "covariance_tree_averages_logk_cpp");
    exit(1);
  }

  // Tree inputs, checked as in covariance_tree_averages_cpp: the kernels
  // divide by K and Q, the angular nodes exclude theta=pi (corner=0) and
  // the weights form a normalized average.
  for (arma::uword point=0; point<k.n_elem; point++) {
    if (k(point) <= 0.0) {
      critical("{}: tree wavenumbers must be positive",
        "covariance_tree_averages_logk_cpp");
      exit(1);
    }
  }

  double normalization = 0.0;
  for (arma::uword node=0; node<corner.n_elem; node++) {
    if (corner(node) <= 0.0
        || corner(node) > 2.0
        || weight(node) <= 0.0) {
      critical("{}: need 0<corner<=2 and positive weights",
        "covariance_tree_averages_logk_cpp");
      exit(1);
    }
    normalization += weight(node);
  }
  if (std::fabs(normalization-1.0) > 1.e-10) {
    critical("{}: angular weights must sum to one",
      "covariance_tree_averages_logk_cpp");
    exit(1);
  }

  // Two finite addends can still overflow: every shifted log
  // wavenumber log10s + shift must itself be finite.
  require_finite_shift_cov(log10s.memptr(), log10s.n_elem, shift,
    "covariance_tree_averages_logk_cpp");

  // Contiguous copies for the C driver: pair inputs, the log table and
  // the three output rows. The copies are the notebook wrapper's known
  // exploration overhead; the production binding borrows instead.
  const arma::uword npair = k.n_cols;
  const arma::uword nangle = corner.n_elem;
  checked_count_cov(npair, "k pairs");
  checked_count_cov(nangle, "angles");
  arma::Mat<double> output(3, npair);
  double** pair_inputs = (double**) malloc2d(4, npair);
  double** logs = (double**) malloc2d(npair, nangle);
  double** averages = (double**) malloc2d(3, npair);
  for (arma::uword pair=0; pair<npair; pair++) {
    pair_inputs[0][pair] = k(0, pair);
    pair_inputs[1][pair] = k(1, pair);
    pair_inputs[2][pair] = pk(0, pair);
    pair_inputs[3][pair] = pk(1, pair);
    for (arma::uword node=0; node<nangle; node++) {
      logs[pair][node] = log10s(pair, node);
    }
  }

  // C takes K,Q and their powers as arrays of two row pointers.
  const double* k_rows[2] = {pair_inputs[0], pair_inputs[1]};
  const double* pk_rows[2] = {pair_inputs[2], pair_inputs[3]};
  tree_averages_logk_cov(npair, nangle, k_rows, pk_rows,
      corner.memptr(), weight.memptr(), a,
      (const double* const*) logs, shift, averages);

  for (int role=0; role<3; role++) {
    for (arma::uword pair=0; pair<npair; pair++) {
      output(role, pair) = averages[role][pair];
    }
  }
  free(pair_inputs);
  free(logs);
  free(averages);
  return output;
}

// Own the same relative momentum and F2 geometry as the production
// binding. Transpose the Armadillo matrices into private contiguous
// C rows so neither the caller's NumPy storage nor the axis order is
// changed. Both routes invoke the same numerical kernel.
arma::Mat<double> covariance_tree_averages_ratio_cpp(
    const arma::Mat<double>& k,
    const arma::Mat<double>& pk,
    const arma::Col<double>& corner,
    const arma::Col<double>& weight,
    const double a,
    const arma::Mat<double>& log10s,
    const double shift,
    const bool use_geometry,
    const arma::Col<double>& ratios,
    const arma::Mat<double>& coeff_a,
    const arma::Mat<double>& coeff_sum
  )
{
  constexpr const char* caller = "covariance_tree_averages_ratio_cpp";
  matrix_cov(k, "k");
  matrix_cov(pk, "pk");
  matrix_cov(log10s, "log10s");
  vector_cov(corner, "corner");
  vector_cov(weight, "weight");
  const int nk = checked_count_cov(log10s.n_rows, "ratio rows");
  const int npair = checked_count_cov(k.n_cols, "k pairs");
  const int nangle = checked_count_cov(corner.n_elem, "angles");
  if (2 != k.n_rows || 2 != pk.n_rows || pk.n_cols != k.n_cols
      || std::uint64_t(nk)*(std::uint64_t(nk)+1)/2 != std::uint64_t(npair)
      || log10s.n_cols != corner.n_elem || corner.n_elem != weight.n_elem) {
    critical("{}: tree input pair and angle dimensions disagree", caller);
    exit(1);
  }
  if (!std::isfinite(a) || a < limits.a_min || a >= 1.0
      || !std::isfinite(shift) || nullptr == cosmology.lnPL) {
    critical("{}: initialize power tables and use a_min<=a<1", caller);
    exit(1);
  }
  for (arma::uword point=0; point<k.n_elem; point++) {
    if (k(point) <= 0.0) {
      critical("{}: tree wavenumbers must be positive", caller);
      exit(1);
    }
  }

  // Each column of these transposes holds one original row.
  const arma::Mat<double> k_storage = k.t();
  const arma::Mat<double> pk_storage = pk.t();
  const arma::Mat<double> log_storage = log10s.t();
  const double* k_rows[2] = {k_storage.colptr(0), k_storage.colptr(1)};
  const double* pk_rows[2] = {pk_storage.colptr(0), pk_storage.colptr(1)};
  const double* modes = k_rows[1];
  const auto mode_log10k = ratio_mode_logs_cov(modes, nk, caller);
  int pair = 0;
  for (int first=0; first<nk; first++) {
    for (int second=first; second<nk; second++, pair++) {
      if (k_rows[0][pair] != modes[first] || k_rows[1][pair] != modes[second]) {
        critical("{}: K,Q must follow the complete upper-triangle order", caller);
        exit(1);
      }
    }
  }

  arma::Mat<double> result(npair, 3);
  double* average_rows[3] = {result.colptr(0), result.colptr(1), result.colptr(2)};
  if (use_geometry) {
    vector_cov(ratios, "ratio");
    matrix_cov(coeff_a, "A");
    matrix_cov(coeff_sum, "A+B");
    if (ratios.n_elem != log10s.n_rows || coeff_a.n_rows != log10s.n_rows
        || coeff_sum.n_rows != log10s.n_rows || coeff_a.n_cols != corner.n_elem
        || coeff_sum.n_cols != corner.n_elem) {
      critical("{}: ratio_geometry has incorrect mode or angle dimensions", caller);
      exit(1);
    }
    validate_ratio_modes_cov(modes, nk, ratios.memptr(), caller);
    const arma::Mat<double> a_storage = coeff_a.t();
    const arma::Mat<double> sum_storage = coeff_sum.t();
    std::vector<const double*> log_rows(nk), a_rows(nk), sum_rows(nk);
    for (int sep=0; sep<nk; sep++) {
      log_rows[sep] = log_storage.colptr(sep);
      a_rows[sep] = a_storage.colptr(sep);
      sum_rows[sep] = sum_storage.colptr(sep);
    }
    tree_averages_ratio_grouped_cov(nk, nangle, k_rows, pk_rows,
        corner.memptr(), weight.memptr(), a, mode_log10k.data(), log_rows.data(),
        shift, ratios.memptr(), a_rows.data(), sum_rows.data(), average_rows);
  } else {
    // Retain the general relative-log reader for callers who do not
    // supply the cached F2 coefficients.
    std::vector<const double*> log_rows(npair);
    std::vector<double> pair_log10k(npair);
    pair = 0;
    for (int first=0; first<nk; first++) {
      for (int second=first; second<nk; second++, pair++) {
        log_rows[pair] = log_storage.colptr(second-first);
        pair_log10k[pair] = mode_log10k[first];
      }
    }
    struct tree_ratio_rows_cov ratio_rows{};
    ratio_rows.log10k = pair_log10k.data();
    tree_averages_scaled_logk_cov(npair, nangle, k_rows, pk_rows,
        corner.memptr(), weight.memptr(), a, log_rows.data(), shift,
        &ratio_rows, average_rows);
  }
  return arma::Mat<double>(result.t());
}


// ---------------------------------------------------------------------------
// Planar tree-level averages used by the halo trispectrum.
//
// For each pair of wavenumber magnitudes K and Q, the C routine
// tree_averages_cov averages over the angle theta between k and q, with
// weights for integral dtheta/pi, the tree-level quantities
// AvgP = <P_lin(|k+q|)>, AvgB and AvgT.
//
// AvgB and AvgT are built from F2 and F3, the second- and third-order
// perturbation-theory kernels.
//
// corner = 1+cos(theta) avoids cancellation near theta = pi. The angular
// rule and its power samples are supplied together. The arrays must
// describe the same K,Q pairs and the same angular nodes; otherwise the
// cancellations between perturbation diagrams are lost.
//
// Arrays: k and pk arma::Mat [2,npair] (K,Q in (c/H0)^-1; P_lin(K),
// P_lin(Q) in (c/H0)^3); corner and weight arma::Col [nangle]; ps
// arma::Mat [npair,nangle], P_lin(|k+q|). The result is an arma::Mat
// [3,npair] with rows AvgP, AvgB, AvgT in (c/H0)^3, ^6, ^9.
// ---------------------------------------------------------------------------
arma::Mat<double> covariance_tree_averages_cpp(
    const arma::Mat<double>& k,      // [2,npair], positive K and Q
    const arma::Mat<double>& pk,     // [2,npair], matching linear power
    const arma::Col<double>& corner, // [nangle], stable 1+cos(theta)
    const arma::Col<double>& weight, // [nangle], normalized dtheta/pi weights
    const arma::Mat<double>& ps      // [npair,nangle], P(|K+Q|)
  )
{
  matrix_cov(k, "k");
  matrix_cov(pk, "pk");
  matrix_cov(ps, "ps");
  vector_cov(corner, "corner");
  vector_cov(weight, "weight");
  if (2 != k.n_rows
      || 2 != pk.n_rows
      || pk.n_cols != k.n_cols
      || ps.n_rows != k.n_cols
      || ps.n_cols != corner.n_elem
      || corner.n_elem != weight.n_elem) {
    critical("{}: tree input pair and angle dimensions disagree",
      "covariance_tree_averages_cpp");
    exit(1);
  }

  // The stable kernel formulas divide by K and Q.
  for (arma::uword point=0; point<k.n_elem; point++) {
    if (k(point) <= 0.0) {
      critical("{}: tree wavenumbers must be positive",
        "covariance_tree_averages_cpp");
      exit(1);
    }
  }

  // The weights integrate dtheta/pi over [0,pi], so they must sum to one
  // (to 1e-10). corner=0 (theta=pi) is excluded: |k+q| vanishes there
  // when K=Q, and the tree kernels divide by |k+q|^2.
  double normalization = 0.0;
  for (arma::uword node=0; node<corner.n_elem; node++) {
    if (corner(node) <= 0.0
        || corner(node) > 2.0
        || weight(node) <= 0.0) {
      critical("{}: need 0<corner<=2 and positive weights",
        "covariance_tree_averages_cpp");
      exit(1);
    }
    normalization += weight(node);
  }
  if (std::fabs(normalization-1.0) > 1.e-10) {
    critical("{}: angular weights must sum to one",
      "covariance_tree_averages_cpp");
    exit(1);
  }

  checked_count_cov(k.n_cols, "k pairs");
  checked_count_cov(corner.n_elem, "angles");
  arma::Mat<double> output(3, k.n_cols);
  double*** pair_inputs = (double***) malloc3d(2, 2, k.n_cols);
  double** angular_power = (double**) malloc2d(ps.n_rows, ps.n_cols);
  double** averages = (double**) malloc2d(3, k.n_cols);

  // K and Q label the two external modes, while ps samples their vector
  // sum as its relative angle changes. These are different physical axes.
  for (arma::uword pair=0; pair<k.n_cols; pair++) {
    for (int role=0; role<2; role++) {
      pair_inputs[0][role][pair] = k(role, pair);
      pair_inputs[1][role][pair] = pk(role, pair);
    }
    for (arma::uword node=0; node<corner.n_elem; node++) {
      angular_power[pair][node] = ps(pair, node);
    }
  }
  tree_averages_cov(k.n_cols, corner.n_elem, pair_inputs[0],
      pair_inputs[1], corner.memptr(), weight.memptr(), angular_power,
      averages);

  for (int role=0; role<3; role++) {
    for (arma::uword pair=0; pair<k.n_cols; pair++) {
      output(role, pair) = averages[role][pair];
    }
  }
  free(pair_inputs);
  free(angular_power);
  free(averages);
  return output;
}

// ---------------------------------------------------------------------------
// The five halo-model contributions to the angle-averaged trispectrum.
//
// The trispectrum T is the connected four-point function of the density
// in Fourier space. Its four density legs k,-k,q,-q can sit in one to
// four halos.
//
// The C routine halo_trispectrum_cov returns, at each point (K,Q,a),
//
//   T_1h = I04(K,K,Q,Q),
//   T_13 = 2 [P_K I11(K) I13(K,Q,Q) + P_Q I11(Q) I13(K,K,Q)],
//   T_22 = 2 I12(K,Q)^2 AvgP,
//   T_3h = 4 I12(K,Q) I11(K) I11(Q) AvgB,
//   T_4h = [I11(K) I11(Q)]^2 AvgT.
//
// Keep the five halo contributions separate in the returned array so
// callers can examine their scale dependence before projecting their sum.
// All supplied moments and powers must refer to the same density field.
//
// Inputs: pk and i11 arma::Mat [2,npoint] (K and Q rows), moments
// arma::Mat [5,npoint] in the roles of covariance_halo_moments_cpp, tree
// arma::Mat [3,npoint]. The result is an arma::Mat [5,npoint] with rows
// 1h, 2h(1+3), 2h(2+2), 3h, 4h, each in (c/H0)^9.
// ---------------------------------------------------------------------------
arma::Mat<double> covariance_halo_trispectrum_cpp(
    const arma::Mat<double>& pk,      // [2,npoint], linear power at K,Q
    const arma::Mat<double>& i11,     // [2,npoint], one-profile moments
    const arma::Mat<double>& moments, // [5,npoint], halo pair moments
    const arma::Mat<double>& tree     // [3,npoint], angular P/B/T averages
  )
{
  matrix_cov(pk, "pk");
  matrix_cov(i11, "i11");
  matrix_cov(moments, "moments");
  matrix_cov(tree, "tree");
  const arma::uword npoint = pk.n_cols;
  if (2 != pk.n_rows
      || 2 != i11.n_rows
      || 5 != moments.n_rows
      || 3 != tree.n_rows
      || i11.n_cols != npoint
      || moments.n_cols != npoint
      || tree.n_cols != npoint) {
    critical("{}: trispectrum inputs need 2,2,5,3 matching rows",
      "covariance_halo_trispectrum_cpp");
    exit(1);
  }

  checked_count_cov(npoint, "points");
  arma::Mat<double> output(5, npoint);
  double*** work = (double***) malloc3d(5, 5, npoint);

  // The C kernel consumes four tables with 2, 2, 5 and 3 physical roles.
  // Group their workspace with the five output terms; unused rows are
  // neither read nor included in the halo sums.
  for (arma::uword point=0; point<npoint; point++) {
    for (int role=0; role<2; role++) {
      work[0][role][point] = pk(role, point);
      work[1][role][point] = i11(role, point);
    }
    for (int role=0; role<5; role++) {
      work[2][role][point] = moments(role, point);
    }
    for (int role=0; role<3; role++) {
      work[3][role][point] = tree(role, point);
    }
  }

  // Plane 4 receives the five halo terms.
  halo_trispectrum_cov(npoint, work[0], work[1], work[2], work[3], work[4]);

  for (int role=0; role<5; role++) {
    for (arma::uword point=0; point<npoint; point++) {
      output(role, point) = work[4][role][point];
    }
  }
  free(work);
  return output;
}

// ---------------------------------------------------------------------------
// Halo-model power and its response to a background density mode.
//
// The C routine halo_response_cov evaluates, with P_2h = I11^2 P_lin,
//
//   P_halo = P_2h + I02,
//   D_halo = (growth_coefficient - dilation_coefficient * slope) P_2h + I12,
//
// where slope = dlnP_X/dlnk of the spectrum the caller chose. fractional
// returns D = (D_halo/P_halo) P_target instead of D_halo.
//
// The two coefficients and the differentiated spectrum are explicit:
// the Python workflow selects a response prescription, not the binding.
// Row 0 returns halo power; row 1 returns its dimensional response or
// the fractional response transferred to the supplied target power.
//
// inputs is an arma::Mat [6,npoint] with rows P_lin, P_target, I11,
// I02(k,k), I12(k,k) and slope. The result is an arma::Mat [2,npoint];
// powers and responses are in (c/H0)^3.
// ---------------------------------------------------------------------------
arma::Mat<double> covariance_halo_response_cpp(
    const arma::Mat<double>& inputs, // [6,npoint], halo inputs
    const double growth_coefficient,   // constant growth contribution
    const double dilation_coefficient, // coefficient of logarithmic slope
    const bool fractional              // transfer D_halo/P_halo to P_target
  )
{
  matrix_cov(inputs, "inputs");
  if (6 != inputs.n_rows
      || !std::isfinite(growth_coefficient)
      || !std::isfinite(dilation_coefficient)) {
    critical("{}: need six response rows and finite coefficients",
      "covariance_halo_response_cpp");
    exit(1);
  }

  // halo_response_cov requires a positive P_halo = I11^2 P_lin + I02 (the
  // fractional response divides by it), so check that here first.
  for (arma::uword point=0; point<inputs.n_cols; point++) {
    const double i11 = inputs(2, point);
    const double phalo = i11*i11*(inputs(0, point))
                         +inputs(3, point);
    if (!std::isfinite(phalo)
        || phalo <= 0.0) {
      critical("{}: supplied moments must give positive halo P",
        "covariance_halo_response_cpp");
      exit(1);
    }
  }

  // Workspace plane 0 holds the six input rows; rows 0 and 1 of plane 1
  // receive P_halo and D.
  checked_count_cov(inputs.n_cols, "points");
  arma::Mat<double> output(2, inputs.n_cols);
  double*** work = (double***) malloc3d(2, 6, inputs.n_cols);
  for (int role=0; role<6; role++) {
    for (arma::uword point=0; point<inputs.n_cols; point++) {
      work[0][role][point] = inputs(role, point);
    }
  }
  halo_response_cov(inputs.n_cols, growth_coefficient,
      dilation_coefficient, fractional, work[0], work[1]);
  for (int role=0; role<2; role++) {
    for (arma::uword point=0; point<inputs.n_cols; point++) {
      output(role, point) = work[1][role][point];
    }
  }
  free(work);
  return output;
}


// ---------------------------------------------------------------------------
// Project the connected matter trispectrum through catalog windows.
//
// For an observable r measuring fields A,B, pair_window(r,node)=W_A W_B.
// projected(p*nbin+i,q*nbin+j,node) already contains both angular transforms
// of the matter trispectrum. The remaining integral is
//
//   C[(r,i),(s,j)] = sum_node W_r W_s projected measure.
//
// Group observables by probe because catalog pairs with the same probes
// share this transformed matter function. A task handles one pair of
// angular bins and all its catalog pairs.
//
// The C projection retains its ordered radial sum and SIMD arithmetic;
// Armadillo gives the notebook explicit observable, angular-bin and
// radial-node axes.
//
// Units: W_A W_B in (c/H0)^-2, the transformed trispectrum in (c/H0)^9
// and measure = dchi/(area f_K^6) in (c/H0)^-5 per sr, so the result, an
// arma::Mat [nobs*nbin,nobs*nbin] with bin inside observable, is
// dimensionless.
//
// C reads only the upper triangle i <= j of the combined (probe,bin)
// index of projected and writes both triangles of the result. Inputs are
// const Armadillo copies; the caller's arrays are untouched.
// ---------------------------------------------------------------------------
arma::Mat<double> covariance_project_connected_cpp(
    const arma::Col<int>& probes,        // [nobs], xi+,xi-,gamma_t,w = 0..3
    const arma::Mat<double>& pair_window,// [nobs,nnode], W_A W_B
    const arma::Cube<double>& projected, // [4*nbin,4*nbin,nnode], T
    const arma::Col<double>& measure     // [nnode], dchi/(area*f_K^6)
  )
{
  if (probes.is_empty()
      || measure.is_empty()
      || pair_window.n_rows != probes.n_elem
      || pair_window.n_cols != measure.n_elem
      || projected.n_rows < 4
      || 0 != projected.n_rows%4
      || projected.n_cols != projected.n_rows
      || projected.n_slices != measure.n_elem
      || !pair_window.is_finite()
      || !projected.is_finite()
      || !measure.is_finite()) {
    critical("{}: inconsistent connected projection axes",
      "covariance_project_connected_cpp");
    exit(1);
  }

  // C selects the rows of projected by probe, so an ID outside 0..3
  // would read outside the supplied cube.
  if (arma::any(probes < XI_PLUS_COV)
      || arma::any(probes > W_THETA_COV)) {
    critical("{}: connected probe IDs must lie in 0..3",
      "covariance_project_connected_cpp");
    exit(1);
  }

  // Counts for the C routine. checked_count_cov
  // (covariances/dimensions_cov.hpp) stops the process when a count, or
  // a product formed in 64 bits, exceeds int:
  //   nobs       - measured catalog pairs
  //   nnode      - common radial quadrature nodes
  //   nbin       - angular bins per statistic
  //   ntransform - combined probe and angular-bin axis, 4*nbin
  //   ndata      - covariance dimension, nobs*nbin
  //   nmatter    - radial T rows, one per (t,u) pair: ntransform squared
  const int nobs = checked_count_cov(probes.n_elem, "probes");
  const int nnode = checked_count_cov(measure.n_elem, "measure");
  const int nbin = checked_count_cov(projected.n_rows, "projected")/4;
  const int ntransform = checked_count_cov(std::uint64_t(4)*nbin, "ntransform");
  const int ndata = checked_count_cov(std::uint64_t(nobs)*nbin, "ndata");
  arma::Mat<double> output(ndata, ndata);
  const int nmatter =
      checked_count_cov(std::uint64_t(ntransform)*ntransform, "projected rows");
  double** windows = (double**) malloc2d(nobs, nnode);
  double** matter = (double**) malloc2d(nmatter, nnode);
  double** result = (double**) malloc2d(ndata, ndata);

  // Copy by physical indices. C expects the radial node to vary fastest;
  // its assembler supplies probe grouping, integration and parallel work.
  for (int row=0; row<nobs; row++) {
    for (int node=0; node<nnode; node++) {
      windows[row][node] = pair_window(row, node);
    }
  }
  for (int first=0; first<ntransform; first++) {
    for (int second=0; second<ntransform; second++) {
      for (int node=0; node<nnode; node++) {
        matter[first*ntransform+second][node] = projected(first, second, node);
      }
    }
  }

  // One call groups the observables by probe, integrates every angular
  // block over the radial nodes and overwrites both triangles of result.
  connected_matrix_cov(nobs, nbin, nnode, probes.memptr(), windows,
      matter, measure.memptr(), result);

  // Copy back by (row, column) and release the C workspaces.
  for (int row=0; row<ndata; row++) {
    for (int col=0; col<ndata; col++) {
      output(row, col) = result[row][col];
    }
  }
  free(windows);
  free(matter);
  free(result);
  return output;
}

// --- Notebook registration ------------------------------------------------
// Copy NumPy values into Armadillo before calling the typed wrappers.
// CARMA hands each returned allocation to its NumPy array, which keeps it
// valid across later calls.
//
// carma::col_to_arr returns a column with shape [n,1]; reshape(-1)
// exposes the same data as [n].
//
// col_to_arr copies a const result, as below. A wrapper result returned
// by value is a temporary that CARMA's pybind11 converter moves instead.
void bind_covariance_nongaussian_notebook(py::module_& module)
{
  // SSC ingredients: the footprint variance of each shell and the shell
  // response of each observable.
  //
  // mask_cl [nmask], distance [nnode], power [nnode,nmask] -> [nnode].
  module.def("covariance_ssc_mask_variance", [](
          const py::object& mask_cl,
          const double area_sr,
          const py::object& distance,
          const py::object& power) {
        const arma::Col<double> mask_cl_input =
            notebook_input_cov<arma::Col<double>>(mask_cl, 1);
        const arma::Col<double> distance_input =
            notebook_input_cov<arma::Col<double>>(distance, 1);
        const arma::Mat<double> power_input =
            notebook_input_cov<arma::Mat<double>>(power, 2);
        const arma::Col<double> result = covariance_ssc_mask_variance_cpp(
            mask_cl_input,
            area_sr, distance_input, power_input);
        py::object arr = carma::col_to_arr(result);
        return arr.attr("reshape")(-1);
      },
      "Long-mode Limber background strength [nnode], in c/H0 length units.",
      py::arg("mask_cl"), py::arg("area_sr"),
      py::arg("distance"), py::arg("power"));

  // distance [nnode], signal [nrow], and pair_window, mean_window and
  // power_response [nrow,nnode] -> response [nrow,nnode].
  module.def("covariance_ssc_shell_response", [](
          const py::object& distance,
          const py::object& signal,
          const py::object& pair_window,
          const py::object& mean_window,
          const py::object& power_response) {
        const arma::Col<double> distance_input =
            notebook_input_cov<arma::Col<double>>(distance, 1);
        const arma::Col<double> signal_input =
            notebook_input_cov<arma::Col<double>>(signal, 1);
        const arma::Mat<double> pair_window_input =
            notebook_input_cov<arma::Mat<double>>(pair_window, 2);
        const arma::Mat<double> mean_window_input =
            notebook_input_cov<arma::Mat<double>>(mean_window, 2);
        const arma::Mat<double> power_response_input =
            notebook_input_cov<arma::Mat<double>>(power_response, 2);

        return covariance_ssc_shell_response_cpp(
            distance_input,
            signal_input, pair_window_input, mean_window_input,
            power_response_input);
      },
      "Observable response [nrow,nnode], including projected mean subtraction.",
      py::arg("distance"), py::arg("signal"),
      py::arg("pair_window"), py::arg("mean_window"),
      py::arg("power_response"));

  // Halo-model mass moments, read by the trispectrum and halo response below.
  //
  // a [na], k [na,nk], lnm_edges [npanel+1] -> tuple (I11 [na,nk],
  // moments [5,na,nk*(nk+1)/2] or None).
  module.def("covariance_halo_moments", [](
          const py::object& a,
          const py::object& k,
          const py::object& lnm_edges,
          const int nquad,
          const bool pair_moments) {
        const arma::Col<double> a_input =
            notebook_input_cov<arma::Col<double>>(a, 1);
        const arma::Mat<double> k_input =
            notebook_input_cov<arma::Mat<double>>(k, 2);
        const arma::Col<double> lnm_edges_input =
            notebook_input_cov<arma::Col<double>>(lnm_edges, 1);

        return covariance_halo_moments_cpp(
            a_input, k_input,
            lnm_edges_input, nquad, pair_moments);
      },
      "Return I11 [na,nk] and moments [5,na,nk*(nk+1)/2]. "
      "pair_moments=False omits pair sums and returns (I11, None). "
      "Both use the cb halo convention.",
      py::arg("a"), py::arg("k"),
      py::arg("lnm_edges"), py::arg("nquad"),
      py::arg("pair_moments") = true);

  // Power readers at one scale factor.
  //
  // k [nk] -> power [nk]; k [nrow,ncol] -> power [nrow,ncol]. The
  // trailing return type -> py::object lets one lambda return either rank;
  // py::cast converts the matrix result with CARMA.
  module.def("covariance_power",
      [](const double a, const py::object& k,
         const bool linear) -> py::object {
        if (py::isinstance(
            k, py::module_::import("numpy.ma").attr("MaskedArray"))) {
          critical("notebook_input_cov: masked values are not supported");
          exit(1);
        }
        const py::object array =
            py::module_::import("numpy").attr("asarray")(k);
        if (1 == py::cast<int>(array.attr("ndim"))) {
          const arma::Col<double> grid =
              notebook_input_cov<arma::Col<double>>(array, 1);
          const arma::Col<double> result =
              covariance_power_vector_cpp(a, grid, linear);
          py::object arr = carma::col_to_arr(result);
          return arr.attr("reshape")(-1);
        }
        const arma::Mat<double> grid =
            notebook_input_cov<arma::Mat<double>>(array, 2);
        return py::cast(covariance_power_cpp(a, grid, linear));
      },
      "Read a k vector or matrix at one a; preserve its physical axes.",
      py::arg("a"), py::arg("k"), py::arg("linear") = true);

  // log10k [nrow,ncol] -> linear power [nrow,ncol]; the scalar shift
  // carries the per-shell factor: k = 10^(log10k+shift). Same contract as
  // the production binding of the same name.
  module.def("covariance_power_logk",
      [](const double a, const py::object& log10k,
         const double shift) -> py::object {
        const arma::Mat<double> grid =
            notebook_input_cov<arma::Mat<double>>(log10k, 2);
        return py::cast(covariance_power_logk_cpp(a, grid, shift));
      },
      "Linear power for a base-10 log-wavenumber matrix plus one shift.",
      py::arg("a"), py::arg("log10k"), py::arg("shift"));

  // Connected (cNG) ingredients: tree-level angular averages, halo trispectrum.
  //
  // Fused form: P(|K+Q|) evaluated pair by pair in one OpenMP team;
  // bit-for-bit covariance_power_logk + covariance_tree_averages.
  //
  // The five notebook_input_cov copies below are temporaries: they live
  // until the end of the full return expression, so through the call.
  module.def("covariance_tree_averages_logk",
      [](const py::object& k, const py::object& pk,
         const py::object& corner, const py::object& weight,
         const double a, const py::object& log10s,
         const double shift) -> py::object {
        return py::cast(covariance_tree_averages_logk_cpp(
            notebook_input_cov<arma::Mat<double>>(k, 2),
            notebook_input_cov<arma::Mat<double>>(pk, 2),
            notebook_input_cov<arma::Col<double>>(corner, 1),
            notebook_input_cov<arma::Col<double>>(weight, 1),
            a,
            notebook_input_cov<arma::Mat<double>>(log10s, 2),
            shift));
      },
      "Planar P/B/T averages [3,npair] from the log table plus one shift.",
      py::arg("k"), py::arg("pk"), py::arg("corner"), py::arg("weight"),
      py::arg("a"), py::arg("log10s"), py::arg("shift"));

  // Compressed relative momenta use the identical grouped tree kernel
  // as the production binding, through owning Armadillo inputs.
  module.def("covariance_tree_averages_ratio",
      [](const py::object& k, const py::object& pk,
         const py::object& corner, const py::object& weight,
         const double a, const py::object& log10s, const double shift,
         const py::object& raw_ratio_geometry) -> py::object {
        const bool use_geometry = !raw_ratio_geometry.is_none();
        arma::Col<double> ratios;
        arma::Mat<double> coeff_a, coeff_sum;
        if (use_geometry) {
          if (!py::isinstance<py::tuple>(raw_ratio_geometry)) {
            critical("covariance_tree_averages_ratio: ratio_geometry must be a tuple (ratio, A, A+B)");
            exit(1);
          }
          const auto geometry = py::reinterpret_borrow<py::tuple>(raw_ratio_geometry);
          if (3 != geometry.size()) {
            critical("covariance_tree_averages_ratio: ratio_geometry must contain three arrays");
            exit(1);
          }
          ratios = notebook_input_cov<arma::Col<double>>(geometry[0], 1);
          coeff_a = notebook_input_cov<arma::Mat<double>>(geometry[1], 2);
          coeff_sum = notebook_input_cov<arma::Mat<double>>(geometry[2], 2);
        }
        return py::cast(covariance_tree_averages_ratio_cpp(
            notebook_input_cov<arma::Mat<double>>(k, 2),
            notebook_input_cov<arma::Mat<double>>(pk, 2),
            notebook_input_cov<arma::Col<double>>(corner, 1),
            notebook_input_cov<arma::Col<double>>(weight, 1),
            a, notebook_input_cov<arma::Mat<double>>(log10s, 2), shift,
            use_geometry, ratios, coeff_a, coeff_sum));
      },
      "Upper triangle of a uniform log grid. Row j-i holds relative "
      "log10(|K+Q|/K). Optional ratio_geometry=(ratio, A, A+B).",
      py::arg("k"), py::arg("pk"), py::arg("corner"), py::arg("weight"),
      py::arg("a"), py::arg("log10s"), py::arg("shift"),
      py::arg("ratio_geometry") = py::none());

  // k and pk [2,npair], corner and weight [nangle], ps [npair,nangle]
  // -> averages [3,npair]: <P>, <B_tree>, <T_tree>.
  module.def("covariance_tree_averages", [](
          const py::object& k,
          const py::object& pk,
          const py::object& corner,
          const py::object& weight,
          const py::object& ps) {
        const arma::Mat<double> k_input =
            notebook_input_cov<arma::Mat<double>>(k, 2);
        const arma::Mat<double> pk_input =
            notebook_input_cov<arma::Mat<double>>(pk, 2);
        const arma::Col<double> corner_input =
            notebook_input_cov<arma::Col<double>>(corner, 1);
        const arma::Col<double> weight_input =
            notebook_input_cov<arma::Col<double>>(weight, 1);
        const arma::Mat<double> ps_input =
            notebook_input_cov<arma::Mat<double>>(ps, 2);

        return covariance_tree_averages_cpp(
            k_input, pk_input,
            corner_input, weight_input, ps_input);
      },
      "Planar P/B/T averages [3,npair] from supplied linear-power inputs.",
      py::arg("k"), py::arg("pk"),
      py::arg("corner"), py::arg("weight"),
      py::arg("ps"));

  // pk and i11 [2,npoint], moments [5,npoint], tree [3,npoint]
  // -> terms [5,npoint].
  module.def("covariance_halo_trispectrum", [](
          const py::object& pk,
          const py::object& i11,
          const py::object& moments,
          const py::object& tree) {
        const arma::Mat<double> pk_input =
            notebook_input_cov<arma::Mat<double>>(pk, 2);
        const arma::Mat<double> i11_input =
            notebook_input_cov<arma::Mat<double>>(i11, 2);
        const arma::Mat<double> moments_input =
            notebook_input_cov<arma::Mat<double>>(moments, 2);
        const arma::Mat<double> tree_input =
            notebook_input_cov<arma::Mat<double>>(tree, 2);

        return covariance_halo_trispectrum_cpp(
            pk_input,
            i11_input, moments_input, tree_input);
      },
      "Return five halo terms [5,npoint]: 1h,2h(13),2h(22),3h,4h.",
      py::arg("pk"), py::arg("i11"),
      py::arg("moments"), py::arg("tree"));

  // Halo power and its response to the background mode, for SSC.
  //
  // inputs [6,npoint] -> [2,npoint]: P_halo and dP/d(delta_b).
  module.def("covariance_halo_response", [](
          const py::object& inputs,
          const double growth_coefficient,
          const double dilation_coefficient,
          const bool fractional) {
        const arma::Mat<double> inputs_input =
            notebook_input_cov<arma::Mat<double>>(inputs, 2);
        return covariance_halo_response_cpp(
            inputs_input,
            growth_coefficient, dilation_coefficient, fractional);
      },
      "Return halo power and dimensional response [2,npoint].",
      py::arg("inputs"), py::arg("growth_coefficient"),
      py::arg("dilation_coefficient"), py::arg("fractional") = true);

  // Connected matrix assembly through the catalog windows.
  //
  // probes [nobs] int32, pair_window [nobs,nnode], projected
  // [4*nbin,4*nbin,nnode] and measure [nnode] -> [nobs*nbin,nobs*nbin].
  //
  // The docstring is a raw string literal, R"doc( ... )doc": the text
  // between the delimiters is kept verbatim, line breaks and quotes included.
  module.def("covariance_project_connected", [](
          const py::object& probes,
          const py::object& pair_window,
          const py::object& projected,
          const py::object& measure) {
        const arma::Col<int> probes_input =
            notebook_input_cov<arma::Col<int>>(probes, 1);
        const arma::Mat<double> pair_window_input =
            notebook_input_cov<arma::Mat<double>>(pair_window, 2);
        const arma::Cube<double> projected_input =
            notebook_input_cov<arma::Cube<double>>(projected, 3);
        const arma::Col<double> measure_input =
            notebook_input_cov<arma::Col<double>>(measure, 1);
        return covariance_project_connected_cpp(
            probes_input,
            pair_window_input, projected_input, measure_input);
      },
      R"doc(Project a connected matter table through every catalog pair.

probes[observable] is int32: 0 xi+, 1 xi-, 2 gamma_t, 3 w.
pair_window[observable,node] contains W_A*W_B in (c/H0)^-2.
projected[4*nbin,4*nbin,node] contains the already angularly/band-projected
matter trispectrum in (c/H0)^9, with bin inside probe on both axes.
Only its probe/bin upper triangle is consumed and mirrored in the result.
measure[node] supplies dchi/(area*f_K^6), in (c/H0)^-5. These three arrays
are float64 and share their radial nodes. Signed inputs are
retained. The common matter model and its approximations belong to the
caller; this operation does not compute halo physics or add SSC/noise.

Returns a symmetric [nobservable*nbin,nobservable*nbin] matrix, with bin
inside observable, as a new, self-contained NumPy array whose memory stays
valid across later calls. Every entry retains increasing radial-node sum
order. No input or cosmology/likelihood state is changed.
)doc",
      py::arg("probes"), py::arg("pair_window"),
      py::arg("projected"), py::arg("measure"));
}

} // namespace cosmolike_interface
