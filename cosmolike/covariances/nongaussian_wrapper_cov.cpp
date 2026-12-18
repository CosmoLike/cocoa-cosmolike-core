#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <cstdlib>
#include <spdlog/spdlog.h>

// Abort on invalid input like the data-vector layer: print through
// the shared logger, then end the process. No C++ exceptions.
using spdlog::critical;
using std::exit;

#include <carma.h>
#include <armadillo>
#include "gaussian_wrapper_cov.hpp"
#include "gaussian_cov.h"
#include "nongaussian_cov.h"
#include "spectra_cov.h"
#include "cosmolike/basics.h"
#include "cosmolike/IA.h"
#include "cosmolike/cosmo3D.h"
#include "cosmolike/halo.h"
#include "cosmolike/structs.h"

namespace py = pybind11;

namespace cosmolike_interface {

// ---------------------------------------------------------------------------
// Armadillo notebook wrappers of the covariance components.
//
// Each function below exposes one step of the covariance calculation:
//
//   NumPy argument (C order, Fortran order, a sliced view or read-only)
//     -> notebook_input_cov, called by the binding: a private copy in an
//        owning arma::Col, arma::Mat or arma::Cube; the caller's array is
//        never written or aliased
//     -> wrapper here: shape and physical-domain checks, then a short copy
//        into a padded malloc2d/malloc3d C workspace with contiguous rows
//     -> shared C routine: every integral, SIMD loop and OpenMP team, the
//        same routine that the production interface calls
//     -> copy back into Armadillo; CARMA exports the result to NumPy,
//        where it owns its memory independently of later calls.
//
// Checks print through the shared logger and end the process (critical
// and exit), exactly as the C routines do on the inputs they check
// themselves; the wrappers test shapes, physical domains and
// initialization first, so the C routines can trust the rest. Core
// units: distances
// in c/H0, wavenumbers in (c/H0)^-1, matter power in (c/H0)^3 and white
// noise in steradians.
// ---------------------------------------------------------------------------


// ---------------------------------------------------------------------------
// Inspect covariance spectra and their radial inputs in a notebook.
//
// PHYSICAL QUANTITY
// A Gaussian covariance pairs the fields of two measured spectra AB and
// CD as AC*BD + AD*BC, so it needs the angular power spectrum of every
// pair of catalogs, including pairs absent from the data vector. In the
// Limber approximation each one is a radial integral,
//
//   C_AB(ell) = integral dchi W_A W_B P((ell+1/2)/f_K, a) / f_K^2,
//
// evaluated on one common Gauss-Legendre rule over the supplied panels in
// scale factor (radial_inputs_cov, limber_spectra_cov). include_rsd adds
// one common RSD window to each lens wherever it appears. include_ia adds
// the signed NLA window or, for TATT, its further E terms and B spectra
// (tatt_spectra_cov). include_oneloop adds the one-loop galaxy-bias terms
// of the core's b2 and bs2 to every pair with a lens field
// (oneloop_bias_spectra_cov). nonlimber_lmax > 0 adds the
// exact-minus-matched separable linear spectra to every row containing a
// lens field, at integer ell in [2,nonlimber_lmax] (apply_nonlimber_cov).
// A positive nonlimber_lowrank_rank then replaces gg with the nonlinear
// SVD projection while gs keeps FKEM.
// The fields are the lens samples followed by the source samples.
//
// RETURNED DICT
//   spectra    arma::Cube [nell,nfield,nfield], dimensionless E spectra
//              in the core C_ell convention, no noise, exactly symmetric
//   b_spectra  the same axes for TATT B modes; None for NLA or no IA
//   geometry   arma::Mat [4,nnode]: a, chi, f_K and the dchi weight, the
//              last three in c/H0
//   windows    arma::Cube [3,nfield,nnode]: density, lensing/magnification
//              and signed NLA windows, in (c/H0)^-1
//   nlens, nsource  field counts; nnode = npanel*nquad radial nodes
//
// OWNERSHIP AND STATE
// Armadillo vectors describe the requested grids. CARMA converts the
// resulting matrices and cubes at the Python boundary. A later call or
// cosmology change cannot alter an earlier result. The C snapshot is
// temporary and its unique_ptr releases it even if Python allocation fails.
// No Ntable field, data-vector mask, covariance or likelihood state changes;
// only lazily built core tables are filled.
//
// The C routine stores one row per unordered field pair. Python receives
// a full symmetric [ell][field][field] array, plus copies of the radial
// geometry and window tables so it can audit the integration inputs.
// ---------------------------------------------------------------------------


// ---------------------------------------------------------------------------
// Long-mode background strength of each radial shell for SSC.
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
// so that delta C_AB = integral dchi Phi delta_b(chi). Inputs: distance
// arma::Col [nnode] (f_K, c/H0); signal arma::Col [nrow], the full C_AB
// of each row; pair_window, mean_window and power_response arma::Mat
// [nrow,nnode] in (c/H0)^-2, (c/H0)^-1 and (c/H0)^3. pair_window includes
// the spin convention of the spectra; mean_window is zero for a field not
// normalized by its catalog mean. The result is an arma::Mat [nrow,nnode]
// in (c/H0)^-1.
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
// with b_0 = 1 and b_1 the linear halo bias; halo_cov.c derives it and
// cites its sources. I11 receives the low-mass completion that gives
// I11(k->0) = 1.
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
  // profile tables: a must lie in their initialized range [a_min,1), k is
  // nonnegative (k=0 is the large-scale limit, u=1), and the mass panels
  // increase inside [halo_sigma_min, halo_m[RANGE_MAX]].
  if (cosmology.lnPL == nullptr
      || cosmology.G == nullptr
      || like.halo_model[3] != HALO_PROFILE_NFW) {
    critical("{}: initialize cosmology and NFW halo profiles",
      "covariance_halo_moments_cpp");
    exit(1);
  }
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
  if (!pair_moments) {
    return py::make_tuple(carma::mat_to_arr(i11), py::none());
  }
  return py::make_tuple(carma::mat_to_arr(i11), carma::cube_to_arr(moments));
}

// ---------------------------------------------------------------------------
// Matter power spectrum at one scale factor on a caller-chosen k grid.
//
// Read one vector or a matrix of physical wavenumbers at a shared a.
// Matrix rows are independent integration batches distributed by C over
// OpenMP workers; a vector is a single row, read in order by one worker.
// The C routine power_rows_cov calls the core readers: linear selects the
// linear total-matter p_lin(k,a), otherwise the configured nonlinear
// Pdelta(k,a). k is an arma::Mat in (c/H0)^-1; the result is an arma::Mat
// of the same shape in (c/H0)^3. The k grid belongs to the caller; no
// Ntable setting changes.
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
      || cosmology.lnPL == nullptr
      || (!linear
          && cosmology.lnP == nullptr)) {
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
// shell. This wrapper reaches linear_power_logk_rows_cov, which skips the
// per-sample log10 of the standard reader (spectra_cov.h documents the
// mechanism). The result is not bitwise the standard reader at
// k = 10^(log10k+shift): the shifted sum rounds differently in the last
// bits. log10k is an arma::Mat of finite values of either sign; the
// result has its shape, in (c/H0)^3.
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
      || cosmology.lnPL == nullptr) {
    critical("{}: initialize power tables and use a_min<=a<1",
      "covariance_power_logk_cpp");
    exit(1);
  }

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
// Tree-level averages fed by the log-domain reader, block by block.
//
// Bit-for-bit covariance_power_logk_cpp followed by
// covariance_tree_averages_cpp, but the npair x nangle power table never
// exists in full: tree_averages_logk_cov (spectra_cov.c, whose header
// carries the full argument) evaluates one even block of pairs at a time
// into a cache-resident buffer. log10s is the run-constant [npair,nangle]
// base-10 log of the internal momenta and shift is -log10(f_K); the
// result is an arma::Mat [3,npair] with rows AvgP, AvgB, AvgT.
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
  if (k.n_rows != 2
      || pk.n_rows != 2
      || pk.n_cols != k.n_cols
      || log10s.n_rows != k.n_cols
      || log10s.n_cols != corner.n_elem
      || corner.n_elem != weight.n_elem) {
    critical("{}: tree input pair and angle dimensions disagree",
      "covariance_tree_averages_logk_cpp");
    exit(1);
  }
  if (!std::isfinite(a)
      || a < limits.a_min
      || a >= 1.0
      || !std::isfinite(shift)
      || cosmology.lnPL == nullptr) {
    critical("{}: initialize power tables and use a_min<=a<1",
      "covariance_tree_averages_logk_cpp");
    exit(1);
  }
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

  // Contiguous copies for the C driver: pair inputs, the log table and
  // the three output rows. The copies are the notebook wrapper's known
  // exploration overhead; the production binding borrows instead.
  const arma::uword npair = k.n_cols;
  const arma::uword nangle = corner.n_elem;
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

// ---------------------------------------------------------------------------
// Planar tree-level averages used by the halo trispectrum.
//
// For each pair of wavenumber magnitudes K and Q, the C routine
// tree_averages_cov averages over the angle theta between k and q, with
// weights for integral dtheta/pi, the tree-level quantities
// AvgP = <P_lin(|k+q|)>, AvgB and AvgT built from the F2 and F3 kernels.
// corner = 1+cos(theta) avoids cancellation near theta = pi.
// The angular rule and its power samples are supplied together. The
// arrays must describe the same K,Q pairs and the same angular nodes;
// otherwise the cancellations between perturbation diagrams are lost.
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
  if (k.n_rows != 2
      || pk.n_rows != 2
      || pk.n_cols != k.n_cols
      || ps.n_rows != k.n_cols
      || ps.n_cols != corner.n_elem
      || corner.n_elem != weight.n_elem) {
    critical("{}: tree input pair and angle dimensions disagree",
      "covariance_tree_averages_cpp");
    exit(1);
  }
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
// Four density legs k,-k,q,-q can sit in one to four halos. The C routine
// halo_trispectrum_cov returns, at each point (K,Q,a),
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
  if (pk.n_rows != 2
      || i11.n_rows != 2
      || moments.n_rows != 5
      || tree.n_rows != 3
      || i11.n_cols != npoint
      || moments.n_cols != npoint
      || tree.n_cols != npoint) {
    critical("{}: trispectrum inputs need 2,2,5,3 matching rows",
      "covariance_halo_trispectrum_cpp");
    exit(1);
  }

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
  if (inputs.n_rows != 6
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

}

// Abort on invalid input like the data-vector layer: print through
// the shared logger, then end the process. No C++ exceptions.
using spdlog::critical;
using std::exit;

#include "nongaussian_wrapper_cov.hpp"


namespace cosmolike_interface {

// ---------------------------------------------------------------------------
// Assemble Cov(AB,CD) from the Wick pairings AC*BD and AD*BC.
//
// spectra(ell,A,B) includes all internal field crosses, even those absent
// from the observable list. Each observable specifies the fields measured
// together. A bin operator converts its harmonic spectrum into the chosen
// angular statistic or Fourier bandpower. For observables r=AB and s=CD
// in bins i and j, the shared C assembler gaussian_matrix_cov computes
//
//   Cov[(r,i),(s,j)] = sum_ell K_i(ell) G_AB,CD(ell) K_j(ell),
//   G_AB,CD(ell)     = [(C_AC+N_AC)(C_BD+N_BD) + (C_AD+N_AD)(C_BC+N_BC)]
//                      / [(2 ell+1) fsky],   fsky = area_sr/(4 pi).
//
// N_AC equals noise(A) only when A and C are the same catalog: different
// catalogs have independent white noise. K_i is the bin-i row of the
// observable's probe operator; Fourier bands have a single probe row.
// Real-space spectra must use the convention of the spin operators: each
// source leg of a core C_ell carries sqrt((ell-1)(ell+2)/(ell(ell+1))),
// as observed_spectra applies in Python. Fourier bands average the core
// C_ell directly, and white noise never takes this factor.
//
// Real-space noise has an infinite multipole tail: integrate the signal
// and mixed terms, then add the exact pure-noise pair-count expression.
// Fourier bands instead keep all noise terms in their finite harmonic sum.
// With b_spectra, xi+/xi- blocks also add the BB Wick term (signal and
// mixed noise), with sign +1 for equal and -1 for different xi estimators:
// xi+ measures EE+BB and xi- measures EE-BB.
//
// The result is an arma::Mat [nobs*nbin,nobs*nbin], bin varying fastest
// inside each observable; C writes both triangles from one number. The
// estimators are dimensionless, and so is their covariance. All inputs
// are const Armadillo copies made by the binding, so the caller's NumPy
// arrays, in any memory order or slice, are never modified.
//
// Public arrays use Armadillo axes. The short C workspace copies below
// follow cosmo2D_wrapper.cpp: C requires contiguous multipole rows, whereas
// Armadillo stores columns contiguously. No pointer vectors describe user
// arrays. The shared C assembler retains SIMD arithmetic and sum order;
// complete independent observable blocks share an OpenMP team.
// ---------------------------------------------------------------------------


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
// angular bins and all its catalog pairs. The C projection retains its
// ordered radial sum and SIMD arithmetic; Armadillo gives the notebook
// explicit observable, angular-bin and radial-node axes.
//
// Units: W_A W_B in (c/H0)^-2, the transformed trispectrum in (c/H0)^9
// and measure = dchi/(area f_K^6) in (c/H0)^-5 per sr, so the result, an
// arma::Mat [nobs*nbin,nobs*nbin] with bin inside observable, is
// dimensionless. C reads only the upper triangle i <= j of the combined
// (probe,bin) index of projected and writes both triangles of the result.
// Inputs are const Armadillo copies; the caller's arrays are untouched.
// ---------------------------------------------------------------------------
arma::Mat<double> covariance_project_connected_cpp(
    const arma::Col<int>& probes,        // (observable), xi+,xi-,gamma_t,w
    const arma::Mat<double>& pair_window,// (observable,node), W_A W_B
    const arma::Cube<double>& projected, // (4*bin,4*bin,node), transformed T
    const arma::Col<double>& measure     // (node), dchi/(area*f_K^6)
  )
{
  if (probes.is_empty()
      || measure.is_empty()
      || pair_window.n_rows != probes.n_elem
      || pair_window.n_cols != measure.n_elem
      || projected.n_rows < 4
      || projected.n_rows%4 != 0
      || projected.n_cols != projected.n_rows
      || projected.n_slices != measure.n_elem
      || !pair_window.is_finite()
      || !projected.is_finite()
      || !measure.is_finite()) {
    critical("{}: inconsistent connected projection axes",
      "covariance_project_connected_cpp");
    exit(1);
  }
  if (arma::any(probes < XI_PLUS_COV)
      || arma::any(probes > W_THETA_COV)) {
    critical("{}: connected probe IDs must lie in 0..3",
      "covariance_project_connected_cpp");
    exit(1);
  }

  const int nobs = probes.n_elem;   // measured catalog pairs
  const int nnode = measure.n_elem; // common radial quadrature
  const int nbin = projected.n_rows/4; // angular bins per statistic
  arma::Mat<double> output(nobs*nbin, nobs*nbin);
  const int ntransform = 4*nbin; // combined probe and angular-bin axis
  double** windows = (double**) malloc2d(nobs, nnode);
  double** matter = (double**) malloc2d(ntransform*ntransform, nnode);
  double** result = (double**) malloc2d(nobs*nbin, nobs*nbin);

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
  for (int row=0; row<nobs*nbin; row++) {
    for (int col=0; col<nobs*nbin; col++) {
      output(row, col) = result[row][col];
    }
  }
  free(windows);
  free(matter);
  free(result);
  return output;
}

}
