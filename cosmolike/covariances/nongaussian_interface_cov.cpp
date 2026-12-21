#include "dimensions_cov.hpp"
#include <cmath>
#include <cstdlib>
#include <limits>
#include <pybind11/numpy.h>
#include <spdlog/spdlog.h>
#include <vector>
#include "nongaussian_interface_cov.hpp"
#include "cosmolike/basics.h"
#include "cosmolike/cosmo3D.h"
#include "cosmolike/halo_model/halo.h"
#include "cosmolike/structs.h"
#include "gaussian_cov.h"
#include "gaussian_interface_cov.hpp"
#include "nongaussian_cov.h"
#include "spectra_cov.h"

// Abort on invalid input like the data-vector layer: print through
// the shared logger, then end the process. No C++ exceptions.
using spdlog::critical;
using std::exit;
namespace py = pybind11;

namespace cosmolike_interface {

// ---------------------------------------------------------------------------
// Production bindings to the non-Gaussian covariance components:
// super-sample covariance (SSC, from density modes larger than the
// survey), halo-model moments and trispectra, and the connected
// non-Gaussian (cNG) matrix.
//
// NumPy owns all arrays. A C-contiguous (C-order) array stores each row
// as one unbroken block of adjacent elements, so the C components can
// read its rows in place. The small pointer vectors below hold only the
// row addresses; they copy no data.
//
// Inputs are borrowed: C reads the caller's NumPy memory directly, without
// a copy, and never writes to it.
//
// original_array_cov<T> checks dtype and C order before the typed
// borrow; storage_cov rejects masked or unaligned arrays. Binding
// noconvert() prevents an implicit copy or dtype conversion.
//
// Each output is a cov_array allocated in its binding and owned by Python
// once returned.
//
// Units are the core ones: distances in c/H0, wavenumbers in (c/H0)^-1,
// power in (c/H0)^3, angles in radians and areas in steradians.
//
// Threads: these conversions open no OpenMP region and call no BLAS
// routine. Each C component distributes its own loop over the OpenMP
// team.
//
// Only covariance_halo_moments and covariance_power read core state that
// is initialized on first use: lazy halo tables, and the Pdelta run-mode
// latch (a static value that the first nonlinear power call writes).
//
// Their C routines initialize it serially before any worker reads it, and
// the vector power path is serial throughout.
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Variance of the survey-averaged background mode delta_b at each shell.
//
// The output describes the background power of a radial shell in the
// long-mode Limber approximation. It has units of length; the radial
// quadrature weight is applied later when the observable responses meet:
//
//   sigma_b^2(chi) = sum_L (2L+1) C_L^W P_lin((L+1/2)/f_K, a)
//                    / [area_sr^2 f_K^2],
//
// where C_L^W is the angular power spectrum of the survey mask and f_K
// the transverse comoving distance of the shell.
//
// Arrays: mask_cl[nmask] raw mask power, distance[nnode] f_K in c/H0,
// power[nnode,nmask] = P_lin((L+1/2)/f_K, a) in (c/H0)^3 at each node and
// L; output sigma_b^2[nnode] in c/H0.
//
// Validation: raw-mask convention, shapes, finite values and positive
// distances. ssc_mask_variance_cov gives each OpenMP worker two radial
// nodes; it reads no core table.
// ---------------------------------------------------------------------------
static cov_array covariance_ssc_mask_variance(
    const py::object& raw_mask_cl, // raw footprint spectrum
    const double area_sr,    // footprint area in steradians
    const py::object& raw_distance,// positive transverse distances, c/H0
    const py::object& raw_power   // [nnode,nmask], linear power, (c/H0)^3
  )
{
  const auto mask_cl = original_array_cov<double>(raw_mask_cl);
  const auto distance = original_array_cov<double>(raw_distance);
  const auto power = original_array_cov<double>(raw_power);
  storage_cov(mask_cl, "mask_cl");
  storage_cov(distance, "distance");
  storage_cov(power, "power");

  raw_mask_cov(mask_cl, area_sr);
  vector_cov(distance, "distance");
  matrix_cov(power, "power");
  if (power.shape(0) != distance.size()
      || power.shape(1) != mask_cl.size()) {
    critical("{}: power must have shape [nnode,nmask]",
      "covariance_ssc_mask_variance");
    exit(1);
  }
  for (py::ssize_t node=0; node<distance.size(); node++) {
    if (distance.data()[node] <= 0.0) {
      critical("{}: distance must be positive",
        "covariance_ssc_mask_variance");
      exit(1);
    }
  }

  const int nnode = checked_count_cov(distance.size(), "distance");
  const int nmask = checked_count_cov(mask_cl.size(), "mask_cl");
  cov_array output(distance.size());
  std::vector<const double*> rows = input_rows_cov(power);
  ssc_mask_variance_cov(nnode, nmask, area_sr,
      mask_cl.data(), distance.data(), rows.data(), output.mutable_data());
  return output;
}

// ---------------------------------------------------------------------------
// Response of each projected spectrum to the background mode of a shell.
//
// Each row describes one observable at one multipole. Its shell response
// includes the change of matter clustering and, when present, the change
// in the catalog mean used to define observed galaxy density:
//
//   Phi(chi) = W_A W_B D((ell+1/2)/f_K, chi)/f_K^2 - (U_A+U_B) C_AB(ell),
//
// where D = dP/d(delta_b) and U describes the catalog-mean response.
// SSC is then sum_node dchi sigma_b^2 Phi_i Phi_j.
//
// Arrays:
//   distance[nnode]              f_K in c/H0
//   signal[nrow]                 dimensionless C_AB
//   pair_window[nrow,nnode]      W_A W_B in (c/H0)^-2
//   mean_window[nrow,nnode]      U_A+U_B in (c/H0)^-1, zero without a
//                                catalog-mean normalization
//   power_response[nrow,nnode]   D in (c/H0)^3
//   output Phi[nrow,nnode]       in (c/H0)^-1, without the dchi weight
//
// Validation: finite values, matching shapes, positive distances.
// ssc_shell_response_cov gives each OpenMP worker one row; no core table.
// ---------------------------------------------------------------------------
static cov_array covariance_ssc_shell_response(
    const py::object& raw_distance,       // [nnode], transverse distances
    const py::object& raw_signal,         // [nrow], complete projected spectra
    const py::object& raw_pair_window,    // [nrow,nnode], W_A*W_B
    const py::object& raw_mean_window,    // [nrow,nnode], U_A+U_B
    const py::object& raw_power_response  // [nrow,nnode], dP/d(delta_b)
  )
{
  const auto distance = original_array_cov<double>(raw_distance);
  const auto signal = original_array_cov<double>(raw_signal);
  const auto pair_window = original_array_cov<double>(raw_pair_window);
  const auto mean_window = original_array_cov<double>(raw_mean_window);
  const auto power_response = original_array_cov<double>(raw_power_response);
  storage_cov(distance, "distance");
  storage_cov(signal, "signal");
  storage_cov(pair_window, "pair_window");
  storage_cov(mean_window, "mean_window");
  storage_cov(power_response, "power_response");

  vector_cov(distance, "distance");
  vector_cov(signal, "signal");
  matrix_cov(pair_window, "pair_window");
  matrix_cov(mean_window, "mean_window");
  matrix_cov(power_response, "power_response");
  const int nrow = checked_count_cov(signal.size(), "signal");
  const int nnode = checked_count_cov(distance.size(), "distance");

  if (pair_window.shape(0) != nrow
      || mean_window.shape(0) != nrow
      || power_response.shape(0) != nrow
      || pair_window.shape(1) != nnode
      || mean_window.shape(1) != nnode
      || power_response.shape(1) != nnode) {
    critical("{}: response inputs must have shape [nrow,nnode]",
      "covariance_ssc_shell_response");
    exit(1);
  }
  for (py::ssize_t node=0; node<nnode; node++) {
    if (distance.data()[node] <= 0.0) {
      critical("{}: distance must be positive",
        "covariance_ssc_shell_response");
      exit(1);
    }
  }

  cov_array output({nrow, nnode});
  std::vector<const double*> pair_rows = input_rows_cov(pair_window);
  std::vector<const double*> mean_rows = input_rows_cov(mean_window);
  std::vector<const double*> power_rows = input_rows_cov(power_response);
  std::vector<double*> rows = output_rows_cov(output);
  ssc_shell_response_cov(nrow, nnode, distance.data(), signal.data(),
      pair_rows.data(), mean_rows.data(), power_rows.data(), rows.data());
  return output;
}

// ---------------------------------------------------------------------------
// Halo-model mass integrals of the cold-matter-plus-baryon (cb) field.
//
// Return both the one-profile moment and the five pair moments. Their
// NumPy arrays own the values after the C routine releases its workspace.
//
// The temporary pointers merely give C access to [role][a][pair] rows;
// no moment is copied and no covariance approximation is chosen here.
//
// A response slope can request I11 alone: its other moments are already
// available at the central k. Return None for the omitted pair array.
//
// The moments are the mass integrals
//
//   I_mu^beta = integral dlnM (dn/dlnM) b_beta (M/rho_cb)^mu
//               product_i u(k_i|M),
//
// with dn/dlnM the halo mass function, u(k|M) the normalized Fourier
// profile of a halo, b_0 = 1 and b_1 the linear halo bias. Array names
// write beta first (I11, I02, ...). I11 receives the completion that
// restores I11(k->0) = 1 for halos below the lowest mass edge.
//
// Arrays:
//   a[na]                      scale factors
//   k[na,nk]                   wavenumbers in (c/H0)^-1
//   lnm_edges[npanel+1]        ln(M/[Msun/h]) mass-panel edges
//   i11[na,nk]                 output, dimensionless
//   moments[5,na,nk*(nk+1)/2]  output roles I02(K,Q), I12(K,Q),
//                              I13(K,Q,Q), I13(K,K,Q), I04(K,K,Q,Q) in
//                              (c/H0)^3, ^3, ^6, ^6, ^9; k pairs in the
//                              order (0,0),(0,1),...,(1,1),... of k
//
// Validation: linear power and growth tables set; NFW (Navarro-Frenk-
// White) profiles; finite inputs; limits.a_min <= a < 1; k >= 0; edges
// increasing inside [ln halo_sigma_min, ln halo_m[max]]; a supported
// nquad.
//
// The default eleven four-decade panels from 10^-40 to 10^4 Msun/h switch
// on the C routine's Wynn extrapolation of I11: Wynn's epsilon algorithm
// estimates the limit of the partial integrals as the lowest mass goes
// to zero. Other layouts are finite sums.
//
// halo_moments_cov warms its lazy core tables serially at entry, then
// runs its OpenMP loops over (a,mass), (a,k) and (a,k-pair) work.
// ---------------------------------------------------------------------------
static py::tuple covariance_halo_moments(
    const py::object& raw_a,         // scale factors
    const py::object& raw_k,         // [na,nk], inverse c/H0
    const py::object& raw_lnm_edges, // logarithmic halo-mass panel boundaries
    const int nquad,           // Gauss-Legendre mass nodes per panel
    const bool pair_moments    // also compute the five pair-moment roles
  )
{
  const auto a = original_array_cov<double>(raw_a);
  const auto k = original_array_cov<double>(raw_k);
  const auto lnm_edges = original_array_cov<double>(raw_lnm_edges);
  storage_cov(a, "a");
  storage_cov(k, "k");
  storage_cov(lnm_edges, "lnm_edges");

  vector_cov(a, "a");
  matrix_cov(k, "k");
  vector_cov(lnm_edges, "lnm_edges");
  quadrature_cov(nquad);
  if (k.shape(0) != a.size()
      || lnm_edges.size() < 2) {
    critical("{}: k needs na rows and lnm_edges needs two edges",
      "covariance_halo_moments");
    exit(1);
  }

  // The mass integrals read the linear power and growth tables and the
  // NFW Fourier profile u(k|M).
  if (nullptr == cosmology.lnPL
      || nullptr == cosmology.G
      || like.halo_model[3] != HALO_PROFILE_NFW) {
    critical("{}: initialize cosmology and NFW halo profiles",
      "covariance_halo_moments");
    exit(1);
  }

  // Sample points: a inside the halo tables, and k >= 0, where k = 0 is
  // the large-scale limit u(0|M) = 1.
  for (py::ssize_t row=0; row<a.size(); row++) {
    if (a.data()[row] < limits.a_min
        || a.data()[row] >= 1.0) {
      critical("{}: a must lie in the initialized halo range",
        "covariance_halo_moments");
      exit(1);
    }
  }
  for (py::ssize_t index=0; index<k.size(); index++) {
    if (k.data()[index] < 0.0) {
      critical("{}: halo wavenumbers must be nonnegative",
        "covariance_halo_moments");
      exit(1);
    }
  }

  // Mass panels must lie inside the tabulated halo mass range.
  for (py::ssize_t edge=0; edge<lnm_edges.size(); edge++) {
    if (lnm_edges.data()[edge] < std::log(limits.halo_sigma_min)
        || lnm_edges.data()[edge] > std::log(limits.halo_m[RANGE_MAX])
        || (edge > 0
            && lnm_edges.data()[edge] <= lnm_edges.data()[edge-1])) {
      critical("{}: mass edges must increase inside halo limits",
        "covariance_halo_moments");
      exit(1);
    }
  }

  const int na = checked_count_cov(a.size(), "a");
  const int nk = checked_count_cov(k.shape(1), "k");
  const int npanel = checked_count_cov(lnm_edges.size()-1, "mass panels");
  // Packed pair moments index the k pairs with an int. nk = 65535 is the
  // largest count whose pair count nk*(nk+1)/2 still fits INT_MAX.
  if (pair_moments && nk > 65535) {
    critical("{}: packed mode count exceeds int range", "covariance");
    exit(1);
  }
  const int npair = pair_moments
      ? checked_count_cov(std::uint64_t(nk)*(std::uint64_t(nk)+1)/2,
                          "k pairs") : 0;
  cov_array i11({na, nk});
  std::vector<const double*> k_rows = input_rows_cov(k);
  std::vector<double*> i11_rows = output_rows_cov(i11);

  // py::make_tuple returns a Python tuple that references i11 and
  // moments (or None) without copying the arrays.
  if (!pair_moments) {
    halo_moments_cov(na, a.data(), nk, k_rows.data(), npanel,
        lnm_edges.data(), nquad, i11_rows.data(), nullptr);
    return py::make_tuple(i11, py::none());
  }

  cov_array moments({5, na, npair});
  std::vector<std::vector<double*>> moment_rows(5);
  std::vector<double**> roles(5);

  // Build the [role][a] row map that C expects: moment_rows[role][row]
  // points at moments[role,row,0], the first of its npair pair entries,
  // and roles[role] points at that role's list of rows.
  for (int role=0; role<5; role++) {
    moment_rows[role].resize(na);
    for (py::ssize_t row=0; row<na; row++) {
      moment_rows[role][row] = moments.mutable_data(role, row, 0);
    }
    roles[role] = moment_rows[role].data();
  }

  halo_moments_cov(na, a.data(), nk, k_rows.data(), npanel,
      lnm_edges.data(), nquad, i11_rows.data(), roles.data());
  return py::make_tuple(i11, moments);
}

// ---------------------------------------------------------------------------
// Matter power P(k,a) at one scale factor, read from the core tables.
//
// Read one vector or a matrix of physical wavenumbers at a shared a.
// Matrix rows are independent batches of table reads, distributed by C
// (power_rows_cov) over OpenMP workers after it touches the Pdelta
// run-mode latch serially.
//
// A vector uses the serial core readers p_lin_at_a or Pdelta_at_a.
//
// The output has the input's shape; the caller chooses the k grid and no
// core grid changes. k is in (c/H0)^-1 and P in (c/H0)^3. linear selects
// p_lin(k,a); else the run-mode Pdelta.
//
// Validation: finite k > 0, 1D or 2D and nonempty; limits.a_min <= a < 1;
// linear (and, if needed, nonlinear) tables set.
// ---------------------------------------------------------------------------
static cov_array covariance_power(
    const double a,      // scale factor inside the initialized range
    const py::object& raw_k,  // physical wavenumbers in inverse c/H0
    const bool linear   // linear total-matter P or the configured Pdelta
  )
{
  const auto k = original_array_cov<double>(raw_k);
  storage_cov(k, "k");

  if (1 == k.ndim()) {
    vector_cov(k, "k");
  } else {
    matrix_cov(k, "k");
  }
  if (!std::isfinite(a)
      || a < limits.a_min
      || a >= 1.0
      || nullptr == cosmology.lnPL
      || (!linear
          && nullptr == cosmology.lnP)) {
    critical("{}: initialize power tables and use a_min<=a<1",
      "covariance_power");
    exit(1);
  }

  // size() multiplies the array dimensions; do it once before the scan.
  const py::ssize_t count = k.size(); // number of wavenumbers to check
  const double* data = k.data(); // borrowed contiguous wavenumber storage

  for (py::ssize_t index=0; index<count; index++) {
    if (data[index] <= 0.0) {
      critical("{}: power wavenumbers must be positive", "covariance_power");
      exit(1);
    }
  }

  // request() describes k's buffer; its shape vector gives output the
  // same dimensions in a new C-order array.
  const int nvalue = 1 == k.ndim()
      ? checked_count_cov(k.size(), "k values") : 0;
  const int nrow = 2 == k.ndim()
      ? checked_count_cov(k.shape(0), "k rows") : 0;
  const int ncol = 2 == k.ndim()
      ? checked_count_cov(k.shape(1), "k columns") : 0;
  cov_array output(k.request().shape);
  if (2 == k.ndim()) {
    std::vector<const double*> k_rows = input_rows_cov(k);
    std::vector<double*> rows = output_rows_cov(output);
    power_rows_cov(a, nrow, ncol, k_rows.data(), linear,
                    rows.data());
  } else if (linear) {
    p_lin_at_a(a, k.data(), nvalue, output.mutable_data());
  } else {
    Pdelta_at_a(a, k.data(), nvalue, output.mutable_data());
  }
  return output;
}


// ---------------------------------------------------------------------------
// Linear power for base-10 log wavenumbers plus one scalar shift.
//
// Same lnPL table read as covariance_power with linear=true, minus the
// per-sample log10.
//
// The caller supplies the log wavenumbers once and moves the shell
// dependence into the scalar shift: the connected-covariance angle grid
// is shared by every radial shell up to -log10(f_K).
//
// The physical wavenumber of each sample is 10^(log10k+shift) in
// (c/H0)^-1. Not bitwise the physical-k reader: the shifted sum rounds
// differently in the last bits (spectra_cov.h). log10k is a 2D array;
// rows are distributed over OpenMP workers by C.
// ---------------------------------------------------------------------------
static cov_array covariance_power_logk(
    const double a,          // scale factor inside the initialized range
    const py::object& raw_log10k, // [nrow,ncol] base-10 logs before the shift
    const double shift       // common addend to every sample
  )
{
  const auto log10k = original_array_cov<double>(raw_log10k);
  storage_cov(log10k, "log10k");

  matrix_cov(log10k, "log10k");
  if (!std::isfinite(a)
      || a < limits.a_min
      || a >= 1.0
      || !std::isfinite(shift)
      || nullptr == cosmology.lnPL) {
    critical("{}: initialize power tables and use a_min<=a<1",
      "covariance_power_logk");
    exit(1);
  }
  // Two finite addends can still overflow: every shifted log
  // wavenumber log10k + shift must itself be finite.
  require_finite_shift_cov(
      log10k.data(), log10k.size(), shift, "covariance_power_logk");
  const int nrow = checked_count_cov(log10k.shape(0), "log10k rows");
  const int ncol = checked_count_cov(log10k.shape(1), "log10k columns");
  cov_array output(log10k.request().shape);
  std::vector<const double*> logk_rows = input_rows_cov(log10k);
  std::vector<double*> rows = output_rows_cov(output);
  linear_power_logk_rows_cov(a, nrow, ncol,
      logk_rows.data(), shift, rows.data());
  return output;
}


// ---------------------------------------------------------------------------
// Planar angular averages of tree-level P, B and T for the covariance.
//
// P, B and T are the power spectrum, bispectrum and trispectrum at tree
// level, the lowest order of perturbation theory. The average over the
// angle theta between k and q uses the measure dtheta/pi.
//
// The angular rule and its power samples are supplied together. The
// arrays must describe the same K,Q pairs and the same angular nodes;
// otherwise the cancellations between perturbation diagrams are lost.
//
// Arrays:
//   k[2,npair]        K, Q in (c/H0)^-1
//   pk[2,npair]       linear P(K), P(Q) in (c/H0)^3
//   corner[nangle]    1+cos(theta), computed as 2 sin^2((pi-theta)/2)
//                     near pi
//   weight[nangle]    angular weights of the dtheta/pi average
//   ps[npair,nangle]  linear P(|k+q|)
//   output[3,npair]   <P>, <B_tree>, <T_tree> in (c/H0)^3, ^6, ^9
//
// Validation: finite values and matching shapes; K,Q > 0;
// 0 < corner <= 2; positive weights summing to one within 1e-10.
// Each OpenMP iteration handles up to four (K,Q) pairs in one SIMD group.
// tree_averages_cov reads no core table.
// ---------------------------------------------------------------------------
static cov_array covariance_tree_averages(
    const py::object& raw_k,      // [2,npair], positive K and Q
    const py::object& raw_pk,     // [2,npair], matching linear power
    const py::object& raw_corner, // [nangle], stable 1+cos(theta)
    const py::object& raw_weight, // [nangle], normalized dtheta/pi weights
    const py::object& raw_ps      // [npair,nangle], P(|K+Q|)
  )
{
  const auto k = original_array_cov<double>(raw_k);
  const auto pk = original_array_cov<double>(raw_pk);
  const auto corner = original_array_cov<double>(raw_corner);
  const auto weight = original_array_cov<double>(raw_weight);
  const auto ps = original_array_cov<double>(raw_ps);
  storage_cov(k, "k");
  storage_cov(pk, "pk");
  storage_cov(corner, "corner");
  storage_cov(weight, "weight");
  storage_cov(ps, "ps");

  matrix_cov(k, "k");
  matrix_cov(pk, "pk");
  matrix_cov(ps, "ps");
  vector_cov(corner, "corner");
  vector_cov(weight, "weight");
  if (2 != k.shape(0)
      || 2 != pk.shape(0)
      || pk.shape(1) != k.shape(1)
      || ps.shape(0) != k.shape(1)
      || ps.shape(1) != corner.size()
      || corner.size() != weight.size()) {
    critical("{}: tree input pair and angle dimensions disagree",
      "covariance_tree_averages");
    exit(1);
  }

  // The stable kernel formulas divide by K and Q. The angular nodes must
  // exclude theta=pi (corner=0), where |k+q| can vanish, and their weights
  // must form a normalized average.
  for (py::ssize_t point=0; point<k.size(); point++) {
    if (k.data()[point] <= 0.0) {
      critical("{}: tree wavenumbers must be positive",
        "covariance_tree_averages");
      exit(1);
    }
  }
  double normalization = 0.0;
  for (py::ssize_t node=0; node<corner.size(); node++) {
    if (corner.data()[node] <= 0.0
        || corner.data()[node] > 2.0
        || weight.data()[node] <= 0.0) {
      critical("{}: need 0<corner<=2 and positive weights",
        "covariance_tree_averages");
      exit(1);
    }
    normalization += weight.data()[node];
  }

  // A normalized average: the weights sum to one within 1e-10.
  if (std::fabs(normalization-1.0) > 1.e-10) {
    critical("{}: angular weights must sum to one",
      "covariance_tree_averages");
    exit(1);
  }

  const int npair = checked_count_cov(k.shape(1), "k pairs");
  const int nangle = checked_count_cov(corner.size(), "angles");
  cov_array output({(py::ssize_t) 3, k.shape(1)});
  std::vector<const double*> k_rows = input_rows_cov(k);
  std::vector<const double*> pk_rows = input_rows_cov(pk);
  std::vector<const double*> ps_rows = input_rows_cov(ps);
  std::vector<double*> rows = output_rows_cov(output);
  tree_averages_cov(npair, nangle, k_rows.data(),
      pk_rows.data(), corner.data(), weight.data(), ps_rows.data(),
      rows.data());
  return output;
}


// ---------------------------------------------------------------------------
// Tree-level averages fed by the log-domain power reader, pair by pair.
//
// In absolute-log mode this gives the same physics and arithmetic as
// covariance_power_logk followed by covariance_tree_averages. Relative
// mode uses one log-momentum and F2 row per separation on a uniform ln k
// grid; it changes floating-point grouping but no quadrature or model.
//
// The npair x nangle power table never exists in full: one fused OpenMP
// team holds four angle rows per worker. Relative mode aliases pointers
// to nk run-constant rows rather than copying nk(nk+1)/2 rows.
//
// Absolute log10s has [npair,nangle] entries and shift=-log10(f_K).
// Relative log10s has [nk,nangle] entries for separations d=j-i;
// log10(K) supplies the shell's scale. Validation covers the
// shapes, the a and shift ranges, K,Q > 0 and the normalized angle rule,
// as in the two separate entry points.
// ---------------------------------------------------------------------------
// Geometry owners remain alive across the native call. The same canonical
// ratios and coefficients are shared by every pair of a separation.
static void ratio_geometry_cov(
    const py::object& raw_ratio_geometry, int nk, int nangle, const double* modes,
    const char* caller, cov_array& ratios, cov_array& coeff_a, cov_array& coeff_sum)
{
  if (!py::isinstance < py::tuple > (raw_ratio_geometry)) {
    critical("{}: ratio_geometry must be a tuple (ratio, A, A+B)", caller);
    exit(1);
  }
  const auto geometry = py::reinterpret_borrow < py::tuple > (raw_ratio_geometry);
  if (3 != geometry.size()) {
    critical("{}: ratio_geometry must contain three arrays", caller);
    exit(1);
  }
  ratios = original_array_cov < double > (geometry[0]);
  coeff_a = original_array_cov < double > (geometry[1]);
  coeff_sum = original_array_cov < double > (geometry[2]);
  storage_cov(ratios, "ratio");
  storage_cov(coeff_a, "A");
  storage_cov(coeff_sum, "A+B");
  vector_cov(ratios, "ratio");
  matrix_cov(coeff_a, "A");
  matrix_cov(coeff_sum, "A+B");
  if (nk != ratios.size() || nk != coeff_a.shape(0) || nk != coeff_sum.shape(0)
      || nangle != coeff_a.shape(1) || nangle != coeff_sum.shape(1)) {
    critical("{}: ratio_geometry has incorrect mode or angle dimensions", caller);
    exit(1);
  }
  validate_ratio_modes_cov(modes, nk, ratios.data(), caller);
}

template<bool relative>
static cov_array covariance_tree_averages_logk(
    const py::object& raw_k,      // [2,npair], positive K and Q
    const py::object& raw_pk,     // [2,npair], matching linear power
    const py::object& raw_corner, // [nangle], stable 1+cos(theta)
    const py::object& raw_weight, // [nangle], normalized dtheta/pi weights
    const double a,          // scale factor inside the initialized range
    const py::object& raw_log10s, // [npair,nangle] absolute log10|K+Q|
                                  // or [nk,nangle] relative log10(|K+Q|/K)
    const double shift,      // common log10 wavenumber offset
    const py::object& raw_ratio_geometry // optional (ratio, A, A+B) for relative logs
  )
{
  const char* caller = relative ? "covariance_tree_averages_ratio"
                                : "covariance_tree_averages_logk";
  const auto k = original_array_cov<double>(raw_k);
  const auto pk = original_array_cov<double>(raw_pk);
  const auto corner = original_array_cov<double>(raw_corner);
  const auto weight = original_array_cov<double>(raw_weight);
  const auto log10s = original_array_cov<double>(raw_log10s);
  storage_cov(k, "k");
  storage_cov(pk, "pk");
  storage_cov(corner, "corner");
  storage_cov(weight, "weight");
  storage_cov(log10s, "log10s");

  matrix_cov(k, "k");
  matrix_cov(pk, "pk");
  // Keep matrix_cov's rank error, but fuse raw and shifted finiteness
  // into one scan of the large table rather than scanning it twice.
  if (2 != log10s.ndim() || log10s.shape(0) < 1 || log10s.shape(1) < 1) {
    critical("matrix_cov: log10s must be a nonempty 2D array");
    exit(1);
  }
  vector_cov(corner, "corner");
  vector_cov(weight, "weight");
  if (2 != k.shape(0)
      || 2 != pk.shape(0)
      || pk.shape(1) != k.shape(1)
      || (!relative && log10s.shape(0) != k.shape(1))
      || log10s.shape(1) != corner.size()
      || corner.size() != weight.size()) {
    critical("{}: tree input pair and angle dimensions disagree",
      caller);
    exit(1);
  }

  // Power-reader inputs, checked as in covariance_power_logk.
  if constexpr (relative) {
    const int nk = checked_count_cov(log10s.shape(0), "ratio rows");
    if (std::uint64_t(nk)*(std::uint64_t(nk)+1)/2 != std::uint64_t(k.shape(1))) {
      critical("{}: ratio rows must cover a complete upper triangle", caller);
      exit(1);
    }
  }
  if (!std::isfinite(a)
      || a < limits.a_min
      || a >= 1.0
      || !std::isfinite(shift)
      || nullptr == cosmology.lnPL) {
    critical("{}: initialize power tables and use a_min<=a<1",
      caller);
    exit(1);
  }

  // Tree inputs, checked as in covariance_tree_averages: the kernels
  // divide by K and Q, the angular nodes exclude theta=pi (corner=0) and
  // the weights form a normalized average.
  for (py::ssize_t point=0; point<k.size(); point++) {
    if (k.data()[point] <= 0.0) {
      critical("{}: tree wavenumbers must be positive",
        caller);
      exit(1);
    }
  }

  double normalization = 0.0;
  for (py::ssize_t node=0; node<corner.size(); node++) {
    if (corner.data()[node] <= 0.0
        || corner.data()[node] > 2.0
        || weight.data()[node] <= 0.0) {
      critical("{}: need 0<corner<=2 and positive weights",
        caller);
      exit(1);
    }
    normalization += weight.data()[node];
  }
  if (std::fabs(normalization-1.0) > 1.e-10) {
    critical("{}: angular weights must sum to one",
      caller);
    exit(1);
  }

  // Each angular row is checked in the logarithmic power reader before
  // it forms a cell index. Do not scan all angles in a separate pass.
  const int npair = checked_count_cov(k.shape(1), "k pairs");
  const int nangle = checked_count_cov(corner.size(), "angles");
  cov_array output({(py::ssize_t) 3, k.shape(1)});
  std::vector<const double*> k_rows = input_rows_cov(k);
  std::vector<const double*> pk_rows = input_rows_cov(pk);
  std::vector<double*> rows = output_rows_cov(output);
  std::vector<const double*> logs_rows;
  std::vector<double> pair_log10k;
  struct tree_ratio_rows_cov ratio_rows{};
  if constexpr (relative) {
    const int nk = static_cast<int>(log10s.shape(0));
    // Upper-triangle row zero lists the distinct Q modes exactly.
    const double* modes = k_rows[1];
    const auto mode_log10k = ratio_mode_logs_cov(modes, nk, caller);

    // Check the physical pair order before grouping by separation. The
    // supplied pk pairs stay untouched, including pair-specific values.
    int pair = 0;
    for (int first=0; first<nk; first++) {
      for (int second = first; second < nk; second++, pair++) {
        if (k_rows[0][pair] != modes[first] || k_rows[1][pair] != modes[second]) {
          critical("{}: K,Q must follow the complete upper-triangle order",caller);
          exit(1);
        }
      }
    }

    if (!raw_ratio_geometry.is_none()) {
      cov_array ratios, coeff_a, coeff_sum;
      ratio_geometry_cov(raw_ratio_geometry, nk, nangle, modes, caller,
          ratios, coeff_a, coeff_sum);
      // Each row belongs to a separation, not a pair. Avoid building
      // any npair-element pointer or log/ratio expansion on this path.
      const auto log_rows = input_rows_cov(log10s);
      const auto a_rows = input_rows_cov(coeff_a);
      const auto sum_rows = input_rows_cov(coeff_sum);
      tree_averages_ratio_grouped_cov(nk, nangle, k_rows.data(), pk_rows.data(),
          corner.data(), weight.data(), a, mode_log10k.data(), log_rows.data(),
          shift, ratios.data(), a_rows.data(), sum_rows.data(), rows.data());
      return output;
    }

    // A relative caller without pretabulated F2 geometry keeps the
    // historical general kernel and its pair views.
    logs_rows.reserve(npair);
    pair_log10k.reserve(npair);
    for (int first=0; first<nk; first++) {
      for (int second = first; second < nk; second++) {
        logs_rows.push_back(log10s.data(second-first, 0));
        pair_log10k.push_back(mode_log10k[first]);
      }
    }
    ratio_rows.log10k = pair_log10k.data();
  } else {
    logs_rows = input_rows_cov(log10s);
  }
  tree_averages_scaled_logk_cov(npair, nangle, k_rows.data(),
      pk_rows.data(), corner.data(), weight.data(), a, logs_rows.data(),
      shift, relative ? &ratio_rows : nullptr, rows.data());
  return output;
}

// Evaluate several shells on the shared ratio geometry. Unlike the
// single-shell input, k and pk hold one value per mode, not duplicated
// entries for every K,Q pair. The output retains the triangular order.
static cov_array covariance_tree_averages_ratio_batch(
    const py::object& raw_a,  // [na], scale factors
    const py::object& raw_k,  // [na,nk], physical wavenumbers
    const py::object& raw_pk,  // [na,nk], matching linear power
    const py::object& raw_corner, // [nangle], stable 1+cos(theta)
    const py::object& raw_weight,  // [nangle], normalized weights
    const py::object& raw_log10s,  // [nk,nangle], relative log momenta
    const double shift,  // common log10 wavenumber offset
    const py::object& raw_ratio_geometry  // (ratio, A, A+B)
  )
{
  constexpr const char* caller = "covariance_tree_averages_ratio_batch";
  const auto a = original_array_cov<double>(raw_a);
  const auto k = original_array_cov<double>(raw_k);
  const auto pk = original_array_cov<double>(raw_pk);
  const auto corner = original_array_cov<double>(raw_corner);
  const auto weight = original_array_cov<double>(raw_weight);
  const auto log10s = original_array_cov<double>(raw_log10s);
  storage_cov(a, "a");
  storage_cov(k, "k");
  storage_cov(pk, "pk");
  storage_cov(corner, "corner");
  storage_cov(weight, "weight");
  storage_cov(log10s, "log10s");

  vector_cov(a, "a");
  matrix_cov(k, "k");
  matrix_cov(pk, "pk");
  vector_cov(corner, "corner");
  vector_cov(weight, "weight");
  // The C kernel checks all logarithmic momentum entries once, so
  // only the rank and dimensions of that array need checking here.
  if (k.shape(0) != a.size() || pk.shape(0) != k.shape(0)
      || pk.shape(1) != k.shape(1) || 2 != log10s.ndim()
      || log10s.shape(0) != k.shape(1)
      || log10s.shape(1) != corner.size()
      || corner.size() != weight.size()) {
    critical("{}: inconsistent shell, mode or angle dimensions", caller);
    exit(1);
  }
  if (!std::isfinite(shift) || nullptr == cosmology.lnPL) {
    critical("{}: initialize linear power and supply a finite shift", caller);
    exit(1);
  }
  const int na = checked_count_cov(a.size(), "shells");
  const int nk = checked_count_cov(k.shape(1), "modes");
  const int nangle = checked_count_cov(corner.size(), "angles");
  const int npair = checked_count_cov(
      std::uint64_t(nk)*(std::uint64_t(nk)+1)/2, "k pairs");
  if (std::uint64_t(na) > std::uint64_t(
      std::numeric_limits < py::ssize_t>::max())/(3*sizeof(double)*std::uint64_t(npair))) {
    critical("{}: output size overflows", caller);
    exit(1);
  }

  // Validate every shell's physical k grid and hoist its log10(k).
  // The relative geometry is parsed and its angular matrices scanned
  // once, then the ratios alone are checked against the other grids.
  std::vector < std::vector < double>> mode_logs(na);
  std::vector < const double*> mode_rows(na);
  cov_array ratios, coeff_a, coeff_sum;
  for (int shell = 0; shell < na; shell++) {
    const double scale = a.data()[shell];
    const double* modes = k.data(shell, 0);
    if (scale < limits.a_min || scale >= 1.0) {
      critical("{}: use a_min<=a<1 for every shell", caller);
      exit(1);
    }
    for (int mode=0; mode<nk; mode++) {
      if (!(modes[mode] > 0.0)) {
        critical("{}: physical wavenumbers must be positive", caller);
        exit(1);
      }
    }
    mode_logs[shell] = ratio_mode_logs_cov(modes, nk, caller);
    mode_rows[shell] = mode_logs[shell].data();
    if (0 == shell) {
      ratio_geometry_cov(raw_ratio_geometry, nk, nangle, modes, caller,
                         ratios, coeff_a, coeff_sum);
    } else {
      validate_ratio_modes_cov(modes, nk, ratios.data(), caller);
    }
  }

  const auto pk_rows = input_rows_cov(pk);
  const auto logs_rows = input_rows_cov(log10s);
  const auto a_rows = input_rows_cov(coeff_a);
  const auto sum_rows = input_rows_cov(coeff_sum);
  cov_array output({a.size(), (py::ssize_t)3, (py::ssize_t)npair});
  std::vector < double*> average_rows((std::size_t)3*na);
  for (int shell = 0; shell < na; shell++) {
    for (int role = 0; role < 3; role++) {
      average_rows[(std::size_t)3*shell+role] = output.mutable_data(shell, role, 0);
    }
  }
  tree_averages_ratio_batch_cov(na, nk, nangle, a.data(),
      mode_rows.data(), pk_rows.data(), corner.data(), weight.data(),
      logs_rows.data(), shift, ratios.data(), a_rows.data(), sum_rows.data(),
      average_rows.data());
  return output;
}


// Keep the existing absolute-log binding's call signature and arithmetic.
static cov_array covariance_tree_averages_absolute_logk(
    const py::object& k,      // [2,npair] positive K and Q
    const py::object& pk,     // [2,npair] matching linear power
    const py::object& corner, // [nangle] stable 1+cos(theta)
    const py::object& weight, // [nangle] normalized dtheta/pi
    const double a,           // shell scale factor
    const py::object& log10s, // [npair,nangle] absolute log10|K+Q|
    const double shift        // shared shell log10 wavenumber shift
  )
{
  return covariance_tree_averages_logk<false>(k, pk, corner, weight, a,
                                              log10s, shift, py::none());
}

// ---------------------------------------------------------------------------
// Angle-averaged halo-model trispectrum T(K,Q) of the connected covariance.
//
// The trispectrum is the connected four-point function of the density in
// Fourier space. Its four density legs can sit in one to four halos: the
// terms 1h, 2h, 3h and 4h count those halos, and 2h(1+3), 2h(2+2) split
// the two-halo term by how the legs divide between the halos.
//
// Keep the five halo contributions separate in the returned array so
// callers can examine their scale dependence before projecting their sum.
// All supplied moments and powers must refer to the same density field.
//
// Arrays (one column per (K,Q,a) point):
//   pk[2,npoint]       linear P(K), P(Q)
//   i11[2,npoint]      I11(K), I11(Q)
//   moments[5,npoint]  nongaussian_cov.h order I02, I12, I13(K,Q,Q),
//                      I13(K,K,Q), I04 (I02 unused)
//   tree[3,npoint]     <P>, <B>, <T> from covariance_tree_averages
//   output[5,npoint]   1h, 2h(1+3), 2h(2+2), 3h, 4h, each in (c/H0)^9
//
// Validation: finite values and the 2,2,5,3 row counts with a common
// point count; signs are kept. halo_trispectrum_cov splits points over
// the OpenMP team; no core table.
// ---------------------------------------------------------------------------
static cov_array covariance_halo_trispectrum(
    const py::object& raw_pk,      // [2,npoint], linear power at K,Q
    const py::object& raw_i11,     // [2,npoint], one-profile moments
    const py::object& raw_moments, // [5,npoint], nongaussian_cov.h order
    const py::object& raw_tree     // [3,npoint], angular P/B/T averages
  )
{
  const auto pk = original_array_cov<double>(raw_pk);
  const auto i11 = original_array_cov<double>(raw_i11);
  const auto moments = original_array_cov<double>(raw_moments);
  const auto tree = original_array_cov<double>(raw_tree);
  storage_cov(pk, "pk");
  storage_cov(i11, "i11");
  storage_cov(moments, "moments");
  storage_cov(tree, "tree");

  matrix_cov(pk, "pk");
  matrix_cov(i11, "i11");
  matrix_cov(moments, "moments");
  matrix_cov(tree, "tree");
  const py::ssize_t npoint = pk.shape(1);
  if (2 != pk.shape(0)
      || 2 != i11.shape(0)
      || 5 != moments.shape(0)
      || 3 != tree.shape(0)
      || i11.shape(1) != npoint
      || moments.shape(1) != npoint
      || tree.shape(1) != npoint) {
    critical("{}: trispectrum inputs need 2,2,5,3 matching rows",
      "covariance_halo_trispectrum");
    exit(1);
  }

  const int count = checked_count_cov(npoint, "points");
  cov_array output({(py::ssize_t) 5, npoint});
  std::vector<const double*> pk_rows = input_rows_cov(pk);
  std::vector<const double*> i11_rows = input_rows_cov(i11);
  std::vector<const double*> moment_rows = input_rows_cov(moments);
  std::vector<const double*> tree_rows = input_rows_cov(tree);
  std::vector<double*> rows = output_rows_cov(output);
  halo_trispectrum_cov(count, pk_rows.data(), i11_rows.data(),
      moment_rows.data(), tree_rows.data(), rows.data());
  return output;
}

// ---------------------------------------------------------------------------
// Halo power and its response to a background density mode delta_b.
//
// The two coefficients and the differentiated spectrum are explicit:
// the Python workflow selects a response prescription, not the binding.
// Row 0 returns halo power; row 1 returns its dimensional response or
// the fractional response transferred to the supplied target power:
//
//   P_halo = I11^2 P_lin + I02,
//   D_halo = (growth - dilation * slope) I11^2 P_lin + I12,
//   D      = (D_halo/P_halo) P_target if fractional, else D_halo.
//
// Input rows [6,npoint]: P_lin, P_target, I11, I02(k,k), I12(k,k) and the
// slope dlnP_X/dlnk, at independent (k,a) points; powers and moments in
// (c/H0)^3, I11 and slope dimensionless. Output [2,npoint] in (c/H0)^3.
//
// Validation: finite inputs and coefficients, six rows, P_halo > 0.
// halo_response_cov splits points over the OpenMP team; no core table.
// ---------------------------------------------------------------------------
static cov_array covariance_halo_response(
    const py::object& raw_inputs, // [6,npoint], halo inputs
    const double growth_coefficient,   // constant growth contribution
    const double dilation_coefficient, // coefficient of logarithmic slope
    const bool fractional              // transfer D_halo/P_halo to P_target
  )
{
  const auto inputs = original_array_cov<double>(raw_inputs);
  storage_cov(inputs, "inputs");

  matrix_cov(inputs, "inputs");
  if (6 != inputs.shape(0)
      || !std::isfinite(growth_coefficient)
      || !std::isfinite(dilation_coefficient)) {
    critical("{}: need six response rows and finite coefficients",
      "covariance_halo_response");
    exit(1);
  }

  // The fractional response divides by P_halo, and C stops the process
  // when P_halo <= 0. Repeat its check at every point here, so the abort
  // message names this binding before any output is allocated.
  for (py::ssize_t point=0; point<inputs.shape(1); point++) {
    const double i11 = *inputs.data(2, point);
    const double phalo = i11*i11*(*inputs.data(0, point))
                         +*inputs.data(3, point);
    if (!std::isfinite(phalo)
        || phalo <= 0.0) {
      critical("{}: supplied moments must give positive halo P",
        "covariance_halo_response");
      exit(1);
    }
  }

  const int npoint = checked_count_cov(inputs.shape(1), "points");
  cov_array output({(py::ssize_t) 2, inputs.shape(1)});
  std::vector<const double*> input_rows = input_rows_cov(inputs);
  std::vector<double*> rows = output_rows_cov(output);
  halo_response_cov(npoint, growth_coefficient,
      dilation_coefficient, fractional, input_rows.data(), rows.data());
  return output;
}


void bind_production_nongaussian_cov(py::module_& module)
{
  module.def("covariance_ssc_mask_variance", &covariance_ssc_mask_variance,
      "Long-mode Limber background strength [nnode], in c/H0 length units.",
      py::arg("mask_cl").noconvert(), py::arg("area_sr"),
      py::arg("distance").noconvert(), py::arg("power").noconvert());

  module.def("covariance_ssc_shell_response", &covariance_ssc_shell_response,
      "Observable response [nrow,nnode], including projected mean subtraction.",
      py::arg("distance").noconvert(), py::arg("signal").noconvert(),
      py::arg("pair_window").noconvert(), py::arg("mean_window").noconvert(),
      py::arg("power_response").noconvert());

  module.def("covariance_halo_moments", &covariance_halo_moments,
      "Return I11 [na,nk] and moments [5,na,nk*(nk+1)/2]. "
      "pair_moments=False omits pair sums and returns (I11, None). "
      "Both use the cb halo convention.",
      py::arg("a").noconvert(), py::arg("k").noconvert(),
      py::arg("lnm_edges").noconvert(), py::arg("nquad"),
      py::arg("pair_moments") = true);

  module.def("covariance_power", &covariance_power,
      "Read power for a k vector or matrix at one a; retain its shape. "
      "Matrix rows use OpenMP. Input/output use the core c/H0 units.",
      py::arg("a"), py::arg("k").noconvert(), py::arg("linear") = true);

  module.def("covariance_power_logk", &covariance_power_logk,
      "Linear power for [nrow,ncol] base-10 log wavenumbers plus one "
      "scalar shift: k = 10^(log10k+shift) in (c/H0)^-1. Rows use OpenMP. "
      "Not bitwise covariance_power at the same k (last bits).",
      py::arg("a"), py::arg("log10k").noconvert(), py::arg("shift"));

  module.def("covariance_tree_averages", &covariance_tree_averages,
      "Planar P/B/T averages [3,npair] from supplied linear-power inputs.",
      py::arg("k").noconvert(), py::arg("pk").noconvert(),
      py::arg("corner").noconvert(), py::arg("weight").noconvert(),
      py::arg("ps").noconvert());

  module.def("covariance_tree_averages_logk", &covariance_tree_averages_absolute_logk,
      "Planar P/B/T averages [3,npair] with P(|K+Q|) evaluated by "
      "pair from [npair,nangle] base-10 logs plus a scalar shift; "
      "bit-for-bit covariance_power_logk + covariance_tree_averages.",
      py::arg("k").noconvert(), py::arg("pk").noconvert(),
      py::arg("corner").noconvert(), py::arg("weight").noconvert(),
      py::arg("a"), py::arg("log10s").noconvert(), py::arg("shift"));

  module.def("covariance_tree_averages_ratio",
      &covariance_tree_averages_logk<true>,
      "Upper triangle of a uniform log grid. Row j-i holds "
      "log10(|K+Q|/K) at every angle. K and Q are in native units. "
      "Optional ratio_geometry=(ratio, A, A+B) holds the run-constant F2 kernels.",
      py::arg("k").noconvert(), py::arg("pk").noconvert(),
      py::arg("corner").noconvert(), py::arg("weight").noconvert(),
      py::arg("a"), py::arg("log10s").noconvert(), py::arg("shift"),
      py::arg("ratio_geometry") = py::none());

  module.def("covariance_tree_averages_ratio_batch",
      &covariance_tree_averages_ratio_batch,
      "Shared relative grid, compact shell modes and powers [na,nk]. "
      "Return [na,3,npair] tree averages in the original upper-triangle order.",
      py::arg("a").noconvert(), py::arg("k").noconvert(),
      py::arg("pk").noconvert(), py::arg("corner").noconvert(),
      py::arg("weight").noconvert(), py::arg("log10s").noconvert(),
      py::arg("shift"), py::arg("ratio_geometry"));

  module.def("covariance_halo_trispectrum", &covariance_halo_trispectrum,
      "Return five halo terms [5,npoint]: 1h,2h(13),2h(22),3h,4h.",
      py::arg("pk").noconvert(), py::arg("i11").noconvert(),
      py::arg("moments").noconvert(), py::arg("tree").noconvert());

  module.def("covariance_halo_response", &covariance_halo_response,
      "Return halo power and dimensional response [2,npoint].",
      py::arg("inputs").noconvert(), py::arg("growth_coefficient"),
      py::arg("dilation_coefficient"), py::arg("fractional") = true);
}

// The bindings below check original array objects before borrowing
// their C-contiguous float64 or int32 storage; C reads it in place.
//
// Each returned matrix is a NumPy array allocated here and owned by Python.

// ---------------------------------------------------------------------------
// Add catalog windows to an already angularly projected matter trispectrum.
//
// Observable r measures a pair of fields A,B. At radial shell alpha it
// carries the product W_r = W_A W_B. The connected covariance is therefore
//
//   C[(r,i),(s,j)] = sum_alpha W_r(alpha) W_s(alpha)
//                   T[t(r,i),t(s,j),alpha] measure(alpha).
//
// The combined index t(r,i) = p_r*nbin+i places bin inside probe.
// T already contains both angular/band transforms; measure contains
// dchi/(survey_area*f_K^6). A different catalog pair changes W, while
// every pair with the same two probes and angular bins shares T.
//
// The shared connected_matrix_cov C routine owns grouping, parallel work
// and SIMD radial sums. This boundary only checks the arrays and borrows
// their rows. NumPy owns the result; neither interface changes the input.
//
// ARRAYS CROSSING THE BOUNDARY
//   probes[nobs]                    int32 probe of each observable, 0..3
//   pair_window[nobs,nnode]         W_A W_B, in (c/H0)^-2
//   projected[4*nbin,4*nbin,nnode]  T after both angular/band transforms,
//                                   in (c/H0)^9; C reads only entries whose
//                                   combined row index t <= column index
//   measure[nnode]                  dchi/(area*f_K^6), in (c/H0)^-5
//   output[nobs*nbin,nobs*nbin]     dimensionless, bin inside observable;
//                                   each computed entry is mirrored
//
// Validation: ranks and shapes (projected square with a multiple of four
// rows), probe IDs in 0..3 and finite values. C runs one OpenMP team over
// (probe,bin) blocks with private scratch and reads no core table; the
// conversion calls no BLAS routine.
// ---------------------------------------------------------------------------
static cov_array connected_matrix_cpp(
    const py::object& raw_probes,       // [observable], probe IDs 0..3
    const py::object& raw_pair_window, // [observable,node], W_A W_B
    const py::object& raw_projected,   // [4*bin,4*bin,node], transformed T
    const py::object& raw_measure      // [node], dchi/(area*f_K^6)
  )
{
  const auto probes = original_array_cov<int>(raw_probes);
  const auto pair_window = original_array_cov<double>(raw_pair_window);
  const auto projected = original_array_cov<double>(raw_projected);
  const auto measure = original_array_cov<double>(raw_measure);
  // --- 1. CHECK SHAPES AND VALUES BEFORE ALLOCATION OR PARALLEL WORK ---

  storage_cov(probes, "probes");
  storage_cov(pair_window, "pair_window");
  storage_cov(projected, "projected");
  storage_cov(measure, "measure");

  if (1 != probes.ndim()
      || probes.size() < 1
      || 1 != measure.ndim()
      || measure.size() < 1
      || 2 != pair_window.ndim()
      || pair_window.shape(0) != probes.size()
      || pair_window.shape(1) != measure.size()
      || 3 != projected.ndim()
      || projected.shape(0) < 4
      || 0 != projected.shape(0)%4
      || projected.shape(1) != projected.shape(0)
      || projected.shape(2) != measure.size()) {
    critical("{}: need probes[observable], "
      "pair_window[observable,node], projected[4*bin,4*bin,node] "
      "and measure[node]", "connected_matrix_cpp");
    exit(1);
  }

  // C selects the rows of projected by probe, so an ID outside 0..3
  // would read outside the supplied array.
  for (py::ssize_t row=0; row<probes.size(); row++) {
    if (probes.data()[row] < XI_PLUS_COV
        || probes.data()[row] > W_THETA_COV) {
      critical("{}: connected probe IDs must lie in 0..3",
        "connected_matrix_cpp");
      exit(1);
    }
  }

  // Signs are kept; only NaN and infinity are rejected. The outer loop
  // is a C++ range-for over the three array addresses.
  for (const auto* array : {&pair_window, &projected, &measure}) {
    for (py::ssize_t index=0; index<array->size(); index++) {
      if (!std::isfinite(array->data()[index])) {
        critical("{}: connected projection inputs must be finite",
          "connected_matrix_cpp");
        exit(1);
      }
    }
  }

  // Counts for the C routine. checked_count_cov
  // (covariances/dimensions_cov.hpp) stops the process when a count, or
  // a product formed in 64 bits, exceeds int:
  //   nobs       - measured field-pair count
  //   nnode      - common radial sample count
  //   ntransform - four probes times the bin count
  //   ndata      - complete covariance dimension, nobs*nbin
  //   nmatter    - radial T rows, one per (t,u) pair: ntransform squared
  const int nobs = checked_count_cov(probes.size(), "probes");
  const int nnode = checked_count_cov(measure.size(), "measure");
  const int ntransform = checked_count_cov(projected.shape(0), "projected");
  const int nbin = ntransform/4;            // bins within each observable
  const int ndata = checked_count_cov(std::uint64_t(nobs)*nbin, "ndata");
  const int nmatter =
      checked_count_cov(std::uint64_t(ntransform)*ntransform, "projected rows");

  // Borrow radial rows in their original order. Grouping catalogs and
  // assigning blocks to workers belong to C, shared with the notebook API.
  // Row t*ntransform+u of matter is the radial T row of the combined
  // indices (t,u), which is how C addresses projected.
  //
  // data(row, 0) and mutable_data(row, 0) return the address of element
  // [row,0] after pybind11 checks the indices against the shape.
  std::vector<const double*> windows(nobs);
  std::vector<const double*> matter(nmatter);
  cov_array output({ndata, ndata});
  std::vector<double*> result(ndata);
  for (int row=0; row<nobs; row++) {
    windows[row] = pair_window.data(row, 0);
  }
  for (int row=0; row<nmatter; row++) {
    // C reads each projected radial row; size_t keeps the flattened
    // row offset in the same unsigned address domain as the allocation.
    matter[row] = projected.data()+(size_t) row*nnode;
  }
  for (int row=0; row<ndata; row++) {
    result[row] = output.mutable_data(row, 0);
  }
  connected_matrix_cov(nobs, nbin, nnode, probes.data(), windows.data(),
      matter.data(), measure.data(), result.data());
  return output;
}


void bind_production_nongaussian_matrices_cov(py::module_& module)
{
  // The docstring is a raw string literal, R"doc( ... )doc": the text
  // between the delimiters is kept verbatim, line breaks and quotes included.
  module.def("covariance_project_connected", &connected_matrix_cpp,
      R"doc(Project a connected matter table through every catalog pair.

probes[observable] is contiguous int32: 0 xi+, 1 xi-, 2 gamma_t, 3 w.
pair_window[observable,node] contains W_A*W_B in (c/H0)^-2.
projected[4*nbin,4*nbin,node] contains the already angularly/band-projected
matter trispectrum in (c/H0)^9, with bin inside probe on both axes.
Only its probe/bin upper triangle is consumed and mirrored in the result.
measure[node] supplies dchi/(area*f_K^6), in (c/H0)^-5. These three arrays
are contiguous float64 and share their radial nodes. Signed inputs are
retained. The common matter model and its approximations belong to the
caller; this operation does not compute halo physics or add SSC/noise.

Returns a symmetric [nobservable*nbin,nobservable*nbin] matrix, with bin
inside observable, as a new, self-contained NumPy array whose memory stays
valid across later calls. Every entry retains increasing radial-node sum
order. No input or cosmology/likelihood state is changed.
)doc",
      py::arg("probes").noconvert(), py::arg("pair_window").noconvert(),
      py::arg("projected").noconvert(), py::arg("measure").noconvert());
}

} // namespace cosmolike_interface
