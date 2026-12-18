#include <cmath>
#include <string>
#include <vector>
#include <cstdlib>
#include <spdlog/spdlog.h>

// Abort on invalid input like the data-vector layer: print through
// the shared logger, then end the process. No C++ exceptions.
using spdlog::critical;
using std::exit;

#include <pybind11/numpy.h>
#include "gaussian_interface_cov.hpp"
#include "gaussian_cov.h"
#include "nongaussian_cov.h"
#include "spectra_cov.h"
#include "cosmolike/basics.h"
#include "cosmolike/cosmo3D.h"
#include "cosmolike/halo.h"
#include "cosmolike/structs.h"

namespace py = pybind11;

namespace cosmolike_interface {

// ---------------------------------------------------------------------------
// Production bindings to the individual covariance components.
//
// NumPy owns all arrays. A C-style array has adjacent elements within each
// row, so its rows can be passed directly to the existing C components.
// The small pointer vectors below describe those rows; they copy no data.
//
// Inputs are borrowed: every array argument is registered with noconvert(),
// so pybind11 accepts only C-contiguous float64 (cov_array) or int32
// (cov_int_array) arrays and never makes a converted copy. C reads them
// and never writes to them. Each output is a cov_array allocated in its
// binding and owned by Python once returned.
//
// Units are the core ones: distances in c/H0, wavenumbers in (c/H0)^-1,
// power in (c/H0)^3, angles in radians and areas in steradians.
//
// Threads: these conversions open no OpenMP region and call no BLAS
// routine. Each C component distributes its own loop over the OpenMP
// team. Only covariance_halo_moments and covariance_power read core state
// that is initialized on first use (lazy halo tables; the Pdelta run-mode
// latch). Their C routines initialize it serially before any worker reads
// it, and the vector power path is serial throughout.
// ---------------------------------------------------------------------------
using cov_int_array = py::array_t<int, py::array::c_style>;

// Reject NaN and infinity anywhere in an array. C arithmetic would carry
// them silently into every covariance entry that reads the value.


// ---------------------------------------------------------------------------
// Variance of the survey-averaged background mode delta_b at each shell.
//
// The output describes the background power of a radial shell in the
// long-mode Limber approximation. It has units of length; the radial
// quadrature weight is applied later when the observable responses meet:
//
//   sigma_b^2(chi) = sum_L (2L+1) C_L^W P_lin((L+1/2)/f_K, a)
//                    / [area_sr^2 f_K^2].
//
// Arrays: mask_cl[nmask] raw mask power, distance[nnode] f_K in c/H0,
// power[nnode,nmask] = P_lin((L+1/2)/f_K, a) in (c/H0)^3 at each node and
// L; output sigma_b^2[nnode] in c/H0. Validation: raw-mask convention,
// shapes, finite values and positive distances. ssc_mask_variance_cov
// gives each OpenMP worker two radial nodes; it reads no core table.
// ---------------------------------------------------------------------------
static cov_array covariance_ssc_mask_variance(
    const cov_array& mask_cl, // raw footprint spectrum
    const double area_sr,    // footprint area in steradians
    const cov_array& distance,// positive transverse distances, c/H0
    const cov_array& power   // [nnode,nmask], linear power, (c/H0)^3
  )
{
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

  cov_array output(distance.size());
  std::vector<const double*> rows = input_rows_cov(power);
  ssc_mask_variance_cov(distance.size(), mask_cl.size(), area_sr,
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
// SSC is then sum_node dchi sigma_b^2 Phi_i Phi_j. Arrays: distance[nnode]
// f_K, signal[nrow] dimensionless C_AB, pair_window[nrow,nnode] W_A W_B in
// (c/H0)^-2, mean_window[nrow,nnode] U_A+U_B in (c/H0)^-1 (zero without a
// catalog-mean normalization), power_response[nrow,nnode] in (c/H0)^3;
// output Phi[nrow,nnode] in (c/H0)^-1, without the dchi weight.
// Validation: finite values, matching shapes, positive distances.
// ssc_shell_response_cov gives each OpenMP worker one row; no core table.
// ---------------------------------------------------------------------------
static cov_array covariance_ssc_shell_response(
    const cov_array& distance,       // [nnode], transverse distances
    const cov_array& signal,         // [nrow], complete projected spectra
    const cov_array& pair_window,    // [nrow,nnode], W_A*W_B
    const cov_array& mean_window,    // [nrow,nnode], U_A+U_B
    const cov_array& power_response  // [nrow,nnode], dP/d(delta_b)
  )
{
  vector_cov(distance, "distance");
  vector_cov(signal, "signal");
  matrix_cov(pair_window, "pair_window");
  matrix_cov(mean_window, "mean_window");
  matrix_cov(power_response, "power_response");
  const py::ssize_t nrow = signal.size();
  const py::ssize_t nnode = distance.size();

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
// The temporary pointers merely give C access to [role][a][pair] rows;
// no moment is copied and no covariance approximation is chosen here.
// A response slope can request I11 alone: its other moments are already
// available at the central k. Return None for the omitted pair array.
//
//   I_mu^beta = integral dlnM (dn/dlnM) b_beta (M/rho_cb)^mu
//               product_i u(k_i|M),
// with b_0 = 1 and b_1 the linear halo bias; array names write beta first
// (I11, I02, ...). I11 receives the completion that restores I11(k->0)=1
// for halos below the lowest mass edge.
// Arrays: a[na]; k[na,nk] in (c/H0)^-1; lnm_edges[npanel+1] = ln(M/[Msun/h]).
// Outputs: i11[na,nk], dimensionless; moments[5,na,nk*(nk+1)/2] for the
// roles I02(K,Q), I12(K,Q), I13(K,Q,Q), I13(K,K,Q), I04(K,K,Q,Q), in
// (c/H0)^3,^3,^6,^6,^9, pairs in (0,0),(0,1),...,(1,1),... order of k.
// Validation: linear power and growth tables set; NFW profiles; finite
// inputs; limits.a_min <= a < 1; k >= 0; edges increasing inside
// [ln halo_sigma_min, ln halo_m[max]]; tabulated nquad. The default
// eleven four-decade panels from 10^-40 to 10^4 Msun/h switch on the
// C routine's Wynn extrapolation of I11; other layouts are finite sums.
// halo_moments_cov warms its lazy core tables serially at entry, then
// runs its OpenMP loops over (a,mass), (a,k) and (a,k-pair) work.
// ---------------------------------------------------------------------------
static py::tuple covariance_halo_moments(
    const cov_array& a,         // scale factors
    const cov_array& k,         // [na,nk], inverse c/H0
    const cov_array& lnm_edges, // logarithmic halo-mass panel boundaries
    const int nquad,           // Gauss-Legendre mass nodes per panel
    const bool pair_moments    // also compute the five pair-moment roles
  )
{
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
  if (cosmology.lnPL == nullptr
      || cosmology.G == nullptr
      || like.halo_model[3] != HALO_PROFILE_NFW) {
    critical("{}: initialize cosmology and NFW halo profiles",
      "covariance_halo_moments");
    exit(1);
  }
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

  const py::ssize_t na = a.size();
  const py::ssize_t nk = k.shape(1);
  const py::ssize_t npair = nk*(nk+1)/2;
  cov_array i11({na, nk});
  std::vector<const double*> k_rows = input_rows_cov(k);
  std::vector<double*> i11_rows = output_rows_cov(i11);

  if (!pair_moments) {
    halo_moments_cov(na, a.data(), nk, k_rows.data(), lnm_edges.size()-1,
        lnm_edges.data(), nquad, i11_rows.data(), nullptr);
    return py::make_tuple(i11, py::none());
  }

  cov_array moments({(py::ssize_t) 5, na, npair});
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

  halo_moments_cov(na, a.data(), nk, k_rows.data(), lnm_edges.size()-1,
      lnm_edges.data(), nquad, i11_rows.data(), roles.data());
  return py::make_tuple(i11, moments);
}

// ---------------------------------------------------------------------------
// Matter power P(k,a) at one scale factor, read from the core tables.
//
// Read one vector or a matrix of physical wavenumbers at a shared a.
// Matrix rows are independent batches of table reads, distributed by C
// (power_rows_cov) over OpenMP workers after it touches the Pdelta
// run-mode latch serially. A vector retains the original serial
// core-reader path (p_lin_at_a or Pdelta_at_a). The output has the
// input's shape; the caller chooses the k grid and no core grid changes.
// k is in (c/H0)^-1 and P in (c/H0)^3. linear selects p_lin(k,a); else
// the run-mode Pdelta. Validation: finite k > 0, 1D or 2D and nonempty;
// limits.a_min <= a < 1; linear (and, if needed, nonlinear) tables set.
// ---------------------------------------------------------------------------
static cov_array covariance_power(
    const double a,      // scale factor inside the initialized range
    const cov_array& k,  // physical wavenumbers in inverse c/H0
    const bool linear   // linear total-matter P or the configured Pdelta
  )
{
  if (k.ndim() == 1) {
    vector_cov(k, "k");
  } else {
    matrix_cov(k, "k");
  }
  if (!std::isfinite(a)
      || a < limits.a_min
      || a >= 1.0
      || cosmology.lnPL == nullptr
      || (!linear
          && cosmology.lnP == nullptr)) {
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

  cov_array output(k.request().shape);
  if (k.ndim() == 2) {
    std::vector<const double*> k_rows = input_rows_cov(k);
    std::vector<double*> rows = output_rows_cov(output);
    power_rows_cov(a, k.shape(0), k.shape(1), k_rows.data(), linear,
                    rows.data());
  } else if (linear) {
    p_lin_at_a(a, k.data(), k.size(), output.mutable_data());
  } else {
    Pdelta_at_a(a, k.data(), k.size(), output.mutable_data());
  }
  return output;
}


// ---------------------------------------------------------------------------
// Linear power for base-10 log wavenumbers plus one scalar shift.
//
// Same lnPL table read as covariance_power with linear=true, minus the
// per-sample log10: the caller supplies the log wavenumbers once and
// moves the shell dependence into the scalar shift (the
// connected-covariance angle grid is shared by every radial shell up to
// -log10(f_K)). The physical wavenumber of each sample is
// 10^(log10k+shift) in (c/H0)^-1. Not bitwise the physical-k reader: the
// shifted sum rounds differently in the last bits (spectra_cov.h). log10k
// is a 2D array; rows are distributed over OpenMP workers by C.
// ---------------------------------------------------------------------------
static cov_array covariance_power_logk(
    const double a,          // scale factor inside the initialized range
    const cov_array& log10k, // [nrow,ncol] base-10 logs before the shift
    const double shift       // common addend to every sample
  )
{
  matrix_cov(log10k, "log10k");
  if (!std::isfinite(a)
      || a < limits.a_min
      || a >= 1.0
      || !std::isfinite(shift)
      || cosmology.lnPL == nullptr) {
    critical("{}: initialize power tables and use a_min<=a<1",
      "covariance_power_logk");
    exit(1);
  }
  cov_array output(log10k.request().shape);
  std::vector<const double*> logk_rows = input_rows_cov(log10k);
  std::vector<double*> rows = output_rows_cov(output);
  linear_power_logk_rows_cov(a, log10k.shape(0), log10k.shape(1),
      logk_rows.data(), shift, rows.data());
  return output;
}


// ---------------------------------------------------------------------------
// Planar angular averages of tree-level P, B and T for the covariance.
//
// The angular rule and its power samples are supplied together. The
// arrays must describe the same K,Q pairs and the same angular nodes;
// otherwise the cancellations between perturbation diagrams are lost.
// The average over the angle theta between k and q uses the measure
// dtheta/pi. Arrays: k[2,npair] = K,Q in (c/H0)^-1; pk[2,npair] linear
// P(K), P(Q) in (c/H0)^3; corner[nangle] = 1+cos(theta), computed as
// 2 sin^2((pi-theta)/2) near pi; weight[nangle]; ps[npair,nangle] linear
// P(|k+q|). Output [3,npair]: <P>, <B_tree>, <T_tree> in (c/H0)^3,^6,^9.
// Validation: finite values and matching shapes; K,Q > 0; 0 < corner
// <= 2; positive weights summing to one within 1e-10. tree_averages_cov
// gives each OpenMP worker two (K,Q) pairs; it reads no core table.
// ---------------------------------------------------------------------------
static cov_array covariance_tree_averages(
    const cov_array& k,      // [2,npair], positive K and Q
    const cov_array& pk,     // [2,npair], matching linear power
    const cov_array& corner, // [nangle], stable 1+cos(theta)
    const cov_array& weight, // [nangle], normalized dtheta/pi weights
    const cov_array& ps      // [npair,nangle], P(|K+Q|)
  )
{
  matrix_cov(k, "k");
  matrix_cov(pk, "pk");
  matrix_cov(ps, "ps");
  vector_cov(corner, "corner");
  vector_cov(weight, "weight");
  if (k.shape(0) != 2
      || pk.shape(0) != 2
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
  if (std::fabs(normalization-1.0) > 1.e-10) {
    critical("{}: angular weights must sum to one",
      "covariance_tree_averages");
    exit(1);
  }

  cov_array output({(py::ssize_t) 3, k.shape(1)});
  std::vector<const double*> k_rows = input_rows_cov(k);
  std::vector<const double*> pk_rows = input_rows_cov(pk);
  std::vector<const double*> ps_rows = input_rows_cov(ps);
  std::vector<double*> rows = output_rows_cov(output);
  tree_averages_cov(k.shape(1), corner.size(), k_rows.data(),
      pk_rows.data(), corner.data(), weight.data(), ps_rows.data(),
      rows.data());
  return output;
}


// ---------------------------------------------------------------------------
// Tree-level averages fed by the log-domain power reader, block by block.
//
// Same physics and bit-for-bit the same numbers as covariance_power_logk
// followed by covariance_tree_averages, but the npair x nangle power
// table never exists in full: tree_averages_logk_cov evaluates one even
// block of pairs at a time into a cache-resident buffer (the C header
// carries the full argument). log10s is the run-constant [npair,nangle]
// base-10 log of the internal momenta; shift is -log10(f_K) for the
// shell. Validation covers the shapes, the a and shift ranges, K,Q > 0
// and the normalized angle rule, as in the two separate entry points.
// ---------------------------------------------------------------------------
static cov_array covariance_tree_averages_logk(
    const cov_array& k,      // [2,npair], positive K and Q
    const cov_array& pk,     // [2,npair], matching linear power
    const cov_array& corner, // [nangle], stable 1+cos(theta)
    const cov_array& weight, // [nangle], normalized dtheta/pi weights
    const double a,          // scale factor inside the initialized range
    const cov_array& log10s, // [npair,nangle], base-10 logs before shift
    const double shift       // common addend; |K+Q| = 10^(log10s+shift)
  )
{
  matrix_cov(k, "k");
  matrix_cov(pk, "pk");
  matrix_cov(log10s, "log10s");
  vector_cov(corner, "corner");
  vector_cov(weight, "weight");
  if (k.shape(0) != 2
      || pk.shape(0) != 2
      || pk.shape(1) != k.shape(1)
      || log10s.shape(0) != k.shape(1)
      || log10s.shape(1) != corner.size()
      || corner.size() != weight.size()) {
    critical("{}: tree input pair and angle dimensions disagree",
      "covariance_tree_averages_logk");
    exit(1);
  }
  if (!std::isfinite(a)
      || a < limits.a_min
      || a >= 1.0
      || !std::isfinite(shift)
      || cosmology.lnPL == nullptr) {
    critical("{}: initialize power tables and use a_min<=a<1",
      "covariance_tree_averages_logk");
    exit(1);
  }
  for (py::ssize_t point=0; point<k.size(); point++) {
    if (k.data()[point] <= 0.0) {
      critical("{}: tree wavenumbers must be positive",
        "covariance_tree_averages_logk");
      exit(1);
    }
  }
  double normalization = 0.0;
  for (py::ssize_t node=0; node<corner.size(); node++) {
    if (corner.data()[node] <= 0.0
        || corner.data()[node] > 2.0
        || weight.data()[node] <= 0.0) {
      critical("{}: need 0<corner<=2 and positive weights",
        "covariance_tree_averages_logk");
      exit(1);
    }
    normalization += weight.data()[node];
  }
  if (std::fabs(normalization-1.0) > 1.e-10) {
    critical("{}: angular weights must sum to one",
      "covariance_tree_averages_logk");
    exit(1);
  }

  cov_array output({(py::ssize_t) 3, k.shape(1)});
  std::vector<const double*> k_rows = input_rows_cov(k);
  std::vector<const double*> pk_rows = input_rows_cov(pk);
  std::vector<const double*> logs_rows = input_rows_cov(log10s);
  std::vector<double*> rows = output_rows_cov(output);
  tree_averages_logk_cov(k.shape(1), corner.size(), k_rows.data(),
      pk_rows.data(), corner.data(), weight.data(), a, logs_rows.data(),
      shift, rows.data());
  return output;
}

// ---------------------------------------------------------------------------
// Angle-averaged halo-model trispectrum T(K,Q) of the connected covariance.
//
// Keep the five halo contributions separate in the returned array so
// callers can examine their scale dependence before projecting their sum.
// All supplied moments and powers must refer to the same density field.
// Arrays (one column per (K,Q,a) point): pk[2,npoint] linear P(K), P(Q);
// i11[2,npoint] I11(K), I11(Q); moments[5,npoint] in halo_cov order
// I02, I12, I13(K,Q,Q), I13(K,K,Q), I04 (I02 unused); tree[3,npoint]
// <P>, <B>, <T> from covariance_tree_averages. Output [5,npoint]: 1h,
// 2h(1+3), 2h(2+2), 3h, 4h, each in (c/H0)^9. Validation: finite values
// and the 2,2,5,3 row counts with a common point count; signs are kept.
// halo_trispectrum_cov splits points over the OpenMP team; no core table.
// ---------------------------------------------------------------------------
static cov_array covariance_halo_trispectrum(
    const cov_array& pk,      // [2,npoint], linear power at K,Q
    const cov_array& i11,     // [2,npoint], one-profile moments
    const cov_array& moments, // [5,npoint], pair moments in halo_cov order
    const cov_array& tree     // [3,npoint], angular P/B/T averages
  )
{
  matrix_cov(pk, "pk");
  matrix_cov(i11, "i11");
  matrix_cov(moments, "moments");
  matrix_cov(tree, "tree");
  const py::ssize_t npoint = pk.shape(1);
  if (pk.shape(0) != 2
      || i11.shape(0) != 2
      || moments.shape(0) != 5
      || tree.shape(0) != 3
      || i11.shape(1) != npoint
      || moments.shape(1) != npoint
      || tree.shape(1) != npoint) {
    critical("{}: trispectrum inputs need 2,2,5,3 matching rows",
      "covariance_halo_trispectrum");
    exit(1);
  }

  cov_array output({(py::ssize_t) 5, npoint});
  std::vector<const double*> pk_rows = input_rows_cov(pk);
  std::vector<const double*> i11_rows = input_rows_cov(i11);
  std::vector<const double*> moment_rows = input_rows_cov(moments);
  std::vector<const double*> tree_rows = input_rows_cov(tree);
  std::vector<double*> rows = output_rows_cov(output);
  halo_trispectrum_cov(npoint, pk_rows.data(), i11_rows.data(),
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
// Validation: finite inputs and coefficients, six rows, P_halo > 0.
// halo_response_cov splits points over the OpenMP team; no core table.
// ---------------------------------------------------------------------------
static cov_array covariance_halo_response(
    const cov_array& inputs,            // [6,npoint], documented halo inputs
    const double growth_coefficient,   // constant growth contribution
    const double dilation_coefficient, // coefficient of logarithmic slope
    const bool fractional              // transfer D_halo/P_halo to P_target
  )
{
  matrix_cov(inputs, "inputs");
  if (inputs.shape(0) != 6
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

  cov_array output({(py::ssize_t) 2, inputs.shape(1)});
  std::vector<const double*> input_rows = input_rows_cov(inputs);
  std::vector<double*> rows = output_rows_cov(output);
  halo_response_cov(inputs.shape(1), growth_coefficient,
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

  module.def("covariance_tree_averages_logk", &covariance_tree_averages_logk,
      "Planar P/B/T averages [3,npair] with P(|K+Q|) evaluated block by "
      "block from [npair,nangle] base-10 logs plus a scalar shift; "
      "bit-for-bit covariance_power_logk + covariance_tree_averages.",
      py::arg("k").noconvert(), py::arg("pk").noconvert(),
      py::arg("corner").noconvert(), py::arg("weight").noconvert(),
      py::arg("a"), py::arg("log10s").noconvert(), py::arg("shift"));

  module.def("covariance_halo_trispectrum", &covariance_halo_trispectrum,
      "Return five halo terms [5,npoint]: 1h,2h(13),2h(22),3h,4h.",
      py::arg("pk").noconvert(), py::arg("i11").noconvert(),
      py::arg("moments").noconvert(), py::arg("tree").noconvert());

  module.def("covariance_halo_response", &covariance_halo_response,
      "Return halo power and dimensional response [2,npoint].",
      py::arg("inputs").noconvert(), py::arg("growth_coefficient"),
      py::arg("dilation_coefficient"), py::arg("fractional") = true);
}
}

// Abort on invalid input like the data-vector layer: print through
// the shared logger, then end the process. No C++ exceptions.
using spdlog::critical;
using std::exit;

#include "nongaussian_interface_cov.hpp"


namespace cosmolike_interface {
// Every array argument below is registered with noconvert(): pybind11
// accepts only C-contiguous float64 (matrix_array_cov) or int32
// (index_array_cov) arrays, and the C assemblers read the caller's memory
// directly. Each returned matrix is a new NumPy array owned by Python.
using matrix_array_cov = py::array_t<double, py::array::c_style>;
using index_array_cov = py::array_t<int, py::array::c_style>;

// ---------------------------------------------------------------------------
// Assemble a Gaussian matrix from supplied field spectra and bin operators.
//
// An observable AB fluctuates with CD through the Wick pairings AC*BD and
// AD*BC. Each pairing needs the internal crossed field spectrum, including
// pairs absent from the observable list. The input therefore contains the
// complete field matrix at every consecutive integer multipole.
//
// Real-space white noise has an infinite multipole tail. The harmonic sum
// keeps signal and mixed noise, while the exact pair-area expression adds
// pure noise. Fourier bandpowers instead retain noise in the harmonic sum.
// The existing C primitives perform both calculations, including their
// SIMDe contractions. The shared C assembler distributes observable blocks
// across OpenMP workers; each worker retains the same ordered ell sums.
//
// This boundary validates the inputs once and transposes the spectra once
// into contiguous field-pair rows. gaussian_matrix_cov then allocates its
// scratch once per worker. NumPy owns the returned matrix, so later calls
// or cosmology changes cannot alter it. No cosmology or likelihood state
// is read or changed in this calculation.
//
// ARRAYS CROSSING THE BOUNDARY
//   spectra[nell,nfield,nfield]  signal C_AB at ell_min..ell_min+nell-1;
//                                real space wants shear legs in the
//                                observed-shear convention, while the
//                                Fourier binding averages the
//                                core-convention C_ell of the measured
//                                bandpowers; dimensionless
//   noise[nfield]                white noise 1/n or sigma_component^2/n,
//                                n per steradian; nonnegative
//   rows[nobs,3] or [nobs,2]     int32 (probe,A,B) in real space, (A,B)
//                                for Fourier bands; probe 0..3 is xi+,
//                                xi-, gamma_t, w
//   operators[4,nbin,nell]       real-space bin operators, or
//   operators[nbin,nell]         Fourier band weights
//   pair_area[nbin]              real space: ordered-pair area in sr^2
//   b_spectra                    empty, or [nell,nfield,nfield] BB
//                                signal (real space only)
//   output[nobs*nbin,nobs*nbin]  owned matrix, bin inside observable
// Validation: ranks and shapes, finite values, ell_min >= 0 (>= 2 in real
// space), 0 < area_sr <= 4 pi, nonnegative noise, probe IDs in 0..3,
// field IDs below nfield and positive pair areas. No lazy core table is
// read, so no warm-up is needed; the conversion calls no BLAS routine.
// ---------------------------------------------------------------------------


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
// Validation: ranks and shapes (projected square with a multiple of four
// rows), probe IDs in 0..3 and finite values. C runs one OpenMP team over
// (probe,bin) blocks with private scratch and reads no core table; the
// conversion calls no BLAS routine.
// ---------------------------------------------------------------------------
static matrix_array_cov connected_matrix_cpp(
    const index_array_cov& probes,       // [observable], probe IDs 0..3
    const matrix_array_cov& pair_window, // [observable,node], W_A W_B
    const matrix_array_cov& projected,   // [4*bin,4*bin,node], transformed T
    const matrix_array_cov& measure      // [node], dchi/(area*f_K^6)
  )
{
  // --- 1. CHECK SHAPES AND VALUES BEFORE ALLOCATION OR PARALLEL WORK ---

  if (probes.ndim() != 1
      || probes.size() < 1
      || measure.ndim() != 1
      || measure.size() < 1
      || pair_window.ndim() != 2
      || pair_window.shape(0) != probes.size()
      || pair_window.shape(1) != measure.size()
      || projected.ndim() != 3
      || projected.shape(0) < 4
      || projected.shape(0)%4 != 0
      || projected.shape(1) != projected.shape(0)
      || projected.shape(2) != measure.size()) {
    critical("{}: need probes[observable], "
      "pair_window[observable,node], projected[4*bin,4*bin,node] and measure[node]", "connected_matrix_cpp");
    exit(1);
  }
  for (py::ssize_t row=0; row<probes.size(); row++) {
    if (probes.data()[row] < XI_PLUS_COV
        || probes.data()[row] > W_THETA_COV) {
      critical("{}: connected probe IDs must lie in 0..3",
        "connected_matrix_cpp");
      exit(1);
    }
  }
  for (const auto* array : {&pair_window, &projected, &measure}) {
    for (py::ssize_t index=0; index<array->size(); index++) {
      if (!std::isfinite(array->data()[index])) {
        critical("{}: connected projection inputs must be finite",
          "connected_matrix_cpp");
        exit(1);
      }
    }
  }

  const int nobs = probes.size();           // measured field-pair count
  const int nnode = measure.size();         // common radial sample count
  const int ntransform = projected.shape(0); // four probes times bin count
  const int nbin = ntransform/4;            // bins within each observable
  const int ndata = nobs*nbin;              // complete covariance dimension

  // Borrow radial rows in their original order. Grouping catalogs and
  // assigning blocks to workers belong to C, shared with the notebook API.
  // Row t*ntransform+u of matter is the radial T row of the combined
  // indices (t,u), which is how C addresses projected.
  std::vector<const double*> windows(nobs);
  std::vector<const double*> matter(ntransform*ntransform);
  matrix_array_cov output({ndata, ndata});
  std::vector<double*> result(ndata);
  for (int row=0; row<nobs; row++) {
    windows[row] = pair_window.data(row, 0);
  }
  for (int row=0; row<ntransform*ntransform; row++) {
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

Returns an owned symmetric [nobservable*nbin,nobservable*nbin] matrix,
with bin inside observable. Every entry retains increasing radial-node
sum order. No input or cosmology/likelihood state is changed.
)doc",
      py::arg("probes").noconvert(), py::arg("pair_window").noconvert(),
      py::arg("projected").noconvert(), py::arg("measure").noconvert());
}
}
#include <carma.h>
#include "gaussian_wrapper_cov.hpp"
#include "nongaussian_wrapper_cov.hpp"
#include "notebook_bindings_cov.hpp"

namespace cosmolike_interface {

// ---------------------------------------------------------------------------
// Notebook bindings of the covariance components and matrix assemblers.
//
// Python conversion is kept here, apart from the Armadillo calculations.
// Each binding checks rank and copies its arguments before calling C++.
//
// These functions are registered on the module that bind_covariance
// receives (generic_interface_cov.cpp). Its covariance submodule holds the
// production functions of the same names (components_interface_cov.cpp,
// matrix_interface_cov.cpp), which borrow C-contiguous float64 or int32
// NumPy arrays without copying and reject any other array. Both layers
// call the same C routines.
//
// Every lambda below follows the same three steps:
//   1. notebook_input_cov checks the rank of each array argument and
//      copies it into a private, owning arma::Col (rank 1), arma::Mat
//      (rank 2) or arma::Cube (rank 3), as float64 for physical values and
//      int32 for IDs. C-order, Fortran-order, sliced and read-only NumPy
//      arrays are all accepted, and the caller's array is never modified.
//   2. The *_cpp wrapper (components_wrapper_cov.cpp or
//      covariance_wrapper_cov.cpp) checks shapes and domains and calls C.
//   3. CARMA exports the returned Armadillo object as a NumPy array whose
//      memory belongs to a capsule, a small Python object that frees the
//      Armadillo storage when the last array using it disappears. The
//      result therefore stays valid after later calls. Its shape is the
//      Armadillo shape, for example [n_rows,n_cols], and it keeps
//      Armadillo's column-major (Fortran) memory order. Indexing is
//      unaffected, but the C-order production functions need
//      np.ascontiguousarray of a 2D or 3D result.
// CARMA exports an arma::Col as a 2D [n,1] array; reshape(-1) returns the
// 1D [n] view of it that Python callers expect. pybind11 converts scalar
// arguments itself, and py::arg("name") = value sets a keyword default.
// The comment above each binding lists its shapes; the docstrings, which
// Python's help() shows, add units and scope.
// ---------------------------------------------------------------------------

void bind_covariance_nongaussian_notebook(py::module_& module)
{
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
        return carma::col_to_arr(result).attr("reshape")(-1);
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

  // k [nk] -> power [nk]; k [nrow,ncol] -> power [nrow,ncol]. The
  // trailing return type -> py::object lets one lambda return either rank;
  // py::cast converts the matrix result with CARMA.
  module.def("covariance_power",
      [](const double a, const py::object& k,
         const bool linear) -> py::object {
        if (py::cast<int>(k.attr("ndim")) == 1) {
          const arma::Col<double> grid =
              notebook_input_cov<arma::Col<double>>(k, 1);
          const arma::Col<double> result =
              covariance_power_vector_cpp(a, grid, linear);
          return carma::col_to_arr(result).attr("reshape")(-1);
        }
        const arma::Mat<double> grid =
            notebook_input_cov<arma::Mat<double>>(k, 2);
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

  // Fused form: P(|K+Q|) evaluated block by block from the log table;
  // bit-for-bit covariance_power_logk + covariance_tree_averages.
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

  // left [nleft,nnode], right [nright,nnode], weight [nnode]
  // -> [nleft,nright].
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

Returns an owned symmetric [nobservable*nbin,nobservable*nbin] matrix,
with bin inside observable. Every entry retains increasing radial-node
sum order. No input or cosmology/likelihood state is changed.
)doc",
      py::arg("probes"), py::arg("pair_window"),
      py::arg("projected"), py::arg("measure"));

  // spectra [nell,nfield,nfield], noise [nfield], rows [nobs,3] int32,
  // operators [4,nbin,nell], pair_area_sr2 [nbin], optional b_spectra
  // like spectra -> [nobs*nbin,nobs*nbin]. noise holds white-noise powers
  // in steradians: 1/n and sigma_e^2/n, with n per steradian.
}
}
