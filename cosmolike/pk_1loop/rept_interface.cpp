#include "cosmolike/generic_interface.hpp"
#include "cosmolike/structs.h"
#include <algorithm>
#include "rept_interface.hpp"
#include "rept.h"
#include <cmath>
#include <stdexcept>
#include <limits>

namespace cosmolike_interface {

// The unnamed namespace gives its names internal linkage: like static in
// C, they are private to this file.
namespace {

// Baseline node counts of the release (the reference code ported in
// rept.c), used when every accuracy factor is 1.
constexpr int input_nodes = 500;      // intermediate input power grid
constexpr int filter_nodes = 1024;    // BAO filter grid
constexpr int norm_nodes = 1024;      // sigma8 FFT grid
constexpr int observed_nodes = 200;   // projection table in observed k
constexpr int loop_nodes = 4000;      // FFTLog loop grid
constexpr int min_grid = 64;          // smallest accepted grid
constexpr int max_grid = 16777216;    // largest accepted grid (2^24)
constexpr int base_order = 8;         // Gauss-Legendre nodes on [-1, 1]
constexpr int max_order = 8192;       // largest angular rule

// Wavenumbers in h/Mpc. The BAO filter and sigma8 share endpoints.
// Loop convolutions need a wider high-k tail than the observed modes.
constexpr double filter_kmin = 1.e-7;
constexpr double filter_kmax = 100.;
constexpr double loop_kmin = 1.e-4;
constexpr double loop_kmax = 1.e3;
constexpr double input_kmin = 5.e-4;
constexpr double growth_pivot = 1.;   // k_* where D^2 is read [h/Mpc]

// Only the full-shape component owns these controls. Global sampling and
// integration controls live in Ntable and are read when a size is
// resolved. Setter order therefore cannot compound the boosts.
// The project interface serializes the calls, as for the other setters.
struct PkAccuracy {
  double pk_input_accuracyboost = 1.0; // input power grid factor
  double pk_smooth_accuracyboost = 1.0; // acoustic filter grid factor
  double pk_norm_accuracyboost = 1.0; // top-hat FFT size factor
  double pk_table_accuracyboost = 1.0; // observed k grid factor
  double pk_loop_accuracyboost = 1.0; // loop FFTLog grid factor
  double integration_accuracy_pk_mu = 1.0; // angular order factor
};

PkAccuracy pk_accuracy;

} // namespace

// The loop grid includes both endpoints. For a combined factor A b > 1
// (global boost A, local boost b), doubling the intervals keeps every
// coarse node:
//
//   N = 1 + (4000 - 1) 2^ceil(log2(A b)).
//
// Counts are resolved from the current global and local values, so their
// setters can be called in either order. The node bounds apply only when
// the full-shape (PK) component is used.
static int resolve_pk_loop_size(
    double global_boost, // global loop-grid accuracy multiplier
    double local_boost   // local grid accuracy multiplier
  )
{
  const double factor = global_boost * local_boost;
  if (!std::isfinite(factor) || factor <= 0.0) {
    throw std::invalid_argument("PK loop sampling boost must be positive");
  }
  double nodes = std::ceil(loop_nodes * factor);
  if (factor > 1.0) {
    nodes = 1.0 + (loop_nodes - 1.) * std::exp2(std::ceil(std::log2(factor)));
  }
  if (nodes < min_grid || nodes > max_grid) {
    throw std::invalid_argument("PK loop grid needs 64 to 16777216 nodes");
  }
  return static_cast<int>(nodes);
}

// Eight full-range Gauss-Legendre nodes reproduce the release's angular
// rule. Each unit of the global integration level doubles the order:
//
//   base  = 8 * 2^min(|level|, 10) <= 8192,
//   order = 2 ceil(base * local_factor / 2).
//
// The order is even, so the rule is symmetric and the projection needs
// one hemisphere. An order outside [8, 8192] is rejected
// (std::invalid_argument), not capped.
static int resolve_pk_mu_order(
    int level,          // angular quadrature accuracy level
    double local_factor // local angular quadrature multiplier
  )
{
  if (level < -126 || level > 126 ||
      !std::isfinite(local_factor) || local_factor <= 0.0) {
    throw std::invalid_argument("PK angular accuracy controls are invalid");
  }
  const int capped_level = std::min(std::abs(level), 10);
  const int base = base_order * (1 << capped_level);
  const double order = 2.0 * std::ceil(0.5 * base * local_factor);
  if (order < base_order || order > max_order) {
    throw std::invalid_argument("PK angular rule needs 8 to 8192 nodes");
  }
  return static_cast<int>(order);
}

// Preparation grids have separate local multipliers: a study can refine
// the smooth envelope without also rebuilding larger loop transforms.
// The combined factor is the global accuracy boost times the local one:
//
// - endpoint-inclusive grid, factor <= 1: ceil(baseline * factor) nodes;
// - endpoint-inclusive grid, factor > 1: the factor is rounded up to a
//   power of two and multiplies the baseline - 1 intervals;
// - periodic normalization FFT (any factor): ceil(baseline * factor)
//   samples, rounded up to a power of two.
static int resolve_pk_grid_size(
    int baseline,       // base number of grid nodes
    double local_boost, // local grid accuracy multiplier
    bool periodic       // require a power-of-two periodic grid
  )
{
  const double factor = Ntable.accuracy_boost * local_boost;
  if (!std::isfinite(factor) || factor <= 0.0) {
    throw std::invalid_argument("PK preparation boost must be positive");
  }
  double nodes = std::ceil(baseline * factor);
  if (periodic) {
    nodes = std::exp2(std::ceil(std::log2(nodes)));
  } else if (factor > 1.0) {
    nodes = 1.0 + (baseline - 1.0)
      * std::exp2(std::ceil(std::log2(factor)));
  }
  if (nodes < min_grid || nodes > max_grid) {
    throw std::invalid_argument("PK preparation needs 64 to 16777216 nodes");
  }
  return static_cast<int>(nodes);
}

// Validate all controls before changing any: a rejected setup preserves
// the previous calculation. The project reset restores each factor to 1.
void init_pk_accuracy(
    double pk_loop_accuracyboost,      // REPT loop-grid accuracy multiplier
    double integration_accuracy_pk_mu, // REPT angular quadrature multiplier
    double pk_input_accuracyboost,     // REPT input-grid accuracy multiplier
    double pk_smooth_accuracyboost,    // REPT smoothing-grid multiplier
    double pk_norm_accuracyboost,      // REPT normalization-grid multiplier
    double pk_table_accuracyboost      // REPT output-table multiplier
  )
{
  if (!std::isfinite(Ntable.accuracy_boost)
      || Ntable.accuracy_boost <= 0.0) {
    throw std::logic_error(
        "Call initial_setup before setting PK accuracy");
  }

  // Resolve every size: a bad control throws before any factor is stored.
  resolve_pk_loop_size(Ntable.accuracy_boost, pk_loop_accuracyboost);
  resolve_pk_mu_order(Ntable.high_def_integration,
                       integration_accuracy_pk_mu);
  resolve_pk_grid_size(input_nodes, pk_input_accuracyboost, false);
  resolve_pk_grid_size(filter_nodes, pk_smooth_accuracyboost, false);
  resolve_pk_grid_size(norm_nodes, pk_norm_accuracyboost, true);
  resolve_pk_grid_size(observed_nodes, pk_table_accuracyboost, false);

  pk_accuracy.pk_loop_accuracyboost = pk_loop_accuracyboost;
  pk_accuracy.integration_accuracy_pk_mu = integration_accuracy_pk_mu;
  pk_accuracy.pk_input_accuracyboost = pk_input_accuracyboost;
  pk_accuracy.pk_smooth_accuracyboost = pk_smooth_accuracyboost;
  pk_accuracy.pk_norm_accuracyboost = pk_norm_accuracyboost;
  pk_accuracy.pk_table_accuracyboost = pk_table_accuracyboost;
}

int get_pk_input_size()
{
  return resolve_pk_grid_size(input_nodes, pk_accuracy.pk_input_accuracyboost,
                              false);
}

int get_pk_smooth_size()
{
  return resolve_pk_grid_size(filter_nodes, pk_accuracy.pk_smooth_accuracyboost,
                              false);
}

int get_pk_norm_size()
{
  return resolve_pk_grid_size(norm_nodes, pk_accuracy.pk_norm_accuracyboost,
                              true);
}

int get_pk_table_size()
{
  return resolve_pk_grid_size(observed_nodes,
                              pk_accuracy.pk_table_accuracyboost, false);
}

int get_pk_loop_size()
{
  return resolve_pk_loop_size(Ntable.accuracy_boost,
                              pk_accuracy.pk_loop_accuracyboost);
}

int get_pk_mu_order()
{
  return resolve_pk_mu_order(Ntable.high_def_integration,
                             pk_accuracy.integration_accuracy_pk_mu);
}

} // namespace cosmolike_interface

// Reset the full-shape state: accuracy multipliers back to 1, and the
// FFT plans and buffers of pt_rept_moments and sigma8_rept freed.
//
// A project that links this module calls it from its initial_setup
// binding, after the core initial_setup. extern "C" gives it C linkage
// (an unmangled name).
extern "C" void reset_pk_1loop(void)
{
  cosmolike_interface::pk_accuracy = cosmolike_interface::PkAccuracy{};
  reset_pt_rept();
  reset_rept_sigma8();
}

namespace cosmolike_interface {

// n log-spaced nodes from lo to hi, with both endpoints set exactly.
static arma::vec log_grid(
    double lo, // lower grid bound
    double hi, // upper grid bound
    int n      // number of grid nodes
  )
{
  // [[maybe_unused]] (C++17) silences the unused-variable warning: the
  // guard acts only through its constructor and destructor.
  [[maybe_unused]] const ScopedSerialAlgebra serial_algebra;
  arma::vec k =
      arma::exp(arma::linspace<arma::vec>(std::log(lo), std::log(hi), n));
  k[0] = lo;
  k[n - 1] = hi;
  return k;
}

// Interpolate P from (k, p) to kout with the not-a-knot cubic of
// interpolate_rept_spline in ln P versus ln k; the public provider
// interpolator also uses a cubic in ln P versus ln k.
//
// With pad, add two nodes on each side, reaching at least the filter
// range [1e-7, 100] h/Mpc; they follow the secant through the endpoint
// pair (a power law). Smooth spectra cloned on the filter grid use the
// same padding rule.
static arma::vec log_power(
    const arma::vec& k,    // input wavenumber grid [h/Mpc]
    const arma::vec& p,    // positive input power [(Mpc/h)^3]
    const arma::vec& kout, // output wavenumber grid [h/Mpc]
    bool pad               // extend log-power slopes beyond input edges
  )
{
  [[maybe_unused]] const ScopedSerialAlgebra serial_algebra;
  if (!p.is_finite() || arma::any(p <= 0.)) {
    throw std::invalid_argument("REPT requires positive finite linear power");
  }
  // Log bases cancel from cubic interpolation and logarithmic slopes.
  const arma::uword n = k.n_elem;
  arma::vec lnk = arma::log(k);
  arma::vec lnp = arma::log(p);
  if (pad) {
    arma::vec padded_lnk(n + 4);
    arma::vec padded_lnp(n + 4);
    padded_lnk.subvec(2, n + 1) = lnk;
    padded_lnp.subvec(2, n + 1) = lnp;
    // Place the inner padding node 90% of the way to the outer
    // one in log k. The fractional gap keeps both nodes distinct
    // even when a provider already spans the entire filter range.
    constexpr double gap = 1.e-9;
    padded_lnk[0] = std::min(std::log(filter_kmin), lnk[0] + std::log1p(-gap));
    padded_lnk[1] = 0.1 * lnk[0] + 0.9 * padded_lnk[0];
    padded_lnk[n + 3] =
        std::max(std::log(filter_kmax), lnk[n - 1] + std::log1p(gap));
    padded_lnk[n + 2] = 0.1 * lnk[n - 1] + 0.9 * padded_lnk[n + 3];

    // ln P on the padding nodes: the secant of each endpoint pair.
    const double left = (lnp[1] - lnp[0]) / (lnk[1] - lnk[0]);
    const double right = (lnp[n - 1] - lnp[n - 2]) / (lnk[n - 1] - lnk[n - 2]);
    for (int j = 0; j < 2; j++) {
      padded_lnp[j] = lnp[0] + left * (padded_lnk[j] - lnk[0]);
      padded_lnp[n + 2 + j] =
          lnp[n - 1] + right * (padded_lnk[n + 2 + j] - lnk[n - 1]);
    }

    // std::move lets lnk and lnp reuse the padded vectors' heap storage.
    // Armadillo can copy short vectors stored inside their objects.
    lnk = std::move(padded_lnk);
    lnp = std::move(padded_lnp);
  }

  const arma::vec lnk_out = arma::log(kout);
  arma::vec value(kout.n_elem);
  interpolate_rept_spline(lnk.n_elem, lnk.memptr(), lnp.memptr(),
                          lnk_out.n_elem, lnk_out.memptr(), value.memptr());
  arma::vec out = arma::exp(value);
  if (!out.is_finite() || arma::any(out <= 0.0)) {
    throw std::invalid_argument(
        "REPT interpolated power must be positive and finite");
  }
  return out;
}

// prepare_rept_interface: everything the projection needs at one
// cosmology. Contract in rept_interface.hpp; this note maps the grids.
//
// Six k grids, all in h/Mpc:
//
//   k_density = axis of the installed linear spectra (cosmology.lnPL)
//   kfilter   = BAO filter grid, filter_count log nodes in [1e-7, 100]
//   knorm     = sigma8 FFT grid, norm_count log nodes in [1e-7, 100]
//   kin       = intermediate input grid, input_count log nodes from
//               min(5e-4, k_low/2, data.k[0]) to max(1, 2 k_high, last
//               data.k)
//   kloop     = FFTLog loop grid, loop_count log nodes in [1e-4, 1e3]
//   data.k    = true-k table: nobs log nodes between the first and last
//               requested k, plus AP margin cells on each side
//
// Per tracer redshift:
//   1. P_cb on k_density;
//   2. the BAO filter on kfilter (the smooth power);
//   3. full, smooth and velocity power on kin;
//   4. pcb, smooth and f(k) on data.k;
//   5. sigma8 and fsigma8 on knorm.
//
// At the first (anchor) redshift only: continue both spectra to kloop and
// data.k, then run pt_rept_moments.
ReptAnchor prepare_rept_interface(
    const arma::vec& redshifts,    // tracer redshifts; first anchors the loop calculation
    const arma::vec& k_velocity_h, // velocity-power k grid [h/Mpc]
    const arma::mat& p_velocity,   // velocity power [redshift,k], (Mpc/h)^3
    const arma::vec& k_observed_h, // observed survey k grid [h/Mpc]
    double spectral_index,         // scalar spectral index n_s
    double rdrag_mpc,              // drag sound horizon [Mpc]
    double min_dilation,           // smallest tracer Alcock-Paczynski dilation
    double max_dilation            // largest tracer Alcock-Paczynski dilation
  )
{
  // Validation of the inputs; each failure throws.
  if (!cosmology.lnPL || !cosmology.lnPL_cb || cosmology.lnPL_nk < 4
      || cosmology.lnPL_nz < 2) {
    throw std::logic_error(
        "Install the shared total and cb spectra before REPT");
  }
  if (!std::isfinite(min_dilation) || !std::isfinite(max_dilation) ||
      min_dilation <= 0. || max_dilation <= 0. ||
      min_dilation > max_dilation) {
    throw std::invalid_argument(
        "REPT requires finite positive AP dilation bounds in order");
  }

  // Tracer redshifts, and the parameters of the BAO filter.
  const double h = cosmology.h0;
  const double omega_cb = cosmology.Omega_m - cosmology.Omega_nu;
  const double omega_b = cosmology.Omega_b;
  const arma::uword nz = redshifts.n_elem;
  if (0 == nz || !redshifts.is_finite() ||
      !redshifts.is_sorted("strictascend") || redshifts[0] < 0.) {
    throw std::invalid_argument(
        "REPT requires nonnegative, strictly increasing tracer redshifts");
  }
  if (!std::isfinite(spectral_index) || !std::isfinite(rdrag_mpc) ||
      !(rdrag_mpc > 0.)) {
    throw std::invalid_argument(
        "REPT requires a finite spectral index and positive sound horizon");
  }
  if (!std::isfinite(h) || !std::isfinite(omega_cb) ||
      !std::isfinite(omega_b) ||
      !(h > 0. && omega_b > 0. && omega_cb > omega_b)) {
    throw std::invalid_argument(
        "REPT requires positive h and physical baryon and cb densities");
  }

  // Observed and velocity k: positive and strictly increasing, with one
  // velocity spectrum per tracer.
  if (k_observed_h.n_elem < 2 || !k_observed_h.is_finite() ||
      !(k_observed_h[0] > 0.) ||
      !k_observed_h.is_sorted("strictascend")) {
    throw std::invalid_argument(
        "REPT requires at least two increasing positive observed k nodes");
  }
  if (k_velocity_h.n_elem < 4 || !k_velocity_h.is_finite() ||
      !(k_velocity_h[0] > 0.) ||
      !k_velocity_h.is_sorted("strictascend")) {
    throw std::invalid_argument(
        "REPT requires at least four increasing positive velocity k nodes");
  }
  if (p_velocity.n_cols != k_velocity_h.n_elem ||
      p_velocity.n_rows != nz) {
    throw std::invalid_argument(
        "REPT requires velocity power with shape [nz, nk_velocity]");
  }
  const arma::vec observed_lnk = arma::log(k_observed_h);
  const arma::vec velocity_lnk = arma::log(k_velocity_h);
  if (!observed_lnk.is_finite() ||
      !observed_lnk.is_sorted("strictascend")) {
    throw std::invalid_argument("REPT requires distinct observed log k nodes");
  }
  if (!velocity_lnk.is_finite() ||
      !velocity_lnk.is_sorted("strictascend")) {
    throw std::invalid_argument("REPT requires distinct velocity log k nodes");
  }
  // Both installed matter spectra share the log10(k) and z axes. Read
  // P_cb through the same core function used by the other Cocoa projects.
  //
  // PHYSICAL DERIVATION & LOGIC FLOW
  //
  // Reconstruct cold density power on the provider axis. The filter
  // separates acoustic oscillations, the velocity ratio sets growth,
  // and only the first tracer supplies the one-loop anchor.
  const double cutoff_h_mpc = 20.;  // Gaussian regulator [h/Mpc]
  const double bao_mpc_h = 110.;    // displacement separation [Mpc/h]
  const int density_count = cosmology.lnPL_nk;
  const int nzgrid = cosmology.lnPL_nz;
  const double* zgrid = cosmology.lnPL[density_count];
  if (redshifts[0] < zgrid[0] || redshifts[nz - 1] > zgrid[nzgrid - 1]) {
    throw std::invalid_argument(
        "REPT tracer redshift outside installed density grid");
  }
  arma::vec k_density(density_count);
  for (int i = 0; i < density_count; i++) {
    k_density[i] = std::pow(10., cosmology.lnPL[i][nzgrid]);
  }
  const arma::vec density_lnk = arma::log(k_density);
  if (!k_density.is_finite() || !(k_density[0] > 0.0) ||
      !density_lnk.is_sorted("strictascend")) {
    throw std::invalid_argument("REPT density log k nodes must be distinct");
  }
  const int filter_count = get_pk_smooth_size();
  const int norm_count = get_pk_norm_size();
  const int input_count = get_pk_input_size();
  const int loop_count = get_pk_loop_size();
  const int nobs = get_pk_table_size();
  // Use the fixed fiducial k limits of the release for the filter and
  // top-hat. The intermediate power grid covers the release band and a
  // margin for remapping the observed modes under an AP distortion.
  const arma::vec kfilter = log_grid(filter_kmin, filter_kmax, filter_count);
  const arma::vec knorm = log_grid(filter_kmin, filter_kmax, norm_count);
  const double low = k_observed_h[0];
  const double high = k_observed_h[k_observed_h.n_elem - 1];
  const arma::vec kloop = log_grid(loop_kmin, loop_kmax, loop_count);
  const arma::vec kunit = {growth_pivot};
  const double units = std::pow(cosmology.coverH0, 3);
  ReptAnchor data;

  arma::vec observed = log_grid(low, high, nobs);
  const double step = (std::log(high) - std::log(low)) / (nobs - 1);
  // A cubic extrapolated over many fine cells amplifies tiny changes in
  // the tabulated loop moments. Extend true k one cell beyond every AP
  // query and retain the original observed grid for projection.
  //
  // The AP map k = k_o stretch/q_perp puts the true k between
  // k_o/max_dilation and k_o/min_dilation. So the table needs
  // ln(max_dilation)/step cells below the observed grid and
  // -ln(min_dilation)/step above it, each rounded up plus one.
  const double left = max_dilation > 1.
      ? std::ceil(std::log(max_dilation) / step) + 1. : 0.;
  const double right = min_dilation < 1.
      ? std::ceil(-std::log(min_dilation) / step) + 1. : 0.;
  if (!(left + right <= max_grid - nobs)) {
    throw std::invalid_argument("REPT AP grid exceeds the table size limit");
  }
  data.first_observed = static_cast<int>(left);
  data.n_observed = nobs;
  const int true_count = nobs + data.first_observed + static_cast<int>(right);
  data.k.set_size(true_count);
  data.k.subvec(data.first_observed, data.first_observed + nobs - 1) = observed;
  for (int j = 1; j <= data.first_observed; j++) {
    data.k[data.first_observed - j] = low * std::exp(-j * step);
  }
  for (int j = 1; j <= static_cast<int>(right); j++) {
    data.k[data.first_observed + nobs - 1 + j] = high * std::exp(j * step);
  }
  // A Bessel order can shift the FFTLog output by up to two cells.
  // Keep those last two nodes available for the interpolation back to k.
  if (data.k[0] < kloop[0] ||
      data.k[true_count - 1] > kloop[loop_count - 3]) {
    throw std::invalid_argument("REPT AP grid exceeds the FFTLog domain");
  }
  // std::min({...}) and std::max({...}) take an initializer list and
  // return its smallest and largest element
  const arma::vec kin =
      log_grid(std::min({input_kmin, low / 2, data.k[0]}),
               std::max({growth_pivot, 2 * high, data.k[true_count - 1]}),
               input_count);

  data.pcb.set_size(true_count, nz);
  data.smooth.set_size(true_count, nz);
  data.growth_rate.set_size(true_count, nz);
  data.growth_squared.set_size(nz);
  data.sigma8.set_size(nz);
  data.fsigma8.set_size(nz);

  for (arma::uword iz = 0; iz < nz; iz++) {
    // p_lin_cb works in units of c/H0: convert k (h/Mpc) with coverH0
    // and the power back to (Mpc/h)^3 with coverH0^3.
    const double a = 1. / (1. + redshifts[iz]);
    arma::vec density(density_count);
    for (int i = 0; i < density_count; i++) {
      density[i] = p_lin_cb(k_density[i] * cosmology.coverH0, a) * units;
    }
    // The release combines CDM and baryon velocity transfer functions
    // before interpolating their auto spectrum. That P_theta_theta is the
    // input here; all raw spectra are expressed in (Mpc/h)^3.
    const arma::vec velocity = p_velocity.row(iz).t();

    // BAO filter: the smooth (no-wiggle) power on kfilter.
    const arma::vec filter_power = log_power(k_density, density, kfilter, true);
    arma::vec smooth(filter_count);
    peakaverage_rept(filter_count, kfilter.memptr(), filter_power.memptr(), h,
                     omega_cb, omega_b, spectral_index, rdrag_mpc,
                     smooth.memptr());

    // Full, smooth and velocity power on kin, then on the true-k table:
    // f(k) = sqrt(P_theta/P_cb), and P_cb at k_* for D^2.
    const arma::vec smooth_input = log_power(kfilter, smooth, kin, true);
    const arma::vec full_input = log_power(k_density, density, kin, true);
    const arma::vec velocity_input =
        log_power(k_velocity_h, velocity, kin, true);
    data.pcb.col(iz) = log_power(kin, full_input, data.k, false);
    data.smooth.col(iz) = log_power(kin, smooth_input, data.k, false);
    data.growth_rate.col(iz) = arma::sqrt(
        log_power(kin, velocity_input, data.k, false) / data.pcb.col(iz));
    data.growth_squared[iz] = log_power(kin, full_input, kunit, false)[0];

    // sigma8 and fsigma8 on knorm. With equal sizes the two grids are the
    // same (shared endpoints), so the filter-grid power is reused.
    const arma::vec norm_density =
        (norm_count == filter_count)
            ? filter_power
            : log_power(k_density, density, knorm, true);
    const arma::vec norm_velocity =
        log_power(k_velocity_h, velocity, knorm, true);
    data.sigma8[iz] = sigma8_rept(norm_count, norm_density.memptr());
    data.fsigma8[iz] = sigma8_rept(norm_count, norm_velocity.memptr());

    if (0 == iz) {
      // EPT uses a natural P(ln k) spline for the exterior tree subtraction
      // and loop continuation. Projection uses the separate log-log cubic.
      arma::vec full_loop(loop_count);
      arma::vec smooth_loop(loop_count);
      arma::vec full_tree(true_count);
      arma::vec smooth_tree(true_count);

      // Both spectra continued to the loop grid and to the true-k table.
      continue_rept_power(input_count, kin.memptr(), full_input.memptr(),
                          loop_count, kloop.memptr(), full_loop.memptr());
      continue_rept_power(input_count, kin.memptr(), smooth_input.memptr(),
                          loop_count, kloop.memptr(), smooth_loop.memptr());
      continue_rept_power(input_count, kin.memptr(), full_input.memptr(),
                          true_count, data.k.memptr(), full_tree.memptr());
      continue_rept_power(input_count, kin.memptr(), smooth_input.memptr(),
                          true_count, data.k.memptr(), smooth_tree.memptr());

      // Loop moments of the full and smooth power at every true k.
      data.full_moments.set_size(true_count, REPT_LOOP_MOMENTS);
      data.smooth_moments.set_size(true_count, REPT_LOOP_MOMENTS);
      pt_rept_moments(loop_count, kloop[0], kloop[loop_count - 1],
                      full_loop.memptr(), smooth_loop.memptr(), true_count,
                      data.k.memptr(), full_tree.memptr(), smooth_tree.memptr(),
                      cutoff_h_mpc, bao_mpc_h, data.full_moments.memptr(),
                      data.smooth_moments.memptr(), &data.displacement);
    }
  }
  // One-loop moments evolve with D^4 and the BAO displacement with D^2.
  // The release defines D^2 by P_cb(k=1,z) relative to the first tracer.
  data.growth_squared /= data.growth_squared[0];
  return data;
}

// rept_power_templates_interface: contract in rept_interface.hpp. Prepare
// once with AP margins wide enough for every tracer's (qparallel, qperp),
// then project each tracer with its own pair. The angular rule has
// get_pk_mu_order() nodes, so nmu is half of it.
std::tuple<arma::cube, arma::vec, arma::vec>
rept_power_templates_interface(const arma::vec& redshifts,
                               const arma::vec& k_velocity_h,
                               const arma::mat& p_velocity,
                               const arma::vec& k_observed_h,
                               const arma::vec& qparallel,
                               const arma::vec& qperp,
                               double spectral_index,
                               double rdrag_mpc)
{
  const arma::uword nz = redshifts.n_elem;
  if (!nz || qparallel.n_elem != nz || qperp.n_elem != nz ||
      !qparallel.is_finite() || !qperp.is_finite() ||
      arma::any(qparallel <= 0.) || arma::any(qperp <= 0.)) {
    throw std::invalid_argument(
        "REPT requires one positive AP pair per tracer");
  }

  ReptAnchor data = prepare_rept_interface(redshifts, k_velocity_h, p_velocity,
                                     k_observed_h, spectral_index, rdrag_mpc,
                                     std::min(qparallel.min(), qperp.min()),
                                     std::max(qparallel.max(), qperp.max()));
  arma::cube poles(k_observed_h.n_elem, REPT_POWER_COLUMNS,
                   REPT_MULTIPOLES * nz);

  for (arma::uword iz = 0; iz < nz; iz++) {
    multipoles_rept_grid(
        data.k.n_elem, data.k.memptr(), data.full_moments.memptr(),
        data.smooth_moments.memptr(), data.pcb.colptr(iz),
        data.smooth.colptr(iz), data.growth_rate.colptr(iz),
        data.growth_squared[iz], data.displacement, qparallel[iz], qperp[iz],
        get_pk_mu_order() / 2, k_observed_h.n_elem, k_observed_h.memptr(),
        poles.slice_memptr(3 * iz), data.first_observed, data.n_observed);
  }
  return {
      std::move(poles),
      std::move(data.sigma8),
      std::move(data.fsigma8)
  };
}

} // namespace cosmolike_interface
