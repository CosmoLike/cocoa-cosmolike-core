#ifndef COSMOLIKE_DIMENSIONS_COV_HPP
#define COSMOLIKE_DIMENSIONS_COV_HPP
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <vector>
#include <spdlog/spdlog.h>
namespace cosmolike_interface {

// ---------------------------------------------------------------------------
// Input rules shared by the two routes into the covariance C code.
//
// - Production bindings (covariances/*_interface_cov.cpp) borrow the
//   caller's NumPy arrays: C reads that memory in place, with no copy.
// - Notebook bindings (covariances/*_wrapper_cov.cpp) first copy every
//   argument into an owning Armadillo container
//   (covariances/notebook_bindings_cov.hpp).
//
// Both routes hand a raw pointer and an element count to these helpers,
// so one rule serves both and the two routes cannot drift apart.
//
// Every helper stops the process (critical + exit) at the first invalid
// value, like the C routines. context, or name, says which function or
// dimension failed.
//
// The callers check rank and size first. require_angle_edges_cov and
// require_raw_mask_cov also rely on the callers' NaN and infinity scan
// (vector_cov on both routes); require_scale_edges_cov and
// require_finite_shift_cov test finiteness themselves.
// ---------------------------------------------------------------------------

// Gauss-Legendre sizes that the C kernels accept: GSL stores the rules
// through 1024 nodes and generates 2048-8192 when the descriptor is
// allocated. 64 serves low-level tests; the others form the public
// accuracy ladder.
inline void require_quadrature_cov(
    const int nquad,    // quadrature node count
    const char* context // diagnostic context for invalid input
  )
{
  if (64 != nquad && 96 != nquad && 128 != nquad && 256 != nquad &&
      512 != nquad && 1024 != nquad && 2048 != nquad &&
      4096 != nquad && 8192 != nquad) {
    spdlog::critical("{}: unsupported quadrature rule", context);
    std::exit(1);
  }
}

// Angular-bin edges in radians: at least two, the first >= 0 and the
// last <= pi (the separations possible on the sphere), strictly
// increasing so that every bin has positive width.
inline void require_angle_edges_cov(
    const double* edges,    // angular-bin boundaries [radians]
    const std::size_t count // number of entries in the input array
  )
{
  if (count < 2 || edges[0] < 0.0 || edges[count-1] > M_PI) {
    spdlog::critical("angles_cov: need at least two angle edges inside [0,pi]");
    std::exit(1);
  }
  for (std::size_t edge=1; edge<count; edge++) {
    if (edges[edge] <= edges[edge-1]) {
      spdlog::critical("angles_cov: angle edges must increase strictly");
      std::exit(1);
    }
  }
}

// Scale-factor edges of the radial Gauss-Legendre panels: at least two
// nodes, finite, inside (0,1), strictly increasing, and the first one
// at or above a_min, the earliest scale factor of the core tables.
// Each pair of neighbors is one panel of positive width between the far
// boundary and the observer at a = 1.
inline void require_scale_edges_cov(
    const double* edges,     // radial-panel scale-factor boundaries
    const std::size_t count, // number of entries in the input array
    const double a_min,      // earliest scale factor in core tables
    const char* context      // diagnostic context for invalid input
  )
{
  if (count < 2) {
    spdlog::critical("{}: a_edges needs at least two nodes", context);
    std::exit(1);
  }
  for (std::size_t edge=0; edge<count; edge++) {
    if (!std::isfinite(edges[edge]) || edges[edge] <= 0.0 ||
        edges[edge] >= 1.0 || (0 == edge && edges[edge] < a_min) ||
        (edge > 0 && edges[edge] <= edges[edge-1])) {
      spdlog::critical(
          "{}: a_edges must increase strictly inside (0,1)", context);
      std::exit(1);
    }
  }
}

// Base-10 log wavenumbers before a common shift: every shifted value
// log10k + shift must be finite. Two finite addends can still overflow
// to infinity, so the sum itself is tested.
inline void require_finite_shift_cov(
    const double* logk,      // base-10 log wavenumber nodes
    const std::size_t count, // number of entries in the input array
    const double shift,      // additive shift in log10 wavenumber
    const char* context      // diagnostic context for invalid input
  )
{
  for (std::size_t entry=0; entry<count; entry++) {
    if (!std::isfinite(logk[entry] + shift)) {
      spdlog::critical("{}: shifted log wavenumbers must be finite", context);
      std::exit(1);
    }
  }
}

// Raw angular power spectrum of the survey mask, mask_cl[ell] for
// ell = 0..count-1, and the footprint area in steradians.
//
// - The area lies in (0, 4 pi], at most the full sky.
// - Every C_ell is nonnegative, as a power spectrum must be.
// - The monopole is the raw one, C_0 = area^2/(4 pi), to a relative
//   1e-8 for rounding. A normalized spectrum, or one computed for
//   another area, fails this test.
//
// The negated test !(monopole > 0 && ...) also fails for a NaN ratio,
// and the monopole > 0 term rejects an area so small that area^2
// underflows to zero.
inline void require_raw_mask_cov(
    const double* mask,      // raw survey-mask angular power spectrum
    const std::size_t count, // number of entries in the input array
    const double area        // survey solid angle [sr]
  )
{
  if (0 == count ||
      !std::isfinite(area) ||
      area <= 0.0 ||
      area > 4.0*M_PI) {
    spdlog::critical("raw_mask_cov: area_sr must lie in (0,4*pi]");
    std::exit(1);
  }
  for (std::size_t ell=0; ell<count; ell++) {
    if (mask[ell] < 0.0) {
      spdlog::critical("raw_mask_cov: mask_cl must be nonnegative");
      std::exit(1);
    }
  }
  const double monopole = area*area/(4.0*M_PI);
  if (!(monopole > 0.0 && std::fabs(mask[0]/monopole-1.0) <= 1.e-8)) {
    spdlog::critical("raw_mask_cov: raw mask C0 must equal area_sr^2/(4*pi)");
    std::exit(1);
  }
}

// Uniform log-k mode coordinates are common to every pair sharing a
// separation. Validate the original grid before constructing those views.
inline std::vector < double> ratio_mode_logs_cov(
    const double* modes, int nk, const char* caller)
{
  std::vector < double> mode_log10k(nk);
  for (int mode = 0; mode < nk; mode++) {
    mode_log10k[mode] = std::log10(modes[mode]);
  }
  // Check the actual repeated K,Q values and the logarithmic axis before
  // interpreting pair j-i as a shared ratio. A rectangular or permuted
  // array may have the same size as the triangle but different physics.
  const double step = nk > 1 ? (mode_log10k[nk-1]-mode_log10k[0])/(nk-1) : 0.0;
  for (int mode = 1; mode < nk; mode++) {
    const double interval = mode_log10k[mode]-mode_log10k[mode-1];
    const double scale = std::fmax(1.0, std::fmax(std::fabs(mode_log10k[mode]),
                                               std::fabs(mode_log10k[mode-1])));
    const double tolerance = 1.e-12*std::fabs(step)
                            +8.0*std::numeric_limits < double>::epsilon()*scale;
    if (!(interval > 0.0) || std::fabs(interval-step) > tolerance) {
      spdlog::critical("{}: K,Q modes must increase uniformly in log k", caller);
      std::exit(1);
    }
  }

  return mode_log10k;
}

// Check canonical separations against one physical shell's mode axis.
inline void validate_ratio_modes_cov(
    const double* modes, int nk, const double* ratios, const char* caller)
{
  for (int mode = 0; mode < nk; mode++) {
    const double ratio = ratios[mode];
    const double expected = modes[mode]/modes[0];
    if (!std::isfinite(expected) || !(ratio >= 1.0)
        || (mode == 0 && ratio != 1.0)
        || (mode > 0 && ratio <= ratios[mode-1])
        || std::fabs(ratio/expected-1.0) > 1.e-11) {
      spdlog::critical("{}: canonical ratios disagree with the uniform log grid", caller);
      std::exit(1);
    }
  }
}

// Convert a NumPy or Armadillo count, or a product of counts formed in
// 64 bits, into the int that the C routines take. A value above INT_MAX
// would wrap to a wrong (often negative) size, so it stops the process.
inline int checked_count_cov(
    const std::uint64_t count, // count to narrow to a C int
    const char* name           // input name used in validation errors
  )
{
  if (count > INT_MAX) {
    spdlog::critical("{}: dimension exceeds int range", name);
    std::exit(1);
  }
  return static_cast<int>(count);
}
}
#endif
