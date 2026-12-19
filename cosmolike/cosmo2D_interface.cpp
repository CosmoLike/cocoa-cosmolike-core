#include "cosmolike/basics_interface.hpp"
#include "cosmolike/cosmo2D_interface.hpp"

#include "cosmolike/structs.h"

#include <climits>
#include <cmath>
#include <utility>

// "..."sv (std::literals) makes a std::string_view of a string literal,
// with no copy or allocation. [[unlikely]] (C++20) marks an error branch
// as rare: an optimizer hint that changes no result.
using namespace std::literals;
using spdlog::debug;
using spdlog::critical;

namespace cosmolike_interface
{
// ---------------------------------------------------------------------------
// Set Ntable.LMAX, the highest multipole of the 2D projection tables, and
// bump Ntable.random so every table keyed on it rebuilds.
//
// Validation, each failure critical() + exit(1): lmax above
// limits.LMIN_tab, at least limits.LMAX_NOLIMBER, at least the low-rank
// gg cap when that path is on (get_lowrank_DD_GG_lmax), and below
// INT_MAX (the Legendre recurrence reads lmax + 1).
//
// Parameters:
//   lmax - new Ntable.LMAX
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void init_ntable_lmax(const int lmax) {
  static constexpr std::string_view fname = "init_ntable_lmax"sv;
  debug("{}: {}", fname, errbegins);
  // Real-space tables store every multipole below the two projection
  // switches. The Legendre recurrence also needs the endpoint lmax + 1.
  if (lmax <= limits.LMIN_tab || lmax < limits.LMAX_NOLIMBER ||
      (get_use_lowrank_DD_GG() && lmax < get_lowrank_DD_GG_lmax()) ||
      lmax == INT_MAX) {
    critical("{}: lmax = {} outside the active projection range", fname, lmax);
    exit(1);
  }
  Ntable.LMAX = lmax;
  // A new stamp invalidates tables keyed by Ntable.random.
  Ntable.random = RandomNumber::get_instance().get();
  debug("{}: {}", fname, errends);
  return;
}

// ---------------------------------------------------------------------------
// Set the internal coarse ell grid of the Limber C_l tables.
//
// The C_ss, C_gs, C_gk and C_ks tables keep Ntable.N_ell[NODES_DENSE]
// nodes with linear interpolation (the real-space Legendre sums
// interpolate ~100k multipoles through the vectorized gather fill).
// Building them costs N_ell x N_pairs Limber quadratures.
//
// Those spectra are smooth in ln l, so the exact quadrature runs on this
// coarse grid, and a cubic spline upsamples to the unchanged N_ell nodes
// at cache-build time. The same knob coarsens the ell axis of the
// dC_X/dlnk scale-cut tables (their ln k axis has its own knob,
// init_ntable_dcx_dlnk_nlnk_internal).
//
// 0 disables the coarse grid (exact quadrature at every node): the A/B
// switch for validation. Galaxy clustering never uses it (BAO wiggles;
// see C_gg_tomo_limber).
//
// apply_cosmo2D_accuracy_boost (a step of the project's
// init_accuracy_boost binding) also scales this knob, from the value it
// finds at its first call after reset_Ntable_struct (initial_setup):
//   - a value set here before that first boost becomes the baseline;
//   - a value set after a boost applies until the next boost, which
//     scales the saved baseline again;
//   - a baseline of 0 stays 0 at every boost.
//
// Cache invalidation:
// bumps Ntable.random so every table rebuilds.
//
// Parameters:
//   nell_internal - coarse node count (4 <= n <= Ntable.N_ell[NODES_DENSE]),
//                   or 0 for exact
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void init_ntable_ell_internal(const int nell_internal) {
  static constexpr std::string_view fname = "init_ntable_ell_internal"sv;
  debug("{}: {}", fname, errbegins);
  if (0 != nell_internal &&
      (nell_internal < 4 ||
       nell_internal > Ntable.N_ell[NODES_DENSE])) [[unlikely]] {
    critical("{}: nell_internal = {} not 0 and outside [4, {}]",
             fname, nell_internal, Ntable.N_ell[NODES_DENSE]);
    exit(1);
  }
  Ntable.N_ell[NODES_COARSE] = nell_internal;
  // A new stamp invalidates tables keyed by Ntable.random.
  Ntable.random = RandomNumber::get_instance().get();
  debug("{}: {}", fname, errends);
  return;
}

// ---------------------------------------------------------------------------
// Set the internal coarse ln k grid of the dC_X/dlnk scale-cut tables.
//
// The (ln k, ln l) tables in cosmo2D_scuts.c cost one exact single-node
// Limber evaluation per entry. When a coarse axis is active, the exact
// evaluations run on the coarse nodes, and a tensor-product bicubic
// (spline2d_upsample_uniform, basics.c) fills the unchanged dense table.
//
// This knob coarsens the ln k axis; the ell axis follows
// Ntable.N_ell[NODES_COARSE]. The ln k direction carries the BAO wiggles
// of P(k). The default (structs.c) keeps 128 of the 256 dense nodes.
// 0 = exact quadrature at every node: the A/B switch.
//
// apply_cosmo2D_accuracy_boost also scales this knob, with the first-use
// rule of init_ntable_ell_internal: a value set before the first boost
// of a setup becomes the baseline, a value set after a boost applies
// until the next boost, and a baseline of 0 stays 0.
//
// Cache invalidation:
// bumps Ntable.random so every table rebuilds.
//
// Parameters:
//   nlnk_internal - coarse ln k node count
//                   (4 <= n <= Ntable.dCX_dlnk_nlnk[NODES_DENSE]), or 0
//                   for exact
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void init_ntable_dcx_dlnk_nlnk_internal(const int nlnk_internal) {
  static constexpr std::string_view fname =
      "init_ntable_dcx_dlnk_nlnk_internal"sv;
  debug("{}: {}", fname, errbegins);
  if (0 != nlnk_internal &&
      (nlnk_internal < 4 ||
       nlnk_internal > Ntable.dCX_dlnk_nlnk[NODES_DENSE])) [[unlikely]] {
    critical("{}: nlnk_internal = {} not 0 and outside [4, {}]",
             fname, nlnk_internal, Ntable.dCX_dlnk_nlnk[NODES_DENSE]);
    exit(1);
  }
  Ntable.dCX_dlnk_nlnk[NODES_COARSE] = nlnk_internal;
  // A new stamp invalidates tables keyed by Ntable.random.
  Ntable.random = RandomNumber::get_instance().get();
  debug("{}: {}", fname, errends);
  return;
}

// ---------------------------------------------------------------------------
// Choose the galaxy-galaxy lensing C_l^gs computation, writing
// like.adopt_limber[LIMBER_GS]:
//   - 1 = Limber at every multipole (the initial_setup default; each
//     likelihood passes its own default);
//   - 0 = the non-Limber C_gs_tomo below limits.LMAX_NOLIMBER, in gamma_t
//     (w_gammat_tomo) and in the Fourier-space data vectors
//     (C_gs_tomo_ells).
//
// Likelihood yaml key: adopt_limber_gs. Example: adopt_limber_gs: 0 in
// combo_3x2pt.yaml -> the likelihood calls init_adopt_limber_gs(0) and
// the next data vector uses the non-Limber path.
//
// No cache key is bumped here: w_gammat_tomo keys its cache on the flag.
//
// Validation: the value must be 0 or 1, else critical() + exit(1).
//
// Parameters:
//   adopt_limber_gs - 1 = Limber everywhere, 0 = non-Limber at low ell
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void init_adopt_limber_gs(const int adopt_limber_gs)
{
  static constexpr std::string_view fname = "init_adopt_limber_gs"sv;
  debug("{}: {}", fname, errbegins);
  if (0 != adopt_limber_gs && 1 != adopt_limber_gs) {
    critical("{}: invalid adopt_limber_gs = {}", fname, adopt_limber_gs);
    exit(1);
  }
  like.adopt_limber[LIMBER_GS] = adopt_limber_gs;
  debug("{}: {}", fname, errends);
  return;
}

// ---------------------------------------------------------------------------
// Choose the galaxy clustering C_l^gg computation, writing
// like.adopt_limber[LIMBER_GG]:
//   - 0 = the non-Limber C_cl_tomo below limits.LMAX_NOLIMBER (the
//     default here and in every likelihood), in w(theta) (w_gg_tomo) and
//     in the Fourier-space data vectors (C_gg_tomo_ells);
//   - 1 = Limber at every multipole.
//
// Likelihood yaml key: adopt_limber_gg. Example: setting
// adopt_limber_gg: 1 in combo_3x2pt.yaml of lsst_y1 makes the likelihood
// call init_adopt_limber_gg(1), and the next data vector uses Limber
// w(theta).
//
// No cache key is bumped here: w_gg_tomo keys its cache on the flag.
//
// Validation: the value must be 0 or 1, else critical() + exit(1).
//
// Parameters:
//   adopt_limber_gg - 0 = non-Limber at low ell, 1 = Limber everywhere
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void init_adopt_limber_gg(const int adopt_limber_gg)
{
  static constexpr std::string_view fname = "init_adopt_limber_gg"sv;
  debug("{}: {}", fname, errbegins);
  if (0 != adopt_limber_gg && 1 != adopt_limber_gg) {
    critical("{}: invalid adopt_limber_gg = {}", fname, adopt_limber_gg);
    exit(1);
  }
  like.adopt_limber[LIMBER_GG] = adopt_limber_gg;
  debug("{}: {}", fname, errends);
  return;
}

// ---------------------------------------------------------------------------
// Apply the accuracy boost to the angular projections: one step of the
// project's init_accuracy_boost binding, after validate_accuracy_boost.
//
// Writes:
//   - the four angular grids, each ceil(baseline * accuracy_boost),
//     which checked_grid_nodes requires to be at least 4 (else
//     critical() + exit(1)); a coarse grid whose baseline is 0 (exact
//     quadrature on every dense node) stays 0;
//   - Ntable.high_def_integration (the quadrature level) and the
//     per-probe node factors Ntable.integration_accuracy_ss, _gs, _gg.
//
// The baselines are the four grid sizes found at the first call after
// reset_Ntable_struct advances ntable_reset_epoch. Every later call of
// the same setup scales those, so repeated boosts never compound.
//
// Validation, each failure critical() + exit(1) before any grid is
// written:
//   - accuracy_boost finite and > 0;
//   - every probe factor finite, > 0 and at most INT_MAX/8192, so the
//     factor times the 8192-node cap of the quadrature ladders fits in
//     an int.
// The probe-factor errors name the Python binding (init_accuracy_boost).
//
// Cache invalidation:
// none here; the project binding draws a new Ntable.random after
// every apply_*_accuracy_boost step.
//
// Parameters:
//   accuracy_boost          - multiplier of the grid sizes (> 0, checked
//                             here and by validate_accuracy_boost)
//   integration_accuracy    - quadrature level (Ntable.high_def_integration)
//   integration_accuracy_ss - node factor of the shear-shear quadratures
//   integration_accuracy_gs - node factor of the galaxy-shear quadratures
//   integration_accuracy_gg - node factor of the clustering quadratures
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void apply_cosmo2D_accuracy_boost(
    const double accuracy_boost,          // global grid-size multiplier
    const int integration_accuracy,       // global quadrature order
    const double integration_accuracy_ss, // shear quadrature factor
    const double integration_accuracy_gs, // galaxy-shear quadrature factor
    const double integration_accuracy_gg  // galaxy-clustering quadrature factor
  )
{
  if (!std::isfinite(accuracy_boost) || accuracy_boost <= 0.0) {
    critical("Invalid accuracy boost {}", accuracy_boost);
    exit(1);
  }
  if (INT_MIN == integration_accuracy) {
    critical("integration_accuracy must exceed INT_MIN");
    exit(1);
  }

  static constexpr std::string_view fname = "init_accuracy_boost"sv;
  // Each probe factor paired with its yaml name, so one loop can check
  // each one and name the bad one in the error message.
  const std::pair<std::string_view, double> probe_factors[] = {
    {"integration_accuracy_ss"sv, integration_accuracy_ss},
    {"integration_accuracy_gs"sv, integration_accuracy_gs},
    {"integration_accuracy_gg"sv, integration_accuracy_gg},
  };
  // Structured binding: name and factor are the .first and .second of each
  // pair, bound by const reference (no copy).
  for (const auto& [name, factor] : probe_factors) {
    if (!std::isfinite(factor) || factor <= 0.0 ||
        factor > INT_MAX / 8192.0) {
      critical("{}: {} = {} must be finite and positive", fname, name, factor);
      exit(1);
    }
  }

  // A setup captures these sizes once, before scaling any of them: the
  // first call after reset_Ntable_struct finds a new ntable_reset_epoch.
  // Zero is a valid coarse-grid size (evaluate every dense node).
  static uint64_t seen_epoch = 0;
  static int base_ell_dense = 0;     // N_ell[NODES_DENSE]
  static int base_dcdlnk_dense = 0;  // dCX_dlnk_nlnk[NODES_DENSE]
  static int base_ell_coarse = 0;    // N_ell[NODES_COARSE]
  static int base_dcdlnk_coarse = 0; // dCX_dlnk_nlnk[NODES_COARSE]
  if (seen_epoch != ntable_reset_epoch) {
    base_ell_dense = Ntable.N_ell[NODES_DENSE];
    base_dcdlnk_dense = Ntable.dCX_dlnk_nlnk[NODES_DENSE];
    base_ell_coarse = Ntable.N_ell[NODES_COARSE];
    base_dcdlnk_coarse = Ntable.dCX_dlnk_nlnk[NODES_COARSE];
    seen_epoch = ntable_reset_epoch;
  }

  Ntable.N_ell[NODES_DENSE] =
      checked_grid_nodes(base_ell_dense*accuracy_boost, 4);

  Ntable.dCX_dlnk_nlnk[NODES_DENSE] =
      checked_grid_nodes(base_dcdlnk_dense*accuracy_boost, 4);

  Ntable.N_ell[NODES_COARSE] =
      0 == base_ell_coarse ? 0 :
      checked_grid_nodes(base_ell_coarse*accuracy_boost, 4);

  Ntable.dCX_dlnk_nlnk[NODES_COARSE] =
      0 == base_dcdlnk_coarse ? 0 :
      checked_grid_nodes(base_dcdlnk_coarse*accuracy_boost, 4);

  Ntable.high_def_integration = integration_accuracy;
  Ntable.integration_accuracy_ss = integration_accuracy_ss;
  Ntable.integration_accuracy_gs = integration_accuracy_gs;
  Ntable.integration_accuracy_gg = integration_accuracy_gg;
}

} // namespace cosmolike_interface
