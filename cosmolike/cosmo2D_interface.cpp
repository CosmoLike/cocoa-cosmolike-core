#include "cosmolike/basics_interface.hpp"
#include "cosmolike/cosmo2D_interface.hpp"

#include "cosmolike/structs.h"

#include <cmath>
#include <utility>

using namespace std::literals;
using spdlog::debug;
using spdlog::critical;

namespace cosmolike_interface
{
// ---------------------------------------------------------------------------
// Set Ntable.LMAX, the highest multipole of the 2D projection tables, and
// bump Ntable.random so every table keyed on it rebuilds.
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
  if (lmax <= 0) {
    critical("{}: lmax = {} must be > 0", fname, lmax);
    exit(1);
  }
  Ntable.LMAX = lmax;
  Ntable.random = RandomNumber::get_instance().get(); // update cache
  debug("{}: {}", fname, errends);
  return;
}

// ---------------------------------------------------------------------------
// Set the internal coarse ell grid of the Limber C_l tables.
//
// The C_ss, C_gs, C_gk and C_ks tables keep Ntable.N_ell[NODES_DENSE] nodes
// with
// linear interpolation (the real-space Legendre sums interpolate
// ~100k multipoles through the vectorized gather fill), but their
// construction cost is N_ell x N_pairs Limber quadratures. Those
// spectra are smooth in ln l, so the exact quadrature runs on this
// coarse grid and a cubic spline upsamples to the unchanged N_ell
// nodes at cache-build time. The same knob coarsens the ell axis of
// the dC_X/dlnk scale-cut tables (their ln k axis has its own knob,
// init_ntable_dcx_dlnk_nlnk_internal). 0 disables the trick (exact
// quadrature at every node): the A/B switch for validation. Galaxy
// clustering never uses it (BAO wiggles; see C_gg_tomo_limber).
//
// init_accuracy_boost (the catch-all) also scales this knob, from a
// baseline captured at its first call after initial_setup; calling
// this setter afterwards overwrites the boosted value.
//
// Cache invalidation:
// bumps Ntable.random so every table rebuilds.
//
// Parameters:
// nell_internal - coarse node count (4 <= n <= Ntable.N_ell[NODES_DENSE]),
// or 0
//                   for exact
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void init_ntable_ell_internal(const int nell_internal) {
  static constexpr std::string_view fname = "init_ntable_ell_internal"sv;
  debug("{}: {}", fname, errbegins);
  if (nell_internal != 0 &&
      (nell_internal < 4 ||
       nell_internal > Ntable.N_ell[NODES_DENSE])) [[unlikely]] {
    critical("{}: nell_internal = {} not 0 and outside [4, {}]",
             fname, nell_internal, Ntable.N_ell[NODES_DENSE]);
    exit(1);
  }
  Ntable.N_ell[NODES_COARSE] = nell_internal;
  Ntable.random = RandomNumber::get_instance().get(); // update cache
  debug("{}: {}", fname, errends);
  return;
}

// ---------------------------------------------------------------------------
// Set the internal coarse ln k grid of the dC_X/dlnk scale-cut tables.
//
// The (ln k, ln l) tables in cosmo2D_scuts.c cost one exact
// single-node Limber evaluation per entry. When a coarse axis is
// active, the exact evaluations run on the coarse nodes and a
// tensor-product bicubic (spline2d_upsample_uniform, basics.c) fills
// the unchanged dense table. This knob coarsens the ln k axis; the
// ell axis follows Ntable.N_ell[NODES_COARSE]. The ln k direction carries
// the BAO wiggles of P(k); the default (128 of the 256-node grid)
// keeps the measured response error at or below what the retired
// fixed quadrature imposed (max |dRF| 5.9e-3, medians ~1e-6) at
// twice the refill speed. 0 = exact: the A/B switch.
//
// init_accuracy_boost (the catch-all) also scales this knob, from a
// baseline captured at its first call after initial_setup; calling
// this setter afterwards overwrites the boosted value.
//
// Cache invalidation:
// bumps Ntable.random so every table rebuilds.
//
// Parameters:
//   nlnk_internal - coarse ln k node count
// (4 <= n <= Ntable.dCX_dlnk_nlnk[NODES_DENSE]), or 0 for exact
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void init_ntable_dcx_dlnk_nlnk_internal(const int nlnk_internal) {
  static constexpr std::string_view fname =
      "init_ntable_dcx_dlnk_nlnk_internal"sv;
  debug("{}: {}", fname, errbegins);
  if (nlnk_internal != 0 &&
      (nlnk_internal < 4 ||
       nlnk_internal > Ntable.dCX_dlnk_nlnk[NODES_DENSE])) [[unlikely]] {
    critical("{}: nlnk_internal = {} not 0 and outside [4, {}]",
             fname, nlnk_internal, Ntable.dCX_dlnk_nlnk[NODES_DENSE]);
    exit(1);
  }
  Ntable.dCX_dlnk_nlnk[NODES_COARSE] = nlnk_internal;
  Ntable.random = RandomNumber::get_instance().get(); // update cache
  debug("{}: {}", fname, errends);
  return;
}

// ---------------------------------------------------------------------------
// Choose the galaxy-galaxy lensing C_l^gs computation, writing
// like.adopt_limber[LIMBER_GS]: 1 = Limber at every multipole (the default);
// 0 =
// the non-Limber C_gs_tomo below limits.LMAX_NOLIMBER, in gamma_t
// (w_gammat_tomo) and in the Fourier-space data vectors (C_gs_tomo_ells).
// Likelihood yaml key: adopt_limber_gs. Example: adopt_limber_gs: 0 in
// combo_3x2pt.yaml -> the likelihood calls init_adopt_limber_gs(0) and the
// next data vector uses the non-Limber path. No cache key is bumped here:
// w_gammat_tomo keys its cache on the flag itself.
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
  if (adopt_limber_gs != 0 && adopt_limber_gs != 1) {
    critical("{}: invalid adopt_limber_gs = {}", fname, adopt_limber_gs);
    exit(1);
  }
  like.adopt_limber[LIMBER_GS] = adopt_limber_gs;
  debug("{}: {}", fname, errends);
  return;
}

// ---------------------------------------------------------------------------
// Choose the galaxy clustering C_l^gg computation, writing
// like.adopt_limber[LIMBER_GG]: 0 = the non-Limber C_cl_tomo below
// limits.LMAX_NOLIMBER (the default here and in every likelihood), in
// w(theta) (w_gg_tomo) and in the Fourier-space data vectors
// (C_gg_tomo_ells); 1 = Limber at every multipole. Likelihood yaml
// key: adopt_limber_gg. Example: adopt_limber_gg: 1 in combo_3x2pt.yaml of
// lsst_y1 -> the likelihood calls init_adopt_limber_gg(1) and the next
// data vector uses Limber w(theta). No cache key is bumped here: w_gg_tomo
// keys its cache on the flag itself.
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
  if (adopt_limber_gg != 0 && adopt_limber_gg != 1) {
    critical("{}: invalid adopt_limber_gg = {}", fname, adopt_limber_gg);
    exit(1);
  }
  like.adopt_limber[LIMBER_GG] = adopt_limber_gg;
  debug("{}: {}", fname, errends);
  return;
}

static struct {
  int ell_dense;
  int ell_coarse;
  int dcdlnk_dense;
  int dcdlnk_coarse;
} angular_base = {};

// Check the probe factors before writing the angular grids or orders.
void apply_cosmo2D_accuracy_boost(
    const double accuracy_boost,
    const int integration_accuracy,
    const double integration_accuracy_ss,
    const double integration_accuracy_gs,
    const double integration_accuracy_gg
  )
{
  static constexpr std::string_view fname = "init_accuracy_boost"sv;
  // Each probe factor paired with its yaml name, so one loop can check
  // each one and name the bad one in the error message.
  const std::pair<std::string_view, double> probe_factors[] = {
    {"integration_accuracy_ss"sv, integration_accuracy_ss},
    {"integration_accuracy_gs"sv, integration_accuracy_gs},
    {"integration_accuracy_gg"sv, integration_accuracy_gg},
  };
  for (const auto& [name, factor] : probe_factors) {
    if (!std::isfinite(factor) || factor <= 0.0) {
      critical("{}: {} = {} must be finite and positive", fname, name, factor);
      exit(1);
    }
  }

  if (0 == angular_base.ell_dense) {
    angular_base.ell_dense = Ntable.N_ell[NODES_DENSE];
  }
  Ntable.N_ell[NODES_DENSE] =
      static_cast<int>(std::ceil(angular_base.ell_dense*accuracy_boost));

  if (0 == angular_base.dcdlnk_dense) {
    angular_base.dcdlnk_dense = Ntable.dCX_dlnk_nlnk[NODES_DENSE];
  }
  Ntable.dCX_dlnk_nlnk[NODES_DENSE] =
      static_cast<int>(std::ceil(angular_base.dcdlnk_dense*accuracy_boost));

  if (0 == angular_base.ell_coarse) {
    angular_base.ell_coarse = Ntable.N_ell[NODES_COARSE];
  }
  Ntable.N_ell[NODES_COARSE] =
      static_cast<int>(std::ceil(angular_base.ell_coarse*accuracy_boost));

  if (0 == angular_base.dcdlnk_coarse) {
    angular_base.dcdlnk_coarse = Ntable.dCX_dlnk_nlnk[NODES_COARSE];
  }
  Ntable.dCX_dlnk_nlnk[NODES_COARSE] =
      static_cast<int>(std::ceil(angular_base.dcdlnk_coarse*accuracy_boost));

  Ntable.high_def_integration = int(integration_accuracy);
  Ntable.integration_accuracy_ss = integration_accuracy_ss;
  Ntable.integration_accuracy_gs = integration_accuracy_gs;
  Ntable.integration_accuracy_gg = integration_accuracy_gg;
}

void reset_cosmo2D_accuracy_baseline()
{
  angular_base = {};
}

} // namespace cosmolike_interface
