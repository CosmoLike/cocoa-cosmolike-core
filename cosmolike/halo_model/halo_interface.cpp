#include "cosmolike/basics_interface.hpp"
#include "cosmolike/halo_model/halo_interface.hpp"
#include "cosmolike/structs.h"

#include <cmath>
#include <cstdlib>

using namespace std::literals;
using spdlog::critical;
using spdlog::debug;

namespace cosmolike_interface
{
// ---------------------------------------------------------------------------
// Set Ntable.N_M[NODES_COARSE], the coarse mass-grid knob of the
// sigma^2(M) halo-model table (0 = exact on every dense node).
//
// No code reads this value: sigma2_fields_build (cosmo3D.c) computes
// sigma^2(M, a) by FFTLog and tabulates it at the ln M spacing set by
// Ntable.N_M[NODES_DENSE], so the setting changes no table value (the
// Ntable.random bump below still forces a rebuild). The setter only
// validates and stores it.
//
// init_accuracy_boost (the catch-all) also scales this knob, from a
// baseline captured at its first call after initial_setup; calling
// this setter afterwards overwrites the boosted value.
//
// Cache invalidation:
// bumps Ntable.random so every table rebuilds.
//
// Parameters:
//   nm_internal - coarse node count (4 <= n <= Ntable.N_M[NODES_DENSE]),
//                 or 0 for exact
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void init_ntable_nm_internal(const int nm_internal) {
  static constexpr std::string_view fname = "init_ntable_nm_internal"sv;
  debug("{}: {}", fname, errbegins);
  if (nm_internal != 0 &&
      (nm_internal < 4 || nm_internal > Ntable.N_M[NODES_DENSE])) [[unlikely]] {
    critical("{}: nm_internal = {} not 0 and outside [4, {}]",
             fname, nm_internal, Ntable.N_M[NODES_DENSE]);
    exit(1);
  }
  Ntable.N_M[NODES_COARSE] = nm_internal;
  Ntable.random = RandomNumber::get_instance().get(); // update cache
  debug("{}: {}", fname, errends);
  return;
}

// ---------------------------------------------------------------------------
// Highest multipole of the halo-model IA satellite-alignment profile
// (halo_ia.c ia_tables; Fortuna et al. 2021 use l <= 6): 2, 4 or 6.
//
// Cache invalidation:
// redraws Ntable.random, so every Ntable-keyed table rebuilds.
//
// Parameters:
//   halo_ia_lmax - 2, 4 or 6 (anything else: critical() + exit(1))
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void init_ntable_halo_ia_lmax(const int halo_ia_lmax) {
  static constexpr std::string_view fname = "init_ntable_halo_ia_lmax"sv;
  debug("{}: {}", fname, errbegins);
  if (halo_ia_lmax != 2 && halo_ia_lmax != 4 && halo_ia_lmax != 6) {
    critical("{}: halo_ia_lmax = {} (allowed: 2, 4, 6)", fname, halo_ia_lmax);
    exit(1);
  }
  Ntable.halo_ia_lmax = halo_ia_lmax;
  Ntable.random = RandomNumber::get_instance().get(); // update cache
  debug("{}: {}", fname, errends);
  return;
}

// ---------------------------------------------------------------------------
// The unboosted sizes of the six halo grids, captured by the first
// apply_halo_accuracy_boost after reset_halo_accuracy_baseline. A zero
// member is captured again at the next call.
// ---------------------------------------------------------------------------
static struct {
  int mass_coarse;
  int uks_lnc;
  int uks_lnz;
  int nfw;
  int na_lens;
  int ia_na;
} halo_base = {};

// ---------------------------------------------------------------------------
// Scale the six halo grids from the unboosted sizes of this setup:
// size = ceil(base * accuracy_boost). Scaling from the captured base, not
// from the current size, keeps repeated calls from compounding.
//
// The caller (the init_accuracy_boost binding of the project) validates
// the boost first (validate_accuracy_boost) and bumps Ntable.random last
// (finalize_accuracy_boost), so the tables rebuild once.
//
// Parameters:
//   accuracy_boost - finite, positive scale factor of the grid sizes
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void apply_halo_accuracy_boost(const double accuracy_boost)
{
  if (!std::isfinite(accuracy_boost) || accuracy_boost <= 0.0) {
    critical("Invalid accuracy boost {}", accuracy_boost);
    exit(1);
  }

  if (0 == halo_base.mass_coarse) {
    halo_base.mass_coarse = Ntable.N_M[NODES_COARSE];
  }
  Ntable.N_M[NODES_COARSE] =
      0 == halo_base.mass_coarse ? 0 :
      checked_grid_nodes(halo_base.mass_coarse*accuracy_boost, 4);

  if (0 == halo_base.uks_lnc) {
    halo_base.uks_lnc = Ntable.halo_uks_n[UKS_N_LNC];
  }
  Ntable.halo_uks_n[UKS_N_LNC] =
      checked_grid_nodes(halo_base.uks_lnc*accuracy_boost, 4);

  if (0 == halo_base.uks_lnz) {
    halo_base.uks_lnz = Ntable.halo_uks_n[UKS_N_LNZ];
  }
  Ntable.halo_uks_n[UKS_N_LNZ] =
      checked_grid_nodes(halo_base.uks_lnz*accuracy_boost, 4);

  if (0 == halo_base.nfw) {
    halo_base.nfw = Ntable.halo_nfw_n;
  }
  Ntable.halo_nfw_n =
      checked_grid_nodes(halo_base.nfw*accuracy_boost, 4);

  if (0 == halo_base.na_lens) {
    halo_base.na_lens = Ntable.halo_na_lens;
  }
  Ntable.halo_na_lens =
      checked_grid_nodes(halo_base.na_lens*accuracy_boost, 4);

  if (0 == halo_base.ia_na) {
    halo_base.ia_na = Ntable.halo_ia_na;
  }
  Ntable.halo_ia_na =
      checked_grid_nodes(halo_base.ia_na*accuracy_boost, 4);
}

// ---------------------------------------------------------------------------
// Forget the captured grid sizes. The initial_setup binding of the
// project calls it, so the next boost scales the sizes of the new setup.
// ---------------------------------------------------------------------------
void reset_halo_accuracy_baseline()
{
  halo_base = {};
}

} // namespace cosmolike_interface
