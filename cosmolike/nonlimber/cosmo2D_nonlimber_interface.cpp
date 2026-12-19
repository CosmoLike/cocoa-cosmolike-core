#include "cosmolike/basics_interface.hpp"
#include "cosmolike/nonlimber/cosmo2D_nonlimber_interface.hpp"

#include "cosmolike/structs.h"
#include "cosmolike/nonlimber/cosmo2D_nonlimber.h"
#include "cosmolike/nonlimber/cosmo2D_nonlimber_svd.h"

#include <cmath>
#include <tuple>

using namespace std::literals;
using spdlog::debug;
using spdlog::critical;

namespace cosmolike_interface
{
// ---------------------------------------------------------------------------
// The unboosted NL_Nchi and the last global accuracy boost. Both
// apply_nonlimber_accuracy_boost (a step of the project's
// init_accuracy_boost binding) and init_nonlimber_accuracy_boost read
// them, so the same rule holds whichever of the two runs last.
//
// The baseline is captured once per setup, by the first of the two to
// run after reset_nonlimber_accuracy_baseline, before either has scaled
// NL_Nchi.
//
// Why the grid doubles. The non-Limber engines include both ends of
// their log chi grid, with dlnchi = log(chi_max/chi_min)/(NL_Nchi - 1).
// Only interval doubling nests the nodes: NL_Nchi - 1 = (baseline - 1)*m,
// with m a power of two.
//
// A rule like ceil(baseline * boost) moves every node at every boost.
// Two grids then differ in node placement as well as in resolution, and
// for thin lens bins that placement alone leaves a delta chi2 of order 1
// that more nodes do not remove.
//
// Nested refinement (the N_a scheme of set_n_a,
// redshift_spline_interface.cpp) makes a higher boost strictly tighten
// the same grid, for the FKEM paths and the low-rank engine alike. A
// combined factor at or below 1 keeps ceil(baseline * factor), as N_a
// does.
// ---------------------------------------------------------------------------
static int nl_nchi_base = 0;
static double nl_accuracy_boost = 1.0;

// ---------------------------------------------------------------------------
// Write Ntable.NL_Nchi from the baseline nl_nchi_base and the combined
// factor f = nl_accuracy_boost * Ntable.NL_Nchi_boost:
//   - f > 1: NL_Nchi - 1 = (baseline - 1) * m, with m = f rounded up to a
//     power of two (nested doubling, see above);
//   - f <= 1: NL_Nchi = ceil(baseline * f).
//
// Validation: m above 1024 gives critical() + exit(1).
//
// The callers capture the baseline before the call and own the cache
// key: init_nonlimber_accuracy_boost redraws Ntable.random, and
// apply_nonlimber_accuracy_boost leaves it to finalize_accuracy_boost.
//
// Parameters:
//   (none; reads the two statics above and Ntable.NL_Nchi_boost)
//
// Returns:
//   void
// ---------------------------------------------------------------------------
static void set_nl_nchi(void)
{
  const double factor = nl_accuracy_boost*Ntable.NL_Nchi_boost;
  if (factor > 1.0) {
    const double m = std::pow(2.0, std::ceil(std::log2(factor)));
    if (m > 1024.0) {
      critical("set_nl_nchi: the non-Limber chi-grid factor {} (the "
               "accuracy and non-Limber boosts, rounded up to a power of "
               "two) exceeds the cap 1024", m);
      exit(1);
    }
    Ntable.NL_Nchi = checked_grid_nodes((nl_nchi_base - 1.0)*m + 1, 32);
  }
  else {
    Ntable.NL_Nchi = checked_grid_nodes(nl_nchi_base*factor, 32);
  }
}

// ---------------------------------------------------------------------------
// The YAML key nonlimber_accuracyboost refines the FFTLog radial grid.
// For a combined boost above one, NL_Nchi - 1 = 511 * m on the default
// 512-point grid. Here m is accuracy_boost * nonlimber_boost rounded
// up to a power of two. See set_nl_nchi for the sub-unity rule.
//
// Why a separate knob. The non-Limber C_l (C_gs_tomo, C_cl_tomo and
// their Fourier-space versions) sample the radial kernels on a log chi
// grid over z = 0.002 to Ntable.NL_zmax (default 4.0, set by
// init_nonlimber_zmax).
//
// Narrow lens bins need a radial grid several times finer than the
// default, while broad photometric bins converge at the default. Raising
// the global accuracy boost would refine NL_Nchi too, together with every
// other table; this knob refines NL_Nchi alone.
//
// The accuracy boost stays global: it multiplies NL_Nchi on top of this
// factor.
//
// Cache invalidation:
// bumps Ntable.random.
//
// Validation: nonlimber_boost > 0, else critical() + exit(1).
//
// Parameters:
//   nonlimber_boost - NL_Nchi multiplier on top of the accuracy boost (> 0)
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void init_nonlimber_accuracy_boost(const double nonlimber_boost)
{
  static constexpr std::string_view fname = "init_nonlimber_accuracy_boost"sv;
  debug("{}: {}", fname, errbegins);
  if (!std::isfinite(nonlimber_boost) || !(nonlimber_boost > 0)) {
    critical("{}: invalid nonlimber_boost = {}", fname, nonlimber_boost);
    exit(1);
  }
  if (0 == nl_nchi_base) {
    nl_nchi_base = Ntable.NL_Nchi;
  }
  Ntable.NL_Nchi_boost = nonlimber_boost;
  set_nl_nchi();
  debug("{}: NL_Nchi = {}", fname, Ntable.NL_Nchi);
  Ntable.random = RandomNumber::get_instance().get(); // update cache
  debug("{}: {}", fname, errends);
  return;
}

// ---------------------------------------------------------------------------
// Apply the global accuracy boost to the non-Limber radial grid: one step
// of the project's init_accuracy_boost binding.
//
// Captures the NL_Nchi baseline on the first call after
// reset_nonlimber_accuracy_baseline, stores the boost, rewrites NL_Nchi
// through set_nl_nchi and stores Ntable.accuracy_boost.
//
// Cache invalidation:
// none here; finalize_accuracy_boost draws a new Ntable.random after
// every apply_*_accuracy_boost step.
//
// Parameters:
//   accuracy_boost - the global accuracy boost (finite and > 0, checked
//                    by validate_accuracy_boost)
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void apply_nonlimber_accuracy_boost(const double accuracy_boost)
{
  if (!std::isfinite(accuracy_boost) || accuracy_boost <= 0.0) {
    critical("Invalid accuracy boost {}", accuracy_boost);
    exit(1);
  }

  if (0 == nl_nchi_base) {
    nl_nchi_base = Ntable.NL_Nchi;
  }
  nl_accuracy_boost = accuracy_boost;
  set_nl_nchi();
  // Above one, this boost also tightens the early-exit tolerances in
  // nonlimber/cosmo2D_nonlimber.c. The final Ntable.random update invalidates
  // the real-space spectra computed with the previous tolerances.
  Ntable.accuracy_boost = accuracy_boost;
  debug("{}: NL_Nchi = {}", "init_accuracy_boost", Ntable.NL_Nchi);
}

// ---------------------------------------------------------------------------
// Forget the NL_Nchi baseline and the stored global boost (back to 1), so
// the next model captures its own baseline. The project's initial_setup
// binding calls it after initial_setup, whose reset_Ntable_struct
// (structs.c) restores NL_Nchi and NL_Nchi_boost themselves.
//
// Parameters:
//   (none)
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void reset_nonlimber_accuracy_baseline()
{
  nl_nchi_base = 0;
  nl_accuracy_boost = 1.0;
}

// ---------------------------------------------------------------------------
// Set the upper redshift of the non-Limber FFTLog distance grids.
// The lower endpoint stays at z = 0.002. Galaxy clustering, galaxy-galaxy
// lensing and cluster clustering read this same upper endpoint; the YAML
// key nonlimber_zmax selects it for each project. The reset default is 4.
//
// Extending the interval at fixed NL_Nchi changes the node spacing too.
// Test endpoint convergence and sampling convergence separately: this
// setting changes the interval, while init_nonlimber_accuracy_boost
// changes the node count. The global accuracy boost does not move either
// endpoint. A minimum of 4 prevents a smaller interval from silently
// cutting off the high-redshift kernels of the supplied source samples.
// A larger value is still a numerical choice that needs convergence tests.
//
// Cache invalidation:
// a changed endpoint redraws Ntable.random, rebuilding the radial grids,
// transforms and cached projected vectors, including the cluster paths.
// Call outside parallel regions, like the other numerical setters.
//
// Parameters:
//   zmax - dimensionless upper redshift, finite and >= 4
//
// Returns:
//   void; an invalid value stops initialization before changing state
// ---------------------------------------------------------------------------
void init_nonlimber_zmax(
    const double zmax // upper redshift of the non-Limber distance grid
  )
{
  static constexpr std::string_view fname = "init_nonlimber_zmax"sv;
  debug("{}: {}", fname, errbegins);
  if (!std::isfinite(zmax) ||
      zmax < 4.0 || 1.0/(1.0 + zmax) < limits.a_min) {
    critical("{}: zmax = {} must be >= 4.0 and within the distance grid", fname, zmax);
    exit(1);
  }
  if (Ntable.NL_zmax != zmax) {
    Ntable.NL_zmax = zmax;
    Ntable.random = RandomNumber::get_instance().get();
  }
  debug("{}: {}", fname, errends);
}

// ---------------------------------------------------------------------------
// Return Ntable.NL_zmax, the upper redshift of the non-Limber FFTLog
// distance grids: the value of the last init_nonlimber_zmax call, or the
// default 4 after initial_setup (reset_Ntable_struct, structs.c).
//
// Parameters:
//   (none)
//
// Returns:
//   the dimensionless upper redshift
// ---------------------------------------------------------------------------
double get_nonlimber_zmax()
{
  return Ntable.NL_zmax;
}

// ---------------------------------------------------------------------------
// Set limits.LMAX_NOLIMBER, the multipole cap of the FKEM non-Limber
// paths: below it C_gg is the FKEM split (autos, and the cross pairs of
// a survey that installs them) and C_gs too; above it both are Limber.
// The yaml key lmax_nonlimber of a likelihood that binds it; structs.c
// sets the default, 150. The low-rank gg engine has its own cap and
// ignores this one.
//
// Why settable: radial kernels much narrower than a photometric bin
// stay non-Limber far past the default, and comparing FKEM fairly with
// an engine of a higher cap needs both at the same cap.
//
// Memory: the FKEM twin with cross pairs stores one block of 16
// multipoles at a time, so its footprint does not grow with the cap.
// The standard gg and gs cores hold every multipole below the cap
// (rows x cap x NL_Nchi doubles): raise it with care elsewhere.
//
// Cache invalidation:
// bumps Ntable.random (the non-Limber arrays are sized by the cap).
//
// Validation: 32 <= lmax <= Ntable.LMAX, else critical() + exit(1).
//
// Parameters:
//   lmax - the new limits.LMAX_NOLIMBER
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void init_lmax_nonlimber(const int lmax)
{
  static constexpr std::string_view fname = "init_lmax_nonlimber"sv;
  debug("{}: {}", fname, errbegins);
  if (lmax < 32 || lmax > Ntable.LMAX) {
    critical("{}: invalid lmax = {} (range 32 .. Ntable.LMAX = {})",
             fname, lmax, Ntable.LMAX);
    exit(1);
  }
  limits.LMAX_NOLIMBER = lmax;
  Ntable.random = RandomNumber::get_instance().get(); // update cache
  debug("{}: {}", fname, errends);
  return;
}

// ---------------------------------------------------------------------------
// Set the early-exit tolerances of the non-Limber real-space C_l:
// Ntable.NL_tol_gg for w(theta) (w_gg_tomo: C_cl_tomo and
// C_cl_tomo_lowrank) and Ntable.NL_tol_gs for gamma_t (w_gammat_tomo:
// C_gs_tomo).
//
// After each block of 16 multipoles, a lens bin (gg) or a lens-source
// pair (gs) whose C_l at the block's last multipole agrees with the
// Limber C_l within the tolerance takes the Limber values from the next
// multipole up to the non-Limber cap.
//
// structs.c sets the defaults, 0.002 (gg) and 0.01 (gs); the likelihood
// yaml keys are nonlimber_tolerance_gg and nonlimber_tolerance_gs. The
// non-Limber cluster-cluster (w_cc_tomo) and cluster-galaxy (w_cg_tomo)
// projections of cluster_data_vector/cosmo2D_cluster.c read the gg
// setting as given, without the accuracy-boost division described below.
//
// The global accuracy boost AB (Ntable.accuracy_boost, stored by
// apply_nonlimber_accuracy_boost) refines these settings too: above
// AB = 1 the C_l use tolerance/(1 + 2 (AB - 1)), a third at AB = 2 and a
// fifth at AB = 3 (nonlimber_tolerance_gg and _gs,
// nonlimber/cosmo2D_nonlimber.c; get_nonlimber_tolerance returns the
// values in use). A setting of 0 stays 0 at every boost, and AB = 1 uses
// the settings unchanged.
//
// Why settable: the switch multipole is an integer that moves with the
// parameters, so a finite-difference derivative whose stencil points
// straddle a switch sees a step in the model, which a Fisher matrix
// reads as information. A tolerance of 0 removes the switch: every
// multipole below the cap is non-Limber. The Fourier-space entries
// (C_gg_tomo_ells, C_gs_tomo_ells) never take the early exit, so these
// values do not reach them.
//
// Cache invalidation:
// No table nonce changes here. w_gg_tomo and w_gammat_tomo key their
// caches on the scaled tolerances, and non-Limber w_cc_tomo and
// w_cg_tomo key theirs on the base gg tolerance. Returning a tolerance
// to its previous value restores the original vector bit for bit.
//
// Validation: both tolerances finite and >= 0, else critical() + exit(1).
//
// Parameters:
//   gg_tol - early-exit tolerance of the non-Limber w(theta) C_l (>= 0);
//            also used, unscaled, by the cluster w_cc and w_cg
//   gs_tol - early-exit tolerance of the non-Limber gamma_t C_l (>= 0)
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void init_nonlimber_tolerance(const double gg_tol, const double gs_tol)
{
  static constexpr std::string_view fname = "init_nonlimber_tolerance"sv;
  debug("{}: {}", fname, errbegins);
  if (!std::isfinite(gg_tol) || gg_tol < 0.0) {
    critical("{}: invalid gg_tol = {} (finite and >= 0; 0 = no early "
             "exit)", fname, gg_tol);
    exit(1);
  }
  if (!std::isfinite(gs_tol) || gs_tol < 0.0) {
    critical("{}: invalid gs_tol = {} (finite and >= 0; 0 = no early "
             "exit)", fname, gs_tol);
    exit(1);
  }
  Ntable.NL_tol_gg = gg_tol;
  Ntable.NL_tol_gs = gs_tol;
  debug("{}: {}", fname, errends);
  return;
}

// ---------------------------------------------------------------------------
// Return the early-exit tolerances in use by the real-space galaxy C_l:
// the settings of init_nonlimber_tolerance after the accuracy-boost
// division (nonlimber_tolerance_gg and _gs of
// nonlimber/cosmo2D_nonlimber.c, the same functions w_gg_tomo and
// w_gammat_tomo call).
//
// Returns:
//   (gg, gs): the effective tolerances of w(theta) and gamma_t
// ---------------------------------------------------------------------------
std::tuple<double, double> get_nonlimber_tolerance()
{
  return std::make_tuple(nonlimber_tolerance_gg(), nonlimber_tolerance_gs());
}

// ---------------------------------------------------------------------------
// Switch the non-Limber w(theta) galaxy clustering to the low-rank
// density-density method, writing structs.c's use_lowrank_DD_GG and its
// two knobs through set_lowrank_DD_GG.
//
// The flag:
//   - flag 0 = the FKEM split (the default, bit-identical to the code
//     without the feature);
//   - flag 1 = the density-density term carries the full one-loop P_g
//     through a per-bin SVD factorization of sqrt(P_g)
//     (C_cl_tomo_lowrank), with nrank kept ranks and the path's own
//     non-Limber cap lmax.
//
// The w_gg_tomo non-Limber path and the Fourier-space C_gg_tomo_ells both
// dispatch on the flag; every other probe is untouched. Likelihood yaml
// keys: nonlimber_lowrank_gg, nonlimber_lowrank_rank,
// nonlimber_lowrank_lmax.
//
// No nuisance random is redrawn here: w_gg_tomo keys its cache on the
// three values directly, so a flip invalidates exactly the one consumer
// and a round trip restores the FKEM data vector bitwise.
//
// Validation: flag in {0, 1}; 1 <= nrank <= 16; 32 <= lmax <=
// Ntable.LMAX; flag = 1 refuses include_HOD_GX = 1 (all enforced in
// set_lowrank_DD_GG, which prints the offending value and exits).
//
// Parameters:
//   flag  - 0 = FKEM non-Limber gg, 1 = low-rank DD non-Limber gg
//   nrank - SVD ranks kept per lens bin
//   lmax  - the low-rank path's non-Limber cap
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void init_lowrank_nonlimber_gg(const int flag, const int nrank,
                               const int lmax)
{
  static constexpr std::string_view fname = "init_lowrank_nonlimber_gg"sv;
  debug("{}: {}", fname, errbegins);
  if (1 == flag && 1 == get_include_HOD_GX()) {
    critical("{}: low-rank clustering requires include_HOD_GX = 0", fname);
    exit(1);
  }
  if (get_use_lowrank_DD_GG() == flag &&
      get_lowrank_DD_GG_nrank() == nrank &&
      get_lowrank_DD_GG_lmax() == lmax) {
    debug("{}: {}", fname, errends);
    return;
  }
  set_lowrank_DD_GG(flag, nrank, lmax);
  debug("{}: {}", fname, errends);
  return;
}

// ---------------------------------------------------------------------------
// Switch the non-Limber galaxy clustering to the nonlinear Kaiser terms,
// writing structs.c's use_nonlinear_kaiser_GG through
// set_nonlinear_kaiser_GG: flag 0 = the linear Kaiser RSD rows (the
// default, bit-identical to the code without the feature), 1 = the RSD
// rows also carry the one-loop velocity spectra P_delta_Theta and
// P_Theta_Theta (every gg engine: FKEM, low-rank, the cross pairs).
// Likelihood yaml key: nonlinear_kaiser. No nuisance random is redrawn:
// w_gg_tomo keys its cache on the flag and the Fourier path recomputes.
//
// Validation: flag in {0, 1}; flag = 1 refuses include_HOD_GX = 1 (both
// in set_nonlinear_kaiser_GG, which prints the value and exits).
//
// Parameters:
//   flag - 0 = linear Kaiser, 1 = nonlinear Kaiser
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void init_nonlinear_kaiser_gg(const int flag)
{
  static constexpr std::string_view fname = "init_nonlinear_kaiser_gg"sv;
  debug("{}: {}", fname, errbegins);
  set_nonlinear_kaiser_GG(flag);
  debug("{}: {}", fname, errends);
  return;
}

} // namespace cosmolike_interface
