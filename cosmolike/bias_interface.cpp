#include "cosmolike/basics_interface.hpp"
#include "cosmolike/bias_interface.hpp"

#include "cosmolike/basics.h"
#include "cosmolike/structs.h"
#include "cosmolike/cosmo2D.h"

#include <climits>
#include <cmath>

using namespace std::literals;
using vector = arma::Col<double>;
using spdlog::debug;
using spdlog::critical;

namespace cosmolike_interface
{
// ---------------------------------------------------------------------------
// Switch the galaxy probes to the halo-model (HOD) galaxy power,
// writing structs.c's include_HOD_GX through set_include_HOD_GX: 0 =
// the perturbative galaxy bias model (the default), 1 = C_l^gg and
// C_l^gs from p_gg/p_gm of halo.c (HOD occupations set per lens bin with
// set_nuisance_hod). HOD C_l^gg and C_l^gs are Limber-only, so 1
// requires adopt_limber_gg = 1 and adopt_limber_gs = 1; the batched
// engines abort otherwise. Likelihood yaml key: include_HOD_GX. A flip
// redraws nuisance.random_galaxy_bias, the tag every galaxy-bias
// consumer (C_gg, C_gs, w, gamma_t) keys on, so it takes effect on the
// next data vector.
//
// Validation: the value must be 0 or 1, else critical() + exit(1).
//
// Parameters:
//   include_HOD_GX - 0 = perturbative galaxy bias, 1 = HOD galaxy power
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void init_include_HOD_GX(const int include_HOD_GX)
{
  static constexpr std::string_view fname = "init_include_HOD_GX"sv;
  debug("{}: {}", fname, errbegins);
  if (include_HOD_GX != 0 && include_HOD_GX != 1) {
    critical("{}: invalid include_HOD_GX = {}", fname, include_HOD_GX);
    exit(1);
  }
  // every galaxy-bias consumer (C_gg, C_gs and their projections w,
  // gamma_t) keys on nuisance.random_galaxy_bias: redraw it on a flip,
  // so none of them serves a value of the other galaxy model
  if (get_include_HOD_GX() != include_HOD_GX) {
    set_include_HOD_GX(include_HOD_GX);
    nuisance.random_galaxy_bias = RandomNumber::get_instance().get();
  }
  debug("{}: {}", fname, errends);
  return;
}

// ---------------------------------------------------------------------------
// Select the redshift-evolution model of each galaxy-bias parameter.
//
// Writes like.galaxy_bias_model[i] (model codes, not amplitudes; bias.c
// dispatches on them, e.g. [0] = b1 evolution: B1_PER_BIN,
// B1_PER_BIN_EVOLV, B1_PER_BIN_PASS_EVOLV, B1_GROWTH_SCALING,
// B1_POWER_LAW). Amplitudes arrive separately via set_nuisance_*_bias.
// A changed code redraws nuisance.random_galaxy_bias, the key of every
// galaxy-bias consumer.
//
// Validation: input size <= MAX_SIZE_ARRAYS and no NaN entries, else
// critical() + exit(1).
//
// Parameters:
//   bias_z_evol_model - evolution-model code per bias slot (layout in the
//                       body comment); size <= MAX_SIZE_ARRAYS
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void init_bias(vector bias_z_evol_model)
{
  static constexpr std::string_view fname = "init_bias"sv;
  debug("{}: {}", fname, errbegins);
  const int nsz = static_cast<int>(bias_z_evol_model.n_elem);
  if (MAX_SIZE_ARRAYS < nsz) [[unlikely]] {
    critical("{}: {} = {:d} (>{:d})", fname, erriiwz, nsz, MAX_SIZE_ARRAYS);
    exit(1);
  }
  // like.galaxy_bias_model slot layout (parallel to the nuisance.gb
  // rows; bias.c dispatches gb1/gb2/gbs2/gb3/gbmag/gbK on these):
  //   [0] = b1    linear bias
  //   [1] = b2    quadratic bias
  //   [2] = bs2   tidal bias
  //   [3] = b3    third-order bias
  //   [4] = bmag  magnification bias
  //   [5] = bK    nonlocal bias
  for(int i=0; i<nsz; i++) {
    if (!std::isfinite(bias_z_evol_model(i))) [[unlikely]] {
      critical(errnance2, fname, i, errnance);
      exit(1);
    }
    const double bias = bias_z_evol_model(i);
    if (bias < static_cast<double>(INT_MIN) ||
        bias >= static_cast<double>(INT_MAX) + 1.0) [[unlikely]] {
      critical("{}: bias model code {} is outside the int range", fname,
               bias);
      exit(1);
    }
    // every galaxy-bias consumer keys on nuisance.random_galaxy_bias:
    // redraw it when a model code changes, as init_include_HOD_GX does
    if (like.galaxy_bias_model[i] != static_cast<int>(bias)) {
      nuisance.random_galaxy_bias = RandomNumber::get_instance().get();
    }
    like.galaxy_bias_model[i] = bias;
    debug("{}: {}[{}] = {} selected.", fname,
          "like.galaxy_bias_model", i, bias);
  }
  debug("{}: {}", fname, errends);
  return;
}

// ---------------------------------------------------------------------------
// Set the per-bin linear galaxy bias b1 = nuisance.gb[0][i] (row layout in
// the block comment below).
//
// Cache invalidation:
// bumps nuisance.random_galaxy_bias when any value
// changed (fdiff); unchanged input leaves the key alone.
//
// Validation: clustering_nbin set and equal to the input size, no NaN
// entries, else critical() + exit(1).
//
// Parameters:
//   B1 - per-bin linear bias b1 (length clustering_nbin)
//
// Returns:
//   void
// ---------------------------------------------------------------------------
static void set_nuisance_linear_bias(vector B1)
{
  static constexpr std::string_view fname = "set_nuisance_linear_bias"sv;
  debug("{}: {}", fname, errbegins);
  if (0 == redshift.clustering_nbin) [[unlikely]] {
    critical(errorns2, fname, "clustering_Nbin", 0);
    exit(1);
  }
  if (redshift.clustering_nbin != static_cast<int>(B1.n_elem)) [[unlikely]] {
    critical(errorsz1d, fname, erriiwz, B1.n_elem, redshift.clustering_nbin);
    exit(1);
  }
  // GALAXY BIAS ------------------------------------------
  // 1st index: b[0][i]: linear galaxy bias in clustering bin i
  //            b[1][i]: nonlinear b2 galaxy bias in clustering bin i
  //            b[2][i]: leading order tidal bs2 galaxy bias in clustering bin i
  //            b[3][i]: nonlinear b3 galaxy bias  in clustering bin i
  //            b[4][i]: amplitude of magnification bias in clustering bin i
  //            b[5][i]: nonlocal bK galaxy bias in clustering bin i
  //            b[6][i]: redshift-space counterterm alpha_2 in bin i
  //            b[7][i]: selection-bias amplitude A_sel in bin i
  int cache_update = 0;
  for (int i=0; i<redshift.clustering_nbin; i++) {
    if (std::isnan(B1(i))) [[unlikely]] {
      critical(errnance2, fname, i, errnance);
      exit(1);
    }
    if(fdiff(nuisance.gb[0][i], B1(i))) {
      cache_update = 1;
      nuisance.gb[0][i] = B1(i);
    }
  }
  if (1 == cache_update || 1 == force_cache_update_test) {
    nuisance.random_galaxy_bias = RandomNumber::get_instance().get();
  }
  debug("{}: {}", fname, errends);
}

// ---------------------------------------------------------------------------
// Set the per-bin quadratic bias b2 = nuisance.gb[1][i] and derive the
// coevolution tidal bias gb[2][i] = bs2 = -(4/7)(b1 - 1). Both are written
// for every bin whose b2 or derived bs2 changed
// (fdiff on each), so a change of b1 alone still updates bs2.
//
// Cache invalidation:
// bumps nuisance.random_galaxy_bias when any b2 or bs2
// changed; unchanged input leaves the key alone.
//
// Validation: clustering_nbin set, both inputs of that size, no NaN
// entries, else critical() + exit(1).
//
// Parameters:
//   B1 - per-bin linear bias (enters only the derived bs2)
//   B2 - per-bin quadratic bias b2 (length clustering_nbin)
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void set_nuisance_nonlinear_bias(vector B1, vector B2)
{
  static constexpr std::string_view fname = "set_nuisance_nonlinear_bias"sv;
  debug("{}: {}", fname, errbegins);
  if (0 == redshift.clustering_nbin) [[unlikely]]{
    critical(errorns2, fname, "clustering_Nbin", 0);
    exit(1);
  }
  if (redshift.clustering_nbin != static_cast<int>(B1.n_elem)) [[unlikely]] {
    critical("{}: {} {}(!= {})", fname, erriiwz, B1.n_elem,
             redshift.clustering_nbin);
    exit(1);
  }
  if (redshift.clustering_nbin != static_cast<int>(B2.n_elem)) [[unlikely]] {
    critical(errorsz1d,fname, erriiwz, B2.n_elem, redshift.clustering_nbin);
    exit(1);
  }
  // GALAXY BIAS ------------------------------------------
  // 1st index: b[0][i]: linear galaxy bias in clustering bin i
  //            b[1][i]: nonlinear b2 galaxy bias in clustering bin i
  //            b[2][i]: leading order tidal bs2 galaxy bias in clustering bin i
  //            b[3][i]: nonlinear b3 galaxy bias  in clustering bin i
  //            b[4][i]: amplitude of magnification bias in clustering bin i
  //            b[5][i]: nonlocal bK galaxy bias in clustering bin i
  //            b[6][i]: redshift-space counterterm alpha_2 in bin i
  //            b[7][i]: selection-bias amplitude A_sel in bin i
  int cache_update = 0;
  for (int i=0; i<redshift.clustering_nbin; i++) {
    if (std::isnan(B1(i)) || std::isnan(B2(i))) [[unlikely]] {
      critical(errnance2, fname, i, errnance);
      exit(1);
    }
    // bs2 = -(4/7)(b_1 - 1) depends on B1 alone: recompute the
    // candidate first, so a B1-only change with B2 fixed still updates
    // the derived tidal bias.
    // Keep bs2 continuous when one bin's freely sampled b2 crosses zero.
    // With every b2 fixed to zero, has_b2_galaxies() still disables the
    // one-loop terms, preserving the ordinary linear-bias prediction.
    const double bs2 = (-4./7.)*(B1(i)-1.0);
    if (fdiff(nuisance.gb[1][i], B2(i)) || fdiff(nuisance.gb[2][i], bs2)) {
      cache_update = 1;
      nuisance.gb[1][i] = B2(i);
      nuisance.gb[2][i] = bs2;
    }
  }
  if (1 == cache_update || 1 == force_cache_update_test) {
    nuisance.random_galaxy_bias = RandomNumber::get_instance().get();
  }
  debug("{}: {}", fname, errends);
}

// ---------------------------------------------------------------------------
// Set the per-bin magnification-bias amplitude b_mag = nuisance.gb[4][i].
//
// Cache invalidation:
// bumps nuisance.random_galaxy_bias when any value
// changed (fdiff); unchanged input leaves the key alone.
//
// Validation: clustering_nbin set and equal to the input size, no NaN
// entries, else critical() + exit(1).
//
// Parameters:
//   B_MAG - per-bin magnification-bias amplitude (length clustering_nbin)
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void set_nuisance_magnification_bias(vector B_MAG)
{
  static constexpr std::string_view fname = "set_nuisance_magnification_bias"sv;
  debug("{}: {}", fname, errbegins);
  if (0 == redshift.clustering_nbin) [[unlikely]] {
    critical(errorns2, fname, "clustering_Nbin", 0);
    exit(1);
  }
  if (redshift.clustering_nbin != static_cast<int>(B_MAG.n_elem)) [[unlikely]] {
    critical(errorsz1d, fname, erriiwz, B_MAG.n_elem, redshift.clustering_nbin);
    exit(1);
  }
  // GALAXY BIAS ------------------------------------------
  // 1st index: b[0][i]: linear galaxy bias in clustering bin i
  //            b[1][i]: nonlinear b2 galaxy bias in clustering bin i
  //            b[2][i]: leading order tidal bs2 galaxy bias in clustering bin i
  //            b[3][i]: nonlinear b3 galaxy bias  in clustering bin i
  //            b[4][i]: amplitude of magnification bias in clustering bin i
  //            b[5][i]: nonlocal bK galaxy bias in clustering bin i
  //            b[6][i]: redshift-space counterterm alpha_2 in bin i
  //            b[7][i]: selection-bias amplitude A_sel in bin i
  int cache_update = 0;
  for (int i=0; i<redshift.clustering_nbin; i++) {
    if (std::isnan(B_MAG(i))) [[unlikely]] {
      critical(errnance2, fname, i, errnance);
      exit(1);
    }
    if(fdiff(nuisance.gb[4][i], B_MAG(i))) {
      cache_update = 1;
      nuisance.gb[4][i] = B_MAG(i);
    }
  }
  if(1 == cache_update || 1 == force_cache_update_test) {
    nuisance.random_galaxy_bias = RandomNumber::get_instance().get();
  }
  debug("{}: {}", fname, errends);
}

// ---------------------------------------------------------------------------
// Set the per-bin third-order bias b3nl = nuisance.gb[3][i] and nonlocal
// bias bK = nuisance.gb[5][i].
//
// Cache invalidation:
// bumps nuisance.random_galaxy_bias when any value
// changed (fdiff); unchanged input leaves the key alone.
//
// Validation: clustering_nbin set, both inputs of that size, no NaN
// entries, else critical() + exit(1).
//
// Parameters:
//   B3nl - per-bin third-order bias b3nl (length clustering_nbin)
//   BK   - per-bin nonlocal bias bK (length clustering_nbin)
//
// Returns:
//   void
// ---------------------------------------------------------------------------
static void set_nuisance_nonlocal_bias(vector B3nl, vector BK)
{
  static constexpr std::string_view fname = "set_nuisance_nonlocal_bias"sv;
  debug("{}: {}", fname, errbegins);
  if (0 == redshift.clustering_nbin) [[unlikely]] {
    critical(errorns2, fname, "clustering_Nbin", 0);
    exit(1);
  }
  if (redshift.clustering_nbin != static_cast<int>(B3nl.n_elem)) [[unlikely]] {
    critical(errorsz1d, fname, erriiwz, B3nl.n_elem, redshift.clustering_nbin);
    exit(1);
  }
  if (redshift.clustering_nbin != static_cast<int>(BK.n_elem)) [[unlikely]] {
    critical(errorsz1d, fname, erriiwz, BK.n_elem, redshift.clustering_nbin);
    exit(1);
  }
  // GALAXY BIAS ------------------------------------------
  // 1st index: b[0][i]: linear galaxy bias in clustering bin i
  //            b[1][i]: nonlinear b2 galaxy bias in clustering bin i
  //            b[2][i]: leading order tidal bs2 galaxy bias in clustering bin i
  //            b[3][i]: nonlinear b3 galaxy bias  in clustering bin i
  //            b[4][i]: amplitude of magnification bias in clustering bin i
  //            b[5][i]: nonlocal bK galaxy bias in clustering bin i
  //            b[6][i]: redshift-space counterterm alpha_2 in bin i
  //            b[7][i]: selection-bias amplitude A_sel in bin i
  int cache_update = 0;
  for (int i=0; i<redshift.clustering_nbin; i++) {
    if (std::isnan(B3nl(i))) [[unlikely]] {
      critical(errnance2, fname, i, errnance);
      exit(1);
    }
    if(fdiff(nuisance.gb[3][i], B3nl(i))) {
      cache_update = 1;
      nuisance.gb[3][i] = B3nl(i);
    }
    if (std::isnan(BK(i))) [[unlikely]] {
      critical(errnance2, fname, i, errnance);
      exit(1);
    }
    if(fdiff(nuisance.gb[5][i], BK(i))) {
      cache_update = 1;
      nuisance.gb[5][i] = BK(i);
    }
  }
  if(1 == cache_update || 1 == force_cache_update_test) {
    nuisance.random_galaxy_bias = RandomNumber::get_instance().get();
  }
  debug("{}: {}", fname, errends);
}

// ---------------------------------------------------------------------------
// Sampler-facing bias update: b1, b2 (+ derived bs2), b_mag, then b3nl/bK.
// Each stage bumps nuisance.random_galaxy_bias only on change.
//
// Parameters:
//   B1    - per-bin linear bias b1
//   B2    - per-bin quadratic bias b2
//   B_MAG - per-bin magnification-bias amplitude
//   B3nl  - per-bin third-order bias b3nl
//   BK    - per-bin nonlocal bias bK
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void set_nuisance_bias_fastpt(
    vector B1, vector B2, vector B_MAG, vector B3nl, vector BK)
{
  set_nuisance_linear_bias(B1);
  set_nuisance_nonlinear_bias(B1, B2);
  set_nuisance_magnification_bias(B_MAG);
  set_nuisance_nonlocal_bias(B3nl, BK);
}

// ---------------------------------------------------------------------------
// Set the per-bin quadratic bias b2 = nuisance.gb[1][i] and the tidal
// bias bs2 = nuisance.gb[2][i] as given, with no co-evolution tie.
//
// set_nuisance_nonlinear_bias derives bs2 from b1 through the
// co-evolution relation bs2 = -(4/7)(b1 - 1). A model whose tidal bias
// departs from co-evolution, such as one with a free offset per tracer
// sample, must pass bs2 itself. This setter does exactly that.
//
// The one-loop terms switch on only when some bin has b2 != 0
// (has_b2_galaxies in cosmo2D.c). A nonzero bs2 with b2 = 0 in every
// bin would therefore be dropped without a trace, so that input is
// fatal.
//
// Cache invalidation:
// bumps nuisance.random_galaxy_bias when any b2 or bs2 changed;
// unchanged input leaves the key alone.
//
// Validation: clustering_nbin set, both inputs of that size, no NaN
// entries, and no bs2 without b2, else critical() + exit(1).
//
// Parameters:
//   B2  - per-bin quadratic bias b2 (length clustering_nbin)
//   BS2 - per-bin tidal bias bs2 (length clustering_nbin)
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void set_nuisance_nonlinear_bias_tidal(vector B2, vector BS2)
{
  static constexpr std::string_view fname =
      "set_nuisance_nonlinear_bias_tidal"sv;
  debug("{}: {}", fname, errbegins);
  if (0 == redshift.clustering_nbin) [[unlikely]] {
    critical(errorns2, fname, "clustering_Nbin", 0);
    exit(1);
  }
  if (redshift.clustering_nbin != static_cast<int>(B2.n_elem)) [[unlikely]] {
    critical(errorsz1d, fname, erriiwz, B2.n_elem, redshift.clustering_nbin);
    exit(1);
  }
  if (redshift.clustering_nbin != static_cast<int>(BS2.n_elem)) [[unlikely]] {
    critical(errorsz1d, fname, erriiwz, BS2.n_elem, redshift.clustering_nbin);
    exit(1);
  }
  int any_b2 = 0;
  int any_bs2 = 0;
  for (int i=0; i<redshift.clustering_nbin; i++) {
    if (std::isnan(B2(i)) || std::isnan(BS2(i))) [[unlikely]] {
      critical(errnance2, fname, i, errnance);
      exit(1);
    }
    if (!almost_equal(B2(i), 0.)) {
      any_b2 = 1;
    }
    if (!almost_equal(BS2(i), 0.)) {
      any_bs2 = 1;
    }
  }
  if (1 == any_bs2 && 0 == any_b2) [[unlikely]] {
    critical("{}: bs2 != 0 with b2 = 0 in every bin: the one-loop terms "
             "would be off and bs2 ignored", fname);
    exit(1);
  }
  int cache_update = 0;
  for (int i=0; i<redshift.clustering_nbin; i++) {
    if (fdiff(nuisance.gb[1][i], B2(i)) || fdiff(nuisance.gb[2][i], BS2(i))) {
      cache_update = 1;
      nuisance.gb[1][i] = B2(i);
      nuisance.gb[2][i] = BS2(i);
    }
  }
  if (1 == cache_update || 1 == force_cache_update_test) {
    nuisance.random_galaxy_bias = RandomNumber::get_instance().get();
  }
  debug("{}: {}", fname, errends);
}

// ---------------------------------------------------------------------------
// Sampler-facing bias update with a free tidal bias: as
// set_nuisance_bias_fastpt, with bs2 passed in instead of derived from b1.
// Each stage bumps nuisance.random_galaxy_bias only on change.
//
// Parameters:
//   B1    - per-bin linear bias b1
//   B2    - per-bin quadratic bias b2
//   BS2   - per-bin tidal bias bs2
//   B_MAG - per-bin magnification-bias amplitude
//   B3nl  - per-bin third-order bias b3nl
//   BK    - per-bin nonlocal bias bK
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void set_nuisance_bias_fastpt_tidal(vector B1, vector B2, vector BS2,
                                    vector B_MAG, vector B3nl, vector BK)
{
  set_nuisance_linear_bias(B1);
  set_nuisance_nonlinear_bias_tidal(B2, BS2);
  set_nuisance_magnification_bias(B_MAG);
  set_nuisance_nonlocal_bias(B3nl, BK);
}

// ---------------------------------------------------------------------------
// Set the per-bin redshift-space counterterm alpha_2 = nuisance.gb[6][i]
// (galpha2 in bias.c states the convention, that of Maus et al. 2024,
// arXiv:2404.07312; cosmo2D.c projects the term).
//
// Units: the input is in h^-2 Mpc^2, the unit of 1/k^2 with k in h/Mpc.
// The C code measures k in units of H0/c, so the stored value is
// alpha_2/(c/H0)^2, with c/H0 = cosmology.coverH0 in Mpc/h.
//
// alpha_2 = 0 in every bin switches the term off: the spectra are then
// bitwise those of a build without it.
//
// Cache invalidation:
// bumps nuisance.random_galaxy_bias when any value changed (fdiff);
// unchanged input leaves the key alone.
//
// Validation: clustering_nbin set, the input of that size, no NaN
// entries, else critical() + exit(1).
//
// Parameters:
//   A2 - per-bin alpha_2 in h^-2 Mpc^2 (length clustering_nbin)
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void set_nuisance_bias_alpha2(vector A2)
{
  static constexpr std::string_view fname = "set_nuisance_bias_alpha2"sv;
  debug("{}: {}", fname, errbegins);
  if (0 == redshift.clustering_nbin) [[unlikely]] {
    critical(errorns2, fname, "clustering_Nbin", 0);
    exit(1);
  }
  if (redshift.clustering_nbin != static_cast<int>(A2.n_elem)) [[unlikely]] {
    critical(errorsz1d, fname, erriiwz, A2.n_elem, redshift.clustering_nbin);
    exit(1);
  }
  const double coverH0_squared = cosmology.coverH0*cosmology.coverH0;
  int cache_update = 0;
  for (int i=0; i<redshift.clustering_nbin; i++) {
    if (std::isnan(A2(i))) [[unlikely]] {
      critical(errnance2, fname, i, errnance);
      exit(1);
    }
    const double alpha2 = A2(i)/coverH0_squared;
    if (fdiff(nuisance.gb[6][i], alpha2)) {
      cache_update = 1;
      nuisance.gb[6][i] = alpha2;
    }
  }
  if (1 == cache_update || 1 == force_cache_update_test) {
    nuisance.random_galaxy_bias = RandomNumber::get_instance().get();
  }
  debug("{}: {}", fname, errends);
}

// ---------------------------------------------------------------------------
// Set the per-bin orientation-dependent selection coefficient
// A_sel = nuisance.gb[7][i] (gsel in bias.c states the convention, that
// of Hirata 2009, arXiv:0903.4929; cosmo2D.c projects the term).
//
// A_sel is dimensionless. A_sel = 0 in every bin switches the term off:
// the spectra are then bitwise those of a build without it.
//
// Cache invalidation:
// bumps nuisance.random_galaxy_bias when any value changed (fdiff);
// unchanged input leaves the key alone.
//
// Validation: clustering_nbin set, the input of that size, no NaN
// entries, else critical() + exit(1).
//
// Parameters:
//   ASEL - per-bin A_sel (length clustering_nbin)
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void set_nuisance_bias_selection(vector ASEL)
{
  static constexpr std::string_view fname = "set_nuisance_bias_selection"sv;
  debug("{}: {}", fname, errbegins);
  if (0 == redshift.clustering_nbin) [[unlikely]] {
    critical(errorns2, fname, "clustering_Nbin", 0);
    exit(1);
  }
  if (redshift.clustering_nbin != static_cast<int>(ASEL.n_elem)) [[unlikely]] {
    critical(errorsz1d, fname, erriiwz, ASEL.n_elem, redshift.clustering_nbin);
    exit(1);
  }
  int cache_update = 0;
  for (int i=0; i<redshift.clustering_nbin; i++) {
    if (std::isnan(ASEL(i))) [[unlikely]] {
      critical(errnance2, fname, i, errnance);
      exit(1);
    }
    if (fdiff(nuisance.gb[7][i], ASEL(i))) {
      cache_update = 1;
      nuisance.gb[7][i] = ASEL(i);
    }
  }
  if (1 == cache_update || 1 == force_cache_update_test) {
    nuisance.random_galaxy_bias = RandomNumber::get_instance().get();
  }
  debug("{}: {}", fname, errends);
}

} // namespace cosmolike_interface
