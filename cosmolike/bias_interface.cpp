#include "cosmolike/basics_interface.hpp"
#include "cosmolike/bias_interface.hpp"

#include "cosmolike/basics.h"
#include "cosmolike/bias.h"
#include "cosmolike/structs.h"
#include "cosmolike/cosmo2D.h"

#include <climits>
#include <cmath>

// "..."sv (std::literals) makes a std::string_view of a string literal,
// with no copy or allocation. [[unlikely]] (C++20) marks an error branch
// as rare: an optimizer hint that changes no result.
using namespace std::literals;
using vector = arma::Col<double>;
using spdlog::debug;
using spdlog::critical;

namespace cosmolike_interface
{
// GALAXY BIAS ------------------------------------------
// Rows of nuisance.gb[row][i], i the clustering bin:
//   gb[0][i]: linear galaxy bias b1
//   gb[1][i]: nonlinear (quadratic) galaxy bias b2
//   gb[2][i]: leading-order tidal galaxy bias bs2
//   gb[3][i]: third-order galaxy bias b3 = (315/32) b3nl (gb3 in bias.c)
//   gb[4][i]: amplitude of magnification bias
//   gb[5][i]: nonlocal galaxy bias bK, the coefficient of k^2 P(k)
//   gb[6][i]: redshift-space counterterm alpha_2
//   gb[7][i]: selection-bias amplitude A_sel
//
// Rows 0-5 pair with like.galaxy_bias_model[0..5] (init_bias). bias.c
// reads the rows through gb1, gb2, gbs2, gb3, gbmag, gbK, galpha2, gsel.

// ---------------------------------------------------------------------------
// Switch the galaxy probes to the halo-model (HOD) galaxy power by
// writing structs.c's include_HOD_GX through set_include_HOD_GX
// (cosmo2D.c). Likelihood yaml key: include_HOD_GX.
//
// 0 = the perturbative galaxy bias model (the default). 1 = C_l^gg and
// C_l^gs from p_gg/p_gm of halo_model/halo.c, with the HOD occupations
// set per lens bin by set_nuisance_hod_cpp (halo_model/halo_wrapper.cpp).
//
// HOD C_l^gg and C_l^gs are Limber-only, so 1 requires
// adopt_limber_gg = 1 and adopt_limber_gs = 1; the batched engines abort
// otherwise.
//
// A flip redraws nuisance.random_galaxy_bias, the tag every galaxy-bias
// consumer (C_gg, C_gs, w, gamma_t) keys on, so it takes effect on the
// next data vector.
//
// Validation: the value must be 0 or 1, else critical() + exit(1).
//
// Parameters:
//   include_HOD_GX - 0 = perturbative galaxy bias, 1 = HOD galaxy power
//
// ---------------------------------------------------------------------------
void init_include_HOD_GX(const int include_HOD_GX)
{
  static constexpr std::string_view fname = "init_include_HOD_GX"sv;
  debug("{}: {}", fname, errbegins);
  if (0 != include_HOD_GX && 1 != include_HOD_GX) {
    critical("{}: invalid include_HOD_GX = {}", fname, include_HOD_GX);
    exit(1);
  }
  // The C setter also refreshes the galaxy-bias key on a change.
  set_include_HOD_GX(include_HOD_GX);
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
//
// A changed code redraws nuisance.random_galaxy_bias, the galaxy-bias key.
//
// The codes arrive as doubles, like every vector argument of these
// setters (arma::Col<double>), so each entry is checked to be finite and
// inside the int range before the conversion to int.
//
// Validation: input size <= 6; each code finite, integral
// and between 0 and the last model of its row; else critical() + exit(1).
//
// Parameters:
//   bias_z_evol_model - evolution-model code per bias slot (layout in the
//                       body comment); size <= 6
//
// ---------------------------------------------------------------------------
void init_bias(vector bias_z_evol_model)
{
  static constexpr std::string_view fname = "init_bias"sv;
  static constexpr int BIAS_MODEL_SLOTS = 6;
  debug("{}: {}", fname, errbegins);
  if (bias_z_evol_model.n_elem > BIAS_MODEL_SLOTS) [[unlikely]] {
    critical("{}: {} = {} (>{})", fname, incompatible_size,
               bias_z_evol_model.n_elem,
             BIAS_MODEL_SLOTS);
    exit(1);
  }
  const int nsz = static_cast<int>(bias_z_evol_model.n_elem);
  // like.galaxy_bias_model slot layout (parallel to rows 0-5 of the
  // GALAXY BIAS table at the top of this file; bias.c dispatches
  // gb1/gb2/gbs2/gb3/gbmag/gbK on these):
  //   [0] = b1    linear bias
  //   [1] = b2    quadratic bias
  //   [2] = bs2   tidal bias
  //   [3] = b3    third-order bias
  //   [4] = bmag  magnification bias
  //   [5] = bK    nonlocal bias
  const int last_model[BIAS_MODEL_SLOTS] = {
    B1_POWER_LAW, B2_FROM_B1, BS2_FROM_B1, B3_FROM_B1, BMAG_PER_BIN, BK_PER_BIN
  };
  for (int i=0; i<nsz; i++) {
    const double bias = bias_z_evol_model(i);
    if (!std::isfinite(bias) || bias != std::trunc(bias) ||
        bias < 0 || bias > last_model[i]) [[unlikely]] {
      critical("{}: unsupported bias model {} for row {}", fname, bias, i);
      exit(1);
    }
    // every galaxy-bias consumer keys on nuisance.random_galaxy_bias:
    // redraw it when a model code changes, as init_include_HOD_GX does
    if (like.galaxy_bias_model[i] != static_cast<int>(bias)) {
      nuisance.random_galaxy_bias = RandomNumber::get_instance().get();
    }
    like.galaxy_bias_model[i] = static_cast<int>(bias);
    debug("{}: {}[{}] = {} selected.", fname,
          "like.galaxy_bias_model", i, bias);
  }
  debug("{}: {}", fname, errends);
  return;
}

// ---------------------------------------------------------------------------
// Set the per-bin linear galaxy bias b1 = nuisance.gb[GB_B1][i] (row layout in
// the GALAXY BIAS table at the top of this file).
//
// Cache invalidation:
// bumps nuisance.random_galaxy_bias when any value
// changed (fdiff); unchanged input leaves the key alone.
//
// Validation: clustering_nbin set and equal to the input size, finite
// entries, else critical() + exit(1).
//
// Parameters:
//   B1 - per-bin linear bias b1 (length clustering_nbin)
//
// ---------------------------------------------------------------------------
static void set_nuisance_linear_bias(const vector& B1)
{
  static constexpr std::string_view fname = "set_nuisance_linear_bias"sv;
  debug("{}: {}", fname, errbegins);
  if (0 == redshift.clustering_nbin) [[unlikely]] {
    critical(unsupported_option, fname, "clustering_Nbin", 0);
    exit(1);
  }
  if (redshift.clustering_nbin != static_cast<int>(B1.n_elem)) [[unlikely]] {
    critical(size_mismatch, fname, incompatible_size,
             B1.n_elem, redshift.clustering_nbin);
    exit(1);
  }

  // store each changed b1 (row 0); a nonfinite entry stops
  int cache_update = 0;
  for (int i=0; i<redshift.clustering_nbin; i++) {
    if (!std::isfinite(B1(i))) [[unlikely]] {
      critical(nonfinite_element, fname, i, missing_parameter_hint);
      exit(1);
    }
    if(fdiff(nuisance.gb[GB_B1][i], B1(i))) {
      cache_update = 1;
      nuisance.gb[GB_B1][i] = B1(i);
    }
  }
  if (1 == cache_update || 1 == force_cache_update_test) {
    nuisance.random_galaxy_bias = RandomNumber::get_instance().get();
  }
  debug("{}: {}", fname, errends);
}

// ---------------------------------------------------------------------------
// For growth scaling and the power law, B1 contains global parameters,
// not one amplitude per lens bin. Only gbs2 can evaluate b1(z) there.
// With the one-loop terms off, the prediction never reads bs2.
const char* derived_tidal_bias_error(const vector& B2)
{
  const int model = like.galaxy_bias_model[GB_B1];
  if ((B1_GROWTH_SCALING == model || B1_POWER_LAW == model) &&
      BS2_PER_BIN == like.galaxy_bias_model[GB_BS2] &&
      (B2_FROM_B1 == like.galaxy_bias_model[GB_B2] || arma::any(B2 != 0.0))) {
    return "b1 codes 3 and 4 have no b1 per lens bin. Set the bs2 code "
           "(third entry of bias_model) to 1 to derive bs2 from b1(z)";
  }
  return nullptr;
}

// ---------------------------------------------------------------------------
// Set the per-bin quadratic bias b2 = nuisance.gb[GB_B2][i] and derive the
// coevolution tidal bias gb[2][i] = bs2 = -(4/7)(b1 - 1). Both are written
// for every bin whose b2 or derived bs2 changed
// (fdiff on each), so a change of b1 alone still updates bs2.
//
// Cache invalidation:
// bumps nuisance.random_galaxy_bias when any b2 or bs2
// changed; unchanged input leaves the key alone.
//
// Validation: clustering_nbin set, both inputs of that size, finite
// entries, else critical() + exit(1).
//
// ---------------------------------------------------------------------------
void set_nuisance_nonlinear_bias(
    const vector& B1, // linear bias per lens bin
    const vector& B2  // quadratic bias per lens bin
  )
{
  static constexpr std::string_view fname = "set_nuisance_nonlinear_bias"sv;
  debug("{}: {}", fname, errbegins);
  if (0 == redshift.clustering_nbin) [[unlikely]]{
    critical(unsupported_option, fname, "clustering_Nbin", 0);
    exit(1);
  }
  if (redshift.clustering_nbin != static_cast<int>(B1.n_elem)) [[unlikely]] {
    critical("{}: {} {}(!= {})", fname, incompatible_size, B1.n_elem,
             redshift.clustering_nbin);
    exit(1);
  }
  if (redshift.clustering_nbin != static_cast<int>(B2.n_elem)) [[unlikely]] {
    critical(size_mismatch,fname, incompatible_size,
             B2.n_elem, redshift.clustering_nbin);
    exit(1);
  }

  // Validate all entries before checking the model or changing any state.
  for (int i=0; i<redshift.clustering_nbin; i++) {
    if (!std::isfinite(B1(i)) || !std::isfinite(B2(i))) [[unlikely]] {
      critical(nonfinite_element, fname, i, missing_parameter_hint);
      exit(1);
    }
  }
  if (const char* reason = derived_tidal_bias_error(B2)) [[unlikely]] {
    critical("{}: {}", fname, reason);
    exit(1);
  }
  int cache_update = 0;
  for (int i=0; i<redshift.clustering_nbin; i++) {
    // bs2 = -(4/7)(b_1 - 1) depends on B1 alone: recompute the
    // candidate first, so a B1-only change with B2 fixed still updates
    // the derived tidal bias.
    //
    // Keep bs2 continuous when one bin's freely sampled b2 crosses zero.
    // With every b2 fixed to zero, has_b2_galaxies() still disables the
    // one-loop terms, preserving the ordinary linear-bias prediction.
    const double bs2 = (-4./7.)*(B1(i)-1.0);
    if (fdiff(nuisance.gb[GB_B2][i], B2(i)) ||
        fdiff(nuisance.gb[GB_BS2][i], bs2)) {
      cache_update = 1;
      nuisance.gb[GB_B2][i] = B2(i);
      nuisance.gb[GB_BS2][i] = bs2;
    }
  }
  if (1 == cache_update || 1 == force_cache_update_test) {
    nuisance.random_galaxy_bias = RandomNumber::get_instance().get();
  }
  debug("{}: {}", fname, errends);
}

// ---------------------------------------------------------------------------
// Set the per-bin magnification-bias amplitude b_mag = nuisance.gb[GB_BMAG][i].
//
// Cache invalidation:
// bumps nuisance.random_galaxy_bias when any value
// changed (fdiff); unchanged input leaves the key alone.
//
// Validation: clustering_nbin set and equal to the input size, finite
// entries, else critical() + exit(1).
//
// Parameters:
//   B_MAG - per-bin magnification-bias amplitude (length clustering_nbin)
//
// ---------------------------------------------------------------------------
void set_nuisance_magnification_bias(const vector& B_MAG)
{
  static constexpr std::string_view fname = "set_nuisance_magnification_bias"sv;
  debug("{}: {}", fname, errbegins);
  if (0 == redshift.clustering_nbin) [[unlikely]] {
    critical(unsupported_option, fname, "clustering_Nbin", 0);
    exit(1);
  }
  if (redshift.clustering_nbin != static_cast<int>(B_MAG.n_elem)) [[unlikely]] {
    critical(size_mismatch, fname, incompatible_size,
             B_MAG.n_elem, redshift.clustering_nbin);
    exit(1);
  }

  // store each changed coefficient (row 4); a nonfinite entry stops
  int cache_update = 0;
  for (int i=0; i<redshift.clustering_nbin; i++) {
    if (!std::isfinite(B_MAG(i))) [[unlikely]] {
      critical(nonfinite_element, fname, i, missing_parameter_hint);
      exit(1);
    }
    if(fdiff(nuisance.gb[GB_BMAG][i], B_MAG(i))) {
      cache_update = 1;
      nuisance.gb[GB_BMAG][i] = B_MAG(i);
    }
  }
  if(1 == cache_update || 1 == force_cache_update_test) {
    nuisance.random_galaxy_bias = RandomNumber::get_instance().get();
  }
  debug("{}: {}", fname, errends);
}

// ---------------------------------------------------------------------------
// Set the per-bin third-order bias b3 = nuisance.gb[GB_B3NL][i] and nonlocal
// bias bK = nuisance.gb[GB_BK][i]. b3 is (315/32) times the b3nl of the
// literature (gb3 in bias.c).
//
// Cache invalidation:
// bumps nuisance.random_galaxy_bias when any value
// changed (fdiff); unchanged input leaves the key alone.
//
// Validation: clustering_nbin set, both inputs of that size, finite
// entries, else critical() + exit(1).
//
// ---------------------------------------------------------------------------
static void set_nuisance_nonlocal_bias(
    const vector& B3nl, // third-order nonlocal bias per lens bin
    const vector& BK    // nonlocal bias per lens bin [(c/H0)^2]
  )
{
  static constexpr std::string_view fname = "set_nuisance_nonlocal_bias"sv;
  debug("{}: {}", fname, errbegins);
  if (0 == redshift.clustering_nbin) [[unlikely]] {
    critical(unsupported_option, fname, "clustering_Nbin", 0);
    exit(1);
  }
  if (redshift.clustering_nbin != static_cast<int>(B3nl.n_elem)) [[unlikely]] {
    critical(size_mismatch, fname, incompatible_size,
             B3nl.n_elem, redshift.clustering_nbin);
    exit(1);
  }
  if (redshift.clustering_nbin != static_cast<int>(BK.n_elem)) [[unlikely]] {
    critical(size_mismatch, fname, incompatible_size,
             BK.n_elem, redshift.clustering_nbin);
    exit(1);
  }

  // store each changed b3 (row 3) and bK (row 5); a nonfinite entry stops
  int cache_update = 0;
  for (int i=0; i<redshift.clustering_nbin; i++) {
    if (!std::isfinite(B3nl(i)) || !std::isfinite(BK(i))) [[unlikely]] {
      critical(nonfinite_element, fname, i, missing_parameter_hint);
      exit(1);
    }
    if(fdiff(nuisance.gb[GB_B3NL][i], B3nl(i))) {
      cache_update = 1;
      nuisance.gb[GB_B3NL][i] = B3nl(i);
    }
    if(fdiff(nuisance.gb[GB_BK][i], BK(i))) {
      cache_update = 1;
      nuisance.gb[GB_BK][i] = BK(i);
    }
  }

  // redraw the galaxy-bias key only when a stored value changed
  if(1 == cache_update || 1 == force_cache_update_test) {
    nuisance.random_galaxy_bias = RandomNumber::get_instance().get();
  }
  debug("{}: {}", fname, errends);
}

// ---------------------------------------------------------------------------
// Sampler-facing bias update: b1, b2 (+ derived bs2), b_mag, then b3/bK.
// Each stage bumps nuisance.random_galaxy_bias only on change.
//
// ---------------------------------------------------------------------------
void set_nuisance_bias_fastpt(
    const vector& B1,    // linear bias per lens bin
    const vector& B2,    // quadratic bias per lens bin
    const vector& B_MAG, // magnification bias per lens bin
    const vector& B3nl,  // third-order bias per lens bin
    const vector& BK     // nonlocal bias per lens bin [(c/H0)^2]
  )
{
  set_nuisance_linear_bias(B1);
  set_nuisance_nonlinear_bias(B1, B2);
  set_nuisance_magnification_bias(B_MAG);
  set_nuisance_nonlocal_bias(B3nl, BK);
}

// ---------------------------------------------------------------------------
// Set the per-bin quadratic bias b2 = nuisance.gb[GB_B2][i] and the tidal
// bias bs2 = nuisance.gb[GB_BS2][i] as given, with no co-evolution tie.
//
// set_nuisance_nonlinear_bias derives bs2 from b1 through the
// co-evolution relation bs2 = -(4/7)(b1 - 1). A model whose tidal bias
// departs from co-evolution, such as one with a free offset per tracer
// sample, must pass bs2 itself. This setter does exactly that.
//
// The one-loop terms require b2 derived from b1 or a nonzero b2 in
// at least one bin (has_b2_galaxies in cosmo2D.c). Without either,
// those terms would silently drop a free tidal bias.
//
// Cache invalidation:
// bumps nuisance.random_galaxy_bias when any b2 or bs2 changed;
// unchanged input leaves the key alone.
//
// Validation: clustering_nbin set, both inputs of that size, finite
// entries, a per-bin tidal model, and no bs2 without b2, else exit(1).
//
// ---------------------------------------------------------------------------
void set_nuisance_nonlinear_bias_tidal(
    const vector& B2,  // quadratic bias per lens bin
    const vector& BS2  // free tidal bias per lens bin
  )
{
  static constexpr std::string_view fname =
      "set_nuisance_nonlinear_bias_tidal"sv;
  debug("{}: {}", fname, errbegins);

  // validation: the bins are set and both inputs cover them
  if (0 == redshift.clustering_nbin) [[unlikely]] {
    critical(unsupported_option, fname, "clustering_Nbin", 0);
    exit(1);
  }
  if (redshift.clustering_nbin != static_cast<int>(B2.n_elem)) [[unlikely]] {
    critical(size_mismatch, fname, incompatible_size,
             B2.n_elem, redshift.clustering_nbin);
    exit(1);
  }
  if (redshift.clustering_nbin != static_cast<int>(BS2.n_elem)) [[unlikely]] {
    critical(size_mismatch, fname, incompatible_size,
             BS2.n_elem, redshift.clustering_nbin);
    exit(1);
  }

  // scan: non-finite entries stop; note whether any bin has b2 or bs2 != 0
  int any_b2 = 0;
  int any_bs2 = 0;
  for (int i=0; i<redshift.clustering_nbin; i++) {
    if (!std::isfinite(B2(i)) || !std::isfinite(BS2(i))) [[unlikely]] {
      critical(nonfinite_element, fname, i, missing_parameter_hint);
      exit(1);
    }
    if (!almost_equal(B2(i), 0.)) {
      any_b2 = 1;
    }
    if (!almost_equal(BS2(i), 0.)) {
      any_bs2 = 1;
    }
  }

  if (BS2_PER_BIN != like.galaxy_bias_model[GB_BS2]) [[unlikely]] {
    critical("{}: free BS2 needs a per-bin tidal bias model", fname);
    exit(1);
  }

  // bs2 without any b2 would be dropped by has_b2_galaxies (header)
  if (1 == any_bs2 && 0 == any_b2 &&
      B2_FROM_B1 != like.galaxy_bias_model[GB_B2]) [[unlikely]] {
    critical("{}: bs2 != 0 with b2 = 0 in every bin: the one-loop terms "
             "would be off and bs2 ignored", fname);
    exit(1);
  }

  // store each changed (b2, bs2) pair, rows 1 and 2
  int cache_update = 0;
  for (int i=0; i<redshift.clustering_nbin; i++) {
    if (fdiff(nuisance.gb[GB_B2][i], B2(i)) ||
        fdiff(nuisance.gb[GB_BS2][i], BS2(i))) {
      cache_update = 1;
      nuisance.gb[GB_B2][i] = B2(i);
      nuisance.gb[GB_BS2][i] = BS2(i);
    }
  }

  // redraw the galaxy-bias key only when a stored value changed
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
// ---------------------------------------------------------------------------
void set_nuisance_bias_fastpt_tidal(
    const vector& B1,    // linear bias per lens bin
    const vector& B2,    // quadratic bias per lens bin
    const vector& BS2,   // free tidal bias per lens bin
    const vector& B_MAG, // magnification bias per lens bin
    const vector& B3nl,  // third-order bias per lens bin
    const vector& BK     // nonlocal bias per lens bin [(c/H0)^2]
  )
{
  set_nuisance_linear_bias(B1);
  set_nuisance_nonlinear_bias_tidal(B2, BS2);
  set_nuisance_magnification_bias(B_MAG);
  set_nuisance_nonlocal_bias(B3nl, BK);
}

// ---------------------------------------------------------------------------
// Set the per-bin redshift-space counterterm
// alpha_2 = nuisance.gb[GB_ALPHA2][i]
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
// Validation: clustering_nbin set, the input of that size, finite
// entries, else critical() + exit(1).
//
// Parameters:
//   A2 - per-bin alpha_2 in h^-2 Mpc^2 (length clustering_nbin)
//
// ---------------------------------------------------------------------------
void set_nuisance_bias_alpha2(const vector& A2)
{
  static constexpr std::string_view fname = "set_nuisance_bias_alpha2"sv;
  debug("{}: {}", fname, errbegins);
  if (0 == redshift.clustering_nbin) [[unlikely]] {
    critical(unsupported_option, fname, "clustering_Nbin", 0);
    exit(1);
  }
  if (redshift.clustering_nbin != static_cast<int>(A2.n_elem)) [[unlikely]] {
    critical(size_mismatch, fname, incompatible_size,
             A2.n_elem, redshift.clustering_nbin);
    exit(1);
  }

  // conversion h^-2 Mpc^2 -> (c/H0)^2 (header above), then store each
  // changed alpha_2 (row 6); a nonfinite entry stops
  const double coverH0_squared = cosmology.coverH0*cosmology.coverH0;
  int cache_update = 0;
  for (int i=0; i<redshift.clustering_nbin; i++) {
    if (!std::isfinite(A2(i))) [[unlikely]] {
      critical(nonfinite_element, fname, i, missing_parameter_hint);
      exit(1);
    }
    const double alpha2 = A2(i)/coverH0_squared;
    if (fdiff(nuisance.gb[GB_ALPHA2][i], alpha2)) {
      cache_update = 1;
      nuisance.gb[GB_ALPHA2][i] = alpha2;
    }
  }

  // redraw the galaxy-bias key only when a stored value changed
  if (1 == cache_update || 1 == force_cache_update_test) {
    nuisance.random_galaxy_bias = RandomNumber::get_instance().get();
  }
  debug("{}: {}", fname, errends);
}

// ---------------------------------------------------------------------------
// Set the per-bin orientation-dependent selection coefficient
// A_sel = nuisance.gb[GB_ASEL][i] (gsel in bias.c states the convention, that
// of Hirata 2009, arXiv:0903.4929; cosmo2D.c projects the term).
//
// A_sel is dimensionless. A_sel = 0 in every bin switches the term off:
// the spectra are then bitwise those of a build without it.
//
// Cache invalidation:
// bumps nuisance.random_galaxy_bias when any value changed (fdiff);
// unchanged input leaves the key alone.
//
// Validation: clustering_nbin set, the input of that size, finite
// entries, else critical() + exit(1).
//
// Parameters:
//   ASEL - per-bin A_sel (length clustering_nbin)
//
// ---------------------------------------------------------------------------
void set_nuisance_bias_selection(const vector& ASEL)
{
  static constexpr std::string_view fname = "set_nuisance_bias_selection"sv;
  debug("{}: {}", fname, errbegins);
  if (0 == redshift.clustering_nbin) [[unlikely]] {
    critical(unsupported_option, fname, "clustering_Nbin", 0);
    exit(1);
  }
  if (redshift.clustering_nbin != static_cast<int>(ASEL.n_elem)) [[unlikely]] {
    critical(size_mismatch, fname, incompatible_size,
             ASEL.n_elem, redshift.clustering_nbin);
    exit(1);
  }

  // store each changed A_sel (row 7); a nonfinite entry stops
  int cache_update = 0;
  for (int i=0; i<redshift.clustering_nbin; i++) {
    if (!std::isfinite(ASEL(i))) [[unlikely]] {
      critical(nonfinite_element, fname, i, missing_parameter_hint);
      exit(1);
    }
    if (fdiff(nuisance.gb[GB_ASEL][i], ASEL(i))) {
      cache_update = 1;
      nuisance.gb[GB_ASEL][i] = ASEL(i);
    }
  }

  // redraw the galaxy-bias key only when a stored value changed
  if (1 == cache_update || 1 == force_cache_update_test) {
    nuisance.random_galaxy_bias = RandomNumber::get_instance().get();
  }
  debug("{}: {}", fname, errends);
}

} // namespace cosmolike_interface
