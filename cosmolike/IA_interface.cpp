#include "cosmolike/basics_interface.hpp"
#include "cosmolike/IA_interface.hpp"

#include "cosmolike/basics.h"
#include "cosmolike/structs.h"
#include "cosmolike/IA.h"
#include "cosmolike/cosmo2D.h"

#include <cmath>

using namespace std::literals;
using vector = arma::Col<double>;
using spdlog::debug;
using spdlog::critical;

namespace cosmolike_interface
{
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
// Switch cosmic shear and galaxy-galaxy lensing to the halo-model
// intrinsic alignments (Fortuna et al. 2021), writing cosmo2D.c's
// include_halo_IA through set_include_halo_IA: 0 = the IA model of
// init_IA (the default), 1 = NLA 2-halo for red centrals times the
// red-central fraction and the k window, plus the satellites' 1-halo
// terms (parameters: set_nuisance_ia_halo). NLA only; Limber gs only;
// perturbative-bias galaxies only (include_HOD_GX = 0). Likelihood yaml
// key: include_halo_IA. A flip redraws nuisance.random_ia, the tag
// every IA consumer (C_ss, C_gs, xi_pm, gamma_t) keys on.
//
// Validation: the value must be 0 or 1, else critical() + exit(1).
//
// Parameters:
//   include_halo_IA - 0 = the init_IA model, 1 = halo-model IA
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void init_include_halo_IA(const int include_halo_IA)
{
  static constexpr std::string_view fname = "init_include_halo_IA"sv;
  debug("{}: {}", fname, errbegins);
  if (include_halo_IA != 0 && include_halo_IA != 1) {
    critical("{}: invalid include_halo_IA = {}", fname, include_halo_IA);
    exit(1);
  }
  // every IA consumer (C_ss, C_gs and their projections xi_pm,
  // gamma_t) keys on nuisance.random_ia: redraw it on a flip, so none
  // of them serves a value of the other IA model
  if (get_include_halo_IA() != include_halo_IA) {
    set_include_halo_IA(include_halo_IA);
    nuisance.random_ia = RandomNumber::get_instance().get();
  }
  debug("{}: {}", fname, errends);
  return;
}

// ---------------------------------------------------------------------------
// Select the intrinsic-alignment model.
//
// Writes nuisance.IA_MODEL (0 = IA_MODEL_NLA, 1 = IA_MODEL_TATT),
// nuisance.IA (redshift dependence: NO_IA, IA_NLA_LF, IA_REDSHIFT_BINNING
// or IA_REDSHIFT_EVOLUTION, see IA.h) and nuisance.IA_code (0 = CFASTPT,
// 1 = python FAST-PT fed through set_IA_PS). A change of any of the
// three redraws nuisance.random_ia, the key of every IA consumer.
//
// Validation: values outside these sets are critical() + exit(1).
//
// Parameters:
//   IA_MODEL         - 0 = IA_MODEL_NLA, 1 = IA_MODEL_TATT
//   IA_REDSHIFT_EVOL - NO_IA, IA_NLA_LF, IA_REDSHIFT_BINNING or
//                      IA_REDSHIFT_EVOLUTION
//   IA_code          - 0 = CFASTPT, 1 = python FAST-PT via set_IA_PS
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void init_IA_fastpt(
    const int IA_MODEL, const int IA_REDSHIFT_EVOL, const int IA_code)
{
  static constexpr std::string_view fname = "init_IA_fastpt"sv;
  debug("{}: {}", fname, errbegins);
  debug(debugsel, fname, "IA MODEL", IA_MODEL);
  debug(debugsel, fname, "IA REDSHIFT EVOLUTION", IA_REDSHIFT_EVOL);
  debug(debugsel, fname, "IA code", IA_code);

  // every IA consumer keys on nuisance.random_ia: redraw it when the
  // model changes, as init_include_halo_IA does
  if (nuisance.IA_MODEL != IA_MODEL ||
      nuisance.IA != IA_REDSHIFT_EVOL ||
      nuisance.IA_code != IA_code) {
    nuisance.random_ia = RandomNumber::get_instance().get();
  }

  if (0 == IA_MODEL || 1 == IA_MODEL) {
    nuisance.IA_MODEL = IA_MODEL;
  }
  else [[unlikely]] {
    critical(errorns2, fname, "nuisance.IA_MODEL", IA_MODEL);
    exit(1);
  }

  if (IA_REDSHIFT_EVOL == NO_IA                   ||
      IA_REDSHIFT_EVOL == IA_NLA_LF               ||
      IA_REDSHIFT_EVOL == IA_REDSHIFT_BINNING     ||
      IA_REDSHIFT_EVOL == IA_REDSHIFT_EVOLUTION)
  {
    nuisance.IA = IA_REDSHIFT_EVOL;
  }
  else [[unlikely]] {
    critical(errorns2, fname, "nuisance.IA", IA_REDSHIFT_EVOL);
    exit(1);
  }

  if (0 == IA_code || 1 == IA_code) {
    nuisance.IA_code = IA_code;
  }
  else [[unlikely]] {
    critical(errorns2, fname, "nuisance.IA_code", IA_code);
    exit(1);
  }
  debug("{}: {}", fname, errends);
  return;
}

// ---------------------------------------------------------------------------
// Set the intrinsic-alignment amplitudes for the active nuisance.IA mode
// (array layout in the block comment below).
//
// IA_REDSHIFT_BINNING: per-bin ia[0][i] = A1, ia[1][i] = A2, ia[2][i] =
// b_TA, with a NaN scan. IA_REDSHIFT_EVOLUTION: ia[0][0..1] = (A_ia,
// eta_ia), ia[1][0..1] = (A2_ia, eta_ia_tt), ia[2][0] = b_TA, and the
// pivot nuisance.oneplusz0_ia = 1.62. Every call writes
// nuisance.c1rhocrit_ia = 0.01389; other IA modes change nothing else.
//
// Cache invalidation:
// bumps nuisance.random_ia when any stored value
// changed (fdiff); unchanged input leaves the key alone.
//
// Validation: shear_nbin set and each input at least shear_nbin long, else
// critical() + exit(1).
//
// Parameters:
//   A1  - tidal-alignment amplitudes: per bin, or (A_ia, eta_ia) in
//         slots 0-1 for IA_REDSHIFT_EVOLUTION
//   A2  - tidal-torque amplitudes: per bin, or (A2_ia, eta_ia_tt)
//   BTA - b_TA amplitudes: per bin, or slot 0 only
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void set_nuisance_IA(vector A1, vector A2, vector BTA)
{
  static constexpr std::string_view fname = "set_nuisance_IA"sv;
  debug("{}: {}", fname, errbegins);
  if (0 == redshift.shear_nbin) [[unlikely]] {
    critical(errorns2, fname, "shear_Nbin", 0);
    exit(1);
  }
  if (redshift.shear_nbin > static_cast<int>(A1.n_elem)) [[unlikely]] {
    critical(errorsz1d, fname, erriiwz, A1.n_elem, redshift.shear_nbin);
    exit(1);
  }
  if (redshift.shear_nbin > static_cast<int>(A2.n_elem)) [[unlikely]] {
    critical(errorsz1d, fname, erriiwz, A2.n_elem, redshift.shear_nbin);
    exit(1);
  }
  if (redshift.shear_nbin > static_cast<int>(BTA.n_elem)) [[unlikely]] {
    critical(errorsz1d, fname, erriiwz, BTA.n_elem, redshift.shear_nbin);
    exit(1);
  }
  // INTRINSIC ALIGNMENT -----------------------------------------
  // ia[0][0] = A_ia          if(IA_NLA_LF || IA_REDSHIFT_EVOLUTION)
  // ia[0][1] = eta_ia        if(IA_NLA_LF || IA_REDSHIFT_EVOLUTION)
  // ia[0][2] = eta_ia_highz  if(IA_NLA_LF, Joachimi2012)
  // ia[0][3] = beta_ia       if(IA_NLA_LF, Joachimi2012)
  // ia[0][4] = LF_alpha      if(IA_NLA_LF, Joachimi2012)
  // ia[0][5] = LF_P          if(IA_NLA_LF, Joachimi2012)
  // ia[0][6] = LF_Q          if(IA_NLA_LF, Joachimi2012)
  // ia[0][7] = LF_red_alpha  if(IA_NLA_LF, Joachimi2012)
  // ia[0][8] = LF_red_P      if(IA_NLA_LF, Joachimi2012)
  // ia[0][9] = LF_red_Q      if(IA_NLA_LF, Joachimi2012)
  // ------------------
  // ia[1][0] = A2_ia        if IA_REDSHIFT_EVOLUTION
  // ia[1][1] = eta_ia_tt    if IA_REDSHIFT_EVOLUTION
  // ia[1][2] = C_t          if IA_REDSHIFT_EVOLUTION (velocity-shear
  //           amplitude of the three-point function, Gomes et al.,
  //           arXiv:2601.09133; read by no two-point code path)
  // ------------------
  // ia[2][MAX_SIZE_ARRAYS] = b_ta_z[MAX_SIZE_ARRAYS]

  int cache_update = 0;
  constexpr double c1_times_rho_critical = 0.01389;
  nuisance.c1rhocrit_ia = c1_times_rho_critical;

  if (nuisance.IA == IA_REDSHIFT_BINNING)
  {
    for (int i=0; i<redshift.shear_nbin; i++) {
      if (std::isnan(A1(i)) || std::isnan(A2(i)) ||
          std::isnan(BTA(i))) [[unlikely]] {
        critical(errnance2, fname, i, errnance);
        exit(1);
      }
      if (fdiff(nuisance.ia[0][i],A1(i)) ||
          fdiff(nuisance.ia[1][i],A2(i)) ||
          fdiff(nuisance.ia[2][i],BTA(i)))
      {
        nuisance.ia[0][i] = A1(i);
        nuisance.ia[1][i] = A2(i);
        nuisance.ia[2][i] = BTA(i);
        cache_update = 1;
      }
    }
  }
  else if (nuisance.IA == IA_REDSHIFT_EVOLUTION)
  {
    // the power law reads A1(0), A1(1), A2(0), A2(1) and BTA(0)
    if (A1.n_elem < 2 ||
        A2.n_elem < 2) [[unlikely]] {
      critical("{}: the IA power law needs two entries of A1 and A2 "
               "(amplitude, redshift exponent)", fname);
      exit(1);
    }
    if (std::isnan(A1(0)) ||
        std::isnan(A1(1)) ||
        std::isnan(A2(0)) ||
        std::isnan(A2(1)) ||
        std::isnan(BTA(0))) [[unlikely]] {
      critical(errnance2, fname, 0, errnance);
      exit(1);
    }
    constexpr double one_plus_ia_reference_redshift = 1.62;
    nuisance.oneplusz0_ia = one_plus_ia_reference_redshift;
    if (fdiff(nuisance.ia[0][0],A1(0)) ||
        fdiff(nuisance.ia[0][1],A1(1)) ||
        fdiff(nuisance.ia[1][0],A2(0)) ||
        fdiff(nuisance.ia[1][1],A2(1)) ||
        fdiff(nuisance.ia[2][0],BTA(0)))
    {
      nuisance.ia[0][0] = A1(0);
      nuisance.ia[0][1] = A1(1);
      nuisance.ia[1][0] = A2(0);
      nuisance.ia[1][1] = A2(1);
      nuisance.ia[2][0] = BTA(0);
      cache_update = 1;
    }
  }
  if(1 == cache_update || 1 == force_cache_update_test) {
    nuisance.random_ia = RandomNumber::get_instance().get();
  }
  debug("{}: {}", fname, errends);
}

} // namespace cosmolike_interface
