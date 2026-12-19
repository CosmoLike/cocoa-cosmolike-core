#include "cosmolike/basics_interface.hpp"
#include "cosmolike/IA_interface.hpp"

#include "cosmolike/basics.h"
#include "cosmolike/structs.h"
#include "cosmolike/IA.h"
#include "cosmolike/cosmo2D.h"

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
// ---------------------------------------------------------------------------
// Switch cosmic shear and galaxy-galaxy lensing to the halo-model
// intrinsic alignments of Fortuna et al. 2021 (halo_model/halo_ia.c) by
// writing structs.c's include_halo_IA through set_include_halo_IA
// (cosmo2D.c). Likelihood yaml key: include_halo_IA.
//
// 0 = the IA model of init_IA_fastpt (the default). 1 = NLA 2-halo for
// red centrals times the red-central fraction and the k window, plus the
// satellites' 1-halo terms (parameters: set_nuisance_ia_halo_cpp,
// halo_model/halo_ia_wrapper.cpp).
//
// Supported: NLA only, Limber gs only, perturbative-bias galaxies only
// (include_HOD_GX = 0).
//
// A flip redraws nuisance.random_ia, the tag every IA consumer (C_ss,
// C_gs, xi_pm, gamma_t) keys on.
//
// Validation: the value must be 0 or 1, else critical() + exit(1).
//
// Parameters:
//   include_halo_IA - 0 = the init_IA_fastpt model, 1 = halo-model IA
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
// 1 = python FAST-PT fed through set_IA_PS).
//
// A change of any of the three redraws nuisance.random_ia, the IA key.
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
    critical(unsupported_option, fname, "nuisance.IA_MODEL", IA_MODEL);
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
    critical(unsupported_option, fname, "nuisance.IA", IA_REDSHIFT_EVOL);
    exit(1);
  }

  if (0 == IA_code || 1 == IA_code) {
    nuisance.IA_code = IA_code;
  }
  else [[unlikely]] {
    critical(unsupported_option, fname, "nuisance.IA_code", IA_code);
    exit(1);
  }
  debug("{}: {}", fname, errends);
  return;
}

// ---------------------------------------------------------------------------
// Set the intrinsic-alignment amplitudes for the active nuisance.IA mode
// (full layout of nuisance.ia at the top of IA.c).
//
// IA_REDSHIFT_BINNING: per-bin ia[0][i] = A1, ia[1][i] = A2,
// ia[2][i] = b_TA, with a NaN scan. IA_REDSHIFT_EVOLUTION:
// ia[0][0..1] = (A_ia, eta_ia), ia[1][0..1] = (A2_ia, eta_ia_tt),
// ia[2][0] = b_TA, and the pivot nuisance.oneplusz0_ia = 1.62.
//
// Every call writes nuisance.c1rhocrit_ia = 0.01389; the other IA modes
// (NO_IA, IA_NLA_LF) change nothing else.
//
// The constants: c1rhocrit_ia is the dimensionless product Cbar1 rho_crit
// of the SuperCOSMOS normalization of the linear alignment amplitude
// (Bridle & King 2007, Cbar1 = 5e-14 h^-2 M_sun^-1 Mpc^3), and
// 1 + z0 = 1.62 puts the pivot of the power law at z0 = 0.62.
//
// Cache invalidation:
// bumps nuisance.random_ia when any stored value
// changed (fdiff); unchanged input leaves the key alone.
//
// Validation: shear_nbin set; each input at least shear_nbin long, or for
// IA_REDSHIFT_EVOLUTION two entries of A1 and A2 and one of BTA; every
// value read finite. Else critical() + exit(1).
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
void set_nuisance_IA(const vector& A1, const vector& A2, const vector& BTA)
{
  static constexpr std::string_view fname = "set_nuisance_IA"sv;
  debug("{}: {}", fname, errbegins);

  // validation: the source bins are set and every input covers them
  if (0 == redshift.shear_nbin) [[unlikely]] {
    critical(unsupported_option, fname, "shear_Nbin", 0);
    exit(1);
  }
  // A power law uses two coefficients per amplitude and one b_TA.
  // Binned amplitudes instead need one value for each source bin.
  if (IA_REDSHIFT_EVOLUTION != nuisance.IA) {
    if (redshift.shear_nbin > static_cast<int>(A1.n_elem)) [[unlikely]] {
      critical(size_mismatch, fname, incompatible_size, A1.n_elem, redshift.shear_nbin);
      exit(1);
    }
    if (redshift.shear_nbin > static_cast<int>(A2.n_elem)) [[unlikely]] {
      critical(size_mismatch, fname, incompatible_size, A2.n_elem, redshift.shear_nbin);
      exit(1);
    }
    if (redshift.shear_nbin > static_cast<int>(BTA.n_elem)) [[unlikely]] {
      critical(size_mismatch, fname, incompatible_size, BTA.n_elem, redshift.shear_nbin);
      exit(1);
    }
  }

  // INTRINSIC ALIGNMENT -----------------------------------------
  // This setter writes only the IA_REDSHIFT_BINNING and
  // IA_REDSHIFT_EVOLUTION slots of the header. The IA_NLA_LF slots
  // ia[0][2..9] (Joachimi et al. 2011, arXiv:1008.3491) are listed with
  // the full layout at the top of IA.c; this setter leaves them alone.
  //
  // ia[1][2] = C_t (IA_REDSHIFT_EVOLUTION) is the velocity-shear
  // amplitude of the three-point function (Gomes et al.,
  // arXiv:2601.09133); this setter does not write it, and no two-point
  // code path reads it.

  // the SuperCOSMOS normalization Cbar1 rho_crit (header above),
  // written on every call
  int cache_update = 0;
  constexpr double c1_times_rho_critical = 0.01389;
  nuisance.c1rhocrit_ia = c1_times_rho_critical;

  // IA_REDSHIFT_BINNING: one (A1, A2, b_TA) triple per source bin
  if (nuisance.IA == IA_REDSHIFT_BINNING)
  {
    for (int i=0; i<redshift.shear_nbin; i++) {
      if (!std::isfinite(A1(i)) || !std::isfinite(A2(i)) ||
          !std::isfinite(BTA(i))) [[unlikely]] {
        critical(nonfinite_element, fname, i, missing_parameter_hint);
        exit(1);
      }

      // store a changed (A1, A2, b_TA) triple and flag the key
      if (fdiff(nuisance.ia[IA_ROW_A1][i],A1(i)) ||
          fdiff(nuisance.ia[IA_ROW_A2][i],A2(i)) ||
          fdiff(nuisance.ia[IA_ROW_BTA][i],BTA(i)))
      {
        nuisance.ia[IA_ROW_A1][i] = A1(i);
        nuisance.ia[IA_ROW_A2][i] = A2(i);
        nuisance.ia[IA_ROW_BTA][i] = BTA(i);
        cache_update = 1;
      }
    }
  }
  else if (nuisance.IA == IA_REDSHIFT_EVOLUTION)
  {
    // the power law reads A1(0), A1(1), A2(0), A2(1) and BTA(0)
    if (A1.n_elem < 2 ||
        A2.n_elem < 2 || BTA.n_elem < 1) [[unlikely]] {
      critical("{}: the IA power law needs two entries of A1 and A2 "
               "(amplitude, redshift exponent) and one b_TA", fname);
      exit(1);
    }
    if (!std::isfinite(A1(0)) ||
        !std::isfinite(A1(1)) ||
        !std::isfinite(A2(0)) ||
        !std::isfinite(A2(1)) ||
        !std::isfinite(BTA(0))) [[unlikely]] {
      critical(nonfinite_element, fname, 0, missing_parameter_hint);
      exit(1);
    }

    // the pivot 1 + z0 of ((1 + z)/(1 + z0))^eta, then store a changed
    // power law and flag the key
    constexpr double one_plus_ia_reference_redshift = 1.62;
    if (fdiff(nuisance.oneplusz0_ia, one_plus_ia_reference_redshift) ||
        fdiff(nuisance.ia[IA_ROW_A1][0],A1(0)) ||
        fdiff(nuisance.ia[IA_ROW_A1][1],A1(1)) ||
        fdiff(nuisance.ia[IA_ROW_A2][0],A2(0)) ||
        fdiff(nuisance.ia[IA_ROW_A2][1],A2(1)) ||
        fdiff(nuisance.ia[IA_ROW_BTA][0],BTA(0)))
    {
      nuisance.oneplusz0_ia = one_plus_ia_reference_redshift;
      nuisance.ia[IA_ROW_A1][0] = A1(0);
      nuisance.ia[IA_ROW_A1][1] = A1(1);
      nuisance.ia[IA_ROW_A2][0] = A2(0);
      nuisance.ia[IA_ROW_A2][1] = A2(1);
      nuisance.ia[IA_ROW_BTA][0] = BTA(0);
      cache_update = 1;
    }
  }

  // redraw the IA key only when a stored value changed
  if(1 == cache_update || 1 == force_cache_update_test) {
    nuisance.random_ia = RandomNumber::get_instance().get();
  }
  debug("{}: {}", fname, errends);
}

} // namespace cosmolike_interface
