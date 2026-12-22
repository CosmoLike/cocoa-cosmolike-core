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
// A flip redraws nuisance.random_ia in the C setter, the tag every IA
// consumer (C_ss, C_gs, xi_pm, gamma_t) keys on.
//
// Validation: the value must be 0 or 1, else critical() + exit(1).
//
// Parameters:
//   include_halo_IA - 0 = the init_IA_fastpt model, 1 = halo-model IA
//
// ---------------------------------------------------------------------------
void init_include_halo_IA(const int include_halo_IA)
{
  static constexpr std::string_view fname = "init_include_halo_IA"sv;
  debug("{}: {}", fname, errbegins);
  if (0 != include_halo_IA && 1 != include_halo_IA) {
    critical("{}: invalid include_halo_IA = {}", fname, include_halo_IA);
    exit(1);
  }
  set_include_halo_IA(include_halo_IA);
  debug("{}: {}", fname, errends);
  return;
}

// ---------------------------------------------------------------------------
// Select the intrinsic-alignment model.
//
// Writes nuisance.IA_MODEL (0 = IA_MODEL_NLA, 1 = IA_MODEL_TATT),
// nuisance.IA (redshift dependence: NO_IA, IA_REDSHIFT_BINNING
// or IA_REDSHIFT_EVOLUTION, see IA.h) and nuisance.IA_code (0 = CFASTPT,
// 1 = python FAST-PT fed through set_IA_PS).
//
// A change of any of the three redraws nuisance.random_ia, the IA key.
// The FAST-PT backend also selects the galaxy-bias table, so changing
// IA_code redraws nuisance.random_galaxy_bias.
//
// Validation: values outside these sets are critical() + exit(1).
//
// ---------------------------------------------------------------------------
void init_IA_fastpt(
    const int IA_MODEL,         // NLA or TATT intrinsic-alignment model
    const int IA_REDSHIFT_EVOL, // intrinsic-alignment redshift law
    const int IA_code           // C or Python FAST-PT backend
  )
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
  if (nuisance.IA_code != IA_code) {
    nuisance.random_galaxy_bias = RandomNumber::get_instance().get();
  }

  if (0 == IA_MODEL || 1 == IA_MODEL) {
    nuisance.IA_MODEL = IA_MODEL;
  }
  else [[unlikely]] {
    critical(unsupported_option, fname, "nuisance.IA_MODEL", IA_MODEL);
    exit(1);
  }

  if (IA_NLA_LF == IA_REDSHIFT_EVOL) [[unlikely]] {
    critical("{}: the luminosity-function amplitude (1) has no inputs in "
             "this version. Use 2 (one amplitude per source bin) or 3 "
             "(power law in 1+z)", fname);
    exit(1);
  }
  if (IA_REDSHIFT_EVOL == NO_IA                   ||
      IA_REDSHIFT_EVOL == IA_REDSHIFT_BINNING     ||
      IA_REDSHIFT_EVOL == IA_REDSHIFT_EVOLUTION)
  {
    // A slot can represent a bin amplitude under one law and a power-law
    // exponent under another. This also clears the 3PCF C_t in ia[1][2].
    if (nuisance.IA != IA_REDSHIFT_EVOL) {
      bool had_amplitudes = false;
      for (int row : {IA_ROW_A1, IA_ROW_A2, IA_ROW_BTA}) {
        for (int i=0; i<MAX_SIZE_ARRAYS; i++) {
          had_amplitudes |= 0.0 != nuisance.ia[row][i];
          nuisance.ia[row][i] = 0.0;
        }
      }
      if (had_amplitudes && NO_IA != IA_REDSHIFT_EVOL) {
        spdlog::warn("{}: the IA redshift law changed, so the IA amplitudes "
                     "were set to 0. Call set_nuisance_IA again", fname);
      }
    }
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
// ia[2][i] = b_TA, with a finiteness scan. IA_REDSHIFT_EVOLUTION:
// ia[0][0..1] = (A_ia, eta_ia), ia[1][0..1] = (A2_ia, eta_ia_tt),
// ia[2][0] = b_TA, and the pivot nuisance.oneplusz0_ia = 1.62.
//
// Every call enforces nuisance.c1rhocrit_ia = 0.01389. With NO_IA it
// changes nothing else.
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
// ---------------------------------------------------------------------------
void set_nuisance_IA(
    const vector& A1,  // tidal alignment per bin or (A_ia, eta_ia)
    const vector& A2,  // tidal torque per bin or (A2_ia, eta_ia_tt)
    const vector& BTA  // density weighting per bin or slot 0
  )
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
      critical(size_mismatch, fname, incompatible_size,
             A1.n_elem, redshift.shear_nbin);
      exit(1);
    }
    if (redshift.shear_nbin > static_cast<int>(A2.n_elem)) [[unlikely]] {
      critical(size_mismatch, fname, incompatible_size,
             A2.n_elem, redshift.shear_nbin);
      exit(1);
    }
    if (redshift.shear_nbin > static_cast<int>(BTA.n_elem)) [[unlikely]] {
      critical(size_mismatch, fname, incompatible_size,
             BTA.n_elem, redshift.shear_nbin);
      exit(1);
    }
  }

  // INTRINSIC ALIGNMENT -----------------------------------------
  // This setter writes only the IA_REDSHIFT_BINNING and
  // IA_REDSHIFT_EVOLUTION slots of the header.
  //
  // ia[1][2] = C_t (IA_REDSHIFT_EVOLUTION) is the velocity-shear
  // amplitude of the three-point function (Gomes et al.,
  // arXiv:2601.09133); this setter does not write it, and no two-point
  // code path reads it.

  // A change in the SuperCOSMOS normalization also changes IA spectra.
  int cache_update = 0;
  constexpr double c1_times_rho_critical = 0.01389;
  if (fdiff(nuisance.c1rhocrit_ia, c1_times_rho_critical)) {
    nuisance.c1rhocrit_ia = c1_times_rho_critical;
    cache_update = 1;
  }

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
