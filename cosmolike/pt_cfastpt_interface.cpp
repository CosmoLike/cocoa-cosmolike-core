#include "cosmolike/basics_interface.hpp"
#include "cosmolike/pt_cfastpt_interface.hpp"

#include "cosmolike/basics.h"
#include "cosmolike/structs.h"
#include "cosmolike/pt_cfastpt.h"

#include <climits>
#include <cmath>
#include <cstdlib>

using namespace std::literals;
using vector = arma::Col<double>;
using spdlog::debug;
using spdlog::critical;

namespace cosmolike_interface
{
// ---------------------------------------------------------------------------
// Set the C-FAST-PT internal (convolution) grid as a fraction of the output
// table: Ntable.FPT_internal_accuracy_boost = internal_boost. 1.0 keeps the
// two grids equal (the exact reference path); smaller values run the FFTLog
// convolutions on fewer points and cubic-spline upsample onto the output
// table (see pt_cfastpt.c: fpt_regrid).
//
// Cache invalidation:
// bumps Ntable.random.
//
// Validation: internal_boost > 0, else critical() + exit(1).
//
// init_accuracy_boost (the catch-all) also scales this knob, from a
// baseline captured at its first call after initial_setup; calling
// this setter afterwards overwrites the boosted value.
//
// Parameters:
//   internal_boost - internal-grid fraction of the output grid (> 0)
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void init_fpt_internal_boost(const double internal_boost)
{
  static constexpr std::string_view fname = "init_fpt_internal_boost"sv;
  debug("{}: {}", fname, errbegins);
  if (!(std::isfinite(internal_boost) && internal_boost > 0)) {
    critical("{}: invalid internal_boost = {}", fname, internal_boost);
    exit(1);
  }
  Ntable.FPT_internal_accuracy_boost = internal_boost;
  Ntable.random = RandomNumber::get_instance().get(); // update cache
  debug("{}: {}", fname, errends);
  return;
}

// ---------------------------------------------------------------------------
// Refine the output k grid of C FAST-PT (pt_cfastpt.c, get_FPT_IA and
// get_FPT_bias): N = (1100 + 200 * FPTboost) * refinement nodes over the
// fixed k range, so every node of the refinement-1 grid stays a node.
// The yaml key fastpt_refinement. The internal convolution grid follows
// N through Ntable.FPT_internal_accuracy_boost, and the Kaiser tables
// (get_FPT_kaiser) keep their own grid.
//
// Why a separate knob: the TATT and one-loop galaxy-bias spectra are
// read from this table by linear interpolation in ln k, and a test of
// that grid alone keeps every other table at accuracyboost 1.
//
// Cache invalidation:
// bumps Ntable.random.
//
// Validation: 1 <= refinement <= 16, else critical() + exit(1).
//
// Parameters:
//   refinement - integer multiplier of the output grid intervals
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void init_fastpt_refinement(const int refinement)
{
  static constexpr std::string_view fname = "init_fastpt_refinement"sv;
  debug("{}: {}", fname, errbegins);
  if (refinement < 1 || refinement > 16) {
    critical("{}: refinement = {} must be an integer in [1, 16]",
             fname, refinement);
    exit(1);
  }
  Ntable.FPT_refinement = refinement;
  Ntable.random = RandomNumber::get_instance().get(); // update cache
  debug("{}: {}", fname, errends);
  return;
}

// Size of the C FAST-PT output grid used by the next table build.
int get_fastpt_nodes()
{
  return (1100 + 200*Ntable.FPTboost)*Ntable.FPT_refinement;
}

// ---------------------------------------------------------------------------
// Install the python FAST-PT intrinsic-alignment tables (nuisance.IA_code
// = 1 path), replacing FPTIA.tab wholesale.
//
// Units: input k in h/Mpc, spectra in (Mpc/h)^3; stored as k * coverH0 and
// P / coverH0^3 (FPTIA_K holds k, all other rows hold spectra).
//
// The rebuild is skipped when N, k_min, k_max, k_cutoff and every table
// entry match the stored values (fdiff). On update: frees a separate
// internal table only, then the output table (see the aliasing comment
// below), reallocates tab as 12 x N, re-aliases tab_int = tab and
// N_int = N, and bumps nuisance.random_ia so the C_ell caches recompute.
// get_FPT_IA (pt_cfastpt.c, the IA_code = 0 path) detects the replaced
// table through its owned-table pointer and rebuilds its own grid on its
// next call.
//
// Validation: PS must hold exactly 12 x N elements (out-of-bounds guard,
// see below) and no NaN entries, else critical() + exit(1).
//
// Parameters:
//   PS     - flattened 12 x N table, row-major (FPTIA_K = k grid)
//   kmin   - lower k edge (h/Mpc)
//   kmax   - upper k edge (h/Mpc)
//   cutoff - high-k cutoff (h/Mpc)
//   N      - number of k points per row
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void set_IA_PS(
    vector PS,
    const double kmin,
    const double kmax,
    const double cutoff,
    const int N
  )
{
  static constexpr std::string_view fname = "set_IA_PS"sv;
  // The Python table contains ten IA spectra, k and P_lin. Only
  // FPTIA_K is converted as a wavenumber.
  constexpr int NIAPS = 12;
  const double coverH0 = cosmology.coverH0;
  const double coverH0cube = coverH0*coverH0*coverH0;

  // Both loops below index PS[i*N+j] up to NIAPS*N, and arma's
  // operator[] does not bounds-check in release builds: a sender
  // whose row count disagrees with NIAPS would be read out of
  // bounds silently (see the NBIAS comment in set_bias_PS for the
  // abort that mismatch caused). Refuse mismatched input instead.
  if (N <= 0 || N > INT_MAX / NIAPS) [[unlikely]] {
    critical("{}: invalid FAST-PT row length N = {}", fname, N);
    exit(1);
  }
  if (PS.n_elem != static_cast<arma::uword>(NIAPS) * N) [[unlikely]] {
    critical("{}: PS has {} elements; expected NIAPS x N = {} x {} = {}",
             fname, PS.n_elem, NIAPS, N, NIAPS * N);
    exit(1);
  }

  int cache_update = 0;
  if (NULL == FPTIA.tab ||
      FPTIA.N != N ||
      fdiff(FPTIA.krange[RANGE_MIN], kmin * coverH0 ) ||
      fdiff(FPTIA.krange[RANGE_MAX], kmax * coverH0) ||
      fdiff(FPTIA.k_cutoff, cutoff * coverH0)) {
    cache_update = 1;
  }
  else {
    for (int i=0; i<NIAPS; i++) {
      for (int j=0; j<FPTIA.N; j++) {
        if (i != FPTIA_K) {
          if (fdiff(FPTIA.tab[i][j],PS[i*FPTIA.N+j]/(coverH0cube))) {
            cache_update = 1;
            break;
          }
        }
        else {
          if (fdiff(FPTIA.tab[i][j],PS[i*FPTIA.N+j]*coverH0)) { // k
            cache_update = 1;
            break;
          }
        }
      }
      if (cache_update) {
        break;
      }
    }
  }
  if (1 == cache_update || 1 == force_cache_update_test) {
    FPTIA.krange[RANGE_MIN]  = kmin * coverH0;     // input in units of h/Mpc
    FPTIA.krange[RANGE_MAX]  = kmax * coverH0;     // input in units of h/Mpc
    FPTIA.N      = N;
    FPTIA.sigma4 = 0.0;                // Not relevant for IA
    FPTIA.k_cutoff = cutoff * coverH0; // input in units of h/Mpc
    // FPTIA.tab_int aliases FPTIA.tab after a cfastpt call at the default
    // internal boost; free a separate internal table only, and re-alias it
    // to the new table (freeing tab alone would leave tab_int dangling, and
    // the next cfastpt rebuild would free it a second time: a malloc abort).
    if (FPTIA.tab_int != NULL && FPTIA.tab_int != FPTIA.tab) {
      free(FPTIA.tab_int);
    }
    if (FPTIA.tab != NULL) {
      free(FPTIA.tab);
    }
    FPTIA.tab = (double**) malloc2d(NIAPS, FPTIA.N);
    FPTIA.tab_int = FPTIA.tab;
    FPTIA.N_int = FPTIA.N;

    for (int i=0; i<NIAPS; i++) {
      for (int j=0; j<FPTIA.N; j++) {
        if (std::isnan(PS[i*FPTIA.N+j])) [[unlikely]] {
          critical("{}: {}", fname, errnanit);
          exit(1);
        }
        if (i != FPTIA_K) {
          FPTIA.tab[i][j] = PS[i*FPTIA.N+j] / (coverH0cube);
        }
        else {
          FPTIA.tab[i][j] = PS[i*FPTIA.N+j] * coverH0; // k
        }
      }
    }
    nuisance.random_ia = RandomNumber::get_instance().get();
  }
  set_FPT_IA_from_python();
}

// ---------------------------------------------------------------------------
// Install the python FAST-PT galaxy-bias tables (nuisance.IA_code = 1
// path), replacing FPTbias.tab wholesale.
//
// Units: input k in h/Mpc and spectra in (Mpc/h)^3; stored as k * coverH0,
// P / coverH0^3 (FPTBIAS_K holds k) and sigma4 / coverH0^3.
//
// The rebuild is skipped when N, k_min, k_max, k_cutoff, sigma4 and every
// table entry match the stored values (fdiff). On update: frees a separate
// internal table only, then the output table (see the aliasing comment
// below), reallocates tab as 8 x N, re-aliases tab_int = tab and N_int = N,
// and bumps nuisance.random_galaxy_bias so the C_ell caches recompute.
// get_FPT_bias (pt_cfastpt.c, the IA_code = 0 path) detects the replaced
// table through its owned-table pointer and rebuilds its own grid on its
// next call.
//
// Validation: PS must hold exactly 8 x N elements (see the NBIAS comment
// below for the abort a mismatch caused) and no NaN entries, else
// critical() + exit(1).
//
// Parameters:
//   PS     - flattened 8 x N table, row-major (FPTBIAS_K = k grid)
//   kmin   - lower k edge (h/Mpc)
//   kmax   - upper k edge (h/Mpc)
//   cutoff - high-k cutoff (h/Mpc)
//   sigma4 - FAST-PT sigma^4 constant (stored / coverH0^3)
//   N      - number of k points per row
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void set_bias_PS(
    vector PS,
    const double kmin,
    const double kmax,
    const double cutoff,
    const double sigma4,
    const int N
  )
{
  static constexpr std::string_view fname = "set_bias_PS"sv;
  // The Python bias table contains six spectra, k and P_lin. Only
  // FPTBIAS_K is converted as a wavenumber. A larger row count
  // (such as NIAPS = 12 of set_IA_PS) would make the two scan loops
  // read PS[i*N+j] past the end of the input vector (arma operator[]
  // does not bounds-check in release builds): whenever the heap bytes
  // there happen to encode a NaN, the isnan tripwire below kills the
  // process - a nondeterministic, machine-load-dependent abort - and
  // the garbage rows defeat the cache comparison below, so the table
  // is freed and rebuilt every evaluation. Galaxy-shear uses FPTBIAS_D1D2,
  // FPTBIAS_D1S2 and FPTBIAS_D1P3 (GS_BIAS_SRC in cosmo2D.c).
  // Galaxy clustering uses all six spectra.
  constexpr int NBIAS = 8;
  const double coverH0  = cosmology.coverH0;
  const double coverH0cube = coverH0*coverH0*coverH0;

  // same refusal as set_IA_PS: a row-count mismatch must fail loudly
  // here, not as an out-of-bounds read inside the loops
  if (N <= 0 || N > INT_MAX / NBIAS) [[unlikely]] {
    critical("{}: invalid FAST-PT row length N = {}", fname, N);
    exit(1);
  }
  if (PS.n_elem != static_cast<arma::uword>(NBIAS) * N) [[unlikely]] {
    critical("{}: PS has {} elements; expected NBIAS x N = {} x {} = {}",
             fname, PS.n_elem, NBIAS, N, NBIAS * N);
    exit(1);
  }

  int cache_update = 0;
  if (NULL == FPTbias.tab ||
      FPTbias.N != N ||
      fdiff(FPTbias.krange[RANGE_MIN], kmin * coverH0) ||
      fdiff(FPTbias.krange[RANGE_MAX], kmax * coverH0) ||
      fdiff(FPTbias.k_cutoff, cutoff * coverH0) ||
      fdiff(FPTbias.sigma4, sigma4 / (coverH0cube))) {
    cache_update = 1;
  }
  else {
    for (int i=0; i<NBIAS; i++)  {
      for (int j=0; j<FPTbias.N; j++) {
        if (i != FPTBIAS_K) {
          if(fdiff(FPTbias.tab[i][j],PS[i*FPTbias.N+j]/(coverH0cube))) {
            cache_update = 1;
            break;
          }
        }
        else {
          if(fdiff(FPTbias.tab[i][j],PS[i*FPTbias.N+j]*coverH0)) { // k
            cache_update = 1;
            break;
          }
        }
      }
      if (cache_update) {
        break;
      }
    }
  }

  if (1 == cache_update || 1 == force_cache_update_test) {
    FPTbias.N        = N;
    FPTbias.krange[RANGE_MIN]    = kmin * coverH0;    // input in units of h/Mpc
    FPTbias.krange[RANGE_MAX]    = kmax * coverH0;    // input in units of h/Mpc
    FPTbias.k_cutoff = cutoff *coverH0; // input in units of h/Mpc
    FPTbias.sigma4   = sigma4 / (coverH0cube);
    // FPTbias.tab_int aliases FPTbias.tab after a cfastpt call at the default
    // internal boost; free a separate internal table only, and re-alias it
    // to the new table (freeing tab alone would leave tab_int dangling, and
    // the next cfastpt rebuild would free it a second time: a malloc abort).
    if (FPTbias.tab_int != NULL && FPTbias.tab_int != FPTbias.tab) {
      free(FPTbias.tab_int);
    }
    if (FPTbias.tab != NULL) {
      free(FPTbias.tab);
    }
    FPTbias.tab = (double**) malloc2d(NBIAS, FPTbias.N);
    FPTbias.tab_int = FPTbias.tab;
    FPTbias.N_int = FPTbias.N;

    for (int i=0; i<NBIAS; i++)  {
      for (int j=0; j<FPTbias.N; j++) {
        if (std::isnan(PS[i*FPTbias.N + j])) [[unlikely]] {
          critical("{}: {}", fname, errnanit);
          exit(1);
        }
        if (i != FPTBIAS_K) {
          FPTbias.tab[i][j] = PS[i*FPTbias.N+j] / (coverH0cube);
        }
        else {
          FPTbias.tab[i][j] = PS[i*FPTbias.N+j] * coverH0; // k
        }
      }
    }
    nuisance.random_galaxy_bias = RandomNumber::get_instance().get();
  }
  set_FPT_bias_from_python();
}

// Capture the internal fraction once, after any project-specific setter.
// A later explicit setter replaces the current fraction, as before.
static double fpt_boost_base = 0.0;

// Set the FAST-PT internal fraction and output grid boost.
void apply_pt_cfastpt_accuracy_boost(const double accuracy_boost)
{
  if (0 == fpt_boost_base) {
    fpt_boost_base = Ntable.FPT_internal_accuracy_boost;
  }
  Ntable.FPT_internal_accuracy_boost = fpt_boost_base*accuracy_boost;

  if (accuracy_boost > 1.0) {
    Ntable.FPTboost = static_cast<int>(accuracy_boost-1.0);
  }
  else {
    Ntable.FPTboost = 0;
  }
}

void reset_pt_cfastpt_accuracy_baseline()
{
  fpt_boost_base = 0.0;
}

} // namespace cosmolike_interface
