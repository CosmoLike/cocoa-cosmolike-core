#include "cosmolike/basics_interface.hpp"
#include "cosmolike/pt_cfastpt_interface.hpp"

#include "cosmolike/basics.h"
#include "cosmolike/structs.h"
#include "cosmolike/pt_cfastpt.h"

#include <climits>
#include <cmath>
#include <cstdlib>

// "..."sv (std::literals) makes a std::string_view of a string literal,
// with no copy or allocation. [[unlikely]] (C++20) marks an error branch
// as rare: an optimizer hint that changes no result.
using namespace std::literals;
using vector = arma::Col<double>;
using spdlog::debug;
using spdlog::critical;

namespace cosmolike_interface
{
// Check a FAST-PT grid before a setter or the boost stores it:
//   - output = (1100 + 200 boost) refinement nodes (get_fastpt_nodes),
//     at least 4;
//   - inner = ceil(output * fraction) internal convolution nodes, at
//     least 3 (pt_cfastpt.c rounds it up to even, so inner + 1 bounds
//     the grid it allocates);
//   - the Kaiser output grid of get_FPT_kaiser, 4 x 680 (1 + boost).
// FAST-PT extrapolates and zero-pads both ends (N_extrap_low/high and N_pad of
// pt_cfastpt.c), and its FFTs use twice the padded length. Each length
// and twice the padded length must fit in a signed int. The notebook
// checks the same predicate before changing the current model.
bool valid_fpt_grid(
    const double fraction, // internal to output FAST-PT grid ratio
    const int boost,       // global output grid multiplier
    const int refinement   // local output-grid interval multiplier
  )
{
  const double output = (1100.0 + 200.0*boost)*refinement;
  const double inner = std::ceil(output*fraction);
  const double padded = inner + 1.0 +
      2.0*std::ceil(1500.0*(inner + 1.0)/output) +
      2.0*std::ceil(500.0*(inner + 1.0)/output);
  return std::isfinite(padded) && output >= 4 && output <= INT_MAX &&
      inner >= 3 && 3.0*(inner + 1.0) <= INT_MAX &&
      2720.0*(1.0 + boost) <= INT_MAX && padded <= INT_MAX/2;
}

static void validate_fpt_grid(double fraction, int boost, int refinement)
{
  if (!valid_fpt_grid(fraction, boost, refinement)) {
    const double output = (1100.0 + 200.0*boost)*refinement;
    critical("Invalid FAST-PT grid with {} output and {} internal nodes",
             output, std::ceil(output*fraction));
    exit(1);
  }
}

// The first global boost of a setup fixes the reference fraction for
// later boosts. A diagnostic can run earlier, so remember the setup
// value before it substitutes a temporary convolution grid.
static uint64_t baseline_epoch = 0;
static double fpt_boost_base = 0.0;
static bool global_boost_applied = false;

static void capture_fpt_baseline()
{
  if (baseline_epoch != ntable_reset_epoch) {
    fpt_boost_base = Ntable.FPT_internal_accuracy_boost;
    baseline_epoch = ntable_reset_epoch;
    global_boost_applied = false;
  }
}

// ---------------------------------------------------------------------------
// Set the C-FAST-PT internal (convolution) grid as a fraction of the output
// table: Ntable.FPT_internal_accuracy_boost = internal_boost.
//
// 1.0 keeps the two grids equal (the exact reference path); smaller values
// run the FFTLog convolutions on fewer points and cubic-spline upsample
// onto the output table (see pt_cfastpt.c: fpt_regrid).
//
// Cache invalidation:
// bumps Ntable.random.
//
// Validation: internal_boost finite and > 0, and the grid it gives with
// the current Ntable.FPTboost and FPT_refinement accepted by
// validate_fpt_grid; else critical() + exit(1).
//
// apply_pt_cfastpt_accuracy_boost (a step of the project's
// init_accuracy_boost binding) also scales this fraction, from the value
// configured for this setup before its first global boost:
//   - a value set here before that first boost becomes the baseline;
//   - a value set after a boost applies until the next boost, which
//     scales the saved baseline again.
//
// Parameters:
//   internal_boost - internal-grid fraction of the output grid (> 0)
//
// ---------------------------------------------------------------------------
void init_fpt_internal_boost(const double internal_boost)
{
  static constexpr std::string_view fname = "init_fpt_internal_boost"sv;
  debug("{}: {}", fname, errbegins);
  if (!(std::isfinite(internal_boost) && internal_boost > 0)) {
    critical("{}: invalid internal_boost = {}", fname, internal_boost);
    exit(1);
  }
  validate_fpt_grid(internal_boost, Ntable.FPTboost, Ntable.FPT_refinement);
  capture_fpt_baseline();
  if (!global_boost_applied) {
    fpt_boost_base = internal_boost;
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
// Likelihood yaml key: fastpt_refinement.
//
// The internal convolution grid follows N through
// Ntable.FPT_internal_accuracy_boost, and the Kaiser tables
// (get_FPT_kaiser) keep their own grid.
//
// Why a separate knob: the TATT and one-loop galaxy-bias spectra are
// read from this table by linear interpolation in ln k, and a test of
// that grid alone keeps every other table at accuracyboost 1.
//
// Cache invalidation:
// bumps Ntable.random.
//
// Validation: 1 <= refinement <= 16, and the grid it gives with the
// current fraction and Ntable.FPTboost accepted by validate_fpt_grid;
// else critical() + exit(1).
//
// Parameters:
//   refinement - integer multiplier of the output grid intervals
//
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
  validate_fpt_grid(Ntable.FPT_internal_accuracy_boost, Ntable.FPTboost,
                    refinement);
  Ntable.FPT_refinement = refinement;
  Ntable.random = RandomNumber::get_instance().get(); // update cache
  debug("{}: {}", fname, errends);
  return;
}

// Diagnostic comparisons select a complete grid in one call, independent
// of the global accuracy boost. Validate the final tuple before mutation
// and leave the other accuracy settings and the global boost baseline
// alone.
void init_cfastpt_diagnostic_grid(
    const double internal_boost,
    const int refinement,
    const int fpt_boost
  )
{
  if (!std::isfinite(internal_boost) || internal_boost <= 0.0 ||
      refinement < 1 || refinement > 16 || fpt_boost < 0) {
    critical("Invalid diagnostic FAST-PT grid: internal_boost = {}, "
             "refinement = {}, fpt_boost = {}",
             internal_boost, refinement, fpt_boost);
    exit(1);
  }
  validate_fpt_grid(internal_boost, fpt_boost, refinement);
  capture_fpt_baseline();
  Ntable.FPT_internal_accuracy_boost = internal_boost;
  Ntable.FPT_refinement = refinement;
  Ntable.FPTboost = fpt_boost;
  Ntable.random = RandomNumber::get_instance().get();
}

// ---------------------------------------------------------------------------
// Number of nodes N of the C FAST-PT output grid that the next
// get_FPT_IA / get_FPT_bias rebuild allocates:
//
//   N = (1100 + 200 * Ntable.FPTboost) * Ntable.FPT_refinement
//
// the same expression as in pt_cfastpt.c. Reads Ntable only; no side
// effects. Tests use it to size their expectations.
//
// Returns:
//   the output grid size N
// ---------------------------------------------------------------------------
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
// Keep the allocation when the grid and the converted data agree, including
// N, k_min, k_max, k_cutoff and every entry (fdiff).
//
// On update: frees a separate internal table only, then the output table
// (see the aliasing comment below), reallocates tab as 12 x N, re-aliases
// tab_int = tab and N_int = N, and bumps nuisance.random_ia so the C_ell
// caches recompute.
//
// Every call, skipped or not, marks the table as Python-installed
// (set_FPT_IA_from_python), the mark that FPT_IA_tables requires with
// IA_code = 1. get_FPT_IA (pt_cfastpt.c, the IA_code = 0 path) sees the
// mark and its owned-table pointer and rebuilds its own grid.
//
// Validation, each failure critical() + exit(1): kmin > 0, kmax > kmin,
// kmax and cutoff finite in code units, every PS entry finite; 2 <= N <=
// INT_MAX/12; PS holding exactly 12 x N elements (out-of-bounds guard,
// see below).
//
// Parameters:
//   PS     - flattened 12 x N table, row-major (FPTIA_K = k grid)
//   kmin   - lower k edge (h/Mpc)
//   kmax   - upper k edge (h/Mpc)
//   cutoff - high-k cutoff (h/Mpc); stored and compared only, no table
//            reader uses it
//   N      - number of k points per row
//
// ---------------------------------------------------------------------------
void set_IA_PS(
    const vector& PS,    // IA FAST-PT spectra [12, N], row-major
    const double kmin,   // minimum wavenumber [h/Mpc]
    const double kmax,   // maximum wavenumber [h/Mpc]
    const double cutoff, // stored cutoff [h/Mpc]; not read by table
    const int N          // wavenumber nodes per spectrum
  )
{
  static constexpr std::string_view fname = "set_IA_PS"sv;
  // The Python table contains ten IA spectra, k and P_lin. Only
  // FPTIA_K is converted as a wavenumber.
  constexpr int NIAPS = 12;
  const double coverH0 = cosmology.coverH0;
  const double coverH0cube = coverH0*coverH0*coverH0;

  // The k range must be ordered and positive, and every value finite.
  if (!(kmin > 0.0) || !(kmax > kmin) ||
      !std::isfinite(kmax*coverH0) || !std::isfinite(cutoff*coverH0) ||
      !PS.is_finite()) {
    critical("{}: invalid frequency range or nonfinite table", fname);
    exit(1);
  }
  // Linear interpolation needs two neighboring nodes. With one node
  // the upper-end interval starts at N-2, before the first row entry.
  // Both loops below index PS[i*N+j] up to NIAPS*N, and arma's
  // operator[] does not bounds-check in release builds: a sender whose
  // row count disagrees with NIAPS would be read out of bounds silently
  // (see the NBIAS comment in set_bias_PS). Refuse mismatched input.
  if (N < 2 || N > INT_MAX / NIAPS) [[unlikely]] {
    critical("{}: invalid FAST-PT row length N = {}. Need 2 to {} nodes",
             fname, N, INT_MAX / NIAPS);
    exit(1);
  }
  if (PS.n_elem != static_cast<arma::uword>(NIAPS) * N) [[unlikely]] {
    critical("{}: PS has {} elements; expected NIAPS x N = {} x {} = {}",
             fname, PS.n_elem, NIAPS, N, NIAPS * N);
    exit(1);
  }

  // cache check: a different grid, or any converted entry that differs
  // from the stored table, requests the rebuild
  int cache_update = 0;
  if (NULL == FPTIA.tab ||
      FPTIA.N != N ||
      fdiff(FPTIA.krange[RANGE_MIN], kmin * coverH0 ) ||
      fdiff(FPTIA.krange[RANGE_MAX], kmax * coverH0) ||
      fdiff(FPTIA.k_cutoff, cutoff * coverH0)) {
    cache_update = 1;
  }
  else {
    // same grid: compare each entry (k times coverH0, spectra / coverH0^3)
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
      // the break above leaves the j loop only: leave the rows too
      if (cache_update) {
        break;
      }
    }
  }

  // rebuild: the grid in code units, a fresh 12 x N table, converted entries
  const bool rebuild = (1 == cache_update || 1 == force_cache_update_test);
  if (rebuild) {
    FPTIA.krange[RANGE_MIN]  = kmin * coverH0;     // input in units of h/Mpc
    FPTIA.krange[RANGE_MAX]  = kmax * coverH0;     // input in units of h/Mpc
    FPTIA.N      = N;
    FPTIA.sigma4 = 0.0;                // Not relevant for IA
    FPTIA.k_cutoff = cutoff * coverH0; // input in units of h/Mpc
    // FPTIA.tab_int aliases FPTIA.tab after a cfastpt call at the default
    // internal boost: free a separate internal table only, and re-alias
    // it. Freeing tab alone would leave tab_int dangling, and the next
    // cfastpt rebuild would free it a second time (a malloc abort).
    if (NULL != FPTIA.tab_int && FPTIA.tab_int != FPTIA.tab) {
      free(FPTIA.tab_int);
    }
    if (NULL != FPTIA.tab) {
      free(FPTIA.tab);
    }
    FPTIA.tab = (double**) malloc2d(NIAPS, FPTIA.N);
    FPTIA.tab_int = FPTIA.tab;
    FPTIA.N_int = FPTIA.N;

    // Copy values already checked for finiteness, with unit conversion.
    for (int i=0; i<NIAPS; i++) {
      for (int j=0; j<FPTIA.N; j++) {
        if (std::isnan(PS[i*FPTIA.N+j])) [[unlikely]] {
          critical("{}: {}", fname, interpolation_nonfinite);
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
  }

  // Reuse matching rows. When Python takes over a native table, the
  // previous projection can still refer to an earlier Python spectrum.
  if (rebuild || !is_FPT_IA_from_python()) {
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
// Keep the allocation when the grid and the converted data agree, including
// N, k_min, k_max, k_cutoff, sigma4 and every entry (fdiff).
//
// On update: frees a separate internal table only, then the output table
// (see the aliasing comment below), reallocates tab as 8 x N, re-aliases
// tab_int = tab and N_int = N, and bumps nuisance.random_galaxy_bias so
// the C_ell caches recompute.
//
// Every call, skipped or not, marks the table as Python-installed
// (set_FPT_bias_from_python), the mark that FPT_bias_tables requires with
// IA_code = 1. get_FPT_bias (pt_cfastpt.c, the IA_code = 0 path) sees the
// mark and its owned-table pointer and rebuilds its own grid.
//
// Validation, each failure critical() + exit(1): kmin > 0, kmax > kmin,
// kmax and cutoff finite in code units, sigma4 and every PS entry
// finite; 2 <= N <= INT_MAX/8; PS holding exactly 8 x N elements (see the
// NBIAS comment below).
//
// Parameters:
//   PS     - flattened 8 x N table, row-major (FPTBIAS_K = k grid)
//   kmin   - lower k edge (h/Mpc)
//   kmax   - upper k edge (h/Mpc)
//   cutoff - high-k cutoff (h/Mpc); stored and compared only, no table
//            reader uses it
//   sigma4 - FAST-PT sigma^4 constant (stored / coverH0^3)
//   N      - number of k points per row
//
// ---------------------------------------------------------------------------
void set_bias_PS(
    const vector& PS,    // bias FAST-PT spectra [8, N], row-major
    const double kmin,   // minimum wavenumber [h/Mpc]
    const double kmax,   // maximum wavenumber [h/Mpc]
    const double cutoff, // stored cutoff [h/Mpc]; not read by table
    const double sigma4, // bias loop variance [(Mpc/h)^3]
    const int N          // wavenumber nodes per spectrum
  )
{
  static constexpr std::string_view fname = "set_bias_PS"sv;
  // The Python bias table contains six spectra, k and P_lin. Only
  // FPTBIAS_K is converted as a wavenumber.
  //
  // An NBIAS above the sender's row count (such as NIAPS = 12 of
  // set_IA_PS) would make the scan loops read PS[i*N+j] past the end of
  // the input (arma operator[] does not bounds-check in release builds):
  // random heap bytes would trip the isnan check and defeat the cache.
  //
  // Galaxy-shear uses FPTBIAS_D1D2, FPTBIAS_D1S2 and FPTBIAS_D1P3
  // (GS_BIAS_SRC in cosmo2D.c). Galaxy clustering uses all six spectra.
  constexpr int NBIAS = 8;
  const double coverH0  = cosmology.coverH0;
  const double coverH0cube = coverH0*coverH0*coverH0;

  // The k range must be ordered and positive, and every value finite.
  if (!(kmin > 0.0) || !(kmax > kmin) ||
      !std::isfinite(kmax*coverH0) || !std::isfinite(cutoff*coverH0) ||
      !PS.is_finite() || !std::isfinite(sigma4)) {
    critical("{}: invalid frequency range or nonfinite table", fname);
    exit(1);
  }
  // As in set_IA_PS, reject a row shorter than one interpolation interval.
  if (N < 2 || N > INT_MAX / NBIAS) [[unlikely]] {
    critical("{}: invalid FAST-PT row length N = {}. Need 2 to {} nodes",
             fname, N, INT_MAX / NBIAS);
    exit(1);
  }
  if (PS.n_elem != static_cast<arma::uword>(NBIAS) * N) [[unlikely]] {
    critical("{}: PS has {} elements; expected NBIAS x N = {} x {} = {}",
             fname, PS.n_elem, NBIAS, N, NBIAS * N);
    exit(1);
  }

  // cache check: a different grid or sigma4, or any converted entry that
  // differs from the stored table, requests the rebuild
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
    // same grid: compare each entry (k times coverH0, spectra / coverH0^3)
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
      // the break above leaves the j loop only: leave the rows too
      if (cache_update) {
        break;
      }
    }
  }

  // rebuild: grid, sigma4 in code units, a fresh 8 x N table, converted entries
  const bool rebuild = (1 == cache_update || 1 == force_cache_update_test);
  if (rebuild) {
    FPTbias.N        = N;
    FPTbias.krange[RANGE_MIN]    = kmin * coverH0;    // input in units of h/Mpc
    FPTbias.krange[RANGE_MAX]    = kmax * coverH0;    // input in units of h/Mpc
    FPTbias.k_cutoff = cutoff *coverH0; // input in units of h/Mpc
    FPTbias.sigma4   = sigma4 / (coverH0cube);
    // FPTbias.tab_int aliases FPTbias.tab after a cfastpt call at the
    // default internal boost: free a separate internal table only, and
    // re-alias it. Freeing tab alone would leave tab_int dangling, and the
    // next cfastpt rebuild would free it a second time (a malloc abort).
    if (NULL != FPTbias.tab_int && FPTbias.tab_int != FPTbias.tab) {
      free(FPTbias.tab_int);
    }
    if (NULL != FPTbias.tab) {
      free(FPTbias.tab);
    }
    FPTbias.tab = (double**) malloc2d(NBIAS, FPTbias.N);
    FPTbias.tab_int = FPTbias.tab;
    FPTbias.N_int = FPTbias.N;

    // Copy values already checked for finiteness, with unit conversion.
    for (int i=0; i<NBIAS; i++)  {
      for (int j=0; j<FPTbias.N; j++) {
        if (std::isnan(PS[i*FPTbias.N + j])) [[unlikely]] {
          critical("{}: {}", fname, interpolation_nonfinite);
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
  }

  // Reuse matching rows. When Python takes over a native table, the
  // previous projection can still refer to an earlier Python spectrum.
  if (rebuild || !is_FPT_bias_from_python()) {
    nuisance.random_galaxy_bias = RandomNumber::get_instance().get();
  }
  set_FPT_bias_from_python();
}

// ---------------------------------------------------------------------------
// Scale the C-FAST-PT accuracy with the global accuracy_boost. The
// init_accuracy_boost binding of each project's interface.cpp calls it
// after validate_accuracy_boost.
//
// Ntable.FPT_internal_accuracy_boost = baseline * accuracy_boost. The
// baseline comes from the setup, independently of diagnostic grids:
//   - an init_fpt_internal_boost before that first call sets the
//     baseline of this setup;
//   - an init_fpt_internal_boost after a boost applies until the next
//     boost, which scales the saved baseline again.
//
// Ntable.FPTboost = (int)(accuracy_boost - 1) for accuracy_boost > 1,
// else 0. The cast truncates: 1.5 gives 0 and 2.9 gives 1. Each unit
// adds 200 output nodes to get_FPT_IA / get_FPT_bias and 680 internal
// nodes to get_FPT_kaiser.
//
// Cache invalidation: none here; the project binding
// bumps Ntable.random once, after every module applied its boost.
//
// Validation, each failure critical() + exit(1): accuracy_boost finite,
// > 0 and at most INT_MAX; the new grid accepted by validate_fpt_grid.
// Both Ntable fields change only after the checks pass.
//
// Parameters:
//   accuracy_boost - global accuracy multiplier (> 0)
//   internal_accuracyboost - optional notebook fraction for this call.
//     Apply the requested fraction directly so validation sees only the
//     grid the caller will use. The next ordinary boost uses the setup
//     baseline again.
// ---------------------------------------------------------------------------
void apply_pt_cfastpt_accuracy_boost(
    const double accuracy_boost,
    const std::optional<double> internal_accuracyboost
  )
{
  if (!std::isfinite(accuracy_boost) || accuracy_boost <= 0.0) {
    critical("Invalid accuracy boost {}", accuracy_boost);
    exit(1);
  }

  if (accuracy_boost > INT_MAX) {
    critical("FAST-PT boost exceeds the supported integer range");
    exit(1);
  }
  const int extra = accuracy_boost > 1.0 ?
      static_cast<int>(accuracy_boost - 1.0) : 0;
  capture_fpt_baseline();
  const double fraction =
      internal_accuracyboost.value_or(fpt_boost_base)*accuracy_boost;
  validate_fpt_grid(fraction, extra, Ntable.FPT_refinement);
  global_boost_applied = true;
  Ntable.FPT_internal_accuracy_boost = fraction;
  Ntable.FPTboost = extra;
}

} // namespace cosmolike_interface
