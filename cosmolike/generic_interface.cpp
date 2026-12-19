// ---------------------------------------------------------------------------
// generic_interface.cpp: the optical (3x2pt) layer of the C++ interface
// ---------------------------------------------------------------------------
// Bodies of the functions declared in generic_interface.hpp. The header
// of that file lists what stays here and what basics_interface and the
// nine physics interfaces own.
//
// Before the sections: cosmology_column, the NumPy input view that the
// cosmology setters of each project's interface.cpp read.
//
// Sections, in the order of a likelihood setup. First the setters:
//   - INIT FUNCTIONS: initial_setup, validation of the global accuracy
//     boost (validate_accuracy_boost) and the binning, probe and survey
//     setters;
//   - SET FUNCTIONS: the shear calibration (the photo-z nuisance setters
//     are in redshift_spline_interface.cpp);
//   - COMPUTE FUNCTIONS: angular bin centers and the baryon-PC addition.
//
// Then the measurement and the data vector:
//   - Class DataVectorLayout and Class IP MEMBER FUNCTIONS;
//   - 3x2pt DATA-VECTOR LAYOUT, FILL AND CALIBRATION: append, layout,
//     fill, calibrate, compute and compute_baryon_pcas;
//   - Class PointMass MEMBER FUNCTIONS.
// ---------------------------------------------------------------------------
#include "cosmolike/generic_interface.hpp"
#include <bit>
#include <limits>
#include <array>
#include <cctype>
#include <cstring>
#include <fstream>
#include <string_view>
#include <utility>
// "..."sv (std::literals) makes a std::string_view: a pointer and a
// length into the literal, which lives for the whole run; nothing is
// copied. [[unlikely]] (C++20) marks a branch as rare, a hint for the
// compiler's code layout that never changes a result.
using namespace std::literals;

// boost library
#include <boost/algorithm/string.hpp>

// The finite-value guards below (std::isfinite) need builds without
// -ffast-math: through -ffinite-math-only it lets the compiler assume no
// NaN or infinity and remove the checks at run time; see
// stackoverflow.com/a/47703550/2472169

using vector = arma::Col<double>;
using matrix = arma::Mat<double>;
using spdlog::debug;
using spdlog::critical;
// Interface functions take and return arma types (arma::Col,
// arma::Mat); the carma headers pulled in by generic_interface.hpp
// convert them to and from numpy arrays at the pybind11 boundary.

namespace cosmolike_interface
{
// ---------------------------------------------------------------------------
// View a one-dimensional float64 NumPy array as a std::span for one call.
//
// The CosmologyArray parameter (generic_interface.hpp) has already made
// the array C-contiguous float64, converting a list, a strided array or
// another dtype into a new array. A contiguous float64 array arrives
// unconverted, so its data address can still be unaligned (for example a
// view into a byte buffer at an odd offset): the second check refuses
// it.
//
// Ownership: the span is a pointer and a length into the array's memory.
// It owns nothing and is valid only while the Python call that passed the
// array runs. A setter that keeps values copies them into its C table.
//
// Validation: one dimension, and data aligned for double; else
// pybind11::value_error, a Python ValueError naming the argument.
//
// Returns:
//   a read-only span over the array.size() values of the array
// ---------------------------------------------------------------------------
std::span<const double> cosmology_column(
    const CosmologyArray& array, // NumPy cosmology input
    const char* name             // column name for validation errors
  )
{
  if (1 != array.ndim()) {
    throw pybind11::value_error(std::string(name) + " must be one-dimensional");
  }
  // uintptr_t holds a pointer address for the alignment remainder.
  if (0 != reinterpret_cast<uintptr_t>(array.data()) % alignof(double)) {
    throw pybind11::value_error(
        std::string(name) + " needs aligned float64 data");
  }
  const double* data = array.data();
  const size_t count = static_cast<size_t>(array.size());
  return std::span<const double>(data, count);
}


// ---------------------------------------------------------------------------
// INIT FUNCTIONS
// ---------------------------------------------------------------------------
// How a likelihood option reaches the C kernels (representative rows;
// each project's interface.cpp binds the python names). A setter defined
// outside this file has its file in parentheses.
//
//   yaml option      -> init_* setters         -> C struct field
//                                              -> consumer
//
//   probe            -> init_probes            -> like.probe[PROBE_SS/GS/GG]
//                       -> selects the optical blocks in DataVectorLayout
//
//   n_theta, theta_* -> init_binning_real_space
//                                              -> Ntable.Ntheta/vt[]
//                       -> real-space kernels (cosmo2D.c)
//
//   accuracyboost    -> init_accuracy_boost (the project's binding:
//                       validate_accuracy_boost, the apply_*_accuracy_boost
//                       functions and a final cache update)
//                                              -> Ntable.N_a/N_ell/...
//                       -> every interpolation-table resolution
//
//   lmax             -> init_ntable_lmax (cosmo2D_interface.cpp)
//                                              -> Ntable.LMAX
//                       -> Legendre sums (cosmo2D.c)
//
//   mask/cov/data    -> IP::set, through the project's init_data_real or
//                       init_data_fourier      -> IP singleton
//                       -> IP::get_chi2
//
//   lens/source file -> init_redshift_distributions_from_files
//                       (redshift_spline_interface.cpp)
//                       -> redshift.*_zdist_table -> redshift_spline.c
//
//   nonlimber_lowrank_gg (+_rank, _lmax)
//                    -> init_lowrank_nonlimber_gg
//                       (nonlimber/cosmo2D_nonlimber_interface.cpp)
//                                              -> use_lowrank_DD_GG et al.
//                                                 (structs.c)
//                       -> the w_gg_tomo non-Limber dispatch (cosmo2D.c)
//
//   nonlinear_kaiser -> init_nonlinear_kaiser_gg
//                       (nonlimber/cosmo2D_nonlimber_interface.cpp)
//                                              -> use_nonlinear_kaiser_GG
//                                                 (structs.c)
//                       -> the RSD rows of the non-Limber gg engines
//
//   nonlimber_tolerance_gg, nonlimber_tolerance_gs
//                    -> init_nonlimber_tolerance
//                       (nonlimber/cosmo2D_nonlimber_interface.cpp)
//                                              -> Ntable.NL_tol_gg/gs
//                       -> the early exit of w_gg_tomo and w_gammat_tomo
//                          (cosmo2D.c)
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Reset every Cosmolike global struct to a defined startup state.
//
// Runs once, before any other init_/set_ call, so later writes land on a
// defined state. Call it outside OpenMP parallel regions
// (reset_variance_tables stops the run otherwise).
//
// Process setup: one OpenBLAS thread (set_blas_single_threaded) and the
// spdlog verbosity from the environment (SPDLOG_LEVEL).
//
// The C structs:
//   - zeroes every like.probe[] slot (ss, gs, gg and the tSZ slots) and
//     the Fourier binning (like.Ncl, like.lrange);
//   - runs the reset_*_struct family of structs.c (redshift, nuisance,
//     cosmology, tomo, Ntable, like);
//   - sets the defaults like.adopt_limber[LIMBER_GG] = 0,
//     like.adopt_limber[LIMBER_GS] = 1 and pdeltaparams.runmode =
//     "Halofit".
//
// Tables and lists outside the structs:
//   - the two variance workspaces of cosmo3D.c and their FFTW plans
//     (reset_variance_tables);
//   - the n(z) file-selection caches of redshift_spline_interface.cpp:
//     reset_Ntable_struct advances ntable_reset_epoch, so the next
//     sample install reloads;
//   - the gg cross-pair list and the k window (reset_gg_cross_pairs,
//     reset_gg_kwin_struct, both in structs.c).
//
// Selections and flags outside the structs:
//   - the baryon scenario (reset_bary_struct, baryons.c) and the
//     projection switches (reset_cosmo2D_switches, structs.c);
//   - the non-Limber multipole cap limits.LMAX_NOLIMBER;
//   - the Python FAST-PT table flags (reset_FPT_from_python,
//     pt_cfastpt.c) and the run-mode latch of Pdelta
//     (reset_pdelta_dispatch, cosmo3D.c).
//
// C++ singletons:
//   - the loaded measurement (IP::reset: mask, data vector, covariance
//     and the binning they were loaded with);
//   - the baryon principal components (BaryonScenario::reset);
//   - the point masses (PointMass, set to an empty vector).
//
// reset_Ntable_struct advances ntable_reset_epoch. Each boosted grid
// then captures the new setup's unboosted size the first time a boost,
// or a local refinement that shares the grid, reaches it.
//
// Parameters:
//   (none)
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void initial_setup()
{
  static constexpr std::string_view fname = "initial_setup"sv;
  set_blas_single_threaded();
  spdlog::cfg::load_env_levels();
  debug("{}: {}", fname, errbegins);

  // every probe off; init_probes turns the optical probes on
  for (int i=0; i<NPROBES; i++) {
    like.probe[i] = 0;
  }

  like.Ncl = 0;
  like.lrange[RANGE_MIN] = 0;
  like.lrange[RANGE_MAX] = 0;

  // the C structs, back to the defaults of structs.c
  reset_redshift_struct();
  reset_nuisance_struct();
  reset_cosmology_struct();
  reset_tomo_struct();
  reset_Ntable_struct();
  reset_variance_tables();
  reset_like_struct();
  reset_survey_struct();
  // the baryon scenario multiplies P(k) and lives outside the structs
  reset_bary_struct();

  // A new model can have different lens bins. Clear the pair list,
  // free the window and restore the projection switches in structs.c
  // before another measurement uses them.
  reset_gg_cross_pairs();
  reset_gg_kwin_struct();
  reset_cosmo2D_switches();
  // the non-Limber multipole cap, at its value in structs.c (limits)
  limits.LMAX_NOLIMBER = 150;
  // The measurement (IP: mask, data vector, covariance) and the baryon
  // principal components (PCs: the eigenvectors of BaryonScenario) live
  // in singletons that outlive the structs. Clearing them makes a second
  // model in the same process load its own files instead of silently
  // reusing those of the previous model.
  IP::get_instance().reset();
  BaryonScenario::get_instance().reset();
  PointMass::get_instance().set_pm_vector(arma::Col<double>());
  // the Python FAST-PT origin flags (pt_cfastpt.c) also outlive the
  // structs: left set, a second model with nuisance.IA_code = 1 that
  // never called set_IA_PS / set_bias_PS would read the previous
  // model's Python tables as its own
  reset_FPT_from_python();

  like.adopt_limber[LIMBER_GG] = 0;
  like.adopt_limber[LIMBER_GS] = 1;

  std::string mode = "Halofit";
  memcpy(pdeltaparams.runmode, mode.c_str(), mode.size() + 1);
  reset_pdelta_dispatch();
  debug("{}: {}", fname, errends);
  return;
}

// ---------------------------------------------------------------------------
// Check the two global controls of the accuracy boost: step 1 of each
// project's init_accuracy_boost binding, before any
// apply_*_accuracy_boost function writes a grid.
//
// Every project checks the same two values; each apply_* function then
// checks the per-probe factors it owns. Errors name the Python binding
// (init_accuracy_boost), not this function.
//
// Validation, each failure critical() + exit(1):
//   - accuracy_boost finite and > 0;
//   - integration_accuracy in [-126, 126] (the reason for the bound is in
//     the body).
//
// Parameters:
//   accuracy_boost       - multiplier of the interpolation-table sizes
//   integration_accuracy - quadrature level; its magnitude selects the
//                          node count
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void validate_accuracy_boost(
    const double accuracy_boost,    // global grid-size multiplier
    const int integration_accuracy  // global quadrature control
  )
{
  static constexpr std::string_view fname = "init_accuracy_boost"sv;
  debug("{}: {}", fname, errbegins);

  if (!std::isfinite(accuracy_boost) || accuracy_boost <= 0.0) {
    critical("{}: accuracy_boost = {} must be finite and positive",
      fname, accuracy_boost);
    exit(1);
  }
  // Negative levels are accepted because the emulator path of the
  // likelihoods passes -1; every quadrature reads abs(level), so -1 is
  // read as level 1. Most ladders reach their 8192-node cap at level 7, but
  // the gg cross-bin pair rule (gg_pair_glrule, cosmo2D.c) grows by 64
  // nodes per level and reaches its 8192-node cap at 126. Both signs are
  // bounded here, before any reader takes abs().
  constexpr int max_integration_level = 126;
  if (integration_accuracy < -max_integration_level ||
      integration_accuracy > max_integration_level) {
    critical("{}: integration_accuracy = {} must be in [-126, 126]",
      fname, integration_accuracy);
    exit(1);
  }
}

// ---------------------------------------------------------------------------
// Define the Fourier-space band powers of the data vector.
//
// Writes like.Ncl, like.lrange[RANGE_MIN, RANGE_MAX], like.lmax_shear and
// reallocates like.ell with the Ncl log-spaced bin centers
//   ell_i = exp(ln(lmin) + (i + 0.5) dlnl),  dlnl = ln(lmax/lmin)/Ncl.
//
// Cache invalidation:
// bumps Ntable.random on every call, so the projection tables and the
// gg-cross stash of nonlimber/cosmo2D_nonlimber.c (values at the band
// centers, keyed on Ntable.random) rebuild at the new centers.
//
// The Fourier data vectors hand like.ell on every call to the Limber
// *_nointerp_ells functions of cosmo2D.c and to the non-Limber
// C_gs_tomo_ells and C_gg_tomo_ells of nonlimber/cosmo2D_nonlimber_fkem.c
// (C_gg_tomo_ells hands the low-rank case to
// nonlimber/cosmo2D_nonlimber_svd.c).
//
// Validation: nells > 0, 0 < lmin < lmax, and lmax_shear > 0 or -1;
// else critical() + exit(1).
//
// Parameters:
//   nells      - number of band powers (> 0), written to like.Ncl
//   lmin       - lowest multipole (like.lrange[RANGE_MIN])
//   lmax       - highest multipole (like.lrange[RANGE_MAX])
//   lmax_shear - highest shear-shear multipole (like.lmax_shear); -1
//                when no shear block uses it (Fourier bins for kk alone
//                in a real-space project)
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void init_binning_fourier(
    const int nells,      // number of multipole band centers
    const int lmin,       // smallest band-center multipole
    const int lmax,       // largest band-center multipole
    const int lmax_shear  // shear multipole cap
  )
{
  static constexpr std::string_view fname = "init_binning_fourier"sv;
  debug("{}: {}", fname, errbegins);
  if (!(nells > 0)) [[unlikely]] {
    critical(unsupported_option, fname, "Number of l modes (nells)", nells);
    exit(1);
  }
  // A real-space project can load Fourier bins for kk alone. Its
  // lmax_shear = -1 denotes an unused shear cut.
  if (-1 != lmax_shear && lmax_shear <= 0) {
    critical("{}: invalid shear cut {}", fname, lmax_shear);
    exit(1);
  }
  if (!(lmin > 0 && lmax > lmin)) [[unlikely]] {
    critical("{}: require 0 < lmin < lmax (got {}, {})",
             fname, lmin, lmax);
    exit(1);
  }
  debug(debugsel, fname, "nells", nells);
  debug(debugsel, fname, "l_min", lmin);
  debug(debugsel, fname, "l_max", lmax);
  debug(debugsel, fname, "l_max_shear", lmax_shear);

  like.Ncl = nells;
  like.lrange[RANGE_MIN] = lmin;
  like.lrange[RANGE_MAX] = lmax;
  like.lmax_shear = lmax_shear;

  const double dln_ell = (std::log(lmax) - std::log(lmin))/ (double) like.Ncl;
  if (NULL != like.ell) {
    free(like.ell);
  }
  like.ell = static_cast<double*>(malloc(sizeof(double)*like.Ncl));
  if (nullptr == like.ell) {
    critical("{}: cannot allocate multipole centers", fname);
    exit(1);
  }

  for (int i=0; i<like.Ncl; i++) {
    like.ell[i] = std::exp(
        std::log(like.lrange[RANGE_MIN]) + (i + 0.5)*dln_ell);
  }
  // Changing the grid changes the projection tables and cross-pair stash.
  Ntable.random = RandomNumber::get_instance().get();
  debug("{}: {}", fname, errends);
  return;
}

// ---------------------------------------------------------------------------
// Define the Fourier-space band powers from an explicit list of centers.
//
// The sibling of init_binning_fourier for band powers that are not
// log-spaced: writes like.Ncl = the list's length, like.lrange as the
// integer envelope of the first and last center, like.lmax_shear, and
// reallocates like.ell with the given centers verbatim.
//
// A survey that bins linearly with (2l+1)-weighted centers (for example
// Delta l = 10 bands with centers 19.9, 29.8, ...) hands them in here, so
// a covariance built per band elsewhere applies band by band with no
// remapping.
//
// Everything downstream (the Limber *_nointerp_ells functions of
// cosmo2D.c, the non-Limber *_ells functions of
// nonlimber/cosmo2D_nonlimber_fkem.c) reads like.ell and cannot tell the
// two inits apart.
//
// Validation: lmax_shear > 0 or -1; between 1 and INT_MAX centers;
// every center finite, positive, at most INT_MAX and strictly
// increasing; else critical() + exit(1).
//
// Cache invalidation:
// bumps Ntable.random when the centers or lmax_shear changed.
//
// Parameters:
//   ells       - the band-power centers, in increasing order (need not
//                be integers)
//   lmax_shear - highest shear-shear multipole (like.lmax_shear); -1
//                when no shear block uses it
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void init_binning_fourier_ells(
    arma::Col<double> ells, // explicit multipole band centers
    const int lmax_shear    // shear multipole cap
  )
{
  static constexpr std::string_view fname = "init_binning_fourier_ells"sv;
  debug("{}: {}", fname, errbegins);
  if (-1 != lmax_shear && lmax_shear <= 0) {
    critical("{}: invalid shear cut {}", fname, lmax_shear);
    exit(1);
  }
  if (ells.n_elem > INT_MAX) {
    critical("{}: too many multipole bins", fname);
    exit(1);
  }
  const int nells = static_cast<int>(ells.n_elem);
  if (!(nells > 0)) [[unlikely]] {
    critical(unsupported_option, fname, "Number of l modes (nells)", nells);
    exit(1);
  }
  for (int i=0; i<nells; i++) {
    const double ell = ells(i);
    if (!std::isfinite(ell) || ell <= 0 || ell > INT_MAX ||
        (i > 0 && !(ell > ells(i - 1)))) [[unlikely]] {
      critical("{}: invalid or unordered multipole centers",
               fname);
      exit(1);
    }
  }
  debug(debugsel, fname, "nells", nells);
  debug(debugsel, fname, "l_min", ells(0));
  debug(debugsel, fname, "l_max", ells(nells - 1));
  debug(debugsel, fname, "l_max_shear", lmax_shear);

  // the Fourier tables and the gg-cross stash key on Ntable.random: new
  // centers, even of the same count, must reach them
  int cache_update = 0;
  if (NULL == like.ell || like.lmax_shear != lmax_shear ||
      like.Ncl != nells) {
    cache_update = 1;
  }
  else {
    for (int i=0; i<nells; i++) {
      if (fdiff(like.ell[i], ells(i))) {
        cache_update = 1;
        break;
      }
    }
  }
  if (1 == cache_update || 1 == force_cache_update_test) {
    Ntable.random = RandomNumber::get_instance().get();
  }

  like.Ncl = nells;
  // lrange holds ints; the envelope of the (possibly fractional) centers
  like.lrange[RANGE_MIN] = (int) std::floor(ells(0));
  like.lrange[RANGE_MAX] = (int) std::ceil(ells(nells - 1));
  like.lmax_shear = lmax_shear;

  if (NULL != like.ell) {
    free(like.ell);
  }
  like.ell = static_cast<double*>(malloc(sizeof(double)*like.Ncl));
  if (nullptr == like.ell) {
    critical("{}: cannot allocate multipole centers", fname);
    exit(1);
  }
  for (int i=0; i<like.Ncl; i++) {
    like.ell[i] = ells(i);
  }
  debug("{}: {}", fname, errends);
  return;
}

// ---------------------------------------------------------------------------
// Define the real-space angular binning of the data vector.
//
// Writes Ntable.Ntheta and the angular range Ntable.vt[RANGE_MIN] to
// Ntable.vt[RANGE_MAX] (input in arcmin, stored in rad). Bin centers
// derive from these in compute_binning_real_space and in the real-space
// projections (cosmo2D.c).
//
// Cache invalidation:
// bumps Ntable.random when Ntheta or the range changed (fdiff), so the
// bin-averaged Legendre kernels and the real-space blocks summed with
// them rebuild (they are keyed on Ntable.random, not on the range);
// unchanged input leaves the key alone.
//
// Validation: Ntheta > 0 and finite 0 < theta_min < theta_max, else
// critical() + exit(1).
//
// Parameters:
//   Ntheta           - number of angular bins (> 0)
//   theta_min_arcmin - lower edge of the angular range (arcmin)
//   theta_max_arcmin - upper edge of the angular range (arcmin)
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void init_binning_real_space(
    const int Ntheta,              // number of angular bins
    const double theta_min_arcmin, // smallest angle [arcmin]
    const double theta_max_arcmin  // largest angle [arcmin]
  )
{
  static constexpr std::string_view fname = "init_binning_real_space"sv;
  debug("{}: {}", fname, errbegins);
  if (!(Ntheta > 0)) [[unlikely]] {
    critical(unsupported_option, fname, "Ntheta", Ntheta);
    exit(1);
  }
  debug(debugsel, fname, "Ntheta", Ntheta);
  debug(debugsel, fname, "theta_min_arcmin", theta_min_arcmin);
  debug(debugsel, fname, "theta_max_arcmin", theta_max_arcmin);
  if (!std::isfinite(theta_min_arcmin) ||
      !std::isfinite(theta_max_arcmin) ||
      !(theta_min_arcmin > 0.0) ||
      !(theta_max_arcmin > theta_min_arcmin)) [[unlikely]] {
    critical("{}: require finite 0 < theta_min < theta_max", fname);
    exit(1);
  }
  // one arcmin in radians, pi/(180 * 60)
  const double vtmin = theta_min_arcmin * ARCMIN_TO_RAD;
  const double vtmax = theta_max_arcmin * ARCMIN_TO_RAD;
  // The bin-averaged Legendre kernels (set_bin_average in basics.c, the
  // kernels of cosmo2D.c, cosmo2D_scuts.c and
  // cluster_data_vector/cosmo2D_cluster.c) and the real-space blocks
  // summed with them are cached on Ntable.random, not on the binning.
  //
  // Without a new key, a new range with the same Ntheta would return the
  // old range's values, and a new Ntheta would read blocks allocated with
  // the old one.
  int cache_update = 0;
  if (Ntable.Ntheta != Ntheta ||
      fdiff(Ntable.vt[RANGE_MIN], vtmin) ||
      fdiff(Ntable.vt[RANGE_MAX], vtmax)) {
    cache_update = 1;
    Ntable.Ntheta = Ntheta;
    Ntable.vt[RANGE_MIN]  = vtmin;
    Ntable.vt[RANGE_MAX]  = vtmax;
  }
  if (1 == cache_update || 1 == force_cache_update_test) {
    Ntable.random = RandomNumber::get_instance().get(); // update cache
  }
  debug("{}: {}", fname, errends);
  return;
}

// ---------------------------------------------------------------------------
// Turn on the probes that enter the data vector.
//
// Selects the optical probe combination by name. The name is trimmed of
// spaces and tabs and lowercased. Each name writes the three slots
// like.probe[PROBE_SS] (ss), like.probe[PROBE_GS] (gs) and
// like.probe[PROBE_GG] (gg): 1 for the slots listed below, 0 otherwise.
//
//   "xi"                     -> ss          (cosmic shear)
//   "gammat"                 -> gs          (galaxy-galaxy lensing)
//   "wtheta"                 -> gg          (galaxy clustering)
//   "2x2pt"                  -> gs, gg
//   "3x2pt"                  -> ss, gs, gg
//   "xi_ggl", "2x2pt_ss_sg"  -> ss, gs
//   "xi_gg", "2x2pt_ss_gg"   -> ss, gg
//
// The other like.probe[] slots (the tSZ probes) and the CMB and cluster
// probe flags keep their values. No cache key is bumped: the flags only
// decide which blocks a DataVectorLayout enables.
//
// A layout built after a change of the flags differs from the loaded
// one, so IP::check_layout then asks for the loader (init_data_*) again.
//
// Validation: an unknown name gives critical() + exit(1).
//
// Parameters:
//   possible_probes - probe combination name (see the list above)
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void init_probes(std::string possible_probes)
{
  static constexpr std::string_view fname = "init_probes"sv;
  debug("{}: {}", fname, errbegins);

  // name -> the (ss, gs, gg) flags of like.probe[]
  static const std::unordered_map<std::string, arma::Col<int>::fixed<3>>
    probe_map = {
        { "xi",     arma::Col<int>::fixed<3>{{1,0,0}} },
        { "gammat", arma::Col<int>::fixed<3>{{0,1,0}} },
        { "wtheta", arma::Col<int>::fixed<3>{{0,0,1}} },
        { "2x2pt",  arma::Col<int>::fixed<3>{{0,1,1}} },
        { "3x2pt",  arma::Col<int>::fixed<3>{{1,1,1}} },
        { "xi_ggl", arma::Col<int>::fixed<3>{{1,1,0}} },
        { "xi_gg", arma::Col<int>::fixed<3>{{1,0,1}} },
        { "2x2pt_ss_sg", arma::Col<int>::fixed<3>{{1,1,0}} },
        { "2x2pt_ss_gg", arma::Col<int>::fixed<3>{{1,0,1}} },
    };

  // name -> the label of the debug log
  static const std::unordered_map<std::string,std::string>
    names = {
       {"xi", "cosmic shear"},
       {"gammat", "gammat"},
       {"wtheta", "wtheta"},
       {"2x2pt", "2x2pt"},
       {"3x2pt", "3x2pt"},
       {"xi_ggl", "xi + ggl (2x2pt)"},
       {"xi_gg",  "xi + gg (2x2pt)"},
       {"2x2pt_ss_sg", "ss + sg (2x2pt)"},
       {"2x2pt_ss_gg", "ss + gg (2x2pt)"},
    };

  boost::trim_if(possible_probes, boost::is_any_of("\t "));
  const std::string probe_key =
      boost::algorithm::to_lower_copy(possible_probes);
  auto it = probe_map.find(probe_key);
  if (it == probe_map.end()) {
    critical(unsupported_option, fname, "possible_probes", possible_probes);
    std::exit(1);
  }
  const auto& flags = it->second;

  like.probe[PROBE_SS] = flags(0);
  like.probe[PROBE_GS] = flags(1);
  like.probe[PROBE_GG] = flags(2);
  debug(debugsel, fname, "possible_probes", names.at(probe_key));
  debug("{}: Ends", "init_probes");
  return;
}

// ---------------------------------------------------------------------------
// Set the survey identity: survey.name (trimmed, lowercased), survey.area
// (deg^2) and survey.sigma_e. No cache key is bumped.
//
// Validation: name non-empty and shorter than CHAR_MAX_SIZE, area finite
// and > 0, sigma_e finite and >= 0; else critical() + exit(1).
//
// Parameters:
//   surveyname - survey label (trimmed and lowercased before storing)
//   area       - survey area (deg^2)
//   sigma_e    - shape-noise dispersion
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void init_survey(
    std::string surveyname, // survey label
    double area,            // survey area [deg^2]
    double sigma_e          // intrinsic shape dispersion per component
  )
{
  static constexpr std::string_view fname = "init_survey"sv;
  debug("{}: {}", fname, errbegins);
  boost::trim_if(surveyname, boost::is_any_of("\t "));
  surveyname = boost::algorithm::to_lower_copy(surveyname);
  if (surveyname.size() > CHAR_MAX_SIZE - 1) {
    critical("{}: survey name too large for Cosmolike (C char overflow)",
             fname);
    exit(1);
  }
  if (!(area > 0.0) || !std::isfinite(area) ||
      sigma_e < 0.0 || !std::isfinite(sigma_e)) {
    critical("{}: require finite area > 0 and finite sigma_e >= 0", fname);
    exit(1);
  }
  if (!(surveyname.size()>0)) {
    critical(incompatible_input, fname, "surveyname.size()");
    exit(1);
  }
  memcpy(survey.name, surveyname.c_str(), surveyname.size() + 1);
  survey.area = area;
  survey.sigma_e = sigma_e;
  debug("{}: {}", fname, errends);
  return;
}

// ---------------------------------------------------------------------------
// SET FUNCTIONS
// ---------------------------------------------------------------------------
// Set the per-bin multiplicative shear calibration
// nuisance.shear_calibration_m[i]. No cache key exists for m: the (1 + m)
// factors are applied at data-vector assembly (calibrate_3x2pt_blocks
// below; the CMB and cluster interfaces apply their own), not through
// cached tables.
//
// Validation: shear_nbin set and equal to the input size, finite
// entries, else critical() + exit(1).
//
// Parameters:
//   shear_m - per-bin multiplicative shear bias m_i (length shear_nbin)
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void set_nuisance_shear_calib(const vector& shear_m)
{
  static constexpr std::string_view fname = "set_nuisance_shear_calib"sv;
  debug("{}: {}", fname, errbegins);
  if (0 == redshift.shear_nbin) [[unlikely]] {
    critical(unsupported_option, fname, "shear_Nbin", 0);
    exit(1);
  }
  if (redshift.shear_nbin != static_cast<int>(shear_m.n_elem)) [[unlikely]] {
    critical(size_mismatch, fname, incompatible_size,
             shear_m.n_elem, redshift.shear_nbin);
    exit(1);
  }
  for (int i=0; i<redshift.shear_nbin; i++) {
    if (!std::isfinite(shear_m(i))) [[unlikely]] {
      critical(nonfinite_element, fname, i, missing_parameter_hint);
      exit(1);
    }
    nuisance.shear_calibration_m[i] = shear_m(i);
  }
  debug("{}: {}", fname, errends);
}

// ---------------------------------------------------------------------------
// COMPUTE FUNCTIONS
// ---------------------------------------------------------------------------
// Area-weighted centers of the log-spaced angular bins:
//
//   theta_i = (2/3) (th_max^3 - th_min^3) / (th_max^2 - th_min^2)
//
// with th_min and th_max the edges of bin i, over Ntable.Ntheta bins
// spanning [Ntable.vt[RANGE_MIN], Ntable.vt[RANGE_MAX]].
//
// Validation: Ntheta > 0 and a finite range 0 < vtmin < vtmax, both set
// by init_binning_real_space; else critical() + exit(1).
//
// Parameters:
//   (none)
//
// Returns:
//   vector of Ntable.Ntheta bin-center angles (rad)
// ---------------------------------------------------------------------------
vector compute_binning_real_space()
{
  static constexpr std::string_view fname = "compute_binning_real_space"sv;
  debug("{}: {}", fname, errbegins);
  if (Ntable.Ntheta <= 0) [[unlikely]] {
    critical(missing_initialization, fname, "Ntable.Ntheta");
    exit(1);
  }
  if (!(Ntable.vt[RANGE_MIN] > 0.0) ||
      !(Ntable.vt[RANGE_MAX] > Ntable.vt[RANGE_MIN]) ||
      !std::isfinite(Ntable.vt[RANGE_MAX])) [[unlikely]] {
    critical(missing_initialization, fname,
             "Ntable.vt[RANGE_MAX] and Ntable.vt[RANGE_MIN]");
    exit(1);
  }
  const double ln_theta_min = std::log(Ntable.vt[RANGE_MIN]);
  const double ln_theta_max = std::log(Ntable.vt[RANGE_MAX]);
  const double dln_theta=(ln_theta_max - ln_theta_min)/Ntable.Ntheta;
  constexpr double angular_bin_weight = (2./3.);

  vector theta(Ntable.Ntheta, arma::fill::zeros);
  for (int i=0; i<Ntable.Ntheta; i++) {
    const double thetamin = std::exp(ln_theta_min + (i + 0.)*dln_theta);
    const double thetamax = std::exp(ln_theta_min + (i + 1.)*dln_theta);
    theta(i) = angular_bin_weight *
               (std::pow(thetamax,3) - std::pow(thetamin,3)) /
                     (thetamax*thetamax    - thetamin*thetamin);
    debug("{}: Bin {:d} - {} = {:.4e}, {} = {:.4e} and {} = {:.4e}",
        fname, i, "theta_min [rad]", thetamin, "theta [rad]",
        theta(i), "theta_max [rad]", thetamax);
  }
  debug("{}: {}", fname, errends);
  return theta;
}

// ---------------------------------------------------------------------------
// Add the baryon principal-component expansion to a data vector:
//
//   dv(j) += sum_i Q(i) * PC(j, i)   wherever the IP mask is 1
//
// with the PCs from BaryonScenario::set_pcs; masked-out entries pass
// through unchanged. The PCs are copied once (get_pcs), and the mask is
// read once per row.
//
// Ownership: Q and dv may view NumPy memory lent for this call. Neither
// is changed; the sum goes into a new vector that owns its memory.
//
// Validation:
//   - PCs set; dv as long as the loaded layout (IP::get_ndata); PC
//     column count >= size of Q; PC row count == size of dv; else
//     critical() + exit(1);
//   - every entry of Q, dv and the PCs finite, else
//     std::invalid_argument (a Python ValueError).
//
// Returns:
//   the contaminated data vector, a new vector (dv is unchanged)
// ---------------------------------------------------------------------------
vector compute_add_baryons_pcs(
    const vector& Q,  // baryon PC amplitudes
    const vector& dv  // input data vector in full row order
  )
{
  static constexpr std::string_view fname = "compute_add_baryons_pcs"sv;
  debug("{}: {}", fname, errbegins);

  // Validation: the PCs must be set before they are added.
  BaryonScenario& bs = BaryonScenario::get_instance();
  if (!bs.is_pcs_set()) [[unlikely]] {
    critical(missing_initialization, fname, "baryon PCs");
    exit(1);
  }
  const matrix pcs = bs.get_pcs();

  // Sizes: dv spans the loaded layout, Q uses at most the stored PCs, and
  // each PC has one entry per row of dv.
  const IP& survey = IP::get_instance();
  if (dv.n_elem !=
      static_cast<arma::uword>(survey.get_ndata())) [[unlikely]] {
    critical("{}: incompatible data vector length", fname);
    exit(1);
  }
  if (pcs.n_cols < Q.n_elem) [[unlikely]] {
    critical("{}: invalid PC amplitude vector / eigenvectors", fname);
    exit(1);
  }
  if (pcs.n_rows != dv.n_elem) [[unlikely]] {
    critical(size_mismatch, fname, incompatible_size, pcs.n_rows, dv.n_elem);
    exit(1);
  }

  // A nonfinite entry would put NaN or infinity into the result. The
  // exception reaches Python as a ValueError.
  if (!Q.is_finite() || !dv.is_finite() || !pcs.is_finite()) {
    throw std::invalid_argument("Nonfinite baryon PC input");
  }

  // dv can view an array that belongs to Python. Copy it, so the result
  // owns its memory and the caller's prediction stays unchanged. Only the
  // retained rows change; Q may use fewer PCs than are stored.
  vector result(dv);
  for (arma::uword j=0; j<dv.n_elem; j++) {
    if (survey.get_mask(j)) {
      for (arma::uword i=0; i<Q.n_elem; i++) {
        result(j) += Q(i) * pcs(j, i);
      }
    }
  }
  debug("{}: {}", fname, errends);
  return result;
}

// ---------------------------------------------------------------------------
// Class DataVectorLayout MEMBER FUNCTIONS
// ---------------------------------------------------------------------------
// All offsets refer to the full file, including disabled probes. Callers
// compute block sizes in 64 bits (int64_t), and append checks them before
// converting to native row indices.
//
// An empty layout: no blocks and uses_band_centers = (Space::fourier ==
// mode). mode picks the binning: Space::real (angular bins,
// Ntable.Ntheta) or Space::fourier (multipole bands, like.ell). name is
// the loader that error messages ask to call again ("init_data_real").
//
// The constructor receives name by value. std::move selects the string
// move constructor for init_name. A short name can still be copied.
DataVectorLayout::DataVectorLayout(
    Space mode,       // real-space or Fourier-space layout
    std::string name  // initializer named in reload errors
  )
    : space(mode),
      uses_band_centers(Space::fourier == mode),
      init_name(std::move(name)) {}

// Rows of the full data vector: 0 if empty, else offset + size of the
// last block, which is the total because append places blocks
// contiguously.
int DataVectorLayout::size() const
{
  return this->blocks.empty() ? 0 :
      this->blocks.back().offset + this->blocks.back().size;
}

// ---------------------------------------------------------------------------
// Reserve the next contiguous slice: the block's offset is start =
// size(), the current end of the layout.
//
// Validation: critical() + exit(1) when the size is negative or the total
// would pass INT_MAX (count <= INT_MAX - start keeps the 64-bit count
// inside int), the divisor is not finite and positive, the name repeats
// an earlier block, or a forced zero lies outside [0, count).
//
// Parameters:
//   name                - block label, unique in the layout
//   count               - rows of the block in the full file (64 bits)
//   enabled             - false keeps the rows but masks them
//   forced_zero_indices - rows (counted from the block start) whose model
//                         is identically zero
//   divisor             - divides the covariance within the block
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void DataVectorLayout::append(
    std::string name,                     // unique block label
    int64_t count,                        // full-file row count
    bool enabled,                         // false masks its rows
    std::vector<int> forced_zero_indices, // block rows always masked
    double divisor                        // divides block covariance
  )
{
  // Size and divisor: start + count must fit in int.
  const int start = this->size();
  if (count < 0 || count > INT_MAX - start ||
      !(divisor > 0.) || !std::isfinite(divisor)) {
    critical("{}: invalid size or covariance divisor for {}",
             this->init_name, name);
    exit(1);
  }

  // block() finds a block by name, so names must be unique.
  for (const auto& previous : this->blocks) {
    if (previous.name == name) {
      critical("{}: repeated block {}", this->init_name, name);
      exit(1);
    }
  }

  // Forced zeros are local rows of this block.
  for (int row : forced_zero_indices) {
    if (row < 0 || row >= count) {
      critical("{}: invalid forced zero {} for {}", this->init_name, row, name);
      exit(1);
    }
  }

  // Move the name and forced-zero list into the block, then append it.
  // std::move allows each destination to take over the source's storage.
  // None of the three local values is read again.
  DataVectorBlock block{};
  block.name = std::move(name);
  block.size = static_cast<int>(count);
  block.offset = start;
  block.enabled = enabled;
  block.forced_zero_indices = std::move(forced_zero_indices);
  block.cov_divisor = divisor;
  this->blocks.push_back(std::move(block));
}

// The block with this name, by a linear search over the few blocks; a
// missing name gives critical() + exit(1).
const DataVectorBlock& DataVectorLayout::block(std::string_view name) const
{
  for (const auto& entry : this->blocks) {
    if (entry.name == name) {
      return entry;
    }
  }
  critical("{}: missing block {}", this->init_name, name);
  exit(1);
}

// Every block size, in file order (compute_data_vector_*_sizes bindings).
std::vector<int> DataVectorLayout::sizes() const
{
  std::vector<int> result;
  for (const auto& entry : this->blocks) {
    result.push_back(entry.size);
  }
  return result;
}

// 0-based block offsets, in file order (compute_data_vector_*_starts bindings)
std::vector<int> DataVectorLayout::starts() const
{
  std::vector<int> result;
  for (const auto& entry : this->blocks) {
    result.push_back(entry.offset);
  }
  return result;
}

// ---------------------------------------------------------------------------
// Class IP MEMBER FUNCTIONS
// ---------------------------------------------------------------------------
// The process's one measurement: a function-local static built at first use
IP& IP::get_instance()
{
  static IP survey;
  return survey;
}

// Forget the layout, the binning, the mask, the data and the covariance.
// initial_setup calls it, and set calls it first and again when a load
// fails.
void IP::reset()
{
  this->layout_ = DataVectorLayout(Space::real, "");
  this->ntheta_ = 0;
  this->theta_range_ = {};
  this->band_centers_.clear();
  this->mask_.reset();
  this->kept_.reset();
  this->data_masked_.reset();
  this->cov_masked_.reset();
  this->inv_cov_masked_sqzd_.reset();
}

// The layout loaded by set.
const DataVectorLayout& IP::layout() const
{
  return this->layout_;
}

// Rows of the full layout, masked rows included.
int IP::get_ndata() const
{
  return this->layout_.size();
}

// Retained rows (mask = 1); 0 before a load.
int IP::get_ndata_sqzd() const
{
  return static_cast<int>(this->kept_.n_elem);
}

// ---------------------------------------------------------------------------
// Stop unless the current layout and binning match the loaded measurement.
//
// Four checks, with exact equality:
//   - same_angles: in real space, Ntable.Ntheta and the angular range
//     against the values recorded at load;
//   - same_bands: when the layout uses band centers, like.ell against the
//     recorded centers;
//   - layout_ != current: the layout itself (space, uses_band_centers,
//     shear_band_limit, init_name, every block field, bin_pairs);
//   - kept_.empty(): a mask must be loaded.
//
// Any difference: critical() + exit(1), asking to rerun current.init_name.
//
// Parameters:
//   current - the layout the caller is about to fill or compare
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void IP::check_layout(const DataVectorLayout& current) const
{
  const bool same_angles = Space::real != current.space ||
    (this->ntheta_ == Ntable.Ntheta &&
     this->theta_range_[0] == Ntable.vt[RANGE_MIN] &&
     this->theta_range_[1] == Ntable.vt[RANGE_MAX]);
  // std::equal reads band_centers_.size() values from like.ell; the size
  // test before it (&& stops at the first false) keeps the read in range.
  const bool same_bands = !current.uses_band_centers ||
    (like.Ncl > 0 && nullptr != like.ell &&
     this->band_centers_.size() == static_cast<size_t>(like.Ncl) &&
     std::equal(this->band_centers_.begin(), this->band_centers_.end(),
                like.ell));
  // No operator!= is declared: C++20 rewrites a != b as !(a == b).
  if (!same_angles || !same_bands || this->layout_ != current ||
      this->kept_.empty()) [[unlikely]] {
    critical("IP: the measurement binning changed, the layout changed or "
             "no mask is loaded: re-run init_data (call {} again)",
             current.init_name);
    exit(1);
  }
}

// A zero vector of the full length of current, after check_layout. The
// fill functions then write only the retained rows.
vector IP::prediction(const DataVectorLayout& current) const
{
  this->check_layout(current);
  return vector(current.size(), arma::fill::zeros);
}

// ---------------------------------------------------------------------------
// Load one measurement for a layout: mask, data vector and covariance.
//
// Steps:
//   1. reset, then store the layout; an empty layout gives critical() +
//      exit(1);
//   2. record the binning the files belong to: ntheta_ and theta_range_
//      (Ntable.Ntheta, Ntable.vt) in real space, and band_centers_
//      (like.ell) when the layout uses band centers (unset bands give
//      critical() + exit(1));
//   3. set_mask, set_data and set_inv_cov read the three files.
//
// All or nothing: when a reader throws (for example read_table on an
// unparsable first row), reset clears the partial load and the exception
// goes on to the caller.
//
// Parameters:
//   layout    - the full-file layout of the measurement
//   mask_file - one row per layout row; column 1 holds 0 or 1
//   data_file - one row per layout row; column 1 holds the value
//   cov_file  - the covariance (formats in the set_inv_cov header)
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void IP::set(
    const DataVectorLayout& layout, // layout of the loaded measurement
    const std::string& mask_file,   // path to row-selection mask
    const std::string& data_file,   // path to measured data vector
    const std::string& cov_file     // path to covariance matrix
  )
{
  this->reset();
  this->layout_ = layout;
  if (this->get_ndata() <= 0) {
    critical("{}: empty data vector", this->layout_.init_name);
    exit(1);
  }
  if (Space::real == this->layout_.space) {
    this->ntheta_ = Ntable.Ntheta;
    this->theta_range_ = {Ntable.vt[RANGE_MIN], Ntable.vt[RANGE_MAX]};
  }
  if (this->layout_.uses_band_centers) {
    if (like.Ncl <= 0 || nullptr == like.ell) {
      critical("{}: set the multipole bins first", this->layout_.init_name);
      exit(1);
    }
    this->band_centers_.assign(like.ell, like.ell + like.Ncl);
  }
  // A Python caller can catch a file parsing error. Never expose the
  // new mask without the corresponding measurements and inverse.
  // catch (...) takes any exception; throw; rethrows that same one.
  try {
    this->set_mask(mask_file);
    this->set_data(data_file);
    this->set_inv_cov(cov_file);
  }
  catch (...) {
    this->reset();
    throw;
  }
}

// ---------------------------------------------------------------------------
// Step 1 of set: read the mask file and build the retained-row index.
//
// Three masking layers, then the index:
//   1. the file: one row per layout row, column 1 holds 0 or 1;
//   2. every row of a disabled block is set to 0;
//   3. the forced zeros of every block are set to 0;
//   then kept_ lists the rows still at 1, in file order.
//
// Only column 1 supplies the flags. Column 0 (by convention the row
// index) is not validated.
//
// Validation: critical() + exit(1) when the row count differs from the
// layout, the file has fewer than 2 columns, a flag is not exactly 0 or
// 1, or no row survives.
// ---------------------------------------------------------------------------
void IP::set_mask(const std::string& filename)
{
  // File checks: one row per layout row and at least two columns.
  const matrix table = read_table(filename);
  const int ndata = this->get_ndata();
  if (table.n_rows != static_cast<arma::uword>(ndata) ||
      table.n_cols < 2) {
    critical("{}: inconsistent mask {}", this->layout_.init_name, filename);
    exit(1);
  }

  // Flag conversion: a column-1 entry other than exactly 0.0 or 1.0 stops
  // the run instead of being rounded.
  this->mask_.set_size(ndata);
  for (int i=0; i<ndata; i++) {
    const double flag = table(i,1);
    if (!std::isfinite(flag) || (0.0 != flag && 1.0 != flag)) {
      critical("{}: invalid mask at row {}: {}", filename, i, flag);
      exit(1);
    }
    this->mask_(i) = static_cast<int>(flag);
  }

  // Disabled and forced rows: Armadillo subvec(first, last) includes both
  // bounds, hence the - 1, and an empty block is skipped because its last
  // row would come before its first.
  for (const auto& block : this->layout_.blocks) {
    if (!block.enabled && block.size > 0) {
      const arma::uword first = static_cast<arma::uword>(block.offset);
      const arma::uword last =
          static_cast<arma::uword>(block.offset + block.size - 1);
      this->mask_.subvec(first, last).zeros();
    }
    for (int row : block.forced_zero_indices) {
      this->mask_(block.offset + row) = 0;
    }
  }

  // Retained indices: the full-file row of each squeezed row, in file
  // order. Every later step (data, covariance, chi2) uses this list.
  this->kept_ = arma::find(1 == this->mask_);
  if (this->kept_.empty()) {
    critical("{}: mask file {} left no data points after masking",
      this->layout_.init_name, filename);
    exit(1);
  }
}

// Step 2 of set: read the data file (column 1, one row per layout row)
// and store value * mask, so masked rows hold 0. Validation: the row count
// of the mask, at least 2 columns and finite values, else critical() +
// exit(1).
void IP::set_data(const std::string& filename)
{
  const matrix table = read_table(filename);
  if (table.n_rows != this->mask_.n_elem || table.n_cols < 2) {
    critical("{}: inconsistent data vector {}",
             this->layout_.init_name, filename);
    exit(1);
  }
  this->data_masked_.set_size(this->mask_.n_elem);
  for (arma::uword i=0; i<this->mask_.n_elem; i++) {
    if (!std::isfinite(table(i,1))) {
      critical("{}: non-finite data at row {}", filename, i);
      exit(1);
    }
    this->data_masked_(i) = table(i,1)*this->mask_(i);
  }
}

// The mask (0 or 1) of one full-layout row; an index outside
// [0, get_ndata()) gives critical() + exit(1).
int IP::get_mask(int index) const
{
  if (index < 0 || index >= this->get_ndata()) [[unlikely]] {
    critical("IP::get_mask: invalid index {}", index);
    exit(1);
  }
  return this->mask_(index);
}

// The full mask, one 0 or 1 per layout row.
arma::Col<int> IP::get_mask() const
{
  return this->mask_;
}

// The full-length data, 0 at the masked rows.
vector IP::get_dv_masked() const
{
  return this->data_masked_;
}

// The full covariance: block divisors applied, off-diagonal entries with
// a masked row or column set to 0, the diagonal kept.
matrix IP::get_cov_masked() const
{
  return this->cov_masked_;
}

// The covariance of the retained rows and columns, in file order.
matrix IP::get_cov_masked_sqzd() const
{
  return this->cov_masked_.submat(this->kept_, this->kept_);
}

// The full-size inverse for the Python diagnostic getter: the retained
// block holds the stored inverse, every other entry is 0.
matrix IP::get_inv_cov_masked() const
{
  matrix full(this->get_ndata(), this->get_ndata(), arma::fill::zeros);
  if (!this->kept_.empty()) {
    full.submat(this->kept_, this->kept_) = this->inv_cov_masked_sqzd_;
  }
  return full;
}

// ---------------------------------------------------------------------------
// Binary covariance files are identified by the NumPy magic bytes, even
// when a survey supplies an extensionless file.
//
// The first magic byte, 0x93, lies outside ASCII (above 0x7F). A numeric
// text table never starts with it, so such a table never passes this test.
//
// A file that cannot be opened reads 0 bytes, and the function returns
// false; read_table then reports that the file cannot be opened.
// ---------------------------------------------------------------------------
static bool is_npy_file(const std::string& file_name)
{
  std::ifstream input_file(file_name, std::ios::binary);
  char magic[6] = {0};
  input_file.read(magic, 6);
  return (6 == input_file.gcount()) &&
      (0 == std::memcmp(magic, "\x93NUMPY", 6));
}

// ---------------------------------------------------------------------------
// Read a covariance stored as a NumPy .npy file. The file holds the packed
// upper triangle (diagonal included) of the n x n matrix, row by row: row i
// holds columns j = i ... n-1 (numpy: C[np.triu_indices(n)]).
//
// Return only the stored values. The upper triangle determines both
// indices, so set_inv_cov can apply the mask without an index table.
//
// Covariance files are usually plain-text tables. set_inv_cov calls this
// function only when is_npy_file finds the .npy magic bytes; every other
// file goes to read_table.
//
// Why: each entry takes 8 bytes and only the upper triangle is stored. This
// keeps a large joint covariance small in Git LFS, where every regeneration
// adds a new object. For example, n = 2812 gives n(n+1)/2 = 3,955,078
// packed doubles, 8 bytes each (31,640,624 bytes).
//
// The doubles are stored as raw bytes, with no decimal rounding, so the
// inverse and every chi2 are bitwise those of a text file holding the same
// numbers.
//
// NumPy .npy binary layout (L = header length, v = major version):
//
//   offset         bytes    content
//   0              6        magic: the byte 0x93, then the letters NUMPY
//   6              1        major version v: 1, 2 or 3
//   7              1        minor version: 0 (not checked here)
//   8              2        L, unsigned little-endian integer (v = 1)
//   8              4        L, unsigned little-endian integer (v = 2, 3)
//   10 or 12       L        header: a Python dict literal (see below)
//   10+L or 12+L   8 each   payload: npacked doubles, nothing after them
//
// np.save pads the header with spaces and ends it with '\n', so the payload
// starts at a multiple of 64 bytes (at byte 10 + 118 = 128 for n = 2812).
// This reader reads all L header bytes, padding included, and takes the
// payload from the next byte; it never relies on the alignment.
//
// The header np.save writes for n = 2812 (padding and '\n' follow it):
//
//   {'descr': '<f8', 'fortran_order': False, 'shape': (3955078,), }
//
//   - 'descr': '<f8' - '<' little-endian byte order, 'f' floating point,
//     '8' 8 bytes: a C double.
//   - 'fortran_order': False - C (row-major) order. A 1-D array has the
//     same bytes in either order; this reader accepts only False, the value
//     np.save writes for a contiguous 1-D array.
//   - 'shape': (3955078,) - a 1-D array of npacked = n(n+1)/2 entries. The
//     trailing comma makes a one-element Python tuple; (3955078) would be a
//     plain integer.
//
// Validation, each failure critical() + exit(1):
//   - a big-endian host;
//   - a file that cannot be opened, or that ends inside the lead bytes or
//     the header;
//   - a major version other than 1, 2 or 3; a header length of 0 or above
//     1 MiB;
//   - n <= 0, or a count outside the reader's original stream and
//     three-column size bounds, retained for format compatibility;
//   - a header that is not exactly {'descr': '<f8', 'fortran_order':
//     False, 'shape': (n(n+1)/2,)}: the three keys once each, in any
//     order, with an optional trailing comma and no other key;
//   - a payload whose byte count is not n(n+1)/2 x 8, checked before the
//     vector is allocated (so a file with bytes left over fails too).
//
// The caller checks the magic bytes (is_npy_file); they are not checked again.
//
// Parameters:
//   file_name - the .npy file
//   n         - size of the joint vector (the covariance is n x n)
//
// Returns:
//   n(n+1)/2 doubles in upper-triangle row order, i <= j
// ---------------------------------------------------------------------------
static std::vector<double> read_npy_packed_upper_cov(
    const std::string& file_name,
    const int n
  )
{
  static constexpr std::string_view fname = "read_npy_packed_upper_cov"sv;

  // The payload is copied byte for byte into doubles, with no byte swap.
  // That is correct only on a host that stores doubles little-endian, like
  // '<f8'; common x86-64 and ARM64 systems are little-endian.
  if (std::endian::native != std::endian::little) {
    critical("{}: {} holds little-endian doubles; this host is big-endian",
      fname, file_name);
    exit(1);
  }

  std::ifstream input_file(file_name, std::ios::binary);
  if (!input_file.is_open()) [[unlikely]] {
    critical("{}: file {} cannot be opened", fname, file_name);
    exit(1);
  }

  // Read magic and version bytes. Unsigned char prevents sign extension
  // in length shifts; reinterpret_cast<char*> exposes the same bytes to
  // ifstream::read without changing their storage.
  unsigned char lead[10] = {0};
  input_file.read(reinterpret_cast<char*>(lead), 8);
  if (!input_file) [[unlikely]] {
    critical("{}: {}: truncated .npy lead bytes", fname, file_name);
    exit(1);
  }
  const int major = lead[6];
  size_t header_length = 0;
  if (1 == major) {
    input_file.read(reinterpret_cast<char*>(lead + 8), 2);
    if (!input_file) [[unlikely]] {
      critical("{}: {}: truncated .npy header length", fname, file_name);
      exit(1);
    }
    // Little-endian: the first byte is the least significant. Shifting each
    // byte into place gives the same integer on any host, with no cast of
    // the buffer to a (possibly unaligned) uint16_t pointer.
    header_length = static_cast<size_t>(lead[8]) |
                    (static_cast<size_t>(lead[9]) << 8);
  }
  else if (2 == major || 3 == major) {
    unsigned char length[4] = {0};
    input_file.read(reinterpret_cast<char*>(length), 4);
    if (!input_file) [[unlikely]] {
      critical("{}: {}: truncated .npy header length", fname, file_name);
      exit(1);
    }
    // The same assembly with 4 bytes. Each byte becomes size_t before the
    // shift: as an int, a byte of 0x80 or more shifted left by 24 does not
    // fit in a positive int.
    header_length = static_cast<size_t>(length[0])
         | (static_cast<size_t>(length[1]) << 8)
         | (static_cast<size_t>(length[2]) << 16)
         | (static_cast<size_t>(length[3]) << 24);
  }
  else {
    critical("{}: {}: unsupported .npy version {}", fname, file_name, major);
    exit(1);
  }

  // A packed vector header needs a dtype, one length and an order flag.
  // Bound the allocation before trusting the length stored in the file.
  constexpr size_t max_header_bytes = 1024*1024;
  if (0 == header_length || header_length > max_header_bytes) [[unlikely]] {
    critical("{}: {}: invalid .npy header length {}",
             fname, file_name, header_length);
    exit(1);
  }

  // Read the L header bytes, padding and '\n' included, straight into the
  // string's buffer. The payload starts at the next byte of the file.
  std::string header(header_length, ' ');
  input_file.read(&header[0], static_cast<std::streamsize>(header_length));
  if (!input_file) [[unlikely]] {
    critical("{}: {}: truncated .npy header", fname, file_name);
    exit(1);
  }

  // The header is a Python dictionary with three fields. Ignore only
  // spacing outside quoted strings, and match each field exactly once.
  //
  // compact keeps every character inside quotes and drops whitespace
  // outside them: each ' toggles quoted, so "{'descr': '<f8', ...}"
  // becomes "{'descr':'<f8',...}" while a space inside a quoted value
  // (for example ' <f8') stays and makes that field fail to match.
  std::string compact;
  bool quoted = false;
  for (char ch : header) {
    if ('\'' == ch) {
      quoted = !quoted;
    }
    if (quoted || !std::isspace(static_cast<unsigned char>(ch))) {
      compact += ch;
    }
  }

  // n must be positive. Widen it to 64 bits before n (n + 1)/2, then
  // retain the old three-column table bounds even though the return is
  // now a flat vector: streamsize bounds read bytes, SIZE_MAX/(3*8)
  // and arma::uword::max()/3 preserve the accepted dimensions.
  if (n <= 0) {
    critical("{}: invalid covariance dimension {}", fname, n);
    exit(1);
  }
  const uint64_t count = static_cast<uint64_t>(n);
  const uint64_t entries = count*(count + 1)/2;
  if (entries > std::numeric_limits<std::streamsize>::max()/sizeof(double) ||
      entries > SIZE_MAX/(3*sizeof(double)) ||
      entries > std::numeric_limits<arma::uword>::max()/3) {
    critical("{}: covariance dimension {} is too large", fname, n);
    exit(1);
  }
  const size_t npacked = static_cast<size_t>(entries);
  // string_view is a non-owning (pointer, length) slice: fields and
  // rest point into literals, shape and compact, all alive during this
  // walk. starts_with tests a prefix and remove_prefix advances the
  // slice without copying or changing compact.
  const std::string shape = fmt::format("'shape':({},)", npacked);
  const std::array<std::string_view, 3> fields = {
    "'descr':'<f8'", "'fortran_order':False", shape
  };
  // Walk the compact header: '{', then three fields separated by ',',
  // then '}' or ',}'. Each step drops one separator ('{' or ',') and
  // matches a field that has not appeared yet.
  std::string_view rest(compact);
  bool matched[3] = {false, false, false};
  bool valid = rest.starts_with("{");
  for (size_t i = 0; valid && i < fields.size(); ++i) {
    if (i > 0 && !rest.starts_with(",")) {
      valid = false;
      break;
    }
    rest.remove_prefix(1);
    valid = false;
    for (size_t field_index = 0; field_index < fields.size(); ++field_index) {
      if (!matched[field_index] &&
          rest.starts_with(fields[field_index])) {
        rest.remove_prefix(fields[field_index].size());
        matched[field_index] = true;
        valid = true;
        break;
      }
    }
  }
  if (!valid || (rest != "}" && rest != ",}")) {
    critical("{}: {}: header {} is not a 1-D '<f8' array of {} entries "
      "(the packed upper triangle of the {} x {} covariance)",
      fname, file_name, header, npacked, n, n);
    exit(1);
  }

  // Confirm the available bytes before allocating from the declared shape.
  const std::streampos payload = input_file.tellg();
  input_file.seekg(0, std::ios::end);
  const std::streamoff remaining = input_file.tellg() - payload;
  if (payload < 0 || !input_file || remaining < 0 ||
      static_cast<uint64_t>(remaining) != entries*sizeof(double)) {
    critical("{}: {}: incorrect number of covariance bytes", fname, file_name);
    exit(1);
  }
  input_file.seekg(payload);

  // read() takes a char* and a byte count, so the doubles are viewed as
  // npacked * sizeof(double) raw bytes, which land in them unchanged. A
  // file that ends early sets the fail flag that !input_file tests.
  std::vector<double> packed(npacked);
  input_file.read(reinterpret_cast<char*>(packed.data()),
                  static_cast<std::streamsize>(npacked*sizeof(double)));
  if (!input_file) [[unlikely]] {
    critical("{}: {}: fewer than {} doubles after the header",
      fname, file_name, npacked);
    exit(1);
  }

  // peek() returns the next byte as an int without reading it, or, at
  // the end of the file, std::char_traits<char>::eof(), an int no byte
  // can equal. A byte left means the file is longer than its header says,
  // for example two files joined.
  if (std::char_traits<char>::eof() != input_file.peek()) [[unlikely]] {
    critical("{}: {}: bytes left after {} doubles", fname, file_name, npacked);
    exit(1);
  }

  return packed;
}

// ---------------------------------------------------------------------------
// Step 3 of set: load the covariance, apply the mask and the block
// divisors, and invert the retained block.
//
// Accepted formats (read_table columns): 3 = (i, j, cov); 4 = (i, j,
// gauss, non-gauss) summed; 10 = legacy CosmoCov layout, cov = col 8 +
// col 9. A NumPy .npy file holds the packed upper triangle
// (read_npy_packed_upper_cov). The stored triangle is symmetrized;
// off-diagonal entries are zeroed when either index is masked.
//
// Only the diagonal sub-block of a probe may carry a covariance
// correction. Cross-correlations retain the values measured in the file.
//
// Validation, each failure critical() + exit(1):
//   - an unknown column count; an index that is not an integer in
//     [0, ndata); a non-finite entry or sum;
//   - a non-positive or non-finite variance on any row, masked or not,
//     except a forced zero, whose variance may be exactly 0;
//   - a covariance that is not finite after the block divisors;
//   - a retained correlation matrix that is not positive definite, a
//     failed solve, or max |R R^-1 - I| >= 1e-8;
//   - an inverse that is not finite in data units.
//
// The factorization, solve and residual run on one BLAS thread
// (set_blas_single_threaded, ScopedSerialAlgebra in basics_interface.hpp).
// ---------------------------------------------------------------------------
void IP::set_inv_cov(const std::string& cov_filename)
{
  static constexpr std::string_view fname = "IP::set_inv_cov"sv;
  const int ndata = this->get_ndata();
  const int retained = this->get_ndata_sqzd();
  const bool packed_file = is_npy_file(cov_filename);

  // --- 1. FULL MASKED MATRIX ---

  this->cov_masked_.zeros(ndata, ndata);

  // Capture this so both file formats use this object's mask_ and
  // cov_masked_ in one symmetric storage rule. Keep each variance even
  // on a masked row.
  const auto store = [this](const int j, const int k, const double value) {
    if (j == k) {
      this->cov_masked_(j,k) = value;
    }
    else {
      const double masked = value*this->mask_(j)*this->mask_(k);
      this->cov_masked_(j,k) = masked;
      this->cov_masked_(k,j) = masked;
    }
  };

  if (packed_file) {
    // Read the upper triangle directly into the masked matrix.
    // Its vector frees its payload at this block's closing brace,
    // before the dense inverse matrices are allocated (RAII).
    const std::vector<double> packed = read_npy_packed_upper_cov(
      cov_filename, ndata);
    size_t packed_index = 0;
    for (int j=0; j<ndata; j++) {
      for (int k=j; k<ndata; k++) {
        const double value = packed[packed_index];
        if (!std::isfinite(value)) [[unlikely]] {
          critical("{}: cov file {} row {} has non-finite entry",
            fname, cov_filename, packed_index);
          exit(1);
        }
        store(j, k, value);
        packed_index++;
      }
    }
  }
  else {
    // Text tables use the selected columns to reconstruct each covariance.
    const matrix table = read_table(cov_filename);
    const int ncols = static_cast<int>(table.n_cols);
    // covariance = table(cov_row, col_a) [+ table(cov_row, col_b)]
    int col_a = -1;
    int col_b = -1;
    switch (ncols)
    {
      // (i, j, cov)
      case 3:
      {
        col_a = 2;
        break;
      }
      // (i, j, gauss, non-gauss): the two parts are summed
      case 4:
      {
        col_a = 2;
        col_b = 3;
        break;
      }
      // the legacy CosmoCov layout: cov = col 8 + col 9
      case 10:
      {
        col_a = 8;
        col_b = 9;
        break;
      }
      // any other column count is not a known format
      default:
      {
        critical("{}: invalid format for cov file = {}", fname, cov_filename);
        exit(1);
      }
    }

    for (arma::uword cov_row=0; cov_row<table.n_rows; cov_row++) {
      // The index pair: integers in [0, ndata), checked as doubles before
      // the conversion to int.
      const double raw_j = table(cov_row,0);
      const double raw_k = table(cov_row,1);
      if (!std::isfinite(raw_j) || !std::isfinite(raw_k) ||
          raw_j < 0.0 || raw_k < 0.0 ||
          raw_j >= ndata || raw_k >= ndata ||
          std::trunc(raw_j) != raw_j ||
          std::trunc(raw_k) != raw_k) [[unlikely]] {
        critical("{}: cov file {} row {}: index ({}, {}) outside [0, {})",
          fname, cov_filename, cov_row, raw_j, raw_k, ndata);
        exit(1);
      }
      const int j = static_cast<int>(raw_j);
      const int k = static_cast<int>(raw_k);

      // The value: one column, or the sum of two columns; each part and the
      // sum must be finite.
      double value = table(cov_row, col_a);
      if (!std::isfinite(value) ||
          (col_b >= 0 && !std::isfinite(table(cov_row, col_b)))) [[unlikely]] {
        critical("{}: cov file {} row {} has non-finite entry",
          fname, cov_filename, cov_row);
        exit(1);
      }
      if (col_b >= 0) {
        value += table(cov_row, col_b);
      }
      if (!std::isfinite(value)) [[unlikely]] {
        critical("{}: cov file {} row {} has non-finite sum",
          fname, cov_filename, cov_row);
        exit(1);
      }

      store(j, k, value);
    }
  }

  // --- 2. BLOCK DIVISORS AND VARIANCE CHECK ---

  // Each block divides its own covariance by cov_divisor, then every row
  // must have a positive, finite variance; only a forced zero may have 0.
  for (const auto& block : this->layout_.blocks) {
    const int end = block.offset + block.size;
    if (1.0 != block.cov_divisor) {
      for (int j=block.offset; j<end; j++) {
        for (int i=block.offset; i<end; i++) {
          this->cov_masked_(i,j) /= block.cov_divisor;
        }
      }
    }

    // A zero variance passes only on a forced-zero row of this block.
    for (int i=block.offset; i<end; i++) {
      const double variance = this->cov_masked_(i,i);
      if (variance > 0.0 && std::isfinite(variance)) {
        continue;
      }
      if (0.0 == variance) {
        const auto& zeros = block.forced_zero_indices;
        const int local_row = i - block.offset;
        // An absent row yields zeros.end(), one past the last entry.
        const auto found = std::find(zeros.begin(), zeros.end(), local_row);
        if (found != zeros.end()) {
          continue;
        }
      }
      critical("{}: non-positive variance {} at entry {} of {}",
        fname, variance, i, cov_filename);
      exit(1);
    }
  }

  // --- 3. INVERSE OF THE RETAINED BLOCK ---

  // Equilibrate in dimensionless correlation units:
  //   R_ab = C_ab / (sigma_a sigma_b),  sigma_a = sqrt(C_aa),
  // over the retained rows a, b. Check the Cholesky factorization and
  // solve residual with the BLAS team pinned to one.
  if (!this->cov_masked_.is_finite()) {
    critical("{}: covariance is not finite after block scaling", fname);
    exit(1);
  }
  const matrix kept_covariance = this->get_cov_masked_sqzd();
  set_blas_single_threaded();
  {
    // A scope guard: the constructor caps the OpenMP team at one and the
    // destructor, at the closing brace, restores it. [[maybe_unused]]
    // tells the compiler that the unused name is deliberate.
    [[maybe_unused]] const ScopedSerialAlgebra serial_algebra;
    for (int a=0; a<retained; a++) {
      if (!(kept_covariance(a,a) > 0.0)) [[unlikely]] {
        critical("{}: non-positive variance {} at kept (squeezed) entry {}",
          fname, kept_covariance(a,a), a);
        exit(1);
      }
    }

    // The positivity check also runs on the correlation matrix: on the raw
    // covariance, round-off of order 1e-16 times its largest scale can make
    // a positive-definite matrix look indefinite when the scales are mixed.
    //
    // The check is a Cholesky factorization R = L L^T, with L lower
    // triangular. The factorization divides by a sequence of pivots, and
    // every pivot is positive exactly when R is positive definite.
    //
    // So a successful factorization proves positivity and a failed one
    // stops the run. Only this yes/no answer is needed: a full eigenvalue
    // decomposition would give the same answer at several times the cost.
    //
    // L itself is not used, and it is as large as R, so it is released at
    // once. The inverse below still comes from solve(R, I).
    const vector sigma = arma::sqrt(kept_covariance.diag());
    const matrix sigma_pair = sigma*sigma.t();
    const matrix corr = kept_covariance/sigma_pair;
    matrix chol_factor;
    if (!arma::chol(chol_factor, corr, "lower")) [[unlikely]] {
      critical("{}: masked correlation matrix not positive definite",
        fname);
      exit(1);
    }
    chol_factor.reset();

    // Solve R X = I: each column of X is the solution for one unit
    // vector on the right-hand side, so X is R^-1. A wrong inverse would
    // change every chi2; stop here if the residual exceeds tolerance.
    const matrix ident =
        arma::eye<matrix>(retained, retained);
    matrix inv_corr;
    if (!arma::solve(inv_corr, corr, ident)) [[unlikely]] {
      critical("{}: inversion of the masked correlation matrix failed",
        fname);
      exit(1);
    }
    const double residual = arma::abs(corr*inv_corr - ident).max();
    if (!(residual < 1.0e-8)) [[unlikely]] {
      critical("{}: the inverse of the masked correlation matrix is wrong "
        "(max |R R^-1 - I| = {})", fname, residual);
      exit(1);
    }
    this->inv_cov_masked_sqzd_ = inv_corr/sigma_pair;
    if (!this->inv_cov_masked_sqzd_.is_finite()) {
      critical("{}: inverse covariance is not finite in data units", fname);
      exit(1);
    }
  }

  // --- 5. EXACT SYMMETRY ---

  // solve(R, I) is symmetric only to round-off. Copying the lower
  // triangle into the upper one makes (a,b) and (b,a) the same double.
  // Iteration a writes the above-diagonal part of column a and reads
  // the below-diagonal part of row a, so no entry is both read and
  // written and the iterations run in parallel safely.
  #pragma omp parallel for schedule(static)
  for (int a=0; a<retained; a++) {
    for (int b=0; b<a; b++) {
      this->inv_cov_masked_sqzd_(b,a) = this->inv_cov_masked_sqzd_(a,b);
    }
  }
}

// ---------------------------------------------------------------------------
// chi2 of a full-length theory vector t against the loaded data d:
//
//   chi2 = (t - d)^T C^-1 (t - d)
//
// summed over the retained rows only, with C^-1 the stored inverse of the
// retained covariance block. check_layout runs first.
//
// Validation: critical() + exit(1) when the layout check fails, the input
// length differs from the full layout, or chi2 is negative or not finite.
//
// Parameters:
//   datavector - full-length theory vector (masked rows are ignored)
//   current    - the layout the caller used to build datavector
//
// Returns:
//   chi2
// ---------------------------------------------------------------------------
double IP::get_chi2(
    const vector& datavector,        // theory prediction in full row order
    const DataVectorLayout& current  // current model layout
  ) const
{
  this->check_layout(current);
  const vector delta = this->sqzd_theory_data_vector(datavector) -
                       this->data_masked_.elem(this->kept_);
  const double chi2 = arma::dot(delta, this->inv_cov_masked_sqzd_*delta);
  if (!(chi2 >= 0.0) || !std::isfinite(chi2)) {
    critical("IP::get_chi2: chi2 = {} (invalid)", chi2);
    exit(1);
  }
  return chi2;
}

// Retained rows -> full length: input (get_ndata_sqzd entries, in file
// order) goes to the retained rows, zeros elsewhere. A wrong input length
// gives critical() + exit(1).
vector IP::expand_theory_data_vector_from_sqzd(const vector& input) const
{
  if (this->kept_.n_elem != input.n_elem) {
    critical("IP: invalid retained vector length");
    exit(1);
  }
  vector result(this->get_ndata(), arma::fill::zeros);
  result.elem(this->kept_) = input;
  return result;
}

// Full length -> retained rows: the entries of input at the retained
// rows, in file order. A wrong input length gives critical() + exit(1).
vector IP::sqzd_theory_data_vector(const vector& input) const
{
  if (this->mask_.n_elem != input.n_elem) {
    critical("IP: invalid input data vector length");
    exit(1);
  }
  return input.elem(this->kept_);
}

// ---------------------------------------------------------------------------
// 3x2pt DATA-VECTOR LAYOUT, FILL AND CALIBRATION
// ---------------------------------------------------------------------------
// The three stages of a prediction, drawn in the lifecycle diagram of
// generic_interface.hpp (above enum class Space): build the layout, fill,
// calibrate and score.
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Append the three optical blocks to a layout, in file order "ss", "gs",
// "gg", after any blocks it already holds.
//
// Shear has two angular correlation functions in real space, but just
// the EE spectrum in Fourier space. Disabled blocks keep their lengths.
// With bins = Ntable.Ntheta (real) or like.Ncl (Fourier):
//   - ss: 2 * bins * shear_Npowerspectra in real space (xi_+, xi_-),
//         bins * shear_Npowerspectra in Fourier space (EE);
//   - gs: bins * ggl_Npowerspectra;
//   - gg: bins * clustering_Npowerspectra (one auto pair per lens bin).
//
// Each block is enabled by its like.probe[] slot (init_probes). When gs
// is enabled, the (lens, source) bins (ZL(n), ZS(n)) of every gs pair
// also go into layout.bin_pairs, so a different pair selection of the
// same size changes the layout.
//
// An enabled Fourier ss block needs like.lmax_shear > 0 (else critical()
// + exit(1)) and records it in layout.shear_band_limit, so a different
// shear cut also changes the layout.
//
// Parameters:
//   layout - the layout to extend; the CMB and cluster interfaces append
//            their blocks after these
//   space  - Space::real or Space::fourier
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void append_3x2pt_blocks(
    DataVectorLayout& layout, // data-vector block layout to extend
    Space space               // real or Fourier observation space
  )
{
  const bool real = Space::real == space;
  const int64_t bins = real ? Ntable.Ntheta : like.Ncl;
  if (!real && like.probe[PROBE_SS]) {
    if (like.lmax_shear <= 0) {
      critical("Set a positive shear multipole limit for Fourier shear");
      exit(1);
    }
    layout.shear_band_limit = like.lmax_shear;
  }
  layout.append("ss", (real ? 2 : 1)*bins*tomo.shear_Npowerspectra,
    like.probe[PROBE_SS]);
  layout.append("gs", bins*tomo.ggl_Npowerspectra, like.probe[PROBE_GS]);
  if (like.probe[PROBE_GS]) {
    for (int n=0; n<tomo.ggl_Npowerspectra; n++) {
      const std::array<int, 2> pair = {ZL(n), ZS(n)};
      layout.bin_pairs.push_back(pair);
    }
  }
  layout.append("gg", bins*tomo.clustering_Npowerspectra, like.probe[PROBE_GG]);
}

// ---------------------------------------------------------------------------
// The layout of a 3x2pt-only measurement: an empty layout named after its
// loader ("init_data_real" or "init_data_fourier", the Python names that
// error messages ask to call again), plus the three optical blocks.
// Projects with CMB or cluster blocks append theirs to this layout.
//
// Parameters:
//   space - Space::real or Space::fourier
//
// Returns:
//   the layout, built from the current probes, binning and tomographic
//   pairs; nothing is stored
// ---------------------------------------------------------------------------
DataVectorLayout layout_3x2pt(Space space)
{
  DataVectorLayout layout(space, Space::real == space ?
    "init_data_real" : "init_data_fourier");
  append_3x2pt_blocks(layout, space);
  return layout;
}

// ---------------------------------------------------------------------------
// Evaluate the 3x2pt model at the retained rows of dv.
//
// dv normally comes from IP::prediction (zeros). Only rows with mask 1 in
// enabled blocks are written, so masked rows stay 0. Inside a block, row
// offset + bins * nz + i holds tomographic pair nz at bin i.
//
// The real-space ss block, with P = shear_Npowerspectra pairs and bins
// angular rows per entry:
//
//   [ xi_+(pair 0) .. xi_+(pair P-1) | xi_-(pair 0) .. xi_-(pair P-1) ]
//
// The shear block:
//   - ss, real space: xi_+ of every pair first, then xi_- of every pair
//     (xi_pm_tomo with +1 and -1); the xi_- rows start bins * pairs later.
//   - ss, Fourier space: one batch call returns EE and BB for every pair;
//     only EE is stored, and only in bands with ell < like.lmax_shear.
//
// The galaxy blocks:
//   - gs: w_gammat_tomo in real space; in Fourier space the Limber batch
//     C_gs_tomo_limber_nointerp_ells or the non-Limber C_gs_tomo_ells.
//     like.adopt_limber[LIMBER_GS] chooses in both spaces.
//   - gg: auto-correlations only (pair nz = lens bin nz with itself);
//     w_gg_tomo in real space; in Fourier space the Limber batch or the
//     non-Limber C_gg_tomo_ells, chosen by like.adopt_limber[LIMBER_GG].
//
// A row of each Fourier batch spans the same bands. The shear reader
// returns both modes, although the data vector stores only the E mode.
//
// Validation: check_layout compares the whole layout, appended CMB or
// cluster blocks included, with the loaded one; dv must have the layout's
// length and space; else critical() + exit(1).
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void fill_3x2pt_blocks(
    vector& dv,                     // prediction vector in full row order
    const DataVectorLayout& layout, // matching data-vector block layout
    Space space                     // real or Fourier observation space
  )
{
  // Validation: the layout against the loaded measurement, then the
  // length and the space of dv.
  const IP& survey = IP::get_instance();
  survey.check_layout(layout);
  if (dv.n_elem != static_cast<arma::uword>(layout.size()) ||
      space != layout.space) [[unlikely]] {
    critical("fill_3x2pt_blocks: incompatible data vector or space");
    exit(1);
  }

  const bool real = Space::real == space;
  const int bins = real ? Ntable.Ntheta : like.Ncl;
  const auto& ss = layout.block("ss");
  const auto& gs = layout.block("gs");
  const auto& gg = layout.block("gg");

  // ss: the two spaces fill the shear block differently.
  if (ss.enabled && ss.size > 0) {
    const int pairs = tomo.shear_Npowerspectra;
    if (real) {
      // xi_+ and xi_- of the same pair and bin sit bins * pairs rows apart.
      for (int nz=0; nz<pairs; nz++) {
        const int z1 = Z1(nz);
        const int z2 = Z2(nz);
        for (int i=0; i<bins; i++) {
          const int plus = ss.offset + bins*nz + i;
          const int minus = plus + bins*pairs;
          if (survey.get_mask(plus)) {
            dv(plus) = xi_pm_tomo(1, i, z1, z2, 1);
          }
          if (survey.get_mask(minus)) {
            dv(minus) = xi_pm_tomo(-1, i, z1, z2, 1);
          }
        }
      }
    }
    else {
      // One batch returns EE and BB for every pair and band; only EE
      // enters, in the bands below like.lmax_shear.
      double** ee = (double**) malloc2d(pairs, bins);
      double** bb = (double**) malloc2d(pairs, bins);
      C_ss_tomo_limber_nointerp_ells(like.ell, bins, pairs, ee, bb);
      for (int nz=0; nz<pairs; nz++) {
        for (int i=0; i<bins; i++) {
          const int index = ss.offset + bins*nz + i;
          if (survey.get_mask(index) && like.ell[i] < like.lmax_shear) {
            dv(index) = ee[nz][i];
          }
        }
      }
      free(ee);
      free(bb);
    }
  }

  // gs: in Fourier space one batch (Limber or non-Limber) fills every pair
  // and band first; in real space w_gammat_tomo runs per retained row.
  if (gs.enabled && gs.size > 0) {
    const int pairs = tomo.ggl_Npowerspectra;
    const int limber = like.adopt_limber[LIMBER_GS];
    double** signal = nullptr;
    if (!real) {
      signal = (double**) malloc2d(pairs, bins);
      if (1 == limber) {
        C_gs_tomo_limber_nointerp_ells(like.ell, bins, pairs, signal);
      }
      else {
        C_gs_tomo_ells(like.ell, bins, pairs, signal);
      }
    }

    for (int nz=0; nz<pairs; nz++) {
      for (int i=0; i<bins; i++) {
        const int index = gs.offset + bins*nz + i;
        if (survey.get_mask(index)) {
          dv(index) = real ? w_gammat_tomo(i, ZL(nz), ZS(nz), limber) :
                             signal[nz][i];
        }
      }
    }
    free(signal);
  }

  // gg: the same two paths as gs, for the auto pair (nz, nz) per lens bin
  if (gg.enabled && gg.size > 0) {
    const int pairs = tomo.clustering_Npowerspectra;
    const int limber = like.adopt_limber[LIMBER_GG];
    double** signal = nullptr;
    if (!real) {
      signal = (double**) malloc2d(pairs, bins);
      if (1 == limber) {
        C_gg_tomo_limber_nointerp_ells(like.ell, bins, pairs, signal);
      }
      else {
        C_gg_tomo_ells(like.ell, bins, pairs, signal);
      }
    }

    for (int nz=0; nz<pairs; nz++) {
      for (int i=0; i<bins; i++) {
        const int index = gg.offset + bins*nz + i;
        if (survey.get_mask(index)) {
          dv(index) = real ? w_gg_tomo(i, nz, nz, limber) : signal[nz][i];
        }
      }
    }
    free(signal);
  }
}

// ---------------------------------------------------------------------------
// Add the point mass, apply the shear calibration and zero the masked
// rows of the 3x2pt blocks.
//
// dv comes from fill_3x2pt_blocks or from an emulator: a prediction
// supplied by an emulator already has the full length.
//
// With m_i = nuisance.shear_calibration_m[i], the multiplicative shear
// bias of source bin i, each enabled block gets:
//   - ss: times (1 + m_i)(1 + m_j) for the source bins i, j of the pair,
//     on both the xi_+ and xi_- rows in real space;
//   - gs: in real space with point_mass, first the point-mass term
//     PointMass::get_pm(lens bin, source bin, theta) at the bin centers of
//     compute_binning_real_space; then times (1 + m) of the source bin;
//   - gg: no factor.
//
// Only the shear-shear block has two factors of (1+m).
//
// Masked rows of every enabled block are set to 0. Disabled blocks stay
// as they are; the mask already removes them from chi2.
//
// Validation: check_layout on the whole layout and dv of the layout's
// length, else critical() + exit(1).
//
// Parameters:
//   dv         - full-length data vector, modified in place
//   layout     - the layout used to build dv
//   point_mass - true (default) adds the point-mass term in real space;
//                false skips it (the force_exclude_pm option of the
//                emulator bindings)
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void calibrate_3x2pt_blocks(
    vector& dv,                     // prediction vector in full row order
    const DataVectorLayout& layout, // matching data-vector block layout
    bool point_mass                 // whether to add lens point-mass terms
  )
{
  // Validation: the layout against the loaded one, then the length of dv.
  const IP& survey = IP::get_instance();
  survey.check_layout(layout);
  if (dv.n_elem != static_cast<arma::uword>(layout.size())) {
    critical("calibrate_3x2pt_blocks: incompatible data vector length");
    exit(1);
  }

  const bool real = Space::real == layout.space;
  const int bins = real ? Ntable.Ntheta : like.Ncl;
  const auto& ss = layout.block("ss");
  const auto& gs = layout.block("gs");
  const auto& gg = layout.block("gg");

  // ss: one factor per source bin of the pair; the real-space xi_- row of
  // the same pair and bin sits bins * pairs later.
  if (ss.enabled) {
    for (int nz=0; nz<tomo.shear_Npowerspectra; nz++) {
      const double scale = (1.0 + nuisance.shear_calibration_m[Z1(nz)])*
                           (1.0 + nuisance.shear_calibration_m[Z2(nz)]);
      for (int i=0; i<bins; i++) {
        const int plus = ss.offset + bins*nz + i;
        dv(plus) = survey.get_mask(plus) ? dv(plus)*scale : 0.0;
        if (real) {
          const int minus = plus + bins*tomo.shear_Npowerspectra;
          dv(minus) = survey.get_mask(minus) ? dv(minus)*scale : 0.0;
        }
      }
    }
  }

  // gs: the point mass needs the angular bin centers, computed once.
  if (gs.enabled && gs.size > 0) {
    vector theta;
    if (real && point_mass) {
      theta = compute_binning_real_space();
    }

    // The point mass is added first, so the (1 + m) factor multiplies it.
    for (int nz=0; nz<tomo.ggl_Npowerspectra; nz++) {
      const int zs = ZS(nz);
      for (int i=0; i<bins; i++) {
        const int index = gs.offset + bins*nz + i;
        if (!survey.get_mask(index)) {
          dv(index) = 0.0;
          continue;
        }
        if (real && point_mass) {
          dv(index) += PointMass::get_instance().get_pm(ZL(nz), zs, theta(i));
        }
        dv(index) *= 1.0 + nuisance.shear_calibration_m[zs];
      }
    }
  }

  // gg: no calibration; only the masked rows are set to 0.
  if (gg.enabled) {
    for (int i=gg.offset; i<gg.offset + gg.size; i++) {
      if (!survey.get_mask(i)) {
        dv(i) = 0.0;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// The 3x2pt model data vector of the loaded measurement: layout_3x2pt,
// IP::prediction (zeros of the full length, after the layout check),
// fill_3x2pt_blocks and calibrate_3x2pt_blocks with the point mass.
//
// Parameters:
//   space - Space::real or Space::fourier
//
// Returns:
//   the full-length vector; masked rows and disabled blocks hold 0
// ---------------------------------------------------------------------------
vector compute_3x2pt(Space space)
{
  const auto layout = layout_3x2pt(space);
  vector dv = IP::get_instance().prediction(layout);
  fill_3x2pt_blocks(dv, layout, space);
  calibrate_3x2pt_blocks(dv, layout);
  return dv;
}

// ---------------------------------------------------------------------------
// Baryon principal components (PCs) of the data vector.
//
// Each baryon scenario s (a hydrodynamical simulation listed in
// BaryonScenario) changes the model data vector by D_s = t_s - t_DM, with
// t_DM the dark-matter-only prediction. A likelihood then samples one
// amplitude Q_i per PC (compute_add_baryons_pcs).
//
// Whitening: with the covariance C = L L^T (L lower triangular), a
// vector x of covariance C becomes L^-1 x of unit covariance, so every
// direction carries the same noise. In these units the singular values
// measure signal-to-noise.
//
// PHYSICAL DERIVATION & LOGIC FLOW
// 1. Cholesky factor of the retained covariance, C = L L^T, and L^-1.
// 2. t_DM with no baryon contamination (reset_bary_struct).
// 3. t_s for every scenario; D holds the differences D_s as columns
//    (retained rows only).
// 4. Singular value decomposition L^-1 D = U Sigma V^T: the columns u_i
//    of U, ordered by decreasing Sigma_i, are the whitened directions.
// 5. PC_i = L u_i, back in data units, for the first nscenarios columns.
// 6. Each PC is expanded to the full layout, with zeros at masked rows.
//
// Side effects:
//   - bumps cosmology.random before every prediction and at the end, so
//     the tables built from P(k) rebuild at each scenario switch;
//   - leaves the baryon scenario cleared (reset_bary_struct): any
//     contamination set before the call is gone. This holds also when a
//     scenario reload or a prediction throws (RestoreMatterPower below);
//   - does not store the PCs: the caller passes them to
//     BaryonScenario::set_pcs (the set_baryon_pcs binding).
//
// The factorizations and the SVD run on one thread (ScopedSerialAlgebra);
// the predictions keep the full CosmoLike team.
//
// Validation: critical() + exit(1) when predict is null, no scenarios are
// set, the scenario count is not in [1, retained rows] (a measurement must
// be loaded), or the Cholesky factor, its inverse or the SVD fails.
//
// Parameters:
//   predict - function returning the full-length model data vector of the
//             current setup (for example compute_3x2pt in real space)
//
// Returns:
//   (get_ndata x nscenarios) matrix; column i is PC_i
// ---------------------------------------------------------------------------
matrix compute_baryon_pcas(vector (*predict)())
{
  static constexpr std::string_view fname = "compute_baryon_pcas"sv;
  IP& ip = IP::get_instance();
  const int ndata = ip.get_ndata();
  const int ndata_sqzd = ip.get_ndata_sqzd();
  BaryonScenario& bs = BaryonScenario::get_instance();
  if (nullptr == predict || !bs.is_scenarios_set()) [[unlikely]] {
    critical("{}: prediction function or baryon scenarios not set", fname);
    exit(1);
  }
  const int nscenarios = bs.nscenarios();
  if (nscenarios <= 0 || ndata_sqzd <= 0 ||
      nscenarios > ndata_sqzd) [[unlikely]] {
    critical("{}: invalid PCA dimensions: {} scenarios, {} retained rows",
             fname, nscenarios, ndata_sqzd);
    exit(1);
  }

  // --- 1. CHOLESKY FACTOR OF THE COVARIANCE ---

  // The factorization runs on one thread: set_blas_single_threaded caps a
  // pthreads OpenBLAS, and ScopedSerialAlgebra caps the OpenMP team that
  // an OpenMP OpenBLAS reads on every call outside a parallel region (its
  // threaded factorizations can return wrong results). The scope closes
  // before the scenario loop below, whose data-vector evaluations keep
  // the full CosmoLike team.
  debug("{}: Cholesky Decomposition of the cov Matrix begins", fname);
  set_blas_single_threaded();
  matrix chol_lower;
  matrix inv_chol_lower;
  {
    [[maybe_unused]] const ScopedSerialAlgebra serial_algebra;
    if (!arma::chol(chol_lower, ip.get_cov_masked_sqzd(), "lower") ||
        !arma::inv(inv_chol_lower, chol_lower)) [[unlikely]] {
      critical("{}: Cholesky or inverse factorization failed", fname);
      exit(1);
    }
  }
  debug("{}: Cholesky Decomposition of the cov Matrix ends", fname);

  // --- 2. DARK-MATTER-ONLY DATA VECTOR ---

  debug("{}: Comp. DM only data vector begins", fname);
  cosmology.random = RandomNumber::get_instance().get();
  reset_bary_struct(); // make sure there is no baryon contamination
  vector dv_dm = ip.sqzd_theory_data_vector(predict());
  debug("{}: Comp. DM only data vector ends", fname);

  // --- 3. ONE DIFFERENCE COLUMN PER BARYON SCENARIO ---

  // One iteration switches on scenario i under a new cosmology.random key
  // (so every table built from P(k) rebuilds), predicts the data vector
  // and stores t_s - t_DM, on the retained rows, in column i.
  matrix scenario_deltas = matrix(ndata_sqzd, nscenarios);
  {
    // Table reloads or predictions may throw. Always leave the next call
    // with dark-matter-only power and a new cosmology key.
    //
    // restore is a local object whose destructor does that work. C++
    // runs the destructor when this scope closes, after the last
    // scenario or while an exception leaves the scope (RAII). A
    // critical() + exit(1) ends the process and skips it.
    struct RestoreMatterPower {
      ~RestoreMatterPower() {
        reset_bary_struct();
        cosmology.random = RandomNumber::get_instance().get();
      }
    } restore;

    for (int i=0; i<nscenarios; i++) {
      debug("{}: comp. dv w/ scenario {} begins", fname, bs.get_scenario(i));
      cosmology.random = RandomNumber::get_instance().get();
      if (bs.is_allsims_file_set()) {
        init_baryons_contamination(bs.get_scenario(i), bs.get_allsims_file());
      }
      else {
        init_baryons_contamination(bs.get_scenario(i));
      }
      vector dv = ip.sqzd_theory_data_vector(predict());
      scenario_deltas.col(i) = dv - dv_dm;
      debug("{}: comp. dv w/ scenario {} ends", fname, bs.get_scenario(i));
    }
  }

  // --- 4. WHITENED DIFFERENCES AND THEIR SVD ---

  // Weight the differences by the inverse Cholesky factor, then
  // decompose; one thread again for the SVD and the dense products.
  matrix left_vectors, right_vectors, pcs_sqzd;
  vector singular_values;
  {
    [[maybe_unused]] const ScopedSerialAlgebra serial_algebra;
    if (!arma::svd(left_vectors, singular_values, right_vectors,
                   inv_chol_lower * scenario_deltas)) [[unlikely]] {
      critical("{}: scenario singular value decomposition failed", fname);
      exit(1);
    }

    // --- 5. PCs IN DATA UNITS: PC_i = L u_i ---
    pcs_sqzd = chol_lower * left_vectors;
  }

  // --- 6. EXPAND TO THE FULL LAYOUT ---

  // Only the first nscenarios columns of L U are kept; masked rows get 0.
  matrix pcs_full = matrix(ndata, nscenarios);
  for (int i=0; i<nscenarios; i++) {
    pcs_full.col(i) = ip.expand_theory_data_vector_from_sqzd(pcs_sqzd.col(i));
  }
  return pcs_full;
}

// ---------------------------------------------------------------------------
// Class PointMass MEMBER FUNCTIONS
// ---------------------------------------------------------------------------
// Point-mass contribution to gamma_t(theta) for lens bin zl, source bin zs:
//
//   pm = 4 pi (G/c^2) B_zl 1e13 g_tomo(a_l, zs) / (theta^2 chi_l a_l^3)
//
// with a_l = 1/(1 + zmean(zl)), chi_l = chi(a_l), B_zl = pm_[zl] from
// set_pm_vector, g_tomo the lens efficiency of source bin zs, and
// Goverc2 = 1.6e-23. The a_l^3 (rather than a_l) in the denominator
// matches the DES y3_production convention.
//
// Units: chi is in cosmolike's c/H0 units (cosmo3D.c; coverH0 =
// 2997.92 Mpc/h), theta in rad, g_tomo dimensionless. Goverc2 =
// 1.6e-23 is G/c^2 = 4.79e-20 Mpc/Msun divided by coverH0, i.e. G/c^2
// in c/H0 distance units per Msun/h; the 1e13 then puts the sampled
// amplitude B_zl in units of 10^13 Msun/h, and the returned gamma_t
// is dimensionless.
//
// Validation, each failure critical() + exit(1): a point mass stored for
// lens bin zl; zs in [0, shear_nbin); theta finite and > 0; a finite,
// positive lens distance chi_l.
//
// Returns:
//   the point-mass gamma_t contribution for the (zl, zs) pair at theta
// ---------------------------------------------------------------------------
double PointMass::get_pm(
    const int zl,       // lens-bin index
    const int zs,       // source-bin index
    const double theta  // angular separation [rad]
  ) const
{
  static constexpr std::string_view fname = "PointMass::get_pm"sv;
  debug("{}: {}", fname, errbegins);
  if (zl < 0 ||
      static_cast<int>(this->pm_.n_elem) <= zl) [[unlikely]] {
    critical("{}: no point mass for lens bin {} ({} set): call "
             "set_point_mass for every lens bin", fname, zl, this->pm_.n_elem);
    exit(1);
  }
  if (zs < 0 || zs >= redshift.shear_nbin ||
      !std::isfinite(theta) || theta <= 0.0) {
    critical("{}: invalid source bin or angle", fname);
    exit(1);
  }
  constexpr double Goverc2 = 1.6e-23;
  const double a_lens = 1.0/(1.0 + zmean(zl));
  const double chi_lens = chi(a_lens);
  if (!(chi_lens > 0.0) || !std::isfinite(chi_lens)) {
    critical("{}: lens distance must be finite and positive", fname);
    exit(1);
  }
  debug("{}: {}", fname, errends);
  return 4*M_PI*Goverc2*this->pm_[zl]*1.e+13*
    g_tomo(a_lens, zs)/(theta*theta)/(chi_lens*a_lens*a_lens*a_lens);

}

} // end namespace cosmolike_interface
