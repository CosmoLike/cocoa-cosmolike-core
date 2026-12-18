#include "cosmolike/generic_interface.hpp"
#include <bit>
#include <cctype>
#include <cstring>
#include <dlfcn.h>
#include <string_view>
#include <utility>
using namespace std::literals; // enables "sv" literal

// Python Binding
namespace py = pybind11;

// boost library
#include <boost/algorithm/string.hpp>
#include <boost/algorithm/string/replace.hpp>
#include <boost/lexical_cast.hpp>

// std::isnan: -ffast-math (through -ffinite-math-only) optimizes the
// check away at run time, so the NaN guards below need builds without
// it; see stackoverflow.com/a/47703550/2472169

static constexpr std::string_view errbegins = "Begins Execution"sv;
static constexpr std::string_view errends = "Ends Execution"sv;
static constexpr std::string_view errleii = "logical error, internal inconsistent"sv;
static constexpr std::string_view erriiwz = "incompatible input vector with size = "sv;
static constexpr std::string_view errnanit = "NaN found on interpolation table"sv;
static constexpr std::string_view errnance = "common error if `params_values.get(p, None)` return None"sv;
static constexpr std::string_view errnance2 = "{}: NaN found on index {} ({})."sv;
static constexpr std::string_view errorns = "{}: {}={} not supported (max={})"sv;
static constexpr std::string_view errorns2 = "{}: {} = {} not supported"sv;
static constexpr std::string_view debugsel = "{}: {} = {} selected."sv;
static constexpr std::string_view errornset = "{}: {} not set (?ill-defined) prior to this function call"sv;
static constexpr std::string_view errorsz1d = "{}: {} {} (!= {})"sv;
static constexpr std::string_view erroric0 ="{}: {} incompatible input"sv;

static const int force_cache_update_test = 0;

using vector = arma::Col<double>;
using matrix = arma::Mat<double>;
using cube = arma::Cube<double>;
using spdlog::info;
using spdlog::debug;
using spdlog::critical;
// Interface functions take and return arma types (arma::Col, arma::Mat,
// arma::Cube); the carma headers pulled in by generic_interface.hpp
// convert them to and from numpy arrays at the pybind11 boundary.

namespace cosmolike_interface
{

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// AUX FUNCTIONS (PRIVATE)
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// Ask the linked OpenBLAS to run BLAS matrix operations on one thread
// while CosmoLike's explicit OpenMP loops use the requested number of
// workers.
//
// Armadillo sends matrix products, eigenvalue calculations and inversions
// to BLAS/LAPACK. OpenBLAS can start its own workers there, independently
// of CosmoLike's parallel loops. Besides oversubscribing the machine, its
// threaded factorization has produced incorrect cluster covariance
// inverses.
//
// Set the OpenBLAS limit directly: an OpenMP build of OpenBLAS need not
// obey OPENBLAS_NUM_THREADS. How long the limit lasts depends on the
// build:
//   pthreads build - it stays at one until changed again.
//   OpenMP build   - (pinned by Cocoa's macOS conda environment) every
//     BLAS call outside a parallel region resizes the team to
//     omp_get_max_threads(), capped at the value that function had when
//     OpenBLAS was loaded (num_cpu_avail in OpenBLAS's common_thread.h).
//     After set_omp_threads(n) the next BLAS call therefore sizes its
//     team to min(n, load-time value): BLAS stays serial only when
//     OMP_NUM_THREADS was 1 at load (the Cocoa default). The dense
//     algebra call sites therefore also hold a ScopedSerialAlgebra
//     guard (generic_interface.hpp), which caps omp_get_max_threads()
//     at one for the factorization scope and restores the team after.
// dlsym finds the function in the loaded libraries without requiring an
// OpenBLAS-specific link symbol when another BLAS backend is used.
//
// Called during interface initialization, when choosing the OpenMP team,
// and before either covariance inversion. The latter call reasserts the
// limit if another library has changed it since initialization.
//
// Cache invalidation:
// the function address is looked up once; loaded BLAS libraries remain
// installed for the lifetime of the interface.
//
// Parameters / returns:
// none; changes the linked OpenBLAS thread limit, when available.
// ---------------------------------------------------------------------------
void set_blas_single_threaded()
{
  // The address returned by dlsym is callable as a function taking one
  // integer (the thread limit) and returning no value.
  using blas_thread_setter = void (*)(int);
  static const blas_thread_setter set_threads =
    reinterpret_cast<blas_thread_setter>(
      dlsym(RTLD_DEFAULT, "openblas_set_num_threads"));

  // A different BLAS backend need not provide this OpenBLAS entry point.
  if (set_threads != nullptr) {
    set_threads(1);
  }
}


// ---------------------------------------------------------------------------
// Parse one whitespace-trimmed token as a double, accepting underflow and
// rejecting overflow.
//
// Cosmolike covariance and data-vector tables routinely contain entries
// well below DBL_MIN (~2.2e-308), e.g. deep-tail covariance off-diagonals
// or noise-model entries pre-multiplied by tiny prefactors. Such values are
// numerically fine: they round to a subnormal or to 0.0, which is exactly
// what the downstream Cholesky / matrix-vector code expects. std::stod and
// std::stold throw std::out_of_range on any ERANGE, with no distinction
// between
//
//     (a) overflow  -> result is +/-HUGE_VAL, truly unusable, rejected here;
//     (b) underflow -> result is a finite subnormal or 0.0, perfectly safe;
//
// under which a table holding a legitimate 1e-320 aborts the run before a
// single likelihood is evaluated. std::strtod keeps the two cases apart:
// errno is set on either range error, and std::isfinite(v) is false for
// +/-HUGE_VAL and NaN but true for every normal, subnormal and zero value,
// so only the non-finite branch is treated as fatal.
//
// Implementation notes:
//   - errno must be cleared before the call. strtod sets errno on range
//     errors but never clears it, so a leftover ERANGE from an earlier
//     call elsewhere would otherwise be misattributed to this parse.
//   - end == tok.c_str() is the canonical "no digits consumed" check;
//     this catches empty tokens, pure whitespace, and garbage like "abc".
//   - Tokens like "nan" and "inf" parse without a range error, so they
//     come back as NaN or +/-inf rather than being rejected; a caller
//     that must exclude them needs its own isfinite check.
//
// Error behavior: throws std::runtime_error when the token contains no
// numeric prefix (strtod consumes zero characters) or on overflow
// (errno == ERANGE with a non-finite result).
//
// Parameters:
//   tok - the token to parse
//
// Returns:
//   the parsed double; underflowed input comes back as subnormal or 0.0
// ---------------------------------------------------------------------------
double parse_double_or_throw(const std::string& tok) {
  errno = 0;
  char* end = nullptr;
  const double v = std::strtod(tok.c_str(), &end);

  if (end == tok.c_str()) {
    throw std::runtime_error(
      fmt::format("read_table: cannot parse '{}' as double", tok));
  }
  if (errno == ERANGE && !std::isfinite(v)) {
    throw std::runtime_error(
      fmt::format("read_table: range error parsing '{}' (non-finite)", tok));
  }
  return v;
}

// ---------------------------------------------------------------------------
// Read a whitespace-delimited numeric ASCII table into an arma matrix.
//
// Stages:
//   1. Slurp the whole file into one string (single read).
//   2. Split into lines; drop lines starting with "#".
//   3. Tokenize the first line to fix the column count, then parse the
//      remaining lines in parallel (OpenMP) with parse_double_or_throw.
//
// Validation / error behavior: critical() + exit(1) when the file cannot be
// opened, is empty, or a row disagrees with the first-row column count;
// parse_double_or_throw throws std::runtime_error on unparsable or
// overflowing tokens (underflow to subnormal/zero is accepted). Only a
// first-row error reaches the caller as an exception: later rows parse
// inside the OpenMP loop, where an uncaught throw terminates the process.
//
// Parameters:
//   file_name - path of the ASCII table
//
// Returns:
//   (nrows x ncols) matrix of the parsed values
// ---------------------------------------------------------------------------
arma::Mat<double> read_table(const std::string file_name)
{
  std::ifstream input_file(file_name);
  if (!input_file.is_open()) {
    critical("{}: file {} cannot be opened", "read_table", file_name);
    exit(1);
  }

  // --------------------------------------------------------
  // Read the entire file into memory
  // --------------------------------------------------------

  std::string tmp;
  
  input_file.seekg(0,std::ios::end);
  
  tmp.resize(static_cast<size_t>(input_file.tellg()));
  
  input_file.seekg(0,std::ios::beg);
  
  input_file.read(&tmp[0],tmp.size());
  
  input_file.close();
  
  if (tmp.empty())
  {
    critical("{}: file {} is empty", "read_table", file_name);
    exit(1);
  }
  
  // --------------------------------------------------------
  // Second: Split file into lines
  // --------------------------------------------------------
  
  std::vector<std::string> lines;
  lines.reserve(50000);

  boost::trim_if(tmp, boost::is_any_of("\t "));
  
  boost::trim_if(tmp, boost::is_any_of("\n"));
  
  boost::split(lines, tmp,boost::is_any_of("\n"), boost::token_compress_on);
  
  // Erase comment lines (the token-compressed split above already
  // dropped blank lines)
  auto check = [](std::string mystr) -> bool
  {
    return boost::starts_with(mystr, "#");
  };
  lines.erase(std::remove_if(lines.begin(), lines.end(), check), lines.end());
  if (lines.empty()) {
    critical("read_table: no data rows in {}", file_name);
    exit(1);
  }
  
  // --------------------------------------------------------
  // Third: Split line into words
  // --------------------------------------------------------

  arma::Mat<double> result;
  size_t ncols = 0;
  
  { // first line
    std::vector<std::string> words;
    words.reserve(100);
    
    boost::trim_left(lines[0]);
    boost::trim_right(lines[0]);

    boost::split(
      words,lines[0], 
      boost::is_any_of(" \t"),
      boost::token_compress_on
    );
    
    ncols = words.size();

    result.set_size(lines.size(), ncols);
    
    for (size_t j=0; j<ncols; j++)
      result(0,j) = parse_double_or_throw(words[j]);
  }

  #pragma omp parallel for schedule(static)
  for (size_t i=1; i<lines.size(); i++)
  {
    std::vector<std::string> words;
    
    boost::trim_left(lines[i]);
    boost::trim_right(lines[i]);

    boost::split(
      words, 
      lines[i], 
      boost::is_any_of(" \t"),
      boost::token_compress_on
    );
    
    if (words.size() != ncols)
    {
      critical("{}: file {} is not well formatted"
                       " (regular table required)", 
                       "read_table", 
                       file_name
                      );
      exit(1);
    }
    
    for (size_t j=0; j<ncols; j++)
      result(i,j) = parse_double_or_throw(words[j]);
  };
  
  return result;
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Normalize a user-facing baryon-simulation label into (name, tag).
//
// Stages: trim and lowercase; restore the canonical family spelling
// (owls_AGN, BAHAMAS, HzAGN, TNG) and translate the legacy temperature
// suffixes into numeric tags (owls_AGN: _t80/_t85/_t87 -> 1/2/3;
// BAHAMAS: _t78/_t76/_t80 -> 1/2/3); split at the last "-" into name and
// integer tag; a label without "-" gets tag = 1.
//
// Validation: more than one "-" is rejected with critical() + exit(1)
// (the two-dash range syntax is expanded earlier, by the two-argument
// BaryonScenario::set_scenarios only).
//
// Parameters:
//   sim - scenario label from python, case-insensitive (e.g. "owls_agn_t80")
//
// Returns:
//   std::tuple(name, tag), e.g. ("owls_AGN", 1)
// ---------------------------------------------------------------------------
std::tuple<std::string,int> get_baryon_sim_name_and_tag(std::string sim)
{
  static constexpr std::string_view fname = "get_baryon_sim_name_and_tag"sv;
  // Desired Convention:
  // (1) Python input: not case sensitive
  // (2) simulation names only have "_" as delimiter, e.g., owls_AGN.
  // (3) simulation IDs are indicated by "-", e.g., antilles-1.
 
  boost::trim_if(sim, boost::is_any_of("\t "));
  sim = boost::algorithm::to_lower_copy(sim);
  
  { // Count occurrences of - (dashes)
    size_t pos = 0; 
    size_t count = 0; 
    std::string tmp = sim;
    while ((pos = tmp.rfind("-")) != std::string::npos) {
      tmp = tmp.substr(0, pos);
      count++;
    }
    if (count > 1) {
      critical("{}: Scenario {} not supported (too many dashes)", fname, sim);
      exit(1);
    }
  }

  if (sim.rfind("owls_agn") != std::string::npos) {
    boost::replace_all(sim, "owls_agn", "owls_AGN");
    boost::replace_all(sim, "_t80", "-1");
    boost::replace_all(sim, "_t85", "-2");
    boost::replace_all(sim, "_t87", "-3");
  } 
  else if (sim.rfind("bahamas") != std::string::npos) {
    boost::replace_all(sim, "bahamas", "BAHAMAS");
    boost::replace_all(sim, "_t78", "-1");
    boost::replace_all(sim, "_t76", "-2");
    boost::replace_all(sim, "_t80", "-3");
  } 
  else if (sim.rfind("hzagn") != std::string::npos) {
    boost::replace_all(sim, "hzagn", "HzAGN");
  }
  else if (sim.rfind("tng") != std::string::npos) {
    boost::replace_all(sim, "tng", "TNG");
  }
  
  std::string name;
  int tag;
  if (sim.rfind('-') != std::string::npos) {
    const size_t pos = sim.rfind('-');
    name = sim.substr(0, pos);
    tag = std::stoi(sim.substr(pos + 1));
  } 
  else { 
    name = sim;
    tag = 1; 
  }

  return std::make_tuple(name, tag);
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// INIT FUNCTIONS
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// How a likelihood option reaches the C kernels (representative rows;
// each project's interface.cpp binds the python names):
//
//   yaml option      -> init_* here            -> C struct field
//                                              -> consumer
//   probe            -> init_probes            -> like.probe[PROBE_SS]..kk
//                       -> gates every Mx2pt block (the hpp templates)
//   n_theta, theta_* -> init_binning_real_space-> Ntable.Ntheta/vt[]
//                       -> real-space kernels (cosmo2D.c)
//   accuracyboost    -> init_accuracy_boost    -> Ntable.N_a/N_ell/...
//                       -> every interpolation-table resolution
//   lmax             -> init_ntable_lmax       -> Ntable.LMAX
//                       -> Legendre sums (cosmo2D.c)
//   mask/cov/data    -> init_data_Mx2pt_N      -> IP singleton
//                       -> IP::get_chi2
//   lens/source file -> init_redshift_distributions_from_files
//                       -> redshift.*_zdist_table -> redshift_spline.c
//   nonlimber_lowrank_gg (+_rank, _lmax)
//                    -> init_lowrank_nonlimber_gg
//                                              -> use_lowrank_DD_GG et al.
//                       -> the w_gg_tomo non-Limber dispatch (cosmo2D.c)
//   nonlinear_kaiser -> init_nonlinear_kaiser_gg
//                                              -> use_nonlinear_kaiser_GG
//                       -> the RSD rows of the non-Limber gg engines
//   nonlimber_tolerance_gg, nonlimber_tolerance_gs
//                    -> init_nonlimber_tolerance
//                                              -> Ntable.NL_tol_gg/gs
//                       -> the early exit of w_gg_tomo and w_gammat_tomo
// ---------------------------------------------------------------------------

// Clears the accuracy-boost baselines (defined next to them, below);
// declared here because initial_setup calls it before they appear.
static void reset_boost_baselines(void);

// Reset hook of the three-point core bridge
// (cosmolike/3pcf/threepcf.c): it frees the bridge's
// cached-model state and supplied copies, which live outside the
// structs exactly like the gg cross-pair list cleared below. The
// reference is weak because only builds that compile the 3PCF module
// carry the bridge; in every other build the symbol stays unresolved,
// the pointer compares equal to NULL and initial_setup skips the
// call, leaving those builds bitwise unchanged.
// Only DESI links the one-loop module. The cluster reset is a C++
// function in this namespace, linked by the two cluster projects.
#if defined(__APPLE__)
extern "C" void reset_pk_1loop(void) __attribute__((weak_import));
void reset_cluster() __attribute__((weak_import));
extern "C" void reset_threepcf_core_bridge(void)
    __attribute__((weak_import));
#else
extern "C" void reset_pk_1loop(void) __attribute__((weak));
void reset_cluster() __attribute__((weak));
extern "C" void reset_threepcf_core_bridge(void) __attribute__((weak));
#endif

// ---------------------------------------------------------------------------
// Reset every Cosmolike global struct to a defined startup state.
//
// First asks OpenBLAS for one thread (set_blas_single_threaded) and loads
// the spdlog verbosity from the environment (SPDLOG_LEVEL). Then zeroes
// every like.probe[] slot (ss, gs, gg, gk, kk, ks and the tSZ slots) and
// the Fourier binning (like.Ncl, like.lrange), runs the reset_*_struct
// family (redshift, nuisance, cosmology, tomo, Ntable, like, cmb), and
// sets the defaults like.adopt_limber[LIMBER_GG] = 0,
// like.adopt_limber[LIMBER_GS] = 1 and pdeltaparams.runmode = "Halofit".
// Module state outside the structs is cleared too: the accuracy-boost
// baselines (reset_boost_baselines), the gg cross-pair list and the k
// window of cosmo2D.c, the run-mode latch of Pdelta (cosmo3D.c), the
// baryon scenario (reset_bary_struct), the cosmo2D.c model switches,
// the non-Limber multipole cap, the point masses (PointMass), the
// loaded measurement (IP::reset: mask, data vector, covariance and the
// binning they were loaded with), the baryon principal components
// (BaryonScenario::reset) and the CMB-lensing options (IPCMB::reset).
// When linked, reset_cluster clears the cluster probes and measurement.
//
// Runs once, before any other init_/set_ call, so later writes land on a
// defined state.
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

  // every probe off; init_probes and init_probes_cluster turn them on
  for (int i=0; i<NPROBES; i++) {
    like.probe[i] = 0;
  }

  like.Ncl = 0;
  like.lrange[RANGE_MIN] = 0;
  like.lrange[RANGE_MAX] = 0;

  // reset bias - pretty important to setup variables to zero or 1 via reset
  reset_redshift_struct();
  reset_nuisance_struct();
  reset_cosmology_struct();
  reset_tomo_struct();
  reset_Ntable_struct();
  reset_variance_tables();
  // Forget the accuracy-boost baselines of any previous setup: the next
  // boost call re-captures them from the defaults just restored (or from
  // a dedicated setter that runs before it), so this build's boost never
  // scales another build's values.
  reset_boost_baselines();
  reset_like_struct();
  reset_cmb_struct();
  // the baryon scenario multiplies P(k) and lives outside the structs
  reset_bary_struct();

  // The gg cross-pair list lives in cosmo2D.c, outside the structs
  // above. Clear it too: a model built after a pair-carrying one in
  // the same process would otherwise inherit pairs between bins it
  // may not have.
  set_gg_cross_pairs(NULL, NULL, 0);
  // and the k window of the UV-fraction scale cuts, which also lives there
  unset_gg_kwindow();
  // the cosmo2D.c model switches, at the values of their definitions
  // there (include_HOD_GX, include_halo_IA, use_lowrank_DD_GG with its
  // rank and multipole cap, use_nonlinear_kaiser_GG)
  set_include_HOD_GX(0);
  set_include_halo_IA(0);
  set_lowrank_DD_GG(0, 5, 150);
  set_nonlinear_kaiser_GG(0);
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
  IPCMB::get_instance().reset();
  // the Python FAST-PT origin flags (pt_cfastpt.c) also outlive the
  // structs: left set, a second model with nuisance.IA_code = 1 that
  // never called set_IA_PS / set_bias_PS would read the previous
  // model's Python tables as its own
  reset_FPT_from_python();
  // the three-point core bridge keeps a cached-model snapshot and
  // supplied copies outside the structs; builds without the 3PCF
  // module leave this weak reference unresolved (NULL) and skip it
  if (reset_threepcf_core_bridge != NULL) {
    reset_threepcf_core_bridge();
  }
  if (reset_pk_1loop != NULL) {
    reset_pk_1loop();
  }
  if (reset_cluster != nullptr) {
    reset_cluster();
  }

  like.adopt_limber[LIMBER_GG] = 0;
  like.adopt_limber[LIMBER_GS] = 1;

  std::string mode = "Halofit";
  memcpy(pdeltaparams.runmode, mode.c_str(), mode.size() + 1);
  reset_pdelta_dispatch();
  debug("{}: {}", fname, errends);
  return;
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Set Ntable.LMAX, the highest multipole of the 2D projection tables, and
// bump Ntable.random so every table keyed on it rebuilds.
//
// Parameters:
//   lmax - new Ntable.LMAX
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void init_ntable_lmax(const int lmax) {
  static constexpr std::string_view fname = "init_ntable_lmax"sv;
  debug("{}: {}", fname, errbegins);
  Ntable.LMAX = lmax;
  Ntable.random = RandomNumber::get_instance().get(); // update cache
  debug("{}: {}", fname, errends);
  return;
}

// ---------------------------------------------------------------------------
// Set the internal coarse ell grid of the Limber C_l tables.
//
// The C_ss, C_gs, C_gk and C_ks tables keep Ntable.N_ell[NODES_DENSE] nodes with
// linear interpolation (the real-space Legendre sums interpolate
// ~100k multipoles through the vectorized gather fill), but their
// construction cost is N_ell x N_pairs Limber quadratures. Those
// spectra are smooth in ln l, so the exact quadrature runs on this
// coarse grid and a cubic spline upsamples to the unchanged N_ell
// nodes at cache-build time. The same knob coarsens the ell axis of
// the dC_X/dlnk scale-cut tables (their ln k axis has its own knob,
// init_ntable_dcx_dlnk_nlnk_internal). 0 disables the trick (exact
// quadrature at every node): the A/B switch for validation. Galaxy
// clustering never uses it (BAO wiggles; see C_gg_tomo_limber).
//
// init_accuracy_boost (the catch-all) also scales this knob, from a
// baseline captured at its first call after initial_setup; calling
// this setter afterwards overwrites the boosted value.
//
// Cache invalidation:
// bumps Ntable.random so every table rebuilds.
//
// Parameters:
//   nell_internal - coarse node count (4 <= n <= Ntable.N_ell[NODES_DENSE]), or 0
//                   for exact
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void init_ntable_ell_internal(const int nell_internal) {
  static constexpr std::string_view fname = "init_ntable_ell_internal"sv;
  debug("{}: {}", fname, errbegins);
  if (nell_internal != 0 &&
      (nell_internal < 4 || nell_internal > Ntable.N_ell[NODES_DENSE])) [[unlikely]] {
    critical("{}: nell_internal = {} not 0 and outside [4, {}]",
             fname, nell_internal, Ntable.N_ell[NODES_DENSE]);
    exit(1);
  }
  Ntable.N_ell[NODES_COARSE] = nell_internal;
  Ntable.random = RandomNumber::get_instance().get(); // update cache
  debug("{}: {}", fname, errends);
  return;
}

// ---------------------------------------------------------------------------
// Set the internal coarse ln k grid of the dC_X/dlnk scale-cut tables.
//
// The (ln k, ln l) tables in cosmo2D_scuts.c cost one exact
// single-node Limber evaluation per entry. When a coarse axis is
// active, the exact evaluations run on the coarse nodes and a
// tensor-product bicubic (spline2d_upsample_uniform, basics.c) fills
// the unchanged dense table. This knob coarsens the ln k axis; the
// ell axis follows Ntable.N_ell[NODES_COARSE]. The ln k direction carries
// the BAO wiggles of P(k); the default (128 of the 256-node grid)
// keeps the measured response error at or below what the retired
// fixed quadrature imposed (max |dRF| 5.9e-3, medians ~1e-6) at
// twice the refill speed. 0 = exact: the A/B switch.
//
// init_accuracy_boost (the catch-all) also scales this knob, from a
// baseline captured at its first call after initial_setup; calling
// this setter afterwards overwrites the boosted value.
//
// Cache invalidation:
// bumps Ntable.random so every table rebuilds.
//
// Parameters:
//   nlnk_internal - coarse ln k node count
//                   (4 <= n <= Ntable.dCX_dlnk_nlnk[NODES_DENSE]), or 0 for exact
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void init_ntable_dcx_dlnk_nlnk_internal(const int nlnk_internal) {
  static constexpr std::string_view fname =
      "init_ntable_dcx_dlnk_nlnk_internal"sv;
  debug("{}: {}", fname, errbegins);
  if (nlnk_internal != 0 &&
      (nlnk_internal < 4 ||
       nlnk_internal > Ntable.dCX_dlnk_nlnk[NODES_DENSE])) [[unlikely]] {
    critical("{}: nlnk_internal = {} not 0 and outside [4, {}]",
             fname, nlnk_internal, Ntable.dCX_dlnk_nlnk[NODES_DENSE]);
    exit(1);
  }
  Ntable.dCX_dlnk_nlnk[NODES_COARSE] = nlnk_internal;
  Ntable.random = RandomNumber::get_instance().get(); // update cache
  debug("{}: {}", fname, errends);
  return;
}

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
//   nm_internal - coarse node count (4 <= n <= Ntable.N_M[NODES_DENSE]), or 0 for
//                 exact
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
// (halo.c ia_tables; Fortuna et al. 2021 use l <= 6): 2, 4 or 6.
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
// Diagnostic read of the smoothed linear variance sigma_field^2(M,a).
// The FFTLog tables in cosmo3D.c integrate each field's spectrum at
// each scale factor. The field also chooses the mean density in the
// Lagrangian relation M = (4 pi/3) rho_field R^3.
//
// Cache invalidation:
// none here; the cached table rebuilds on cosmology.random /
// Ntable.random as usual.
//
// Parameters:
//   M - halo mass in M_sun/h
//   a - scale factor in [limits.a_min, 1]
//   field - 0 for total matter; 1 for cold dark matter plus baryons
//
// Returns:
//   sigma_field^2(M,a), dimensionless. This diagnostic selection does
//   not change halo statistics, which always use the cb field.
// ---------------------------------------------------------------------------
double compute_sigma2(
    const double M,   // mass in M_sun/h
    const double a,   // scale factor
    const int field  // total matter (0) or cold dark matter + baryons (1)
  )
{
  return sigma2_field(M, a, field);
}


// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Re-feed the loaded source and lens histograms through their sample
// setters. An n(z) selection that changes how the stored histograms are
// read (the reconstruction mode and factor, or the file conventions)
// must not wait for a lazy table rebuild: the curve, its endpoint
// support, the per-bin integration bounds and the fiducial lens means
// (the photo-z stretch pivot) all derive from the selection, and only
// the sample setters recompute every one of them together, invalidating
// dependent kernels through the redshift stamps. Samples that are not
// loaded yet are skipped, so calling this before any load changes nothing.
// ---------------------------------------------------------------------------

// Bin-count record. Each stored n(z) table keeps the number of
// tomographic bins it was saved with next to it in the redshift struct
// (redshift.shear_zdist_table_nbin, redshift.clustering_zdist_table_nbin).
// set_*_sample_size can change the declared count (redshift.shear_nbin,
// redshift.clustering_nbin) before the next load, so a stored table
// must be read with its own count, never the declared one. The record
// sits in the struct, not in this file, because the 3pcf bridge also
// installs the source table: every installer writes the same record.

static void reload_loaded_redshift_samples()
{
  // One reload recipe serves both samples: index 0 is the source (shear)
  // sample, index 1 the lens (clustering) sample. Each keeps its own
  // tomographic bin count, histogram length and stored table.
  for (int sample = 0; sample < 2; sample++) {
    // --- 1. LOCATE THE STORED HISTOGRAM OF THIS SAMPLE ---

    // ntomo  - number of tomographic bins.
    // nzbins - number of redshift cells in each histogram column.
    // hist   - the table its loader stored: rows 0 .. ntomo-1 hold one
    //          density column per tomographic bin, and the extra row
    //          ntomo holds the z column shared by every bin.
    const int ntomo = (sample == 0) ? redshift.shear_nbin
                                  : redshift.clustering_nbin;
    const int nzbins = (sample == 0) ? redshift.shear_nzbins
                                   : redshift.clustering_nzbins;
    double** hist = (sample == 0) ? redshift.shear_zdist_table
                                : redshift.clustering_zdist_table;

    // A sample that was never loaded has nothing to re-feed. The new
    // selection already sits in Ntable, so it simply takes effect when
    // this sample is loaded for the first time.
    if (hist == NULL || ntomo == 0) {
      continue;
    }
    const int stored = (sample == 0) ? redshift.shear_zdist_table_nbin
                                     : redshift.clustering_zdist_table_nbin;
    if (stored != ntomo) {
      critical("the stored {} n(z) has {} bins but the sample now has {}: "
               "load the new n(z) before changing the n(z) selection",
               (sample == 0) ? "source" : "lens", stored, ntomo);
      exit(1);
    }

    // --- 2. REBUILD THE LOADER'S INPUT MATRIX FROM THE STORED TABLE ---

    // The sample setters expect the n(z) file layout: one row per
    // redshift cell, column 0 the z column, columns 1 .. ntomo the
    // tomographic densities. The stored table is the transpose of that,
    // so the copy swaps row and column roles cell by cell.
    //
    // The copy is also required for memory safety, not a convenience:
    // the setter releases its previous stored table before installing
    // the new one, so handing it pointers into `hist` would make it
    // read memory that the same call just freed.
    arma::Mat<double> input(nzbins, ntomo + 1);
    for (int k = 0; k < nzbins; k++) {
      input(k, 0) = hist[ntomo][k];   // the shared z column

      for (int i = 0; i < ntomo; i++) {
        input(k, i + 1) = hist[i][k]; // bin i's density in cell k
      }
    }

    // --- 3. RELOAD THROUGH THE USUAL SAMPLE SETTER ---

    // The setter re-derives the curve under the current Ntable
    // selection, rewrites the endpoint support and per-bin projection
    // bounds, recomputes the fiducial lens means for the clustering
    // sample, and bumps the redshift stamp that every dependent kernel
    // watches - the same path a newly supplied histogram takes, so a
    // live selection change cannot leave any derived quantity behind.
    if (sample == 0) {
      set_source_sample(input);
    } else {
      set_lens_sample(input);
    }
  }
}

// ---------------------------------------------------------------------------
// Select the histogram reconstruction without changing the default curve.
//
// 0 keeps the original midpoint interpolant. 1 prepares three, five or seven
// constant cells per input cell, then uses Akima for the final lookup.
// The preparation factor defines the model; accuracy boosts never scale it.
//
// A live switch must reload existing histograms: the two reconstructions
// have different endpoint support, per-bin integration bounds and lens
// means. The sample loaders restore those quantities and invalidate all
// dependent kernels through the redshift stamps, including on 1 -> 0
// and on a factor change with Akima still enabled.
// Called before loading any samples, this only records the selection.
// ---------------------------------------------------------------------------
void init_photoz_histogram_akima(
    const int enabled,            // 0: midpoint, 1: histogram + Akima
    const int preparation_factor // 3, 5 or 7, independent of accuracy boosts
  )
{
  if (enabled != 0 && enabled != 1) {
    critical(
        "photoz_histogram_akima = {}: expected 0 (midpoint) or 1 (Akima)",
        enabled);
    exit(1);
  }

  if (preparation_factor != 3 && preparation_factor != 5 &&
      preparation_factor != 7) {
    critical("photoz_histogram_akima_factor = {}: expected 3, 5 or 7",
             preparation_factor);
    exit(1);
  }

  if (Ntable.photoz_histogram_akima == enabled &&
      Ntable.photoz_histogram_akima_factor == preparation_factor) {
    return;
  }

  Ntable.photoz_histogram_akima = enabled;
  Ntable.photoz_histogram_akima_factor = preparation_factor;
  Ntable.random = RandomNumber::get_instance().get();

  reload_loaded_redshift_samples();
}

// ---------------------------------------------------------------------------
// Select the n(z) ingestion conventions.
//
// Writes Ntable.photoz_interpolation_type, the n(z) stage-1 interpolant
// (0 = cspline, 1 = linear, 2+ = steffen), and
// Ntable.photoz_zmid_convention, the reading of the n(z) file z column
// (0 = Z_LOW left bin edges, values at cell centers z + dz/2; 1 = Z_MID
// sample points). The zmid convention also defines the histogram bin
// edges of the Akima reconstruction, so both readers key their caches
// on these values.
//
// A live change must not wait for those caches: it reloads existing
// histograms through the sample setters, so the curves, their endpoint
// support, the per-bin integration bounds and the fiducial lens means
// (the photo-z stretch pivot) all follow the new convention together,
// and the redshift stamps invalidate every dependent kernel. Unchanged
// values return without touching any cache.
// Called before loading any samples, this only records the selection.
//
// Parameters:
//   interpolation_type - 0 = cspline, 1 = linear, 2+ = steffen
//   zmid_convention    - 0 = Z_LOW left edges, 1 = Z_MID sample points
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void init_photoz_conventions(
    const int interpolation_type,
    const int zmid_convention
  )
{
  if (interpolation_type < 0) {
    critical("photoz_interpolation = {}: expected 0 (cspline), 1 (linear) "
             "or 2+ (steffen)", interpolation_type);
    exit(1);
  }

  if (zmid_convention != 0 &&
      zmid_convention != 1) {
    critical("photoz_zmid = {}: expected 0 (Z_LOW left bin edges) or "
             "1 (Z_MID sample points)", zmid_convention);
    exit(1);
  }

  if (Ntable.photoz_interpolation_type == interpolation_type &&
      Ntable.photoz_zmid_convention == zmid_convention) {
    return;
  }

  Ntable.photoz_interpolation_type = interpolation_type;
  Ntable.photoz_zmid_convention = zmid_convention;
  Ntable.random = RandomNumber::get_instance().get();

  reload_loaded_redshift_samples();
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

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
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// The unboosted NL_Nchi and the last global accuracy boost, shared by
// init_accuracy_boost and init_nonlimber_accuracy_boost so that the same
// rule holds whichever of the two runs last (the baseline is captured
// once per setup, by the first of them to run after initial_setup,
// before either has scaled NL_Nchi).
//
// The non-Limber chi grid is endpoint-inclusive in log chi (cosmo2D.c:
// dlnchi = log(chi_max/chi_min)/(NL_Nchi - 1)), so only interval
// doubling nests its nodes: NL_Nchi - 1 = (baseline - 1)*m with m a
// power of two. The old ceil(baseline * boost) re-placed every node at
// every boost, and two grids then differed by node placement as well as
// resolution: a thin-bin survey measured delta chi2 = 1.3, 1.1 across
// consecutive doublings 8192 -> 16384 -> 32768 - a placement floor, not
// convergence. Nested refinement (the N_a scheme of init_accuracy_boost)
// makes a higher boost strictly tighten the same grid, for the FKEM
// paths and the low-rank engine alike. A combined factor at or below 1
// keeps ceil(baseline * factor), as N_a does.
// ---------------------------------------------------------------------------
static int nl_nchi_base = 0;
static double nl_accuracy_boost = 1.0;

// The baselines init_accuracy_boost multiplies by the boost: boost_base
// holds the unboosted table sizes, fpt_boost_base the unboosted
// C-FAST-PT internal grid fraction (Ntable.FPT_internal_accuracy_boost).
// Its first call after initial_setup captures them, and later calls in
// the same setup reuse them, so calling the boost twice never boosts an
// already boosted size.
//
// They last one setup, not the whole process: reset_boost_baselines,
// called from initial_setup, clears them together with the shared
// non-Limber baseline above. A second likelihood built in the same
// process then scales its own values, including a value a dedicated
// setter such as init_fpt_internal_boost wrote before the boost call;
// baselines kept for the whole process would silently hand it the first
// build's values instead.
static int boost_base[MAX_SIZE_ARRAYS*MAX_SIZE_ARRAYS];
static double fpt_boost_base = 0.0;
// the last accuracy boost, which N_a reads together with
// Ntable.N_a_refinement (set_n_a below)
static double n_a_accuracy_boost = 1.0;

static void reset_boost_baselines(void)
{
  for (int i=0; i<MAX_SIZE_ARRAYS*MAX_SIZE_ARRAYS; i++) {
    boost_base[i] = 0;
  }
  fpt_boost_base = 0.0;
  nl_nchi_base = 0;
  nl_accuracy_boost = 1.0;
  n_a_accuracy_boost = 1.0;
}

static void set_nl_nchi(void)
{
  const double f = nl_accuracy_boost*Ntable.NL_Nchi_boost;
  if (f > 1.0) {
    const double m = pow(2.0, ceil(log2(f)));
    if (m > 1024.0) {
      critical("set_nl_nchi: the non-Limber chi-grid factor {} (the "
               "accuracy and non-Limber boosts, rounded up to a power of "
               "two) exceeds the cap 1024", m);
      exit(1);
    }
    Ntable.NL_Nchi = (nl_nchi_base - 1)*((int) m) + 1;
  }
  else {
    Ntable.NL_Nchi = (int) ceil(nl_nchi_base*f);
  }
}

// ---------------------------------------------------------------------------
// Refine the non-Limber FFTLog chi grid on top of the accuracy boost:
// NL_Nchi - 1 = 511 * m, with m the combined accuracy_boost *
// nonlimber_boost rounded up to a power of two (the nested rule at
// set_nl_nchi; 512 = the baseline). The yaml key nonlimber_accuracyboost
// of every likelihood.
//
// Why a separate knob: the non-Limber C_l (C_gs_tomo, C_cl_tomo and their
// Fourier-space versions) sample the radial kernels on a log chi grid over
// z = 0.002 - 4, and narrow lens bins need a finer grid than the rest of
// cosmolike needs tables. Measured at the 3x2pt fiducial with
// non-Limber gg: roman_kl (10 narrow bins) moves by delta^T C^-1 delta =
// 8.4, 0.09, 1e-5 from NL_Nchi 512 to 1024, 2048, 4096, while roman_fourier,
// roman_real and lsst_y1 move by <= 1e-4 already from 512 to 1024. Raising
// the global accuracy boost would refine NL_Nchi too, together with every
// other table; this refines it alone. The accuracy boost stays global: it
// multiplies NL_Nchi as before, on top of this factor.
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
  if (!(nonlimber_boost > 0)) {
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
// The size of the scale-factor grid of the lensing-efficiency tables,
// Ntable.N_a, from its unboosted value boost_base[0], the last accuracy
// boost and Ntable.N_a_refinement. init_accuracy_boost and
// init_lensing_efficiency_refinement both call it, so the same rule holds
// whichever of the two runs last (the idiom of set_nl_nchi).
//
// The grid is endpoint-inclusive, so N_a - 1 counts its intervals. The
// boost multiplies them by m, a power of two up to 16; the refinement r
// multiplies them once more. Both keep the nodes of every coarser grid,
// and r = 1 gives the sizes of the accuracy boost alone. A boost at
// or below 1 keeps ceil(baseline * boost) nodes, and so
// ceil(baseline * boost) - 1 intervals, before r multiplies them.
// ---------------------------------------------------------------------------
static void set_n_a(void)
{
  if (n_a_accuracy_boost > 1.0) {
    const int m = static_cast<int>(
      fmin(pow(2.0, ceil(log2(n_a_accuracy_boost))), 16.0));
    Ntable.N_a = (boost_base[0] - 1)*m*Ntable.N_a_refinement + 1;
  }
  else {
    const int n = static_cast<int>(ceil(boost_base[0]*n_a_accuracy_boost));
    Ntable.N_a = (n - 1)*Ntable.N_a_refinement + 1;
  }
}

// ---------------------------------------------------------------------------
// Refine the scale-factor grid of the lensing-efficiency tables on top of
// the accuracy boost: N_a - 1 = (baseline - 1) * m * refinement, with m
// the boost rounded up to a power of two (the rule at set_n_a; 256
// nodes = the baseline). The yaml key lensing_efficiency_refinement.
//
// Why a separate knob: g_tomo and its relatives (redshift_spline.c)
// tabulate the lensing efficiencies on this grid and are read by linear
// interpolation. A test of that grid alone keeps every other table at
// accuracyboost 1. The same N_a also sizes the halo-model tables of
// scale factor (halo.c, the sigma^2 field of cosmo3D.c).
//
// Cache invalidation:
// bumps Ntable.random.
//
// Validation: 1 <= refinement <= 16, else critical() + exit(1).
//
// Parameters:
//   refinement - integer multiplier of the N_a - 1 intervals
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void init_lensing_efficiency_refinement(const int refinement)
{
  static constexpr std::string_view fname =
      "init_lensing_efficiency_refinement"sv;
  debug("{}: {}", fname, errbegins);
  if (refinement < 1 || refinement > 16) {
    critical("{}: refinement = {} must be an integer in [1, 16]",
             fname, refinement);
    exit(1);
  }
  // capture the unboosted size, as init_accuracy_boost does, when this
  // setter runs first in the setup
  if (0 == boost_base[0]) {
    boost_base[0] = Ntable.N_a;
  }
  Ntable.N_a_refinement = refinement;
  set_n_a();
  debug("{}: N_a = {}", fname, Ntable.N_a);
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

// The grid sizes the two refinements set, for tests: N_a, and the C
// FAST-PT output grid size the next table build uses (the rule of
// get_FPT_IA and get_FPT_bias). Neither call changes any state.
int get_lensing_efficiency_nodes()
{
  return Ntable.N_a;
}

int get_fastpt_nodes()
{
  return (1100 + 200*Ntable.FPTboost)*Ntable.FPT_refinement;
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
      zmax < 4.0) {
    critical("{}: zmax = {} must be finite and >= 4.0", fname, zmax);
    exit(1);
  }
  if (Ntable.NL_zmax != zmax) {
    Ntable.NL_zmax = zmax;
    Ntable.random = RandomNumber::get_instance().get();
  }
  debug("{}: {}", fname, errends);
}

// Return the configured endpoint, including the default after a reset.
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
// C_gs_tomo). After each block of 16 multipoles, a lens bin (gg) or a
// lens-source pair (gs) whose C_l at the block's last multipole agrees
// with the Limber C_l within the tolerance takes the Limber values from
// the next multipole up to the non-Limber cap. structs.c sets the
// defaults, 0.002 (gg) and 0.01 (gs); the likelihood yaml keys are
// nonlimber_tolerance_gg and nonlimber_tolerance_gs.
// The non-Limber cluster-cluster (w_cc_tomo) and cluster-galaxy
// (w_cg_tomo) projections of cosmo2D_cluster.c read the gg setting as
// given, without the accuracy-boost division described below.
//
// The global accuracy boost AB of init_accuracy_boost refines these
// settings too: above AB = 1 the C_l use tolerance/(1 + 2 (AB - 1)), a
// third at AB = 2 and a fifth at AB = 3 (cosmo2D.c nonlimber_tolerance_gg
// and _gs; get_nonlimber_tolerance returns the values in use). A setting
// of 0 stays 0 at every boost, and AB = 1 uses the settings unchanged.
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
// Return the early-exit tolerances the real-space galaxy C_l use now:
// the settings of init_nonlimber_tolerance after the accuracy-boost
// division (cosmo2D.c nonlimber_tolerance_gg and _gs, the same functions
// w_gg_tomo and w_gammat_tomo call).
//
// Returns:
//   (gg, gs): the effective tolerances of w(theta) and gamma_t
// ---------------------------------------------------------------------------
std::tuple<double, double> get_nonlimber_tolerance()
{
  return std::make_tuple(nonlimber_tolerance_gg(), nonlimber_tolerance_gs());
}

// ---------------------------------------------------------------------------
// Choose the galaxy-galaxy lensing C_l^gs computation, writing
// like.adopt_limber[LIMBER_GS]: 1 = Limber at every multipole (the default); 0 =
// the non-Limber C_gs_tomo below limits.LMAX_NOLIMBER, in gamma_t
// (w_gammat_tomo) and in the Fourier-space data vectors (C_gs_tomo_ells).
// Likelihood yaml key: adopt_limber_gs. Example: adopt_limber_gs: 0 in
// combo_3x2pt.yaml -> the likelihood calls init_adopt_limber_gs(0) and the
// next data vector uses the non-Limber path. No cache key is bumped here:
// w_gammat_tomo keys its cache on the flag itself.
//
// Validation: the value must be 0 or 1, else critical() + exit(1).
//
// Parameters:
//   adopt_limber_gs - 1 = Limber everywhere, 0 = non-Limber at low ell
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void init_adopt_limber_gs(const int adopt_limber_gs)
{
  static constexpr std::string_view fname = "init_adopt_limber_gs"sv;
  debug("{}: {}", fname, errbegins);
  if (adopt_limber_gs != 0 && adopt_limber_gs != 1) {
    critical("{}: invalid adopt_limber_gs = {}", fname, adopt_limber_gs);
    exit(1);
  }
  like.adopt_limber[LIMBER_GS] = adopt_limber_gs;
  debug("{}: {}", fname, errends);
  return;
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Choose the galaxy clustering C_l^gg computation, writing
// like.adopt_limber[LIMBER_GG]: 0 = the non-Limber C_cl_tomo below
// limits.LMAX_NOLIMBER (the default here and in every likelihood), in
// w(theta) (w_gg_tomo) and in the Fourier-space data vectors
// (C_gg_tomo_ells); 1 = Limber at every multipole. Likelihood yaml
// key: adopt_limber_gg. Example: adopt_limber_gg: 1 in combo_3x2pt.yaml of
// lsst_y1 -> the likelihood calls init_adopt_limber_gg(1) and the next
// data vector uses Limber w(theta). No cache key is bumped here: w_gg_tomo
// keys its cache on the flag itself.
//
// Validation: the value must be 0 or 1, else critical() + exit(1).
//
// Parameters:
//   adopt_limber_gg - 0 = non-Limber at low ell, 1 = Limber everywhere
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void init_adopt_limber_gg(const int adopt_limber_gg)
{
  static constexpr std::string_view fname = "init_adopt_limber_gg"sv;
  debug("{}: {}", fname, errbegins);
  if (adopt_limber_gg != 0 && adopt_limber_gg != 1) {
    critical("{}: invalid adopt_limber_gg = {}", fname, adopt_limber_gg);
    exit(1);
  }
  like.adopt_limber[LIMBER_GG] = adopt_limber_gg;
  debug("{}: {}", fname, errends);
  return;
}

// ---------------------------------------------------------------------------
// Switch the galaxy probes to the halo-model (HOD) galaxy power,
// writing cosmo2D.c's include_HOD_GX through set_include_HOD_GX: 0 =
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
// Switch the non-Limber w(theta) galaxy clustering to the
// low-rank density-density method, writing cosmo2D.c's use_lowrank_DD_GG
// and its two knobs through set_lowrank_DD_GG: flag 0 = the FKEM split
// (the default, bit-identical to the code without the feature), 1 = the
// density-density term carries the full one-loop P_g through a per-bin
// SVD factorization of sqrt(P_g) (C_cl_tomo_lowrank), with nrank kept
// ranks and the path's own non-Limber cap lmax. The w_gg_tomo
// non-Limber path and the Fourier-space C_gg_tomo_ells both dispatch on
// the flag; every other probe is untouched. Likelihood yaml keys:
// nonlimber_lowrank_gg,
// nonlimber_lowrank_rank, nonlimber_lowrank_lmax. No nuisance random is
// redrawn here: w_gg_tomo keys its cache on the three values directly,
// so a flip invalidates exactly the one consumer and a round trip
// restores the FKEM data vector bitwise.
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
// writing cosmo2D.c's use_nonlinear_kaiser_GG through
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

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Scale every Cosmolike sampling knob with one accuracy boost (the
// catch-all: a single call shifts them all).
//
// The first call after initial_setup snapshots the incoming values of
// the knobs below in the file-scope baselines (boost_base,
// fpt_boost_base; initial_setup clears them, so every setup captures its
// own). Later calls in the same setup rescale from those baselines, so
// repeated calls do not compound:
//
//   Ntable.N_a                     -> (baseline - 1) * m + 1, m =
//                                     2^ceil(log2(boost)) <= 16 (nested,
//                                     see below); ceil(baseline * boost)
//                                     at boost <= 1; then times the
//                                     lensing-efficiency refinement
//                                     (the rule at set_n_a)
//   Ntable.N_ell[NODES_DENSE]                   -> ceil(baseline * boost)
//   Ntable.N_ell[NODES_COARSE]          -> ceil(baseline * boost)
//   Ntable.dCX_dlnk_nlnk[NODES_DENSE]           -> ceil(baseline * boost)
//   Ntable.dCX_dlnk_nlnk[NODES_COARSE]  -> ceil(baseline * boost)
//   Ntable.N_M[NODES_COARSE]            -> ceil(baseline * boost)
//   Ntable.halo_uks_n[UKS_N_LNC]   -> ceil(baseline * boost) (u_KS, not
//   Ntable.halo_uks_n[UKS_N_LNZ]   -> ceil(baseline * boost)  compiled)
//   Ntable.halo_nfw_n              -> ceil(baseline * boost)
//   Ntable.halo_na_lens            -> ceil(baseline * boost)
//   Ntable.halo_ia_na              -> ceil(baseline * boost)
//   Ntable.sigma_gauss_nr          -> (baseline - 1) * m + 1 (nested,
//   Ntable.sigma_gauss_na             like N_a; interpolation grids of
//   Ntable.sigma_gauss_ninv           the Gaussian variance tables)
//   Ntable.NL_Nchi                 -> nested interval doubling of the
//                                     combined boost * NL_Nchi_boost
//                                     (the rule at set_nl_nchi)
//   Ntable.nz_fine_sampling_factor -> ceil(baseline * boost)
//   Ntable.FPT_internal_accuracy_boost -> baseline * boost (double)
//
// The internal coarse grids scale together with their dense tables,
// so the coarse/dense ratios are boost-invariant, and a knob whose
// baseline is 0 (disabled) stays 0 under any boost.
//
// The dedicated setters (init_ntable_ell_internal,
// init_ntable_dcx_dlnk_nlnk_internal, init_fpt_internal_boost) remain
// for individual overrides: called before the setup's first boost call
// they define the baseline, called after they overwrite the boosted
// value.
//
// Also writes Ntable.FPTboost (int(boost - 1) for boost > 1, else 0;
// enlarges the FAST-PT grids in pt_cfastpt.c),
// Ntable.high_def_integration = integration_accuracy (selects larger
// fixed-order quadrature tables downstream) and Ntable.accuracy_boost =
// boost (above 1 it divides the non-Limber early-exit tolerances by
// 1 + 2 (boost - 1); see init_nonlimber_tolerance).
//
// Per-probe quadrature factors. integration_accuracy picks one
// Gauss-Legendre order (number of nodes per panel) from each probe's
// ladder. The ten integration_accuracy_* factors then multiply that
// order for one probe only, so a convergence study can refine, say,
// galaxy clustering without paying for finer shear integrals. The
// order used is ceil(order * factor), and never fewer than one node.
// Example: an order of 200 nodes with factor 1.5 becomes 300 nodes. The
// factors are copied to Ntable.integration_accuracy_*; the default 1
// leaves every rule unchanged. They do not touch the shared tables
// above (N_a, the halo and FFTLog grids), which follow accuracy_boost.
//
// Cache invalidation:
// bumps Ntable.random so all tables keyed on it rebuild.
//
// Validation: accuracy_boost and every probe factor finite and > 0;
// integration_accuracy in [-126, 126]; else critical() + exit(1).
//
// Parameters:
//   accuracy_boost       - multiplier on the baseline table sizes (ceil)
//   integration_accuracy - quadrature level, written to
//                          Ntable.high_def_integration; the integrals
//                          read its absolute value
//   integration_accuracy_ss - factor for cosmic shear (shear x shear)
//   integration_accuracy_gs - galaxy-galaxy lensing (lens x shear)
//   integration_accuracy_gg - galaxy clustering (lens x lens), the
//                             cross-bin pair rule and the chi step of
//                             the white-noise correction included
//   integration_accuracy_gk - lens galaxies x CMB lensing convergence
//   integration_accuracy_ks - CMB lensing convergence x shear
//   integration_accuracy_kk - CMB lensing convergence auto spectrum
//   integration_accuracy_cg - clusters x lens galaxies
//   integration_accuracy_cc - clusters x clusters
//   integration_accuracy_cs - clusters x shear (cluster lensing)
//   integration_accuracy_n  - the redshift integral of the cluster
//                             number counts
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void init_accuracy_boost(
    const double accuracy_boost,
    const int integration_accuracy,
    const double integration_accuracy_ss,
    const double integration_accuracy_gs,
    const double integration_accuracy_gg,
    const double integration_accuracy_gk,
    const double integration_accuracy_ks,
    const double integration_accuracy_kk,
    const double integration_accuracy_cg,
    const double integration_accuracy_cc,
    const double integration_accuracy_cs,
    const double integration_accuracy_n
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
  if (integration_accuracy < -126 || integration_accuracy > 126) {
    critical("{}: integration_accuracy = {} must be in [-126, 126]",
      fname, integration_accuracy);
    exit(1);
  }

  // Each probe factor paired with its yaml name, so one loop can check
  // all ten and name the bad one in the error message.
  const std::pair<std::string_view, double> probe_factors[] = {
    {"integration_accuracy_ss"sv, integration_accuracy_ss},
    {"integration_accuracy_gs"sv, integration_accuracy_gs},
    {"integration_accuracy_gg"sv, integration_accuracy_gg},
    {"integration_accuracy_gk"sv, integration_accuracy_gk},
    {"integration_accuracy_ks"sv, integration_accuracy_ks},
    {"integration_accuracy_kk"sv, integration_accuracy_kk},
    {"integration_accuracy_cg"sv, integration_accuracy_cg},
    {"integration_accuracy_cc"sv, integration_accuracy_cc},
    {"integration_accuracy_cs"sv, integration_accuracy_cs},
    {"integration_accuracy_n"sv, integration_accuracy_n},
  };
  for (const auto& [name, factor] : probe_factors) {
    if (!std::isfinite(factor) || factor <= 0.0) {
      critical("{}: {} = {} must be finite and positive", fname, name, factor);
      exit(1);
    }
  }

  // N_a: the a grid of the lensing-efficiency tables (g_tomo and its
  // relatives in redshift_spline.c, read by linear interpolation) and of
  // the halo-model tables. Above boost 1 it refines dyadically with
  // nested nodes, N_a - 1 = (baseline - 1)*m, so every coarser grid's
  // nodes are a subset of every finer grid's and a higher boost tightens
  // the same interpolation (the scheme of the P(k) z nodes in the
  // likelihoods). ceil(baseline*boost) re-phased the nodes at every
  // boost: desy1xplanck's 6x2pt chi2 (real data, far from its best fit)
  // jumped between +0.28 and -0.17 from boost 2 to 5 with no trend, for
  // data-vector changes of delta^T C^-1 delta <= 1e-4.
  // Boost <= 1 (the emulator path asks for 0.35) keeps ceil(baseline*boost).
  // set_n_a applies the rule, with the lensing-efficiency refinement on top.
  if (0 == boost_base[0]) boost_base[0] = Ntable.N_a;
  n_a_accuracy_boost = accuracy_boost;
  set_n_a();
  
  if (0 == boost_base[1]) boost_base[1] = Ntable.N_ell[NODES_DENSE];
  Ntable.N_ell[NODES_DENSE] =
      static_cast<int>(ceil(boost_base[1]*accuracy_boost));

  if (0 == boost_base[2]) boost_base[2] = Ntable.dCX_dlnk_nlnk[NODES_DENSE];
  Ntable.dCX_dlnk_nlnk[NODES_DENSE] =
      static_cast<int>(ceil(boost_base[2]*accuracy_boost));

  // NL_Nchi: the baseline shared with init_nonlimber_accuracy_boost (see
  // nl_nchi_base); the combined boost refines by nested interval
  // doubling (the rule at set_nl_nchi)
  if (0 == nl_nchi_base) {
    nl_nchi_base = Ntable.NL_Nchi;
  }
  nl_accuracy_boost = accuracy_boost;
  set_nl_nchi();
  // the same boost in the shared struct, where cosmo2D.c reads it: above 1
  // it divides the non-Limber early-exit tolerances (nonlimber_tolerance_gg
  // and _gs there); the Ntable.random bump at the end rebuilds the
  // real-space caches that hold C_l of the old tolerance
  Ntable.accuracy_boost = accuracy_boost;
  debug("{}: NL_Nchi = {}", fname, Ntable.NL_Nchi);

  if (0 == boost_base[4]) boost_base[4] = Ntable.nz_fine_sampling_factor;
  Ntable.nz_fine_sampling_factor =
      static_cast<int>(ceil(boost_base[4]*accuracy_boost));

  if (0 == boost_base[5]) boost_base[5] = Ntable.N_ell[NODES_COARSE];
  Ntable.N_ell[NODES_COARSE] =
      static_cast<int>(ceil(boost_base[5]*accuracy_boost));

  if (0 == boost_base[6]) boost_base[6] = Ntable.dCX_dlnk_nlnk[NODES_COARSE];
  Ntable.dCX_dlnk_nlnk[NODES_COARSE] =
      static_cast<int>(ceil(boost_base[6]*accuracy_boost));

  if (0 == boost_base[7]) boost_base[7] = Ntable.N_M[NODES_COARSE];
  Ntable.N_M[NODES_COARSE] =
      static_cast<int>(ceil(boost_base[7]*accuracy_boost));

  if (0 == boost_base[8]) boost_base[8] = Ntable.halo_uks_n[UKS_N_LNC];
  Ntable.halo_uks_n[UKS_N_LNC] =
      static_cast<int>(ceil(boost_base[8]*accuracy_boost));

  if (0 == boost_base[9]) boost_base[9] = Ntable.halo_uks_n[UKS_N_LNZ];
  Ntable.halo_uks_n[UKS_N_LNZ] =
      static_cast<int>(ceil(boost_base[9]*accuracy_boost));

  if (0 == boost_base[10]) boost_base[10] = Ntable.halo_nfw_n;
  Ntable.halo_nfw_n = static_cast<int>(ceil(boost_base[10]*accuracy_boost));

  if (0 == boost_base[11]) boost_base[11] = Ntable.halo_na_lens;
  Ntable.halo_na_lens = static_cast<int>(ceil(boost_base[11]*accuracy_boost));

  if (0 == boost_base[12]) boost_base[12] = Ntable.halo_ia_na;
  Ntable.halo_ia_na = static_cast<int>(ceil(boost_base[12]*accuracy_boost));

  // The Gaussian variance tables of cosmo3D.c are interpolation grids
  // with fixed endpoints (the lnR window, [a_min, 1], and each row's
  // ln sigma_G^2 span), so they refine with the N_a nested-doubling
  // scheme: node counts (baseline - 1)*m + 1 keep every coarser grid's
  // nodes a subset of every finer grid's, and a boost comparison sees
  // only added resolution, never re-placed nodes.
  if (0 == boost_base[13]) boost_base[13] = Ntable.sigma_gauss_nr;
  if (0 == boost_base[14]) boost_base[14] = Ntable.sigma_gauss_na;
  if (0 == boost_base[15]) boost_base[15] = Ntable.sigma_gauss_ninv;
  if (accuracy_boost > 1.0) {
    const int m = static_cast<int>(
      fmin(pow(2.0, ceil(log2(accuracy_boost))), 16.0));
    Ntable.sigma_gauss_nr = (boost_base[13] - 1)*m + 1;
    Ntable.sigma_gauss_na = (boost_base[14] - 1)*m + 1;
    Ntable.sigma_gauss_ninv = (boost_base[15] - 1)*m + 1;
  }
  else {
    Ntable.sigma_gauss_nr =
        static_cast<int>(ceil(boost_base[13]*accuracy_boost));
    Ntable.sigma_gauss_na =
        static_cast<int>(ceil(boost_base[14]*accuracy_boost));
    Ntable.sigma_gauss_ninv =
        static_cast<int>(ceil(boost_base[15]*accuracy_boost));
  }

  if (0 == fpt_boost_base) fpt_boost_base = Ntable.FPT_internal_accuracy_boost;
  Ntable.FPT_internal_accuracy_boost = fpt_boost_base*accuracy_boost;

  if (accuracy_boost>1) {
    Ntable.FPTboost = static_cast<int>(accuracy_boost-1.0);
  }
  else {
    Ntable.FPTboost = 0.0;
  }

  Ntable.high_def_integration = int(integration_accuracy);
  Ntable.integration_accuracy_ss = integration_accuracy_ss;
  Ntable.integration_accuracy_gs = integration_accuracy_gs;
  Ntable.integration_accuracy_gg = integration_accuracy_gg;
  Ntable.integration_accuracy_gk = integration_accuracy_gk;
  Ntable.integration_accuracy_ks = integration_accuracy_ks;
  Ntable.integration_accuracy_kk = integration_accuracy_kk;
  Ntable.integration_accuracy_cg = integration_accuracy_cg;
  Ntable.integration_accuracy_cc = integration_accuracy_cc;
  Ntable.integration_accuracy_cs = integration_accuracy_cs;
  Ntable.integration_accuracy_n = integration_accuracy_n;
  Ntable.random = RandomNumber::get_instance().get();
  debug("{}: {}", fname, errends);
  return;
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Contaminate the matter power spectrum with a fixed baryon scenario from
// the library compiled into baryons.c. Parses sim with
// get_baryon_sim_name_and_tag and forwards "name-tag" to init_baryons,
// which fills the bary struct 2D interpolator read by PkRatio_baryons.
//
// Parameters:
//   sim - scenario label, case-insensitive (see get_baryon_sim_name_and_tag)
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void init_baryons_contamination(std::string sim)
{
  static constexpr std::string_view fname = "init_baryons_contamination"sv;
  debug("{}: {}", fname, errbegins);
  auto [name, tag] = get_baryon_sim_name_and_tag(sim);
  debug("{}: Baryon simulation w/ Name = {} & Tag = {} selected",fname,name,tag);
  std::string tmp = name + "-" + std::to_string(tag);
  init_baryons(tmp.c_str());
  // the scenario multiplies P(k): every table built from P(k) keys on
  // cosmology.random
  cosmology.random = RandomNumber::get_instance().get();
  debug("{}: {}", fname, errends);
  return;
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Overload of the above that reads the scenario from an HDF5 library file:
// forwards (name, tag, all_sims_file) to init_baryons_from_hdf5_file.
//
// Parameters:
//   sim           - scenario label, case-insensitive
//   all_sims_file - HDF5 library with the scenario suppression tables
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void init_baryons_contamination(std::string sim, std::string all_sims_file)
{
  static constexpr std::string_view fname = "init_baryons_contamination"sv;
  debug("{}: {}", fname, errbegins);
  auto [name, tag] = get_baryon_sim_name_and_tag(sim);
  debug("{}: Baryon simulation w/ Name = {} & Tag = {} selected", fname, name, tag);
  init_baryons_from_hdf5_file(name.c_str(), tag, all_sims_file.c_str());
  // the scenario multiplies P(k): every table built from P(k) keys on
  // cosmology.random
  cosmology.random = RandomNumber::get_instance().get();
  debug("{}: {}", fname, errends);
  return;
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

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
    if (std::isnan(bias_z_evol_model(i))) [[unlikely]] {
      critical(errnance2, fname, i, errnance); exit(1);
    }
    const double bias = bias_z_evol_model(i);
    // every galaxy-bias consumer keys on nuisance.random_galaxy_bias:
    // redraw it when a model code changes, as init_include_HOD_GX does
    if (like.galaxy_bias_model[i] != static_cast<int>(bias)) {
      nuisance.random_galaxy_bias = RandomNumber::get_instance().get();
    }
    like.galaxy_bias_model[i] = bias;
    debug("{}: {}[{}] = {} selected.", fname, "like.galaxy_bias_model", i, bias);
  }
  debug("{}: {}", fname, errends);
  return;
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Define the Fourier-space band powers of the data vector.
//
// Writes like.Ncl, like.lrange[RANGE_MIN, RANGE_MAX], like.lmax_shear and
// reallocates like.ell with the Ncl log-spaced bin centers
//   ell_i = exp(ln(lmin) + (i + 0.5) dlnl),  dlnl = ln(lmax/lmin)/Ncl.
// No cache key is bumped here, unlike init_binning_fourier_ells below,
// even though the gg-cross stash of cosmo2D.c holds values at the band
// centers and keys on Ntable.random. That stash is filled and consumed
// within one evaluation, so the first evaluation after a binning change
// rebuilds it at the new centers; a mid-run binning switch that must
// reach the keyed caches goes through init_binning_fourier_ells. The
// Fourier data vectors hand like.ell to the *_ells functions of
// cosmo2D.c on every call.
//
// Validation: nells > 0, else critical() + exit(1).
//
// Parameters:
//   nells      - number of band powers (> 0), written to like.Ncl
//   lmin       - lowest multipole (like.lrange[RANGE_MIN])
//   lmax       - highest multipole (like.lrange[RANGE_MAX])
//   lmax_shear - highest shear-shear multipole (like.lmax_shear)
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void init_binning_fourier(
    const int nells,
    const int lmin,
    const int lmax,
    const int lmax_shear
  )
{
  static constexpr std::string_view fname = "init_binning_fourier"sv;
  debug("{}: {}", fname, errbegins);
  if (!(nells > 0)) [[unlikely]] {
    critical(errorns2, fname, "Number of l modes (nells)", nells);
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
  
  const double logdl = (std::log(lmax) - std::log(lmin))/ (double) like.Ncl;
  if (like.ell != NULL) {
    free(like.ell);
  }
  like.ell = (double*) malloc(sizeof(double)*like.Ncl);
  
  for (int i=0; i<like.Ncl; i++) {
    like.ell[i] = std::exp(std::log(like.lrange[RANGE_MIN]) + (i + 0.5)*logdl);
    /*debug(
        "{}: Bin {:d}, {} = {:d}, {} = {:d} and {} = {:d}",
        "init_binning_fourier",
        i,
        "lmin",
        lmin,
        "ell",
        like.ell[i],
        "lmax",
        lmax
      );*/
  }
  debug("{}: {}", fname, errends);
  return;
}

// ---------------------------------------------------------------------------
// Define the Fourier-space band powers from an explicit list of centers.
//
// The sibling of init_binning_fourier for band powers that are not
// log-spaced: writes like.Ncl = the list's length, like.lrange as the
// integer envelope of the first and last center, like.lmax_shear, and
// reallocates like.ell with the given centers verbatim. A survey that
// bins linearly with (2l+1)-weighted centers (for example Delta l = 10
// bands with centers 19.9, 29.8, ...)
// hands them in here, so a covariance built per band elsewhere applies
// band by band with no remapping. Everything downstream (the templated
// Fourier data vectors, the *_ells functions of cosmo2D.c) reads
// like.ell and cannot tell the two inits apart.
//
// Validation: at least one center, every center positive and strictly
// increasing, else critical() + exit(1).
//
// Cache invalidation:
// bumps Ntable.random when the centers changed.
//
// Parameters:
//   ells       - the band-power centers, in increasing order (need not
//                be integers)
//   lmax_shear - highest shear-shear multipole (like.lmax_shear)
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void init_binning_fourier_ells(arma::Col<double> ells, const int lmax_shear)
{
  static constexpr std::string_view fname = "init_binning_fourier_ells"sv;
  debug("{}: {}", fname, errbegins);
  const int nells = (int) ells.n_elem;
  if (!(nells > 0)) [[unlikely]] {
    critical(errorns2, fname, "Number of l modes (nells)", nells);
    exit(1);
  }
  for (int i=0; i<nells; i++) {
    if (!(ells(i) > 0.0) || (i > 0 && !(ells(i) > ells(i - 1)))) [[unlikely]] {
      critical("{}: band centers must be positive and strictly increasing",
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
  if (NULL == like.ell ||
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
  if (1 == cache_update) {
    Ntable.random = RandomNumber::get_instance().get();
  }

  like.Ncl = nells;
  // lrange holds ints; the envelope of the (possibly fractional) centers
  like.lrange[RANGE_MIN] = (int) std::floor(ells(0));
  like.lrange[RANGE_MAX] = (int) std::ceil(ells(nells - 1));
  like.lmax_shear = lmax_shear;

  if (like.ell != NULL) {
    free(like.ell);
  }
  like.ell = (double*) malloc(sizeof(double)*like.Ncl);
  for (int i=0; i<like.Ncl; i++) {
    like.ell[i] = ells(i);
  }
  debug("{}: {}", fname, errends);
  return;
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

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
// Validation: Ntheta > 0, else critical() + exit(1).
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
    const int Ntheta,
    const double theta_min_arcmin,
    const double theta_max_arcmin
  )
{
  static constexpr std::string_view fname = "init_binning_real_space"sv;
  debug("{}: {}", fname, errbegins);
  if (!(Ntheta > 0)) [[unlikely]] {
    critical(errorns2, fname, "Ntheta", Ntheta);
    exit(1);
  }
  debug(debugsel, fname, "Ntheta", Ntheta);
  debug(debugsel, fname, "theta_min_arcmin", theta_min_arcmin);
  debug(debugsel, fname, "theta_max_arcmin", theta_max_arcmin);
  const double vtmin = theta_min_arcmin * 2.90888208665721580e-4; // arcmin to rad conv
  const double vtmax = theta_max_arcmin * 2.90888208665721580e-4; // arcmin to rad conv
  // The bin-averaged Legendre kernels (set_bin_average in basics.c, the
  // kernels of cosmo2D.c, cosmo2D_scuts.c and cosmo2D_cluster.c) and the
  // real-space blocks summed with them are cached on Ntable.random, not
  // on the binning itself. Without a new key, a new range with the same
  // Ntheta returned the old range's values, and a new Ntheta read blocks
  // allocated with the old one.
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
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Configure the w_xk real-space cross correlation with CMB lensing through
// the IPCMB singleton (a front end to the C global struct cmb).
//
// Writes cmb.fwhm (input beam fwhm in arcmin, stored in rad),
// cmb.lk_wxk[RANGE_MIN] and cmb.lk_wxk[RANGE_MAX], and the tabulated
// HealPix window (cmb.healpixwin = column 1 of healpixwin_filename).
//
// Cache invalidation:
// bumps cmb.random so tables keyed on it rebuild.
//
// Parameters:
//   lmin                - lowest multipole of the w_xk sum (cmb.lk_wxk[RANGE_MIN])
//   lmax                - highest multipole of the w_xk sum (cmb.lk_wxk[RANGE_MAX])
//   fwhm                - CMB beam fwhm (arcmin; stored in rad)
//   healpixwin_filename - table whose column 1 is the HealPix window
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void init_cmb_cross_correlation (
    const int lmin,
    const int lmax,
    const double fwhm, // fwhm = beam size in arcmin
    std::string healpixwin_filename
  )
{
  static constexpr std::string_view fname = "init_cmb_cross_correlation"sv;
  debug("{}: {}", fname, errbegins);
  IPCMB& cmb = IPCMB::get_instance();
  // fwhm = beam size in arcmin - cmb.fwhm = beam size in rad
  cmb.set_wxk_beam_size(fwhm*2.90888208665721580e-4);
  cmb.set_wxk_lminmax(lmin, lmax);
  cmb.set_wxk_healpix_window(healpixwin_filename);
  cmb.update_cache(RandomNumber::get_instance().get());
  debug("{}: {}", fname, errends);
  return;
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Configure the CMB lensing auto-spectrum (kk) bandpower compression
// through the IPCMB singleton.
//
// Writes cmb.nbp_kk and cmb.lbp_kk[RANGE_MIN, RANGE_MAX], the nbins x
// (lmax - lmin + 1) binning matrix, the per-band theory offsets (zeros
// when theory_offset is an empty string) and the Hartlap alpha that
// IP::set_inv_cov applies to the kkkk covariance block.
//
// The Hartlap alpha debiases an inverse covariance estimated from a
// finite set of simulated realizations: the unbiased estimate is
// alpha * (sample cov)^-1 with
//
//   alpha = (N_sim - N_data - 2) / (N_sim - 1) < 1
//
// (Hartlap et al. 2007). The caller computes alpha; IP::set_inv_cov
// applies it by dividing the kkkk covariance block by alpha before the
// joint inversion, which scales that block of the inverse by exactly
// alpha when kk has no cross-covariance with the other probes.
//
// Cache invalidation:
// bumps cmb.random so tables keyed on it rebuild.
//
// Parameters:
//   nbins          - number of kk band powers (> 0)
//   lmin           - lowest multipole entering the bands (> 0)
//   lmax           - highest multipole entering the bands (> 0)
//   binning_matrix - file with the nbins x (lmax - lmin + 1) matrix
//   theory_offset  - file with per-band offsets ("" = zeros)
//   alpha          - Hartlap alpha for the kkkk covariance block
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void init_cmb_auto_bandpower (
    const int nbins,
    const int lmin,
    const int lmax,
    std::string binning_matrix,
    std::string theory_offset,
    const double alpha
  )
{
  static constexpr std::string_view fname = "init_cmb_auto_bandpower"sv;
  debug("{}: Begins", fname);
  IPCMB& cmb = IPCMB::get_instance();
  cmb.set_kk_binning_bandpower(nbins, lmin, lmax);
  cmb.set_kk_binning_mat(binning_matrix);
  cmb.set_kk_theory_offset(theory_offset);
  cmb.set_alpha_Hartlap_cov_kkkk(alpha);
  cmb.update_cache(RandomNumber::get_instance().get());
  debug("{}: Ends", fname);
  return;
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Select the matter power spectrum consumed downstream:
// pdeltaparams.runmode = "linear" or "Halofit" (string parsed in cosmo3D.c).
//
// Cache invalidation:
// a changed run mode resets Pdelta's latch (reset_pdelta_dispatch) and
// bumps cosmology.random; the same mode again changes nothing.
//
// Parameters:
//   is_linear - true = "linear", false = "Halofit"
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void init_cosmo_runmode(const bool is_linear)
{
  static constexpr std::string_view fname = "init_cosmo_runmode"sv;
  debug("{}: {}", fname, errbegins);
  std::string mode = is_linear ? "linear" : "Halofit";
  const size_t size = mode.size();
  // a new run mode must reach Pdelta's latch and every table built from
  // the previous P(k)
  if (strcmp(pdeltaparams.runmode, mode.c_str()) != 0) {
    reset_pdelta_dispatch();
    cosmology.random = RandomNumber::get_instance().get();
  }
  memcpy(pdeltaparams.runmode, mode.c_str(), size + 1);
  debug(debugsel, fname, "runmode", mode);
  debug("{}: {}", fname, errends);
  return;
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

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
void init_IA_fastpt(const int IA_MODEL, const int IA_REDSHIFT_EVOL, const int IA_code)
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
// Backward-compatible alias: init_IA_fastpt with IA_code = 0 (CFASTPT).
//
// Parameters:
//   IA_MODEL         - 0 = IA_MODEL_NLA, 1 = IA_MODEL_TATT
//   IA_REDSHIFT_EVOL - redshift-dependence mode (see init_IA_fastpt)
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void init_IA(const int IA_MODEL, const int IA_REDSHIFT_EVOL)
{
	init_IA_fastpt(IA_MODEL, IA_REDSHIFT_EVOL, 0);
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Turn on the probes that enter the data vector.
//
// Writes the flags like.probe[PROBE_SS], like.probe[PROBE_GS], like.probe[PROBE_GG], like.probe[PROBE_GK],
// like.probe[PROBE_KS], like.probe[PROBE_KK] from a named combination (probe_map keys: "xi",
// "gammat", "wtheta", "2x2pt", "3x2pt", "5x2pt", "6x2pt" and the partial
// ss/sg/gg/gk/sk/kk combinations below; input trimmed and lowercased for
// the lookup). IP::set_mask reads these flags to zero the mask entries of
// disabled probes. No cache key is bumped.
//
// Validation: unknown names are critical() + exit(1).
//
// Parameters:
//   possible_probes - probe-combination name (probe_map key, case-insensitive)
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void init_probes(std::string possible_probes)
{
  static constexpr std::string_view fname = "init_probes"sv;
  debug("{}: {}", fname, errbegins);
  
  static const std::unordered_map<std::string, arma::Col<int>::fixed<6>> 
    probe_map = {
        { "xi",     arma::Col<int>::fixed<6>{{1,0,0,0,0,0}} },
        { "gammat", arma::Col<int>::fixed<6>{{0,1,0,0,0,0}} },
        { "wtheta", arma::Col<int>::fixed<6>{{0,0,1,0,0,0}} },
        { "2x2pt",  arma::Col<int>::fixed<6>{{0,1,1,0,0,0}} },
        { "3x2pt",  arma::Col<int>::fixed<6>{{1,1,1,0,0,0}} },
        { "5x2pt",  arma::Col<int>::fixed<6>{{1,1,1,1,1,0}} },
        { "6x2pt",  arma::Col<int>::fixed<6>{{1,1,1,1,1,1}} },
        { "3x2pt_ks_gk_kk", arma::Col<int>::fixed<6>{{0,0,0,1,1,1}} },
        { "3x2pt_ss_sk_sk", arma::Col<int>::fixed<6>{{1,0,0,0,1,1}} },
        { "xi_ggl", arma::Col<int>::fixed<6>{{1,1,0,0,0,0}} },
        { "xi_gg", arma::Col<int>::fixed<6>{{1,0,1,0,0,0}} },
        { "2x2pt_ss_sg", arma::Col<int>::fixed<6>{{1,1,0,0,0,0}} },
        { "2x2pt_ss_gg", arma::Col<int>::fixed<6>{{1,0,1,0,0,0}} },
        { "2x2pt_ss_sk", arma::Col<int>::fixed<6>{{1,0,0,0,1,0}} },
        { "2x2pt_ss_gk", arma::Col<int>::fixed<6>{{1,0,0,1,0,0}} },
        { "2x2pt_ss_kk", arma::Col<int>::fixed<6>{{1,0,0,0,0,1}} },
    };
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
       {"2x2pt_ss_sk", "ss + sk (2x2pt)"},
       {"2x2pt_ss_gk", "ss + gk (2x2pt)"},
       {"2x2pt_ss_kk", "ss + kk (2x2pt)"},
       {"5x2pt",  "5x2pt"},
       {"3x2pt_ks_gk_kk", "3x2pt (gk + sk + kk)"},
       {"3x2pt_ss_sk_sk", "3x2pt (ss + sk + kk)"},
       {"6x2pt",  "6x2pt"},
    };

  boost::trim_if(possible_probes, boost::is_any_of("\t "));
  const std::string probe_key =
      boost::algorithm::to_lower_copy(possible_probes);
  auto it = probe_map.find(probe_key);
  if (it == probe_map.end()) {
    critical(errorns2, fname, "possible_probes", possible_probes);
    std::exit(1);
  }
  const auto& flags = it->second;

  like.probe[PROBE_SS] = flags(0);
  like.probe[PROBE_GS] = flags(1);
  like.probe[PROBE_GG] = flags(2);
  like.probe[PROBE_GK] = flags(3);
  like.probe[PROBE_KS] = flags(4);
  like.probe[PROBE_KK] = flags(5);
  debug(debugsel, fname, "possible_probes", names.at(probe_key));
  debug("{}: Ends", "init_probes");
  return;
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Read an n(z) file: column 0 = redshift grid, columns 1..Ntomo = per-bin
// histograms (read_table format, "#" comment lines allowed).
//
// Validation: non-empty filename, 0 < Ntomo <= MAX_SIZE_ARRAYS and a
// monotonically increasing z column, else critical() + exit(1).
//
// Parameters:
//   multihisto_file - path of the n(z) file
//   Ntomo           - number of tomographic bins (columns after z)
//
// Returns:
//   the parsed (nz x (Ntomo+1)) table
// ---------------------------------------------------------------------------
arma::Mat<double> read_nz_sample(std::string multihisto_file, const int Ntomo)
{
  static constexpr std::string_view fname = "read_nz_sample"sv;
  debug("{}: {}", fname, errbegins);
  if (!(multihisto_file.size() > 0)) [[unlikely]] {
    critical("{}: empty {} string not supported", fname, "multihisto_file");
    exit(1);
  }
  if (!(Ntomo > 0) || Ntomo > MAX_SIZE_ARRAYS) [[unlikely]] {
    critical(errorns, fname, "Ntomo", Ntomo, MAX_SIZE_ARRAYS);
    exit(1);
  }  
  debug(debugsel, fname, "redshift file:", multihisto_file);
  debug(debugsel, fname, "Ntomo", Ntomo);
  // READ THE N(Z) FILE BEGINS ------------
  arma::Mat<double> input_table = read_table(multihisto_file);
  if (!input_table.col(0).eval().is_sorted("ascend")) {
    critical("bad n(z) file (z vector not monotonic)");
    exit(1);
  }
  debug("{}: {}", fname, errends);
  return input_table;
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Lens n(z) from file: set_lens_sample_size(Ntomo), then set_lens_sample on
// the table returned by read_nz_sample.
//
// Parameters:
//   multihisto_file - path of the lens n(z) file
//   Ntomo           - number of lens tomographic bins
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void init_lens_sample(std::string multihisto_file, const int Ntomo)
{
  static constexpr std::string_view fname = "init_lens_sample v2.0"sv;
  debug("{}: {}", fname, errbegins);
  set_lens_sample_size(Ntomo);
  set_lens_sample(read_nz_sample(multihisto_file, Ntomo));
  debug("{}: Ends", "init_lens_sample v2.0");
  return;
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Source n(z) from file: set_source_sample_size(Ntomo), then
// set_source_sample on the table returned by read_nz_sample.
//
// Parameters:
//   multihisto_file - path of the source n(z) file
//   Ntomo           - number of source tomographic bins
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void init_source_sample(std::string multihisto_file, const int Ntomo)
{
  static constexpr std::string_view fname = "init_source_sample"sv;
  debug("{}: {}", fname, errbegins);
  set_source_sample_size(Ntomo);
  set_source_sample(read_nz_sample(multihisto_file, Ntomo));
  debug("{}: Ends", "init_source_sample");
  return;
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Count the tomographic power spectra entering the data vector and warm the
// GGL pair maps.
//
// Writes tomo.shear_Npowerspectra = nbin (nbin + 1) / 2 (auto + cross),
// tomo.ggl_Npowerspectra = number of lens-source pairs with
// test_zoverlap(l, s) = 1 (all pairs minus the init_ggl_exclude list) and
// tomo.clustering_Npowerspectra = clustering_nbin (auto only).
//
// Cache invalidation:
// bumps tomo.random_ggl and Ntable.random, then (when any pair survives)
// touches ZL(0)/ZS(0)/N_ggl so the static pair maps of redshift_spline.c
// rebuild here, single-threaded - never inside an OpenMP region (see the
// inline comments).
//
// Validation: redshift.shear_nbin and redshift.clustering_nbin must already
// be set, else critical() + exit(1).
//
// Parameters:
//   (none)
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void init_ntomo_powerspectra()
{
  static constexpr std::string_view fname = "init_ntomo_powerspectra"sv;
  debug("{}: {}", fname, errbegins);
  if (0 == redshift.shear_nbin) [[unlikely]] {
    critical(errornset, fname, "redshift.shear_nbin"); exit(1);
  }
  if (0 == redshift.clustering_nbin) [[unlikely]] {
    critical(errornset, fname, "redshift.clustering_nbin"); exit(1);
  }
  tomo.shear_Npowerspectra = redshift.shear_nbin * (redshift.shear_nbin + 1) / 2;
  // The bins (and possibly ggl_exclude) of this model can differ from the
  // previous model built in the same process (the unit tests build a 3x2pt
  // model, then a cosmic-shear model with another ggl_exclude list): a new
  // key makes the static pair maps of redshift_spline.c rebuild.
  tomo.random_ggl = RandomNumber::get_instance().get();
  // the safety net of the bin-count keys: every table sized by a bin or
  // pair count also keys on Ntable.random
  Ntable.random = RandomNumber::get_instance().get();
  int n = 0;
  for (int i=0; i<redshift.clustering_nbin; i++) {
    for (int j=0; j<redshift.shear_nbin; j++) {
      n += test_zoverlap(i, j);
      if(test_zoverlap(i,j) == 0) {
        spdlog::info("{}: GGL pair L{:d}-S{:d} is excluded", fname, i, j);
      }
    }
  }
  tomo.ggl_Npowerspectra = n;
  tomo.clustering_Npowerspectra = redshift.clustering_nbin;
  if (n > 0) { // rebuild the pair maps here, single-threaded, so no call
               // inside an OpenMP region ever writes them
    (void) ZL(0);
    (void) ZS(0);
    (void) N_ggl(ZL(0), ZS(0));
  }
  // the shear and clustering pair maps follow the bin counts: rebuild
  // them here too
  (void) Z1(0);
  (void) Z2(0);
  (void) N_shear(0, 0);
  (void) ZCL1(0);
  (void) ZCL2(0);
  (void) N_CL(0, 0);

  debug("{}: tomo.shear_Npowerspectra = {}", fname, tomo.shear_Npowerspectra);
  debug("{}: tomo.ggl_Npowerspectra = {}", fname, tomo.ggl_Npowerspectra);
  debug("{}: tomo.clustering_Npowerspectra = {}", fname, tomo.clustering_Npowerspectra);
  debug("{}: {}", fname, errends);
  return;
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Read both n(z) files and return them to python as a (lens, source) tuple
// of numpy arrays. No C global is written; the init_ companion below
// installs the tables instead.
//
// Parameters:
//   lens_multihisto_file   - path of the lens n(z) file
//   lens_ntomo             - number of lens bins
//   source_multihisto_file - path of the source n(z) file
//   source_ntomo           - number of source bins
//
// Returns:
//   py::tuple(lens table, source table) as numpy arrays
// ---------------------------------------------------------------------------
py::tuple read_redshift_distributions_from_files(
  std::string lens_multihisto_file, const int lens_ntomo,
  std::string source_multihisto_file, const int source_ntomo)
{
  matrix ilt = read_nz_sample(lens_multihisto_file,lens_ntomo);
  matrix ist = read_nz_sample(source_multihisto_file,source_ntomo);
  return py::make_tuple(carma::mat_to_arr(ilt), carma::mat_to_arr(ist));
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// One-call n(z) setup: init_lens_sample, init_source_sample, then
// init_ntomo_powerspectra (pair counts + pair-map warm-up).
//
// Parameters:
//   lens_multihisto_file   - path of the lens n(z) file
//   lens_ntomo             - number of lens bins
//   source_multihisto_file - path of the source n(z) file
//   source_ntomo           - number of source bins
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void init_redshift_distributions_from_files(
  std::string lens_multihisto_file, const int lens_ntomo,
  std::string source_multihisto_file, const int source_ntomo)
{
  init_lens_sample(lens_multihisto_file, lens_ntomo);
  init_source_sample(source_multihisto_file, source_ntomo);
  init_ntomo_powerspectra();
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Set the survey identity: survey.name (trimmed, lowercased), survey.area
// (deg^2) and survey.sigma_e. No cache key is bumped.
//
// Validation: name non-empty and shorter than CHAR_MAX_SIZE, else
// critical() + exit(1).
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
    std::string surveyname,
    double area,
    double sigma_e)
{
  static constexpr std::string_view fname = "init_survey"sv;
  debug("{}: {}", fname, errbegins);
  boost::trim_if(surveyname, boost::is_any_of("\t "));
  surveyname = boost::algorithm::to_lower_copy(surveyname);
  if (surveyname.size() > CHAR_MAX_SIZE - 1) {
    critical("{}: survey name too large for Cosmolike (C char overflow)", fname);
    exit(1);
  }
  if (!(surveyname.size()>0)) {
    critical(erroric0, fname, "surveyname.size()"); exit(1);
  }
  memcpy(survey.name, surveyname.c_str(), surveyname.size() + 1);
  survey.area = area;
  survey.sigma_e = sigma_e;
  debug("{}: {}", fname, errends);
  return;
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Install the lens-source pairs excluded from galaxy-galaxy lensing.
//
// Writes tomo.ggl_exclude as a flat [lens0, src0, lens1, src1, ...] array
// and tomo.N_ggl_exclude = input size / 2; test_zoverlap(l, s) returns 0
// for listed pairs. When both samples are loaded, init_ntomo_powerspectra
// recounts tomo.ggl_Npowerspectra (and warms the pair maps) at the end;
// before that, the n(z) setup's own init_ntomo_powerspectra call does.
//
// Cache invalidation:
// bumps tomo.random_ggl so the static pair maps
// (test_zoverlap/ZL/ZS/N_ggl in redshift_spline.c) rebuild on next use.
//
// Validation: an odd input length (pairs required), NaN entries and
// allocation failure are critical() + exit(1).
//
// Parameters:
//   ggl_exclude - flat (lens0, src0, lens1, src1, ...) pair list
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void init_ggl_exclude(arma::Col<int> ggl_exclude)
{
  static constexpr std::string_view fname = "init_ggl_exclude"sv;
  debug("{}: {}", fname, errbegins);
  const int nsize = static_cast<int>(ggl_exclude.n_elem);
  if (tomo.ggl_exclude != NULL) {
    free(tomo.ggl_exclude);
  }
  tomo.ggl_exclude = (int*) malloc(sizeof(int)*nsize);
  if (NULL == tomo.ggl_exclude) {
    critical("array allocation failed"); exit(1);
  }
  if (0 != nsize % 2) [[unlikely]] {
    critical("{}: ggl_exclude length = {} is odd (lens, source pairs "
             "required)", fname, nsize);
    exit(1);
  }
  tomo.N_ggl_exclude = int(nsize/2);
  tomo.random_ggl = RandomNumber::get_instance().get(); // pair maps rebuild
  debug("{}: {} ggl pairs excluded", fname, tomo.N_ggl_exclude);
  for(int i=0; i<nsize; i++) {
    if (std::isnan(ggl_exclude(i))) {
      critical(errnance2, fname, i, errnance); exit(1);
    }
    tomo.ggl_exclude[i] = ggl_exclude(i);
  }
  // a new list changes the ggl layout now, so recount it here instead of
  // leaving the old count until the next init_ntomo_powerspectra; before
  // both samples are loaded, the n(z) setup's own recount runs instead
  if (redshift.shear_nbin > 0 &&
      redshift.clustering_nbin > 0) {
    init_ntomo_powerspectra();
  }
  debug("{}: {}", fname, errends);
}

// ---------------------------------------------------------------------------
// Install the gg cross-pair list of a thin-bin survey. pairs_flat =
// [i0, j0, i1, j1, ...], the init_ggl_exclude flattening: each (i, j)
// becomes one spectrum of the gg-cross block the extended data vector
// appends after the auto gg block, in this order. An empty list
// restores the auto-only behavior. Pair validation (0 <= i < j <
// clustering_nbin, the pair cap) lives in set_gg_cross_pairs
// (cosmo2D.c), which this wrapper feeds.
//
// Cache invalidation:
// bumps Ntable.random, so every consumer of the layout rebuilds.
//
// Parameters:
//   pairs_flat - flat (i0, j0, i1, j1, ...) pair list
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void init_gg_cross_pairs(arma::Col<int> pairs_flat)
{
  static constexpr std::string_view fname = "init_gg_cross_pairs"sv;
  debug("{}: {}", fname, errbegins);
  if (0 != pairs_flat.n_elem % 2) {
    critical("{}: odd flattened pair list ({} entries)", fname,
             pairs_flat.n_elem);
    exit(1);
  }
  const int npairs = static_cast<int>(pairs_flat.n_elem) / 2;
  arma::Col<int> bi(npairs);
  arma::Col<int> bj(npairs);
  for (int n=0; n<npairs; n++) {
    bi(n) = pairs_flat(2*n);
    bj(n) = pairs_flat(2*n + 1);
  }
  set_gg_cross_pairs(bi.memptr(), bj.memptr(), npairs);
  Ntable.random = RandomNumber::get_instance().get(); // update cache
  debug("{}: npairs = {}; {}", fname, npairs, errends);
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// SET FUNCTIONS
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Update the background parameters Cosmolike keeps (Cobaya supplies P(k,z),
// distances and growth through the other set_ functions).
//
// When any input changed (fdiff): writes cosmology.Omega_m,
// Omega_v = 1 - Omega_m, Omega_b, Omega_nu = omega_nu_h2/h^2
// (part of Omega_m; halo statistics use Omega_m - Omega_nu),
// h0 = hubble/100 (input H0 in km/s/Mpc) and MGSigma = MGmu = 0, and
// bumps cosmology.random so every table keyed on the cosmology
// rebuilds. Unchanged inputs leave the cache key alone.
//
// Validation: hubble > 0, omega_nu_h2 >= 0 and Omega_nu < Omega_m,
// else critical() + exit(1).
//
// Parameters:
//   omega_matter - Omega_m today, massive neutrinos included
//   omega_baryon - Omega_b today (0 = not provided)
//   hubble       - H0 (km/s/Mpc)
//   omega_nu_h2  - omega_nu h^2 = Omega_nu h^2 of the massive neutrinos
//                  today (CAMB's omnuh2; 0 = none; the default of the
//                  declaration in generic_interface.hpp)
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void set_cosmological_parameters(
    const double omega_matter,
    const double omega_baryon,
    const double hubble,
    const double omega_nu_h2
  )
{
  static constexpr std::string_view fname = "set_cosmological_parameters"sv;
  debug("{}: {}", fname, errbegins);
  // the negated comparisons also reject NaN
  if (!(hubble > 0.0)) [[unlikely]] {
    critical("{}: H0 = {} km/s/Mpc must be > 0", fname, hubble);
    exit(1);
  }
  if (!(omega_nu_h2 >= 0.0)) [[unlikely]] {
    critical("{}: omega_nu h^2 = {} must be >= 0", fname, omega_nu_h2);
    exit(1);
  }
  // Omega_nu from the physical density omega_nu h^2 and h = H0/100
  const double h = hubble/100.0;
  const double omega_nu = omega_nu_h2/(h*h);
  if (!(omega_nu < omega_matter)) [[unlikely]] {
    critical("{}: Omega_nu = omega_nu h^2/h^2 = {} must be < Omega_m = {} "
             "(Omega_m includes the massive neutrinos)",
             fname, omega_nu, omega_matter);
    exit(1);
  }
  // Cosmolike should not need parameters from inflation or dark energy.
  // Cobaya provides P(k,z), H(z), D(z), Chi(z)...
  // It may require H0 to set scales and \Omega_M to set the halo model
  int cache_update = 0;
  if (fdiff(cosmology.Omega_m, omega_matter) ||
      fdiff(cosmology.Omega_b, omega_baryon) ||
      fdiff(cosmology.Omega_nu, omega_nu) ||
      fdiff(cosmology.h0, hubble/100.0)) { // assuming H0 in km/s/Mpc
    cache_update = 1;
  }
  if (1 == cache_update || 1 == force_cache_update_test) {
    cosmology.Omega_m = omega_matter;
    cosmology.Omega_v = 1.0-omega_matter;
    cosmology.Omega_b = omega_baryon;
    cosmology.Omega_nu = omega_nu;
    cosmology.h0 = hubble/100.0;
    cosmology.MGSigma = 0.0;
    cosmology.MGmu = 0.0;
    cosmology.random = cosmolike_interface::RandomNumber::get_instance().get();
  }
  debug("{}: {}", fname, errends);
  return;
}

// ---------------------------------------------------------------------------
// Install the python FAST-PT intrinsic-alignment tables (nuisance.IA_code
// = 1 path), replacing FPTIA.tab wholesale.
//
// Units: input k in h/Mpc, spectra in (Mpc/h)^3; stored as k * coverH0 and
// P / coverH0^3 (row 10 is the k row, every other row a spectrum).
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
//   PS     - flattened 12 x N table, row-major (row 10 = k grid)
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
  // Row count of the IA table the python fastpt theory block sends:
  // 10 spectra (tt_E, tt_B, ta_dE1, ta_dE2, ta_0E0E, ta_0B0B, mixA,
  // mixBtype2, mixDEE, mixDBB) plus the k row (index 10, rescaled as
  // a wavenumber by the i != 10 branches below) plus P_lin.
  constexpr int NIAPS = 12;
  const double coverH0 = cosmology.coverH0;
  const double coverH0cube = coverH0*coverH0*coverH0;

  // Both loops below index PS[i*N+j] up to NIAPS*N, and arma's
  // operator[] does not bounds-check in release builds: a sender
  // whose row count disagrees with NIAPS would be read out of
  // bounds silently (see the NBIAS comment in set_bias_PS for the
  // abort that mismatch caused). Refuse mismatched input instead.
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
        if (i != 10) {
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
          critical("{}: {}", fname, errnanit); exit(1);
        }
        if (i != 10) {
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
// P / coverH0^3 (row 6 is the k row) and sigma4 / coverH0^3.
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
//   PS     - flattened 8 x N table, row-major (row 6 = k grid)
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
  // Row count of the bias table the python fastpt theory block sends:
  // (d1d2, d2d2, d1s2, d2s2, s2s2, d1p3, k, P_lin) - 8 rows, with the
  // k row at index 6 (the i != 6 branches below rescale it as a
  // wavenumber). NBIAS must match that layout exactly. A larger value
  // (such as NIAPS = 12 of set_IA_PS) would make the two scan loops
  // read PS[i*N+j] past the end of the input vector (arma operator[]
  // does not bounds-check in release builds): whenever the heap bytes
  // there happen to encode a NaN, the isnan tripwire below kills the
  // process - a nondeterministic, machine-load-dependent abort - and
  // the garbage rows defeat the cache comparison below, so the table
  // is freed and rebuilt every evaluation. The galaxy-shear path reads
  // rows 0, 2 and 5 (GS_BIAS_SRC in cosmo2D.c); the galaxy-clustering
  // paths read all six spectrum rows.
  constexpr int NBIAS = 8;
  const double coverH0  = cosmology.coverH0;
  const double coverH0cube = coverH0*coverH0*coverH0;

  // same refusal as set_IA_PS: a row-count mismatch must fail loudly
  // here, not as an out-of-bounds read inside the loops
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
        if (i != 6) {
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
          critical("{}: {}", fname, errnanit); exit(1);
        }
        if (i != 6) {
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

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Install the comoving-distance table chi(z) from Cobaya.
//
// When the size or any entry changed (fdiff scan): writes cosmology.chi
// (row 0 = z, row 1 = chi) and cosmology.chi_nz, precomputes the
// direct-index segment metadata
// (detect_uniform_segments), NaN-scans during the parallel fill, rebuilds
// a_chi's bucket index (set_chi_bucket_index), and bumps
// cosmology.random. Unchanged input leaves the cache key alone.
//
// Validation: equal input sizes and at least 5 points, else critical() +
// exit(1); NaN entries abort inside the fill.
//
// Parameters:
//   io_z   - redshift grid (>= 5 points)
//   io_chi - comoving distance at io_z in Mpc/h (same length); chi(a)
//            returns it in c/H0 units (cosmo3D.c)
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void set_distances(vector io_z, vector io_chi)
{
  static constexpr std::string_view fname = "set_distances"sv;
  debug("{}: Begins", "set_distances");
  bool debug_fail = false;
  if (io_z.n_elem != io_chi.n_elem) [[unlikely]] {
    debug_fail = true;
  }
  else {
    if (io_z.n_elem == 0) [[unlikely]] {
      debug_fail = true;
    }
  }
  if (debug_fail) [[unlikely]] {
    critical("{}: {} = {:d} and G.size = {:d}", fname, erriiwz, io_z.n_elem, io_chi.n_elem);
    exit(1);
  }
  if(io_z.n_elem < 5) [[unlikely]] {
    critical("{}: {} = {:d} and chi.size = {:d}", fname, erriiwz, io_z.n_elem, io_chi.n_elem);
    exit(1);
  }

  int cache_update = 0;
  if (cosmology.chi_nz != static_cast<int>(io_z.n_elem) || NULL == cosmology.chi) {
    cache_update = 1;
  }
  else {
    for (int i=0; i<cosmology.chi_nz; i++) {
      if (fdiff(cosmology.chi[0][i], io_z(i)) ||
          fdiff(cosmology.chi[1][i], io_chi(i))) {
        cache_update = 1; 
        break; 
      }    
    }
  }
  if (1 == cache_update || 1 == force_cache_update_test) {
    cosmology.chi_nz = static_cast<int>(io_z.n_elem);
    if (cosmology.chi != NULL) {
      free(cosmology.chi);
    }
    cosmology.chi = (double**) malloc2d(2, cosmology.chi_nz);

    cosmology.chi_z_nseg = detect_uniform_segments(
        io_z.memptr(), cosmology.chi_nz, 1e-9, MAX_GRID_SEGMENTS,
        cosmology.chi_z_seg_start, cosmology.chi_z_seg_len,
        cosmology.chi_z_seg_xmin,  cosmology.chi_z_seg_inv_dx,
        "chi z");

    #pragma omp parallel for schedule(static)
    for (int i=0; i<cosmology.chi_nz; i++) {
      if (std::isnan(io_z(i)) || std::isnan(io_chi(i))) [[unlikely]] {
        critical("{}: {}", fname, errnanit);
        exit(1);
      }
      cosmology.chi[0][i] = io_z(i);
      cosmology.chi[1][i] = io_chi(i);
    }
    set_chi_bucket_index(); // a_chi's bracket lookup (cosmo3D.c)
    cosmology.random = RandomNumber::get_instance().get();
  }
  debug("{}: Ends", "set_distances");
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Install the growth table G(z) from Cobaya (D = G * a).
//
// When the size or any entry changed (fdiff scan): writes cosmology.G
// (row 0 = z, row 1 = G, row 2 = the growth rate f at each node, from a
// five-point stencil of G; see the fill below) and cosmology.G_nz,
// precomputes the direct-index segment metadata (consumed by
// f_growth/growfac and friends), NaN-scans during the parallel fill, and
// bumps cosmology.random. Unchanged input leaves the cache key alone.
//
// Validation: equal input sizes and at least five nodes (the stencil's
// width), else critical() + exit(1); NaN entries abort inside the fill.
//
// Parameters:
//   io_z - redshift grid
//   io_G - growth G at io_z, with D = G * a (same length)
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void set_growth(vector io_z, vector io_G)
{
  static constexpr std::string_view fname = "set_growth"sv;
  // number of nodes in the window of the five-point stencil that gives
  // the growth rate f (row 2 of cosmology.G, filled below)
  static constexpr int stencil_width = 5;
  debug("{}: {}", fname, errbegins);
  if (io_z.n_elem != io_G.n_elem) [[unlikely]] {
    critical(errorsz1d, fname, erriiwz, io_z.n_elem, io_G.n_elem); exit(1);
  }
  // the stencil needs stencil_width (= 5) nodes even at the two ends of
  // the table
  if (io_z.n_elem < static_cast<arma::uword>(stencil_width)) [[unlikely]] {
    critical("{}: the growth table has {} nodes; the five-point stencil "
             "of the growth rate f needs at least {}", fname, io_z.n_elem,
             stencil_width);
    exit(1);
  }

  int cache_update = 0;
  if (cosmology.G_nz != static_cast<int>(io_z.n_elem) || NULL == cosmology.G) {
    cache_update = 1;
  }
  else {
    for (int i=0; i<cosmology.G_nz; i++) {
      if (fdiff(cosmology.G[0][i], io_z(i)) || fdiff(cosmology.G[1][i], io_G(i))) {
        cache_update = 1; 
        break;
      }    
    }
  }
  if (1 == cache_update || 1 == force_cache_update_test)
  {
    cosmology.G_nz = static_cast<int>(io_z.n_elem);

    // -----------------------------------------------------------------
    // Validate grid uniformity and precompute direct-index metadata.
    // f_growth, growfac, norm_growfac, norm_growfac_all use these
    // fields to skip the per-call binary search on z.
    // -----------------------------------------------------------------
    cosmology.G_z_nseg = detect_uniform_segments(
        io_z.memptr(), cosmology.G_nz, 1e-9, MAX_GRID_SEGMENTS,
        cosmology.G_z_seg_start, cosmology.G_z_seg_len,
        cosmology.G_z_seg_xmin,  cosmology.G_z_seg_inv_dx,
        "G z");

    if (cosmology.G != NULL) { free(cosmology.G); }
    cosmology.G = (double**) malloc2d(3, cosmology.G_nz);

    #pragma omp parallel for schedule(static)
    for (int i=0; i<cosmology.G_nz; i++) {
      if (std::isnan(io_z(i)) || std::isnan(io_G(i))) [[unlikely]] {
        critical("{}: {}", fname, errnanit); exit(1);
      }
      cosmology.G[0][i] = io_z(i);
      cosmology.G[1][i] = io_G(i);
    }

    // -----------------------------------------------------------------
    // Row 2: the growth rate f = dlnD/dlna at every node. With D = G*a
    // and a = 1/(1+z),
    //
    //   f = 1 - (1+z) (dG/dz) / G,
    //
    // and dG/dz comes from a five-point finite-difference stencil on the
    // nodes of the table. The readers (f_growth, norm_growfac_all)
    // interpolate this row linearly, exactly as they interpolate G.
    //
    // Why a stencil and not the slope of the interpolation bracket,
    // (G[j+1] - G[j])/dz: that slope is the derivative at the bracket's
    // midpoint, so elsewhere in the bracket it is wrong by G''*dz/2, an
    // error that shrinks only like the node spacing, not its square.
    // Measured against CAMB (growth at k = 0.05/Mpc), the slope misses f
    // by 1.6e-3 on the likelihoods' dense 1D grid (dz = 0.003) and by
    // 1.2e-2 on the coarse 2D grid (dz = 0.029). The five-point stencil
    // is exact for polynomials up to degree four, so at the nodes its
    // error shrinks like dz^4; what remains is the linear read of f
    // between nodes, f''*dz^2/8: 1.6e-5 on the dense grid below z = 3,
    // 100 times smaller. Above z = 3 the error, about 1e-3, comes from
    // the G values themselves (the likelihoods sample them from cobaya's
    // spline through CAMB's 35 transfer redshifts on [3, 50)), not from
    // the stencil.
    //
    // The stencil: node i uses the five nodes around it. Near the two
    // ends of the table the window slides inward (it starts at node 0
    // for i = 0, 1 and ends at the last node for the last two), so the
    // formula becomes one-sided there, as at z = 0. The weights are the
    // derivative at z_i of the Lagrange polynomial through the five
    // nodes. On equally spaced nodes this is the textbook stencil
    // (G[i-2] - 8 G[i-1] + 8 G[i+1] - G[i+2]) / (12 dz); unlike the
    // textbook formula it stays fourth order when the window straddles
    // the junction of two uniform blocks with different spacing (z = 3
    // in the likelihoods' grids, where dz jumps from 0.003 to 0.094).
    //
    // Filled here, in the setter, and never lazily inside the readers:
    // the readers run inside OpenMP loops, where a fill triggered on
    // first use would race between threads.
    // -----------------------------------------------------------------
    // stencil_width (= 5, declared at the top of this function) is the
    // number of nodes in the stencil window.
    // The z and G rows filled just above (the previous loop's implicit
    // barrier guarantees every thread sees them complete)
    const double* zgrid = cosmology.G[0];
    const double* ggrid = cosmology.G[1];
    #pragma omp parallel for schedule(static)
    for (int i=0; i<cosmology.G_nz; i++) {
      // first node of the window: two nodes below i when possible,
      // slid inward at the two ends of the table
      int first = i - 2;
      if (first < 0) {
        first = 0;
      }
      if (first > cosmology.G_nz - stencil_width) {
        first = cosmology.G_nz - stencil_width;
      }
      const double zi = zgrid[i];

      // dG/dz at z_i = sum over the window of weight(node) * G(node),
      // where weight(node) is the derivative at z_i of the Lagrange
      // basis polynomial that equals 1 at that node and 0 at the other
      // four. Differentiating that product of four linear factors
      // (z - z_other)/(z_node - z_other) gives a sum of four terms,
      // each with one factor differentiated (1/(z_node - z_skip)) and
      // the other three evaluated at z_i.
      double dGdz = 0.0;
      for (int node=first; node<first+stencil_width; node++) {
        double weight = 0.0;
        for (int skip=first; skip<first+stencil_width; skip++) {
          if (skip == node) {
            continue;
          }
          double term = 1.0/(zgrid[node] - zgrid[skip]);
          for (int other=first; other<first+stencil_width; other++) {
            if (other == node) {
              continue;
            }
            if (other == skip) {
              continue;
            }
            term *= (zi - zgrid[other])/(zgrid[node] - zgrid[other]);
          }
          weight += term;
        }
        dGdz += weight*ggrid[node];
      }
      cosmology.G[2][i] = 1.0 - (1.0 + zi)*dGdz/ggrid[i];
    }
    cosmology.random = RandomNumber::get_instance().get();
  }
  debug("{}: {}", fname, errends);
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Install ln P_lin(log10k, z) from Cobaya.
//
// Table layout (structs.h): (nk+1) x (nz+1), values in [i<nk][j<nz], the
// log10k axis in column nz and the z axis in row nk. When sizes, values or
// either axis changed (fdiff scans): reallocates cosmology.lnPL, writes
// lnPL_nk/lnPL_nz, NaN-scans during the parallel fill, drops the P_cb
// table of the previous P_lin (cosmology.lnPL_cb: it lives on lnPL's
// grid and belongs to that spectrum; set_linear_power_spectrum_cb
// installs the new one) and bumps cosmology.random. Unchanged input
// leaves the cache key and the P_cb table alone.
//
// The log10k axis must be one
// uniform segment (critical() otherwise) and the z axis may be piecewise
// uniform; p_lin uses the stored metadata for direct indexing.
//
// Validation: io_lnP size must equal nk * nz, else critical() + exit(1).
//
// Parameters:
//   io_log10k - log10 k grid, k in h/Mpc
//   io_z      - redshift grid
//   io_lnP    - flattened ln P_lin, io_lnP(i*nz + j) = ln P(k_i, z_j),
//               P in (Mpc/h)^3
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void set_linear_power_spectrum(vector io_log10k, vector io_z, vector io_lnP)
{
  static constexpr std::string_view fname = "set_linear_power_spectrum"sv;
  debug("{}: {}", fname, errbegins);
  if (io_z.n_elem*io_log10k.n_elem != io_lnP.n_elem) [[unlikely]] {
    critical(errorsz1d,fname,erriiwz,io_z.n_elem*io_log10k.n_elem,io_lnP.n_elem); 
    exit(1);
  }
  
  int cache_update = 0;
  if (cosmology.lnPL_nk != static_cast<int>(io_log10k.n_elem) ||
      cosmology.lnPL_nz != static_cast<int>(io_z.n_elem) || 
      NULL == cosmology.lnPL) {
    cache_update = 1;
  }
  else {
    for (int i=0; i<cosmology.lnPL_nk; i++) {
      for (int j=0; j<cosmology.lnPL_nz; j++) {
        if (fdiff(cosmology.lnPL[i][j], io_lnP(i*cosmology.lnPL_nz+j))) {
          cache_update = 1; 
          goto jump;
        }
      }
    }
    for (int i=0; i<cosmology.lnPL_nk; i++) {
      if (fdiff(cosmology.lnPL[i][cosmology.lnPL_nz], io_log10k(i))) {
        cache_update = 1; 
        goto jump;
      }
    }
    for (int j=0; j<cosmology.lnPL_nz; j++) {
      if (fdiff(cosmology.lnPL[cosmology.lnPL_nk][j], io_z(j))) {
        cache_update = 1; 
        goto jump;
      }
    }
  }

  jump:

  if (1 == cache_update || 1 == force_cache_update_test) 
  {
    cosmology.lnPL_nk = static_cast<int>(io_log10k.n_elem);
    cosmology.lnPL_nz = static_cast<int>(io_z.n_elem);
    // -------------------------------------------------------------------------
    // Validate grid uniformity and precompute direct-index metadata.
    // p_lin uses these fields to skip the per-call binary search on log10k & z
    // -------------------------------------------------------------------------
    {
      // log10k axis: required to be a single uniform segment.
      int    s_start[MAX_GRID_SEGMENTS], s_len[MAX_GRID_SEGMENTS];
      double s_xmin[MAX_GRID_SEGMENTS],  s_inv_dx[MAX_GRID_SEGMENTS];
      int nseg = detect_uniform_segments(io_log10k.memptr(),
                                         cosmology.lnPL_nk,
                                         1e-9, MAX_GRID_SEGMENTS,
                                         s_start, s_len, s_xmin, s_inv_dx,
                                         "lnPL log10k");
      if (nseg != 1) [[unlikely]] {
        critical("{}: lnPL log10k expected single uniform segment, got {}",
                 fname, nseg);
        exit(1);
      }
      cosmology.lnPL_log10k_min    = s_xmin[0];
      cosmology.lnPL_log10k_inv_dx = s_inv_dx[0];
    }
    {
      // z axis: piecewise-uniform allowed (1..MAX_GRID_SEGMENTS segments).
      cosmology.lnPL_z_nseg = detect_uniform_segments(
          io_z.memptr(), cosmology.lnPL_nz, 1e-9, MAX_GRID_SEGMENTS,
          cosmology.lnPL_z_seg_start, cosmology.lnPL_z_seg_len,
          cosmology.lnPL_z_seg_xmin,  cosmology.lnPL_z_seg_inv_dx,
          "lnPL z");
    }
    if (cosmology.lnPL != NULL) { free(cosmology.lnPL); }
    cosmology.lnPL = (double**) malloc2d(cosmology.lnPL_nk+1,cosmology.lnPL_nz+1);

    #pragma omp parallel
    {
      #pragma omp for schedule(static) nowait
      for (int i = 0; i < cosmology.lnPL_nk; i++) {
        if (std::isnan(io_log10k(i))) [[unlikely]] {
          critical("{}: {}", fname, errnanit); exit(1);
        }
        cosmology.lnPL[i][cosmology.lnPL_nz] = io_log10k(i);
      }
      #pragma omp for schedule(static) nowait
      for (int j = 0; j < cosmology.lnPL_nz; j++) {
        if (std::isnan(io_z(j))) [[unlikely]] {
          critical("{}: {}", fname, errnanit); exit(1);
        }
        cosmology.lnPL[cosmology.lnPL_nk][j] = io_z(j);
      }
      #pragma omp for collapse(2) schedule(static) nowait
      for (int i = 0; i < cosmology.lnPL_nk; i++) {
        for (int j = 0; j < cosmology.lnPL_nz; j++) {
          if (std::isnan(io_lnP(i * cosmology.lnPL_nz + j))) [[unlikely]] {
            critical("{}: {}", fname, errnanit); exit(1);
          }
          cosmology.lnPL[i][j] = io_lnP(i * cosmology.lnPL_nz + j);
        }
      }
    }
    // the P_cb table of the replaced spectrum (structs.h: installed as a
    // pair with lnPL, after it)
    if (cosmology.lnPL_cb != NULL) {
      free(cosmology.lnPL_cb);
      cosmology.lnPL_cb = NULL;
    }
    cosmology.random = RandomNumber::get_instance().get();
  }

  debug("{}: {}", fname, errends);
}

// ---------------------------------------------------------------------------
// Install ln P_cb(log10k, z), the linear power spectrum of cold dark
// matter plus baryons (CAMB's delta_nonu), on the grid of the linear
// P_lin table. Its evolving variance supplies all halo statistics.
//
// Order: after set_linear_power_spectrum of the same cosmology, which
// drops the P_cb table of the previous spectrum. The table stores values
// only (structs.h); p_lin_cb reads lnPL's axes, so both axes must equal
// lnPL's.
//
// When cosmology.lnPL_cb is not installed or any value changed (fdiff
// scan): allocates it if needed, fills it (NaN scan) and bumps
// cosmology.random. Unchanged input leaves the cache key alone.
//
// Validation: io_lnP size = nk * nz; lnPL installed with nk = io_log10k
// size and nz = io_z size; each axis node equal to lnPL's (fdiff); no
// NaN. Else critical() + exit(1).
//
// Parameters:
//   io_log10k - log10 k grid (h/Mpc), lnPL's
//   io_z      - redshift grid, lnPL's
//   io_lnP    - flattened ln P_cb, io_lnP(i*nz + j) = ln P_cb(k_i, z_j),
//               (Mpc/h)^3
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void set_linear_power_spectrum_cb(vector io_log10k, vector io_z, vector io_lnP)
{
  static constexpr std::string_view fname = "set_linear_power_spectrum_cb"sv;
  debug("{}: {}", fname, errbegins);

  // --- 1. THE GRID MUST BE lnPL's ---
  if (io_z.n_elem*io_log10k.n_elem != io_lnP.n_elem) [[unlikely]] {
    critical(errorsz1d,fname,erriiwz,io_z.n_elem*io_log10k.n_elem,io_lnP.n_elem);
    exit(1);
  }
  if (NULL == cosmology.lnPL) [[unlikely]] {
    critical("{}: no linear P(k) installed: call set_linear_power_spectrum "
             "first (the P_cb table lives on its grid)", fname);
    exit(1);
  }
  const int nk = cosmology.lnPL_nk;
  const int nz = cosmology.lnPL_nz;
  if (nk != static_cast<int>(io_log10k.n_elem) ||
      nz != static_cast<int>(io_z.n_elem)) [[unlikely]] {
    critical("{}: P_cb grid {} x {} (log10k x z) differs from the linear "
             "P(k) grid {} x {}", fname, io_log10k.n_elem, io_z.n_elem, nk, nz);
    exit(1);
  }
  for (int i=0; i<nk; i++) {
    if (fdiff(cosmology.lnPL[i][nz], io_log10k(i))) [[unlikely]] {
      critical("{}: log10k node {} = {} differs from the linear P(k) "
               "node {}", fname, i, io_log10k(i), cosmology.lnPL[i][nz]);
      exit(1);
    }
  }
  for (int j=0; j<nz; j++) {
    if (fdiff(cosmology.lnPL[nk][j], io_z(j))) [[unlikely]] {
      critical("{}: z node {} = {} differs from the linear P(k) node {}",
               fname, j, io_z(j), cosmology.lnPL[nk][j]);
      exit(1);
    }
  }

  // --- 2. CHANGE DETECTION ---
  int cache_update = 0;
  if (NULL == cosmology.lnPL_cb) {
    cache_update = 1;
  }
  else {
    for (int i=0; i<nk; i++) {
      for (int j=0; j<nz; j++) {
        if (fdiff(cosmology.lnPL_cb[i][j], io_lnP(i*nz + j))) {
          cache_update = 1;
          goto jump;
        }
      }
    }
  }

  jump:

  // --- 3. FILL ---
  if (1 == cache_update || 1 == force_cache_update_test) {
    if (NULL == cosmology.lnPL_cb) {
      cosmology.lnPL_cb = (double**) malloc2d(nk, nz);
    }
    #pragma omp parallel for collapse(2) schedule(static)
    for (int i=0; i<nk; i++) {
      for (int j=0; j<nz; j++) {
        if (std::isnan(io_lnP(i*nz + j))) [[unlikely]] {
          critical("{}: {}", fname, errnanit); exit(1);
        }
        cosmology.lnPL_cb[i][j] = io_lnP(i*nz + j);
      }
    }
    cosmology.random = RandomNumber::get_instance().get();
  }

  debug("{}: {}", fname, errends);
}

// ---------------------------------------------------------------------------
// Remove the P_cb table (cosmology.lnPL_cb): the call of a caller that
// has no cold dark matter + baryon spectrum to hand over. sigma2 aborts
// if a halo calculation is requested while no table is installed.
//
// Cache invalidation:
// bumps cosmology.random when a table was installed; a call with none
// installed changes nothing.
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void clear_linear_power_spectrum_cb()
{
  static constexpr std::string_view fname = "clear_linear_power_spectrum_cb"sv;
  debug("{}: {}", fname, errbegins);
  if (cosmology.lnPL_cb != NULL) {
    free(cosmology.lnPL_cb);
    cosmology.lnPL_cb = NULL;
    cosmology.random = RandomNumber::get_instance().get();
  }
  debug("{}: {}", fname, errends);
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Install ln P_nonlin(log10k, z) from Cobaya.
//
// Same machinery as set_linear_power_spectrum, applied to cosmology.lnP /
// lnP_nk / lnP_nz: fdiff change scans, uniform-grid metadata for
// direct indexing (consumed by p_nonlin), NaN scan during
// the parallel fill, and a cosmology.random bump on update.
//
// Validation: io_lnP size must equal nk * nz, else critical() + exit(1).
//
// Parameters:
//   io_log10k - log10 k grid, k in h/Mpc
//   io_z      - redshift grid
//   io_lnP    - flattened ln P_nonlin, io_lnP(i*nz + j) = ln P(k_i, z_j),
//               P in (Mpc/h)^3
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void set_non_linear_power_spectrum(vector io_log10k, vector io_z, vector io_lnP)
{
  static constexpr std::string_view fname = "set_non_linear_power_spectrum"sv;
  debug("{}: {}", fname, errbegins);
  if (io_z.n_elem*io_log10k.n_elem != io_lnP.n_elem) [[unlikely]] {
    critical(errorsz1d,fname,erriiwz,io_z.n_elem*io_log10k.n_elem,io_lnP.n_elem); 
    exit(1);
  }

  int cache_update = 0;
  if (cosmology.lnP_nk != static_cast<int>(io_log10k.n_elem) ||
      cosmology.lnP_nz != static_cast<int>(io_z.n_elem) || 
      NULL == cosmology.lnP) {
    cache_update = 1;
  }
  else
  {
    for (int i=0; i<cosmology.lnP_nk; i++) {
      for (int j=0; j<cosmology.lnP_nz; j++) {
        if (fdiff(cosmology.lnP[i][j], io_lnP(i*cosmology.lnP_nz+j))) {
          cache_update = 1; 
          goto jump;
        }
      }
    }
    for (int i=0; i<cosmology.lnP_nk; i++) {
      if (fdiff(cosmology.lnP[i][cosmology.lnP_nz], io_log10k(i))) {
        cache_update = 1; 
        goto jump;
      }
    }
    for (int j=0; j<cosmology.lnP_nz; j++) {
      if (fdiff(cosmology.lnP[cosmology.lnP_nk][j], io_z(j))) {
        cache_update = 1; 
        goto jump;
      }
    }
  }

  jump:

  if (1 == cache_update || 1 == force_cache_update_test) 
  {
    cosmology.lnP_nk = static_cast<int>(io_log10k.n_elem);
    cosmology.lnP_nz = static_cast<int>(io_z.n_elem);
    // -----------------------------------------------------------------------
    // Validate grid uniformity and precompute direct-index metadata.
    // p_nonlin uses these fields to skip the per-call binary search on
    // log10k & z
    // -----------------------------------------------------------------------
    {
      // log10k axis: required to be a single uniform segment.
      int    s_start[MAX_GRID_SEGMENTS], s_len[MAX_GRID_SEGMENTS];
      double s_xmin[MAX_GRID_SEGMENTS],  s_inv_dx[MAX_GRID_SEGMENTS];
      int nseg = detect_uniform_segments(io_log10k.memptr(),
                                         cosmology.lnP_nk,
                                         1e-9, MAX_GRID_SEGMENTS,
                                         s_start, s_len, s_xmin, s_inv_dx,
                                         "lnP log10k");
      if (nseg != 1) [[unlikely]] {
        critical("{}: lnP log10k expected single uniform segment, got {}",
                 fname, nseg);
        exit(1);
      }
      cosmology.lnP_log10k_min    = s_xmin[0];
      cosmology.lnP_log10k_inv_dx = s_inv_dx[0];
    }
    {
      // z axis: piecewise-uniform allowed (1..MAX_GRID_SEGMENTS segments).
      cosmology.lnP_z_nseg = detect_uniform_segments(
          io_z.memptr(), cosmology.lnP_nz, 1e-9, MAX_GRID_SEGMENTS,
          cosmology.lnP_z_seg_start, cosmology.lnP_z_seg_len,
          cosmology.lnP_z_seg_xmin,  cosmology.lnP_z_seg_inv_dx,
          "lnP z");
    }
    if (cosmology.lnP != NULL) { free(cosmology.lnP); }
    cosmology.lnP = (double**) malloc2d(cosmology.lnP_nk+1,cosmology.lnP_nz+1);

    #pragma omp parallel
    {
      #pragma omp for schedule(static) nowait
      for (int i = 0; i < cosmology.lnP_nk; i++) {
        if (std::isnan(io_log10k(i))) [[unlikely]] {
          critical("{}: {}", fname, errnanit); exit(1);
        }
        cosmology.lnP[i][cosmology.lnP_nz] = io_log10k(i);
      }
      #pragma omp for schedule(static) nowait
      for (int j = 0; j < cosmology.lnP_nz; j++) {
        if (std::isnan(io_z(j))) [[unlikely]] {
          critical("{}: {}", fname, errnanit); exit(1);
        }
        cosmology.lnP[cosmology.lnP_nk][j] = io_z(j);
      }
      #pragma omp for collapse(2) schedule(static) nowait
      for (int i = 0; i < cosmology.lnP_nk; i++) {
        for (int j = 0; j < cosmology.lnP_nz; j++) {
          if (std::isnan(io_lnP(i * cosmology.lnP_nz + j))) [[unlikely]] {
            critical("{}: {}", fname, errnanit); exit(1);
          }
          cosmology.lnP[i][j] = io_lnP(i * cosmology.lnP_nz + j);
        }
      }
    }
    cosmology.random = RandomNumber::get_instance().get();
  }
  debug("{}: {}", fname, errends);
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Set the per-bin multiplicative shear calibration
// nuisance.shear_calibration_m[i]. No cache key exists for m: the (1 + m)
// factors are applied at data-vector assembly (compute_*_masked in
// generic_interface.hpp), not through cached tables.
//
// Validation: shear_nbin set and equal to the input size, no NaN entries,
// else critical() + exit(1).
//
// Parameters:
//   M - per-bin multiplicative shear bias m_i (length shear_nbin)
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void set_nuisance_shear_calib(vector M)
{
  static constexpr std::string_view fname = "set_nuisance_shear_calib"sv;
  debug("{}: {}", fname, errbegins);
  if (0 == redshift.shear_nbin) [[unlikely]] {
    critical(errorns2, fname, "shear_Nbin", 0); exit(1);
  }
  if (redshift.shear_nbin != static_cast<int>(M.n_elem)) [[unlikely]] {
    critical(errorsz1d, fname, erriiwz, M.n_elem, redshift.shear_nbin); exit(1);
  }
  for (int i=0; i<redshift.shear_nbin; i++) {
    if (std::isnan(M(i))) [[unlikely]] { // -ffast-math breaks isnan (header)
      critical(errnance2, fname, i, errnance); exit(1);
    }
    nuisance.shear_calibration_m[i] = M(i);
  }
  debug("{}: {}", fname, errends);
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Set the per-bin source photo-z shift nuisance.photoz[0][0][i]
// (nz_source_photoz evaluates n(z - shift)).
//
// Cache invalidation:
// bumps nuisance.random_photoz_shear when any value
// changed (fdiff), so the source-side kernels and C_ell caches recompute;
// unchanged input leaves the key alone.
//
// Validation: shear_nbin set and equal to the input size, no NaN entries,
// else critical() + exit(1).
//
// Parameters:
//   SP - per-bin source photo-z shifts (length shear_nbin)
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void set_nuisance_shear_photoz(vector SP)
{
  static constexpr std::string_view fname = "set_nuisance_shear_photoz"sv;
  debug("{}: {}", fname, errbegins);
  if (0 == redshift.shear_nbin) [[unlikely]] {
    critical(errorns2, fname, "shear_Nbin", 0); exit(1);
  }
  if (redshift.shear_nbin != static_cast<int>(SP.n_elem)) [[unlikely]] {
    critical(errorsz1d, fname, erriiwz, SP.n_elem, redshift.shear_nbin); exit(1);
  }
  int cache_update = 0;
  for (int i=0; i<redshift.shear_nbin; i++) {
    if (std::isnan(SP(i))) [[unlikely]] {
      critical(errnance2, fname, i, errnance); exit(1);
    }
    if (fdiff(nuisance.photoz[0][0][i], SP(i))) {
      cache_update = 1;
      nuisance.photoz[0][0][i] = SP(i);
    } 
  }
  if (1 == cache_update || 1 == force_cache_update_test) {
    nuisance.random_photoz_shear = RandomNumber::get_instance().get();
  }
  debug("{}: {}", fname, errends);
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Set the per-bin lens photo-z shift nuisance.photoz[1][0][i]
// (nz_lens_photoz shifts z before the stretch transform).
//
// Cache invalidation:
// bumps nuisance.random_photoz_clustering when any
// value changed (fdiff); unchanged input leaves the key alone.
//
// Validation: clustering_nbin set and equal to the input size, no NaN
// entries, else critical() + exit(1).
//
// Parameters:
//   CP - per-bin lens photo-z shifts (length clustering_nbin)
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void set_nuisance_clustering_photoz(vector CP)
{
  static constexpr std::string_view fname = "set_nuisance_clustering_photoz"sv;
  debug("{}: {}", fname, errbegins);
  if (0 == redshift.clustering_nbin) [[unlikely]] {
    critical(errorns2, fname, "clustering_Nbin", 0);
    exit(1);
  }
  if (redshift.clustering_nbin != static_cast<int>(CP.n_elem)) [[unlikely]] {
    critical(errorsz1d, fname, erriiwz, CP.n_elem, redshift.clustering_nbin);
    exit(1);
  }

  int cache_update = 0;
  for (int i=0; i<redshift.clustering_nbin; i++) {
    if (std::isnan(CP(i))) [[unlikely]] {
      critical(errnance2, fname, i, errnance);
      exit(1);
    }
    if (fdiff(nuisance.photoz[1][0][i], CP(i))) { 
      cache_update = 1;
      nuisance.photoz[1][0][i] = CP(i);
    }
  }
  if (1 == cache_update || 1 == force_cache_update_test) {
    nuisance.random_photoz_clustering = RandomNumber::get_instance().get();
  }
  debug("{}: {}", fname, errends);
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Set the per-bin lens photo-z stretch nuisance.photoz[1][1][i]
// (nz_lens_photoz rescales z around the fiducial bin mean
// redshift.clustering_zdist_z[ZDIST_MEAN] by 1/stretch).
//
// Cache invalidation:
// bumps nuisance.random_photoz_clustering when any
// value changed (fdiff); unchanged input leaves the key alone.
//
// Validation: clustering_nbin set and equal to the input size, no NaN
// entries, else critical() + exit(1).
//
// Parameters:
//   CPS - per-bin lens photo-z stretch factors (length clustering_nbin)
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void set_nuisance_clustering_photoz_stretch(vector CPS)
{
  static constexpr std::string_view fname = "set_nuisance_clustering_photoz_stretch"sv;
  debug("{}: {}", fname, errbegins);

  if (0 == redshift.clustering_nbin) [[unlikely]] {
    critical(errorns2, fname, "clustering_Nbin", 0);
    exit(1);
  }
  if (redshift.clustering_nbin != static_cast<int>(CPS.n_elem)) [[unlikely]] {
    critical(errorsz1d, fname, erriiwz, CPS.n_elem, redshift.clustering_nbin);
    exit(1);
  }

  int cache_update = 0;
  for (int i=0; i<redshift.clustering_nbin; i++) {
    if (std::isnan(CPS(i))) [[unlikely]] {
      critical(errnance2, fname, i, errnance);
      exit(1);
    }
    if (fdiff(nuisance.photoz[1][1][i], CPS(i))) {
      cache_update = 1;
      nuisance.photoz[1][1][i] = CPS(i);
    }
  }
  if (1 == cache_update || 1 == force_cache_update_test) {
    nuisance.random_photoz_clustering = RandomNumber::get_instance().get();
  }
  debug("{}: Ends", "set_nuisance_clustering_photoz_stretch");
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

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
void set_nuisance_linear_bias(vector B1)
{
  static constexpr std::string_view fname = "set_nuisance_linear_bias"sv;
  debug("{}: {}", fname, errbegins);
  if (0 == redshift.clustering_nbin) [[unlikely]] {
    critical(errorns2, fname, "clustering_Nbin", 0); exit(1);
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
      critical(errnance2, fname, i, errnance); exit(1);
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
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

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
    critical(errorns2, fname, "clustering_Nbin", 0); exit(1);
  }
  if (redshift.clustering_nbin != static_cast<int>(B1.n_elem)) [[unlikely]] {
    critical("{}: {} {}(!= {})",fname, erriiwz, B1.n_elem, redshift.clustering_nbin);
    exit(1);
  }
  if (redshift.clustering_nbin != static_cast<int>(B2.n_elem)) [[unlikely]] {
    critical(errorsz1d,fname, erriiwz, B2.n_elem, redshift.clustering_nbin); exit(1);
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
      critical(errnance2, fname, i, errnance); exit(1);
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
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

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
    critical(errorns2, fname, "clustering_Nbin", 0); exit(1);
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
      critical(errnance2, fname, i, errnance); exit(1);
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
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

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
void set_nuisance_nonlocal_bias(vector B3nl, vector BK)
{
  static constexpr std::string_view fname = "set_nuisance_nonlocal_bias"sv;
  debug("{}: {}", fname, errbegins);
  if (0 == redshift.clustering_nbin) [[unlikely]] {
    critical(errorns2, fname, "clustering_Nbin", 0); exit(1);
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
      critical(errnance2, fname, i, errnance); exit(1);
    }
    if(fdiff(nuisance.gb[3][i], B3nl(i))) {
      cache_update = 1;
      nuisance.gb[3][i] = B3nl(i);
    }
    if (std::isnan(BK(i))) [[unlikely]] {
      critical(errnance2, fname, i, errnance); exit(1);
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
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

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
void set_nuisance_bias_fastpt(vector B1, vector B2, vector B_MAG, vector B3nl, vector BK)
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
    critical(errorns2, fname, "clustering_Nbin", 0); exit(1);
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
      critical(errnance2, fname, i, errnance); exit(1);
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
    critical(errorns2, fname, "clustering_Nbin", 0); exit(1);
  }
  if (redshift.clustering_nbin != static_cast<int>(A2.n_elem)) [[unlikely]] {
    critical(errorsz1d, fname, erriiwz, A2.n_elem, redshift.clustering_nbin);
    exit(1);
  }
  const double coverH0_squared = cosmology.coverH0*cosmology.coverH0;
  int cache_update = 0;
  for (int i=0; i<redshift.clustering_nbin; i++) {
    if (std::isnan(A2(i))) [[unlikely]] {
      critical(errnance2, fname, i, errnance); exit(1);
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
    critical(errorns2, fname, "clustering_Nbin", 0); exit(1);
  }
  if (redshift.clustering_nbin != static_cast<int>(ASEL.n_elem)) [[unlikely]] {
    critical(errorsz1d, fname, erriiwz, ASEL.n_elem, redshift.clustering_nbin);
    exit(1);
  }
  int cache_update = 0;
  for (int i=0; i<redshift.clustering_nbin; i++) {
    if (std::isnan(ASEL(i))) [[unlikely]] {
      critical(errnance2, fname, i, errnance); exit(1);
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

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Backward-compatible bias update: as set_nuisance_bias_fastpt without the
// nonlocal b3nl/bK stage.
//
// Parameters:
//   B1    - per-bin linear bias b1
//   B2    - per-bin quadratic bias b2
//   B_MAG - per-bin magnification-bias amplitude
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void set_nuisance_bias(vector B1, vector B2, vector B_MAG)
{
  set_nuisance_linear_bias(B1);
  set_nuisance_nonlinear_bias(B1, B2);
  set_nuisance_magnification_bias(B_MAG);
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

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
    critical(errorns2, fname, "shear_Nbin", 0); exit(1);
  }
  if (redshift.shear_nbin > static_cast<int>(A1.n_elem)) [[unlikely]] {
    critical(errorsz1d, fname, erriiwz, A1.n_elem, redshift.shear_nbin); exit(1);
  }
  if (redshift.shear_nbin > static_cast<int>(A2.n_elem)) [[unlikely]] {
    critical(errorsz1d, fname, erriiwz, A2.n_elem, redshift.shear_nbin); exit(1);
  }
  if (redshift.shear_nbin > static_cast<int>(BTA.n_elem)) [[unlikely]] {
    critical(errorsz1d, fname, erriiwz, BTA.n_elem, redshift.shear_nbin); exit(1);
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
  nuisance.c1rhocrit_ia = 0.01389;
  
  if (nuisance.IA == IA_REDSHIFT_BINNING)
  {
    for (int i=0; i<redshift.shear_nbin; i++) {
      if (std::isnan(A1(i)) || std::isnan(A2(i)) || std::isnan(BTA(i))) [[unlikely]] {
        critical(errnance2, fname, i, errnance); exit(1);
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
      critical(errnance2, fname, 0, errnance); exit(1);
    }
    nuisance.oneplusz0_ia = 1.62;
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

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Set the velocity-shear intrinsic-alignment amplitude
// C_t = nuisance.ia[1][2] of the three-point function (Gomes et al.,
// arXiv:2601.09133). C_t scales how strongly galaxy shapes align with
// the large-scale velocity shear; the slot is reserved for the
// three-point routines, and no two-point code path reads it, so every
// two-point data vector is bitwise independent of the stored value.
//
// The value is meaningful under IA_REDSHIFT_EVOLUTION only: under
// IA_REDSHIFT_BINNING, ia[1][i] holds the per-bin tidal-torque
// amplitude A2 of shear bin i, so ia[1][2] is already taken. The setter
// therefore refuses every mode other than IA_REDSHIFT_EVOLUTION, so a
// C_t value can never overwrite a bin-2 A2 amplitude. Only the
// three-point routines call this setter.
//
// Cache invalidation:
// bumps nuisance.random_ia when the stored value changed (fdiff);
// unchanged input leaves the key alone.
//
// Validation: nuisance.IA == IA_REDSHIFT_EVOLUTION and no NaN input,
// else critical() + exit(1).
//
// Parameters:
//   CT - C_t, the velocity-shear alignment amplitude (dimensionless)
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void set_nuisance_IA_ct(const double CT)
{
  static constexpr std::string_view fname = "set_nuisance_IA_ct"sv;
  debug("{}: {}", fname, errbegins);
  if (nuisance.IA != IA_REDSHIFT_EVOLUTION) [[unlikely]] {
    critical("{}: C_t needs nuisance.IA = IA_REDSHIFT_EVOLUTION (got {}); "
             "under IA_REDSHIFT_BINNING the slot ia[1][2] holds the bin-2 "
             "A2 amplitude", fname, nuisance.IA);
    exit(1);
  }
  if (std::isnan(CT)) [[unlikely]] {
    critical(errnance2, fname, 0, errnance); exit(1);
  }
  int cache_update = 0;
  if (fdiff(nuisance.ia[1][2], CT)) {
    nuisance.ia[1][2] = CT;
    cache_update = 1;
  }
  if (1 == cache_update || 1 == force_cache_update_test) {
    nuisance.random_ia = RandomNumber::get_instance().get();
  }
  debug("{}: {}", fname, errends);
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Declare the lens tomography: redshift.clustering_nbin = Ntomo and
// redshift.clustering_photoz = 4.
//
// Validation: 0 < Ntomo <= MAX_SIZE_ARRAYS, else critical() + exit(1).
//
// Parameters:
//   Ntomo - number of lens tomographic bins
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void set_lens_sample_size(const int Ntomo)
{
  static constexpr std::string_view fname = "set_lens_sample_size"sv;
  if (!(Ntomo > 0) || Ntomo > MAX_SIZE_ARRAYS) [[unlikely]] {
    critical(errorns,fname,"Ntomo",Ntomo,MAX_SIZE_ARRAYS);
    exit(1);
  }
  // photo-z mode flag; no code in cosmolike_core reads it
  redshift.clustering_photoz = 4;
  redshift.clustering_nbin = Ntomo;
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Install the lens n(z) table and derive the per-bin support.
//
// When the table changed (size or any entry, fdiff): rebuilds
// redshift.clustering_zdist_table as (Ntomo + 1) x nzbins with the z grid
// in row Ntomo, sets clustering_zdist_zall[RANGE_MIN] = max(z_0, 1e-5)
// and clustering_zdist_zall[RANGE_MAX] one grid spacing beyond the last
// z, and scans each column for its support: entries above 0.999e-8 of
// the column maximum, zmin = z of the first such entry, zmax = z of the
// last (clustering_zdist_z[RANGE_MIN/RANGE_MAX][k]; plain loops on
// purpose - see the inline comment). A column with no entry above the
// threshold is critical() + exit(1).
//
// Cache invalidation:
// bumps redshift.random_clustering first, then calls
// nz_lens_photoz(0.1, 0) so the static interpolant rebuilds here,
// single-threaded, and stores clustering_zdist_z[ZDIST_MEAN][k], the
// mean of bin k with no photo-z shift and no stretch (zmean_all): the
// fiducial means zmean() returns and the photo-z stretch rescales around.
//
// Validation: redshift.clustering_nbin already set and within
// MAX_SIZE_ARRAYS, else critical() + exit(1).
//
// Parameters:
//   input_table - (nz x (Ntomo+1)) table: column 0 = z grid, column k+1 =
//                 n(z) of lens bin k (read_nz_sample layout)
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void set_lens_sample(arma::Mat<double> input_table)
{
  static constexpr std::string_view fname = "set_lens_sample"sv;
  debug("{}: {}", fname, errbegins);

  const int Ntomo = redshift.clustering_nbin;
  if (!(Ntomo > 0) || Ntomo > MAX_SIZE_ARRAYS) [[unlikely]] {
    critical(errorns, fname, "Ntomo", Ntomo, MAX_SIZE_ARRAYS); exit(1);
  }

  // Equal input values still need reloading after a reconstruction or
  // file-convention switch: bounds and fiducial means belong to the
  // selected curve, not just the file. Changing 3x to 5x narrows its
  // edges even when Akima remains enabled, and the Z_LOW/Z_MID reading
  // moves every histogram edge by half a cell.
  static int reconstruction_cache = -1;
  static int preparation_factor_cache = -1;
  static int interpolation_cache = -1;
  static int zmid_cache = -1;
  int cache_update =
      (reconstruction_cache != Ntable.photoz_histogram_akima) ||
      (preparation_factor_cache != Ntable.photoz_histogram_akima_factor) ||
      (interpolation_cache != Ntable.photoz_interpolation_type) ||
      (zmid_cache != Ntable.photoz_zmid_convention);
  // a table saved with another bin count is not compared entry by entry
  if (redshift.clustering_nzbins != static_cast<int>(input_table.n_rows) ||
      redshift.clustering_zdist_table_nbin != Ntomo ||
      NULL == redshift.clustering_zdist_table) {
    cache_update = 1;
  }
  else
  {
    for (int i=0; i<redshift.clustering_nzbins; i++) {
      double** tab = redshift.clustering_zdist_table;        // alias
      double* z_v = redshift.clustering_zdist_table[Ntomo];  // alias

      if (fdiff(z_v[i], input_table(i,0))) {
        cache_update = 1;
        break;
      }
      for (int k=0; k<Ntomo; k++) {  
        if (fdiff(tab[k][i], input_table(i,k+1))) {
          cache_update = 1;
          goto jump;
        }
      }
    }
  }

  jump:

  if (1 == cache_update || 1 == force_cache_update_test)
  {
    redshift.clustering_nzbins = input_table.n_rows;
    redshift.clustering_zdist_table_nbin = Ntomo;
    const int nzbins = redshift.clustering_nzbins;    // alias

    if (redshift.clustering_zdist_table != NULL) {
      free(redshift.clustering_zdist_table);
    }
    redshift.clustering_zdist_table = (double**) malloc2d(Ntomo + 1, nzbins);
    
    double** tab = redshift.clustering_zdist_table;        // alias
    double* z_v = redshift.clustering_zdist_table[Ntomo];  // alias
    
    for (int i=0; i<nzbins; i++) {
      z_v[i] = input_table(i,0);
      for (int k=0; k<Ntomo; k++) {
        tab[k][i] = input_table(i,k+1);
      }
    }
    
    redshift.clustering_zdist_zall[RANGE_MIN] = fmax(z_v[0], 1.e-5);
    
    redshift.clustering_zdist_zall[RANGE_MAX] = z_v[nzbins-1] + 
      (z_v[nzbins-1] - z_v[0]) / ((double) nzbins - 1.);

    for (int k=0; k<Ntomo; k++) { // Set tomography bin boundaries
      // The bin support is where n(z) exceeds 0.999e-8 of its maximum.
      // Plain loops: under COSMOLIKE_AGGRESSIVE_MODE (-ffast-math, LTO)
      // the equivalent arma::find(nofz > c*nofz.max()) expression has
      // returned an empty index list for a valid n(z) column.
      double nzmax = input_table(0, k+1);
      for (int i=1; i<nzbins; i++) {
        nzmax = fmax(nzmax, input_table(i, k+1));
      }
      int first = -1;
      int last  = -1;
      for (int i=0; i<nzbins; i++) {
        if (input_table(i, k+1) > 0.999e-8*nzmax) {
          if (first < 0) first = i;
          last = i;
        }
      }
      if (first < 0) [[unlikely]] {
        critical("{}: n(z) of bin {} has no positive entry", fname, k);
        exit(1);
      }
      redshift.clustering_zdist_z[RANGE_MIN][k] = z_v[first];
      redshift.clustering_zdist_z[RANGE_MAX][k] = z_v[last];
    }
    // READ THE N(Z) FILE ENDS ------------
    redshift.random_clustering = RandomNumber::get_instance().get();

    nz_lens_photoz(0.1, 0); // init static variables

    // The fiducial means: the n(z) with no photo-z shift and no stretch,
    // whatever the nuisance holds right now (a notebook may have set it
    // before loading the n(z)). The nuisance is written directly and
    // restored, so its cache key does not move; zmean_all is uncached,
    // so nothing keeps the identity values. The means are computed into
    // zm first and copied after, so every bin's stretch center inside
    // nz_lens_photoz is the stored value from before this load.
    double zm[MAX_SIZE_ARRAYS];
    double shift[MAX_SIZE_ARRAYS];
    double stretch[MAX_SIZE_ARRAYS];
    for (int k=0; k<Ntomo; k++) {
      shift[k] = nuisance.photoz[1][0][k];
      stretch[k] = nuisance.photoz[1][1][k];
      nuisance.photoz[1][0][k] = 0.0;
      nuisance.photoz[1][1][k] = 1.0;
    }
    zmean_all(zm);
    for (int k=0; k<Ntomo; k++) {
      nuisance.photoz[1][0][k] = shift[k];
      nuisance.photoz[1][1][k] = stretch[k];
      redshift.clustering_zdist_z[ZDIST_MEAN][k] = zm[k];
      debug("{}: bin {} - {} = {}.", fname, k, "<z_l>", zm[k]);
    }
  }
  reconstruction_cache = Ntable.photoz_histogram_akima;
  preparation_factor_cache = Ntable.photoz_histogram_akima_factor;
  interpolation_cache = Ntable.photoz_interpolation_type;
  zmid_cache = Ntable.photoz_zmid_convention;
  debug("{}: {}", fname, errends);
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Declare the source tomography: redshift.shear_nbin = Ntomo and
// redshift.shear_photoz = 4.
//
// Validation: 0 < Ntomo <= MAX_SIZE_ARRAYS, else critical() + exit(1).
//
// Parameters:
//   Ntomo - number of source tomographic bins
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void set_source_sample_size(const int Ntomo)
{
  static constexpr std::string_view fname = "set_source_sample_size"sv;
  if (!(Ntomo > 0) || Ntomo > MAX_SIZE_ARRAYS) [[unlikely]] {
    critical(errorns, fname, "Ntomo", Ntomo,  MAX_SIZE_ARRAYS);
    exit(1);
  } 
  // photo-z mode flag; no code in cosmolike_core reads it
  redshift.shear_photoz = 4;
  redshift.shear_nbin = Ntomo;
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Install the source n(z) table and derive the per-bin support (source
// twin of set_lens_sample).
//
// When the table changed (size or any entry, fdiff): rebuilds
// redshift.shear_zdist_table as (Ntomo + 1) x nzbins with the z grid in
// row Ntomo, sets shear_zdist_zall[RANGE_MIN] = max(z_0, 1e-5) and
// shear_zdist_zall[RANGE_MAX] one grid spacing beyond the last z, and
// scans each column for its support: entries above 0.999e-8 of the
// column maximum, zmin = z of the first such entry (clamped to at least
// 1.001e-5), zmax = z of the last (plain loops on purpose - see the
// inline comment). A column with no entry above the threshold is
// critical() + exit(1), and so is a bin-0 zmin below
// shear_zdist_zall[RANGE_MIN] or a last-bin zmax above
// shear_zdist_zall[RANGE_MAX].
//
// Cache invalidation:
// bumps redshift.random_shear first, then warms the static interpolant
// with nz_source_photoz(0.1, 0) and prints zmean_source(k) at debug
// level, so both see the sample just installed.
//
// Validation: redshift.shear_nbin already set and within MAX_SIZE_ARRAYS,
// else critical() + exit(1).
//
// Parameters:
//   input_table - (nz x (Ntomo+1)) table: column 0 = z grid, column k+1 =
//                 n(z) of source bin k (read_nz_sample layout)
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void set_source_sample(arma::Mat<double> input_table)
{
  static constexpr std::string_view fname = "set_source_sample"sv;
  debug("{}: {}", fname, errbegins);

  const int Ntomo = redshift.shear_nbin;
  if (!(Ntomo > 0) || Ntomo > MAX_SIZE_ARRAYS) [[unlikely]] {
    critical(errorns, fname, "Ntomo", Ntomo, MAX_SIZE_ARRAYS); exit(1);
  } 

  // Equal input values still need reloading after a reconstruction or
  // file-convention switch: the stored bin bounds belong to the
  // selected curve, not just the file. Changing 3x to 5x narrows its
  // edges even when Akima remains enabled, and the Z_LOW/Z_MID reading
  // moves every histogram edge by half a cell.
  static int reconstruction_cache = -1;
  static int preparation_factor_cache = -1;
  static int interpolation_cache = -1;
  static int zmid_cache = -1;
  int cache_update =
      (reconstruction_cache != Ntable.photoz_histogram_akima) ||
      (preparation_factor_cache != Ntable.photoz_histogram_akima_factor) ||
      (interpolation_cache != Ntable.photoz_interpolation_type) ||
      (zmid_cache != Ntable.photoz_zmid_convention);
  // a table saved with another bin count is not compared entry by entry
  if (redshift.shear_nzbins != static_cast<int>(input_table.n_rows) ||
      redshift.shear_zdist_table_nbin != Ntomo ||
      NULL == redshift.shear_zdist_table) {
    cache_update = 1;
  }
  else
  {
    double** tab = redshift.shear_zdist_table;         // alias  
    double* z_v  = redshift.shear_zdist_table[Ntomo];  // alias
    for (int i=0; i<redshift.shear_nzbins; i++)  {
      if (fdiff(z_v[i], input_table(i,0))) {
        cache_update = 1;
        goto jump;
      }
      for (int k=0; k<Ntomo; k++) {
        if (fdiff(tab[k][i], input_table(i,k+1))) {
          cache_update = 1;
          goto jump;
        }
      }
    }
  }

  jump:

  if (1 == cache_update || 1 == force_cache_update_test)
  {
    redshift.shear_nzbins = input_table.n_rows;
    redshift.shear_zdist_table_nbin = Ntomo;
    const int nzbins = redshift.shear_nzbins; // alias

    if (redshift.shear_zdist_table != NULL) {
      free(redshift.shear_zdist_table);
    }
    redshift.shear_zdist_table = (double**) malloc2d(Ntomo + 1, nzbins);

    double** tab = redshift.shear_zdist_table;        // alias  
    double* z_v = redshift.shear_zdist_table[Ntomo];  // alias
    for (int i=0; i<nzbins; i++) {
      z_v[i] = input_table(i,0);
      for (int k=0; k<Ntomo; k++) {
        tab[k][i] = input_table(i,k+1);
      }
    }
  
    redshift.shear_zdist_zall[RANGE_MIN] = fmax(z_v[0], 1.e-5);
    redshift.shear_zdist_zall[RANGE_MAX] = z_v[nzbins-1] + (z_v[nzbins-1] - z_v[0]) / ((double) nzbins - 1.);

    for (int k=0; k<Ntomo; k++)  { // Set tomography bin boundaries
      // The bin support is where n(z) exceeds 0.999e-8 of its maximum.
      // Plain loops: under COSMOLIKE_AGGRESSIVE_MODE (-ffast-math, LTO)
      // the equivalent arma::find(nofz > c*nofz.max()) expression has
      // returned an empty index list for a valid n(z) column.
      double nzmax = input_table(0, k+1);
      for (int i=1; i<nzbins; i++) {
        nzmax = fmax(nzmax, input_table(i, k+1));
      }
      int first = -1;
      int last  = -1;
      for (int i=0; i<nzbins; i++) {
        if (input_table(i, k+1) > 0.999e-8*nzmax) {
          if (first < 0) first = i;
          last = i;
        }
      }
      if (first < 0) [[unlikely]] {
        critical("{}: n(z) of bin {} has no positive entry", fname, k);
        exit(1);
      }
      redshift.shear_zdist_z[RANGE_MIN][k] = fmax(z_v[first], 1.001e-5);
      redshift.shear_zdist_z[RANGE_MAX][k] = z_v[last];
    }
  
    // READ THE N(Z) FILE ENDS ------------
    if (redshift.shear_zdist_zall[RANGE_MAX] < redshift.shear_zdist_z[RANGE_MAX][Ntomo-1] || 
        redshift.shear_zdist_zall[RANGE_MIN] > redshift.shear_zdist_z[RANGE_MIN][0]) [[unlikely]] {
      critical("{}: {} = {}, {} = {}", fname, "zhisto_min", 
          redshift.shear_zdist_zall[RANGE_MIN], "zhisto_max", redshift.shear_zdist_zall[RANGE_MAX]);
      critical("{}: {} = {}, {} = {}", fname, "shear_zdist_zmin[0]", 
          redshift.shear_zdist_z[RANGE_MIN][0], "shear_zdist_zmax[redshift.shear_nbin-1]", 
          redshift.shear_zdist_z[RANGE_MAX][Ntomo-1]);
      exit(1);
    } 
    // bump the key before the warm-up, as set_lens_sample does: the
    // warm-up and the debug prints must see the sample just installed
    redshift.random_shear = RandomNumber::get_instance().get();
    nz_source_photoz(0.1, 0); // init static variables
    for (int k=0; k<Ntomo; k++) {
      debug("{}: bin {} - {} = {}.", fname, k, "<z_s>", zmean_source(k));
    }
  }
  reconstruction_cache = Ntable.photoz_histogram_akima;
  preparation_factor_cache = Ntable.photoz_histogram_akima_factor;
  interpolation_cache = Ntable.photoz_interpolation_type;
  zmid_cache = Ntable.photoz_zmid_convention;
  debug("{}: {}", fname, errends);
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// GET FUNCTIONS
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Baryonic suppression ratio P_hydro / P_DMO at (log10 k [h/Mpc], a), from
// the 2D interpolant loaded by init_baryons_contamination
// (PkRatio_baryons; returns 1 when no scenario is loaded).
//
// Parameters:
//   log10k - log10 of the wavenumber (h/Mpc)
//   a      - scale factor
//
// Returns:
//   P_hydro / P_DMO at (k, a); 1 when no scenario is loaded
// ---------------------------------------------------------------------------
double get_baryon_power_spectrum_ratio(const double log10k, const double a)
{
  const double KNL = pow(10.0, log10k)*cosmology.coverH0;
  return PkRatio_baryons(KNL, a);
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// COMPUTE FUNCTIONS
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Point-mass contribution to gamma_t for lens bin zl, source bin zs at
// angle theta (rad); forwards to PointMass::get_pm with the amplitudes
// stored via PointMass::set_pm_vector.
//
// Parameters:
//   zl    - lens tomographic bin
//   zs    - source tomographic bin
//   theta - angular scale (rad)
//
// Returns:
//   the point-mass gamma_t contribution for the (zl, zs) pair at theta
// ---------------------------------------------------------------------------
double compute_pm(const int zl, const int zs, const double theta)
{
  return PointMass::get_instance().get_pm(zl, zs, theta);
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Area-weighted centers of the log-spaced angular bins:
//
//   theta_i = (2/3) (th_max^3 - th_min^3) / (th_max^2 - th_min^2)
//
// over Ntable.Ntheta bins spanning [Ntable.vt[RANGE_MIN], Ntable.vt[RANGE_MAX]].
//
// Validation: Ntheta and the (vtmin, vtmax) range must be set (via
// init_binning_real_space), else critical() + exit(1).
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
  if (0 == Ntable.Ntheta)  [[unlikely]] {
    critical(errornset, fname, "Ntable.Ntheta"); exit(1);
  }
  if (!(Ntable.vt[RANGE_MAX] > Ntable.vt[RANGE_MIN]))  [[unlikely]] {
    critical(errornset, fname, "Ntable.vt[RANGE_MAX] and Ntable.vt[RANGE_MIN]"); exit(1);
  }
  const double logvtmin = std::log(Ntable.vt[RANGE_MIN]);
  const double logvtmax = std::log(Ntable.vt[RANGE_MAX]);
  const double logdt=(logvtmax - logvtmin)/Ntable.Ntheta;
  constexpr double fac = (2./3.);

  vector theta(Ntable.Ntheta, arma::fill::zeros);
  for (int i=0; i<Ntable.Ntheta; i++) {
    const double thetamin = std::exp(logvtmin + (i + 0.)*logdt);
    const double thetamax = std::exp(logvtmin + (i + 1.)*logdt);
    theta(i) = fac * (std::pow(thetamax,3) - std::pow(thetamin,3)) /
                     (thetamax*thetamax    - thetamin*thetamin);
    debug("{}: Bin {:d} - {} = {:.4e}, {} = {:.4e} and {} = {:.4e}",
        fname, i, "theta_min [rad]", thetamin, "theta [rad]", 
        theta(i), "theta_max [rad]", thetamax);
  }
  debug("{}: {}", fname, errends);
  return theta;
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Add the baryon principal-component expansion to a data vector:
//
//   dv(j) += sum_i Q(i) * PC(j, i)   wherever the IP mask is 1
//
// with the PCs from BaryonScenario::set_pcs; masked-out entries pass
// through unchanged.
//
// Validation: PCs set, PC column count >= size of Q, PC row count == size
// of dv, else critical() + exit(1).
//
// Parameters:
//   Q  - PC amplitudes (one per retained principal component)
//   dv - data vector to contaminate (full length)
//
// Returns:
//   the contaminated data vector (modified copy of dv)
// ---------------------------------------------------------------------------
vector compute_add_baryons_pcs(vector Q, vector dv)
{
  static constexpr std::string_view fname = "compute_add_baryons_pcs"sv;
  debug("{}: {}", fname, errbegins);
  BaryonScenario& bs = BaryonScenario::get_instance();
  if (!bs.is_pcs_set()) [[unlikely]] {
    critical(errornset, fname, "baryon PCs"); exit(1);
  }
  if (bs.get_pcs().row(0).n_elem < Q.n_elem) [[unlikely]] {
    critical("{}: invalid PC amplitude vector / eigenvectors", fname); exit(1);
  }
  if (bs.get_pcs().col(0).n_elem != dv.n_elem) [[unlikely]] {
    critical(errorsz1d, fname, erriiwz, bs.get_pcs().col(0).n_elem, dv.n_elem); 
    exit(1);
  }
  for (int j=0; j<static_cast<int>(dv.n_elem); j++) {
    for (int i=0; i<static_cast<int>(Q.n_elem); i++) {
      if (IP::get_instance().get_mask(j)) {
        dv(j) += Q(i) * bs.get_pcs(j, i);
      }
    }
  }
  debug("{}: {}", fname, errends);
  return dv;
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// Class IP MEMBER FUNCTIONS
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// All offsets refer to the full file, including disabled probes. Compute
// products in 64 bits and check them before converting to native row indices.
DataVectorLayout::DataVectorLayout(Space mode, std::string name)
    : space(mode), init_name(std::move(name)) {}

int DataVectorLayout::size() const
{
  return blocks.empty() ? 0 : blocks.back().offset + blocks.back().size;
}

void DataVectorLayout::append(
    std::string name,
    int64_t count,
    bool enabled,
    std::vector<int> forced_zero_indices,
    double divisor
  )
{
  const int start = size();
  if (count < 0 || count > INT_MAX - start ||
      !(divisor > 0.) || !std::isfinite(divisor)) {
    critical("{}: invalid size or covariance divisor for {}", init_name, name);
    exit(1);
  }
  for (const auto& previous : blocks) {
    if (previous.name == name) {
      critical("{}: repeated block {}", init_name, name);
      exit(1);
    }
  }
  for (int row : forced_zero_indices) {
    if (row < 0 || row >= count) {
      critical("{}: invalid forced zero {} for {}", init_name, row, name);
      exit(1);
    }
  }
  blocks.push_back({std::move(name), static_cast<int>(count), start, enabled,
                    std::move(forced_zero_indices), divisor});
}

const DataVectorBlock& DataVectorLayout::block(std::string_view name) const
{
  for (const auto& entry : blocks) {
    if (entry.name == name) {
      return entry;
    }
  }
  critical("{}: missing block {}", init_name, name);
  exit(1);
}

std::vector<int> DataVectorLayout::sizes() const
{
  std::vector<int> result;
  for (const auto& entry : blocks) {
    result.push_back(entry.size);
  }
  return result;
}

std::vector<int> DataVectorLayout::starts() const
{
  std::vector<int> result;
  for (const auto& entry : blocks) {
    result.push_back(entry.offset);
  }
  return result;
}

IP& IP::get_instance()
{
  static IP survey;
  return survey;
}

void IP::reset()
{
  layout_ = DataVectorLayout(Space::real, "");
  ntheta_ = 0;
  theta_range_ = {};
  band_centers_.clear();
  mask_.reset();
  kept_.reset();
  data_masked_.reset();
  cov_masked_.reset();
  inv_cov_masked_sqzd_.reset();
}

const DataVectorLayout& IP::layout() const
{
  return layout_;
}

int IP::get_ndata() const
{
  return layout_.size();
}

int IP::get_ndata_sqzd() const
{
  return static_cast<int>(kept_.n_elem);
}

void IP::check_layout(const DataVectorLayout& current) const
{
  const bool real = Space::real == current.space;
  const bool same_bins = real ?
    ntheta_ == Ntable.Ntheta && theta_range_[0] == Ntable.vt[RANGE_MIN] &&
    theta_range_[1] == Ntable.vt[RANGE_MAX] :
    like.Ncl > 0 && like.ell != nullptr &&
    band_centers_.size() == static_cast<size_t>(like.Ncl) &&
    std::equal(band_centers_.begin(), band_centers_.end(), like.ell);
  if (!same_bins || layout_ != current || kept_.empty()) [[unlikely]] {
    critical("IP: the measurement binning changed, the layout changed or "
             "no mask is loaded: re-run init_data (call {} again)",
             current.init_name);
    exit(1);
  }
}

vector IP::prediction(const DataVectorLayout& current) const
{
  check_layout(current);
  return vector(current.size(), arma::fill::zeros);
}

void IP::set(
    const DataVectorLayout& layout,
    const std::string& mask_file,
    const std::string& data_file,
    const std::string& cov_file
  )
{
  reset();
  layout_ = layout;
  if (get_ndata() <= 0) {
    critical("{}: empty data vector", layout_.init_name);
    exit(1);
  }
  if (Space::real == layout_.space) {
    ntheta_ = Ntable.Ntheta;
    theta_range_ = {Ntable.vt[RANGE_MIN], Ntable.vt[RANGE_MAX]};
  }
  else {
    if (like.Ncl <= 0 || like.ell == nullptr) {
      critical("{}: set the multipole bins first", layout_.init_name);
      exit(1);
    }
    band_centers_.assign(like.ell, like.ell + like.Ncl);
  }
  set_mask(mask_file);
  set_data(data_file);
  set_inv_cov(cov_file);
}

void IP::set_mask(const std::string& filename)
{
  const matrix table = read_table(filename);
  const int ndata = get_ndata();
  if (table.n_rows != static_cast<arma::uword>(ndata) || table.n_cols < 2) {
    critical("{}: inconsistent mask {}", layout_.init_name, filename);
    exit(1);
  }
  mask_.set_size(ndata);
  for (int i=0; i<ndata; i++) {
    const double flag = table(i,1);
    if (!std::isfinite(flag) || (flag != 0.0 && flag != 1.0)) {
      critical("{}: invalid mask at row {}: {}", filename, i, flag);
      exit(1);
    }
    mask_(i) = static_cast<int>(flag);
  }
  for (const auto& block : layout_.blocks) {
    if (!block.enabled && block.size > 0) {
      mask_.subvec(block.offset, block.offset + block.size - 1).zeros();
    }
    for (int row : block.forced_zero_indices) {
      mask_(block.offset + row) = 0;
    }
  }
  kept_ = arma::find(mask_ == 1);
  if (kept_.empty()) {
    critical("{}: mask file {} left no data points after masking",
      layout_.init_name, filename);
    exit(1);
  }
}

void IP::set_data(const std::string& filename)
{
  const matrix table = read_table(filename);
  if (table.n_rows != mask_.n_elem || table.n_cols < 2) {
    critical("{}: inconsistent data vector {}", layout_.init_name, filename);
    exit(1);
  }
  data_masked_.set_size(mask_.n_elem);
  for (arma::uword i=0; i<mask_.n_elem; i++) {
    if (!std::isfinite(table(i,1))) {
      critical("{}: non-finite data at row {}", filename, i);
      exit(1);
    }
    data_masked_(i) = table(i,1)*mask_(i);
  }
}

int IP::get_mask(int index) const
{
  if (index < 0 || index >= get_ndata()) [[unlikely]] {
    critical("IP::get_mask: invalid index {}", index);
    exit(1);
  }
  return mask_(index);
}

arma::Col<int> IP::get_mask() const
{
  return mask_;
}

vector IP::get_dv_masked() const
{
  return data_masked_;
}

matrix IP::get_cov_masked() const
{
  return cov_masked_;
}

matrix IP::get_cov_masked_sqzd() const
{
  return cov_masked_.submat(kept_, kept_);
}

matrix IP::get_inv_cov_masked() const
{
  matrix full(get_ndata(), get_ndata(), arma::fill::zeros);
  if (!kept_.empty()) {
    full.submat(kept_, kept_) = inv_cov_masked_sqzd_;
  }
  return full;
}

// Forget the baryon principal components (PCs): the simulation file name,
// the list of baryon scenarios and the PC eigenvectors that
// compute_add_baryons_pcs adds to the data vector. Every is_*_set_ flag
// returns to false, so a second model must load its own PCs before it
// can use them.
//
// Called by initial_setup, for the same reason as IP::reset: the
// singleton outlives the Cosmolike structs.
//
// Parameters:
//   (none)
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void BaryonScenario::reset()
{
  this->is_allsims_file_set_ = false;
  this->is_pcs_set_ = false;
  this->is_scenarios_set_ = false;
  this->nscenarios_ = 0;
  this->allsims_file_.clear();
  this->scenarios_.clear();
  this->eigenvectors_.reset();
}

// ---------------------------------------------------------------------------
// Binary covariance files are identified by the NumPy magic bytes, even
// when a survey supplies an extensionless file.
static bool is_npy_file(const std::string& file_name)
{
  std::ifstream input_file(file_name, std::ios::binary);
  char magic[6] = {0};
  input_file.read(magic, 6);
  return (6 == input_file.gcount()) &&
      (0 == std::memcmp(magic, "\x93NUMPY", 6));
}

// ---------------------------------------------------------------------------
// Read a covariance stored as a NumPy .npy file: the packed upper triangle
// (diagonal included) of the n x n matrix, row by row (row i holds columns
// j = i ... n-1; numpy: C[np.triu_indices(n)]), as little-endian float64.
// Returns the (i, j, cov) table that read_table returns for the 3-column
// text format, so both formats share every later stage of set_inv_cov.
//
// Why: the joint covariance of the cluster data set (n = 2812) is 124 MB as
// text and 32 MB in this form, and every regeneration of it adds a Git LFS
// object. The doubles are stored exactly (scripts/make_synthetic_data.py
// writes them), so the inverse and every chi2 are bitwise those of the
// text file holding the same numbers.
//
// Validation: critical() + exit(1) unless the file holds an .npy header of
// version 1-3 describing a C-ordered 1-D '<f8' array of n(n+1)/2 entries,
// followed by exactly that many doubles.
//
// Parameters:
//   file_name - the .npy file
//   n         - size of the joint vector (the covariance is n x n)
//
// Returns:
//   (n(n+1)/2 x 3) matrix of (i, j, cov) rows, i <= j
// ---------------------------------------------------------------------------
static matrix read_npy_packed_upper_cov(
    const std::string& file_name,
    const int n
  )
{
  static constexpr std::string_view fname = "read_npy_packed_upper_cov"sv;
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
  // magic (6 bytes), major and minor version, header length: 2 bytes
  // (version 1) or 4 bytes (versions 2 and 3), little-endian
  unsigned char lead[10] = {0};
  input_file.read(reinterpret_cast<char*>(lead), 8);
  if (!input_file) [[unlikely]] {
    critical("{}: {}: truncated .npy lead bytes", fname, file_name);
    exit(1);
  }
  const int major = lead[6];
  size_t hlen = 0;
  if (1 == major) {
    input_file.read(reinterpret_cast<char*>(lead + 8), 2);
    if (!input_file) [[unlikely]] {
      critical("{}: {}: truncated .npy header length", fname, file_name);
      exit(1);
    }
    hlen = static_cast<size_t>(lead[8]) | (static_cast<size_t>(lead[9]) << 8);
  }
  else if (2 == major || 3 == major) {
    unsigned char length[4] = {0};
    input_file.read(reinterpret_cast<char*>(length), 4);
    if (!input_file) [[unlikely]] {
      critical("{}: {}: truncated .npy header length", fname, file_name);
      exit(1);
    }
    hlen = static_cast<size_t>(length[0])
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
  if (hlen == 0 || hlen > max_header_bytes) [[unlikely]] {
    critical("{}: {}: invalid .npy header length {}", fname, file_name, hlen);
    exit(1);
  }
  std::string header(hlen, ' ');
  input_file.read(&header[0], static_cast<std::streamsize>(hlen));
  if (!input_file) [[unlikely]] {
    critical("{}: {}: truncated .npy header", fname, file_name);
    exit(1);
  }
  // the header is a python dict literal; compare it without whitespace
  std::string h;
  for (const char c : header) {
    if (!std::isspace(static_cast<unsigned char>(c))) {
      h += c;
    }
  }
  const size_t npacked = static_cast<size_t>(n)
                       * (static_cast<size_t>(n) + 1)/2;
  const std::string shape = fmt::format("'shape':({},)", npacked);
  if (std::string::npos == h.find("'descr':'<f8'") ||
      std::string::npos == h.find("'fortran_order':False") ||
      std::string::npos == h.find(shape)) [[unlikely]] {
    critical("{}: {}: header {} is not a 1-D '<f8' array of {} entries "
      "(the packed upper triangle of the {} x {} covariance)",
      fname, file_name, header, npacked, n, n);
    exit(1);
  }
  std::vector<double> packed(npacked);
  input_file.read(reinterpret_cast<char*>(packed.data()),
                  static_cast<std::streamsize>(npacked*sizeof(double)));
  if (!input_file) [[unlikely]] {
    critical("{}: {}: fewer than {} doubles after the header",
      fname, file_name, npacked);
    exit(1);
  }
  if (std::char_traits<char>::eof() != input_file.peek()) [[unlikely]] {
    critical("{}: {}: bytes left after {} doubles", fname, file_name, npacked);
    exit(1);
  }
  matrix table(npacked, 3);
  size_t r = 0;
  for (int i=0; i<n; i++) {
    for (int j=i; j<n; j++) {
      table(r,0) = i;
      table(r,1) = j;
      table(r,2) = packed[r];
      r++;
    }
  }
  return table;
}

// ---------------------------------------------------------------------------
// Load the covariance, mask and invert it, and build the squeezed copies.
//
// Accepted formats (read_table columns): 3 = (i, j, cov); 4 = (i, j,
// gauss, non-gauss) summed; 10 = legacy CosmoCov layout, cov = col 8 +
// col 9. The stored triangle is symmetrized; off-diagonal entries are
// zeroed when either index is masked.
//
// Only the diagonal sub-block of a probe may carry a covariance
// correction. Cross-correlations retain the values measured in the file.
// ---------------------------------------------------------------------------
void IP::set_inv_cov(const std::string& cov_filename)
{
  static constexpr std::string_view fname = "IP::set_inv_cov"sv;
  const int ndata = get_ndata();
  const int retained = get_ndata_sqzd();
  matrix table = is_npy_file(cov_filename) ?
    read_npy_packed_upper_cov(cov_filename, ndata) :
    read_table(cov_filename);

  // --- 1. COLUMNS OF THE FILE FORMAT ---

  const int ncols = static_cast<int>(table.n_cols);
  int col_a = -1;  // covariance = table(r, col_a) [+ table(r, col_b)]
  int col_b = -1;
  switch (ncols)
  {
    case 3:
    {
      col_a = 2;
      break;
    }
    case 4:
    {
      col_a = 2;
      col_b = 3;
      break;
    }
    case 10:
    {
      col_a = 8;
      col_b = 9;
      break;
    }
    default:
    {
      critical("{}: invalid format for cov file = {}", fname, cov_filename);
      exit(1);
    }
  }

  // --- 2. FULL MASKED MATRIX ---

  this->cov_masked_.zeros(ndata, ndata);
  for (arma::uword r=0; r<table.n_rows; r++) {
    const double raw_j = table(r,0);
    const double raw_k = table(r,1);
    if (!std::isfinite(raw_j) || !std::isfinite(raw_k) ||
        raw_j < 0.0 || raw_k < 0.0 ||
        raw_j >= ndata || raw_k >= ndata ||
        std::trunc(raw_j) != raw_j || std::trunc(raw_k) != raw_k) [[unlikely]] {
      critical("{}: cov file {} row {}: index ({}, {}) outside [0, {})",
        fname, cov_filename, r, raw_j, raw_k, ndata);
      exit(1);
    }
    const int j = static_cast<int>(raw_j);
    const int k = static_cast<int>(raw_k);
    double value = table(r, col_a);
    if (!std::isfinite(value) ||
        (col_b >= 0 && !std::isfinite(table(r, col_b)))) [[unlikely]] {
      critical("{}: cov file {} row {} has non-finite entry",
        fname, cov_filename, r);
      exit(1);
    }
    if (col_b >= 0) {
      value += table(r, col_b);
    }
    if (!std::isfinite(value)) [[unlikely]] {
      critical("{}: cov file {} row {} has non-finite sum",
        fname, cov_filename, r);
      exit(1);
    }
    if (j == k) {
      this->cov_masked_(j,k) = value;
    }
    else {
      const double masked = value*this->mask_(j)*this->mask_(k);
      this->cov_masked_(j,k) = masked;
      this->cov_masked_(k,j) = masked;
    }
  }

  table.reset();
  for (const auto& block : layout_.blocks) {
    const int end = block.offset + block.size;
    if (block.cov_divisor != 1.0) {
      for (int j=block.offset; j<end; j++) {
        for (int i=block.offset; i<end; i++) {
          cov_masked_(i,j) /= block.cov_divisor;
        }
      }
    }
    for (int i=block.offset; i<end; i++) {
      const double variance = cov_masked_(i,i);
      if (variance > 0.0 && std::isfinite(variance)) {
        continue;
      }
      const auto& zeros = block.forced_zero_indices;
      if (variance == 0.0 &&
          std::find(zeros.begin(), zeros.end(), i - block.offset) != zeros.end()) {
        continue;
      }
      critical("{}: non-positive variance {} at entry {} of {}",
        fname, variance, i, cov_filename);
      exit(1);
    }
  }

  // Equilibrate in dimensionless correlation units. Check the Cholesky
  // factorization and solve residual with the BLAS team pinned to one.
  const matrix kept_covariance = get_cov_masked_sqzd();
  set_blas_single_threaded();
  {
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
  // every pivot is positive exactly when R is positive definite, so a
  // successful factorization proves positivity and a failed one stops the
  // run. Only this yes/no answer is needed: a full eigenvalue
  // decomposition would give the same answer at several times the cost.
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
  }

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

double IP::get_chi2(
    const vector& datavector,
    const DataVectorLayout& current
  ) const
{
  check_layout(current);
  const vector delta = sqzd_theory_data_vector(datavector) -
                       data_masked_.elem(kept_);
  const double chi2 = arma::dot(delta, inv_cov_masked_sqzd_*delta);
  if (!(chi2 >= 0.0) || !std::isfinite(chi2)) {
    critical("IP::get_chi2: chi2 = {} (invalid)", chi2);
    exit(1);
  }
  return chi2;
}

vector IP::expand_theory_data_vector_from_sqzd(const vector& input) const
{
  if (kept_.n_elem != input.n_elem) {
    critical("IP: invalid retained vector length");
    exit(1);
  }
  vector result(get_ndata(), arma::fill::zeros);
  result.elem(kept_) = input;
  return result;
}

vector IP::sqzd_theory_data_vector(const vector& input) const
{
  if (mask_.n_elem != input.n_elem) {
    critical("IP: invalid input data vector length");
    exit(1);
  }
  return input.elem(kept_);
}

// Shear has two angular correlation functions in real space, but just
// the EE spectrum in Fourier space. Disabled blocks keep their lengths.
void append_3x2pt_blocks(DataVectorLayout& layout, Space space)
{
  const bool real = Space::real == space;
  const int64_t bins = real ? Ntable.Ntheta : like.Ncl;
  layout.append("ss", (real ? 2 : 1)*bins*tomo.shear_Npowerspectra,
    like.probe[PROBE_SS]);
  layout.append("gs", bins*tomo.ggl_Npowerspectra, like.probe[PROBE_GS]);
  layout.append("gg", bins*tomo.clustering_Npowerspectra, like.probe[PROBE_GG]);
}

DataVectorLayout layout_3x2pt(Space space)
{
  DataVectorLayout layout(space, Space::real == space ?
    "init_data_real" : "init_data_fourier");
  append_3x2pt_blocks(layout, space);
  return layout;
}

// A row of each Fourier batch spans the same bands. The shear reader
// returns both modes, although the data vector stores only the E mode.
void fill_3x2pt_blocks(
    vector& dv,
    const DataVectorLayout& layout,
    Space space
  )
{
  const IP& survey = IP::get_instance();
  const bool real = Space::real == space;
  const int bins = real ? Ntable.Ntheta : like.Ncl;
  const auto& ss = layout.block("ss");
  const auto& gs = layout.block("gs");
  const auto& gg = layout.block("gg");
  if (ss.enabled && ss.size > 0) {
    const int pairs = tomo.shear_Npowerspectra;
    if (real) {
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

// A prediction supplied by an emulator already has the full length.
// Apply the angular point-mass correction before calibrating the source
// shear. Only the shear-shear block has two factors of (1+m).
void calibrate_3x2pt_blocks(
    vector& dv,
    const DataVectorLayout& layout,
    bool point_mass
  )
{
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
  if (gs.enabled && gs.size > 0) {
    vector theta;
    if (real && point_mass) {
      theta = compute_binning_real_space();
    }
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
  if (gg.enabled) {
    for (int i=gg.offset; i<gg.offset + gg.size; i++) {
      if (!survey.get_mask(i)) {
        dv(i) = 0.0;
      }
    }
  }
}

vector compute_3x2pt(Space space)
{
  const auto layout = layout_3x2pt(space);
  vector dv = IP::get_instance().prediction(layout);
  fill_3x2pt_blocks(dv, layout, space);
  calibrate_3x2pt_blocks(dv, layout);
  return dv;
}


matrix compute_baryon_pcas(vector (*predict)())
{
  using spdlog::debug; using spdlog::info;
  using matrix = arma::Mat<double>; using vector = arma::Col<double>;
  static constexpr std::string_view fname = "compute_baryon_pcas"sv;
  IP& ip = IP::get_instance();
  const int ndata = ip.get_ndata();
  const int ndata_sqzd = ip.get_ndata_sqzd();
  BaryonScenario& bs = BaryonScenario::get_instance();
  const int nscenarios = bs.nscenarios();

  // Compute Cholesky Decomposition of the Covariance Matrix --------------
  // The factorization runs on one thread (ScopedSerialAlgebra: the
  // OpenMP OpenBLAS resizes its team on every call outside a parallel
  // region, and threaded factorizations have produced wrong results);
  // the scope closes before the scenario loop below, whose data-vector
  // evaluations keep the full CosmoLike team.
  debug("{}: Cholesky Decomposition of the cov Matrix begins", fname);
  matrix L, inv_L;
  {
    [[maybe_unused]] const ScopedSerialAlgebra serial_algebra;
    L = arma::chol(ip.get_cov_masked_sqzd(), "lower");
    inv_L = arma::inv(L);
  }
  debug("{}: Cholesky Decomposition of the cov Matrix ends", fname);

  // Compute Dark Matter data vector --------------------------------------
  debug("{}: Comp. DM only data vector begins", fname);
  cosmology.random = RandomNumber::get_instance().get(); // clear cosmolike cache
  reset_bary_struct(); // make sure there is no baryon contamination
  vector dv_dm = ip.sqzd_theory_data_vector(predict());
  debug("{}: Comp. DM only data vector ends", fname);
  // Compute data vector for all Baryon scenarios -------------------------
  matrix D = matrix(ndata_sqzd, nscenarios);
  for (int i=0; i<nscenarios; i++) {
    debug("{}: comp. dv w/ scenario {} begins", fname, bs.get_scenario(i));
    cosmology.random = RandomNumber::get_instance().get(); // clear cosmolike cache
    if (bs.is_allsims_file_set()) {// new api
      init_baryons_contamination(bs.get_scenario(i), bs.get_allsims_file());
    } else { // old api
      init_baryons_contamination(bs.get_scenario(i));
    }
    vector dv = ip.sqzd_theory_data_vector(predict());
    D.col(i) = dv - dv_dm;
    debug("{}: comp. dv w/ scenario {} ends", fname, bs.get_scenario(i));
  }
  reset_bary_struct();
  cosmology.random = RandomNumber::get_instance().get();  // clear cosmolike cache

  // weight the diff matrix by inv_L; then SVD ----------------------------
  // one thread again for the decomposition and the dense products
  matrix U, V, PC;
  vector s;
  {
    [[maybe_unused]] const ScopedSerialAlgebra serial_algebra;
    arma::svd(U, s, V, inv_L * D);

    // compute PCs --------------------------------------------------------
    PC = L * U;
  }

  // Expand the number of dims --------------------------------------------
  matrix R = matrix(ndata, nscenarios);
  for (int i=0; i<nscenarios; i++) {
    R.col(i) = ip.expand_theory_data_vector_from_sqzd(PC.col(i));
  }
  return R;
}

// The auto-spectrum uses measured band powers when supplied. Its
// covariance correction applies only within that block.
void append_cmb_blocks(DataVectorLayout& layout, Space space)
{
  const int64_t bins = Space::real == space ? Ntable.Ntheta : like.Ncl;
  const auto& bands = IPCMB::get_instance();
  const bool binned = 1 == bands.is_kk_bandpower();
  layout.append("gk", bins*redshift.clustering_nbin, like.probe[PROBE_GK]);
  layout.append("ks", bins*redshift.shear_nbin, like.probe[PROBE_KS]);
  layout.append("kk", binned ? bands.get_nbins_kk_bandpower() : like.Ncl,
    like.probe[PROBE_KK], {}, binned ? bands.get_alpha_Hartlap_cov_kkkk() : 1.);
}

void fill_cmb_blocks(
    vector& dv,
    const DataVectorLayout& layout,
    Space space
  )
{
  const IP& survey = IP::get_instance();
  const auto& gk = layout.block("gk");
  const auto& ks = layout.block("ks");
  const auto& kk = layout.block("kk");
  if (space != Space::real) {
    critical("CMB cross-correlations require angular bins");
    exit(1);
  }
  if (gk.enabled) {
    for (int nz=0; nz<redshift.clustering_nbin; nz++) {
      for (int i=0; i<Ntable.Ntheta; i++) {
        const int index = gk.offset + Ntable.Ntheta*nz + i;
        if (survey.get_mask(index)) {
          dv(index) = w_gk_tomo(i, nz, 1);
        }
      }
    }
  }
  if (ks.enabled) {
    for (int nz=0; nz<redshift.shear_nbin; nz++) {
      for (int i=0; i<Ntable.Ntheta; i++) {
        const int index = ks.offset + Ntable.Ntheta*nz + i;
        if (survey.get_mask(index)) {
          dv(index) = w_ks_tomo(i, nz, 1);
        }
      }
    }
  }
  if (!kk.enabled) {
    return;
  }
  IPCMB& bands = IPCMB::get_instance();
  if (0 == bands.is_kk_bandpower()) {
    for (int i=0; i<like.Ncl; i++) {
      const int index = kk.offset + i;
      if (survey.get_mask(index)) {
        const double ell = like.ell[i];
        dv(index) = (ell <= limits.LMIN_tab) ?
          C_kk_limber_nointerp(ell, 0) : C_kk_limber(ell);
      }
    }
    return;
  }

  // Sum in increasing multipole order before subtracting the offset.
  const int low = bands.get_lmin_kk_bandpower();
  const int high = bands.get_lmax_kk_bandpower();
  for (int ell=low; ell<=high; ell++) {
    const double power = (ell <= limits.LMIN_tab) ?
      C_kk_limber_nointerp(ell, 0) : C_kk_limber(ell);
    for (int j=0; j<kk.size; j++) {
      const int index = kk.offset + j;
      if (survey.get_mask(index)) {
        dv(index) += power*bands.get_kk_binning_matrix(j, ell-low);
      }
    }
  }
  for (int j=0; j<kk.size; j++) {
    const int index = kk.offset + j;
    if (survey.get_mask(index)) {
      dv(index) -= bands.get_kk_theory_offset(j);
    }
  }
}

void calibrate_cmb_blocks(vector& dv, const DataVectorLayout& layout)
{
  const IP& survey = IP::get_instance();
  for (const auto& name : {"gk", "ks", "kk"}) {
    const auto& block = layout.block(name);
    if (!block.enabled) {
      continue;
    }
    for (int i=0; i<block.size; i++) {
      const int index = block.offset + i;
      if (!survey.get_mask(index)) {
        dv(index) = 0.;
      }
      else if (block.name == "ks") {
        dv(index) *= 1.0 + nuisance.shear_calibration_m[i/Ntable.Ntheta];
      }
    }
  }
}

// Class IPCMB MEMBER FUNCTIONS
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Load the HealPix window applied to the w_xk real-space cross
// correlation: cmb.healpixwin[l] = column 1 of the file,
// cmb.healpixwin_ncls = row count. Sets is_wxk_healpix_window_set_.
//
// Parameters:
//   healpixwin_filename - table whose column 1 is the window (row = l)
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void IPCMB::set_wxk_healpix_window(std::string healpixwin_filename) {
  static constexpr std::string_view fname = "IPCMB::set_wxk_healpix_window"sv;
  debug("{}: {}", fname, errbegins);
  matrix table = read_table(healpixwin_filename);
  this->params_->healpixwin_ncls = static_cast<int>(table.n_rows);
  if (this->params_->healpixwin != NULL) {
    free(this->params_->healpixwin);
  }
  this->params_->healpixwin = (double*) malloc1d(this->params_->healpixwin_ncls);
  for (int i=0; i<this->params_->healpixwin_ncls; i++) {
    this->params_->healpixwin[i] = static_cast<double>(table(i,1));
  }
  this->is_wxk_healpix_window_set_ = true;
  debug("{}: {}", fname, errends);
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Load the kk bandpower binning matrix, nbins x (lmax - lmin + 1), into
// cmb.binning_matrix_kk. Requires set_kk_binning_bandpower first (sizes
// and the bandpower flag), else critical() + exit(1). Sets
// is_kk_binning_matrix_set_.
//
// Parameters:
//   binned_matrix_filename - file with the nbins x (lmax - lmin + 1) matrix
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void IPCMB::set_kk_binning_mat(std::string binned_matrix_filename)
{
  static constexpr std::string_view fname = "IPCMB::set_kk_binning_mat"sv;
  debug("{}: {}", fname, errbegins);
  if(!this->is_kk_bandpower_) [[unlikely]] {
    critical(erroric0, fname, "is_kk_bandpower"); exit(1);
  }
  matrix table = read_table(binned_matrix_filename);

  const int nbp  = this->get_nbins_kk_bandpower();
  const int lmax = this->get_lmax_kk_bandpower();
  const int lmin = this->get_lmin_kk_bandpower();
  const int ncl  = lmax - lmin + 1;
  
  if (this->params_->binning_matrix_kk != NULL) {
    free(this->params_->binning_matrix_kk);
  }
  this->params_->binning_matrix_kk = (double**) malloc2d(nbp, ncl);
    
  #pragma omp parallel for schedule(static)
  for (int i=0; i<nbp; i++) {
    for (int j=0; j<ncl; j++) {
      this->params_->binning_matrix_kk[i][j] = table(i,j);
    }
  }
  debug("{}: kk binning matrix has {} x {} elements", fname, nbp, ncl);
  debug("{}: {}", fname, errends);
  this->is_kk_binning_matrix_set_ = true;
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Load the per-band kk theory offsets (column 0 of the file), or zeros
// when the filename is empty. Requires set_kk_binning_bandpower first,
// else critical() + exit(1). Sets is_kk_offset_set_.
//
// Parameters:
//   theory_offset_filename - column-0 offsets file; "" installs zeros
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void IPCMB::set_kk_theory_offset(std::string theory_offset_filename)
{
  static constexpr std::string_view fname = "IPCMB::set_kk_theory_offset"sv;
  debug("{}: {}", fname, errbegins);
  if(!this->is_kk_bandpower_) [[unlikely]] {
    critical(erroric0, fname, "is_kk_bandpower"); exit(1);
  }
  const int nbp = this->get_nbins_kk_bandpower();
  if (this->params_->theory_offset_kk != NULL) {
    free(this->params_->theory_offset_kk);
  }
  this->params_->theory_offset_kk = (double*) malloc1d(nbp);

  if (!theory_offset_filename.empty()) {
    matrix table = read_table(theory_offset_filename);
    for (int i=0; i<nbp; i++) {
      this->params_->theory_offset_kk[i] = static_cast<double>(table(i,0));
    }
  }
  else {
    for (int i=0; i<nbp; i++) {
      this->params_->theory_offset_kk[i] = 0.0;
    }
  }
  debug("{}: CMB theory offset has {} elements", fname, nbp);
  debug("{}: {}", fname, errends);
  this->is_kk_offset_set_ = true;
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Declare the kk bandpower compression: cmb.nbp_kk bands over multipoles
// [lmin, lmax], and raise the is_kk_bandpower_ flag that gates the other
// kk setters and the Hartlap scaling in IP::set_inv_cov.
//
// Validation: nb, lmin, lmax > 0, else critical() + exit(1).
//
// Parameters:
//   nb   - number of kk band powers (cmb.nbp_kk)
//   lmin - lowest multipole entering the bands (cmb.lbp_kk[RANGE_MIN])
//   lmax - highest multipole entering the bands (cmb.lbp_kk[RANGE_MAX])
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void IPCMB::set_kk_binning_bandpower (
    const int nb,
    const int lmin,
    const int lmax
  )
{
  static constexpr std::string_view fname = "IPCMB::set_kk_binning_bandpower"sv;
  debug("{}: {}", fname, errbegins);
  if (!(nb > 0)) [[unlikely]] {
    critical(errorns2, fname, "nbins", nb); exit(1);
  }
  if (!(lmin > 0)) [[unlikely]] {
    critical(errorns2, fname, "lmin", lmin); exit(1);
  }
  if (!(lmax > 0)) [[unlikely]] {
    critical(errorns2, fname, "lmax", lmax); exit(1);
  }
  debug(debugsel, fname, "nbins", nb);
  debug(debugsel, fname, "lmin", lmin);
  debug(debugsel, fname, "lmax", lmax);
  this->is_kk_bandpower_ = 1;
  this->params_->nbp_kk  = nb;
  this->params_->lbp_kk[RANGE_MIN] = lmin;
  this->params_->lbp_kk[RANGE_MAX] = lmax;
  debug("{}: {}", fname, errends);
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// Class PointMass MEMBER FUNCTIONS
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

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
// Parameters:
//   zl    - lens tomographic bin
//   zs    - source tomographic bin
//   theta - angular scale (rad)
//
// Returns:
//   the point-mass gamma_t contribution for the (zl, zs) pair at theta
// ---------------------------------------------------------------------------
double PointMass::get_pm(
    const int zl,
    const int zs,
    const double theta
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
  constexpr double Goverc2 = 1.6e-23;
  const double a_lens = 1.0/(1.0 + zmean(zl));
  const double chi_lens = chi(a_lens);
  debug("{}: {}", fname, errends);
  return 4*M_PI*Goverc2*this->pm_[zl]*1.e+13*
    g_tomo(a_lens, zs)/(theta*theta)/(chi_lens*a_lens*a_lens*a_lens);
  
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// BaryonScenario MEMBER FUNCTIONS
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Register the baryon scenarios entering the PCA from one delimited string
// (separators: "/", space, tab). Each token is normalized by
// get_baryon_sim_name_and_tag and stored as "name-tag"; writes nscenarios_
// and sets is_scenarios_set_.
//
// Validation: an empty string is critical() + exit(1).
//
// Parameters:
//   scenarios - delimited scenario list (separators "/", space, tab)
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void BaryonScenario::set_scenarios(std::string scenarios)
{
  static constexpr std::string_view fname = "BaryonScenario::set_scenarios"sv;
  debug("{}: {}", fname, errbegins);
  std::vector<std::string> lines;
  lines.reserve(50);
  boost::trim_if(scenarios, boost::is_any_of("\t "));
  boost::trim_if(scenarios, boost::is_any_of("\n"));
  if (scenarios.empty()) [[unlikely]] {
    critical("{}: invalid string input (empty)", fname); exit(1);
  }

  debug("{}: Selecting baryon scenarios for PCA", fname);

  boost::split(lines,scenarios,boost::is_any_of("/ \t"),boost::token_compress_on);
  int nscenarios = 0;
  for (auto it=lines.begin(); it != lines.end(); ++it) {
    auto [name, tag] = get_baryon_sim_name_and_tag(*it);
    this->scenarios_[nscenarios++] = name + "-" + std::to_string(tag);
  }
  this->nscenarios_ = nscenarios;
  this->is_scenarios_set_ = true;
  debug("{}: {} scenarios are registered", fname, this->nscenarios_);
  debug("{}: Registering baryon scenarios for PCA done!", fname);
  debug("{}: {}", fname, errends);
}

// ---------------------------------------------------------------------------
// Overload that also records the scenario library file (set_sims_file) and
// expands range tokens: "root-a-b" (two dashes) registers root-min(a,b)
// through root-(max(a,b) - 1), the upper tag exclusive. Single-tag tokens
// behave as in the one-argument overload.
//
// Parameters:
//   data_sims - scenario library file recorded via set_sims_file
//   scenarios - delimited scenario list; "root-a-b" expands a tag range
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void BaryonScenario::set_scenarios(std::string data_sims, std::string scenarios)
{
  static constexpr std::string_view fname = "BaryonScenario::set_scenarios"sv;
  debug("{}: {}", fname, errbegins);
  this->set_sims_file(data_sims);
  std::vector<std::string> lines;
  lines.reserve(50);
  boost::trim_if(scenarios, boost::is_any_of("\t "));
  boost::trim_if(scenarios, boost::is_any_of("\n"));
  if (scenarios.empty()) [[unlikely]] {
    critical("{}: invalid string input (empty)", fname);
    exit(1);
  }

  debug("{}: Selecting baryon scenarios for PCA", fname);

  boost::split(lines,scenarios,boost::is_any_of("/ \t"),boost::token_compress_on);

  int nscenarios = 0;
  for (auto it=lines.begin(); it != lines.end(); ++it)  {
    // check if the name contains 2 dashes (range) begins ----------------------
    std::vector<int> tags;
    std::string root = *it;
    size_t count = 0;
    size_t pos = 0; 
    while ((pos = root.rfind("-")) != std::string::npos) {
      const int tag = boost::lexical_cast<int>(root.substr(pos+1));
      tags.push_back(tag);
      root = root.substr(0, pos);
      count++;
    }
    // check if the name contains 2 dashes (range) ends ------------------------
    if (2 == count) {
      const int a = std::min(tags[0], tags[1]);
      const int b = std::max(tags[0], tags[1]);
      for (int i=a; i<b; i++) {
        std::string sim = root + "-" + std::to_string(i);
        auto [name, tag] = get_baryon_sim_name_and_tag(sim);
        this->scenarios_[nscenarios++] = name + "-" + std::to_string(tag);
      }
    } 
    else {
      auto [name, tag] = get_baryon_sim_name_and_tag(*it);
      this->scenarios_[nscenarios++] = name + "-" + std::to_string(tag);
    }
  } 
  this->nscenarios_ = nscenarios;
  this->is_scenarios_set_ = true;
  debug("{}: {} scenarios are registered", fname, this->nscenarios_);
  debug("{}: Registering baryon scenarios for PCA done!", fname);
  debug("{}: {}", fname, errends);
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

} // end namespace cosmolike_interface

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
