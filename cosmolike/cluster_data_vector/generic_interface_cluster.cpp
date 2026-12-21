#include "cosmolike/cluster_data_vector/generic_interface_cluster.hpp"
#include "cosmolike/generic_interface.hpp"
#include "cosmolike/cluster_data_vector/redshift_spline_cluster.h"
#include "cosmolike/cluster_data_vector/halo_cluster.h"
#include "cosmolike/cluster_data_vector/cosmo2D_cluster.h"
#include <algorithm>
#include <cmath>
#include <pybind11/numpy.h>
#include <cstdlib>
#include <cstring>
#include <string_view>
#include <unordered_map>
#include <array>
#include <vector>
// std::literals gives the "..."sv suffix: a std::string_view that points
// into the literal itself, which has static storage (no copy, no allocation).
// [[unlikely]] (C++20) tells the compiler a branch is rare, so it can move
// the error path out of the hot code; results do not change.
using namespace std::literals;

// boost library
#include <boost/algorithm/string.hpp>

// std::isfinite: -ffast-math (through -ffinite-math-only) optimizes the
// check away at run time, so the NaN guards below need builds without
// it; see stackoverflow.com/a/47703550/2472169

static constexpr std::string_view errnance2_cluster =
  "{}: Nonfinite value at index {} ({})."sv;

using vector = arma::Col<double>;
using matrix = arma::Mat<double>;
using spdlog::info;
using spdlog::debug;
using spdlog::critical;

namespace cosmolike_interface
{

// cluster_array::ensure returns a float64 column-major (f_style) array:
// the input's own data when it already qualifies, else a converted copy
// (forcecast allows a lossy dtype cast). On failure it returns a null
// array and clears the Python error, so !values detects it.
//
// The bytes are copied into an owning Armadillo array, even when the input
// was already contiguous, so the result does not depend on values or the
// input. Cast to the base class pybind11::array, data() is a const void*:
// memcpy then handles unaligned inputs without dereferencing a double*.
using cluster_array = pybind11::array_t<double,
  pybind11::array::f_style | pybind11::array::forcecast>;

arma::Col<double> cluster_column(const pybind11::object& input)
{
  const cluster_array values = cluster_array::ensure(input);
  if (!values || (1 != values.ndim() &&
                  !(2 == values.ndim() && 1 == values.shape(1)))) {
    throw pybind11::value_error("Expected a vector or a single column");
  }
  arma::Col<double> result(values.size());
  if (result.n_elem) {
    std::memcpy(result.memptr(),
      static_cast<const pybind11::array&>(values).data(), values.nbytes());
  }
  return result;
}

arma::Mat<double> cluster_matrix(const pybind11::object& input)
{
  const cluster_array values = cluster_array::ensure(input);
  if (!values || (2 != values.ndim() && 1 != values.ndim())) {
    throw pybind11::value_error("Expected a cluster table");
  }
  const pybind11::ssize_t columns = 1 == values.ndim() ? 1 : values.shape(1);
  arma::Mat<double> result(values.shape(0), columns);
  if (result.n_elem) {
    std::memcpy(result.memptr(),
      static_cast<const pybind11::array&>(values).data(), values.nbytes());
  }
  return result;
}

// ============================================================================
// [SECTION] INTERFACE STATE AND PRIVATE HELPERS
// ============================================================================

// Limber switches of w_cc and w_cg. They are interface choices, not model
// parameters, so they live here and not in the frozen `cluster` struct.
static int cluster_adopt_limber_cc = 1;
static int cluster_adopt_limber_cg = 1;

// Lowest redshift of the selection-kernel table (set_lens_sample: z = 0
// would put a cluster at chi = 0).
static constexpr double cluster_zdist_zmin_floor = 1.0e-5;

// (1 + z_piv) of the redshift factor of the Y6 selection bias,
// ((1 + zbar)/1.45)^s3 (lighthouse SELECTIONB; the paper fixes s3 = 0).
static constexpr double cluster_selection_pivot_1pz = 1.45;

// Stencils of the Y transform need five theta bins (the one-sided rows).
static constexpr int ytransform_min_ntheta = 5;


// Number of richness pairs (nl1 <= nl2) of the w_cc block.
static int cluster_richness_npairs()
{
  return cluster.richness_nbin * (cluster.richness_nbin + 1) / 2;
}


// 1 when any cluster probe is on.
static int any_cluster_probe()
{
  if (cluster.probe[CLUSTER_PROBE_N] || cluster.probe[CLUSTER_PROBE_CS] ||
      cluster.probe[CLUSTER_PROBE_CC] || cluster.probe[CLUSTER_PROBE_CG]) {
    return 1;
  }
  return 0;
}


// ---------------------------------------------------------------------------
// Build the pair maps of redshift_spline_cluster.c here, single-threaded,
// and never inside an OpenMP region of a C function: two threads that
// trigger the lazy build together would race on the shared pairs_ maps.
//
// The maps own the pair counts: their builder rebuilds on a new
// cluster.random_pairs or on any bin-count change (cluster, source, lens,
// richness) and writes cluster.cs/cg/cc_npowerspectra. So every reader of
// those counts calls this first.
//
// Update directly so an empty map replaces pair counts left from the
// earlier bin layout without asking for pair zero, which no longer
// exists after the change.
// ---------------------------------------------------------------------------
void warmup_cluster_pair_maps()
{
  cluster_pair_maps_update();
}


// ---------------------------------------------------------------------------
// Consistency of the cluster setters, checked (single-threaded) before the
// data files are read and before any theory vector is computed; it also
// brings the pair maps and their counts up to date.
// ---------------------------------------------------------------------------
void check_cluster_state(std::string_view fname)
{
  if (0 == any_cluster_probe()) {
    return;
  }

  // The bins that size every cluster block.
  if (!(cluster.zdist_nbin > 0) || NULL == cluster.zdist_table) [[unlikely]] {
    critical(missing_initialization, fname,
        "cluster selection kernels (set_cluster_zdist)");
    exit(1);
  }
  if (!(cluster.richness_nbin > 0)) [[unlikely]] {
    critical(missing_initialization, fname,
        "richness bins (init_cluster_richness_bins)");
    exit(1);
  }

  // The pair counts exist only after the maps are built. Then the needs of
  // single probes: a lens bin for w_cg, enough angles for the Y transform.
  warmup_cluster_pair_maps();
  if (1 == cluster.probe[CLUSTER_PROBE_CG] &&
      0 == cluster.cg_npowerspectra) [[unlikely]] {
    critical("{}: w_cg is on but no cluster bin has a lens bin (call "
      "init_cluster_pairs after set_cluster_zdist)", fname);
    exit(1);
  }
  if (1 == cluster.probe[CLUSTER_PROBE_CS] && 1 == cluster.ytransform &&
      Ntable.Ntheta < ytransform_min_ntheta) [[unlikely]] {
    critical("{}: the Y transform needs Ntheta >= {} (Ntheta = {})",
      fname, ytransform_min_ntheta, Ntable.Ntheta);
    exit(1);
  }
}


// ---------------------------------------------------------------------------
// Per-probe quadrature factors of the cluster blocks (cg, cc, cs, N).
//
// It sets them without drawing a cache key. A combined init_accuracy_boost
// binding calls it with the other apply_* setters and then draws
// Ntable.random once, at the end of the binding.
//
// Validation: every factor finite and positive, else critical() + exit(1).
// ---------------------------------------------------------------------------
void apply_cluster_accuracy_boost(
    const double integration_accuracy_cg, // cluster-galaxy quadrature factor
    const double integration_accuracy_cc, // cluster-cluster quadrature factor
    const double integration_accuracy_cs, // cluster-shear quadrature factor
    const double integration_accuracy_n   // cluster-count quadrature factor
  )
{
  static constexpr std::string_view fname = "init_accuracy_boost_cluster"sv;
  const std::pair<std::string_view, double> factors[] = {
    {"integration_accuracy_cg"sv, integration_accuracy_cg},
    {"integration_accuracy_cc"sv, integration_accuracy_cc},
    {"integration_accuracy_cs"sv, integration_accuracy_cs},
    {"integration_accuracy_n"sv, integration_accuracy_n},
  };
  // Structured binding: name and factor are .first and .second of each
  // pair, bound by const reference (no copy).
  for (const auto& [name, factor] : factors) {
    if (!std::isfinite(factor) || factor <= 0.0) {
      critical("{}: {} = {} must be finite and positive", fname, name, factor);
      exit(1);
    }
  }

  cluster.integration_accuracy_cg = integration_accuracy_cg;
  cluster.integration_accuracy_cc = integration_accuracy_cc;
  cluster.integration_accuracy_cs = integration_accuracy_cs;
  cluster.integration_accuracy_n = integration_accuracy_n;
}

// Standalone form: the same factors, then a new Ntable.random, so every
// table keyed on it refills.
void init_accuracy_boost_cluster(
    const double integration_accuracy_cg, // cluster-galaxy quadrature factor
    const double integration_accuracy_cc, // cluster-cluster quadrature factor
    const double integration_accuracy_cs, // cluster-shear quadrature factor
    const double integration_accuracy_n   // cluster-count quadrature factor
  )
{
  apply_cluster_accuracy_boost(
      integration_accuracy_cg, integration_accuracy_cc,
      integration_accuracy_cs, integration_accuracy_n);
  Ntable.random = RandomNumber::get_instance().get();
}

// ============================================================================
// [SECTION] INIT AND SET FUNCTIONS
// ============================================================================

// ---------------------------------------------------------------------------
// Reset the cluster state to the defaults of structs_cluster.c.
//
// Draw fresh keys even for the default survey area. Each cluster
// project calls this reset after the core initial_setup.
// Reset the measurement and Limber switches along with the model.
// ---------------------------------------------------------------------------
void reset_cluster()
{
  static constexpr std::string_view fname = "reset_cluster"sv;
  debug("{}: {}", fname, errbegins);

  reset_cluster_struct();

  RandomNumber& random = RandomNumber::get_instance();
  cluster.random_model     = random.get();
  cluster.random_zdist     = random.get();
  cluster.random_mor       = random.get();
  cluster.random_selection = random.get();
  cluster.random_pairs     = random.get();
  cluster.random_area      = random.get();

  if (IP::get_instance().layout().init_name == "init_data_cluster") {
    IP::get_instance().reset();
  }

  cluster_adopt_limber_cc = 1;
  cluster_adopt_limber_cg = 1;

  Ntable.random = RandomNumber::get_instance().get();
  debug("{}: {}", fname, errends);
}


// ---------------------------------------------------------------------------
// Probe combination by name. Flags in the cluster_block order
// (ss, gs, gg, cg, N, cc, cs). The CMB-lensing probes (gk, ks, kk) are
// always off: they have no slot in the joint vector.
//
//   4x2pt_N = CL+GC of arXiv 2503.13631: gg + cg + N + cc + cs
//   6x2pt_N = CL+3x2pt: every block
//   n, n_cc, n_cs, cs, cc, cg: subsets for validation runs and tests
//   3x2pt   = the joint layout with every cluster probe off
// ---------------------------------------------------------------------------
void init_probes_cluster(std::string possible_probes)
{
  static constexpr std::string_view fname = "init_probes_cluster"sv;
  debug("{}: {}", fname, errbegins);

  using flags_t = arma::Col<int>::fixed<cluster_block::count>;
  static const std::unordered_map<std::string, flags_t> probe_map = {
      //                          ss gs gg cg  N cc cs
      { "4x2pt_n",  flags_t{{ 0, 0, 1, 1, 1, 1, 1 }} },
      { "6x2pt_n",  flags_t{{ 1, 1, 1, 1, 1, 1, 1 }} },
      { "n",        flags_t{{ 0, 0, 0, 0, 1, 0, 0 }} },
      { "n_cc",     flags_t{{ 0, 0, 0, 0, 1, 1, 0 }} },
      { "n_cs",     flags_t{{ 0, 0, 0, 0, 1, 0, 1 }} },
      { "cs",       flags_t{{ 0, 0, 0, 0, 0, 0, 1 }} },
      { "cc",       flags_t{{ 0, 0, 0, 0, 0, 1, 0 }} },
      { "cg",       flags_t{{ 0, 0, 0, 1, 0, 0, 0 }} },
      { "3x2pt",    flags_t{{ 1, 1, 1, 0, 0, 0, 0 }} },
    };

  boost::trim_if(possible_probes, boost::is_any_of("\t "));
  const std::string probe_key =
    boost::algorithm::to_lower_copy(possible_probes);
  const auto it = probe_map.find(probe_key);
  if (it == probe_map.end()) [[unlikely]] {
    critical(unsupported_option, fname, "possible_probes", possible_probes);
    exit(1);
  }
  const flags_t& flags = it->second;

  like.probe[0] = flags(cluster_block::ss);
  like.probe[1] = flags(cluster_block::gs);
  like.probe[2] = flags(cluster_block::gg);

  cluster.probe[CLUSTER_PROBE_CG] = flags(cluster_block::cg);
  cluster.probe[CLUSTER_PROBE_N]  = flags(cluster_block::N);
  cluster.probe[CLUSTER_PROBE_CC] = flags(cluster_block::cc);
  cluster.probe[CLUSTER_PROBE_CS] = flags(cluster_block::cs);

  debug(debugsel, fname, "possible_probes", probe_key);
  debug("{}: {}", fname, errends);
}


// ---------------------------------------------------------------------------
// The four cluster probe flags one by one (0 or 1); like.* is untouched.
// ---------------------------------------------------------------------------
void init_cluster_probes(
    const int N,  // cluster-count probe switch (0 or 1)
    const int cs, // cluster-shear probe switch (0 or 1)
    const int cc, // cluster-cluster probe switch (0 or 1)
    const int cg  // cluster-galaxy probe switch (0 or 1)
  )
{
  static constexpr std::string_view fname = "init_cluster_probes"sv;
  debug("{}: {}", fname, errbegins);

  const int flags[4] = {N, cs, cc, cg};
  const char* names[4] = {"N", "cs", "cc", "cg"};
  for (int i=0; i<4; i++) {
    if (!(0 == flags[i] || 1 == flags[i])) [[unlikely]] {
      critical(unsupported_option, fname, names[i], flags[i]);
      exit(1);
    }
  }
  cluster.probe[CLUSTER_PROBE_N]  = N;
  cluster.probe[CLUSTER_PROBE_CS] = cs;
  cluster.probe[CLUSTER_PROBE_CC] = cc;
  cluster.probe[CLUSTER_PROBE_CG] = cg;

  debug("{}: {}", fname, errends);
}


// ---------------------------------------------------------------------------
// Model choices of the cluster analysis (structs_cluster.h).
//
// Cache invalidation: draws cluster.random_model when any choice changed,
// so every cluster table keyed on it (halo_cluster.c, cosmo2D_cluster.c)
// rebuilds; unchanged input leaves the key alone.
//
// Validation: each choice within its enumeration, a finite magnification,
// else critical() + exit(1).
// ---------------------------------------------------------------------------
void init_cluster_model(
    const int mor_model,       // mass-observable relation choice
    const int kernel_mode,     // volume or abundance kernel choice
    const int selection_model, // cluster selection model choice
    const int ytransform,      // cluster y-transform switch
    const int include_ia,      // intrinsic-alignment switch
    const double magnification // cluster magnification amplitude
  )
{
  static constexpr std::string_view fname = "init_cluster_model"sv;
  debug("{}: {}", fname, errbegins);

  // Validation: the three model enumerations, then the switches.
  if (mor_model != CLUSTER_MOR_LOGNORMAL) [[unlikely]] {
    critical(unsupported_option, fname, "mor_model", mor_model);
    exit(1);
  }
  if (kernel_mode != CLUSTER_KERNEL_VOLUME &&
      kernel_mode != CLUSTER_KERNEL_ABUNDANCE) [[unlikely]] {
    critical(unsupported_option, fname, "kernel_mode", kernel_mode);
    exit(1);
  }
  if (selection_model != CLUSTER_SELECTION_NONE &&
      selection_model != CLUSTER_SELECTION_Y1 &&
      selection_model != CLUSTER_SELECTION_Y6) [[unlikely]] {
    critical(unsupported_option, fname, "selection_model", selection_model);
    exit(1);
  }

  if (!(0 == ytransform || 1 == ytransform)) [[unlikely]] {
    critical(unsupported_option, fname, "ytransform", ytransform);
    exit(1);
  }
  if (CLUSTER_IA_NONE != include_ia && CLUSTER_IA_MATCH != include_ia &&
      CLUSTER_IA_A1_ONLY != include_ia) [[unlikely]] {
    critical(unsupported_option, fname, "include_ia", include_ia);
    exit(1);
  }
  if (!std::isfinite(magnification)) [[unlikely]] {
    critical(unsupported_option, fname, "magnification", magnification);
    exit(1);
  }

  const bool changed = (cluster.mor_model != mor_model) ||
                       (cluster.kernel_mode != kernel_mode) ||
                       (cluster.selection_model != selection_model) ||
                       (cluster.ytransform != ytransform) ||
                       (cluster.include_ia != include_ia) ||
                       fdiff(cluster.magnification, magnification);

  cluster.mor_model       = mor_model;
  cluster.kernel_mode     = kernel_mode;
  cluster.selection_model = selection_model;
  cluster.ytransform      = ytransform;
  cluster.include_ia      = include_ia;
  cluster.magnification   = magnification;

  if (changed) {
    cluster.random_model = RandomNumber::get_instance().get();
  }

  debug(debugsel, fname, "mor_model", mor_model);
  debug(debugsel, fname, "kernel_mode", kernel_mode);
  debug(debugsel, fname, "selection_model", selection_model);
  debug(debugsel, fname, "ytransform", ytransform);
  debug(debugsel, fname, "include_ia", include_ia);
  debug(debugsel, fname, "magnification", magnification);
  debug("{}: {}", fname, errends);
}


// ---------------------------------------------------------------------------
// Amplitude alpha of the Tinker 2010 multiplicity in the cluster mass
// function (structs_cluster.h), one of two modes:
//   - CLUSTER_HMF_ALPHA_FIXED: 0.368 at every z (1001.3162 Table 4; the
//     DES convention and the default);
//   - CLUSTER_HMF_ALPHA_NORMALIZED: the alpha(a) of halo_model/halo.c,
//     from int b f dnu = 1.
//
// Cache invalidation: draws cluster.random_model when the mode changed, so
// the n_nl, b_nl and P1h tables (halo_cluster.c) and everything built on
// them refill; the same mode leaves the key alone.
//
// Validation: one of the two modes, else critical() + exit(1).
// ---------------------------------------------------------------------------
void init_cluster_hmf_alpha_mode(const int hmf_alpha_mode)
{
  static constexpr std::string_view fname = "init_cluster_hmf_alpha_mode"sv;
  debug("{}: {}", fname, errbegins);

  if (hmf_alpha_mode != CLUSTER_HMF_ALPHA_FIXED &&
      hmf_alpha_mode != CLUSTER_HMF_ALPHA_NORMALIZED) [[unlikely]] {
    critical(unsupported_option, fname, "hmf_alpha_mode", hmf_alpha_mode);
    exit(1);
  }

  if (cluster.hmf_alpha_mode != hmf_alpha_mode) {
    cluster.hmf_alpha_mode = hmf_alpha_mode;
    cluster.random_model = RandomNumber::get_instance().get();
  }

  debug(debugsel, fname, "hmf_alpha_mode", hmf_alpha_mode);
  debug("{}: {}", fname, errends);
}


// ---------------------------------------------------------------------------
// Limber (1) or non-Limber (0) for the w_cc and w_cg blocks.
// ---------------------------------------------------------------------------
void init_cluster_adopt_limber(
    const int adopt_limber_cc, // cluster-cluster Limber switch
    const int adopt_limber_cg  // cluster-galaxy Limber switch
  )
{
  static constexpr std::string_view fname = "init_cluster_adopt_limber"sv;
  if (!(0 == adopt_limber_cc || 1 == adopt_limber_cc)) [[unlikely]] {
    critical(unsupported_option, fname, "adopt_limber_cc", adopt_limber_cc);
    exit(1);
  }
  if (!(0 == adopt_limber_cg || 1 == adopt_limber_cg)) [[unlikely]] {
    critical(unsupported_option, fname, "adopt_limber_cg", adopt_limber_cg);
    exit(1);
  }
  cluster_adopt_limber_cc = adopt_limber_cc;
  cluster_adopt_limber_cg = adopt_limber_cg;
}


// ---------------------------------------------------------------------------
// Observed-richness bins [lambda_min(nl), lambda_max(nl)).
//
// Cache invalidation: draws cluster.random_model when any edge changed
// (the richness binning belongs to that key); a new number of bins also
// draws cluster.random_pairs (the w_cc richness-pair map).
//
// Validation: equal sizes within MAX_SIZE_ARRAYS, no NaN edge, and
// 0 < lambda_min < lambda_max (the MOR works in ln lambda).
// ---------------------------------------------------------------------------
void init_cluster_richness_bins(
    vector lambda_min, // lower richness edge of each bin
    vector lambda_max  // upper richness edge of each bin
  )
{
  static constexpr std::string_view fname = "init_cluster_richness_bins"sv;
  debug("{}: {}", fname, errbegins);

  const int nbin = static_cast<int>(lambda_min.n_elem);
  if (!(nbin > 0) || nbin > MAX_SIZE_ARRAYS) [[unlikely]] {
    critical(unsupported_count, fname, "richness nbin", nbin, MAX_SIZE_ARRAYS);
    exit(1);
  }
  if (nbin != static_cast<int>(lambda_max.n_elem)) [[unlikely]] {
    critical(size_mismatch, fname, incompatible_size, lambda_max.n_elem, nbin);
    exit(1);
  }

  // Each bin: finite edges with 0 < lambda_min < lambda_max (ln lambda).
  for (int nl=0; nl<nbin; nl++) {
    if (!std::isfinite(lambda_min(nl)) ||
        !std::isfinite(lambda_max(nl))) [[unlikely]] {
      critical(errnance2_cluster, fname, nl, missing_parameter_hint);
      exit(1);
    }
    if (!(lambda_min(nl) > 0.0) ||
        !(lambda_max(nl) > lambda_min(nl))) [[unlikely]] {
      critical("{}: richness bin {} = [{}, {}] not supported",
        fname, nl, lambda_min(nl), lambda_max(nl));
      exit(1);
    }
  }

  bool changed = (cluster.richness_nbin != nbin);
  const bool new_nbin = changed;
  for (int nl=0; nl<nbin; nl++) {
    if (fdiff(cluster.richness[RANGE_MIN][nl], lambda_min(nl)) ||
        fdiff(cluster.richness[RANGE_MAX][nl], lambda_max(nl))) {
      changed = true;
    }
    cluster.richness[RANGE_MIN][nl] = lambda_min(nl);
    cluster.richness[RANGE_MAX][nl] = lambda_max(nl);
  }
  cluster.richness_nbin = nbin;

  if (changed) {
    cluster.random_model = RandomNumber::get_instance().get();
  }
  if (new_nbin) {
    cluster.random_pairs = RandomNumber::get_instance().get();
  }
  for (int nl=0; nl<nbin; nl++) {
    debug("{}: richness bin {} = [{}, {}]", fname, nl,
      cluster.richness[RANGE_MIN][nl], cluster.richness[RANGE_MAX][nl]);
  }
  debug("{}: {}", fname, errends);
}


// ---------------------------------------------------------------------------
// Install the cluster selection kernels <phi_i|z_true> and the nominal
// z_lambda edges of each cluster redshift bin.
//
// Layout (the set_lens_sample design): cluster.zdist_table is
// (nbin + 1) x nz with <phi_i|z> in row i and the z grid in row nbin.
//
// The z column (zmid_convention, the encoding of the galaxy
// photoz_zmid_convention):
//   - CLUSTER_ZDIST_ZMID (1, the default): the value of row i belongs at
//     z_i, a sample point of the function; the stored z are the input z.
//   - CLUSTER_ZDIST_ZLOW (0): z_i is the left edge of the cell
//     [z_i, z_(i+1)) and the value belongs at its centre. The stored z
//     are (z_i + z_(i+1))/2; the last row gets z_last + (z_last -
//     z_(last-1))/2, the previous width repeated, as the galaxy readers do.
//
// The DES and lighthouse tables use CLUSTER_ZDIST_ZLOW: a Cardinal
// table's P = 0.5 crossings sit 0.005 below every nominal edge, half of
// its 0.01 cell.
//
// The stored z are computed before the change check, so an unchanged
// table under an unchanged convention never refills.
//
// Support of bin i: the zero nodes that bracket the nonzero entries of
// <phi_i|z> (the first nonzero node and the last one, each widened by one
// grid point, clamped to the table).
//
// Why the widening: the kernel is read by linear interpolation of the
// table, which ramps from the last nonzero node to the next (zero) one.
// The widening keeps that whole ramp inside the integration range, so
// the cut removes nothing of the interpolant.
//
// The widening matters for a top-hat kernel, whose ramp is the bin edge itself.
//
// No tail is truncated here. A kernel table should be exactly zero
// outside the range it means (the table generator's +- n sigma_z cut);
// otherwise the support, and with it the Limber integration range, spans
// the table.
//
// The nominal edges zbin_min/zbin_max are kept separately: the selection
// bias (zbar, eq 23) and the physical scale cuts read them, and no kernel
// table redefines them.
//
// Cache invalidation, when the table or an edge changed (fdiff):
//   - draws cluster.random_zdist;
//   - a new number of bins also draws cluster.random_pairs and clears the
//     w_cg pairing (cg_lens_bin), so init_cluster_pairs must run again
//     before the next data vector;
//   - cluster_warmup rebuilds the fine-z kernel table of
//     redshift_spline_cluster.c at the next computation, single-threaded.
//
// Validation: 0 < nbin <= MAX_SIZE_ARRAYS, at least two z rows, strictly
// increasing z >= 0, finite non-negative kernels with a positive maximum,
// finite edges with zbin_min < zbin_max, zmid_convention 0 or 1, and
// stored z (after the CLUSTER_ZDIST_ZLOW conversion) finite and strictly
// increasing.
// ---------------------------------------------------------------------------
void set_cluster_zdist(
    matrix input_table,       // redshift plus per-bin n(z) columns
    vector zbin_min,          // lower redshift edge of each cluster bin
    vector zbin_max,          // upper redshift edge of each cluster bin
    const int zmid_convention // cluster bin midpoint convention
  )
{
  static constexpr std::string_view fname = "set_cluster_zdist"sv;
  debug("{}: {}", fname, errbegins);

  // --- 1. VALIDATION ---

  const int nbin = static_cast<int>(input_table.n_cols) - 1;
  const int nz = static_cast<int>(input_table.n_rows);
  if (!(nbin > 0) || nbin > MAX_SIZE_ARRAYS) [[unlikely]] {
    critical(unsupported_count, fname, "cluster nbin", nbin, MAX_SIZE_ARRAYS);
    exit(1);
  }
  if (nz < 2) [[unlikely]] {
    critical(unsupported_option, fname, "number of z rows", nz);
    exit(1);
  }
  if (nbin != static_cast<int>(zbin_min.n_elem)) [[unlikely]] {
    critical(size_mismatch, fname, incompatible_size, zbin_min.n_elem, nbin);
    exit(1);
  }
  if (nbin != static_cast<int>(zbin_max.n_elem)) [[unlikely]] {
    critical(size_mismatch, fname, incompatible_size, zbin_max.n_elem, nbin);
    exit(1);
  }

  // Table entries: finite; z >= 0 and strictly increasing (the kernels are
  // read by interpolation on this grid); kernels >= 0 (probabilities).
  for (int i=0; i<nz; i++) {
    for (int k=0; k<nbin+1; k++) {
      if (!std::isfinite(input_table(i,k))) [[unlikely]] {
        critical("{}: non-finite entry at row {}, column {}", fname, i, k);
        exit(1);
      }
    }

    if (input_table(i,0) < 0.0) [[unlikely]] {
      critical("{}: negative redshift at row {}", fname, i);
      exit(1);
    }
    if (i > 0 && !(input_table(i,0) > input_table(i-1,0))) [[unlikely]] {
      critical("{}: z column not strictly increasing at row {}", fname, i);
      exit(1);
    }

    for (int k=0; k<nbin; k++) {
      if (input_table(i,k+1) < 0.0) [[unlikely]] {
        critical("{}: negative <phi|z> of bin {} at row {}", fname, k, i);
        exit(1);
      }
    }
  }

  // The nominal edges (read by the selection bias and the scale cuts) and
  // the meaning of the z column.
  for (int k=0; k<nbin; k++) {
    const double z_lo = zbin_min(k);
    const double z_hi = zbin_max(k);
    if (!std::isfinite(z_lo) || !std::isfinite(z_hi) ||
        z_lo < 0.0 || !(z_hi > z_lo)) [[unlikely]] {
      critical("{}: cluster z bin {} = [{}, {}] not supported",
        fname, k, z_lo, z_hi);
      exit(1);
    }
  }
  if (zmid_convention != CLUSTER_ZDIST_ZLOW &&
      zmid_convention != CLUSTER_ZDIST_ZMID) [[unlikely]] {
    critical(unsupported_option, fname, "zmid_convention", zmid_convention);
    exit(1);
  }

  // --- 2. THE STORED z: SAMPLE POINTS OR CELL CENTRES ---

  vector z_in(nz);
  for (int i=0; i<nz; i++) {
    z_in(i) = input_table(i,0);
  }
  if (CLUSTER_ZDIST_ZLOW == zmid_convention) {
    for (int i=0; i<nz-1; i++) {
      z_in(i) = input_table(i,0) +
                0.5*(input_table(i+1,0) - input_table(i,0));
    }
    z_in(nz-1) = input_table(nz-1,0) +
                 0.5*(input_table(nz-1,0) - input_table(nz-2,0));
  }
  // The stored z must keep the order of the input column: rounding in
  // the cell-centre conversion must not merge two neighbouring rows.
  for (int i=1; i<nz; i++) {
    if (!std::isfinite(z_in(i)) || !(z_in(i) > z_in(i-1))) {
      critical(
          "{}: converted z column not strictly increasing at row {}", fname, i);
      exit(1);
    }
  }

  // Reject an empty kernel before changing pair maps or replacing the table.
  for (int k=0; k<nbin; k++) {
    bool has_positive_entry = false;
    int last_positive = -1;
    for (int i=0; i<nz; i++) {
      if (input_table(i,k+1) > 0.0) {
        has_positive_entry = true;
        last_positive = i;
      }
    }
    if (!has_positive_entry) [[unlikely]] {
      critical("{}: <phi|z> of cluster bin {} has no positive entry", fname, k);
      exit(1);
    }
    const int last_widened = (last_positive < nz - 1) ?
                             last_positive + 1 : nz - 1;
    if (!(z_in(last_widened) >
          std::fmax(z_in(0), cluster_zdist_zmin_floor))) [[unlikely]] {
      critical("{}: cluster bin {} support ends at z = {} below the "
               "required lower edge", fname, k, z_in(last_widened));
      exit(1);
    }
  }

  // --- 3. DID ANYTHING CHANGE? ---

  bool changed = (cluster.zdist_nbin != nbin) ||
                 (cluster.zdist_nz != nz) ||
                 (NULL == cluster.zdist_table);

  // Same shape: compare stored z, kernel values and nominal edges by fdiff.
  if (!changed) {
    const double* z_v = cluster.zdist_table[nbin];
    for (int i=0; i<nz && !changed; i++) {
      if (fdiff(z_v[i], z_in(i))) {
        changed = true;
      }
      for (int k=0; k<nbin && !changed; k++) {
        if (fdiff(cluster.zdist_table[k][i], input_table(i,k+1))) {
          changed = true;
        }
      }
    }
    for (int k=0; k<nbin && !changed; k++) {
      const double z_lo = zbin_min(k);
      const double z_hi = zbin_max(k);
      changed = fdiff(cluster.zbin[RANGE_MIN][k], z_lo) ||
                fdiff(cluster.zbin[RANGE_MAX][k], z_hi);
    }
  }

  // Unchanged input keeps cluster.random_zdist: no table keyed on it refills.
  if (!changed) {
    debug("{}: {}", fname, errends);
    return;
  }

  // --- 4. A NEW NUMBER OF BINS INVALIDATES THE w_cg PAIRING ---

  if (cluster.zdist_nbin != nbin) {
    for (int k=0; k<MAX_SIZE_ARRAYS; k++) {
      cluster.cg_lens_bin[k] = -1;
    }
    cluster.random_pairs = RandomNumber::get_instance().get();
  }

  // --- 5. COPY THE TABLE (THE STORED z IN THE LAST ROW) ---

  if (NULL != cluster.zdist_table) {
    free(cluster.zdist_table);
  }
  cluster.zdist_table = (double**) malloc2d(nbin + 1, nz);
  cluster.zdist_nbin = nbin;
  cluster.zdist_nz = nz;

  double** tab = cluster.zdist_table;  // alias
  double* z_v = cluster.zdist_table[nbin];  // alias
  for (int i=0; i<nz; i++) {
    z_v[i] = z_in(i);
    for (int k=0; k<nbin; k++) {
      tab[k][i] = input_table(i,k+1);
    }
  }
  cluster.zdist_zall[RANGE_MIN] = fmax(z_v[0], cluster_zdist_zmin_floor);
  cluster.zdist_zall[RANGE_MAX] = z_v[nz-1];

  // --- 6. SUPPORT OF EACH KERNEL ---

  for (int k=0; k<nbin; k++) {
    int first = -1;
    int last  = -1;
    for (int i=0; i<nz; i++) {
      if (tab[k][i] > 0.0) {
        if (first < 0) {
          first = i;
        }
        last = i;
      }
    }
    // widen by one grid point: the linear interpolant ramps to zero there
    const int first_widened = (first > 0) ? first - 1 : 0;
    const int last_widened  = (last < nz - 1) ? last + 1 : nz - 1;

    cluster.zdist_z[RANGE_MIN][k] =
      fmax(z_v[first_widened], cluster.zdist_zall[RANGE_MIN]);
    cluster.zdist_z[RANGE_MAX][k] = z_v[last_widened];
    cluster.zbin[RANGE_MIN][k] = zbin_min(k);
    cluster.zbin[RANGE_MAX][k] = zbin_max(k);

    debug("{}: cluster bin {}: nominal [{}, {}], support [{}, {}]", fname, k,
      cluster.zbin[RANGE_MIN][k], cluster.zbin[RANGE_MAX][k],
      cluster.zdist_z[RANGE_MIN][k], cluster.zdist_z[RANGE_MAX][k]);
  }

  cluster.random_zdist = RandomNumber::get_instance().get();
  debug("{}: {}", fname, errends);
}


// ---------------------------------------------------------------------------
// Install the survey area of the cluster sample as a function of redshift,
// or remove it.
//
// input_table: column 0 = z, column 1 = area in deg^2, one row per z.
//
// A table with zero rows removes the current one, and the counts return
// to the constant survey.area (init_survey_parameters) at every z: the
// forecast setting.
//
// With a table, N_cluster_tomo integrates area(z), read by linear
// interpolation, and stops if a counts node falls outside the table (no
// extrapolation).
//
// Cache invalidation: draws cluster.random_area when the table changed
// (fdiff) or was removed; N_cluster_tomo refills its counts.
//
// Validation: two columns, at least two rows, strictly increasing z >= 0,
// finite areas in [0, 41253] deg^2 (the full sky) with a positive maximum.
// ---------------------------------------------------------------------------
void set_cluster_area(matrix input_table)
{
  static constexpr std::string_view fname = "set_cluster_area"sv;
  debug("{}: {}", fname, errbegins);

  const int nz = static_cast<int>(input_table.n_rows);

  // --- 1. AN EMPTY TABLE REMOVES THE CURRENT ONE ---

  if (0 == nz) {
    if (cluster.area_nz > 0) {
      free(cluster.area_table);
      cluster.area_table = NULL;
      cluster.area_nz = 0;
      cluster.random_area = RandomNumber::get_instance().get();
    }
    debug("{}: constant survey area", fname);
    debug("{}: {}", fname, errends);
    return;
  }

  // --- 2. VALIDATION ---

  static constexpr double full_sky_deg2 = 41253.0;
  if (2 != static_cast<int>(input_table.n_cols)) [[unlikely]] {
    critical("{}: expected 2 columns (z, area in deg^2), got {}",
      fname, input_table.n_cols);
    exit(1);
  }
  if (nz < 2) [[unlikely]] {
    critical(unsupported_option, fname, "number of z rows", nz);
    exit(1);
  }

  // Each row: finite; z >= 0 and strictly increasing (area(z) is read by
  // linear interpolation); an area between 0 and the full sky.
  double area_max = 0.0;
  for (int i=0; i<nz; i++) {
    const double z = input_table(i,0);
    const double area = input_table(i,1);
    if (!std::isfinite(z) || !std::isfinite(area)) [[unlikely]] {
      critical("{}: non-finite entry at row {}", fname, i);
      exit(1);
    }
    if (z < 0.0) [[unlikely]] {
      critical("{}: negative redshift at row {}", fname, i);
      exit(1);
    }
    if (i > 0 && !(z > input_table(i-1,0))) [[unlikely]] {
      critical("{}: z column not strictly increasing at row {}", fname, i);
      exit(1);
    }

    if (area < 0.0 || area > full_sky_deg2) [[unlikely]] {
      critical("{}: area {} deg^2 at row {} outside [0, {}]",
        fname, area, i, full_sky_deg2);
      exit(1);
    }
    area_max = fmax(area_max, area);
  }

  // A table of zeros would give zero expected counts in every bin.
  if (!(area_max > 0.0)) [[unlikely]] {
    critical("{}: the area table has no positive entry", fname);
    exit(1);
  }

  // --- 3. DID ANYTHING CHANGE? ---

  bool changed = (cluster.area_nz != nz) || (NULL == cluster.area_table);
  for (int i=0; i<nz && !changed; i++) {
    if (fdiff(cluster.area_table[0][i], input_table(i,0)) ||
        fdiff(cluster.area_table[1][i], input_table(i,1))) {
      changed = true;
    }
  }
  if (!changed) {
    debug("{}: {}", fname, errends);
    return;
  }

  // --- 4. COPY THE TABLE ---

  if (NULL != cluster.area_table) {
    free(cluster.area_table);
  }
  cluster.area_table = (double**) malloc2d(2, nz);
  cluster.area_nz = nz;
  for (int i=0; i<nz; i++) {
    cluster.area_table[0][i] = input_table(i,0);
    cluster.area_table[1][i] = input_table(i,1);
  }
  cluster.random_area = RandomNumber::get_instance().get();
  debug("{}: {} rows, z in [{}, {}]", fname, nz,
    cluster.area_table[0][0], cluster.area_table[0][nz-1]);
  debug("{}: {}", fname, errends);
}


// ---------------------------------------------------------------------------
// Tomographic pairs of the cluster blocks (the rules live in the pair maps
// of redshift_spline_cluster.c, which own the counts
// cluster.cs/cg/cc_npowerspectra):
//
//   cs: every (cluster bin, source bin) pair, cluster-major (lighthouse);
//       unwanted pairs are masked, not removed
//   cg: cluster bin ni with lens bin cg_lens_bin(ni); -1 = no w_cg for ni
//   cc: every cluster bin (auto z bin), all richness pairs nl1 <= nl2
//
// Cache invalidation: sets cluster.cg_lens_bin and always draws
// cluster.random_pairs (the bins can differ from a previous model in the
// same process, the init_ntomo_powerspectra rule), then builds the pair
// maps here, single-threaded, and reads the counts they wrote.
//
// Validation: cluster bins and richness bins set; one entry per cluster
// bin, each -1 or a lens bin in [0, clustering_nbin).
// ---------------------------------------------------------------------------
void init_cluster_pairs(arma::Col<int> cg_lens_bin)
{
  static constexpr std::string_view fname = "init_cluster_pairs"sv;
  debug("{}: {}", fname, errbegins);

  if (!(cluster.zdist_nbin > 0)) [[unlikely]] {
    critical(missing_initialization, fname, "cluster bins (set_cluster_zdist)");
    exit(1);
  }
  if (!(cluster.richness_nbin > 0)) [[unlikely]] {
    critical(missing_initialization, fname,
        "richness bins (init_cluster_richness_bins)");
    exit(1);
  }
  if (cluster.zdist_nbin != static_cast<int>(cg_lens_bin.n_elem)) [[unlikely]] {
    critical(size_mismatch, fname, incompatible_size,
             cg_lens_bin.n_elem, cluster.zdist_nbin);
    exit(1);
  }

  // Each entry: -1 (no w_cg for that cluster bin) or a valid lens bin.
  for (int ni=0; ni<cluster.zdist_nbin; ni++) {
    const int ng = cg_lens_bin(ni);
    if (ng < -1 || ng >= redshift.clustering_nbin) [[unlikely]] {
      critical("{}: cg_lens_bin({}) = {} not supported (lens nbin = {})",
        fname, ni, ng, redshift.clustering_nbin);
      exit(1);
    }
  }

  for (int k=0; k<MAX_SIZE_ARRAYS; k++) {
    cluster.cg_lens_bin[k] = -1;
  }
  for (int ni=0; ni<cluster.zdist_nbin; ni++) {
    cluster.cg_lens_bin[ni] = cg_lens_bin(ni);
  }

  // the maps own the pair counts: build them, then read the counts
  cluster.random_pairs = RandomNumber::get_instance().get();
  warmup_cluster_pair_maps();

  debug("{}: cluster.cs_npowerspectra = {}", fname, cluster.cs_npowerspectra);
  debug("{}: cluster.cg_npowerspectra = {}", fname, cluster.cg_npowerspectra);
  debug("{}: cluster.cc_npowerspectra = {}", fname, cluster.cc_npowerspectra);
  debug("{}: {}", fname, errends);
}


// ---------------------------------------------------------------------------
// Mass-observable relation (eqs 18-19), lighthouse order:
//   MOR = {ln lambda_0, A_lambda, sigma_int, B_lambda}
//
// Cache invalidation: draws cluster.random_mor when any value changed.
// Validation: length of the mor_model, no NaN.
// ---------------------------------------------------------------------------
void set_nuisance_cluster_mor(vector MOR)
{
  static constexpr std::string_view fname = "set_nuisance_cluster_mor"sv;
  debug("{}: {}", fname, errbegins);

  const int nmor = cluster_nmor_lognormal;  // CLUSTER_MOR_LOGNORMAL only
  if (nmor != static_cast<int>(MOR.n_elem)) [[unlikely]] {
    critical(size_mismatch, fname, incompatible_size, MOR.n_elem, nmor);
    exit(1);
  }
  int cache_update = 0;
  for (int i=0; i<nmor; i++) {
    if (!std::isfinite(MOR(i))) [[unlikely]] {
      critical(errnance2_cluster, fname, i, missing_parameter_hint);
      exit(1);
    }
  }

  // sigma_int: its square enters the MOR variance, which divides in the
  // lognormal probability, so it must be finite and positive.
  const double variance = MOR(2)*MOR(2);
  if (!(MOR(2) > 0.0) || !(variance > 0.0) ||
      !std::isfinite(variance)) [[unlikely]] {
    critical("{}: sigma_int = {} needs a finite positive variance",
      fname, MOR(2));
    exit(1);
  }

  for (int i=0; i<nmor; i++) {
    // fdiff's absolute tolerance can equate a valid small scatter to
    // the initial zero. The scatter sets a denominator, so keep it exact.
    const bool changed = (2 == i) ? cluster.mor[i] != MOR(i) :
                                    fdiff(cluster.mor[i], MOR(i));
    if (changed) {
      cache_update = 1;
      cluster.mor[i] = MOR(i);
    }
  }
  if (1 == cache_update) {
    cluster.random_mor = RandomNumber::get_instance().get();
  }
  debug("{}: {}", fname, errends);
}


// ---------------------------------------------------------------------------
// Selection-bias parameters (structs_cluster.h):
//   CLUSTER_SELECTION_Y6: {b_s1, b_s2, r_0 [comoving Mpc/h], s3}
//   CLUSTER_SELECTION_Y1: {b_s0, b_s1, b_s2, unused}
//
// Cache invalidation: draws cluster.random_selection when any value
// changed (only the Y1 bias tables read it; the Y6 factor is applied on
// the data vector at every call).
//
// Validation: four entries, no NaN; r_0 > 0 under CLUSTER_SELECTION_Y6
// (it divides theta chi(zbar) in eq 23).
// ---------------------------------------------------------------------------
void set_nuisance_cluster_selection(vector SEL)
{
  static constexpr std::string_view fname = "set_nuisance_cluster_selection"sv;
  debug("{}: {}", fname, errbegins);

  if (cluster_nselection != static_cast<int>(SEL.n_elem)) [[unlikely]] {
    critical(size_mismatch, fname, incompatible_size,
             SEL.n_elem, cluster_nselection);
    exit(1);
  }
  for (int i=0; i<cluster_nselection; i++) {
    if (!std::isfinite(SEL(i))) [[unlikely]] {
      critical(errnance2_cluster, fname, i, missing_parameter_hint);
      exit(1);
    }
  }

  // r_0 divides the comoving separation R in eq (23).
  if (CLUSTER_SELECTION_Y6 == cluster.selection_model &&
      !(SEL(2) > 0.0)) [[unlikely]] {
    critical("{}: r_0 = {} must be positive (CLUSTER_SELECTION_Y6)",
      fname, SEL(2));
    exit(1);
  }

  // Only a changed value draws a new key (read by the Y1 bias tables).
  int cache_update = 0;
  for (int i=0; i<cluster_nselection; i++) {
    if (cluster.selection[i] != SEL(i)) {
      cache_update = 1;
      cluster.selection[i] = SEL(i);
    }
  }
  if (1 == cache_update) {
    cluster.random_selection = RandomNumber::get_instance().get();
  }
  debug("{}: {}", fname, errends);
}


// ---------------------------------------------------------------------------
// Stage 1 for the cluster blocks: append cg, N, cc and cs, in this order,
// after the optical blocks ss, gs and gg. Layout rules and stages:
// DataVectorLayout in generic_interface.hpp.
//
// The joint file always reserves all four blocks, also for a probe that
// is off: a disabled block keeps its rows and IP::set_mask masks them.
//
// Sizes and flattening, with Nt = Ntable.Ntheta, NL = cluster.richness_nbin:
//
//   [ cg | N | cc | cs ]
//
//   - cg: Nt x NL x cluster.cg_npowerspectra rows, [pair][richness][theta].
//     An enabled cg also records every pair (ZC_cg(n), ZG_cg(n)) in
//     layout.bin_pairs, so a different pairing fails IP::check_layout.
//   - N: NL x cluster.zdist_nbin rows, [cluster z bin][richness].
//   - cc: Nt x cluster_richness_npairs() x cluster.cc_npowerspectra rows,
//     [cluster z bin][richness pair][theta].
//   - cs: Nt x NL x cluster.cs_npowerspectra rows, [pair][richness][theta].
//
// Forced zeros of cs. With cluster.ytransform on, the last angle of every
// cs row is zero by construction: Y(R_max) = Sigma(R_max) - Sigma(R_max)
// = 0 (compute_cluster_ytransform_matrix).
//
// Their block-local indices Nt*row - 1 (row = 1 .. NL x cs_npowerspectra)
// go into DataVectorBlock::forced_zero_indices. IP::set_mask then masks
// them whatever the mask file says, and IP::set_inv_cov accepts their
// zero variance.
//
// The pair maps own cluster.cg/cc/cs_npowerspectra, so
// warmup_cluster_pair_maps runs before any count is read.
//
// Parameters:
//   layout - the layout to extend
// ---------------------------------------------------------------------------
void append_cluster_blocks(DataVectorLayout& layout)
{
  warmup_cluster_pair_maps();
  const int64_t angles = Ntable.Ntheta;
  const int64_t richness = cluster.richness_nbin;
  // cg, cc and cs hold one entry per angular bin: with any of them on,
  // the angular binning (init_binning) must be set.
  if ((cluster.probe[CLUSTER_PROBE_CG] || cluster.probe[CLUSTER_PROBE_CC] ||
       cluster.probe[CLUSTER_PROBE_CS]) && angles <= 0) {
    critical("Cluster correlations require angular bins");
    exit(1);
  }

  // cg and its pairs, which IP::check_layout compares.
  layout.append("cg", angles*richness*cluster.cg_npowerspectra,
    cluster.probe[CLUSTER_PROBE_CG]);
  if (cluster.probe[CLUSTER_PROBE_CG]) {
    for (int n=0; n<cluster.cg_npowerspectra; n++) {
      const std::array<int, 2> pair = {ZC_cg(n), ZG_cg(n)};
      layout.bin_pairs.push_back(pair);
    }
  }

  layout.append("N", richness*cluster.zdist_nbin,
    cluster.probe[CLUSTER_PROBE_N]);
  layout.append("cc", angles*cluster_richness_npairs()*cluster.cc_npowerspectra,
    cluster.probe[CLUSTER_PROBE_CC]);

  // cs with the forced zeros of the Y transform. The size guard keeps the
  // int casts valid; DataVectorLayout::append rejects an oversized block.
  const int64_t rows = richness*cluster.cs_npowerspectra;
  const int64_t size = angles*rows;
  std::vector<int> zeros;
  if (cluster.ytransform && rows > 0 && angles > 0 && size <= INT_MAX) {
    zeros.reserve(rows);
    for (int64_t row=1; row<=rows; row++) {
      zeros.push_back(static_cast<int>(angles*row - 1));
    }
  }
  // std::move: append's by-value parameter takes the buffer of zeros
  // without a copy; append stores it in the new block, zeros ends empty.
  layout.append("cs", size, cluster.probe[CLUSTER_PROBE_CS], std::move(zeros));
}


// ============================================================================
// [SECTION] Y TRANSFORM AND SELECTION BIAS (DATA-VECTOR LEVEL)
// ============================================================================

// ---------------------------------------------------------------------------
// The Park, Rozo & Krause (2021, arXiv 2004.07504) localization matrix on
// the analysis theta grid, eq (15) of 2503.13631: Sigma = T gamma_t.
//
// PHYSICAL DERIVATION & LOGIC FLOW
//
// 1. Y(R) = Sigma(R) - Sigma(R_max)
//         = int_{ln R}^{ln R_max} dln R' [2 DSigma + dDSigma/dln R']
//    (P21 eq 9). The integrand removes the enclosed mass: Y at R depends
//    only on the profile between R and R_max.
//
// 2. With R = f_K(chi(zbar)) theta the map is the same in ln theta.
//    The stored statistic is T acting on gamma_t itself (P21 eq 12).
//
//    T is a dimensionless angular matrix applied to the shear. Nothing
//    converts the result to a surface density, so it stays dimensionless:
//    the 1/Sigma_crit inside gamma_t remains.
//
//    In the illustrative single-lens-plane limit with one constant
//    Sigma_crit per block, gamma_t = DSigma/Sigma_crit and the output is
//    Y/Sigma_crit.
//
//    A single lens plane can still host broad sources. With normalized
//    weights w(z_s) over the source redshift z_s that do not change with
//    radius, the geometric factor averages into one effective inverse
//    critical density at lens redshift z_l,
//      1/Sigma_eff = int dz_s w(z_s)/Sigma_crit(z_l, z_s),
//    and gamma_t = DSigma/Sigma_eff: averaged, not removed.
//
//    Only a broad lens/source stack, which also integrates over the lens
//    redshift, can have a geometric factor that does not separate into
//    one common constant. There T simply acts on the predicted shear.
//
// 3. The bins are uniform in ln theta, Delta = ln(theta_max/theta_min)/N
//    (the area-weighted centers are uniform in ln theta too).
//
// 4. S = trapezoid rule from theta_i to theta_max (P21 eq 10):
//      S[i][i] = Delta/2, S[i][j] = Delta (i < j < N-1),
//      S[i][N-1] = Delta/2, row N-1 = 0 (Y(R_max) = 0).
//
// 5. D = d/dln theta by finite differences, divided by Delta: central
//    stencils of half-width min(i, N-1-i, 4) (orders 2 to 8), the
//    one-sided 5-point stencil in rows 0 and N-1.
//
// 6. T = 2 S + S D, as T_Ytransform in cluster_util.c of lighthouse (an
//    external code, not part of cosmolike).
//
// Consequence: row N-1 of T is zero. That entry is the endpoint
// subtraction evaluated at its own endpoint,
// Y(R_max) = Sigma(R_max) - Sigma(R_max): a zero by construction, not a
// measured zero.
//
// So the last theta bin of every cs row carries no information. And Y at
// bin i reads gamma_t down to bin i - 4: gamma_t is needed at every bin,
// masked or not.
// ---------------------------------------------------------------------------
matrix compute_cluster_ytransform_matrix()
{
  static constexpr std::string_view fname =
    "compute_cluster_ytransform_matrix"sv;
  debug("{}: {}", fname, errbegins);

  const int N = Ntable.Ntheta;
  if (N < ytransform_min_ntheta) [[unlikely]] {
    critical("{}: the Y transform needs Ntheta >= {} (Ntheta = {})",
      fname, ytransform_min_ntheta, N);
    exit(1);
  }
  if (!(Ntable.vt[RANGE_MAX] > Ntable.vt[RANGE_MIN]) ||
      !(Ntable.vt[RANGE_MIN] > 0.0)) [[unlikely]] {
    critical(missing_initialization, fname,
        "Ntable.vt[RANGE_MAX] and Ntable.vt[RANGE_MIN]");
    exit(1);
  }
  const double Delta = std::log(Ntable.vt[RANGE_MAX]/Ntable.vt[RANGE_MIN])/N;

  // --- 1. TRAPEZOID MATRIX S ---

  matrix S(N, N, arma::fill::zeros);
  for (int i=0; i<N-1; i++) {
    S(i,i) = 0.5*Delta;
    for (int j=i+1; j<N-1; j++) {
      S(i,j) = Delta;
    }
    S(i,N-1) = 0.5*Delta;
  }

  // --- 2. FINITE-DIFFERENCE MATRIX D ---

  // one-sided 5-point first derivative (4th order): coefficients of
  // f(0), f(1), ..., f(4) in row 0; row N-1 mirrors it with the sign flipped
  const double one_sided[5] = {-25.0/12.0, 4.0, -3.0, 4.0/3.0, -1.0/4.0};

  // central first derivative of half-width w: coefficient of f(i + m),
  // m = 1..w (f(i - m) gets the opposite sign)
  const double central[5][4] = {
    {0.0,         0.0,         0.0,         0.0},        // w = 0 (unused)
    {1.0/2.0,     0.0,         0.0,         0.0},        // 2nd order
    {2.0/3.0,    -1.0/12.0,    0.0,         0.0},        // 4th order
    {3.0/4.0,    -3.0/20.0,    1.0/60.0,    0.0},        // 6th order
    {4.0/5.0,    -1.0/5.0,     4.0/105.0,  -1.0/280.0}   // 8th order
  };
  const int max_half_width = 4;

  matrix D(N, N, arma::fill::zeros);
  for (int m=0; m<5; m++) {
    D(0, m) = one_sided[m];
    D(N-1, N-1-m) = -one_sided[m];
  }
  for (int i=1; i<N-1; i++) {
    const int width = std::min(std::min(i, N - 1 - i), max_half_width);
    for (int m=1; m<=width; m++) {
      D(i, i + m) =  central[width][m-1];
      D(i, i - m) = -central[width][m-1];
    }
  }
  D /= Delta;

  // --- 3. T = 2 S + S D ---

  matrix T = 2.0*S + S*D;

  debug("{}: {}", fname, errends);
  return T;
}


// ---------------------------------------------------------------------------
// Selection-bias factor of eq (23), applied on the data vector.
//
// PHYSICAL DERIVATION & LOGIC FLOW
//
// 1. Clusters selected by richness sit preferentially in filaments
//    aligned with the line of sight, which boosts their lensing and
//    clustering signal on large scales (Wu et al. 2022).
//
//    Eq (23) models the ratio to the unbiased prediction:
//      B(theta) = [b_s1 + b_s2 exp(-R/r_0)] ((1 + zbar)/1.45)^s3,
//      R = theta f_K(chi(zbar)): the comoving transverse separation in
//      Mpc/h (= chi in a flat universe), r_0 in comoving Mpc/h.
//    The redshift factor is the lighthouse s3 extension (0 in the paper).
//
// 2. theta = the area-weighted center of each angular bin (radians),
//    zbar = zmid_cluster(ni), the nominal bin midpoint (as lighthouse;
//    the paper defines zbar as the mean redshift of the bin's clusters).
//
// 3. Sigma and w_cg carry B, w_cc carries B^2 (one factor per cluster
//    leg); the counts carry none.
//
// Returns the (cluster z bin) x (theta bin) matrix; ones unless
// cluster.selection_model == CLUSTER_SELECTION_Y6.
// ---------------------------------------------------------------------------
matrix compute_cluster_selection_factor()
{
  static constexpr std::string_view fname =
    "compute_cluster_selection_factor"sv;
  debug("{}: {}", fname, errbegins);

  const int ntheta = Ntable.Ntheta;
  if (!(cluster.zdist_nbin > 0) || ntheta <= 0 ||
      NULL == cosmology.chi) [[unlikely]] {
    critical("{}: initialize cluster and angular bins and distances", fname);
    exit(1);
  }
  matrix B(cluster.zdist_nbin, ntheta, arma::fill::ones);
  if (CLUSTER_SELECTION_Y6 != cluster.selection_model) {
    return B;
  }

  const double b_s1 = cluster.selection[0];
  const double b_s2 = cluster.selection[1];
  const double r_0  = cluster.selection[2];  // comoving Mpc/h
  const double s3   = cluster.selection[3];
  if (!(r_0 > 0.0)) [[unlikely]] {
    critical("{}: r_0 = {} must be positive (CLUSTER_SELECTION_Y6)",
      fname, r_0);
    exit(1);
  }

  const vector theta = compute_binning_real_space();  // radians

  for (int ni=0; ni<cluster.zdist_nbin; ni++) {
    // comoving transverse distance to the bin midpoint in Mpc/h
    const double zbar = zmid_cluster(ni);
    const double a_bar = 1.0/(1.0 + zbar);
    const double D_M = f_K(chi(a_bar))*cosmology.coverH0;

    const double redshift_factor =
      std::pow((1.0 + zbar)/cluster_selection_pivot_1pz, s3);

    for (int nt=0; nt<ntheta; nt++) {
      const double R = theta(nt)*D_M;  // Mpc/h
      B(ni, nt) = (b_s1 + b_s2*std::exp(-R/r_0))*redshift_factor;
    }
  }
  debug("{}: {}", fname, errends);
  return B;
}



// ============================================================================
// [SECTION] BLOCK FILLERS OF THE JOINT THEORY VECTOR
// ============================================================================

// ---------------------------------------------------------------------------
// cg: the raw w_cg of every enumerated (cluster bin, lens bin) pair and
// richness bin, written on the unmasked rows only. The selection factor
// B(theta) is not applied here: calibrate_cluster_blocks multiplies it in.
//
// Row of pair n = (ZC_cg(n), ZG_cg(n)), richness bin nl and angle i:
//
//   start + Ntheta*(richness_nbin*n + nl) + i
//
// Value: w_cg_tomo(i, nl, ZC_cg(n), ZG_cg(n), cluster_adopt_limber_cg).
// Masked rows keep their value.
// ---------------------------------------------------------------------------
static void compute_cg_block_masked(
    vector& dv,     // full theory data vector, written in place
    const int start // first cluster-galaxy row in data vector
  )
{
  IP& ipc = IP::get_instance();
  const int ntheta = Ntable.Ntheta;
  const int nrichness = cluster.richness_nbin;

  for (int n=0; n<cluster.cg_npowerspectra; n++) {
    const int ni = ZC_cg(n);
    const int ng = ZG_cg(n);
    for (int nl=0; nl<nrichness; nl++) {
      const int row_start = start + ntheta*(nrichness*n + nl);
      for (int i=0; i<ntheta; i++) {
        const int index = row_start + i;
        if (ipc.get_mask(index)) {
          const double w_cg = w_cg_tomo(i, nl, ni, ng, cluster_adopt_limber_cg);
          dv(index) = w_cg;
        }
      }
    }
  }
}


// ---------------------------------------------------------------------------
// N: expected counts N_cluster_tomo(nl, ni), written on the unmasked rows
// only. Layout [cluster z bin][lambda]:
//
//   start + richness_nbin*ni + nl
//
// No selection bias and no calibration: eq (16) as it is. Masked rows
// keep their value.
// ---------------------------------------------------------------------------
static void compute_N_block_masked(
    vector& dv,     // full theory data vector, written in place
    const int start // first cluster-count row in data vector
  )
{
  IP& ipc = IP::get_instance();
  const int nrichness = cluster.richness_nbin;

  for (int ni=0; ni<cluster.zdist_nbin; ni++) {
    for (int nl=0; nl<nrichness; nl++) {
      const int index = start + nrichness*ni + nl;
      if (ipc.get_mask(index)) {
        dv(index) = N_cluster_tomo(nl, ni);
      }
    }
  }
}


// ---------------------------------------------------------------------------
// cc: the raw w_cc of every cluster z bin (auto pair) and richness pair
// nl1 <= nl2, written on the unmasked rows only. The selection factor
// B(theta)^2 (one factor per cluster leg) is not applied here:
// calibrate_cluster_blocks multiplies it in.
//
// Layout [cluster z bin][richness pair][theta], with
// npairs = cluster_richness_npairs():
//
//   start + Ntheta*(npairs*ni + n) + i
//
// Value: w_cc_tomo(i, NL1_cc(n), NL2_cc(n), ni, cluster_adopt_limber_cc).
// Masked rows keep their value.
// ---------------------------------------------------------------------------
static void compute_cc_block_masked(
    vector& dv,     // full theory data vector, written in place
    const int start // first cluster-cluster row in data vector
  )
{
  IP& ipc = IP::get_instance();
  const int ntheta = Ntable.Ntheta;
  const int npairs = cluster_richness_npairs();

  for (int ni=0; ni<cluster.cc_npowerspectra; ni++) {
    for (int n=0; n<npairs; n++) {
      const int nl1 = NL1_cc(n);
      const int nl2 = NL2_cc(n);
      const int row_start = start + ntheta*(npairs*ni + n);
      for (int i=0; i<ntheta; i++) {
        const int index = row_start + i;
        if (ipc.get_mask(index)) {
          const double w_cc =
            w_cc_tomo(i, nl1, nl2, ni, cluster_adopt_limber_cc);
          dv(index) = w_cc;
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// cs: the raw tangential shear w_gammat_cluster_tomo(i, nl, ni, ns) of
// every (cluster bin, source bin) pair and richness bin. The Y transform,
// the selection factor and the shear calibration (1 + m) are not applied
// here: calibrate_cluster_blocks applies them.
//
// Row of pair n = (ZC_cs(n), ZS_cs(n)), richness bin nl and angle i:
//
//   cs.offset + Ntheta*(richness_nbin*n + nl) + i
//
// The angles filled in one row (pair, nl):
//   - every angle masked: none, the row is skipped;
//   - cluster.ytransform == 0: the unmasked angles only;
//   - cluster.ytransform != 0: every angle, masked or not. Sigma = T
//     gamma_t at angle i reads gamma_t down to angle i - 4 and up to
//     Ntheta - 1, so a masked input still feeds an unmasked output.
// ---------------------------------------------------------------------------
static void fill_cluster_shear(
    vector& dv,               // full theory data vector, written in place
    const DataVectorBlock& cs // cluster-shear block with offset and size
  )
{
  const IP& ip = IP::get_instance();
  const int angles = Ntable.Ntheta;
  const int richness = cluster.richness_nbin;

  for (int pair=0; pair<cluster.cs_npowerspectra; pair++) {
    const int ni = ZC_cs(pair);
    const int ns = ZS_cs(pair);
    for (int nl=0; nl<richness; nl++) {
      // Skip a row with no retained angle.
      const int start = cs.offset + angles*(richness*pair + nl);
      int retained = 0;
      for (int i=0; i<angles; i++) {
        retained += ip.get_mask(start + i);
      }
      if (0 == retained) {
        continue;
      }

      // The whole row under the Y transform, else the unmasked angles.
      for (int i=0; i<angles; i++) {
        if (cluster.ytransform || ip.get_mask(start + i)) {
          dv(start + i) = w_gammat_cluster_tomo(i, nl, ni, ns);
        }
      }
    }
  }
}

// The cluster pair maps must be current before checking the layout.
// The raw prediction and its later calibration use the same row offsets.
// Check both entry points in case the caller changed bins between them.
static void check_cluster_layout(
    const vector& dv,                // full theory vector
    const DataVectorLayout& layout   // blocks and sizes at initialization
  )
{
  if (dv.n_elem != static_cast<arma::uword>(layout.size())) {
    critical("Cluster vector length does not match the data layout");
    exit(1);
  }
  const auto& cg = layout.block("cg");
  const auto& counts = layout.block("N");
  const auto& cc = layout.block("cc");
  const auto& cs = layout.block("cs");
  const int64_t angles = Ntable.Ntheta;
  const int64_t richness = cluster.richness_nbin;
  if (angles <= 0 && (cg.enabled || cc.enabled || cs.enabled)) {
    critical("Cluster correlations require angular bins");
    exit(1);
  }
  const int64_t pairs = richness*(richness + 1)/2;
  if ((cg.enabled && cg.size != angles*richness*cluster.cg_npowerspectra) ||
      (counts.enabled && counts.size != richness*cluster.zdist_nbin) ||
      (cc.enabled && cc.size != angles*pairs*cluster.cc_npowerspectra) ||
      (cs.enabled && cs.size != angles*richness*cluster.cs_npowerspectra)) {
    critical("Cluster block sizes do not match the current bins");
    exit(1);
  }
}

// ---------------------------------------------------------------------------
// Stage 2 for the cluster blocks: fill the enabled ones with raw theory.
// It runs after IP::prediction(layout) and before calibrate_cluster_blocks.
// Layout rules and stages: DataVectorLayout in generic_interface.hpp.
//
// - With every cluster probe off, it returns at once.
// - check_cluster_state and cluster_warmup run first, on the calling
//   thread: the pair maps and the lazily filled cluster tables exist
//   before the threaded engines read them.
// - An enabled cg, cc or cs block without angular bins (Ntable.Ntheta
//   <= 0) aborts.
// - cg, N, cc and cs are found by name (layout.block aborts on a missing
//   name). Each enabled block gets its raw prediction: no selection bias,
//   no Y transform and no shear calibration (1 + m) yet.
// ---------------------------------------------------------------------------
void fill_cluster_blocks(
    vector& dv,                    // full theory data vector, written in place
    const DataVectorLayout& layout // probe blocks and offsets in the data vector
  )
{
  if (!any_cluster_probe()) {
    return;
  }

  // Check the shape before constructing the expensive cluster tables.
  check_cluster_state("fill_cluster_blocks");
  check_cluster_layout(dv, layout);
  cluster_warmup();
  const DataVectorBlock& cg = layout.block("cg");
  const DataVectorBlock& counts = layout.block("N");
  const DataVectorBlock& cc = layout.block("cc");
  const DataVectorBlock& cs = layout.block("cs");

  if (cg.enabled) {
    compute_cg_block_masked(dv, cg.offset);
  }
  if (counts.enabled) {
    compute_N_block_masked(dv, counts.offset);
  }
  if (cc.enabled) {
    compute_cc_block_masked(dv, cc.offset);
  }
  if (cs.enabled) {
    fill_cluster_shear(dv, cs);
  }
}

// ---------------------------------------------------------------------------
// Stage 3 for the cluster blocks: the data-vector-level parts of the
// model on a theory vector of the full layout length. Layout rules and
// stages: DataVectorLayout in generic_interface.hpp.
//
// With cg, cc and cs all disabled it returns at once: the N counts carry
// no angular selection bias and no shear calibration.
//
// Per block, at angle i of cluster z bin ni, with B the matrix of
// compute_cluster_selection_factor (ones unless CLUSTER_SELECTION_Y6):
//   - cg: times B(ni, i), one cluster leg;
//   - cc: times B(ni, i)^2, two cluster legs;
//   - cs, in this order:
//       (a) with cluster.ytransform != 0, Sigma = T gamma_t on the whole
//           row that fill_cluster_shear filled;
//       (b) times B(ni, i) (1 + m) at the output angle, m =
//           nuisance.shear_calibration_m of the source bin ZS_cs(pair);
//       (c) masked angles set to 0, after T gamma_t has read every input;
//   - N: unchanged.
//
// The mask: only cs sets its masked entries to 0 here; cg and cc multiply
// every entry, masked or not. The masked entries of cg, N and cc are 0
// when dv comes from IP::prediction and fill_cluster_blocks, which write
// only the unmasked rows.
//
// Validation: an enabled cg, cc or cs block without angular bins
// (Ntable.Ntheta <= 0) aborts.
// ---------------------------------------------------------------------------
void calibrate_cluster_blocks(
    vector& dv,                    // full theory data vector, written in place
    const DataVectorLayout& layout // probe blocks and offsets in the data vector
  )
{
  if (!any_cluster_probe()) {
    return;
  }
  warmup_cluster_pair_maps();
  check_cluster_layout(dv, layout);
  const DataVectorBlock& cg = layout.block("cg");
  const DataVectorBlock& cc = layout.block("cc");
  const DataVectorBlock& cs = layout.block("cs");
  if (!cg.enabled && !cc.enabled && !cs.enabled) {
    return; // Counts carry no angular selection bias.
  }

  const matrix selection = compute_cluster_selection_factor();
  const int angles = Ntable.Ntheta;
  const int richness = cluster.richness_nbin;

  // cg: one cluster leg, one factor of B.
  if (cg.enabled) {
    for (int pair=0; pair<cluster.cg_npowerspectra; pair++) {
      const int ni = ZC_cg(pair);
      for (int nl=0; nl<richness; nl++) {
        const int64_t start = cg.offset +
          int64_t{angles}*(int64_t{richness}*pair + nl);
        for (int i=0; i<angles; i++) {
          dv(start + i) *= selection(ni, i);
        }
      }
    }
  }

  // cc: two cluster legs, B squared.
  if (cc.enabled) {
    const int pairs = cluster_richness_npairs();
    for (int ni=0; ni<cluster.cc_npowerspectra; ni++) {
      for (int pair=0; pair<pairs; pair++) {
        const int64_t start = cc.offset +
          int64_t{angles}*(int64_t{pairs}*ni + pair);
        for (int i=0; i<angles; i++) {
          dv(start + i) *= selection(ni, i)*selection(ni, i);
        }
      }
    }
  }
  if (!cs.enabled) {
    return;
  }

  // Localize first, then apply the selection and shear factors at the
  // output angle. Restore the mask only after every input has been used.
  const IP& ip = IP::get_instance();
  matrix transform;
  if (cluster.ytransform) {
    transform = compute_cluster_ytransform_matrix();
  }

  vector sigma(angles);
  for (int pair=0; pair<cluster.cs_npowerspectra; pair++) {
    const int ni = ZC_cs(pair);
    const int ns = ZS_cs(pair);
    if (ns < 0 || ns >= redshift.shear_nbin || ns >= MAX_SIZE_ARRAYS) {
      critical("calibrate_cluster_blocks: invalid source bin {}", ns);
      exit(1);
    }
    const double shear = 1.0 + nuisance.shear_calibration_m[ns];
    for (int nl=0; nl<richness; nl++) {
      // gammat copies the row (a subvec assigned to a new vector), and
      // sigma is complete before the loop below writes the row back.
      const int64_t start = cs.offset +
        int64_t{angles}*(int64_t{richness}*pair + nl);
      const vector gammat = dv.subvec(start, start + angles - 1);
      if (cluster.ytransform) {
        sigma = transform*gammat;
      }
      else {
        sigma = gammat;
      }
      for (int i=0; i<angles; i++) {
        dv(start + i) = ip.get_mask(start + i) ?
          selection(ni, i)*sigma(i)*shear : 0.0;
      }
    }
  }
}

} // namespace cosmolike_interface
