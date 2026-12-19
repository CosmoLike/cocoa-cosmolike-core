// ---------------------------------------------------------------------------
// generic_interface.cpp: the optical (3x2pt) layer of the C++ interface
// ---------------------------------------------------------------------------
// Bodies of the functions declared in generic_interface.hpp. The header
// of that file lists what stays here and what basics_interface and the
// eight physics interfaces own.
//
// Sections, in the order of a likelihood setup:
//   - INIT FUNCTIONS: initial_setup, the accuracy boost and the binning,
//     probe and survey setters;
//   - SET FUNCTIONS: the shear calibration and photo-z nuisances;
//   - COMPUTE FUNCTIONS: angular bin centers and the baryon-PC addition;
//   - Class DataVectorLayout and Class IP MEMBER FUNCTIONS;
//   - 3x2pt DATA-VECTOR LAYOUT, FILL AND CALIBRATION: append, layout,
//     fill, calibrate, compute and compute_baryon_pcas;
//   - Class PointMass MEMBER FUNCTIONS.
// ---------------------------------------------------------------------------
#include "cosmolike/generic_interface.hpp"
#include <bit>
#include <cctype>
#include <cstring>
#include <fstream>
#include <string_view>
#include <utility>
using namespace std::literals; // enables "sv" literal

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
// INIT FUNCTIONS
// ---------------------------------------------------------------------------
// How a likelihood option reaches the C kernels (representative rows;
// each project's interface.cpp binds the python names). A setter defined
// outside this file has its file in parentheses.
//
//   yaml option      -> init_* setters         -> C struct field
//                                              -> consumer
//
//   probe            -> init_probes            -> like.probe[PROBE_SS..PROBE_GG]
//                       -> selects the optical blocks in DataVectorLayout
//
//   n_theta, theta_* -> init_binning_real_space-> Ntable.Ntheta/vt[]
//                       -> real-space kernels (cosmo2D.c)
//
//   accuracyboost    -> init_accuracy_boost    -> Ntable.N_a/N_ell/...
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

// Clears the accuracy-boost baselines (defined next to them, below);
// declared here because initial_setup calls it before they appear.
static void reset_boost_baselines(void);

// ---------------------------------------------------------------------------
// Reset every Cosmolike global struct to a defined startup state.
//
// Runs once, before any other init_/set_ call, so later writes land on a
// defined state. Call it outside OpenMP parallel regions
// (reset_variance_tables stops the run otherwise).
//
// The setup and the structs:
//   - asks OpenBLAS for one thread (set_blas_single_threaded) and loads
//     the spdlog verbosity from the environment (SPDLOG_LEVEL);
//   - zeroes every like.probe[] slot (ss, gs, gg and the tSZ slots) and
//     the Fourier binning (like.Ncl, like.lrange);
//   - runs the reset_*_struct family of structs.c (redshift, nuisance,
//     cosmology, tomo, Ntable, like);
//   - sets the defaults like.adopt_limber[LIMBER_GG] = 0,
//     like.adopt_limber[LIMBER_GS] = 1 and pdeltaparams.runmode =
//     "Halofit".
//
// Module state outside the structs:
//   - the two variance workspaces of cosmo3D.c and their FFTW plans
//     (reset_variance_tables);
//   - the accuracy-boost baselines (reset_boost_baselines);
//   - the baryon scenario (reset_bary_struct, baryons.c);
//   - the gg cross-pair list, the k window and the projection switches
//     (reset_gg_cross_pairs, reset_gg_kwin_struct, reset_cosmo2D_switches,
//     all in structs.c);
//   - the non-Limber multipole cap limits.LMAX_NOLIMBER;
//   - the loaded measurement (IP::reset: mask, data vector, covariance
//     and the binning they were loaded with), the baryon principal
//     components (BaryonScenario::reset) and the point masses (PointMass);
//   - the Python FAST-PT table flags (reset_FPT_from_python,
//     pt_cfastpt.c);
//   - the run-mode latch of Pdelta (reset_pdelta_dispatch, cosmo3D.c).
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
  reset_redshift_sample_selection_caches();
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
// The baselines init_accuracy_boost multiplies by the boost:
//   - boost_base: the unboosted table sizes, one named field per Ntable
//     field (0 = not captured yet);
//   - fpt_boost_base: the unboosted C-FAST-PT internal grid fraction
//     (Ntable.FPT_internal_accuracy_boost).
//
// The first boost call after initial_setup captures them, and later
// calls in the same setup reuse them, so calling the boost twice never
// boosts an already boosted size.
//
// They last one setup, not the whole process: reset_boost_baselines,
// called from initial_setup, clears them together with the non-Limber
// radial-grid baseline (reset_nonlimber_accuracy_baseline,
// nonlimber/cosmo2D_nonlimber_interface.cpp).
//
// A second likelihood built in the same process then scales its own
// values, including a value a dedicated setter such as
// init_fpt_internal_boost wrote before the boost call. Baselines kept
// for the whole process would silently hand it the first build's values.
struct BoostBaselines {
  int n_a = 0;               // Ntable.N_a
  int ell_dense = 0;         // Ntable.N_ell[NODES_DENSE]
  int dcdlnk_dense = 0;      // Ntable.dCX_dlnk_nlnk[NODES_DENSE]
  int nz_fine_factor = 0;    // Ntable.nz_fine_sampling_factor
  int ell_coarse = 0;        // Ntable.N_ell[NODES_COARSE]
  int dcdlnk_coarse = 0;     // Ntable.dCX_dlnk_nlnk[NODES_COARSE]
  int halo_mass_coarse = 0;  // Ntable.N_M[NODES_COARSE]
  int halo_uks_lnc = 0;      // Ntable.halo_uks_n[UKS_N_LNC]
  int halo_uks_lnz = 0;      // Ntable.halo_uks_n[UKS_N_LNZ]
  int halo_nfw = 0;          // Ntable.halo_nfw_n
  int halo_na_lens = 0;      // Ntable.halo_na_lens
  int halo_ia_na = 0;        // Ntable.halo_ia_na
  int sigma_gauss_nr = 0;    // Ntable.sigma_gauss_nr
  int sigma_gauss_na = 0;    // Ntable.sigma_gauss_na
  int sigma_gauss_ninv = 0;  // Ntable.sigma_gauss_ninv
};
static BoostBaselines boost_base;
static double fpt_boost_base = 0.0;
// the last accuracy boost, which N_a reads together with
// Ntable.N_a_refinement (set_n_a below)
static double n_a_accuracy_boost = 1.0;

// Clear boost_base, fpt_boost_base, the non-Limber radial-grid baseline
// and the last boost (called from initial_setup).
static void reset_boost_baselines(void)
{
  boost_base = {};
  fpt_boost_base = 0.0;
  reset_nonlimber_accuracy_baseline();
  n_a_accuracy_boost = 1.0;
}

// ---------------------------------------------------------------------------
// The size of the scale-factor grid of the lensing-efficiency tables,
// Ntable.N_a, from its unboosted value boost_base.n_a, the last accuracy
// boost and Ntable.N_a_refinement. init_accuracy_boost and
// init_lensing_efficiency_refinement both call it, so the same rule holds
// whichever of the two runs last.
//
// The grid is endpoint-inclusive, so N_a - 1 counts its intervals. The
// boost multiplies them by m, a power of two up to 16; the refinement r
// multiplies them once more. Both keep the nodes of every coarser grid,
// and r = 1 gives the sizes of the accuracy boost alone.
//
// A boost at or below 1 keeps ceil(baseline * boost) nodes, and so
// ceil(baseline * boost) - 1 intervals, before r multiplies them.
// ---------------------------------------------------------------------------
static void set_n_a(void)
{
  if (n_a_accuracy_boost > 1.0) {
    const int m = static_cast<int>(
      fmin(pow(2.0, ceil(log2(n_a_accuracy_boost))), 16.0));
    Ntable.N_a = (boost_base.n_a - 1)*m*Ntable.N_a_refinement + 1;
  }
  else {
    const int n = static_cast<int>(ceil(boost_base.n_a*n_a_accuracy_boost));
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
// scale factor (halo_model/halo.c, the sigma^2 field of cosmo3D.c).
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
  if (0 == boost_base.n_a) {
    boost_base.n_a = Ntable.N_a;
  }
  Ntable.N_a_refinement = refinement;
  set_n_a();
  debug("{}: N_a = {}", fname, Ntable.N_a);
  Ntable.random = RandomNumber::get_instance().get(); // update cache
  debug("{}: {}", fname, errends);
  return;
}

// Number of lensing-efficiency grid nodes, for tests. No state changes.
int get_lensing_efficiency_nodes()
{
  return Ntable.N_a;
}

// ---------------------------------------------------------------------------
// Scale every Cosmolike sampling knob with one accuracy boost (the
// catch-all: a single call shifts them all).
//
// The first call after initial_setup snapshots the incoming values of
// the knobs below in the file-scope baselines boost_base and
// fpt_boost_base. initial_setup clears them, so every setup captures its
// own.
//
// Later calls in the same setup rescale from those baselines, so
// repeated calls do not compound:
//
//   Ntable.N_a                     -> (baseline - 1) * m + 1, m =
//                                     2^ceil(log2(boost)) <= 16 (nested,
//                                     see below); ceil(baseline * boost)
//                                     at boost <= 1; then times the
//                                     lensing-efficiency refinement
//                                     (the rule at set_n_a)
//
//   Ntable.N_ell[NODES_DENSE]           -> ceil(baseline * boost)
//   Ntable.N_ell[NODES_COARSE]          -> ceil(baseline * boost)
//   Ntable.dCX_dlnk_nlnk[NODES_DENSE]   -> ceil(baseline * boost)
//   Ntable.dCX_dlnk_nlnk[NODES_COARSE]  -> ceil(baseline * boost)
//
//   Ntable.N_M[NODES_COARSE]       -> ceil(baseline * boost)
//   Ntable.halo_uks_n[UKS_N_LNC]   -> ceil(baseline * boost) (u_KS, not
//   Ntable.halo_uks_n[UKS_N_LNZ]   -> ceil(baseline * boost)  compiled)
//   Ntable.halo_nfw_n              -> ceil(baseline * boost)
//   Ntable.halo_na_lens            -> ceil(baseline * boost)
//   Ntable.halo_ia_na              -> ceil(baseline * boost)
//
//   Ntable.sigma_gauss_nr          -> (baseline - 1) * m + 1 (nested,
//   Ntable.sigma_gauss_na             like N_a; interpolation grids of
//   Ntable.sigma_gauss_ninv           the Gaussian variance tables)
//
//   Ntable.NL_Nchi                 -> nested interval doubling of the
//                                     combined boost * NL_Nchi_boost
//                                     (apply_nonlimber_accuracy_boost,
//                                     nonlimber/cosmo2D_nonlimber_interface.cpp)
//
//   Ntable.nz_fine_sampling_factor -> ceil(baseline * boost)
//   Ntable.FPT_internal_accuracy_boost -> baseline * boost (double)
//
// The internal coarse grids scale together with their dense tables,
// so the coarse/dense ratios are boost-invariant, and a knob whose
// baseline is 0 (disabled) stays 0 under any boost.
//
// Dedicated setters remain for individual overrides:
//   - init_ntable_ell_internal and init_ntable_dcx_dlnk_nlnk_internal
//     (cosmo2D_interface.cpp);
//   - init_fpt_internal_boost (pt_cfastpt_interface.cpp).
// Called before the setup's first boost call, they define the baseline;
// called after it, they overwrite the boosted value.
//
// Also writes:
//   - Ntable.FPTboost = int(boost - 1) for boost > 1, else 0; it
//     enlarges the FAST-PT grids in pt_cfastpt.c;
//   - Ntable.high_def_integration = integration_accuracy, which selects
//     larger fixed-order quadrature tables downstream;
//   - Ntable.accuracy_boost = boost; above 1 it divides the non-Limber
//     early-exit tolerances by 1 + 2 (boost - 1)
//     (nonlimber/cosmo2D_nonlimber.c; see init_nonlimber_tolerance).
//
// Per-probe quadrature factors. integration_accuracy picks one
// Gauss-Legendre order (number of nodes per panel) from each probe's
// ladder. The three integration_accuracy_* factors of this function
// (ss, gs, gg) then multiply that order for one probe only.
//
// A convergence study can then refine, say, galaxy clustering without
// paying for finer shear integrals. The order used is ceil(order *
// factor), and never fewer than one node. Example: an order of 200
// nodes with factor 1.5 becomes 300 nodes.
//
// The factors are copied to Ntable.integration_accuracy_*; the default 1
// leaves every rule unchanged. They do not touch the shared tables
// above (N_a, the halo and FFTLog grids), which follow accuracy_boost.
//
// The CMB and cluster probes have their own factors and setters
// (init_accuracy_boost_cmb in cmb_data_vector/generic_interface_cmb.cpp,
// init_accuracy_boost_cluster in
// cluster_data_vector/generic_interface_cluster.cpp).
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
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void init_accuracy_boost(
    const double accuracy_boost,
    const int integration_accuracy,
    const double integration_accuracy_ss,
    const double integration_accuracy_gs,
    const double integration_accuracy_gg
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
  // each one and name the bad one in the error message.
  const std::pair<std::string_view, double> probe_factors[] = {
    {"integration_accuracy_ss"sv, integration_accuracy_ss},
    {"integration_accuracy_gs"sv, integration_accuracy_gs},
    {"integration_accuracy_gg"sv, integration_accuracy_gg},
  };
  for (const auto& [name, factor] : probe_factors) {
    if (!std::isfinite(factor) || factor <= 0.0) {
      critical("{}: {} = {} must be finite and positive", fname, name, factor);
      exit(1);
    }
  }

  // N_a: the a grid of the lensing-efficiency tables (g_tomo and its
  // relatives in redshift_spline.c, read by linear interpolation) and of
  // the halo-model tables.
  //
  // Above boost 1 it refines dyadically with nested nodes,
  // N_a - 1 = (baseline - 1)*m, so every coarser grid's nodes are a
  // subset of every finer grid's and a higher boost tightens the same
  // interpolation (the scheme of the P(k) z nodes in the likelihoods).
  //
  // ceil(baseline*boost) would move the nodes at every boost, so two
  // boosts would compare different node placements, not only different
  // resolutions, and chi2 could jump between boosts with no trend.
  //
  // Boost <= 1 (the emulator path asks for 0.35) keeps ceil(baseline*boost).
  // set_n_a applies the rule, with the lensing-efficiency refinement on top.
  if (0 == boost_base.n_a) {
    boost_base.n_a = Ntable.N_a;
  }
  n_a_accuracy_boost = accuracy_boost;
  set_n_a();

  if (0 == boost_base.ell_dense) {
    boost_base.ell_dense = Ntable.N_ell[NODES_DENSE];
  }
  Ntable.N_ell[NODES_DENSE] =
      static_cast<int>(ceil(boost_base.ell_dense*accuracy_boost));

  if (0 == boost_base.dcdlnk_dense) {
    boost_base.dcdlnk_dense = Ntable.dCX_dlnk_nlnk[NODES_DENSE];
  }
  Ntable.dCX_dlnk_nlnk[NODES_DENSE] =
      static_cast<int>(ceil(boost_base.dcdlnk_dense*accuracy_boost));

  apply_nonlimber_accuracy_boost(accuracy_boost);
  // Above one, this boost also tightens the early-exit tolerances in
  // nonlimber/cosmo2D_nonlimber.c. The final Ntable.random update invalidates
  // the real-space spectra computed with the previous tolerances.
  Ntable.accuracy_boost = accuracy_boost;
  debug("{}: NL_Nchi = {}", fname, Ntable.NL_Nchi);

  if (0 == boost_base.nz_fine_factor) {
    boost_base.nz_fine_factor = Ntable.nz_fine_sampling_factor;
  }
  Ntable.nz_fine_sampling_factor =
      static_cast<int>(ceil(boost_base.nz_fine_factor*accuracy_boost));

  if (0 == boost_base.ell_coarse) {
    boost_base.ell_coarse = Ntable.N_ell[NODES_COARSE];
  }
  Ntable.N_ell[NODES_COARSE] =
      static_cast<int>(ceil(boost_base.ell_coarse*accuracy_boost));

  if (0 == boost_base.dcdlnk_coarse) {
    boost_base.dcdlnk_coarse = Ntable.dCX_dlnk_nlnk[NODES_COARSE];
  }
  Ntable.dCX_dlnk_nlnk[NODES_COARSE] =
      static_cast<int>(ceil(boost_base.dcdlnk_coarse*accuracy_boost));

  if (0 == boost_base.halo_mass_coarse) {
    boost_base.halo_mass_coarse = Ntable.N_M[NODES_COARSE];
  }
  Ntable.N_M[NODES_COARSE] =
      static_cast<int>(ceil(boost_base.halo_mass_coarse*accuracy_boost));

  if (0 == boost_base.halo_uks_lnc) {
    boost_base.halo_uks_lnc = Ntable.halo_uks_n[UKS_N_LNC];
  }
  Ntable.halo_uks_n[UKS_N_LNC] =
      static_cast<int>(ceil(boost_base.halo_uks_lnc*accuracy_boost));

  if (0 == boost_base.halo_uks_lnz) {
    boost_base.halo_uks_lnz = Ntable.halo_uks_n[UKS_N_LNZ];
  }
  Ntable.halo_uks_n[UKS_N_LNZ] =
      static_cast<int>(ceil(boost_base.halo_uks_lnz*accuracy_boost));

  if (0 == boost_base.halo_nfw) {
    boost_base.halo_nfw = Ntable.halo_nfw_n;
  }
  Ntable.halo_nfw_n =
      static_cast<int>(ceil(boost_base.halo_nfw*accuracy_boost));

  if (0 == boost_base.halo_na_lens) {
    boost_base.halo_na_lens = Ntable.halo_na_lens;
  }
  Ntable.halo_na_lens =
      static_cast<int>(ceil(boost_base.halo_na_lens*accuracy_boost));

  if (0 == boost_base.halo_ia_na) {
    boost_base.halo_ia_na = Ntable.halo_ia_na;
  }
  Ntable.halo_ia_na =
      static_cast<int>(ceil(boost_base.halo_ia_na*accuracy_boost));

  // The Gaussian variance tables of cosmo3D.c are interpolation grids
  // with fixed endpoints (the lnR window, [a_min, 1], and each row's
  // ln sigma_G^2 span), so they refine with the N_a nested-doubling
  // scheme: node counts (baseline - 1)*m + 1 keep every coarser grid's
  // nodes a subset of every finer grid's, and a boost comparison sees
  // only added resolution, never re-placed nodes.
  if (0 == boost_base.sigma_gauss_nr) {
    boost_base.sigma_gauss_nr = Ntable.sigma_gauss_nr;
  }
  if (0 == boost_base.sigma_gauss_na) {
    boost_base.sigma_gauss_na = Ntable.sigma_gauss_na;
  }
  if (0 == boost_base.sigma_gauss_ninv) {
    boost_base.sigma_gauss_ninv = Ntable.sigma_gauss_ninv;
  }
  if (accuracy_boost > 1.0) {
    const int m = static_cast<int>(
      fmin(pow(2.0, ceil(log2(accuracy_boost))), 16.0));
    Ntable.sigma_gauss_nr = (boost_base.sigma_gauss_nr - 1)*m + 1;
    Ntable.sigma_gauss_na = (boost_base.sigma_gauss_na - 1)*m + 1;
    Ntable.sigma_gauss_ninv = (boost_base.sigma_gauss_ninv - 1)*m + 1;
  }
  else {
    Ntable.sigma_gauss_nr =
        static_cast<int>(ceil(boost_base.sigma_gauss_nr*accuracy_boost));
    Ntable.sigma_gauss_na =
        static_cast<int>(ceil(boost_base.sigma_gauss_na*accuracy_boost));
    Ntable.sigma_gauss_ninv =
        static_cast<int>(ceil(boost_base.sigma_gauss_ninv*accuracy_boost));
  }

  if (0 == fpt_boost_base) {
    fpt_boost_base = Ntable.FPT_internal_accuracy_boost;
  }
  Ntable.FPT_internal_accuracy_boost = fpt_boost_base*accuracy_boost;

  if (accuracy_boost>1) {
    Ntable.FPTboost = static_cast<int>(accuracy_boost-1.0);
  }
  else {
    Ntable.FPTboost = 0;
  }

  Ntable.high_def_integration = int(integration_accuracy);
  Ntable.integration_accuracy_ss = integration_accuracy_ss;
  Ntable.integration_accuracy_gs = integration_accuracy_gs;
  Ntable.integration_accuracy_gg = integration_accuracy_gg;
  Ntable.random = RandomNumber::get_instance().get();
  debug("{}: {}", fname, errends);
  return;
}

// ---------------------------------------------------------------------------
// Define the Fourier-space band powers of the data vector.
//
// Writes like.Ncl, like.lrange[RANGE_MIN, RANGE_MAX], like.lmax_shear and
// reallocates like.ell with the Ncl log-spaced bin centers
//   ell_i = exp(ln(lmin) + (i + 0.5) dlnl),  dlnl = ln(lmax/lmin)/Ncl.
//
// No cache key is bumped here, unlike init_binning_fourier_ells below,
// even though the gg-cross stash of nonlimber/cosmo2D_nonlimber.c holds
// values at the band centers and keys on Ntable.random.
//
// That stash is filled and consumed within one evaluation, so the first
// evaluation after a binning change rebuilds it at the new centers. A
// mid-run binning switch that must reach the keyed caches goes through
// init_binning_fourier_ells.
//
// The Fourier data vectors hand like.ell on every call to the Limber
// *_nointerp_ells functions of cosmo2D.c and to the non-Limber
// C_gs_tomo_ells and C_gg_tomo_ells of nonlimber/cosmo2D_nonlimber_fkem.c
// (C_gg_tomo_ells hands the low-rank case to
// nonlimber/cosmo2D_nonlimber_svd.c).
//
// Validation: nells > 0 and 0 < lmin < lmax, else critical() + exit(1).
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
  if (like.ell != NULL) {
    free(like.ell);
  }
  like.ell = (double*) malloc(sizeof(double)*like.Ncl);

  for (int i=0; i<like.Ncl; i++) {
    like.ell[i] = std::exp(
        std::log(like.lrange[RANGE_MIN]) + (i + 0.5)*dln_ell);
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
// Validation: at least one center; every center finite, positive, at
// most INT_MAX and strictly increasing; else critical() + exit(1).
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
    if (!std::isfinite(ells(i)) || ells(i) <= 0 || ells(i) > INT_MAX ||
        (i > 0 && !(ells(i) > ells(i - 1)))) [[unlikely]] {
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
  if (!std::isfinite(theta_min_arcmin) ||
      !std::isfinite(theta_max_arcmin) ||
      !(theta_min_arcmin > 0.0) ||
      !(theta_max_arcmin > theta_min_arcmin)) [[unlikely]] {
    critical("{}: require finite 0 < theta_min < theta_max", fname);
    exit(1);
  }
  // one arcmin in radians, pi/(180 * 60)
  constexpr double ARCMIN_TO_RAD = 2.90888208665721580e-4;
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
    critical(errorns2, fname, "possible_probes", possible_probes);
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
    critical("{}: survey name too large for Cosmolike (C char overflow)",
             fname);
    exit(1);
  }
  if (!(surveyname.size()>0)) {
    critical(erroric0, fname, "surveyname.size()");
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
void set_nuisance_shear_calib(vector shear_m)
{
  static constexpr std::string_view fname = "set_nuisance_shear_calib"sv;
  debug("{}: {}", fname, errbegins);
  if (0 == redshift.shear_nbin) [[unlikely]] {
    critical(errorns2, fname, "shear_Nbin", 0);
    exit(1);
  }
  if (redshift.shear_nbin != static_cast<int>(shear_m.n_elem)) [[unlikely]] {
    critical(errorsz1d, fname, erriiwz, shear_m.n_elem, redshift.shear_nbin);
    exit(1);
  }
  for (int i=0; i<redshift.shear_nbin; i++) {
    if (!std::isfinite(shear_m(i))) [[unlikely]] {
      critical(errnance2, fname, i, errnance);
      exit(1);
    }
    nuisance.shear_calibration_m[i] = shear_m(i);
  }
  debug("{}: {}", fname, errends);
}

// ---------------------------------------------------------------------------
// Set the per-bin source photo-z shift nuisance.photoz[0][0][i]
// (nz_source_photoz evaluates n(z - shift)).
//
// Cache invalidation:
// bumps nuisance.random_photoz_shear when any value
// changed (fdiff), so the source-side kernels and C_ell caches recompute;
// unchanged input leaves the key alone.
//
// Validation: shear_nbin set and equal to the input size, finite
// entries, else critical() + exit(1).
//
// Parameters:
//   photoz_shift_s - per-bin source photo-z shifts (length shear_nbin)
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void set_nuisance_shear_photoz(vector photoz_shift_s)
{
  static constexpr std::string_view fname = "set_nuisance_shear_photoz"sv;
  debug("{}: {}", fname, errbegins);
  if (0 == redshift.shear_nbin) [[unlikely]] {
    critical(errorns2, fname, "shear_Nbin", 0);
    exit(1);
  }
  if (redshift.shear_nbin !=
      static_cast<int>(photoz_shift_s.n_elem)) [[unlikely]] {
    critical(errorsz1d, fname, erriiwz, photoz_shift_s.n_elem,
             redshift.shear_nbin);
    exit(1);
  }
  int cache_update = 0;
  for (int i=0; i<redshift.shear_nbin; i++) {
    if (!std::isfinite(photoz_shift_s(i))) [[unlikely]] {
      critical(errnance2, fname, i, errnance);
      exit(1);
    }
    if (fdiff(nuisance.photoz[0][0][i], photoz_shift_s(i))) {
      cache_update = 1;
      nuisance.photoz[0][0][i] = photoz_shift_s(i);
    }
  }
  if (1 == cache_update || 1 == force_cache_update_test) {
    nuisance.random_photoz_shear = RandomNumber::get_instance().get();
  }
  debug("{}: {}", fname, errends);
}

// ---------------------------------------------------------------------------
// Set the per-bin lens photo-z shift nuisance.photoz[1][0][i]
// (nz_lens_photoz shifts z before the stretch transform).
//
// Cache invalidation:
// bumps nuisance.random_photoz_clustering when any
// value changed (fdiff); unchanged input leaves the key alone.
//
// Validation: clustering_nbin set and equal to the input size, finite
// entries, else critical() + exit(1).
//
// Parameters:
//   photoz_shift_l - per-bin lens photo-z shifts (length clustering_nbin)
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void set_nuisance_clustering_photoz(vector photoz_shift_l)
{
  static constexpr std::string_view fname = "set_nuisance_clustering_photoz"sv;
  debug("{}: {}", fname, errbegins);
  if (0 == redshift.clustering_nbin) [[unlikely]] {
    critical(errorns2, fname, "clustering_Nbin", 0);
    exit(1);
  }
  if (redshift.clustering_nbin !=
      static_cast<int>(photoz_shift_l.n_elem)) [[unlikely]] {
    critical(errorsz1d, fname, erriiwz, photoz_shift_l.n_elem,
             redshift.clustering_nbin);
    exit(1);
  }

  int cache_update = 0;
  for (int i=0; i<redshift.clustering_nbin; i++) {
    if (!std::isfinite(photoz_shift_l(i))) [[unlikely]] {
      critical(errnance2, fname, i, errnance);
      exit(1);
    }
    if (fdiff(nuisance.photoz[1][0][i], photoz_shift_l(i))) {
      cache_update = 1;
      nuisance.photoz[1][0][i] = photoz_shift_l(i);
    }
  }
  if (1 == cache_update || 1 == force_cache_update_test) {
    nuisance.random_photoz_clustering = RandomNumber::get_instance().get();
  }
  debug("{}: {}", fname, errends);
}

// ---------------------------------------------------------------------------
// Set the per-bin lens photo-z stretch nuisance.photoz[1][1][i]
// (nz_lens_photoz rescales z around the fiducial bin mean
// redshift.clustering_zdist_z[ZDIST_MEAN] by 1/stretch).
//
// Cache invalidation:
// bumps nuisance.random_photoz_clustering when any
// value changed (fdiff); unchanged input leaves the key alone.
//
// Validation:
//   - clustering_nbin set and equal to the input size, else critical()
//     + exit(1);
//   - every width finite and positive, checked for the whole array
//     before any width changes.
//
// A bad width (for example a draw from the tail of a Gaussian prior)
// throws std::invalid_argument, which pybind11 maps to a Python
// ValueError. The sampler can reject the proposal without ending the
// process, and the previous widths and cache key stay in place.
//
// Parameters:
//   photoz_stretch_l - stretch factors in lens-bin order
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void set_nuisance_clustering_photoz_stretch(vector photoz_stretch_l)
{
  static constexpr std::string_view fname =
      "set_nuisance_clustering_photoz_stretch"sv;
  debug("{}: {}", fname, errbegins);

  if (0 == redshift.clustering_nbin) [[unlikely]] {
    critical(errorns2, fname, "clustering_Nbin", 0);
    exit(1);
  }
  if (redshift.clustering_nbin !=
      static_cast<int>(photoz_stretch_l.n_elem)) [[unlikely]] {
    critical(errorsz1d, fname, erriiwz, photoz_stretch_l.n_elem,
             redshift.clustering_nbin);
    exit(1);
  }

  // Validate all bins before writing any of them. Otherwise a rejected
  // later bin could leave new widths under the previous cache key.
  for (int i=0; i<redshift.clustering_nbin; i++) {
    if (!(photoz_stretch_l(i) > 0.0) ||
        !std::isfinite(photoz_stretch_l(i))) [[unlikely]] {
      throw std::invalid_argument(fmt::format(
          "{}: lens stretch in bin {} must be finite and positive", fname, i));
    }
  }

  int cache_update = 0;
  for (int i=0; i<redshift.clustering_nbin; i++) {
    if (fdiff(nuisance.photoz[1][1][i], photoz_stretch_l(i))) {
      cache_update = 1;
      nuisance.photoz[1][1][i] = photoz_stretch_l(i);
    }
  }
  if (1 == cache_update || 1 == force_cache_update_test) {
    nuisance.random_photoz_clustering = RandomNumber::get_instance().get();
  }
  debug("{}: Ends", "set_nuisance_clustering_photoz_stretch");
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
    critical(errornset, fname, "Ntable.Ntheta");
    exit(1);
  }
  if (!(Ntable.vt[RANGE_MAX] > Ntable.vt[RANGE_MIN]))  [[unlikely]] {
    critical(errornset, fname, "Ntable.vt[RANGE_MAX] and Ntable.vt[RANGE_MIN]");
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
// Validation: PCs set; dv as long as the loaded layout (IP::get_ndata);
// PC column count >= size of Q; PC row count == size of dv; else
// critical() + exit(1).
//
// Parameters:
//   Q  - PC amplitudes (one per principal component used)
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
    critical(errornset, fname, "baryon PCs");
    exit(1);
  }
  const matrix pcs = bs.get_pcs();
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
    critical(errorsz1d, fname, erriiwz, pcs.n_rows, dv.n_elem);
    exit(1);
  }
  for (int j=0; j<static_cast<int>(dv.n_elem); j++) {
    if (survey.get_mask(j)) {
      for (int i=0; i<static_cast<int>(Q.n_elem); i++) {
        dv(j) += Q(i) * pcs(j, i);
      }
    }
  }
  debug("{}: {}", fname, errends);
  return dv;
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
DataVectorLayout::DataVectorLayout(Space mode, std::string name)
    : space(mode), uses_band_centers(Space::fourier == mode),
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
    std::string name,
    int64_t count,
    bool enabled,
    std::vector<int> forced_zero_indices,
    double divisor
  )
{
  const int start = this->size();
  if (count < 0 || count > INT_MAX - start ||
      !(divisor > 0.) || !std::isfinite(divisor)) {
    critical("{}: invalid size or covariance divisor for {}",
             this->init_name, name);
    exit(1);
  }
  for (const auto& previous : this->blocks) {
    if (previous.name == name) {
      critical("{}: repeated block {}", this->init_name, name);
      exit(1);
    }
  }
  for (int row : forced_zero_indices) {
    if (row < 0 || row >= count) {
      critical("{}: invalid forced zero {} for {}", this->init_name, row, name);
      exit(1);
    }
  }
  this->blocks.push_back({std::move(name), static_cast<int>(count), start,
                          enabled, std::move(forced_zero_indices), divisor});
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

// The size of every block, in file order (the projects'
// compute_data_vector_*_sizes bindings).
std::vector<int> DataVectorLayout::sizes() const
{
  std::vector<int> result;
  for (const auto& entry : this->blocks) {
    result.push_back(entry.size);
  }
  return result;
}

// The 0-based offset of every block, in file order (the projects'
// compute_data_vector_*_starts bindings).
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
// The one measurement of the process: a function-local static, built at
// first use.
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
//     loader name, every block field and the bin pairs);
//   - kept_.empty(): a mask must be loaded.
//
// Any difference gives critical() + exit(1), with a request to call the
// loader (current.init_name) again.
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
  const bool same_bands = !current.uses_band_centers ||
    (like.Ncl > 0 && like.ell != nullptr &&
     this->band_centers_.size() == static_cast<size_t>(like.Ncl) &&
     std::equal(this->band_centers_.begin(), this->band_centers_.end(),
                like.ell));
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
    const DataVectorLayout& layout,
    const std::string& mask_file,
    const std::string& data_file,
    const std::string& cov_file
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
    if (like.Ncl <= 0 || like.ell == nullptr) {
      critical("{}: set the multipole bins first", this->layout_.init_name);
      exit(1);
    }
    this->band_centers_.assign(like.ell, like.ell + like.Ncl);
  }
  // A Python caller can catch a file parsing error. Never expose the
  // new mask without the corresponding measurements and inverse.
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
// Validation: critical() + exit(1) when the row count differs from the
// layout, the file has fewer than 2 columns, a flag is not exactly 0 or
// 1, or no row survives.
// ---------------------------------------------------------------------------
void IP::set_mask(const std::string& filename)
{
  const matrix table = read_table(filename);
  const int ndata = this->get_ndata();
  if (table.n_rows != static_cast<arma::uword>(ndata) || table.n_cols < 2) {
    critical("{}: inconsistent mask {}", this->layout_.init_name, filename);
    exit(1);
  }
  this->mask_.set_size(ndata);
  for (int i=0; i<ndata; i++) {
    const double flag = table(i,1);
    if (!std::isfinite(flag) || (flag != 0.0 && flag != 1.0)) {
      critical("{}: invalid mask at row {}: {}", filename, i, flag);
      exit(1);
    }
    this->mask_(i) = static_cast<int>(flag);
  }
  for (const auto& block : this->layout_.blocks) {
    if (!block.enabled && block.size > 0) {
      this->mask_.subvec(block.offset, block.offset + block.size - 1).zeros();
    }
    for (int row : block.forced_zero_indices) {
      this->mask_(block.offset + row) = 0;
    }
  }
  this->kept_ = arma::find(this->mask_ == 1);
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
// object.
//
// The doubles are stored exactly (scripts/make_synthetic_data.py writes
// them), so the inverse and every chi2 are bitwise those of the text file
// holding the same numbers.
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
  size_t header_length = 0;
  if (1 == major) {
    input_file.read(reinterpret_cast<char*>(lead + 8), 2);
    if (!input_file) [[unlikely]] {
      critical("{}: {}: truncated .npy header length", fname, file_name);
      exit(1);
    }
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
  if (header_length == 0 || header_length > max_header_bytes) [[unlikely]] {
    critical("{}: {}: invalid .npy header length {}",
             fname, file_name, header_length);
    exit(1);
  }
  std::string header(header_length, ' ');
  input_file.read(&header[0], static_cast<std::streamsize>(header_length));
  if (!input_file) [[unlikely]] {
    critical("{}: {}: truncated .npy header", fname, file_name);
    exit(1);
  }
  // the header is a python dict literal; compare it without whitespace
  std::string compact_header;
  for (const char c : header) {
    if (!std::isspace(static_cast<unsigned char>(c))) {
      compact_header += c;
    }
  }
  const size_t npacked = static_cast<size_t>(n)
                       * (static_cast<size_t>(n) + 1)/2;
  const std::string shape = fmt::format("'shape':({},)", npacked);
  if (std::string::npos == compact_header.find("'descr':'<f8'") ||
      std::string::npos == compact_header.find("'fortran_order':False") ||
      std::string::npos == compact_header.find(shape)) [[unlikely]] {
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
  size_t packed_index = 0;
  for (int i=0; i<n; i++) {
    for (int j=i; j<n; j++) {
      table(packed_index,0) = i;
      table(packed_index,1) = j;
      table(packed_index,2) = packed[packed_index];
      packed_index++;
    }
  }
  return table;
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
//   - a retained correlation matrix that is not positive definite, a
//     failed solve, or max |R R^-1 - I| >= 1e-8.
//
// The factorization, solve and residual run on one BLAS thread
// (set_blas_single_threaded, ScopedSerialAlgebra in basics_interface.hpp).
// ---------------------------------------------------------------------------
void IP::set_inv_cov(const std::string& cov_filename)
{
  static constexpr std::string_view fname = "IP::set_inv_cov"sv;
  const int ndata = this->get_ndata();
  const int retained = this->get_ndata_sqzd();
  matrix table = is_npy_file(cov_filename) ?
    read_npy_packed_upper_cov(cov_filename, ndata) :
    read_table(cov_filename);

  // --- 1. COLUMNS OF THE FILE FORMAT ---

  const int ncols = static_cast<int>(table.n_cols);
  // covariance = table(cov_row, col_a) [+ table(cov_row, col_b)]
  int col_a = -1;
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
  for (arma::uword cov_row=0; cov_row<table.n_rows; cov_row++) {
    const double raw_j = table(cov_row,0);
    const double raw_k = table(cov_row,1);
    if (!std::isfinite(raw_j) || !std::isfinite(raw_k) ||
        raw_j < 0.0 || raw_k < 0.0 ||
        raw_j >= ndata || raw_k >= ndata ||
        std::trunc(raw_j) != raw_j || std::trunc(raw_k) != raw_k) [[unlikely]] {
      critical("{}: cov file {} row {}: index ({}, {}) outside [0, {})",
        fname, cov_filename, cov_row, raw_j, raw_k, ndata);
      exit(1);
    }
    const int j = static_cast<int>(raw_j);
    const int k = static_cast<int>(raw_k);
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
    if (j == k) {
      this->cov_masked_(j,k) = value;
    }
    else {
      const double masked = value*this->mask_(j)*this->mask_(k);
      this->cov_masked_(j,k) = masked;
      this->cov_masked_(k,j) = masked;
    }
  }

  // --- 3. BLOCK DIVISORS AND VARIANCE CHECK ---

  // The file table is no longer needed. Each block divides its own
  // covariance by cov_divisor, then every row must have a positive,
  // finite variance; only a forced zero may have exactly 0.
  table.reset();
  for (const auto& block : this->layout_.blocks) {
    const int end = block.offset + block.size;
    if (block.cov_divisor != 1.0) {
      for (int j=block.offset; j<end; j++) {
        for (int i=block.offset; i<end; i++) {
          this->cov_masked_(i,j) /= block.cov_divisor;
        }
      }
    }
    for (int i=block.offset; i<end; i++) {
      const double variance = this->cov_masked_(i,i);
      if (variance > 0.0 && std::isfinite(variance)) {
        continue;
      }
      const auto& zeros = block.forced_zero_indices;
      if (variance == 0.0 &&
          std::find(zeros.begin(), zeros.end(), i - block.offset) !=
              zeros.end()) {
        continue;
      }
      critical("{}: non-positive variance {} at entry {} of {}",
        fname, variance, i, cov_filename);
      exit(1);
    }
  }

  // --- 4. INVERSE OF THE RETAINED BLOCK ---

  // Equilibrate in dimensionless correlation units:
  //   R_ab = C_ab / (sigma_a sigma_b),  sigma_a = sqrt(C_aa),
  // over the retained rows a, b. Check the Cholesky factorization and
  // solve residual with the BLAS team pinned to one.
  const matrix kept_covariance = this->get_cov_masked_sqzd();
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
    const vector& datavector,
    const DataVectorLayout& current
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
// The three stages of the mental model in generic_interface.hpp (above
// struct DataVectorBlock): build the layout, fill, calibrate and score.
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
// Parameters:
//   layout - the layout to extend; the CMB and cluster interfaces append
//            their blocks after these
//   space  - Space::real or Space::fourier
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void append_3x2pt_blocks(DataVectorLayout& layout, Space space)
{
  const bool real = Space::real == space;
  const int64_t bins = real ? Ntable.Ntheta : like.Ncl;
  layout.append("ss", (real ? 2 : 1)*bins*tomo.shear_Npowerspectra,
    like.probe[PROBE_SS]);
  layout.append("gs", bins*tomo.ggl_Npowerspectra, like.probe[PROBE_GS]);
  if (like.probe[PROBE_GS]) {
    for (int n=0; n<tomo.ggl_Npowerspectra; n++) {
      layout.bin_pairs.push_back({ZL(n), ZS(n)});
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
// Per block:
//   - ss, real space: xi_+ of every pair first, then xi_- of every pair
//     (xi_pm_tomo with +1 and -1); the xi_- rows start bins * pairs later.
//   - ss, Fourier space: one batch call returns EE and BB for every pair;
//     only EE is stored, and only in bands with ell < like.lmax_shear.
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
// Parameters:
//   dv     - full-length data vector, filled in place
//   layout - the layout used to build dv
//   space  - Space::real or Space::fourier (equal to layout.space)
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void fill_3x2pt_blocks(
    vector& dv,
    const DataVectorLayout& layout,
    Space space
  )
{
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

// ---------------------------------------------------------------------------
// Add the point mass, apply the shear calibration and zero the masked
// rows of the 3x2pt blocks.
//
// dv comes from fill_3x2pt_blocks or from an emulator: a prediction
// supplied by an emulator already has the full length. With m_i =
// nuisance.shear_calibration_m[i], the multiplicative shear bias of source
// bin i, each enabled block gets:
//   - ss: times (1 + m_i)(1 + m_j) for the source bins i, j of the pair,
//     on both the xi_+ and xi_- rows in real space;
//   - gs: in real space with point_mass, first the point-mass term
//     PointMass::get_pm(lens bin, source bin, theta) at the bin centers of
//     compute_binning_real_space; then times (1 + m) of the source bin;
//   - gg: no factor.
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
//     contamination set before the call is gone;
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
  if (predict == nullptr || !bs.is_scenarios_set()) [[unlikely]] {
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

  // The factorization runs on one thread (ScopedSerialAlgebra: the
  // OpenMP OpenBLAS resizes its team on every call outside a parallel
  // region, and its threaded factorizations can return wrong results).
  // The scope closes before the scenario loop below, whose data-vector
  // evaluations keep the full CosmoLike team.
  debug("{}: Cholesky Decomposition of the cov Matrix begins", fname);
  matrix chol_lower, inv_chol_lower;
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
  reset_bary_struct();
  cosmology.random = RandomNumber::get_instance().get();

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

} // end namespace cosmolike_interface
