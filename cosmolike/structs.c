#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "basics.h"
#include "structs.h"
#include "cosmolike/halo_model/halo.h"

#include "log.c/src/log.h"

// ---------------------------------------------------------------------------
// Shared state of the CosmoLike C core.
//
// The physics routines, numerical integrators and GSL callbacks use global
// structs to share the current model without passing many separate context
// pointers to each integrand. The declarations and units are in structs.h.
//
// Three kinds of state:
//   - limits gives physical integration and table bounds, such as the
//     minimum scale factor and the wavenumber, mass and radius ranges.
//   - Ntable describes numerical sampling: grid sizes, quadrature orders,
//     interpolation segments and refinement settings. Ntable.random tags
//     the numerical configuration. ntable_reset_epoch identifies a new
//     setup, whose accuracy boosts start again from the unboosted sizes.
//   - cosmology, redshift, nuisance, tomo, like, survey and
//     gg_kwin hold model inputs and survey configuration, with separate
//     cache keys for the relevant domains. The power and distance values
//     live with cosmology; their grid dimensions live with Ntable.
//
// Global initializers supply the process-wide unit constants, physical
// bounds and basic model defaults at startup. A full setup establishes the
// complete default sampling and model configuration. Resets release the
// owned arrays and FFTW plans, clear the state and refresh its cache tags.
// All setters and resets that change shared state must run serially,
// outside OpenMP parallel regions. Cache readers can then work in parallel.
// ---------------------------------------------------------------------------

// ===========================================================================
// CORE GLOBAL DEFINITIONS
// ===========================================================================

// One-loop C-FAST-PT power spectra, filled on demand in pt_cfastpt.c.
FPT FPTIA;     // tidal-alignment and tidal-torquing intrinsic alignments
FPT FPTbias;  // perturbative galaxy bias
FPT FPTkaiser; // nonlinear redshift-space distortion (Kaiser) terms

// Cosmological model and supplied tables.
// coverH0 and rho_crit are unit constants, not model parameters: they are
// set here, where the struct is defined, so they hold from program start,
// before any setup runs, and reset_cosmology_struct leaves them alone.
cosmopara cosmology =
{
  .coverH0 = 2997.92458,  // c/H0 in Mpc/h (c = 299792.458 km/s, H0 = 100 h)
  .rho_crit = 7.4775e+21, // 3 H0^2/(8 pi G) in M_sun/h per (c/H0)^3
  .pdelta_runmode = "Halofit",
  .pdelta_dispatch_type = -1
};

// Measured redshift distributions and their tomographic pair maps.
tomopara tomo;           // tomographic pair counts and exclusions
redshiftparams redshift; // source and lens redshift distributions n(z)

// Astrophysical model, likelihood selections and observed survey properties.
nuisanceparams nuisance; // astrophysical and observational parameters
likepara like;          // data-vector binning, probes and model choices
sur survey;             // survey footprint, object densities and shape noise

// The same physical bounds apply at process start and on every full reset:
//   a_min         - 1/(1+40), so line-of-sight integrals including CMB
//                   lensing reach z = 40.
//   k_cH0         - halo-model power range [2e-2, 3e6] in H0/c units.
//   halo_m        - [1e4, 1e17] solar masses/h, spanning dwarf-sized
//                   halos to the most massive halos.
//   halo_sigma_min - lower mass bound (1e-40 solar masses/h) for the
//                   variance table extension into the covariance tail.
//   halo_uks_c    - reserved concentration bounds [0.05, 100] for u_KS.
//   sigma_gauss_r - Gaussian smoothing radii [1e-3, 1e2] Mpc/h for the
//                   nonlinear radius used by Halofit and BiHalofit.
//   sigma_k       - FFTLog continuation range [1e-7, 1e25] h/Mpc for
//                   both variance windows, including the low-mass tail.
#define DEFAULT_LIMITS {                  \
  .a_min = 1.0/(1.0 + 40.0),              \
  .k_cH0 = {2.e-2, 3.e+6},                \
  .halo_m = {1.0e+4, 1.0e+17},            \
  .halo_sigma_min = 1.0e-40,              \
  .halo_uks_c = {0.05, 100.0},            \
  .sigma_gauss_r = {1.e-3, 1.e+2},        \
  .sigma_k = {1.e-7, 1.e25}               \
}

const lim limits = DEFAULT_LIMITS;

// Keep the same multipole defaults before and after initial_setup:
// use direct Limber quadrature below LMIN_tab and switch from the
// non-Limber projection to the Limber approximation at LMAX_NOLIMBER.
// The other requested sampling defaults are installed by reset_Ntable_struct.
enum { DEFAULT_LMIN_TAB = 20, DEFAULT_LMAX_NOLIMBER = 150 };
Ntab Ntable = {
  .LMIN_tab = DEFAULT_LMIN_TAB,
  .LMAX_NOLIMBER = DEFAULT_LMAX_NOLIMBER
};

// Interface helpers start with a stored epoch of 0, so even the first
// setup captures the unboosted sampling sizes. A full reset advances it.
uint64_t ntable_reset_epoch = 1;

// ===========================================================================
// CACHE-TAG GENERATOR
// ===========================================================================

// ---------------------------------------------------------------------------
// Issue a fresh 64-bit C-side cache tag, including across model setups.
//
// A cached table saves the tags of the structs on which it depends. A
// later read checks fdiff2(saved_tag, current_tag), which detects a changed
// tag without comparing whole input arrays. Zero denotes an uninitialized
// cache key; wrapping the counter to zero therefore aborts.
//
// The starting value 0x434f534d00000000 has "COSM" in its upper 32 bits,
// making C-issued tags recognizable. C++ RandomNumber draws can still
// produce any nonzero uint64_t, with a negligible chance of collision.
//
// Returns:
//   A fresh nonzero tag. The increment is atomic, so this generator
//   supports concurrent callers. Updating the structs themselves remains
//   a serial operation.
// ---------------------------------------------------------------------------
uint64_t cosmolike_next_tag(void)
{
  static uint64_t counter = UINT64_C(0x434f534d00000000);
  const uint64_t tag = __atomic_add_fetch(&counter, 1, __ATOMIC_RELAXED);
  if (0 == tag) {
    abort(); // the counter must never wrap to an uninitialized cache key
  }
  return tag;
}

// ===========================================================================
// PHYSICAL BOUNDS AND LIKELIHOOD CONFIGURATION
// ===========================================================================

// ---------------------------------------------------------------------------
// The lower and upper edges must be finite, positive and ordered.
// Report the name of the range that would otherwise produce an invalid
// integration grid. Only setup calls these checks.
// The range has the same const volatile view as bounds below.
// ---------------------------------------------------------------------------
static void check_limit_range(
    const char* name,       // field in limits
    const volatile double* range, // stored lower and upper bounds
    const double* expected) // bounds from DEFAULT_LIMITS
{
  const double lo = range[RANGE_MIN];
  const double hi = range[RANGE_MAX];
  if (!isfinite(lo) || !isfinite(hi) || !(0.0 < lo && lo < hi) ||
      lo != expected[RANGE_MIN] || hi != expected[RANGE_MAX]) {
    log_fatal("Invalid limits.%s = [%.17g, %.17g]", name, lo, hi);
    exit(1);
  }
}

// ---------------------------------------------------------------------------
// Check the stored bounds against their common initializer. In the
// const volatile view, const means setup may only read through bounds.
// Volatile requires the compiler to preserve the reads through that
// view, so setup loads the stored values even when the compiler knows
// the initializer. Physics calculations use the ordinary const object.
// ---------------------------------------------------------------------------
void check_limits_struct(void)
{
  static const lim expected = DEFAULT_LIMITS;
  const volatile lim* bounds = &limits;
  const double a = bounds->a_min;
  if (!isfinite(a) || !(0.0 < a && a < 1.0) || a != expected.a_min) {
    log_fatal("Invalid limits.a_min = %.17g", a);
    exit(1);
  }
  check_limit_range("k_cH0", bounds->k_cH0, expected.k_cH0);
  check_limit_range("halo_m", bounds->halo_m, expected.halo_m);
  check_limit_range("halo_uks_c", bounds->halo_uks_c, expected.halo_uks_c);
  check_limit_range("sigma_gauss_r", bounds->sigma_gauss_r,
                    expected.sigma_gauss_r);
  check_limit_range("sigma_k", bounds->sigma_k, expected.sigma_k);

  // The variance extension reaches masses below the ordinary halo grid.
  const double floor_mass = bounds->halo_sigma_min;
  if (!isfinite(floor_mass) || floor_mass != expected.halo_sigma_min ||
      !(0.0 < floor_mass && floor_mass < bounds->halo_m[RANGE_MIN])) {
    log_fatal("Invalid limits.halo_sigma_min = %.17g", floor_mass);
    exit(1);
  }
}
#undef DEFAULT_LIMITS

// ---------------------------------------------------------------------------
// Clear likelihood binning and model selections for a new data vector.
//
// Free the Fourier band-center array, clear probe flags, scale cuts and
// bias-model selections, and reset the projection choices. GG clustering
// defaults to non-Limber: correlations of narrow lens bins can depend
// strongly on radial modes that Limber neglects. Galaxy-galaxy lensing (GS)
// defaults to Limber for the broad lensing kernel.
//
// The halo defaults are Tinker 2010 for the mass function and linear halo
// bias, Bhattacharya 2013 for concentration, and the NFW density profile.
// The next likelihood setup installs its own binning and probe choices.
// Call serially outside OpenMP regions.
// ---------------------------------------------------------------------------
void reset_like_struct(void)
{
  // Clear the Fourier band definitions and any stored data-vector sizes.
  like.Ncl = 0;
  like.Ncos = 0;
  like.use_ggl_efficiency_zoverlap = 0;
  like.Ndata = 0;
  like.lrange[RANGE_MIN] = 0;
  like.lrange[RANGE_MAX] = 0;
  if (NULL != like.ell) {
    free(like.ell);
    like.ell = NULL;
  }

  // Remove the prior likelihood's angular and physical scale cuts.
  like.cosmax = 0;
  like.Rmin_bias = 0;
  like.Rmin_shear = 0;
  like.lmax_shear = 0;

  // Clear the selected correlations; the next data vector selects its probes.
  like.bias = 0;
  for (int i=0; i<10; i++) {
    like.probe[i] = 0;
  }

  // Keep radial modes for clustering and use Limber for lensing.
  like.adopt_limber[0] = 0; // gg
  like.adopt_limber[1] = 1; // gs

  // Initialize galaxy-bias and halo-model selections.
  for (int i=0; i<MAX_SIZE_ARRAYS; i++) {
    like.galaxy_bias_model[i] = 0;
    like.halo_model[i] = 0;
  }
  // halo.c model choices (halo.h macros, all 0), set by name so the
  // defaults are deliberate: the mass function, the halo bias, the
  // concentration and the density profile
  like.halo_model[0] = HMF_TINKER_2010;
  like.halo_model[1] = HALO_BIAS_TINKER_2010;
  like.halo_model[2] = CONCENTRATION_BHATTACHARYA_2013;
  like.halo_model[3] = HALO_PROFILE_NFW;
}

// ===========================================================================
// VARIANCE WORKSPACE RELEASES
// ===========================================================================

// ---------------------------------------------------------------------------
// Release the top-hat mass-variance workspace owned by cosmology.
//
// The workspace tabulates sigma^2(M,a) and d ln sigma/d ln M for total
// matter and (when supplied) cold matter plus baryons. It also holds
// the Mellin transform of the squared top-hat window, per-thread FFT
// and spline work arrays, and transform kernels (cosmo3D.c).
//
// Destroy the forward and inverse FFTW plans before freeing the buffers
// used by those plans. Each multidimensional array allocated by basics.c
// is a single block containing both row pointers and values, so one
// free per allocation releases all rows. Clear the pointers, capacities,
// grid coordinates and Ntable.sigma_fields_nmass. A second release is
// safe and the next sigma2_fields_build allocates a fresh workspace.
//
// Callers: changes to the grid/worker capacity in cosmo3D.c, and
// reset_variance_tables during setup. Destroy plans outside OpenMP.
// ---------------------------------------------------------------------------
void free_sigma_fields_workspace(void)
{
  // 1. Destroy FFTW plans while the scratch arrays they reference still exist.
  if (NULL != cosmology.sigma_fields_data_plan_forward) {
    fftw_destroy_plan((fftw_plan) cosmology.sigma_fields_data_plan_forward);
    cosmology.sigma_fields_data_plan_forward = NULL;
  }
  if (NULL != cosmology.sigma_fields_data_plan_inverse) {
    fftw_destroy_plan((fftw_plan) cosmology.sigma_fields_data_plan_inverse);
    cosmology.sigma_fields_data_plan_inverse = NULL;
  }

  // 2. Free the variance and mass-slope table.
  free(cosmology.sigma_fields_data_table);
  cosmology.sigma_fields_data_table = NULL;

  // 3. Release the transform kernels and per-thread work buffers.
  free(cosmology.sigma_fields_data_mellin);
  cosmology.sigma_fields_data_mellin = NULL;
  free(cosmology.sigma_fields_data_fft_real);
  cosmology.sigma_fields_data_fft_real = NULL;
  free(cosmology.sigma_fields_data_spline_work);
  cosmology.sigma_fields_data_spline_work = NULL;
  free(cosmology.sigma_fields_data_fft_modes);
  cosmology.sigma_fields_data_fft_modes = NULL;
  free(cosmology.sigma_fields_data_kernel);
  cosmology.sigma_fields_data_kernel = NULL;

  // 4. Empty the grid metadata so the next build allocates fresh storage.
  cosmology.sigma_fields_data_nthreads_cap = 0;
  cosmology.sigma_fields_data_lnk0 = 0.0;
  cosmology.sigma_fields_data_dlnk = 0.0;
  cosmology.sigma_fields_data_lnm0 = 0.0;
  cosmology.sigma_fields_data_lnm1 = 0.0;
  cosmology.sigma_fields_data_dlnm = 0.0;
  cosmology.sigma_fields_data_da = 0.0;
  Ntable.sigma_fields_nmass = 0;
}

// ---------------------------------------------------------------------------
// Release the Gaussian-smoothed variance workspace owned by cosmology.
//
// It stores sigma_G^2(R,a) and its radial slope. The inverse table of
// ln R versus ln sigma_G^2 solves sigma_G(R_NL,a) = 1, giving the
// nonlinear radius used by Halofit and BiHalofit. This workspace owns
// its own FFTW plans, kernels and per-thread FFT/spline arrays.
//
// Destroy the plans first, free the forward and inverse tables and
// scratch arrays, then clear pointers and grid metadata so rebuilding
// and repeated resets are safe. Three-point snapshots own deep copies
// and survive this release.
//
// Callers: grid/workspace changes in cosmo3D.c and reset_variance_tables.
// Call outside OpenMP, where FFTW plans can be safely destroyed.
// ---------------------------------------------------------------------------
void free_sigma_gauss_workspace(void)
{
  // 1. Destroy FFTW plans while the scratch arrays they reference still exist.
  if (NULL != cosmology.sigma_gauss_data_plan_forward) {
    fftw_destroy_plan((fftw_plan) cosmology.sigma_gauss_data_plan_forward);
    cosmology.sigma_gauss_data_plan_forward = NULL;
  }
  if (NULL != cosmology.sigma_gauss_data_plan_inverse) {
    fftw_destroy_plan((fftw_plan) cosmology.sigma_gauss_data_plan_inverse);
    cosmology.sigma_gauss_data_plan_inverse = NULL;
  }

  // 2. Free the variance and radial-slope table, and its inverse-radius tables.
  free(cosmology.sigma_gauss_data_table);
  cosmology.sigma_gauss_data_table = NULL;
  free(cosmology.sigma_gauss_data_inverse);
  cosmology.sigma_gauss_data_inverse = NULL;
  free(cosmology.sigma_gauss_data_inverse_y);
  cosmology.sigma_gauss_data_inverse_y = NULL;

  // 3. Release the transform kernels and per-thread work buffers.
  free(cosmology.sigma_gauss_data_fft_real);
  cosmology.sigma_gauss_data_fft_real = NULL;
  free(cosmology.sigma_gauss_data_spline_work);
  cosmology.sigma_gauss_data_spline_work = NULL;
  free(cosmology.sigma_gauss_data_fft_modes);
  cosmology.sigma_gauss_data_fft_modes = NULL;
  free(cosmology.sigma_gauss_data_kernel);
  cosmology.sigma_gauss_data_kernel = NULL;

  // 4. Empty the grid metadata so the next build allocates fresh storage.
  cosmology.sigma_gauss_data_nthreads_cap = 0;
  cosmology.sigma_gauss_data_lnk0 = 0.0;
  cosmology.sigma_gauss_data_dlnk = 0.0;
  cosmology.sigma_gauss_data_lnr0 = 0.0;
  cosmology.sigma_gauss_data_dlnr = 0.0;
  cosmology.sigma_gauss_data_da = 0.0;
}

// ---------------------------------------------------------------------------
// Release both FFTLog variance workspaces (top-hat and Gaussian).
//
// Called before replacing the cosmology struct on full reset. Ordinary
// MCMC cosmology updates on the same grids retain the FFTW plans and
// workspace arrays for reuse. Destruction must run serially; the check
// below aborts if the reset is attempted in an active OpenMP region.
// ---------------------------------------------------------------------------
void reset_variance_tables(void)
{
#ifdef _OPENMP
  // Destruction of FFTW plans must be serial.
  if (omp_in_parallel()) {
    log_fatal("reset_variance_tables must run outside OpenMP regions");
    exit(1);
  }
#endif
  free_sigma_fields_workspace();
  free_sigma_gauss_workspace();
}

// ===========================================================================
// GRID-METADATA HELPERS
// ===========================================================================

// ---------------------------------------------------------------------------
// Choose the linear or nonlinear dimensions, and update both together
// before issuing a new tag. When the sizes agree with the installed
// table, there is no numerical configuration change to record.
// ---------------------------------------------------------------------------
void set_power_grid_size(
    int linear, // 1 for the linear spectrum, 0 for nonlinear
    int nk,     // wavenumber nodes
    int nz      // redshift nodes
  )
{
  int* const k_count = linear ? &Ntable.lnPL_nk : &Ntable.lnP_nk;
  int* const z_count = linear ? &Ntable.lnPL_nz : &Ntable.lnP_nz;
  if (*k_count != nk || *z_count != nz) {
    *k_count = nk;
    *z_count = nz;
    Ntable.random = cosmolike_next_tag();
  }
}

// ---------------------------------------------------------------------------
// The owning table supplies the address of its Ntable node count. Use
// the same comparison when loading a new table and when clearing it.
// ---------------------------------------------------------------------------
void set_redshift_grid_size(
    int* count, // installed row count in Ntable
    int nz      // redshift nodes
  )
{
  if (*count != nz) {
    *count = nz;
    Ntable.random = cosmolike_next_tag();
  }
}

// ---------------------------------------------------------------------------
// Detect uniform pieces with a relative spacing tolerance of 1e-9.
// detect_uniform_segments (basics.c) writes the physical coordinates
// into their destination arrays. Keep temporary copies of the newly
// detected start indices and lengths so we can compare them with the
// installed layout before overwriting it. The detector checks the axis
// and segment capacity; invalid input terminates with a diagnostic.
// ---------------------------------------------------------------------------
void set_redshift_grid_segments(
    const double* z, // supplied redshift axis
    int nz,          // number of redshift nodes
    int* nseg,       // segment count in Ntable
    int* start,      // first node of each segment
    int* length,     // node count of each segment
    double* zmin,    // first redshift of each segment
    double* inv_dz,  // inverse spacing of each segment
    const char* name // table name for diagnostics
  )
{
  int first[MAX_GRID_SEGMENTS], nodes[MAX_GRID_SEGMENTS];
  const int count = detect_uniform_segments(
      z, nz, 1.e-9, MAX_GRID_SEGMENTS, first, nodes, zmin, inv_dz, name);

  // Compare the old and new layouts, then install the new segment indices.
  int changed = count != *nseg;
  for (int i=0; i<count; i++) {
    if (first[i] != start[i] || nodes[i] != length[i]) {
      changed = 1;
    }
    start[i] = first[i];
    length[i] = nodes[i];
  }
  *nseg = count;

  // Refresh the numerical tag only after detecting a layout change.
  if (changed) {
    Ntable.random = cosmolike_next_tag();
  }
}

// ===========================================================================
// MODEL, SAMPLE AND SURVEY RESETS
// ===========================================================================

// ---------------------------------------------------------------------------
// Release the cosmological model, supplied tables and derived variance.
//
// First free both variance workspaces, destroying FFTW plans before
// their owner is overwritten. Then free the linear total-matter and
// cold-matter-plus-baryon spectra, nonlinear spectrum, distance table,
// inverse distance buckets and growth table. Their installed counts
// and segment counts in Ntable are cleared, with Ntable.random refreshed
// if a grid was installed.
//
// Finally clear cosmology, preserve the process-wide conversion constants
// coverH0 and rho_crit, restore Halofit and renew cosmology.random. A normal
// MCMC update instead replaces cosmological inputs without tearing down
// the reusable FFTW plans. Call serially outside OpenMP.
// ---------------------------------------------------------------------------
void reset_cosmology_struct(void)
{
  // Release both FFT workspaces before overwriting their owner. Normal
  // MCMC power updates bypass this reset and reuse the plans.
  reset_variance_tables();

  // Each background or power table owns one block, including its rows.
  free(cosmology.lnP);       // nonlinear matter power spectrum
  free(cosmology.lnPL);      // linear total-matter power spectrum
  free(cosmology.lnPL_cb);   // linear cold dark matter plus baryon power
  free(cosmology.chi);       // distance-redshift relation
  free(cosmology.chi_bucket); // index for the inverse redshift-distance relation
  free(cosmology.G);         // growth factor and growth rate

  // The installed input dimensions cease to exist with their arrays.
  // An empty axis has no live segments. Its next setter writes every
  // start and length up to the new segment count.
  if (Ntable.lnP_nk || Ntable.lnPL_nk || Ntable.chi_nz || Ntable.G_nz) {
    Ntable.random = cosmolike_next_tag();
  }
  Ntable.lnP_nk = Ntable.lnP_nz = Ntable.lnP_z_nseg = 0;
  Ntable.lnPL_nk = Ntable.lnPL_nz = Ntable.lnPL_z_nseg = 0;
  Ntable.chi_nz = Ntable.chi_nbucket = Ntable.chi_z_nseg = 0;
  Ntable.G_nz = Ntable.G_z_nseg = 0;

  // The two unit conversions belong to the whole process.
  cosmology = (cosmopara) {
    .coverH0 = cosmology.coverH0,
    .rho_crit = cosmology.rho_crit,
    .pdelta_runmode = "Halofit",
    .pdelta_dispatch_type = -1,
    .random = cosmolike_next_tag()
  };
}

// ---------------------------------------------------------------------------
// Clear tomographic spectrum counts and the lens-source exclusion list.
//
// Free the GGL exclusions (tomo.ggl_exclude) and issue a new
// tomo.random_ggl tag. GGL pair-index maps and dependent galaxy-galaxy
// lensing tables can then rebuild for a new set of pairs.
// Call serially outside OpenMP.
// ---------------------------------------------------------------------------
void reset_tomo_struct(void)
{
  tomo.shear_Npowerspectra = 0;
  tomo.clustering_Npowerspectra = 0;
  tomo.ggl_Npowerspectra = 0;
  if (NULL != tomo.ggl_exclude) {
    free(tomo.ggl_exclude);
    tomo.ggl_exclude = NULL;
  }
  tomo.N_ggl_exclude = 0;
  tomo.random_ggl = cosmolike_next_tag();
}

// ---------------------------------------------------------------------------
// Clear the source and lens redshift distributions used by projections.
//
// Free both n(z) input tables, reset per-sample bin counts, support limits,
// and fiducial lens-bin means (used as photo-z stretch pivots). Renew
// redshift.random_shear and redshift.random_clustering. Clear the two
// installed n(z) grid sizes through set_redshift_grid_size, which also
// renews Ntable.random if either size was nonzero.
// Call serially outside OpenMP.
// ---------------------------------------------------------------------------
void reset_redshift_struct(void)
{
  redshift.random_shear = cosmolike_next_tag();
  redshift.random_clustering = cosmolike_next_tag();

  // Source sample: clear bin selection, release its n(z) table and grid,
  // then clear the redshift limits of the whole sample.
  redshift.shear_nbin = 0;
  redshift.shear_photoz = 0;
  if (NULL != redshift.shear_zdist_table) {
    free(redshift.shear_zdist_table);
    redshift.shear_zdist_table = NULL;
  }
  redshift.shear_zdist_table_nbin = 0;
  set_redshift_grid_size(&Ntable.shear_nzbins, 0);
  redshift.shear_zdist_zall[RANGE_MIN] = 0.0;
  redshift.shear_zdist_zall[RANGE_MAX] = 0.0;

  // Lens sample: clear its selection, n(z) grid, table and redshift limits.
  redshift.clustering_nbin = 0;
  set_redshift_grid_size(&Ntable.clustering_nzbins, 0);
  if (NULL != redshift.clustering_zdist_table) {
    free(redshift.clustering_zdist_table);
    redshift.clustering_zdist_table = NULL;
  }
  redshift.clustering_zdist_table_nbin = 0;
  redshift.clustering_photoz = 0;
  redshift.clustering_zdist_zall[RANGE_MIN] = 0.0;
  redshift.clustering_zdist_zall[RANGE_MAX] = 0.0;

  // Clear the support of every possible bin. The third row of the lens
  // array stores the fiducial mean redshift used as the pivot when photo-z
  // stretches change the width of that bin.
  for (int i=0; i<MAX_SIZE_ARRAYS; i++) {
    redshift.shear_zdist_z[RANGE_MIN][i] = 0.0;
    redshift.shear_zdist_z[RANGE_MAX][i] = 0.0;
    redshift.clustering_zdist_z[RANGE_MIN][i] = 0.0;
    redshift.clustering_zdist_z[RANGE_MAX][i] = 0.0;
    redshift.clustering_zdist_z[ZDIST_MEAN][i] = 0.0;
  }
}

// ---------------------------------------------------------------------------
// Clear the survey area, densities, noise, magnitude limit and name.
//
// Retain the geometric unit conversions: area in square degrees to
// steradians, and angular number density per square arcminute to per
// steradian. The next survey setup supplies the observed quantities.
// Call serially outside OpenMP.
// ---------------------------------------------------------------------------
void reset_survey_struct(void)
{
  survey.area = 0.0;
  survey.n_gal = 0.0;
  survey.sigma_e = 0.0;
  // ARCMIN_TO_RAD = pi/(180*60), one arcminute in radians:
  // 3600 arcmin^2 per deg^2 times its square converts deg^2 to radian^2,
  // and its inverse square converts per-arcmin^2 to per-radian^2
  survey.area_conversion_factor =
    60.0 * 60.0 * ARCMIN_TO_RAD * ARCMIN_TO_RAD;
  survey.n_gal_conversion_factor =
    1.0 / ARCMIN_TO_RAD / ARCMIN_TO_RAD;
  survey.n_lens = 0.0;
  survey.m_lim = 0.0;
  survey.name[0] = '\0';
}

// ---------------------------------------------------------------------------
// Restore the default astrophysical and observational nuisance state.
//
// Refresh the independent cache keys for intrinsic alignments
// (including halo-model IA), source and lens photo-z, galaxy bias and
// gas. Clear the nuisance arrays,
// except photo-z stretches, whose unit value leaves n(z) unchanged.
// Reset the IA model to the default NLA and C-FAST-PT settings and
// the Bridle & King normalization C_1 rho_crit = 0.01389.
// Call serially outside OpenMP.
// ---------------------------------------------------------------------------
void reset_nuisance_struct(void)
{
  // Each nuisance domain invalidates its caches with a new key.
  nuisance.random_ia = cosmolike_next_tag();
  nuisance.random_photoz_shear = cosmolike_next_tag();
  nuisance.random_photoz_clustering = cosmolike_next_tag();
  nuisance.random_galaxy_bias = cosmolike_next_tag();
  nuisance.random_gas = cosmolike_next_tag();

  // Zero the nuisance amplitudes and shifts. The photoz array is
  // indexed as [sample][parameter][bin], with one sample for sources
  // and one for lenses. A stretch multiplies the redshift width, so
  // its identity value is 1.0. The additive shift defaults to 0.0.
  for (int i=0; i<MAX_SIZE_ARRAYS; i++) {
    nuisance.shear_calibration_m[i] = 0.0;
    nuisance.gc[i] = 0.0;
    nuisance.gas[i] = 0.0;
    nuisance.ia_halo[i] = 0.0;
    nuisance.ia_red[i] = 0.0;
    nuisance.ia_hod[i] = 0.0;
    for (int j=0; j<MAX_SIZE_ARRAYS; j++) {
      nuisance.ia[i][j] = 0.0;
      nuisance.gb[i][j] = 0.0;
      nuisance.hod[i][j] = 0.0;

      // Set each redshift-bin entry of the current sample and parameter.
      for (int k=0; k<MAX_SIZE_ARRAYS; k++) {
        if (PHOTOZ_STRETCH == j) {
          nuisance.photoz[i][j][k] = 1.0;
        } // photo-z stretch
        else {
          nuisance.photoz[i][j][k] = 0.0;
        }
      }
    }
  }

  // IA defaults: no IA (nuisance.IA = NO_IA), the NLA model, the C
  // FAST-PT path, and the NLA normalization C_1 rho_crit = 0.01389
  // (Bridle & King 2007: C_1 = 5e-14 (h^2 M_sun/Mpc^3)^-1 and
  // rho_crit = 2.775e11 h^2 M_sun/Mpc^3 give 0.0139)
  nuisance.oneplusz0_ia = 0.0;
  nuisance.c1rhocrit_ia = 0.01389;
  nuisance.IA = 0;
  nuisance.IA_MODEL = 0;
  nuisance.IA_code = 0; // 0 = CFASTPT; 1 = PyFASTPT
}

// ===========================================================================
// VARIANCE DEFAULTS AND NUMERICAL GRID RESET
// ===========================================================================

// ---------------------------------------------------------------------------
// Share one source for the variance resolutions used by the two-point
// and three-point setups. This helper writes only through grid, so it
// can initialize a private copy just as it initializes the global Ntable.
// ---------------------------------------------------------------------------
void set_default_variance_grids(Ntab* grid)
{
  grid->N_a      = 256;   // a nodes: lensing efficiency, sigma^2(M, a)
  grid->N_M[NODES_DENSE]      = 1024;  // ln M nodes of sigma^2(M)
  grid->sigma_gauss_nr = 256;   // sigma_G^2/slope lnR nodes
  grid->sigma_gauss_na = 256;   // sigma_G^2/slope a rows
  grid->sigma_gauss_ninv = 256; // inverse-table nodes per a row
}

// ---------------------------------------------------------------------------
// Restore requested sampling, refinements and switches, then invalidate
// the tables. Installed power, distance and growth counts describe live
// arrays until a setter replaces them or reset_cosmology_struct frees them.
//
// Callers: initial_setup (generic_interface.cpp) and its standalone
// counterpart threepcf_core_initial_setup (3pcf/threepcf.c), at the
// start of a setup. It writes globals: call it outside OpenMP parallel
// regions.
//
// It also advances the setup counter ntable_reset_epoch (structs.h).
// Cache consequences, even when the new setup keeps the same defaults:
//   - the accuracy boost of each interface (and the local refinements
//     that share its grids) captures the unboosted sizes again at its
//     next call;
//   - each n(z) sample setter reloads its table.
// A boost inside one setup changes only the table cache key,
// Ntable.random.
// ---------------------------------------------------------------------------
void reset_Ntable_struct(void)
{
  // Table-size defaults. Sizes on hot SIMD/OpenMP grids are multiples
  // of 8 (cache line, AVX2 width, common 4/8-thread teams); refinement
  // factors and physical counts need not be.
  // 1. Advance the setup epoch so accuracy setters capture new baselines.
  ++ntable_reset_epoch;

  // 2. Multipole and real-space projection limits and cache tag.
  Ntable.LMAX     = 100000;
  Ntable.LMIN_tab = DEFAULT_LMIN_TAB;
  Ntable.LMAX_NOLIMBER = DEFAULT_LMAX_NOLIMBER;
  Ntable.random   = cosmolike_next_tag();
  Ntable.NL_Nell_block = 0;

  // The next real-space binning setup installs the angular range in radians.
  Ntable.vt[RANGE_MIN] = 0.0;
  Ntable.vt[RANGE_MAX] = 0.0;

  // 3. Mass-variance and lensing-efficiency grids.
  set_default_variance_grids(&Ntable);
  Ntable.N_a_refinement = 1; // init_lensing_efficiency_refinement

  // Wavenumber sampling for power and halo-model tables.
  Ntable.N_k_lin  = 512;   // no core file reads it
  Ntable.N_k_nlin = 512;   // ln k nodes of the halo-model power tables

  // Requested multipole and angular lookup-grid resolutions.
  Ntable.N_ell[NODES_DENSE]    = 512;   // ell nodes of the C_l tables
  Ntable.N_ell[NODES_COARSE] = 192; // ss/gs table coarse grid; 0 = exact
  // Ntheta: number of real-space angular bins (init_binning_real_space
  // sets it); cosmo2D.c's real-space projections and set_bin_average in
  // basics.c read it
  Ntable.Ntheta   = 256;

  // N_M[NODES_COARSE]: no table reads this slot (structs.h); the FFTLog
  // variance of cosmo3D.c fills every N_M[NODES_DENSE] node itself
  Ntable.N_M[NODES_COARSE] = 192;

  // 4. Halo-model interpolation and quadrature grids.
  Ntable.halo_uks_n[UKS_N_LNC] = 40; // u_KS coarse ln c nodes (not compiled)
  Ntable.halo_uks_n[UKS_N_LNZ] = 64; // u_KS coarse ln z nodes (not compiled)
  Ntable.halo_nfw_n = 131072; // u_nfw_c exact dense ln t nodes (halo.c)
  Ntable.halo_spline_pad = 6; // halo.c coarse spline padding nodes
  Ntable.halo_uks_m[UKS_M_LNC2D] = 12;     // u_KS dense refinement: ln c (2D)
  Ntable.halo_uks_m[UKS_M_W] = 32;         // u_KS dense refinement: w
  Ntable.halo_uks_m[UKS_M_LNZ] = 16;       // u_KS dense refinement: ln z
  Ntable.halo_uks_m[UKS_M_LNY] = 115;      // u_KS dense refinement: ln y
  Ntable.halo_uks_m[UKS_M_LNC1D] = 70;     // u_KS dense refinement: ln c (1D)

  // tinker_alpha normalization for HMF_TINKER_2010: evaluate on coarse
  // scale-factor nodes and spline-interpolate onto the dense lookup grid.
  Ntable.halo_hmf_n[NODES_COARSE][HMF_TINKER_2010] = 128;
  Ntable.halo_hmf_n[NODES_DENSE][HMF_TINKER_2010] = 4096;

  Ntable.halo_nm = 64;       // mass quadrature nodes at high_def_integration = 0
                             // measured chi^2 convergence sets the floor to 64
  Ntable.halo_nk_step = 4;   // coarse ln k step at high_def_integration = 0
  Ntable.halo_na_lens = 51;  // p_gm/p_gg a nodes per lens bin
  Ntable.halo_ia_lmax = 6;   // halo IA: Fortuna et al. 2021 (l <= 6)
  Ntable.halo_ia_na = 51;    // halo IA a nodes over the source range

  // 5. Non-Limber FFTLog sampling and early-exit tolerances.
  Ntable.NL_Nchi  = 512;   // chi nodes of the non-Limber FFTLog grid
  Ntable.NL_Nchi_boost = 1.0; // init_nonlimber_accuracy_boost
  Ntable.NL_zmax = 4.0; // init_nonlimber_zmax; independent of sampling boosts
  // Once the relative difference between the non-Limber and Limber
  // predictions becomes small enough, use the Limber approximation for
  // the rest of that bin's projection. See w_gg_tomo and w_gammat_tomo
  // in cosmo2D.c for the different tolerance choices.
  Ntable.NL_tol_gg = 0.002;
  Ntable.NL_tol_gs = 0.01;

  // 6. Global accuracy boost and line-of-sight quadrature levels.
  Ntable.accuracy_boost = 1.0; // init_accuracy_boost
  Ntable.high_def_integration = 0;

  // Per-probe quadrature multipliers (init_accuracy_boost): 1 keeps the
  // order of the high_def_integration ladder
  Ntable.integration_accuracy_ss = 1.0;
  Ntable.integration_accuracy_gs = 1.0;
  Ntable.integration_accuracy_gg = 1.0;

  // 7. C-FAST-PT perturbation-theory output grid controls.
  Ntable.FPTboost = 0;
  Ntable.FPT_refinement = 1; // init_fastpt_refinement

  // 8. Scale-cut response grids.
  Ntable.dCX_dlnk_nlnk[NODES_DENSE] = 256;
  Ntable.dCX_dlnk_k[RANGE_MIN] = 1.e-5;
  Ntable.dCX_dlnk_k[RANGE_MAX] = 1.e2;

  // Coarse exact ln k nodes of the dC_X/dlnk tables, half the dense
  // grid, bicubic upsampled to it (structs.h); 0 = exact on every node
  Ntable.dCX_dlnk_nlnk[NODES_COARSE] = 128;

  // 9. Redshift distribution preparation and interpolation.
  Ntable.nz_fine_sampling_factor = 5; // n(z) fine-sampling (uniform grid)
  Ntable.photoz_histogram_akima = 0; // 0: midpoint, 1: histogram + Akima
  // The preparation factor selects a model, independently of accuracy.
  Ntable.photoz_histogram_akima_factor = 3;
  Ntable.photoz_interpolation_type = 0; // 0: cspline, 1: linear, 2+: steffen
  Ntable.photoz_zmid_convention = 0;    // 0: z column = Z_LOW (left
                                        // edges); 1: Z_MID (points)

  // The remaining FAST-PT setting controls the convolution grid. A
  // ratio of 1.0 uses the output grid for the convolution as well.
  Ntable.FPT_internal_accuracy_boost = 0.5;
}

// ===========================================================================
// AUXILIARY PROJECTION STATE AND INSPECTION
// ===========================================================================

// ---------------------------------------------------------------------------
// Projection model switches and inspection functions.
//
// These choices select the physical and numerical models used by the
// two-point integrators (structs.h). reset_cosmo2D_switches restores the
// startup values. C++ interfaces, Python bindings and standalone tests
// inspect the live choices through read-only getters below, including
// the current FKEM multipole cap and the measured cross-bin pair list,
// without depending on the core struct layout.
// ---------------------------------------------------------------------------
// Galaxy bias and the optional halo intrinsic-alignment model.
int include_HOD_GX = 0; // 0 or 1
int include_halo_IA = 0; // 0 or 1

// Non-Limber clustering engine, rank and multipole cap.
int use_lowrank_DD_GG = 0;    // 0 or 1
int lowrank_DD_GG_nrank = 5;  // 1..16
int lowrank_DD_GG_lmax = 150; // 32..Ntable.LMAX
int use_nonlinear_kaiser_GG = 0; // 0 or 1

// Temporary wavenumber window used when constructing scale cuts.
gg_kwinpara gg_kwin = {0};

// the measured cross pairs (set_gg_cross_pairs): bin indices with
// pair_i < pair_j, in the data-vector's gg-cross block order
int gg_cross_npairs = 0;
int gg_cross_i[GG_CROSS_MAX_PAIRS];
int gg_cross_j[GG_CROSS_MAX_PAIRS];

// Report the galaxy spectra model installed by init_include_HOD_GX.
int get_include_HOD_GX(void)
{
  return include_HOD_GX;
}

// Report the halo intrinsic-alignment switch installed by init_include_halo_IA.
int get_include_halo_IA(void)
{
  return include_halo_IA;
}

// Report the low-rank engine switch installed by init_lowrank_nonlimber_gg.
int get_use_lowrank_DD_GG(void)
{
  return use_lowrank_DD_GG;
}

// Report the rank parameter from init_lowrank_nonlimber_gg.
int get_lowrank_DD_GG_nrank(void)
{
  return lowrank_DD_GG_nrank;
}

// Report the FKEM cap from init_lmax_nonlimber without exposing Ntab.
int get_lmax_nonlimber(void)
{
  return Ntable.LMAX_NOLIMBER;
}

// Report the low-rank multipole cap from init_lowrank_nonlimber_gg.
int get_lowrank_DD_GG_lmax(void)
{
  return lowrank_DD_GG_lmax;
}

// Report the nonlinear velocity-spectrum flag from set_nonlinear_kaiser_GG.
int get_use_nonlinear_kaiser_GG(void)
{
  return use_nonlinear_kaiser_GG;
}

// Report the measured pair count supplied by set_gg_cross_pairs.
int get_gg_cross_npairs(void)
{
  return gg_cross_npairs;
}

// Expose the first lens-bin indices in the installed pair order.
const int* get_gg_cross_bins_i(void)
{
  return gg_cross_i;
}

// Expose the corresponding second lens-bin indices.
const int* get_gg_cross_bins_j(void)
{
  return gg_cross_j;
}

// ---------------------------------------------------------------------------
// Disable the optional wavenumber window for GG clustering projections.
//
// Release its pair-dependent Kpair table, clear the configuration and
// renew gg_kwin.nonce so cached cross-pair projections can invalidate.
// Call serially outside OpenMP.
// ---------------------------------------------------------------------------
void reset_gg_kwin_struct(void)
{
  free(gg_kwin.Kpair);
  gg_kwin = (gg_kwinpara){0};
  gg_kwin.nonce = cosmolike_next_tag();
}

// ---------------------------------------------------------------------------
// Clear the list of measured off-diagonal clustering pairs.
//
// Both bin-index arrays and the pair count are reset. The next survey
// configuration can supply its own selected bin pairs.
// Call serially outside OpenMP.
// ---------------------------------------------------------------------------
void reset_gg_cross_pairs(void)
{
  gg_cross_npairs = 0;
  for (int i=0; i<GG_CROSS_MAX_PAIRS; i++) {
    gg_cross_i[i] = 0;
    gg_cross_j[i] = 0;
  }
}

// ---------------------------------------------------------------------------
// Restore the default two-point projection switches: perturbative
// galaxy bias, no halo-model IA, the standard FKEM non-Limber engine
// and linear Kaiser redshift-space distortions. Also restore the
// rank and multipole cap for the optional low-rank GG path.
// Call serially outside OpenMP.
// ---------------------------------------------------------------------------
void reset_cosmo2D_switches(void)
{
  include_HOD_GX = 0;
  include_halo_IA = 0;
  use_lowrank_DD_GG = 0;
  lowrank_DD_GG_nrank = 5;
  lowrank_DD_GG_lmax = 150;
  use_nonlinear_kaiser_GG = 0;
}

// ===========================================================================
// FULL CORE SETUP RESET
// ===========================================================================

// ---------------------------------------------------------------------------
// Master reset of the shared two-point C model and numerical state.
//
// Standalone C drivers and tests use this sequence, matching the shared
// state reset in initial_setup (generic_interface.cpp). Release installed
// redshift and cosmological inputs before checking the fixed bounds
// and the requested sampling defaults. The resets refresh their cache
// tags, and reset_Ntable_struct advances ntable_reset_epoch. A subsequent
// model setup can then install new tables, probes and nuisance parameters.
//
// Cluster, CMB and baryon state have their own probe-specific resets.
// Call this entire sequence serially outside OpenMP regions.
// ---------------------------------------------------------------------------
void reset_core_structs(void)
{
  // 1. Release installed inputs, clear the sample and nuisance parameters,
  // and invalidate model-dependent tables.
  reset_redshift_struct();
  reset_nuisance_struct();
  reset_cosmology_struct();
  reset_tomo_struct();

  // 2. Check the fixed bounds and restore the requested numerical grids.
  check_limits_struct();
  reset_Ntable_struct();

  // 3. Clear the likelihood and survey setup and restore projection defaults.
  reset_like_struct();
  reset_survey_struct();
  reset_gg_cross_pairs();
  reset_gg_kwin_struct();
  reset_cosmo2D_switches();
}
