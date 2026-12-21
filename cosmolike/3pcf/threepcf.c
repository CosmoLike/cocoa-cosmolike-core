#include <math.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "threepcf.h"
#include "physics_grid_3pcf.h"
#include "cosmolike/basics.h"
#include "cosmolike/structs.h"
#include "cosmolike/IA.h"
#include "cosmolike/cosmo3D.h"
#include "cosmolike/halo_model/halo.h"
#include "cosmolike/baryons.h"
#include "cosmolike/pt_cfastpt.h"
#include "log.c/src/log.h"
#include <complex.h>
#include <gsl/gsl_sf_bessel.h>
#include <float.h>
#include <stddef.h>
#include "simde/x86/sse2.h"
#ifdef _OPENMP
#include <omp.h>
#endif

// threepcf.c: the C functions of the three-point (3PCF) module that sit
// outside the physics model of physics_3pcf.c. Four uppercase banners
// divide the file into two halves.
//
// - Bridge (first two banners). These functions read and write
//   Cosmolike's global structs (cosmology, redshift, nuisance, Ntable)
//   and this file's static bridge state. They assemble the input that
//   the immutable physics model is created from.
// - Kernels (last two banners). The aperture-mass and bin-averaged xi
//   functions read only their arguments, flat C arrays the caller owns,
//   and write only the caller's outputs. They read no global struct.
//
// SIMD (single instruction, multiple data) applies one operation to
// several numbers at once; each number occupies a vector position
// called a lane. The kernels use v2d, two doubles side by side, through
// SIMDe: a header library that maps each operation to the processor's
// vector instructions when they exist and to portable C otherwise.

// ===========================================================================
// CORE-STRUCT BRIDGE OF THE THREE-POINT PHYSICS MODEL
// ===========================================================================
// threepcf.h states the contract. The bridge reads the global Cosmolike
// structs, adapts units and layout once at the boundary, and assembles
// the physics_input_3pcf that the immutable three-point model is created
// from. Everything that depends on the struct layout lives here, not in
// the model files.
//
// The bridge has five parts, in order:
//   1. the variance snapshot;
//   2. local helpers and the variance-sampling controls;
//   3. the supplied-tier setters;
//   4. the struct-read conversions and the cached-input factory;
//   5. the core struct installers, which fill the structs without
//      calling the C++ physics setters.

// ---------------------------------------------------------------------------
// Variance snapshot: copy smoothing quantities out of the shared
// variance tables that cosmo3D.c builds from the installed linear
// power spectrum.
//
// The first read of each quantity on this thread builds its table
// once; this function then copies the requested values and returns.
// It never installs a cosmology and never returns a pointer into a
// mutable cache, so the copied values stay valid after the global
// cosmology moves on, and halo callers can request their own redshift
// and mass nodes without a second interpolation layer.
//
// reference_rho fixes the smoothing-radius convention
//
//   R^3 = 3 M / (4 pi reference_rho).
//
// Each query mass is rescaled by core_rho / reference_rho, so sigma(M)
// is evaluated at the radius the caller's convention implies. Zero
// selects the core matter density itself, which makes the rescaling
// factor one.
//
// Refuses (log_fatal + exit): a call inside an OpenMP parallel
// region, a request with no output at all, missing output buffers for
// a requested block, a missing linear power table, non-increasing
// node arrays, redshifts outside [0, 1/a_min - 1], and masses whose
// density-adjusted values leave the shared table range.
//
// Returns the core matter density rho_crit * Omega_m in
// (Msun/h) / (Mpc/h)^3, so a caller can convert between mass
// conventions with the same factor the rescaling used.
// ---------------------------------------------------------------------------
double threepcf_core_variance_snapshot(
  const int nz, // redshift count
  const double* z, // increasing nonnegative redshifts [nz]
  const int nmass, // mass count; zero omits halo outputs
  const double* mass, // masses [nmass], Msun/h
  const double reference_rho, // reference density; zero uses core rho_m
  const int include_fit, // 1 copies Gaussian radius and slope plus sigma8
  double* rnl, // nonlinear Gaussian radius [nz], Mpc/h
  double* neff, // effective Gaussian spectral slope [nz]
  double* sigma8, // top-hat rms at 8 Mpc/h [nz]
  double* halo_sigma2, // variance [nz,nmass]
  double* halo_dlnsigma_dlnm // d ln sigma/d ln M [nz,nmass]
)
{
#ifdef _OPENMP
  if (0 != omp_in_parallel()) {
    log_fatal(
      "threepcf variance snapshot must run outside OpenMP regions");
    exit(1);
  }
#endif
  if (1 > nz
      || NULL == z
      || 0 > nmass
      || (0 != include_fit
          && 1 != include_fit)) {
    log_fatal(
      "threepcf variance snapshot needs redshifts, nonnegative mass count "
      "and include_fit equal to zero or one");
    exit(1);
  }
  if (0 == nmass
      && 0 == include_fit) {
    log_fatal(
      "threepcf variance snapshot requests no output");
    exit(1);
  }
  if (1 == include_fit
      && (NULL == rnl
          || NULL == neff
          || NULL == sigma8)) {
    log_fatal(
      "threepcf variance snapshot needs all three fit output buffers");
    exit(1);
  }
  if (0 < nmass
      && (NULL == mass
          || NULL == halo_sigma2
          || NULL == halo_dlnsigma_dlnm)) {
    log_fatal(
      "threepcf variance snapshot needs masses and both halo outputs");
    exit(1);
  }
  if (nmass > 0 && nz > INT_MAX/nmass) {
    log_fatal(
      "threepcf variance snapshot exceeds the allocator count");
    exit(1);
  }
  if (!isfinite(reference_rho)
      || 0.0 > reference_rho
      || NULL == cosmology.lnPL
      || 2 > Ntable.lnPL_nk
      || 2 > Ntable.lnPL_nz) {
    log_fatal(
      "threepcf variance snapshot needs finite nonnegative reference_rho "
      "and an installed linear power table");
    exit(1);
  }

  const double core_rho = cosmology.rho_crit
    /pow(cosmology.coverH0, 3.0)*cosmology.Omega_m;
  if (!isfinite(core_rho)
      || 0.0 >= core_rho) {
    log_fatal(
      "threepcf variance snapshot needs a positive core matter density");
    exit(1);
  }
  const double mass_factor = 0.0 == reference_rho
    ? 1.0 : core_rho/reference_rho;
  const double zmax = 1.0/limits.a_min - 1.0;
  for (int iz=0; iz<nz; iz++) {
    if (!isfinite(z[iz])
        || 0.0 > z[iz]
        || zmax < z[iz]
        || (0 < iz
            && z[iz - 1] >= z[iz])) {
      log_fatal(
        "threepcf variance snapshot redshifts must increase within [0,%g]",
        zmax);
      exit(1);
    }
  }
  for (int im=0; im<nmass; im++) {
    const double query_mass = mass[im]*mass_factor;
    if (!isfinite(mass[im])
        || 0.0 >= mass[im]
        || (0 < im
            && mass[im - 1] >= mass[im])
        || !isfinite(query_mass)
        || limits.halo_sigma_min > query_mass
        || limits.halo_m[RANGE_MAX] < query_mass) {
      log_fatal(
        "threepcf variance snapshot masses must increase and their density-"
        "adjusted values must lie in [%g,%g] Msun/h",
        limits.halo_sigma_min, limits.halo_m[RANGE_MAX]);
      exit(1);
    }
  }

  // Reading on this thread builds each required table once. All returned
  // arrays are explicit copies, so the consuming covariance can later run
  // in parallel while another live model still owns earlier results.
  for (int iz=0; iz<nz; iz++) {
    const double a = 1.0/(1.0 + z[iz]);
    if (1 == include_fit) {
      rnl[iz] = rnl_gauss(a);
      neff[iz] = neff_gauss(a);
      sigma8[iz] = sigma8_matter(a);
    }
    for (int im=0; im<nmass; im++) {
      const size_t index = (size_t)iz*nmass + im;
      const double query_mass = mass[im]*mass_factor;
      halo_sigma2[index] = sigma2_matter(query_mass, a);
      halo_dlnsigma_dlnm[index] = dlnsigma_dlnm_field(
        query_mass, a, HALO_FIELD_MATTER);
    }
  }
  return core_rho;
}

// ---------------------------------------------------------------------------
// Local helpers.
// ---------------------------------------------------------------------------

// Read the same grid sizes a new setup would use, without invalidating
// any tables belonging to a likelihood in this process.
threepcf_variance_sampling threepcf_core_default_variance_sampling(void)
{
  Ntab grid = {0};
  set_default_variance_grids(&grid);
  const threepcf_variance_sampling sampling = {
    grid.N_M[NODES_DENSE], grid.N_a, grid.sigma_gauss_nr,
    grid.sigma_gauss_na, grid.sigma_gauss_ninv
  };
  return sampling;
}


// The current node counts of the shared variance tables, read from
// Ntable. They are the same counts the ordinary core's accuracy
// initializer sets.
//
// To refine a table, read a baseline right after initial_setup, derive
// new counts from that saved value, and install the complete set with
// the setter below before requesting a variance snapshot. Deriving from
// a saved baseline keeps repeated refinements of one axis from
// multiplying each other.
threepcf_variance_sampling threepcf_core_variance_sampling(void)
{
  const threepcf_variance_sampling sampling = {
    Ntable.N_M[NODES_DENSE], Ntable.N_a, Ntable.sigma_gauss_nr,
    Ntable.sigma_gauss_na, Ntable.sigma_gauss_ninv
  };
  return sampling;
}

// Install all five counts together so a failed validation leaves the
// previous sampling intact and repeated settings reuse the same tables.
void threepcf_core_set_variance_sampling(
  const threepcf_variance_sampling* sampling // complete desired node counts
)
{
#ifdef _OPENMP
  if (0 != omp_in_parallel()) {
    log_fatal(
      "variance sampling must be set outside OpenMP regions");
    exit(1);
  }
#endif
  if (NULL == sampling) {
    log_fatal(
      "variance sampling requires all five node counts");
    exit(1);
  }
  if (2 > sampling->mass_nodes
      || 2 > sampling->scale_factor_nodes
      || 2 > sampling->gaussian_radius_nodes
      || 2 > sampling->gaussian_scale_factor_nodes
      || 2 > sampling->gaussian_inverse_nodes) {
    log_fatal(
      "variance sampling counts must each be at least two; received "
      "%d, %d, %d, %d, %d", sampling->mass_nodes,
      sampling->scale_factor_nodes, sampling->gaussian_radius_nodes,
      sampling->gaussian_scale_factor_nodes,
      sampling->gaussian_inverse_nodes);
    exit(1);
  }
  if (Ntable.N_M[NODES_DENSE] == sampling->mass_nodes
      && Ntable.N_a == sampling->scale_factor_nodes
      && Ntable.sigma_gauss_nr == sampling->gaussian_radius_nodes
      && Ntable.sigma_gauss_na == sampling->gaussian_scale_factor_nodes
      && Ntable.sigma_gauss_ninv == sampling->gaussian_inverse_nodes) {
    return;
  }
  // Every count was validated above, so the five fields change
  // together or not at all. The fresh Ntable.random tells every
  // consumer keyed on it (the shared variance tables and the bridge
  // guard) that the sampling moved; model owners already returned keep
  // their immutable copies and stay valid.
  Ntable.N_M[NODES_DENSE] = sampling->mass_nodes;
  Ntable.N_a = sampling->scale_factor_nodes;
  Ntable.sigma_gauss_nr = sampling->gaussian_radius_nodes;
  Ntable.sigma_gauss_na = sampling->gaussian_scale_factor_nodes;
  Ntable.sigma_gauss_ninv = sampling->gaussian_inverse_nodes;
  Ntable.random = cosmolike_next_tag();
}

// Exact element-wise difference test for the supplied tier.
//
// The supplied setters compare exact values on purpose: a rounded
// tolerance (the fdiff of basics.h) could leave the nonce unchanged
// after a genuine sub-tolerance parameter step, and the cached model
// would silently keep the previous physics.
//
// Nonfinite values never reach this loop: every setter scans its input
// first. Signed zeros compare equal here; this is value comparison, not
// byte comparison.
static int bridge_differs(
  const double* stored, // [n] values the bridge holds
  const double* incoming, // [n] values a setter received
  const int n // entry count
)
{
  for (int i=0; i<n; i++) {
    if (stored[i] != incoming[i]) {
      return 1;
    }
  }
  return 0;
}

// Abort on nonfinite values before a comparison or copy touches them.
static void bridge_require_finite(
  const double* values, // [n] caller values
  const int n, // entry count
  const char* name // array name for the error message
)
{
  for (int i=0; i<n; i++) {
    if (!isfinite(values[i])) {
      log_fatal("threepcf bridge: %s contains nonfinite entry %d", name, i);
      exit(1);
    }
  }
}

// Owned copy of a caller array. Owned means the bridge alone frees
// it, on replacement and on reset; the caller's array is borrowed
// only for the duration of the call, and its pointer is never
// stored. malloc1d (basics.c) aborts on allocation failure.
static double* bridge_copy(
  const double* values, // [n] caller values
  const int n // entry count
)
{
  double* copy = (double*) malloc1d(n);
  memcpy(copy, values, sizeof(double)*(size_t) n);
  return copy;
}

// ---------------------------------------------------------------------------
// Supplied-tier storage. One struct holds every owned copy and scalar
// the global structs do not provide, plus the model-input nonce. The
// resolution and prescription defaults repeat the Python
// constructor's and physics_default_ia_3pcf's defaults, so a caller
// who never touches a setter gets the same model the Python route
// builds with default arguments.
// ---------------------------------------------------------------------------
static struct {
  uint64_t nonce;     // redrawn only when a model input changed
  int have_scalars;   // ns/sigma8/w0/wa installed at least once
  double ns;          // primordial spectral index
  double sigma8;      // linear fluctuation amplitude at z = 0
  double w0;          // dark-energy equation of state today
  double wa;          // its evolution in w(a) = w0 + wa (1 - a)
  int nlos;           // line-of-sight Gauss-Legendre order; zero = not set
  double los_zmin;    // lower redshift end of the line of sight
  int kernel_nz;      // physics_input_3pcf.kernel_nz
  int source_readers; // physics_input_3pcf.source_readers
  int table_boost;    // physics_input_3pcf.table_boost
  int nbin;           // supplied source bins; zero = struct-read path
  int nsource;        // supplied source nodes
  double* source_z;   // owned source redshifts [nsource]
  double* sources;    // owned densities [nbin*nsource], row-major
  int nwindow;        // pixel-window samples; zero = no window
  double* window;     // owned W(ell) samples [nwindow]
  struct {
    int nz;           // feedback redshift nodes; zero = no response
    int nk;           // feedback log k nodes
    int nu;           // feedback log u nodes
    int nv;           // feedback v nodes
    int boost;        // dense intervals per loaded interval
    int clamp;        // boundary policy (physics_3pcf.h)
    double amplitude; // shared log-response amplitude for the IA dict
    double* z;        // owned axes and tables, as in physics_3pcf.h
    double* logk;
    double* logu;
    double* v;
    double* log_power;
    double* log_bispectrum;
  } feedback;
  // Compatibility: physics_input_3pcf keeps a sigma8 field that never
  // rescales the supplied power (physics_3pcf.h). The bridge forwards
  // baseline.sigma8 into that field and compares it in the change test.
  struct {
    baseline_input_3pcf input; // required owned B; nz=0 means not installed
    int nz; // number of supplied background matter fractions
    double* omega_m_z; // matter fraction on the core background z
    double sigma8; // compatibility scalar, part of the change test
    uint64_t cosmology_key; // power/background state supplied with this B
    threepcf_variance_sampling variance_sampling; // certified variance grids
    int stale; // set when a background scalar changes; B must be resupplied
  } baseline;
  int power_mode;     // physics_ia_3pcf.power_mode
  int ct_mode;        // physics_ia_3pcf.ct_mode
  int suppress_only;  // physics_ia_3pcf.suppress_only
} supplied = {
  .kernel_nz = 101,
  .source_readers = 0,
  .table_boost = 8,
  .power_mode = 1,
  .ct_mode = 0,
  .suppress_only = 0,
};

// Release only the supplied matter-bispectrum storage: the B table,
// its axes and the matter fraction. Model owners that already
// received these values hold their own private copies, so clearing
// or replacing this storage never invalidates them.
static void baseline_clear_bridge(void)
{
  free((void*)supplied.baseline.input.z);
  free((void*)supplied.baseline.input.logk);
  free((void*)supplied.baseline.input.logu);
  free((void*)supplied.baseline.input.v);
  free((void*)supplied.baseline.input.log_bispectrum);
  free(supplied.baseline.omega_m_z);
  memset(&supplied.baseline, 0, sizeof(supplied.baseline));
}

// Free every owned supplied-tier array and restore the defaults the
// initializer above states. free(NULL) is a no-op, so a fresh bridge
// passes through unchanged.
static void supplied_clear(void)
{
  baseline_clear_bridge();
  free(supplied.source_z);
  free(supplied.sources);
  free(supplied.window);
  free(supplied.feedback.z);
  free(supplied.feedback.logk);
  free(supplied.feedback.logu);
  free(supplied.feedback.v);
  free(supplied.feedback.log_power);
  free(supplied.feedback.log_bispectrum);
  memset(&supplied, 0, sizeof(supplied));
  supplied.kernel_nz = 101;
  supplied.source_readers = 0;
  supplied.table_boost = 8;
  supplied.power_mode = 1;
  supplied.ct_mode = 0;
  supplied.suppress_only = 0;
}

// Source-table bookkeeping. redshift.shear_zdist_table holds one n(z)
// row per bin plus the z row, allocated for the bin count recorded in
// redshift.shear_zdist_table_nbin (structs.h). Reading it under a larger
// redshift.shear_nbin would run past the allocation, so the model
// refresh refuses that mismatch.
//
// A table installed under another count is also reloaded without an
// entry-by-entry comparison, as in redshift_spline_interface.cpp. The record
// lives with the table, not here. The C++ setter installs the
// same table, and a private copy here would go out of date when it does.

// ---------------------------------------------------------------------------
// Supplied-tier setters. Each one follows the same steps (threepcf.h):
//   1. scan the input for nonfinite values;
//   2. compare it exactly with the stored copy;
//   3. on a change of a model input, replace the owned copy and redraw
//      the nonce once.
// Query-only selectors and amplitudes redraw no nonce: the IA
// translation reads them afresh at each query.
// ---------------------------------------------------------------------------

// The four background scalars must be finite, and sigma8 must be
// positive. The model input reads none of them; the bridge keeps them
// for its change test.
//
// A change flags the supplied matter bispectrum as out of date, and the
// refresh then demands a resupply. That table is computed outside the
// bridge for one specific background, so new scalars kept with the old
// table would mix two cosmologies.
void threepcf_bridge_set_scalars(
  const double ns, // primordial spectral index
  const double sigma8, // linear fluctuation amplitude at z = 0
  const double w0, // dark-energy equation of state today
  const double wa // its evolution in w(a) = w0 + wa (1 - a)
)
{
  const double values[4] = {ns, sigma8, w0, wa};
  bridge_require_finite(values, 4, "scalars (ns, sigma8, w0, wa)");
  if (!(sigma8 > 0.0)) {
    log_fatal("threepcf bridge: sigma8 = %e must be positive", sigma8);
    exit(1);
  }
  const double stored[4] = {supplied.ns, supplied.sigma8, supplied.w0,
                            supplied.wa};
  if (!supplied.have_scalars || bridge_differs(stored, values, 4)) {
    supplied.ns = ns;
    supplied.sigma8 = sigma8;
    supplied.w0 = w0;
    supplied.wa = wa;
    supplied.have_scalars = 1;
    supplied.baseline.stale = 1;
    supplied.nonce = cosmolike_next_tag();
  }
}

// Line-of-sight integral: its lower redshift end and the order of its
// Gauss-Legendre rule. The model validates the range of zmin (above
// zero, below the last background redshift) at creation, where the
// background is known; the bridge checks the order and rejects NaN.
void threepcf_bridge_set_los(
  const double zmin, // lower redshift end of the line of sight
  const int n // Gauss-Legendre order
)
{
  if (n < 2) {
    log_fatal("threepcf bridge: the line of sight needs a Gauss-Legendre "
              "order of at least two, got %d (physics_3pcf.h)", n);
    exit(1);
  }
  bridge_require_finite(&zmin, 1, "los_zmin");
  if (supplied.nlos != n ||
      bridge_differs(&supplied.los_zmin, &zmin, 1)) {
    supplied.los_zmin = zmin;
    supplied.nlos = n;
    supplied.nonce = cosmolike_next_tag();
  }
}

// Model preparation resolution (physics_3pcf.h documents each knob).
void threepcf_bridge_set_resolution(
  const int kernel_nz, // internal lensing-kernel redshift resolution
  const int source_readers, // 1 keeps cubic source reads for comparisons
  const int table_boost // dense-grid refinement factor; zero means eight
)
{
  // The model validates each knob's range itself (physics_3pcf.h);
  // the bridge only keeps the values and tracks changes.
  if (supplied.kernel_nz != kernel_nz ||
      supplied.source_readers != source_readers ||
      supplied.table_boost != table_boost) {
    supplied.kernel_nz = kernel_nz;
    supplied.source_readers = source_readers;
    supplied.table_boost = table_boost;
    supplied.nonce = cosmolike_next_tag();
  }
}

// Shifted source densities on their own redshift axis.
// threepcf.h explains why shifted sources are supplied by
// Python rather than recomputed here; this setter only stores them.
void threepcf_bridge_set_sources(
  const double* source_z, // source redshifts [nsource], increasing
  const double* sources, // densities per unit z [nbin, nsource]
  const int nbin, // tomographic source bins
  const int nsource // source redshift nodes
)
{
  if (NULL == source_z && NULL == sources && 0 == nbin && 0 == nsource) {
    // Clearing the override returns the model to the struct-read path.
    if (0 != supplied.nbin) {
      free(supplied.source_z);
      free(supplied.sources);
      supplied.source_z = NULL;
      supplied.sources = NULL;
      supplied.nbin = 0;
      supplied.nsource = 0;
      supplied.nonce = cosmolike_next_tag();
    }
    return;
  }
  if (NULL == source_z
      || NULL == sources
      || nbin < 1
      || nsource < 2) {
    log_fatal("threepcf bridge: supplied sources need both arrays, at "
              "least one bin and at least two source nodes");
    exit(1);
  }
  // The flat density count nbin * nsource is an int in the scans,
  // copies and malloc1d below, so the product must fit one. The
  // division test catches the overflow before the product is formed
  // and before either array is read.
  if (INT_MAX/nsource < nbin) {
    log_fatal("threepcf bridge: source table count %d x %d exceeds "
              "INT_MAX; reduce the bin or source-node count", nbin, nsource);
    exit(1);
  }
  bridge_require_finite(source_z, nsource, "source_z");
  bridge_require_finite(sources, nbin*nsource, "sources");
  if (supplied.nbin != nbin || supplied.nsource != nsource ||
      bridge_differs(supplied.source_z, source_z, nsource) ||
      bridge_differs(supplied.sources, sources, nbin*nsource)) {
    // Either incoming array may alias the stored copies, so both
    // replacements are built before the old storage is freed.
    double* replacement_z = bridge_copy(source_z, nsource);
    double* replacement_sources = bridge_copy(sources, nbin*nsource);
    free(supplied.source_z);
    free(supplied.sources);
    supplied.source_z = replacement_z;
    supplied.sources = replacement_sources;
    supplied.nbin = nbin;
    supplied.nsource = nsource;
    supplied.nonce = cosmolike_next_tag();
  }
}

// Angular pixel window W(ell) at integer ell. No window is a valid
// state, so (NULL, 0) clears the stored samples.
void threepcf_bridge_set_pixel_window(
  const double* window, // W(ell) samples [n], or NULL
  const int n // sample count, or zero
)
{
  if (NULL == window && 0 == n) {
    if (0 != supplied.nwindow) {
      free(supplied.window);
      supplied.window = NULL;
      supplied.nwindow = 0;
      supplied.nonce = cosmolike_next_tag();
    }
    return;
  }
  if (NULL == window
      || n < 2) {
    log_fatal("threepcf bridge: the pixel window needs at least two "
              "integer-ell samples (physics_3pcf.h)");
    exit(1);
  }
  bridge_require_finite(window, n, "pixel window");
  if (supplied.nwindow != n ||
      bridge_differs(supplied.window, window, n)) {
    // The incoming array may alias the stored copy, so the
    // replacement is built before the old storage is freed.
    double* replacement = bridge_copy(window, n);
    free(supplied.window);
    supplied.window = replacement;
    supplied.nwindow = n;
    supplied.nonce = cosmolike_next_tag();
  }
}

// Paired hydro/DMO (dark-matter-only) feedback response tables plus
// the shared log-response amplitude the IA dictionary carries
// (physics_3pcf.h documents every axis). The amplitude is a query
// quantity: it travels into threepcf_bridge_ia_from_core's output and
// never rebuilds the immutable model, so it is stored outside the
// change test below.
void threepcf_bridge_set_feedback(
  const double* z, // redshift nodes [nz]
  const int nz, // redshift count
  const double* logk, // log(k/[h/Mpc]) nodes [nk]
  const int nk, // wave-number count
  const double* logu, // log(u) nodes [nu]
  const int nu, // side-ratio count
  const double* v, // v nodes [nv]
  const int nv, // shape-coordinate count
  const double* log_power, // ln R_P [nz, nk]
  const double* log_bispectrum, // ln R_B [nz, nk, nu, nv]
  const int boost, // dense intervals per loaded interval
  const int clamp, // 0 refuses out-of-domain; 1 clamps
  const double amplitude // shared log-response amplitude
)
{
  if (NULL == z && NULL == logk && NULL == logu && NULL == v &&
      0 == nz && 0 == nk && 0 == nu && 0 == nv) {
    if (0 != supplied.feedback.nz ||
        0.0 != supplied.feedback.amplitude) {
      free(supplied.feedback.z);
      free(supplied.feedback.logk);
      free(supplied.feedback.logu);
      free(supplied.feedback.v);
      free(supplied.feedback.log_power);
      free(supplied.feedback.log_bispectrum);
      memset(&supplied.feedback, 0, sizeof(supplied.feedback));
      supplied.nonce = cosmolike_next_tag();
    }
    return;
  }
  // feedback_create_3pcf requires at least four nodes per axis for
  // its cubic preparation; the bridge refuses earlier with the same
  // bound so a bad table never reaches the model factory
  if (NULL == z
      || NULL == logk
      || NULL == logu
      || NULL == v
      || NULL == log_power
      || NULL == log_bispectrum
      || nz < 4
      || nk < 4
      || nu < 4
      || nv < 4) {
    log_fatal("threepcf bridge: the paired feedback response needs six "
              "arrays with at least four nodes per axis (physics_3pcf.h)");
    exit(1);
  }
  // Each leading product must fit the int count used below. Short-circuit
  // evaluation reaches a multiplication only after its factors passed the
  // preceding bound; this prevents overflow before any array is inspected.
  if (INT_MAX/nk < nz
      || INT_MAX/nu < nz*nk
      || INT_MAX/nv < nz*nk*nu) {
    log_fatal("threepcf bridge: feedback table count %d x %d x %d x %d "
              "exceeds INT_MAX; reduce the response-axis counts",
              nz, nk, nu, nv);
    exit(1);
  }
  if (!isfinite(amplitude)) {
    log_fatal("threepcf bridge: feedback amplitude must be finite");
    exit(1);
  }
  bridge_require_finite(z, nz, "feedback z");
  bridge_require_finite(logk, nk, "feedback logk");
  bridge_require_finite(logu, nu, "feedback logu");
  bridge_require_finite(v, nv, "feedback v");
  bridge_require_finite(log_power, nz*nk, "feedback log_power");
  bridge_require_finite(log_bispectrum, nz*nk*nu*nv,
                        "feedback log_bispectrum");
  if (supplied.feedback.nz != nz || supplied.feedback.nk != nk ||
      supplied.feedback.nu != nu || supplied.feedback.nv != nv ||
      supplied.feedback.boost != boost ||
      supplied.feedback.clamp != clamp ||
      bridge_differs(supplied.feedback.z, z, nz) ||
      bridge_differs(supplied.feedback.logk, logk, nk) ||
      bridge_differs(supplied.feedback.logu, logu, nu) ||
      bridge_differs(supplied.feedback.v, v, nv) ||
      bridge_differs(supplied.feedback.log_power, log_power, nz*nk) ||
      bridge_differs(supplied.feedback.log_bispectrum, log_bispectrum,
                     nz*nk*nu*nv)) {
    // A native caller may resubmit the current bridge input with a new
    // upsampling factor. Copy every incoming array before releasing the
    // old storage, since any incoming pointer may refer to that storage.
    double* replacement_z = bridge_copy(z, nz);
    double* replacement_logk = bridge_copy(logk, nk);
    double* replacement_logu = bridge_copy(logu, nu);
    double* replacement_v = bridge_copy(v, nv);
    double* replacement_power = bridge_copy(log_power, nz*nk);
    double* replacement_bispectrum = bridge_copy(log_bispectrum,
      nz*nk*nu*nv);
    free(supplied.feedback.z);
    free(supplied.feedback.logk);
    free(supplied.feedback.logu);
    free(supplied.feedback.v);
    free(supplied.feedback.log_power);
    free(supplied.feedback.log_bispectrum);
    supplied.feedback.z = replacement_z;
    supplied.feedback.logk = replacement_logk;
    supplied.feedback.logu = replacement_logu;
    supplied.feedback.v = replacement_v;
    supplied.feedback.log_power = replacement_power;
    supplied.feedback.log_bispectrum = replacement_bispectrum;
    supplied.feedback.nz = nz;
    supplied.feedback.nk = nk;
    supplied.feedback.nu = nu;
    supplied.feedback.nv = nv;
    supplied.feedback.boost = boost;
    supplied.feedback.clamp = clamp;
    supplied.nonce = cosmolike_next_tag();
  }
  // Amplitude belongs to the query's IA dictionary, not to either
  // prepared response table. Changing it reuses the immutable model.
  supplied.feedback.amplitude = amplitude;
}

// Install the theory-supplied absolute matter bispectrum B and the
// matter fraction Omega_m(z), and certify them against the current
// power/background state (cosmology.random) and the shared variance grid
// counts. A NULL baseline clears the stored table, and the model then
// refuses to build.
//
// Every scalar, size and array enters the exact change test, so a caller
// that resends identical tables keeps the cached model while still
// renewing the certification for a new state. The bridge never derives a
// cosmological background from B itself.
void threepcf_bridge_set_baseline_bispectrum(
  const baseline_input_3pcf* baseline, // borrowed absolute B, NULL clears
  const double* omega_m_z, // matter fraction on background z [nz]
  const int nz, // background count
  const double sigma8 // positive compatibility scalar (physics_3pcf.h)
)
{
  if (NULL == baseline) {
    if (0 != supplied.baseline.input.nz) {
      baseline_clear_bridge();
      supplied.nonce = cosmolike_next_tag();
    }
    return;
  }
  baseline_validate_3pcf(baseline);
  if (!(NULL != omega_m_z)) {
    log_fatal(
      "threepcf bridge: supplied B needs Omega_m(z)");
    exit(1);
  }
  if (!(4 <= nz)) {
    log_fatal(
      "threepcf bridge: Omega_m(z) needs at least four samples");
    exit(1);
  }
  if (!(isfinite(sigma8))) {
    log_fatal(
      "threepcf bridge: sigma8 must be finite");
    exit(1);
  }
  if (!(0.0 < sigma8)) {
    log_fatal(
      "threepcf bridge: sigma8 must be positive");
    exit(1);
  }
  for (int node=0; node<nz; node++) {
    if (!(isfinite(omega_m_z[node]))) {
      log_fatal(
        "threepcf bridge: Omega_m(z) is nonfinite");
      exit(1);
    }
    if (!(0.0 < omega_m_z[node])) {
      log_fatal(
        "threepcf bridge: Omega_m(z) must be positive");
      exit(1);
    }
  }
  const baseline_input_3pcf* old = &supplied.baseline.input;
  const size_t size =
      (size_t)baseline->nz * baseline->nk * baseline->nu * baseline->nv;
  // memcmp compares bytes, so even a sign change of zero in a
  // logarithmic array counts as a new table: a changed representation
  // invalidates the supplied table even when every physical query
  // would still return the same number.
  if (old->nz != baseline->nz
      || old->nk != baseline->nk
      || old->nu != baseline->nu
      || old->nv != baseline->nv
      || old->boost != baseline->boost
      || old->clamp != baseline->clamp
      || supplied.baseline.nz != nz
      || supplied.baseline.sigma8 != sigma8
      || memcmp(old->z, baseline->z, (size_t)baseline->nz*sizeof(double))
      || memcmp(old->logk, baseline->logk, (size_t)baseline->nk*sizeof(double))
      || memcmp(old->logu, baseline->logu, (size_t)baseline->nu*sizeof(double))
      || memcmp(old->v, baseline->v, (size_t)baseline->nv*sizeof(double))
      || memcmp(old->log_bispectrum, baseline->log_bispectrum,
        (size_t)size*sizeof(double))
      || memcmp(supplied.baseline.omega_m_z, omega_m_z,
        (size_t)nz*sizeof(double))) {
    // Copy before releasing old storage: a C caller may resupply a view
    // of the bridge's current input. Replacement cannot invalidate those
    // borrowed pointers until every incoming value has been copied.
    baseline_input_3pcf replacement = *baseline;
    replacement.z = bridge_copy(baseline->z, baseline->nz);
    replacement.logk = bridge_copy(baseline->logk, baseline->nk);
    replacement.logu = bridge_copy(baseline->logu, baseline->nu);
    replacement.v = bridge_copy(baseline->v, baseline->nv);
    replacement.log_bispectrum = bridge_copy(baseline->log_bispectrum, size);
    double* matter_fraction = bridge_copy(omega_m_z, nz);
    baseline_clear_bridge();
    supplied.baseline.input = replacement;
    supplied.baseline.omega_m_z = matter_fraction;
    supplied.baseline.nz = nz;
    supplied.baseline.sigma8 = sigma8;
    supplied.nonce = cosmolike_next_tag();
  }
  // Certification runs even on an exact resend: the stored table now
  // belongs to the current power/background and variance sampling state,
  // and the out-of-date flag a scalar change raised is cleared.
  supplied.baseline.cosmology_key = cosmology.random;
  supplied.baseline.variance_sampling = threepcf_core_variance_sampling();
  supplied.baseline.stale = 0;
}

// IA prescription selectors (physics_3pcf.h documents each integer).
void threepcf_bridge_set_prescriptions(
  const int power_mode, // 0 linear D^2; 1 nonlinear(z=0) D^2; 2 full table
  const int ct_mode, // 0 physical Ct = C1*ct (fastnc); 1 Ct = ct
  const int suppress_only // cap the baryon transfer at one before scaling
)
{
  if (power_mode < 0
      || power_mode > 2
      || ct_mode < 0
      || ct_mode > 1
      || suppress_only < 0
      || suppress_only > 1) {
    log_fatal("threepcf bridge: prescription selectors out of range "
              "(physics_3pcf.h: power_mode 0..2, ct_mode 0..1, "
              "suppress_only 0..1)");
    exit(1);
  }
  if (supplied.power_mode != power_mode ||
      supplied.ct_mode != ct_mode ||
      supplied.suppress_only != suppress_only) {
    // The immutable model prepares inputs for every power mode, so
    // these selectors never rebuild it and no nonce is redrawn: they
    // only steer which prepared input a query reads, through the
    // copies the IA translation makes.
    supplied.power_mode = power_mode;
    supplied.ct_mode = ct_mode;
    supplied.suppress_only = suppress_only;
  }
}

// ---------------------------------------------------------------------------
// IA (intrinsic alignment) parameters use the same convention in the
// two-point core and the three-point module. Both codes write the
// tidal-alignment coefficient as
//
//   C_1(z) = -A_1 c1rho Omega_m / D(z) * [(1 + z)/(1 + z_pivot)]^eta_1,
//
// with A_1 the tidal-alignment amplitude, c1rho = C_1 rho_crit the
// standard normalization, D(z) the growth factor and eta_1 the redshift
// exponent. C_2 has its own amplitude A_2, exponent eta_2 and the common
// factor of five.
//
// The module copies c1rho, the pivot, the amplitudes and the exponents
// directly from the ordinary core; production defaults are
// c1rho = 0.01389 and z_pivot = 0.62. fastnc normalizes C_1 another way;
// any conversion to its convention stays in comparison notebooks.
//
// The remaining slots translate without factors: b_TA (ia[2][0]) and
// the velocity-shear amplitude C_t (ia[1][2]) are dimensionless
// amplitudes defined by the same convention in both codes (Gomes et al.
// (2026), arXiv:2601.09133). No two-point path reads C_t at all.
// ---------------------------------------------------------------------------
void threepcf_bridge_ia_from_core(
  physics_ia_3pcf* parameters // receives the translated parameters
)
{
  if (NULL == parameters) {
    log_fatal("threepcf bridge: missing IA parameter output");
    exit(1);
  }
  // Registry guard (structs.h): under IA_REDSHIFT_BINNING the slot
  // ia[1][2] holds the per-bin tidal-torque amplitude A_2 of shear
  // bin 2, so reading it as C_t would run the wrong physics. The
  // translation below is the power-law (IA_REDSHIFT_EVOLUTION) map,
  // and the module implements TATT (tidal alignment and tidal
  // torquing) operators, so both flags must say so.
  if (IA_REDSHIFT_BINNING == nuisance.IA) {
    log_fatal("threepcf bridge: nuisance.IA = IA_REDSHIFT_BINNING is "
              "refused: ia[1][2] holds the bin-2 A2 amplitude there, "
              "not the velocity-shear C_t");
    exit(1);
  }
  if (IA_REDSHIFT_EVOLUTION != nuisance.IA
      || IA_MODEL_TATT != nuisance.IA_MODEL) {
    log_fatal("threepcf bridge: the IA translation requires "
              "nuisance.IA = IA_REDSHIFT_EVOLUTION and "
              "nuisance.IA_MODEL = IA_MODEL_TATT (got IA = %d, "
              "IA_MODEL = %d)", nuisance.IA, nuisance.IA_MODEL);
    exit(1);
  }
  if (!(isfinite(nuisance.oneplusz0_ia)
        && nuisance.oneplusz0_ia > 0.0)) {
    log_fatal("threepcf bridge: nuisance.oneplusz0_ia = %e; install "
              "the IA amplitudes (set_nuisance_IA) before the "
              "translation", nuisance.oneplusz0_ia);
    exit(1);
  }
  if (!(isfinite(nuisance.c1rhocrit_ia)
        && nuisance.c1rhocrit_ia > 0.0)) {
    log_fatal("threepcf bridge: nuisance.c1rhocrit_ia = %e must be "
              "positive", nuisance.c1rhocrit_ia);
    exit(1);
  }
  // One scalar b_TA serves the whole model. A leftover per-bin table
  // whose entries differ (from an IA_REDSHIFT_BINNING setup earlier in
  // the same process) cannot be represented; refuse it instead of
  // silently collapsing it to bin 0.
  //
  // Under IA_REDSHIFT_EVOLUTION the setter writes slot 0 only, so
  // untouched slots hold their reset zeros. threepcf_core_init_ia zeroes
  // the rows on every mode change, so its own route never leaves such a
  // table; the check guards installers that do not reset (the full
  // core's init_IA).
  for (int i=1; i<redshift.shear_nbin; i++) {
    if (0.0 != nuisance.ia[2][i]
        && nuisance.ia[2][i] != nuisance.ia[2][0]) {
      log_fatal("threepcf bridge: per-bin b_TA values differ "
                "(ia[2][%d] = %e vs ia[2][0] = %e); one scalar b_TA "
                "cannot represent them", i, nuisance.ia[2][i],
                nuisance.ia[2][0]);
      exit(1);
    }
  }

  physics_default_ia_3pcf(parameters);
  parameters->zpivot = nuisance.oneplusz0_ia - 1.0;
  parameters->eta1 = nuisance.ia[0][1];
  parameters->eta2 = nuisance.ia[1][1];
  // Both calculations use the same CosmoLike convention. Copy amplitudes
  // and the normalization directly; comparison-only conversions stay out.
  parameters->c1rho = nuisance.c1rhocrit_ia;
  parameters->a1 = nuisance.ia[0][0];
  parameters->a2 = nuisance.ia[1][0];
  parameters->bta = nuisance.ia[2][0];
  parameters->ct = nuisance.ia[1][2];
  parameters->power_mode = supplied.power_mode;
  parameters->ct_mode = supplied.ct_mode;
  parameters->suppress_only = supplied.suppress_only;
  parameters->feedback_amplitude = supplied.feedback.amplitude;
}

// ---------------------------------------------------------------------------
// Cached-input factory: scratch, guard snapshot and assembly.
// ---------------------------------------------------------------------------

// Scratch buffers of the last assembly. physics_create_3pcf copies
// every table, so these only need to outlive the creation call; they
// are kept until the next assembly (or reset) so the returned input
// stays valid while the caller builds the model.
static struct {
  double* k;        // wave numbers [nk], h/Mpc
  double* plin0;    // linear power at z = 0 [nk], (Mpc/h)^3
  double* z;        // background redshifts [nz]
  double* pnl;      // nonlinear power [nz*nk], row-major, (Mpc/h)^3
  double* chi;      // comoving distance [nz], Mpc/h
  double* dzdchi;   // dz/dchi [nz], h/Mpc
  double* growth;   // growth factor D [nz], D(0) = 1
  double* sources;  // struct-read source repack [nbin*nz], or NULL
  physics_input_3pcf input;     // the assembled model input
  feedback_input_3pcf feedback; // pointed to by input.feedback
} scratch;

// Release the bridge's temporary copies, leaving caller-owned inputs alone.
static void scratch_clear(void)
{
  free(scratch.k);
  free(scratch.plin0);
  free(scratch.z);
  free(scratch.pnl);
  free(scratch.chi);
  free(scratch.dzdchi);
  free(scratch.growth);
  free(scratch.sources);
  memset(&scratch, 0, sizeof(scratch));
}

// Guard snapshot of the last committed assembly. The allocation tier
// stores every count as an int; the refill tier stores the cache keys
// of the structs the assembly read plus the bridge nonce. A build
// exists only while have_build is one.
#define BRIDGE_NCOUNT 25
#define BRIDGE_NKEY 5
static struct {
  int have_build;
  int counts[BRIDGE_NCOUNT];
  uint64_t keys[BRIDGE_NKEY];
  uint64_t generation;
} guard;

// Gather the current counts (allocation tier) and keys (refill tier).
static void guard_current(
  int counts[BRIDGE_NCOUNT], // out: allocation-tier counts
  uint64_t keys[BRIDGE_NKEY] // out: refill-tier cache keys and the nonce
)
{
  counts[0] = Ntable.lnP_nk;
  counts[1] = Ntable.lnP_nz;
  counts[2] = Ntable.lnPL_nk;
  counts[3] = Ntable.lnPL_nz;
  counts[4] = Ntable.chi_nz;
  counts[5] = Ntable.G_nz;
  counts[6] = redshift.shear_nbin;
  counts[7] = Ntable.shear_nzbins;
  counts[8] = supplied.nlos;
  counts[9] = supplied.nbin;
  counts[10] = supplied.nsource;
  counts[11] = supplied.kernel_nz;
  counts[12] = supplied.source_readers;
  counts[13] = supplied.table_boost;
  counts[14] = supplied.nwindow;
  counts[15] = supplied.feedback.nz;
  counts[16] = supplied.feedback.nk;
  counts[17] = supplied.feedback.nu;
  counts[18] = supplied.feedback.nv;
  counts[19] = supplied.baseline.input.nz;
  counts[20] = supplied.baseline.input.nk;
  counts[21] = supplied.baseline.input.nu;
  counts[22] = supplied.baseline.input.nv;
  counts[23] = supplied.baseline.nz;
  counts[24] = 0; // reserved allocation-key slot
  keys[0] = cosmology.random;
  keys[1] = redshift.random_shear;
  keys[2] = nuisance.random_photoz_shear;
  // IA parameters and feedback amplitude are copied into each query.
  // They change projected values but never the immutable model inputs.
  // Ntable.random rides along for the accuracy-boost knobs that bump
  // it in full-core builds; the bridge's own resolution knobs travel
  // through the nonce instead.
  keys[3] = Ntable.random;
  keys[4] = supplied.nonce;
}

// dz/dchi at a node of the chi table, from the same finite-difference
// derivative that chi_all (cosmo3D.c) interpolates. Inside the bracket
// [j, j+1] that derivative is
//
//   dchi/dz = down + dy (up - down),
//
// with up the centered slope over (j, j+2), down the centered slope
// over (j-1, j+1) (one-sided at j = 0) and dy the bracket fraction.
//
// At every interior node dy vanishes, so the derivative is the plain
// centered difference there; the last two nodes inherit chi_all's
// clamped bracket (dy = 1 and dy ~ 2). hoverh0 is the reciprocal of
// this same derivative, which is why the model's dz/dchi row is defined
// as its inverse.
static double bridge_dzdchi_node(
  const double* z, // [nz] redshift nodes of the chi table
  const double* c, // [nz] comoving distance chi at those nodes
  const int nz, // node count of the chi table
  const int i // node at which dz/dchi is evaluated
)
{
  int j = (i < nz - 2) ? i : nz - 2;    // piecewise_index clamp
  const int jc = (j > nz - 3) ? nz - 3 : j; // chi_all's j+2 clamp
  const double dy = (z[i] - z[jc])/(z[jc+1] - z[jc]);
  const double up = (c[jc+2] - c[jc])/(z[jc+2] - z[jc]);
  const double down = (jc > 0)
      ? (c[jc+1] - c[jc-1])/(z[jc+1] - z[jc-1])
      : (c[jc+1] - c[jc  ])/(z[jc+1] - z[jc  ]);
  return 1.0/(down + dy*(up - down));
}

// Build generation: a plain counter of committed assemblies, so
// callers and tests can observe rebuilds without comparing pointers.
uint64_t threepcf_bridge_generation(void)
{
  return guard.generation;
}

// ---------------------------------------------------------------------------
// The cached-input factory. While the guard snapshot still matches
// every table count and cache key, it returns NULL and the caller
// keeps its current model.
//
// Otherwise it validates everything the assembly reads, assembles a
// fresh physics_input_3pcf in the scratch buffers, commits the new
// snapshot and returns the input. The caller must create the model from
// it before touching the bridge again (threepcf.h states the ownership
// and threading rules).
// ---------------------------------------------------------------------------
const physics_input_3pcf* threepcf_bridge_refresh(void)
{
  // A new power/background state needs a matching theory-supplied
  // matter bispectrum B. Shape or source changes can reuse the stored
  // one; a cosmology or variance resolution change cannot silently
  // retain the old matter prescription. External tables may depend on
  // shared variance snapshots, so their producer must certify them
  // again after a variance grid change. Resending an identical table
  // certifies it against the new state without a new table allocation.
  if (0 == supplied.baseline.input.nz) {
    log_fatal(
      "threepcf bridge: install a theory-supplied matter bispectrum before "
      "building the model");
    exit(1);
  }
  const threepcf_variance_sampling sampling =
      supplied.baseline.variance_sampling;
  if (supplied.baseline.stale
      || supplied.baseline.cosmology_key != cosmology.random
      || sampling.mass_nodes != Ntable.N_M[NODES_DENSE]
      || sampling.scale_factor_nodes != Ntable.N_a
      || sampling.gaussian_radius_nodes != Ntable.sigma_gauss_nr
      || sampling.gaussian_scale_factor_nodes != Ntable.sigma_gauss_na
      || sampling.gaussian_inverse_nodes != Ntable.sigma_gauss_ninv) {
    log_fatal(
      "threepcf bridge: supplied matter bispectrum is out of date; resupply "
      "it after changing power, cosmology or variance sampling");
    exit(1);
  }
  int counts[BRIDGE_NCOUNT];
  uint64_t keys[BRIDGE_NKEY];
  guard_current(counts, keys);

  if (guard.have_build) {
    int stale = 0;
    for (int i=0; i<BRIDGE_NCOUNT; i++) {
      if (guard.counts[i] != counts[i]) {
        stale = 1;
      }
    }
    for (int i=0; i<BRIDGE_NKEY; i++) {
      if (fdiff2(guard.keys[i], keys[i])) {
        stale = 1;
      }
    }
    if (!stale) {
      return NULL; // the caller's current model is still valid
    }
  }

  // --- refusals: everything the assembly reads must be installed ---
  if (NULL == cosmology.lnP
      || NULL == cosmology.lnPL) {
    log_fatal("threepcf bridge: install the nonlinear and linear power "
              "spectra before building the three-point model");
    exit(1);
  }
  if (NULL == cosmology.chi
      || NULL == cosmology.G) {
    log_fatal("threepcf bridge: install the distances and the growth "
              "table before building the three-point model");
    exit(1);
  }
  if (!(cosmology.Omega_m > 0.0)) {
    log_fatal("threepcf bridge: cosmology.Omega_m = %e; install the "
              "cosmological parameters first", cosmology.Omega_m);
    exit(1);
  }
  if (0 == supplied.nlos) {
    log_fatal("threepcf bridge: set the line of sight (set_los) before "
              "building the three-point model");
    exit(1);
  }

  const int nk = Ntable.lnP_nk;
  const int nz = Ntable.lnP_nz;
  if (0 >= nz || 0 >= nk || nz > INT_MAX/nk) {
    log_fatal(
        "threepcf bridge: power table dimensions overflow the core allocator count");
    exit(1);
  }

  // The model's background grid is the nonlinear table's z axis, so
  // every background quantity must live on that same grid. Node
  // equality is exact: in a real likelihood all these axes descend
  // from the same arrays, and exact comparison cannot absorb a rounded
  // tolerance.
  const double* zrow = cosmology.lnP[nk]; // z axis of the lnP table
  if (Ntable.chi_nz != nz) {
    log_fatal("threepcf bridge: chi table has %d nodes but the "
              "nonlinear power has %d redshift nodes; install both on "
              "one grid", Ntable.chi_nz, nz);
    exit(1);
  }
  if (Ntable.G_nz != nz) {
    log_fatal("threepcf bridge: growth table has %d nodes but the "
              "nonlinear power has %d redshift nodes; install both on "
              "one grid", Ntable.G_nz, nz);
    exit(1);
  }
  for (int j=0; j<nz; j++) {
    if (cosmology.chi[0][j] != zrow[j]
        || cosmology.G[0][j] != zrow[j]) {
      log_fatal("threepcf bridge: background z grids disagree at node "
                "%d (lnP %e, chi %e, G %e)", j, zrow[j],
                cosmology.chi[0][j], cosmology.G[0][j]);
      exit(1);
    }
  }
  if (nz < 5) {
    log_fatal("threepcf bridge: the dz/dchi stencil needs at least "
              "five redshift nodes, got %d", nz);
    exit(1);
  }

  // The linear table shares the wave-number axis and contributes its
  // z = 0 row only (the model evolves the linear power with D^2
  // itself).
  if (Ntable.lnPL_nk != nk) {
    log_fatal("threepcf bridge: linear and nonlinear power tables "
              "have different wave-number counts (%d vs %d)",
              Ntable.lnPL_nk, nk);
    exit(1);
  }
  for (int i=0; i<nk; i++) {
    if (cosmology.lnPL[i][Ntable.lnPL_nz] !=
        cosmology.lnP[i][nz]) {
      log_fatal("threepcf bridge: linear and nonlinear log10 k axes "
                "disagree at node %d", i);
      exit(1);
    }
  }
  int j0 = -1;
  for (int j=0; j<Ntable.lnPL_nz; j++) {
    if (0.0 == cosmology.lnPL[Ntable.lnPL_nk][j]) {
      j0 = j;
      break;
    }
  }
  if (j0 < 0) {
    log_fatal("threepcf bridge: the linear power table has no z = 0 "
              "row; the model needs the z = 0 linear spectrum");
    exit(1);
  }

  // Source tier selection: a supplied override wins; otherwise the
  // struct table must live on the background grid with every photo-z
  // shift exactly zero (threepcf.h explains why shifted
  // sources are supplied, never recomputed here).
  if (0 == supplied.nbin) {
    // The table has one row per bin plus the z row, allocated for the
    // bin count of its installation. set_source_sample_size changes
    // shear_nbin without touching the table, so a new count must wait
    // for a matching reinstall; indexing row shear_nbin before that
    // would read outside the allocation.
    if (redshift.shear_zdist_table_nbin != redshift.shear_nbin) {
      log_fatal("threepcf bridge: the source table was installed for %d "
                "bins but %d are declared; install the matching source "
                "sample first", redshift.shear_zdist_table_nbin,
                redshift.shear_nbin);
      exit(1);
    }
    if (NULL == redshift.shear_zdist_table
        || redshift.shear_nbin < 1) {
      log_fatal("threepcf bridge: no supplied sources and no source "
                "sample installed (set_source_sample)");
      exit(1);
    }
    if (Ntable.shear_nzbins != nz) {
      log_fatal("threepcf bridge: the source table has %d redshift "
                "rows but the background grid has %d; supply shifted "
                "sources through the bridge setter instead",
                Ntable.shear_nzbins, nz);
      exit(1);
    }
    const double* zv = redshift.shear_zdist_table[redshift.shear_nbin];
    for (int j=0; j<nz; j++) {
      if (zv[j] != zrow[j]) {
        log_fatal("threepcf bridge: source and background z grids "
                  "disagree at node %d (%e vs %e)", j, zv[j], zrow[j]);
        exit(1);
      }
    }
    for (int i=0; i<redshift.shear_nbin; i++) {
      if (0.0 != nuisance.photoz[0][0][i]) {
        log_fatal("threepcf bridge: source photo-z shift of bin %d is "
                  "%e; the bridge never replicates the Python shift "
                  "convention - apply the shifts in Python and supply "
                  "the result through the source setter", i,
                  nuisance.photoz[0][0][i]);
        exit(1);
      }
    }
  }

  // --- assembly: one fresh scratch per rebuild ---
  scratch_clear();
  scratch.k = (double*) malloc1d(nk);
  scratch.plin0 = (double*) malloc1d(nk);
  scratch.z = (double*) malloc1d(nz);
  scratch.pnl = (double*) malloc1d(nz*nk);
  scratch.chi = (double*) malloc1d(nz);
  scratch.dzdchi = (double*) malloc1d(nz);
  scratch.growth = (double*) malloc1d(nz);

  // Wave numbers and power leave their logarithms here, and nowhere
  // else: the structs store log10 k (k in h/Mpc) and ln P (P in
  // (Mpc/h)^3), which are already the model's physical units, so
  // pow/exp is the entire unit boundary. No c/H0 factor applies -
  // only the FAST-PT tables of the full core store c/H0 units.
  for (int i=0; i<nk; i++) {
    scratch.k[i] = pow(10.0, cosmology.lnP[i][nz]);
    scratch.plin0[i] = exp(cosmology.lnPL[i][j0]);
  }
  for (int j=0; j<nz; j++) {
    scratch.z[j] = zrow[j];
    for (int i=0; i<nk; i++) {
      scratch.pnl[(size_t) j*nk + i] = exp(cosmology.lnP[i][j]);
    }
  }

  // Distances: the chi table already stores Mpc/h (set_distances),
  // the model's unit, so the nodes copy through; dz/dchi inverts the
  // chi_all derivative at each node (bridge_dzdchi_node).
  for (int j=0; j<nz; j++) {
    scratch.chi[j] = cosmology.chi[1][j];
    scratch.dzdchi[j] = bridge_dzdchi_node(cosmology.chi[0],
                                           cosmology.chi[1], nz, j);
  }

  // Growth: the G table stores G = (1+z) D (set_growth's D = G a
  // convention), so D = G a with a = 1/(1+z), normalized by node 0 so
  // D = 1 there. The model contract requires the supplied z grid to
  // start at z = 0; the guards above check only that chi, G and lnP
  // share one grid, not that zrow[0] is 0, so that contract rests on
  // the supplier.
  if (!(0.0 != cosmology.G[1][0])) {
    log_fatal("threepcf bridge: growth table has G(z=0) = 0");
    exit(1);
  }
  for (int j=0; j<nz; j++) {
    const double a = 1.0/(1.0 + zrow[j]);
    scratch.growth[j] = (cosmology.G[1][j]*a)/cosmology.G[1][0];
  }

  memset(&scratch.input, 0, sizeof(scratch.input));
  scratch.input.nk = nk;
  scratch.input.nz = nz;
  scratch.input.k = scratch.k;
  scratch.input.p_linear0 = scratch.plin0;
  scratch.input.z = scratch.z;
  scratch.input.p_nonlinear = scratch.pnl;
  scratch.input.chi = scratch.chi;
  scratch.input.dz_dchi = scratch.dzdchi;
  scratch.input.growth = scratch.growth;

  if (supplied.nbin > 0) {
    scratch.input.nbin = supplied.nbin;
    scratch.input.sources = supplied.sources;
    scratch.input.nsource = supplied.nsource;
    scratch.input.source_z = supplied.source_z;
  }
  else {
    // Repack the padded malloc2d rows of the struct table into the
    // flat row-major block the model reads; nsource = 0 reuses the
    // background grid and keeps the model's exact preparation
    // arithmetic for sources on that grid (physics_3pcf.h).
    const int nbin = redshift.shear_nbin;
    if (!(nbin > 0 && nz <= INT_MAX/nbin)) {
      log_fatal("threepcf bridge: source table dimensions overflow");
      exit(1);
    }
    scratch.sources = (double*) malloc1d(nbin*nz);
    for (int k=0; k<nbin; k++) {
      for (int j=0; j<nz; j++) {
        scratch.sources[(size_t) k*nz + j] =
            redshift.shear_zdist_table[k][j];
      }
    }
    scratch.input.nbin = nbin;
    scratch.input.sources = scratch.sources;
    scratch.input.nsource = 0;
    scratch.input.source_z = NULL;
  }

  scratch.input.nlos = supplied.nlos;
  scratch.input.los_zmin = supplied.los_zmin;
  scratch.input.kernel_nz = supplied.kernel_nz;
  scratch.input.source_readers = supplied.source_readers;
  scratch.input.table_boost = supplied.table_boost;
  scratch.input.omega_m = cosmology.Omega_m;
  if (nz != supplied.baseline.nz) {
    log_fatal(
      "threepcf bridge: Omega_m(z) count differs from the core "
      "background");
    exit(1);
  }
  scratch.input.baseline = &supplied.baseline.input;
  scratch.input.omega_m_z = supplied.baseline.omega_m_z;
  scratch.input.sigma8 = supplied.baseline.sigma8;

  if (supplied.nwindow > 0) {
    scratch.input.nwindow = supplied.nwindow;
    scratch.input.window = supplied.window;
  }
  if (supplied.feedback.nz > 0) {
    memset(&scratch.feedback, 0, sizeof(scratch.feedback));
    scratch.feedback.nz = supplied.feedback.nz;
    scratch.feedback.nk = supplied.feedback.nk;
    scratch.feedback.nu = supplied.feedback.nu;
    scratch.feedback.nv = supplied.feedback.nv;
    scratch.feedback.z = supplied.feedback.z;
    scratch.feedback.logk = supplied.feedback.logk;
    scratch.feedback.logu = supplied.feedback.logu;
    scratch.feedback.v = supplied.feedback.v;
    scratch.feedback.log_power = supplied.feedback.log_power;
    scratch.feedback.log_bispectrum = supplied.feedback.log_bispectrum;
    scratch.feedback.boost = supplied.feedback.boost;
    scratch.feedback.clamp = supplied.feedback.clamp;
    scratch.input.feedback = &scratch.feedback;
  }

  // Commit the snapshot before returning: the keys describe the
  // state this assembly read. physics_create_3pcf aborts the process
  // on any failure, so a committed snapshot can never describe a
  // model that silently failed to build.
  memcpy(guard.counts, counts, sizeof(counts));
  memcpy(guard.keys, keys, sizeof(keys));
  guard.have_build = 1;
  guard.generation++;

  return &scratch.input;
}

// Invalidate the assembled inputs and the key used to recognize them.
void reset_threepcf_core_bridge(void)
{
  supplied_clear();
  scratch_clear();
  guard.have_build = 0;
  memset(guard.counts, 0, sizeof(guard.counts));
  memset(guard.keys, 0, sizeof(guard.keys));
  // The source table and its bin count belong to the redshift struct
  // (reset_redshift_struct clears both), so nothing source-related is
  // kept here.
  //
  // guard.generation stays monotonic on purpose: a consumer that
  // cached a generation number across the reset must still observe
  // the next build as new.
}

// ===========================================================================
// CORE STRUCT INSTALLERS OF THE BRIDGE
// ===========================================================================
// Each installer mirrors the matching C++ physics setter: the same
// units, the same validation, the same fdiff change detection on the
// stored values and the same cache-key refresh on change (using
// cosmolike_next_tag). A likelihood that fills the structs through the
// C++ interface does not call them.
//
// Deliberate differences, each tied to machinery the bridge never reads:
//   - set_growth leaves the growth-rate row f at zero (f_growth in
//     cosmo3D.c reads that row; no bridge path calls it);
//   - set_source_sample runs no nz_source_photoz warm-up
//     (redshift_spline.c);
//   - no OpenMP fill loops: these tables install once per model, and
//     the serial fill keeps the bridge free of parallel regions.

// set_cosmological_parameters equivalent: the background densities
// and H0, with the same fdiff change test as the original.
void threepcf_core_set_cosmological_parameters(
  const double omega_matter, // Omega_m today
  const double omega_baryon, // Omega_b today
  const double hubble, // H0 (km/s/Mpc)
  const double omega_nu_h2 // omega_nu h^2 of the massive neutrinos
)
{
  // The negated form !(x > 0) is nonfinite-proof: every comparison with
  // NaN is false, so a NaN input fails the guard as well.
  if (!(isfinite(hubble) && hubble > 0.0)) {
    log_fatal("threepcf bridge: H0 = %e km/s/Mpc must be > 0", hubble);
    exit(1);
  }
  if (!(isfinite(omega_nu_h2) && omega_nu_h2 >= 0.0)) {
    log_fatal("threepcf bridge: omega_nu h^2 = %e must be >= 0",
              omega_nu_h2);
    exit(1);
  }
  const double h = hubble/100.0;
  const double omega_nu = omega_nu_h2/(h*h);
  if (!(isfinite(omega_matter) && isfinite(omega_baryon)
        && omega_baryon >= 0.0 && omega_baryon <= omega_matter
        && isfinite(omega_nu) && omega_nu < omega_matter)) {
    log_fatal("threepcf bridge: Omega_nu = %e must be < Omega_m = %e "
              "(Omega_m includes the massive neutrinos)", omega_nu,
              omega_matter);
    exit(1);
  }
  int cache_update = 0;
  if (fdiff(cosmology.Omega_m, omega_matter) ||
      fdiff(cosmology.Omega_b, omega_baryon) ||
      fdiff(cosmology.Omega_nu, omega_nu) ||
      fdiff(cosmology.h0, hubble/100.0)) {
    cache_update = 1;
  }
  if (1 == cache_update) {
    cosmology.Omega_m = omega_matter;
    cosmology.Omega_v = 1.0 - omega_matter;
    cosmology.Omega_b = omega_baryon;
    cosmology.Omega_nu = omega_nu;
    cosmology.h0 = hubble/100.0;
    cosmology.MGSigma = 0.0;
    cosmology.MGmu = 0.0;
    cosmology.random = cosmolike_next_tag();
  }
}

// set_distances equivalent: chi(z) in Mpc/h on its redshift grid.
void threepcf_core_set_distances(
  const double* z, // redshift grid [n], at least five nodes
  const double* chi, // comoving distance at z in Mpc/h [n]
  const int n // node count
)
{
  if (NULL == z
      || NULL == chi
      || n < 5 || n > INT_MAX/2) {
    log_fatal("threepcf bridge: set_distances needs matching z and chi "
              "arrays with 5 to INT_MAX/2 nodes");
    exit(1);
  }
  for (int i=0; i<n; i++) {
    if (!(isfinite(z[i]) && isfinite(chi[i]))) {
      log_fatal("threepcf bridge: distance table must be finite");
      exit(1);
    }
  }
  int cache_update = 0;
  if (Ntable.chi_nz != n || NULL == cosmology.chi) {
    cache_update = 1;
  }
  else {
    for (int i=0; i<n; i++) {
      if (fdiff(cosmology.chi[0][i], z[i]) ||
          fdiff(cosmology.chi[1][i], chi[i])) {
        cache_update = 1;
        break;
      }
    }
  }
  if (1 == cache_update) {
    set_redshift_grid_size(&Ntable.chi_nz, n);
    free(cosmology.chi);
    cosmology.chi = (double**) malloc2d(2, n);
    set_redshift_grid_segments(
        z, n, &Ntable.chi_z_nseg,
        Ntable.chi_z_seg_start, Ntable.chi_z_seg_len,
        cosmology.chi_z_seg_xmin, cosmology.chi_z_seg_inv_dx,
        "chi z");
    for (int i=0; i<n; i++) {
      cosmology.chi[0][i] = z[i];
      cosmology.chi[1][i] = chi[i];
    }
    set_chi_bucket_index(); // keep a_chi's bracket lookup in step
    cosmology.random = cosmolike_next_tag();
  }
}

// set_growth equivalent: G(z) with D = G * a on its redshift grid.
void threepcf_core_set_growth(
  const double* z, // redshift grid [n], at least five nodes
  const double* G, // growth G at z, D = G * a [n]
  const int n // node count
)
{
  if (NULL == z
      || NULL == G
      || n < 5) {
    log_fatal("threepcf bridge: set_growth needs matching z and G "
              "arrays with at least five nodes");
    exit(1);
  }
  for (int i=0; i<n; i++) {
    if (!(isfinite(z[i]) && isfinite(G[i]))) {
      log_fatal("threepcf bridge: growth table must be finite");
      exit(1);
    }
  }
  int cache_update = 0;
  if (Ntable.G_nz != n || NULL == cosmology.G) {
    cache_update = 1;
  }
  else {
    for (int i=0; i<n; i++) {
      if (fdiff(cosmology.G[0][i], z[i]) ||
          fdiff(cosmology.G[1][i], G[i])) {
        cache_update = 1;
        break;
      }
    }
  }
  if (1 == cache_update) {
    set_redshift_grid_size(&Ntable.G_nz, n);
    set_redshift_grid_segments(
        z, n, &Ntable.G_z_nseg,
        Ntable.G_z_seg_start, Ntable.G_z_seg_len,
        cosmology.G_z_seg_xmin, cosmology.G_z_seg_inv_dx,
        "G z");
    free(cosmology.G);
    cosmology.G = (double**) malloc2d(3, n);
    for (int i=0; i<n; i++) {
      cosmology.G[0][i] = z[i];
      cosmology.G[1][i] = G[i];
      // row 2 (the growth rate f from set_growth's five-point
      // stencil) stays zero: its reader is cosmo3D.c's f_growth,
      // which no bridge path calls, and the bridge reads rows 0-1
      cosmology.G[2][i] = 0.0;
    }
    cosmology.random = cosmolike_next_tag();
  }
}

// Shared body of the two power-spectrum installers: the linear and
// nonlinear tables use one layout (structs.h), so one routine fills
// either destination. is_linear selects the struct fields and the
// linear-only duty of dropping the P_cb companion table.
static void bridge_install_power(
  const double* log10k, // log10 k grid [nk], k in h/Mpc
  const int nk, // wave-number count
  const double* z, // redshift grid [nz]
  const int nz, // redshift count
  const double* lnP, // flattened ln P [nk*nz]
  const int is_linear // 1 fills the linear table; 0 the nonlinear one
)
{
  if (NULL == log10k
      || NULL == z
      || NULL == lnP
      || nk < 2
      || nz < 2) {
    log_fatal("threepcf bridge: a power-spectrum table needs log10k, "
              "z and lnP with at least two nodes per axis");
    exit(1);
  }
  if (nk >= INT_MAX || nz >= INT_MAX
      || (size_t)nk > (size_t)INT_MAX/(size_t)nz) {
    log_fatal("threepcf bridge: power table dimensions overflow");
    exit(1);
  }
  bridge_require_finite(log10k, nk, "power log10k");
  bridge_require_finite(z, nz, "power z");
  bridge_require_finite(lnP, nk*nz, "power ln P");
  double** stored = is_linear ? cosmology.lnPL : cosmology.lnP;
  const int stored_nk = is_linear ? Ntable.lnPL_nk : Ntable.lnP_nk;
  const int stored_nz = is_linear ? Ntable.lnPL_nz : Ntable.lnP_nz;

  int cache_update = 0;
  if (stored_nk != nk || stored_nz != nz || NULL == stored) {
    cache_update = 1;
  }
  else {
    for (int i=0; i<nk && !cache_update; i++) {
      for (int j=0; j<nz; j++) {
        if (fdiff(stored[i][j], lnP[(size_t) i*nz + j])) {
          cache_update = 1;
          break;
        }
      }
    }
    for (int i=0; i<nk && !cache_update; i++) {
      if (fdiff(stored[i][nz], log10k[i])) {
        cache_update = 1;
      }
    }
    for (int j=0; j<nz && !cache_update; j++) {
      if (fdiff(stored[nk][j], z[j])) {
        cache_update = 1;
      }
    }
  }
  if (0 == cache_update) {
    return;
  }

  // The log10 k axis must be one uniform segment: the full core's
  // direct-index readers require it, and keeping the requirement
  // here means a table this module accepts is accepted everywhere.
  {
    int s_start[MAX_GRID_SEGMENTS];
    int s_len[MAX_GRID_SEGMENTS];
    double s_xmin[MAX_GRID_SEGMENTS];
    double s_inv_dx[MAX_GRID_SEGMENTS];
    const int nseg = detect_uniform_segments(
        log10k, nk, 1e-9, MAX_GRID_SEGMENTS,
        s_start, s_len, s_xmin, s_inv_dx,
        is_linear ? "lnPL log10k" : "lnP log10k");
    if (1 != nseg) {
      log_fatal("threepcf bridge: the log10 k axis must be one uniform "
                "segment, got %d", nseg);
      exit(1);
    }
    if (is_linear) {
      cosmology.lnPL_log10k_min = s_xmin[0];
      cosmology.lnPL_log10k_inv_dx = s_inv_dx[0];
    }
    else {
      cosmology.lnP_log10k_min = s_xmin[0];
      cosmology.lnP_log10k_inv_dx = s_inv_dx[0];
    }
  }
  if (is_linear) {
    set_redshift_grid_segments(
        z, nz, &Ntable.lnPL_z_nseg,
        Ntable.lnPL_z_seg_start, Ntable.lnPL_z_seg_len,
        cosmology.lnPL_z_seg_xmin, cosmology.lnPL_z_seg_inv_dx,
        "lnPL z");
  }
  else {
    set_redshift_grid_segments(
        z, nz, &Ntable.lnP_z_nseg,
        Ntable.lnP_z_seg_start, Ntable.lnP_z_seg_len,
        cosmology.lnP_z_seg_xmin, cosmology.lnP_z_seg_inv_dx,
        "lnP z");
  }

  free(stored);
  double** table = (double**) malloc2d(nk + 1, nz + 1);
  for (int i=0; i<nk; i++) {
    table[i][nz] = log10k[i];
  }
  for (int j=0; j<nz; j++) {
    table[nk][j] = z[j];
  }
  for (int i=0; i<nk; i++) {
    for (int j=0; j<nz; j++) {
      table[i][j] = lnP[(size_t) i*nz + j];
    }
  }
  if (is_linear) {
    cosmology.lnPL = table;
    set_power_grid_size(1, nk, nz);
    // the P_cb companion of the replaced spectrum goes with it
    // (structs.h: the two are installed as a pair)
    free(cosmology.lnPL_cb);
    cosmology.lnPL_cb = NULL;
  }
  else {
    cosmology.lnP = table;
    set_power_grid_size(0, nk, nz);
  }
  cosmology.random = cosmolike_next_tag();
}

// Store the linear spectrum on its native k and redshift grid.
void threepcf_core_set_linear_power_spectrum(
  const double* log10k, // log10 k grid [nk], k in h/Mpc, uniform
  const int nk, // wave-number count
  const double* z, // redshift grid [nz]
  const int nz, // redshift count
  const double* lnP // flattened ln P [nk*nz]
)
{
  bridge_install_power(log10k, nk, z, nz, lnP, 1);
}

// Keep nonlinear power separate from the linear input to the bridge.
void threepcf_core_set_non_linear_power_spectrum(
  const double* log10k, // log10 k grid [nk], k in h/Mpc, uniform
  const int nk, // wave-number count
  const double* z, // redshift grid [nz]
  const int nz, // redshift count
  const double* lnP // flattened ln P [nk*nz]
)
{
  bridge_install_power(log10k, nk, z, nz, lnP, 0);
}

// set_source_sample_size equivalent: declare the source tomography.
void threepcf_core_set_source_sample_size(
  const int ntomo // number of source tomographic bins
)
{
  if (!(ntomo > 0)
      || ntomo > MAX_SIZE_ARRAYS) {
    log_fatal("threepcf bridge: Ntomo = %d outside 1..%d", ntomo,
              MAX_SIZE_ARRAYS);
    exit(1);
  }
  // The photo-z mode flag: nothing in cosmolike_core reads it; the
  // assignment mirrors the full core's set_source_sample_size.
  redshift.shear_photoz = 4;
  redshift.shear_nbin = ntomo;
}

// set_source_sample equivalent: install the n(z) table in the file
// layout read_nz_sample loads (threepcf.h documents the
// columns and the allocation metadata this installer records).
void threepcf_core_set_source_sample(
  const double* table, // row-major n(z) table [nzbins][ntomo+1]
  const int nzbins, // redshift rows
  const int ntomo // source bins; must equal redshift.shear_nbin
)
{
  const int Ntomo = redshift.shear_nbin;
  if (!(Ntomo > 0)
      || Ntomo > MAX_SIZE_ARRAYS) {
    log_fatal("threepcf bridge: declare the source tomography "
              "(set_source_sample_size) before installing n(z)");
    exit(1);
  }
  if (NULL == table
      || nzbins < 2
      || ntomo != Ntomo) {
    log_fatal("threepcf bridge: the n(z) table needs at least two "
              "redshift rows and ntomo = %d columns beside the z "
              "column (got ntomo = %d)", Ntomo, ntomo);
    exit(1);
  }
  const int ncol = Ntomo + 1; // z column plus one n(z) column per bin
  if (nzbins > INT_MAX/ncol) {
    log_fatal("threepcf bridge: n(z) table dimensions overflow");
    exit(1);
  }
  bridge_require_finite(table, nzbins*ncol, "source n(z) table");

  // The sample bounds may have been reconstructed by the core's spline
  // readers since this installer last ran. Restore the file-based bounds
  // when the reconstruction, setup or other source installer changes.
  // Direct C callers may also select Akima, evaluate a curve and restore
  // midpoint between installs. On an Ntable change with midpoint selected,
  // recompute the raw bounds even if the flags have returned to their old
  // values. Unlike the C++ installer this path never warms the splines.
  static uint64_t seen_epoch = 0;
  static uint64_t ntable_cache = 0;
  static uint64_t source_cache = 0;
  static int reconstruction_cache = -1;
  static int preparation_factor_cache = -1;
  static int interpolation_cache = -1;
  static int zmid_cache = -1;
  const int cache_update = seen_epoch != ntable_reset_epoch ||
      source_cache != redshift.random_shear ||
      reconstruction_cache != Ntable.photoz_histogram_akima ||
      preparation_factor_cache != Ntable.photoz_histogram_akima_factor ||
      interpolation_cache != Ntable.photoz_interpolation_type ||
      zmid_cache != Ntable.photoz_zmid_convention;
  int table_update = 0;
  if (Ntable.shear_nzbins != nzbins ||
      redshift.shear_zdist_table_nbin != Ntomo ||
      NULL == redshift.shear_zdist_table) {
    table_update = 1;
  }
  else {
    double** tab = redshift.shear_zdist_table;
    double* z_v = redshift.shear_zdist_table[Ntomo];
    for (int i=0; i<nzbins && !table_update; i++) {
      if (fdiff(z_v[i], table[(size_t) i*ncol])) {
        table_update = 1;
        break;
      }
      for (int k=0; k<Ntomo; k++) {
        if (fdiff(tab[k][i], table[(size_t) i*ncol + k + 1])) {
          table_update = 1;
          break;
        }
      }
    }
  }
  if (0 == cache_update && 0 == table_update &&
      (ntable_cache == Ntable.random || Ntable.photoz_histogram_akima)) {
    ntable_cache = Ntable.random;
    return;
  }

  if (table_update) {
    set_redshift_grid_size(&Ntable.shear_nzbins, nzbins);
    redshift.shear_zdist_table_nbin = Ntomo;
    free(redshift.shear_zdist_table);
    redshift.shear_zdist_table = (double**) malloc2d(Ntomo + 1, nzbins);
    double** tab = redshift.shear_zdist_table;
    double* z_v = tab[Ntomo];
    for (int i=0; i<nzbins; i++) {
      z_v[i] = table[(size_t) i*ncol];
      for (int k=0; k<Ntomo; k++) {
        tab[k][i] = table[(size_t) i*ncol + k + 1];
      }
    }
  }
  double** tab = redshift.shear_zdist_table;
  double* z_v = redshift.shear_zdist_table[Ntomo];

  // The overall support mirrors the full core's set_source_sample:
  // the lower edge is floored at 1e-5 to keep redshift strictly
  // positive, and the upper edge extends one grid spacing past the
  // last node.
  redshift.shear_zdist_zall[RANGE_MIN] = fmax(z_v[0], 1.e-5);
  redshift.shear_zdist_zall[RANGE_MAX] =
      z_v[nzbins-1] + (z_v[nzbins-1] - z_v[0])/((double) nzbins - 1.);

  for (int k=0; k<Ntomo; k++) { // tomography bin boundaries
    // The bin support is where n(z) exceeds 0.999e-8 of its maximum,
    // exactly as set_source_sample bounds it.
    double nzmax = tab[k][0];
    for (int i=1; i<nzbins; i++) {
      nzmax = fmax(nzmax, tab[k][i]);
    }
    int first = -1;
    int last = -1;
    for (int i=0; i<nzbins; i++) {
      if (tab[k][i] > 0.999e-8*nzmax) {
        if (first < 0) {
          first = i;
        }
        last = i;
      }
    }
    if (first < 0) {
      log_fatal("threepcf bridge: n(z) of bin %d has no positive "
                "entry", k);
      exit(1);
    }
    // The per-bin floor sits just above the overall 1e-5 floor, so a
    // bin's lower edge can never undercut the table support checked
    // right below (both values mirror the full core).
    redshift.shear_zdist_z[RANGE_MIN][k] = fmax(z_v[first], 1.001e-5);
    redshift.shear_zdist_z[RANGE_MAX][k] = z_v[last];
  }
  if (redshift.shear_zdist_zall[RANGE_MAX] <
          redshift.shear_zdist_z[RANGE_MAX][Ntomo-1]
      || redshift.shear_zdist_zall[RANGE_MIN] >
          redshift.shear_zdist_z[RANGE_MIN][0]) {
    log_fatal("threepcf bridge: n(z) bin support exceeds the table "
              "range (zall = [%e, %e])",
              redshift.shear_zdist_zall[RANGE_MIN],
              redshift.shear_zdist_zall[RANGE_MAX]);
    exit(1);
  }
  // no nz_source_photoz warm-up: the bridge never reads the spline
  // caches of redshift_spline.c
  // A change solely to Ntable already invalidated the dependent spline
  // caches. Keep the sample stamp on that path, including unrelated grids.
  if (cache_update || table_update) {
    redshift.random_shear = cosmolike_next_tag();
  }
  seen_epoch = ntable_reset_epoch;
  ntable_cache = Ntable.random;
  source_cache = redshift.random_shear;
  reconstruction_cache = Ntable.photoz_histogram_akima;
  preparation_factor_cache = Ntable.photoz_histogram_akima_factor;
  interpolation_cache = Ntable.photoz_interpolation_type;
  zmid_cache = Ntable.photoz_zmid_convention;
}

// set_nuisance_shear_photoz equivalent: per-bin source photo-z
// shifts. The bridge only stores them; the refresh requires every
// stored shift to be exactly zero on the struct-read source path.
void threepcf_core_set_nuisance_shear_photoz(
  const double* shifts, // per-bin shifts [n]
  const int n // must equal redshift.shear_nbin
)
{
  if (0 == redshift.shear_nbin) {
    log_fatal("threepcf bridge: declare the source tomography before "
              "the photo-z shifts");
    exit(1);
  }
  if (NULL == shifts
      || redshift.shear_nbin != n) {
    log_fatal("threepcf bridge: expected %d photo-z shifts, got %d",
              redshift.shear_nbin, n);
    exit(1);
  }
  int cache_update = 0;
  for (int i=0; i<redshift.shear_nbin; i++) {
    if (!isfinite(shifts[i])) {
      log_fatal("threepcf bridge: photo-z shift %d is nonfinite", i);
      exit(1);
    }
    if (fdiff(nuisance.photoz[0][0][i], shifts[i])) {
      cache_update = 1;
      nuisance.photoz[0][0][i] = shifts[i];
    }
  }
  if (1 == cache_update) {
    nuisance.random_photoz_shear = cosmolike_next_tag();
  }
}

// init_IA_fastpt equivalent: the IA model registry flags. IA_MODEL_NLA is
// the nonlinear linear alignment model; IA_MODEL_TATT adds the tidal
// torque and density-weighting operators.
void threepcf_core_init_ia(
  const int ia_model, // 0 = IA_MODEL_NLA, 1 = IA_MODEL_TATT
  const int ia_redshift_evolution, // NO_IA .. IA_REDSHIFT_EVOLUTION (IA.h)
  const int ia_code // 0 = C-FAST-PT; other backends unsupported
)
{
  if (0 != ia_code) {
    log_fatal("threepcf bridge supports only IA_code = 0 (C-FAST-PT); got %d",
              ia_code);
    exit(1);
  }
  // The model registry and backend both feed IA consumers. The backend
  // also selects FPTbias, whose consumers key on random_galaxy_bias.
  if (nuisance.IA_MODEL != ia_model ||
      nuisance.IA != ia_redshift_evolution ||
      nuisance.IA_code != ia_code) {
    nuisance.random_ia = cosmolike_next_tag();
    if (nuisance.IA_code != ia_code) {
      nuisance.random_galaxy_bias = cosmolike_next_tag();
    }
    // The meaning of the ia[][] rows depends on the redshift mode
    // (structs.h): under IA_REDSHIFT_BINNING, ia[1][2] is the A_2
    // amplitude of bin 2, while under IA_REDSHIFT_EVOLUTION it is the
    // velocity-shear amplitude C_t. A value left by the old mode would
    // be read with the new meaning.
    //
    // Rule: a mode change resets every IA amplitude to zero, and the
    // caller installs them again under the new mode. A change of
    // IA_MODEL alone keeps the amplitudes, since their meaning stays.
    if (nuisance.IA != ia_redshift_evolution) {
      for (int i=0; i<MAX_SIZE_ARRAYS; i++) {
        nuisance.ia[0][i] = 0.0;
        nuisance.ia[1][i] = 0.0;
        nuisance.ia[2][i] = 0.0;
      }
    }
  }
  if (0 == ia_model
      || 1 == ia_model) {
    nuisance.IA_MODEL = ia_model;
  }
  else {
    log_fatal("threepcf bridge: invalid IA_MODEL = %d", ia_model);
    exit(1);
  }
  if (NO_IA == ia_redshift_evolution
      || IA_NLA_LF == ia_redshift_evolution
      || IA_REDSHIFT_BINNING == ia_redshift_evolution
      || IA_REDSHIFT_EVOLUTION == ia_redshift_evolution) {
    nuisance.IA = ia_redshift_evolution;
  }
  else {
    log_fatal("threepcf bridge: invalid IA mode = %d",
              ia_redshift_evolution);
    exit(1);
  }
  nuisance.IA_code = ia_code;
}

// set_nuisance_IA equivalent: amplitudes for the active nuisance.IA
// mode (structs.h documents the ia[][] registry rows).
void threepcf_core_set_nuisance_ia(
  const double* A1, // tidal alignment [n]: binned, one per source bin;
                    // power law, [0] amplitude and [1] z exponent
  const double* A2, // tidal torque [n]: binned, one per source bin;
                    // power law, [0] amplitude and [1] z exponent
  const double* BTA, // density weighting [n]: binned, one per source
                     // bin; power law, entry [0] only is read
  const int n // length of every array: at least shear_nbin in both
              // modes, and at least 2 under the power law
)
{
  if (0 == redshift.shear_nbin) {
    log_fatal("threepcf bridge: declare the source tomography before "
              "the IA amplitudes");
    exit(1);
  }
  if (NULL == A1
      || NULL == A2
      || NULL == BTA
      || n < redshift.shear_nbin) {
    log_fatal("threepcf bridge: the IA amplitudes need at least "
              "shear_nbin = %d entries, got %d", redshift.shear_nbin,
              n);
    exit(1);
  }
  int cache_update = 0;
  // The normalization C_1 rho_crit = 0.01389 is the dimensionless
  // product of the tidal-alignment constant C_1 = 5e-14 in
  // h^-2 Msun^-1 Mpc^3 and the critical density rho_crit =
  // 2.77536627e11 in h^2 Msun/Mpc^3. Every call writes it, exactly
  // as the full core's installer does.
  if (fdiff(nuisance.c1rhocrit_ia, 0.01389)) {
    nuisance.c1rhocrit_ia = 0.01389;
    cache_update = 1;
  }
  if (IA_REDSHIFT_BINNING == nuisance.IA) {
    for (int i=0; i<redshift.shear_nbin; i++) {
      if (!isfinite(A1[i])
          || !isfinite(A2[i])
          || !isfinite(BTA[i])) {
        log_fatal("threepcf bridge: IA amplitude %d is nonfinite", i);
        exit(1);
      }
      if (fdiff(nuisance.ia[0][i], A1[i]) ||
          fdiff(nuisance.ia[1][i], A2[i]) ||
          fdiff(nuisance.ia[2][i], BTA[i])) {
        nuisance.ia[0][i] = A1[i];
        nuisance.ia[1][i] = A2[i];
        nuisance.ia[2][i] = BTA[i];
        cache_update = 1;
      }
    }
  }
  else if (IA_REDSHIFT_EVOLUTION == nuisance.IA) {
    // the power law reads A1[0], A1[1], A2[0], A2[1] and BTA[0]
    if (n < 2) {
      log_fatal("threepcf bridge: the IA power law needs two entries "
                "of A1 and A2 (amplitude, redshift exponent)");
      exit(1);
    }
    if (!isfinite(A1[0])
        || !isfinite(A1[1])
        || !isfinite(A2[0])
        || !isfinite(A2[1])
        || !isfinite(BTA[0])) {
      log_fatal("threepcf bridge: an IA power-law entry is nonfinite");
      exit(1);
    }
    // The pivot of the (1 + z) power laws: 1 + z_pivot with
    // z_pivot = 0.62, the fixed IA pivot redshift of the full core.
    if (fdiff(nuisance.oneplusz0_ia, 1.62)) {
      nuisance.oneplusz0_ia = 1.62;
      cache_update = 1;
    }
    if (fdiff(nuisance.ia[0][0], A1[0]) ||
        fdiff(nuisance.ia[0][1], A1[1]) ||
        fdiff(nuisance.ia[1][0], A2[0]) ||
        fdiff(nuisance.ia[1][1], A2[1]) ||
        fdiff(nuisance.ia[2][0], BTA[0])) {
      nuisance.ia[0][0] = A1[0];
      nuisance.ia[0][1] = A1[1];
      nuisance.ia[1][0] = A2[0];
      nuisance.ia[1][1] = A2[1];
      nuisance.ia[2][0] = BTA[0];
      cache_update = 1;
    }
  }
  if (1 == cache_update) {
    nuisance.random_ia = cosmolike_next_tag();
  }
}

// Set the velocity-shear amplitude C_t.
void threepcf_core_set_nuisance_ia_ct(
  const double ct // velocity-shear alignment amplitude
)
{
  // ia[1][2] is C_t only under IA_REDSHIFT_EVOLUTION; in any other
  // mode the slot means something else, so a write here would
  // silently change that other parameter
  if (IA_REDSHIFT_EVOLUTION != nuisance.IA) {
    log_fatal("threepcf bridge: C_t needs nuisance.IA = "
              "IA_REDSHIFT_EVOLUTION (got IA = %d); under "
              "IA_REDSHIFT_BINNING the slot ia[1][2] holds the bin-2 A2 "
              "amplitude", nuisance.IA);
    exit(1);
  }
  if (!isfinite(ct)) {
    log_fatal("threepcf bridge: C_t is nonfinite");
    exit(1);
  }
  int cache_update = 0;
  if (fdiff(nuisance.ia[1][2], ct)) {
    nuisance.ia[1][2] = ct;
    cache_update = 1;
  }
  if (1 == cache_update) {
    nuisance.random_ia = cosmolike_next_tag();
  }
}

// initial_setup equivalent for the standalone module.
void threepcf_core_initial_setup(void)
{
  // Reset the shared structs and the state owned by the 3D physics,
  // FAST-PT and bridge modules.
  reset_core_structs();
  reset_bary_struct();
  reset_FPT_from_python();
  reset_threepcf_core_bridge();
}

// ===========================================================================
// FINITE TRIANGLE INTEGRATION FOR APERTURE MASS
// ===========================================================================
// From here to the end of the file the functions read only their
// arguments: flat C arrays the caller owns. They read no global struct
// and no bridge state. The caller checks units, bin definitions, sizes,
// finite inputs and that no two buffers overlap.
//
// Aperture mass averages the projected mass density inside a circular
// window with a compensated filter: the filter integrates to zero, so a
// constant density sheet contributes nothing. Its third moment measures
// the skewness of the projected density field.
//
// The four complex three-point correlations of the shear (the natural
// components Gamma_0..Gamma_3) contain the information to rebuild that
// moment. The kernels belong to the Gaussian aperture filter, whose
// Fourier transform is
//
//   U(ell R) = (ell R)^2 exp[-(ell R)^2 / 2] / 2,
//
// with ell the angular multipole and R the aperture radius.
//
// Sources (CREDITS.md and the license notices give the full credits):
//   - unequal-radius aperture statistics: Schneider, Kilbinger &
//     Lombardi (2005), A&A 431, 9, arXiv:astro-ph/0308328;
//   - equal-radius limit: Jarvis, Bernstein & Jain (2004), MNRAS 352,
//     338;
//   - centroid and SAS conventions: TreeCorr's _calculateT and
//     calculateMap3 (Jarvis);
//   - natural components: fastnc, Sugiyama et al. (2024),
//     arXiv:2407.01798, and the aperture workflow of Gomes et al.
//     (2025), arXiv:2503.03964.
// These routines implement the published math in C.
//
// A finite side-angle-side (SAS) grid labels a triangle by two side
// lengths and the angle between them. The aperture functions integrate
// the triangle bins the caller passes in, and nothing else; a finite
// set of bins is not the infinite-domain aperture statistic.
//
// Finite coverage and quadrature can therefore mix E modes (the
// curl-free shear pattern that gravitational lensing produces) with B
// modes (the divergence-free pattern), even when the physical field
// carries E modes only.
//
// The opening angle phi lies strictly between zero and pi. That bound
// excludes collinear triangles, whose centroid can coincide with a
// vertex; at such a vertex the direction that projects the spin-2 shear
// is undefined. Nearly collinear triangles stay inside the domain, so
// the caller still checks their numerical accuracy.

// v2d holds two doubles, one per SIMD lane (the file header defines
// SIMD). The aperture contraction gives each lane a separate output,
// whose triangle sum accumulates in a fixed order and never mixes with
// the other lane. The two-point quadrature gives the lanes adjacent
// nodes of one sum and adds them back in the scalar order. No optional
// scalar implementation exists.


// A positive physical length can still overflow or underflow the
// dimensionless products below. The checks below stop the program
// before a zero or infinite denominator enters a kernel,
// because replacing such a value by a clipped one would change the
// kernel silently. Each check names the arithmetic stage that failed
// through log_fatal and then exits.


// ---------------------------------------------------------------------------
// Four complex kernels for one ordered set of aperture radii.
//
// PHYSICAL DERIVATION & LOGIC FLOW
// Work in units of the first aperture radius R1. The triangle vertices
// are complex numbers:
//   x_0 = 0                            the vertex of radius R1;
//   x_1 = other = (d3/R1) exp(i phi)   the vertex of radius R2;
//   x_2 = side = d2/R1 (real)          the vertex of radius R3.
//
// Each vertex carries a complex offset q_i = c - x_i pointing from the
// vertex to the centroid c = (side + other)/3 (the code's centroid[i]).
// The three offsets add to zero because the centroid is the mean of the
// vertices.
//
// The offsets carry the two pieces of the kernel:
//   - their squared lengths |q_i|^2 feed the Gaussian aperture
//     convolution and stay the same when the whole triangle rotates;
//   - their phases record how each vertex is oriented around the
//     centroid. A shear is a spin-2 quantity: rotating the reference
//     direction shifts its complex phase by twice the rotation angle,
//     and the phases of the q_i supply exactly that rotation.
//
// Unequal radii (R1, R2, R3) enter through the dimensionless weights
//
//   a_i = (R_i/R1)^2 / Theta2,
//   Theta2 = sqrt[(R1^2 R2^2 + R1^2 R3^2 + R2^2 R3^2)/(3 R1^4)],
//
// where Theta2 averages the three pairwise products of squared radii
// and takes a square root: an effective squared radius in units of
// R1^2, so for equal radii every a_i is 1. The weights build the
// dimensionless filter functions f_i and g_i of Schneider, Kilbinger &
// Lombardi (2005), which carry the whole effect of the unequal filter
// sizes.
//
// The four kernels differ only in which shear is conjugated. Kernel 0
// conjugates none. Kernel i (i = 1, 2, 3) conjugates the shear at
// vertex x_{i-1}, whose centroid offset is q_{i-1}. The loop below
// cycles through the vertices because each kernel evaluates the same
// published expression, read from a different starting vertex.
//
// Cache invalidation: no cache. The inputs describe one triangle and
// one ordered radius triplet, so there is nothing to reuse.
//
// A nonrepresentable geometry returns zero; the caller reports it after
// the OpenMP workers join.
//
// Thread safety: the helper writes only local arrays and the caller's
// four output values. static keeps it private to this file; inline
// lets the compiler expand calls while an unoptimized debug build
// still keeps a callable definition.
// ---------------------------------------------------------------------------
static inline int aperture_kernel_3pcf(
  const double side,              // d2/R1, positive
  const double complex other,     // (d3/R1)*exp(i*phi)
  const double ratio2,            // R2/R1, positive
  const double ratio3,            // R3/R1, positive
  double complex* kernel         // out: kernels T_0..T_3 [4], no measure
)
{
  // This guard protects the Gaussian normalization: the squared radius
  // ratios feed it, and a ratio near sqrt(DBL_MAX) squares to
  // infinity. The guard rejects such an input before its square can
  // reach a square root or a divisor. The bound comes from double
  // precision alone, not from an angular or physical cut.
  const double largest_ratio = sqrt(DBL_MAX);
  if (!isfinite(side)
      || side <= 0.0
      || !isfinite(creal(other))
      || !isfinite(cimag(other))
      || !isfinite(ratio2)
      || !isfinite(ratio3)
      || ratio2 <= 0.0
      || ratio3 <= 0.0
      || ratio2 > largest_ratio
      || ratio3 > largest_ratio) {
    return 0;
  }

  const double radius2_sq = ratio2*ratio2;
  const double radius3_sq = ratio3*ratio3;
  if (!isfinite(radius2_sq)
      || radius2_sq <= 0.0
      || !isfinite(radius3_sq)
      || radius3_sq <= 0.0) {
    return 0;
  }

  const double theta_argument = (radius2_sq + radius3_sq
                                + radius2_sq*radius3_sq)/3.0;
  if (!isfinite(theta_argument)
      || theta_argument <= 0.0) {
    return 0;
  }

  const double theta2 = sqrt(theta_argument);
  const double theta4 = theta2*theta2;
  const double theta6 = theta4*theta2;
  if (!isfinite(theta4)
      || theta4 <= 0.0
      || !isfinite(theta6)
      || theta6 <= 0.0) {
    return 0;
  }

  const double aperture_sq[3] = {
    1.0/theta2, radius2_sq/theta2, radius3_sq/theta2
  };

  double complex centroid[3];
  double distance_sq[3];
  double complex filter_f[3];
  double complex filter_g_conj[3];

  centroid[0] = (side + other)/3.0;
  centroid[1] = centroid[0] - other;
  centroid[2] = centroid[0] - side;

  // Loop overview: one iteration computes, for one vertex, its squared
  // distance from the centroid and the two filter values f_i and g_i
  // that encode the unequal aperture radii.
  //
  // The indices next and last walk the other two vertices in cyclic
  // order, because the published filter at a vertex mixes the aperture
  // weights a_i of its two neighbors. conj changes i to -i and therefore
  // reverses a complex phase.
  for (int vertex=0; vertex<3; vertex++) {
    const int next = (vertex + 1)%3;
    const int last = (vertex + 2)%3;
    const double real_part = creal(centroid[vertex]);
    const double imag_part = cimag(centroid[vertex]);

    // This guard protects the projected direction: a centroid offset
    // can approach zero even with 0 < phi < pi, and its squared length
    // can then underflow to exactly zero in double precision. The
    // check runs before the division that forms the direction; the
    // code clips no angle and moves no vertex.
    distance_sq[vertex] = real_part*real_part + imag_part*imag_part;
    if (!isfinite(distance_sq[vertex])
        || distance_sq[vertex] <= 0.0) {
      return 0;
    }

    const double complex direction =
      (centroid[next] - centroid[last])/centroid[vertex];

    filter_f[vertex] = (aperture_sq[next] + aperture_sq[last])*0.5
      + (aperture_sq[next] - aperture_sq[last])*direction/6.0;
    filter_g_conj[vertex] = conj(aperture_sq[next]*aperture_sq[last]
      + (aperture_sq[last] - aperture_sq[next])
        *aperture_sq[vertex]*direction/3.0);
  }

  // Integrating the triangle over the common aperture center leaves a
  // Gaussian in the centroid offsets; exponent is its argument, the Z
  // of Schneider, Kilbinger & Lombardi (2005). The
  // division by theta4 in the prefactor restores the area
  // normalization in units of the first aperture radius R1.
  const double exponent =
    ((2.0*aperture_sq[1] + 2.0*aperture_sq[2] - aperture_sq[0])
       *distance_sq[0]
     + (2.0*aperture_sq[2] + 2.0*aperture_sq[0] - aperture_sq[1])
       *distance_sq[1]
     + (2.0*aperture_sq[0] + 2.0*aperture_sq[1] - aperture_sq[2])
       *distance_sq[2])/(6.0*theta2);
  const double radial_product =
    distance_sq[0]*distance_sq[1]*distance_sq[2];

  // This guard protects the conjugated-shear kernels, which divide by
  // this product: three individually representable distances can
  // still multiply to an overflowing or underflowing product.
  if (!isfinite(radial_product)
      || radial_product <= 0.0) {
    return 0;
  }

  const double prefactor = -aperture_sq[0]*aperture_sq[1]
    *aperture_sq[2]*exp(-exponent)/theta4;
  const double complex all_f_conj =
    conj(filter_f[0])*conj(filter_f[1])*conj(filter_f[2]);

  kernel[0] = prefactor*radial_product*all_f_conj*all_f_conj
    /(24.0*theta6);

  // Loop overview: one iteration builds the kernel that conjugates the
  // shear at one vertex. Conjugating one shear brings in the
  // lower-degree Gaussian moments of Schneider, Kilbinger & Lombardi
  // (2005): the three terms below have degrees six, four and two in the
  // centroid offset lengths.
  //
  // phase_b is the paper's quantity b: the conjugated-squared centroid
  // offset of this vertex times the offsets of the other two. It carries
  // the phase difference that the conjugated vertex introduces.
  for (int vertex=0; vertex<3; vertex++) {
    const int next = (vertex + 1)%3;
    const int last = (vertex + 2)%3;
    const double complex centroid_conj = conj(centroid[vertex]);
    const double complex phase_b = centroid_conj*centroid_conj
      *centroid[next]*centroid[last];
    const double complex other_f_conj =
      conj(filter_f[next])*conj(filter_f[last]);
    const double complex sixth = radial_product
      *filter_f[vertex]*filter_f[vertex]*other_f_conj*other_f_conj
      /(24.0*theta6);
    const double complex fourth = phase_b*filter_f[vertex]
      *other_f_conj*filter_g_conj[vertex]/(9.0*theta4);
    const double complex second =
      (phase_b*phase_b*filter_g_conj[vertex]*filter_g_conj[vertex]
       + 2.0*aperture_sq[next]*aperture_sq[last]
         *distance_sq[next]*distance_sq[last]*phase_b*other_f_conj)
      /(27.0*theta2*radial_product);

    kernel[vertex + 1] = prefactor*(sixth - fourth + second);
  }
  return 1;
}


// ---------------------------------------------------------------------------
// Construct reusable weights on the measured finite triangle grid.
//
// PHYSICAL DERIVATION & LOGIC FLOW
// The aperture third moment integrates the shear correlations over all
// triangle shapes. Write the first side as the real length s and the
// second side as the complex number t. The integral runs over s and
// over the two-dimensional t with the polar area measure
//
//   s ds d^2t / (2 pi),   d^2t = |t| d|t| dphi.
//
// Both side grids bin logarithmically, so ds = s dlnd and
// d|t| = |t| dlnd, and one triangle bin carries the measure
//
//   measure = s^2 |t|^2 dlnd^2 dphi/(2 pi).
//
// Measuring the sides in units of the first aperture radius R1, as
// s = d2/R1 and |t| = d3/R1, makes this measure dimensionless.
//
// The SAS grid stores each triangle in one orientation, 0 < phi < pi.
// The loop therefore adds a second kernel with the radii R2 and R3
// exchanged; this mirrored-radius term represents the reflected
// triangle in this estimator. The exchange is an estimator convention:
// it does not exchange source-bin labels, and it does not create a
// tomographic permutation identity.
//
// The four kernels T_mu pair with the four natural components Gamma_mu
// of the shear three-point correlation, and the real aperture third
// moment is
//
//   <M_ap^3> = Re[ (1/4) sum_mu T_mu Gamma_mu ].
//
// This function folds the bin measure and the factor 1/4 into the
// weights, so applying them later is one complex dot product. The input
// Gamma must already carry the projection and the component ordering
// that threepcf.h documents.
//
// Cache invalidation: this function always overwrites every weight. A
// caller who keeps the weights must rebuild them after any change of
// coordinates, bin widths, radii or conventions, even when the array
// dimensions stay the same. Cosmology alone never changes these purely
// geometric weights.
//
// Thread safety: each OpenMP worker owns one (filter, first-side-bin)
// slice of the output; all workers read the same inputs. When an
// enclosing OpenMP team is already active, this function runs on the
// calling thread without opening a nested team, so concurrent callers
// must pass separate outputs.
// ---------------------------------------------------------------------------
void aperture_weights_3pcf(
  const int nd2,                 // first-side count
  const int nd3,                 // second-side count
  const int nphi,                // opening-angle count
  const int nfilter,             // aperture-triplet count
  const double* d2,             // radians [nd2]
  const double* d3,             // radians [nd3]
  const double* phi,            // radians [nphi]
  const double dlnd,            // logarithmic side-bin width
  const double dphi,            // angle width, radians
  const double* filters,        // radians [nfilter,3]
  double* weights_real,         // out: Re of measure*T_mu/4, the M_ap^3
                                // weights [nfilter,4,ntriangle]
  double* weights_imag          // out: Im of the same weights, same shape
)
{
  if (nd2 < 1 || nd3 < 1 || nphi < 1 || nfilter < 1
      || NULL == d2 || NULL == d3 || NULL == phi
      || NULL == filters || NULL == weights_real || NULL == weights_imag) {
    log_fatal("aperture_weights_3pcf: invalid dimensions or arrays");
    exit(1);
  }
  if ((size_t)nd2 > SIZE_MAX/(size_t)nd3
      || (size_t)nd2*(size_t)nd3 > SIZE_MAX/(size_t)nphi) {
    log_fatal("aperture_weights_3pcf: triangle count overflows");
    exit(1);
  }
  const double two_pi = 2.0*M_PI;
  const size_t ntriangle = (size_t)nd2*(size_t)nd3*(size_t)nphi;
  int failed = 0;

  for (int filter=0; filter<nfilter; filter++) {
    if (!(isfinite(filters[3*(size_t)filter])
          && filters[3*(size_t)filter] > 0.0)) {
      log_fatal(
          "aperture_weights_3pcf: first aperture radius must be positive and finite");
      exit(1);
    }
  }

  // bin_factor carries the constant part of the bin measure and the
  // final factor 1/4 of the aperture estimator; the loop multiplies
  // in the s^2 |t|^2 part separately for each triangle.
  const double bin_factor = 0.25*dlnd*dlnd*dphi/two_pi;

  // Loop overview: one slice fixes the aperture triplet and the first
  // side, then sweeps every second side and opening angle. collapse(2)
  // spreads both outer indices across the team, which offers many
  // more independent tasks than the aperture triplets alone.
  // schedule(static) gives each worker a fixed set of slices, and no
  // worker writes into another worker's output.
#ifdef _OPENMP
  // Cap the team by the number of independent geometric slices.
  const size_t jobs = (size_t)nfilter*nd2;
  int workers = omp_in_parallel() ? 1 : omp_get_max_threads();
  if (jobs > 0 && jobs < (size_t)workers) {
    workers = (int)jobs;
  }
#pragma omp parallel for collapse(2) schedule(static) reduction(|:failed) \
  num_threads(workers) if(!omp_in_parallel())
#endif
  for (int filter=0; filter<nfilter; filter++) {
    for (int first=0; first<nd2; first++) {
      const double radius1 = filters[3*(size_t)filter];
      const double ratio2 = filters[3*(size_t)filter + 1]/radius1;
      const double ratio3 = filters[3*(size_t)filter + 2]/radius1;
      const double side = d2[first]/radius1;

      // Each second-side bin fixes the remaining radial area factor.
      // This code never assumes the d2 and d3 grids are equal; it only
      // uses that both share the logarithmic width dlnd.
      for (int second=0; second<nd3; second++) {
        const double other_length = d3[second]/radius1;

        // This guard protects the triangle construction: a physical
        // length can be finite while its ratio to the aperture radius
        // overflows or underflows. The check refuses both cases before
        // the code builds the complex triangle and its area measure
        // from these ratios.
        if (!isfinite(side)
            || side <= 0.0
            || !isfinite(other_length)
            || other_length <= 0.0) {
          failed = 1;
          continue;
        }

        const double measure = bin_factor*side*side
          *other_length*other_length;

        // Loop overview: each angle fixes one triangle. The first side
        // lies along the positive real axis and the second side at
        //
        //   other_length exp(i phi) = other_length (cos phi + i sin phi),
        //
        // so the opening angle turns the second side counterclockwise
        // from the first. phi stays the fastest-changing index, so the
        // flat triangle index below matches the layout of threepcf.h.
        //
        // transform_3pcf.c draws the same angle clockwise because it
        // follows fastnc, whose angle is minus TreeCorr's (Sugiyama et
        // al. (2024), arXiv:2407.01798). The correlations that meet
        // these weights arrive in the TreeCorr component order and
        // sign, so each file draws its own convention.
        for (int angle=0; angle<nphi; angle++) {
          const double complex other = other_length
            *(cos(phi[angle]) + I*sin(phi[angle]));
          double complex direct[4];
          double complex mirrored[4];
          const size_t triangle =
            ((size_t)first*(size_t)nd3 + (size_t)second)*(size_t)nphi
            + (size_t)angle;

          if (!(aperture_kernel_3pcf(side, other, ratio2, ratio3, direct)
                && aperture_kernel_3pcf(side, other, ratio3, ratio2,
                  mirrored))) {
            failed = 1;
            continue;
          }

          // Store one row per natural component. Both orientations use
          // the same physical bin measure, and both enter the weight
          // here, before the caller takes a real part against its
          // complex correlation function.
          for (int component=0; component<4; component++) {
            const size_t offset =
              (4*(size_t)filter + (size_t)component)*ntriangle + triangle;
            const double complex weight =
              measure*(direct[component] + mirrored[component]);

            weights_real[offset] = creal(weight);
            weights_imag[offset] = cimag(weight);
          }
        }
      }
    }
  }
  if (failed) {
    log_fatal("aperture_weights_3pcf: geometry is not representable "
              "at side-to-radius ratios or centroid distances");
    exit(1);
  }
}


// ---------------------------------------------------------------------------
// Contract fixed geometric weights with one or more source combinations.
//
// PHYSICAL DERIVATION & LOGIC FLOW
// Write one weight as w = wr + i*wi and one correlation value as
// gamma = gr + i*gi. The real part of their product is
//
//   Re(w gamma) = wr*gr - wi*gi,
//
// and the aperture moment sums this expression over the four natural
// components and over every triangle. Each source combination is an
// independent sum, and all of them share the same geometric weights.
//
// Any multiplicative shear calibration belongs in the correlations the
// caller passes in, or in a calibration the caller applies to the
// result afterward.
//
// Cache invalidation: no cache and no allocation. This function
// borrows the weights and correlations read-only.
//
// Thread safety: one worker owns one source combination and one pair
// of aperture outputs. The two SIMD lanes hold those two outputs and
// accumulate components, then triangles, in a fixed order. No
// horizontal sum (a sum across lanes) and no OpenMP reduction mixes the
// lanes, so the thread count cannot change the summation order.
// ---------------------------------------------------------------------------
void aperture_apply_3pcf(
  const int nfilter,             // aperture-triplet count
  const int ntriangle,           // flattened triangle count
  const int nsample,             // source-combination count
  const double* wr,             // [nfilter,4,ntriangle]
  const double* wi,             // [nfilter,4,ntriangle]
  const double* gamma_real,     // [nsample,4,ntriangle]
  const double* gamma_imag,     // [nsample,4,ntriangle]
  double* out                    // [nsample,nfilter]
)
{
  if (nfilter < 1 || ntriangle < 1 || nsample < 1
      || NULL == wr || NULL == wi || NULL == gamma_real
      || NULL == gamma_imag || NULL == out) {
    log_fatal("aperture_apply_3pcf: invalid dimensions or arrays");
    exit(1);
  }
  if ((size_t)ntriangle > SIZE_MAX/4) {
    log_fatal("aperture_apply_3pcf: row size overflows");
    exit(1);
  }
  const size_t row_size = 4*(size_t)ntriangle;

  // The number of lane pairs is the integer ceiling of nfilter/2, so
  // an odd aperture count gets one final pair that duplicates its
  // single aperture (see the lane comment below).
  const int filter_pairs = nfilter/2 + nfilter%2;

  // Scalar meaning of each independent output lane:
  //
  //   sum += wr[row]*gamma_real[row] - wi[row]*gamma_imag[row];
  //
  // Both lanes read the same correlation values and apply different
  // aperture weights. When nfilter is odd, the last pair loads its
  // single aperture into both lanes, and the guarded store at the end
  // discards the duplicate lane; the duplication keeps every weight read
  // inside the arrays.
#ifdef _OPENMP
  // A single source combination often asks for only a few aperture
  // radii, and workers beyond the number of independent output pairs
  // would sit idle. This cap changes only the scheduling; it never
  // changes the component/triangle summation order.
  const size_t jobs = (size_t)nsample*filter_pairs;
  int workers = omp_in_parallel() ? 1 : omp_get_max_threads();
  if (jobs > 0 && jobs < (size_t)workers) {
    workers = (int)jobs;
  }
#pragma omp parallel for collapse(2) schedule(static) \
  num_threads(workers) if(!omp_in_parallel())
#endif
  for (int sample=0; sample<nsample; sample++) {
    for (int pair=0; pair<filter_pairs; pair++) {
      const int first_filter = 2*pair;
      int second_filter = first_filter + 1;
      if (second_filter == nfilter) {
        second_filter = first_filter;
      }

      // The caller guarantees separate input and output storage.
      // Reading through these local restrict pointers lets the
      // compiler assume that a write to out never changes a weight or
      // a correlation that this loop still reads.
      const double* restrict first_wr = wr + first_filter*row_size;
      const double* restrict first_wi = wi + first_filter*row_size;
      const double* restrict second_wr = wr + second_filter*row_size;
      const double* restrict second_wi = wi + second_filter*row_size;
      const double* restrict real_row = gamma_real + sample*row_size;
      const double* restrict imag_row = gamma_imag + sample*row_size;

      // scalar: for each filter f, sum over row in increasing order:
      //   out[sample,f] += wr[f,row]*gamma_real[sample,row]
      //                    - wi[f,row]*gamma_imag[sample,row].
      // Lanes 0/1 own neighboring filters; an odd last filter reuses lane 0
      // and discards lane 1, so no separate scalar loop is needed.
      // Initialize both independent aperture sums to zero.
      v2d vSum = simde_mm_setzero_pd();

      // Loop overview: the flat row order visits natural component 0
      // through 3 and, inside each component, every triangle the
      // caller passed. Both lanes keep this same order.
      for (size_t row=0; row<row_size; row++) {
        // Lane 0 receives the first aperture; lane 1 receives the second.
        const v2d vWeightReal = simde_mm_set_pd(
          second_wr[row], first_wr[row]);
        // Use the same lane order for the imaginary weight coefficients.
        const v2d vWeightImag = simde_mm_set_pd(
          second_wi[row], first_wi[row]);
        // Broadcast one real correlation value to both aperture lanes.
        const v2d vGammaReal = simde_mm_set1_pd(real_row[row]);
        // Broadcast its imaginary part to those same two lanes.
        const v2d vGammaImag = simde_mm_set1_pd(imag_row[row]);

        // Multiply wr*gr separately for each aperture output.
        const v2d vRealProduct = simde_mm_mul_pd(vWeightReal, vGammaReal);
        // Multiply wi*gi separately for each aperture output.
        const v2d vImagProduct = simde_mm_mul_pd(vWeightImag, vGammaImag);
        // The real part of w*gamma is wr*gr-wi*gi, without conjugation.
        const v2d vContribution = simde_mm_sub_pd(
          vRealProduct, vImagProduct);
        // Add this triangle/component to each output's existing sum.
        vSum = simde_mm_add_pd(vSum, vContribution);
      }

      double values[2];
      // Store lane 0 at values[0] and lane 1 at values[1]. storeu needs
      // two valid doubles but does not require a vector-aligned address.
      simde_mm_storeu_pd(values, vSum);

      out[(size_t)sample*(size_t)nfilter + (size_t)first_filter] = values[0];
      if (second_filter != first_filter) {
        out[(size_t)sample*(size_t)nfilter + (size_t)second_filter] =
          values[1];
      }
    }
  }
}

// ===========================================================================
// BIN-AVERAGED TWO-POINT FUNCTIONS FROM CALLER SPECTRA
// ===========================================================================

// A reusable owner for the quadrature key, distinct kernels and
// row-to-kernel mapping. Destroy it with xi_kernel_plan_destroy_3pcf.
struct xi_kernel_plan_3pcf {
  int nrow, nell, ntheta;
  double *ell, *dell, *theta, *theta_weight, *kernels;
  int *sign, *row_kernel;
};


// Own both the full quadrature key and its distinct Bessel kernels. The
// equality grouping and kernel arithmetic are the same as the direct path.
xi_kernel_plan_3pcf* xi_kernel_plan_create_3pcf(
    int nrow,                    // number of shear rows
    int nell,                    // multipole nodes per row
    int ntheta,                  // angle samples per bin
    const double* ell,           // multipoles [nell]
    const double* dell,          // multipole weights [nell]
    const double* theta,         // angular separations in radians [nrow,ntheta]
    const double* theta_weight,  // angle weights [nrow,ntheta]
    const int* sign              // +1 for xi+, -1 for xi- [nrow]
  )
{
  // Rows for different source pairs often share identical separation
  // bins. Find one representative row for each distinct (bins, sign)
  // combination, so the Bessel average is prepared only once and every
  // spectrum then reads its kernel at contiguous ell nodes.
  if (!(nrow > 0 && nell > 0 && ntheta > 0
        && ell && dell && theta && theta_weight && sign)) {
    log_fatal(
        "3pcf xi: positive dimensions and all input/output arrays required");
    exit(1);
  }
  if ((size_t)nrow > (size_t)INT_MAX/(size_t)ntheta
      || (size_t)nrow > (size_t)INT_MAX/(size_t)nell) {
    log_fatal("3pcf xi: row dimensions overflow the core allocator count");
    exit(1);
  }
  const size_t angle_count = (size_t)nrow*ntheta;
  if ((size_t)nell > SIZE_MAX/sizeof(double)
      || angle_count > SIZE_MAX/sizeof(double)
      || (size_t)nrow > SIZE_MAX/sizeof(int)) {
    log_fatal("3pcf xi: quadrature byte count overflows");
    exit(1);
  }
  xi_kernel_plan_3pcf* plan = calloc1d_generic(1, sizeof(*plan));
  plan->nrow = nrow;
  plan->nell = nell;
  plan->ntheta = ntheta;
  plan->ell = malloc1d(nell);
  plan->dell = malloc1d(nell);
  plan->theta = malloc1d((int)angle_count);
  plan->theta_weight = malloc1d((int)angle_count);
  plan->sign = malloc1d_int(nrow);
  memcpy(plan->ell, ell, (size_t)nell*sizeof(double));
  memcpy(plan->dell, dell, (size_t)nell*sizeof(double));
  memcpy(plan->theta, theta, angle_count*sizeof(double));
  memcpy(plan->theta_weight, theta_weight, angle_count*sizeof(double));
  memcpy(plan->sign, sign, (size_t)nrow*sizeof(int));
  int* representative = malloc1d_int(nrow);
  plan->row_kernel = malloc1d_int(nrow);
  int* row_kernel = plan->row_kernel;
  int nkernel = 0;
  for (int row=0; row<nrow; row++) {
    if (!(1 == sign[row]
          || -1 == sign[row])) {
      log_fatal("physical 3pcf covariance: xi sign must be +1 or -1");
      exit(1);
    }
    int k = 0;
    for (; k<nkernel; k++) {
      const int previous = representative[k];
      int equal = sign[row] == sign[previous];
      for (int t=0; equal && t<ntheta; t++) {
        const size_t i = (size_t)row*ntheta + t;
        const size_t j = (size_t)previous*ntheta + t;
        equal = theta[i] == theta[j] && theta_weight[i] == theta_weight[j];
      }
      if (equal) {
        break;
      }
    }
    if (k == nkernel) {
      representative[nkernel++] = row;
    }
    row_kernel[row] = k;
  }

  if (!(nell > 0 && (size_t)nkernel <= (size_t)INT_MAX/(size_t)nell)) {
    log_fatal(
        "3pcf xi: workspace dimensions overflow the core allocator count");
    exit(1);
  }
  const size_t kernel_count = (size_t)nkernel*nell;
  if (kernel_count > SIZE_MAX/sizeof(double)) {
    log_fatal("3pcf xi: kernel byte count overflows");
    exit(1);
  }
  plan->kernels = malloc1d((int)kernel_count);
  double* kernels = plan->kernels;

  // Build each distinct kernel once: the Bessel function averaged over
  // the separation bin, times the integration measure ell*dell/(2*pi).
  // One worker owns one kernel, so no two workers share a write.
  #pragma omp parallel for if(!omp_in_parallel()) schedule(static)
  for (int k=0; k<nkernel; k++) {
    const int row = representative[k];
    const int order = 1 == sign[row] ? 0 : 4;
    for (int l=0; l<nell; l++) {
      double kernel = 0.0;
      for (int t=0; t<ntheta; t++) {
        const size_t index = (size_t)row*ntheta + t;
        kernel += theta_weight[index]
          *gsl_sf_bessel_Jn(order, ell[l]*theta[index]);
      }
      kernels[(size_t)k*nell + l] = ell[l]*dell[l]*(0.5*M_1_PI)*kernel;
    }
  }

  free(representative);
  return plan;
}


int xi_kernel_plan_matches_3pcf(
    const xi_kernel_plan_3pcf* plan,  // stored quadrature and kernels
    int nrow,                         // number of shear rows
    int nell,                         // multipole nodes per row
    int ntheta,                       // angle samples per bin
    const double* ell,                // multipoles [nell]
    const double* dell,               // multipole weights [nell]
    const double* theta,              // angular separations in radians [nrow,ntheta]
    const double* theta_weight,       // angle weights [nrow,ntheta]
    const int* sign                   // +1 for xi+, -1 for xi- [nrow]
  )
{
  if (!(plan && ell && dell && theta && theta_weight && sign
        && nrow == plan->nrow && nell == plan->nell
        && ntheta == plan->ntheta)) {
    return 0;
  }
  const size_t angle_count = (size_t)nrow*ntheta;
  return 0 == memcmp(plan->ell, ell, (size_t)nell*sizeof(double))
    && 0 == memcmp(plan->dell, dell, (size_t)nell*sizeof(double))
    && 0 == memcmp(plan->theta, theta, angle_count*sizeof(double))
    && 0 == memcmp(plan->theta_weight, theta_weight,
      angle_count*sizeof(double))
    && 0 == memcmp(plan->sign, sign, (size_t)nrow*sizeof(int));
}


void xi_kernel_plan_evaluate_3pcf(
    const xi_kernel_plan_3pcf* plan,  // prepared quadrature
    const double* spectra_e,          // E-mode spectra [nrow,nell]
    const double* spectra_b,          // B-mode spectra [nrow,nell]
    double* out                       // [nrow], bin-averaged xi values
  )
{
  if (!(plan && spectra_e && spectra_b && out)) {
    log_fatal("3pcf xi: plan, spectra and output required");
    exit(1);
  }
  const int nrow = plan->nrow;
  const int nell = plan->nell;
  const int* row_kernel = plan->row_kernel;
  const int* sign = plan->sign;
  const double* kernels = plan->kernels;

  // Contract each row's spectra with its kernel; one worker owns a row.
  // scalar: the calculation for every ell node l is
  //
  //   sum += kernel[l]*(ce[l] + sign*cb[l]);
  //
  // The vector loop runs two consecutive nodes per pass (lane 0 holds
  // node l, lane 1 holds node l + 1) and adds lane 0 before lane 1, the
  // scalar accumulation order.
  #pragma omp parallel for if(!omp_in_parallel()) schedule(static)
  for (int row=0; row<nrow; row++) {
    const double* kernel = kernels + (size_t)row_kernel[row]*nell;
    const double* ce = spectra_e + (size_t)row*nell;
    const double* cb = spectra_b + (size_t)row*nell;
    double sum = 0.0;
    int l = 0;

    // Broadcast the row's parity (+1 for xi+, -1 for xi-) to both
    // lanes: adjacent ell nodes use the same B-spectrum sign.
    const v2d parity = simde_mm_set1_pd(sign[row]);
    for (; l + 1 < nell; l += 2) {
      // Load the E spectrum at nodes l and l + 1; loadu needs no alignment.
      const v2d e = simde_mm_loadu_pd(ce + l);
      // Load the B spectrum at the same two nodes.
      const v2d b = simde_mm_loadu_pd(cb + l);
      // Apply the parity to B: xi- subtracts it, xi+ keeps it.
      const v2d signed_b = simde_mm_mul_pd(parity, b);
      // Form the two signal values C_E + sign*C_B, one per lane.
      const v2d signal = simde_mm_add_pd(e, signed_b);
      // Load the shared Bessel/bin/Fourier weights at these ell nodes.
      const v2d weight = simde_mm_loadu_pd(kernel + l);
      // Weight each lane's signal value independently.
      const v2d value = simde_mm_mul_pd(weight, signal);
      double lanes[2];
      // Store both lanes to the stack, then add low lane before high
      // lane: the scalar integration order.
      simde_mm_storeu_pd(lanes, value);
      sum += lanes[0];
      sum += lanes[1];
    }

    if (l < nell) {
      // An odd nell leaves this last node. In C, volatile marks accesses
      // as observable side effects that the compiler must preserve. This
      // temporary is private to the worker and provides no synchronization.
      // An FMA (fused multiply-add) computes a*b + c with one rounding,
      // while the SIMD lanes above round the product and the sum
      // separately. Storing the weighted product in the volatile double
      // and then reading it for += prevents contraction across those
      // accesses, preserving the lanes' separate rounding.
      volatile double weighted = kernel[l]*(ce[l] + sign[row]*cb[l]);
      sum += weighted;
    }

    out[row] = sum;
  }

}


void xi_kernel_plan_destroy_3pcf(xi_kernel_plan_3pcf* plan)
{
  if (NULL == plan) {
    return;
  }
  free(plan->kernels);
  free(plan->row_kernel);
  free(plan->ell);
  free(plan->dell);
  free(plan->theta);
  free(plan->theta_weight);
  free(plan->sign);
  free(plan);
}


// ---------------------------------------------------------------------------
// Bin-averaged two-point function of the shear,
//
//   xi[row] = integral ell dell/(2*pi) Jbar(ell) [C_E(ell) + sign*C_B(ell)],
//
// from E-mode and B-mode angular power spectra the caller already
// evaluated on the quadrature nodes. Jbar is a cylindrical Bessel
// function averaged over the row's separation nodes with the row's own
// weights:
//   - sign = +1, xi+: Jbar averages J_0, and the E and B spectra add;
//   - sign = -1, xi-: Jbar averages J_4, and the B spectrum subtracts.
//
// The function performs no ell interpolation and no binary search, so
// the caller controls the quadrature completely. The additive noise
// bias of the estimator is not removed. Argument shapes and units: see
// the declaration in threepcf.h.
// ---------------------------------------------------------------------------
// The C and notebook callers retain the original one-shot entry point.
void covariance_xi_from_power_3pcf(
    int nrow,                    // number of xi rows
    int nell,                    // Fourier quadrature nodes
    int ntheta,                  // separation samples per row
    const double* ell,           // multipoles [nell]
    const double* dell,          // dell weights [nell]
    const double* theta,         // radians [nrow,ntheta]
    const double* theta_weight,  // normalized weights [nrow,ntheta]
    const double* spectra_e,     // E angular spectra [nrow,nell]
    const double* spectra_b,     // B angular spectra [nrow,nell]
    const int* sign,             // +1 or -1 [nrow]
    double* out                  // bin-averaged xi [nrow]
  )
{
  if (!(nrow > 0 && nell > 0 && ntheta > 0
        && ell && dell && theta && theta_weight
        && spectra_e && spectra_b && sign && out)) {
    log_fatal(
      "3pcf xi: positive dimensions and all input/output arrays required");
    exit(1);
  }
  xi_kernel_plan_3pcf* plan = xi_kernel_plan_create_3pcf(
    nrow, nell, ntheta, ell, dell, theta, theta_weight, sign);
  xi_kernel_plan_evaluate_3pcf(plan, spectra_e, spectra_b, out);
  xi_kernel_plan_destroy_3pcf(plan);
}
