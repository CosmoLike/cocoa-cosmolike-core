// ---------------------------------------------------------------------------
// redshift_spline.c
//
// Tomographic redshift distributions and the projection kernels built
// from them. Everything downstream of the survey n(z) file lives here:
//
//   survey n(z) file
//     -> redshift.shear_zdist_table / clustering_zdist_table histograms
//     -> per-bin normalized splines (nz_source_photoz, nz_lens_photoz)
//     -> uniform fine grids (hot-path direct-index evaluation)
//     -> kernels g_tomo / g2_tomo / g_lens
//     -> Limber projections in cosmo2D.c
//
// The file also owns the tomographic pair bookkeeping (Z1/Z2/N_shear,
// ZL/ZS/N_ggl, ZCL1/ZCL2/N_CL) and the integration bounds amin_* and
// amax_*.
//
// Photo-z nuisance parameters enter through the global
//
//   nuisance.photoz[sample][param][bin]
//
//   sample = 0 (source/shear)   1 (lens/clustering)
//   param  = 0 (shift dz)       1 (stretch sigma)
//
// For example, nuisance.photoz[PHOTOZ_LENS][PHOTOZ_SHIFT][3] is the
// shift of lens bin 3. Lens bins can shift and stretch. Source bins
// can only shift.
//
// Caching idiom of the functions here whose tables follow changing inputs:
// each global (cosmology, redshift, nuisance, tomo, Ntable) carries a
// random_* stamp that changes whenever its contents do. A table stores
// the stamps it was built with and rebuilds when fdiff2 sees a mismatch.
//
// Static tables start from a sentinel no valid entry can equal (-42 in
// the int maps, NULL pointers, zeroed stamps kept nonzero by
// construction), so the first call always builds.
//
// Rebuilds are not thread-safe: the first call after any stamp change
// must happen outside OpenMP regions, which is why builders warm the
// caches single-threaded, e.g. "(void) nz_source_photoz(0., 0)".
//
// The exceptions carry no stamp: the pair maps Z1/Z2/N_shear and
// ZCL1/ZCL2/N_CL depend only on the bin counts and rebuild when their
// bin count changes. test_kmax fixes its distance across cosmology
// updates but refreshes it for new sampling or a new lens sample.
// ---------------------------------------------------------------------------

#include <assert.h>
#include <float.h>
#include <gsl/gsl_integration.h>
#include <gsl/gsl_math.h>
#include <gsl/gsl_sf.h>
#include <gsl/gsl_spline.h>
#include <math.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "basics.h"
#include "bias.h"
#include "cosmo3D.h"
#include "redshift_spline.h"
#include "structs.h"

#include "log.c/src/log.h"

// Replacing arrays or filling a shared spline inside a worker team
// would let other threads read a partially rebuilt table.
static void require_serial_redshift_build(const char* name)
{
#ifdef _OPENMP
  if (omp_in_parallel()) {
    log_fatal("Warm %s before entering a parallel region", name);
    exit(1);
  }
#else
  (void) name;
#endif
}

static void refresh_lens_means(void);

static size_t redshift_moment_gl_order(const int level)
{
  static const size_t order[] = {256, 512, 1024, 2048, 4096};
  return level < 5 ? order[level] : 8192;
}

// -----------------------------------------------------------------------------
// -----------------------------------------------------------------------------
// integration boundary routines
// -----------------------------------------------------------------------------
// -----------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Highest true redshift where the shifted source n(z) can be nonzero.
//
// nz_source_photoz evaluates the tabulated n(z) at z - dz_j (dz_j =
// nuisance.photoz[PHOTOZ_SOURCE][PHOTOZ_SHIFT][j], the photo-z shift
// of source bin j). A positive shift can move source galaxies past the
// tabulated upper edge zmax_all.
//
//   zmax = zmax_all + max(0, max_j dz_j)
//
// The lensing efficiencies and the general source bounds use
// a = 1/(1 + zmax). Starting at 1/(1 + zmax_all) silently drops that
// mass: for a source n(z) that reaches z = 3, a shift of +0.034 drops
// 0.17% of bin 0 and lowers g(a) by 3% at z = 0.6 and 16% at z = 2.
//
// With every dz_j <= 0, zmax = zmax_all exactly.
//
// Returns:
//   the upper edge of the shifted source support, in redshift.
// ---------------------------------------------------------------------------
double zmax_source_photoz(void)
{
  // A change in histogram reconstruction can move both source edges.
  if (redshift.shear_nbin > 0 && NULL != redshift.shear_zdist_table) {
    (void) nz_source_photoz(0., 0);
  }
  double max_shift = 0.0;
  for (int j=0; j<redshift.shear_nbin; j++) {
    max_shift =
        fmax(max_shift, nuisance.photoz[PHOTOZ_SOURCE][PHOTOZ_SHIFT][j]);
  }
  return redshift.shear_zdist_zall[RANGE_MAX] + max_shift;
}

// The unshifted bounds below belong to the fine splines in nz_source_photoz.
// That function refreshes them on the same rebuild as the coefficients.
static double source_spline_end;
static double source_tail_end[MAX_SIZE_ARRAYS];

// ---------------------------------------------------------------------------
// Last resolved interval of a normalized source spline on its uniform grid.
//
// A zero at a knot alone does not rule out a lobe between knots. On each
// interval the cubic is a linear interpolation plus terms
// (t^3 - t) c dz^2 / 3 at t and 1 - t, with c = half the second
// derivative and 0 <= t <= 1.
//
// The scan bounds both terms in absolute value and walks down from the
// last interval. It skips only intervals whose bound is below roundoff
// (DBL_EPSILON) of the spline's peak.
//
// Parameters:
//   y  - spline values at the n uniform nodes
//   c  - half the second derivative at the nodes (spline_coeffs_uniform)
//   n  - number of nodes
//   dz - node spacing in redshift
//
// Returns:
//   the index k of the last interval [k-1, k] whose bound is resolved;
//   0 when no interval is.
// ---------------------------------------------------------------------------
static int last_source_interval(
    const double* y, // spline values at the n uniform nodes
    const double* c, // half the spline second derivative [n]
    const int n,     // number of nodes
    const double dz  // node spacing in redshift
  )
{
  double peak = 0.;
  for (int k = 0; k < n; k++) {
    peak = fmax(peak, fabs(y[k]));
  }
  for (int k = n - 1; k > 0; k--) {
    const double bound = fmax(fabs(y[k-1]), fabs(y[k]))
        + dz*dz/3. * (fabs(c[k-1]) + fabs(c[k]));
    if (bound > DBL_EPSILON * peak) {
      return k;
    }
  }
  return 0;
}

// ---------------------------------------------------------------------------
// Upper redshift of the shear-shear Limber quadrature.
//
// A nonzero final sample jumps to zero at the shifted spline endpoint.
// Put that jump at the end of the shear quadrature, where Gauss-Legendre
// nodes cluster. Use the highest-redshift such edge, and keep the full
// range if another bin has a resolved tail beyond it.
//
// Photo-z shifts can change without rebuilding the splines, so they are
// applied on every call. The Akima reconstruction and an empty source
// sample keep the full range, zmax_source_photoz().
//
// Thread safety: the call nz_source_photoz(0., 0) can rebuild the static
// source splines. The first call after a change of the source n(z) or
// its settings must therefore happen outside OpenMP regions.
//
// Returns:
//   the upper edge of the shear-shear quadrature, in redshift.
// ---------------------------------------------------------------------------
double zmax_ss_limber(void)
{
  const double full = zmax_source_photoz();
  if (Ntable.photoz_histogram_akima || 0 == redshift.shear_nbin) {
    return full;
  }
  if (NULL == redshift.shear_zdist_table ||
      redshift.shear_zdist_table_nbin != redshift.shear_nbin) {
    log_fatal("source n(z) table must match %d bins",
              redshift.shear_nbin);
    exit(1);
  }

  const int last = Ntable.shear_nzbins - 1;
  double edge = 0.;
  double support = 0.;
  for (int j = 0; j < redshift.shear_nbin; j++) {
    const double shift = nuisance.photoz[PHOTOZ_SOURCE][PHOTOZ_SHIFT][j];
    if (0. != redshift.shear_zdist_table[j][last]) {
      edge = fmax(edge, source_spline_end + shift);
    }
    support = fmax(support, source_tail_end[j] + shift);
  }
  if (edge <= redshift.shear_zdist_zall[RANGE_MIN] || support > edge) {
    return full;
  }
  return edge;
}

// A nonzero final sample drops to zero at the shifted spline endpoint.
// zmax_ss_limber puts the outermost jump at the integration boundary,
// unless it keeps the full range. Only distinct interior jumps require
// a correction. The Akima reader returns zero outside the outer
// boundaries of the histogram. A single nonzero final sample can still
// leave an interior jump when another bin extends the full integration
// range beyond it. Akima reconstruction has no such jump.
//
// Call after zmax_ss_limber has prepared the spline, outside OpenMP.
// The shifts can change between calls even when the spline is reused.
int shear_cutoffs(
    const double amin, // minimum scale factor
    const double amax, // maximum scale factor
    double* edges      // source redshift cutoffs
  )
{
  if (Ntable.photoz_histogram_akima || redshift.shear_nbin < 2) {
    return 0;
  }
  if (NULL == redshift.shear_zdist_table ||
      redshift.shear_zdist_table_nbin != redshift.shear_nbin) {
    log_fatal("source n(z) table must match %d bins",
              redshift.shear_nbin);
    exit(1);
  }
  int count = 0;
  const int last = Ntable.shear_nzbins - 1;
  for (int bin=0; bin<redshift.shear_nbin; bin++) {
    if (0.0 == redshift.shear_zdist_table[bin][last]) {
      continue;
    }
    const double shift = nuisance.photoz[PHOTOZ_SOURCE][PHOTOZ_SHIFT][bin];
    const double end = source_spline_end + shift;
    if (!(end > 0.0)) {
      continue;
    }
    const double edge = 1.0/(1.0 + end);
    if (edge <= amin || edge >= amax) {
      continue;
    }

    // Adjacent source bins can have identical photo-z shifts.
    int pos = 0;
    while (pos < count && edges[pos] < edge) {
      pos++;
    }
    if (pos < count && edges[pos] == edge) {
      continue;
    }
    for (int j=count; j>pos; j--) {
      edges[j] = edges[j-1];
    }
    edges[pos] = edge;
    count++;
  }
  return count;
}

// ---------------------------------------------------------------------------
// Highest true redshift where the shifted and stretched lens n(z) can be
// nonzero.
//
// nz_lens_photoz evaluates the tabulated n(z) at
// (z - dz_i - zmean_i)/sigma_i + zmean_i (shift dz_i, stretch sigma_i,
// stored in nuisance.photoz[PHOTOZ_LENS][PHOTOZ_SHIFT][i] and
// nuisance.photoz[PHOTOZ_LENS][PHOTOZ_STRETCH][i]). The table's upper
// edge zmax_all maps to
//
//   z_i = zmean_i + sigma_i (zmax_all - zmean_i) + dz_i,
//
// and the support of the whole sample ends at
//
//   zmax = max(zmax_all, max_i z_i).
//
// The lens magnification efficiency g_lens must start at 1/(1 + zmax).
// With dz_i <= 0 and sigma_i <= 1 for every bin, zmax = zmax_all exactly.
//
// Returns:
//   the upper edge of the shifted and stretched lens support, in redshift.
// ---------------------------------------------------------------------------
double zmax_lens_photoz(void)
{
  if (redshift.clustering_nbin > 0) refresh_lens_means();
  const double zmax_all = redshift.clustering_zdist_zall[RANGE_MAX];
  double zmax = zmax_all;
  for (int i=0; i<redshift.clustering_nbin; i++) {
    const double zmean   = redshift.clustering_zdist_z[ZDIST_MEAN][i];
    const double stretch = nuisance.photoz[PHOTOZ_LENS][PHOTOZ_STRETCH][i];
    const double shift   = nuisance.photoz[PHOTOZ_LENS][PHOTOZ_SHIFT][i];
    // Only a positive shift or a stretch > 1 can move the edge above
    // zmax_all. Skipping the other bins is exact, and it keeps the result
    // bitwise equal to zmax_all at the defaults: in floating point
    // zmean + 1.0*(zmax_all - zmean) + 0.0 can land one ulp above zmax_all.
    if (shift > 0.0 || stretch > 1.0) {
      zmax = fmax(zmax, zmean + stretch*(zmax_all - zmean) + shift);
    }
  }
  return zmax;
}

// ---------------------------------------------------------------------------
// Lower scale-factor bound for line-of-sight integrals over source bin ni.
//
//   a_min = 1 / (1 + zmax_source_photoz())
//
// the upper edge of the tabulated source n(z) range moved up by the largest
// positive photo-z shift (zmax_source_photoz). The same bound applies to
// every source bin; ni is only validated.
//
// Parameters:
//   ni - source tomographic bin index (0 .. shear_nbin-1)
//
// Returns:
//   smallest scale factor with source n(z) support.
// ---------------------------------------------------------------------------
double amin_source(int ni) 
{
  if (ni < 0 || ni > redshift.shear_nbin - 1) {
    log_fatal("invalid bin input ni = %d", ni);
    exit(1);
  }
  return 1. / (zmax_source_photoz() + 1.);
}

// ---------------------------------------------------------------------------
// Upper scale-factor bound for line-of-sight integrals over the source
// sample.
//
//   a_max = 1 / (1 + min(max(zmin_all, 0.001), 0.01))
//
// The first redshift in the source table is zmin_all. The floor of
// 0.001 keeps a_max below 1. Foreground matter lenses even a distant
// source, so integrate down to at least z = 0.01 even if the source
// table starts later. The source density itself is zero there.
//
// Parameters:
//   i - source tomographic bin index; unused (the bound is bin-independent).
//
// Returns:
//   largest scale factor for the source projection.
// ---------------------------------------------------------------------------
double amax_source(int i __attribute__((unused))) 
{
  if (redshift.shear_nbin > 0 && NULL != redshift.shear_zdist_table) {
    (void) nz_source_photoz(0., 0);
  }
  return 1. / (1. + fmin(fmax(redshift.shear_zdist_zall[RANGE_MIN], 0.001),
                         0.01));
}

// ---------------------------------------------------------------------------
// Upper scale-factor bound for intrinsic-alignment integrals over source
// bin ni. Identical value to amax_source; this variant validates the bin
// index.
//
// Parameters:
//   ni - source tomographic bin index (0 .. shear_nbin-1)
//
// Returns:
//   1 / (1 + min(max(zmin_all, 0.001), 0.01)), as in amax_source.
// ---------------------------------------------------------------------------
double amax_source_IA(int ni) 
{
  if (ni < 0 || ni > redshift.shear_nbin - 1) {
    log_fatal("invalid bin input ni = %d", ni);
    exit(1);
  }
  return amax_source(ni);
}

// ---------------------------------------------------------------------------
// Lower scale-factor bound for line-of-sight integrals over lens bin ni.
//
// The tabulated per-bin upper edge is stretched about the fiducial mean
// redshift by the photo-z stretch parameter, then padded by twice the
// absolute photo-z shift:
//
//   zmax  = (zdist_zmax[ni] - zmean[ni]) * sigma_ni + zmean[ni]
//   a_min = 1 / (1 + zmax + 2*|dz_ni|)
//
// with stretch sigma_ni =
// nuisance.photoz[PHOTOZ_LENS][PHOTOZ_STRETCH][ni] and shift
// dz_ni = nuisance.photoz[PHOTOZ_LENS][PHOTOZ_SHIFT][ni].
// One |dz_ni| covers either sign of the shift. The second provides
// a margin beyond that edge.
//
// With photoz_histogram_akima = 1 the tabulated edge is the upper edge of
// the bin's last cell, so the bound covers the shifted and stretched
// support of nz_lens_photoz.
//
// With photoz_histogram_akima = 0 it is the z of the last row that holds
// galaxies of the bin, and the curve falls to zero beyond it. A bin with a
// sharp upper edge loses up to about one cell of galaxies when the z column
// holds left bin edges (Z_LOW), half a cell when it holds centers (Z_MID).
//
// Parameters:
//   ni - lens tomographic bin index (0 .. clustering_nbin-1)
//
// Returns:
//   smallest scale factor with lens n(z) support for bin ni.
// ---------------------------------------------------------------------------
double amin_lens(int ni) 
{
  if (ni < 0 || ni > redshift.clustering_nbin - 1) {
    log_fatal("invalid bin input ni = %d", ni);
    exit(1);
  }
  refresh_lens_means();
  const double zmax = 
    (redshift.clustering_zdist_z[RANGE_MAX][ni] 
      - redshift.clustering_zdist_z[ZDIST_MEAN][ni])
      *nuisance.photoz[PHOTOZ_LENS][PHOTOZ_STRETCH][ni]
      + redshift.clustering_zdist_z[ZDIST_MEAN][ni];
  return 1. / (
      1 + zmax + 2.*fabs(nuisance.photoz[PHOTOZ_LENS][PHOTOZ_SHIFT][ni]));
}

// ---------------------------------------------------------------------------
// Upper scale-factor bound for line-of-sight integrals over lens bin ni.
//
// Mirror of amin_lens: the tabulated per-bin lower edge is stretched about
// the fiducial mean redshift and padded by twice the absolute photo-z
// shift,
//
//   zmin  = (zdist_zmin[ni] - zmean[ni]) * sigma_ni + zmean[ni]
//   a_max = 1 / (1 + max(zmin - 2*|dz_ni|, 0.001))
//
// with sigma_ni = nuisance.photoz[PHOTOZ_LENS][PHOTOZ_STRETCH][ni] and dz_ni =
// nuisance.photoz[PHOTOZ_LENS][PHOTOZ_SHIFT][ni]. As in amin_lens,
// one |dz_ni| covers either sign of the shift. The second provides
// a margin beyond that edge.
//
// With photoz_histogram_akima = 0 the tabulated edge is the z of the first
// row that holds galaxies of the bin. A bin with a sharp lower edge loses
// up to about 1/8 of a cell there (Z_LOW) or half a cell (Z_MID).
//
// When magnification bias is active for the bin (gbmag(0, ni) != 0), the
// kernel W_mag has support well in front of the lens galaxies, and the
// bound widens to the source-sample value
// 1 / (1 + min(max(zmin_all, 0.001), 0.01)), as in amax_source.
//
// Parameters:
//   ni - lens tomographic bin index (0 .. clustering_nbin-1)
//
// Returns:
//   largest scale factor the bin's projection kernels support.
// ---------------------------------------------------------------------------
double amax_lens(int ni) 
{
  if (ni < 0 || ni > redshift.clustering_nbin - 1) {
    log_fatal("invalid bin input ni = %d", ni);
    exit(1);
  }

  refresh_lens_means();
  const double zmin = 
    (redshift.clustering_zdist_z[RANGE_MIN][ni] 
      - redshift.clustering_zdist_z[ZDIST_MEAN][ni])
      *nuisance.photoz[PHOTOZ_LENS][PHOTOZ_STRETCH][ni]
      + redshift.clustering_zdist_z[ZDIST_MEAN][ni];

  if (0 != gbmag(0.0, ni)) {
    return amax_source(ni);
  }
  return 1. / (
      1 + fmax(zmin -2.*fabs(nuisance.photoz[PHOTOZ_LENS][PHOTOZ_SHIFT][ni]),
               0.001));
}

// ---------------------------------------------------------------------------
// Linear-regime scale cut for galaxy clustering.
//
// Tests whether multipole l in lens bin ni maps to a wavenumber inside the
// range where the bias model is trusted:
//
//   k = (l + 0.5) / chiref[ni]  <  kmax = 2*pi / Rmin_bias * coverH0
//
// with like.Rmin_bias in Mpc/h and cosmology.coverH0 converting kmax to
// 1/(c/H0) units, matching chiref. chiref[ni] is the comoving distance to
// the midpoint of the bin's tabulated n(z) range,
// z = (zdist_zmin[ni] + zdist_zmax[ni]) / 2.
//
// Two different criteria are called scale cuts in this code base:
//   - this transverse test of one Limber wavenumber per (l, bin) against
//     a fixed comoving scale;
//   - the selection machinery of cosmo2D_scuts.c (the response-function
//     cuts and the UV-fraction split of P(k) at kmax/D(z), with D the
//     linear growth factor).
// They are independent; neither implies the other.
//
// Cache invalidation:
// Keep the reference distance fixed as cosmology varies. A new setup
// or a change in sampling or lens sample needs a new reference.
// Warm up outside OpenMP.
//
// Parameters:
//   l  - multipole
//   ni - lens tomographic bin index (0 .. clustering_nbin-1)
//
// Returns:
//   1 when (l, ni) passes the cut, 0 otherwise.
// ---------------------------------------------------------------------------
int test_kmax(
    double l, // angular multipole
    int ni    // lens bin index
  )
{
  static double chiref[MAX_SIZE_ARRAYS];
  static uint64_t cache[2];
  static int bins;
  if (ni < 0 || ni >= redshift.clustering_nbin ||
      redshift.clustering_nbin > MAX_SIZE_ARRAYS) {
    log_fatal("invalid bin input ni = %d", ni);
    exit(1);
  }
  if (bins != redshift.clustering_nbin ||
      fdiff2(cache[0], Ntable.random) ||
      fdiff2(cache[1], redshift.random_clustering)) {
    require_serial_redshift_build("test_kmax");
    // The reference is fixed during ordinary cosmology draws. Rebuild
    // the support before sampling a new redshift or distance grid.
    refresh_lens_means();
    for (int i=0; i<redshift.clustering_nbin; i++) {
      chiref[i] =
          chi(1.0/(1. + 0.5 * (
              redshift.clustering_zdist_z[RANGE_MIN][i] +
              redshift.clustering_zdist_z[RANGE_MAX][i])));
    }
    cache[0] = Ntable.random;
    cache[1] = redshift.random_clustering;
    bins = redshift.clustering_nbin;
  }
  if (!(chiref[ni] > 0.0)) {
    log_fatal("invalid reference distance in lens bin %d", ni);
    exit(1);
  }

  const double R_min = like.Rmin_bias; // set minimum scale to which
                                       // we trust our bias model, in Mpc/h
  const double kmax = 2.0*M_PI / R_min * cosmology.coverH0;
  
  int res = 0;
  if ((l + 0.5) / chiref[ni] < kmax) {
    res = 1;
  }
  return res;
}

// ---------------------------------------------------------------------------
// GGL pair admission test: is (lens bin ni, source bin nj) a usable
// galaxy-galaxy lensing pair?
//
// With no exclusion list (tomo.ggl_exclude == NULL) every pair is
// admitted. Otherwise a static lookup table N[lens][source] is built from
// the flat exclusion list: pair k is (ggl_exclude[2k], ggl_exclude[2k+1]),
// k < tomo.N_ggl_exclude. Excluded pairs store 0, all others 1.
//
// Cache invalidation:
// the table is stamped with the tomo.random_ggl key
// it was built with and rebuilds when the stamp differs or while the
// static-initializer sentinel is present (N[0][0] = -42 < -1; built
// entries are 0 or 1).
//
// init_ntomo_powerspectra draws a fresh random_ggl key and evaluates
// every pair single-threaded, so parallel callers only read; the first
// call after a key change must happen outside OpenMP regions.
//
// Parameters:
//   ni - lens (clustering) tomographic bin index
//   nj - source (shear) tomographic bin index
//
// Returns:
//   1 when the pair enters the GGL data vector, 0 when excluded.
// ---------------------------------------------------------------------------
int test_zoverlap(
    int ni, // lens bin
    int nj  // source bin
  )
{
  if (ni < 0 || ni > redshift.clustering_nbin - 1 || 
      nj < 0 || nj > redshift.shear_nbin - 1) {
    log_fatal("invalid bin input (ni, nj) = (%d, %d)", ni, nj);
    exit(1);
  }

  // With an exclusion list, read the static map N[lens][source]; without
  // one, every pair is admitted.
  if (NULL != tomo.ggl_exclude) {
    static int N[MAX_SIZE_ARRAYS][MAX_SIZE_ARRAYS] = {{-42}};
    static uint64_t cache = 0; // tomo.random_ggl the map was built with
    if (N[0][0] < -1 || fdiff2(cache, tomo.random_ggl)) {
      // rebuild: admit every pair, then clear the listed ones
      cache = tomo.random_ggl;
      for (int i=0; i<redshift.clustering_nbin; i++) {
        for (int j=0; j<redshift.shear_nbin; j++) {
          N[i][j] = 1;
          for (int k=0; k<tomo.N_ggl_exclude; k++) {
            const int p = k*2+0;
            const int q = k*2+1;
            if ((i == tomo.ggl_exclude[p]) && 
                (j == tomo.ggl_exclude[q])) {
              N[i][j] = 0;
              break;
            }
          }
        }
      } 
    }

    return  N[ni][nj];
  }
  else {
    return 1;
  }
}

// ---------------------------------------------------------------------------
// Pair bookkeeping. Every 2-point data vector runs over a flat pair
// index n; the maps below convert between n and the tomographic bin
// pair (i, j). All enumerations are row-major (i outer, j inner):
//
//   GGL, admitted (lens i, source j) pairs only:
//     (i, j) -> test_zoverlap admits? -> counted in order -> n
//     n -> (ZL(n), ZS(n))          (i, j) -> N_ggl(i, j) (-1 = excluded)
//
//   shear-shear / clustering, unordered pairs with z1 <= z2:
//     n -> (Z1(n), Z2(n))          (i, j) -> N_shear(i, j)
//     n -> (ZCL1(n), ZCL2(n))      (i, j) -> N_CL(i, j)
//
// The clustering maps cover all nbin (nbin + 1)/2 pairs of the lens bins,
// but the data vector holds only the autos: init_ntomo_powerspectra sets
// tomo.clustering_Npowerspectra = clustering_nbin, and gg row n is the
// pair (n, n).
//
// ZCL1/ZCL2 check n against that count, so they accept only n <
// clustering_nbin, which maps to (0, n), not to (n, n). Outside this file
// only the warm-up in init_ntomo_powerspectra calls them.
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Lens bin of the ni-th galaxy-galaxy lensing power spectrum.
//
// Admitted (lens, source) pairs are flattened in row-major order (lens
// outer, source inner, test_zoverlap deciding admission); returns the
// lens bin of pair ni.
//
// Cache invalidation:
// static map with sentinel N[0] = -42; rebuilds while
// N[0] < -1 (never built; built entries are bin indices >= 0) or when the
// stored tomo.random_ggl stamp changes.
//
// Warmed single-threaded by init_ntomo_powerspectra; the first call
// after a key change must happen outside OpenMP regions.
//
// Parameters:
//   ni - GGL power spectrum index (0 .. ggl_Npowerspectra-1)
//
// Returns:
//   lens (clustering) tomographic bin of that pair.
// ---------------------------------------------------------------------------
int ZL(int ni) 
{
  static int N[MAX_SIZE_ARRAYS*MAX_SIZE_ARRAYS] = {-42};
  static uint64_t cache = 0; // tomo.random_ggl the map was built with
  if (N[0] < -1 || fdiff2(cache, tomo.random_ggl)) {
    cache = tomo.random_ggl;
    int n = 0;
    for (int i=0; i<redshift.clustering_nbin; i++) {
      for (int j=0; j<redshift.shear_nbin; j++) {
        if (test_zoverlap(i, j)) {
          N[n] = i;
          n++;
        }
      }
    }
  }
  
  if (ni < 0 || ni > tomo.ggl_Npowerspectra - 1)
  {
    log_fatal("invalid bin input ni = %d (max %d)", ni, tomo.ggl_Npowerspectra);
    exit(1);
  }
  return N[ni];
}

// ---------------------------------------------------------------------------
// Source bin of the nj-th galaxy-galaxy lensing power spectrum.
//
// Same admitted-pair flattening as ZL (lens outer, source inner); returns
// the source bin of pair nj.
//
// Cache invalidation:
// static map with sentinel N[0] = -42; rebuilds while
// N[0] < -1 (never built; built entries are bin indices >= 0) or when the
// stored tomo.random_ggl stamp changes.
//
// Warmed single-threaded by init_ntomo_powerspectra; the first call
// after a key change must happen outside OpenMP regions.
//
// Parameters:
//   nj - GGL power spectrum index (0 .. ggl_Npowerspectra-1)
//
// Returns:
//   source (shear) tomographic bin of that pair.
// ---------------------------------------------------------------------------
int ZS(int nj) 
{
  static int N[MAX_SIZE_ARRAYS*MAX_SIZE_ARRAYS] = {-42};
  static uint64_t cache = 0; // tomo.random_ggl the map was built with
  if (N[0] < -1 || fdiff2(cache, tomo.random_ggl)) {
    cache = tomo.random_ggl;
    int n = 0;
    for (int i = 0; i < redshift.clustering_nbin; i++) {
      for (int j = 0; j < redshift.shear_nbin; j++) {
        if (test_zoverlap(i, j)) {
          N[n] = j;
          n++;
        }
      }
    }
  }

  if (nj < 0 || nj > tomo.ggl_Npowerspectra - 1)
  {
    log_fatal("invalid bin input nj = %d (max %d)", nj, tomo.ggl_Npowerspectra);
    exit(1);
  }
  return N[nj];
}

// ---------------------------------------------------------------------------
// GGL power spectrum index of lens bin ni and source bin nj.
//
// Inverse of (ZL, ZS): admitted pairs are numbered in row-major order
// (lens outer, source inner) and excluded pairs store -1.
//
// Cache invalidation:
// static map stamped with tomo.random_ggl. The rebuild guard is
// N[0][0] < -1, so the static-initializer sentinel (-42) triggers the
// first build and a changed stamp triggers later ones.
//
// An excluded pair (0, 0) stores -1, which does not satisfy the guard, so
// it does not force a rebuild.
//
// Warmed single-threaded by init_ntomo_powerspectra; the first call
// after a key change must happen outside OpenMP regions.
//
// Parameters:
//   ni - lens (clustering) tomographic bin index
//   nj - source (shear) tomographic bin index
//
// Returns:
//   pair index (0 .. ggl_Npowerspectra-1), or -1 when the pair is
//   excluded.
// ---------------------------------------------------------------------------
int N_ggl(
    int ni, // lens bin
    int nj  // source bin
  )
{
  static int N[MAX_SIZE_ARRAYS][MAX_SIZE_ARRAYS] = {{-42}};
  static uint64_t cache = 0; // tomo.random_ggl the map was built with
  if (N[0][0] < -1 || fdiff2(cache, tomo.random_ggl)) {
    // rebuild: number the admitted pairs row by row; excluded pairs get -1
    cache = tomo.random_ggl;
    int n = 0;
    for (int i=0; i<redshift.clustering_nbin; i++) {
      for (int j=0; j<redshift.shear_nbin; j++) {
        if (test_zoverlap(i, j)) {
          N[i][j] = n;
          n++;
        } 
        else {
          N[i][j] = -1;
        }
      }
    }
  }

  if (ni < 0 || ni > redshift.clustering_nbin - 1 || 
      nj < 0 || nj > redshift.shear_nbin - 1)
  {
    log_fatal("invalid bin input (ni, nj) = (%d, %d)", ni, nj);
    exit(1);
  }
  return N[ni][nj];
}

// ---------------------------------------------------------------------------
// First source bin of the ni-th shear-shear power spectrum.
//
// Shear pairs (z1, z2) with z1 <= z2 are numbered in row-major order:
// (0,0), (0,1), ..., (0,nbin-1), (1,1), ...; returns z1 of pair ni.
//
// Cache invalidation:
// built on the first call (sentinel N[0] = -42) and rebuilt when
// redshift.shear_nbin changes, the only input of the layout.
// init_ntomo_powerspectra warms it: no rebuild inside an OpenMP region.
//
// Parameters:
//   ni - shear power spectrum index (0 .. shear_Npowerspectra-1)
//
// Returns:
//   first source bin z1 of that pair.
// ---------------------------------------------------------------------------
int Z1(int ni)
{
  static int N[MAX_SIZE_ARRAYS*MAX_SIZE_ARRAYS] = {-42};
  static int nbin = -1; // the source bin count of the map
  if (N[0] < -1 ||
      nbin != redshift.shear_nbin)
  {
    nbin = redshift.shear_nbin;
    int n = 0;
    for (int i=0; i < redshift.shear_nbin; i++) 
    {
      for (int j=i; j < redshift.shear_nbin; j++) 
      {
        N[n] = i;
        n++;
      }
    }
  }
  
  if (ni < 0 || ni > tomo.shear_Npowerspectra - 1)
  {
    log_fatal("invalid bin input ni = %d (max = %d)", 
      ni, tomo.shear_Npowerspectra);
    exit(1);
  }
  return N[ni];
}

// ---------------------------------------------------------------------------
// Second source bin of the nj-th shear-shear power spectrum.
//
// Same z1 <= z2 row-major pair layout as Z1; returns z2 of pair nj.
//
// Cache invalidation:
// built on the first call (sentinel N[0] = -42) and rebuilt when
// redshift.shear_nbin changes, the only input of the layout.
// init_ntomo_powerspectra warms it: no rebuild inside an OpenMP region.
//
// Parameters:
//   nj - shear power spectrum index (0 .. shear_Npowerspectra-1)
//
// Returns:
//   second source bin z2 of that pair.
// ---------------------------------------------------------------------------
int Z2(int nj)
{
  static int N[MAX_SIZE_ARRAYS*MAX_SIZE_ARRAYS] = {-42};
  static int nbin = -1; // the source bin count of the map
  if (N[0] < -1 ||
      nbin != redshift.shear_nbin)
  {
    nbin = redshift.shear_nbin;
    int n = 0;
    for (int i=0; i<redshift.shear_nbin; i++) 
    {
      for (int j=i; j<redshift.shear_nbin; j++) 
      {
        N[n] = j;
        n++;
      }
    }
  }
  
  if (nj < 0 || nj > tomo.shear_Npowerspectra - 1)
  {
    log_fatal("invalid bin input nj = %d (max = %d)", 
      nj, tomo.shear_Npowerspectra);
    exit(1);
  }
  return N[nj];
}

// ---------------------------------------------------------------------------
// Shear-shear power spectrum index of source bin pair (ni, nj).
//
// Inverse of (Z1, Z2) with symmetric storage, N[i][j] = N[j][i], so the
// bin order does not matter. Indices follow the Z1/Z2 row-major layout
// over pairs with z1 <= z2.
//
// Cache invalidation:
// built on the first call (sentinel N[0][0] = -42) and rebuilt when
// redshift.shear_nbin changes, the only input of the layout.
// init_ntomo_powerspectra warms it: no rebuild inside an OpenMP region.
//
// Parameters:
//   ni, nj - source tomographic bin indices (0 .. shear_nbin-1)
//
// Returns:
//   shear power spectrum index (0 .. shear_Npowerspectra-1).
// ---------------------------------------------------------------------------
int N_shear(
    int ni, // first source bin
    int nj  // second source bin
  )
{
  static int N[MAX_SIZE_ARRAYS][MAX_SIZE_ARRAYS] = {{-42}};
  static int nbin = -1; // the source bin count of the map
  if (N[0][0] < -1 ||
      nbin != redshift.shear_nbin)
  {
    nbin = redshift.shear_nbin;
    int n = 0;
    for (int i=0; i<redshift.shear_nbin; i++) 
    {
      for (int j=i; j<redshift.shear_nbin; j++) 
      {
        N[i][j] = n;
        N[j][i] = n;
        n++;
      }
    }
  }

  const int ntomo = redshift.shear_nbin;
  if (ni < 0 || ni > ntomo - 1 || nj < 0 || nj > ntomo - 1)
  {
    log_fatal(
        "invalid bin input (ni, nj) = (%d, %d) (max = %d)", ni, nj, ntomo);
    exit(1);
  }
  return N[ni][nj];
}

// ---------------------------------------------------------------------------
// First lens bin of the ni-th clustering bin pair.
//
// Clustering pairs (zcl1, zcl2) with zcl1 <= zcl2 are numbered in
// row-major order, as in Z1; returns zcl1 of pair ni.
//
// The bound check uses tomo.clustering_Npowerspectra = clustering_nbin,
// the count of the auto spectra, while the map covers every pair: the
// accepted ni address the pairs (0, ni) (see the pair bookkeeping note).
//
// Cache invalidation:
// built on the first call (sentinel N[0] = -42) and rebuilt when
// redshift.clustering_nbin changes, the only input of the layout.
// init_ntomo_powerspectra warms it: no rebuild inside an OpenMP region.
//
// Parameters:
//   ni - clustering power spectrum index (0 .. clustering_Npowerspectra-1)
//
// Returns:
//   first lens bin zcl1 of that pair.
// ---------------------------------------------------------------------------
int ZCL1(int ni)
{
  static int N[MAX_SIZE_ARRAYS*MAX_SIZE_ARRAYS] = {-42};
  static int nbin = -1; // the lens bin count of the map
  if (N[0] < -1 ||
      nbin != redshift.clustering_nbin)
  {
    nbin = redshift.clustering_nbin;
    int n = 0;
    for (int i=0; i<redshift.clustering_nbin; i++) 
    {
      for (int j=i; j<redshift.clustering_nbin; j++) 
      {
        N[n] = i;
        n++;
      }
    }
  }

  if (ni < 0 || ni > tomo.clustering_Npowerspectra - 1)
  {
    log_fatal("invalid bin input ni = %d (max %d)", ni, 
      tomo.clustering_Npowerspectra);
    exit(1);
  }
  return N[ni];
}

// ---------------------------------------------------------------------------
// Second lens bin of the nj-th clustering bin pair.
//
// Same zcl1 <= zcl2 row-major pair layout as ZCL1; returns zcl2 of pair
// nj. The bound check uses tomo.clustering_Npowerspectra, as in ZCL1.
//
// Cache invalidation:
// built on the first call (sentinel N[0] = -42) and rebuilt when
// redshift.clustering_nbin changes, the only input of the layout.
// init_ntomo_powerspectra warms it: no rebuild inside an OpenMP region.
//
// Parameters:
//   nj - clustering power spectrum index (0 .. clustering_Npowerspectra-1)
//
// Returns:
//   second lens bin zcl2 of that pair.
// ---------------------------------------------------------------------------
int ZCL2(int nj)
{
  static int N[MAX_SIZE_ARRAYS*MAX_SIZE_ARRAYS] = {-42};
  static int nbin = -1; // the lens bin count of the map
  if (N[0] < -1 ||
      nbin != redshift.clustering_nbin)
  {
    nbin = redshift.clustering_nbin;
    int n = 0;
    for (int i=0; i<redshift.clustering_nbin; i++) 
    {
      for (int j=i; j<redshift.clustering_nbin; j++) 
      {
        N[n] = j;
        n++;
      }
    }
  }

  if (nj < 0 || nj > tomo.clustering_Npowerspectra - 1)
  {
    log_fatal("invalid bin input nj = %d (max %d)", nj, 
      tomo.clustering_Npowerspectra);
    exit(1);
  }
  return N[nj];
}

// ---------------------------------------------------------------------------
// Clustering pair index of lens bin pair (ni, nj).
//
// Inverse of (ZCL1, ZCL2) with symmetric storage, N[i][j] = N[j][i], over
// the zcl1 <= zcl2 row-major pair layout.
//
// Cache invalidation:
// built on the first call (sentinel N[0][0] = -42) and rebuilt when
// redshift.clustering_nbin changes, the only input of the layout.
// init_ntomo_powerspectra warms it: no rebuild inside an OpenMP region.
//
// Parameters:
//   ni, nj - lens tomographic bin indices (0 .. clustering_nbin-1)
//
// Returns:
//   pair index in the zcl1 <= zcl2 enumeration.
// ---------------------------------------------------------------------------
int N_CL(
    int ni, // first lens bin
    int nj  // second lens bin
  )
{
  static int N[MAX_SIZE_ARRAYS][MAX_SIZE_ARRAYS] = {{-42}};
  static int nbin = -1; // the lens bin count of the map
  if (N[0][0] < -1 ||
      nbin != redshift.clustering_nbin)
  {
    nbin = redshift.clustering_nbin;
    int n = 0;
    for (int i=0; i<redshift.clustering_nbin; i++) 
    {
      for (int j=i; j<redshift.clustering_nbin; j++) 
      {
        N[i][j] = n;
        N[j][i] = n;
        n++;
      }
    }
  }

  const int ntomo = redshift.clustering_nbin;
  if (ni < 0 || ni > ntomo - 1 ||  nj < 0 || nj > ntomo - 1)
  {
    log_fatal(
        "invalid bin input (ni, nj) = (%d, %d) (max = %d)", ni, nj, ntomo);
    exit(1);
  }
  return N[ni][nj];
}

// -----------------------------------------------------------------------------
// -----------------------------------------------------------------------------
// Shear routines for redshift distributions
// -----------------------------------------------------------------------------
// -----------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Raw (unnormalized) histogram lookup for the source galaxy redshift
// distribution in tomography bin ni.
//
// Locates the histogram cell containing z by direct index on the uniform
// grid stored in redshift.shear_zdist_table (row ntomo holds the z nodes)
// and returns its stored density:
//
//   nj = floor((z - z_v[0]) / dz),  dz = (z_v[nzbins-1] - z_v[0])
//                                        / (nzbins - 1)
//
// Validation: a table installed, with the declared bin count
// (shear_zdist_table_nbin == shear_nbin), else log_fatal + exit(1).
//
// Returns:
//   tabulated n(z) value; 0 outside [zmin_all, zmax_all).
// ---------------------------------------------------------------------------
double zdistr_histo_n(
    double z,     // redshift
    const int ni  // source tomographic bin index (0 .. shear_nbin-1)
  )
{
  if (NULL == redshift.shear_zdist_table) {
    log_fatal("redshift n(z) not loaded");
    exit(1);
  } 
  // The table holds shear_zdist_table_nbin density rows plus the z row
  // after them. The lookup below finds the z row at index shear_nbin, so
  // the two counts must agree: if set_source_sample_size declared another
  // count after the install, that index would point at a density row
  // (smaller count) or past the allocation (larger count).
  if (redshift.shear_zdist_table_nbin != redshift.shear_nbin) {
    log_fatal("source n(z) table was installed for %d bins but %d are "
              "declared", redshift.shear_zdist_table_nbin, redshift.shear_nbin);
    exit(1);
  }
  double res = 0.0;
  if ((z >= redshift.shear_zdist_zall[RANGE_MIN]) &&
      (z<redshift.shear_zdist_zall[RANGE_MAX]))
  {
    const int ntomo = redshift.shear_nbin;
    const int nzbins = Ntable.shear_nzbins;
    double** tab = redshift.shear_zdist_table;
    double* z_v  = redshift.shear_zdist_table[ntomo];

    const double dz_histo = (z_v[nzbins - 1] - z_v[0]) / ((double) nzbins - 1.);
    const double zhisto_min = z_v[0];
    const int nj = (int) floor((z - zhisto_min) / dz_histo);
    if (ni < 0 || ni > ntomo-1 || nj < 0 || nj > nzbins-1) {
      log_fatal("invalid bin input (zbin = ni, bin = nj) = (%d, %d)", ni, nj);
      exit(1);
    } 
    res = tab[ni][nj];
  }
  return res;
}

// ---------------------------------------------------------------------------
// Store the midpoint support from the input histogram. The Akima
// reconstruction uses cell edges, so changing back to midpoint must
// recover the file bounds even when the same array stays installed.
//
// The common upper bound extends one spacing past the last sample.
// Per-bin support includes the first and last samples above the same
// relative threshold used by the survey loaders.
// ---------------------------------------------------------------------------
void set_midpoint_bounds(const int sample)
{
  const int source = sample == PHOTOZ_SOURCE;
  const int ntomo = source ? redshift.shear_nbin : redshift.clustering_nbin;
  const int nz = source ? Ntable.shear_nzbins : Ntable.clustering_nzbins;
  double** tab = source ? redshift.shear_zdist_table
                        : redshift.clustering_zdist_table;
  double* bounds = source ? redshift.shear_zdist_zall
                          : redshift.clustering_zdist_zall;
  double (*ranges)[MAX_SIZE_ARRAYS] = source ? redshift.shear_zdist_z
                                            : redshift.clustering_zdist_z;
  if (NULL == tab || nz < 2 || ntomo <= 0 || ntomo > MAX_SIZE_ARRAYS ||
      ntomo != (source ? redshift.shear_zdist_table_nbin
                       : redshift.clustering_zdist_table_nbin)) {
    log_fatal("Invalid redshift table dimensions");
    exit(1);
  }
  const double* z = tab[ntomo];
  bounds[RANGE_MIN] = fmax(z[0], 1.e-5);
  bounds[RANGE_MAX] = z[nz-1] + (z[nz-1] - z[0]) / (nz - 1.);
  for (int bin=0; bin<ntomo; bin++) {
    double peak = tab[bin][0];
    for (int i=1; i<nz; i++) peak = fmax(peak, tab[bin][i]);
    int first = -1, last = -1;
    for (int i=0; i<nz; i++) {
      if (tab[bin][i] > 0.999e-8 * peak) {
        if (first < 0) first = i;
        last = i;
      }
    }
    if (first < 0) {
      log_fatal("n(z) of bin %d has no positive entry", bin);
      exit(1);
    }
    ranges[RANGE_MIN][bin] = source ? fmax(z[first], 1.001e-5) : z[first];
    ranges[RANGE_MAX][bin] = z[last];
  }
}

// ---------------------------------------------------------------------------
// Optional histogram/Akima density for a source (sample=0) or lens (sample=1).
//
// INPUT HISTOGRAM:
//   Each input value is a density: multiplying it by the bin width gives
//   the probability in that bin before normalization. The z column means:
//     - Z_LOW (0): left bin edges. The last bin repeats the previous width.
//     - Z_MID (1): bin centres. Edges lie halfway between adjacent centres;
//       the outer edges extend by half the nearest centre spacing.
//
// 1. FIXED HISTOGRAM PREPARATION:
//   Replace the input by preparation_factor * nzbins equal-width cells.
//   The user chooses three, five or seven, independently of accuracy.
//
//   For uniform input, each bin becomes that many equal-density cells;
//   all three odd factors retain an output centre at the original bin centre.
//
//   For irregular input, a prepared cell may overlap several input bins:
//   add their overlap probabilities and divide by the prepared cell width.
//   Normalize these densities by the input histogram's total probability.
//
//   Increasing the first factor narrows transitions between bins and
//   changes the reconstructed n(z). It does not refine the same smooth model.
//   For irregular input, uniform remapping need not retain every old centre.
//
// 2. SMOOTH CURVE AND FAST LOOKUP:
//   Fit Akima through the prepared cell centres, joining their densities
//   with cubic polynomials. Extra endpoint samples let the curve reach
//   both histogram edges; their placement is explained beside the fit.
//
//   Split each polynomial into smaller intervals for the final table.
//   This stores the same curve: there is no second spline fit. The number
//   of subdivisions is ceil(max(4, nz_fine_sampling_factor) / prep_factor).
//
//   At the default lookup density, 3x preparation gets 2x subdivision;
//   5x and 7x need none. Every curve stays fixed under refinement.
//   Uniform spacing locates the required interval without a binary search.
//
// PROBABILITY:
//   For uniform input, repeated densities per bin and the endpoint
//   padding preserve total probability to rounding. Smoothing transfers
//   probability between neighbouring bins, so individual bin areas change.
//
//   For irregular input, the overlap step preserves the total, but the
//   Akima fit need not. General Akima curves can also dip below zero.
//   This reader applies no extra normalization, clipping or area correction.
//
// CACHE INVALIDATION:
//   Rebuild when the histogram, edge convention, preparation factor or final
//   grid factor changes. Both grid sizes are checked before reusing storage.
//   Reuse allocated storage whenever its dimensions still match.
//
//   photoz_interpolation_type has no effect: this reader always uses Akima.
//   Cosmology does not enter this reconstruction. Photo-z shifts and lens
//   stretch change the query coordinates, without rebuilding the table.
//
// PHOTO-Z MODEL:
//   Evaluate the stored curve at z - delta_z. A positive shift moves the
//   distribution to higher redshift. Lens queries also apply the usual
//   stretch and its density Jacobian.
// ---------------------------------------------------------------------------
static double nz_histogram_akima(
    double zz,        // query redshift, before photo-z shifts/stretch
    const int nj,     // tomographic bin
    const int sample, // 0: source, 1: lens
    const int fiducial // 1 ignores the photo-z shift and stretch
  )
{
  // Source and lens samples are rebuilt independently. Each record owns
  // its arrays and GSL workspaces; only serial cache preparation writes it.
  struct nz_akima_cache {
    uint64_t cache[5];    // sample, convention, lookup, preparation, Ntable
    double** table;      // ntomo density rows + z row, each of length nfine
    double* edges;       // nzbins + 1 original histogram edges
    double*** coeff;     // [tomographic bin][polynomial power - 1][interval]
    double** prepared;   // ntomo density rows + edges, nprep + 2 slots each
    double* knots;       // nprep + 2 sample positions in preparation units
    gsl_spline** splines; // one reusable GSL workspace per tomographic bin
    int ntomo_cache;     // allocated tomographic bin count
    int nzbins_cache;    // allocated input cell count
    int nprep_cache;     // allocated preparation cell count (3x, 5x or 7x)
    int nfine_cache;     // allocated final lookup node count
    double inv_dz;       // inverse final-grid spacing in redshift
  };

  static struct nz_akima_cache storage[2];
  struct nz_akima_cache* t = &storage[sample];

  // Both samples use the same preparation, but own different input
  // histograms and projection bounds. Select those arrays before rebuilding.
  const int ntomo = (0 == sample) ? redshift.shear_nbin
                                : redshift.clustering_nbin;
  const int nzbins = (0 == sample) ? Ntable.shear_nzbins
                                 : Ntable.clustering_nzbins;

  double** input = (0 == sample) ? redshift.shear_zdist_table
                               : redshift.clustering_zdist_table;
  double* bounds = (0 == sample) ? redshift.shear_zdist_zall
                               : redshift.clustering_zdist_zall;
  double (*ranges)[MAX_SIZE_ARRAYS] = (0 == sample) ? redshift.shear_zdist_z
                                                : redshift.clustering_zdist_z;

  const uint64_t stamp = (0 == sample) ? redshift.random_shear
                                     : redshift.random_clustering;
  const int factor = (Ntable.nz_fine_sampling_factor < 4)
      ? 4 : Ntable.nz_fine_sampling_factor;

  // The user selects the model. Numerical accuracy can only subdivide its
  // polynomials below; it must not narrow the fitted edge transitions.
  const int table_bins = (PHOTOZ_SOURCE == sample)
      ? redshift.shear_zdist_table_nbin : redshift.clustering_zdist_table_nbin;
  const double prep_factor = Ntable.photoz_histogram_akima_factor;
  if (ntomo != table_bins || ntomo <= 0 || ntomo > MAX_SIZE_ARRAYS ||
      nj < 0 || nj >= ntomo || nzbins < 2 || !input || prep_factor <= 0 ||
      prep_factor*nzbins > INT_MAX - 2) {
    log_fatal("Histogram dimensions do not match the selected sample");
    exit(1);
  }
  const int nprep = (int) ceil(prep_factor * nzbins);

  // Akima uses one cubic between each pair of prepared sample positions.
  // Keep every such position in the final grid, so each lookup interval
  // uses just one cubic. Including two endpoint samples gives nprep + 1
  // intervals; subdividing them needs (nprep + 1) * refine + 1 grid points.
  const int refine = (int) ceil(factor / prep_factor);
  if (refine <= 0 || nprep+1 > (INT_MAX-1)/refine) {
    log_fatal("Histogram refinement exceeds the grid size limit");
    exit(1);
  }
  const int nfine = (nprep + 1) * refine + 1;

  // --- 1. REBUILD ONLY WHEN THE RECONSTRUCTION CHANGES ---
  if (NULL == t->table ||
      fdiff2(t->cache[0], stamp) ||
      fdiff2(t->cache[4], Ntable.random) ||
      t->nzbins_cache != nzbins || t->ntomo_cache != ntomo ||
      t->cache[1] != (uint64_t) (1 + Ntable.photoz_zmid_convention) ||
      t->cache[2] != (uint64_t) factor ||
      t->cache[3] != (uint64_t) prep_factor) {
    require_serial_redshift_build("Akima n(z)");
    if (nzbins < 2 || NULL == input) {
      log_fatal("n(z) needs at least two histogram cells");
      exit(1);
    }

    // Preparation storage depends on the number of tomographic bins
    // and prepared redshift cells. Replace it only if those sizes change;
    // changed density values with the same sizes reuse the existing
    // storage. Refining the final lookup grid does not enlarge this first
    // stage.
    if (NULL == t->prepared ||
        t->ntomo_cache != ntomo ||
        t->nprep_cache != nprep) {
      // These arrays have the previous dimensions. Release them before
      // allocating the preparation rows and sample positions below.
      if (NULL != t->prepared) {
        free(t->prepared);
      }

      if (NULL != t->knots) {
        free(t->knots);
      }

      // Each pointer owns a GSL spline with its own internal storage.
      // Free those objects using the previous bin count, then free the
      // pointer array itself. Freeing only that array would leak the GSL
      // storage.
      if (NULL != t->splines) {
        for (int i = 0; i < t->ntomo_cache; i++) {
          gsl_spline_free(t->splines[i]);
        }

        free(t->splines);
      }

      // Each distribution needs its own preparation row and GSL
      // workspace. The two extra slots hold the endpoint copies;
      // the extra row holds preparation-cell edges shared by all bins.
      t->prepared = (double**) malloc2d(ntomo + 1, nprep + 2);
      t->knots = malloc1d(nprep + 2);
      t->splines = malloc(ntomo * sizeof(gsl_spline*));

      if (NULL == t->splines) {
        log_fatal("Akima workspace allocation failed");
        exit(1);
      }

      // Equal spacing lets GSL fit in cell units, 0, 1, 2, ... .
      // The query below converts physical redshift back to grid units.
      for (int k = 0; k < nprep + 2; k++) {
        t->knots[k] = k;
      }

      // Give each bin a separate Akima workspace: the fits below
      // run in parallel and must not share GSL's mutable working arrays.
      // Allocate them here, before entering the parallel region.
      for (int i = 0; i < ntomo; i++) {
        t->splines[i] = gsl_spline_alloc(gsl_interp_akima, nprep + 2);

        if (NULL == t->splines[i]) {
          log_fatal("Akima allocation failed");
          exit(1);
        }
      }

      // Increasing the factor requires larger GSL workspaces even when the
      // original input dimensions are unchanged. Record the allocated size.
      t->nprep_cache = nprep;
    }

    // The final lookup may be refined without changing the Akima
    // preparation. Resize its values and coefficients separately, keeping
    // the same fitted curve on a denser grid.
    if (NULL == t->table ||
        t->ntomo_cache != ntomo ||
        t->nfine_cache != nfine) {
      if (NULL != t->table) {
        free(t->table);
      }

      if (NULL != t->coeff) {
        free(t->coeff);
      }

      // Store each density row and its linear/quadratic/cubic
      // coefficients. The final table row holds the shared redshift grid.
      t->table = (double**) malloc2d(ntomo + 1, nfine);
      t->coeff = (double***) malloc3d(ntomo, 3, nfine);

      t->ntomo_cache = ntomo;
      t->nfine_cache = nfine;
    }

    // Original edges are needed for the overlap calculation and the
    // runtime range check. Their array size depends only on the input
    // histogram, not on either uniform grid.
    if (NULL == t->edges ||
        t->nzbins_cache != nzbins) {
      if (NULL != t->edges) {
        free(t->edges);
      }

      t->edges = malloc1d(nzbins + 1);
      t->nzbins_cache = nzbins;
    }

    // --- 2. TURN THE INPUT HISTOGRAM INTO UNIFORM CELL AVERAGES ---
    // A uniform grid makes later queries arithmetic, even when the input
    // bin widths differ. This is a change of representation, not a spline.
    //
    // Density rows come first in the input table; its final row is
    // the z column. Convert that column to bin edges using the selected
    // left-edge or centre convention before calculating overlap areas.
    const double* const* histogram = (const double* const*) input;
    const double* z = histogram[ntomo];

    for (int k = 0; k <= nzbins; k++) {
      t->edges[k] = histogram_bin_edge(
          z, nzbins, k, Ntable.photoz_zmid_convention);
    }

    // For a prepared cell J of width dx, use
    //
    //   density[J] = sum_k(input_density[k] * overlap_width[J,k])
    //                / (dx * input_total_area).
    //
    // Multiplication by dx recovers the probability assigned to J. Since
    // the prepared cells cover the input bins without gaps, summing those
    // masses preserves the total.
    //
    // For uniform input this just repeats each bin's density; an input
    // edge inside a prepared cell instead contributes a weighted mix.
    histogram_upsample_uniform(
        t->edges, histogram, ntomo, nzbins, nprep, t->prepared);

    // dx is the preparation-cell width. The lookup grid starts at
    // the extra sample half a cell before the first histogram edge and
    // ends half a cell beyond the last edge. Its spacing is dx/refine.
    const double dx = (t->edges[nzbins] - t->edges[0]) / nprep;
    t->inv_dz = (nfine - 1) / ((nprep + 1) * dx);

    for (int k = 0; k < nfine; k++) {
      t->table[ntomo][k] = t->edges[0] - 0.5 * dx + k / t->inv_dz;
    }

    // The extra row of prepared holds cell edges, not densities.
    // Use the full input range for the common projection bounds. Each
    // tomographic bin below also gets its own bounds after omitting tails
    // below about 1e-8 of its peak. This only sets integration limits;
    // it does not remove those tail values from the stored n(z).
    const double* fine = t->prepared[ntomo];
    bounds[RANGE_MIN] = fmax(fine[0], 1.e-5);
    bounds[RANGE_MAX] = fine[nprep];

    // --- 3. SET PROJECTION BOUNDS AND FIT EACH TOMOGRAPHIC CURVE ---
    // Each tomographic bin owns its spline and output rows, so parallel
    // fits never modify another bin's workspace.
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < ntomo; i++) {
      // Measure the largest density in this tomographic bin. The tail
      // cutoff is relative to this peak, so rescaling the whole n(z)
      // would not change which cells define its integration bounds.
      double peak = 0.0;
      for (int k = 0; k < nprep; k++) {
        peak = fmax(peak, t->prepared[i][k]);
      }

      // Start with every cell included. Only trim the two outer tails;
      // low-density gaps between peaks must remain inside the range.
      int first = 0;
      int last = nprep - 1;

      // From low redshift, skip cells below about 1e-8 of the peak.
      // first < last prevents the selected range from becoming empty.
      while (first < last && t->prepared[i][first] <= 0.999e-8 * peak) {
        first++;
      }

      // Apply the same relative-density cutoff from high redshift.
      // This threshold does not bound the total probability in the tails.
      while (last > first && t->prepared[i][last] <= 0.999e-8 * peak) {
        last--;
      }

      // Use the retained cell edges: a centre would discard half a cell.
      ranges[RANGE_MIN][i] = (0 == sample) ? fmax(fine[first], 1.001e-5)
                                         : fine[first];
      ranges[RANGE_MAX][i] = fine[last + 1];

      // Akima interpolates only between its first and last sample.
      // The samples sit at cell centres, half a cell inside either edge.
      //
      // Add a sample half a cell outside each edge, repeating the nearest
      // cell's density. Both histogram edges then lie inside the fitted
      // range, so their remaining half-cells can be evaluated normally.
      // Queries outside the histogram still return zero below.
      //
      // Move the existing samples right to make room for the left copy.
      // Work backwards so each value is read before its slot is overwritten.
      for (int k = nprep; k > 0; k--) {
        t->prepared[i][k] = t->prepared[i][k - 1];
      }

      t->prepared[i][0] = t->prepared[i][1];
      t->prepared[i][nprep + 1] = t->prepared[i][nprep];

      // Fit once, then store the same polynomial on smaller intervals.
      // For example, if one Akima piece is P(u) = a + b*u + c*u^2 + d*u^3,
      // a subinterval starting at u0 with width h stores P(u0 + h*t).
      //
      // Expanding this expression changes coefficients, not the curve.
      // Thus an accuracy boost refines lookup storage without moving the
      // histogram edge or applying a second smoothing operation.
      // akima_upsample_uniform performs this algebra and stores each piece.
      akima_upsample_uniform(t->knots, t->prepared[i], nprep + 2, refine,
                             t->splines[i], t->table[i], t->coeff[i]);
    }

    // All parallel fits have finished. Only now mark this reconstruction
    // current, so subsequent queries reuse the completed values and bounds.
    t->cache[0] = stamp;
    t->cache[1] = (uint64_t) (1 + Ntable.photoz_zmid_convention);
    t->cache[2] = (uint64_t) factor;
    t->cache[3] = (uint64_t) prep_factor;
    t->cache[4] = Ntable.random;
  }

  if (nj < 0 || nj >= ntomo) {
    log_fatal("nj = %d bin outside range (max = %d)", nj, ntomo);
    exit(1);
  }

  // --- 4. ANSWER A QUERY WITHOUT REFITTING OR SEARCHING ---
  if (!fiducial) zz -= nuisance.photoz[sample][0][nj];

  // Only lenses have a stretch. Skipping the identity transform avoids
  // rounding a point across an endpoint by subtracting/restoring its mean.
  const double stretch =
      (fiducial || 0 == sample) ? 1.0
          : nuisance.photoz[PHOTOZ_LENS][PHOTOZ_STRETCH][nj];
  if (!isfinite(stretch) || stretch <= 0.0) {
    log_fatal("Invalid lens photo-z stretch");
    exit(1);
  }
  if (1.0 != stretch) {
    const double mean = redshift.clustering_zdist_z[ZDIST_MEAN][nj];
    zz = (zz - mean) / stretch + mean;
  }

  const double* fine = t->table[ntomo];

  if (zz < t->edges[0] || zz >= t->edges[nzbins]) {
    return 0.0;
  }

  // r counts final-grid intervals from the first stored redshift.
  // Its integer part selects an interval; del gives the position within
  // that interval, from zero to one. The stored coefficients already
  // include its width: n(z) = y + b*del + c*del^2 + d*del^3.
  const double r = (zz - fine[0]) * t->inv_dz;
  const int index = (int) fmin(r, nfine - 2);
  const double del = r - index;
  const double* y = t->table[nj];
  const double* b = t->coeff[nj][0];
  const double* c = t->coeff[nj][1];
  const double* d = t->coeff[nj][2];
  const double value =
      y[index] + del * (b[index] + del * (c[index] + del * d[index]));

  // A stretch widens dz by this factor. Divide the density by it so
  // n(z) dz retains the same probability under the coordinate change.
  return value / stretch;
}


// ---------------------------------------------------------------------------
// Photometric redshift distribution n(z) for source tomographic bin nj.
//
// PHYSICS:
//   Returns the redshift distribution of source (background) galaxies
//   in tomographic bin nj, evaluated at redshift zz: an interpolated
//   density reconstructed from the normalized histogram.
//
//   The histogram is normalized before the fit; the reconstructed curve
//   itself is not renormalized, so its area can differ slightly from 1
//   (see the numerical scheme below).
//
//   The Limber projection integrals of every probe with source galaxies
//   (shear-shear, galaxy-shear, CMB lensing x shear) call it through the
//   radial weight functions W_kappa, W_source and g_tomo.
//
// PHOTO-Z MODEL:
//   The raw histogram n_raw(z, i) from the survey (accessed via
//   zdistr_histo_n) is normalized per bin:
//     n_i(z) = n_raw(z, i) / int n_raw(z', i) dz'
//
//   A combined distribution (stored in table[0]) sums over all bins
//   weighted by their fractional contribution to the total sample.
//
//   At query time, a shift photo-z model is applied:
//     z -> z - dz_i
//   where dz_i = nuisance.photoz[PHOTOZ_SOURCE][PHOTOZ_SHIFT][nj]
//   is the per-bin shift.
//   Unlike nz_lens_photoz, there is no stretch factor, only a shift.
//
// RECONSTRUCTION CHOICE:
//   photoz_histogram_akima = 0 follows the midpoint path described below.
//   Value 1 delegates to nz_histogram_akima: fixed 3x, 5x or 7x preparation,
//   then Akima with exact subdivision for the uniform lookup. That helper
//   explains its support, probability changes and independent caches.
//
// NUMERICAL SCHEME (DEFAULT MIDPOINT PATH):
//   Two-stage interpolation for speed on the hot path:
//
//   raw histogram -> normalize per bin -> GSL spline on the node grid
//     -> resample onto a uniform fine grid
//     -> tridiagonal solve for the cubic coefficients
//     -> hot path: direct-index lookup + Horner cubic
//
//   Stage 1: prepare the default midpoint reconstruction on a cache rebuild.
//     - Place the samples. photoz_zmid_convention selects left edges
//       (Z_LOW: density at z + dz/2) or centres (Z_MID: density at z).
//     - Fit the normalized samples. photoz_interpolation_type selects
//       natural cubic (default), linear or Steffen interpolation.
//     - Sample that curve on the uniform fine grid, with
//       nz_fine_sampling_factor * nzbins + 1 nodes. Compute its natural
//       cubic coefficients with spline_coeffs_uniform.
//
//   The histogram is normalized before these fits. Neither fit explicitly
//   conserves individual cell probabilities or renormalizes its own area.
//   Uniform-grid preparation is mandatory. GSL is used only during
//   preparation; all integrand queries evaluate the stored cubic directly.
//
//   Stage 2 (hot path, called millions of times per likelihood): one
//   multiply computes the fine-grid index (no binary search, no GSL
//   function-pointer dispatch), then a Horner-form cubic.
//
// Cache invalidation:
//   Recomputes when redshift.random_shear changes, which tracks:
//     - source n(z) histogram values
//     - number of bins, redshift range, bin edges
//
//   Also recomputes when Ntable.photoz_interpolation_type or
//   Ntable.photoz_zmid_convention change, via the packed settings key
//   described above the rebuild condition.
//
//   It recomputes, too, when Ntable.nz_fine_sampling_factor changes:
//   init_accuracy_boost scales it, and without this key a boost set after
//   the n(z) is loaded would keep the fine grid of the previous factor.
//
// Parameters:
//   zz - redshift at which to evaluate (before photo-z shift)
//   nj - source tomographic bin index (0 .. shear_nbin - 1)
//
// Returns:
//   n(z - dz_nj, nj), the interpolated distribution at the shifted
//   redshift (normalized-histogram input; the reconstructed area is not
//   renormalized). Returns 0 outside the tabulated range.
// ---------------------------------------------------------------------------
double nz_source_photoz(
    double zz,    // redshift at which to evaluate (before photo-z shift)
    const int nj  // source tomographic bin index
  )
{
  if (!isfinite(zz)) {
    log_fatal("The redshift must be finite");
    exit(1);
  }
  const int ntomo = redshift.shear_nbin;
  if (NULL == redshift.shear_zdist_table ||
      redshift.shear_zdist_table_nbin != ntomo) {
    log_fatal("source n(z) table must be installed for %d bins", ntomo);
    exit(1);
  }
  // Two reconstructions of the curve between histogram samples. With
  // photoz_histogram_akima = 1 the Akima branch is used; the default
  // path below places each tabulated density at its sample point (the
  // cell center, or the z value itself under Z_MID) and interpolates.
  if (1 == Ntable.photoz_histogram_akima) {
    return nz_histogram_akima(zz, nj, PHOTOZ_SOURCE, 0);
  }

  static uint64_t cache[MAX_SIZE_ARRAYS];
  static double** table = NULL;
  static gsl_interp* photoz_splines[MAX_SIZE_ARRAYS+1];
  // uniform fine grid for direct-index evaluation (no binary search)
  // fine[0] = table_fine (y values), fine[1] = c_fine (spline coefficients)
  static double*** fine = NULL;
  static double zmin_fine;
  static double inv_dz_fine;
  static int nzbins_fine;

  // --- 1. DECIDE WHETHER THE STORED CURVE CAN BE REUSED ---
  // The histogram stamp changes when its values or dimensions change.
  // The other keys track the interpretation of the z column and the
  // interpolation grids. Cosmology and photo-z shifts do not change the
  // curve itself, so they must not force this preparation to run again.
  //
  // Pack interpolation type and edge convention into separate bit ranges:
  //   key = 1 + type + 8*convention.
  // Types 0..7 cannot overlap the convention's contribution. The added one
  // also distinguishes a valid key from the initially zero static cache.
  //
  // The sampling key also covers post-load accuracy changes. Check
  // the live dimensions before indexing any earlier allocation.
  if (NULL == table ||
      fdiff2(cache[0], redshift.random_shear) ||
      cache[1] != (uint64_t)
        (1 + (Ntable.photoz_interpolation_type >= 2
          ? 2 : Ntable.photoz_interpolation_type)
                                + 8*Ntable.photoz_zmid_convention) ||
      cache[2] != (uint64_t) Ntable.nz_fine_sampling_factor ||
      fdiff2(cache[4], Ntable.random) ||
      cache[5] != (uint64_t) Ntable.shear_nzbins ||
      cache[3] != (uint64_t) redshift.shear_nbin) {
    require_serial_redshift_build("source n(z)");
    set_midpoint_bounds(PHOTOZ_SOURCE);
    const int nzbins = Ntable.shear_nzbins;
    // Z_MID reads the stored rows directly (step 3) instead of calling
    // zdistr_histo_n, so the checks of that lookup are repeated here: a
    // table installed, with the declared bin count.
    const int z_mid = (1 == Ntable.photoz_zmid_convention);
    if (z_mid && (NULL == redshift.shear_zdist_table ||
                  redshift.shear_zdist_table_nbin != ntomo)) {
      log_fatal("source n(z) table must be installed for %d bins", ntomo);
      exit(1);
    }

    if (NULL != table) {
      free(table);
    }

    // --- 2. PLACE THE ORIGINAL DENSITIES AT THEIR SAMPLE POSITIONS ---
    // This branch treats the tabulated heights as point values at centres.
    // It does not first repeat each histogram cell as the Akima branch does.
    table = (double**) malloc2d(ntomo + 2, nzbins);
    const double zmin = redshift.shear_zdist_zall[RANGE_MIN];
    const double zmax = redshift.shear_zdist_zall[RANGE_MAX];
    const double dz_histo = (zmax - zmin) / ((double) nzbins);
    // dz_histo here is the width of the nzbins cells spanning
    // [zmin_all, zmax_all). It equals the node spacing zdistr_histo_n
    // computes as range/(nzbins - 1) over the nzbins file nodes,
    // because the loader places zmax_all one node spacing past the
    // last file node.
    //
    // Z_LOW convention (default): the file z column holds left bin edges,
    // so the tabulated value belongs at the cell center z + dz/2.
    // Z_MID: the column holds the sample points themselves.
    const double off = z_mid ? 0.0 : 0.5;
    for (int k = 0; k < nzbins; k++) {
      table[ntomo+1][k] = zmin + (k + off) * dz_histo;
    }

    // --- 3. NORMALIZE THE HISTOGRAM BEFORE INTERPOLATING ---
    // This fixes the discrete histogram sum. A later smooth fit can still
    // move probability between cells and slightly change the total area.
    //
    // Row layout of table (ntomo + 2 rows, nzbins columns):
    //
    //   table[0]        = combined n(z) of the whole sample
    //   table[1..ntomo] = per-bin density samples, normalized by histogram area
    //   table[ntomo+1]  = the z nodes shared by every row
    //
    // NORM[i] = bin i's raw-histogram integral (cell sum times width
    // dz_histo) and norm = sum_i NORM[i], the whole sample's. Dividing
    // bin i by NORM[i] gives each row a unit histogram sum; the
    // combined row then reweights them by the sample fractions
    // NORM[i]/norm:
    //
    //   table[0][k] = sum_i (raw_i(z_k)/NORM[i]) * (NORM[i]/norm)
    //               = sum_i raw_i(z_k) / norm
    //
    // the raw histograms stacked, normalized to unit total integral.
    //
    // Reading the densities. Z_LOW calls zdistr_histo_n at the cell
    // center, which finds its cell as floor((z - z_0)/dz); the center sits
    // half a cell from either edge, so rounding cannot move it.
    //
    // Under Z_MID the k-th sample sits exactly on node k, and the computed
    // z_k = zmin + k dz can land a rounding error below that node, so
    // floor would return k - 1 and read the neighbouring sample. Z_MID
    // therefore takes column k of the stored row directly.
    //
    // Two passes: the per-bin integrals NORM[i] (one bin per thread, the
    // reduction sums norm), then the normalized rows (one z node per
    // thread, so each thread writes its own column of every row).
    double NORM[MAX_SIZE_ARRAYS];
    double norm = 0;
    #pragma omp parallel for reduction( + : norm )
    for (int i = 0; i < ntomo; i++) {
      NORM[i] = 0.0;
      for (int k = 0; k < nzbins; k++) {
        const double z = table[ntomo+1][k];
        const double density = z_mid ? redshift.shear_zdist_table[i][k]
                                     : zdistr_histo_n(z, i);
        NORM[i] += density * dz_histo;
      }

      norm += NORM[i];
    }
    for (int i=0; i<ntomo; i++) {
      if (!(NORM[i] > 0.0) || !isfinite(NORM[i])) {
        log_fatal("invalid n(z) normalization for source bin %d", i);
        exit(1);
      }
    }
    if (!(norm > 0.0)) {
      log_fatal("zero/negative total n(z) normalization");
      exit(1);
    }

    #pragma omp parallel for schedule(static)
    for (int k = 0; k < nzbins; k++) {
      table[0][k] = 0;
      for (int i = 0; i < ntomo; i++) {
        const double z = table[ntomo+1][k];
        const double density = z_mid ? redshift.shear_zdist_table[i][k]
                                     : zdistr_histo_n(z, i);
        table[i + 1][k] = density / NORM[i];
        table[0][k] += table[i+1][k] * NORM[i] / norm;
      }
    }

    // Release the old high bins too when a new survey has fewer bins.
    for (int i=0; i<=MAX_SIZE_ARRAYS; i++) {
      if (NULL != photoz_splines[i]) {
        gsl_interp_free(photoz_splines[i]);
      }
      photoz_splines[i] = i <= ntomo ? malloc_gsl_interp(nzbins) : NULL;
    }
    // -----------------------------------------------------------------
    // --- 4. PREPARE A UNIFORM GRID FOR REPEATED INTEGRAND QUERIES ---
    // Fit the original density samples, sample that curve on a finer grid,
    // and fit a natural cubic to those fine samples. Unlike the Akima
    // branch, this one truly refits, so its accuracy depends on the grid.
    //
    // The benefit is that every later query finds its interval directly:
    // dividing by a constant spacing replaces a binary search.
    // -----------------------------------------------------------------
    if (nzbins <= 0 || Ntable.nz_fine_sampling_factor < 1 ||
        Ntable.nz_fine_sampling_factor > (INT_MAX-1)/nzbins) {
      log_fatal("Invalid fine redshift grid size");
      exit(1);
    }
    nzbins_fine = Ntable.nz_fine_sampling_factor*nzbins + 1;
    // eps nudges both fine-grid endpoints just inside the spline's
    // native domain [z_0, z_{nzbins-1}], so rounding in the node
    // formula below can never hand gsl_interp_eval_e a point outside
    // it (outside the domain, GSL fails with GSL_EDOM).
    const double eps = 1e-15;
    zmin_fine = table[ntomo+1][0] + eps;
    const double zmax_fine = table[ntomo+1][nzbins - 1] - eps;
    const double dz_fine = (zmax_fine - zmin_fine) / ((double) nzbins_fine - 1);
    inv_dz_fine = 1.0 / dz_fine;
    source_spline_end = zmin_fine + (nzbins_fine - 1) / inv_dz_fine;

    if (NULL != fine) {
      free(fine);
    }

    fine = (double***) malloc3d(2, ntomo + 1, nzbins_fine);

    // One row (the combined n(z) or a bin) per thread; each row owns its
    // GSL interpolant, so no thread touches another's workspace.
    int bad_bin = ntomo+1;
    #pragma omp parallel for schedule(static) reduction(min:bad_bin)
    for (int i = 0; i < ntomo+1; i++) {
      // fit the stage-1 interpolant through the samples of row i
      int status = gsl_interp_init(photoz_splines[i],
                                   table[ntomo+1],
                                   table[i],
                                   nzbins);
      if (status) {
        if (i < bad_bin) {
          bad_bin = i;
        }
        continue;
      }

      // sample it on the uniform fine grid; the last node is zmax_fine
      // itself, not a rounded sum
      for (int k = 0; k < nzbins_fine; k++) {
        const double z = (k < nzbins_fine - 1)
          ? zmin_fine + k * dz_fine : zmax_fine;
        int status = gsl_interp_eval_e(photoz_splines[i],
                                       table[ntomo+1], table[i],
                                       z, NULL, &fine[0][i][k]);
        if (status) {
          if (i < bad_bin) {
            bad_bin = i;
          }
          break;
        }
      }

      // natural cubic coefficients of the fine samples, then the last
      // resolved interval of each bin (used by zmax_ss_limber)
      if (i >= bad_bin) {
        continue;
      }
      spline_coeffs_uniform(fine[0][i], nzbins_fine, dz_fine, fine[1][i]);
      if (i > 0) { // row 0 is the sum over bins
        const int last = last_source_interval(fine[0][i], fine[1][i],
                                              nzbins_fine, dz_fine);
        source_tail_end[i-1] = zmin_fine + last / inv_dz_fine;
      }
    }
    if (bad_bin <= ntomo) {
      log_fatal(
          "failed to interpolate the shear redshift distribution in row %d",
          bad_bin);
      exit(1);
    }
    cache[0] = redshift.random_shear;
    // same packed encoding as the rebuild condition above
    cache[1] = (uint64_t)
      (1 + (Ntable.photoz_interpolation_type >= 2
        ? 2 : Ntable.photoz_interpolation_type)
                             + 8*Ntable.photoz_zmid_convention);
    cache[2] = (uint64_t) Ntable.nz_fine_sampling_factor;
    cache[3] = (uint64_t) redshift.shear_nbin;
    cache[4] = Ntable.random;
    cache[5] = (uint64_t) Ntable.shear_nzbins;
  }

  // --- 5. EVALUATE THE PREPARED CURVE AT A PHOTO-Z-SHIFTED REDSHIFT ---
  // Everything above belongs to preparation. This part runs at each
  // quadrature point and only reads the completed tables.
  if (nj < 0 || nj > ntomo - 1) {
    log_fatal("nj = %d bin outside range (max = %d)", nj, ntomo);
    exit(1);
  }

  // A positive delta-z moves the distribution to higher redshift;
  // evaluating it here therefore queries the stored curve at z - delta-z.
  zz = zz - nuisance.photoz[PHOTOZ_SOURCE][PHOTOZ_SHIFT][nj];

  // Share the exact cutoff with the shear quadrature.
  if (zz <= zmin_fine || zz >= source_spline_end) {
    return 0.0;
  }
  // -----------------------------------------------------------------------
  // Hot-path cubic spline evaluation on the uniform fine grid.
  //
  // Direct-index lookup: the uniform spacing turns the interval search
  // into one multiply (no binary search, no accelerator):
  //
  //   r     = fractional grid index (floating point)
  //   index = integer part -> left node of the bracketing interval
  //   delx  = (r - index) * dx -> offset from that node, in z
  //
  // On interval [z_i, z_i + dx] the house spline (spline_coeffs_uniform)
  // is the cubic
  //
  //   S(z_i + delx) = y_i + b delx + c_i delx^2 + d delx^3
  //
  // where c = fine[1][..] is the coefficient array the tridiagonal
  // solve in the rebuild produced: the spline's second derivative / 2,
  // with natural boundaries c_0 = c_{n-1} = 0.
  //
  // The other two coefficients follow from two conditions:
  //
  //   S'' runs linearly from 2 c_i to 2 c_{i+1}
  //     -> d = (c_{i+1} - c_i) / (3 dx)
  //
  //   S(z_{i+1}) = y_{i+1}, interpolate the right node
  //     -> b = (y_{i+1} - y_i)/dx - dx (c_{i+1} + 2 c_i)/3
  //
  // The polynomial is evaluated in Horner form.
  // -----------------------------------------------------------------------
  const double r = (zz - zmin_fine) * inv_dz_fine;
  const int index = (int) fmin(r, nzbins_fine - 2);
  const double dx = 1.0 / inv_dz_fine;
  const double delx = (r - index) * dx;
  const double dy = fine[0][nj+1][index+1] - fine[0][nj+1][index];
  const double c_i  = fine[1][nj+1][index];
  const double c_i1 = fine[1][nj+1][index+1];
  const double b = (dy * inv_dz_fine) - dx * (c_i1 + 2.0 * c_i) / 3.0;
  const double d = (c_i1 - c_i) / (3.0 * dx);
  return fine[0][nj+1][index] + delx * (b + delx * (c_i + delx * d));
}

// ---------------------------------------------------------------------------
// Integrand for the mean source redshift: z * n_j(z).
//
// GSL quadrature callback used by zmean_source, with n_j = nz_source_photoz.
//
// Returns:
//   z * nz_source_photoz(z, bin).
// ---------------------------------------------------------------------------
double int_for_zmean_source(
    double z,     // redshift
    void* params  // double[1]; params[0] = source bin index (cast to double)
  )
{
  double* ar = (double*) params;
  const int ni = (int) ar[0];
  
  if (ni < 0 || ni > redshift.shear_nbin - 1) {
    log_fatal("invalid bin input ni = %d", ni);
    exit(1);
  } 
  return z * nz_source_photoz(z, ni);
}

static double norm_for_zmean_source(double z, void* params)
{
  return nz_source_photoz(z, (int) *(double*) params);
}

// ---------------------------------------------------------------------------
// Mean true redshift of source galaxies in tomography bin ni.
//
//   zmean_source(ni) = int z n_i(z) dz / int n_i(z) dz
//
// over the bin's shifted range, with n_i = nz_source_photoz. All bins
// are tabulated at once with fixed-order Gauss-Legendre quadrature,
// refined by |Ntable.high_def_integration|.
//
// Smoothing and clipping at z = 0 can change the normalization. Use the
// same shifted support for the numerator and the denominator.
//
// Cache invalidation:
// rebuild on a new source sample, photo-z shift, grid or bin count.
// nz_source_photoz is warmed single-threaded before the parallel loop
// over bins.
//
// Parameters:
//   ni - source tomographic bin index (0 .. shear_nbin-1)
//
// Returns:
//   tabulated mean redshift of bin ni.
// ---------------------------------------------------------------------------
double zmean_source(int ni)
{
  static uint64_t cache[MAX_SIZE_ARRAYS];
  static int bins = 0;
  static double* table = NULL;
  static gsl_integration_glfixed_table* w = NULL;

  if (NULL == table || bins != redshift.shear_nbin ||
      fdiff2(cache[0], Ntable.random) ||
      fdiff2(cache[1], redshift.random_shear) ||
      fdiff2(cache[2], nuisance.random_photoz_shear))
  {    
    require_serial_redshift_build("source means");
    for (int i=0; i<redshift.shear_nbin; i++) {
      if (!isfinite(nuisance.photoz[PHOTOZ_SOURCE][PHOTOZ_SHIFT][i])) {
        log_fatal("Non-finite source redshift shift in bin %d", i);
        exit(1);
      }
    }
    if (NULL != table) {
      free(table);
    }

    table = (double*) malloc1d(redshift.shear_nbin);
    const int hdi = abs(Ntable.high_def_integration);
    // Refine the moment rule up to the shared maximum. Sharper reconstructed
    // edges must be refinable here too. Keeping the old low-order rule
    // would hide moment error behind an otherwise refined projection.
    const size_t szint = redshift_moment_gl_order(hdi);
    if (NULL != w) {
      gsl_integration_glfixed_table_free(w);
    }

    w = malloc_gslint_glfixed(szint);

    (void) nz_source_photoz(0., 0); // init static variables
    #pragma omp parallel for schedule(static)
    for (int i=0; i<redshift.shear_nbin; i++) {
      double ar[1] = {(double) i};
      gsl_function F;
      F.params = ar;
      F.function = int_for_zmean_source;
      const double dz = nuisance.photoz[PHOTOZ_SOURCE][PHOTOZ_SHIFT][i];
      const double lower = fmax(0.0, redshift.shear_zdist_z[RANGE_MIN][i] + dz);
      const double upper = redshift.shear_zdist_z[RANGE_MAX][i] + dz;
      table[i] = 0.0;
      if (upper > lower) {
        const double num = gsl_integration_glfixed(&F, lower, upper, w);
        F.function = norm_for_zmean_source;
        const double den = gsl_integration_glfixed(&F, lower, upper, w);
        if (den > 0.0) {
          table[i] = num/den;
        }
      }
    }
    cache[0] = Ntable.random;
    cache[1] = redshift.random_shear;
    cache[2] = nuisance.random_photoz_shear;
    bins = redshift.shear_nbin;
  }
  if (ni < 0 || ni > redshift.shear_nbin - 1) {
    log_fatal("invalid bin input ni = %d", ni);
    exit(1);
  }
  return table[ni];
}

// -----------------------------------------------------------------------------
// -----------------------------------------------------------------------------
// Lenses routines for redshift distributions
// -----------------------------------------------------------------------------
// -----------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Raw (unnormalized) histogram lookup for the lens galaxy redshift
// distribution in tomography bin ni.
//
// Locates the histogram cell containing z by direct index on the uniform
// grid stored in redshift.clustering_zdist_table (row ntomo holds the z
// nodes) and returns its stored density:
//
//   nj = floor((z - z_v[0]) / dz),  dz = (z_v[nzbins-1] - z_v[0])
//                                        / (nzbins - 1)
//
// Validation: a table installed, with the declared bin count
// (clustering_zdist_table_nbin == clustering_nbin), else log_fatal +
// exit(1).
//
// Returns:
//   tabulated n(z) value; 0 outside [zmin_all, zmax_all).
// ---------------------------------------------------------------------------
double pf_histo_n(
    double z,     // redshift
    const int ni  // lens tomographic bin index (0 .. clustering_nbin-1)
  )
{

  if (NULL == redshift.clustering_zdist_table)
  {
    log_fatal("redshift n(z) not loaded");
    exit(1);
  } 
  // As in zdistr_histo_n: the z row sits at index clustering_nbin, so
  // the table must have been installed for the declared bin count.
  if (redshift.clustering_zdist_table_nbin != redshift.clustering_nbin) {
    log_fatal("lens n(z) table was installed for %d bins but %d are "
              "declared", redshift.clustering_zdist_table_nbin,
              redshift.clustering_nbin);
    exit(1);
  }
  
  double res = 0.0;
  if ((z >= redshift.clustering_zdist_zall[RANGE_MIN]) && 
      (z < redshift.clustering_zdist_zall[RANGE_MAX])) 
  {
    
    const int ntomo = redshift.clustering_nbin;             // alias
    const int nzbins = Ntable.clustering_nzbins;          // alias
    double** tab = redshift.clustering_zdist_table;         // alias
    double* z_v = redshift.clustering_zdist_table[ntomo];   // alias
    
    const double dz_histo = (z_v[nzbins - 1] - z_v[0]) / ((double) nzbins - 1.);
    const double zhisto_min = z_v[0];
    const int nj = (int) floor((z - zhisto_min) / dz_histo);
    
    if (ni < 0 || ni > ntomo - 1 || nj < 0 || nj > nzbins - 1) {
      log_fatal("invalid bin input (zbin = ni, bin = nj) = (%d, %d)", ni, nj);
      exit(1);
    } 
    res = tab[ni][nj];
  }
  return res;
}

// ---------------------------------------------------------------------------
// Photometric redshift distribution n(z) for lens tomographic bin nj.
//
// PHYSICS:
//   Returns the redshift distribution of lens (foreground) galaxies in
//   tomographic bin nj, evaluated at redshift zz: an interpolated
//   density reconstructed from the normalized histogram.
//
//   The histogram is normalized before the fit; the reconstructed curve
//   itself is not renormalized, so its area can differ slightly from 1
//   (see the numerical scheme below).
//
//   The Limber projection integrals of every probe with lens galaxies
//   (galaxy-galaxy lensing, galaxy clustering, galaxy-CMB lensing) call
//   it through the radial weight functions W_gal and g_lens.
//
// PHOTO-Z MODEL:
//   The raw histogram n_raw(z, i) from the survey (accessed via
//   pf_histo_n) is normalized per bin:
//     n_i(z) = n_raw(z, i) / int n_raw(z', i) dz'
//
//   A combined distribution (stored in table[0]) sums over all bins
//   weighted by their fractional contribution to the total sample.
//
//   At query time, a shift-and-stretch photo-z model is applied:
//     z -> (z - dz_i - zmean_i) / sigma_i + zmean_i
//   where
//     - dz_i = nuisance.photoz[PHOTOZ_LENS][PHOTOZ_SHIFT][nj]
//       is the per-bin shift.
//     - sigma_i = nuisance.photoz[PHOTOZ_LENS][PHOTOZ_STRETCH][nj]
//       is the per-bin stretch.
//     - zmean_i = redshift.clustering_zdist_z[ZDIST_MEAN][nj] is the
//       fiducial mean redshift (the value zmean returns).
//
//   The returned value is divided by sigma_i, the Jacobian of the
//   stretch: the change of variable preserves the area of the
//   reconstructed curve over its full transformed support. It does not
//   repair the interpolation-area changes noted above.
//
//   The stretch sigma_i is a dimensionless photo-z nuisance. It is not a
//   physical velocity dispersion sigma_v in km/s, which a likelihood may
//   apply by convolving the input histogram before it is loaded here.
//   The same Greek letter does not imply the same operation or unit.
//
// RECONSTRUCTION CHOICE:
//   photoz_histogram_akima = 0 follows the midpoint path described below.
//   Value 1 delegates to nz_histogram_akima: fixed 3x, 5x or 7x preparation,
//   then Akima with exact subdivision for the uniform lookup. That helper
//   explains its support, probability changes and independent caches.
//
// NUMERICAL SCHEME (DEFAULT MIDPOINT PATH):
//   Two-stage interpolation for speed on the hot path:
//
//   raw histogram -> normalize per bin -> GSL spline on the node grid
//     -> resample onto a uniform fine grid
//     -> tridiagonal solve for the cubic coefficients
//     -> hot path: direct-index lookup + Horner cubic
//
//   Stage 1: prepare the default midpoint reconstruction on a cache rebuild.
//     - Place the samples. photoz_zmid_convention selects left edges
//       (Z_LOW: density at z + dz/2) or centres (Z_MID: density at z).
//     - Fit the normalized samples. photoz_interpolation_type selects
//       natural cubic (default), linear or Steffen interpolation.
//     - Sample that curve on the uniform fine grid, with
//       nz_fine_sampling_factor * nzbins + 1 nodes. Compute its natural
//       cubic coefficients with spline_coeffs_uniform.
//
//   The histogram is normalized before these fits. Neither fit explicitly
//   conserves individual cell probabilities or renormalizes its own area.
//   Uniform-grid preparation is mandatory. GSL is used only during
//   preparation; all integrand queries evaluate the stored cubic directly.
//
//   Stage 2 (hot path, called millions of times per likelihood): one
//   multiply computes the fine-grid index (no binary search, no GSL
//   function-pointer dispatch), then a Horner-form cubic.
//
// Cache invalidation:
//   Recomputes when redshift.random_clustering changes, which tracks:
//     - lens n(z) histogram values
//     - number of bins, redshift range, bin edges
//
//   Also recomputes when Ntable.photoz_interpolation_type or
//   Ntable.photoz_zmid_convention change, via the packed settings key
//   described above the rebuild condition, and when
//   Ntable.nz_fine_sampling_factor changes (as in nz_source_photoz).
//
// Returns:
//   n(z_transformed, nj) / sigma_nj, the stretch-corrected interpolated
//   distribution (normalized-histogram input; the reconstructed area is
//   not renormalized). Returns 0 outside the tabulated range.
// ---------------------------------------------------------------------------
static double lens_photoz_value(
    double zz,         // query redshift
    int nj,            // lens bin
    const int fiducial // 1 evaluates the unshifted, unstretched spline
  )
{
  if (!isfinite(zz)) {
    log_fatal("The redshift must be finite");
    exit(1);
  }
  const int ntomo = redshift.clustering_nbin;
  if (NULL == redshift.clustering_zdist_table ||
      redshift.clustering_zdist_table_nbin != ntomo) {
    log_fatal("lens n(z) table must be installed for %d bins", ntomo);
    exit(1);
  }
  // Two reconstructions of the curve between histogram samples. With
  // photoz_histogram_akima = 1 the Akima branch is used; the default
  // path below places each tabulated density at its sample point (the
  // cell center, or the z value itself under Z_MID) and interpolates.
  if (1 == Ntable.photoz_histogram_akima) {
    return nz_histogram_akima(zz, nj, PHOTOZ_LENS, fiducial);
  }

  static uint64_t cache[MAX_SIZE_ARRAYS];
  static double** table = NULL;
  static gsl_interp* photoz_splines[MAX_SIZE_ARRAYS+1];
  // uniform fine grid for direct-index evaluation (no binary search)
  // fine[0] = table_fine (y values), fine[1] = c_fine (spline coefficients)
  static double*** fine = NULL;
  static double zmin_fine;
  static double inv_dz_fine;
  static int nzbins_fine;

  // --- 1. DECIDE WHETHER THE STORED CURVE CAN BE REUSED ---
  // The histogram stamp changes when its values or dimensions change.
  // The other keys track the interpretation of the z column and the
  // interpolation grids. Cosmology and photo-z shifts do not change the
  // curve itself, so they must not force this preparation to run again.
  //
  // Pack interpolation type and edge convention into separate bit ranges:
  //   key = 1 + type + 8*convention.
  // Types 0..7 cannot overlap the convention's contribution. The added one
  // also distinguishes a valid key from the initially zero static cache.
  //
  // The sampling key also covers post-load accuracy changes. Check
  // the live dimensions before indexing any earlier allocation.
  if (NULL == table ||
      fdiff2(cache[0], redshift.random_clustering) ||
      cache[1] != (uint64_t)
        (1 + (Ntable.photoz_interpolation_type >= 2
          ? 2 : Ntable.photoz_interpolation_type)
                                + 8*Ntable.photoz_zmid_convention) ||
      cache[2] != (uint64_t) Ntable.nz_fine_sampling_factor ||
      fdiff2(cache[4], Ntable.random) ||
      cache[5] != (uint64_t) Ntable.clustering_nzbins ||
      cache[3] != (uint64_t) redshift.clustering_nbin)
  {
    require_serial_redshift_build("lens n(z)");
    set_midpoint_bounds(PHOTOZ_LENS);
    const int nzbins = Ntable.clustering_nzbins;
    // Z_MID reads the stored rows directly (step 3), so the checks of
    // pf_histo_n are repeated here, as in nz_source_photoz.
    const int z_mid = (1 == Ntable.photoz_zmid_convention);
    if (z_mid && (NULL == redshift.clustering_zdist_table ||
                  redshift.clustering_zdist_table_nbin != ntomo)) {
      log_fatal("lens n(z) table must be installed for %d bins", ntomo);
      exit(1);
    }

    if (NULL != table) {
      free(table);
    }

    // --- 2. PLACE THE ORIGINAL DENSITIES AT THEIR SAMPLE POSITIONS ---
    // This branch treats the tabulated heights as point values at centres.
    // It does not first repeat each histogram cell as the Akima branch does.
    table = (double**) malloc2d(ntomo + 2, nzbins);
    const double zmin = redshift.clustering_zdist_zall[RANGE_MIN];
    const double zmax = redshift.clustering_zdist_zall[RANGE_MAX];
    const double dz_histo = (zmax - zmin) / ((double) nzbins);
    // dz_histo here is the width of the nzbins cells spanning
    // [zmin_all, zmax_all). It equals the node spacing pf_histo_n
    // computes as range/(nzbins - 1) over the nzbins file nodes,
    // because the loader places zmax_all one node spacing past the
    // last file node.
    //
    // Z_LOW convention (default): the file z column holds left bin edges,
    // so the tabulated value belongs at the cell center z + dz/2.
    // Z_MID: the column holds the sample points themselves.
    const double off = z_mid ? 0.0 : 0.5;
    for (int k = 0; k < nzbins; k++) {
      table[ntomo+1][k] = zmin + (k + off) * dz_histo;
    }

    // --- 3. NORMALIZE THE HISTOGRAM BEFORE INTERPOLATING ---
    // This fixes the discrete histogram sum. A later smooth fit can still
    // move probability between cells and slightly change the total area.
    //
    // Row layout of table (ntomo + 2 rows, nzbins columns):
    //
    //   table[0]        = combined n(z) of the whole sample
    //   table[1..ntomo] = per-bin density samples, normalized by histogram area
    //   table[ntomo+1]  = the z nodes shared by every row
    //
    // NORM[i] = bin i's raw-histogram integral (cell sum times width
    // dz_histo) and norm = sum_i NORM[i], the whole sample's. Dividing
    // bin i by NORM[i] gives each row a unit histogram sum; the
    // combined row then reweights them by the sample fractions
    // NORM[i]/norm:
    //
    //   table[0][k] = sum_i (raw_i(z_k)/NORM[i]) * (NORM[i]/norm)
    //               = sum_i raw_i(z_k) / norm
    //
    // the raw histograms stacked, normalized to unit total integral.
    //
    // Reading the densities: Z_LOW calls pf_histo_n at the cell center;
    // Z_MID takes column k of the stored row directly, because floor
    // can round its computed node z_k down to cell k - 1 (the full
    // explanation is at the same step of nz_source_photoz).
    double NORM[MAX_SIZE_ARRAYS];
    double norm = 0;
    #pragma omp parallel for reduction( + : norm )
    for (int i = 0; i < ntomo; i++) {
      NORM[i] = 0.0;
      for (int k = 0; k < nzbins; k++) {
        const double z = table[ntomo+1][k];
        const double density = z_mid ? redshift.clustering_zdist_table[i][k]
                                     : pf_histo_n(z, i);
        NORM[i] += density * dz_histo;
      }
      norm += NORM[i];
    }
    for (int i=0; i<ntomo; i++) {
      if (!(NORM[i] > 0.0) || !isfinite(NORM[i])) {
        log_fatal("invalid n(z) normalization for lens bin %d", i);
        exit(1);
      }
    }
    if (!(norm > 0.0)) {
      log_fatal("zero/negative total n(z) normalization");
      exit(1);
    }

    #pragma omp parallel for schedule(static)
    for (int k=0; k<nzbins; k++) {
      table[0][k] = 0;
      for (int i=0; i<ntomo; i++) {
        const double z = table[ntomo+1][k];
        const double density = z_mid ? redshift.clustering_zdist_table[i][k]
                                     : pf_histo_n(z, i);
        table[i + 1][k] = density / NORM[i];
        table[0][k] += table[i+1][k] * NORM[i] / norm;
      }
    }
    
    // Release the old high bins too when a new survey has fewer bins.
    for (int i=0; i<=MAX_SIZE_ARRAYS; i++) {
      if (NULL != photoz_splines[i]) {
        gsl_interp_free(photoz_splines[i]);
      }
      photoz_splines[i] = i <= ntomo ? malloc_gsl_interp(nzbins) : NULL;
    }

    int bad_bin = ntomo+1;
    #pragma omp parallel for schedule(static) reduction(min:bad_bin)
    for (int i = 0; i < ntomo+1; i++) {
      int status = gsl_interp_init(photoz_splines[i],
                                   table[ntomo+1],
                                   table[i],
                                   nzbins);
      if (status) {
        if (i < bad_bin) {
          bad_bin = i;
        }
        continue;
      }
    }
    // -----------------------------------------------------------------
    if (bad_bin <= ntomo) {
      log_fatal("failed to initialize the lens spline in row %d", bad_bin);
      exit(1);
    }
    // --- 4. PREPARE A UNIFORM GRID FOR REPEATED INTEGRAND QUERIES ---
    // Fit the original density samples, sample that curve on a finer grid,
    // and fit a natural cubic to those fine samples. Unlike the Akima
    // branch, this one truly refits, so its accuracy depends on the grid.
    //
    // The benefit is that every later query finds its interval directly:
    // dividing by a constant spacing replaces a binary search.
    // -----------------------------------------------------------------
    if (nzbins <= 0 || Ntable.nz_fine_sampling_factor < 1 ||
        Ntable.nz_fine_sampling_factor > (INT_MAX-1)/nzbins) {
      log_fatal("Invalid fine redshift grid size");
      exit(1);
    }
    nzbins_fine = Ntable.nz_fine_sampling_factor*nzbins + 1;
    
    // eps nudges both fine-grid endpoints just inside the spline's
    // native domain [z_0, z_{nzbins-1}], so rounding in the node
    // formula below can never hand gsl_interp_eval_e a point outside
    // it (outside the domain, GSL fails with GSL_EDOM).
    const double eps = 1e-15;
    zmin_fine = table[ntomo+1][0] + eps;
    const double zmax_fine = table[ntomo+1][nzbins - 1] - eps;
    const double dz_fine = (zmax_fine - zmin_fine) / ((double) nzbins_fine - 1);
    inv_dz_fine = 1.0 / dz_fine;

    if (NULL != fine) {
      free(fine);
    }

    fine = (double***) malloc3d(2, ntomo + 1, nzbins_fine);

    #pragma omp parallel for schedule(static) reduction(min:bad_bin)
    for (int i = 0; i < ntomo+1; i++) {
      for (int k = 0; k < nzbins_fine; k++) {
        // clamp the last point to the exact endpoint
        const double z = (k < nzbins_fine - 1)
          ? zmin_fine + k * dz_fine : zmax_fine;
        int status = gsl_interp_eval_e(photoz_splines[i],
                          table[ntomo+1], table[i],
                          z, NULL, &fine[0][i][k]);
        if (status) {
          if (i < bad_bin) {
            bad_bin = i;
          }
          break;
        }
      }
      if (i >= bad_bin) {
        continue;
      }
      spline_coeffs_uniform(fine[0][i], nzbins_fine, dz_fine, fine[1][i]);
    }
    if (bad_bin <= ntomo) {
      log_fatal(
          "failed to interpolate the clustering redshift distribution in row %d",
          bad_bin);
      exit(1);
    }
    cache[0] = redshift.random_clustering;
    // same packed encoding as the rebuild condition above
    cache[1] = (uint64_t)
      (1 + (Ntable.photoz_interpolation_type >= 2
        ? 2 : Ntable.photoz_interpolation_type)
                             + 8*Ntable.photoz_zmid_convention);
    cache[2] = (uint64_t) Ntable.nz_fine_sampling_factor;
    cache[3] = (uint64_t) redshift.clustering_nbin;
    cache[4] = Ntable.random;
    cache[5] = (uint64_t) Ntable.clustering_nzbins;
  }

  // --- 5. EVALUATE THE PREPARED CURVE AT A PHOTO-Z-SHIFTED REDSHIFT ---
  // Everything above belongs to preparation. This part runs at each
  // quadrature point and only reads the completed tables.
  if (nj < 0 || nj > ntomo - 1) {
    log_fatal("nj = %d bin outside range (max = %d)", nj, ntomo);
    exit(1);
  }

  // Undo the shift and stretch to query the unmodified stored curve.
  // The final division by stretch below is the Jacobian: widening dz
  // requires lowering the density by the same factor to preserve n(z) dz.
  const double stretch = fiducial ? 1.0
      : nuisance.photoz[PHOTOZ_LENS][PHOTOZ_STRETCH][nj];
  if (!isfinite(stretch) || stretch <= 0.0) {
    log_fatal("Invalid lens photo-z stretch");
    exit(1);
  }
  if (!fiducial) {
    const double mean = redshift.clustering_zdist_z[ZDIST_MEAN][nj];
    zz = (zz - nuisance.photoz[PHOTOZ_LENS][PHOTOZ_SHIFT][nj] - mean)
        / stretch + mean;
  }

  // -----------------------------------------------------------------------
  // Hot-path cubic spline evaluation on the uniform fine grid.
  //
  // Direct-index lookup: the uniform spacing turns the interval search
  // into one multiply (no binary search, no accelerator):
  //
  //   r     = fractional grid index (floating point)
  //   index = integer part -> left node of the bracketing interval
  //   delx  = (r - index) * dx -> offset from that node, in z
  //
  // On interval [z_i, z_i + dx] the house spline (spline_coeffs_uniform)
  // is the cubic
  //
  //   S(z_i + delx) = y_i + b delx + c_i delx^2 + d delx^3
  //
  // where c = fine[1][..] is the coefficient array the tridiagonal
  // solve in the rebuild produced: the spline's second derivative / 2,
  // with natural boundaries c_0 = c_{n-1} = 0.
  //
  // The other two coefficients follow from two conditions:
  //
  //   S'' runs linearly from 2 c_i to 2 c_{i+1}
  //     -> d = (c_{i+1} - c_i) / (3 dx)
  //
  //   S(z_{i+1}) = y_{i+1}, interpolate the right node
  //     -> b = (y_{i+1} - y_i)/dx - dx (c_{i+1} + 2 c_i)/3
  //
  // The polynomial is evaluated in Horner form. The final division by
  // nuisance.photoz[PHOTOZ_LENS][PHOTOZ_STRETCH][nj] applies the
  // inverse stretch to the density so that its integral is unchanged.
  // -----------------------------------------------------------------------
  // out-of-support test; the upper bound rebuilds the grid edge:
  // zmin_fine + (nzbins_fine - 1)*dz_fine = zmax_fine
  if (zz <= zmin_fine ||
      zz >= zmin_fine + (nzbins_fine - 1) / inv_dz_fine) {
    return 0.0;
  }
  const double r = (zz - zmin_fine) * inv_dz_fine;
  const int index = (int) fmin(r, nzbins_fine - 2);
  const double dx = 1.0 / inv_dz_fine;
  const double delx = (r - index) * dx;
  const double dy = fine[0][nj+1][index+1] - fine[0][nj+1][index];
  const double c_i = fine[1][nj+1][index];
  const double c_i1 = fine[1][nj+1][index+1];
  const double b = (dy * inv_dz_fine) - dx * (c_i1 + 2.0 * c_i) / 3.0;
  const double d = (c_i1 - c_i) / (3.0 * dx);
  double res = fine[0][nj+1][index] + delx * (b + delx * (c_i + delx * d));
  res = res / stretch;
  return res;
}

// ---------------------------------------------------------------------------
// Apply current shifts and stretches only after the pivot is available.
// The pivot itself is integrated through lens_photoz_value(..., 1), so
// no global nuisance values are changed during the quadrature.
// ---------------------------------------------------------------------------
double nz_lens_photoz(double zz, int nj)
{
  refresh_lens_means();
  return lens_photoz_value(zz, nj, 0);
}

// ---------------------------------------------------------------------------
// Integrand for the mean lens redshift: z * n_j(z).
//
// GSL quadrature callback used by zmean_all, with n_j = nz_lens_photoz.
//
// Returns:
//   z * nz_lens_photoz(z, bin).
// ---------------------------------------------------------------------------
double int_for_zmean(
    double z,     // redshift
    void* params  // double[1]; params[0] = lens bin index (cast to double)
  )
{
  double* ar = (double*) params;
  const int ni = (int) ar[0];
  
  if (ni < 0 || ni > redshift.clustering_nbin - 1)
  {
    log_fatal("invalid bin input ni = %d", ni);
    exit(1);
  } 
  return z * nz_lens_photoz(z, ni);
}

// ---------------------------------------------------------------------------
// Normalization integrand for the mean lens redshift: n_j(z).
//
// GSL quadrature callback used by zmean_all to compute the denominator
// int n_j(z) dz, with n_j = nz_lens_photoz.
//
// Returns:
//   nz_lens_photoz(z, bin).
// ---------------------------------------------------------------------------
double norm_for_zmean(
    double z,     // redshift
    void* params  // double[1]; params[0] = lens bin index (cast to double)
  )
{
  double* ar = (double*) params;
  const int ni = (int) ar[0];
  
  if (ni < 0 || ni > redshift.clustering_nbin - 1)
  {
    log_fatal("invalid bin input ni = %d", ni);
    exit(1);
  } 
  return nz_lens_photoz(z, ni);
}

// ---------------------------------------------------------------------------
// The two integrands for the unshifted lens mean use the same
// reconstructed curve as nz_lens_photoz, without its nuisance transform.
// ---------------------------------------------------------------------------
static double fiducial_lens_density(double z, void* params)
{
  return lens_photoz_value(z, (int) *(double*) params, 1);
}

static double fiducial_lens_moment(double z, void* params)
{
  return z * fiducial_lens_density(z, params);
}

// A shifted or stretched sample can lose probability at an integration
// boundary. Integrate the numerator and the norm over the same interval.
static void integrate_lens_means(
    double* out,       // mean true redshift of each lens bin
    const double* clipped_hi // NULL for pivots, otherwise upper edges
  )
{
  const int fiducial = NULL == clipped_hi;
  const int hdi = abs(Ntable.high_def_integration);
  // Refine the moment rule up to the shared maximum. Sharper reconstructed
  // edges must be refinable here too. The lens mean is the stretch
  // pivot, so its integration error can move the entire distribution.
  const size_t szint = redshift_moment_gl_order(hdi);
  gsl_integration_glfixed_table* w = malloc_gslint_glfixed(szint);

  (void) lens_photoz_value(0., 0, 1); // warm before threading
  int bad_bin = redshift.clustering_nbin;
  #pragma omp parallel for schedule(static) reduction(min:bad_bin)
  for (int i=0; i<redshift.clustering_nbin; i++) {
    double ar[1] = {(double) i};
    gsl_function F;
    F.params = ar;

    // Unclipped bins already have their exact means, including the shift.
    if (!fiducial && 0.0 == clipped_hi[i]) {
      continue;
    }
    const double lo = fiducial ? redshift.clustering_zdist_z[RANGE_MIN][i] : 0.;
    const double hi = fiducial ? redshift.clustering_zdist_z[RANGE_MAX][i]
                               : clipped_hi[i];
    F.function = fiducial ? fiducial_lens_moment : int_for_zmean;
    const double num = gsl_integration_glfixed(&F, lo, hi, w);
    F.function = fiducial ? fiducial_lens_density : norm_for_zmean;
    const double den = gsl_integration_glfixed(&F, lo, hi, w);
    if (!(den > 0.0)) {
      if (!fiducial) {
        out[i] = NAN;
        continue;
      }
      if (i < bad_bin) {
        bad_bin = i;
      }
      continue;
    }
    out[i] = num/den;
  }
  if (bad_bin < redshift.clustering_nbin) {
    log_fatal("zmean denominator is non-positive (lens bin %d)", bad_bin);
    exit(1);
  }
  gsl_integration_glfixed_table_free(w);
}

// ---------------------------------------------------------------------------
// A change in the fine spline or the quadrature order can move the
// fiducial mean even when the original histogram did not change.
// Install all pivots together after the serial warm-up and parallel
// integrals have completed. Shifts and stretches never enter this key.
// ---------------------------------------------------------------------------
static void refresh_lens_means(void)
{
  static uint64_t cache[4];
  if (fdiff2(cache[0], Ntable.random) ||
      fdiff2(cache[1], redshift.random_clustering) ||
      cache[2] != (uint64_t) redshift.clustering_nbin ||
      cache[3] != (uint64_t) Ntable.clustering_nzbins) {
    require_serial_redshift_build("fiducial lens means");
    integrate_lens_means(redshift.clustering_zdist_z[ZDIST_MEAN], NULL);
    cache[0] = Ntable.random;
    cache[1] = redshift.random_clustering;
    cache[2] = (uint64_t) redshift.clustering_nbin;
    cache[3] = (uint64_t) Ntable.clustering_nzbins;
  }
}

// Compute means for the current nuisance values without replacing the
// fiducial means used to define the stretch.
void zmean_all(double* out)
{
  refresh_lens_means();
  double clipped_hi[MAX_SIZE_ARRAYS] = {0};
  int clipped = 0;
  for (int i=0; i<redshift.clustering_nbin; i++) {
    const double m = redshift.clustering_zdist_z[ZDIST_MEAN][i];
    const double dz = nuisance.photoz[PHOTOZ_LENS][PHOTOZ_SHIFT][i];
    const double s = nuisance.photoz[PHOTOZ_LENS][PHOTOZ_STRETCH][i];
    if (!isfinite(dz) || !isfinite(s) || !(s > 0.0)) {
      log_fatal("Invalid lens photo-z shift or stretch in bin %d", i);
      exit(1);
    }
    // Stretch about the fiducial mean preserves that mean. Only a shift
    // or stretch moving galaxies below z = 0 requires renormalization.
    out[i] = m + dz;
    if (m + s*(redshift.clustering_zdist_z[RANGE_MIN][i] - m) + dz < 0.) {
      const double hi =
          m + s*(redshift.clustering_zdist_z[RANGE_MAX][i] - m) + dz;
      if (!(hi > 0.) || !isfinite(hi)) {
        out[i] = NAN; // no physical interval, reported by the Python wrapper
        continue;
      }
      clipped_hi[i] = hi;
      clipped = 1;
    }
  }
  if (clipped) {
    integrate_lens_means(out, clipped_hi);
  }
}

// ---------------------------------------------------------------------------
// Fiducial lens mean with zero shift and unit stretch.
//
// Its users treat it as a fixed reference redshift of the bin:
//   - the pivot of the separable linear term of the non-Limber w_gg
//     (cosmo2D.c);
//   - the pivot of the evolving linear bias (bias.c);
//   - the lens redshift of the point-mass term (generic_interface.cpp);
//   - the redshift of the HOD (halo_model/halo.c);
//   - the center of the photo-z stretch (nz_lens_photoz).
//
// A fixed value makes every one of them a function of the parameters
// only, never of the order in which earlier calls moved the photo-z
// nuisance.
//
// Parameters:
//   ni - lens tomographic bin index (0 .. clustering_nbin-1)
//
// Returns:
//   the fiducial mean redshift of bin ni.
// ---------------------------------------------------------------------------
double zmean(const int ni)
{
  if (ni < 0 || ni > redshift.clustering_nbin - 1) {
    log_fatal("invalid bin input ni = %d", ni);
    exit(1);
  }
  refresh_lens_means();
  if (!(redshift.clustering_zdist_z[ZDIST_MEAN][ni] > 0.0)) {
    log_fatal("lens bin %d has no fiducial mean redshift (lens n(z) not "
              "loaded)", ni);
    exit(1);
  }
  return redshift.clustering_zdist_z[ZDIST_MEAN][ni];
}

// ---------------------------------------------------------------------------
// Lensing efficiency g(a) for source tomographic bin ni.
//
// PHYSICS:
//   The lensing convergence kernel W_kappa(a) for source bin j involves
//   the cumulative lensing efficiency: the integrated geometric weight of
//   all sources behind scale factor a. For a flat cosmology (f_K = chi)
//   it reads:
//
//     g(a) = int_{a_min}^{a} [n_j(z(a')) / a'^2]
//                           * [1 - chi(a)/chi(a')]  da'
//
//   where n_j = nz_source_photoz is the (normalized) source photometric
//   redshift distribution for bin j and the 1/a'^2 Jacobian converts
//   dz -> da. This is the same functional form as g_lens, but integrated
//   against the source distribution rather than the lens distribution.
//
//   It enters the convergence kernel W_kappa(a, j) = (3/2) Omega_m
//   (chi(a)/a) g(a, j) (W_kappa in radial_weights.c, distances in c/H0),
//   which enters every shear-related angular power spectrum (shear-shear,
//   galaxy-shear, CMB lensing x shear).
//
//   Splitting the geometric factor [1 - chi(a)/chi(a')] gives two
//   cumulative integrals:
//
//     P(a) = int_{a_min}^{a} n_j(z') / a'^2                da'
//     Q(a) = int_{a_min}^{a} n_j(z') / [chi(a') * a'^2]    da'
//
//   so that g(a) = P(a) - chi(a) * Q(a).
//
// NUMERICAL SCHEME:
//   Same fine/coarse two-grid scheme as g_lens:
//
//     Fine grid:   Na = x*(N_a - 1) + 1 points on [a_min, a_max]
//     Coarse grid: N_a points (every x-th fine point)
//     x = 60*(1 + |high_def_integration|)
//
//   Step 1: sample integrands on the fine grid (parallel over bins x
//   points):
//     Pint[j][i] = n_j(z(a_i)) / a_i^2
//     Qint[j][i] = Pint[j][i] / chi(a_i)
//
//   Step 2: cumulative trapezoidal integration on the fine grid (serial
//   within each bin). Every x-th fine step, subsample onto the coarse grid:
//     table[j][k] = P - chi(a_k) * Q
//
//   Step 3: at query time, linearly interpolate table[ni] at a.
//
// Cache invalidation:
//   Recomputes when any of these change:
//     - Ntable.random             (grid parameters: N_a, high_def_integration)
//     - cosmology.random          (chi(a) depends on cosmological parameters)
//     - nuisance.random_photoz_shear  (source photo-z nuisance shifts)
//     - redshift.random_shear         (source n(z) distribution)
//     - redshift.shear_nbin           (the bin count sizes the table)
//
// Parameters:
//   ainput - scale factor at which to evaluate the lensing efficiency
//   ni     - source tomographic bin index (0 .. shear_nbin - 1)
//
// Returns:
//   g(a, ni), linearly interpolated from the precomputed table.
//   Returns 0 if a <= a_min or a > 1 - dac (outside the tabulated range;
//   the body explains the cut at 1 - dac).
// ---------------------------------------------------------------------------
double g_tomo(
    double ainput, // scale factor at which to evaluate the lensing efficiency
    const int ni   // source tomographic bin index
  )
{
  static uint64_t cache[MAX_SIZE_ARRAYS]; 
  static double** table = NULL;
  static double** Pint = NULL; // P integrand samples on fine grid
  static double** Qint = NULL; // Q integrand samples on fine grid

  // x = fine trapezoid steps per coarse table cell (Na - 1 = x*(N_a - 1))
  const int x  = 60*(1 + abs(Ntable.high_def_integration));
  if (Ntable.N_a < 2 || Ntable.N_a - 1 > (INT_MAX-1)/x) {
    log_fatal("Invalid number of lensing-efficiency nodes");
    exit(1);
  }
  const int Na = x * (Ntable.N_a - 1) + 1;
  // The lookup must use the same interval as the last completed fill.
  static double amin, dac;
  // amax stops just short of a = 1 (today): chi(1) = 0 and the Q
  // integrand divides by chi(a')
  const double amax = 0.999999;

  // one row per source bin: cache[4] holds the bin count of the tables
  // The lookup table has N_a columns. The integrands have Na columns.
  const int rebuild = NULL == table || fdiff2(cache[0], Ntable.random) ||
      cache[4] != (uint64_t) redshift.shear_nbin ||
      cache[5] != (uint64_t) Ntable.N_a ||
      cache[6] != (uint64_t) Na;
  if (rebuild) {
    if (NULL != table) {
      free(table);
    }

    table = (double**) malloc2d(redshift.shear_nbin, Ntable.N_a);
    if (NULL != Pint) {
      free(Pint);
    }

    Pint = (double**) malloc2d(redshift.shear_nbin, Na);
    if (NULL != Qint) {
      free(Qint);
    }

    Qint = (double**) malloc2d(redshift.shear_nbin, Na);
  }
  if (rebuild ||
      fdiff2(cache[1], cosmology.random) ||
      fdiff2(cache[2], nuisance.random_photoz_shear) ||
      fdiff2(cache[3], redshift.random_shear))
  {
    // Akima sets the support while reconstructing the histogram.
    amin = 1.0 / (zmax_source_photoz() + 1.0);
    if (!(amin < amax)) {
      log_fatal("lensing-efficiency support needs amin < amax");
      exit(1);
    }
    dac = (amax - amin) / ((double) Ntable.N_a - 1.0);
    const double da = (amax - amin) / ((double) Na - 1.0); // fine

    // Step 1: one (bin, fine node) sample per iteration; collapse(2)
    // spreads the bins x points samples evenly over the threads. The
    // n(z) splines were warmed serially above, so the workers only read.
    int bad_node = Na;
    #pragma omp parallel for collapse(2) schedule(static) reduction(min:bad_node)
    for (int j=0; j<redshift.shear_nbin; j++) {
      for (int i=0; i<Na; i++) {
        const double a = amin + i*da;
        Pint[j][i] = nz_source_photoz(1./a-1., j) / (a * a);
        const double c = chi(amin + i*da);
        if (!(c > 0.0)) {
          if (i < bad_node) {
            bad_node = i;
          }
          continue;
        }
        Qint[j][i] = Pint[j][i] / c;
      }
    }

    if (bad_node < Na) {
      log_fatal(
          "nonpositive distance in shear efficiency at node %d", bad_node);
      exit(1);
    }

    // Step 2: one bin per iteration; each running trapezoid sum is
    // sequential in a, so the threads split the bins only.
    #pragma omp parallel for schedule(static)
    for (int j=0; j<redshift.shear_nbin; j++) {
      double P = 0.0;
      double Q = 0.0;
      // 1st point: 0 (P = Q = 0; the source n(z) support starts at amin)
      table[j][0] = 0.0;
      for (int i=1; i<Na; i++) {
        P += 0.5 * da * (Pint[j][i-1] + Pint[j][i]);
        Q += 0.5 * da * (Qint[j][i-1] + Qint[j][i]);
        // every x-th fine step lands on coarse node k; assemble the
        // kernel there from the running sums: g = P - chi * Q
        if (0 == i % x) {
          const int k = i / x;
          table[j][k] = P - chi(amin+i*da) * Q; // the lensing efficiency
        }
      }
    }

    cache[0] = Ntable.random;
    cache[1] = cosmology.random;
    cache[2] = nuisance.random_photoz_shear;
    cache[3] = redshift.random_shear;
    cache[4] = (uint64_t) redshift.shear_nbin;
    cache[5] = (uint64_t) Ntable.N_a;
    cache[6] = (uint64_t) Na;
  }

  if (ni < 0 || ni > redshift.shear_nbin - 1) {
    log_fatal("invalid bin input ni = %d", ni);
    exit(1);
  } 

  // Step 3. The table ends at amax = 0.999999, but the cut is at 1 - dac,
  // which lies 1e-6 above the second-to-last node: the whole last coarse
  // cell (z below about dac) returns 0, as does a > amax. The kernels
  // multiply g by f_K(chi(a)), which vanishes as a -> 1.
  return (ainput <= amin || ainput > amax || ainput > 1.0 - dac) ? 0.0 :
    interpol1d(table[ni], Ntable.N_a, amin, amax, dac, ainput);
}

// ---------------------------------------------------------------------------
// Integral of the squared lensing kernel for source tomographic bin ni.
//
// PHYSICS:
//   The integral of the *squared* lensing efficiency kernel over the
//   source distribution, here in its flat-cosmology (f_K = chi) form:
//
//     g2(a) = int_{a_min}^{a} [n_j(z(a')) / a'^2]
//                            * [1 - chi(a)/chi(a')]^2  da'
//
//   This is distinct from [g(a)]^2: g2 is the integral of the square,
//   not the square of the integral.
//
//   g(a) is the lensing weight of the matter at a, averaged over the
//   source galaxies of bin j, so [g(a)]^2 pairs two different source
//   galaxies, as every shear power spectrum does ([g_lens(a)]^2 likewise
//   pairs two magnified lens galaxies in the magnification
//   auto-correlations).
//
//   g2(a) averages the squared weight of a single source galaxy: the form
//   a term takes when both lensing factors belong to the same galaxy.
//   The source-pair projections use g_tomo; g2_tomo exposes the
//   single-source squared efficiency for diagnostics.
//
//   Expanding the squared kernel:
//
//     [1 - chi(a)/chi(a')]^2 = 1 - 2chi(a)/chi(a') + chi(a)^2/chi(a')^2
//
//   the integral splits into three cumulative pieces:
//
//     P(a) = int_{a_min}^{a} n_j(z') / a'^2                  da'
//     Q(a) = int_{a_min}^{a} n_j(z') / [chi(a') * a'^2]      da'
//     R(a) = int_{a_min}^{a} n_j(z') / [chi(a')^2 * a'^2]    da'
//
//   so that g2(a) = P(a) - 2chi(a)*Q(a) + chi(a)^2*R(a), with each
//   integral computable as a single running sum rather than a nested
//   quadrature.
//
// NUMERICAL SCHEME:
//   Same fine/coarse two-grid scheme as g_lens:
//
//     Fine grid:   Na = x*(N_a - 1) + 1 points on [a_min, a_max]
//     Coarse grid: N_a points (every x-th fine point)
//
//   Step 1: sample the three integrands on the fine grid:
//     Pint[j][i] = n_j(z(a_i)) / a_i^2
//     Qint[j][i] = Pint[j][i] / chi(a_i)
//     Rint[j][i] = Qint[j][i] / chi(a_i)
//
//   Step 2: cumulative trapezoidal integration. Every x-th fine step,
//   subsample onto the coarse grid:
//     table[j][k] = P - 2chi(a_k)*Q + chi(a_k)^2*R.
//
//   Step 3: at query time, linearly interpolate table[ni] at a.
//
// Cache invalidation:
//   Recomputes when any of these change:
//     - Ntable.random             (grid parameters)
//     - cosmology.random          (chi(a) depends on cosmology)
//     - nuisance.random_photoz_shear  (source photo-z shifts)
//     - redshift.random_shear         (source n(z) distribution)
//     - redshift.shear_nbin           (the bin count sizes the table)
//
// Parameters:
//   a  - scale factor at which to evaluate
//   ni - source tomographic bin index (0 .. shear_nbin - 1)
//
// Returns:
//   g2(a, ni), linearly interpolated from the precomputed table.
//   Returns 0 if a <= a_min or a > 1 - dac (outside the tabulated range;
//   the cut at 1 - dac is explained in g_tomo).
// ---------------------------------------------------------------------------
double g2_tomo(
    double a, // scale factor at which to evaluate
    int ni    // source tomographic bin index
  )
{
  static uint64_t cache[MAX_SIZE_ARRAYS];
  static double** table = NULL;
  static double** Pint  = NULL;  // P integrand on fine grid
  static double** Qint  = NULL;  // Q integrand on fine grid
  static double** Rint  = NULL;  // R integrand on fine grid

  // x = fine trapezoid steps per coarse table cell (Na - 1 = x*(N_a - 1))
  const int x = 60*(1 + abs(Ntable.high_def_integration));
  if (Ntable.N_a < 2 || Ntable.N_a - 1 > (INT_MAX-1)/x) {
    log_fatal("Invalid number of lensing-efficiency nodes");
    exit(1);
  }
  const int Na = x * (Ntable.N_a - 1) + 1;
  // The lookup must use the same interval as the last completed fill.
  static double amin, dac;
  // amax stops just short of a = 1 (today): chi(1) = 0 and the Q and R
  // integrands divide by chi(a')
  const double amax = 0.999999;

  // one row per source bin: cache[4] holds the bin count of the tables
  // The lookup table has N_a columns. The integrands have Na columns.
  const int rebuild = NULL == table || fdiff2(cache[0], Ntable.random) ||
      cache[4] != (uint64_t) redshift.shear_nbin ||
      cache[5] != (uint64_t) Ntable.N_a ||
      cache[6] != (uint64_t) Na;
  if (rebuild) {
    if (NULL != table) {
      free(table);
    }

    if (NULL != Pint) {
      free(Pint);
    }

    if (NULL != Qint) {
      free(Qint);
    }

    if (NULL != Rint) {
      free(Rint);
    }
    table = (double**) malloc2d(redshift.shear_nbin, Ntable.N_a);
    Pint  = (double**) malloc2d(redshift.shear_nbin, Na);
    Qint  = (double**) malloc2d(redshift.shear_nbin, Na);
    Rint  = (double**) malloc2d(redshift.shear_nbin, Na);
  }

  if (rebuild ||
      fdiff2(cache[1], cosmology.random) ||
      fdiff2(cache[2], nuisance.random_photoz_shear) ||
      fdiff2(cache[3], redshift.random_shear))
  {
    // Akima sets the support while reconstructing the histogram.
    amin = 1.0 / (zmax_source_photoz() + 1.0);
    if (!(amin < amax)) {
      log_fatal("lensing-efficiency support needs amin < amax");
      exit(1);
    }
    dac = (amax - amin) / ((double) Ntable.N_a - 1.0);
    const double da = (amax - amin) / ((double) Na - 1.0); // fine


    // chi at every fine node, serially; Q and R both divide by it
    double* chia = (double*) malloc1d(Na);
    for (int i = 0; i < Na; i++) {
      const double c = chi(amin + i * da);
      if (!(c > 0.0)) {
        log_fatal("division by zero (chi = 0)");
        exit(1);
      }
      chia[i] = c;
    }

    // Step 1: one (bin, fine node) sample per iteration, spread evenly
    // over the threads by collapse(2); the workers only read chia and
    // the warmed n(z) splines.
    #pragma omp parallel for collapse(2) schedule(static)
    for (int j = 0; j < redshift.shear_nbin; j++) {
      for (int i = 0; i < Na; i++) {
        const double ap = amin + i * da;
        const double z  = 1.0/ap - 1.0;
        Pint[j][i] = nz_source_photoz(z, j) / (ap * ap);
        Qint[j][i] = Pint[j][i] / chia[i];
        Rint[j][i] = Qint[j][i] / chia[i];
      }
    }

    // Step 2: one bin per iteration; the three running sums are serial in a.
    #pragma omp parallel for schedule(static)
    for (int j = 0; j < redshift.shear_nbin; j++) {
      double P = 0.0, Q = 0.0, R = 0.0;
      table[j][0] = 0.0;
      for (int i = 1; i < Na; i++) {
        P += 0.5 * da * (Pint[j][i-1] + Pint[j][i]);
        Q += 0.5 * da * (Qint[j][i-1] + Qint[j][i]);
        R += 0.5 * da * (Rint[j][i-1] + Rint[j][i]);
        if (0 == i % x) {
          const int k = i / x;
          const double c = chia[i];
          table[j][k] = P - 2.0*c*Q + c*c*R;
        }
      }
    }

    free(chia);

    cache[0] = Ntable.random;
    cache[1] = cosmology.random;
    cache[2] = nuisance.random_photoz_shear;
    cache[3] = redshift.random_shear;
    cache[4] = (uint64_t) redshift.shear_nbin;
    cache[5] = (uint64_t) Ntable.N_a;
    cache[6] = (uint64_t) Na;
  }

  if (ni < 0 || ni > redshift.shear_nbin - 1) {
    log_fatal("invalid bin input ni = %d", ni);
    exit(1);
  }
  // Step 3, with the cut at 1 - dac of g_tomo
  return (a <= amin || a > amax || a > 1.0 - dac) ? 0.0 :
    interpol1d(table[ni], Ntable.N_a, amin, amax, dac, a);
}

// ---------------------------------------------------------------------------
// Bin-averaged lensing efficiency g(a) for lens tomographic bin ni.
//
// PHYSICS:
//   Lensing magnification of the lens sample: the matter at scale factor
//   a magnifies the lens galaxies of bin j that lie behind it (a' < a).
//
//   The magnification kernel W_mag (radial_weights.c) weights that matter
//   by the lensing efficiency of the lens galaxies themselves, treated as
//   sources; for a flat cosmology (f_K = chi):
//
//     g(a) = int_{a_min}^{a} [n_j(z(a')) / a'^2]
//                           * [1 - chi(a)/chi(a')] da'
//
//   where n_j = nz_lens_photoz is the (normalized) photometric redshift
//   distribution for lens bin j, and the 1/a'^2 Jacobian converts
//   dz -> da.
//
//   The geometric factor [1 - chi(a)/chi(a')] = [chi(a') - chi(a)] /
//   chi(a') is the standard lensing efficiency: it vanishes when the
//   deflecting matter sits at the same distance as the galaxy
//   (chi = chi') and grows as the matter moves closer to the observer
//   relative to the galaxy.
//
//   Rather than evaluating the full expression directly, the code splits
//   the kernel into two simpler cumulative integrals:
//
//     P(a) = int_{a_min}^{a} n_j(z') / a'^2                da'
//     Q(a) = int_{a_min}^{a} n_j(z') / [chi(a') * a'^2]    da'
//
//   so that g(a) = P(a) - chi(a) * Q(a). This avoids recomputing the full
//   double integral for each query point a.
//
// NUMERICAL SCHEME:
//   Two nested grids are used:
//
//     Fine grid:   Na = x*(N_a - 1) + 1 points on [a_min, a_max]
//                  spacing da = (a_max - a_min) / (Na - 1)
//                  x = 60*(1 + |high_def_integration|), so x in {60, 120, ...}
//
//     Coarse grid: N_a points on [a_min, a_max]
//                  spacing dac = (a_max - a_min) / (N_a - 1)
//                  every x-th fine point maps to a coarse grid point
//
//   Step 1: sample integrands on the fine grid (parallelized over bins x
//   points):
//     Pint[j][i] = n_j(z(a_i)) / a_i^2
//     Qint[j][i] = Pint[j][i] / chi(a_i)
//
//   Step 2: cumulative trapezoidal integration on the fine grid.
//     P and Q start at zero. Every x-th fine step, the running sums are
//     subsampled onto the coarse grid: table[j][k] = P - chi(a_k) * Q.
//     This gives the accuracy of fine-grid trapezoidal integration with
//     the memory footprint and lookup speed of the coarse grid.
//
// Step 3: at query time, linearly interpolate table[ni] at the requested a.
//
// Cache invalidation:
//   Recomputes when any of these change:
//     - Ntable.random          (grid parameters: N_a, high_def_integration)
//     - cosmology.random       (chi(a) depends on cosmological parameters)
//     - nuisance.random_photoz_clustering  (photo-z nuisance shifts)
//     - redshift.random_clustering         (lens n(z) distribution)
//     - redshift.clustering_nbin           (the bin count sizes the table)
//
// Parameters:
//   a  - scale factor at which to evaluate the lensing efficiency
//   ni - lens tomographic bin index (0 .. clustering_nbin - 1)
//
// Returns:
//   g(a, ni), linearly interpolated from the precomputed table.
//   Returns 0 if a < a_min or a > 1 - dac (outside the tabulated range;
//   the cut at 1 - dac is explained in g_tomo).
// ---------------------------------------------------------------------------
double g_lens(
    double a, // scale factor at which to evaluate the lensing efficiency
    int ni    // lens tomographic bin index
  )
{
  static uint64_t cache[MAX_SIZE_ARRAYS];
  static double** table = NULL;
  static double** Pint  = NULL; // P integrand samples on fine grid
  static double** Qint  = NULL; // Q integrand samples on fine grid

  // x = fine trapezoid steps per coarse table cell (Na - 1 = x*(N_a - 1))
  const int x = 60*(1 + abs(Ntable.high_def_integration));
  if (Ntable.N_a < 2 || Ntable.N_a - 1 > (INT_MAX-1)/x) {
    log_fatal("Invalid number of lensing-efficiency nodes");
    exit(1);
  }
  const int Na = x * (Ntable.N_a - 1) + 1;
  // The lookup must use the same interval as the last completed fill.
  static double amin, dac;
  // amax stops just short of a = 1 (today): chi(1) = 0 and the Q
  // integrand divides by chi(a')
  const double amax = 0.999999;

  // one row per lens bin: cache[4] holds the bin count of the tables
  // The lookup table has N_a columns. The integrands have Na columns.
  const int rebuild = NULL == table || fdiff2(cache[0], Ntable.random) ||
      cache[4] != (uint64_t) redshift.clustering_nbin ||
      cache[5] != (uint64_t) Ntable.N_a ||
      cache[6] != (uint64_t) Na;
  if (rebuild) {
    if (NULL != table) {
      free(table);
    }

    if (NULL != Pint) {
      free(Pint);
    }

    if (NULL != Qint) {
      free(Qint);
    }
    table = (double**) malloc2d(redshift.clustering_nbin, Ntable.N_a);
    Pint  = (double**) malloc2d(redshift.clustering_nbin, Na);
    Qint  = (double**) malloc2d(redshift.clustering_nbin, Na);
  }

  if (rebuild ||
      fdiff2(cache[1], cosmology.random) ||
      fdiff2(cache[2], nuisance.random_photoz_clustering) ||
      fdiff2(cache[3], redshift.random_clustering))
  {
    // Akima sets the support while reconstructing the histogram.
    (void) nz_lens_photoz(0.0, 0);
    amin = 1.0 / (zmax_lens_photoz() + 1.0);
    if (!(amin < amax)) {
      log_fatal("lensing-efficiency support needs amin < amax");
      exit(1);
    }
    dac = (amax - amin) / ((double) Ntable.N_a - 1.0);
    const double da = (amax - amin) / ((double) Na - 1.0);

    // Step 1: one (bin, fine node) sample per iteration, spread evenly
    // over the threads by collapse(2); the lens n(z) splines were warmed
    // serially just above.
    int bad_node = Na;
    #pragma omp parallel for collapse(2) schedule(static) reduction(min:bad_node)
    for (int j = 0; j < redshift.clustering_nbin; j++) {
      for (int i = 0; i < Na; i++) {
        const double ap = amin + i * da;
        const double z  = 1.0/ap - 1.0;
        Pint[j][i] = nz_lens_photoz(z, j) / (ap * ap);
        const double c = chi(amin + i * da);
        if (!(c > 0.0)) {
          if (i < bad_node) {
            bad_node = i;
          }
          continue;
        }
        Qint[j][i] = Pint[j][i] / c;
      }
    }

    if (bad_node < Na) {
      log_fatal(
          "nonpositive distance in clustering efficiency at node %d", bad_node);
      exit(1);
    }

    // Step 2: one bin per iteration; the running sums are sequential in a.
    #pragma omp parallel for schedule(static)
    for (int j = 0; j < redshift.clustering_nbin; j++) {
      double P = 0.0;
      double Q = 0.0; 
      table[j][0] = P - chi(amin) * Q; // 1st point: 0 (P = Q = 0; the lens
                                       // n(z) support starts at amin)
      for (int i = 1; i < Na; i++) {
        P += 0.5 * da * (Pint[j][i-1] + Pint[j][i]);
        Q += 0.5 * da * (Qint[j][i-1] + Qint[j][i]);
        if (0 == i % x) {
          const int k = i / x;
          table[j][k] = P - chi(amin + i * da) * Q;
        }
      }
    }

    cache[0] = Ntable.random;
    cache[1] = cosmology.random;
    cache[2] = nuisance.random_photoz_clustering;
    cache[3] = redshift.random_clustering;
    cache[4] = (uint64_t) redshift.clustering_nbin;
    cache[5] = (uint64_t) Ntable.N_a;
    cache[6] = (uint64_t) Na;
  }

  if (ni < 0 || ni > redshift.clustering_nbin - 1) {
    log_fatal("invalid bin input ni = %d", ni);
    exit(1);
  }

  // Step 3, with the cut at 1 - dac of g_tomo
  return (a <= amin || a > amax || a > 1.0 - dac) ? 0.0 :
    interpol1d(table[ni], Ntable.N_a, amin, amax, dac, a);
}
