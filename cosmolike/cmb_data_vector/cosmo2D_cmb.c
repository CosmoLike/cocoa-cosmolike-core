#define _GNU_SOURCE
#include "cosmolike/cmb_data_vector/structs_cmb.h"
#include "cosmolike/cmb_data_vector/cosmo2D_cmb.h"
#include <complex.h>
#include <gsl/gsl_integration.h>
#include <gsl/gsl_math.h>
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdlib.h>
#include <limits.h>

#include "cosmolike/bias.h"
#include "cosmolike/basics.h"
#include "cosmolike/cosmo3D.h"
#include "cosmolike/cosmo2D.h"
#include "cosmolike/halo_model/halo.h"
#include "cosmolike/IA.h"
#include "cosmolike/pt_cfastpt.h"
#include "cosmolike/radial_weights.h"
#include "cosmolike/redshift_spline.h"
#include "cosmolike/structs.h"
#include "log.c/src/log.h"

#include "simde/x86/avx2.h"
#include "simde/x86/fma.h"

#include "cosmolike/cmb_data_vector/radial_weights_cmb.h"
#include "cosmolike/cmb_data_vector/redshift_spline_cmb.h"

// 1 adds the RSD term to the gk lens kernel. It is fixed at 0 (there is
// no runtime switch), so the RSD branch of C_gk_tomo_limber_work stays
// inactive and its rows hold W_RSD = 0 and mask = 1.
static int include_RSD_GK = 0; // 0 or 1

// Refuse a path that has no halo-model IA implementation: the ks
// spectra below carry the NLA term only, so with include_halo_IA = 1 this
// logs the caller's name and ends the process with exit(1).
static void halo_IA_unsupported(const char* where)
{
  if (1 == get_include_halo_IA()) {
    log_fatal("include_halo_IA = 1 is not implemented in %s", where);
    exit(1);
  }
}


// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// BASIC DEFINITIONS & DECLARATIONS
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------

// ----------------------------------------------------------------------------
// ARCHITECTURE MAP: how a CMB-lensing data-vector entry is computed.
//
// The probes are gk (galaxy density x CMB lensing convergence kappa), ks
// (kappa x shear) and kk (kappa auto). The CMB is a single source plane,
// so gk has one spectrum per lens bin, ks one per source bin and kk one.
//
// Real space, gk and ks (fill_cmb_blocks in
// cmb_data_vector/generic_interface_cmb.cpp calls these):
//
//   w_gk_tomo / w_ks_tomo
//     -> l = 1..LMIN_tab-1:      C_{gk,ks}_tomo_limber_nointerp_batch
//                                (exact quadrature per integer multipole)
//     -> l = LMIN_tab..LMAX-1:   C_{gk,ks}_tomo_limber builds the
//                                log-spaced C_l table (optionally: exact
//                                quadrature on a coarse grid -> cubic-
//                                spline upsampling onto the dense table)
//                                -> C_{gk,ks}_tomo_limber_fill reads the
//                                table at every integer l (SIMDe gather)
//     -> C_l times the CMB filter: beam_cmb(l), times w_pixel(l) when a
//        HEALPix window is loaded
//     -> Legendre sum over l = 1..LMAX-1 against the bin-averaged kernels
//        (legendre_sums, cosmo2D.c)
//
// Limber engines of gk and ks (one chain per probe):
//
//   C_{gk,ks}_tomo_limber_nointerp_ells
//     -> cosmo_nodes             (chi, D, H/H0, dchi/da at the
//                                Gauss-Legendre nodes, cosmo2D.c; ell
//                                independent, computed once per call:
//                                one node set per lens bin for gk, through
//                                create_cosmo_nodes_lens, one rule on the
//                                n(z) support and one on the magnification
//                                foreground; one per source bin for ks,
//                                through create_cosmo_nodes)
//     -> C_{gk,ks}_tomo_limber_work (precompute weights + kernels per node
//                                -> SIMD quadrature per (ell, bin))
//
// kk (read at multipoles in every data vector; no tomography):
//
//   C_kk_limber
//     -> one log-spaced C_l table, filled per ell by C_kk_limber_nointerp:
//        a scalar GSL fixed-order Gauss-Legendre quadrature of
//        int_for_C_kk_limber from today to z = 40, plus a closed
//        form for the matter behind it
//     -> the data vector reads C_kk at the like.ell centers or sums it
//        into band powers (generic_interface_cmb.cpp), with direct
//        C_kk_limber_nointerp calls for l <= LMIN_tab; no beam or pixel
//        window
//
// Scale cuts of ks: dC_ks_dlnk_tomo_limber_work (this file) feeds the
// response tables of cmb_data_vector/cosmo2D_scuts_cmb.c.
//
// There is no non-Limber path: w_gk_tomo and w_ks_tomo exit when limber = 0.
// ----------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// CMB beam transfer function (Gaussian approximation).
//
// Models the smoothing of the CMB convergence map by the instrument beam
// as a Gaussian in harmonic space:
//   B_l = exp(-l*(l+1)*sigma^2)
// where sigma = FWHM / sqrt(16*ln(2)) converts the beam full-width at
// half-maximum to the Gaussian width parameter.
//
// Where the sqrt(16 ln 2) comes from: a real-space Gaussian beam
// exp(-theta^2/(2 sigma_b^2)) falls to half its peak at theta = FWHM/2,
//   exp(-(FWHM/2)^2 / (2 sigma_b^2)) = 1/2  ->  sigma_b = FWHM/sqrt(8 ln 2),
// and its harmonic transform is B_l = exp(-l(l+1) sigma_b^2 / 2). The
// code folds that 1/2 into the width: sigma^2 = sigma_b^2/2, i.e.
// sigma = FWHM/sqrt(16 ln 2).
//
// cmb.fwhm is in rad; FWHM = 0 gives B_l = 1 (no smoothing), and the
// range may start at l = 0 (the monopole).
//
// Parameters:
//   l - multipole moment
//
// Returns:
//   B_l for l inside [cmb.lk_wxk[RANGE_MIN], cmb.lk_wxk[RANGE_MAX]], the
//   multipole range of the real-space CMB-lensing cross-correlation sums
//   (gk, ks); 0 outside it
// ---------------------------------------------------------------------------
double beam_cmb(
    const int l  // multipole moment
  )
{
  const double sigma_beam = cmb.fwhm/sqrt(16.0*log(2.0));
  return ((l<cmb.lk_wxk[RANGE_MIN]) || (l>cmb.lk_wxk[RANGE_MAX])) ?
    0.0 : exp(-l*(l+1.0)*sigma_beam*sigma_beam);
}


// ---------------------------------------------------------------------------
// HEALPix pixel window function.
//
// Returns the precomputed HEALPix pixel window function at multipole l,
// which accounts for the finite pixel size of the CMB convergence map.
// The window function is loaded at initialization into cmb.healpixwin[]
// with cmb.healpixwin_ncls entries (typically lmax+1).
//
// Parameters:
//   l - multipole moment
//
// Returns:
//   cmb.healpixwin[l] for 0 <= l < cmb.healpixwin_ncls; 0 for negative l
//   and beyond the precomputed range. Exits (log_fatal) when no window
//   is loaded (cmb.healpixwin_ncls <= 0).
// ---------------------------------------------------------------------------
double w_pixel(
    const int l  // multipole moment
  )
{
  if (cmb.healpixwin_ncls <= 0) {
    log_fatal("cmb.healpixwin_ncls not initialized");
    exit(1);
  }
  return (l >= 0 && l < cmb.healpixwin_ncls) ?
    cmb.healpixwin[l] : 0.0;
}


// ---------------------------------------------------------------------------
// Galaxy-CMB lensing real-space two-point correlation function with
// bin-averaged Hankel transform.
//
// Computes the cross-correlation between the galaxy density field and the
// CMB convergence map by summing C_l^gk against a bin-averaged Legendre
// polynomial kernel (same kernel as w_gg - spin-0 x spin-0):
//
//   w_gk(theta_i) = sum_l Pl(i,l) * C_l^gk
//
// The C_l array is filled in two stages:
//   1. Low-ell (l = 1..LMIN_tab-1): batch quadrature via
//      C_gk_tomo_limber_nointerp_batch
//   2. High-ell (l = LMIN_tab..LMAX-1): interpolation of the cached
//      log-spaced table via C_gk_tomo_limber_fill (SIMDe gather)
// and then multiplied by the CMB filter cmbf[l] = beam_cmb(l), times
// w_pixel(l) when cmb.healpixwin_ncls > 0.
//
// No intrinsic alignment contribution: neither field is a galaxy shape
// (galaxy density x CMB convergence). One lens bin index only (no source
// bin - the CMB is a single source plane).
//
// Cache invalidation:
// - recomputes when cosmology, clustering photo-z, clustering redshift
//   distribution, Ntable, galaxy bias, the source n(z) (with
//   magnification it sets the lens range), the CMB configuration
//   (cmb.random), the gk quadrature factor or level, or the number of
//   lens bins changes
// - a new bin count or Ntable also reallocates the tables
// - the filter cmbf is refilled on every recompute
//
// Parameters:
//   nt     - angular bin index (0..Ntable.Ntheta-1)
//   ni     - lens redshift bin
//   limber - 1 for full Limber (only supported option; 0 exits with error)
//
// Returns:
//   w_gk(theta_nt) for lens bin ni
// ---------------------------------------------------------------------------
double w_gk_tomo(
    const int nt,     // angular bin index (0..Ntheta-1)
    const int ni,     // lens redshift bin
    const int limber  // 1 = Limber (required), 0 = not implemented
  )
{
  // Validation: the gk spectrum has no galaxy selection term and no HOD,
  // and the multipole grid must be usable:
  //   - LMAX > LMIN_tab: a nonempty table range;
  //   - LMAX < INT_MAX: the arrays of LMAX + 1 entries and the loops up
  //     to l = LMAX stay in int range;
  //   - two or more dense nodes: the log-l spacing divides by N_ell - 1.
  selection_unsupported("w_gk_tomo");
  if (get_include_HOD_GX()) {
    log_fatal("HOD not implemented in gk");
    exit(1);
  }
  if (Ntable.LMAX <= Ntable.LMIN_tab || Ntable.LMAX >= INT_MAX ||
      Ntable.N_ell[NODES_DENSE] < 2) {
    log_fatal("invalid CMB multipole grid (LMAX = %d)", Ntable.LMAX);
    exit(1);
  }
  static double** Pl = NULL;
  static double* w_vec = NULL;
  static double** Cl = NULL;
  static double* cmbf = NULL; // CMB filter
  static double* lnell = NULL;
  static uint64_t cache[MAX_SIZE_ARRAYS];
  // The probe multiplier and integration level jointly set the node count.
  static double cached_boost = NAN;
  static int cached_hdi = INT_MIN;

  if (1 != limber) {
    log_fatal("w_gk_tomo requires limber = 1");
    exit(1);
  }
  if (Ntable.Ntheta <= 0) {
    log_fatal("Ntable.Ntheta not initialized");
    exit(1);
  }

  const int NSIZE = redshift.clustering_nbin;
  if (NSIZE <= 0) {
    log_fatal("wgk requested but redshift.clustering_nbin = %d", NSIZE);
    exit(1);
  }

  if (NSIZE > INT_MAX/Ntable.Ntheta) {
    log_fatal("w_gk_tomo: bin by theta count exceeds int range");
    exit(1);
  }

  // one row per lens bin: cache[7] holds the bin count of the tables
  static int cached_ntheta = 0;
  static int cached_lmax = 0;
  const int rebuild = NULL == Pl ||
      cached_ntheta != Ntable.Ntheta ||
      cached_lmax != Ntable.LMAX ||
      NULL == w_vec ||
      NULL == Cl ||
      fdiff2(cache[3], Ntable.random) ||
      cache[7] != (uint64_t) NSIZE;
  if (rebuild) {
    cached_ntheta = Ntable.Ntheta;
    cached_lmax = Ntable.LMAX;
    if (NULL != Pl) {
      free(Pl);
    }
    Pl = (double**) malloc2d(Ntable.Ntheta, Ntable.LMAX);

    if (NULL != w_vec) {
      free(w_vec);
    }
    w_vec = calloc1d(NSIZE*Ntable.Ntheta);

    if (NULL != cmbf) {
      free(cmbf);
    }
    cmbf = (double*) malloc1d(Ntable.LMAX); // CMB filter

    if (NULL != lnell) {
      free(lnell);
    }
    lnell = (double*) malloc1d(Ntable.LMAX + 1);
    for (int l = 1; l <= Ntable.LMAX; l++) {
      lnell[l] = log((double) l);
    }

    double*** P_edges = (double***) malloc3d(2, Ntable.Ntheta, Ntable.LMAX+1);
    double** Pmin  = P_edges[0];
    double** Pmax  = P_edges[1];

    double xmin[Ntable.Ntheta];
    double xmax[Ntable.Ntheta];
    for (int i=0; i<Ntable.Ntheta; i++)
    { // Cocoa: do not thread (init of static variables inside set_bin_average)
      bin_avg r = set_bin_average(i,0);
      xmin[i] = r.xmin;
      xmax[i] = r.xmax;
    }

    #pragma omp parallel for collapse(2) schedule(static)
    for (int i=0; i<Ntable.Ntheta; i++) {
      for (int l=0; l<(Ntable.LMAX+1); l++) {
        bin_avg r = set_bin_average(i,l);
        Pmin[i][l] = r.Pmin;
        Pmax[i][l] = r.Pmax;
      }
    }

    const int lmin = 1;
    for (int i=0; i<Ntable.Ntheta; i++) {
      for (int l=0; l<lmin; l++) {
        Pl[i][l] = 0.0;
      }
    }
    // -----------------------------------------------------------------------
    // Bin-averaged Hankel transform kernel Pl for w_gk(theta)
    // (galaxy-CMB lensing).
    //
    // MOTIVATION:
    //   Galaxy density and CMB convergence are both spin-0 fields, so the
    //   cross-correlation function has the same Legendre expansion as
    //   galaxy clustering:
    //     w_gk(theta) = sum_l (2l+1)/(4*pi) * C_l^gk * P_l(cos(theta))
    //   where P_l(x) is the ordinary Legendre polynomial (spin-0 x spin-0,
    //   no 1/[l(l+1)] spin factor). Only the C_l summed against differs
    //   (C_l^gk instead of C_l^gg).
    //
    //   Bin-averaging over [theta_min, theta_max]:
    //
    //     Pbar(i,l) = 1/(xmin - xmax) * integral_{xmax}^{xmin} P_l(x) dx
    //
    //   with x = cos(theta), so xmin = cos(theta_min), xmax = cos(theta_max)
    //   (set_bin_average's convention: the min/max names track the theta
    //   edges, so xmin > xmax numerically).
    //
    // ANALYTIC BIN INTEGRATION:
    //   The Legendre recurrence relation gives a closed-form antiderivative:
    //
    //     integral P_l(x) dx = [P_{l+1}(x) - P_{l-1}(x)] / (2l+1)
    //
    //   The averaged polynomial is the difference at the two bin edges:
    //
    //     Pbar(i,l) = [ P_{l+1}(xmin) - P_{l+1}(xmax)
    //                   - P_{l-1}(xmin) + P_{l-1}(xmax) ]
    //                 / [(2l+1) * (xmin - xmax)]
    //
    //   The stored kernel also carries the (2l+1)/(4*pi) prefactor of the
    //   Legendre expansion, so the header sum w(theta_i) = sum_l Pl(i,l)
    //   * C_l needs no further factor:
    //
    //     Pl(i,l) = (2l+1)/(4*pi) * Pbar(i,l)
    //             = [ P_{l+1}(xmin) - P_{l+1}(xmax)
    //                 - P_{l-1}(xmin) + P_{l-1}(xmax) ]
    //               / [4*pi * (xmin - xmax)]
    //
    //   The (2l+1) from the antiderivative cancels against the expansion
    //   prefactor, leaving just 1/(4*pi) as the overall normalization.
    //
    // NOTATION:
    //   Pmin[i][l] = P_l(xmin[i])       Pmax[i][l] = P_l(xmax[i])
    //   xmin[i] = cos(theta_min)        xmax[i] = cos(theta_max)
    //   (xmin - xmax) in denominator = bin width in cos(theta), positive
    // -----------------------------------------------------------------------
    #pragma omp parallel for collapse(2) schedule(static)
    for (int i=0; i<Ntable.Ntheta; i++) {
      for (int l=lmin; l<Ntable.LMAX; l++) {
        const double tmp = (1.0/(xmin[i] - xmax[i]))*(1.0 / (4.0 * M_PI));
        Pl[i][l] = tmp*(Pmin[i][l + 1] - Pmax[i][l + 1] -
                        Pmin[i][l - 1] + Pmax[i][l - 1]);
      }
    }
    free(P_edges);

    if (NULL != Cl) {
      free(Cl);
    }
    Cl = (double**) malloc2d(NSIZE, Ntable.LMAX);
  }

  if (rebuild || fdiff2(cache[0], cosmology.random) ||
      cached_boost != cmb.integration_accuracy_gk ||
      cached_hdi != Ntable.high_def_integration ||
      fdiff2(cache[1], nuisance.random_photoz_clustering) ||
      fdiff2(cache[2], redshift.random_clustering) ||
      fdiff2(cache[3], Ntable.random) ||
      fdiff2(cache[4], nuisance.random_galaxy_bias) ||
      fdiff2(cache[5], cmb.random) ||
      // redshift.random_shear: with magnification bias on, amax_lens
      // (redshift_spline.c) ends the lens range at the source z_min,
      // so a new source n(z) alone moves these integrals
      fdiff2(cache[6], redshift.random_shear) ||
      cache[7] != (uint64_t) NSIZE)
  {
    #pragma omp parallel for schedule(static)
    for (int l=0; l<Ntable.LMAX; l++) {
      double filter_val = beam_cmb(l);
      if (cmb.healpixwin_ncls > 0) {
        filter_val *= w_pixel(l);
      }
      cmbf[l] = filter_val;
    }
    const int lmin = 1;
    for (int i=0; i<NSIZE; i++) {
      for (int l=0; l<lmin; l++) {
        Cl[i][l] = 0.0;
      }
    }
    // Initialize static tables before the parallel loop. When LMIN_tab
    // is at or below one, the low-ell batch has no interval to fill.
    const int l_table_min = Ntable.LMIN_tab > 1 ? Ntable.LMIN_tab : 1;
    (void) C_gk_tomo_limber((double) l_table_min + 1, 0);
    if (l_table_min > lmin) {
      C_gk_tomo_limber_nointerp_batch(lmin, l_table_min, NSIZE, Cl);
    }
    #pragma omp parallel for schedule(static)
    for (int nz=0; nz<NSIZE; nz++) {
      C_gk_tomo_limber_fill(nz, l_table_min, Ntable.LMAX, lnell, Cl[nz]);
    }
    #pragma omp parallel for collapse(2) schedule(static)
    for (int nz=0; nz<NSIZE; nz++) {
      for (int l=lmin; l<Ntable.LMAX; l++) {
        Cl[nz][l] *= cmbf[l]; // multiply by CMB beam filter
      }
    }
    legendre_sums(NSIZE, Ntable.Ntheta, lmin, Ntable.LMAX, Pl, Cl, w_vec);
    cache[0] = cosmology.random;
    cached_boost = cmb.integration_accuracy_gk;
    cached_hdi = Ntable.high_def_integration;
    cache[1] = nuisance.random_photoz_clustering;
    cache[2] = redshift.random_clustering;
    cache[3] = Ntable.random;
    cache[4] = nuisance.random_galaxy_bias;
    cache[5] = cmb.random;
    cache[6] = redshift.random_shear;
    cache[7] = (uint64_t) NSIZE;
  }
  if (ni < 0 || ni > redshift.clustering_nbin-1) {
    log_fatal("error in selecting bin number ni = %d (max %d)",
              ni, redshift.clustering_nbin);
    exit(1);
  }
  if (nt < 0 || nt > Ntable.Ntheta - 1) {
    log_fatal("error in selecting bin number nt = %d (max %d)",
              nt, Ntable.Ntheta);
    exit(1);
  }
  const int q = ni * Ntable.Ntheta + nt;
  if (q < 0 || q > NSIZE*Ntable.Ntheta - 1) {
    log_fatal("internal logic error in selecting bin number");
    exit(1);
  }
  return w_vec[q];
}


// ---------------------------------------------------------------------------
// CMB lensing-shear real-space two-point correlation function with
// bin-averaged Hankel transform.
//
// Computes the cross-correlation between the CMB convergence map and the
// shear field by summing C_l^ks against a bin-averaged Legendre polynomial
// kernel (same spin-2 kernel as gamma_t):
//
//   w_ks(theta_i) = sum_l Pl(i,l) * C_l^ks
//
// The C_l array is filled in two stages:
//   1. Low-ell (l = 1..LMIN_tab-1): batch quadrature via
//      C_ks_tomo_limber_nointerp_batch
//   2. High-ell (l = LMIN_tab..LMAX-1): interpolation of the cached
//      log-spaced table via C_ks_tomo_limber_fill (SIMDe gather)
// and then multiplied by the CMB filter cmbf[l] = beam_cmb(l), times
// w_pixel(l) when cmb.healpixwin_ncls > 0.
//
// Includes the NLA intrinsic alignment contribution (C1 * W_source x
// W_k_cmb). One source bin index only (the CMB is a single source plane).
//
// Cache invalidation:
// - recomputes when cosmology, shear photo-z, IA, shear redshift
//   distribution, Ntable, the CMB configuration (cmb.random), or the
//   ks quadrature factor or level, or the number of source bins changes
// - a new bin count or Ntable also reallocates the tables
// - the filter cmbf is refilled on every recompute
//
// Parameters:
//   nt     - angular bin index (0..Ntable.Ntheta-1)
//   ni     - source redshift bin
//   limber - 1 for full Limber (only supported option; 0 exits with error)
//
// Returns:
//   w_ks(theta_nt) for source bin ni
// ---------------------------------------------------------------------------
double w_ks_tomo(
    const int nt,     // angular bin index (0..Ntheta-1)
    const int ni,     // source redshift bin
    const int limber  // 1 = Limber (required), 0 = not implemented
  )
{
  // Validation: no halo-model IA term in ks (the NLA term is included),
  // and a usable multipole grid (the three conditions of w_gk_tomo).
  halo_IA_unsupported("w_ks_tomo");
  if (Ntable.LMAX <= Ntable.LMIN_tab || Ntable.LMAX >= INT_MAX ||
      Ntable.N_ell[NODES_DENSE] < 2) {
    log_fatal("invalid CMB multipole grid (LMAX = %d)", Ntable.LMAX);
    exit(1);
  }
  static double** Pl = NULL;
  static double* w_vec = NULL;
  static double** Cl = NULL;
  static double* cmbf = NULL; // CMB filter
  static double* lnell = NULL;
  static uint64_t cache[MAX_SIZE_ARRAYS];
  // The probe multiplier and integration level jointly set the node count.
  static double cached_boost = NAN;
  static int cached_hdi = INT_MIN;

  if (1 != limber) {
    log_fatal("w_ks_tomo requires limber = 1");
    exit(1);
  }
  if (Ntable.Ntheta <= 0) {
    log_fatal("Ntable.Ntheta not initialized");
    exit(1);
  }

  const int NSIZE = redshift.shear_nbin;
  if (NSIZE <= 0) {
    log_fatal("wks requested but redshift.shear_nbin = %d", NSIZE);
    exit(1);
  }

  if (NSIZE > INT_MAX/Ntable.Ntheta) {
    log_fatal("w_ks_tomo: bin by theta count exceeds int range");
    exit(1);
  }

  // one row per source bin: cache[6] holds the bin count of the tables
  static int cached_ntheta = 0;
  static int cached_lmax = 0;
  const int rebuild = NULL == Pl ||
      cached_ntheta != Ntable.Ntheta ||
      cached_lmax != Ntable.LMAX ||
      NULL == w_vec ||
      NULL == Cl ||
      fdiff2(cache[4], Ntable.random) ||
      cache[6] != (uint64_t) NSIZE;
  if (rebuild) {
    cached_ntheta = Ntable.Ntheta;
    cached_lmax = Ntable.LMAX;
    if (NULL != Pl) {
      free(Pl);
    }
    Pl = (double**) malloc2d(Ntable.Ntheta, Ntable.LMAX);

    if (NULL != w_vec) {
      free(w_vec);
    }
    w_vec = calloc1d(NSIZE*Ntable.Ntheta);

    if (NULL != cmbf) {
      free(cmbf);
    }
    cmbf = (double*) malloc1d(Ntable.LMAX); // CMB filter

    if (NULL != lnell) {
      free(lnell);
    }
    lnell = (double*) malloc1d(Ntable.LMAX + 1);
    for (int l = 1; l <= Ntable.LMAX; l++) {
      lnell[l] = log((double) l);
    }

    double*** P_edges = (double***) malloc3d(2, Ntable.Ntheta, Ntable.LMAX + 1);
    double** Pmin  = P_edges[0];
    double** Pmax  = P_edges[1];

    double xmin[Ntable.Ntheta];
    double xmax[Ntable.Ntheta];
    for (int i=0; i<Ntable.Ntheta; i++)
    { // Cocoa: do not thread (init of static variables inside set_bin_average)
      bin_avg r = set_bin_average(i,0);
      xmin[i] = r.xmin;
      xmax[i] = r.xmax;
    }

    #pragma omp parallel for collapse(2) schedule(static)
    for (int i=0; i<Ntable.Ntheta; i++) {
      for (int l=0; l<(Ntable.LMAX+1); l++) {
        bin_avg r = set_bin_average(i,l);
        Pmin[i][l] = r.Pmin;
        Pmax[i][l] = r.Pmax;
      }
    }

    const int lmin = 1;
    for (int i=0; i<Ntable.Ntheta; i++) {
      for (int l=0; l<lmin; l++) {
        Pl[i][l] = 0.0;
      }
    }

    // -----------------------------------------------------------------------
    // Bin-averaged Hankel transform kernel Pl for w_ks(theta)
    // (CMB lensing-shear).
    //
    // MOTIVATION:
    //   The CMB convergence (spin-0) crossed with the shear field (spin-2)
    //   uses the same harmonic expansion as galaxy-shear gamma_t(theta):
    //     w_ks(theta) = sum_l (2l+1)/(4*pi*l*(l+1)) * C_l^ks
    //                   * P_l^2(cos(theta))
    //
    //   P_l^2(x) is the associated Legendre polynomial of degree l, order
    //   2; as in w_gammat_tomo (cosmo2D.c), this kernel is (2l+1)/(4pi)
    //   d^l_{20} times sqrt((l-1)(l+2)/[l(l+1)]).
    //
    //   The C_l^ks summed against it carries sqrt((l-1)l(l+1)(l+2))/
    //   (l+1/2)^2 on its source leg and l(l+1)/(l+1/2)^2 on its CMB leg
    //   (C_ks_tomo_limber_work): relative to the d^l_{20} sum, the code
    //   applies both shear factors.
    //
    //   Only the C_l summed against differs (C_l^ks instead of C_l^gs).
    //
    //   Bin-averaging the kernel over [theta_min, theta_max]:
    //
    //     Pl(i,l) = 1/(xmin - xmax) * integral_{xmax}^{xmin} kernel_l(x) dx
    //
    //   with x = cos(theta), so xmin = cos(theta_min), xmax = cos(theta_max)
    //   (set_bin_average's convention: the min/max names track the theta
    //   edges, so xmin > xmax numerically).
    //
    // ANALYTIC BIN INTEGRATION:
    //   Same kernel and antiderivative as w_gammat_tomo (cosmo2D.c; the
    //   derivation lives there: P_l^2 = (1-x^2) P_l'', reduced with
    //   Legendre's differential equation and integrated by parts):
    //
    //     integral P_l^2(x) dx = (l+2/(2l+1)) * P_{l-1}(x)
    //                          + (2-l) * x * P_l(x)
    //                          - 2/(2l+1) * P_{l+1}(x)
    //
    //   The bin-averaged kernel is the difference of these
    //   antiderivatives evaluated at the bin edges, divided by
    //   (xmin - xmax).
    //
    // NOTATION:
    //   Pmin[i][l] = P_l(xmin[i])       Pmax[i][l] = P_l(xmax[i])
    //   xmin[i] = cos(theta_min)        xmax[i] = cos(theta_max)
    //   (xmin - xmax) in denominator = bin width in cos(theta), positive
    //
    // PREFACTOR:
    //   (2l+1) / (4*pi*l*(l+1))
    //   = [(2l+1)/(4*pi)] * [1/(l*(l+1))]
    //     ~~~~~~~~~~~~~~~~   ~~~~~~~~~~~~~~
    //     Legendre norm       1/[l(l+1)] (see MOTIVATION)
    // -----------------------------------------------------------------------
    #pragma omp parallel for collapse(2) schedule(static)
    for (int i=0; i<Ntable.Ntheta; i++) {
      for (int l=lmin; l<Ntable.LMAX; l++) {
        Pl[i][l] = (2.*l+1)/(4.*M_PI*l*(l+1)*(xmin[i]-xmax[i]))
          *((l+2./(2*l+1.))*(Pmin[i][l-1]-Pmax[i][l-1])
          +(2-l)*(xmin[i]*Pmin[i][l]-xmax[i]*Pmax[i][l])
          -2./(2*l+1.)*(Pmin[i][l+1]-Pmax[i][l+1]));
      }
    }
    free(P_edges);
    if (NULL != Cl) {
      free(Cl);
    }
    Cl = (double**) malloc2d(NSIZE, Ntable.LMAX);
  }

  if (rebuild || fdiff2(cache[0], cosmology.random) ||
      cached_boost != cmb.integration_accuracy_ks ||
      cached_hdi != Ntable.high_def_integration ||
      fdiff2(cache[1], nuisance.random_photoz_shear) ||
      fdiff2(cache[2], nuisance.random_ia) ||
      fdiff2(cache[3], redshift.random_shear) ||
      fdiff2(cache[4], Ntable.random) ||
      fdiff2(cache[5], cmb.random) ||
      cache[6] != (uint64_t) NSIZE)
  {
    #pragma omp parallel for schedule(static)
    for (int l=0; l<Ntable.LMAX; l++) {
      double filter_val = beam_cmb(l);
      if (cmb.healpixwin_ncls > 0) {
        filter_val *= w_pixel(l);
      }
      cmbf[l] = filter_val;
    }
    const int lmin = 1;
    for (int i=0; i<NSIZE; i++) {
      for (int l=0; l<lmin; l++) {
        Cl[i][l] = 0.0;
      }
    }
    // Initialize static tables before the parallel loop. When LMIN_tab
    // is at or below one, the low-ell batch has no interval to fill.
    const int l_table_min = Ntable.LMIN_tab > 1 ? Ntable.LMIN_tab : 1;
    (void) C_ks_tomo_limber((double) l_table_min + 1, 0);
    if (l_table_min > lmin) {
      C_ks_tomo_limber_nointerp_batch(lmin, l_table_min, NSIZE, Cl);
    }
    #pragma omp parallel for schedule(static)
    for (int nz=0; nz<NSIZE; nz++) {
      C_ks_tomo_limber_fill(nz, l_table_min, Ntable.LMAX, lnell, Cl[nz]);
    }
    #pragma omp parallel for collapse(2) schedule(static)
    for (int nz=0; nz<NSIZE; nz++) {
      for (int l=lmin; l<Ntable.LMAX; l++) {
        Cl[nz][l] *= cmbf[l]; // multiply by CMB beam filter
      }
    }
    legendre_sums(NSIZE, Ntable.Ntheta, lmin, Ntable.LMAX, Pl, Cl, w_vec);
    cache[0] = cosmology.random;
    cached_boost = cmb.integration_accuracy_ks;
    cached_hdi = Ntable.high_def_integration;
    cache[1] = nuisance.random_photoz_shear;
    cache[2] = nuisance.random_ia;
    cache[3] = redshift.random_shear;
    cache[4] = Ntable.random;
    cache[5] = cmb.random;
    cache[6] = (uint64_t) NSIZE;
  }
  if (nt < 0 || nt > Ntable.Ntheta - 1) {
    log_fatal("error in selecting bin number nt = %d (max %d)",
              nt, Ntable.Ntheta);
    exit(1);
  }
  if (ni < 0 || ni > redshift.shear_nbin - 1) {
    log_fatal("error in selecting bin number ni = %d (max %d)",
              ni, redshift.shear_nbin);
    exit(1);
  }
  const int q = ni * Ntable.Ntheta + nt;
  if (q  < 0 || q > NSIZE*Ntable.Ntheta - 1) {
    log_fatal("internal logic error in selecting bin number");
    exit(1);
  }
  return w_vec[q];
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// GK = GALAXY x CMB LENSING
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Core workhorse for all galaxy x CMB-lensing C_l computations (the interp
// table in C_gk_tomo_limber and the low-ell batch in
// C_gk_tomo_limber_nointerp_batch).
//
// Same design as C_gg_tomo_limber_work (cosmo2D.c; "the gg batch" below)
// with one galaxy leg replaced by the CMB convergence kernel: precompute
// all expensive quantities on a fixed grid of quadrature points, then
// evaluate the Limber integral for every (ell, lens bin) combination with
// SIMD-vectorized inner loops.
//
// Computes, per lens bin and multipole l, with ep = l(l+1)/(l+0.5)^2 and
// k = (l + 1/2)/fK(a):
//
//   C_l^gk = ep * int da (dchida/fK^2) W_k *
//            [ (W_gal b1 + W_mag ep bmag + W_RSD) P_delta
//              + W_gal (D^4 (b2/2 P_d1d2 + bs2/2 P_d1s2 + b3/2 P_d1p3)
//                       + bK k^2 P_delta) ]
//
// Units (the code's c/H0 system): fK = chi(a) and dchida in c/H0 (flat
// cosmology: f_K(chi) = chi), k in H0/c, P_delta and the FPTbias spectra
// in (c/H0)^3, so bK carries (c/H0)^2 and C_l^gk is dimensionless.
//
// The one-loop bias terms (second line) enter only when has_b2_galaxies()
// and read the FPTbias tables (k in H0/c; zero outside their k range, as
// in the gg batch). HOD is not implemented here (log_fatal), unlike the
// gg batch, which has an HOD branch.
//
// RSD is gated on the file-scope include_RSD_GK. If enabled, a second
// Limber radius beyond chi(limits.a_min) sets the node mask to zero,
// as in gg. The fixed value here is zero: the sum reads shared constant
// arrays for W_RSD = 0 and mask = 1, without allocating RSD KG rows.
//
// Memory layout (npts = npts_max, the largest node count over the lens
// bins, as in the gg batch: each bin's sum runs over its own nodes):
//   WB[5][clustering_nbin][npts]        W_gal, W_mag, b1, bmag, W_k
//   WO[4][clustering_nbin][npts]        b2, bs2, b3, bK    (one-loop only)
//   KG[1 or 3][clustering_nbin][width][npts]  PK and optional RSD rows
//   KB[3][clustering_nbin][width][npts]  P_d1d2, P_d1s2, P_d1p3
//                                       (one-loop only; zero outside the
//                                       FPTbias k range)
//
// Cache invalidation:
// none here - every input arrives precomputed; the
// warm-up prelude initializes the lazily-built statics of the kernel and
// power-spectrum functions single-threaded before the parallel regions.
//
// Parameters:
//   cn_all        - quadrature nodes per lens bin [clustering_nbin]
//   lx            - multipole values (length nell)
//   ell_prefactor - l*(l+1)/(l+0.5)^2 per multipole (length nell)
//   nell          - number of multipole values
//   table         - out: galaxy x CMB-lensing Limber C_l^gk
//                   [clustering_nbin][nell]
//
// Returns:
//   nothing; the result is written into table
// ---------------------------------------------------------------------------
static void C_gk_tomo_limber_work(
    const cosmo_nodes* cn_all,    // quadrature nodes per lens bin
    const double* lx,             // multipole values (length nell)
    const double* ell_prefactor,  // l*(l+1)/(l+0.5)^2 per ell
    const int nell,               // number of multipole values
    double** table                // out: C_l^gk [clustering_nbin][nell]
  )
{
  // the lens kernel has no selection term (has_selection_galaxies)
  selection_unsupported("the gk spectra (C_gk_tomo_limber_work)");
  if (1 == get_include_HOD_GX()) {
    log_fatal("HOD not implemented in the batched gk path");
    exit(1);
  }
  const int nbin = redshift.clustering_nbin;
  const int nonlinear_bias = has_b2_galaxies();

  // The matter plane is always present. RSD adds a velocity and a
  // support mask, and nonlinear galaxy bias adds three loop spectra.
  const int nKG = include_RSD_GK ? 3 : 1;
  const int planes = nKG + (nonlinear_bias ? 3 : 0);
  int npts_max;
  const int width = lens_batch_size(cn_all, nbin, planes, nell, &npts_max);
  // -----------------------------------------------------------------------
  // Warm up all functions that lazily initialize internal static tables.
  // Must be called single-threaded before any parallel region touches them.
  // -----------------------------------------------------------------------
  {
    const cosmo_nodes* cn = &cn_all[0];
    const double a    = cn->data[CN_A][0];
    const double fK   = cn->data[CN_FK][0];
    const double hoh0 = cn->data[CN_HOVERH0][0];
    const double ell  = lx[0] + 0.5;
    (void) W_gal(a, 0, hoh0);
    (void) W_mag(a, fK, 0);
    (void) W_k(a, fK);
    (void) Pdelta(ell/fK, a);
    (void) gb1(0.1, 0);
    (void) gbmag(0.1, 0);
    if (1 == include_RSD_GK) {
      (void) chi(limits.a_min);
      (void) a_chi(0.9);
      (void) W_RSD(100, 0.9, 0.95, 0);
    }
    if (1 == nonlinear_bias) {
      (void) gb2(0.1, 0);
      (void) gbs2(0.1, 0);
      (void) gb3(0.1, 0);
      (void) gbK(0.1, 0);
      FPT_bias_tables();
    }
  }
  const double chi_a_min = (1 == include_RSD_GK) ? chi(limits.a_min) : 0.0;
  double limbias[3] = {0.0, 0.0, 0.0};
  if (1 == nonlinear_bias) {
    limbias[0] = log(FPTbias.krange[RANGE_MIN]);
    limbias[1] = log(FPTbias.krange[RANGE_MAX]);
    limbias[2] = (limbias[1] - limbias[0])/FPTbias.N;
  }

  // -----------------------------------------------------------------------
  // Allocate precomputed arrays (padded to npts_max)
  // -----------------------------------------------------------------------
  double*** WB  = (double***) malloc3d(5, nbin, npts_max);
  double**** KG = (double****) malloc4d(nKG, nbin, width, npts_max);
  double* zero = NULL;
  double* one = NULL;
  if (!include_RSD_GK) {
    zero = (double*) calloc1d(npts_max);
    one = (double*) malloc1d(npts_max);
    for (int p=0; p<npts_max; p++) {
      one[p] = 1.0;
    }
  }
  double*** WO  = NULL;
  double**** KB = NULL;
  if (1 == nonlinear_bias) {
    WO = (double***) malloc3d(4, nbin, npts_max);
    KB = (double****) malloc4d(3, nbin, width, npts_max);
  }

  // per-thread scratch of the batched P reads (Pdelta_at_a, cosmo3D.c: one
  // call per node and group, the z bracket reused across the group instead of
  // once per multipole): KPN[2t] = the node's Limber wavenumbers,
  // KPN[2t+1] = P
  double** KPN = (double**) malloc2d(2*omp_get_max_threads(), width);
  #pragma omp parallel
  {
    // ---------------------------------------------------------------------
    // Precompute: lens weights, galaxy biases, CMB convergence kernel
    // ---------------------------------------------------------------------
    // This fill and the power fill below write different arrays. Their
    // nowait clauses let a worker start power reads while others finish
    // lens weights. Neither result is consumed until the later RSD/FPT
    // loop's implicit barrier completes, before the integration loop.
    #pragma omp for collapse(2) schedule(static) nowait
    for (int zl=0; zl<nbin; zl++) {
      for (int node=0; node<npts_max; node++) {
        const cosmo_nodes* cn = &cn_all[zl];
        if (node >= cn->npts) {
          continue; // padding node: bin zl has fewer nodes
        }
        const double a  = cn->data[CN_A][node];
        const double fK = cn->data[CN_FK][node];
        const double z  = 1.0/a - 1.0;
        WB[0][zl][node] = W_gal(a, zl, cn->data[CN_HOVERH0][node]);
        WB[1][zl][node] = W_mag(a, fK, zl);
        WB[2][zl][node] = gb1(z, zl);
        WB[3][zl][node] = gbmag(z, zl);
        WB[4][zl][node] = W_k(a, fK);
        if (1 == nonlinear_bias) {
          WO[0][zl][node] = gb2(z, zl);
          WO[1][zl][node] = gbs2(z, zl);
          WO[2][zl][node] = gb3(z, zl);
          WO[3][zl][node] = gbK(z, zl);
        }
      }
    }

    for (int offset=0; offset<nell; ) {
      const int count = width < nell-offset ? width : nell-offset;
      // ---------------------------------------------------------------------
      // Precompute: P_delta of every node at every multipole, one batched
      // read per node (see KPN). Its own loop over (bin, node), since the
      // fill below runs over (bin, ell, node); nowait, because the two write
      // disjoint slots.
      // ---------------------------------------------------------------------
      #pragma omp for collapse(2) schedule(static) nowait
      for (int zl=0; zl<nbin; zl++) {
        for (int node=0; node<npts_max; node++) {
          const cosmo_nodes* cn = &cn_all[zl];
          if (node >= cn->npts) {
            continue; // padding node: bin zl has fewer nodes
          }
          double* restrict kn = KPN[2*omp_get_thread_num()];
          double* restrict pn = KPN[2*omp_get_thread_num() + 1];
          for (int i=0; i<count; i++) {
            kn[i] = (lx[offset+i] + 0.5)/cn->data[CN_FK][node];
          }
          Pdelta_at_a(cn->data[CN_A][node], kn, count, pn);
          for (int i=0; i<count; i++) {
            KG[0][zl][i][node] = pn[i];
          }
        }
      }
      // ---------------------------------------------------------------------
      // Precompute: RSD kernel and its support, one-loop kernels
      // ---------------------------------------------------------------------
      #pragma omp for collapse(3) schedule(static)
      for (int zl=0; zl<nbin; zl++) {
        for (int i=0; i<count; i++) {
          for (int node=0; node<npts_max; node++) {
            const cosmo_nodes* cn = &cn_all[zl];
            if (node >= cn->npts) {
              continue; // padding node: bin zl has fewer nodes
            }
            const double fK  = cn->data[CN_FK][node];
            const double ell = lx[offset+i] + 0.5;
            const double k   = ell/fK;
            if (1 == include_RSD_GK) {
              KG[1][zl][i][node] = 0.0;
              KG[2][zl][i][node] = 1.0;
              const double chi_0 = ell/k;
              const double chi_1 = (ell + 1.0)/k;
              if (chi_1 > chi_a_min) {
                KG[2][zl][i][node] = 0.0;
              }
              else {
                const double a_0 = a_chi(chi_0);
                const double a_1 = a_chi(chi_1);
                KG[1][zl][i][node] = W_RSD(ell, a_0, a_1, zl);
              }
            }
            if (1 == nonlinear_bias) {
              const double lnk = log(k);
              const int in = (lnk >= limbias[0] && lnk <= limbias[1]);
              const double* lb = limbias;
              const int N = FPTbias.N;
              KB[0][zl][i][node] = in ?
                interpol1d(FPTbias.tab[FPTBIAS_D1D2], N,
                           lb[0], lb[1], lb[2], lnk) : 0.0;
              KB[1][zl][i][node] = in ?
                interpol1d(FPTbias.tab[FPTBIAS_D1S2], N,
                           lb[0], lb[1], lb[2], lnk) : 0.0;
              KB[2][zl][i][node] = in ?
                interpol1d(FPTbias.tab[FPTBIAS_D1P3], N,
                           lb[0], lb[1], lb[2], lnk) : 0.0;
            }
          }
        }
      }
      // -----------------------------------------------------------------------
      // Main integration loop. Row pointers are hoisted so the inner index
      // walks contiguous rows; restrict promises no aliasing (no reload
      // checks; see the main fill loop of dC_ks_dlnk_tomo_limber_work).
      // -----------------------------------------------------------------------
      #pragma omp for collapse(2) schedule(static)
      for (int zl=0; zl<nbin; zl++) {
        for (int i=0; i<count; i++) {
          const cosmo_nodes* cn = &cn_all[zl];
          const int npts = cn->npts; // the nodes of bin zl
          const double ell = lx[offset+i] + 0.5;
          const double ep  = ell_prefactor[offset+i];

          const double* restrict fK     = cn->data[CN_FK];
          const double* restrict dchida = cn->data[CN_DCHIDA];
          const double* restrict wt     = cn->data[CN_WT];
          const double* restrict WGAL   = WB[0][zl];
          const double* restrict WMAG   = WB[1][zl];
          const double* restrict b1     = WB[2][zl];
          const double* restrict bmag   = WB[3][zl];
          const double* restrict WKC    = WB[4][zl];
          const double* restrict PK     = KG[0][zl][i];
          const double* restrict WRSD   = include_RSD_GK ? KG[1][zl][i] : zero;
          const double* restrict mask   = include_RSD_GK ? KG[2][zl][i] : one;

          double sum = 0.0;
          if (1 == nonlinear_bias) {
            const double* restrict growfac = cn->data[CN_GROWFAC];
            const double* restrict b2   = WO[0][zl];
            const double* restrict bs2  = WO[1][zl];
            const double* restrict b3   = WO[2][zl];
            const double* restrict bk   = WO[3][zl];
            const double* restrict d1d2 = KB[0][zl][i];
            const double* restrict d1s2 = KB[1][zl][i];
            const double* restrict d1p3 = KB[2][zl][i];
            #pragma omp simd reduction(+:sum)
            for (int node=0; node<npts; node++) {
              const double W_tot = WGAL[node]*b1[node]
                  + WMAG[node]*ep*bmag[node] + WRSD[node];
              const double k = ell/fK[node];
              const double g4 = growfac[node]*growfac[node]
                              *growfac[node]*growfac[node];
              const double oneloop = WGAL[node]*
                (g4*(0.5*b2[node]*d1d2[node]
                   + 0.5*bs2[node]*d1s2[node] + 0.5*b3[node]*d1p3[node]) +
                 (bk[node]*k*k*PK[node]));
              sum += mask[node]*WKC[node]*
                ((W_tot*PK[node] + oneloop)
                  *dchida[node]/(fK[node]*fK[node]))*wt[node];
            }
          }
          else {
            #pragma omp simd reduction(+:sum)
            for (int node=0; node<npts; node++) {
              const double W_tot = WGAL[node]*b1[node]
                  + WMAG[node]*ep*bmag[node] + WRSD[node];
              sum += mask[node]*WKC[node]*((W_tot*PK[node])
                  *dchida[node]/(fK[node]*fK[node]))*wt[node];
            }
          }
          table[zl][offset+i] = sum*ep;
        }
      }
      offset += count;
    }
  }
  free(zero);
  free(one);
  free(WB);
  free(KG);
  free(KPN);
  if (NULL != WO) {
    free(WO);
  }
  if (NULL != KB) {
    free(KB);
  }
}

// ---------------------------------------------------------------------------
// Batch computation of galaxy x CMB-lensing C_l at arbitrary multipole
// values: the entry point of C_gk_tomo_limber_work.
//
// Builds the Gauss-Legendre nodes of each lens bin on [amin_lens,
// amax_lens], with resolution selected by Ntable.high_def_integration
// and refined by cmb.integration_accuracy_gk.
//
// Magnification extends the support: those bins get a separate rule on
// the foreground (see create_cosmo_nodes_lens, cosmo2D.c). Also builds
// the spin-0 factor l*(l+1)/(l + 1/2)^2 per multipole, then calls
// C_gk_tomo_limber_work.
//
// Cache invalidation:
// the static Gauss-Legendre table (ladder order times
// cmb.integration_accuracy_gk, up to two panels per lens bin) rebuilds
// when Ntable.random changes; the quadrature nodes are rebuilt on every call
// (they depend on the current cosmology through create_cosmo_nodes_lens).
//
// Parameters:
//   ells  - multipole values, length nell (need not be integers)
//   nell  - number of multipole values
//   NSIZE - number of lens tomographic bins; must equal
//           redshift.clustering_nbin (one spectrum per lens bin - the
//           CMB is a single source plane)
//   out   - out: galaxy x CMB-lensing C_l^gk [NSIZE][nell], indexed
//           as out[nz][i]
//
// Returns:
//   nothing; the result is written into out
// ---------------------------------------------------------------------------
void C_gk_tomo_limber_nointerp_ells(
    const double* ells,  // array of multipole values (length nell)
    const int nell,      // number of multipole values
    const int NSIZE,     // number of lens tomographic bins
    double** out         // out: C_l^gk [NSIZE][nell], out[nz][i]
  )
{
  // Validation: a nonempty batch of finite multipoles l >= 0.
  if (!ells || !out || nell <= 0) {
    log_fatal("C_gk_tomo_limber_nointerp_ells: invalid multipole batch");
    exit(1);
  }
  for (int i = 0; i < nell; i++) {
    if (!(ells[i] >= 0.0) || !isfinite(ells[i])) {
      log_fatal("C_gk_tomo_limber_nointerp_ells: invalid multipole");
      exit(1);
    }
  }
  static gsl_integration_glfixed_table* gl_table = NULL;
  static uint64_t cache[MAX_SIZE_ARRAYS];
  // The probe multiplier and integration level jointly set the node count.
  static double cached_boost = NAN;
  static int cached_hdi = INT_MIN;
  if (NULL == gl_table || fdiff2(cache[0], Ntable.random) ||
      cached_boost != cmb.integration_accuracy_gk ||
      cached_hdi != Ntable.high_def_integration) {
    const int hdi = abs(Ntable.high_def_integration);
    const int szint = (0 == hdi) ? 64 :
                         (1 == hdi) ? 128 :
                         (2 == hdi) ? 256 :
                         (3 == hdi) ? 512 :
                         (4 == hdi) ? 1024 :
                         (5 == hdi) ? 2048 :
                         (6 == hdi) ? 4096 : 8192;
    if (NULL != gl_table) {
      gsl_integration_glfixed_table_free(gl_table);
    }
    gl_table = malloc_gslint_glfixed_scaled(szint, cmb.integration_accuracy_gk,
        2, "integration_accuracy_gk");
    cache[0] = Ntable.random;
    cached_boost = cmb.integration_accuracy_gk;
    cached_hdi = Ntable.high_def_integration;
  }

  if (NSIZE <= 0 || NSIZE != redshift.clustering_nbin) {
    log_fatal("NSIZE = %d != clustering_nbin = %d", NSIZE,
              redshift.clustering_nbin);
    exit(1);
  }

  cosmo_nodes cn_all[redshift.clustering_nbin];
  for (int bin = 0; bin < redshift.clustering_nbin; bin++) {
    const double amin = amin_lens(bin);
    const double amax = amax_lens(bin);
    if (!(amin>0) || !(amin<1) || !(amax>0) || !(amax<1)) {
      log_fatal("0 < amin/amax < 1 not true");
      exit(1);
    }
    cn_all[bin] = create_cosmo_nodes_lens(bin, gl_table);
  }

  double* epf = (double*) malloc1d(nell);
  for (int i=0; i<nell; i++) {
    const double l = ells[i];
    const double ell = l + 0.5;
    epf[i] = l*(l + 1.0)/(ell*ell);
  }

  C_gk_tomo_limber_work(cn_all, ells, epf, nell, out);

  free(epf);
  for (int bin = 0; bin < redshift.clustering_nbin; bin++) {
    free_cosmo_nodes(&cn_all[bin]);
  }
}

// ---------------------------------------------------------------------------
// Batch computation of galaxy x CMB-lensing C_l at the integer multipoles
// lmin..lmax-1: a thin wrapper around C_gk_tomo_limber_nointerp_ells.
//
// Builds the integer multipole list, runs one batch call, and scatters the
// results into Cl at their own multipole indices (Cl[nz][l], not packed
// from zero) - the layout the low-ell loop of w_gk_tomo consumes.
//
// Parameters:
//   lmin  - first multipole (inclusive)
//   lmax  - last multipole (exclusive)
//   NSIZE - number of lens tomographic bins (= redshift.clustering_nbin)
//   Cl    - out: galaxy x CMB-lensing C_l^gk [NSIZE][>=lmax], written
//           at indices lmin..lmax-1
//
// Returns:
//   nothing; the result is written into Cl
// ---------------------------------------------------------------------------
void C_gk_tomo_limber_nointerp_batch(
    const int lmin,   // first multipole (inclusive)
    const int lmax,   // last multipole (exclusive)
    const int NSIZE,  // lens bins (clustering_nbin)
    double** Cl       // out: C_l^gk [NSIZE][>=lmax], Cl[nz][l]
  )
{
  // Validation: 0 <= lmin < lmax, one or more bins and an output array.
  if (lmin < 0 || lmax <= lmin || NSIZE <= 0 || !Cl) {
    log_fatal(
        "C_gk_tomo_limber_nointerp_batch: invalid multipole range or output");
    exit(1);
  }
  const int nell = lmax - lmin;
  double* lx = (double*) malloc1d(nell);
  for (int i=0; i<nell; i++) {
    lx[i] = (double)(lmin + i);
  }

  double** tmp = (double**) malloc2d(NSIZE, nell);

  C_gk_tomo_limber_nointerp_ells(lx, nell, NSIZE, tmp);

  for (int k = 0; k < NSIZE; k++) {
    for (int i = 0; i < nell; i++) {
      Cl[k][lmin+i] = tmp[k][i];
    }
  }

  free(tmp);
  free(lx);
}

// ---------------------------------------------------------------------------
// Single-ell galaxy x CMB-lensing C_l: a point diagnostic on the batch engine.
//
// Runs one C_gk_tomo_limber_nointerp_ells call at a single multipole and
// reads one entry, so it pays the whole-tomography batch cost per call
// (every lens bin is computed even though one number is returned). Never
// loop this over (l, ni): call C_gk_tomo_limber_nointerp_ells once and
// index the result instead.
//
// Kept in the API as the exact per-multipole entry point of the probe (the
// C_ss_tomo_limber_nointerp pattern of cosmo2D.c): notebooks evaluate
// single points here, and a per-integer-multipole Limber value is what a
// non-Limber pipeline consumes.
//
// Returns:
//   C_l^gk of lens bin ni with the full Limber model (nonlinear P_delta,
//   one-loop bias when enabled)
// ---------------------------------------------------------------------------
// A single call evaluates all bins. Use the batch routine for a grid.
double C_gk_tomo_limber_nointerp(
    const double l,  // multipole moment
    const int ni     // lens redshift bin index
  )
{
  if (ni < 0 || ni > redshift.clustering_nbin - 1) {
    log_fatal("invalid bin input ni = %d", ni);
    exit(1);
  }
  const int NSIZE = redshift.clustering_nbin;
  double** tmp = (double**) malloc2d(NSIZE, 1);
  const double ell = l;

  C_gk_tomo_limber_nointerp_ells(&ell, 1, NSIZE, tmp);

  const double res = tmp[ni][0];
  free(tmp);
  return res;
}

// ---------------------------------------------------------------------------
// Shared state between C_gk_tomo_limber (which builds the interpolation table)
// and C_gk_tomo_limber_fill (which reads it to fill Cl arrays at ~100k ell
// values for real-space correlation functions).
//
//   tab     - pointer to the cached table[clustering_nbin][nell]
//             (owned by C_gk_tomo_limber's static)
//   lim[0]  - log(l_min) of the interpolation grid
//   lim[1]  - log(l_max) of the interpolation grid
//   lim[2]  - uniform spacing in log(l): (lim[1] - lim[0]) / (nell - 1)
//   nell    - number of grid points in the interpolation table
//   nbin    - bin count of the allocated table
// ---------------------------------------------------------------------------
static struct {
  double** tab;
  double lim[3];
  int nell;
  int nbin;
} gk_ = {0};

// ---------------------------------------------------------------------------
// Galaxy x CMB-lensing angular power spectrum C_l^gk with interpolation.
//
// Builds the (lens bin, log ell) table with one
// C_gk_tomo_limber_nointerp_ells call (log-spaced grid,
// Ntable.N_ell[NODES_DENSE] points covering l = LMIN_tab..LMAX), then
// caches it for subsequent lookups. Returns the interpolated value at
// the requested l via interpol1d.
//
// Why the table is shared through the gk_ static struct: the
// real-space projection (w_gk_tomo) needs C_l at every integer
// multipole up to Ntable.LMAX ~ 1e5, for every lens bin, inside its
// Legendre/Hankel sums - millions of table reads per likelihood
// evaluation.
//
// Only the vectorized batch reader (C_gk_tomo_limber_fill, which runs
// the interpol1d linear read four multipoles at a time through SIMDe
// gathers) sustains that rate; calling this function one multipole at
// a time would dominate the whole evaluation.
//
// The struct is how the table travels between the two functions:
// - The builder (this function) and the reader (the _fill) never call
//   each other. The real-space projection calls the builder once to
//   refresh the table and then the reader; the C_ell paths call only
//   the builder. So no argument list connects them.
// - Instead the builder publishes the table pointer and the grid
//   geometry (the ln(ell) limits, spacing and node count) in the
//   file-scope struct, and the reader picks them up there.
//
// Stored values carry no CMB beam or pixel window; w_gk_tomo
// multiplies its own copy by the beam_cmb/w_pixel filter.
//
// When Ntable.N_ell[NODES_COARSE] is active, the exact quadrature instead
// runs on the internal coarse grid and the house cubic spline
// upsamples onto the unchanged N_ell nodes (the strategy block inside
// explains why this wins).
//
// Cache invalidation:
// - the static table and grid limits rebuild when the table is NULL,
//   Ntable.random changes or the lens-bin count redshift.clustering_nbin
//   changes
// - the values refill when any of cosmology.random,
//   nuisance.random_photoz_clustering, redshift.random_clustering,
//   Ntable.random, nuisance.random_galaxy_bias, redshift.random_shear
//   (with magnification the source n(z) sets the lens range) or
//   redshift.clustering_nbin change. The CMB configuration, gk factor
//   and integration level also determine the values.
//
// Parameters:
//   l  - multipole moment (continuous; outside the grid the lookup warns
//        and extrapolates). l = 0 goes to the direct quadrature
//        C_gk_tomo_limber_nointerp (no log of 0); a negative or
//        non-finite l exits.
//   ni - lens redshift bin (the CMB is a single source plane, so there
//        is no second bin index)
//
// Returns:
//   C_l^gk of lens bin ni
// ---------------------------------------------------------------------------
double C_gk_tomo_limber(
    const double l,  // angular multipole
    const int ni     // lens redshift bin
  )
{
  // Validation: as w_gk_tomo (no selection term or HOD, usable multipole grid).
  selection_unsupported("C_gk_tomo_limber");
  if (get_include_HOD_GX()) {
    log_fatal("HOD not implemented in gk");
    exit(1);
  }
  if (Ntable.LMAX <= Ntable.LMIN_tab || Ntable.LMAX >= INT_MAX ||
      Ntable.N_ell[NODES_DENSE] < 2) {
    log_fatal("invalid CMB multipole grid (LMAX = %d)", Ntable.LMAX);
    exit(1);
  }
  if (redshift.clustering_nbin <= 0) {
    log_fatal("C_gk_tomo_limber: no clustering bins are installed");
    exit(1);
  }
  static uint64_t cache[MAX_SIZE_ARRAYS];
  // The probe multiplier and integration level jointly set the node count.
  static double cached_boost = NAN;
  static int cached_hdi = INT_MIN;
  static double** table = NULL;
  static int nell;
  static double lim[3];
  static double* lx = NULL;
  static int ncoarse = 0;  // active internal coarse grid size (0 = off)
  static double dlnc = 0.; // coarse grid spacing in ln(ell)
  static double* lxc = NULL;   // coarse ell nodes
  static int* qidx = NULL;     // fine node -> coarse interval (uniform
  static double* qdel = NULL;  //   grids: precomputed, no search)
  static double** tabc = NULL; // coarse C_ell values
  static double** cspl = NULL; // natural-cubic-spline c coefficients

  // one row per lens bin: cache[6] holds the bin count of the tables
  const int nc = Ntable.N_ell[NODES_COARSE];
  const int dense = Ntable.N_ell[NODES_DENSE];
  const int coarse = (nc > 3 && nc < dense) ? nc : 0;
  const int rebuild = NULL == table ||
      nell != dense || ncoarse != coarse ||
      fdiff2(cache[3], Ntable.random) ||
      cache[6] != (uint64_t) redshift.clustering_nbin;
  if (rebuild) {
    nell = dense;
    lim[0] = log(fmax(Ntable.LMIN_tab, 1.0));
    lim[1] = log(Ntable.LMAX + 1);
    lim[2] = (lim[1] - lim[0])/((double) Ntable.N_ell[NODES_DENSE] - 1.0);
    if (NULL != table) {
      free(table);
    }
    table = (double**) malloc2d(redshift.clustering_nbin,
                                Ntable.N_ell[NODES_DENSE]);

    gk_.tab    = table;
    gk_.lim[0] = lim[0];
    gk_.lim[1] = lim[1];
    gk_.lim[2] = lim[2];
    gk_.nell   = nell;
    gk_.nbin   = redshift.clustering_nbin;

    if (NULL != lx) {
      free(lx);
    }
    lx = (double*) malloc1d(nell);
    for (int i=0; i<nell; i++) {
      lx[i] = exp(lim[0] + i*lim[2]);
    }

    // Coarse-grid workspace (the strategy is explained where the grid
    // is used, in the refill block below): every allocation lives
    // here, in the Ntable rebuild block; the per-cosmology refill only
    // fills.
    //
    // The pieces are:
    //   lxc        - the ncoarse ell nodes, log-spaced over the same
    //                [lim[0], lim[1]] range as the fine table
    //   tabc, cspl - the coarse C_ell values and their cubic-spline
    //                coefficients, one row per lens (clustering) bin
    //   qidx, qdel - for each fine node, the coarse interval it falls
    //                in and its ln(ell) offset from that interval's
    //                left node: both grids are uniform in ln(ell) with
    //                shared endpoints, so this is pure grid geometry,
    //                computed once - no search of any kind at refill
    if (NULL != lxc) {
      free(lxc);
      lxc = NULL;
    }
    if (NULL != qidx) {
      free(qidx);
      qidx = NULL;
    }
    if (NULL != qdel) {
      free(qdel);
      qdel = NULL;
    }
    if (NULL != tabc) {
      free(tabc);
      tabc = NULL;
    }
    if (NULL != cspl) {
      free(cspl);
      cspl = NULL;
    }
    ncoarse = coarse;
    if (ncoarse > 0) {
      dlnc = (lim[1] - lim[0]) / ((double) ncoarse - 1.0);
      lxc = (double*) malloc1d(ncoarse);
      for (int i=0; i<ncoarse; i++) {
        lxc[i] = exp(lim[0] + i*dlnc);
      }
      qidx = (int*) malloc1d_int(nell);
      qdel = (double*) malloc1d(nell);
      for (int i=0; i<nell; i++) {
        // Where does fine node i sit on the coarse grid? Both grids
        // run over the same [lim[0], lim[1]] in ln(ell), so the map
        // is pure arithmetic:
        //
        //   fine node i -> ln(ell) = lim[0] + i*lim[2]
        //               -> r = i*lim[2]/dlnc   (coarse spacings in)
        //               -> j = (int) r         (interval's left node)
        //               -> qdel = (r - j)*dlnc (offset inside it)
        //
        // The spline evaluates on interval [j, j+1], so the largest
        // legal j is ncoarse-2, the left node of the last interval.
        //
        // Why the clamp: at the shared top endpoint, i*lim[2] and
        // (ncoarse-1)*dlnc are two floating-point roundings of the
        // same length lim[1] - lim[0]. r can therefore land one ulp
        // above ncoarse-1 and truncate to j = ncoarse-1 - one past
        // the last interval. The clamp moves that node back onto the
        // last interval, where it evaluates at (at most one ulp
        // past) the interval's right endpoint.
        const double r = (double) i * lim[2] / dlnc;
        int j = (int) r;
        if (j > ncoarse - 2) {
          j = ncoarse - 2;
        }
        qidx[i] = j;
        qdel[i] = (r - j) * dlnc; // offset from node j, in ln(ell)
      }
      tabc = (double**) malloc2d(redshift.clustering_nbin, ncoarse);
      cspl = (double**) malloc2d(redshift.clustering_nbin, ncoarse);
    }
  }

  if (rebuild || fdiff2(cache[0], cosmology.random) ||
      cached_boost != cmb.integration_accuracy_gk ||
      cached_hdi != Ntable.high_def_integration ||
      fdiff2(cache[7], cmb.random) ||
      fdiff2(cache[1], nuisance.random_photoz_clustering) ||
      fdiff2(cache[2], redshift.random_clustering) ||
      fdiff2(cache[3], Ntable.random) ||
      fdiff2(cache[4], nuisance.random_galaxy_bias) ||
      // redshift.random_shear: with magnification bias on, amax_lens
      // (redshift_spline.c) ends the lens range at the source z_min,
      // so a new source n(z) alone moves these integrals
      fdiff2(cache[5], redshift.random_shear) ||
      cache[6] != (uint64_t) redshift.clustering_nbin)
  {
    if (ncoarse > 0) {
      // ---------------------------------------------------------------
      // The internal coarse grid: general strategy.
      //
      // The real-space projection (w_gk_tomo, via the shared gk_
      // struct and C_gk_tomo_limber_fill) reads this table at every
      // integer ell up to Ntable.LMAX inside its Legendre
      // sums. At that call rate only the optimized, vectorized linear
      // read is affordable: a cubic-spline lookup per ell would
      // dominate the whole evaluation.
      //
      // A linear read, however, is only accurate on a dense table -
      // and each dense-table node costs one exact Limber
      // quadrature, which is the expensive part.
      //
      // The coarse grid splits the difference: a cubic spline carries
      // far more accuracy per node than a linear segment, so the
      // expensive quadratures run on few nodes and a cheap cubic
      // upsampling fills the dense table:
      //
      //   exact Limber quadrature on ncoarse nodes
      //     -> spline_coeffs_uniform: one tridiagonal solve per row
      //     -> Horner evaluation at the precomputed fine offsets
      //     -> the unchanged dense table
      //     -> the same fast linear reads by every consumer
      //
      // This is safe because the cross-spectrum's BAO features are
      // mild; C_gg - the auto-spectrum, where the wiggles are
      // strongest - keeps the exact grid (see the C_gg_tomo_limber
      // header, cosmo2D.c).
      // ---------------------------------------------------------------
      C_gk_tomo_limber_nointerp_ells(lxc, ncoarse,
                                     redshift.clustering_nbin, tabc);

      const double hc = dlnc;
      const double inv_hc = 1.0/dlnc;
      #pragma omp parallel for schedule(static)
      for (int nz=0; nz<redshift.clustering_nbin; nz++) {
        spline_coeffs_uniform(tabc[nz], ncoarse, hc, cspl[nz]);
      }
      // Upsampling. On interval [x_j, x_j + h] the house spline
      // (spline_coeffs_uniform, basics.c) is the cubic
      //
      //   S(x_j + dx) = y_j + b dx + c_j dx^2 + d dx^3
      //
      // where c is the coefficient array the tridiagonal solve above
      // produced: the spline's second derivative / 2, with natural
      // boundaries c_0 = c_{n-1} = 0.
      //
      // The other two coefficients follow from two conditions:
      //
      //   S'' runs linearly from 2 c_j to 2 c_{j+1}
      //     -> d = (c_{j+1} - c_j) / (3 h)
      //
      //   S(x_{j+1}) = y_{j+1}, interpolate the right node
      //     -> b = (y_{j+1} - y_j)/h - h (c_{j+1} + 2 c_j)/3
      //
      // The polynomial is evaluated in Horner form; qidx/qdel hold
      // each fine node's precomputed interval j and offset dx.
      #pragma omp parallel for collapse(2) schedule(static)
      for (int nz=0; nz<redshift.clustering_nbin; nz++) {
        for (int i=0; i<nell; i++) {
          const double* restrict y = tabc[nz];
          const double* restrict cc = cspl[nz];
          const int j = qidx[i];
          const double b = (y[j+1] - y[j])*inv_hc
                           - hc*(cc[j+1] + 2.0*cc[j])/3.0;
          const double d = (cc[j+1] - cc[j])/(3.0*hc);
          table[nz][i] = y[j] + qdel[i]*(b + qdel[i]*(cc[j] + qdel[i]*d));
        }
      }
    }
    else {
      C_gk_tomo_limber_nointerp_ells(lx, nell, redshift.clustering_nbin, table);
    }
    cache[0] = cosmology.random;
    cached_boost = cmb.integration_accuracy_gk;
    cached_hdi = Ntable.high_def_integration;
    cache[7] = cmb.random;
    cache[1] = nuisance.random_photoz_clustering;
    cache[2] = redshift.random_clustering;
    cache[3] = Ntable.random;
    cache[4] = nuisance.random_galaxy_bias;
    cache[5] = redshift.random_shear;
    cache[6] = (uint64_t) redshift.clustering_nbin;
  }

  if (ni < 0 || ni > redshift.clustering_nbin - 1) {
    log_fatal("error in selecting bin number ni = %d", ni);
    exit(1);
  }
  if (0.0 == l) {
    return C_gk_tomo_limber_nointerp(l, ni);
  }
  if (!isfinite(l) || l < 0.0) {
    log_fatal("multipole l must be nonnegative and finite");
    exit(1);
  }
  const double lnl = log(l);
  if (lnl < lim[0]) {
    log_warn("l = %e < lmin = %e. Extrapolation adopted", l, exp(lim[0]));
  }
  if (lnl > lim[1]) {
    log_warn("l = %e > lmax = %e. Extrapolation adopted", l, exp(lim[1]));
  }
  return interpol1d(table[ni], nell, lim[0], lim[1], lim[2], lnl);
}

// ---------------------------------------------------------------------------
// Fast batch interpolation of the galaxy x CMB-lensing C_l table at
// integer multipoles. Called by w_gk_tomo to fill ~100k ell values for the
// Hankel transform C_l -> w_gk(theta): the vectorized fill is faster than
// per-ell lookups.
//
// GCC cannot auto-vectorize the indirect (gather) table access, so
// limber_fill_interp (cosmo2D.c) writes it with SIMDe intrinsics, 4 ells
// per iteration: the AVX2 i32gather_pd on x86, portable equivalents on
// other CPUs (NEON on Apple Silicon), with GCC or Clang.
//
// Requires a serial C_gk_tomo_limber call under the current cosmology,
// nuisance, redshift, CMB accuracy and Ntable settings to refresh gk_.tab
// before the batch fill, including after any sampling change. This reader
// does not refresh the table. The output carries no CMB beam or pixel
// window (w_gk_tomo applies it).
//
// Returns:
//   nothing; the interpolated C_l are written into out at indices
//   lmin..lmax-1
// ---------------------------------------------------------------------------
void C_gk_tomo_limber_fill(
    const int nz,                   // lens redshift bin
    const int lmin,                 // first multipole, included
    const int lmax,                 // upper multipole bound, excluded
    const double* restrict ln_ell,  // ln(ell) at each integer multipole
    double* restrict out            // spectrum indexed by multipole
  )
{
  if (NULL == gk_.tab || gk_.nbin != redshift.clustering_nbin ||
      nz < 0 || nz >= gk_.nbin || NULL == ln_ell || NULL == out ||
      lmin < 1 || lmax <= lmin || lmax > Ntable.LMAX) {
    log_fatal("C_gk_tomo_limber_fill: invalid table or bin request");
    exit(1);
  }
  const double* tab[1] = { gk_.tab[nz] };
  double* dst[1] = { out };
  limber_fill_interp(1, tab, dst, lmin, lmax, ln_ell,
                     gk_.lim[0], 1.0/gk_.lim[2], gk_.nell);
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// KS = CMB LENSING x SHEAR
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// CMB-lensing x shear integrand core.
// Pure arithmetic on preloaded scalars - no branches, no table lookups -
// so the compiler (GCC or Clang) can vectorize the calling loop with
// #pragma omp simd.
//
// The IA contribution is the linear alignment term only (C1 of the
// source bin) under every IA model: the TATT one-loop terms, which
// C_gs_tomo_limber_work (cosmo2D.c) includes for the galaxy density leg,
// are not implemented for the CMB convergence leg.
//
// Computes: (WK1 - WS1) * WKC * PK
//
// Why the minus sign: IA_A1_Z1 (IA.c) returns a positive amplitude for
// A1 > 0, while the NLA coefficient is C1 = -A1 Cbar1 rho_crit Omega_m/D
// (arXiv:1708.09247): intrinsic shapes align radially, opposite to the
// tangential lensing shear. The caller applies that sign by subtracting.
//
// Parameters:
//   PK  - P_delta(k, a): nonlinear matter power spectrum
//   WK1 - W_kappa(a, fK, ni), convergence kernel
//   WKC - W_k(a, fK): CMB lensing convergence kernel
//   WS1 - W_source(a, ni, h/h0) * IA_A1(a, D, ni): IA-weighted source
//         distribution
//
// Returns:
//   the integrand value at one quadrature node (no dchida/fK^2 amplitude
//   and no quadrature weight - the caller applies both)
// ---------------------------------------------------------------------------
// Keep this function inline for vectorization.
static inline double int_for_C_ks_tomo_limber_core(
    const double PK,   // P_delta(k, a): nonlinear matter power spectrum
    const double WK1,  // W_kappa(a, fK, ni), convergence kernel
    const double WKC,  // W_k(a, fK): CMB lensing convergence kernel
    const double WS1   // W_source times IA_A1 for this source bin
  )
{
  return (WK1 - WS1)*WKC*PK;
}

// ---------------------------------------------------------------------------
// Single-ell CMB-lensing x shear C_l: a point diagnostic on the batch engine.
//
// Runs one C_ks_tomo_limber_nointerp_ells call at a single multipole and
// reads one entry, so it pays the whole-tomography batch cost per call
// (every source bin is computed even though one number is returned). Never
// loop this over (l, ns): call C_ks_tomo_limber_nointerp_ells once and
// index the result instead.
//
// Kept in the API as the exact per-multipole entry point of the probe (the
// C_ss_tomo_limber_nointerp pattern of cosmo2D.c): notebooks evaluate
// single points here, and a per-integer-multipole Limber value is what a
// non-Limber pipeline consumes.
//
// Returns:
//   C_l^ks of source bin ns with the full Limber model (nonlinear P_delta;
//   the NLA intrinsic-alignment term under every IA model)
// ---------------------------------------------------------------------------
// A single call evaluates all bins. Use the batch routine for a grid.
double C_ks_tomo_limber_nointerp(
    const double l,  // multipole moment
    const int ns     // source redshift bin index
  )
{
  if (ns < 0 || ns > redshift.shear_nbin - 1) {
    log_fatal("invalid bin input ns = %d", ns);
    exit(1);
  }
  const int NSIZE = redshift.shear_nbin;
  double** tmp = (double**) malloc2d(NSIZE, 1);
  const double ell = l;

  C_ks_tomo_limber_nointerp_ells(&ell, 1, NSIZE, tmp);

  const double res = tmp[ns][0];
  free(tmp);
  return res;
}

// ---------------------------------------------------------------------------
// Core workhorse for all CMB-lensing x shear C_l computations (the interp
// table in C_ks_tomo_limber and the low-ell batch in
// C_ks_tomo_limber_nointerp_batch).
//
// Same design as C_ss_tomo_limber_work (cosmo2D.c): precompute all
// expensive quantities (radial weights, IA amplitude, matter power
// spectrum) on a fixed grid of quadrature points, then evaluate the
// Limber integral for every (ell, source bin) combination with
// SIMD-vectorized inner loops.
//
// Key difference from SS (shared with GS): the integration limits differ
// per source bin (amin_source, amax_source vary with ni), so cosmo_nodes
// are created per source bin (cn_all[shear_nbin]) rather than a single
// global cn.
//
// Memory layout:
//   WC[3][shear_nbin][npts]: radial weights at each bin's quadrature nodes
//     WC[0] = W_kappa           (lensing convergence kernel, source bin)
//     WC[1] = W_source * IA_A1  (IA-weighted source galaxy distribution;
//                                only this product enters the ks integrand,
//                                see int_for_C_ks_tomo_limber_core)
//     WC[2] = W_k               (CMB lensing convergence kernel)
//   KP[shear_nbin][nell][npts]: P_delta(k, a) at k = (l + 1/2)/chi(a)
//
// Units: chi(a) = fK and dchida in c/H0 (flat cosmology: f_K(chi) =
// chi), k in H0/c, P_delta in (c/H0)^3; C_l^ks is dimensionless.
//
// Ell prefactor: [l*(l+1)/(l+0.5)^2] * [sqrt((l-1)*l*(l+1)*(l+2))/(l+0.5)^2]
//   = product of the convergence (spin-0) and shear (spin-2) field
//     prefactors (1812.05995 eqs 74-79)
//
// Cache invalidation:
// none here - every input arrives precomputed; the
// warm-up prelude initializes the lazily-built statics of the kernel and
// power-spectrum functions single-threaded before the parallel regions.
//
// Parameters:
//   cn_all - quadrature nodes per source bin [shear_nbin] with precomputed
//            cosmological quantities (scale factor, chi, D, H/H0, dchi/da)
//   lx     - array of multipole values, length nell
//   nell   - number of multipole values
//   table  - out: CMB-lensing x shear Limber C_l^ks [shear_nbin][nell]
//
// Returns:
//   nothing; the result is written into table
// ---------------------------------------------------------------------------
static void C_ks_tomo_limber_work(
    const cosmo_nodes* cn_all,  // quadrature nodes per source bin [shear_nbin]
    const double* lx,           // multipole values (length nell)
    const int nell,             // number of multipole values
    double** table              // out: C_l^ks [shear_nbin][nell]
  )
{
  halo_IA_unsupported("C_ks_tomo_limber_work");
  // -----------------------------------------------------------------------
  // Warm up all functions that lazily initialize internal static tables.
  // Must be called single-threaded before any parallel region touches them.
  // -----------------------------------------------------------------------
  {
    const cosmo_nodes* cn = &cn_all[0];
    const double a    = cn->data[CN_A][0];
    const double fK   = cn->data[CN_FK][0];
    const double hoh0 = cn->data[CN_HOVERH0][0];
    const double gf   = cn->data[CN_GROWFAC][0];
    const double ell  = lx[0] + 0.5;
    (void) W_kappa(a, fK, 0);
    (void) W_source(a, 0, hoh0);
    (void) IA_A1_Z1(a, gf, 0);
    (void) W_k(a, fK);
    (void) Pdelta(ell/fK, a);
  }

  const int npts = cn_all[0].npts;

  double*** WC = (double***) malloc3d(3, redshift.shear_nbin, npts);
  double*** KP = (double***) malloc3d(redshift.shear_nbin, nell, npts);

  #pragma omp parallel
  {
    // -----------------------------------------------------------------------
    // Precompute: radial weights and IA amplitude per (bin, quadrature point)
    // -----------------------------------------------------------------------
    #pragma omp for collapse(2) schedule(static) nowait
    for (int bin = 0; bin < redshift.shear_nbin; bin++) {
      for (int node = 0; node < npts; node++) {
        const cosmo_nodes* cn = &cn_all[bin];
        const double a    = cn->data[CN_A][node];
        const double fK   = cn->data[CN_FK][node];
        const double hoh0 = cn->data[CN_HOVERH0][node];
        const double gf   = cn->data[CN_GROWFAC][node];
        WC[0][bin][node] = W_kappa(a, fK, bin);
        WC[1][bin][node] = W_source(a, bin, hoh0)*IA_A1_Z1(a, gf, bin);
        WC[2][bin][node] = W_k(a, fK);
      }
    }
    // -----------------------------------------------------------------------
    // Precompute: P(k, a) per (bin, ell, quadrature point). The bin index
    // matters because each bin has its own quadrature nodes.
    // -----------------------------------------------------------------------
    #pragma omp for collapse(3) schedule(static)
    for (int bin = 0; bin < redshift.shear_nbin; bin++) {
      for (int i = 0; i < nell; i++) {
        for (int node = 0; node < npts; node++) {
          const cosmo_nodes* cn = &cn_all[bin];
          const double a   = cn->data[CN_A][node];
          const double fK  = cn->data[CN_FK][node];
          const double ell = lx[i] + 0.5;
          KP[bin][i][node] = Pdelta(ell/fK, a);
        }
      }
    }
  }

  // -----------------------------------------------------------------------
  // Main integration loop.
  // The row pointers are hoisted before the node loop, so its index
  // walks each row contiguously (vector loads instead of gathers);
  // restrict separately promises no aliasing between rows written and
  // rows read, so the compiler skips conservative reload checks.
  // -----------------------------------------------------------------------
  #pragma omp parallel for collapse(2) schedule(static)
  for (int i = 0; i < nell; i++) {
    for (int bin = 0; bin < redshift.shear_nbin; bin++) {
      const double* restrict fK     = cn_all[bin].data[CN_FK];
      const double* restrict dchida = cn_all[bin].data[CN_DCHIDA];
      const double* restrict wt     = cn_all[bin].data[CN_WT];
      const double* restrict PK     = KP[bin][i];
      const double* restrict WK1    = WC[0][bin];
      const double* restrict WS1    = WC[1][bin];
      const double* restrict WKC    = WC[2][bin];
      const double l = lx[i];
      const double ell = l + 0.5;
      const double ell2 = ell*ell;
      const double ell_pf1 = l*(l + 1.)/ell2;
      const double tmp = (l - 1.)*l*(l + 1.)*(l + 2.);
      // spin-2 shear has no l < 2 modes: tmp <= 0 there, prefactor 0
      const double ell_pf2 = (tmp > 0) ? sqrt(tmp)/ell2 : 0.0;
      const double ell_pf = ell_pf1*ell_pf2;
      double sum = 0.0;
      #pragma omp simd reduction(+:sum)
      for (int node = 0; node < npts; node++) {
        const double amp = (dchida[node]/(fK[node]*fK[node]))*ell_pf;
        sum += int_for_C_ks_tomo_limber_core(PK[node],
                                             WK1[node],
                                             WKC[node],
                                             WS1[node]) * amp * wt[node];
      }
      table[bin][i] = sum;
    }
  }
  free(WC);
  free(KP);
}

// ---------------------------------------------------------------------------
// Batch computation of CMB-lensing x shear C_l at arbitrary multipole
// values. Same design as C_ss_tomo_limber_nointerp_ells (cosmo2D.c): takes
// an arbitrary array of ell values and writes results indexed 0..nell-1.
//
// Cache invalidation:
// the static Gauss-Legendre table gl_table, whose size is selected by
// abs(Ntable.high_def_integration) and cmb.integration_accuracy_ks
// (one panel per source bin), rebuilds when Ntable.random changes; the
// per-bin cosmo_nodes are rebuilt on every call (they depend on the
// current cosmology).
//
// Parameters:
//   ells    - array of multipole values, length nell (need not be integers)
//   nell    - number of multipole values
//   NSIZE   - number of source tomographic bins (= redshift.shear_nbin;
//             the CMB is a single source plane, so one spectrum per bin)
//   out     - out: CMB-lensing x shear C_l^ks [NSIZE][nell], indexed
//             as out[nz][i]
//
// Returns:
//   nothing; the result is written into out
// ---------------------------------------------------------------------------
void C_ks_tomo_limber_nointerp_ells(
    const double* ells,  // array of multipole values (length nell)
    const int nell,      // number of multipole values
    const int NSIZE,     // number of source tomographic bins (= shear_nbin)
    double** out         // out: C_l^ks [NSIZE][nell], out[nz][i]
  )
{
  // Validation: a nonempty batch of finite multipoles l >= 0.
  if (!ells || !out || nell <= 0) {
    log_fatal("C_ks_tomo_limber_nointerp_ells: invalid multipole batch");
    exit(1);
  }
  for (int i = 0; i < nell; i++) {
    if (!(ells[i] >= 0.0) || !isfinite(ells[i])) {
      log_fatal("C_ks_tomo_limber_nointerp_ells: invalid multipole");
      exit(1);
    }
  }
  static gsl_integration_glfixed_table* gl_table = NULL;
  static uint64_t cache[MAX_SIZE_ARRAYS];
  // The probe multiplier and integration level jointly set the node count.
  static double cached_boost = NAN;
  static int cached_hdi = INT_MIN;
  if (NULL == gl_table || fdiff2(cache[0], Ntable.random) ||
      cached_boost != cmb.integration_accuracy_ks ||
      cached_hdi != Ntable.high_def_integration) {
    const int hdi = abs(Ntable.high_def_integration);
    const int szint = (0 == hdi) ? 64 :
                         (1 == hdi) ? 128 :
                         (2 == hdi) ? 256 :
                         (3 == hdi) ? 512 :
                         (4 == hdi) ? 1024 :
                         (5 == hdi) ? 2048 :
                         (6 == hdi) ? 4096 : 8192;
    if (NULL != gl_table) {
      gsl_integration_glfixed_table_free(gl_table);
    }
    gl_table = malloc_gslint_glfixed_scaled(szint, cmb.integration_accuracy_ks,
        1, "integration_accuracy_ks");
    cache[0] = Ntable.random;
    cached_boost = cmb.integration_accuracy_ks;
    cached_hdi = Ntable.high_def_integration;
  }

  if (NSIZE <= 0 || NSIZE != redshift.shear_nbin) {
    log_fatal("NSIZE = %d != shear_nbin = %d", NSIZE, redshift.shear_nbin);
    exit(1);
  }

  cosmo_nodes cn_all[redshift.shear_nbin];
  for (int bin = 0; bin < redshift.shear_nbin; bin++) {
    const double amin = amin_source(bin);
    const double amax = amax_source(bin);
    if (!(amin>0) || !(amin<1) || !(amax>0) || !(amax<1)) {
      log_fatal("0 < amin/amax < 1 not true");
      exit(1);
    }
    cn_all[bin] = create_cosmo_nodes(amin, amax, gl_table);
  }
  for (int q = 1; q < redshift.shear_nbin; q++) {
    if (cn_all[q].npts != cn_all[0].npts) {
      log_fatal("inconsistent quadrature size");
      exit(1);
    }
  }

  C_ks_tomo_limber_work(cn_all, ells, nell, out);

  for (int bin = 0; bin < redshift.shear_nbin; bin++) {
    free_cosmo_nodes(&cn_all[bin]);
  }
}

// ---------------------------------------------------------------------------
// Batch CMB-lensing x shear Limber C_l at the integer multipoles
// l = lmin..lmax-1, written at their own index: Cl[nz][l]. Thin wrapper
// around C_ks_tomo_limber_nointerp_ells.
//
// Example: w_ks_tomo calls it with lmin = 1 and lmax = Ntable.LMIN_tab
// for the multipoles below the interpolation table; Cl[nz][0] is left
// untouched. The output carries no CMB beam or pixel window (w_ks_tomo
// applies it).
//
// Parameters:
//   lmin  - first multipole (inclusive)
//   lmax  - last multipole (exclusive)
//   NSIZE - number of source tomographic bins (= shear_nbin)
//   Cl    - out: CMB-lensing x shear C_l^ks [NSIZE][>= lmax], indexed
//           Cl[nz][l]
//
// Returns:
//   nothing; the result is written into Cl
// ---------------------------------------------------------------------------
void C_ks_tomo_limber_nointerp_batch(
    const int lmin,   // first multipole (inclusive)
    const int lmax,   // last multipole (exclusive)
    const int NSIZE,  // number of source tomographic bins (= shear_nbin)
    double** Cl       // out: C_l^ks [NSIZE][>=lmax], Cl[nz][l]
  )
{
  // Validation: 0 <= lmin < lmax, one or more bins and an output array.
  if (lmin < 0 || lmax <= lmin || NSIZE <= 0 || !Cl) {
    log_fatal(
        "C_ks_tomo_limber_nointerp_batch: invalid multipole range or output");
    exit(1);
  }
  const int nell = lmax - lmin;
  double* lx = (double*) malloc1d(nell);
  for (int i=0; i<nell; i++) {
    lx[i] = (double)(lmin + i);
  }

  double** tmp = (double**) malloc2d(NSIZE, nell);

  C_ks_tomo_limber_nointerp_ells(lx, nell, NSIZE, tmp);

  for (int k = 0; k < NSIZE; k++) {
    for (int i = 0; i < nell; i++) {
      Cl[k][lmin+i] = tmp[k][i];
    }
  }

  free(tmp);
  free(lx);
}

// ---------------------------------------------------------------------------
// Batch computation of the scale-cut derivative dC_ks/dlnk on a
// (ln k, ell) grid, the input of the k_max scale-cut criterion of
// arXiv:2011.06469 (see dC_ss_dlnk_tomo_limber_work, cosmo2D.c).
//
// In the Limber integral each scale factor maps one-to-one onto
// k = (l + 1/2)/chi(a), so dC_ks/dlnk at a given (k, ell) is the per-chi
// C_ks integrand core/fK^2 evaluated at the single node with
// chi(a) = (l + 1/2)/k, times |dchi/dlnk| = chi: the per-node amplitude
// is 1/fK.
//
// Equivalently, it is the quadrature's per-a amplitude dchida/fK^2 times
// |da/dlnk| = fK/dchida - the dchida cancels. There is no quadrature sum
// here - every (k, ell, source bin) output is one core evaluation.
//
// Same integrand as C_ks_tomo_limber_work: (W_kappa - W_source*IA_A1) *
// W_k * P_delta with the spin-0 x spin-2 ell prefactor pf1*pf2
// (1812.05995 eqs 74-79). The ks cross keeps the NLA term under every IA
// model, so there is no EE/BB split and no TATT kernel table - one
// component per source bin.
//
// Unlike ss, the source support differs per bin (amin_source,
// amax_source vary with b), so the kernels are gated per (bin, node): a
// node whose scale factor falls outside bin b's support keeps that bin's
// kernels zero, and its output is exactly 0.
//
// With normalize = 0 the output is dC_ks/dlnk itself - what the
// real-space dlnw_ks machinery needs, since it Legendre-sums dC over ell
// before normalizing by w_ks(theta).
//
// With normalize = 1 the function also computes C_ks(ell, bin) - the
// same per-bin Gauss-Legendre quadrature as C_ks_tomo_limber_work - and
// writes dlnC_ks/dlnk = dC/C: one thread team computes the C_ks rows and
// then fills the dC rows, dividing each one right after filling it,
// while it is still cache-hot.
//
// fK = chi(a) throughout, in c/H0 units: the comoving angular diameter
// distance only in a flat cosmology (f_K(chi) = chi), as in the ss case.
//
// Cache invalidation:
// none - no static state; every call recomputes
// from its arguments after its own single-threaded warm-up.
//
// Parameters:
//   lnkx      - ln k grid values (length nlnk), k in (Mpc/h)^-1
//   nlnk      - number of ln k grid values
//   lx        - multipole values (length nell)
//   nell      - number of multipole values
//   NSIZE     - number of source tomographic bins (= shear_nbin)
//   normalize - 1: write dlnC = dC/C_ks; 0: write dC
//   table     - out: dC_l^ks/dln k, or with normalize = 1 dln C_l^ks/dln k
//               [NSIZE][nlnk][nell]
//
// Returns:
//   nothing; the result is written into table
// ---------------------------------------------------------------------------
void dC_ks_dlnk_tomo_limber_work(
    const double* lnkx,  // ln k grid values (length nlnk), k in (Mpc/h)^-1
    const int nlnk,      // number of ln k grid values
    const double* lx,    // multipole values (length nell)
    const int nell,      // number of multipole values
    const int NSIZE,     // number of source tomographic bins (= shear_nbin)
    const int normalize, // 1: write dlnC = dC/C_ks; 0: write dC
    double*** table      // out: dC_l^ks/dln k (or dln C_l^ks/dln k)
                         // [NSIZE][nlnk][nell]
  )
{
  halo_IA_unsupported("dC_ks_dlnk_tomo_limber_work");
  if (NSIZE <= 0 || NSIZE != redshift.shear_nbin) {
    log_fatal("NSIZE = %d != shear_nbin = %d", NSIZE, redshift.shear_nbin);
    exit(1);
  }
  if (nlnk <= 0 || nell <= 0 || nlnk > INT_MAX/nell) {
    log_fatal("invalid k by ell grid size %d by %d", nlnk, nell);
    exit(1);
  }

  if (NULL == lnkx || NULL == lx || NULL == table) {
    log_fatal("dC_ks_dlnk_tomo_limber_work: missing grid or output");
    exit(1);
  }
  for (int i = 0; i < nlnk; i++) {
    if (!isfinite(lnkx[i])) {
      log_fatal("dC_ks_dlnk_tomo_limber_work: nonfinite log k");
      exit(1);
    }
  }
  for (int i = 0; i < nell; i++) {
    if (!isfinite(lx[i]) || lx[i] < 0.0) {
      log_fatal("dC_ks_dlnk_tomo_limber_work: invalid multipole");
      exit(1);
    }
  }

  // per-bin source support, plus the union window that gates whether a
  // node is worth computing at all (outside it no bin contributes)
  double aminb[redshift.shear_nbin];
  double amaxb[redshift.shear_nbin];
  double aminw = 1.0;
  double amaxw = 0.0;
  for (int bin = 0; bin < redshift.shear_nbin; bin++) {
    aminb[bin] = amin_source(bin);
    amaxb[bin] = amax_source(bin);
    if (!(aminb[bin]>0) || !(aminb[bin]<1) ||
        !(amaxb[bin]>0) || !(amaxb[bin]<1)) {
      log_fatal("0 < amin/amax < 1 not true");
      exit(1);
    }
    aminw = fmin(aminw, aminb[bin]);
    amaxw = fmax(amaxw, amaxb[bin]);
  }

  // -----------------------------------------------------------------------
  // Warm up all functions that lazily initialize internal static tables.
  // Must be called single-threaded before any parallel region touches them.
  // -----------------------------------------------------------------------
  {
    const double a = 0.5*(aminw + amaxw); // inside the source support
    struct chis chidchi = chi_all(a);
    const double fK   = chidchi.chi; // flat cosmology: f_K(chi) = chi
    const double hoh0 = hoverh0v2(a, chidchi.dchida);
    const double gf   = growfac(a);
    const double ell  = lx[0] + 0.5;
    (void) a_chi(fK);
    (void) f_K(fK);
    (void) W_kappa(a, fK, 0);
    (void) W_source(a, 0, hoh0);
    (void) IA_A1_Z1(a, gf, 0);
    (void) W_k(a, fK);
    (void) Pdelta(ell/fK, a);
  }

  // -----------------------------------------------------------------------
  // Allocate precomputed arrays (one entry per node p = f*nell + i)
  // -----------------------------------------------------------------------
  const int npts = nlnk*nell;

  double* AMP = (double*) malloc1d(npts);
  double* PKn = (double*) malloc1d(npts);
  double*** WC = (double***) malloc3d(3, redshift.shear_nbin, npts);
  zero3d(WC, 3, redshift.shear_nbin, npts);

  // -----------------------------------------------------------------------
  // Quadrature-side precompute (only when normalizing): C_ks needs its own
  // Gauss-Legendre node set along the line of sight, because the C_ell sum
  // runs over quadrature nodes, not (k, ell) grid nodes.
  //
  // Same machinery and layouts as C_ks_tomo_limber_work: per-bin
  // cosmo_nodes (the integration limits differ per source bin), radial
  // weights per (source bin, node) in WCq, P_delta per (bin, ell, node) in
  // KPq (there k = (l + 1/2)/chi varies with ell at fixed node, so KPq
  // keeps the ell dimension the grid-side PKn does not need)
  // -----------------------------------------------------------------------
  gsl_integration_glfixed_table* gl_table = NULL;
  cosmo_nodes cn_all[redshift.shear_nbin];
  int cnpts = 0;
  double*** WCq = NULL;
  double*** KPq = NULL;
  double** CKS = NULL;
  if (1 == normalize) {
    // the rule of C_ks_tomo_limber_work: the ladder times
    // integration_accuracy_ks, one panel per source bin
    const int hdi = abs(Ntable.high_def_integration);
    const int szint = (0 == hdi) ? 64 :
                         (1 == hdi) ? 128 :
                         (2 == hdi) ? 256 :
                         (3 == hdi) ? 512 :
                         (4 == hdi) ? 1024 :
                         (5 == hdi) ? 2048 :
                         (6 == hdi) ? 4096 : 8192;
    gl_table = malloc_gslint_glfixed_scaled(szint, cmb.integration_accuracy_ks,
        1, "integration_accuracy_ks");
    for (int bin = 0; bin < redshift.shear_nbin; bin++) {
      cn_all[bin] = create_cosmo_nodes(aminb[bin], amaxb[bin], gl_table);
    }
    for (int q = 1; q < redshift.shear_nbin; q++) {
      if (cn_all[q].npts != cn_all[0].npts) {
        log_fatal("inconsistent quadrature size");
        exit(1);
      }
    }
    cnpts = cn_all[0].npts;
    WCq = (double***) malloc3d(3, redshift.shear_nbin, cnpts);
    KPq = (double***) malloc3d(redshift.shear_nbin, nell, cnpts);
    CKS = (double**) malloc2d(NSIZE, nell);
    #pragma omp parallel
    {
      #pragma omp for collapse(2) schedule(static) nowait
      for (int bin = 0; bin < redshift.shear_nbin; bin++) {
        for (int node = 0; node < cnpts; node++) {
          const cosmo_nodes* cn = &cn_all[bin];
          const double a    = cn->data[CN_A][node];
          const double fK   = cn->data[CN_FK][node];
          const double hoh0 = cn->data[CN_HOVERH0][node];
          const double gf   = cn->data[CN_GROWFAC][node];
          WCq[0][bin][node] = W_kappa(a, fK, bin);
          WCq[1][bin][node] = W_source(a, bin, hoh0)*IA_A1_Z1(a, gf, bin);
          WCq[2][bin][node] = W_k(a, fK);
        }
      }
      #pragma omp for collapse(3) schedule(static)
      for (int bin = 0; bin < redshift.shear_nbin; bin++) {
        for (int i = 0; i < nell; i++) {
          for (int node = 0; node < cnpts; node++) {
            const cosmo_nodes* cn = &cn_all[bin];
            const double a   = cn->data[CN_A][node];
            const double fK  = cn->data[CN_FK][node];
            const double ell = lx[i] + 0.5;
            KPq[bin][i][node] = Pdelta(ell/fK, a);
          }
        }
      }
    }
  }

  // -----------------------------------------------------------------------
  // Precompute per node: the dlnk amplitude, P_delta, and the radial
  // weights per source bin (WC, same layout as C_ks_tomo_limber_work;
  // each node has a single k, so P_delta needs no separate ell dimension
  // here). WC entries stay zero for the bins whose source support does
  // not contain the node's scale factor.
  // -----------------------------------------------------------------------
  #pragma omp parallel for collapse(2) schedule(static)
  for (int f = 0; f < nlnk; f++) {
    for (int i = 0; i < nell; i++) {
      const int p = f*nell + i;
      const double l = lx[i];
      const double ell = l + 0.5;
      // the (k, ell) pair selects one Limber node: chi(a) = ell/k, with k
      // converted from h/Mpc to the code's units of H0/c (times
      // cosmology.coverH0 = c/H0 in Mpc/h)
      const double a = a_chi(ell/(exp(lnkx[f])*cosmology.coverH0));
      if (!(a > aminw && a < amaxw)) {
        AMP[p] = 0.0;
        PKn[p] = 0.0;
        continue;
      }
      struct chis chidchi = chi_all(a);
      const double growfac_a = growfac(a);
      const double hoverh0 = hoverh0v2(a, chidchi.dchida);
      const double fK = chidchi.chi; // flat cosmology: f_K(chi) = chi
      const double k = ell/fK;
      const double ell2 = ell*ell;
      const double ell_pf1 = l*(l + 1.)/ell2;
      const double tmp = (l - 1.)*l*(l + 1.)*(l + 2.);
      // spin-2 shear has no l < 2 modes: tmp <= 0 there, prefactor 0
      const double ell_pf2 = (tmp > 0) ? sqrt(tmp)/ell2 : 0.0;
      AMP[p] = (ell_pf1*ell_pf2)/fK;
      for (int bin = 0; bin < redshift.shear_nbin; bin++) {
        if (!(a > aminb[bin] && a < amaxb[bin])) {
          continue; // outside bin b's source support: kernels stay 0
        }
        WC[0][bin][p] = W_kappa(a, fK, bin);
        WC[1][bin][p] = W_source(a, bin, hoverh0)*IA_A1_Z1(a, growfac_a, bin);
        WC[2][bin][p] = W_k(a, fK);
      }
      PKn[p] = Pdelta(k, a);
    }
  }

  // -----------------------------------------------------------------------
  // Main fill loop.
  //
  // Where the derivative differs from C_ks: in C_ks_tomo_limber_work each
  // output is a quadrature sum over the line of sight,
  //
  //   C_ks(l) = sum_p core(p) * (dchida[p]/fK[p]^2) * ell_prefactor * wt[p],
  //
  // because every scale factor contributes to one C_ell. Here each output
  // is one core evaluation with no reduction,
  //
  //   dC_ks/dlnk(k, l) = core(p(k, l)) * ell_prefactor / fK,
  //
  // because at fixed ell the Limber relation k = (l + 1/2)/chi picks a
  // single node p(k, l), and changing variables from a to ln k multiplies
  // the per-a integrand core * (dchida/fK^2) by |da/dlnk| = fK/dchida:
  // the dchida cancels and one power of 1/fK survives (2011.06469 eq 17).
  //
  // AMP carries that per-node amplitude, with AMP = 0 marking nodes
  // outside every bin's source support and zeroed WC kernels marking the
  // per-bin exclusions. The core function and its inputs (WC, PKn) are
  // exactly the ones the C_ell sum uses: only the amplitude and the
  // absence of the sum differ.
  //
  // When normalizing, one thread team does everything: its first loop
  // computes the C_ks rows (the quadrature sum below, one row per source
  // bin - C_ks does not depend on k, so each row serves every f).
  //
  // After the loop's implicit barrier the same team fills the dC rows and
  // divides each one to dlnC = dC/C while it is still cache-hot. No
  // intermediate dC table exists and no pass re-reads the output.
  //
  // Memory access:
  // - The row pointers are hoisted before the inner loops, so the inner
  //   index walks each row contiguously (vector loads instead of
  //   gathers).
  // - restrict is a promise to the compiler that, inside the loop, no
  //   other pointer reaches the same memory. Without it the compiler
  //   must assume that a store through out may change the values read
  //   through PK or WK1, and reload them after every store; with it,
  //   no reload is needed and the loop vectorizes.
  // - Rows that may legally alias are const and only read.
  // -----------------------------------------------------------------------
  #pragma omp parallel
  {
  if (1 == normalize) { // C_ks rows first: the division below reads them
    #pragma omp for collapse(2) schedule(static)
    for (int bin = 0; bin < NSIZE; bin++) {
      for (int i = 0; i < nell; i++) {
        const double* restrict fKq    = cn_all[bin].data[CN_FK];
        const double* restrict dchida = cn_all[bin].data[CN_DCHIDA];
        const double* restrict wtq    = cn_all[bin].data[CN_WT];
        const double* restrict PKq    = KPq[bin][i];
        const double* restrict WK1q   = WCq[0][bin];
        const double* restrict WS1q   = WCq[1][bin];
        const double* restrict WKCq   = WCq[2][bin];
        const double l = lx[i];
        const double ell = l + 0.5;
        const double ell2 = ell*ell;
        const double ell_pf1 = l*(l + 1.)/ell2;
        const double tmp = (l - 1.)*l*(l + 1.)*(l + 2.);
        // spin-2 shear has no l < 2 modes: tmp <= 0 there, prefactor 0
        const double ell_pf2 = (tmp > 0) ? sqrt(tmp)/ell2 : 0.0;
        const double ell_pf = ell_pf1*ell_pf2;
        double sum = 0.0;
        #pragma omp simd reduction(+:sum)
        for (int node = 0; node < cnpts; node++) {
          const double ampq = (dchida[node]/(fKq[node]*fKq[node]))*ell_pf;
          sum += int_for_C_ks_tomo_limber_core(PKq[node],
                                               WK1q[node],
                                               WKCq[node],
                                               WS1q[node]) * ampq * wtq[node];
        }
        CKS[bin][i] = sum;
      }
    } // implicit barrier: C_ks rows complete before any division below
  }
  #pragma omp for collapse(2) schedule(static)
  for (int bin = 0; bin < NSIZE; bin++) {
    for (int f = 0; f < nlnk; f++) {
      const double* restrict amp = &AMP[f*nell];
      const double* restrict PK  = &PKn[f*nell];
      const double* restrict WK1 = &WC[0][bin][f*nell];
      const double* restrict WS1 = &WC[1][bin][f*nell];
      const double* restrict WKC = &WC[2][bin][f*nell];
      double* restrict out = table[bin][f];
      #pragma omp simd
      for (int i = 0; i < nell; i++) {
        out[i] = int_for_C_ks_tomo_limber_core(PK[i],
                                               WK1[i],
                                               WKC[i],
                                               WS1[i]) * amp[i];
      }
      if (1 == normalize) { // dlnC = dC/C, dividing while the row is
        // cache-hot; a near-zero dC passes through and a near-zero C gives
        // 0, so the ratio never blows up where the spectrum vanishes
        const double* restrict cks = CKS[bin];
        #pragma omp simd
        for (int i = 0; i < nell; i++) {
          const double dCKS = out[i];
          const double CKSv = (fabs(dCKS) > 1e-30) ? cks[i] : 1.0;
          out[i] = (fabs(CKSv) > 1e-30) ? dCKS/CKSv : 0.0;
        }
      }
    }
  }
  } // end of the parallel region
  free(AMP);
  free(PKn);
  free(WC);
  if (1 == normalize) {
    free(CKS);
    free(WCq);
    free(KPq);
    for (int bin = 0; bin < redshift.shear_nbin; bin++) {
      free_cosmo_nodes(&cn_all[bin]);
    }
    gsl_integration_glfixed_table_free(gl_table);
  }
}

// ---------------------------------------------------------------------------
// Shared state between C_ks_tomo_limber (which builds the interpolation table)
// and C_ks_tomo_limber_fill (which reads it to fill Cl arrays at ~100k ell
// values for real-space correlation functions).
//
//   tab     - pointer to the cached table[shear_nbin][nell]
//             (owned by C_ks_tomo_limber's static)
//   lim[0]  - log(l_min) of the interpolation grid
//   lim[1]  - log(l_max) of the interpolation grid
//   lim[2]  - uniform spacing in log(l): (lim[1] - lim[0]) / (nell - 1)
//   nell    - number of grid points in the interpolation table
//   nbin    - bin count of the allocated table
// ---------------------------------------------------------------------------
static struct {
  double** tab;
  double lim[3];
  int nell;
  int nbin;
} ks_ = {0};

// ---------------------------------------------------------------------------
// CMB-lensing x shear angular power spectrum C_l with interpolation.
// Builds the (source bin, log ell) table with one
// C_ks_tomo_limber_nointerp_ells call (log-spaced grid,
// Ntable.N_ell[NODES_DENSE] points covering l = LMIN_tab..LMAX), then
// caches it for subsequent lookups. Returns the interpolated value at
// the requested l via interpol1d.
//
// The same design as C_gk_tomo_limber, with one row per source bin: see
// its header for why the table travels to C_ks_tomo_limber_fill through
// a file-scope struct (here ks_), and its body for the optional coarse
// grid (Ntable.N_ell[NODES_COARSE]: exact quadrature on the coarse
// nodes, cubic-spline upsampling onto the unchanged N_ell nodes).
//
// Cache invalidation:
// - the static table and grid limits rebuild when the table is NULL,
//   Ntable.random changes or the source-bin count redshift.shear_nbin
//   changes
// - the values refill when any of these change: cosmology.random,
//   nuisance.random_photoz_shear, nuisance.random_ia,
//   redshift.random_shear, Ntable.random, redshift.shear_nbin,
//   cmb.random, the ks quadrature factor or the integration level.
//
// Stored values carry no CMB beam or pixel window; w_ks_tomo multiplies
// its own copy by the beam_cmb/w_pixel filter.
//
// Parameters:
//   l  - multipole moment (continuous; outside the grid the lookup warns
//        and extrapolates). l = 0 goes to the direct quadrature
//        C_ks_tomo_limber_nointerp (no log of 0); a negative or
//        non-finite l exits.
//   ni - source redshift bin (the CMB is a single source plane, so there
//        is no second bin index)
//
// Returns:
//   C_l^ks of source bin ni
// ---------------------------------------------------------------------------
double C_ks_tomo_limber(
    const double l,  // multipole moment (continuous)
    const int ni     // source redshift bin
  )
{
  // Validation: as w_ks_tomo (no halo-model IA, a usable multipole grid).
  halo_IA_unsupported("C_ks_tomo_limber");
  if (Ntable.LMAX <= Ntable.LMIN_tab || Ntable.LMAX >= INT_MAX ||
      Ntable.N_ell[NODES_DENSE] < 2) {
    log_fatal("invalid CMB multipole grid (LMAX = %d)", Ntable.LMAX);
    exit(1);
  }
  if (redshift.shear_nbin <= 0) {
    log_fatal("C_ks_tomo_limber: no shear bins are installed");
    exit(1);
  }
  static uint64_t cache[MAX_SIZE_ARRAYS];
  // The probe multiplier and integration level jointly set the node count.
  static double cached_boost = NAN;
  static int cached_hdi = INT_MIN;
  static double** table = NULL;
  static int nell;
  static double lim[3];
  static double* lx = NULL;
  static int ncoarse = 0;  // active internal coarse grid size (0 = off)
  static double dlnc = 0.; // coarse grid spacing in ln(ell)
  static double* lxc = NULL;   // coarse ell nodes
  static int* qidx = NULL;     // fine node -> coarse interval (uniform
  static double* qdel = NULL;  //   grids: precomputed, no search)
  static double** tabc = NULL; // coarse C_ell values
  static double** cspl = NULL; // natural-cubic-spline c coefficients

  // the tables have one row per source bin: cache[5] holds the bin count
  // they were sized and filled with
  const int nc = Ntable.N_ell[NODES_COARSE];
  const int dense = Ntable.N_ell[NODES_DENSE];
  const int coarse = (nc > 3 && nc < dense) ? nc : 0;
  const int rebuild = NULL == table ||
      nell != dense || ncoarse != coarse ||
      fdiff2(cache[4], Ntable.random) ||
      cache[5] != (uint64_t) redshift.shear_nbin;
  if (rebuild) {
    nell = dense;
    lim[0] = log(fmax(Ntable.LMIN_tab, 1.0));
    lim[1] = log(Ntable.LMAX + 1);
    lim[2] = (lim[1] - lim[0])/((double) Ntable.N_ell[NODES_DENSE] - 1.0);

    if (NULL != table) {
      free(table);
    }
    table = (double**) malloc2d(redshift.shear_nbin, Ntable.N_ell[NODES_DENSE]);

    ks_.tab    = table;
    ks_.lim[0] = lim[0];
    ks_.lim[1] = lim[1];
    ks_.lim[2] = lim[2];
    ks_.nell   = nell;
    ks_.nbin   = redshift.shear_nbin;

    if (NULL != lx) {
      free(lx);
    }
    lx = (double*) malloc1d(nell);
    for (int i = 0; i < nell; i++) {
      lx[i] = exp(lim[0] + i*lim[2]);
    }

    // Coarse-grid workspace, the same pieces as in C_gk_tomo_limber
    // (lxc, qidx/qdel, and tabc/cspl with one row per source bin):
    // every allocation lives here, in the Ntable rebuild block; the
    // per-cosmology refill only fills.
    if (NULL != lxc) {
      free(lxc);
      lxc = NULL;
    }
    if (NULL != qidx) {
      free(qidx);
      qidx = NULL;
    }
    if (NULL != qdel) {
      free(qdel);
      qdel = NULL;
    }
    if (NULL != tabc) {
      free(tabc);
      tabc = NULL;
    }
    if (NULL != cspl) {
      free(cspl);
      cspl = NULL;
    }
    ncoarse = coarse;
    if (ncoarse > 0) {
      dlnc = (lim[1] - lim[0]) / ((double) ncoarse - 1.0);
      lxc = (double*) malloc1d(ncoarse);
      for (int i=0; i<ncoarse; i++) {
        lxc[i] = exp(lim[0] + i*dlnc);
      }
      qidx = (int*) malloc1d_int(nell);
      qdel = (double*) malloc1d(nell);
      for (int i=0; i<nell; i++) {
        // fine node i -> coarse interval j and offset qdel, with j
        // clamped onto the last interval against a 1-ulp overshoot at
        // the shared top endpoint (derivation in C_gk_tomo_limber)
        const double r = (double) i * lim[2] / dlnc;
        int j = (int) r;
        if (j > ncoarse - 2) {
          j = ncoarse - 2;
        }
        qidx[i] = j;
        qdel[i] = (r - j) * dlnc; // offset from node j, in ln(ell)
      }
      tabc = (double**) malloc2d(redshift.shear_nbin, ncoarse);
      cspl = (double**) malloc2d(redshift.shear_nbin, ncoarse);
    }
  }

  if (rebuild || fdiff2(cache[0], cosmology.random) ||
      cached_boost != cmb.integration_accuracy_ks ||
      cached_hdi != Ntable.high_def_integration ||
      fdiff2(cache[6], cmb.random) ||
      fdiff2(cache[1], nuisance.random_photoz_shear) ||
      fdiff2(cache[2], nuisance.random_ia) ||
      fdiff2(cache[3], redshift.random_shear) ||
      fdiff2(cache[4], Ntable.random) ||
      cache[5] != (uint64_t) redshift.shear_nbin)
  {
    if (ncoarse > 0) {
      // ---------------------------------------------------------------
      // The internal coarse grid: the strategy of C_gk_tomo_limber
      // (exact quadrature on ncoarse nodes -> spline_coeffs_uniform ->
      // Horner evaluation at the fine offsets -> the unchanged dense
      // table and its fast linear reads; see the block there).
      //
      // This is safe because C_ks is smooth in ln(ell) - both
      // fields are lensing kernels, no galaxy density enters; C_gg
      // keeps the exact grid (see the C_gg_tomo_limber header,
      // cosmo2D.c).
      // ---------------------------------------------------------------
      C_ks_tomo_limber_nointerp_ells(lxc, ncoarse, redshift.shear_nbin, tabc);

      const double hc = dlnc;
      const double inv_hc = 1.0/dlnc;
      #pragma omp parallel for schedule(static)
      for (int nz=0; nz<redshift.shear_nbin; nz++) {
        spline_coeffs_uniform(tabc[nz], ncoarse, hc, cspl[nz]);
      }
      // Upsampling: the cubic S(x_j + dx) = y_j + b dx + c_j dx^2 +
      // d dx^3 in Horner form (b and d derived in C_gk_tomo_limber);
      // qidx/qdel hold each fine node's interval j and offset dx.
      #pragma omp parallel for collapse(2) schedule(static)
      for (int nz=0; nz<redshift.shear_nbin; nz++) {
        for (int i=0; i<nell; i++) {
          const double* restrict y = tabc[nz];
          const double* restrict cc = cspl[nz];
          const int j = qidx[i];
          const double b = (y[j+1] - y[j])*inv_hc
                           - hc*(cc[j+1] + 2.0*cc[j])/3.0;
          const double d = (cc[j+1] - cc[j])/(3.0*hc);
          table[nz][i] = y[j] + qdel[i]*(b + qdel[i]*(cc[j] + qdel[i]*d));
        }
      }
    }
    else {
      C_ks_tomo_limber_nointerp_ells(lx, nell, redshift.shear_nbin, table);
    }

    cache[0] = cosmology.random;
    cached_boost = cmb.integration_accuracy_ks;
    cached_hdi = Ntable.high_def_integration;
    cache[6] = cmb.random;
    cache[1] = nuisance.random_photoz_shear;
    cache[2] = nuisance.random_ia;
    cache[3] = redshift.random_shear;
    cache[4] = Ntable.random;
    cache[5] = (uint64_t) redshift.shear_nbin;
  }

  if (ni < 0 || ni > redshift.shear_nbin - 1) {
    log_fatal("error in selecting bin number ni = %d", ni);
    exit(1);
  }
  if (0.0 == l) {
    return C_ks_tomo_limber_nointerp(l, ni);
  }
  if (!isfinite(l) || l < 0.0) {
    log_fatal("multipole l must be nonnegative and finite");
    exit(1);
  }
  const double lnl = log(l);
  if (lnl < lim[0]) {
    log_warn("l = %e < lmin = %e. Extrapolation adopted", l, exp(lim[0]));
  }
  if (lnl > lim[1]) {
    log_warn("l = %e > lmax = %e. Extrapolation adopted", l, exp(lim[1]));
  }
  return interpol1d(table[ni], nell, lim[0], lim[1], lim[2], lnl);
}

// ---------------------------------------------------------------------------
// Fast batch interpolation of the CMB-lensing x shear C_l table at
// integer multipoles. Called by w_ks_tomo to fill ~100k ell values for the
// Hankel transform C_l -> w_ks(theta); the SIMDe gather path of
// limber_fill_interp (cosmo2D.c) is described at C_gk_tomo_limber_fill.
//
// Requires a serial C_ks_tomo_limber call under the current cosmology,
// nuisance, redshift, CMB accuracy and Ntable settings to refresh ks_.tab
// before the batch fill, including after any sampling change. This reader
// does not refresh the table. The output carries no CMB beam or pixel
// window (w_ks_tomo applies it).
//
// Returns:
//   nothing; the interpolated C_l are written into out at indices
//   lmin..lmax-1
// ---------------------------------------------------------------------------
void C_ks_tomo_limber_fill(
    const int nz,                   // source redshift bin
    const int lmin,                 // first multipole, included
    const int lmax,                 // upper multipole bound, excluded
    const double* restrict ln_ell,  // ln(ell) at each integer multipole
    double* restrict out            // spectrum indexed by multipole
  )
{
  if (NULL == ks_.tab || ks_.nbin != redshift.shear_nbin ||
      nz < 0 || nz >= ks_.nbin || NULL == ln_ell || NULL == out ||
      lmin < 1 || lmax <= lmin || lmax > Ntable.LMAX) {
    log_fatal("C_ks_tomo_limber_fill: invalid table or bin request");
    exit(1);
  }
  const double* tab[1] = { ks_.tab[nz] };
  double* dst[1] = { out };
  limber_fill_interp(1, tab, dst, lmin, lmax, ln_ell,
                     ks_.lim[0], 1.0/ks_.lim[2], ks_.nell);
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// KK = CMB LENSING AUTO
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Scalar integrand for C_kk (CMB lensing convergence auto spectrum).
//
// At the Limber wavenumber k = (l + 1/2)/fK:
//
//   integrand(a) = W_k(a, fK)^2 * P_delta(k, a) * (dchi/da / fK^2)
//                  * [l*(l+1)/(l+0.5)^2]^2
//
// with two powers of the spin-0 convergence ell prefactor, one per
// convergence field (1812.05995 eqs 74-79). The CMB is a single source
// plane, so there is no tomographic bin index, and no CMB beam or pixel
// window enters here.
//
// Units: fK = chi(a) and dchi/da in c/H0 (flat cosmology: f_K(chi) =
// chi), k in H0/c, P_delta in (c/H0)^3; the integrand is dimensionless.
//
// Returns:
//   the Limber integrand at scale factor a (GSL integrand interface)
// ---------------------------------------------------------------------------
double int_for_C_kk_limber(
    double a,     // scale factor, 0 < a < 1
    void* params  // GSL input, first double is the multipole
  )
{
  if (!(a>0) || !(a<1)) {
    log_fatal("a>0 and a<1 not true");
    exit(1);
  }

  double* ar = (double*) params;
  const double l = ar[0];

  struct chis chidchi = chi_all(a);
  const double ell = l + 0.5;
  const double fK = chidchi.chi; // flat cosmology: f_K(chi) = chi
  const double k = ell/fK;
  const double WK = W_k(a, fK);
  const double PK = Pdelta(k,a);

  const double ell_prefactor = l*(l + 1.0)/(ell*ell); // 1812.05995 eqs 74-79

  return WK*WK*PK*(chidchi.dchida/(fK*fK))*ell_prefactor*ell_prefactor;
}

// ---------------------------------------------------------------------------
// Single-ell CMB lensing convergence auto C_l via GSL fixed-order
// Gauss-Legendre quadrature of int_for_C_kk_limber over the scale factor
// range [limits.a_min*(1 + 1e-5), 0.99999], from today to z = 40, plus a
// closed form for the matter between z = 40 and the last-scattering
// surface. The CMB is a single source plane, so no bin limits the range.
//
// With init = 1 the integrand is evaluated once at amin instead, warming
// the statics inside the distance, lensing kernel and power spectrum
// functions so later calls can run inside parallel regions (C_kk_limber
// does this before its parallel table fill).
//
// Cache invalidation:
// the static Gauss-Legendre table gl_table, whose size is selected by
// abs(Ntable.high_def_integration) and cmb.integration_accuracy_kk
// (one panel: today to z = 40), rebuilds when Ntable.random
// changes.
//
// Returns:
//   C_l^kk (integrand value at amin when init = 1); no CMB beam or pixel
//   window is applied
// ---------------------------------------------------------------------------
double C_kk_limber_nointerp(
    const double l,  // angular multipole
    const int init   // 1 warms the kernel, 0 integrates
  )
{
  // Validation: a finite multipole l >= 0.
  if (!(l >= 0.0) || !isfinite(l)) {
    log_fatal("C_kk_limber_nointerp: invalid multipole");
    exit(1);
  }
  static uint64_t cache[MAX_SIZE_ARRAYS];
  // The probe multiplier and integration level jointly set the node count.
  static double cached_boost = NAN;
  static int cached_hdi = INT_MIN;
  static gsl_integration_glfixed_table* gl_table = NULL;

  if (NULL == gl_table || fdiff2(cache[0], Ntable.random) ||
      cached_boost != cmb.integration_accuracy_kk ||
      cached_hdi != Ntable.high_def_integration) {
    const int hdi = abs(Ntable.high_def_integration);
    const int szint = (0 == hdi) ? 64 :
                         (1 == hdi) ? 128 :
                         (2 == hdi) ? 256 :
                         (3 == hdi) ? 512 :
                         (4 == hdi) ? 1024 :
                         (5 == hdi) ? 2048 :
                         (6 == hdi) ? 4096 : 8192;
    if (NULL != gl_table) {
      gsl_integration_glfixed_table_free(gl_table);
    }
    gl_table = malloc_gslint_glfixed_scaled(szint, cmb.integration_accuracy_kk,
        1, "integration_accuracy_kk");
    cache[0] = Ntable.random;
    cached_boost = cmb.integration_accuracy_kk;
    cached_hdi = Ntable.high_def_integration;
  }

  double ar[1] = {l};
  // Endpoints nudged off the exact limits: the distance/growth tables
  // cover [limits.a_min, 1] and the integrand requires a strictly
  // inside (0, 1) - at a = 1, chi -> 0 and the Limber wavenumber
  // k = (l + 1/2)/chi diverges. The relative 1e-5 and the 0.99999 keep
  // every quadrature node inside both domains.
  const double amin = limits.a_min*(1. + 1.e-5);
  const double amax = 0.99999;

  double res = 0.0;
  if (1 == init) {
    res = int_for_C_kk_limber(amin, (void*) ar);
  }
  else {
    gsl_function integrand;
    integrand.params = (void*) ar;
    integrand.function = int_for_C_kk_limber;
    res = gsl_integration_glfixed(&integrand, amin, amax, gl_table);

    // Analytic completion for matter between z = 40 (amin) and the CMB
    // last-scattering surface (z = 1090, a_cmb = 1/1091).
    //
    // In flat cosmology and c/H0 = 1 units, the Limber tail is
    //
    //   C_l^kk(tail) = int_{chi_min}^{chi_cmb} dchi [W_k(chi)^2 / chi^2]
    //                  * P((l + 1/2)/chi, a(chi)) * ell_pf^2,
    //
    // with W_k(chi)/chi = (3/2) Omega_m (1/a) (chi_cmb - chi) / chi_cmb
    // and ell_pf = l(l + 1) / (l + 1/2)^2. Factoring out the geometry:
    //
    //   [W_k^2 / chi^2] * P(k, a)
    //     = (3/2 Omega_m)^2 * ((chi_cmb - chi) / chi_cmb)^2 * [P(k, a) / a^2].
    //
    // For z >= 40, P(k, a) is linear (< 1e-4 nonlinear correction for
    // l <= 2500) and dark energy is negligible, so matter-dominated growth
    // gives D(a) ~ a => P(k, a) ~ a^2, canceling 1/a^2 in W_k^2. Because
    // chi varies by only ~14% from chi(40) to chi(1090), we anchor
    // P(k, a)/a^2 at the boundary amin = a(z = 40) by evaluating W_k and
    // Pdelta directly at amin (using the existing z <= 49.99 P(k, z) table;
    // the 1/a_min^2 factor is already inside W_k(amin, chi_min)^2).
    // Pulling that constant bracket out leaves a pure polynomial in chi:
    //
    //   int_{chi_min}^{chi_cmb} ((chi_cmb - chi) / (chi_cmb - chi_min))^2 dchi
    //     = (chi_cmb - chi_min) / 3,
    //
    // so C_l^kk(tail) = integrand_dchi(amin) * (chi_cmb - chi_min) / 3.
    // The neglected 14% k-drift and radiation growth correction leave
    // < 0.06% residual in total C_l^kk for l <= 400 (vs 0.3-1.3% omitted
    // without the tail). Evaluating integrand_dchi directly avoids dividing
    // by dchi_da(amin).
    const double chi_min = chi(amin);
    const double chi_tail = chi(1./1091.) - chi_min;
    if (chi_tail > 0.0) {
      const double ell = l + 0.5;
      const double wk = W_k(amin, chi_min);
      const double pk = Pdelta(ell/chi_min, amin);
      const double ell_pf = l*(l + 1.0)/(ell*ell);
      const double integrand_dchi = wk*wk*pk/(chi_min*chi_min)*ell_pf*ell_pf;
      res += integrand_dchi*(chi_tail/3.0);
    }
  }
  return res;
}

// ---------------------------------------------------------------------------
// CMB lensing convergence auto power spectrum C_l^kk with interpolation.
//
// Builds a single log-spaced table (Ntable.N_ell[NODES_DENSE] points covering
// l = LMIN_tab..LMAX) filled per ell by C_kk_limber_nointerp inside an
// OpenMP loop, after one single-threaded init call warms the statics.
// There is no tomography, so the table is one-dimensional.
//
// Cache invalidation:
// the table allocation and grid limits rebuild when
// the table is NULL or Ntable.random changes; the values refill after
// every rebuild and when cosmology.random, Ntable.random, cmb.random,
// the kk quadrature factor or the integration level changes.
//
// Parameters:
//   l - multipole moment (continuous; outside the grid the lookup warns
//       and extrapolates). l = 0 goes to the direct quadrature
//       C_kk_limber_nointerp (no log of 0); a negative or non-finite l
//       exits.
//
// Returns:
//   C_l^kk, interpolated from the cached table via interpol1d; no CMB
//   beam or pixel window is applied
// ---------------------------------------------------------------------------
double C_kk_limber(const double l)
{
  // Validation: a usable multipole grid (the conditions of w_gk_tomo).
  if (Ntable.LMAX <= Ntable.LMIN_tab || Ntable.LMAX >= INT_MAX ||
      Ntable.N_ell[NODES_DENSE] < 2) {
    log_fatal("invalid CMB multipole grid (LMAX = %d)", Ntable.LMAX);
    exit(1);
  }
  static uint64_t cache[MAX_SIZE_ARRAYS];
  // The probe multiplier and integration level jointly set the node count.
  static double cached_boost = NAN;
  static int cached_hdi = INT_MIN;
  static double* table = NULL;
  static double lim[3];

  // A table allocated in this call is always filled, also when the keys
  // still hold the values a fill would stamp.
  static int cached_nell = 0;
  const int rebuilt = NULL == table || fdiff2(cache[1], Ntable.random) ||
      cached_nell != Ntable.N_ell[NODES_DENSE];
  if (rebuilt) {
    cached_nell = Ntable.N_ell[NODES_DENSE];
    lim[0] = log(fmax(Ntable.LMIN_tab, 1.0));
    lim[1] = log(Ntable.LMAX + 1);
    lim[2] = (lim[1] - lim[0])/((double) Ntable.N_ell[NODES_DENSE] - 1.0);
    if (NULL != table) {
      free(table);
    }
    table = (double*) malloc1d(Ntable.N_ell[NODES_DENSE]);
  }
  if (rebuilt || fdiff2(cache[0], cosmology.random) ||
      cached_boost != cmb.integration_accuracy_kk ||
      cached_hdi != Ntable.high_def_integration ||
      fdiff2(cache[2], cmb.random) ||
      fdiff2(cache[1], Ntable.random)) {
    (void) C_kk_limber_nointerp(exp(lim[0]), 1); // init static vars
    #pragma omp parallel for schedule(static)
    for (int i=0; i<Ntable.N_ell[NODES_DENSE]; i++) {
      const double lx = exp(lim[0] + i*lim[2]);
      table[i] = C_kk_limber_nointerp(lx, 0);
    }
    cache[0] = cosmology.random;
    cached_boost = cmb.integration_accuracy_kk;
    cached_hdi = Ntable.high_def_integration;
    cache[2] = cmb.random;
    cache[1] = Ntable.random;
  }

  if (0.0 == l) {
    return C_kk_limber_nointerp(l, 0);
  }
  if (!isfinite(l) || l < 0.0) {
    log_fatal("multipole l must be nonnegative and finite");
    exit(1);
  }
  const double lnl = log(l);
  if (lnl < lim[0]) {
    log_warn("l = %e < lmin = %e. Extrapolation adopted", l, exp(lim[0]));
  }
  if (lnl > lim[1]) {
    log_warn("l = %e > lmax = %e. Extrapolation adopted", l, exp(lim[1]));
  }
  return interpol1d(table, Ntable.N_ell[NODES_DENSE],
                    lim[0], lim[1], lim[2], lnl);
}
