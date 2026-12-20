#define _GNU_SOURCE
#include <complex.h>
#include <assert.h>
#include <fftw3.h>
#include <gsl/gsl_sum.h>
#include <gsl/gsl_integration.h>
#include <gsl/gsl_linalg.h>
#include <gsl/gsl_spline.h>
#include <gsl/gsl_math.h>
#include <gsl/gsl_sf.h>
#include <gsl/gsl_errno.h>
#include <limits.h>
#include <math.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
// Use the installed LAPACK declarations, including the Fortran character
// length convention. Builds without the C declarations retain GSL.
#if defined(__has_include)
#if __has_include(<lapack.h>)
#include <lapack.h>
#if __has_include(<openblas_config.h>)
#include <openblas_config.h>
// A negative array size stops a build mixing 32- and 64-bit indices.
typedef char gg_matching_lapack_indices[
    sizeof(lapack_int) == sizeof(blasint) ? 1 : -1];
#endif
#endif
#endif
#include "cosmolike/bias.h"
#include "cosmolike/basics.h"
#include "cfastpt/cfastpt.h"
#include "cosmolike/cosmo3D.h"
#include "cosmolike/cosmo2D.h"
#include "cosmolike/halo_model/halo.h"
#include "cosmolike/halo_model/halo_ia.h"
#include "cosmolike/IA.h"
#include "cosmolike/pt_cfastpt.h"
#include "cosmolike/radial_weights.h"
#include "cosmolike/redshift_spline.h"
#include "cosmolike/structs.h"
#include "cosmolike/nonlimber/cosmo2D_nonlimber_svd.h"
#include "log.c/src/log.h"
#include "cosmolike/nonlimber/cosmo2D_nonlimber.h"
typedef cfftlog_config config;

// ---------------------------------------------------------------------------
// Runtime switch and knobs of the low-rank non-Limber
// galaxy clustering (cosmo2D_nonlimber_interface.cpp init_lowrank_nonlimber_gg;
// the likelihoods read the yaml keys nonlimber_lowrank_gg,
// nonlimber_lowrank_rank and nonlimber_lowrank_lmax). w_gg_tomo keys its
// cache on all three values, so one process can flip the flag and get
// back the FKEM data vector bitwise (the projects' round-trip test).
//
// Validation:
//   flag  - 0 or 1; 1 refuses include_HOD_GX = 1 (the HOD galaxies have
//           no perturbative sqrt(P_g) to factorize, and no non-Limber
//           path at all);
//   nrank - 1..16, the range the rank-convergence sweep of the
//           validation battery exercises; the truncation error falls
//           below the non-Limber early-exit tolerance well inside it;
//   lmax  - 32..Ntable.LMAX: at least two FFTLog blocks of 16, and the
//           Limber splice at lmax needs the interpolation table that
//           covers limits.LMIN_tab (= 20) to Ntable.LMAX.
// ---------------------------------------------------------------------------
void set_lowrank_DD_GG(
    const int flag,   // 0 for FKEM, 1 for low-rank clustering
    const int nrank,  // retained singular modes per lens bin
    const int lmax    // multipole cap for this projection
  )
{
  if (0 != flag && 1 != flag) {
    log_fatal("invalid use_lowrank_DD_GG = %d (0 or 1)", flag);
    exit(1);
  }
  if (nrank < 1 || nrank > 16) {
    log_fatal("invalid lowrank_DD_GG_nrank = %d (1..16)", nrank);
    exit(1);
  }
  if (lmax < 32 || lmax > Ntable.LMAX) {
    log_fatal("invalid lowrank_DD_GG_lmax = %d (32..Ntable.LMAX = %d)",
              lmax, Ntable.LMAX);
    exit(1);
  }
  if (1 == flag && 1 == include_HOD_GX) {
    log_fatal("use_lowrank_DD_GG = 1 requires include_HOD_GX = 0");
    exit(1);
  }
  use_lowrank_DD_GG = flag;
  lowrank_DD_GG_nrank = nrank;
  lowrank_DD_GG_lmax = lmax;
}


// ============================================================================
// [SECTION] LOW-RANK THIN-BIN NON-LIMBER GALAXY CLUSTERING
// ============================================================================
// The low-rank density-density method for thin spectroscopic lens
// bins (use_lowrank_DD_GG = 1).
//
// Reading order in this file = dependency order:
//
//   C_gg_lowrank_decomp_work      the per-bin SVD factor tables
//   C_cl_tomo_lowrank_core        the four-term non-Limber assembly
//   C_cl_tomo_lowrank             the real-space entry (w_gg_tomo)
//   C_gg_tomo_lowrank_ells        the Fourier entry (C_gg_tomo_ells)
//   C_gg_kwindow_white_noise_ells the k-window white-noise projection
//
// Two pieces this method uses live in cosmo2D_nonlimber.c: its
// transform scheduler cfftlog_ells_p2_lowrank, and ggx_stash_store,
// the pair-correction hand-off to the Fourier cross entry.
// ============================================================================

// Number of redshift nodes per lens bin. The cost of the decomposition
// grows as NK*NZ^2, with NK wavenumbers and NZ redshifts.
#define GG_LOWRANK_NZ 128

#ifdef LAPACK_dgesdd
// ---------------------------------------------------------------------------
// Factor one lens bin without copying its weighted power table.
//
// GSL stores M[k][z] by row. LAPACK reads those same bytes by column as
// M^T = V Sigma U^T. With more k than z nodes, job 'O' overwrites M
// with U^T in column order, which is exactly U in our row order. The
// square case overwrites the other factor, so exchange the two owners.
// In both cases the redshift factor needs one in-place transpose.
//
// A workspace query (lwork = -1) writes the required size to work[0].
// The integer scratch is private to this call, including under OpenMP.
//
// Parameters:
//   matrix, vectors - contiguous GSL owners of M and V for one bin
//   sigma           - descending singular values
//   work, lwork     - real scratch and its length, or a size query
//
// Returns:
//   zero on success or the solver status
// ---------------------------------------------------------------------------
static int gg_svd_lapack(
    gsl_matrix** matrix,  // NK by NZ, overwritten with the k factor U
    gsl_matrix** vectors, // NZ by NZ, receives the redshift factor V
    gsl_vector* sigma,    // NZ singular values
    double* work,         // scratch for this bin
    const int lwork       // -1 requests the workspace size
  )
{
  const lapack_int m = GG_LOWRANK_NZ;
  const lapack_int n = (int)(*matrix)->size1;
  const lapack_int length = lwork;
  lapack_int iwork[8*GG_LOWRANK_NZ];
  lapack_int info;
  double unused;
  // For M^T (m by n) with job 'O': when m < n, DGESDD overwrites M with
  // U^T and writes V into left; when m == n, it overwrites M with V and
  // writes U^T into right, which the swap below moves back into *matrix.
  double* left = m == n ? &unused : (*vectors)->data;
  double* right = m == n ? (*vectors)->data : &unused;

  // The outer team already distributes the lens bins. As in
  // ScopedSerialAlgebra, keep OpenMP BLAS serial for this call and
  // restore this worker's thread setting before any return.
#ifdef _OPENMP
  const int team = omp_get_max_threads();
  omp_set_num_threads(1);
#endif
  LAPACK_dgesdd("O", &m, &n, (*matrix)->data, &m, sigma->data,
                left, &m, right, &m, work, &length, iwork, &info);
#ifdef _OPENMP
  omp_set_num_threads(team);
#endif
  if (0 != info || -1 == lwork) {
    return (int)info;
  }
  if (m == n) {
    gsl_matrix* tmp = *matrix;
    *matrix = *vectors;
    *vectors = tmp;
  }
  return gsl_matrix_transpose(*vectors);
}
#endif

// ---------------------------------------------------------------------------
// The per-lens-bin low-rank decomposition of sqrt(P_g(k, z)): the
// factor tables that C_cl_tomo_lowrank turns into rank kernels.
//
// Why a decomposition at all:
//
// The non-Limber projection needs the galaxy spectrum at unequal
// times, P_g(k; z1, z2).
//
// FFTLog can only project a factorized z-dependence: one k-function
// times one z-function per transform row.
//
// FKEM factorizes by construction. It projects the separable linear
// spectrum D(z1) D(z2) P_lin(k) and pushes everything nonlinear into
// a Limber term.
//
// Limber's error shrinks with the width of the radial kernel. For a
// very thin lens bin, that hand-off stays wrong far past the switch
// multipole: the split fails exactly where accuracy was the goal.
//
// The fix: stop demanding one separable term. An SVD writes the full
// nonlinear sqrt(P_g) as a short sum of separable terms,
//
//   sqrt(P_g(k, z)) ~ sum_r sqrtPg_kfactor_r(k) * sqrtPg_zfactor_r(z),
//
// and each term costs one extra FFTLog row.
//
// The unequal-time spectrum is then the geometric mean,
//
//   P_g(k; z1, z2) ~ sqrt(P_g(k, z1)) * sqrt(P_g(k, z2)).
//
// The geometric mean is exact at equal times for a single tracer: at
// z1 = z2 the product is the bin's own P_g. At unequal times it
// assumes the two tracer fields are fully correlated - the method's
// own physical approximation, and the reason the flag is off by
// default.
//
// For a pair of different bins there is a second gap: the declared
// cross spectrum is bilinear in the two bins' bias vectors (the
// cross-pair header, C_gg_cross_tomo_limber_work), which the product
// of two auto square roots does not reproduce. The pair's Limber
// splice restores that difference; raising the rank improves the
// geometric-mean projection, it does not change this model choice.
//
// With it, the projected density-density C_l becomes the square of
// the rank sum, with no Limber hand-off at any multipole below the
// engine's cap (lowrank_DD_GG_lmax).
//
// The weighted matrix:
//
// Per lens bin, on a (k, z) grid, the SVD factorizes
//
//   M[ik][iz] = sqrt(nz_weight(z)) * sqrt(P_g(k, z)) / sqrtPg_zref(k)
//
// into M = U Sigma V^T. Keeping the first
// nrank terms is the best rank-nrank fit to M in least squares
// (Eckart-Young). In terms of S = sqrt(P_g), that means minimizing
// the weighted grid sum
//
//   sum over (k, z) of  w(z) [S(k,z) - S_R(k,z)]^2 / sqrtPg_zref(k)^2,
//
// with S_R the kept rank-nrank sum: both extra factors enter the
// norm. The truncation is optimal for this weighted fit of S on the
// grid; it is not by itself a bound on the error of a C_l or of a
// likelihood built from it (the nrank convergence sweep measures
// those).
//
// The two extra factors steer where the truncation error lands.
//
// nz_weight = n(z)/max n(z) + 1e-10. It cancels in the
// reconstruction: sqrt(w) enters M's columns and divides back out of
// sqrtPg_zfactor below.
//
// Its only job is to tell the SVD which redshifts matter. The fit
// then spends its ranks where n(z) is large, pushing the truncation
// error toward redshifts with few galaxies - favoring, not
// guaranteeing: a finite-rank fit can keep some error where the
// galaxies are. The 1e-10 floor keeps the division finite at the
// support edges.
//
// sqrtPg_zref(k) = |b1(zmean)| * sqrt(Pdelta(k, a_ref)) is a fixed,
// k-only normalization: the same anchor idea as the FKEM pivot (see
// C_cl_tomo).
//
// Dividing each row by it turns the matrix entries into the ratio of
// sqrt(P_g) at z to sqrt(P_g) at the reference. If growth were
// scale-independent, that ratio would not depend on k at all: every
// column of M would be proportional to the same vector, and M would
// be exactly rank 1 - the FKEM separable baseline.
//
// So every higher rank measures a genuine departure from
// separability: massive-neutrino scale-dependent growth, nonlinear
// evolution, the one-loop bias terms.
//
// FKEM picks its pivot to minimize a residual it then ignores. The
// SVD measures that residual and corrects it rank by rank. That is
// why the choice of z_ref barely matters: a different baseline moves
// power between ranks 1 and 2, and the truncated sum compensates. At
// finite rank a residual dependence on the baseline shape and the
// weights remains - part of what the nrank sweep measures.
//
// a_ref follows the same macro as the FKEM pivot
// (COSMO2D_FKEM_PIVOT_Z0 selects z = 0), so one build flag moves
// both baselines consistently.
//
// The b1 factor stays at zmean in both cases. z = 0 can sit outside
// the evolving-bias support, and the factor is an overall per-bin
// k-shape that is multiplied back exactly in sqrtPg_kfactor: it
// conditions the SVD, never the result.
//
// The tracer spectrum:
//
// P_g(k, z) is the one-loop galaxy power spectrum of the Limber gg
// integrand - the same P_gg that C_gg_tomo_limber_work sums, with the
// same per-bin biases and the FPT tables zeroed outside their k range
// - minus one constant.
//
// The Limber integrand subtracts the low-k limits of the quadratic
// templates (the sigma4 terms), so its loop sum vanishes as k -> 0. As
// k -> infinity, where the templates decay, the same subtraction
// leaves the constant
//
//   P_inf = -(sigma4/2) D^4 (b2 + 2 bs2/3)^2  <= 0,
//
// D the growth factor. For a strongly biased sample (|b2| of order
// one) P_inf exceeds b1^2 P_delta above k ~ 0.3 h/Mpc: P_g turns
// negative and sqrt(P_g) stops existing.
//
// So the decomposition factorizes P_g - P_inf, the spectrum with the
// unsubtracted templates. Removing the subtraction is what makes the
// square-root representation possible; the clamp below guards the
// cases where one-loop terms still turn it negative. A constant power
// has equal Limber and non-Limber projections for the full k integral
// (the closure relation of the spherical Bessel functions), so P_inf
// needs no non-Limber term: the full Limber term carries it, and the
// DD term the splice subtracts uses the unsubtracted templates too.
// (The IR k window breaks the closure identity;
// C_gg_kwindow_white_noise_ells restores it.) C_l is then the
// declared one-loop model - geometric-mean unequal times - evaluated
// at finite rank on the numerical grids; the rank truncation is an
// accuracy control on top of that model, not part of it.
//
// The clamp P_g = fmax(P_g, 1e-15 b1^2 Pdelta) is that guard (large
// negative b1 b2 crosses can reach it); when it fires it changes the
// represented spectrum, and its count is log_debug'd per build.
//
// The grids:
//
// k: NK points, uniform in ln k over [lnk0, lnk0 + (NK-1)*dlnkT],
// handed in by the caller. The caller derives the range from its
// FFTLog chi grid and multipole cap, so every one of its queries is
// interior to the table - no extrapolation by construction.
//
// z: GG_LOWRANK_NZ points, uniform over the bin's n(z) support - the
// range where n > 1e-8 max(n) inside the Limber lens range. The
// factors are zero outside; zsupport reports the range so the
// caller's kernels cut the same way.
//
// Parameters:
//   nrank          - SVD ranks kept per lens bin (1..16, validated by
//                    the setter)
//   NK             - number of ln k grid points; NK >= GG_LOWRANK_NZ is
//                    required because the k nodes are the matrix rows
//                    and the common layout requires NK >= NZ
//   lnk0           - ln of the first k grid point, k in units of H0/c
//   dlnkT          - uniform ln k grid spacing
//   sqrtPg_kfactor - out [nbins][nrank][NK]: T_r(k) =
//                    sqrtPg_zref(k) * sigma_r * U[ik][r]
//   sqrtPg_zfactor - out [nbins][nrank][NZ]: Z_r(z) =
//                    V[iz][r] / sqrt(nz_weight(z))
//   zsupport       - out [nbins][2]: the z range of the factors
//
// Returns:
//   nothing; the factor tables and supports are written
// ---------------------------------------------------------------------------
static void C_gg_lowrank_decomp_work(
    const int nrank,          // SVD ranks kept per lens bin
    const int NK,             // number of ln k grid points
    const double lnk0,        // ln k of the first grid point (k in H0/c units)
    const double dlnkT,       // uniform ln k spacing
    double*** sqrtPg_kfactor, // out: k factors T_r(k) of sqrt(P_g)
                              // [nbins][nrank][NK]
    double*** sqrtPg_zfactor, // out: z factors Z_r(z) of sqrt(P_g)
                              // [nbins][nrank][GG_LOWRANK_NZ]
    double** zsupport         // out: the z range of the factors [nbins][2]
  )
{
  const int nbins = redshift.clustering_nbin;
  const int NZ = GG_LOWRANK_NZ;

  if (NK < NZ) {
    log_fatal("NK = %d < NZ = %d: SVD needs rows >= columns",
              NK, NZ);
    exit(1);
  }
  if (nbins <= 0 || nbins > MAX_SIZE_ARRAYS) {
    log_fatal("invalid clustering_nbin = %d", nbins);
    exit(1);
  }

  // -------------------------------------------------------------------------
  // One SVD workspace per bin. The decomposition of the weighted
  // matrix M (NK rows in k, NZ columns in z) is
  //
  //   M = U Sigma V^T.
  //
  // U is NK x NZ: its column r is the k-shape of rank r.
  // Sigma holds the singular values sigma_r: the weight of rank r,
  // sorted largest first - truncation keeps the biggest ones.
  // V is NZ x NZ: its column r is the z-shape of rank r.
  //
  // Rank r contributes sigma_r * U(:,r) * V(:,r)^T: one k-function
  // times one z-function, exactly the separable form FFTLog needs.
  //
  // Both solvers overwrite the input with U. Thus
  // svd_matrix[bin] holds M before the call and U after it.
  // -------------------------------------------------------------------------
  static uint64_t cache[MAX_SIZE_ARRAYS];
  // [2][nbins]: slot 0 holds M (U in place after the SVD), slot 1 holds V
  static gsl_matrix*** svd_mats = NULL;
  // [2][nbins]: slot 0 the singular values, slot 1 the solver scratch
  static gsl_vector*** svd_vecs = NULL;
  static double** kgrid = NULL;          // [1][NK]: one ln k grid, every bin
  static double** zgrid = NULL;          // [nbins][NZ]
  static double** nz_weight = NULL;      // [nbins][NZ]
  static double** sqrtPg_zref = NULL;    // [nbins][NK]

  if (NULL == svd_mats ||
      fdiff2(cache[0], Ntable.random) ||
      cache[1] != (uint64_t) nbins ||
      cache[2] != (uint64_t) nrank ||
      cache[3] != (uint64_t) NK)
  {
    if (NULL != svd_mats) {
      for (int bin=0; bin<(int) cache[1]; bin++) {
        gsl_matrix_free(svd_mats[0][bin]);
        gsl_matrix_free(svd_mats[1][bin]);
        gsl_vector_free(svd_vecs[0][bin]);
        gsl_vector_free(svd_vecs[1][bin]);
      }
      free(svd_mats);
      free(svd_vecs);
      free(kgrid);
      free(zgrid);
      free(nz_weight);
      free(sqrtPg_zref);
    }
    // one block per tree: two top pointers, then the 2*nbins leaf
    // pointers they index (the pointer-view idiom of this section)
    svd_mats = (gsl_matrix***) malloc(2*sizeof(gsl_matrix**)
                                      + 2*(size_t)nbins*sizeof(gsl_matrix*));
    svd_vecs = (gsl_vector***) malloc(2*sizeof(gsl_vector**)
                                      + 2*(size_t)nbins*sizeof(gsl_vector*));
    if (NULL == svd_mats || NULL == svd_vecs) {
      log_fatal("array allocation failed");
      exit(1);
    }
    svd_mats[0] = (gsl_matrix**) (svd_mats + 2);
    svd_mats[1] = svd_mats[0] + nbins;
    svd_vecs[0] = (gsl_vector**) (svd_vecs + 2);
    svd_vecs[1] = svd_vecs[0] + nbins;
    int work_size = NZ;
    for (int bin=0; bin<nbins; bin++) {
      svd_mats[0][bin] = gsl_matrix_alloc(NK, NZ);
      svd_mats[1][bin] = gsl_matrix_alloc(NZ, NZ);
      svd_vecs[0][bin] = gsl_vector_alloc(NZ);
      if (NULL == svd_mats[0][bin] || NULL == svd_mats[1][bin] ||
          NULL == svd_vecs[0][bin]) {
        log_fatal("SVD matrix allocation failed");
        exit(1);
      }
#ifdef LAPACK_dgesdd
      // The bins share a shape. Query once per allocation, then reuse
      // one workspace per bin across cosmologies and thread counts.
      if (0 == bin) {
        double query = 0.0;
        const int info = gg_svd_lapack(&svd_mats[0][0], &svd_mats[1][0],
                                        svd_vecs[0][0], &query, -1);
        if (0 != info ||
            !isfinite(query) ||
            query < 1 ||
            query > INT_MAX) {
          log_fatal("invalid gg SVD workspace size %g (status %d)", query,
                    info);
          exit(1);
        }
        work_size = (int)ceil(query);
      }
#endif
      svd_vecs[1][bin] = gsl_vector_alloc(work_size);
      if (NULL == svd_vecs[1][bin]) {
        log_fatal("SVD workspace allocation failed");
        exit(1);
      }
    }
    kgrid       = (double**) malloc2d(1, NK);
    zgrid       = (double**) malloc2d(nbins, NZ);
    nz_weight   = (double**) malloc2d(nbins, NZ);
    sqrtPg_zref = (double**) malloc2d(nbins, NK);
    cache[0] = Ntable.random;
    cache[1] = (uint64_t) nbins;
    cache[2] = (uint64_t) nrank;
    cache[3] = (uint64_t) NK;
  }

  // readable names for the grouped workspaces (the banner above says
  // what each one is)
  gsl_matrix** const svd_matrix = svd_mats[0]; // M, then U in place
  gsl_matrix** const svd_V      = svd_mats[1]; // V (NZ x NZ)
  gsl_vector** const sigma_r    = svd_vecs[0]; // singular values
  gsl_vector** const svd_work   = svd_vecs[1]; // solver scratch

  const int nonlinear_bias = has_b2_galaxies();
  // the selection term moves the linear-bias part of P_g to
  // b1 - A_sel/3 (has_selection_galaxies); the one-loop terms keep b1
  const int sel = has_selection_galaxies();

  // -------------------------------------------------------------------------
  // Warm up all functions that lazily initialize internal static tables.
  // Must be called single-threaded before any parallel region touches
  // them (the C_gg_tomo_limber_work prelude, trimmed to this function's
  // needs). The tables are process-global, so one outer evaluation at
  // a time owns them (the ownership note at C_cl_tomo_lowrank_core).
  // -------------------------------------------------------------------------
  {
    (void) Pdelta(0.1, 0.9);
    (void) growfac(0.9);
    for (int bin=0; bin<nbins; bin++) {
      (void) nz_lens_photoz(0.5, bin);
      (void) gb1(0.5, bin);
      (void) zmean(bin);
    }
    if (1 == nonlinear_bias) {
      (void) gb2(0.5, 0);
      (void) gbs2(0.5, 0);
      (void) gb3(0.5, 0);
      (void) gbK(0.5, 0);
      FPT_bias_tables();
    }
  }
  // the ln k grid of the FPT tables (no sigma4: this spectrum keeps
  // the templates unsubtracted, see the header comment)
  double limbias[3] = {0.0, 0.0, 0.0};
  if (1 == nonlinear_bias) {
    limbias[0] = log(FPTbias.krange[RANGE_MIN]);
    limbias[1] = log(FPTbias.krange[RANGE_MAX]);
    limbias[2] = (limbias[1] - limbias[0])/FPTbias.N;
  }

  // the uniform ln k grid, shared by every bin
  for (int ik=0; ik<NK; ik++) {
    kgrid[0][ik] = exp(lnk0 + ik*dlnkT);
  }

  // -------------------------------------------------------------------------
  // Where does each bin's z grid live? On the bin's n(z) support, not
  // on the full Limber lens range.
  //
  // The SVD has NZ redshift columns to spend. Spread over the full
  // lens range they would mostly sample redshifts where the bin has
  // no galaxies; a thin bin would keep only a handful of useful
  // columns and the factors would be badly resolved exactly where
  // n(z) lives.
  //
  // So first find the support: sample n(z) on a fine uniform grid
  // (4096 points) across the bin's Limber lens range, record the
  // maximum, and walk inward from both ends until n(z) first exceeds
  // 1e-8 of that maximum. Those two crossing points become
  // zsupport[bin], and the NZ-point uniform z grid is laid between
  // them.
  //
  // The same sweep fills nz_weight = n/max(n) + 1e-10 on that grid:
  // the weight that tells the SVD which redshifts matter (see the
  // header).
  // -------------------------------------------------------------------------
  int support_error[MAX_SIZE_ARRAYS] = {0};
  #pragma omp parallel for schedule(static)
  for (int bin=0; bin<nbins; bin++) {
    const double z_lo_lim = 1.0/amax_lens(bin) - 1.0;
    const double z_hi_lim = 1.0/amin_lens(bin) - 1.0;
    const int nscan = 4096;
    double nscan_val[4096];
    const double dzs = (z_hi_lim - z_lo_lim)/((double) nscan - 1.0);
    double nmax = 0.0;
    for (int m=0; m<nscan; m++) {
      nscan_val[m] = nz_lens_photoz(z_lo_lim + m*dzs, bin);
      if (nscan_val[m] > nmax) {
        nmax = nscan_val[m];
      }
    }
    if (!(nmax > 0.0)) {
      support_error[bin] = 1;
      continue;
    }
    const double ncut = 1.0e-8*nmax;
    int mlo = 0;
    while (mlo < nscan - 1 && nscan_val[mlo] < ncut) {
      mlo++;
    }
    int mhi = nscan - 1;
    while (mhi > 0 && nscan_val[mhi] < ncut) {
      mhi--;
    }
    if (mhi <= mlo) {
      support_error[bin] = 2;
      continue;
    }
    zsupport[bin][0] = z_lo_lim + mlo*dzs;
    zsupport[bin][1] = z_lo_lim + mhi*dzs;
    const double dz = (zsupport[bin][1] - zsupport[bin][0])/((double) NZ - 1.0);
    for (int iz=0; iz<NZ; iz++) {
      const double z = zsupport[bin][0] + iz*dz;
      zgrid[bin][iz] = z;
      // The cubic-spline n(z) reconstruction can undershoot to small
      // negative values near sharp histogram edges (dips of order
      // -1e-5 of max n happen inside real supports).
      //
      // sqrt of a negative weight is NaN, and one bad z node poisons
      // the whole SVD of its bin.
      //
      // The weight only tells the SVD which redshifts matter, and it
      // cancels in the reconstruction - so the undershoot is clamped
      // to zero before the floor is added.
      //
      // The kernels keep the raw spline, exactly as the FKEM density
      // row does.
      const double nz_at_node = nz_lens_photoz(z, bin);
      nz_weight[bin][iz] = fmax(nz_at_node, 0.0)/nmax + 1.0e-10;
    }
  }
  for (int bin=0; bin<nbins; bin++) {
    if (1 == support_error[bin]) {
      log_fatal("n(z) of lens bin %d vanishes on its Limber range", bin);
      exit(1);
    }
    if (2 == support_error[bin]) {
      log_fatal("empty n(z) support of lens bin %d", bin);
      exit(1);
    }
  }

  // the k-only normalization sqrtPg_zref (see the header comment): the
  // reference scale factor follows the FKEM pivot macro, the b1 factor
  // stays at zmean (it is multiplied back exactly in sqrtPg_kfactor)
  double apivd[MAX_SIZE_ARRAYS];
  double b1ref[MAX_SIZE_ARRAYS];
  for (int bin=0; bin<nbins; bin++) {
#ifdef COSMO2D_FKEM_PIVOT_Z0
    apivd[bin] = 1.0;
#else
    apivd[bin] = 1.0/(1.0 + zmean(bin));
#endif
    b1ref[bin] = fabs(gb1(zmean(bin), bin));
    // print the offending value: a zero means the bias never reached
    // the C side (the carma list-to-arma conversion silently zero-fills
    // sequences longer than Armadillo's 16-element preallocation - pass
    // numpy arrays, never plain lists, for > 16 bins), and a NaN means
    // the caller's bias evolution produced one
    if (!(b1ref[bin] > 0.0)) {
      log_fatal("gb1(zmean, bin = %d) = %e: sqrtPg_zref would vanish",
                bin, gb1(zmean(bin), bin));
      exit(1);
    }
  }
  #pragma omp parallel for collapse(2) schedule(static)
  for (int bin=0; bin<nbins; bin++) {
    for (int ik=0; ik<NK; ik++) {
      sqrtPg_zref[bin][ik] = b1ref[bin]*sqrt(Pdelta(kgrid[0][ik], apivd[bin]));
    }
  }

  // -------------------------------------------------------------------------
  // Fill M[ik][iz] = sqrt(w) sqrt(P_g) / zref - the dominant cost of
  // the build (nbins * NK * NZ one-loop P_g evaluations).
  //
  // At fixed redshift the bias factors, growth and redshift weight
  // are common to all k. Pdelta_at_a evaluates that entire row using
  // the run mode already selected by the serial Pdelta warm-up.
  // -------------------------------------------------------------------------
  typedef struct {
    double linear_squared; // includes the selection correction
    double growth_fourth;
    double b1_b2;
    double b2_squared_quarter;
    double b1_bs2;
    double b2_bs2_half;
    double bs2_squared_quarter;
    double b1_b3;
    double twice_b1_bk;
    double floor_factor;
    double sqrt_weight;
  } bias_row;
  double*** power_at_z = (double***) malloc3d(nbins, NZ, NK);
  bias_row* factors = (bias_row*) malloc1d_generic(
      (size_t)nbins*NZ, sizeof(*factors));
  #pragma omp parallel for collapse(2) schedule(static)
  for (int bin=0; bin<nbins; bin++) {
    for (int iz=0; iz<NZ; iz++) {
      const double z = zgrid[bin][iz];
      const double a = 1.0/(1.0 + z);
      Pdelta_at_a(a, kgrid[0], NK, power_at_z[bin][iz]);
      const double b1 = gb1(z, bin);
      const double b1e = (1 == sel) ? b1 - gsel(bin)/3.0 : b1;
      bias_row* row = &factors[(size_t)bin*NZ + iz];
      row->linear_squared = b1e*b1e;
      if (1 == nonlinear_bias) {
        const double gf = growfac(a);
        const double b2 = gb2(z, bin);
        const double bs2 = gbs2(z, bin);
        const double b3 = gb3(z, bin);
        const double bk = gbK(z, bin);
        row->growth_fourth = gf*gf*gf*gf;
        row->b1_b2 = b1*b2;
        row->b2_squared_quarter = 0.25*b2*b2;
        row->b1_bs2 = b1*bs2;
        row->b2_bs2_half = 0.5*b2*bs2;
        row->bs2_squared_quarter = 0.25*bs2*bs2;
        row->b1_b3 = b1*b3;
        row->twice_b1_bk = 2.0*b1*bk;
      }
      row->floor_factor = 1.0e-15*b1*b1;
      row->sqrt_weight = sqrt(nz_weight[bin][iz]);
    }
  }

  // The one-loop templates depend only on k. One interpolation per
  // row serves all redshifts. Each worker writes its own matrix row.
  long nclamp = 0;
  #pragma omp parallel for collapse(2) schedule(static) reduction(+:nclamp)
  for (int bin=0; bin<nbins; bin++) {
    for (int ik=0; ik<NK; ik++) {
      const double lnk = lnk0 + ik*dlnkT;
      const double k = kgrid[0][ik];
      double fpt[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
      if (1 == nonlinear_bias &&
          lnk >= limbias[0] &&
          lnk <= limbias[1]) {
        const double* lb = limbias;
        const int N = FPTbias.N;
        // The templates without the sigma4 subtractions of the Limber gg
        // integrand: this factorizes P_g - P_inf, where P_inf is the
        // constant those subtractions add (see the header comment). The
        // Limber DD term the splice subtracts uses the same unsubtracted
        // templates, and the full Limber term keeps the subtracted ones,
        // so P_inf reaches C_l through Limber - exact for a constant
        // power over the full k integral; under the IR k window
        // C_gg_kwindow_white_noise_ells supplies the finite-k repair.
        fpt[FPTBIAS_D1D2] = interpol1d(FPTbias.tab[FPTBIAS_D1D2], N,
                              lb[0], lb[1], lb[2], lnk);
        fpt[FPTBIAS_D2D2] = interpol1d(FPTbias.tab[FPTBIAS_D2D2], N,
                              lb[0], lb[1], lb[2], lnk);
        fpt[FPTBIAS_D1S2] = interpol1d(FPTbias.tab[FPTBIAS_D1S2], N,
                              lb[0], lb[1], lb[2], lnk);
        fpt[FPTBIAS_D2S2] = interpol1d(FPTbias.tab[FPTBIAS_D2S2], N,
                              lb[0], lb[1], lb[2], lnk);
        fpt[FPTBIAS_S2S2] = interpol1d(FPTbias.tab[FPTBIAS_S2S2], N,
                              lb[0], lb[1], lb[2], lnk);
        fpt[FPTBIAS_D1P3] = interpol1d(FPTbias.tab[FPTBIAS_D1P3], N,
                              lb[0], lb[1], lb[2], lnk);
      }
      gsl_matrix* M = svd_matrix[bin];
      const double zref = sqrtPg_zref[bin][ik];
      for (int iz=0; iz<NZ; iz++) {
        const bias_row* row = &factors[(size_t)bin*NZ + iz];
        const double PK = power_at_z[bin][iz][ik];
        double Pg = row->linear_squared*PK;
        if (1 == nonlinear_bias) {
          Pg += row->growth_fourth*
                (row->b1_b2*fpt[FPTBIAS_D1D2] +
                 row->b2_squared_quarter*fpt[FPTBIAS_D2D2] +
                 row->b1_bs2*fpt[FPTBIAS_D1S2] +
                 row->b2_bs2_half*fpt[FPTBIAS_D2S2] +
                 row->bs2_squared_quarter*fpt[FPTBIAS_S2S2] +
                 row->b1_b3*fpt[FPTBIAS_D1P3]) +
                row->twice_b1_bk*k*k*PK;
        }
        // Keep the original floor when a negative one-loop term
        // would make the square root undefined.
        const double floorPg = row->floor_factor*PK;
        if (Pg < floorPg) {
          Pg = floorPg;
          nclamp++;
        }
        gsl_matrix_set(M, ik, iz,
                       row->sqrt_weight*sqrt(Pg)/zref);
      }
    }
  }
  free(power_at_z);
  free(factors);
  if (nclamp > 0) {
    log_debug("C_gg_lowrank_decomp_work: %ld of %ld sqrt(P_g) entries clamped "
              "to the 1e-15 b1^2 Pdelta floor", nclamp,
              (long)nbins*NK*NZ);
  }

  // -------------------------------------------------------------------------
  // One SVD per bin, in a parallel-for over bins.
  //
  // Both algorithms compute a thin SVD. Their rounding
  // and paired signs can differ. Each retained term uses both factors,
  // so flipping the sign of a column in both leaves its product intact.
  // At a repeated singular value only the complete subspace is unique.
  // Each worker owns its bin. Check all statuses after joining.
  // -------------------------------------------------------------------------
  int status[MAX_SIZE_ARRAYS];
  // LAPACK's final GSL transpose and the GSL fallback both report status.
  // Disable the process-global abort handler before starting the team.
  gsl_error_handler_t* gsl_handler_saved = gsl_set_error_handler_off();
#ifdef LAPACK_dgesdd
  #pragma omp parallel for schedule(static)
  for (int bin=0; bin<nbins; bin++) {
    status[bin] = gg_svd_lapack(&svd_matrix[bin], &svd_V[bin], sigma_r[bin],
                                svd_work[bin]->data, (int)svd_work[bin]->size);
  }
#else
  #pragma omp parallel for schedule(static)
  for (int bin=0; bin<nbins; bin++) {
    status[bin] = gsl_linalg_SV_decomp(svd_matrix[bin], svd_V[bin],
                                       sigma_r[bin], svd_work[bin]);
  }
#endif
  gsl_set_error_handler(gsl_handler_saved);
  for (int bin=0; bin<nbins; bin++) {
    if (0 != status[bin]) {
      log_fatal("gg SVD failed on lens bin %d (status %d)", bin, status[bin]);
      exit(1);
    }
  }

  // -------------------------------------------------------------------------
  // Unpack the truncated factorization:
  //
  //   sqrtPg_kfactor[bin][r](k) = sqrtPg_zref(k) * sigma_r * U[ik][r]
  //   sqrtPg_zfactor[bin][r](z) = V[iz][r] / sqrt(nz_weight(z))
  //
  // The zref division and the sqrt(w) weighting of M both undo here, so
  // the product of the two factors reconstructs sqrt(P_g) itself: with
  // all ranks kept, exactly, on the supplied grid; truncated, the best
  // approximation in the weighted norm of the header (nz_weight and
  // the zref shape both enter it). The SVD fixes each pair (u_r, v_r)
  // only up to a common sign; the product is sign-invariant, so C_l
  // cannot depend on it.
  // -------------------------------------------------------------------------
  #pragma omp parallel for collapse(2) schedule(static)
  for (int bin=0; bin<nbins; bin++) {
    for (int r=0; r<nrank; r++) {
      const double sr = gsl_vector_get(sigma_r[bin], r);
      for (int ik=0; ik<NK; ik++) {
        sqrtPg_kfactor[bin][r][ik] =
            sqrtPg_zref[bin][ik]*sr*gsl_matrix_get(svd_matrix[bin], ik, r);
      }
      for (int iz=0; iz<NZ; iz++) {
        sqrtPg_zfactor[bin][r][iz] =
            gsl_matrix_get(svd_V[bin], iz, r)/sqrt(nz_weight[bin][iz]);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Non-Limber galaxy clustering C_l with the low-rank
// density-density term: C_cl_tomo_lowrank, defined after its worker
// C_cl_tomo_lowrank_core.
//
// Structural twin of C_cl_tomo/C_cl_tomo_core (same variable names
// where the role is the same, so the diffs align); w_gg_tomo
// dispatches between the two on use_lowrank_DD_GG.
//
// What changes relative to FKEM:
//
// FKEM computes
//
//   Cl = FFT(F^2) + CLnl - CLlin,     F = density + RSD + mag rows,
//
// where the FFTLog term carries the separable linear spectrum and the
// Limber pair (CLnl - CLlin) swaps it for the full nonlinear one.
//
// For a thin lens bin the Limber terms stay wrong far past the switch
// multipole: the hand-off fails exactly where non-Limber accuracy was
// the goal.
//
// The low-rank path removes the hand-off for the DD term only:
//
//   Cl[i][l] = FFT(F^2 - F0^2)                        FKEM rows minus DD
//            + (2/pi) sum_q dlnk k^3 G^2              low-rank DD
//            + (CLnl - CLdd_nl) - (CLlin - CLdd_lin)  Limber corr.
//                                                     (content below)
//
// with F0 the density slot alone, G = sum_r sqrtPg_kfactor_r(k) * I_lr
// and I_lr the FFTLog transform of the rank-r kernel (the
// decomposition lives in C_gg_lowrank_decomp_work above).
//
// The Limber correction is not purely non-density. Besides the RSD
// and magnification rows it restores the density pieces the DD
// reference leaves over: the sigma4 constant of the subtractions
// (the CLdd tables use the unsubtracted templates; the DD branch of
// C_gg_tomo_limber_work writes out the sign) and, in the pair pass
// below, the bilinear-minus-geometric-mean density residual.
//
// The low-rank DD carries the complete one-loop P_g at every
// multipole below the cap - no Limber DD hand-off at any ell there.
//
// Why do RSD and magnification keep FKEM? The velocity field does
// not grow like the density field (the one-loop P_g says nothing
// about velocities), so pushing sqrt(P_g) through the RSD rows would
// be wrong physics. And the magnification kernel is broad - exactly
// where Limber is accurate.
//
// The redshift-space counterterm alpha_2 (has_alpha2_galaxies) is a
// linear-theory term built from the density and RSD rows, so it
// keeps FKEM too: pass 1 adds it, and the pair pass its pair form.
//
// With use_nonlinear_kaiser_GG on, pass 1 also adds the loop velocity
// terms (nl_kaiser_loop) and the subtraction template CLlin their
// Limber limit, exactly as in C_cl_tomo_core: the "linear" tables'
// content is flag-dependent (the nl_kaiser_rows note below).
//
// At high l, term 1 tends to CLlin - CLdd_lin and term 2 to CLdd_nl,
// so Cl -> CLnl up to the rank truncation: the twin's convergence
// test and Limber splice work unchanged.
//
// The nrank rank kernels of every bin ride p1/p2 as extra rows (to
// the transforms a row is just a radial kernel - nothing in them
// knows about lens bins):
//
//   row i                  (i <  nbins)  FKEM rows of bin i, slots 0/1/2
//                                        = density / RSD / magnification
//   row nbins + i*nrank+r  (r < nrank)   rank kernel r of bin i in
//                                        slot 0 (the density cfg);
//                                        slots 1,2 masked off (active)
//
// Keeping SIZE2 = 3 keeps the p1/p2 configs byte-identical to the
// FKEM gg and gs ones, so their shared static caches never rebuild.
//
// Convergence stays per lens bin: when bin i converges, its FKEM row
// and its nrank rank rows freeze together.
//
// Cache invalidation:
// the static work arrays and the decomposition factor tables rebuild
// when NULL or when any of Ntable.random, nbins, nrank, lmax, SIZE1,
// nchi (distance samples) or NK (wavenumbers) changes.
// SIZE1 adds two rows per bin when use_nonlinear_kaiser_GG is
// on, so a flip of that flag also rebuilds. The cross-pair storage
// keeps its own keys (npairs, Ntable.random, nbins, nchi, lmax), and
// an auto-only caller never allocates it. The
// contents, kernels and transforms are recomputed at every call (the
// caller caches the output instead). Three separate layers: the
// buffers persist across calls, the physical contents are recomputed
// every call, and the finished output is cached by the caller.
//
// Ownership: the OpenMP safety documented in the passes below is
// internal - each worker writes only its own rows of state this
// function owns. The shared pieces are process-global: the static
// workspaces here and in C_gg_lowrank_decomp_work, the lazily built
// kernel and power tables, the gg_kwin.per_bin flag, the GSL error
// handler, and the cross-pair stash. One outer evaluation owns them
// from entry to return; internal worker safety does not make two
// simultaneous outer evaluations safe (callers wanting concurrency
// isolate processes instead).
//
// Parameters:
//   Cl    - out [clustering_nbin][>= lowrank_DD_GG_lmax]: the
//           non-Limber C_l at the run multipoles a bin reached before
//           converging
//   LMAX  - out [clustering_nbin]: the end of the run in which the
//           bin converged (its freeze point), lowrank_DD_GG_lmax if it
//           never did
//   tol   - early-exit tolerance on |C_l / C_l^limber(P_delta) - 1|;
//           tol <= 0 disables the exit (every run is computed)
//   runs  - the runs, [2*nruns]: run r covers l = runs[2r]..runs[2r+1]-1,
//           ascending, none longer than the block of 16
//   nruns - number of runs
//   npairs - cross pairs to correct (0 = autos only)
//   pair_i - first bin of each pair [npairs]
//   pair_j - second bin of each pair [npairs]
//   Clx    - cross output [npairs][>= lowrank_DD_GG_lmax], or NULL:
//            the non-Limber correction of each pair (the cross-bin
//            section below has the contract)
//
// Returns:
//   CLnl, the Limber C_l(P_delta) at the run multipoles, indexed
//   CLnl[i][l] (static: valid until the next call)
// ---------------------------------------------------------------------------
// The cross-pair rule, quadrature nodes and Limber batch are defined
// in cosmo2D.c and declared in cosmo2D.h. This core uses all three.

static double** C_cl_tomo_lowrank_core(
    double* const* const Cl,  // out: non-Limber C_l^gg
                              // [nbins][>= lowrank_DD_GG_lmax]
    int* const LMAX,          // out: freeze point of each bin [nbins]
    const double tol,         // early-exit tolerance
    const int* const runs,    // runs of multipoles [2*nruns]
    const int nruns,          // number of runs
    const int npairs,         // cross pairs to correct (0 = autos only)
    const int* const pair_i,  // first bin of each pair [npairs]
    const int* const pair_j,  // second bin of each pair [npairs]
    double* const* const Clx  // cross output [npairs][>= cap] (or NULL)
  )
{
  if (1 == include_HOD_GX) {
    log_fatal("use_lowrank_DD_GG = 1 requires include_HOD_GX = 0");
    exit(1);
  }
  // The cross correction shares every transform of the auto run, so it
  // rides the same block loop - but the per-bin early exit would need
  // per-pair freeze logic the Fourier caller never exercises (it runs
  // tol = 0, every multipole of every run). Refuse the combination
  // instead of half-supporting it.
  if (npairs > 0 && tol > 0) {
    log_fatal("cross pairs need tol = 0 (the Fourier path): no "
              "per-pair early-exit logic exists");
    exit(1);
  }
  static uint64_t cache[MAX_SIZE_ARRAYS];
  static double* x = NULL;
  static double*** fx= NULL;
  // The FKEM and low-rank paths group multipoles into blocks. Narrow
  // bins add nbins*nrank radial rows and may require a much higher cap.
  // A dense Fy would store SIZE1*SIZE2*LNL*nchi doubles.
  //
  // Each multipole finishes before the next block starts. The pointers
  // Fy[i][j][k] keep the absolute multipole k, but refer to row k - ks
  // of the current block. Thus Fy_pool stores BLOCK/LNL of the doubles
  // a dense Fy would require. The pointer tables still grow with LNL.
  //
  // All rows use y[i][k][q] = (k+1)/x[Nx-1-q]. They share one table
  // of up to BLOCK rows, indexed through an absolute-multipole pointer
  // view. The transform recognizes the shared address and fills only
  // the current run, once.
  static double*** y = NULL;        // row view: y[i] == y_rows for all i
  static double** y_rows = NULL;    // absolute multipole pointers [LNL]
  static double** y_pool = NULL;    // shared grid data [BLOCK][nchi]
  static double**** Fy = NULL;      // view [SIZE1][SIZE2][LNL] -> pool rows
  static double**** Fy_pool = NULL; // data [SIZE1][SIZE2][BLOCK][nchi]
  static double*** CL4 = NULL; // [4][nbins][LNL]: the four Limber
                               // tables of the combination - full,
                               // separable linear, and the DD part of
                               // each (aliases defined after the
                               // rebuild guards)
  // the cross-pair machinery, allocated only when npairs > 0:
  // G_block keeps every bin's rank sum of the block, because a pair
  // multiplies two bins' sums, so they must outlive the bin loop (the
  // auto pass squares the same storage); vresx_pool holds the pair
  // integrands; CLx4 the four pair Limber tables
  static double*** G_block = NULL;   // [nbins][BLOCK][nchi]
  static double*** vresx_pool = NULL;// [npairs][BLOCK][nchi]
  static double*** CLx4 = NULL;      // [4][npairs][LNL]: the pair
                                     // twin of CL4, same four tables
  static double* lx = NULL;
  static config cfg[3];
  // the decomposition factor tables (filled by C_gg_lowrank_decomp_work
  // at every call; statics so their buffers persist across calls)
  static double*** sqrtPg_kfactor = NULL; // [nbins][nrank][NK]
  static double*** sqrtPg_zfactor = NULL; // [nbins][nrank][GG_LOWRANK_NZ]
  static double** zsupport = NULL;        // [nbins][2]

  const int nbins = redshift.clustering_nbin;
  const int nchi  = Ntable.NL_Nchi;
  // the log-spaced chi grid divides by nchi - 1
  if (nchi < 2) {
    log_fatal("non-Limber chi grid needs at least two nodes");
    exit(1);
  }
  const int nrank = lowrank_DD_GG_nrank;
  const int LNL   = lowrank_DD_GG_lmax; // the path's own cap (see the setter)
  // NK = number of ln k nodes of the sqrt(P_g) decomposition: the k
  // axis of the sqrtPg_kfactor tables, the row count of every per-bin
  // SVD matrix, and the grid the rank assembly (pass 2 below)
  // interpolates.
  //
  // It is nchi with the nonlimber accuracy boost divided back out
  // (Ntable.NL_Nchi_boost, already multiplied into nchi).
  //
  // Why divide it out? That boost exists to refine the FFTLog chi
  // grid that samples narrow radial kernels. sqrt(P_g(k, z)) is
  // smooth in ln k, so the decomposition gains nothing from riding
  // the refinement - while the SVD cost grows linearly with NK,
  // enough to dominate the whole evaluation at large boosts.
  //
  // What remains is NK = baseline x global accuracy boost: identical
  // to nchi when no nonlimber boost is set.
  //
  // Validation: a finite, positive boost, and GG_LOWRANK_NZ <= NK <=
  // INT_MAX. The lower bound is the SVD's: the k nodes are the rows of
  // each per-bin matrix, and the factorization requires at least as many
  // rows as its GG_LOWRANK_NZ columns (C_gg_lowrank_decomp_work).
  if (!(Ntable.NL_Nchi_boost > 0.0) ||
      !isfinite(Ntable.NL_Nchi_boost)) {
    log_fatal("invalid non-Limber chi boost");
    exit(1);
  }
  const double nk_required = ceil(((double) nchi)/Ntable.NL_Nchi_boost);
  if (!isfinite(nk_required) || nk_required < GG_LOWRANK_NZ ||
      nk_required > INT_MAX) {
    log_fatal("invalid non-Limber low-rank grid size");
    exit(1);
  }
  const int NK = (int) nk_required;
  // The nonlinear Kaiser rows (nl_kaiser_rows) after the rank rows: bin
  // i's D^2 row is NLK0 + i, its D^3 row NLK0 + nbins + i; they need the
  // RSD row, so they follow its gate. They stay outside the SVD: the
  // decomposition exists for the one-loop density spectrum, whose
  // scale-dependent growth does not separate, while the loop velocity
  // spectra are exactly separable (fixed k-templates times powers of D
  // per leg), so they ride plain FFTLog rows and inherit none of the
  // geometric-mean unequal-time convention of the rank rows.
  const int nlk = (1 == use_nonlinear_kaiser_GG &&
                   1 == include_RSD_GG) ? 1 : 0;
  const int NLK0 = nbins + nbins*nrank;
  // FKEM rows + rank rows (+ the loop rows)
  const int SIZE1 = (1 == nlk) ? NLK0 + 2*nbins : NLK0;
  const int SIZE2 = 3; // always 3 (see the header comment): the mag slot
                       // is masked off per row instead of dropped, so the
                       // p1/p2 plan caches never rebuild on a bmag flip
  const int BLOCK = 16; // multipoles per convergence block: the k extent
                        // of the Fy pool, and the largest run the
                        // caller may pass (validated below)

  if (NULL == x ||
      NULL == y ||
      NULL == y_rows ||
      NULL == y_pool ||
      NULL == Fy ||
      NULL == fx ||
      fdiff2(cache[0], Ntable.random) ||
      cache[1] != (uint64_t) nbins ||
      cache[2] != (uint64_t) nrank ||
      cache[3] != (uint64_t) LNL ||
      cache[9] != (uint64_t) SIZE1 ||
      cache[10] != (uint64_t) nchi ||
      cache[11] != (uint64_t) NK)
  {
    if (NULL != x) {
      free((void*) x);
    }
    x =  (double*) malloc1d(nchi);

    // ---- y: one shared wavenumber table behind SIZE1 aliased rows ----
    // The engine writes the row-independent grid once (it detects the
    // aliasing by pointer identity; see the y fill in
    // cfftlog_ells_p2_lowrank) and the pass loops read y[i][k] through
    // any row alias.
    if (NULL != y_rows) {
      free((void*) y_rows);
    }
    if (NULL != y_pool) {
      free((void*) y_pool);
    }
    y_rows = (double**) malloc1d_generic(LNL, sizeof(*y_rows));
    y_pool = (double**) malloc2d(BLOCK, nchi);
    if (NULL != y) {
      free((void*) y);
    }
    y = (double***) malloc(sizeof(double**) * SIZE1);
    if (NULL == y) {
      log_fatal("array allocation failed");
      exit(1);
    }
    for (int i=0; i<SIZE1; i++) {
      y[i] = y_rows;
    }

    // ---- Fy: absolute-k pointer view over the per-block data pool ----
    // The view (malloc3d_ptr) holds pointer levels only, no data: the
    // k slots are rewired to Fy_pool rows before every block's p2
    // call, so freeing the view is one free and never touches the
    // pool.
    if (NULL != Fy_pool) {
      free((void*) Fy_pool);
    }
    Fy_pool = (double****) malloc4d(SIZE1, SIZE2, BLOCK, nchi);
    if (NULL != Fy) {
      free((void*) Fy);
    }
    Fy = (double****) malloc3d_ptr(SIZE1, SIZE2, LNL);

    if (NULL != fx) {
      free((void*) fx);
    }
    fx = (double***) malloc3d(SIZE1, SIZE2, nchi);

    if (NULL != CL4) {
      free((void*) CL4);
    }
    CL4 = (double***) malloc3d(4, nbins, LNL);
    if (NULL != lx) {
      free((void*) lx);
    }
    lx = (double*) malloc1d(LNL);
    if (NULL != sqrtPg_kfactor) {
      free((void*) sqrtPg_kfactor);
    }
    sqrtPg_kfactor = (double***) malloc3d(nbins, nrank, NK);
    if (NULL != sqrtPg_zfactor) {
      free((void*) sqrtPg_zfactor);
    }
    sqrtPg_zfactor = (double***) malloc3d(nbins, nrank, GG_LOWRANK_NZ);
    if (NULL != zsupport) {
      free((void*) zsupport);
    }
    zsupport = (double**) malloc2d(nbins, 2);
    // The same three configurations as C_cl_tomo and C_gs_tomo, so
    // the shared p1 caches never rebuild when those engines and this
    // one alternate; low-rank p2 in cosmo2D_nonlimber.c has its own cache,
    // which the fixed SIZE2 = 3 keeps equally stable (the N_pad
    // scaling note lives in C_cl_tomo_core). The rank rows ride slot
    // 0: a rank kernel is smooth and compactly supported like a
    // density kernel, so the density transform is the right one for
    // it.
    cfg[0].nu = 1.;
    cfg[0].c_window_width = 0.25;
    cfg[0].derivative = 0;
    cfg[0].N_pad = (long) ceil(200.0*nchi/512.0);
    // RSD
    cfg[1].nu = 1.01;
    cfg[1].c_window_width = 0.25;
    cfg[1].derivative = 2;
    cfg[1].N_pad = (long) ceil(500.0*nchi/512.0);
    // MAG
    cfg[2].nu = 1.;
    cfg[2].c_window_width = 0.25;
    cfg[2].derivative = 0;
    cfg[2].N_pad = (long) ceil(500.0*nchi/512.0);
    cache[0] = Ntable.random;
    cache[1] = (uint64_t) nbins;
    cache[2] = (uint64_t) nrank;
    cache[3] = (uint64_t) LNL;
    cache[9] = (uint64_t) SIZE1;
    cache[10] = (uint64_t) nchi;
    cache[11] = (uint64_t) NK;
  }

  // ---- the cross-pair storage, rebuilt when any of its sizes changes ----
  // (its own cache slots: an auto-only caller never allocates any of it)
  //
  // Every size the three allocations use is a key: npairs, nbins, nchi
  // and LNL. set_lowrank_DD_GG does not bump Ntable.random, so a cap
  // raised in one process (a notebook rerun at a larger lmax) must be
  // caught here, or CLx4 keeps rows of the old length.
  if (npairs > 0 &&
      (NULL == G_block ||
       cache[4] != (uint64_t) npairs ||
       fdiff2(cache[5], Ntable.random) ||
       cache[6] != (uint64_t) nbins ||
       cache[7] != (uint64_t) nchi ||
       cache[8] != (uint64_t) LNL))
  {
    if (NULL != G_block) {
      free((void*) G_block);
    }
    G_block = (double***) malloc3d(nbins, BLOCK, nchi);
    if (NULL != vresx_pool) {
      free((void*) vresx_pool);
    }
    vresx_pool = (double***) malloc3d(npairs, BLOCK, nchi);
    if (NULL != CLx4) {
      free((void*) CLx4);
    }
    CLx4 = (double***) malloc3d(4, npairs, LNL);
    cache[4] = (uint64_t) npairs;
    cache[5] = Ntable.random;
    cache[6] = (uint64_t) nbins;
    cache[7] = (uint64_t) nchi;
    cache[8] = (uint64_t) LNL;
  }
  // readable names for the grouped Limber tables
  double** const CLnl     = CL4[0]; // full model
  double** const CLlin    = CL4[1]; // the subtraction template: separable
                                    // linear base plus enabled extras
                                    // (C_gg_tomo_limber_work's ledger)
  double** const CLdd_nl  = CL4[2]; // DD reference of the full model
  double** const CLdd_lin = CL4[3]; // DD reference of the linear model
  double** const CLnlx     = (npairs > 0) ? CLx4[0] : NULL;
  double** const CLlinx    = (npairs > 0) ? CLx4[1] : NULL;
  double** const CLdd_nlx  = (npairs > 0) ? CLx4[2] : NULL;
  double** const CLdd_linx = (npairs > 0) ? CLx4[3] : NULL;

  // The chi grid in Mpc, as in C_cl_tomo_core (the units note lives
  // there). A local dictionary for this core, with L = c/H0 in Mpc
  // (real_coverH0):
  //
  //   x       physical comoving distance in Mpc (the FFTLog grid)
  //   chi     x/L, the internal dimensionless distance
  //   y, ty   wavenumbers in 1/Mpc (the transforms' reciprocal grid)
  //   k1cH0   y*L, the internal dimensionless wavenumber
  //
  // The power readers return P/L^3, so a product like k1cH0^3 * P is
  // dimensionless, as C_l must be. The logarithmic grids carry the
  // measures: dchi = chi dlnchi puts one factor of distance into each
  // radial kernel, and k^2 dk = k^3 dlnk gives the k^3 of the final
  // sums. The integer loop variable k below labels the multipole,
  // never a wavenumber.
  const double real_coverH0 = cosmology.coverH0/cosmology.h0;
  const double chi_min = chi(1./(1.0 + 0.002))*real_coverH0; // Mpc
  const double chi_max =
    chi(1./(1.0 + Ntable.NL_zmax))*real_coverH0; // Mpc
  const double dlnchi  = log(chi_max/chi_min) / ((double) nchi - 1.0);
  const double dlnk    = dlnchi;

  // Warm the lazily built static tables (a_chi, growfac_all, hoverh0,
  // the n(z) splines, W_mag, the bias and power readers) with one
  // serial call each: the kernel fill below calls them inside a
  // parallel region, and a first call there would race on the table
  // build.
  { // INIT: make sure static init variables inside the funcs are defined
    const double chi = chi_min/real_coverH0;
    const double a   = a_chi(chi);
    const double z   = 1. / a - 1.;
    const double fK = chi;
    (void) growfac_all(a);
    (void) hoverh0(a);
    for (int i=0; i<nbins; i++) {
      (void) nz_lens_photoz(z,i);
      (void) W_mag(a,fK,i);
      (void) gb1(z,i);
    }
    (void) gbmag(0.,0);
    (void) p_lin(0.1, 1.0);
    if (1 == nlk) {
      get_FPT_kaiser();
    }
  }

  // the runs, validated before they index lx and the pools
  for (int r=0; r<nruns; r++) {
    if (runs[2*r] < 0 ||
        runs[2*r+1] > LNL ||
        runs[2*r+1] <= runs[2*r] ||
        runs[2*r+1] - runs[2*r] > BLOCK ||
        (r > 0 && runs[2*r] < runs[2*r-1])) {
      log_fatal("bad multipole run %d: [%d, %d)", r, runs[2*r], runs[2*r+1]);
      exit(1);
    }
  }

  // Limber terms at the multipoles of the runs, batched in one pass:
  // the two FKEM terms and the DD part of each, from the four-output
  // batch engine C_gg_tomo_limber_nl_lin_dd_nointerp_ells.
  //
  // All four share the nodes, the radial weights and the RSD kernel.
  // That is deliberate: the four-term combination below cancels at
  // high l only if the DD terms come from the same quadrature, mask
  // and summation order as the full ones.
  //
  // Indexed CLnl[i][l] etc. (entries of other l are not written).
  int nlx = 0;
  for (int r=0; r<nruns; r++) {
    for (int l=runs[2*r]; l<runs[2*r+1]; l++) {
      lx[nlx++] = (double) l;
    }
  }
  {
    double*** t4 = (double***) malloc3d(4, nbins, nlx);
    // the bin's step, as the FFTLog sum (gg_kwin); per_bin is global
    // state the one running evaluation owns (the ownership note above)
    gg_kwin.per_bin = 1;
    C_gg_tomo_limber_nl_lin_dd_nointerp_ells(lx, nlx, nbins,
                                             t4[0], t4[1], t4[2], t4[3]);
    gg_kwin.per_bin = 0;
    for (int i=0; i<nbins; i++) {
      for (int m=0; m<nlx; m++) {
        const int l = (int) lx[m];
        CLnl[i][l]     = t4[0][i][m];
        CLlin[i][l]    = t4[1][i][m];
        CLdd_nl[i][l]  = t4[2][i][m];
        CLdd_lin[i][l] = t4[3][i][m];
      }
    }
    free((void*) t4);
  }

  // ---- the same four Limber terms for every cross pair ----
  // From the pair batch (C_gg_cross_tomo_limber_work): the pair twin
  // of the auto batch above, on panel nodes over each pair's union
  // support.
  //
  // Its separable-linear pivot is the pair midpoint pivot. The FFTLog
  // cross term below must use the same one, or the pair's four-term
  // combination stops cancelling at high l (the same consistency rule
  // the auto terms obey per bin).
  if (npairs > 0) {
    // the pair panels' Gauss-Legendre rule (gg_pair_glrule: cached,
    // owned there, never freed here)
    const gsl_integration_glfixed_table* w = gg_pair_glrule();
    cosmo_nodes* cnx = (cosmo_nodes*) malloc(sizeof(cosmo_nodes)*npairs);
    if (NULL == cnx) {
      log_fatal("array allocation failed");
      exit(1);
    }
    for (int n=0; n<npairs; n++) {
      cnx[n] = create_cosmo_nodes_lens_pair(pair_i[n], pair_j[n], w);
    }
    double*** t4x = (double***) malloc3d(4, npairs, nlx);
    gg_kwin.per_bin = 1; // the pair's step, as the FFTLog sum (gg_kwin)
    C_gg_cross_tomo_limber_work(cnx, lx, nlx,
                                t4x[0], t4x[1], t4x[2], t4x[3]);
    gg_kwin.per_bin = 0;
    for (int n=0; n<npairs; n++) {
      for (int m=0; m<nlx; m++) {
        const int l = (int) lx[m];
        CLnlx[n][l]     = t4x[0][n][m];
        CLlinx[n][l]    = t4x[1][n][m];
        CLdd_nlx[n][l]  = t4x[2][n][m];
        CLdd_linx[n][l] = t4x[3][n][m];
      }
    }
    free((void*) t4x);
    for (int n=0; n<npairs; n++) {
      free_cosmo_nodes(&cnx[n]);
    }
    free(cnx);
  }

  // The decomposition of sqrt(P_g) per lens bin: after the Limber
  // block (whose warm-up leaves the FPT one-loop tables current) and
  // before the kernel fill that consumes sqrtPg_zfactor.
  //
  // The ln k grid is derived from the chi grid and the cap, so every
  // assembly query k = (l+1)/chi, l+1 in [1, LNL], chi in
  // [chi_min, chi_max] (internal units), is interior to the factor
  // tables - no extrapolation by construction.
  const double chi_min_cH0 = chi_min/real_coverH0;
  const double chi_max_cH0 = chi_max/real_coverH0;
  const double lnkT0 = log(0.5/chi_max_cH0);
  const double lnkT1 = log(((double) LNL + 1.0)/chi_min_cH0);
  const double dlnkT = (lnkT1 - lnkT0)/((double) NK - 1.0);
  C_gg_lowrank_decomp_work(nrank, NK, lnkT0, dlnkT,
                           sqrtPg_kfactor, sqrtPg_zfactor, zsupport);

  double zlo[nbins]; // Limber lens range (see the C_cl_tomo header)
  double zhi[nbins];
  for (int i=0; i<nbins; i++) {
    zlo[i] = 1./amax_lens(i) - 1.;
    zhi[i] = 1./amin_lens(i) - 1.;
  }
  // The RSD slot follows the gate of the Limber terms it is paired with,
  // as in C_cl_tomo_core (an RSD row the Limber terms lack would not
  // cancel at high l). HOD is refused above.
  const int rsd = (1 == include_RSD_GG) ? 1 : 0;
  // the redshift-space counterterm and each bin's alpha_2
  // (has_alpha2_galaxies); it rides the FKEM rows, as the RSD terms do
  const int alpha2 = has_alpha2_galaxies();
  double alpha2_bin[nbins];
  for (int i=0; i<nbins; i++) {
    alpha2_bin[i] = (1 == alpha2) ? galpha2(i) : 0.0;
  }
  // the selection term and each bin's A_sel (has_selection_galaxies)
  const int sel = has_selection_galaxies();
  double sel_bin[nbins];
  for (int i=0; i<nbins; i++) {
    sel_bin[i] = (1 == sel) ? gsel(i) : 0.0;
  }

  // The FFTLog inputs: every radial kernel sampled on the log-spaced
  // chi grid. One iteration owns one chi node j, so the background
  // quantities (a, z, H(a)/H0, the growth D and f) are computed once
  // and shared by every bin at that node.
  //
  // The FKEM rows take the same kernels as C_cl_tomo_core - density
  // chi n(z) (H/H0) D b1, RSD, magnification; forms and units are
  // documented there. The rank rows take the sqrtPg_zfactor kernels
  // explained below.
  //
  // Each node writes only its own fx[.][.][j] entries, so the
  // parallel fill is deterministic at any thread count.
  #pragma omp parallel for schedule(static)
  for (int j=0; j<nchi; j++) {
    x[j] = chi_min * exp(dlnchi * j);
    const double chi = x[j]/real_coverH0;
    const double a   = a_chi(chi);
    const double z   = 1. / a - 1.;
    const double hoverh0_a = hoverh0(a);
    const double fK = chi;
    struct growths growfac_a = growfac_all(a);
    const double D = growfac_a.D;
    const double f = growfac_a.f;
    for (int i=0; i<nbins; i++) {
      if (z < zlo[i] || z > zhi[i]) {
        fx[i][0][j] = 0.;
        fx[i][1][j] = 0.;
        fx[i][2][j] = 0.;
      }
      else {
        const double pf = nz_lens_photoz(z,i);
        const double WM = W_mag(a, fK, i);
        if (1 == sel) {
          // the selection term (has_selection_galaxies): b1 - A_sel/3 in
          // the density row, f + A_sel in the RSD row
          fx[i][0][j] =  chi*pf*D*hoverh0_a*(gb1(z,i) - sel_bin[i]/3.0);
          fx[i][1][j] = -chi*pf*D*hoverh0_a*(f + sel_bin[i]);
        }
        else {
          fx[i][0][j] =  chi*pf*D*hoverh0_a*gb1(z,i);
          fx[i][1][j] = (1 == rsd) ? -chi*pf*D*hoverh0_a*f : 0.0;
        }
        fx[i][2][j] = (WM/fK/(real_coverH0*real_coverH0))*D; // [Mpc^-2]
      }
      if (1 == nlk) {
        nl_kaiser_rows(fx, i, NLK0 + i, NLK0 + nbins + i, j, D);
      }
    }
    // The rank rows: kernel chi * n(z) * (H/H0) * sqrtPg_zfactor_r(z)
    // in slot 0, zero outside the n(z) support the decomposition was
    // built on.
    //
    // No growth factor D and no bias gb1 here: every bit of the DD
    // term's z-dependence - growth, bias evolution, nonlinear
    // evolution, the one-loop terms - already lives inside
    // sqrtPg_zfactor (that is what the SVD factorized). Multiplying
    // either in would double count it.
    //
    // Slots 1 and 2 are dead (masked off below); they are zeroed once
    // here so no code path can ever read garbage from them.
    for (int i=0; i<nbins; i++) {
      const int row0 = nbins + i*nrank;
      if (z < zsupport[i][0] || z > zsupport[i][1]) {
        for (int rr=0; rr<nrank; rr++) {
          fx[row0 + rr][0][j] = 0.0;
          fx[row0 + rr][1][j] = 0.0;
          fx[row0 + rr][2][j] = 0.0;
        }
      }
      else {
        const double pf = nz_lens_photoz(z,i);
        const double dzf = (zsupport[i][1] - zsupport[i][0]) /
                           ((double) GG_LOWRANK_NZ - 1.0);
        for (int rr=0; rr<nrank; rr++) {
          fx[row0 + rr][0][j] = chi*pf*hoverh0_a*
              interpol1d(sqrtPg_zfactor[i][rr], GG_LOWRANK_NZ,
                         zsupport[i][0], zsupport[i][1], dzf, z);
          fx[row0 + rr][1][j] = 0.0;
          fx[row0 + rr][2][j] = 0.0;
        }
      }
    }
  }

  int is_bmag_zero = 1;
  for (int i=0; i<nbins; i++) {
    if (fabs(gbmag(0.,i)) > 1.e-12) {
      is_bmag_zero = 0;
    }
  }

  int Nmax = 0;
  int N[SIZE2][3];
  for(int j=0; j<SIZE2; j++) {
    N[j][0] = cfg[j].N_pad;
    N[j][1] = nchi;
    // FFT-friendly even size (only prime factors 2, 3, 5, 7); the
    // derivation lives in C_cl_tomo_core. Reject a length beyond
    // INT_MAX instead of truncating it in the int slot N[j][2]
    long raw = 2L*N[j][0] + N[j][1];
    long nfft = next_even_fft_size_radix7(raw);
    if (nfft > INT_MAX) {
      log_fatal("C_cl_tomo_lowrank_core: even FFT length %ld exceeds "
                "INT_MAX", nfft);
      exit(1);
    }
    N[j][2] = (int) nfft;
    if (N[j][2] > Nmax) {
      Nmax = N[j][2];
    }
  }

  // Per-(row, slot) activity mask (the C_gs_tomo_core idiom).
  //
  // FKEM rows: density always; RSD only when the gate is on;
  // magnification only when some bmag is nonzero. Rank rows: slot 0
  // alone.
  //
  // As in the FKEM path, keep the three slots at all times. An
  // inactive magnification term then leaves the FFTW plan sizes
  // unchanged when switching between gg and gs.
  //
  // An inactive slot skips its transforms and zero-fills its Fy,
  // bitwise what transforming its zero kernel would produce.
  int** active = (int**) malloc2d_int(SIZE1, SIZE2);
  for (int i=0; i<nbins; i++) {
    active[i][0] = 1;
    active[i][1] = (1 == rsd) ? 1 : 0;
    active[i][2] = (0 == is_bmag_zero) ? 1 : 0;
  }
  for (int i=0; i<nbins; i++) {
    for (int rr=0; rr<nrank; rr++) {
      active[nbins + i*nrank + rr][0] = 1;
      active[nbins + i*nrank + rr][1] = 0;
      active[nbins + i*nrank + rr][2] = 0;
    }
  }
  // the loop rows: density and RSD slots, no magnification
  for (int i=NLK0; i<SIZE1; i++) {
    active[i][0] = 1;
    active[i][1] = 1;
    active[i][2] = 0;
  }

  fftw_complex** toutfwd =
      (fftw_complex**) malloc2d_fftwc(SIZE1*SIZE2, Nmax/2+1);

  double** eta_m = (double**) malloc2d(SIZE2, Nmax/2+1);

  // FKEM pivot per lens bin, as in C_cl_tomo (see the note there);
  // COSMO2D_FKEM_PIVOT_Z0 selects the z = 0 anchor instead - the same
  // macro also moves the decomposition's sqrtPg_zref baseline, so the
  // two anchors stay consistent under one build flag.
  double apiv[nbins];
  double invgf2piv[nbins];
  for (int i=0; i<nbins; i++) {
#ifdef COSMO2D_FKEM_PIVOT_Z0
    apiv[i] = 1.0;
#else
    apiv[i] = 1.0/(1.0 + zmean(i));
#endif
    const double gfp = growfac(apiv[i]);
    invgf2piv[i] = 1.0/(gfp*gfp);
  }

  // The pair pivot of the cross FFTLog term: the midpoint of the two
  // bins' mean redshifts - the same formula
  // C_gg_cross_tomo_limber_work uses for its separable-linear term.
  // The four-term combination cancels at high l only when both sides
  // share one pivot (keep the two formulas in step).
  double apivx[(npairs > 0) ? npairs : 1];
  double invgf2x[(npairs > 0) ? npairs : 1];
  for (int n=0; n<npairs; n++) {
#ifdef COSMO2D_FKEM_PIVOT_Z0
    apivx[n] = 1.0;
#else
    apivx[n] = 1.0/(1.0 + 0.5*(zmean(pair_i[n]) + zmean(pair_j[n])));
#endif
    const double gfp = growfac(apivx[n]);
    invgf2x[n] = 1.0/(gfp*gfp);
  }

  cfftlog_ells_p1((double* const) x,
                  (double* const* const* const) fx,
                  nchi,
                  cfg,
                  (fftw_complex* const* const) toutfwd,
                  (double* const* const) eta_m,
                  N,
                  Nmax,
                  (const int* const* const) active,
                  SIZE1,
                  SIZE2);

  // The fused auto pass keeps its integrand in one row per worker.
  // Auto-only rank sums also use worker rows; cross-pair sums must
  // survive until the pair pass and stay in G_block.
#ifdef _OPENMP
  const int nworkers = omp_get_max_threads();
#else
  const int nworkers = 1;
#endif
  const int scratch_rows = (0 == npairs) ? 2 : 1;
  double*** rowbuf = (double***) malloc3d(nworkers, scratch_rows, nchi);

  // ln k at the chi nodes of each multipole in the current block.
  //
  // Pass 2 interpolates the k-factor tables, which live on a uniform
  // ln k grid, so it needs ln k at every (multipole, chi node). The
  // wavenumber grid y[i][k][q] = (k+1)/x[Nx-1-q] does not depend on
  // the bin - so neither does its logarithm. Taking the logs inside
  // the bin loop would recompute identical values once per bin; this
  // table takes them once per block instead.
  double** lnk_block = (double**) malloc2d(BLOCK, nchi);
  // the loop templates of a block [4][BLOCK][nchi] (nonlinear Kaiser)
  double*** tmpl = (1 == nlk) ? (double***) malloc3d(4, BLOCK, nchi) : NULL;
  int converged[nbins]; // per lens bin
  int row_done[SIZE1];  // per radial row: a bin freezes all its rows
  for (int i=0; i<nbins; i++) {
    converged[i] = 0;
    LMAX[i] = LNL;
  }
  int all_done = 0;

  for (int r=0; r<nruns && !all_done; r++)
  {
    const int ks = runs[2*r];
    const int ke = runs[2*r+1];

    // the bin-to-rows duty (C_gs_tomo_core's row_done, with
    // bin -> {FKEM row i, rank rows nbins + i*nrank + 0..nrank-1} in
    // place of pair -> {lens row, source row}): p2 skips per row, and a
    // converged bin must freeze its rank rows with it or they would be
    // transformed for nothing
    for (int i=0; i<SIZE1; i++) {
      row_done[i] = 1;
    }
    for (int i=0; i<nbins; i++) {
      if (!converged[i]) {
        row_done[i] = 0;
        for (int rr=0; rr<nrank; rr++) {
          row_done[nbins + i*nrank + rr] = 0;
        }
        if (1 == nlk) {
          row_done[NLK0 + i] = 0;
          row_done[NLK0 + nbins + i] = 0;
        }
      }
    }

    // Point this block's absolute-k view slots into the reused pools:
    // p2 then writes Fy[i][j][k] (k in [ks, ke)) into pool row k - ks,
    // and pass 1/2 below read the same pointers. Slots of other
    // multipoles keep the pointers of earlier blocks, which nothing
    // reads: every consumer loop in this function is bounded to
    // [ks, ke).
    for (int i=0; i<SIZE1; i++) {
      for (int j=0; j<SIZE2; j++) {
        for (int k=ks; k<ke; k++) {
          Fy[i][j][k] = Fy_pool[i][j][k - ks];
        }
      }
    }

    // Like Fy above, give y an absolute-k pointer into this block's pool.
    for (int k=ks; k<ke; k++) {
      y_rows[k] = y_pool[k - ks];
    }
    cfftlog_ells_p2_lowrank((double* const) x,
                     nchi,
                     cfg,
                     LNL,
                     (double* const* const* const) y,
                     (double* const* const* const* const) Fy,
                     (fftw_complex* const* const) toutfwd,
                     (double* const* const) eta_m,
                     N,
                     Nmax,
                     ks,
                     ke,
                     row_done,
                     (const int* const* const) active,
                     SIZE1,
                     SIZE2);

    // ln k at this block's chi nodes, once per block (see lnk_block).
    // p2 has just filled the shared wavenumber rows y_rows[k] of this
    // block; real_coverH0 rescales them from 1/Mpc to the internal
    // H0/c units of the decomposition's ln k axis.
    #pragma omp parallel for collapse(2) schedule(static)
    for (int k=ks; k<ke; k++) {
      for (int q=0; q<nchi; q++) {
        lnk_block[k - ks][q] = log(y_rows[k][q]*real_coverH0);
      }
    }
    if (1 == nlk) {
      nl_kaiser_templates_block(y_rows, ks, ke, nchi, real_coverH0, tmpl);
    }

    // Each (bin, multipole) owns one integrand row from start to sum.
    // The rank order and the three arithmetic passes within that row
    // remain unchanged. Per-worker rows prevent overlap between tasks.
    #pragma omp parallel for collapse(2) schedule(static)
    for (int i=0; i<nbins; i++) {
      for (int k=ks; k<ke; k++) {
        if (converged[i] || k >= LMAX[i]) {
          continue;
        }
#ifdef _OPENMP
        const int worker = omp_get_thread_num();
#else
        const int worker = 0;
#endif
        double* restrict vr = rowbuf[worker][0];

        // Pass 1 keeps the FKEM rows minus their density reference.
        // The masked magnification slot reads zero when bmag vanishes.
        for (int q=0; q<nchi; q++) {
          const double ell_prefactor = k * (k + 1.);
          const double ty    = y[i][k][q];
          const double k1cH0 = ty*real_coverH0;
          // bmag is per-bin only (BMAG_PER_BIN is the one supported
          // model, and gbmag ignores its z argument there), so the
          // z = 0 evaluation is exact at every chi node
          const double bmag = gbmag(0.,i);
          const double F = Fy[i][0][k][q] + Fy[i][1][k][q] +
                           bmag*ell_prefactor*Fy[i][2][k][q]/(ty*ty);
          const double F0 = Fy[i][0][k][q];
          const double plin = p_lin(k1cH0, apiv[i]);
          vr[q] = (F*F - F0*F0)*plin*invgf2piv[i];
          if (1 == alpha2) {
            // the counterterm (has_alpha2_galaxies): alpha_2 k^2 times
            // the linear transfer Delta1 = F0 + R times the RSD row R,
            // on the separable spectrum (pass 2 multiplies in k^3)
            const double R = Fy[i][1][k][q];
            const double ct = alpha2_bin[i]*k1cH0*k1cH0*(F0 + R)*R;
            vr[q] += ct*plin*invgf2piv[i];
          }
          if (1 == nlk) {
            // one-loop velocity spectra (nl_kaiser_loop); k^3 enters in pass 2
            const double v[6] = {Fy[i][0][k][q], Fy[i][1][k][q],
                                 Fy[NLK0 + i][0][k][q],
                                 Fy[NLK0 + i][1][k][q],
                                 Fy[NLK0 + nbins + i][0][k][q],
                                 Fy[NLK0 + nbins + i][1][k][q]};
            const double t[4] = {tmpl[0][k - ks][q], tmpl[1][k - ks][q],
                                 tmpl[2][k - ks][q], tmpl[3][k - ks][q]};
            vr[q] += nl_kaiser_loop(v, v, t);
          }
        }
        // Pass 2 sums ranks in the same order. Cross pairs retain G
        // until their later product; auto-only calls reuse worker rows.
        double* restrict gq = (0 < npairs) ?
            G_block[i][k - ks] : rowbuf[worker][1];
        const double* restrict lnkq = lnk_block[k - ks];
        const double* restrict ty = y[i][k];
        for (int q=0; q<nchi; q++) {
          gq[q] = 0.0;
        }
        for (int rr=0; rr<nrank; rr++) {
          const double* restrict kfr = sqrtPg_kfactor[i][rr];
          const double* restrict fyr = Fy[nbins + i*nrank + rr][0][k];
          for (int q=0; q<nchi; q++) {
            gq[q] += interpol1d(kfr, NK, lnkT0, lnkT1, dlnkT, lnkq[q])*fyr[q];
          }
        }
        for (int q=0; q<nchi; q++) {
          const double k1cH0 = ty[q]*real_coverH0;
          vr[q] = (vr[q] + gq[q]*gq[q])*(k1cH0*k1cH0*k1cH0);
        }
        // the bin's step (see gg_kwin), in its own loop so the
        // arithmetic loop above stays as it is without a window
        if (1 == gg_kwin.active) {
          for (int q=0; q<nchi; q++) {
            vr[q] *= gg_kwin_pass(ty[q]*real_coverH0, gg_kwin.Kbin[i]);
          }
        }
        // Sum after the window, then restore the four Limber terms.
        const double tcl = simd_array_sum(vr, nchi);
        Cl[i][k] = tcl * dlnk * 2. / M_PI
                   + (CLnl[i][k] - CLdd_nl[i][k])
                   - (CLlin[i][k] - CLdd_lin[i][k]);
      }
    }

    // The convergence decision needs the completed block for this bin.
    for (int i=0; i<nbins; i++) {
      if (converged[i] || ks >= LMAX[i]) {
        continue;
      }
      const int kk = (ke < LMAX[i]) ? ke : LMAX[i];
      const int L = kk - 1; // check convergence

      const double denom = CLnl[i][L];
      if (fabs(denom) > 1e-300) {
        const double dev = Cl[i][L] / denom - 1.0;
        if (isfinite(dev) && fabs(dev) < tol) {
          converged[i] = 1;
          LMAX[i] = kk;
        }
      }
    }

    // ---- the cross pairs of this block ----
    // Runs after the bin loop, so every bin's rank sum of the block
    // (G_block, filled by pass 2 above) is in place.
    //
    // Per pair (i, j) and multipole, the integrand is the pair
    // analogue of the auto passes, with the squared one-bin kernel
    // replaced by the product of the two bins':
    //
    //   vresx = [ (F_i F_j - F0_i F0_j) * p_lin(k, apivx) / D(apivx)^2
    //             + G_i G_j ] * k^3.
    //
    // F_b assembles bin b's FKEM rows exactly as pass 1 does.
    //
    // G_i G_j expands into the geometric-mean unequal-time
    // P_g(k; z1, z2) = sqrt(P_g(k, z1)) sqrt(P_g(k, z2)), each factor
    // carrying its own bin's bias through its decomposition.
    //
    // That product is the pair's density reference, not its declared
    // bilinear density spectrum: the pair's four-term Limber
    // combination restores the difference (the cross-pair header,
    // step 5, has the algebra).
    //
    // The sum over the wavenumber grid and the Limber tables of the
    // pair batch above close the non-Limber correction of the pair,
    // not its full C_l: unlike the auto combination, the line below
    // adds no CLnlx term, so Clx stores Delta C_l = C_l - C_l^limber
    // and the Fourier splice adds the pair Limber value back later.
    //
    // Deterministic: every (pair, multipole) writes only its own
    // vresx_pool row and Clx entry.
    if (npairs > 0) {
      #pragma omp parallel for collapse(2) schedule(static)
      for (int n=0; n<npairs; n++) {
        for (int k=ks; k<ke; k++) {
          const int bi = pair_i[n];
          const int bj = pair_j[n];
          const double ell_prefactor = k * (k + 1.);
          const double bmag_i = gbmag(0., bi);
          const double bmag_j = gbmag(0., bj);
          const double* restrict ty = y[bi][k]; // rows shared across bins
          const double* restrict gi = G_block[bi][k - ks];
          const double* restrict gj = G_block[bj][k - ks];
          double* restrict vrx = vresx_pool[n][k - ks];
          for (int q=0; q<nchi; q++) {
            const double tyq = ty[q];
            const double k1cH0 = tyq*real_coverH0;
            const double F_i = Fy[bi][0][k][q] + Fy[bi][1][k][q] +
                bmag_i*ell_prefactor*Fy[bi][2][k][q]/(tyq*tyq);
            const double F_j = Fy[bj][0][k][q] + Fy[bj][1][k][q] +
                bmag_j*ell_prefactor*Fy[bj][2][k][q]/(tyq*tyq);
            const double F0_i = Fy[bi][0][k][q];
            const double F0_j = Fy[bj][0][k][q];
            const double plin = p_lin(k1cH0, apivx[n]);
            vrx[q] = ((F_i*F_j - F0_i*F0_j)*plin*invgf2x[n]
                      + gi[q]*gj[q])*(k1cH0*k1cH0*k1cH0);
            if (1 == alpha2) {
              // the counterterm of the pair (has_alpha2_galaxies): each
              // bin's RSD row R against the other's linear transfer
              // Delta1 = F0 + R, half from each side
              const double R_i = Fy[bi][1][k][q];
              const double R_j = Fy[bj][1][k][q];
              const double ct = 0.5*k1cH0*k1cH0*
                  (alpha2_bin[bj]*(F0_i + R_i)*R_j +
                   alpha2_bin[bi]*R_i*(F0_j + R_j));
              vrx[q] += ct*plin*invgf2x[n]*(k1cH0*k1cH0*k1cH0);
            }
            if (1 == nlk) {
              // the pair's one-loop velocity spectra (nl_kaiser_loop)
              const double vi[6] = {Fy[bi][0][k][q], Fy[bi][1][k][q],
                                    Fy[NLK0 + bi][0][k][q],
                                    Fy[NLK0 + bi][1][k][q],
                                    Fy[NLK0 + nbins + bi][0][k][q],
                                    Fy[NLK0 + nbins + bi][1][k][q]};
              const double vj[6] = {Fy[bj][0][k][q], Fy[bj][1][k][q],
                                    Fy[NLK0 + bj][0][k][q],
                                    Fy[NLK0 + bj][1][k][q],
                                    Fy[NLK0 + nbins + bj][0][k][q],
                                    Fy[NLK0 + nbins + bj][1][k][q]};
              const double t[4] = {tmpl[0][k - ks][q], tmpl[1][k - ks][q],
                                   tmpl[2][k - ks][q], tmpl[3][k - ks][q]};
              vrx[q] += nl_kaiser_loop(vi, vj, t)*(k1cH0*k1cH0*k1cH0);
            }
            if (1 == gg_kwin.active) { // the pair's step (see gg_kwin)
              vrx[q] *= gg_kwin_pass(k1cH0, gg_kwin.Kpair[n]);
            }
          }
          // Clx holds the non-Limber correction of the pair (the full
          // four-term C_l minus the Limber C_l, i.e. the FFT sum minus
          // the pair's DD and separable-linear Limber pieces): the
          // Fourier splice adds it on top of the pair Limber value at
          // each band center, exactly as the auto splice adds
          // Cnl - CLnl.
          const double tclx = simd_array_sum(vrx, nchi);
          Clx[n][k] = tclx * dlnk * 2. / M_PI
                      - CLdd_nlx[n][k]
                      - (CLlinx[n][k] - CLdd_linx[n][k]);
        }
      }
    }

    all_done = 1;
    for (int i=0; i <nbins; i++) {
      if (!converged[i]) {
        all_done = 0;
      }
    }
  }

  // an under-ranked bin may never fire the early exit: the evaluation
  // still completes every multipole up to the cap and splices to
  // Limber there, but the agreement test was never met - the log line
  // records that - and the bin pays full-cap FFTLog cost. Worth
  // knowing when tuning nrank; completing the range is not evidence
  // that the chosen rank suffices.
  for (int i=0; i<nbins; i++) {
    if (!converged[i] && tol > 0) {
      log_debug("lowrank gg: bin %d reached the cap l = %d unconverged "
                "(|Cl/CLnl - 1| >= %e)", i, LNL, tol);
    }
  }

  free(rowbuf);
  free((void*) lnk_block);
  if (NULL != tmpl) {
    free((void*) tmpl);
  }
  free((void*) active);
  free((void*) toutfwd);
  free((void*) eta_m);
  return CLnl;
}

// ---------------------------------------------------------------------------
// The low-rank counterpart of C_cl_tomo: blocks of 16 multipoles up to
// the path's own cap lowrank_DD_GG_lmax (not limits.LMAX_NOLIMBER), the
// per-bin early exit, and the Limber continuation of converged bins.
// w_gg_tomo dispatches here when use_lowrank_DD_GG = 1.
// ---------------------------------------------------------------------------
void C_cl_tomo_lowrank(
    double* const* const Cl, // [nbins][LMAX], clustering spectra
    double tol               // relative Limber agreement; zero disables exit
  )
{
  // the k window serves the Fourier scale cuts only; the real-space
  // projection never runs under it
  if (1 == gg_kwin.active) {
    log_fatal("%s: the k window is on (Fourier scale cuts only)", __func__);
    exit(1);
  }
  const int LNL   = lowrank_DD_GG_lmax;
  // the setter checked lmax against Ntable.LMAX, but Ntable may have
  // been re-initialized since: the caller's Cl rows are Ntable.LMAX
  // long and this function writes [0, lmax), so a cap beyond the table
  // would write past the rows
  if (LNL > Ntable.LMAX) {
    log_fatal("lowrank_DD_GG_lmax = %d > Ntable.LMAX = %d",
              LNL, Ntable.LMAX);
    exit(1);
  }
  const int nbins = redshift.clustering_nbin;
  if (LNL <= 0 || nbins <= 0) {
    log_fatal("C_cl_tomo_lowrank: invalid lmax = %d or lens bins = %d",
              LNL, nbins);
    exit(1);
  }
  const int BLOCK = 16; // C_cl_tomo_lowrank_core's per-block arrays
  const int nruns = (LNL + BLOCK - 1)/BLOCK;
  int runs[2*nruns];
  for (int r=0; r<nruns; r++) {
    runs[2*r]   = r*BLOCK;
    runs[2*r+1] = ((r + 1)*BLOCK < LNL) ? (r + 1)*BLOCK : LNL;
  }
  int LMAX[nbins];
  double** CLnl = C_cl_tomo_lowrank_core(Cl, LMAX, tol, runs, nruns,
                                         0, NULL, NULL, NULL);

  // Limber continuation of converged bins, as in C_cl_tomo: above its
  // freeze point LMAX[i] a bin takes the Limber values - the exact
  // batched CLnl up to l = LMIN_tab (where the interpolation table has
  // no nodes yet) and the C_gg_tomo_limber table above that.
  //
  // The C_gg_tomo_limber read interpolates its l table. That is fine
  // here and only here: this function serves real space, where these
  // C_l enter Legendre sums over thousands of multipoles and the
  // table is how every probe evaluates them. A Fourier data vector
  // never sees this loop - C_gg_tomo_lowrank_ells below evaluates its
  // Limber base exactly at the band centers (the nointerp batch), so
  // no table interpolation touches a measured ell.
  for (int i=0; i<nbins; i++) {
    for (int k=LMAX[i]; k<LNL; k++) {
      Cl[i][k] = (k > limits.LMIN_tab) ? C_gg_tomo_limber(k, i, i) : CLnl[i][k];
    }
  }
}

// ---------------------------------------------------------------------------
// C_gg_tomo_lowrank_ells: the low-rank twin of C_gg_tomo_ells, the
// Fourier band-center entry. The mechanics - Limber base everywhere,
// the non-Limber difference dC computed at the two integers around
// each band center and interpolated between them - are documented
// there.
//
// What differs: dC comes from C_cl_tomo_lowrank_core, under the
// path's own cap lowrank_DD_GG_lmax, and with tol = 0 - the early
// exit is a real-space optimization whose truncation step the band
// centers would see directly in chi2.
//
// The steps, in order:
//
//   1. the Limber base, evaluated exactly at every band center
//      (C_gg_tomo_limber_nointerp_ells - no table interpolation on a
//      measured ell);
//   2. mark the integer multipoles the splice needs: dC is computed
//      at the two integers around each band center, floor(ell) and
//      floor(ell) + 1, and interpolated linearly between them;
//   3. pack the marked integers into runs (below), call the core once
//      for all bins and runs;
//   4. splice: out += (1 - t) dC(l0) + t dC(l0 + 1), t the fractional
//      part of the band center;
//   5. with cross pairs installed, stash their band-center
//      corrections for C_gg_cross_tomo_ells (same evaluation).
// ---------------------------------------------------------------------------


void C_gg_tomo_lowrank_ells(
    const double* ells,  // array of multipole values (length nell)
    const int nell,      // number of multipole values
    const int NSIZE,     // number of gg power spectra (= clustering_nbin)
    double** out         // out: C_l^gg at the band centers [NSIZE][nell]
  )
{
  // Validation: one auto spectrum per lens bin.
  if (NSIZE <= 0 || NSIZE != redshift.clustering_nbin) {
    log_fatal(
        "C_gg_tomo_lowrank_ells: NSIZE = %d, expected %d",
        NSIZE, redshift.clustering_nbin);
    exit(1);
  }
  const int LNL   = lowrank_DD_GG_lmax;
  const int BLOCK = 16; // C_cl_tomo_lowrank_core's per-block arrays
  C_gg_tomo_limber_nointerp_ells(ells, nell, NSIZE, out);

  // Step 2: need[l] = 1 exactly where the splice will read dC - the
  // two integers around each band center. Everything else stays 0 and
  // is never computed.
  // Validation: a cap of two or more multipoles, with 2*LNL (the runs
  // array) in int range. need and runs are heap arrays: their size
  // follows the cap.
  if (LNL < 2 || LNL > INT_MAX/2) {
    log_fatal("invalid non-Limber multipole cap = %d", LNL);
    exit(1);
  }
  int* need = (int*) malloc1d_int(LNL);
  for (int l=0; l<LNL; l++) {
    need[l] = 0;
  }
  for (int i=0; i<nell; i++) {
    if (ells[i] >= 1.0 && ells[i] < LNL - 1.0) {
      const int l0 = (int) floor(ells[i]);
      need[l0] = 1;
      need[l0 + 1] = 1;
    }
  }
  // Step 3: pack the marked integers into runs - half-open intervals
  // [runs[2r], runs[2r+1]) of consecutive multipoles, each at most
  // BLOCK long, the unit the core's convergence blocks process.
  //
  // Walking l upward: when l is marked and the last run ends exactly
  // at l with room to spare, extend that run by one; otherwise open a
  // new run [l, l+1). Band centers usually sit far apart, so most
  // runs hold just the two integers of one band center.
  int* runs = (int*) malloc1d_int(2*LNL);
  int nruns = 0;
  for (int l=0; l<LNL; l++) {
    if (!need[l]) {
      continue;
    }
    if (nruns > 0 &&
        runs[2*nruns-1] == l &&
        runs[2*nruns-1] - runs[2*nruns-2] < BLOCK) {
      runs[2*nruns-1] = l + 1;  // extend the open run
    }
    else {
      runs[2*nruns]   = l;
      runs[2*nruns+1] = l + 1;
      nruns++;
    }
  }
  if (0 == nruns) {
    // no band center below the cap: everything stays Limber, and the
    // pairs get zero corrections
    if (get_gg_cross_npairs() > 0) {
      ggx_stash_store(ells, nell, LNL, get_gg_cross_npairs(), NULL);
    }
    free(need);
    free(runs);
    return;
  }

  double** Cnl = (double**) malloc2d(NSIZE, LNL);
  int LMAX[NSIZE];
  const int npairs = get_gg_cross_npairs();
  const int* pbi = (npairs > 0) ? get_gg_cross_bins_i() : NULL;
  const int* pbj = (npairs > 0) ? get_gg_cross_bins_j() : NULL;
  double** Clx = (npairs > 0) ? (double**) malloc2d(npairs, LNL) : NULL;
  double** CLnl = C_cl_tomo_lowrank_core(Cnl, LMAX, 0.0, runs, nruns,
                                         npairs, pbi, pbj, Clx);

  // Step 4: the splice. Each (bin, band center) writes only its own
  // out entry, so the parallel fill is deterministic. (The loop is
  // tiny next to the core call above; the pragma is for uniformity,
  // not speed.)
  #pragma omp parallel for collapse(2) schedule(static)
  for (int nz=0; nz<NSIZE; nz++) {
    for (int i=0; i<nell; i++) {
      if (ells[i] >= 1.0 && ells[i] < LNL - 1.0) {
        const int l0 = (int) floor(ells[i]);
        const double t = ells[i] - l0;
        // (tol = 0: no bin freezes, LMAX[nz] = lowrank_DD_GG_lmax)
        const double d0 = (l0 < LMAX[nz]) ?
          Cnl[nz][l0] - CLnl[nz][l0] : 0.0;
        const double d1 = (l0 + 1 < LMAX[nz]) ?
          Cnl[nz][l0 + 1] - CLnl[nz][l0 + 1] : 0.0;
        out[nz][i] += (1.0 - t)*d0 + t*d1;
      }
    }
  }

  // Step 5: the cross corrections at the band centers, stashed for
  // C_gg_cross_tomo_ells (the one-evaluation contract at ggx_stash)
  if (npairs > 0) {
    ggx_stash_store(ells, nell, LNL, npairs, Clx);
    free((void*) Clx);
  }
  free((void*) Cnl);
  free(need);
  free(runs);
}

// The white-noise constant of the one-loop galaxy spectrum under the
// IR k window.
//
// White noise here names a power that is constant in k, introduced by
// renormalizing the quadratic bias operators: a signed, deterministic
// model term, not the catalogue's Poisson shot noise and not a fitted
// stochastic amplitude.
//
// CosmoLike renormalizes the one-loop galaxy spectrum by subtracting
// the k -> 0 limits of the quadratic-operator templates (the sigma4
// subtractions of C_gg_tomo_limber_work). The subtracted spectrum is
// therefore the raw (unsubtracted) loop sum plus one constant power
// per bin pair,
//
//   P_wn = -(sigma4/2) c_i c_j D^2(z_i) D^2(z_j),  c = b2 + (2/3) bs2,
//
// where b2 and bs2 are the quadratic and tidal galaxy biases, D is the
// linear growth factor with D(0) = 1, and sigma4 is half the k -> 0
// plateau of P_d2d2 (pt_cfastpt.c). For an auto spectrum c_i = c_j,
// so P_wn <= 0; a cross pair's product c_i c_j can take either sign,
// and the algebra below is signed throughout. The raw loop sum
// carries a white-noise plateau of exactly -P_wn at low k, so in 3D
// the two cancel and the subtracted spectrum vanishes as k -> 0.
//
// The low-rank engine cannot project the subtracted spectrum: its
// factorization needs sqrt(P_gg), and the subtraction can drive the
// subtracted spectrum negative - per bin c_i = c_j gives P_wn < 0,
// so a strongly biased sample crosses zero at high k. Removing the
// subtraction makes the raw sum positive in far more cases; it is not
// a guarantee, and the decomposition's floor guards the remainder
// (C_gg_lowrank_decomp_work). The engine therefore projects the raw
// sum non-Limber and restores P_wn through its Limber splice.
// Without a window, restoring this k-independent term through Limber
// is exact, because a constant power projects locally by the closure
// relation of the spherical Bessel functions,
//
//   int_0^inf dk k^2 j_l(k chi1) j_l(k chi2)
//     = pi/(2 chi1^2) delta(chi1 - chi2),
//
// the non-Limber and Limber projections of a constant are equal. The
// identity covers the constant alone; it says nothing about the rest
// of the unequal-time galaxy model.
//
// The IR k window cuts the k integral at K = kmax/D(zbar) and breaks
// that equality. The raw sum is windowed inside the FFTLog sum, which
// keeps only the finite-k part of its plateau. The constant rides the
// Limber terms of the splice, whose node step keeps all (on a kept
// band of a thin bin) or nearly all of its local projection. The two
// plateau pieces then no longer cancel. With P_wn < 0 (every auto),
// C_l^IR comes out too negative and C_l^UV = full - IR too positive,
// each by the plateau fraction the finite-k kernel leaves above the
// cut; a cross pair with c_i c_j < 0 flips both signs, and the signed
// correction below covers either case.
//
// This function restores the cancellation. Per spectrum it replaces
// the Limber-step IR projection of P_wn (called L_K below) by the
// finite-k projection N_K with the same threshold the FFTLog sum uses
// - Kbin for an auto, Kpair for a pair - by adding N_K - L_K to the IR
// spectra in place. N_K is the windowed non-Limber projection of the
// constant,
//
//   N_K = -(sigma4/2) (2/pi) int_0^K dk k^2 Delta_i(k) Delta_j(k),
//
// where Delta_b(k) = int dchi f_b(chi) j_l(k chi) and f_b = W_gal D^2
// c_b collects bin b's radial kernel with the growth and bias factors
// of the constant. The k integral has a closed form per node pair
// (a, b) of the chi grid,
//
//   int_0^K dk k^2 j_l(ka) j_l(kb)
//     = K^2 [b j_l(Ka) j_{l-1}(Kb) - a j_{l-1}(Ka) j_l(Kb)]/(a^2 - b^2)
//
// and (K^3/2) [j_l(Ka)^2 - j_{l-1}(Ka) j_{l+1}(Ka)] at a = b, so N_K
// reduces to a double sum over the grid with no k integration left.
// L_K is the same constant through the Limber integrand of
// C_gg_tomo_limber_work / C_gg_cross_tomo_limber_work: f_i f_j / chi^2
// under the per-node step k <= kmax/D(a), the FPT k range and the RSD
// reach mask. Evaluating N_K and L_K on one shared chi grid lets their
// common full-projection part cancel node by node, so the small
// difference is far better converged than either term alone.
//
// The correction touches exactly the band centers the low-rank splice
// corrects, 1 <= ell < lowrank_DD_GG_lmax - 1, with N_K interpolated
// linearly between the two integers around each band center, as the
// splice interpolates its non-Limber difference. Above the cap the
// spectrum is Limber throughout, plateau and constant through the same
// node step, which is already consistent.
//
// Runs only under the IR window (set_gg_kwindow(kmax, 1); fatal
// otherwise) and only when the low-rank engine computes one-loop
// galaxies (use_lowrank_DD_GG and has_b2_galaxies); with either off
// there is no spliced constant to fix and it returns at once.
//
// Parameters:
//   ells - band centers (length nell)
//   nell - number of band centers
//   out  - autos [clustering_nbin][nell], corrected in place
//   outx - pairs [gg_cross_npairs][nell], corrected in place (NULL
//          without pairs)
// ---------------------------------------------------------------------------
void C_gg_kwindow_white_noise_ells(
    const double* ells,   // band centers (length nell)
    const int nell,       // number of band centers
    double** out,         // autos [clustering_nbin][nell]
    double** outx         // pairs [gg_cross_npairs][nell] (or NULL)
  )
{
  if (1 != gg_kwin.active || 1 != gg_kwin.keep_ir) {
    log_fatal("C_gg_kwindow_white_noise_ells needs the IR k window "
              "(set_gg_kwindow(kmax, 1))");
    exit(1);
  }
  const int nbins = redshift.clustering_nbin;
  if (nbins <= 0 || nbins > MAX_SIZE_ARRAYS) {
    log_fatal(
        "C_gg_kwindow_white_noise_ells: invalid lens bin count %d", nbins);
    exit(1);
  }
  if (1 != use_lowrank_DD_GG || 0 == has_b2_galaxies()) {
    return;
  }
  const int npairs = gg_cross_npairs;
  if (npairs > 0 && NULL == outx) {
    log_fatal("C_gg_kwindow_white_noise_ells: %d cross pairs and no "
              "output", npairs);
    exit(1);
  }
  const int LNL = lowrank_DD_GG_lmax;

  // Collect the integer multipoles N_K must be computed at: the splice
  // interpolates between l0 = floor(ell) and l0 + 1 around every band
  // center in [1, LNL - 1), so only those integers are needed. ls packs
  // them in ascending order; lidx maps an integer back to its slot.
  int* need = (int*) calloc(LNL + 2, sizeof(int));
  if (NULL == need) {
    log_fatal("array allocation failed");
    exit(1);
  }
  int lmax_need = 0;
  for (int i=0; i<nell; i++) {
    if (ells[i] >= 1.0 && ells[i] < LNL - 1.0) {
      const int l0 = (int) floor(ells[i]);
      need[l0] = 1;
      need[l0 + 1] = 1;
      if (l0 + 1 > lmax_need) {
        lmax_need = l0 + 1;
      }
    }
  }
  if (0 == lmax_need) {
    free(need);
    return;
  }
  int nls = 0;
  for (int l=1; l<=lmax_need; l++) {
    nls += need[l];
  }
  int* ls = (int*) malloc(sizeof(int)*nls);
  int* lidx = (int*) malloc(sizeof(int)*(lmax_need + 1));
  if (NULL == ls || NULL == lidx) {
    log_fatal("array allocation failed");
    exit(1);
  }
  {
    int m = 0;
    for (int l=0; l<=lmax_need; l++) {
      lidx[l] = -1;
      if (l >= 1 && 1 == need[l]) {
        lidx[l] = m;
        ls[m++] = l;
      }
    }
  }
  free(need);
  // Bessel orders 0 .. JROWS - 1 are tabulated: the closed form reads
  // j_{l-1}, and on the diagonal a = b also j_{l+1}, so the table goes
  // one order above the largest multipole needed
  const int JROWS = lmax_need + 2;

  // The FPT one-loop tables supply sigma4 and the k range they cover.
  // The Limber sums zero every one-loop entry outside that range,
  // constant included, and the RSD rows mask nodes whose second radius
  // (ell + 1)/k lies beyond the distance tables; L_K below must apply
  // the same masks, or the correction would move power the Limber terms
  // never carried. Serial warm-up, before the parallel loops (the FPT
  // tables are owned elsewhere when IA_code != 0).
  //
  // N_K's k integral starts at zero, not at the tables' k_min where
  // the constant really begins: each j_l rises from zero as
  // (k chi)^l, so the piece below k_min is many orders below the
  // correction itself, and cutting it would cost a second Bessel
  // table (the closed form at k_min as well as at K).
  FPT_bias_tables();
  const double s4 = FPTbias.sigma4;
  const double lnkmin = log(FPTbias.krange[RANGE_MIN]);
  const double lnkmax = log(FPTbias.krange[RANGE_MAX]);
  const int rsd = (1 == include_RSD_GG) ? 1 : 0;
  const double chi_a_min = (1 == rsd) ? chi(limits.a_min) : 0.0;

  // One uniform chi grid serves every bin: a step of 0.5 Mpc/h (in
  // c/H0 units here), halved per level of integration_accuracy
  // (Ntable.high_def_integration) up to level 2, then divided by
  // integration_accuracy_gg. At factor 1 the step is 0.5, 0.25 and
  // 0.125 Mpc/h at levels 0, 1 and 2 and above; factor 2 halves each.
  //
  // A shared grid matters for two reasons. Two bins' nodes coincide on
  // their support overlap, so the a = b closed-form limit applies there
  // instead of the 0/0 of the general form; and N_K and L_K below are
  // discretized on the same nodes, so the part they share cancels node
  // by node in the difference.
  const int hdi = abs(Ntable.high_def_integration);
  const int halvings = (hdi < 2) ? hdi : 2;
  const double h = (0.5/cosmology.coverH0)/((double) (1 << halvings))/
                   Ntable.integration_accuracy_gg;
  if (!(h > 0.0) || !isfinite(h)) {
    log_fatal("integration_accuracy_gg = %.17g gives an invalid chi step",
      Ntable.integration_accuracy_gg);
    exit(EXIT_FAILURE);
  }

  // Sample f_b = W_gal D^2 (b2 + (2/3) bs2) on each bin's support: the
  // radial kernel of the constant, one factor D^2 c per side of the
  // projection. gfb keeps D alone for the per-node Limber threshold
  // kmax/D(a) of L_K. Serial on purpose: W_gal, growfac and the bias
  // readers build lazy tables, and lazy builds from a parallel region
  // race. Nodes where |f| < 1e-12 max |f| (the zero-padded tails of the
  // n(z) histogram) are trimmed off: they contribute nothing and the
  // double sum below is quadratic in the node count.
  int q0[MAX_SIZE_ARRAYS];
  int nq[MAX_SIZE_ARRAYS];
  double* fb[MAX_SIZE_ARRAYS];
  double* gfb[MAX_SIZE_ARRAYS];
  for (int b=0; b<nbins; b++) {
    // the chi = 0 node carries no volume, and its Bessel recurrence would
    // divide by x = 0: the grid starts at node 1 at the latest
    const double qa_lens = ceil(chi(amax_lens(b))/h);
    const double qb_lens = floor(chi(amin_lens(b))/h);
    // The node indices chi/h are rounded in double and converted to int
    // only after this check: a large integration_accuracy_gg makes h
    // small and chi/h may exceed the int range, where the conversion is
    // undefined. The strict bound < INT_MAX also keeps qb + 1, the end
    // of the index range in the node count n below, representable.
    if (!(qa_lens >= INT_MIN && qa_lens < INT_MAX &&
          qb_lens >= INT_MIN && qb_lens < INT_MAX)) {
      log_fatal("integration_accuracy_gg = %.17g gives unrepresentable "
                "white-noise chi indices [%.17g, %.17g] for lens bin %d",
                Ntable.integration_accuracy_gg, qa_lens, qb_lens, b);
      exit(EXIT_FAILURE);
    }
    const int qa = (qa_lens < 1.0) ? 1 : (int) qa_lens;
    const int qb = (int) qb_lens;
    const int n  = (qb >= qa) ? qb - qa + 1 : 0;
    double* f  = (double*) malloc(sizeof(double)*((n > 0) ? n : 1));
    double* gf = (double*) malloc(sizeof(double)*((n > 0) ? n : 1));
    if (NULL == f || NULL == gf) {
      log_fatal("array allocation failed");
      exit(1);
    }
    double fmax = 0.0;
    for (int q=0; q<n; q++) {
      const double x = (qa + q)*h;
      const double a = a_chi(x);
      const double z = 1.0/a - 1.0;
      const double D = growfac(a);
      f[q]  = W_gal(a, b, hoverh0(a))*D*D*(gb2(z, b) + (2.0/3.0)*gbs2(z, b));
      gf[q] = D;
      if (fabs(f[q]) > fmax) {
        fmax = fabs(f[q]);
      }
    }
    int lo = 0;
    int hi = n - 1;
    if (fmax > 0.0) {
      while (lo < n && fabs(f[lo]) <= 1.0e-12*fmax) {
        lo++;
      }
      while (hi > lo && fabs(f[hi]) <= 1.0e-12*fmax) {
        hi--;
      }
    }
    if (fmax > 0.0 && lo <= hi) {
      q0[b] = qa + lo;
      nq[b] = hi - lo + 1;
      memmove(f, f + lo, sizeof(double)*nq[b]);
      memmove(gf, gf + lo, sizeof(double)*nq[b]);
    }
    else {
      q0[b] = 0;
      nq[b] = 0;
    }
    fb[b]  = f;
    gfb[b] = gf;
  }

  const int nspec = nbins + npairs;
  double** dN = (double**) malloc2d(nspec, nls); // N_K at the integers
  // One Bessel column per worker is enough for both sides of each
  // spectrum. Allocate it before entering the dynamic OpenMP loop.
  int nworkers = 1;
#ifdef _OPENMP
  nworkers = omp_get_max_threads();
#endif
  double** col_work = (double**) malloc2d(nworkers, JROWS);

  // the GSL error handler aborts the process by default; the Bessel
  // calls below check their status codes instead (handler restored
  // after the loop)
  gsl_error_handler_t* gsl_handler_saved = gsl_set_error_handler_off();
  int bessel_failed = 0;

  // One iteration computes N_K for one spectrum s - an auto (s < nbins)
  // or a cross pair - at every needed integer multipole: it tabulates
  // the spherical Bessel functions at that spectrum's own threshold K,
  // then runs the closed-form double sum over the two kernels' nodes.
  // Spectra are independent and their supports differ widely in size,
  // so the dynamic schedule balances the load; bessel_failed collects
  // the GSL status across threads through the OR reduction.
  #pragma omp parallel for schedule(dynamic, 1) reduction(|:bessel_failed)
  for (int s=0; s<nspec; s++) {
    if (bessel_failed) {
      continue;
    }
    int worker = 0;
#ifdef _OPENMP
    worker = omp_get_thread_num();
#endif
    const int bi = (s < nbins) ? s : gg_cross_i[s - nbins];
    const int bj = (s < nbins) ? s : gg_cross_j[s - nbins];
    const double K = ((s < nbins) ? gg_kwin.Kbin[s] :
                      gg_kwin.Kpair[s - nbins])*cosmology.coverH0;
    for (int m=0; m<nls; m++) {
      dN[s][m] = 0.0;
    }
    if (0 == nq[bi] || 0 == nq[bj]) {
      continue;
    }
    // Tabulate j_l(K chi) for l = 0 .. JROWS - 1 at every node of the
    // two bins, stored by order (J[l][q], contiguous in q so the double
    // sum below reads rows). Below the turning point in order (l < x)
    // the analytic j0 and j1 seed upward recurrence. Otherwise seed
    // downward recurrence with two GSL values. Orders above the Airy
    // tail cutoff leff remain zero.
    const int same = (bi == bj);
    double** Jt[2] = {NULL, NULL};
    double* Jdata[2] = {NULL, NULL};
    double* col = col_work[worker];
    for (int side=0; side<(same ? 1 : 2); side++) {
      const int b = (0 == side) ? bi : bj;
      if ((size_t)JROWS > SIZE_MAX/sizeof(double*) ||
          (size_t)nq[b] > SIZE_MAX/sizeof(double)/(size_t)JROWS) {
        bessel_failed = 1;
        break;
      }
      double** J = (double**) malloc((size_t)JROWS*sizeof(*J));
      double* flat = (double*) malloc((size_t)JROWS*nq[b]*sizeof(*flat));
      if (NULL == J || NULL == flat) {
        free(J);
        free(flat);
        bessel_failed = 1;
        break;
      }
      for (int l=0; l<JROWS; l++) {
        J[l] = flat + (size_t)l*nq[b];
      }
      Jt[side] = J;
      Jdata[side] = flat;
      for (int q=0; q<nq[b]; q++) {
        const double x = K*(q0[b] + q)*h;
        if (!(x > 0.0) || !isfinite(x)) {
          bessel_failed = 1;
          break;
        }
        // Clip the order while it is still a double. A finite k cut
        // can put the argument above the representable integer range.
        const double tail = floor(x + 20.0*cbrt(0.5*x) + 20.0);
        int leff = (int) fmin(JROWS - 1.0, tail);
        for (int l=0; l<JROWS; l++) {
          col[l] = 0.0;
        }
        if (x > leff + 1.0) {
          // All retained orders are in the oscillatory region. Starting
          // from the analytic j0 and j1 avoids GSL's high-x iteration
          // failure when seeding its high-order continued fraction.
          col[0] = sin(x)/x;
          if (leff >= 1) {
            col[1] = (col[0] - cos(x))/x;
          }
          for (int l=1; l<leff; l++) {
            col[l + 1] = ((2.0*l + 1.0)/x)*col[l] - col[l - 1];
          }
        } else {
          // Near the turning point and in the decaying tail, use the
          // stable downward recursion from the two GSL seeds.
          gsl_sf_result r1;
          gsl_sf_result r0;
          int st1 = gsl_sf_bessel_jl_e(leff + 1, x, &r1);
          int st0 = gsl_sf_bessel_jl_e(leff, x, &r0);
          int seed_underflow = 0;
          while (leff > 0 &&
                 (GSL_EUNDRFLW == st0 || GSL_EUNDRFLW == st1)) {
            seed_underflow = 1;
            leff--;
            st1 = gsl_sf_bessel_jl_e(leff + 1, x, &r1);
            st0 = gsl_sf_bessel_jl_e(leff, x, &r0);
          }
          if (0 == leff && GSL_SUCCESS == st0 &&
              GSL_EUNDRFLW == st1) {
            // At this point even j1 is below GSL's range.
            seed_underflow = 1;
            col[0] = r0.val;
          } else if (st0 != GSL_SUCCESS || st1 != GSL_SUCCESS) {
            bessel_failed = 1;
            break;
          } else {
            double jp = r1.val;
            double jc = r0.val;
            col[leff] = jc;
            for (int l=leff; l>=1; l--) {
              const double jm = (2.0*l + 1.0)/x*jc - jp;
              jp = jc;
              jc = jm;
              col[l - 1] = jm;
            }
          }
          if (seed_underflow) {
            // Above the last representable seed, the leading small-x
            // recurrence retains the remaining representable tail.
            for (int l=leff; l<JROWS - 1; l++) {
              col[l + 1] = col[l]*x/(2.0*l + 3.0);
            }
          }
        }
        for (int l=0; l<JROWS; l++) {
          J[l][q] = col[l];
        }
      }
      if (bessel_failed) {
        break;
      }
    }
    if (bessel_failed) {
      free(Jdata[0]);
      free(Jdata[1]);
      free(Jt[0]);
      free(Jt[1]);
      continue;
    }
    double** Ji = Jt[0];
    double** Jj = same ? Jt[0] : Jt[1];
    const double* restrict fi = fb[bi];
    const double* restrict fj = fb[bj];

    // The closed form turns N_K into a double sum over node pairs,
    //
    //   N_K = -(sigma4/2) (2/pi) K^2 h^2 sum_{a,b} f_i(a) f_j(b)
    //         I_l(x_a, x_b),
    //
    // where x = chi at the node and K^2 I_l is the k integral of
    // k^2 j_l(k x_a) j_l(k x_b) up to K. One m iteration evaluates one
    // integer multipole l; the inner pair of loops walks bin i's nodes
    // against bin j's. Hoisting the row pointers (order l and its two
    // neighbors, for both bins) lets the innermost loop read the
    // Bessel tables contiguously; restrict promises they do not alias
    // the output rows, so the compiler skips reload checks.
    for (int m=0; m<nls; m++) {
      const int l = ls[m];
      const double* restrict jla  = Ji[l];
      const double* restrict jlma = Ji[l - 1];
      const double* restrict jlpa = Ji[l + 1];
      const double* restrict jlb  = Jj[l];
      const double* restrict jlmb = Jj[l - 1];
      double S = 0.0;
      for (int a=0; a<nq[bi]; a++) {
        const int qa = q0[bi] + a;
        const double xa = qa*h;
        const double Aa = jla[a];
        const double Ba = jlma[a];
        // The general closed form is 0/0 at equal radii. On the shared
        // grid an equal radius can only be bin j's node with the same
        // grid index qa; that node (bd, when it lies inside bin j's
        // support) is skipped below and added through the a = b limit.
        const int bd = qa - q0[bj];
        double row = 0.0;
        // An auto pairs a kernel with itself: I_l(x_a, x_b) and
        // f_i f_j are both symmetric under a <-> b, so only the nodes
        // above the diagonal are summed and the row is doubled.
        const int b0 = same ? a + 1 : 0;
        for (int b=b0; b<nq[bj]; b++) {
          if (b == bd) {
            continue;
          }
          // the off-diagonal closed form, without the K^2 prefactor:
          // I_l = [x_b j_l(Kx_a) j_{l-1}(Kx_b)
          //        - x_a j_{l-1}(Kx_a) j_l(Kx_b)]/(x_a^2 - x_b^2)
          const double xb = (q0[bj] + b)*h;
          row += fj[b]*(xb*Aa*jlmb[b] - xa*Ba*jlb[b])/(xa*xa - xb*xb);
        }
        if (same) {
          row *= 2.0;
        }
        if (bd >= 0 && bd < nq[bj]) {
          // the a = b limit, again without the K^2 prefactor:
          // I_l = (K/2) [j_l(Kx_a)^2 - j_{l-1}(Kx_a) j_{l+1}(Kx_a)]
          row += fj[bd]*0.5*K*(Aa*Aa - Ba*jlpa[a]);
        }
        S += fi[a]*row;
      }
      // assemble N_K: the amplitude -(sigma4/2) of the constant (its
      // c_i c_j D^4 factors already live in f_i f_j), the (2/pi) of the
      // non-Limber measure, the K^2 common to both closed forms, and
      // one grid step h per chi integral
      dN[s][m] = -0.5*s4*(2.0/M_PI)*K*K*h*h*S;
    }
    free(Jdata[0]);
    free(Jt[0]);
    if (!same) {
      free(Jdata[1]);
      free(Jt[1]);
    }
  }
  free(col_work);
  gsl_set_error_handler(gsl_handler_saved);
  if (bessel_failed) {
    log_fatal("C_gg_kwindow_white_noise_ells: spherical Bessel "
              "workspace or evaluation failed");
    exit(1);
  }

  // Apply the correction. One iteration finishes one (spectrum, band
  // center) pair: N_K at the band center, interpolated linearly between
  // the two integers exactly as the splice interpolates its non-Limber
  // difference, minus L_K - the Limber-step projection the IR spectra
  // already carry, so what the splice put in is what comes out. L_K is
  // rebuilt here rather than read from the engine: it is a plain 1D
  // integral, and on this same grid its full-projection part cancels
  // against N_K's. Its integrand mirrors the Limber workers': the node
  // step k <= kmax/D(a), the FPT k range and the RSD reach mask, so no
  // node contributes here that did not contribute there.
  #pragma omp parallel for collapse(2) schedule(static)
  for (int s=0; s<nspec; s++) {
    for (int i=0; i<nell; i++) {
      if (!(ells[i] >= 1.0 && ells[i] < LNL - 1.0)) {
        continue;
      }
      const int bi = (s < nbins) ? s : gg_cross_i[s - nbins];
      const int bj = (s < nbins) ? s : gg_cross_j[s - nbins];
      const int l0 = (int) floor(ells[i]);
      const double t = ells[i] - l0;
      const double NK = (1.0 - t)*dN[s][lidx[l0]] + t*dN[s][lidx[l0 + 1]];
      // the Limber integrand f_i f_j / chi^2 lives on the overlap of
      // the two trimmed supports, in shared-grid indices
      const int qlo = (q0[bi] > q0[bj]) ? q0[bi] : q0[bj];
      const int qe_i = q0[bi] + nq[bi];
      const int qe_j = q0[bj] + nq[bj];
      const int qhi = (qe_i < qe_j) ? qe_i : qe_j;
      const double ell = ells[i] + 0.5;
      double LK = 0.0;
      for (int q=qlo; q<qhi; q++) {
        const double x = q*h;
        const double k = ell/x; // the Limber wavenumber of this node
        const double lnk = log(k);
        // outside the FPT k range the Limber sums zero their one-loop
        // entries, the constant among them
        if (lnk < lnkmin || lnk > lnkmax) {
          continue;
        }
        // the RSD rows mask the whole node when the second sampling
        // radius (ell + 1)/k reaches beyond the distance tables
        if (1 == rsd && (ell + 1.0)/k > chi_a_min) {
          continue;
        }
        // the per-node window step: D depends on chi alone, so either
        // bin's growth table serves; the threshold kmax/D(a) is in
        // h/Mpc and coverH0 converts it to the engines' k units
        const double D = gfb[bi][q - q0[bi]];
        if (k > gg_kwin.kmax/D*cosmology.coverH0) {
          continue;
        }
        LK += fb[bi][q - q0[bi]]*fb[bj][q - q0[bj]]/(x*x);
      }
      // the amplitude -(sigma4/2) and one grid step h; the c_i c_j D^4
      // factors of the constant already live in f_i f_j
      LK *= -0.5*s4*h;
      const double delta = NK - LK;
      if (s < nbins) {
        out[s][i] += delta;
      }
      else {
        outx[s - nbins][i] += delta;
      }
    }
  }

  free(dN);
  for (int b=0; b<nbins; b++) {
    free(fb[b]);
    free(gfb[b]);
  }
  free(ls);
  free(lidx);
}
