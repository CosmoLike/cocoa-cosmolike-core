#include "cosmolike/cmb_data_vector/structs_cmb.h"
#include "cosmolike/cmb_data_vector/cosmo2D_cmb.h"
#include "cosmolike/cmb_data_vector/cosmo2D_scuts_cmb.h"
#include <gsl/gsl_math.h>
#include <limits.h>
#include <math.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <stdlib.h>

#include <gsl/gsl_integration.h>

#include "cosmolike/bias.h"
#include "cosmolike/basics.h"
#include "cosmolike/cosmo3D.h"
#include "cosmolike/cosmo2D.h"
#include "cosmolike/cosmo2D_scuts.h"
#include "cosmolike/halo_model/halo.h"
#include "cosmolike/IA.h"
#include "cosmolike/pt_cfastpt.h"
#include "cosmolike/radial_weights.h"
#include "cosmolike/redshift_spline.h"
#include "cosmolike/structs.h"
#include "log.c/src/log.h"



#if COSMOLIKE_NATIVE_AVX2
// Consume successive multipoles in groups of four. Only the final
// reduction regroups products, so roundoff can differ from a serial sum.
HEDLEY_NEVER_INLINE static void legendre_block_filtered_4x2(
    const int lb,                // first multipole in this block
    const int le,                // upper bound, excluded
    const double* const cl[4],   // four C_l rows
    const double* const pl[2],   // two Legendre kernel rows
    const double* restrict cf,   // filter values [lmax]
    v4d sums[2][4]               // persistent sums [angle][spectrum]
  )
{
  const double* restrict cl0 = cl[0];
  const double* restrict cl1 = cl[1];
  const double* restrict cl2 = cl[2];
  const double* restrict cl3 = cl[3];
  const double* restrict pl0 = pl[0];
  const double* restrict pl1 = pl[1];

  v4d sum00 = sums[0][0], sum01 = sums[1][0];
  v4d sum10 = sums[0][1], sum11 = sums[1][1];
  v4d sum20 = sums[0][2], sum21 = sums[1][2];
  v4d sum30 = sums[0][3], sum31 = sums[1][3];

  for (int l=lb; l<=le-4; l+=4) {
    const v4d vf = simde_mm256_loadu_pd(cf + l);
    const v4d vpl0 = simde_mm256_loadu_pd(pl0 + l);
    const v4d vpl1 = simde_mm256_loadu_pd(pl1 + l);
    const v4d vpf0 = simde_mm256_mul_pd(vpl0, vf);
    const v4d vpf1 = simde_mm256_mul_pd(vpl1, vf);
    const v4d vcl0 = simde_mm256_loadu_pd(cl0 + l);
    const v4d vcl1 = simde_mm256_loadu_pd(cl1 + l);
    const v4d vcl2 = simde_mm256_loadu_pd(cl2 + l);
    const v4d vcl3 = simde_mm256_loadu_pd(cl3 + l);
    sum00 = simde_mm256_fmadd_pd(vpf0, vcl0, sum00);
    sum01 = simde_mm256_fmadd_pd(vpf1, vcl0, sum01);
    sum10 = simde_mm256_fmadd_pd(vpf0, vcl1, sum10);
    sum11 = simde_mm256_fmadd_pd(vpf1, vcl1, sum11);
    sum20 = simde_mm256_fmadd_pd(vpf0, vcl2, sum20);
    sum21 = simde_mm256_fmadd_pd(vpf1, vcl2, sum21);
    sum30 = simde_mm256_fmadd_pd(vpf0, vcl3, sum30);
    sum31 = simde_mm256_fmadd_pd(vpf1, vcl3, sum31);
  }

  sums[0][0] = sum00;
  sums[1][0] = sum01;
  sums[0][1] = sum10;
  sums[1][1] = sum11;
  sums[0][2] = sum20;
  sums[1][2] = sum21;
  sums[0][3] = sum30;
  sums[1][3] = sum31;
}
#endif

// ---------------------------------------------------------------------------
// Legendre sums with a multipole filter, for every spectrum nz and theta bin i:
//
//   w_vec[nz*ntheta + i] = sum_{l=lmin}^{lmax-1} (Pl[i][l]*filter[l])*Cl[nz][l]
//
// The filtered counterpart of legendre_sums (cosmo2D.c; the reasons for
// the grouping are given there): 4 spectra and 4 theta bins per pass over
// l.
//
// The product keeps the left-to-right order of the plain reference
// loop, sum += Pl[i][l]*filter[l]*Cl[nz][l], that is (Pl*filter)*Cl,
// and every (nz, i) keeps its own sum, so the results are bitwise those
// of that loop. Pl*filter is formed once per theta bin of the group
// instead of once per (nz, i).
//
// (w_ks_tomo, cmb_data_vector/cosmo2D_cmb.c, multiplies Cl*filter first;
// the two orders agree to rounding.)
//
// Thread safety: call outside parallel regions.
//
// ---------------------------------------------------------------------------
static void legendre_sums_filtered(
    const int NSIZE,       // number of spectra
    const int ntheta,      // number of angular bins
    const int lmin,        // first multipole, included
    const int lmax,        // upper multipole bound, excluded
    double** Pl,           // bin-averaged Legendre kernels [ntheta,lmax]
    const double* filter,  // beam and multipole filter [lmax]
    double** Cl,           // angular spectra [NSIZE,lmax]
    double* w_vec          // result indexed by spectrum then angle
  )
{
#if COSMOLIKE_NATIVE_AVX2
  const int block_size = 1024;
  const int tail = lmax - (lmax - lmin) % 4;

  #pragma omp parallel for collapse(2) schedule(static)
  for (int nz=0; nz<NSIZE; nz+=4) {
    for (int i=0; i<ntheta; i+=4) {
      const int nz1 = (nz + 1 < NSIZE) ? nz + 1 : NSIZE - 1;
      const int nz2 = (nz + 2 < NSIZE) ? nz + 2 : NSIZE - 1;
      const int nz3 = (nz + 3 < NSIZE) ? nz + 3 : NSIZE - 1;
      const int i1  = (i + 1 < ntheta) ? i + 1 : ntheta - 1;
      const int i2  = (i + 2 < ntheta) ? i + 2 : ntheta - 1;
      const int i3  = (i + 3 < ntheta) ? i + 3 : ntheta - 1;

      const double* const cl[4] = {Cl[nz], Cl[nz1], Cl[nz2], Cl[nz3]};
      const double* const pl[4] = {Pl[i], Pl[i1], Pl[i2], Pl[i3]};
      // Angle-major accumulators keep a two-angle pass contiguous.
      v4d sums[4][4];
      for (int b=0; b<4; b++) {
        for (int a=0; a<4; a++) {
          sums[b][a] = simde_mm256_setzero_pd();
        }
      }
      for (int lb=lmin; lb<lmax;) {
        const int le = (lmax - lb < block_size) ? lmax : lb + block_size;
        legendre_block_filtered_4x2(lb, le, cl, pl, filter, sums);
        legendre_block_filtered_4x2(lb, le, cl, pl + 2, filter, sums + 2);
        lb = le;
      }

      for (int a=0; a<4; a++) {
        for (int b=0; b<4; b++) {
          if (nz + a < NSIZE && i + b < ntheta) {
            double sum = simd_horizontal_sum(sums[b][a]);
            for (int l=tail; l<lmax; l++) {
              sum += (pl[b][l] * filter[l]) * cl[a][l];
            }
            w_vec[(nz + a)*ntheta + (i + b)] = sum;
          }
        }
      }
    }
  }
#else
  // nz and i are the first spectrum and the first theta bin of the group,
  // which covers spectra nz .. nz+3 and theta bins i .. i+3
  #pragma omp parallel for collapse(2) schedule(static)
  for (int nz=0; nz<NSIZE; nz+=4) {
    for (int i=0; i<ntheta; i+=4) {
      // past the end: repeats of the last valid spectrum / theta bin,
      // computed but never stored (see legendre_sums in cosmo2D.c)
      const int nz1 = (nz + 1 < NSIZE) ? nz + 1 : NSIZE - 1;
      const int nz2 = (nz + 2 < NSIZE) ? nz + 2 : NSIZE - 1;
      const int nz3 = (nz + 3 < NSIZE) ? nz + 3 : NSIZE - 1;
      const int i1  = (i + 1 < ntheta) ? i + 1 : ntheta - 1;
      const int i2  = (i + 2 < ntheta) ? i + 2 : ntheta - 1;
      const int i3  = (i + 3 < ntheta) ? i + 3 : ntheta - 1;

      const double* restrict cf  = filter;
      const double* restrict cl0 = Cl[nz];   // spectra nz .. nz+3
      const double* restrict cl1 = Cl[nz1];
      const double* restrict cl2 = Cl[nz2];
      const double* restrict cl3 = Cl[nz3];
      const double* restrict pl0 = Pl[i];    // kernel of theta bins i .. i+3
      const double* restrict pl1 = Pl[i1];
      const double* restrict pl2 = Pl[i2];
      const double* restrict pl3 = Pl[i3];

      // sum<a><b>: the sum of spectrum nz + a and theta bin i + b
      double sum00 = 0.0;
      double sum01 = 0.0;
      double sum02 = 0.0;
      double sum03 = 0.0;
      double sum10 = 0.0;
      double sum11 = 0.0;
      double sum12 = 0.0;
      double sum13 = 0.0;
      double sum20 = 0.0;
      double sum21 = 0.0;
      double sum22 = 0.0;
      double sum23 = 0.0;
      double sum30 = 0.0;
      double sum31 = 0.0;
      double sum32 = 0.0;
      double sum33 = 0.0;

      #pragma omp simd reduction(+:sum00,sum01,sum02,sum03,\
                                   sum10,sum11,sum12,sum13,\
                                   sum20,sum21,sum22,sum23,\
                                   sum30,sum31,sum32,sum33)
      for (int l=lmin; l<lmax; l++) {
        // Pl*filter of the four theta bins: (Pl*filter)*Cl below is the
        // product order of the reference loop
        const double pf0 = pl0[l] * cf[l];
        const double pf1 = pl1[l] * cf[l];
        const double pf2 = pl2[l] * cf[l];
        const double pf3 = pl3[l] * cf[l];

        sum00 += pf0 * cl0[l];
        sum01 += pf1 * cl0[l];
        sum02 += pf2 * cl0[l];
        sum03 += pf3 * cl0[l];

        sum10 += pf0 * cl1[l];
        sum11 += pf1 * cl1[l];
        sum12 += pf2 * cl1[l];
        sum13 += pf3 * cl1[l];

        sum20 += pf0 * cl2[l];
        sum21 += pf1 * cl2[l];
        sum22 += pf2 * cl2[l];
        sum23 += pf3 * cl2[l];

        sum30 += pf0 * cl3[l];
        sum31 += pf1 * cl3[l];
        sum32 += pf2 * cl3[l];
        sum33 += pf3 * cl3[l];
      }

      // store the sums of the spectra and theta bins that exist
      const double sum[4][4] = {{sum00, sum01, sum02, sum03},
                                {sum10, sum11, sum12, sum13},
                                {sum20, sum21, sum22, sum23},
                                {sum30, sum31, sum32, sum33}};
      for (int a=0; a<4; a++) {
        for (int b=0; b<4; b++) {
          if (nz + a < NSIZE && i + b < ntheta) {
            w_vec[(nz + a)*ntheta + (i + b)] = sum[a][b];
          }
        }
      }
    }
  }
#endif
}

// Shared state between dC_ks_dlnk_tomo_limber (which builds the dC table)
// and dlnw_ks_dlnk_tomo_nointerp (which blends its ln k rows): the table
// pointer, its (ln l, ln k) grid and its node counts.
static struct {
  double*** tab;
  scuts_log_grid grid;
  int nlnk;
  int nell;
} dCks_ = {0};


// ---------------------------------------------------------------------------
// Cached dC_ks/dlnk (2011.06469 eq 17): interpolates a (ln k, ln l)
// table filled by dC_ks_dlnk_tomo_limber_work
// (cmb_data_vector/cosmo2D_cmb.c).
//
// One table entry = one Limber node, as in the ss case (with k in
// h/Mpc the chi of this relation is in Mpc/h; the fK below is the same
// distance expressed in c/H0 units):
//
//   fixed l:  k -> chi = (l + 1/2)/k -> a(chi) -> one evaluation of
//   the C_ks integrand core (W_kappa - W_source*IA_A1)*W_k*P_delta
//
// times the change-of-variables amplitude:
//
//   dC_ks/dlnk(k, l) = core * pf1*pf2/fK,
//
// with fK = chi(a) the node's comoving distance in units of c/H0 (as in
// the ss case: the comoving angular diameter distance only in a flat
// cosmology) and the curved-sky prefactors of the spin-0 x spin-2
// cross (1812.05995 eqs 74-79):
//
//   pf1 = l*(l+1)/(l+1/2)^2                    (CMB kappa, spin-0)
//   pf2 = sqrt((l-1)*l*(l+1)*(l+2))/(l+1/2)^2  (shear, spin-2)
//
// The entry is exactly 0 when the node falls outside bin ni's source
// support. See the _work header for the derivation and the
// normalize-mode contract; this lookup function fills its table in the raw
// mode (normalize = 0), so the entries are dC itself, not dC/C.
//
// Table design: [shear_nbin][nlnk][nell] (the ks cross has one component
// per source bin, so there is no EE/BB leading dimension), on the same
// (ln k, ln l) grid as the ss tables: the Ntable.dCX_dlnk k range and
// 1 <= l <= Ntable.LMAX + 1; a (k, l) outside the table returns 0.
//
// When the internal coarse grids are active (Ntable.N_ell[NODES_COARSE] on
// the ell axis, Ntable.dCX_dlnk_nlnk[NODES_COARSE] on ln k), the exact
// evaluations run on the coarse nodes and a tensor-product bicubic
// upsamples onto the unchanged dense table (see the strategy note in
// the refill block).
//
// Cache invalidation:
// - recomputes when any of these change: cosmology.random,
//   nuisance.random_photoz_shear, nuisance.random_ia,
//   redshift.random_shear, Ntable.random (the same keys as the C_ks
//   C_ell cache)
// - cmb.random is not a key: the CMB beam enters only downstream, in
//   the w_ks projection
// - allocation and grid limits rebuild on Ntable.random, or on a change
//   of redshift.shear_nbin, which also forces a refill
//
// Parameters:
//   k  - wavenumber in (Mpc/h)^-1
//   l  - multipole (continuous)
//   ni - source redshift bin
//
// Returns:
//   dC_ks/dlnk at (k, l) for bin ni; 0 outside the table
// ---------------------------------------------------------------------------
double dC_ks_dlnk_tomo_limber(
    const double k,   // wavenumber in (Mpc/h)^-1
    const double l,   // multipole
    const int ni      // source redshift bin
  )
{
  static uint64_t cache[MAX_SIZE_ARRAYS];
  static double*** table;
  // table grid: ln l (lnl_min, lnl_max, dlnl), ln k (lnk_min, lnk_max, dlnk)
  static scuts_log_grid grid;
  static int nell;
  static int nlnk;
  static double* lnkx = NULL; // fine ln k nodes
  static double* lxv = NULL;  // fine ell values
  static int nkc = 0;         // used ln k node count (= nlnk when exact)
  static int nlc = 0;         // used ell node count  (= nell when exact)
  static double dkc = 0.;     // used grid spacings (ln k, ln l)
  static double dlc = 0.;
  static double* lnkc = NULL; // coarse ln k nodes
  static double* lxc = NULL;  // coarse ell values
  static double*** tabc = NULL; // coarse dC values

  // Validation: the source bins size the table rows below.
  if (redshift.shear_nbin <= 0) {
    log_fatal("source bins not initialized");
    exit(1);
  }
  // one row per source bin: cache[5] holds the bin count of the tables
  if (NULL == table ||
      fdiff2(cache[4], Ntable.random) ||
      cache[5] != (uint64_t) redshift.shear_nbin) {
    nell = Ntable.N_ell[NODES_DENSE];
    grid.lnl_min = 0.0; // ln(l = 1): the grid covers every multipole l >= 1
    grid.lnl_max = log(Ntable.LMAX + 1.);
    grid.dlnl = (grid.lnl_max - grid.lnl_min) / ((double) nell - 1.);

    nlnk = Ntable.dCX_dlnk_nlnk[NODES_DENSE];
    grid.lnk_min = log(Ntable.dCX_dlnk_k[RANGE_MIN]);
    grid.lnk_max = log(Ntable.dCX_dlnk_k[RANGE_MAX]);
    grid.dlnk = (grid.lnk_max - grid.lnk_min) / ((double) nlnk - 1.);

    if (NULL != table) {
      free(table);
    }
    table = (double***) malloc3d(redshift.shear_nbin, nlnk, nell);

    dCks_.tab = table;
    dCks_.grid = grid;
    dCks_.nlnk = nlnk;
    dCks_.nell = nell;

    if (NULL != lnkx) {
      free(lnkx);
    }
    lnkx = (double*) malloc1d(nlnk);
    for (int i_lnk=0; i_lnk<nlnk; i_lnk++) {
      lnkx[i_lnk] = grid.lnk_min + i_lnk*grid.dlnk;
    }
    if (NULL != lxv) {
      free(lxv);
    }
    lxv = (double*) malloc1d(nell);
    for (int i=0; i<nell; i++) {
      lxv[i] = exp(grid.lnl_min + i*grid.dlnl);
    }

    // Coarse-grid workspace: allocations live here, in the Ntable
    // rebuild block; the per-cosmology refill only fills.
    //
    // Each axis coarsens independently: Ntable.N_ell[NODES_COARSE] on the
    // ell axis (smooth) and Ntable.dCX_dlnk_nlnk[NODES_COARSE] on the ln k
    // axis (where the BAO wiggles live; structs.c records the measured RF
    // error of its default). An axis whose knob is 0 (off) or out of
    // range - fewer than the 4 nodes a natural cubic spline needs, or
    // not below the exact count - keeps its exact count.
    if (NULL != lnkc) {
      free(lnkc);
      lnkc = NULL;
    }
    if (NULL != lxc) {
      free(lxc);
      lxc = NULL;
    }
    if (NULL != tabc) {
      free(tabc);
      tabc = NULL;
    }
    const int nk_int = Ntable.dCX_dlnk_nlnk[NODES_COARSE];
    const int nl_int = Ntable.N_ell[NODES_COARSE];
    nkc = (nk_int > 3 && nk_int < nlnk) ? nk_int : nlnk;
    nlc = (nl_int > 3 && nl_int < nell) ? nl_int : nell;
    dkc = (grid.lnk_max - grid.lnk_min) / ((double) nkc - 1.0);
    dlc = (grid.lnl_max - grid.lnl_min) / ((double) nlc - 1.0);
    if (nkc < nlnk || nlc < nell) {
      lnkc = (double*) malloc1d(nkc);
      for (int i_lnk=0; i_lnk<nkc; i_lnk++) {
        lnkc[i_lnk] = grid.lnk_min + i_lnk*dkc;
      }
      lxc = (double*) malloc1d(nlc);
      for (int i=0; i<nlc; i++) {
        lxc[i] = exp(grid.lnl_min + i*dlc);
      }
      tabc = (double***) malloc3d(redshift.shear_nbin, nkc, nlc);
    }
  }
  if (fdiff2(cache[0], cosmology.random) ||
      fdiff2(cache[1], nuisance.random_photoz_shear) ||
      fdiff2(cache[2], nuisance.random_ia) ||
      fdiff2(cache[3], redshift.random_shear) ||
      fdiff2(cache[4], Ntable.random) ||
      cache[5] != (uint64_t) redshift.shear_nbin)
  {
    if (nkc < nlnk || nlc < nell) {
      // Internal coarse grid, in 2D: exact single-node Limber on the
      // (nkc x nlc) coarse nodes, then the tensor-product natural
      // bicubic of spline2d_upsample_uniform (basics.c) fills the
      // unchanged dense table (full strategy note: the refill of
      // dC_ss_dlnk_tomo_limber, cosmo2D_scuts.c; the ell axis is smooth,
      // the ln k axis carries the BAO wiggles; structs.c records the
      // default's measured RF error).
      dC_ks_dlnk_tomo_limber_work(lnkc, nkc, lxc, nlc,
                                redshift.shear_nbin, 0, tabc);

      // one tensor-product bicubic upsample per stored plane (each
      // call reads and writes only its own plane, so the planes
      // thread freely); an axis left exact passes through
      // (near-)unchanged
      #pragma omp parallel for schedule(static)
      for (int nz=0; nz<redshift.shear_nbin; nz++) {
        spline2d_upsample_uniform(tabc[nz], nkc, nlc, dkc, dlc,
                                  table[nz], nlnk, nell);
      }
    }
    else {
      // exact fill: one single-node Limber evaluation per dense
      // (ln k, ln l) node, no upsampling
      dC_ks_dlnk_tomo_limber_work(lnkx, nlnk, lxv, nell,
                                redshift.shear_nbin, 0, table);
    }
    cache[0] = cosmology.random;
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
  if (!(l > 0.0) || !(k > 0.0)) {
    return 0.0;
  }
  const double lnl = log(l);
  const double lnk = log(k);
  if (lnk < grid.lnk_min || lnk > grid.lnk_max ||
      lnl < grid.lnl_min || lnl > grid.lnl_max) {
    return 0.0;
  }
  return interpol2d(table[ni],
                    nlnk, grid.lnk_min, grid.lnk_max, grid.dlnk, lnk,
                    nell, grid.lnl_min, grid.lnl_max, grid.dlnl, lnl);
}


// ---------------------------------------------------------------------------
// Cached dlnC_ks/dlnk = (dC_ks/dlnk)/C_ks (2011.06469 eq 17): interpolates
// a (ln k, ln l) table filled by the normalized (normalize = 1) mode of
// dC_ks_dlnk_tomo_limber_work, which computes the C_ks rows with its own
// per-bin quadrature and divides each dC row in place (see
// dC_ks_dlnk_tomo_limber above for the tabulated node amplitude).
//
// Each tabulated numerator entry is the single Limber-node evaluation
//
//   dC_ks/dlnk(k, l) = core * pf1*pf2/fK,
//
// at chi(a) = (l + 1/2)/k (see dC_ks_dlnk_tomo_limber above for the
// spin-0 x spin-2 prefactors), and the denominator C_ks(l) row comes
// from the _work function's own per-bin Gauss-Legendre quadrature. The
// division is guarded: an effectively zero dC entry passes through
// unnormalized and an effectively zero C_ks maps the entry to 0.
//
// Table design: [shear_nbin][nlnk][nell] (one component per source
// bin), with nlnk = Ntable.dCX_dlnk_nlnk[NODES_DENSE] log-spaced k in
// [Ntable.dCX_dlnk_k[RANGE_MIN], Ntable.dCX_dlnk_k[RANGE_MAX]] and
// nell = Ntable.N_ell[NODES_DENSE] log-spaced multipoles covering
// 1 <= l <= Ntable.LMAX + 1 (the same grid as
// dC_ks_dlnk_tomo_limber); lookups interpolate bilinearly in
// (ln k, ln l) and a (k, l) outside the table returns 0.
//
// When the internal coarse grids are active (Ntable.N_ell[NODES_COARSE] on
// the ell axis, Ntable.dCX_dlnk_nlnk[NODES_COARSE] on ln k), the exact
// evaluations run on the coarse nodes and a tensor-product bicubic
// upsamples onto the unchanged dense table (see the strategy note in
// the refill block).
//
// Cache invalidation:
// - recomputes when any of these change: cosmology.random,
//   nuisance.random_photoz_shear, nuisance.random_ia,
//   redshift.random_shear, Ntable.random
// - cmb.random is not a key: the CMB beam enters only downstream, in
//   the w_ks projection
// - allocation and grid limits rebuild on Ntable.random, or on a change
//   of redshift.shear_nbin, which also forces a refill
//
// Parameters:
//   k  - wavenumber in (Mpc/h)^-1
//   l  - multipole (continuous)
//   ni - source redshift bin
//
// Returns:
//   dlnC_ks/dlnk at (k, l) for bin ni; 0 outside the table
// ---------------------------------------------------------------------------
double dlnC_ks_dlnk_tomo_limber(
    const double k,   // wavenumber in (Mpc/h)^-1
    const double l,   // multipole
    const int ni      // source redshift bin
  )
{
  static uint64_t cache[MAX_SIZE_ARRAYS];
  static double*** table;
  // table grid: ln l (lnl_min, lnl_max, dlnl), ln k (lnk_min, lnk_max, dlnk)
  static scuts_log_grid grid;
  static int nell;
  static int nlnk;
  static double* lnkx = NULL; // fine ln k nodes
  static double* lxv = NULL;  // fine ell values
  static int nkc = 0;         // used ln k node count (= nlnk when exact)
  static int nlc = 0;         // used ell node count  (= nell when exact)
  static double dkc = 0.;     // used grid spacings (ln k, ln l)
  static double dlc = 0.;
  static double* lnkc = NULL; // coarse ln k nodes
  static double* lxc = NULL;  // coarse ell values
  static double*** tabc = NULL; // coarse dC values

  // Validation: the source bins size the table rows below.
  if (redshift.shear_nbin <= 0) {
    log_fatal("source bins not initialized");
    exit(1);
  }
  // one row per source bin: cache[5] holds the bin count of the tables
  if (NULL == table ||
      fdiff2(cache[4], Ntable.random) ||
      cache[5] != (uint64_t) redshift.shear_nbin) {
    nell = Ntable.N_ell[NODES_DENSE];
    grid.lnl_min = 0.0; // ln(l = 1): the grid covers every multipole l >= 1
    grid.lnl_max = log(Ntable.LMAX + 1.);
    grid.dlnl = (grid.lnl_max - grid.lnl_min) / ((double) nell - 1.);

    nlnk = Ntable.dCX_dlnk_nlnk[NODES_DENSE];
    grid.lnk_min = log(Ntable.dCX_dlnk_k[RANGE_MIN]);
    grid.lnk_max = log(Ntable.dCX_dlnk_k[RANGE_MAX]);
    grid.dlnk = (grid.lnk_max - grid.lnk_min) / ((double) nlnk - 1.);

    if (NULL != table) {
      free(table);
    }
    table = (double***) malloc3d(redshift.shear_nbin, nlnk, nell);

    if (NULL != lnkx) {
      free(lnkx);
    }
    lnkx = (double*) malloc1d(nlnk);
    for (int i_lnk=0; i_lnk<nlnk; i_lnk++) {
      lnkx[i_lnk] = grid.lnk_min + i_lnk*grid.dlnk;
    }
    if (NULL != lxv) {
      free(lxv);
    }
    lxv = (double*) malloc1d(nell);
    for (int i=0; i<nell; i++) {
      lxv[i] = exp(grid.lnl_min + i*grid.dlnl);
    }

    // Coarse-grid workspace: allocations live here, in the Ntable
    // rebuild block; the per-cosmology refill only fills.
    //
    // Each axis coarsens independently: Ntable.N_ell[NODES_COARSE] on the
    // ell axis (smooth) and Ntable.dCX_dlnk_nlnk[NODES_COARSE] on the ln k
    // axis (where the BAO wiggles live; structs.c records the measured RF
    // error of its default). An axis whose knob is 0 (off) or out of
    // range - fewer than the 4 nodes a natural cubic spline needs, or
    // not below the exact count - keeps its exact count.
    if (NULL != lnkc) {
      free(lnkc);
      lnkc = NULL;
    }
    if (NULL != lxc) {
      free(lxc);
      lxc = NULL;
    }
    if (NULL != tabc) {
      free(tabc);
      tabc = NULL;
    }
    const int nk_int = Ntable.dCX_dlnk_nlnk[NODES_COARSE];
    const int nl_int = Ntable.N_ell[NODES_COARSE];
    nkc = (nk_int > 3 && nk_int < nlnk) ? nk_int : nlnk;
    nlc = (nl_int > 3 && nl_int < nell) ? nl_int : nell;
    dkc = (grid.lnk_max - grid.lnk_min) / ((double) nkc - 1.0);
    dlc = (grid.lnl_max - grid.lnl_min) / ((double) nlc - 1.0);
    if (nkc < nlnk || nlc < nell) {
      lnkc = (double*) malloc1d(nkc);
      for (int i_lnk=0; i_lnk<nkc; i_lnk++) {
        lnkc[i_lnk] = grid.lnk_min + i_lnk*dkc;
      }
      lxc = (double*) malloc1d(nlc);
      for (int i=0; i<nlc; i++) {
        lxc[i] = exp(grid.lnl_min + i*dlc);
      }
      tabc = (double***) malloc3d(redshift.shear_nbin, nkc, nlc);
    }
  }
  if (fdiff2(cache[0], cosmology.random) ||
      fdiff2(cache[1], nuisance.random_photoz_shear) ||
      fdiff2(cache[2], nuisance.random_ia) ||
      fdiff2(cache[3], redshift.random_shear) ||
      fdiff2(cache[4], Ntable.random) ||
      cache[5] != (uint64_t) redshift.shear_nbin)
  {
    if (nkc < nlnk || nlc < nell) {
      // Internal coarse grid, in 2D: exact single-node Limber on the
      // (nkc x nlc) coarse nodes, then the tensor-product natural
      // bicubic of spline2d_upsample_uniform (basics.c) fills the
      // unchanged dense table (full strategy note: the refill of
      // dC_ss_dlnk_tomo_limber, cosmo2D_scuts.c; the ell axis is smooth,
      // the ln k axis carries the BAO wiggles; structs.c records the
      // default's measured RF error).
      dC_ks_dlnk_tomo_limber_work(lnkc, nkc, lxc, nlc,
                                redshift.shear_nbin, 1, tabc);

      // one tensor-product bicubic upsample per stored plane (each
      // call reads and writes only its own plane, so the planes
      // thread freely); an axis left exact passes through
      // (near-)unchanged
      #pragma omp parallel for schedule(static)
      for (int nz=0; nz<redshift.shear_nbin; nz++) {
        spline2d_upsample_uniform(tabc[nz], nkc, nlc, dkc, dlc,
                                  table[nz], nlnk, nell);
      }
    }
    else {
      // exact fill: one single-node Limber evaluation per dense
      // (ln k, ln l) node, no upsampling
      dC_ks_dlnk_tomo_limber_work(lnkx, nlnk, lxv, nell,
                                redshift.shear_nbin, 1, table);
    }
    cache[0] = cosmology.random;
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
  if (!(l > 0.0) || !(k > 0.0)) {
    return 0.0;
  }
  const double lnl = log(l);
  const double lnk = log(k);
  if (lnk < grid.lnk_min || lnk > grid.lnk_max ||
      lnl < grid.lnl_min || lnl > grid.lnl_max) {
    return 0.0;
  }
  return interpol2d(table[ni],
                    nlnk, grid.lnk_min, grid.lnk_max, grid.dlnk, lnk,
                    nell, grid.lnl_min, grid.lnl_max, grid.dlnl, lnl);
}


// ---------------------------------------------------------------------------
// RF of C_ks over kmax, exact from the tabulated response.
//
// RF(kmax) is the fraction of the total absolute log response below kmax,
//
//   RF(kmax) = int_(-inf)^(ln kmax) |dlnX/dlnk| dlnk
//            / int_(-inf)^(+inf)    |dlnX/dlnk| dlnk,
//
// and the response it integrates is the dlnC_ks_dlnk table read at
// fixed l: a table on the uniform Ntable.dCX_dlnk grid in ln k,
// read by bilinear interpolation in (ln k, ln l) - at fixed l that
// read is linear between the ln k nodes - and exactly zero outside
// the grid. The integrand is therefore piecewise linear, and both
// integrals are closed form (see scuts_abs_lin_full/_part,
// cosmo2D_scuts.c): no quadrature rule, no error.
//
// Per (source bin, multipole) row:
//
//   sample the response at the grid's own ln k nodes
//     -> cumulative sum of the per-interval |v| integrals
//        (trapezoids, sign-crossing triangles)
//     -> denominator = the full cumulative
//     -> every requested kmax = prefix + the cut last piece,
//        found by one division and a cast (uniform grid, no search)
//
// Vanishing-denominator guard, as in RF_C_ss_tomo_limber_work
// (cosmo2D_scuts.c): a full cumulative of magnitude at or below
// SCUTS_MIN_RESPONSE_NORM (cosmo2D_scuts.h) writes 0, never 0/0 = NaN.
//
// Cache invalidation:
// none (stateless); each call first builds (or reuses) the cached
// dlnC_ks table with one single-threaded read, and the parallel
// rows then sample it read-only.
//
// Parameters:
//   lnkmaxx - ln kmax values (length nkmax), k in (Mpc/h)^-1
//   nkmax   - number of ln kmax values
//   lx      - multipole values (length nl)
//   nl      - number of multipole values
//   NSIZE   - number of source tomographic bins (= shear_nbin)
//   table   - out: response fraction RF(kmax) of C_l^ks, in [0, 1]
//             [NSIZE][nkmax][nl]
//
// Returns:
//   void (table filled for every kmax and multipole)
// ---------------------------------------------------------------------------
void RF_C_ks_tomo_limber_work(
    const double* lnkmaxx, // ln kmax values (length nkmax), k in (Mpc/h)^-1
    const int nkmax,       // number of ln kmax values
    const double* lx,      // multipole values (length nl)
    const int nl,          // number of multipole values
    const int NSIZE,       // number of source tomographic bins (= shear_nbin)
    double*** table        // out: RF(kmax) of C_l^ks [NSIZE][nkmax][nl]
  )
{
  if (nkmax <= 0 || nl <= 0) {
    log_fatal("nkmax = %d and nl = %d must be positive", nkmax, nl);
    exit(1);
  }
  for (int m=0; m<nkmax; m++) {
    if (!isfinite(lnkmaxx[m])) {
      log_fatal("nonfinite log k cut in the CMB shear response");
      exit(1);
    }
  }
  const int nlnk = Ntable.dCX_dlnk_nlnk[NODES_DENSE];
  if (nlnk < 2) {
    log_fatal("scale-cut response needs at least two log-k nodes");
    exit(1);
  }
  scuts_lnk_grid grid;
  if (NSIZE <= 0 || NSIZE != redshift.shear_nbin) {
    log_fatal("invalid source count for the CMB shear response");
    exit(1);
  }
  double* kv = scuts_response_nodes(nlnk, &grid);
  const double lnk0 = grid.lnk_min;
  const double lnk1 = grid.lnk_max;
  const double dx = grid.dlnk;
  // build the cached dlnC_ks table single-threaded before the
  // parallel region below reads it
  (void) dlnC_ks_dlnk_tomo_limber(1.0, lx[0], 0);
  // Allocate both rows of every worker before entering OpenMP. The
  // core allocator checks padded extent products and aligns each row.
  int workers = 1;
#ifdef _OPENMP
  workers = omp_get_max_threads();
#endif
  if (workers < 1 || workers > INT_MAX/2) {
    log_fatal("scale-cut response worker count exceeds int range");
    exit(1);
  }
  double** scratch = (double**) malloc2d(2*workers, nlnk);
  #pragma omp parallel
  {
    int worker = 0;
#ifdef _OPENMP
    worker = omp_get_thread_num();
#endif
    double* prof = scratch[2*worker]; // one row's response
    double* cum  = scratch[2*worker+1]; // running integral
    #pragma omp for collapse(2) schedule(static)
    for (int nz = 0; nz < NSIZE; nz++) {
      for (int i = 0; i < nl; i++) {
        const double l = lx[i];
        for (int i_lnk = 0; i_lnk < nlnk; i_lnk++) {
          prof[i_lnk] = dlnC_ks_dlnk_tomo_limber(kv[i_lnk], l, nz);
        }
        cum[0] = 0.0;
        for (int i_lnk = 1; i_lnk < nlnk; i_lnk++) {
          cum[i_lnk] = cum[i_lnk-1]
              + scuts_abs_lin_full(prof[i_lnk-1], prof[i_lnk], dx);
        }
        const double total_abs_int = cum[nlnk-1];
        for (int m = 0; m < nkmax; m++) {
          const double lnk_max = lnkmaxx[m];
          double num;
          if (lnk_max <= lnk0) {
            num = 0.0;
          }
          else if (lnk_max >= lnk1) {
            num = total_abs_int;
          }
          else {
            const double r = (lnk_max - lnk0)/dx;
            int j = (int) r; // interval's left node (uniform grid)
            if (j > nlnk - 2) { // 1-ulp division overshoot near lnk1
              j = nlnk - 2;
            }
            num = cum[j] +
                  scuts_abs_lin_part(prof[j], prof[j+1], dx, (r - j)*dx);
          }
          table[nz][m][i] = (fabs(total_abs_int) > SCUTS_MIN_RESPONSE_NORM) ?
            num/total_abs_int : 0.0;
        }
      }
    }
  } // end of the parallel region
  free(scratch);
  free(kv);
}


// ---------------------------------------------------------------------------
// dlnw_ks/dlnk at one wavenumber, for every source bin and angular bin
// (2011.06469 eq 17):
//
//   dw_ks/dlnk(theta) = sum_l Pl(theta, l) * cmbf(l) * dC_ks(k, l)
//   dlnw_ks/dlnk      = (dw_ks/dlnk) / w_ks(theta)
//
// Pipeline (the same design as dlnxi_dlnk_pm_tomo_nointerp,
// cosmo2D_scuts.c, with the w_ks projection in place of xi_pm's):
//
//   1. read dC_ks/dlnk at this k on the cached dC table's own multipole
//      log-grid (an exact-node read in ln l), so only the ln k direction
//      is interpolated;
//
//   2. gather those rows onto every integer multipole with the vectorized
//      linear interpolation of limber_fill_interp (cosmo2D.c);
//
//   3. Legendre-sum against the bin-averaged Pl kernel (the same spin-0
//      x spin-2, gamma_t-type kernel as w_ks_tomo) with each multipole
//      weighted by the CMB filter cmbf(l) = beam_cmb(l) (times the
//      HEALPix pixel window when one is loaded), exactly as w_ks_tomo
//      filters its C_l before summing;
//
//   4. normalize by w_ks(theta).
//
// Steps 1 and 2 combined equal one bilinear (ln k, ln l) read of the
// 2D table at each integer multipole (same knots, same weights), so
// splitting the read loses no accuracy and no per-multipole cache is
// needed.
//
// Static state, rebuilt when Ntable or the tomography change:
//   Pl[Ntheta][LMAX] - bin-averaged Legendre kernel (as in w_ks_tomo)
//   ln_ell[LMAX]     - log(l) at every integer multipole
//   dCgrid[NSIZE][N_ell], cx[NSIZE][LMAX] - work arrays the pipeline
//                      overwrites on every call
//   cmbf[LMAX]       - CMB filter, refilled when cmb or Ntable change
//
// Cache invalidation:
// - a new source-bin count or Ntable.random rebuilds Pl, ln_ell and the
//   work arrays (dCgrid and cx have one row per source bin)
// - the filter cmbf has one entry per multipole, independent of the
//   source bins, so a bin-count change keeps it; it is allocated and
//   filled on first use or when Ntable.random changes, and refilled
//   when cmb.random changes
// - cosmology enters through the cached dC and w_ks tables read on
//   each call
//
// Parameters:
//   k - wavenumber in (Mpc/h)^-1
//
// Returns:
//   newly allocated [NSIZE*Ntheta] array of dlnw_ks/dlnk values (caller
//   frees), flattened as nz*Ntheta + i over (source bin nz, angular
//   bin i) with NSIZE = redshift.shear_nbin; all zeros when k is
//   outside the open interval (Ntable.dCX_dlnk_k[RANGE_MIN],
//   Ntable.dCX_dlnk_k[RANGE_MAX])
// ---------------------------------------------------------------------------
double* dlnw_ks_dlnk_tomo_nointerp(
    const double k    // wavenumber in (Mpc/h)^-1
  ) // returns [NSIZE*Ntheta] (caller frees), NSIZE = shear_nbin
{
  static double** Pl = NULL;
  static double* cmbf = NULL;   // CMB filter
  static double* ln_ell = NULL;
  static double** dCgrid = NULL; // dC at one k on the table's ell grid
  static double** cx = NULL;     // dC at one k at every integer multipole
  static int NSIZE_alloc = 0;
  static uint64_t cache[MAX_SIZE_ARRAYS];
  // the kernel formulas below divide by l (and the l < lmin rows are
  // zeroed): the monopole is excluded, so the sums start at lmin = 1
  const int lmin = 1;
  if (0 == Ntable.Ntheta) {
    log_fatal("Ntable.Ntheta not initialized");
    exit(1);
  }
  const int NSIZE = redshift.shear_nbin;
  if (NSIZE <= 0) {
    log_fatal("dlnw_ks requested but redshift.shear_nbin = %d", NSIZE);
    exit(1);
  }
  if (NULL == Pl ||
      NSIZE != NSIZE_alloc ||
      fdiff2(cache[4], Ntable.random))
  {
    if (NULL != Pl) {
      free(Pl);
    }
    Pl = (double**) malloc2d(Ntable.Ntheta, Ntable.LMAX);

    double*** P = (double***) malloc3d(2, Ntable.Ntheta, Ntable.LMAX + 1);
    double** Pmin = P[0];
    double** Pmax = P[1];

    double xmin[Ntable.Ntheta];
    double xmax[Ntable.Ntheta];
    for (int i=0; i<Ntable.Ntheta; i++)
    { // Cocoa: do not thread (static variables inside set_bin_average
      // are initialized on first call)
      bin_avg avg = set_bin_average(i, 0);
      xmin[i] = avg.xmin;
      xmax[i] = avg.xmax;
    }
    #pragma omp parallel for collapse(2) schedule(static)
    for (int i=0; i<Ntable.Ntheta; i++) {
      for (int l=0; l<(Ntable.LMAX+1); l++) {
        bin_avg avg  = set_bin_average(i, l);
        Pmin[i][l] = avg.Pmin;
        Pmax[i][l] = avg.Pmax;
      }
    }
    for (int i=0; i<Ntable.Ntheta; i++) {
      for (int l=0; l<lmin; l++) {
        Pl[i][l] = 0.0;
      }
    }
    // the same bin-averaged spin-0 x spin-2 kernel as w_ks_tomo (see the
    // w_gammat_tomo kernel documentation, cosmo2D.c, for the derivation)
    #pragma omp parallel for collapse(2) schedule(static)
    for (int i=0; i<Ntable.Ntheta; i++) {
      for (int l=lmin; l<Ntable.LMAX; l++) {
        Pl[i][l] = (2.*l+1)/(4.*M_PI*l*(l+1)*(xmin[i]-xmax[i]))
          *((l+2./(2*l+1.))*(Pmin[i][l-1]-Pmax[i][l-1])
          +(2-l)*(xmin[i]*Pmin[i][l]-xmax[i]*Pmax[i][l])
          -2./(2*l+1.)*(Pmin[i][l+1]-Pmax[i][l+1]));
      }
    }
    free(P);

    if (NULL != ln_ell) {
      free(ln_ell);
    }
    ln_ell = (double*) malloc1d(Ntable.LMAX);
    ln_ell[0] = 0.0; // unused (the sums start at lmin = 1)
    for (int l=1; l<Ntable.LMAX; l++) {
      ln_ell[l] = log((double) l);
    }
    // per-call work arrays whose sizes only change with Ntable or the
    // tomography: allocated once here, overwritten on every call
    if (NULL != dCgrid) {
      free(dCgrid);
    }
    dCgrid = (double**) malloc2d(NSIZE, Ntable.N_ell[NODES_DENSE]);
    zero2d(dCgrid, NSIZE, Ntable.N_ell[NODES_DENSE]);
    if (NULL != cx) {
      free(cx);
    }
    cx = (double**) malloc2d(NSIZE, Ntable.LMAX);
    zero2d(cx, NSIZE, Ntable.LMAX);
    NSIZE_alloc = NSIZE;
    cache[4] = Ntable.random;
  }
  // The filter size follows LMAX, not the number of source bins.
  const int rebuilt_cmbf = NULL == cmbf ||
    fdiff2(cache[6], Ntable.random);
  if (rebuilt_cmbf) {
    if (NULL != cmbf) {
      free(cmbf);
    }
    cmbf = (double*) malloc1d(Ntable.LMAX);
  }
  if (rebuilt_cmbf || fdiff2(cache[5], cmb.random)) {
    #pragma omp parallel for schedule(static)
    for (int l=0; l<Ntable.LMAX; l++) {
      double filter_val = beam_cmb(l);
      if (cmb.healpixwin_ncls > 0) {
        filter_val *= w_pixel(l);
      }
      cmbf[l] = filter_val;
    }
    cache[5] = cmb.random;
    cache[6] = Ntable.random;
  }
  double* ans = (double*) calloc1d(NSIZE*Ntable.Ntheta);
  if (!(k > 0.0)) {
    return ans;
  }
  const double lnk = log(k);
  if (lnk > log(Ntable.dCX_dlnk_k[RANGE_MIN]) &&
      lnk < log(Ntable.dCX_dlnk_k[RANGE_MAX])) {
    // build (or reuse) the cached dC table single-threaded before the
    // parallel loops below read it
    (void) dC_ks_dlnk_tomo_limber(k, (double) limits.LMIN_tab, 0);
    // dC_ks/dlnk at this k on the dC table's own multipole log-grid.
    // These values reproduce the dC table's ln l grid (grid.lnl_min, grid.dlnl)
    // exactly: the exact-node read here, and limber_fill_interp's
    // inverse map below, rely on the two grids being the same
    const int nell = Ntable.N_ell[NODES_DENSE];
    const double lnl_min = 0.0; // ln(l = 1): the grid start
    const double dlnl = (log(Ntable.LMAX + 1.) - lnl_min)/
      ((double) nell - 1.);
    // the same fixed-weight two-row blend as the ss fill
    // (dlnxi_dlnk_pm_tomo_nointerp, cosmo2D_scuts.c), on the dCks_
    // struct (one weight k_frac for every (bin, ell) entry)
    const double k_pos = (log(k) - dCks_.grid.lnk_min)/dCks_.grid.dlnk;
    int k_idx = (int) k_pos;
    if (k_idx > dCks_.nlnk - 2) { // 1-ulp division overshoot near kmax
      k_idx = dCks_.nlnk - 2;
    }
    const double k_frac = k_pos - k_idx;
    // SIMDe-vectorized fixed-weight blend (limber_krow_blend,
    // cosmo2D_scuts.c), one plane per source bin
    #pragma omp parallel for schedule(static)
    for (int nz=0; nz<NSIZE; nz++) {
      const double* r0[1] = {dCks_.tab[nz][k_idx]};
      const double* r1[1] = {dCks_.tab[nz][k_idx+1]};
      double* out1[1] = {dCgrid[nz]};
      limber_krow_blend(1, r0, r1, out1, k_frac, nell);
    }
    // gather onto every integer multipole (vectorized linear interpolation)
    #pragma omp parallel for schedule(static)
    for (int nz=0; nz<NSIZE; nz++) {
      const double* tab1[1] = {dCgrid[nz]};
      double* out1[1] = {cx[nz]};
      limber_fill_interp(1, tab1, out1, lmin, Ntable.LMAX, ln_ell,
                         lnl_min, 1.0/dlnl, nell);
    }
    legendre_sums_filtered(NSIZE, Ntable.Ntheta, lmin, Ntable.LMAX,
                           Pl, cmbf, cx, ans);
    // warm w_ks_tomo's cached table single-threaded (one call builds
    // every bin; the third argument is the limber flag, 1 = Limber);
    // the parallel loop below then only reads it
    (void) w_ks_tomo(0, 0, 1);
    #pragma omp parallel for collapse(2) schedule(static)
    for (int nz=0; nz<NSIZE; nz++) {
      for (int i=0; i<Ntable.Ntheta; i++) {
        const int flat_idx = nz * Ntable.Ntheta + i;
        // double guard, as in the dlnC fill (cosmo2D.c): a derivative
        // at or below SCUTS_MIN_SIGNAL_ABS is set to 0 without reading
        // w_ks, and such a small w_ks denominator maps to 0, so the
        // ratio never blows up where the signal vanishes (w_ks_tomo's
        // last argument is the limber flag, 1 = Limber)
        const double dwksdlnk = ans[flat_idx];
        if (fabs(dwksdlnk) > SCUTS_MIN_SIGNAL_ABS) {
          const double wks = w_ks_tomo(i, nz, 1);
          ans[flat_idx] = (fabs(wks) > SCUTS_MIN_SIGNAL_ABS) ?
                          dwksdlnk/wks : 0.0;
        }
        else {
          ans[flat_idx] = 0.0;
        }
      }
    }
  }
  return ans;
}


// ---------------------------------------------------------------------------
// Cached dlnw_ks/dlnk: interpolates in ln k a table of
// dlnw_ks_dlnk_tomo_nointerp results (see that header for the quantity
// and the pipeline). This is what the RF_w_ks integrals read.
//
// The tabulated quantity (2011.06469 eq 17) is
//
//   dw_ks/dlnk(theta) = sum_l Pl(theta, l) * cmbf(l) * dC_ks(k, l)
//   dlnw_ks/dlnk      = (dw_ks/dlnk) / w_ks(theta),
//
// with each dC read from the cached dC_ks_dlnk_tomo_limber table (one
// Limber node per (k, l), amplitude pf1*pf2/fK), Pl the bin-averaged
// spin-0 x spin-2 Legendre kernel of w_ks_tomo, and cmbf the CMB
// beam/pixel-window filter w_ks_tomo applies.
//
// Table design: [shear_nbin*Ntheta][nlnk], one row per (source bin x
// angular bin), with nlnk = Ntable.dCX_dlnk_nlnk[NODES_DENSE]
// log-spaced k in [Ntable.dCX_dlnk_k[RANGE_MIN],
// Ntable.dCX_dlnk_k[RANGE_MAX]]; lookups interpolate linearly in ln k
// and a k outside the grid returns 0.
//
// Each nointerp call returns every bin at one k; the fill calls it once
// per coarse ln k node and upsamples with a natural cubic spline when
// the coarse grid is active (as in dlnxi_dlnk_pm_tomo, cosmo2D_scuts.c),
// once per dense node otherwise. The two end nodes lie on the edges of
// the nointerp's open k interval, where it returns zeros.
//
// Cache invalidation:
// - recomputes when any of these change: cosmology.random,
//   nuisance.random_photoz_shear, nuisance.random_ia,
//   redshift.random_shear, Ntable.random, cmb.random
// - cmb.random is a key here, unlike the Fourier-space dC tables,
//   because the CMB beam enters the w_ks projection
// - allocation and grid limits rebuild on Ntable.random, or on a change
//   of redshift.shear_nbin, which also forces a refill
//
// Parameters:
//   k  - wavenumber in (Mpc/h)^-1
//   nt - angular bin index (0..Ntheta-1)
//   ni - source redshift bin
//
// Returns:
//   dlnw_ks/dlnk at k for (theta_nt, ni); 0 outside the grid
// ---------------------------------------------------------------------------
double dlnw_ks_dlnk_tomo(
    const double k,   // wavenumber in (Mpc/h)^-1
    const int nt,     // angular bin index (0..Ntheta-1)
    const int ni      // source redshift bin
  )
{
  static uint64_t cache[MAX_SIZE_ARRAYS];
  static double** table = NULL;
  // grid = ln k grid: (lnk_min, lnk_max, dlnk)
  static scuts_lnk_grid grid;
  static int nlnk;
  static int nkc = 0;     // used coarse ln k count (= nlnk when exact)
  static double dkc = 0.; // coarse grid spacing in ln k
  static int* qidx = NULL;      // fine node -> coarse interval (uniform
  static double* qdel = NULL;   //   grids: precomputed, no search)
  static double** tabc = NULL;  // coarse dlnw values
  static double** cspl = NULL;  // natural-cubic-spline c coefficients
  const int NSIZE = redshift.shear_nbin;
  if (0 == Ntable.Ntheta) {
    log_fatal("Ntable.Ntheta not initialized");
    exit(1);
  }
  // one row per source bin: cache[6] holds the bin count of the tables
  if (NULL == table ||
      fdiff2(cache[4], Ntable.random) ||
      cache[6] != (uint64_t) NSIZE) {
    nlnk = Ntable.dCX_dlnk_nlnk[NODES_DENSE];
    grid.lnk_min = log(Ntable.dCX_dlnk_k[RANGE_MIN]);
    grid.lnk_max = log(Ntable.dCX_dlnk_k[RANGE_MAX]);
    grid.dlnk = (grid.lnk_max - grid.lnk_min) / ((double) nlnk - 1.);
    if (NULL != table) {
      free(table);
    }
    table = (double**) malloc2d(NSIZE*Ntable.Ntheta, nlnk);

    // Coarse-grid workspace: allocations live here, in the Ntable
    // rebuild block; the per-cosmology refill only fills.
    //
    // Unlike the dC tables (whose nodes are cheap), every ln k node of
    // this cache costs one full dlnw nointerp build - the expensive-node
    // case the coarse-exact + cubic-upsample pattern exists for. The same
    // scale-cut k knob gates both grids
    // (Ntable.dCX_dlnk_nlnk[NODES_COARSE]; 0 or out of range = exact;
    // > 3 because a natural cubic spline needs 4 nodes).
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
    const int nk_int = Ntable.dCX_dlnk_nlnk[NODES_COARSE];
    nkc = (nk_int > 3 && nk_int < nlnk) ? nk_int : nlnk;
    dkc = (grid.lnk_max - grid.lnk_min) / ((double) nkc - 1.0);
    if (nkc < nlnk) {
      qidx = (int*) malloc1d_int(nlnk);
      qdel = (double*) malloc1d(nlnk);
      for (int i_lnk=0; i_lnk<nlnk; i_lnk++) {
        // Fine node i_lnk maps to its coarse interval and offset. Both grids
        // are uniform in ln k with shared endpoints, so the map is
        // arithmetic and a cast, clamped onto the last interval
        // against a 1-ulp division overshoot near the top endpoint
        const double r = (double) i_lnk * grid.dlnk / dkc;
        int j = (int) r;
        if (j > nkc - 2) {
          j = nkc - 2;
        }
        qidx[i_lnk] = j;
        qdel[i_lnk] = (r - j) * dkc;
      }
      tabc = (double**) malloc2d(NSIZE*Ntable.Ntheta, nkc);
      cspl = (double**) malloc2d(NSIZE*Ntable.Ntheta, nkc);
    }
  }
  if (fdiff2(cache[0], cosmology.random) ||
      fdiff2(cache[1], nuisance.random_photoz_shear) ||
      fdiff2(cache[2], nuisance.random_ia) ||
      fdiff2(cache[3], redshift.random_shear) ||
      fdiff2(cache[4], Ntable.random) ||
      fdiff2(cache[5], cmb.random) ||
      cache[6] != (uint64_t) NSIZE)
  {
    if (nkc < nlnk) {
      // coarse exact nointerp builds + house cubic upsample in ln k,
      // as in dlnxi_dlnk_pm_tomo (cosmo2D_scuts.c; serial f loop for the
      // same nesting reason: each nointerp call parallelizes internally)
      for (int i_lnk=0; i_lnk<nkc; i_lnk++) {
        double* tmp = dlnw_ks_dlnk_tomo_nointerp(exp(grid.lnk_min + i_lnk*dkc));
        for (int nz=0; nz<NSIZE; nz++) {
          for (int i=0; i<Ntable.Ntheta; i++) {
            const int flat_idx = nz * Ntable.Ntheta + i;
            tabc[flat_idx][i_lnk] = tmp[flat_idx];
          }
        }
        free(tmp);
      }
      const int nrows = NSIZE*Ntable.Ntheta;
      #pragma omp parallel for schedule(static)
      for (int flat_idx=0; flat_idx<nrows; flat_idx++) {
        spline_coeffs_uniform(tabc[flat_idx], nkc, dkc, cspl[flat_idx]);
      }
      // same Horner spline evaluation as dlnxi_dlnk_pm_tomo
      // (cosmo2D_scuts.c; b hits the right node, d makes S'' linear;
      // qidx/qdel are the precomputed interval and offset of each fine
      // node)
      #pragma omp parallel for collapse(2) schedule(static)
      for (int flat_idx=0; flat_idx<nrows; flat_idx++) {
        for (int i_lnk=0; i_lnk<nlnk; i_lnk++) {
          const double* restrict y = tabc[flat_idx];
          const double* restrict cc = cspl[flat_idx];
          const int j = qidx[i_lnk];
          const double b = (y[j+1] - y[j])/dkc
                           - dkc*(cc[j+1] + 2.0*cc[j])/3.0;
          const double d = (cc[j+1] - cc[j])/(3.0*dkc);
          table[flat_idx][i_lnk] = y[j] + qdel[i_lnk]*(b
              + qdel[i_lnk]*(cc[j] + qdel[i_lnk]*d));
        }
      }
    }
    else {
      // exact build: one nointerp call per dense ln k node, as in
      // dlnxi_dlnk_pm_tomo (cosmo2D_scuts.c)
      for (int i_lnk=0; i_lnk<nlnk; i_lnk++) {
        double* tmp =
            dlnw_ks_dlnk_tomo_nointerp(exp(grid.lnk_min + i_lnk*grid.dlnk));
        for (int nz=0; nz<NSIZE; nz++) {
          for (int i=0; i<Ntable.Ntheta; i++) {
            const int flat_idx = nz * Ntable.Ntheta + i;
            table[flat_idx][i_lnk] = tmp[flat_idx];
          }
        }
        free(tmp);
      }
    }
    cache[0] = cosmology.random;
    cache[1] = nuisance.random_photoz_shear;
    cache[2] = nuisance.random_ia;
    cache[3] = redshift.random_shear;
    cache[4] = Ntable.random;
    cache[5] = cmb.random;
    cache[6] = (uint64_t) NSIZE;
  }
  if (nt < 0 || nt > Ntable.Ntheta - 1) {
    log_fatal("error in selecting bin number nt = %d", nt);
    exit(1);
  }
  if (ni < 0 || ni > redshift.shear_nbin - 1) {
    log_fatal("error in selecting bin number ni = %d", ni);
    exit(1);
  }
  const int flat_idx = ni*Ntable.Ntheta + nt;
  if (flat_idx < 0 || flat_idx > NSIZE*Ntable.Ntheta - 1) {
    log_fatal("internal logic error in selecting bin number");
    exit(1);
  }
  if (!(k > 0.0)) {
    return 0.0;
  }
  const double lnk = log(k);
  if (lnk < grid.lnk_min || lnk > grid.lnk_max) {
    return 0.0;
  }
  return interpol1d(table[flat_idx], nlnk, grid.lnk_min, grid.lnk_max,
                    grid.dlnk, lnk);
}


// ---------------------------------------------------------------------------
// RF of w_ks over kmax, exact from the tabulated response.
//
// RF(kmax) is the fraction of the total absolute log response below kmax,
//
//   RF(kmax) = int_(-inf)^(ln kmax) |dlnX/dlnk| dlnk
//            / int_(-inf)^(+inf)    |dlnX/dlnk| dlnk,
//
// and the response it integrates is the dlnw_ks_dlnk_tomo cache:
// a table on the uniform Ntable.dCX_dlnk grid in ln k, read by
// linear interpolation and exactly zero outside the grid. The
// integrand is therefore piecewise linear, and both integrals are
// closed form (see scuts_abs_lin_full/_part, cosmo2D_scuts.c): no
// quadrature rule, no error.
//
// Per (source bin, angular bin) row:
//
//   sample the response at the grid's own ln k nodes
//     -> cumulative sum of the per-interval |v| integrals
//        (trapezoids, sign-crossing triangles)
//     -> denominator = the full cumulative
//     -> every requested kmax = prefix + the cut last piece,
//        found by one division and a cast (uniform grid, no search)
//
// Vanishing-denominator guard, as in RF_C_ks_tomo_limber_work: a full
// cumulative of magnitude at or below SCUTS_MIN_RESPONSE_NORM
// (cosmo2D_scuts.h) writes 0, never 0/0 = NaN. w_ks has no
// identically-zero rows (there is no BB analog here), so the guard acts
// only where the tabulated response itself vanishes.
//
// Cache invalidation:
// none (stateless); each call first builds (or reuses) the cached
// dlnw_ks table with one single-threaded read, and the parallel
// rows then sample it read-only.
//
// Parameters:
//   lnkmaxx - ln kmax values (length nkmax), k in (Mpc/h)^-1
//   nkmax   - number of ln kmax values
//   NSIZE   - number of source tomographic bins (= shear_nbin)
//   table   - out: response fraction RF(kmax) of w_ks, in [0, 1]
//             [NSIZE][nkmax][Ntheta]
//
// Returns:
//   void (table filled for every kmax and angular bin)
// ---------------------------------------------------------------------------
void RF_w_ks_tomo_limber_work(
    const double* lnkmaxx, // ln kmax values (length nkmax), k in (Mpc/h)^-1
    const int nkmax,       // number of ln kmax values
    const int NSIZE,       // number of source tomographic bins (= shear_nbin)
    double*** table        // out: RF(kmax) of w_ks
                           // [NSIZE][nkmax][Ntheta]
  )
{
  if (nkmax <= 0) {
    log_fatal("nkmax = %d must be positive", nkmax);
    exit(1);
  }
  if (Ntable.Ntheta <= 0) {
    log_fatal("Ntable.Ntheta not initialized");
    exit(1);
  }
  for (int m=0; m<nkmax; m++) {
    if (!isfinite(lnkmaxx[m])) {
      log_fatal("nonfinite log k cut in the CMB shear response");
      exit(1);
    }
  }
  const int nlnk = Ntable.dCX_dlnk_nlnk[NODES_DENSE];
  if (nlnk < 2) {
    log_fatal("scale-cut response needs at least two log-k nodes");
    exit(1);
  }
  scuts_lnk_grid grid;
  if (NSIZE <= 0 || NSIZE != redshift.shear_nbin) {
    log_fatal("invalid source count for the CMB shear response");
    exit(1);
  }
  double* kv = scuts_response_nodes(nlnk, &grid);
  const double lnk0 = grid.lnk_min;
  const double lnk1 = grid.lnk_max;
  const double dx = grid.dlnk;
  // build the k-cached dlnw_ks table single-threaded before the
  // parallel region below reads it
  (void) dlnw_ks_dlnk_tomo(1.0, 0, 0);
  // Allocate both rows of every worker before entering OpenMP. The
  // core allocator checks padded extent products and aligns each row.
  int workers = 1;
#ifdef _OPENMP
  workers = omp_get_max_threads();
#endif
  if (workers < 1 || workers > INT_MAX/2) {
    log_fatal("scale-cut response worker count exceeds int range");
    exit(1);
  }
  double** scratch = (double**) malloc2d(2*workers, nlnk);
  #pragma omp parallel
  {
    int worker = 0;
#ifdef _OPENMP
    worker = omp_get_thread_num();
#endif
    double* prof = scratch[2*worker]; // one row's response
    double* cum  = scratch[2*worker+1]; // running integral
    #pragma omp for collapse(2) schedule(static)
    for (int nz = 0; nz < NSIZE; nz++) {
      for (int nt = 0; nt < Ntable.Ntheta; nt++) {
        for (int i_lnk = 0; i_lnk < nlnk; i_lnk++) {
          prof[i_lnk] = dlnw_ks_dlnk_tomo(kv[i_lnk], nt, nz);
        }
        cum[0] = 0.0;
        for (int i_lnk = 1; i_lnk < nlnk; i_lnk++) {
          cum[i_lnk] = cum[i_lnk-1]
              + scuts_abs_lin_full(prof[i_lnk-1], prof[i_lnk], dx);
        }
        const double total_abs_int = cum[nlnk-1];
        for (int m = 0; m < nkmax; m++) {
          const double lnk_max = lnkmaxx[m];
          double num;
          if (lnk_max <= lnk0) {
            num = 0.0;
          }
          else if (lnk_max >= lnk1) {
            num = total_abs_int;
          }
          else {
            const double r = (lnk_max - lnk0)/dx;
            int j = (int) r; // interval's left node (uniform grid)
            if (j > nlnk - 2) { // 1-ulp division overshoot near lnk1
              j = nlnk - 2;
            }
            num = cum[j] +
                  scuts_abs_lin_part(prof[j], prof[j+1], dx, (r - j)*dx);
          }
          table[nz][m][nt] = (fabs(total_abs_int) > SCUTS_MIN_RESPONSE_NORM) ?
            num/total_abs_int : 0.0;
        }
      }
    }
  } // end of the parallel region
  free(scratch);
  free(kv);
}
