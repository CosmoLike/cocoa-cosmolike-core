#include <assert.h>
#include <gsl/gsl_spline.h>
#include <gsl/gsl_math.h>
#include <gsl/gsl_sf.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <gsl/gsl_sum.h>
#include <gsl/gsl_integration.h>
#include <fftw3.h>

#include "bias.h"
#include "basics.h"
#include "cfastpt/cfastpt.h"
#include "cosmo3D.h"
#include "cosmo2D.h"
#include "cosmo2D_scuts.h"
#include "halo.h"
#include "IA.h"
#include "pt_cfastpt.h"
#include "radial_weights.h"
#include "redshift_spline.h"
#include "structs.h"
#include "log.c/src/log.h"

// ---------------------------------------------------------------------------
// Legendre sums with a multipole filter, for every spectrum nz and theta
// bin i:
//
//   w_vec[nz*ntheta + i] = sum_{l=lmin}^{lmax-1} (Pl[i][l]*filter[l])*Cl[nz][l]
//
// The filtered counterpart of legendre_sums (cosmo2D.c; the reasons for
// the grouping are given there): 4 spectra and 4 theta bins per pass over
// l. The product keeps the left-to-right order of the plain reference
// loop, sum += Pl[i][l]*filter[l]*Cl[nz][l], that is (Pl*filter)*Cl,
// and every (nz, i) keeps its own sum, so the results are bitwise those
// of that loop. Pl*filter is formed once per theta bin of the group
// instead of once per (nz, i). (w_ks_tomo multiplies Cl*filter first;
// the two orders agree to rounding.)
//
// Thread safety: call outside parallel regions.
//
// Parameters:
//   NSIZE  - number of spectra (rows of Cl)
//   ntheta - number of theta bins (rows of Pl)
//   lmin   - first multipole of the sums
//   lmax   - one past the last multipole of the sums
//   Pl     - [ntheta][lmax] bin-averaged Legendre kernel
//   filter - [lmax] multipole filter (the CMB beam/filter)
//   Cl     - [NSIZE][lmax] spectra at every integer l
//   w_vec  - output [NSIZE*ntheta], indexed nz*ntheta + i
// ---------------------------------------------------------------------------
static void legendre_sums_filtered(
    const int NSIZE,
    const int ntheta,
    const int lmin,
    const int lmax,
    double** Pl,
    const double* filter,
    double** Cl,
    double* w_vec
  )
{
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
      double sum00 = 0.0, sum01 = 0.0, sum02 = 0.0, sum03 = 0.0;
      double sum10 = 0.0, sum11 = 0.0, sum12 = 0.0, sum13 = 0.0;
      double sum20 = 0.0, sum21 = 0.0, sum22 = 0.0, sum23 = 0.0;
      double sum30 = 0.0, sum31 = 0.0, sum32 = 0.0, sum33 = 0.0;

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
}

// ---------------------------------------------------------------------------
// Physical scale cuts from the response function RF (2011.06469 eq 17).
//
// The cut quantity is the comoving wavenumber k, in h/Mpc. Each data
// point - one multipole l of C_ss or C_ks, or one angular bin theta of
// xi_pm or w_ks - receives power from a range of k through the Limber
// relation k = (l + 1/2)/chi, with chi the comoving distance. For an
// observable X, the weight of the modes below a candidate cut kmax is
// measured by
//
//   RF(kmax) = int_{-infty}^{ln kmax} dlnk |dlnX/dlnk|
//              / int_{-infty}^{+infty} dlnk |dlnX/dlnk|,
//
// the fraction of X's total logarithmic response contributed by
// k < kmax (RF grows monotonically from 0 to 1). Eq 17 writes the
// condition as int |dlnX/dlnk| dlnk = alpha, with alpha defined in the
// text as a fraction of the total; the denominator above makes that
// normalization explicit. The absolute value counts the k ranges where
// the integrand is negative (xi_+ has some) as response too.
//
// What the derivative notation means here: at fixed l or theta the
// observable is a k integral, X = int I_X(k) dlnk, each logarithmic
// k interval contributing a piece of the projected signal. dX/dlnk
// denotes that contribution density I_X - not the spectral slope
// dlnP/dlnk of the 3D power spectrum - and dlnX/dlnk abbreviates
// I_X/X where X is nonzero. The absolute value is applied to this
// density before integrating; the gg UV fraction further down this
// file instead splits already-integrated signed spectra, so the two
// criteria treat cancellations differently.
//
// A data point's scale cut is the kk solving RF(kk) = alpha for a chosen
// threshold alpha: the modes beyond kk carry the remaining fraction
// 1 - alpha of the response. 2011.06469 keeps a point when kk <= kmax,
// equivalently RF(kmax) >= alpha (alpha = 0.95 there), so at most the
// fraction 1 - alpha of its response comes from k > kmax.
//
// The responses are tabulated on [Ntable.dCX_dlnk_k[RANGE_MIN],
// Ntable.dCX_dlnk_k[RANGE_MAX]] and are zero outside it, so RF = 0 for
// kmax at or below that range and RF = 1 at or above it (for a row
// whose response is not identically zero; see the RF workers' guards).
//
// Pipeline:
//
//   CAMB P(k)
//     -> dC_X/dlnk tables, one Limber node per (k, l) entry: the
//        contribution density I_C defined above
//        (filled by the _work functions in cosmo2D.c; cached here)
//     -> dlnC_X/dlnk = (dC_X/dlnk)/C_X (Fourier space) and, through
//        the Legendre sums below, dlnxi_pm/dlnk and dlnw_ks/dlnk
//        (real space)
//     -> RF(kmax, l) and RF(kmax, theta) tables (the RF_*_work
//        functions)
//     -> root-find RF(kk) = alpha, one kk per data point.
//
// Observables: Fourier C_ss (EE and BB) and C_ks; real-space xi_pm and
// w_ks. For these, the file only tabulates RF: the root-find happens
// downstream of the cosmo2D_scuts_wrapper.cpp exports. A second,
// independent criterion fills the second half of the file: the
// UV-fraction scale cut of the gg spectra (arXiv:2603.13031), which
// computes its kept-bin counts here in C.
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// DERIVATIVE: dlnX/dlnk: FOURIER SPACE
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Shared state between the cached dC tables (which own the static
// storage) and the dln*_nointerp node fills (which read it).
//
// At one fixed k, evaluating a dC table on its own ell nodes is a
// single fixed-weight blend of the two k-rows that bracket k - the
// same weight for every (pair, ell) entry. The nointerp fills read
// the rows through these structs instead of paying the scalar
// lookup (cache-key checks, bin mapping, one bilinear read) once
// per entry. Builder and reader never call each other, so the
// file-scope struct carries the table pointer and the grid geometry
// between them - the ss_/gs_ pattern of cosmo2D.c.
//
//   tab        - the cached table ([2][pairs][nlnk][nell] for ss,
//                [nbin][nlnk][nell] for ks), owned by the builder
//   lim        - its grid: [0..2] = ln l (min, max, step),
//                [3..5] = ln k (min, max, step)
//   nlnk, nell - node counts along ln k and ln l
// ---------------------------------------------------------------------------
static struct { double**** tab; double lim[6]; int nlnk; int nell; }
    dCss_ = {0};
static struct { double*** tab; double lim[6]; int nlnk; int nell; }
    dCks_ = {0};

// basics.h supplies SIMDe in both optimized and debug builds. A v4d
// holds four doubles side by side, its lanes 0, 1, 2, 3 (one AVX2
// register on x86-64, two NEON registers on arm64); one SIMDe call
// applies the same operation to all four lanes.
typedef simde__m256d v4d; // 4 doubles, AVX2-width (as in cosmo2D.c)

// ---------------------------------------------------------------------------
// Blend two k-rows of a cached (ln k, ln l) table at one fixed weight.
//
// At a fixed k, reading a bilinear table on its own ell nodes
// reduces to out[i] = r0[i] + t (r1[i] - r0[i]) with the same t for
// every entry: linear interpolation in ln k between the two k-rows
// that bracket k. The nointerp fills below call this once per (plane,
// pair) row instead of one scalar table lookup per entry.
//
// Why explicit SIMDe instead of an omp simd pragma: under the strict
// IEEE flags of the default build (-frounding-math -ftrapping-math),
// clang leaves this loop scalar even with restrict pointers and an omp
// simd pragma (its loop-vectorize remark reports the loop as not
// vectorized). The SIMDe intrinsics compile to vector instructions in
// every build (AVX2 on x86, NEON on Apple Silicon), as in
// limber_fill_interp (cosmo2D.c).
//
// Why this is simpler than limber_fill_interp: there, every output
// multipole lands at a different grid position, so each vector lane
// needs its own index and the loads must be gathers. Here the
// weight t and the row offset are the same for every entry - the k
// bracket is fixed - so the body is two contiguous 4-wide loads, one
// subtraction and one multiply-add per lane, no gathers, plus a
// scalar tail for the last nell % 4 entries.
//
// Rounding: simde_mm256_fmadd_pd is one fused instruction (one
// rounding) on x86 built with FMA. Elsewhere, arm64 included, SIMDe
// computes it as simde_mm256_mul_pd followed by simde_mm256_add_pd:
// the product t*(r1 - r0) is rounded, then the sum. The compiler
// contracts the scalar tail's a[i] + t*(b[i] - a[i]) into one fused
// multiply-add where the CPU has one, so on arm64 the tail entries and
// the vector entries can differ in the last bit.
//
// Parameters:
//   ntab - number of planes blended together (1 or 2)
//   row0 - left k-row per plane [ntab][nell]
//   row1 - right k-row per plane [ntab][nell]
//   out  - output rows [ntab][nell]
//   t    - the fixed blend weight, in [0, 1) on the interior
//   nell - row length
//
// Returns:
//   void (out filled)
// ---------------------------------------------------------------------------
static void limber_krow_blend(
    const int ntab,               // number of planes (1 or 2)
    const double** restrict row0, // left k-row per plane [ntab][nell]
    const double** restrict row1, // right k-row per plane [ntab][nell]
    double** restrict out,        // output rows [ntab][nell]
    const double t,               // fixed blend weight
    const int nell                // row length
  )
{
  // the blend weight t in all four lanes (set1 copies one scalar into
  // every lane): every entry of every row uses the same k-bracket weight
  const v4d vt = simde_mm256_set1_pd(t); // the weight in all 4 lanes
  for (int q = 0; q < ntab; q++) {
    const double* restrict a = row0[q];
    const double* restrict b = row1[q];
    double* restrict o = out[q];

    // scalar:
    //   for (int i = 0; i < nell; i++) {
    //     o[i] = a[i] + t*(b[i] - a[i]);
    //   }
    //
    // a and b are dC_X/dlnk at the k nodes below and above k, o the
    // value at k, all along the table's ell nodes. Lane j of an
    // iteration handles ell node i + j; nothing is added across lanes.
    // The vector loop runs while four entries remain (i <= nell - 4);
    // the scalar tail below finishes the last nell % 4 nodes.
    int i = 0;
    for (; i <= nell - 4; i += 4) { // 4 entries per iteration
      // a[i..i+3]: the lower k-row at ell nodes i..i+3 (loadu reads
      // four consecutive doubles; no aligned address is required)
      const v4d v0 = simde_mm256_loadu_pd(a + i);

      // b[i..i+3]: the upper k-row at the same ell nodes
      const v4d v1 = simde_mm256_loadu_pd(b + i);

      // o[i..i+3] = a[i] + t*(b[i] - a[i]), the nested calls evaluated
      // inside out: sub_pd forms b[i] - a[i] on each lane; fmadd_pd
      // multiplies that by t and adds a[i] (one rounding with x86 FMA;
      // on arm64 the product is rounded, then the sum - see the
      // header); storeu_pd writes the four lanes to o[i..i+3]
      simde_mm256_storeu_pd(o + i,
        simde_mm256_fmadd_pd(vt, simde_mm256_sub_pd(v1, v0), v0));
    }
    for (; i < nell; i++) { // scalar tail
      o[i] = a[i] + t*(b[i] - a[i]);
    }
  }
}

// ---------------------------------------------------------------------------
// Cached dC_ss/dlnk (2011.06469 eq 17): interpolates a (ln k, ln l)
// table filled by dC_ss_dlnk_tomo_limber_work (cosmo2D.c).
//
// One table entry = one Limber node. At fixed l, the Limber relation
// k = (l + 1/2)/chi makes each k select a single line-of-sight point
// (k the comoving wavenumber in h/Mpc; the chi of this relation is the
// comoving distance in the matching unit Mpc/h, so the product k chi
// is dimensionless):
//
//   fixed l:  k -> chi = (l + 1/2)/k -> a(chi) -> one evaluation of
//   the C_ss integrand core at that node
//
// where the "core" is the radial-weights x P_delta combination of the
// C_ss quadrature, TATT IA terms included (reducing identically to
// NLA) - everything under the C_ss line-of-sight integral except the
// measure and the ell prefactor. Each entry is the core times the
// change-of-variables amplitude:
//
//   dC_ss/dlnk(k, l) = core * ell_prefactor/fK,
//
// with fK = chi(a) the node's comoving distance in units of c/H0 (the
// C_ss code's fK: it equals the comoving angular diameter distance
// only in a flat cosmology) and
// ell_prefactor = l*(l-1)*(l+1)*(l+2)/(l+1/2)^4 the curved-sky spin-2
// prefactor: one factor sqrt((l+2)!/(l-2)!)/(l+1/2)^2 per shear field,
// -> 1 for l >> 1 (see the prefactor blocks in cosmo2D.c).
//
// The entry is exactly 0 when the node falls outside the source
// support. See the _work header for the derivation (the dchida
// cancellation) and the normalize-mode contract; this lookup function fills
// its table in the raw mode (normalize = 0), so the entries are dC
// itself, not dC/C.
//
// Table design: [2][shear_Npowerspectra][nlnk][nell] (EE and BB), with
// nlnk = Ntable.dCX_dlnk_nlnk[NODES_DENSE] log-spaced k in
// [Ntable.dCX_dlnk_k[RANGE_MIN], Ntable.dCX_dlnk_k[RANGE_MAX]] and
// nell = Ntable.N_ell[NODES_DENSE] log-spaced multipoles covering
// 1 <= l <= Ntable.LMAX + 1; lookups interpolate bilinearly in
// (ln k, ln l) and a (k, l) outside the table returns 0.
//
// When the internal coarse grids are active (Ntable.N_ell[NODES_COARSE] on
// the ell axis, Ntable.dCX_dlnk_nlnk[NODES_COARSE] on ln k), the exact
// evaluations run on the coarse nodes and a tensor-product bicubic
// upsamples onto the unchanged dense table (see the strategy note in
// the refill block).
//
// Cache invalidation:
// recomputes when any of these change:
//   cosmology.random, nuisance.random_photoz_shear, nuisance.random_ia,
//   redshift.random_shear, Ntable.random
// (allocation and grid limits rebuild on Ntable.random, or on a change
// of tomo.shear_Npowerspectra, which also forces a refill).
//
// Parameters:
//   k  - wavenumber in (Mpc/h)^-1
//   l  - multipole (continuous)
//   ni - first source redshift bin
//   nj - second source redshift bin
//   EE - 1 = E-mode, 0 = B-mode
//
// Returns:
//   dC_ss/dlnk at (k, l) for the (ni, nj) pair; 0 outside the table
// ---------------------------------------------------------------------------
double dC_ss_dlnk_tomo_limber(
    const double k,   // wavenumber in (Mpc/h)^-1
    const double l,   // multipole
    const int ni,     // first source redshift bin
    const int nj,     // second source redshift bin
    const int EE      // 1 = E-mode, 0 = B-mode
  )
{
  static uint64_t cache[MAX_SIZE_ARRAYS];
  static double**** table;
  // lim = table grid: [0..2] = ln l (min, max, step), [3..5] = ln k
  static double lim[6];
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
  static double**** tabc = NULL; // coarse dC values
  
  // one row per shear pair: cache[5] holds the pair count of the tables
  if (NULL == table ||
      fdiff2(cache[4], Ntable.random) ||
      cache[5] != (uint64_t) tomo.shear_Npowerspectra) {
    nell = Ntable.N_ell[NODES_DENSE];
    lim[0] = 0.0; // ln(l = 1): the grid covers every multipole l >= 1
    lim[1] = log(Ntable.LMAX + 1.);
    lim[2] = (lim[1] - lim[0]) / ((double) nell - 1.);

    nlnk = Ntable.dCX_dlnk_nlnk[NODES_DENSE];
    lim[3] = log(Ntable.dCX_dlnk_k[RANGE_MIN]);
    lim[4] = log(Ntable.dCX_dlnk_k[RANGE_MAX]);
    lim[5] = (lim[4] - lim[3]) / ((double) nlnk - 1.);

    if (table != NULL) free(table);
    table = (double****) malloc4d(2, tomo.shear_Npowerspectra, nlnk, nell);

    dCss_.tab = table;
    for (int j=0; j<6; j++) {
      dCss_.lim[j] = lim[j];
    }
    dCss_.nlnk = nlnk;
    dCss_.nell = nell;
  
    if (lnkx != NULL) free(lnkx);
    lnkx = (double*) malloc1d(nlnk);
    for (int f=0; f<nlnk; f++) {
      lnkx[f] = lim[3] + f*lim[5];
    }
    if (lxv != NULL) free(lxv);
    lxv = (double*) malloc1d(nell);
    for (int i=0; i<nell; i++) {
      lxv[i] = exp(lim[0] + i*lim[2]);
    }

    // Coarse-grid workspace: allocations live here, in the Ntable
    // rebuild block; the per-cosmology refill only fills. Each axis
    // coarsens independently: Ntable.N_ell[NODES_COARSE] on the ell axis
    // (smooth) and Ntable.dCX_dlnk_nlnk[NODES_COARSE] on the ln k axis
    // (where the BAO wiggles live; structs.c records the measured RF
    // error of its default). An axis whose knob is 0 (off) or out of
    // range - fewer than the 4 nodes a natural cubic spline needs, or
    // not below the exact count - keeps its exact count.
    if (lnkc != NULL) { free(lnkc); lnkc = NULL; }
    if (lxc  != NULL) { free(lxc);  lxc  = NULL; }
    if (tabc != NULL) { free(tabc); tabc = NULL; }
    const int nk_int = Ntable.dCX_dlnk_nlnk[NODES_COARSE];
    const int nl_int = Ntable.N_ell[NODES_COARSE];
    nkc = (nk_int > 3 && nk_int < nlnk) ? nk_int : nlnk;
    nlc = (nl_int > 3 && nl_int < nell) ? nl_int : nell;
    dkc = (lim[4] - lim[3]) / ((double) nkc - 1.0);
    dlc = (lim[1] - lim[0]) / ((double) nlc - 1.0);
    if (nkc < nlnk || nlc < nell) {
      lnkc = (double*) malloc1d(nkc);
      for (int f=0; f<nkc; f++) {
        lnkc[f] = lim[3] + f*dkc;
      }
      lxc = (double*) malloc1d(nlc);
      for (int i=0; i<nlc; i++) {
        lxc[i] = exp(lim[0] + i*dlc);
      }
      tabc = (double****) malloc4d(2, tomo.shear_Npowerspectra, nkc, nlc);
    }
  }
  if (fdiff2(cache[0], cosmology.random) ||
      fdiff2(cache[1], nuisance.random_photoz_shear) ||
      fdiff2(cache[2], nuisance.random_ia) ||
      fdiff2(cache[3], redshift.random_shear) ||
      fdiff2(cache[4], Ntable.random) ||
      cache[5] != (uint64_t) tomo.shear_Npowerspectra)
  {
    if (nkc < nlnk || nlc < nell) {
      // ---------------------------------------------------------------
      // The internal coarse grid, in 2D: general strategy.
      //
      // Every entry of this (ln k, ln l) table costs one exact
      // single-node Limber evaluation, and the full table is
      // 2 x pairs x nlnk x nell of them - the expensive part. The
      // consumers then read the table through bilinear interpolation
      // (interpol2d), which needs dense nodes to be accurate.
      //
      // So, exactly as in the 1D C_XY tables (cosmo2D.c): run the
      // exact evaluations on a coarse grid and upsample with a cubic
      // spline - here the tensor-product natural bicubic of
      // spline2d_upsample_uniform (basics.c), two 1D passes of the
      // house spline - and hand every consumer the same dense table:
      //
      //   exact single-node Limber on (nkc x nlc) nodes
      //     -> spline pass along ln l, one per coarse k row
      //     -> spline pass along ln k, one per fine ell column
      //     -> the unchanged (nlnk x nell) dense table
      //     -> the same bilinear reads by every consumer
      //
      // The two axes coarsen independently because their smoothness
      // differs: the ell direction is smooth (as in cosmo2D.c), but
      // the ln k direction carries the BAO wiggles of P(k), so its
      // knob needs the denser default (128 of 256 nodes, set in
      // structs.c, which records its measured RF error).
      // ---------------------------------------------------------------
      dC_ss_dlnk_tomo_limber_work(lnkc, nkc, lxc, nlc,
                                tomo.shear_Npowerspectra, 0, tabc);

      // one tensor-product bicubic upsample per stored plane (each
      // call reads and writes only its own plane, so the planes
      // thread freely); an axis left exact passes through
      // (near-)unchanged
      #pragma omp parallel for collapse(2) schedule(static)
      for (int c=0; c<2; c++) {
        for (int q=0; q<tomo.shear_Npowerspectra; q++) {
          spline2d_upsample_uniform(tabc[c][q], nkc, nlc, dkc, dlc,
                                    table[c][q], nlnk, nell);
        }
      }
    }
    else {
      // exact fill: one single-node Limber evaluation per dense
      // (ln k, ln l) node, no upsampling
      dC_ss_dlnk_tomo_limber_work(lnkx, nlnk, lxv, nell,
                                tomo.shear_Npowerspectra, 0, table);
    }
    cache[0] = cosmology.random;
    cache[1] = nuisance.random_photoz_shear;
    cache[2] = nuisance.random_ia;
    cache[3] = redshift.random_shear;
    cache[4] = Ntable.random;
    cache[5] = (uint64_t) tomo.shear_Npowerspectra;
  }
  if (ni < 0 || ni > redshift.shear_nbin - 1 || 
      nj < 0 || nj > redshift.shear_nbin - 1) {
    log_fatal("error in selecting bin number (ni,nj) = [%d,%d]",ni,nj); exit(1);
  }
  const int q = N_shear(ni, nj);
  if (q < 0 || q > tomo.shear_Npowerspectra - 1) {
    log_fatal("internal logic error in selecting bin number"); exit(1);
  }
  const double lnl = log(l);
  const double lnk = log(k);
  return (lnk < lim[3] || lnk > lim[4]) ? 0.0 :
         (lnl < lim[0] || lnl > lim[1]) ? 0.0 :
         interpol2d((1==EE) ? table[0][q] : table[1][q],
                    nlnk, lim[3], lim[4], lim[5], lnk,
                    nell, lim[0], lim[1], lim[2], lnl);
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Cached dlnC_ss/dlnk = (dC_ss/dlnk)/C_ss (2011.06469 eq 17): interpolates
// a (ln k, ln l) table filled by the normalized (normalize = 1) mode of
// dC_ss_dlnk_tomo_limber_work, which computes the C_ss rows with its own
// quadrature and divides each dC row in place (see
// dC_ss_dlnk_tomo_limber above for the tabulated node amplitude and
// the _work header for the fill).
//
// Each tabulated numerator entry is the single Limber-node evaluation
//
//   dC_ss/dlnk(k, l) = core * ell_prefactor/fK,
//
// at chi(a) = (l + 1/2)/k (see dC_ss_dlnk_tomo_limber above), and the
// denominator C_ss(l) row comes from the _work function's own
// Gauss-Legendre quadrature. The division is guarded: an effectively
// zero dC entry passes through unnormalized and an effectively zero
// C_ss maps the entry to 0.
//
// Table design: [2][shear_Npowerspectra][nlnk][nell] (EE and BB), with
// nlnk = Ntable.dCX_dlnk_nlnk[NODES_DENSE] log-spaced k in
// [Ntable.dCX_dlnk_k[RANGE_MIN], Ntable.dCX_dlnk_k[RANGE_MAX]] and
// nell = Ntable.N_ell[NODES_DENSE] log-spaced multipoles covering
// 1 <= l <= Ntable.LMAX + 1 (the same grid as dC_ss_dlnk_tomo_limber);
// lookups interpolate bilinearly in (ln k, ln l) and a (k, l) outside
// the table returns 0.
//
// When the internal coarse grids are active (Ntable.N_ell[NODES_COARSE] on
// the ell axis, Ntable.dCX_dlnk_nlnk[NODES_COARSE] on ln k), the exact
// evaluations run on the coarse nodes and a tensor-product bicubic
// upsamples onto the unchanged dense table (see the strategy note in
// the refill block).
//
// Cache invalidation:
// recomputes when any of these change:
//   cosmology.random, nuisance.random_photoz_shear, nuisance.random_ia,
//   redshift.random_shear, Ntable.random
// (allocation and grid limits rebuild on Ntable.random, or on a change
// of tomo.shear_Npowerspectra, which also forces a refill).
//
// Parameters:
//   k  - wavenumber in (Mpc/h)^-1
//   l  - multipole (continuous)
//   ni - first source redshift bin
//   nj - second source redshift bin
//   EE - 1 = E-mode, 0 = B-mode
//
// Returns:
//   dlnC_ss/dlnk at (k, l) for the (ni, nj) pair; 0 outside the table
// ---------------------------------------------------------------------------
double dlnC_ss_dlnk_tomo_limber(
    const double k,   // wavenumber in (Mpc/h)^-1
    const double l,   // multipole
    const int ni,     // first source redshift bin
    const int nj,     // second source redshift bin
    const int EE      // 1 = E-mode, 0 = B-mode
  )
{
  static uint64_t cache[MAX_SIZE_ARRAYS];
  static double**** table;
  // lim = table grid: [0..2] = ln l (min, max, step), [3..5] = ln k
  static double lim[6];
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
  static double**** tabc = NULL; // coarse dC values
  
  // one row per shear pair: cache[5] holds the pair count of the tables
  if (NULL == table ||
      fdiff2(cache[4], Ntable.random) ||
      cache[5] != (uint64_t) tomo.shear_Npowerspectra) {
    nell = Ntable.N_ell[NODES_DENSE];
    lim[0] = 0.0; // ln(l = 1): the grid covers every multipole l >= 1
    lim[1] = log(Ntable.LMAX + 1.);
    lim[2] = (lim[1] - lim[0]) / ((double) nell - 1.);

    nlnk = Ntable.dCX_dlnk_nlnk[NODES_DENSE];
    lim[3] = log(Ntable.dCX_dlnk_k[RANGE_MIN]);
    lim[4] = log(Ntable.dCX_dlnk_k[RANGE_MAX]);
    lim[5] = (lim[4] - lim[3]) / ((double) nlnk - 1.);

    if (table != NULL) free(table);
    table = (double****) malloc4d(2, tomo.shear_Npowerspectra, nlnk, nell);
  
    if (lnkx != NULL) free(lnkx);
    lnkx = (double*) malloc1d(nlnk);
    for (int f=0; f<nlnk; f++) {
      lnkx[f] = lim[3] + f*lim[5];
    }
    if (lxv != NULL) free(lxv);
    lxv = (double*) malloc1d(nell);
    for (int i=0; i<nell; i++) {
      lxv[i] = exp(lim[0] + i*lim[2]);
    }

    // Coarse-grid workspace: allocations live here, in the Ntable
    // rebuild block; the per-cosmology refill only fills. Each axis
    // coarsens independently: Ntable.N_ell[NODES_COARSE] on the ell axis
    // (smooth) and Ntable.dCX_dlnk_nlnk[NODES_COARSE] on the ln k axis
    // (where the BAO wiggles live; structs.c records the measured RF
    // error of its default). An axis whose knob is 0 (off) or out of
    // range - fewer than the 4 nodes a natural cubic spline needs, or
    // not below the exact count - keeps its exact count.
    if (lnkc != NULL) { free(lnkc); lnkc = NULL; }
    if (lxc  != NULL) { free(lxc);  lxc  = NULL; }
    if (tabc != NULL) { free(tabc); tabc = NULL; }
    const int nk_int = Ntable.dCX_dlnk_nlnk[NODES_COARSE];
    const int nl_int = Ntable.N_ell[NODES_COARSE];
    nkc = (nk_int > 3 && nk_int < nlnk) ? nk_int : nlnk;
    nlc = (nl_int > 3 && nl_int < nell) ? nl_int : nell;
    dkc = (lim[4] - lim[3]) / ((double) nkc - 1.0);
    dlc = (lim[1] - lim[0]) / ((double) nlc - 1.0);
    if (nkc < nlnk || nlc < nell) {
      lnkc = (double*) malloc1d(nkc);
      for (int f=0; f<nkc; f++) {
        lnkc[f] = lim[3] + f*dkc;
      }
      lxc = (double*) malloc1d(nlc);
      for (int i=0; i<nlc; i++) {
        lxc[i] = exp(lim[0] + i*dlc);
      }
      tabc = (double****) malloc4d(2, tomo.shear_Npowerspectra, nkc, nlc);
    }
  }
  if (fdiff2(cache[0], cosmology.random) ||
      fdiff2(cache[1], nuisance.random_photoz_shear) ||
      fdiff2(cache[2], nuisance.random_ia) ||
      fdiff2(cache[3], redshift.random_shear) ||
      fdiff2(cache[4], Ntable.random) ||
      cache[5] != (uint64_t) tomo.shear_Npowerspectra)
  {
    if (nkc < nlnk || nlc < nell) {
      // Internal coarse grid, in 2D: exact single-node Limber on the
      // (nkc x nlc) coarse nodes, then the tensor-product natural
      // bicubic of spline2d_upsample_uniform fills the unchanged
      // dense table (full strategy note: dC_ss_dlnk_tomo_limber's
      // refill above; the ell axis is smooth, the ln k axis carries
      // the BAO wiggles; structs.c records the default's measured RF
      // error).
      dC_ss_dlnk_tomo_limber_work(lnkc, nkc, lxc, nlc,
                                tomo.shear_Npowerspectra, 1, tabc);

      // one tensor-product bicubic upsample per stored plane (each
      // call reads and writes only its own plane, so the planes
      // thread freely); an axis left exact passes through
      // (near-)unchanged
      #pragma omp parallel for collapse(2) schedule(static)
      for (int c=0; c<2; c++) {
        for (int q=0; q<tomo.shear_Npowerspectra; q++) {
          spline2d_upsample_uniform(tabc[c][q], nkc, nlc, dkc, dlc,
                                    table[c][q], nlnk, nell);
        }
      }
    }
    else {
      // exact fill: one single-node Limber evaluation per dense
      // (ln k, ln l) node, no upsampling
      dC_ss_dlnk_tomo_limber_work(lnkx, nlnk, lxv, nell,
                                tomo.shear_Npowerspectra, 1, table);
    }
    cache[0] = cosmology.random;
    cache[1] = nuisance.random_photoz_shear;
    cache[2] = nuisance.random_ia;
    cache[3] = redshift.random_shear;
    cache[4] = Ntable.random;
    cache[5] = (uint64_t) tomo.shear_Npowerspectra;
  }
  if (ni < 0 || ni > redshift.shear_nbin - 1 || 
      nj < 0 || nj > redshift.shear_nbin - 1) {
    log_fatal("error in selecting bin number (ni,nj) = [%d,%d]",ni,nj); exit(1);
  }
  const int q = N_shear(ni, nj);
  if (q < 0 || q > tomo.shear_Npowerspectra - 1) {
    log_fatal("internal logic error in selecting bin number"); exit(1);
  }
  const double lnl = log(l);
  const double lnk = log(k);
  return (lnk < lim[3] || lnk > lim[4]) ? 0.0 :
         (lnl < lim[0] || lnl > lim[1]) ? 0.0 :
         interpol2d((1==EE) ? table[0][q] : table[1][q],
                    nlnk, lim[3], lim[4], lim[5], lnk,
                    nell, lim[0], lim[1], lim[2], lnl);
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Cached dC_ks/dlnk (2011.06469 eq 17): interpolates a (ln k, ln l)
// table filled by dC_ks_dlnk_tomo_limber_work (cosmo2D.c).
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
// recomputes when any of these change:
//   cosmology.random, nuisance.random_photoz_shear, nuisance.random_ia,
//   redshift.random_shear, Ntable.random
// (the same keys as the C_ks C_ell cache; the CMB beam enters only
// downstream, in the w_ks projection, so cmb.random is not a key here.
// Allocation and grid limits rebuild on Ntable.random, or on a change
// of redshift.shear_nbin, which also forces a refill).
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
  // lim = table grid: [0..2] = ln l (min, max, step), [3..5] = ln k
  static double lim[6];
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

  // one row per source bin: cache[5] holds the bin count of the tables
  if (NULL == table ||
      fdiff2(cache[4], Ntable.random) ||
      cache[5] != (uint64_t) redshift.shear_nbin) {
    nell = Ntable.N_ell[NODES_DENSE];
    lim[0] = 0.0; // ln(l = 1): the grid covers every multipole l >= 1
    lim[1] = log(Ntable.LMAX + 1.);
    lim[2] = (lim[1] - lim[0]) / ((double) nell - 1.);

    nlnk = Ntable.dCX_dlnk_nlnk[NODES_DENSE];
    lim[3] = log(Ntable.dCX_dlnk_k[RANGE_MIN]);
    lim[4] = log(Ntable.dCX_dlnk_k[RANGE_MAX]);
    lim[5] = (lim[4] - lim[3]) / ((double) nlnk - 1.);

    if (table != NULL) free(table);
    table = (double***) malloc3d(redshift.shear_nbin, nlnk, nell);

    dCks_.tab = table;
    for (int j=0; j<6; j++) {
      dCks_.lim[j] = lim[j];
    }
    dCks_.nlnk = nlnk;
    dCks_.nell = nell;
  
    if (lnkx != NULL) free(lnkx);
    lnkx = (double*) malloc1d(nlnk);
    for (int f=0; f<nlnk; f++) {
      lnkx[f] = lim[3] + f*lim[5];
    }
    if (lxv != NULL) free(lxv);
    lxv = (double*) malloc1d(nell);
    for (int i=0; i<nell; i++) {
      lxv[i] = exp(lim[0] + i*lim[2]);
    }

    // Coarse-grid workspace: allocations live here, in the Ntable
    // rebuild block; the per-cosmology refill only fills. Each axis
    // coarsens independently: Ntable.N_ell[NODES_COARSE] on the ell axis
    // (smooth) and Ntable.dCX_dlnk_nlnk[NODES_COARSE] on the ln k axis
    // (where the BAO wiggles live; structs.c records the measured RF
    // error of its default). An axis whose knob is 0 (off) or out of
    // range - fewer than the 4 nodes a natural cubic spline needs, or
    // not below the exact count - keeps its exact count.
    if (lnkc != NULL) { free(lnkc); lnkc = NULL; }
    if (lxc  != NULL) { free(lxc);  lxc  = NULL; }
    if (tabc != NULL) { free(tabc); tabc = NULL; }
    const int nk_int = Ntable.dCX_dlnk_nlnk[NODES_COARSE];
    const int nl_int = Ntable.N_ell[NODES_COARSE];
    nkc = (nk_int > 3 && nk_int < nlnk) ? nk_int : nlnk;
    nlc = (nl_int > 3 && nl_int < nell) ? nl_int : nell;
    dkc = (lim[4] - lim[3]) / ((double) nkc - 1.0);
    dlc = (lim[1] - lim[0]) / ((double) nlc - 1.0);
    if (nkc < nlnk || nlc < nell) {
      lnkc = (double*) malloc1d(nkc);
      for (int f=0; f<nkc; f++) {
        lnkc[f] = lim[3] + f*dkc;
      }
      lxc = (double*) malloc1d(nlc);
      for (int i=0; i<nlc; i++) {
        lxc[i] = exp(lim[0] + i*dlc);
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
      // bicubic of spline2d_upsample_uniform fills the unchanged
      // dense table (full strategy note: dC_ss_dlnk_tomo_limber's
      // refill above; the ell axis is smooth, the ln k axis carries
      // the BAO wiggles; structs.c records the default's measured RF
      // error).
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
    log_fatal("error in selecting bin number ni = %d", ni); exit(1);
  }
  const double lnl = log(l);
  const double lnk = log(k);
  return (lnk < lim[3] || lnk > lim[4]) ? 0.0 :
         (lnl < lim[0] || lnl > lim[1]) ? 0.0 :
         interpol2d(table[ni],
                    nlnk, lim[3], lim[4], lim[5], lnk,
                    nell, lim[0], lim[1], lim[2], lnl);
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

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
// recomputes when any of these change:
//   cosmology.random, nuisance.random_photoz_shear, nuisance.random_ia,
//   redshift.random_shear, Ntable.random
// (cmb.random is not a key: the CMB beam enters only downstream, in
// the w_ks projection. Allocation and grid limits rebuild on
// Ntable.random, or on a change of redshift.shear_nbin, which also
// forces a refill).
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
  // lim = table grid: [0..2] = ln l (min, max, step), [3..5] = ln k
  static double lim[6];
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

  // one row per source bin: cache[5] holds the bin count of the tables
  if (NULL == table ||
      fdiff2(cache[4], Ntable.random) ||
      cache[5] != (uint64_t) redshift.shear_nbin) {
    nell = Ntable.N_ell[NODES_DENSE];
    lim[0] = 0.0; // ln(l = 1): the grid covers every multipole l >= 1
    lim[1] = log(Ntable.LMAX + 1.);
    lim[2] = (lim[1] - lim[0]) / ((double) nell - 1.);

    nlnk = Ntable.dCX_dlnk_nlnk[NODES_DENSE];
    lim[3] = log(Ntable.dCX_dlnk_k[RANGE_MIN]);
    lim[4] = log(Ntable.dCX_dlnk_k[RANGE_MAX]);
    lim[5] = (lim[4] - lim[3]) / ((double) nlnk - 1.);

    if (table != NULL) free(table);
    table = (double***) malloc3d(redshift.shear_nbin, nlnk, nell);
  
    if (lnkx != NULL) free(lnkx);
    lnkx = (double*) malloc1d(nlnk);
    for (int f=0; f<nlnk; f++) {
      lnkx[f] = lim[3] + f*lim[5];
    }
    if (lxv != NULL) free(lxv);
    lxv = (double*) malloc1d(nell);
    for (int i=0; i<nell; i++) {
      lxv[i] = exp(lim[0] + i*lim[2]);
    }

    // Coarse-grid workspace: allocations live here, in the Ntable
    // rebuild block; the per-cosmology refill only fills. Each axis
    // coarsens independently: Ntable.N_ell[NODES_COARSE] on the ell axis
    // (smooth) and Ntable.dCX_dlnk_nlnk[NODES_COARSE] on the ln k axis
    // (where the BAO wiggles live; structs.c records the measured RF
    // error of its default). An axis whose knob is 0 (off) or out of
    // range - fewer than the 4 nodes a natural cubic spline needs, or
    // not below the exact count - keeps its exact count.
    if (lnkc != NULL) { free(lnkc); lnkc = NULL; }
    if (lxc  != NULL) { free(lxc);  lxc  = NULL; }
    if (tabc != NULL) { free(tabc); tabc = NULL; }
    const int nk_int = Ntable.dCX_dlnk_nlnk[NODES_COARSE];
    const int nl_int = Ntable.N_ell[NODES_COARSE];
    nkc = (nk_int > 3 && nk_int < nlnk) ? nk_int : nlnk;
    nlc = (nl_int > 3 && nl_int < nell) ? nl_int : nell;
    dkc = (lim[4] - lim[3]) / ((double) nkc - 1.0);
    dlc = (lim[1] - lim[0]) / ((double) nlc - 1.0);
    if (nkc < nlnk || nlc < nell) {
      lnkc = (double*) malloc1d(nkc);
      for (int f=0; f<nkc; f++) {
        lnkc[f] = lim[3] + f*dkc;
      }
      lxc = (double*) malloc1d(nlc);
      for (int i=0; i<nlc; i++) {
        lxc[i] = exp(lim[0] + i*dlc);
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
      // bicubic of spline2d_upsample_uniform fills the unchanged
      // dense table (full strategy note: dC_ss_dlnk_tomo_limber's
      // refill above; the ell axis is smooth, the ln k axis carries
      // the BAO wiggles; structs.c records the default's measured RF
      // error).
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
    log_fatal("error in selecting bin number ni = %d", ni); exit(1);
  }
  const double lnl = log(l);
  const double lnk = log(k);
  return (lnk < lim[3] || lnk > lim[4]) ? 0.0 :
         (lnl < lim[0] || lnl > lim[1]) ? 0.0 :
         interpol2d(table[ni],
                    nlnk, lim[3], lim[4], lim[5], lnk,
                    nell, lim[0], lim[1], lim[2], lnl);
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// physical mode cut-off (R = response function): FOURIER SPACE
// find kk such that RF \equiv \int_{-\infty}^{ln(kk)} dlnk |dlnXdlnk| = alpha
// (RF is normalized by its kk -> infty value, so RF runs from 0 to 1;
// alpha = the kept response fraction. The functions below tabulate
// RF(kmax, l) on a kmax grid - the root-find for kk happens downstream.
// See the file preamble.)
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Exact integrals of |v(x)| over one grid interval, v linear inside.
//
// The RF numerators and denominators integrate the absolute log
// response |dlnX/dlnk|, and the tabulated response is piecewise
// linear in ln k (the dln caches store nodes on the uniform
// Ntable.dCX_dlnk grid and interpolate linearly between them). The
// integral of |v| over one interval of width dx is therefore closed
// form:
//
//   v keeps its sign across the interval
//     -> the plain trapezoid: 0.5 (|va| + |vb|) dx
//
//   v crosses zero inside (va vb < 0), at t* = |va|/(|va|+|vb|) dx
//     -> two triangles: 0.5 |va| t* + 0.5 |vb| (dx - t*)
//
// scuts_abs_lin_part integrates only [0, tt] of the interval - the
// cut last piece of a partial integral: v(tt) closes the trapezoid,
// or, when the crossing t* lies before tt, the second triangle is
// cut at tt.
//
// These make the RF integrals exact for the tabulated integrand:
// summing them interval by interval is not a quadrature rule
// approximating the tables - it is the integral of what the tables
// define. A 512-node Gauss-Legendre sweep per kmax would be an
// expensive approximation of a function whose integral has a closed
// form; that is why no quadrature rule appears in the RF workers.
// ---------------------------------------------------------------------------
static inline double scuts_abs_lin_full(
    const double va, // v at the interval's left node
    const double vb, // v at the interval's right node
    const double dx  // interval width (the uniform ln k spacing)
  )
{
  // no sign change on [0, dx]: |v| is the trapezoid over the interval
  if (va*vb >= 0.0) {
    return 0.5*(fabs(va) + fabs(vb))*dx;
  }
  // v crosses zero at ts (similar triangles: |va| : |vb| splits dx),
  // so |v| is two triangles, one on each side of the crossing
  const double ts = fabs(va)/(fabs(va) + fabs(vb))*dx;
  return 0.5*fabs(va)*ts + 0.5*fabs(vb)*(dx - ts);
}

static inline double scuts_abs_lin_part(
    const double va, // v at the interval's left node
    const double vb, // v at the interval's right node
    const double dx, // interval width (the uniform ln k spacing)
    const double tt  // integrate |v| over [0, tt], 0 <= tt <= dx
  )
{
  // v at the cut point: the same straight line, evaluated at tt
  const double vt = va + (vb - va)*(tt/dx);
  // no sign change on [0, tt]: the trapezoid closed by v(tt)
  if (va*vt >= 0.0) {
    return 0.5*(fabs(va) + fabs(vt))*tt;
  }
  // v changes sign inside [0, tt]. The zero crossing is a property
  // of the line, not of where the integral stops, so the
  // full-interval formula (from va and vb) still locates it, and
  // va*vt < 0 guarantees ts < tt. Two triangles again, the second
  // one cut at tt with height |v(tt)|.
  const double ts = fabs(va)/(fabs(va) + fabs(vb))*dx;
  return 0.5*fabs(va)*ts + 0.5*fabs(vt)*(tt - ts);
}

// ---------------------------------------------------------------------------
// RF of C_ss over kmax, exact from the tabulated response.
//
// RF(kmax) is the fraction of the total absolute log response below
// kmax,
//
//   RF(kmax) = int_(-inf)^(ln kmax) |dlnX/dlnk| dlnk
//            / int_(-inf)^(+inf)    |dlnX/dlnk| dlnk,
//
// and the response it integrates is the dlnC_ss_dlnk table read at
// fixed l: a table on the uniform Ntable.dCX_dlnk grid in ln k,
// read by bilinear interpolation in (ln k, ln l) - at fixed l that
// read is linear between the ln k nodes - and exactly zero outside
// the grid. The integrand is therefore piecewise linear, and both
// integrals are closed form (see scuts_abs_lin_full/_part above):
// no quadrature rule, no error.
//
// Per (EE/BB, pair, multipole) row:
//
//   sample the response at the grid's own ln k nodes
//     -> cumulative sum of the per-interval |v| integrals
//        (trapezoids, sign-crossing triangles)
//     -> denominator = the full cumulative
//     -> every requested kmax = prefix + the cut last piece,
//        found by one division and a cast (uniform grid, no search)
//
// Vanishing-denominator guard: the BB response is identically zero
// under NLA, so a zero full cumulative writes 0, never 0/0 = NaN.
//
// Cache invalidation:
// none (stateless); each call first builds (or reuses) the cached
// dlnC_ss table with one single-threaded read, and the parallel
// rows then sample it read-only.
//
// Parameters:
//   lnkmaxx - ln kmax values (length nkmax), k in (Mpc/h)^-1
//   nkmax   - number of ln kmax values
//   lx      - multipole values (length nl)
//   nl      - number of multipole values
//   NSIZE   - number of tomo shear power spectra
//   table   - output [2][NSIZE][nkmax][nl]: EE and BB
//
// Returns:
//   void (table filled for every kmax and multipole)
// ---------------------------------------------------------------------------
void RF_C_ss_tomo_limber_work(
    const double* lnkmaxx, // ln kmax values (length nkmax), k in (Mpc/h)^-1
    const int nkmax,       // number of ln kmax values
    const double* lx,      // multipole values (length nl)
    const int nl,          // number of multipole values
    const int NSIZE,       // number of tomo shear power spectra
    double**** table       // output [2][NSIZE][nkmax][nl]: EE and BB
  )
{
  if (nkmax <= 0) {
    log_fatal("nkmax = %d must be positive", nkmax);
    exit(1);
  }
  const int nlnk = Ntable.dCX_dlnk_nlnk[NODES_DENSE];
  const double lnk0 = log(Ntable.dCX_dlnk_k[RANGE_MIN]);
  const double dx = (log(Ntable.dCX_dlnk_k[RANGE_MAX]) - lnk0)
                    / ((double) nlnk - 1.0);
  const double lnk1 = lnk0 + (nlnk - 1)*dx;
  double* kv = (double*) malloc1d(nlnk); // the grid's own k nodes
  for (int f = 0; f < nlnk; f++) {
    kv[f] = exp(lnk0 + f*dx);
  }
  // build the cached dlnC table (and the statics it warms) single-threaded
  (void) dlnC_ss_dlnk_tomo_limber(1.0, lx[0], Z1(0), Z2(0), 1);
  #pragma omp parallel
  {
    double* prof = (double*) malloc1d(nlnk); // one row's response
    double* cum  = (double*) malloc1d(nlnk); // its running integral
    #pragma omp for collapse(3) schedule(static)
    for (int ee = 0; ee < 2; ee++) {       // 0 = EE, 1 = BB output row
      for (int nz = 0; nz < NSIZE; nz++) {
        for (int i = 0; i < nl; i++) {
          const int Z1NZ = Z1(nz);
          const int Z2NZ = Z2(nz);
          const double l = lx[i];
          const int EEflag = (0 == ee) ? 1 : 0;
          for (int f = 0; f < nlnk; f++) {
            prof[f] = dlnC_ss_dlnk_tomo_limber(kv[f], l, Z1NZ, Z2NZ, EEflag);
          }
          cum[0] = 0.0;
          for (int f = 1; f < nlnk; f++) {
            cum[f] = cum[f-1] + scuts_abs_lin_full(prof[f-1], prof[f], dx);
          }
          const double dden = cum[nlnk-1];
          for (int m = 0; m < nkmax; m++) {
            const double L = lnkmaxx[m];
            double num;
            if (L <= lnk0) {
              num = 0.0;
            }
            else if (L >= lnk1) {
              num = dden;
            }
            else {
              const double r = (L - lnk0)/dx;
              int j = (int) r; // interval's left node (uniform grid)
              if (j > nlnk - 2) { // 1-ulp division overshoot near lnk1
                j = nlnk - 2;
              }
              num = cum[j] +
                    scuts_abs_lin_part(prof[j], prof[j+1], dx, (r - j)*dx);
            }
            table[ee][nz][m][i] = (fabs(dden) > 1e-300) ?
                                  num/dden : 0.0;
          }
        }
      }
    }
    free(prof);
    free(cum);
  } // end of the parallel region
  free(kv);
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// RF of C_ks over kmax, exact from the tabulated response.
//
// RF(kmax) is the fraction of the total absolute log response below
// kmax,
//
//   RF(kmax) = int_(-inf)^(ln kmax) |dlnX/dlnk| dlnk
//            / int_(-inf)^(+inf)    |dlnX/dlnk| dlnk,
//
// and the response it integrates is the dlnC_ks_dlnk table read at
// fixed l: a table on the uniform Ntable.dCX_dlnk grid in ln k,
// read by bilinear interpolation in (ln k, ln l) - at fixed l that
// read is linear between the ln k nodes - and exactly zero outside
// the grid. The integrand is therefore piecewise linear, and both
// integrals are closed form (see scuts_abs_lin_full/_part above):
// no quadrature rule, no error.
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
// Vanishing-denominator guard kept for symmetry with RF_C_ss: a zero
// full cumulative writes 0, never 0/0 = NaN.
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
//   table   - output [NSIZE][nkmax][nl]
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
    double*** table        // output [NSIZE][nkmax][nl]
  )
{
  if (nkmax <= 0) {
    log_fatal("nkmax = %d must be positive", nkmax);
    exit(1);
  }
  const int nlnk = Ntable.dCX_dlnk_nlnk[NODES_DENSE];
  const double lnk0 = log(Ntable.dCX_dlnk_k[RANGE_MIN]);
  const double dx = (log(Ntable.dCX_dlnk_k[RANGE_MAX]) - lnk0)
                    / ((double) nlnk - 1.0);
  const double lnk1 = lnk0 + (nlnk - 1)*dx;
  double* kv = (double*) malloc1d(nlnk); // the grid's own k nodes
  for (int f = 0; f < nlnk; f++) {
    kv[f] = exp(lnk0 + f*dx);
  }
  // build the cached dlnC_ks table single-threaded before the
  // parallel region below reads it
  (void) dlnC_ks_dlnk_tomo_limber(1.0, lx[0], 0);
  #pragma omp parallel
  {
    double* prof = (double*) malloc1d(nlnk); // one row's response
    double* cum  = (double*) malloc1d(nlnk); // its running integral
    #pragma omp for collapse(2) schedule(static)
    for (int nz = 0; nz < NSIZE; nz++) {
      for (int i = 0; i < nl; i++) {
        const double l = lx[i];
        for (int f = 0; f < nlnk; f++) {
          prof[f] = dlnC_ks_dlnk_tomo_limber(kv[f], l, nz);
        }
        cum[0] = 0.0;
        for (int f = 1; f < nlnk; f++) {
          cum[f] = cum[f-1] + scuts_abs_lin_full(prof[f-1], prof[f], dx);
        }
        const double dden = cum[nlnk-1];
        for (int m = 0; m < nkmax; m++) {
          const double L = lnkmaxx[m];
          double num;
          if (L <= lnk0) {
            num = 0.0;
          }
          else if (L >= lnk1) {
            num = dden;
          }
          else {
            const double r = (L - lnk0)/dx;
            int j = (int) r; // interval's left node (uniform grid)
            if (j > nlnk - 2) { // 1-ulp division overshoot near lnk1
              j = nlnk - 2;
            }
            num = cum[j] +
                  scuts_abs_lin_part(prof[j], prof[j+1], dx, (r - j)*dx);
          }
          table[nz][m][i] = (fabs(dden) > 1e-300) ? num/dden : 0.0;
        }
      }
    }
    free(prof);
    free(cum);
  } // end of the parallel region
  free(kv);
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// DERIVATIVE: dlnX/dlnk: REAL SPACE
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// dlnxi_pm/dlnk at one wavenumber, for every tomographic pair and angular
// bin (2011.06469 eq 17):
//
//   dxi_pm/dlnk(theta)  = sum_l Glpm(theta, l) * (dC_EE +- dC_BB)(k, l)
//   dlnxi_pm/dlnk       = (dxi_pm/dlnk) / xi_pm(theta)
//
// Pipeline (the same design as the C_ell -> xi_pm real-space pipeline):
//   1. read dC_ss/dlnk at this k on the cached dC table's own multipole
//      log-grid (an exact-node read in ln l), so only the ln k direction
//      is interpolated;
//   2. gather those rows onto every integer multipole with the vectorized
//      linear interpolation of limber_fill_interp;
//   3. Legendre-sum against the bin-averaged Glpm kernels (hoisted
//      restrict pointers and a SIMD reduction, as in xi_pm_tomo);
//   4. normalize by xi_pm(theta).
// Steps 1 and 2 combined equal one bilinear (ln k, ln l) read of the
// 2D table at each integer multipole (same knots, same weights), so
// splitting the read loses no accuracy and no per-multipole cache is
// needed.
//
// Static state, rebuilt when Ntable or the tomography change:
//   Glpm[2][Ntheta][LMAX] - bin-averaged Legendre kernels (Gl+ and Gl-)
//   ln_ell[LMAX]          - log(l) at every integer multipole
//   dCgrid[2][NSIZE][N_ell], cx[2][NSIZE][LMAX] - work arrays the
//                           pipeline overwrites on every call
//
// Cache invalidation:
// Ntable.random (or a tomography-size change)
// rebuilds the static state above. No cosmology key is needed: the
// cosmology enters only through the cached dC and xi tables read on
// every call.
//
// Parameters:
//   k - wavenumber in (Mpc/h)^-1
//
// Returns:
//   newly allocated [2][NSIZE*Ntheta] array of dlnxi_pm/dlnk values
//   (caller frees), one row per xi component, each row flattened as
//   nz*Ntheta + i over (tomo pair nz, angular bin i) with
//   NSIZE = tomo.shear_Npowerspectra; all zeros when k is outside the
//   open interval (Ntable.dCX_dlnk_k[RANGE_MIN], Ntable.dCX_dlnk_k[RANGE_MAX])
// ---------------------------------------------------------------------------
double** dlnxi_dlnk_pm_tomo_nointerp(
    const double k    // wavenumber in (Mpc/h)^-1
  ) // returns [2][NSIZE*Ntheta] (caller frees): [0] = xi+, [1] = xi-
{
  static double*** Glpm = NULL; //Glpm[0] = Gl+, Glpm[1] = Gl-
  static double* ln_ell = NULL;
  static double*** dCgrid = NULL; // dC at one k on the table's ell grid
  static double*** cx = NULL;     // dC at one k at every integer multipole
  static int NSIZE_alloc = 0;
  static uint64_t cache[MAX_SIZE_ARRAYS];
  // the kernel formulas below divide by l (and the l < lmin rows are
  // zeroed): the monopole is excluded, so the sums start at lmin = 1
  const int lmin = 1;
  if (0 == Ntable.Ntheta) {
    log_fatal("Ntable.Ntheta not initialized"); exit(1);
  }
  const int NSIZE = tomo.shear_Npowerspectra;
  if (NULL == Glpm || NSIZE != NSIZE_alloc || fdiff2(cache[4], Ntable.random))
  {
    if (Glpm != NULL) free(Glpm);
    Glpm = (double***) malloc3d(2, Ntable.Ntheta, Ntable.LMAX);
    
    double*** P = (double***) malloc3d(4, Ntable.Ntheta, Ntable.LMAX + 1);
    double** Pmin  = P[0]; double** Pmax  = P[1];
    double** dPmin = P[2]; double** dPmax = P[3];

    double xmin[Ntable.Ntheta];
    double xmax[Ntable.Ntheta];
    for (int i=0; i<Ntable.Ntheta; i++)
    { // Cocoa: do not thread (static variables inside set_bin_average
      // are initialized on first call)
      bin_avg r = set_bin_average(i, 0);
      xmin[i] = r.xmin;
      xmax[i] = r.xmax;
    }
    #pragma omp parallel for collapse(2) schedule(static)
    for (int i=0; i<Ntable.Ntheta; i++) {
      for (int l=0; l<(Ntable.LMAX+1); l++) {
        bin_avg r   = set_bin_average(i, l);
        Pmin[i][l]  = r.Pmin;
        Pmax[i][l]  = r.Pmax;
        dPmin[i][l] = r.dPmin;
        dPmax[i][l] = r.dPmax;
      }
    }
    for (int i=0; i<Ntable.Ntheta; i++) {
      for (int l=0; l<lmin; l++) {
        Glpm[0][i][l] = 0.0;
        Glpm[1][i][l] = 0.0;
      }
    }
    // Exact analytic bin averages of the spin-2 Legendre kernels for
    // xi_+ (Glpm[0]) and xi_- (Glpm[1]): the point kernels of the sums
    //
    //   xi_+/-(theta) = sum_l Gl_+/-(theta, l) (C_EE +/- C_BB)
    //
    // integrated in x = cos(theta) over the angular bin and divided by
    // the bin width - hence the trailing /(xmin - xmax), with
    // xmin = cos(theta) at the bin's lower angular edge and xmax at
    // the upper (cosine reverses the order, so xmin > xmax). Every
    // term reduces, via Legendre recurrences, to P_l and dP_l at the
    // two edges - the Pmin/Pmax/dPmin/dPmax arrays above. The two
    // formulas differ only in the sign of their last two terms (the
    // d^l_{2,+2} vs d^l_{2,-2} parts of the spin-2 kernel). Identical
    // to the kernels xi_pm_tomo sums against - see the derivation
    // block inside xi_pm_tomo (cosmo2D.c).
    #pragma omp parallel for collapse(2) schedule(static)
    for (int i=0; i<Ntable.Ntheta; i++) {
      for (int l=lmin; l<Ntable.LMAX; l++) {
        Glpm[0][i][l] = (2.*l+1)/(2.*M_PI*l*l*(l+1)*(l+1))*(
          -l*(l-1.)/2*(l+2./(2*l+1)) * (Pmin[i][l-1]-Pmax[i][l-1])
          -l*(l-1.)*(2.-l)/2 * (xmin[i]*Pmin[i][l]-xmax[i]*Pmax[i][l])
          +l*(l-1.)/(2.*l+1) * (Pmin[i][l+1]-Pmax[i][l+1])
          +(4-l)*(dPmin[i][l]-dPmax[i][l])
          +(l+2)*(xmin[i]*dPmin[i][l-1] - xmax[i]*dPmax[i][l-1] - Pmin[i][l-1] + Pmax[i][l-1])
          +2*(l-1)*(xmin[i]*dPmin[i][l] - xmax[i]*dPmax[i][l] - Pmin[i][l] + Pmax[i][l])
          -2*(l+2)*(dPmin[i][l-1]-dPmax[i][l-1])
        )/(xmin[i]-xmax[i]);

        Glpm[1][i][l] = (2.*l+1)/(2.*M_PI*l*l*(l+1)*(l+1))*(
          -l*(l-1.)/2*(l+2./(2*l+1)) * (Pmin[i][l-1]-Pmax[i][l-1])
          -l*(l-1.)*(2.-l)/2 * (xmin[i]*Pmin[i][l]-xmax[i]*Pmax[i][l])
          +l*(l-1.)/(2.*l+1)* (Pmin[i][l+1]-Pmax[i][l+1])
          +(4-l)*(dPmin[i][l]-dPmax[i][l])
          +(l+2)*(xmin[i]*dPmin[i][l-1] - xmax[i]*dPmax[i][l-1] - Pmin[i][l-1] + Pmax[i][l-1])
          -2*(l-1)*(xmin[i]*dPmin[i][l] - xmax[i]*dPmax[i][l] - Pmin[i][l] + Pmax[i][l])
          +2*(l+2)*(dPmin[i][l-1]-dPmax[i][l-1])
          )/(xmin[i]-xmax[i]);
      }
    }
    free(P);

    if (ln_ell != NULL) free(ln_ell);
    ln_ell = (double*) malloc1d(Ntable.LMAX);
    ln_ell[0] = 0.0; // unused (the sums start at lmin = 1)
    for (int l=1; l<Ntable.LMAX; l++) {
      ln_ell[l] = log((double) l);
    }
    // per-call work arrays whose sizes only change with Ntable or the
    // tomography: allocated once here, overwritten on every call
    if (dCgrid != NULL) free(dCgrid);
    dCgrid = (double***) malloc3d(2, NSIZE, Ntable.N_ell[NODES_DENSE]);
    zero3d(dCgrid, 2, NSIZE, Ntable.N_ell[NODES_DENSE]);
    if (cx != NULL) free(cx);
    cx = (double***) malloc3d(2, NSIZE, Ntable.LMAX);
    zero3d(cx, 2, NSIZE, Ntable.LMAX);
    NSIZE_alloc = NSIZE;
    cache[4] = Ntable.random;
  }
  double** ans = (double**) malloc2d(2, NSIZE*Ntable.Ntheta);
  #pragma omp parallel for collapse(3) schedule(static)
  for (int p=0; p<2; p++) {
    for (int nz=0; nz<NSIZE; nz++) {
      for (int i=0; i<Ntable.Ntheta; i++) {
        const int q = nz * Ntable.Ntheta + i;
        ans[p][q] = 0.0;
      }
    }
  }
  const double lnk = log(k);
  if (lnk > log(Ntable.dCX_dlnk_k[RANGE_MIN]) && lnk < log(Ntable.dCX_dlnk_k[RANGE_MAX])) {
    // build (or reuse) the cached dC table single-threaded before the
    // parallel loops below read it
    (void) dC_ss_dlnk_tomo_limber(k, (double) limits.LMIN_tab,
                                  Z1(0), Z2(0), 1);
    // dC_ss/dlnk at this k on the dC table's own multipole log-grid.
    // la/ldx must reproduce the dC table's ln l grid (lim[0], lim[2])
    // exactly: the exact-node read here, and limber_fill_interp's
    // inverse map below, rely on the two grids being the same
    const int nell = Ntable.N_ell[NODES_DENSE];
    const double la = 0.0; // ln(l = 1): the dC table's multipole grid start
    const double ldx = (log(Ntable.LMAX + 1.) - la)/((double) nell - 1.);
    // At fixed k the bilinear table read at an exact ell node is one
    // fixed-weight blend of the two bracketing k-rows - the same
    // weight tk for every (pair, ell) entry - so read the rows
    // through the dCss_ struct instead of one scalar lookup per
    // entry (cache-key checks, bin mapping, bilinear read, nell x
    // pairs times per k)
    const double rk = (log(k) - dCss_.lim[3])/dCss_.lim[5];
    int fk = (int) rk;
    if (fk > dCss_.nlnk - 2) { // 1-ulp division overshoot near kmax
      fk = dCss_.nlnk - 2;
    }
    const double tk = rk - fk;
    // SIMDe-vectorized fixed-weight blend (limber_krow_blend, the
    // limber_fill_interp companion), both planes per pair at once
    #pragma omp parallel for schedule(static)
    for (int nz=0; nz<NSIZE; nz++) {
      const double* r0[2] = {dCss_.tab[0][nz][fk], dCss_.tab[1][nz][fk]};
      const double* r1[2] = {dCss_.tab[0][nz][fk+1],
                             dCss_.tab[1][nz][fk+1]};
      double* out2[2] = {dCgrid[0][nz], dCgrid[1][nz]};
      limber_krow_blend(2, r0, r1, out2, tk, nell);
    }
    // gather onto every integer multipole (vectorized linear interpolation)
    #pragma omp parallel for schedule(static)
    for (int nz=0; nz<NSIZE; nz++) {
      const double* tab2[2] = {dCgrid[0][nz], dCgrid[1][nz]};
      double* out2[2] = {cx[0][nz], cx[1][nz]};
      limber_fill_interp(2, tab2, out2, lmin, Ntable.LMAX, ln_ell,
                         la, 1.0/ldx, nell);
    }
    // the grouped xi+- sums of xi_pm_tomo (cosmo2D.c): same sums, 2 pairs
    // x 4 theta bins per pass over l instead of one (pair, theta) per pass
    legendre_sums_xipm(NSIZE, Ntable.Ntheta, lmin, Ntable.LMAX,
                       Glpm[0], Glpm[1], cx[0], cx[1], ans[0], ans[1]);
    // warm xi_pm_tomo's cached tables single-threaded (one call builds
    // both xi+ and xi-); the parallel loop below then only reads them
    (void) xi_pm_tomo(0, 0, Z1(0), Z2(0), 1);
    #pragma omp parallel for collapse(3) schedule(static)
    for (int p=0; p<2; p++) {
      for (int nz=0; nz<NSIZE; nz++) {
        for (int i=0; i<Ntable.Ntheta; i++) {
          const int q = nz * Ntable.Ntheta + i;
          // ans rows are p = 0 -> xi+, p = 1 -> xi-, while xi_pm_tomo
          // takes 1 = xi+, 0 = xi-: hence the 1 - p index flip (its
          // last argument is the limber flag, 1 = Limber). Double
          // guard, as in the dlnC fill (cosmo2D.c): a ~0 derivative
          // stays 0 without reading xi, and a ~0 xi denominator maps
          // to 0, so the ratio never blows up where the signal
          // vanishes
          const double dxipmdlnk = ans[p][q];
          if (fabs(ans[p][q])>1.e-50) {
            const double xipm = xi_pm_tomo(1 - p, i, Z1(nz), Z2(nz), 1);
            ans[p][q] = (fabs(xipm) > 1.e-50) ? dxipmdlnk/xipm : 0.0;
          }
        }
      }
    }
  }
  return ans;
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Cached dlnxi_pm/dlnk: interpolates in ln k a table of
// dlnxi_dlnk_pm_tomo_nointerp results (see that header for the quantity
// and the pipeline). This is what the RF_xi integrals read.
//
// The tabulated quantity (2011.06469 eq 17) is
//
//   dxi_pm/dlnk(theta) = sum_l Glpm(theta, l) * (dC_EE +- dC_BB)(k, l)
//   dlnxi_pm/dlnk      = (dxi_pm/dlnk) / xi_pm(theta),
//
// with each dC read from the cached dC_ss_dlnk_tomo_limber table (one
// Limber node per (k, l), amplitude ell_prefactor/fK) and Glpm the
// bin-averaged Legendre kernels of xi_pm_tomo.
//
// Table design: [2][shear_Npowerspectra*Ntheta][nlnk], one row per
// (xi component, tomo pair x angular bin), with nlnk =
// Ntable.dCX_dlnk_nlnk[NODES_DENSE] log-spaced k in
// [Ntable.dCX_dlnk_k[RANGE_MIN], Ntable.dCX_dlnk_k[RANGE_MAX]]; lookups
// interpolate linearly in ln k and a k outside the grid returns 0.
// Each nointerp call returns every pair and angular bin at one k. With
// the coarse ln k grid active (Ntable.dCX_dlnk_nlnk[NODES_COARSE], on
// by default) the fill calls it once per coarse node and a natural
// cubic spline in ln k upsamples every row onto the dense nodes;
// otherwise it calls it once per dense node. The two end nodes lie on
// the edges of the nointerp's open k interval, where it returns zeros.
//
// Cache invalidation:
// recomputes when any of these change:
//   cosmology.random, nuisance.random_photoz_shear, nuisance.random_ia,
//   redshift.random_shear, Ntable.random
// (allocation and grid limits rebuild on Ntable.random, or on a change
// of tomo.shear_Npowerspectra, which also forces a refill).
//
// Parameters:
//   k  - wavenumber in (Mpc/h)^-1
//   pm - 1 = xi_+, 0 = xi_-
//   nt - angular bin index (0..Ntheta-1)
//   ni - first source redshift bin
//   nj - second source redshift bin
//
// Returns:
//   dlnxi_pm/dlnk at k for (theta_nt, ni, nj); 0 outside the grid
// ---------------------------------------------------------------------------
double dlnxi_dlnk_pm_tomo(
    const double k,   // wavenumber in (Mpc/h)^-1
    const int pm,     // 1 = xi_+, 0 = xi_-
    const int nt,     // angular bin index (0..Ntheta-1)
    const int ni,     // first source redshift bin
    const int nj      // second source redshift bin
  )
{
  static uint64_t cache[MAX_SIZE_ARRAYS];
  static double*** table = NULL; 
  // lim = ln k grid: [0..2] = (min, max, step); [3..5] unused here
  static double lim[6];
  static int nlnk;
  static int nkc = 0;     // used coarse ln k count (= nlnk when exact)
  static double dkc = 0.; // coarse grid spacing in ln k
  static int* qidx = NULL;      // fine node -> coarse interval (uniform
  static double* qdel = NULL;   //   grids: precomputed, no search)
  static double*** tabc = NULL; // coarse dlnxi values
  static double*** cspl = NULL; // natural-cubic-spline c coefficients
  const int NSIZE = tomo.shear_Npowerspectra;
  // one row per shear pair: cache[5] holds the pair count of the tables
  if (NULL == table ||
      fdiff2(cache[4], Ntable.random) ||
      cache[5] != (uint64_t) NSIZE) {
    nlnk = Ntable.dCX_dlnk_nlnk[NODES_DENSE];
    lim[0] = log(Ntable.dCX_dlnk_k[RANGE_MIN]);
    lim[1] = log(Ntable.dCX_dlnk_k[RANGE_MAX]);
    lim[2] = (lim[1] - lim[0]) / ((double) nlnk - 1.);
    if (table != NULL) free(table);
    table = (double***) malloc3d(2, NSIZE*Ntable.Ntheta, nlnk);

    // Coarse-grid workspace: allocations live here, in the Ntable
    // rebuild block; the per-cosmology refill only fills. Unlike the
    // dC tables (whose nodes are cheap), every ln k node of this
    // cache costs one full nointerp build - the expensive-node case
    // the coarse-exact + cubic-upsample pattern exists for. The same
    // scale-cut k knob gates both grids
    // (Ntable.dCX_dlnk_nlnk[NODES_COARSE]; 0 or out of range = exact;
    // > 3 because a natural cubic spline needs 4 nodes).
    if (qidx != NULL) { free(qidx); qidx = NULL; }
    if (qdel != NULL) { free(qdel); qdel = NULL; }
    if (tabc != NULL) { free(tabc); tabc = NULL; }
    if (cspl != NULL) { free(cspl); cspl = NULL; }
    const int nk_int = Ntable.dCX_dlnk_nlnk[NODES_COARSE];
    nkc = (nk_int > 3 && nk_int < nlnk) ? nk_int : nlnk;
    dkc = (lim[1] - lim[0]) / ((double) nkc - 1.0);
    if (nkc < nlnk) {
      qidx = (int*) malloc(sizeof(int)*nlnk);
      qdel = (double*) malloc1d(nlnk);
      for (int f=0; f<nlnk; f++) {
        // fine node f -> its coarse interval and offset: both grids
        // are uniform in ln k with shared endpoints, so the map is
        // arithmetic and a cast, clamped onto the last interval
        // against a 1-ulp division overshoot near the top endpoint
        const double r = (double) f * lim[2] / dkc;
        int j = (int) r;
        if (j > nkc - 2) {
          j = nkc - 2;
        }
        qidx[f] = j;
        qdel[f] = (r - j) * dkc;
      }
      tabc = (double***) malloc3d(2, NSIZE*Ntable.Ntheta, nkc);
      cspl = (double***) malloc3d(2, NSIZE*Ntable.Ntheta, nkc);
    }
  }
  if (fdiff2(cache[0], cosmology.random) ||
      fdiff2(cache[1], nuisance.random_photoz_shear) ||
      fdiff2(cache[2], nuisance.random_ia) ||
      fdiff2(cache[3], redshift.random_shear) ||
      fdiff2(cache[4], Ntable.random) ||
      cache[5] != (uint64_t) NSIZE)
  {
    if (nkc < nlnk) {
      // exact nointerp builds on the coarse ln k nodes only - the
      // expensive part - then the house natural cubic spline
      // upsamples every (xi_+/-, pair, angular bin) row onto the
      // unchanged dense ln k grid (spline_coeffs_uniform + Horner at
      // the offsets precomputed in the rebuild block above)
      //
      // the f loop stays serial: every nointerp call runs its own
      // OpenMP-parallel fills inside, so threading it here would
      // only nest parallel regions
      for (int f=0; f<nkc; f++) {
        double** tmp = dlnxi_dlnk_pm_tomo_nointerp(exp(lim[0] + f*dkc));
        for (int p=0; p<2; p++) {
          for (int nz=0; nz<NSIZE; nz++) {
            for (int i=0; i<Ntable.Ntheta; i++) {
              const int q = nz * Ntable.Ntheta + i;
              tabc[p][q][f] = tmp[p][q];
            }
          }
        }
        free(tmp);
      }
      const int nrows = NSIZE*Ntable.Ntheta;
      #pragma omp parallel for collapse(2) schedule(static)
      for (int p=0; p<2; p++) {
        for (int q=0; q<nrows; q++) {
          spline_coeffs_uniform(tabc[p][q], nkc, dkc, cspl[p][q]);
        }
      }
      // Evaluate each row's spline at every fine ln k node, in
      // Horner form. On coarse interval [j, j+1] the cubic is
      //
      //   S(x_j + u) = y_j + b u + c_j u^2 + d u^3,
      //
      // with c_j = S''(x_j)/2 from spline_coeffs_uniform, and two
      // conditions fix the remaining coefficients:
      //
      //   S(x_{j+1}) = y_{j+1} (hit the right node)  -> b
      //   S'' linear from 2 c_j to 2 c_{j+1}         -> d
      //
      // - the same evaluation spline2d_upsample_uniform uses
      // (basics.c). qidx/qdel hold each fine node's coarse interval
      // j and offset u, precomputed once in the rebuild block.
      #pragma omp parallel for collapse(3) schedule(static)
      for (int p=0; p<2; p++) {
        for (int q=0; q<nrows; q++) {
          for (int f=0; f<nlnk; f++) {
            const double* restrict y = tabc[p][q];
            const double* restrict cc = cspl[p][q];
            const int j = qidx[f];
            const double b = (y[j+1] - y[j])/dkc
                             - dkc*(cc[j+1] + 2.0*cc[j])/3.0;
            const double d = (cc[j+1] - cc[j])/(3.0*dkc);
            table[p][q][f] =
                y[j] + qdel[f]*(b + qdel[f]*(cc[j] + qdel[f]*d));
          }
        }
      }
    }
    else {
      // exact build: one nointerp call per dense ln k node (the f
      // loop stays serial - each call parallelizes internally - and
      // each call returns every row at that node)
      for (int f=0; f<nlnk; f++) {
        double** tmp = dlnxi_dlnk_pm_tomo_nointerp(exp(lim[0] + f*lim[2]));
        for (int p=0; p<2; p++) {
          for (int nz=0; nz<NSIZE; nz++) {
            for (int i=0; i<Ntable.Ntheta; i++) {
              const int q = nz * Ntable.Ntheta + i;
              table[p][q][f] = tmp[p][q];
            }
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
    cache[5] = (uint64_t) NSIZE;
  }
  if (nt < 0 || nt > Ntable.Ntheta - 1) {
    log_fatal("error in selecting bin number nt = %d", nt); exit(1); 
  }
  if (ni < 0 || ni > redshift.shear_nbin - 1 || 
      nj < 0 || nj > redshift.shear_nbin - 1) {
    log_fatal("error in selecting bin number (ni,nj) = [%d,%d]",ni,nj); exit(1);
  }
  const int ntomo = N_shear(ni, nj);
  const int q = ntomo*Ntable.Ntheta + nt;
  if (q < 0 || q > NSIZE*Ntable.Ntheta - 1) {
    log_fatal("internal logic error in selecting bin number"); exit(1);
  }
  const double lnk = log(k);
  return (lnk < lim[0] || lnk > lim[1]) ? 0.0 :
         interpol1d((pm>0)?table[0][q]:table[1][q],nlnk,lim[0],lim[1],lim[2],lnk);
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// dlnw_ks/dlnk at one wavenumber, for every source bin and angular bin
// (2011.06469 eq 17):
//
//   dw_ks/dlnk(theta) = sum_l Pl(theta, l) * cmbf(l) * dC_ks(k, l)
//   dlnw_ks/dlnk      = (dw_ks/dlnk) / w_ks(theta)
//
// Pipeline (the same design as dlnxi_dlnk_pm_tomo_nointerp, with the
// w_ks projection in place of xi_pm's):
//   1. read dC_ks/dlnk at this k on the cached dC table's own multipole
//      log-grid (an exact-node read in ln l), so only the ln k direction
//      is interpolated;
//   2. gather those rows onto every integer multipole with the vectorized
//      linear interpolation of limber_fill_interp;
//   3. Legendre-sum against the bin-averaged Pl kernel (the same spin-0
//      x spin-2, gamma_t-type kernel as w_ks_tomo) with each multipole
//      weighted by the CMB filter cmbf(l) = beam_cmb(l) (times the
//      HEALPix pixel window when one is loaded), exactly as w_ks_tomo
//      filters its C_l before summing;
//   4. normalize by w_ks(theta).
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
// Ntable.random (or a tomography-size change)
// rebuilds the static geometry; cmbf refills on cmb.random or
// Ntable.random only. A change of redshift.shear_nbin alone therefore
// reallocates cmbf without refilling it (the body note below): bump
// cmb.random or Ntable.random together with the bin count, or cmbf is
// read with unfilled heap memory. No cosmology key is needed: the
// cosmology enters only through the cached dC and w_ks tables read on
// every call.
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
    log_fatal("Ntable.Ntheta not initialized"); exit(1);
  }
  const int NSIZE = redshift.shear_nbin;
  if (NSIZE <= 0) {
    log_fatal("dlnw_ks requested but redshift.shear_nbin = %d", NSIZE);
    exit(1);
  }
  if (NULL == Pl || NSIZE != NSIZE_alloc || fdiff2(cache[4], Ntable.random))
  {
    if (Pl != NULL) free(Pl);
    Pl = (double**) malloc2d(Ntable.Ntheta, Ntable.LMAX);

    double*** P = (double***) malloc3d(2, Ntable.Ntheta, Ntable.LMAX + 1);
    double** Pmin  = P[0]; double** Pmax  = P[1];

    double xmin[Ntable.Ntheta];
    double xmax[Ntable.Ntheta];
    for (int i=0; i<Ntable.Ntheta; i++)
    { // Cocoa: do not thread (static variables inside set_bin_average
      // are initialized on first call)
      bin_avg r = set_bin_average(i, 0);
      xmin[i] = r.xmin;
      xmax[i] = r.xmax;
    }
    #pragma omp parallel for collapse(2) schedule(static)
    for (int i=0; i<Ntable.Ntheta; i++) {
      for (int l=0; l<(Ntable.LMAX+1); l++) {
        bin_avg r  = set_bin_average(i, l);
        Pmin[i][l] = r.Pmin;
        Pmax[i][l] = r.Pmax;
      }
    }
    for (int i=0; i<Ntable.Ntheta; i++) {
      for (int l=0; l<lmin; l++) {
        Pl[i][l] = 0.0;
      }
    }
    // the same bin-averaged spin-0 x spin-2 kernel as w_ks_tomo (see the
    // w_gammat kernel documentation for the derivation)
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

    if (cmbf != NULL) free(cmbf);
    cmbf = (double*) malloc1d(Ntable.LMAX);

    if (ln_ell != NULL) free(ln_ell);
    ln_ell = (double*) malloc1d(Ntable.LMAX);
    ln_ell[0] = 0.0; // unused (the sums start at lmin = 1)
    for (int l=1; l<Ntable.LMAX; l++) {
      ln_ell[l] = log((double) l);
    }
    // per-call work arrays whose sizes only change with Ntable or the
    // tomography: allocated once here, overwritten on every call
    if (dCgrid != NULL) free(dCgrid);
    dCgrid = (double**) malloc2d(NSIZE, Ntable.N_ell[NODES_DENSE]);
    zero2d(dCgrid, NSIZE, Ntable.N_ell[NODES_DENSE]);
    if (cx != NULL) free(cx);
    cx = (double**) malloc2d(NSIZE, Ntable.LMAX);
    zero2d(cx, NSIZE, Ntable.LMAX);
    NSIZE_alloc = NSIZE;
    cache[4] = Ntable.random;
  }
  // CMB filter, exactly as w_ks_tomo builds it. cache[6] tracks Ntable
  // separately from the geometry block above, so a reallocation caused
  // by an Ntable change also refills the filter. A reallocation caused
  // only by a change of redshift.shear_nbin (NSIZE != NSIZE_alloc) does
  // not: cmbf is then left unfilled.
  if (fdiff2(cache[5], cmb.random) || fdiff2(cache[6], Ntable.random)) {
    #pragma omp parallel for schedule(static)
    for (int l=0; l<Ntable.LMAX; l++) {
      double f = beam_cmb(l);
      if (cmb.healpixwin_ncls > 0) {
        f *= w_pixel(l);
      }
      cmbf[l] = f;
    }
    cache[5] = cmb.random;
    cache[6] = Ntable.random;
  }
  double* ans = (double*) calloc1d(NSIZE*Ntable.Ntheta);
  const double lnk = log(k);
  if (lnk > log(Ntable.dCX_dlnk_k[RANGE_MIN]) && lnk < log(Ntable.dCX_dlnk_k[RANGE_MAX])) {
    // build (or reuse) the cached dC table single-threaded before the
    // parallel loops below read it
    (void) dC_ks_dlnk_tomo_limber(k, (double) limits.LMIN_tab, 0);
    // dC_ks/dlnk at this k on the dC table's own multipole log-grid.
    // la/ldx must reproduce the dC table's ln l grid (lim[0], lim[2])
    // exactly: the exact-node read here, and limber_fill_interp's
    // inverse map below, rely on the two grids being the same
    const int nell = Ntable.N_ell[NODES_DENSE];
    const double la = 0.0; // ln(l = 1): the dC table's multipole grid start
    const double ldx = (log(Ntable.LMAX + 1.) - la)/((double) nell - 1.);
    // the same fixed-weight two-row blend as the ss fill above, on
    // the dCks_ struct (one weight tk for every (bin, ell) entry)
    const double rk = (log(k) - dCks_.lim[3])/dCks_.lim[5];
    int fk = (int) rk;
    if (fk > dCks_.nlnk - 2) { // 1-ulp division overshoot near kmax
      fk = dCks_.nlnk - 2;
    }
    const double tk = rk - fk;
    // SIMDe-vectorized fixed-weight blend (limber_krow_blend), one
    // plane per source bin
    #pragma omp parallel for schedule(static)
    for (int nz=0; nz<NSIZE; nz++) {
      const double* r0[1] = {dCks_.tab[nz][fk]};
      const double* r1[1] = {dCks_.tab[nz][fk+1]};
      double* out1[1] = {dCgrid[nz]};
      limber_krow_blend(1, r0, r1, out1, tk, nell);
    }
    // gather onto every integer multipole (vectorized linear interpolation)
    #pragma omp parallel for schedule(static)
    for (int nz=0; nz<NSIZE; nz++) {
      const double* tab1[1] = {dCgrid[nz]};
      double* out1[1] = {cx[nz]};
      limber_fill_interp(1, tab1, out1, lmin, Ntable.LMAX, ln_ell,
                         la, 1.0/ldx, nell);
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
        const int q = nz * Ntable.Ntheta + i;
        // double guard, as in the dlnC fill (cosmo2D.c): a ~0
        // derivative stays 0 without reading w_ks, and a ~0 w_ks
        // denominator maps to 0, so the ratio never blows up where
        // the signal vanishes (w_ks_tomo's last argument is the
        // limber flag, 1 = Limber)
        const double dwksdlnk = ans[q];
        if (fabs(ans[q]) > 1.e-50) {
          const double wks = w_ks_tomo(i, nz, 1);
          ans[q] = (fabs(wks) > 1.e-50) ? dwksdlnk/wks : 0.0;
        }
      }
    }
  }
  return ans;
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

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
// and a k outside the grid returns 0. Each nointerp call returns every
// bin at one k; the fill calls it once per coarse ln k node and
// upsamples with a natural cubic spline when the coarse grid is active
// (as in dlnxi_dlnk_pm_tomo above), once per dense node otherwise. The
// two end nodes lie on the edges of the nointerp's open k interval,
// where it returns zeros.
//
// Cache invalidation:
// recomputes when any of these change:
//   cosmology.random, nuisance.random_photoz_shear, nuisance.random_ia,
//   redshift.random_shear, Ntable.random, cmb.random
// (cmb.random is a key here, unlike the Fourier-space dC tables, because
// the CMB beam enters the w_ks projection; allocation and grid limits
// rebuild on Ntable.random, or on a change of redshift.shear_nbin,
// which also forces a refill).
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
  // lim = ln k grid: (min, max, step)
  static double lim[3];
  static int nlnk;
  static int nkc = 0;     // used coarse ln k count (= nlnk when exact)
  static double dkc = 0.; // coarse grid spacing in ln k
  static int* qidx = NULL;      // fine node -> coarse interval (uniform
  static double* qdel = NULL;   //   grids: precomputed, no search)
  static double** tabc = NULL;  // coarse dlnw values
  static double** cspl = NULL;  // natural-cubic-spline c coefficients
  const int NSIZE = redshift.shear_nbin;
  if (0 == Ntable.Ntheta) {
    log_fatal("Ntable.Ntheta not initialized"); exit(1);
  }
  // one row per source bin: cache[6] holds the bin count of the tables
  if (NULL == table ||
      fdiff2(cache[4], Ntable.random) ||
      cache[6] != (uint64_t) NSIZE) {
    nlnk = Ntable.dCX_dlnk_nlnk[NODES_DENSE];
    lim[0] = log(Ntable.dCX_dlnk_k[RANGE_MIN]);
    lim[1] = log(Ntable.dCX_dlnk_k[RANGE_MAX]);
    lim[2] = (lim[1] - lim[0]) / ((double) nlnk - 1.);
    if (table != NULL) free(table);
    table = (double**) malloc2d(NSIZE*Ntable.Ntheta, nlnk);

    // Coarse-grid workspace: allocations live here, in the Ntable
    // rebuild block; the per-cosmology refill only fills. Unlike the
    // dC tables (whose nodes are cheap), every ln k node of this
    // cache costs one full dlnw nointerp build - the expensive-node case
    // the coarse-exact + cubic-upsample pattern exists for. The same
    // scale-cut k knob gates both grids
    // (Ntable.dCX_dlnk_nlnk[NODES_COARSE]; 0 or out of range = exact;
    // > 3 because a natural cubic spline needs 4 nodes).
    if (qidx != NULL) { free(qidx); qidx = NULL; }
    if (qdel != NULL) { free(qdel); qdel = NULL; }
    if (tabc != NULL) { free(tabc); tabc = NULL; }
    if (cspl != NULL) { free(cspl); cspl = NULL; }
    const int nk_int = Ntable.dCX_dlnk_nlnk[NODES_COARSE];
    nkc = (nk_int > 3 && nk_int < nlnk) ? nk_int : nlnk;
    dkc = (lim[1] - lim[0]) / ((double) nkc - 1.0);
    if (nkc < nlnk) {
      qidx = (int*) malloc(sizeof(int)*nlnk);
      qdel = (double*) malloc1d(nlnk);
      for (int f=0; f<nlnk; f++) {
        // fine node f -> its coarse interval and offset: both grids
        // are uniform in ln k with shared endpoints, so the map is
        // arithmetic and a cast, clamped onto the last interval
        // against a 1-ulp division overshoot near the top endpoint
        const double r = (double) f * lim[2] / dkc;
        int j = (int) r;
        if (j > nkc - 2) {
          j = nkc - 2;
        }
        qidx[f] = j;
        qdel[f] = (r - j) * dkc;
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
      // as in dlnxi_dlnk_pm_tomo above (serial f loop for the same
      // nesting reason: each nointerp call parallelizes internally)
      for (int f=0; f<nkc; f++) {
        double* tmp = dlnw_ks_dlnk_tomo_nointerp(exp(lim[0] + f*dkc));
        for (int nz=0; nz<NSIZE; nz++) {
          for (int i=0; i<Ntable.Ntheta; i++) {
            const int q = nz * Ntable.Ntheta + i;
            tabc[q][f] = tmp[q];
          }
        }
        free(tmp);
      }
      const int nrows = NSIZE*Ntable.Ntheta;
      #pragma omp parallel for schedule(static)
      for (int q=0; q<nrows; q++) {
        spline_coeffs_uniform(tabc[q], nkc, dkc, cspl[q]);
      }
      // same Horner spline evaluation as dlnxi_dlnk_pm_tomo above
      // (b hits the right node, d makes S'' linear; qidx/qdel are
      // the precomputed interval and offset of each fine node)
      #pragma omp parallel for collapse(2) schedule(static)
      for (int q=0; q<nrows; q++) {
        for (int f=0; f<nlnk; f++) {
          const double* restrict y = tabc[q];
          const double* restrict cc = cspl[q];
          const int j = qidx[f];
          const double b = (y[j+1] - y[j])/dkc
                           - dkc*(cc[j+1] + 2.0*cc[j])/3.0;
          const double d = (cc[j+1] - cc[j])/(3.0*dkc);
          table[q][f] = y[j] + qdel[f]*(b + qdel[f]*(cc[j] + qdel[f]*d));
        }
      }
    }
    else {
      // exact build: one nointerp call per dense ln k node, as in
      // dlnxi_dlnk_pm_tomo above
      for (int f=0; f<nlnk; f++) {
        double* tmp = dlnw_ks_dlnk_tomo_nointerp(exp(lim[0] + f*lim[2]));
        for (int nz=0; nz<NSIZE; nz++) {
          for (int i=0; i<Ntable.Ntheta; i++) {
            const int q = nz * Ntable.Ntheta + i;
            table[q][f] = tmp[q];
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
    log_fatal("error in selecting bin number nt = %d", nt); exit(1);
  }
  if (ni < 0 || ni > redshift.shear_nbin - 1) {
    log_fatal("error in selecting bin number ni = %d", ni); exit(1);
  }
  const int q = ni*Ntable.Ntheta + nt;
  if (q < 0 || q > NSIZE*Ntable.Ntheta - 1) {
    log_fatal("internal logic error in selecting bin number"); exit(1);
  }
  const double lnk = log(k);
  return (lnk < lim[0] || lnk > lim[1]) ? 0.0 :
         interpol1d(table[q], nlnk, lim[0], lim[1], lim[2], lnk);
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// physical mode cut-off (R = response function): REAL SPACE
// find kk such that RF \equiv \int_{-\infty}^{ln(kk)} dlnk |dlnXdlnk| = alpha
// (RF is normalized by its kk -> infty value, so RF runs from 0 to 1;
// alpha = the kept response fraction. The functions below tabulate
// RF(kmax, theta) on a kmax grid - the root-find for kk happens
// downstream. See the file preamble.)
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// RF of xi_pm over kmax, exact from the tabulated response.
//
// RF(kmax) is the fraction of the total absolute log response below
// kmax,
//
//   RF(kmax) = int_(-inf)^(ln kmax) |dlnX/dlnk| dlnk
//            / int_(-inf)^(+inf)    |dlnX/dlnk| dlnk,
//
// and the response it integrates is the dlnxi_dlnk_pm_tomo cache:
// a table on the uniform Ntable.dCX_dlnk grid in ln k, read by
// linear interpolation and exactly zero outside the grid. The
// integrand is therefore piecewise linear, and both integrals are
// closed form (see scuts_abs_lin_full/_part above): no quadrature
// rule, no error.
//
// Per (xi_+/xi_-, pair, angular bin) row:
//
//   sample the response at the grid's own ln k nodes
//     -> cumulative sum of the per-interval |v| integrals
//        (trapezoids, sign-crossing triangles)
//     -> denominator = the full cumulative
//     -> every requested kmax = prefix + the cut last piece,
//        found by one division and a cast (uniform grid, no search)
//
// No vanishing-denominator guard: the xi_+/- responses mix the EE
// rows into every entry, so the full cumulative is positive whenever
// the tabulated response is not identically zero.
//
// Cache invalidation:
// none (stateless); each call first builds (or reuses) the cached
// dlnxi table with one single-threaded read, and the parallel rows
// then sample it read-only.
//
// Parameters:
//   lnkmaxx - ln kmax values (length nkmax), k in (Mpc/h)^-1
//   nkmax   - number of ln kmax values
//   NSIZE   - number of tomo shear power spectra
//   table   - output [2][NSIZE][nkmax][Ntheta]: xi+ and xi-
//
// Returns:
//   void (table filled for every kmax and angular bin)
// ---------------------------------------------------------------------------
void RF_xi_tomo_limber_work(
    const double* lnkmaxx, // ln kmax values (length nkmax), k in (Mpc/h)^-1
    const int nkmax,       // number of ln kmax values
    const int NSIZE,       // number of tomo shear power spectra
    double**** table       // output [2][NSIZE][nkmax][Ntheta]: xi+ and xi-
  )
{
  if (nkmax <= 0) {
    log_fatal("nkmax = %d must be positive", nkmax);
    exit(1);
  }
  if (0 == Ntable.Ntheta) {
    log_fatal("Ntable.Ntheta not initialized"); exit(1);
  }
  const int nlnk = Ntable.dCX_dlnk_nlnk[NODES_DENSE];
  const double lnk0 = log(Ntable.dCX_dlnk_k[RANGE_MIN]);
  const double dx = (log(Ntable.dCX_dlnk_k[RANGE_MAX]) - lnk0)
                    / ((double) nlnk - 1.0);
  const double lnk1 = lnk0 + (nlnk - 1)*dx;
  double* kv = (double*) malloc1d(nlnk); // the grid's own k nodes
  for (int f = 0; f < nlnk; f++) {
    kv[f] = exp(lnk0 + f*dx);
  }
  // build the k-cached dlnxi table single-threaded before the parallel
  // region below reads it
  (void) dlnxi_dlnk_pm_tomo(1.0, 1, 0, Z1(0), Z2(0));
  #pragma omp parallel
  {
    double* prof = (double*) malloc1d(nlnk); // one row's response
    double* cum  = (double*) malloc1d(nlnk); // its running integral
    #pragma omp for collapse(3) schedule(static)
    for (int sp = 0; sp < 2; sp++) {       // 0 = xi_+, 1 = xi_-
      for (int nz = 0; nz < NSIZE; nz++) {
        for (int nt = 0; nt < Ntable.Ntheta; nt++) {
          const int Z1NZ = Z1(nz);
          const int Z2NZ = Z2(nz);
          const int pm = 1 - sp; // the lookup's flag: 1 = xi_+
          for (int f = 0; f < nlnk; f++) {
            prof[f] = dlnxi_dlnk_pm_tomo(kv[f], pm, nt, Z1NZ, Z2NZ);
          }
          cum[0] = 0.0;
          for (int f = 1; f < nlnk; f++) {
            cum[f] = cum[f-1] + scuts_abs_lin_full(prof[f-1], prof[f], dx);
          }
          const double dden = cum[nlnk-1];
          for (int m = 0; m < nkmax; m++) {
            const double L = lnkmaxx[m];
            double num;
            if (L <= lnk0) {
              num = 0.0;
            }
            else if (L >= lnk1) {
              num = dden;
            }
            else {
              const double r = (L - lnk0)/dx;
              int j = (int) r; // interval's left node (uniform grid)
              if (j > nlnk - 2) { // 1-ulp division overshoot near lnk1
                j = nlnk - 2;
              }
              num = cum[j] +
                    scuts_abs_lin_part(prof[j], prof[j+1], dx, (r - j)*dx);
            }
            table[sp][nz][m][nt] = num/dden;
          }
        }
      }
    }
    free(prof);
    free(cum);
  } // end of the parallel region
  free(kv);
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// RF of w_ks over kmax, exact from the tabulated response.
//
// RF(kmax) is the fraction of the total absolute log response below
// kmax,
//
//   RF(kmax) = int_(-inf)^(ln kmax) |dlnX/dlnk| dlnk
//            / int_(-inf)^(+inf)    |dlnX/dlnk| dlnk,
//
// and the response it integrates is the dlnw_ks_dlnk_tomo cache:
// a table on the uniform Ntable.dCX_dlnk grid in ln k, read by
// linear interpolation and exactly zero outside the grid. The
// integrand is therefore piecewise linear, and both integrals are
// closed form (see scuts_abs_lin_full/_part above): no quadrature
// rule, no error.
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
// No vanishing-denominator guard: w_ks has no identically-zero rows
// (there is no BB analog here), so the full cumulative is positive
// whenever the tabulated response is not identically zero.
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
//   table   - output [NSIZE][nkmax][Ntheta]
//
// Returns:
//   void (table filled for every kmax and angular bin)
// ---------------------------------------------------------------------------
void RF_w_ks_tomo_limber_work(
    const double* lnkmaxx, // ln kmax values (length nkmax), k in (Mpc/h)^-1
    const int nkmax,       // number of ln kmax values
    const int NSIZE,       // number of source tomographic bins (= shear_nbin)
    double*** table        // output [NSIZE][nkmax][Ntheta]
  )
{
  if (nkmax <= 0) {
    log_fatal("nkmax = %d must be positive", nkmax);
    exit(1);
  }
  if (0 == Ntable.Ntheta) {
    log_fatal("Ntable.Ntheta not initialized"); exit(1);
  }
  const int nlnk = Ntable.dCX_dlnk_nlnk[NODES_DENSE];
  const double lnk0 = log(Ntable.dCX_dlnk_k[RANGE_MIN]);
  const double dx = (log(Ntable.dCX_dlnk_k[RANGE_MAX]) - lnk0)
                    / ((double) nlnk - 1.0);
  const double lnk1 = lnk0 + (nlnk - 1)*dx;
  double* kv = (double*) malloc1d(nlnk); // the grid's own k nodes
  for (int f = 0; f < nlnk; f++) {
    kv[f] = exp(lnk0 + f*dx);
  }
  // build the k-cached dlnw_ks table single-threaded before the
  // parallel region below reads it
  (void) dlnw_ks_dlnk_tomo(1.0, 0, 0);
  #pragma omp parallel
  {
    double* prof = (double*) malloc1d(nlnk); // one row's response
    double* cum  = (double*) malloc1d(nlnk); // its running integral
    #pragma omp for collapse(2) schedule(static)
    for (int nz = 0; nz < NSIZE; nz++) {
      for (int nt = 0; nt < Ntable.Ntheta; nt++) {
        for (int f = 0; f < nlnk; f++) {
          prof[f] = dlnw_ks_dlnk_tomo(kv[f], nt, nz);
        }
        cum[0] = 0.0;
        for (int f = 1; f < nlnk; f++) {
          cum[f] = cum[f-1] + scuts_abs_lin_full(prof[f-1], prof[f], dx);
        }
        const double dden = cum[nlnk-1];
        for (int m = 0; m < nkmax; m++) {
          const double L = lnkmaxx[m];
          double num;
          if (L <= lnk0) {
            num = 0.0;
          }
          else if (L >= lnk1) {
            num = dden;
          }
          else {
            const double r = (L - lnk0)/dx;
            int j = (int) r; // interval's left node (uniform grid)
            if (j > nlnk - 2) { // 1-ulp division overshoot near lnk1
              j = nlnk - 2;
            }
            num = cum[j] +
                  scuts_abs_lin_part(prof[j], prof[j+1], dx, (r - j)*dx);
          }
          table[nz][m][nt] = num/dden;
        }
      }
    }
    free(prof);
    free(cum);
  } // end of the parallel region
  free(kv);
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
// UV-FRACTION SCALE CUT: FOURIER C_gg (arXiv:2603.13031)
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// The UV-fraction scale cut of arXiv:2603.13031 (which follows DeRose
// et al. 2025), a second criterion beside the response function of
// Doux et al. (arXiv:2011.06469) above. The two must not be confused:
// the response function integrates |dlnX/dlnk| at a fixed kmax, in
// Limber only, while here the spectrum itself is split,
//
//   C_l = C_l^IR + C_l^UV,
//
// where C_l^IR is computed with the 3D power spectrum multiplied by a
// step that keeps k <= kmax/D(z), and C_l^UV is the rest. D is the
// linear growth factor, normalized to D(0) = 1, and kmax is quoted at
// z = 0 in h/Mpc, so the cut grows with redshift as 1/D(z). The 1/D
// scaling is the adopted prescription for where nonlinearity sets in -
// a modeling choice motivated by the growth of structure, not a derived
// property of the nonlinear scale.
//
// A band power is kept while its UV part is a small fraction alpha of
// the signal,
//
//   |C_l^UV| / (|C_l^UV| + |C_l^IR|) < alpha,
//
// with alpha = 0.05 as the paper's baseline (0.01 as the tighter
// choice).
//
// Every gg engine implements the same split through the k window of
// cosmo2D.c (gg_kwin) - Limber, FKEM and the low-rank non-Limber path -
// so a thin bin's radial modes, which Limber misses, count toward its
// UV part. The radial realization of the threshold differs by engine,
// though: the Limber sums apply each line-of-sight node's own
// kmax/D(a), while the non-Limber sums - and the Limber terms that must
// cancel them at high l - use one pivot threshold per bin or pair,
// kmax/D at the bin's mean redshift. The gg_kwin contract in cosmo2D.c
// explains why.
//
// One term needs care beyond the step: the one-loop white-noise
// constant that the sigma4 subtractions introduce, which the low-rank
// engine restores through its Limber splice. Under the window its IR
// part must be projected with the same finite-k kernel as the rest of
// the low-rank IR spectrum (C_gg_kwindow_white_noise_ells, cosmo2D.c).
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// The Fourier gg spectra of one evaluation - the autos and, when cross
// pairs are installed, the pairs - with or without the k window. It
// runs the same calls as the data-vector assembly (Limber with
// adopt_limber_gg = 1, the non-Limber engine otherwise; the autos first,
// because they hand the pairs their non-Limber corrections), so with
// kmax <= 0 it returns the data vector's own spectra.
//
// A windowed run with the low-rank engine and one-loop galaxies does
// two things more (see C_gg_kwindow_white_noise_ells in cosmo2D.c):
// the IR part receives the finite-k correction of the spliced
// white-noise constant, and the UV part is computed as full - IR, so
// IR + UV = full stays exact.
//
// Parameters:
//   kmax    - the cut at z = 0 in h/Mpc; kmax <= 0 = no window
//   keep_ir - 1 = the IR part (k <= kmax/D(z)), 0 = the UV part
//   ells    - band centers (length nell)
//   nell    - number of band centers
//   out     - output autos [clustering_Npowerspectra][nell]
//   outx    - output pairs [gg_cross_npairs][nell]; NULL without pairs
// ---------------------------------------------------------------------------
void C_gg_kwindow_tomo_ells(
    const double kmax,
    const int keep_ir,
    const double* ells,
    const int nell,
    double** out,
    double** outx
  )
{
  const int NSIZE  = tomo.clustering_Npowerspectra;
  const int npairs = get_gg_cross_npairs();
  if (npairs > 0 && NULL == outx) {
    log_fatal("C_gg_kwindow_tomo_ells: %d cross pairs and no output", npairs);
    exit(1);
  }
  const int lowrank = (0 == like.adopt_limber[LIMBER_GG] &&
                       1 == get_use_lowrank_DD_GG());
  if (kmax > 0.0 && 0 == keep_ir && 1 == lowrank) {
    // The low-rank IR part receives the white-noise correction below
    // (C_gg_kwindow_white_noise_ells). A UV run with the plain UV
    // window would not see that correction, and IR + UV would miss the
    // full spectra by it. Computing UV = full - IR instead hands the UV
    // part the opposite shift by construction, so the split stays an
    // exact partition; the price is a second engine run (one without the
    // window for the full spectra, one windowed for the IR parts).
    double** ia = (double**) malloc2d(NSIZE, nell);
    double** ix = (npairs > 0) ? (double**) malloc2d(npairs, nell) : NULL;
    C_gg_kwindow_tomo_ells(-1.0, 1, ells, nell, out, outx);
    C_gg_kwindow_tomo_ells(kmax, 1, ells, nell, ia, ix);
    for (int s=0; s<NSIZE; s++) {
      for (int i=0; i<nell; i++) {
        out[s][i] -= ia[s][i];
      }
    }
    for (int n=0; n<npairs; n++) {
      for (int i=0; i<nell; i++) {
        outx[n][i] -= ix[n][i];
      }
    }
    free(ia);
    if (ix != NULL) {
      free(ix);
    }
    return;
  }
  if (kmax > 0.0) {
    set_gg_kwindow(kmax, keep_ir);
  }
  if (1 == like.adopt_limber[LIMBER_GG]) {
    C_gg_tomo_limber_nointerp_ells(ells, nell, NSIZE, out);
  }
  else {
    C_gg_tomo_ells(ells, nell, NSIZE, out);
  }
  if (npairs > 0) {
    C_gg_cross_tomo_ells(ells, nell, outx);
  }
  if (kmax > 0.0 && 1 == lowrank) {
    // The low-rank splice restores the one-loop white-noise constant
    // through its Limber terms, whose node step keeps a different IR
    // fraction of it than the finite-k FFTLog step keeps of the raw
    // sum's matching plateau. Replace the constant's Limber-step IR
    // projection by the finite-k one (see the function's header in
    // cosmo2D.c). Only the IR branch reaches this point: the UV branch
    // returned above with full - IR.
    C_gg_kwindow_white_noise_ells(ells, nell, out, outx);
  }
  unset_gg_kwindow();
}

// ---------------------------------------------------------------------------
// The UV-fraction scale cuts of every Fourier gg spectrum on a grid
// of kmax (the criterion of arXiv:2603.13031, derived above): per band
// power the fraction of signal from modes above the cut kmax/D(z),
//
//   uvfrac = |C_l^UV| / (|C_l^UV| + |C_l^IR|),
//
// and the bands each kmax keeps, uvfrac < alpha.
//
// C_l^IR and C_l^UV are signed, already-projected spectra: the absolute
// values are taken after the projection integrals, so cancellations
// inside either sector have already happened (C_l^IR = 1 with
// C_l^UV = -1 gives a zero total spectrum and a UV fraction of 1/2).
// For the same reason a zero denominator means both sectors vanish; a
// zero total alone does not imply it. The fractions diagnose the model
// at its evaluated cosmology and nuisances - they bound neither
// arbitrary omitted contributions nor derivatives of terms whose
// fiducial value is zero. Downstream analyses use them to decide which
// data and covariance rows enter a likelihood; the selected rows are
// then fixed, and the full theory is evaluated on them with no window.
//
// Spectra are numbered s = 0 .. NSIZE - 1 for the autos and NSIZE + n
// for cross pair n: the order of the gg and gg-cross blocks of the data
// vector, so row s of the outputs lines up with spectrum s there.
//
// Per spectrum and kmax, the band powers kept are a prefix in l: every
// band up to (not including) the first one whose UV fraction reaches
// alpha. A later band that dips back below alpha stays cut, as the
// paper enforces for its angular bins.
//
// The cut must also tighten when kmax decreases. A ratio of |C_l^UV|
// can be non-monotonic in kmax where a spectrum changes sign (the
// cross pairs, the RSD terms), so each prefix is shortened to the one
// of the next larger kmax whenever it is longer: the conservative fix.
//
// Cost: one evaluation of the gg engines for the full spectra plus one
// per kmax (each windowed evaluation reruns the engine). UV = full - IR
// is exact, the window being a partition of the power spectrum. With
// the low-rank engine each IR part already carries the white-noise
// correction of C_gg_kwindow_white_noise_ells, so the UV fractions
// split the one-loop constant with the same finite-k kernel as the
// rest of the spectrum.
//
// Validation: nkmax > 0 with kmax > 0 strictly ascending, 0 < alpha
// < 1, ells strictly ascending; violations are fatal.
//
// Parameters:
//   kmax   - the cuts at z = 0 in h/Mpc, ascending (length nkmax)
//   nkmax  - number of cuts
//   alpha  - the UV fraction allowed (0.05 in the paper's baseline)
//   ells   - band centers, ascending (length nell)
//   nell   - number of band centers
//   full   - output [NSIZE + npairs][nell], the full spectra
//   ir     - output [nkmax][NSIZE + npairs][nell], the IR parts
//   uvfrac - output [nkmax][NSIZE + npairs][nell], the UV fractions
//   nkeep  - output [nkmax][NSIZE + npairs], bands kept (a prefix)
// ---------------------------------------------------------------------------
void gg_scale_cuts_tomo_ells_work(
    const double* kmax,
    const int nkmax,
    const double alpha,
    const double* ells,
    const int nell,
    double** full,
    double*** ir,
    double*** uvfrac,
    int** nkeep
  )
{
  if (nkmax < 1) {
    log_fatal("gg_scale_cuts_tomo_ells_work: no kmax");
    exit(1);
  }
  for (int m=0; m<nkmax; m++) {
    if (!(kmax[m] > 0.0) ||
        (m > 0 &&
         !(kmax[m] > kmax[m-1]))) {
      log_fatal("gg_scale_cuts_tomo_ells_work: kmax must be positive "
                "and strictly ascending (kmax[%d] = %e)", m, kmax[m]);
      exit(1);
    }
  }
  if (!(alpha > 0.0 && alpha < 1.0)) {
    log_fatal("gg_scale_cuts_tomo_ells_work: alpha = %e not in (0, 1)",
              alpha);
    exit(1);
  }
  for (int i=1; i<nell; i++) {
    if (!(ells[i] > ells[i-1])) {
      log_fatal("gg_scale_cuts_tomo_ells_work: band centers must be "
                "strictly ascending");
      exit(1);
    }
  }
  const int NSIZE  = tomo.clustering_Npowerspectra;
  const int npairs = get_gg_cross_npairs();
  const int NSPEC  = NSIZE + npairs;

  // the autos and pairs of one evaluation, filled by the driver, then
  // copied into the stacked rows of the outputs
  double** ca = (double**) malloc2d(NSIZE, nell);
  double** cx = (npairs > 0) ? (double**) malloc2d(npairs, nell) : NULL;

  C_gg_kwindow_tomo_ells(-1.0, 1, ells, nell, ca, cx);
  for (int s=0; s<NSPEC; s++) {
    for (int i=0; i<nell; i++) {
      full[s][i] = (s < NSIZE) ? ca[s][i] : cx[s - NSIZE][i];
    }
  }
  for (int m=0; m<nkmax; m++) {
    C_gg_kwindow_tomo_ells(kmax[m], 1, ells, nell, ca, cx);
    for (int s=0; s<NSPEC; s++) {
      for (int i=0; i<nell; i++) {
        const double cir = (s < NSIZE) ? ca[s][i] : cx[s - NSIZE][i];
        const double cuv = full[s][i] - cir;
        const double den = fabs(cuv) + fabs(cir);
        ir[m][s][i] = cir;
        // den = 0 means both sectors vanish (see the header): a band
        // with no signal at all has nothing to contaminate
        uvfrac[m][s][i] = (den > 0.0) ? fabs(cuv)/den : 0.0;
      }
    }
  }
  free(ca);
  if (cx != NULL) {
    free(cx);
  }

  // the prefix of each spectrum, then the conservative monotonic fix
  // from the largest kmax down
  for (int m=0; m<nkmax; m++) {
    for (int s=0; s<NSPEC; s++) {
      int n = 0;
      while (n < nell && uvfrac[m][s][n] < alpha) {
        n++;
      }
      nkeep[m][s] = n;
    }
  }
  for (int m=nkmax-2; m>=0; m--) {
    for (int s=0; s<NSPEC; s++) {
      if (nkeep[m][s] > nkeep[m+1][s]) {
        nkeep[m][s] = nkeep[m+1][s];
      }
    }
  }
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// UV-FRACTION SCALE CUT: FOURIER C_ss AND C_gs (arXiv:2603.13031)
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// The cut of the Fourier gg section above, applied to cosmic shear C_ss
// and galaxy-galaxy lensing C_gs: the same split C_l = C_l^IR + C_l^UV by
// a step on the 3D power spectrum at kmax/D(z) - D the linear growth
// factor normalized to D(0) = 1, kmax quoted at z = 0 in h/Mpc, as in
// the gg section - and the same criterion
//
//   |C_l^UV| / (|C_l^UV| + |C_l^IR|) < alpha,
//
// and the same window of cosmo2D.c (gg_kwin; the gg_ prefix of its names
// is historical). The criterion matters most for shear: the lensing
// efficiency spans the whole line of sight from the observer to the
// source, so one multipole l collects 3D modes k = (l + 1/2)/chi from a
// decade or more of wavenumbers, and a sharp cut in k never maps onto a
// sharp cut in l. GGL sits between gg and ss: one narrow lens kernel, one
// broad lensing kernel.
//
// Where each engine applies the step:
//
//   C_ss (Limber only; the core has no non-Limber shear engine) - per
//     line-of-sight node, at the node's own kmax/D(a), on P_delta and,
//     under TATT, on the one-loop IA kernels. Under NLA the GG, GI and II
//     terms all multiply P_delta at the node's k, so one step splits them
//     coherently.
//
//   C_gs, Limber (adopt_limber_gs = 1) - per node, at the node's own
//     kmax/D(a), on every spectrum of the integrand (P_delta, the TATT
//     and one-loop bias kernels).
//
//   C_gs, FKEM (adopt_limber_gs = 0) - the Limber value at the band
//     centers keeps the per-node step; the final sum over the FFTLog
//     wavenumbers, and the Limber terms that must cancel it at high l,
//     use one threshold per pair, kmax/D at the lens bin's mean redshift
//     (the redshift of the engine's own pivot).
//
// No white-noise correction exists for these probes (the one-loop gs
// kernels carry no sigma4 constant, ss has none) and neither has a
// low-rank engine, so UV = full - IR is exact by the window being a
// partition. Running the cut never changes the engine the likelihood
// selected. The BB part of shear is not cut: the data vector carries EE
// only, and the NLA BB spectrum vanishes identically (a BB criterion
// under TATT is outside the scope of these drivers).
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// The Fourier cosmic-shear EE spectra of every source pair with or
// without the k window. It runs the call of the data-vector assembly
// (C_ss_tomo_limber_nointerp_ells, Limber), so with kmax <= 0 it returns
// the data vector's own spectra, before the shear calibration and the
// mask. The BB output of the engine goes into scratch and is discarded.
//
// Parameters:
//   kmax    - the cut at z = 0 in h/Mpc; kmax <= 0 = no window
//   keep_ir - 1 = the IR part (k <= kmax/D(z)), 0 = the UV part
//   ells    - band centers (length nell)
//   nell    - number of band centers
//   out_EE  - output [shear_Npowerspectra][nell], row s = the source pair
//             (Z1(s), Z2(s))
// ---------------------------------------------------------------------------
void C_ss_kwindow_tomo_ells(
    const double kmax,
    const int keep_ir,
    const double* ells,
    const int nell,
    double** out_EE
  )
{
  const int NSIZE = tomo.shear_Npowerspectra;
  if (NSIZE <= 0) {
    log_fatal("C_ss_kwindow_tomo_ells: shear_Npowerspectra = %d", NSIZE);
    exit(1);
  }
  double** out_BB = (double**) malloc2d(NSIZE, nell);
  if (kmax > 0.0) {
    set_gg_kwindow(kmax, keep_ir);
  }
  C_ss_tomo_limber_nointerp_ells(ells, nell, NSIZE, out_EE, out_BB);
  unset_gg_kwindow();
  free(out_BB);
}

// ---------------------------------------------------------------------------
// The Fourier galaxy-galaxy lensing spectra of every ggl pair with or
// without the k window, along the engine the likelihood selected
// (like.adopt_limber[LIMBER_GS]: Limber at every band center, or FKEM
// below LMAX_NOLIMBER), with the calls of the data-vector assembly. With
// kmax <= 0 it returns the data vector's own spectra, before the shear
// calibration and the mask.
//
// Parameters:
//   kmax    - the cut at z = 0 in h/Mpc; kmax <= 0 = no window
//   keep_ir - 1 = the IR part (k <= kmax/D(z)), 0 = the UV part
//   ells    - band centers (length nell)
//   nell    - number of band centers
//   out     - output [ggl_Npowerspectra][nell], row s = the ggl pair
//             (ZL(s), ZS(s)) the project keeps after init_ggl_exclude
// ---------------------------------------------------------------------------
void C_gs_kwindow_tomo_ells(
    const double kmax,
    const int keep_ir,
    const double* ells,
    const int nell,
    double** out
  )
{
  const int NSIZE = tomo.ggl_Npowerspectra;
  if (NSIZE <= 0) {
    log_fatal("C_gs_kwindow_tomo_ells: ggl_Npowerspectra = %d", NSIZE);
    exit(1);
  }
  if (kmax > 0.0) {
    set_gg_kwindow(kmax, keep_ir);
  }
  if (1 == like.adopt_limber[LIMBER_GS]) {
    C_gs_tomo_limber_nointerp_ells(ells, nell, NSIZE, out);
  }
  else {
    C_gs_tomo_ells(ells, nell, NSIZE, out);
  }
  unset_gg_kwindow();
}

// ---------------------------------------------------------------------------
// The UV-fraction scale cuts of every Fourier cosmic-shear spectrum on a
// grid of kmax: gg_scale_cuts_tomo_ells_work above, line for line, with
// C_ss_kwindow_tomo_ells as the engine. Rows s = 0 .. shear_Npowerspectra
// - 1 are the source pairs (Z1(s), Z2(s)), the order of the ss block of
// the data vector. The criterion, the sign convention (absolute values
// after the projection), the prefix in l and the monotone fix from the
// largest kmax down are explained there.
//
// Validation: nkmax > 0 with kmax > 0 strictly ascending, 0 < alpha
// < 1, ells strictly ascending; violations are fatal.
//
// Parameters:
//   kmax   - the cuts at z = 0 in h/Mpc, ascending (length nkmax)
//   nkmax  - number of cuts
//   alpha  - the UV fraction allowed (0.05 in the paper's baseline)
//   ells   - band centers, ascending (length nell)
//   nell   - number of band centers
//   full   - output [shear_Npowerspectra][nell], the full spectra
//   ir     - output [nkmax][shear_Npowerspectra][nell], the IR parts
//   uvfrac - output [nkmax][shear_Npowerspectra][nell], the UV fractions
//   nkeep  - output [nkmax][shear_Npowerspectra], bands kept (a prefix)
// ---------------------------------------------------------------------------
void ss_scale_cuts_tomo_ells_work(
    const double* kmax,
    const int nkmax,
    const double alpha,
    const double* ells,
    const int nell,
    double** full,
    double*** ir,
    double*** uvfrac,
    int** nkeep
  )
{
  if (nkmax < 1) {
    log_fatal("ss_scale_cuts_tomo_ells_work: no kmax");
    exit(1);
  }
  for (int m=0; m<nkmax; m++) {
    if (!(kmax[m] > 0.0) ||
        (m > 0 &&
         !(kmax[m] > kmax[m-1]))) {
      log_fatal("ss_scale_cuts_tomo_ells_work: kmax must be positive "
                "and strictly ascending (kmax[%d] = %e)", m, kmax[m]);
      exit(1);
    }
  }
  if (!(alpha > 0.0 && alpha < 1.0)) {
    log_fatal("ss_scale_cuts_tomo_ells_work: alpha = %e not in (0, 1)",
              alpha);
    exit(1);
  }
  for (int i=1; i<nell; i++) {
    if (!(ells[i] > ells[i-1])) {
      log_fatal("ss_scale_cuts_tomo_ells_work: band centers must be "
                "strictly ascending");
      exit(1);
    }
  }
  const int NSPEC = tomo.shear_Npowerspectra;

  // the spectra of one evaluation, filled by the driver
  double** cs = (double**) malloc2d(NSPEC, nell);

  C_ss_kwindow_tomo_ells(-1.0, 1, ells, nell, cs);
  for (int s=0; s<NSPEC; s++) {
    for (int i=0; i<nell; i++) {
      full[s][i] = cs[s][i];
    }
  }
  for (int m=0; m<nkmax; m++) {
    C_ss_kwindow_tomo_ells(kmax[m], 1, ells, nell, cs);
    for (int s=0; s<NSPEC; s++) {
      for (int i=0; i<nell; i++) {
        const double cir = cs[s][i];
        const double cuv = full[s][i] - cir;
        const double den = fabs(cuv) + fabs(cir);
        ir[m][s][i] = cir;
        // den = 0 means both sectors vanish (see the gg work): a band
        // with no signal at all has nothing to contaminate
        uvfrac[m][s][i] = (den > 0.0) ? fabs(cuv)/den : 0.0;
      }
    }
  }
  free(cs);

  // the prefix of each spectrum, then the conservative monotonic fix
  // from the largest kmax down
  for (int m=0; m<nkmax; m++) {
    for (int s=0; s<NSPEC; s++) {
      int n = 0;
      while (n < nell && uvfrac[m][s][n] < alpha) {
        n++;
      }
      nkeep[m][s] = n;
    }
  }
  for (int m=nkmax-2; m>=0; m--) {
    for (int s=0; s<NSPEC; s++) {
      if (nkeep[m][s] > nkeep[m+1][s]) {
        nkeep[m][s] = nkeep[m+1][s];
      }
    }
  }
}

// ---------------------------------------------------------------------------
// The UV-fraction scale cuts of every Fourier galaxy-galaxy lensing
// spectrum on a grid of kmax: gg_scale_cuts_tomo_ells_work above, line
// for line, with C_gs_kwindow_tomo_ells as the engine (Limber or FKEM,
// as the likelihood selected). Rows s = 0 .. ggl_Npowerspectra - 1 are
// the ggl pairs (ZL(s), ZS(s)) the project keeps after init_ggl_exclude,
// the order of the gs block of the data vector.
//
// C_gs can change sign (the IA term is negative where lens and source
// overlap in redshift; RSD and magnification add signed pieces). A band
// sitting on a cancellation gets a UV fraction near 1/2 and is cut, and
// the monotone fix keeps the cut tightening as kmax decreases; the raw
// fraction is never smoothed.
//
// Validation: nkmax > 0 with kmax > 0 strictly ascending, 0 < alpha
// < 1, ells strictly ascending; violations are fatal.
//
// Parameters:
//   kmax   - the cuts at z = 0 in h/Mpc, ascending (length nkmax)
//   nkmax  - number of cuts
//   alpha  - the UV fraction allowed (0.05 in the paper's baseline)
//   ells   - band centers, ascending (length nell)
//   nell   - number of band centers
//   full   - output [ggl_Npowerspectra][nell], the full spectra
//   ir     - output [nkmax][ggl_Npowerspectra][nell], the IR parts
//   uvfrac - output [nkmax][ggl_Npowerspectra][nell], the UV fractions
//   nkeep  - output [nkmax][ggl_Npowerspectra], bands kept (a prefix)
// ---------------------------------------------------------------------------
void gs_scale_cuts_tomo_ells_work(
    const double* kmax,
    const int nkmax,
    const double alpha,
    const double* ells,
    const int nell,
    double** full,
    double*** ir,
    double*** uvfrac,
    int** nkeep
  )
{
  if (nkmax < 1) {
    log_fatal("gs_scale_cuts_tomo_ells_work: no kmax");
    exit(1);
  }
  for (int m=0; m<nkmax; m++) {
    if (!(kmax[m] > 0.0) ||
        (m > 0 &&
         !(kmax[m] > kmax[m-1]))) {
      log_fatal("gs_scale_cuts_tomo_ells_work: kmax must be positive "
                "and strictly ascending (kmax[%d] = %e)", m, kmax[m]);
      exit(1);
    }
  }
  if (!(alpha > 0.0 && alpha < 1.0)) {
    log_fatal("gs_scale_cuts_tomo_ells_work: alpha = %e not in (0, 1)",
              alpha);
    exit(1);
  }
  for (int i=1; i<nell; i++) {
    if (!(ells[i] > ells[i-1])) {
      log_fatal("gs_scale_cuts_tomo_ells_work: band centers must be "
                "strictly ascending");
      exit(1);
    }
  }
  const int NSPEC = tomo.ggl_Npowerspectra;

  // the spectra of one evaluation, filled by the driver
  double** cs = (double**) malloc2d(NSPEC, nell);

  C_gs_kwindow_tomo_ells(-1.0, 1, ells, nell, cs);
  for (int s=0; s<NSPEC; s++) {
    for (int i=0; i<nell; i++) {
      full[s][i] = cs[s][i];
    }
  }
  for (int m=0; m<nkmax; m++) {
    C_gs_kwindow_tomo_ells(kmax[m], 1, ells, nell, cs);
    for (int s=0; s<NSPEC; s++) {
      for (int i=0; i<nell; i++) {
        const double cir = cs[s][i];
        const double cuv = full[s][i] - cir;
        const double den = fabs(cuv) + fabs(cir);
        ir[m][s][i] = cir;
        // den = 0 means both sectors vanish (see the gg work): a band
        // with no signal at all has nothing to contaminate
        uvfrac[m][s][i] = (den > 0.0) ? fabs(cuv)/den : 0.0;
      }
    }
  }
  free(cs);

  // the prefix of each spectrum, then the conservative monotonic fix
  // from the largest kmax down
  for (int m=0; m<nkmax; m++) {
    for (int s=0; s<NSPEC; s++) {
      int n = 0;
      while (n < nell && uvfrac[m][s][n] < alpha) {
        n++;
      }
      nkeep[m][s] = n;
    }
  }
  for (int m=nkmax-2; m>=0; m--) {
    for (int s=0; s<NSPEC; s++) {
      if (nkeep[m][s] > nkeep[m+1][s]) {
        nkeep[m][s] = nkeep[m+1][s];
      }
    }
  }
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// UV-FRACTION SCALE CUT: REAL-SPACE w_gg (arXiv:2603.13031)
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// The real-space version of the cut above, for the angular correlation
// function of galaxy clustering, w(theta).
//
// w_gg_tomo (cosmo2D.c) builds w(theta) as a sum over integer
// multipoles,
//
//   w(theta_i) = sum_l Pl(i, l) C_l,
//
// where theta_i is angular bin i and the kernel Pl(i, l) is the
// Legendre polynomial P_l(cos theta), times (2l + 1)/(4 pi), averaged
// over that bin. The sum is linear in C_l, so the split
// C_l = C_l^IR + C_l^UV of the Fourier section carries over term by
// term:
//
//   w(theta_i) = w_IR(theta_i) + w_UV(theta_i),
//
// with w_IR the same sum over C_l^IR. w_IR is the part of the
// correlation sourced by modes below the cut, k <= kmax/D(z), with D
// the linear growth factor normalized to D(0) = 1 and kmax quoted at
// z = 0 in h/Mpc, as in the Fourier section; w_UV is the rest. The UV
// fraction of a bin is
//
//   |w_UV| / (|w_UV| + |w_IR|),
//
// with the absolute values taken after the projection, as for C_l.
//
// Small angles collect their power from large multipoles. The bins a
// cut keeps are therefore a suffix in theta - every bin from the
// largest angle down to a smallest kept angle theta_min - where the
// Fourier cut keeps a prefix in l.
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// w(theta) of every lens bin with or without the k window: kmax <= 0
// gives the full w(theta) of the data vector; kmax > 0 gives its IR part
// (keep_ir = 1) or its UV part (keep_ir = 0). Autos only, as in
// w_gg_tomo.
//
// Why a separate driver, and not w_gg_tomo under the window: the Limber
// fill of w_gg_tomo reads the interpolation table of C_gg_tomo_limber.
// Every real-space data vector shares that table, so it refuses to run
// under the window and can never hold windowed spectra; its non-Limber
// engines, C_cl_tomo and C_cl_tomo_lowrank, continue converged bins
// from that table and refuse the window for the same reason. This
// driver owns its kernel Pl and its Limber table. It reads no cache of
// w_gg_tomo and writes none, so the data vector is untouched.
//
// The fill of C_l at every integer l follows the engine the likelihood
// selected (like.adopt_limber[LIMBER_GG], use_lowrank_DD_GG); the cut
// adds no switch of its own:
//
//   Limber (adopt_limber_gg = 1): the sequence of w_gg_tomo - the exact
//     Limber C_l at l = 1 .. LMIN_tab - 1, then the Limber table,
//     interpolated linearly in ln l, up to Ntable.LMAX - 1. Under the
//     window every line-of-sight node applies its own threshold
//     kmax/D(a), in the exact values and in the table nodes alike. With
//     the window off the result equals w_gg_tomo bit for bit (the
//     scale-cut tests check this).
//
//   non-Limber (adopt_limber_gg = 0): below the engine's multipole cap
//     (limits.LMAX_NOLIMBER for FKEM, lowrank_DD_GG_lmax for the
//     low-rank engine) the C_l at every integer l come from
//     C_gg_kwindow_tomo_ells above, the window-aware Fourier entry of
//     the same engine; the Limber table fills the multipoles above. At
//     an integer the Fourier entry is exactly the non-Limber C_l (its
//     interpolation between integers drops out), and it brings along
//     what the window needs on the low-rank path: the white-noise
//     correction of the IR part and UV = full - IR.
//
// The Fourier entry has no early exit (tol = 0): every bin is computed
// non-Limber up to the cap. The non-Limber w_gg_tomo instead switches a
// bin to Limber once |C_l/C_l^limber - 1| < nonlimber_tolerance_gg()
// (Ntable.NL_tol_gg, 0.002 by default, scaled by the accuracy boost;
// 0 disables the switch), so the two full w(theta) can differ by that
// switching step. The cut takes its full w from
// this driver too, so w, w_IR and w_UV share one sequence.
//
// Every path that turns the window on turns it off again right after
// its spectra are computed.
//
// Parameters:
//   kmax    - the cut at z = 0 in h/Mpc; kmax <= 0 = no window
//   keep_ir - 1 = IR part (k <= kmax/D(z)), 0 = UV part
//   w_vec   - output [clustering_nbin*Ntable.Ntheta], entry
//             nz*Ntheta + i = lens bin nz, angular bin i (the layout of
//             w_gg_tomo's cache)
// ---------------------------------------------------------------------------
void w_gg_kwindow_tomo(
    const double kmax,
    const int keep_ir,
    double* w_vec
  )
{
  if (0 == Ntable.Ntheta) {
    log_fatal("w_gg_kwindow_tomo: Ntable.Ntheta not initialized");
    exit(1);
  }
  const int NSIZE = tomo.clustering_Npowerspectra;
  if (NSIZE <= 0) {
    log_fatal("w_gg_kwindow_tomo: tomo.clustering_Npowerspectra = %d",
              NSIZE);
    exit(1);
  }
  // the same consistency check as w_gg_tomo: the non-Limber engines
  // write one row per lens bin into tables sized by the pair count
  if (NSIZE != redshift.clustering_nbin) {
    log_fatal("w_gg_kwindow_tomo: tomo.clustering_Npowerspectra = %d != "
              "clustering_nbin = %d: call init_ntomo_powerspectra after "
              "changing the lens bins", NSIZE, redshift.clustering_nbin);
    exit(1);
  }
  const int limber = like.adopt_limber[LIMBER_GG];

  // C_0 and the kernel at l = 0 are zero, as in w_gg_tomo: the sums
  // start at l = 1
  const int lmin = 1;

  // --- 1. THE BIN-AVERAGED LEGENDRE KERNEL ---
  //
  // Pl(i, l) is the average of (2l + 1)/(4 pi) P_l(x) over angular bin
  // i, with x = cos(theta). The antiderivative of P_l is
  // [P_{l+1} - P_{l-1}]/(2l + 1), so the average is the difference of
  // P_{l+1} - P_{l-1} at the two bin edges, divided by 4 pi and by the
  // bin width in x. xmin and xmax are the cosines of the bin's smaller
  // and larger angle (set_bin_average's convention: xmin > xmax).
  //
  // This block repeats the kernel of w_gg_tomo statement by statement,
  // with the same expression and operation order: the kernel then
  // agrees to the last bit, which the window-off identity needs.
  double* lnell = (double*) malloc1d(Ntable.LMAX + 1);
  for (int l=1; l<=Ntable.LMAX; l++) {
    lnell[l] = log((double) l);
  }

  double** Pl = (double**) malloc2d(Ntable.Ntheta, Ntable.LMAX);
  double*** P = (double***) malloc3d(2, Ntable.Ntheta, Ntable.LMAX + 1);
  double** Pmin = P[0];  // P_l at the cosine of the bin's smaller angle
  double** Pmax = P[1];  // P_l at the cosine of the bin's larger angle

  double xmin[Ntable.Ntheta];
  double xmax[Ntable.Ntheta];
  // serial, as in w_gg_tomo: the first call of set_bin_average fills its
  // own static Legendre tables
  for (int i=0; i<Ntable.Ntheta; i++) {
    bin_avg r = set_bin_average(i, 0);
    xmin[i] = r.xmin;
    xmax[i] = r.xmax;
  }

  #pragma omp parallel for collapse(2) schedule(static)
  for (int i=0; i<Ntable.Ntheta; i++) {
    for (int l=0; l<(Ntable.LMAX+1); l++) {
      bin_avg r = set_bin_average(i, l);
      Pmin[i][l] = r.Pmin;
      Pmax[i][l] = r.Pmax;
    }
  }

  for (int i=0; i<Ntable.Ntheta; i++) {
    for (int l=0; l<lmin; l++) {
      Pl[i][l] = 0.0;
    }
  }

  #pragma omp parallel for collapse(2) schedule(static)
  for (int i=0; i<Ntable.Ntheta; i++) {
    for (int l=lmin; l<Ntable.LMAX; l++) {
      const double tmp = (1.0/(xmin[i] - xmax[i]))*(1. / (4.0 * M_PI));
      Pl[i][l] = tmp*(Pmin[i][l + 1] - Pmax[i][l + 1]
                      - Pmin[i][l - 1] + Pmax[i][l - 1]);
    }
  }
  free(P);

  // --- 2. C_l AT EVERY INTEGER l ---
  //
  // The Limber table: the geometry of C_gg_tomo_limber's shared table
  // (Ntable.N_ell[NODES_DENSE] nodes, log-spaced from LMIN_tab to
  // Ntable.LMAX + 1), filled by the same batch call. Window off, its
  // nodes are those of the shared table bit for bit; window on, they
  // carry the step. Either way the shared table is never written.
  //
  //   lim[0] = ln of the first node, lim[1] = ln of the last node,
  //   lim[2] = the node spacing in ln l
  const int nell = Ntable.N_ell[NODES_DENSE];
  double lim[3];
  lim[0] = log(fmax(limits.LMIN_tab, 1.0));
  lim[1] = log(Ntable.LMAX + 1);
  lim[2] = (lim[1] - lim[0]) / ((double) nell - 1.0);

  double* lx = (double*) malloc1d(nell);
  for (int i=0; i<nell; i++) {
    lx[i] = exp(lim[0] + i*lim[2]);
  }
  double** table = (double**) malloc2d(NSIZE, nell);  // [lens bin][node]
  double** Cl = (double**) malloc2d(NSIZE, Ntable.LMAX);
  for (int i=0; i<NSIZE; i++) {
    for (int l=0; l<lmin; l++) {
      Cl[i][l] = 0.0;
    }
  }

  if (kmax > 0.0) {
    set_gg_kwindow(kmax, keep_ir);
  }
  C_gg_tomo_limber_nointerp_ells(lx, nell, NSIZE, table);

  // lfill = the first multipole the Limber table fills; below it the
  // exact Limber batch (Limber path) or the non-Limber engine runs
  int lfill = 0;
  if (1 == limber) {
    C_gg_tomo_limber_nointerp_batch(lmin, limits.LMIN_tab, NSIZE, Cl);
    lfill = limits.LMIN_tab;
  }
  unset_gg_kwindow();

  if (0 == limber) {
    // the cap of the engine the likelihood selected
    int cap = limits.LMAX_NOLIMBER;
    if (1 == get_use_lowrank_DD_GG()) {
      cap = get_lowrank_DD_GG_lmax();
    }
    if (cap > Ntable.LMAX) {
      log_fatal("w_gg_kwindow_tomo: non-Limber cap %d > Ntable.LMAX = %d",
                cap, Ntable.LMAX);
      exit(1);
    }

    // the integers l = 1 .. cap - 1 as "band centers" of the Fourier
    // entry, which sets and unsets the window itself; real-space w has
    // no cross pairs, so their rows (when a pair list is installed) are
    // computed and discarded
    const int nl = cap - 1;
    const int npairs = get_gg_cross_npairs();
    double* ells = (double*) malloc1d(nl);
    for (int i=0; i<nl; i++) {
      ells[i] = (double) (i + 1);
    }
    double** cnl = (double**) malloc2d(NSIZE, nl);
    double** cx = (npairs > 0) ? (double**) malloc2d(npairs, nl) : NULL;
    C_gg_kwindow_tomo_ells(kmax, keep_ir, ells, nl, cnl, cx);
    for (int nz=0; nz<NSIZE; nz++) {
      for (int i=0; i<nl; i++) {
        Cl[nz][i + 1] = cnl[nz][i];
      }
    }
    free(ells);
    free(cnl);
    if (cx != NULL) {
      free(cx);
    }
    lfill = cap;
  }

  // linear interpolation in ln l of bin nz's table row at every integer
  // l = lfill .. LMAX - 1 (limber_fill_interp, cosmo2D.c); each bin
  // writes only its own row of Cl
  #pragma omp parallel for schedule(static)
  for (int nz=0; nz<NSIZE; nz++) {
    const double* tab[1] = { table[nz] };
    double* dst[1] = { Cl[nz] };
    limber_fill_interp(1, tab, dst, lfill, Ntable.LMAX, lnell,
                       lim[0], 1.0/lim[2], nell);
  }

  // --- 3. THE LEGENDRE SUMS ---
  legendre_sums(NSIZE, Ntable.Ntheta, lmin, Ntable.LMAX, Pl, Cl, w_vec);

  free(Cl);
  free(table);
  free(lx);
  free(Pl);
  free(lnell);
}

// ---------------------------------------------------------------------------
// The UV-fraction scale cut of w(theta), per lens bin, on a grid of kmax:
// per angular bin the fraction of w from modes above the cut kmax/D(z),
//
//   uvfrac = |w_UV| / (|w_UV| + |w_IR|),
//
// and the bins each kmax keeps, uvfrac < alpha. The quantities and
// their reading are those of gg_scale_cuts_tomo_ells_work, the Fourier
// version above: w_UV = w - w_IR (the window partitions P(k)), a zero
// denominator means both parts vanish and gives a fraction of 0, and
// the cut diagnoses the evaluated model only.
//
// w(theta) changes sign at large angles, and either part can change
// sign on its own. Near such a cancellation the fraction approaches 1/2
// however small the UV part is in absolute terms. The fraction is never
// smoothed; the two rules below make the selection robust instead, as
// arXiv:2603.13031 does at the zero crossing of xi_plus:
//
//   1. The bins kept are a suffix in theta. The scan starts at the
//      largest angle and keeps bins while the fraction is below alpha;
//      the first bin at or above alpha ends the suffix, and a smaller
//      angle whose fraction dips back below alpha stays cut. A bin on a
//      cancellation therefore ends the suffix: the conservative outcome.
//
//   2. The cut only tightens as kmax decreases. From the largest kmax
//      down, a suffix longer than that of the next larger kmax is
//      shortened to it.
//
// Cost: one run of the driver for the full w plus one per kmax.
//
// Validation: nkmax > 0 with kmax > 0 strictly ascending and
// 0 < alpha < 1; violations are fatal.
//
// Parameters:
//   kmax   - the cuts at z = 0 in h/Mpc, ascending (length nkmax)
//   nkmax  - number of cuts
//   alpha  - the UV fraction allowed (0.05 in the paper's baseline)
//   full   - output [clustering_nbin][Ntheta], the full w(theta)
//   ir     - output [nkmax][clustering_nbin][Ntheta], the IR parts
//   uvfrac - output [nkmax][clustering_nbin][Ntheta], the UV fractions
//   nkeep  - output [nkmax][clustering_nbin], the number of angular bins
//            kept: bins Ntheta - nkeep .. Ntheta - 1 (a suffix)
// ---------------------------------------------------------------------------
void w_gg_scale_cuts_tomo_work(
    const double* kmax,
    const int nkmax,
    const double alpha,
    double** full,
    double*** ir,
    double*** uvfrac,
    int** nkeep
  )
{
  if (nkmax < 1) {
    log_fatal("w_gg_scale_cuts_tomo_work: no kmax");
    exit(1);
  }
  for (int m=0; m<nkmax; m++) {
    if (!(kmax[m] > 0.0) ||
        (m > 0 &&
         !(kmax[m] > kmax[m-1]))) {
      log_fatal("w_gg_scale_cuts_tomo_work: kmax must be positive "
                "and strictly ascending (kmax[%d] = %e)", m, kmax[m]);
      exit(1);
    }
  }
  if (!(alpha > 0.0 && alpha < 1.0)) {
    log_fatal("w_gg_scale_cuts_tomo_work: alpha = %e not in (0, 1)",
              alpha);
    exit(1);
  }
  const int NSIZE  = tomo.clustering_Npowerspectra;
  const int NTHETA = Ntable.Ntheta;
  if (NSIZE <= 0 || NTHETA <= 0) {
    log_fatal("w_gg_scale_cuts_tomo_work: clustering_Npowerspectra = %d, "
              "Ntheta = %d (initialize the tomography and the real-space "
              "binning first)", NSIZE, NTHETA);
    exit(1);
  }

  // one run of the driver, entry nz*NTHETA + i
  double* wv = (double*) malloc1d(NSIZE*NTHETA);

  w_gg_kwindow_tomo(-1.0, 1, wv);
  for (int s=0; s<NSIZE; s++) {
    for (int i=0; i<NTHETA; i++) {
      full[s][i] = wv[s*NTHETA + i];
    }
  }
  for (int m=0; m<nkmax; m++) {
    w_gg_kwindow_tomo(kmax[m], 1, wv);
    for (int s=0; s<NSIZE; s++) {
      for (int i=0; i<NTHETA; i++) {
        const double wir = wv[s*NTHETA + i];
        const double wuv = full[s][i] - wir;
        const double den = fabs(wuv) + fabs(wir);
        ir[m][s][i] = wir;
        // den = 0 means both parts vanish (see the header): a bin with
        // no signal at all has nothing to contaminate
        uvfrac[m][s][i] = (den > 0.0) ? fabs(wuv)/den : 0.0;
      }
    }
  }
  free(wv);

  // rule 1, the suffix of each lens bin: n counts the kept bins from the
  // largest angle (i = NTHETA - 1) downward
  for (int m=0; m<nkmax; m++) {
    for (int s=0; s<NSIZE; s++) {
      int n = 0;
      while (n < NTHETA && uvfrac[m][s][NTHETA - 1 - n] < alpha) {
        n++;
      }
      nkeep[m][s] = n;
    }
  }
  // rule 2, from the largest kmax down
  for (int m=nkmax-2; m>=0; m--) {
    for (int s=0; s<NSIZE; s++) {
      if (nkeep[m][s] > nkeep[m+1][s]) {
        nkeep[m][s] = nkeep[m+1][s];
      }
    }
  }
}
