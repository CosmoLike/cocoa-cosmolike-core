// <complex.h> comes first, before basics.h includes <fftw3.h>: FFTW
// then defines fftw_complex as the C99 double complex type.
#include <complex.h>
#include <gsl/gsl_math.h>
#include <limits.h>
#include <math.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <stdlib.h>

#include "bias.h"
#include "basics.h"
#include "cosmo3D.h"
#include "cosmo2D.h"
#include "cosmolike/nonlimber/cosmo2D_nonlimber_fkem.h"
#include "cosmolike/nonlimber/cosmo2D_nonlimber_svd.h"
#include "cosmolike/nonlimber/cosmo2D_nonlimber.h"
#include "cosmo2D_scuts.h"
#include "cosmolike/halo_model/halo.h"
#include "IA.h"
#include "radial_weights.h"
#include "redshift_spline.h"
#include "structs.h"
#include "log.c/src/log.h"

// Number of doubles processed together by limber_krow_blend below.
// SIMD means one instruction acts on several values at once. SIMDe's
// v4d holds four neighbouring doubles (lanes 0..3): one AVX2 register
// on x86-64 or two NEON registers on Apple silicon. Each pass blends
// four neighbouring multipoles; a scalar tail handles any remainder.
enum { SCUTS_SIMD_WIDTH = 4 };

// A negative kmax asks the full-spectrum drivers to leave the optional
// upper-k window off; it is not a physical negative wavenumber cut.
static const double SCUTS_NO_WINDOW_KMAX = -1.0;

// Check the live model and tomography before any response table lookup.
static void validate_shear_response(const char* where)
{
  if (1 == get_include_halo_IA()) {
    log_fatal("include_halo_IA = 1 is not implemented in %s", where);
    exit(1);
  }
  const long long shear_pairs =
    (long long)redshift.shear_nbin *
    ((long long)redshift.shear_nbin + 1) / 2;
  if (redshift.shear_nbin <= 0 || shear_pairs > INT_MAX ||
      tomo.shear_Npowerspectra != shear_pairs) {
    log_fatal("%s: shear pair count must match source bins", where);
    exit(1);
  }
}

static void validate_real_space_shear_response(const char* where)
{
  validate_shear_response(where);
  if (0 != gg_kwin.active) {
    log_fatal("%s: the k window is on (Fourier scale cuts only)", where);
    exit(1);
  }
}

// ---------------------------------------------------------------------------
// Physical scale cuts from the response function RF (2011.06469 eq 17).
//
// The cut quantity is the comoving wavenumber k, in h/Mpc. Each data
// point - one multipole l of C_ss, or one angular bin theta of xi_pm -
// receives power from a range of k through the Limber relation
// k = (l + 1/2)/chi, with chi the comoving distance.
//
// For an observable X, the weight of the modes below a candidate cut
// kmax is measured by
//
//   RF(kmax) = int_{-infty}^{ln kmax} dlnk |dlnX/dlnk|
//              / int_{-infty}^{+infty} dlnk |dlnX/dlnk|,
//
// the fraction of X's total logarithmic response contributed by
// k < kmax (RF grows monotonically from 0 to 1).
//
// Eq 17 writes the condition as int |dlnX/dlnk| dlnk = alpha, with
// alpha defined in the text as a fraction of the total; the denominator
// above makes that normalization explicit. The absolute value counts
// the k ranges where the integrand is negative (xi_+ has some) as
// response too.
//
// What the derivative notation means here: at fixed l or theta the
// observable is a k integral, X = int I_X(k) dlnk, each logarithmic
// k interval contributing a piece of the projected signal.
//
//   - dX/dlnk denotes that contribution density I_X, not the spectral
//     slope dlnP/dlnk of the 3D power spectrum
//   - dlnX/dlnk abbreviates I_X/X where X is nonzero
//
// The absolute value is applied to this density before integrating.
// The UV fraction further down this file instead splits
// already-integrated signed spectra, so the two criteria treat
// cancellations differently.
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
//     -> dlnC_X/dlnk = (dC_X/dlnk)/C_X (Fourier space) and, through
//        the Legendre sums below, dlnxi_pm/dlnk (real space)
//     -> RF(kmax, l) and RF(kmax, theta) tables (the RF_*_work
//        functions)
//     -> root-find RF(kk) = alpha, one kk per data point.
//
// dC_ss_dlnk_tomo_limber_work (cosmo2D.c) fills the dC_X/dlnk tables;
// this file caches them.
//
// Observables: Fourier C_ss (EE and BB) and real-space xi_pm. For
// these, the file only tabulates RF: the root-find happens downstream
// of the cosmo2D_scuts_wrapper.cpp exports. The CMB-lensing
// counterparts (C_ks, w_ks) are in cmb_data_vector/cosmo2D_scuts_cmb.c.
//
// A second, independent criterion fills the second half of the file:
// the UV-fraction scale cut (arXiv:2603.13031) of C_gg, C_ss, C_gs and
// w_gg, which computes its kept-bin counts here in C.
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// DERIVATIVE: dlnX/dlnk: FOURIER SPACE
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Shared state between the cached dC_ss table (dC_ss_dlnk_tomo_limber,
// which owns the static storage) and the node fill
// dlnxi_dlnk_pm_tomo_nointerp (which reads it).
//
// At one fixed k, evaluating a dC table on its own ell nodes is a
// single fixed-weight blend of the two k-rows that bracket k - the
// same weight for every (pair, ell) entry.
//
// The node fill reads the rows through this struct instead of paying
// the scalar lookup (cache-key checks, bin mapping, one bilinear read)
// once per entry. The builder returns one value per call, not its
// table, so the file-scope struct carries the table pointer and the
// grid geometry between them - the ss_/gs_ pattern of cosmo2D.c.
//
// The builder rewrites the struct whenever it reallocates the table
// (an Ntable.random or pair-count change). A cosmology refill writes
// into the same storage, so the pointer stays valid.
//
//   tab        - the cached table [2][pairs][nlnk][nell] (EE and BB),
//                owned by the builder
//   grid       - named ln l and ln k bounds and steps
//   nlnk, nell - node counts along ln k and ln l
// ---------------------------------------------------------------------------
static struct {
  double**** tab;      // the cached dC table [2][pairs][nlnk][nell]
  scuts_log_grid grid; // its ln l and ln k bounds and steps
  int nlnk;            // node count along ln k
  int nell;            // node count along ln l
} dCss_ = {0};

// basics.h supplies SIMDe in both optimized and debug builds. A v4d
// holds four doubles side by side, its lanes 0, 1, 2, 3 (one AVX2
// register on x86-64, two NEON registers on arm64); one SIMDe call
// applies the same operation to all four lanes.

// ---------------------------------------------------------------------------
// Blend two k-rows of a cached (ln k, ln l) table at one fixed weight.
//
// At a fixed k, reading a bilinear table on its own ell nodes
// reduces to out[i] = r0[i] + t (r1[i] - r0[i]) with the same t for
// every entry: linear interpolation in ln k between the two k-rows
// that bracket k. The nointerp fills below call this once per (plane,
// pair) row instead of one scalar table lookup per entry.
//
// Why this is simpler than limber_fill_interp: there, every output
// multipole lands at a different grid position, so each vector lane
// needs its own index and the loads must be gathers. Here the
// weight t and the row offset are the same for every entry - the k
// bracket is fixed - so the body is two contiguous 4-wide loads, one
// subtraction and one multiply-add per lane, no gathers, plus a
// scalar tail for the last nell % 4 entries.
//
// Parameters:
//   ntab   - number of planes blended together (1 or 2)
//   row0   - left k-row per plane [ntab][nell]
//   row1   - right k-row per plane [ntab][nell]
//   out    - output rows [ntab][nell]
//   weight - the fixed blend weight t, in [0, 1) on the interior
//   nell   - row length
//
// Returns:
//   void (out filled)
// ---------------------------------------------------------------------------
void limber_krow_blend(
    const int ntab,               // number of planes (1 or 2)
    const double** restrict row0, // left k-row per plane [ntab][nell]
    const double** restrict row1, // right k-row per plane [ntab][nell]
    double** restrict out,        // output rows [ntab][nell]
    const double weight,          // fixed blend weight
    const int nell                // row length
  )
{
  // the blend weight in all four lanes (set1 copies one scalar into
  // every lane): every entry of every row uses the same k-bracket weight
  const v4d vt = simde_mm256_set1_pd(weight); // weight in all 4 lanes
  for (int plane = 0; plane < ntab; plane++) {
    const double* restrict left_row = row0[plane];
    const double* restrict right_row = row1[plane];
    double* restrict out_row = out[plane];

    // scalar:
    //   for (int i = 0; i < nell; i++) {
    //     o[i] = a[i] + t*(b[i] - a[i]);
    //   }
    //
    // a = left_row and b = right_row are dC_X/dlnk at the k nodes below
    // and above k, o = out_row the value at k and t = weight, all along
    // the table's ell nodes.
    //
    // Lane j of an iteration handles ell node i + j; nothing is added
    // across lanes. The vector loop runs while four entries remain
    // (i <= nell - SCUTS_SIMD_WIDTH); the scalar tail below finishes the
    // last nell % 4 nodes.
    int i = 0;
    for (; i <= nell - SCUTS_SIMD_WIDTH; i += SCUTS_SIMD_WIDTH) {
      // a[i..i+3]: the lower k-row at ell nodes i..i+3 (loadu reads
      // four consecutive doubles; no aligned address is required)
      const v4d v0 = simde_mm256_loadu_pd(left_row + i);

      // b[i..i+3]: the upper k-row at the same ell nodes
      const v4d v1 = simde_mm256_loadu_pd(right_row + i);

      // o[i..i+3] = a[i] + t*(b[i] - a[i]), in the operation order of
      // the scalar tail: first the difference, then the multiply-add

      // delta = b[i] - a[i] on each lane
      const v4d delta = simde_mm256_sub_pd(v1, v0);

      // blended = t*delta + a[i] on each lane
      const v4d blended = cosmo_fmadd4(vt, delta, v0);

      // write the four lanes to o[i..i+3] (no aligned address required)
      simde_mm256_storeu_pd(out_row + i, blended);
    }
    for (; i < nell; i++) { // scalar tail
      out_row[i] = left_row[i] +
                   weight*(right_row[i] - left_row[i]);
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
// Side effects: a key change refills the static table through
// dC_ss_dlnk_tomo_limber_work (cosmo2D.c); a reallocation also rewrites
// the file-scope dCss_ struct.
//
// Thread safety: the first call after a key change must run outside
// parallel regions (the refill writes static storage and opens its own
// OpenMP loops); later calls only read and may run in parallel.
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
//   (k <= 0, l <= 0 and NaN included)
// ---------------------------------------------------------------------------
double dC_ss_dlnk_tomo_limber(
    const double k,   // wavenumber in (Mpc/h)^-1
    const double l,   // multipole
    const int ni,     // first source redshift bin
    const int nj,     // second source redshift bin
    const int EE      // 1 = E-mode, 0 = B-mode
  )
{
  validate_shear_response(__func__);
  static uint64_t cache[MAX_SIZE_ARRAYS];
  static double**** table;
  // cached ln l and ln k grid bounds and steps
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
  static double**** tabc = NULL; // coarse dC values
  
  // one row per shear pair: cache[5] holds the pair count of the tables
  if (NULL == table ||
      fdiff2(cache[4], Ntable.random) ||
      cache[5] != (uint64_t) tomo.shear_Npowerspectra) {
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
    table = (double****) malloc4d(2, tomo.shear_Npowerspectra, nlnk, nell);

    dCss_.tab = table;
    dCss_.grid = grid;
    dCss_.nlnk = nlnk;
    dCss_.nell = nell;
  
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
    // Each axis coarsens independently: Ntable.N_ell[NODES_COARSE] on
    // the ell axis (smooth) and Ntable.dCX_dlnk_nlnk[NODES_COARSE] on
    // the ln k axis (where the BAO wiggles live; structs.c records the
    // measured RF error of its default).
    //
    // An axis whose knob is 0 (off) or out of range - fewer than the
    // SCUTS_MIN_CUBIC_NODES = 4 nodes a natural cubic spline needs, or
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

    // the node counts in use per axis and their spacings
    const int nk_int = Ntable.dCX_dlnk_nlnk[NODES_COARSE];
    const int nl_int = Ntable.N_ell[NODES_COARSE];
    nkc = (nk_int >= SCUTS_MIN_CUBIC_NODES && nk_int < nlnk) ? nk_int : nlnk;
    nlc = (nl_int >= SCUTS_MIN_CUBIC_NODES && nl_int < nell) ? nl_int : nell;
    dkc = (grid.lnk_max - grid.lnk_min) / ((double) nkc - 1.0);
    dlc = (grid.lnl_max - grid.lnl_min) / ((double) nlc - 1.0);

    // coarse nodes and the coarse table, only when an axis is coarsened
    if (nkc < nlnk || nlc < nell) {
      lnkc = (double*) malloc1d(nkc);
      for (int i_lnk=0; i_lnk<nkc; i_lnk++) {
        lnkc[i_lnk] = grid.lnk_min + i_lnk*dkc;
      }
      lxc = (double*) malloc1d(nlc);
      for (int i=0; i<nlc; i++) {
        lxc[i] = exp(grid.lnl_min + i*dlc);
      }
      tabc = (double****) malloc4d(2, tomo.shear_Npowerspectra, nkc, nlc);
    }
  }

  // the refill, on any change of the keys listed in the header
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
        for (int pair_idx=0; pair_idx<tomo.shear_Npowerspectra; pair_idx++) {
          spline2d_upsample_uniform(tabc[c][pair_idx], nkc, nlc, dkc, dlc,
                                    table[c][pair_idx], nlnk, nell);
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

  // the lookup: validate the pair, then one bilinear read
  if (ni < 0 || ni > redshift.shear_nbin - 1 || 
      nj < 0 || nj > redshift.shear_nbin - 1) {
    log_fatal("error in selecting bin number (ni,nj) = [%d,%d]",ni,nj);
    exit(1);
  }
  const int pair_idx = N_shear(ni, nj);
  if (pair_idx < 0 || pair_idx > tomo.shear_Npowerspectra - 1) {
    log_fatal("internal logic error in selecting bin number");
    exit(1);
  }
  // k <= 0, l <= 0 or NaN has no logarithm: such a point lies outside
  // the table and returns 0 before the log-grid read
  if (!(k > 0.0) || !(l > 0.0)) {
    return 0.0;
  }
  const double lnl = log(l);
  const double lnk = log(k);
  if (lnk < grid.lnk_min || lnk > grid.lnk_max ||
      lnl < grid.lnl_min || lnl > grid.lnl_max) {
    return 0.0;
  }
  return interpol2d((1 == EE) ? table[0][pair_idx] : table[1][pair_idx],
                    nlnk, grid.lnk_min, grid.lnk_max, grid.dlnk, lnk,
                    nell, grid.lnl_min, grid.lnl_max, grid.dlnl, lnl);
}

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
// Side effects: a key change refills the static table through the
// normalized mode of dC_ss_dlnk_tomo_limber_work (cosmo2D.c).
//
// Thread safety: as dC_ss_dlnk_tomo_limber - the first call after a key
// change runs outside parallel regions; later calls only read.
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
//   (k <= 0, l <= 0 and NaN included)
// ---------------------------------------------------------------------------
double dlnC_ss_dlnk_tomo_limber(
    const double k,   // wavenumber in (Mpc/h)^-1
    const double l,   // multipole
    const int ni,     // first source redshift bin
    const int nj,     // second source redshift bin
    const int EE      // 1 = E-mode, 0 = B-mode
  )
{
  validate_shear_response(__func__);
  static uint64_t cache[MAX_SIZE_ARRAYS];
  static double**** table;
  // cached ln l and ln k grid bounds and steps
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
  static double**** tabc = NULL; // coarse dlnC values
  
  // one row per shear pair: cache[5] holds the pair count of the tables
  if (NULL == table ||
      fdiff2(cache[4], Ntable.random) ||
      cache[5] != (uint64_t) tomo.shear_Npowerspectra) {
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
    table = (double****) malloc4d(2, tomo.shear_Npowerspectra, nlnk, nell);
  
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
    // Each axis coarsens independently: Ntable.N_ell[NODES_COARSE] on
    // the ell axis (smooth) and Ntable.dCX_dlnk_nlnk[NODES_COARSE] on
    // the ln k axis (where the BAO wiggles live; structs.c records the
    // measured RF error of its default).
    //
    // An axis whose knob is 0 (off) or out of range - fewer than the
    // SCUTS_MIN_CUBIC_NODES = 4 nodes a natural cubic spline needs, or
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

    // the node counts in use per axis and their spacings
    const int nk_int = Ntable.dCX_dlnk_nlnk[NODES_COARSE];
    const int nl_int = Ntable.N_ell[NODES_COARSE];
    nkc = (nk_int >= SCUTS_MIN_CUBIC_NODES && nk_int < nlnk) ? nk_int : nlnk;
    nlc = (nl_int >= SCUTS_MIN_CUBIC_NODES && nl_int < nell) ? nl_int : nell;
    dkc = (grid.lnk_max - grid.lnk_min) / ((double) nkc - 1.0);
    dlc = (grid.lnl_max - grid.lnl_min) / ((double) nlc - 1.0);

    // coarse nodes and the coarse table, only when an axis is coarsened
    if (nkc < nlnk || nlc < nell) {
      lnkc = (double*) malloc1d(nkc);
      for (int i_lnk=0; i_lnk<nkc; i_lnk++) {
        lnkc[i_lnk] = grid.lnk_min + i_lnk*dkc;
      }
      lxc = (double*) malloc1d(nlc);
      for (int i=0; i<nlc; i++) {
        lxc[i] = exp(grid.lnl_min + i*dlc);
      }
      tabc = (double****) malloc4d(2, tomo.shear_Npowerspectra, nkc, nlc);
    }
  }

  // the refill, on any change of the keys listed in the header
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
        for (int pair_idx=0; pair_idx<tomo.shear_Npowerspectra; pair_idx++) {
          spline2d_upsample_uniform(tabc[c][pair_idx], nkc, nlc, dkc, dlc,
                                    table[c][pair_idx], nlnk, nell);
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

  // the lookup: validate the pair, then one bilinear read
  if (ni < 0 || ni > redshift.shear_nbin - 1 || 
      nj < 0 || nj > redshift.shear_nbin - 1) {
    log_fatal("error in selecting bin number (ni,nj) = [%d,%d]",ni,nj);
    exit(1);
  }
  const int pair_idx = N_shear(ni, nj);
  if (pair_idx < 0 || pair_idx > tomo.shear_Npowerspectra - 1) {
    log_fatal("internal logic error in selecting bin number");
    exit(1);
  }
  // k <= 0, l <= 0 or NaN has no logarithm: such a point lies outside
  // the table and returns 0 before the log-grid read
  if (!(k > 0.0) || !(l > 0.0)) {
    return 0.0;
  }
  const double lnl = log(l);
  const double lnk = log(k);
  if (lnk < grid.lnk_min || lnk > grid.lnk_max ||
      lnl < grid.lnl_min || lnl > grid.lnl_max) {
    return 0.0;
  }
  return interpol2d((1 == EE) ? table[0][pair_idx] : table[1][pair_idx],
                    nlnk, grid.lnk_min, grid.lnk_max, grid.dlnk, lnk,
                    nell, grid.lnl_min, grid.lnl_max, grid.dlnl, lnl);
}

// ---------------------------------------------------------------------------
// The C_l and xi response tables include both ends of the k interval.
// Reconstructing an endpoint with exp(log(k)) can put it outside the
// table after rounding, so the reader would silently return zero there.
// Return the physical endpoints exactly; interior nodes use equal
// steps in ln k.
// ---------------------------------------------------------------------------
double* scuts_response_nodes(
    const int n,          // dense k sample count
    scuts_lnk_grid* grid  // log coordinates used to integrate the response
  )
{
  const double lo = Ntable.dCX_dlnk_k[RANGE_MIN];
  const double hi = Ntable.dCX_dlnk_k[RANGE_MAX];
  // Negating the positive-range test also rejects NaN: ordered
  // comparisons with NaN are false, so the grid never logs such a value.
  if (n < 2 || !(lo > 0.0 && hi > lo) || !isfinite(hi)) {
    log_fatal("invalid k grid for the shear response");
    exit(1);
  }
  grid->lnk_min = log(lo);
  grid->lnk_max = log(hi);
  grid->dlnk = (grid->lnk_max - grid->lnk_min)/(n - 1.0);
  if (!(grid->dlnk > 0.0)) {
    log_fatal("degenerate log k grid for the shear response");
    exit(1);
  }

  double* k = (double*) malloc1d(n);
  k[0] = lo;
  k[n-1] = hi;
  for (int i=1; i<n-1; i++) {
    k[i] = exp(grid->lnk_min + i*grid->dlnk);
  }
  return k;
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// physical mode cut-off (RF = response function): FOURIER SPACE
// Find kk such that RF(kk) = int_{-inf}^{ln kk} dlnk |dlnX/dlnk| = alpha.
// RF is normalized by its kk -> infinity value, so RF runs from 0 to 1,
// and alpha is the kept response fraction.
//
// The functions below tabulate RF(kmax, l) on a kmax grid; the
// root-find for kk happens downstream (see the file preamble).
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
double scuts_abs_lin_full(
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

double scuts_abs_lin_part(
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
// RF(kmax) is the fraction of the total absolute log response below kmax,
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
// under NLA, so a full cumulative at or below SCUTS_MIN_RESPONSE_NORM
// (cosmo2D_scuts.h) writes 0, never 0/0 = NaN.
//
// Cache invalidation:
// none (stateless); each call first builds (or reuses) the cached
// dlnC_ss table with one single-threaded read, and the parallel
// rows then sample it read-only.
//
// Side effects: the warm-up read may refill the
// dlnC_ss_dlnk_tomo_limber cache; otherwise only table is written.
//
// Thread safety: call outside parallel regions; after the serial
// warm-up the function opens its own parallel region.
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
  validate_shear_response(__func__);
  if (nkmax <= 0 || nl <= 0) {
    log_fatal("nkmax = %d and nl = %d must be positive", nkmax, nl);
    exit(1);
  }
  // Reject invalid cuts before a worker converts their grid positions.
  for (int m=0; m<nkmax; m++) {
    if (!isfinite(lnkmaxx[m])) {
      log_fatal("%s: nonfinite ln kmax at %d", __func__, m);
      exit(1);
    }
  }
  const int nlnk = Ntable.dCX_dlnk_nlnk[NODES_DENSE];
  scuts_lnk_grid grid;
  double* kv = scuts_response_nodes(nlnk, &grid);
  const double lnk0 = grid.lnk_min;
  const double lnk1 = grid.lnk_max;
  const double dx = grid.dlnk;

  // build the cached dlnC table (and the statics it warms) single-threaded
  (void) dlnC_ss_dlnk_tomo_limber(1.0, lx[0], Z1(0), Z2(0), 1);

  // OpenMP layout:
  //   - one parallel region; preallocated prof and cum rows
  //     belong to workers by thread number
  //   - the collapsed (EE/BB, pair, multipole) loop hands out the rows
  //     in static chunks
  //   - a row reads the cached dlnC table (built above, read-only here)
  //     and writes only table[ee][nz][m][i] for its own (ee, nz, i)
  int nworkers = 1;
#ifdef _OPENMP
  nworkers = omp_get_max_threads();
#endif
  double*** work = (double***) malloc3d(nworkers, 2, nlnk);
  #pragma omp parallel
  {
    int worker = 0;
#ifdef _OPENMP
    worker = omp_get_thread_num();
#endif
    double* prof = work[worker][0]; // response at each ln k node
    double* cum = work[worker][1]; // ordered prefix integral

    #pragma omp for collapse(3) schedule(static)
    for (int ee = 0; ee < 2; ee++) {       // 0 = EE, 1 = BB output row
      for (int nz = 0; nz < NSIZE; nz++) {
        for (int i = 0; i < nl; i++) {
          const int Z1NZ = Z1(nz);
          const int Z2NZ = Z2(nz);
          const double l = lx[i];
          const int EEflag = (0 == ee) ? 1 : 0;

          // the row's response at the grid's own ln k nodes
          for (int i_lnk = 0; i_lnk < nlnk; i_lnk++) {
            prof[i_lnk] = dlnC_ss_dlnk_tomo_limber(
                kv[i_lnk], l, Z1NZ, Z2NZ, EEflag);
          }

          // its running integral, exact interval by interval; the last
          // entry is the RF denominator
          cum[0] = 0.0;
          for (int i_lnk = 1; i_lnk < nlnk; i_lnk++) {
            cum[i_lnk] = cum[i_lnk-1] +
                         scuts_abs_lin_full(prof[i_lnk-1], prof[i_lnk], dx);
          }
          const double total_abs_int = cum[nlnk-1];

          // RF at every kmax: the prefix up to the interval holding kmax
          // plus the cut last piece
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
              const double grid_pos = (lnk_max - lnk0)/dx;
              int j = (int) grid_pos; // interval's left node (uniform grid)
              if (j < 0) {
                j = 0;
              }
              if (j > nlnk - 2) { // 1-ulp division overshoot near lnk1
                j = nlnk - 2;
              }
              num = cum[j] +
                    scuts_abs_lin_part(prof[j], prof[j+1], dx,
                                       (grid_pos - j)*dx);
            }

            // the vanishing-denominator guard of the header
            table[ee][nz][m][i] =
                (fabs(total_abs_int) > SCUTS_MIN_RESPONSE_NORM) ?
                num/total_abs_int : 0.0;
          }
        }
      }
    }

  } // end of the parallel region
  free(work);
  free(kv);
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// DERIVATIVE: dlnX/dlnk: REAL SPACE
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
//
//   1. read dC_ss/dlnk at this k on the cached dC table's own multipole
//      log-grid (an exact-node read in ln l), so only the ln k direction
//      is interpolated;
//   2. gather those rows onto every integer multipole with the vectorized
//      linear interpolation of limber_fill_interp;
//   3. Legendre-sum against the bin-averaged Glpm kernels (hoisted
//      restrict pointers and a SIMD reduction, as in xi_pm_tomo);
//   4. normalize by xi_pm(theta).
//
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
// Thread safety: call outside parallel regions. The static work arrays
// dCgrid and cx are shared by every caller, and the function opens its
// own OpenMP loops.
//
// Side effects:
//   - rebuilds the static kernels and work arrays above on an
//     Ntable.random or tomography-size change
//   - for k inside the grid, builds (or reuses) the cached
//     dC_ss_dlnk_tomo_limber table and the xi_pm_tomo tables, both
//     single-threaded
//   - the first call of set_bin_average fills that function's static
//     Legendre tables (hence its serial edge loop)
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
//   (k <= 0 and NaN included)
// ---------------------------------------------------------------------------
double** dlnxi_dlnk_pm_tomo_nointerp(
    const double k    // wavenumber in (Mpc/h)^-1
  ) // returns [2][NSIZE*Ntheta] (caller frees): [0] = xi+, [1] = xi-
{
  validate_real_space_shear_response(__func__);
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
    log_fatal("Ntable.Ntheta not initialized");
    exit(1);
  }
  const int NSIZE = tomo.shear_Npowerspectra;
  if (NULL == Glpm ||
      NSIZE != NSIZE_alloc ||
      fdiff2(cache[4], Ntable.random))
  {
    if (NULL != Glpm) {
      free(Glpm);
    }
    Glpm = (double***) malloc3d(2, Ntable.Ntheta, Ntable.LMAX);
    
    double*** P = (double***) malloc3d(4, Ntable.Ntheta, Ntable.LMAX + 1);
    double** Pmin  = P[0];
    double** Pmax  = P[1];
    double** dPmin = P[2];
    double** dPmax = P[3];

    double xmin[Ntable.Ntheta];
    double xmax[Ntable.Ntheta];
    for (int i=0; i<Ntable.Ntheta; i++)
    { // Cocoa: do not thread (static variables inside set_bin_average
      // are initialized on first call)
      bin_avg avg = set_bin_average(i, 0);
      xmin[i] = avg.xmin;
      xmax[i] = avg.xmax;
    }

    // the edge values, threaded over (angular bin, l): after the serial
    // first call above set_bin_average only reads its tables, and each
    // entry writes its own four slots
    #pragma omp parallel for collapse(2) schedule(static)
    for (int i=0; i<Ntable.Ntheta; i++) {
      for (int l=0; l<(Ntable.LMAX+1); l++) {
        bin_avg avg   = set_bin_average(i, l);
        Pmin[i][l]  = avg.Pmin;
        Pmax[i][l]  = avg.Pmax;
        dPmin[i][l] = avg.dPmin;
        dPmax[i][l] = avg.dPmax;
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
    // the bin width - hence the trailing /(xmin - xmax).
    //
    // xmin = cos(theta) at the bin's lower angular edge and xmax at the
    // upper (cosine reverses the order, so xmin > xmax).
    //
    // Symbols:
    //   - P_l(x): the Legendre polynomial of degree l at x = cos(theta)
    //   - dP_l: its derivative dP_l/dx
    //   - d^l_{2,+2} and d^l_{2,-2}: the Wigner small-d functions, the
    //     angular kernels that carry a spin-2 field such as shear from
    //     multipole l to angle theta (P_l plays this role for a scalar
    //     field); xi_+ is built on d^l_{2,+2}, xi_- on d^l_{2,-2}
    //
    // Every term reduces, via Legendre recurrences, to P_l and dP_l at
    // the two edges - the Pmin/Pmax/dPmin/dPmax arrays above.
    //
    // The two formulas differ only in the sign of their last two terms
    // (the d^l_{2,+2} vs d^l_{2,-2} parts of the spin-2 kernel).
    // Identical to the kernels xi_pm_tomo sums against - see the
    // derivation block inside xi_pm_tomo (cosmo2D.c).
    #pragma omp parallel for collapse(2) schedule(static)
    for (int i=0; i<Ntable.Ntheta; i++) {
      for (int l=lmin; l<Ntable.LMAX; l++) {
        Glpm[0][i][l] = (2.*l+1)/(2.*M_PI*l*l*(l+1)*(l+1))*(
          -l*(l-1.)/2*(l+2./(2*l+1)) * (Pmin[i][l-1]-Pmax[i][l-1])
          -l*(l-1.)*(2.-l)/2 * (xmin[i]*Pmin[i][l]-xmax[i]*Pmax[i][l])
          +l*(l-1.)/(2.*l+1) * (Pmin[i][l+1]-Pmax[i][l+1])
          +(4-l)*(dPmin[i][l]-dPmax[i][l])
          +(l+2)*(xmin[i]*dPmin[i][l-1] - xmax[i]*dPmax[i][l-1]
                   - Pmin[i][l-1] + Pmax[i][l-1])
          +2*(l-1)*(xmin[i]*dPmin[i][l] - xmax[i]*dPmax[i][l]
                     - Pmin[i][l] + Pmax[i][l])
          -2*(l+2)*(dPmin[i][l-1]-dPmax[i][l-1])
        )/(xmin[i]-xmax[i]);

        Glpm[1][i][l] = (2.*l+1)/(2.*M_PI*l*l*(l+1)*(l+1))*(
          -l*(l-1.)/2*(l+2./(2*l+1)) * (Pmin[i][l-1]-Pmax[i][l-1])
          -l*(l-1.)*(2.-l)/2 * (xmin[i]*Pmin[i][l]-xmax[i]*Pmax[i][l])
          +l*(l-1.)/(2.*l+1)* (Pmin[i][l+1]-Pmax[i][l+1])
          +(4-l)*(dPmin[i][l]-dPmax[i][l])
          +(l+2)*(xmin[i]*dPmin[i][l-1] - xmax[i]*dPmax[i][l-1]
                   - Pmin[i][l-1] + Pmax[i][l-1])
          -2*(l-1)*(xmin[i]*dPmin[i][l] - xmax[i]*dPmax[i][l]
                     - Pmin[i][l] + Pmax[i][l])
          +2*(l+2)*(dPmin[i][l-1]-dPmax[i][l-1])
          )/(xmin[i]-xmax[i]);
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
    dCgrid = (double***) malloc3d(2, NSIZE, Ntable.N_ell[NODES_DENSE]);
    zero3d(dCgrid, 2, NSIZE, Ntable.N_ell[NODES_DENSE]);
    if (NULL != cx) {
      free(cx);
    }
    cx = (double***) malloc3d(2, NSIZE, Ntable.LMAX);
    zero3d(cx, 2, NSIZE, Ntable.LMAX);
    NSIZE_alloc = NSIZE;
    cache[4] = Ntable.random;
  }

  // the output, zeroed, threaded over (xi component, pair, angular bin)
  // with one slot per iteration; a k outside the grid returns it as is
  double** ans = (double**) malloc2d(2, NSIZE*Ntable.Ntheta);
  #pragma omp parallel for collapse(3) schedule(static)
  for (int p=0; p<2; p++) {
    for (int nz=0; nz<NSIZE; nz++) {
      for (int i=0; i<Ntable.Ntheta; i++) {
        const int flat_idx = nz * Ntable.Ntheta + i;
        ans[p][flat_idx] = 0.0;
      }
    }
  }
  // a k <= 0 or NaN gives no finite ln k: both comparisons below fail
  // and the zeros above are returned
  const double lnk = log(k);
  if (lnk > log(Ntable.dCX_dlnk_k[RANGE_MIN]) &&
      lnk < log(Ntable.dCX_dlnk_k[RANGE_MAX])) {
    // build (or reuse) the cached dC table single-threaded before the
    // parallel loops below read it
    (void) dC_ss_dlnk_tomo_limber(k, (double) Ntable.LMIN_tab,
                                  Z1(0), Z2(0), 1);
    // dC_ss/dlnk at this k on the dC table's own multipole log-grid.
    // lnl_min/dlnl must reproduce the dC table's ln l grid
    // exactly: the exact-node read here, and limber_fill_interp's
    // inverse map below, rely on the two grids being the same
    const int nell = Ntable.N_ell[NODES_DENSE];
    const double lnl_min = 0.0; // ln(l = 1), first grid node
    const double dlnl = (log(Ntable.LMAX + 1.) - lnl_min)
                        / ((double) nell - 1.);
    // At fixed k the bilinear table read at an exact ell node is one
    // fixed-weight blend of the two bracketing k-rows - the same
    // weight k_frac for every (pair, ell) entry - so read the rows
    // through the dCss_ struct instead of one scalar lookup per
    // entry (cache-key checks, bin mapping, bilinear read, nell x
    // pairs times per k)
    const double k_pos = (log(k) - dCss_.grid.lnk_min)/dCss_.grid.dlnk;
    int k_idx = (int) k_pos;
    if (k_idx > dCss_.nlnk - 2) { // 1-ulp division overshoot near the top
      k_idx = dCss_.nlnk - 2;
    }
    const double k_frac = k_pos - k_idx;
    // SIMDe-vectorized fixed-weight blend (limber_krow_blend, the
    // limber_fill_interp companion), both planes per pair at once
    #pragma omp parallel for schedule(static)
    for (int nz=0; nz<NSIZE; nz++) {
      const double* r0[2] = {dCss_.tab[0][nz][k_idx], dCss_.tab[1][nz][k_idx]};
      const double* r1[2] = {dCss_.tab[0][nz][k_idx+1],
                             dCss_.tab[1][nz][k_idx+1]};
      double* out2[2] = {dCgrid[0][nz], dCgrid[1][nz]};
      limber_krow_blend(2, r0, r1, out2, k_frac, nell);
    }
    // gather onto every integer multipole (vectorized linear interpolation)
    #pragma omp parallel for schedule(static)
    for (int nz=0; nz<NSIZE; nz++) {
      const double* tab2[2] = {dCgrid[0][nz], dCgrid[1][nz]};
      double* out2[2] = {cx[0][nz], cx[1][nz]};
      limber_fill_interp(2, tab2, out2, lmin, Ntable.LMAX, ln_ell,
                         lnl_min, 1.0/dlnl, nell);
    }
    // the grouped xi+- sums of xi_pm_tomo (cosmo2D.c): same sums, 2 pairs
    // x 4 theta bins per pass over l instead of one (pair, theta) per pass
    legendre_sums_xipm(NSIZE, Ntable.Ntheta, lmin, Ntable.LMAX,
                       Glpm[0], Glpm[1], cx[0], cx[1], ans[0], ans[1]);
    // warm xi_pm_tomo's cached tables single-threaded (one call builds
    // both xi+ and xi-); the parallel loop below then only reads them
    (void) xi_pm_tomo(0, 0, Z1(0), Z2(0), 1);

    // the normalization, threaded over (xi component, pair, angular bin):
    // each iteration reads and rewrites its own slot of ans
    #pragma omp parallel for collapse(3) schedule(static)
    for (int p=0; p<2; p++) {
      for (int nz=0; nz<NSIZE; nz++) {
        for (int i=0; i<Ntable.Ntheta; i++) {
          const int flat_idx = nz * Ntable.Ntheta + i;
          // ans rows are p = 0 -> xi+, p = 1 -> xi-, while xi_pm_tomo
          // takes 1 = xi+, 0 = xi-: hence the 1 - p index flip (its
          // last argument is the limber flag, 1 = Limber).
          //
          // Double guard, as in the dlnC fill (cosmo2D.c): a derivative
          // at or below SCUTS_MIN_SIGNAL_ABS stays 0 without reading xi,
          // and such a small xi denominator maps to 0, so the ratio
          // never blows up where the signal vanishes
          const double dxipmdlnk = ans[p][flat_idx];
          if (fabs(ans[p][flat_idx])>SCUTS_MIN_SIGNAL_ABS) {
            const double xipm = xi_pm_tomo(1 - p, i, Z1(nz), Z2(nz), 1);
            ans[p][flat_idx] = (fabs(xipm) > SCUTS_MIN_SIGNAL_ABS) ?
                        dxipmdlnk/xipm : 0.0;
          }
          else {
            ans[p][flat_idx] = 0.0;
          }
        }
      }
    }
  }
  return ans;
}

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
// interpolate linearly in ln k and a k outside the grid (k <= 0 and NaN
// included) returns 0.
//
// Each nointerp call returns every pair and angular bin at one k. With
// the coarse ln k grid active (Ntable.dCX_dlnk_nlnk[NODES_COARSE], on
// by default) the fill calls it once per coarse node and a natural
// cubic spline in ln k upsamples every row onto the dense nodes;
// otherwise it calls it once per dense node.
//
// The two end nodes lie on the edges of the nointerp's open k
// interval, where it returns zeros.
//
// Cache invalidation:
// recomputes when any of these change:
//   cosmology.random, nuisance.random_photoz_shear, nuisance.random_ia,
//   redshift.random_shear, Ntable.random
// (allocation and grid limits rebuild on Ntable.random, or on a change
// of tomo.shear_Npowerspectra, which also forces a refill).
//
// Side effects: a key change refills the static table through
// dlnxi_dlnk_pm_tomo_nointerp, which builds (or reuses) the caches its
// header lists.
//
// Thread safety: the first call after a key change must run outside
// parallel regions (the refill writes static storage, and each
// nointerp call opens its own OpenMP loops); later calls only read and
// may run in parallel.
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
  validate_real_space_shear_response(__func__);
  static uint64_t cache[MAX_SIZE_ARRAYS];
  static double*** table = NULL;
  // cached ln k grid bounds and step
  static scuts_lnk_grid grid;
  static int nlnk;
  static int nkc = 0;     // used coarse ln k count (= nlnk when exact)
  static double dkc = 0.; // coarse grid spacing in ln k
  static int* qidx = NULL;      // fine node -> coarse interval (uniform
  static double* qdel = NULL;   //   grids: precomputed, no search)
  static double*** tabc = NULL; // coarse dlnxi values
  static double*** cspl = NULL; // natural-cubic-spline c coefficients
  const int NSIZE = tomo.shear_Npowerspectra;
  if (Ntable.Ntheta <= 0) {
    log_fatal("Ntable.Ntheta not initialized");
    exit(1);
  }
  // one row per shear pair: cache[5] holds the pair count of the tables
  if (NULL == table ||
      fdiff2(cache[4], Ntable.random) ||
      cache[5] != (uint64_t) NSIZE) {
    nlnk = Ntable.dCX_dlnk_nlnk[NODES_DENSE];
    grid.lnk_min = log(Ntable.dCX_dlnk_k[RANGE_MIN]);
    grid.lnk_max = log(Ntable.dCX_dlnk_k[RANGE_MAX]);
    grid.dlnk = (grid.lnk_max - grid.lnk_min) / ((double) nlnk - 1.);
    if (NULL != table) {
      free(table);
    }
    table = (double***) malloc3d(2, NSIZE*Ntable.Ntheta, nlnk);

    // Coarse-grid workspace: allocations live here, in the Ntable
    // rebuild block; the per-cosmology refill only fills.
    //
    // Unlike the dC tables (whose nodes are cheap), every ln k node of
    // this cache costs one full nointerp build - the expensive-node
    // case the coarse-exact + cubic-upsample pattern exists for.
    //
    // The same scale-cut k knob gates both grids
    // (Ntable.dCX_dlnk_nlnk[NODES_COARSE]; 0 or out of range = exact;
    // at least SCUTS_MIN_CUBIC_NODES = 4, the nodes a natural cubic
    // spline needs).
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

    // the coarse node count in use, its spacing and the fine -> coarse map
    const int nk_int = Ntable.dCX_dlnk_nlnk[NODES_COARSE];
    nkc = (nk_int >= SCUTS_MIN_CUBIC_NODES && nk_int < nlnk) ? nk_int : nlnk;
    dkc = (grid.lnk_max - grid.lnk_min) / ((double) nkc - 1.0);
    if (nkc < nlnk) {
      qidx = (int*) malloc1d_int(nlnk);
      qdel = (double*) malloc1d(nlnk);
      for (int i_lnk=0; i_lnk<nlnk; i_lnk++) {
        // fine node i_lnk -> its coarse interval and offset: both grids
        // are uniform in ln k with shared endpoints, so the map is
        // arithmetic and a cast, clamped onto the last interval
        // against a 1-ulp division overshoot near the top endpoint
        const double grid_pos = (double) i_lnk * grid.dlnk / dkc;
        int j = (int) grid_pos;
        if (j > nkc - 2) {
          j = nkc - 2;
        }
        qidx[i_lnk] = j;
        qdel[i_lnk] = (grid_pos - j) * dkc;
      }
      tabc = (double***) malloc3d(2, NSIZE*Ntable.Ntheta, nkc);
      cspl = (double***) malloc3d(2, NSIZE*Ntable.Ntheta, nkc);
    }
  }

  // the refill, on any change of the keys listed in the header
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
      // the i_lnk loop stays serial: every nointerp call runs its own
      // OpenMP-parallel fills inside, so threading it here would
      // only nest parallel regions
      for (int i_lnk=0; i_lnk<nkc; i_lnk++) {
        double** tmp =
            dlnxi_dlnk_pm_tomo_nointerp(exp(grid.lnk_min + i_lnk*dkc));
        for (int p=0; p<2; p++) {
          for (int nz=0; nz<NSIZE; nz++) {
            for (int i=0; i<Ntable.Ntheta; i++) {
              const int flat_idx = nz * Ntable.Ntheta + i;
              tabc[p][flat_idx][i_lnk] = tmp[p][flat_idx];
            }
          }
        }
        free(tmp);
      }

      // the spline coefficients of every row, threaded over (xi
      // component, row): the rows are independent
      const int nrows = NSIZE*Ntable.Ntheta;
      #pragma omp parallel for collapse(2) schedule(static)
      for (int p=0; p<2; p++) {
        for (int flat_idx=0; flat_idx<nrows; flat_idx++) {
          spline_coeffs_uniform(tabc[p][flat_idx], nkc, dkc, cspl[p][flat_idx]);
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
      // (basics.c). In the code, y and cc are the row's y_j and c_j,
      // and qidx/qdel hold each fine node's coarse interval j and
      // offset u, precomputed once in the rebuild block.
      #pragma omp parallel for collapse(3) schedule(static)
      for (int p=0; p<2; p++) {
        for (int flat_idx=0; flat_idx<nrows; flat_idx++) {
          for (int i_lnk=0; i_lnk<nlnk; i_lnk++) {
            const double* restrict y = tabc[p][flat_idx];
            const double* restrict cc = cspl[p][flat_idx];
            const int j = qidx[i_lnk];
            const double b = (y[j+1] - y[j])/dkc
                             - dkc*(cc[j+1] + 2.0*cc[j])/3.0;
            const double d = (cc[j+1] - cc[j])/(3.0*dkc);
            table[p][flat_idx][i_lnk] =
                y[j] + qdel[i_lnk]*(b + qdel[i_lnk]*(cc[j] + qdel[i_lnk]*d));
          }
        }
      }
    }
    else {
      // exact build: one nointerp call per dense ln k node (the i_lnk
      // loop stays serial - each call parallelizes internally - and
      // each call returns every row at that node)
      for (int i_lnk=0; i_lnk<nlnk; i_lnk++) {
        double** tmp =
            dlnxi_dlnk_pm_tomo_nointerp(exp(grid.lnk_min + i_lnk*grid.dlnk));
        for (int p=0; p<2; p++) {
          for (int nz=0; nz<NSIZE; nz++) {
            for (int i=0; i<Ntable.Ntheta; i++) {
              const int flat_idx = nz * Ntable.Ntheta + i;
              table[p][flat_idx][i_lnk] = tmp[p][flat_idx];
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

  // the lookup: validate the angular bin and the pair, then one linear
  // read in ln k
  if (nt < 0 || nt > Ntable.Ntheta - 1) {
    log_fatal("error in selecting bin number nt = %d", nt);
    exit(1);
  }
  if (ni < 0 || ni > redshift.shear_nbin - 1 ||
      nj < 0 || nj > redshift.shear_nbin - 1) {
    log_fatal("error in selecting bin number (ni,nj) = [%d,%d]",ni,nj);
    exit(1);
  }
  const int ntomo = N_shear(ni, nj);
  const int flat_idx = ntomo*Ntable.Ntheta + nt;
  if (flat_idx < 0 || flat_idx > NSIZE*Ntable.Ntheta - 1) {
    log_fatal("internal logic error in selecting bin number");
    exit(1);
  }
  // k <= 0 or NaN has no logarithm: such a k lies outside the grid and
  // returns 0 before the log-grid read
  if (!(k > 0.0)) {
    return 0.0;
  }
  const double lnk = log(k);
  if (lnk < grid.lnk_min || lnk > grid.lnk_max) {
    return 0.0;
  }
  return interpol1d((pm > 0) ? table[0][flat_idx] : table[1][flat_idx],
                    nlnk, grid.lnk_min, grid.lnk_max, grid.dlnk, lnk);
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// physical mode cut-off (RF = response function): REAL SPACE
// Find kk such that RF(kk) = int_{-inf}^{ln kk} dlnk |dlnX/dlnk| = alpha.
// RF is normalized by its kk -> infinity value, so RF runs from 0 to 1,
// and alpha is the kept response fraction.
//
// The functions below tabulate RF(kmax, theta) on a kmax grid; the
// root-find for kk happens downstream (see the file preamble).
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// RF of xi_pm over kmax, exact from the tabulated response.
//
// RF(kmax) is the fraction of the total absolute log response below kmax,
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
// Vanishing-denominator guard: a full cumulative at or below
// SCUTS_MIN_RESPONSE_NORM (cosmo2D_scuts.h) writes 0, never 0/0 = NaN.
// The xi_+/- responses mix the EE rows into every entry, so this
// happens only where the tabulated response is identically zero.
//
// Cache invalidation:
// none (stateless); each call first builds (or reuses) the cached
// dlnxi table with one single-threaded read, and the parallel rows
// then sample it read-only.
//
// Side effects: the warm-up read may refill the dlnxi_dlnk_pm_tomo
// cache (and, through it, the caches dlnxi_dlnk_pm_tomo_nointerp
// builds); otherwise only table is written.
//
// Thread safety: call outside parallel regions; after the serial
// warm-up the function opens its own parallel region.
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
  validate_real_space_shear_response(__func__);
  if (nkmax <= 0) {
    log_fatal("nkmax = %d must be positive", nkmax);
    exit(1);
  }
  if (0 == Ntable.Ntheta) {
    log_fatal("Ntable.Ntheta not initialized");
    exit(1);
  }
  // Reject invalid cuts before a worker converts their grid positions.
  for (int m=0; m<nkmax; m++) {
    if (!isfinite(lnkmaxx[m])) {
      log_fatal("%s: nonfinite ln kmax at %d", __func__, m);
      exit(1);
    }
  }
  const int nlnk = Ntable.dCX_dlnk_nlnk[NODES_DENSE];
  scuts_lnk_grid grid;
  double* kv = scuts_response_nodes(nlnk, &grid);
  const double lnk0 = grid.lnk_min;
  const double lnk1 = grid.lnk_max;
  const double dx = grid.dlnk;

  // build the k-cached dlnxi table single-threaded before the parallel
  // region below reads it
  (void) dlnxi_dlnk_pm_tomo(1.0, 1, 0, Z1(0), Z2(0));

  // OpenMP layout:
  //   - one parallel region; preallocated prof and cum rows
  //     belong to workers by thread number
  //   - the collapsed (xi_+/xi_-, pair, angular bin) loop hands out the
  //     rows in static chunks
  //   - a row reads the cached dlnxi table (built above, read-only
  //     here) and writes only table[sp][nz][m][nt] for its own
  //     (sp, nz, nt)
  int nworkers = 1;
#ifdef _OPENMP
  nworkers = omp_get_max_threads();
#endif
  double*** work = (double***) malloc3d(nworkers, 2, nlnk);
  #pragma omp parallel
  {
    int worker = 0;
#ifdef _OPENMP
    worker = omp_get_thread_num();
#endif
    double* prof = work[worker][0]; // response at each ln k node
    double* cum = work[worker][1]; // ordered prefix integral

    #pragma omp for collapse(3) schedule(static)
    for (int sp = 0; sp < 2; sp++) {       // 0 = xi_+, 1 = xi_-
      for (int nz = 0; nz < NSIZE; nz++) {
        for (int nt = 0; nt < Ntable.Ntheta; nt++) {
          const int Z1NZ = Z1(nz);
          const int Z2NZ = Z2(nz);
          const int pm = 1 - sp; // the lookup's flag: 1 = xi_+

          // the row's response at the grid's own ln k nodes
          for (int i_lnk = 0; i_lnk < nlnk; i_lnk++) {
            prof[i_lnk] = dlnxi_dlnk_pm_tomo(kv[i_lnk], pm, nt, Z1NZ, Z2NZ);
          }

          // its running integral, exact interval by interval; the last
          // entry is the RF denominator
          cum[0] = 0.0;
          for (int i_lnk = 1; i_lnk < nlnk; i_lnk++) {
            cum[i_lnk] = cum[i_lnk-1] +
                         scuts_abs_lin_full(prof[i_lnk-1], prof[i_lnk], dx);
          }
          const double total_abs_int = cum[nlnk-1];

          // RF at every kmax: the prefix up to the interval holding kmax
          // plus the cut last piece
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
              const double grid_pos = (lnk_max - lnk0)/dx;
              int j = (int) grid_pos; // interval's left node (uniform grid)
              if (j < 0) {
                j = 0;
              }
              if (j > nlnk - 2) { // 1-ulp division overshoot near lnk1
                j = nlnk - 2;
              }
              num = cum[j] +
                    scuts_abs_lin_part(prof[j], prof[j+1], dx,
                                       (grid_pos - j)*dx);
            }

            // the vanishing-denominator guard of the header
            table[sp][nz][m][nt] =
                (fabs(total_abs_int) > SCUTS_MIN_RESPONSE_NORM) ?
                num/total_abs_int : 0.0;
          }
        }
      }
    }

  } // end of the parallel region
  free(work);
  free(kv);
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// UV-FRACTION SCALE CUT: FOURIER C_gg (arXiv:2603.13031)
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
// Every gg engine implements the same split through the k window
// gg_kwin - Limber, FKEM and the low-rank non-Limber path - so a thin
// bin's radial modes, which Limber misses, count toward its UV part.
// gg_kwin is declared and documented in structs.h and defined in
// structs.c; set_gg_kwindow and unset_gg_kwindow (cosmo2D.c) switch it.
//
// The radial realization of the threshold differs by engine, though:
// the Limber sums apply each line-of-sight node's own kmax/D(a), while
// the non-Limber sums - and the Limber terms that must cancel them at
// high l - use one pivot threshold per bin or pair, kmax/D at the
// bin's mean redshift. The gg_kwin contract in structs.h explains why.
//
// One term needs care beyond the step: the one-loop white-noise
// constant, a power constant in k that the sigma4 subtractions of the
// quadratic-bias templates introduce and that the low-rank engine
// restores through its Limber splice.
//
// Under the window the IR part of that constant must be projected with
// the same finite-k kernel as the rest of the low-rank IR spectrum
// (C_gg_kwindow_white_noise_ells, nonlimber/cosmo2D_nonlimber_svd.c,
// whose header defines sigma4 and the constant).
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
// two things more (see C_gg_kwindow_white_noise_ells in
// nonlimber/cosmo2D_nonlimber_svd.c): the IR part receives the
// finite-k correction of the spliced white-noise constant, and the UV
// part is computed as full - IR, so IR + UV = full stays exact.
//
// Side effects: for kmax > 0 it turns the global k window gg_kwin on
// (set_gg_kwindow, cosmo2D.c) around the engine calls; the window is
// off when it returns. Each set and unset advances gg_kwin.nonce, the
// key of the cross-pair stash (structs.h).
//
// Thread safety: call outside parallel regions. gg_kwin is one global
// shared by every thread, and the engines open their own OpenMP loops.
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
    const double kmax,    // cut at z = 0 in h/Mpc; <= 0 = no window
    const int keep_ir,    // 1 = IR part, 0 = UV part
    const double* ells,   // band centers (length nell)
    const int nell,       // number of band centers
    double** out,         // output autos [clustering_Npowerspectra][nell]
    double** outx         // output pairs [gg_cross_npairs][nell] (or NULL)
  )
{
  if (!isfinite(kmax)) {
    log_fatal("C_gg_kwindow_tomo_ells: expected a finite kmax");
    exit(1);
  }
  const int NSIZE  = tomo.clustering_Npowerspectra;
  if (NSIZE <= 0 || NSIZE != redshift.clustering_nbin) {
    log_fatal("C_gg_kwindow_tomo_ells: clustering pair count "
              "must match the installed lens bins");
    exit(1);
  }
  const int npairs = get_gg_cross_npairs();
  if (npairs > 0 && NULL == outx) {
    log_fatal("C_gg_kwindow_tomo_ells: %d cross pairs and no output", npairs);
    exit(1);
  }

  // the low-rank non-Limber engine needs the white-noise handling below
  const int lowrank = (0 == like.adopt_limber[0] &&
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
    C_gg_kwindow_tomo_ells(SCUTS_NO_WINDOW_KMAX, 1, ells, nell, out, outx);
    C_gg_kwindow_tomo_ells(kmax, 1, ells, nell, ia, ix);

    // the UV parts: full minus IR, autos then pairs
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
    if (NULL != ix) {
      free(ix);
    }
    return;
  }

  // the direct path: the engine calls of the data-vector assembly, under
  // the window when kmax > 0
  if (kmax > 0.0) {
    set_gg_kwindow(kmax, keep_ir);
  }
  if (1 == like.adopt_limber[0]) {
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
    // nonlimber/cosmo2D_nonlimber_svd.c). Only the IR branch reaches
    // this point: the UV branch returned above with full - IR.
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
//
// For the same reason a zero denominator means both sectors vanish (the
// fraction is then 0); a zero total alone does not imply it.
//
// The fractions diagnose the model at its evaluated cosmology and
// nuisances - they bound neither arbitrary omitted contributions nor
// derivatives of terms whose fiducial value is zero.
//
// Downstream analyses use them to decide which data and covariance
// rows enter a likelihood; the selected rows are then fixed, and the
// full theory is evaluated on them with no window.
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
// < 1, ells positive and strictly ascending; violations are fatal.
//
// Side effects: those of C_gg_kwindow_tomo_ells (see its header), once
// without the window and once per kmax: gg_kwin is off when it returns.
// Thread safety: call outside parallel regions.
//
// Parameters:
//   kmax   - the cuts at z = 0 in h/Mpc, ascending (length nkmax)
//   nkmax  - number of cuts
//   alpha  - the UV fraction allowed (0.05 in the paper's baseline)
//   ells   - band centers, ascending (length nell)
//   nell   - number of band centers
//   full   - output [NSIZE + npairs][nell], the full spectra C_l (no k
//            window)
//   ir     - output [nkmax][NSIZE + npairs][nell], the IR parts C_l^IR:
//            ir[m] keeps the modes k <= kmax[m]/D(z)
//   uvfrac - output [nkmax][NSIZE + npairs][nell], the UV fractions
//            |C_l^UV|/(|C_l^UV| + |C_l^IR|), dimensionless, in [0, 1]
//   nkeep  - output [nkmax][NSIZE + npairs], the number of bands kept:
//            bands 0 .. nkeep - 1 (a prefix in l)
// ---------------------------------------------------------------------------
void gg_scale_cuts_tomo_ells_work(
    const double* kmax,   // cuts at z = 0 in h/Mpc, ascending (nkmax)
    const int nkmax,      // number of cuts
    const double alpha,   // allowed UV fraction
    const double* ells,   // band centers, ascending (nell)
    const int nell,       // number of band centers
    double** full,        // out: full C_l^gg [NSIZE + npairs][nell]
    double*** ir,         // out: C_l^IR [nkmax][NSIZE + npairs][nell]
    double*** uvfrac,     // out: UV fraction [nkmax][NSIZE + npairs][nell]
    int** nkeep           // out: kept-band count [nkmax][NSIZE + npairs]
  )
{
  // validation, fatal on failure: the checks the header lists
  if (nkmax < 1) {
    log_fatal("gg_scale_cuts_tomo_ells_work: no kmax");
    exit(1);
  }
  for (int m=0; m<nkmax; m++) {
    if (!isfinite(kmax[m]) || !(kmax[m] > 0.0) ||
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

  if (nell < 1 || !isfinite(ells[0]) || !(ells[0] > 0.0)) {
    log_fatal("gg_scale_cuts_tomo_ells_work: invalid band centers");
    exit(1);
  }
  for (int i=1; i<nell; i++) {
    if (!isfinite(ells[i]) || !(ells[i] > ells[i-1])) {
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

  C_gg_kwindow_tomo_ells(SCUTS_NO_WINDOW_KMAX, 1, ells, nell, ca, cx);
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
  if (NULL != cx) {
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
// UV-FRACTION SCALE CUT: FOURIER C_ss AND C_gs (arXiv:2603.13031)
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
// and the same k window gg_kwin (structs.h), which serves these engines
// despite the gg_ prefix of its names.
//
// The criterion matters most for shear: the lensing efficiency spans
// the whole line of sight from the observer to the source, so one
// multipole l collects 3D modes k = (l + 1/2)/chi from a decade or more
// of wavenumbers, and a sharp cut in k never maps onto a sharp cut in
// l. GGL sits between gg and ss: one narrow lens kernel, one broad
// lensing kernel.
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

// Shear uses the growth factor at each integration node. It needs
// neither lens means nor thresholds for galaxy pairs.
static void set_ss_kwindow(const double kmax, const int keep_ir)
{
  unset_gg_kwindow();
  if (kmax <= 0.0) {
    return;
  }
  if (0 != keep_ir && 1 != keep_ir) {
    log_fatal("invalid k window keep_ir = %d (0 or 1)", keep_ir);
    exit(1);
  }
  gg_kwin.kmax = kmax;
  gg_kwin.keep_ir = keep_ir;
  gg_kwin.active = 2;
}

// ---------------------------------------------------------------------------
// The Fourier cosmic-shear EE spectra of every source pair with or
// without the k window. It runs the call of the data-vector assembly
// (C_ss_tomo_limber_nointerp_ells, Limber), so with kmax <= 0 it returns
// the data vector's own spectra, before the shear calibration and the
// mask. The BB output of the engine goes into scratch and is discarded.
//
// Side effects: for kmax > 0 it turns the global k window gg_kwin on
// (set_ss_kwindow above) around the engine calls; the window is
// off when it returns. Each set and unset advances gg_kwin.nonce, the
// key of the cross-pair stash (structs.h).
//
// Thread safety: call outside parallel regions. gg_kwin is one global
// shared by every thread, and the engines open their own OpenMP loops.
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
    const double kmax,    // cut at z = 0 in h/Mpc; <= 0 = no window
    const int keep_ir,    // 1 = IR part, 0 = UV part
    const double* ells,   // band centers (length nell)
    const int nell,       // number of band centers
    double** out_EE       // out: C_l^EE (full, IR or UV part)
                          // [shear_Npowerspectra][nell]
  )
{
  if (!isfinite(kmax)) {
    log_fatal("C_ss_kwindow_tomo_ells: expected a finite kmax");
    exit(1);
  }
  const int NSIZE = tomo.shear_Npowerspectra;
  if (NSIZE <= 0) {
    log_fatal("C_ss_kwindow_tomo_ells: shear_Npowerspectra = %d", NSIZE);
    exit(1);
  }
  double** out_BB = (double**) malloc2d(NSIZE, nell);
  set_ss_kwindow(kmax, keep_ir);
  C_ss_tomo_limber_nointerp_ells(ells, nell, NSIZE, out_EE, out_BB);
  unset_gg_kwindow();
  free(out_BB);
}

// ---------------------------------------------------------------------------
// The Fourier galaxy-galaxy lensing spectra of every ggl pair with or
// without the k window, along the engine the likelihood selected
// (like.adopt_limber[1]: Limber at every band center, or FKEM
// below LMAX_NOLIMBER), with the calls of the data-vector assembly. With
// kmax <= 0 it returns the data vector's own spectra, before the shear
// calibration and the mask.
//
// Side effects: for kmax > 0 it turns the global k window gg_kwin on
// (set_gg_kwindow, cosmo2D.c) around the engine calls; the window is
// off when it returns. Each set and unset advances gg_kwin.nonce, the
// key of the cross-pair stash (structs.h).
//
// Thread safety: call outside parallel regions. gg_kwin is one global
// shared by every thread, and the engines open their own OpenMP loops.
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
    const double kmax,    // cut at z = 0 in h/Mpc; <= 0 = no window
    const int keep_ir,    // 1 = IR part, 0 = UV part
    const double* ells,   // band centers (length nell)
    const int nell,       // number of band centers
    double** out          // out: C_l^gs (full, IR or UV part)
                          // [ggl_Npowerspectra][nell]
  )
{
  if (!isfinite(kmax)) {
    log_fatal("C_gs_kwindow_tomo_ells: expected a finite kmax");
    exit(1);
  }
  const int NSIZE = tomo.ggl_Npowerspectra;
  if (NSIZE <= 0) {
    log_fatal("C_gs_kwindow_tomo_ells: ggl_Npowerspectra = %d", NSIZE);
    exit(1);
  }
  if (kmax > 0.0) {
    set_gg_kwindow(kmax, keep_ir);
  }
  if (1 == like.adopt_limber[1]) {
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
// < 1, ells positive and strictly ascending; violations are fatal.
//
// Side effects: those of C_ss_kwindow_tomo_ells (see its header), once
// without the window and once per kmax: gg_kwin is off when it returns.
// Thread safety: call outside parallel regions.
//
// Parameters:
//   kmax   - the cuts at z = 0 in h/Mpc, ascending (length nkmax)
//   nkmax  - number of cuts
//   alpha  - the UV fraction allowed (0.05 in the paper's baseline)
//   ells   - band centers, ascending (length nell)
//   nell   - number of band centers
//   full   - output [shear_Npowerspectra][nell], the full spectra C_l^EE
//            (no k window)
//   ir     - output [nkmax][shear_Npowerspectra][nell], the IR parts
//            C_l^IR: ir[m] keeps the modes k <= kmax[m]/D(z)
//   uvfrac - output [nkmax][shear_Npowerspectra][nell], the UV fractions
//            |C_l^UV|/(|C_l^UV| + |C_l^IR|), dimensionless, in [0, 1]
//   nkeep  - output [nkmax][shear_Npowerspectra], the number of bands
//            kept: bands 0 .. nkeep - 1 (a prefix in l)
// ---------------------------------------------------------------------------
void ss_scale_cuts_tomo_ells_work(
    const double* kmax,   // cuts at z = 0 in h/Mpc, ascending (nkmax)
    const int nkmax,      // number of cuts
    const double alpha,   // allowed UV fraction
    const double* ells,   // band centers, ascending (nell)
    const int nell,       // number of band centers
    double** full,        // out: full C_l^EE [shear_Npowerspectra][nell]
    double*** ir,         // out: C_l^IR [nkmax][shear_Npowerspectra][nell]
    double*** uvfrac,     // out: UV fraction [nkmax][shear_Npowerspectra][nell]
    int** nkeep           // out: kept-band count [nkmax][shear_Npowerspectra]
  )
{
  // validation, fatal on failure: the checks the header lists
  if (nkmax < 1) {
    log_fatal("ss_scale_cuts_tomo_ells_work: no kmax");
    exit(1);
  }
  for (int m=0; m<nkmax; m++) {
    if (!isfinite(kmax[m]) || !(kmax[m] > 0.0) ||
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

  if (nell < 1 || !isfinite(ells[0]) || !(ells[0] > 0.0)) {
    log_fatal("ss_scale_cuts_tomo_ells_work: invalid band centers");
    exit(1);
  }
  for (int i=1; i<nell; i++) {
    if (!isfinite(ells[i]) || !(ells[i] > ells[i-1])) {
      log_fatal("ss_scale_cuts_tomo_ells_work: band centers must be "
                "strictly ascending");
      exit(1);
    }
  }
  const int NSPEC = tomo.shear_Npowerspectra;

  // the spectra of one evaluation, filled by the driver
  double** cs = (double**) malloc2d(NSPEC, nell);

  C_ss_kwindow_tomo_ells(SCUTS_NO_WINDOW_KMAX, 1, ells, nell, cs);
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
// < 1, ells positive and strictly ascending; violations are fatal.
//
// Side effects: those of C_gs_kwindow_tomo_ells (see its header), once
// without the window and once per kmax: gg_kwin is off when it returns.
// Thread safety: call outside parallel regions.
//
// Parameters:
//   kmax   - the cuts at z = 0 in h/Mpc, ascending (length nkmax)
//   nkmax  - number of cuts
//   alpha  - the UV fraction allowed (0.05 in the paper's baseline)
//   ells   - band centers, ascending (length nell)
//   nell   - number of band centers
//   full   - output [ggl_Npowerspectra][nell], the full spectra C_l^gs
//            (no k window)
//   ir     - output [nkmax][ggl_Npowerspectra][nell], the IR parts
//            C_l^IR: ir[m] keeps the modes k <= kmax[m]/D(z)
//   uvfrac - output [nkmax][ggl_Npowerspectra][nell], the UV fractions
//            |C_l^UV|/(|C_l^UV| + |C_l^IR|), dimensionless, in [0, 1]
//   nkeep  - output [nkmax][ggl_Npowerspectra], the number of bands
//            kept: bands 0 .. nkeep - 1 (a prefix in l)
// ---------------------------------------------------------------------------
void gs_scale_cuts_tomo_ells_work(
    const double* kmax,   // cuts at z = 0 in h/Mpc, ascending (nkmax)
    const int nkmax,      // number of cuts
    const double alpha,   // allowed UV fraction
    const double* ells,   // band centers, ascending (nell)
    const int nell,       // number of band centers
    double** full,        // out: full C_l^gs [ggl_Npowerspectra][nell]
    double*** ir,         // out: C_l^IR [nkmax][ggl_Npowerspectra][nell]
    double*** uvfrac,     // out: UV fraction [nkmax][ggl_Npowerspectra][nell]
    int** nkeep           // out: kept-band count [nkmax][ggl_Npowerspectra]
  )
{
  // validation, fatal on failure: the checks the header lists
  if (nkmax < 1) {
    log_fatal("gs_scale_cuts_tomo_ells_work: no kmax");
    exit(1);
  }
  for (int m=0; m<nkmax; m++) {
    if (!isfinite(kmax[m]) || !(kmax[m] > 0.0) ||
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

  if (nell < 1 || !isfinite(ells[0]) || !(ells[0] > 0.0)) {
    log_fatal("gs_scale_cuts_tomo_ells_work: invalid band centers");
    exit(1);
  }
  for (int i=1; i<nell; i++) {
    if (!isfinite(ells[i]) || !(ells[i] > ells[i-1])) {
      log_fatal("gs_scale_cuts_tomo_ells_work: band centers must be "
                "strictly ascending");
      exit(1);
    }
  }
  const int NSPEC = tomo.ggl_Npowerspectra;

  // the spectra of one evaluation, filled by the driver
  double** cs = (double**) malloc2d(NSPEC, nell);

  C_gs_kwindow_tomo_ells(SCUTS_NO_WINDOW_KMAX, 1, ells, nell, cs);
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
// UV-FRACTION SCALE CUT: REAL-SPACE w_gg (arXiv:2603.13031)
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// The real-space version of the cut above, for the angular correlation
// function of galaxy clustering, w(theta).
//
// w_gg_tomo (cosmo2D.c) builds w(theta) as a sum over integer multipoles,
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
// under the window and can never hold windowed spectra.
//
// The non-Limber engines of w_gg_tomo, C_cl_tomo and C_cl_tomo_lowrank,
// continue converged bins from that table and refuse the window for the
// same reason. This driver owns its kernel Pl and its Limber table. It
// reads no cache of w_gg_tomo and writes none, so the data vector is
// untouched.
//
// The fill of C_l at every integer l follows the engine the likelihood
// selected (like.adopt_limber[0], use_lowrank_DD_GG); the cut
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
//     (Ntable.LMAX_NOLIMBER for FKEM, lowrank_DD_GG_lmax for the
//     low-rank engine) the C_l at every integer l come from
//     C_gg_kwindow_tomo_ells above, the window-aware Fourier entry of
//     the same engine; the Limber table fills the multipoles above.
//
//     At an integer the Fourier entry is exactly the non-Limber C_l
//     (its interpolation between integers drops out), and it brings
//     along what the window needs on the low-rank path: the white-noise
//     correction of the IR part and UV = full - IR.
//
// The Fourier entry has no early exit (tol = 0): every bin is computed
// non-Limber up to the cap. The non-Limber w_gg_tomo instead switches a
// bin to Limber once |C_l/C_l^limber - 1| < nonlimber_tolerance_gg()
// (Ntable.NL_tol_gg, 0.002 by default, scaled by the accuracy boost;
// 0 disables the switch), so the two full w(theta) can differ by that
// switching step.
//
// The cut takes its full w from this driver too, so w, w_IR and w_UV
// share one sequence.
//
// Every path that turns the window on turns it off again right after
// its spectra are computed.
//
// Side effects: for kmax > 0 it turns the global k window gg_kwin on
// (set_gg_kwindow, cosmo2D.c) around the engine calls; the window is
// off when it returns. Each set and unset advances gg_kwin.nonce, the
// key of the cross-pair stash (structs.h).
//
// Thread safety: call outside parallel regions. gg_kwin is one global
// shared by every thread, and the engines open their own OpenMP loops.
//
// Parameters:
//   kmax    - the cut at z = 0 in h/Mpc; kmax <= 0 = no window
//   keep_ir - 1 = IR part (k <= kmax/D(z)), 0 = UV part
//   w_vec   - output [clustering_nbin*Ntable.Ntheta], entry
//             nz*Ntheta + i = lens bin nz, angular bin i (the layout of
//             w_gg_tomo's cache)
// ---------------------------------------------------------------------------
void w_gg_kwindow_tomo(
    const double kmax,    // cut at z = 0 in h/Mpc; <= 0 = no window
    const int keep_ir,    // 1 = IR part, 0 = UV part
    double* w_vec         // output [clustering_nbin*Ntheta], nz*Ntheta + i
  )
{
  if (!isfinite(kmax)) {
    log_fatal("w_gg_kwindow_tomo: expected a finite kmax");
    exit(1);
  }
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
  const int limber = like.adopt_limber[0];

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
    bin_avg avg = set_bin_average(i, 0);
    xmin[i] = avg.xmin;
    xmax[i] = avg.xmax;
  }

  // the edge values, threaded over (angular bin, l): after the serial
  // first call set_bin_average only reads its tables, and each entry
  // writes its own Pmin and Pmax slots
  #pragma omp parallel for collapse(2) schedule(static)
  for (int i=0; i<Ntable.Ntheta; i++) {
    for (int l=0; l<(Ntable.LMAX+1); l++) {
      bin_avg avg = set_bin_average(i, l);
      Pmin[i][l] = avg.Pmin;
      Pmax[i][l] = avg.Pmax;
    }
  }

  for (int i=0; i<Ntable.Ntheta; i++) {
    for (int l=0; l<lmin; l++) {
      Pl[i][l] = 0.0;
    }
  }

  // the kernel, threaded over (theta bin, l): each entry writes its own Pl slot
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
  //   lnl_min = ln of the first node, lnl_max = ln of the last node,
  //   dlnl = the node spacing in ln l
  const int nell = Ntable.N_ell[NODES_DENSE];
  double lnl_min;
  double lnl_max;
  double dlnl;
  lnl_min = log(fmax(Ntable.LMIN_tab, 1.0));
  lnl_max = log(Ntable.LMAX + 1);
  dlnl = (lnl_max - lnl_min) / ((double) nell - 1.0);

  double* lx = (double*) malloc1d(nell);
  for (int i=0; i<nell; i++) {
    lx[i] = exp(lnl_min + i*dlnl);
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
    C_gg_tomo_limber_nointerp_batch(lmin, Ntable.LMIN_tab, NSIZE, Cl);
    lfill = Ntable.LMIN_tab;
  }
  unset_gg_kwindow();

  if (0 == limber) {
    // the cap of the engine the likelihood selected
    int cap = Ntable.LMAX_NOLIMBER;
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
    if (NULL != cx) {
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
                       lnl_min, 1.0/dlnl, nell);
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
// Side effects: those of w_gg_kwindow_tomo (see its header), once
// without the window and once per kmax: gg_kwin is off when it returns.
// Thread safety: call outside parallel regions.
//
// Parameters:
//   kmax   - the cuts at z = 0 in h/Mpc, ascending (length nkmax)
//   nkmax  - number of cuts
//   alpha  - the UV fraction allowed (0.05 in the paper's baseline)
//   full   - output [clustering_nbin][Ntheta], the full w(theta) (no k
//            window)
//   ir     - output [nkmax][clustering_nbin][Ntheta], the IR parts w_IR:
//            ir[m] keeps the modes k <= kmax[m]/D(z)
//   uvfrac - output [nkmax][clustering_nbin][Ntheta], the UV fractions
//            |w_UV|/(|w_UV| + |w_IR|), dimensionless, in [0, 1]
//   nkeep  - output [nkmax][clustering_nbin], the number of angular bins
//            kept: bins Ntheta - nkeep .. Ntheta - 1 (a suffix)
// ---------------------------------------------------------------------------
void w_gg_scale_cuts_tomo_work(
    const double* kmax,   // cuts at z = 0 in h/Mpc, ascending (nkmax)
    const int nkmax,      // number of cuts
    const double alpha,   // allowed UV fraction
    double** full,        // out: full w(theta) [clustering_nbin][Ntheta]
    double*** ir,         // out: w_IR [nkmax][clustering_nbin][Ntheta]
    double*** uvfrac,     // out: UV fraction [nkmax][clustering_nbin][Ntheta]
    int** nkeep           // out: kept-bin count [nkmax][clustering_nbin]
  )
{
  // validation, fatal on failure: the checks the header lists
  if (nkmax < 1) {
    log_fatal("w_gg_scale_cuts_tomo_work: no kmax");
    exit(1);
  }
  for (int m=0; m<nkmax; m++) {
    if (!isfinite(kmax[m]) || !(kmax[m] > 0.0) ||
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

  // the tomography and the angular binning must exist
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

  w_gg_kwindow_tomo(SCUTS_NO_WINDOW_KMAX, 1, wv);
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
