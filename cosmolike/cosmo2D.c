#define _GNU_SOURCE
#include <complex.h>
#include <limits.h>
#include <gsl/gsl_integration.h>
#include <gsl/gsl_math.h>
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>

#include "bias.h"
#include "basics.h"
#include "cosmo3D.h"
#include "cosmo2D.h"
#include "cosmolike/nonlimber/cosmo2D_nonlimber_fkem.h"
#include "cosmolike/nonlimber/cosmo2D_nonlimber_svd.h"
#include "cosmolike/nonlimber/cosmo2D_nonlimber.h"
#include "cosmolike/halo_model/halo.h"
#include "cosmolike/halo_model/halo_ia.h"
#include "IA.h"
#include "pt_cfastpt.h"
#include "radial_weights.h"
#include "redshift_spline.h"
#include "structs.h"
#include "log.c/src/log.h"

#include "simde/x86/avx2.h"
#include "simde/x86/fma.h"

// ---------------------------------------------------------------------------
// Base Gauss-Legendre orders of the Limber rules: ss_gl_order (shear),
// gs_gl_order (galaxy-shear) and gg_gl_order (galaxy clustering).
//
// The argument is the ladder index level = abs(Ntable.high_def_integration),
// which init_accuracy_boost sets from the yaml key integration_accuracy.
// The return value is the node count of one rule, that is, of one panel:
//   - levels 0 to 6 read the table; every higher level gets 8192 nodes;
//   - the caller scales the count by Ntable.integration_accuracy_<probe>
//     (malloc_gslint_glfixed_scaled).
//
// The three ladders differ only at the low levels:
//   - gs starts below ss (64 against 96) and agrees with it from level 1;
//   - gg runs one level ahead of ss through level 3.
//
// Equal counts do not give equal node densities. The ss rule covers the
// whole source range in one panel (shear_nodes, which can also raise its
// order at source cutoffs). The gs and gg rules cover the Limber range of
// one lens bin, in up to two panels (create_cosmo_nodes_lens).
//
// Levels 0 to 4 use only orders whose nodes GSL stores precomputed, and
// 1024 is the largest of them. So gg reaches 1024 at level 3 and keeps it
// at level 4. From level 5 on the three ladders agree, and GSL computes
// the nodes when it allocates the table.
// ---------------------------------------------------------------------------
static int ss_gl_order(const int level)
{
  if (level < 0) {
    log_fatal("ss_gl_order: invalid integration level %d", level);
    exit(1);
  }
  static const int order[] = {96, 128, 256, 512, 1024, 2048, 4096};
  return level < 7 ? order[level] : 8192;
}

static int gs_gl_order(const int level)
{
  if (level < 0) {
    log_fatal("gs_gl_order: invalid integration level %d", level);
    exit(1);
  }
  static const int order[] = {64, 128, 256, 512, 1024, 2048, 4096};
  return level < 7 ? order[level] : 8192;
}

static int gg_gl_order(const int level)
{
  if (level < 0) {
    log_fatal("gg_gl_order: invalid integration level %d", level);
    exit(1);
  }
  static const int order[] = {128, 256, 512, 1024, 1024, 2048, 4096};
  return level < 7 ? order[level] : 8192;
}

typedef struct {
  double log_min;
  double log_max;
  double spacing;
} cosmo2d_log_grid;

// ---------------------------------------------------------------------------
// cosmo2D.c: the projected two-point statistics of every probe - the
// angular power spectra C_l and their real-space transforms.
//
// How an observed angular spectrum emerges from this file, before any
// switch is read:
//
//   1. Radial weights. A probe sees the three-dimensional fields
//      through a kernel W(chi) along the line of sight, chi the
//      comoving distance. The normalized redshift distribution n(z)
//      becomes W_gal = n(z) dz/dchi for galaxy density, and lensing
//      gives the broad efficiency kernels W_kappa and W_mag
//      (radial_weights.c - whose headers also say which factors, such
//      as galaxy bias or the magnification amplitude, are applied by
//      the callers rather than inside the kernel).
//
//   2. Limber projection. At high multipole l, the spectrum of two
//      probes collapses to a single line-of-sight integral of their
//      two kernels against the 3D power spectrum evaluated at
//      k = (l + 1/2)/chi: the C_*_tomo_limber* families (ss, gs, gg),
//      with *_nointerp the direct quadratures and the
//      plain names their interpolation tables.
//
//   3. Non-Limber correction. For the narrow galaxy kernels the
//      Limber collapse fails at low l, so the gg and gs spectra keep
//      the full double-Bessel radial projection there, evaluated with
//      FFTLog and spliced to the Limber value above the switch
//      multipole. These engines are in nonlimber/: C_cl_tomo and
//      C_gs_tomo in nonlimber/cosmo2D_nonlimber_fkem.c, the low-rank
//      C_cl_tomo_lowrank in nonlimber/cosmo2D_nonlimber_svd.c.
//
//   4. Entry points. The Fourier data vectors call C_gg_tomo_ells and
//      C_gs_tomo_ells (nonlimber/cosmo2D_nonlimber_fkem.c) and the
//      *_nointerp_ells batches of this file at their band centers. The
//      real-space observables (w_gg_tomo, w_gammat_tomo, xi_pm_tomo)
//      run Legendre sums over tabulated C_l.
//
// The CMB-lensing spectra (gk, ks, kk) are in
// cmb_data_vector/cosmo2D_cmb.c and the cluster spectra in
// cluster_data_vector/cosmo2D_cluster.c.
//
// Units, as in cosmo3D.c (cosmology.coverH0 = c/H0 in Mpc/h):
//   - distances chi and f_K in c/H0 units;
//   - wavenumbers k in H0/c units (k in h/Mpc times coverH0);
//   - power spectra P(k, a) in (c/H0)^3 units.
// The scale-cut inputs are the exception: the ln k grid lnkx of
// dC_ss_dlnk_tomo_limber_work and the k-window kmax are in h/Mpc.
// ---------------------------------------------------------------------------

// The model switches this file reads are declared in structs.h and
// defined, with their resets, in structs.c: include_HOD_GX,
// include_halo_IA, use_lowrank_DD_GG (with lowrank_DD_GG_nrank and
// lowrank_DD_GG_lmax) and use_nonlinear_kaiser_GG. The compile-time RSD
// gates include_RSD_GS and include_RSD_GG are an enum in cosmo2D.h.
//
// - include_HOD_GX, include_halo_IA: the setters below, whose headers
//   say what each gate changes.
//
// - use_lowrank_DD_GG: the low-rank non-Limber gg engine (default off:
//   the FKEM path, bit for bit). Method and setter are in
//   nonlimber/cosmo2D_nonlimber_svd.c. In this file w_gg_tomo dispatches
//   on it; the Fourier entry C_gg_tomo_ells does too.
//
// - use_nonlinear_kaiser_GG: one-loop velocity spectra in the RSD rows
//   of the non-Limber gg engines (default off: the linear Kaiser terms,
//   bit for bit). Rows and setter are in nonlimber/cosmo2D_nonlimber.h
//   and nonlimber/cosmo2D_nonlimber.c; the Limber limit that cancels
//   them at high l is nl_kaiser_limber below.


// ---------------------------------------------------------------------------
// Runtime switch of include_HOD_GX (bias_interface.cpp
// init_include_HOD_GX; the likelihoods read the yaml key of the same
// name), 0 or 1, 0 by default.
//
// With 1, the galaxy probes use halo-model (HOD) galaxy power: gg reads
// p_gg/p_gm and gs reads p_gm from halo_model/halo.c. These paths are
// Limber only, with no RSD and no one-loop bias, and gs is NLA only.
// The gk batch of cmb_data_vector/cosmo2D_cmb.c stops with a message.
//
// Cache keys: the C_l^gg and C_l^gs interpolation tables and the
// real-space w_gammat_tomo and w_gg_tomo key their caches on the flag,
// so flipping it rebuilds them on the next read. init_include_HOD_GX
// also redraws nuisance.random_galaxy_bias on a flip, a key of every
// galaxy-bias consumer.
//
// Side effects: sets the global include_HOD_GX. An invalid flag, or
// flag = 1 with use_lowrank_DD_GG or use_nonlinear_kaiser_GG on, ends
// the process with exit(1).
// Thread safety: call outside parallel regions.
//
// Parameters:
//   flag - 0 (perturbative-bias galaxies) or 1 (HOD galaxies)
// ---------------------------------------------------------------------------
void set_include_HOD_GX(const int flag)
{
  if (0 != flag && 1 != flag) {
    log_fatal("invalid include_HOD_GX = %d (0 or 1)", flag);
    exit(1);
  }
  // the reverse order of the include_HOD_GX = 0 checks in
  // set_lowrank_DD_GG (nonlimber/cosmo2D_nonlimber_svd.c) and
  // set_nonlinear_kaiser_GG (nonlimber/cosmo2D_nonlimber.c): an
  // incompatibility must be refused whichever flag arrives second.
  //
  // Without this check, switching HOD galaxies on under a running engine
  // would let the nlk gate of the non-Limber cores
  // (nonlimber/cosmo2D_nonlimber_fkem.c) drop the nonlinear Kaiser rows
  // from the next data vector without a message.
  if (1 == flag && 1 == use_lowrank_DD_GG) {
    log_fatal("include_HOD_GX = 1 requires use_lowrank_DD_GG = 0");
    exit(1);
  }
  if (1 == flag && 1 == use_nonlinear_kaiser_GG) {
    log_fatal("include_HOD_GX = 1 requires use_nonlinear_kaiser_GG = 0");
    exit(1);
  }
  include_HOD_GX = flag;
}


// ---------------------------------------------------------------------------
// Runtime switch of include_halo_IA (IA_interface.cpp
// init_include_halo_IA; yaml key of the same name), 0 or 1, 0 by default.
//
// With 1, the Limber ss and gs engines use the halo-model intrinsic
// alignments of Fortuna et al. 2021 (the ia_* readers of
// halo_model/halo_ia.c): the NLA 2-halo term of red centrals times
// f_rc(a) and the 2-halo window f_2h(k), plus the satellite 1-halo terms.
//
// Supported: the NLA model and perturbative-bias galaxies only. The ks
// engine of cmb_data_vector/cosmo2D_cmb.c, the non-Limber gs of
// nonlimber/cosmo2D_nonlimber_fkem.c, the scale-cut responses and the
// scale-cut k window stop with a message.
//
// Cache keys: the C_ss and C_gs interpolation tables and the real-space
// xi_pm_tomo and w_gammat_tomo key their caches on the flag and on
// nuisance.random_ia_halo.
//
// Side effects: sets the global include_halo_IA; an invalid flag ends
// the process with exit(1).
// Thread safety: call outside parallel regions.
//
// Parameters:
//   flag - 0 (no halo-model IA) or 1 (the halo-model IA above)
// ---------------------------------------------------------------------------
void set_include_halo_IA(const int flag)
{
  if (0 != flag && 1 != flag) {
    log_fatal("invalid include_halo_IA = %d (0 or 1)", flag);
    exit(1);
  }
  include_halo_IA = flag;
}


// The Limber limit of the nonlinear Kaiser loop parts at one node: equal
// times, so every growth ordering of get_FPT_kaiser's spectra is D^4,
//
//   tdt = D^4 (P22_dt + A_t + A_d)   (density x velocity, per f)
//   ttt = D^4 (P22_tt + 2 A_t)       (velocity x velocity, per f^2),
//
// at k in H0/c units; zero outside the FPTkaiser table. The Limber
// linear terms subtract them (with the W_RSD kernel, which carries f),
// so the FFTLog loop rows cancel at high l exactly as the linear
// Kaiser rows do. With N[.] the exact FFTLog projection and L[.] the
// engine's Limber sum, the flag therefore turns
//
//   C = N[lin] + L[halofit] - L[lin]          (flag 0)
// into
//   C = N[lin + loop] + L[halofit] - L[lin + loop],
//
// and the FKEM hand-off of the RSD rows - L[halofit] minus the linear
// Limber term - stays in place, neither dropped nor counted twice.
// get_FPT_kaiser must have run (serially) for this cosmology.
//
// Thread safety: it only reads the FPTkaiser tables, so the parallel
// node loops of the gg engines may call it.
//
// Parameters:
//   k   - Limber wavenumber, H0/c units
//   D   - growth factor at the node
//   tdt - output: density x velocity loop (0 outside the table)
//   ttt - output: velocity x velocity loop (0 outside the table)
static inline void nl_kaiser_limber(
    const double k,      // Limber wavenumber, H0/c units
    const double D,      // growth factor at the node
    double* const tdt,   // out: density x velocity loop
    double* const ttt    // out: velocity x velocity loop
  )
{
  const double lnkmin = log(FPTkaiser.krange[RANGE_MIN]);
  const double lnkmax = log(FPTkaiser.krange[RANGE_MAX]);
  const double dlnk   = (lnkmax - lnkmin)/FPTkaiser.N;
  const double lnk    = log(k);

  // outside the FPTkaiser table the loop parts are zero
  if (lnk < lnkmin || lnk > lnkmax) {
    *tdt = 0.0;
    *ttt = 0.0;
    return;
  }

  // the four loop spectra at ln k
  const int N = FPTkaiser.N;
  double t[4]; // P22_dt, P22_tt, A_d, A_t
  for (int m=0; m<4; m++) {
    t[m] = interpol1d(FPTkaiser.tab[m], N, lnkmin, lnkmax, dlnk, lnk);
  }

  // equal times: every growth ordering is D^4
  const double D4 = D*D*D*D;
  *tdt = D4*(t[0] + t[3] + t[2]);
  *ttt = D4*(t[1] + 2.0*t[3]);
}

// Refuse a path that has no halo-model IA implementation: with
// include_halo_IA = 1 it logs the caller's name and ends the process
// with exit(1); with 0 it returns.
//
// Parameters:
//   where - name of the calling function, printed in the message
static void halo_IA_unsupported(const char* where)
{
  if (1 == include_halo_IA) {
    log_fatal("include_halo_IA = 1 is not implemented in %s", where);
    exit(1);
  }
}

// ---------------------------------------------------------------------------
// Check whether any lens bin has nonzero second-order galaxy bias (b2).
//
// Used to guard the allocation and computation of FPTbias one-loop kernels
// (d1d2, d1s2, d1p3) and the higher-derivative counterterm (bk*k^2*PK) in
// the GS and GG probes.
//
// Returns:
//   1 if one-loop galaxy bias corrections should be computed (at least
//   one bin has nuisance.gb[GB_B2][i] != 0), 0 otherwise
// ---------------------------------------------------------------------------
int has_b2_galaxies(void) {
  int res = 0;
  for (int i=0; i<redshift.clustering_nbin; i++) {
    if (nuisance.gb[GB_B2][i]) {
      res = 1;
    }
  }
  return res;
}

// ---------------------------------------------------------------------------
// Check whether any lens bin has a nonzero redshift-space counterterm
// alpha_2 (galpha2 in bias.c, which states the convention of Maus et
// al. 2024, arXiv:2404.07312: the term adds
// (b1 + f mu^2) f alpha_2 mu^2 k^2 P_lin to the redshift-space galaxy
// power).
//
// The projection reuses the two transfers the Kaiser term already
// builds for lens bin i. With W_i the radial kernel of the bin, D the
// growth factor, f the growth rate and j_l the spherical Bessel
// function,
//
//   Delta1_i(k) = INT dchi W_i D [b1 j_l(k chi) - f j_l''(k chi)],
//   R_i(k)      = - INT dchi W_i D f j_l''(k chi).
//
// Delta1 is the whole linear redshift-space kernel of the bin, and R
// its RSD part alone: each factor mu^2 of the flat-sky spectrum
// becomes a -j_l'' in the exact projection.
//
// The counterterm field of bin i then has the transfer
// (alpha_2,i/2) k^2 R_i, and its cross with the linear field of bin j
// adds
//
//   C_l^ij += (2/pi) INT dk k^2 [k^2 P_lin(k)]
//             * [(alpha_2,j/2) Delta1_i R_j + (alpha_2,i/2) R_i Delta1_j],
//
// so an auto spectrum gains alpha_2 k^2 Delta1 R under the integral.
// The term is linear in alpha_2. Magnification is not part of Delta1:
// the counterterm belongs to the galaxy field, not to the lensing of
// its foreground.
//
// No new transform is needed. In the FFTLog sums, Delta1 is the
// density row plus the RSD row (Fy slots 0 and 1) and R the RSD row.
// In the Limber sums the same roles go to the kernels W_gal b1 + W_RSD
// and W_RSD, the Limber treatment of the Kaiser term.
//
// The FKEM split treats the term like every other row. The FFTLog sum
// uses the separable linear spectrum; the Limber full model uses the
// linear spectrum P_lin(k, a) itself; the linear Limber term uses the
// separable one again, so the split still cancels at high l.
//
// The term multiplies the RSD row, so it exists only where that row
// does. With HOD galaxies (no RSD row), or the RSD gate off, a nonzero
// alpha_2 would vanish without a trace: that combination is fatal.
//
// Returns:
//   1 if at least one bin has alpha_2 != 0, 0 otherwise
// ---------------------------------------------------------------------------
int has_alpha2_galaxies(void) {
  int res = 0;
  for (int i=0; i<redshift.clustering_nbin; i++) {
    if (0.0 != nuisance.gb[GB_ALPHA2][i]) {
      res = 1;
    }
  }
  if (1 == res && (0 == include_RSD_GG || 1 == include_HOD_GX)) {
    log_fatal("alpha_2 != 0 needs the RSD row of the galaxy kernel "
              "(include_RSD_GG = 1 and include_HOD_GX = 0)");
    exit(1);
  }
  return res;
}

// ---------------------------------------------------------------------------
// Check whether any lens bin has a nonzero orientation-dependent
// selection coefficient A_sel (gsel in bias.c, the convention of
// Hirata 2009, arXiv:0903.4929: the selected density gains
// A_sel (mu^2 - 1/3) delta_m).
//
// The projection reuses the two rows of the Kaiser term. A mu^2 factor
// becomes -j_l'' in the exact projection, so with W_i the radial
// kernel of bin i and D the growth factor the selection transfer is
//
//   Delta_sel,i(k) = - A_sel,i INT dchi W_i D [j_l''(k chi)
//                                              + j_l(k chi)/3].
//
// No new transform is needed: the RSD row takes f + A_sel in place of
// f, and the density row b1 - A_sel/3 in place of b1. The stored b1 is
// never changed, so the one-loop bias terms keep it. In the Limber
// sums the same roles go to W_RSD + A_sel W_RSD_unit and
// W_gal (b1 - A_sel/3), so the FKEM pair still cancels at high l. Both
// legs of every gg spectrum carry the term, autos and cross pairs.
//
// The low-rank engine keeps b1 - A_sel/3 in its density part (the
// linear-bias term of the factorized P_g and the DD references), the
// one-loop terms on b1.
//
// The term needs the RSD row: with HOD galaxies or the RSD gate off it
// would vanish without a trace, so that combination is fatal. The
// one-loop velocity rows (use_nonlinear_kaiser_GG) and the alpha_2
// counterterm read the same two rows; carrying A_sel into them is not
// part of this model, so a nonzero A_sel with either is fatal too.
//
// Returns:
//   1 if at least one bin has A_sel != 0, 0 otherwise
// ---------------------------------------------------------------------------
int has_selection_galaxies(void) {
  int res = 0;
  for (int i=0; i<redshift.clustering_nbin; i++) {
    if (0.0 != nuisance.gb[GB_ASEL][i]) {
      res = 1;
    }
  }

  // the combinations the header rules out are fatal
  if (1 == res && (0 == include_RSD_GG || 1 == include_HOD_GX)) {
    log_fatal("A_sel != 0 needs the RSD row of the galaxy kernel "
              "(include_RSD_GG = 1 and include_HOD_GX = 0)");
    exit(1);
  }
  if (1 == res && 1 == use_nonlinear_kaiser_GG) {
    log_fatal("A_sel != 0 is not implemented with the nonlinear Kaiser "
              "rows: set nonlinear_kaiser = 0 or A_sel = 0");
    exit(1);
  }
  for (int i=0; i<redshift.clustering_nbin; i++) {
    if (1 == res && 0.0 != nuisance.gb[GB_ALPHA2][i]) {
      log_fatal("A_sel != 0 is not implemented with the alpha_2 "
                "counterterm (bin %d): set alpha_2 = 0 or A_sel = 0", i);
      exit(1);
    }
  }
  return res;
}


// ---------------------------------------------------------------------------
// Generic Limber table interpolation with SIMDe vector arithmetic.
//
// Interpolates ntab precomputed C_l tables simultaneously at multipoles
// l = lmin..lmax-1, sharing the index arithmetic (log-space position,
// clamping, fractional offset) across all tables.
//
// The tables are log-spaced grids: tab[q][i] = C_l at l_i = exp(a + i*dx),
// where a = grid.log_min, dx = grid.spacing, and n = nell. Given ln(l),
// the interpolation finds the enclosing grid cell and does linear interp:
//   r = (ln_ell[l] - a) * inv_dx       (fractional grid position)
//   ic = clamp(floor(r), 0, n-2)       (grid index, clamped to valid range)
//   t = r - ic                          (fractional offset within cell)
//   out[q][l] = tab[q][ic] + t * (tab[q][ic+1] - tab[q][ic])
//
// SIMD path (AVX2):
//   Processes 4 ells per iteration using 256-bit vector arithmetic.
//   The table access uses i32gather_pd (AVX2 gather instruction) because
//   the grid indices ic are data-dependent - different ells map to
//   different table positions, so contiguous vector loads are not
//   possible. GCC cannot auto-vectorize this pattern, which is why the
//   loop uses explicit intrinsics. A scalar tail handles the remaining
//   (lmax - lmin) % 4 multipoles.
//
// The inner loop over q (number of tables) is unrolled by the compiler
// when ntab is a compile-time constant at the call site:
//   ntab = 1: GGL (C_gs), GG (C_gg)
//   ntab = 2: SS (C_ss, EE + BB simultaneously)
//
// Parameters:
//   ntab   - number of tables to interpolate simultaneously
//   tab    - input tables tab[ntab][n], precomputed C_l on log-spaced grid
//   out    - output arrays out[ntab][>=lmax], written at indices lmin..lmax-1
//   lmin   - first multipole to fill (inclusive)
//   lmax   - last multipole to fill (exclusive)
//   ln_ell - precomputed log(l) array, indexed by l (ln_ell[l] = log(l))
//   a      - log(l_min) of the interpolation grid (= grid.log_min)
//   inv_dx - reciprocal of grid spacing (= 1/grid.spacing)
//   n      - number of grid points in the interpolation table (= nell)
//
// Returns:
//   nothing; the interpolated values are written into
//   out[q][lmin..lmax-1] for every table q
// ---------------------------------------------------------------------------
void limber_fill_interp(
    const int ntab,                    // number of tables (1 or 2)
    const double** restrict tab,       // input tables [ntab][n]
    double** restrict out,             // output arrays [ntab][>=lmax]
    const int lmin,                    // first multipole (inclusive)
    const int lmax,                    // last multipole (exclusive)
    const double* restrict ln_ell,     // log(l) array, indexed by l
    const double a,                    // log(l_min) of the grid
    const double inv_dx,               // 1 / grid spacing in log(l)
    const int n                        // number of grid points
  )
{
  if (n < 2 || ntab <= 0 || lmin < 0 || lmax < lmin ||
      !isfinite(a) || !isfinite(inv_dx) || inv_dx <= 0.0) {
    log_fatal("Invalid Limber interpolation grid");
    exit(1);
  }
  // Vector constants: one copy of each scalar, broadcast to all 4 lanes
  // of a 256-bit register (a v4d holds 4 doubles side by side)
  const v4d va       = simde_mm256_set1_pd(a);       // ln(l_min) of the grid
  const v4d vinv_dx  = simde_mm256_set1_pd(inv_dx);  // 1 / grid spacing
  const v4d vzero    = simde_mm256_setzero_pd();     // lower index clamp: 0
  const v4d vmax_idx = simde_mm256_set1_pd((double)(n - 2)); // upper clamp
  const v4i vone     = simde_mm_set1_epi32(1);       // to form ic + 1
  // Why the clamp is n - 2 and not n - 1: linear interpolation reads the
  // pair (tab[ic], tab[ic + 1]), so a grid with n points has only n - 1
  // segments (slopes) between them, and the last valid left index is
  // ic = n - 2. Clamping to it makes a multipole beyond the grid follow
  // the last segment (edge extrapolation) instead of reading past the
  // end of the table.

  // scalar: for every multipole l = lmin..lmax-1 and every table q,
  //   r  = (ln_ell[l] - a)*inv_dx;
  //   ic = min(max(floor(r), 0), n - 2);
  //   t  = r - ic;
  //   out[q][l] = tab[q][ic] + t*(tab[q][ic + 1] - tab[q][ic]);
  // The vector loop runs these statements on four multipoles per pass
  // (lane j of every v4d below holds multipole l + j); the scalar loop
  // after it runs them on the last (lmax - lmin) % 4 multipoles.
  int l = lmin;
  for (; l <= lmax - 4; l += 4) { // 4 multipoles per iteration (AVX2 width)
    // load ln(l), ln(l+1), ln(l+2), ln(l+3) with one contiguous load
    v4d vlnell = simde_mm256_loadu_pd(ln_ell + l);

    // fractional grid position r = (ln_ell[l + j] - a)*inv_dx on lane j,
    // in the scalar order: first the difference ln(l + j) - a
    const v4d offset = simde_mm256_sub_pd(vlnell, va);

    // then the product with 1/dx
    v4d vr = simde_mm256_mul_pd(offset, vinv_dx);

    // i = floor(r): the grid cell each of the 4 multipoles falls into
    v4d vi = simde_mm256_floor_pd(vr);

    // clamp i to [0, n - 2] (see above). The clamp stays in double
    // precision because the min/max instructions act on doubles here.
    // This max sets the lower bound 0
    const v4d nonnegative = simde_mm256_max_pd(vi, vzero);

    // this min sets the upper bound n - 2
    v4d vicdb = simde_mm256_min_pd(nonnegative, vmax_idx);

    // t = r - ic: fractional position inside the cell, in [0, 1) on the
    // interior; for a clamped index t leaves that range and the formula
    // below extrapolates the edge segment
    v4d vt = simde_mm256_sub_pd(vr, vicdb);

    // the 4 left indices as 32-bit integers (truncation is exact
    // because vicdb already holds whole numbers)
    v4i vic = simde_mm256_cvttpd_epi32(vicdb);

    // the 4 right indices ic + 1
    v4i vicp1 = simde_mm_add_epi32(vic, vone);

    for (int q = 0; q < ntab; q++) {
      // fetch tab[q][ic] for the 4 lanes: the indices differ per lane,
      // so this is a gather load (the 8 is the index scale,
      // sizeof(double)), not a contiguous vector load
      v4d v0 = simde_mm256_i32gather_pd(tab[q], vic, 8);

      // fetch tab[q][ic + 1] the same way
      v4d v1 = simde_mm256_i32gather_pd(tab[q], vicp1, 8);

      // linear interpolation out[q][l + j] = v0 + t*(v1 - v0) on lane j,
      // in the scalar order: first the difference v1 - v0
      const v4d difference = simde_mm256_sub_pd(v1, v0);

      // then t*(v1 - v0) + v0. This 256-bit fmadd is one fused rounding
      // only on x86 built with FMA; elsewhere (arm64, x86 without FMA)
      // SIMDe composes it from a multiply and an add intrinsic, two
      // roundings the compiler does not contract.
      //
      // On arm64 the compiler does fuse the scalar tail's expression into
      // one fma, so there the tail and the lanes can differ in the last
      // bit.
      const v4d value = simde_mm256_fmadd_pd(vt, difference, v0);

      // write out[q][l..l+3] (storeu: no aligned address is required)
      simde_mm256_storeu_pd(out[q] + l, value);
    }
  }
  for (; l < lmax; l++) { // scalar tail: the last (lmax - lmin) % 4
                          // multipoles (the vector loop starts at lmin)
    const double r = (ln_ell[l] - a) * inv_dx;
    const int i = (int) floor(r);
    int ic = i;
    if (i < 0) {
      ic = 0;
    }
    else if (i >= n - 1) {
      ic = n - 2;
    }
    const double t = r - ic;
    for (int q = 0; q < ntab; q++) {
      out[q][l] = tab[q][ic] + t * (tab[q][ic + 1] - tab[q][ic]);
    }
  }
}

// ---------------------------------------------------------------------------
// The shear-shear loop stores seven E-mode kernels followed by three
// B-mode kernels in KIA[0..9]. It includes the growth factor g4 when
// interpolating each row.
//
// Galaxy density has spin zero, so galaxy-shear needs only E modes.
// Its precomputation fills KIA[2..5] with IA terms and KIA[6..8] with
// bias terms. The galaxy-shear loop applies g4 after interpolation.
// ---------------------------------------------------------------------------
static const int SS_IA_SRC[] = {
  FPTIA_TT_E, FPTIA_TA_DE1, FPTIA_TA_DE2, FPTIA_TA_0E0E,
  FPTIA_MIX_A, FPTIA_MIX_B, FPTIA_MIX_DEE,
  FPTIA_TT_B, FPTIA_TA_0B0B, FPTIA_MIX_DBB
};

static const int GS_IA_SRC[] = {
  FPTIA_MIX_A, FPTIA_MIX_B, FPTIA_TA_DE1, FPTIA_TA_DE2
};

static const int GS_BIAS_SRC[] = {
  FPTBIAS_D1D2, FPTBIAS_D1S2, FPTBIAS_D1P3
};

// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// Correlation Functions (real Space) - Full Sky - bin average
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------

#if COSMOLIKE_NATIVE_AVX2
// Consume successive multipoles in groups of four. Only the final
// reduction regroups products, so roundoff can differ from a serial sum.
static inline double legendre_four_lane_sum(const v4d value)
{
  double lane[4];
  simde_mm256_storeu_pd(lane, value);
  return (lane[0] + lane[1]) + (lane[2] + lane[3]);
}

// Keep the two passes in separate calls so the eight inactive vector
// sums stay in the caller across the loop over l. The caller's tile
// holds all sixteen sums; only this pass's eight are loaded and stored
// at a block boundary. Each call handles at most 1024 multipoles.
HEDLEY_NEVER_INLINE static void legendre_block_2x4(
    const int lb,                // first multipole in this block
    const int le,                // upper bound, excluded
    const double* const cl[2],   // two C_l rows
    const double* const pl[4],   // four Legendre kernel rows
    v4d sums[2][4]               // persistent sums [spectrum][angle]
  )
{
  const double* restrict cl0 = cl[0];
  const double* restrict cl1 = cl[1];
  const double* restrict pl0 = pl[0];
  const double* restrict pl1 = pl[1];
  const double* restrict pl2 = pl[2];
  const double* restrict pl3 = pl[3];

  v4d sum00 = sums[0][0], sum01 = sums[0][1];
  v4d sum02 = sums[0][2], sum03 = sums[0][3];
  v4d sum10 = sums[1][0], sum11 = sums[1][1];
  v4d sum12 = sums[1][2], sum13 = sums[1][3];

  for (int l=lb; l<=le-4; l+=4) {
    const v4d vcl0 = simde_mm256_loadu_pd(cl0 + l);
    const v4d vcl1 = simde_mm256_loadu_pd(cl1 + l);
    const v4d vpl0 = simde_mm256_loadu_pd(pl0 + l);
    const v4d vpl1 = simde_mm256_loadu_pd(pl1 + l);
    const v4d vpl2 = simde_mm256_loadu_pd(pl2 + l);
    const v4d vpl3 = simde_mm256_loadu_pd(pl3 + l);
    sum00 = simde_mm256_fmadd_pd(vpl0, vcl0, sum00);
    sum01 = simde_mm256_fmadd_pd(vpl1, vcl0, sum01);
    sum02 = simde_mm256_fmadd_pd(vpl2, vcl0, sum02);
    sum03 = simde_mm256_fmadd_pd(vpl3, vcl0, sum03);
    sum10 = simde_mm256_fmadd_pd(vpl0, vcl1, sum10);
    sum11 = simde_mm256_fmadd_pd(vpl1, vcl1, sum11);
    sum12 = simde_mm256_fmadd_pd(vpl2, vcl1, sum12);
    sum13 = simde_mm256_fmadd_pd(vpl3, vcl1, sum13);
  }
  sums[0][0] = sum00;
  sums[0][1] = sum01;
  sums[0][2] = sum02;
  sums[0][3] = sum03;
  sums[1][0] = sum10;
  sums[1][1] = sum11;
  sums[1][2] = sum12;
  sums[1][3] = sum13;
}
#endif

// ---------------------------------------------------------------------------
// Legendre sums of the real-space functions below, for every spectrum nz
// and every theta bin i:
//
//   w_vec[nz*ntheta + i] = sum_{l=lmin}^{lmax-1} Pl[i][l] * Cl[nz][l]
//
// The only sum is over l: every (nz, i) has its own.
//
// Why a scalar one-output loop is slow: at LMAX = 75000 a
// C_l array and a kernel array are 600 kB each, far more than the L1 cache
// holds. The reference loop makes one full pass over l per (nz, i), so it
// reads the whole of Cl[nz] again for every theta bin and the whole of
// Pl[i] again for every spectrum: two values fetched from memory per
// multiply-add, and the loop waits on memory, not on arithmetic.
//
// Four spectra and four angular bins share the kernel reads. The AVX2
// path handles a block of 1024 multipoles in two passes, each taking
// two spectra. The four kernel slices total 32 KiB and can be reused
// in the second pass. The fallback leaves the reduction to OpenMP.
// Each version sums all of the same terms. Grouping the multipoles in
// lanes changes the order of addition and can alter the last digits.
//
// Thread safety: call outside parallel regions.
//
// ---------------------------------------------------------------------------
void legendre_sums(
    const int NSIZE,  // number of spectra (rows of Cl)
    const int ntheta, // number of theta bins (rows of Pl)
    const int lmin,   // first multipole of the sums
    const int lmax,   // one past the last multipole of the sums
    double** Pl,      // [ntheta][lmax] bin-averaged Legendre kernel
    double** Cl,      // [NSIZE][lmax] C_l at every integer l
    double* w_vec     // output [NSIZE*ntheta], indexed nz*ntheta + i
  )
{
#if COSMOLIKE_NATIVE_AVX2
  const int block_size = 1024;
  // Only the last block can have a scalar tail, since 1024 is divisible
  // by four. Its first index is measured relative to lmin.
  const int tail = lmax - (lmax - lmin) % 4;

  #pragma omp parallel for collapse(2) schedule(static)
  for (int nz=0; nz<NSIZE; nz+=4) {
    for (int i=0; i<ntheta; i+=4) {
      // A partial tile repeats the last valid row. Those extra sums are
      // computed but never stored.
      const int nz1 = (nz + 1 < NSIZE) ? nz + 1 : NSIZE - 1;
      const int nz2 = (nz + 2 < NSIZE) ? nz + 2 : NSIZE - 1;
      const int nz3 = (nz + 3 < NSIZE) ? nz + 3 : NSIZE - 1;
      const int i1  = (i + 1 < ntheta) ? i + 1 : ntheta - 1;
      const int i2  = (i + 2 < ntheta) ? i + 2 : ntheta - 1;
      const int i3  = (i + 3 < ntheta) ? i + 3 : ntheta - 1;

      const double* const cl[4] = {Cl[nz], Cl[nz1], Cl[nz2], Cl[nz3]};
      const double* const pl[4] = {Pl[i], Pl[i1], Pl[i2], Pl[i3]};
      v4d sums[4][4];
      for (int a=0; a<4; a++) {
        for (int b=0; b<4; b++) {
          sums[a][b] = simde_mm256_setzero_pd();
        }
      }
      for (int lb=lmin; lb<lmax;) {
        const int le = (lmax - lb < block_size) ? lmax : lb + block_size;
        legendre_block_2x4(lb, le, cl, pl, sums);
        legendre_block_2x4(lb, le, cl + 2, pl, sums + 2);
        lb = le;
      }

      for (int a=0; a<4; a++) {
        for (int b=0; b<4; b++) {
          if (nz + a < NSIZE && i + b < ntheta) {
            double sum = legendre_four_lane_sum(sums[a][b]);
            for (int l=tail; l<lmax; l++) {
              sum += pl[b][l] * cl[a][l];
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
      // Past the end (NSIZE or ntheta not a multiple of 4) the extra slots
      // point at the last valid spectrum / theta bin: the loop below always
      // reads valid memory, and those repeats are computed but never stored
      const int nz1 = (nz + 1 < NSIZE) ? nz + 1 : NSIZE - 1;
      const int nz2 = (nz + 2 < NSIZE) ? nz + 2 : NSIZE - 1;
      const int nz3 = (nz + 3 < NSIZE) ? nz + 3 : NSIZE - 1;
      const int i1  = (i + 1 < ntheta) ? i + 1 : ntheta - 1;
      const int i2  = (i + 2 < ntheta) ? i + 2 : ntheta - 1;
      const int i3  = (i + 3 < ntheta) ? i + 3 : ntheta - 1;

      // Local restrict pointers promise the compiler that these rows do
      // not overlap. Without them it cannot prove that rows of the
      // pointer-to-pointer arrays Cl and Pl are distinct inside the
      // collapse(2) region, and it emits slower code that guards against
      // aliasing in the loop over l.
      const double* restrict cl0 = Cl[nz];   // C_l of spectra nz .. nz+3
      const double* restrict cl1 = Cl[nz1];
      const double* restrict cl2 = Cl[nz2];
      const double* restrict cl3 = Cl[nz3];
      const double* restrict pl0 = Pl[i];    // kernel of theta bins i .. i+3
      const double* restrict pl1 = Pl[i1];
      const double* restrict pl2 = Pl[i2];
      const double* restrict pl3 = Pl[i3];

      // sum<a><b>: the sum of spectrum nz + a and theta bin i + b. Sixteen
      // separate sums over l; nothing is added across spectra or bins,
      // they only share the reads of cl and pl
      double sum00 = 0.0, sum01 = 0.0, sum02 = 0.0, sum03 = 0.0;
      double sum10 = 0.0, sum11 = 0.0, sum12 = 0.0, sum13 = 0.0;
      double sum20 = 0.0, sum21 = 0.0, sum22 = 0.0, sum23 = 0.0;
      double sum30 = 0.0, sum31 = 0.0, sum32 = 0.0, sum33 = 0.0;

      // omp simd lets the compiler vectorize the loop over l. The
      // reduction clause gives each listed sum a private copy per SIMD
      // lane and adds the copies at the end of the loop.
      #pragma omp simd reduction(+:sum00,sum01,sum02,sum03,\
                                   sum10,sum11,sum12,sum13,\
                                   sum20,sum21,sum22,sum23,\
                                   sum30,sum31,sum32,sum33)
      for (int l=lmin; l<lmax; l++) {
        sum00 += pl0[l] * cl0[l];
        sum01 += pl1[l] * cl0[l];
        sum02 += pl2[l] * cl0[l];
        sum03 += pl3[l] * cl0[l];

        sum10 += pl0[l] * cl1[l];
        sum11 += pl1[l] * cl1[l];
        sum12 += pl2[l] * cl1[l];
        sum13 += pl3[l] * cl1[l];

        sum20 += pl0[l] * cl2[l];
        sum21 += pl1[l] * cl2[l];
        sum22 += pl2[l] * cl2[l];
        sum23 += pl3[l] * cl2[l];

        sum30 += pl0[l] * cl3[l];
        sum31 += pl1[l] * cl3[l];
        sum32 += pl2[l] * cl3[l];
        sum33 += pl3[l] * cl3[l];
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

#if COSMOLIKE_NATIVE_AVX2
// Consume successive multipoles in groups of four. Only the final
// reduction regroups products, so roundoff can differ from a serial sum.
HEDLEY_NEVER_INLINE static void legendre_block_xipm_2x2(
    const int lb,                // first multipole in this block
    const int le,                // upper bound, excluded
    const double* const ee[2],   // E-mode spectra
    const double* const bb[2],   // B-mode spectra
    const double* const gp[2],   // two xi_+ kernel rows
    const double* const gm[2],   // two xi_- kernel rows
    v4d plus[2][2],              // persistent xi_+ sums [angle][pair]
    v4d minus[2][2]              // persistent xi_- sums [angle][pair]
  )
{
  const double* restrict ee0 = ee[0];
  const double* restrict bb0 = bb[0];
  const double* restrict ee1 = ee[1];
  const double* restrict bb1 = bb[1];
  const double* restrict gp0 = gp[0];
  const double* restrict gp1 = gp[1];
  const double* restrict gm0 = gm[0];
  const double* restrict gm1 = gm[1];

  v4d xip00 = plus[0][0], xip01 = plus[1][0];
  v4d xip10 = plus[0][1], xip11 = plus[1][1];
  v4d xim00 = minus[0][0], xim01 = minus[1][0];
  v4d xim10 = minus[0][1], xim11 = minus[1][1];

  for (int l=lb; l<=le-4; l+=4) {
    const v4d vee0 = simde_mm256_loadu_pd(ee0 + l);
    const v4d vbb0 = simde_mm256_loadu_pd(bb0 + l);
    const v4d vadd0 = simde_mm256_add_pd(vee0, vbb0);
    const v4d vsub0 = simde_mm256_sub_pd(vee0, vbb0);
    const v4d vee1 = simde_mm256_loadu_pd(ee1 + l);
    const v4d vbb1 = simde_mm256_loadu_pd(bb1 + l);
    const v4d vadd1 = simde_mm256_add_pd(vee1, vbb1);
    const v4d vsub1 = simde_mm256_sub_pd(vee1, vbb1);
    const v4d vgp0 = simde_mm256_loadu_pd(gp0 + l);
    const v4d vgp1 = simde_mm256_loadu_pd(gp1 + l);
    xip00 = simde_mm256_fmadd_pd(vgp0, vadd0, xip00);
    xip01 = simde_mm256_fmadd_pd(vgp1, vadd0, xip01);
    xip10 = simde_mm256_fmadd_pd(vgp0, vadd1, xip10);
    xip11 = simde_mm256_fmadd_pd(vgp1, vadd1, xip11);

    const v4d vgm0 = simde_mm256_loadu_pd(gm0 + l);
    const v4d vgm1 = simde_mm256_loadu_pd(gm1 + l);
    xim00 = simde_mm256_fmadd_pd(vgm0, vsub0, xim00);
    xim01 = simde_mm256_fmadd_pd(vgm1, vsub0, xim01);
    xim10 = simde_mm256_fmadd_pd(vgm0, vsub1, xim10);
    xim11 = simde_mm256_fmadd_pd(vgm1, vsub1, xim11);
  }

  plus[0][0] = xip00;
  plus[1][0] = xip01;
  plus[0][1] = xip10;
  plus[1][1] = xip11;
  minus[0][0] = xim00;
  minus[1][0] = xim01;
  minus[0][1] = xim10;
  minus[1][1] = xim11;
}
#endif

// ---------------------------------------------------------------------------
// Legendre sums of xi_pm_tomo, for every shear pair nz and theta bin i:
//
//   xip[nz*ntheta + i] = sum_l Glp[i][l] * (Cl_EE[nz][l] + Cl_BB[nz][l])
//   xim[nz*ntheta + i] = sum_l Glm[i][l] * (Cl_EE[nz][l] - Cl_BB[nz][l])
//
// Same idea as legendre_sums (see the note there): the reference loop
// makes one full pass over l per (nz, i), fetching four values (EE, BB,
// Gl+, Gl-) for two multiply-adds and recomputing EE + BB and EE - BB
// for every theta bin.
//
// Two source pairs and four angular bins share the EE and BB spectra.
// The AVX2 path handles two angular bins at a time in each block and
// keeps the plus and minus partial sums across blocks. The fallback
// uses an OpenMP reduction. As above, rounding depends on the order
// in which the partial sums are combined.
//
// Thread safety: call outside parallel regions.
//
// ---------------------------------------------------------------------------
void legendre_sums_xipm(
    const int NSIZE,  // number of shear pairs (rows of Cl_EE, Cl_BB)
    const int ntheta, // number of theta bins (rows of Glp, Glm)
    const int lmin,   // first multipole of the sums
    const int lmax,   // one past the last multipole of the sums
    double** Glp,     // [ntheta][lmax] bin-averaged kernel of xi_+
    double** Glm,     // [ntheta][lmax] bin-averaged kernel of xi_-
    double** Cl_EE,   // [NSIZE][lmax] E-mode C_l at every integer l
    double** Cl_BB,   // [NSIZE][lmax] B-mode C_l at every integer l
    double* xip,      // output [NSIZE*ntheta], indexed nz*ntheta + i
    double* xim       // output [NSIZE*ntheta], indexed nz*ntheta + i
  )
{
#if COSMOLIKE_NATIVE_AVX2
  const int block_size = 1024;
  const int tail = lmax - (lmax - lmin) % 4;

  #pragma omp parallel for collapse(2) schedule(static)
  for (int nz=0; nz<NSIZE; nz+=2) {
    for (int i=0; i<ntheta; i+=4) {
      const int nz1 = (nz + 1 < NSIZE) ? nz + 1 : NSIZE - 1;
      const int i1  = (i + 1 < ntheta) ? i + 1 : ntheta - 1;
      const int i2  = (i + 2 < ntheta) ? i + 2 : ntheta - 1;
      const int i3  = (i + 3 < ntheta) ? i + 3 : ntheta - 1;

      const double* const ee[2] = {Cl_EE[nz], Cl_EE[nz1]};
      const double* const bb[2] = {Cl_BB[nz], Cl_BB[nz1]};
      const double* const gp[4] = {Glp[i], Glp[i1], Glp[i2], Glp[i3]};
      const double* const gm[4] = {Glm[i], Glm[i1], Glm[i2], Glm[i3]};

      // Angle-major accumulators make each two-angle slice contiguous.
      // The published output stays indexed by pair, then angle.
      v4d plus[4][2], minus[4][2];
      for (int b=0; b<4; b++) {
        for (int a=0; a<2; a++) {
          plus[b][a] = simde_mm256_setzero_pd();
          minus[b][a] = simde_mm256_setzero_pd();
        }
      }
      for (int lb=lmin; lb<lmax;) {
        const int le = (lmax - lb < block_size) ? lmax : lb + block_size;
        legendre_block_xipm_2x2(lb, le, ee, bb, gp, gm, plus, minus);
        legendre_block_xipm_2x2(lb, le, ee, bb, gp + 2, gm + 2,
                                plus + 2, minus + 2);
        lb = le;
      }

      for (int a=0; a<2; a++) {
        for (int b=0; b<4; b++) {
          if (nz + a < NSIZE && i + b < ntheta) {
            double sp = legendre_four_lane_sum(plus[b][a]);
            double sm = legendre_four_lane_sum(minus[b][a]);
            for (int l=tail; l<lmax; l++) {
              sp += gp[b][l] * (ee[a][l] + bb[a][l]);
              sm += gm[b][l] * (ee[a][l] - bb[a][l]);
            }
            xip[(nz + a)*ntheta + (i + b)] = sp;
            xim[(nz + a)*ntheta + (i + b)] = sm;
          }
        }
      }
    }
  }
#else
  // nz and i are the first pair and the first theta bin of the group,
  // which covers pairs nz, nz+1 and theta bins i .. i+3
  #pragma omp parallel for collapse(2) schedule(static)
  for (int nz=0; nz<NSIZE; nz+=2) {
    for (int i=0; i<ntheta; i+=4) {
      // past the end: repeats of the last valid pair / theta bin,
      // computed but never stored (see legendre_sums)
      const int nz1 = (nz + 1 < NSIZE) ? nz + 1 : NSIZE - 1;
      const int i1  = (i + 1 < ntheta) ? i + 1 : ntheta - 1;
      const int i2  = (i + 2 < ntheta) ? i + 2 : ntheta - 1;
      const int i3  = (i + 3 < ntheta) ? i + 3 : ntheta - 1;

      const double* restrict ee0 = Cl_EE[nz];   // pair nz
      const double* restrict bb0 = Cl_BB[nz];
      const double* restrict ee1 = Cl_EE[nz1];  // pair nz+1
      const double* restrict bb1 = Cl_BB[nz1];
      const double* restrict gp0 = Glp[i];      // Gl+ of theta bins i .. i+3
      const double* restrict gp1 = Glp[i1];
      const double* restrict gp2 = Glp[i2];
      const double* restrict gp3 = Glp[i3];
      const double* restrict gm0 = Glm[i];      // Gl- of theta bins i .. i+3
      const double* restrict gm1 = Glm[i1];
      const double* restrict gm2 = Glm[i2];
      const double* restrict gm3 = Glm[i3];

      // xip<a><b>, xim<a><b>: the sums of pair nz + a and theta bin i + b.
      // Sixteen separate sums over l; nothing is added across pairs or bins
      double xip00 = 0.0, xip01 = 0.0, xip02 = 0.0, xip03 = 0.0;
      double xip10 = 0.0, xip11 = 0.0, xip12 = 0.0, xip13 = 0.0;
      double xim00 = 0.0, xim01 = 0.0, xim02 = 0.0, xim03 = 0.0;
      double xim10 = 0.0, xim11 = 0.0, xim12 = 0.0, xim13 = 0.0;

      #pragma omp simd reduction(+:xip00,xip01,xip02,xip03,\
                                   xip10,xip11,xip12,xip13,\
                                   xim00,xim01,xim02,xim03,\
                                   xim10,xim11,xim12,xim13)
      for (int l=lmin; l<lmax; l++) {
        const double sum_eb0 = ee0[l] + bb0[l];  // EE + BB of pair nz
        const double dif_eb0 = ee0[l] - bb0[l];  // EE - BB of pair nz
        const double sum_eb1 = ee1[l] + bb1[l];  // EE + BB of pair nz+1
        const double dif_eb1 = ee1[l] - bb1[l];  // EE - BB of pair nz+1

        xip00 += gp0[l] * sum_eb0;
        xip01 += gp1[l] * sum_eb0;
        xip02 += gp2[l] * sum_eb0;
        xip03 += gp3[l] * sum_eb0;

        xip10 += gp0[l] * sum_eb1;
        xip11 += gp1[l] * sum_eb1;
        xip12 += gp2[l] * sum_eb1;
        xip13 += gp3[l] * sum_eb1;

        xim00 += gm0[l] * dif_eb0;
        xim01 += gm1[l] * dif_eb0;
        xim02 += gm2[l] * dif_eb0;
        xim03 += gm3[l] * dif_eb0;

        xim10 += gm0[l] * dif_eb1;
        xim11 += gm1[l] * dif_eb1;
        xim12 += gm2[l] * dif_eb1;
        xim13 += gm3[l] * dif_eb1;
      }

      // store the sums of the pairs and theta bins that exist
      const double sp[2][4] = {{xip00, xip01, xip02, xip03},
                               {xip10, xip11, xip12, xip13}};
      const double sm[2][4] = {{xim00, xim01, xim02, xim03},
                               {xim10, xim11, xim12, xim13}};
      for (int a=0; a<2; a++) {
        for (int b=0; b<4; b++) {
          if (nz + a < NSIZE && i + b < ntheta) {
            xip[(nz + a)*ntheta + (i + b)] = sp[a][b];
            xim[(nz + a)*ntheta + (i + b)] = sm[a][b];
          }
        }
      }
    }
  }
#endif
}

// ---------------------------------------------------------------------------
// Shear-shear real-space two-point correlation functions xi_+(theta) and
// xi_-(theta) with bin-averaged Hankel transform.
//
// Computes xi_pm by summing the angular power spectrum C_l against
// bin-averaged Legendre polynomial kernels Gl_pm:
//
//   xi_+(theta_i) = sum_l Gl_+(i,l) * [C_l^EE + C_l^BB]
//   xi_-(theta_i) = sum_l Gl_-(i,l) * [C_l^EE - C_l^BB]
//
// The Gl_pm kernels are precomputed from the Legendre polynomials P_l and
// their derivatives P_l' (Pmin, Pmax, dPmin, dPmax) evaluated at the
// angular bin edges (xmin = cos(theta_min), xmax = cos(theta_max),
// following set_bin_average in basics.c: the min/max names track the
// theta edges, so xmin > xmax numerically).
//
// This replaces the naive point-evaluation J_0/J_4 Hankel transform with
// an exact bin average (the closed forms of Friedrich et al. 2021,
// arXiv:2012.08568, appendix on bin averaging).
//
// The C_l array is filled in two stages:
//   1. Low-ell (l = 1..LMIN_tab-1): batch quadrature via
//      C_ss_tomo_limber_nointerp_batch
//   2. High-ell (l = LMIN_tab..LMAX-1): fast interpolation from the cached
//      log-spaced table via C_ss_tomo_limber_fill with AVX2 gather
//
// The final Hankel sum over ~100k multipoles is legendre_sums_xipm (above):
// 2 pairs x 4 theta bins per pass over l, SIMD-vectorized via #pragma omp
// simd with one reduction accumulator per (pair, theta bin, +/-).
//
// Cache invalidation (the keys of cache[]):
//   - allocations and Gl_pm kernels (angular binning Ntable.Ntheta and
//     Ntable.LMAX): Ntable.random and the shear pair count
//     NSIZE = tomo.shear_Npowerspectra;
//   - C_l and the Legendre sums: cosmology.random,
//     nuisance.random_photoz_shear, nuisance.random_ia,
//     redshift.random_shear, Ntable.random, NSIZE, include_halo_IA and
//     nuisance.random_ia_halo.
//
// Parameters:
//   pm     - 1 for xi_+, 0 for xi_-
//   nt     - angular bin index (0..Ntable.Ntheta-1)
//   ni     - first source redshift bin
//   nj     - second source redshift bin
//   limber - 1 for full Limber (only supported option; 0 exits with error)
//
// Returns:
//   xi_+(theta_nt) or xi_-(theta_nt) for the (ni, nj) tomographic pair
// ---------------------------------------------------------------------------
double xi_pm_tomo(
    const int pm,     // 1 = xi_+, 0 = xi_-
    const int nt,     // angular bin index (0..Ntheta-1)
    const int ni,     // first source redshift bin
    const int nj,     // second source redshift bin
    const int limber  // 1 = Limber (required), 0 = not implemented
  )
{  
  const long long shear_pairs =
    (long long)redshift.shear_nbin *
    ((long long)redshift.shear_nbin + 1) / 2;
  if (redshift.shear_nbin <= 0 || shear_pairs > INT_MAX ||
      tomo.shear_Npowerspectra != shear_pairs) {
    log_fatal("xi_pm_tomo: shear pair count must match source bins");
    exit(1);
  }
  static double*** Glpm = NULL; //Glpm[0] = Gl+, Glpm[1] = Gl-
  static double** xipm = NULL;  //xipm[0] = xi+, xipm[1] = xi-
  static double*** Cl = NULL;
  static double* lnell = NULL;
  static uint64_t cache[MAX_SIZE_ARRAYS];
  static int cached_hm[4] = {-1, -1, -1, -1};

  if (0 == Ntable.Ntheta) {
    log_fatal("Ntable.Ntheta not initialized");
    exit(1);
  }

  const int NSIZE = tomo.shear_Npowerspectra;
  if (NSIZE <= 0) {
    log_fatal("cosmic shear requested but tomo.shear_Npowerspectra = %d",
              NSIZE);
    exit(1);
  }

  // -------------------------------------------------------------------------
  // The cache mechanism (every cached function in this file follows it).
  //
  // Each parameter group in structs.h (cosmology, nuisance.*, redshift.*,
  // Ntable; cmb in cmb_data_vector/structs_cmb.h) carries a uint64 tag
  // named random/random_*. The set_* functions of the C++ interface
  // (generic_interface) draw a fresh random uint64 into the tag whenever
  // they change that group.
  //
  // A cached function keeps the tags it last computed with in a static
  // uint64 cache[] and compares with fdiff2 (plain uint64 inequality):
  // any mismatch means that group changed after the cached values were
  // built.
  //
  // Static storage zero-initializes cache[] and the table pointers, so
  // the first call always rebuilds (NULL pointers) and refills.
  //
  // Two tiers, one per if-block below:
  //   geometry tier - allocations and the Gl kernels, which depend only
  //     on the angular binning and Ntable.LMAX: rebuilt when a pointer
  //     is NULL or Ntable.random changed;
  //   physics tier - the C_l values and their Legendre sums: refilled
  //     when any physics tag (cosmology, photo-z, IA, n(z)) or
  //     Ntable.random changed.
  // -------------------------------------------------------------------------
  // one row per shear pair: cache[5] holds the pair count the tables were
  // sized and filled with. No setter of the samples bumps Ntable.random,
  // so a changed count is compared directly, in both tiers.
  if (NULL == Glpm || 
      NULL == xipm || 
      NULL == Cl || 
      fdiff2(cache[4], Ntable.random) ||
      cache[5] != (uint64_t) NSIZE)
  {
    if (NULL != lnell) {
      free(lnell);
    }
    lnell = (double*) malloc1d(Ntable.LMAX + 1);
    for (int l =1; l <= Ntable.LMAX; l++) {
      lnell[l] = log((double) l);
    }

    if (NULL != Glpm) {
      free(Glpm);
    }
    Glpm = (double***) malloc3d(2, Ntable.Ntheta, Ntable.LMAX);
    if (NULL != xipm) {
      free(xipm);
    }
    xipm = (double**) malloc2d(2, NSIZE*Ntable.Ntheta);
    
    double*** P = (double***) malloc3d(4, Ntable.Ntheta, Ntable.LMAX + 1);
    double** Pmin  = P[0];
    double** Pmax  = P[1];
    double** dPmin = P[2];
    double** dPmax = P[3];

    double xmin[Ntable.Ntheta];
    double xmax[Ntable.Ntheta];
    for (int i=0; i<Ntable.Ntheta; i++)
    { // Cocoa: dont thread (init of static variables inside set_bin_average)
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

    const int lmin = 1;
    for (int i=0; i<Ntable.Ntheta; i++) {
      for (int l=0; l<lmin; l++) {
        Glpm[0][i][l] = 0.0;
        Glpm[1][i][l] = 0.0;
      }
    }
    // -----------------------------------------------------------------------
    // Bin-averaged Hankel transform kernels Gl_pm for xi_+(theta), xi_-(theta).
    //
    // MOTIVATION:
    //   The standard shear 2pt functions are defined at a single angle:
    //     xi_+(theta) = sum_l (2l+1)/(4pi) * C_l * d^l_{2,2}(cos(theta))
    //     xi_-(theta) = sum_l (2l+1)/(4pi) * C_l * d^l_{2,-2}(cos(theta))
    //   where d^l_{2,m'} are reduced Wigner d-matrix elements for spin-2
    //   fields.
    //
    //   In practice, data is binned in angular bins [theta_min,
    //   theta_max]. Using a point evaluation at the bin center introduces
    //   discretization error. The bin-averaged kernel integrates the exact
    //   kernel over the bin:
    //
    //     Gl_pm(i,l) = integral K(theta) sin(theta) dtheta
    //                  -----------------------------------
    //                     integral sin(theta) dtheta
    //
    //   Both integrals span bin i. Here K(theta) = kernel_l_pm(theta).
    //
    //   Substituting x = cos(theta), dx = -sin(theta) dtheta, and noting
    //   xmin = cos(theta_min), xmax = cos(theta_max) (set_bin_average's
    //   convention: the names track the theta edges, and cosine reverses
    //   order, so xmin > xmax numerically):
    //
    //     Gl_pm(i,l) = integral_{xmax}^{xmin} K(x) dx / (xmin - xmax)
    //
    // THE KERNEL:
    //   The Wigner d-matrices for spin-2 fields can be decomposed into
    //   Legendre polynomials P_l(x) and their derivatives dP_l/dx.
    //   The code multiplies the bracket below by
    //
    //     prefactor = (2l+1) / (2*pi * l^2 * (l+1)^2)
    //               = [(2l+1)/(4*pi)] * [2/(l(l+1))^2]
    //
    //   The un-integrated kernel (what the big bracket below is the
    //   antiderivative of; upper signs xi_+, lower signs xi_-):
    //
    //     G_l^{+/-}(x) = l^2 (l^2-1)/2 * P_l(x)
    //                    - l (l-1) * x P_l'(x)
    //                    + (4-l) * P_l''(x)
    //                    + (l+2) * x P_{l-1}''(x)
    //                    +/- 2 [ (l-1) x P_l''(x) - (l+2) P_{l-1}''(x) ]
    //
    //   and it satisfies (checked term by term at l = 2 and l = 3)
    //
    //     G_l^{+/-}(x) = (1/2) * [(l+2)!/(l-2)!] * d^l_{2,+/-2}(x),
    //
    //   so prefactor * G_l^{+/-} = [(2l+1)/(4 pi)] * d^l_{2,+/-2} times
    //   (l+2)!/(l-2)! / [l(l+1)]^2 = (l-1)(l+2)/[l(l+1)], which -> 1 at
    //   large l. The C_l^EE, C_l^BB summed against this kernel come from
    //   C_ss_tomo_limber_work, whose ell_pf applies
    //   sqrt((l-1)l(l+1)(l+2))/(l+1/2)^2 per source leg: relative to the
    //   d^l_{2,+/-2} sum, the code applies both factors.
    //
    // ANALYTIC BIN INTEGRATION:
    //   Every term of G_l^{+/-} has a closed-form antiderivative via the
    //   Legendre identities
    //
    //     integral P_l(x) dx = [P_{l+1}(x) - P_{l-1}(x)] / (2l+1)
    //     integral x*P_l'(x) dx = x*P_l(x) - integral P_l(x) dx
    //     integral P_l''(x) dx = P_l'(x)
    //     integral x*P_l''(x) dx = x*P_l'(x) - P_l(x)
    //
    //   Term -> antiderivative map onto the seven coefficient lines of
    //   the code below (line n = n-th summand inside the bracket):
    //
    //     l^2(l^2-1)/2 P_l - l(l-1) x P_l'  ->  lines 1-3: integrate with
    //       the first two identities, then regroup with the recurrence
    //       x*P_l = [(l+1)*P_{l+1} + l*P_{l-1}]/(2l+1) into the
    //       P_{l-1} / x*P_l / P_{l+1} split the code uses (the split is
    //       not unique; any regrouping differs by that recurrence)
    //
    //     (4-l)   P_l''            ->  line 4:  (4-l)   * dP_l
    //     (l+2)   x P_{l-1}''      ->  line 5:  (l+2)*(x dP_{l-1} - P_{l-1})
    //     +/-2(l-1) x P_l''        ->  line 6:  +/-2(l-1) * (x dP_l - P_l)
    //     -/+2(l+2) P_{l-1}''      ->  line 7:  -/+2(l+2) * dP_{l-1}
    //
    //   So the bin-averaged kernel evaluates as differences of P_l and dP_l
    //   at the two bin edges, which is what the precomputed arrays provide:
    //     Pmin[i][l]  = P_l(xmin[i])       Pmax[i][l]  = P_l(xmax[i])
    //     dPmin[i][l] = P_l'(xmin[i])      dPmax[i][l] = P_l'(xmax[i])
    //
    // XI_+ vs XI_-:
    //   The two kernels differ only in the sign of the last two terms,
    //   corresponding to the difference between d^l_{2,+2} and d^l_{2,-2}:
    //     Gl_+: ... +2*(l-1)*(x*dP_l - P_l) - 2*(l+2)*dP_{l-1}
    //     Gl_-: ... -2*(l-1)*(x*dP_l - P_l) + 2*(l+2)*dP_{l-1}
    //   Physically, xi_+ = <E*E> + <B*B> and xi_- = <E*E> - <B*B>, so the
    //   sign flip selects additive vs subtractive mixing of E/B modes.
    //
    // NOTATION in the code below:
    //   Pmin[i][l+/-1], Pmax[i][l+/-1] = P_{l+/-1} at bin edges
    //   dPmin[i][l], dPmax[i][l]     = P_l' at bin edges
    //   xmin[i], xmax[i]             = cos(theta_min), cos(theta_max)
    //   (xmin - xmax) in denominator = bin width in cos(theta), positive
    // -----------------------------------------------------------------------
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

    if (NULL != Cl) {
      free(Cl);
    }
    // Cl_EE=Cl[0], Cl_BB=Cl[1]
    Cl = (double***) malloc3d(2, NSIZE, Ntable.LMAX);
  }

  if (fdiff2(cache[0], cosmology.random) ||
      fdiff2(cache[1], nuisance.random_photoz_shear) ||
      fdiff2(cache[2], nuisance.random_ia) ||
      fdiff2(cache[3], redshift.random_shear) ||
      fdiff2(cache[4], Ntable.random) ||
      cache[5] != (uint64_t) NSIZE ||
      fdiff2(cache[6], (uint64_t) include_halo_IA) ||
      fdiff2(cache[7], nuisance.random_ia_halo) ||
      0 != memcmp(cached_hm, like.halo_model, sizeof cached_hm))
  {
    const int lmin = 1;
    for (int i=0; i<NSIZE; i++) {
      for (int l=0; l<lmin; l++) {
        Cl[0][i][l] = 0.0;
        Cl[1][i][l] = 0.0;
      }
    }

    // init static vars. Z1(nz)/Z2(nz) (redshift_spline.c) map the flat
    // shear pair index nz = 0..shear_Npowerspectra-1 to its two source
    // bins; N_shear(ni, nj) below is the inverse map.
    (void) C_ss_tomo_limber((double) limits.LMIN_tab+1, Z1(0), Z2(0), 1);
    
    // C_l at every integer l: the batch quadrature below LMIN_tab, the
    // interpolation table from there to Ntable.LMAX
    if (1 == limber) {
      C_ss_tomo_limber_nointerp_batch(lmin, limits.LMIN_tab, NSIZE, Cl);
      #pragma omp parallel for schedule(static)
      for (int nz = 0; nz < NSIZE; nz++) {
        C_ss_tomo_limber_fill(nz, limits.LMIN_tab, Ntable.LMAX,
                              lnell, Cl[0][nz], Cl[1][nz]);
      }
    }
    else {
      log_fatal("NonLimber not implemented");
      exit(1);
    }

    // the Hankel sums of every pair and theta bin, then the cache keys
    legendre_sums_xipm(NSIZE, Ntable.Ntheta, lmin, Ntable.LMAX,
                       Glpm[0], Glpm[1], Cl[0], Cl[1], xipm[0], xipm[1]);
    cache[0] = cosmology.random;
    cache[1] = nuisance.random_photoz_shear;
    cache[2] = nuisance.random_ia;
    cache[3] = redshift.random_shear;
    cache[4] = Ntable.random;
    cache[5] = (uint64_t) NSIZE;
    cache[6] = (uint64_t) include_halo_IA;
    cache[7] = nuisance.random_ia_halo;
    memcpy(cached_hm, like.halo_model, sizeof cached_hm);
  }

  // validate the requested bins, then read the cached sum
  if (nt < 0 || nt > Ntable.Ntheta - 1) {
    log_fatal("error in selecting bin number nt = %d", nt);
    exit(1);
  }
  if (ni < 0 || ni > redshift.shear_nbin - 1 || 
      nj < 0 || nj > redshift.shear_nbin - 1) {
    log_fatal("error in selecting bin number (ni,nj) = [%d,%d]",ni,nj);
    exit(1);
  }
  const int ntomo = N_shear(ni, nj); // flat pair index of (ni, nj)
  const int q = ntomo*Ntable.Ntheta + nt;
  if (q < 0 || q > NSIZE*Ntable.Ntheta - 1) {
    log_fatal("internal logic error in selecting bin number");
    exit(1);
  }
  return (pm > 0) ? xipm[0][q] : xipm[1][q];
}

// ---------------------------------------------------------------------------
// Galaxy-shear (tangential shear) real-space two-point correlation function
// gamma_t(theta) with bin-averaged Hankel transform.
//
// Computes gamma_t by summing the galaxy-shear angular power spectrum C_l^gs
// against a bin-averaged Legendre polynomial kernel Pl:
//
//   gamma_t(theta_i) = sum_l Pl(i,l) * C_l^gs
//
// The kernel Pl is the bin average of the associated Legendre polynomial
// P_l^2(cos(theta)) (spin-2 field x spin-0 field), in closed form from
// the Legendre polynomials P_{l-1}, P_l, P_{l+1} at the bin edges
// (Friedrich et al. 2021, arXiv:2012.08568, appendix on bin averaging).
//
// The C_l array is filled via two paths depending on the limber flag:
//   limber = 1: full Limber approximation
//     1. Low-ell (l = 1..LMIN_tab-1): batch quadrature via
//        C_gs_tomo_limber_nointerp_batch
//     2. High-ell (l = LMIN_tab..LMAX-1): interpolation of the cached
//        log-spaced table via C_gs_tomo_limber_fill (AVX2 gather)
//
//   limber = 0: the non-Limber C_gs_tomo (nonlimber/cosmo2D_nonlimber_fkem.c)
//     for l < LMAX_NOLIMBER (it already continues converged pairs with the
//     Limber values), then C_gs_tomo_limber_fill for
//     l = LMAX_NOLIMBER..LMAX-1
//
// The data vector selects the path with like.adopt_limber[LIMBER_GS] (yaml key
// adopt_limber_gs; 1 by default).
//
// The final Hankel sum is legendre_sums (above): 4 spectra x 4 theta bins
// per pass over l, SIMD-vectorized via #pragma omp simd.
//
// Only lens-source pairs with redshift overlap contribute (test_zoverlap);
// non-overlapping pairs return 0.
//
// Cache invalidation (the keys of cache[] and the two value keys):
//   - allocations and the Pl kernel: Ntable.random and the ggl pair
//     count NSIZE = tomo.ggl_Npowerspectra;
//
//   - C_l and the Legendre sums: cosmology.random,
//     nuisance.random_photoz_shear and random_photoz_clustering,
//     nuisance.random_ia, redshift.random_shear and random_clustering,
//     Ntable.random, nuisance.random_galaxy_bias, NSIZE,
//     tomo.random_ggl (the lens-source pair behind each index),
//     include_HOD_GX, include_halo_IA, nuisance.random_ia_halo, the
//     limber flag and nonlimber_tolerance_gs().
//
// The flag and the tolerance are part of the key so that one process
// can switch between the two paths and between tolerances (the
// projects' tests/data_vector/test_nonlimber_ggl.py and
// test_nonlimber_tolerance.py do).
//
// Parameters:
//   nt     - angular bin index (0..Ntable.Ntheta-1)
//   ni     - lens redshift bin
//   nj     - source redshift bin
//   limber - 1 for full Limber; 0 for non-Limber below LMAX_NOLIMBER
//
// Returns:
//   gamma_t(theta_nt) for the (ni, nj) pair; 0 for a pair excluded by
//   test_zoverlap
// ---------------------------------------------------------------------------
double w_gammat_tomo(
    const int nt,     // angular bin index (0..Ntheta-1)
    const int ni,     // lens redshift bin
    const int nj,     // source redshift bin
    const int limber  // 1 = full Limber, 0 = non-Limber FFTLog + Limber hybrid
  )
{
  static double** Pl = NULL;
  static double* w_vec = NULL;
  static double** Cl = NULL;
  static double* lnell = NULL;
  static uint64_t cache[MAX_SIZE_ARRAYS];
  static int cached_hm[4] = {-1, -1, -1, -1};
  static int cache_limber = -1; // limber flag the cached w_vec was built with
  static double cache_tol = -1.0; // early-exit tolerance the cached w_vec
                                  // was built with (-1 = none yet; a valid
                                  // tolerance is >= 0)

  if (0 == Ntable.Ntheta) {
    log_fatal("Ntable.Ntheta not initialized");
    exit(1);
  }

  const int NSIZE = tomo.ggl_Npowerspectra;
  if (NSIZE <= 0) {
    log_fatal("ggl requested but tomo.ggl_Npowerspectra == %d", NSIZE);
    exit(1);
  }

  // one row per ggl pair: cache[8] holds the pair count of the tables
  if (NULL == Pl || 
      NULL == w_vec || 
      NULL == Cl || 
      fdiff2(cache[6], Ntable.random) ||
      cache[8] != (uint64_t) NSIZE)
  {
    const int lmin = 1;

    if (NULL != lnell) {
      free(lnell);
    }
    lnell = (double*) malloc1d(Ntable.LMAX + 1);
    for (int l = 1; l <= Ntable.LMAX; l++) {
      lnell[l] = log((double) l);
    }

    if (NULL != Pl) {
      free(Pl);
    }
    Pl = (double**) malloc2d(Ntable.Ntheta, Ntable.LMAX);
    
    if (NULL != w_vec) {
      free(w_vec);
    }
    w_vec = (double*) calloc1d(NSIZE*Ntable.Ntheta);

    double*** P = (double***) malloc3d(2, Ntable.Ntheta, Ntable.LMAX + 1);
    double** Pmin  = P[0];
    double** Pmax  = P[1];

    double xmin[Ntable.Ntheta];
    double xmax[Ntable.Ntheta];
    for (int i=0; i<Ntable.Ntheta; i++)
    { // Cocoa: dont thread (init of static variables inside set_bin_average)
      bin_avg r = set_bin_average(i,0);
      xmin[i] = r.xmin;
      xmax[i] = r.xmax;
    }

    #pragma omp parallel for collapse(2) schedule(static)
    for (int i=0; i<Ntable.Ntheta; i ++) {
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
    // -----------------------------------------------------------------------
    // Bin-averaged Hankel transform kernel Pl for gamma_t(theta)
    // (tangential shear).
    //
    // MOTIVATION:
    //   The code evaluates the galaxy-shear (GGL) correlation function as
    //     gamma_t(theta) = sum_l (2l+1)/(4pi*l*(l+1)) * C_l^gs
    //                      * P_l^2(cos(theta))
    //   where P_l^2(x) is the associated Legendre polynomial of degree l,
    //   order 2.
    //
    //   With P_l^2 = sqrt((l+2)!/(l-2)!) d^l_{20}, this kernel is
    //   (2l+1)/(4pi) d^l_{20} times sqrt((l-1)(l+2)/[l(l+1)]), which -> 1
    //   at large l. The C_l^gs summed against it carries
    //   sqrt((l-1)l(l+1)(l+2)) on its source leg (over (l+1/2)^2 in the
    //   ell_prefactor2 of C_gs_tomo_limber_work, over k^2 in the F_src of
    //   C_gs_tomo): relative to the d^l_{20} sum, the code applies both.
    //
    //   As with xi_pm, the kernel is bin-averaged over [theta_min, theta_max]:
    //
    //     Pl(i,l) = 1/(xmin - xmax) * integral_{xmax}^{xmin} kernel_l(x) dx
    //
    //   where xmin = cos(theta_min), xmax = cos(theta_max)
    //   (set_bin_average's convention: min/max track the theta edges,
    //   so xmin > xmax numerically).
    //
    // ANALYTIC BIN INTEGRATION:
    //   The associated Legendre polynomial of order 2 is
    //     P_l^2(x) = (1-x^2) * P_l''(x),
    //   and Legendre's differential equation turns that into first
    //   derivatives and below:
    //     (1-x^2) P_l''(x) = 2x P_l'(x) - l(l+1) P_l(x).
    //
    //   Integrating with
    //     integral x*P_l'(x) dx = x*P_l - integral P_l dx
    //     integral P_l(x) dx    = [P_{l+1} - P_{l-1}] / (2l+1)
    //   and regrouping with (2l+1)*x*P_l = (l+1)*P_{l+1} + l*P_{l-1}
    //   gives the antiderivative in the form the code uses:
    //
    //     integral P_l^2(x) dx = (l+2/(2l+1)) * P_{l-1}(x)
    //                          + (2-l) * x * P_l(x)
    //                          - 2/(2l+1) * P_{l+1}(x)
    //
    //   The bin-averaged kernel is then the difference of these
    //   antiderivatives evaluated at the two bin edges, divided by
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

    free(P);
    if (NULL != Cl) {
      free(Cl);
    }
    Cl = (double**) malloc2d(NSIZE, Ntable.LMAX);
  }

  if (fdiff2(cache[0], cosmology.random) ||
      fdiff2(cache[1], nuisance.random_photoz_shear) ||
      fdiff2(cache[2], nuisance.random_photoz_clustering) ||
      fdiff2(cache[3], nuisance.random_ia) ||
      fdiff2(cache[4], redshift.random_shear) ||
      fdiff2(cache[5], redshift.random_clustering) ||
      fdiff2(cache[6], Ntable.random) ||
      fdiff2(cache[7], nuisance.random_galaxy_bias) ||
      cache_limber != limber ||
      // the early-exit tolerance by value: setting it and setting it
      // back must rebuild w_vec both times (init_nonlimber_tolerance)
      cache_tol != nonlimber_tolerance_gs() ||
      cache[8] != (uint64_t) NSIZE ||
      // the (lens, source) pair behind each spectrum index: a new
      // pair list of the same length moves every entry
      fdiff2(cache[9], tomo.random_ggl) ||
      fdiff2(cache[10], (uint64_t) include_HOD_GX) ||
      fdiff2(cache[11], (uint64_t) include_halo_IA) ||
      fdiff2(cache[12], nuisance.random_ia_halo) ||
      0 != memcmp(cached_hm, like.halo_model, sizeof cached_hm))
  {
    const int lmin = 1;
    for (int i=0; i<NSIZE; i++) {
      for (int l=0; l<lmin; l++) {
        Cl[i][l] = 0.0;
      }
    }

    // init static vars. ZL(nz)/ZS(nz) (redshift_spline.c) map the flat
    // ggl pair index nz = 0..ggl_Npowerspectra-1 to its lens and source
    // bins; N_ggl(ni, nj) below is the inverse map (-1 for pairs the
    // data vector excludes).
    (void) C_gs_tomo_limber((double) limits.LMIN_tab + 1, ZL(0), ZS(0));
    if (1 == limber) {
      C_gs_tomo_limber_nointerp_batch(lmin, limits.LMIN_tab, NSIZE, Cl);
      #pragma omp parallel for schedule(static)
      for (int nz = 0; nz < NSIZE; nz++) {
        C_gs_tomo_limber_fill(nz, limits.LMIN_tab, Ntable.LMAX, lnell, Cl[nz]);
      }
    }
    else {
      // Switch-to-Limber tolerance of the non-Limber gs path
      // (nonlimber_tolerance_gs(): 0.01 by default, divided above
      // accuracy boost 1; init_nonlimber_tolerance). A pair whose C_l
      // agrees with Limber within it at the last multipole of a block of
      // 16 takes the Limber values from there.
      //
      // The switch multipole is an integer that moves with the
      // parameters, so a finite-difference derivative can see a step;
      // 0 disables the switch (every pair is non-Limber up to the cap).
      const double tolerance = nonlimber_tolerance_gs();
      C_gs_tomo(Cl, tolerance);
      #pragma omp parallel for schedule(static)
      for (int nz = 0; nz < NSIZE; nz++) { // LIMBER PART
        C_gs_tomo_limber_fill(nz, limits.LMAX_NOLIMBER, Ntable.LMAX, lnell,
            Cl[nz]);
      }
    }

    // the Hankel sums of every pair and theta bin, then the cache keys
    legendre_sums(NSIZE, Ntable.Ntheta, lmin, Ntable.LMAX, Pl, Cl, w_vec);
    cache[0] = cosmology.random;
    cache[1] = nuisance.random_photoz_shear;
    cache[2] = nuisance.random_photoz_clustering;
    cache[3] = nuisance.random_ia;
    cache[4] = redshift.random_shear;
    cache[5] = redshift.random_clustering;
    cache[6] = Ntable.random;
    cache[7] = nuisance.random_galaxy_bias;
    cache[8] = (uint64_t) NSIZE;
    cache[9] = tomo.random_ggl;
    cache[10] = (uint64_t) include_HOD_GX;
    cache[11] = (uint64_t) include_halo_IA;
    cache[12] = nuisance.random_ia_halo;
    memcpy(cached_hm, like.halo_model, sizeof cached_hm);
    cache_limber = limber;
    cache_tol = nonlimber_tolerance_gs();
  }
  // ---------------------------------------------------------------------------
  if (nt < 0 || nt > Ntable.Ntheta - 1) {
    log_fatal("error in selecting bin number nt = %d (max %d)",
              nt, Ntable.Ntheta);
    exit(1); 
  }
  if (ni < 0 || 
      ni > redshift.clustering_nbin - 1 || 
      nj < 0 || 
      nj > redshift.shear_nbin - 1) {
    log_fatal("error in selecting bin number (ni, nj) = [%d,%d]", ni, nj);
    exit(1);
  }
  
  if (test_zoverlap(ni,nj)) {
    const int q = N_ggl(ni,nj)*Ntable.Ntheta + nt;
    if (q < 0 || q > NSIZE*Ntable.Ntheta - 1) {
      log_fatal("internal logic error in selecting bin number");
      exit(1);
    }
    return w_vec[q];
  }
  else {
    return 0.0;
  }
}

// ---------------------------------------------------------------------------
// Galaxy clustering real-space two-point correlation function w(theta) with
// bin-averaged Hankel transform.
//
// Computes w(theta) by summing the galaxy clustering angular power spectrum
// C_l^gg against a bin-averaged Legendre polynomial kernel Pl:
//
//   w(theta_i) = sum_l Pl(i,l) * C_l^gg
//
// The kernel Pl encodes the bin-averaged P_l(cos(theta)) projection
// (spin-0 x spin-0), computed from Legendre polynomials at the bin edges.
//
// The C_l array is filled via two paths depending on the limber flag:
//   limber = 1: full Limber approximation
//     1. Low-ell (l = 1..LMIN_tab-1): batch quadrature via
//        C_gg_tomo_limber_nointerp_batch
//     2. High-ell (l = LMIN_tab..LMAX-1): C_gg_tomo_limber_fill
//
//   limber = 0: non-Limber FFTLog (C_cl_tomo,
//     nonlimber/cosmo2D_nonlimber_fkem.c) for l < LMAX_NOLIMBER, then
//     Limber fill for l >= LMAX_NOLIMBER; with use_lowrank_DD_GG = 1 the
//     low-rank path (C_cl_tomo_lowrank, nonlimber/cosmo2D_nonlimber_svd.c)
//     replaces C_cl_tomo, with its own cap lowrank_DD_GG_lmax in place of
//     LMAX_NOLIMBER
//
// The data vector selects the path with like.adopt_limber[LIMBER_GG] (yaml key
// adopt_limber_gg; 0 by default in the real-space projects).
//
// The final Hankel sum is legendre_sums (above), as in w_gammat_tomo.
//
// Only auto-correlations (ni = nj) are supported.
//
// Cache invalidation (the keys of cache[] and the three value keys):
//   - allocations and the Pl kernel: Ntable.random and the lens pair
//     count NSIZE = tomo.clustering_Npowerspectra;
//
//   - C_l and the Legendre sums: cosmology.random,
//     nuisance.random_photoz_clustering, redshift.random_clustering,
//     Ntable.random, nuisance.random_galaxy_bias, redshift.random_shear
//     (with magnification the source n(z) sets the lens range), NSIZE,
//     include_HOD_GX, the limber flag, the packed low-rank DD and
//     nonlinear Kaiser settings (flag, nrank, lmax; Kaiser flag) and the
//     early-exit tolerance nonlimber_tolerance_gg().
//
// The flags and the tolerance are part of the key so that one process
// can switch between the paths and get each bitwise back (the projects'
// tests/data_vector/test_nonlimber_gg.py and test_nonlimber_tolerance.py
// do).
//
// Parameters:
//   nt     - angular bin index (0..Ntable.Ntheta-1)
//   ni     - first lens redshift bin
//   nj     - second lens redshift bin (must equal ni)
//   limber - 1 for full Limber; 0 for non-Limber below LMAX_NOLIMBER
//
// Returns:
//   w(theta_nt) for the auto pair (ni, ni)
// ---------------------------------------------------------------------------
double w_gg_tomo(
    const int nt,     // angular bin index (0..Ntheta-1)
    const int ni,     // first lens redshift bin
    const int nj,     // second lens redshift bin (must equal ni)
    const int limber  // 1 = full Limber, 0 = non-Limber FFTLog + Limber hybrid
  )
{
  static double** Pl = NULL;
  static double* w_vec = NULL;
  static uint64_t cache[MAX_SIZE_ARRAYS];
  static int cached_hm[4] = {-1, -1, -1, -1};
  static double** Cl = NULL;
  static double* lnell = NULL;
  static int cache_limber = -1; // limber flag the cached w_vec was built with
  static uint64_t cache_ggdd = UINT64_MAX; // low-rank DD settings the cached
                                // w_vec was built with, packed flag/nrank/
                                // lmax (see below); the all-ones sentinel
                                // never equals a packed value
  static double cache_tol = -1.0; // early-exit tolerance the cached w_vec
                                  // was built with (-1 = none yet; a valid
                                  // tolerance is >= 0)

  if (0 == Ntable.Ntheta) {
    log_fatal("Ntable.Ntheta not initialized");
    exit(1);
  }

  const int NSIZE = tomo.clustering_Npowerspectra;
  if (NSIZE <= 0) {
    log_fatal("wgg requested but tomo.clustering_Npowerspectra = %d", NSIZE);
    exit(1);
  }
  // tomo.clustering_Npowerspectra is a derived count that only
  // init_ntomo_powerspectra refreshes. The rows below are sized by that
  // pair count, while the non-Limber core writes one row per lens bin:
  // after a lens-bin change without the recount the two disagree, and
  // the core would write rows these tables never allocated
  if (NSIZE != redshift.clustering_nbin) {
    log_fatal("tomo.clustering_Npowerspectra = %d != clustering_nbin = %d: "
              "call init_ntomo_powerspectra after changing the lens bins",
              NSIZE, redshift.clustering_nbin);
    exit(1);
  }

  // one row per clustering pair: cache[6] holds the pair count of the tables
  if (NULL == Pl || 
      NULL == w_vec || 
      NULL == Cl || 
      fdiff2(cache[3], Ntable.random) ||
      cache[6] != (uint64_t) NSIZE)
  {
    const int lmin = 1;

    if (NULL != lnell) {
      free(lnell);
    }
    lnell = (double*) malloc1d(Ntable.LMAX + 1);
    for (int l = 1; l <= Ntable.LMAX; l++) {
      lnell[l] = log((double) l);
    }

    if (NULL != Pl) {
      free(Pl);
    }
    Pl = (double**) malloc2d(Ntable.Ntheta, Ntable.LMAX);
    if (NULL != w_vec) {
      free(w_vec);
    }
    w_vec = (double*) calloc1d(NSIZE*Ntable.Ntheta);

    double*** P = (double***) malloc3d(2, Ntable.Ntheta, Ntable.LMAX + 1);
    double** Pmin  = P[0];
    double** Pmax  = P[1];

    double xmin[Ntable.Ntheta];
    double xmax[Ntable.Ntheta];
    for (int i=0; i<Ntable.Ntheta; i ++)
    { // Cocoa: dont thread (init of static variables inside set_bin_average)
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

    for (int i=0; i<Ntable.Ntheta; i++) {
      for (int l=0; l<lmin; l++) {
        Pl[i][l] = 0.0;
      }
    }
    // -----------------------------------------------------------------------
    // Bin-averaged Hankel transform kernel Pl for w(theta) (galaxy clustering).
    //
    // MOTIVATION:
    //   The galaxy clustering correlation function is:
    //     w(theta) = sum_l (2l+1)/(4*pi) * C_l^gg * P_l(cos(theta))
    //   where P_l(x) is the ordinary Legendre polynomial (spin-0 x spin-0,
    //   no 1/[l(l+1)] prefactor unlike the shear probes).
    //
    //   Bin-averaging over [theta_min, theta_max]:
    //
    //     Pbar(i,l) = 1/(xmin - xmax) * integral_{xmax}^{xmin} P_l(x) dx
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
        const double tmp = (1.0/(xmin[i] - xmax[i]))*(1. / (4.0 * M_PI));
        Pl[i][l] = tmp*(Pmin[i][l + 1] - Pmax[i][l + 1] 
                        - Pmin[i][l - 1] + Pmax[i][l - 1]);
      }
    }

    free(P);

    if (NULL != Cl) {
      free(Cl);
    }
    Cl = (double**) malloc2d(NSIZE, Ntable.LMAX);
  }

  // the low-rank DD settings, packed collision-free into one 64-bit
  // key: a flip of the flag or either knob must invalidate the cached
  // w_vec, and the round-trip test (flag on, then off, in one process)
  // must get the FKEM vector back bitwise.
  //
  // Disjoint bit fields, not decimal multipliers: lmax may reach
  // Ntable.LMAX (~1e5, far past a 1000-wide decimal slot), so decimal
  // packing would alias settings - (nrank 9, lmax 1000) and (nrank 8,
  // lmax 2000) pack identically - and silently serve an out-of-date data
  // vector. lmax < 2^24 and nrank < 2^16 can never cross their fields;
  // the nonlinear Kaiser flag takes its own bit above them.
  const uint64_t ggdd = ((uint64_t) use_nonlinear_kaiser_GG << 48) |
                        ((uint64_t) use_lowrank_DD_GG << 40) |
                        ((uint64_t) lowrank_DD_GG_nrank << 24) |
                        (uint64_t) lowrank_DD_GG_lmax;

  if (fdiff2(cache[0], cosmology.random) ||
      fdiff2(cache[1], nuisance.random_photoz_clustering) ||
      fdiff2(cache[2], redshift.random_clustering) ||
      fdiff2(cache[3], Ntable.random) ||
      fdiff2(cache[4], nuisance.random_galaxy_bias) ||
      // redshift.random_shear: with magnification bias on, amax_lens
      // (redshift_spline.c) ends the lens range at the source z_min,
      // so a new source n(z) alone moves these integrals
      fdiff2(cache[5], redshift.random_shear) ||
      cache_limber != limber ||
      cache_ggdd != ggdd ||
      // the early-exit tolerance by value: setting it and setting it
      // back must rebuild w_vec both times (init_nonlimber_tolerance)
      cache_tol != nonlimber_tolerance_gg() ||
      cache[6] != (uint64_t) NSIZE ||
      fdiff2(cache[7], (uint64_t) include_HOD_GX) ||
      0 != memcmp(cached_hm, like.halo_model, sizeof cached_hm))
  {
    const int lmin = 1;
    for (int i=0; i<NSIZE; i++) {
      for (int l=0; l<lmin; l++) {
        Cl[i][l] = 0.0;
      }
    }               
    // init static vars
    (void) C_gg_tomo_limber((double) limits.LMIN_tab + 1, 0, 0);
    if (1 == limber) {
      C_gg_tomo_limber_nointerp_batch(lmin, limits.LMIN_tab, NSIZE, Cl);
      #pragma omp parallel for schedule(static)
      for (int nz = 0; nz < NSIZE; nz++) {
        C_gg_tomo_limber_fill(nz, limits.LMIN_tab, Ntable.LMAX, lnell, Cl[nz]);
      }
    }
    else {
      // Switch-to-Limber tolerance of the non-Limber gg path
      // (nonlimber_tolerance_gg(): 0.002 by default, divided above
      // accuracy boost 1; init_nonlimber_tolerance).
      //
      // The per-bin early exit of C_cl_tomo hands the multipoles above
      // its switch point l_s to the Limber table while the exact C_l
      // still differs from Limber by up to the tolerance.
      //
      // That difference is real beyond-Limber and RSD power. It scales
      // as the extended-Limber correction (chi0/sigma_chi)^2/(l + 0.5)^2
      // of each lens kernel, with chi0 the comoving distance to the
      // center of the lens bin and sigma_chi the radial width of its
      // kernel. So the tolerance bounds a physical modeling step at l_s,
      // not a numerical one.
      //
      // l_s is a multiple of 16 that moves with the parameters, so a
      // finite-difference derivative whose stencil points straddle a
      // switch sees a step in the model. A tolerance of 0 disables the
      // switch: every bin is non-Limber up to the cap, which the Fisher
      // evaluations use.
      const double tolerance = nonlimber_tolerance_gg();
      if (1 == use_lowrank_DD_GG) {
        // the low-rank DD path, with its own cap: the
        // non-Limber C_l run up to lowrank_DD_GG_lmax, the Limber fill
        // from there (the setter guarantees lmax in [32, Ntable.LMAX],
        // above the interpolation table's first multipole LMIN_tab)
        C_cl_tomo_lowrank(Cl, tolerance);
        #pragma omp parallel for schedule(static)
        for (int nz=0; nz<NSIZE; nz++) { // LIMBER PART
          C_gg_tomo_limber_fill(nz, lowrank_DD_GG_lmax, Ntable.LMAX,
                                lnell, Cl[nz]);
        }
      }
      else {
        C_cl_tomo(Cl, tolerance);
        #pragma omp parallel for schedule(static)
        for (int nz=0; nz<NSIZE; nz++) { // LIMBER PART
          C_gg_tomo_limber_fill(nz, limits.LMAX_NOLIMBER, Ntable.LMAX,
                                lnell, Cl[nz]);
        }
      }
    }

    // the Hankel sums of every lens bin and theta bin, then the cache keys
    legendre_sums(NSIZE, Ntable.Ntheta, lmin, Ntable.LMAX, Pl, Cl, w_vec);
    cache[0] = cosmology.random;
    cache[1] = nuisance.random_photoz_clustering;
    cache[2] = redshift.random_clustering;
    cache[3] = Ntable.random;
    cache[4] = nuisance.random_galaxy_bias;
    cache[5] = redshift.random_shear;
    cache[6] = (uint64_t) NSIZE;
    cache[7] = (uint64_t) include_HOD_GX;
    memcpy(cached_hm, like.halo_model, sizeof cached_hm);
    cache_limber = limber;
    cache_ggdd = ggdd;
    cache_tol = nonlimber_tolerance_gg();
  }

  if (nt < 0 || nt > Ntable.Ntheta - 1) {
    log_fatal("error in selecting bin number nt = %d (max %d)",
              nt, Ntable.Ntheta);
    exit(1); 
  }
  if (ni < 0 || 
      ni > redshift.clustering_nbin - 1 || 
      nj < 0 || 
      nj > redshift.clustering_nbin - 1)
  {
    log_fatal("error in selecting bin number (ni,nj) = [%d,%d]",ni,nj);
    exit(1);
  }
  if (ni != nj) {
    log_fatal("ni != nj tomography not supported");
    exit(1);
  }
  const int q = ni * Ntable.Ntheta + nt;
  if (q  < 0 || q > NSIZE*Ntable.Ntheta - 1) {
    log_fatal("internal logic error in selecting bin number");
    exit(1);
  }  
  return w_vec[q];
}

// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// Limber Approximation (Angular Power Spectrum)
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// The cosmo_nodes of the Limber engines: chi, D, f_K and H/H0 at every
// quadrature node, independent of l and of the tomographic bins. The
// struct, its column enum and its memory layout are in cosmo2D.h. The
// _work engines of this file (ss, gs, gg) read them in their vectorized
// inner loops, as do the gk and ks engines of
// cmb_data_vector/cosmo2D_cmb.c.
// ---------------------------------------------------------------------------


// ---------------------------------------------------------------------------
// Create cosmo_nodes by evaluating cosmological functions at all Gauss-Legendre
// quadrature points in the scale factor range [amin, amax].
//
// The quadrature points and weights come from the GSL fixed-order table w,
// which is shared with the Limber integration routines. The number of points
// is set by the caller in two steps: the yaml integration_accuracy
// (Ntable.high_def_integration) picks a base order from the probe's
// ladder, and the probe's multiplier (Ntable.integration_accuracy_ss,
// _gs, _gg, ...) scales it (malloc_gslint_glfixed_scaled). Both refine
// the integral while keeping its physical support [amin, amax] fixed.
//
// Flat cosmology: the CN_FK column stores the comoving distance chi,
// which equals the comoving angular diameter distance f_K only for zero
// curvature. A curved cosmology would need f_K(chi) of cosmo3D.c here.
//
// Thread safety: the loop over nodes runs single-threaded, so it safely
// performs the first (lazy) initialization of the static interpolation
// tables inside chi_all, growfac and hoverh0v2 when needed.
//
// Returns:
//   a cosmo_nodes whose data[CN_NPARAMS][npts] is filled at every node;
//   the caller releases it with free_cosmo_nodes
// ---------------------------------------------------------------------------
cosmo_nodes create_cosmo_nodes(
    const double amin,                      // lower integration bound in a
    const double amax,                      // upper integration bound in a
    const gsl_integration_glfixed_table* w  // quadrature nodes and weights
  )
{
  cosmo_nodes cn;
  cn.npts = (int) w->n;
  cn.data = (double**) malloc2d(CN_NPARAMS, cn.npts);

  for (int p = 0; p < cn.npts; p++) {
    gsl_integration_glfixed_point(amin,
                                  amax,
                                  p,
                                  &cn.data[CN_A][p],
                                  &cn.data[CN_WT][p],
                                  w);
    const double a      = cn.data[CN_A][p];
    struct chis chidchi = chi_all(a);
    cn.data[CN_FK][p]   = chidchi.chi;
    cn.data[CN_GROWFAC][p] = growfac(a);
    cn.data[CN_HOVERH0][p] = hoverh0v2(a, chidchi.dchida);
    cn.data[CN_DCHIDA][p]  = chidchi.dchida;
  }
  return cn;
}

// ---------------------------------------------------------------------------
// Release the data block of a cosmo_nodes created by create_cosmo_nodes.
// The struct itself is caller-owned storage; only data is heap allocated
// (one malloc2d block, so a single free releases it).
//
// Parameters:
//   cn - the cosmo_nodes whose data block to release
//
// Returns:
//   nothing
// ---------------------------------------------------------------------------
void free_cosmo_nodes(cosmo_nodes* cn) {
  free(cn->data);
}

// The order of the last shear rule, for numerical diagnostics.
// reset_Ntable_struct advances ntable_reset_epoch, which hides the order
// of the previous setup. Zero also marks an unresolved cutoff, so it
// cannot certify a convergence comparison.
static int resolved_shear_order;
static uint64_t shear_rule_epoch;

int get_shear_quadrature_nodes(void)
{
  return shear_rule_epoch == ntable_reset_epoch ? resolved_shear_order : 0;
}

// ---------------------------------------------------------------------------
// The shear rule: one Gauss-Legendre grid on [amin, amax], shared by
// every shear pair.
//
// A shifted source distribution with a nonzero final sample has a jump
// at its cutoff e. A step equal to one below e and zero above integrates
// to e - amin. When at least two bins have nonzero final samples,
// shear_cutoffs lists the distinct interior jumps. For each one, move
// weight between the two nodes bracketing e. A successful transfer
// integrates the step and preserves the total weight up to roundoff.
// The nodes, the geometry at the nodes and n(z) do not change.
//
// Retries. A cutoff needs a gap of its own between two nodes, and both
// weights must stay positive after the transfer. Otherwise the rule
// doubles its order and starts again, up to limit nodes.
//
// At the limit the function keeps the finest estimate and logs a warning:
//   - cutoffs that share a gap act as one cutoff at the midpoint of the
//     first and the last;
//   - a cutoff outside the nodes, or without a positive transfer, keeps
//     the weights.
// get_shear_quadrature_nodes then returns zero, so this rule cannot
// certify a convergence test.
//
// Only the data-vector shear rule and its scale-cut normalization use
// this correction. The Gaussian covariance builds its own common rule.
// ---------------------------------------------------------------------------
static cosmo_nodes shear_nodes(
    const double amax,                         // maximum scale factor
    const gsl_integration_glfixed_table* rule  // Gauss-Legendre quadrature rule
  )
{
  double edges[MAX_SIZE_ARRAYS];
  const double amin = 1.0/(1.0 + zmax_ss_limber());
  const int nedge = shear_cutoffs(amin, amax, edges);
  cosmo_nodes cn = create_cosmo_nodes(amin, amax, rule);

  // Stop doubling at 32768 nodes if a cutoff remains unresolved.
  // Keep a larger order explicitly requested by the caller.
  const int limit = 32768;
  int unresolved = 0;
  while (nedge > 0) {
    const int at_limit = cn.npts >= limit;
    double* wt = cn.data[CN_WT];
    const double* a = cn.data[CN_A];
    double cumulative = 0.0;
    int right = 0;
    int retry = 0;

    for (int j=0; j<nedge; j++) {
      double edge = edges[j];
      while (right < cn.npts && a[right] < edge) {
        cumulative += wt[right];
        right++;
      }

      // Two jumps in the same gap impose different target sums on the
      // same nodes. First try a finer grid. At the limit the midpoint
      // minimizes the largest error in the two extreme step integrals.
      if (0 == right || right == cn.npts || a[right] == edge ||
          (j+1 < nedge && edges[j+1] <= a[right])) {
        if (!at_limit) {
          retry = 1;
          break;
        }
        unresolved = 1;
        if (0 == right || right == cn.npts) {
          continue;
        }
        while (j+1 < nedge && edges[j+1] <= a[right]) {
          j++;
        }
        edge += 0.5*(edges[j] - edge);
      }

      const double transfer = (edge - amin) - cumulative;
      if (!(wt[right-1] + transfer > 0.0 &&
          wt[right] - transfer > 0.0)) {
        if (!at_limit) {
          retry = 1;
          break;
        }
        // Keep the positive weights when no admissible transfer exists.
        unresolved = 1;
        continue;
      }
      wt[right-1] += transfer;
      wt[right] -= transfer;
      cumulative += transfer;
    }
    if (!retry) {
      break;
    }

    // Discard every partial correction before trying the denser rule.
    const int order = cn.npts > limit/2 ? limit : 2*cn.npts;
    free_cosmo_nodes(&cn);
    gsl_integration_glfixed_table* finer = malloc_gslint_glfixed(order);
    cn = create_cosmo_nodes(amin, amax, finer);
    gsl_integration_glfixed_table_free(finer);
  }
  if (unresolved) {
    log_warn("Shear cutoffs unresolved at %d nodes. Keeping the finest "
             "estimate without certifying convergence.", cn.npts);
  }
  shear_rule_epoch = ntable_reset_epoch;
  resolved_shear_order = unresolved ? 0 : cn.npts;
  return cn;
}

// ---------------------------------------------------------------------------
// Near edge (largest scale factor) of the photo-z padded n(z) support of
// lens bin ni:
//
//   zmin = (zdist_zmin[ni] - zmean[ni]) * sigma_ni + zmean[ni]
//   a_nz = 1 / (1 + max(zmin - 2*|dz_ni|, 0.001))
//
// with stretch sigma_ni =
// nuisance.photoz[PHOTOZ_LENS][PHOTOZ_STRETCH][ni] and shift
// dz_ni = nuisance.photoz[PHOTOZ_LENS][PHOTOZ_SHIFT][ni]. The
// stretched table edge is padded by one |dz_ni| for either sign of
// the shift and one more as margin.
//
// This is the bound amax_lens (redshift_spline.c) returns for a bin
// without magnification, written with the same operations in the same
// order, so the two are the same double: keep them in step. With
// magnification amax_lens moves past a_nz to the lower edge of the source
// sample, and a_nz stays the near edge of the padded lens n(z), the
// support of the density kernel W_gal.
//
// Parameters:
//   ni - lens tomographic bin index (0 .. clustering_nbin-1)
//
// Returns:
//   the largest scale factor of the bin's padded n(z) support
// ---------------------------------------------------------------------------
static double amax_lens_nz(const int ni)
{
  // redshift floor of amax_lens: it keeps a < 1, where the kernels are defined
  const double z_floor = 0.001;

  const double zmin =
    (redshift.clustering_zdist_z[RANGE_MIN][ni]
      - redshift.clustering_zdist_z[ZDIST_MEAN][ni])
      *nuisance.photoz[PHOTOZ_LENS][PHOTOZ_STRETCH][ni]
      + redshift.clustering_zdist_z[ZDIST_MEAN][ni];
  return 1. / (
      1 + fmax(zmin -2.*fabs(nuisance.photoz[PHOTOZ_LENS][PHOTOZ_SHIFT][ni]),
               z_floor));
}

// ---------------------------------------------------------------------------
// Gauss-Legendre nodes of lens bin ni on its Limber range [amin_lens(ni),
// amax_lens(ni)]: the nodes of the C_gs and C_gg Limber integrals, of
// C_gk (cmb_data_vector/cosmo2D_cmb.c), and so of the Limber terms the
// non-Limber C_cl_tomo and C_gs_tomo (nonlimber/cosmo2D_nonlimber_fkem.c)
// subtract.
//
// Why the range is split. Without magnification the range is the bin's
// photo-z padded n(z) support, and one rule w covers it. With
// magnification (gbmag(0, ni) != 0) amax_lens widens the range down to the
// lower edge of the source sample, because the magnification kernel W_mag
// has support in front of the lens galaxies.
//
// One rule on the widened range spreads its nodes over the whole
// foreground and leaves fewer on the narrow density kernel W_gal. The
// density terms then depend on how far the range stretches, and b_mag = 0
// against any b_mag != 0 changes the resolution of the density terms, not
// only the physics.
//
// The widened range is therefore split at a_nz = amax_lens_nz(ni), the
// near edge of the padded n(z) support, into two panels, each a full rule
// w on its own interval:
//
//   n(z) panel        [amin_lens, a_nz]: node for node the rule of the bin
//                     without magnification; every density term lives here
//   foreground panel  [a_nz, amax_lens]: in front of the padded n(z)
//                     support, where the magnification kernel carries the
//                     signal
//
// Each panel is a full copy of the probe's rule w, with the order that
// its integration_accuracy ladder and integration_accuracy_<probe>
// multiplier give. The resolution of the density kernel therefore does
// not depend on the extent of the foreground. This split is why the
// callers allocate w for up to two panels.
//
// Nodes 0 .. w->n - 1 are the n(z) panel and the rest the foreground (the
// layout of the cluster bins in cluster_data_vector/cosmo2D_cluster.c). A
// Limber sum runs over all cn.npts nodes of its bin, so the consumers need
// only the count, which is larger for a bin with the foreground panel.
//
// One rule over the whole range (create_cosmo_nodes) remains when
//   - the bin has no magnification: amax_lens = a_nz, nothing to split,
//     and the nodes are bitwise those of the unsplit design;
//   - the foreground is empty: the source sample starts behind a_nz, so
//     amax_lens is the nearer bound;
//   - COSMO2D_LENS_SINGLE_RULE is defined: every bin, the reference for
//     debugging the split.
//
// Thread safety: call it outside parallel regions; like create_cosmo_nodes
// it performs the lazy initialization of chi_all, growfac and hoverh0v2.
//
// Parameters:
//   ni - lens tomographic bin index (0 .. clustering_nbin-1)
//   w  - Gauss-Legendre rule of each panel
//
// Returns:
//   a cosmo_nodes the caller releases with free_cosmo_nodes
// ---------------------------------------------------------------------------
cosmo_nodes create_cosmo_nodes_lens(
    const int ni,                            // lens tomographic bin
    const gsl_integration_glfixed_table* w   // Gauss-Legendre rule per panel
  )
{
  // --- 1. THE LIMBER RANGE AND THE NEAR EDGE OF THE N(Z) SUPPORT ---
  const double amin = amin_lens(ni);
  const double amax = amax_lens(ni);
  const double a_nz = amax_lens_nz(ni);

  const int has_magnification = (0 != gbmag(0.0, ni));
  const int has_foreground    = (a_nz < amax);
  const int has_nz_panel      = (amin < a_nz);

  int split = 0;
  if (has_magnification && has_foreground && has_nz_panel) {
    split = 1;
  }
#ifdef COSMO2D_LENS_SINGLE_RULE
  split = 0; // the reference: one rule on every bin
#endif

  if (0 == split) {
    return create_cosmo_nodes(amin, amax, w);
  }

  // --- 2. TWO PANELS, ONE RULE EACH, CONCATENATED (N(Z) PANEL FIRST) ---
  const int nodes_per_panel = (int) w->n;

  const double panel_lower[2] = {amin, a_nz};  // n(z) panel, foreground
  const double panel_upper[2] = {a_nz, amax};

  cosmo_nodes cn;
  cn.npts = 2*nodes_per_panel;
  cn.data = (double**) malloc2d(CN_NPARAMS, cn.npts);

  for (int panel = 0; panel < 2; panel++) {
    for (int q = 0; q < nodes_per_panel; q++) {
      const int p = panel*nodes_per_panel + q;

      // node q of the rule, mapped onto the panel's interval
      gsl_integration_glfixed_point(panel_lower[panel],
                                    panel_upper[panel],
                                    q,
                                    &cn.data[CN_A][p],
                                    &cn.data[CN_WT][p],
                                    w);

      // the cosmology at the node, as in create_cosmo_nodes
      const double a      = cn.data[CN_A][p];
      struct chis chidchi = chi_all(a);
      cn.data[CN_FK][p]      = chidchi.chi;
      cn.data[CN_GROWFAC][p] = growfac(a);
      cn.data[CN_HOVERH0][p] = hoverh0v2(a, chidchi.dchida);
      cn.data[CN_DCHIDA][p]  = chidchi.dchida;
    }
  }
  return cn;
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// SS = SHEAR SHEAR
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// TATT shear-shear EE integrand core.
// Pure arithmetic on preloaded scalars for vectorization.
//
// Extends NLA with tidal torquing (C2), density weighting (bta) and
// one-loop IA kernels (tt, ta, ta_dE, mix). The structure is the
// expanded product
//   (WK1 - WS1*IA1) * (WK2 - WS2*IA2)
// with the linear piece IA_i = C1i*PK.
//
// In the terms beyond linear order the one-loop spectra stand in the
// place of PK - they are complete correlators, not factors that multiply
// PK:
// - C1*bta picks the density-weighted kernels ta_dE and ta;
// - 5*C2 picks the tidal-torquing kernels mixA+mixB (A_{0|E2} and
//   B_{0|E2} of Blazek et al. 2019, both E mode) and mixEE;
// - 25*C2*C2 picks the tidal-tidal kernel tt (the 5 and 25 are
//   explained below).
//
// Where the factors 5 and 25 come from: Blazek et al. 2019
// (arXiv:1708.09247) define the tidal-torquing amplitude as
//   C2 = 5 * A2 * Cbar1 * rho_crit * Omega_m^2 / (Omega_m,fid * D(z)^2)
// while IA_A2_Z1 (IA.c) returns A2 * Omega_m * c1rhocrit_ia / D^2: one
// power of Omega_m (the DES Y1 scaling of Troxel et al. 2018, noted by
// Blazek et al. 2019) and the 5 left out.
//
// The 5 is applied here instead, one per power of the quadratic field in
// each correlator: 5*C2 in the terms linear in C2, 25 = 5^2 in the C2*C2
// (tt) term.
//
// Parameters:
//   PK     - P_delta(k, a): nonlinear matter power spectrum
//   WK1    - W_kappa(a, fK, n1): lensing convergence kernel, bin 1
//   WK2    - W_kappa(a, fK, n2): lensing convergence kernel, bin 2
//   WS1    - W_source(a, n1, h/h0): source distribution, bin 1
//   WS2    - W_source(a, n2, h/h0): source distribution, bin 2
//   C11    - IA_A1(a, D, n1): linear tidal alignment amplitude, bin 1
//   C12    - IA_A1(a, D, n2): linear tidal alignment amplitude, bin 2
//   C21    - IA_A2(a, D, n1): quadratic tidal alignment amplitude, bin 1
//   C22    - IA_A2(a, D, n2): quadratic tidal alignment amplitude, bin 2
//   bta1   - IA_BTA(a, D, n1): density weighting of tidal field, bin 1
//   bta2   - IA_BTA(a, D, n2): density weighting of tidal field, bin 2
//   tt     - g4 * P_tt(k): tidal-tidal one-loop kernel (FPTIA_TT_E)
//   ta_dE1 - g4 * P_ta_dE1(k): tidal-density E-mode kernel (FPTIA_TA_DE1)
//   ta_dE2 - g4 * P_ta_dE2(k): tidal-density E-mode kernel (FPTIA_TA_DE2)
//   ta     - g4 * P_ta(k): tidal-alignment one-loop kernel (FPTIA_TA_0E0E)
//   mixA   - g4 * P_mixA(k): A_{0|E2}, tidal-torquing kernel (FPTIA_MIX_A)
//   mixB   - g4 * P_mixB(k): B_{0|E2}, tidal-torquing kernel; an E-mode
//            term, "B" names the correlator (FPTIA_MIX_B)
//   mixEE  - g4 * P_mixEE(k): mixed EE one-loop kernel (FPTIA_MIX_DEE)
//
// Returns:
//   the EE integrand value at one quadrature node (no dchida/fK^2
//   amplitude and no quadrature weight - the caller applies both)
// ---------------------------------------------------------------------------
// Keep this function inline for vectorization.
static inline double int_for_C_ss_tomo_limber_tatt_EE_core(
    const double PK,     // P_delta(k, a): nonlinear matter power spectrum
    const double WK1,    // W_kappa(a, fK, n1): lensing convergence kernel, bin 1
    const double WK2,    // W_kappa(a, fK, n2): lensing convergence kernel, bin 2
    const double WS1,    // W_source(a, n1, h/h0): source distribution, bin 1
    const double WS2,    // W_source(a, n2, h/h0): source distribution, bin 2
    const double C11,    // IA_A1(a, D, n1): linear tidal alignment amplitude, bin 1
    const double C12,    // IA_A1(a, D, n2): linear tidal alignment amplitude, bin 2
    const double C21,    // IA_A2(a, D, n1): quadratic tidal alignment amplitude, bin 1
    const double C22,    // IA_A2(a, D, n2): quadratic tidal alignment amplitude, bin 2
    const double bta1,   // IA_BTA(a, D, n1): density weighting of tidal field, bin 1
    const double bta2,   // IA_BTA(a, D, n2): density weighting of tidal field, bin 2
    const double tt,     // g4 * P_tt(k) (FPTIA_TT_E)
    const double ta_dE1, // g4 * P_ta_dE1(k) (FPTIA_TA_DE1)
    const double ta_dE2, // g4 * P_ta_dE2(k) (FPTIA_TA_DE2)
    const double ta,     // g4 * P_ta(k) (FPTIA_TA_0E0E)
    const double mixA,   // g4 * P_mixA(k) (FPTIA_MIX_A)
    const double mixB,   // g4 * P_mixB(k) (FPTIA_MIX_B)
    const double mixEE   // g4 * P_mixEE(k) (FPTIA_MIX_DEE)
  )
{
  const double ans = WK1*WK2*PK
              - WS1*WK2*(C11*PK + C11*bta1*(ta_dE1+ta_dE2) - 5*C21*(mixA+mixB))
              - WS2*WK1*(C12*PK + C12*bta2*(ta_dE1+ta_dE2) - 5*C22*(mixA+mixB))
              + WS1*WS2*(C11*C12*PK
                         + C11*C12*(bta1*bta2*ta + (bta1+bta2)*(ta_dE1+ta_dE2))
                         - 5.*(C11*C22 + C12*C21)*(mixA+mixB)
                         - 5.*(C11*bta1*C22+C12*bta2*C21)*mixEE
                         + 25.*C21*C22*tt);
  return ans;
}

// ---------------------------------------------------------------------------
// TATT shear-shear BB integrand core.
// Pure arithmetic on preloaded scalars for vectorization.
//
// BB modes arise only from the IA terms quadratic in the fields (density
// weighting, bta, and tidal torquing, C2). There is no tree-level BB
// contribution, so WK does not appear:
//   BB = WS1*WS2 * (C11*C12*bta1*bta2*ta
//                    - 5*(C11*bta1*C22 + C12*bta2*C21)*mix
//                    + 25*C21*C22*tt)
//
// For NLA the one-loop kernels (tt, ta, mix) are zero, so BB = 0
// identically, whatever C2 and bta are. The 5/25 factors are the Blazek
// et al. 2019 C2 normalization, applied once per power of the quadratic
// field (see the EE core above).
//
// Parameters:
//   PK   - P_delta(k, a): NL MPS (unused but kept for API consistency)
//   WK1  - W_kappa(a, fK, n1): convergence kernel (unused, no tree level)
//   WK2  - W_kappa(a, fK, n2): convergence kernel (unused, no tree level)
//   WS1  - W_source(a, n1, h/h0): source distribution, bin 1
//   WS2  - W_source(a, n2, h/h0): source distribution, bin 2
//   C11  - IA_A1(a, D, n1): linear tidal alignment amplitude, bin 1
//   C12  - IA_A1(a, D, n2): linear tidal alignment amplitude, bin 2
//   C21  - IA_A2(a, D, n1): quadratic tidal alignment amplitude, bin 1
//   C22  - IA_A2(a, D, n2): quadratic tidal alignment amplitude, bin 2
//   bta1 - IA_BTA(a, D, n1): density weighting of tidal field, bin 1
//   bta2 - IA_BTA(a, D, n2): density weighting of tidal field, bin 2
//   tt   - g4 * P_tt_BB(k): tidal-tidal BB one-loop kernel (FPTIA_TT_B)
//   ta   - g4 * P_ta_BB(k): tidal-alignment BB kernel (FPTIA_TA_0B0B)
//   mix  - g4 * P_mix_BB(k): mixed BB one-loop kernel (FPTIA_MIX_DBB)
//
// Returns:
//   the BB integrand value at one quadrature node (no dchida/fK^2
//   amplitude and no quadrature weight - the caller applies both)
// ---------------------------------------------------------------------------
// Keep this function inline for vectorization.
static inline double int_for_C_ss_tomo_limber_tatt_BB_core(
    const double PK,   // P_delta(k, a): NL MPS (unused but kept for API consistency)
    const double WK1,  // W_kappa(a, fK, n1): convergence kernel (unused, no tree level)
    const double WK2,  // W_kappa(a, fK, n2): convergence kernel (unused, no tree level)
    const double WS1,  // W_source(a, n1, h/h0): source distribution, bin 1
    const double WS2,  // W_source(a, n2, h/h0): source distribution, bin 2
    const double C11,  // IA_A1(a, D, n1): linear tidal alignment amplitude, bin 1
    const double C12,  // IA_A1(a, D, n2): linear tidal alignment amplitude, bin 2
    const double C21,  // IA_A2(a, D, n1): quadratic tidal alignment amplitude, bin 1
    const double C22,  // IA_A2(a, D, n2): quadratic tidal alignment amplitude, bin 2
    const double bta1, // IA_BTA(a, D, n1): density weighting of tidal field, bin 1
    const double bta2, // IA_BTA(a, D, n2): density weighting of tidal field, bin 2
    const double tt,   // g4 * P_tt_BB(k) (FPTIA_TT_B)
    const double ta,   // g4 * P_ta_BB(k) (FPTIA_TA_0B0B)
    const double mix   // g4 * P_mix_BB(k) (FPTIA_MIX_DBB)
  )
{
  const double ans = WS1*WS2*(C11*C12*bta1*bta2*ta
                       - 5.*(C11*bta1*C22+C12*bta2*C21)*mix
                       + 25.*C21*C22*tt);
  return ans;
}

// ---------------------------------------------------------------------------
// Single-ell shear-shear C_l: a point diagnostic on the batch engine.
//
// Runs one C_ss_tomo_limber_nointerp_ells call at a single multipole and
// reads one entry, so it pays the whole-tomography batch cost per call
// (every enumerated Z1 <= Z2 pair is computed even though one number is
// returned). Never loop this over (l, ni, nj): call
// C_ss_tomo_limber_nointerp_ells once and index the result instead.
//
// It is the exact per-multipole entry point a future non-Limber
// computation needs. The non-Limber pipelines evaluate the Limber part
// per integer multipole; C_cl_tomo and C_gs_tomo
// (nonlimber/cosmo2D_nonlimber_fkem.c) take it from their batch engines.
//
// The gs and gg point diagnostics below follow the same pattern.
//
// Returns:
//   C_l^EE (EE = 1) or C_l^BB (EE = 0) of the (ni, nj) pair with the full
//   Limber model (nonlinear P_delta, the configured IA model)
// ---------------------------------------------------------------------------
// A single call evaluates all bins. Use the batch routine for a grid.
double C_ss_tomo_limber_nointerp(
    const double l, // multipole moment
    const int ni,   // first source redshift bin index
    const int nj,   // second source redshift bin index
    const int EE    // 1 for E-mode power spectrum, 0 for B-mode
  )
{
  if (ni < 0 || ni > redshift.shear_nbin -1 ||
      nj < 0 || nj > redshift.shear_nbin -1) {
    log_fatal("invalid bin input (ni, nj) = (%d, %d)", ni, nj);
    exit(1);
  }
  const int NSIZE = tomo.shear_Npowerspectra;
  double** tmp_EE = (double**) malloc2d(NSIZE, 1);
  double** tmp_BB = (double**) malloc2d(NSIZE, 1);
  const double ell = l;

  C_ss_tomo_limber_nointerp_ells(&ell, 1, NSIZE, tmp_EE, tmp_BB);

  // N_shear is symmetric in (ni, nj), so no bin ordering is needed
  const int nz = N_shear(ni, nj);
  const double res = (1 == EE) ? tmp_EE[nz][0] : tmp_BB[nz][0];
  free(tmp_EE);
  free(tmp_BB);
  return res;
}

// ---------------------------------------------------------------------------
// Core workhorse for all shear-shear C_l computations (both the interp table
// in C_ss_tomo_limber and the low-ell batch in
// C_ss_tomo_limber_nointerp_batch).
//
// Precomputes all expensive quantities (radial weights, IA amplitudes, matter
// power spectrum, TATT one-loop kernels) on a fixed grid of quadrature points,
// then evaluates the Limber integral for every (ell, tomo-pair) combination.
//
// The key optimization is the loop nesting: precompute all quadrature
// points, resolve the IA model once, then run a SIMD loop per ell. A
// per-ell scalar quadrature would re-evaluate every kernel and branch on
// the IA model inside the innermost loop; here the IA model branch sits
// outside, and the inner loop is pure arithmetic on contiguous arrays -
// vectorizable with AVX2.
//
// Memory layout:
//   WC[5][shear_nbin][npts]:  radial weight functions and IA amplitudes
//     WC[0] = W_kappa    (lensing convergence kernel)
//     WC[1] = W_source   (source galaxy distribution)
//     WC[2] = IA_A1      (linear tidal alignment amplitude, C1)
//     WC[3] = IA_A2      (quadratic tidal alignment amplitude, C2)
//     WC[4] = IA_BTA     (density weighting of tidal field)
//
//   KIA[matter+1][nell][npts]: power spectrum and IA kernels
//     KIA[0..9] = one-loop kernels, allocated only for TATT
//     KIA[matter] = P_delta(k, a), row 10 for TATT, row 0 otherwise
//
// Cache invalidation:
// none here - every input arrives precomputed; the
// warm-up prelude initializes the lazily-built statics of the kernel and
// power-spectrum functions single-threaded before the parallel regions.
//
// Parameters:
//   cn     - precomputed cosmological quantities at quadrature nodes
//            (scale factor, comoving distance, growth factor, dchi/da, weights)
//   lx     - array of multipole values, length nell
//            (log-spaced for C_ss_tomo_limber, integer-spaced for batch)
//   nell   - number of multipole values
//   NSIZE  - number of tomographic shear power spectra
//            (= shear_nbin*(shear_nbin+1)/2)
//   table  - output array [2][NSIZE][nell]: table[0] = EE, table[1] = BB
//
// Returns:
//   nothing; the result is written into table
// ---------------------------------------------------------------------------
static void C_ss_tomo_limber_work(
    const cosmo_nodes* cn, // quadrature nodes with precomputed cosmo quantities
    const double* lx,       // multipole values (length nell)
    const int nell,         // number of multipole values
    const int NSIZE,        // number of tomo shear power spectra
    double*** table        // output [2][NSIZE][nell]: EE and BB
  )
{
  // -----------------------------------------------------------------------
  // Warm up all functions that lazily initialize internal static tables.
  // Must be called single-threaded before any parallel region touches them.
  // -----------------------------------------------------------------------
  // halo-model IA (include_halo_IA; Fortuna et al. 2021): the IA leg of
  // each source bin becomes f_rc(a) C1 P_delta f_2h + P_1h,dI and the
  // IA-IA term f_rc^2 C1 C1' P_delta f_2h + P_1h,II (the readers of
  // halo_model/halo_ia.c)
  const int halo_ia = include_halo_IA;
  if (1 == halo_ia && nuisance.IA_MODEL == IA_MODEL_TATT) {
    log_fatal("include_halo_IA supports the NLA model only");
    exit(1);
  }
  // the 1-halo IA spectra (KHI) do not pass through the window's step
  if (1 == gg_kwin.active) {
    if (1 == halo_ia) {
      log_fatal("the k window of the scale cuts needs include_halo_IA = 0");
      exit(1);
    }
  }
  {
    const double a    = cn->data[CN_A][0];
    const double fK   = cn->data[CN_FK][0];
    const double hoverh0 = cn->data[CN_HOVERH0][0];
    const double gf   = cn->data[CN_GROWFAC][0];
    const double ell  = lx[0] + 0.5;
    if (1 == halo_ia) {
      // halo_model/halo_ia.c builds its IA tables in its own OpenMP
      // regions: trigger them here, before this function's parallel
      // regions
      (void) ia_f_red_central(a);
      (void) ia_p1h_dI(ell/fK, a);
      (void) ia_p1h_II(ell/fK, a);
    }
    (void) W_kappa(a, fK, 0);
    (void) W_source(a, 0, hoverh0);
    (void) IA_A1_Z1(a, gf, 0);
    if (IA_MODEL_TATT == nuisance.IA_MODEL) {
      (void) IA_A2_Z1(a, gf, 0);
      (void) IA_BTA_Z1(a, gf, 0);
    }
    (void) Pdelta(ell/fK, a);
    (void) Z1(0);
    (void) Z2(0);
    if (nuisance.IA_MODEL == IA_MODEL_TATT) {
      FPT_IA_tables();
    }
  }

  // -----------------------------------------------------------------------
  // Allocate precomputed arrays
  // -----------------------------------------------------------------------
  double*** WC = (double***) malloc3d(5, redshift.shear_nbin, cn->npts);
  // Only TATT uses the ten loop spectra. Their out-of-range entries
  // stay zero. The matter spectrum is written at every node for all models.
  const int tatt = (IA_MODEL_TATT == nuisance.IA_MODEL);
  const int matter = tatt ? 10 : 0;
  double*** KIA = (double***) malloc3d(matter + 1, nell, cn->npts);
  if (tatt) {
    zero3d(KIA, matter, nell, cn->npts);
  }

  // halo IA at the nodes: KHI[0] = P_delta f_2h, KHI[1] = P_1h,dI,
  // KHI[2] = P_1h,II; FRC = f_rc(a)
  double*** KHI = NULL;
  double* FRC = NULL;
  if (1 == halo_ia) {
    KHI = (double***) malloc3d(3, nell, cn->npts);
    FRC = (double*) malloc1d(cn->npts);
  }

  double limTATT[3];
  if (nuisance.IA_MODEL == IA_MODEL_TATT) {
    limTATT[0] = log(FPTIA.krange[RANGE_MIN]);
    limTATT[1] = log(FPTIA.krange[RANGE_MAX]);
    limTATT[2] = (limTATT[1] - limTATT[0])/FPTIA.N;
  }
  // -----------------------------------------------------------------------
  // Precompute: radial weights per (bin, quadrature point) and
  //             P(k,a) + TATT kernels per (ell, quadrature point)
  // -----------------------------------------------------------------------
  // per-thread scratch of the batched P reads (Pdelta_at_a: one call per
  // node, the z half of the table read once per node instead of once per
  // multipole): KPN[2t] = the node's Limber wavenumbers, KPN[2t+1] = P
  double* logell = limber_log_ell(lx, nell);
  double** KPN = (double**) malloc2d(2*omp_get_max_threads(), nell);
  #pragma omp parallel for schedule(static)
  for (int p = 0; p < cn->npts; p++) {
    const double a    = cn->data[CN_A][p];
    const double fK   = cn->data[CN_FK][p];
    const double hoverh0 = cn->data[CN_HOVERH0][p];
    const double gf   = cn->data[CN_GROWFAC][p];
    const double g4   = gf*gf*gf*gf;
    for (int b = 0; b < redshift.shear_nbin; b++) {
      WC[0][b][p] = W_kappa(a, fK, b);
      WC[1][b][p] = W_source(a, b, hoverh0);
      WC[2][b][p] = IA_A1_Z1(a, gf, b);
      WC[3][b][p] = IA_MODEL_TATT == nuisance.IA_MODEL ?
          IA_A2_Z1(a, gf, b) : 0.0;
      WC[4][b][p] = IA_MODEL_TATT == nuisance.IA_MODEL ?
          IA_BTA_Z1(a, gf, b) : 0.0;
    }

    // P_delta at the node's Limber wavenumbers, one batched read
    double* restrict kn = KPN[2*omp_get_thread_num()];
    double* restrict pn = KPN[2*omp_get_thread_num() + 1];
    for (int i = 0; i<nell; i++) {
      kn[i] = (lx[i] + 0.5) / fK;
    }
    limber_power_row(a, kn, nell, pn,
                     logell, fK, 0);
    for (int i = 0; i<nell; i++) {
      const double ell = lx[i] + 0.5;
      const double k = ell / fK;
      const double lnk = log(k);
      KIA[matter][i][p] = pn[i];
      if (nuisance.IA_MODEL == IA_MODEL_TATT) {
        // Top-of-table clamp (the idiom of every FPTIA/FPTbias LERP
        // read in this file): the table spacing is limTATT[2] =
        // range/FPTIA.N, so the gated k range's top lies up to one
        // spacing beyond the last node and cell_idx can reach FPTIA.N.
        //
        // When cell_idx + 1 would step past the table, the read clamps
        // to idx = N - 2 with dr = 0: it returns the penultimate sample
        // tab[N - 2] (not the last node tab[N - 1]) instead of indexing
        // out of bounds.
        if (lnk >= limTATT[0] && lnk <= limTATT[1]) {
          const double r = (lnk - limTATT[0]) / limTATT[2];
          const int cell_idx = (int) floor(r);
          const double dr = (cell_idx+1 >= FPTIA.N) ? 0.0 : r - cell_idx;
          const int idx = (cell_idx+1 >= FPTIA.N) ? FPTIA.N - 2 : cell_idx;
          for (int m = 0; m < 10; m++) {
            KIA[m][i][p] = g4*LERP(FPTIA.tab[SS_IA_SRC[m]], idx, dr);
          }
        }
      }
    }
  }
  // -----------------------------------------------------------------------
  // The k window of the scale cuts (gg_kwin, structs.h): one step per
  // (ell, node) on every 3D spectrum of the integrand - P_delta (KIA[matter])
  // and, under TATT, the one-loop IA kernels (KIA[0..9]).
  //
  // The GG, GI and II terms all multiply these slots, so one step splits
  // them coherently. The threshold is always the node's own k_max/D(a):
  // shear has no non-Limber engine, so no core ever asks for the per-bin
  // threshold (gg_kwin.per_bin) here.
  //
  // The step has its own loop, so the precompute above is the same with
  // and without a window.
  // -----------------------------------------------------------------------
  if (1 == gg_kwin.active) {
    #pragma omp parallel for collapse(2) schedule(static)
    for (int i = 0; i < nell; i++) {
      for (int p = 0; p < cn->npts; p++) {
        const double k = (lx[i] + 0.5) / cn->data[CN_FK][p];
        const double K = gg_kwin.kmax/cn->data[CN_GROWFAC][p];
        const double pass = gg_kwin_pass(k, K);
        for (int m = 0; m <= matter; m++) {
          KIA[m][i][p] *= pass;
        }
      }
    }
  }
  // -----------------------------------------------------------------------
  // Precompute (halo-model IA only): its own loop nests, after P_delta is
  // in place, so the flag is tested once and the table reads thread over
  // every (node, ell) pair
  // -----------------------------------------------------------------------
  if (1 == halo_ia) {
    #pragma omp parallel for schedule(static)
    for (int p = 0; p < cn->npts; p++) {
      FRC[p] = ia_f_red_central(cn->data[CN_A][p]);
    }

    #pragma omp parallel for collapse(2) schedule(static)
    for (int p = 0; p < cn->npts; p++) {
      for (int i = 0; i < nell; i++) {
        const double a = cn->data[CN_A][p];
        const double k = (lx[i] + 0.5)/cn->data[CN_FK][p];

        KHI[0][i][p] = KIA[matter][i][p]*ia_window_2h(k); // P_delta f_2h
        KHI[1][i][p] = ia_p1h_dI(k, a);               // satellites' dI
        KHI[2][i][p] = ia_p1h_II(k, a);               // satellites' II
      }
    }
  }

  // -----------------------------------------------------------------------
  // Main integration loop.
  //
  // Select the IA model once per spectrum. NLA only needs the matter
  // power and the two linear amplitudes, and has no B modes.
  // The row pointers are hoisted before the p-loop, so the p index walks
  // each row contiguously (vector loads instead of gathers).
  //
  // restrict adds a separate promise: no store through one pointer
  // changes data read through another, so the compiler skips
  // conservative reload checks. On auto spectra (Z1NZ == Z2NZ) some rows
  // alias; that stays within the C99 restrict rules because the aliased
  // rows are const and only read.
  //
  // Ell prefactor (1812.05995 eqs 74-79): two spin-2 shear fields, each
  // carrying the curved-sky factor sqrt((l-1)*l*(l+1)*(l+2))/(l+0.5)^2,
  // so
  //   ell_pf = [sqrt((l-1)*l*(l+1)*(l+2))/(l+0.5)^2]^2
  //          = l*(l-1)*(l+1)*(l+2)/(l+0.5)^4
  // xi_pm_tomo's bin-averaged kernel applies a further (l-1)(l+2)/[l(l+1)]
  // relative to the d^l_{2,+/-2} sum (see the note there).
  // -----------------------------------------------------------------------
  #pragma omp parallel for collapse(2) schedule(static)
  for (int i = 0; i < nell; i++) {
    for (int k = 0; k < NSIZE; k++) {
      const int Z1NZ = Z1(k);
      const int Z2NZ = Z2(k);

      // node columns, P_delta at this ell, and the weights and IA
      // amplitudes of the two source bins
      const double* restrict fK     = cn->data[CN_FK];
      const double* restrict dchida = cn->data[CN_DCHIDA];
      const double* restrict wt     = cn->data[CN_WT];
      const double* restrict PK     = KIA[matter][i];
      const double* restrict WK1    = WC[0][Z1NZ];
      const double* restrict WK2    = WC[0][Z2NZ];
      const double* restrict WS1    = WC[1][Z1NZ];
      const double* restrict WS2    = WC[1][Z2NZ];
      const double* restrict C11    = WC[2][Z1NZ];
      const double* restrict C12    = WC[2][Z2NZ];
      // the spin-2 prefactor of both legs (see above)
      const double l = lx[i];
      const double ell = l + 0.5;
      const double ell4 = ell*ell*ell*ell;
      const double ell_pf = l*(l-1.)*(l+1.)*(l+2.)/ell4;
      double sEE = 0.0, sBB = 0.0;
      if (1 == halo_ia) {
        // PHYSICAL DERIVATION & LOGIC FLOW (Fortuna et al. 2021)
        // 1. IA leg of bin j: f_rc C1_j P f_2h + P_1h,dI  (red centrals'
        //    NLA, windowed, plus the satellites' 1-halo term)
        // 2. EE = WK1 WK2 P - WS1 WK2 leg_1 - WS2 WK1 leg_2
        //         + WS1 WS2 (f_rc^2 C1_1 C1_2 P f_2h + P_1h,II)
        // 3. BB = 0 (neither term sources B modes)
        const double* restrict PKT  = KHI[0][i];
        const double* restrict P1DI = KHI[1][i];
        const double* restrict P1II = KHI[2][i];
        const double* restrict frc  = FRC;

        #pragma omp simd reduction(+:sEE)
        for (int p = 0; p < cn->npts; p++) {
          const double amp  = (dchida[p]/(fK[p]*fK[p]))*ell_pf;
          const double leg1 = frc[p]*C11[p]*PKT[p] + P1DI[p];
          const double leg2 = frc[p]*C12[p]*PKT[p] + P1DI[p];
          const double ii   = frc[p]*frc[p]*C11[p]*C12[p]*PKT[p] + P1II[p];
          const double ee   = WK1[p]*WK2[p]*PK[p]
                              - WS1[p]*WK2[p]*leg1
                              - WS2[p]*WK1[p]*leg2
                              + WS1[p]*WS2[p]*ii;
          sEE += ee*amp*wt[p];
        }
        table[0][k][i] = sEE;
        table[1][k][i] = 0.0;
        continue;
      }

      if (!tatt) {
        // With only linear alignment, EE contains lensing, two GI terms
        // and the II term. Keep the same multiplication order as TATT.
        for (int p = 0; p < cn->npts; p++) {
          const double amp = (dchida[p]/(fK[p]*fK[p]))*ell_pf;
          const double ee = WK1[p]*WK2[p]*PK[p]
                          - WS1[p]*WK2[p]*(C11[p]*PK[p])
                          - WS2[p]*WK1[p]*(C12[p]*PK[p])
                          + WS1[p]*WS2[p]*(C11[p]*C12[p]*PK[p]);
          sEE += ee*amp*wt[p];
        }
        table[0][k][i] = sEE;
        table[1][k][i] = 0.0;
        continue;
      }

      const double* restrict C21    = WC[3][Z1NZ];
      const double* restrict C22    = WC[3][Z2NZ];
      const double* restrict bta1   = WC[4][Z1NZ];
      const double* restrict bta2   = WC[4][Z2NZ];

      // the TATT one-loop kernels at this ell
      const double* restrict tt     = KIA[0][i];
      const double* restrict ta_dE1 = KIA[1][i];
      const double* restrict ta_dE2 = KIA[2][i];
      const double* restrict ta     = KIA[3][i];
      const double* restrict mixA   = KIA[4][i];
      const double* restrict mixB   = KIA[5][i];
      const double* restrict mixEE  = KIA[6][i];
      const double* restrict ttbb   = KIA[7][i];
      const double* restrict tabb   = KIA[8][i];
      const double* restrict mixbb  = KIA[9][i];

      #pragma omp simd reduction(+:sEE, sBB)
      for (int p = 0; p < cn->npts; p++) {
        const double amp = (dchida[p]/(fK[p]*fK[p]))*ell_pf;
        sEE += int_for_C_ss_tomo_limber_tatt_EE_core(
                 PK[p],WK1[p],WK2[p],WS1[p],WS2[p],
                 C11[p],C12[p],C21[p],C22[p],bta1[p],bta2[p],
                 tt[p],ta_dE1[p],ta_dE2[p],ta[p],
                 mixA[p],mixB[p],mixEE[p]) * amp * wt[p];
        sBB += int_for_C_ss_tomo_limber_tatt_BB_core(
                 PK[p],WK1[p],WK2[p],WS1[p],WS2[p],
                 C11[p],C12[p],C21[p],C22[p],bta1[p],bta2[p],
                 ttbb[p],tabb[p],mixbb[p]) * amp * wt[p];
      }
      table[0][k][i] = sEE;
      table[1][k][i] = sBB;
    }
  }

  // release the work arrays
  free(WC);
  free(KIA);
  free(logell);
  free(KPN);
  if (NULL != KHI) {
    free(KHI);
    free(FRC);
  }
}

// ---------------------------------------------------------------------------
// Batch computation of shear-shear C_l at arbitrary multipole values.
//
// Unlike C_ss_tomo_limber_nointerp_batch (which takes a contiguous integer
// range lmin..lmax-1 and writes into Cl[k][l] indexed by multipole), this
// version takes an arbitrary array of ell values and writes results into
// output arrays indexed 0..nell-1: entry i belongs to ells[i], with no
// multipole-to-index correspondence, so the ell values need not be
// integers, contiguous, or start anywhere in particular.
//
// Designed for the Fourier-space likelihoods, which evaluate C_l at a
// sparse set of ell values (like.ell[]).
//
// Cache invalidation:
// the static Gauss-Legendre table w, whose size is selected by
// abs(Ntable.high_def_integration) and Ntable.integration_accuracy_ss,
// rebuilds when Ntable.random changes (init_accuracy_boost sets both and
// draws a new Ntable.random); the cosmo_nodes are rebuilt on every call
// (they depend on the current cosmology).
//
// Parameters:
//   ells    - array of multipole values, length nell (need not be integers)
//   nell    - number of multipole values
//   NSIZE   - number of tomographic shear power spectra (= shear_Npowerspectra)
//   out_EE  - output array [NSIZE][nell], indexed as out_EE[nz][i]
//   out_BB  - output array [NSIZE][nell], indexed as out_BB[nz][i]
//
// Returns:
//   nothing; the results are written into out_EE and out_BB
// ---------------------------------------------------------------------------
void C_ss_tomo_limber_nointerp_ells(
    const double* ells,   // array of multipole values (length nell)
    const int nell,       // number of multipole values
    const int NSIZE,      // number of tomo shear power spectra
    double** out_EE,      // output EE [NSIZE][nell]
    double** out_BB      // output BB [NSIZE][nell]
  )
{
  static gsl_integration_glfixed_table* w = NULL;
  static uint64_t cache[MAX_SIZE_ARRAYS];
  if (NULL == w || fdiff2(cache[0], Ntable.random))
  {
    // Ntable.high_def_integration is the quadrature-accuracy knob the
    // interface writes from the yaml integration_accuracy key
    // (init_accuracy_boost). Its magnitude picks the fixed
    // Gauss-Legendre order in the ladder below; only abs() is ever
    // read - here and in every other ladder of this form.
    //
    // The probe multiplier then refines that order for this probe alone:
    // malloc_gslint_glfixed_scaled allocates ceil(gl_order*factor) nodes,
    // with factor = Ntable.integration_accuracy_ss (1 keeps gl_order). Its
    // third argument is the number of panels that share the rule in one
    // integral, here 1: shear integrates each source range with a single
    // rule. Every other ladder of this form calls it the same way, with
    // its own probe's factor and panel count.
    const int hdi_level = abs(Ntable.high_def_integration);
    const int gl_order = ss_gl_order(hdi_level);
    if (NULL != w) {
      gsl_integration_glfixed_table_free(w);
    }
    w = malloc_gslint_glfixed_scaled(gl_order, Ntable.integration_accuracy_ss,
        1, "integration_accuracy_ss");
    cache[0] = Ntable.random;
  }

  const double amax = 1./(1.+fmax(redshift.shear_zdist_zall[RANGE_MIN],1e-6));

  cosmo_nodes cn = shear_nodes(amax, w);

  if (nell <= 0) {
    log_fatal("nell = %d <= 0", nell);
    exit(1);
  }

  double*** tmp = (double***) malloc3d(2, NSIZE, nell);
  zero3d(tmp, 2, NSIZE, nell);

  C_ss_tomo_limber_work(&cn, ells, nell, NSIZE, tmp);

  for (int k = 0; k < NSIZE; k++) {
    for (int i = 0; i < nell; i++) {
      out_EE[k][i] = tmp[0][k][i];
      out_BB[k][i] = tmp[1][k][i];
    }
  }

  free(tmp);
  free_cosmo_nodes(&cn);
}

// ---------------------------------------------------------------------------
// Batch shear-shear Limber C_l at the integer multipoles l = lmin..lmax-1,
// written at their own index: Cl[0][nz][l] (EE) and Cl[1][nz][l] (BB).
// Thin wrapper around C_ss_tomo_limber_nointerp_ells.
//
// Example: xi_pm_tomo calls it with lmin = 1 and lmax = limits.LMIN_tab
// for the multipoles below the interpolation table; Cl[0/1][nz][0] is
// left untouched.
//
// Parameters:
//   lmin  - first multipole (inclusive)
//   lmax  - last multipole (exclusive)
//   NSIZE - number of tomo shear power spectra (= shear_Npowerspectra)
//   Cl    - output [2][NSIZE][>= lmax], indexed Cl[0/1][nz][l] (EE/BB)
//
// Returns:
//   nothing; the result is written into Cl
// ---------------------------------------------------------------------------
void C_ss_tomo_limber_nointerp_batch(
    const int lmin,  // first multipole (inclusive)
    const int lmax,  // last multipole (exclusive)
    const int NSIZE, // number of shear power spectra
    double*** Cl     // output spectra [NSIZE][lmax]
  )
{
  const int nell = lmax - lmin;
  if (nell <= 0) {
    log_fatal("lmax = %d <= lmin = %d", lmax, lmin);
    exit(1);
  }
  double* lx = (double*) malloc1d(nell);
  for (int i = 0; i < nell; i++) {
    lx[i] = (double)(lmin + i);
  }
  double** tmp_EE = (double**) malloc2d(NSIZE, nell);
  double** tmp_BB = (double**) malloc2d(NSIZE, nell);

  C_ss_tomo_limber_nointerp_ells(lx, nell, NSIZE, tmp_EE, tmp_BB);

  for (int k = 0; k < NSIZE; k++) {
    for (int i = 0; i < nell; i++) {
      Cl[0][k][lmin+i] = tmp_EE[k][i];
      Cl[1][k][lmin+i] = tmp_BB[k][i];
    }
  }

  free(tmp_EE);
  free(tmp_BB);
  free(lx);
}

// ---------------------------------------------------------------------------
// Batch computation of the scale-cut derivative dC_ss/dlnk on a
// (ln k, ell) grid. It feeds the k_max scale-cut criterion of
// arXiv:2011.06469, which keeps a multipole when a chosen fraction (0.95
// there) of the integral of |dln C_l/dln k| over ln k comes from k below
// k_max.
//
// In the Limber integral each scale factor maps one-to-one onto
// k = (l + 1/2)/chi(a), so dC_ss/dlnk at a given (k, ell) is the per-chi
// C_ss integrand core/fK^2 evaluated at the single node with
// chi(a) = (l + 1/2)/k, times |dchi/dlnk| = chi: the per-node amplitude
// is 1/fK.
//
// Equivalently, it is the quadrature's per-a amplitude dchida/fK^2 times
// |da/dlnk| = fK/dchida - the dchida cancels. There is no quadrature sum
// here: every (k, ell, tomo pair) output is one core evaluation.
//
// Same design as C_ss_tomo_limber_work: precompute every expensive
// quantity per node, then fill every (tomo pair, node) output with the
// always-TATT cores, which reduce identically to NLA when the KIA
// kernels stay zero.
//
// - The nodes are the nlnk*nell grid points, flattened as
//   p = i_lnk*nell + i (i_lnk the ln k index, i the ell index), so each
//   fixed i_lnk is one contiguous stretch.
// - A node whose scale factor falls outside the source support (a
//   outside (amin, amax)) keeps AMP = 0 and zeroed kernels, so its
//   outputs are exactly 0.
//
// With normalize = 0 the output is dC_ss/dlnk itself - what the
// real-space dlnxi machinery needs, since it Legendre-sums dC over ell
// before normalizing by xi(theta).
//
// With normalize = 1 the function also computes C_ss(ell, pair) - the
// same quadrature machinery as C_ss_tomo_limber_work - and writes
// dlnC_ss/dlnk = dC/C. One thread team computes the C_ss rows and then
// fills the dC rows, dividing each one right after filling it, while it
// is still cache-hot: no separate C_ss batch call, no intermediate dC
// table, no second pass over the output.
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
//   NSIZE     - number of tomo shear power spectra (= shear_Npowerspectra)
//   normalize - 1: write dlnC = dC/C_ss; 0: write dC
//   table     - output [2][NSIZE][nlnk][nell]: EE and BB
//
// Returns:
//   nothing; the result is written into table
// ---------------------------------------------------------------------------
void dC_ss_dlnk_tomo_limber_work(
    const double* lnkx,  // ln k grid values (length nlnk), k in (Mpc/h)^-1
    const int nlnk,      // number of ln k grid values
    const double* lx,    // multipole values (length nell)
    const int nell,      // number of multipole values
    const int NSIZE,     // number of tomo shear power spectra
    const int normalize, // 1: write dlnC = dC/C_ss; 0: write dC
    double**** table     // output [2][NSIZE][nlnk][nell]: EE and BB
  )
{
  if (NULL == lnkx || NULL == lx || NULL == table ||
      nlnk <= 0 || nell <= 0 || nlnk > INT_MAX/nell ||
      NSIZE <= 0 || NSIZE != tomo.shear_Npowerspectra ||
      redshift.shear_nbin <= 0 || redshift.shear_nbin > MAX_SIZE_ARRAYS) {
    log_fatal("Invalid shear response grid or source bin count");
    exit(1);
  }
  halo_IA_unsupported("dC_ss_dlnk_tomo_limber_work");
  const double amin = 1./(zmax_source_photoz() + 1.); // shifted support
  const double amax =
      1./(1. + fmax(redshift.shear_zdist_zall[RANGE_MIN], 1e-6));

  // -----------------------------------------------------------------------
  // Warm up all functions that lazily initialize internal static tables.
  // Must be called single-threaded before any parallel region touches them.
  // -----------------------------------------------------------------------
  {
    const double a = 0.5*(amin + amax); // inside the source support
    struct chis chidchi = chi_all(a);
    const double fK   = chidchi.chi;
    const double hoverh0 = hoverh0v2(a, chidchi.dchida);
    const double gf   = growfac(a);
    const double ell  = lx[0] + 0.5;
    (void) a_chi(fK);
    (void) f_K(fK);
    (void) W_kappa(a, fK, 0);
    (void) W_source(a, 0, hoverh0);
    (void) IA_A1_Z1(a, gf, 0);
    if (IA_MODEL_TATT == nuisance.IA_MODEL) {
      (void) IA_A2_Z1(a, gf, 0);
      (void) IA_BTA_Z1(a, gf, 0);
    }
    (void) Pdelta(ell/fK, a);
    (void) Z1(0);
    (void) Z2(0);
    if (nuisance.IA_MODEL == IA_MODEL_TATT) {
      FPT_IA_tables();
    }
  }


  // -----------------------------------------------------------------------
  // Allocate precomputed arrays (one entry per node p = i_lnk*nell + i)
  // -----------------------------------------------------------------------
  const int npts = nlnk*nell;

  double* AMP = (double*) malloc1d(npts);
  double*** WC = (double***) malloc3d(5, redshift.shear_nbin, npts);
  zero3d(WC, 5, redshift.shear_nbin, npts);
  double** KIA = (double**) malloc2d(11, npts);
  zero2d(KIA, 11, npts);

  double limTATT[3];
  if (nuisance.IA_MODEL == IA_MODEL_TATT) {
    limTATT[0] = log(FPTIA.krange[RANGE_MIN]);
    limTATT[1] = log(FPTIA.krange[RANGE_MAX]);
    limTATT[2] = (limTATT[1] - limTATT[0])/FPTIA.N;
  }

  // -----------------------------------------------------------------------
  // Quadrature-side precompute (only when normalizing): C_ss needs its own
  // Gauss-Legendre node set along the line of sight, because the C_ell sum
  // runs over quadrature nodes, not (k, ell) grid nodes. Same machinery
  // and layouts as C_ss_tomo_limber_work: radial weights and IA amplitudes
  // per (source bin, node) in WCq, P_delta plus TATT kernels per
  // (ell, node) in KIAq (there k = (l + 1/2)/chi varies with ell at fixed
  // node, so KIAq keeps the ell dimension the grid-side KIA does not need)
  // -----------------------------------------------------------------------
  gsl_integration_glfixed_table* w = NULL;
  cosmo_nodes cn;
  double*** WCq = NULL;
  // The shear normalization uses the same matter plane as C_ss.
  // Only TATT needs ten extra spectra. For NLA all ten inputs read
  // one zero row without changing the per-node sum.
  const int tatt = (IA_MODEL_TATT == nuisance.IA_MODEL);
  const int matter = tatt ? 10 : 0;
  double* zero = NULL;
  double*** KIAq = NULL;
  double** CEE = NULL;
  double** CBB = NULL;
  if (1 == normalize) {
    // the rule of C_ss_tomo_limber_work: the shear ladder times
    // integration_accuracy_ss, one panel
    const int hdi_level = abs(Ntable.high_def_integration);
    const int gl_order = ss_gl_order(hdi_level);
    w = malloc_gslint_glfixed_scaled(gl_order, Ntable.integration_accuracy_ss,
        1, "integration_accuracy_ss");
    // Only the normalizing C_ss uses the aligned quadrature. Keep the
    // full source range for the individual (k, ell) samples below.
    cn = shear_nodes(amax, w);

    // the quadrature-side work arrays and the C_ss rows
    WCq = (double***) malloc3d(5, redshift.shear_nbin, cn.npts);
    KIAq = (double***) malloc3d(matter + 1, nell, cn.npts);
    if (tatt) {
      zero3d(KIAq, matter, nell, cn.npts);
    }
    else {
      zero = (double*) calloc1d(cn.npts);
    }
    CEE = (double**) malloc2d(NSIZE, nell);
    CBB = (double**) malloc2d(NSIZE, nell);

    // radial weights, IA amplitudes per (bin, node) as in C_ss_tomo_limber_work
    #pragma omp parallel for schedule(static)
    for (int p = 0; p < cn.npts; p++) {
      const double a    = cn.data[CN_A][p];
      const double fK   = cn.data[CN_FK][p];
      const double hoverh0 = cn.data[CN_HOVERH0][p];
      const double gf   = cn.data[CN_GROWFAC][p];
      const double g4   = gf*gf*gf*gf;
      for (int b = 0; b < redshift.shear_nbin; b++) {
        WCq[0][b][p] = W_kappa(a, fK, b);
        WCq[1][b][p] = W_source(a, b, hoverh0);
        WCq[2][b][p] = IA_A1_Z1(a, gf, b);
        WCq[3][b][p] = IA_MODEL_TATT == nuisance.IA_MODEL ?
            IA_A2_Z1(a, gf, b) : 0.0;
        WCq[4][b][p] = IA_MODEL_TATT == nuisance.IA_MODEL ?
            IA_BTA_Z1(a, gf, b) : 0.0;
      }

      // P_delta and the TATT kernels at every ell of this node
      for (int i = 0; i < nell; i++) {
        const double ell = lx[i] + 0.5;
        const double k = ell / fK;
        const double lnk = log(k);
        KIAq[matter][i][p] = Pdelta(k, a);
        if (nuisance.IA_MODEL == IA_MODEL_TATT) {
          if (lnk >= limTATT[0] && lnk <= limTATT[1]) {
            const double r = (lnk - limTATT[0]) / limTATT[2];
            const int cell_idx = (int) floor(r);
            const double dr = (cell_idx+1 >= FPTIA.N) ? 0.0 : r - cell_idx;
            const int idx = (cell_idx+1 >= FPTIA.N) ? FPTIA.N - 2 : cell_idx;
            for (int m = 0; m < 10; m++) {
              KIAq[m][i][p] = g4*LERP(FPTIA.tab[SS_IA_SRC[m]], idx, dr);
            }
          }
        }
      }
    }
  }

  // -----------------------------------------------------------------------
  // Precompute per node: the dlnk amplitude, radial weights and IA
  // amplitudes per source bin (WC, same layout as C_ss_tomo_limber_work),
  // and P_delta plus the TATT one-loop kernels (KIA; each node has a
  // single k, so KIA needs no separate ell dimension here)
  // -----------------------------------------------------------------------
  #pragma omp parallel for collapse(2) schedule(static)
  for (int i_lnk = 0; i_lnk < nlnk; i_lnk++) {
    for (int i = 0; i < nell; i++) {
      const int p = i_lnk*nell + i;
      const double l = lx[i];
      const double ell = l + 0.5;
      // the (k, ell) pair selects one Limber node: chi(a) = ell/k, with k
      // converted from h/Mpc to the code's units of H0/c (times
      // cosmology.coverH0 = c/H0 in Mpc/h)
      const double a = a_chi(ell/(exp(lnkx[i_lnk])*cosmology.coverH0));
      if (!(a > amin && a < amax)) {
        AMP[p] = 0.0;
        continue;
      }
      struct chis chidchi = chi_all(a);
      const double growfac_a = growfac(a);
      const double hoverh0 = hoverh0v2(a, chidchi.dchida);
      const double fK = chidchi.chi;
      const double k = ell/fK;
      const double g4 = growfac_a*growfac_a*growfac_a*growfac_a;
      const double ell4 = ell*ell*ell*ell;
      // two spin-2 shear prefactors, as in C_ss_tomo_limber_work
      const double ell_prefactor = l*(l - 1.)*(l + 1.)*(l + 2.)/ell4;
      AMP[p] = ell_prefactor/fK;
      for (int b = 0; b < redshift.shear_nbin; b++) {
        WC[0][b][p] = W_kappa(a, fK, b);
        WC[1][b][p] = W_source(a, b, hoverh0);
        WC[2][b][p] = IA_A1_Z1(a, growfac_a, b);
        WC[3][b][p] = IA_MODEL_TATT == nuisance.IA_MODEL ?
            IA_A2_Z1(a, growfac_a, b) : 0.0;
        WC[4][b][p] = IA_MODEL_TATT == nuisance.IA_MODEL ?
            IA_BTA_Z1(a, growfac_a, b) : 0.0;
      }
      KIA[10][p] = Pdelta(k, a);
      if (nuisance.IA_MODEL == IA_MODEL_TATT) {
        const double lnk = log(k);
        if (lnk >= limTATT[0] && lnk <= limTATT[1]) {
          const double r = (lnk - limTATT[0]) / limTATT[2];
          const int cell_idx = (int) floor(r);
          const double dr = (cell_idx+1 >= FPTIA.N) ? 0.0 : r - cell_idx;
          const int idx = (cell_idx+1 >= FPTIA.N) ? FPTIA.N - 2 : cell_idx;
          for (int m = 0; m < 10; m++) {
            KIA[m][p] = g4*LERP(FPTIA.tab[SS_IA_SRC[m]], idx, dr);
          }
        }
      }
    }
  }

  // -----------------------------------------------------------------------
  // Main fill loop.
  //
  // Where the derivative differs from C_ss: in C_ss_tomo_limber_work each
  // output is a quadrature sum over the line of sight,
  //
  //   C_ss(l) = sum_p core(p) * (dchida[p]/fK[p]^2) * ell_prefactor * wt[p],
  //
  // because every scale factor contributes to one C_ell. Here each output
  // is one core evaluation with no reduction,
  //
  //   dC_ss/dlnk(k, l) = core(p(k, l)) * (1/fK) * ell_prefactor,
  //
  // because at fixed ell the Limber relation k = (l + 1/2)/chi picks a
  // single node p(k, l), and changing variables from a to ln k multiplies
  // the per-a integrand core * (dchida/fK^2) by |da/dlnk| = fK/dchida:
  // the dchida cancels and one power of 1/fK survives (2011.06469 eq 17).
  //
  // AMP carries that per-node amplitude, with AMP = 0 marking nodes
  // outside the source support. The core functions and their inputs
  // (WC, KIA) are exactly the ones the C_ell sum uses: only the amplitude
  // and the absence of the sum differ.
  //
  // When normalizing, one thread team does everything. Its first loop
  // computes the C_ss rows (the quadrature sum below, one row per tomo
  // pair - C_ss does not depend on k, so each row serves every i_lnk).
  // After the loop's implicit barrier the same team fills the dC rows and
  // divides each one to dlnC = dC/C while it is still cache-hot.
  //
  // The loop body follows the main loop of C_ss_tomo_limber_work: the
  // always-TATT cores (the one-loop kernels KIA[0..9] and KIAq[0..9] stay
  // zero unless the IA model is TATT), row pointers hoisted so the SIMD
  // body over the nell contiguous nodes of each i_lnk reads contiguous rows,
  // and restrict rows, where the rows that may legally alias are const
  // and only read.
  // -----------------------------------------------------------------------
  #pragma omp parallel
  {
  if (1 == normalize) { // C_ss rows first: the division below reads them
    #pragma omp for collapse(2) schedule(static)
    for (int nz = 0; nz < NSIZE; nz++) {
      for (int i = 0; i < nell; i++) {
        const int Z1NZ = Z1(nz);
        const int Z2NZ = Z2(nz);

        // quadrature-side rows at this ell, hoisted out of the p-loop:
        // node columns, P_delta and the TATT kernels
        const double* restrict fKq    = cn.data[CN_FK];
        const double* restrict dchida = cn.data[CN_DCHIDA];
        const double* restrict wt     = cn.data[CN_WT];
        const double* restrict PK     = KIAq[matter][i];
        const double* restrict tt     = tatt ? KIAq[0][i] : zero;
        const double* restrict ta_dE1 = tatt ? KIAq[1][i] : zero;
        const double* restrict ta_dE2 = tatt ? KIAq[2][i] : zero;
        const double* restrict ta     = tatt ? KIAq[3][i] : zero;
        const double* restrict mixA   = tatt ? KIAq[4][i] : zero;
        const double* restrict mixB   = tatt ? KIAq[5][i] : zero;
        const double* restrict mixEE  = tatt ? KIAq[6][i] : zero;
        const double* restrict ttbb   = tatt ? KIAq[7][i] : zero;
        const double* restrict tabb   = tatt ? KIAq[8][i] : zero;
        const double* restrict mixbb  = tatt ? KIAq[9][i] : zero;

        // weights and IA amplitudes of the two source bins
        const double* restrict WK1    = WCq[0][Z1NZ];
        const double* restrict WK2    = WCq[0][Z2NZ];
        const double* restrict WS1    = WCq[1][Z1NZ];
        const double* restrict WS2    = WCq[1][Z2NZ];
        const double* restrict C11    = WCq[2][Z1NZ];
        const double* restrict C12    = WCq[2][Z2NZ];
        const double* restrict C21    = WCq[3][Z1NZ];
        const double* restrict C22    = WCq[3][Z2NZ];
        const double* restrict bta1   = WCq[4][Z1NZ];
        const double* restrict bta2   = WCq[4][Z2NZ];

        // the Gauss-Legendre sum of C_ss_tomo_limber_work at this ell
        const double l = lx[i];
        const double ell = l + 0.5;
        const double ell4 = ell*ell*ell*ell;
        const double ell_pf = l*(l - 1.)*(l + 1.)*(l + 2.)/ell4;
        double sEE = 0.0;
        double sBB = 0.0;
        #pragma omp simd reduction(+:sEE, sBB)
        for (int p = 0; p < cn.npts; p++) {
          const double ampq = (dchida[p]/(fKq[p]*fKq[p]))*ell_pf;
          sEE += int_for_C_ss_tomo_limber_tatt_EE_core(
                   PK[p],WK1[p],WK2[p],WS1[p],WS2[p],
                   C11[p],C12[p],C21[p],C22[p],bta1[p],bta2[p],
                   tt[p],ta_dE1[p],ta_dE2[p],ta[p],
                   mixA[p],mixB[p],mixEE[p]) * ampq * wt[p];
          sBB += int_for_C_ss_tomo_limber_tatt_BB_core(
                   PK[p],WK1[p],WK2[p],WS1[p],WS2[p],
                   C11[p],C12[p],C21[p],C22[p],bta1[p],bta2[p],
                   ttbb[p],tabb[p],mixbb[p]) * ampq * wt[p];
        }
        CEE[nz][i] = sEE;
        CBB[nz][i] = sBB;
      }
    } // implicit barrier: C_ss rows complete before any division below
  }

  // the dC rows: one core evaluation per (k, ell) node, no reduction
  #pragma omp for collapse(2) schedule(static)
  for (int nz = 0; nz < NSIZE; nz++) {
    for (int i_lnk = 0; i_lnk < nlnk; i_lnk++) {
      const int Z1NZ = Z1(nz);
      const int Z2NZ = Z2(nz);

      // the rows of node block i_lnk (its nell contiguous nodes):
      // amplitude, P_delta and the TATT kernels
      const double* restrict amp    = &AMP[i_lnk*nell];
      const double* restrict PK     = &KIA[10][i_lnk*nell];
      const double* restrict tt     = &KIA[0][i_lnk*nell];
      const double* restrict ta_dE1 = &KIA[1][i_lnk*nell];
      const double* restrict ta_dE2 = &KIA[2][i_lnk*nell];
      const double* restrict ta     = &KIA[3][i_lnk*nell];
      const double* restrict mixA   = &KIA[4][i_lnk*nell];
      const double* restrict mixB   = &KIA[5][i_lnk*nell];
      const double* restrict mixEE  = &KIA[6][i_lnk*nell];
      const double* restrict ttbb   = &KIA[7][i_lnk*nell];
      const double* restrict tabb   = &KIA[8][i_lnk*nell];
      const double* restrict mixbb  = &KIA[9][i_lnk*nell];

      // weights and IA amplitudes of the two source bins
      const double* restrict WK1    = &WC[0][Z1NZ][i_lnk*nell];
      const double* restrict WK2    = &WC[0][Z2NZ][i_lnk*nell];
      const double* restrict WS1    = &WC[1][Z1NZ][i_lnk*nell];
      const double* restrict WS2    = &WC[1][Z2NZ][i_lnk*nell];
      const double* restrict C11    = &WC[2][Z1NZ][i_lnk*nell];
      const double* restrict C12    = &WC[2][Z2NZ][i_lnk*nell];
      const double* restrict C21    = &WC[3][Z1NZ][i_lnk*nell];
      const double* restrict C22    = &WC[3][Z2NZ][i_lnk*nell];
      const double* restrict bta1   = &WC[4][Z1NZ][i_lnk*nell];
      const double* restrict bta2   = &WC[4][Z2NZ][i_lnk*nell];

      // the output rows of this (pair, ln k)
      double* restrict outEE = table[0][nz][i_lnk];
      double* restrict outBB = table[1][nz][i_lnk];
      #pragma omp simd
      for (int i = 0; i < nell; i++) {
        outEE[i] = int_for_C_ss_tomo_limber_tatt_EE_core(
                     PK[i],WK1[i],WK2[i],WS1[i],WS2[i],
                     C11[i],C12[i],C21[i],C22[i],bta1[i],bta2[i],
                     tt[i],ta_dE1[i],ta_dE2[i],ta[i],
                     mixA[i],mixB[i],mixEE[i]) * amp[i];
        outBB[i] = int_for_C_ss_tomo_limber_tatt_BB_core(
                     PK[i],WK1[i],WK2[i],WS1[i],WS2[i],
                     C11[i],C12[i],C21[i],C22[i],bta1[i],bta2[i],
                     ttbb[i],tabb[i],mixbb[i]) * amp[i];
      }
      if (1 == normalize) { // dlnC = dC/C, dividing while the row is
        // cache-hot; a near-zero dC passes through and a near-zero C gives
        // 0, so the ratio never blows up where the spectra vanish
        const double* restrict cee = CEE[nz];
        const double* restrict cbb = CBB[nz];
        #pragma omp simd
        for (int i = 0; i < nell; i++) {
          const double dCEE = outEE[i];
          const double CEEv = (fabs(dCEE) > 1e-30) ? cee[i] : 1.0;
          outEE[i] = (fabs(CEEv) > 1e-30) ? dCEE/CEEv : 0.0;
          const double dCBB = outBB[i];
          const double CBBv = (fabs(dCBB) > 1e-30) ? cbb[i] : 1.0;
          outBB[i] = (fabs(CBBv) > 1e-30) ? dCBB/CBBv : 0.0;
        }
      }
    }
  }
  } // end of the parallel region

  // release the work arrays
  free(AMP);
  free(WC);
  free(KIA);
  if (1 == normalize) {
    free(CEE);
    free(CBB);
    free(WCq);
    free(KIAq);
    free(zero);
    free_cosmo_nodes(&cn);
    gsl_integration_glfixed_table_free(w);
  }
}

// ---------------------------------------------------------------------------
// Shared state between C_ss_tomo_limber (which builds the interpolation table)
// and C_ss_tomo_limber_fill (which reads it to fill Cl arrays at ~100k ell
// values for real-space correlation functions). The gs_ and gg_ structs
// below do the same for C_gs and C_gg; this comment explains all three.
//
// Why a batch reader: the real-space projections (xi_pm_tomo,
// w_gammat_tomo, w_gg_tomo) need C_l at every integer multipole up to
// Ntable.LMAX ~ 1e5, for every tomographic pair, inside their
// Legendre/Hankel sums - millions of table reads per likelihood
// evaluation.
//
// Only the vectorized batch reader (the _fill, which runs the interpol1d
// linear read four multipoles at a time through AVX2 gathers) sustains
// that rate; calling the builder one multipole at a time would dominate
// the whole evaluation.
//
// Why a struct: the builder and the reader never call each other. The
// real-space projection calls the builder once to refresh the table and
// then the reader; the C_ell paths call only the builder. So no argument
// list connects them: the builder publishes the table pointer and the
// grid geometry (the ln(ell) limits, spacing and node count) here, and
// the reader picks them up.
//
//   tab     - pointer to the cached table[2][shear_Npowerspectra][nell]
//             tab[0] = EE, tab[1] = BB (owned by C_ss_tomo_limber's static)
//   grid.log_min  - log(l_min) of the interpolation grid
//   grid.log_max  - log(l_max) of the interpolation grid
//   grid.spacing  - uniform spacing in log(l), equal to
//                   (grid.log_max - grid.log_min) / (nell - 1)
//   nell    - number of grid points in the interpolation table
// ---------------------------------------------------------------------------
static struct {
  double*** tab;   // table[2][shear_Npowerspectra][nell]: EE, BB
  cosmo2d_log_grid grid;   // log(l_min), log(l_max), spacing in log(l)
  int nell;        // grid points of the table
} ss_ = {0};

// ---------------------------------------------------------------------------
// Shear-shear angular power spectrum C_l^EE or C_l^BB with interpolation.
//
// On first call (or when cosmology/nuisance parameters change), builds a
// log-spaced interpolation table covering
// l = max(LMIN_tab - 1, 1)..LMAX + 1 using C_ss_tomo_limber_work, then
// caches it for subsequent lookups.
// Returns the interpolated value at the requested l via interpol1d.
//
// The grid starts one multipole lower than the gs and gg grids, which
// start at LMIN_tab. Every reader asks for l >= LMIN_tab, so both
// starts cover the reads; the start sets where the log-spaced nodes
// fall, so changing it changes the interpolated C_ss.
//
// When Ntable.N_ell[NODES_COARSE] is active, the exact quadrature instead
// runs on the internal coarse grid and the house cubic spline
// upsamples onto the unchanged N_ell nodes (the strategy block inside
// explains why this wins).
//
// The table travels to C_ss_tomo_limber_fill through the ss_ struct
// above, whose comment says why.
//
// Cache invalidation:
//   - allocations, grid and Gauss-Legendre rule: the table is NULL,
//     Ntable.random or the pair count tomo.shear_Npowerspectra changes;
//   - values: cosmology.random, nuisance.random_photoz_shear,
//     nuisance.random_ia, redshift.random_shear, Ntable.random,
//     include_halo_IA, nuisance.random_ia_halo and
//     tomo.shear_Npowerspectra.
//
// Parameters:
//   l  - multipole moment (continuous, interpolated from the cached table)
//   ni - first source redshift bin index
//   nj - second source redshift bin index
//   EE - 1 for E-mode, 0 for B-mode
//
// Returns:
//   C_l^EE (EE=1) or C_l^BB (EE=0) for the (ni, nj) bin pair
// ---------------------------------------------------------------------------
double C_ss_tomo_limber(
    const double l,  // multipole moment (continuous)
    const int ni,    // first source redshift bin
    const int nj,    // second source redshift bin
    const int EE     // 1 = E-mode, 0 = B-mode
  )
{
  const long long shear_pairs =
    (long long)redshift.shear_nbin *
    ((long long)redshift.shear_nbin + 1) / 2;
  if (redshift.shear_nbin <= 0 || shear_pairs > INT_MAX ||
      tomo.shear_Npowerspectra != shear_pairs) {
    log_fatal("C_ss_tomo_limber: shear pair count must match source bins");
    exit(1);
  }
  static uint64_t cache[MAX_SIZE_ARRAYS];
  static int cached_hm[4] = {-1, -1, -1, -1};
  static double*** table = NULL;
  static cosmo2d_log_grid grid;
  static int nell;
  static gsl_integration_glfixed_table* w = NULL;
  static double* lx = NULL;
  static int ncoarse = 0;  // active internal coarse grid size (0 = off)
  static double dlnc = 0.; // coarse grid spacing in ln(ell)
  static double* lxc = NULL;    // coarse ell nodes
  static int* coarse_idx = NULL;      // fine node -> coarse interval (uniform
  static double* coarse_offset = NULL;   //   grids: precomputed, no search)
  static double*** coarse_tab = NULL; // coarse C_ell values
  static double*** coarse_curv = NULL; // natural-cubic-spline c coefficients
  // the k window serves the Fourier scale cuts only; this cached table
  // feeds every real-space xi_pm and must never store windowed spectra
  if (1 == gg_kwin.active) {
    log_fatal("%s: the k window is on (Fourier scale cuts only)", __func__);
    exit(1);
  }

  // one row per shear pair: cache[7] holds the pair count of the tables
  if (NULL == table ||
      fdiff2(cache[4], Ntable.random) ||
      cache[7] != (uint64_t) tomo.shear_Npowerspectra)
  {
    nell = Ntable.N_ell[NODES_DENSE];
    grid.log_min = log(fmax(limits.LMIN_tab - 1., 1.0));
    grid.log_max = log(Ntable.LMAX + 1);
    grid.spacing = (grid.log_max - grid.log_min) / ((double) nell - 1.);
    
    if (NULL != table) {
      free(table);
    }
    table = (double***) malloc3d(2, tomo.shear_Npowerspectra, nell);
    zero3d(table, 2, tomo.shear_Npowerspectra, nell);

    ss_.tab = table;
    ss_.grid.log_min = grid.log_min;
    ss_.grid.log_max = grid.log_max;
    ss_.grid.spacing = grid.spacing;
    ss_.nell = nell;

    // the shear rule: ladder order times integration_accuracy_ss, one
    // panel (as in C_ss_tomo_limber_nointerp_ells)
    const int hdi_level = abs(Ntable.high_def_integration);
    const int gl_order = ss_gl_order(hdi_level);
    if (NULL != w) {
      gsl_integration_glfixed_table_free(w);
    }
    w = malloc_gslint_glfixed_scaled(gl_order, Ntable.integration_accuracy_ss,
        1, "integration_accuracy_ss");

    if (NULL != lx) {
      free(lx);
    }
    lx = (double*) malloc1d(nell);
    for (int i = 0; i < nell; i++) {
      lx[i] = exp(grid.log_min + i * grid.spacing);
    }

    // Coarse-grid workspace (the strategy is explained where the grid
    // is used, in the refill block below): every allocation lives
    // here, in the Ntable rebuild block; the per-cosmology refill only
    // fills. The pieces are:
    //
    // - lxc: the ncoarse ell nodes, log-spaced over the same
    //   [grid.log_min, grid.log_max] range as the fine table;
    // - coarse_tab, coarse_curv: the coarse C_ell values and their
    //   cubic-spline coefficients, one row per (EE/BB, bin pair);
    //
    // - coarse_idx, coarse_offset: for each fine node, the coarse
    //   interval it falls in and its ln(ell) offset from that interval's
    //   left node. Both grids are uniform in ln(ell) with shared
    //   endpoints, so this is pure grid geometry, computed once - no
    //   search of any kind at refill.
    if (NULL != lxc) {
      free(lxc);
      lxc = NULL;
    }
    if (NULL != coarse_idx) {
      free(coarse_idx);
      coarse_idx = NULL;
    }
    if (NULL != coarse_offset) {
      free(coarse_offset);
      coarse_offset = NULL;
    }
    if (NULL != coarse_tab) {
      free(coarse_tab);
      coarse_tab = NULL;
    }
    if (NULL != coarse_curv) {
      free(coarse_curv);
      coarse_curv = NULL;
    }

    // size the coarse grid (0 = off), then its nodes and fine-to-coarse map
    const int nc = Ntable.N_ell[NODES_COARSE];
    ncoarse = (nc > 3 && nc < nell) ? nc : 0;
    if (ncoarse > 0) {
      dlnc = (grid.log_max - grid.log_min) / ((double) ncoarse - 1.0);
      lxc = (double*) malloc1d(ncoarse);
      for (int i=0; i<ncoarse; i++) {
        lxc[i] = exp(grid.log_min + i*dlnc);
      }
      coarse_idx = (int*) malloc(sizeof(int) * nell);
      if (NULL == coarse_idx) {
        log_fatal("coarse multipole index allocation failed");
        exit(1);
      }
      coarse_offset = (double*) malloc1d(nell);
      for (int i=0; i<nell; i++) {
        // Where does fine node i sit on the coarse grid? Both grids
        // run over the same [grid.log_min, grid.log_max] in ln(ell), so the map
        // is pure arithmetic:
        //
        //   fine node i -> ln(ell) = grid.log_min + i*grid.spacing
        //               -> r = i*grid.spacing/dlnc   (coarse spacings in)
        //               -> j = (int) r         (interval's left node)
        //               -> coarse_offset = (r - j)*dlnc (offset inside it)
        //
        // The spline evaluates on interval [j, j+1], so the largest
        // legal j is ncoarse-2, the left node of the last interval.
        //
        // Why the clamp: at the shared top endpoint, i*grid.spacing and
        // (ncoarse-1)*dlnc are two floating-point roundings of the
        // same length grid.log_max - grid.log_min. r can therefore land one ulp
        // above ncoarse-1 and truncate to j = ncoarse-1 - one past
        // the last interval. The clamp moves that node back onto the
        // last interval, where it evaluates at (at most one ulp
        // past) the interval's right endpoint.
        const double r = (double) i * grid.spacing / dlnc;
        int j = (int) r;
        if (j > ncoarse - 2) {
          j = ncoarse - 2;
        }
        coarse_idx[i] = j;
        coarse_offset[i] = (r - j) * dlnc; // offset from node j, in ln(ell)
      }
      coarse_tab = (double***) malloc3d(2, tomo.shear_Npowerspectra, ncoarse);
      coarse_curv = (double***) malloc3d(2, tomo.shear_Npowerspectra, ncoarse);
    }
  }

  if (fdiff2(cache[0], cosmology.random) ||
      fdiff2(cache[1], nuisance.random_photoz_shear) ||
      fdiff2(cache[2], nuisance.random_ia) ||
      fdiff2(cache[3], redshift.random_shear) ||
      fdiff2(cache[4], Ntable.random) ||
      fdiff2(cache[5], (uint64_t) include_halo_IA) ||
      fdiff2(cache[6], nuisance.random_ia_halo) ||
      cache[7] != (uint64_t) tomo.shear_Npowerspectra ||
      0 != memcmp(cached_hm, like.halo_model, sizeof cached_hm))
  {
    const double amax = 1./(1.+fmax(redshift.shear_zdist_zall[RANGE_MIN],1e-6));

    cosmo_nodes cn = shear_nodes(amax, w);

    if (ncoarse > 0) {
      // ---------------------------------------------------------------
      // The internal coarse grid: general strategy.
      //
      // The real-space projections (xi_pm_tomo, via the shared ss_
      // struct and C_ss_tomo_limber_fill) read this table at every
      // integer ell up to Ntable.LMAX inside their Legendre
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
      // This is safe because C_ss is smooth in ln(ell); C_gg keeps the
      // exact grid - its BAO wiggles would be undersampled (see its
      // header).
      // ---------------------------------------------------------------
      zero3d(coarse_tab, 2, tomo.shear_Npowerspectra, ncoarse);

      C_ss_tomo_limber_work(&cn, lxc, ncoarse, tomo.shear_Npowerspectra,
                            coarse_tab);

      const double coarse_step = dlnc;
      const double inv_coarse_step = 1.0/dlnc;
      #pragma omp parallel for collapse(2) schedule(static)
      for (int c=0; c<2; c++) {
        for (int nz=0; nz<tomo.shear_Npowerspectra; nz++) {
          spline_coeffs_uniform(coarse_tab[c][nz], ncoarse, coarse_step,
              coarse_curv[c][nz]);
        }
      }
      // Upsampling. On interval [x_j, x_j + h] the house spline
      // (spline_coeffs_uniform) is the cubic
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
      // The polynomial is evaluated in Horner form; coarse_idx and
      // coarse_offset hold each fine node's precomputed interval j and
      // offset dx.
      #pragma omp parallel for collapse(3) schedule(static)
      for (int c=0; c<2; c++) {
        for (int nz=0; nz<tomo.shear_Npowerspectra; nz++) {
          for (int i=0; i<nell; i++) {
            const double* restrict y = coarse_tab[c][nz];
            const double* restrict cc = coarse_curv[c][nz];
            const int j = coarse_idx[i];
            const double b = (y[j+1] - y[j])*inv_coarse_step
                             - coarse_step*(cc[j+1] + 2.0*cc[j])/3.0;
            const double d = (cc[j+1] - cc[j])/(3.0*coarse_step);
            table[c][nz][i] =
                y[j] + coarse_offset[i]*(b
                    + coarse_offset[i]*(cc[j] + coarse_offset[i]*d));
          }
        }
      }
    }
    else {
      C_ss_tomo_limber_work(&cn, lx, nell, tomo.shear_Npowerspectra, table);
    }

    free_cosmo_nodes(&cn);

    cache[0] = cosmology.random;
    cache[1] = nuisance.random_photoz_shear;
    cache[2] = nuisance.random_ia;
    cache[3] = redshift.random_shear;
    cache[4] = Ntable.random;
    cache[5] = (uint64_t) include_halo_IA;
    cache[6] = nuisance.random_ia_halo;
    cache[7] = (uint64_t) tomo.shear_Npowerspectra;
    memcpy(cached_hm, like.halo_model, sizeof cached_hm);
  }

  if (ni < 0 || ni > redshift.shear_nbin - 1 ||
      nj < 0 || nj > redshift.shear_nbin - 1) {
    log_fatal("error in selecting bin number (ni,nj) = [%d,%d]", ni, nj);
    exit(1);
  }
  const double lnl = log(l);
  if (lnl < grid.log_min) {
    log_warn("l = %e < lmin = %e. Extrapolation adopted", l, exp(grid.log_min));
  }
  if (lnl > grid.log_max) {
    log_warn("l = %e > lmax = %e. Extrapolation adopted", l, exp(grid.log_max));
  }
  const int q = N_shear(ni, nj);
  if (q < 0 || q > tomo.shear_Npowerspectra - 1) {
    log_fatal("internal logic error in selecting bin number");
    exit(1);
  }
  return interpol1d((1==EE)?table[0][q]:table[1][q], nell,
                    grid.log_min,grid.log_max,grid.spacing,lnl);
}

// ---------------------------------------------------------------------------
// Fast batch interpolation of the shear-shear C_l table at integer multipoles.
//
// Called by xi_pm_tomo to fill ~100k ell values for the Hankel transform
// C_l -> xi_pm(theta). Reading the ss_ table one ell at a time via interpol1d
// would be too slow; this function processes 4 ells per iteration using AVX2
// gather instructions (i32gather_pd) through limber_fill_interp.
//
// The EE and BB tables are interpolated simultaneously, sharing the index
// arithmetic (log-space position, clamping, fractional offset) across both.
//
// Requires C_ss_tomo_limber to have been called first to populate ss_.tab.
//
// Parameters:
//   nz     - tomographic pair index (0..shear_Npowerspectra-1)
//   lmin   - first ell to fill (inclusive)
//   lmax   - last ell to fill (exclusive)
//   ln_ell - precomputed log(l) array, indexed as ln_ell[l]
//   out_EE - output array for E-mode C_l, indexed as out_EE[l]
//   out_BB - output array for B-mode C_l, indexed as out_BB[l]
//
// Returns:
//   nothing; the interpolated C_l are written into out_EE and out_BB at
//   indices lmin..lmax-1
// ---------------------------------------------------------------------------
void C_ss_tomo_limber_fill(
    const int nz, // tomographic pair index (0..shear_Npowerspectra-1)
    const int lmin,                     // first multipole to fill (inclusive)
    const int lmax,                     // last multipole to fill (exclusive)
    const double* restrict ln_ell, // precomputed log(l) array, indexed by l
    double* restrict out_EE,            // output EE C_l array, indexed by l
    double* restrict out_BB             // output BB C_l array, indexed by l
  )
{
  const double* tab[2] = { ss_.tab[0][nz], ss_.tab[1][nz] };
  double* dst[2] = { out_EE, out_BB };
  limber_fill_interp(2, tab, dst, lmin, lmax, ln_ell,
                     ss_.grid.log_min, 1.0/ss_.grid.spacing, ss_.nell);
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// GS = GALAXY SHEAR (GGL)
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// One-loop galaxy bias correction to the galaxy-matter cross spectrum.
// Pure arithmetic on preloaded scalars for SIMD vectorization.
//
// Computes: 0.5 * g4 * (b2*d1d2 + bs2*d1s2 + b3*d1p3) + bk*k^2*PK
//
// The 1/2: the galaxy density is expanded as
//   delta_g = b1*d + (b2/2)*d^2 + (bs2/2)*s^2 + (b3/2)*psi3 + ...
// so in the galaxy-matter cross each second-order operator carries its
// 1/2 into the correlator (the gg auto squares the expansion instead:
// 1/4 on operator autos, 1/2 on the b2-bs2 cross, 1 on operator-matter
// crosses - see C_gg_tomo_limber_work).
//
// The first three terms are the standard one-loop SPT contributions from
// second-order (b2), tidal (bs2), and third-order (b3) galaxy bias operators
// convolved with the corresponding matter field correlators (d1d2, d1s2, d1p3).
// The last term (bk*k^2*PK) is the higher-derivative counterterm that absorbs
// sensitivity to small-scale modes beyond the perturbative regime.
//
// This function returns the one-loop piece only - it does not include
// the tree-level b1*PK contribution, which is handled separately in the
// calling TATT core functions (they reduce to NLA when the one-loop IA
// kernels vanish) to enforce one-loop consistency (oneloop x linear IA
// only, avoiding two-loop cross terms).
//
// Returns:
//   the one-loop galaxy bias correction at one quadrature node
// ---------------------------------------------------------------------------
// Keep this function inline for vectorization.
static inline double int_for_C_gs_tomo_limber_bias_oneloop_core(
    const double k,    // wavenumber k = (l+0.5) / fK
    const double PK,   // P_delta(k, a): nonlinear matter power spectrum
    const double g4,   // D(a)^4: fourth power of the linear growth factor
    const double b2,   // gb2(z, nl): second-order galaxy bias
    const double bs2,  // gbs2(z, nl): tidal (s^2) galaxy bias
    const double b3,   // gb3(z, nl): third-order galaxy bias
    const double bk,   // gbK(z, nl): higher-derivative bias coefficient
    const double d1d2, // P_{delta,delta2}(k): one-loop matter-b2 correlator
                       // (growth not applied; the g4 factor applies it here)
    const double d1s2, // P_{delta,s2}(k): one-loop matter-tidal correlator
                       // (growth not applied, as d1d2)
    const double d1p3  // P_{delta,psi3}(k): one-loop matter-b3 correlator
                       // (growth not applied, as d1d2)
  )
{
   return 0.5*g4*(b2*d1d2 + bs2*d1s2 + b3*d1p3) + (bk * k * k * PK);
}

// ---------------------------------------------------------------------------
// TATT galaxy-shear (galaxy-galaxy lensing) Limber integrand core.
// Pure arithmetic on preloaded scalars for SIMD vectorization.
//
// Extends the NLA model with tidal torquing (C2), density weighting
// (BTA) and one-loop IA kernels. The intrinsic alignment field is
//   IA = C1*PK + IATATT,
// where IATATT = C1*BTA*(ta_dE1 + ta_dE2) - 5*C2*(mixA + mixB) collects
// the density-weighted tidal alignment and quadratic tidal torquing terms.
//
// The 5 is the Blazek et al. 2019 C2 normalization that IA_A2_Z1 leaves
// out, one factor per power of the quadratic field (see the ss EE core);
// gs correlators are linear in C2, so no 25 appears here.
//
// Three physical contributions to <delta_g, kappa + IA>, for galaxy
// density, RSD and magnification:
//
//   term_gal = WGAL * [b1*(WK*PK - WS*IA) + oneloop*(WK - WS*C1)]
//   term_rsd = WRSD * (WK*PK - WS*IA)
//   term_mag = WMAG * bmag_ell_prefactor * bmag * (WK*PK - WS*IA)
//
// One-loop consistency: the TATT terms (C2, BTA, ta_dE, mix) are already
// one-loop order in the perturbative fields (products of two first-order
// tidal/density fields). Crossing them with the one-loop galaxy bias would
// produce two-loop contributions. Therefore:
//   - Tree-level galaxy (b1*PK) multiplies the full IA (C1*PK + IATATT)
//   - One-loop galaxy (oneloop) multiplies only linear IA (WK - WS*C1)
//   - RSD and magnification are tree-level, so they get the full IA
//
// Reduces to the NLA product
//   (WGAL*b1 + WMAG*bmag_ell_prefactor*bmag + WRSD) * (WK - WS*C1) * PK
// when the TATT kernels (ta_dE1, ta_dE2, mixA, mixB) and oneloop are
// zero: every C2 and BTA term multiplies a kernel, and
// the caller's kernel table keeps its zero4d initialization unless the
// IA model is TATT.
//
// Parameters:
//   PK      - P_delta(k, a): nonlinear matter power spectrum
//   WK      - W_kappa(a, fK, ns): lensing convergence kernel
//   WS      - W_source(a, ns, h/h0): source galaxy distribution
//   WGAL    - W_gal(a, nl, h/h0): lens galaxy distribution
//   WMAG    - W_mag(a, fK, nl): magnification lensing kernel
//   WRSD    - W_RSD(ell, a0, a1, nl): RSD kernel (0 if disabled)
//   C1      - IA_A1(a, D, ns): linear tidal alignment amplitude
//   C2      - IA_A2(a, D, ns): quadratic tidal alignment amplitude
//   BTA     - IA_BTA(a, D, ns): density weighting of tidal field
//   ta_dE1  - g4 * P_ta_dE1(k): tidal-density kernel (FPTIA_TA_DE1)
//   ta_dE2  - g4 * P_ta_dE2(k): tidal-density kernel (FPTIA_TA_DE2)
//   mixA    - g4 * P_mixA(k): A_{0|E2}, tidal-torquing kernel (FPTIA_MIX_A)
//   mixB    - g4 * P_mixB(k): B_{0|E2}, tidal-torquing kernel; an E-mode
//             term, "B" names the correlator (FPTIA_MIX_B)
//   b1      - gb1(z, nl): linear galaxy bias
//   bmag    - gbmag(z, nl): magnification bias coefficient
//   oneloop - one-loop galaxy bias correction (from bias_oneloop_core)
//   bmag_ell_prefactor - l*(l+1)/(l+0.5)^2: magnification ell prefactor
//
// Returns:
//   the integrand value at one quadrature node (no dchida/fK^2 amplitude
//   and no quadrature weight - the caller applies both)
// ---------------------------------------------------------------------------
// Keep this function inline for vectorization.
static inline double int_for_C_gs_tomo_limber_tatt_core(
    const double PK,                 // P_delta(k, a): nonlinear matter power spectrum
    const double WK,                 // W_kappa(a, fK, ns): lensing convergence kernel
    const double WS,                 // W_source(a, ns, h/h0): source galaxy distribution
    const double WGAL,               // W_gal(a, nl, h/h0): lens galaxy distribution
    const double WMAG,               // W_mag(a, fK, nl): magnification lensing kernel
    const double WRSD,               // W_RSD(ell, a0, a1, nl): RSD kernel (0 if disabled)
    const double C1,                 // IA_A1(a, D, ns): linear tidal alignment amplitude
    const double C2,                 // IA_A2(a, D, ns): quadratic tidal alignment amplitude
    const double BTA,                // IA_BTA(a, D, ns): density weighting of tidal field
    const double ta_dE1,             // g4 * P_ta_dE1(k) (FPTIA_TA_DE1)
    const double ta_dE2,             // g4 * P_ta_dE2(k) (FPTIA_TA_DE2)
    const double mixA,               // g4 * P_mixA(k) (FPTIA_MIX_A)
    const double mixB,               // g4 * P_mixB(k) (FPTIA_MIX_B)
    const double b1,                 // gb1(z, nl): linear galaxy bias
    const double bmag,               // gbmag(z, nl): magnification bias coefficient
    const double oneloop,            // one-loop galaxy bias correction (from bias_oneloop_core)
    const double bmag_ell_prefactor  // l*(l+1)/(l+0.5)^2: magnification ell prefactor
  )
{
  // The three terms, each against the source field delta_kappa + delta_IA:
  // - term_gal: galaxy density delta_g_D = b(z) delta_m. The one-loop
  //   bias multiplies only the linear part of IA (otherwise it is
  //   two-loop);
  // - term_rsd: delta_RSD, proportional to the velocity divergence (no
  //   galaxy bias);
  // - term_mag: magnification delta_mu, which traces matter (the
  //   magnification bias bmag times the convergence, no galaxy bias b1).
  const double IATATT = C1*BTA*(ta_dE1 + ta_dE2) - 5.0*C2*(mixA + mixB);
  const double IA = C1*PK + IATATT;
  const double term_gal = WGAL*b1*(WK*PK - WS*IA) + WGAL*oneloop*(WK - WS*C1);
  const double term_rsd = WRSD*(WK*PK - WS*IA);
  const double term_mag = (WMAG*bmag_ell_prefactor*bmag)*(WK*PK - WS*IA);
  return term_gal + term_rsd + term_mag;
}

// ---------------------------------------------------------------------------
// Single-ell galaxy-galaxy lensing C_l: a point diagnostic on the batch
// engine.
//
// The C_ss_tomo_limber_nointerp pattern: one
// C_gs_tomo_limber_nointerp_ells call at a single multipole, so it pays
// the whole-tomography batch cost per call. Never loop this over
// (l, nl, ns): call C_gs_tomo_limber_nointerp_ells once and index the
// result instead.
//
// Notebooks evaluate single points here. The non-Limber C_gs_tomo
// (nonlimber/cosmo2D_nonlimber_fkem.c) backfills from the batch, not
// from this wrapper.
//
// Parameters:
//   l    - multipole moment
//   nl   - lens redshift bin index (0..redshift.clustering_nbin-1)
//   ns   - source redshift bin index (0..redshift.shear_nbin-1); (nl, ns)
//          must be an enumerated ggl pair (test_zoverlap true), the pairs
//          the data vector carries
//
// Returns:
//   C_l^gs of the (nl, ns) pair with the full Limber model (nonlinear
//   P_delta, one-loop bias when enabled, the configured IA model)
// ---------------------------------------------------------------------------
// A single call evaluates all bins. Use the batch routine for a grid.
double C_gs_tomo_limber_nointerp(
    const double l, // multipole moment
    const int nl,   // lens bin
    const int ns    // source bin
  )
{
  if (nl < 0 || nl > redshift.clustering_nbin - 1 ||
      ns < 0 || ns > redshift.shear_nbin - 1) {
    log_fatal("invalid bin input (nl, ns) = (%d, %d)", nl, ns);
    exit(1);
  }
  const int nz = N_ggl(nl, ns);
  if (nz < 0) {
    log_fatal("(nl, ns) = (%d, %d) is not an enumerated ggl pair", nl, ns);
    exit(1);
  }
  const int NSIZE = tomo.ggl_Npowerspectra;
  double** tmp = (double**) malloc2d(NSIZE, 1);
  const double ell = l;

  C_gs_tomo_limber_nointerp_ells(&ell, 1, NSIZE, tmp);

  const double res = tmp[nz][0];
  free(tmp);
  return res;
}

// ---------------------------------------------------------------------------
// The bins share a rectangular scratch array. Pad all rows to the
// longest integration and limit the active spectra to about 1 GiB.
// A multipole keeps its full radial sum. Alignment and pointer tables
// require a little additional space.
//
// Return the number of columns to process at once, with at least one
// even when a single column exceeds the target.
// ---------------------------------------------------------------------------
int lens_batch_size(
    const cosmo_nodes* cn_all, // quadrature rule for each bin or pair
    const int rows,            // number of lens bins or cross pairs
    const int planes,          // simultaneous spectral tables
    const int nell,            // total number of multipoles
    int* npts_max              // longest radial row, including both panels
  )
{
  if (NULL == cn_all || NULL == npts_max || rows < 1 ||
      planes < 1 || nell < 1) {
    log_fatal("invalid dimensions for the Limber spectrum batch");
    exit(1);
  }
  int nodes = 0;
  for (int i = 0; i < rows; i++) {
    if (cn_all[i].npts < 1) {
      log_fatal("empty radial grid in lens row %d", i);
      exit(1);
    }
    if (nodes < cn_all[i].npts) {
      nodes = cn_all[i].npts;
    }
  }
  *npts_max = nodes;
  const size_t count = (1ULL << 30)/sizeof(double)/planes/rows/nodes;
  if (count >= (size_t)nell) {
    return nell;
  }
  return count > 0 ? (int)count : 1;
}

// ---------------------------------------------------------------------------
// Core workhorse for all galaxy-shear C_l computations (both the interpolation
// table in C_gs_tomo_limber and the low-ell batch in
// C_gs_tomo_limber_nointerp_batch).
//
// Same design philosophy as C_ss_tomo_limber_work: precomputes all expensive
// quantities on a fixed grid of quadrature points, then evaluates the Limber
// integral for every (ell, tomo-pair) combination with SIMD-vectorized inner
// loops.
//
// Key difference from SS: galaxy-shear has different integration limits per
// lens bin (amin_lens, amax_lens vary with nl), so cosmo_nodes are created
// per lens bin (cn_all[clustering_nbin]) rather than a single global cn.
// The node count may differ between lens bins as well (cn_all[zl].npts):
// every per-node array below is padded to the largest count, npts_max,
// the precompute loops skip a bin's padding nodes, and each pair's sum
// runs over the nodes of its own lens bin only.
//
// Memory layout (npts = npts_max, the largest node count over the bins):
//   WB[10][clustering_nbin][npts]: lens weights and galaxy bias parameters
//     WB[0] = W_gal      (lens galaxy radial kernel)
//     WB[1] = W_mag       (magnification lensing kernel)
//     WB[2] = b1          (linear galaxy bias)
//     WB[3] = bmag        (magnification bias coefficient)
//
//     WB[4] = b2          (second-order galaxy bias, 0 if no oneloop)
//     WB[5] = bs2         (tidal galaxy bias, 0 if no oneloop)
//     WB[6] = b3          (third-order galaxy bias, 0 if no oneloop)
//     WB[7] = bK          (higher-derivative bias, 0 if no oneloop)
//     WB[8..9] = unused spare slots (malloc3d pads the rows itself)
//
//   WC[5][clustering_nbin][shear_nbin][npts]: source weights and IA amplitudes
//     WC[0] = W_kappa     (lensing convergence kernel)
//     WC[1] = W_source    (source galaxy distribution)
//     WC[2] = IA_A1       (linear tidal alignment, C1)
//     WC[3] = IA_A2       (quadratic tidal alignment, C2)
//     WC[4] = IA_BTA      (density weighting of tidal field)
//
//   gs_kernel[10]: power spectrum, RSD, IA and bias slots; each active
//                  slot points to [clustering_nbin][width][npts]
//     gs_kernel[0]    = P_delta(k, a)
//     gs_kernel[1]    = W_RSD(ell, a0, a1, nl) (0 if RSD disabled)
//
//     gs_kernel[2..5] = TATT IA kernels (mixA, mixB, ta_dE1, ta_dE2),
//                       via GS_IA_SRC
//     gs_kernel[6..8] = one-loop bias kernels (d1d2, d1s2, d1p3),
//                       via GS_BIAS_SRC
//     gs_kernel[9]    = the separable P_lin of the linear term (table_lin)
//
// One-loop consistency: the inner loop calls _tatt_core, whose header
// states the rule (tree-level galaxy x full IA, one-loop galaxy x linear
// IA only).
//
// Cache invalidation:
// none here - every input arrives precomputed; the
// warm-up prelude initializes the lazily-built statics of the kernel and
// power-spectrum functions single-threaded before the parallel regions.
//
// Output rows hold nell_all columns; batches reuse the same scratch space.
//
// Parameters:
//   cn_all - array of cosmo_nodes, one per lens bin [clustering_nbin]
//   lx_all             - multipole values (length nell_all)
//   ell_prefactor_all  - l*(l+1)/(l+0.5)^2 per ell (magnification)
//   ell_prefactor2_all - sqrt(l*(l-1)*(l+1)*(l+2))/(l+0.5)^2 per ell (shear)
//   nell_all           - total number of multipoles
//   table  - output array [ggl_Npowerspectra][total_ell], the full model
//            (Limber path; NULL: not computed)
//   table_lin - output array [ggl_Npowerspectra][total_ell], the linear
//            counterpart of the FFTLog term of C_gs_tomo ((D(a)/D(a_piv))^2
//            P_lin(k, a_piv) per lens bin, no one-loop bias, IA through C1
//            only; NULL: not computed)
//
// Why one call can fill both: the non-Limber C_gs_tomo needs both terms
// at the same multipoles. The nodes, the lens and source weights, the IA
// amplitudes and the RSD kernel are computed once; the sum runs once per
// output, the linear one reading the one-loop bias and TATT inputs at
// zero (their values in a linear-only call), so filling both at once is
// bitwise two separate calls.
//
// Returns:
//   nothing; the results are written into table and table_lin
// ---------------------------------------------------------------------------
static void C_gs_tomo_limber_work(
    const cosmo_nodes* cn_all,        // quadrature nodes per lens bin
    const double* lx_all,             // multipoles (length nell_all)
    const double* ell_prefactor_all,  // magnification prefactor per ell
    const double* ell_prefactor2_all, // shear prefactor per ell
    const int nell_all,               // total number of multipoles
    double** table,                  // full C_l output (or NULL)
    double** table_lin               // linear C_l output (or NULL)
  )
{
  // the lens kernel has no selection term (has_selection_galaxies)
  selection_unsupported("the gs spectra (C_gs_tomo_limber_work)");
  // -----------------------------------------------------------------------
  // Warm up all functions that lazily initialize internal static tables.
  // Must be called single-threaded before any parallel region touches them.
  // -----------------------------------------------------------------------
  // The linear term (table_lin) reads the one-loop bias and the TATT
  // kernels at zero (ZERO below), so the cores reduce to b1*P_lin times
  // (WK - WS*C1): exactly the physics of the FFTLog term.
  // -------------------------------------------------------------------------
  // HOD mode (include_HOD_GX = 1): the lens galaxies are the halo-model
  // occupation field. The density leg's power with matter is p_gm, and
  // its cross with the NLA alignment field is C1 p_gm (delta_I = C1
  // times the linear tidal field, so <delta_g delta_I> = C1 <delta_g
  // delta_m>); magnification traces matter and keeps the standard
  // term. Per quadrature node:
  //
  //   [ W_gal p_gm(k, a, zl) + W_mag ell_pf_mag b_mag P_delta ] (W_K - W_S C1)
  //
  // TATT crosses the density with one-loop tidal operators, which has
  // no HOD counterpart: TATT + HOD aborts (NLA only). RSD and the
  // one-loop bias are off in this mode, and HOD C_l^gs is Limber-only
  // (the FFTLog linear term aborts): run with adopt_limber_gs = 1.
  // -------------------------------------------------------------------------
  const int hod = include_HOD_GX;
  // halo-model IA (include_halo_IA): the source IA leg becomes f_rc C1
  // P_delta f_2h + P_1h,dI (see C_ss_tomo_limber_work); Limber, NLA and
  // perturbative-bias galaxies only
  const int halo_ia = include_halo_IA;
  if (1 == halo_ia && (1 == hod || NULL != table_lin)) {
    log_fatal("include_halo_IA: needs include_HOD_GX = 0 and the "
              "Limber gs (adopt_limber_gs = 1)");
    exit(1);
  }
  if (1 == hod && NULL != table_lin) {
    log_fatal("HOD C_l^gs is Limber-only: set adopt_limber_gs = 1");
    exit(1);
  }
  // the HOD sums (p_gm) and the 1-halo IA spectra (KHI) do not pass
  // through the window's step
  if (1 == gg_kwin.active) {
    if (1 == hod) {
      log_fatal("the k window of the scale cuts needs include_HOD_GX = 0");
      exit(1);
    }
    if (1 == halo_ia) {
      log_fatal("the k window of the scale cuts needs include_halo_IA = 0");
      exit(1);
    }
  }

  int nonlinear_bias = 0;
  if (NULL != table && 0 == hod) {
    nonlinear_bias = has_b2_galaxies();
  }

  // RSD is not part of the HOD model (see the note above)
  int rsd = 0;
  if (1 == include_RSD_GS && 0 == hod) {
    rsd = 1;
  }
  const double chi_a_min = (1 == rsd) ? chi(limits.a_min) : 0.0;

  const int tatt = (nuisance.IA_MODEL == IA_MODEL_TATT && NULL != table);
  if (1 == halo_ia && 1 == tatt) {
    log_fatal("include_halo_IA supports the NLA model only");
    exit(1);
  }
  if (1 == hod && 1 == tatt) {
    log_fatal("TATT with HOD has no tree-level density leg: "
              "HOD C_l^gs supports NLA only");
    exit(1);
  }

  const int active[10] = {
    NULL != table, rsd, tatt, tatt, tatt, tatt,
    nonlinear_bias, nonlinear_bias, nonlinear_bias, NULL != table_lin
  };
  int nplanes = 0;
  for (int m = 0; m < 10; m++) {
    nplanes += active[m];
  }
  int npts_max;
  const int width = lens_batch_size(cn_all, redshift.clustering_nbin,
      nplanes + (1 == hod) + 2*(1 == halo_ia), nell_all, &npts_max);

  // the warm-up calls announced above, before any parallel region
  {
    const cosmo_nodes* cn = &cn_all[0];
    const double a    = cn->data[CN_A][0];
    const double fK   = cn->data[CN_FK][0];
    const double hoverh0 = cn->data[CN_HOVERH0][0];
    const double gf   = cn->data[CN_GROWFAC][0];
    const double ell  = lx_all[0] + 0.5;
    (void) W_gal(a, 0, hoverh0);
    (void) W_mag(a, fK, 0);
    (void) W_kappa(a, fK, 0);
    (void) W_source(a, 0, hoverh0);
    (void) IA_A1_Z1(a, gf, 0);
    if (IA_MODEL_TATT == nuisance.IA_MODEL) {
      (void) IA_A2_Z1(a, gf, 0);
      (void) IA_BTA_Z1(a, gf, 0);
    }
    (void) Pdelta(ell/fK, a);
    if (NULL != table_lin) {
      (void) p_lin(ell/fK, a);
    }
    (void) gb1(0.1, 0);
    (void) gbmag(0.1, 0);
    (void) ZL(0);
    (void) ZS(0);
    if (1 == hod) {
      // halo_model/halo.c builds its (a, ln k) tables inside its own
      // OpenMP regions; trigger them before this function's parallel
      // regions
      (void) p_gm(ell/fK, a, 0);
    }
    if (1 == halo_ia) {
      (void) ia_f_red_central(a);
      (void) ia_p1h_dI(ell/fK, a);
    }
    if (1 == nonlinear_bias) {
      (void) gb2(0.1, 0);
      (void) gbs2(0.1, 0);
      (void) gb3(0.1, 0);
      (void) gbK(0.1, 0);
    }
    if (1 == rsd) {
      (void) a_chi(0.9);
      (void) W_RSD(100, 0.9, 0.95, 0);
    }
    if (nuisance.IA_MODEL == IA_MODEL_TATT && NULL != table) {
      FPT_IA_tables();
    }
    if (1 == nonlinear_bias) {
      FPT_bias_tables();
    }
  }

  // -----------------------------------------------------------------------
  // Allocate precomputed arrays, padded to the largest node count over the
  // lens bins (the bins' counts may differ; see the header)
  // -----------------------------------------------------------------------
  double*** WB = (double***) malloc3d(10, redshift.clustering_nbin, npts_max);

  double**** WC = (double****) malloc4d(5,
                                        redshift.clustering_nbin,
                                        redshift.shear_nbin,
                                        npts_max);

  // The fixed slot numbers below describe distinct spectra. Pack the
  // active slots into one allocation and read inactive ones from ZERO.
  double**** spectra = (double****) malloc4d(nplanes,
      redshift.clustering_nbin, width, npts_max);
  double*** gs_kernel[10];
  int slot = 0;
  for (int m = 0; m < 10; m++) {
    gs_kernel[m] = active[m] ? spectra[slot++] : NULL;
  }

  // HOD galaxy-matter spectrum at the nodes: KH[0] = p_gm(k, a, zl)
  double**** KH = NULL;
  if (1 == hod) {
    KH = (double****) malloc4d(1, redshift.clustering_nbin, width, npts_max);
  }

  // halo IA at the nodes: KHI[0] = P_delta f_2h, KHI[1] = P_1h,dI;
  // FRC = f_rc(a) per lens-bin node
  double**** KHI = NULL;
  double** FRC = NULL;
  if (1 == halo_ia) {
    KHI = (double****) malloc4d(2, redshift.clustering_nbin, width, npts_max);
    FRC = (double**) malloc2d(redshift.clustering_nbin, npts_max);
  }

  double limTATT[3];
  double limbias[3];
  if (tatt) {
    limTATT[0] = log(FPTIA.krange[RANGE_MIN]);
    limTATT[1] = log(FPTIA.krange[RANGE_MAX]);
    limTATT[2] = (limTATT[1] - limTATT[0])/FPTIA.N;
  }
  if (1 == nonlinear_bias) {
    limbias[0] = log(FPTbias.krange[RANGE_MIN]);
    limbias[1] = log(FPTbias.krange[RANGE_MAX]);
    limbias[2] = (limbias[1] - limbias[0])/FPTbias.N;
  }

  // FKEM pivot per lens bin, as in C_cl_tomo
  // (nonlimber/cosmo2D_nonlimber_fkem.c, see the note there);
  // COSMO2D_FKEM_PIVOT_Z0 selects the z = 0 anchor instead.
  double apivw[MAX_SIZE_ARRAYS];
  double invgf2w[MAX_SIZE_ARRAYS];
  if (NULL != table_lin) {
    for (int i=0; i<redshift.clustering_nbin; i++) {
#ifdef COSMO2D_FKEM_PIVOT_Z0
      apivw[i] = 1.0;
#else
      apivw[i] = 1.0/(1.0 + zmean(i));
#endif
      const double gfp = growfac(apivw[i]);
      invgf2w[i] = 1.0/(gfp*gfp);
    }
  }

  // per-thread scratch of the batched P reads (Pdelta_at_a: one call per
  // node, the z half of the table read once per node instead of once per
  // multipole): KPN[3t] = the node's Limber wavenumbers, KPN[3t+1] =
  // P_delta, KPN[3t+2] = P_lin(k, a_piv) of the linear term
  double* logell = limber_log_ell(lx_all, nell_all);
  double** KPN = (double**) malloc2d(3*omp_get_max_threads(), width);
  // the one-loop bias and TATT inputs of the linear term's sum: zero, as
  // in a linear-only call
  double* ZERO = (double*) malloc1d(npts_max);
  for (int p=0; p<npts_max; p++) {
    ZERO[p] = 0.0;
  }
  #pragma omp parallel
  {
    // -----------------------------------------------------------------------
    // Precompute: lens weights, galaxy biases, source weights, IA amplitudes
    // -----------------------------------------------------------------------
    #pragma omp for collapse(2) schedule(static)
    for (int zl = 0; zl < redshift.clustering_nbin; zl++) {
      for (int p = 0; p < npts_max; p++) {
        const cosmo_nodes* cn = &cn_all[zl];
        if (p >= cn->npts) {
          continue; // padding node: bin zl has fewer nodes
        }
        const double a  = cn->data[CN_A][p];
        const double z  = 1.0/a - 1.0;
        const double growfac_a = cn->data[CN_GROWFAC][p];

        // lens weights and galaxy biases
        WB[0][zl][p] = W_gal(cn->data[CN_A][p], zl, cn->data[CN_HOVERH0][p]);
        WB[1][zl][p] = W_mag(cn->data[CN_A][p], cn->data[CN_FK][p], zl);
        WB[2][zl][p] = gb1(z, zl);
        WB[3][zl][p] = gbmag(z, zl);
        if (1 == nonlinear_bias) {
          WB[4][zl][p] = gb2(z, zl);
          WB[5][zl][p] = gbs2(z, zl);
          WB[6][zl][p] = gb3(z, zl);
          WB[7][zl][p] = gbK(z, zl);
        }
        else {
          for (int m = 4; m < 8; m++) {
            WB[m][zl][p] = 0.0;
          }
        }

        // source weights and IA amplitudes of every source bin
        for (int zs = 0; zs < redshift.shear_nbin; zs++) {
          WC[0][zl][zs][p] = W_kappa(cn->data[CN_A][p], cn->data[CN_FK][p], zs);
          WC[1][zl][zs][p] =
              W_source(cn->data[CN_A][p], zs, cn->data[CN_HOVERH0][p]);
          WC[2][zl][zs][p] = IA_A1_Z1(a, growfac_a, zs);
          WC[3][zl][zs][p] = IA_MODEL_TATT == nuisance.IA_MODEL ?
              IA_A2_Z1(a, growfac_a, zs) : 0.0;
          WC[4][zl][zs][p] = IA_MODEL_TATT == nuisance.IA_MODEL ?
              IA_BTA_Z1(a, growfac_a, zs) : 0.0;
        }
      }
    }
  }

  if (1 == halo_ia) {
    #pragma omp parallel for collapse(2) schedule(static)
    for (int zl = 0; zl < redshift.clustering_nbin; zl++) {
      for (int p = 0; p < npts_max; p++) {
        if (p >= cn_all[zl].npts) {
          continue; // padding node: bin zl has fewer nodes
        }
        FRC[zl][p] = ia_f_red_central(cn_all[zl].data[CN_A][p]);
      }
    }
  }

  // Keep the radial inputs and full-width scratch alive for this call.
  // Each batch consumes only its own columns, including the short last batch.
  for (int offset = 0; offset < nell_all; ) {
    const int nell = width < nell_all-offset ? width : nell_all-offset;
    const double* lx = lx_all + offset;
    const double* ell_prefactor = ell_prefactor_all + offset;
    const double* ell_prefactor2 = ell_prefactor2_all + offset;

    // The RSD support cut and FPT range checks may leave nodes unwritten.
    // Clear those active planes for the current batch in parallel.
    if (rsd || tatt || nonlinear_bias) {
      #pragma omp parallel for collapse(3) schedule(static)
      for (int m = 0; m < 10; m++) {
        for (int zl = 0; zl < redshift.clustering_nbin; zl++) {
          for (int i = 0; i < nell; i++) {
            if (active[m] && (rsd || (m >= 2 && m <= 8))) {
              memset(gs_kernel[m][zl][i], 0, cn_all[zl].npts*sizeof(double));
            }
          }
        }
      }
    }

    #pragma omp parallel
    {
      // -----------------------------------------------------------------------
      // Precompute: P(k,a), RSD, TATT kernels, one-loop bias kernels
      //
      // Threaded over (bin, node), the multipoles in the inner loop: one
      // batched P read per node (see KPN).
      // -----------------------------------------------------------------------
      #pragma omp for collapse(2) schedule(static)
      for (int zl = 0; zl < redshift.clustering_nbin; zl++) {
        for (int p = 0; p < npts_max; p++) {
          const cosmo_nodes* cn = &cn_all[zl];
          if (p >= cn->npts) {
            continue; // padding node: bin zl has fewer nodes
          }
          // P_delta, and the P_lin(k, a_piv) of the separable linear term
          double* restrict kn = KPN[3*omp_get_thread_num()];
          double* restrict pn = KPN[3*omp_get_thread_num() + 1];
          double* restrict pl = KPN[3*omp_get_thread_num() + 2];
          for (int i = 0; i < nell; i++) {
            kn[i] = (lx[i] + 0.5) / cn->data[CN_FK][p];
          }
          if (NULL != table) {
            limber_power_row(cn->data[CN_A][p], kn, nell, pn,
                             logell + offset, cn->data[CN_FK][p], 0);
          }
          if (NULL != table_lin) {
            limber_power_row(apivw[zl], kn, nell, pl,
                             logell + offset, cn->data[CN_FK][p], 1);
          }
          for (int i = 0; i < nell; i++) {
            const double a  = cn->data[CN_A][p];
            const double fK = cn->data[CN_FK][p];
            const double ell = lx[i] + 0.5;
            const double k = ell / fK;
            // The second RSD radius can lie beyond the distance table.
            // As for gg, leave every spectrum at this node zero in that case
            // (the check runs only when the RSD branch is on, include_RSD_GS
            // in cosmo2D.h).
            if (1 == rsd && (ell + 1.0)/k > chi_a_min) {
              continue;
            }
            const double lnk = log(k);
            // Linear term: the separable spectrum of the FFTLog term,
            // (D(a)/D(a_piv))^2 * P_lin(k, a_piv) anchored per lens bin,
            // never p_lin(k,a): only an identical separable form on both
            // sides lets the FFTLog/Limber pair cancel at high l.
            //
            // CAMB's growth is scale dependent (massive neutrinos); the
            // scale-dependent part lives in the Limber P_delta term,
            // where the FKEM split puts it.
            const double gf = cn->data[CN_GROWFAC][p];
            if (NULL != table) {
              gs_kernel[0][zl][i][p] = pn[i];
            }
            if (NULL != table_lin) {
              gs_kernel[9][zl][i][p] = gf*gf*invgf2w[zl]*pl[i];
            }
            if (1 == hod) {
              KH[0][zl][i][p] = p_gm(k, a, zl);
            }
            // RSD in Limber samples the kernel at two radii: the j_l''
            // of the exact velocity term couples neighboring Bessel
            // orders, so the extended-Limber W_RSD (radial_weights.c)
            // combines n(z)*H*f at the j_l peak chi_0 = (l+1/2)/k and at
            // the j_{l+1} peak chi_1 = (l+3/2)/k (here ell = l + 1/2,
            // so chi_0 = ell/k and chi_1 = (ell+1)/k). The check above
            // keeps both radii within the tabulated range.
            if (1 == rsd) {
              const double chi_0 = ell/k;
              const double chi_1 = (ell + 1.0)/k;
              const double a_0 = a_chi(chi_0);
              const double a_1 = a_chi(chi_1);
              gs_kernel[1][zl][i][p] = W_RSD(ell, a_0, a_1, zl);
            }
            if (tatt) {
              if (lnk >= limTATT[0] && lnk <= limTATT[1]) {
                const double r = (lnk - limTATT[0]) / limTATT[2];
                const int cell_idx = (int) floor(r);
                const double dr = (cell_idx+1 >= FPTIA.N) ? 0.0 : r - cell_idx;
                const int idx = (cell_idx+1 >= FPTIA.N) ? FPTIA.N - 2 : cell_idx;
                for (int m = 0; m < 4; m++) {
                  gs_kernel[2+m][zl][i][p] =
                      LERP(FPTIA.tab[GS_IA_SRC[m]], idx, dr);
                }
              }
            }
            if (1 == nonlinear_bias) {
              // the inline LERP with the top-of-table clamp of
              // C_ss_tomo_limber_work; C_gg_tomo_limber_work reads FPTbias
              // with interpol1d instead (the note there)
              if (lnk >= limbias[0] && lnk <= limbias[1]) {
                const double r = (lnk - limbias[0]) / limbias[2];
                const int cell_idx = (int) floor(r);
                const double dr = (cell_idx+1 >= FPTbias.N) ? 0.0 : r - cell_idx;
                const int idx =
                    (cell_idx+1 >= FPTbias.N) ? FPTbias.N - 2 : cell_idx;
                for (int m = 0; m < 3; m++) {
                  gs_kernel[6+m][zl][i][p] =
                      LERP(FPTbias.tab[GS_BIAS_SRC[m]], idx, dr);
                }
              }
            }
          }
        }
      }
    }

    // -----------------------------------------------------------------------
    // The k window of the scale cuts (gg_kwin, structs.h): one step per
    // (lens bin, ell, node) on every 3D spectrum of the integrand:
    // - P_delta (gs_kernel[0]);
    // - the TATT kernels (gs_kernel[2..5]);
    // - the one-loop bias kernels (gs_kernel[6..8]);
    // - the separable P_lin of the linear term (gs_kernel[9]).
    //
    // Every term of the cores (linear bias, RSD, magnification, IA,
    // one-loop bias, the b_K k^2 P term) multiplies one of these, so the
    // step masks the whole node. The RSD kernel gs_kernel[1] is a radial
    // weight and keeps its value.
    //
    // The threshold is the node's own k_max/D(a), or the lens bin's
    // (gg_kwin.Kbin) when C_gs_tomo_core (nonlimber/cosmo2D_nonlimber_fkem.c)
    // asks for the Limber terms that must cancel its FFTLog sum
    // (per_bin = 1). The step has its own loop, so the precompute above is
    // the same with and without a window.
    // -----------------------------------------------------------------------
    if (1 == gg_kwin.active) {
      #pragma omp parallel for collapse(3) schedule(static)
      for (int zl = 0; zl < redshift.clustering_nbin; zl++) {
        for (int i = 0; i < nell; i++) {
          for (int p = 0; p < npts_max; p++) {
            const cosmo_nodes* cn = &cn_all[zl];
            if (p >= cn->npts) {
              continue; // padding node: bin zl has fewer nodes
            }
            const double k = (lx[i] + 0.5) / cn->data[CN_FK][p];
            const double K = (1 == gg_kwin.per_bin) ?
                             gg_kwin.Kbin[zl] :
                             gg_kwin.kmax/cn->data[CN_GROWFAC][p];
            const double pass = gg_kwin_pass(k, K);
            if (active[0]) {
              gs_kernel[0][zl][i][p] *= pass;
            }
            for (int m = 2; m < 10; m++) {
              if (active[m]) {
                gs_kernel[m][zl][i][p] *= pass;
              }
            }
          }
        }
      }
    }

    // -----------------------------------------------------------------------
    // Precompute (halo-model IA only): its own loop nests over every (lens
    // bin, ell, node), after P_delta is in place (as in C_ss_tomo_limber_work)
    // -----------------------------------------------------------------------
    if (1 == halo_ia) {
      #pragma omp parallel for collapse(3) schedule(static)
      for (int zl = 0; zl < redshift.clustering_nbin; zl++) {
        for (int i = 0; i < nell; i++) {
          for (int p = 0; p < npts_max; p++) {
            if (p >= cn_all[zl].npts) {
              continue; // padding node: bin zl has fewer nodes
            }
            const double a = cn_all[zl].data[CN_A][p];
            const double k = (lx[i] + 0.5)/cn_all[zl].data[CN_FK][p];

            KHI[0][zl][i][p] = gs_kernel[0][zl][i][p]*ia_window_2h(k); // P f_2h
            KHI[1][zl][i][p] = ia_p1h_dI(k, a);                  // sats' dI
          }
        }
      }
    }

    // -----------------------------------------------------------------------
    // Main integration loop.
    // Always calls _tatt_core (it reduces to NLA when the TATT kernels
    // gs_kernel[2..5] are read as ZERO, i.e. without TATT).
    // Row pointers hoisted so loads are contiguous; restrict promises
    // no aliasing, which removes conservative reload checks.
    //
    // Ell prefactors (1812.05995 eqs 74-79):
    //   ell_prefactor  = l*(l+1)/(l+0.5)^2       (magnification)
    //   ell_prefactor2 = sqrt(l*(l-1)*(l+1)*(l+2))/(l+0.5)^2  (shear field)
    // w_gammat_tomo's bin-averaged kernel applies a further
    // sqrt((l-1)(l+2)/[l(l+1)]) relative to the d^l_{20} sum (see there).
    // -----------------------------------------------------------------------
    #pragma omp parallel for collapse(2) schedule(static)
    for (int j = 0; j < tomo.ggl_Npowerspectra; j++) {
      for (int i = 0; i < nell; i++) {
        const int ZLNZ = ZL(j);
        const int ZSNZ = ZS(j);
        const cosmo_nodes* cn = &cn_all[ZLNZ];
        const int npts = cn->npts; // the nodes of this pair's lens bin

        const double ell = lx[i] + 0.5;
        const double ell_pf_mag  = ell_prefactor[i];
        const double ell_pf_shear = ell_prefactor2[i];

        const double* restrict fK      = cn->data[CN_FK];
        const double* restrict growfac = cn->data[CN_GROWFAC];
        const double* restrict dchida  = cn->data[CN_DCHIDA];
        const double* restrict wt      = cn->data[CN_WT];

        const double* restrict WK      = WC[0][ZLNZ][ZSNZ];
        const double* restrict WS      = WC[1][ZLNZ][ZSNZ];
        const double* restrict C1      = WC[2][ZLNZ][ZSNZ];
        const double* restrict C2      = WC[3][ZLNZ][ZSNZ];
        const double* restrict BTA     = WC[4][ZLNZ][ZSNZ];

        const double* restrict WRSD    = rsd ? gs_kernel[1][ZLNZ][i] : ZERO;
        const double* restrict WGAL    = WB[0][ZLNZ];
        const double* restrict WMAG    = WB[1][ZLNZ];
        const double* restrict b1      = WB[2][ZLNZ];
        const double* restrict bmag    = WB[3][ZLNZ];

        // out_idx = 0: the full model into table; out_idx = 1: the linear
        // term into table_lin (PK = the separable P_lin, the one-loop bias
        // and TATT inputs at zero; no HOD and no halo IA, so always the
        // plain sum)
        for (int out_idx=0; out_idx<2; out_idx++) {
          double** out = (0 == out_idx) ? table : table_lin;
          if (NULL == out) {
            continue;
          }
          const int full = (0 == out_idx);
          const double* restrict b2      = full ? WB[4][ZLNZ] : ZERO;
          const double* restrict bs2     = full ? WB[5][ZLNZ] : ZERO;
          const double* restrict b3      = full ? WB[6][ZLNZ] : ZERO;
          const double* restrict bk      = full ? WB[7][ZLNZ] : ZERO;

          const double* restrict PK      = gs_kernel[full ? 0 : 9][ZLNZ][i];
          const double* restrict mixA =
              full && tatt ? gs_kernel[2][ZLNZ][i] : ZERO;
          const double* restrict mixB =
              full && tatt ? gs_kernel[3][ZLNZ][i] : ZERO;
          const double* restrict ta_dE1 =
              full && tatt ? gs_kernel[4][ZLNZ][i] : ZERO;
          const double* restrict ta_dE2 =
              full && tatt ? gs_kernel[5][ZLNZ][i] : ZERO;
          const double* restrict d1d2 =
              full && nonlinear_bias ? gs_kernel[6][ZLNZ][i] : ZERO;
          const double* restrict d1s2 =
              full && nonlinear_bias ? gs_kernel[7][ZLNZ][i] : ZERO;
          const double* restrict d1p3 =
              full && nonlinear_bias ? gs_kernel[8][ZLNZ][i] : ZERO;

          double sum = 0.0;
          if (0 == out_idx && 1 == hod) {
            // PHYSICAL DERIVATION & LOGIC FLOW
            // 1. lens leg = W_gal p_gm + W_mag ell_prefactor b_mag P_delta
            //    (bias inside p_gm; magnification traces matter)
            // 2. source leg = W_kappa - W_source C1           (NLA only)
            // 3. C_l^gs = sum_p lens x source x (dchi/da) ell_pf_shear w_p
            //    / f_K^2
            const double* restrict PGM = KH[0][ZLNZ][i];
            #pragma omp simd reduction(+:sum)
            for (int p = 0; p < npts; p++) {
              const double amp  = (dchida[p]/(fK[p]*fK[p]))*ell_pf_shear;
              const double lens = WGAL[p]*PGM[p]
                  + WMAG[p]*ell_pf_mag*bmag[p]*PK[p];
              const double ans  = lens*(WK[p] - WS[p]*C1[p]);
              sum += ans*amp*wt[p];
            }
          }
          else if (0 == out_idx && 1 == halo_ia) {
            // PHYSICAL DERIVATION & LOGIC FLOW (Fortuna et al. 2021)
            // 1. lens leg = WGAL b1 + WMAG ell_pf_mag bmag + WRSD
            //    (perturbative)
            // 2. source leg = WK P - WS (f_rc C1 P f_2h + P_1h,dI)
            // 3. C_l^gs = sum_p [lens x source + WGAL oneloop (WK - WS f_rc C1)]
            //    (dchi/da) ell_pf_shear w_p / f_K^2 - the one-loop bias meets
            //    the tree-level IA only, as in the NLA case
            const double* restrict PKT  = KHI[0][ZLNZ][i];
            const double* restrict P1DI = KHI[1][ZLNZ][i];
            const double* restrict frc  = FRC[ZLNZ];

            #pragma omp simd reduction(+:sum)
            for (int p = 0; p < npts; p++) {
              const double g4  = growfac[p]*growfac[p]*growfac[p]*growfac[p];
              const double k   = ell / fK[p];
              const double amp = (dchida[p]/(fK[p]*fK[p]))*ell_pf_shear;
              const double bias_oneloop =
                  int_for_C_gs_tomo_limber_bias_oneloop_core(k,PK[p],g4,
                    b2[p],bs2[p],b3[p],bk[p],d1d2[p],d1s2[p],d1p3[p]);
              const double ia     = frc[p]*C1[p]*PKT[p] + P1DI[p];
              const double lens   = WGAL[p]*b1[p]
                  + WMAG[p]*ell_pf_mag*bmag[p] + WRSD[p];
              const double source = WK[p]*PK[p] - WS[p]*ia;
              const double ans    = lens*source
                                    + WGAL[p]*bias_oneloop
                                        *(WK[p] - WS[p]*frc[p]*C1[p]);
              sum += ans*amp*wt[p];
            }
          }
          else {
            // perturbative galaxies, NLA or TATT: the two cores above
            #pragma omp simd reduction(+:sum)
            for (int p = 0; p < npts; p++) {
              const double g4 = growfac[p]*growfac[p]*growfac[p]*growfac[p];
              const double k = ell / fK[p];
              const double amp = (dchida[p]/(fK[p]*fK[p]))*ell_pf_shear;
              const double bias_oneloop =
                  int_for_C_gs_tomo_limber_bias_oneloop_core(k,PK[p],g4,
                    b2[p],bs2[p],b3[p],bk[p],d1d2[p],d1s2[p],d1p3[p]);
              const double ans =
                  int_for_C_gs_tomo_limber_tatt_core(PK[p],WK[p],WS[p],
                    WGAL[p],WMAG[p],WRSD[p],C1[p],C2[p],BTA[p],
                    g4*ta_dE1[p],g4*ta_dE2[p],g4*mixA[p],g4*mixB[p],
                    b1[p],bmag[p],bias_oneloop,ell_pf_mag);
              sum += ans*amp*wt[p];
            }
          }
          out[j][offset + i] = sum;
        }
      }
    }

    offset += nell;
  }

  // release the work arrays
  free(WB);
  free(WC);
  free(spectra);
  free(logell);
  free(KPN);
  free(ZERO);
  if (NULL != KH) {
    free(KH);
  }
  if (NULL != KHI) {
    free(KHI);
    free(FRC);
  }
}

// ---------------------------------------------------------------------------
// Batch galaxy-shear Limber C_l^gs at arbitrary multipole values, for every
// ggl pair: the entry point of C_gs_tomo_limber_work.
//
// Builds the Gauss-Legendre quadrature nodes of each lens bin on its Limber
// range [amin_lens, amax_lens], with resolution selected by
// Ntable.high_def_integration and refined by
// Ntable.integration_accuracy_gs. Magnification extends the support: those
// bins get a separate foreground rule (see create_cosmo_nodes_lens).
// Also builds the ell prefactors
//
//   ell_prefactor  = l (l+1) / (l + 1/2)^2                  (magnification)
//   ell_prefactor2 = sqrt((l-1) l (l+1) (l+2)) / (l + 1/2)^2 (spin-2 shear)
//
// and hands everything to C_gs_tomo_limber_work.
//
// Two outputs, either may be NULL:
//   out     - the full model (P_delta, one-loop galaxy bias, NLA or TATT):
//             the Limber C_l of the likelihood
//             (C_gs_tomo_limber_nointerp_ells);
//
//   out_lin - the linear term that the non-Limber C_gs_tomo subtracts:
//             (D(a)/D(a_piv))^2 * P_lin(k, a_piv) per lens bin, b1 only,
//             IA through C1 only (the exact content of the FFTLog term).
//
// With both, one pass shares the nodes, the weights and the RSD kernel
// between them (see C_gs_tomo_limber_work), bitwise two separate calls.
//
// Example: w_gammat_tomo with like.adopt_limber[LIMBER_GS] = 0 calls
// C_gs_tomo (nonlimber/cosmo2D_nonlimber_fkem.c), which calls this
// function once with ells = 0, 1, ..., 149 and both outputs to get both
// Limber terms of the non-Limber split at once.
//
// Cache invalidation:
// the static Gauss-Legendre table w, whose size is selected by
// abs(Ntable.high_def_integration) and Ntable.integration_accuracy_gs,
// rebuilds when Ntable.random changes; the per-lens-bin cosmo_nodes are
// rebuilt on every call (they depend on the current cosmology).
//
// Parameters:
//   ells  - multipole values, length nell (need not be integers)
//   nell  - number of multipole values
//   NSIZE - number of ggl power spectra (= tomo.ggl_Npowerspectra)
//   out     - output [NSIZE][nell], the full model, indexed out[nz][i];
//             pair nz is (ZL(nz), ZS(nz)) (NULL: not computed)
//   out_lin - output [NSIZE][nell], the linear term (NULL: not computed)
//
// Returns:
//   nothing; the results are written into out and out_lin
// ---------------------------------------------------------------------------
void C_gs_tomo_limber_nl_lin_nointerp_ells(
    const double* ells,      // array of multipole values (length nell)
    const int nell,          // number of multipole values
    const int NSIZE,         // number of ggl power spectra
    double** out,            // output [NSIZE][nell], full model (or NULL)
    double** out_lin         // output [NSIZE][nell], linear term (or NULL)
  )
{
  if (NULL == ells || nell < 1 || NSIZE <= 0 ||
      NSIZE != tomo.ggl_Npowerspectra ||
      redshift.shear_nbin <= 0 || redshift.shear_nbin > MAX_SIZE_ARRAYS ||
      redshift.clustering_nbin <= 0 ||
      redshift.clustering_nbin > MAX_SIZE_ARRAYS) {
    log_fatal("Invalid lens bin count or multipole grid");
    exit(1);
  }
  static gsl_integration_glfixed_table* w = NULL;
  static uint64_t cache[MAX_SIZE_ARRAYS];
  if (NULL == w || fdiff2(cache[0], Ntable.random)) {
    // ladder order times integration_accuracy_gs; up to two panels per
    // lens bin, the n(z) panel and the magnification foreground
    // (create_cosmo_nodes_lens)
    const int hdi_level = abs(Ntable.high_def_integration);
    const int gl_order = gs_gl_order(hdi_level);
    if (NULL != w) {
      gsl_integration_glfixed_table_free(w);
    }
    w = malloc_gslint_glfixed_scaled(gl_order, Ntable.integration_accuracy_gs,
        2, "integration_accuracy_gs");
    cache[0] = Ntable.random;
  }

  cosmo_nodes cn_all[redshift.clustering_nbin];
  for (int zl = 0; zl<redshift.clustering_nbin; zl++) {
    cn_all[zl] = create_cosmo_nodes_lens(zl, w);
  }
  if (nell <= 0) {
    log_fatal("nell = %d <= 0", nell);
    exit(1);
  }
  if (NULL == out && NULL == out_lin) {
    log_fatal("no output requested");
    exit(1);
  }

  double** tmp_table = NULL;
  if (NULL != out) {
    tmp_table = (double**) malloc2d(NSIZE, nell);
    zero2d(tmp_table, NSIZE, nell);
  }
  double** tmp_lin = NULL;
  if (NULL != out_lin) {
    tmp_lin = (double**) malloc2d(NSIZE, nell);
    zero2d(tmp_lin, NSIZE, nell);
  }

  double* ell_pf_mag  = (double*) malloc1d(nell);
  double* ell_pf_shear = (double*) malloc1d(nell);
  for (int i=0; i<nell; i++) {
    ell_pf_mag[i] = ells[i]*(ells[i] + 1.)/((ells[i] + 0.5)*(ells[i] + 0.5));

    const double tmp = (ells[i] - 1.)*ells[i]*(ells[i] + 1.)*(ells[i] + 2.);
    ell_pf_shear[i] =
        (tmp > 0) ? sqrt(tmp)/((ells[i] + 0.5)*(ells[i] + 0.5)) : 0.0;
  }

  C_gs_tomo_limber_work(cn_all, ells, ell_pf_mag, ell_pf_shear, nell,
      tmp_table, tmp_lin);

  for (int k = 0; k < NSIZE; k++) {
    for (int i = 0; i < nell; i++) {
      if (NULL != out) {
        out[k][i] = tmp_table[k][i];
      }
      if (NULL != out_lin) {
        out_lin[k][i] = tmp_lin[k][i];
      }
    }
  }

  if (NULL != tmp_table) {
    free(tmp_table);
  }
  if (NULL != tmp_lin) {
    free(tmp_lin);
  }
  free(ell_pf_mag);
  free(ell_pf_shear);

  for (int zl = 0; zl < redshift.clustering_nbin; zl++) {
    free_cosmo_nodes(&cn_all[zl]);
  }

  return;
}

// ---------------------------------------------------------------------------
// One of the two outputs of C_gs_tomo_limber_nl_lin_nointerp_ells:
// use_linear_ps = 0 the full model, 1 the linear term of the non-Limber
// split.
//
// Parameters:
//   ells  - multipole values, length nell (need not be integers)
//   nell  - number of multipole values
//   NSIZE - number of ggl power spectra (= tomo.ggl_Npowerspectra)
//   use_linear_ps - 1 = linear term of the non-Limber split, 0 = full model
//   out   - output [NSIZE][nell], indexed out[nz][i]
//
// Returns:
//   nothing; the result is written into out
// ---------------------------------------------------------------------------
void C_gs_tomo_limber_linpsopt_nointerp_ells(
    const double* ells,      // array of multipole values (length nell)
    const int nell,          // number of multipole values
    const int NSIZE,         // number of ggl power spectra
    const int use_linear_ps, // 1 = P_lin + linear kernels, 0 = full model
    double** out             // C_l^gs: full model or linear term [NSIZE][nell]
  )
{
  if (0 == use_linear_ps) {
    C_gs_tomo_limber_nl_lin_nointerp_ells(ells, nell, NSIZE, out, NULL);
  }
  else {
    C_gs_tomo_limber_nl_lin_nointerp_ells(ells, nell, NSIZE, NULL, out);
  }
}

// ---------------------------------------------------------------------------
// Batch galaxy-shear Limber C_l^gs (full model) at arbitrary multipole
// values: C_gs_tomo_limber_linpsopt_nointerp_ells with use_linear_ps = 0.
// Used by the Fourier-space data vectors (Limber case), the notebook
// wrapper C_gs_tomo_limber_cpp, and C_gs_tomo_limber_nointerp_batch.
//
// Parameters:
//   ells  - multipole values, length nell (need not be integers)
//   nell  - number of multipole values
//   NSIZE - number of ggl power spectra (= tomo.ggl_Npowerspectra)
//   out   - output [NSIZE][nell], indexed out[nz][i]
//
// Returns:
//   nothing; the result is written into out
// ---------------------------------------------------------------------------
void C_gs_tomo_limber_nointerp_ells(
    const double* ells,  // array of multipole values (length nell)
    const int nell,      // number of multipole values
    const int NSIZE,     // number of ggl power spectra
    double** out         // Limber C_l^gs, full model [NSIZE][nell]
  )
{
  C_gs_tomo_limber_linpsopt_nointerp_ells(ells, nell, NSIZE, 0, out);
}

// ---------------------------------------------------------------------------
// Batch galaxy-shear Limber C_l at the integer multipoles l = lmin..lmax-1,
// written at their own index: Cl[nz][l]. Thin wrapper around
// C_gs_tomo_limber_nointerp_ells.
//
// Example: w_gammat_tomo calls it with lmin = 1 and lmax = limits.LMIN_tab
// for the multipoles below the interpolation table; Cl[nz][0] is left
// untouched.
//
// Parameters:
//   lmin  - first multipole (inclusive)
//   lmax  - last multipole (exclusive)
//   NSIZE - number of ggl power spectra (= tomo.ggl_Npowerspectra)
//   Cl    - output [NSIZE][>= lmax], indexed Cl[nz][l]
//
// Returns:
//   nothing; the result is written into Cl
// ---------------------------------------------------------------------------
void C_gs_tomo_limber_nointerp_batch(
    const int lmin,  // first multipole (inclusive)
    const int lmax,  // last multipole (exclusive)
    const int NSIZE, // number of lens-source spectra
    double** Cl      // output spectra [NSIZE][lmax]
  )
{
  const int nell = lmax - lmin;
  if (nell <= 0) {
    log_fatal("lmax = %d <= lmin = %d", lmax, lmin);
    exit(1);
  }
  double* lx = (double*) malloc1d(nell);
  for (int i=0; i<nell; i++) {
    lx[i] = (double)(lmin + i);
  }

  double** tmp = (double**) malloc2d(NSIZE, nell);

  C_gs_tomo_limber_nointerp_ells(lx, nell, NSIZE, tmp);

  for (int k = 0; k < NSIZE; k++) {
    for (int i = 0; i < nell; i++) {
      Cl[k][lmin+i] = tmp[k][i];
    }
  }

  free(tmp);
  free(lx);
}

// ---------------------------------------------------------------------------
// Shared state between C_gs_tomo_limber (which builds the interpolation table)
// and C_gs_tomo_limber_fill (which reads it to fill Cl arrays at ~100k ell
// values for real-space correlation functions). Why a struct and a batch
// reader: the comment of the ss_ struct.
//
//   tab     - pointer to the cached table[ggl_Npowerspectra][nell]
//             (owned by C_gs_tomo_limber's static)
//   grid.log_min  - log(l_min) of the interpolation grid
//   grid.log_max  - log(l_max) of the interpolation grid
//   grid.spacing  - uniform spacing in log(l), equal to
//                   (grid.log_max - grid.log_min) / (nell - 1)
//   nell    - number of grid points in the interpolation table
// ---------------------------------------------------------------------------
static struct {
  double** tab;    // table[ggl_Npowerspectra][nell]
  cosmo2d_log_grid grid;   // log(l_min), log(l_max), spacing in log(l)
  int nell;        // grid points of the table
} gs_ = {0};

// ---------------------------------------------------------------------------
// Galaxy-shear angular power spectrum C_l^gs with interpolation.
//
// On first call (or when cosmology/nuisance parameters change), builds a
// log-spaced interpolation table covering l = LMIN_tab..LMAX
// (Ntable.N_ell[NODES_DENSE] points) using C_gs_tomo_limber_work with
// per-lens-bin cosmo_nodes and precomputed ell prefactors, then caches
// it for subsequent lookups.
// Returns the interpolated value at the requested l via interpol1d.
//
// When Ntable.N_ell[NODES_COARSE] is active, the exact quadrature instead
// runs on the internal coarse grid and the house cubic spline
// upsamples onto the unchanged N_ell nodes (the strategy block inside
// explains why this wins; the coarse grid is the one of
// C_ss_tomo_limber).
//
// The table travels to C_gs_tomo_limber_fill through the gs_ struct
// above (why: the comment of the ss_ struct).
//
// Only lens-source pairs with redshift overlap contribute (test_zoverlap).
//
// Cache invalidation:
//   - allocations, grid limits, Gauss-Legendre rule (ladder order times
//     Ntable.integration_accuracy_gs) and ell arrays: the table is NULL,
//     Ntable.random or the pair count tomo.ggl_Npowerspectra changes;
//
//   - values: cosmology.random, nuisance.random_photoz_shear,
//     nuisance.random_photoz_clustering, nuisance.random_ia,
//     redshift.random_shear, redshift.random_clustering,
//     Ntable.random, nuisance.random_galaxy_bias, include_HOD_GX,
//     include_halo_IA, nuisance.random_ia_halo,
//     tomo.ggl_Npowerspectra and tomo.random_ggl (the lens-source pair
//     behind each row).
//
// Parameters:
//   l  - multipole moment (continuous; outside the grid the lookup warns
//        and extrapolates)
//   ni - lens redshift bin
//   nj - source redshift bin
//
// Returns:
//   C_l^gs of the (ni, nj) pair; 0 for a pair excluded by test_zoverlap
// ---------------------------------------------------------------------------
double C_gs_tomo_limber(
    const double l,   // multipole moment (continuous, interpolated)
    const int ni,     // lens redshift bin
    const int nj      // source redshift bin
  )
{
  if (redshift.clustering_nbin <= 0 ||
      redshift.clustering_nbin > MAX_SIZE_ARRAYS ||
      redshift.shear_nbin <= 0 || redshift.shear_nbin > MAX_SIZE_ARRAYS) {
    log_fatal("The gs spectrum requires lens and source bins");
    exit(1);
  }
  static uint64_t cache[MAX_SIZE_ARRAYS];
  static int cached_hm[4] = {-1, -1, -1, -1};
  static double** table = NULL;
  static int nell;
  static cosmo2d_log_grid grid;
  static gsl_integration_glfixed_table* w = NULL;
  static double* lx = NULL;
  static double* ell_pf_mag = NULL;
  static double* ell_pf_shear = NULL;
  static int ncoarse = 0;  // active internal coarse grid size (0 = off)
  static double dlnc = 0.; // coarse grid spacing in ln(ell)
  static double* lxc = NULL;   // coarse ell nodes
  // coarse ell prefactors (as ell_pf_mag/ell_pf_shear)
  static double* coarse_pf_mag = NULL;
  static double* coarse_pf_shear = NULL;
  static int* coarse_idx = NULL;     // fine node -> coarse interval (uniform
  static double* coarse_offset = NULL;  //   grids: precomputed, no search)
  static double** coarse_tab = NULL; // coarse C_ell values
  static double** coarse_curv = NULL; // natural-cubic-spline c coefficients
  // the k window serves the Fourier scale cuts only; this cached table
  // feeds every real-space gamma_t and must never store windowed spectra
  if (1 == gg_kwin.active) {
    log_fatal("%s: the k window is on (Fourier scale cuts only)", __func__);
    exit(1);
  }

  // one row per ggl pair: cache[11] holds the pair count of the tables
  if (NULL == table ||
      fdiff2(cache[6], Ntable.random) ||
      cache[11] != (uint64_t) tomo.ggl_Npowerspectra) {
    nell   = Ntable.N_ell[NODES_DENSE];
    grid.log_min = log(fmax(limits.LMIN_tab, 1.0));
    grid.log_max = log(Ntable.LMAX + 1);
    grid.spacing = (grid.log_max - grid.log_min) / ((double) nell - 1.0);

    if (NULL != table) {
      free(table);
    }
    table = (double**) malloc2d(tomo.ggl_Npowerspectra, nell);
    zero2d(table, tomo.ggl_Npowerspectra, nell);

    gs_.tab    = table;
    gs_.grid.log_min = grid.log_min;
    gs_.grid.log_max = grid.log_max;
    gs_.grid.spacing = grid.spacing;
    gs_.nell   = nell;

    // the gs rule: ladder order times integration_accuracy_gs, up to two
    // panels per lens bin (create_cosmo_nodes_lens)
    const int hdi_level = abs(Ntable.high_def_integration);
    const int gl_order = gs_gl_order(hdi_level);
    if (NULL != w) {
      gsl_integration_glfixed_table_free(w);
    }
    w = malloc_gslint_glfixed_scaled(gl_order, Ntable.integration_accuracy_gs,
        2, "integration_accuracy_gs");

    if (NULL != lx) {
      free(lx);
    }
    lx = (double*) malloc1d(nell);
    if (NULL != ell_pf_mag) {
      free(ell_pf_mag);
    }
    ell_pf_mag = (double*) malloc1d(nell);
    if (NULL != ell_pf_shear) {
      free(ell_pf_shear);
    }
    ell_pf_shear = (double*) malloc1d(nell);

    // Curved-sky (extended Limber) ell prefactors, tabulated per node
    // (1812.05995 eqs 74-79). The Limber kernel is evaluated at
    // k = (l + 1/2)/chi, and each projected field carries the
    // prefactor of its spin:
    //
    //   ell_pf_mag  = l(l+1)/(l+1/2)^2                  magnification (the
    //         angular Laplacian eigenvalue l(l+1) over the flat-sky
    //         (l+1/2)^2)
    //
    //   ell_pf_shear = sqrt((l-1)l(l+1)(l+2))/(l+1/2)^2  shear (the spin-2
    //         factor sqrt((l+2)!/(l-2)!) from two covariant
    //         derivatives acting on the lensing potential)
    //
    // Both approach 1 for l >> 1 (the flat-sky limit). At l = 1 the
    // (l-1) factor makes ell_pf_shear exactly zero - a spin-2 field has no
    // l < 2 multipoles - which the (tmp > 0) guard implements without
    // taking the sqrt of a negative rounding.
    for (int i = 0; i < nell; i++) {
      lx[i] = exp(grid.log_min + i * grid.spacing);
      const double ell = lx[i] + 0.5;
      ell_pf_mag[i] = lx[i]*(lx[i]+1.)/(ell*ell);
      const double tmp = (lx[i]-1.)*lx[i]*(lx[i]+1.)*(lx[i]+2.);
      ell_pf_shear[i] = (tmp > 0) ? sqrt(tmp)/(ell*ell) : 0.0;
    }

    // Coarse-grid workspace: the pieces of C_ss_tomo_limber, allocated
    // here in the Ntable rebuild block (the refill only fills), with one
    // coarse_tab and coarse_curv row per (lens, source) pair. gs adds
    // coarse_pf_mag and coarse_pf_shear: the curved-sky prefactors above,
    // evaluated on the coarse nodes lxc.
    if (NULL != lxc) {
      free(lxc);
      lxc = NULL;
    }
    if (NULL != coarse_pf_mag) {
      free(coarse_pf_mag);
      coarse_pf_mag = NULL;
    }
    if (NULL != coarse_pf_shear) {
      free(coarse_pf_shear);
      coarse_pf_shear = NULL;
    }

    if (NULL != coarse_idx) {
      free(coarse_idx);
      coarse_idx = NULL;
    }
    if (NULL != coarse_offset) {
      free(coarse_offset);
      coarse_offset = NULL;
    }
    if (NULL != coarse_tab) {
      free(coarse_tab);
      coarse_tab = NULL;
    }
    if (NULL != coarse_curv) {
      free(coarse_curv);
      coarse_curv = NULL;
    }

    // size the coarse grid (0 = off), then its nodes, their prefactors
    // and the fine-to-coarse map
    const int nc = Ntable.N_ell[NODES_COARSE];
    ncoarse = (nc > 3 && nc < nell) ? nc : 0;
    if (ncoarse > 0) {
      dlnc = (grid.log_max - grid.log_min) / ((double) ncoarse - 1.0);
      lxc  = (double*) malloc1d(ncoarse);
      coarse_pf_mag  = (double*) malloc1d(ncoarse);
      coarse_pf_shear = (double*) malloc1d(ncoarse);
      for (int i=0; i<ncoarse; i++) {
        lxc[i] = exp(grid.log_min + i*dlnc);
        const double ell = lxc[i] + 0.5;
        coarse_pf_mag[i] = lxc[i]*(lxc[i]+1.)/(ell*ell);
        const double tmp = (lxc[i]-1.)*lxc[i]*(lxc[i]+1.)*(lxc[i]+2.);
        coarse_pf_shear[i] = (tmp > 0) ? sqrt(tmp)/(ell*ell) : 0.0;
      }
      coarse_idx = (int*) malloc(sizeof(int) * nell);
      if (NULL == coarse_idx) {
        log_fatal("coarse multipole index allocation failed");
        exit(1);
      }
      coarse_offset = (double*) malloc1d(nell);
      for (int i=0; i<nell; i++) {
        // fine node i -> coarse interval j and its ln(ell) offset; the
        // map and the clamp to j <= ncoarse - 2 are explained at the same
        // loop in C_ss_tomo_limber
        const double r = (double) i * grid.spacing / dlnc;
        int j = (int) r;
        if (j > ncoarse - 2) {
          j = ncoarse - 2;
        }
        coarse_idx[i] = j;
        coarse_offset[i] = (r - j) * dlnc; // offset from node j, in ln(ell)
      }
      coarse_tab = (double**) malloc2d(tomo.ggl_Npowerspectra, ncoarse);
      coarse_curv = (double**) malloc2d(tomo.ggl_Npowerspectra, ncoarse);
    }
  }

  if (fdiff2(cache[0], cosmology.random) ||
      fdiff2(cache[1], nuisance.random_photoz_shear) ||
      fdiff2(cache[2], nuisance.random_photoz_clustering) ||
      fdiff2(cache[3], nuisance.random_ia) ||
      fdiff2(cache[4], redshift.random_shear) ||
      fdiff2(cache[5], redshift.random_clustering) ||
      fdiff2(cache[6], Ntable.random) ||
      fdiff2(cache[7], nuisance.random_galaxy_bias) ||
      fdiff2(cache[8], (uint64_t) include_HOD_GX) ||
      fdiff2(cache[9], (uint64_t) include_halo_IA) ||
      fdiff2(cache[10], nuisance.random_ia_halo) ||
      cache[11] != (uint64_t) tomo.ggl_Npowerspectra ||
      // the (lens, source) pair behind each table row: a new pair
      // list of the same length moves every row
      fdiff2(cache[12], tomo.random_ggl) ||
      0 != memcmp(cached_hm, like.halo_model, sizeof cached_hm))
  {
    // per-lens-bin nodes, split with magnification (create_cosmo_nodes_lens)
    cosmo_nodes cn_all[redshift.clustering_nbin];
    for (int zl = 0; zl < redshift.clustering_nbin; zl++) {
      cn_all[zl] = create_cosmo_nodes_lens(zl, w);
    }

    if (ncoarse > 0) {
      // ---------------------------------------------------------------
      // The internal coarse grid: the strategy of C_ss_tomo_limber
      // (exact quadratures on ncoarse nodes, a cubic spline upsampled
      // onto the unchanged dense table that w_gammat_tomo reads through
      // the gs_ struct). It is safe because C_gs is smooth in ln(ell);
      // C_gg keeps the exact grid - its BAO wiggles would be
      // undersampled (see its header).
      // ---------------------------------------------------------------
      zero2d(coarse_tab, tomo.ggl_Npowerspectra, ncoarse);

      C_gs_tomo_limber_work(cn_all, lxc, coarse_pf_mag, coarse_pf_shear,
          ncoarse, coarse_tab, NULL);

      const double coarse_step = dlnc;
      const double inv_coarse_step = 1.0/dlnc;
      #pragma omp parallel for schedule(static)
      for (int nz=0; nz<tomo.ggl_Npowerspectra; nz++) {
        spline_coeffs_uniform(coarse_tab[nz], ncoarse, coarse_step,
            coarse_curv[nz]);
      }
      // Upsampling: the cubic S(x_j + dx) = y_j + b dx + c_j dx^2 + d dx^3
      // of the house spline in Horner form, with b and d derived in
      // C_ss_tomo_limber, at each fine node's precomputed interval j and
      // offset dx (coarse_idx, coarse_offset).
      #pragma omp parallel for collapse(2) schedule(static)
      for (int nz=0; nz<tomo.ggl_Npowerspectra; nz++) {
        for (int i=0; i<nell; i++) {
          const double* restrict y = coarse_tab[nz];
          const double* restrict cc = coarse_curv[nz];
          const int j = coarse_idx[i];
          const double b = (y[j+1] - y[j])*inv_coarse_step
                           - coarse_step*(cc[j+1] + 2.0*cc[j])/3.0;
          const double d = (cc[j+1] - cc[j])/(3.0*coarse_step);
          table[nz][i] = y[j] + coarse_offset[i]*(b
              + coarse_offset[i]*(cc[j] + coarse_offset[i]*d));
        }
      }
    }
    else {
      C_gs_tomo_limber_work(cn_all, lx, ell_pf_mag, ell_pf_shear, nell,
          table, NULL);
    }

    for (int zl = 0; zl < redshift.clustering_nbin; zl++) {
      free_cosmo_nodes(&cn_all[zl]);
    }

    cache[0] = cosmology.random;
    cache[1] = nuisance.random_photoz_shear;
    cache[2] = nuisance.random_photoz_clustering;
    cache[3] = nuisance.random_ia;
    cache[4] = redshift.random_shear;
    cache[5] = redshift.random_clustering;
    cache[6] = Ntable.random;
    cache[7] = nuisance.random_galaxy_bias;
    cache[8] = (uint64_t) include_HOD_GX;
    cache[9] = (uint64_t) include_halo_IA;
    cache[10] = nuisance.random_ia_halo;
    cache[11] = (uint64_t) tomo.ggl_Npowerspectra;
    cache[12] = tomo.random_ggl;
    memcpy(cached_hm, like.halo_model, sizeof cached_hm);
  }

  if (ni < 0 || ni > redshift.clustering_nbin - 1 ||
      nj < 0 || nj > redshift.shear_nbin - 1) {
    log_fatal("error in selecting bin number (ni, nj) = [%d,%d]", ni, nj);
    exit(1);
  }
  double res = 0.0;
  if (test_zoverlap(ni, nj)) {
    const double lnl = log(l);
    if (lnl < grid.log_min) {
      log_warn(
          "l = %e < lmin = %e. Extrapolation adopted", l, exp(grid.log_min));
    }
    if (lnl > grid.log_max) {
      log_warn(
          "l = %e > lmax = %e. Extrapolation adopted", l, exp(grid.log_max));
    }
    const int q = N_ggl(ni, nj);
    if (q < 0 || q > tomo.ggl_Npowerspectra - 1) {
      log_fatal("internal logic error in selecting bin number");
      exit(1);
    }
    res = interpol1d(
        table[q], nell, grid.log_min, grid.log_max, grid.spacing, lnl);
  }
  return res;
}

// ---------------------------------------------------------------------------
// Fast batch interpolation of the galaxy-shear C_l table at integer multipoles.
//
// Called by w_gammat_tomo to fill ~100k ell values for the Hankel transform
// C_l -> gamma_t(theta). Uses limber_fill_interp which processes 4 ells per
// iteration via AVX2 gather instructions (i32gather_pd).
//
// Requires C_gs_tomo_limber to have been called first to populate gs_.tab.
//
// Returns:
//   nothing; the interpolated C_l are written into out at indices
//   lmin..lmax-1
// ---------------------------------------------------------------------------
void C_gs_tomo_limber_fill(
    const int nz, // tomographic pair index (0..ggl_Npowerspectra-1)
    const int lmin,                  // first multipole to fill (inclusive)
    const int lmax,                  // last multipole to fill (exclusive)
    const double* restrict ln_ell,   // precomputed log(l) array, indexed by l
    double* restrict out             // output C_l array, indexed by l
  )
{
  const double* tab[1] = { gs_.tab[nz] };
  double* dst[1] = { out };
  limber_fill_interp(1, tab, dst, lmin, lmax, ln_ell,
                     gs_.grid.log_min, 1.0/gs_.grid.spacing, gs_.nell);
}

// ---------------------------------------------------------------------------
// GG = GALAXY CLUSTERING
// ---------------------------------------------------------------------------
// GG keeps one auto-correlation per lens bin. SS keeps one spectrum
// per distinct source pair, and GS keeps the overlapping lens-source
// pairs. All three reuse cosmo_nodes, precomputed radial weights and
// kernels, and SIMD quadrature.
//
// The vectorized _fill functions (C_gg_tomo_limber_fill, etc.) are used
// for the real-space Hankel transforms, sharing limber_fill_interp with
// the SS and GS probes.
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Single-ell galaxy clustering C_l with the linear-spectrum switch: a point
// diagnostic on the batch engine.
//
// The C_ss_tomo_limber_nointerp pattern: one
// C_gg_tomo_limber_linpsopt_nointerp_ells call at a single multipole, so
// it pays the whole-tomography batch cost per call. Never loop this over
// (l, ni): call the batch once and index the result instead.
//
// Notebooks evaluate single points here, and validation scripts compare
// the two use_linear_ps contents at one multipole. The non-Limber
// C_cl_tomo (nonlimber/cosmo2D_nonlimber_fkem.c) backfills from the
// batch, not from this wrapper.
//
//                   vector carries clustering auto spectra only)
//   use_linear_ps - 1: separable linear spectrum
//                   (D(a)/D(a_piv))^2 P_lin(k, a_piv) per lens bin, no
//                   one-loop bias (the linear term C_cl_tomo subtracts);
//                   0: the full model
//
// Returns:
//   C_l^gg of lens bin ni with the selected power-spectrum content
// ---------------------------------------------------------------------------
// A single call evaluates all bins. Use the batch routine for a grid.
double C_gg_tomo_limber_linpsopt_nointerp(
    const double l,          // multipole moment
    const int ni,            // lens redshift bin index (0..redshift.clustering_nbin-1)
    const int nj,            // second lens redshift bin index; must equal ni (the data
    const int use_linear_ps  // 1: separable linear spectrum
  )
{
  if (ni < 0 || ni > redshift.clustering_nbin - 1 ||
      nj < 0 || nj > redshift.clustering_nbin - 1) {
    log_fatal("error in selecting bin number (ni, nj) = [%d,%d]", ni, nj);
    exit(1);
  }
  if (ni != nj) {
    log_fatal("cross-tomography (ni,nj) = (%d,%d) bins not supported", ni, nj);
    exit(1);
  }
  const int NSIZE = redshift.clustering_nbin;
  double** tmp = (double**) malloc2d(NSIZE, 1);
  const double ell = l;

  C_gg_tomo_limber_linpsopt_nointerp_ells(&ell, 1, NSIZE, use_linear_ps, tmp);

  const double res = tmp[ni][0];
  free(tmp);
  return res;
}

// ---------------------------------------------------------------------------
// Single-ell galaxy clustering C_l using the nonlinear power spectrum.
//
// Convenience wrapper around C_gg_tomo_limber_linpsopt_nointerp with
// use_linear_ps = 0, matching the API pattern of the other probes
// (C_ss_tomo_limber_nointerp, C_gs_tomo_limber_nointerp): the same
// whole-tomography batch cost per call applies.
//
//          carries clustering auto spectra only)
//
// Returns:
//   C_l^gg of lens bin ni with the full Limber model (nonlinear P_delta,
//   one-loop bias when enabled)
// ---------------------------------------------------------------------------
// A single call evaluates all bins. Use the batch routine for a grid.
double C_gg_tomo_limber_nointerp(
    const double l, // multipole moment
    const int ni,   // lens redshift bin index (0..redshift.clustering_nbin-1)
    const int nj    // second lens redshift bin index; must equal ni (the data vector
  )
{
  return C_gg_tomo_limber_linpsopt_nointerp(l, ni, nj, 0);
}

// ---------------------------------------------------------------------------
// Batched galaxy-clustering Limber C_l^gg (auto spectra, ni = nj): the core
// of the gg batch API. Callers:
// - the interpolation table of C_gg_tomo_limber;
// - the low-ell loop of w_gg_tomo (through C_gg_tomo_limber_nointerp_batch);
// - the two Limber terms of the non-Limber C_cl_tomo
//   (nonlimber/cosmo2D_nonlimber_fkem.c);
// - the Fourier-space data vectors and the notebook wrapper
//   C_gg_tomo_limber_cpp.
//
// Computes, for every lens bin and every multipole in lx,
//
//   C_l = SUM_p wt_p * mask_p
//         * [ (WGAL*b1 + WMAG*ell_pf_mag*bmag + WRSD)^2 * PK
//             + oneloop + ct ] * (dchi/da) / fK^2
//
// over the Gauss-Legendre nodes p of the bin (cn_all[bin], cn_all[bin].npts
// of them; the count may differ between bins), with
//
//   WGAL    = W_gal(a, bin) = n_i(z) dz/dchi = n_i(z) H/H0, the radial
//             density kernel, and WMAG = W_mag the magnification kernel
//             (radial_weights.c; chi in c/H0 units)
//   ell_pf_mag = l (l+1) / (l + 1/2)^2, the magnification ell prefactor
//
//   PK      = P_delta(k, a) for table, or (D(a)/D(a_piv))^2 *
//             P_lin(k, a_piv) per lens bin for the linear term table_lin,
//             at the Limber wavenumber k = (l + 1/2)/fK
//   WRSD    = W_RSD(l + 1/2, a_0, a_1, bin), chi_0 = fK, chi_1 = (l + 3/2)/k
//             (zero unless include_RSD_GG)
//
//   oneloop = WGAL^2 * [ D^4 (b1 b2 P_d1d2 + b2^2/4 P_d2d2 + b1 bs2 P_d1s2
//             + b2 bs2/2 P_d2s2 + bs2^2/4 P_s2s2 + b1 b3 P_d1p3)
//             + 2 b1 bK k^2 PK ]   (one-loop bias on, use_linear_ps = 0)
//   ct      = alpha_2 k^2 (WGAL*b1 + WRSD) * WRSD * PL, the redshift-space
//             counterterm (has_alpha2_galaxies; alpha_2 != 0 only), with
//             PL = P_lin(k, a) in table and the separable linear spectrum
//             in table_lin; the DD outputs never carry it
//
//   mask_p  = 0 where the RSD kernel would reach beyond chi(limits.a_min)
//             (chi_1 > chi(a_min)), 1 elsewhere.
//
// With a nonzero selection coefficient A_sel (has_selection_galaxies), b1
// becomes b1 - A_sel/3 in WGAL*b1 (the DD outputs included) and WRSD
// becomes W_RSD + A_sel W_RSD_unit; the one-loop terms keep b1.
//
// The scalar C_gg_tomo_limber_linpsopt_nointerp reads one entry of one
// batch call, so scalar and batch agree exactly by construction.
//
// The functions of the node alone (W_gal, W_mag, b1, bmag, b2, bs2, b3,
// bK) are evaluated once per node, and only P(k,a), W_RSD and the one-loop
// tables once per (node, ell); the sum over nodes is a vectorized loop.
// W_RSD and P_delta dominate the cost.
//
// Memory layout (npts = npts_max, the largest node count over the bins;
// the precompute loops skip a bin's padding nodes and its sum never reads
// them):
//   WB[4][nbin][npts]        W_gal, W_mag, b1, bmag
//   WO[4][nbin][npts]        b2, bs2, b3, bK            (one-loop bias only)
//
//   KG[5]                   P_delta, W_RSD, mask, separable P_lin,
//                            P_lin(k, a); active slots each point to
//                            [nbin][width][npts]
//
//   KB[6][nbin][width][npts]  P_d1d2, P_d2d2 - 2 sigma4, P_d1s2,
//                            P_d2s2 - 4/3 sigma4, P_s2s2 - 8/9 sigma4, P_d1p3
//                            (one-loop bias only; zero outside the FPTbias
//                            k range, as in the scalar integrand); with
//                            table_dd a seventh slot, 1 inside that range
//                            and 0 outside (the DD term's sigma4 constant)
//
// Cache invalidation:
// none here - every input arrives precomputed; the
// warm-up prelude initializes the lazily-built statics of the kernel and
// power-spectrum functions single-threaded before the parallel regions.
//
// Output rows hold nell_all columns; batches reuse the same scratch space.
//
// Parameters:
//   cn_all        - quadrature nodes per lens bin [clustering_nbin]
//   lx_all            - multipole values (length nell_all)
//   ell_prefactor_all - l (l+1)/(l + 1/2)^2 per multipole
//   nell_all          - total number of multipoles
//   table         - output [clustering_nbin][total_ell], the full model
//                   (NULL: not computed)
//   table_lin     - output [clustering_nbin][total_ell], the subtraction
//                   template of the non-Limber splice (C_cl_tomo): the
//                   separable linear spectrum, no one-loop galaxy bias
//                   (NULL: not computed). Content: below.
//   table_dd      - output [clustering_nbin][total_ell], the density-density
//                   part of the full model alone (NULL: not computed).
//                   Content: below.
//   table_dd_lin  - output [clustering_nbin][total_ell], the density-density
//                   part of the linear term: W_dd against the separable
//                   linear spectrum, b1 only (NULL: not computed)
//
// table_lin follows the flags: it carries the counterterm ct when
// alpha_2 is on, and the Limber limit of the loop velocity rows when
// use_nonlinear_kaiser_GG is on (the nlk gate below). It is always
// exactly what the FFTLog term carries, so the pair cancels at high l.
//
// table_dd is W_dd = W_gal*b1 against P_delta plus the one-loop bias
// terms, with no magnification and no RSD. Its one-loop templates keep
// their low-k constants (no sigma4 subtraction), to match the low-rank
// factorization (C_gg_lowrank_decomp_work,
// nonlimber/cosmo2D_nonlimber_svd.c). So it differs from the density
// part of table by that constant (the DD branch below writes out the
// sign).
//
// Why one call can fill several: the non-Limber split needs every term
// at the same multipoles. They differ only in PK, in the one-loop
// galaxy-bias templates (which only the full and DD outputs carry; the
// enabled counterterm and velocity-loop pieces of the ledger above ride
// separate sums below) and in which kernel rows the squared weight
// keeps.
//
// The nodes, the radial weights and the RSD kernel with its mask - the
// a_chi and W_RSD lookups that dominate the cost - are computed once and
// summed once per requested output. Each output's sum is the same code
// it would be alone, so filling several at once is bitwise the separate
// calls.
//
// Why the DD outputs live here and not in a separate quadrature: the
// integrand squares the summed kernel (W_gal*b1 + W_mag*ell_pf_mag*bmag
// + W_RSD), so the rows mix - the density-density part of C_l cannot be
// read off the full output after the fact.
//
// The low-rank non-Limber split (C_cl_tomo_lowrank,
// nonlimber/cosmo2D_nonlimber_svd.c) replaces only that DD part. It must
// subtract it with the same nodes, the same mask and the same summation
// order as the full term, or the four-term combination stops cancelling
// at high l at machine precision. A caller that passes NULL for both DD
// outputs skips every DD branch and gets the plain full-plus-linear
// fill.
//
// Returns:
//   nothing; the results are written into the non-NULL outputs
// ---------------------------------------------------------------------------
static void C_gg_tomo_limber_work(
    const cosmo_nodes* cn_all,       // quadrature nodes per lens bin
    const double* lx_all,            // multipoles (length nell_all)
    const double* ell_prefactor_all, // magnification prefactor per ell
    const int nell_all,              // total number of multipoles
    double** table,                 // full C_l output (or NULL)
    double** table_lin,             // linear C_l output (or NULL)
    double** table_dd,              // DD part of the full model (or NULL)
    double** table_dd_lin           // DD part of the linear term (or NULL)
  )
{
  // -------------------------------------------------------------------------
  // HOD mode (include_HOD_GX = 1): the galaxies are the halo-model
  // occupation field, so the density weight is W_gal alone
  // (n_i(z) H/H0; no bias factor - the bias lives inside
  // the HOD spectra) and the power comes from halo_model/halo.c:
  //
  //   density-density         W_gal^2                  p_gg(k, a, zl, zl)
  //   density-magnification   2 W_gal W_mag ell_pf_mag b_mag   p_gm(k, a, zl)
  //   magnification-magnif.   (W_mag ell_pf_mag b_mag)^2       P_delta(k, a)
  //
  // The one-loop bias expansion and the RSD term have no HOD
  // counterpart; both are off in this mode. HOD C_l^gg is Limber-only,
  // so the linear term of the non-Limber split aborts: run with
  // adopt_limber_gg = 1.
  // -------------------------------------------------------------------------
  const int hod = include_HOD_GX;
  if (1 == hod && NULL != table_lin) {
    log_fatal("HOD C_l^gg is Limber-only: set adopt_limber_gg = 1");
    exit(1);
  }
  // The DD outputs exist for the low-rank non-Limber split, and the HOD
  // galaxies have no non-Limber path at all (the check above): a DD
  // request under HOD is a wiring error, not a model choice.
  if (1 == hod && (NULL != table_dd || NULL != table_dd_lin)) {
    log_fatal("HOD C_l^gg has no DD split: set nonlimber_lowrank_gg = 0");
    exit(1);
  }
  // the HOD sums carry no node mask, so the k window cannot reach them
  if (1 == hod && 1 == gg_kwin.active) {
    log_fatal("the k window of the scale cuts needs include_HOD_GX = 0");
    exit(1);
  }

  const int nbin = redshift.clustering_nbin;

  int nonlinear_bias = 0;
  if ((NULL != table || NULL != table_dd) && 0 == hod) {
    nonlinear_bias = has_b2_galaxies();
  }

  // RSD is not part of the HOD model (see the note above)
  int rsd = 0;
  if (1 == include_RSD_GG && 0 == hod) {
    rsd = 1;
  }
  // the redshift-space counterterm enters the full model and the linear
  // term, never the DD outputs (has_alpha2_galaxies)
  int alpha2 = 0;
  if (NULL != table || NULL != table_lin) {
    alpha2 = has_alpha2_galaxies();
  }
  // the nonlinear Kaiser loops enter the linear term alone, the Limber
  // limit of the non-Limber loop rows (nl_kaiser_limber)
  int nlk = 0;
  if (NULL != table_lin && 1 == rsd && 1 == use_nonlinear_kaiser_GG) {
    nlk = 1;
  }
  // the selection term enters every output (has_selection_galaxies)
  const int sel = has_selection_galaxies();

  const int active[5] = {
    NULL != table || NULL != table_dd,
    rsd,
    rsd || 1 == gg_kwin.active,
    NULL != table_lin || NULL != table_dd_lin,
    1 == alpha2 && NULL != table
  };
  int nKG = 0;
  for (int m = 0; m < 5; m++) {
    nKG += active[m];
  }
  const int nKB = (1 == nonlinear_bias) ? (NULL != table_dd ? 7 : 6) : 0;
  int npts_max;
  const int width = lens_batch_size(cn_all, nbin,
      nKG + nKB + 2*(1 == hod) + 2*(1 == nlk), nell_all, &npts_max);

  // -----------------------------------------------------------------------
  // Warm up all functions that lazily initialize internal static tables.
  // Must be called single-threaded before any parallel region touches them.
  // -----------------------------------------------------------------------
  {
    const cosmo_nodes* cn = &cn_all[0];
    const double a    = cn->data[CN_A][0];
    const double fK   = cn->data[CN_FK][0];
    const double hoverh0 = cn->data[CN_HOVERH0][0];
    const double ell  = lx_all[0] + 0.5;
    (void) W_gal(a, 0, hoverh0);
    (void) W_mag(a, fK, 0);
    (void) Pdelta(ell/fK, a);
    if (NULL != table_lin || NULL != table_dd_lin || 1 == alpha2) {
      (void) p_lin(ell/fK, a);
    }
    (void) gb1(0.1, 0);
    (void) gbmag(0.1, 0);
    if (1 == hod) {
      // halo_model/halo.c builds its (a, ln k) tables inside its own
      // OpenMP regions; trigger the builds here, before this function's
      // parallel regions (one call fills every lens bin)
      (void) p_gg(ell/fK, a, 0, 0);
      (void) p_gm(ell/fK, a, 0);
    }
    if (1 == rsd) {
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
    if (1 == nlk) {
      get_FPT_kaiser();
    }
  }

  // the largest RSD radius the distance tables cover, and the FPTbias
  // grid and sigma4 constant of the one-loop reads
  const double chi_a_min = (1 == rsd) ? chi(limits.a_min) : 0.0;
  double limbias[3] = {0.0, 0.0, 0.0};
  double s4 = 0.0;
  if (1 == nonlinear_bias) {
    limbias[0] = log(FPTbias.krange[RANGE_MIN]);
    limbias[1] = log(FPTbias.krange[RANGE_MAX]);
    limbias[2] = (limbias[1] - limbias[0])/FPTbias.N;
    s4 = FPTbias.sigma4;
  }

  // -----------------------------------------------------------------------
  // Allocate precomputed arrays (padded to npts_max)
  // -----------------------------------------------------------------------
  // Cache the first-radius density, expansion rate and growth rate per
  // quadrature node. Keep the factors separate to retain W_RSD's order of
  // multiplications, including the unit-growth selection term.
  double*** RSD0 = (1 == rsd) ? (double***) malloc3d(3, nbin, npts_max) : NULL;
  double** rsd_coeff = (1 == rsd) ? (double**) malloc2d(2, nell_all) : NULL;
  if (1 == rsd) {
    for (int ri=0; ri<nell_all; ri++) {
      const double ell = lx_all[ri] + 0.5;
      rsd_coeff[0][ri] = (1 + 8. * ell) /
          ((2. * ell + 1.) * (2. * ell + 1.));
      rsd_coeff[1][ri] = 4. / (2 * ell + 3.) *
          sqrt((2 * ell + 1.) / (2 * ell + 3.));
    }
  }
  // WB[4] holds b1 - A_sel/3 when the selection term is active.
  double*** WB  = (double***) malloc3d((1 == sel) ? 5 : 4, nbin, npts_max);
  // KG[3], the separable linear spectrum, exists only when a linear-term
  // output asked for it; KG[4], the linear spectrum P_lin(k, a) of the
  // counterterm in the full model, only when alpha_2 is on
  double**** spectra = (double****) malloc4d(nKG, nbin, width, npts_max);
  double*** KG[5];
  int slot = 0;
  for (int m = 0; m < 5; m++) {
    KG[m] = active[m] ? spectra[slot++] : NULL;
  }
  // Without RSD or a k window, the corresponding rows are constants.
  double* ZERO = (double*) malloc1d(npts_max);
  double* ONE = (double*) malloc1d(npts_max);
  for (int p = 0; p < npts_max; p++) {
    ZERO[p] = 0.0;
    ONE[p] = 1.0;
  }
  // HOD spectra at the nodes: KH[0] = p_gg(k, a, zl, zl),
  // KH[1] = p_gm(k, a, zl)
  double**** KH = NULL;
  if (1 == hod) {
    KH = (double****) malloc4d(2, nbin, width, npts_max);
  }
  double*** WO  = NULL;
  double**** KB = NULL;
  // the nonlinear Kaiser loops at every node: KN[0] = D^4 (P22_dt + A_t
  // + A_d), KN[1] = D^4 (P22_tt + 2 A_t) (nl_kaiser_limber)
  double**** KN = NULL;
  if (1 == nlk) {
    KN = (double****) malloc4d(2, nbin, width, npts_max);
  }
  if (1 == nonlinear_bias) {
    WO = (double***) malloc3d(4, nbin, npts_max);
    // slot 6, with table_dd only: 1 where the FPT tables cover k, the
    // range in which the DD term adds back the sigma4 constant
    KB = (double****) malloc4d(nKB, nbin, width, npts_max);
  }

  // FKEM pivot per lens bin, as in C_cl_tomo
  // (nonlimber/cosmo2D_nonlimber_fkem.c, see the note there);
  // COSMO2D_FKEM_PIVOT_Z0 selects the z = 0 anchor instead.
  double apivw[MAX_SIZE_ARRAYS];
  double invgf2w[MAX_SIZE_ARRAYS];
  if (NULL != table_lin || NULL != table_dd_lin) {
    for (int i=0; i<nbin; i++) {
#ifdef COSMO2D_FKEM_PIVOT_Z0
      apivw[i] = 1.0;
#else
      apivw[i] = 1.0/(1.0 + zmean(i));
#endif
      const double gfp = growfac(apivw[i]);
      invgf2w[i] = 1.0/(gfp*gfp);
    }
  }

  // per-thread scratch of the batched P reads (Pdelta_at_a: one call per
  // node, the z half of the table read once per node instead of once per
  // multipole): KPN[2t] = the node's Limber wavenumbers, KPN[2t+1] = P
  double* logell = limber_log_ell(lx_all, nell_all);
  double** KPN = (double**) malloc2d(2*omp_get_max_threads(), width);
  #pragma omp parallel
  {
    // -----------------------------------------------------------------------
    // Precompute: lens weights and galaxy biases
    // -----------------------------------------------------------------------
    #pragma omp for collapse(2) schedule(static)
    for (int zl=0; zl<nbin; zl++) {
      for (int p=0; p<npts_max; p++) {
        const cosmo_nodes* cn = &cn_all[zl];
        if (p >= cn->npts) {
          continue; // padding node: bin zl has fewer nodes
        }
        const double a = cn->data[CN_A][p];
        const double z = 1.0/a - 1.0;
        WB[0][zl][p] = W_gal(a, zl, cn->data[CN_HOVERH0][p]);
        WB[1][zl][p] = W_mag(a, cn->data[CN_FK][p], zl);
        WB[2][zl][p] = gb1(z, zl);
        WB[3][zl][p] = gbmag(z, zl);
        // The second radius exceeds the first. A first radius beyond
        // the reach mask can never be used, even at the highest ell.
        if (1 == rsd && cn->data[CN_FK][p] <= chi_a_min) {
          const double a0 = a_chi(cn->data[CN_FK][p]);
          RSD0[0][zl][p] = nz_lens_photoz(1. / a0 - 1., zl);
          RSD0[1][zl][p] = hoverh0(a0);
          RSD0[2][zl][p] = f_rsd(a0);
        }
        if (1 == sel) {
          WB[4][zl][p] = WB[2][zl][p] - gsel(zl)/3.0;
        }
        if (1 == nonlinear_bias) {
          WO[0][zl][p] = gb2(z, zl);
          WO[1][zl][p] = gbs2(z, zl);
          WO[2][zl][p] = gb3(z, zl);
          WO[3][zl][p] = gbK(z, zl);
        }
      }
    }
  }

  // Keep the radial inputs and full-width scratch alive for this call.
  // Each batch consumes only its own columns, including the short last batch.
  for (int offset = 0; offset < nell_all; ) {
    const int nell = width < nell_all-offset ? width : nell_all-offset;
    const double* lx = lx_all + offset;
    const double* ell_prefactor = ell_prefactor_all + offset;

    #pragma omp parallel
    {
      // -----------------------------------------------------------------------
      // Precompute: P(k,a) of every node at every multipole, one batched read
      // per node (see KPN). Its own loop over (bin, node), since the fill
      // below runs over (bin, ell, node); nowait, because the two write
      // disjoint slots: a thread done here starts on the fill at once.
      // -----------------------------------------------------------------------
      #pragma omp for collapse(2) schedule(static) nowait
      for (int zl=0; zl<nbin; zl++) {
        for (int p=0; p<npts_max; p++) {
          const cosmo_nodes* cn = &cn_all[zl];
          if (p >= cn->npts) {
            continue; // padding node: bin zl has fewer nodes
          }
          double* restrict kn = KPN[2*omp_get_thread_num()];
          double* restrict pn = KPN[2*omp_get_thread_num() + 1];
          for (int i=0; i<nell; i++) {
            kn[i] = (lx[i] + 0.5)/cn->data[CN_FK][p];
          }
          if (NULL != table || NULL != table_dd) {
            limber_power_row(cn->data[CN_A][p], kn, nell, pn,
                             logell + offset, cn->data[CN_FK][p], 0);
            for (int i=0; i<nell; i++) {
              KG[0][zl][i][p] = pn[i];
            }
          }
          if (NULL != table_lin || NULL != table_dd_lin) {
            // Linear term: the separable spectrum of the FFTLog term of
            // C_cl_tomo, (D(a)/D(a_piv))^2 * P_lin(k, a_piv) anchored per
            // lens bin, never p_lin(k,a): only an identical separable
            // form on both sides lets the FFTLog/Limber pair cancel at
            // high l.
            //
            // CAMB's growth is scale dependent (massive neutrinos); the
            // scale-dependent part lives in the Limber P_delta term,
            // where the FKEM split puts it.
            const double gf = cn->data[CN_GROWFAC][p];
            limber_power_row(apivw[zl], kn, nell, pn,
                             logell + offset, cn->data[CN_FK][p], 1);
            for (int i=0; i<nell; i++) {
              KG[3][zl][i][p] = gf*gf*invgf2w[zl]*pn[i];
            }
          }
          if (1 == alpha2 && NULL != table) {
            // the counterterm multiplies the linear spectrum at the node's
            // own scale factor, P_lin(k, a), in the full model
            limber_power_row(cn->data[CN_A][p], kn, nell, pn,
                             logell + offset, cn->data[CN_FK][p], 1);
            for (int i=0; i<nell; i++) {
              KG[4][zl][i][p] = pn[i];
            }
          }
        }
      }
      // -----------------------------------------------------------------------
      // Precompute: RSD kernel and its support, one-loop kernels
      //
      // schedule(dynamic): the iterations cost very different amounts - a
      // padding node returns at once, a node the RSD mask drops skips
      // a_chi and W_RSD, a full node pays for all of them. A static split
      // leaves threads idle at this loop's barrier, and one thread
      // preempted by another process stalls the whole team.
      //
      // Each iteration writes only its own (bin, ell, node) slots, so the
      // order the chunks run in cannot change a bit of the result. A chunk
      // of 128 iterations keeps the cost of taking it from the shared
      // counter small against its work.
      // -----------------------------------------------------------------------
      #pragma omp for collapse(3) schedule(dynamic, 128)
      for (int zl=0; zl<nbin; zl++) {
        for (int i=0; i<nell; i++) {
          for (int p=0; p<npts_max; p++) {
            const cosmo_nodes* cn = &cn_all[zl];
            if (p >= cn->npts) {
              continue; // padding node: bin zl has fewer nodes
            }
            const double a   = cn->data[CN_A][p];
            const double fK  = cn->data[CN_FK][p];
            const double ell = lx[i] + 0.5;
            const double k   = ell/fK;
            if (active[1]) {
              KG[1][zl][i][p] = 0.0;
            }
            if (active[2]) {
              KG[2][zl][i][p] = 1.0;
            }
            if (1 == hod) {
              KH[0][zl][i][p] = p_gg(k, a, zl, zl);
              KH[1][zl][i][p] = p_gm(k, a, zl);
            }
            if (1 == rsd) {
              // two-radius sampling: see the W_RSD note in
              // C_gs_tomo_limber_work. The mask: the distance tables
              // cover a >= limits.a_min, i.e. chi <= chi(a_min); a node
              // whose second radius chi_1 reaches beyond that cannot be
              // converted by a_chi, so the whole node is masked to zero
              // instead of extrapolated.
              const double chi_1 = (ell + 1.0)/k;
              if (chi_1 > chi_a_min) {
                KG[2][zl][i][p] = 0.0;
              }
              else {
                const double a_1 = a_chi(chi_1);
                const double nz1 = nz_lens_photoz(1./a_1 - 1., zl);
                const double h1 = hoverh0(a_1);
                const double f1 = f_rsd(a_1);
                const double c0 = rsd_coeff[0][offset+i];
                const double c1 = rsd_coeff[1][offset+i];
                double w = c0*RSD0[0][zl][p]*RSD0[1][zl][p]*RSD0[2][zl][p];
                w -= c1*nz1*h1*f1;
                KG[1][zl][i][p] = w;
                if (1 == sel) {
                  // W_RSD_unit uses the same two nz and H values, without f.
                  double u = c0*RSD0[0][zl][p]*RSD0[1][zl][p];
                  u -= c1*nz1*h1;
                  KG[1][zl][i][p] += gsel(zl)*u;
                }
              }
            }
            if (1 == gg_kwin.active) {
              // the k window rides the node mask, which every non-HOD sum
              // below multiplies: the node threshold k_max/D(a), or the
              // bin's own inside a non-Limber core (gg_kwin, structs.h)
              const double K = (1 == gg_kwin.per_bin) ?
                               gg_kwin.Kbin[zl] :
                               gg_kwin.kmax/cn->data[CN_GROWFAC][p];
              KG[2][zl][i][p] *= gg_kwin_pass(k, K);
            }
            if (1 == nlk) {
              nl_kaiser_limber(k, cn->data[CN_GROWFAC][p],
                               &KN[0][zl][i][p], &KN[1][zl][i][p]);
            }
            if (1 == nonlinear_bias) {
              const double lnk = log(k);
              const int in = (lnk >= limbias[0] && lnk <= limbias[1]);
              const double* lb = limbias;
              const int N = FPTbias.N;
              // sigma4 subtractions: the quadratic-operator spectra tend
              // to constants as k -> 0 (two Wick contractions of two
              // P_lin factors; each s^2 leg contributes the k -> 0 limit
              // of the tidal kernel, S2(q, -q) = 2/3):
              //   P_d2d2 -> 2*sigma4
              //   P_d2s2 -> (2/3)*2*sigma4  = 4/3*sigma4
              //   P_s2s2 -> (2/3)^2*2*sigma4 = 8/9*sigma4
              //
              // with sigma4 = P_d2d2(k_min)/2 (pt_cfastpt.c). Subtracting
              // exactly these limits renormalizes the operators so every
              // one-loop correlator vanishes at large scales instead of
              // adding a constant, shot-noise-like power.
              //
              // These reads use interpol1d, where C_ss and C_gs use the
              // inline LERP with the top-of-table clamp. Inside the gated
              // range the two agree except in the top cell,
              // r = (lnk - lb[0])/lb[2] in [N - 1, N]: there interpol1d
              // returns tab[N - 1] and the clamp tab[N - 2]. Switching one
              // read to the other changes that spectrum in the top cell.
              KB[0][zl][i][p] = in ?
                interpol1d(FPTbias.tab[FPTBIAS_D1D2], N,
                           lb[0], lb[1], lb[2], lnk) : 0.0;
              KB[1][zl][i][p] = in ?
                interpol1d(FPTbias.tab[FPTBIAS_D2D2], N,
                           lb[0], lb[1], lb[2], lnk) - 2.*s4 : 0.0;
              KB[2][zl][i][p] = in ?
                interpol1d(FPTbias.tab[FPTBIAS_D1S2], N,
                           lb[0], lb[1], lb[2], lnk) : 0.0;
              KB[3][zl][i][p] = in ?
                interpol1d(FPTbias.tab[FPTBIAS_D2S2], N,
                           lb[0], lb[1], lb[2], lnk) - 4./3.*s4 : 0.0;
              KB[4][zl][i][p] = in ?
                interpol1d(FPTbias.tab[FPTBIAS_S2S2], N,
                           lb[0], lb[1], lb[2], lnk) - 8./9.*s4 : 0.0;
              KB[5][zl][i][p] = in ?
                interpol1d(FPTbias.tab[FPTBIAS_D1P3], N,
                           lb[0], lb[1], lb[2], lnk) : 0.0;

              // slot 6: the FPT range flag of the DD term (see the header)
              if (NULL != table_dd) {
                KB[6][zl][i][p] = in ? 1.0 : 0.0;
              }
            }
          }
        }
      }
    }

    // -----------------------------------------------------------------------
    // Main integration loop. Row pointers are hoisted so the inner index
    // walks contiguous rows; restrict promises no aliasing (no reload
    // checks).
    // -----------------------------------------------------------------------
    #pragma omp parallel for collapse(2) schedule(static)
    for (int zl=0; zl<nbin; zl++) {
      for (int i=0; i<nell; i++) {
        const cosmo_nodes* cn = &cn_all[zl];
        const int npts = cn->npts; // the nodes of bin zl
        const double ell = lx[i] + 0.5;
        const double ell_pf_mag  = ell_prefactor[i];

        const double* restrict fK     = cn->data[CN_FK];
        const double* restrict dchida = cn->data[CN_DCHIDA];
        const double* restrict wt     = cn->data[CN_WT];
        const double* restrict WGAL   = WB[0][zl];
        const double* restrict WMAG   = WB[1][zl];
        const double* restrict b1     = WB[2][zl];
        const double* restrict bmag   = WB[3][zl];
        const double* restrict WRSD   = active[1] ? KG[1][zl][i] : ZERO;
        const double* restrict mask   = active[2] ? KG[2][zl][i] : ONE;
        // the density coefficient of the linear rows: b1 - A_sel/3 with the
        // selection term on, b1 itself otherwise (the one-loop terms keep
        // b1 either way)
        const double* restrict b1_eff    = (1 == sel) ? WB[4][zl] : WB[2][zl];

        // The four outputs:
        // - out_idx = 0: the full model into table (PK = P_delta);
        // - out_idx = 1: the linear term into table_lin (PK = the separable
        //   P_lin; no HOD and no one-loop galaxy bias, so its base is the
        //   plain sum - the enabled counterterm and velocity-loop additions
        //   follow in their own sums below);
        //
        // - out_idx = 2: the DD part of the full model into table_dd
        //   (PK = P_delta, kernel W_gal*b1 alone, one-loop terms kept);
        // - out_idx = 3: the DD part of the linear term into table_dd_lin
        //   (PK = the separable P_lin, kernel W_gal*b1 alone).
        //
        // The DD sums keep the RSD reach mask of the full sums. The pair
        // (full - DD) must recover the magnification and RSD rows plus the
        // intended density residual (the constant of the DD branch below)
        // and nothing else, so both sides drop the same masked nodes.
        double** outputs[4] = {table, table_lin, table_dd, table_dd_lin};
        for (int out_idx=0; out_idx<4; out_idx++) {
          double** out = outputs[out_idx];
          if (NULL == out) {
            continue;
          }
          const double* restrict PK =
              (0 == out_idx || 2 == out_idx) ? KG[0][zl][i] : KG[3][zl][i];

          double sum = 0.0;
          if (0 == out_idx && 1 == hod) {
            // PHYSICAL DERIVATION & LOGIC FLOW
            // 1. galaxy density weight  W_d = W_gal    (no bias factor)
            // 2. magnification weight   W_m = W_mag ell_prefactor b_mag
            // 3. Limber sum over the nodes p:
            //    C_l^gg += [W_d^2 p_gg + 2 W_d W_m p_gm + W_m^2 P_delta]
            //              (dchi/da) w_p / f_K^2
            const double* restrict PGG = KH[0][zl][i];
            const double* restrict PGM = KH[1][zl][i];
            #pragma omp simd reduction(+:sum)
            for (int p=0; p<npts; p++) {
              const double Wd = WGAL[p];
              const double Wm = WMAG[p]*ell_pf_mag*bmag[p];
              const double P2 = Wd*Wd*PGG[p] + 2.0*Wd*Wm*PGM[p] + Wm*Wm*PK[p];
              sum += (P2*dchida[p]/(fK[p]*fK[p]))*wt[p];
            }
          }
          else if (0 == out_idx && 1 == nonlinear_bias) {
            const double* restrict growfac = cn->data[CN_GROWFAC];
            const double* restrict b2   = WO[0][zl];
            const double* restrict bs2  = WO[1][zl];
            const double* restrict b3   = WO[2][zl];
            const double* restrict bk   = WO[3][zl];
            const double* restrict d1d2 = KB[0][zl][i];
            const double* restrict d2d2 = KB[1][zl][i];
            const double* restrict d1s2 = KB[2][zl][i];
            const double* restrict d2s2 = KB[3][zl][i];
            const double* restrict s2s2 = KB[4][zl][i];
            const double* restrict d1p3 = KB[5][zl][i];
            // One-loop coefficients from squaring
            //   delta_g = b1 d + (b2/2) d^2 + (bs2/2) s^2 + (b3/2) psi3:
            // operator autos get (1/2)^2 = 1/4, the b2-bs2 cross gets
            // 2*(1/2)*(1/2) = 1/2, operator-b1 crosses get 2*(1/2) = 1.
            #pragma omp simd reduction(+:sum)
            for (int p=0; p<npts; p++) {
              const double W = WGAL[p]*b1_eff[p]
                  + WMAG[p]*ell_pf_mag*bmag[p] + WRSD[p];
              const double k = ell/fK[p];
              const double g4 = growfac[p]*growfac[p]*growfac[p]*growfac[p];
              const double oneloop = (WGAL[p]*WGAL[p])*
                (g4*(b1[p]*b2[p]*d1d2[p] + 0.25*b2[p]*b2[p]*d2d2[p] +
                     b1[p]*bs2[p]*d1s2[p] + 0.5*b2[p]*bs2[p]*d2s2[p] +
                     0.25*bs2[p]*bs2[p]*s2s2[p] + b1[p]*b3[p]*d1p3[p]) +
                 (2*b1[p]*bk[p]*k*k*PK[p]));
              sum += mask[p]*((W*W*PK[p] + oneloop)
                  *dchida[p]/(fK[p]*fK[p]))*wt[p];
            }
          }
          else if (2 == out_idx && 1 == nonlinear_bias) {
            // The DD twin of the one-loop body above: the squared kernel
            // keeps the density row W_gal*b1 alone (no magnification, no
            // RSD), while the one-loop terms stay - they are density
            // correlators, so they belong entirely to the DD part. Same
            // mask, same node order.
            //
            // One difference: this term uses the templates without the
            // sigma4 subtractions. Only the low-rank split asks for it,
            // and it must match that split's factorization, which drops
            // the subtractions so sqrt(P_g) exists (see
            // C_gg_lowrank_decomp_work, nonlimber/cosmo2D_nonlimber_svd.c).
            //
            // The bookkeeping, with A = (sigma4/2) D^4 (b2 + 2 bs2/3)^2 >= 0
            // on the FPT k range (KB slot 6 marks it; A = 0 outside):
            //
            //   P_unsub = P_sub + A.
            //
            // The full output sums the subtracted P_sub and this DD output
            // the unsubtracted P_unsub. So C_l(full) - C_l(DD) is the
            // magnification and RSD rows minus the Limber projection of A -
            // minus, not plus, because the add-back sits here.
            //
            // The restored term is P_wn = -A: a deterministic
            // renormalization constant, not a catalogue shot-noise variance.
            // In this auto formula A >= 0; the cross-pair counterpart carries
            // one factor c = b2 + 2 bs2/3 from each bin and can take either
            // sign (C_gg_cross_tomo_limber_work).
            //
            // A constant's Limber and non-Limber projections agree for the
            // full k integral (Bessel closure), which is what lets the
            // splice restore it through its Limber terms. The IR k window
            // breaks that identity, and C_gg_kwindow_white_noise_ells
            // (nonlimber/cosmo2D_nonlimber_svd.c) repairs it.
            const double* restrict growfac = cn->data[CN_GROWFAC];
            const double* restrict b2   = WO[0][zl];
            const double* restrict bs2  = WO[1][zl];
            const double* restrict b3   = WO[2][zl];
            const double* restrict bk   = WO[3][zl];
            const double* restrict d1d2 = KB[0][zl][i];
            const double* restrict d2d2 = KB[1][zl][i];
            const double* restrict d1s2 = KB[2][zl][i];
            const double* restrict d2s2 = KB[3][zl][i];
            const double* restrict s2s2 = KB[4][zl][i];
            const double* restrict d1p3 = KB[5][zl][i];
            const double* restrict inr  = KB[6][zl][i];

            // the one-loop sum above, plus the add-back A on the FPT range
            #pragma omp simd reduction(+:sum)
            for (int p=0; p<npts; p++) {
              const double Wdd = WGAL[p]*b1_eff[p];
              const double k = ell/fK[p];
              const double g4 = growfac[p]*growfac[p]*growfac[p]*growfac[p];
              const double c2 = b2[p] + (2.0/3.0)*bs2[p];
              const double oneloop = (WGAL[p]*WGAL[p])*
                (g4*(b1[p]*b2[p]*d1d2[p] + 0.25*b2[p]*b2[p]*d2d2[p] +
                     b1[p]*bs2[p]*d1s2[p] + 0.5*b2[p]*bs2[p]*d2s2[p] +
                     0.25*bs2[p]*bs2[p]*s2s2[p] + b1[p]*b3[p]*d1p3[p] +
                     inr[p]*0.5*s4*c2*c2) +
                 (2*b1[p]*bk[p]*k*k*PK[p]));
              sum += mask[p]*
                ((Wdd*Wdd*PK[p] + oneloop)*dchida[p]/(fK[p]*fK[p]))*wt[p];
            }
          }
          else if (out_idx < 2) {
            // the full model without one-loop bias (out_idx = 0) or the
            // linear term (out_idx = 1): the squared kernel against PK
            #pragma omp simd reduction(+:sum)
            for (int p=0; p<npts; p++) {
              const double W = WGAL[p]*b1_eff[p]
                  + WMAG[p]*ell_pf_mag*bmag[p] + WRSD[p];
              sum += mask[p]*((W*W*PK[p])*dchida[p]/(fK[p]*fK[p]))*wt[p];
            }
          }
          else {
            // DD part without one-loop bias (out_idx = 2 with linear-only
            // galaxies, and always out_idx = 3): the density row alone against
            // this output's PK, under the same mask.
            #pragma omp simd reduction(+:sum)
            for (int p=0; p<npts; p++) {
              const double Wdd = WGAL[p]*b1_eff[p];
              sum += mask[p]*((Wdd*Wdd*PK[p])*dchida[p]/(fK[p]*fK[p]))*wt[p];
            }
          }
          // The redshift-space counterterm of the full model (out_idx = 0) and
          // of the linear term (out_idx = 1), see has_alpha2_galaxies: the
          // linear kernel W_gal*b1 + W_RSD times the RSD kernel, against
          // k^2 P_lin, with the bin's alpha_2 applied to the finished sum.
          // A separate sum, so the terms above keep their exact order.
          if (1 == alpha2 && out_idx < 2) {
            const double* restrict PL =
                (0 == out_idx) ? KG[4][zl][i] : KG[3][zl][i];
            double sum_ct = 0.0;
            #pragma omp simd reduction(+:sum_ct)
            for (int p=0; p<npts; p++) {
              const double k = ell/fK[p];
              const double delta1 = WGAL[p]*b1[p] + WRSD[p];
              const double ct = k*k*delta1*WRSD[p]*PL[p];
              sum_ct += mask[p]*(ct*dchida[p]/(fK[p]*fK[p]))*wt[p];
            }
            sum += galpha2(zl)*sum_ct;
          }
          // The nonlinear Kaiser loops of the linear term (out_idx = 1): the
          // density x RSD and RSD x RSD rows against the loop spectra, in a
          // separate sum so the terms above keep their exact order. The loop
          // keeps the serial node order: it has no omp simd reduction, which
          // would permit the compiler to regroup the additions.
          if (1 == nlk && 1 == out_idx) {
            const double* restrict ldt = KN[0][zl][i];
            const double* restrict ltt = KN[1][zl][i];
            double sum_nlk = 0.0;
            for (int p=0; p<npts; p++) {
              const double Wdd  = WGAL[p]*b1[p];
              const double loop = 2.0*Wdd*WRSD[p]*ldt[p] +
                                  WRSD[p]*WRSD[p]*ltt[p];
              sum_nlk += mask[p]*(loop*dchida[p]/(fK[p]*fK[p]))*wt[p];
            }
            sum += sum_nlk;
          }

          out[zl][offset + i] = sum;
        }
      }
    }

    offset += nell;
  }

  // release the work arrays
  free(WB);
  free(spectra);
  free(ZERO);
  free(ONE);
  free(logell);
  free(KPN);
  free(RSD0);
  free(rsd_coeff);
  if (NULL != WO) {
    free(WO);
  }
  if (NULL != KB) {
    free(KB);
  }
  if (NULL != KH) {
    free(KH);
  }
  if (NULL != KN) {
    free(KN);
  }
}

// ---------------------------------------------------------------------------
// Batch galaxy-clustering Limber C_l^gg (auto spectra) at arbitrary
// multipole values: the entry point of C_gg_tomo_limber_work.
//
// Builds the Gauss-Legendre nodes of each lens bin on [amin_lens,
// amax_lens], with resolution selected by Ntable.high_def_integration
// and refined by Ntable.integration_accuracy_gg.
// Magnification extends the support: those bins get a separate rule on
// the foreground (see create_cosmo_nodes_lens). Also builds the prefactor
// l (l+1)/(l + 1/2)^2, then calls C_gg_tomo_limber_work.
//
// Four outputs, each may be NULL:
//   out        - the full model (P_delta, one-loop galaxy bias);
//   out_lin    - the linear term that the non-Limber C_cl_tomo subtracts,
//                (D(a)/D(a_piv))^2 * P_lin(k, a_piv) per lens bin, b1 only;
//   out_dd     - the density-density part of the full model (kernel
//                W_gal*b1 alone, one-loop terms kept);
//   out_dd_lin - the density-density part of the linear term.
//
// With several, one pass shares the nodes, the radial weights and the RSD
// kernel between them (see C_gg_tomo_limber_work), bitwise the separate
// calls.
//
// The DD outputs exist for the low-rank non-Limber split
// (C_cl_tomo_lowrank, nonlimber/cosmo2D_nonlimber_svd.c), which replaces
// only the density-density part of the FKEM combination and must
// subtract Limber DD terms built from the same quadrature.
//
// Example: C_cl_tomo_lowrank calls it once with ells = 0, 1, ...,
// lowrank_lmax - 1 to get all four Limber terms of its split for every
// lens bin at once; C_cl_tomo (nonlimber/cosmo2D_nonlimber_fkem.c) gets
// its two through the thin wrapper below.
//
// Cache invalidation:
// the static Gauss-Legendre table w, whose size is selected by
// abs(Ntable.high_def_integration) and Ntable.integration_accuracy_gg,
// rebuilds when Ntable.random changes; the per-lens-bin cosmo_nodes are
// rebuilt on every call (they depend on the current cosmology).
//
// Parameters:
//   ells  - multipole values, length nell (need not be integers)
//   nell  - number of multipole values
//   NSIZE - number of gg power spectra; must equal redshift.clustering_nbin
//           (auto spectra only)
//   out        - output [NSIZE][nell], the full model, indexed out[nz][i]
//                (NULL: not computed)
//   out_lin    - output [NSIZE][nell], the linear term (NULL: not computed)
//   out_dd     - output [NSIZE][nell], the DD part of the full model
//                (NULL: not computed)
//   out_dd_lin - output [NSIZE][nell], the DD part of the linear term
//                (NULL: not computed)
//
// Returns:
//   nothing; the results are written into the non-NULL outputs
// ---------------------------------------------------------------------------
void C_gg_tomo_limber_nl_lin_dd_nointerp_ells(
    const double* ells,      // array of multipole values (length nell)
    const int nell,          // number of multipole values
    const int NSIZE,         // number of gg power spectra
    double** out,            // output [NSIZE][nell], full model (or NULL)
    double** out_lin,        // output [NSIZE][nell], linear term (or NULL)
    double** out_dd,         // [NSIZE][nell], DD of the full model (or NULL)
    double** out_dd_lin      // [NSIZE][nell], DD of the linear term (or NULL)
  )
{
  if (NULL == ells || nell < 1 || NSIZE <= 0 ||
      NSIZE != redshift.clustering_nbin ||
      redshift.clustering_nbin <= 0 ||
      redshift.clustering_nbin > MAX_SIZE_ARRAYS) {
    log_fatal("Invalid lens bin count or multipole grid");
    exit(1);
  }
  static gsl_integration_glfixed_table* w = NULL;
  static uint64_t cache[MAX_SIZE_ARRAYS];
  if (NULL == w || fdiff2(cache[0], Ntable.random)) {
    // ladder order times integration_accuracy_gg; up to two panels per
    // lens bin (create_cosmo_nodes_lens)
    const int hdi_level = abs(Ntable.high_def_integration);
    const int gl_order = gg_gl_order(hdi_level);
    if (NULL != w) {
      gsl_integration_glfixed_table_free(w);
    }
    w = malloc_gslint_glfixed_scaled(gl_order, Ntable.integration_accuracy_gg,
        2, "integration_accuracy_gg");
    cache[0] = Ntable.random;
  }

  // validate the request: auto spectra, multipoles and an output
  if (NSIZE != redshift.clustering_nbin) {
    log_fatal("NSIZE = %d != clustering_nbin = %d (auto spectra only)",
              NSIZE, redshift.clustering_nbin);
    exit(1);
  }
  if (nell <= 0) {
    log_fatal("nell = %d <= 0", nell);
    exit(1);
  }
  if (NULL == out && NULL == out_lin &&
      NULL == out_dd && NULL == out_dd_lin) {
    log_fatal("no output requested");
    exit(1);
  }

  cosmo_nodes cn_all[redshift.clustering_nbin];
  for (int zl=0; zl<redshift.clustering_nbin; zl++) {
    const double amin = amin_lens(zl);
    const double amax = amax_lens(zl);
    if (!(amin>0) || !(amin<1) || !(amax>0) || !(amax<1)) {
      log_fatal("0 < amin/amax < 1 not true");
      exit(1);
    }
    if (!(amin < amax)) {
      log_fatal("amin < amax not true");
      exit(1);
    }
    cn_all[zl] = create_cosmo_nodes_lens(zl, w);
  }

  double* ell_pf_mag = (double*) malloc1d(nell);
  for (int i=0; i<nell; i++) {
    ell_pf_mag[i] = ells[i]*(ells[i] + 1.)/((ells[i] + 0.5)*(ells[i] + 0.5));
  }

  C_gg_tomo_limber_work(cn_all, ells, ell_pf_mag, nell,
                        out, out_lin, out_dd, out_dd_lin);

  free(ell_pf_mag);
  for (int zl=0; zl<redshift.clustering_nbin; zl++) {
    free_cosmo_nodes(&cn_all[zl]);
  }
}

// ---------------------------------------------------------------------------
// The two FKEM outputs of C_gg_tomo_limber_nl_lin_dd_nointerp_ells:
// full model and linear term, no DD split. This wrapper passes NULL
// for both DD outputs, so the engine skips every DD branch.
//
// Parameters:
//   ells    - multipole values, length nell (need not be integers)
//   nell    - number of multipole values
//   NSIZE   - number of gg power spectra (= redshift.clustering_nbin)
//   out     - output [NSIZE][nell], the full model (NULL: not computed)
//   out_lin - output [NSIZE][nell], the linear term (NULL: not computed)
//
// Returns:
//   nothing; the results are written into the non-NULL outputs
// ---------------------------------------------------------------------------
void C_gg_tomo_limber_nl_lin_nointerp_ells(
    const double* ells,      // array of multipole values (length nell)
    const int nell,          // number of multipole values
    const int NSIZE,         // number of gg power spectra
    double** out,            // output [NSIZE][nell], full model (or NULL)
    double** out_lin         // output [NSIZE][nell], linear term (or NULL)
  )
{
  C_gg_tomo_limber_nl_lin_dd_nointerp_ells(ells, nell, NSIZE,
                                           out, out_lin, NULL, NULL);
}

// ---------------------------------------------------------------------------
// One of the two outputs of C_gg_tomo_limber_nl_lin_nointerp_ells:
// use_linear_ps = 0 the full model, 1 the linear term of the non-Limber
// split.
//
// Parameters:
//   ells  - multipole values, length nell (need not be integers)
//   nell  - number of multipole values
//   NSIZE - number of gg power spectra (= redshift.clustering_nbin)
//   use_linear_ps - 1 = linear term of the non-Limber split, 0 = full model
//   out   - output [NSIZE][nell], indexed out[nz][i]
//
// Returns:
//   nothing; the result is written into out
// ---------------------------------------------------------------------------
void C_gg_tomo_limber_linpsopt_nointerp_ells(
    const double* ells,      // array of multipole values (length nell)
    const int nell,          // number of multipole values
    const int NSIZE,         // number of gg power spectra
    const int use_linear_ps, // 1 = P_lin, no one-loop bias; 0 = full model
    double** out             // C_l^gg: full model or linear term [NSIZE][nell]
  )
{
  if (0 == use_linear_ps) {
    C_gg_tomo_limber_nl_lin_nointerp_ells(ells, nell, NSIZE, out, NULL);
  }
  else {
    C_gg_tomo_limber_nl_lin_nointerp_ells(ells, nell, NSIZE, NULL, out);
  }
}

// ---------------------------------------------------------------------------
// Batch galaxy-clustering Limber C_l^gg (full model) at arbitrary multipole
// values: C_gg_tomo_limber_linpsopt_nointerp_ells with use_linear_ps = 0.
// Used by the interpolation table of C_gg_tomo_limber, the Fourier-space
// data vectors, the notebook wrapper C_gg_tomo_limber_cpp, and
// C_gg_tomo_limber_nointerp_batch.
//
// Parameters:
//   ells  - multipole values, length nell (need not be integers)
//   nell  - number of multipole values
//   NSIZE - number of gg power spectra (= redshift.clustering_nbin)
//   out   - output [NSIZE][nell], indexed out[nz][i]
//
// Returns:
//   nothing; the result is written into out
// ---------------------------------------------------------------------------
void C_gg_tomo_limber_nointerp_ells(
    const double* ells,  // array of multipole values (length nell)
    const int nell,      // number of multipole values
    const int NSIZE,     // number of gg power spectra
    double** out         // Limber C_l^gg, full model [NSIZE][nell]
  )
{
  C_gg_tomo_limber_linpsopt_nointerp_ells(ells, nell, NSIZE, 0, out);
}

// ---------------------------------------------------------------------------
// Batch galaxy-clustering Limber C_l^gg at the integer multipoles
// l = lmin, ..., lmax-1, written at their own index: Cl[nz][l].
// Thin wrapper around C_gg_tomo_limber_nointerp_ells.
//
// Example: w_gg_tomo (like.adopt_limber[LIMBER_GG] = 1) calls it with
// lmin = 1 and lmax = limits.LMIN_tab = 20 for the multipoles below the
// interpolation table; Cl[nz][0] is left untouched.
//
// Parameters:
//   lmin  - first multipole (inclusive)
//   lmax  - last multipole (exclusive)
//   NSIZE - number of gg power spectra (= redshift.clustering_nbin)
//   Cl    - output [NSIZE][>= lmax], indexed Cl[nz][l]
//
// Returns:
//   nothing; the result is written into Cl
// ---------------------------------------------------------------------------
void C_gg_tomo_limber_nointerp_batch(
    const int lmin,   // first multipole (inclusive)
    const int lmax,   // last multipole (exclusive)
    const int NSIZE,  // number of gg power spectra (= clustering_nbin)
    double** Cl       // output [NSIZE][>=lmax], indexed as Cl[nz][l]
  )
{
  const int nell = lmax - lmin;
  if (nell <= 0) {
    log_fatal("lmax = %d <= lmin = %d", lmax, lmin);
    exit(1);
  }
  double* lx = (double*) malloc1d(nell);
  for (int i=0; i<nell; i++) {
    lx[i] = (double)(lmin + i);
  }
  double** tmp = (double**) malloc2d(NSIZE, nell);

  C_gg_tomo_limber_nointerp_ells(lx, nell, NSIZE, tmp);

  for (int k=0; k<NSIZE; k++) {
    for (int i=0; i<nell; i++) {
      Cl[k][lmin+i] = tmp[k][i];
    }
  }
  free(tmp);
  free(lx);
}

// ---------------------------------------------------------------------------
// Shared state between C_gg_tomo_limber (which builds the interpolation table)
// and C_gg_tomo_limber_fill (which reads it to fill Cl arrays at ~100k ell
// values for real-space correlation functions). Why a struct and a batch
// reader: the comment of the ss_ struct.
//
//   tab     - pointer to the cached table[clustering_nbin][nell]
//             (owned by C_gg_tomo_limber's static, auto-correlations only)
//   grid.log_min  - log(l_min) of the interpolation grid
//   grid.log_max  - log(l_max) of the interpolation grid
//   grid.spacing  - uniform spacing in log(l), equal to
//                   (grid.log_max - grid.log_min) / (nell - 1)
//   nell    - number of grid points in the interpolation table
// ---------------------------------------------------------------------------
static struct {
  double** tab;    // table[clustering_nbin][nell]
  cosmo2d_log_grid grid;   // log(l_min), log(l_max), spacing in log(l)
  int nell;        // grid points of the table
} gg_ = {0};

// ---------------------------------------------------------------------------
// Galaxy clustering angular power spectrum C_l^gg with interpolation
// (auto spectra only: ni must equal nj).
//
// Builds the (lens bin, log ell) table with one
// C_gg_tomo_limber_nointerp_ells call (log-spaced grid,
// Ntable.N_ell[NODES_DENSE] points covering l = LMIN_tab..LMAX), then
// caches it for subsequent lookups. Returns the interpolated value at
// the requested l via interpol1d.
//
// The table travels to C_gg_tomo_limber_fill through the gg_ struct
// above (why: the comment of the ss_ struct).
//
// The table keeps the exact per-node quadrature at every one of its
// N_ell nodes: do not apply the internal coarse-grid upsampling of the
// ss/gs tables here (Ntable.N_ell[NODES_COARSE]) - the clustering auto
// spectra carry BAO wiggles in exactly the ell range the spline would
// smooth over.
//
// Cache invalidation:
//   - allocations and grid limits: the table is NULL, Ntable.random or
//     the lens bin count redshift.clustering_nbin changes;
//   - values: cosmology.random, nuisance.random_photoz_clustering,
//     redshift.random_clustering, Ntable.random,
//     nuisance.random_galaxy_bias, include_HOD_GX, redshift.random_shear
//     (with magnification the source n(z) sets the lens range) and
//     redshift.clustering_nbin.
//
// Parameters:
//   l  - multipole moment (continuous; outside the grid the lookup warns
//        and extrapolates)
//   ni - first lens redshift bin
//   nj - second lens redshift bin (must equal ni)
//
// Returns:
//   C_l^gg of lens bin ni (auto spectrum)
// ---------------------------------------------------------------------------
double C_gg_tomo_limber(
    const double l,   // multipole moment (continuous, interpolated)
    const int ni,     // first lens redshift bin
    const int nj      // second lens redshift bin (must equal ni)
  )
{ // cross redshift bin not supported
  static uint64_t cache[MAX_SIZE_ARRAYS];
  static int cached_hm[4] = {-1, -1, -1, -1};
  static double** table = NULL;
  static int nell;
  static int NSIZE;
  static cosmo2d_log_grid grid;
  // the k window serves the Fourier scale cuts only; this cached
  // real-space table must never store windowed spectra
  if (1 == gg_kwin.active) {
    log_fatal("%s: the k window is on (Fourier scale cuts only)", __func__);
    exit(1);
  }

  // one row per lens bin: cache[7] holds the bin count of the tables
  if (NULL == table ||
      fdiff2(cache[3], Ntable.random) ||
      cache[7] != (uint64_t) redshift.clustering_nbin) {
    nell   = Ntable.N_ell[NODES_DENSE];
    NSIZE  = redshift.clustering_nbin;
    grid.log_min = log(fmax(limits.LMIN_tab, 1.0));
    grid.log_max = log(Ntable.LMAX + 1);
    grid.spacing = (grid.log_max - grid.log_min) / ((double) nell - 1.0);
    if (NULL != table) {
      free(table);
    }
    table = (double**) malloc2d(NSIZE, nell);

    gg_.tab    = table;
    gg_.grid.log_min = grid.log_min;
    gg_.grid.log_max = grid.log_max;
    gg_.grid.spacing = grid.spacing;
    gg_.nell   = nell;
  }

  if (fdiff2(cache[0], cosmology.random) ||
      fdiff2(cache[1], nuisance.random_photoz_clustering) ||
      fdiff2(cache[2], redshift.random_clustering) ||
      fdiff2(cache[3], Ntable.random) ||
      fdiff2(cache[4], nuisance.random_galaxy_bias) ||
      fdiff2(cache[5], (uint64_t) include_HOD_GX) ||
      // redshift.random_shear: with magnification bias on, amax_lens
      // (redshift_spline.c) ends the lens range at the source z_min,
      // so a new source n(z) alone moves these integrals
      fdiff2(cache[6], redshift.random_shear) ||
      cache[7] != (uint64_t) redshift.clustering_nbin ||
      0 != memcmp(cached_hm, like.halo_model, sizeof cached_hm))
  {
    double* lx = (double*) malloc1d(nell);
    for (int i=0; i<nell; i++) {
      lx[i] = exp(grid.log_min + i*grid.spacing);
    }
    C_gg_tomo_limber_nointerp_ells(lx, nell, NSIZE, table);
    free(lx);
    cache[0] = cosmology.random;
    cache[1] = nuisance.random_photoz_clustering;
    cache[2] = redshift.random_clustering;
    cache[3] = Ntable.random;
    cache[4] = nuisance.random_galaxy_bias;
    cache[5] = (uint64_t) include_HOD_GX;
    cache[6] = redshift.random_shear;
    cache[7] = (uint64_t) redshift.clustering_nbin;
    memcpy(cached_hm, like.halo_model, sizeof cached_hm);
  }

  if (ni < 0 || ni > redshift.clustering_nbin - 1 ||
      nj < 0 || nj > redshift.clustering_nbin - 1) {
    log_fatal("error in selecting bin number (ni,nj) = [%d,%d]",ni,nj);
    exit(1);
  }
  if (ni != nj) {
    log_fatal("cross-tomography not supported");
    exit(1);
  }
  const double lnl = log(l);
  if (lnl < grid.log_min) {
    log_warn("l = %e < lmin = %e. Extrapolation adopted", l, exp(grid.log_min));
  }
  if (lnl > grid.log_max) {
    log_warn("l = %e > lmax = %e. Extrapolation adopted", l, exp(grid.log_max));
  }
  const int q = ni; // cross redshift bin not supported; not using N_CL(ni, nj)
  if (q < 0 || q > NSIZE - 1) {
    log_fatal("internal logic error in selecting bin number");
    exit(1);
  }
  return interpol1d(
      table[q], nell, grid.log_min, grid.log_max, grid.spacing, lnl);
}

// ---------------------------------------------------------------------------
// Fast batch interpolation of the galaxy clustering C_l table at integer
// multipoles. Called by w_gg_tomo to fill ~100k ell values for the Hankel
// transform C_l -> w(theta). Uses limber_fill_interp which processes 4 ells
// per iteration via AVX2 gather instructions (i32gather_pd).
//
// Requires C_gg_tomo_limber to have been called first to populate gg_.tab.
//
// Returns:
//   nothing; the interpolated C_l are written into out at indices
//   lmin..lmax-1
// ---------------------------------------------------------------------------
void C_gg_tomo_limber_fill(
    const int nz,                    // lens bin index (0..clustering_nbin-1)
    const int lmin,                  // first multipole to fill (inclusive)
    const int lmax,                  // last multipole to fill (exclusive)
    const double* restrict ln_ell,   // precomputed log(l) array, indexed by l
    double* restrict out             // output C_l array, indexed by l
  )
{
  const double* tab[1] = { gg_.tab[nz] };
  double* dst[1] = { out };
  limber_fill_interp(1, tab, dst, lmin, lmax, ln_ell,
                     gg_.grid.log_min, 1.0/gg_.grid.spacing, gg_.nell);
}



// ============================================================================
// [SECTION] CROSS-BIN GALAXY CLUSTERING FOR THIN BINS (gg pairs)
// ============================================================================
// Thin-bin spectroscopic analyses measure C_l^gg between different
// lens bins: adjacent pairs within a sample, whose n(z) tails overlap
// (the Fingers of God, the redshift-space smearing by virial motions,
// leak each bin's selection into its neighbors), and same-redshift
// pairs of different samples, whose kernels overlap fully.
//
// The gg machinery above is auto-spectrum only (one spectrum per bin,
// ni = nj everywhere). This section holds what the pairs need on the
// Limber side: the setter of the pair list (gg_cross_npairs, gg_cross_i
// and gg_cross_j of structs.h), a pair-aware quadrature node builder and
// the batched pair Limber integrals.
//
// The non-Limber side lives in nonlimber/: the Fourier-space entry point
// the extended data vector calls, C_gg_cross_tomo_ells
// (nonlimber/cosmo2D_nonlimber.c), the FKEM twin of the pair integrals
// (nonlimber/cosmo2D_nonlimber_fkem.c) and the low-rank pair core
// (nonlimber/cosmo2D_nonlimber_svd.c).
//
// Without an installed pair list none of this section runs:
// C_gg_tomo_ells dispatches to the FKEM twin only when the project sets
// a pair list.
//
// The pair list is data, not a rule: the measured pairs come from
// redshift proximity (adjacent thin bins, and same-z bins of
// different samples far apart in the global bin index), so the
// project reads them from its dataset files and hands them over
// as-is.
// ============================================================================

// ---------------------------------------------------------------------------
// Install the gg cross-pair list. Pair (bi[n], bj[n]) becomes
// spectrum n of the gg-cross block: the layout, the mask and the
// covariance of the extended data vector all count on that order, so
// the caller passes the same sorted list it wrote into its dataset
// files.
//
// Re-installing replaces the list; npairs = 0 restores the auto-only
// behavior.
//
// Validation: 0 <= bi < bj < clustering_nbin for every pair, npairs
// within GG_CROSS_MAX_PAIRS; violations are fatal (a wrong pair list
// would silently scramble the data-vector layout).
//
// GG_CROSS_MAX_PAIRS (structs.h) bounds the installed list: measured
// pair sets are nearly diagonal in the bin index, so a few hundred
// covers any thin-bin survey without sizing arrays off the full upper
// triangle.
//
// Cache invalidation:
// none here - the C++ wrapper (init_gg_cross_pairs) bumps
// Ntable.random after this call, the convention of every setter pair
// in this file.
//
// Side effects: writes gg_cross_i, gg_cross_j and gg_cross_npairs
// (structs.h).
// Thread safety: call outside parallel regions.
//
// ---------------------------------------------------------------------------
void set_gg_cross_pairs(
    const int* bi,     // first bin of each pair [npairs]
    const int* bj,     // second bin of each pair [npairs]
    const int npairs   // number of pairs (0 clears the list)
  )
{
  if (npairs < 0 || npairs > GG_CROSS_MAX_PAIRS) {
    log_fatal("invalid gg cross pair count %d (max %d)",
              npairs, GG_CROSS_MAX_PAIRS);
    exit(1);
  }
  // the k window holds one threshold per pair (gg_kwin.Kpair): a new list
  // would leave its consumers reading the old one
  if (1 == gg_kwin.active) {
    log_fatal("the gg cross pairs cannot change while the k window is on "
              "(unset_gg_kwindow first)");
    exit(1);
  }
  for (int n=0; n<npairs; n++) {
    if (bi[n] < 0 ||
        bj[n] <= bi[n] ||
        bj[n] >= redshift.clustering_nbin) {
      log_fatal("invalid gg cross pair %d: (%d, %d) with "
                "clustering_nbin = %d", n, bi[n], bj[n],
                redshift.clustering_nbin);
      exit(1);
    }
    gg_cross_i[n] = bi[n];
    gg_cross_j[n] = bj[n];
  }
  gg_cross_npairs = npairs;
}


// ---------------------------------------------------------------------------
// Turn the k window of the gg engines on (gg_kwin, declared in structs.h,
// whose comment explains the window). Each lens bin gets the threshold
// k_max/D at its mean redshift, and each cross pair the one at the
// midpoint of its two means - the redshifts the FKEM pivots use; the
// Limber nodes compute their own.
//
// The thresholds read the growth factor of the current cosmology, so
// the call belongs right before the spectra it windows;
// unset_gg_kwindow turns the window off again.
//
// Validation: kmax > 0 (h/Mpc), keep_ir 0 or 1, clustering_nbin within
// MAX_SIZE_ARRAYS; violations are fatal.
//
// Side effects: fills gg_kwin.Kbin and reallocates gg_kwin.Kpair, sets
// npairs, kmax, keep_ir, per_bin = 0 and active = 1, and changes
// gg_kwin.nonce, the key of the cross-pair stash.
// Thread safety: call outside parallel regions.
//
// Parameters:
//   kmax    - the cut at z = 0, in h/Mpc
//   keep_ir - 1 keeps k <= kmax/D(z), 0 keeps k > kmax/D(z)
// ---------------------------------------------------------------------------
void set_gg_kwindow(
    const double kmax,   // the cut at z = 0, in h/Mpc
    const int keep_ir    // 1 = keep k <= kmax/D(z), 0 = keep k > kmax/D(z)
  )
{
  if (!isfinite(kmax) || !(kmax > 0.0)) {
    log_fatal("invalid k window kmax = %e (h/Mpc, must be > 0)", kmax);
    exit(1);
  }
  if (0 != keep_ir && 1 != keep_ir) {
    log_fatal("invalid k window keep_ir = %d (0 or 1)", keep_ir);
    exit(1);
  }
  const int nbins = redshift.clustering_nbin;
  if (nbins > MAX_SIZE_ARRAYS) {
    log_fatal("clustering_nbin = %d > MAX_SIZE_ARRAYS = %d",
              nbins, MAX_SIZE_ARRAYS);
    exit(1);
  }

  // one threshold per lens bin, at its mean redshift
  for (int i=0; i<nbins; i++) {
    gg_kwin.Kbin[i] = kmax/growfac(1.0/(1.0 + zmean(i)));
  }

  // one threshold per cross pair, at the midpoint of the two means
  if (NULL != gg_kwin.Kpair) {
    free(gg_kwin.Kpair);
    gg_kwin.Kpair = NULL;
  }
  if (gg_cross_npairs > 0) {
    gg_kwin.Kpair = (double*) malloc1d(gg_cross_npairs);
    for (int n=0; n<gg_cross_npairs; n++) {
      const double zmid = 0.5*(zmean(gg_cross_i[n]) + zmean(gg_cross_j[n]));
      gg_kwin.Kpair[n] = kmax/growfac(1.0/(1.0 + zmid));
    }
  }

  // switch the window on; the nonce change invalidates the cross-pair stash
  gg_kwin.npairs = gg_cross_npairs;
  gg_kwin.kmax = kmax;
  gg_kwin.keep_ir = keep_ir;
  gg_kwin.per_bin = 0;
  gg_kwin.active = 1;
  gg_kwin.nonce++;
}

// ---------------------------------------------------------------------------
// Turn the k window of the gg engines off. Every engine then runs on
// the full, unwindowed spectrum.
//
// Side effects: frees the per-pair thresholds gg_kwin.Kpair, clears
// npairs, per_bin and active, and changes gg_kwin.nonce, the key of the
// cross-pair stash.
// Thread safety: call outside parallel regions.
// ---------------------------------------------------------------------------
void unset_gg_kwindow(void)
{
  if (NULL != gg_kwin.Kpair) {
    free(gg_kwin.Kpair);
    gg_kwin.Kpair = NULL;
  }
  gg_kwin.npairs = 0;
  gg_kwin.per_bin = 0;
  gg_kwin.active = 0;
  gg_kwin.nonce++;
}

// ---------------------------------------------------------------------------
// The Gauss-Legendre rule of every pair panel, shared by the three pair
// integrals: the pair Limber batch below, its FKEM twin
// (nonlimber/cosmo2D_nonlimber_fkem.c) and the low-rank core
// (nonlimber/cosmo2D_nonlimber_svd.c).
//
// The auto batches double their rule with each level of
// integration_accuracy (128, 256, 512, ...). The pair rule grows by 64
// nodes per level instead (128, 192, 256, ...). A pair's line of sight
// is already cut into panels at the edges of the two n(z) supports
// (create_cosmo_nodes_lens_pair), so each rule integrates one short,
// smooth stretch, and the narrow overlap of two thin bins has a panel of
// its own rather than needing more nodes.
//
// A unit test of the pair quadrature sweeps this ladder against a
// converged reference on thin- and wide-bin layouts; the default level
// keeps the pair spectra far inside the accuracy an MCMC needs, and a
// Fisher run raises integration_accuracy.
//
// As in every other ladder, only the magnitude of the level is read.
// The rule is rebuilt when Ntable.random changes (init_accuracy_boost
// bumps it whenever an accuracy knob moves, integration_accuracy
// included).
//
// Thread safety: the lazy static rebuild is not synchronized, so call
// this outside parallel regions, like the other cached rules of this
// file.
//
// Returns:
//   the cached rule; the caller must not free it
// ---------------------------------------------------------------------------
const gsl_integration_glfixed_table* gg_pair_glrule(void)
{
  static gsl_integration_glfixed_table* w = NULL;
  static uint64_t cache[MAX_SIZE_ARRAYS];
  if (NULL == w || fdiff2(cache[0], Ntable.random)) {
    const int hdi_level = abs(Ntable.high_def_integration);
    // The base ladder reaches 8192 nodes per panel at level 126.
    // integration_accuracy_gg then scales it (ceil(order*factor)). A
    // pair has up to four panels (three support panels and the
    // magnification foreground, create_cosmo_nodes_lens_pair), so the
    // scaled order times four must fit an int.
    const int nsize_integration = (hdi_level < 126) ? 128 + 64*hdi_level : 8192;
    if (NULL != w) {
      gsl_integration_glfixed_table_free(w);
    }
    w = malloc_gslint_glfixed_scaled(nsize_integration,
        Ntable.integration_accuracy_gg, 4, "integration_accuracy_gg");
    cache[0] = Ntable.random;
  }
  return w;
}

// ---------------------------------------------------------------------------
// Gauss-Legendre nodes of the pair (ni, nj) Limber integrals.
//
// The pair integrand multiplies both bins' kernels at the same
// comoving distance, so it lives on the union of the two Limber
// ranges.
//
// But its density-density part lives only on the overlap of the two
// n(z) supports - for two adjacent thin bins, a sliver of that union
// (the FoG-smeared tails).
//
// One quadrature rule across the union would spend almost all its
// nodes where one kernel vanishes, and leave the sliver unresolved.
//
// So the union is split into panels at every interior support edge
// (the sorted distinct values of the four bounds amin/amax of the two
// bins), one full rule per panel. The overlap panel then gets the
// same node density as any other, however narrow it is.
//
// This is the same panel reasoning create_cosmo_nodes_lens applies to
// the magnification foreground.
//
// Magnification. The edges above are the padded n(z) supports
// (amax_lens_nz, the near edge a bin has without magnification), so
// the panels of the density terms never depend on b_mag.
//
// Two of the magnification terms already live on these panels: each
// bin's density against the other bin's magnification kernel W_mag is
// cut off by the density factor, so it sits on that bin's own n(z)
// support. Only magnification x magnification reaches further: both
// W_mag cover the whole foreground in front of the nearer bin.
//
// So when both bins have b_mag != 0, one more panel covers that
// foreground: from the near edge of the nearer bin's support to
// amax_lens, which for a magnified bin is the source-sample edge.
// When either bin has b_mag = 0 the term vanishes, and no panel is
// added.
//
// With b_mag = 0 on both bins the edges equal amax_lens(ni) and
// amax_lens(nj) double for double (the comment of amax_lens_nz), so
// the nodes are bitwise those of the build without magnification.
//
// Thread safety: call outside parallel regions (lazy chi/growth init).
//
// Parameters:
//   ni, nj - the two lens bins (ni < nj)
//   w      - Gauss-Legendre rule of each panel
//
// Returns:
//   a cosmo_nodes the caller releases with free_cosmo_nodes
// ---------------------------------------------------------------------------
cosmo_nodes create_cosmo_nodes_lens_pair(
    const int ni,                           // first lens bin
    const int nj,                           // second lens bin
    const gsl_integration_glfixed_table* w  // rule per panel
  )
{
  // --- 1. the panel edges: every distinct support bound, sorted ---
  double edge[4] = {amin_lens(ni), amax_lens_nz(ni),
                    amin_lens(nj), amax_lens_nz(nj)};
  for (int pass=0; pass<3; pass++) {       // tiny fixed-size sort
    for (int m=0; m<3-pass; m++) {
      if (edge[m] > edge[m+1]) {
        const double tmp = edge[m];
        edge[m] = edge[m+1];
        edge[m+1] = tmp;
      }
    }
  }

  int npanel = 0;
  double panel_lower[4];                   // up to 3 support panels plus
  double panel_upper[4];                   // the foreground panel below
  for (int m=0; m<3; m++) {
    if (edge[m+1] > edge[m]) {             // skip zero-width panels
      panel_lower[npanel] = edge[m];
      panel_upper[npanel] = edge[m+1];
      npanel++;
    }
  }

  // the foreground panel of the magnification x magnification term:
  // edge[3] is the support edge nearest the observer (largest a), and
  // amax_lens of a magnified bin is the source-sample edge in front of it
  const int both_magnified = (0 != gbmag(0.0, ni) && 0 != gbmag(0.0, nj));
  if (both_magnified) {
    const double a_front = amax_lens(ni);  // = amax_lens(nj) here
    // a source sample starting behind every support edge leaves no
    // foreground, and no panel is added
    if (a_front > edge[3]) {
      panel_lower[npanel] = edge[3];
      panel_upper[npanel] = a_front;
      npanel++;
    }
  }
  if (0 == npanel) {
    log_fatal("gg cross pair (%d, %d): empty Limber range", ni, nj);
    exit(1);
  }

  // --- 2. one rule per panel, concatenated ---
  const int nodes_per_panel = (int) w->n;

  cosmo_nodes cn;
  cn.npts = npanel*nodes_per_panel;
  cn.data = (double**) malloc2d(CN_NPARAMS, cn.npts);

  for (int panel=0; panel<npanel; panel++) {
    for (int q=0; q<nodes_per_panel; q++) {
      const int p = panel*nodes_per_panel + q;
      gsl_integration_glfixed_point(panel_lower[panel],
                                    panel_upper[panel],
                                    q,
                                    &cn.data[CN_A][p],
                                    &cn.data[CN_WT][p],
                                    w);
      const double a      = cn.data[CN_A][p];
      struct chis chidchi = chi_all(a);
      cn.data[CN_FK][p]      = chidchi.chi;
      cn.data[CN_GROWFAC][p] = growfac(a);
      cn.data[CN_HOVERH0][p] = hoverh0v2(a, chidchi.dchida);
      cn.data[CN_DCHIDA][p]  = chidchi.dchida;
    }
  }
  return cn;
}

// ---------------------------------------------------------------------------
// Batched cross-pair Limber C_l^gg: the pair twin of
// C_gg_tomo_limber_work, with the squared one-bin kernel replaced by
// the product of the two bins' kernels.
//
// Physical derivation and logic flow:
//
// 1. The Limber C_l between lens bins i and j multiplies both radial
//    kernels at the same comoving distance:
//
//      C_l^(ij) = integral da (dchi/da) / fK^2
//                 * K_i(l, a) * K_j(l, a) * P(k, a),
//      k = (l + 1/2)/fK,
//      K_b(l, a) = W_gal(a, b)*b1_b(z) + W_RSD(l + 1/2, a; b)
//                  + W_mag(a, b)*ep_l*b_mag,b.
//
//    For the auto spectrum (i = j) this square is what
//    C_gg_tomo_limber_work sums; here the two factors differ.
//
//    The last row is lensing magnification: lensing by the matter in
//    front of bin b changes its observed counts by b_mag,b times the
//    convergence, and W_mag is the convergence kernel of bin b's
//    galaxies. ep_l = l(l+1)/(l+1/2)^2 is the exact multipole factor of
//    the convergence, the same factor the auto work applies.
//
//    The product K_i K_j then holds every pair of rows. The largest
//    magnification term is the density of the nearer bin against the
//    magnification of the farther one: the two density kernels need
//    not overlap at all, because the farther bin's W_mag covers the
//    whole foreground.
//
//    With b_mag = 0 on every bin of the pair list the magnification
//    row is never formed (the flag mag below), and every output is
//    the build without it, bit for bit.
//
// 2. The linear-term output replaces P(k, a) by the separable model
//    (D(a)/D(a_piv))^2 P_lin(k, a_piv), the same growth factor on
//    both kernels, with one pivot per pair.
//
//    The separable model is pivot-independent for scale-independent
//    growth, and using the same pivot in the FFTLog term and in this
//    Limber term is what lets the non-Limber split cancel at high l.
//
// 3. The DD outputs keep only the density parts W_gal*b1 of both
//    kernels: the low-rank non-Limber split replaces exactly that
//    product, and must subtract it with the same nodes, the same mask
//    and the same summation order (the C_gg_tomo_limber_work rule).
//
// 4. One-loop bias (b2, the tidal bs2, b3 and the k^2 term bK) adds
//    the pair's one-loop spectrum to the full output.
//
//    It is the auto's one-loop sum with each product of two biases
//    shared between the bins. For example, b1 b2 P_d1d2 of the auto
//    becomes (b1_i b2_j + b2_i b1_j)/2 P_d1d2, so a pair of a bin
//    with itself would reproduce the auto exactly.
//
//    This model places its additional galaxy-bias loop terms in the
//    density-density block alone: they multiply the density weights
//    W_gal of both bins and never the RSD rows. That is a
//    prescription, not a property of density operators - density
//    operators do correlate with velocity fields, and the
//    magnification comment in the loop below makes the same point for
//    the lensing rows. Both bins' biases are read at the same node,
//    because Limber evaluates both kernels at one comoving distance.
//
// 5. With one-loop bias, the DD output is not the full sum with the
//    RSD rows dropped. It is W_gal_i W_gal_j sqrt(P_g,i P_g,j), where
//    P_g,b is bin b's own one-loop galaxy spectrum.
//
//    The reason is the low-rank non-Limber pair term this output is
//    subtracted from. That term multiplies the two bins'
//    factorizations of sqrt(P_g), so at high l it tends to exactly
//    this geometric mean. Any other DD form would leave a residual
//    that never cancels.
//
//    Each bin's P_g here is the factorization's spectrum: the one-loop
//    templates without their sigma4 subtractions, which helps keep it
//    positive without guaranteeing it (C_gg_lowrank_decomp_work
//    explains why). The same floor, max(P_g, 1e-15 b1^2 P_delta),
//    guarantees the numerical square root; when it fires it changes
//    the represented spectrum.
//
//    The full output keeps the physical bilinear spectrum with the
//    subtractions. The Limber splice adds the difference back: the
//    bilinear-minus-geometric-mean residual, second order in the two
//    bins' bias differences, and the white-noise constant of the
//    subtractions, -(sigma4/2) D^4 (b2_i + 2 bs2_i/3)(b2_j + 2 bs2_j/3),
//    which Limber projects exactly over the full k integral (under
//    the IR k window, C_gg_kwindow_white_noise_ells repairs it).
//
//    The linear-term outputs never carry the one-loop galaxy-bias
//    templates, as in the auto. With use_nonlinear_kaiser_GG on they
//    do carry the Limber limit of the loop velocity rows (the nlk
//    gate below), again as in the auto. With linear-only galaxies and
//    that flag off, every output is exactly the linear-bias sum, with
//    no extra terms.
//
// Computes, for every pair n = (i, j) of the installed list and every
// multipole in lx,
//
//   C_l = sum_p wt_p * mask_p * K_i * K_j * PK * (dchi/da) / fK^2
//
// over the pair's panel nodes (cn_all[n]), with
//   mask_p = 0 where either bin's RSD kernel would reach beyond
//            chi(limits.a_min), 1 elsewhere (the auto work's reach
//            mask, applied per bin and combined)
//
// With one-loop bias, the full output adds W_gal_i W_gal_j times the
// pair's one-loop spectrum to K_i K_j PK (step 4), and the DD output
// is the geometric mean of step 5.
//
// With a nonzero redshift-space counterterm (has_alpha2_galaxies), the
// full and linear outputs add
//
//   (k^2/2) [alpha_2,j K_i W_RSD,j + alpha_2,i W_RSD,i K_j] * PL,
//
// with PL = P_lin(k, a) in the full output and the separable linear
// spectrum in the linear one; the DD outputs never carry it. Here K is
// the linear kernel W_gal*b1 + W_RSD without the magnification row, as
// in the auto work and in the FFTLog counterterm (F0 + R).
//
// With a nonzero selection coefficient (has_selection_galaxies), each
// bin's W_gal*b1 becomes W_gal (b1 - A_sel/3), in the DD outputs and in
// the geometric mean's linear-bias part too, and its W_RSD becomes
// W_RSD + A_sel W_RSD_unit; the one-loop terms keep b1.
//
// Parameters:
//   cn_all        - quadrature nodes per pair [gg_cross_npairs]
//   lx            - multipole values (length nell)
//   nell          - number of multipole values
//   table         - output [npairs][nell], the full model  (or NULL)
//   table_lin     - output [npairs][nell], the Limber splice reference
//                   the non-Limber pair term subtracts: the separable
//                   linear base plus the enabled alpha_2 and
//                   nonlinear-Kaiser pieces (or NULL)
//   table_dd      - output [npairs][nell], the geometric-mean density
//                   reference of the low-rank subtraction (step 5) -
//                   not the density-only part of table (or NULL)
//   table_dd_lin  - output [npairs][nell], its separable density
//                   reference: the density kernels alone against the
//                   separable linear spectrum (or NULL)
// ---------------------------------------------------------------------------
void C_gg_cross_tomo_limber_work(
    const cosmo_nodes* cn_all,    // nodes per pair [gg_cross_npairs]
    const double* lx,             // multipole values (length nell)
    const int nell,               // number of multipole values
    double** table,               // full model  [npairs][nell] (or NULL)
    double** table_lin,           // linear term [npairs][nell] (or NULL)
    double** table_dd,            // DD of the full model (or NULL)
    double** table_dd_lin         // DD of the linear term (or NULL)
  )
{
  const int npairs = gg_cross_npairs;
  if (npairs <= 0) {
    log_fatal("C_gg_cross_tomo_limber_work called with no pair list");
    exit(1);
  }
  if (nell <= 0) {
    log_fatal("nell = %d must be positive", nell);
    exit(1);
  }
  if (1 == include_HOD_GX) {
    log_fatal("gg cross pairs have no HOD implementation");
    exit(1);
  }
  // the one-loop galaxy-bias templates enter only the outputs of the
  // full model (steps 4 and 5 above); a call that asks for the linear
  // terms alone skips them (the loop velocity terms of the nlk gate
  // below are separate)
  int nonlinear_bias = 0;
  if (NULL != table || NULL != table_dd) {
    nonlinear_bias = has_b2_galaxies();
  }

  const int rsd = (1 == include_RSD_GG) ? 1 : 0;

  // the redshift-space counterterm enters the full model and the linear
  // term, never the DD outputs (has_alpha2_galaxies)
  int alpha2 = 0;
  if (NULL != table || NULL != table_lin) {
    alpha2 = has_alpha2_galaxies();
  }
  // the nonlinear Kaiser loops enter the linear term alone, the Limber
  // limit of the non-Limber loop rows (nl_kaiser_limber)
  int nlk = 0;
  if (NULL != table_lin && 1 == rsd && 1 == use_nonlinear_kaiser_GG) {
    nlk = 1;
  }
  // the selection term enters every output (has_selection_galaxies)
  const int sel = has_selection_galaxies();

  // the magnification row is formed when any bin of the pair list has
  // b_mag != 0; it then exists for every pair (a bin with b_mag = 0
  // contributes a zero row), and only the full and linear outputs
  // carry it - the DD outputs are the density rows alone
  int mag = 0;
  if (NULL != table || NULL != table_lin) {
    for (int n=0; n<npairs; n++) {
      if (0 != gbmag(0.0, gg_cross_i[n]) ||
          0 != gbmag(0.0, gg_cross_j[n])) {
        mag = 1;
      }
    }
  }

  // Each multipole is independent. Use the same approximately 1 GiB
  // spectral scratch target as the auto lens engines, with the number
  // of pair rows and the longest pair's node grid here.
  const int planes = 2 + 2*rsd + (NULL != table_lin || NULL != table_dd_lin)
      + (1 == alpha2 && NULL != table);
  int npts_max;
  const int width = lens_batch_size(cn_all, npairs, planes, nell, &npts_max);

  // -------------------------------------------------------------------------
  // Warm up every lazily initialized table single-threaded, before the
  // parallel regions below touch them (the auto work's prelude).
  // -------------------------------------------------------------------------
  {
    const cosmo_nodes* cn = &cn_all[0];
    const double a    = cn->data[CN_A][0];
    const double fK   = cn->data[CN_FK][0];
    const double hoverh0 = cn->data[CN_HOVERH0][0];
    const double ell  = lx[0] + 0.5;
    (void) W_gal(a, gg_cross_i[0], hoverh0);
    (void) Pdelta(ell/fK, a);
    if (NULL != table_lin || NULL != table_dd_lin || 1 == alpha2) {
      (void) p_lin(ell/fK, a);
    }
    (void) gb1(0.1, 0);
    if (1 == mag) {
      // g_lens builds the efficiency table of every lens bin on its
      // first call, so one call here keeps that build out of the
      // parallel region
      (void) W_mag(a, fK, gg_cross_i[0]);
      (void) gbmag(0.1, 0);
    }
    if (1 == rsd) {
      (void) chi(limits.a_min);
      (void) a_chi(0.9);
      (void) W_RSD(100, 0.9, 0.95, 0);
    }
    if (1 == nonlinear_bias) {
      // the auto work's one-loop warm-up, so the FPT tables are current
      // for this cosmology before the parallel reads below
      (void) gb2(0.1, 0);
      (void) gbs2(0.1, 0);
      (void) gb3(0.1, 0);
      (void) gbK(0.1, 0);
      FPT_bias_tables();
    }
    if (1 == nlk) {
      get_FPT_kaiser();
    }
  }
  const double chi_a_min = (1 == rsd) ? chi(limits.a_min) : 0.0;

  // the ln k grid of the FPT tables and their white-noise constant
  // sigma4, read exactly as the auto work reads them
  double limbias[3] = {0.0, 0.0, 0.0};
  double s4 = 0.0;
  if (1 == nonlinear_bias) {
    limbias[0] = log(FPTbias.krange[RANGE_MIN]);
    limbias[1] = log(FPTbias.krange[RANGE_MAX]);
    limbias[2] = (limbias[1] - limbias[0])/FPTbias.N;
    s4 = FPTbias.sigma4;
  }

  // -------------------------------------------------------------------------
  // Precomputed tables. One kernel row per pair side: side 0 holds
  // bin i's values at the pair's nodes, side 1 bin j's.
  //
  // The per-(ell, node) table KG packs, per side, the RSD kernel; the
  // power spectrum and the separable linear spectrum are
  // side-independent.
  //
  //   WB[2 or 4][side][pair][node]   W_gal, b1; with the magnification
  //                                  row also W_mag, b_mag (rows 2, 3)
  //   WO[4][side][pair][node]        b2, bs2, b3, bK   (one-loop only)
  //
  //   KG[side][pair][width][node]    W_RSD (zero when rsd = 0)
  //   KP[pair][width][node]          P_delta(k, a)
  //   KL[pair][width][node]          separable linear spectrum
  //   KPL[pair][width][node]         P_lin(k, a), the counterterm's
  //                                  spectrum in the full model
  //                                  (alpha_2 on only)
  //   MASKP[pair][width][node]       the combined RSD reach mask
  //
  // The one-loop templates are not tabulated: stage 3 reads them once
  // per (pair, multipole, node), the same count a table would cost,
  // and the memory stays that of the linear model.
  // -------------------------------------------------------------------------
  double**** WB = (double****) malloc4d((1 == mag) ? 4 : 2, 2, npairs,
                                        npts_max);
  double**** WO = NULL;
  if (1 == nonlinear_bias) {
    WO = (double****) malloc4d(4, 2, npairs, npts_max);
  }
  double**** KG = NULL;
  if (1 == rsd) {
    KG = (double****) malloc4d(2, npairs, width, npts_max);
  }
  double*** KP = (double***) malloc3d(npairs, width, npts_max);
  double*** KL = NULL;
  if (NULL != table_lin || NULL != table_dd_lin) {
    KL = (double***) malloc3d(npairs, width, npts_max);
  }
  double*** KPL = NULL;
  if (1 == alpha2 && NULL != table) {
    KPL = (double***) malloc3d(npairs, width, npts_max);
  }
  double*** MASKP = (double***) malloc3d(npairs, width, npts_max);

  // the pair pivot of the separable linear model (see the derivation)
  double apivw[GG_CROSS_MAX_PAIRS];
  double invgf2w[GG_CROSS_MAX_PAIRS];
  if (NULL != table_lin || NULL != table_dd_lin) {
    for (int n=0; n<npairs; n++) {
#ifdef COSMO2D_FKEM_PIVOT_Z0
      apivw[n] = 1.0;
#else
      apivw[n] = 1.0/(1.0 + 0.5*(zmean(gg_cross_i[n])
                                 + zmean(gg_cross_j[n])));
#endif
      const double gfp = growfac(apivw[n]);
      invgf2w[n] = 1.0/(gfp*gfp);
    }
  }

  #pragma omp parallel
  {
    // --- 1. lens weights and biases of both sides at the pair nodes ---
    // nowait: stage 2 writes disjoint tables and reads nothing this
    // stage writes, so a thread done here starts on it at once; the
    // barrier at the end of stage 2 protects stage 3, which reads both.
    #pragma omp for collapse(2) schedule(static) nowait
    for (int n=0; n<npairs; n++) {
      for (int p=0; p<npts_max; p++) {
        const cosmo_nodes* cn = &cn_all[n];
        if (p >= cn->npts) {
          continue; // padding node: this pair has fewer nodes
        }
        const double a = cn->data[CN_A][p];
        const double z = 1.0/a - 1.0;
        const double hoverh0 = cn->data[CN_HOVERH0][p];
        const int bins[2] = {gg_cross_i[n], gg_cross_j[n]};

        // side 0 is bin i, side 1 is bin j
        for (int side=0; side<2; side++) {
          WB[0][side][n][p] = W_gal(a, bins[side], hoverh0);
          WB[1][side][n][p] = gb1(z, bins[side]);
          if (1 == mag) {
            WB[2][side][n][p] = W_mag(a, cn->data[CN_FK][p], bins[side]);
            WB[3][side][n][p] = gbmag(z, bins[side]);
          }
          if (1 == nonlinear_bias) {
            WO[0][side][n][p] = gb2(z, bins[side]);
            WO[1][side][n][p] = gbs2(z, bins[side]);
            WO[2][side][n][p] = gb3(z, bins[side]);
            WO[3][side][n][p] = gbK(z, bins[side]);
          }
        }
      }
    }

    // Reuse the spectral scratch across batches. The barrier after stage 3
    // keeps a worker from overwriting any column still in another sum.
    for (int offset = 0; offset < nell; ) {
      const int batch = width < nell-offset ? width : nell-offset;
      const double* batch_lx = lx + offset;

      // --- 2. P(k, a), the linear model, RSD and the reach mask ---
      // One iteration = one (pair, multipole): it walks the pair's nodes,
      // reads the power spectra at the Limber wavenumber k = ell/fK, and
      // evaluates both bins' RSD kernels at the two radii the extended-
      // Limber recipe samples (chi_0 = fK, chi_1 = (l + 3/2)/k; the
      // physics note lives at the auto work function). The mask kills a
      // node when either bin's chi_1 would leave the distance table.
      #pragma omp for collapse(2) schedule(static)
      for (int n=0; n<npairs; n++) {
        for (int i=0; i<batch; i++) {
          const cosmo_nodes* cn = &cn_all[n];
          const double ell = batch_lx[i] + 0.5;
          for (int p=0; p<cn->npts; p++) {
            const double a  = cn->data[CN_A][p];
            const double fK = cn->data[CN_FK][p];
            const double k  = ell/fK;
            KP[n][i][p] = Pdelta(k, a);
            if (NULL != KL) {
              const double gf = cn->data[CN_GROWFAC][p];
              KL[n][i][p] = gf*gf*invgf2w[n]*p_lin(k, apivw[n]);
            }
            if (NULL != KPL) {
              KPL[n][i][p] = p_lin(k, a);
            }
            double maskp = 1.0;
            if (1 == rsd) {
              const double chi_0 = fK;
              const double chi_1 = (ell + 1.0)/k;
              // stage 3 reads KG at every node and multiplies it by the
              // mask, so even a masked node must hold a defined value:
              // zero both kernels first (as the auto work function does)
              // instead of leaving freshly allocated memory unwritten
              KG[0][n][i][p] = 0.0;
              KG[1][n][i][p] = 0.0;
              if (chi_1 > chi_a_min) {
                maskp = 0.0;
              }
              else {
                const double a_0 = a_chi(chi_0);
                const double a_1 = a_chi(chi_1);
                KG[0][n][i][p] = W_RSD(ell, a_0, a_1, gg_cross_i[n]);
                KG[1][n][i][p] = W_RSD(ell, a_0, a_1, gg_cross_j[n]);
                if (1 == sel) {
                  // the selection's mu^2 part rides each RSD kernel
                  KG[0][n][i][p] += gsel(gg_cross_i[n])*
                      W_RSD_unit(ell, a_0, a_1, gg_cross_i[n]);
                  KG[1][n][i][p] += gsel(gg_cross_j[n])*
                      W_RSD_unit(ell, a_0, a_1, gg_cross_j[n]);
                }
              }
            }
            if (1 == gg_kwin.active) {
              // the k window, as in the auto work function: the node
              // threshold, or the pair's own inside a non-Limber core
              const double K = (1 == gg_kwin.per_bin) ?
                               gg_kwin.Kpair[n] :
                               gg_kwin.kmax/cn->data[CN_GROWFAC][p];
              maskp *= gg_kwin_pass(k, K);
            }
            MASKP[n][i][p] = maskp;
          }
        }
      }

      // --- 3. the pair Limber sums ---
      // One iteration owns one (pair, multipole) entry of every output
      // table, so no two threads ever write the same entry, and the sum
      // over the pair's quadrature nodes runs serially in node order - the
      // floating-point additions happen in the same order at any thread
      // count (the determinism rule of the auto work).
      //
      // Stages 1 and 2 tabulated the linear model; this loop reads those
      // tables, looks up the one-loop templates when they are on, and
      // accumulates.
      #pragma omp for collapse(2) schedule(static)
      for (int n=0; n<npairs; n++) {
        for (int i=0; i<batch; i++) {
          const cosmo_nodes* cn = &cn_all[n];
          const double ell = batch_lx[i] + 0.5; // Limber: k = (l + 1/2)/fK
          // the multipole factor of the convergence, l(l+1)/(l+1/2)^2:
          // the angular Laplacian's l(l+1) over the Limber (l+1/2)^2,
          // built per ell as the auto work's callers build it
          const double ell_pf_mag = batch_lx[i]*(batch_lx[i] + 1.)/(ell*ell);
          // the four requested integrals of this (pair, multipole); an
          // output passed as NULL is never accumulated or stored
          double sum    = 0.0; // full kernels     x nonlinear P_delta
          double sumlin = 0.0; // full kernels     x separable linear P
          double sumdd  = 0.0; // density kernels  x nonlinear P_delta
          double sumddl = 0.0; // density kernels  x separable linear P
          // the counterterm of the full model (x P_lin(k, a)) and of the
          // linear term (x the separable P_lin), in sums of their own so
          // the four above keep their exact order
          double sumct    = 0.0;
          double sumctlin = 0.0;
          // the nonlinear Kaiser loops of the linear term, likewise
          double sumnlk   = 0.0;
          const double alpha2_i = (1 == alpha2) ? galpha2(gg_cross_i[n]) : 0.0;
          const double alpha2_j = (1 == alpha2) ? galpha2(gg_cross_j[n]) : 0.0;
          // each side's A_sel/3, the selection's shift of b1
          const double dsel_i = (1 == sel) ? gsel(gg_cross_i[n])/3.0 : 0.0;
          const double dsel_j = (1 == sel) ? gsel(gg_cross_j[n])/3.0 : 0.0;
          for (int p=0; p<cn->npts; p++) {
            // the Limber measure at this node: the Gauss-Legendre weight
            // (already scaled to its panel by the node builder) times
            // dchi/da over fK^2 - the "da (dchi/da) / fK^2" prefactor of
            // the derivation at the top of this function
            const double fK = cn->data[CN_FK][p];
            const double wt = cn->data[CN_WT][p]*cn->data[CN_DCHIDA][p]/
                              (fK*fK);
            // 0 where either bin's extended-Limber RSD evaluation would
            // leave the distance table (set by stage 2), 1 elsewhere;
            // multiplying by it keeps the node count and summation order
            // fixed instead of branching per node
            const double maskp = MASKP[n][i][p];
            // each side's density coefficient: b1 (WB row 1), or
            // b1 - A_sel/3 with the selection term on - side 0 is bin i,
            // side 1 is bin j, each with its own bias
            const double b1e_i = (1 == sel) ?
              WB[1][0][n][p] - dsel_i : WB[1][0][n][p];
            const double b1e_j = (1 == sel) ?
              WB[1][1][n][p] - dsel_j : WB[1][1][n][p];
            // each side's density kernel: the lens weight W_gal (WB row
            // 0) times that coefficient
            const double dd_i = WB[0][0][n][p]*b1e_i;
            const double dd_j = WB[0][1][n][p]*b1e_j;
            // each side's RSD kernel, tabulated by stage 2; with RSD off
            // KG is NULL, and the ternary keeps the read unreachable
            const double rsd_i = (1 == rsd) ? KG[0][n][i][p] : 0.0;
            const double rsd_j = (1 == rsd) ? KG[1][n][i][p] : 0.0;
            // the full kernel of each bin; the auto work squares one
            // such kernel, a pair multiplies two different ones
            const double K_i = dd_i + rsd_i;
            const double K_j = dd_j + rsd_j;
            // each side's magnification row W_mag*ell_pf_mag*b_mag (WB rows 2 and
            // 3), added to its kernel for the full and linear sums only.
            // With mag = 0 the kernels stay K_i, K_j as they were, so the
            // sums below are the build without magnification bit for bit.
            const double KM_i = (1 == mag) ?
              K_i + WB[2][0][n][p]*ell_pf_mag*WB[3][0][n][p] : K_i;
            const double KM_j = (1 == mag) ?
              K_j + WB[2][1][n][p]*ell_pf_mag*WB[3][1][n][p] : K_j;
            // the redshift-space counterterm (has_alpha2_galaxies): each
            // bin's RSD kernel against the other bin's linear kernel
            // K = W_gal*b1 + W_RSD, half from each side, times k^2
            if (1 == alpha2) {
              const double k  = ell/fK;
              const double ct = 0.5*k*k*(alpha2_j*K_i*rsd_j +
                                         alpha2_i*rsd_i*K_j);
              if (NULL != table) {
                sumct    += wt*maskp*ct*KPL[n][i][p];
              }
              if (NULL != table_lin) {
                sumctlin += wt*maskp*ct*KL[n][i][p];
              }
            }
            // the nonlinear Kaiser loops (nl_kaiser_limber): each bin's
            // density row against the other's RSD row, and the two RSD rows
            if (1 == nlk) {
              double tdt;
              double ttt;
              nl_kaiser_limber(ell/fK, cn->data[CN_GROWFAC][p], &tdt, &ttt);
              const double loop = (dd_i*rsd_j + rsd_i*dd_j)*tdt +
                                  rsd_i*rsd_j*ttt;
              sumnlk += wt*maskp*loop;
            }
            // full or density-only kernels, against the nonlinear
            // spectrum (KP) or the separable linear model (KL): the
            // non-Limber split subtracts these tables, so they must
            // come from exactly these nodes, this mask and this
            // summation order for its high-l cancellation to hold
            if (0 == nonlinear_bias) {
              if (NULL != table) {
                sum    += wt*maskp*KM_i*KM_j*KP[n][i][p];
              }
              if (NULL != table_lin) {
                sumlin += wt*maskp*KM_i*KM_j*KL[n][i][p];
              }
              if (NULL != table_dd) {
                sumdd  += wt*maskp*dd_i*dd_j*KP[n][i][p];
              }
              if (NULL != table_dd_lin) {
                sumddl += wt*maskp*dd_i*dd_j*KL[n][i][p];
              }
              continue;
            }

            // --- one-loop bias (steps 4 and 5 of the derivation) ---
            // The six FPT templates at the Limber wavenumber, with the
            // auto work's sigma4 subtractions (the derivation of those
            // constants lives there). Outside the tables' k range a
            // template is zero, as in the auto work.
            const double PK  = KP[n][i][p];
            const double k   = ell/fK;
            const double lnk = log(k);
            const int in = (lnk >= limbias[0] && lnk <= limbias[1]);
            const int N  = FPTbias.N;
            const double* lb = limbias;
            const double d1d2 = in ?
              interpol1d(FPTbias.tab[FPTBIAS_D1D2], N,
                         lb[0], lb[1], lb[2], lnk) : 0.0;
            const double d2d2 = in ?
              interpol1d(FPTbias.tab[FPTBIAS_D2D2], N, lb[0], lb[1], lb[2], lnk)
                - 2.*s4 : 0.0;
            const double d1s2 = in ?
              interpol1d(FPTbias.tab[FPTBIAS_D1S2], N,
                         lb[0], lb[1], lb[2], lnk) : 0.0;
            const double d2s2 = in ?
              interpol1d(FPTbias.tab[FPTBIAS_D2S2], N, lb[0], lb[1], lb[2], lnk)
                - 4./3.*s4 : 0.0;
            const double s2s2 = in ?
              interpol1d(FPTbias.tab[FPTBIAS_S2S2], N, lb[0], lb[1], lb[2], lnk)
                - 8./9.*s4 : 0.0;
            const double d1p3 = in ?
              interpol1d(FPTbias.tab[FPTBIAS_D1P3], N,
                         lb[0], lb[1], lb[2], lnk) : 0.0;

            // every loop term grows as D^4, D the growth factor at the node
            const double gf = cn->data[CN_GROWFAC][p];
            const double g4 = gf*gf*gf*gf;

            // each side's biases: b1 (WB row 1), then b2, bs2, b3, bK
            const double b1i = WB[1][0][n][p];
            const double b1j = WB[1][1][n][p];
            const double b2i = WO[0][0][n][p];
            const double b2j = WO[0][1][n][p];
            const double bsi = WO[1][0][n][p];
            const double bsj = WO[1][1][n][p];
            const double b3i = WO[2][0][n][p];
            const double b3j = WO[2][1][n][p];
            const double bki = WO[3][0][n][p];
            const double bkj = WO[3][1][n][p];

            // the density weights alone, which the loop terms multiply
            const double wg_i = WB[0][0][n][p];
            const double wg_j = WB[0][1][n][p];

            if (NULL != table) {
              // the pair's one-loop spectrum: each auto coefficient with
              // its two biases shared between the bins (step 4)
              const double loop_ij =
                g4*(0.5*(b1i*b2j + b2i*b1j)*d1d2 + 0.25*b2i*b2j*d2d2 +
                    0.5*(b1i*bsj + bsi*b1j)*d1s2 +
                    0.25*(b2i*bsj + bsi*b2j)*d2s2 + 0.25*bsi*bsj*s2s2 +
                    0.5*(b1i*b3j + b3i*b1j)*d1p3) +
                (b1i*bkj + bki*b1j)*k*k*PK;
              // Magnification keeps the adopted tree-level prescription
              // (the auto work's convention): the galaxy-matter spectrum
              // entering the lensing rows is b1 P_delta, so magnification
              // appears in the KM_i KM_j PK product alone and the loop
              // terms multiply only the density weights.
              //
              // One-loop bias corrections to galaxy-matter also exist at
              // the retained order P_lin^2 - projecting along the line of
              // sight does not raise their perturbative order - but this
              // model does not evaluate them. A modeling choice, not a
              // consequence of order counting.
              sum += wt*maskp*(KM_i*KM_j*PK + wg_i*wg_j*loop_ij);
            }
            if (NULL != table_lin) {
              sumlin += wt*maskp*KM_i*KM_j*KL[n][i][p];
            }
            if (NULL != table_dd) {
              // each bin's own P_g, term by term the spectrum the low-rank
              // factorization builds (step 5): the templates without the
              // sigma4 subtractions, i.e. the subtracted sum plus
              // (sigma4/2) D^4 (b2 + 2 bs2/3)^2 inside the FPT k range,
              // with the factorization's floor as a guard
              const double ci = b2i + (2.0/3.0)*bsi;
              const double cj = b2j + (2.0/3.0)*bsj;

              // each bin's one-loop sum, with the add-back on the FPT range
              const double loop_ii =
                g4*(b1i*b2i*d1d2 + 0.25*b2i*b2i*d2d2 + b1i*bsi*d1s2 +
                    0.5*b2i*bsi*d2s2 + 0.25*bsi*bsi*s2s2 + b1i*b3i*d1p3 +
                    (in ? 0.5*s4*ci*ci : 0.0)) +
                2.0*b1i*bki*k*k*PK;
              const double loop_jj =
                g4*(b1j*b2j*d1d2 + 0.25*b2j*b2j*d2d2 + b1j*bsj*d1s2 +
                    0.5*b2j*bsj*d2s2 + 0.25*bsj*bsj*s2s2 + b1j*b3j*d1p3 +
                    (in ? 0.5*s4*cj*cj : 0.0)) +
                2.0*b1j*bkj*k*k*PK;
              const double Pg_i = fmax(b1e_i*b1e_i*PK + loop_ii,
                                       1.0e-15*b1i*b1i*PK);
              const double Pg_j = fmax(b1e_j*b1e_j*PK + loop_jj,
                                       1.0e-15*b1j*b1j*PK);
              sumdd += wt*maskp*wg_i*wg_j*sqrt(Pg_i*Pg_j);
            }
            if (NULL != table_dd_lin) {
              sumddl += wt*maskp*dd_i*dd_j*KL[n][i][p];
            }
          }

          // add the separate counterterm and velocity-loop sums, then store
          if (1 == alpha2) {
            sum    += sumct;
            sumlin += sumctlin;
          }
          if (1 == nlk) {
            sumlin += sumnlk;
          }
          if (NULL != table) {
            table[n][offset + i] = sum;
          }
          if (NULL != table_lin) {
            table_lin[n][offset + i] = sumlin;
          }
          if (NULL != table_dd) {
            table_dd[n][offset + i] = sumdd;
          }
          if (NULL != table_dd_lin) {
            table_dd_lin[n][offset + i] = sumddl;
          }
        }
      }

      offset += batch;
    }
  }

  free((void*) WB);
  if (NULL != WO) {
    free((void*) WO);
  }
  if (NULL != KG) {
    free((void*) KG);
  }
  free((void*) KP);
  if (NULL != KL) {
    free((void*) KL);
  }
  if (NULL != KPL) {
    free((void*) KPL);
  }
  free((void*) MASKP);
}

// ---------------------------------------------------------------------------
// Cross-pair Limber C_l^gg at explicit multipoles: builds the pair
// nodes, runs the batch above for the full model alone, and releases
// the nodes. The node build is a few thousand chi/growth reads per
// pair - no caching, so there is no invalidation state to maintain.
//
// Parameters:
//   ells - multipole values (length nell)
//   nell - number of multipole values
//   out  - output [gg_cross_npairs][nell]
// ---------------------------------------------------------------------------
void C_gg_cross_tomo_limber_nointerp_ells(
    const double* ells,  // multipole values (length nell)
    const int nell,      // number of multipole values
    double** out         // pair C_l^gg, full model [gg_cross_npairs][nell]
  )
{
  const int npairs = gg_cross_npairs;
  if (npairs <= 0) {
    log_fatal("C_gg_cross_tomo_limber_nointerp_ells needs a pair list");
    exit(1);
  }
  if (nell <= 0) {
    log_fatal("nell = %d must be positive", nell);
    exit(1);
  }
  // the pair panels' Gauss-Legendre rule (gg_pair_glrule: cached,
  // owned there, never freed here)
  const gsl_integration_glfixed_table* w = gg_pair_glrule();

  cosmo_nodes* cn_all =
      (cosmo_nodes*) malloc(sizeof(cosmo_nodes)*npairs);
  if (NULL == cn_all) {
    log_fatal("array allocation failed");
    exit(1);
  }
  for (int n=0; n<npairs; n++) {
    cn_all[n] = create_cosmo_nodes_lens_pair(gg_cross_i[n],
                                             gg_cross_j[n], w);
  }

  C_gg_cross_tomo_limber_work(cn_all, ells, nell, out,
                              NULL, NULL, NULL);

  for (int n=0; n<npairs; n++) {
    free_cosmo_nodes(&cn_all[n]);
  }
  free(cn_all);
}
