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
#include "cosmolike/nonlimber/cosmo2D_nonlimber_fkem.h"
#include "log.c/src/log.h"
#include "cosmolike/nonlimber/cosmo2D_nonlimber.h"
#include "cosmolike/nonlimber/cosmo2D_nonlimber_svd.h"
typedef cfftlog_config config;
static void halo_IA_unsupported(const char* where)
{
  if (1 == get_include_halo_IA()) {
    log_fatal("include_halo_IA = 1 is not implemented in %s", where);
    exit(1);
  }
}

// ---------------------------------------------------------------------------
// Non-Limber galaxy clustering C_l via the FFTLog algorithm: C_cl_tomo,
// defined after its worker C_cl_tomo_core (whose header follows this one).
//
// At low multipoles (l < LMAX_NOLIMBER), the Limber approximation breaks
// down for galaxy clustering: the lens redshift distributions are narrow
// and the radial kernels oscillate on scales comparable to the kernel
// width. FFTLog computes the exact (non-Limber) projection integral by
// recasting the double-Bessel integral as a convolution evaluable via FFT.
//
// The result is combined with the Limber C_l. With N[X] the FFTLog
// (non-Limber) projection of a contribution X and L[X] its Limber
// projection, the default (use_nonlinear_kaiser_GG = 0) combination is
//
//   Cl[i][l] = N[lin] + L[halofit] - L[lin].
//
// The last two terms replace the linear spectrum of FFTLog by the
// nonlinear one of Limber: L[lin] cancels N[lin] at high l, leaving the
// nonlinear Limber value. Both Limber terms come from one batched call
// (C_gg_tomo_limber_nl_lin_nointerp_ells at l = 0..LMAX_NOLIMBER-1).
//
// With the nonlinear Kaiser flag on, the FFTLog term also carries the
// one-loop velocity rows and the subtracted linear term their Limber
// limit: N[lin + loop] + L[halofit] - L[lin + loop] (nl_kaiser_limber
// derives it). The inherited L[halofit] baseline stays - the specified
// velocity-spectrum extension, not a full nonlinear redshift-space model.
//
// The FFTLog term needs separable growth, P(k; z1, z2) = D(z1)*D(z2)*
// P_lin(k, a_piv)/D(a_piv)^2 anchored per lens bin at
// a_piv = 1/(1 + zmean(bin)), so the subtracted Limber term uses the
// identical separable form; with P_lin(k, a) in the subtracted term the
// pair never cancels at high l. The scale-dependent part of the growth
// is carried by the Limber P_delta term.
//
// Size of the non-separability: CAMB's P_lin(k, a) has scale-dependent
// growth (massive neutrinos); at the wavenumbers of l ~ 100 and z = 0.3
// to 1, D^2 ratios differ from P_lin(k, a)/P_lin(k, a_piv) by 0.7% to 1.6%.
//
// Algorithm overview:
//   1. Build the log-spaced chi grid (chi_min..chi_max, in Mpc)
//   2. Evaluate the three radial weight functions per lens bin:
//        fx[i][0] = chi * n(z) * D(a) * (H/H0) * b1   (galaxy density)
//        fx[i][1] = -chi * n(z) * D(a) * (H/H0) * f    (RSD velocity)
//        fx[i][2] = (W_mag / fK / real_coverH0^2) * D   (magnification)
//      Magnification is skipped when |bmag| <= 1e-12 in every bin.
//      The RSD component is zero unless include_RSD_GG = 1 and the HOD is
//      off, the gate of the Limber terms it is paired with.
//      A nonzero selection coefficient turns b1 into b1 - A_sel/3 and f
//      into f + A_sel (has_selection_galaxies).
//      All three are nonzero on the Limber integration range of the lens
//      bin, z in [1/amax_lens - 1, 1/amin_lens - 1], the range of the two
//      Limber terms of step 6. With bmag != 0 that range reaches down to
//      the lowest source redshift, because W_mag has support in front of
//      the lens galaxies. On the n(z) support alone the FFTLog term would
//      miss the foreground magnification x magnification power that the
//      linear Limber term keeps, and the pair would not cancel at high l
//      (C_gs_tomo uses the same range for its lens rows).
//   3. Phase 1 (cfftlog_ells_p1): forward FFT, ell-independent, done once
//   4. Phase 2 (cfftlog_ells_p2): ell-dependent inverse transform,
//      called in blocks of BLOCK=16 multipoles with early termination
//   5. For each block, assemble the integrand:
//        F = Fy_density + Fy_RSD + bmag * l*(l+1) * Fy_mag / y^2
//      and integrate:
//        Cl_fftlog = (2/pi) * dlnk * sum_q[ F^2 * (k*c/H0)^3
//                                           * P_lin(k, a_piv) / D(a_piv)^2 ]
//      with a_piv = 1/(1 + zmean) per bin (1 with the separable anchor
//      off); the kernels carry D(a), hence the 1/D(a_piv)^2.
//      With a nonzero redshift-space counterterm alpha_2, F^2 gains
//      alpha_2 k^2 (Fy_density + Fy_RSD) Fy_RSD (has_alpha2_galaxies).
//      With the nonlinear Kaiser flag on, the sum also gains the loop
//      velocity terms of nl_kaiser_loop, built from the extra D^2 and
//      D^3 rows of nl_kaiser_rows.
//   6. Combine: Cl = Cl_fftlog + Cl_limber(P_NL) - Cl_limber(P_lin),
//      the flag-dependent combination written above.
//   7. Early exit: after each block, check |Cl_nolimber/Cl_limber - 1| < tol
//      at the block's last multipole (agreement with the Limber
//      continuation there, not a quadrature error estimate). Once a bin
//      agrees, its remaining multipoles below LMAX_NOLIMBER take the
//      Limber values (the batch below LMIN_tab, the table
//      C_gg_tomo_limber above). C_gg_tomo_ells disables this exit (tol = 0).
//
// Only auto-correlations (ni = nj) are supported.
//
// Cache invalidation: the static work arrays of C_cl_tomo_core (x, fx,
// the shared y_rows, the one-block Fy_pool, CLnl, CLlin, lx) and cfg
// rebuild when a buffer is missing or when Ntable.random, the cap,
// the lens bin count (nbins), the number of radial kernel rows (SIZE1)
// or the number of distance samples per row (nchi) changes.
// Kernels and transforms are recomputed at every call (the caller
// caches the output instead).
//
// Parameters:
//   Cl  - output array Cl[nbins][LMAX_NOLIMBER]: non-Limber C_l per lens bin
//   tol - convergence tolerance for switching to Limber (w_gg_tomo passes
//         nonlimber_tolerance_gg(), 0.002 by default); tol <= 0 disables
//         the exit
//
// Returns:
//   nothing; the result is written into Cl
// ---------------------------------------------------------------------------
// The FFTLog machinery of C_cl_tomo on runs of integer multipoles: run r
// covers l = runs[2r] .. runs[2r+1] - 1, the runs ascend, and none is longer
// than the block of 16. The early-exit test runs at the last multipole of
// each run, per lens bin, and the loop stops once every bin has converged.
//
// C_cl_tomo hands it blocks of 16 from 0 to LMAX_NOLIMBER - 1; the Fourier
// C_gg_tomo_ells only the integers next to its band centers, so the Limber
// terms, inverse transforms and y-sums run at those few multipoles only.
//
// Parameters:
//   Cl    - out [clustering_nbin][>= LMAX_NOLIMBER]: the non-Limber C_l
//           at the run multipoles a bin reached before converging
//   LMAX  - out [clustering_nbin]: the end of the run in which the bin
//           converged (its freeze point), LMAX_NOLIMBER if it never did
//   tol   - early-exit tolerance on |C_l / C_l^limber(P_delta) - 1|;
//           tol <= 0 disables the exit (every run is computed)
//   runs  - the runs, [2*nruns] (see above)
//   nruns - number of runs
//
// Returns:
//   CLnl, the Limber C_l(P_delta) at the run multipoles, indexed
//   CLnl[i][l] (static: valid until the next call)
// ---------------------------------------------------------------------------
static double** C_cl_tomo_core(
    double* const* const Cl,  // out: non-Limber C_l^gg
                              // [nbins][>= LMAX_NOLIMBER]
    int* const LMAX,          // out: freeze point of each bin [nbins]
    const double tol,         // early-exit tolerance
    const int* const runs,    // runs of multipoles [2*nruns]
    const int nruns           // number of runs
  )
{
  static uint64_t cache[MAX_SIZE_ARRAYS];
  static double* x = NULL;
  static double*** fx= NULL;
  static double*** y = NULL;
  static double** y_rows = NULL;   // absolute multipole pointers
  static double** y_pool = NULL;   // grid data [BLOCK][nchi]
  static double**** Fy = NULL;
  static double**** Fy_pool = NULL;
  static double** CLnl = NULL;
  static double** CLlin = NULL;
  static double* lx = NULL;
  static config cfg[3];

  const int nbins = redshift.clustering_nbin;
  const int nchi  = Ntable.NL_Nchi;
  const int BLOCK = 16;
  // the log-spaced chi grid divides by nchi - 1
  if (nchi < 2) {
    log_fatal("non-Limber chi grid needs at least two nodes");
    exit(1);
  }
  // the nonlinear Kaiser rows (nl_kaiser_rows): bin i's D^2 row is nbins + i,
  // its D^3 row 2 nbins + i; they need the RSD row, so follow its gate (below)
  const int nlk = (1 == use_nonlinear_kaiser_GG &&
                   1 == include_RSD_GG &&
                   0 == include_HOD_GX) ? 1 : 0;
  const int SIZE1 = (1 == nlk) ? 3*nbins : nbins; // radial rows

  // the pools below have one row per lens bin (nbins) or per radial row
  // (SIZE1): the sizes their allocations use, compared directly
  if (NULL == x ||
      NULL == y ||
      NULL == y_rows ||
      NULL == y_pool ||
      NULL == Fy ||
      NULL == Fy_pool ||
      NULL == fx ||
      fdiff2(cache[0], Ntable.random) ||
      cache[1] != (uint64_t) nbins ||
      cache[2] != (uint64_t) SIZE1 ||
      cache[3] != (uint64_t) limits.LMAX_NOLIMBER ||
      cache[4] != (uint64_t) nchi)
  {
    if (NULL != x) {
      free((void*) x);
    }
    x =  (double*) malloc1d(nchi);
    if (NULL != y_rows) {
      free((void*) y_rows);
    }
    if (NULL != y_pool) {
      free((void*) y_pool);
    }
    // Every radial row shares the grid (k+1)/x[nchi-1-q] at multipole k.
    // y_rows holds one pointer per multipole, while y_pool stores only
    // BLOCK grids of nchi samples. Each block repoints y_rows[k] to
    // its pool row, which the transform fills once and consumers read.
    y_rows = (double**) malloc1d_generic(limits.LMAX_NOLIMBER, sizeof(*y_rows));
    y_pool = (double**) malloc2d(BLOCK, nchi);
    if (NULL != y) {
      free((void*) y);
    }
    y = (double***) malloc1d_generic(SIZE1, sizeof(*y));
    for (int i=0; i<SIZE1; i++) {
      y[i] = y_rows;
    }
    // Similarly, Fy uses one pointer per absolute multipole and keeps
    // transform values for just the current block in Fy_pool.
    if (NULL != Fy_pool) {
      free((void*) Fy_pool);
    }
    Fy_pool = (double****) malloc4d(SIZE1, 3, BLOCK, nchi);
    if (NULL != Fy) {
      free((void*) Fy);
    }
    Fy = (double****) malloc3d_ptr(SIZE1, 3,
                                  limits.LMAX_NOLIMBER);
    if (NULL != fx) {
      free((void*) fx);
    }
    fx = (double***) malloc3d(SIZE1,3,nchi);
    if (NULL != CLnl) {
      free((void*) CLnl);
    }
    CLnl = (double**) malloc2d(nbins, limits.LMAX_NOLIMBER);
    if (NULL != CLlin) {
      free((void*) CLlin);
    }
    CLlin = (double**) malloc2d(nbins, limits.LMAX_NOLIMBER);
    if (NULL != lx) {
      free((void*) lx);
    }
    lx = (double*) malloc1d(limits.LMAX_NOLIMBER);
    // FFTLog computes the Bessel convolution of these integrals with a
    // circular FFT, and a circular FFT is periodic: whatever leaks past
    // one end of the chi array re-enters at the other (wrap-around
    // aliasing). The zero-padding N_pad is the guard band that absorbs
    // that leakage. What protects the integral is the guard band's
    // log-length N_pad*dlnchi, not its point count: the chi range is
    // fixed, so dlnchi shrinks like 1/nchi when the accuracy boost
    // raises nchi = Ntable.NL_Nchi, and a constant N_pad would shrink
    // the guard band until the long low-ell kernel tails wrap into the
    // non-Limber C_gg at large accuracy boosts. Scaling N_pad with nchi
    // keeps the guard band at the log-length these constants give at the
    // unboosted grid, nchi = 512, where the formulas return exactly 200
    // and 500.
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
    cache[2] = (uint64_t) SIZE1;
    cache[3] = (uint64_t) limits.LMAX_NOLIMBER;
    cache[4] = (uint64_t) nchi;
  }
  // chi() returns comoving distance in c/H0 units, and real_coverH0 =
  // coverH0/h0 = 2997.92458/h0 is c/H0 in Mpc, so chi_min/chi_max are in
  // Mpc (matching the [Mpc^-2] kernels below). The z = 0.002..NL_zmax
  // window defines the log-spaced FFTLog chi grid; it covers the radial
  // kernels' support from z ~ 0 up to the highest lens redshifts.
  const double real_coverH0 = cosmology.coverH0/cosmology.h0;
  const double chi_min = chi(1./(1.0 + 0.002))*real_coverH0; // Mpc
  const double chi_max =
    chi(1./(1.0 + Ntable.NL_zmax))*real_coverH0; // Mpc
  const double dlnchi  = log(chi_max/chi_min) / ((double) nchi - 1.0);
  const double dlnk    = dlnchi;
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
    if (runs[2*r] < 0 || runs[2*r+1] > limits.LMAX_NOLIMBER ||
        runs[2*r+1] <= runs[2*r] || runs[2*r+1] - runs[2*r] > BLOCK ||
        (r > 0 && runs[2*r] < runs[2*r-1])) {
      log_fatal("bad multipole run %d: [%d, %d)", r, runs[2*r], runs[2*r+1]);
      exit(1);
    }
  }

  // Limber terms at the multipoles of the runs, batched in one pass: full
  // model (P_delta) and the linear counterpart of the FFTLog term. They
  // share the nodes, the radial weights and the RSD kernel (the a_chi and
  // W_RSD lookups that dominate the cost), which one call computes once
  // for both. Indexed CLnl[i][l], CLlin[i][l] (other l are not written).
  int nlx = 0;
  for (int r=0; r<nruns; r++) {
    for (int l=runs[2*r]; l<runs[2*r+1]; l++) {
      lx[nlx++] = (double) l;
    }
  }
  {
    double** tnl  = (double**) malloc2d(nbins, nlx);
    double** tlin = (double**) malloc2d(nbins, nlx);
    gg_kwin.per_bin = 1; // the bin's step, as the FFTLog sum (gg_kwin)
    C_gg_tomo_limber_nl_lin_nointerp_ells(lx, nlx, nbins, tnl, tlin);
    gg_kwin.per_bin = 0;
    for (int i=0; i<nbins; i++) {
      for (int m=0; m<nlx; m++) {
        const int l = (int) lx[m];
        CLnl[i][l]  = tnl[i][m];
        CLlin[i][l] = tlin[i][m];
      }
    }
    free((void*) tnl);
    free((void*) tlin);
  }

  double zlo[nbins]; // Limber lens range (see the header comment)
  double zhi[nbins];
  for (int i=0; i<nbins; i++) {
    zlo[i] = 1./amax_lens(i) - 1.;
    zhi[i] = 1./amin_lens(i) - 1.;
  }
  // The RSD slot follows the gate of the two Limber terms it is paired
  // with (C_gg_tomo_limber_linpsopt_nointerp_ells: include_RSD_GG and no
  // HOD); an RSD row the Limber terms lack would not cancel at high l
  const int rsd = (1 == include_RSD_GG && 0 == include_HOD_GX) ? 1 : 0;
  // the redshift-space counterterm, each bin's alpha_2 (has_alpha2_galaxies)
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
        nl_kaiser_rows(fx, i, nbins + i, 2*nbins + i, j, D);
      }
    }
  }

  int is_bmag_zero = 1;
  for (int i=0; i<nbins; i++) {
    if (fabs(gbmag(0.,i)) > 1.e-12) {
      is_bmag_zero = 0;
    }
  }

  // Keep the transform shape stable across gg and gs calls. The activity
  // mask below skips slot 2 when its contribution is below the existing
  // threshold, while retaining the three-slot stride of toutfwd.
  const int SIZE2 = 3;
  int Nmax = 0;
  int N[SIZE2][3];
  for(int j=0; j<SIZE2; j++) {
    N[j][0] = cfg[j].N_pad;
    N[j][1] = nchi;
    // Round up to the next FFT-friendly even size whose only prime factors
    // are 2, 3, 5 or 7. The extra elements are zero-padded in
    // cfftlog_ells_p1 and do not affect the convolution result; the
    // selection story lives with next_even_fft_size_radix7 in basics.c.
    //
    // The length must fit the int slot N[j][2], so a size beyond INT_MAX
    // is rejected instead of truncated in the cast. The 2L keeps the
    // request arithmetic in long: N[j][0] and N[j][1] are int, and an int
    // product would overflow (undefined behavior) before the widening
    // assignment and before the INT_MAX guard could run.
    long raw = 2L*N[j][0] + N[j][1];
    long nfft = next_even_fft_size_radix7(raw);
    if (nfft > INT_MAX) {
      log_fatal("C_cl_tomo_core: even FFT length %ld exceeds INT_MAX", nfft);
      exit(1);
    }
    N[j][2] = (int) nfft;
    if (N[j][2] > Nmax) {
      Nmax = N[j][2];
    }
  }

  fftw_complex** toutfwd =
      (fftw_complex**) malloc2d_fftwc(SIZE1*SIZE2, Nmax/2+1);

  double** eta_m = (double**) malloc2d(SIZE2, Nmax/2+1);

  // FKEM pivot: the separable linear spectrum is anchored per lens bin at
  // a_piv = 1/(1 + zmean(bin)), where the separable form is exact; the
  // residual of the separable-growth approximation then grows only across
  // the bin width instead of from z = 0 (it matters when growth is scale
  // dependent: massive neutrinos). growfac(1) = 1, so the
  // COSMO2D_FKEM_PIVOT_Z0 fallback reproduces the z = 0 anchor exactly.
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

  // The loop rows have no magnification slot. Inactive slot 2 must also
  // be marked for ordinary rows, since SIZE2 always includes it.
  int** active = (int**) malloc2d_int(SIZE1, SIZE2);
  for (int i=0; i<SIZE1; i++) {
    active[i][0] = 1;
    active[i][1] = 1;
    active[i][2] = i < nbins && 0 == is_bmag_zero;
  }
  double*** tmpl = NULL; // the loop templates of a block [4][BLOCK][nchi]
  if (1 == nlk) {
    tmpl = (double***) malloc3d(4, BLOCK, nchi);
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

  int converged[nbins];
  for (int i=0; i<nbins; i++) {
    converged[i] = 0;
    LMAX[i] = limits.LMAX_NOLIMBER;
  }
  int all_done = 0;
  int row_done[SIZE1]; // per radial row: the loop rows follow their bin
  // Reuse one radial row per worker across the multipole blocks.
#ifdef _OPENMP
  const int nthreads = omp_get_max_threads();
#else
  const int nthreads = 1;
#endif

  double** rowbuf = (double**) malloc2d(nthreads, nchi);

  for (int r=0; r<nruns && !all_done; r++)
  {
    const int ks = runs[2*r];
    const int ke = runs[2*r+1];

    for (int i=0; i<SIZE1; i++) {
      row_done[i] = converged[i % nbins];
    }
    for (int i=0; i<SIZE1; i++) {
      for (int j=0; j<3; j++) {
        for (int k=ks; k<ke; k++) {
          Fy[i][j][k] = Fy_pool[i][j][k - ks];
        }
      }
    }
    // Point the current multipoles at the shared grid rows p2 fills.
    // Each multipole k in [ks, ke) now uses pool row k - ks.
    for (int k=ks; k<ke; k++) {
      y_rows[k] = y_pool[k - ks];
    }
    cfftlog_ells_p2((double* const) x,
                     nchi,
                     cfg,
                     limits.LMAX_NOLIMBER,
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
    if (1 == nlk) {
      nl_kaiser_templates_block(y[0], ks, ke, nchi, real_coverH0, tmpl);
    }
    // A coefficient below the magnification threshold may still be
    // nonzero. Keep the zero supplied by p2 explicit at the assembly
    // boundary because the next loop reads this slot unconditionally.
    if (0 != is_bmag_zero) {
      for (int i=0; i<nbins; i++) {
        const int kk = (ke < LMAX[i]) ? ke : LMAX[i];
        for (int k=ks; k<kk; k++) {
          for (int q=0; q<nchi; q++) {
            Fy[i][2][k][q] = 0.0;
          }
        }
      }
    }

    #pragma omp parallel for collapse(2) schedule(static)
    for (int i=0; i<nbins; i++) {
      for (int k=ks; k<ke; k++) {
        if (converged[i] || k >= LMAX[i]) {
          continue;
        }
#ifdef _OPENMP
        double* const row = rowbuf[omp_get_thread_num()];
#else
        double* const row = rowbuf[0];
#endif
        for (int q=0; q<nchi; q++) {
          const double ell_prefactor = k * (k + 1.);
          const double ty    = y[i][k][q];
          const double k1cH0 = ty*real_coverH0;
          // bmag is per-bin only (BMAG_PER_BIN is the one supported model,
          // where gbmag ignores z), so z = 0 is exact at every chi node
          const double bmag = gbmag(0.,i);
          const double F = Fy[i][0][k][q] + Fy[i][1][k][q] +
                           bmag*ell_prefactor*Fy[i][2][k][q]/(ty*ty);
          const double plin = p_lin(k1cH0, apiv[i]);
          row[q] = F*F*(k1cH0*k1cH0*k1cH0)*plin*invgf2piv[i];
          if (1 == alpha2) {
            // the counterterm (has_alpha2_galaxies): alpha_2 k^2 Delta1 R,
            // with the linear transfer Delta1 = density + RSD rows and R the
            // RSD row, on the same separable spectrum
            const double R = Fy[i][1][k][q];
            const double delta1 = Fy[i][0][k][q] + R;
            const double ct = alpha2_bin[i]*k1cH0*k1cH0*delta1*R;
            row[q] += ct*(k1cH0*k1cH0*k1cH0)*plin*invgf2piv[i];
          }
          if (1 == nlk) {
            // the one-loop velocity spectra (nl_kaiser_loop)
            const double v[6] = {Fy[i][0][k][q], Fy[i][1][k][q],
                                 Fy[nbins + i][0][k][q],
                                 Fy[nbins + i][1][k][q],
                                 Fy[2*nbins + i][0][k][q],
                                 Fy[2*nbins + i][1][k][q]};
            const double t[4] = {tmpl[0][k - ks][q], tmpl[1][k - ks][q],
                                 tmpl[2][k - ks][q], tmpl[3][k - ks][q]};
            row[q] += nl_kaiser_loop(v, v, t)*(k1cH0*k1cH0*k1cH0);
          }
          if (1 == gg_kwin.active) { // the bin's step (see gg_kwin)
            row[q] *= gg_kwin_pass(k1cH0, gg_kwin.Kbin[i]);
          }
        }
        const double tcl = simd_array_sum(row, nchi);
        Cl[i][k] = tcl * dlnk * 2. / M_PI + CLnl[i][k] - CLlin[i][k];
      }
    }
    for (int i=0; i<nbins; i++) {
      if (converged[i] || ks >= LMAX[i]) {
        continue;
      }
      const int kk = (ke < LMAX[i]) ? ke : LMAX[i];
      const int L = kk - 1; // compare Limber at this block's highest ell
      const double denom = CLnl[i][L];
      if (fabs(denom) > 1e-300) {
        const double dev = Cl[i][L] / denom - 1.0;
        if (isfinite(dev) && fabs(dev) < tol) {
          converged[i] = 1;
          LMAX[i] = kk;
        }
      }
    }
    all_done = 1;

    for (int i=0; i<nbins; i++) {
      if (!converged[i]) {
        all_done = 0;
      }
    }
  }

  free(rowbuf);
  free((void*) toutfwd);
  free((void*) eta_m);
  free(active);
  if (NULL != tmpl) {
    free((void*) tmpl);
  }
  return CLnl;
}

void C_cl_tomo(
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
  const int LNL   = limits.LMAX_NOLIMBER;
  const int nbins = redshift.clustering_nbin;
  if (LNL <= 0 || nbins <= 0) {
    log_fatal("C_cl_tomo: invalid lmax = %d or lens bins = %d", LNL, nbins);
    exit(1);
  }
  const int BLOCK = 16; // C_cl_tomo_core's per-block arrays
  const int nruns = (LNL + BLOCK - 1)/BLOCK;
  int runs[2*nruns];
  for (int r=0; r<nruns; r++) {
    runs[2*r]   = r*BLOCK;
    runs[2*r+1] = ((r + 1)*BLOCK < LNL) ? (r + 1)*BLOCK : LNL;
  }
  int LMAX[nbins];
  double** CLnl = C_cl_tomo_core(Cl, LMAX, tol, runs, nruns);

  // Limber continuation of converged bins: the Limber-path values (the
  // batch up to LMIN_tab, the interpolation table above)
  for (int i=0; i<nbins; i++) {
    for (int k=LMAX[i]; k<LNL; k++) {
      Cl[i][k] = (k > limits.LMIN_tab) ? C_gg_tomo_limber(k, i, i) : CLnl[i][k];
    }
  }
}


static void C_gg_tomo_fkem_pairs_ells(
    const double* ells,  // array of multipole values (length nell)
    const int nell,      // number of multipole values
    const int NSIZE,     // number of gg power spectra (= clustering_nbin)
    double** out         // out: C_l^gg at the band centers [NSIZE][nell]
  );

// ---------------------------------------------------------------------------
// Galaxy clustering C_l^gg (auto spectra) at arbitrary multipoles, with
// the non-Limber correction below the active engine's cap. The
// Fourier-space data vectors call it (generic_interface.hpp,
// like.adopt_limber[LIMBER_GG] = 0): their multipoles like.ell are band
// centers, not integers. The gg counterpart of C_gs_tomo_ells.
//
// The function dispatches first - the low-rank twin (in
// cosmo2D_nonlimber_svd.c), or the FKEM twin with cross pairs (the FKEM
// WITH CROSS PAIRS section below) - and the twins document
// only their differences. The protocol all three share: at a band center
// l the result is the exact Limber value at l plus the non-Limber
// correction interpolated linearly between the two integers around l,
//
//   C(l)  = C^limber(l) + (1 - t)*dC(l0) + t*dC(l0 + 1)
//   dC(n) = C^nonlimber(n) - C^limber(n),   l0 = floor(l),  t = l - l0.
//
// Everything is computed at the multipoles it is needed, never tabulated:
// C^limber at the band centers (C_gg_tomo_limber_nointerp_ells), and
// C^nonlimber and C^limber at the integers l0, l0 + 1 only, through the
// non-Limber core (its Limber P_delta values there are exact too).
//
// No early exit: the core runs with tol = 0, so every bin gets its exact
// dC at every needed integer. The real-space early exit (freeze a bin once
// |dC/C^limber| < tol, then take Limber) is a truncation error of that size,
// and the band centers see it in chi2, most for narrow lens bins. With
// ~2 integers per band center below the cap, computing them all costs little.
//
// Band centers with l < 1 or l >= cap - 1 keep the Limber value (the cap:
// limits.LMAX_NOLIMBER here, lowrank_DD_GG_lmax in the low-rank twin).
//
// Parameters:
//   ells  - multipole values, length nell (band centers; need not be integers)
//   nell  - number of multipole values
//   NSIZE - number of gg power spectra (= clustering_nbin)
//   out   - out: C_l^gg at the band centers [NSIZE][nell], indexed
//           out[nz][i]
//
// Returns:
//   nothing; the result is written into out
// ---------------------------------------------------------------------------
void C_gg_tomo_ells(
    const double* ells,  // array of multipole values (length nell)
    const int nell,      // number of multipole values
    const int NSIZE,     // number of gg power spectra (= clustering_nbin)
    double** out         // out: C_l^gg at the band centers [NSIZE][nell]
  )
{
  // Validation: one auto spectrum per lens bin.
  if (NSIZE <= 0 || NSIZE != redshift.clustering_nbin) {
    log_fatal(
        "C_gg_tomo_ells: NSIZE = %d, expected %d",
        NSIZE, redshift.clustering_nbin);
    exit(1);
  }
  // the low-rank DD path, with its own cap (twin in cosmo2D_nonlimber_svd.c)
  if (1 == use_lowrank_DD_GG) {
    C_gg_tomo_lowrank_ells(ells, nell, NSIZE, out);
    return;
  }
  // installed cross pairs go to the FKEM twin of the FKEM WITH CROSS PAIRS
  // section below; a project without pairs stays in this function
  if (get_gg_cross_npairs() > 0) {
    C_gg_tomo_fkem_pairs_ells(ells, nell, NSIZE, out);
    return;
  }
  const int LNL   = limits.LMAX_NOLIMBER;
  const int BLOCK = 16; // C_cl_tomo_core's per-block arrays
  C_gg_tomo_limber_nointerp_ells(ells, nell, NSIZE, out);

  // the integers next to every corrected band center, as runs of
  // consecutive multipoles no longer than a block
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
  int* runs = (int*) malloc1d_int(2*LNL);
  int nruns = 0;
  for (int l=0; l<LNL; l++) {
    if (!need[l]) {
      continue;
    }
    if (nruns > 0 && runs[2*nruns-1] == l &&
        runs[2*nruns-1] - runs[2*nruns-2] < BLOCK) {
      runs[2*nruns-1] = l + 1;  // extends the open run
    }
    else {
      runs[2*nruns]   = l;
      runs[2*nruns+1] = l + 1;
      nruns++;
    }
  }
  if (0 == nruns) {
    free(need);
    free(runs);
    return;
  }

  double** Cnl = (double**) malloc2d(NSIZE, LNL);
  int LMAX[NSIZE];
  double** CLnl = C_cl_tomo_core(Cnl, LMAX, 0.0, runs, nruns);

  for (int nz=0; nz<NSIZE; nz++) {
    for (int i=0; i<nell; i++) {
      if (ells[i] >= 1.0 && ells[i] < LNL - 1.0) {
        const int l0 = (int) floor(ells[i]);
        const double t = ells[i] - l0;
        // (tol = 0: no bin freezes, LMAX[nz] = LMAX_NOLIMBER)
        const double d0 = (l0 < LMAX[nz]) ?
          Cnl[nz][l0] - CLnl[nz][l0] : 0.0;
        const double d1 = (l0 + 1 < LMAX[nz]) ?
          Cnl[nz][l0 + 1] - CLnl[nz][l0 + 1] : 0.0;
        out[nz][i] += (1.0 - t)*d0 + t*d1;
      }
    }
  }
  free((void*) Cnl);
  free(need);
  free(runs);
}

// ---------------------------------------------------------------------------
// Non-Limber galaxy-galaxy lensing angular power spectrum C_l^gs at every
// integer multipole l < limits.LMAX_NOLIMBER, for every lens-source pair:
// C_gs_tomo, defined after its worker C_gs_tomo_core (whose header follows
// this one).
//
// The Limber approximation replaces the product of two spherical Bessel
// functions in the exact projection by a delta function at k*chi = l + 1/2.
// It fails at low l when the lens and source kernels overlap in redshift:
// the pairs with lens bin = source bin, and the pairs whose source bin lies
// in front of the lens bin (their signal is the intrinsic alignment of the
// sources times the lens density, two narrow kernels, as in C_gg). The
// exact projection uses the split of Fang, Krause, Eifler & MacCrann
// (arXiv:1911.11947, Sec. 4.2):
//
//   C_l = C_l^fftlog(P_lin) + C_l^limber(P_delta) - C_l^limber(P_lin)
//
// The first term is the exact projection of the linear power spectrum with
// separable growth, P(k; z1, z2) = D(z1)*D(z2)/D(z_piv)^2 *
// P_lin(k, z_piv) anchored per lens bin at z_piv = zmean(bin). The last two
// terms add in Limber what linear theory misses (nonlinear P_delta, one-loop
// galaxy bias, TATT terms beyond the linear amplitude C1). The third term
// uses the same separable spectrum as the first, so the two cancel at
// high l and C_l returns to the Limber C_l^limber(P_delta).
//
// EXACT (FFTLOG) TERM:
//
//   C_l^fftlog = (2/pi) * INT dlnk k^3 P_lin(k, a_piv)/D(a_piv)^2 *
//                F_lens(k) * F_src(k)
//
//   F_lens(k) = INT dlnchi fx_dens(chi) j_l(k chi)
//             + INT dlnchi fx_rsd(chi) j_l''(k chi)
//             + bmag * l(l+1)/k^2 * INT dlnchi fx_mag(chi) j_l(k chi)
//   F_src(k)  = sqrt((l-1) l (l+1) (l+2))/k^2
//               * INT dlnchi fx_src(chi) j_l(k chi)
//
//   with the radial kernels (chi in c/H0 units, W_* from radial_weights.c;
//   k in 1/Mpc on the FFTLog grid, so fx_mag and fx_src carry
//   1/real_coverH0^2, real_coverH0 = c/H0 in Mpc, and are in Mpc^-2)
//     fx_dens =  chi * n_lens(z) * D * (H/H0) * b1
//     fx_rsd  = -chi * n_lens(z) * D * (H/H0) * f
//               (zero unless include_RSD_GS)
//     fx_mag  = (W_mag / chi) * D / real_coverH0^2
//     fx_src  = ((W_kappa - W_source*C1) / chi) * D / real_coverH0^2
//
//   Lensing and the linear (NLA) intrinsic alignment share the spin-2 radial
//   structure j_l(k chi)/(k chi)^2, so one source kernel carries both: the
//   exact counterpart of the (WK - WS*C1) factor of the NLA integrand core.
//   The IA piece does not grow with D because C1 carries 1/D. Replacing j_l
//   in F_src by the Limber delta function gives back the Limber prefactor
//   sqrt((l-1) l (l+1) (l+2))/(l + 1/2)^2.
//
// ALGORITHM:
//   1. Radial kernels on a log-spaced chi grid (z = 0.002 to Ntable.NL_zmax,
//      Ntable.NL_Nchi points). Rows 0..nlens-1 are the lens bins (slots
//      density, RSD, magnification, as in C_cl_tomo); the source bins are
//      rows nlens..nlens+nsrc-1 (slot 2 only; slots 0 and 1 stay zero).
//   2. The two Limber terms at l = 0..LMAX_NOLIMBER-1 with the batched
//      integrator of the Limber path, one pass for both
//      (C_gs_tomo_limber_nl_lin_nointerp_ells: P_delta and the separable
//      linear spectrum). The P_delta term is therefore bit-identical to what
//      w_gammat_tomo uses when like.adopt_limber[LIMBER_GS] = 1.
//   3. cfftlog_ells_p1: forward FFT of every row (independent of l, done once).
//   4. Blocks of BLOCK = 16 multipoles: cfftlog_ells_p2 computes the Hankel
//      transforms of every active row; k^3 P_lin(k) is tabulated per lens
//      bin and (l, y), since each lens bin has its own FKEM pivot, and
//      shared by that bin's pairs; 1/y^2 is tabulated once per (l, y)
//      (y is the same for every row);
//      each pair sums F_lens*F_src*k^3*P_lin over the y grid.
//   5. Early exit: at the last multipole L of each block, a pair with
//      |C_L / C_L^limber(P_delta) - 1| < tol is frozen. A radial row is
//      skipped in later blocks once every pair that uses it is frozen.
//   6. The multipoles of a frozen pair, from its freeze point up to
//      LMAX_NOLIMBER - 1, take the Limber-path values: the batch below
//      LMIN_tab, the interpolation table (C_gs_tomo_limber_fill) above.
//
//   Steps 1-5 live in C_gs_tomo_core, which works on runs of integer
//   multipoles: C_gs_tomo (defined after it, below) hands it blocks of
//   16 from 0 to LMAX_NOLIMBER - 1, the Fourier-space C_gs_tomo_ells
//   only the integers next to its band centers.
//
//   Example (lsst_y1 3x2pt fiducial, 25 pairs, tol = 0.01): the 10 pairs with
//   the lens bin in front of the source bin freeze at l = 16 or 32; the 5
//   pairs with lens bin = source bin between l = 32 and l = 128; 8 of the 10
//   pairs with the source bin in front never freeze and run to l = 149.
//
// DIFFERENCES FROM C_cl_tomo (the galaxy clustering counterpart):
//   - Lens rows are nonzero on the Limber integration range of the lens bin,
//     z in [1/amax_lens - 1, 1/amin_lens - 1], as in C_cl_tomo (its step 2:
//     with bmag != 0 the magnification row needs the foreground to cancel).
//   - Convergence is tested per lens-source pair, not per bin.
//   - SIZE2 = 3 in both gg and gs: the broad source kernel uses slot 2,
//     which has the wide N_pad guard band. The gg activity mask skips
//     that slot when its magnification contribution is inactive.
//
// The projects' data-vector tests (tests/data_vector/test_nonlimber_ggl.py;
// test_nonlimber.py in des_y6) compare the data vectors with and without
// this function.
//
// Cache invalidation: the chi grid, work arrays and FFT configuration are
// static and rebuilt when Ntable.random, the multipole cap, the radial
// row count, the number of distance samples per row (nchi) or
// tomo.ggl_Npowerspectra changes. Kernels and transforms are recomputed
// at every call. The caller, w_gammat_tomo, caches the output.
//
// Parameters:
//   Cl  - output [ggl_Npowerspectra][>= LMAX_NOLIMBER], indexed Cl[nz][l];
//         pair nz is (ZL(nz), ZS(nz)); Cl[nz][0] = Cl[nz][1] = 0 (spin 2)
//   tol - early-exit tolerance (w_gammat_tomo passes
//         nonlimber_tolerance_gs(), 0.01 by default); tol <= 0
//         disables the exit, so every pair runs through LMAX_NOLIMBER - 1
//         (the reference path for debugging)
//
// Returns:
//   nothing; the result is written into Cl
// ---------------------------------------------------------------------------
// The FFTLog machinery of C_gs_tomo (steps 1-5 of its header) on runs of
// integer multipoles: run r covers l = runs[2r] .. runs[2r+1] - 1, the runs
// ascend, and none is longer than the block of 16 the per-block arrays
// hold. The early-exit test runs at the last multipole of each run, and the
// loop stops once every pair has converged.
//
// With C_gs_tomo_ells (only the integers next to its band centers) the
// Limber terms, inverse transforms and y-sums run at those few multipoles.
//
// Parameters:
//   Cl    - out [ggl_Npowerspectra][>= LMAX_NOLIMBER]: the non-Limber C_l
//           at the run multipoles a pair reached before converging
//   LMAX  - out [ggl_Npowerspectra]: the end of the run in which the pair
//           converged (its freeze point), LMAX_NOLIMBER if it never did
//   tol   - early-exit tolerance on |C_l / C_l^limber(P_delta) - 1|;
//           tol <= 0 disables the exit (every run is computed)
//   runs  - the runs, [2*nruns] (see above)
//   nruns - number of runs
//
// Returns:
//   CLnl, the Limber C_l(P_delta) at the run multipoles, indexed
//   CLnl[nz][l] (static: valid until the next call)
// ---------------------------------------------------------------------------
static double** C_gs_tomo_core(
    double* const* const Cl,  // out: non-Limber C_l^gs
                              // [NSIZE][>= LMAX_NOLIMBER]
    int* const LMAX,          // out: freeze point of each pair [NSIZE]
    const double tol,         // early-exit tolerance
    const int* const runs,    // runs of multipoles [2*nruns]
    const int nruns           // number of runs
  )
{
  // the lens rows have no selection term (has_selection_galaxies)
  selection_unsupported("the non-Limber gs spectra (C_gs_tomo)");
  halo_IA_unsupported("C_gs_tomo");
  static uint64_t cache[MAX_SIZE_ARRAYS];
  static double* x = NULL;
  static double*** fx = NULL;
  static double*** y = NULL;
  static double** y_rows = NULL;   // absolute multipole pointers
  static double** y_pool = NULL;   // grid data [BLOCK][nchi]
  static double**** Fy = NULL;
  static double**** Fy_pool = NULL;
  static double** CLnl = NULL;
  static double** CLlin = NULL;
  static double* lx = NULL;
  static config cfg[3];

  const int nlens = redshift.clustering_nbin;
  const int nsrc  = redshift.shear_nbin;
  const int SIZE1 = nlens + nsrc;
  const int SIZE2 = 3;
  const int NSIZE = tomo.ggl_Npowerspectra;
  const int nchi  = Ntable.NL_Nchi;
  // the log-spaced chi grid divides by nchi - 1
  if (nchi < 2) {
    log_fatal("non-Limber chi grid needs at least two nodes");
    exit(1);
  }
  const int LNL   = limits.LMAX_NOLIMBER;
  const int BLOCK = 16;

  if (NSIZE <= 0) {
    log_fatal("ggl requested but tomo.ggl_Npowerspectra == %d", NSIZE);
    exit(1);
  }
  if (NULL == x ||
      NULL == y ||
      NULL == y_rows ||
      NULL == y_pool ||
      NULL == Fy ||
      NULL == Fy_pool ||
      NULL == fx ||
      fdiff2(cache[0], Ntable.random) ||
      cache[1] != (uint64_t) SIZE1 ||
      cache[2] != (uint64_t) NSIZE ||
      cache[3] != (uint64_t) LNL ||
      cache[4] != (uint64_t) nchi)
  {
    if (NULL != x) {
      free((void*) x);
    }
    x = (double*) malloc1d(nchi);
    if (NULL != y_rows) {
      free((void*) y_rows);
    }
    if (NULL != y_pool) {
      free((void*) y_pool);
    }
    // Every radial row shares the grid (k+1)/x[nchi-1-q] at multipole k.
    // y_rows holds one pointer per multipole, while y_pool stores only
    // BLOCK grids of nchi samples. Each block repoints y_rows[k] to
    // its pool row, which the transform fills once and consumers read.
    y_rows = (double**) malloc1d_generic(LNL, sizeof(*y_rows));
    y_pool = (double**) malloc2d(BLOCK, nchi);
    if (NULL != y) {
      free((void*) y);
    }
    y = (double***) malloc1d_generic(SIZE1, sizeof(*y));
    for (int i=0; i<SIZE1; i++) {
      y[i] = y_rows;
    }
    // The pointer view keeps absolute multipole indexing while its data
    // storage holds only the current run of up to BLOCK multipoles.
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
    if (NULL != CLnl) {
      free((void*) CLnl);
    }
    CLnl = (double**) malloc2d(NSIZE, LNL);
    if (NULL != CLlin) {
      free((void*) CLlin);
    }
    CLlin = (double**) malloc2d(NSIZE, LNL);
    if (NULL != lx) {
      free((void*) lx);
    }
    lx = (double*) malloc1d(LNL);
    // The same three configurations as C_cl_tomo, so the p1/p2 plan
    // caches are shared with the gg calls. N_pad scales with nchi so the
    // guard band keeps the log-length N_pad*dlnchi of the unboosted grid,
    // nchi = 512 (C_cl_tomo_core explains the wrap-around aliasing).
    cfg[0].nu = 1.;
    cfg[0].c_window_width = 0.25;
    cfg[0].derivative = 0;
    cfg[0].N_pad = (long) ceil(200.0*nchi/512.0);
    // RSD
    cfg[1].nu = 1.01;
    cfg[1].c_window_width = 0.25;
    cfg[1].derivative = 2;
    cfg[1].N_pad = (long) ceil(500.0*nchi/512.0);
    // MAG (lens rows) and lensing + IA (source rows)
    cfg[2].nu = 1.;
    cfg[2].c_window_width = 0.25;
    cfg[2].derivative = 0;
    cfg[2].N_pad = (long) ceil(500.0*nchi/512.0);
    cache[0] = Ntable.random;
    cache[1] = (uint64_t) SIZE1;
    cache[2] = (uint64_t) NSIZE;
    cache[3] = (uint64_t) LNL;
    cache[4] = (uint64_t) nchi;
  }
  // The FFTLog chi grid of C_cl_tomo (z = 0.002..NL_zmax; chi in c/H0
  // units times real_coverH0 = c/H0 in Mpc; the units note lives there).
  const double real_coverH0 = cosmology.coverH0/cosmology.h0;
  const double chi_min = chi(1./(1.0 + 0.002))*real_coverH0; // Mpc
  const double chi_max =
    chi(1./(1.0 + Ntable.NL_zmax))*real_coverH0; // Mpc
  const double dlnchi  = log(chi_max/chi_min) / ((double) nchi - 1.0);
  const double dlnk    = dlnchi;
  { // INIT: make sure static init variables inside the funcs are defined
    const double chi = chi_min/real_coverH0;
    const double a   = a_chi(chi);
    const double z   = 1. / a - 1.;
    const double fK  = chi;
    const double hoh0 = hoverh0(a);
    const double D   = growfac_all(a).D;
    for (int i=0; i<nlens; i++) {
      (void) nz_lens_photoz(z,i);
      (void) W_mag(a,fK,i);
      (void) gb1(z,i);
      (void) gbmag(0.,i);
    }
    for (int j=0; j<nsrc; j++) {
      (void) W_kappa(a, fK, j);
      (void) W_source(a, j, hoh0);
      (void) IA_A1_Z1(a, D, j);
    }
    (void) p_lin(0.1, 1.0);
    (void) ZL(0);
    (void) ZS(0);
  }

  // the runs, validated before they index lx and the pools
  for (int r=0; r<nruns; r++) {
    if (runs[2*r] < 0 || runs[2*r+1] > LNL || runs[2*r+1] <= runs[2*r] ||
        runs[2*r+1] - runs[2*r] > BLOCK ||
        (r > 0 && runs[2*r] < runs[2*r-1])) {
      log_fatal("bad multipole run %d: [%d, %d)", r, runs[2*r], runs[2*r+1]);
      exit(1);
    }
  }

  // Limber terms at the run multipoles in one pass: full model (P_delta)
  // and the linear counterpart of the FFTLog term (P_lin), sharing nodes,
  // weights and RSD kernel. Indexed CLnl[nz][l], CLlin[nz][l] (other l are
  // not written).
  int nlx = 0;
  for (int r=0; r<nruns; r++) {
    for (int l=runs[2*r]; l<runs[2*r+1]; l++) {
      lx[nlx++] = (double) l;
    }
  }
  {
    double** tnl  = (double**) malloc2d(NSIZE, nlx);
    double** tlin = (double**) malloc2d(NSIZE, nlx);
    // under the k window these Limber terms take the lens bin's step,
    // as the FFTLog sum below, so the two still cancel at high l
    if (1 == gg_kwin.active) {
      gg_kwin.per_bin = 1;
    }
    C_gs_tomo_limber_nl_lin_nointerp_ells(lx, nlx, NSIZE, tnl, tlin);
    if (1 == gg_kwin.active) {
      gg_kwin.per_bin = 0;
    }
    for (int nz=0; nz<NSIZE; nz++) {
      for (int m=0; m<nlx; m++) {
        const int l = (int) lx[m];
        CLnl[nz][l]  = tnl[nz][m];
        CLlin[nz][l] = tlin[nz][m];
      }
    }
    free((void*) tnl);
    free((void*) tlin);
  }

  double zlo[nlens]; // Limber lens range (see the header comment)
  double zhi[nlens];
  for (int i=0; i<nlens; i++) {
    zlo[i] = 1./amax_lens(i) - 1.;
    zhi[i] = 1./amin_lens(i) - 1.;
  }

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
    for (int i=0; i<nlens; i++) {
      if (z < zlo[i] || z > zhi[i]) {
        fx[i][0][j] = 0.;
        fx[i][1][j] = 0.;
        fx[i][2][j] = 0.;
      }
      else {
        const double pf = nz_lens_photoz(z,i);
        const double WM = W_mag(a, fK, i);
        fx[i][0][j] = chi*pf*D*hoverh0_a*gb1(z,i);
        fx[i][1][j] = (1 == include_RSD_GS) ? -chi*pf*D*hoverh0_a*f : 0.0;
        fx[i][2][j] = (WM/fK/(real_coverH0*real_coverH0))*D; // [Mpc^-2]
      }
    }
    for (int js=0; js<nsrc; js++) {
      const int i = nlens + js;
      const double WK = W_kappa(a, fK, js);
      const double WS = W_source(a, js, hoverh0_a);
      const double C1 = IA_A1_Z1(a, D, js);
      fx[i][0][j] = 0.;
      fx[i][1][j] = 0.;
      fx[i][2][j] = ((WK - WS*C1)/fK/(real_coverH0*real_coverH0))*D; // [Mpc^-2]
    }
  }

  int Nmax = 0;
  int N[SIZE2][3];
  for(int j=0; j<SIZE2; j++) {
    N[j][0] = cfg[j].N_pad;
    N[j][1] = nchi;
    // FFT-friendly even size (only prime factors 2, 3, 5, 7: FFTW's fast
    // small-radix codelets), zero-padded in cfftlog_ells_p1 without
    // affecting the result; a length beyond INT_MAX is rejected, not
    // truncated in the int slot N[j][2] (C_cl_tomo_core tells the story)
    long raw = 2L*N[j][0] + N[j][1];
    long nfft = next_even_fft_size_radix7(raw);
    if (nfft > INT_MAX) {
      log_fatal("C_gs_tomo_core: even FFT length %ld exceeds INT_MAX", nfft);
      exit(1);
    }
    N[j][2] = (int) nfft;
    if (N[j][2] > Nmax) {
      Nmax = N[j][2];
    }
  }

  // Per-(row, slot) activity mask: most slots hold identically zero
  // kernels (see the fx assembly above), which cfftlog would transform.
  // Lens rows: density always; RSD only when include_RSD_GS; magnification
  // only when some gbmag != 0 (the kernel is nonzero either way, but the Cl
  // sum multiplies it by bmag). Source rows: slot 2 (lensing + IA) alone.
  int gs_bmag_zero = 1;
  for (int i=0; i<nlens; i++) {
    if (0 != gbmag(0., i)) {
      gs_bmag_zero = 0;
    }
  }
  int** active = (int**) malloc2d_int(SIZE1, SIZE2);
  for (int i=0; i<nlens; i++) {
    active[i][0] = 1;
    active[i][1] = (1 == include_RSD_GS) ? 1 : 0;
    active[i][2] = (0 == gs_bmag_zero) ? 1 : 0;
  }
  for (int js=0; js<nsrc; js++) {
    active[nlens + js][0] = 0;
    active[nlens + js][1] = 0;
    active[nlens + js][2] = 1;
  }

  fftw_complex** toutfwd =
      (fftw_complex**) malloc2d_fftwc(SIZE1*SIZE2, Nmax/2+1);

  double** eta_m = (double**) malloc2d(SIZE2, Nmax/2+1);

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

  double*** PK = (double***) malloc3d(redshift.clustering_nbin, BLOCK,
                                      nchi); // per lens bin (pivot spectrum)
  // FKEM pivot per lens bin, as in C_cl_tomo (see the note there);
  // COSMO2D_FKEM_PIVOT_Z0 selects the z = 0 anchor instead.
  double apivL[redshift.clustering_nbin];
  double invgf2L[redshift.clustering_nbin];
  for (int i=0; i<redshift.clustering_nbin; i++) {
#ifdef COSMO2D_FKEM_PIVOT_Z0
    apivL[i] = 1.0;
#else
    apivL[i] = 1.0/(1.0 + zmean(i));
#endif
    const double gfp = growfac(apivL[i]);
    invgf2L[i] = 1.0/(gfp*gfp);
  }
  double** IY2 = (double**) malloc2d(BLOCK, nchi); // 1/y^2
  int converged[NSIZE]; // per lens-source pair
  int row_done[SIZE1];  // per radial row: every pair using it converged
  for (int nz=0; nz<NSIZE; nz++) {
    converged[nz] = 0;
    LMAX[nz] = LNL;
  }
  int all_done = 0;

  for (int r=0; r<nruns && !all_done; r++)
  {
    const int ks = runs[2*r];
    const int ke = runs[2*r+1];

    for (int i=0; i<SIZE1; i++) {
      row_done[i] = 1;
    }
    for (int nz=0; nz<NSIZE; nz++) {
      if (!converged[nz]) {
        row_done[ZL(nz)] = 0;
        row_done[nlens + ZS(nz)] = 0;
      }
    }

    for (int i=0; i<SIZE1; i++) {
      for (int j=0; j<SIZE2; j++) {
        for (int k=ks; k<ke; k++) {
          Fy[i][j][k] = Fy_pool[i][j][k - ks];
        }
      }
    }

    // Point the current multipoles at the shared grid rows p2 fills.
    // Each multipole k in [ks, ke) now uses pool row k - ks.
    for (int k=ks; k<ke; k++) {
      y_rows[k] = y_pool[k - ks];
    }
    cfftlog_ells_p2((double* const) x,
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

    // y does not depend on the row, so P_lin(k, a_piv) is evaluated once
    // per (lens bin, l, q) and shared by the source pairs of that lens bin
    #pragma omp parallel for collapse(2) schedule(static)
    for (int k=ks; k<ke; k++) {
      for (int q=0; q<nchi; q++) {
        const double ty = y[0][k][q];
        IY2[k-ks][q] = 1.0/(ty*ty);
      }
    }
    #pragma omp parallel for collapse(3) schedule(static)
    for (int zl=0; zl<redshift.clustering_nbin; zl++) {
      for (int k=ks; k<ke; k++) {
        for (int q=0; q<nchi; q++) {
          const double k1cH0 = y[0][k][q]*real_coverH0;
          PK[zl][k-ks][q] = (k1cH0*k1cH0*k1cH0)*
                            p_lin(k1cH0, apivL[zl])*invgf2L[zl];
        }
      }
    }
    // the lens bin's step (see gg_kwin), in its own loop so the fill
    // above stays as it is without a window. One threshold per lens bin,
    // k_max/D at its mean redshift (the redshift of the FKEM pivot), which
    // every source bin of the pair inherits: the FFTLog sum corrects
    // Limber where the narrow lens kernel makes it fail
    if (1 == gg_kwin.active) {
      #pragma omp parallel for collapse(3) schedule(static)
      for (int zl=0; zl<redshift.clustering_nbin; zl++) {
        for (int k=ks; k<ke; k++) {
          for (int q=0; q<nchi; q++) {
            const double k1cH0 = y[0][k][q]*real_coverH0;
            PK[zl][k-ks][q] *= gg_kwin_pass(k1cH0, gg_kwin.Kbin[zl]);
          }
        }
      }
    }

    #pragma omp parallel for collapse(2) schedule(static)
    for (int nz=0; nz<NSIZE; nz++) {
      for (int k=ks; k<ke; k++) {
        if (converged[nz]) {
          continue;
        }
        if (k < 2) { // spin-2: C_gs(l < 2) = 0
          Cl[nz][k] = 0.0;
          continue;
        }
        const int zl = ZL(nz);
        const int zs = ZS(nz);
        const double bmag = gbmag(0.,zl);
        const double lp   = k*(k + 1.);
        const double ep2x = sqrt((k - 1.)*k*(k + 1.)*(k + 2.));
        const double* restrict fd  = Fy[zl][0][k];
        const double* restrict fr  = Fy[zl][1][k];
        const double* restrict fm  = Fy[zl][2][k];
        const double* restrict fs  = Fy[nlens + zs][2][k];
        const double* restrict pk  = PK[zl][k-ks];
        const double* restrict iy2 = IY2[k-ks];
        double sum = 0.0;
        #pragma omp simd reduction(+:sum)
        for (int q=0; q<nchi; q++) {
          const double FL = fd[q] + fr[q] + bmag*lp*fm[q]*iy2[q];
          sum += FL*fs[q]*iy2[q]*pk[q];
        }
        Cl[nz][k] = ep2x*sum*dlnk*2./M_PI + CLnl[nz][k] - CLlin[nz][k];
      }
    }

    for (int nz=0; nz<NSIZE; nz++) { // check convergence
      if (converged[nz]) {
        continue;
      }
      const int L = ke - 1;
      const double denom = CLnl[nz][L];
      if (fabs(denom) > 1e-300) {
        const double dev = Cl[nz][L] / denom - 1.0;
        if (isfinite(dev) && fabs(dev) < tol) {
          converged[nz] = 1;
          LMAX[nz] = ke;
        }
      }
    }

    all_done = 1;
    for (int nz=0; nz<NSIZE; nz++) {
      if (!converged[nz]) {
        all_done = 0;
      }
    }
  }

  free((void*) active);
  free((void*) toutfwd);
  free((void*) eta_m);
  free((void*) PK);
  free((void*) IY2);
  return CLnl;
}

// ---------------------------------------------------------------------------
// The real-space driver of the non-Limber C_l^gs: w_gammat_tomo
// (cosmo2D.c) calls it with limber = 0. The physics, the steps and the
// cache rules are in the header above C_gs_tomo_core; this function
// hands the core its multipoles and runs step 6.
//
// The multipoles: every integer l < limits.LMAX_NOLIMBER, in runs of
// 16, [0, 16), [16, 32), ..., the last run cut at LMAX_NOLIMBER. At the
// last multipole of each run the core freezes a pair whose
// |C_l / C_l^limber(P_delta) - 1| < tol, and returns in LMAX the end of
// that run (LMAX_NOLIMBER for a pair that never freezes).
//
// Step 6, from the freeze point up to LMAX_NOLIMBER - 1: a frozen pair
// takes the values the Limber path of w_gammat_tomo writes,
//   - below limits.LMIN_tab, the Limber C_l(P_delta) of the core (CLnl);
//   - from limits.LMIN_tab on, the interpolation table
//     (C_gs_tomo_limber_fill).
// The table is built here, single-threaded, before the threaded loop
// over the pairs reads it.
//
// Aborts when the k window (gg_kwin) is on: it serves the Fourier scale
// cuts only.
//
// Cache invalidation: lnell (ln l, the multipole axis of
// C_gs_tomo_limber_fill) is static and rebuilt when LMAX_NOLIMBER
// changes.
//
// Returns:
//   nothing; the result is written into Cl
// ---------------------------------------------------------------------------
void C_gs_tomo(
    double* const* const Cl,  // Cl[pair][ell] up to LMAX_NOLIMBER
    double tol                // relative tolerance, <= 0 disables exit
  )
{
  // the k window serves the Fourier scale cuts only; the real-space
  // projection (converged pairs continue from the gs table) never runs under it
  if (1 == gg_kwin.active) {
    log_fatal("%s: the k window is on (Fourier scale cuts only)", __func__);
    exit(1);
  }
  const int LNL   = limits.LMAX_NOLIMBER;
  const int NSIZE = tomo.ggl_Npowerspectra;
  if (LNL <= 0 || NSIZE <= 0 || redshift.clustering_nbin <= 0) {
    log_fatal("C_gs_tomo: invalid lmax = %d, ggl pairs = %d, or lens bins = %d",
              LNL, NSIZE, redshift.clustering_nbin);
    exit(1);
  }
  const int BLOCK = 16; // C_gs_tomo_core's per-block arrays
  static double* lnell = NULL;
  static int lnell_n = 0;
  if (NULL == lnell || lnell_n != LNL) {
    if (NULL != lnell) {
      free((void*) lnell);
    }
    lnell = (double*) malloc1d(LNL);
    for (int l=0; l<LNL; l++) {
      lnell[l] = (l > 0) ? log((double) l) : 0.0;
    }
    lnell_n = LNL;
  }
  const int nruns = (LNL + BLOCK - 1)/BLOCK;
  int runs[2*nruns];
  for (int r=0; r<nruns; r++) {
    runs[2*r]   = r*BLOCK;
    runs[2*r+1] = ((r + 1)*BLOCK < LNL) ? (r + 1)*BLOCK : LNL;
  }
  int LMAX[NSIZE];
  double** CLnl = C_gs_tomo_core(Cl, LMAX, tol, runs, nruns);

  // Limber continuation of converged pairs: the values the Limber path of
  // w_gammat_tomo writes (batch below LMIN_tab, table above). The table is
  // built here, single-threaded, before the parallel region reads it.
  (void) C_gs_tomo_limber((double) limits.LMIN_tab + 1, ZL(0), ZS(0));
  #pragma omp parallel for schedule(static)
  for (int nz=0; nz<NSIZE; nz++) {
    const int lo = (LMAX[nz] > limits.LMIN_tab) ? LMAX[nz] : limits.LMIN_tab;
    for (int k=LMAX[nz]; k<lo && k<LNL; k++) {
      Cl[nz][k] = CLnl[nz][k];
    }
    if (lo < LNL) {
      C_gs_tomo_limber_fill(nz, lo, LNL, lnell, Cl[nz]);
    }
  }
}

// ---------------------------------------------------------------------------
// Galaxy-galaxy lensing C_l^gs at arbitrary multipoles, with the non-Limber
// correction below limits.LMAX_NOLIMBER. The Fourier-space data vectors call
// it (generic_interface.hpp, like.adopt_limber[LIMBER_GS] = 0): their
// multipoles like.ell are band centers, not integers.
//
// At a band center l: the exact Limber value at l plus the non-Limber
// correction interpolated linearly between the two integers around l:
//
//   C(l)  = C^limber(l) + (1 - t)*dC(l0) + t*dC(l0 + 1)
//   dC(n) = C^nonlimber(n) - C^limber(n),   l0 = floor(l),  t = l - l0
//
// Everything is computed at the multipoles it is needed, never tabulated:
// C^limber at the band centers (C_gs_tomo_limber_nointerp_ells), and
// C^nonlimber and C^limber at the integers l0, l0 + 1 only, through
// C_gs_tomo_core (its Limber P_delta values there are exact too).
//
// No early exit: the core runs with tol = 0, so every pair gets its exact
// dC at every needed integer (the real-space early exit is a truncation
// error the band centers see; C_gg_tomo_ells's protocol header).
//
// Example: l = 35.4 gives l0 = 35, t = 0.4 and
//   C(35.4) = C^limber(35.4) + 0.6*dC(35) + 0.4*dC(36).
//
// Band centers with l < 2 (C^gs vanishes at l = 0, 1 for a spin-2 field)
// or l >= LMAX_NOLIMBER - 1 keep the Limber value.
//
// Parameters:
//   ells  - multipole values, length nell (band centers; need not be integers)
//   nell  - number of multipole values
//   NSIZE - number of ggl power spectra (= tomo.ggl_Npowerspectra)
//   out   - out: C_l^gs at the band centers [NSIZE][nell], indexed
//           out[nz][i]; pair nz is (ZL(nz), ZS(nz))
//
// Returns:
//   nothing; the result is written into out
// ---------------------------------------------------------------------------
void C_gs_tomo_ells(
    const double* ells,  // array of multipole values (length nell)
    const int nell,      // number of multipole values
    const int NSIZE,     // number of ggl power spectra
    double** out         // out: C_l^gs at the band centers [NSIZE][nell]
  )
{
  // Validation: one spectrum per lens-source pair.
  if (NSIZE <= 0 || NSIZE != tomo.ggl_Npowerspectra) {
    log_fatal(
        "C_gs_tomo_ells: NSIZE = %d, expected %d",
        NSIZE, tomo.ggl_Npowerspectra);
    exit(1);
  }
  const int LNL   = limits.LMAX_NOLIMBER;
  const int BLOCK = 16; // C_gs_tomo_core's per-block arrays
  C_gs_tomo_limber_nointerp_ells(ells, nell, NSIZE, out);

  // the integers next to every corrected band center, as runs of
  // consecutive multipoles no longer than a block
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
    if (ells[i] >= 2.0 && ells[i] < LNL - 1.0) {
      const int l0 = (int) floor(ells[i]);
      need[l0] = 1;
      need[l0 + 1] = 1;
    }
  }
  int* runs = (int*) malloc1d_int(2*LNL);
  int nruns = 0;
  for (int l=0; l<LNL; l++) {
    if (!need[l]) {
      continue;
    }
    if (nruns > 0 && runs[2*nruns-1] == l &&
        runs[2*nruns-1] - runs[2*nruns-2] < BLOCK) {
      runs[2*nruns-1] = l + 1;  // extends the open run
    }
    else {
      runs[2*nruns]   = l;
      runs[2*nruns+1] = l + 1;
      nruns++;
    }
  }
  if (0 == nruns) {
    free(need);
    free(runs);
    return;
  }

  double** Cnl = (double**) malloc2d(NSIZE, LNL);
  int LMAX[NSIZE];
  double** CLnl = C_gs_tomo_core(Cnl, LMAX, 0.0, runs, nruns);

  for (int nz=0; nz<NSIZE; nz++) {
    for (int i=0; i<nell; i++) {
      if (ells[i] >= 2.0 && ells[i] < LNL - 1.0) {
        const int l0 = (int) floor(ells[i]);
        const double t = ells[i] - l0;
        // (tol = 0: no pair freezes, LMAX[nz] = LMAX_NOLIMBER)
        const double d0 = (l0 < LMAX[nz]) ?
          Cnl[nz][l0] - CLnl[nz][l0] : 0.0;
        const double d1 = (l0 + 1 < LMAX[nz]) ?
          Cnl[nz][l0 + 1] - CLnl[nz][l0 + 1] : 0.0;
        out[nz][i] += (1.0 - t)*d0 + t*d1;
      }
    }
  }
  free((void*) Cnl);
  free(need);
  free(runs);
}

// ============================================================================
// FKEM WITH CROSS PAIRS: the thin-bin twin of C_cl_tomo_core
// ============================================================================
// With a pair list installed and the low-rank path off, C_gg_tomo_ells
// dispatches here. The twin computes, in one run of transforms:
//
//   - the autos: C_cl_tomo_core's FKEM split, bitwise;
//   - every installed pair: the same split with the two bins' kernels.
//
// Why a twin rather than an extension of C_cl_tomo_core: every project
// without pairs keeps its exact code path and array sizes, and the
// thin-bin pieces stay together (the low-rank engine that shares them
// is in cosmo2D_nonlimber_svd.c).
//
// What differs from C_cl_tomo_core (its header documents the rest):
//
//   - Fourier only, tol = 0: no early exit, no freeze points;
//   - the same one-block Fy_pool storage as C_cl_tomo_core;
//   - the clustering transform copy cfftlog_ells_p2_lowrank (flattened
//     scheduling for many bins; identical arithmetic);
//   - the pair pass after each block's autos.
//
// Per pair (i, j), the auto's squared kernel becomes the product of the
// two bins' kernels:
//
//   Clx = (2/pi) dlnk sum_q F_i F_j k^3 P_lin(k, a_pair)/D(a_pair)^2
//         - C_l^limber(i, j; separable linear).
//
// That is the pair's non-Limber correction: the Fourier entry stashes
// it, and C_gg_cross_tomo_ells adds it to the pair Limber value, as the
// auto splice adds Cl - CLnl.
//
// The pair pivot a_pair is the midpoint of the two bins' mean redshifts,
// the pivot of the pair Limber batch, so the split cancels at high l
// (the rule the autos obey per bin).
// ============================================================================

// ---------------------------------------------------------------------------
// The twin core (the section comment above says what differs).
//
// Parameters:
//   Cl    - out [clustering_nbin][>= LMAX_NOLIMBER]: the FKEM C_l of
//           every bin at the run multipoles
//   Clx   - out [gg_cross_npairs][>= LMAX_NOLIMBER]: the pair
//           corrections at the run multipoles
//   runs  - runs of integer multipoles [2*nruns], as for C_cl_tomo_core
//   nruns - number of runs
//
// Returns:
//   CLnl, the auto Limber C_l(P_delta) at the run multipoles, indexed
//   CLnl[i][l] (static: valid until the next call)
// ---------------------------------------------------------------------------
static double** C_cl_tomo_fkem_pairs_core(
    double* const* const Cl,    // out: FKEM C_l^gg of each bin
                                // [nbins][>= LMAX_NOLIMBER]
    double* const* const Clx,   // out: non-Limber correction of each pair
                                // [npairs][>= LMAX_NOLIMBER]
    const int* const runs,      // runs of multipoles [2*nruns]
    const int nruns             // number of runs
  )
{
  static uint64_t cache[MAX_SIZE_ARRAYS];
  static double* x = NULL;
  static double*** fx = NULL;         // radial kernels [SIZE1][3][nchi]
  static double*** y = NULL;          // row view: y[i] == y_rows for all i
  static double** y_rows = NULL;     // absolute multipole pointers [LNL]
  static double** y_pool = NULL;     // shared grid data [BLOCK][nchi]
  static double**** Fy = NULL;        // view [SIZE1][3][LNL] -> pool rows
  static double**** Fy_pool = NULL;   // data [SIZE1][3][BLOCK][nchi]
  static double*** vres_pool = NULL;  // auto integrands [nbins][BLOCK][nchi]
  static double*** vresx_pool = NULL; // pair integrands [npairs][BLOCK][nchi]
  static double** CLnl = NULL;        // auto Limber, full model [nbins][LNL]
  static double** CLlin = NULL;       // auto Limber splice reference
                                      // (separable base + enabled extras)
  static double** CLlinx = NULL;      // pair Limber splice reference
  static double* lx = NULL;
  static config cfg[3];

  const int nbins  = redshift.clustering_nbin;
  const int npairs = gg_cross_npairs;
  const int nchi   = Ntable.NL_Nchi;
  // the log-spaced chi grid divides by nchi - 1
  if (nchi < 2) {
    log_fatal("non-Limber chi grid needs at least two nodes");
    exit(1);
  }
  const int LNL    = limits.LMAX_NOLIMBER;
  const int BLOCK  = 16; // the pools' l extent, the longest run allowed
  // the nonlinear Kaiser rows (nl_kaiser_rows): bin i's D^2 row is nbins + i,
  // its D^3 row 2 nbins + i; they need the RSD row, so follow its gate
  const int nlk = (1 == use_nonlinear_kaiser_GG &&
                   1 == include_RSD_GG &&
                   0 == include_HOD_GX) ? 1 : 0;
  const int SIZE1 = (1 == nlk) ? 3*nbins : nbins; // radial rows

  if (npairs <= 0) {
    log_fatal("C_cl_tomo_fkem_pairs_core called with no pair list");
    exit(1);
  }
  if (NULL == x ||
      NULL == y_rows ||
      NULL == y_pool ||
      fdiff2(cache[0], Ntable.random) ||
      cache[1] != (uint64_t) nbins ||
      cache[2] != (uint64_t) LNL ||
      cache[3] != (uint64_t) npairs ||
      cache[4] != (uint64_t) SIZE1 ||
      cache[5] != (uint64_t) nchi)
  {
    if (NULL != x) {
      free((void*) x);
    }
    x = (double*) malloc1d(nchi);
    if (NULL != fx) {
      free((void*) fx);
    }
    fx = (double***) malloc3d(SIZE1, 3, nchi);
    if (NULL != y_rows) {
      free((void*) y_rows);
    }
    if (NULL != y_pool) {
      free((void*) y_pool);
    }
    // Every radial row shares the grid (k+1)/x[nchi-1-q] at multipole k.
    // y_rows holds one pointer per multipole, while y_pool stores only
    // BLOCK grids of nchi samples. Each block repoints y_rows[k] to
    // its pool row, which the transform fills once and consumers read.
    y_rows = (double**) malloc1d_generic(LNL, sizeof(*y_rows));
    y_pool = (double**) malloc2d(BLOCK, nchi);
    if (NULL != y) {
      free((void*) y);
    }
    y = (double***) malloc1d_generic(SIZE1, sizeof(*y));
    for (int i=0; i<SIZE1; i++) {
      y[i] = y_rows;
    }
    // Fy: an absolute-l pointer view (no data) over a one-block pool; the
    // l slots are rewired to pool rows before every block
    if (NULL != Fy_pool) {
      free((void*) Fy_pool);
    }
    Fy_pool = (double****) malloc4d(SIZE1, 3, BLOCK, nchi);
    if (NULL != Fy) {
      free((void*) Fy);
    }
    Fy = (double****) malloc3d_ptr(SIZE1, 3, LNL);
    if (NULL != vres_pool) {
      free((void*) vres_pool);
    }
    vres_pool = (double***) malloc3d(nbins, BLOCK, nchi);
    if (NULL != vresx_pool) {
      free((void*) vresx_pool);
    }
    vresx_pool = (double***) malloc3d(npairs, BLOCK, nchi);
    if (NULL != CLnl) {
      free((void*) CLnl);
    }
    CLnl = (double**) malloc2d(nbins, LNL);
    if (NULL != CLlin) {
      free((void*) CLlin);
    }
    CLlin = (double**) malloc2d(nbins, LNL);
    if (NULL != CLlinx) {
      free((void*) CLlinx);
    }
    CLlinx = (double**) malloc2d(npairs, LNL);
    if (NULL != lx) {
      free((void*) lx);
    }
    lx = (double*) malloc1d(LNL);
    // C_cl_tomo_core's FFTLog configurations (its comment explains why
    // N_pad scales with nchi): density, RSD, magnification
    cfg[0].nu = 1.;
    cfg[0].c_window_width = 0.25;
    cfg[0].derivative = 0;
    cfg[0].N_pad = (long) ceil(200.0*nchi/512.0);
    cfg[1].nu = 1.01;
    cfg[1].c_window_width = 0.25;
    cfg[1].derivative = 2;
    cfg[1].N_pad = (long) ceil(500.0*nchi/512.0);
    cfg[2].nu = 1.;
    cfg[2].c_window_width = 0.25;
    cfg[2].derivative = 0;
    cfg[2].N_pad = (long) ceil(500.0*nchi/512.0);
    cache[0] = Ntable.random;
    cache[1] = (uint64_t) nbins;
    cache[2] = (uint64_t) LNL;
    cache[3] = (uint64_t) npairs;
    cache[4] = (uint64_t) SIZE1;
    cache[5] = (uint64_t) nchi;
  }

  // The chi grid of C_cl_tomo_core: z = 0.002 to NL_zmax, log-spaced, in Mpc.
  const double real_coverH0 = cosmology.coverH0/cosmology.h0;
  const double chi_min = chi(1./(1.0 + 0.002))*real_coverH0; // Mpc
  const double chi_max =
    chi(1./(1.0 + Ntable.NL_zmax))*real_coverH0; // Mpc
  const double dlnchi  = log(chi_max/chi_min) / ((double) nchi - 1.0);
  const double dlnk    = dlnchi;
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

  // the run multipoles, validated: ascending, inside the cap, none > BLOCK
  int nlx = 0;
  for (int r=0; r<nruns; r++) {
    if (runs[2*r] < 0 ||
        runs[2*r+1] > LNL ||
        runs[2*r+1] <= runs[2*r] ||
        runs[2*r+1] - runs[2*r] > BLOCK ||
        (r > 0 && runs[2*r] < runs[2*r-1])) {
      log_fatal("bad multipole run %d: [%d, %d)", r, runs[2*r], runs[2*r+1]);
      exit(1);
    }
    for (int l=runs[2*r]; l<runs[2*r+1]; l++) {
      lx[nlx++] = (double) l;
    }
  }

  // The Limber terms at the run multipoles, indexed by integer l: the
  // autos' full model and separable-linear counterpart (C_cl_tomo_core's
  // batch), then the pairs' separable-linear term (the pair batch, on
  // panel nodes over each pair's union support).
  {
    double** tnl  = (double**) malloc2d(nbins, nlx);
    double** tlin = (double**) malloc2d(nbins, nlx);
    gg_kwin.per_bin = 1; // the bin's step, as the FFTLog sum (gg_kwin)
    C_gg_tomo_limber_nl_lin_nointerp_ells(lx, nlx, nbins, tnl, tlin);
    gg_kwin.per_bin = 0;
    for (int i=0; i<nbins; i++) {
      for (int m=0; m<nlx; m++) {
        const int l = (int) lx[m];
        CLnl[i][l]  = tnl[i][m];
        CLlin[i][l] = tlin[i][m];
      }
    }
    free((void*) tnl);
    free((void*) tlin);
  }
  {
    // the pair panels' Gauss-Legendre rule (gg_pair_glrule: cached,
    // owned there, never freed here)
    const gsl_integration_glfixed_table* w = gg_pair_glrule();
    cosmo_nodes* cnx = (cosmo_nodes*) malloc(sizeof(cosmo_nodes)*npairs);
    if (NULL == cnx) {
      log_fatal("array allocation failed");
      exit(1);
    }
    for (int n=0; n<npairs; n++) {
      cnx[n] = create_cosmo_nodes_lens_pair(gg_cross_i[n], gg_cross_j[n], w);
    }
    double** tlinx = (double**) malloc2d(npairs, nlx);
    gg_kwin.per_bin = 1; // the pair's step, as the FFTLog sum (gg_kwin)
    C_gg_cross_tomo_limber_work(cnx, lx, nlx, NULL, tlinx, NULL, NULL);
    gg_kwin.per_bin = 0;
    for (int n=0; n<npairs; n++) {
      for (int m=0; m<nlx; m++) {
        CLlinx[n][(int) lx[m]] = tlinx[n][m];
      }
    }
    free((void*) tlinx);
    for (int n=0; n<npairs; n++) {
      free_cosmo_nodes(&cnx[n]);
    }
    free(cnx);
  }

  // The radial kernels of C_cl_tomo_core (its header defines slots and range).
  double zlo[nbins];
  double zhi[nbins];
  for (int i=0; i<nbins; i++) {
    zlo[i] = 1./amax_lens(i) - 1.;
    zhi[i] = 1./amin_lens(i) - 1.;
  }
  const int rsd = (1 == include_RSD_GG && 0 == include_HOD_GX) ? 1 : 0;
  // the redshift-space counterterm, each bin's alpha_2 (has_alpha2_galaxies)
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
        nl_kaiser_rows(fx, i, nbins + i, 2*nbins + i, j, D);
      }
    }
  }

  int is_bmag_zero = 1;
  for (int i=0; i<nbins; i++) {
    if (fabs(gbmag(0.,i)) > 1.e-12) {
      is_bmag_zero = 0;
    }
  }

  // FFT sizes per slot as in C_cl_tomo_core (even, prime factors 2, 3, 5
  // and 7 only; a length beyond INT_MAX is rejected, not truncated).
  // The activity mask below skips unused magnification rows while the
  // three-slot stride remains stable across gg and gs calls.
  const int SIZE2 = 3;
  int Nmax = 0;
  int N[SIZE2][3];
  for(int j=0; j<SIZE2; j++) {
    N[j][0] = cfg[j].N_pad;
    N[j][1] = nchi;
    long raw = 2L*N[j][0] + N[j][1];
    long nfft = next_even_fft_size_radix7(raw);
    if (nfft > INT_MAX) {
      log_fatal("C_cl_tomo_fkem_pairs_core: even FFT length %ld exceeds "
                "INT_MAX", nfft);
      exit(1);
    }
    N[j][2] = (int) nfft;
    if (N[j][2] > Nmax) {
      Nmax = N[j][2];
    }
  }

  fftw_complex** toutfwd = (fftw_complex**) malloc2d_fftwc(SIZE1*SIZE2,
                                                           Nmax/2+1);
  double** eta_m = (double**) malloc2d(SIZE2, Nmax/2+1);

  // the FKEM pivots: per bin at its mean redshift (C_cl_tomo_core), per pair
  // at the midpoint of the two means (the pair Limber batch's; keep in step)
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
  double apivx[npairs];
  double invgf2x[npairs];
  for (int n=0; n<npairs; n++) {
#ifdef COSMO2D_FKEM_PIVOT_Z0
    apivx[n] = 1.0;
#else
    apivx[n] = 1.0/(1.0 + 0.5*(zmean(gg_cross_i[n]) + zmean(gg_cross_j[n])));
#endif
    const double gfp = growfac(apivx[n]);
    invgf2x[n] = 1.0/(gfp*gfp);
  }

  // The loop rows have no magnification slot. Ordinary rows skip it when
  // the existing bmag threshold declares the contribution inactive.
  int** active = (int**) malloc2d_int(SIZE1, SIZE2);
  for (int i=0; i<SIZE1; i++) {
    active[i][0] = 1;
    active[i][1] = 1;
    active[i][2] = i < nbins && 0 == is_bmag_zero;
  }
  double*** tmpl = NULL; // the loop templates of a block [4][BLOCK][nchi]
  if (1 == nlk) {
    tmpl = (double***) malloc3d(4, BLOCK, nchi);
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

  // the transform's row-skip flags: tol = 0, so no row is ever skipped
  int converged[SIZE1];
  for (int i=0; i<SIZE1; i++) {
    converged[i] = 0;
  }

  for (int r=0; r<nruns; r++)
  {
    const int ks = runs[2*r];
    const int ke = runs[2*r+1];

    // Point this block's l slots into the pool: the transform writes
    // Fy[i][j][k] (k in [ks, ke)) into pool row k - ks, and the loops
    // below read the same pointers. All three slots are wired: the
    // magnification slot is zeroed below when the transform skips it.
    for (int i=0; i<SIZE1; i++) {
      for (int j=0; j<3; j++) {
        for (int k=ks; k<ke; k++) {
          Fy[i][j][k] = Fy_pool[i][j][k - ks];
        }
      }
    }

    // Point the current multipoles at the shared grid rows p2 fills.
    // Each multipole k in [ks, ke) now uses pool row k - ks.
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
                            converged,
                            (const int* const* const) active,
                            SIZE1,
                            SIZE2);
    if (1 == nlk) {
      nl_kaiser_templates_block(y_rows, ks, ke, nchi, real_coverH0, tmpl);
    }
    // The transform skips inactive magnification slots. Clear their pool
    // rows so a later assembly cannot read an earlier block's numbers.
    if (0 != is_bmag_zero) {
      for (int i=0; i<nbins; i++) {
        for (int k=ks; k<ke; k++) {
          for (int q=0; q<nchi; q++) {
            Fy[i][2][k][q] = 0.0;
          }
        }
      }
    }

    // the autos: C_cl_tomo_core's integrand and sum, line for line
    for (int i=0; i<nbins; i++) {
      #pragma omp parallel for collapse(2) schedule(static)
      for (int k=ks; k<ke; k++) {
        for (int q=0; q<nchi; q++) {
          const double ell_prefactor = k * (k + 1.);
          const double ty    = y_rows[k][q];
          const double k1cH0 = ty*real_coverH0;
          const double bmag = gbmag(0.,i);
          const double F = Fy[i][0][k][q] + Fy[i][1][k][q] +
                           bmag*ell_prefactor*Fy[i][2][k][q]/(ty*ty);
          const double plin = p_lin(k1cH0, apiv[i]);
          vres_pool[i][k - ks][q] = F*F*(k1cH0*k1cH0*k1cH0)*
                                    plin*invgf2piv[i];
          if (1 == alpha2) {
            // the counterterm, as in C_cl_tomo_core
            const double R = Fy[i][1][k][q];
            const double delta1 = Fy[i][0][k][q] + R;
            const double ct = alpha2_bin[i]*k1cH0*k1cH0*delta1*R;
            vres_pool[i][k - ks][q] += ct*(k1cH0*k1cH0*k1cH0)*
                                       plin*invgf2piv[i];
          }
          if (1 == nlk) {
            // the one-loop velocity spectra (nl_kaiser_loop)
            const double v[6] = {Fy[i][0][k][q], Fy[i][1][k][q],
                                 Fy[nbins + i][0][k][q],
                                 Fy[nbins + i][1][k][q],
                                 Fy[2*nbins + i][0][k][q],
                                 Fy[2*nbins + i][1][k][q]};
            const double t[4] = {tmpl[0][k - ks][q], tmpl[1][k - ks][q],
                                 tmpl[2][k - ks][q], tmpl[3][k - ks][q]};
            vres_pool[i][k - ks][q] += nl_kaiser_loop(v, v, t)*
                                       (k1cH0*k1cH0*k1cH0);
          }
          if (1 == gg_kwin.active) { // the bin's step (see gg_kwin)
            vres_pool[i][k - ks][q] *= gg_kwin_pass(k1cH0, gg_kwin.Kbin[i]);
          }
        }
      }
      #pragma omp parallel for
      for (int k=ks; k<ke; k++) {
        const double tcl = simd_array_sum(vres_pool[i][k - ks], nchi);
        Cl[i][k] = tcl * dlnk * 2. / M_PI + CLnl[i][k] - CLlin[i][k];
      }
    }

    // the pairs (the Clx formula of the section comment). F_b assembles
    // bin b's kernel exactly as the auto loop does; each (pair,
    // multipole) writes only its own pool row and Clx entry, so the
    // parallel loop is deterministic.
    #pragma omp parallel for collapse(2) schedule(static)
    for (int n=0; n<npairs; n++) {
      for (int k=ks; k<ke; k++) {
        const int bi = gg_cross_i[n];
        const int bj = gg_cross_j[n];
        const double ell_prefactor = k * (k + 1.);
        const double bmag_i = gbmag(0., bi);
        const double bmag_j = gbmag(0., bj);
        const double* restrict ty = y_rows[k];
        double* restrict vrx = vresx_pool[n][k - ks];
        for (int q=0; q<nchi; q++) {
          const double tyq = ty[q];
          const double k1cH0 = tyq*real_coverH0;
          const double F_i = Fy[bi][0][k][q] + Fy[bi][1][k][q] +
              bmag_i*ell_prefactor*Fy[bi][2][k][q]/(tyq*tyq);
          const double F_j = Fy[bj][0][k][q] + Fy[bj][1][k][q] +
              bmag_j*ell_prefactor*Fy[bj][2][k][q]/(tyq*tyq);
          const double plin = p_lin(k1cH0, apivx[n]);
          vrx[q] = F_i*F_j*(k1cH0*k1cH0*k1cH0)*plin*invgf2x[n];
          if (1 == alpha2) {
            // the counterterm of the pair, as in the low-rank pair pass
            const double R_i = Fy[bi][1][k][q];
            const double R_j = Fy[bj][1][k][q];
            const double delta1_i = Fy[bi][0][k][q] + R_i;
            const double delta1_j = Fy[bj][0][k][q] + R_j;
            const double ct = 0.5*k1cH0*k1cH0*
                (alpha2_bin[bj]*delta1_i*R_j + alpha2_bin[bi]*R_i*delta1_j);
            vrx[q] += ct*(k1cH0*k1cH0*k1cH0)*plin*invgf2x[n];
          }
          if (1 == nlk) {
            // the pair's one-loop velocity spectra (nl_kaiser_loop)
            const double vi[6] = {Fy[bi][0][k][q], Fy[bi][1][k][q],
                                  Fy[nbins + bi][0][k][q],
                                  Fy[nbins + bi][1][k][q],
                                  Fy[2*nbins + bi][0][k][q],
                                  Fy[2*nbins + bi][1][k][q]};
            const double vj[6] = {Fy[bj][0][k][q], Fy[bj][1][k][q],
                                  Fy[nbins + bj][0][k][q],
                                  Fy[nbins + bj][1][k][q],
                                  Fy[2*nbins + bj][0][k][q],
                                  Fy[2*nbins + bj][1][k][q]};
            const double t[4] = {tmpl[0][k - ks][q], tmpl[1][k - ks][q],
                                 tmpl[2][k - ks][q], tmpl[3][k - ks][q]};
            vrx[q] += nl_kaiser_loop(vi, vj, t)*(k1cH0*k1cH0*k1cH0);
          }
          if (1 == gg_kwin.active) { // the pair's step (see gg_kwin)
            vrx[q] *= gg_kwin_pass(k1cH0, gg_kwin.Kpair[n]);
          }
        }
        const double tclx = simd_array_sum(vrx, nchi);
        Clx[n][k] = tclx * dlnk * 2. / M_PI - CLlinx[n][k];
      }
    }
  }

  free((void*) toutfwd);
  free((void*) eta_m);
  free(active);
  if (NULL != tmpl) {
    free((void*) tmpl);
  }
  return CLnl;
}

// ---------------------------------------------------------------------------
// C_gg_tomo_fkem_pairs_ells: C_gg_tomo_ells with a pair list installed
// (it dispatches here). The mechanics - the Limber base at every band
// center, the non-Limber difference at the two integers around each
// center, the linear splice - are C_gg_tomo_ells's. What differs: the
// core is the twin above, and the pairs' band-center corrections go to
// the stash for C_gg_cross_tomo_ells (the contract at ggx_stash).
// ---------------------------------------------------------------------------
static void C_gg_tomo_fkem_pairs_ells(
    const double* ells,  // array of multipole values (length nell)
    const int nell,      // number of multipole values
    const int NSIZE,     // number of gg power spectra (= clustering_nbin)
    double** out         // out: C_l^gg at the band centers [NSIZE][nell]
  )
{
  const int LNL    = limits.LMAX_NOLIMBER;
  const int BLOCK  = 16; // the twin core's pools
  const int npairs = gg_cross_npairs;
  // Validation: one auto spectrum per lens bin.
  if (NSIZE <= 0 || NSIZE != redshift.clustering_nbin) {
    log_fatal("C_gg_tomo_fkem_pairs_ells: NSIZE = %d, expected %d",
              NSIZE, redshift.clustering_nbin);
    exit(1);
  }
  C_gg_tomo_limber_nointerp_ells(ells, nell, NSIZE, out);

  // the integers next to every corrected band center, as runs of at most a
  // block of consecutive multipoles (C_gg_tomo_ells's packing)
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
  int* runs = (int*) malloc1d_int(2*LNL);
  int nruns = 0;
  for (int l=0; l<LNL; l++) {
    if (!need[l]) {
      continue;
    }
    if (nruns > 0 &&
        runs[2*nruns-1] == l &&
        runs[2*nruns-1] - runs[2*nruns-2] < BLOCK) {
      runs[2*nruns-1] = l + 1;  // extends the open run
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
    ggx_stash_store(ells, nell, LNL, npairs, NULL);
    free(need);
    free(runs);
    return;
  }

  double** Cnl = (double**) malloc2d(NSIZE, LNL);
  double** Clx = (double**) malloc2d(npairs, LNL);
  double** CLnl = C_cl_tomo_fkem_pairs_core(Cnl, Clx, runs, nruns);

  // the auto splice: each (bin, band center) writes only its own entry
  #pragma omp parallel for collapse(2) schedule(static)
  for (int nz=0; nz<NSIZE; nz++) {
    for (int i=0; i<nell; i++) {
      if (ells[i] >= 1.0 && ells[i] < LNL - 1.0) {
        const int l0 = (int) floor(ells[i]);
        const double t = ells[i] - l0;
        const double d0 = Cnl[nz][l0] - CLnl[nz][l0];
        const double d1 = Cnl[nz][l0 + 1] - CLnl[nz][l0 + 1];
        out[nz][i] += (1.0 - t)*d0 + t*d1;
      }
    }
  }

  ggx_stash_store(ells, nell, LNL, npairs, Clx);
  free((void*) Clx);
  free((void*) Cnl);
  free(need);
  free(runs);
}
