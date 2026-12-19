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
#include "cosmolike/nonlimber/cosmo2D_nonlimber.h"
#include "log.c/src/log.h"

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// Non-Limber (Angular Power Spectrum)
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------

// ----------------------------------------------------------------------------
// The non-Limber pipeline (C_cl_tomo for gg, C_gs_tomo for gs):
//
//   radial kernels fx on the log-chi grid
//     -> cfftlog_ells_p1   ell-independent forward FFT of every active
//                          (bin, component) row, done once per call
//     -> cfftlog_ells_p2   ell-dependent inverse transform, blocks of
//                          16 multipoles: Gamma kernel x forward
//                          coefficients -> inverse FFT -> Fy
//     -> assemble          per pair: sum_q F_1 F_2 k^3 P_lin dlnk
//                          gives C^fftlog(P_lin)
//     -> combine           C_l = C^fftlog(P_lin) + C^Limber(P_NL)
//                                - C^Limber(P_lin)  (FKEM split)
//     -> converge          after each block, a bin/pair whose C_l
//                          matches its Limber value within tol freezes;
//                          its remaining multipoles take the
//                          Limber-path values
// ----------------------------------------------------------------------------

// next_fft_size (basics.c) rounds every FFTLog grid length here up to
// the next number whose only prime factors are 2, 3, 5 and 7, the
// radices FFTW transforms fastest; the call sites take their even
// lengths from the sibling next_even_fft_size_radix7.

// The FFTLog configuration of one radial component (cosmo2D.h,
// cfftlog_config); config is this file's short name for it.
typedef cfftlog_config config;

// Check the row layout before either transform creates an FFTW plan.
// Each component contains Nx samples after its left guard, followed by
// zero padding up to the component's transform length.
static void validate_fftlog_shape(
    const int nx,
    const config* cfg,
    const int lengths[][3],
    const int maximum,
    const int rows,
    const int components,
    const char* caller
  )
{
#ifdef _OPENMP
  if (omp_in_parallel()) {
    log_fatal("%s requires serial entry", caller);
    exit(1);
  }
#endif
  if (NULL == lengths || NULL == cfg || nx < 2 || rows < 1 ||
      components < 1 || components > MAX_SIZE_ARRAYS ||
      rows > INT_MAX/components) {
    log_fatal("%s: invalid FFTLog dimensions", caller);
    exit(1);
  }
  for (int j=0; j<components; j++) {
    const int pad = lengths[j][0];
    const int nfft = lengths[j][2];
    if (pad < 0 || lengths[j][1] != nx || nfft < nx ||
        nfft > maximum || pad > nfft-nx) {
      log_fatal("%s: invalid length or padding in component %d", caller, j);
      exit(1);
    }
  }
}

// ---------------------------------------------------------------------------
// Non-Limber projection via FFTLog: Phase 1 (ell-independent forward
// transform). Shared by C_cl_tomo (gg) and C_gs_tomo (gs).
//
// The non-Limber angular power spectra use the FFTLog algorithm
// to evaluate the Hankel-like integral that replaces the Limber approximation
// at low multipoles (l < LMAX_NOLIMBER). The computation is split into two
// phases to avoid redundant work:
//
//   Phase 1 (this function): forward FFT of the radial weight functions.
//     The input functions fx[i][j][q] - galaxy density (j=0), RSD velocity
//     (j=1), and optionally magnification (j=2) - are biased by x^(-nu),
//     zero-padded to an FFT-friendly size N[j][2], and forward-transformed.
//     None of this depends on multipole l, so it is done once.
//
//   Phase 2 (cfftlog_ells_p2): ell-dependent inverse transform.
//     Per multipole, the Gamma-function kernel g_l(z) times the forward
//     data, inverse-transformed to Fy[i][j][k][q]; called in blocks of
//     BLOCK ells, with early termination once non-Limber converges to Limber.
//
// The split saves ~30-50% of total FFTLog time because the forward FFT
// (dominated by FFTW + windowing) is O(nbins * SIZE2 * N*logN), while
// the inverse transform is O(nbins * SIZE2 * BLOCK * N*logN) and runs
// many times as ells are processed in blocks.
//
// Memory layout:
//   fx[SIZE1][SIZE2][Nx]:  input radial weight functions on the chi grid
//     fx[i][0] = chi * n(z) * D(a) * (H/H0) * b1(z)    (galaxy density)
//     fx[i][1] = -chi * n(z) * D(a) * (H/H0) * f(a)    (RSD velocity)
//     fx[i][2] = (W_mag / fK / real_coverH0^2) * D(a)   (magnification,
//                optional; real_coverH0 = c/H0 in Mpc)
//     (rows are lens bins in C_cl_tomo; C_gs_tomo appends source rows
//     whose slot 2 carries the lensing + IA kernel instead)
//   toutfwd[i*SIZE2+j]: forward FFT coefficients of bin i, component j
//   eta_m[j][q] = 2*pi*q / (dlnx * N[j][2]): Fourier-space frequencies
//
// The c-window, a C^1 smoothed-step taper in Fourier space (derived at
// the taper table below), is applied after the forward FFT to suppress
// ringing from the finite chi range. The width of the tapered band is
// cfg[j].c_window_width (typically 0.25).
//
// Cache invalidation: the static FFTW forward plans (planf) and the
// c-window tables (W_table, W_kmax) rebuild only when SIZE2, any N[j][2]
// (Ntable settings) or any cfg[j].c_window_width (the taper the tables
// hold) changes, not on every cosmology evaluation.
//
// Validation: a call from inside a parallel region aborts (the statics
// above rebuild without a lock, and FFTW planning is not thread-safe),
// as do Nx < 2 (the log spacing of the chi grid needs two nodes),
// SIZE1 < 1 (the plans are made on row 0) and SIZE2 outside
// [1, MAX_SIZE_ARRAYS] (the size of the per-component caches). A failed
// FFTW plan or plan allocation aborts.
//
// Parameters:
//   x       - chi grid values, length Nx (log-spaced)
//   fx      - input functions fx[SIZE1][SIZE2][Nx]
//   Nx      - number of chi grid points
//   cfg     - FFTLog config per component (nu, c_window_width, N_pad)
//   toutfwd - output forward FFT coefficients [SIZE1*SIZE2][Nmax/2+1]
//   eta_m   - output Fourier frequencies [SIZE2][Nmax/2+1]
//   N       - per-component sizes: N[j][0] = N_pad, N[j][1] = Nx,
//             N[j][2] = FFT size
//   Nmax    - max(N[j][2]) across all components
//   active  - per-(row, component) activity mask [SIZE1][SIZE2], or NULL
//             for all active: an inactive (i, j) slot skips its forward
//             FFT and writes zero coefficients (callers whose slots hold
//             identically zero kernels save the transform)
//   SIZE1   - number of radial rows (bins)
//   SIZE2   - number of radial components per row (2 or 3)
//
// Returns:
//   nothing; toutfwd and eta_m are filled
// ---------------------------------------------------------------------------
void cfftlog_ells_p1(
    double* const x,                        // chi grid values, length Nx (log-spaced)
    double* const* const* const fx,         // input functions fx[SIZE1][SIZE2][Nx]
    int const Nx,                           // number of chi grid points
    config* const cfg,                      // FFTLog config per component (nu, c_window_width, derivative, N_pad)
    fftw_complex* const* const toutfwd,     // output forward FFT coefficients [SIZE1*SIZE2][Nmax/2+1]
    double* const* const eta_m,             // output Fourier frequencies [SIZE2][Nmax/2+1]
    int N[][3],                             // per-component sizes: N[j][0]=N_pad, N[j][1]=Nx, N[j][2]=FFT size
    int const Nmax,                         // max(N[j][2]) across all components
    const int* const* const active,         // activity mask [SIZE1][SIZE2]; NULL = all active
    int const SIZE1,                        // number of radial rows (bins)
    int const SIZE2                         // number of radial components (2 without magnification, 3 with)
  )
{
  validate_fftlog_shape(Nx, cfg, N, Nmax, SIZE1, SIZE2, __func__);
  static int cache[MAX_SIZE_ARRAYS];
  static int cached_N2[MAX_SIZE_ARRAYS];
  static double cached_window[MAX_SIZE_ARRAYS];
  static fftw_plan* planf = NULL;
  static double** W_table = NULL;
  static int* W_kmax = NULL;

  int rebuild = (planf == NULL || SIZE2 != cache[0]);
  for (int j = 0; j < SIZE2 && !rebuild; j++) {
    if (cached_N2[j] != N[j][2] ||
        cached_window[j] != cfg[j].c_window_width) rebuild = 1;
  }

  // Bias each active row by x^-nu and zero-pad it into fb: N[j][0]
  // guard zeros, the Nx biased samples, then zeros up to the FFT size.
  double*** fb = (double***) malloc3d(SIZE1, SIZE2, Nmax); // biased input func
  #pragma omp parallel for collapse(2) schedule(static)
  for(int i=0; i<SIZE1; i++) {
    for(int j=0; j<SIZE2; j++) {
      if (active != NULL && !active[i][j]) {
        continue; // slot skipped: fb never read (the FFT below skips too)
      }
      for(int k=0; k<N[j][0]; k++) {
        fb[i][j][k] = 0.; // padding
      }
      for(int k=N[j][0]; k<N[j][0]+N[j][1]; k++) {
        const int q = k - N[j][0];
        fb[i][j][k] = fx[i][j][q] / pow(x[q], cfg[j].nu) ;
      }
      for(int k=N[j][0]+N[j][1]; k<N[j][2]; k++) {
        fb[i][j][k] = 0.; // padding
      }
    }
  }

  // FFTW forward plans and the c-window taper table: rebuilt only when
  // SIZE2, an FFT size or a window width changed, never per cosmology.
  if (rebuild) {
    if (planf != NULL) {
      for (int j = 0; j < cache[0]; j++) {
        fftw_destroy_plan(planf[j]);
      }
      free(planf);
    }
    planf = (fftw_plan*) malloc(sizeof(fftw_plan) * SIZE2);
    if (!planf) { log_fatal("FFTW plan allocation failed"); exit(1); }
    for (int j=0; j<SIZE2; j++) {
      planf[j] = fftw_plan_dft_r2c_1d(N[j][2],
                                      fb[0][j],
                                      toutfwd[0*SIZE2+j],
                                      FFTW_ESTIMATE);
      if (!planf[j]) { log_fatal("FFTW forward plan failed"); exit(1); }
      cached_N2[j] = N[j][2];
      cached_window[j] = cfg[j].c_window_width;
    }
    cache[0] = SIZE2;

    if (W_table != NULL) {
        free(W_table);
    }
    W_table = (double**) malloc2d(SIZE2, Nmax/2 + 1);
    if (W_kmax != NULL) {
      free(W_kmax);
    }
    W_kmax  = (int*) malloc1d_int(SIZE2);

    // The taper table. With t = k/kmax in [0, 1],
    //
    //   W(t) = t - sin(2 pi t)/(2 pi)
    //
    // is the normalized integral of the raised cosine 1 - cos(2 pi t):
    // W(0) = 0, W(1) = 1 and W'(0) = W'(1) = 0, so the taper joins both
    // ends with continuous slope (C^1) and adds no ringing of its own.
    const double inv_2pi = 1.0 / (2.0 * M_PI);
    for (int j=0; j<SIZE2; j++) {
      const double cww = cfg[j].c_window_width;
      if (!(cww > 0) || !(cww < 1)) {
          log_fatal("improper window width"); exit(1);
      }
      const int halfN = N[j][2] / 2;
      const int kmax = (int)(halfN * cww);
      if (kmax <= 0) {
          log_fatal("kmax <= 0 in c-window"); exit(1);
      }
      W_kmax[j] = kmax;
      for (int k = 0; k < kmax + 1; k++) {
        W_table[j][k] = (double)k / kmax - sin(2.0 * M_PI * k / kmax) * inv_2pi;
      }
    }
  }

  #pragma omp parallel for collapse(2) schedule(static)
  for(int i=0; i<SIZE1; i++) {
    for(int j=0; j<SIZE2; j++) {
      if (active != NULL && !active[i][j]) { // zero coefficients, no FFT
        for (int q=0; q<Nmax/2+1; q++) {
          toutfwd[i*SIZE2+j][q] = 0.0;
        }
        continue;
      }
      fftw_execute_dft_r2c(planf[j], fb[i][j], toutfwd[i*SIZE2+j]);
      // The c-window over the top c_window_width fraction of the stored
      // spectrum: entry halfN - k is scaled by W[k], from W = 1 down to
      // W = 0 at Nyquist. The highest |m| modes carry the finite-range
      // ringing and are suppressed; the low-|m| modes, which hold the
      // smooth physical kernel, pass untouched. The r2c layout stores only
      // m = 0..N/2 of the real input, so this sweep is the whole taper.
      const int halfN = N[j][2]/2;
      const int kmax = W_kmax[j];
      const double* const W = W_table[j];
      for(int k=0; k<(kmax+1); k++) { // window for right-side
        toutfwd[i*SIZE2+j][halfN-k] *= W[k];
      }
    }
  }

  // Fourier-space frequencies of the log grid, per component:
  // eta_m[j][q] = 2 pi q / (dlnx * N[j][2]).
  const double dlnx = log(x[1]/x[0]);
  for(int j=0; j<SIZE2; j++) {
    const double scale = (2.0*M_PI/(dlnx * N[j][2]));
    for(int q=0; q<N[j][2]/2+1; q++) {
      eta_m[j][q] = scale * q;
    }
  }

  free((void*) fb);
}

// ---------------------------------------------------------------------------
// A stored block is valid only for its original frequency grid,
// transform order and recurrence origin. end[ks] records its exclusive
// upper limit. Disjoint blocks can coexist in one slot.
typedef struct {
  int nf;                  // Fourier frequencies per multipole
  int lmax;                // allocated multipole cap
  int derivative;          // FFTLog radial derivative
  double nu;               // FFTLog bias
  double* eta;             // frequency grid [nf]
  int* end;                // cached interval end for each origin [lmax]
  double complex* values;  // Gamma rows [lmax][nf]
} gamma_history;

// A survey can alternate optical and cluster grids. Keep two histories
// per component. The caller runs serially and copies any matching Gamma
// rows before the inverse transforms start. No cosmology enters the key.
static gamma_history* gamma_slot(
    const int component,
    const int nf,
    const int lmax,
    const config* cfg,
    const double* eta
  )
{
  static gamma_history history[3][2];
  static int victim[3];

  // Divide 32 MiB among the six slots. Each of the three buffers can
  // need up to 63 bytes of padding. Divide before multiplying so even
  // a much larger grid simply bypasses this cache.
  const size_t budget = (32u << 20)/6 - 3*63;
  if (component >= 3 || nf <= 0 || (size_t)nf > budget/sizeof(double) ||
      (size_t)lmax > (budget - (size_t)nf*sizeof(double)) /
                     (sizeof(int) + (size_t)nf*sizeof(double complex))) {
    return NULL;
  }
  const size_t eta_bytes = (size_t)nf*sizeof(double);
  for (int slot=0; slot<2; slot++) {
    gamma_history* h = &history[component][slot];
    if (h->nf == nf && h->lmax == lmax && h->nu == cfg->nu &&
        h->derivative == cfg->derivative &&
        0 == memcmp(h->eta, eta, eta_bytes)) {
      victim[component] = 1-slot;
      return h;
    }
  }

  // Replace the least recently used grid. A change of frequency values
  // alone invalidates the block boundaries but can reuse the storage.
  const int slot = victim[component];
  victim[component] = 1-slot;
  gamma_history* h = &history[component][slot];
  if (h->nf != nf || h->lmax != lmax) {
    free(h->eta);
    free(h->end);
    free(h->values);
    h->eta = (double*) malloc1d(nf);
    h->end = (int*) malloc1d_int(lmax);
    h->values = (double complex*) malloc1d_generic(
        (size_t)nf*lmax, sizeof(double complex));
    h->nf = nf;
    h->lmax = lmax;
  }
  h->nu = cfg->nu;
  h->derivative = cfg->derivative;
  memcpy(h->eta, eta, eta_bytes);
  memset(h->end, 0, sizeof(int)*(size_t)lmax);
  return h;
}

// ---------------------------------------------------------------------------
// Non-Limber projection via FFTLog: Phase 2 (ell-dependent inverse
// transform). Shared by C_cl_tomo (gg) and C_gs_tomo (gs).
//
// Processes a block of multipoles l = ks..ke-1, computing the projected
// radial functions Fy[i][j][k][q] and wavenumber grid y[i][k][q] for each
// radial row i, radial component j, multipole k, and chi-node q.
//
// Called from C_cl_tomo_core and C_gs_tomo_core in a loop over runs of
// at most BLOCK = 16 multipoles, with early termination when the
// non-Limber result converges to the Limber result (rows whose spectra
// have all converged are skipped via the converged array).
//
// Algorithmic steps for each block:
//
//   1. Wavenumber grid: y[i][k][q] = (k+1) / x[Nx-1-q]
//      The output wavenumber at each chi-node, reversed relative to x.
//
//   2. Gamma-function kernel gl[j][k][q]:
//      The Bessel-function transform kernel in Fourier space, computed via
//      the Lanczos approximation to ln(Gamma). Depends on cfg[j].derivative:
//        case 0: gl = exp(z*ln2) * Gamma((k+z)/2) / Gamma((3+k-z)/2)
//        case 1: gl = -(z-1) * exp((z-1)*ln2) * Gamma((k+z-1)/2) / Gamma((4+k-z)/2)
//        case 2: gl = (z-1)(z-2) * exp((z-2)*ln2) * Gamma((k+z-2)/2) / Gamma((5+k-z)/2)
//      where z = nu + i*eta_m[j][q] is the complex biasing parameter.
//
//      Optimization: only the first two ells (ks, ks+1) use the full
//      Lanczos formula; later ells use Gamma(a+1) = a*Gamma(a):
//        gl[k+2] = gl[k] * (k + z - d) / (k + 3 - z + d)
//      with d = cfg[j].derivative (the case blocks below spell out each).
//      This turns O(BLOCK * N/2) Lanczos evaluations into O(2 * N/2) plus
//      O(BLOCK * N/2) complex multiplies - a major speedup: each lnGamma
//      costs 8 complex divisions and 2 clog (plus a csin and a clog on the
//      reflection branch), and each gl two lnGamma and a cexp.
//
//   3. Inverse FFT: for each (bin i, component j, multipole k):
//      - Multiply forward FFT coefficients (from p1) by the phase shift
//        exp(-i * eta_m[q] * ln(base_j * y[i][k][0])) and by gl[j][k][q]
//      - Conjugate the result
//      - Inverse FFT via FFTW (c2r) using per-thread buffers
//      - Extract the unpadded region and normalize:
//        Fy[i][j][k][q] = outbcw[N_pad + q] * sqrt(pi) / (4*N * y^nu)
//
//      Phase rotation: a rotating phasor (one complex multiply per q)
//      replaces cos/sin per q, recomputed exactly every 1024 steps.
//
//      SIMD optimization for Fy normalization: the y^(-nu) factor is
//      rewritten using y = (k+1)/x[Nx-1-q], precomputing x^nu once in
//      x_pow_nu[j][q]. The inner loop then uses AVX2 vector multiply
//      instead of per-element pow().
//
// Thread safety: each OpenMP thread uses its own outfwd[id] and outbcw[id]
// buffers with fftw_execute_dft_c2r (new-array interface), avoiding races
// on shared FFTW arrays.
//
// Cache invalidation: the static FFTW inverse plans (planb), the gl
// kernel array, the per-thread outfwd/outbcw buffers and base_j rebuild
// when NTHREADS, Nmax or SIZE2 change, when any N[j][2] changes, or when
// the block size ke - ks exceeds the cached one - not on every cosmology
// evaluation. The base_j values are recomputed every call: x depends on
// the cosmology through chi_min/chi_max.
//
// Validation: the entry checks of cfftlog_ells_p1 (no parallel caller,
// Nx >= 2, SIZE1 >= 1, 1 <= SIZE2 <= MAX_SIZE_ARRAYS); a failed FFTW
// plan or plan allocation aborts.
//
// Parameters:
//   x         - chi grid values, length Nx (log-spaced, as passed to p1)
//   Nx        - number of chi grid points
//   cfg       - FFTLog config per component (nu, derivative, N_pad)
//   LMAX      - highest multipole the y/Fy arrays hold (clips ke)
//   y         - out: wavenumber grid y = (l+1)/x, in the inverse units
//               of x, y[SIZE1][LMAX][Nx]
//   Fy        - out: projected functions Fy[SIZE1][SIZE2][LMAX][Nx]
//   toutfwd   - forward FFT coefficients from p1 [SIZE1*SIZE2][Nmax/2+1]
//   eta_m     - Fourier frequencies from p1 [SIZE2][Nmax/2+1]
//   N         - per-component sizes: N[j][0] = N_pad, N[j][1] = Nx,
//               N[j][2] = FFT size
//   Nmax      - max(N[j][2]) across all components
//   ks        - first multipole in this block (inclusive)
//   ke        - last multipole in this block (exclusive)
//   converged - per-row skip flags [SIZE1]: row i is skipped when
//               converged[i] = 1
//   active    - per-(row, component) activity mask [SIZE1][SIZE2], or
//               NULL for all active: an inactive (i, j) slot skips its
//               inverse FFTs and zero-fills Fy[i][j] for the block
//   SIZE1     - number of radial rows (bins)
//   SIZE2     - number of radial components per row (2 or 3)
//
// Returns:
//   nothing; y and Fy are filled for the block's multipoles
// ---------------------------------------------------------------------------
void cfftlog_ells_p2(
    double* const x,                        // chi grid values, length Nx (log-spaced, from p1)
    int const Nx,                           // number of chi grid points
    config* const cfg,                      // FFTLog config per component (nu, derivative, N_pad)
    int const LMAX,                         // maximum multipole for convergence clipping
    double* const* const* const y,          // output wavenumber grid y[SIZE1][LMAX][Nx]
    double* const* const* const* const Fy,  // output projected functions Fy[SIZE1][SIZE2][LMAX][Nx]
    fftw_complex* const* const toutfwd,     // forward FFT coefficients from p1 [SIZE1*SIZE2][Nmax/2+1]
    double* const* const eta_m,             // Fourier frequencies from p1 [SIZE2][Nmax/2+1]
    int  N[][3],                            // per-component sizes: N[j][0]=N_pad, N[j][1]=Nx, N[j][2]=FFT size
    int const Nmax,                         // max(N[j][2]) across all components
    int const ks,                           // first multipole in this block (inclusive)
    int const ke,                           // last multipole in this block (exclusive)
    const int* const converged,             // per-row skip flags [SIZE1]; 1 = skip row i
    const int* const* const active,         // activity mask [SIZE1][SIZE2]; NULL = all active
    int const SIZE1,                        // number of radial rows (bins)
    int const SIZE2                         // number of radial components (2 or 3)
  )
{
  validate_fftlog_shape(Nx, cfg, N, Nmax, SIZE1, SIZE2, __func__);
  if (LMAX < 1 || ks < 0 || ks >= ke) {
    log_fatal("%s: invalid multipole range", __func__);
    exit(1);
  }
  static int cache[MAX_SIZE_ARRAYS];
  static int cached_N2[MAX_SIZE_ARRAYS]; // track N[j][2] for FFTW plan validity
  static fftw_complex** outfwd = NULL;
  static double** outbcw = NULL;
  static double complex*** gl = NULL;
  static fftw_plan* planb = NULL;
  static double* base_j = NULL;
  // Lanczos approximation to lnGamma, the standard g = 7, n = 9
  // coefficient set: with t = a + 6.5, i.e. t = (a-1) + g + 1/2,
  //
  //   lnGamma(a) = ln sqrt(2 pi) + (a - 1/2)*ln(t) - t
  //                + ln[ pfac[0] + sum_{w=1..8} pfac[w]/((a-1) + w) ]
  //
  // accurate to ~1e-15 for Re(a) >= 1/2; arguments left of that strip
  // go through the reflection formula instead (see the branch pair in
  // the cases below).
  static double pfac[] = {0.99999999999980993227684700473478,
                           676.520368121885098567009190444019,
                          -1259.13921672240287047156078755283,
                           771.3234287776530788486528258894,
                          -176.61502916214059906584551354,
                           12.507343278686904814458936853,
                          -0.13857109526572011689554707,
                           9.984369578019570859563e-6,
                           1.50563273514931155834e-7};

  if (SIZE1 < 1 || SIZE2 < 1) {
    log_fatal("SIZE1 and SIZE2 must be >= 1"); exit(1);
  }

  const int kmax = (ke < LMAX) ? ke : LMAX;
  const int BLOCK = ke - ks;
  #ifdef _OPENMP
  const int NTHREADS = omp_get_max_threads();
  #else
  const int NTHREADS = 1;
  #endif
  const double sqrtpi = sqrt(M_PI);
  const double ln2 = log(2.);
  const double x0   = x[0];
  const double dlnx = log(x[1]/x[0]);
  const double complex clogpi = clog(M_PI);
  const double ln2pio2 = 0.5*log(2*M_PI);

  int rebuild = (outfwd == NULL   ||
      NTHREADS != cache[0] ||
      Nmax != cache[1] ||
      BLOCK > cache[2] ||
      SIZE2 != cache[3]);
  for (int j=0; j<SIZE2 && !rebuild; j++) {
    if (cached_N2[j] != N[j][2]) rebuild = 1;
  }

  if (rebuild)
  {
    if (gl != NULL) free((void*) gl);
    gl = (double complex***) malloc3d_complex(SIZE2, BLOCK, Nmax/2+1);

    if (outfwd != NULL) free((void*) outfwd);
    outfwd = (fftw_complex**) malloc2d_fftwc(NTHREADS, Nmax/2+1);

    if (outbcw != NULL) free((void*) outbcw);
    outbcw = (double**) malloc2d(NTHREADS, Nmax);

    if (planb != NULL) {
      for (int j=0; j<cache[3]; j++) fftw_destroy_plan(planb[j]);
      free(planb);
    }
    planb = (fftw_plan*) malloc(sizeof(fftw_plan)*SIZE2);
    if (!planb) { log_fatal("FFTW plan allocation failed"); exit(1); }
    for(int j=0; j<SIZE2; j++) {
      planb[j] = fftw_plan_dft_c2r_1d(N[j][2],
                                      outfwd[0],
                                      outbcw[0],
                                      FFTW_ESTIMATE);
      if (!planb[j]) { log_fatal("FFTW inverse plan failed"); exit(1); }
    }

    if (base_j != NULL) free((void*) base_j);
    base_j = (double*) malloc1d(SIZE2);

    cache[0] = NTHREADS;
    cache[1] = Nmax;
    cache[2] = BLOCK;
    cache[3] = SIZE2;
    for (int j=0; j<SIZE2; j++) {
      cached_N2[j] = N[j][2];
    }
  }

  // base_j = the log-grid origin shifted down by the two N_pad guard
  // bands: x0 * exp(-2 * N_pad * dlnx). It enters only through the
  // phase exp(-i * eta_m * ln(base_j * y0)) applied to the forward
  // coefficients below, which rotates the circular convolution so the
  // physical (unpadded) window of the output lands at indices
  // N_pad..N_pad+Nx-1, where Fy is read.
  for(int j=0; j<SIZE2; j++) {
    base_j[j] = x0 / exp(2 * N[j][0] * dlnx); // x depends on cosmo (chi_min/max)
  }

  // Output wavenumber grid, log-spaced like x but reversed relative to
  // it: y[i][k][q] = (k+1)/x[Nx-1-q], so q runs from (k+1)/x_max up to
  // (k+1)/x_min. The FFTLog convolution naturally produces the transform
  // on this reciprocal grid; (k+1) rescales it per multipole.
  //
  // The grid depends only on (k, q), never on the row i, so a caller may
  // alias every y[i] to one shared row table instead of storing SIZE1
  // identical copies. C_cl_tomo_lowrank_core does: at its 456 rows and a
  // boosted chi grid, distinct copies would be tens of GB of duplicate
  // writes. That caller enters through the lowrank twin,
  // cfftlog_ells_p2_lowrank, which keeps this guard identical.
  //
  // The aliasing is detected by pointer identity of the first two rows,
  // and the shared table is then filled once, through row 0, so no two
  // threads ever write the same entry. Only two layouts are supported -
  // every row aliased to row 0's table, or every row distinct
  // (n_y_rows = SIZE1, each row filled independently) - so the
  // y[1] == y[0] test decides completely; a partially aliased y would be
  // a caller bug this guard cannot see.
  const int n_y_rows = (SIZE1 > 1 && y[1] == y[0]) ? 1 : SIZE1;
  #pragma omp parallel for collapse(2) schedule(static)
  for(int i=0; i<n_y_rows; i++) {
    for(int q=0; q<Nx; q++) { // q < Nx
      for (int k=ks; k<kmax; k++) {
        y[i][k][q] = (k + 1.) / x[Nx -1 -q];
      }
    }
  }

  // ---------------------------------------------------------------------------
  // Gamma function recurrence Gamma(a+1) = a*Gamma(a)
  //   For case 0:
  //     gl[k] = exp(z*ln2) * Gamma((k+z)/2) / Gamma((3+k-z)/2)
  //     When k -> k+2, both arguments shift by 1:
  //     Gamma((k+2+z)/2) = Gamma((k+z)/2 + 1) = (k+z)/2 * Gamma((k+z)/2)
  //     Gamma((5+k-z)/2) = Gamma((3+k-z)/2 + 1) = (3+k-z)/2 * Gamma((3+k-z)/2)
  //   So:
  //     gl[k+2] / gl[k] = ((k+z)/2) / ((3+k-z)/2) = (k+z) / (k+3-z)
  // Two exact grid histories per component. Bound all six data slots
  // together to 32 MiB of aligned allocations, bypassing larger grids.
  for (int j=0; j<SIZE2; j++) {
    const int nf = N[j][2]/2+1;
    gamma_history* h = NULL;
    if (ke <= LMAX) {
      h = gamma_slot(j, nf, LMAX, &cfg[j], eta_m[j]);
    }
    if (NULL != h && h->end[ks] == ke) {
      for (int m=ks; m<ke; m++) {
        memcpy(gl[j][m-ks], h->values+(size_t)m*nf,
               (size_t)nf*sizeof(double complex));
      }
      continue;
    }
    const double nu = cfg[j].nu;
    switch(cfg[j].derivative)
    {
      case 0:
      {
        const int ks2 = (ks + 2 < ke) ? ks + 2 : ke;

        #pragma omp parallel for collapse(2) schedule(static)
        for (int k=ks; k<ks2; k++) {
          for(int q=0; q<N[j][2]/2+1; q++)
          {
            const double complex z = nu + I*eta_m[j][q];
            double complex part1; // lnGamma((k+z)/2)
            {
              const double complex a = 0.5*(k + z);
              // Re(a) < 1/2: reflection Gamma(a)*Gamma(1-a) =
              // pi/sin(pi a) in log form,
              //   lnGamma(a) = ln(pi) - ln(sin(pi a)) - lnGamma(1-a),
              // with lnGamma(1-a) from the direct Lanczos expression
              // below at argument 1-a (so (a-1) -> -a, t = -a + 7.5).
              if(creal(a) < 0.5) {
                double complex tmp = pfac[0];
                for(int w=1; w<9; w++) tmp += pfac[w] / ((-a) + w);
                const double complex t = (-a) + 7.5;
                part1 = clogpi - clog(csin(M_PI*a)) -
                        (ln2pio2 + ((-a) + 0.5)*clog(t) - t + clog(tmp));
              }
              // Re(a) >= 1/2: direct Lanczos,
              //   lnGamma(a) = ln sqrt(2 pi) + (a-1/2)*ln(t) - t
              //                + ln(series), t = (a-1) + 7.5
              // (coefficients at pfac; every part1/part2 pair in the
              // cases below repeats these two branches).
              else {
                double complex tmp = pfac[0];
                for(int w=1; w<9; w++) tmp += pfac[w] / ((a-1) + w);
                const double complex t = (a-1) + 7.5;
                part1 = ln2pio2 + ((a-1) + 0.5)*clog(t) - t + clog(tmp);
              }
            }
            double complex part2; // lnGamma((3+k-z)/2), same branches
            {
              const double complex a = 0.5*(3 + k - z);
              if(creal(a) < 0.5) {
                double complex tmp = pfac[0];
                for(int w=1; w<9; w++) tmp += pfac[w] / ((-a) + w);
                const double complex t = (-a) + 7.5;
                part2 = clogpi - clog(csin(M_PI*a)) -
                        (ln2pio2 + ((-a) + 0.5)*clog(t) - t + clog(tmp));
              }
              else {
                double complex tmp = pfac[0];
                for(int w=1; w<9; w++) tmp += pfac[w] / ((a-1) + w);
                const double complex t = (a-1) + 7.5;
                part2 = ln2pio2 + ((a-1) + 0.5)*clog(t) - t + clog(tmp);
              }
            }
            gl[j][k-ks][q] = cexp(z*ln2 + part1 - part2);
          }
        }
        #pragma omp parallel for schedule(static)
        for (int q = 0; q < N[j][2]/2+1; q++) {
          const double complex z = nu + I * eta_m[j][q];
          for (int k=ks+2; k < ke; k++) {
            gl[j][k-ks][q] = gl[j][k-ks-2][q] * (k-2+z) / (k + 1 - z);
          }
        }
        break;
      }
      case 1:
      {
        const int ks2 = (ks + 2 < ke) ? ks + 2 : ke;
        #pragma omp parallel for collapse(2) schedule(static)
        for (int k = ks; k < ks2; k++) {
          for(int q=0; q<N[j][2]/2+1; q++) {
            const double complex z = nu + I*eta_m[j][q];
            double complex part1;
            {
              const double complex a = 0.5*(k + z - 1.);
              if(creal(a) < 0.5) {
                double complex tmp = pfac[0];
                for(int w=1; w<9; w++) tmp += pfac[w] / ((-a) + w);
                const double complex t = (-a) + 7.5;
                part1 = clogpi - clog(csin(M_PI*a)) -
                        (ln2pio2 + ((-a) + 0.5)*clog(t) - t + clog(tmp));
              }
              else {
                double complex tmp = pfac[0];
                for(int w=1; w<9; w++) tmp += pfac[w] / ((a-1) + w);
                const double complex t = (a-1) + 7.5;
                part1 = ln2pio2 + ((a-1) + 0.5)*clog(t) - t + clog(tmp);
              }
            }
            double complex part2;
            {
              const double complex a = 0.5*(4 + k - z);
              if(creal(a) < 0.5) {
                double complex tmp = pfac[0];
                for(int w=1; w<9; w++) tmp += pfac[w] / ((-a) + w);
                const double complex t = (-a) + 7.5;
                part2 = clogpi - clog(csin(M_PI*a)) -
                        (ln2pio2 + ((-a) + 0.5)*clog(t) - t + clog(tmp));
              }
              else {
                double complex tmp = pfac[0];
                for(int w=1; w<9; w++) tmp += pfac[w] / ((a-1) + w);
                const double complex t = (a-1) + 7.5;
                part2 = ln2pio2 + ((a-1) + 0.5)*clog(t) - t + clog(tmp);
              }
            }
            gl[j][k-ks][q] = -(z-1)*cexp((z-1)*ln2 + part1 - part2);
          }
        }
        // the case-0 kernel with z -> z-1, so Gamma(a+1) = a*Gamma(a)
        // gives gl[k]/gl[k-2] = (k-3+z)/(k+2-z)
        #pragma omp parallel for schedule(static)
        for (int q = 0; q < N[j][2]/2+1; q++) {
          for (int k = ks + 2; k < ke; k++) {
            const double complex z = nu + I * eta_m[j][q];
            gl[j][k-ks][q] = gl[j][k-ks-2][q] * (k - 3 + z) / (k + 2 - z);
          }
        }
        break;
      }
      case 2:
      {
        const int ks2 = (ks + 2 < ke) ? ks + 2 : ke;
        #pragma omp parallel for collapse(2) schedule(static)
        for (int k=ks; k<ks2; k++) {
          for(int q=0; q<N[j][2]/2+1; q++) {
            const double complex z = nu + I*eta_m[j][q];
            double complex part1;
            {
              const double complex a = 0.5*(k + z - 2);
              if(creal(a) < 0.5) {
                double complex tmp = pfac[0];
                for(int w=1; w<9; w++) tmp += pfac[w] / ((-a) + w);
                const double complex t = (-a) + 7.5;
                part1 = clogpi - clog(csin(M_PI*a)) -
                        (ln2pio2 + ((-a) + 0.5)*clog(t) - t + clog(tmp));
              }
              else {
                double complex tmp = pfac[0];
                for(int w=1; w<9; w++) tmp += pfac[w] / ((a-1) + w);
                const double complex t = (a-1) + 7.5;
                part1 = ln2pio2 + ((a-1) + 0.5)*clog(t) - t + clog(tmp);
              }
            }
            double complex part2;
            {
              const double complex a = 0.5*(5 + k - z);
              if(creal(a) < 0.5) {
                double complex tmp = pfac[0];
                for(int w=1; w<9; w++) tmp += pfac[w] / ((-a) + w);
                const double complex t = (-a) + 7.5;
                part2 = clogpi - clog(csin(M_PI*a)) -
                        (ln2pio2 + ((-a) + 0.5)*clog(t) - t + clog(tmp));
              }
              else {
                double complex tmp = pfac[0];
                for(int w=1; w<9; w++) tmp += pfac[w] / ((a-1) + w);
                const double complex t = (a-1) + 7.5;
                part2 = ln2pio2 + ((a-1) + 0.5)*clog(t) - t + clog(tmp);
              }
            }
            gl[j][k-ks][q] = (z-1)*(z-2)*cexp((z-2)*ln2+part1-part2);
          }
        }
        // the case-0 kernel with z -> z-2, so Gamma(a+1) = a*Gamma(a)
        // gives gl[k]/gl[k-2] = (k-4+z)/(k+3-z)
        #pragma omp parallel for schedule(static)
        for (int q = 0; q < N[j][2]/2+1; q++) {
          for (int k = ks + 2; k < ke; k++) {
            const double complex z = nu + I * eta_m[j][q];
            gl[j][k-ks][q] = gl[j][k-ks-2][q] * (k - 4 + z) / (k + 3 - z);
          }
        }
        break;
      }
      default:
      {
        log_fatal("unsupported derivative = %d", cfg[j].derivative);
        exit(1);
      }
    }
    if (NULL != h) {
      // Different recurrence origins are not interchangeable.
      for (int m=0; m<ke; m++) {
        if (h->end[m] > ks) {
          h->end[m] = 0;
        }
      }
      for (int m=ks; m<ke; m++) {
        memcpy(h->values+(size_t)m*nf, gl[j][m-ks],
               (size_t)nf*sizeof(double complex));
      }
      h->end[ks] = ke;
    }
  }
  // Per-component table of x^nu on the reversed grid, precomputed so
  // the SIMD normalization below multiplies instead of calling pow()
  // per element (y^-nu = x^nu / (k+1)^nu on this grid).
  double** x_pow_nu = (double**) malloc2d(SIZE2, Nx);
  #pragma omp parallel for collapse(2) schedule(static)
  for (int j=0; j<SIZE2; j++) {
    for (int q=0; q<Nx; q++) {
      const double xr = x[Nx - 1 - q];
      x_pow_nu[j][q] = (cfg[j].nu == 1.0) ? xr : pow(xr, cfg[j].nu);
    }
  }

  // Pack the active bin/component pairs once. A single team handles
  // all of their multipoles. Inactive rows still have to be zeroed.
  int* work = (int*) malloc1d_int(SIZE1*SIZE2);
  int nwork = 0;
  for (int i=0; i<SIZE1; i++) {
    if (converged[i]) {
      continue;
    }
    for (int j=0; j<SIZE2; j++) {
      if (NULL == active || active[i][j]) {
        work[nwork++] = i*SIZE2+j;
      } else {
        for (int k=ks; k<kmax; k++) {
          memset(Fy[i][j][k], 0, sizeof(double)*Nx);
        }
      }
    }
  }
  #pragma omp parallel for collapse(2) schedule(static)
  for (int r=0; r<nwork; r++) {
    for (int k=ks; k<kmax; k++) {
      const int i = work[r]/SIZE2;
      const int j = work[r]%SIZE2;
#ifdef _OPENMP
      const int id = omp_get_thread_num();
#else
      const int id = 0;
#endif
      const double lnbase = log(base_j[j] * y[i][k][0]);
      // Exploit the fact that the phase eta_m[j][q] is linear in q
      const double delta_phase = -eta_m[j][1] * lnbase;
      double step_re, step_im;
      cosmo_sincos(delta_phase, &step_im, &step_re);
      double phasor_re = 1.0; // Phasor starts at exp(i * 0) = 1 + 0i.
      double phasor_im = 0.0; // Phasor starts at exp(i * 0) = 1 + 0i.
      for(int q=0; q<(N[j][2]/2+1); q++) {
        fftw_complex val = toutfwd[i*SIZE2+j][q];
        if (q > 0 && (q % 1024) == 0) {
          // recompute the phasor exactly every 1024 steps, bounding the
          // rounding drift of the repeated complex multiply; at the
          // default grid sizes N/2 + 1 < 1024, so only boosted grids
          // reach this branch
          const double exact_phase = -eta_m[j][q] * lnbase;
          cosmo_sincos(exact_phase, &phasor_im, &phasor_re);
        }
        val *= phasor_re + I * phasor_im;
        // Rotate phasor by one step: phasor *= step.
        const double new_re = phasor_re*step_re - phasor_im*step_im;
        const double new_im = phasor_re*step_im + phasor_im*step_re;
        phasor_re = new_re;
        phasor_im = new_im;
        val *= gl[j][k-ks][q];
        outfwd[id][q] = conj(val);
      }

      // FFTW's new-array execute interface: The plan was created with
      // outfwd[0]/outbcw[0], but each OpenMP thread executes it on its
      // own buffers outfwd[id]/outbcw[id]. Do not replace this with
      // fftw_execute(planb[j]), which would use the plan's original arrays.
      fftw_execute_dft_c2r(planb[j], outfwd[id], outbcw[id]);

      // Normalization sqrt(pi)/4: the Mellin transform of the
      // spherical Bessel kernel is
      //
      //   integral_0^inf t^(z-1) j_l(t) dt
      //     = (sqrt(pi)/4) * 2^z * Gamma((l+z)/2) / Gamma((l+3-z)/2)
      //
      // (check l = 0, z = 1: integral j_0 = pi/2 = (sqrt(pi)/4)*2*
      // Gamma(1/2)). The 2^z * Gamma/Gamma part is carried by gl
      // above; the constant sqrt(pi)/4 is applied here. The
      // 1/N[j][2] normalizes FFTW's unnormalized c2r, and y^-nu
      // undoes the x^nu bias applied in p1. The output is read at
      // offset N[j][0], past the front guard band (see base_j).
      const double prefactor =
                  sqrtpi / (4.0 * N[j][2] * pow((double)(k + 1), cfg[j].nu));

      double* restrict Fy_ijk = Fy[i][j][k];
      const double* restrict ob = outbcw[id] + N[j][0];
      const double* restrict xnu = x_pow_nu[j];

      // scalar:
      //   for (int q = 0; q < Nx; q++) {
      //     Fy_ijk[q] = ob[q] * prefactor * xnu[q];
      //   }
      // ob[q] is the unnormalized inverse transform at chi node q (past
      // the front guard band) and xnu[q] = x[Nx-1-q]^nu, so
      // prefactor*xnu[q] = sqrt(pi)/(4 N[j][2]) y^-nu. The vector loop
      // takes nodes q..q+3 per pass (lane m holds node q + m) and
      // multiplies in the scalar order, (ob*prefactor)*xnu, so every
      // lane equals the scalar result bitwise; the scalar tail finishes
      // the last Nx % 4 nodes.
      //
      // prefactor in all four lanes (set1 copies one scalar into every
      // lane)
      v4d vpre = simde_mm256_set1_pd(prefactor); // [pf | pf | pf | pf]

      int q = 0;
      for (; q <= Nx - 4; q += 4) {
        // ob[q..q+3]: the transform at chi nodes q..q+3 (loadu reads
        // four consecutive doubles; no vector-aligned address needed)
        v4d vob  = simde_mm256_loadu_pd(ob + q);  // ob[q..q+3]
        // xnu[q..q+3]: x^nu at the same four chi nodes
        v4d vxnu = simde_mm256_loadu_pd(xnu + q); // xnu[q..q+3]
        // first multiply, lane m = ob[q+m]*prefactor:
        //   vtmp = [ ob[q]*pf | ob[q+1]*pf | ob[q+2]*pf | ob[q+3]*pf ]
        v4d vtmp = simde_mm256_mul_pd(vob, vpre);
        // second multiply, lane m = (ob[q+m]*prefactor)*xnu[q+m]:
        //   vres = [ vtmp[0]*xnu[q] | ... | vtmp[3]*xnu[q+3] ]
        v4d vres = simde_mm256_mul_pd(vtmp, vxnu);
        // Store 4 results back to Fy_ijk[q..q+3]
        simde_mm256_storeu_pd(Fy_ijk + q, vres);
      }
      for (; q < Nx; q++) { // Scalar tail
        Fy_ijk[q] = ob[q] * prefactor * xnu[q];
      }
    }
  }
  free(work);
  free(x_pow_nu);
  return;
}

// Runtime switch of the nonlinear Kaiser terms (generic_interface.cpp
// init_nonlinear_kaiser_gg; yaml key nonlinear_kaiser). w_gg_tomo keys
// its cache on the flag, so one process can flip it and get each vector
// back bitwise. flag = 1 refuses include_HOD_GX = 1 (no RSD rows there).
// ---------------------------------------------------------------------------
void set_nonlinear_kaiser_GG(const int flag)
{
  if (flag != 0 && flag != 1) {
    log_fatal("invalid use_nonlinear_kaiser_GG = %d (0 or 1)", flag);
    exit(1);
  }
  if (1 == flag && 1 == include_HOD_GX) {
    log_fatal("use_nonlinear_kaiser_GG = 1 requires include_HOD_GX = 0");
    exit(1);
  }
  use_nonlinear_kaiser_GG = flag;
}

// ---------------------------------------------------------------------------
// The early-exit tolerances the real-space non-Limber C_l use: the settings
// of init_nonlimber_tolerance (Ntable.NL_tol_gg for w_gg_tomo,
// Ntable.NL_tol_gs for w_gammat_tomo), divided by 1 + 2 (AB - 1) when the
// global accuracy boost AB = Ntable.accuracy_boost of init_accuracy_boost
// exceeds 1: AB = 2 gives a third, AB = 3 a fifth, so a higher boost also
// shrinks the switching step the early exit leaves in the model. At
// AB <= 1 the setting is used as is; a setting of 0 (no early exit) stays
// 0 at every boost. Both callers key their caches on the value returned
// here; init_accuracy_boost also bumps Ntable.random.
// ---------------------------------------------------------------------------
static double nonlimber_tolerance_boosted(const double tolerance)
{
  if (Ntable.accuracy_boost > 1.0) {
    return tolerance/(1.0 + 2.0*(Ntable.accuracy_boost - 1.0));
  }
  return tolerance;
}

double nonlimber_tolerance_gg(void)
{
  return nonlimber_tolerance_boosted(Ntable.NL_tol_gg);
}

double nonlimber_tolerance_gs(void)
{
  return nonlimber_tolerance_boosted(Ntable.NL_tol_gs);
}

// The four FPTkaiser templates at the FFTLog wavenumbers of one block
// of multipoles, with ell the multipole (the loop index k below) and q
// the node of the reciprocal (wavenumber) grid:
//
//   tmpl[m][ell - ks][q],  m one of {P22_dt, P22_tt, A_d, A_t},
//
// evaluated at the physical wavenumber yk[ell][q] in 1/Mpc, which
// times real_coverH0 = c/H0 in Mpc becomes the dimensionless internal
// wavenumber of the table's ln k axis. The templates keep the table's
// power-spectrum units, (c/H0)^3 at a = 1, and are zero outside its k
// range. The grid does not depend on the bin, so one block serves all.
// get_FPT_kaiser must have run (serially) for this cosmology.
void nl_kaiser_templates_block(
    double* const* const yk,    // wavenumbers [k][q] in 1/Mpc
    const int ks,               // first multipole of the block
    const int ke,               // one past the last
    const int nchi,             // chi (and wavenumber) nodes
    const double real_coverH0,  // c/H0 in Mpc
    double*** const tmpl        // out: the four templates, (c/H0)^3
                                // [4][>= ke - ks][nchi]
  )
{
  const double lnkmin = log(FPTkaiser.krange[RANGE_MIN]);
  const double lnkmax = log(FPTkaiser.krange[RANGE_MAX]);
  const double dlnk   = (lnkmax - lnkmin)/FPTkaiser.N;
  #pragma omp parallel for collapse(2) schedule(static)
  for (int k=ks; k<ke; k++) {
    for (int q=0; q<nchi; q++) {
      const double lnk = log(yk[k][q]*real_coverH0);
      const int in = (lnk >= lnkmin && lnk <= lnkmax);
      for (int m=0; m<4; m++) {
        tmpl[m][k - ks][q] = in ? interpol1d(FPTkaiser.tab[m], FPTkaiser.N,
                                             lnkmin, lnkmax, dlnk, lnk) : 0.0;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// cfftlog_ells_p2_lowrank: the thin-bin copy of cfftlog_ells_p2, used
// by both thin-bin gg cores (the low-rank engine and the FKEM twin with
// cross pairs).
//
// The mathematics, the per-(row, slot, multipole) arithmetic and
// therefore the outputs are identical to the shared engine's. Only the
// parallel layout differs: the per-row parallel regions become one
// flattened worklist region per block (the scheduling banner below).
// With narrow bins the radial rows (nbins in the FKEM twin,
// nbins*(1+nrank) in the low-rank engine) can reach the hundreds; with
// the handful of wide bins of a photometric survey the layout matters
// little either way.
//
// The separate copy keeps every other project on the shared engine's
// exact code path. Keep the two bodies in sync when the transform
// mathematics changes.
//
// Everything else - the wavenumber grid and its aliased-y fill, the
// Bessel kernel and its Gamma recurrence, the inverse FFT and its
// normalization, the thread safety, the cache invalidation, the entry
// validation and the full parameter list - is documented at
// cfftlog_ells_p2, which this copy matches argument for argument.
// ---------------------------------------------------------------------------
void cfftlog_ells_p2_lowrank(
    double* const x,                        // chi grid, length Nx, from p1
    int const Nx,                           // number of chi grid points
    config* const cfg,                      // FFTLog config per component
    int const LMAX,                         // max multipole; clips ke
    double* const* const* const y,          // out: wavenumber grid
                                            // [SIZE1][LMAX][Nx]
    double* const* const* const* const Fy,  // out: projected functions
                                            // [SIZE1][SIZE2][LMAX][Nx]
    fftw_complex* const* const toutfwd,     // from p1 [SIZE1*SIZE2][Nmax/2+1]
    double* const* const eta_m,             // from p1 [SIZE2][Nmax/2+1]
    int  N[][3],                            // N[j] = {N_pad, Nx, FFT size}
    int const Nmax,                         // max N[j][2] over components
    int const ks,                           // first multipole (inclusive)
    int const ke,                           // last multipole (exclusive)
    const int* const converged,             // [SIZE1]; 1 = skip row i
    const int* const* const active,         // [SIZE1][SIZE2]; NULL = all on
    int const SIZE1,                        // number of radial rows (bins)
    int const SIZE2                         // radial components (2 or 3)
  )
{
  validate_fftlog_shape(Nx, cfg, N, Nmax, SIZE1, SIZE2, __func__);
  if (LMAX < 1 || ks < 0 || ks >= ke) {
    log_fatal("%s: invalid multipole range", __func__);
    exit(1);
  }
  static int cache[MAX_SIZE_ARRAYS];
  static int cached_N2[MAX_SIZE_ARRAYS]; // track N[j][2] for FFTW plan validity
  static fftw_complex** outfwd = NULL;
  static double** outbcw = NULL;
  static double complex*** gl = NULL;
  static fftw_plan* planb = NULL;
  static double* base_j = NULL;
  static double pfac[] = {0.99999999999980993227684700473478,
                           676.520368121885098567009190444019,
                          -1259.13921672240287047156078755283,
                           771.3234287776530788486528258894,
                          -176.61502916214059906584551354,
                           12.507343278686904814458936853,
                          -0.13857109526572011689554707,
                           9.984369578019570859563e-6,
                           1.50563273514931155834e-7};

  if (SIZE1 < 1 || SIZE2 < 1) {
    log_fatal("SIZE1 and SIZE2 must be >= 1"); exit(1);
  }

  const int kmax = (ke < LMAX) ? ke : LMAX;
  const int BLOCK = ke - ks;
  #ifdef _OPENMP
  const int NTHREADS = omp_get_max_threads();
  #else
  const int NTHREADS = 1;
  #endif
  const double sqrtpi = sqrt(M_PI);
  const double ln2 = log(2.);
  const double x0   = x[0];
  const double dlnx = log(x[1]/x[0]);
  const double complex clogpi = clog(M_PI);
  const double ln2pio2 = 0.5*log(2*M_PI);

  int rebuild = (outfwd == NULL   ||
      NTHREADS != cache[0] ||
      Nmax != cache[1] ||
      BLOCK > cache[2] ||
      SIZE2 != cache[3]);
  for (int j=0; j<SIZE2 && !rebuild; j++) {
    if (cached_N2[j] != N[j][2]) rebuild = 1;
  }

  if (rebuild)
  {
    if (gl != NULL) free((void*) gl);
    gl = (double complex***) malloc3d_complex(SIZE2, BLOCK, Nmax/2+1);

    if (outfwd != NULL) free((void*) outfwd);
    outfwd = (fftw_complex**) malloc2d_fftwc(NTHREADS, Nmax/2+1);

    if (outbcw != NULL) free((void*) outbcw);
    outbcw = (double**) malloc2d(NTHREADS, Nmax);

    if (planb != NULL) {
      for (int j=0; j<cache[3]; j++) fftw_destroy_plan(planb[j]);
      free(planb);
    }
    planb = (fftw_plan*) malloc(sizeof(fftw_plan)*SIZE2);
    if (!planb) { log_fatal("FFTW plan allocation failed"); exit(1); }
    for(int j=0; j<SIZE2; j++) {
      planb[j] = fftw_plan_dft_c2r_1d(N[j][2],
                                      outfwd[0],
                                      outbcw[0],
                                      FFTW_ESTIMATE);
      if (!planb[j]) { log_fatal("FFTW inverse plan failed"); exit(1); }
    }

    if (base_j != NULL) free((void*) base_j);
    base_j = (double*) malloc1d(SIZE2);

    cache[0] = NTHREADS;
    cache[1] = Nmax;
    cache[2] = BLOCK;
    cache[3] = SIZE2;
    for (int j=0; j<SIZE2; j++) {
      cached_N2[j] = N[j][2];
    }
  }

  for(int j=0; j<SIZE2; j++) {
    base_j[j] = x0 / exp(2 * N[j][0] * dlnx); // x depends on cosmo (chi_min/max)
  }

  // Output wavenumber grid y[i][k][q] = (k+1)/x[Nx-1-q], as in
  // cfftlog_ells_p2 (the reciprocal grid; (k+1) rescales it per multipole).
  //
  // The grid does not depend on the row i, and both thin-bin gg cores
  // alias every y[i] to one shared row table: with many rows, distinct
  // copies would multiply one table by the row count, each copy a
  // duplicate write.
  //
  // The aliasing is detected by pointer identity of the first two
  // rows, and the shared table is then filled once, through row 0, so
  // no two threads ever write the same entry. Only two layouts are
  // supported - every row aliased to row 0's table, or every row
  // distinct (n_y_rows = SIZE1) - so the y[1] == y[0] test decides
  // completely; a partially aliased y would be a caller bug this guard
  // cannot see.
  const int n_y_rows = (SIZE1 > 1 && y[1] == y[0]) ? 1 : SIZE1;
  #pragma omp parallel for collapse(2) schedule(static)
  for(int i=0; i<n_y_rows; i++) {
    for(int q=0; q<Nx; q++) { // q < Nx
      for (int k=ks; k<kmax; k++) {
        y[i][k][q] = (k + 1.) / x[Nx -1 -q];
      }
    }
  }

  for(int j=0; j<SIZE2; j++) {
    const double nu = cfg[j].nu;
    switch(cfg[j].derivative)
    {
      case 0:
      {
        const int ks2 = (ks + 2 < ke) ? ks + 2 : ke;

        #pragma omp parallel for collapse(2) schedule(static)
        for (int k=ks; k<ks2; k++) {
          for(int q=0; q<N[j][2]/2+1; q++)
          {
            const double complex z = nu + I*eta_m[j][q];
            double complex part1; // lnGamma((k+z)/2)
            {
              const double complex a = 0.5*(k + z);
              if(creal(a) < 0.5) {
                double complex tmp = pfac[0];
                for(int w=1; w<9; w++) tmp += pfac[w] / ((-a) + w);
                const double complex t = (-a) + 7.5;
                part1 = clogpi - clog(csin(M_PI*a)) -
                        (ln2pio2 + ((-a) + 0.5)*clog(t) - t + clog(tmp));
              }
              else {
                double complex tmp = pfac[0];
                for(int w=1; w<9; w++) tmp += pfac[w] / ((a-1) + w);
                const double complex t = (a-1) + 7.5;
                part1 = ln2pio2 + ((a-1) + 0.5)*clog(t) - t + clog(tmp);
              }
            }
            double complex part2; // lnGamma((3+k-z)/2), same branches
            {
              const double complex a = 0.5*(3 + k - z);
              if(creal(a) < 0.5) {
                double complex tmp = pfac[0];
                for(int w=1; w<9; w++) tmp += pfac[w] / ((-a) + w);
                const double complex t = (-a) + 7.5;
                part2 = clogpi - clog(csin(M_PI*a)) -
                        (ln2pio2 + ((-a) + 0.5)*clog(t) - t + clog(tmp));
              }
              else {
                double complex tmp = pfac[0];
                for(int w=1; w<9; w++) tmp += pfac[w] / ((a-1) + w);
                const double complex t = (a-1) + 7.5;
                part2 = ln2pio2 + ((a-1) + 0.5)*clog(t) - t + clog(tmp);
              }
            }
            gl[j][k-ks][q] = cexp(z*ln2 + part1 - part2);
          }
        }
        #pragma omp parallel for schedule(static)
        for (int q = 0; q < N[j][2]/2+1; q++) {
          const double complex z = nu + I * eta_m[j][q];
          for (int k=ks+2; k < ke; k++) {
            gl[j][k-ks][q] = gl[j][k-ks-2][q] * (k-2+z) / (k + 1 - z);
          }
        }
        break;
      }
      case 1:
      {
        const int ks2 = (ks + 2 < ke) ? ks + 2 : ke;
        #pragma omp parallel for collapse(2) schedule(static)
        for (int k = ks; k < ks2; k++) {
          for(int q=0; q<N[j][2]/2+1; q++) {
            const double complex z = nu + I*eta_m[j][q];
            double complex part1;
            {
              const double complex a = 0.5*(k + z - 1.);
              if(creal(a) < 0.5) {
                double complex tmp = pfac[0];
                for(int w=1; w<9; w++) tmp += pfac[w] / ((-a) + w);
                const double complex t = (-a) + 7.5;
                part1 = clogpi - clog(csin(M_PI*a)) -
                        (ln2pio2 + ((-a) + 0.5)*clog(t) - t + clog(tmp));
              }
              else {
                double complex tmp = pfac[0];
                for(int w=1; w<9; w++) tmp += pfac[w] / ((a-1) + w);
                const double complex t = (a-1) + 7.5;
                part1 = ln2pio2 + ((a-1) + 0.5)*clog(t) - t + clog(tmp);
              }
            }
            double complex part2;
            {
              const double complex a = 0.5*(4 + k - z);
              if(creal(a) < 0.5) {
                double complex tmp = pfac[0];
                for(int w=1; w<9; w++) tmp += pfac[w] / ((-a) + w);
                const double complex t = (-a) + 7.5;
                part2 = clogpi - clog(csin(M_PI*a)) -
                        (ln2pio2 + ((-a) + 0.5)*clog(t) - t + clog(tmp));
              }
              else {
                double complex tmp = pfac[0];
                for(int w=1; w<9; w++) tmp += pfac[w] / ((a-1) + w);
                const double complex t = (a-1) + 7.5;
                part2 = ln2pio2 + ((a-1) + 0.5)*clog(t) - t + clog(tmp);
              }
            }
            gl[j][k-ks][q] = -(z-1)*cexp((z-1)*ln2 + part1 - part2);
          }
        }
        #pragma omp parallel for schedule(static)
        for (int q = 0; q < N[j][2]/2+1; q++) {
          for (int k = ks + 2; k < ke; k++) {
            const double complex z = nu + I * eta_m[j][q];
            gl[j][k-ks][q] = gl[j][k-ks-2][q] * (k - 3 + z) / (k + 2 - z);
          }
        }
        break;
      }
      case 2:
      {
        const int ks2 = (ks + 2 < ke) ? ks + 2 : ke;
        #pragma omp parallel for collapse(2) schedule(static)
        for (int k=ks; k<ks2; k++) {
          for(int q=0; q<N[j][2]/2+1; q++) {
            const double complex z = nu + I*eta_m[j][q];
            double complex part1;
            {
              const double complex a = 0.5*(k + z - 2);
              if(creal(a) < 0.5) {
                double complex tmp = pfac[0];
                for(int w=1; w<9; w++) tmp += pfac[w] / ((-a) + w);
                const double complex t = (-a) + 7.5;
                part1 = clogpi - clog(csin(M_PI*a)) -
                        (ln2pio2 + ((-a) + 0.5)*clog(t) - t + clog(tmp));
              }
              else {
                double complex tmp = pfac[0];
                for(int w=1; w<9; w++) tmp += pfac[w] / ((a-1) + w);
                const double complex t = (a-1) + 7.5;
                part1 = ln2pio2 + ((a-1) + 0.5)*clog(t) - t + clog(tmp);
              }
            }
            double complex part2;
            {
              const double complex a = 0.5*(5 + k - z);
              if(creal(a) < 0.5) {
                double complex tmp = pfac[0];
                for(int w=1; w<9; w++) tmp += pfac[w] / ((-a) + w);
                const double complex t = (-a) + 7.5;
                part2 = clogpi - clog(csin(M_PI*a)) -
                        (ln2pio2 + ((-a) + 0.5)*clog(t) - t + clog(tmp));
              }
              else {
                double complex tmp = pfac[0];
                for(int w=1; w<9; w++) tmp += pfac[w] / ((a-1) + w);
                const double complex t = (a-1) + 7.5;
                part2 = ln2pio2 + ((a-1) + 0.5)*clog(t) - t + clog(tmp);
              }
            }
            gl[j][k-ks][q] = (z-1)*(z-2)*cexp((z-2)*ln2+part1-part2);
          }
        }
        #pragma omp parallel for schedule(static)
        for (int q = 0; q < N[j][2]/2+1; q++) {
          for (int k = ks + 2; k < ke; k++) {
            const double complex z = nu + I * eta_m[j][q];
            gl[j][k-ks][q] = gl[j][k-ks-2][q] * (k - 4 + z) / (k + 3 - z);
          }
        }
        break;
      }
      default:
      {
        log_fatal("unsupported derivative = %d", cfg[j].derivative);
        exit(1);
      }
    }
  }
  double** x_pow_nu = (double**) malloc2d(SIZE2, Nx);
  #pragma omp parallel for collapse(2) schedule(static)
  for (int j=0; j<SIZE2; j++) {
    for (int q=0; q<Nx; q++) {
      const double xr = x[Nx - 1 - q];
      x_pow_nu[j][q] = (cfg[j].nu == 1.0) ? xr : pow(xr, cfg[j].nu);
    }
  }

  // ---- flattened transform scheduling (the lowrank specialization) ----
  //
  // The shared engine (cfftlog_ells_p2) opens one parallel region per
  // radial row. That is fine for its callers' handful of rows.
  //
  // The lowrank gg path can bring hundreds of rows per 16-multipole
  // block when the bins are narrow (many bins times many ranks):
  // thousands of tiny regions per evaluation, whose static chunks mix
  // inverse FFTs of two different lengths with skipped slots.
  // Profiles of that layout show threads parked at each region's
  // barrier, waiting behind its slowest chunk.
  //
  // Here every (row, slot) pair that has transforms to run becomes
  // one work item first, and one parallel region per block executes
  // all (item, multipole) pairs under a dynamic schedule: a thread
  // that finishes early takes the next pair instead of idling.
  //
  // Each iteration writes only its own Fy[i][j][k] row through its
  // own per-thread FFT buffers, so the assignment of items to threads
  // cannot change a bit of the output.
  int nwork = 0; // (row, slot) pairs that run inverse FFTs
  int nzero = 0; // active-mask holes to zero-fill instead
  int* work_ij = (int*) malloc(sizeof(int)*2*SIZE1*SIZE2);
  int* zero_ij = (int*) malloc(sizeof(int)*2*SIZE1*SIZE2);
  if (NULL == work_ij || NULL == zero_ij) {
    log_fatal("array allocation failed"); exit(1);
  }
  for (int i=0; i<SIZE1; i++) {
    if (converged[i]) {
      continue;
    }
    for (int j=0; j<SIZE2; j++) {
      if (active != NULL && !active[i][j]) {
        zero_ij[2*nzero] = i;
        zero_ij[2*nzero + 1] = j;
        nzero++;
      }
      else {
        work_ij[2*nwork] = i;
        work_ij[2*nwork + 1] = j;
        nwork++;
      }
    }
  }

  // zero kernels: their block rows are zero-filled, never transformed
  // (bitwise what transforming the zero kernel would store)
  #pragma omp parallel for collapse(2) schedule(static)
  for (int w=0; w<nzero; w++) {
    for (int k=ks; k<kmax; k++) {
      const int i = zero_ij[2*w];
      const int j = zero_ij[2*w + 1];
      for (int q=0; q<Nx; q++) {
        Fy[i][j][k][q] = 0.0;
      }
    }
  }

  // The one transform region of the block (the scheduling banner
  // above). An iteration is work item w at multipole k: rotate row
  // w's forward coefficients by the base phase, apply the Bessel
  // kernel gl, inverse-FFT through this thread's own buffers, and
  // normalize the unpadded window into Fy[i][j][k].
  //
  // Chunk size 1: one inverse FFT dwarfs the scheduling overhead, and
  // the pairs cost unevenly (the slots mix two FFT lengths), which is
  // the reason for self-scheduling.
  #pragma omp parallel for collapse(2) schedule(dynamic, 1)
  for (int w=0; w<nwork; w++) {
    for (int k=ks; k<kmax; k++) {
      const int i = work_ij[2*w];
      const int j = work_ij[2*w + 1];
#ifdef _OPENMP
      const int id = omp_get_thread_num();
#else
      const int id = 0;
#endif
      const double lnbase = log(base_j[j] * y[i][k][0]);
      const double delta_phase = -eta_m[j][1] * lnbase;
      double step_re, step_im;
      cosmo_sincos(delta_phase, &step_im, &step_re);
      double phasor_re = 1.0; // Phasor starts at exp(i * 0) = 1 + 0i.
      double phasor_im = 0.0; // Phasor starts at exp(i * 0) = 1 + 0i.
      for(int q=0; q<(N[j][2]/2+1); q++) {
        fftw_complex val = toutfwd[i*SIZE2+j][q];
        if (q > 0 && (q % 1024) == 0) {
          const double exact_phase = -eta_m[j][q] * lnbase;
          cosmo_sincos(exact_phase, &phasor_im, &phasor_re);
        }
        val *= phasor_re + I * phasor_im;
        const double new_re = phasor_re*step_re - phasor_im*step_im;
        const double new_im = phasor_re*step_im + phasor_im*step_re;
        phasor_re = new_re;
        phasor_im = new_im;
        val *= gl[j][k-ks][q];
        outfwd[id][q] = conj(val);
      }

      fftw_execute_dft_c2r(planb[j], outfwd[id], outbcw[id]);

      const double prefactor =
                  sqrtpi / (4.0 * N[j][2] * pow((double)(k + 1), cfg[j].nu));

      double* restrict Fy_ijk = Fy[i][j][k];
      const double* restrict ob = outbcw[id] + N[j][0];
      const double* restrict xnu = x_pow_nu[j];

      v4d vpre = simde_mm256_set1_pd(prefactor); // [pf | pf | pf | pf]

      int q = 0;
      for (; q <= Nx - 4; q += 4) {
        v4d vob  = simde_mm256_loadu_pd(ob + q);  // ob[q..q+3]
        v4d vxnu = simde_mm256_loadu_pd(xnu + q); // xnu[q..q+3]
        v4d vtmp = simde_mm256_mul_pd(vob, vpre);
        v4d vres = simde_mm256_mul_pd(vtmp, vxnu);
        simde_mm256_storeu_pd(Fy_ijk + q, vres);
      }
      for (; q < Nx; q++) { // Scalar tail
        Fy_ijk[q] = ob[q] * prefactor * xnu[q];
      }
    }
  }
  free((void*) work_ij);
  free((void*) zero_ij);
  free((void*) x_pow_nu);
  return;
}

// The cross-pair corrections of one evaluation, stashed between the
// two Fourier entry points.
//
// Why a stash? The pair corrections come out of the same core run as
// the autos - the transforms are shared, and a second run would
// double the dominant cost. So the Fourier auto fill (the low-rank
// C_gg_tomo_lowrank_ells or the FKEM C_gg_tomo_fkem_pairs_ells,
// whichever path is active; the data-vector assembly calls it first)
// leaves the band-center corrections here for C_gg_cross_tomo_ells.
//
// The supported sequence is a caller obligation: the auto entry
// first, then the pair entry, in the same evaluation, with identical
// band centers and unchanged pair list, model and window state, and
// the stash consumed once. The keys (nonces, sizes, flags) plus the
// fresh flag reject the mismatches they record - a changed cosmology,
// table set, pair count, band count, window setting, Kaiser flag,
// galaxy bias, lens photo-z, lens n(z), RSD switch or low-rank setting
// (switch, cap, rank) - and any such call order is fatal. They do not
// compare the band-center values themselves or every model input, so
// matching those stays part of the obligation, not something the keys
// check.
//
// The keys, in field order, all taken at fill time:
//   [0]  cosmology.random            [7]  nuisance.random_photoz_clustering
//   [1]  Ntable.random               [8]  redshift.random_clustering
//   [2]  npairs                      [9]  include_RSD_GG
//   [3]  nell                        [10] use_lowrank_DD_GG
//   [4]  gg_kwin.nonce (window)      [11] lowrank_DD_GG_lmax
//   [5]  use_nonlinear_kaiser_GG     [12] lowrank_DD_GG_nrank
//   [6]  nuisance.random_galaxy_bias
static double** ggx_stash = NULL;   // [npairs][nell] corrections
static uint64_t ggx_stash_key[13];   // the keys above
static int ggx_stash_fresh = 0;     // 1 = filled and not yet consumed

// Fill the stash from one core run's pair corrections Clx[n][l], given
// at the integer multipoles below the engine's cap LNL: the same
// band-center interpolation as the auto splice, then the keys that tie
// the stash to this evaluation.
//
// Clx = NULL stores zeros: no band center fell below the cap, so every
// pair stays Limber.
void ggx_stash_store(
    const double* ells,           // band centers (length nell)
    const int nell,               // number of band centers
    const int LNL,                // the engine's multipole cap
    const int npairs,             // number of installed pairs
    double* const* const Clx      // pair corrections [npairs][LNL] (or NULL)
  )
{
  if (ggx_stash == NULL ||
      ggx_stash_key[2] != (uint64_t) npairs ||
      ggx_stash_key[3] != (uint64_t) nell) {
    if (ggx_stash != NULL) {
      free((void*) ggx_stash);
    }
    ggx_stash = (double**) malloc2d(npairs, nell);
  }
  // every (pair, band center) writes only its own entry; both engines
  // run tol = 0, so no pair ever freezes below the cap
  #pragma omp parallel for collapse(2) schedule(static)
  for (int n=0; n<npairs; n++) {
    for (int i=0; i<nell; i++) {
      ggx_stash[n][i] = 0.0;
      if (NULL != Clx && ells[i] >= 1.0 && ells[i] < LNL - 1.0) {
        const int l0 = (int) floor(ells[i]);
        const double t = ells[i] - l0;
        const double d0 = Clx[n][l0];
        const double d1 = (l0 + 1 < LNL) ? Clx[n][l0 + 1] : 0.0;
        ggx_stash[n][i] = (1.0 - t)*d0 + t*d1;
      }
    }
  }
  ggx_stash_key[0] = cosmology.random;
  ggx_stash_key[1] = Ntable.random;
  ggx_stash_key[2] = (uint64_t) npairs;
  ggx_stash_key[3] = (uint64_t) nell;
  ggx_stash_key[4] = gg_kwin.nonce; // a stash serves one window setting
  ggx_stash_key[5] = (uint64_t) use_nonlinear_kaiser_GG;
  ggx_stash_key[6] = nuisance.random_galaxy_bias;
  ggx_stash_key[7] = nuisance.random_photoz_clustering;
  ggx_stash_key[8] = redshift.random_clustering;
  ggx_stash_key[9] = (uint64_t) include_RSD_GG;
  ggx_stash_key[10] = (uint64_t) use_lowrank_DD_GG;
  ggx_stash_key[11] = (uint64_t) lowrank_DD_GG_lmax;
  ggx_stash_key[12] = (uint64_t) lowrank_DD_GG_nrank;
  ggx_stash_fresh = 1;
}


// ---------------------------------------------------------------------------
// The Fourier-space gg cross block: one spectrum per installed pair
// at the band centers of the data vector.
//
// With non-Limber autos (adopt_limber_gg = 0), each pair is the Limber
// base computed here plus the stashed correction of this evaluation's
// core run: the pair pass of C_cl_tomo_lowrank_core with the low-rank
// path on, of the FKEM twin C_cl_tomo_fkem_pairs_core with it off. Each
// cuts off where its autos do.
//
// With Limber autos (adopt_limber_gg = 1, where no non-Limber core
// runs), the pairs are Limber at every multipole - consistent with the
// autos.
//
// Parameters:
//   ells - band centers (length nell)
//   nell - number of band centers
//   out  - out: gg cross-pair C_l at the band centers
//          [gg_cross_npairs][nell]
// ---------------------------------------------------------------------------
void C_gg_cross_tomo_ells(
    const double* ells,  // band centers (length nell)
    const int nell,      // number of band centers
    double** out         // out: cross-pair C_l^gg [gg_cross_npairs][nell]
  )
{
  if (gg_cross_npairs <= 0) {
    log_fatal("C_gg_cross_tomo_ells: no pair list installed "
              "(set_gg_cross_pairs)");
    exit(1);
  }
  // the Limber value of every pair at every band center: the base the
  // non-Limber correction (FKEM or low-rank, below) sits on
  C_gg_cross_tomo_limber_nointerp_ells(ells, nell, out);

  // The correction exists whenever the autos ran a non-Limber core this
  // evaluation (FKEM or low-rank); with Limber autos the Limber base
  // alone is the consistent prediction.
  if (0 == like.adopt_limber[LIMBER_GG]) {
    // The Fourier auto entry stashed these corrections in the same core
    // run (the contract at ggx_stash). A missing or out-of-date stash is
    // a call order this path does not support - stopped, never papered
    // over with a silent recomputation.
    if (0 == ggx_stash_fresh ||
        fdiff2(ggx_stash_key[0], cosmology.random) ||
        fdiff2(ggx_stash_key[1], Ntable.random) ||
        ggx_stash_key[2] != (uint64_t) gg_cross_npairs ||
        ggx_stash_key[3] != (uint64_t) nell ||
        ggx_stash_key[4] != gg_kwin.nonce ||
        ggx_stash_key[5] != (uint64_t) use_nonlinear_kaiser_GG ||
        fdiff2(ggx_stash_key[6], nuisance.random_galaxy_bias) ||
        fdiff2(ggx_stash_key[7], nuisance.random_photoz_clustering) ||
        fdiff2(ggx_stash_key[8], redshift.random_clustering) ||
        ggx_stash_key[9] != (uint64_t) include_RSD_GG ||
        ggx_stash_key[10] != (uint64_t) use_lowrank_DD_GG ||
        ggx_stash_key[11] != (uint64_t) lowrank_DD_GG_lmax ||
        ggx_stash_key[12] != (uint64_t) lowrank_DD_GG_nrank) {
      log_fatal("C_gg_cross_tomo_ells: no fresh cross corrections for "
                "this evaluation - the auto gg block must be computed "
                "first, in the same evaluation (the data-vector "
                "assembly does this)");
      exit(1);
    }
    for (int n=0; n<gg_cross_npairs; n++) {
      for (int i=0; i<nell; i++) {
        out[n][i] += ggx_stash[n][i];
      }
    }
    ggx_stash_fresh = 0; // consumed: one stash serves one evaluation
  }
}
