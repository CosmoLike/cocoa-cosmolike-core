#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <complex.h>
#include <string.h>
#include <time.h>
#include <limits.h>
#include <stdint.h>
#include <fftw3.h>
#include <gsl/gsl_math.h>
#include "cfastpt.h"
#include "utils_cfastpt.h"
#include "utils_complex_cfastpt.h"

#include "../cosmolike/basics.h"
#include "../log.c/src/log.h"

#ifdef _OPENMP
#include <omp.h>
#endif

// The FFTW calls take int lengths. Check each addition before forming
// the padded length and leave space for the length 2*N+1 convolution.
// The next smooth FFT length is checked separately after rounding.
static void check_grid(
    const double* x,             // sampled wavenumbers
    const double* fx,            // sampled power spectrum
    const long n,                // original sample count
    const int terms,             // number of integrals
    const fastpt_config* config  // padding, extrapolation and window
  )
{
  const long pad = config->N_pad;
  const long low = config->N_extrap_low;
  const long high = config->N_extrap_high;
  const long limit = (INT_MAX-1)/2;
  const double width = config->c_window_width;
  if (n < 2 || n > limit || terms < 1 ||
      pad < 0 || low < 0 || high < 0 ||
      pad > (limit-n)/2 || low > limit-n-2*pad ||
      high > limit-n-2*pad-low) {
    log_fatal("C-FAST-PT: invalid or excessive grid size");
    exit(1);
  }
  if (!isfinite(width) || width < 0. || width > 1. ||
      !isfinite(x[0]) || !isfinite(x[1]) || !(x[0] > 0.) ||
      !(x[1] > x[0]) || !isfinite(x[1]/x[0]) || !(x[1]/x[0] > 1.)) {
    log_fatal("C-FAST-PT: expected a positive increasing grid and a window in [0,1]");
    exit(1);
  }
  for (long i = 0; i < n; i++) {
    if (!isfinite(x[i]) || !(x[i] > 0.) || !isfinite(fx[i])) {
      log_fatal("C-FAST-PT: nonfinite power or invalid k at %ld", i);
      exit(1);
    }
  }
}

// Allocate ordinary and FFTW-aligned storage with the matching allocator.
static void *checked_malloc(size_t bytes) {
  void *ptr = malloc(bytes);
  if (!ptr) {
    log_fatal("CFASTPT: malloc failed for %zu bytes", bytes);
    exit(1);
  }
  return ptr;
}

static void *checked_fftw_malloc(size_t bytes) {
  void *ptr = fftw_malloc(bytes);
  if (!ptr) {
    log_fatal("CFASTPT: fftw_malloc failed for %zu bytes", bytes);
    exit(1);
  }
  return ptr;
}

// Keep every FFTW runtime pointer in the plan template's SIMD class.
static void check_alignment(const void *sample, const void *actual) {
  if (fftw_alignment_of((double *)sample) !=
      fftw_alignment_of((double *)actual)) {
    log_fatal("C-FAST-PT: FFTW plan alignment mismatch");
    exit(1);
  }
}

static long complex_stride(long length) {
  return (length + 3) / 4 * 4;
}

static long real_stride(long length) {
  return (length + 7) / 8 * 8;
}


// -----------------------------------------------------------------------------
// -----------------------------------------------------------------------------
// -----------------------------------------------------------------------------
// INTRINSIC ALIGNMENTS (TATT): J_abJ1J2Jk
// -----------------------------------------------------------------------------
// -----------------------------------------------------------------------------
// -----------------------------------------------------------------------------

// next_fft_size (basics.c) rounds the convolution lengths here up to
// the next number whose only prime factors are 2, 3, 5 and 7, the
// radices FFTW transforms fastest; J_abl takes its even padded
// length from the sibling next_even_fft_size_radix7.

// ---------------------------------------------------------------------------
// J_abJ1J2Jk: Core FAST-PT computation engine
// ---------------------------------------------------------------------------
// Name breakdown
//   J        The function computes J-type integrals involving angular
//              momentum coupling via Wigner 3-j and 6-j symbols
//   a, b     The two biasing exponents alpha and beta, which control the 
//              power-law debiasing: fb1 = f / x^(-2-alpha), fb2 = f / x^(-2-beta)
//   J1,J2,Jk The angular momentum quantum numbers in the recoupling scheme:
//              J1 couples (l, l2), J2 couples (l1, l), Jk couples (l1, l2).
//              These index the Gamma-ratio kernels g_m(J) that encode the
//              spherical Bessel function content
//
// Convolution integrals using the FFT-based algorithm. Each term is specified by
// (alpha, beta, J1, J2, Jk). Result for term i is stored in Fy[i][0..N_original-1].
//
// This function is called once per cosmology evaluation, always with the 
// same k grid and config but different fx (power spectrum). 
// The implementation exploits this by caching everything that doesn't depend on fx.
//
// ALGORITHM PER TERM
//   1. Multiply precomputed windowed FFT(fb) by g_m(J) -> a, b
//   2. FFT(a) -> a1,  FFT(b) -> b1           (2 FFTs)
//   3. Pointwise multiply: a1 *= b1
//   4. IFFT(a1) -> cv                         (1 FFT)
//   5. cv * conj(g_m(Jk)) / Ntotal -> out_vary
//   6. IFFT(out_vary) -> out_ifft             (1 FFT)
//   7. Extract and normalize: Fy = out_ifft * pi^(3/2)/8 / x
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------

void J_abJ1J2Jk(
    const double *restrict x,      // input k grid, length N (log-spaced wavenumbers)
    const double *restrict fx,     // input power spectrum P(k), length N (changes each call)
    long N,                        // number of input k points (before padding)
    const int *restrict alpha,     // biasing exponent 1 per term: nu1 = -2 - alpha[i]
    const int *restrict beta,      // biasing exponent 2 per term: nu2 = -2 - beta[i]
    const int *restrict J1,        // angular momentum coupling 1 per term (indexes g_m cache)
    const int *restrict J2,        // angular momentum coupling 2 per term (indexes g_m cache)
    const int *restrict Jk,        // angular momentum coupling 3 per term (indexes g_m cache)
    int Nterms,                    // number of terms to compute
    const fastpt_config *restrict config, // padding/windowing config (N_pad, c_window_width, etc.)
    double **restrict Fy           // output: Fy[i][j] = result for term i at k-point j
  ) {
 
  typedef fftw_complex fftwc;
  // ---------------------------------------------------------------------------
  // STATIC CACHE
  // These variables persist across calls. A change of size, k grid (first
  // k or spacing), window width, padding split or term count rebuilds them.
  // ---------------------------------------------------------------------------
  #define GM_J_MAX 16
 
  // Cached padded size and derived constants
  static long s_N = 0;
  static long s_Ntotal;       // next_fft_size(2*N + 1) (convolution output size)
  static int s_Nterms_alloc = 0;
  static long s_c2r_size;     // 2N
  static long s_complex_slot;
  static long s_vary_stride;
  static long s_ifft_stride;
  static int s_r2c_real_alignment;
  static int s_r2c_complex_alignment;
  static long s_Ncut;         // number of c_window tapering points
  static long s_eta_len;      // halfN + 1 (positive-frequency count)
  static long s_tau_len;      // N + 1
  // Frequency grids (depend only on N and dlnx)
  static double *s_eta_m = NULL; // eta_m[i] = 2*pi*i / (dlnx*N), i=0..halfN
  static double *s_tau_l = NULL; // tau_l[i] = 2*pi*i / (dlnx*N), i=0..N
 
  // Precomputed c_window weights: tapering function applied to the
  // high-frequency end of the FFT output to suppress ringing.
  // Precomputed to avoid recomputing sin() on every call.
  static double *s_c_win = NULL;
 
  // Cached padded k grid: x_full depends on the k grid and the padding
  // split, so it is computed once and reused; only f_unbias changes per call.
  static double *s_x_full = NULL;
 
  // g_m_vals cache: indexed directly by J value (0..GM_J_MAX-1).
  // g_m_vals(J+0.5, -0.5, eta_m) involves expensive lngamma evaluations
  // over arrays of size halfN+1 or N+1. Since J values are small integers
  // that repeat across terms, we compute each unique J once and cache
  // until the cache rebuilds for a grid or configuration change.
  static double complex *s_gm_eta[GM_J_MAX]; // g_m for eta frequencies
  static double complex *s_gm_tau[GM_J_MAX]; // g_m for tau frequencies
  static int s_gm_valid[GM_J_MAX];           // 1 if cached, 0 if not
 
  // Contiguous memory blocks (allocated for current Nterms at a rebuild):
  //   s_dbl_block:  out_ifft arrays, 2*N doubles per term (c2r FFT output)
  //   s_fft_block2: out_vary arrays, (N+1) complex per term (c2r FFT input)
  //   s_fft_block3: a/b/a1/b1/cv, 5*Ntotal complex per term
  static double *s_dbl_block = NULL;
  static fftwc *s_fft_block2 = NULL, *s_fft_block3 = NULL;
 
  // Template FFTW plans: 5 templates instead of hundreds of per-term plans.
  // fftw_execute_dft / fftw_execute_dft_c2r applies them to different arrays.
  //   s_plan_pa:   FFT forward,  size Ntotal (a -> a1)
  //   s_plan_pb:   FFT forward,  size Ntotal (b -> b1)
  //   s_plan_pc:   FFT backward, size Ntotal (a1 -> cv)
  //   s_plan_back: c2r backward, size 2*N    (out_vary -> out_ifft)
  //   s_plan_r2c:  r2c forward,  size N      (fb_tmp -> fft_tmp, alpha/beta)
  static fftw_plan s_plan_pa = NULL, s_plan_pb = NULL, s_plan_pc = NULL;
  static fftw_plan s_plan_back = NULL, s_plan_r2c = NULL;
 
  // ---------------------------------------------------------------------------
  // PARAMETER SETUP
  // ---------------------------------------------------------------------------
  if (!x || !fx || !config || !Fy || !alpha || !beta || !J1 || !J2 || !Jk) {
    log_fatal("J_abJ1J2Jk: null input pointer");
    exit(1);
  }
  const long N_original = N;
  const long N_pad = config->N_pad;
  const long N_extrap_low = config->N_extrap_low;
  const long N_extrap_high = config->N_extrap_high;
  check_grid(x, fx, N_original, Nterms, config);

  // Pad N: zero-padding + extrapolation regions on both sides
  N += (2*N_pad + N_extrap_low + N_extrap_high);
 
  if (N % 2) {
    log_fatal("J_abJ1J2Jk_ar: Please use even number of x !");
    exit(1);
  }
  const long halfN = N / 2;
  const double x0 = x[0];
  const double dlnx = log(x[1] / x0); // log-spacing of input k array
 
  // A fixed padded length can hide a new k grid, window width, or
  // padding split. Rebuild the cached grids, weights and plans for these
  // changes as well as for a changed length or term count.
  {
    static double s_x0 = 0, s_dlnx = 0, s_width = -1;
    static long s_pad = -1, s_low = -1, s_high = -1;
    if (s_N == N && (fabs(s_x0 - x0) > 1e-14 * fabs(x0) || 
        fabs(s_dlnx - dlnx) > 1e-14 * fabs(dlnx) ||
        s_width != config->c_window_width || s_pad != N_pad ||
        s_low != N_extrap_low || s_high != N_extrap_high)) {
      s_N = 0; // force rebuild
    }
    if (s_N != N || s_Nterms_alloc != Nterms) {
      s_x0 = x0;
      s_dlnx = dlnx;
      s_width = config->c_window_width;
      s_pad = N_pad;
      s_low = N_extrap_low;
      s_high = N_extrap_high;
    }
  }

  // ---------------------------------------------------------------------------
  // CACHE SETUP (first call, or when a grid/configuration key changes)
  //
  // Allocates memory, creates plans, precomputes grids/weights/x_full.
  // Reused while the grid and configuration keys stay fixed; fx
  // changes between cosmology evaluations.
  // ---------------------------------------------------------------------------
  if ((s_N != N) || (s_Nterms_alloc != Nterms))
  {
    if (NULL != s_eta_m) { 
      free(s_eta_m); 
      free(s_tau_l); 
      free(s_c_win); 
      free(s_x_full); 
    }
    for (int j = 0; j < GM_J_MAX; j++) {
      if (s_gm_valid[j]) { 
        free(s_gm_eta[j]); 
        free(s_gm_tau[j]); 
      }
      s_gm_valid[j] = 0;
    }
    if (NULL != s_dbl_block) {
      fftw_free(s_dbl_block);
      fftw_free(s_fft_block2); 
      fftw_free(s_fft_block3);
    }
    if (NULL != s_plan_pa) {
      fftw_destroy_plan(s_plan_pa); 
      fftw_destroy_plan(s_plan_pb);
      fftw_destroy_plan(s_plan_pc); 
      fftw_destroy_plan(s_plan_back);
    }
    if (NULL != s_plan_r2c) {
      fftw_destroy_plan(s_plan_r2c);
    }
 
    // -------------------------------------------------------------------------
    // s_Ntotal = next_fft_size(2*N + 1): the complex-to-complex FFT size
    // of the convolution step, 2*N + 1 rounded up to a product of small
    // primes. The convolution inputs a and b each have
    // N+1 complex elements (indices 0..N, representing the positive and
    // negative frequency modes plus the zero-padding). The linear (non-
    // circular) convolution of two arrays of length N+1 produces an output
    // of length (N+1) + (N+1) - 1 = 2*N + 1. This is the standard
    // zero-padded FFT convolution size that avoids wrap-around aliasing.
    // -------------------------------------------------------------------------
    s_N = N;
    
    s_Nterms_alloc = Nterms; // make sure the number of terms (in IA) is the same

    // next_fft_size rounds 2*N + 1 to a length with prime factors only
    // 2, 3, 5 and 7. The two inputs are zero beyond index N; the longer
    // circular convolution therefore preserves cv[0..2*N], the full
    // linear convolution. The guard below checks the FFTW int limit and
    // the size of the per-term workspace blocks.
    s_Ntotal = next_fft_size(2*N + 1);
    if (s_Ntotal > INT_MAX ||
        (size_t)Nterms > SIZE_MAX / sizeof(fftwc) / 5 / (size_t)s_Ntotal) {
      log_fatal("J_abJ1J2Jk: FFT or workspace size exceeds supported range");
      exit(1);
    }
    
    // Keep c2r at 2*N: a longer transform would change the ln k spacing
    // of its output samples. At 2*N the even indices coincide with the
    // padded k grid read in Step 7, at 2*(i + N_pad + N_extrap_low).
    s_c2r_size = 2*N; 
    // -------------------------------------------------------------------------
 
    // -------------------------------------------------------------------------
    // Frequency grids for the log-Fourier transform.
    //
    // FAST-PT works in log-space: the input k array is log-spaced with spacing
    // dlnx = ln(k[1]/k[0]). The FFT of a function on this log-grid produces
    // Fourier modes at discrete frequencies eta_m and tau_l.
    //
    // eta_m[m] = 2*pi*m / (dlnx * N) for m = 0, 1, ..., halfN
    //   The positive Fourier frequencies of the biased input arrays (fb1, fb2)
    //   They are used as the imaginary argument to g_m_vals when computing the
    //   Gamma-ratio kernels for J1/J2. Only m >= 0 modes are stored since the
    //   input is real-valued (negative freq. follow from conjugate symmetry).
    //
    // tau_l[l] = 2*pi*l / (dlnx * N) for l = 0, 1, ..., N
    //   The Fourier freq. of the convolution output. They are used as the imaginary
    //   argument to g_m_vals when computing the Gamma-ratio kernel for Jk (the 
    //   third angular momentum in the recoupling scheme). The output has N+1
    //   kept modes: the linear convolution of two length-(N+1) sequences has
    //   2*N + 1 entries, of which the h = 0..N half is used downstream.
    // -------------------------------------------------------------------------
    s_eta_len = halfN + 1;
    s_tau_len = N + 1;
    s_eta_m = checked_malloc(sizeof(double) * s_eta_len);
    s_tau_l = checked_malloc(sizeof(double) * s_tau_len);
    for (long i = 0; i < s_eta_len; i++) {
      s_eta_m[i] = 2*M_PI / dlnx / N * i;
    }
    for (long i = 0; i < s_tau_len; i++) {
      s_tau_l[i] = 2.*M_PI / dlnx / N * i;
    }
    
    // -------------------------------------------------------------------------
    // c_window weights: smooth tapering applied to the high-frequency end
    // of the FFT output before convolution.
    //
    // Without tapering, the sharp truncation at the Nyquist frequency causes ringing 
    // artifacts in the convolution result. The c_window smoothly rolls off the
    // FFT coefficients near the Nyquist freq. to suppress this.
    //
    // The window function is: W(i) = i/Ncut - sin(2*pi*i/Ncut) / (2*pi)
    // which satisfies W(0) = 0 (fully suppressed at Nyquist) and W(Ncut) = 1
    // (no tapering below the cutoff). The sin term makes the transition smooth
    // (continuous first derivative at both ends).
    //
    // Ncut = halfN * c_window_width determines how many high-frequency
    // modes are tapered. A typical value c_window_width = 0.65 tapers
    // the 65% of frequencies nearest Nyquist and leaves the bottom 35%
    // untouched.
    //
    // The weights are applied in reverse order to the FFT output:
    //   out[halfN - i] *= c_win[i]
    // so c_win[0] multiplies the Nyquist frequency (strongest suppression)
    // and c_win[Ncut] multiplies the cutoff frequency (no suppression).
    // -------------------------------------------------------------------------
    s_Ncut = (long)(halfN * config->c_window_width);
    s_c_win = NULL;
    if (s_Ncut > 0) {
      s_c_win = checked_malloc(sizeof(double) * (s_Ncut + 1));
      for (long i = 0; i <= s_Ncut; i++) {
        s_c_win[i] = (double)i / s_Ncut - 1./(2.*M_PI) * sin(2.*i*M_PI / s_Ncut);
      }
    }
 
    // -------------------------------------------------------------------------
    // Cached x_full (padded k grid)
    // Its values depend on x[0], dlnx and the padding/extrapolation split;
    // the cache-key checks above rebuild it when those inputs change. The
    // per-call work updates f_unbias when the power spectrum fx changes.
    // -------------------------------------------------------------------------
    s_x_full = checked_malloc(sizeof(double) * N);

    for (long i = 0; i < N_pad; i++) {
      s_x_full[i]     = exp(log(x0) + (i - N_pad - N_extrap_low) * dlnx);
      s_x_full[N-1-i] = exp(log(x0) + (N-1-i - N_pad - N_extrap_low) * dlnx);
    }

    if (N_extrap_low) {
      for (long i = N_pad; i < N_pad + N_extrap_low; i++)
        s_x_full[i] = exp(log(x0) + (i - N_pad - N_extrap_low) * dlnx);
    }

    for (long i = N_pad + N_extrap_low; i < N_pad + N_extrap_low + N_original; i++) {
      s_x_full[i] = x[i - N_pad - N_extrap_low];
    }

    if (N_extrap_high) {
      // x[N_original - 1] is already in the grid. One logarithmic
      // step puts the first extra sample just beyond that endpoint.
      const long first = N_pad + N_extrap_low + N_original;
      for (long k = 0; k < N_extrap_high; k++) {
        s_x_full[first + k] = exp(log(x[N_original - 1]) + (k + 1) * dlnx);
      }
    }
 
    // -------------------------------------------------------------------------
    // Template r2c plan for alpha/beta forward FFTs (Created with tmp arrays)
    // fftw_execute_dft_r2c applies it to the actual fb_tmp/fft_tmp arrays later
    // -------------------------------------------------------------------------
    {
      double *tmp_in = checked_fftw_malloc(sizeof(double) * N);
      fftwc *tmp_out = checked_fftw_malloc(sizeof(fftwc) * (halfN + 1));
      s_plan_r2c = fftw_plan_dft_r2c_1d(N, tmp_in, tmp_out, FFTW_ESTIMATE);
      if (NULL == s_plan_r2c) {
        log_fatal("J_abJ1J2Jk: r2c plan failed");
        exit(1);
      }
      s_r2c_real_alignment = fftw_alignment_of(tmp_in);
      s_r2c_complex_alignment = fftw_alignment_of((double *)tmp_out);
      fftw_free(tmp_in);
      fftw_free(tmp_out);
    }

    // -------------------------------------------------------------------------
    // Contiguous memory blocks for Nterms ---
    // Each per-term FFTW stride is rounded to a 64-byte boundary.
    // Only the first 2*N, N+1, or Ntotal values of a slot are used.
    // -------------------------------------------------------------------------
    s_complex_slot = complex_stride(s_Ntotal);
    s_vary_stride = complex_stride(s_c2r_size / 2 + 1);
    s_ifft_stride = real_stride(s_c2r_size);
    if ((size_t)Nterms > SIZE_MAX / sizeof(fftwc) / 5 /
                         (size_t)s_complex_slot ||
        (size_t)Nterms > SIZE_MAX / sizeof(fftwc) /
                         (size_t)s_vary_stride ||
        (size_t)Nterms > SIZE_MAX / sizeof(double) /
                         (size_t)s_ifft_stride) {
      log_fatal("J_abJ1J2Jk: workspace size exceeds range");
      exit(1);
    }
    s_dbl_block = checked_fftw_malloc(sizeof(double) * Nterms *
                                      s_ifft_stride);
    s_fft_block2 = checked_fftw_malloc(sizeof(fftwc) * Nterms *
                                       s_vary_stride);
    s_fft_block3 = checked_fftw_malloc(sizeof(fftwc) * Nterms * 5 *
                                       s_complex_slot);
 
    // -------------------------------------------------------------------------
    // 4 template plans using first term's arrays as prototypes
    // fftw_execute_dft applies the same algorithm to any term's arrays.
    // -------------------------------------------------------------------------
    fftwc *base0 = s_fft_block3;
    
    s_plan_pa = fftw_plan_dft_1d(s_Ntotal, base0,
                    base0 + 2*s_complex_slot, FFTW_FORWARD, FFTW_ESTIMATE);
    
    s_plan_pb = fftw_plan_dft_1d(s_Ntotal, base0 + s_complex_slot,
                    base0 + 3*s_complex_slot, FFTW_FORWARD, FFTW_ESTIMATE);
    
    s_plan_pc = fftw_plan_dft_1d(s_Ntotal, base0 + 2*s_complex_slot,
                    base0 + 4*s_complex_slot, FFTW_BACKWARD, FFTW_ESTIMATE);
    
    s_plan_back = fftw_plan_dft_c2r_1d(s_c2r_size, s_fft_block2, s_dbl_block, FFTW_ESTIMATE);
    if (NULL == s_plan_pa || NULL == s_plan_pb || NULL == s_plan_pc ||
        NULL == s_plan_back) {
      log_fatal("J_abJ1J2Jk: convolution plan failed");
      exit(1);
    }
 
    // -------------------------------------------------------------------------
    // Pre-zero-pad a and b tails for all terms
    // The convolution requires zero-padding from index N+1 to Ntotal-1.
    // Done once here: the main loop writes only indices 0..N, and the
    // out-of-place forward plans leave a and b unchanged (FFTW keeps the
    // input of an out-of-place complex DFT), so the tails stay zero.
    // -------------------------------------------------------------------------
    for (int i = 0; i < Nterms; i++) {
      fftwc *base = s_fft_block3 + i * 5 * s_complex_slot;
      memset(base + (N+1), 0, sizeof(fftwc) * (s_Ntotal - (N+1)));          // a tail
      memset(base + s_complex_slot + (N+1), 0,
             sizeof(fftwc) * (s_Ntotal - (N+1)));
    }
  }
 
  // ---------------------------------------------------------------------------
  // CACHE g_m_vals FOR UNIQUE J VALUES
  //
  // g_m_vals computes Gamma-ratio arrays involving lngamma evaluations
  // over halfN+1 or N+1 points. J values are small integers (0-8 typically)
  // that repeat across terms. Each unique J is computed once and cached
  // until a grid or configuration change rebuilds the cache.
  // ---------------------------------------------------------------------------
  for (int i = 0; i < Nterms; i++) {
    int js[] = { J1[i], J2[i], Jk[i] };
    for (int k = 0; k < 3; k++) {
      int j = js[k];
      if (j < 0 || j >= GM_J_MAX) {
        log_fatal("J_abJ1J2Jk: J=%d outside [0,%d)", j, GM_J_MAX);
        exit(1);
      }
      if (!s_gm_valid[j]) {
        s_gm_eta[j] = checked_malloc(sizeof(double complex) * s_eta_len);
        s_gm_tau[j] = checked_malloc(sizeof(double complex) * s_tau_len);
        g_m_vals(j + 0.5, -0.5, s_eta_m, s_gm_eta[j], s_eta_len);
        g_m_vals(j + 0.5, -0.5, s_tau_l, s_gm_tau[j], s_tau_len);
        s_gm_valid[j] = 1;
      }
    }
  }
 
  // ---------------------------------------------------------------------------
  // BUILD f_unbias (PER-CALL: changes each evaluation because fx changes)
  //
  // x_full is cached (deterministic from k grid), so only f_unbias needs
  // rebuilding. The padded array has:
  //   - Zero-padding at both ends (N_pad on each side)
  //   - Log-extrapolation regions beyond the original data
  //   - Original fx data in the middle
  // ---------------------------------------------------------------------------
  double* f_unbias = checked_malloc(sizeof(double)*N);
 
  for (long i = 0; i < N_pad; i++) { // Zero-padding at both ends
    f_unbias[i]     = 0.;
    f_unbias[N-1-i] = 0.;
  }
 
  if (N_extrap_low) { // Low-side log-extrapolation
    if (fx[0] == 0.0 || !isfinite(fx[1] / fx[0]) ||
        !(fx[1] / fx[0] > 0.0)) {
      log_fatal("J_abJ1J2Jk: invalid low-side log extrapolation");
      exit(1);
    }
    int sign = (fx[0] > 0) ? 1 : -1;
    
    const double dlnf_low = log(fx[1] / fx[0]);
    
    for (long i = N_pad; i < N_pad + N_extrap_low; i++) {
      f_unbias[i] = sign * exp(log(fx[0]*sign)
                    + (i - N_pad - N_extrap_low) * dlnf_low);
    }
  }
 
  // Copy original data into the middle
  for (long i = N_pad + N_extrap_low; i < N_pad + N_extrap_low + N_original; i++) {
    f_unbias[i] = fx[i - N_pad - N_extrap_low];
  }
  
  if (N_extrap_high) { // High-side log-extrapolation
    if (fx[N_original-1] == 0.0 || fx[N_original-2] == 0.0 ||
        !isfinite(fx[N_original-1] / fx[N_original-2]) ||
        !(fx[N_original-1] / fx[N_original-2] > 0.0)) {
      log_fatal("J_abJ1J2Jk: invalid high-side log extrapolation");
      exit(1);
    }
    int sign = (fx[N_original-1] > 0) ? 1 : -1;
    
    const double dlnf_high = log(fx[N_original-1] / fx[N_original-2]);
    
    // Use the same step as the high-k coordinates in s_x_full.
    const long first = N_pad + N_extrap_low + N_original;
    for (long k = 0; k < N_extrap_high; k++) {
      f_unbias[first + k] = sign * exp(log(fx[N_original - 1] * sign)
                                      + (k + 1) * dlnf_high);
    }
  }
 
  // ---------------------------------------------------------------------------
  // PRECOMPUTE WINDOWED FFTs FOR UNIQUE ALPHA/BETA VALUES
  //
  // A per-term computation would bias and forward-FFT two arrays for
  // every term:
  //   fb1[i] = f_unbias / x^nu1   where nu1 = -2 - alpha[i]
  //   fb2[i] = f_unbias / x^nu2   where nu2 = -2 - beta[i]
  // with c_window applied to each - 2*Nterms forward FFTs in all.
  //
  // Only the exponent enters this forward FFT; equal alpha and beta
  // values can share its result. J1, J2, and Jk enter later kernels.
  // Each term looks up the FFT for its two exponents by index.
  // ---------------------------------------------------------------------------
  // Alpha and beta with the same exponent have identical biased inputs.
  // One list serves both legs without changing their FFT operations.
  if ((size_t)Nterms > SIZE_MAX / 2 / sizeof(int)) {
    log_fatal("J_abJ1J2Jk: exponent list exceeds supported range");
    exit(1);
  }
  int *unique_exp = checked_malloc(sizeof(int) * 2 * (size_t)Nterms);
  size_t *idx_alpha = checked_malloc(sizeof(size_t) * (size_t)Nterms);
  size_t *idx_beta = checked_malloc(sizeof(size_t) * (size_t)Nterms);
  size_t n_unique_exp = 0;
  for (int i = 0; i < Nterms; i++) {
    const int exponents[2] = {alpha[i], beta[i]};
    size_t *indices[2] = {idx_alpha, idx_beta};
    for (int side = 0; side < 2; side++) {
      size_t u = 0;
      for (; u < n_unique_exp; u++) {
        if (unique_exp[u] == exponents[side]) {
          break;
        }
      }
      if (u == n_unique_exp) {
        unique_exp[n_unique_exp++] = exponents[side];
      }
      indices[side][i] = u;
    }
  }

  const long fft_small = halfN + 1;
  if (n_unique_exp > SIZE_MAX / sizeof(fftwc) / (size_t)fft_small) {
    log_fatal("J_abJ1J2Jk: FFT list exceeds supported range");
    exit(1);
  }
  fftwc *fft_exp = checked_fftw_malloc(sizeof(fftwc) * n_unique_exp *
                                       (size_t)fft_small);

  // Both temporary arrays use the alignment class of the cached r2c plan.
  double *fb_tmp = checked_fftw_malloc(sizeof(double) * N);
  fftwc *fft_tmp = checked_fftw_malloc(sizeof(fftwc) * fft_small);
  if (s_r2c_real_alignment != fftw_alignment_of(fb_tmp) ||
      s_r2c_complex_alignment != fftw_alignment_of((double *)fft_tmp)) {
    log_fatal("J_abJ1J2Jk: r2c plan alignment mismatch");
    exit(1);
  }

  for (size_t u = 0; u < n_unique_exp; u++) {
    const double nu = -2. - unique_exp[u];
    for (long i = 0; i < N; i++) {
      fb_tmp[i] = f_unbias[i] / pow(s_x_full[i], nu);
    }
    fftw_execute_dft_r2c(s_plan_r2c, fb_tmp, fft_tmp);
    for (long i = 0; s_Ncut > 0 && i <= s_Ncut; i++) {
      fft_tmp[halfN-i] *= s_c_win[i];
    }
    memcpy(fft_exp + u * (size_t)fft_small, fft_tmp,
           sizeof(fftwc) * (size_t)fft_small);
  }

  // --------------------------------------------------------------------------
  // DERIVE POINTER ARRAYS from cached contiguous blocks.
  //
  // The static blocks (s_dbl_block, s_fft_block2, s_fft_block3) are large
  // contiguous allocations that hold all per-term working arrays. Instead
  // of malloc'ing each array individually, we carve them out of the 
  // pre-allocated blocks using pointer arithmetic.
  //
  // The pointer arrays are allocated per call because Nterms can vary.
  // The large FFTW buffers remain cached across calls.
  //
  // s_dbl_block layout (doubles, stride = s_ifft_stride):
  //   out_ifft[i] = s_dbl_block + i * s_ifft_stride
  //   (real-valued output of the final c2r IFFT, length 2*N)
  //
  // s_fft_block2 layout (complex, stride = s_vary_stride):
  //   out_vary[i] = s_fft_block2 + i * s_vary_stride
  //   (complex input to the final c2r IFFT, length N+1)
  //
  // s_fft_block3 has five s_complex_slot slots per term:
  //   a and b hold the inputs; a1 and b1 hold their FFTs;
  //   cv holds the inverse transform of their product.
  // --------------------------------------------------------------------------
  double **out_ifft = checked_malloc(sizeof(double *) * (size_t)Nterms);
  fftwc **out_vary = checked_malloc(sizeof(fftwc *) * (size_t)Nterms);
  fftwc **a = checked_malloc(sizeof(fftwc *) * (size_t)Nterms);
  fftwc **b = checked_malloc(sizeof(fftwc *) * (size_t)Nterms);
  fftwc **a1 = checked_malloc(sizeof(fftwc *) * (size_t)Nterms);
  fftwc **b1 = checked_malloc(sizeof(fftwc *) * (size_t)Nterms);
  fftwc **cv = checked_malloc(sizeof(fftwc *) * (size_t)Nterms);
  for (int i = 0; i < Nterms; i++) {
    out_ifft[i] = s_dbl_block + i * s_ifft_stride;
    out_vary[i] = s_fft_block2 + i * s_vary_stride;
    fftwc *base = s_fft_block3 + i * 5 * s_complex_slot;
    a[i]  = base;
    b[i]  = base + s_complex_slot;
    a1[i] = base + 2*s_complex_slot;
    b1[i] = base + 3*s_complex_slot;
    cv[i] = base + 4*s_complex_slot;
    check_alignment(s_fft_block3, a[i]);
    check_alignment(s_fft_block3 + s_complex_slot, b[i]);
    check_alignment(s_fft_block3 + 2*s_complex_slot, a1[i]);
    check_alignment(s_fft_block3 + 3*s_complex_slot, b1[i]);
    check_alignment(s_fft_block3 + 4*s_complex_slot, cv[i]);
    check_alignment(s_fft_block2, out_vary[i]);
    check_alignment(s_dbl_block, out_ifft[i]);
  }
 
  const double pi_factor = pow(M_PI, 1.5) / 8.;

  // An identical ordered row uses the same input FFTs and Gamma kernels.
  // Keep its first row as the FFT owner for this call's term arrays.
  int *first_term = checked_malloc(sizeof(int) * (size_t)Nterms);
  for (int i = 0; i < Nterms; i++) {
    first_term[i] = i;
    for (int j = 0; j < i; j++) {
      if (alpha[i] == alpha[j] && beta[i] == beta[j] &&
          J1[i] == J1[j] && J2[i] == J2[j] && Jk[i] == Jk[j]) {
        first_term[i] = first_term[j];
        break;
      }
    }
  }

  #pragma omp parallel for
  for (int i_term = 0; i_term < Nterms; i_term++) {  // MAIN COMPUTATION LOOP
    if (first_term[i_term] != i_term) {
      continue;
    }
    // --- Step 1: Build convolution inputs a and b ---
    //
    // Each term's convolution inputs are constructed by combining two pieces:
    //   a[m] = FFT(fb1)[m] / N * g_m(J1)[m]
    //   b[m] = FFT(fb2)[m] / N * g_m(J2)[m]
    //
    // where:
    //   FFT(fb1) = precomputed windowed FFT of the alpha-biased input
    //              (looked up from fft_exp by this term's alpha index)
    //   FFT(fb2) = precomputed windowed FFT of the beta-biased input
    //              (looked up from fft_exp by this term's beta index)
    //   g_m(J1)  = cached Gamma-ratio kernel for angular momentum J1
    //   g_m(J2)  = cached Gamma-ratio kernel for angular momentum J2
    //   1/N      = normalization from the forward FFT
    //
    // The precomputed FFT results (out_a, out_b) contain only the
    // non-negative frequencies (indices 0..halfN), as output by r2c.
    // We write these into indices halfN..N of the a/b arrays, then
    // fill indices 0..halfN-1 using conjugate symmetry:
    //   a[i] = conj(a[N-i])
    // This reconstructs the full complex spectrum needed by the
    // complex-to-complex FFT in the convolution step.
    //
    // Indices N+1..Ntotal-1 are zero-padding for the linear (non-circular)
    // convolution. These were pre-zeroed at allocation time and are not
    // touched here.

    // Look up precomputed windowed FFT for this term's alpha and beta
    const fftwc *out_a = fft_exp + idx_alpha[i_term] * fft_small;
    const fftwc *out_b = fft_exp + idx_beta[i_term] * fft_small;
    
    // Look up cached Gamma-ratio kernels for J1 and J2
    const double complex *gl1 = s_gm_eta[J1[i_term]];
    const double complex *gl2 = s_gm_eta[J2[i_term]];
 
    // Positive frequencies (indices halfN..N)
    for (long i = 0; i <= halfN; i++) {
      a[i_term][i+halfN] = out_a[i] * (1.0 / (double)N) * gl1[i];
      b[i_term][i+halfN] = out_b[i] * (1.0 / (double)N) * gl2[i];
    }

    // Negative frequencies (indices 0..halfN-1): conjugate symmetry
    // For real-valued inputs, FFT[-m] = conj(FFT[m]), so a[i] = conj(a[N-i])
    for (long i = 0; i < halfN; i++) {
      a[i_term][i] = conj(a[i_term][N-i]);
      b[i_term][i] = conj(b[i_term][N-i]);
    }

    // Indices N+1..Ntotal-1 were pre-zero-padded at allocation time.
 
    // ------------------------------------------------------------------------
    // Steps 2-4: Convolution via FFT
    //
    // This computes the convolution of the two biased, windowed inputs:
    //   conv[h] = sum_m  a[m] * b[h-m]
    // which in Fourier space becomes a pointwise product:
    //   FFT(conv) = FFT(a) * FFT(b)
    //
    // a contains the windowed FFT of fb1 (biased by alpha) multiplied
    // by g_m(J1): the first leg of the FAST-PT two-point integral.
    // b contains the windowed FFT of fb2 (biased by beta) multiplied
    // by g_m(J2): the second leg.
    //
    // The convolution result cv is normalized here by 1/Ntotal 
    // FFTW's backward transform is unnormalized. 
    // This makes cv the true convolution values, keeping Step 5 cleaner.
    // ------------------------------------------------------------------------
    fftw_execute_dft(s_plan_pa, a[i_term], a1[i_term]);  // FFT(a) -> a1
    fftw_execute_dft(s_plan_pb, b[i_term], b1[i_term]);  // FFT(b) -> b1
    for (long i = 0; i < s_Ntotal; i++) {
      a1[i_term][i] *= b1[i_term][i];                    // a1 *= b1
    }
    fftw_execute_dft(s_plan_pc, a1[i_term], cv[i_term]); // IFFT(a1) -> cv
    for (long i = 0; i < s_Ntotal; i++) {
      cv[i_term][i] *= (1.0 / (double) s_Ntotal);        // normalize IFFT
    }

    // ------------------------------------------------------------------------
    // Step 5: Multiply by conj(g_m(Jk)) and zero-pad for c2r FFT
    //
    // After the convolution (Steps 2-4), cv holds the normalized result
    // C_h for h = 0, 1, ..., 2*N (normalization by 1/Ntotal was already
    // applied at the end of Step 4). We need only the h = 0..N portion,
    // stored at cv[N..2N] due to FFT index ordering.
    //
    // The FAST-PT algorithm (McEwen et al 2016) requires multiplying
    // C_h by the conjugate of the third Gamma-ratio kernel g_m(Jk),
    // which accounts for the Jk angular coupling in the three-point
    // recoupling scheme (J1, J2, Jk).
    //
    // cv[N] is forced real because it's the Hermitian midpoint of the
    // complex-valued convolution: any imaginary part is numerical noise.
    //
    // The result out_vary is the input for the final c2r IFFT (Step 6).
    // Its length is s_c2r_size/2 + 1 = N + 1: s_c2r_size is exactly 2*N
    // (the cache setup explains why: a longer c2r transform would change
    // the ln k spacing of its output). The data fill indices 0..N, so the
    // zero-fill loop below runs zero iterations; it would fill slots only
    // if s_c2r_size were larger than 2*N.
    // ------------------------------------------------------------------------
    cv[i_term][N] = creal(cv[i_term][N]); // Hermitian midpoint must be real
    const double complex *fz = s_gm_tau[Jk[i_term]];
    for (long i = 0; i <= N; i++) {
      out_vary[i_term][i] = cv[i_term][i+N] * conj(fz[i]); // C_h * conj(g_m(Jk))
    }
    // Zero-fill the slots past N (none while s_c2r_size == 2*N)
    for (long i = N+1; i <= s_c2r_size/2; i++) {
      out_vary[i_term][i] = 0.0;
    } 

    // ------------------------------------------------------------------------
    // Step 6: Final backward c2r FFT
    //
    // Transform out_vary (complex, length N+1) back to real space
    // (length 2*N). This is the last FFT in the FAST-PT pipeline;
    // the result is the real-space contribution of this term to the
    // output power spectrum, still in the padded/extrapolated grid.
    // ------------------------------------------------------------------------
    fftw_execute_dft_c2r(s_plan_back, out_vary[i_term], out_ifft[i_term]);
 
    // ------------------------------------------------------------------------
    // Step 7: Extract result and normalize
    //
    // The c2r output out_ifft has length 2*N, but only every other element
    // corresponds to a point on the original k grid (the interleaving
    // comes from the zero-padded convolution doubling the array size).
    //
    // We extract elements at indices 2*(i + N_pad + N_extrap_low), which
    // skips the zero-padding and extrapolation regions at both ends,
    // recovering only the N_original points that correspond to the
    // original input k values.
    //
    // The normalization factor pi^(3/2) / 8 comes from the angular integration
    // in the FAST-PT formalism. Division by x[i] = k[i] converts from
    // the log-spaced convolution variable back to the physical power spectrum.
    // ------------------------------------------------------------------------
    for (long i = 0; i < N_original; i++) {
      Fy[i_term][i] = out_ifft[i_term][2*(i+N_pad+N_extrap_low)]*pi_factor/x[i];
    }
  }

  // Repeat the original extraction for each duplicate output row.
  // Reading the owner's FFT buffer avoids assumptions about Fy row aliasing.
  for (int i_term = 0; i_term < Nterms; i_term++) {
    if (first_term[i_term] != i_term) {
      const int owner = first_term[i_term];
      for (long i = 0; i < N_original; i++) {
        Fy[i_term][i] = out_ifft[owner][2*(i+N_pad+N_extrap_low)] *
                        pi_factor / x[i];
      }
    }
  }
 
  // CLEANUP: the per-call buffers (exponent FFTs, FFT scratch and
  // f_unbias). The static cache persists for the next call.
  fftw_free(fft_exp);
  fftw_free(fft_tmp);
  fftw_free(fb_tmp);
  free(f_unbias);
  free(unique_exp);
  free(idx_alpha);
  free(idx_beta);
  free(out_ifft);
  free(out_vary);
  free(a);
  free(b);
  free(a1);
  free(b1);
  free(cv);
  free(first_term);
}

// -----------------------------------------------------------------------------
// -----------------------------------------------------------------------------
// -----------------------------------------------------------------------------
// HIGHER ORDER BIAS: J_abl
// -----------------------------------------------------------------------------
// -----------------------------------------------------------------------------
// -----------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// J_abl: Core FAST-PT computation engine for scalar bias integrals
// ---------------------------------------------------------------------------
// Name breakdown
//   J        The function computes J-type integrals
//   a, b     The two biasing exponents alpha and beta, which control the
//              power-law debiasing: nu1 = 1.5 + nu + alpha, nu2 = 1.5 + nu + beta
//   l        The angular momentum quantum number ell, which enters the
//              Gamma-ratio kernel as g_m(ell+0.5, nu1_or_nu2, eta_m)
//
// Computes convolution integrals using the FFT-based algorithm from
// McEwen et al (2016). Each term is specified by (alpha, beta, ell).
// Result for term i is stored in Fy[i][0..N_original-1].
//
// KEY DIFFERENCES FROM J_abJ1J2Jk (used by IA/TATT):
//   - J_abJ1J2Jk has 3 angular momenta (J1, J2, Jk) with g_m at fixed
//     nu=-0.5. The Jk kernel is applied to the convolution output.
//   - J_abl has 1 angular momentum (ell) but variable nu (via alpha/beta).
//     The convolution output is post-processed with f_z() instead of g_m(Jk).
//   - J_abJ1J2Jk normalizes by pi^(3/2)/8/x. J_abl normalizes by
//     (-1)^ell * 2^(2+2*nu+alpha+beta) / (pi^2) * x^(-p-2).
//
// ALGORITHM PER TERM (numbered as the step labels in the body)
//   1. Build pad1: windowed FFT(fb) times g_m(ell+0.5, nu1, eta_m),
//      negative frequencies reconstructed by conjugate symmetry
//   2. Build pad2 the same way with nu2 (pad2 = pad1 when
//      alpha == beta: a self-convolution)
//   3-4. Convolution via FFT: forward-FFT both pads, pointwise
//      multiply with the 1/Ntotal normalization, backward FFT (3 FFTs)
//   5. Extract the h = 0..N part and multiply by conj(f_z)
//   6. Final backward c2r FFT                                 (1 FFT)
//   7. Extract and normalize Fy
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
 
// ---------------------------------------------------------------------------
// g_m_vals cache
// ---------------------------------------------------------------------------
//
// File-scope because it is shared between get_cached_gm_abl() and J_abl().
//
// Unlike J_abJ1J2Jk, where g_m is indexed by a small integer J value
// (g_m(J+0.5, -0.5, eta_m)), here g_m takes variable parameters:
//   g_m(ell+0.5, 1.5 + nu + alpha_or_beta, eta_m)
//
// The cache is a simple linear-search table keyed by (ell_val, nu_param).
// For the 13 bias terms there are 7 unique (ell_val, nu_param) pairs:
//   alpha=0 side: (0.5,-0.5), (2.5,-0.5), (4.5,-0.5)
//   alpha=1 side: (1.5, 0.5), (3.5, 0.5)
//   beta=-1 side: (1.5,-1.5), (3.5,-1.5)
//
// The current term list is checked against this fixed-capacity cache
// before parallel work. If old keys leave insufficient room, the slots
// are reused for the current list. A grid change frees every slot.
// ---------------------------------------------------------------------------
#define GM_ABL_MAX 16
static int    s_abl_gm_count = 0;
static double s_abl_gm_ell[GM_ABL_MAX];
static double s_abl_gm_nu[GM_ABL_MAX];
static double complex *s_abl_gm_data[GM_ABL_MAX]; // each [halfN+1]
 
 
// ---------------------------------------------------------------------------
// Helper: find or compute cached g_m_vals
// ---------------------------------------------------------------------------
// Looks up (ell_val, nu_param) in the cache. On cache miss, computes
// g_m_vals and stores the result. Returns a pointer to the cached array.
// The cast (double *)eta_m is needed because g_m_vals in
// utils_complex_cfastpt.h declares q_imag as non-const.
// ---------------------------------------------------------------------------
static double complex* get_cached_gm_abl(
    const double ell_val,
    const double nu_param,
    const double *restrict eta_m,
    const long len)
{
  for (int i = 0; i < s_abl_gm_count; i++)
  {
    if (s_abl_gm_ell[i] == ell_val && s_abl_gm_nu[i] == nu_param)
    {
      return s_abl_gm_data[i];
    }
  }
  if (s_abl_gm_count >= GM_ABL_MAX)
  {
    log_fatal("get_cached_gm_abl: too many unique g_m_vals");
    exit(1);
  }
  const int idx = s_abl_gm_count++;
  s_abl_gm_ell[idx] = ell_val;
  s_abl_gm_nu[idx]  = nu_param;
  // A new list of terms can reuse an old slot. Keep its allocation
  // until the grid changes, and fill it for the new pair below.
  if (NULL == s_abl_gm_data[idx]) {
    s_abl_gm_data[idx] = checked_malloc(sizeof(double complex) * len);
  }
  g_m_vals(ell_val, nu_param, (double *)eta_m, s_abl_gm_data[idx], len);
  return s_abl_gm_data[idx];
}

void J_abl(
    const double *restrict x,      // input k grid, length N (log-spaced wavenumbers)
    const double *restrict fx,     // input power spectrum P(k), length N
    long N,                        // number of input k points (before padding)
    const int *restrict alpha,     // biasing exponent per term: nu1 = 1.5 + nu + alpha[i]
    const int *restrict beta,      // biasing exponent per term: nu2 = 1.5 + nu + beta[i]
    const int *restrict ell,       // angular momentum per term (half-integer ell+0.5 in g_m)
    const int *restrict isP13type, // unused, kept for API compatibility
    int Nterms,                    // number of terms to compute
    const fastpt_config *restrict config, // padding/windowing config
    double **restrict Fy           // output: Fy[i][j] = result for term i at k-point j
  )
{
  (void)isP13type;
 
  // -------------------------------------------------------------------------
  // STATIC CACHE
  // These variables persist across calls. Everything is rebuilt when the
  // padded length, the k grid (first k or spacing) or the window width
  // changes; with fixed settings only the first call builds them.
  // -------------------------------------------------------------------------
 
  // Cached padded size and derived constants
  static long    s_abl_N = 0;
  static long    s_abl_halfN = 0;
  static long    s_abl_Ntotal = 0;     // next_fft_size(2*N+1), convolution FFT size
  static double  s_abl_inv_N = 0.;     // 1/N, forward FFT normalization
  static double  s_abl_inv_Ntotal = 0.; // 1/Ntotal, convolution IFFT normalization
 
  // Frequency grids (depend only on N and dlnx)
  static double *s_abl_eta_m = NULL;   // eta_m[i] = 2*pi*i/(dlnx*N), i=0..halfN
  static double *s_abl_tau_l = NULL;   // tau_l[i] = 2*pi*i/(dlnx*N), i=0..N

  // The phase depends on the frequency grid. f_z depends on p as well.
  // Keep a bounded set of p values; uncommon extra values use the
  // existing per-worker factor workspace.
  enum { ABL_FACTOR_MAX = 32 };
  static double complex *s_abl_phase = NULL;
  static int s_abl_fz_count = 0;
  static double s_abl_fz_p[ABL_FACTOR_MAX];
  static double complex *s_abl_fz[ABL_FACTOR_MAX];
 
  // Precomputed c_window weights: tapering function applied to the
  // high-frequency end of the FFT output to suppress ringing.
  // Precomputed to avoid recomputing sin() on every call.
  static long    s_abl_Ncut = 0;       // number of tapering points
  static double *s_abl_c_win = NULL;
 
  // Template FFTW plans: 4 templates instead of per-term plans.
  // fftw_execute_dft / fftw_execute_dft_c2r applies them to different arrays.
  //   s_abl_plan_r2c: r2c forward, size N      (fb -> out)
  //   s_abl_plan_fwd: c2c forward, size Ntotal (conv input -> freq domain)
  //   s_abl_plan_bwd: c2c backward, size Ntotal (freq domain -> conv output)
  //   s_abl_plan_c2r: c2r backward, size 2*N   (out_vary -> out_ifft)
  static fftw_plan s_abl_plan_r2c = NULL;
  static fftw_plan s_abl_plan_fwd = NULL;
  static fftw_plan s_abl_plan_bwd = NULL;
  static fftw_plan s_abl_plan_c2r = NULL;
 
  // Template arrays for plan creation. FFTW plans encode the array
  // alignment chosen at creation time; fftw_execute_dft then applies
  // the same algorithm to any array with matching alignment.
  static double       *s_abl_fb_template  = NULL;  // [N]
  static fftw_complex *s_abl_r2c_template = NULL;  // [halfN+1]
  static fftw_complex *s_abl_fwd_template = NULL;  // [Ntotal]
  static fftw_complex *s_abl_fwd_out      = NULL;  // [Ntotal]
  static fftw_complex *s_abl_bwd_template = NULL;  // [Ntotal]
  static fftw_complex *s_abl_c2r_in       = NULL;  // [N+1]
  static double       *s_abl_c2r_out      = NULL;  // [2*N]
  

  // -------------------------------------------------------------------------
  // PARAMETER SETUP
  // -------------------------------------------------------------------------
  if (!x || !fx || !config || !Fy || !alpha || !beta || !ell) {
    log_fatal("J_abl: null input pointer");
    exit(1);
  }
  const long N_original = N;
  const long N_pad = config->N_pad;
  const long N_extrap_low = config->N_extrap_low;
  const long N_extrap_high = config->N_extrap_high;
  check_grid(x, fx, N_original, Nterms, config);
  if (!isfinite(config->nu)) {
    log_fatal("J_abl: nonfinite input exponent");
    exit(1);
  }

  // Pad N: zero-padding + extrapolation regions on both sides
  N += (2 * N_pad + N_extrap_low + N_extrap_high);
 
  // Round up to next even FFT-friendly size (factors of 2,3,5,7 only).
  // Must be even so halfN = N/2 is an integer; the selection story
  // lives with next_even_fft_size_radix7 in basics.c. The FFTW
  // planner receives int lengths, and the convolution step plans
  // 2*N + 1 rounded up (checked again after next_fft_size below), so
  // reject an N whose 2*N + 1 exceeds INT_MAX here instead of
  // truncating it in the implicit conversion at plan creation.
  N = next_even_fft_size_radix7(N);
  if (N > (INT_MAX - 1) / 2) {
    log_fatal("J_abl: even FFT length %ld leaves no room for 2*N+1", N);
    exit(1);
  }
 
  const long halfN = N / 2;
  const double x0 = x[0];
  const double dlnx = log(x[1] / x0);
 
  // A fixed padded length can hide a new k grid (x0 or spacing) or a new
  // window width; either one makes the cached eta_m, tau_l or c_win
  // weights out of date. Reset s_abl_N to force the full cache setup.
  {
    static double s_x0 = 0, s_dlnx = 0, s_width = -1;
    if (s_abl_N == N && (s_x0 != x0 ||
        s_dlnx != dlnx ||
        s_width != config->c_window_width))
    {
      s_abl_N = 0; // force rebuild
    }
    if (s_abl_N != N) {
      s_x0 = x0;
      s_dlnx = dlnx;
      s_width = config->c_window_width;
    }
  }
 
  // -------------------------------------------------------------------------
  // CACHE SETUP (first call, or when a grid/configuration key changes)
  //
  // Allocates memory, creates plans, precomputes grids/weights.
  // Reused while the padded length, k grid and window width stay fixed;
  // fx changes between cosmology evaluations.
  // -------------------------------------------------------------------------
  if (s_abl_N != N)
  {
    // --- free old cache ---
    if (s_abl_eta_m)
    {
      free(s_abl_eta_m);
      free(s_abl_tau_l);
      free(s_abl_c_win);
      free(s_abl_phase);
      s_abl_phase = NULL;
    }
    for (int i = 0; i < ABL_FACTOR_MAX; i++) {
      free(s_abl_fz[i]);
      s_abl_fz[i] = NULL;
    }
    s_abl_fz_count = 0;
    for (int i = 0; i < GM_ABL_MAX; i++)
    {
      free(s_abl_gm_data[i]);
      s_abl_gm_data[i] = NULL;
    }
    s_abl_gm_count = 0;
    if (s_abl_plan_r2c)
    {
      fftw_destroy_plan(s_abl_plan_r2c);
      fftw_destroy_plan(s_abl_plan_fwd);
      fftw_destroy_plan(s_abl_plan_bwd);
      fftw_destroy_plan(s_abl_plan_c2r);
    }
    if (s_abl_fb_template)
    {
      fftw_free(s_abl_fb_template);
      fftw_free(s_abl_r2c_template);
      fftw_free(s_abl_fwd_template);
      fftw_free(s_abl_fwd_out);
      fftw_free(s_abl_bwd_template);
      fftw_free(s_abl_c2r_in);
      fftw_free(s_abl_c2r_out);
    }
 
    // -----------------------------------------------------------------------
    // Store constants
    // -----------------------------------------------------------------------
    s_abl_N = N;
    s_abl_halfN = halfN;

    // s_abl_Ntotal: size of the c2c FFT used in the convolution step.
    // The convolution of two arrays of length N+1 produces output of length
    // 2*N+1. Padded to next FFT-friendly number for speed. Safe because
    // extra entries are time-domain zeros that don't affect the linear
    // convolution result.
    s_abl_Ntotal = next_fft_size(2 * N + 1);
    if (s_abl_Ntotal > INT_MAX) {
      log_fatal("J_abl: FFT or workspace size exceeds supported range");
      exit(1);
    }
    s_abl_inv_N = 1.0 / (double)N;
    s_abl_inv_Ntotal = 1.0 / (double)s_abl_Ntotal;
 
    // -----------------------------------------------------------------------
    // Frequency grids for the log-Fourier transform.
    //
    // FAST-PT works in log-space: the input k array is log-spaced with
    // spacing dlnx = ln(k[1]/k[0]). The FFT of a function on this log-grid
    // produces Fourier modes at discrete frequencies eta_m and tau_l.
    //
    // eta_m[m] = 2*pi*m / (dlnx * N) for m = 0, 1, ..., halfN
    //   Positive Fourier frequencies of the biased input (fb). Only m >= 0
    //   modes are stored since the input is real (negative frequencies
    //   follow from conjugate symmetry). Used as the imaginary argument to
    //   g_m_vals when building the pad arrays.
    //
    // tau_l[l] = 2*pi*l / (dlnx * N) for l = 0, 1, ..., N
    //   Fourier frequencies of the convolution output. Used as the argument
    //   to f_z() which replaces the g_m(Jk) kernel from J_abJ1J2Jk.
    // -----------------------------------------------------------------------
    s_abl_eta_m = checked_malloc(sizeof(double) * (halfN + 1));
    s_abl_tau_l = checked_malloc(sizeof(double) * (N + 1));
    for (long i = 0; i <= halfN; i++)
    {
      s_abl_eta_m[i] = 2 * M_PI / dlnx / N * i;
    }
    for (long i = 0; i <= N; i++)
    {
      s_abl_tau_l[i] = 2. * M_PI / dlnx / N * i;
    }
    s_abl_phase = checked_malloc(sizeof(double complex) * (N + 1));
    for (long i = 0; i <= N; i++) {
      s_abl_phase[i] = cpow(2., I * s_abl_tau_l[i]);
    }
 
    // -----------------------------------------------------------------------
    // c_window weights: smooth tapering applied to the high-frequency end
    // of the FFT output before convolution.
    //
    // Without tapering, the sharp truncation at Nyquist causes ringing.
    // The window function W(i) = i/Ncut - sin(2*pi*i/Ncut)/(2*pi)
    // satisfies W(0)=0 (fully suppressed at Nyquist) and W(Ncut)=1
    // (no tapering below cutoff). The sin term makes the transition
    // smooth (continuous first derivative at both ends).
    //
    // Ncut = (long)(halfN * c_window_width) counts the modes nearest
    // Nyquist that are tapered. Ncut = 0 (a zero width, or one too small
    // for a single mode) disables the taper: no weights are allocated,
    // and the loop that applies them after the forward FFT does no work.
    // -----------------------------------------------------------------------
    s_abl_Ncut = (long)(halfN * config->c_window_width);
    s_abl_c_win = NULL;
    if (s_abl_Ncut > 0) {
      s_abl_c_win = checked_malloc(sizeof(double) * (s_abl_Ncut + 1));
      for (long i = 0; i <= s_abl_Ncut; i++) {
        s_abl_c_win[i] = (double)i / s_abl_Ncut -
          1. / (2. * M_PI) * sin(2. * i * M_PI / s_abl_Ncut);
      }
    }
 
    // -----------------------------------------------------------------------
    // Template arrays for FFTW plans.
    // Plans are created once on these arrays; fftw_execute_dft_r2c /
    // fftw_execute_dft / fftw_execute_dft_c2r then applies the same
    // algorithm to the actual working arrays, which must match the
    // templates' alignment. fftw_malloc supplies the templates and
    // the working arrays for both real and complex values.
    // Padded term strides below preserve the plan's alignment class.
    // -----------------------------------------------------------------------
    s_abl_fb_template = checked_fftw_malloc(sizeof(double) * N);
    s_abl_r2c_template = checked_fftw_malloc(sizeof(fftw_complex) * (halfN + 1));
    s_abl_fwd_template = checked_fftw_malloc(sizeof(fftw_complex) * s_abl_Ntotal);
    s_abl_fwd_out      = checked_fftw_malloc(sizeof(fftw_complex) * s_abl_Ntotal);
    s_abl_bwd_template = checked_fftw_malloc(sizeof(fftw_complex) * s_abl_Ntotal);
    s_abl_c2r_in       = checked_fftw_malloc(sizeof(fftw_complex) * (N + 1));
    s_abl_c2r_out = checked_fftw_malloc(sizeof(double) * (2 * N));
 
    // -----------------------------------------------------------------------
    // Create template plans
    //   r2c: forward FFT of the biased input fb, size N -> halfN+1
    //   fwd: forward c2c for convolution, size Ntotal
    //   bwd: backward c2c for convolution, size Ntotal
    //   c2r: final backward FFT, size 2*N (complex N+1 -> real 2*N)
    // -----------------------------------------------------------------------
    s_abl_plan_r2c = fftw_plan_dft_r2c_1d(N, s_abl_fb_template,
      s_abl_r2c_template, FFTW_ESTIMATE);
    s_abl_plan_fwd = fftw_plan_dft_1d(s_abl_Ntotal, s_abl_fwd_template,
      s_abl_fwd_out, FFTW_FORWARD, FFTW_ESTIMATE);
    s_abl_plan_bwd = fftw_plan_dft_1d(s_abl_Ntotal, s_abl_fwd_out,
      s_abl_bwd_template, FFTW_BACKWARD, FFTW_ESTIMATE);
    s_abl_plan_c2r = fftw_plan_dft_c2r_1d(2 * N, s_abl_c2r_in,
      s_abl_c2r_out, FFTW_ESTIMATE);
    if (NULL == s_abl_plan_r2c || NULL == s_abl_plan_fwd ||
        NULL == s_abl_plan_bwd || NULL == s_abl_plan_c2r) {
      log_fatal("J_abl: FFTW plan failed");
      exit(1);
    }
  }
 
  // -------------------------------------------------------------------------
  // Keep g_m across calls. Count the current list first so a list change
  // cannot exhaust slots retained for terms that are no longer used.
  // -------------------------------------------------------------------------
  double current_ell[GM_ABL_MAX];
  double current_nu[GM_ABL_MAX];
  int current_count = 0;
  for (int i_term = 0; i_term < Nterms; i_term++) {
    const double ell_val = ell[i_term] + 0.5;
    for (int side = 0; side < 2; side++) {
      if (1 == side && alpha[i_term] == beta[i_term]) {
        continue;
      }
      const int exponent = 0 == side ? alpha[i_term] : beta[i_term];
      const double nu_param = 1.5 + config->nu + exponent;
      int found = 0;
      for (int j = 0; j < current_count; j++) {
        if (current_ell[j] == ell_val && current_nu[j] == nu_param) {
          found = 1;
          break;
        }
      }
      if (0 == found) {
        if (GM_ABL_MAX == current_count) {
          log_fatal("J_abl: too many unique g_m_vals");
          exit(1);
        }
        current_ell[current_count] = ell_val;
        current_nu[current_count] = nu_param;
        current_count++;
      }
    }
  }
  int missing_count = 0;
  for (int i = 0; i < current_count; i++) {
    int found = 0;
    for (int j = 0; j < s_abl_gm_count; j++) {
      if (current_ell[i] == s_abl_gm_ell[j] &&
          current_nu[i] == s_abl_gm_nu[j]) {
        found = 1;
        break;
      }
    }
    if (0 == found) {
      missing_count++;
    }
  }
  if (s_abl_gm_count + missing_count > GM_ABL_MAX) {
    s_abl_gm_count = 0;
  }
 
  // -------------------------------------------------------------------------
  // FORWARD FFT (shared across all terms)
  //
  // Unlike J_abJ1J2Jk, where multiple unique alpha/beta values require
  // separate forward FFTs (one per unique biasing exponent), J_abl
  // uses a single fixed nu = config->nu for the debiasing step:
  //   fb[i] = fx[i] / x[i]^nu
  //
  // The alpha/beta dependence enters later through the g_m_vals kernels,
  // not through the debiasing. So one forward FFT suffices for all terms.
  //
  // The padded array has:
  //   - Zero-padding at both ends (N_pad on each side)
  //   - Log-extrapolation regions beyond the original data
  //   - Original fx data in the middle
  // -------------------------------------------------------------------------
  double *fb = checked_fftw_malloc(sizeof(double) * N);
  memset(fb, 0, sizeof(double) * N);

  // zero-pad
  for (long i = 0; i < N_pad; i++)
  {
    fb[i] = 0.;
    fb[N - 1 - i] = 0.;
  }
 
  // low-side extrapolation
  if (N_extrap_low)
  {
    if (fx[0] == 0)
    {
      log_fatal("J_abl_ar: Can't log-extrapolate zero on the low side!");
      exit(1);
    }
    const int sign = (fx[0] > 0) ? 1 : -1;
    if (!(fx[1] / fx[0] > 0) || !isfinite(fx[1] / fx[0]))
    {
      log_fatal("J_abl_ar: Log-extrapolation on the low side fails "
        "due to sign change!");
      exit(1);
    }
    const double dlnf_low = log(fx[1] / fx[0]);
    
    for (long i = N_pad; i < N_pad + N_extrap_low; i++) {
      const double xi = exp(log(x0) + (i - N_pad - N_extrap_low) * dlnx);
      fb[i] = sign * exp(log(fx[0] * sign) +
        (i - N_pad - N_extrap_low) * dlnf_low) / pow(xi, config->nu);
    }
  }
 
  // main data
  for (long i = N_pad + N_extrap_low; i < N_pad + N_extrap_low + N_original; i++) {
    fb[i] = fx[i - N_pad - N_extrap_low] / pow(x[i - N_pad - N_extrap_low], config->nu);
  }
 
  // high-side extrapolation
  if (N_extrap_high) {
    if (fx[N_original - 1] == 0) {
      log_fatal("J_abl_ar: Can't log-extrapolate zero on the high side!");
      exit(1);
    }

    const int sign = (fx[N_original - 1] > 0) ? 1 : -1;
    if (0. == fx[N_original - 2] || !(fx[N_original-1] / fx[N_original-2] > 0) ||
        !isfinite(fx[N_original-1] / fx[N_original-2])) {
      log_fatal("J_abl_ar: Log-extrapolation on the high side fails "
        "due to sign change!");
      exit(1);
    }

    const double dlnf_high = log(fx[N_original - 1] / fx[N_original - 2]);
    
    // Rounding the FFT length can add slots to the right-hand pad.
    // Keep those zeros after the extrapolation so the tail remains
    // contiguous with the data even when the transform grows.
    const long first = N_pad + N_extrap_low + N_original;
    for (long k = 0; k < N_extrap_high; k++) {
      const double xi = exp(log(x[N_original - 1]) + (k + 1) * dlnx);
      fb[first + k] = sign * exp(log(fx[N_original - 1] * sign)
                                 + (k + 1) * dlnf_high) / pow(xi, config->nu);
    }
  }
 
  // ---------------------------------------------------------------------------
  // Forward r2c FFT of the debiased input (using cached template plan)
  // ---------------------------------------------------------------------------
  fftw_complex *out = checked_fftw_malloc(sizeof(fftw_complex) * (halfN + 1));
  check_alignment(s_abl_fb_template, fb);
  check_alignment(s_abl_r2c_template, out);
  fftw_execute_dft_r2c(s_abl_plan_r2c, fb, out);
  fftw_free(fb);
 
  // ---------------------------------------------------------------------------
  // c_window tapering of the forward-FFT coefficients. out[m] is the
  // frequency-m coefficient of the r2c transform, m = 0 .. halfN; the
  // negative frequencies follow by conjugate symmetry when pad1/pad2
  // are built below, so they inherit the same taper. One band is
  // damped: the highest frequencies, with weight c_win[0] = 0 at the
  // Nyquist index halfN rising to c_win[Ncut] = 1 at index
  // halfN - Ncut, and every lower frequency untouched. This is the
  // same window J_abJ1J2Jk applies, the c_window of the original
  // FAST-PT (McEwen et al. 2016, arXiv:1603.04826).
  // ---------------------------------------------------------------------------
  for (long i = 0; s_abl_Ncut > 0 && i <= s_abl_Ncut; i++)
  {
    out[halfN - i] *= s_abl_c_win[i];
  }

  // -------------------------------------------------------------------------
  // PRE-POPULATE g_m CACHE (before parallel loop)
  //
  // get_cached_gm_abl modifies file-scope statics (s_abl_gm_count++),
  // so it is not thread-safe. The serial loop below fills every unique
  // (ell, nu) pair before threading; the parallel term loop then only
  // reads the cache (a hit returns a pointer and writes nothing).
  //
  // For the 13 bias terms there are 7 unique pairs:
  //   alpha=0 side: (0.5,-0.5), (2.5,-0.5), (4.5,-0.5)
  //   alpha=1 side: (1.5, 0.5), (3.5, 0.5)
  //   beta=-1 side: (1.5,-1.5), (3.5,-1.5)
  // -------------------------------------------------------------------------
  for (int i_term = 0; i_term < Nterms; i_term++)
  {
    const double ell_val = ell[i_term] + 0.5;
    get_cached_gm_abl(ell_val, 1.5 + config->nu + alpha[i_term],
      s_abl_eta_m, halfN + 1);
    if (alpha[i_term] != beta[i_term])
    {
      get_cached_gm_abl(ell_val, 1.5 + config->nu + beta[i_term],
        s_abl_eta_m, halfN + 1);
    }
  }

  if ((size_t)Nterms > SIZE_MAX / sizeof(int) / 2) {
    log_fatal("J_abl: term index workspace exceeds supported range");
    exit(1);
  }
  int *term_index = checked_malloc(sizeof(int) * (size_t)Nterms * 2);
  int *owner = term_index;
  int *factor_index = term_index + Nterms;
  for (int i_term = 0; i_term < Nterms; i_term++) {
    owner[i_term] = i_term;
    factor_index[i_term] = -1;
    for (int previous = 0; previous < i_term; previous++) {
      if (alpha[previous] == alpha[i_term] &&
          beta[previous] == beta[i_term] &&
          ell[previous] == ell[i_term]) {
        owner[i_term] = owner[previous];
        break;
      }
    }
    if (owner[i_term] != i_term) {
      continue;
    }
    const double p = -5. - 2.*config->nu -
      alpha[i_term] - beta[i_term];
    for (int slot = 0; slot < s_abl_fz_count; slot++) {
      if (s_abl_fz_p[slot] == p) {
        factor_index[i_term] = slot;
        break;
      }
    }
    if (-1 == factor_index[i_term] && s_abl_fz_count < ABL_FACTOR_MAX) {
      const int slot = s_abl_fz_count++;
      s_abl_fz_p[slot] = p;
      s_abl_fz[slot] = checked_malloc(sizeof(double complex) * (N + 1));
      f_z(p + 1, s_abl_tau_l, s_abl_fz[slot], N + 1);
      factor_index[i_term] = slot;
    }
  }
 
  // -------------------------------------------------------------------------
  // PER-TERM COMPUTATION (parallelized over terms)
  //
  // Each thread needs its own working arrays to avoid data races.
  // Allocated as contiguous blocks (one large malloc), then sliced
  // into per-term pointers (the same pattern as J_abJ1J2Jk).
  //
  // The convolution and inverse FFT slots have 64-byte strides.
  // Their active lengths remain Ntotal, N+1, and 2*N respectively.
  // -------------------------------------------------------------------------
  // The layout can change the number of terms at fixed FFT length.
  const long pad_stride = 2 * (N + 1);
  const long conv_slot = complex_stride(s_abl_Ntotal);
  const long conv_stride = 5 * conv_slot;
  const long vary_stride = complex_stride(N + 1);
  const long ifft_stride = real_stride(2 * N);
  if ((size_t)Nterms > SIZE_MAX / sizeof(fftw_complex) /
                       (size_t)conv_stride ||
      (size_t)Nterms > SIZE_MAX / sizeof(fftw_complex) /
                       (size_t)pad_stride ||
      (size_t)Nterms > SIZE_MAX / sizeof(fftw_complex) /
                       (size_t)vary_stride ||
      (size_t)Nterms > SIZE_MAX / sizeof(double) /
                       (size_t)ifft_stride) {
    log_fatal("J_abl: workspace size exceeds supported range");
    exit(1);
  }
 
  // The grid can be larger than an OpenMP worker stack. Give each
  // worker a separate slice for its frequency-dependent factor.
  int workers = 1;
#ifdef _OPENMP
  workers = omp_get_max_threads();
#endif
  if ((size_t)workers > SIZE_MAX / sizeof(double complex) /
                        (size_t)(N + 1)) {
    log_fatal("J_abl: factor workspace exceeds supported range");
    exit(1);
  }
  double complex *factors = checked_malloc(sizeof(double complex) *
                                            workers * (N + 1));
  fftw_complex *pad_block  = checked_fftw_malloc(sizeof(fftw_complex)*Nterms * pad_stride);
  fftw_complex *conv_block = checked_fftw_malloc(sizeof(fftw_complex)*Nterms * conv_stride);
  fftw_complex *vary_block = checked_fftw_malloc(sizeof(fftw_complex) *
                                                 Nterms * vary_stride);
  double *ifft_block = checked_fftw_malloc(sizeof(double) * Nterms *
                                           ifft_stride);
 
  // Pre-zero the conv_block tails: indices N+1..Ntotal-1 for conv_a/conv_b in each term
  // Parallel loop only writes indices 0..N, so the zero-padded tails must be set beforehand.
  for (int i_term = 0; i_term < Nterms; i_term++) {
    fftw_complex *base = conv_block + i_term * conv_stride;
    // conv_a tail
    memset(base + (N + 1), 0, sizeof(fftw_complex) * (s_abl_Ntotal - (N + 1)));
    // conv_b tail
    memset(base + conv_slot + (N + 1), 0,
           sizeof(fftw_complex) * (s_abl_Ntotal - (N + 1)));
    check_alignment(s_abl_fwd_template, base);
    check_alignment(s_abl_fwd_template, base + conv_slot);
    check_alignment(s_abl_fwd_out, base + 2 * conv_slot);
    check_alignment(s_abl_fwd_out, base + 3 * conv_slot);
    check_alignment(s_abl_bwd_template, base + 4 * conv_slot);
    check_alignment(s_abl_c2r_in, vary_block + i_term * vary_stride);
    check_alignment(s_abl_c2r_out, ifft_block + i_term * ifft_stride);
  }

  #pragma omp parallel for
  for (int i_term = 0; i_term < Nterms; i_term++)
  {
    if (owner[i_term] != i_term) {
      continue;
    }
    // --- Derive per-term pointers from contiguous blocks ---
    fftw_complex *pad1_buf = pad_block  + i_term * pad_stride;
    fftw_complex *pad2_buf = pad1_buf + (N + 1);
    fftw_complex *conv_a   = conv_block + i_term * conv_stride;
    fftw_complex *conv_b   = conv_a  + conv_slot;
    fftw_complex *conv_a1  = conv_b  + conv_slot;
    fftw_complex *conv_b1  = conv_a1 + conv_slot;
    fftw_complex *conv_out = conv_b1 + conv_slot;
    fftw_complex *out_vary = vary_block + i_term * vary_stride;
    double *out_ifft = ifft_block + i_term * ifft_stride;

    // -------------------------------------------------------------------------
    // Step 1: Build pad1 from windowed FFT and g_m(ell, alpha) ---
    //
    // pad1[m] = out[m] / N * g_m(ell+0.5, 1.5 + nu + alpha, eta_m[m])
    //
    // The windowed FFT 'out' contains only non-negative frequencies (indices 0..halfN)
    // as output by the r2c transform. We write these into indices halfN..N of pad1,
    // then fill indices 0..halfN-1 using conjugate symmetry: pad1[i] = conj(pad1[N-i]).
    // This reconstructs the full complex spectrum for the c2c convolution.
    // -------------------------------------------------------------------------
    const double ell_val = ell[i_term] + 0.5;
    const double nu1 = 1.5 + config->nu + alpha[i_term];
    const double complex *gl1 = get_cached_gm_abl(ell_val,nu1,s_abl_eta_m,halfN+1);
 
    for (long i = 0; i <= halfN; i++) {
      pad1_buf[i + halfN] = out[i] * s_abl_inv_N * gl1[i];
    }
    for (long i = 0; i < halfN; i++) {
      pad1_buf[i] = conj(pad1_buf[N - i]);
    }
 
    // -------------------------------------------------------------------------
    //  Step 2: Build pad2, or reuse pad1 if alpha == beta
    //
    // When alpha[i] == beta[i] (self-convolution), pad2 is identical to pad1 so
    // we skip the computation and point pad2_ptr at pad1_buf. This saves one g_m_vals
    // lookup and one array fill for 10 of the 13 bias terms (all the alpha=0, beta=0 terms).
    // -------------------------------------------------------------------------
    fftw_complex *pad2_ptr;
    if (alpha[i_term] != beta[i_term]) {
      const double nu2 = 1.5 + config->nu + beta[i_term];
      const double complex *gl2 = get_cached_gm_abl(ell_val,nu2,s_abl_eta_m, halfN+1);
 
      for (long i = 0; i <= halfN; i++)
      {
        pad2_buf[i + halfN] = out[i] * s_abl_inv_N * gl2[i];
      }
      for (long i = 0; i < halfN; i++)
      {
        pad2_buf[i] = conj(pad2_buf[N - i]);
      }
      pad2_ptr = pad2_buf;
    }
    else {
      pad2_ptr = pad1_buf;
    }
 
    // -------------------------------------------------------------------------
    // Steps 3-4: Convolution via FFT
    //
    // Computes the linear convolution of pad1 and pad2: conv[h] = sum_m pad1[m] * pad2[h-m]
    // which in Fourier space becomes a pointwise product: FFT(conv) = FFT(pad1) * FFT(pad2)
    //
    // Zero-pad both inputs from length N+1 to Ntotal to avoid wrap-around aliasing
    // The normalization by 1/Ntotal accounts for FFTW's unnormalized backward transform.
    // -------------------------------------------------------------------------

    for (long i = 0; i <= N; i++) {
      conv_a[i] = pad1_buf[i];
    }
    for (long i = 0; i <= N; i++) {
      conv_b[i] = pad2_ptr[i];
    }
 
    // Forward FFTs, pointwise multiply with normalization, backward FFT
    fftw_execute_dft(s_abl_plan_fwd, conv_a, conv_a1);
    fftw_execute_dft(s_abl_plan_fwd, conv_b, conv_b1);
 
    for (long i = 0; i < s_abl_Ntotal; i++)
    {
      conv_a1[i] = conv_a1[i] * conv_b1[i] * s_abl_inv_Ntotal;
    }
 
    fftw_execute_dft(s_abl_plan_bwd, conv_a1, conv_out);
  
    // -------------------------------------------------------------------------
    // Step 5: Extract h_part and apply f_z
    //
    // After convolution, conv_out holds C_h for h = 0..2*N. We need only 
    // h = 0..N, stored at conv_out[N..2N] due to FFT index ordering
    //
    // conv_out[N] forced real: it's the Hermitian midpoint; any imag is numerical noise.
    // 
    // Unlike J_abJ1J2Jk which multiplies by conj(g_m(Jk)), J_abl uses f_z(p+1, tau_l)
    // combined with 2^(i*tau_l). The exponent p = -5 - 2*nu - alpha - beta
    // encodes the total power-law index of the integrand.
    // -------------------------------------------------------------------------
    conv_out[N] = creal(conv_out[N]);
 
    const double p = -5. - 2.*config->nu - alpha[i_term] - beta[i_term];
    int worker = 0;
#ifdef _OPENMP
    worker = omp_get_thread_num();
#endif
    double complex *fz;
    if (-1 == factor_index[i_term]) {
      fz = factors + (size_t)worker * (N + 1);
      f_z(p + 1, s_abl_tau_l, fz, N + 1);
    } else {
      fz = s_abl_fz[factor_index[i_term]];
    }
 
    for (long i = 0; i <= N; i++)
    {
      out_vary[i] = conv_out[i + N] * conj(fz[i]) *
        s_abl_phase[i];
    }

    // -------------------------------------------------------------------------
    // Step 6: Final backward c2r FFT
    //
    // Transform out_vary (complex, length N+1) back to real space (length 2*N)
    // -------------------------------------------------------------------------
    fftw_execute_dft_c2r(s_abl_plan_c2r, out_vary, out_ifft);
 
    // -------------------------------------------------------------------------
    // Step 7: Extract result and normalize
    //
    // The c2r output has length 2*N, but only every other element
    // corresponds to a point on the original k grid (the interleaving
    // comes from the zero-padded convolution doubling the array size).
    //
    // We extract elements at indices 2*(i + N_pad + N_extrap_low),
    // skipping the zero-padding and extrapolation regions.
    //
    // The normalization differs from J_abJ1J2Jk:
    //   J_abJ1J2Jk: pi^(3/2) / 8 / x[i]
    //   J_abl:      (-1)^ell * 2^(2+2*nu+alpha+beta) / pi^2 * x[i]^(-p-2)
    // -------------------------------------------------------------------------
    const int sign_ell = (ell[i_term] % 2 ? -1 : 1);
    const double prefactor = sign_ell / (M_PI * M_PI) *
      pow(2., 2. + 2 * config->nu + alpha[i_term] + beta[i_term]);
 
    for (long i = 0; i < N_original; i++)
    {
      Fy[i_term][i] = out_ifft[2 * (i + N_pad + N_extrap_low)] *
        prefactor * pow(x[i], -p - 2.);
    }
  }
  for (int i_term = 0; i_term < Nterms; i_term++) {
    if (owner[i_term] != i_term && Fy[i_term] != Fy[owner[i_term]]) {
      memcpy(Fy[i_term], Fy[owner[i_term]],
             sizeof(double) * (size_t)N_original);
    }
  }
 
  // ---------------------------------------------------------------------------
  // CLEANUP (only per-call allocations)
  // ----------------------------------------------------------------------------
  fftw_free(out);
  free(factors);
  fftw_free(pad_block);
  fftw_free(conv_block);
  fftw_free(vary_block);
  fftw_free(ifft_block);
  free(term_index);
}
