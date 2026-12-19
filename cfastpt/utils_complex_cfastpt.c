#ifdef _OPENMP
#include <omp.h>
#endif
#include <stdlib.h>
#include <math.h>
#include <limits.h>
#include <stdint.h>
#include <complex.h>
#include <string.h>
#include <gsl/gsl_math.h>
#include "utils_complex_cfastpt.h"
#include "utils_cfastpt.h"

#include "../log.c/src/log.h"

static void *checked_fftw_malloc(size_t bytes) {
  void *ptr = fftw_malloc(bytes);
  if (!ptr) {
    log_fatal("CFASTPT: fftw_malloc failed for %zu bytes", bytes);
    exit(1);
  }
  return ptr;
}

static const double LANCZOS_P[] = {
  0.99999999999980993227684700473478,
  676.520368121885098567009190444019,
  -1259.13921672240287047156078755283,
  771.3234287776530788486528258894,
  -176.61502916214059906584551354,
  12.507343278686904814458936853,
  -0.13857109526572011689554707,
  9.984369578019570859563e-6,
  1.50563273514931155834e-7
};

// ---------------------------------------------------------------------------
// log_sin_pi: evaluate log(sin(pi*z)); the large-imaginary-part
// branch avoids overflow in csin while retaining its phase.
// ---------------------------------------------------------------------------
static inline double complex log_sin_pi(double complex z) {
  const double y = cimag(z);
  // Reduce the real part before multiplying by rounded M_PI: an
  // integer pole must not acquire a spurious real sine component.
  const double nearest = round(creal(z));
  const double remainder = creal(z) - nearest;
  const int odd = (1.0 == fmod(fabs(nearest), 2.0));
  if (fabs(y) > 100.) {
    // The omitted correction is below exp(-200*pi); csin would overflow.
    const double phase = copysign(1., y) *
      (M_PI/2. - M_PI*remainder) + (odd ? M_PI : 0.0);
    return M_PI*fabs(y) - M_LN2 + I*phase;
  }
  // The odd-integer sign is a pi phase. The Gamma ratio exponentiates
  // its logarithm, so equivalent phases differing by 2*pi are equal.
  return clog(csin(M_PI*(remainder + I*y))) +
    (odd ? I*M_PI : 0.0);
}

// ---------------------------------------------------------------------------
// lngamma_lanczos: Compute ln(Gamma(z)) for complex z using the Lanczos
// approximation with g=7 and 9 coefficients.
//
// The Lanczos approximation gives:
//   Gamma(z) ~ sqrt(2*pi) * (z + g - 0.5)^(z - 0.5)
//              * exp(-(z + g - 0.5)) * x(z)
// where x(z) = P[0] + sum_{n=1}^{8} P[n]/(z-1+n).
//
// Taking the logarithm:
//   ln(Gamma(z)) = 0.5*ln(2*pi) + (z-0.5)*ln(z+g-0.5) - (z+g-0.5) + ln(x(z))
//
// For Re(z) < 0.5, the Euler reflection formula is used:
//   Gamma(z) * Gamma(1-z) = pi / sin(pi*z)
//   => ln(Gamma(z)) = ln(pi) - ln(sin(pi*z)) - ln(Gamma(1-z))
// This recurses once with (1-z), which has Re(1-z) > 0.5.
//
// Reflected Gamma ratios use this function for each argument. The direct
// ratio remains the fast path when both real parts are at least 0.5.
//
// Parameters:
//   z:  complex argument
// Returns:
//   ln(Gamma(z)) as a double complex
// ---------------------------------------------------------------------------

static inline double complex lngamma_lanczos(double complex z) {
  if (creal(z) < 0.5) {
    return log(M_PI) - log_sin_pi(z) - lngamma_lanczos(1. - z);
  }
  z -= 1;
  double complex x = LANCZOS_P[0];
  for (int n = 1; n < 9; n++) {
    x += LANCZOS_P[n] / (z + (double)n);
  }
  double complex t = z + 7.5;
  return 0.5 * log(2*M_PI) + (z+0.5)*clog(t) - t + clog(x);
}

// ---------------------------------------------------------------------------
// lngamma_ratio: Compute ln(Gamma(a)) - ln(Gamma(b)) in a single pass.
//
// Accumulate both Lanczos series in one loop. The common
// 0.5*ln(2*pi) constant cancels in the ratio. The full Lanczos and
// reflection formulas are documented above lngamma_lanczos.
//
// This direct path requires Re(a), Re(b) >= 0.5. For g_m_vals this
// means |q_real| <= mu; a reflected argument takes the other path.
//
// Parameters:
//   a, b:  complex arguments with Re(a) >= 0.5 and Re(b) >= 0.5
// Returns:
//   ln(Gamma(a)) - ln(Gamma(b))  as a double complex
// ---------------------------------------------------------------------------
static inline double complex lngamma_ratio(
    double complex a, // numerator gamma argument
    double complex b  // denominator gamma argument
  )
{
  a -= 1;
  b -= 1;
  double complex xa = LANCZOS_P[0];
  double complex xb = LANCZOS_P[0];
  for (int n = 1; n < 9; n++) {
    xa += LANCZOS_P[n] / (a + (double)n);
    xb += LANCZOS_P[n] / (b + (double)n);
  }
  double complex ta = a + 7.5;
  double complex tb = b + 7.5;
  return (a+0.5)*clog(ta) - (b+0.5)*clog(tb) - ta + tb + clog(xa) - clog(xb);
}

// Gamma has a pole at a nonpositive integer on the real axis.
static inline int gamma_pole(
    double real, // real part of gamma argument
    double imag  // imaginary part of gamma argument
  )
{
  return 0. == imag && real <= 0. && real == floor(real);
}

// Validate the real parts and every frequency before Gamma work.
static void check_gamma_inputs(
    const char *name,    // diagnostic label
    double a_real,       // real part of first gamma argument
    double b_real,       // real part of second gamma argument
    const double *imag,  // imaginary gamma arguments
    double complex *out, // output array
    long N               // number of samples
  )
{
  if (NULL == imag || NULL == out || N < 0 ||
      !isfinite(a_real) || !isfinite(b_real)) {
    log_fatal("%s: invalid Gamma arguments or arrays", name);
    exit(1);
  }
  for (long i = 0; i < N; i++) {
    // The Gamma argument uses imag/2 below. A subnormal frequency can
    // underflow to zero in that division and expose a real-axis pole.
    if (!isfinite(imag[i]) || gamma_pole(a_real, imag[i] * 0.5)) {
      log_fatal("%s: nonfinite frequency or numerator Gamma pole", name);
      exit(1);
    }
  }
}

// Reflection evaluates both log-Gamma terms before exponentiating.
static inline double complex gamma_ratio_reflected(
    double complex a, // numerator gamma argument
    double complex b  // denominator gamma argument
  )
{
  return cexp(lngamma_lanczos(a) - lngamma_lanczos(b));
}

// ---------------------------------------------------------------------------
// g_m_vals: Compute the g_m kernel values for the FAST-PT algorithm.
//
// Evaluates the ratio of Gamma functions:
//   g_m(mu, q, q_imag)
//     = Gamma((mu+1+q+I*q_imag)/2)
//       / Gamma((mu+1-q-I*q_imag)/2)
// for each frequency mode i, where q_imag = q_imag[i].
//
// This kernel appears in the Mellin-space representation of the FAST-PT
// convolution integrals. The mu parameter controls the spherical Bessel
// order (mu = J + 0.5 for the J_abJ1J2Jk terms); q_real is the
// biasing exponent.
//
// The direct ratio uses one fused Lanczos pass. Reflected arguments use
// Euler reflection after pole validation.
//
// Parameters:
//   mu:      order parameter (typically J + 0.5)
//   q_real:  real part of the biasing exponent
//   q_imag:  array of imaginary parts (Fourier frequencies), length N
//   gm:      output array of complex g_m values, length N
//   N:       number of frequency modes
// ---------------------------------------------------------------------------
void g_m_vals(
    double mu,            // order parameter (typically J + 0.5)
    double q_real,        // real part of the biasing exponent
    const double *q_imag, // imaginary Fourier frequencies [N]
    double complex *gm,   // output g_m values [N]
    long N                // number of frequency modes
  )
{
  const double a_real = (mu + 1. + q_real) / 2.;
  const double b_real = (mu + 1. - q_real) / 2.;
  check_gamma_inputs("g_m_vals", a_real, b_real, q_imag, gm, N);
  if (a_real < 0.5 || b_real < 0.5) {
    #ifdef _OPENMP
    #pragma omp parallel for if (!omp_in_parallel()) schedule(static)
    #endif
    for (long i = 0; i < N; i++) {
      double qi = q_imag[i] / 2.;
      if (gamma_pole(b_real, qi)) {
        gm[i] = 0.;
      } else {
        gm[i] = gamma_ratio_reflected(a_real + I*qi, b_real - I*qi);
      }
    }
    return;
  }
  #ifdef _OPENMP
  #pragma omp parallel for if (!omp_in_parallel()) schedule(static)
  #endif
  for (long i = 0; i < N; i++) {
    double qi = q_imag[i] / 2.;
    gm[i] = cexp(lngamma_ratio(a_real + I*qi, b_real - I*qi));
  }
}

// ---------------------------------------------------------------------------
// gamma_ratios: Compute ratios of Gamma functions for the FAST-PT kernels.
//
// Evaluates g_l(nu, eta) = Gamma((l+nu+I*eta)/2) / Gamma((3+l-nu-I*eta)/2)
// for each frequency mode i, where eta = eta[i].
//
// These ratios appear in the spherical Bessel function decomposition of the
// FAST-PT integrals. The l parameter is the order of the spherical Bessel 
// function, and nu is the biasing exponent.
//
// The direct ratio uses one fused Lanczos pass. Reflected arguments use
// Euler reflection after pole validation.
//
// Parameters:
//   l:    spherical Bessel function order (integer, but passed as double)
//   nu:   biasing exponent
//   eta:  array of Fourier frequencies, length N
//   gl:   output array of complex Gamma ratios, length N
//   N:    number of frequency modes
// ---------------------------------------------------------------------------
void gamma_ratios(
    double l,           // spherical Bessel order
    double nu,          // FFTLog bias exponent
    const double *eta,  // Fourier frequencies [N]
    double complex *gl, // output output Gamma ratios [N]
    long N              // number of frequency modes
  )
{
  const double a_real = (l + nu) * 0.5;
  const double b_real = (3. + l - nu) * 0.5;
  check_gamma_inputs("gamma_ratios", a_real, b_real, eta, gl, N);
  if (a_real < 0.5 || b_real < 0.5) {
    #ifdef _OPENMP
    #pragma omp parallel for if (!omp_in_parallel()) schedule(static)
    #endif
    for (long i = 0; i < N; i++) {
      double ei = eta[i] * 0.5;
      if (gamma_pole(b_real, ei)) {
        gl[i] = 0.;
      } else {
        gl[i] = gamma_ratio_reflected(a_real + I*ei, b_real - I*ei);
      }
    }
    return;
  }
  #ifdef _OPENMP
  #pragma omp parallel for if (!omp_in_parallel()) schedule(static)
  #endif
  for (long i = 0; i < N; i++) {
    double ei = eta[i] * 0.5;
    gl[i] = cexp(lngamma_ratio(a_real + I*ei, b_real - I*ei));
  }
}

// ---------------------------------------------------------------------------
// f_z: Compute the f(z) kernel for the FAST-PT algorithm.
//
// Computes f(z) = sqrt(pi)/2 * 2^z * g_m(0.5, z_real - 0.5, z_imag)
// where z = z_real + I*z_imag[i] for each frequency mode i.
//
// This function evaluates the Fourier-space kernel needed by the FAST-PT
// convolution integrals. It combines two pieces:
//   1. g_m_vals(mu=0.5, q=z_real-0.5): ratio of Gamma functions
//      Gamma((mu+1+q+I*q_imag)/2) / Gamma((mu+1-q-I*q_imag)/2)
//      evaluated at each imaginary frequency z_imag[i].
//   2. The factor sqrt(pi)/2 * 2^z, where the power 2^z = exp(z * ln2)
//      is computed for complex z via cexp.
//
// Altogether the function returns
//   f(z) = sqrt(pi)/2 * 2^z * Gamma((1 + z)/2) / Gamma((2 - z)/2),
// with the Gamma ratio supplied by g_m_vals at mu = 0.5, q = z - 0.5
// (Step 1) and the prefactor applied in Step 2.
//
// Parameters:
//   z_real:  real part of z (J_abl passes p + 1, p = -5 - 2 nu - alpha - beta)
//   z_imag:  array of imaginary parts (Fourier frequencies), length N
//   fz:      output array of complex f(z) values, length N
//   N:       number of frequency modes
// ---------------------------------------------------------------------------
void f_z(
    double z_real,        // real part of the FFTLog argument
    const double *z_imag, // imaginary Fourier frequencies [N]
    double complex *fz,   // output array of complex f(z) values, length N
    long N                // number of frequency modes
  )
{
  if (!isfinite(z_real) || NULL == z_imag || NULL == fz || N < 0) {
    log_fatal("f_z: invalid arguments or arrays");
    exit(1);
  }

  // Step 1: Compute the Gamma-function ratio part.
  // g_m_vals with mu=0.5 and q_real=z_real-0.5 gives:
  //   fz[i] = Gamma((1.5 + z_real - 0.5 + I*z_imag[i]) / 2)
  //         / Gamma((1.5 - z_real + 0.5 - I*z_imag[i]) / 2)
  //         = Gamma((1 + z_real + I*z_imag[i]) / 2)
  //         / Gamma((2 - z_real - I*z_imag[i]) / 2)
  g_m_vals(0.5, z_real - 0.5, z_imag, fz, N);

  // Step 2: Multiply by the prefactor sqrt(pi)/2 * 2^z.
  // The 2^z = exp(z * ln2) factor arises from the change of variables
  // in the Hankel-like transform underlying FAST-PT.
  // M_LN2 = ln(2) from gsl/gsl_math.h, avoids recomputing log(2).
  const double sqrt_pi_2 = sqrt(M_PI) / 2.;
  const int denominator_pole = gamma_pole((2. - z_real)/2., 0.);

  #ifdef _OPENMP
  #pragma omp parallel for if (!omp_in_parallel()) schedule(static)
  #endif
  for (long i = 0; i < N; i++) {
    // A denominator pole is exactly zero, even if the power of two overflows.
    if (denominator_pole && 0. == z_imag[i] * 0.5) {
      continue;
    }
    double complex z = z_real + I*z_imag[i];
    fz[i] *= sqrt_pi_2 * cexp(z * M_LN2);
  }
}

// ---------------------------------------------------------------------------
// fftconvolve_real: Real-valued FFT convolution of in1 (length N1) and
// in2 (length N2), result in out (length N1+N2-1).
//
// Computes the linear (non-circular) convolution:
//   out[k] = sum_j  in1[j] * in2[k-j]
// using the convolution theorem: FFT(in1) * FFT(in2) -> IFFT -> out.
//
// Used by get_FPT_IA (cosmolike/pt_cfastpt.c) for the IA_ta deltaE2 and
// IA_mix B terms, the two convolutions that do not go through J_abJ1J2Jk.
//
// Design:
// 1. Static caching of memory blocks and FFTW plans. The sizes N1 and
//    N2 (Nk and 2*Nk - 1, set by the IA kernel) change only when the
//    FAST-PT grid size changes; the guard below rebuilds the plans and
//    buffers when they do, and otherwise reuses them.
// 2. Two template r2c plans + one c2r plan instead of creating/destroying
//    3 plans per call. The r2c plans use fftw_execute (same buffers), the
//    c2r plan uses its aligned output buffer.
// 3. Pre-zero-pad tails once at allocation time. Per-call memcpy only
//    writes the data portion; the zero-padded tail is untouched.
// 4. The backward FFT writes to aligned storage before normalization into out.
// ---------------------------------------------------------------------------

// Not thread-safe: uses static buffers/plans.
void fftconvolve_real(
    const double *in1, // first input sequence
    const double *in2, // second input sequence
    long N1,           // first input length
    long N2,           // second input length
    double *out        // full real convolution [N1+N2-1]
  )
{
  if (!in1 || !in2 || !out || N1 < 1 || N2 < 1 ||
      N1 > INT_MAX - N2 + 1 ||
      (size_t)(N1 + N2 - 1) > SIZE_MAX / sizeof(double)) {
    log_fatal("fftconvolve_real: invalid pointers or FFT size");
    exit(1);
  }
  // -------------------------------------------------------------------------
  // STATIC CACHE: buffers and plans persist across calls.
  // Rebuilt only if N1 or N2 change (only when the FAST-PT grid size
  // changes, e.g. under an internal accuracy boost).
  // ---------------------------------------------------------------------------
  static long s_N1 = 0, s_N2 = 0;       // cached input sizes
  static long s_Ntotal = 0;              // N1 + N2 - 1 (output/FFT size)
  static long s_Ncomplex = 0;            // number of complex bins in r2c output
  static double s_inv_Ntotal = 0;        // 1.0 / Ntotal (IFFT normalization)
  static double *s_a = NULL, *s_b = NULL, *s_c = NULL;
  static fftw_complex *s_a1 = NULL, *s_b1 = NULL;  // complex FFT output buffers
  static fftw_plan s_pa = NULL;          // r2c plan: s_a -> s_a1
  static fftw_plan s_pb = NULL;          // r2c plan: s_b -> s_b1
  static fftw_plan s_pc = NULL;          // c2r plan: s_a1 -> s_c

  // Rebuild if sizes changed
  if (s_N1 != N1 || s_N2 != N2) {
    
    if (s_a) {
      fftw_destroy_plan(s_pa);
      fftw_destroy_plan(s_pb);
      fftw_destroy_plan(s_pc);
      fftw_free(s_a);
      fftw_free(s_b);
      fftw_free(s_c);
      fftw_free(s_a1);
      fftw_free(s_b1);
    }

    s_N1 = N1;
    s_N2 = N2;
    s_Ntotal = N1 + N2 - 1;
    // Number of complex bins in r2c output: floor(Ntotal/2) + 1
    s_Ncomplex = s_Ntotal / 2 + 1;
    s_inv_Ntotal = 1.0 / (double)s_Ntotal;

    // Allocate zero-padded real buffers (length Ntotal each).
    // in1 has N1 data points + (Ntotal-N1) zeros at the tail.
    // in2 has N2 data points + (Ntotal-N2) zeros at the tail.
    s_a = checked_fftw_malloc(sizeof(double) * s_Ntotal);
    s_b = checked_fftw_malloc(sizeof(double) * s_Ntotal);
    // Separate c2r output keeps the zero-padded tail of s_a intact
    // for the next convolution at the same grid size.
    s_c = checked_fftw_malloc(sizeof(double) * s_Ntotal);

    // Allocate complex buffers for r2c FFT output
    s_a1 = checked_fftw_malloc(sizeof(fftw_complex) * s_Ncomplex);
    s_b1 = checked_fftw_malloc(sizeof(fftw_complex) * s_Ncomplex);

    // Create FFTW plans:
    //   s_pa, s_pb: forward r2c, always applied to s_a/s_b -> s_a1/s_b1
    //   s_pc: backward c2r into an aligned buffer, preserving s_a's zero tail
    s_pa = fftw_plan_dft_r2c_1d(s_Ntotal, s_a, s_a1, FFTW_ESTIMATE);
    s_pb = fftw_plan_dft_r2c_1d(s_Ntotal, s_b, s_b1, FFTW_ESTIMATE);
    s_pc = fftw_plan_dft_c2r_1d(s_Ntotal, s_a1, s_c, FFTW_ESTIMATE);
    if (NULL == s_pa || NULL == s_pb || NULL == s_pc) {
      log_fatal("fftconvolve_real: FFTW plan creation failed");
      exit(1);
    }

    // Pre-zero-pad the tails once. Per-call memcpy only overwrites the
    // data portion (indices 0..N1-1 and 0..N2-1), leaving zeros intact.
    memset(s_a + N1, 0, sizeof(double) * (s_Ntotal - N1));
    memset(s_b + N2, 0, sizeof(double) * (s_Ntotal - N2));
  }

  // The untouched tails stay zero after each input is copied.
  memcpy(s_a, in1, sizeof(double) * N1);
  memcpy(s_b, in2, sizeof(double) * N2);

  // Forward r2c FFTs: real input -> complex frequency domain
  fftw_execute(s_pa);
  fftw_execute(s_pb);

  // Pointwise multiply in frequency domain (convolution theorem)
  for (long i = 0; i < s_Ncomplex; i++) {
    s_a1[i] *= s_b1[i];
  }

  // Backward c2r FFT: complex frequency domain -> real output.
  // The plan's aligned output is required even when the caller's out is not.
  fftw_execute(s_pc);
  
  // FFTW's backward transform is unnormalized: divide by Ntotal
  for (long i = 0; i < s_Ntotal; i++) {
    out[i] = s_c[i] * s_inv_Ntotal;
  }
}
