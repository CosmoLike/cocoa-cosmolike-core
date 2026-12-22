#include <complex.h>
#include <fftw3.h>
#include <gsl/gsl_errno.h>
#include <gsl/gsl_sf_gamma.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include "simde/x86/sse2.h"
#include "transform_3pcf.h"
#include "cosmolike/basics.h"
#include "log.c/src/log.h"
#include <stddef.h>
#include "threepcf.h"
#ifdef _OPENMP
#include <omp.h>
#endif

// ---------------------------------------------------------------------------
// The shear three-point transform: from bispectrum multipoles to the
// natural components of the shear three-point correlation function.
//
// The file has three sections, in this order:
//
//   - 2D-FFTLog engine (fftlog_*_3pcf): double-Bessel projection
//     integrals on a logarithmic grid.
//   - Angular coupling (legendre_coupling_3pcf): the table G_ML(psi)
//     that couples Legendre degrees L to Fourier orders M.
//   - Transform plan (transform_*_3pcf): couples the bispectrum
//     multipoles in angle, runs the 2D-FFTLog transforms, resums the
//     opening angle and applies the projection phases.
//
// The method is the multipole expansion of Sugiyama, Gomes & Jarvis
// (2024), arXiv:2407.01798. The code follows fastnc (Sugiyama, MIT
// license), revision 7b2336ce37a909bed51f07f32a2a4f096e71b6ce:
// fastnc/twobessel.py for the engine, fastnc/coupling.py for the
// coupling and fastnc.py:319-409 for the plan.
// LICENSE.fastnc-TreeCorr.txt keeps the distributed source notices.
// ---------------------------------------------------------------------------


// ============================================================================
// [SECTION] 2D-FFTLOG ENGINE FOR DOUBLE-BESSEL INTEGRALS
// ============================================================================
//
// The two-Bessel 2D-FFTLog of Fang, Eifler & Krause (2020),
// arXiv:2004.04833, in the form of fastnc/twobessel.py. This section
// is the reference derivation of the method in the 3pcf module.
//
// PHYSICAL DERIVATION & LOGIC FLOW
// The target is the projection integral
//
//   F(theta1,theta2) = integral dln(ell1) dln(ell2) f(ell1,ell2)
//                      J_a(ell1*theta1) J_b(ell2*theta2),
//
// where f is a real function on a logarithmic grid of Fourier
// multipoles ell1 and ell2, and J_a and J_b are cylindrical Bessel
// functions. The caller fills f; the three-point transform passes
// ell1^2 ell2^2 H_M, its coupled bispectrum-multipole kernel. Direct
// quadrature would fight two oscillating Bessel factors at every
// output point, so FFTLog evaluates the integral in four steps.
//
// 1. Divide out the bias. The FFTLog bias nu of each axis is a real
//    power-law tilt: dividing f by ell1^(nu1-1/2) ell2^(nu2-1/2)
//    leaves a function that decays toward both ends of the grid, which
//    the FFT can treat as periodic without a large jump at the seam.
//    The two axis rows of the bias table below hold these factors.
// 2. Expand in Fourier modes on the log grid. On a uniform grid in
//    ln(ell) the tilted function equals a finite sum of Fourier modes,
//    and each mode is a pure power law ell^(nu-1/2+i*eta), with eta
//    the frequency of oscillation in ln(ell). One forward FFT finds
//    all coefficients at once.
// 3. Integrate each power law analytically. A power law against one
//    Bessel function is a Mellin transform with a closed
//    Gamma-function form; kernel_fftlog_3pcf below derives it and
//    tabulates it per axis, Bessel order and frequency. The integral
//    of f becomes a double sum of coefficient times kernel times
//    kernel.
// 4. Reassemble with an inverse FFT. The kernel sum at every output
//    pair is itself a Fourier sum, so one inverse FFT evaluates it on
//    the radial grid theta = xy/reversed(ell): output node i carries
//    theta_i = xy/ell_(n-1-i), the reflected Fourier grid rescaled by
//    the constant xy, so that every product ell*theta stays on one
//    fixed logarithmic lattice.
//
// Grid layout. Both axes share one grid of length n; the
// natural-component transform only needs this square geometry. The
// input is real, so the FFT runs in FFTW's real-to-complex (r2c)
// layout:
//
//   - The second axis stores only its padded/2+1 nonnegative
//     frequencies; the negative-frequency coefficients are complex
//     conjugates of the stored ones.
//   - The first axis keeps all of its rows; a row index above padded/2
//     is a negative frequency.
//   - The row Nyquist frequency (the highest frequency the grid
//     resolves, shared by +padded/2 and -padded/2) appears once. This
//     module gives it the positive sign, as fastnc does, so ported
//     results agree with fastnc coefficient by coefficient.
//
// Cache invalidation:
// A workspace owns immutable copies of every transform setting and
// grid; create a new workspace after changing any of them. Each worker
// slice holds its own numerical input and output, and the workspace
// stores no cosmology.
//
// Thread safety:
// FFTW planning and destruction must stay serial. Concurrent executions
// go through FFTW's new-array calls, which reuse one plan on separate
// arrays with identical aligned strides.

// Platform SIMD note
// SIMDe defines SIMDE_X86_AVX2_NATIVE when compiling for x86 with AVX2.
// One 256-bit register then holds four doubles. Apple Silicon (NEON) and
// SSE2 use two doubles per 128-bit register. Where the loops differ,
// the narrower path avoids splitting a wide vector across two registers.
// The equations, quadrature nodes and order of each sum stay the same.
// Individual floating-point operations can round differently.

// SIMD (single instruction, multiple data) applies one operation to
// several numbers held in positions called lanes. A v2d holds two
// doubles; a v4d holds four on AVX2 hosts. The lanes carry adjacent
// grid cells or pairs of real and imaginary complex coefficients;
// each loop below says which. SIMDe, a portable header library, maps
// the operations to the processor's vector instructions or to plain C.

struct fftlog_workspace_3pcf {
  int n; // length of the physical grid on each axis
  int padded; // FFT length: n plus the zero padding on both ends
  int padding; // zero cells on one end of one axis
  int max_order; // largest Bessel order with a precomputed kernel row
  int workers; // number of independent worker slices
  size_t input_stride; // doubles per worker slice, rounded to 64 bytes
  size_t real_stride; // padded doubles per worker, rounded to 64 bytes
  size_t complex_stride; // coefficients per worker, rounded to 64 bytes
  double* input; // [worker,n,n] caller-filled f; also the inverse output
  double* real; // [worker,padded,padded], real FFT scratch
  fftw_complex* forward; // [worker,padded,padded/2+1], forward modes
  fftw_complex* scratch; // inverse coefficients, same shape, overwritten
  double* bias; // [2,n] axis-major ell^(1/2-nu): divides both tilts out
  double* output; // [2,n] axis-major theta^(1/2-nu): restores the tilts
  fftw_complex* kernel; // axis 0: [order,padded], all signed row
                        // frequencies; axis 1, following at offset
                        // (max_order+1)*padded: [order,padded/2+1],
                        // nonnegative frequencies
  fftw_plan forward_plan; // one real-to-complex recipe for all workers
  fftw_plan inverse_plan; // one complex-to-real recipe for all workers
  size_t selected_count; // kept output cells; 0 keeps the whole grid
  size_t* selected_offsets; // [selected_count], cells in the inverse FFT
  double* selected_first; // [selected_count], first-axis output factor
  double* selected_second; // [selected_count], second-axis output factor
};


// ---------------------------------------------------------------------------
// Smooth window for one Fourier coefficient of the forward transform.
//
// The FFT treats the tilted input as periodic in ln(ell), so any
// mismatch between the two ends of the finite grid acts like a sharp
// feature. Sharp features live in the highest log-frequencies; at full
// weight those coefficients spread oscillatory artifacts (ringing)
// across the output.
//
// Tapering suppresses the highest-frequency coefficients smoothly:
// coefficients below the taper region pass unchanged, and the window
// rolls off to zero at the Nyquist frequency. The shape is the
// smoothing window of FAST-PT (the fast perturbation-theory code of
// McEwen, Fang, Hirata & Blazek, arXiv:1603.04826),
//
//   W(x) = x - sin(2*pi*x)/(2*pi),
//
// with x rising from 0 at the Nyquist frequency to 1 at the inner edge
// of the taper region; W joins both ends with zero slope. width sets
// the tapered fraction of the half spectrum. enabled=0 returns one for
// every frequency, the untapered window of upstream fastnc. The des_3pcf
// likelihood uses it, and comparison runs reproduce fastnc's coefficients.
// ---------------------------------------------------------------------------
static double taper_fftlog_3pcf(
  const int frequency, // signed or nonnegative discrete frequency
  const int length, // even transform length
  const int enabled, // zero keeps the untapered upstream window
  const double width // fraction of the half-spectrum to taper
)
{
  if (!enabled) {
    return 1.0;
  }

  const int cutoff = (int)floor(width*length*0.5);
  const int absolute = abs(frequency);
  const int edge = length/2;
  if (0 == cutoff || absolute <= edge-cutoff) {
    return 1.0;
  }
  if (1 == cutoff) {
    // A one-cell taper region has no interior to roll off across, so
    // only the Nyquist coefficient itself turns off.
    return 0.0;
  }

  // x measures how far this frequency sits from the Nyquist end of the
  // taper region, as a fraction of the region's width.
  const double fraction = (double)(edge-absolute)/(cutoff-1);
  const double two_pi = 2.0*M_PI;
  return fraction-sin(two_pi*fraction)/two_pi;
}


// ---------------------------------------------------------------------------
// One kernel table entry: the analytic Bessel integral of one Fourier mode.
//
// PHYSICAL DERIVATION & LOGIC FLOW
//
// After the forward FFT, each Fourier mode of the tilted input is a
// pure power law in one Fourier variable, ell^(nu-1/2+i*eta). Here nu
// is this axis's FFTLog bias (the real power-law tilt divided out of
// the integrand), and eta is the logarithmic Fourier frequency, the
// mode's rate of oscillation in ln(ell).
//
// Write the full power as s = nu - 1/2 + i*eta. Projecting one such
// mode on a cylindrical Bessel function J_n reduces, after
// substituting x = ell*theta, to a Mellin transform with the closed
// form
//
//   integral_0^inf dx x^(s-1) J_n(x)
//       = 2^(s-1) Gamma((n+s)/2) / Gamma((n+2-s)/2),
//
// the standard result that the 2D-FFTLog covariance paper of Fang,
// Eifler & Krause (arXiv:2004.04833) applies in this same role.
//
// Code conventions for this formula:
//
//   - The code works with exponent = nu + i*eta = s + 1/2 and multiplies
//     by 2^exponent rather than 2^(s-1), so every entry carries an extra
//     factor of 2^(3/2). fftlog_inverse_3pcf divides both axes' extra
//     factors out again, following fastnc's normalization split.
//   - Both Gamma factors come from gsl_sf_lngamma_complex_e as log
//     magnitude plus phase, so their ratio never overflows at large
//     order.
//   - The phase -eta*phase_origin aligns the mode with the output grid:
//     phase_origin equals log(ell_min*theta_min) on the padded grid, so
//     the inverse FFT lands exactly on the radii theta = xy/reversed(ell).
//
// Radial bin averaging. With dlnt > 0 each output radius theta names
// the lower edge of a logarithmic bin of width dlnt, and the caller
// wants the average of the prediction over that bin rather than the
// value at its edge. One Fourier mode varies across the bin as the
// power law theta^(-s). Averaging with the polar area measure
// theta dtheta = theta^2 dln(theta) gives
//
//   <theta^(-s)> = theta^(-s) * S(2-s, dlnt) / S(2, dlnt),
//   S(z, w) = (exp(z*w) - 1) / z,
//
// because the measure adds two powers of theta to the numerator and
// to the normalizing bin area alike. In the code slope = 2 - s =
// 2.5 - exponent, expm1_complex (basics.c) builds the numerator of S
// without cancellation, and denominator holds S(2, dlnt) =
// expm1(2.0*dlnt)/2.0.
//
// Parameters name one Bessel order, one axis bias, one frequency and
// the shared phase origin and bin width; fftlog_create_3pcf calls
// this for every (order, frequency) pair once per workspace. Returns
// the complex kernel value and aborts on a nonfinite result.
// ---------------------------------------------------------------------------
static double complex kernel_fftlog_3pcf(
  const int order, // cylindrical Bessel order, nonnegative
  const double nu, // real bias of this axis
  const double eta, // logarithmic Fourier frequency
  const double phase_origin, // log(ell_min*theta_min)
  const double dlnt // logarithmic bin width, zero for point values
)
{
  const double complex exponent = nu+I*eta;
  gsl_sf_result numerator_log;
  gsl_sf_result numerator_phase;
  gsl_sf_result denominator_log;
  gsl_sf_result denominator_phase;

  const int status1 = gsl_sf_lngamma_complex_e((order-0.5+nu)*0.5,
      eta*0.5, &numerator_log, &numerator_phase);
  const int status2 = gsl_sf_lngamma_complex_e((order+2.5-nu)*0.5,
      -eta*0.5, &denominator_log, &denominator_phase);

  if (!(GSL_SUCCESS == status1
        && GSL_SUCCESS == status2)) {
    log_fatal("fftlog_3pcf: complex gamma evaluation failed");
    exit(1);
  }

  const double complex logarithm = exponent*log(2.0)
      +numerator_log.val-denominator_log.val
      +I*(numerator_phase.val-denominator_phase.val-eta*phase_origin);
  double complex value = cexp(logarithm);

  if (dlnt > 0.0) {
    // Multiply the bin-average factor S(2-s,dlnt)/S(2,dlnt) derived in
    // the header; slope holds 2 - s written through exponent = s + 1/2.
    const double complex slope = 2.5-exponent;
    const double denominator = expm1(2.0*dlnt)*0.5;
    value *= expm1_complex(slope*dlnt)/(slope*denominator);
  }

  if (!(isfinite(creal(value))
        && isfinite(cimag(value)))) {
    log_fatal("fftlog_3pcf: nonfinite Mellin kernel");
    exit(1);
  }

  return value;
}


// ---------------------------------------------------------------------------
// Build one immutable FFTLog workspace: grids, kernel tables and FFTW plans.
//
// The constructor runs five stages, marked by banners below:
// validation, strides and allocation, bias tables, kernel tables, and
// FFTW plans. After it returns, the numerical entry points read the
// workspace without changing it, so many workers can share one
// workspace through their private slices.
//
// Inputs are described per parameter below; the section head explains
// the role each one plays in the transform. Returns the workspace;
// every failure aborts with a message rather than returning NULL.
//
// Ownership: the workspace copies all geometry, and
// fftlog_destroy_3pcf frees everything it allocated.
// Thread safety: creation must stay serial, because FFTW planning
// mutates the global planner state. A call from inside an OpenMP
// parallel region stops the process.
// ---------------------------------------------------------------------------
fftlog_workspace_3pcf* fftlog_create_3pcf(
  const int n, // original Fourier length
  const double* ell, // positive log-spaced Fourier grid
  const int max_order, // highest needed Bessel order
  const int workers, // private scratch count
  const double nu1, // first bias
  const double nu2, // second bias
  const double xy, // real/Fourier grid phase
  const double dlnt, // radial averaging width
  const int padding, // zero cells at each end
  const int window, // apply coefficient taper
  const double window_width // taper fraction
)
{
  #ifdef _OPENMP
  if (omp_in_parallel()) {
    log_fatal("fftlog_3pcf: FFTW planning requires serial execution");
    exit(1);
  }
  #endif
  // --- 1. VALIDATION ---
  // Reject any geometry the tables below cannot represent. The biases
  // must lie strictly inside (0.5, 2.5): at nu = 0.5 the kernel's
  // numerator Gamma factor hits its pole for Bessel order zero at zero
  // frequency, and at nu = 2.5 the zero-frequency bin-average divisor
  // slope = 2.5 - nu reaches zero. Inside the open interval every
  // kernel entry stays finite. The grid must be positive and uniformly
  // log-spaced, because the common step enters every kernel phase.
  if (!(n >= 2
        && 0 == n%2
        && NULL != ell
        && max_order >= 0
        && max_order < INT_MAX-1
        && workers > 0
        && padding >= 0
        && padding <= (INT_MAX-n)/2)) {
    log_fatal("fftlog_3pcf: invalid dimensions or padding");
    exit(1);
  }
  if (!(isfinite(nu1)
        && nu1 > 0.5
        && nu1 < 2.5
        && isfinite(nu2)
        && nu2 > 0.5
        && nu2 < 2.5
        && isfinite(xy)
        && xy > 0.0
        && isfinite(dlnt)
        && dlnt >= 0.0
        && isfinite(window_width)
        && window_width >= 0.0
        && window_width <= 1.0
        && (0 == window || 1 == window))) {
    log_fatal("fftlog_3pcf: invalid bias, bin width, phase or window");
    exit(1);
  }
  for (int index=0; index<n; index++) {
    if (!(isfinite(ell[index])
          && ell[index] > 0.0)) {
      log_fatal("fftlog_3pcf: ell must be positive and finite");
      exit(1);
    }
  }

  const double step = log(ell[1]/ell[0]);
  if (!(isfinite(step)
        && step > 0.0)) {
    log_fatal("fftlog_3pcf: ell must increase");
    exit(1);
  }

  // The tolerance 1.0e-10*step accepts grids a caller built by
  // exponentiating a uniform array, whose spacing wobbles at roundoff
  // level; a genuinely nonuniform grid still fails by a wide margin.
  for (int index=1; index<n; index++) {
    const double actual = log(ell[index]/ell[index-1]);
    if (!(fabs(actual-step) <= 1.0e-10*step)) {
      log_fatal("fftlog_3pcf: ell must be uniformly spaced in logarithm");
      exit(1);
    }
  }

  // --- 2. STRIDES AND ALLOCATION ---
  // Round each worker's slice up to a whole number of 64-byte cache
  // lines (8 doubles, or 4 of the 16-byte fftw_complex values), so
  // the slices of different workers never share a cache line. The
  // overflow checks run before any multiplication that could wrap.
  fftlog_workspace_3pcf* work = calloc1d_generic(1, sizeof(*work));

  work->n = n;
  work->padded = n+2*padding;
  work->padding = padding;
  work->max_order = max_order;
  work->workers = workers;
  const size_t nfft = work->padded;
  const size_t nfrequency = nfft/2+1;
  if (!(nfft <= SIZE_MAX/nfft/sizeof(double))) {
    log_fatal("fftlog_3pcf: FFT array size overflow");
    exit(1);
  }

  work->input_stride = (((size_t)n*n+7)/8)*8;
  work->real_stride = ((nfft*nfft+7)/8)*8;
  work->complex_stride = ((nfft*nfrequency+3)/4)*4;
  if (!((size_t)workers <= SIZE_MAX/sizeof(double)/work->real_stride
        && (size_t)workers <= SIZE_MAX/sizeof(fftw_complex)
            /work->complex_stride
        && (size_t)(max_order+1)
            <= SIZE_MAX/sizeof(fftw_complex)/(nfft+nfrequency))) {
    log_fatal("fftlog_3pcf: worker or Mellin table size overflow");
    exit(1);
  }

  // FFTW's allocator returns memory aligned for its vector code. All
  // numeric blocks are flat, with an explicitly rounded worker stride,
  // so no hidden row-pointer padding exists anywhere in the workspace.
  work->input = fftw_malloc(sizeof(double)*work->input_stride*workers);
  work->real = fftw_malloc(sizeof(double)*work->real_stride*workers);
  work->forward = fftw_malloc(
      sizeof(fftw_complex)*work->complex_stride*workers);
  work->scratch = fftw_malloc(
      sizeof(fftw_complex)*work->complex_stride*workers);
  work->bias = fftw_malloc(sizeof(double)*2*n);
  work->output = fftw_malloc(sizeof(double)*2*n);
  work->kernel = fftw_malloc(
      sizeof(fftw_complex)*((size_t)(max_order+1)*(nfft+nfrequency)));
  if (!(work->input
        && work->real
        && work->forward
        && work->scratch
        && work->bias
        && work->output
        && work->kernel)) {
    log_fatal("fftlog_3pcf: allocation failed");
    exit(1);
  }

  // FFTW's new-array execution requires the same alignment class as
  // each array used to create the plan. The rounded strides are intended
  // to preserve it; check the actual addresses so another allocator or
  // vector-width build cannot silently violate that requirement. Each
  // plan compares its own input/output slices with its own first slice.
  const int real_alignment = fftw_alignment_of(work->real);
  const int forward_alignment = fftw_alignment_of((double*)work->forward);
  const int scratch_alignment = fftw_alignment_of((double*)work->scratch);
  for (int worker=1; worker<workers; worker++) {
    const size_t real_offset = (size_t)worker*work->real_stride;
    const size_t complex_offset = (size_t)worker*work->complex_stride;
    if (!(fftw_alignment_of(work->real+real_offset) == real_alignment
          && fftw_alignment_of((double*)(work->forward+complex_offset))
              == forward_alignment
          && fftw_alignment_of((double*)(work->scratch+complex_offset))
              == scratch_alignment)) {
      log_fatal("fftlog_3pcf: worker arrays have incompatible FFTW alignment");
      exit(1);
    }
  }

  // --- 3. BIAS TABLES ---
  // The bias rows divide the power-law tilt out of the input (section
  // head, step 1) and the output rows restore the matching powers
  // theta^(1/2-nu) on the output radii; axis 0 lives at offset 0 and
  // axis 1 at offset n of each table. Output node index points at
  // the reflected Fourier grid: node i carries theta = xy/ell[n-1-i].
  for (int index=0; index<n; index++) {
    work->bias[index] = pow(ell[index], 0.5-nu1);
    work->bias[n+index] = pow(ell[index], 0.5-nu2);
    const double theta = xy/ell[n-1-index];
    work->output[index] = pow(theta, 0.5-nu1);
    work->output[n+index] = pow(theta, 0.5-nu2);

    // A power of an extreme ell or theta can overflow to infinity, which
    // would corrupt every transform that reads the row; a nonfinite
    // tilt stops the build here.
    if (!(isfinite(work->bias[index])
          && isfinite(work->bias[n+index])
          && isfinite(work->output[index])
          && isfinite(work->output[n+index]))) {
      log_fatal("fftlog_3pcf: bias or output tilt overflows");
      exit(1);
    }
  }

  // --- 4. KERNEL TABLES ---
  // Tabulate the analytic Bessel integral of every Fourier mode, for
  // every order up to max_order, in one table with two blocks:
  //
  //   - axis 0 block: the first axis, whose rows carry all signed
  //     frequencies;
  //   - axis 1 block, at offset axis1: the second axis, which the r2c
  //     layout keeps at nonnegative frequencies only.
  //
  // frequency_step is the spacing of the discrete logarithmic
  // frequencies, 2*pi over the periodic length nfft*step, and origin
  // is the phase anchor log(ell_min*theta_min) of the padded grid.
  const double origin = log(xy)-(nfft-1)*step;
  const double frequency_step = 2.0*M_PI/(nfft*step);
  const size_t axis1 = (size_t)(max_order+1)*nfft;

  for (int order=0; order<=max_order; order++) {
    for (int index=0; index<work->padded; index++) {
      // Rows above padded/2 hold negative frequencies; the Nyquist row
      // itself takes the positive sign (section head).
      const int frequency = index <= work->padded/2
          ? index : index-work->padded;
      const double taper = taper_fftlog_3pcf(
          frequency, work->padded, window, window_width);
      const double eta = frequency*frequency_step;
      const size_t target = (size_t)order*nfft+index;
      if (order < 2) {
        work->kernel[target] = taper
            *kernel_fftlog_3pcf(order, nu1, eta, origin, dlnt);
      } else {
        // The recurrence Gamma(a+1) = a*Gamma(a), applied once in the
        // numerator and once in the denominator of the Mellin form,
        // advances the Bessel order by two:
        //
        //   K(n)/K(n-2) = (n-2+s)/(n-s), with s = exponent - 1/2.
        //
        // The phase, bin-average and taper factors do not depend on
        // the order and ride along unchanged from each parity's seed
        // (order 0 for even orders, order 1 for odd ones), so each
        // parity needs only one direct GSL evaluation.
        const double complex exponent = nu1+I*eta;
        work->kernel[target] =
            work->kernel[(size_t)(order-2)*nfft+index]
            *(order-2.5+exponent)/(order+0.5-exponent);
      }
    }

    for (size_t index=0; index<nfrequency; index++) {
      const double taper = taper_fftlog_3pcf(
          (int)index, work->padded, window, window_width);
      const double eta = index*frequency_step;
      const size_t target = axis1+(size_t)order*nfrequency+index;
      if (nu1 == nu2) {
        // Equal biases make the two axes' kernels identical, so the
        // nonnegative frequencies copy the first axis's finished
        // values. The two axis blocks stay flat inside one table.
        work->kernel[target] = work->kernel[(size_t)order*nfft+index];
      } else if (order < 2) {
        work->kernel[target] = taper
            *kernel_fftlog_3pcf(order, nu2, eta, origin, dlnt);
      } else {
        // The same order-advancing recurrence as above, with the
        // second axis's bias in the exponent.
        const double complex exponent = nu2+I*eta;
        work->kernel[target] =
            work->kernel[axis1+(size_t)(order-2)*nfrequency+index]
            *(order-2.5+exponent)/(order+0.5-exponent);
      }
    }
  }

  // --- 5. FFTW PLANS ---
  // FFTW_ESTIMATE picks a reasonable recipe without the measurement
  // run that would overwrite the arrays. The execute calls later reuse
  // each recipe on matching aligned worker arrays through the
  // new-array interface.
  work->forward_plan = fftw_plan_dft_r2c_2d(work->padded, work->padded,
      work->real, work->forward, FFTW_ESTIMATE);
  work->inverse_plan = fftw_plan_dft_c2r_2d(work->padded, work->padded,
      work->scratch, work->real, FFTW_ESTIMATE);
  if (!(NULL != work->forward_plan
        && NULL != work->inverse_plan)) {
    log_fatal("fftlog_3pcf: FFTW planning failed");
    exit(1);
  }

  return work;
}


// Free every plan, table and slice of one workspace. NULL is a no-op,
// so error paths can call this unconditionally. Plan destruction must
// stay serial, like creation; a call inside an OpenMP parallel region
// stops the process.
void fftlog_destroy_3pcf(
  fftlog_workspace_3pcf* work // owning workspace
)
{
  if (NULL == work) {
    return;
  }
  #ifdef _OPENMP
  if (omp_in_parallel()) {
    log_fatal("fftlog_3pcf: FFTW destruction requires serial execution");
    exit(1);
  }
  #endif

  fftw_destroy_plan(work->forward_plan);
  fftw_destroy_plan(work->inverse_plan);

  fftw_free(work->input);
  fftw_free(work->real);
  fftw_free(work->forward);
  fftw_free(work->scratch);
  fftw_free(work->bias);
  fftw_free(work->output);
  fftw_free(work->kernel);
  fftw_free(work->selected_offsets);
  fftw_free(work->selected_first);
  fftw_free(work->selected_second);

  free(work);
}


// ---------------------------------------------------------------------------
// Keep only the radial nodes a measurement uses, once per workspace.
//
// The caller lists increasing positions on the output grid
// theta = xy/reversed(ell). For every pair of kept positions this
// stores the flat cell offset inside the padded inverse grid and the
// two tilt-restoring output factors, so each later inverse call can
// finish a compact [ntheta,ntheta] block instead of the full grid.
// Call before any forward or inverse execution; a second call aborts,
// because transforms in flight would read a changing table.
// ---------------------------------------------------------------------------
void fftlog_select_3pcf(
  fftlog_workspace_3pcf* work, // owning workspace, before any execution
  const int ntheta, // number of kept radial samples
  const int* indices // positions on xy/reversed(ell)
)
{
  if (!(NULL != work
        && ntheta > 0
        && ntheta <= work->n
        && NULL != indices
        && 0 == work->selected_count)) {
    log_fatal("fftlog_3pcf: invalid or repeated FFT output selection");
    exit(1);
  }
  for (int index=0; index<ntheta; index++) {
    if (!(indices[index] >= 0
          && indices[index] < work->n
          && (0 == index || indices[index] > indices[index-1]))) {
      log_fatal("fftlog_3pcf: FFT output indices must increase within the "
        "original grid");
      exit(1);
    }
  }

  work->selected_count = (size_t)ntheta*ntheta;
  if (!(work->selected_count <= SIZE_MAX/sizeof(double))) {
    log_fatal("fftlog_3pcf: allocation size overflow");
    exit(1);
  }

  work->selected_offsets =
      fftw_malloc(sizeof(size_t)*work->selected_count);
  work->selected_first = fftw_malloc(sizeof(double)*work->selected_count);
  work->selected_second = fftw_malloc(sizeof(double)*work->selected_count);
  if (!(work->selected_offsets
        && work->selected_first
        && work->selected_second)) {
    log_fatal("fftlog_3pcf: allocation failed");
    exit(1);
  }

  for (int first=0; first<ntheta; first++) {
    for (int second=0; second<ntheta; second++) {
      const size_t cell = (size_t)first*ntheta+second;
      work->selected_offsets[cell] =
          (size_t)(indices[first]+work->padding)*work->padded
          +indices[second]+work->padding;
      work->selected_first[cell] = work->output[indices[first]];
      work->selected_second[cell] =
          work->output[work->n+indices[second]];
    }
  }
}


// Return the start of one worker's private input slice. The caller
// fills it with f(ell1,ell2) in row-major [n,n] order before calling
// fftlog_forward_3pcf; after an inverse call the same memory holds
// that worker's finished output.
double* fftlog_input_3pcf(
  fftlog_workspace_3pcf* work, // owning workspace
  const int worker // requested private slice
)
{
  if (!(NULL != work
        && worker >= 0
        && worker < work->workers)) {
    log_fatal("fftlog_3pcf: worker exceeds allocated scratch");
    exit(1);
  }

  return work->input+(size_t)worker*work->input_stride;
}


// Run the forward FFT on a worker's already tilted physical grid.
//
// The preceding inverse overwrote the padded buffer. The physical grid
// is filled by the caller, so clear only its borders and alignment tail.
static void fftlog_forward_prepared_real_3pcf(
    fftlog_workspace_3pcf* work, const int worker
  )
{
  double* real = work->real+(size_t)worker*work->real_stride;
  fftw_complex* forward =
      work->forward+(size_t)worker*work->complex_stride;
  const int pad = work->padding;
  const int padded = work->padded;
  for (size_t index=0; index<(size_t)pad*padded; index++) {
    real[index] = 0.0;
  }
  if (pad > 0) {
    for (int first=0; first<work->n; first++) {
      double* row = real+(size_t)(first+pad)*padded;
      for (int second=0; second<pad; second++) {
        row[second] = 0.0;
        row[pad+work->n+second] = 0.0;
      }
    }
  }
  for (size_t index=(size_t)(work->n+pad)*padded;
       index<work->real_stride; index++) {
    real[index] = 0.0;
  }
  fftw_execute_dft_r2c(work->forward_plan, real, forward);
}

// ---------------------------------------------------------------------------
// Forward step: tilt the worker's grid and save its Fourier coefficients.
//
// The worker's input slice holds f(ell1,ell2). This function
// multiplies each cell by the bias factors ell1^(1/2-nu1) and
// ell2^(1/2-nu2) (the tilt division of step 1 in the section head),
// writes the result into the zero-padded real FFT buffer, and runs the
// real-to-complex FFT.
//
// The coefficients stay in the worker's forward slice, where
// fftlog_inverse_3pcf reads them once per Bessel-order pair, so the
// forward FFT runs once per filled grid rather than once per order
// pair.
//
// Thread safety: each worker touches only its own slices.
// ---------------------------------------------------------------------------
void fftlog_forward_3pcf(
  fftlog_workspace_3pcf* work, // workspace with an unweighted input grid
  const int worker // private slice
)
{
  const double* input = fftlog_input_3pcf(work, worker);
  double* real = work->real+(size_t)worker*work->real_stride;
  // scalar: for one row first and each column second,
  // pair second and second+1:
  //   real[first+padding][second+padding] =
  //       input[first][second]*bias[first]*bias[n+second];
  // and the same at second+1. The tilt division multiplies in because
  // the tables already hold the reciprocal powers ell^(1/2-nu). The
  // two column neighbors occupy the two SIMD lanes; the lanes never
  // interact, so vectorizing changes no arithmetic.
  for (int first=0; first<work->n; first++) {
    // Broadcast this row's factor ell1^(1/2-nu1) into both lanes.
    const v2d first_bias = simde_mm_set1_pd(work->bias[first]);
    // n is even (fftlog_create_3pcf enforces it), so column pairs
    // cover every row exactly and no scalar remainder is needed.
    for (int second=0; second<work->n; second+=2) {
      const size_t target =
          (size_t)(first+work->padding)*work->padded+second+work->padding;
      // Load f at columns second and second+1 of this row; loadu needs
      // two valid doubles but no vector-aligned address.
      const v2d values = simde_mm_loadu_pd(
          input+(size_t)first*work->n+second);
      // Multiply both cells by the shared row factor.
      const v2d first_product = simde_mm_mul_pd(values, first_bias);
      // Load the two column factors ell2^(1/2-nu2).
      const v2d second_bias = simde_mm_loadu_pd(
          work->bias+work->n+second);
      // Finish and store: mul
      // multiplies the row-weighted pair by the column factors, and
      // storeu writes lane 0 at target and lane 1 at target+1 inside
      // the padded FFT buffer.
      const v2d weighted = simde_mm_mul_pd(first_product, second_bias);
      // Place both weighted inputs in adjacent cells of the padded FFT row.
      simde_mm_storeu_pd(real+target, weighted);
    }
  }

  fftlog_forward_prepared_real_3pcf(work, worker);
}


// ---------------------------------------------------------------------------
// Inverse step: combine the saved coefficients with two Bessel kernels
// and transform back to the radial grid.
//
// For one pair of Bessel orders the projection integral is the double
// sum, over all Fourier modes, of coefficient times first-axis kernel
// times second-axis kernel. Evaluating that sum on every radial pair is
// itself a Fourier transform, which one complex-to-real FFT performs.
//
//   - The loop below builds the combined coefficients.
//   - The FFT reassembles the grid.
//   - The output stage applies the normalization and the theta^(1/2-nu)
//     factors that restore the tilt divided out on input.
//
// Sign convention. The wanted mode sum carries the opposite
// complex-exponential sign from FFTW's backward transform. Its value is
// real, because every negative frequency contributes the complex
// conjugate of its positive partner. Conjugating each combined
// coefficient therefore flips the sign convention and leaves that real
// value unchanged, and the plain c2r transform produces the wanted sum.
// fastnc builds its inverse coefficients the same way.
//
// That pairing covers interior frequencies only. On the stored last
// axis the m = 0 and m = N/2 (Nyquist) entries have no stored partner,
// and with the taper off (window=0, both the fastnc-comparison setting
// and the des_3pcf production setting, window: false in its yaml) the
// combined coefficients need not be Hermitian there. The code then
// relies on FFTW's multidimensional complex-to-real transform using
// only the real part of those self-conjugate entries. The FFTW manual
// does not specify c2r output for non-Hermitian input, so re-verify
// this behavior after an FFTW upgrade or an FFT-backend change; the
// transpose_radial_mode_3pcf header names the project test that
// exercises it. The tapered window zeroes the Nyquist coefficient and
// does not depend on this behavior.
//
// Returns the worker's private output: [n,n], or [ntheta,ntheta] after
// fftlog_select_3pcf. The next inverse on this worker overwrites it;
// the forward coefficients survive for further order pairs.
// Thread safety: workers share only the immutable kernel tables.
// ---------------------------------------------------------------------------
// Keep the separate products and additions explicit even on FMA-capable
// hosts: contracting them would change cancellation-sensitive roundoff.
// GCC applies fp-contract=off to this whole inverse transform. Unlike
// a small product evaluated at each frequency, the transform can remain
// a separate function even if its caller uses different compiler options.
#if defined(SIMDE_X86_AVX2_NATIVE) && defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("fp-contract=off")))
#endif
const double* fftlog_inverse_3pcf(
  fftlog_workspace_3pcf* work, // workspace with saved forward coefficients
  const int worker, // private slice
  const int order1, // first cylindrical Bessel order
  const int order2 // second cylindrical Bessel order
)
{
#if defined(SIMDE_X86_AVX2_NATIVE) && defined(__clang__)
  #pragma clang fp contract(off)
#endif
  double* output = fftlog_input_3pcf(work, worker);

  if (!(order1 >= 0
        && order1 <= work->max_order
        && order2 >= 0
        && order2 <= work->max_order)) {
    log_fatal("fftlog_3pcf: Bessel order exceeds prepared kernels");
    exit(1);
  }

  const size_t nfrequency = (size_t)work->padded/2+1;
  const size_t axis1 = (size_t)(work->max_order+1)*work->padded;
  const fftw_complex* forward =
      work->forward+(size_t)worker*work->complex_stride;
  fftw_complex* scratch =
      work->scratch+(size_t)worker*work->complex_stride;
  double* real = work->real+(size_t)worker*work->real_stride;

  // Scalar meaning for each coefficient c = forward[index] and the
  // combined kernel k = (axis 0 kernel at the row frequency)*(axis 1
  // kernel at the column frequency):
  //
  //   a = creal(c); b = cimag(c);
  //   p = Re(K1)*Re(K2) - Im(K1)*Im(K2);
  //   q = Re(K1)*Im(K2) + Im(K1)*Re(K2);
  //   scratch.real = (a*p) + (b*(-q));
  //   scratch.imag = ((b*p) + (a*q))*(-1.0);
  //
  // Rows carry the signed first-axis frequencies, so axis 0 reads at
  // the row index directly; columns hold the nonnegative second-axis
  // frequencies of the r2c layout.
  //
  // Each consecutive pair of SIMD lanes holds one complex value in
  // fftw_complex order. Multiply the coefficient by the combined kernel
  // (p,q), then conjugate the result by negating its imaginary part.
  // scalar: scratch[first,second] = conj(c * (K1 * K2)).
#if defined(SIMDE_X86_AVX2_NATIVE)
  // Four lanes hold two complex coefficients [Re0, Im0, Re1, Im1].
  // set_pd lists lane 3 first. The first mask is [-0, +0, -0, +0]
  // from lane 0 to lane 3, so xor flips only the real-lane sign bits.
  // The second mask is [+0, -0, +0, -0] and flips imaginary signs.
  // Bitwise xor changes only sign bit 63, including for signed zero.
  const v4d imag_factor_sign = simde_mm256_set_pd(0.0, -0.0, 0.0, -0.0);
  const v4d conjugation_sign = simde_mm256_set_pd(-0.0, 0.0, -0.0, 0.0);
  const fftw_complex* column_kernel =
      work->kernel+axis1+(size_t)order2*nfrequency;
#endif
  for (int first=0; first<work->padded; first++) {
    const double complex row_kernel =
        work->kernel[(size_t)order1*work->padded+first];
    size_t second = 0;
#if defined(SIMDE_X86_AVX2_NATIVE)
    // Broadcast the first-axis kernel's real and imaginary parts.
    const v4d row_real = simde_mm256_set1_pd(creal(row_kernel));
    const v4d row_imag = simde_mm256_set1_pd(cimag(row_kernel));
    const size_t row = (size_t)first*nfrequency;
    // AVX2 main loop: four doubles hold two complex frequencies.
    // Each pair gets its own kernel product and forward coefficient.
    for (; second+1<nfrequency; second+=2) {
      // Read two complex column kernels from contiguous memory.
      const v4d column = simde_mm256_loadu_pd((const double*)(column_kernel+second));
      // 0x5 chooses the other lane within each 128-bit pair:
      // [Re0, Im0, Re1, Im1] -> [Im0, Re0, Im1, Re1].
      const v4d column_swapped = simde_mm256_permute_pd(column, 0x5);
      // First half of the complex product: [r1*r2, r1*i2, ...].
      const v4d kernel_first = simde_mm256_mul_pd(row_real, column);
      // Remaining half: [i1*i2, i1*r2, ...].
      const v4d kernel_second = simde_mm256_mul_pd(row_imag, column_swapped);
      // addsub(a, b) gives [a0-b0, a1+b1, a2-b2, a3+b3].
      // The even lanes are real and the odd lanes are imaginary.
      v4d factor = simde_mm256_addsub_pd(kernel_first, kernel_second);
      // A number is unordered with itself only if it is NaN.
      // Inf - Inf can produce NaN in the real-arithmetic product.
      // If any lane fails, recompute both pairs with C99 complex math.
      const v4d unordered = simde_mm256_cmp_pd(factor, factor, SIMDE_CMP_UNORD_Q);
      if (simde_mm256_movemask_pd(unordered)) {
        const double complex k0 = row_kernel*column_kernel[second];
        const double complex k1 = row_kernel*column_kernel[second+1];
        // Restore [Re0, Im0, Re1, Im1] after complex recovery.
        factor = simde_mm256_set_pd(cimag(k1), creal(k1), cimag(k0), creal(k0));
      }

      // Load two forward FFT complex coefficients.
      const v4d coefficient = simde_mm256_loadu_pd((const double*)(forward+row+second));
      // 0x5 swaps each complex pair:
      // [Re0, Im0, Re1, Im1] -> [Im0, Re0, Im1, Re1].
      const v4d swapped = simde_mm256_permute_pd(coefficient, 0x5);
      // 0x0 selects each pair's real lane twice:
      // [p0, q0, p1, q1] -> [p0, p0, p1, p1].
      const v4d real_factor = simde_mm256_permute_pd(factor, 0x0);
      // 0xF selects each pair's imaginary lane twice:
      // [p0, q0, p1, q1] -> [q0, q0, q1, q1].
      // xor then changes the real slots to [-q0, q0, -q1, q1].
      const v4d imag_factor = simde_mm256_xor_pd(
          simde_mm256_permute_pd(factor, 0xF), imag_factor_sign);
      // Form [Re(c)*Re(k), Im(c)*Re(k), ...].
      const v4d first_product = simde_mm256_mul_pd(coefficient, real_factor);
      // Form [-Im(c)*Im(k), Re(c)*Im(k), ...].
      const v4d second_product = simde_mm256_mul_pd(swapped, imag_factor);
      // Add the halves in the original complex multiplication order.
      const v4d product = simde_mm256_add_pd(first_product, second_product);
      // Conjugate after the addition. A sign bit flip preserves the
      // original sign of an exactly cancelling imaginary zero.
      const v4d conjugated = simde_mm256_xor_pd(product, conjugation_sign);
      // Store both completed inverse coefficients.
      simde_mm256_storeu_pd((double*)(scratch+row+second), conjugated);
    }
#endif
    // On 128-bit hosts this loop covers every frequency. On AVX2
    // it handles one last complex value if nfrequency is odd.
    for (; second<nfrequency; second++) {
      const size_t index = (size_t)first*nfrequency+second;
      const double complex factor = row_kernel
          *work->kernel[axis1+(size_t)order2*nfrequency+second];

      // Load c: lane 0 takes its real part, lane 1 its imaginary part.
      const v2d coefficient = simde_mm_loadu_pd((const double*)(forward+index));
      // Exchange the lanes: the shuffle immediate 1 picks element 1
      // for lane 0 and element 0 for lane 1, giving [Im c, Re c].
      const v2d swapped = simde_mm_shuffle_pd(coefficient, coefficient, 1);
      // Broadcast the real part of k to both lanes.
      const v2d real_factor = simde_mm_set1_pd(creal(factor));
      // set_pd lists lanes high first: lane 1 (the imaginary slot)
      // receives +Im k and lane 0 (the real slot) receives -Im k.
      const v2d imag_factor = simde_mm_set_pd(
          cimag(factor), -cimag(factor));
      // Multiply c by Re k in both lanes: [Re c*Re k, Im c*Re k].
      const v2d first_product = simde_mm_mul_pd(coefficient, real_factor);
      // Multiply the swapped lanes by the signed Im k, giving
      // [-Im c*Im k, +Re c*Im k].
      const v2d second_product = simde_mm_mul_pd(swapped, imag_factor);
      // Add the two halves: product = [Re(c*k), Im(c*k)].
      const v2d product = simde_mm_add_pd(first_product, second_product);
      // Conjugate: set_pd places
      // -1 in lane 1 and +1 in lane 0, and mul then flips the sign of
      // the imaginary lane only.
      const v2d conjugation = simde_mm_set_pd(-1.0, 1.0);
      // Change only the imaginary sign of this complex product.
      const v2d conjugated = simde_mm_mul_pd(product, conjugation);
      // Store [Re, Im] of the finished inverse coefficient.
      simde_mm_storeu_pd((double*)(scratch+index), conjugated);
    }
  }

  fftw_execute_dft_c2r(work->inverse_plan, scratch, real);

  // Undo the two conventions the pipeline carried. FFTW scales neither
  // direction, so the forward and inverse transforms together multiply
  // every value by the cell count padded*padded. Each axis kernel also
  // carries a factor 2^(3/2) beyond the analytic Mellin integral (see
  // kernel_fftlog_3pcf), and the two axes contribute
  // 2^(3/2)*2^(3/2) = 8.
  const double normalization = 1.0/(8.0*work->padded*work->padded);

  if (work->selected_count > 0) {
    // A finite triangle measurement keeps only ntheta of the n radial
    // nodes per axis, so most cells of the padded inverse grid go
    // unread. This loop normalizes and tilt-restores just the kept
    // cells, through the offsets fftlog_select_3pcf stored, instead of
    // finishing a full n*n grid after every inverse.
    //
    // scalar: for each kept cell,
    //   output[cell] = normalization*real[selected_offsets[cell]]
    //       *selected_first[cell]*selected_second[cell];
    // Each SIMD lane carries one kept cell. The offsets jump around
    // the padded grid, so the two grid values arrive through two
    // scalar indexed loads rather than an architecture-specific
    // gather; the factor arrays are contiguous and load as pairs. The
    // multiplication order matches the full-grid route below, so both
    // routes round identically.
    const v2d factor = simde_mm_set1_pd(normalization);
    size_t cell = 0;
    for (; cell+1<work->selected_count; cell+=2) {
      // set_pd lists lanes high first: lane 1 takes the value of
      // cell+1 and lane 0 the value of cell.
      const v2d values = simde_mm_set_pd(
          real[work->selected_offsets[cell+1]],
          real[work->selected_offsets[cell]]);
      // Scale both cells by the shared normalization.
      const v2d normalized = simde_mm_mul_pd(factor, values);
      // Multiply in the first-axis factors theta1^(1/2-nu1); the
      // loadu reads the contiguous pair at cell and cell+1.
      const v2d first_factor = simde_mm_loadu_pd(
          work->selected_first+cell);
      // Apply the first radial tilt to each kept cell.
      const v2d first = simde_mm_mul_pd(normalized, first_factor);
      // Multiply in the second-axis factors theta2^(1/2-nu2), loaded alike.
      const v2d second_factor = simde_mm_loadu_pd(
          work->selected_second+cell);
      // Apply the second radial tilt after the first.
      const v2d second = simde_mm_mul_pd(first, second_factor);
      // Store the finished pair into the worker's compact output.
      simde_mm_storeu_pd(output+cell, second);
    }
    // The pair loop stops one short when the kept-cell count is odd
    // (ntheta*ntheta is odd exactly when ntheta is), and this scalar
    // tail finishes the single remaining cell.
    for (; cell<work->selected_count; cell++) {
      output[cell] = normalization*real[work->selected_offsets[cell]]
          *work->selected_first[cell]*work->selected_second[cell];
    }
    return output;
  }

  // Full-grid output: normalize every cell of the physical n*n block
  // and restore the theta^(1/2-nu) powers on both axes, reading from
  // the padded inverse grid and writing the compact worker output.
  // scalar: output[first,second] =
  //   normalization*real[source]*output[first]*output[n+second].
  // The lanes hold two adjacent second-axis cells; n is even, so the
  // pairs cover each row exactly with no remainder.
  for (int first=0; first<work->n; first++) {
    // Broadcast the normalization into both lanes.
    const v2d factor = simde_mm_set1_pd(normalization);
    // Broadcast this row's factor theta1^(1/2-nu1).
    const v2d first_factor = simde_mm_set1_pd(work->output[first]);
    for (int second=0; second<work->n; second+=2) {
      const size_t source =
          (size_t)(first+work->padding)*work->padded+second+work->padding;
      // Normalize: loadu reads the
      // two adjacent inverse-FFT values at source and source+1, and
      // mul scales both by the normalization.
      const v2d values = simde_mm_loadu_pd(real+source);
      // Normalize the two adjacent inverse-FFT values.
      const v2d normalized = simde_mm_mul_pd(factor, values);
      // Multiply both cells by the shared row factor.
      const v2d first_product = simde_mm_mul_pd(normalized, first_factor);
      // Load the two column factors theta2^(1/2-nu2).
      const v2d second_factor = simde_mm_loadu_pd(
          work->output+work->n+second);
      // Finish and store: mul applies the column
      // factors, and storeu writes the pair into the compact [n,n]
      // output at (first, second) and (first, second+1).
      const v2d weighted = simde_mm_mul_pd(
          first_product, second_factor);
      // Store the two restored radial cells in their row order.
      simde_mm_storeu_pd(output+(size_t)first*work->n+second,
          weighted);
    }
  }

  return output;
}



// ============================================================================
// [SECTION] ANGULAR COUPLING G_ML(PSI)
// ============================================================================
//
// Source: fastnc/coupling.py at the revision of the file head. The
// fastnc method paper (arXiv:2407.01798) introduces this coupling
// function for the multipole evaluation of the shear three-point
// correlation. fastnc integrates the opening angle numerically for
// every table entry; this section evaluates the same integral through
// a finite Fourier sum.
//
// PHYSICAL DERIVATION & LOGIC FLOW
//
// The target is the angular coupling function of the multipole transform,
//
//   G_ML(psi) = 4*pi integral_0^pi P_L(cos delta)
//                        cos(2 beta_bar + M delta) d delta,
//
// with
//
//   L      the Legendre degree that pairs with the bispectrum
//          multipoles b_L
//   M      the nonnegative Fourier order of the real-space natural
//          shear components
//   psi    the opening angle arctan(ell2/ell1) in [0, pi/2]: an angle
//          that encodes the ratio of the two multipole legs
//   delta  the integration variable, the angle between the two legs
//
// beta_bar is the triangle's shear-rotation phase. Write t = tan(psi)
// and z = exp(i delta). Drawing leg one along the x axis and leg two at
// angle delta gives the resultant ell1 + ell2*z; swapping the two leg
// lengths gives ell2 + ell1*z. Both vectors have the same length, so
// their ratio is a pure phase, and that phase defines beta_bar:
//
//   exp(2i beta_bar) = (ell2 + ell1*z)/(ell1 + ell2*z)
//                    = (t + z)/(1 + t*z).
//
// Geometrically beta_bar is the angle between the resultant of the two
// legs and the bisector of the legs; it vanishes for equal legs (t=1),
// where the ratio above is exactly one. The pinned fastnc source
// computes the same normalized sine/cosine pair in utils.sincos2angbar
// and calls it only "the triangle phase factor"; the geometric reading
// here follows from the formula itself.
//
// The finite sum replaces the numerical integral in three steps.
//
//   1. Expand the phase in powers of z. For t < 1,
//        (t + z)/(1 + t*z) = t + (1 - t*t) sum_n>=1 (-t)^(n-1) z^n.
//      For t > 1 the same series holds with q = 1/t in place of t and
//      z^-n in place of z^n.
//   2. Expand the Legendre polynomial as a finite Fourier series,
//      P_L(cos delta) = sum_|n|<=L c_Ln z^n, with real coefficients
//      that satisfy c_L,-n = c_Ln.
//   3. Multiply the two series by z^M and keep the constant Fourier
//      coefficient: the integrand is even in delta, so the real
//      integral on [0,pi] equals pi times that coefficient. P_L
//      contributes only |n| <= L, so finitely many terms survive even
//      though the phase alone has infinitely many harmonics. At t = 1
//      the phase is one away from the single endpoint delta = pi, and
//      G_ML = 4*pi*pi*c_LM.
//
// Cache invalidation:
// None here. The transform plan stores the resulting geometry table,
// and legendre_coupling_3pcf frees its temporary Legendre table before
// returning.


// ---------------------------------------------------------------------------
// Read one Fourier coefficient c_Ln of the Legendre polynomial
// P_L(cos delta) = sum_n c_Ln exp(i n delta). The coefficients are real
// and even in the harmonic, c_L,-n = c_Ln, so the table stores only
// n >= 0 and this reader folds a negative request onto its mirror. A
// harmonic beyond the degree carries no power in P_L and reads as zero,
// which lets the series code request any index without bounds checks.
//
// Parameters:
//   coefficients - c_Ln for n = 0..degree at one fixed degree L
//   degree - the Legendre degree L, the largest nonzero harmonic
//   harmonic - the requested harmonic n, of either sign
//
// Returns:
//   c_L|n|, or zero when |n| exceeds the degree.
// ---------------------------------------------------------------------------
static double coefficient_3pcf(
  const double* coefficients, // c_Ln for n = 0..degree, one fixed L
  const int degree, // Legendre degree L, the largest nonzero harmonic
  const int harmonic // requested harmonic n, of either sign
)
{
  const int absolute = abs(harmonic);
  if (absolute > degree) {
    return 0.0;
  }
  return coefficients[absolute];
}


// ---------------------------------------------------------------------------
// Evaluate G_ML(psi) for one Legendre degree and Fourier order through
// the finite sum of the section head. Both series branches share one
// code path, split at the fold psi = pi/4:
//
//   - Below the fold the expansion variable is t = tan(psi); the series
//     term n couples the coefficient c_L,M+n, so harmonics stop at
//     n = L - M.
//   - Above the fold the variable is 1/t = tan(pi/2 - psi); the series
//     runs over z^-n, a term couples c_L,M-n, and harmonics stop at
//     n = L + M.
//
// In both branches the n = 0 term contributes t*c_LM, and the n >= 1
// terms carry the common amplitude (1 - t*t) and the alternating power
// (-t)^(n-1).
//
// Parameters:
//   coefficients - Fourier row c_Ln of P_L at this degree
//   degree - Legendre degree L
//   mode - nonnegative Fourier order M
//   psi - the opening angle arctan(ell2/ell1), in [0, pi/2]
//
// Returns:
//   G_ML(psi), i.e. 4*pi*pi times the constant Fourier coefficient
//   assembled above.
// ---------------------------------------------------------------------------
static double coupling_value_3pcf(
  const double* coefficients, // Fourier row c_Ln of P_L at this degree
  const int degree, // Legendre degree L
  const int mode, // nonnegative Fourier order M
  const double psi // opening angle arctan(ell2/ell1), in [0,pi/2]
)
{
  const int upper = psi > M_PI*0.25;
  const double ratio = tan(upper ? M_PI*0.5-psi : psi);
  double sum = ratio*coefficient_3pcf(coefficients, degree, mode);
  const double amplitude = 1.0-ratio*ratio;

  // One loop term adds amplitude*(-ratio)^(n-1) times the coupled
  // coefficient: c_L,M+n below the fold, c_L,M-n above it, with the
  // reader folding a negative index. The bound last stops the loop
  // where every further coefficient is zero. Multiplying power by
  // -ratio each round advances the alternating sign exactly.
  const int last = upper ? mode+degree : degree-mode;
  double power = 1.0;
  for (int harmonic=1; harmonic<=last; harmonic++) {
    const int selected = upper ? mode-harmonic : mode+harmonic;
    sum += amplitude*power
        *coefficient_3pcf(coefficients, degree, selected);
    power *= -ratio;
  }

  return 4.0*M_PI*M_PI*sum;
}


// ---------------------------------------------------------------------------
// Tabulate G_ML(psi) for every Fourier order M = 0..mmax and Legendre
// degree L = 0..lmax at nquery opening angles. The routine first builds
// the Fourier coefficients of every Legendre polynomial once, then
// evaluates the finite sum of the section head: exactly at each query
// when npsi is zero, or through linear interpolation of a uniform
// [0,pi/2] table with npsi nodes, which reproduces fastnc's tabulation
// convention.
//
// Parameters:
//   lmax - largest Legendre degree L
//   mmax - largest nonnegative Fourier order M
//   nquery - number of opening-angle queries
//   psi - [nquery], opening angles arctan(ell2/ell1) in [0, pi/2]
//   npsi - zero for exact evaluation, or the uniform table length
//   output - [mmax+1,lmax+1,nquery] in C order, written completely
//
// Returns:
//   Nothing; invalid input aborts with a message instead.
// ---------------------------------------------------------------------------
void legendre_coupling_3pcf(
  const int lmax, // largest Legendre degree L
  const int mmax, // largest nonnegative Fourier order M
  const int nquery, // number of opening-angle queries
  const double* psi, // [nquery], opening angles in radians
  const int npsi, // zero for exact values, or uniform table length
  double* output // [mmax+1,lmax+1,nquery], C order
)
{
  if (lmax < 0
      || mmax < 0
      || lmax > INT_MAX-1-mmax
      || nquery < 1
      || 1 == npsi
      || npsi < 0
      || NULL == psi
      || NULL == output) {
    log_fatal("legendre_coupling_3pcf: invalid input");
    exit(1);
  }

  for (int query=0; query<nquery; query++) {
    if (!isfinite(psi[query])
        || psi[query] < 0.0
        || psi[query] > M_PI*0.5) {
      log_fatal("legendre_coupling_3pcf: psi outside [0,pi/2]");
      exit(1);
    }
  }

  const size_t stride = (size_t)lmax+1;
  if (stride > SIZE_MAX/stride/sizeof(double)) {
    log_fatal("legendre_coupling_3pcf: size overflow");
    exit(1);
  }

  // calloc1d takes an int element count, so the table must also fit an int.
  if (stride*stride > (size_t)INT_MAX) {
    log_fatal("legendre_coupling_3pcf: size overflow");
    exit(1);
  }

  double* coefficients = calloc1d((int)(stride*stride));

  coefficients[0] = 1.0;

  // Build the Fourier rows of every Legendre polynomial from the
  // three-term recurrence
  //   L P_L = (2L-1) cos(delta) P_{L-1} - (L-1) P_{L-2}.
  // In Fourier space cos(delta) = (z + 1/z)/2, so multiplying by it
  // shifts a coefficient one harmonic down and one up, each with a
  // factor 1/2; the neighbors sum below collects both shifts, and the
  // folded reader supplies the mirrored negative harmonics. Each
  // completed degree feeds the next one, so this short stage stays
  // serial.
  for (int degree=1; degree<=lmax; degree++) {
    const double* previous = coefficients+(size_t)(degree-1)*stride;
    double* current = coefficients+(size_t)degree*stride;
    for (int harmonic=0; harmonic<=degree; harmonic++) {
      const double neighbors =
          coefficient_3pcf(previous, degree-1, harmonic-1)
          +coefficient_3pcf(previous, degree-1, harmonic+1);
      current[harmonic] = (2.0*degree-1.0)/(2.0*degree)*neighbors;
      if (degree >= 2) {
        const double* older = coefficients+(size_t)(degree-2)*stride;
        current[harmonic] -= (degree-1.0)/degree
            *coefficient_3pcf(older, degree-2, harmonic);
      }
    }
  }

  // Fill the output table. One iteration owns one (M,L) row: it reads
  // the prepared Fourier row of P_L and writes G_ML at every query
  // angle, so no two workers ever touch the same output element. Every
  // value is pure triangle geometry, with no dependence on the physical
  // bispectrum, so the transform can reuse this table across models.
  //
  // The if clause skips the OpenMP team when lmax and mmax are both
  // zero: the collapsed loop then has a single row and a team would
  // only add startup overhead.
  #pragma omp parallel for collapse(2) if(lmax > 0 || mmax > 0) \
      schedule(static)
  for (int mode=0; mode<=mmax; mode++) {
    for (int degree=0; degree<=lmax; degree++) {
      const double* row = coefficients+(size_t)degree*stride;
      double* result = output+((size_t)mode*stride+degree)*nquery;
      for (int query=0; query<nquery; query++) {
        if (0 == npsi) {
          result[query] = coupling_value_3pcf(row, degree, mode, psi[query]);
        } else {
          // Reproduce fastnc's tabulation: npsi uniform nodes span
          // [0,pi/2], step is their spacing, and coordinate counts how
          // many steps the query sits above zero.
          const double step = M_PI/(2.0*(npsi-1));
          const double coordinate = psi[query]/step;
          int lower = (int)floor(coordinate);

          // A query at the upper endpoint psi = pi/2 lands on the last
          // node, where the right neighbor would read past the table;
          // clamping the left node to npsi-2 turns that endpoint into
          // an exact read of the final segment.
          if (lower >= npsi-1) {
            lower = npsi-2;
          }
          const double fraction = coordinate-lower;

          // Linear interpolation between the two bracketing nodes, each
          // evaluated by the same finite sum as the exact branch.
          const double left = coupling_value_3pcf(
              row, degree, mode, lower*step);
          const double right = coupling_value_3pcf(
              row, degree, mode, (lower+1)*step);
          result[query] = left+fraction*(right-left);
        }
      }
    }
  }

  free(coefficients);
}



// ============================================================================
// [SECTION] TRANSFORM PLAN: NATURAL COMPONENTS FROM BISPECTRUM MULTIPOLES
// ============================================================================
//
// Source: fastnc.py:319-409 at the revision of the file head. The
// caller computes the physical bispectrum multipoles; this section
// applies the angular coupling of the section above, runs the radial
// transforms of the 2D-FFTLog engine, and applies the projection
// phases.
//
// PHYSICAL DERIVATION & LOGIC FLOW
//
// The natural components Gamma_0..Gamma_3 are the four complex
// three-shear correlators of Schneider & Lombardi
// (arXiv:astro-ph/0207454): a rotation only multiplies each one by a
// phase, so they carry the full three-point information without
// mixing. Gamma_0 conjugates no shear; Gamma_i conjugates the shear
// at vertex i.
//
// A triangle is labeled by two side lengths theta1 and theta2 and the
// opening angle phi between them. The pipeline from bispectrum to
// Gamma runs in four steps.
//
// 1. Legendre multipoles of the bispectrum. The projected E-mode
//    bispectrum depends on its two Fourier legs ell1 and ell2 and on
//    mu, the cosine of the angle between them in the triangle
//    convention ell3^2 = ell1^2 + ell2^2 - 2*ell1*ell2*mu. The caller
//    expands it in Legendre polynomials P_L(mu); the coefficients
//    b_L(ell1,ell2) arrive as this section's input.
// 2. Angular coupling. Integrating out the Fourier-plane angles
//    couples each real-space multipole index M to every Legendre
//    degree L:
//
//      H_M(ell1,ell2) = sum_L (-1)^L G_LM(psi) b_L(ell1,ell2),
//
//    where psi = arctan(ell2/ell1) is the opening angle in [0,pi/2]
//    that encodes the ratio of the two multipole legs, and G_LM(psi)
//    is the geometric coupling function of the angular-coupling
//    section above. The coupling integral runs over the angle between
//    the two Fourier wave vectors, which is pi minus the angle that mu
//    describes; the Legendre parity P_L(-x) = (-1)^L P_L(x) supplies
//    the factor (-1)^L of that conversion.
// 3. Radial double-Bessel transforms. Four pairs of cylindrical
//    Bessel orders turn H_M into the four component multipoles
//    Gamma_mu^(M)(theta1,theta2); one forward FFT of the weighted
//    kernel ell1^2 ell2^2 H_M serves all four inverse transforms
//    (fftlog_forward_prepared_real_3pcf, fftlog_inverse_3pcf). The
//    order table in transform_mode_bessel_3pcf lists the pairs.
// 4. Opening-angle resummation. The finite Fourier sum
//
//      Gamma_mu = (1/(2*pi)) sum_M Gamma_mu^(M) exp(i*M*phi)
//
//    restores the phi dependence on every triangle.
//
// Ordered legs. A tomographic bispectrum has one source bin per leg.
// With TATT intrinsic alignments (tidal alignment and tidal torquing),
// exchanging ell1 and ell2 without exchanging the source labels
// changes the bispectrum, so its b_L lacks the leg symmetry that ties
// -M to +M, and positive and negative M need independent transforms.
//
// The fastnc main-branch transpose shortcut (ordered_legs=0, for
// source comparisons) rebuilds every negative-M term from a transposed
// positive-M block at the final angle resummation. An ordered plan
// reaches the same economy automatically when the two FFTLog tilts are
// equal (nu1 == nu2) and every supplied b_L plane is exactly symmetric
// under leg exchange, a test transform_modes_3pcf repeats on every
// call: it computes only the nonnegative modes and fills each -M block
// through transpose_radial_mode_3pcf, which restores the two FFT
// Nyquist lines. The reused blocks equal explicit -M transforms in
// exact arithmetic but follow a different floating-point sequence.
// Asymmetric b_L keeps independent transforms for both signs.
//
// Cache invalidation and ownership:
// All geometric arrays belong to this immutable plan; a different
// grid, multipole cutoff, worker capacity or numerical setting needs
// a new plan. Only the multipoles change between calls, and the plan
// stores no global cosmology state and no initial_setup hook.
//
// Thread safety:
// The plan is not reentrant: it cannot serve a second call while one
// call is running, because each call owns the plan's scratch until it
// returns. The Python binding keeps the interpreter lock for this
// reason. FFTW plans exist before any OpenMP region, and each worker
// executes one-thread FFTs.

struct transform_plan_3pcf {
  int nell; // Fourier grid length per axis, even
  int ntheta; // number of radial bins the plan keeps per axis
  int nphi; // number of opening-angle samples
  int lmax; // highest Legendre degree L of the input multipoles
  int mmax; // highest real-space multipole index M in the resummation
  int workers; // worker capacity of the triangle loop
  int fft_workers; // no more scratch slices than independent signed M jobs
  int projection; // 0 x projection, 1 or 2 centroid (see create)
  int convention; // 0 fastnc order, 1 TreeCorr order and sign
  int ordered_legs; // 1 general b_L; 0 fastnc main-branch shortcut
  int equal_bias; // the transpose shortcut needs nu1 == nu2
  int* indices; // [ntheta], the plan's copy of the radial selection
  double* ell; // [nell], exact Fourier nodes for prepared-grid queries
  double* ell2; // [nell], squared Fourier radii
  double* coupling; // [M,L,2*nell-1], (-1)^L G_LM per leg-index difference
  double* modes; // [signed M,4,ntheta,ntheta]; the shortcut stores M>=0
  double* phases; // [4,triangle,2], real/imag centroid rotations
  double* angles; // [M,nphi,2], bin-averaged cos/sin(M phi)
  double* gamma; // [2,4,triangle], scratch for the aperture entry point
  fftlog_workspace_3pcf* fft; // radial double-Bessel engine, plan-owned
  physics_grid_query_3pcf* query; // owned axis-keyed geometry, allocated on use
  double* grid_multipoles; // [L,nell,nell], refilled for every physical grid
};


// ---------------------------------------------------------------------------
// Spin-2 phase of one centroid-to-vertex direction.
//
// A shear is a spin-2 quantity: measured against a direction at the
// counterclockwise angle beta, it is multiplied by exp(-2i*beta).
//
// The caller draws the mirror image of the triangle, so a direction at
// angle beta arrives here at angle -beta. Its unit vector is exp(-i*beta),
// and the square of that unit vector is the phase exp(-2i*beta).
//
// The length drops out, so callers may scale the direction arbitrarily,
// and an overall sign of the direction drops out with it. A zero or
// nonfinite length leaves the direction undefined, so the helper stops
// instead of guessing one.
// ---------------------------------------------------------------------------
static double complex spin_phase_3pcf(
  const double complex side // centroid direction, arbitrarily scaled
)
{
  const double length = cabs(side);
  if (!(isfinite(length)
        && length > 0.0)) {
    log_fatal("transform_3pcf: centroid direction is not representable");
    exit(1);
  }

  const double complex unit = side/length;
  return unit*unit;
}


// ---------------------------------------------------------------------------
// Build one immutable geometry plan for the natural-component transform.
//
// The constructor runs six stages, marked by banners below:
// validation; sizes and allocation; the radial selection and the FFT
// workspace; the angular coupling in psi; the opening-angle Fourier
// table; and the projection phases. Everything here depends only on
// geometry and numerical settings (no cosmology enters), so one plan
// serves every likelihood evaluation on this triangle grid.
//
// Inputs are described per parameter below; transform_3pcf.h states
// the input multipole convention. Returns the plan; every failure
// aborts with a message.
//
// Ownership: the plan copies all geometry, and transform_destroy_3pcf
// frees it.
// Thread safety: creation must stay serial because FFTW planning
// mutates global planner state; afterward each transform call owns
// the plan's scratch until it returns.
// ---------------------------------------------------------------------------
transform_plan_3pcf* transform_create_3pcf(
  const int nell, // even Fourier grid length
  const double* ell, // [nell], logarithmic grid
  const int ntheta, // number of kept radial bins
  const int* indices, // [ntheta], radial selection
  const int nphi, // opening-angle samples
  const double* phi, // [nphi], radians
  const int lmax, // maximum Legendre degree
  const int mmax, // maximum Fourier mode
  const int workers, // private worker capacity
  const double nu1, // first bias
  const double nu2, // second bias
  const double xy, // real/Fourier grid alignment
  const double dlnt, // logarithmic radial-bin width
  const int padding, // zero padding per end
  const int window, // apply high-frequency taper
  const double window_width, // taper fraction
  const int npsi, // angular interpolation grid size
  const double dphi, // opening-angle width; zero keeps point values
  const int projection, // x, TATT-comparison centroid, or its conjugate
  const int convention, // fastnc or TreeCorr component order/sign
  const int ordered_legs // general ordered bins or symmetric shortcut
)
{
  // --- 1. VALIDATION ---
  // Reject dimensions whose products could overflow the index
  // arithmetic below, angles outside (0,pi), and settings without a
  // defined meaning. The checks run before the first allocation so a
  // bad call never leaks memory.
  if (!(nell >= 2
        && nell <= (INT_MAX-1)/2
        && ntheta > 0
        && nphi > 0
        && lmax >= 0
        && lmax < INT_MAX-1
        && mmax >= 0
        && lmax <= INT_MAX-1-mmax
        && mmax < INT_MAX-3
        && workers > 0
        && NULL != ell
        && NULL != indices
        && NULL != phi)) {
    log_fatal("transform_3pcf: invalid dimensions");
    exit(1);
  }
  if (!(ntheta <= INT_MAX/ntheta
        && ntheta*ntheta <= INT_MAX/nphi)) {
    log_fatal("transform_3pcf: too many triangles");
    exit(1);
  }
  if (!(projection >= 0
        && projection <= 2
        && convention >= 0
        && convention <= 1
        && ordered_legs >= 0
        && ordered_legs <= 1
        && mmax < (INT_MAX-1)/2)) {
    log_fatal("transform_3pcf: unknown projection or component convention");
    exit(1);
  }
  if (!(isfinite(dphi)
        && dphi >= 0.0
        && dphi <= M_PI)) {
    log_fatal("transform_3pcf: invalid opening-angle bin width");
    exit(1);
  }

  // One grid point cannot define an interpolation segment, so the
  // coupling accepts zero (exact evaluation) or at least two points.
  if (!(npsi >= 0
        && 1 != npsi)) {
    log_fatal("transform_3pcf: coupling grid needs zero or at least two "
      "points");
    exit(1);
  }

  // --- 2. SIZES AND ALLOCATION ---
  // Worker caps: the multipole stage runs one job per signed mode, so
  // extra FFT scratch slices beyond nmodes would sit idle, and the
  // triangle stage never needs more workers than triangles. The
  // coupling table spans the 2*nell-1 leg-index differences explained
  // at stage 4. Every product is overflow-checked before use.
  transform_plan_3pcf* plan = calloc1d_generic(1, sizeof(*plan));

  plan->nell = nell;
  plan->ntheta = ntheta;
  plan->nphi = nphi;
  plan->lmax = lmax;
  plan->mmax = mmax;
  plan->projection = projection;
  plan->convention = convention;
  plan->ordered_legs = ordered_legs;
  plan->equal_bias = nu1 == nu2;

  const int nmodes = ordered_legs ? 2*mmax+1 : mmax+1;
  plan->fft_workers = workers < nmodes ? workers : nmodes;
  const size_t nratio = 2*(size_t)nell-1;
  const size_t radial_pairs = (size_t)ntheta*ntheta;
  const size_t triangles = radial_pairs*nphi;

  if (!(triangles <= INT_MAX/8)) {
    log_fatal("transform_3pcf: too many triangles");
    exit(1);
  }
  plan->workers = workers < (int)triangles ? workers : (int)triangles;
  if (!((size_t)(mmax+1) <= (size_t)INT_MAX/(lmax+1)/nratio)) {
    log_fatal("transform_3pcf: coupling size overflow");
    exit(1);
  }
  if (!((size_t)nmodes <= (size_t)INT_MAX/4/radial_pairs)) {
    log_fatal("transform_3pcf: mode size overflow");
    exit(1);
  }
  if (!((size_t)(mmax+1)*nphi <= (size_t)INT_MAX/2)) {
    log_fatal("transform_3pcf: angular phase table is too large");
    exit(1);
  }

  plan->indices = malloc1d_int(ntheta);
  plan->ell = calloc1d(nell);
  plan->ell2 = calloc1d(nell);
  plan->coupling = calloc1d((int)((size_t)(mmax+1)*(lmax+1)*nratio));
  plan->modes = calloc1d((int)((size_t)nmodes*4*radial_pairs));
  plan->phases = calloc1d((int)(8*triangles));
  plan->angles = calloc1d((int)((size_t)(mmax+1)*nphi*2));
  plan->gamma = calloc1d((int)(8*triangles));

  // --- 3. RADIAL SELECTION AND FFT WORKSPACE ---
  // Copy the caller's radial selection, then build the double-Bessel
  // engine. The Bessel orders of the four natural components are
  // M-3, -M-1, M+1 and their partners (transform_natural_3pcf), so
  // over all |M| <= mmax the largest magnitude is mmax+3 and the
  // workspace prepares kernels up to that order. The workspace also
  // checks grid positivity and uniform log spacing before any
  // grid-dependent work below, and it creates every FFTW plan.
  for (int index=0; index<ntheta; index++) {
    if (!(indices[index] >= 0
          && indices[index] < nell)) {
      log_fatal("transform_3pcf: radial index outside Fourier grid");
      exit(1);
    }
    if (index > 0) {
      if (!(indices[index] > indices[index-1])) {
        log_fatal("transform_3pcf: radial indices must strictly increase");
        exit(1);
      }
    }
    plan->indices[index] = indices[index];
  }

  plan->fft = fftlog_create_3pcf(nell, ell, mmax+3, plan->fft_workers,
      nu1, nu2, xy, dlnt, padding, window, window_width);
  fftlog_select_3pcf(plan->fft, ntheta, plan->indices);

  // The squared radii ell1^2 ell2^2 weight the transform input: each
  // Fourier plane contributes the polar measure
  // d^2(ell) = ell^2 dln(ell) d(angle) in logarithmic variables.
  for (int index=0; index<nell; index++) {
    plan->ell[index] = ell[index];
    plan->ell2[index] = ell[index]*ell[index];
    if (!(isfinite(plan->ell2[index]))) {
      log_fatal("transform_3pcf: squared Fourier radius overflow");
      exit(1);
    }
  }

  // --- 4. ANGULAR COUPLING IN PSI ---
  // The coupling G_LM depends on the two legs only through the
  // opening angle psi = arctan(ell2/ell1). On a logarithmic grid the
  // ratio ell[j]/ell[i] = exp((j-i)*step) depends only on the index
  // difference j-i, so psi takes just 2*nell-1 distinct values (one
  // per difference from 1-nell to nell-1) instead of nell*nell.
  //
  // The table stores them at index (j-i)+nell-1, and the transform
  // reads the coupling with that same offset.
  double* psi = calloc1d((int)nratio);

  for (int difference=1-nell; difference<nell; difference++) {
    // atan2(ell2, ell1) equals arctan(ell2/ell1) for positive legs,
    // without an explicit ratio that could overflow. first and second
    // name one grid pair with this difference; every pair with the
    // same difference shares this psi.
    const int first = difference < 0 ? -difference : 0;
    const int second = first+difference;
    psi[difference+nell-1] = atan2(ell[second], ell[first]);
  }

  legendre_coupling_3pcf(lmax, mmax, (int)nratio, psi, npsi,
      plan->coupling);

  // Fold the Legendre parity factor (-1)^L into the stored coupling.
  // The factor converts the Legendre expansion in mu to the coupling
  // integral's own angle variable (section head, step 2); it is pure
  // geometry, so applying it once here spares every prediction from
  // repeating the sign at every cell.
  for (int mode=0; mode<=mmax; mode++) {
    for (int degree=0; degree<=lmax; degree++) {
      const size_t offset = ((size_t)mode*(lmax + 1) + degree)*nratio;
      const double sign = 0 == degree%2 ? 1.0 : -1.0;
      for (size_t ratio=0; ratio<nratio; ratio++) {
        plan->coupling[offset + ratio] = sign*plan->coupling[offset + ratio];
      }
    }
  }

  free(psi);

  // --- 5. OPENING-ANGLE FOURIER TABLE ---
  // Store cos(M*phi) and sin(M*phi) for the resummation (section
  // head, step 4). With dphi > 0 the table also averages each
  // x-projected Fourier mode over its angle bin: averaging
  // exp(i*M*phi) over a bin of width dphi centered on phi multiplies
  // it by
  //
  //   sin(M*dphi/2)/(M*dphi/2).
  //
  // That average is exact for the x-projected series only. A later
  // centroid phase still uses the bin center, as this API specifies,
  // and is not an exact average of the varying centroid-projected
  // shear.
  for (int angle=0; angle<nphi; angle++) {
    if (!(isfinite(phi[angle])
          && phi[angle] > 0.0
          && phi[angle] < M_PI)) {
      log_fatal("transform_3pcf: phi must lie in (0,pi)");
      exit(1);
    }
    for (int mode=0; mode<=mmax; mode++) {
      const size_t offset = ((size_t)mode*nphi+angle)*2;
      const double half_width = 0.5*mode*dphi;
      const double average = 0.0 == half_width
          ? 1.0 : sin(half_width)/half_width;
      plan->angles[offset] = average*cos(mode*phi[angle]);
      plan->angles[offset+1] = average*sin(mode*phi[angle]);
    }
  }

  // --- 6. PROJECTION PHASES ---
  // PHYSICAL DERIVATION & LOGIC FLOW
  // The transform works in the x projection of arXiv:2407.01798. Each
  // vertex has its own reference direction. With varphi_1 and varphi_2
  // the polar angles of side 1 and side 2, these directions are
  //
  //   vertex 1, where the two sides meet: (varphi_1 + varphi_2)/2,
  //   vertex 2, the far end of side 1:    varphi_1,
  //   vertex 3, the far end of side 2:    varphi_2.
  //
  // Published correlators instead project each shear onto the direction
  // from the triangle's centroid to its own vertex. The conversion is
  // one phase per component, fixed by geometry alone, so the constructor
  // stores it once per triangle.
  //
  // In the true triangle side 1 lies on the real axis and side 2 at angle
  // +phi, counterclockwise, as in the aperture kernels of threepcf.c. The
  // code below draws the mirror image, side1 = theta1/scale and
  // side2 = (theta2/scale)*exp(-i*phi), because the squared unit vector of
  // a mirrored direction is the phase exp(-2i*beta) that is needed.
  //
  // threepcf.c uses the component order and sign of TreeCorr. At equal
  // (theta1,theta2,phi) this is the only difference between the files.
  //
  // Dividing both sides by scale = max(theta1,theta2) keeps the
  // squares below well inside double range for any angular unit; the
  // scale drops out because spin_phase_3pcf normalizes its argument.
  //
  // For the mirrored triangle, whose vertex separations obey
  // x_1 - x_2 = 3*side1 and x_1 - x_3 = 3*side2, the centroid-to-vertex
  // offsets are
  //
  //   q_1 = side1 + side2,
  //   q_2 = -2*side1 + side2,
  //   q_3 = side1 - 2*side2,
  //
  // and they sum to zero, as offsets from a centroid must. The common
  // factor 3 and any overall sign drop out in the squared unit phase.
  // spin_phase_3pcf turns each offset into the spin-2 phase
  // phase_k = exp(-2i*beta_k), with beta_k its angle in the true triangle.
  //
  // Each component's stored phase multiplies the three vertex phases,
  // with the conjugated vertex's phase conjugated, by a power of
  // rotation = exp(i*phi), the unit phase of the opening angle:
  //
  //   Gamma_0:  phase1        phase2        phase3        rotation^3
  //   Gamma_1:  conj(phase1)  phase2        phase3        rotation
  //   Gamma_2:  phase1        conj(phase2)  phase3        rotation^3
  //   Gamma_3:  phase1        phase2        conj(phase3)  rotation^-1
  //
  // The rotation powers undo the x projection. With side 1 on the real
  // axis and side 2 at angle phi, that projection multiplied the shears at
  // vertices 1, 2 and 3 by exp(-i*phi), 1 and exp(-2i*phi). A conjugated
  // shear has the conjugate factor. The products for Gamma_0 to Gamma_3
  // are rotation^-3, rotation^-1, rotation^-3 and rotation, and the powers
  // above are their inverses.
  //
  // projection selects the stored value:
  //
  //   0  x projection (phase one)
  //   1  this centroid phase, in the convention of the upstream TATT
  //      comparison code (TATT: the intrinsic-alignment model of the
  //      section head)
  //   2  its complex conjugate, which the fastnc main branch uses
  for (int first=0; first<ntheta; first++) {
    const double theta1 = xy/ell[nell-1-indices[first]];
    for (int second=0; second<ntheta; second++) {
      const double theta2 = xy/ell[nell-1-indices[second]];
      const double scale = fmax(theta1, theta2);
      for (int angle=0; angle<nphi; angle++) {
        const double complex side1 = theta1/scale;
        const double complex side2 = theta2/scale
            *(cos(phi[angle])-I*sin(phi[angle]));
        const double complex phase1 = spin_phase_3pcf(side1+side2);
        const double complex phase2 = spin_phase_3pcf(-2*side1+side2);
        const double complex phase3 = spin_phase_3pcf(side1-2*side2);
        const double complex rotation = cexp(I*phi[angle]);
        const double complex rotation3 = rotation*rotation*rotation;
        double complex phases[4] = {
          phase1*phase2*phase3*rotation3,
          conj(phase1)*phase2*phase3*rotation,
          phase1*conj(phase2)*phase3*rotation3,
          phase1*phase2*conj(phase3)/rotation
        };

        const size_t triangle =
            ((size_t)first*ntheta+second)*nphi+angle;
        for (int component=0; component<4; component++) {
          if (0 == projection) {
            phases[component] = 1.0;
          } else if (2 == projection) {
            phases[component] = conj(phases[component]);
          }
          const size_t offset = ((size_t)component*triangles+triangle)*2;
          plan->phases[offset] = creal(phases[component]);
          plan->phases[offset+1] = cimag(phases[component]);
        }
      }
    }
  }

  return plan;
}


// Free the plan, its FFT workspace and any prepared-grid geometry.
// NULL is a no-op, so error paths can call this unconditionally.
void transform_destroy_3pcf(
  transform_plan_3pcf* plan // owning plan
)
{
  if (NULL == plan) {
    return;
  }

  fftlog_destroy_3pcf(plan->fft);
  free(plan->indices);
  free(plan->ell);
  free(plan->ell2);
  physics_grid_query_destroy_3pcf(plan->query);
  free(plan->grid_multipoles);
  free(plan->coupling);
  free(plan->modes);
  free(plan->phases);
  free(plan->angles);
  free(plan->gamma);
  free(plan);
}


// PHYSICAL DERIVATION & LOGIC FLOW
// Couple one signed Fourier mode to the Legendre bispectrum at each
// ordered pair of Fourier legs, then apply both radial plane measures.
// Each completed cell uses separately rounded products and additions.
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("fp-contract=off")))
#endif
static void transform_mode_input_3pcf(
    transform_plan_3pcf* plan,  // prepared grids and coupling weights
    const double* multipoles,   // Legendre coefficients of the bispectrum
    const int mode,             // signed Fourier mode
    const int worker            // private scratch slice
  )
{
#if defined(__clang__)
  #pragma clang fp contract(off)
#endif
  const int nell = plan->nell;
  const size_t nratio = 2*(size_t)nell-1;
  fftlog_workspace_3pcf* fft = plan->fft;
  double* row_sum = fftlog_input_3pcf(fft, worker);
  double* real = fft->real+(size_t)worker*fft->real_stride;

  // scalar: for one Fourier cell (first, second),
  //
  //   sum = 0;
  //   for (degree=0; degree<=lmax; degree++)
  //     sum += coupling[|mode|][degree][ratio] * multipoles[degree][first][second];
  //   real[first+pad][second+pad] =
  //       sum*ell2[first]*ell2[second]*bias[first]*bias[nell+second];
  //
  // The degree loop advances every cell sum in its original order.
  // Reusing one row of the worker's input slice keeps the sums near the
  // processor while each degree streams one contiguous multipole row.
  for (int first=0; first<nell; first++) {
    for (int second=0; second<nell; second++) {
      row_sum[second] = 0.0;
    }

    for (int degree=0; degree<=plan->lmax; degree++) {
      const size_t offset =
          ((size_t)abs(mode)*(plan->lmax+1)+degree)*nratio;
      const double* table = plan->coupling+offset;
      const double* values = multipoles+((size_t)degree*nell+first)*nell;
      int second = 0;
#if defined(SIMDE_X86_AVX2_NATIVE)
      // AVX2 main loop: four lanes carry four adjacent second-leg cells.
      // Each cell keeps its own sum across Legendre degrees.
      for (; second+3<nell; second+=4) {
        const size_t ratio = second-first+nell-1;
        v4d coupling;
        if (mode >= 0) {
          // Four adjacent couplings for the positive mode.
          coupling = simde_mm256_loadu_pd(table+ratio);
        } else {
          // Negative modes reflect ratio r to nratio-1-r.
          // Read the four mirrored entries in contiguous memory.
          coupling = simde_mm256_loadu_pd(table+nratio-4-ratio);
          // 0x1B reverses all four lanes for the negative mode:
          // [c0, c1, c2, c3] -> [c3, c2, c1, c0].
          // This pairs each cell with its reflected ratio.
          coupling = simde_mm256_permute4x64_pd(coupling, 0x1B);
        }
        // Four adjacent Legendre multipoles of this degree.
        const v4d multipole = simde_mm256_loadu_pd(values+second);
        // Form coupling times multipole in each lane.
        const v4d product = simde_mm256_mul_pd(coupling, multipole);
        // Read the four current row sums.
        const v4d sum = simde_mm256_loadu_pd(row_sum+second);
        // Add this degree to each cell without a horizontal reduction.
        const v4d updated = simde_mm256_add_pd(sum, product);
        // Return the updated sums to the same row.
        simde_mm256_storeu_pd(row_sum+second, updated);
      }
#endif
      // fftlog_create_3pcf requires even nell. This loop covers all
      // pairs on 128-bit hosts and the last pair if AVX2 left one.
      for (; second<nell; second+=2) {
        const size_t ratio = second-first+nell-1;
        v2d coupling;
        if (mode >= 0) {
          // Read the remaining positive-mode pair.
          coupling = simde_mm_loadu_pd(table+ratio);
        } else {
          // Read and reverse the reflected pair.
          coupling = simde_mm_loadu_pd(table+nratio-2-ratio);
          coupling = simde_mm_shuffle_pd(coupling, coupling, 1);
        }
        // Read the two multipoles and form their products.
        const v2d multipole = simde_mm_loadu_pd(values+second);
        const v2d product = simde_mm_mul_pd(coupling, multipole);
        // Read the current sums and add this degree.
        const v2d sum = simde_mm_loadu_pd(row_sum+second);
        const v2d updated = simde_mm_add_pd(sum, product);
        // Store the updated pair.
        simde_mm_storeu_pd(row_sum+second, updated);
      }
    }

    // Finish the now-complete row before it leaves cache.
    double* target = real+(size_t)(first+fft->padding)*fft->padded
        +fft->padding;
    int second = 0;
#if defined(SIMDE_X86_AVX2_NATIVE)
    // Broadcast the first leg's plane measure.
    const v4d first_factor = simde_mm256_set1_pd(plan->ell2[first]);
    // Broadcast the first-axis FFTLog tilt.
    const v4d first_bias = simde_mm256_set1_pd(fft->bias[first]);
    // AVX2 main loop: four lanes weight four adjacent second-leg cells.
    // No lane is added to another lane.
    for (; second+3<nell; second+=4) {
      // Read four completed Legendre sums.
      const v4d sum = simde_mm256_loadu_pd(row_sum+second);
      // Apply the first-leg plane measure.
      const v4d first_product = simde_mm256_mul_pd(sum, first_factor);
      // Load the corresponding second-leg measures.
      const v4d second_factor = simde_mm256_loadu_pd(plan->ell2+second);
      // Complete the plane-measure weighting.
      const v4d integrand = simde_mm256_mul_pd(first_product, second_factor);
      // Apply the first-axis FFTLog tilt.
      const v4d tilted_first = simde_mm256_mul_pd(integrand, first_bias);
      // Load the second-axis FFTLog tilts.
      const v4d second_bias = simde_mm256_loadu_pd(fft->bias+nell+second);
      // Apply the last tilt in the original multiplication order.
      const v4d tilted = simde_mm256_mul_pd(tilted_first, second_bias);
      // Store directly to the physical FFT block.
      simde_mm256_storeu_pd(target+second, tilted);
    }
#endif
    // Two-lane full loop on 128-bit hosts. On AVX2 it weights the
    // final pair when nell is 2 modulo 4.
    const v2d first_factor2 = simde_mm_set1_pd(plan->ell2[first]);
    const v2d first_bias2 = simde_mm_set1_pd(fft->bias[first]);
    for (; second<nell; second+=2) {
      // Load the completed sums and apply the common first-leg measure.
      const v2d sum = simde_mm_loadu_pd(row_sum+second);
      const v2d first_product = simde_mm_mul_pd(sum, first_factor2);
      // Complete the physical plane measure with adjacent second-leg factors.
      const v2d second_factor = simde_mm_loadu_pd(plan->ell2+second);
      const v2d integrand = simde_mm_mul_pd(first_product, second_factor);
      // Apply the first-axis bias followed by the adjacent second-axis biases.
      const v2d tilted_first = simde_mm_mul_pd(integrand, first_bias2);
      const v2d second_bias = simde_mm_loadu_pd(fft->bias+nell+second);
      const v2d tilted = simde_mm_mul_pd(tilted_first, second_bias);
      // Store these two tilted cells directly in the physical FFT block.
      simde_mm_storeu_pd(target+second, tilted);
    }
  }
}


// Transpose the two radial legs of a symmetric input. A real FFT stores
// the second frequency axis only from 0 to h = N/2. At h its kernel
// contributes only its real part. On the first axis h instead has a
// complex kernel. Transposition exchanges those rules. Restore their
// difference on the two Nyquist lines before applying the radial tilts.
//
// The rule at h is library behavior: FFTW's multidimensional
// complex-to-real transform uses only the real part of the
// self-conjugate last-axis entries, which its manual does not specify
// for non-Hermitian input (see the inverse-step comment). The project
// test projects/des_3pcf/tests/data_vector/test_transform.py
// (test_ordered_reflection_matches_independent_signed_modes) compares
// this reuse with explicit transforms of both mode signs.
//
// For an interior frequency k and output index x the missing term is
//   2 Im(K2[h]) Im(conj(F[k,h] K1[k]) exp(2 pi i k x/N)).
// The other line enters with opposite sign. Its transverse phase at h
// is (-1)^x. The corners are unchanged. Both sums vanish for a taper
// that suppresses h. Use the worker's finished inverse buffer for two
// rows of length ntheta. The saved forward spectrum remains read-only.
static void transpose_radial_mode_3pcf(
    const transform_plan_3pcf* plan, // common equal-bias radial grid
    const int worker,               // owner of the completed FFT
    const int order1,               // absolute order on the first axis
    const int order2,               // absolute order on the second axis
    const double prefactor,         // Bessel signs and angular normalization
    const double* source,           // output at M
    double* target                  // partner at -M, with axes exchanged
  )
{
  const fftlog_workspace_3pcf* fft = plan->fft;
  const int n = fft->padded;
  const int h = n/2;
  const size_t stride = (size_t)h+1;
  const size_t side = plan->ntheta;
  const double complex* first = fft->kernel+(size_t)order1*n;
  const double complex* second = fft->kernel+(size_t)(fft->max_order+1)*n
    +(size_t)order2*stride;
  const double complex* forward =
    fft->forward+(size_t)worker*fft->complex_stride;
  double* row = fft->real+(size_t)worker*fft->real_stride;
  double* column = row+side;
  for (size_t i=0; i<side; i++) {
    row[i] = 0.0;
    column[i] = 0.0;
    if (0.0 == cimag(first[h]) && 0.0 == cimag(second[h])) {
      continue;
    }
    const int x = plan->indices[i]+fft->padding;
    const double angle = 2.0*M_PI*x/n;
    for (int k=1; k<h; k++) {
      const double complex phase = cos(k*angle)+I*sin(k*angle);
      row[i] += cimag(conj(forward[(size_t)k*stride+h]*first[k])*phase);
      column[i] += cimag(conj(forward[(size_t)h*stride+k]*second[k])*phase);
    }
    row[i] *= cimag(second[h]);
    column[i] *= cimag(first[h]);
  }
  const double scale = 2.0*prefactor/(8.0*n*n);
  for (size_t i=0; i<side; i++) {
    const double sign1 = (plan->indices[i]+fft->padding)%2 ? -1.0 : 1.0;
    for (size_t j=0; j<side; j++) {
      const double sign2 = (plan->indices[j]+fft->padding)%2 ? -1.0 : 1.0;
      const size_t cell = i*side+j;
      const double delta = sign2*row[i] - sign1*column[j];
      target[j*side+i] = source[cell] + scale*delta
        *fft->selected_first[cell]*fft->selected_second[cell];
    }
  }
}


// PHYSICAL DERIVATION & LOGIC FLOW
// Each natural component selects its two Bessel orders. Reflect negative
// integer orders into a sign and reuse identical order pairs before
// storing the independently normalized radial modes.
static void transform_mode_bessel_3pcf(
    transform_plan_3pcf* plan,  // prepared angular and radial grids
    const int mode,             // signed Fourier mode
    const int mode_slot,        // storage row for this mode
    const int worker,           // owner of the transform workspace
    const int reflect,           // use the leg-exchange symmetry
    const double normalization  // prefactor for the radial transform
  )
{
  const size_t radial_pairs = (size_t)plan->ntheta*plan->ntheta;

  // Bessel-order pairs of the four natural components, from the
  // fastnc paper's multipole formulas (Sugiyama, Gomes & Jarvis,
  // arXiv:2407.01798), with J the cylindrical Bessel function:
  //
  //   Gamma_0^(M): J_(M-3)(ell1*theta1) J_(-M-3)(ell2*theta2)
  //   Gamma_1^(M): J_(M-1)(ell1*theta1) J_(-M-1)(ell2*theta2),
  //                paired with H_(-M)(ell1,ell2), legs kept in order
  //   Gamma_2^(M): J_(M+1)(ell1*theta1) J_(-M-3)(ell2*theta2)
  //   Gamma_3^(M): J_(M-3)(ell1*theta1) J_(-M+1)(ell2*theta2)
  //
  // How conjugation changes the orders:
  //
  //   - Conjugating the shear at vertex 2 or 3 flips that vertex's
  //     spin-2 projection phase, which raises the Bessel order of its
  //     leg by four: Gamma_2 raises the first-leg order and Gamma_3
  //     the second-leg order relative to Gamma_0.
  //   - Conjugating vertex 1 instead flips the sign of the Fourier
  //     index: Gamma_1^(M) couples to H_(-M)(ell1, ell2) with the legs
  //     kept in order.
  //
  // Writing H_(-M)(ell1, ell2) as H_M(ell2, ell1) needs the
  // leg-exchange symmetry b_L(ell1, ell2) = b_L(ell2, ell1), which
  // ordered tomographic TATT lacks (section head). The symmetric
  // transpose shortcut relies on it; this loop does not.
  //
  // The loop transforms H_M for one signed M at a time, so it writes
  // Gamma_1's orders at -M (the table rows below), and the result
  // lands in the -M slot (destination below).
  const int order1[4] = {mode-3, -mode-1, mode+1, mode-3};
  const int order2[4] = {-mode-3, mode-1, -mode-3, -mode+1};
  const double* completed[4] = {NULL, NULL, NULL, NULL};

  for (int component=0; component<4; component++) {
    const int first_order = order1[component];
    const int second_order = order2[component];
    // fftlog_inverse_3pcf accepts nonnegative orders only, so the
    // reflection identity of cylindrical Bessel functions,
    // J_(-k)(x) = (-1)^k J_k(x), moves each sign into a prefactor:
    // -1 exactly when the order is negative and odd.
    const double sign1 = first_order < 0 && abs(first_order)%2
        ? -1.0 : 1.0;
    const double sign2 = second_order < 0 && abs(second_order)%2
        ? -1.0 : 1.0;
    // Component 1's transform of H_M belongs to Gamma_1 at -M (see
    // the order table above); every other component stores at M.
    int destination = mode_slot;
    if (plan->ordered_legs && 1 == component) {
      destination = plan->mmax-mode;
    }
    double* target =
        plan->modes+((size_t)destination*4+component)*radial_pairs;

    int reused_component = -1;
    for (int previous=0; previous<component; previous++) {
      if (order1[previous] == first_order
          && order2[previous] == second_order) {
        reused_component = previous;
      }
    }

    // At M = +1 and M = -1 two component pairs carry the same
    // Bessel orders up to even-order sign flips, so their
    // transforms coincide; copying the finished values spares a
    // second inverse FFT. This is an identity of the kernels alone
    // and does not exchange physical legs.
    if (1 == abs(mode)) {
      for (int previous=0; previous<component; previous++) {
        if (abs(order1[previous]) == abs(first_order)
            && abs(order2[previous]) == abs(second_order)) {
          reused_component = previous;
        }
      }
    }
    if (reused_component >= 0) {
      for (size_t cell=0; cell<radial_pairs; cell++) {
        target[cell] = completed[reused_component][cell];
      }
    } else {
      const double* transformed = fftlog_inverse_3pcf(
          plan->fft, worker, abs(first_order), abs(second_order));
      // Apply the (2*pi)^-4 and the reflection signs while copying
      // the worker's transient output into this mode's block.
      for (size_t cell=0; cell<radial_pairs; cell++) {
        target[cell] = normalization*sign1*sign2*transformed[cell];
      }
    }

    completed[component] = target;
    if (reflect && mode > 0) {
      // Component 1 is stored at the opposite sign already. Components
      // 2 and 3 exchange their conjugated vertex under transposition.
      const int partner[4] = {0, 1, 3, 2};
      const int other = 2*plan->mmax - destination;
      double* reflected = plan->modes
        + ((size_t)other*4 + partner[component])*radial_pairs;
      transpose_radial_mode_3pcf(plan, worker, abs(first_order),
        abs(second_order), normalization*sign1*sign2, target, reflected);
    }
  }

}


// PHYSICAL DERIVATION & LOGIC FLOW
// For each signed opening-angle mode, couple Legendre multipoles at
// fixed Fourier legs, weight both plane measures, and transform the
// four Bessel-order pairs into disjoint mode blocks.
static void transform_modes_3pcf(
    transform_plan_3pcf* plan,  // prepared transforms and output modes
    const double* multipoles    // Legendre coefficients of the bispectrum
  )
{
  // Each Fourier leg contributes d^2(ell)/(2*pi)^2. The stored
  // modes carry their combined (2*pi)^-4 factor, so the angle sum
  // below has no additional normalization.
  const double normalization = 1.0/pow(2.0*M_PI, 4);
  // Test the actual input after projection. Equal source bins alone
  // cannot establish this symmetry for a TATT residual. Here both
  // radial axes use the same nodes and FFTLog bias, and every b_L
  // must be exactly symmetric before the negative modes can be reused.
  int reflect = plan->ordered_legs && plan->equal_bias;
  for (int l=0; l<=plan->lmax && reflect; l++) {
    const double* plane = multipoles + (size_t)l*plan->nell*plan->nell;
    for (int i=0; i<plan->nell && reflect; i++) {
      for (int j=0; j<i; j++) {
        if (plane[(size_t)i*plan->nell+j] != plane[(size_t)j*plan->nell+i]) {
          reflect = 0;
          break;
        }
      }
    }
  }
  const int both_signs = plan->ordered_legs && !reflect;
  const int nmodes = both_signs ? 2*plan->mmax+1 : plan->mmax+1;

  // Each job computes one independent multipole M: it fills the FFT input
  // with ell1^2 ell2^2 H_M, runs one forward FFT, and stores the four
  // transformed components in that M's block of plan->modes. Jobs are
  // independent (each owns one worker slice and one output block),
  // and every L sum keeps its fixed order, so no OpenMP reduction can
  // change a cancellation-sensitive multipole sum when the worker
  // count changes.
  //
  // The job index maps to M in the order -mmax..-2, 0, +2..+mmax, -1,
  // +1 (without ordered legs: 0, 2..mmax, 1). Modes +1 and -1 need
  // only two inverse transforms each, because at |M| = 1 two
  // component pairs share Bessel kernels; every other mode needs
  // four. Queueing the shorter jobs last lets the final worker take
  // both while its peers finish longer jobs, and schedule(dynamic, 1)
  // also accommodates teams smaller than the plan's worker capacity.
  #pragma omp parallel for num_threads(plan->fft_workers) \
      if(nmodes > 1) schedule(dynamic, 1)
  for (int job=0; job<nmodes; job++) {
    int mode = job;
    // These branches spell out the job order above. With ordered legs
    // the first branch covers -mmax..-2, the second inserts 0, the
    // third covers +2..+mmax, and the last two append -1 and +1. The
    // symmetric shortcut keeps nonnegative modes only, again with
    // mode 1 last.
    if (plan->mmax > 0 && both_signs) {
      if (job < plan->mmax - 1) {
        mode = job - plan->mmax;
      } else if (job == plan->mmax - 1) {
        mode = 0;
      } else if (job < nmodes - 2) {
        mode = job - plan->mmax + 2;
      } else {
        mode = job == nmodes - 2 ? -1 : 1;
      }
    } else if (plan->mmax > 0) {
      if (job == nmodes - 1) {
        mode = 1;
      } else if (0 == job) {
        mode = 0;
      } else {
        mode = job + 1;
      }
    }

    // The storage slot always follows physical M, whatever the job
    // order: slot mode+mmax with ordered legs, slot mode without.
    const int mode_slot = plan->ordered_legs ? mode + plan->mmax : mode;

    int worker = 0;
    #ifdef _OPENMP
    worker = omp_get_thread_num();
    #endif
    transform_mode_input_3pcf(plan, multipoles, mode, worker);
    fftlog_forward_prepared_real_3pcf(plan->fft, worker);
    transform_mode_bessel_3pcf(
        plan, mode, mode_slot, worker, reflect, normalization);
  }
}


// PHYSICAL DERIVATION & LOGIC FLOW
// Restore the opening angle from the signed modes, then rotate each
// triangle's four components into the requested shear convention.
static void transform_angles_3pcf(
    transform_plan_3pcf* plan,  // prepared modes and rotation phases
    double* gamma_real,         // real parts of the shear components
    double* gamma_imag          // imaginary parts of the shear components
  )
{
  const int ntheta = plan->ntheta;
  const int nphi = plan->nphi;
  const size_t radial_pairs = (size_t)ntheta*ntheta;
  const size_t triangles = radial_pairs*nphi;

  // Opening-angle resummation and projection, one triangle per
  // iteration. A triangle is one (theta1-bin, theta2-bin, phi-bin)
  // cell of the flattened output; pair indexes its radial block and
  // transpose exchanges theta1 and theta2 inside that block, which
  // the symmetric shortcut below needs.
  //
  // Each iteration reads the finished mode blocks, sums the finite
  // Fourier series in phi (the angles table already carries
  // cos/sin(M*phi) with the phi bin-average factor), and applies the
  // projection phase and the component convention. Iterations write
  // disjoint outputs, so a static schedule splits them evenly.
  #pragma omp parallel for num_threads(plan->workers) if(triangles > 1) \
      schedule(static)
  for (size_t triangle=0; triangle<triangles; triangle++) {
    const size_t pair = triangle/nphi;
    const int angle = triangle%nphi;
    const size_t transpose = (pair%ntheta)*ntheta+pair/ntheta;
    double real[4] = {0.0, 0.0, 0.0, 0.0};
    double imag[4] = {0.0, 0.0, 0.0, 0.0};

    if (plan->ordered_legs) {
      // General route: every signed M has its own stored block. The
      // real part of Gamma accumulates value*cos(M*phi) and the
      // imaginary part value*sin(M*phi); the table holds the angles
      // of |M|, so the sign flips the sine term only.
      for (int mode=-plan->mmax; mode<=plan->mmax; mode++) {
        const size_t mode_slot = mode+plan->mmax;
        const double* values = plan->modes+mode_slot*4*radial_pairs;
        const size_t offset = ((size_t)abs(mode)*nphi+angle)*2;
        const double sign = mode < 0 ? -1.0 : 1.0;
        for (int component=0; component<4; component++) {
          real[component] +=
              values[(size_t)component*radial_pairs+pair]
              *plan->angles[offset];
          imag[component] +=
              values[(size_t)component*radial_pairs+pair]
              *sign*plan->angles[offset+1];
        }
      }
    } else {
      // The fastnc main-branch transpose shortcut, valid when b_L is
      // symmetric under leg exchange. The fastnc paper's reflection
      // identities then tie negative to positive multipoles:
      //
      //   Gamma_0^(-M)(t1,t2) = Gamma_0^(M)(t2,t1)
      //   Gamma_1^(-M)(t1,t2) = Gamma_1^(M)(t2,t1)
      //   Gamma_2^(-M)(t1,t2) = Gamma_3^(M)(t2,t1)
      //   Gamma_3^(-M)(t1,t2) = Gamma_2^(M)(t2,t1),
      //
      // so the mode loop rebuilds every negative-M value from a
      // transposed positive-M block, with components 2 and 3 trading
      // places there.
      //
      // One storage detail carries over from the transform stage:
      // each block keeps component 1 at -M, so for component 1 the
      // roles of pair and transpose are exchanged relative to the
      // other components.
      //
      // The M = 0 terms below read components 0 and 2 through that
      // same transposed pattern and components 1 and 3 directly. At
      // M = 0 the identities make the transposed and direct values
      // agree for a leg-symmetric b_L, and this form mirrors the
      // fastnc main branch exactly.
      real[0] = plan->modes[transpose];
      real[1] = plan->modes[radial_pairs+pair];
      real[2] = plan->modes[3*radial_pairs+transpose];
      real[3] = plan->modes[3*radial_pairs+pair];

      for (int mode=1; mode<=plan->mmax; mode++) {
        const double* values = plan->modes+(size_t)mode*4*radial_pairs;
        // Gamma_mu^(+M) at this radial pair: components 0, 2 and 3
        // read their own entries directly, while component 1 reads
        // its block at the transposed pair because that block stores
        // the -M multipole.
        const double positive[4] = {values[pair],
          values[radial_pairs+transpose], values[2*radial_pairs+pair],
          values[3*radial_pairs+pair]};

        // Gamma_mu^(-M) through the identities above: component 0
        // transposes its own block, component 1 reads directly, and
        // components 2 and 3 read each other's transposed entries.
        const double negative[4] = {values[transpose],
          values[radial_pairs+pair], values[3*radial_pairs+transpose],
          values[2*radial_pairs+transpose]};
        const size_t offset = ((size_t)mode*nphi+angle)*2;

        // Pair the +M and -M terms of the Fourier series. The stored
        // multipoles are real, so the cosine collects their sum in
        // the real part and the sine their difference in the
        // imaginary part.
        for (int component=0; component<4; component++) {
          real[component] += (positive[component]+negative[component])
              *plan->angles[offset];
          imag[component] += (positive[component]-negative[component])
              *plan->angles[offset+1];
        }
      }
    }

    // Component order and sign of the output. fastnc reports
    // [Gamma_0, Gamma_1, Gamma_2, Gamma_3]; TreeCorr's natural
    // components equal -[Gamma_0, Gamma_1, Gamma_3, Gamma_2] in that
    // order, so convention 1 swaps the last two components through
    // the permutation and negates all four. The stored projection
    // phase then rotates each component as one complex
    // multiplication.
    const int permutation[4] = {0, 1, 3, 2};
    for (int output=0; output<4; output++) {
      const int component = plan->convention ? permutation[output] : output;
      const double sign = plan->convention ? -1.0 : 1.0;
      const size_t phase = ((size_t)component*triangles+triangle)*2;
      const double cosine = plan->phases[phase];
      const double sine = plan->phases[phase+1];
      gamma_real[(size_t)output*triangles+triangle] = sign
          *(real[component]*cosine-imag[component]*sine);
      gamma_imag[(size_t)output*triangles+triangle] = sign
          *(real[component]*sine+imag[component]*cosine);
    }
  }
}


// ---------------------------------------------------------------------------
// Turn bispectrum multipoles into the four natural components on
// every triangle of the plan's grid.
//
// Stage one computes, for each real-space multipole M, the coupling
// sum H_M = sum_L (-1)^L G_LM(psi) b_L of the section head, weights it
// by ell1^2 ell2^2, and runs the radial double-Bessel transforms that
// produce the component multipoles Gamma_mu^(M)(theta1,theta2). Stage
// two resums the finite Fourier series in the opening angle and
// applies the stored projection phase and component convention.
//
// Inputs: multipoles holds b_L on [lmax+1,nell,nell] in the
// convention ell3^2 = ell1^2 + ell2^2 - 2*ell1*ell2*mu stated in
// transform_3pcf.h. The outputs receive the [4,ntheta,ntheta,nphi]
// real and imaginary parts.
// Thread safety: one call owns the plan's scratch until it returns,
// so a plan serves one call at a time.
// ---------------------------------------------------------------------------
void transform_natural_3pcf(
  transform_plan_3pcf* plan, // owning geometry plan, one call at a time
  const double* multipoles, // [L,nell,nell], minus-cosine convention
  double* gamma_real, // [component,theta1,theta2,phi]
  double* gamma_imag // same shape
)
{
  if (!(NULL != plan
        && NULL != multipoles
        && NULL != gamma_real
        && NULL != gamma_imag)) {
    log_fatal("transform_3pcf: null array");
    exit(1);
  }

  transform_modes_3pcf(plan, multipoles);
  transform_angles_3pcf(plan, gamma_real, gamma_imag);
}


// ---------------------------------------------------------------------------
// Natural components contracted into real aperture-mass third moments.
//
// The aperture statistic weights the four components over every
// triangle (threepcf.c). This entry point computes the
// components into the plan's scratch, converts them to the TreeCorr
// convention the aperture weights expect, and runs the contraction
// for every filter triplet. Centroid projection is required because
// the aperture kernels describe centroid-projected shears.
// ---------------------------------------------------------------------------
void transform_aperture_3pcf(
  transform_plan_3pcf* plan, // owning centroid-projection plan
  const double* multipoles, // bispectrum multipoles from the caller
  const int nfilter, // ordered aperture triplets
  const double* weights_real, // TreeCorr real weights
  const double* weights_imag, // TreeCorr imaginary weights
  double* output // real aperture moments
)
{
  if (!(NULL != plan
        && 0 != plan->projection)) {
    log_fatal("transform_3pcf: aperture contraction requires centroid "
      "projection");
    exit(1);
  }

  const int triangles = plan->ntheta*plan->ntheta*plan->nphi;
  double* real = plan->gamma;
  double* imag = plan->gamma+4*(size_t)triangles;

  transform_natural_3pcf(plan, multipoles, real, imag);

  if (0 == plan->convention) {
    // The aperture weights follow TreeCorr, whose natural components
    // read -[Gamma_0, Gamma_1, Gamma_3, Gamma_2]. A fastnc-convention
    // plan therefore converts in place before the contraction; both
    // members of the exchanged pair are read before either is set.
    for (int index=0; index<triangles; index++) {
      for (int part=0; part<2; part++) {
        double* values = 0 == part ? real : imag;
        values[index] = -values[index];
        values[(size_t)triangles+index] =
            -values[(size_t)triangles+index];
        const double third = values[2*(size_t)triangles+index];
        values[2*(size_t)triangles+index] =
            -values[3*(size_t)triangles+index];
        values[3*(size_t)triangles+index] = -third;
      }
    }
  }

  aperture_apply_3pcf(nfilter, triangles, 1, weights_real, weights_imag,
      real, imag, output);
}


// ---------------------------------------------------------------------------
// Aperture moments straight from an axis-keyed physical grid.
//
// The physics grid holds bispectrum multipoles on its own axes; a
// query object interpolates them onto this plan's Fourier grid. The
// plan keeps the query and the b_L buffer so repeated calls reuse the
// geometry, then validates finiteness and hands the interpolated
// multipoles to the aperture contraction above.
// ---------------------------------------------------------------------------
void transform_aperture_grid_3pcf(
  transform_plan_3pcf* plan, // one caller owns this plan's mutable scratch
  const physics_grid_3pcf* grid, // immutable physical table for this call
  const int nfilter, // number of aperture filters in the weights
  const double* weights_real, // [filter,4,triangle], TreeCorr order
  const double* weights_imag, // matching imaginary weights
  double* output // [filter]
)
{
  if (!(plan
        && grid
        && weights_real
        && weights_imag
        && output
        && nfilter > 0)) {
    log_fatal("transform_3pcf: invalid prepared-grid aperture input");
    exit(1);
  }

  if (!physics_grid_query_matches_3pcf(plan->query, grid)) {
    physics_grid_query_destroy_3pcf(plan->query);
    plan->query = physics_grid_query_create_3pcf(grid, plan->nell, plan->ell);
  }

  if (!(physics_grid_query_lmax_3pcf(plan->query) == plan->lmax
        && physics_grid_query_nell_3pcf(plan->query) == plan->nell)) {
    log_fatal("transform_3pcf: projected-grid multipoles mismatch the "
      "transform plan");
    exit(1);
  }
  if (!((size_t)plan->nell <= (size_t)INT_MAX/(size_t)plan->nell)) {
    log_fatal("transform_3pcf: prepared-grid Fourier size overflow");
    exit(1);
  }
  const size_t pairs = (size_t)plan->nell*plan->nell;
  if (!((size_t)(plan->lmax + 1) <= (size_t)INT_MAX/pairs)) {
    log_fatal("transform_3pcf: prepared-grid multipole size overflow");
    exit(1);
  }

  const size_t count = (size_t)(plan->lmax + 1)*pairs;
  if (NULL == plan->grid_multipoles) {
    plan->grid_multipoles = calloc1d((int)count);
  }

  // Keeping this buffer between calls reuses the allocation only: the
  // query overwrites the entire prediction even when geometry,
  // intrinsic-alignment settings or source bins agree with the
  // previous call.
  physics_grid_query_evaluate_3pcf(plan->query, grid, 0, plan->grid_multipoles);

  int finite = 1;
  #pragma omp parallel for num_threads(plan->workers) if(count > 4096) \
      reduction(&:finite) schedule(static)
  for (size_t index=0; index<count; index++) {
    finite &= isfinite(plan->grid_multipoles[index]) ? 1 : 0;
  }

  // The reduction combines integer validity flags only. No
  // floating-point sum is reordered; the interpolation and the
  // transforms behind it are unchanged by the worker count.
  if (!(finite)) {
    log_fatal("transform_3pcf: nonfinite prepared-grid multipoles");
    exit(1);
  }

  transform_aperture_3pcf(plan, plan->grid_multipoles, nfilter,
      weights_real, weights_imag, output);
}
