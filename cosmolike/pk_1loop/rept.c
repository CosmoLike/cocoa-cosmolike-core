#include <complex.h>
#include <fftw3.h>
#include <gsl/gsl_sf_gamma.h>
#include <gsl/gsl_spline.h>
#include <limits.h>
#include <math.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "cosmolike/basics.h"
#include "log.c/src/log.h"
#include "rept.h"

// ---------------------------------------------------------------------------
// One-loop galaxy power spectrum in redshift space, in the resummed
// Eulerian perturbation theory (REPT) of Chen, Vlah & White (2020),
// JCAP 07, 062, doi:10.1088/1475-7516/2020/07/062.
//
// The kernels port a public reference code, called "the release" in this
// file: velocileptors for the loops and cosmoprimo for the BAO filter and
// sigma_8, as combined in the DESI DR1 full-shape likelihood. Their
// licenses are LICENSE.velocileptors and LICENSE.cosmoprimo.
//
// The caller (rept_interface.cpp) runs the stages in this order:
//
//   peakaverage_rept       split P(k) into a smooth part and BAO wiggles
//   continue_rept_power    extend P(k) past its grid with power laws
//   sigma8_rept            rms fluctuation in 8 Mpc/h spheres (FFTLog)
//   pt_rept_moments        31 one-loop moment rows at the anchor redshift
//   multipoles_rept_grid   BAO damping, AP remapping and the Legendre
//                          projection onto 19 basis columns
//
// Units, shared by every routine in this file:
//
//   k, kout          = wavenumbers in h/Mpc
//   q, r, R, rbao    = separations in Mpc/h
//   P(k)             = power in (Mpc/h)^3
//   rdrag_mpc        = sound horizon at baryon drag r_d, in Mpc (no h)
//
// Glossary:
//
//   one-loop = first correction to linear theory, second order in the
//              linear power P_lin (linear terms are called "tree")
//   BAO      = baryon acoustic oscillations, the wiggles in P(k)
//   EH       = the no-wiggle transfer function of Eisenstein & Hu (1998),
//              arXiv:astro-ph/9709112: the smooth reference shape
//   EPT      = Eulerian perturbation theory: density and velocity are
//              expanded at fixed positions in space
//   REPT     = EPT with infrared resummation: large-scale displacements
//              damp the BAO wiggles by exp(-S), S ~ k^2 Sigma^2 / 2
//   AP       = Alcock-Paczynski effect: a wrong fiducial cosmology
//              stretches the observed k along and across the line of sight
//   FFTLog   = integral transform on a log-spaced grid: an FFT expands
//              the input in powers k^(tilt + i omega), each power has an
//              analytic Bessel (Mellin) integral, and an inverse FFT sums
//   ringing  = spurious oscillations caused by the periodic FFT
//   tracer   = one galaxy sample at one effective redshift
//   anchor   = the first (lowest) tracer redshift: the loops are computed
//              there once and scaled to other redshifts by D^4
//   full     = computed from the full linear power, wiggles included
//   smooth   = computed from its no-wiggle part
//
// sigma8_rept and pt_rept_moments keep FFT state in file-scope structs
// (norm, rept). Call them serially; pt_rept_moments and
// multipoles_rept_grid run their own OpenMP loops.
// ---------------------------------------------------------------------------

// ===========================================================================
// [SECTION] ALIGNED SCRATCH ROWS
// ===========================================================================

// One 64-byte-aligned row, in elements. Check its byte size before
// multiplying by the span of a row. malloc1d_generic checks all rows.
static inline size_t pk_scratch_stride(
    size_t count,        // elements in an unpadded row
    size_t element_size  // bytes per element
  )
{
  const size_t align = 64;
  if (!element_size || align % element_size) {
    log_fatal("REPT: element size %zu must divide 64 bytes", element_size);
    exit(EXIT_FAILURE);
  }
  const size_t elements = align / element_size;
  if (count > (SIZE_MAX - align) / element_size) {
    log_fatal("REPT: scratch row size overflow");
    exit(EXIT_FAILURE);
  }
  return ((count + elements - 1) / elements) * elements;
}

// The few pointer assignments for a small matrix require no OpenMP team.
// The caller frees rows[0], the only owning pointer.
static inline void pk_scratch_rows(
    double** rows,  // output pointers to aligned rows
    int nrows,      // number of rows
    int cols        // elements used in each row
  )
{
  const size_t stride = pk_scratch_stride((size_t)cols, sizeof(double));
  rows[0] = malloc1d_generic((size_t)nrows, stride * sizeof(double));
  for (int i = 1; i < nrows; i++) {
    rows[i] = rows[0] + (size_t)i * stride;
  }
}



// ===========================================================================
// [SECTION] BAO SMOOTHING AND POWER CONTINUATION
// ===========================================================================

// The peak-average filter and the spherical top-hat normalization follow
// cosmoprimo (LICENSE.cosmoprimo). The endpoint continuation of the EPT
// input follows velocileptors (LICENSE.velocileptors).

// Node indices of the BAO maxima and minima of P/P_EH for the release's
// fiducial cosmology, on its 1024-node grid
//
//   k_i = 10^(-7 + 9 i/1023) h/Mpc,   i = 0..1023.
//
// The extrema lie between i = 590 (k ~ 0.016 h/Mpc) and i = 761
// (k ~ 0.5 h/Mpc). Both envelopes also use the broadband nodes [0,455)
// (k < 1e-3 h/Mpc) and [795,1024) (k > 0.98 h/Mpc), free of wiggles.
//
// Only the node indices are fixed. The amplitude, EH broadband shape and
// acoustic dilation are computed at the trial cosmology.
static const int maxima[] = {611, 667, 697, 716, 730, 741, 750, 758};
static const int minima[] = {590, 644, 685, 707, 723, 736, 746, 754, 761};

// peakaverage_rept: the no-wiggle (smooth) power by the peak-average
// method (Brieden et al. 2022, arXiv:2204.11868, as simplified in
// cosmoprimo). Parameters and units are listed in rept.h.
//
// - Divide P by the EH no-wiggle shape: the ratio P/P_EH varies slowly
//   apart from the BAO wiggles.
// - Upper envelope: a cubic through ln(P/P_EH) at the BAO maxima and the
//   broadband nodes. Lower envelope: the same through the minima.
// - The smooth ratio is the mean of the two envelopes in linear power;
//   multiply it back by P_EH.
//
// Side effects: none (local scratch only). Thread-safe.
void peakaverage_rept(
    int n,                // number of log-spaced samples
    const double* k,      // input wavenumbers [n] in h/Mpc
    const double* power,  // linear power [n] in (Mpc/h)^3
    double h,             // H0 in units of 100 km/s/Mpc
    double omega_cb,      // cold matter and baryon density fraction
    double omega_b,       // baryon density fraction
    double ns,            // primordial spectral index
    double rdrag_mpc,     // drag sound horizon in Mpc
    double* smooth        // no-wiggle power [n] in (Mpc/h)^3
  )
{
  if (n < 4 || !k || !power || !smooth) {
    log_fatal("peakaverage_rept: need buffers and at least four nodes");
    exit(EXIT_FAILURE);
  }

  if (!(h > 0.0) || !(omega_cb > 0.0) || !(omega_b > 0.0) ||
      !(omega_b <= omega_cb) || !(rdrag_mpc > 0.0) ||
      !isfinite(h) || !isfinite(omega_cb) || !isfinite(omega_b) ||
      !isfinite(ns) || !isfinite(rdrag_mpc)) {
    log_fatal("peakaverage_rept: invalid cosmology inputs");
    exit(EXIT_FAILURE);
  }
  for (int i = 0; i < n; i++) {
    if (!(k[i] > 0.0) || !isfinite(k[i]) ||
        !(power[i] > 0.0) || !isfinite(power[i]) ||
        (i > 0 && !(k[i] > k[i-1]))) {
      log_fatal("peakaverage_rept: invalid power grid at %d", i);
      exit(EXIT_FAILURE);
    }
  }

  // PHYSICAL DERIVATION & LOGIC FLOW
  //
  // Divide out the Eisenstein-Hu shape (Eisenstein & Hu 1998,
  // arXiv:astro-ph/9709112) so the acoustic oscillations sit on a slowly
  // varying background. Fit the peaks and troughs separately, average in
  // linear power, then restore the shape.
  const double temperature_K = 2.7255;
  // Fiducial sound horizon at baryon drag of the release, r_d h in Mpc/h.
  const double fiducial_drag = 99.08067011054665;
  const int low_nodes = 455;
  const int high_start = 795;
  const int fiducial_nodes = 1024;
  const int high_nodes = fiducial_nodes - high_start;
  const double log10k_min = -7.;
  const double decades = 9.;

  // The release's EH continuum uses cold matter plus baryons in omega_m.
  // The fitting formula for the drag scale here controls T_EH(k); the
  // independently supplied sound horizon dilates the fiducial BAO extrema.
  const double omega_cb_h2 = omega_cb * h * h;
  const double omega_b_h2 = omega_b * h * h;
  const double baryon_fraction = omega_b_h2 / omega_cb_h2;
  const double theta2 = (temperature_K / 2.7) * (temperature_K / 2.7);
  const double theta4 = theta2 * theta2;
  // The Eisenstein-Hu fit needs the matter-radiation equality and drag
  // redshifts and the baryon loading R = 3 rho_b/(4 rho_gamma), the
  // baryon inertia relative to the photons:
  //
  //   R(z) = 31500 omega_b h^2 / [theta^4 (1 + z)],  theta = T_CMB / 2.7 K.
  //
  // "sound" is the fitted sound horizon s at drag, in Mpc.
  const double one_plus_z_eq = 2.5e4 * omega_cb_h2 / theta4;
  const double k_eq = 0.0746 * omega_cb_h2 / theta2;
  const double eh_b1 =
      0.313 * pow(omega_cb_h2, -0.419) * (1 + 0.607 * pow(omega_cb_h2, 0.674));
  const double eh_b2 = 0.238 * pow(omega_cb_h2, 0.223);
  const double z_drag = 1345 * pow(omega_cb_h2, 0.251) /
                        (1 + 0.659 * pow(omega_cb_h2, 0.828)) *
                        (1 + eh_b1 * pow(omega_b_h2, eh_b2));
  const double R_drag = 31500.0 * omega_b_h2 / (theta4 * (1 + z_drag));
  const double R_eq = 31500.0 * omega_b_h2 / (theta4 * one_plus_z_eq);
  const double sound = 2.0 / (3 * k_eq) * sqrt(6 / R_eq)
      * log((sqrt(1 + R_drag) + sqrt(R_drag + R_eq)) / (1 + sqrt(R_eq)));
  // The baryon fraction suppresses the broadband transfer through alpha.
  // The fitted sound horizon s sets the scale of this transition in the
  // effective shape parameter ("shape" below):
  //
  //   Gamma_eff = omega_cb h^2 [alpha + (1 - alpha)/(1 + (0.43 k s)^4)].
  const double alpha =
      1 - 0.328 * log(431 * omega_cb_h2) * baryon_fraction +
      0.38 * log(22.3 * omega_cb_h2) * baryon_fraction * baryon_fraction;
  // Convert the supplied sound horizon to Mpc/h before comparing
  // it with the fixed fiducial peak grid in the same units.
  const double dilation = rdrag_mpc * h / fiducial_drag;
  double* data[5];
  pk_scratch_rows(data, 5, n);
  double* lnk = data[0];
  double* lnratio = data[1];
  double* continuum = data[2];
  double* upper = data[3];
  double* lower = data[4];
  // Each input k is in h/Mpc. Divide P by the smooth EH shape
  // P_EH = k^ns T_EH(k)^2 so interpolation follows BAO peaks rather
  // than the broadband tilt.
  for (int i = 0; i < n; i++) {
    const double k_mpc = k[i] * h;
    const double shape =
        omega_cb_h2 *
        (alpha + (1 - alpha) / (1 + pow(0.43 * k_mpc * sound, 4)));
    const double q = k_mpc * theta2 / shape;
    const double ln_eh_L0 = log(2 * exp(1.0) + 1.8 * q);
    const double transfer =
        ln_eh_L0 / (ln_eh_L0 + (14.2 + 731 / (1 + 62.5 * q)) * q * q);
    // An overall normalization of P_EH cancels in both envelopes.
    continuum[i] = pow(k[i], ns) * transfer * transfer;
    lnk[i] = log(k[i]);
    lnratio[i] = log(power[i] / continuum[i]);
  }

  // side = 0 builds the upper envelope (eight maxima), side = 1 the
  // lower one (nine minima). Each knot list is: broadband nodes
  // [0,455), then the extrema, then broadband nodes [795,1024).
  //
  // The acoustic dilation (r_d h)/(r_d h)_fid moves the fiducial extrema
  // to the trial cosmology. On the broadband nodes it ramps linearly back
  // to one, so the filter endpoints 1e-7 and 100 h/Mpc never move.
  for (int side = 0; side < 2; side++) {
    const int* peaks = side ? minima : maxima;
    const int npeak = side ? sizeof(minima) / sizeof(minima[0])
                           : sizeof(maxima) / sizeof(maxima[0]);
    const int nodes = low_nodes + npeak + high_nodes;
    double* lnk_knots = malloc1d(nodes);
    double* lnratio_knots = malloc1d(nodes);
    for (int i = 0; i < nodes; i++) {
      int index;
      double scale;
      if (i < low_nodes) {
        index = i;
        scale = 1 + (dilation - 1) * i / (low_nodes - 1);
      } else if (i < low_nodes + npeak) {
        index = peaks[i - low_nodes];
        scale = dilation;
      } else {
        const int j = i - low_nodes - npeak;
        index = high_start + j;
        scale = dilation + (1 - dilation) * j / (high_nodes - 1);
      }
      // The fiducial log grid spans 10^-7 to 10^2 h/Mpc.
      // Subtract ln(scale) so k_new * r_d = k_fid * r_d,fid.
      lnk_knots[i] =
          log(10.) * (log10k_min + decades * index / (fiducial_nodes - 1.))
          - log(scale);
      if (i && !(lnk_knots[i] > lnk_knots[i - 1])) {
        log_fatal("peakaverage_rept: acoustic dilation %g reverses knots",
                  dilation);
        exit(EXIT_FAILURE);
      }
    }
    // Two spline passes. First, read ln(P/P_EH) at the knots from the
    // input grid. Second, draw a cubic through those knot values alone and
    // evaluate it on the input grid: it skips the other side's extrema,
    // so it traces the upper (maxima) or the lower (minima) envelope.
    interpolate_rept_spline(n, lnk, lnratio, nodes, lnk_knots, lnratio_knots);
    interpolate_rept_spline(nodes, lnk_knots, lnratio_knots, n, lnk,
                            side ? lower : upper);
    free(lnratio_knots);
    free(lnk_knots);
  }
  // Average the two fitted envelopes in linear power, then
  // restore the broadband EH shape divided out above.
  for (int i = 0; i < n; i++) {
    smooth[i] = 0.5 * (exp(upper[i]) + exp(lower[i])) * continuum[i];
    if (!(smooth[i] > 0) || !isfinite(smooth[i])) {
      log_fatal("peakaverage_rept: invalid smooth power at k=%g", k[i]);
      exit(EXIT_FAILURE);
    }
  }
  free(data[0]);
}

void continue_rept_power(
    int n,               // number of input nodes
    const double* k,     // input wavenumbers [n] in h/Mpc
    const double* p,     // input linear power [n] in (Mpc/h)^3
    int nout,            // number of requested nodes
    const double* kout,  // target wavenumbers [nout] in h/Mpc
    double* out          // continued power [nout] in (Mpc/h)^3
  )
{
  if (n < 3 || nout < 1 || !k || !p || !kout || !out
      || !isfinite(p[0]) || !isfinite(p[n - 1])
      || p[0] <= 0. || p[n - 1] <= 0.) {
    log_fatal("continue_rept_power: invalid grid, buffer or endpoint power");
    exit(EXIT_FAILURE);
  }

  for (int i = 0; i < n; i++) {
    if (!(k[i] > 0.0) || !isfinite(k[i]) || !isfinite(p[i]) ||
        (i > 0 && !(k[i] > k[i-1]))) {
      log_fatal("continue_rept_power: invalid source grid at %d", i);
      exit(EXIT_FAILURE);
    }
  }
  for (int i = 0; i < nout; i++) {
    if (!(kout[i] > 0.0) || !isfinite(kout[i])) {
      log_fatal("continue_rept_power: invalid target k at %d", i);
      exit(EXIT_FAILURE);
    }
  }

  // A natural cubic in P(ln k) gives the logarithmic slopes at each
  // endpoint. These same slopes define the exterior power-law
  // continuation, for example below the first node
  //
  //   P(k) = P(k_0) (k/k_0)^low_slope,  low_slope = (dP/d ln k)/P at k_0.
  double* lnk = malloc1d(n);
  for (int i = 0; i < n; i++) {
    lnk[i] = log(k[i]);
  }
  gsl_spline* spline = gsl_spline_alloc(gsl_interp_cspline, n);
  gsl_interp_accel* lookup = gsl_interp_accel_alloc();
  if (!spline || !lookup || gsl_spline_init(spline, lnk, p, n)) {
    log_fatal("continue_rept_power: cannot prepare GSL spline for %d nodes", n);
    exit(EXIT_FAILURE);
  }
  const double low_slope = gsl_spline_eval_deriv(spline, lnk[0], lookup) / p[0];
  const double high_slope =
      gsl_spline_eval_deriv(spline, lnk[n - 1], lookup) / p[n - 1];
  for (int i = 0; i < nout; i++) {
    if (kout[i] <= k[0]) {
      out[i] = p[0] * pow(kout[i] / k[0], low_slope);
    } else if (kout[i] >= k[n - 1]) {
      out[i] = p[n - 1] * pow(kout[i] / k[n - 1], high_slope);
    } else {
      out[i] = gsl_spline_eval(spline, log(kout[i]), lookup);
    }
  }
  gsl_interp_accel_free(lookup);
  gsl_spline_free(spline);
  free(lnk);
}



// ===========================================================================
// [SECTION] SPHERICAL TOP-HAT NORMALIZATION
// ===========================================================================

// File-scope FFT state of sigma8_rept, rebuilt when the sample count n
// changes and freed by reset_rept_sigma8.
static struct {
  int count; // samples before padding
  int padded; // real FFT length
  double* real; // zero-padded integrand and inverse result
  double* r; // dual radii [Mpc/h]
  double* pre; // k weights including the Fourier measure
  double* post; // radius weights and inverse FFT normalization
  fftw_complex* freq; // nonnegative Fourier modes
  fftw_complex* kernel; // squared top-hat transform
  fftw_plan forward; // real input to Fourier modes
  fftw_plan backward; // Fourier modes to variance
} norm;

void reset_rept_sigma8(void)
{
  if (norm.forward) {
    fftw_destroy_plan(norm.forward);
  }
  if (norm.backward) {
    fftw_destroy_plan(norm.backward);
  }
  fftw_free(norm.freq);
  fftw_free(norm.real);
  fftw_free(norm.kernel);
  free(norm.r);
  free(norm.pre);
  free(norm.post);
  memset(&norm, 0, sizeof(norm));
}

// tophat_mellin: the FFTLog kernel of the squared top-hat window at the
// Fourier frequency omega conjugate to ln k. Returns M(3/2 + i omega).
static double complex tophat_mellin(double omega)
{
  // PHYSICAL DERIVATION & LOGIC FLOW
  //
  // W(x) = 3 j_1(x)/x is the Fourier transform of a spherical top-hat.
  // Written in d ln k, sigma^2(R) lets us expand the power in Fourier
  // modes of ln k. With x = kR the window contributes one integral per
  // mode:
  //
  //   M(z) = integral_0^inf dx x^(z-1) W(x)^2.
  //
  // At z = 3/2 + i omega it has the closed form
  //
  //   M(z) = (9 sqrt(pi)/4) (z - 2)/(z - 6)
  //          * Gamma((z - 4)/2) / Gamma((5 - z)/2).
  //
  // Here j_1(x) = sqrt(pi/(2x)) J_(3/2)(x). Integrating its square and
  // using Gamma(a+1) = a Gamma(a) gives the ratio above. The Gamma
  // arguments are -1.25 + i omega/2 and 1.75 - i omega/2.
  const double complex z = 1.5 + I * omega;
  gsl_sf_result ln_abs_num;
  gsl_sf_result arg_num;
  gsl_sf_result ln_abs_den;
  gsl_sf_result arg_den;
  if (gsl_sf_lngamma_complex_e(-1.25, 0.5 * omega, &ln_abs_num, &arg_num)
      || gsl_sf_lngamma_complex_e(1.75, -0.5 * omega, &ln_abs_den, &arg_den)) {
    log_fatal("sigma8_rept: failed top-hat Mellin coefficient at %g", omega);
    exit(EXIT_FAILURE);
  }
  return 2.25 * sqrt(M_PI) * (z - 2.) / (z - 6.) *
         cexp(ln_abs_num.val - ln_abs_den.val +
              I * (arg_num.val - arg_den.val));
}

// sigma8_rept: the rms, in spheres of radius R = 8 Mpc/h, of the field
// whose power spectrum is power: sigma(R) = sqrt(sigma^2(R)), with
// sigma^2(R) the top-hat variance written in the block below. The cold
// matter power gives sigma_8; the velocity-divergence power
// P_theta = f^2 P_cb gives f sigma_8 (rept_interface.cpp calls it for
// both). The method follows cosmoprimo (see the file header).
//
// One FFTLog pass gives sigma^2 at every radius of the dual grid:
//   - a forward FFT expands k^(3/2) P(k)/(2 pi^2) in powers k^(i omega)
//     of the log grid;
//   - each power integrates against the squared top-hat window in closed
//     form, the Mellin coefficient M(3/2 + i omega) of tophat_mellin;
//   - an inverse FFT sums the modes, and a cubic spline reads the result
//     at 8 Mpc/h.
//
// Parameters:
//   n     = number of k samples, 4 <= n <= INT_MAX/4 (fatal otherwise)
//   power = [n] power in (Mpc/h)^3 on the fixed grid
//           k_i = k_min (k_max/k_min)^(i/(n-1)), i = 0..n-1, with
//           k_min = 1e-7 h/Mpc and k_max = 100 h/Mpc. The grid is not an
//           argument: the caller samples on exactly this grid (knorm in
//           rept_interface.cpp).
//
// Returns:
//   sigma(8 Mpc/h), dimensionless
//
// The weights, the Mellin kernel and the FFTW plans stay in the
// file-scope struct norm and are rebuilt only when n changes; a call
// inside an OpenMP parallel region is fatal.
double sigma8_rept(
    int n,               // number of log-spaced samples
    const double* power  // linear input spectrum [n] in (Mpc/h)^3
  )
{
#ifdef _OPENMP
  if (omp_in_parallel()) {
    log_fatal("sigma8_rept: shared FFT plans require a serial caller");
    exit(EXIT_FAILURE);
  }
#endif
  if (NULL == power || n < 4 || n > INT_MAX / 4) {
    log_fatal("sigma8_rept: missing power or invalid grid count %d", n);
    exit(EXIT_FAILURE);
  }
  for (int i = 0; i < n; i++) {
    if (!isfinite(power[i]) || power[i] < 0.0) {
      log_fatal("sigma8_rept: invalid input power at index %d", i);
      exit(EXIT_FAILURE);
    }
  }
  // PHYSICAL DERIVATION & LOGIC FLOW
  //
  // The variance in spheres of radius R is
  //
  //   sigma^2(R) = integral d ln k  k^3 P(k)/(2 pi^2)  W(kR)^2.
  //
  // FFTLog gives the variance at all radii r_i of the dual grid at once.
  // Read the spline at 8 Mpc/h, then take the square root.
  const double radius_mpc_h = 8.;
  const double k_min = 1.e-7;
  const double k_max = 100.;
  const double k_ratio = 1.e9;  // k_max / k_min

  if (norm.count != n) {
    reset_rept_sigma8();
    int padded = 1;
    while (padded < 2 * n) {
      padded *= 2;
    }
    const double delta = log(k_ratio) / (n - 1);
    // At the Nyquist frequency pi/delta (the highest frequency the grid
    // resolves), the kernel phase fixes the reciprocal-grid shift lnxy so
    // the periodic FFT rings less.
    const double lnxy = delta / M_PI * carg(tophat_mellin(M_PI / delta));
    norm.count = n;
    norm.padded = padded;
    norm.real = fftw_alloc_real(padded);
    norm.freq = fftw_alloc_complex(padded / 2 + 1);
    norm.kernel = fftw_alloc_complex(padded / 2 + 1);
    norm.r = malloc1d(n);
    norm.pre = malloc1d(n);
    norm.post = malloc1d(n);
    if (!norm.real || !norm.freq || !norm.kernel) {
      log_fatal("sigma8_rept: FFTW allocation failed");
      exit(EXIT_FAILURE);
    }
    norm.forward =
        fftw_plan_dft_r2c_1d(padded, norm.real, norm.freq, FFTW_ESTIMATE);
    norm.backward =
        fftw_plan_dft_c2r_1d(padded, norm.freq, norm.real, FFTW_ESTIMATE);
    if (!norm.forward || !norm.backward) {
      log_fatal("sigma8_rept: FFTW planning failed");
      exit(EXIT_FAILURE);
    }
    for (int j = 0; j <= padded / 2; j++) {
      const double omega = (2. * M_PI / padded / delta) * j;
      norm.kernel[j] = tophat_mellin(omega) * cexp(-I * omega * lnxy);
    }
    // Tilt by k^(3/2) before the FFT and remove r^(3/2)
    // afterward; 1/(2 pi^2) is the variance Fourier measure.
    // The dual radii run against the k grid,
    //
    //   r_i k_(n-1-i) = exp(lnxy - delta),
    //
    // a constant set by the low-ringing shift lnxy.
    for (int i = 0; i < n; i++) {
      const double k = exp(log(k_min) + delta * i);
      const double r = exp(lnxy - delta - log(k_max) + delta * i);
      norm.pre[i] = k * sqrt(k) / (2 * M_PI * M_PI);
      norm.r[i] = r;
      norm.post[i] = 1. / (padded * r * sqrt(r));
    }
  }

  // Only the weights and plans survive a change of input power.
  const int padded = norm.padded;
  const int left = (padded - n) / 2;
  memset(norm.real, 0, padded * sizeof(double));
  for (int i = 0; i < n; i++) {
    norm.real[left + i] = norm.pre[i] * power[i];
  }
  fftw_execute(norm.forward);
  // Conjugating the product reflects the inverse buffer, index
  // j -> padded - j. This pairs output i with the increasing radius
  // r_i ~ 1/k_(n-1-i). The input sat in [left, left + n), so the
  // reflected samples begin after the right padding, at padded-n-left.
  for (int j = 0; j <= padded / 2; j++) {
    norm.freq[j] = conj(norm.freq[j] * norm.kernel[j]);
  }
  fftw_execute(norm.backward);
  double* variance = norm.real + (padded - n - left);
  for (int i = 0; i < n; i++) {
    variance[i] *= norm.post[i];
  }
  double value;
  interpolate_rept_spline(n, norm.r, variance, 1, &radius_mpc_h,
                          &value);
  if (!(value > 0.) || !isfinite(value)) {
    log_fatal("sigma8_rept: invalid top-hat variance %g", value);
    exit(EXIT_FAILURE);
  }
  return sqrt(value);
}



// ===========================================================================
// [SECTION] ONE-LOOP DENSITY AND VELOCITY MOMENTS
// ===========================================================================

// REPT one-loop density and velocity moments, following the Eulerian
// implementation of Chen, Vlah & White (2020),
// doi:10.1088/1475-7516/2020/07/062. See LICENSE.velocileptors.

// Starting rows of the seven moment families in each [31][nk] anchor
// table. rept.h lists the bias coefficient of every row.
enum {
  DENSITY = 0,  // rows 0-6: density P_delta
  VELOCITY = 7, // rows 7-13: mean pairwise velocity V
  DISP0 = 14,   // rows 14-18: velocity dispersion, isotropic part S_0
  DISP2 = 19,   // rows 19-23: velocity dispersion, quadrupole part S_2
  THIRD1 = 24,  // rows 24-25: third velocity moment, mu^1 part G_1
  THIRD3 = 26,  // rows 26-27: third velocity moment, mu^3 part G_3
  FOURTH = 28   // rows 28-30: fourth velocity moment, mu^0, mu^2, mu^4
};

// The loop integrals use radial correlations of the regulated power,
//
//   xi_l^m(q) = integral dk k^(2+m) P(k) j_l(kq)/(2 pi^2),
//
// with j_l the spherical Bessel function of order l. Each name records
// l and m: m = -2 weights large scales (displacements), m = +1 small ones.
enum rept_correlation {
  XI00,   // l=0, m=0: ordinary density correlation
  XI20,   // l=2, m=0: density quadrupole
  XI40,   // l=4, m=0: density hexadecapole
  XI0M2,  // l=0, m=-2: displacement trace input
  XI2M2,  // l=2, m=-2: displacement anisotropy input
  XI1M1,  // l=1, m=-1: density-displacement input
  XI3M1,  // l=3, m=-1: higher angular contraction
  XI11,   // l=1, m=1: extra factor k; pairs with XI1M1 in Q2, Q5
  XI31,   // l=3, m=1: extra factor k; pairs with XI3M1 in Q2, Q5
  REPT_NXI
};

// Each term is formed at separation q, then transformed to k.
// Subscripts on P2-P4 and U2/SHEAR give the Bessel order l of that
// inverse transform. The families:
//
// - B2B2, B2BS, BSBS: Gaussian pairings of the quadratic bias operators
//   (density squared and tidal squared).
// - Q terms: products of two correlations, i.e. convolutions of two
//   linear spectra (the P_22-type loop).
// - R terms: one correlation; after the transform they multiply P(k)
//   (the P_13-type loop).
// - P_n terms: n factors of the displacement field (X and Y contain
//   two, U one); they multiply k^n.
// - U2, SHEAR, GAMMA_TRACE_U1, KAPPA: the velocity-moment contractions.
enum rept_term {
  B2B2,          // quadratic density x quadratic density
  B2BS,          // quadratic density x tidal bias
  BSBS,          // tidal bias x tidal bias
  Q1,            // squares of even correlations; matter loop
  Q2,            // even squares + l=1,3 cross products; matter loop
  Q5,            // even squares + l=1,3 cross products; b1 loop
  R10,           // xi_0^0 divided by 4 pi q
  R12,           // xi_2^0 divided by 4 pi q
  R14,           // xi_4^0 divided by 4 pi q
  R21,           // xi_1^-1 divided by 4 pi q
  R23,           // xi_3^-1 divided by 4 pi q
  P1_B1B2,       // first-order displacement x density bias
  P1_B1BS,       // first-order displacement x tidal bias
  P2_0,          // two displacement factors, l=0
  P2_2,          // two displacement factors, l=2
  P3_1,          // three displacement factors, l=1
  P3_3,          // three displacement factors, l=3
  P4_0,          // four displacement factors, l=0
  P4_2,          // four displacement factors, l=2
  P4_4,          // four displacement factors, l=4
  Q8,            // xi_0^0 and xi_2^0 squares; b2 velocity term
  QS2,           // weighted even-correlation squares; bs velocity term
  U2_0,          // displacement-bias square, l=0
  U2_2,          // displacement-bias square, l=2
  SHEAR_0,       // tidal-velocity square, l=0
  SHEAR_2,       // tidal-velocity square, l=2
  GAMMA_TRACE_U1, // third-moment trace with bias
  KAPPA_A0,      // rank-four X/Y contraction A
  KAPPA_B0,      // rank-four X/Y contraction B, l=0
  KAPPA_B2,      // rank-four X/Y contraction B, l=2
  REPT_NTERM
};

// File-scope workspace of pt_rept_moments. rept_prepare rebuilds it when
// n, kmin, kmax or the thread count change; reset_pt_rept frees it.
typedef struct {
  int n; // physical samples per row
  int padded; // length of each real transform
  int pad_left; // leading zeros in an input row
  int workers; // number of private FFT buffers
  size_t complex_stride; // complex elements per padded frequency row
  size_t row_stride; // doubles per aligned physical row
  double kmin; // smallest wavenumber [h/Mpc]
  double kmax; // largest wavenumber [h/Mpc]
  double* k; // wavenumbers [h/Mpc]
  double* q; // separations [Mpc/h]
  double* real; // real transform buffers by worker
  fftw_complex* freq; // complex modes by worker
  fftw_complex* kernel; // one Mellin kernel per Bessel order
  // For each Bessel order, the low-ringing dual grid differs by one
  // constant log shift. These maps interpolate linearly in physical q/k.
  int offset[5]; // integer displacement in grid cells
  double fraction[5]; // interpolation weights in physical coordinates
  double shift[5]; // multiplicative shift of the dual grid
  double* fields;   // [full/smooth][correlation][n]
  double* products; // [full/smooth][inverse Hankel term][n]
  double* moments;  // [full/smooth][31][n], before exterior interpolation
  double* weights;  // [k/q][three tilts][input/output][n]
  double* preg;     // both regulated spectra on the internal k grid
  fftw_plan forward; // shared plan for independent forward transforms
  fftw_plan inverse; // shared plan for independent inverse transforms
} rept_workspace;

static rept_workspace rept;

void reset_pt_rept(void)
{
  if (NULL != rept.forward) {
    fftw_destroy_plan(rept.forward);
  }
  if (NULL != rept.inverse) {
    fftw_destroy_plan(rept.inverse);
  }
  fftw_free(rept.freq);
  fftw_free(rept.real);
  fftw_free(rept.kernel);
  free(rept.k);
  free(rept.q);
  free(rept.moments);
  free(rept.weights);
  free(rept.preg);
  free(rept.fields);
  free(rept.products);
  rept = (rept_workspace){0};
}

// rept_mellin: the FFTLog kernel of a spherical Bessel transform of order
// ell, for the input power k^z with z = tilt + i omega. Returns U_l(z).
//
// PHYSICAL DERIVATION & LOGIC FLOW
//
// A radial Fourier transform integrates j_l(kq) against a power of k.
// In ln k, a mode k^z transforms by the Mellin factor
//
//   U_l(z) = sqrt(pi) 2^(z-2) Gamma[(l + z)/2] / Gamma[(3 + l - z)/2].
//
// Its phase at the highest frequency sets the low-ringing reciprocal
// grid; the weights in rept_prepare remove the tilt.
static double complex rept_mellin(
    int ell,      // spherical Bessel order
    double tilt,  // real part of the Mellin exponent
    double omega  // frequency conjugate to ln(k)
  )
{
  gsl_sf_result ln_abs_num;
  gsl_sf_result ln_abs_den;
  gsl_sf_result arg_num;
  gsl_sf_result arg_den;
  if (gsl_sf_lngamma_complex_e((ell + tilt) * 0.5, omega * 0.5,
                               &ln_abs_num, &arg_num)
      || gsl_sf_lngamma_complex_e((3 + ell - tilt) * 0.5, -omega * 0.5,
                                  &ln_abs_den, &arg_den)) {
    log_fatal("pt_rept: invalid Mellin coefficient at ell=%d frequency=%g", ell,
              omega);
    exit(EXIT_FAILURE);
  }
  const double phase = omega * log(2.0) + arg_num.val - arg_den.val;
  const double norm = sqrt(M_PI)
      * exp((tilt - 2.0) * log(2.0) + ln_abs_num.val - ln_abs_den.val);
  return norm * (cos(phase) + I * sin(phase));
}

// rept_prepare: build the FFTLog geometry of the loop transforms.
//
// Parameters:
//   n          = samples on the log grid, k_i = kmin (kmax/kmin)^(i/(n-1))
//   kmin, kmax = grid endpoints in h/Mpc, both included
//   workers    = OpenMP threads; each gets its own FFT buffers
//
// Fills the file-scope workspace rept: the k grid and the reciprocal grid
// q_i = 1/k_(n-1-i) in Mpc/h, one Mellin kernel and grid shift for each
// Bessel order l = 0..4, the tilt weights, and the shared FFTW plans.
//
// Geometry depends only on the two endpoints, logical length and team size.
// A change rebuilds grids, kernels and aligned scratch. Every spectrum call
// overwrites the physical rows, including calls with the same geometry.
// Serial: pt_rept_moments calls it outside any parallel region.
static void rept_prepare(
    int n,        // number of logarithmic FFTLog samples
    double kmin,  // lowest wavenumber in h/Mpc
    double kmax,  // highest wavenumber in h/Mpc
    int workers   // threads with private FFT buffers
  )
{
  if (rept.n == n && rept.kmin == kmin && rept.kmax == kmax
      && rept.workers == workers) {
    return;
  }
  reset_pt_rept();
  // FFT geometry ------------------------------------------------------
  // Centre the spectrum in zero padding to separate its two ends
  // when the periodic FFT wraps. The padded length is a power of two.
  int half = 1;
  while (half < n) {
    if (half > INT_MAX / 4) {
      log_fatal("pt_rept: %d samples exceed FFTW's 1d length", n);
      exit(EXIT_FAILURE);
    }
    half *= 2;
  }
  const int padded = 2 * half;
  // Each complex slice holds the Hermitian half-spectrum. Preserve FFTW's
  // alignment when a different OpenMP worker executes the shared plan.
  const size_t stride = pk_scratch_stride(half + 1, sizeof(fftw_complex));
  // One cache line holds eight doubles. Rounding the physical row stride
  // separates adjacent workers even when the logical grid has 7999 points.
  const size_t row_stride = pk_scratch_stride(n, sizeof(double));
  const size_t moment_rows = 2 * REPT_LOOP_MOMENTS;
  if ((size_t)workers > SIZE_MAX / sizeof(fftw_complex) / stride
      || row_stride > SIZE_MAX / sizeof(double) / moment_rows
      || stride > SIZE_MAX / sizeof(fftw_complex) / 5) {
    log_fatal("pt_rept: workspace size overflow for %d samples, %d workers", n,
              workers);
    exit(EXIT_FAILURE);
  }

  rept.n = n;
  rept.padded = padded;
  rept.pad_left = padded - n - (padded - n) / 2;
  rept.workers = workers;
  rept.complex_stride = stride;
  rept.row_stride = row_stride;
  rept.kmin = kmin;
  rept.kmax = kmax;
  rept.real = fftw_alloc_real((size_t)workers * padded);
  rept.freq = fftw_alloc_complex((size_t)workers * stride);
  rept.kernel = fftw_alloc_complex(5 * stride);
  rept.k = malloc1d(n);
  rept.q = malloc1d(n);
  rept.moments = malloc1d_generic(moment_rows * row_stride, sizeof(double));
  rept.weights = malloc1d_generic(12 * row_stride, sizeof(double));
  rept.preg = malloc1d_generic(2 * row_stride, sizeof(double));
  rept.fields = malloc1d_generic(2 * REPT_NXI * row_stride, sizeof(double));
  rept.products = malloc1d_generic(2 * REPT_NTERM * row_stride, sizeof(double));
  if (!rept.real || !rept.freq || !rept.kernel) {
    log_fatal("pt_rept: unable to allocate %d samples and %d worker slices", n,
              workers);
    exit(EXIT_FAILURE);
  }
  // As in non-Limber FFTLog, planning is serial. The plans describe a single
  // real transform and its inverse. Workers later supply their own aligned
  // arrays to FFTW's new-array execute functions.
  rept.forward =
      fftw_plan_dft_r2c_1d(padded, rept.real, rept.freq, FFTW_ESTIMATE);
  rept.inverse =
      fftw_plan_dft_c2r_1d(padded, rept.freq, rept.real, FFTW_ESTIMATE);
  if (!rept.forward || !rept.inverse) {
    log_fatal("pt_rept: FFTW failed to plan %d samples", padded);
    exit(EXIT_FAILURE);
  }
  for (int worker = 1; worker < workers; worker++) {
    if (fftw_alignment_of(rept.real + (size_t)worker * padded)
            != fftw_alignment_of(rept.real)
        || fftw_alignment_of((double*)(rept.freq + (size_t)worker * stride))
               != fftw_alignment_of((double*)rept.freq)) {
      log_fatal("pt_rept: incompatible FFTW new-array alignment in worker %d",
                worker);
      exit(EXIT_FAILURE);
    }
  }
  const double lnkmin = log(kmin);
  const double lnkmax = log(kmax);
  const double delta = (lnkmax - lnkmin) / (n - 1);
  if (!isfinite(M_PI / delta) || !(delta > 0)) {
    log_fatal("pt_rept: endpoints do not define a resolvable log grid");
    exit(EXIT_FAILURE);
  }
  for (int i = 0; i < n; i++) {
    rept.k[i] = exp(lnkmin + delta * i);
    rept.q[i] = exp(-lnkmax + delta * i);
  }
  rept.k[0] = kmin;
  rept.k[n - 1] = kmax;
  rept.q[0] = 1.0 / kmax;
  rept.q[n - 1] = 1.0 / kmin;

  // PHYSICAL DERIVATION & LOGIC FLOW
  //
  // Each Bessel order has a different kernel phase, hence a different
  // low-ringing reciprocal grid. The chosen tilt max(3/2 - l, 0) lies in
  // the Mellin convergence strip -l < tilt < 2 for l = 0..4.
  //
  // Each order's grid is the common grid shifted by a constant log
  // offset: offset whole cells plus a fraction f of one cell (delta is
  // the cell width in ln k). Map each result back to the common grid by
  // linear interpolation in physical q or k, with the weight
  //
  //   fraction = (exp(f delta) - 1) / (exp(delta) - 1),
  //
  // the ratio of the distances from the left knot in q or k.
  for (int ell = 0; ell < 5; ell++) {
    const double tilt = fmax(1.5 - ell, 0.0);
    const double lnxy =
        delta / M_PI * carg(rept_mellin(ell, tilt, M_PI / delta));
    const double steps = fmax(0.0, 1.0 - lnxy / delta);
    rept.offset[ell] = (int)floor(steps);
    rept.fraction[ell] =
        expm1((steps - rept.offset[ell]) * delta) / expm1(delta);
    rept.shift[ell] = exp(lnxy - delta);
    fftw_complex* kernel = rept.kernel + (size_t)ell * stride;
    for (int m = 0; m <= half; m++) {
      const double omega = (2.0 * M_PI / padded / delta) * m;
      kernel[m] = rept_mellin(ell, tilt, omega) * cexp(-I * omega * lnxy);
    }
    kernel[half] = creal(kernel[half]);
  }

  // After angular integration, d^3k/(2 pi)^3 reduces to
  // dk k^2/(2 pi^2). The inverse carries 4 pi q^2 dq.
  // Input/output powers of k or q implement the selected tilt:
  //
  //   weight_in = x^(3 - tilt),   weight_out = normalization / y^tilt,
  //
  // with x on the input grid and y on the shifted output grid.
  // Orders two and higher share zero tilt, so they share one row.
  for (int from_k = 0; from_k < 2; from_k++) {
    const double* axis = from_k ? rept.k : rept.q;
    const double* dual = from_k ? rept.q : rept.k;
    const double normalization =
        (from_k ? 1.0 / (2.0 * M_PI * M_PI) : 4.0 * M_PI) / padded;
    for (int ell = 0; ell < 3; ell++) {
      double* weight_in =
          rept.weights + (size_t)(from_k * 3 + ell) * 2 * row_stride;
      double* weight_out = weight_in + row_stride;
      for (int i = 0; i < n; i++) {
        const double x = axis[i];
        const double y = dual[i] * rept.shift[ell];
        if (0 == ell) {
          weight_in[i] = x * sqrt(x);
          weight_out[i] = normalization / (y * sqrt(y));
        } else if (1 == ell) {
          weight_in[i] = x * x * sqrt(x);
          weight_out[i] = normalization / sqrt(y);
        } else {
          weight_in[i] = x * x * x;
          weight_out[i] = normalization;
        }
      }
    }
  }
}

// rept_hankel: one spherical Bessel (Hankel) transform of order ell,
//
//   from_k = 1:  out(q) = integral dk k^2/(2 pi^2) j_l(kq) in(k),
//   from_k = 0:  out(k) = integral dq 4 pi q^2 j_l(kq) in(q),
//
// by FFTLog. input and output are [n] rows on the workspace grids and
// may be the same array. Each OpenMP thread uses its own FFT buffers
// (picked by thread number), so threads may transform different rows at
// once. rept_prepare must have run.
//
// Input is on k or q; output on the reciprocal endpoint-inclusive grid.
// The reference uses the Hermitian (forward-sign) FFT on the product,
// equivalent to taking its conjugate before a c2r inverse.
static void
rept_hankel(int ell, int from_k, const double* input, double* output)
{
  const int n = rept.n;
  const size_t row_stride = rept.row_stride;
  const int padded = rept.padded;
#ifdef _OPENMP
  const int worker = omp_get_thread_num();
#else
  const int worker = 0;
#endif
  double* real = rept.real + (size_t)worker * padded;
  fftw_complex* freq = rept.freq + (size_t)worker * rept.complex_stride;
  const fftw_complex* kernel = rept.kernel + (size_t)ell * rept.complex_stride;
  const int tilt_row = ell < 2 ? ell : 2;
  // The weight rows are disjoint. The writable physical samples lie in
  // this worker's FFT buffer, separate from both rows and the caller's data.
  const double* restrict in_weight =
      rept.weights + (size_t)(from_k * 3 + tilt_row) * 2 * row_stride;
  const double* restrict out_weight = in_weight + row_stride;
  memset(real, 0, (size_t)rept.pad_left * sizeof(double));
  memset(real + rept.pad_left + n, 0,
         (size_t)(padded - rept.pad_left - n) * sizeof(double));
  double* restrict physical = real + rept.pad_left;
// Each lane scales one physical sample before the FFT.
#pragma omp simd
  for (int i = 0; i < n; i++) {
    physical[i] = in_weight[i] * input[i];
  }
  fftw_execute_dft_r2c(rept.forward, real, freq);
  for (int m = 0; m <= padded / 2; m++) {
    freq[m] = conj(freq[m] * kernel[m]);
  }
  fftw_execute_dft_c2r(rept.inverse, freq, real);
  // Conjugating the Fourier product reflects the centered input buffer.
  // Crop its inverse at the right input padding (one cell less for odd n).
  physical = real + (padded - n - rept.pad_left);
// Each lane removes the tilt from one inverse sample.
#pragma omp simd
  for (int i = 0; i < n; i++) {
    physical[i] *= out_weight[i];
  }
  // Move from this order's shifted grid to the common grid: output i
  // interpolates cells offset + i and offset + i + 1 with the weight
  // fraction. Past the grid end it holds the last sample; pt_rept_moments
  // keeps kout below those nodes (last_k).
  const int offset = rept.offset[ell];
  const double fraction = rept.fraction[ell];
  for (int i = 0; i < n; i++) {
    const int j = i + offset;
    output[i] = j < n - 1
                    ? physical[j] + fraction * (physical[j + 1] - physical[j])
                    : physical[n - 1];
  }
}

// rept_integrands: form every rept_term row at each separation q.
//
//   xi_l^m(q) = integral dk k^(2+m) P_reg(k) j_l(kq)/(2 pi^2).
//
// Products of these correlations at one separation q supply the bias,
// density and velocity loop integrands. Their inverse Hankel transforms
// produce the k-dependent loop contractions used in all 31 moment rows.
//
// shape = 0 uses the full spectrum, 1 the smooth one. Reads the xi rows
// of rept.fields and writes the REPT_NTERM rows of rept.products for that
// shape; the two shapes touch disjoint rows and may run in parallel.
static void rept_integrands(int shape)
{
  const int n = rept.n;
  const size_t row_stride = rept.row_stride;
  const double* xi = rept.fields + (size_t)shape * REPT_NXI * row_stride;
  double* rows[REPT_NTERM];
  for (int term = 0; term < REPT_NTERM; term++) {
    rows[term] =
        rept.products + ((size_t)shape * REPT_NTERM + term) * row_stride;
  }
  // PHYSICAL DERIVATION & LOGIC FLOW
  //
  // One separation q supplies all xi_l^m correlations. A product of
  // correlations in q is a convolution in k, so these products become
  // the Fourier-space loop integrals after the inverse Hankel step.
  //
  // The displacement covariance is the tensor X delta_ij + Y qhat_i
  // qhat_j, and U is its cross-correlation with density. Each row below
  // is one contraction of these tensors with the density and tidal
  // correlations; the rational coefficients come from angular integrals.
  for (int i = 0; i < n; i++) {
    const double xi00 = xi[XI00 * row_stride + i];
    const double xi20 = xi[XI20 * row_stride + i];
    const double xi40 = xi[XI40 * row_stride + i];
    // Wick contractions of the quadratic density and tidal operators:
    // for Gaussian fields the mean of a product is the sum over all
    // pairings, each pairing giving one correlation factor.
    rows[B2B2][i] = 0.5 * xi00 * xi00;
    rows[B2BS][i] = (4.0 / 3.0) * xi20 * xi20;
    rows[BSBS][i] = 2.0
                    * ((4.0 / 45.0) * xi00 * xi00 + (8.0 / 63.0) * xi20 * xi20
                       + (8.0 / 35.0) * xi40 * xi40);
    const double xi1m1 = xi[XI1M1 * row_stride + i];
    const double xi3m1 = xi[XI3M1 * row_stride + i];
    const double xi11 = xi[XI11 * row_stride + i];
    const double xi31 = xi[XI31 * row_stride + i];
    // The displacement covariance is X(q) delta_ij + Y(q) qhat_i qhat_j.
    // U(q) is the density-displacement cross-correlation.
    //
    //   Y = 2 xi_2^-2(q),   X = (2/3) [xi_0^-2(0) - xi_0^-2(q) - Y/2].
    //
    // xi_0^-2(0) is the zero-lag value (q -> 0, a point with itself).
    // As in the release, it is read at the first sample, q = 1/kmax.
    const double Y = 2.0 * xi[XI2M2 * row_stride + i];
    const double X =
        (2.0 / 3.0)
        * (xi[XI0M2 * row_stride] - xi[XI0M2 * row_stride + i] - 0.5 * Y);
    const double U = -xi1m1;
    const double q = rept.q[i];
    // R rows divide by 4 pi q: the inverse transform multiplies by
    // 4 pi q^2, so the R integrals carry q dq without the 4 pi.
    rows[Q1][i] = 8.0 / 15 * xi00 * xi00 - 16.0 / 21 * xi20 * xi20
                  + 8.0 / 35 * xi40 * xi40;
    rows[Q2][i] = 4.0 / 5 * xi00 * xi00 - 4.0 / 7 * xi20 * xi20
                  - 8.0 / 35 * xi40 * xi40 - 4.0 / 5 * xi11 * xi1m1
                  + 4.0 / 5 * xi31 * xi3m1;
    rows[Q5][i] = 2.0 / 3 * (xi00 * xi00 - xi20 * xi20)
                  - 2.0 / 5 * (xi11 * xi1m1 - xi31 * xi3m1);
    rows[R10][i] = xi00 / (4.0 * M_PI * q);
    rows[R12][i] = xi20 / (4.0 * M_PI * q);
    rows[R14][i] = xi40 / (4.0 * M_PI * q);
    rows[R21][i] = xi1m1 / (4.0 * M_PI * q);
    rows[R23][i] = xi3m1 / (4.0 * M_PI * q);
    rows[P1_B1B2][i] = -2.0 * U * xi00;
    rows[P1_B1BS][i] = -8.0 * (2.0 * xi1m1 / 15 - xi3m1 / 5) * xi20;
    rows[P2_0][i] = -0.5 * X * xi00 + (-0.5 * Y * xi00 - U * U) / 3;
    rows[P2_2][i] = (-2.0 / 3.0) * (-0.5 * Y * xi00 - U * U);
    rows[P3_1][i] = U * (X + 0.6 * Y);
    rows[P3_3][i] = -0.4 * U * Y;
    rows[P4_0][i] = X * X / 8 + X * Y / 12 + Y * Y / 40;
    rows[P4_2][i] = -X * Y / 6 - Y * Y / 14;
    rows[P4_4][i] = Y * Y / 35;
    rows[Q8][i] = (2.0 / 3.0) * (xi00 * xi00 - xi20 * xi20);
    rows[QS2][i] = (-4.0 / 15.0) * xi00 * xi00 + (20.0 / 21.0) * xi20 * xi20
                   - (24.0 / 35.0) * xi40 * xi40;
    rows[U2_0][i] = (2.0 / 3.0) * U * U;
    rows[U2_2][i] = (-4.0 / 3.0) * U * U;
    rows[GAMMA_TRACE_U1][i] = 2 * U * (5 * X + 3 * Y);
    rows[KAPPA_A0][i] = 15 * X * X + 10 * X * Y + 3 * Y * Y;
    rows[KAPPA_B0][i] = 5 * X * X + X * Y + (7 * X * Y + 3 * Y * Y) / 3;
    rows[KAPPA_B2][i] = (-2.0 / 3.0) * (7 * X * Y + 3 * Y * Y);
    // The tidal tensor couples to the displacement through three
    // contractions of xi_1^-1 and xi_3^-1.
    const double tidal_j2 = 2 * xi1m1 / 15 - xi3m1 / 5;
    const double tidal_j3 = -(xi1m1 + xi3m1) / 5;
    const double tidal_j4 = xi3m1;
    const double xs2 = 4 * tidal_j3 * tidal_j3;
    const double ys2 = 6 * tidal_j2 * tidal_j2 + 8 * tidal_j2 * tidal_j3
                     + 4 * tidal_j2 * tidal_j4 + 4 * tidal_j3 * tidal_j3
                     + 8 * tidal_j3 * tidal_j4 + 2 * tidal_j4 * tidal_j4;
    rows[SHEAR_0][i] = 2 * xs2 + (2.0 / 3.0) * ys2;
    rows[SHEAR_2][i] = (-4.0 / 3.0) * ys2;
  }
}

// rept_transform_term: inverse-transform one product row of one shape
// back to k, in place. Different (shape, term) pairs touch disjoint rows.
static void rept_transform_term(
    int shape,  // 0 for full power, 1 for smooth power
    int term    // loop term selecting the Bessel order
  )
{
  // Each pair gives the Bessel order and whether to subtract the
  // large-separation endpoint. Key both choices by the physical term.
  static const struct {
    int ell; // spherical Bessel order
    int subtract; // remove the last sample before transforming
  } rule[REPT_NTERM] = {
    [B2B2] = {0, 1}, [B2BS] = {0, 1}, [BSBS] = {0, 1},
    [Q1] = {0, 0}, [Q2] = {0, 0}, [Q5] = {0, 0},
    [R10] = {0, 0}, [R12] = {2, 0}, [R14] = {4, 0},
    [R21] = {1, 0}, [R23] = {3, 0},
    [P1_B1B2] = {1, 1}, [P1_B1BS] = {1, 1},
    [P2_0] = {0, 1}, [P2_2] = {2, 1},
    [P3_1] = {1, 1}, [P3_3] = {3, 1},
    [P4_0] = {0, 1}, [P4_2] = {2, 1}, [P4_4] = {4, 1},
    [Q8] = {0, 0}, [QS2] = {0, 0},
    [U2_0] = {0, 1}, [U2_2] = {2, 1},
    [SHEAR_0] = {0, 1}, [SHEAR_2] = {2, 1},
    [GAMMA_TRACE_U1] = {1, 1},
    [KAPPA_A0] = {0, 1}, [KAPPA_B0] = {0, 1}, [KAPPA_B2] = {2, 1}
  };

  const int n = rept.n;
  const size_t row_stride = rept.row_stride;
  double* data =
      rept.products + ((size_t)shape * REPT_NTERM + term) * row_stride;
  // The disconnected correlators approach a constant at large q. A
  // constant transforms to a delta function at k = 0, absent at k > 0,
  // but rings on a finite grid. Subtract the sampled endpoint before the
  // inverse transform, as in the EPT tables.
  if (rule[term].subtract) {
    const double endpoint = data[n - 1];
    for (int i = 0; i < n; i++) {
      data[i] -= endpoint;
    }
  }
  rept_hankel(rule[term].ell, 0, data, data);
}

// rept_assemble_moments: combine the transformed rows of one shape
// (0 full, 1 smooth) into the 31 moment rows of rept.moments, on the
// internal k grid. Rows 0, 7, 14 and 19 still hold their linear (tree)
// pieces here; pt_rept_moments removes them at the output k. The two
// shapes write disjoint rows and may run in parallel.
static void rept_assemble_moments(int shape)
{
  const int n = rept.n;
  const size_t row_stride = rept.row_stride;
  double* rows[REPT_NTERM];
  for (int term = 0; term < REPT_NTERM; term++) {
    rows[term] =
        rept.products + ((size_t)shape * REPT_NTERM + term) * row_stride;
  }
  // PHYSICAL DERIVATION & LOGIC FLOW
  //
  // At each k, combine the transformed Q and R convolutions into 31
  // coefficients: seven density, seven velocity, ten second-, four
  // third- and three fourth-moment rows.
  //
  // The integrands use Lagrangian biases (superscript L: the bias of the
  // tracers' initial positions); the output uses Eulerian biases. The
  // rotation between them is
  //
  //   b1^L = b1 - 1,   b2^L = b2 - 8 b1^L/21,   bs^L = bs + 2 b1^L/7.
  //
  // Substituting it produces the 8/21 and 2/7 mixing coefficients in the
  // Eulerian output rows.
  for (int i = 0; i < n; i++) {
    const double k = rept.k[i];
    const double k2 = k * k;
    const double p = rept.preg[(size_t)shape * row_stride + i];
    const double r1 = k2 * p
                      * (8.0 / 15 * rows[R10][i] - 16.0 / 21 * rows[R12][i]
                         + 8.0 / 35 * rows[R14][i]);
    const double r2 =
        k2 * p
        * (-2.0 / 15 * rows[R10][i] - 2.0 / 21 * rows[R12][i]
           + 8.0 / 35 * rows[R14][i] + k * 0.4 * (rows[R21][i] - rows[R23][i]));
    // The common linear piece cancels analytically from the cubic bias row.
    const double matter =
        p + 9.0 / 98 * rows[Q1][i] + 10.0 / 21 * r1
        + 3.0 / 7 * (2 * r2 + rows[Q2][i])
        + k2 * k2 * (rows[P4_0][i] + rows[P4_2][i] + rows[P4_4][i]);
    const double lag_b1_loop = 10.0 / 21 * r1
                               + (6 * r1 + 12 * r2 + 6 * rows[Q5][i]) / 7
                               + k * k2 * (rows[P3_1][i] + rows[P3_3][i]);
    const double lag_b1sq_loop =
        6.0 / 7 * (r1 + r2) + k2 * (rows[P2_0][i] + rows[P2_2][i]);
    const double lag_b1b2 = k * rows[P1_B1B2][i];
    const double lag_b1bs = k * rows[P1_B1BS][i];
    const double b2b2 = rows[B2B2][i];
    const double b2bs = rows[B2BS][i];
    const double bsbs = rows[BSBS][i];

    // One, two and three time derivatives of the disconnected terms reuse
    // the same Hankel products: Xdot=Xddot=X, Ydot=Yddot=Y and Udot=U.
    //
    // Velocity rows 7-13 below: b1, b1^2, b2, b1 b2, bs, b1 bs, b3.
    double* out = rept.moments + (size_t)shape * REPT_LOOP_MOMENTS * row_stride
                + i;
    const double q1 = rows[Q1][i];
    const double q2 = rows[Q2][i];
    const double q5 = rows[Q5][i];
    const double p2 = rows[P2_0][i] + rows[P2_2][i];
    const double p3 = rows[P3_1][i] + rows[P3_3][i];
    const double p4 = rows[P4_0][i] + rows[P4_2][i] + rows[P4_4][i];
    const double u2 = rows[U2_0][i] + rows[U2_2][i];
    const double shear = rows[SHEAR_0][i] + rows[SHEAR_2][i];
    const double k3 = k * k2;
    const double v0 = (-2 * p - 2 * (18.0 / 98 * q1 + 20.0 / 21 * r1)
                       - 12.0 / 7 * (q2 + 2 * r2))
                          / k
                      - 4 * k3 * p4;
    const double v1 =
        (-2 * p - 3 * (12 * r2 + 6 * q5 + 6 * r1) / 7 - 30.0 / 21 * r1) / k
        - 3 * k2 * p3;
    const double v2 = -12.0 / 7 * (r1 + r2) / k - 2 * k * p2;
    const double v3 = -6.0 / 7 * rows[Q8][i] / k + k * u2;
    const double v4 = -rows[P1_B1B2][i];
    const double vs = -4.0 / 7 * rows[QS2][i] / k + k * shear;
    const double vbs = -rows[P1_B1BS][i];
    out[VELOCITY * row_stride] = v0 - v2 + 8.0 / 21 * v4 - 2.0 / 7 * vbs;
    out[(VELOCITY + 1) * row_stride] = v2 - 8.0 / 21 * v4 + 2.0 / 7 * vbs;
    out[(VELOCITY + 2) * row_stride] = v3 - v4;
    out[(VELOCITY + 3) * row_stride] = v4;
    out[(VELOCITY + 4) * row_stride] = vs - vbs;
    out[(VELOCITY + 5) * row_stride] = vbs;
    out[(VELOCITY + 6) * row_stride] =
        v1 - v0 - v2 - 8.0 / 21 * (v3 - v4) + 2.0 / 7 * (vs - vbs);

    // A rank-two tensor splits into trace/3 and an anisotropic
    // piece. Its monopole is trace/3; the coefficient of
    // L_2(mu) is longitudinal - trace/3. Project each of the
    // five bias combinations before rotating to Eulerian bias.
    // Dispersion rows (S_0 at 14-18, S_2 at 19-23): 1, b1, b1^2, b2, bs.
    const double common = -2 * p - 2 * (36.0 / 98 * q1 + 30.0 / 21 * r1);
    const double kap_b = rows[KAPPA_B0][i] + rows[KAPPA_B2][i];
    const double kap_c = 24 * p4;
    const double trace_u = rows[GAMMA_TRACE_U1][i];
    const double longitudinal[5] = {
        (common - 30.0 / 7 * (q2 + 2 * r2)) / k2 - 12 * k2 * p4,
        -4 * (12 * r2 + 6 * q5 + 6 * r1) / (7 * k2) - 6 * k * p3, -2 * p2, u2,
        shear};
    const double trace[5] = {
        (common + 6.0 / 7 * (q1 - 5 * q2 + 4 * r1 - 10 * r2)) / k2
            - 0.5 * k2 * kap_b,
        -12.0 / 7 * (4 * r2 + 2 * q5) / k2 - k * trace_u, -6 * rows[P2_0][i],
        3 * rows[U2_0][i], 3 * rows[SHEAR_0][i]};
    for (int multipole = 0; multipole < 2; multipole++) {
      double raw[5];
      for (int b = 0; b < 5; b++) {
        const double monopole = trace[b] / 3;
        raw[b] = 0 == multipole ? monopole : longitudinal[b] - monopole;
      }
      const int start = 0 == multipole ? DISP0 : DISP2;
      double* dispersion = out + (size_t)start * row_stride;
      dispersion[0] =
          raw[0] - raw[1] + raw[2] + 8.0 / 21 * raw[3] - 2.0 / 7 * raw[4];
      dispersion[row_stride] =
          raw[1] - 2 * raw[2] - 8.0 / 21 * raw[3] + 2.0 / 7 * raw[4];
      dispersion[2 * row_stride] = raw[2];
      dispersion[3 * row_stride] = raw[3];
      dispersion[4 * row_stride] = raw[4];
    }

    // Rank three supplies mu and mu^3 components; rank four
    // supplies mu^0, mu^2 and mu^4 inside the fourth-moment
    // prefactor. The trace and longitudinal contractions below
    // solve for those angular coefficients.
    //
    // Third-moment rows (G_1 at 24-25, G_3 at 26-27): 1, b1.
    // Fourth-moment rows 28-30: the mu^0, mu^2 and mu^4 parts.
    const double gamma1 = 36.0 / 7 * (q2 + 2 * r2) / k3 + k * kap_c;
    const double gamma2 =
        -12.0 / 7 * (2 * r1 - 6 * r2 + q1 - 3 * q2) / k3 + k * kap_b;
    const double gamma1_bias = 6 * p3;
    const double g1_bias = 1.5 * (trace_u - gamma1_bias);
    const double g3_bias = 2.5 * gamma1_bias - 1.5 * trace_u;
    out[THIRD1 * row_stride] = 1.5 * (gamma2 - gamma1) - g1_bias;
    out[(THIRD1 + 1) * row_stride] = g1_bias;
    out[THIRD3 * row_stride] = 2.5 * gamma1 - 1.5 * gamma2 - g3_bias;
    out[(THIRD3 + 1) * row_stride] = g3_bias;
    const double kap_a = rows[KAPPA_A0][i];
    out[FOURTH * row_stride] = (3.0 / 8.0) * (kap_a - 2 * kap_b + kap_c);
    out[(FOURTH + 1) * row_stride] =
        (3.0 / 4.0) * (-kap_a + 6 * kap_b - 5 * kap_c);
    out[(FOURTH + 2) * row_stride] = (3 * kap_a - 30 * kap_b + 35 * kap_c) / 8;

    // Density rows 0-6, Eulerian coefficients in the order b1^2, b1 b2,
    // b1 bs, b2^2, b2 bs, bs^2 and b1 b3. Row 0 (the matter loop) still
    // contains the linear power p; pt_rept_moments subtracts it at kout.
    out[0] = matter;
    out[row_stride] = lag_b1b2 - 16.0 / 21 * b2b2 + 2.0 / 7 * b2bs;
    out[2 * row_stride] = lag_b1bs + 4.0 / 7 * bsbs - 8.0 / 21 * b2bs;
    out[3 * row_stride] = b2b2;
    out[4 * row_stride] = b2bs;
    out[5 * row_stride] = bsbs;
    out[6 * row_stride] = 2.0 * lag_b1sq_loop - lag_b1_loop
                          - 8.0 / 21 * lag_b1b2 + 2.0 / 7 * lag_b1bs;
  }
}

// pt_rept_moments: contract and units in rept.h.
//
// Steps (the OpenMP loops run over independent rows; each thread uses
// its own FFT buffers):
//
//   1. regulate both spectra by exp[-(k/cutoff)^2]
//   2. forward transforms: 2 shapes x 9 correlations xi_l^m on the q grid
//   3. Sigma_BAO^2 from the smooth xi_0^-2
//   4. products at each q: 2 shapes x REPT_NTERM rows (rept_integrands)
//   5. inverse transforms of every product row back to k
//   6. assemble the 31 rows, subtract the tree pieces, interpolate to kout
void pt_rept_moments(
    int n,                          // number of uniformly spaced ln(k) samples
    double kmin,                    // first input k [h/Mpc]
    double kmax,                    // last input k [h/Mpc]
    const double* p_full,           // nonnegative full input power [n]
    const double* p_smooth,         // nonnegative smooth input power [n]
    int nk,                         // number of requested moment-table nodes
    const double* kout,             // increasing output k [nk], in h/Mpc
    const double* plin_full_out,    // full linear power evaluated at kout
    const double* plin_smooth_out,  // smooth linear power evaluated at kout
    double cutoff,                  // exp[-(k/cutoff)^2] regulator scale [h/Mpc]
    double rbao,                    // BAO separation at the anchor [Mpc/h]
    double* out_full,               // full loop-only moments [31][nk]
    double* out_smooth,             // smooth loop-only moments [31][nk]
    double* sigma2_bao              // X(rbao) + Y(rbao)/3 [(Mpc/h)^2]
  )
{
  static const int ell[REPT_NXI] = {0, 2, 4, 0, 2, 1, 3, 1, 3};

#ifdef _OPENMP
  const int workers = omp_get_max_threads();
  const int inside_parallel = omp_in_parallel();
#else
  const int workers = 1;
  const int inside_parallel = 0;
#endif
  if (inside_parallel) {
    log_fatal("pt_rept: parallel caller is unsupported");
    exit(EXIT_FAILURE);
  }
  if (n < 4 || nk < 1 || !isfinite(kmin) || !isfinite(kmax) ||
      !(kmin > 0.0 && kmin < kmax) || !isfinite(1.0 / kmin)) {
    log_fatal("pt_rept: invalid input or output grid");
    exit(EXIT_FAILURE);
  }
  if (!isfinite(cutoff) || cutoff <= 0.0 ||
      !(rbao >= 1.0 / kmax && rbao <= 1.0 / kmin)) {
    log_fatal("pt_rept: invalid cutoff or BAO radius");
    exit(EXIT_FAILURE);
  }
  if (NULL == p_full || NULL == p_smooth || NULL == kout ||
      NULL == out_full || NULL == out_smooth || NULL == sigma2_bao ||
      NULL == plin_full_out || NULL == plin_smooth_out) {
    log_fatal("pt_rept: missing input or output buffer");
    exit(EXIT_FAILURE);
  }
  for (int i = 0; i < n; i++) {
    if (!isfinite(p_full[i]) || !isfinite(p_smooth[i]) || p_full[i] < 0.0
        || p_smooth[i] < 0.0) {
      log_fatal("pt_rept: invalid density power at index %d", i);
      exit(EXIT_FAILURE);
    }
  }
  rept_prepare(n, kmin, kmax, workers);
  // The q transform clamps its tail. The BAO radius must still be in
  // the part sampled by every shifted FFTLog cell.
  const int bao_last = n - 1 - rept.offset[0] - (rept.fraction[0] > 0.0);
  if (!(rbao <= rept.q[bao_last])) {
    log_fatal("pt_rept: BAO radius %g exceeds usable FFTLog radius %g",
              rbao, rept.q[bao_last]);
    exit(EXIT_FAILURE);
  }
  const size_t row_stride = rept.row_stride;
  // PHYSICAL DERIVATION & LOGIC FLOW
  //
  // Transform full and smooth spectra into correlations at separation q.
  // Products in q represent loop convolutions in k. Transform those
  // products back, then remove the linear terms at the requested k.
  //
  // Largest usable output k: each Bessel order reads offset cells (plus
  // one when fraction > 0) to the right of the output node, and holds the
  // last sample past the grid end (rept_hankel). last_k is the largest k
  // that every order still interpolates; kout must lie in [kmin, last_k].
  double last_k = kmax;
  for (int ell = 0; ell < 5; ell++) {
    last_k = fmin(
        last_k, rept.k[n - 1 - rept.offset[ell] - (rept.fraction[ell] > 0.0)]);
  }
  for (int i = 0; i < nk; i++) {
    if (!(kout[i] >= kmin &&
        kout[i] <= last_k) ||
        (i &&
        kout[i] <= kout[i - 1])
        || !(plin_full_out[i] >= 0.0) || !isfinite(plin_full_out[i])
        || !(plin_smooth_out[i] >= 0.0) || !isfinite(plin_smooth_out[i])) {
      log_fatal("pt_rept: invalid exterior power or output k[%d]=%g; required "
                "increasing k in [%g,%g]",
                i, kout[i], kmin, last_k);
      exit(EXIT_FAILURE);
    }
  }
  // Ultraviolet (UV, high-k) regulator: damp the integration input by
  // exp[-(k/cutoff)^2] so the loop integrals converge on the finite grid.
  // It acts on the internal loop wavenumbers, not on the output k.
  for (int i = 0; i < n; i++) {
    const double x = rept.k[i] / cutoff;
    const double damp = exp(-x * x);
    rept.preg[i] = p_full[i] * damp;
    rept.preg[row_stride + i] = p_smooth[i] * damp;
  }

  // Transform each spectrum and correlation order into a separate row.
  // xi_l^m needs k^(2+m) P; rept_hankel supplies the k^2 of its measure,
  // so each row starts as k^m P (the k^m ladder):
  //
  //   XI00, XI20, XI40    m =  0:  P
  //   XI0M2, XI2M2        m = -2:  P/k^2
  //   XI1M1, XI3M1        m = -1:  P/k
  //   XI11, XI31          m = +1:  P k
  //
  // ell[row] gives the Bessel order. One iteration = one (shape, row)
  // pair; the 18 transforms are independent.
#pragma omp parallel for collapse(2) schedule(static)
  for (int shape = 0; shape < 2; shape++) {
    for (int row = 0; row < REPT_NXI; row++) {
      double* field =
          rept.fields + ((size_t)shape * REPT_NXI + row) * row_stride;
      const double* power = rept.preg + (size_t)shape * row_stride;
      for (int i = 0; i < n; i++) {
        const double k = rept.k[i];
        if (row <= XI40) {
          field[i] = power[i];
        } else if (row <= XI2M2) {
          field[i] = power[i] / (k * k);
        } else if (row <= XI3M1) {
          field[i] = power[i] / k;
        } else {
          field[i] = power[i] * k;
        }
      }
      rept_hankel(ell[row], 1, field, field);
    }
  }
  // The smooth anchor supplies Sigma_BAO^2 = X(rbao) + Y(rbao)/3. In
  // this combination the xi_2^-2 terms cancel:
  //
  //   X + Y/3 = (2/3) [xi_0^-2(0) - xi_0^-2(rbao)].
  //
  // The release evaluates the zero-lag xi_0^-2 term at the first sampled
  // separation. xi_0^-2(rbao) is linear interpolation in q.
  const double* xi0m2 = rept.fields + (size_t)(REPT_NXI + XI0M2) * row_stride;
  int i_bao = 0;
  while (i_bao + 2 < n && rept.q[i_bao + 1] < rbao) {
    i_bao++;
  }
  const double w_bao =
      (rbao - rept.q[i_bao]) / (rept.q[i_bao + 1] - rept.q[i_bao]);
  *sigma2_bao =
      (2.0 / 3.0)
      * (xi0m2[0] - (xi0m2[i_bao] + w_bao * (xi0m2[i_bao + 1] - xi0m2[i_bao])));

  if (!isfinite(*sigma2_bao)) {
    log_fatal("pt_rept: nonfinite BAO displacement at r=%g", rbao);
    exit(EXIT_FAILURE);
  }

  // Full and smooth correlations form two independent sets of products.
#pragma omp parallel for schedule(static)
  for (int shape = 0; shape < 2; shape++) {
    rept_integrands(shape);
  }

  // Each shape and term fills its own inverse transform row.
#pragma omp parallel for collapse(2) schedule(static)
  for (int shape = 0; shape < 2; shape++) {
    for (int term = 0; term < REPT_NTERM; term++) {
      rept_transform_term(shape, term);
    }
  }

  // All inverse rows must be ready before either shape is assembled.
  // Keep the first failure in serial order (shape, k, row). Only the
  // caller can report it and exit once all workers have finished.
  size_t first_bad = SIZE_MAX;
#pragma omp parallel for schedule(static) reduction(min:first_bad)
  for (int shape = 0; shape < 2; shape++) {
    rept_assemble_moments(shape);
    // The pieces of matter, v0 and the two dispersions that are linear
    // in P contribute P, -2 P/k, -2 P/(3 k^2) and -4 P/(3 k^2).
    // Remove these tree terms using the caller's P at the requested k.
    // The redshift-space projection adds them back once.
    const double* plin = 0 == shape ? plin_full_out : plin_smooth_out;
    double* output = 0 == shape ? out_full : out_smooth;
    // Linear interpolation from the internal log grid to kout. Both
    // increase, so one forward sweep of j finds every cell.
    int j = 0;
    for (int i = 0; i < nk; i++) {
      while (j + 2 < n && rept.k[j + 1] < kout[i]) {
        j++;
      }
      const double w = (kout[i] - rept.k[j]) / (rept.k[j + 1] - rept.k[j]);
      for (int row = 0; row < REPT_LOOP_MOMENTS; row++) {
        const double* data =
            rept.moments + ((size_t)shape * REPT_LOOP_MOMENTS + row)
                         * row_stride;
        double value = data[j] + w * (data[j + 1] - data[j]);
        if (row == DENSITY) {
          value -= plin[i];
        }
        if (row == VELOCITY) {
          value += 2 * plin[i] / kout[i];
        }
        if (row == DISP0) {
          value += (2.0 / 3.0) * plin[i] / (kout[i] * kout[i]);
        }
        if (row == DISP2) {
          value += (4.0 / 3.0) * plin[i] / (kout[i] * kout[i]);
        }
        if (!isfinite(value)) {
          const size_t index = ((size_t)shape*nk + i)*REPT_LOOP_MOMENTS + row;
          if (index < first_bad) {
            first_bad = index;
          }
        }
        output[(size_t)row * nk + i] = value;
      }
    }
  }
  if (SIZE_MAX != first_bad) {
    const int index = (first_bad / REPT_LOOP_MOMENTS) % nk;
    const int row = first_bad % REPT_LOOP_MOMENTS;
    log_fatal("pt_rept: nonfinite loop moment at k=%g row=%d", kout[index],
              row);
    exit(EXIT_FAILURE);
  }
}

// Redshift-space moment expansion of Chen, Vlah & White (2020), in the
// REPT basis of the release. The upstream license accompanies these
// kernels.

// Row j of this table is basis column j (its bias coefficient in the
// trailing comment). Its four entries select one row of the density,
// velocity, dispersion and third-moment families:
//
// - entry s > 0 selects row (family start + s - 1);
// - entry 0 means column j has no term from that family;
// - both dispersion parts (S_0, S_2) share one entry, as do both
//   third-moment parts (G_1, G_3).
//
// Only the bias-independent column 0 contains the fourth moment.
static const int moment_indices[12][4] = {
  {0, 0, 1, 1},  // 1
  {0, 1, 2, 2},  // b1
  {1, 2, 3, 0},  // b1 squared
  {0, 3, 4, 0},  // b2
  {2, 4, 0, 0},  // b1 b2
  {4, 0, 0, 0},  // b2 squared
  {0, 5, 5, 0},  // bs
  {3, 6, 0, 0},  // b1 bs
  {5, 0, 0, 0},  // b2 bs
  {6, 0, 0, 0},  // bs squared
  {0, 7, 0, 0},  // b3
  {7, 0, 0, 0}   // b1 b3
};



// ===========================================================================
// [SECTION] NOT-A-KNOT CUBIC INTERPOLATION
// ===========================================================================

// The release splines in linear wavenumber using not-a-knot end
// conditions. The tridiagonal system depends only on the node positions,
// so factor it once per k axis. Each angle, basis column and the final
// survey interpolation then reuse that same factorization.
//
// PHYSICAL DERIVATION & LOGIC FLOW
//
// Let M_i be the second derivative of the cubic at node i, with
// h_L = k_i - k_(i-1) and h_R = k_(i+1) - k_i. Continuity of the first
// derivative at each interior node gives
//
//   h_L M_(i-1) + 2 (h_L + h_R) M_i + h_R M_(i+1)
//     = 6 [(y_(i+1) - y_i)/h_R - (y_i - y_(i-1))/h_L].
//
// Not-a-knot makes the third derivative continuous at the first and last
// interior knots: the first two cells share one cubic, as do the last
// two. Solve that condition for M_0 and M_(n-1) and substitute it into
// the rows i = 1 and i = n-2 (the index == 1 and index == count-2
// branches). This leaves a tridiagonal system for the interior M_i.
//
// factor_spline_pk eliminates that system once (Gaussian elimination
// without pivoting, the Thomas algorithm). Its outputs, per row i:
//
//   factor[0][i] = elimination multiplier of row i
//   factor[1][i] = 1 / pivot (the reduced diagonal) of row i
//   factor[2][i] = superdiagonal of row i, kept for back substitution
static void factor_spline_pk(
    const int count,  // spline knot count
    const double* k,  // increasing knot coordinates [count]
    double** factor   // tridiagonal factors [3,count]
  )
{
  for (int index=1; index<count-1; index++) {
    const double left = k[index] - k[index-1];
    const double right = k[index+1] - k[index];
    double lower = left;
    double diagonal = 2.0*(left+right);
    double upper = right;
    if (1 == index) {
      diagonal += left*(left+right)/right;
      upper -= left*left/right;
    }
    if (index == count-2) {
      diagonal += right*(left+right)/left;
      lower -= right*right/left;
    }
    double multiplier = 0.0;
    if (index > 1) {
      multiplier = lower*factor[1][index-1];
      diagonal -= multiplier*factor[2][index-1];
    }
    factor[0][index] = multiplier;
    factor[1][index] = 1.0/diagonal;
    factor[2][index] = upper;
  }
}

static void spline_curvature_pk(
    const int count,      // number of spline knots
    const double* k,      // increasing knot coordinates [count]
    const double* value,  // values at the knots [count]
    double** factor,      // tridiagonal factors from factor_spline_pk
    double* curve         // second derivatives at the knots [count]
  )
{
  // The right side is six times the change in adjacent slopes.
  // Forward and backward substitution recover interior M_i.
  double previous_slope = (value[1]-value[0])/(k[1]-k[0]);
  curve[0] = 0.0;
  for (int index=1; index<count-1; index++) {
    const double slope = (value[index+1]-value[index])/(k[index+1]-k[index]);
    curve[index] = 6.0*(slope-previous_slope) - factor[0][index]*curve[index-1];
    previous_slope = slope;
  }
  // M_(n-1) is eliminated, so the last interior row has no
  // superdiagonal term: a zero in curve[count-1] removes it from the
  // back substitution. Afterwards recover M_(n-1) from not-a-knot.
  curve[count-1] = 0.0;
  for (int index=count-2; index>=1; index--) {
    curve[index] = (curve[index]-factor[2][index]*curve[index+1])
                 * factor[1][index];
  }
  // At each end, equal third derivatives in adjacent cells
  // extrapolate the endpoint curvature from interior values.
  curve[0] = curve[1] + (k[1]-k[0])/(k[2]-k[1])*(curve[1]-curve[2]);
  curve[count-1] = curve[count-2]
    + (k[count-1]-k[count-2])/(k[count-2]-k[count-3])
    * (curve[count-2]-curve[count-3]);
}

// Both observed grids increase. A single pass finds all interpolation cells.
// Holding the edge cell extends its cubic through the short AP extrapolation.
static void spline_map_pk(
    const int count,     // number of spline knots
    const double* k,     // increasing knot coordinates [count]
    const int nout,      // number of queries
    const double* kout,  // query coordinates before dilation
    const double scale,  // scale applied to each query coordinate
    int* cell,           // left knot of each query [nout]
    double** weights     // cubic weights [4,nout]
  )
{
  // Four weights per target multiply the two values and curvatures.
  // In the cell [k_i, k_(i+1)] of width h the cubic is
  //
  //   S(x) = A y_i + B y_(i+1) + C M_i + D M_(i+1),
  //   A = (k_(i+1) - x)/h,   B = 1 - A,
  //   C = A (A^2 - 1) h^2/6,   D = B (B^2 - 1) h^2/6.
  //
  // weights[0..3] hold A, B, C, D. scale multiplies each target first
  // (the AP map from observed to true k; 1 elsewhere).
  int lower = 0;
  for (int out=0; out<nout; out++) {
    const double target = kout[out]*scale;
    while (lower < count-2 && k[lower+1] < target) {
      lower++;
    }
    const double width = k[lower+1] - k[lower];
    const double right = (target-k[lower])/width;
    const double left = 1.0-right;
    cell[out] = lower;
    weights[0][out] = left;
    weights[1][out] = right;
    weights[2][out] = left*(left*left-1.0)*width*width/6.0;
    weights[3][out] = right*(right*right-1.0)*width*width/6.0;
  }
}

static inline double sample_spline_pk(
    const double* value,  // values at the spline knots
    const double* curve,  // second derivatives at the knots
    const int* cell,      // left knot for each query
    double** weights,     // four cubic weights per query
    const int out         // query index
  )
{
  const int lower = cell[out];
  // S(x) combines endpoint values with h^2 M/6 corrections;
  // linear interpolation is recovered when both M values vanish.
  return weights[0][out]*value[lower] + weights[1][out]*value[lower+1]
       + weights[2][out]*curve[lower] + weights[3][out]*curve[lower+1];
}

// Cubic interpolation shared by the BAO filter and projection. The caller
// supplies strictly increasing source nodes and sorted targets. Extending
// the endpoint polynomial reproduces the release's extrapolating cubic.
void interpolate_rept_spline(
    int n,               // number of spline knots
    const double* x,     // increasing knot coordinates [n]
    const double* y,     // sampled values at the knots [n]
    int nout,            // number of requested values
    const double* xout,  // ordered query coordinates [nout]
    double* out          // interpolated values [nout]
  )
{
  if (n < 4 || nout < 1 || !x || !y || !xout || !out) {
    log_fatal("interpolate_rept_spline: invalid buffers or grid dimensions");
    exit(EXIT_FAILURE);
  }

  for (int i = 0; i < n; i++) {
    if (!isfinite(x[i]) || !isfinite(y[i]) ||
        (i > 0 && !(x[i] > x[i-1]))) {
      log_fatal("interpolate_rept_spline: invalid source at %d", i);
      exit(EXIT_FAILURE);
    }
  }
  for (int i = 0; i < nout; i++) {
    if (!isfinite(xout[i]) || (i > 0 && xout[i] < xout[i-1])) {
      log_fatal("interpolate_rept_spline: invalid target at %d", i);
      exit(EXIT_FAILURE);
    }
  }

  double* factor[3];
  pk_scratch_rows(factor, 3, n);
  double* curve = malloc1d(n);
  double* weights[4];
  pk_scratch_rows(weights, 4, nout);
  int* cell = malloc1d_int(nout);
  // Factor the source geometry once, solve its curvatures for y,
  // then evaluate all sorted targets on that same cubic.
  factor_spline_pk(n, x, factor);
  spline_curvature_pk(n, x, y, factor, curve);
  spline_map_pk(n, x, nout, xout, 1., cell, weights);
  for (int i = 0; i < nout; i++) {
    out[i] = sample_spline_pk(y, curve, cell, weights, i);
  }
  free(cell);
  free(weights[0]);
  free(curve);
  free(factor[0]);
}



// ===========================================================================
// [SECTION] REDSHIFT-SPACE MULTIPOLE PROJECTION
// ===========================================================================

// multipoles_rept_grid: contract and column table in rept.h.
//
// PHYSICAL DERIVATION & LOGIC FLOW
//
// 1. Angles: a 2*nmu-point Gauss-Legendre rule in the observed direction
//    cosine mu_o; even multipoles need one hemisphere (nmu nodes).
// 2. Per angle (OpenMP over angles): map observed to true (k, mu) by AP,
//    damp the BAO wiggles, build the 19 basis columns P_j(k, mu) on the
//    true-k table, and spline each column to the AP-mapped k of the
//    observed core.
// 3. Per (l, column) (OpenMP): sum the angles with Legendre weights, then
//    spline the multipole from the core grid to the output kout.
//
// Side effects: none at file scope (local scratch only). Exits on a
// nonfinite output, reporting the first one in output order.
void multipoles_rept_grid(
    const int nk,                 // number of true-k nodes, at least four
    const double* k,              // positive increasing intrinsic k grid [nk]
    const double* loop_full,      // unresummed full anchor moments [31][nk]
    const double* loop_smooth,    // unresummed smooth anchor moments [31][nk]
    const double* pcb,            // linear cold-matter power at tracer z [nk]
    const double* pnw,            // smooth part of that same power [nk]
    const double* growth_rate,    // sqrt(P_theta_cb/P_cb) on the true k grid
    const double growth_squared,  // P_cb(1,z)/P_cb(1,z_anchor), k=1 h/Mpc
    const double sigma2_bao,      // anchor X(110)+Y(110)/3, in (Mpc/h)^2
    const double qparallel,       // line-of-sight AP dilation
    const double qperp,           // transverse AP dilation
    const int nmu,                // nodes on one hemisphere of the 2*nmu rule
    const int nout,               // number of observed output nodes
    const double* kout,           // positive increasing observed k grid [nout]
    double* poles,                // caller-owned [3][19][nout]
    const int first,              // original observed core starts at k[first]
    const int nproject            // number of unextended observed core nodes
  )
{
  // Limit the full Gauss-Legendre table to 8192 nodes. Only half
  // need storage because the projected multipoles are even.
  const int max_hemisphere_nodes = 4096;
  if (nk < 4 || nproject < 4 || nproject > nk ||
      first < 0 || first > nk - nproject || nout < 1 ||
      nmu < 1 || nmu > max_hemisphere_nodes) {
    log_fatal("multipoles_rept: invalid grid or projection dimensions");
    exit(EXIT_FAILURE);
  }
  if (NULL == k || NULL == kout || NULL == loop_full ||
      NULL == loop_smooth || NULL == pcb || NULL == pnw ||
      NULL == growth_rate || NULL == poles) {
    log_fatal("multipoles_rept: missing input or output buffer");
    exit(EXIT_FAILURE);
  }
  if (!isfinite(growth_squared) || growth_squared <= 0 ||
      !isfinite(sigma2_bao) || sigma2_bao < 0) {
    log_fatal("multipoles_rept: invalid growth or BAO displacement");
    exit(EXIT_FAILURE);
  }
  if (!isfinite(qparallel) || qparallel <= 0 ||
      !isfinite(qperp) || qperp <= 0) {
    log_fatal("multipoles_rept: invalid AP dilations");
    exit(EXIT_FAILURE);
  }
  for (int index=0; index<nk; index++) {
    if (!isfinite(k[index]) || k[index] <= 0
        || (index > 0 && k[index] <= k[index-1])
        || !isfinite(pcb[index]) || pcb[index] <= 0
        || !isfinite(pnw[index]) || pnw[index] <= 0
        || !isfinite(growth_rate[index]) || growth_rate[index] < 0) {
      log_fatal("multipoles_rept: invalid wavenumber, cb power or "
                "velocity factor at index %d", index);
      exit(EXIT_FAILURE);
    }
  }
  for (int row=0; row<REPT_LOOP_MOMENTS; row++) {
    for (int index=0; index<nk; index++) {
      const size_t address = (size_t)row*nk+index;
      if (!isfinite(loop_full[address]) ||
          !isfinite(loop_smooth[address])) {
        log_fatal("multipoles_rept: nonfinite full or smooth anchor moment "
                  "at row %d k-index %d", row, index);
        exit(EXIT_FAILURE);
      }
    }
  }
  for (int out=0; out<nout; out++) {
    if (!isfinite(kout[out]) || kout[out] <= 0
        || (out > 0 && kout[out] <= kout[out-1])) {
      log_fatal("multipoles_rept: output wavenumbers must be positive and "
                "increasing at index %d", out);
      exit(EXIT_FAILURE);
    }
  }

  // A k slice contains the 31 loop moments and linear spectra.
  // The projection evaluates their angular sum in true Fourier
  // coordinates, then integrates it in observed coordinates.
  const double* kproject = k + first;
  double* factor[3];
  pk_scratch_rows(factor, 3, nk);
  factor_spline_pk(nk, k, factor);
  double* directions[2];
  pk_scratch_rows(directions, 2, nmu);
  gsl_integration_glfixed_table* rule = malloc_gslint_glfixed(2*nmu);
  // Even multipoles need only one hemisphere of a
  // symmetric 2*nmu-point Gauss-Legendre rule on [-1,1].
  for (int angle=0; angle<nmu; angle++) {
    gsl_integration_glfixed_point(-1.0, 1.0, angle, &directions[0][angle],
                                  &directions[1][angle], rule);
  }
  gsl_integration_glfixed_table_free(rule);

  // Only the projected rows survive the angle loop. Each thread reuses
  // its own intrinsic columns and spline cells for successive angles.
#ifdef _OPENMP
  const int workers = omp_get_max_threads();
#else
  const int workers = 1;
#endif
  const size_t stride = pk_scratch_stride((size_t)nk, sizeof(double));
  const size_t project_stride = pk_scratch_stride(nproject, sizeof(double));
  const size_t cell_stride = pk_scratch_stride(nproject, sizeof(int));
  double* observed = malloc1d_generic((size_t)nmu * REPT_POWER_COLUMNS,
                                      project_stride * sizeof(double));
  double* angle_work = malloc1d_generic(
      (size_t)workers * (REPT_POWER_COLUMNS + 5), stride * sizeof(double));
  int* angle_cell = malloc1d_generic(workers, cell_stride * sizeof(int));
  double* legendre[REPT_MULTIPOLES];
  pk_scratch_rows(legendre, REPT_MULTIPOLES, nmu);
  // ratio = q_par/q_perp sets the AP shape distortion; the volume
  // q_par q_perp^2 rescales the power (both defined in the angle loop).
  const double ratio = qparallel/qperp;
  const double volume = qparallel*qperp*qperp;
  const double growth_fourth = growth_squared*growth_squared;

  for (int angle=0; angle<nmu; angle++) {
    const double muobs = directions[0][angle];
    const double muobs2 = muobs*muobs;
    // The observed multipoles are
    //
    //   P_l(k_o) = (2l + 1)/(2 q_par q_perp^2)
    //              * integral_(-1)^(1) d mu_o L_l(mu_o) P(k, mu),
    //
    // with L_l the Legendre polynomials. Each even multipole receives both
    // hemispheres. The factor 2 cancels the 1/2 in (2 ell+1)/2. AP divides
    // the power by volume. legendre[i][angle] holds the weight of l = 2i.
    const double weight = directions[1][angle]/volume;
    legendre[0][angle] = weight;
    legendre[1][angle] = 2.5*(3.0*muobs2-1.0)*weight;
    legendre[2][angle] = 9.0/8.0*(35.0*muobs2*muobs2-30.0*muobs2+3.0)*weight;
  }

  // Each worker reuses its intrinsic rows and stores a distinct angle.
  #pragma omp parallel for schedule(static)
  for (int angle=0; angle<nmu; angle++) {
    // Alcock-Paczynski dilation divides k_parallel by qparallel and
    // k_perp by qperp. For an observed mode (k_o, mu_o):
    //
    //   k_par = k_o mu_o / q_par,   k_perp = k_o sqrt(1 - mu_o^2) / q_perp,
    //   k     = sqrt(k_par^2 + k_perp^2) = k_o stretch / q_perp,
    //   mu    = k_par / k = mu_o / (ratio stretch),
    //
    // with stretch = sqrt(1 + mu_o^2 (1/ratio^2 - 1)).
    const double muobs = directions[0][angle];
    const double muobs2 = muobs*muobs;
    const double stretch = sqrt(1.0+muobs2*(1.0/(ratio*ratio)-1.0));
    const double mu = muobs/(ratio*stretch);
    const double mu2 = mu*mu;
    const double mu4 = mu2*mu2;
#ifdef _OPENMP
    const int worker = omp_get_thread_num();
#else
    const int worker = 0;
#endif
    double* intrinsic[REPT_POWER_COLUMNS+5];
    for (int col = 0; col < REPT_POWER_COLUMNS+5; col++) {
      intrinsic[col] = angle_work
                       + ((size_t)worker*(REPT_POWER_COLUMNS+5)+col)*stride;
    }
    int* cell = angle_cell + (size_t)worker*cell_stride;
    // Four spline weights per k, followed by one curvature workspace.
    double** weights = intrinsic+REPT_POWER_COLUMNS;
    double* curve = weights[4];
    spline_map_pk(nk, k, nproject, kproject, stretch/qperp, cell, weights);

    // PHYSICAL DERIVATION & LOGIC FLOW
    //
    // At this angle, damp the oscillatory part of each moment before
    // combining velocity powers with the bias columns. The spectrum
    // is evaluated in true coordinates before remapping to observed k.
    //
    // With u = f(k) k and the moments of the selected rows, the loop part
    // of column j is (the moment expansion)
    //
    //   D^4 [ P_delta - u mu^2 V - (u^2 mu^2/2) (S_0 + L_2(mu) S_2)
    //         + (u^3 mu^4/6) (G_1 + mu^2 G_3) ],
    //
    // L_2(mu) = (3 mu^2 - 1)/2. Column 0 adds the fourth moment
    // D^4 (u^4 mu^4/24) (K_0 + mu^2 K_2 + mu^4 K_4).
    for (int index=0; index<nk; index++) {
      const double rate = growth_rate[index];
      const double k2 = k[index]*k[index];
      const double fk = rate*k[index];
      const double fk2 = fk*fk;
      const double fk3 = fk2*fk;
      // The BAO exponent includes the line-of-sight velocity displacement:
      //
      //   S = k^2 D^2 Sigma^2 [1 + f (2 + f) mu^2] / 2,
      //
      // and the resummed moment is L_smooth + exp(-S) (L_full - L_smooth).
      const double argument = 0.5*k2*growth_squared*sigma2_bao
                            * (1.0+rate*(2.0+rate)*mu2);
      const double damp = exp(-argument);
      const double damped_wiggle = damp*(pcb[index]-pnw[index]);
      const double damped_linear = pnw[index]+damped_wiggle;
      // The added term cancels the part of tree-level damping already
      // included in the one-loop expansion. Counterterms use damped_linear.
      const double tree = damped_linear+argument*damped_wiggle;
      double moment[REPT_LOOP_MOMENTS];
      for (int row=0; row<REPT_LOOP_MOMENTS; row++) {
        const size_t address = (size_t)row*nk+index;
        moment[row] = loop_smooth[address]
                    + damp*(loop_full[address]-loop_smooth[address]);
      }
      for (int col=0; col<12; col++) {
        const int* selectors = moment_indices[col];
        double power = 0.0;
        if (selectors[0]) {
          power += moment[DENSITY+selectors[0]-1];
        }
        if (selectors[1]) {
          power -= fk*mu2*moment[VELOCITY+selectors[1]-1];
        }
        if (selectors[2]) {
          const int component = selectors[2]-1;
          power -= 0.5*fk2*mu2*(moment[DISP0+component]
            + 0.5*(3.0*mu2-1.0)*moment[DISP2+component]);
        }
        if (selectors[3]) {
          const int component = selectors[3]-1;
          power += fk3*mu4/6.0
                 * (moment[THIRD1+component]+mu2*moment[THIRD3+component]);
        }
        intrinsic[col][index] = growth_fourth*power;
      }
      intrinsic[0][index] += growth_fourth*fk2*fk2*mu4/24.0
        *(moment[FOURTH]+mu2*moment[FOURTH+1]+mu4*moment[FOURTH+2]);
      // The tree is (b1 + f mu^2)^2 P_tree with
      // P_tree = P_nw + (1 + S) exp(-S) P_w and wiggles P_w = pcb - pnw.
      // Expanding the square distributes it across columns 0 (1), 1 (b1)
      // and 2 (b1^2).
      intrinsic[0][index] += rate*rate*mu4*tree;
      intrinsic[1][index] += 2.0*rate*mu2*tree;
      intrinsic[2][index] += tree;
      // Columns 12-18 hold no loop terms and no D^4 factor.
      // - 12-15: counterterms of the effective field theory (EFT)
      //   alpha_0..alpha_6, k^2 P_ct times mu^0, mu^2, mu^4, mu^6. P_ct is
      //   damped_linear, the BAO-damped linear power.
      // - 16-18: stochastic terms sn_0, sn_2, sn_4, which multiply 1,
      //   k^2 mu^2 and k^4 mu^4.
      const double counter = k2*damped_linear;
      intrinsic[12][index] = counter;
      intrinsic[13][index] = counter*mu2;
      intrinsic[14][index] = counter*mu4;
      intrinsic[15][index] = counter*mu4*mu2;
      intrinsic[16][index] = 1.0;
      intrinsic[17][index] = k2*mu2;
      intrinsic[18][index] = k2*k2*mu4;
    }
    for (int col=0; col<REPT_POWER_COLUMNS; col++) {
      // Intrinsic and observed spectra use separate allocations. The
      // remapping writes one angle and cannot overwrite the source row.
      const double* restrict angular = intrinsic[col];
      double* restrict remapped = observed
        + ((size_t)angle*REPT_POWER_COLUMNS+col)*project_stride;
      spline_curvature_pk(nk, k, angular, factor, curve);
      for (int out=0; out<nproject; out++) {
        remapped[out] = sample_spline_pk(angular, curve, cell, weights, out);
      }
    }
  }
  free(angle_cell);
  free(angle_work);

  int* cell = malloc1d_int(nout);
  double* weights[4];
  pk_scratch_rows(weights, 4, nout);
  // After summing the observed angular multipoles on the native k grid,
  // the release interpolates each of them onto the survey window grid.
  if (nproject != nk) {
    factor_spline_pk(nproject, kproject, factor);
  }
  spline_map_pk(nproject, kproject, nout, kout, 1.0, cell, weights);
  // One projected sum and one curvature recurrence per active worker.
  double* work = malloc1d_generic((size_t)workers * 2,
                                  project_stride * sizeof(double));

  // One worker sums all angles in order for each multipole and column.
  // Reduce failures in output order so the diagnostic is independent of
  // which worker reaches a nonfinite value first.
  size_t first_bad = SIZE_MAX;
  #pragma omp parallel for collapse(2) schedule(static) reduction(min:first_bad)
  for (int ell=0; ell<REPT_MULTIPOLES; ell++) {
    for (int col=0; col<REPT_POWER_COLUMNS; col++) {
#ifdef _OPENMP
      const int worker = omp_get_thread_num();
#else
      const int worker = 0;
#endif
      double* projected = work + (size_t)worker * 2 * project_stride;
      double* curve = projected + project_stride;
      memset(projected, 0, (size_t)nproject * sizeof(double));
      // Observed rows are read-only here. The private sums and caller's
      // output occupy separate memory, one output row per (ell, column).
      for (int angle=0; angle<nmu; angle++) {
        const double* restrict remapped = observed
          + ((size_t)angle*REPT_POWER_COLUMNS+col)*project_stride;
        const double weight = legendre[ell][angle];
        for (int index=0; index<nproject; index++) {
          projected[index] += weight*remapped[index];
        }
      }
      spline_curvature_pk(nproject, kproject, projected, factor, curve);
      double* restrict output = poles+((size_t)ell*REPT_POWER_COLUMNS+col)*nout;
      for (int out=0; out<nout; out++) {
        output[out] = sample_spline_pk(projected, curve, cell, weights, out);
        if (!isfinite(output[out])) {
          const size_t line = (size_t)ell*REPT_POWER_COLUMNS + col;
          const size_t index = line*nout + out;
          if (index < first_bad) {
            first_bad = index;
          }
        }
      }
    }
  }
  if (SIZE_MAX != first_bad) {
    const int ell = (first_bad / nout) / REPT_POWER_COLUMNS;
    const int col = (first_bad / nout) % REPT_POWER_COLUMNS;
    log_fatal("multipoles_rept: nonfinite ell=%d column=%d at k=%g, "
              "qparallel=%g qperp=%g",
              2*ell, col, kout[first_bad % nout], qparallel, qperp);
    exit(EXIT_FAILURE);
  }
  free(work);
  free(weights[0]);
  free(cell);
  free(legendre[0]);
  free(observed);
  free(directions[0]);
  free(factor[0]);
}

// multipoles_rept: project on the whole caller-supplied grid, as the
// release does: the core is the full table (first = 0, nproject = nk),
// with no AP margins.
void multipoles_rept(
    int nk,                     // number of true-k nodes, at least four
    const double* k,            // positive increasing intrinsic k grid [nk]
    const double* loop_full,    // unresummed full anchor moments [31][nk]
    const double* loop_smooth,  // unresummed smooth anchor moments [31][nk]
    const double* pcb,          // linear cold-matter power at tracer z [nk]
    const double* pnw,          // smooth part of that same power [nk]
    const double* growth_rate,  // sqrt(P_theta_cb/P_cb) on the true k grid
    double growth_squared,      // P_cb(1,z)/P_cb(1,z_anchor), k=1 h/Mpc
    double sigma2_bao,          // anchor X(110)+Y(110)/3, in (Mpc/h)^2
    double qparallel,           // line-of-sight AP dilation
    double qperp,               // transverse AP dilation
    int nmu,                    // nodes on one hemisphere of the 2*nmu rule
    int nout,                   // number of observed output nodes
    const double* kout,         // positive increasing observed k grid [nout]
    double* poles               // caller-owned [3][19][nout]
  )
{
  multipoles_rept_grid(nk, k, loop_full, loop_smooth, pcb, pnw, growth_rate,
                       growth_squared, sigma2_bao, qparallel, qperp, nmu,
                       nout, kout, poles, 0, nk);
}
