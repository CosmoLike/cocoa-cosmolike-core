// DESI peak-average filtering and spherical top-hat normalization follow
// cosmoprimo (LICENSE.cosmoprimo). The EPT endpoint continuation follows
// velocileptors (LICENSE.velocileptors).
#include <complex.h>
#include <fftw3.h>
#include <gsl/gsl_sf_gamma.h>
#include <gsl/gsl_spline.h>
#include <limits.h>
#include <math.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <stdlib.h>
#include <string.h>
#include "cosmolike/basics.h"
#include "log.c/src/log.h"
#include "multipoles_pk.h"
#include "prepare_pk.h"
#include "scratch_pk.h"

// DESI fiducial peak finder on its 1024-node k grid (1e-7 to 100 h/Mpc).
// The two common sets of non-BAO nodes occupy [0,455) and [795,1024).
// These survey constants describe the fixed fiducial only. The amplitude,
// EH broadband shape and acoustic dilation are calculated at the trial point.
static const int maxima[] = {611, 667, 697, 716, 730, 741, 750, 758};
static const int minima[] = {590, 644, 685, 707, 723, 736, 746, 754, 761};

void peakaverage_rept(int n,
                      const double* k,
                      const double* power,
                      double h,
                      double omega_cb,
                      double omega_b,
                      double ns,
                      double rdrag_mpc,
                      double* smooth)
{
  if (n < 4 || !k || !power || !smooth) {
    log_fatal("peakaverage_rept: need buffers and at least four nodes");
    exit(EXIT_FAILURE);
  }

  // The release's EH continuum uses cold matter plus baryons in omega_m.
  // The fitting formula for the drag scale here controls T_EH(k); the
  // independently supplied sound horizon dilates the fiducial BAO extrema.
  const double om = omega_cb * h * h;
  const double ob = omega_b * h * h;
  const double fb = ob / om;
  const double theta2 = (2.7255 / 2.7) * (2.7255 / 2.7);
  const double theta4 = theta2 * theta2;
  const double z1eq = 2.5e4 * om / theta4;
  const double keq = 0.0746 * om / theta2;
  const double b1 = 0.313 * pow(om, -0.419) * (1 + 0.607 * pow(om, 0.674));
  const double b2 = 0.238 * pow(om, 0.223);
  const double zd = 1345 * pow(om, 0.251) / (1 + 0.659 * pow(om, 0.828))
                    * (1 + b1 * pow(ob, b2));
  const double rd = 31500.0 * ob / (theta4 * (1 + zd));
  const double req = 31500.0 * ob / (theta4 * z1eq);
  const double sound = 2.0 / (3 * keq) * sqrt(6 / req)
                       * log((sqrt(1 + rd) + sqrt(rd + req)) / (1 + sqrt(req)));
  const double alpha =
      1 - 0.328 * log(431 * om) * fb + 0.38 * log(22.3 * om) * fb * fb;
  const double dilation = rdrag_mpc * h / 99.08067011054665;
  double* data[5];
  pk_scratch_rows(data, 5, n);
  double* x = data[0];
  double* logratio = data[1];
  double* eh = data[2];
  double* upper = data[3];
  double* lower = data[4];
  for (int i = 0; i < n; i++) {
    const double kh = k[i] * h;
    const double g =
        om * (alpha + (1 - alpha) / (1 + pow(0.43 * kh * sound, 4)));
    const double q = kh * theta2 / g;
    const double l0 = log(2 * exp(1.0) + 1.8 * q);
    const double t = l0 / (l0 + (14.2 + 731 / (1 + 62.5 * q)) * q * q);
    // An overall normalization of P_EH cancels in both envelopes.
    eh[i] = pow(k[i], ns) * t * t;
    x[i] = log(k[i]);
    logratio[i] = log(power[i] / eh[i]);
  }
  for (int side = 0; side < 2; side++) {
    const int* peaks = side ? minima : maxima;
    const int npeak = side ? 9 : 8;
    const int nodes = 455 + npeak + 229;
    double* xp = malloc1d(nodes);
    double* yp = malloc1d(nodes);
    for (int i = 0; i < nodes; i++) {
      int index;
      double scale;
      if (i < 455) {
        index = i;
        scale = 1 + (dilation - 1) * i / 454;
      } else if (i < 455 + npeak) {
        index = peaks[i - 455];
        scale = dilation;
      } else {
        const int j = i - 455 - npeak;
        index = 795 + j;
        scale = dilation + (1 - dilation) * j / 228;
      }
      xp[i] = log(10.) * (-7. + 9. * index / 1023.) - log(scale);
      if (i && !(xp[i] > xp[i - 1])) {
        log_fatal("peakaverage_rept: acoustic dilation %g reverses knots",
                  dilation);
        exit(EXIT_FAILURE);
      }
    }
    interpolate_rept_spline(n, x, logratio, nodes, xp, yp);
    interpolate_rept_spline(nodes, xp, yp, n, x, side ? lower : upper);
    free(yp);
    free(xp);
  }
  for (int i = 0; i < n; i++) {
    smooth[i] = 0.5 * (exp(upper[i]) + exp(lower[i])) * eh[i];
    if (!(smooth[i] > 0) || !isfinite(smooth[i])) {
      log_fatal("peakaverage_rept: invalid smooth power at k=%g", k[i]);
      exit(EXIT_FAILURE);
    }
  }
  free(data[0]);
}

void continue_rept_power(int n,
                         const double* k,
                         const double* p,
                         int nout,
                         const double* kout,
                         double* out)
{
  if (n < 3 || nout < 1 || !k || !p || !kout || !out
      || !isfinite(p[0]) || !isfinite(p[n - 1])
      || p[0] <= 0. || p[n - 1] <= 0.) {
    log_fatal("continue_rept_power: invalid grid, buffer or endpoint power");
    exit(EXIT_FAILURE);
  }

  // A natural cubic in P(ln k) gives the logarithmic slopes at each
  // endpoint. These same slopes define the exterior power-law continuation.
  double* x = malloc1d(n);
  for (int i = 0; i < n; i++) {
    x[i] = log(k[i]);
  }
  gsl_spline* spline = gsl_spline_alloc(gsl_interp_cspline, n);
  gsl_interp_accel* lookup = gsl_interp_accel_alloc();
  if (!spline || !lookup || gsl_spline_init(spline, x, p, n)) {
    log_fatal("continue_rept_power: cannot prepare GSL spline for %d nodes", n);
    exit(EXIT_FAILURE);
  }
  const double lo = gsl_spline_eval_deriv(spline, x[0], lookup) / p[0];
  const double hi = gsl_spline_eval_deriv(spline, x[n - 1], lookup) / p[n - 1];
  for (int i = 0; i < nout; i++) {
    if (kout[i] <= k[0]) {
      out[i] = p[0] * pow(kout[i] / k[0], lo);
    } else if (kout[i] >= k[n - 1]) {
      out[i] = p[n - 1] * pow(kout[i] / k[n - 1], hi);
    } else {
      out[i] = gsl_spline_eval(spline, log(kout[i]), lookup);
    }
  }
  gsl_interp_accel_free(lookup);
  gsl_spline_free(spline);
  free(x);
}

static struct {
  int count;
  int padded;
  double* real;
  double* r;
  double* pre;
  double* post;
  fftw_complex* freq;
  fftw_complex* kernel;
  fftw_plan forward;
  fftw_plan backward;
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

static double complex tophat_mellin(double w)
{
  // Mellin transform of [3 j1(x)/x]^2 at z=3/2+i*w.
  const double complex z = 1.5 + I * w;
  gsl_sf_result a;
  gsl_sf_result pa;
  gsl_sf_result b;
  gsl_sf_result pb;
  if (gsl_sf_lngamma_complex_e(-1.25, 0.5 * w, &a, &pa)
      || gsl_sf_lngamma_complex_e(1.75, -0.5 * w, &b, &pb)) {
    log_fatal("sigma8_rept: failed top-hat Mellin coefficient at %g", w);
    exit(EXIT_FAILURE);
  }
  return 2.25 * sqrt(M_PI) * (z - 2.) / (z - 6.)
         * cexp(a.val - b.val + I * (pa.val - pb.val));
}

double sigma8_rept(int n, const double* power)
{
#ifdef _OPENMP
  if (omp_in_parallel()) {
    log_fatal("sigma8_rept: shared FFT plans require a serial caller");
    exit(EXIT_FAILURE);
  }
#endif
  if (power == NULL || n < 4 || n > INT_MAX / 4) {
    log_fatal("sigma8_rept: missing power or invalid grid count %d", n);
    exit(EXIT_FAILURE);
  }
  if (norm.count != n) {
    reset_rept_sigma8();
    int m = 1;
    while (m < 2 * n) {
      m *= 2;
    }
    const double dx = log(1e9) / (n - 1);
    const double lnxy = dx / M_PI * carg(tophat_mellin(M_PI / dx));
    norm.count = n;
    norm.padded = m;
    norm.real = fftw_alloc_real(m);
    norm.freq = fftw_alloc_complex(m / 2 + 1);
    norm.kernel = fftw_alloc_complex(m / 2 + 1);
    norm.r = malloc1d(n);
    norm.pre = malloc1d(n);
    norm.post = malloc1d(n);
    if (!norm.real || !norm.freq || !norm.kernel) {
      log_fatal("sigma8_rept: FFTW allocation failed");
      exit(EXIT_FAILURE);
    }
    norm.forward = fftw_plan_dft_r2c_1d(m, norm.real, norm.freq, FFTW_ESTIMATE);
    norm.backward =
        fftw_plan_dft_c2r_1d(m, norm.freq, norm.real, FFTW_ESTIMATE);
    if (!norm.forward || !norm.backward) {
      log_fatal("sigma8_rept: FFTW planning failed");
      exit(EXIT_FAILURE);
    }
    for (int j = 0; j <= m / 2; j++) {
      const double w = (2. * M_PI / m / dx) * j;
      norm.kernel[j] = tophat_mellin(w) * cexp(-I * w * lnxy);
    }
    for (int i = 0; i < n; i++) {
      const double k = exp(log(1e-7) + dx * i);
      const double r = exp(lnxy - dx - log(100.) + dx * i);
      norm.pre[i] = k * sqrt(k) / (2 * M_PI * M_PI);
      norm.r[i] = r;
      norm.post[i] = 1. / (m * r * sqrt(r));
    }
  }
  const int m = norm.padded;
  const int left = (m - n) / 2;
  memset(norm.real, 0, m * sizeof(double));
  for (int i = 0; i < n; i++) {
    norm.real[left + i] = norm.pre[i] * power[i];
  }
  fftw_execute(norm.forward);
  for (int j = 0; j <= m / 2; j++) {
    norm.freq[j] = conj(norm.freq[j] * norm.kernel[j]);
  }
  fftw_execute(norm.backward);
  double* variance = norm.real + (m - n - left);
  for (int i = 0; i < n; i++) {
    variance[i] *= norm.post[i];
  }
  const double r = 8.;
  double value;
  interpolate_rept_spline(n, norm.r, variance, 1, &r, &value);
  if (!(value > 0.) || !isfinite(value)) {
    log_fatal("sigma8_rept: invalid top-hat variance %g", value);
    exit(EXIT_FAILURE);
  }
  return sqrt(value);
}
