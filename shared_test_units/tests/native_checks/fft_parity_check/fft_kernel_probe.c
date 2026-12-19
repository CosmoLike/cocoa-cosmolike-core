// fft_kernel_probe.c: run the production scalar FAST-PT kernel twice.
//
// fft_parity_probe.c (same folder) checks the even-length SELECTION;
// this probe exercises the production code that CONSUMES the selected
// length. check_fft_parity.py compiles it together with the
// repository's own cfastpt/cfastpt.c (plus its utils files),
// cosmolike/basics.c, cosmolike/structs.c and log.c/src/log.c, so the
// J_abl that runs here is the working tree's J_abl, padding rules,
// length selection and all - nothing is replicated on the parity-sensitive
// path. The python driver asserts bitwise repeatability of the
// printed output across the two in-process calls, across fresh
// processes and across OpenMP thread counts, and compares the peak
// against the reference value of the repaired kernel: with an odd
// transform length, J_abl read an unwritten work-buffer entry and
// those comparisons failed (2026-11-18 defect report).
//
// Usage: fft_kernel_probe <size>
//   size = number of k points of the input spectrum. 1306 reproduces
//   the public accuracy setting (internal boost 1.187) whose padded
//   raw request 6056 formerly selected the odd length 6125; 1100 is
//   the unboosted default, whose selection was always even.
//
// Output, all on stdout:
//   sizes <size> raw <raw> selected <sel> ntotal <ntot>
//   call <i> finite <0|1> peak <max absolute value>
//   ... 3*size output values in C99 %a hexadecimal-float form, one
//   per line, exact to the last bit, for each of the two calls ...
//
// Exit codes: 0 after both calls, 1 on a failed check or allocation,
// 2 on a usage or parse error.

#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cfastpt/cfastpt.h"
#include "cosmolike/basics.h"

// Number of FAST-PT terms the probe requests: three exponent triples
// drawn from the galaxy-bias calculation, the same configuration the
// defect report used to demonstrate the odd-length failure.
#define NTERMS 3

// ---------------------------------------------------------------------------
// Integer ceiling of numerator/denominator for positive operands,
// used for the padding counts below; (a + b - 1)/b rounds the exact
// quotient up because any nonzero remainder pushes the sum past the
// next multiple of b.
//
// Returns:
//   the smallest integer at or above numerator/denominator
// ---------------------------------------------------------------------------
static long ceil_div(
    const long numerator,   // positive number of units to cover
    const long denominator  // positive block size
  )
{
  return (numerator + denominator - 1) / denominator;
}

// For each kernel, extending a spectrum explicitly should agree with
// asking FAST-PT to extrapolate it. Repeat the implicit calculation after
// changing the split between input and tail to test the cached grid too.
// A raw length of 64 fits exactly. For 66 samples J_abl rounds up to 70,
// so the four extra zeros must follow the tail, never separate it from
// the supplied values. The tensor transform keeps its original length.
static int check_tail(
    const long n,     // number of physical input samples
    const int tensor  // 1 tests the tensor kernel, 0 the scalar
  )
{
  const char* name = tensor ? "J_abJ1J2Jk" : "J_abl";
  const long high = 6;
  const long raw = n + 2*10 + 6 + high;
  if ((32 != n && 34 != n) ||
      next_even_fft_size_radix7(raw) != (32 == n ? 64 : 70)) {
    fprintf(stderr, "Unexpected high-k test length %ld\n", n);
    return 1;
  }

  // At most 34 input samples plus the six known extrapolation points.
  double x[40], power[40], results[3][40] = {{0.}};
  const double step = log(32.)/(n - 1);
  for (long i = 0; i < n; i++) {
    x[i] = exp(i*step);
    power[i] = 1./(1. + pow(x[i], 1.7));
  }
  const double slope = log(power[n-1]/power[n-2]);
  for (long j = 1; j <= high; j++) {
    x[n-1+j] = exp(log(x[n-1]) + j*step);
    power[n-1+j] = exp(log(power[n-1]) + j*slope);
  }

  int alpha = 0, beta = 0, ell = 0, p13 = 0, j1 = 0, j2 = 0, jk = 0;
  for (int call = 0; call < 3; call++) {
    const long supplied = 1 == call ? high : 0;
    fastpt_config cfg = {-2., 0.65, 10, 6, high - supplied};
    double* row = results[call];
    if (tensor) {
      J_abJ1J2Jk(x, power, n + supplied, &alpha, &beta, &j1, &j2,
                 &jk, 1, &cfg, &row);
    } else {
      J_abl(x, power, n + supplied, &alpha, &beta, &ell, &p13,
            1, &cfg, &row);
    }
  }

  // Normalize by the peak because individual rows can cross zero.
  double peak = 0., error = 0.;
  for (long i = 0; i < n; i++) {
    if (!isfinite(results[0][i]) || !isfinite(results[1][i])) {
      fprintf(stderr, "%s nonfinite high-k result at %ld\n", name, i);
      return 1;
    }
    peak = fmax(peak, fabs(results[1][i]));
    error = fmax(error, fabs(results[0][i] - results[1][i]));
  }
  if (!(peak > 0.) || error > 5.e-12 * peak ||
      0 != memcmp(results[0], results[2], (size_t)n*sizeof(double))) {
    fprintf(stderr, "%s tail mismatch at n=%ld, error=%g, peak=%g\n",
            name, n, error, peak);
    return 1;
  }
  return 0;
}

int main(
    int argc,     // number of command-line arguments
    char* argv[]  // test mode and its arguments
  )
{
  if (argc != 2) {
    fprintf(stderr, "usage: fft_kernel_probe <size>\n");
    return 2;
  }
  char* end = NULL;
  errno = 0;
  const long size = strtol(argv[1], &end, 10);
  if (end == argv[1] || *end != '\0' || errno == ERANGE || size < 4) {
    fprintf(stderr, "fft_kernel_probe: size must be an integer >= 4\n");
    return 2;
  }

  // The largest ceiling operation below forms 1500*size + 1099.
  if (size > (LONG_MAX - 1099)/1500) {
    fprintf(stderr, "fft_kernel_probe: padded grid would overflow\n");
    return 2;
  }

  // The padding rules of the scalar bias tables: pad and
  // extrapolation counts scale with the point count so the padded
  // ln-k spans stay fixed (1500 and 500 points at the default 1100).
  // At size 1306 this gives N_pad 1781 and N_extrap 594 on each side,
  // the raw request 6056 of the defect report.
  fastpt_config config;
  config.nu = -2.0;
  config.c_window_width = 0.65;
  config.N_pad = ceil_div(1500 * size, 1100);
  config.N_extrap_low = ceil_div(500 * size, 1100);
  config.N_extrap_high = config.N_extrap_low;

  const long raw = size + 2 * config.N_pad
                        + config.N_extrap_low + config.N_extrap_high;
  // The length J_abl is about to use, printed for the driver: J_abl
  // keeps its selected length in function-local static variables with
  // no read-out function, so the probe asks the same
  // next_even_fft_size_radix7 the production call site asks. The
  // production call inside J_abl itself is guarded by the
  // repeatability and reference-peak assertions on this probe's
  // output.
  const long selected = next_even_fft_size_radix7(raw);
  // The convolution transform length J_abl derives from the selected
  // length; it has no evenness requirement of its own.
  const long ntotal = next_fft_size(2 * selected + 1);
  printf("sizes %ld raw %ld selected %ld ntotal %ld\n",
         size, raw, selected, ntotal);

  // A smooth positive spectrum on a log-spaced grid from 1e-4 to 10:
  // the same synthetic input the defect report used, so the repaired
  // kernel's reference peak applies.
  double* wavenumber = (double*) malloc(size * sizeof(double));
  double* power = (double*) malloc(size * sizeof(double));
  if (wavenumber == NULL || power == NULL) {
    fprintf(stderr, "fft_kernel_probe: input allocation failed\n");
    free(wavenumber);
    free(power);
    return 1;
  }
  const double log_low = log(1.0e-4);
  const double log_step = (log(10.0) - log_low) / (double)(size - 1);
  for (long i = 0; i < size; i++) {
    wavenumber[i] = exp(log_low + (double)i * log_step);
    const double ratio = wavenumber[i] / 0.15;
    const double suppression = 1.0 + ratio * ratio;
    power[i] = 1.0e4 * pow(wavenumber[i], 0.96)
                     / (suppression * suppression);
  }

  // Three galaxy-bias exponent triples; isP13type is unused by J_abl
  // and stays zero.
  int alpha[NTERMS] = {0, 0, 1};
  int beta[NTERMS] = {0, 0, -1};
  int ell[NTERMS] = {0, 2, 1};
  int is_p13[NTERMS] = {0, 0, 0};

  double* rows[NTERMS] = {NULL};
  for (int term = 0; term < NTERMS; term++) {
    rows[term] = (double*) malloc(size * sizeof(double));
    if (rows[term] == NULL) {
      fprintf(stderr, "fft_kernel_probe: output allocation failed\n");
      for (int allocated = 0; allocated < term; allocated++) {
        free(rows[allocated]);
      }
      free(wavenumber);
      free(power);
      return 1;
    }
  }

  for (int call = 0; call < 2; call++) {
    // A fixed zero baseline before every call, so the printed output
    // reflects exactly what the kernel writes; the second call
    // exercises J_abl's cached plans and grids (the first call built
    // them).
    for (int term = 0; term < NTERMS; term++) {
      memset(rows[term], 0, size * sizeof(double));
    }
    J_abl(wavenumber, power, size, alpha, beta, ell, is_p13,
          NTERMS, &config, rows);
    int all_finite = 1;
    double peak = 0.0;
    for (int term = 0; term < NTERMS; term++) {
      for (long i = 0; i < size; i++) {
        const double value = rows[term][i];
        if (!isfinite(value)) {
          all_finite = 0;
        }
        if (fabs(value) > peak) {
          peak = fabs(value);
        }
      }
    }
    printf("call %d finite %d peak %.17g\n", call, all_finite, peak);
    // %a prints the exact bits of each double (hexadecimal floating
    // point), so the driver's string comparison of these lines is a
    // bitwise comparison of the kernel output.
    for (int term = 0; term < NTERMS; term++) {
      for (long i = 0; i < size; i++) {
        printf("%a\n", rows[term][i]);
      }
    }
  }
  // These calls follow the main probe so its first FFT remains cold.
  int failed = 0;
  for (int tensor = 0; tensor <= 1; tensor++) {
    if (check_tail(32, tensor) || check_tail(34, tensor)) {
      failed = 1;
      break;
    }
  }
  free(wavenumber);
  free(power);
  for (int term = 0; term < NTERMS; term++) {
    free(rows[term]);
  }
  return failed;
}
