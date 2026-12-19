#include <complex.h>
#include <fftw3.h>

#ifndef __CFASTPT_UTILS_COMPLEX_CFASTPT_H
#define __CFASTPT_UTILS_COMPLEX_CFASTPT_H
#ifdef __cplusplus
extern "C" {
#endif

// Gamma-ratio kernels and the real FFT convolution of FAST-PT
// (cfastpt/utils_complex_cfastpt.c). f_z, gamma_ratios and g_m_vals
// keep no static state; their loops can run serially without OpenMP.

// f_z: fz[i] = sqrt(pi)/2 * 2^z * Gamma((1+z)/2) / Gamma((2-z)/2) at
// z = z_real + I*z_imag[i], i < N (the output kernel of J_abl).
void f_z(
    double z_real,        // real part of complex argument
    const double *z_imag, // imaginary parts of complex arguments
    double complex *fz,   // output complex function values
    long N                // number of samples
  );

// gamma_ratios: gl[i] = Gamma((l+nu+I*eta[i])/2)
//   / Gamma((3+l-nu-I*eta[i])/2), i < N.
void gamma_ratios(
    double l,           // angular multipole
    double nu,          // FFTLog bias exponent
    const double *eta,  // Fourier frequencies [N]
    double complex *gl, // output gamma ratios
    long N              // number of samples
  );

// g_m_vals: gm[i] = Gamma((mu+1+q_real+I*q_imag[i])/2)
//   / Gamma((mu+1-q_real-I*q_imag[i])/2), i < N (the g_m kernels).
void g_m_vals(
    double mu,            // Bessel order
    double q_real,        // real FFTLog exponent
    const double *q_imag, // imaginary FFTLog exponents
    double complex *gm,   // output FFTLog gamma factors
    long N                // number of samples
  );

// fftconvolve_real: out[k] = sum_j in1[j] * in2[k-j], k < N1 + N2 - 1
// (linear convolution by FFT). Not thread-safe: static plans/buffers.
void fftconvolve_real(
    const double *in1, // first input sequence
    const double *in2, // second input sequence
    long N1,           // first input length
    long N2,           // second input length
    double *out        // full real convolution [N1+N2-1]
  );

#ifdef __cplusplus
}
#endif
#endif // HEADER GUARD
