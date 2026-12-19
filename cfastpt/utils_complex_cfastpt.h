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
void f_z(double z_real, const double *z_imag, double complex *fz, long N);

// gamma_ratios: gl[i] = Gamma((l+nu+I*eta[i])/2)
//   / Gamma((3+l-nu-I*eta[i])/2), i < N.
void gamma_ratios(double l, double nu, const double *eta,
                  double complex *gl, long N);

// g_m_vals: gm[i] = Gamma((mu+1+q_real+I*q_imag[i])/2)
//   / Gamma((mu+1-q_real-I*q_imag[i])/2), i < N (the g_m kernels).
void g_m_vals(double mu, double q_real, const double *q_imag,
              double complex *gm, long N);

// fftconvolve_real: out[k] = sum_j in1[j] * in2[k-j], k < N1 + N2 - 1
// (linear convolution by FFT). Not thread-safe: static plans/buffers.
void fftconvolve_real(const double *in1, const double *in2,
                      long N1, long N2, double *out);

#ifdef __cplusplus
}
#endif
#endif // HEADER GUARD
