#ifndef COSMOLIKE_EXP4_H
#define COSMOLIKE_EXP4_H

#include <math.h>
#include <stdint.h>
#include "simd4.h"

// Four double exponentials. The vector path is restricted to normal results;
// exceptional lanes retain the platform exp() result and its edge behavior.
// No fast-math or architecture-specific intrinsics are required.
static inline v4d cosmolike_exp4(
    v4d input // four natural logarithms, return their exponentials
  )
{
#if !defined(SIMDE_X86_AVX2_NATIVE)
  // On Apple silicon the platform exponential keeps the original
  // power-table rounding. Only this leaf varies with the target.
  double x[4];
  simde_mm256_storeu_pd(x, input);
  for (int i=0; i<4; i++) x[i] = exp(x[i]);
  return simde_mm256_loadu_pd(x);
#else
  // For |x| <= 700, n = round(x/ln 2) stays in [-1010,1010].
  // Ordered quiet comparisons exclude NaNs. Replace exceptional
  // lanes by zero for the polynomial and evaluate them in libm below.
  const v4d lo = simde_mm256_set1_pd(-700.0);
  const v4d hi = simde_mm256_set1_pd(700.0);
  const v4d ge = simde_mm256_cmp_pd(input, lo, SIMDE_CMP_GE_OQ);
  const v4d le = simde_mm256_cmp_pd(input, hi, SIMDE_CMP_LE_OQ);
  const v4d valid = simde_mm256_and_pd(ge, le);
  const int valid_bits = simde_mm256_movemask_pd(valid);
  const v4d x = simde_mm256_and_pd(input, valid);

  // n = nearest integer to x/log(2). Split log(2) keeps the subtraction
  // precise even when |n| approaches 1010. The hexadecimal constants
  // below are 1/ln 2, the high part of ln 2, and minus its low part.
  const v4d n = simde_mm256_round_pd(
      simde_mm256_mul_pd(x, simde_mm256_set1_pd(0x1.71547652b82fep+0)),
      SIMDE_MM_FROUND_TO_NEAREST_INT | SIMDE_MM_FROUND_NO_EXC);
  const v4d main_r = simde_mm256_sub_pd(x,
      simde_mm256_mul_pd(n, simde_mm256_set1_pd(0x1.62e42fee00000p-1)));
  const v4d minus_low = simde_mm256_mul_pd(n,
      simde_mm256_set1_pd(-0x1.a39ef35793c76p-33));
  const v4d r = simde_mm256_add_pd(main_r, minus_low);

  // The linear part of exp(r) is 1 + main_r + minus_low. Add the
  // small correction to terms of order r^2 before restoring main_r.
  // On |r| <= ln(2)/2, the degree-14 series has coefficients 1/j!.
  // Evaluate even and odd powers in parallel as polynomials in r^2.
  const v4d square = simde_mm256_mul_pd(r, r);
  v4d even = simde_mm256_set1_pd(1.0/87178291200.0);
  v4d odd  = simde_mm256_set1_pd(1.0/6227020800.0);
  even = cosmo_fmadd4(even, square,
      simde_mm256_set1_pd(1.0/479001600.0));
  odd = cosmo_fmadd4(odd, square,
      simde_mm256_set1_pd(1.0/39916800.0));
  even = cosmo_fmadd4(even, square,
      simde_mm256_set1_pd(1.0/3628800.0));
  odd = cosmo_fmadd4(odd, square,
      simde_mm256_set1_pd(1.0/362880.0));
  even = cosmo_fmadd4(even, square,
      simde_mm256_set1_pd(1.0/40320.0));
  odd = cosmo_fmadd4(odd, square,
      simde_mm256_set1_pd(1.0/5040.0));
  even = cosmo_fmadd4(even, square,
      simde_mm256_set1_pd(1.0/720.0));
  odd = cosmo_fmadd4(odd, square,
      simde_mm256_set1_pd(1.0/120.0));
  even = cosmo_fmadd4(even, square,
      simde_mm256_set1_pd(1.0/24.0));
  odd = cosmo_fmadd4(odd, square,
      simde_mm256_set1_pd(1.0/6.0));
  even = cosmo_fmadd4(even, square,
      simde_mm256_set1_pd(1.0/2.0));
  const v4d p = cosmo_fmadd4(odd, r, even);
  const v4d tail = cosmo_fmadd4(p, square, minus_low);
  const v4d reduced = simde_mm256_add_pd(simde_mm256_set1_pd(1.0),
      simde_mm256_add_pd(main_r, tail));

  // At 1.5*2^52 a double steps by one. The low bits after adding n+1023
  // give the biased binary64 exponent, already integral and in [13,2033].
  const v4d bits = simde_mm256_add_pd(n,
      simde_mm256_set1_pd(0x1.8p52 + 1023.0));
  const v4d scale = simde_mm256_castsi256_pd(
      simde_mm256_slli_epi64(simde_mm256_castpd_si256(bits), 52));
  const v4d result = simde_mm256_mul_pd(reduced, scale);
  // 15 is binary 1111. All four lanes used the polynomial.
  if (15 == valid_bits) {
    return result;
  }
  double in[4], out[4];
  simde_mm256_storeu_pd(in, input);
  simde_mm256_storeu_pd(out, result);
  for (int i=0; i<4; i++) {
    if (!(valid_bits & (1 << i))) {
      out[i] = exp(in[i]);
    }
  }
  return simde_mm256_loadu_pd(out);
#endif
}
#endif
