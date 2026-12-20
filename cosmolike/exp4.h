#ifndef COSMOLIKE_EXP4_H
#define COSMOLIKE_EXP4_H

#include <math.h>
#include <stdint.h>
#include <simde/x86/avx2.h>
#include <simde/x86/fma.h>

// Four double exponentials. The vector path is restricted to normal results;
// exceptional lanes retain the platform exp() result and its edge behavior.
// No fast-math or architecture-specific intrinsics are required.
static inline simde__m256d cosmolike_exp4(simde__m256d input)
{
  const simde__m256d lo = simde_mm256_set1_pd(-700.0);
  const simde__m256d hi = simde_mm256_set1_pd(700.0);
  const simde__m256d ge = simde_mm256_cmp_pd(input, lo, SIMDE_CMP_GE_OQ);
  const simde__m256d le = simde_mm256_cmp_pd(input, hi, SIMDE_CMP_LE_OQ);
  const simde__m256d valid = simde_mm256_and_pd(ge, le);
  const int valid_bits = simde_mm256_movemask_pd(valid);
  const simde__m256d x = simde_mm256_and_pd(input, valid);

  // n = nearest integer to x/log(2). Split log(2) keeps the subtraction
  // precise even when |n| approaches 1010.
  const simde__m256d n = simde_mm256_round_pd(
      simde_mm256_mul_pd(x, simde_mm256_set1_pd(0x1.71547652b82fep+0)),
      SIMDE_MM_FROUND_TO_NEAREST_INT | SIMDE_MM_FROUND_NO_EXC);
  const simde__m256d main_r = simde_mm256_sub_pd(x,
      simde_mm256_mul_pd(n, simde_mm256_set1_pd(0x1.62e42fee00000p-1)));
  const simde__m256d minus_low = simde_mm256_mul_pd(n,
      simde_mm256_set1_pd(-0x1.a39ef35793c76p-33));
  const simde__m256d r = simde_mm256_add_pd(main_r, minus_low);

  // The linear part of exp(r) is 1 + main_r + minus_low. Add the
  // small correction to terms of order r^2 before restoring main_r.
  // Split the degree-14 series by parity to keep two chains independent.
  const simde__m256d square = simde_mm256_mul_pd(r, r);
  simde__m256d even = simde_mm256_set1_pd(1.0/87178291200.0);
  simde__m256d odd  = simde_mm256_set1_pd(1.0/6227020800.0);
  even = simde_mm256_fmadd_pd(even, square,
      simde_mm256_set1_pd(1.0/479001600.0));
  odd = simde_mm256_fmadd_pd(odd, square,
      simde_mm256_set1_pd(1.0/39916800.0));
  even = simde_mm256_fmadd_pd(even, square,
      simde_mm256_set1_pd(1.0/3628800.0));
  odd = simde_mm256_fmadd_pd(odd, square,
      simde_mm256_set1_pd(1.0/362880.0));
  even = simde_mm256_fmadd_pd(even, square,
      simde_mm256_set1_pd(1.0/40320.0));
  odd = simde_mm256_fmadd_pd(odd, square,
      simde_mm256_set1_pd(1.0/5040.0));
  even = simde_mm256_fmadd_pd(even, square,
      simde_mm256_set1_pd(1.0/720.0));
  odd = simde_mm256_fmadd_pd(odd, square,
      simde_mm256_set1_pd(1.0/120.0));
  even = simde_mm256_fmadd_pd(even, square,
      simde_mm256_set1_pd(1.0/24.0));
  odd = simde_mm256_fmadd_pd(odd, square,
      simde_mm256_set1_pd(1.0/6.0));
  even = simde_mm256_fmadd_pd(even, square,
      simde_mm256_set1_pd(1.0/2.0));
  const simde__m256d p = simde_mm256_fmadd_pd(odd, r, even);
  const simde__m256d tail = simde_mm256_fmadd_pd(p, square, minus_low);
  const simde__m256d reduced = simde_mm256_add_pd(simde_mm256_set1_pd(1.0),
      simde_mm256_add_pd(main_r, tail));

  // At 1.5*2^52 a double steps by one. The low bits after adding n+1023
  // give the biased binary64 exponent, already integral and in [13,2033].
  const simde__m256d bits = simde_mm256_add_pd(n,
      simde_mm256_set1_pd(0x1.8p52 + 1023.0));
  const simde__m256d scale = simde_mm256_castsi256_pd(
      simde_mm256_slli_epi64(simde_mm256_castpd_si256(bits), 52));
  const simde__m256d result = simde_mm256_mul_pd(reduced, scale);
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
}
#endif
