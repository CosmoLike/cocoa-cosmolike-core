#ifndef COSMOLIKE_EXP4_H
#define COSMOLIKE_EXP4_H

#include <math.h>
#include <stdint.h>
#include "simd4.h"

// Four double exponentials. The vector path is restricted to normal results;
// exceptional lanes retain the platform exp() result and its edge behavior.
// No fast-math or architecture-specific intrinsics are required.
// scalar: for (j = 0; j < 4; ++j) out[j] = exp(input[j]);
// Each lane belongs to one power sample. Callers finish short rows.
static inline v4d cosmolike_exp4(
    v4d input // four natural logarithms, return their exponentials
  )
{
#if !defined(SIMDE_X86_AVX2_NATIVE)
  // On Apple silicon the platform exponential keeps the original
  // power-table rounding. Only this leaf varies with the target.
  double x[4];
  // Get the four arguments in lane order.
  simde_mm256_storeu_pd(x, input);
  for (int i=0; i<4; i++) x[i] = exp(x[i]);
  // Return the four exponentials in that same order.
  return simde_mm256_loadu_pd(x);
#else
  // For |x| <= 700, n = round(x/ln 2) stays in [-1010,1010].
  // Ordered quiet comparisons exclude NaNs. Replace exceptional
  // lanes by zero for the polynomial and evaluate them in libm below.
  // Lower limit for the four arguments.
  const v4d lo = simde_mm256_set1_pd(-700.0);
  // Upper limit for the four arguments.
  const v4d hi = simde_mm256_set1_pd(700.0);
  // Select x >= -700.
  const v4d ge = simde_mm256_cmp_pd(input, lo, SIMDE_CMP_GE_OQ);
  // Select x <= 700.
  const v4d le = simde_mm256_cmp_pd(input, hi, SIMDE_CMP_LE_OQ);
  // Require both limits in each lane.
  const v4d valid = simde_mm256_and_pd(ge, le);
  // Pack the four decisions into the low four bits of one integer.
  const int valid_bits = simde_mm256_movemask_pd(valid);
  // Replace rejected arguments by zero during range reduction.
  const v4d x = simde_mm256_and_pd(input, valid);

  // Write exp(x) = 2^n exp(r), n the nearest integer to x/ln(2).
  // Broadcast 1/ln(2) for conversion to base two.
  const v4d inv_ln2 = simde_mm256_set1_pd(0x1.71547652b82fep+0);
  // Count powers of two before rounding.
  const v4d powers = simde_mm256_mul_pd(x, inv_ln2);
  // Choose n so that |r| <= ln(2)/2.
  const v4d n = simde_mm256_round_pd(powers,
      SIMDE_MM_FROUND_TO_NEAREST_INT | SIMDE_MM_FROUND_NO_EXC);
  // Use a truncated high part so n*ln2_hi fits exactly.
  const v4d ln2_hi = simde_mm256_set1_pd(0x1.62e42fee00000p-1);
  // Portion of x carried by those n powers of two.
  const v4d leading = simde_mm256_mul_pd(n, ln2_hi);
  // Remove the large part before adding the small correction.
  const v4d main_r = simde_mm256_sub_pd(x, leading);
  // Broadcast minus the omitted low part of ln(2).
  const v4d neg_ln2_lo = simde_mm256_set1_pd(-0x1.a39ef35793c76p-33);
  // Correction for each exponent n.
  const v4d minus_low = simde_mm256_mul_pd(n, neg_ln2_lo);
  // Small argument for the polynomial.
  const v4d r = simde_mm256_add_pd(main_r, minus_low);

  // The linear part of exp(r) is 1 + main_r + minus_low. Add the
  // small correction to terms of order r^2 before restoring main_r.
  // On |r| <= ln(2)/2, the degree-14 series has coefficients 1/j!.
  // Evaluate even and odd powers in parallel as polynomials in r^2.
  // One multiplication advances each series by two powers of r.
  const v4d square = simde_mm256_mul_pd(r, r);
  // Start the even series at 1/14!.
  v4d even = simde_mm256_set1_pd(1.0/87178291200.0);
  // Start the odd series at 1/13!.
  v4d odd = simde_mm256_set1_pd(1.0/6227020800.0);
  // Coefficient of r^12 in exp(r).
  const v4d c12 = simde_mm256_set1_pd(1.0/479001600.0);
  // Include degree 12 in the even series.
  even = cosmo_fmadd4(even, square, c12);
  // Coefficient of r^11 in exp(r).
  const v4d c11 = simde_mm256_set1_pd(1.0/39916800.0);
  // Include degree 11 in the odd series.
  odd = cosmo_fmadd4(odd, square, c11);
  // Coefficient of r^10 in exp(r).
  const v4d c10 = simde_mm256_set1_pd(1.0/3628800.0);
  // Include degree 10 in the even series.
  even = cosmo_fmadd4(even, square, c10);
  // Coefficient of r^9 in exp(r).
  const v4d c9 = simde_mm256_set1_pd(1.0/362880.0);
  // Include degree 9 in the odd series.
  odd = cosmo_fmadd4(odd, square, c9);
  // Coefficient of r^8 in exp(r).
  const v4d c8 = simde_mm256_set1_pd(1.0/40320.0);
  // Include degree 8 in the even series.
  even = cosmo_fmadd4(even, square, c8);
  // Coefficient of r^7 in exp(r).
  const v4d c7 = simde_mm256_set1_pd(1.0/5040.0);
  // Include degree 7 in the odd series.
  odd = cosmo_fmadd4(odd, square, c7);
  // Coefficient of r^6 in exp(r).
  const v4d c6 = simde_mm256_set1_pd(1.0/720.0);
  // Include degree 6 in the even series.
  even = cosmo_fmadd4(even, square, c6);
  // Coefficient of r^5 in exp(r).
  const v4d c5 = simde_mm256_set1_pd(1.0/120.0);
  // Include degree 5 in the odd series.
  odd = cosmo_fmadd4(odd, square, c5);
  // Coefficient of r^4 in exp(r).
  const v4d c4 = simde_mm256_set1_pd(1.0/24.0);
  // Include degree 4 in the even series.
  even = cosmo_fmadd4(even, square, c4);
  // Coefficient of r^3 in exp(r).
  const v4d c3 = simde_mm256_set1_pd(1.0/6.0);
  // Include degree 3 in the odd series.
  odd = cosmo_fmadd4(odd, square, c3);
  // Coefficient of r^2 in exp(r).
  const v4d c2 = simde_mm256_set1_pd(1.0/2.0);
  // Include degree 2 in the even series.
  even = cosmo_fmadd4(even, square, c2);
  // Combine the even and odd terms starting at degree two.
  const v4d p = cosmo_fmadd4(odd, r, even);
  // Scale by r^2 and add the small range correction first.
  const v4d tail = cosmo_fmadd4(p, square, minus_low);
  // Restore the rest of the linear term.
  const v4d change = simde_mm256_add_pd(main_r, tail);
  // Constant term of exp(r).
  const v4d unit = simde_mm256_set1_pd(1.0);
  // Approximation to exp(r) on the reduced interval.
  const v4d reduced = simde_mm256_add_pd(unit, change);

  // A binary64 double has a sign, 11 exponent bits and 52 fraction
  // bits. At 1.5*2^52 adjacent doubles differ by one, so adding an
  // integer places that integer in the low bits of the fraction.
  // Include the exponent bias, 1023, in the common offset.
  const v4d bias = simde_mm256_set1_pd(0x1.8p52 + 1023.0);
  // The low eleven bits now hold n+1023, an integer from 13 to 2033.
  const v4d bits = simde_mm256_add_pd(n, bias);
  // Read those bits as integers without converting the numbers.
  const simde__m256i encoded = simde_mm256_castpd_si256(bits);
  // Place them in the exponent field with a zero fraction.
  const simde__m256i shifted = simde_mm256_slli_epi64(encoded, 52);
  // The resulting positive doubles equal 2^n exactly.
  const v4d scale = simde_mm256_castsi256_pd(shifted);
  // Undo range reduction to recover exp(x).
  const v4d result = simde_mm256_mul_pd(reduced, scale);
  // 15 is binary 1111. All four lanes used the polynomial.
  if (15 == valid_bits) {
    return result;
  }
  double in[4], out[4];
  // Retrieve all arguments, including the exceptional ones.
  simde_mm256_storeu_pd(in, input);
  // Keep the valid polynomial results.
  simde_mm256_storeu_pd(out, result);
  for (int i=0; i<4; i++) {
    if (!(valid_bits & (1 << i))) {
      out[i] = exp(in[i]);
    }
  }
  // Reassemble the polynomial and libm results.
  return simde_mm256_loadu_pd(out);
#endif
}
#endif
