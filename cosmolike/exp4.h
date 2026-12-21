#ifndef COSMOLIKE_EXP4_H
#define COSMOLIKE_EXP4_H

#include <math.h>
#include <stdint.h>
#include "simd4.h"

// Four independent double exponentials, used by power tables, covariance
// spectra, and BiHalofit shape factors. The scalar equivalent is:
//   for (int j = 0; j < 4; ++j) out[j] = exp(input[j]);
// Callers finish any trailing one to three values with scalar exp().
//
// On hosts without native 256-bit AVX2, call the system exp() per lane.
// This avoids emulating 256-bit operations on the 128-bit NEON vectors
// of Apple silicon. Native AVX2 uses five stages.
//
// 1. Accept |x| <= 700. Beyond exp(709.78) binary64 overflows; below about
//    exp(-708.4) results enter the subnormal range. Here the rounded base-two
//    exponent n stays in [-1010, 1010], so 2^n is normal. Rejected and NaN
//    lanes become +0 during vector math, then use libm exp() in stage 5.
//
// 2. Reduce x = n*ln(2) + r, n = round(x/ln(2)), |r| about <= ln(2)/2.
//    Split ln(2) into hi + lo. The low 21 fraction bits of hi are zero:
//    multiplying its 32 significant bits by |n| < 2^10 is exact in a
//    53-bit double. Subtract that product first, then add -n*lo to retain
//    the small correction without cancellation against a large x.
//
// 3. Approximate exp(r) with the degree-14 Taylor series. With
//    q = ln(2)/2 about 0.3466, the absolute remainder is bounded by
//    exp(q)*q^15/15! about 1.352e-19 (roughly 1600 times below binary64
//    epsilon 2.22e-16). This bounds the series truncation, not rounding
//    in range reduction, polynomial evaluation, or final scaling.
//    For s = r^2, evaluate two independent Horner chains:
//      even(s) = 1/2! + s*(1/4! + ... + s*(1/14!))
//      odd(s)  = 1/3! + s*(1/5! + ... + s*(1/13!))
//      exp(r)  ~ 1 + main_r + (minus_low + s*(even(s) + r*odd(s))).
//    The CPU can overlap these independent multiply-adds.
//    Fold tiny minus_low into the order-r^2 tail before adding main_r and
//    1, preserving more of the range-reduction correction's low bits.
//
// 4. Form exact 2^n from IEEE-754 binary64 bits:
//      [sign: bit 63 | exponent: bits 62..52 | fraction: bits 51..0]
//      value = (-1)^sign * 2^(exponent-1023) * (1+fraction/2^52).
//    With sign = fraction = 0, (n+1023)<<52 encodes 2^n. Doubles near
//    1.5*2^52 have spacing 1, so adding n to (1.5*2^52 + 1023) puts
//    n+1023 (13..2033) in the low 11 bits of its representation. A
//    bit reinterpretation and left shift put those bits in the exponent
//    field. For n=1, the low bits hold 1024; after shifting, the double
//    has exponent 1024 and value 2^(1024-1023) = 2 exactly.
//
// 5. If all four lanes passed, return. Otherwise use system exp() only
//    for rejected lanes, preserving its +/-Inf, NaN, and underflow behavior.
//
// Hex floats such as 0x1.62e42fee00000p-1 mean a hexadecimal significand
// times a power of two. They spell the chosen binary64 constants exactly,
// without a runtime division or decimal-to-binary conversion.
static inline v4d cosmolike_exp4(
    v4d input // four natural logarithms, return their exponentials
  )
{
#if !defined(SIMDE_X86_AVX2_NATIVE)
  // A scalar exp() per lane is preferable to emulating 256-bit AVX2 here.
  double x[4];
  simde_mm256_storeu_pd(x, input);

  for (int i=0; i<4; i++) x[i] = exp(x[i]);

  return simde_mm256_loadu_pd(x);
#else
  // --- Stage 1: select lanes that stay in the normal-result range. ---
  // Lower limit for the four arguments.
  const v4d lo = simde_mm256_set1_pd(-700.0);
  // Upper limit for the four arguments.
  const v4d hi = simde_mm256_set1_pd(700.0);

  // Ordered comparisons reject NaNs. The quiet form suppresses the
  // invalid exception for quiet NaNs. A true mask has all bits set.
  // Select x >= -700.
  const v4d ge = simde_mm256_cmp_pd(input, lo, SIMDE_CMP_GE_OQ);
  // Select x <= 700.
  const v4d le = simde_mm256_cmp_pd(input, hi, SIMDE_CMP_LE_OQ);
  // Require both limits in each lane.
  const v4d valid = simde_mm256_and_pd(ge, le);
  // movemask collects each lane's sign bit into bits 0..3: 15 = 0b1111.
  const int valid_bits = simde_mm256_movemask_pd(valid);
  // Bitwise AND keeps accepted inputs and turns rejected lanes into +0.0.
  const v4d x = simde_mm256_and_pd(input, valid);

  // --- Stage 2: Cody-Waite reduction, exp(x) = 2^n * exp(r). ---
  // 1/ln(2) ~= 1.4426950408889634 converts to a base-two exponent.
  const v4d inv_ln2 = simde_mm256_set1_pd(0x1.71547652b82fep+0);
  // Count powers of two before rounding.
  const v4d powers = simde_mm256_mul_pd(x, inv_ln2);
  // Round to nearest integer, ties to even; NO_EXC suppresses the inexact
  // floating-point flag raised by rounding a noninteger value.
  const v4d n = simde_mm256_round_pd(powers,
      SIMDE_MM_FROUND_TO_NEAREST_INT | SIMDE_MM_FROUND_NO_EXC);

  // ln2_hi ~= 0.6931471803691238; 21 trailing zero fraction bits make
  // n*ln2_hi exact for |n| <= 1010.
  const v4d ln2_hi = simde_mm256_set1_pd(0x1.62e42fee00000p-1);
  // Portion of x carried by those n powers of two.
  const v4d leading = simde_mm256_mul_pd(n, ln2_hi);
  // Remove the large part before adding the small correction.
  const v4d main_r = simde_mm256_sub_pd(x, leading);
  // -ln2_lo ~= -1.9082149292705877e-10. The hi+lo pair approximates
  // ln(2) more closely than either binary64 part alone.
  const v4d neg_ln2_lo = simde_mm256_set1_pd(-0x1.a39ef35793c76p-33);
  // Correction for each exponent n.
  const v4d minus_low = simde_mm256_mul_pd(n, neg_ln2_lo);
  // Small argument for the polynomial.
  const v4d r = simde_mm256_add_pd(main_r, minus_low);

  // --- Stage 3: degree-14 exp(r) series in two Horner chains. ---
  // Compile-time rounded 1/j! constants avoid runtime divisions.
  // One multiplication by square advances either chain by two powers of r.
  const v4d square = simde_mm256_mul_pd(r, r);

  // Start the even series at 1/14!.
  v4d even = simde_mm256_set1_pd(0x1.93974a8c07c9dp-37);
  // Start the odd series at 1/13!.
  v4d odd = simde_mm256_set1_pd(0x1.6124613a86d09p-33);

  // Coefficient 1/12! of r^12 in exp(r).
  const v4d c12 = simde_mm256_set1_pd(0x1.1eed8eff8d898p-29);
  // Include degree 12 in the even series.
  even = cosmo_fmadd4(even, square, c12);
  // Coefficient 1/11! of r^11 in exp(r).
  const v4d c11 = simde_mm256_set1_pd(0x1.ae64567f544e4p-26);
  // Include degree 11 in the odd series.
  odd = cosmo_fmadd4(odd, square, c11);

  // Coefficient 1/10! of r^10 in exp(r).
  const v4d c10 = simde_mm256_set1_pd(0x1.27e4fb7789f5cp-22);
  // Include degree 10 in the even series.
  even = cosmo_fmadd4(even, square, c10);
  // Coefficient 1/9! of r^9 in exp(r).
  const v4d c9 = simde_mm256_set1_pd(0x1.71de3a556c734p-19);
  // Include degree 9 in the odd series.
  odd = cosmo_fmadd4(odd, square, c9);

  // Coefficient 1/8! of r^8 in exp(r).
  const v4d c8 = simde_mm256_set1_pd(0x1.a01a01a01a01ap-16);
  // Include degree 8 in the even series.
  even = cosmo_fmadd4(even, square, c8);
  // Coefficient 1/7! of r^7 in exp(r).
  const v4d c7 = simde_mm256_set1_pd(0x1.a01a01a01a01ap-13);
  // Include degree 7 in the odd series.
  odd = cosmo_fmadd4(odd, square, c7);

  // Coefficient 1/6! of r^6 in exp(r).
  const v4d c6 = simde_mm256_set1_pd(0x1.6c16c16c16c17p-10);
  // Include degree 6 in the even series.
  even = cosmo_fmadd4(even, square, c6);
  // Coefficient 1/5! of r^5 in exp(r).
  const v4d c5 = simde_mm256_set1_pd(0x1.1111111111111p-7);
  // Include degree 5 in the odd series.
  odd = cosmo_fmadd4(odd, square, c5);

  // Coefficient 1/4! of r^4 in exp(r).
  const v4d c4 = simde_mm256_set1_pd(0x1.5555555555555p-5);
  // Include degree 4 in the even series.
  even = cosmo_fmadd4(even, square, c4);
  // Coefficient 1/3! of r^3 in exp(r).
  const v4d c3 = simde_mm256_set1_pd(0x1.5555555555555p-3);
  // Include degree 3 in the odd series.
  odd = cosmo_fmadd4(odd, square, c3);

  // Coefficient 1/2! of r^2 in exp(r).
  const v4d c2 = simde_mm256_set1_pd(0.5);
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

  // --- Stage 4: construct exact 2^n from binary64 exponent bits. ---
  // At 1.5*2^52 adjacent doubles differ by one, so adding an integer
  // places it directly in the low fraction bits without int64 conversion.
  // Include the exponent bias, 1023, in the common offset.
  const v4d bias = simde_mm256_set1_pd(0x1.8p52 + 1023.0);
  // The low eleven bits now hold n+1023, an integer from 13 to 2033.
  const v4d bits = simde_mm256_add_pd(n, bias);

  // These casts reinterpret bit patterns at no cost; they do not convert
  // the numerical values. Shift the low 11 bits into the exponent field.
  const simde__m256i encoded = simde_mm256_castpd_si256(bits);
  // Place them in the exponent field with a zero fraction.
  const simde__m256i shifted = simde_mm256_slli_epi64(encoded, 52);
  // The resulting positive doubles equal 2^n exactly.
  const v4d scale = simde_mm256_castsi256_pd(shifted);

  // Undo range reduction to recover exp(x).
  const v4d result = simde_mm256_mul_pd(reduced, scale);

  // --- Stage 5: return fast, or repair exceptional lanes with libm. ---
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
    // Bit i is zero only for |input[i]| > 700 or NaN.
    if (!(valid_bits & (1 << i))) {
      out[i] = exp(in[i]);
    }
  }
  // Reassemble the polynomial and libm results.
  return simde_mm256_loadu_pd(out);
#endif
}
#endif
