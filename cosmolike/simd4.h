#ifndef COSMOLIKE_SIMD4_H
#define COSMOLIKE_SIMD4_H

#include <simde/x86/avx2.h>
#include <simde/x86/fma.h>

// SIMD applies one operation to several values at once. SIMDe gives
// the same C expressions to different CPUs. A v4d holds four doubles,
// called lanes 0..3, in one AVX register or two NEON registers. Callers
// supply complete groups here and handle any partial group themselves.
typedef simde__m128d v2d;
typedef simde__m256d v4d;

// Each lane computes one independent a*b + c. A fused operation rounds
// only the final sum. At four lanes SIMDe can fall back to multiplying
// and then adding, rounding twice. On arm64 the two-lane operation uses
// a fused NEON instruction, so split lanes 0,1 and 2,3 and rejoin them.
// Older x86 CPUs without hardware FMA retain their two-rounding path.
// scalar: for (j = 0; j < 4; ++j) out[j] = a[j]*b[j] + c[j];
static inline v4d cosmo_fmadd4(
    v4d a, // first factor, four doubles
    v4d b, // second factor
    v4d c  // addend
  )
{
#ifdef SIMDE_X86_FMA_NATIVE
  // Add c to the product for all four values.
  return simde_mm256_fmadd_pd(a, b, c);
#else
  // Take lanes 0 and 1 of a.
  const v2d a_lo = simde_mm256_castpd256_pd128(a);
  // Take lanes 0 and 1 of b.
  const v2d b_lo = simde_mm256_castpd256_pd128(b);
  // Take lanes 0 and 1 of c.
  const v2d c_lo = simde_mm256_castpd256_pd128(c);
  // Add c to the product in lanes 0 and 1.
  const v2d lo = simde_mm_fmadd_pd(a_lo, b_lo, c_lo);
  // Take lanes 2 and 3 of a.
  const v2d a_hi = simde_mm256_extractf128_pd(a, 1);
  // Take lanes 2 and 3 of b.
  const v2d b_hi = simde_mm256_extractf128_pd(b, 1);
  // Take lanes 2 and 3 of c.
  const v2d c_hi = simde_mm256_extractf128_pd(c, 1);
  // Add c to the product in lanes 2 and 3.
  const v2d hi = simde_mm_fmadd_pd(a_hi, b_hi, c_hi);
  // Restore lane order. The high half is the first argument.
  return simde_mm256_set_m128d(hi, lo);
#endif
}

// Subtract the product from c in each lane, using the same widths.
// scalar: for (j = 0; j < 4; ++j) out[j] = c[j] - a[j]*b[j];
static inline v4d cosmo_fnmadd4(
    v4d a, // first factor
    v4d b, // second factor
    v4d c  // value from which to subtract a*b
  )
{
#ifdef SIMDE_X86_FMA_NATIVE
  // Subtract the product from c for all four values.
  return simde_mm256_fnmadd_pd(a, b, c);
#else
  // Take lanes 0 and 1 of a.
  const v2d a_lo = simde_mm256_castpd256_pd128(a);
  // Take lanes 0 and 1 of b.
  const v2d b_lo = simde_mm256_castpd256_pd128(b);
  // Take lanes 0 and 1 of c.
  const v2d c_lo = simde_mm256_castpd256_pd128(c);
  // Subtract the product from c in lanes 0 and 1.
  const v2d lo = simde_mm_fnmadd_pd(a_lo, b_lo, c_lo);
  // Take lanes 2 and 3 of a.
  const v2d a_hi = simde_mm256_extractf128_pd(a, 1);
  // Take lanes 2 and 3 of b.
  const v2d b_hi = simde_mm256_extractf128_pd(b, 1);
  // Take lanes 2 and 3 of c.
  const v2d c_hi = simde_mm256_extractf128_pd(c, 1);
  // Subtract the product from c in lanes 2 and 3.
  const v2d hi = simde_mm_fnmadd_pd(a_hi, b_hi, c_hi);
  // Restore lane order. The high half is the first argument.
  return simde_mm256_set_m128d(hi, lo);
#endif
}

// a*b - c = a*b + (-c). XOR with negative zero flips only the sign bit.
// scalar: for (j = 0; j < 4; ++j) out[j] = a[j]*b[j] - c[j];
static inline v4d cosmo_fmsub4(
    v4d a, // first factor
    v4d b, // second factor
    v4d c  // value to subtract from a*b
  )
{
#ifdef SIMDE_X86_FMA_NATIVE
  // Subtract c from the product in all four lanes.
  return simde_mm256_fmsub_pd(a, b, c);
#else
  // Negative zero has just the sign bit set in each lane.
  const v4d sign = simde_mm256_set1_pd(-0.0);
  // Invert the sign of each c without a floating-point operation.
  const v4d negative_c = simde_mm256_xor_pd(c, sign);
  // Use the same fused operation as for the sum above.
  return cosmo_fmadd4(a, b, negative_c);
#endif
}

// Add neighboring lanes first. Changing to the left-to-right order of
// simd_horizontal_sum can change the low bits of a multipole sum.
// scalar: sum = (x[0]+x[1]) + (x[2]+x[3]);
static inline double cosmo_hsum4(
    v4d values // four partial sums of the same observable
  )
{
  double x[4];
  // Write the four partial sums in their original order.
  simde_mm256_storeu_pd(x, values);
  return (x[0]+x[1]) + (x[2]+x[3]);
}
#endif
