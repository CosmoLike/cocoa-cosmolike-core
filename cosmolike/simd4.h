#ifndef COSMOLIKE_SIMD4_H
#define COSMOLIKE_SIMD4_H

#include <simde/x86/avx2.h>
#include <simde/x86/fma.h>

typedef simde__m128d v2d;
typedef simde__m256d v4d;

// Each lane computes one independent a*b + c. A fused operation rounds
// only the final sum. At four lanes SIMDe can fall back to multiplying
// and then adding, rounding twice. On arm64 the two-lane operation uses
// a fused NEON instruction, so split lanes 0,1 and 2,3 and rejoin them.
// Older x86 CPUs without hardware FMA retain their two-rounding path.
static inline v4d cosmo_fmadd4(
    v4d a, // first factor, four doubles
    v4d b, // second factor
    v4d c  // addend
  )
{
#ifdef SIMDE_X86_FMA_NATIVE
  return simde_mm256_fmadd_pd(a, b, c);
#else
  const v2d low = simde_mm_fmadd_pd(simde_mm256_castpd256_pd128(a),
      simde_mm256_castpd256_pd128(b), simde_mm256_castpd256_pd128(c));
  const v2d high = simde_mm_fmadd_pd(simde_mm256_extractf128_pd(a, 1),
      simde_mm256_extractf128_pd(b, 1), simde_mm256_extractf128_pd(c, 1));
  return simde_mm256_set_m128d(high, low);
#endif
}

// Subtract the product from c in each lane, using the same widths.
static inline v4d cosmo_fnmadd4(
    v4d a, // first factor
    v4d b, // second factor
    v4d c  // value from which to subtract a*b
  )
{
#ifdef SIMDE_X86_FMA_NATIVE
  return simde_mm256_fnmadd_pd(a, b, c);
#else
  const v2d low = simde_mm_fnmadd_pd(simde_mm256_castpd256_pd128(a),
      simde_mm256_castpd256_pd128(b), simde_mm256_castpd256_pd128(c));
  const v2d high = simde_mm_fnmadd_pd(simde_mm256_extractf128_pd(a, 1),
      simde_mm256_extractf128_pd(b, 1), simde_mm256_extractf128_pd(c, 1));
  return simde_mm256_set_m128d(high, low);
#endif
}

// a*b - c = a*b + (-c). XOR with negative zero flips only the sign bit.
static inline v4d cosmo_fmsub4(
    v4d a, // first factor
    v4d b, // second factor
    v4d c  // value to subtract from a*b
  )
{
#ifdef SIMDE_X86_FMA_NATIVE
  return simde_mm256_fmsub_pd(a, b, c);
#else
  return cosmo_fmadd4(a, b, simde_mm256_xor_pd(c, simde_mm256_set1_pd(-0.0)));
#endif
}

// Add neighboring lanes first. Changing to the left-to-right order of
// simd_horizontal_sum can change the low bits of a multipole sum.
static inline double cosmo_hsum4(
    v4d values // four partial sums of the same observable
  )
{
  double x[4];
  simde_mm256_storeu_pd(x, values);
  return (x[0]+x[1]) + (x[2]+x[3]);
}
#endif
