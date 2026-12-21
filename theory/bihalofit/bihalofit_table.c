// Takahashi et al. (2019), Appendix B; numerical conventions in model.py.
// The matter bispectrum B = B_1h + B_3h combines a small-scale one-halo
// fit with a three-halo term based on the large-scale tree-level F2 kernel,
// fitted effective powers P_eff, damping and cyclic d*q corrections.
// For sides s <= k <= l we tabulate ln B on (z, ln k, ln u, v), where
// u = s/k and v = (l-k)/s. A SIMDe v4d packs four 64-bit doubles in one
// AVX2 register (x86-64) or two NEON registers (arm64). Each lane evaluates
// a triangle at a different v and the same z, k, u.
#include <float.h>
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdlib.h>
#include "bihalofit_table.h"
#include "cosmolike/simd4.h"
#include "cosmolike/exp4.h"

// Five contiguous rows allow a single load per weight for four neighboring
// triangles. Reuse the same weights at every redshift of one middle side.
enum {
  REGULAR1, // regular part of F2(s,k)
  REGULAR2, // regular part of F2(s,l)
  GRAVITY,  // F2(k,l)
  GAP,      // (l-k)/s
  SUM,      // (l+k)/s
  NWEIGHT   // number of stored rows
};

static inline void triangle_weights(
    double s,        // short side, h/Mpc
    double k,        // middle side, h/Mpc
    double l,        // long side, h/Mpc
    size_t stride,   // nu*nv entries between rows
    double* w        // first weight of this triangle
  )
{
  // Factor differences of squares in the cosine rule. Use the gap of
  // the actual rounded sides. Replacing l-k by v*s magnifies roundoff
  // when the two large modes almost cancel (a squeezed triangle).
  const double gap = l-k;
  const double sum = l+k;
  const double c1 = (gap*sum/s-s)/(2.0*k);
  const double c2 = (-gap*sum/s-s)/(2.0*l);
  const double c3 = ((s-l)*(s+l)/k-k)/(2.0*l);

  // The large pair can be almost antiparallel. Evaluate 1+cos(theta)
  // as (s^2-gap^2)/(2kl) to retain its small positive value.
  const double one_plus = 0.5*((s-gap)/k)*((s+gap)/l);
  w[GRAVITY*stride] = c3 < -0.5
      ? one_plus*(3.0+2.0*one_plus)/7.0 + 0.5*c3*(gap/k)*(gap/l)
      : 5.0/7.0 + 0.5*(c3*(k/l)+(c3/k)*l) + 2.0*c3*c3/7.0;

  // The tree-level kernel is
  // F2(a,b) = 5/7 + 0.5*mu*(a/b + b/a) + (2/7)*mu^2.
  // Here 0.5*c1*(k/s) = -1/4 + (l-k)*(l+k)/(4*s^2), and
  // 0.5*c2*(l/s) = -1/4 - (l-k)*(l+k)/(4*s^2).
  // The constant becomes 5/7 - 1/4 = 13/28. Combining the two
  // opposite terms gives GAP*SUM*(p1-p2)/4 before multiplying by p0.
  w[REGULAR1*stride] = 13.0/28.0 + 2.0*c1*c1/7.0 + 0.5*c1*(s/k);
  w[REGULAR2*stride] = 13.0/28.0 + 2.0*c2*c2/7.0 + 0.5*c2*(s/l);
  w[GAP*stride] = gap/s;
  w[SUM*stride] = sum/s;
}

// Form (p*q)^(-3) as a reciprocal cube. Keep pow at the extreme
// binary64 limits, where a rounded intermediate cube would otherwise
// overflow or underflow before its reciprocal was taken.
static inline double inverse_cube(double pq)
{
  const double magnitude = fabs(pq);
  if (!(magnitude >= 0x1p-340 && magnitude <= 0x1p340)) {
    return pow(pq, -3.0);
  }
  return 1.0/((pq*pq)*pq);
}

// Effective power P_eff(q,z) of Takahashi et al. (2019), Eq. B6.
// Multiply the evolved linear spectrum by a scale-dependent rational
// factor and add a nonlinear correction suppressed at small q.
static inline double effective_with_powers(
    double q,       // dimensionless k R_nl
    double power,   // P_lin(k,0) in (Mpc/h)^3
    const double* c,  // fit coefficients at z
    double qmu,  // q^mu
    double qnu  // q^nu
  )
{
  const double tilt = c[BH_M]*qmu+c[BH_N]*qnu;
  return (1.0+c[BH_F]*q*q)/(1.0+c[BH_G]*q+c[BH_H]*q*q)
      * (power*c[BH_GROWTH2]) + 1.0/(tilt*(1.0+inverse_cube(c[BH_P]*q)));
}

static inline double effective(double q, double power, const double* c)
{
  return effective_with_powers(q, power, c, pow(q, c[BH_MU]), pow(q, c[BH_NU]));
}

// One binomial expansion for each fitted exponent and redshift.
// The coefficient of x^10 bounds the omitted terms together with the
// ratio of consecutive tail terms. Do not assume the fitted exponents
// are below five; they can be considerably larger for steep spectra.
typedef struct {
  double coeff[9];  // coefficients of x through x^9
  double limit;  // maximum increment for the degree-nine expansion
} binomial_power;

typedef struct {
  binomial_power mu, nu;
} binomial_row;

static binomial_power prepare_binomial(double exponent)
{
  binomial_power result = {{0.0}, 0.0};
  if (!(exponent >= 0.0 && exponent <= 128.0)) return result;
  double coefficient = 1.0;
  for (int n = 1; n <= 9; n++) {
    coefficient *= (exponent-(n-1))/n;
    if (!isfinite(coefficient)) return result;
    result.coeff[n-1] = coefficient;
  }
  const double tenth = fabs(coefficient*((exponent-9.0)/10.0));
  if (!isfinite(tenth)) return result;
  // At x <= limit, each omitted term after x^10 is at most one
  // quarter of its predecessor. The first omitted term is bounded
  // by 2^-60, so the whole tail is below 2^-59 in absolute value.
  double limit = fmin(0.01, 2.75/(exponent+10.0));
  if (exponent > 0.0) limit = fmin(limit, 0.5/exponent);
  if (tenth > 0.0) limit = fmin(limit, pow(0x1p-60/tenth, 0.1));
  result.limit = limit;
  return result;
}

// Keep the small relative power increment itself, rather than rounding
// 1+increment first. For arguments outside the polynomial's proven
// interval, expm1(alpha*log1p(x)) preserves the small difference.
static inline double power_increment(double x, double exponent,
    const binomial_power* polynomial)
{
  if (polynomial->limit > 0.0 && x >= 0.0 && x <= polynomial->limit) {
    double value = polynomial->coeff[8];
    for (int i = 7; i >= 0; i--) value = value*x+polynomial->coeff[i];
    return x*value;
  }
  return expm1(exponent*log1p(x));
}

// scalar: increment[j] = (1+x[j])^alpha - 1.
// The degree-nine binomial polynomial returns its small increment
// directly; scalar expm1/log1p cover the remaining lanes.
static inline v4d power_increment4(v4d x, double exponent,
    const binomial_power* polynomial)
{
  // Check that each lane is within the prepared polynomial's domain.
  const v4d above = simde_mm256_cmp_pd(x, simde_mm256_setzero_pd(), SIMDE_CMP_GE_OQ);
  const v4d below = simde_mm256_cmp_pd(x, simde_mm256_set1_pd(polynomial->limit),
      SIMDE_CMP_LE_OQ);
  if (polynomial->limit > 0.0 &&
      simde_mm256_movemask_pd(simde_mm256_and_pd(above, below))==15) {
    // Begin with the highest coefficient of the binomial Horner sum.
    v4d value = simde_mm256_set1_pd(polynomial->coeff[8]);
    for (int i = 7; i >= 0; i--) {
      // Advance the independent powers with separate rounding.
      const v4d product = simde_mm256_mul_pd(value, x);
      const v4d coefficient = simde_mm256_set1_pd(polynomial->coeff[i]);
      // Add the next coefficient.
      value = simde_mm256_add_pd(product, coefficient);
    }
    // Form the departure from unity without rounding 1+x*P.
    return simde_mm256_mul_pd(x, value);
  }

  double values[4];
  // Read the actual relative gaps for scalar continuation.
  simde_mm256_storeu_pd(values, x);
  for (int i = 0; i < 4; i++) values[i] = power_increment(values[i], exponent, polynomial);
  // Return the four independent small increments.
  return simde_mm256_loadu_pd(values);
}

// scalar: q2^alpha = q1^alpha + q1^alpha * increment.
// On exceptional arguments keep the original scalar pow for the
// unamplified power itself.
static inline v4d power_from_increment4(v4d increment, double base,
    double exponent, const double* q_lane)
{
  if (base >= DBL_MIN && base <= DBL_MAX/2.0) {
    // Broadcast the common middle-side power.
    const v4d common = simde_mm256_set1_pd(base);
    // Scale the small relative increments by that power.
    const v4d correction = simde_mm256_mul_pd(common, increment);
    // Add each increment to the common power.
    const v4d values = simde_mm256_add_pd(common, correction);
    // An exceptional power uses the original per-lane pow.
    const v4d above = simde_mm256_cmp_pd(values, simde_mm256_set1_pd(DBL_MIN),
        SIMDE_CMP_GE_OQ);
    const v4d below = simde_mm256_cmp_pd(values, simde_mm256_set1_pd(DBL_MAX),
        SIMDE_CMP_LE_OQ);
    if (simde_mm256_movemask_pd(simde_mm256_and_pd(above, below))==15) {
      return values;
    }
  }
  double powers[4];
  for (int i = 0; i < 4; i++) powers[i] = pow(q_lane[i], exponent);
  // Restore the scalar powers in their original lane order.
  return simde_mm256_loadu_pd(powers);
}

// Fixed quantities shared by a z,k,u row. The raw k and P_lin(k,0)
// are retained so the amplified subtraction need not subtract two
// already rounded, evolved effective powers.
typedef struct {
  double q0, q1, logq1;  // short and middle legs in units of 1/R_nl
  double q1_mu, q1_nu;  // powers shared by all long legs at this k
  double p0, p1;  // effective powers of short and middle legs
  double inv01, damping;  // common one- and three-halo factors

  // Factors for the long-leg difference in the paired F2 term.
  double wave1, linear1;  // supplied k and P_lin(k,0)
  double den1, ratio1;  // denominator and value of A(q1)
  double additive1;  // C(q1) = S(q1)/T(q1)
  double mu_weight, nu_weight;  // fractional contributions to T(q1)
  int stable;  // the factored denominators are usable
} fixed_legs;

// Difference P_eff(k)-P_eff(l), evaluated without subtracting large
// effective powers. This expression is used only in the singular
// paired F2 term. Let q1=kR, q2=lR, x=(l-k)/k and D=1+gq+hq^2.
//
// A(q)=(1+f q^2)/D has
// (A1-A2)=(q1-q2)*[(f-h)(q1+q2)-g+fg q1 q2]/(D1 D2).
// A1 P1 - A2 P2 = A1*(P1-P2) + (A1-A2)*P2; P1,P2 are
// the exact supplied present-day powers. Apply the growth only after
// this small difference has been formed.
//
// The additive correction C=S/T has S=(p q)^3/(1+(p q)^3)
// and T=m q^mu+n q^nu. Its relative increments are
// dT=(m q1^mu/T1)*inc_mu+(n q1^nu/T1)*inc_nu and
// dS=(3x+3x^2+x^3)/(1+(p q2)^3).
// Therefore C1-C2 = C1*(dT-dS)/(1+dT).
//
// Both increments use the actual physical side gap, not the difference
// of two separately rounded scaled sides.
static inline double stable_difference(
    const fixed_legs* f, double q2, double wave, double power, double p2,
    const double* c, const binomial_row* binomial
  )
{
  if (!f->stable) return f->p1-p2;
  const double gap = wave-f->wave1;
  const double x = gap/f->wave1;
  if (!(x >= 0.0 && isfinite(x))) return f->p1-p2;
  const double den2 = 1.0+c[BH_G]*q2+c[BH_H]*q2*q2;
  const double denominators = f->den1*den2;
  const double poly = (c[BH_F]-c[BH_H])*(f->q1+q2)-c[BH_G]
      +c[BH_F]*c[BH_G]*f->q1*q2;
  const double dq = -gap*c[BH_RADIUS];
  const double linear = (f->ratio1*(f->linear1-power)
      +(dq*poly/denominators)*power)*c[BH_GROWTH2];
  const double imu = power_increment(x, c[BH_MU], &binomial->mu);
  const double inu = power_increment(x, c[BH_NU], &binomial->nu);
  const double dT = f->mu_weight*imu+f->nu_weight*inu;
  const double pq = c[BH_P]*q2;
  const double cube = (pq*pq)*pq;
  const double dS = (x*(3.0+x*(3.0+x)))/(1.0+cube);
  const double additive = f->additive1*(dT-dS)/(1.0+dT);
  const double difference = linear+additive;
  if (!(denominators >= DBL_MIN && isfinite(denominators)
        && q2 > 0.0 && isfinite(q2)
        && 1.0+dT > 0.0 && isfinite(difference))) return f->p1-p2;
  return difference;
}

// scalar: difference[j] = stable_difference(f,q2[j],wave[j],power[j],p2[j],c).
// Four long sides use separate physical gaps and binomial increments.
static inline v4d stable_difference4(
    const fixed_legs* f, v4d q2, v4d gap, v4d x,
    v4d imu, v4d inu, v4d today, v4d den2,
    v4d cube, v4d p2, const double* c, const binomial_row* binomial,
    const double* wave, const double* power
  )
{
  // Normally the supplied fit coefficients and all scaled sides
  // are finite and positive. Otherwise retain the original subtraction.
  if (!f->stable) {
    return simde_mm256_sub_pd(simde_mm256_set1_pd(f->p1), p2);
  }
  // Subtract the original unevolved powers in each lane.
  const v4d dp = simde_mm256_sub_pd(simde_mm256_set1_pd(f->linear1), today);
  // Apply the common middle-leg rational multiplier.
  const v4d first = simde_mm256_mul_pd(simde_mm256_set1_pd(f->ratio1), dp);
  // Sum the two scaled sides.
  const v4d sumq = simde_mm256_add_pd(simde_mm256_set1_pd(f->q1), q2);
  // Begin the factored numerator of the rational multiplier difference.
  const v4d term = simde_mm256_mul_pd(simde_mm256_set1_pd(c[BH_F]-c[BH_H]), sumq);
  // Subtract the linear denominator coefficient.
  const v4d reduced = simde_mm256_sub_pd(term, simde_mm256_set1_pd(c[BH_G]));
  // Complete f*g*q1*q2 for each long side.
  const v4d quadratic = simde_mm256_mul_pd(
      simde_mm256_set1_pd(c[BH_F]*c[BH_G]*f->q1), q2);
  // Form the remaining polynomial of the two scaled sides.
  const v4d poly = simde_mm256_add_pd(reduced, quadratic);
  // q1-q2 = -(l-k)*R, from the physical gap.
  const v4d dq = simde_mm256_mul_pd(gap, simde_mm256_set1_pd(-c[BH_RADIUS]));
  // Multiply both factors of the numerator.
  const v4d numerator = simde_mm256_mul_pd(dq, poly);
  // Multiply the two rational denominators.
  const v4d denominators = simde_mm256_mul_pd(simde_mm256_set1_pd(f->den1), den2);
  // Their ratio gives A1-A2 without subtracting A1 and A2.
  const v4d ratio_difference = simde_mm256_div_pd(numerator, denominators);
  // Multiply by the original long-side power.
  const v4d second = simde_mm256_mul_pd(ratio_difference, today);
  // Combine the two small pieces before applying the common growth.
  const v4d unevolved = simde_mm256_add_pd(first, second);
  const v4d linear = simde_mm256_mul_pd(unevolved, simde_mm256_set1_pd(c[BH_GROWTH2]));

  // Weighted relative increments of the two powers in T.
  const v4d mu_part = simde_mm256_mul_pd(simde_mm256_set1_pd(f->mu_weight), imu);
  const v4d nu_part = simde_mm256_mul_pd(simde_mm256_set1_pd(f->nu_weight), inu);
  // dT=(T2-T1)/T1 without subtracting T1 from T2.
  const v4d dT = simde_mm256_add_pd(mu_part, nu_part);
  // Build (1+x)^3-1 = x*(3+x*(3+x)) directly.
  const v4d three = simde_mm256_set1_pd(3.0);
  const v4d stage1 = simde_mm256_add_pd(three, x);
  const v4d stage2 = simde_mm256_mul_pd(x, stage1);
  const v4d stage3 = simde_mm256_add_pd(three, stage2);
  const v4d cubic = simde_mm256_mul_pd(x, stage3);
  // Divide by 1+(p*q2)^3 for the relative increment dS.
  const v4d one = simde_mm256_set1_pd(1.0);
  const v4d dS = simde_mm256_div_pd(cubic, simde_mm256_add_pd(one, cube));
  // The difference of the two small relative increments.
  const v4d delta = simde_mm256_sub_pd(dT, dS);
  // Multiply by the common additive correction C1.
  const v4d correction = simde_mm256_mul_pd(simde_mm256_set1_pd(f->additive1), delta);
  // Complete C1-C2=C1*(dT-dS)/(1+dT).
  const v4d relative_t = simde_mm256_add_pd(one, dT);
  const v4d additive = simde_mm256_div_pd(correction, relative_t);
  // The final small effective-power difference.
  const v4d difference = simde_mm256_add_pd(linear, additive);

  // Validate the factored denominators and the finite returned difference.
  // Rare exceptional direct inputs retain the scalar guarded path.
  const v4d positive = simde_mm256_cmp_pd(denominators, simde_mm256_set1_pd(DBL_MIN),
      SIMDE_CMP_GE_OQ);
  const v4d finite_den = simde_mm256_cmp_pd(denominators, simde_mm256_set1_pd(DBL_MAX),
      SIMDE_CMP_LE_OQ);
  const v4d finite_diff = simde_mm256_cmp_pd(
      simde_mm256_andnot_pd(simde_mm256_set1_pd(-0.0), difference),
      simde_mm256_set1_pd(DBL_MAX), SIMDE_CMP_LE_OQ);
  const v4d positive_t = simde_mm256_cmp_pd(relative_t, simde_mm256_setzero_pd(),
      SIMDE_CMP_GT_OQ);
  const v4d valid = simde_mm256_and_pd(simde_mm256_and_pd(positive, finite_den),
      simde_mm256_and_pd(finite_diff, positive_t));
  if (simde_mm256_movemask_pd(valid)==15) return difference;

  double values[4], q[4], powers[4];
  // Restore scalar side and power inputs for exceptional groups.
  simde_mm256_storeu_pd(q, q2);
  simde_mm256_storeu_pd(powers, p2);
  for (int i = 0; i < 4; i++) {
    values[i] = stable_difference(f, q[i], wave[i], power[i], powers[i], c, binomial);
  }
  return simde_mm256_loadu_pd(values);
}

// scalar: for (int j=0; j<4; j++) p2[j] = effective(q[j], power[j], c);
// Each lane holds the long side of one triangle. The caller takes care
// of any final group smaller than four and the special isosceles point.
static inline v4d long_power4(
    v4d q,              // four long sides times R_nl
    v4d length,  // corresponding physical long sides
    const double* wave,  // same physical long sides, scalar fallback
    const double* power, // P_lin(l,0) for four consecutive v nodes
    const double* c,    // fit coefficients at z
    int squeezed,  // k/s > 100 amplifies errors in P(k)-P(l)
    const fixed_legs* f,  // common middle leg and cached powers
    const binomial_row* binomial,
    v4d* difference  // effective-power difference for the paired F2 term
  )
{
  double q_lane[4];
  // Keep the rounded arguments for the platform power and log calls.
  simde_mm256_storeu_pd(q_lane,q);
  // Unit numerator for the reciprocal factors.
  const v4d unit = simde_mm256_set1_pd(1.0);
  v4d qmu, qnu;
  v4d x = simde_mm256_setzero_pd();
  v4d gap = simde_mm256_setzero_pd();
  v4d imu = simde_mm256_setzero_pd(), inu = simde_mm256_setzero_pd();
  if (squeezed) {
    // Retain the physical side gap before multiplying by R_nl.
    gap = simde_mm256_sub_pd(length, simde_mm256_set1_pd(f->wave1));
    // The relative increment x=(l-k)/k uses the actual rounded sides.
    x = simde_mm256_div_pd(gap, simde_mm256_set1_pd(f->wave1));
    // Read the two small power increments directly.
    imu = power_increment4(x, c[BH_MU], &binomial->mu);
    inu = power_increment4(x, c[BH_NU], &binomial->nu);
    // Reuse those increments for the ordinary powers and the
    // analytically factored difference needed by the singular term.
    qmu = power_from_increment4(imu, f->q1_mu, c[BH_MU], q_lane);
    qnu = power_from_increment4(inu, f->q1_nu, c[BH_NU], q_lane);
  } else {
    // Form log(l R_nl) after the product. Adding two separately rounded
    // logarithms can move the fitted powers at high wavenumber.
    double values[4];
    for (int i=0; i<4; i++) values[i] = log(q_lane[i]);
    // Natural logs of the four scaled long sides.
    const v4d logq = simde_mm256_loadu_pd(values);
    // First exponent of the additive power.
    const v4d mu = simde_mm256_set1_pd(c[BH_MU]);
    // Second exponent of the additive power.
    const v4d nu = simde_mm256_set1_pd(c[BH_NU]);
    // Turn the first power into an exponential argument.
    const v4d mu_log = simde_mm256_mul_pd(logq, mu);
    // Use the same four logarithms for the second power.
    const v4d nu_log = simde_mm256_mul_pd(logq, nu);
    // q^mu in each triangle.
    qmu = cosmolike_exp4(mu_log);
    // q^nu in each triangle.
    qnu = cosmolike_exp4(nu_log);
  }

  // scalar: inverse[j] = 1.0/((p*q[j])*(p*q[j])*(p*q[j])).
  // Both middle and long legs now use the same sequential cube on the
  // normal range. The guarded squeezed fallback also matches the scalar
  // middle leg for extreme inputs.
  // Broadcast the low-q suppression scale.
  const v4d p = simde_mm256_set1_pd(c[BH_P]);
  // Scale all four long sides.
  const v4d pq = simde_mm256_mul_pd(p, q);
  v4d inverse;
  v4d cube = simde_mm256_set1_pd(NAN);
  // Clear sign bits to test the cube's representable input range.
  const v4d magnitude = simde_mm256_andnot_pd(simde_mm256_set1_pd(-0.0), pq);
  // Check the lower and upper bounds of the safe scalar interval.
  const v4d enough = simde_mm256_cmp_pd(magnitude, simde_mm256_set1_pd(0x1p-340),
      SIMDE_CMP_GE_OQ);
  const v4d small_enough = simde_mm256_cmp_pd(magnitude, simde_mm256_set1_pd(0x1p340),
      SIMDE_CMP_LE_OQ);
  // Fall back only for squeezed groups containing exceptional entries.
  // Well-separated rows retain their existing reciprocal-cube behavior.
  if (squeezed && 15 != simde_mm256_movemask_pd(
      simde_mm256_and_pd(enough, small_enough))) {
    double values[4];
    for (int i = 0; i < 4; i++) values[i] = inverse_cube(c[BH_P]*q_lane[i]);
    // Restore the four scalar reciprocal results.
    inverse = simde_mm256_loadu_pd(values);
  } else {
    // Square and cube the scaled long side, rounding each product.
    const v4d square = simde_mm256_mul_pd(pq, pq);
    cube = simde_mm256_mul_pd(square, pq);
    // Form the reciprocal of each cube.
    inverse = simde_mm256_div_pd(unit, cube);
  }
  // Add one for the small-q denominator.
  const v4d suppression = simde_mm256_add_pd(unit, inverse);
  // Weight of q^mu.
  const v4d m = simde_mm256_set1_pd(c[BH_M]);
  // Weight of q^nu.
  const v4d n = simde_mm256_set1_pd(c[BH_N]);
  // First power law in the denominator.
  const v4d first = simde_mm256_mul_pd(m, qmu);
  // Second power law in the denominator.
  const v4d second = simde_mm256_mul_pd(n, qnu);
  // Sum the two power laws for each long side.
  const v4d tilt = simde_mm256_add_pd(first, second);
  // Apply the low-q suppression.
  const v4d denominator = simde_mm256_mul_pd(tilt, suppression);
  // Additive correction to the linear power.
  const v4d additive = simde_mm256_div_pd(unit, denominator);

  // Coefficient of the numerator's quadratic term.
  const v4d fcoef = simde_mm256_set1_pd(c[BH_F]);
  // Linear coefficient in the denominator.
  const v4d g = simde_mm256_set1_pd(c[BH_G]);
  // Quadratic coefficient in the denominator.
  const v4d h = simde_mm256_set1_pd(c[BH_H]);
  // First product f*q in the numerator.
  const v4d fq = simde_mm256_mul_pd(fcoef, q);
  // Complete f*q^2 in scalar order.
  const v4d fq2 = simde_mm256_mul_pd(fq, q);
  // Numerator of the linear-power multiplier.
  const v4d num = simde_mm256_add_pd(unit, fq2);
  // Linear dependence on the long side.
  const v4d gq = simde_mm256_mul_pd(g, q);
  // Constant and linear terms of the denominator.
  const v4d base = simde_mm256_add_pd(unit, gq);
  // First product h*q in the quadratic term.
  const v4d hq = simde_mm256_mul_pd(h, q);
  // Complete h*q^2.
  const v4d hq2 = simde_mm256_mul_pd(hq, q);
  // Full denominator, 1 + g*q + h*q^2.
  const v4d den = simde_mm256_add_pd(base, hq2);
  // Scale-dependent multiplier of the linear power.
  const v4d ratio = simde_mm256_div_pd(num, den);
  // D(z)^2 for the common redshift.
  const v4d growth = simde_mm256_set1_pd(c[BH_GROWTH2]);
  // The four present-day linear powers P(l,0).
  const v4d today = simde_mm256_loadu_pd(power);
  // Evolve them to the requested redshift.
  const v4d linear = simde_mm256_mul_pd(today, growth);
  // Apply the rational multiplier.
  const v4d scaled = simde_mm256_mul_pd(ratio, linear);
  // The two parts give the fitted effective power on the long side.
  const v4d p2 = simde_mm256_add_pd(scaled, additive);
  if (squeezed) {
    *difference = stable_difference4(f, q, gap, x, imu, inu, today, den,
        cube, p2, c, binomial, wave, power);
  } else {
    // Ordinary triangles retain the original rounded subtraction.
    *difference = simde_mm256_sub_pd(simde_mm256_set1_pd(f->p1), p2);
  }
  return p2;
}


// A = a[0], alpha = a[stride], beta = a[2*stride] for a single shape,
// b = c[BH_B], c_scale = c[BH_C].
// scalar: for (int j=0; j<4; j++) {
//   one[j] = 1;
//   for (q in {q0,q1,q2[j]})
//     one[j] /= (A[j]*q^alpha[j]+b*q^beta[j])*(1+1/(c_scale*q));
// }
// Each lane j uses the shape parameters of its own long side q2[j].
static inline v4d one_halo4(
    const fixed_legs* f, // short and middle legs
    v4d q2,              // scaled long sides
    const double* c,     // coefficients at z
    const double* a,     // shape planes at the first v
    size_t stride        // nz*nu*nv elements per plane
  )
{
  // q0 = q1*u and q2 = q1*(1+u*v), so
  // A*q0^alpha = (A*u^alpha)*q1^alpha,
  // A*q2^alpha = (A*(1+u*v)^alpha)*q1^alpha.
  // The beta powers factor the same way. Planes 3..6 contain the
  // factors involving only u,v,z; two exponentials serve all three legs.
  // Common ln(k R_nl) for the middle leg.
  const v4d logq1 = simde_mm256_set1_pd(f->logq1);
  // First fitted exponent for each shape.
  const v4d alpha = simde_mm256_loadu_pd(a+stride);
  // Second fitted exponent for each shape.
  const v4d beta = simde_mm256_loadu_pd(a+2*stride);
  // Argument for the first middle-side power.
  const v4d xa = simde_mm256_mul_pd(alpha, logq1);
  // Argument for the second middle-side power.
  const v4d xb = simde_mm256_mul_pd(beta, logq1);
  // Form q1^alpha once for all three legs.
  const v4d qa = cosmolike_exp4(xa);
  // Form q1^beta once for all three legs.
  const v4d qb = cosmolike_exp4(xb);

  // Short-side amplitudes A*u^alpha.
  const v4d a0 = simde_mm256_loadu_pd(a+3*stride);
  // Short-side amplitudes b*u^beta.
  const v4d b0 = simde_mm256_loadu_pd(a+4*stride);
  // Restore the short side in the beta term.
  const v4d second0 = simde_mm256_mul_pd(b0, qb);
  // Add the alpha term for the short side.
  const v4d sum0 = cosmo_fmadd4(a0, qa, second0);
  // The fitted amplitude A on the middle leg.
  const v4d a1 = simde_mm256_loadu_pd(a);
  // The beta amplitude is common to these four shapes.
  const v4d b1 = simde_mm256_set1_pd(c[BH_B]);
  // Middle-side beta term.
  const v4d second1 = simde_mm256_mul_pd(b1, qb);
  // Complete the middle-side sum.
  const v4d sum1 = cosmo_fmadd4(a1, qa, second1);
  // Long-side amplitudes A*(1+u*v)^alpha.
  const v4d a2 = simde_mm256_loadu_pd(a+5*stride);
  // Long-side amplitudes b*(1+u*v)^beta.
  const v4d b2 = simde_mm256_loadu_pd(a+6*stride);
  // Restore the long side in the beta term.
  const v4d second2 = simde_mm256_mul_pd(b2, qb);
  // Complete the long-side sum.
  const v4d sum2 = cosmo_fmadd4(a2, qa, second2);

  // Constant part of each low-q correction.
  const v4d unit = simde_mm256_set1_pd(1.0);
  // The fitted suppression coefficient c.
  const v4d scale = simde_mm256_set1_pd(c[BH_C]);
  // Scale the four long sides.
  const v4d cq = simde_mm256_mul_pd(scale, q2);
  // Low-q contribution 1/(c*q2).
  const v4d inv_cq = simde_mm256_div_pd(unit, cq);
  // Include the large-q limit of one.
  const v4d correction = simde_mm256_add_pd(unit, inv_cq);
  // Full denominator for the long side.
  const v4d h2 = simde_mm256_mul_pd(sum2, correction);
  // Inverse corrections for the two fixed sides.
  const v4d inv01 = simde_mm256_set1_pd(f->inv01);
  // Product of the short and middle power-law sums.
  const v4d fixed = simde_mm256_mul_pd(sum0, sum1);
  // Include the long leg of each triangle.
  const v4d den = simde_mm256_mul_pd(fixed, h2);
  // The inverse product gives B_1h.
  return simde_mm256_div_pd(inv01, den);
}

// scalar: for (int j=0; j<4; j++) {
//   delta = gap[j]*sum[j]*difference[j]/4;
//   B = 2*(p0*(r1[j]*p1 + r2[j]*p2[j] + delta) + F2[j]*p1*p2[j]);
//   B += 2*d*(q2[j]*p0*p1 + q0*p1*p2[j] + q1*p2[j]*p0);
//   three[j] = B*damping / (1+e*q2[j]);
// }
// r1, r2 are the regular weights. Each lane keeps its own v and F2.
static inline v4d three_halo4(
    const fixed_legs* f, // scaled short and middle sides and their powers
    v4d q2,              // scaled long sides
    v4d p2,              // effective long-side powers
    v4d difference,  // small P(k)-P(l), factored on squeezed rows
    const double* c,     // coefficients at z
    const double* w,     // angular weights at the first v
    size_t stride        // nu*nv entries per row
  )
{
  // Common effective power on the middle side.
  const v4d p1 = simde_mm256_set1_pd(f->p1);
  // Prefactor of the difference term.
  const v4d quarter = simde_mm256_set1_pd(0.25);
  // (l-k)/s from the stored triangle.
  const v4d gap = simde_mm256_loadu_pd(w+GAP*stride);
  // Keep the 1/4 factor on the smaller operand.
  const v4d small_gap = simde_mm256_mul_pd(quarter, gap);
  // (l+k)/s can be very large in squeezed triangles.
  const v4d sum = simde_mm256_loadu_pd(w+SUM*stride);
  // Weight the small difference before combining the regular terms.
  const v4d weighted = simde_mm256_mul_pd(sum, difference);
  // Combined singular part of the first two F2 kernels.
  const v4d delta = simde_mm256_mul_pd(small_gap, weighted);

  // Regular weight of P(k).
  const v4d r1 = simde_mm256_loadu_pd(w+REGULAR1*stride);
  // Regular weight of P(l).
  const v4d r2 = simde_mm256_loadu_pd(w+REGULAR2*stride);
  // Middle-leg contribution.
  const v4d term1 = simde_mm256_mul_pd(r1, p1);
  // Long-leg contribution.
  const v4d term2 = simde_mm256_mul_pd(r2, p2);
  // Sum the two regular terms.
  const v4d regular = simde_mm256_add_pd(term1, term2);
  // Third F2 kernel, including nearly opposite modes.
  const v4d kernel = simde_mm256_loadu_pd(w+GRAVITY*stride);
  // Multiply by the first member of that pair.
  const v4d middle = simde_mm256_mul_pd(kernel, p1);
  // Complete F2*P(k)*P(l).
  const v4d gravity = simde_mm256_mul_pd(middle, p2);
  // Both permutations of each pair contribute.
  const v4d two = simde_mm256_set1_pd(2.0);
  // Effective power shared by the four short legs.
  const v4d p0 = simde_mm256_set1_pd(f->p0);
  // Restore the difference term.
  const v4d paired = simde_mm256_add_pd(regular, delta);
  // Include P(s) in the first two contributions.
  const v4d short_term = simde_mm256_mul_pd(p0, paired);
  // Include the third pair.
  const v4d all_pairs = simde_mm256_add_pd(short_term, gravity);
  // Undamped gravity part of B_3h.
  v4d three = simde_mm256_mul_pd(two, all_pairs);

  // Each cyclic correction is 2*d*q_i*P_j*P_k.
  const double d = 2.0*c[BH_D];
  // Common amplitude of the cyclic corrections.
  const v4d twice_d = simde_mm256_set1_pd(d);
  // Start with the scaled long side.
  const v4d long_term = simde_mm256_mul_pd(twice_d, q2);
  // Include the short-side power.
  const v4d long_short = simde_mm256_mul_pd(long_term, p0);
  // Complete 2*d*q2*p0*p1.
  const v4d cycle2 = simde_mm256_mul_pd(long_short, p1);
  // First cyclic correction.
  three = simde_mm256_add_pd(three, cycle2);
  // All fixed factors in the short-side correction.
  const v4d short_fixed = simde_mm256_set1_pd(d*f->q0*f->p1);
  // Complete 2*d*q0*p1*p2.
  const v4d cycle0 = simde_mm256_mul_pd(short_fixed, p2);
  // Second cyclic correction.
  three = simde_mm256_add_pd(three, cycle0);
  // Start the last correction on the middle leg.
  const v4d mid_fixed = simde_mm256_set1_pd(d*f->q1);
  // Include the long-side power.
  const v4d mid_long = simde_mm256_mul_pd(mid_fixed, p2);
  // Complete 2*d*q1*p2*p0.
  const v4d cycle1 = simde_mm256_mul_pd(mid_long, p0);
  // Third cyclic correction.
  three = simde_mm256_add_pd(three, cycle1);

  // Constant term in the damping denominator.
  const v4d unit = simde_mm256_set1_pd(1.0);
  // Damping coefficient at this redshift.
  const v4d e = simde_mm256_set1_pd(c[BH_E]);
  // Long-side damping variable.
  const v4d eq2 = simde_mm256_mul_pd(e, q2);
  // Include the low-q limit of one.
  const v4d den = simde_mm256_add_pd(unit, eq2);
  // First two legs already contribute their inverse factors.
  const v4d fixed = simde_mm256_set1_pd(f->damping);
  // Complete the damping over all three legs.
  const v4d damping = simde_mm256_div_pd(fixed, den);
  // Apply it to the full three-halo contribution.
  return simde_mm256_mul_pd(three, damping);
}

// The scalar expression also covers direct callers supplying only the three
// original shape planes. Preserve sequential division near range limits.
static inline double scalar_total(
    const fixed_legs* f, // short and middle legs
    double q2,          // long side times R_nl
    double p2,          // effective long-side power
    double difference,  // small P(k)-P(l), factored on squeezed rows
    const double* c,    // coefficients at z
    const double* a,    // amplitude, alpha and beta in successive planes
    size_t stride,      // elements per fit plane
    const double* w,    // triangle weights
    size_t shapes       // elements per weight row
  )
{
  const double q[3] = {f->q0, f->q1, q2};
  double one = 1.0;
  for (int leg=0; leg<3; leg++) {
    const double logq = log(q[leg]);
    one /= (a[0]*exp(a[stride]*logq)+c[BH_B]*exp(a[2*stride]*logq))
           * (1.0+1.0/(c[BH_C]*q[leg]));
  }
  const double delta = 0.25*w[GAP*shapes]*(w[SUM*shapes]*difference);
  double three = 2.0*(f->p0*(w[REGULAR1*shapes]*f->p1
                       + w[REGULAR2*shapes]*p2 + delta)
                       + w[GRAVITY*shapes]*f->p1*p2);
  three += 2.0*c[BH_D]*q2*f->p0*f->p1;
  three += 2.0*c[BH_D]*f->q0*f->p1*p2;
  three += 2.0*c[BH_D]*f->q1*p2*f->p0;
  return one + three*(f->damping/(1.0+c[BH_E]*q2));
}

int bihalofit_fill_baseline_table(
    int nz,                     // redshift rows
    int nk,                     // middle-side samples
    int nu,                     // short/middle ratios
    int nv,                     // long-side gaps per ratio
    const double* middle,       // [2,nk], k and its linear power
    const double* small,        // [2,nk,nu], s and its linear power
    const double* large,        // [2,nk,nu,nv], l and its linear power
    const double* shape,        // [planes,nz,nu,nv], fixed across k
    int planes,                 // original 3 or factored 7
    const double* coefficients, // [nz,BH_NCOEFF]
    int nthreads,               // requested team, 0 uses the OpenMP default
    int* team_size,             // optional, actual workers in the fill region
    double* output              // [nz,nk,nu,nv], ln B
  )
{
  if (nthreads < 0 || nz < 4 || nk < 4 || nu < 4 || nv < 4 || (planes != 3 && planes != 7) ||
      !middle || !small || !large || !shape || !coefficients || !output ||
      SIZE_MAX/sizeof(double)/nz/nk/nu < (size_t)nv ||
      SIZE_MAX/sizeof(double)/nz/planes/nu < (size_t)nv) {
    return 1;
  }
  const size_t shapes = (size_t)nu*nv;
  const size_t nsmall = (size_t)nk*nu;
  const size_t nlarge = (size_t)nk*shapes;
  const size_t stride = (size_t)nz*shapes;

  // Check the fitted coefficients before evaluating products or reciprocals.
  // A negative radius and a negative wavenumber could give a positive q.
  for (int iz=0; iz<nz; iz++) {
    const double* c = coefficients+(size_t)iz*BH_NCOEFF;
    for (int i=0; i<BH_NCOEFF; i++) {
      if (!isfinite(c[i])) return 1;
    }
    if (!(c[BH_RADIUS] > 0.0 && c[BH_C] > 0.0)) return 1;
  }
  // Require finite amplitude, alpha and beta in either layout.
  for (size_t i=0; i<3*stride; i++) {
    if (!isfinite(shape[i])) return 1;
  }
  // These four planes must contain normal positive factors. The scalar
  // fallback reads only planes 0..2 and would hide malformed factored input.
  if (planes == 7) {
    for (size_t i=3*stride; i<7*stride; i++) {
      if (!(shape[i] >= DBL_MIN && isfinite(shape[i]))) return 1;
    }
  }

  // The binomial coefficients depend only on z and are read-only
  // throughout the OpenMP loop.
  binomial_row* binomial = malloc((size_t)nz*sizeof(*binomial));
  if (!binomial) return 1;
  for (int iz = 0; iz < nz; iz++) {
    const double* c = coefficients+(size_t)iz*BH_NCOEFF;
    binomial[iz].mu = prepare_binomial(c[BH_MU]);
    binomial[iz].nu = prepare_binomial(c[BH_NU]);
  }

  // One worker owns an entire k slice. Its five 97 by 33 weight rows
  // occupy about 125 KiB and serve all 49 redshifts of the default grid.
  // Slices write disjoint output cells, so worker order cannot change B.
  int invalid = 0;
  // A library loaded earlier can have set this runtime's default team
  // to one. Request workers here without changing that library's setting.
  if (nthreads == 0) nthreads = omp_get_max_threads();
  if (nthreads > nk) nthreads = nk;
  #pragma omp parallel num_threads(nthreads) if(nthreads > 1) reduction(|:invalid)
  {
    // Only the primary worker reports the team. The caller reads it
    // after the parallel region has completed.
    if (team_size && omp_get_thread_num() == 0) {
      *team_size = omp_get_num_threads();
    }
    double* weights = malloc(NWEIGHT*shapes*sizeof(double));
    if (!weights) invalid = 1;
    #pragma omp for schedule(static)
    // Loop over k first to reuse all five weight rows at every redshift.
    for (int ik=0; ik<nk; ik++) {
      if (invalid) continue;
      const double k = middle[ik];
      const size_t start = (size_t)ik*shapes;
      if (!(k > 0.0 && isfinite(k))) {
        invalid = 1;
        continue;
      }
      for (int iu=0; iu<nu; iu++) {
        const double s = small[(size_t)ik*nu+iu];
        if (!(s > 0.0 && isfinite(s))) {
          invalid = 1;
          break;
        }
        for (int iv=0; iv<nv; iv++) {
          const size_t j = (size_t)iu*nv+iv;
          const double l = large[start+j];
          if (!(l > 0.0 && isfinite(l))) {
            invalid = 1;
            break;
          }
          // Precompute the stable F2 weights for this triangle.
          triangle_weights(s,k,l,shapes,weights+j);
        }
        if (invalid) break;
      }
      if (invalid) continue;

      for (int iz=0; iz<nz; iz++) {
        const double* c = coefficients+(size_t)iz*BH_NCOEFF;
        const size_t row = (size_t)iz*nlarge+start;
        fixed_legs f;
        f.q1 = k*c[BH_RADIUS];
        f.logq1 = log(f.q1);
        // P_eff on the middle leg is shared by every u,v at this z,k.
        f.q1_mu = pow(f.q1, c[BH_MU]);
        f.q1_nu = pow(f.q1, c[BH_NU]);
        f.wave1 = k;
        f.linear1 = middle[(size_t)nk+ik];
        f.p1 = effective_with_powers(f.q1, f.linear1, c, f.q1_mu, f.q1_nu);
        f.den1 = 1.0+c[BH_G]*f.q1+c[BH_H]*f.q1*f.q1;
        f.ratio1 = (1.0+c[BH_F]*f.q1*f.q1)/f.den1;
        const double mu_term = c[BH_M]*f.q1_mu;
        const double nu_term = c[BH_N]*f.q1_nu;
        const double tilt = mu_term+nu_term;
        f.mu_weight = mu_term/tilt;
        f.nu_weight = nu_term/tilt;
        f.additive1 = 1.0/(tilt*(1.0+inverse_cube(c[BH_P]*f.q1)));
        f.stable = (f.q1 > 0.0 && isfinite(f.q1) && f.den1 > 0.0 &&
            isfinite(f.den1) && isfinite(f.ratio1) &&
            c[BH_M]>0.0 && c[BH_N]>0.0 && c[BH_P]>0.0 &&
            tilt > 0.0 && isfinite(tilt) && f.additive1 >= 0.0 &&
            isfinite(f.additive1));
        const double factor1 = 1.0+1.0/(c[BH_C]*f.q1);

        for (int iu=0; iu<nu; iu++) {
          const size_t is = (size_t)ik*nu+iu;
          f.q0 = small[is]*c[BH_RADIUS];
          // P_eff on the short leg is shared by all v in this row.
          f.p0 = effective(f.q0,small[nsmall+is],c);
          // Precompute the one-halo suppression and three-halo damping
          // of the fixed pair once, leaving only the long leg inside v.
          f.inv01 = 1.0/((1.0+1.0/(c[BH_C]*f.q0))*factor1);
          f.damping = 1.0/(1.0+c[BH_E]*f.q0)/(1.0+c[BH_E]*f.q1);
          // At k/s > 100 the difference P(k)-P(l) is cancellation-sensitive.
          const int squeezed = small[is] < 0.01*k;

          // scalar: for (iv=0; iv<nv; ++iv) out[iv] = log(B_1h + B_3h);
          // Lane writes output[iz,ik,iu,iv+lane]. Process a full group
          // only when nv-iv >= 4; finish shorter tails with the scalar fit.
          for (int iv=0; iv<nv; ) {
            const size_t j = (size_t)iu*nv+iv;
            const double* wave = large+start+j;
            const double* power = wave+nlarge;
            const double* a = shape+(size_t)iz*shapes+j;
            const double* w = weights+j;
            // At v=0 the two long sides coincide. Take that point first,
            // leaving exactly eight groups of four on the 33-point axis.
            const int same = iv == 0 && *wave == k &&
                             *power == middle[(size_t)nk+ik];
            if (planes == 7 && !same && nv-iv >= 4) {
              // Read four adjacent long sides in h/Mpc.
              const v4d length = simde_mm256_loadu_pd(wave);
              // The nonlinear radius is common to this redshift.
              const v4d radius = simde_mm256_set1_pd(c[BH_RADIUS]);
              // Convert the long sides to dimensionless q2.
              const v4d q2 = simde_mm256_mul_pd(length,radius);
              // All three legs now use the two common middle-side powers.
              const v4d one = one_halo4(&f,q2,c,a,stride);
              // At the limits of double precision, fall back to the
              // original sequence of divisions for this triangle.
              // Smallest positive normal double.
              const v4d minimum = simde_mm256_set1_pd(DBL_MIN);
              // Largest finite double.
              const v4d maximum = simde_mm256_set1_pd(DBL_MAX);
              // Exclude an underflowed one-halo contribution.
              const v4d above = simde_mm256_cmp_pd(one,minimum,SIMDE_CMP_GE_OQ);
              // Exclude overflow and nonfinite values.
              const v4d below = simde_mm256_cmp_pd(one,maximum,SIMDE_CMP_LE_OQ);
              // Both range tests must hold on each lane.
              const v4d normal = simde_mm256_and_pd(above,below);
              // mask == 15 (binary 1111) means all four lanes are
              // in [DBL_MIN, DBL_MAX].
              const int mask = simde_mm256_movemask_pd(normal);
              if (15 == mask) {
                // Evaluate the ordinary long-side power and the
                // analytically factored difference used only in the
                // amplified paired term on squeezed rows.
                v4d difference;
                const v4d p2 = long_power4(q2, length, wave, power, c, squeezed,
                    &f, binomial+iz, &difference);
                // Combine the three F2 kernels and the damped corrections.
                const v4d three = three_halo4(&f, q2, p2, difference, c, w, shapes);
                // The physical bispectrum is the sum before taking logs.
                const v4d values = simde_mm256_add_pd(one,three);
                double total[4];
                // Check each total and take the platform log in lane order.
                simde_mm256_storeu_pd(total,values);
                for (int lane=0; lane<4; lane++) {
                  if (!(total[lane] > 0.0 && isfinite(total[lane]))) {
                    invalid = 1;
                  } else {
                    output[row+j+lane] = log(total[lane]);
                  }
                }
                iv += 4;
                continue;
              }
            }
            // Three-plane inputs, the equal-leg point, shorter tails,
            // and groups with mask != 15 use the original scalar fit.
            const double q2 = *wave*c[BH_RADIUS];
            // Reuse the middle-leg P_eff when its side and power coincide.
            const double p2 = same ? f.p1 : effective(q2,*power,c);
            // Sequential divisions preserve the fit near its range limits.
            const double difference = squeezed
                ? stable_difference(&f, q2, *wave, *power, p2, c, binomial+iz)
                : f.p1-p2;
            const double total = scalar_total(&f, q2, p2, difference, c, a, stride, w, shapes);
            if (!(total > 0.0 && isfinite(total))) {
              invalid = 1;
            } else {
              output[row+j] = log(total);
            }
            iv++;
          }
        }
      }
    }
    free(weights);
  }
  free(binomial);
  return invalid;
}
