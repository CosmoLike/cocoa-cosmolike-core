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

// Effective power P_eff(q,z) of Takahashi et al. (2019), Eq. B6.
// Multiply the evolved linear spectrum by a scale-dependent rational
// factor and add a nonlinear correction suppressed at small q.
static inline double effective(
    double q,       // dimensionless k R_nl
    double power,   // P_lin(k,0) in (Mpc/h)^3
    const double* c // fit coefficients at z
  )
{
  // Preserve the same pow calls on both long legs in squeezed triangles.
  const double tilt = c[BH_M]*pow(q,c[BH_MU])+c[BH_N]*pow(q,c[BH_NU]);
  return (1.0+c[BH_F]*q*q)/(1.0+c[BH_G]*q+c[BH_H]*q*q)
      * (power*c[BH_GROWTH2]) + 1.0/(tilt*(1.0+pow(c[BH_P]*q,-3.0)));
}

// scalar: for (int j=0; j<4; j++) p2[j] = effective(q[j], power[j], c);
// Each lane holds the long side of one triangle. The caller takes care
// of any final group smaller than four and the special isosceles point.
static inline v4d long_power4(
    v4d q,              // four long sides times R_nl
    const double* power, // P_lin(l,0) for four consecutive v nodes
    const double* c,    // fit coefficients at z
    int squeezed        // k/s > 100 amplifies errors in P(k)-P(l)
  )
{
  double q_lane[4];
  // Keep the rounded arguments for the platform power and log calls.
  simde_mm256_storeu_pd(q_lane,q);
  // Unit numerator for the reciprocal factors.
  const v4d unit = simde_mm256_set1_pd(1.0);
  v4d qmu, qnu, inverse;
  if (squeezed) {
    double mu_lane[4], nu_lane[4], inverse_lane[4];
    // Match all three scalar pow calls on the middle leg: even a small
    // rounding shift in the powers is amplified in P(k)-P(l).
    for (int i=0; i<4; i++) {
      mu_lane[i] = pow(q_lane[i],c[BH_MU]);
      nu_lane[i] = pow(q_lane[i],c[BH_NU]);
      inverse_lane[i] = pow(c[BH_P]*q_lane[i],-3.0);
    }
    // The four scalar powers q^mu.
    qmu = simde_mm256_loadu_pd(mu_lane);
    // The four scalar powers q^nu.
    qnu = simde_mm256_loadu_pd(nu_lane);
    // The four scalar powers (p*q)^(-3).
    inverse = simde_mm256_loadu_pd(inverse_lane);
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
    // Low-q suppression scale for this redshift.
    const v4d p = simde_mm256_set1_pd(c[BH_P]);
    // Scale each long side by p.
    const v4d pq = simde_mm256_mul_pd(p, q);
    // Square p*q before forming its cube.
    const v4d square = simde_mm256_mul_pd(pq, pq);
    // Cubic factor (p*q)^3.
    const v4d cube = simde_mm256_mul_pd(square, pq);
    // Only the well-separated triangles use this reciprocal.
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
  const v4d f = simde_mm256_set1_pd(c[BH_F]);
  // Linear coefficient in the denominator.
  const v4d g = simde_mm256_set1_pd(c[BH_G]);
  // Quadratic coefficient in the denominator.
  const v4d h = simde_mm256_set1_pd(c[BH_H]);
  // First product f*q in the numerator.
  const v4d fq = simde_mm256_mul_pd(f, q);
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
  // The two parts give the fitted effective long-side power.
  return simde_mm256_add_pd(scaled, additive);
}

// Shared by every v in one (z,k,u) row. q0 and q1 are the scaled short
// and middle sides. p0 and p1 are their effective powers at z.
typedef struct {
  double q0, q1, logq1, p0, p1, inv01, damping;
} fixed_legs;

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
//   delta = gap[j]*sum[j]*(p1-p2[j])/4;
//   B = 2*(p0*(r1[j]*p1 + r2[j]*p2[j] + delta) + F2[j]*p1*p2[j]);
//   B += 2*d*(q2[j]*p0*p1 + q0*p1*p2[j] + q1*p2[j]*p0);
//   three[j] = B*damping / (1+e*q2[j]);
// }
// r1, r2 are the regular weights. Each lane keeps its own v and F2.
static inline v4d three_halo4(
    const fixed_legs* f, // scaled short and middle sides and their powers
    v4d q2,              // scaled long sides
    v4d p2,              // effective long-side powers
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
  // Cancel equal powers before multiplying by that ratio.
  const v4d diff = simde_mm256_sub_pd(p1, p2);
  // Weight the small difference once.
  const v4d weighted = simde_mm256_mul_pd(sum, diff);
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
  const double delta = 0.25*w[GAP*shapes]*(w[SUM*shapes]*(f->p1-p2));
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
        f.p1 = effective(f.q1,middle[(size_t)nk+ik],c);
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
                // Use matching scalar powers when k and l nearly coincide.
                const v4d p2 = long_power4(q2,power,c,squeezed);
                // Combine the three F2 kernels and the damped corrections.
                const v4d three = three_halo4(&f,q2,p2,c,w,shapes);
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
            const double total = scalar_total(&f,q2,p2,c,a,stride,w,shapes);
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
  return invalid;
}
