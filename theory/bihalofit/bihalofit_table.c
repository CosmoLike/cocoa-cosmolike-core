// Takahashi et al. (2019), Appendix B, with the conventions and credit
// in model.py. For short, middle and long sides s <= k <= l we tabulate
// ln(B_1h + B_3h) on (z, ln k, ln u, v), u = s/k and v = (l-k)/s.
// A SIMD instruction acts on several numbers at once. Each of our four
// lanes evaluates one triangle at a different v and the same z, k, u.
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include "bihalofit_table.h"
#include "cosmolike/simd4.h"
#include "cosmolike/exp4.h"

// Five contiguous rows allow a single load per weight for four neighboring
// triangles. Reuse the same weights at every redshift of one middle side.
enum { REGULAR1, REGULAR2, GRAVITY, GAP, SUM, NWEIGHT };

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

  // In the other two F2 kernels, the term proportional to k/s or l/s
  // contributes -1/4 plus opposite multiples of gap*sum/(4s^2).
  // The constant becomes 5/7 - 1/4 = 13/28. Combine the opposite terms
  // later, multiplying by the difference of the two effective powers.
  w[REGULAR1*stride] = 13.0/28.0 + 2.0*c1*c1/7.0 + 0.5*c1*(s/k);
  w[REGULAR2*stride] = 13.0/28.0 + 2.0*c2*c2/7.0 + 0.5*c2*(s/l);
  w[GAP*stride] = gap/s;
  w[SUM*stride] = sum/s;
}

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

static inline v4d long_power4(
    v4d q,              // four long sides times R_nl
    const double* power, // P_lin(l,0) for four consecutive v nodes
    const double* c,    // fit coefficients at z
    int squeezed        // k/s > 100 amplifies errors in P(k)-P(l)
  )
{
  double wave[4], values[4];
  simde_mm256_storeu_pd(wave,q);
  if (squeezed) {
    for (int i=0; i<4; i++) values[i] = effective(wave[i],power[i],c);
    return simde_mm256_loadu_pd(values);
  }
  // Form log(l R_nl) after the product. Adding two separately rounded
  // logarithms can move the fitted powers at high wavenumber.
  for (int i=0; i<4; i++) values[i] = log(wave[i]);
  const v4d logq = simde_mm256_loadu_pd(values);
  const v4d qmu = cosmolike_exp4(simde_mm256_mul_pd(logq,
      simde_mm256_set1_pd(c[BH_MU])));
  const v4d qnu = cosmolike_exp4(simde_mm256_mul_pd(logq,
      simde_mm256_set1_pd(c[BH_NU])));
  const v4d unit = simde_mm256_set1_pd(1.0);
  const v4d pq = simde_mm256_mul_pd(simde_mm256_set1_pd(c[BH_P]),q);
  const v4d cube = simde_mm256_mul_pd(simde_mm256_mul_pd(pq,pq),pq);
  const v4d tilt = simde_mm256_add_pd(
      simde_mm256_mul_pd(simde_mm256_set1_pd(c[BH_M]),qmu),
      simde_mm256_mul_pd(simde_mm256_set1_pd(c[BH_N]),qnu));
  const v4d additive = simde_mm256_div_pd(unit,simde_mm256_mul_pd(tilt,
      simde_mm256_add_pd(unit,simde_mm256_div_pd(unit,cube))));
  const v4d num = simde_mm256_add_pd(unit,simde_mm256_mul_pd(
      simde_mm256_mul_pd(simde_mm256_set1_pd(c[BH_F]),q),q));
  const v4d den = simde_mm256_add_pd(simde_mm256_add_pd(unit,
      simde_mm256_mul_pd(simde_mm256_set1_pd(c[BH_G]),q)),
      simde_mm256_mul_pd(simde_mm256_mul_pd(simde_mm256_set1_pd(c[BH_H]),q),q));
  const v4d linear = simde_mm256_mul_pd(simde_mm256_loadu_pd(power),
      simde_mm256_set1_pd(c[BH_GROWTH2]));
  return simde_mm256_add_pd(simde_mm256_mul_pd(
      simde_mm256_div_pd(num,den),linear),additive);
}

// Shared by every v in one (z,k,u) row. q0 and q1 are the scaled short
// and middle sides. p0 and p1 are their effective powers at z.
typedef struct {
  double q0, q1, logq1, p0, p1, inv01, damping;
} fixed_legs;

static inline v4d one_halo4(
    const fixed_legs* f, // short and middle legs
    v4d q2,              // scaled long sides
    const double* c,     // coefficients at z
    const double* a,     // shape planes at the first v
    size_t stride        // nz*nu*nv elements per plane
  )
{
  // q0 = q1*u and q2 = q1*(1+u*v). The factors involving only u,v,z
  // are already in planes 3..6. Two exponentials therefore serve all
  // three legs. Each sum is A*q^alpha + b*q^beta for its own leg.
  const v4d logq1 = simde_mm256_set1_pd(f->logq1);
  const v4d qa = cosmolike_exp4(simde_mm256_mul_pd(
      simde_mm256_loadu_pd(a+stride),logq1));
  const v4d qb = cosmolike_exp4(simde_mm256_mul_pd(
      simde_mm256_loadu_pd(a+2*stride),logq1));
  const v4d sum0 = cosmo_fmadd4(simde_mm256_loadu_pd(a+3*stride),qa,
      simde_mm256_mul_pd(simde_mm256_loadu_pd(a+4*stride),qb));
  const v4d sum1 = cosmo_fmadd4(simde_mm256_loadu_pd(a),qa,
      simde_mm256_mul_pd(simde_mm256_set1_pd(c[BH_B]),qb));
  const v4d sum2 = cosmo_fmadd4(simde_mm256_loadu_pd(a+5*stride),qa,
      simde_mm256_mul_pd(simde_mm256_loadu_pd(a+6*stride),qb));
  const v4d unit = simde_mm256_set1_pd(1.0);
  const v4d cq = simde_mm256_mul_pd(simde_mm256_set1_pd(c[BH_C]),q2);
  const v4d h2 = simde_mm256_mul_pd(sum2,
      simde_mm256_add_pd(unit,simde_mm256_div_pd(unit,cq)));
  return simde_mm256_div_pd(simde_mm256_set1_pd(f->inv01),
      simde_mm256_mul_pd(simde_mm256_mul_pd(sum0,sum1),h2));
}

static inline v4d three_halo4(
    const fixed_legs* f, // scaled short and middle sides and their powers
    v4d q2,              // scaled long sides
    v4d p2,              // effective long-side powers
    const double* c,     // coefficients at z
    const double* w,     // angular weights at the first v
    size_t stride        // nu*nv entries per row
  )
{
  const v4d p1 = simde_mm256_set1_pd(f->p1);
  const v4d delta = simde_mm256_mul_pd(
      simde_mm256_mul_pd(simde_mm256_set1_pd(0.25),
                         simde_mm256_loadu_pd(w+GAP*stride)),
      simde_mm256_mul_pd(simde_mm256_loadu_pd(w+SUM*stride),
                         simde_mm256_sub_pd(p1,p2)));
  const v4d regular = simde_mm256_add_pd(
      simde_mm256_mul_pd(simde_mm256_loadu_pd(w+REGULAR1*stride),p1),
      simde_mm256_mul_pd(simde_mm256_loadu_pd(w+REGULAR2*stride),p2));
  const v4d gravity = simde_mm256_mul_pd(simde_mm256_mul_pd(
      simde_mm256_loadu_pd(w+GRAVITY*stride),p1),p2);
  v4d three = simde_mm256_mul_pd(simde_mm256_set1_pd(2.0),
      simde_mm256_add_pd(simde_mm256_mul_pd(simde_mm256_set1_pd(f->p0),
          simde_mm256_add_pd(regular,delta)),gravity));

  // Each cyclic correction is 2*d*q_i*P_j*P_k. Finally apply damping
  // 1/(1+e*q_i) on all three legs, the first two already in f->damping.
  const double d = 2.0*c[BH_D];
  three = simde_mm256_add_pd(three,simde_mm256_mul_pd(simde_mm256_mul_pd(
      simde_mm256_mul_pd(simde_mm256_set1_pd(d),q2),
      simde_mm256_set1_pd(f->p0)),p1));
  three = simde_mm256_add_pd(three,simde_mm256_mul_pd(
      simde_mm256_set1_pd(d*f->q0*f->p1),p2));
  three = simde_mm256_add_pd(three,simde_mm256_mul_pd(
      simde_mm256_mul_pd(simde_mm256_set1_pd(d*f->q1),p2),
      simde_mm256_set1_pd(f->p0)));
  const v4d den = simde_mm256_add_pd(simde_mm256_set1_pd(1.0),
      simde_mm256_mul_pd(simde_mm256_set1_pd(c[BH_E]),q2));
  return simde_mm256_mul_pd(three,simde_mm256_div_pd(
      simde_mm256_set1_pd(f->damping),den));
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
    double* output              // [nz,nk,nu,nv], ln B
  )
{
  if (nz < 4 || nk < 4 || nu < 4 || nv < 4 || (planes != 3 && planes != 7) ||
      !middle || !small || !large || !shape || !coefficients || !output ||
      SIZE_MAX/sizeof(double)/nz/nk/nu < (size_t)nv ||
      SIZE_MAX/sizeof(double)/nz/planes/nu < (size_t)nv) {
    return 1;
  }
  const size_t shapes = (size_t)nu*nv;
  const size_t nsmall = (size_t)nk*nu;
  const size_t nlarge = (size_t)nk*shapes;
  const size_t stride = (size_t)nz*shapes;

  // Check individual lengths before taking a log or forming q. A negative
  // radius and a negative wavenumber could give a positive product.
  for (int iz=0; iz<nz; iz++) {
    const double r = coefficients[(size_t)iz*BH_NCOEFF+BH_RADIUS];
    if (!(r > 0.0 && isfinite(r))) return 1;
  }

  // One worker owns an entire k slice. Its five 97 by 33 weight rows
  // occupy about 125 KiB and serve all 49 redshifts of the default grid.
  // Slices write disjoint output cells, so worker order cannot change B.
  int invalid = 0;
  #pragma omp parallel reduction(|:invalid)
  {
    double* weights = malloc(NWEIGHT*shapes*sizeof(double));
    if (!weights) invalid = 1;
    #pragma omp for schedule(static)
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
          triangle_weights(s,k,l,shapes,weights+j);
        }
      }
      if (invalid) continue;

      for (int iz=0; iz<nz; iz++) {
        const double* c = coefficients+(size_t)iz*BH_NCOEFF;
        const size_t row = (size_t)iz*nlarge+start;
        fixed_legs f;
        f.q1 = k*c[BH_RADIUS];
        f.logq1 = log(f.q1);
        f.p1 = effective(f.q1,middle[(size_t)nk+ik],c);
        const double factor1 = 1.0+1.0/(c[BH_C]*f.q1);

        for (int iu=0; iu<nu; iu++) {
          const size_t is = (size_t)ik*nu+iu;
          f.q0 = small[is]*c[BH_RADIUS];
          f.p0 = effective(f.q0,small[nsmall+is],c);
          f.inv01 = 1.0/((1.0+1.0/(c[BH_C]*f.q0))*factor1);
          f.damping = 1.0/(1.0+c[BH_E]*f.q0)/(1.0+c[BH_E]*f.q1);
          const int squeezed = small[is] < 0.01*k;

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
              const v4d q2 = simde_mm256_mul_pd(simde_mm256_loadu_pd(wave),
                  simde_mm256_set1_pd(c[BH_RADIUS]));
              const v4d one = one_halo4(&f,q2,c,a,stride);
              // An overflowing denominator can make a finite zero. In that
              // case use the original sequence of divisions for this point.
              const v4d normal = simde_mm256_and_pd(
                  simde_mm256_cmp_pd(one,simde_mm256_set1_pd(DBL_MIN),
                                     SIMDE_CMP_GE_OQ),
                  simde_mm256_cmp_pd(one,simde_mm256_set1_pd(DBL_MAX),
                                     SIMDE_CMP_LE_OQ));
              if (15 == simde_mm256_movemask_pd(normal)) {
                const v4d p2 = long_power4(q2,power,c,squeezed);
                const v4d three = three_halo4(&f,q2,p2,c,w,shapes);
                double total[4];
                simde_mm256_storeu_pd(total,simde_mm256_add_pd(one,three));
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
            const double q2 = *wave*c[BH_RADIUS];
            const double p2 = same ? f.p1 : effective(q2,*power,c);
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
