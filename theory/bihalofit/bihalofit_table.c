// Takahashi et al. (2019), arXiv:1911.07886, Appendix B.
// The Python theory computes the cosmology-dependent fit and the power
// interpolation. This kernel evaluates that same fit on its ordered grid.
// See theory/bihalofit/model.py for the reference equations and attribution.
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include "bihalofit_table.h"
#include "cosmolike/basics.h"
#if COSMOLIKE_NATIVE_AVX2
#include "cosmolike/exp4.h"
#endif

typedef struct {
  double regular1, regular2, gravity, gap, sum;
} triangle;

// The two large sides can differ by much less than one part in a
// million. Keep their *rounded* gap, just as in BiHalofit.evaluate.
// Replacing it by v*small would amplify roundoff in squeezed triangles.
static inline triangle triangle_weights(double s, double k, double l)
{
  const double gap = l - k;
  const double sum = l + k;
  const double c1 = (gap * sum / s - s) / (2.0*k);
  const double c2 = (-gap * sum / s - s) / (2.0*l);
  const double c3 = ((s-l)*(s+l)/k-k)/(2.0*l);
  const double one_plus = 0.5*((s-gap)/k)*((s+gap)/l);
  const double f2 = c3 < -0.5
      ? one_plus*(3.0+2.0*one_plus)/7.0 + 0.5*c3*(gap/k)*(gap/l)
      : 5.0/7.0 + 0.5*(c3*(k/l)+(c3/k)*l) + 2.0*c3*c3/7.0;
  return (triangle) {
    13.0/28.0 + 2.0*c1*c1/7.0 + 0.5*c1*(s/k),
    13.0/28.0 + 2.0*c2*c2/7.0 + 0.5*c2*(s/l),
    f2, gap/s, sum/s
  };
}

// Effective linear power on one leg at q = k R_nl. The dimensionless
// fitting functions multiply the physical spectrum at redshift z.
static inline double effective_powers(double q, double power,
    const double* c, double qmu, double qnu)
{
  // Preserve pow(p*q, -3) and NumPy's operation order. A reciprocal
  // cube can change the near-degenerate difference P1-P2 by many ulps.
  const double pq = c[BH_P]*q;
  return (1.0+c[BH_F]*q*q)/(1.0+c[BH_G]*q+c[BH_H]*q*q)
      * (power*c[BH_GROWTH2])
      + 1.0/((c[BH_M]*qmu+c[BH_N]*qnu)*(1.0+pow(pq,-3.0)));
}

static inline double effective(double q, double power, const double* c)
{
  return effective_powers(q, power, c, pow(q,c[BH_MU]), pow(q,c[BH_NU]));
}

#if COSMOLIKE_NATIVE_AVX2
// Four consecutive v coordinates use different shape exponents. The
// first two sides are common to the lanes, while the long side varies.
static inline v4d halo_leg4(v4d logq, v4d q, const double* c,
                            v4d amp, v4d alpha, v4d beta)
{
  const v4d one = simde_mm256_set1_pd(1.0);
  const v4d qa = cosmolike_exp4(simde_mm256_mul_pd(alpha,logq));
  const v4d qb = cosmolike_exp4(simde_mm256_mul_pd(beta,logq));
  const v4d sum = simde_mm256_add_pd(simde_mm256_mul_pd(amp,qa),
      simde_mm256_mul_pd(simde_mm256_set1_pd(c[BH_B]),qb));
  const v4d cq = simde_mm256_mul_pd(simde_mm256_set1_pd(c[BH_C]),q);
  return simde_mm256_mul_pd(sum,
      simde_mm256_add_pd(one,simde_mm256_div_pd(one,cq)));
}
#endif

static inline double halo_leg(double logq, double q, const double* c,
                              double amplitude, double alpha, double beta)
{
  return (amplitude*exp(alpha*logq)+c[BH_B]*exp(beta*logq))
         * (1.0+1.0/(c[BH_C]*q));
}

int bihalofit_fill_baseline_table(
    const int nz, const int nk, const int nu, const int nv,
    const double* middle, const double* small, const double* large,
    const double* shape, const double* coefficients, double* output)
{
  if (nz < 4 || nk < 4 || nu < 4 || nv < 4 || !middle || !small || !large ||
      !shape || !coefficients || !output ||
      SIZE_MAX/sizeof(double)/nz/nk/nu < (size_t)nv ||
      SIZE_MAX/sizeof(triangle)/nu < (size_t)nv) {
    return 1;
  }
  const size_t shapes = (size_t)nu*nv;
  const size_t nsmall = (size_t)nk*nu;
  const size_t nlarge = (size_t)nk*shapes;
  const size_t stride = (size_t)nz*shapes;
  int invalid = 0;

  // Each worker owns a complete middle-side slice. Its scratch has just
  // nu*nv entries and is reused across all redshifts and assigned slices.
  #pragma omp parallel reduction(|:invalid)
  {
    triangle* weights = malloc(shapes*sizeof(*weights));
    if (!weights) invalid = 1;
    #pragma omp for schedule(static)
    for (int ik=0; ik<nk; ik++) {
      if (!weights) continue;
      const double k = middle[ik];
      const size_t start = (size_t)ik*shapes;
      for (int iu=0; iu<nu; iu++) {
        const double s = small[(size_t)ik*nu+iu];
        for (int iv=0; iv<nv; iv++) {
          const size_t j = (size_t)iu*nv+iv;
          weights[j] = triangle_weights(s,k,large[start+j]);
        }
      }

      for (int iz=0; iz<nz; iz++) {
        const double* c = coefficients+(size_t)iz*BH_NCOEFF;
        const double q1 = k*c[BH_RADIUS];
        const double logq1 = log(q1);
        const double p1 = effective(q1,middle[(size_t)nk+ik],c);
        const size_t row = (size_t)iz*nlarge+start;
        for (int iu=0; iu<nu; iu++) {
          const size_t is = (size_t)ik*nu+iu;
          const double q0 = small[is]*c[BH_RADIUS];
          const double logq0 = log(q0);
          const double p0 = effective(q0,small[nsmall+is],c);
          const double damping = 1.0/(1.0+c[BH_E]*q0)/(1.0+c[BH_E]*q1);
          for (int iv=0; iv<nv; ) {
            const size_t j0 = (size_t)iu*nv+iv;
            const size_t at = (size_t)iz*shapes+j0;
            const double* power = large+nlarge+start+j0;
            const int count = COSMOLIKE_NATIVE_AVX2 && nv-iv >= 4 ? 4 : 1;
            double wave[4], logwave[4], halo[4], mu[4], nu[4];
            for (int lane=0; lane<count; lane++) {
              wave[lane] = large[start+j0+lane]*c[BH_RADIUS];
              logwave[lane] = log(wave[lane]);
            }
            // The cancellation in P1-P2 amplifies roundoff by up to k/s.
            // Retain matching scalar powers on both long legs when this
            // ratio exceeds 100. No triangle is dropped or approximated
            // by another shape.
            const int wide_power = 4 == count && small[is] >= 0.01*k;
#if COSMOLIKE_NATIVE_AVX2
            if (4 == count) {
              const v4d amp = simde_mm256_loadu_pd(shape+at);
              const v4d alpha = simde_mm256_loadu_pd(shape+stride+at);
              const v4d beta = simde_mm256_loadu_pd(shape+2*stride+at);
              const v4d long_log = simde_mm256_loadu_pd(logwave);
              const v4d h0 = halo_leg4(simde_mm256_set1_pd(logq0),
                  simde_mm256_set1_pd(q0), c, amp, alpha, beta);
              const v4d h1 = halo_leg4(simde_mm256_set1_pd(logq1),
                  simde_mm256_set1_pd(q1), c, amp, alpha, beta);
              const v4d h2 = halo_leg4(long_log, simde_mm256_loadu_pd(wave),
                                       c, amp, alpha, beta);
              const v4d inv0 = simde_mm256_div_pd(simde_mm256_set1_pd(1.0),h0);
              simde_mm256_storeu_pd(halo,
                  simde_mm256_div_pd(simde_mm256_div_pd(inv0,h1),h2));
              if (wide_power) {
                simde_mm256_storeu_pd(mu, cosmolike_exp4(
                    simde_mm256_mul_pd(long_log,simde_mm256_set1_pd(c[BH_MU]))));
                simde_mm256_storeu_pd(nu, cosmolike_exp4(
                    simde_mm256_mul_pd(long_log,simde_mm256_set1_pd(c[BH_NU]))));
              }
            } else
#endif
            {
              const double amp = shape[at];
              const double alpha = shape[stride+at];
              const double beta = shape[2*stride+at];
              halo[0] = 1.0/halo_leg(logq0,q0,c,amp,alpha,beta);
              halo[0] /= halo_leg(logq1,q1,c,amp,alpha,beta);
              halo[0] /= halo_leg(logwave[0],wave[0],c,amp,alpha,beta);
            }
            for (int lane=0; lane<count; lane++) {
              const size_t j = j0+lane;
              const double q2 = wave[lane];
              const double p2 = wide_power
                  ? effective_powers(q2,power[lane],c,mu[lane],nu[lane])
                  : effective(q2,power[lane],c);
              const double one = halo[lane];
              // Combine the singular pair analytically before adding the
              // third F2 term. The three d*q corrections are cyclic.
              const triangle t = weights[j];
              const double diff = 0.25*t.gap*(t.sum*(p1-p2));
              double three = 2.0*(p0*(t.regular1*p1+t.regular2*p2+diff)
                                  +t.gravity*p1*p2);
              three += 2.0*c[BH_D]*q2*p0*p1;
              three += 2.0*c[BH_D]*q0*p1*p2;
              three += 2.0*c[BH_D]*q1*p2*p0;
              three *= damping/(1.0+c[BH_E]*q2);
              const double total = one+three;
              if (!(total > 0.0) || !isfinite(total)) {
                invalid = 1;
              } else {
                output[row+j] = log(total);
              }
            }
            iv += count;
          }
        }
      }
    }
    free(weights);
  }
  return invalid;
}
