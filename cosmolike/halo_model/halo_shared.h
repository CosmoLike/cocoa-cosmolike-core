#ifndef COSMOLIKE_HALO_SHARED_H
#define COSMOLIKE_HALO_SHARED_H
#include "cosmolike/halo_model/halo.h"
#include "cosmolike/halo_model/halo_profile.h"

#define delta_c 1.686
#define Delta 200

extern nfw_profile nfw_;
double tinker_alpha(
    const double aa  // max(a, 0.25), in [0.25, 1)
  );
void nfw_table(void);
void halo_warmup(
    const double a,  // scale factor of the builder's a grid, 0 < a < 1
    const double k,  // wavenumber of the builder's k grid, (c/H0)^-1
    const int gas,   // must be 0 (1 aborts: gas tables not compiled)
    const int hod    // 1 = the galaxy spectra read ngal, bgal, Pdelta
  );
void ln_k_spline_multipliers(
    const int n_coarse,
    double* restrict mult
  );
void ln_k_spline_upsample(
    const double* restrict ln_coarse,
    const int n_coarse,
    const int k_step,
    const int pad,
    const double dlnk,
    const int n_dense,
    const double* restrict mult,
    double* restrict curv,
    double* restrict ln_dense
  );

typedef struct {
  int model;    // like.halo_model[0]: selects which fields below apply
  // HMF_TINKER_2010 (Eq. 8 of 1001.3162):
  double alpha; // amplitude: 1 from fnu_shape, Eq. 7 from tinker_alpha
  double beta;  // the four shape parameters, Eqs. 9-12 + Table 4 of
  double gamma; //   1001.3162 at Delta = 200
  double phi;
  double eta;
  // HMF_TINKER_2008 (Eqs. 3, 5-8 of 0803.2706 at Delta = 200), at the
  // requested scale factor:
  double t08_amp; // A(z)
  double t08_q;   // the sigma exponent q(z) (the paper's a)
  double t08_b;   // b(z)
  double t08_c;   // c = 1.19
} fnu_params;

// The four shape parameters of Eq. 8 at aa (Eqs. 9-12) with alpha = 1:
// the ftilde of the Eq. 7 integral. No clamp on aa: tinker_alpha calls
// this beyond [0.25, 1] at its padding nodes; fnu_params_at clamps.
static inline fnu_params fnu_shape(
    const double aa  // scale factor of the Tinker evolution (no clamp)
  )
{
  fnu_params pars;
  pars.model = HMF_TINKER_2010; // fnu_shape is the Tinker 2010 shape
  pars.alpha = 1.0;
  pars.beta  = 0.589 * pow(aa, -0.2);    // Eq. 9:  beta_0  (1+z)^0.20
  pars.gamma = 0.864 * pow(aa, 0.01);    // Eq. 12: gamma_0 (1+z)^-0.01
  pars.phi   = -0.729 * pow(aa, .08);    // Eq. 10: phi_0   (1+z)^-0.08
  pars.eta   = -0.243 * pow(aa, -0.27);  // Eq. 11: eta_0   (1+z)^0.27
  return pars;
}


// Eq. 8 itself, the nu-dependent remainder:
//
//   f(nu) = alpha [1 + (beta nu)^(-2 phi)] nu^(2 eta) exp(-gamma nu^2/2)
static inline double fnu_core(
    const double nu,      // peak height delta_c/sigma_cb(M,a)
    const fnu_params* pars   // parameters from fnu_params_at or fnu_shape
  )
{
  if (pars->model == HMF_TINKER_2008)
  {
    // The header's convention bridge: evaluate the sigma-form fit at
    // sigma = delta_c/nu and divide by nu, so nu f(nu) = f_T08(sigma).
    const double sigma = delta_c/nu;
    return pars->t08_amp*(pow(sigma/pars->t08_b, -pars->t08_q) + 1.0)*
           exp(-pars->t08_c/(sigma*sigma))/nu;
  }
  return pars->alpha*(1. + pow(pars->beta*nu,-2*pars->phi))*pow(nu,2*pars->eta)*
         exp(-pars->gamma*nu*nu/2.);
}

static inline fnu_params fnu_params_at(
    const double a  // scale factor, 0 < a < 1 (aborts otherwise)
  )
{
  if (!(a>0) || !(a<1)) {
    log_fatal("a>0 and a<1 not true");
    exit(1);
  }

  fnu_params pars;
  switch(like.halo_model[0])
  {
    case HMF_TINKER_2010:
    {
      // Eqs. 8-12 + Table 4 of 1001.3162 at aa = max(a, 0.25): the
      // evolution is frozen at z = 3, as the paper recommends, and shape
      // and amplitude are both taken at aa, so Eq. 7 keeps holding.
      const double aa = fmax(0.25, a);
      pars = fnu_shape(aa);          // beta, gamma, phi, eta; alpha = 1
      pars.alpha = tinker_alpha(aa); // alpha from Eq. 7 (a table read)
      break;
    }
    case HMF_TINKER_2008:
    {
      // A(z), q(z), b(z) and c of the header, with (1+z)^-x = a^x and
      // the Delta = 200 exponent alpha = 0.0106756286522959060767
      // (its log10 is -1.97160654139105438701; mpmath, 21 digits).
      // The paper's own amplitude: nothing reads tinker_alpha here.
      pars.model   = HMF_TINKER_2008;
      pars.t08_amp = 0.186*pow(a, 0.14);
      pars.t08_q   = 1.47*pow(a, 0.06);
      pars.t08_b   = 2.57*pow(a, 0.0106756286522959060767);
      pars.t08_c   = 1.19;
      break;
    }
    default:
    {
      log_fatal("like.halo_model[0] = %d not supported", like.halo_model[0]);
      exit(1);
    }
  }
  return pars;
}
#endif
