#ifndef COSMOLIKE_HALO_SHARED_H
#define COSMOLIKE_HALO_SHARED_H
#include "cosmolike/halo_model/halo.h"
#include "cosmolike/halo_model/halo_profile.h"

// ---------------------------------------------------------------------------
// Internal header of the halo-model sources halo_model/halo.c and
// halo_model/halo_ia.c. Other files, the Python bindings among them, use
// the public headers halo_model/halo.h and halo_model/halo_ia.h.
//
// It holds what both sources need:
//   - the halo definition: the constants delta_c and Delta
//   - the shared NFW table nfw_ and its builder nfw_table
//   - the mass-function amplitude tinker_alpha and the warm-up
//     halo_warmup
//   - the ln k spline helpers of the 1-halo sums
//   - the inline Tinker mass-function kernels fnu_shape, fnu_core and
//     fnu_params_at, so that a loop over many nu evaluates the
//     nu-independent part once
//
// The derivations are in halo_model/halo.c: the file header (delta_c,
// Delta, units) and the headers of fnu, tinker_alpha, halo_warmup and
// the two spline helpers.
// ---------------------------------------------------------------------------

// delta_c: the linear collapse threshold of spherical collapse, the value
// the Tinker fits assume (1001.3162 sec. 2).
// Delta: the halo overdensity with respect to the mean matter density,
// M = (4 pi/3) R_Delta^3 Delta rho_m (1001.3162 Eq. 1).
#define delta_c 1.686
#define Delta 200

// The NFW transform table of the ordinary halo and IA code, defined in
// halo_model/halo.c (machinery: halo_model/halo_profile.h)
extern nfw_profile nfw_;

// alpha(aa) of the Tinker et al. 2010 mass function, a cached table
// (tinker_alpha header in halo_model/halo.c)
double tinker_alpha(
    const double aa  // max(a, 0.25), in [0.25, 1)
  );

// Builds nfw_ on the first call and rebuilds it when Ntable.random or
// Ntable.halo_nfw_n changes; not thread-safe (halo_warmup calls it first,
// on one thread)
void nfw_table(void);

// One single-threaded call to every lazily built table the threaded
// loops of p_gm, p_gg and ia_tables read (header in halo_model/halo.c)
void halo_warmup(
    const double a,  // scale factor of the builder's a grid, 0 < a < 1
    const double k,  // wavenumber of the builder's k grid, (c/H0)^-1
    const int gas,   // must be 0 (1 aborts: gas tables not compiled)
    const int hod    // 1 = the galaxy spectra read ngal, bgal, Pdelta
  );

// Thomas multipliers of the natural-spline system in ln k, computed once
// per rebuild (header in halo_model/halo.c)
void ln_k_spline_multipliers(
    const int n_coarse,     // coarse nodes, pads included
    double* restrict mult   // [n_coarse] output: the Thomas multipliers
  );

// Natural cubic spline of a log-valued row from the coarse ln k grid to
// the dense one; no allocation (header in halo_model/halo.c)
void ln_k_spline_upsample(
    const double* restrict ln_coarse, // [n_coarse] log of the coarse values
    const int n_coarse,               // coarse nodes, pads included
    const int k_step,                 // dense nodes per coarse interval
    const int pad,                    // pad nodes before the first dense
                                      // node
    const double dlnk,                // dense ln k spacing
    const int n_dense,                // dense nodes
    const double* restrict mult,      // [n_coarse] Thomas multipliers
    double* restrict curv,            // [n_coarse] scratch: curvatures
    double* restrict ln_dense         // [n_dense] output: the spline at
                                      // the dense nodes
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

// The four shape parameters of Eq. 8 of Tinker et al. 2010 (1001.3162)
// at aa (Eqs. 9-12) with alpha = 1: the ftilde of the Eq. 7 integral.
// No clamp on aa: tinker_alpha calls this beyond [0.25, 1] at its padding
// nodes; fnu_params_at clamps.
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


// Eq. 8 of 1001.3162 itself, the nu-dependent remainder:
//
//   f(nu) = alpha [1 + (beta nu)^(-2 phi)] nu^(2 eta) exp(-gamma nu^2/2)
static inline double fnu_core(
    const double nu,      // peak height delta_c/sigma_cb(M,a)
    const fnu_params* pars   // parameters from fnu_params_at or fnu_shape
  )
{
  if (pars->model == HMF_TINKER_2008)
  {
    // The convention bridge of the fnu header (halo_model/halo.c):
    // evaluate the sigma-form fit at sigma = delta_c/nu and divide by nu,
    // so nu f(nu) = f_T08(sigma).
    const double sigma = delta_c/nu;
    return pars->t08_amp*(pow(sigma/pars->t08_b, -pars->t08_q) + 1.0)*
           exp(-pars->t08_c/(sigma*sigma))/nu;
  }
  return pars->alpha*(1. + pow(pars->beta*nu,-2*pars->phi))*pow(nu,2*pars->eta)*
         exp(-pars->gamma*nu*nu/2.);
}

// The nu-independent coefficients of f(nu) at scale factor a, for the
// fit like.halo_model[0] selects (fnu header in halo_model/halo.c);
// fnu_core evaluates the nu-dependent remainder. Aborts outside
// 0 < a < 1 and on an unsupported fit.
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
      // A(z), q(z), b(z) and c of the fnu header (halo_model/halo.c,
      // HMF_TINKER_2008), with (1+z)^-x = a^x and the Delta = 200
      // exponent alpha = 0.0106756286522959060767 (its log10 is
      // -1.97160654139105438701; mpmath, 21 digits).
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
