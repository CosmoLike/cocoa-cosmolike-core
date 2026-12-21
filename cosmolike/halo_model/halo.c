#include <assert.h>
#include <gsl/gsl_sf.h>
#include <complex.h>
#include <math.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <gsl/gsl_integration.h>

#include "cosmolike/halo_model/halo.h"
#include "cosmolike/basics.h"
#include "cosmolike/cosmo3D.h"
#include "cosmolike/halo_model/halo_profile.h"
#include "cosmolike/redshift_spline.h"
#include "cosmolike/structs.h"

#include "log.c/src/log.h"
#include "cosmolike/halo_model/halo_shared.h"

static inline int halo_worker_count(void)
{
#ifdef _OPENMP
  return omp_get_max_threads();
#else
  return 1;
#endif
}

static inline int halo_worker_index(void)
{
#ifdef _OPENMP
  return omp_get_thread_num();
#else
  return 0;
#endif
}

// Halo mass-node loops use SIMDe in both optimized and debug builds.
// Scalar kernels remain for individual-node calls and incomplete vectors.
// basics.h defines v4d and v2d and explains how their lanes hold mass
// nodes. halo_profile.h builds the NFW table and provides its scalar and
// SIMD readers. This file owns the shared table nfw_.

// ---------------------------------------------------------------------------
// Halo model: peak-background split, halo and galaxy profiles, and the
// galaxy power spectra p_gm and p_gg. The matter spectrum used in their
// two-halo terms comes from Pdelta.
//
// Units, shared by every routine in this file:
//
//   k        = comoving wavenumber in (c/H0)^-1
//   r, R     = comoving lengths in c/H0
//   M, m     = halo masses in M_sun/h
//   rho_crit = 3 H0^2/(8 pi G) = cosmology.rho_crit
//            = 7.4775e21 M_sun/h per (c/H0)^3
//              (2.775e11 h^2 M_sun/Mpc^3 times 2997.92^3)
//   P(k)     = (c/H0)^3
//
// A halo of mass M is labeled by its peak height
//
//   nu(M, a) = delta_c/sigma_cb(M, a).
//
// sigma2(M,a) integrates P_cb at that scale factor, with Lagrangian
// radius R = (3M/(4 pi rho_cb))^(1/3). No single growth factor can
// evolve all halo masses when neutrinos free-stream. This is the nu
// of Tinker et al. 2010 (1001.3162 sec. 2), not the squared peak height
// of Cooray & Sheth 2002 (astro-ph/0206508 Eq. 57).
//
// The two constants of the halo definition, from halo_model/halo_shared.h:
//
//   delta_c = 1.686, the linear collapse threshold of spherical
//             collapse, (3/20)(12 pi)^(2/3); the value the Tinker fits
//             assume (1001.3162 sec. 2)
//
//   Delta   = 200, the halo overdensity with respect to the mean matter
//             density, M = (4 pi/3) R_Delta^3 Delta rho_m
//             (1001.3162 Eq. 1)
//
// With the comoving mean density rho_m = rho_crit Omega_m, R_Delta is
// comoving and a-independent. The mass function, the bias and the
// concentration below all use this halo definition.
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Glossary: the function names of this file are terse. Each one maps to
// a halo-model quantity:
//
// Halo demographics (bias and mass function: Tinker et al. 2010,
// 1001.3162; concentration: Bhattacharya et al. 2013, 1112.5479; these
// are the defaults, and like.halo_model selects the alternatives listed
// in the hb1nu, fnu and conc headers):
//
//   hb1nu        = b_1(nu), the linear (first-order) halo bias as a
//                  function of the peak height nu: "h" halo, "b1" bias of
//                  first order, "nu" its variable
//
//   fnu          = f(nu), the halo multiplicity function: the mass
//                  function per unit nu
//   tinker_alpha = alpha(a), the amplitude of f(nu), fixed at every a
//                  by int b_1 f dnu = 1 (a table in a)
//
//   conc         = c(M), the NFW concentration r_Delta/r_s
//   dlognudlogm  = d ln nu/d ln M, the Jacobian from nu to halo mass
//
//   bias_norm    = int b_1 f dnu over the tabulated mass range;
//                  1 - bias_norm is the share of the matter that range
//                  misses (a table in a)
//
//   *_params_at,
//   *_core       = the two halves of hb1nu and fnu: the nu-independent
//                  coefficients and the nu-dependent remainder
//
// Profiles, in Fourier space ("u" = a profile transform):
//
//   u_nfw_c      = u(k|M) of the NFW profile, given its concentration c
//   u_g          = u_g(k|M), the satellite-galaxy profile: u_nfw at
//                  c_g = gc[ni] c(M) (computed inline by p_gm, p_gg)
//
// Halo occupation distribution, HOD (Zehavi et al. 2011, 1005.2413):
//
//   HOD_nc       = <N_c|M>, mean number of central galaxies
//   HOD_ns       = <N_s|M>, mean number of satellite galaxies
//   HOD_fc       = f_c, completeness factor of the centrals
//
//   ngal         = n_g, comoving galaxy number density
//   bgal         = b_g, number-weighted mean galaxy bias
//
//   set_HOD      = built-in HOD values for lens bin ni: fills
//                  nuisance.hod[ni][0..5], sets nuisance.gc[ni] = 1 and
//                  stores b_g in nuisance.gb[0][ni]
//
// Halo-model integrals, named after the I^beta_mu of Cooray & Hu 2001
// (astro-ph/0012087 Eq. 12, whose delta_halo(k, M) is (M/rho_m) u(k|M);
// Cooray & Sheth 2002, astro-ph/0206508 sec. 4.2, write the same
// integral as M_ij):
//
//   I^beta_mu(k_1 .. k_mu) = int dM n(M) b_beta(M) (M/rho_m)^mu
//                                 u(k_1|M) ... u(k_mu|M)
//
//   beta = order of the halo bias (0 = none, 1 = linear)
//   mu   = number of profiles in the integrand
//
// so that P(k) = I^0_2(k, k) + [I^1_1(k)]^2 P_lin(k) (astro-ph/0012087
// Eqs. 14-15):
//
//   I02          = I^0_2: no bias, two profiles  -> the 1-halo term of
//                  P_XY
//   I11          = I^1_1: linear bias, one profile -> the 2-halo
//                  amplitude, P_2h = I11_X I11_Y P_lin, plus the HMx
//                  term for the halos below M_min (POWER SPECTRA banner)
//   (the 1-halo sums of p_gm and p_gg: the galaxy-matter and the
//   galaxy-galaxy pairs of one halo, divided by n_g and n_g^2)
//
// u_g, I02 and I11 name quantities of the formulas, not C functions:
// p_gm and p_gg compute u_g and their 1-halo sums inline, and no
// compiled spectrum evaluates I11 (the galaxy spectra take Pdelta b_gal
// as their 2-halo term).
//
// Spectra: p_gm(k, a) and p_gg(k, a) (m = matter, g = galaxies).
//
// Suffixes:
//
//   *_tables     = builds or refills a cached table (hod_tables,
//                  ia_tables in halo_model/halo_ia.c)
//   (no suffix)  = the cached reader, interpolating its table
//   (*_params_at, *_shape and *_core: the fit splits of hb1nu and fnu,
//   listed with the quantities above)
// ---------------------------------------------------------------------------

// [SECTION] BASIC PEAK BACKGROUND SPLIT ROUTINES
// ============================================================================
//
// The halo model needs three functions of the halo mass: how many halos
// there are (the mass function), how they cluster on large scales (the
// linear bias) and how concentrated they are. In the peak height nu the
// first two are nearly universal (Tinker et al. 2010, 1001.3162):
//
//   f(nu) dnu = fraction of all matter in halos with peak height in
//               [nu, nu + dnu]                          -> fnu
//   b(nu)     = large-scale linear bias of those halos  -> hb1nu
//
// and the mass function follows by the change of variable nu -> M:
//
//   dn/dlnM = (rho_cb/M) nu f(nu) dln nu/dln M           -> dlognudlogm
//
// bias_norm measures how much of the consistency relation int b f dnu = 1
// the finite mass range of the halo-model integrals covers; a halo-model
// matter spectrum can assign the rest, 1 - bias_norm, to halos of mass
// M_min (Mead et al. 2020, App. A). conc gives the NFW concentration,
// a function of nu for the default fit (of M and z for Duffy et al. 2008).


// ---------------------------------------------------------------------------
// hb1nu and fnu are each split in two, so that a loop over many nu at
// one scale factor computes the nu-independent part once:
//
//   *_params_at(a)   = the fit coefficients at a (dispatch on
//                      like.halo_model)
//   *_core(nu, par)  = the nu-dependent remainder, Eq. 6 or Eq. 8
//
// hb1nu(nu, a) and fnu(nu, a) are params_at followed by core; a batched
// caller and a scalar caller get the same values bitwise.
// ---------------------------------------------------------------------------


// ---------------------------------------------------------------------------
// hb1nu = b_1(nu): the linear (first-order) halo bias as a function
// of the peak height nu, from Tinker et al. 2010 (1001.3162 Eq. 6):
//
//   b(nu) = 1 - A nu^a/(nu^a + delta_c^a) + B nu^b + C nu^c
//
// 1001.3162 Table 2 gives the six coefficients as functions of
// y = log10(Delta); at Delta = 200 (mean density, see the file header):
//
//   A = 1 + 0.24 y exp[-(4/y)^4]              = 1.00006
//   a = 0.44 y - 0.88                         = 0.13245
//   B = 0.183,  b = 1.5
//   C = 0.019 + 0.107 y + 0.19 exp[-(4/y)^4]  = 0.26523
//   c = 2.4
//
// hb1nu_params holds A, a, delta_c^a, B and C; b, c are hb1nu_core literals.
//
// b -> 1 as nu -> 0, slowly because the exponent a is small (b ~ 0.6 at
// nu = 0.2); b ~ 1 near nu = 1; the C nu^2.4 term takes over for rare,
// massive halos (b ~ 5 at nu = 3).
//
// The fit has no redshift dependence: it combines all outputs
// 0 <= z <= 2.5, over which the evolution at fixed nu is at most very
// weak (1001.3162 sec. 3.1). The scale factor stays in the signature so
// that a z-dependent fit could use it.
//
// Parameters:
//   nu - peak height delta_c/sigma(M, a)
//   a  - scale factor (unused by the Tinker fit)
//
// Returns:
//   b(nu), dimensionless. like.halo_model[1] selects the fit:
//   HALO_BIAS_TINKER_2010 (the default) or
//   HALO_BIAS_SHETH_MO_TORMEN_2001; other values abort.
//
// HALO_BIAS_SHETH_MO_TORMEN_2001: Sheth, Mo & Tormen 2001
// (astro-ph/9907024, Eq. 8) with their a = 0.707, b = 0.5, c = 0.6.
// Writing x = a nu^2,
//
//   b(nu) = 1 + [ sqrt(a) x + sqrt(a) b x^(1-c)
//                 - x^c / (x^c + b (1-c)(1-c/2)) ] / (sqrt(a) delta_c).
//
// Like the Tinker fit it has no redshift dependence at fixed nu. It was
// calibrated on virial spherical-overdensity halos, so at this file's
// Delta = 200 rho_mean definition it is an approximation, provided for
// cross-code comparison (CCL applies it at this definition only when its
// strict mass-definition check is relaxed, as TJPCov does); it does not
// replace the Delta-matched Tinker default.
// ---------------------------------------------------------------------------
typedef struct {
  int model;    // like.halo_model[1]: selects which fields below apply
  // HALO_BIAS_TINKER_2010 (Eq. 6 of 1001.3162):
  double ALPHA;         // A of Eq. 6 (1001.3162)
  double exp_a;         // exponent a = 0.44 y - 0.88, y = log10(Delta)
  double delta_c_pow_a; // delta_c^a, added to nu^a in the denominator of
                        // the A term of Eq. 6
  double BETA;          // B = 0.183
  double GAMMA;         // C
  // HALO_BIAS_SHETH_MO_TORMEN_2001 (Eq. 8 of astro-ph/9907024):
  double SMT_A;   // a = 0.707, multiplying nu^2 in x = a nu^2
  double SMT_SA;  // sqrt(a)
  double SMT_SAB; // sqrt(a) b, the x^(1-c) coefficient
  double SMT_BC;  // b (1-c)(1-c/2), the denominator offset
  double SMT_INV; // 1/(sqrt(a) delta_c), the overall bracket factor
} hb1nu_params;

#if 200 != Delta
#error "hb1nu_params_at: the Tinker bias literals assume Delta = 200"
#endif
static inline hb1nu_params hb1nu_params_at(
    const double a __attribute__((unused)) // scale factor (unused: the
                                           // Delta = 200 fit is z-free)
  )
{
  hb1nu_params pars;
  switch(like.halo_model[1])
  {
    case HALO_BIAS_TINKER_2010:
    {
      // A, a, delta_c^a, B, C of the header (Table 2 of 1001.3162 at
      // y = log10(200)), as literals so nothing is recomputed per call.
      pars.model = HALO_BIAS_TINKER_2010;
      pars.ALPHA = 1.00005974393421592059;
      pars.exp_a    = 0.132453198092151725894;
      pars.delta_c_pow_a   = 1.07163776686581864305;
      pars.BETA  = 0.183;
      pars.GAMMA = 0.265230764366423426079;
      break;
    }
    case HALO_BIAS_SHETH_MO_TORMEN_2001:
    {
      // a, sqrt(a), sqrt(a) b, b(1-c)(1-c/2) and 1/(sqrt(a) delta_c)
      // of the header, as literals (mpmath, 21 digits) so nothing is
      // recomputed per call; delta_c = 1.686 as everywhere in this file.
      pars.model   = HALO_BIAS_SHETH_MO_TORMEN_2001;
      pars.SMT_A   = 0.707;
      pars.SMT_SA  = 0.840832920383116303209;
      pars.SMT_SAB = 0.420416460191558151604;
      pars.SMT_BC  = 0.14;
      pars.SMT_INV = 0.705395561738249015697;
      break;
    }
    default:
    {
      log_fatal("like.halo_model[1] = %d not supported", like.halo_model[1]);
      exit(1);
    }
  }
  return pars;
}


// ---------------------------------------------------------------------------
// The nu-dependent half of hb1nu: b(nu) of the fit pars->model names,
// from the coefficients hb1nu_params_at unpacked.
//
//   HALO_BIAS_TINKER_2010          -> 1001.3162 Eq. 6
//   HALO_BIAS_SHETH_MO_TORMEN_2001 -> astro-ph/9907024 Eq. 8
//
// The hb1nu header above gives both formulas and their coefficients.
//
// Why the split: the fit choice and its coefficients do not depend on
// nu. The loops over many nu (tinker_alpha, bias_norm, hod_tables,
// hod_bgal_direct) call hb1nu_params_at once, outside the loop, and
// this function at every node, so the inner loop has no switch on
// like.halo_model[1]. hb1nu makes the same two calls, so scalar and
// batched callers get the same b(nu) bitwise.
//
// Parameters:
//   nu   - peak height delta_c/sigma_cb(M,a), nu > 0
//   pars - coefficients from hb1nu_params_at, which aborts on any fit
//          other than the two above
//
// Returns:
//   b(nu), dimensionless
// ---------------------------------------------------------------------------
static inline double hb1nu_core(
    const double nu,        // peak height delta_c/sigma_cb(M,a)
    const hb1nu_params* pars   // coefficients from hb1nu_params_at
  )
{
  if (pars->model == HALO_BIAS_SHETH_MO_TORMEN_2001)
  {
    // Eq. 8 of the header with x = a nu^2; 0.6 and 0.4 = 1 - c are the
    // fit's own exponents, independent of the halo-mass definition.
    const double x  = pars->SMT_A*nu*nu;
    const double xc = pow(x, 0.6);
    return 1.0 + pars->SMT_INV*(pars->SMT_SA*x + pars->SMT_SAB*pow(x, 0.4)
                             - xc/(xc + pars->SMT_BC));
  }
  // Eq. 6 with nu_alpha = nu^a, nu_beta = nu^b (b = 1.5) and
  // nu_gamma = nu^c (c = 2.4).
  const double nu_alpha = pow(nu, pars->exp_a);
  const double nu_beta  = pow(nu, 1.5);
  const double nu_gamma = pow(nu, 2.4);
  return 1.0 - pars->ALPHA * nu_alpha / (nu_alpha + pars->delta_c_pow_a)
             + pars->BETA * nu_beta + pars->GAMMA * nu_gamma;
}


double hb1nu(
    const double nu, // peak height delta_c/sigma_cb(M,a)
    const double a   // scale factor (unused by the Tinker bias fit)
  )
{
  const hb1nu_params pars = hb1nu_params_at(a);
  return hb1nu_core(nu, &pars);
}


// ---------------------------------------------------------------------------
// fnu = f(nu): the halo multiplicity function, i.e. the mass function
// per unit peak height nu, of Tinker et al. 2010 (1001.3162 Eq. 8):
//
//   f(nu) = alpha [1 + (beta nu)^(-2 phi)] nu^(2 eta) exp(-gamma nu^2/2)
//
// It turns into the halo mass function through
//
//   dn/dM = f(nu) (rho_cb/M) dnu/dM
//     ->  dn/dlnM = (rho_cb/M) nu f(nu) dln nu/dln M,
//
// so nu f(nu) is the g(sigma) of Tinker et al. 2008 (1001.3162 sec. 4):
// the normalized form of their App. C, not the Eq. 3 f(sigma) that the
// HMF_TINKER_2008 option below evaluates.
//
// Shape parameters (fnu_params.beta, .gamma, .phi, .eta). 1001.3162
// Table 4 gives the z = 0 values at Delta = 200 (mean density),
//
//   beta_0 = 0.589, gamma_0 = 0.864, phi_0 = -0.729, eta_0 = -0.243,
//
// and Eqs. 9-12 evolve them, with 1 + z = 1/a:
//
//   beta  = beta_0  (1+z)^0.20   = 0.589  a^-0.20
//   phi   = phi_0   (1+z)^-0.08  = -0.729 a^0.08
//   eta   = eta_0   (1+z)^0.27   = -0.243 a^-0.27
//   gamma = gamma_0 (1+z)^-0.01  = 0.864  a^0.01
//
// At small nu the bracket tends to 1 (-2 phi = 1.46 > 0) and f is a
// power law that grows toward light halos, f -> alpha nu^(2 eta) =
// alpha nu^-0.49 at z = 0; at large nu the Gaussian exp(-gamma nu^2/2)
// makes massive halos (nu > 2) exponentially few. Beyond z = 3 the
// paper recommends the z = 3 parameters (text after Eq. 12):
// everything is evaluated at aa = max(a, 0.25).
//
// Amplitude (fnu_params.alpha). alpha is not fitted: the peak-background
// split fixes it at each z through the consistency relation
// (1001.3162 Eq. 7)
//
//   int_0^inf b(nu) f(nu) dnu = 1,
//
// with b(nu) the linear halo bias of hb1nu: the matter-weighted mean
// bias of all halos is the bias of matter with respect to itself, 1.
// This is what makes the 2-halo term P_2h = I11_m^2 P_lin tend to
// P_lin as k -> 0. Since alpha factors out of f, Eq. 7 gives it
// directly,
//
//   alpha(a) = 1 / int_0^inf b(nu) ftilde(nu; a) dnu,
//   ftilde   = f with alpha = 1,
//
// which tinker_alpha tabulates in aa: alpha = 0.3684 at z = 0 (Table 4
// lists 0.368), falling to 0.2520 for z >= 3. The other natural
// normalization, int f dnu = 1 (all matter in halos), is not imposed
// and holds only approximately.
//
// Parameters:
//   nu - peak height delta_c/sigma(M, a)
//   a  - scale factor, 0 < a < 1 (aborts otherwise)
//
// Returns:
//   f(nu), dimensionless, per unit nu. like.halo_model[0] selects the
//   fit: HMF_TINKER_2010 (the default) or HMF_TINKER_2008; other
//   values abort.
//
// HMF_TINKER_2008: Tinker et al. 2008 (0803.2706, Eqs. 3 and 5-8,
// Table 2 at Delta = 200 rho_mean, this file's halo definition),
//
//   f_T08(sigma) = A [ (sigma/b)^-q + 1 ] exp(-c/sigma^2),
//   A(z) = 0.186 (1+z)^-0.14,   q(z) = 1.47 (1+z)^-0.06,
//   b(z) = 2.57 (1+z)^-alpha,   log10 alpha = -(0.75/log10(200/75))^1.2,
//   c = 1.19,
//
// written with q for the paper's exponent a, to keep a for the scale
// factor; (1+z)^-x = a^x. The paper's own redshift scaling is used at
// every a, as CCL and TJPCov do; the fit was calibrated at z <= 2.5.
//
// Convention bridge: this file's f(nu) is per unit nu, with
// dn/dlnM = (rho/M) nu f(nu) dln(nu)/dlnM, while Tinker 2008 defines
// dn/dlnM = (rho/M) f_T08(sigma) dln(1/sigma)/dlnM. Since
// dln(1/sigma) = dln(nu) at fixed delta_c, the two agree exactly when
//
//   f(nu) = f_T08(delta_c/nu) / nu,
//
// which is what fnu_core returns for this model. The amplitude A is
// the paper's own: no tinker_alpha table and no bias-weighted Eq.-7
// normalization enter this option.
// ---------------------------------------------------------------------------
// tinker_alpha = alpha(aa): the amplitude of the Tinker et al. 2010
// multiplicity function that satisfies 1001.3162 Eq. 7 at the scale
// factor aa (fnu header),
//
//   alpha(aa) = 1/I(aa),   I(aa) = int_0^inf b(nu) ftilde(nu; aa) dnu,
//
// with b the linear bias of hb1nu_core (the Tinker bias by default,
// the like.halo_model[1] fit otherwise) and ftilde the Eq. 8 shape at
// alpha = 1 (fnu_shape). The bias option therefore also sets the
// amplitude of this mass function: with HALO_BIAS_SHETH_MO_TORMEN_2001,
// alpha = 0.321 at z = 0 instead of 0.368. alpha depends on aa alone,
// so it is tabulated once and read by linear interpolation.
//
// The integral, in s = ln nu (dnu = nu ds), as a trapezoid sum:
//
//   I(aa) = int b ftilde nu ds ~ sum_q bias_weight[q] ftilde(nu_q; aa)
//
// The integrand decays exponentially at both ends (nu^(1 + 2 eta) with
// 1 + 2 eta > 0 toward small nu, exp(-gamma nu^2/2) toward large nu),
// so the trapezoid rule on s = -90 .. 3.5 in steps DS = 0.1 (nu from
// 8e-40 to 33) converges far faster than its nominal h^2. Only ftilde
// depends on aa; the rest is folded into one weight per node.
//
// Map of the build:
//
//   nu_node[q]      = nu_q = e^(s_q)              (n_s trapezoid nodes)
//   bias_weight[q]  = w_q nu_q b(nu_q), w_q = DS (DS/2 at the two ends)
//
//   alpha_coarse[i] = alpha(aa_i) = 1/I(aa_i) at the coarse nodes
//                     aa_i = aa0 + i hc: n_coarse on [0.25, 1] plus PAD
//                     beyond each end (n_ext = n_coarse + 2 PAD)
//
//   spline_curv[j]  = S''(aa_j)/2 of the natural cubic spline S
//                     through the coarse alpha values
//   table[i]        = S(aa) at the n_dense dense nodes
//                     aa = 0.25 + i lim[2]
//
// The PAD nodes put the spline's S'' = 0 end condition, wrong for the
// curved alpha(aa), six intervals outside [0.25, 1], where its effect
// has died out; this is why fnu_shape is called outside [0.25, 1] and
// carries no clamp.
//
// Accuracy: alpha(aa) to 5e-8 relative over [0.25, 1].
//
// Cache invalidation:
//   rebuilt when like.halo_model[0] or [1] (the mass-function and the
//   bias fit) differ from the pair the table holds, or when
//   Ntable.random changes (the node counts Ntable.halo_hmf_n and
//   Ntable.halo_spline_pad). The cosmology does not enter (nu is the
//   integration variable).
//
// Thread safety: the first call builds the table and must run outside
// any parallel region.
//
// Parameters:
//   aa - scale factor of the Tinker evolution, max(a, 0.25), in
//        [0.25, 1)
//
// Returns:
//   alpha(aa), dimensionless; the end values for aa outside [0.25, 1]
// ---------------------------------------------------------------------------
double tinker_alpha(
    const double aa  // max(a, 0.25), in [0.25, 1)
  )
{
  if (like.halo_model[0] < 0 || like.halo_model[0] >= MAX_SIZE_ARRAYS) {
    log_fatal("tinker_alpha: halo mass-function index %d is invalid",
              like.halo_model[0]);
    exit(1);
  }
  // The table and the pair of fits it holds; NULL and {-1, -1} make
  // the first call build.
  static int key[2] = {-1, -1};  // like.halo_model[0..1] of the table
  static uint64_t ntable_key = 0; // Ntable.random of the table (sizes)
  static double* table = NULL;   // [n_dense] alpha on the dense aa grid
  static double lim[3];          // aa_min, aa_max, dense spacing
  static int n_dense = 0;             // dense lookup nodes on [0.25, 1]

  // Build block: the first call, or a change of the fits in use.
  if (NULL == table ||
      key[0] != like.halo_model[0] ||
      key[1] != like.halo_model[1] ||
      fdiff2(ntable_key, Ntable.random))
  {
    n_dense = Ntable.halo_hmf_n[NODES_DENSE][like.halo_model[0]];

    // PHYSICAL DERIVATION & LOGIC FLOW
    //   1. trapezoid in s = ln nu: bias_weight[q] = w_q nu_q b(nu_q)
    //   2. alpha_coarse[i] = 1/sum_q bias_weight[q] ftilde(nu_q; aa_i)
    //   3. natural cubic spline through alpha_coarse -> table[] on the
    //      dense aa grid (full derivation: the header above)

    // --- 1. COARSE PADDED aa NODES ---
    // aa_i = aa0 + i hc: n_coarse exact nodes on [0.25, 1] plus PAD beyond
    // each end; 0.75 below is the width of the [0.25, 1] range.
    const int n_coarse  = Ntable.halo_hmf_n[NODES_COARSE][like.halo_model[0]];
    const int PAD = Ntable.halo_spline_pad; // exact nodes beyond each end
    if (n_coarse < 2 || n_dense < 2 || PAD < 0 ||
        !(0.25 - PAD*0.75/((double) n_coarse - 1.0) > 0.0)) {
      log_fatal("invalid tinker_alpha grid: coarse=%d, dense=%d, pad=%d",
                n_coarse, n_dense, PAD);
      exit(1);
    }
    const int n_ext  = n_coarse + 2*PAD;
    const double hc  = 0.75/((double) n_coarse - 1.0);
    const double aa0 = 0.25 - PAD*hc;

    // --- 2. TRAPEZOID RULE IN s = ln nu ---
    // Nodes s_q = SMIN + q DS (n_s = 936). bias_weight[q] folds the
    // trapezoid weight w_q, the Jacobian of dnu = nu ds and the bias
    // b(nu_q) of hb1nu_core: only ftilde still depends on aa. The bias
    // fit does not evolve, so hb1nu_params_at takes any a; 1.0 is a
    // placeholder.
    const double SMIN = -90.0;  // trapezoid range in s = ln nu
    const double SMAX = 3.5;
    const double DS   = 0.1;    // trapezoid step
    const int n_s = (int) lround((SMAX - SMIN)/DS) + 1;

    double* nu_node     = (double*) malloc1d(n_s);
    double* bias_weight = (double*) malloc1d(n_s);
    const hb1nu_params bias_par = hb1nu_params_at(1.0);

    for (int q=0; q<n_s; q++) {
      nu_node[q] = exp(SMIN + q*DS);

      // trapezoid weight: DS inside the range, DS/2 at the two ends
      double wtrap = DS;
      if (0 == q || n_s - 1 == q) {
        wtrap = 0.5*DS;
      }
      bias_weight[q] = wtrap*nu_node[q]*hb1nu_core(nu_node[q], &bias_par);
    }

    // --- 3. EXACT ALPHA AT EACH COARSE NODE ---
    // alpha_coarse[i] = 1/I(aa_i), I = sum_q bias_weight[q] ftilde(nu_q)
    double* alpha_coarse = (double*) malloc1d(n_ext);
    double* spline_curv  = (double*) malloc1d(n_ext);

    const double* restrict nu_q = nu_node;
    const double* restrict bw_q = bias_weight;

    // One coarse node per iteration: each sums its n_s trapezoid terms
    // serially and writes alpha_coarse[i] only, so the table does not
    // depend on the thread count.
    #pragma omp parallel for schedule(static)
    for (int i=0; i<n_ext; i++) {
      const fnu_params shape_par = fnu_shape(aa0 + i*hc);

      double sum = 0.0;
      for (int q=0; q<n_s; q++) {
        sum += bw_q[q]*fnu_core(nu_q[q], &shape_par);
      }
      alpha_coarse[i] = 1.0/sum;
    }

    // --- 4. NATURAL CUBIC SPLINE THROUGH THE COARSE VALUES ---
    // spline_curv[j] = S''(aa_j)/2, zero at the two padding ends
    spline_coeffs_uniform(alpha_coarse, n_ext, hc, spline_curv);

    // --- 5. DENSE LOOKUP TABLE ---
    // n_dense nodes uniform on [0.25, 1], both ends included.
    if (NULL != table) {
      free(table);
    }
    table = (double*) malloc1d(n_dense);
    lim[0] = 0.25;
    lim[1] = 1.0;
    lim[2] = (lim[1] - lim[0])/((double) n_dense - 1.0);

    // table[i] = S(aa) at dense node aa = 0.25 + i lim[2], which lies
    // r coarse spacings from aa0: coarse interval j, offset t (in aa)
    // from coarse node j. The cubic on interval j, in Horner form:
    //
    //   S(aa_j + t) = y_j + t (b + t (c_j + t d)),
    //   b = (y_{j+1} - y_j)/hc - hc (c_{j+1} + 2 c_j)/3,
    //   d = (c_{j+1} - c_j)/(3 hc),
    //
    // with y = alpha_coarse and c = spline_curv. (The clamp on j is a
    // guard only: the last dense node, aa = 1, has r = (n_coarse - 1) + PAD,
    // inside the coarse range.)
    for (int i=0; i<n_dense; i++) {
      const double r = (lim[0] + i*lim[2] - aa0)/hc;

      int j = (int) r;
      if (j > n_ext - 2) {
        j = n_ext - 2;
      }

      const double dt_aa = (r - j)*hc;
      const double b = (alpha_coarse[j+1] - alpha_coarse[j])/hc
                       - hc*(spline_curv[j+1] + 2.0*spline_curv[j])/3.0;
      const double d = (spline_curv[j+1] - spline_curv[j])/(3.0*hc);
      table[i] = alpha_coarse[j] + dt_aa*(b + dt_aa*(spline_curv[j] + dt_aa*d));
    }

    free(nu_node);
    free(bias_weight);
    free(alpha_coarse);
    free(spline_curv);

    // --- 6. RECORD THE FITS THE TABLE HOLDS ---
    key[0] = like.halo_model[0];
    key[1] = like.halo_model[1];
    ntable_key = Ntable.random;
  }

  return interpol1d(table, n_dense, lim[0], lim[1], lim[2], aa);
}


double fnu(
    const double nu, // peak height delta_c/sigma_cb(M,a)
    const double a   // scale factor, 0 < a < 1 (aborts otherwise)
  )
{
  const fnu_params pars = fnu_params_at(a);
  return fnu_core(nu, &pars);
}


// ---------------------------------------------------------------------------
// Halo concentration c = r_Delta/r_s of the NFW profile, Bhattacharya et
// al. 2013 (1112.5479 Table 2, full halo sample, Delta = 200 times the
// mean density: the halo definition of this file):
//
//   c(M,a) = 9.0 nu^-0.29 D_cb(M,a)^1.15,
//   nu = delta_c/sigma_cb(M,a), D_cb = sigma_cb(M,a)/sigma_cb(M,1).
//
// The same cold variance sets both the peak height and its growth.
// This extends the massless fit consistently to scale-dependent growth;
// it is not a separate calibration of concentration with neutrinos.
//
// The fit is calibrated at z = 0-2 and group-to-cluster masses, with
// delta_c = 1.673 where this file uses 1.686 (a -0.2% shift in c). The
// halo model evaluates it over all of [limits.halo_m[RANGE_MIN],
// limits.halo_m[RANGE_MAX]] and at every z, so also in extrapolation.
//
// Parameters:
//   m         - halo mass in M_sun/h
//   a - scale factor, limits.a_min <= a <= 1
//
// Returns:
//   c, dimensionless. like.halo_model[2] selects the fit:
//   CONCENTRATION_BHATTACHARYA_2013 (the default) or
//   CONCENTRATION_DUFFY_2008; other values abort.
//
// CONCENTRATION_DUFFY_2008: Duffy et al. 2008 (0804.2486 Table 1, full
// halo sample, mean-200 row: the same Delta = 200 rho_mean definition),
//
//   c(M,a) = 10.14 (M/M_piv)^-0.081 a^1.01,   M_piv = 2e12 Msun/h,
//
// with a^1.01 = (1+z)^-1.01. A pure (M, z) fit from massless N-body
// runs at z = 0-2: no growth factor enters, so with massive neutrinos
// it has no cb extension (unlike the Bhattacharya default's D_cb^1.15).
// OneCov and TJPCov (through CCL) use exactly this relation.
// ---------------------------------------------------------------------------
double conc(
    const double m,         // halo mass in M_sun/h
    const double a          // scale factor
  )
{
  double c;
  switch(like.halo_model[2])
  {
    case CONCENTRATION_BHATTACHARYA_2013:
    {
      // Bhattacharya et al. 2013, Delta = 200 rho_{mean} (Table 2, full
      // halo sample): c = 9.0 nu^-0.29 D^1.15
      const double variance = sigma2(m, a);
      const double growth_cb = sqrt(variance/sigma2(m, 1.0));
      const double nu = delta_c/sqrt(variance);
      c = 9.0*pow(nu, -0.29)*pow(growth_cb, 1.15);
      break;
    }
    case CONCENTRATION_DUFFY_2008:
    {
      // Duffy et al. 2008, Delta = 200 rho_mean (Table 1, full sample):
      // c = 10.14 (M/2e12)^-0.081 (1+z)^-1.01, and (1+z)^-1.01 = a^1.01.
      c = 10.14*pow(m/2.0e12, -0.081)*pow(a, 1.01);
      break;
    }
    default:
    {
      log_fatal("like.halo_model[2] = %d not supported", like.halo_model[2]);
      exit(1);
    }
  }
  return c;
}


// ---------------------------------------------------------------------------
// Cached bias_norm(a): the bias-weighted multiplicity integral over the
// tabulated mass range,
//
//   bias_norm(a) = int_{nu_min(a)}^{nu_max(a)} b(nu) f(nu, a) dnu,
//   nu(M, a)     = delta_c / sigma_cb(M,a),
//
// with b the linear halo bias (hb1nu), f the multiplicity function
// (fnu), and nu_min, nu_max the cold-field peak heights of
// limits.halo_m[RANGE_MIN] and limits.halo_m[RANGE_MAX].
//
// Why a halo-model 2-halo term needs it: matter is unbiased with
// respect to itself, int b f dnu = 1 over all nu, so P_2h = I11_m^2 P_lin
// (file glossary) tends to P_lin as k -> 0.
//
// The mass integrals of this file stop at M_min, and f grows toward
// light halos. Below M_min = 1e4 M_sun/h, halos hold about 0.17 of the
// integral at z = 0 (0.28 at z = 1) for a Planck-like cosmology, so
// I11_m(k -> 0) would be ~0.83 and P_2h -> 0.68 P_lin.
//
// In the HMx prescription the missing 1 - bias_norm(a) enters the I11
// sum as halos of mass M_min; this function measures the shortfall.
// The compiled galaxy spectra p_gm and p_gg do not read it (their 2-halo
// term is Pdelta b_gal). The Python binding exposes bias_norm
// directly under its C name.
//
// At each a, the lower and upper peak heights are read from the cb
// variance at M_min and M_max. Growth is mass dependent, so these two
// endpoints cannot be obtained by dividing z=0 values by one D(a).
// Map a Gauss-Legendre rule x_q, w_q on [-1,1] to the current interval:
//
//   mid  = (nu_max + nu_min)/2,   half = (nu_max - nu_min)/2,
//   nu_q = mid + half x_q,
//   bias_norm(a) = half sum_q w_q b(nu_q) f(nu_q,a).
//
// Code map: agrid[i] is the scale factor; numin, numax, numid and
// nuhalf are these endpoints, midpoint and half-width; x[q], w[q]
// are the fixed Gauss-Legendre nodes and weights. Only the interval
// changes with a; the same quadrature rule is reused for every row.
//
// Cache invalidation:
//   the a grid and the Gauss-Legendre nodes: rebuilt when Ntable.random
//     changes
//   table refill: cosmology.random (cache[0]) or Ntable.random (cache[1])
//
// Parameters:
//   a - scale factor
//
// Returns:
//   bias_norm(a), dimensionless, linearly interpolated in a from the
//   table; constant outside [limits.a_min, 0.9999999]
// ---------------------------------------------------------------------------
double bias_norm(
    const double a  // scale factor
  )
{
  // The halo fit choices have no random stamp, so compare their values.
  static int cached_hm[4] = {-1, -1, -1, -1};
  static uint64_t cache[MAX_SIZE_ARRAYS]; // [0] cosmology, [1] Ntable tag
  static double* table = NULL;     // [N_a] bias_norm on the a grid
  static double* agrid = NULL;     // [N_a] the a nodes
  static double lim[3];            // a_min, 0.9999999, spacing in a
  static int n_gauss = 0;          // number of Gauss-Legendre nodes
  static double* gl_node = NULL;   // [n_gauss] nodes x_q on [-1, 1]
  static double* gl_weight = NULL; // [n_gauss] weights w_q on [-1, 1]
  const int rebuilt = (NULL == table || fdiff2(cache[1], Ntable.random));

  // --- 1. NTABLE REBUILD: THE a GRID AND THE GAUSS-LEGENDRE RULE ---
  if (rebuilt) {
    // a_i = a_min + i da, both ends included; the top stays below 1
    // because fnu_params_at needs 0 < a < 1
    if (NULL != table) {
      free(table);
    }
    if (NULL != agrid) {
      free(agrid);
    }
    table = (double*) malloc1d(Ntable.N_a);
    agrid = (double*) malloc1d(Ntable.N_a);
    lim[0] = limits.a_min;
    lim[1] = 0.9999999;  // just below 1: fnu_params_at aborts at a = 1
    lim[2] = (lim[1] - lim[0]) / ((double) Ntable.N_a - 1.0);
    for (int i=0; i<Ntable.N_a; i++) {
      agrid[i] = lim[0] + i*lim[2];
    }

    // x_q, w_q on [-1, 1]; the refill maps them onto [nu_min, nu_max].
    // The node count grows with the accuracy switch.
    if (NULL != gl_node) {
      free(gl_node);
      free(gl_weight);
    }
    const int level = abs(Ntable.high_def_integration);
    if (0 == level) {
      n_gauss = 128;
    } else if (1 == level) {
      n_gauss = 256;
    } else {
      n_gauss = 512;
    }
    gl_node   = (double*) malloc1d(n_gauss);
    gl_weight = (double*) malloc1d(n_gauss);
    gsl_integration_glfixed_table* gauss_table =
        malloc_gslint_glfixed(n_gauss);
    for (int q=0; q<n_gauss; q++) {
      gsl_integration_glfixed_point(-1.0, 1.0, q,
                                    &gl_node[q], &gl_weight[q], gauss_table);
    }
    gsl_integration_glfixed_table_free(gauss_table);
  }

  // --- 2. TABLE REFILL: THE QUADRATURE AT EVERY a NODE ---
  if (rebuilt || fdiff2(cache[0], cosmology.random) ||
      fdiff2(cache[1], Ntable.random) ||
      0 != memcmp(cached_hm, like.halo_model, sizeof cached_hm)) {
    // Warm both lazy tables before the row loop. The nu bounds depend
    // on a because neutrino growth depends on halo mass.
    (void) fnu(1.0, agrid[0]);
    (void) sigma2(limits.halo_m[RANGE_MIN], agrid[0]);

    const double* restrict x = gl_node;
    const double* restrict gl_w = gl_weight;
    const int n = n_gauss;

    // One a row per iteration: each maps the shared Gauss-Legendre rule
    // onto its own [nu_min, nu_max] and writes table[i] only, so the
    // table does not depend on the thread count.
    #pragma omp parallel for schedule(static)
    for (int i=0; i<Ntable.N_a; i++) {
      // Peak-height endpoints and nu-independent coefficients at a_i
      const double numin =
          delta_c/sqrt(sigma2(limits.halo_m[RANGE_MIN], agrid[i]));
      const double numax =
          delta_c/sqrt(sigma2(limits.halo_m[RANGE_MAX], agrid[i]));
      const double numid = 0.5*(numax+numin);
      const double nuhalf = 0.5*(numax-numin);
      const hb1nu_params bias_par = hb1nu_params_at(agrid[i]);
      const fnu_params fnu_par = fnu_params_at(agrid[i]);

      // sum_q w_q b(nu_q) f(nu_q, a_i),   nu_q = numid + nuhalf x_q
      double sum = 0.0;
      for (int q=0; q<n; q++) {
        const double nu = numid + nuhalf*x[q];
        sum += gl_w[q]*hb1nu_core(nu, &bias_par)*fnu_core(nu, &fnu_par);
      }

      // bias_norm(a_i): multiply by nuhalf because dnu = nuhalf dx
      table[i] = sum*nuhalf;
    }
    cache[0] = cosmology.random;
    cache[1] = Ntable.random;
    memcpy(cached_hm, like.halo_model, sizeof cached_hm);
  }

  return interpol1d(table, Ntable.N_a, lim[0], lim[1], lim[2], a);
}


// ---------------------------------------------------------------------------
// Logarithmic slope d ln nu/d ln M of the peak height: the Jacobian that
// turns f(nu) dnu into dn/dlnM (section banner).
//
// dln nu/dlnM = -dln sigma_cb/dlnM at fixed a. The FFTLog derivative
// kernel supplies this slope on the same (a, lnM) grid as sigma2;
// finite differencing the interpolated variance would add grid noise.
//
// Cache invalidation:
//   follows the variance tables of cosmo3D.c (cosmology.random and
//   Ntable.random).
// ---------------------------------------------------------------------------
double dlognudlogm(
    const double M, // halo mass in M_sun/h
    const double a  // scale factor
  )
{
  return -dlnsigma_dlnm_field(M, a, HALO_FIELD_CB);
}



// ============================================================================
// [SECTION] HALO PROFILES
// ============================================================================
//
// A profile enters the halo model through its Fourier transform. For
// the matter it is normalized by the halo mass,
//
//   u(k|M) = int_0^{r_Delta} 4 pi r^2 [sin(kr)/(kr)] rho(r|M) dr / M
//
// (astro-ph/0206508 Eq. 80), so u -> 1 as k -> 0 (on scales much larger
// than the halo it is a point mass) and u falls off once k r_s ~ 1 (the
// halo is resolved). Truncating the profile at r_Delta makes its mass
// exactly the M of the mass function.


// ---------------------------------------------------------------------------
// The NFW transform table (halo_profile.h owns the machinery): nfw_ is
// the one shared descriptor of the ordinary halo and IA code, holding
// f(t) and G(t) = g(t) + ln t at Ntable.halo_nfw_n nodes uniform in
// ln t, plus the Hermite slope rows of the IA reader (built in the
// ia_tables rebuild in halo_model/halo_ia.c). u_nfw_c, the spectrum table
// builders and the IA kernel read it through the halo_profile.h readers
// (nfw_um, nfw_um4, nfw_fg_read).
// ---------------------------------------------------------------------------
nfw_profile nfw_ = {0};


void nfw_table(void)
{
  // The NFW node count is also compared directly: changing it must
  // rebuild the allocated rows even if Ntable.random stays the same.
  // The build is not thread-safe (halo_profile.h); the first call is
  // halo_warmup's, single-threaded.
  if (NULL == nfw_.tab ||
      fdiff2(nfw_.cache, Ntable.random) ||
      nfw_.n_nodes != Ntable.halo_nfw_n) {
    nfw_profile_prepare(&nfw_, Ntable.halo_nfw_n, Ntable.random);
  }
}


// ---------------------------------------------------------------------------
// Normalized Fourier transform u(k|M) of the NFW profile truncated at
// r_Delta (astro-ph/0206508 Eq. 81).
//
// The NFW profile (astro-ph/9611107) rho(r) = rho_s/[(r/r_s)(1 + r/r_s)^2],
// r_s = r_Delta/c, holds M = 4 pi rho_s r_s^3 m(c) inside r_Delta, with
// m(c) = ln(1+c) - c/(1+c) (astro-ph/0206508 Eq. 76). With
//
//   r_Delta = (3M/(4 pi Delta rho_m))^(1/3)   (comoving, c/H0)
//   x       = k r_Delta/c = k r_s,   xu = (1 + c) x
//
// Eq. 81 reads
//
//   u = { sin x [Si(xu) - Si(x)] - sin(c x)/xu
//         + cos x [Ci(xu) - Ci(x)] } / m(c)
//
// with Si, Ci the sine and cosine integrals. At k -> 0 the three terms
// tend to 0, -c/(1+c) and ln(1+c), so u -> 1. r_Delta and k are
// comoving (rho_m = rho_crit Omega_m): the scale factor never enters.
//
// Si, Ci oscillate. Abramowitz & Stegun 5.2.6-5.2.7 split them into the
// explicit sin t, cos t and two smooth functions f, g (nfw_ header):
//
//   Si(t) = pi/2 - f(t) cos t - g(t) sin t,   Ci(t) = f(t) sin t - g(t) cos t
//
// In Eq. 81 the sin x, cos x factors then collapse (xu - x = c x); with
// cos(c x) = 1 - 2 sin^2(c x/2) (no cancellation at small c x), exactly
//
//   u m(c) = [g(x) - g(xu)] + 2 g(xu) sin^2(c x/2) + [f(xu) - 1/xu] sin(c x)
//
// Code map: nfw_um reads f, g from the nfw_ table (as f and G = g + ln t,
// linear in ln t) and assembles u m(c); this function supplies r_Delta,
// x, ln x, ln(1 + c) and divides by m(c). Accurate to 6e-7 relative for
// c in [0.05, 100].
//
// Cache invalidation:
//   f, G depend on no parameter: built on the first call, rebuilt when
//   Ntable.random or Ntable.halo_nfw_n changes (nfw_table).
//   The build is not thread-safe: the first call is halo_warmup's
//   nfw_table(), single-threaded.
//
// Parameters:
//   c - concentration r_Delta/r_s, c > 0 (m(0) = 0)
//   k - wavenumber in (c/H0)^-1, k > 0
//   m - halo mass in M_sun/h
//   a - scale factor (unused)
//
// Returns:
//   u(k|M), dimensionless; 1 at k -> 0
// ---------------------------------------------------------------------------
double u_nfw_c(
    const double c, // concentration r_Delta/r_s
    const double k, // wavenumber in (c/H0)^-1
    const double m, // halo mass in M_sun/h
    const double a  // scale factor (unused: r_Delta and k are comoving)
  )
{
  nfw_table();

  // r_Delta = (3M/(4 pi Delta rho_m))^(1/3),  x = k r_s = k r_Delta/c
  const double rho_delta = Delta * cosmology.rho_crit * cosmology.Omega_m;
  const double r_delta   = pow(3./(4.0*M_PI)*(m/rho_delta), 1./3.);
  const double x         = k * r_delta / c;

  const double ln1c = log1p(c); // ln(1 + c)
  const double lnx  = log(x);   // ln x

  // u m(c) / m(c)
  return nfw_um(&nfw_, c, x, lnx, ln1c)/(ln1c - c/(1.0 + c));
}


// ============================================================================
// [SECTION] GALAXY PROFILES
// ============================================================================
//
// The halo occupation distribution (HOD) gives the mean number of
// galaxies of lens bin ni in a halo of mass M: one central galaxy at the
// halo center plus satellites that follow a scaled NFW profile (Zehavi
// et al. 2011, 1005.2413 Eq. 7; Coupon et al. 2012, 1107.0616
// sec. 4.1):
//
//   <N|M>  = f_c N_c(M) + N_s(M)
//   N_c(M) = (1/2) [1 + erf((log10 M - log10 M_min)/sigma_lgM)]
//   N_s(M) = N_c(M) [(M - M_0)/M_1]^alpha
//
// The six parameters per bin, nuisance.hod[ni][0..5]:
//
//   [0] = log10 M_min  mass at which half the halos host a central
//   [1] = sigma_lgM    width of that step in log10 M
//   [2] = log10 M_1    mass scale of the satellite power law (M_1' in
//                      1005.2413)
//   [3] = log10 M_0    satellite cutoff mass
//   [4] = alpha        satellite power-law slope
//   [5] = f_c          fraction of centrals in the sample (0 = unset,
//                      read as 1 by HOD_fc)
//
// Masses are in M_sun/h in this file's halo definition (Delta = 200
// times the mean density); HOD fits quoted for another halo definition
// (the virial masses of 1107.0616, for example) carry that difference.


// ---------------------------------------------------------------------------
// Mean number of central galaxies of lens bin ni in a halo of mass M
// (1005.2413 Eq. 7, central factor):
//
//   N_c(M) = (1/2) [1 + erf((log10 M - log10 M_min)/sigma_lgM)]
//
// A smoothed step: N_c = 1/2 at M = M_min, and sigma_lgM is the scatter
// between galaxy luminosity and halo mass, seen as a width in log10 M
// (the erf argument has no sqrt(2)). In the code (GALAXY PROFILES
// banner), nuisance.hod[ni][0] = log10 M_min and [1] = sigma_lgM.
//
// Parameters:
//   m  - halo mass in M_sun/h
//   a  - scale factor, 0 < a < 1 (checked; the HOD does not evolve)
//   ni - lens bin, 0 <= ni < redshift.clustering_nbin
//
// Returns:
//   N_c in [0, 1]. Aborts when log10 M_min lies outside [10, 16], the
//   sign that the bin's HOD is not set.
// ---------------------------------------------------------------------------
double HOD_nc(
    const double m, // halo mass in M_sun/h
    const double a, // scale factor, 0 < a < 1 (checked; HOD is z-free)
    const int ni    // lens bin, 0 <= ni < redshift.clustering_nbin
  )
{
  if (!(a > 0) || !(a < 1)) {
    log_fatal("a>0 and a<1 not true");
    exit(1);
  }
  if (ni < 0 || ni > redshift.clustering_nbin - 1) {
    log_fatal("error in selecting bin number ni = %d", ni);
    exit(1);
  }

  // log10 M_min outside this range flags a bin whose HOD was never set
  const double lgm_min_lo = 10.0;
  const double lgm_min_hi = 16.0;
  if (nuisance.hod[ni][0] < lgm_min_lo ||
      nuisance.hod[ni][0] > lgm_min_hi) {
    log_fatal("HOD parameters in redshift bin %d not set", ni);
    exit(1);
  }

  // erf argument x = (log10 M - log10 M_min)/sigma_lgM
  const double x = (log10(m) - nuisance.hod[ni][0])/nuisance.hod[ni][1];

  gsl_sf_result erf_result;
  {
    int status = gsl_sf_erf_e(x, &erf_result);
    if (status) {
      log_fatal(gsl_strerror(status));
      exit(1);
    }
  }

  return 0.5*(1.0 + erf_result.val); // N_c = (1 + erf x)/2
}


// ---------------------------------------------------------------------------
// Mean number of satellite galaxies of lens bin ni in a halo of mass M
// (1005.2413 Eq. 7; 1107.0616 sec. 4.1):
//
//   N_s(M) = N_c(M) [(M - M_0)/M_1]^alpha
//
// The factor N_c makes satellites need a central: a halo too light to
// host a central hosts no satellites either.
//
// Above M_0 the count grows as a power law of slope alpha, and M_1 sets
// its amplitude (N_s ~ 1 at M = M_1 when M_0 and M_min are well below
// M_1). In the code (GALAXY PROFILES banner), nuisance.hod[ni][2] =
// log10 M_1, [3] = log10 M_0 and [4] = alpha.
//
// M <= M_0 returns 1e-15 (the power law has no real value there for
// non-integer alpha), and so does an N_s that underflows to 0: N_s
// stays strictly positive, and the floor is negligible in every
// integral.
//
// Parameters:
//   m  - halo mass in M_sun/h
//   a  - scale factor (passed on to HOD_nc)
//   ni - lens bin, 0 <= ni < redshift.clustering_nbin
//
// Returns:
//   N_s(M) >= 1e-15
// ---------------------------------------------------------------------------
double HOD_ns(
    const double m, // halo mass in M_sun/h
    const double a, // scale factor (passed on to HOD_nc)
    const int ni    // lens bin, 0 <= ni < redshift.clustering_nbin
  )
{
  if (ni < 0 || ni > redshift.clustering_nbin - 1) {
    log_fatal("error in selecting bin number ni = %d", ni);
    exit(1);
  }

  // floor keeping N_s strictly positive (negligible in every integral)
  const double n_sat_floor = 1.e-15;

  const double m0 = pow(10., nuisance.hod[ni][3]); // M_0
  if (!(m > m0)) {
    return n_sat_floor; // no satellites at or below M_0
  }

  const double x = (m - m0)/pow(10., nuisance.hod[ni][2]); // (M - M_0)/M_1

  // N_s = N_c(M) x^alpha, floored at n_sat_floor if it underflows to 0
  const double n_sat = HOD_nc(m, a, ni)*pow(x, nuisance.hod[ni][4]);
  if (n_sat > 0) {
    return n_sat;
  }
  return n_sat_floor;
}


// ---------------------------------------------------------------------------
// Central fraction f_c of lens bin ni: of the halos that host a central
// above the threshold, the fraction whose central belongs to the sample
// (a completeness factor on centrals only, beyond the five-parameter
// form of 1005.2413). It multiplies N_c in the occupation,
// <N|M> = f_c N_c + N_s, and in the central-satellite pair count
// 2 f_c N_c N_s of the 1-halo term; satellites do not carry it.
//
// Parameters:
//   ni - lens bin, 0 <= ni < redshift.clustering_nbin
//
// Returns:
//   nuisance.hod[ni][5] = f_c, or 1.0 when that slot is 0 (unset)
// ---------------------------------------------------------------------------
double HOD_fc(
    const int ni  // lens bin, 0 <= ni < redshift.clustering_nbin
  )
{
  if (ni < 0 || ni > redshift.clustering_nbin - 1) {
    log_fatal("error in selecting bin number ni = %d", ni);
    exit(1);
  }

  // slot [5] left at 0 means unset: read it as f_c = 1
  const double f_c = nuisance.hod[ni][5];
  if (0.0 != f_c) {
    return f_c;
  }
  return 1.0;
}



// ============================================================================
// [SECTION] HALO MODEL ROUTINES
// ============================================================================


// ---------------------------------------------------------------------------
// Tables of ngal and bgal, built and refilled by hod_tables (its header
// maps each array to the integrals); zero at program start, so the
// first call builds everything.
// ---------------------------------------------------------------------------
static struct {
  uint64_t cache[MAX_SIZE_ARRAYS]; // [0] cosmology, [1] Ntable, [2] HOD,
                                   //   [3] clustering n(z), [4] lens
                                   //   photo-z, [5] source n(z) (the a
                                   //   grid) tags
  int nbin;                 // lens bins of the allocation
  int n_nodes;              // Gauss-Legendre mass nodes per lens bin
  double lim[3];            // a grid: min, max, step
  double*** tab;            // [2][nbin][N_a] ngal(a_j) (0), bgal(a_j) (1)
  double*** node_data;      // [2][nbin][n_nodes] per mass node q:
                            //   M_q (0), P_q (1), see hod_tables header
  double** gauss_legendre;  // [2][n_nodes] Gauss-Legendre nodes x_q (0)
                            //   and weights w_q (1) on [-1, 1]
  double* a_nodes;          // [N_a] scale factors of the variance reads
  hb1nu_params* bias_pars;  // [N_a] Tinker bias b(nu) parameters at a_j
  fnu_params* mult_pars;    // [N_a] Tinker multiplicity f(nu) parameters
                            //   at a_j
} hod_ = {0};


// ---------------------------------------------------------------------------
// Fills hod_: number density and mean halo bias of the galaxies of every
// lens bin on one grid in a, read by ngal and bgal:
//
//   ngal(a) = int dlnM (dn/dlnM) <N|M>                       (c/H0)^-3
//   bgal(a) = int dlnM (dn/dlnM) <N|M> b(nu) / ngal(a)
//
//   dn/dlnM = (rho_cb/M) nu f(nu) dln nu/dln M    halo mass function
//   nu      = delta_c/sigma_cb(M,a)            peak height
//   <N|M>   = f_c N_c(M) + N_s(M)                HOD occupation
//   b(nu)                                        linear halo bias
//
// f is the Tinker multiplicity function (fnu), b the halo bias (hb1nu),
// <N|M> the occupation of the GALAXY PROFILES banner (HOD_fc, HOD_nc,
// HOD_ns); the POWER SPECTRA banner explains dn/dlnM.
//
// Quadrature: Gauss-Legendre in ln M (the node count follows an
// Ntable.high_def_integration ladder, set in the rebuild block) over
// [ln 10^(lg M_min - 2), ln limits.halo_m[RANGE_MAX]] of each bin (N_c is an
// erf tail below). Nodes x_q and weights w_q on [-1, 1] map to
// ln M_q = mid + half_width x_q with weight half_width w_q.
//
// The variance, its mass slope, f and b depend on a. The occupation
// and quadrature weight are independent of a and are stored per mass
// node; the remaining factors are evaluated in each a row.
//
// Mapping these factors to the arrays of hod_:
//
//   gauss_legendre[0][q], [1][q]  x_q, w_q
//   node_data[0][b][q]    M_q, the quadrature mass
//   node_data[1][b][q]    P_q = half_width w_q (rho_cb/M_q)
//                           <N|M_q>
//
//   a_nodes[j], mult_pars[j], bias_pars[j]
//                         a_j, fit parameters of f and b at a_j
//
//   tab[0][b][j]          ngal(a_j) = sum_q P_q dlnnu/dlnM nu f(nu),
//                         with nu = delta_c/sigma_cb(M_q,a_j)
//   tab[1][b][j]          bgal(a_j) = sum_q P_q dlnnu/dlnM nu f(nu) b(nu)
//                                     / ngal(a_j)
//
// Thus P_q (dlnnu/dlnM) nu f(nu) equals the quadrature weight times
// (dn/dlnM) <N|M> at mass node q.
//
// The a grid: Ntable.N_a nodes uniform in a over [1/(1 + z_max),
// 1/(1 + z_min)] of the clustering n(z), all bins, widened to every lens
// bin's [amin_lens, amax_lens] when one reaches past it (the refill
// explains why), and capped at a = 0.9999999 because fnu_params_at needs
// a < 1. ngal and bgal return 0 outside it and interpolate linearly
// inside, accurate to about 1e-5 (the quadrature itself is converged
// below 1e-6).
//
// Aborts: HOD_nc, on a lens bin whose HOD is not set; the tables cover
// all bins at once.
//
// Cache invalidation:
//   rebuild (sizes, GL nodes, every allocation): Ntable.random,
//     redshift.random_clustering, or a changed lens-bin count
//   refill (and the a grid): any rebuild, cosmology.random,
//     nuisance.random_galaxy_bias, nuisance.random_photoz_clustering or
//     redshift.random_shear (amax_lens reads the source n(z)'s lower
//     edge when magnification bias is on)
// ---------------------------------------------------------------------------
static void hod_tables(void)
{
  static int cached_hm[4] = {-1, -1, -1, -1};
  const int rebuilt = (NULL == hod_.tab ||
                       hod_.nbin != redshift.clustering_nbin ||
                       fdiff2(hod_.cache[1], Ntable.random) ||
                       fdiff2(hod_.cache[3], redshift.random_clustering));
  // --- 1. ALLOCATION ---
  // Rebuild: sizes, allocations and the GL nodes x_q, w_q (first call,
  // or Ntable or the clustering n(z) changed). The a grid is built in
  // the refill block below, as the header says.
  if (rebuilt)
  {
    if (NULL != hod_.tab) {
      free(hod_.tab);
      free(hod_.node_data);
      free(hod_.gauss_legendre);
      free(hod_.a_nodes);
      free(hod_.bias_pars);
      free(hod_.mult_pars);
    }

    // Sizes: lens bins, and the mass-node count of the quadrature
    // ladder (n_nodes follows Ntable.high_def_integration, header).
    const int accuracy = abs(Ntable.high_def_integration);
    hod_.nbin = redshift.clustering_nbin;
    if (0 == accuracy) {
      hod_.n_nodes = 128;
    }
    else if (1 == accuracy) {
      hod_.n_nodes = 256;
    }
    else if (2 == accuracy) {
      hod_.n_nodes = 512;
    }
    else {
      hod_.n_nodes = 1024;
    }

    hod_.tab            = (double***) malloc3d(2, hod_.nbin, Ntable.N_a);
    hod_.node_data      = (double***) malloc3d(2, hod_.nbin, hod_.n_nodes);
    hod_.gauss_legendre = (double**) malloc2d(2, hod_.n_nodes);
    hod_.a_nodes         = (double*) malloc1d(Ntable.N_a);
    hod_.bias_pars      = (hb1nu_params*)
                          malloc(sizeof(hb1nu_params)*Ntable.N_a);
    hod_.mult_pars      = (fnu_params*)
                          malloc(sizeof(fnu_params)*Ntable.N_a);
    if (NULL == hod_.bias_pars || NULL == hod_.mult_pars) {
      log_fatal("hod_tables parameter allocation failed");
      exit(1);
    }

    // x_q, w_q on [-1, 1]; the refill maps them onto each bin's ln M range.
    gsl_integration_glfixed_table* gauss_table =
        malloc_gslint_glfixed(hod_.n_nodes);
    for (int q=0; q<hod_.n_nodes; q++) {
      gsl_integration_glfixed_point(-1.0, 1.0, q,
                                    &hod_.gauss_legendre[0][q],
                                    &hod_.gauss_legendre[1][q], gauss_table);
    }
    gsl_integration_glfixed_table_free(gauss_table);
  }

  // Refill: cosmology, Ntable, the HOD, the clustering n(z), the lens
  // photo-z or the source n(z) changed. The source n(z) enters through
  // the a grid only: with magnification bias on, amax_lens
  // (redshift_spline.c) is the source edge 1/(1 + max(shear zmin_all,
  // 0.001)), so a new source n(z) moves the range p_gm and p_gg read
  // ngal and bgal on. The source photo-z shifts do not enter (amin_lens
  // and amax_lens never read them).
  if (rebuilt || fdiff2(hod_.cache[0], cosmology.random) ||
      fdiff2(hod_.cache[1], Ntable.random) ||
      fdiff2(hod_.cache[2], nuisance.random_galaxy_bias) ||
      fdiff2(hod_.cache[3], redshift.random_clustering) ||
      fdiff2(hod_.cache[4], nuisance.random_photoz_clustering) ||
      fdiff2(hod_.cache[5], redshift.random_shear) ||
      0 != memcmp(cached_hm, like.halo_model, sizeof cached_hm))
  {
    // The a grid: min, max, step. It must cover every a at which p_gm and
    // p_gg read ngal and bgal, i.e. every lens bin's [amin_lens, amax_lens]
    // (the rows of their per-bin grids).
    //
    // Outside the grid ngal and bgal are 0, the row's
    // P = bgal P_delta + GM02/ngal is GM02/0 = inf, and W_gal p_gm
    // (cosmo2D.c) is 0 x inf = NaN in every gammat and w entry.
    //
    // Two effects move the lens ranges (redshift_spline.c) past the
    // clustering table's [1/(1 + zmax_all), 1/(1 + zmin_all)]:
    //   - magnification bias (gbmag != 0) widens amax_lens to the source
    //     edge 1/(1 + max(shear zmin_all, 0.001)). DES Y3: the lens n(z)
    //     starts at z = 0.005 and the source n(z) at z = 0, so every
    //     bin's range ends at a = 1/1.001 = 0.999, past 1/1.005 = 0.995;
    //   - the lens photo-z shift and stretch move both ends: a bin whose
    //     n(z) reaches the table's top extends past 1/(1 + zmax_all) once
    //     its stretch or its 2|shift| padding exceeds the last z step.
    //     desy1xplanck MagLim: every bin reaches z = 1.58, zmax_all =
    //     1.59, and bins 1 and 4 (stretch 1.31 and 1.08) start at
    //     a = 0.333 and 0.379, below 1/2.59 = 0.386.
    //
    // So the grid is the union of the table's range and every bin's.
    // When no bin reaches past the table, the grid is exactly the
    // table's range.
    //
    // When a bin extends the top, the top gets a 1e-12 relative margin:
    // the last row amin + (na - 1) step of p_gm and p_gg can round a few
    // ulps past amax_lens (the first row is amin exactly, so the bottom
    // needs none).
    // Refresh the range of the current histogram reconstruction before
    // reading it, including after a direct change to Ntable.
    (void) nz_lens_photoz(0.0, 0);
    const double a_table_min =
        1.0/(redshift.clustering_zdist_zall[RANGE_MAX] + 1.0);
    const double a_table_max =
        1.0/(redshift.clustering_zdist_zall[RANGE_MIN] + 1.0);
    double a_lower = a_table_min;
    double a_upper = a_table_max;
    for (int l=0; l<redshift.clustering_nbin; l++) {
      a_lower = fmin(a_lower, amin_lens(l));
      a_upper = fmax(a_upper, amax_lens(l));
    }
    if (a_upper > a_table_max) {
      a_upper *= 1.0 + 1.e-12; // rounding margin (see above)
    }
    // With a histogram edge at z = 0 the raw endpoint is a = 1.
    // fnu_params_at requires a < 1, even after rounding the last node.
    // The lens kernels stop at z >= 0.001, well inside this limit.
    if (a_upper >= 1.0) {
      a_upper = 0.9999999;
    }
    hod_.lim[0] = a_lower;
    hod_.lim[1] = a_upper;
    hod_.lim[2] = (hod_.lim[1] - hod_.lim[0])/((double) Ntable.N_a - 1.0);

    const int nbin    = hod_.nbin;
    const int n_a     = Ntable.N_a;
    const int n_nodes = hod_.n_nodes;

    // cold matter density of the mass function (POWER SPECTRA banner)
    const double rho_hmf = cosmology.rho_crit * omega_halo_field();

    (void) sigma2(limits.halo_m[RANGE_MIN], hod_.lim[0]);

    // --- 2. PER-REFILL PRECOMPUTATION ---
    // P_q = half_width w_q (rho_cb/M_q) <N|M_q>: the factors that
    // do not evolve with a. The peak height and dlnnu/dlnM are read
    // later at each (M_q,a). The HOD itself does not evolve; hod_.lim[0]
    // supplies an a inside the allowed range for HOD_nc's range check.
    for (int b=0; b<nbin; b++) {
      // lower bound 2 dex below the HOD lg M_min (N_c is an erf tail)
      const double lnMmin = log(10.0)*(nuisance.hod[b][0] - 2.);
      const double lnMmax = log(limits.halo_m[RANGE_MAX]);

      // GL map onto [lnMmin, lnMmax]: ln M_q = mid + half_width x_q
      const double half_width = 0.5*(lnMmax - lnMmin);
      const double mid        = 0.5*(lnMmax + lnMmin);

      const double fc = HOD_fc(b); // f_c of <N|M> = f_c N_c + N_s

      for (int q=0; q<n_nodes; q++) {
        const double lnM = mid + half_width*hod_.gauss_legendre[0][q];
        const double m   = exp(lnM);

        // <N|M_q>, the mean HOD occupation of a halo of mass M_q
        const double occupation = fc*HOD_nc(m, hod_.lim[0], b) +
                                  HOD_ns(m, hod_.lim[0], b);

        hod_.node_data[0][b][q] = m; // mass, read at every a node
        hod_.node_data[1][b][q] = half_width*hod_.gauss_legendre[1][q]
                                  // a-independent weight
                                  *(rho_hmf/m)*occupation;
      }
    }

    // The scale factors and the fit parameters of f and b at each node.
    // Serial: fnu_params_at builds its normalization table here.
    for (int j=0; j<n_a; j++) {
      const double a = hod_.lim[0] + j*hod_.lim[2];
      hod_.a_nodes[j]    = a; // the variance is evaluated at this scale factor
      hod_.bias_pars[j] = hb1nu_params_at(a);
      hod_.mult_pars[j] = fnu_params_at(a);
    }

    // --- 3. TABLE FILL: THE (BIN, a) OPENMP LOOP ---
    // PHYSICAL DERIVATION & LOGIC FLOW
    //   1. nu = delta_c/sigma_cb(M_q,a_j)    peak height at mass node q
    //   2. P_q dlnnu/dlnM nu f(nu) = half_width w_q (dn/dlnM) <N|M_q>
    //   3. ngal(a_j) = sum_q P_q dlnnu/dlnM nu f(nu)
    //                = int dlnM (dn/dlnM) <N|M>
    //   4. bgal(a_j) = sum_q P_q dlnnu/dlnM nu f(nu) b(nu) / ngal(a_j)
    //                = (1/ngal) int dlnM (dn/dlnM) b(nu) <N|M>
    //
    // collapse(2) spreads the nbin x n_a (bin, a) pairs over the threads.
    // Each pair sums its n_nodes mass nodes serially and writes
    // tab[0][b][j] and tab[1][b][j] only, so the tables do not depend on
    // the thread count.
    #pragma omp parallel for collapse(2) schedule(static)
    for (int b=0; b<nbin; b++) {
      for (int j=0; j<n_a; j++) {
        const double* restrict mass = hod_.node_data[0][b]; // M_q
        const double* restrict mass_weight  = hod_.node_data[1][b]; // P_q

        const double a               = hod_.a_nodes[j];
        const hb1nu_params* tinker_b = &hod_.bias_pars[j];
        const fnu_params* tinker_f   = &hod_.mult_pars[j];

        double n_gal  = 0.0; // sum_q P_q dlnnu/dlnM nu f(nu)       -> ngal(a_j)
        // sum_q P_q dlnnu/dlnM nu f(nu) b(nu) -> bgal x ngal
        double bn_gal = 0.0;

        for (int q=0; q<n_nodes; q++) {
          const double nu = delta_c/sqrt(sigma2(mass[q], a));
          // dn_gal = half_width w_q (dn/dlnM) <N|M>: node q's share
          const double dn_gal = mass_weight[q]*dlognudlogm(mass[q], a)
              *fnu_core(nu, tinker_f)*nu;
          n_gal  += dn_gal;
          bn_gal += dn_gal*hb1nu_core(nu, tinker_b); // times b(nu)
        }

        hod_.tab[0][b][j] = n_gal;        // ngal(a_j)
        hod_.tab[1][b][j] = bn_gal/n_gal; // bgal(a_j)
      }
    }

    // --- 4. CACHE TAGS: THE INPUTS THE TABLES NOW HOLD ---
    hod_.cache[0] = cosmology.random;
    hod_.cache[1] = Ntable.random;
    hod_.cache[2] = nuisance.random_galaxy_bias;
    hod_.cache[3] = redshift.random_clustering;
    hod_.cache[4] = nuisance.random_photoz_clustering;
    hod_.cache[5] = redshift.random_shear;
    memcpy(cached_hm, like.halo_model, sizeof cached_hm);
  }
}


// ---------------------------------------------------------------------------
// Comoving number density of the galaxies of lens bin ni at scale factor
// a: the halo mass function times the mean HOD occupation, summed over
// halo mass,
//
//   ngal(a) = int dlnM (dn/dlnM) [f_c N_c(M) + N_s(M)],
//
// tabulated by hod_tables (its header) and interpolated linearly on its
// a grid; 0 outside that grid ([1/(1 + z_max), 1/(1 + z_min)] of the
// clustering n(z), widened to every lens bin's [amin_lens, amax_lens]
// and capped below a = 1).
//
// Cache invalidation (hod_tables, its header):
//   rebuild: Ntable.random, redshift.random_clustering
//   refill: those two, cosmology.random, nuisance.random_galaxy_bias,
//     nuisance.random_photoz_clustering, redshift.random_shear
//
// Returns:
//   ngal in (c/H0)^-3; 0 outside the a grid
// ---------------------------------------------------------------------------
double ngal(
    const int ni,   // galaxy redshift bin
    const double a  // scale factor, 0 < a <= 1
  )
{
  if (!isfinite(a) || !(a > 0.0 && a <= 1.0)) {
    log_fatal("invalid scale factor a = %g", a);
    exit(1);
  }
  if (ni < 0 || ni > redshift.clustering_nbin - 1) {
    log_fatal("error in selecting bin number ni = %d", ni);
    exit(1);
  }

  hod_tables();

  // 0 outside the a grid of hod_ (header); linear in a inside
  if ((a < hod_.lim[0]) || (a > hod_.lim[1])) {
    return 0.0;
  }

  return interpol1d(hod_.tab[0][ni], Ntable.N_a, hod_.lim[0], hod_.lim[1],
                    hod_.lim[2], a);
}


// ---------------------------------------------------------------------------
// Mean halo bias of the galaxies of lens bin ni at scale factor a: the
// halo bias b(nu) (hb1nu) of the host halos, weighted by how many galaxies
// each halo mass contributes,
//
//   bgal(a) = int dlnM (dn/dlnM) [f_c N_c(M) + N_s(M)] b(nu) / ngal(a),
//
// tabulated by hod_tables (its header) and interpolated linearly on its
// a grid; 0 outside that grid (ngal's header). The large-scale galaxy
// bias of p_gm and p_gg.
//
// Cache invalidation:
//   the hod_ tables of ngal, so the same keys (ngal's header)
//
// Returns:
//   bgal, dimensionless; 0 outside the a grid
// ---------------------------------------------------------------------------
double bgal(
    const int ni,   // galaxy redshift bin
    const double a  // scale factor, 0 < a <= 1
  )
{
  if (!isfinite(a) || !(a > 0.0 && a <= 1.0)) {
    log_fatal("invalid scale factor a = %g", a);
    exit(1);
  }
  if (ni < 0 || ni > redshift.clustering_nbin - 1) {
    log_fatal("error in selecting bin number ni = %d", ni);
    exit(1);
  }

  hod_tables();

  // 0 outside the a grid of hod_ (header); linear in a inside
  if ((a < hod_.lim[0]) || (a > hod_.lim[1])) {
    return 0.0;
  }

  return interpol1d(hod_.tab[1][ni], Ntable.N_a, hod_.lim[0], hod_.lim[1],
                    hod_.lim[2], a);
}



// ============================================================================
// [SECTION] HALO MODEL POWER SPECTRA
// ============================================================================
//
//   P_XY(k, a) = I02_XY(k, a) + I11_X(k, a) I11_Y(k, a) P_lin(k, a)
//                                                  (2005.00009 Eqs. 1-2)
//   I02_XY = int dlnM dn/dlnM W_X(M, k) W_Y(M, k)              1-halo
//   I11_X  = int dlnM dn/dlnM b(nu) W_X(M, k)
//            + A(a) W_X(M_min, k)/(M_min/rho_m)                2-halo
//
// (the I^0_2 and I^1_1 of the file glossary), with
//
//   dn/dlnM = (rho_cb/M) nu f(nu) dlnnu/dlnM,  nu = delta_c/sigma_cb(M,a)
//
// the mass function (fnu, dlognudlogm; sigma2 in cosmo3D.c), b the halo
// bias (hb1nu) and the windows W_X the Fourier transforms of the profiles,
// in the units of the field times a volume.
//
// Halos are assigned to cold dark matter plus baryons: free-streaming
// neutrinos are not included in their mass. Thus sigma2 is sigma_cb^2
// at the requested a, and the mass-function density is
//
//   rho_hmf = rho_cb = rho_crit (Omega_m - Omega_nu).
//
// The code obtains this density through omega_halo_field(). In contrast,
// M/rho_m in the lensing matter window and r_200m's overdensity
// definition refer to total matter. The galaxy spectra use b_gal times
// the total nonlinear spectrum for their 2-halo term (DES convention).
//
// The matter window:
//
//   matter    W_m = (M/rho_m) u(k|M),  u -> 1 at k -> 0   (c/H0)^3
//
// A(a) = 1 - bias_norm(a) is the HMx correction (2005.00009 App. A) for
// the halos below M_min, which hold about 17% of the bias-weighted matter
// at z = 0 (bias_norm header): their share is put back as halos of mass
// exactly M_min, n(M) -> n(M) + A delta_D(M - M_min)/[b(M_min)
// M_min/rho_m] (Eq. A7), so that I11_m -> 1 and P_2h -> P_lin at k -> 0
// at every a, while at high k the added halos stay point-like as the
// real light halos are (r_Delta = 0.5 kpc/h at M_min = 1e4 M_sun/h).
//
// The galaxy spectra take Pdelta b_gal as their 2-halo term instead of
// I11 (p_gm, p_gg headers).
//
// Each builder tabulates ln P on a uniform (a, ln k) grid with a
// Gauss-Legendre rule in ln M (the node count follows an
// Ntable.high_def_integration ladder, set in each rebuild block) and
// reads it bilinearly; the first call of a refill is halo_warmup.
//
// The structure the builders share, written for the template
//
//   P_mm = I02 + I11^2 P_lin                          (2005.00009 Eqs. 1-2)
//   I02  = int dlnM dn/dlnM (M/rho_m)^2 u(k|M)^2
//   I11  = int dlnM dn/dlnM b(nu) (M/rho_m) u(k|M) + A(a) u(k|M_min)
//
// These matter-spectrum equations illustrate the mass integrals. The
// compiled builders below evaluate the galaxy spectra p_gm and p_gg.
//
// 1. Quadrature: the n-point Gauss-Legendre rule in ln M (exact for
// polynomials of degree 2n - 1; n follows an
// Ntable.high_def_integration ladder); nodes M_q and weights w_q on
// [ln M_min, ln M_max] are mapped once in the rebuild block
// (gsl_integration_glfixed_point). High k converges slowest: the
// profile's ringing is sampled in ln M.
//
// The HOD integrals do not share one lower mass limit (the upper limit
// is limits.halo_m[RANGE_MAX] in all of them):
//   - hod_tables (ngal, bgal) and hod_bgal_direct: 10^(lg M_min - 2), two
//     decades below the bin's lg M_min = nuisance.hod[ni][0]
//   - p_gm: 10^(lg M_min - 1), one decade below it
//   - p_gg, and ia_tables of halo_model/halo_ia.c: limits.halo_m[RANGE_MIN]
//
// So the n_g that divides the 1-halo sums of p_gm and p_gg comes from a
// different mass range than the sums. Below lg M_min the central
// occupation N_c is an erf tail.
//
// 2. Loop levels: each factor is computed at the outermost level it
// depends on, so the innermost loop is the NFW kernel alone (nfw_um:
// three table reads and two sines; no pow, exp or log). Written below
// for the template; the headers of p_gm, p_gg and ia_tables
// (halo_model/halo_ia.c) list the arrays each builder fills per level:
//
//   per refill, per node q       M_q, w_q;
//                                w_q (rho_cb/M_q); M_q/rho_m;
//                                r_Delta(M_q)
//
//   per a row i, threaded        f, b fit parameters; A(a); c(M_min)
//
//   per (i, q)                   nu = delta_c/sigma_cb(M,a); c = conc(M, a);
//                                ln(1+c); m(c) = ln(1+c) - c/(1+c);
//                                r_s = r_Delta/c, ln r_s;
//                                w1h_q = dn (M/rho_m)^2/m(c)^2;
//                                w2h_q = dn b(nu) (M/rho_m)/m(c), with
//                                dn = w (rho_cb/M) dlnnu/dlnM f(nu) nu
//
//   per (i, k), sum over q       x = k r_s, ln x = ln k + ln r_s,
//                                um = u m(c)
//                                   = nfw_um(&nfw_, c, x, ln x, ln(1+c));
//                                I02 = sum w1h_q um^2,
//                                I11 = sum w2h_q um + A u(k|M_min); ln P
//
// The 1/m(c) of u = um/m(c) lives in w1h_q and w2h_q. The rows read the
// NFW kernel directly, so like.halo_model[3] must be HALO_PROFILE_NFW;
// anything else aborts.


// ---------------------------------------------------------------------------
// Warm-up of the table builders p_gm, p_gg and ia_tables
// (halo_model/halo_ia.c): one single-threaded call to each function with
// lazily built static state that their threaded loops read, so that
// inside the loops those functions only read (the warm-up rule of the
// cosmo2D.c _work functions).
//
// Each call is one table read once its build has run; the values are
// thrown away, which the (void) casts say. The builds themselves thread
// (sigma2, dlognudlogm, hod_tables, tinker_alpha and nfw_table each own
// a parallel loop): one more reason they must start outside a parallel
// region.
//
//   sigma2, dlognudlogm   the ln M tables of cosmo3D.c (dlognudlogm,
//                         above, reads their slope); keys
//                         cosmology.random, Ntable.random
//
//   fnu_params_at         the tinker_alpha table (HMF_TINKER_2010;
//                         fnu_params_at is in halo_model/halo_shared.h);
//                         keys like.halo_model[0..1], Ntable.random
//
//   nfw_table             the NFW f, G table nfw_, read by the rows
//                         through nfw_um; key Ntable.random
//
//   ngal                  the hod_ tables of ngal and bgal (galaxies);
//                         keys cosmology, Ntable, the HOD tag, the
//                         clustering n(z), lens photo-z and source n(z)
//                         tags
//
//   Pdelta                its run-mode latch, a static set on the
//                         first call (galaxies: the 2-halo term)
//
// Not warmed here: growfac, p_lin, p_nonlin, PkRatio_baryons
// (the CAMB-fed cosmology tables); hb1nu_params_at and the *_core
// kernels; HOD_nc, HOD_ns, HOD_fc; nfw_um. halo_warmup calls conc
// to validate its fit before threaded rows use it.
//
// Preconditions, checked by the callees: 0 < a < 1 (fnu_params_at);
// conc also needs a valid positive mass for its sigma2 read;
// hod = 1 needs the HOD of every lens bin set (HOD_nc aborts inside
// hod_tables); gas = 1 aborts (the gas tables are not compiled).
//
// Parameters:
//   a   - a scale factor of the builder's a grid, 0 < a < 1
//   k   - a wavenumber of the builder's k grid, (c/H0)^-1
//   gas - must be 0; the thermal-SZ gas profiles are unsupported
//   hod - 1 warms the galaxy number density and Pdelta for p_gm and
//         p_gg. The IA tables need neither of those galaxy quantities.
//
// Returns:
//   nothing
// ---------------------------------------------------------------------------
void halo_warmup(
    const double a,  // scale factor of the builder's a grid, 0 < a < 1
    const double k,  // wavenumber of the builder's k grid, (c/H0)^-1
    const int gas,   // must be 0 (1 aborts: gas tables not compiled)
    const int hod    // 1 = the galaxy spectra read ngal, bgal, Pdelta
  )
{
  const double mmin = limits.halo_m[RANGE_MIN];

  (void) sigma2(mmin, a);
  (void) dlognudlogm(mmin, a);
  (void) fnu_params_at(a);
  (void) conc(mmin, a);
  nfw_table();

  if (1 == hod) {
    // 2-halo term Pdelta bgal: the hod_ tables and the Pdelta latch
    (void) ngal(0, a);
    (void) Pdelta(k, a);
  }

  if (1 == gas) {
    log_fatal("halo_warmup: gas = 1 requests unsupported "
              "thermal-SZ gas profiles");
    exit(1);
  }
}


// ---------------------------------------------------------------------------
// Thomas multipliers of the natural-spline tridiagonal system solved in
// ln_k_spline_upsample (its header below derives the system). They
// depend only on the node count, so the callers compute them once per
// rebuild and reuse them for every row; mult[0] = mult[n_coarse-1] = 0
// encodes the natural end conditions (zero curvature at both ends).
//
// ---------------------------------------------------------------------------
void ln_k_spline_multipliers(
    const int n_coarse,    // coarse nodes, pads included
    double* restrict mult  // [n_coarse] output: the Thomas multipliers
  )
{
  mult[0] = 0.0;
  for (int q=1; q<n_coarse-1; q++) {
    mult[q] = 1.0/(4.0 - mult[q-1]);
  }
  mult[n_coarse-1] = 0.0;
}


// ---------------------------------------------------------------------------
// Dense ln k values of a smooth function known exactly on a coarse ln k
// grid. The 1-halo sums of p_gm, p_gg and ia_tables
// (halo_model/halo_ia.c) are evaluated at every k_step-th ln k node only,
// plus pad nodes beyond each end, which keep the natural spline's end
// conditions away from the table's range.
//
// A natural cubic spline of their logarithm fills in the dense nodes.
// With lnk_first the first padded coarse node (the callers set it to
// lim[0] - pad k_step dlnk, lim[0] the first dense node):
//
//   coarse node c sits at ln k = lnk_first + c k_step dlnk,
//   dense node j at ln k = lim[0] + j dlnk
//
// The spline follows spline_coeffs_uniform (basics.h): curvatures from
// the tridiagonal system [1 4 1] c = (3/h^2) (second differences),
// c = 0 at both ends, solved by the Thomas algorithm; each interval is
// then y_q + b t + c_q t^2 + d t^3 in Horner form.
//
// The Thomas multipliers depend only on the node count, so the caller
// computes them once per rebuild (ln_k_spline_multipliers); all other
// storage is the caller's thread-private scratch, so nothing is
// allocated here.
//
// Parameters:
//   ln_coarse - [n_coarse] the log of the exact coarse values
//   n_coarse  - coarse nodes, pads included
//   k_step    - dense nodes per coarse interval
//   pad       - pad nodes before the first dense node
//   dlnk      - dense ln k spacing
//   n_dense   - dense nodes
//   mult      - [n_coarse] the Thomas multipliers
//   curv      - [n_coarse] scratch: the spline curvatures c_q
//   ln_dense  - [n_dense] output: the spline at the dense nodes
// ---------------------------------------------------------------------------
void ln_k_spline_upsample(
    const double* restrict ln_coarse,  // [n_coarse] log of the coarse values
    const int n_coarse,                // coarse nodes, pads included
    const int k_step,                  // dense nodes per coarse interval
    const int pad,                     // pad nodes before the first dense
    const double dlnk,                 // dense ln k spacing
    const int n_dense,                 // dense nodes
    const double* restrict mult,       // [n_coarse] Thomas multipliers
    double* restrict curv,             // [n_coarse] scratch: curvatures
    double* restrict ln_dense          // [n_dense] output: the spline at
  )
{
  const double h         = k_step*dlnk; // coarse spacing in ln k
  const double inv_h     = 1.0/h;
  const double inv_3h    = 1.0/(3.0*h);
  const double h_third   = h/3.0;
  const double inv_h2x3  = 3.0/(h*h);

  // --- 1. CURVATURES: THOMAS SOLVE OF THE NATURAL-SPLINE SYSTEM ---

  curv[0] = 0.0;
  for (int q=1; q<n_coarse-1; q++) {
    const double rhs =
        inv_h2x3*(ln_coarse[q-1] - 2.0*ln_coarse[q] + ln_coarse[q+1]);
    curv[q] = (rhs - curv[q-1])*mult[q];
  }
  curv[n_coarse-1] = 0.0;
  for (int q=n_coarse-2; q>0; q--) {
    curv[q] -= mult[q]*curv[q+1];
  }

  // --- 2. HORNER EVALUATION, ONE COARSE INTERVAL AT A TIME ---

  // b and d once per interval; its k_step dense nodes sit at the
  // offsets t = r dlnk, r = 0 .. k_step - 1
  int j = 0;
  for (int q=pad; j<n_dense; q++) {
    const double y = ln_coarse[q];
    const double c = curv[q];
    const double b = (ln_coarse[q+1] - y)*inv_h
                     - h_third*(curv[q+1] + 2.0*c);
    const double d = (curv[q+1] - c)*inv_3h;

    for (int r=0; r<k_step && j<n_dense; r++) {
      const double dlnk_off = r*dlnk;
      ln_dense[j] = y + dlnk_off*(b + dlnk_off*(c + dlnk_off*d));
      j++;
    }
  }
}



// ---------------------------------------------------------------------------
// P_gm(k, a, ni), the halo-model galaxy-matter power spectrum of lens bin
// ni, from a table of ln P per bin on na x Ntable.N_k_nlin nodes, na =
// Ntable.halo_na_lens, uniform in a over the bin's range [amin_lens,
// amax_lens] and in ln k, read bilinearly (interpol2d) and exponentiated:
//
//   P_gm = P_delta b_gal + GM02/n_gal
//   GM02 = int dlnM dn/dlnM (M/rho_m) u_m(k|M) [N_s u_g(k|M) + f_c N_c]
//
// 2-halo: nonlinear matter spectrum (Pdelta) times mean galaxy bias (bgal).
//
// 1-halo: the satellite-matter and central-matter pairs of one halo per
// galaxy (ngal). Satellites follow u_g, the NFW profile at c_g = gc c,
// gc = nuisance.gc[ni] (file glossary); the central sits at the center
// (window 1). dn/dlnM, (M/rho_m) u_m as in the section banner; N_c, N_s,
// f_c the occupation of the GALAXY PROFILES banner.
//
// 1. Quadrature: the Gauss-Legendre rule of the section banner
// (item 1) over ln M from ln 10^(lg M_min - 1) of the bin to
// ln limits.halo_m[RANGE_MAX] (item 1 compares the lower limits of the
// HOD integrals): nodes x_q, weights w_q on [-1, 1] (gl) are mapped per
// bin in the refill, ln M_q = mid + half_width x_q, weight
// half_width w_q.
//
// 2. Loop levels as in the section banner (item 2): the innermost loop is
// the NFW kernel nfw_um alone. The occupation does not depend on a
// (HOD_nc, HOD_ns only range-check it: amin_lens is a placeholder):
//
//   per refill, per (bin, node) -> bin_tab:
//     M, half_width w (rho_cb/M), r_Delta, N_s, f_c N_c
//
//   per bin, per a row, threaded:
//     a; Tinker f parameters; ngal, bgal
//
//   per (a, node) -> a_tab:
//     c = conc(M, a) and c_g = gc c, each with ln(1+c), m(c), r_s, ln r_s;
//     w_matter = dn_halo (M/rho_m)/m(c);
//     W1 = w_matter N_s/m(c_g), W0 = w_matter f_c N_c
//
//   per (a, k), sum over nodes:
//     um = u_m m(c), ug = u_g m(c_g); GM02 = sum um (W1 ug + W0); ln P
//
// w_matter carries the 1/m(c) of the matter leg, W1 the 1/m(c_g) of the
// satellite leg (the central has no profile). gc = 1 makes c_g = c
// exactly, so ug = um bitwise and one kernel call serves both legs (the
// same_conc branch): half the kernel calls.
//
// like.halo_model[3] must be HALO_PROFILE_NFW (the rows read nfw_um
// directly) and nuisance.gc[l] > 0 in every bin (the satellite profile
// u_g needs c_g > 0; checked in the refill); else abort.
//
// Thread safety: the single-threaded halo_warmup call before the
// threaded loops builds every lazy table the rows read (its header).
// One parallel region, collapse(2) over all (bin, a-row) pairs.
//
// Cache invalidation:
//   rebuild block (table, lim, gl, bin_tab, a_tab, k_tab, k_mult; every
//   allocation lives here, one block each from malloc1d/malloc2d/
//   malloc3d):
//     - Ntable.random
//     - redshift.random_clustering or a changed lens-bin count
//     - an OpenMP max thread count exceeding scratch capacity
//
//   refill:
//     - cosmology.random, Ntable.random
//     - nuisance.random_galaxy_bias (HOD, gc, and the magnification bias
//       that widens amax_lens)
//     - redshift.random_clustering, nuisance.random_photoz_clustering
//     - redshift.random_shear (the source n(z) edge amax_lens widens to)
//     - any rebuild of the allocation block
//
//   The per-bin a ranges (amin_lens, amax_lens: they move with the lens
//   photo-z shift and stretch) are set at every refill.
//
// Returns:
//   P_gm(k, a, ni) in (c/H0)^3; 0 outside [amin_lens(ni), amax_lens(ni)];
//   ln P continued with unit slope outside [ln k_min, ln k_max] (interpol2d)
// ---------------------------------------------------------------------------
double p_gm(
    const double k,  // positive wavenumber in (c/H0)^-1
    const double a,  // scale factor, 0 < a <= 1
    const int ni     // galaxy redshift bin
  )
{
  if (!isfinite(a) || !(a > 0.0 && a <= 1.0) ||
      !isfinite(k) || !(k > 0.0)) {
    log_fatal("p_gm: invalid k = %g or a = %g", k, a);
    exit(1);
  }
  if (ni < 0 || ni >= redshift.clustering_nbin) {
    log_fatal("p_gm: invalid lens bin ni = %d", ni);
    exit(1);
  }
  static int cached_hm[4] = {-1, -1, -1, -1};
  static uint64_t  cache[MAX_SIZE_ARRAYS];
  static double*** table   = NULL;
  static double**  lim     = NULL; // [nbin+1][3]: row l < nbin the a grid
                                   // of bin l (min, max, step); row nbin
                                   // the ln k grid (min, max, step)
  static int       nbin    = 0;    // lens bins of the allocation
  static int       na      = 0;    // a nodes per bin
  static int       nnode   = 0;    // Gauss-Legendre mass nodes in ln M
  static double**  gl      = NULL; // [2][nnode] GL nodes (0), weights (1)
                                   // on [-1, 1]
  static double*** bin_tab = NULL; // [nbin][5][nnode] per (bin, mass
                                   // node): M, half_width w (rho_cb/M)
                                   // r_Delta,
                                   // N_s, f_c N_c
  static double*** a_tab   = NULL; // [n_threads][10][nnode]: one (bin,
                                   // a-row) iteration's scratch: c,
                                   // ln(1+c), r_s, ln r_s and the same
                                   // for c_g = gc c, then W1, W0
  static double*** k_tab   = NULL; // [n_threads][3][N_k_nlin + n_coarse]:
                                   // the ln k scratch, three rows per
                                   // thread: coarse ln GM02 (n_coarse
                                   // used), curvatures (n_coarse used),
                                   // dense ln GM02 (N_k_nlin used). The
                                   // row length N_k_nlin + n_coarse is
                                   // an upper bound on the longer of the
                                   // two; the rows are not concatenated
  static int       k_step  = 0;    // dense ln k nodes per coarse one
  static double*   k_mult  = NULL; // [n_coarse] Thomas multipliers
  static int       n_coarse = 0;   // coarse ln k nodes, pads included
  static int       nthreads_cap = 0; // allocated scratch rows
  const int        K_PAD   = Ntable.halo_spline_pad; // pads per end

  // --- 1. REBUILD: SIZES, ALLOCATIONS, GL RULE, TABLE AXES ---

  // first call, or the Ntable or clustering-n(z) tag differs from the
  // allocation's; every allocation is one block from malloc1d/malloc2d/
  // malloc3d, so one free each (header, Cache invalidation)
  // Only the serial warm-up needs scratch for a new team size.
  const int threads = halo_worker_count();
#ifdef _OPENMP
  const int grow_scratch = threads > nthreads_cap && !omp_in_parallel();
#else
  const int grow_scratch = threads > nthreads_cap;
#endif
  const int rebuild = NULL == table ||
      nbin != redshift.clustering_nbin ||
      fdiff2(cache[1], Ntable.random) ||
      fdiff2(cache[3], redshift.random_clustering) ||
      grow_scratch ||
      0 != memcmp(cached_hm, like.halo_model, sizeof cached_hm);
  if (rebuild) {
    if (NULL != table) {
      free(table);
      free(lim);
      free(gl);
      free(bin_tab);
      free(a_tab);
      free(k_tab);
      free(k_mult);
    }

    nbin  = redshift.clustering_nbin;
    na    = Ntable.halo_na_lens; // a nodes per lens bin
    // mass-node ladder: a measured convergence ladder puts the default
    // far inside the code's chi2 error budget; high_def_integration
    // steps toward the largest GSL rule
    if (0 == abs(Ntable.high_def_integration)) {
      nnode = Ntable.halo_nm;
    }
    else if (1 == abs(Ntable.high_def_integration)) {
      nnode = 2*Ntable.halo_nm;
    }
    else if (2 == abs(Ntable.high_def_integration)) {
      nnode = 4*Ntable.halo_nm;
    }
    else {
      nnode = 1024;
    }

    // coarse ln k step of the 1-halo sums (ln_k_spline_upsample): its
    // ladder, like the mass nodes', lands inside the chi2 error budget
    // at the default and becomes exact with high_def_integration
    if (0 == abs(Ntable.high_def_integration)) {
      k_step = Ntable.halo_nk_step;
    }
    else if (1 == abs(Ntable.high_def_integration)) {
      k_step = Ntable.halo_nk_step/2;
    }
    else {
      k_step = 1;
    }
    if (k_step < 1) {
      k_step = 1;
    }
    n_coarse = (Ntable.N_k_nlin - 1)/k_step + 2 + 2*K_PAD;

    table   = (double***) malloc3d(nbin, na, Ntable.N_k_nlin);
    lim     = (double**) malloc2d(nbin+1, 3);
    gl      = (double**) malloc2d(2, nnode);
    bin_tab = (double***) malloc3d(nbin, 5, nnode);
    // One scratch block per thread, reusable by smaller teams.
    nthreads_cap = threads;
    a_tab   = (double***) malloc3d(nthreads_cap, 10, nnode);
    k_tab   = (double***) malloc3d(nthreads_cap, 3,
                                   Ntable.N_k_nlin + n_coarse);
    k_mult   = (double*) malloc1d(n_coarse);
    ln_k_spline_multipliers(n_coarse, k_mult);

    // gsl_integration_glfixed_point(lo, hi, q, &x, &w, t): node q of the
    // rule t mapped onto [lo, hi], and its weight; kept on [-1, 1] here
    gsl_integration_glfixed_table* gl_table = malloc_gslint_glfixed(nnode);
    for (int q=0; q<nnode; q++) {
      gsl_integration_glfixed_point(-1.0, 1.0, q, &gl[0][q], &gl[1][q],
          gl_table);
    }
    gsl_integration_glfixed_table_free(gl_table);

    // ln k grid, shared by all bins
    lim[nbin][0] = log(limits.k_cH0[RANGE_MIN]);
    lim[nbin][1] = log(limits.k_cH0[RANGE_MAX]);
    lim[nbin][2] = (lim[nbin][1]-lim[nbin][0])
                   /((double) Ntable.N_k_nlin - 1.0);
  }

  // --- 2. REFILL: THE HOD-WEIGHTED ln P TABLE ---

  // Refill on every tag or fit change. A new halo model can require
  // fresh values even if all six setup tags still match.
  if (rebuild ||
      fdiff2(cache[0], cosmology.random) ||
      fdiff2(cache[1], Ntable.random)    ||
      fdiff2(cache[2], nuisance.random_galaxy_bias) ||
      fdiff2(cache[3], redshift.random_clustering)  ||
      fdiff2(cache[4], nuisance.random_photoz_clustering) ||
      fdiff2(cache[5], redshift.random_shear) ||
      0 != memcmp(cached_hm, like.halo_model, sizeof cached_hm))
  {
    // a grid of bin l over its lens range, node i at lim[l][0] + i
    // lim[l][2], both ends included. Set at every refill, not in the
    // rebuild block: the range moves with the lens photo-z shift and
    // stretch, and amax_lens widens to the source n(z)'s lower edge
    // when magnification bias is on (the redshift.random_shear tag)
    for (int l=0; l<nbin; l++) {
      lim[l][0] = amin_lens(l);
      lim[l][1] = amax_lens(l);
      lim[l][2] = (lim[l][1] - lim[l][0])/((double) na - 1.0);
    }

    // --- 2a. GUARDS AND WARM-UP ---

    // the k rows read the NFW kernel directly (header, item 2)
    if (like.halo_model[3] != HALO_PROFILE_NFW) {
      log_fatal("like.halo_model[3] = %d not supported", like.halo_model[3]);
      exit(1);
    }

    // every lazy table the threaded loops read is built here, on one
    // thread (header, Thread safety)
    halo_warmup(lim[0][0], exp(lim[nbin][0]), 0, 1);

    // PHYSICAL DERIVATION & LOGIC FLOW (P_gm and GM02: header above)
    //   1. bin_tab, per (bin, mass node): M, weighted dn/dlnM factors,
    //      r_Delta, occupation N_s and f_c N_c
    //   2. per a row, threaded: sigma_cb(M,a), its mass slope, the
    //      nu-independent f(nu) half, n_gal, b_gal
    //   3. thread scratch a_tab, per node of one a row: c, c_g = gc c,
    //      scale radii, logs, leg weights W1 (satellite), W0 (central)
    //   4. per k: GM02 = sum_q um (W1 ug + W0); table = ln P_gm

    // --- 2b. PER (BIN, MASS NODE), SERIAL ---

    // the GL nodes mapped onto the bin's ln M range, the a-independent
    // factors, and the occupation at the placeholder a = amin
    const double rho_m     = cosmology.rho_crit * cosmology.Omega_m;
    const double rho_delta = Delta * rho_m;
    // The cb density normalizes dn/dlnM (POWER SPECTRA banner).
    const double rho_hmf   = cosmology.rho_crit * omega_halo_field();

    for (int l=0; l<nbin; l++) {
      // gc > 0: the satellite profile u_g needs c_g = gc c > 0; checked
      // for every bin at once
      if (!(nuisance.gc[l] > 0)) {
        log_fatal("galaxy concentration factor gc[%d] = %g must be > 0",
                  l, nuisance.gc[l]);
        exit(1);
      }

      // GL map [-1, 1] -> [ln 10^(lg M_min - 1), ln M_max]: one decade
      // below the bin's minimum HOD mass up to the global maximum
      const double lnMmin     = log(10.)*(nuisance.hod[l][0] - 1.0);
      const double lnMmax     = log(limits.halo_m[RANGE_MAX]);
      const double half_width = 0.5*(lnMmax - lnMmin);
      const double mid        = 0.5*(lnMmax + lnMmin);

      const double fc = HOD_fc(l);

      // bin_tab rows: M | half_width w_q (rho_hmf/M) |
      // r_Delta from M = (4 pi/3) Delta rho_m r_Delta^3 |
      // N_s | f_c N_c
      for (int q=0; q<nnode; q++) {
        const double m = exp(mid + half_width*gl[0][q]);
        bin_tab[l][0][q] = m;
        bin_tab[l][1][q] = half_width*gl[1][q]*(rho_hmf/m);
        bin_tab[l][2][q] = pow(3./(4.0*M_PI)*(m/rho_delta), 1./3.);
        bin_tab[l][3][q] = HOD_ns(m, lim[l][0], l);
        bin_tab[l][4][q] = fc*HOD_nc(m, lim[l][0], l);
      }
    }

    // --- 2c. (BIN, a ROW) PAIRS COLLAPSED AND THREADED ---
    // Each (bin, a row) pair is one iteration: it fills its thread's
    // a_tab and k_tab scratch, sums the 1-halo terms over the mass nodes
    // serially and writes table[l][i][*] only, so the table does not
    // depend on the thread count.
    // Rounding can put the last sample one ulp beyond the lens grid,
    // where ngal returns zero. Clamp that overshoot without shifting
    // interior nodes. Check the denominators before the parallel work.
    for (int l=0; l<nbin; l++) {
      for (int i=0; i<na; i++) {
        const double ai = fmin(lim[l][1], lim[l][0] + i*lim[l][2]);
        if (!(ngal(l, ai) > 0.0)) {
          log_fatal("p_gm: non-positive galaxy density at a=%g", ai);
          exit(1);
        }
      }
    }
    int bad_sum = 0;
    #pragma omp parallel for collapse(2) schedule(static) reduction(|:bad_sum)
    for (int l=0; l<nbin; l++) {
      for (int i=0; i<na; i++) {
        const double gc = nuisance.gc[l];

        // gc = 1 makes c_g = c bitwise: one kernel call serves both
        const int same_conc = (1.0 == gc);

        const double ai = fmin(lim[l][1], lim[l][0] + i*lim[l][2]);

        // The nu-independent Tinker f(nu) half, and the mean
        // galaxy density and bias of this a row
        const fnu_params fnu_pars = fnu_params_at(ai);
        const double     n_gal    = ngal(l, ai);
        const double     b_gal    = bgal(l, ai);

        // thread-private scratch: this (bin, a-row) iteration fills
        // it and consumes it in its own k loop; restrict: each row is
        // reached only through its pointer, no reload after libm calls
        double** const wsp   = a_tab[halo_worker_index()];
        double** const k_wsp = k_tab[halo_worker_index()];
        double* restrict conc_halo = wsp[0];
        double* restrict ln1c_halo = wsp[1];
        double* restrict r_s       = wsp[2];
        double* restrict lnrs      = wsp[3];
        double* restrict conc_gal  = wsp[4];
        double* restrict ln1c_gal  = wsp[5];
        double* restrict r_sg      = wsp[6];
        double* restrict lnrsg     = wsp[7];
        double* restrict w1        = wsp[8];
        double* restrict w0        = wsp[9];

        // per (a, node): both concentrations, scale radii, the logs of
        // each, and the weights W1, W0 with 1/m(c), 1/m(c_g) folded in
        for (int q=0; q<nnode; q++) {
          const double m  = bin_tab[l][0][q];
          const double nu = delta_c/sqrt(sigma2(m, ai));

          // c and c_g = gc c, with m(c) = ln(1+c) - c/(1+c) for each
          const double c     = conc(m, ai);
          const double cg    = c*gc;
          const double ln1c  = log1p(c);
          const double ln1cg = log1p(cg);
          const double mc    = ln1c - c/(1.0 + c);
          const double mcg   = ln1cg - cg/(1.0 + cg);

          // dn_halo = quadrature weight x dn/dlnM (Tinker);
          // w_matter carries the matter leg's (M/rho_m) and 1/m(c)
          const double dn_halo  = bin_tab[l][1][q]*dlognudlogm(m, ai)
              *fnu_core(nu, &fnu_pars)*nu;
          const double w_matter = dn_halo*(m/rho_m)/mc;

          conc_halo[q] = c;
          ln1c_halo[q] = ln1c;
          r_s[q]       = bin_tab[l][2][q]/c;
          lnrs[q]      = log(r_s[q]);
          conc_gal[q]  = cg;
          ln1c_gal[q]  = ln1cg;
          r_sg[q]      = bin_tab[l][2][q]/cg;
          lnrsg[q]     = log(r_sg[q]);
          w1[q]        = w_matter*bin_tab[l][3][q]/mcg;
          w0[q]        = w_matter*bin_tab[l][4][q];
        }

        // per k: the 1-halo sum on the coarse ln k grid only (the
        // expensive part: nnode NFW kernels per k), its log splined to
        // the dense grid, then ln P with the 2-halo term read exactly
        // at every dense node
        double* restrict ln_coarse = k_wsp[0];
        double* restrict curv      = k_wsp[1];
        double* restrict ln_dense  = k_wsp[2];

        const double dlnk      = lim[nbin][2];
        const double lnk_first = lim[nbin][0] - K_PAD*k_step*dlnk;

        for (int ck=0; ck<n_coarse; ck++) {
          const double lnk = lnk_first + ck*k_step*dlnk;
          const double kj  = exp(lnk);

          double gm02 = 0.0;
          // scalar: when concentrations agree, for q = 0..nnode-1 add
          //   um(q)*(w1[q]*um(q) + w0[q]) to gm02.
          // Sum um*(w1*ug + w0), using ug=um for equal concentrations.
          // Evaluate four nodes q, q+1, q+2, q+3 per step
          // (one per lane; nfw_um4 = nfw_um on each lane,
          // bitwise) into four-lane partial sums, added in a fixed lane
          // order (simd_horizontal_sum), then a scalar tail. The
          // summation order differs from the scalar loop's (last digits
          // of GM02) but never depends on the thread count.

          // k and ln k of this column in all four lanes
          const v4d vk   = simde_mm256_set1_pd(kj);   // k
          // Give the four mass nodes this Fourier wavenumber's logarithm.
          const v4d vlnk = simde_mm256_set1_pd(lnk);  // ln k

          // the four-lane partial sums of gm02, from zero
          v4d vgm02 = simde_mm256_setzero_pd();

          int q = 0;
          if (same_conc) {
            for (; q<=nnode-4; q+=4) {
              // the four arguments of nfw_um at nodes q..q+3; scalar:
              //   nfw_um(&nfw_, conc_halo[q], kj*r_s[q], lnk + lnrs[q],
              //          ln1c_halo[q])

              // c, the halo concentrations of nodes q..q+3
              const v4d vconc_halo = simde_mm256_loadu_pd(conc_halo + q);

              // r_s of nodes q..q+3
              const v4d vrs_halo = simde_mm256_loadu_pd(r_s + q);

              // x = k r_s
              const v4d vkrs_halo = simde_mm256_mul_pd(vk, vrs_halo);

              // ln r_s of nodes q..q+3
              const v4d vlnrs_halo = simde_mm256_loadu_pd(lnrs + q);

              // ln x = ln k + ln r_s
              const v4d vlnkrs_halo = simde_mm256_add_pd(vlnk, vlnrs_halo);

              // ln(1 + c) of nodes q..q+3
              const v4d vln1c_halo = simde_mm256_loadu_pd(ln1c_halo + q);

              // um = u m(c) at nodes q..q+3
              const v4d vum = nfw_um4(&nfw_, vconc_halo, vkrs_halo,
                                      vlnkrs_halo, vln1c_halo);

              // the weights of nodes q..q+3
              const v4d vw1 = simde_mm256_loadu_pd(w1 + q);  // W1
              // Read the central-galaxy weight for those same mass nodes.
              const v4d vw0 = simde_mm256_loadu_pd(w0 + q);  // W0

              // scalar: gm02 += um*(w1[q]*um + w0[q])

              // W1 um + W0, fused: satellites at u_g = u, the central at 1
              const v4d vgal_weight = cosmo_fmadd4(vw1, vum, vw0);

              // um (W1 um + W0) + gm02, lane by lane, fused
              vgm02 = cosmo_fmadd4(vum, vgal_weight, vgm02);
            }
          }
          else {
            // scalar: when concentrations differ, each node adds
            //   um(q)*(w1[q]*ug(q) + w0[q]) to gm02.
            // Lane l owns mass node q+l; the scalar tail below handles
            // nnode modulo four after these vector groups.
            for (; q<=nnode-4; q+=4) {
              // the four arguments of nfw_um at nodes q..q+3, the halo
              // profile; scalar:
              //   nfw_um(&nfw_, conc_halo[q], kj*r_s[q], lnk + lnrs[q],
              //          ln1c_halo[q])

              // c, the halo concentrations of nodes q..q+3
              const v4d vconc_halo = simde_mm256_loadu_pd(conc_halo + q);

              // r_s of nodes q..q+3
              const v4d vrs_halo = simde_mm256_loadu_pd(r_s + q);

              // x = k r_s
              const v4d vkrs_halo = simde_mm256_mul_pd(vk, vrs_halo);

              // ln r_s of nodes q..q+3
              const v4d vlnrs_halo = simde_mm256_loadu_pd(lnrs + q);

              // ln x = ln k + ln r_s
              const v4d vlnkrs_halo = simde_mm256_add_pd(vlnk, vlnrs_halo);

              // ln(1 + c) of nodes q..q+3
              const v4d vln1c_halo = simde_mm256_loadu_pd(ln1c_halo + q);

              // um = u m(c) at nodes q..q+3
              const v4d vum = nfw_um4(&nfw_, vconc_halo, vkrs_halo,
                                      vlnkrs_halo, vln1c_halo);

              // the same four arguments for the galaxy profile; scalar:
              //   nfw_um(&nfw_, conc_gal[q], kj*r_sg[q], lnk + lnrsg[q],
              //          ln1c_gal[q])

              // c_g, the galaxy concentrations of nodes q..q+3
              const v4d vconc_gal = simde_mm256_loadu_pd(conc_gal + q);

              // r_s,g of nodes q..q+3
              const v4d vrs_gal = simde_mm256_loadu_pd(r_sg + q);

              // k r_s,g
              const v4d vkrs_gal = simde_mm256_mul_pd(vk, vrs_gal);

              // ln r_s,g of nodes q..q+3
              const v4d vlnrs_gal = simde_mm256_loadu_pd(lnrsg + q);

              // ln(k r_s,g) = ln k + ln r_s,g
              const v4d vlnkrs_gal = simde_mm256_add_pd(vlnk, vlnrs_gal);

              // ln(1 + c_g) of nodes q..q+3
              const v4d vln1c_gal = simde_mm256_loadu_pd(ln1c_gal + q);

              // ug = u_g m(c_g) at nodes q..q+3
              const v4d vug = nfw_um4(&nfw_, vconc_gal, vkrs_gal,
                                      vlnkrs_gal, vln1c_gal);

              // the weights of nodes q..q+3
              const v4d vw1 = simde_mm256_loadu_pd(w1 + q);  // W1
              // Read the central-galaxy weight beside the satellite weight.
              const v4d vw0 = simde_mm256_loadu_pd(w0 + q);  // W0

              // scalar: gm02 += um*(w1[q]*ug + w0[q])

              // W1 ug + W0, fused: satellites at u_g, the central at 1
              const v4d vgal_weight = cosmo_fmadd4(vw1, vug, vw0);

              // um (W1 ug + W0) + gm02, lane by lane, fused
              vgm02 = cosmo_fmadd4(vum, vgal_weight, vgm02);
            }
          }

          // lane 0 + lane 1 + lane 2 + lane 3 of the partial sums
          gm02 = simd_horizontal_sum(vgm02);

          // scalar tail: nnode not a multiple of four (ug = um when
          // same_conc, as in the scalar path)
          for (; q<nnode; q++) {
            const double um = nfw_um(&nfw_, conc_halo[q], kj*r_s[q],
                                     lnk + lnrs[q], ln1c_halo[q]);
            double ug = um;
            if (!same_conc) {
              ug = nfw_um(&nfw_, conc_gal[q], kj*r_sg[q],
                          lnk + lnrsg[q], ln1c_gal[q]);
            }
            gm02 += um*(w1[q]*ug + w0[q]);
          }

          // a 1-halo sum is a sum of positive terms; its log is splined
          if (!(gm02 > 0)) {
            bad_sum = 1;
            break;
          }
          ln_coarse[ck] = log(gm02);
        }

        if (bad_sum) {
          continue;
        }
        ln_k_spline_upsample(ln_coarse, n_coarse, k_step, K_PAD, dlnk,
                             Ntable.N_k_nlin, k_mult, curv, ln_dense);

        for (int j=0; j<Ntable.N_k_nlin; j++) {
          const double kj = exp(lim[nbin][0] + j*dlnk);
          const double gm02 = exp(ln_dense[j]);

          table[l][i][j] = log(Pdelta(kj, ai)*b_gal + gm02/n_gal);
        }
      }
    }

    if (bad_sum) {
      log_fatal("non-positive 1-halo sum in p_gm");
      exit(1);
    }

    // record the tags this table was built from
    cache[0] = cosmology.random;
    cache[1] = Ntable.random;
    cache[2] = nuisance.random_galaxy_bias;
    cache[3] = redshift.random_clustering;
    cache[4] = nuisance.random_photoz_clustering;
    cache[5] = redshift.random_shear;
    memcpy(cached_hm, like.halo_model, sizeof cached_hm);
  }

  // --- 3. BILINEAR TABLE READ ---

  // bin ni's ln P, read bilinearly and exponentiated; 0 outside its a range
  if (a < lim[ni][0] || a > lim[ni][1]) {
    return 0.0;
  }

  return exp(interpol2d(table[ni],
                        na, lim[ni][0], lim[ni][1], lim[ni][2], a,
                        Ntable.N_k_nlin, lim[nbin][0], lim[nbin][1],
                        lim[nbin][2], log(k)));
}


// ---------------------------------------------------------------------------
// P_gg(k, a, ni, nj), the halo-model galaxy power spectrum of lens bin ni
// (auto-spectra only: nj must equal ni), from a table of ln P per bin as
// in p_gm (its header: na x Ntable.N_k_nlin nodes uniform in a over the
// bin's range and in ln k, read bilinearly and exponentiated):
//
//   P_gg = P_delta b_gal^2 + G02/n_gal^2
//   G02  = int dlnM dn/dlnM [N_s^2 u_g(k|M)^2 + 2 f_c N_c N_s u_g(k|M)]
//
// 2-halo: nonlinear matter spectrum (Pdelta) times mean galaxy bias bgal^2.
//
// 1-halo: the satellite-satellite and central-satellite pairs of one
// halo per galaxy pair (ngal^2). Satellites follow u_g, the NFW profile
// at c_g = gc c (file glossary); the central sits at the center
// (window 1). dn/dlnM as in the section banner; N_c(M), N_s(M), f_c the
// occupation of the GALAXY PROFILES banner.
//
// 1. Quadrature: the Gauss-Legendre rule of the section banner
// (item 1) over [ln limits.halo_m[RANGE_MIN], ln limits.halo_m[RANGE_MAX]],
// the same for every bin (item 1 compares the lower limits of the HOD
// integrals): nodes and weights are mapped once, in the rebuild block.
//
// 2. Loop levels as in the section banner (item 2): the innermost loop is
// the NFW kernel nfw_um alone. The occupation does not depend on a
// (HOD_nc, HOD_ns only range-check it: amin_lens is a placeholder):
//
//   per refill, per node -> mass_tab:
//     M, w, r_Delta, w (rho_cb/M)
//
//   per refill, per (bin, node) -> occ_tab:
//     N_s, f_c N_c
//
//   per bin, per a row, threaded:
//     a; Tinker f parameters; ngal, bgal
//
//   per (a, node) -> a_tab:
//     c_g = gc conc(M, a), ln(1+c_g), m(c_g), r_s,g = r_Delta/c_g,
//     ln r_s,g; W2 = dn_halo (N_s/m(c_g))^2,
//     W1 = 2 dn_halo (N_s/m(c_g)) f_c N_c
//
//   per (a, k), sum over nodes:
//     ug = u_g m(c_g) (nfw_um); G02 = sum ug (W2 ug + W1); ln P
//
// W2 and W1 carry the 1/m(c_g) of each u_g (the central has no profile).
// like.halo_model[3] must be HALO_PROFILE_NFW (the rows read nfw_um
// directly) and nuisance.gc[l] > 0 in every bin (the satellite profile
// u_g needs c_g > 0; checked in the refill); else abort.
//
// Thread safety: as p_gm (its header).
//
// Cache invalidation:
//   as p_gm (its header); the rebuild block here holds table, lim,
//     mass_tab (with the mapped GL nodes), occ_tab, a_tab, k_tab and
//     k_mult
//
// Returns:
//   P_gg(k, a, ni) in (c/H0)^3; 0 outside [amin_lens(ni), amax_lens(ni)];
//   ln P continued with unit slope outside [ln k_min, ln k_max] (interpol2d)
// ---------------------------------------------------------------------------
double p_gg(
    const double k,  // positive wavenumber in (c/H0)^-1
    const double a,  // scale factor, 0 < a <= 1
    const int ni,    // first galaxy bin
    const int nj     // same galaxy bin as ni
  )
{
  if (!isfinite(a) || !(a > 0.0 && a <= 1.0) ||
      !isfinite(k) || !(k > 0.0)) {
    log_fatal("p_gg: invalid k = %g or a = %g", k, a);
    exit(1);
  }
  if (ni < 0 || ni >= redshift.clustering_nbin || ni != nj) {
    log_fatal("p_gg: invalid lens bins (ni,nj) = (%d,%d)", ni, nj);
    exit(1);
  }
  static int cached_hm[4] = {-1, -1, -1, -1};
  static uint64_t  cache[MAX_SIZE_ARRAYS];
  static double*** table    = NULL;
  static double**  lim      = NULL; // [nbin+1][3]: row l < nbin the a
                                    // grid of bin l (min, max, step), row
                                    // nbin the ln k grid (min, max, step)
  static int       nbin     = 0;    // lens bins of the allocation
  static int       na       = 0;    // a nodes per bin
  static int       nnode    = 0;    // Gauss-Legendre mass nodes in ln M
  static double**  mass_tab = NULL; // [4][nnode] per mass node: M, weight,
                                    // r_Delta, weight x (rho_cb/M)
  static double*** occ_tab  = NULL; // [nbin][2][nnode] per (bin, mass
                                    // node): N_s, f_c N_c
  static double*** a_tab    = NULL; // [n_threads][6][nnode]: one
                                    // (bin, a-row) iteration's scratch:
                                    // c_g, ln(1+c_g), r_s,g, ln r_s,g,
                                    // W2, W1
  static double*** k_tab    = NULL; // [n_threads][3][N_k_nlin +
                                    // n_coarse]: the ln k scratch, three
                                    // rows per thread as in p_gm (coarse
                                    // ln G02, curvatures, dense ln G02);
                                    // the row length bounds the longer
                                    // of n_coarse and N_k_nlin
  static int       k_step   = 0;    // dense ln k nodes per coarse one
  static double*   k_mult   = NULL; // [n_coarse] Thomas multipliers
  static int       n_coarse = 0;    // coarse ln k nodes, pads included
  static int       nthreads_cap = 0; // allocated scratch rows
  const int        K_PAD    = Ntable.halo_spline_pad; // pads per end

  // --- 1. REBUILD: SIZES, ALLOCATIONS, MAPPED GL RULE, TABLE AXES ---

  // first call, or the Ntable or clustering-n(z) tag differs from the
  // allocation's; every allocation is one block from malloc1d/malloc2d/
  // malloc3d, so one free each (header, Cache invalidation)
  // Only the serial warm-up needs scratch for a new team size.
  const int threads = halo_worker_count();
#ifdef _OPENMP
  const int grow_scratch = threads > nthreads_cap && !omp_in_parallel();
#else
  const int grow_scratch = threads > nthreads_cap;
#endif
  const int rebuild = NULL == table ||
      nbin != redshift.clustering_nbin ||
      fdiff2(cache[1], Ntable.random) ||
      fdiff2(cache[3], redshift.random_clustering) ||
      grow_scratch ||
      0 != memcmp(cached_hm, like.halo_model, sizeof cached_hm);
  if (rebuild) {
    if (NULL != table) {
      free(table);
      free(lim);
      free(mass_tab);
      free(occ_tab);
      free(a_tab);
      free(k_tab);
      free(k_mult);
    }

    nbin  = redshift.clustering_nbin;
    na    = Ntable.halo_na_lens; // a nodes per lens bin
    // mass-node ladder: a measured convergence ladder puts the default
    // far inside the code's chi2 error budget; high_def_integration
    // steps toward the largest GSL rule
    if (0 == abs(Ntable.high_def_integration)) {
      nnode = Ntable.halo_nm;
    }
    else if (1 == abs(Ntable.high_def_integration)) {
      nnode = 2*Ntable.halo_nm;
    }
    else if (2 == abs(Ntable.high_def_integration)) {
      nnode = 4*Ntable.halo_nm;
    }
    else {
      nnode = 1024;
    }

    // coarse ln k step of the 1-halo sums (ln_k_spline_upsample): its
    // ladder, like the mass nodes', lands inside the chi2 error budget
    // at the default and becomes exact with high_def_integration
    if (0 == abs(Ntable.high_def_integration)) {
      k_step = Ntable.halo_nk_step;
    }
    else if (1 == abs(Ntable.high_def_integration)) {
      k_step = Ntable.halo_nk_step/2;
    }
    else {
      k_step = 1;
    }
    if (k_step < 1) {
      k_step = 1;
    }
    n_coarse = (Ntable.N_k_nlin - 1)/k_step + 2 + 2*K_PAD;

    table    = (double***) malloc3d(nbin, na, Ntable.N_k_nlin);
    lim      = (double**) malloc2d(nbin+1, 3);
    mass_tab = (double**) malloc2d(4, nnode);
    occ_tab  = (double***) malloc3d(nbin, 2, nnode);
    // One scratch block per thread, reusable by smaller teams.
    nthreads_cap = threads;
    a_tab    = (double***) malloc3d(nthreads_cap, 6, nnode);
    k_tab    = (double***) malloc3d(nthreads_cap, 3,
                                    Ntable.N_k_nlin + n_coarse);
    k_mult   = (double*) malloc1d(n_coarse);
    ln_k_spline_multipliers(n_coarse, k_mult);

    // GL rule mapped once onto [ln M_min, ln M_max], shared by all bins
    const double lnMmin = log(limits.halo_m[RANGE_MIN]);
    const double lnMmax = log(limits.halo_m[RANGE_MAX]);

    // gsl_integration_glfixed_point(lo, hi, q, &x, &w, t): node q of the
    // rule t mapped onto [lo, hi], and its weight
    gsl_integration_glfixed_table* gl_table = malloc_gslint_glfixed(nnode);
    for (int q=0; q<nnode; q++) {
      double lnM;
      gsl_integration_glfixed_point(lnMmin, lnMmax, q,
                                    &lnM, &mass_tab[1][q], gl_table);
      mass_tab[0][q] = exp(lnM);
    }
    gsl_integration_glfixed_table_free(gl_table);

    // ln k grid, shared by all bins
    lim[nbin][0] = log(limits.k_cH0[RANGE_MIN]);
    lim[nbin][1] = log(limits.k_cH0[RANGE_MAX]);
    lim[nbin][2] = (lim[nbin][1]-lim[nbin][0])
                   /((double) Ntable.N_k_nlin - 1.);
  }

  // --- 2. REFILL: THE HOD-WEIGHTED ln P TABLE ---

  // Refill on every tag or fit change. A new halo model can require
  // fresh values even if all six setup tags still match.
  if (rebuild ||
      fdiff2(cache[0], cosmology.random) ||
      fdiff2(cache[1], Ntable.random)    ||
      fdiff2(cache[2], nuisance.random_galaxy_bias) ||
      fdiff2(cache[3], redshift.random_clustering)  ||
      fdiff2(cache[4], nuisance.random_photoz_clustering) ||
      fdiff2(cache[5], redshift.random_shear) ||
      0 != memcmp(cached_hm, like.halo_model, sizeof cached_hm))
  {
    // a grid of bin l over its lens range, node i at lim[l][0] + i
    // lim[l][2], both ends included. Set at every refill, not in the
    // rebuild block: the range moves with the lens photo-z shift and
    // stretch, and amax_lens widens to the source n(z)'s lower edge
    // when magnification bias is on (the redshift.random_shear tag)
    for (int l=0; l<nbin; l++) {
      lim[l][0] = amin_lens(l);
      lim[l][1] = amax_lens(l);
      lim[l][2] = (lim[l][1] - lim[l][0])/((double) na - 1.);
    }

    // --- 2a. GUARDS AND WARM-UP ---

    // the k rows read the NFW kernel directly (header, item 2)
    if (like.halo_model[3] != HALO_PROFILE_NFW) {
      log_fatal("like.halo_model[3] = %d not supported", like.halo_model[3]);
      exit(1);
    }

    // every lazy table the threaded loops read is built here, on one
    // thread (header, Thread safety)
    halo_warmup(lim[0][0], exp(lim[nbin][0]), 0, 1);

    // PHYSICAL DERIVATION & LOGIC FLOW (P_gg and G02: header above)
    //   1. mass_tab, per mass node: M, weight, r_Delta,
    //      weighted dn/dlnM factor
    //   2. occ_tab, per (bin, mass node): occupation N_s and f_c N_c
    //   3. per a row, threaded: sigma_cb(M,a), its mass slope, the
    //      nu-independent f(nu) half, n_gal, b_gal
    //   4. thread scratch a_tab, per node of one a row: c_g, r_s,g,
    //      logs, weights W2, W1
    //   5. per k: G02 = sum_q ug (W2 ug + W1); table = ln P_gg

    // --- 2b. PER MASS NODE, SERIAL ---

    // The factors independent of scale factor and lens bin.
    const double rho_m     = cosmology.rho_crit * cosmology.Omega_m;
    const double rho_delta = Delta * rho_m;
    // The cb density normalizes dn/dlnM (POWER SPECTRA banner).
    const double rho_hmf   = cosmology.rho_crit * omega_halo_field();

    // mass_tab rows 2-3: r_Delta from M = (4 pi/3) Delta rho_m r_Delta^3
    // and weight (rho_cb/M). The mass slope is evaluated at each a.
    for (int q=0; q<nnode; q++) {
      const double m = mass_tab[0][q];
      mass_tab[2][q] = pow(3./(4.0*M_PI)*(m/rho_delta), 1./3.);
      mass_tab[3][q] = mass_tab[1][q]*(rho_hmf/m);
    }

    // --- 2c. PER (BIN, MASS NODE): OCCUPATION, SERIAL ---

    // occupation at a placeholder a = amin: HOD_nc, HOD_ns only range-check a
    for (int l=0; l<nbin; l++) {
      // gc > 0: the satellite profile u_g needs c_g = gc c > 0; checked
      // for every bin at once
      if (!(nuisance.gc[l] > 0)) {
        log_fatal("galaxy concentration factor gc[%d] = %g must be > 0",
                  l, nuisance.gc[l]);
        exit(1);
      }

      const double fc = HOD_fc(l);

      for (int q=0; q<nnode; q++) {
        const double m = mass_tab[0][q];
        occ_tab[l][0][q] = HOD_ns(m, lim[l][0], l);    // N_s
        occ_tab[l][1][q] = fc*HOD_nc(m, lim[l][0], l); // f_c N_c
      }
    }

    // --- 2d. (BIN, a ROW) PAIRS COLLAPSED AND THREADED ---
    // Each (bin, a row) pair is one iteration, as in p_gm: it fills its
    // thread's scratch, sums the 1-halo terms over the mass nodes
    // serially and writes table[l][i][*] only.
    // Rounding can put the last sample one ulp beyond the lens grid,
    // where ngal returns zero. Clamp that overshoot without shifting
    // interior nodes. Check the denominators before the parallel work.
    for (int l=0; l<nbin; l++) {
      for (int i=0; i<na; i++) {
        const double ai = fmin(lim[l][1], lim[l][0] + i*lim[l][2]);
        if (!(ngal(l, ai) > 0.0)) {
          log_fatal("p_gg: non-positive galaxy density at a=%g", ai);
          exit(1);
        }
      }
    }
    int bad_sum = 0;
    #pragma omp parallel for collapse(2) schedule(static) reduction(|:bad_sum)
    for (int l=0; l<nbin; l++) {
      for (int i=0; i<na; i++) {
        const double gc = nuisance.gc[l];

        const double ai = fmin(lim[l][1], lim[l][0] + i*lim[l][2]);

        // The nu-independent Tinker f(nu) half, and the mean
        // galaxy density and bias of this a row
        const fnu_params fnu_pars = fnu_params_at(ai);
        const double     n_gal    = ngal(l, ai);
        const double     b_gal    = bgal(l, ai);

        // thread-private scratch: this (bin, a-row) iteration fills
        // it and consumes it in its own k loop; restrict: each row is
        // reached only through its pointer, no reload after libm calls
        double** const wsp   = a_tab[halo_worker_index()];
        double** const k_wsp = k_tab[halo_worker_index()];
        double* restrict conc_gal = wsp[0];
        double* restrict ln1c_gal = wsp[1];
        double* restrict r_sg     = wsp[2];
        double* restrict lnrsg    = wsp[3];
        double* restrict w2       = wsp[4];
        double* restrict w1       = wsp[5];

        // per (a, node): c_g, r_s,g, their logs, and the weights W2, W1
        // with 1/m(c_g) folded in
        for (int q=0; q<nnode; q++) {
          const double m  = mass_tab[0][q];
          const double nu = delta_c/sqrt(sigma2(m, ai));

          // c_g = gc c, with m(c_g) = ln(1+c_g) - c_g/(1+c_g)
          const double cg    = conc(m, ai)*gc;
          const double ln1cg = log1p(cg);
          const double mcg   = ln1cg - cg/(1.0 + cg);

          // dn_halo = quadrature weight x dn/dlnM (Tinker); n_sat = N_s
          const double dn_halo = mass_tab[3][q]*dlognudlogm(m, ai)
              *fnu_core(nu, &fnu_pars)*nu;
          const double n_sat   = occ_tab[l][0][q];

          conc_gal[q] = cg;
          ln1c_gal[q] = ln1cg;
          r_sg[q]     = mass_tab[2][q]/cg;
          lnrsg[q]    = log(r_sg[q]);
          w2[q]       = dn_halo*(n_sat/mcg)*(n_sat/mcg);
          w1[q]       = 2.0*dn_halo*(n_sat/mcg)*occ_tab[l][1][q];
        }

        // per k: the 1-halo sum on the coarse ln k grid only (the
        // expensive part: nnode NFW kernels per k), its log splined to
        // the dense grid, then ln P with the 2-halo term read exactly
        // at every dense node
        double* restrict ln_coarse = k_wsp[0];
        double* restrict curv      = k_wsp[1];
        double* restrict ln_dense  = k_wsp[2];

        const double dlnk      = lim[nbin][2];
        const double lnk_first = lim[nbin][0] - K_PAD*k_step*dlnk;

        for (int ck=0; ck<n_coarse; ck++) {
          const double lnk = lnk_first + ck*k_step*dlnk;
          const double kj  = exp(lnk);

          double g02 = 0.0;
          // scalar: for q = 0..nnode-1, add
          //   ug(q)*(w2[q]*ug(q) + w1[q]) to g02.
          // Sum ug*(w2*ug + w1), four nodes q, q+1, q+2, q+3 per step
          // (one per lane; nfw_um4 = nfw_um on each lane,
          // bitwise) into four-lane partial sums, added in a fixed lane
          // order (simd_horizontal_sum), then a scalar tail (summation
          // order as in p_gm)

          // k and ln k of this column in all four lanes
          const v4d vk   = simde_mm256_set1_pd(kj);   // k
          // Give every mass node this Fourier wavenumber's logarithm.
          const v4d vlnk = simde_mm256_set1_pd(lnk);  // ln k

          // the four-lane partial sums of g02, from zero
          v4d vg02 = simde_mm256_setzero_pd();

          int q = 0;
          for (; q<=nnode-4; q+=4) {
            // the four arguments of nfw_um at nodes q..q+3; scalar:
            //   nfw_um(&nfw_, conc_gal[q], kj*r_sg[q], lnk + lnrsg[q],
            //          ln1c_gal[q])

            // c_g, the galaxy concentrations of nodes q..q+3
            const v4d vconc_gal = simde_mm256_loadu_pd(conc_gal + q);

            // r_s,g of nodes q..q+3
            const v4d vrs_gal = simde_mm256_loadu_pd(r_sg + q);

            // k r_s,g
            const v4d vkrs_gal = simde_mm256_mul_pd(vk, vrs_gal);

            // ln r_s,g of nodes q..q+3
            const v4d vlnrs_gal = simde_mm256_loadu_pd(lnrsg + q);

            // ln(k r_s,g) = ln k + ln r_s,g
            const v4d vlnkrs_gal = simde_mm256_add_pd(vlnk, vlnrs_gal);

            // ln(1 + c_g) of nodes q..q+3
            const v4d vln1c_gal = simde_mm256_loadu_pd(ln1c_gal + q);

            // ug = u_g m(c_g) at nodes q..q+3
            const v4d vug = nfw_um4(&nfw_, vconc_gal, vkrs_gal,
                                    vlnkrs_gal, vln1c_gal);

            // the weights of nodes q..q+3
            const v4d vw2 = simde_mm256_loadu_pd(w2 + q);  // W2
            // Read the one-profile weight at the same four mass nodes.
            const v4d vw1 = simde_mm256_loadu_pd(w1 + q);  // W1

            // scalar: g02 += ug*(w2[q]*ug + w1[q])

            // W2 ug + W1, fused: satellite and central-satellite pairs
            const v4d vpair_weight = cosmo_fmadd4(vw2, vug, vw1);

            // ug (W2 ug + W1) + g02, lane by lane, fused
            vg02 = cosmo_fmadd4(vug, vpair_weight, vg02);
          }

          // lane 0 + lane 1 + lane 2 + lane 3 of the partial sums
          g02 = simd_horizontal_sum(vg02);

          // scalar tail: nnode not a multiple of four
          for (; q<nnode; q++) {
            const double ug = nfw_um(&nfw_, conc_gal[q], kj*r_sg[q],
                                     lnk + lnrsg[q], ln1c_gal[q]);
            g02 += ug*(w2[q]*ug + w1[q]);
          }

          // a 1-halo sum is a sum of positive terms; its log is splined
          if (!(g02 > 0)) {
            bad_sum = 1;
            break;
          }
          ln_coarse[ck] = log(g02);
        }

        if (bad_sum) {
          continue;
        }
        ln_k_spline_upsample(ln_coarse, n_coarse, k_step, K_PAD, dlnk,
                             Ntable.N_k_nlin, k_mult, curv, ln_dense);

        for (int j=0; j<Ntable.N_k_nlin; j++) {
          const double kj = exp(lim[nbin][0] + j*dlnk);
          const double g02 = exp(ln_dense[j]);

          table[l][i][j] = log(Pdelta(kj, ai)*b_gal*b_gal
                               + g02/(n_gal*n_gal));
        }
      }
    }

    if (bad_sum) {
      log_fatal("non-positive 1-halo sum in p_gg");
      exit(1);
    }

    // record the tags this table was built from
    cache[0] = cosmology.random;
    cache[1] = Ntable.random;
    cache[2] = nuisance.random_galaxy_bias;
    cache[3] = redshift.random_clustering;
    cache[4] = nuisance.random_photoz_clustering;
    cache[5] = redshift.random_shear;
    memcpy(cached_hm, like.halo_model, sizeof cached_hm);
  }

  // --- 3. BILINEAR TABLE READ ---

  // bin ni's ln P, read bilinearly and exponentiated; 0 outside its a range
  if (a < lim[ni][0] || a > lim[ni][1]) {
    return 0.0;
  }

  return exp(interpol2d(table[ni],
                        na, lim[ni][0], lim[ni][1], lim[ni][2], a,
                        Ntable.N_k_nlin, lim[nbin][0], lim[nbin][1],
                        lim[nbin][2], log(k)));
}



// ============================================================================
// [SECTION] MISCELLANEOUS
// ============================================================================

// b_gal of lens bin ni at one scale factor, integrated directly: the
// bgal integral of the hod_tables header with the same Gauss-Legendre
// ladder, n_gal and the bias-weighted sum from one node loop. set_HOD
// runs bin by bin, before the other bins' HOD may be set, so it cannot
// read the all-bin hod_ tables.
static double hod_bgal_direct(
    const int ni,   // lens bin
    const double a  // scale factor, 0 < a < 1
  )
{
  // PHYSICAL DERIVATION & LOGIC FLOW
  //   b_gal = (1/n_gal) int dlnM dn/dlnM b(nu) <N|M>, one Gauss-Legendre
  //   sum over ln M:
  //   1. nu = delta_c/sigma_cb(M,a); occupation <N|M> = f_c N_c + N_s
  //   2. dn_gal = weight (rho_hmf/M) dlnnu/dlnM <N|M> f(nu) nu, the node's
  //      share of the galaxy number density (Tinker dn/dlnM)
  //   3. n_gal = sum_q dn_gal; bn_gal = sum_q b(nu) dn_gal
  //   4. return b_gal = bn_gal/n_gal

  // --- 1. CONFIGURATION: NODE COUNT AND MASS RANGE ---

  // Gauss-Legendre node count: one of the predefined GSL rules, stepped
  // up by Ntable.high_def_integration
  const int high_def = abs(Ntable.high_def_integration);

  int nnode;
  if (0 == high_def) {
    nnode = 128;
  }
  else if (1 == high_def) {
    nnode = 256;
  }
  else if (2 == high_def) {
    nnode = 512;
  }
  else {
    nnode = 1024;
  }

  // ln M from two decades below the bin's lg M_min to limits.halo_m[RANGE_MAX]
  const double lnMmin = log(10.0)*(nuisance.hod[ni][0] - 2.);
  const double lnMmax = log(limits.halo_m[RANGE_MAX]);

  // --- 2. COSMOLOGY AND HOD FACTORS AT THIS SCALE FACTOR ---

  // Cold matter plus baryons supply the mass-function density rho_cb.
  // The total-matter density belongs to the lensing weights instead.
  const double rho_hmf = cosmology.rho_crit * omega_halo_field();

  // the nu-independent halves of the Tinker mass function f(nu) and the
  // halo bias b(nu), frozen at this scale factor
  const fnu_params   fnu_pars   = fnu_params_at(a);
  const hb1nu_params hb1nu_pars = hb1nu_params_at(a);

  const double fc = HOD_fc(ni);

  // --- 3. GAUSS-LEGENDRE SUM OVER MASS NODES ---

  gsl_integration_glfixed_table* gl_table = malloc_gslint_glfixed(nnode);

  double n_gal  = 0.0; // sum of dn_gal: the galaxy number density
  double bn_gal = 0.0; // sum of b(nu) dn_gal: the bias-weighted density

  for (int q=0; q<nnode; q++) {
    // node q of the rule mapped onto [lnMmin, lnMmax], and its weight
    double lnM;
    double weight;
    gsl_integration_glfixed_point(lnMmin, lnMmax, q, &lnM, &weight, gl_table);

    // peak height and mean occupation <N|M> at this node's mass
    const double m          = exp(lnM);
    const double nu         = delta_c/sqrt(sigma2(m, a));
    const double occupation = fc*HOD_nc(m, a, ni) + HOD_ns(m, a, ni);

    // the node's share of the galaxy number density:
    // dn_gal = weight x dn/dlnM x <N|M>
    const double dn_gal =
        weight*(rho_hmf/m)*dlognudlogm(m, a)*occupation
            *fnu_core(nu, &fnu_pars)*nu;

    n_gal  += dn_gal;
    bn_gal += dn_gal*hb1nu_core(nu, &hb1nu_pars);
  }

  gsl_integration_glfixed_table_free(gl_table);

  // --- 4. MEAN BIAS: WEIGHTED SUM OVER NUMBER SUM ---

  return bn_gal/n_gal;
}


// ---------------------------------------------------------------------------
// Built-in HOD of lens bin ni: writes the Coupon et al. 2012 fits below
// into nuisance.hod[ni][0..5], sets nuisance.gc[ni] = 1 and stores the
// bin's mean galaxy bias b_g at its mean redshift zmean(ni) in
// nuisance.gb[0][ni].
//
// b_g comes from hod_bgal_direct, a direct integral at one scale factor:
// set_HOD runs bin by bin, so it cannot read the all-bin hod_ tables.
//
// Cache invalidation:
//   set_HOD draws a new nuisance.random_galaxy_bias after updating the
//   HOD, concentration and mean galaxy bias, invalidating the HOD and
//   galaxy-bias caches for C and C++ callers alike.
//
// Parameters:
//   ni - lens bin, 0 <= ni <= 4 (the five redshift slices of the table);
//        other values abort
//
// ---------------------------------------------------------------------------
void set_HOD(const int ni)
{
  if (ni < 0 || ni >= redshift.clustering_nbin || ni > 4) {
    log_fatal("set_HOD: invalid lens bin ni = %d", ni);
    exit(1);
  }
  const double z = zmean(ni);
  const double a = 1.0/(z + 1.0);

  // Five-parameter HOD of Zehavi et al. 2011 (1005.2413 Eq. 7) plus f_c:
  // hod[ni][] = {lg M_min, sigma_lgM, lg M_1, lg M_0, alpha, f_c}
  // nuisance.gc[ni] = f_g, the galaxy concentration factor of u_g:
  // c_g(M) = f_g c(M)

  // Values from Coupon et al. 2012 (1107.0616), Table B.1: all galaxies
  // with M_g - 5 log h < -21.8, one row per redshift slice (0.2-0.4,
  // 0.4-0.6, 0.6-0.8, 0.8-1.0, 1.0-1.2 for bins 0-4). The table's
  // columns run lg M_min, lg M_1, lg M_0, sigma_lgM, alpha; masses in
  // M_sun/h.
  switch (ni)
  {
    case 0:
    {
      nuisance.hod[0][0] = 13.17;
      nuisance.hod[0][1] = 0.39;
      nuisance.hod[0][2] = 14.53;
      nuisance.hod[0][3] = 11.09;
      nuisance.hod[0][4] = 1.27;
      nuisance.hod[0][5] = 1.00;
      nuisance.gb[0][ni] = hod_bgal_direct(ni, a);
      break;
    }
    case 1:
    {
      nuisance.hod[1][0] = 13.18;
      nuisance.hod[1][1] = 0.30;
      nuisance.hod[1][2] = 14.47;
      nuisance.hod[1][3] = 10.93;
      nuisance.hod[1][4] = 1.36;
      nuisance.hod[1][5] = 1.00;
      nuisance.gb[0][ni] = hod_bgal_direct(ni, a);
      break;
    }
    case 2:
    {
      nuisance.hod[2][0] = 12.96;
      nuisance.hod[2][1] = 0.38;
      nuisance.hod[2][2] = 14.10;
      nuisance.hod[2][3] = 12.47;
      nuisance.hod[2][4] = 1.28;
      nuisance.hod[2][5] = 1.00;
      nuisance.gb[0][ni] = hod_bgal_direct(ni, a);
      break;
    }
    case 3:
    {
      nuisance.hod[3][0] = 12.80;
      nuisance.hod[3][1] = 0.33;
      nuisance.hod[3][2] = 13.94;
      nuisance.hod[3][3] = 12.15;
      nuisance.hod[3][4] = 1.52;
      nuisance.hod[3][5] = 1.00;
      nuisance.gb[0][ni] = hod_bgal_direct(ni, a);
      break;
    }
    case 4:
    { // the 1.0 < z < 1.2 row
      nuisance.hod[4][0] = 12.62;
      nuisance.hod[4][1] = 0.30;
      nuisance.hod[4][2] = 13.79;
      nuisance.hod[4][3] = 8.67;
      nuisance.hod[4][4] = 1.50;
      nuisance.hod[4][5] = 1.00;
      nuisance.gb[0][ni] = hod_bgal_direct(ni, a);
      break;
    }
    default:
    {
      log_fatal("no HOD parameters specified to initialize bin %d\n", ni);
      exit(1);
    }
  }

  // galaxies trace the halo concentration by default: the satellite
  // profile u_g is the NFW transform at c_g = gc[ni] c(M), and p_gm and
  // p_gg abort unless gc[ni] > 0
  nuisance.gc[ni] = 1.0;
  nuisance.random_galaxy_bias = cosmolike_next_tag();

  log_debug("HOD: bin %d; <z> %.2f; <b_g> %.2f", ni, z, nuisance.gb[0][ni]);
}
