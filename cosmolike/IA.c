#include <stdio.h>
#include <gsl/gsl_math.h>
#include <gsl/gsl_sf.h>

#include "basics.h"
#include "IA.h"
#include "cosmo3D.h"
#include "redshift_spline.h"
#include "structs.h"

#include "log.c/src/log.h"

// Layout of the IA nuisance array nuisance.ia[row][column] for each
// redshift model nuisance.IA (IA.h).
//
// IA_NLA_LF: the luminosity- and redshift-dependent NLA amplitude of
// Joachimi et al. 2011 (arXiv:1008.3491), averaged over the red-galaxy
// luminosity function and multiplied by the red fraction f_red.
//
// The high-redshift slope and the six luminosity-function nuisance
// parameters follow Krause, Eifler & Blazek 2016 (arXiv:1506.08730,
// Secs. 2.1, 4.1 and 5.1); see A_IA_Joachimi below.
//   ia[0][0] = A_ia          (also IA_REDSHIFT_EVOLUTION)
//   ia[0][1] = eta_ia        (also IA_REDSHIFT_EVOLUTION)
//   ia[0][2] = eta_ia_highz
//   ia[0][3] = beta_ia
//   ia[0][4] = LF_alpha
//   ia[0][5] = LF_P
//   ia[0][6] = LF_Q
//   ia[0][7] = LF_red_alpha
//   ia[0][8] = LF_red_P
//   ia[0][9] = LF_red_Q
// IA_REDSHIFT_EVOLUTION: one power law in (1+z)/(1+z0), shared by all
// source bins (1+z0 = nuisance.oneplusz0_ia)
//   ia[0][0] = A1 (A_ia), ia[0][1] = eta1 (eta_ia)
//   ia[1][0] = A2,        ia[1][1] = eta2   (tidal torquing)
//   ia[2][0] = b_TA                          (density weighting)
// IA_REDSHIFT_BINNING: one value per source bin n
//   ia[0][n] = A1, ia[1][n] = A2, ia[2][n] = b_TA
// A2 and b_TA multiply only the TATT one-loop terms.

// Luminosity-function (LF) coefficients of the IA_NLA_LF model, one row
// per galaxy population ([0] = red, [1] = all), columns
// { Phi_star, alpha, Mstar, Q, P } of a Schechter function:
//   Phi_star - normalization; it enters only the red/all ratio of
//              f_red_LF, so its unit cancels
//   alpha    - faint-end slope, dimensionless
//   Mstar    - characteristic r-band absolute magnitude, in h = 1 units
//              (M - 5 log10 h), at the pivot z = 0.1
//   Q        - luminosity evolution, M*(z) = Mstar - Q (z - 0.1)
//   P        - density evolution, Phi*(z) = Phi_star 10^(0.4 P z)
//
// The working copy LF_coefficients starts unset (Phi_star = -1, which
// f_red_LF and A_LF refuse) until set_LF_GAMA or set_LF_DEEP2 fills it.
enum { LF_RED, LF_ALL };
enum { LF_PHI_STAR, LF_ALPHA, LF_M_STAR, LF_Q_INDEX, LF_P_INDEX };
static double LF_coefficients[2][5] =
 { 
    {-1.,0.,0.,0.,0.},
    {-1.,0.,0.,0.,0.}
  }; //{ Phi_star, alpha, Mstar, Q, P} [0][] = red, [1][] = all

static const double LF_coefficients_GAMA[2][5] =
  {
    {1.11e-3,-0.57,-20.34,1.8,-1.2},
    {0.94e-3,-1.23,-20.70,0.7,1.8}
  }; // GAMA r-band LF, Loveday et al. 2012 (arXiv:1111.0166v2, Tab. 5)

static const double LF_coefficients_DEEP2[2][5] =
  {
    {1.11e-3,-0.57,-20.34,1.20,-1.15},
    {0.94e-3,-1.23,-20.70,1.23,-.3}
  }; // P, Q from the DEEP2 B-band LF (Faber et al. 2007), otherwise GAMA

// ---------------------------------------------------------------------------
// k+e corrections for early types (Poggianti 1997), restframe r band at
// z = 0.,0.1,..,3.0; interpolated from
// http://vizier.u-strasbg.fr/viz-bin/VizieR?-source=J/A%2BAS/122/399
// ---------------------------------------------------------------------------
static const double KE[31] =
  {
    0. ,   -0.018,  0.013,  0.043,  0.091,  0.236,  0.449,
    0.667,  0.827,  0.907,  0.916,  0.91 ,  0.932,  0.901,
    0.835,  0.735,  0.594,  0.427,  0.179, -0.025, -0.226,
   -0.423, -0.591, -0.754, -0.913, -1.061, -1.181, -1.301,
   -1.421, -1.541, -1.661
  };

// ---------------------------------------------------------------------------
// Fill the working table LF_coefficients with the GAMA coefficients
// (set_LF_GAMA) or with the DEEP2 evolution variant (set_LF_DEEP2).
//
// One of them must run before the IA_NLA_LF model is evaluated: f_red_LF
// and A_LF stop while LF_coefficients is unset.
//
// Side effects: overwrites the file-scope LF_coefficients and refreshes
// the IA cache key nuisance.random_ia, so tables keyed on it rebuild.
// ---------------------------------------------------------------------------
void set_LF_GAMA(void)
{
  for (int i = 0; i <5; i++)
  {
    LF_coefficients[0][i] = LF_coefficients_GAMA[0][i];
    LF_coefficients[1][i] = LF_coefficients_GAMA[1][i];
  }
  nuisance.random_ia = cosmolike_next_tag();
}

void set_LF_DEEP2(void)
{
  for (int i = 0; i <5; i++)
  {
    LF_coefficients[0][i] = LF_coefficients_DEEP2[0][i];
    LF_coefficients[1][i] = LF_coefficients_DEEP2[1][i];
  }
  nuisance.random_ia = cosmolike_next_tag();
}

// ---------------------------------------------------------------------------
// Absolute r-band magnitude, in h = 1 units, of a galaxy with apparent
// magnitude mag at scale factor a:
//
//   M = mag - 5 log10(d_L / 10 pc) - ke(z)
//     = mag - 5 log10(f_K(chi)/a * coverH0) - 25 - ke(z)
//
// d_L = f_K/a is the luminosity distance in c/H0 units; times
// coverH0 = c/H0 in Mpc/h it is in Mpc/h, and 25 = 5 log10(1 Mpc/10 pc).
// ke is the k+e correction of early types (table KE),
// interpolated linearly in z and held at z = 2.99 beyond the table end.
//
// ---------------------------------------------------------------------------
double M_abs(
    const double mag, // apparent galaxy magnitude
    const double a    // cosmic scale factor
  )
{ //in h = 1 units, incl. Poggianti 1997 k+e-corrections
  const double z = 1./a - 1.0 >= 3.0 ? 2.99 : 1./a - 1.0;
  const double ke = interpol1d(KE, 31, 0., 3.0, 0.1, z);
  struct chis chidchi = chi_all(a);
  const double fK = f_K(chidchi.chi);

  return mag - 5.0*log10(fK/a*cosmology.coverH0) - 25.0 - ke;
}

// ---------------------------------------------------------------------------
// Red fraction of the galaxies brighter than the survey limit mag at
// scale factor a: the red over the all-galaxy luminosity function, each
// integrated above the luminosity L_lim of mag.
//
// For a Schechter function Phi(L) dL = Phi* (L/L*)^alpha e^(-L/L*) dL/L*,
// the number density above L_lim is Phi* Gamma(alpha + 1, L_lim/L*):
//
//   f_red = Phi*_red Gamma(alpha_red + 1, x_red)
//           / (Phi*_all Gamma(alpha_all + 1, x_all)),
//   x = L_lim/L* = 10^(-0.4 (M_lim - M*(z))),  M_lim = M_abs(mag, a).
//
// gsl_sf_gamma_inc(s, x) is the unnormalized upper incomplete gamma
// function Gamma(s, x) = int_x^inf t^(s-1) e^(-t) dt. It accepts s <= 0,
// which the all-galaxy slope needs (alpha = -1.23 gives s = -0.23).
//
// The LF columns carry the nuisance shifts ia[0][4..9] (layout at the
// top of this file), and Phi*(z), M*(z) evolve as stated at
// LF_coefficients. Stops while no LF table is set.
// ---------------------------------------------------------------------------
double f_red_LF(
    const double mag, // apparent galaxy magnitude
    const double a    // cosmic scale factor
  )
{
  if (LF_coefficients[LF_RED][LF_PHI_STAR]< 0)
  {
    log_fatal("Missing Luminosity function");
    exit(1);
  }

  const double LF_alpha = nuisance.ia[IA_ROW_A1][4];
  const double LF_P = nuisance.ia[IA_ROW_A1][5];
  const double LF_Q = nuisance.ia[IA_ROW_A1][6];
  const double LF_red_alpha = nuisance.ia[IA_ROW_A1][7];
  const double LF_red_P = nuisance.ia[IA_ROW_A1][8];
  const double LF_red_Q = nuisance.ia[IA_ROW_A1][9];

  // r-band LF parameters, Tab. 5 in http://arxiv.org/pdf/1111.0166v2.pdf

  //red galaxies
  const double alpha_red = LF_coefficients[LF_RED][LF_ALPHA] + LF_red_alpha;
  const double Mstar_red = LF_coefficients[LF_RED][LF_M_STAR]; //in h = 1 units
  const double Q_red = LF_coefficients[LF_RED][LF_Q_INDEX] + LF_red_Q;
  const double P_red = LF_coefficients[LF_RED][LF_P_INDEX] + LF_red_P;
  const double Phistar_red = LF_coefficients[LF_RED][LF_PHI_STAR];

  double LF_red[3];
  LF_red[0] = Phistar_red*pow(10.0,0.4*P_red*(1./a-1));
  LF_red[1] = Mstar_red-Q_red*(1./a-1. -0.1);
  LF_red[2] = alpha_red;

  //all galaxies
  const double alpha = LF_coefficients[LF_ALL][LF_ALPHA] + LF_alpha;
  const double Mstar = LF_coefficients[LF_ALL][LF_M_STAR];
  const double Q = LF_coefficients[LF_ALL][LF_Q_INDEX] + LF_Q;
  const double P = LF_coefficients[LF_ALL][LF_P_INDEX] + LF_P;
  const double Phistar = LF_coefficients[LF_ALL][LF_PHI_STAR];

  double LF_all[3];
  LF_all[0] = Phistar*pow(10.0,0.4*P*(1./a-1));
  LF_all[1] = Mstar -Q*(1./a-1. - 0.1);
  LF_all[2] = alpha;

  const double Mlim = M_abs(mag,a); //also in h = 1 units

  return LF_red[0]/LF_all[0]*
    gsl_sf_gamma_inc(LF_red[2]+1, pow(10.0,-0.4*(Mlim-LF_red[1])))/
    gsl_sf_gamma_inc(LF_all[2]+1, pow(10.0,-0.4*(Mlim-LF_all[1])));
}

// ---------------------------------------------------------------------------
// Mean luminosity scaling <(L/L_0)^beta> of the red galaxies brighter
// than the survey limit mag at scale factor a, for a Schechter LF:
//
//   <(L/L_0)^beta> = (L* / L_0)^beta Gamma(alpha + beta + 1, x)
//                    / Gamma(alpha + 1, x),   x = L_lim/L*,
//
// with beta = ia[0][3], the red-galaxy alpha and M*(z) of f_red_LF, and
// the pivot L_0 at M_0 = -22 (h = 1 units; Joachimi et al. 2011).
// Luminosities are 10^(-0.4 M) in arbitrary units, which cancel in the
// ratios. Stops while no LF table is set.
// ---------------------------------------------------------------------------
double A_LF(
    double mag, // apparent survey magnitude
    double a    // cosmic scale factor
  )
{ // averaged (L/L_0)^beta over red galaxy LF
  if (LF_coefficients[LF_RED][LF_PHI_STAR]< 0)
  {
    log_fatal("Missing Luminosity function");
    exit(1);
  }

  const double beta_ia = nuisance.ia[IA_ROW_A1][3];
  const double LF_red_alpha = nuisance.ia[IA_ROW_A1][7];
  const double LF_red_Q = nuisance.ia[IA_ROW_A1][9];

  // r-band LF parameters, Tab. 5 in http://arxiv.org/pdf/1111.0166v2.pdf

  //red galaxies
  const double alpha_red = LF_coefficients[LF_RED][LF_ALPHA] + LF_red_alpha;
  const double Mstar_red = LF_coefficients[LF_RED][LF_M_STAR]; //in h = 1 units
  const double Q_red = LF_coefficients[LF_RED][LF_Q_INDEX] + LF_red_Q;

  const double Mstar_z = Mstar_red-Q_red*(1./a-1. -.1);
  const double Mlim = M_abs(mag, a);
  const double Lstar = pow(10.0, -0.4*Mstar_z);
  const double L_ratio = pow(10.0, -0.4*(Mlim - Mstar_z));
  const double L0 = pow(10.0, -0.4*(-22.)); // all in h = 1 units
  return pow(Lstar/L0, beta_ia)*
    gsl_sf_gamma_inc(alpha_red + beta_ia + 1, L_ratio)/
    gsl_sf_gamma_inc(alpha_red + 1, L_ratio);
}

// ---------------------------------------------------------------------------
// Return 1 if the all-galaxy and red-galaxy LF parameters (with their
// nuisance shifts) are unphysical for the source sample, 0 otherwise
// (the rejection of Krause, Eifler & Blazek 2016, Sec. 5.1).
//
// The scan starts at a = 1/(1 + zmax) + 0.005, with
// zmax = redshift.shear_zdist_zall[RANGE_MAX].
//
// It fails when, at that starting a, the survey limit survey.m_lim maps
// to an absolute magnitude brighter than M*(z) of either LF, or when
// f_red > 1 at any a from there to a = 1 in steps of 0.01.
// ---------------------------------------------------------------------------
int check_LF(void)
{
  if (LF_coefficients[LF_RED][LF_PHI_STAR] < 0) {
    log_fatal("Missing luminosity function");
    exit(1);
  }
  const double LF_Q = nuisance.ia[IA_ROW_A1][6];
  const double LF_red_Q = nuisance.ia[IA_ROW_A1][9];

  (void) nz_source_photoz(0.0, 0);
  double a = 1./(1. + redshift.shear_zdist_zall[RANGE_MAX]) + 0.005;
  
  const double M_lim = M_abs(survey.m_lim, a);

  const double Mstar_all =
    LF_coefficients[LF_ALL][LF_M_STAR]
      - (LF_coefficients[LF_ALL][LF_Q_INDEX] + LF_Q)*(1./a-1. - 0.1);

  const double Mstar_red =
    LF_coefficients[LF_RED][LF_M_STAR]
      - (LF_coefficients[LF_RED][LF_Q_INDEX] + LF_red_Q)*(1./a-1. - 0.1);

  if (a < 1. && (M_lim < Mstar_all || M_lim < Mstar_red)) {
    return 1;
  }
  while (a < 1.) {
    if (f_red_LF(survey.m_lim,a) > 1.0) {
      return 1;
    }
    a += 0.01;
  }

  return 0;
}

// ---------------------------------------------------------------------------
// IA_NLA_LF amplitude at scale factor a (Joachimi et al. 2011; Krause,
// Eifler & Blazek 2016):
//
//   A(z) = A_ia <(L/L_0)^beta> f_red ((1 + z)/(1 + z0))^eta_ia
//          * ((1 + z)/(1 + z_hi))^eta_ia_highz   (for z > z_hi only)
//
// with z_hi = highz = 0.75, 1 + z0 = nuisance.oneplusz0_ia, and the
// luminosity terms of A_LF and f_red_LF at the survey limit
// survey.m_lim. The extra slope eta_ia_highz above z_hi carries the
// uncertainty of extrapolating the redshift scaling to high z.
// A C caller changing survey.m_lim must refresh nuisance.random_ia
// so cached spectra use the new luminosity threshold.
// ---------------------------------------------------------------------------
double A_IA_Joachimi(const double a)
{
  const double highz = 0.75;
  const double z = 1.0/a - 1.0;

  const double A_ia = nuisance.ia[IA_ROW_A1][0];
  const double eta_ia = nuisance.ia[IA_ROW_A1][1];
  const double eta_ia_highz = nuisance.ia[IA_ROW_A1][2];

  // A_0* < (L/L_0)^beta > *f_red
  const double A_red = A_ia*A_LF(survey.m_lim, a)*f_red_LF(survey.m_lim, a);

  if (a < 1./(1.+ highz))
  { // z > highz, factor in uncertainty in extrapolation of redshift scaling
    return A_red*pow((1.0 + z)/nuisance.oneplusz0_ia, eta_ia)*
      pow((1.0 + z)/(1.0 + highz), eta_ia_highz);
  }
  else
  { //standard redshift scaling
    return A_red*pow((1.0 + z)/nuisance.oneplusz0_ia, eta_ia);
  }
}

// ---------------------------------------------------------------------------
// Linear (tidal alignment, NLA) IA amplitude of source bins n1 and n2 at
// scale factor a:
//
//   res[i] = A1(z, n_i) * Omega_m * c1rhocrit_ia / D(a),   i = 0, 1
//
// with D(a) = growfac_a, the linear growth factor normalized to D(1) = 1,
// and c1rhocrit_ia the dimensionless product Cbar1 rho_crit of the
// SuperCOSMOS normalization (Bridle & King 2007). A1 by nuisance.IA, with
// the parameters listed at the top of this file:
//
//   NO_IA                   0
//   IA_NLA_LF               A_IA_Joachimi(a), the same for both bins
//   IA_REDSHIFT_BINNING     ia[0][n_i]
//   IA_REDSHIFT_EVOLUTION   ia[0][0] * ((1+z)/(1+z0))^ia[0][1]
//
// The 1/D(a) keeps the alignment at its formation value: the shapes
// respond to the tidal field at formation, while the density field they
// are correlated with keeps growing as D(a).
//
// The returned amplitude is positive for A1 > 0. Blazek et al. 2019
// (arXiv:1708.09247) write the coefficient of the tidal field as
// C1 = -A1 Cbar1 rho_crit Omega_m / D: galaxies align radially towards
// overdensities, opposite to the tangential lensing shear.
//
// The callers apply that minus sign: they subtract W_source * IA_A1_Z1
// from the lensing kernel (cosmo2D.c,
// cluster_data_vector/cosmo2D_cluster.c, covariances/).
//
// The sign convention differs from C1_TA of the original CosmoLike TATT
// code (cosmo2D_fullsky_TATT.c, not part of this library), which
// carried the sign itself.
//
// ---------------------------------------------------------------------------
void IA_A1_Z1Z2(
    const double a,         // scale factor, a > 0
    const double growfac_a, // D(a), normalized to D(1) = 1
    const int n1,           // source tomographic bin indices
    const int n2,           // source tomographic bin indices
    double res[2]           // output: res[0] for bin n1, res[1] for bin n2
  )
{ 
  if (!isfinite(a) || a <= 0 || !isfinite(growfac_a) || growfac_a <= 0) {
    log_fatal("Invalid scale factor %g or linear growth %g", a, growfac_a);
    exit(1);
  }

  double A_Z1 = 0.0;
  double A_Z2 = 0.0;
  
  switch(nuisance.IA)
  {
    case NO_IA:
    {
      A_Z1 = 0.0;
      A_Z2 = 0.0;
      break;
    }

    case IA_NLA_LF:
    {
      A_Z1 = A_IA_Joachimi(a);
      A_Z2 = A_Z1;
      break;
    }

    case IA_REDSHIFT_BINNING:
    {
      if (n1 < 0 || n1 >= redshift.shear_nbin ||
          n2 < 0 || n2 >= redshift.shear_nbin) {
        log_fatal("Invalid source bins %d, %d", n1, n2);
        exit(1);
      }
      A_Z1 = nuisance.ia[IA_ROW_A1][n1];
      A_Z2 = nuisance.ia[IA_ROW_A1][n2];
      break;
    }

    case IA_REDSHIFT_EVOLUTION:
    {
      const double A_IA = nuisance.ia[IA_ROW_A1][0];
      const double eta  = nuisance.ia[IA_ROW_A1][1];
      A_Z1 = A_IA*pow((1.0/a)/nuisance.oneplusz0_ia, eta);
      A_Z2 = A_Z1;
      break;
    }

    default:
    {
      log_fatal("nuisance.IA = %d not supported", nuisance.IA);
      exit(1);
    }
  }
  
  const double prefactor = cosmology.Omega_m*nuisance.c1rhocrit_ia/growfac_a;
  res[0] = A_Z1 * prefactor;
  res[1] = A_Z2 * prefactor;
}

// IA_A1_Z1Z2 for one bin: the linear amplitude of source bin n1
double IA_A1_Z1(
    const double a,         // cosmic scale factor
    const double growfac_a, // linear growth factor at a
    const int n1            // first source bin
  )
{
  double res[2];
  IA_A1_Z1Z2(a, growfac_a, n1, n1, res);
  return res[0];
}

// ---------------------------------------------------------------------------
// Tidal-torquing (TATT) IA amplitude of source bins n1 and n2 at scale
// factor a:
//
//   res[i] = A2(z, n_i) * Omega_m * c1rhocrit_ia / D(a)^2,   i = 0, 1
//
// with one 1/D per power of the tidal field in the quadratic term. A2 by
// nuisance.IA: 0 (NO_IA), ia[1][n_i] (IA_REDSHIFT_BINNING),
// ia[1][0] * ((1+z)/(1+z0))^ia[1][1] (IA_REDSHIFT_EVOLUTION); IA_NLA_LF
// has no torquing amplitude and stops with an error.
//
// Blazek et al. 2019 (arXiv:1708.09247) write the coefficient of the
// quadratic tidal field as C2 = 5 A2 Cbar1 rho_crit Omega_m^2
// / (Omega_m,fid D^2), positive for A2 > 0 (no minus sign, unlike C1).
//
// This amplitude leaves out the 5, which the callers apply (5 C2 in the
// terms linear in C2, 25 in the C2^2 term; cosmo2D.c,
// covariances/spectra_cov.c).
//
// It carries one power of Omega_m, the scaling the DES Y1 cosmic-shear
// analysis adopted for C1 and C2 alike (Troxel et al. 2018, as noted by
// Blazek et al. 2019). C2_TT of the original CosmoLike TATT code
// (cosmo2D_fullsky_TATT.c, not part of this library) included the 5.
//
// Parameters: as IA_A1_Z1Z2.
// ---------------------------------------------------------------------------
void IA_A2_Z1Z2(
    const double a,         // cosmic scale factor
    const double growfac_a, // linear growth factor at a
    const int n1,           // first source bin
    const int n2,           // second source bin
    double res[2]           // two alignment amplitudes
  )
{
  if (!isfinite(a) || a <= 0 || !isfinite(growfac_a) || growfac_a <= 0) {
    log_fatal("Invalid scale factor %g or linear growth %g", a, growfac_a);
    exit(1);
  }
  
  double A2_Z1 = 0.0;
  double A2_Z2 = 0.0;

  switch(nuisance.IA)
  {
    case NO_IA:
    {
      A2_Z1 = 0.0;
      A2_Z2 = 0.0;
      break;
    }

    case IA_NLA_LF:
    {
      log_fatal("IA_NLA_LF TT not supported");
      exit(1);      
    }

    case IA_REDSHIFT_BINNING:
    {
      if (n1 < 0 || n1 >= redshift.shear_nbin ||
          n2 < 0 || n2 >= redshift.shear_nbin) {
        log_fatal("Invalid source bins %d, %d", n1, n2);
        exit(1);
      }
      A2_Z1 = nuisance.ia[IA_ROW_A2][n1];
      A2_Z2 = nuisance.ia[IA_ROW_A2][n2];
      break;
    }

    case IA_REDSHIFT_EVOLUTION:
    {
      const double A_IA = nuisance.ia[IA_ROW_A2][0];
      const double eta  = nuisance.ia[IA_ROW_A2][1];
      A2_Z1 = A_IA*pow(1.0/(a*nuisance.oneplusz0_ia), eta);
      A2_Z2 = A2_Z1;
      break;
    } 

    default:
    {
      log_fatal("nuisance.IA = %d not supported", nuisance.IA);
      exit(1);  
    }
  }

  const double prefactor =
      cosmology.Omega_m*nuisance.c1rhocrit_ia/(growfac_a*growfac_a);
  res[0] = A2_Z1 * prefactor;
  res[1] = A2_Z2 * prefactor;
}

// IA_A2_Z1Z2 for one bin: the torquing amplitude of source bin n1
double IA_A2_Z1(
    const double a,         // cosmic scale factor
    const double growfac_a, // linear growth factor at a
    const int n1            // first source bin
  )
{
  double res[2];
  IA_A2_Z1Z2(a, growfac_a, n1, n1, res);
  return res[0];
}

// ---------------------------------------------------------------------------
// Density-weighting coefficient b_TA of source bins n1 and n2 (TATT). The
// tidal-alignment term weighted by the local density, C1delta (delta s),
// has C1delta = b_TA C1 (Blazek et al. 2019, arXiv:1708.09247; b_TA = 1
// is pure density weighting of sources with linear bias 1).
//
// b_TA by nuisance.IA: 1 (NO_IA, where C1 = 0 anyway), ia[2][n_i]
// (IA_REDSHIFT_BINNING), ia[2][0] for every bin and redshift
// (IA_REDSHIFT_EVOLUTION); IA_NLA_LF stops with an error. a and
// growfac_a are unused.
// ---------------------------------------------------------------------------
void IA_BTA_Z1Z2(
    const double a __attribute__((unused)),         // cosmic scale factor
    const double growfac_a __attribute__((unused)), // linear growth factor at a
    const int n1,                                   // first source bin
    const int n2,                                   // second source bin
    double res[2]                                   // two alignment amplitudes
  )
{
  double BTA_Z1 = 0.0;
  double BTA_Z2 = 0.0;

  switch(nuisance.IA)
  {
    case NO_IA:
    {
      BTA_Z1 = 1.0;
      BTA_Z2 = 1.0;
      break;
    }

    case IA_NLA_LF:
    {
      log_fatal("IA_NLA_LF BTA not supported");
      exit(1);      
    }

    case IA_REDSHIFT_BINNING:
    {
      if (n1 < 0 || n1 >= redshift.shear_nbin ||
          n2 < 0 || n2 >= redshift.shear_nbin) {
        log_fatal("Invalid source bins %d, %d", n1, n2);
        exit(1);
      }
      BTA_Z1 = nuisance.ia[IA_ROW_BTA][n1];
      BTA_Z2 = nuisance.ia[IA_ROW_BTA][n2];
      break;
    }

    case IA_REDSHIFT_EVOLUTION:
    {
      BTA_Z1 = nuisance.ia[IA_ROW_BTA][0];
      BTA_Z2 = BTA_Z1;
      break;
    }

    default:
    {
      log_fatal("nuisance.IA = %d not supported", nuisance.IA);
      exit(1);  
    }
  }

  res[0] = BTA_Z1;
  res[1] = BTA_Z2;

  return;
}

// IA_BTA_Z1Z2 for one bin: b_TA of source bin n1
double IA_BTA_Z1(
    const double a,         // cosmic scale factor
    const double growfac_a, // linear growth factor at a
    const int n1            // first source bin
  )
{
  double res[2];
  IA_BTA_Z1Z2(a, growfac_a, n1, n1, res);
  return res[0];
}
