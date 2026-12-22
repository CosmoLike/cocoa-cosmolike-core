#include <assert.h>
#include <gsl/gsl_errno.h>
#include <gsl/gsl_sf.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "basics.h"
#include "bias.h"
#include "cosmo3D.h"
#include "redshift_spline.h"
#include "structs.h"

#include "log.c/src/log.h"

// ---------------------------------------------------------------------------
// Linear galaxy bias b1 of clustering bin ni at redshift z, by the model
// in like.galaxy_bias_model[GB_B1] (gb = nuisance.gb):
//
//   B1_PER_BIN             b1 = gb[0][ni]
//   B1_PER_BIN_EVOLV       b1 = gb[0][ni] (1 + z)/(1 + zmean(ni))
//   B1_PER_BIN_PASS_EVOLV  b1 = 1 + (gb[0][ni] - 1) D(z_c)/D(z)
//   B1_GROWTH_SCALING      b1 = gb[0][0]/D(z)
//   B1_POWER_LAW           b1 = gb[0][0] (1 + z)^gb[0][1]
//
// D is the linear growth factor (growfac, D(1) = 1) and z_c the center
// of the bin's redshift range. The passive model conserves the galaxy
// number (Fry 1996): b1 - 1 scales as 1/D(z) and equals gb[0][ni] - 1
// at z_c.
//
// The last two models read slots 0 (and 1) of row 0 only, one curve
// shared by all bins.
//
// Returns:
//   b1, dimensionless
// ---------------------------------------------------------------------------
double gb1(
    const double z, // redshift
    const int ni    // clustering bin index
  )
{ // g = galaxy, b1 = linear galaxy bias
  if (ni < -1 || ni >= redshift.clustering_nbin ||
      (-1 == ni && B1_GROWTH_SCALING != like.galaxy_bias_model[GB_B1] &&
                   B1_POWER_LAW != like.galaxy_bias_model[GB_B1]))
  {
    log_fatal("error in selecting bin number ni = %d", ni);
    exit(1);
  }

  double b1;

  switch(like.galaxy_bias_model[GB_B1])
  {
    case B1_PER_BIN:
    {
      b1 = nuisance.gb[GB_B1][ni];
      break;
    }

    case B1_PER_BIN_EVOLV:
    {
      b1 = nuisance.gb[GB_B1][ni] * ((1.0 + z) / (1. + zmean(ni)));
      break;
    }

    case B1_PER_BIN_PASS_EVOLV:
    {
      const double growth_ratio = growfac(1. / (z + 1.)) /
          growfac(1. / (1. + 0.5 * (
              redshift.clustering_zdist_z[RANGE_MIN][ni] +
              redshift.clustering_zdist_z[RANGE_MAX][ni])));
      
      b1 = (nuisance.gb[GB_B1][ni] - 1.) / growth_ratio + 1.;
      break;
    }

    case B1_GROWTH_SCALING:
    {
      b1 = nuisance.gb[GB_B1][0] / growfac(1. / (z + 1.));
      break;
    }

    case B1_POWER_LAW:
    {
      b1 = nuisance.gb[GB_B1][0] * pow(1 + z, nuisance.gb[GB_B1][1]);
      break;
    }

    default:
    {
      log_fatal("like.galaxy_bias_model[GB_B1] = %d not supported",
        like.galaxy_bias_model[GB_B1]);
      exit(1);  
    }
  }
  return b1;
}

// ---------------------------------------------------------------------------
// Quadratic galaxy bias b2 of clustering bin ni at redshift z, by the
// model in like.galaxy_bias_model[GB_B2]:
//
//   B2_PER_BIN   b2 = gb[1][ni]
//   B2_FROM_B1   b2 = 0.412 - 2.143 b1 + 0.929 b1^2 + 0.008 b1^3,
//                with b1 = gb1(z, ni)
//
// The second form is the fit of b2(b1) of Lazeyras et al. 2016
// (arXiv:1511.01096, Eq. 5.2).
//
// Returns:
//   b2, dimensionless
// ---------------------------------------------------------------------------
double gb2(
    const double z, // redshift
    const int ni    // clustering bin index
  )
{ // g = galaxy, b2 = non-linear galaxy bias
  if (ni < -1 || ni >= redshift.clustering_nbin ||
      (-1 == ni && B2_FROM_B1 != like.galaxy_bias_model[GB_B2]))
  {
    log_fatal("error in selecting bin number ni = %d", ni);
    exit(1);
  }

  double b2;

  switch(like.galaxy_bias_model[GB_B2])
  {
    case B2_PER_BIN:
    {
      b2 = nuisance.gb[GB_B2][ni];
      break;
    }

    case B2_FROM_B1:
    {
      // fitting formula from Lazeyras et al. 2016 (Eq. 5.2) - 1511.01096
      const double b1 = gb1(z, ni);
      b2 = 0.412 - 2.143 * b1 + 0.929 * b1 * b1 + 0.008 * b1 * b1 * b1;
      break;
    }

    default:
    {
      log_fatal("like.galaxy_bias_model[GB_B2] = %d not supported",
        like.galaxy_bias_model[GB_B2]);
      exit(1);  
    }
  }
  return b2;
}

// ---------------------------------------------------------------------------
// Tidal galaxy bias bs2 of clustering bin ni at redshift z, by the model
// in like.galaxy_bias_model[GB_BS2]:
//
//   BS2_PER_BIN   bs2 = gb[2][ni]
//   BS2_FROM_B1   bs2 = -(4/7)(b1 - 1),  b1 = gb1(z, ni)
//
// The second form is the coevolution value for a bias that is local in
// Lagrangian space (Saito et al. 2014, arXiv:1405.1447).
//
// Returns:
//   bs2, dimensionless
// ---------------------------------------------------------------------------
double gbs2(
    const double z, // redshift
    const int ni    // clustering bin index
  )
{
  if (ni < -1 || ni >= redshift.clustering_nbin ||
      (-1 == ni && BS2_FROM_B1 != like.galaxy_bias_model[GB_BS2]))
  {
    log_fatal("error in selecting bin number ni = %d", ni);
    exit(1);
  }

  double bs2;

  switch(like.galaxy_bias_model[GB_BS2])
  {
    case BS2_PER_BIN:
    {
      bs2 = nuisance.gb[GB_BS2][ni];
      break;
    }

    case BS2_FROM_B1:
    {
      bs2 = -4. / 7. * (gb1(z, ni) - 1.0); // arXiv:1405.1447
      break;
    }

    default:
    {
      log_fatal("like.galaxy_bias_model[GB_BS2] = %d not supported",
        like.galaxy_bias_model[GB_BS2]);
      exit(1);  
    }
  }
  return bs2;
}

// ---------------------------------------------------------------------------
// Third-order nonlocal galaxy bias b3 of clustering bin ni at redshift
// z, by the model in like.galaxy_bias_model[GB_B3NL]:
//
//   B3_PER_BIN   b3 = gb[3][ni]
//   B3_FROM_B1   b3 = b1 - 1,  b1 = gb1(z, ni)
//
// Convention. The bias expansion contains (b3/2) psi_3, and P_d1p3 is
// the spectrum of delta with psi_3. The P_d1p3 row of FPTbias.tab already
// contains the factor 32/315 of Saito et al. 2014 (arXiv:1405.1447):
//
//   P_d1p3(k) = 2 (32/315) sigma_3^2(k) P_lin(k),
//
// with sigma_3^2(k) the integral of that paper. The coevolution value of
// the paper is b3nl = (32/315)(b1 - 1), so the number returned here is
//
//   b3 = (315/32) b3nl,   with coevolution value b1 - 1.
//
// Multiply a b3nl from the literature by 315/32 before setting it.
//
// Returns:
//   b3, dimensionless
// ---------------------------------------------------------------------------
double gb3(
    const double z, // redshift
    const int ni    // clustering bin index
  )
{
  if (ni < -1 || ni >= redshift.clustering_nbin ||
      (-1 == ni && B3_FROM_B1 != like.galaxy_bias_model[GB_B3NL]))
  {
    log_fatal("error in selecting bin number ni = %d", ni);
    exit(1);
  }

  double b3;

  switch(like.galaxy_bias_model[GB_B3NL])
  {
    case B3_PER_BIN:
    {
      b3 = nuisance.gb[GB_B3NL][ni];
      break;
    }

    case B3_FROM_B1:
    {
      b3 = (gb1(z, ni) - 1.0);
      break;
    }

    default:
    {
      log_fatal("like.galaxy_bias_model[GB_B3NL] = %d not supported",
        like.galaxy_bias_model[GB_B3NL]);
      exit(1);  
    }
  }
  return b3;
}

// ---------------------------------------------------------------------------
// Magnification-bias coefficient of clustering bin ni, gb[4][ni]
// (BMAG_PER_BIN, the only model); z is unused. Dimensionless: the callers
// multiply the magnification kernel W_mag (radial_weights.c) by it.
//
// Returns:
//   the magnification-bias coefficient
// ---------------------------------------------------------------------------
double gbmag(
    const double z __attribute__((unused)), // redshift (unused)
    const int ni                            // clustering bin index
  )
{
  if (ni < 0 || ni >= redshift.clustering_nbin) {
    log_fatal("error in selecting bin number ni = %d", ni);
    exit(1);
  }

  double bmag;
  switch(like.galaxy_bias_model[GB_BMAG])
  {
    case BMAG_PER_BIN:
    {
      bmag = nuisance.gb[GB_BMAG][ni];
      break;
    }

    default:
    {
      log_fatal("like.galaxy_bias_model[GB_BMAG] = %d not supported",
        like.galaxy_bias_model[GB_BMAG]);
      exit(1);  
    }
  }
  return bmag;
}

// ---------------------------------------------------------------------------
// Coefficient bK of the higher-derivative term bK k^2 P(k) of clustering
// bin ni, gb[5][ni] (BK_PER_BIN, the only model); z is unused.
//
// With k in H0/c units, bK carries (c/H0)^2. set_nuisance_bias_fastpt
// (bias_interface.cpp) stores it without a unit conversion.
//
// Returns:
//   bK in (c/H0)^2
// ---------------------------------------------------------------------------
double gbK(
    const double z __attribute__((unused)), // redshift (unused)
    const int ni                            // clustering bin index
  )
{
  if (ni < 0 || ni >= redshift.clustering_nbin) {
    log_fatal("error in selecting bin number ni = %d", ni);
    exit(1);
  }

  double bK;
  switch(like.galaxy_bias_model[GB_BK])
  {
    case BK_PER_BIN:
    {
      bK = nuisance.gb[GB_BK][ni];
      break;
    }

    default:
    {
      log_fatal("like.galaxy_bias_model[GB_BK] = %d not supported",
        like.galaxy_bias_model[GB_BK]);
      exit(1);
    }
  }
  return bK;
}

// ---------------------------------------------------------------------------
// The redshift-space counterterm alpha_2 of clustering bin ni, in the
// convention of the full-shape analysis of Maus et al. 2024
// (arXiv:2404.07312).
//
// That analysis adds a counterterm field to the linear galaxy density
// in redshift space. Its alpha_2 part is
//
//   delta_CT = (1/2) f mu^2 alpha_2 k^2 delta_L,
//
// with mu the cosine between the wavevector and the line of sight, f
// the linear growth rate and delta_L the linear matter density. Twice
// its cross with the linear field (b1 + f mu^2) delta_L adds the power
//
//   P_CT = (b1 + f mu^2) f alpha_2 mu^2 k^2 P_lin(k, z).
//
// Published prior widths on alpha_2 are quoted in this convention.
// cosmo2D.c projects the term (has_alpha2_galaxies there).
//
// alpha_2 is one number per bin, with no redshift dependence inside the
// bin. It is stored in units of (c/H0)^2, the unit of 1/k^2 in this code;
// set_nuisance_bias_alpha2 (bias_interface.cpp) converts it from
// h^-2 Mpc^2.
// ---------------------------------------------------------------------------
double galpha2(const int ni)
{
  if (ni < 0 || ni > redshift.clustering_nbin - 1) {
    log_fatal("error in selecting bin number ni = %d", ni);
    exit(1);
  }
  return nuisance.gb[GB_ALPHA2][ni];
}

// ---------------------------------------------------------------------------
// The orientation-dependent selection coefficient A_sel of clustering
// bin ni (Hirata 2009, arXiv:0903.4929).
//
// Galaxy orientations follow the tidal field, and a selection that
// depends on orientation (an aperture flux cut, for example) then
// keeps more galaxies where the tidal field stretches them along the
// line of sight. At leading order the selected density gains
//
//   delta_g += A_sel (mu^2 - 1/3) delta_m,
//
// with mu the cosine between the wavevector and the line of sight.
// The term acts like b1 -> b1 - A_sel/3 and f -> f + A_sel in the
// linear redshift-space density; A_sel > 0 raises the apparent growth
// rate. cosmo2D.c projects it (has_selection_galaxies there).
//
// A_sel is one dimensionless number per bin, with no redshift
// dependence inside the bin; set_nuisance_bias_selection
// (bias_interface.cpp) sets it.
// ---------------------------------------------------------------------------
double gsel(const int ni)
{
  if (ni < 0 || ni > redshift.clustering_nbin - 1) {
    log_fatal("error in selecting bin number ni = %d", ni);
    exit(1);
  }
  return nuisance.gb[GB_ASEL][ni];
}

// ---------------------------------------------------------------------------
// Stop when any bin has A_sel != 0 in a path whose galaxy kernel has no
// selection term (the gs, gk and cluster-galaxy spectra and the
// covariance).
//
// The term needs the RSD row, which those paths do not carry; dropping
// it there would leave the spectra inconsistent with the gg ones.
// ---------------------------------------------------------------------------
void selection_unsupported(const char* where)
{
  for (int i=0; i<redshift.clustering_nbin; i++) {
    if (0.0 != nuisance.gb[GB_ASEL][i]) {
      log_fatal("A_sel != 0 (bin %d) is implemented in the gg spectra "
                "only, not in %s: set A_sel = 0 or leave these "
                "spectra out", i, where);
      exit(1);
    }
  }
}
