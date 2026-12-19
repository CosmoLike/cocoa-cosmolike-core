#include "cosmolike/cmb_data_vector/radial_weights_cmb.h"
#include "cosmolike/basics.h"
#include "cosmolike/cosmo3D.h"
#include "cosmolike/redshift_spline.h"
#include "cosmolike/structs.h"
#include "log.c/src/log.h"
#include <stdint.h>
#include <math.h>
#include <stdlib.h>
#include "cosmolike/cmb_data_vector/redshift_spline_cmb.h"


// ---------------------------------------------------------------------------
// CMB lensing convergence kernel.
//
//   W_k(a) = 1.5 * Omega_m * fK(chi(a))/a * g_cmb(a)
//
// with g_cmb(a) = f_K(chi_cmb - chi(a)) / f_K(chi_cmb), the lensing
// efficiency of the CMB source plane (see
// cmb_data_vector/redshift_spline_cmb.c). Distances in c/H0 units, so
// the (H0/c)^2 prefactor is unity.
//
// Parameters:
//   a  - scale factor, 0 < a < 1
//   fK - comoving angular diameter distance f_K(chi(a)) in c/H0 units
//
// Returns:
//   CMB convergence kernel value at a.
// ---------------------------------------------------------------------------
double W_k(double a, double fK)
{
  if (!(a>0) || !(a<1)) {
    log_fatal("a>0 and a<1 not true");
    exit(1);
  }
  return (1.5*cosmology.Omega_m*fK/a)*g_cmb(a);
}
