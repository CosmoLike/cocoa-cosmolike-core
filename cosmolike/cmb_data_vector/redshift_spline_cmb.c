#include "cosmolike/cmb_data_vector/redshift_spline_cmb.h"
#include "cosmolike/basics.h"
#include "cosmolike/cosmo3D.h"
#include "cosmolike/redshift_spline.h"
#include "cosmolike/structs.h"
#include "log.c/src/log.h"
#include <stdint.h>
#include <math.h>
#include <stdlib.h>


// ---------------------------------------------------------------------------
// Lensing efficiency of the CMB source plane.
//
//   g_cmb(a) = f_K(chi_cmb - chi(a)) / f_K(chi_cmb)
//
// with chi_cmb = chi(a = 1/1091), the comoving distance to z = 1090, and
// f_K the curvature-dependent comoving angular diameter distance. The
// single-source analog of g_tomo; it enters the CMB lensing convergence
// kernel W_k.
//
// Cache invalidation:
// chi_cmb and f_K(chi_cmb) are recomputed when
// cosmology.random changes. The first call after a cosmology change must
// happen outside OpenMP regions.
//
// Parameters:
//   a - scale factor
//
// Returns:
//   g_cmb(a) (dimensionless).
// ---------------------------------------------------------------------------
double g_cmb(double a)
{
  static uint64_t cache_cosmo_params;
  static double chi_cmb = 0.;
  static double fchi_cmb = 0.;

  if (0.0 == fchi_cmb || fdiff2(cache_cosmo_params, cosmology.random))
  {
    chi_cmb = chi(1./1091.);
    fchi_cmb = f_K(chi_cmb);
    cache_cosmo_params = cosmology.random;
  }

  return f_K(chi_cmb - chi(a))/fchi_cmb;
}
