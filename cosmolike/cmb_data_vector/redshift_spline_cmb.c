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
// - chi(a) is the comoving distance in c/H0 units; f_K is the
//   curvature-dependent comoving angular diameter distance (same units).
// - chi_cmb = chi(a = 1/1091) is the distance to z_* = 1090: the
//   last-scattering surface, treated as a single source plane at a fixed
//   redshift (z_* does not vary with cosmology).
// - The single-source analog of g_tomo (redshift_spline.c); it enters
//   the CMB lensing convergence kernel W_k
//   (cmb_data_vector/radial_weights_cmb.c).
//
// At and behind the source plane, a <= 1/1091, g_cmb returns 0: there
// chi_cmb - chi(a) <= 0 and the lensing efficiency vanishes. The kk
// quadrature starts at limits.a_min, above 1/1091, so it never reaches
// that branch. A source distance f_K(chi_cmb) that is not finite and
// > 0 aborts: it is the denominator.
//
// Cache invalidation:
// chi_cmb and f_K(chi_cmb) are computed on the first call (fchi_cmb is
// still 0, even when cosmology.random is still 0) and recomputed when
// cosmology.random changes. The first call after a cosmology change must
// happen outside OpenMP regions.
//
// Parameters:
//   a - scale factor (0 < a < 1 in every caller)
//
// Returns:
//   g_cmb(a) (dimensionless).
// ---------------------------------------------------------------------------
double g_cmb(double a)
{
  if (!isfinite(a)) {
    log_fatal("g_cmb: scale factor must be finite");
    exit(1);
  }
  static uint64_t cache_cosmo_params;
  static double chi_cmb = 0.;
  static double fchi_cmb = 0.;

  if (!(a > 1./1091.)) {
    return 0.0;
  }
  if (0.0 == fchi_cmb || fdiff2(cache_cosmo_params, cosmology.random))
  {
    chi_cmb = chi(1./1091.);
    fchi_cmb = f_K(chi_cmb);
    if (!(fchi_cmb > 0.0) || !isfinite(fchi_cmb)) {
      log_fatal("invalid CMB source distance");
      exit(1);
    }
    cache_cosmo_params = cosmology.random;
  }

  return f_K(chi_cmb - chi(a))/fchi_cmb;
}
