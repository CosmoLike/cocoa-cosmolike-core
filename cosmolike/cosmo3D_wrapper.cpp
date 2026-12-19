#include "cosmolike/cosmo3D_wrapper.hpp"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include "cosmolike/structs.h"
#include <spdlog/spdlog.h>
#include "cosmolike/cosmo3D.h"

namespace cosmolike_interface
{
// ---------------------------------------------------------------------------
// Diagnostic read of the smoothed linear variance sigma_field^2(M,a).
// The FFTLog tables in cosmo3D.c integrate each field's spectrum at
// each scale factor. The field also chooses the mean density in the
// Lagrangian relation M = (4 pi/3) rho_field R^3.
//
// Cache invalidation:
// none here; the cached table rebuilds on cosmology.random /
// Ntable.random as usual.
//
// Parameters:
//   M     - halo mass in M_sun/h
//   a     - scale factor in [limits.a_min, 1]
//   field - HALO_FIELD_MATTER (0) for total matter; HALO_FIELD_CB (1)
//           for cold dark matter plus baryons (halo_model/halo.h)
//
// Returns:
//   sigma_field^2(M,a), dimensionless. This diagnostic selection does
//   not change halo statistics, which always use the cb field.
// ---------------------------------------------------------------------------
double compute_sigma2(
    const double M,   // mass in M_sun/h
    const double a,   // scale factor
    const int field  // total matter (0) or cold dark matter + baryons (1)
  )
{
  return sigma2_field(M, a, field);
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// HALO-MODEL INPUTS FROM cosmo3D.c
//
// The halo model is built on top of these; the unit tests compare the
// halo-model spectra against them on large scales, where the 2-halo
// term must reduce to them.
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Linear growth factor D(a), normalized to D(1) = 1.
//
// Calls cosmo3D.c growfac (interpolated from the growth table the
// likelihood hands over through set_growth in cosmo3D_interface.cpp).
//
// Parameters:
//   a - scale factor
//
// Returns:
//   D(a), dimensionless
// ---------------------------------------------------------------------------
double growfac_cpp(
    const double a   // scale factor
  )
{
  if (!cosmology.G || !(a > 0.0 && a <= 1.0) ||
      !std::isfinite(1.0/a)) {
    spdlog::critical("growfac_cpp requires a growth table and 0 < a <= 1");
    exit(1);
  }
  return growfac(a);
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Linear matter power spectrum at one (k, a).
//
// Calls cosmo3D.c p_lin (interpolated from the linear P(k, z) table the
// likelihood hands over).
//
// Parameters:
//   k - wavenumber in (c/H0)^-1 units (k[h/Mpc]*coverH0); k <= 0 aborts
//       (spdlog::critical + exit)
//   a - scale factor
//
// Returns:
//   P_lin(k, a) in (c/H0)^3 units
// ---------------------------------------------------------------------------
double p_lin_cpp(
    const double k,   // wavenumber in (c/H0)^-1
    const double a    // scale factor
  )
{
  if (!std::isfinite(k) || !(k/cosmology.coverH0 > 0.0) ||
      !std::isfinite(a) || !(a > 0.0 && a <= 1.0) || !std::isfinite(1.0/a)) {
    spdlog::critical("p_lin_cpp: invalid k = {} or a = {}", k, a);
    exit(1);
  }
  if (!cosmology.lnPL) {
    spdlog::critical("p_lin_cpp requires a linear power table");
    exit(1);
  }
  return p_lin(k, a);
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Matter power spectrum of the run mode at one (k, a): nonlinear
// (Halofit or emulator table) unless the run mode is linear.
//
// Calls cosmo3D.c Pdelta.
//
// Parameters:
//   k - wavenumber in (c/H0)^-1 units (k[h/Mpc]*coverH0); k <= 0 aborts
//       (spdlog::critical + exit)
//   a - scale factor
//
// Returns:
//   P(k, a) in (c/H0)^3 units
// ---------------------------------------------------------------------------
double Pdelta_cpp(
    const double k,   // wavenumber in (c/H0)^-1
    const double a    // scale factor
  )
{
  if (!std::isfinite(k) || !(k/cosmology.coverH0 > 0.0) ||
      !std::isfinite(a) || !(a > 0.0 && a <= 1.0) || !std::isfinite(1.0/a)) {
    spdlog::critical("Pdelta_cpp: invalid k = {} or a = {}", k, a);
    exit(1);
  }
  const bool linear = 0 == std::strcmp(pdeltaparams.runmode, "linear");
  if (linear ? !cosmology.lnPL : !cosmology.lnP) {
    spdlog::critical("Pdelta_cpp requires a power table for the run mode");
    exit(1);
  }
  return Pdelta(k, a);
}

}  // namespace cosmolike_interface
