#include <carma.h>
#include <armadillo>
#include <cmath>
#include <cstdlib>
#define SPDLOG_ACTIVE_LEVEL SPDLOG_LEVEL_DEBUG
#include <spdlog/spdlog.h>
#include <pybind11/pybind11.h>
#include <pybind11/pytypes.h>
namespace py = pybind11;
#include "cosmolike/basics_interface.hpp"
#include "cosmolike/cosmo3D.h"
#include "cosmolike/cosmo3D_wrapper.hpp"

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
//   M - halo mass in M_sun/h
//   a - scale factor in [limits.a_min, 1]
//   field - 0 for total matter; 1 for cold dark matter plus baryons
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
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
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

// ---------------------------------------------------------------------------
// Linear growth factor D(a), normalized to D(1) = 1.
//
// Calls cosmo3D.c growfac (interpolated from the growth table the
// likelihood hands over through set_cosmology).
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
//   k - wavenumber in (c/H0)^-1; k <= 0 aborts (spdlog::critical + exit)
//   a - scale factor
//
// Returns:
//   P_lin(k, a) in (c/H0)^3
// ---------------------------------------------------------------------------
double p_lin_cpp(
    const double k,   // wavenumber in (c/H0)^-1
    const double a    // scale factor
  )
{
  check_wavenumber("p_lin_cpp", k);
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
//   k - wavenumber in (c/H0)^-1; k <= 0 aborts (spdlog::critical + exit)
//   a - scale factor
//
// Returns:
//   P(k, a) in (c/H0)^3
// ---------------------------------------------------------------------------
double Pdelta_cpp(
    const double k,   // wavenumber in (c/H0)^-1
    const double a    // scale factor
  )
{
  check_wavenumber("Pdelta_cpp", k);
  return Pdelta(k, a);
}

}  // namespace cosmolike_interface
