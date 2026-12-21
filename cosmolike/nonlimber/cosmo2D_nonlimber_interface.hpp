#pragma once

#include <tuple>

namespace cosmolike_interface
{
// NL_Nchi multiplier on top of the global boost (yaml key
// nonlimber_accuracyboost, > 0); it may run before or after that boost
void init_nonlimber_accuracy_boost(
    const double nonlimber_boost
  );

// Apply the global boost to the same radial grid: a step of the project's
// init_accuracy_boost binding, which redraws Ntable.random once at the end.
void apply_nonlimber_accuracy_boost(
    const double accuracy_boost
  );

// Upper redshift of the galaxy and cluster non-Limber FFTLog grids.
// Finite, >= 4 and with 1/(1 + zmax) >= limits.a_min; reset default 4.
// Changing it invalidates radial tables.
void init_nonlimber_zmax(
    const double zmax // maximum redshift, independent of the radial node count
  );

// Ntable.LMAX_NOLIMBER, the multipole cap of the FKEM non-Limber paths:
// 32 <= lmax <= Ntable.LMAX
void init_lmax_nonlimber(
    const int lmax
  );

// early-exit tolerances of the non-Limber real-space C_l: Ntable.NL_tol_gg
// (w_gg_tomo) and Ntable.NL_tol_gs (w_gammat_tomo); defaults 0.002 and
// 0.01, 0 = no early exit, negative or nonfinite refused; above accuracy
// boost 1 the galaxy C_l use them divided by 1 + 2 (boost - 1).
// Cluster-cluster and cluster-galaxy projections use the base gg tolerance.
void init_nonlimber_tolerance(
    const double gg_tol, // galaxy-clustering non-Limber tolerance
    const double gs_tol  // galaxy-shear non-Limber tolerance
  );

// the effective galaxy (gg, gs) tolerances after the boost division
std::tuple<double, double> get_nonlimber_tolerance();

// low-rank non-Limber gg (cosmo2D_nonlimber_svd.c set_lowrank_DD_GG):
// flag 0 = FKEM (default, bit-identical), 1 = low-rank DD; nrank = SVD
// ranks kept per lens bin (1..16); lmax = the path's own non-Limber cap
void init_lowrank_nonlimber_gg(
    const int flag,  // enable low-rank galaxy-clustering correction
    const int nrank, // maximum retained low-rank terms
    const int lmax   // last multipole in the selected range
  );

} // namespace cosmolike_interface
