#pragma once

#include <tuple>

namespace cosmolike_interface
{
void init_nonlimber_accuracy_boost(
    const double nonlimber_boost
  );

// Apply the global boost to the same radial grid: a step of the project's
// init_accuracy_boost binding, whose finalize_accuracy_boost redraws
// Ntable.random once after every table.
void apply_nonlimber_accuracy_boost(
    const double accuracy_boost
  );

// Forget the previous model's grid size and global boost (the project's
// initial_setup binding calls it after initial_setup).
void reset_nonlimber_accuracy_baseline();

// Upper redshift of the galaxy and cluster non-Limber FFTLog grids.
// Finite and >= 4; reset default 4. Changing it invalidates radial tables.
void init_nonlimber_zmax(
    const double zmax // maximum redshift, independent of the radial node count
  );

// the current Ntable.NL_zmax (default 4 after initial_setup)
double get_nonlimber_zmax();

void init_lmax_nonlimber(
    const int lmax
  );

// early-exit tolerances of the non-Limber real-space C_l: Ntable.NL_tol_gg
// (w_gg_tomo) and Ntable.NL_tol_gs (w_gammat_tomo); defaults 0.002 and
// 0.01, 0 = no early exit, negative or nonfinite refused; above accuracy
// boost 1 the galaxy C_l use them divided by 1 + 2 (boost - 1).
// Cluster-cluster and cluster-galaxy projections use the base gg tolerance.
void init_nonlimber_tolerance(
    const double gg_tol,
    const double gs_tol
  );

// the effective galaxy (gg, gs) tolerances after the boost division
std::tuple<double, double> get_nonlimber_tolerance();

// low-rank non-Limber gg (cosmo2D_nonlimber_svd.c set_lowrank_DD_GG):
// flag 0 = FKEM (default, bit-identical), 1 = low-rank DD; nrank = SVD
// ranks kept per lens bin (1..16); lmax = the path's own non-Limber cap
void init_lowrank_nonlimber_gg(
    const int flag,
    const int nrank,
    const int lmax
  );

// nonlinear Kaiser terms of the non-Limber gg engines (cosmo2D_nonlimber.c
// set_nonlinear_kaiser_GG): flag 0 = linear Kaiser (default,
// bit-identical), 1 = the one-loop velocity spectra in the RSD rows
void init_nonlinear_kaiser_gg(
    const int flag
  );

} // namespace cosmolike_interface
