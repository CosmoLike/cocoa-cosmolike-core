#pragma once

// ---------------------------------------------------------------------------
// cosmo2D_interface: the setters of the angular projections (cosmo2D.c)
// ---------------------------------------------------------------------------
// Multipole grids, the Limber or non-Limber choice of gs and gg, and the
// cosmo2D step of the accuracy boost. generic_interface.hpp includes this
// header; the bodies, with full headers, are in cosmo2D_interface.cpp.
// ---------------------------------------------------------------------------

namespace cosmolike_interface
{
// Ntable.LMAX, the highest multipole of the 2D projection tables; above
// Ntable.LMIN_tab and at least every active non-Limber cap
void init_ntable_lmax(
    const int lmax
  );

// coarse ell grid of the Limber C_l tables (Ntable.N_ell[NODES_COARSE]):
// 4 <= n <= Ntable.N_ell[NODES_DENSE], or 0 for exact quadrature
void init_ntable_ell_internal(const int nell_internal);

// coarse ln k grid of the dC_X/dlnk scale-cut tables
// (Ntable.dCX_dlnk_nlnk[NODES_COARSE]): 4 <= n <=
// Ntable.dCX_dlnk_nlnk[NODES_DENSE], or 0 for exact quadrature
void init_ntable_dcx_dlnk_nlnk_internal(const int nlnk_internal);

// like.adopt_limber[LIMBER_GS]: 1 = Limber, 0 = non-Limber at low ell
void init_adopt_limber_gs(
    const int adopt_limber_gs
  );

// like.adopt_limber[LIMBER_GG]: 0 = non-Limber at low ell, 1 = Limber
void init_adopt_limber_gg(
    const int adopt_limber_gg
  );

// Step 2 of the init_accuracy_boost binding: check the boost and the
// probe factors, then scale the angular grids from the sizes of this
// setup and store the quadrature settings.
void apply_cosmo2D_accuracy_boost(
    const double accuracy_boost,          // global grid-size multiplier
    const int integration_accuracy,       // global quadrature order
    const double integration_accuracy_ss, // shear quadrature factor
    const double integration_accuracy_gs, // galaxy-shear quadrature factor
    const double integration_accuracy_gg  // galaxy-clustering quadrature factor
  );

} // namespace cosmolike_interface
