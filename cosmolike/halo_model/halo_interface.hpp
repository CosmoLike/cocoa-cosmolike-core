#pragma once

namespace cosmolike_interface
{
// Coarse mass-grid knob Ntable.N_M[NODES_COARSE] (0 = exact); bumps
// Ntable.random.
void init_ntable_nm_internal(const int nm_internal);

// Highest multipole (2, 4 or 6) of the halo-model IA satellite profile;
// bumps Ntable.random.
void init_ntable_halo_ia_lmax(const int halo_ia_lmax);

// Scale the six halo grids from the unboosted sizes of this setup.
void apply_halo_accuracy_boost(const double accuracy_boost);

// Forget the captured sizes (called by the initial_setup binding).
void reset_halo_accuracy_baseline();

} // namespace cosmolike_interface
