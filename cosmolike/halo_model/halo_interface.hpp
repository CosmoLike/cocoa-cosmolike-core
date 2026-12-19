#pragma once

namespace cosmolike_interface
{
// Coarse mass-grid knob Ntable.N_M[NODES_COARSE]: 4 <= n <=
// Ntable.N_M[NODES_DENSE], or 0 = exact; bumps Ntable.random.
void init_ntable_nm_internal(const int nm_internal);

// Highest multipole (2, 4 or 6) of the halo-model IA satellite profile;
// bumps Ntable.random.
void init_ntable_halo_ia_lmax(const int halo_ia_lmax);

// Scale the six halo grids from the unboosted sizes of this setup (the
// sizes at its first call after reset_Ntable_struct; 0 stays 0).
void apply_halo_accuracy_boost(const double accuracy_boost);

} // namespace cosmolike_interface
