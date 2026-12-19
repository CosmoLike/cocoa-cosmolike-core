#pragma once

namespace cosmolike_interface
{
void init_ntable_nm_internal(const int nm_internal);
void init_ntable_halo_ia_lmax(const int halo_ia_lmax);

// Scale the six halo grids from the unboosted sizes of this setup.
void apply_halo_accuracy_boost(const double accuracy_boost);
void reset_halo_accuracy_baseline();

} // namespace cosmolike_interface
