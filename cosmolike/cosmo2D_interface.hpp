#pragma once


namespace cosmolike_interface
{
void init_ntable_lmax(
    const int lmax
  );

void init_ntable_ell_internal(const int nell_internal);

void init_ntable_dcx_dlnk_nlnk_internal(const int nlnk_internal);

void init_adopt_limber_gs(
    const int adopt_limber_gs
  );

void init_adopt_limber_gg(
    const int adopt_limber_gg
  );

// Check the probe factors before writing the angular grids or orders.
void apply_cosmo2D_accuracy_boost(
    const double accuracy_boost,
    const int integration_accuracy,
    const double integration_accuracy_ss,
    const double integration_accuracy_gs,
    const double integration_accuracy_gg
  );
void reset_cosmo2D_accuracy_baseline();

} // namespace cosmolike_interface
