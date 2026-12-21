#pragma once

#include <carma.h>
#include <armadillo>

namespace cosmolike_interface
{
// Internal (convolution) grid of C-FAST-PT as a fraction of the output
// grid, > 0; 1 keeps the two grids equal. Bumps Ntable.random. Before
// the first global boost of a setup it sets the boost's baseline; after
// a boost it applies until the next boost.
void init_fpt_internal_boost(
    const double internal_boost
  );

// Integer multiplier of the C FAST-PT output k intervals, 1 to 16 (default 1)
void init_fastpt_refinement(
    const int refinement
  );

// Diagnostic-only grid setter: validate the complete FAST-PT grid and
// apply its literal fraction and output boost together.
void init_cfastpt_diagnostic_grid(
    const double internal_boost,
    const int refinement,
    const int fpt_boost
  );

// FAST-PT output grid size, for tests. No side effects.
int get_fastpt_nodes();

// Install the Python FAST-PT tables (nuisance.IA_code = 1). PS is the
// flattened row-major table, 12 x N for IA and 8 x N for bias; k, kmin,
// kmax and cutoff in h/Mpc, the spectra and sigma4 in (Mpc/h)^3. They are
// stored in code units: k times coverH0, spectra over coverH0^3.
void set_IA_PS(
    const arma::Col<double>& PS, // IA FAST-PT spectra [12, N], row-major
    const double kmin,           // minimum wavenumber [h/Mpc]
    const double kmax,           // maximum wavenumber [h/Mpc]
    const double cutoff,         // stored cutoff [h/Mpc]; not read by table
    const int N                  // wavenumber nodes per spectrum
  );

void set_bias_PS(
    const arma::Col<double>& PS, // bias FAST-PT spectra [8, N], row-major
    const double kmin,           // minimum wavenumber [h/Mpc]
    const double kmax,           // maximum wavenumber [h/Mpc]
    const double cutoff,         // stored cutoff [h/Mpc]; not read by table
    const double sigma4,         // bias loop variance [(Mpc/h)^3]
    const int N                  // wavenumber nodes per spectrum
  );

// Set the FAST-PT internal fraction and output grid boost from the global
// accuracy_boost and the fraction of this setup; the caller bumps
// Ntable.random.
void apply_pt_cfastpt_accuracy_boost(const double accuracy_boost);

} // namespace cosmolike_interface
