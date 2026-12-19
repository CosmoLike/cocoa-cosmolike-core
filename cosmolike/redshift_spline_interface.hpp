#pragma once

#include <carma.h>
#include <armadillo>
#include <string>
#include <pybind11/pytypes.h>

namespace cosmolike_interface
{
// Optional histogram/Akima curve. Preparation stays fixed at 3x, 5x or 7x
// when numerical accuracy changes; omitted factor retains the 3x model.
void init_photoz_histogram_akima(
    const int enabled,               // 0: midpoint, 1: histogram + Akima
    const int preparation_factor = 3 // uniform cells per original cell
  );

// n(z) file conventions: the stage-1 interpolant and the z-column reading.
// A live change reloads loaded histograms through the sample setters, so
// bounds and lens means follow it, like init_photoz_histogram_akima.
void init_photoz_conventions(
    const int interpolation_type, // 0 = cspline, 1 = linear, 2+ = steffen
    const int zmid_convention    // 0 = Z_LOW left edges, 1 = Z_MID points
  );

// Read the lens and source n(z) files into a (lens, source) tuple of
// numpy arrays; no C state is written. Each file: column 0 = z, then one
// column per tomographic bin.
pybind11::tuple read_redshift_distributions_from_files(
    std::string lens_multihisto_file,
    const int lens_ntomo,
    std::string source_multihisto_file,
    const int source_ntomo
  );

// Read and install both n(z) files, then count the power spectra
// (init_ntomo_powerspectra).
void init_redshift_distributions_from_files(
    std::string lens_multihisto_file,
    const int lens_ntomo,
    std::string source_multihisto_file,
    const int source_ntomo
  );

// Galaxy-galaxy lensing pairs to drop: a flat list (lens0, source0,
// lens1, source1, ...).
void init_ggl_exclude(
    arma::Col<int> ggl_exclude
  );

// Cross pairs (i, j) of the gg-cross block: a flat list (i0, j0, i1,
// j1, ...); empty restores the auto-only data vector.
void init_gg_cross_pairs(
    arma::Col<int> pairs_flat
  );

// number of lens tomographic bins
void set_lens_sample_size(const int Ntomo);

// install the lens n(z): column 0 = z, column k+1 = bin k
void set_lens_sample(arma::Mat<double> input_table);

// number of source tomographic bins
void set_source_sample_size(const int Ntomo);

// install the source n(z): column 0 = z, column k+1 = bin k
void set_source_sample(arma::Mat<double> input_table);

// count the shear, ggl and clustering spectra; warm the pair maps
void init_ntomo_powerspectra();

// Clear file-selection caches after initial_setup resets the C state.
void reset_redshift_sample_selection_caches();

// source photo-z shift, one per source bin
void set_nuisance_shear_photoz(
    arma::Col<double> photoz_shift_s
  );

// lens photo-z shift, one per lens bin
void set_nuisance_clustering_photoz(
    arma::Col<double> photoz_shift_l
  );

// Lens photo-z stretch, one per lens bin. A non-positive or non-finite
// width throws std::invalid_argument (a ValueError in Python).
void set_nuisance_clustering_photoz_stretch(arma::Col<double> photoz_stretch_l);

// Scale the lensing-efficiency and redshift sampling grids. The caller
// bumps Ntable.random afterwards (finalize_accuracy_boost).
void apply_redshift_spline_accuracy_boost(const double accuracy_boost);

// forget the unboosted grid sizes, so the next boost captures them again
void reset_redshift_spline_accuracy_baseline();

// Integer multiplier of the intervals of the lensing-efficiency scale-factor
// grid (Ntable.N_a), on top of the accuracy boost; 1 to 16, reset default 1.
void init_lensing_efficiency_refinement(
    const int refinement
  );

// Lensing-efficiency grid size, for tests. No side effects.
int get_lensing_efficiency_nodes();

} // namespace cosmolike_interface
