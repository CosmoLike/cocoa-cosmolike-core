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

pybind11::tuple read_redshift_distributions_from_files(
    std::string lens_multihisto_file,
    const int lens_ntomo,
    std::string source_multihisto_file,
    const int source_ntomo
  );

void init_redshift_distributions_from_files(
    std::string lens_multihisto_file,
    const int lens_ntomo,
    std::string source_multihisto_file,
    const int source_ntomo
  );

void init_ggl_exclude(
    arma::Col<int> ggl_exclude
  );

void init_gg_cross_pairs(
    arma::Col<int> pairs_flat
  );

void set_lens_sample_size(const int Ntomo);

void set_lens_sample(arma::Mat<double> input_table);

void set_source_sample_size(const int Ntomo);

void set_source_sample(arma::Mat<double> input_table);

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

// Scale the lensing-efficiency and redshift sampling grids.
void apply_redshift_spline_accuracy_boost(const double accuracy_boost);
void reset_redshift_spline_accuracy_baseline();

// Integer multiplier of the intervals of the lensing-efficiency scale-factor
// grid (Ntable.N_a), on top of the accuracy boost; 1 to 16, reset default 1.
void init_lensing_efficiency_refinement(
    const int refinement
  );

// Lensing-efficiency grid size, for tests. No side effects.
int get_lensing_efficiency_nodes();

} // namespace cosmolike_interface
