#pragma once
#include <string>
#include <string_view>

// SPDLOG
#include <spdlog/spdlog.h>

// ARMADILLO LIB AND PYBIND WRAPPER (CARMA)
#include <carma.h>
#include <armadillo>
#include <pybind11/pybind11.h>

// cosmolike: the cluster contract (every header carries its extern "C" guard)
#include "cosmolike/cluster_data_vector/structs_cluster.h"

// ============================================================================
// [SECTION] PYTHON INTERFACE OF THE 4x2pt + N CLUSTER ANALYSIS
// ============================================================================
//
// Everything the cluster likelihood needs on the C++ side. It extends
// generic_interface.cpp/.hpp in files of its own:
//
//   1. Setters of the global `cluster` (structs_cluster.h): model choices,
//      probes, richness bins, selection kernels <phi_i|z>, tomographic
//      pairs, mass-observable relation (MOR) and selection-bias parameters.
//   2. The joint data vector ss, gs, gg, cg, N, cc, cs (lighthouse order):
//      block sizes and starts, and the masked theory vector.
//   3. The data-vector-level parts of the model: the Y transform of
//      cluster lensing (eq 15 of arXiv 2503.13631, Park et al. 2021) and
//      the scale-dependent selection bias (eq 23).
//
// Cache keys: each setter checks sizes and NaNs and draws a new key from
// RandomNumber only when a value changed (fdiff), as the galaxy setters of
// generic_interface.cpp do. The pair setter init_cluster_pairs always
// draws, as init_ntomo_powerspectra does.
//
// The core IP reads the measurement and inverts the covariance on the
// retained rows. The layout marks the zero rows imposed by localization,
// separately from the physical scale cuts.
//
// The Python arrays of the cluster statistics, indexed by the bins
// themselves, live in cosmo2D_wrapper_cluster.cpp/.hpp.

// Joint data-vector layout (Nt = Ntable.Ntheta, NL = cluster.richness_nbin,
// NRP = NL (NL + 1)/2 richness pairs; blocks in this order):
//
//   ss  xi+ then xi-   [shear pair][theta]              2 Nt Npower_ss
//   gs  gamma_t        [ggl pair][theta]                Nt Npower_gs
//   gg  w_gg           [lens bin][theta]                Nt Npower_gg
//   cg  w_cg           [cg pair][lambda][theta]         Nt NL Npower_cg
//   N   counts         [cluster z bin][lambda]          Nz_c NL
//   cc  w_cc           [cluster z bin][lambda pair][theta]  Nt NRP Npower_cc
//   cs  Sigma (or gamma_t without the Y transform)
//                      [cs pair][lambda][theta]         Nt NL Npower_cs
//
// Every block keeps its slots whether or not its probe is on (a disabled
// block is zeroed by the mask), so 4x2pt+N (gg + cg + N + cc + cs) and
// 6x2pt+N (all seven) read the same data, mask and covariance files.
//
// Files: the data vector and the covariance must be in the space of the
// model. With cluster.ytransform = 1 the cs rows are Sigma = T gamma_t
// and the covariance carries T C T^T on the cs blocks (eq 31).
//
// There the last theta bin of every cs row is identically zero, and IP
// always masks it (the forced zeros of append_cluster_blocks).

namespace cosmolike_interface
{
class DataVectorLayout;

// Copy user inputs before Armadillo reads them. Python callers can pass
// lists, read-only arrays or strided views without changing their storage.
arma::Col<double> cluster_column(const pybind11::object& input);
arma::Mat<double> cluster_matrix(const pybind11::object& input);

// Build cluster pair maps on the calling thread before threaded readers.
void warmup_cluster_pair_maps();

// ---------------------------------------------------------------------------
// Block indices of the joint data vector (the order of the layout above).
// ---------------------------------------------------------------------------
namespace cluster_block
{
  constexpr int ss = 0;     // cosmic shear xi+ and xi-
  constexpr int gs = 1;     // galaxy-galaxy lensing gamma_t
  constexpr int gg = 2;     // galaxy clustering w_gg
  constexpr int cg = 3;     // cluster-galaxy clustering w_cg
  constexpr int N  = 4;     // cluster counts
  constexpr int cc = 5;     // cluster-cluster clustering w_cc
  constexpr int cs = 6;     // cluster lensing (Sigma or gamma_t)
  constexpr int count = 7;  // number of blocks
}

// Number of parameters of each cluster nuisance vector.
constexpr int cluster_nmor_lognormal = 4;  // ln lambda_0, A, sigma_int, B
constexpr int cluster_nselection = 4;      // see structs_cluster.h

// ============================================================================
// [SECTION] INIT AND SET FUNCTIONS
// ============================================================================

// Restore the cluster defaults and draw fresh keys, including random_area.
// It also clears a measurement loaded by init_data_cluster and resets the
// Limber switches. Each cluster project calls it from its initial_setup
// binding, after the core initial_setup.
void reset_cluster();

// apply_cluster_accuracy_boost sets the four cluster quadrature factors
// and draws no key: a combined init_accuracy_boost binding draws
// Ntable.random once, at the end of the binding. The standalone
// init_accuracy_boost_cluster also draws Ntable.random itself.
void apply_cluster_accuracy_boost(
    const double integration_accuracy_cg, // cluster-galaxy quadrature factor
    const double integration_accuracy_cc, // cluster-cluster quadrature factor
    const double integration_accuracy_cs, // cluster-shear quadrature factor
    const double integration_accuracy_n   // cluster-count quadrature factor
  );

void init_accuracy_boost_cluster(
    const double integration_accuracy_cg = 1.0, // cluster-galaxy quadrature factor
    const double integration_accuracy_cc = 1.0, // cluster-cluster quadrature factor
    const double integration_accuracy_cs = 1.0, // cluster-shear quadrature factor
    const double integration_accuracy_n = 1.0   // cluster-count quadrature factor
  );


// probe combination by name ("4x2pt_N", "6x2pt_N", ...): sets
// like.probe[] for ss/gs/gg (gk, ks, kk off) and cluster.probe[] for
// N/cs/cc/cg
void init_probes_cluster(std::string possible_probes);

// the four cluster probe flags (0 or 1) one by one
void init_cluster_probes(
    const int N,  // cluster-count probe switch (0 or 1)
    const int cs, // cluster-shear probe switch (0 or 1)
    const int cc, // cluster-cluster probe switch (0 or 1)
    const int cg  // cluster-galaxy probe switch (0 or 1)
  );

void init_cluster_model(
    const int mor_model,         // CLUSTER_MOR_*
    const int kernel_mode,       // CLUSTER_KERNEL_*
    const int selection_model,   // CLUSTER_SELECTION_*
    const int ytransform,        // 1: Sigma = T gamma_t (eq 15)
    const int include_ia,        // CLUSTER_IA_* in the 2-halo lensing term
    const double magnification   // cluster magnification C_c (eq 28: -2)
  );

// amplitude of the Tinker 2010 cluster mass function: CLUSTER_HMF_ALPHA_FIXED
// (0.368 at every z, DES; default) or CLUSTER_HMF_ALPHA_NORMALIZED (the
// alpha(a) of halo_model/halo.c, int b f dnu = 1); draws
// cluster.random_model on a change
void init_cluster_hmf_alpha_mode(const int hmf_alpha_mode);

// Limber (1) or non-Limber (0) w_cc and w_cg (default: Limber, the paper's
// choice for w_cg; the paper runs w_cc non-Limber).
//
// With 0 the cosmo2D_cluster.c engines replace the multipoles below
// LMAX_NOLIMBER by the non-Limber spectra with RSD (cc_nonlimber_rows /
// cg_nonlimber_rows).
void init_cluster_adopt_limber(
    const int adopt_limber_cc, // cluster-cluster Limber switch
    const int adopt_limber_cg  // cluster-galaxy Limber switch
  );

void init_cluster_richness_bins(
    arma::Col<double> lambda_min, // lower richness edge of each bin
    arma::Col<double> lambda_max  // upper richness edge of each bin
  );

// selection kernels: table column 0 = z, column i+1 = <phi_i|z>; nominal
// z_lambda edges of each bin in zbin_min / zbin_max; zmid_convention says
// what the z column means (CLUSTER_ZDIST_ZMID: sample points, the default;
// CLUSTER_ZDIST_ZLOW: left cell edges)
void set_cluster_zdist(
    arma::Mat<double> input_table,                 // redshift plus per-bin n(z) columns
    arma::Col<double> zbin_min,                    // lower redshift edge of each cluster bin
    arma::Col<double> zbin_max,                    // upper redshift edge of each cluster bin
    const int zmid_convention = CLUSTER_ZDIST_ZMID // cluster bin midpoint convention
  );

// survey area of the cluster sample: column 0 = z, column 1 = deg^2; a
// table with zero rows restores the constant survey.area (forecasts)
void set_cluster_area(arma::Mat<double> input_table);

// cg_lens_bin(ni) = lens bin paired with cluster bin ni in w_cg (-1: none);
// builds the pair maps single-threaded (they own the pair counts
// cluster.cs/cg/cc_npowerspectra)
void init_cluster_pairs(arma::Col<int> cg_lens_bin);

void set_nuisance_cluster_mor(arma::Col<double> MOR);

void set_nuisance_cluster_selection(arma::Col<double> SEL);

// Consistency of the cluster setters before a data file is read or a
// theory vector is computed; it also builds the pair maps. fname names the
// caller in the error messages.
void check_cluster_state(std::string_view fname);

// The three stages of DataVectorLayout (generic_interface.hpp) for the
// cluster blocks. Stage 1: append cg, N, cc and cs after the optical
// blocks ss, gs and gg.
void append_cluster_blocks(DataVectorLayout& layout);

// Stage 2: fill the enabled cluster blocks with raw theory on the unmasked
// rows (no selection bias, Y transform or shear calibration yet).
void fill_cluster_blocks(
    arma::Col<double>& dv,         // full theory data vector, written in place
    const DataVectorLayout& layout // probe blocks and offsets in the data vector
  );

// Stage 3: the Y transform, the selection bias and the shear calibration.
// Only the masked cs rows are set to 0 here; the comment in the .cpp
// gives the order of the steps.
void calibrate_cluster_blocks(
    arma::Col<double>& dv,         // full theory data vector, written in place
    const DataVectorLayout& layout // probe blocks and offsets in the data vector
  );

// Park et al. 2021 matrix T = 2S + SD of the current theta binning
// (Ntheta x Ntheta): Sigma = T gamma_t
arma::Mat<double> compute_cluster_ytransform_matrix();

// selection-bias factor B(theta) of eq (23) on the data vector,
// (cluster z bin) x (theta bin); ones unless CLUSTER_SELECTION_Y6
arma::Mat<double> compute_cluster_selection_factor();

} // namespace cosmolike_interface
