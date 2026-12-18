#include <climits>
#include <cstdint>
#include <string>
#include <vector>
#include <numeric>
#include <algorithm>
#include <iostream>
#include <stdio.h>
#include <cmath>
#include <stdexcept>
#include <array>
#include <random>
#include <variant>
#include <cmath> 
#include <string_view>
#include <optional>
#include <tuple>

// SPDLOG
//#define SPDLOG_ACTIVE_LEVEL SPDLOG_LEVEL_DEBUG
#include <spdlog/spdlog.h>
#include <spdlog/sinks/basic_file_sink.h>
#include <spdlog/cfg/env.h>

// ARMADILLO LIB AND PYBIND WRAPPER (CARMA)
#include <carma.h>
#include <armadillo>
#ifdef _OPENMP
#include <omp.h>
#endif

// cosmolike
#include "cosmolike/basics_interface.hpp"
#include "cosmolike/basics.h"
#include "cosmolike/bias.h"
#include "cosmolike/baryons.h"
#include "cosmolike/cosmo2D.h"
#include "cosmolike/cosmo3D.h"
#include "cosmolike/IA.h"
#include "cosmolike/halo.h"
#include "cosmolike/radial_weights.h"
#include "cosmolike/pt_cfastpt.h"
#include "cosmolike/redshift_spline.h"
#include "cosmolike/structs.h"

// Python Binding
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>
#include <pybind11/pytypes.h>

#ifndef __COSMOLIKE_GENERIC_INTERFACE_HPP
#define __COSMOLIKE_GENERIC_INTERFACE_HPP

namespace cosmolike_interface
{
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// Blocks stay in file order even when the likelihood disables a probe.
// A forced zero is a local index with identically zero variance, not a
// scale cut. The divisor applies only to pairs within this one block.
enum class Space { real, fourier };

struct DataVectorBlock {
  std::string name;
  int size;
  int offset;
  bool enabled;
  std::vector<int> forced_zero_indices;
  double cov_divisor;
  bool operator==(const DataVectorBlock&) const = default;
};

class DataVectorLayout {
  public:
    DataVectorLayout(Space space, std::string init_name);
    void append(
        std::string name,
        int64_t size,
        bool enabled,
        std::vector<int> forced_zero_indices = {},
        double cov_divisor = 1.0
      );
    const DataVectorBlock& block(std::string_view name) const;
    std::vector<int> sizes() const;
    std::vector<int> starts() const;
    int size() const;
    bool operator==(const DataVectorLayout&) const = default;
    Space space;
    // An angular measurement can also contain a spectrum evaluated
    // directly at multipole centers. In that case both grids matter.
    bool uses_band_centers;
    std::string init_name;
    std::vector<DataVectorBlock> blocks;
    // Different selections can retain the same number of bin pairs.
    // Store the pair order so such a change also requires new data.
    std::vector<std::array<int,2>> bin_pairs;
};

// A single survey measurement. The files use the full layout. The
// likelihood uses the retained rows in the same order. Keep only that
// inverse and expand it on demand for the Python diagnostic getter.
class IP {
  public:
    static IP& get_instance();
    void reset();
    void set(
        const DataVectorLayout& layout,
        const std::string& mask_file,
        const std::string& data_file,
        const std::string& cov_file
      );
    void check_layout(const DataVectorLayout& current) const;
    const DataVectorLayout& layout() const;
    arma::Col<double> prediction(const DataVectorLayout& current) const;
    double get_chi2(
        const arma::Col<double>& datavector,
        const DataVectorLayout& current
      ) const;
    arma::Col<double> expand_theory_data_vector_from_sqzd(
        const arma::Col<double>& input
      ) const;
    arma::Col<double> sqzd_theory_data_vector(
        const arma::Col<double>& input
      ) const;
    int get_mask(int index) const;
    arma::Col<int> get_mask() const;
    arma::Col<double> get_dv_masked() const;
    arma::Mat<double> get_cov_masked() const;
    arma::Mat<double> get_inv_cov_masked() const;
    arma::Mat<double> get_cov_masked_sqzd() const;
    int get_ndata() const;
    int get_ndata_sqzd() const;
  private:
    IP() = default;
    IP(const IP&) = delete;
    IP& operator=(const IP&) = delete;
    void set_mask(const std::string& filename);
    void set_data(const std::string& filename);
    void set_inv_cov(const std::string& filename);
    DataVectorLayout layout_{Space::real, ""};
    int ntheta_ = 0;
    std::array<double, 2> theta_range_ = {};
    std::vector<double> band_centers_;
    arma::Col<int> mask_;
    arma::uvec kept_;                  // retained index -> full file index
    arma::Col<double> data_masked_;
    arma::Mat<double> cov_masked_;
    arma::Mat<double> inv_cov_masked_sqzd_;
};


// Class PointMass
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Point-mass marginalization of gamma_t. Mass near the lens that the
// model does not track (one-halo and other small-scale contributions)
// acts on the tangential shear like extra mass enclosed at the lens
// center - a pure 1/theta^2 template per (lens, source) pair:
//
//   gamma_t += 4 pi (G/c^2) B_zl 1e13 g_tomo(a_l, zs)
//              / (theta^2 chi_l a_l^3)
//
// (constants and units in the PointMass::get_pm header,
// generic_interface.cpp). One amplitude B_zl per lens bin, stored via
// set_pm_vector; sampling the B_zl marginalizes the unmodeled enclosed
// mass. add_calib_and_set_mask_X_N<N, M=1, P=1> adds the term to the
// real-space gs block before the shear calibration factor.
// ---------------------------------------------------------------------------
class PointMass
{ // Singleton class that evaluates the point-mass marginalization
  public:
    static PointMass& get_instance() {
      static PointMass instance;
      return instance;
    }
    ~PointMass() = default;

    void set_pm_vector(arma::Col<double> pm)  {
      this->pm_ = pm;
      return;
    }
    arma::Col<double> get_pm_vector() const {
      return this->pm_;
    }
    double get_pm(const int zl, const int zs, const double theta) const;
  private:
    arma::Col<double> pm_;
    PointMass() = default;
    PointMass(PointMass const&) = delete;
};
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// Class BaryonScenario
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
class BaryonScenario
{ // Singleton class that maps the baryon scenario (integer to name)
  public:
    static BaryonScenario& get_instance()
    {
      static BaryonScenario instance;
      return instance;
    }
    ~BaryonScenario() = default;

    // forget the scenarios and baryon PC eigenvectors (initial_setup)
    void reset();

    int nscenarios() const {
      static constexpr std::string_view fn = "BaryonScenario::nscenarios";
      if (!this->is_scenarios_set_) [[unlikely]] {
        spdlog::critical("{}: {} not set",fn,"Baryon Scenarios");
        exit(1);
      }
      return this->nscenarios_;
    }
    
    bool is_pcs_set() const {
      return this->is_pcs_set_;
    }

    bool is_allsims_file_set() const {
      return this->is_allsims_file_set_;
    }

    bool is_scenarios_set() const {
      return this->is_scenarios_set_;
    }

    void set_pcs(arma::Mat<double> eigenvectors) {
      this->eigenvectors_ = eigenvectors;
      this->is_pcs_set_ = true;
    }

    void set_sims_file(std::string data_sims) {
      this->allsims_file_ = data_sims;
      this->is_allsims_file_set_ = true;
    }

    void set_scenarios(std::string data_sims, std::string scenarios);

    void set_scenarios(std::string scenarios);

    
    std::string get_scenario(const int i) const {
      static constexpr std::string_view fn = "BaryonScenario::get_scenario";
      if (!this->is_scenarios_set_) [[unlikely]] {
        spdlog::critical("{}: {} not set", fn, "Baryon Scenarios");
        exit(1);
      }
      return this->scenarios_.at(i);
    }
    
    arma::Mat<double> get_pcs() const {
      static constexpr std::string_view fn = "BaryonScenario::get_pcs";
      if (!this->is_pcs_set_) [[unlikely]] {
        spdlog::critical("{}: {} not set",fn,"PC eigenvectors");
        exit(1);
      }
      return this->eigenvectors_;
    }
    
    double get_pcs(const int ci, const int cj) const {
      static constexpr std::string_view fn = "BaryonScenario::get_pcs";
      if (!this->is_pcs_set_) [[unlikely]] {
        spdlog::critical("{}: {} not set",fn,"PC eigenvectors");
        exit(1);
      }
      return this->eigenvectors_(ci, cj); 
    }

    std::string get_allsims_file() const {
      static constexpr std::string_view fn = "BaryonScenario::get_allsims_file";
      if (!this->is_allsims_file_set_) [[unlikely]] {
        spdlog::critical("{}: {} not set", fn, "all sims HDF5 file");
        exit(1);
      }
      return this->allsims_file_;
    }
  private:
    bool is_allsims_file_set_, is_pcs_set_, is_scenarios_set_;
    int nscenarios_;
    std::string allsims_file_;
    std::map<int, std::string> scenarios_;
    arma::Mat<double> eigenvectors_;
    BaryonScenario() = default;
    BaryonScenario(BaryonScenario const&) = delete;
};

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// Global Functions
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

void init_ntable_lmax(
    const int lmax
  );

void init_ntable_ell_internal(const int nell_internal);

void init_ntable_dcx_dlnk_nlnk_internal(const int nlnk_internal);

double compute_sigma2(const double M, const double a, const int field);

void init_ntable_nm_internal(const int nm_internal);

void init_ntable_halo_ia_lmax(const int halo_ia_lmax);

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

void init_fpt_internal_boost(
    const double internal_boost
  );

void init_nonlimber_accuracy_boost(
    const double nonlimber_boost
  );

// Integer multiplier of the intervals of the lensing-efficiency scale-factor
// grid (Ntable.N_a), on top of the accuracy boost; 1 to 16, reset default 1.
void init_lensing_efficiency_refinement(
    const int refinement
  );

// Integer multiplier of the C FAST-PT output k grid intervals; 1 to 16,
// reset default 1.
void init_fastpt_refinement(
    const int refinement
  );

// The grid sizes the two refinements set: Ntable.N_a, and the C FAST-PT
// output grid size of the next table build. For tests; no side effects.
int get_lensing_efficiency_nodes();

int get_fastpt_nodes();

// Upper redshift of the galaxy and cluster non-Limber FFTLog grids.
// Finite and >= 4; reset default 4. Changing it invalidates radial tables.
void init_nonlimber_zmax(
    const double zmax // maximum redshift, independent of the radial node count
  );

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

void init_adopt_limber_gs(
    const int adopt_limber_gs
  );

void init_adopt_limber_gg(
    const int adopt_limber_gg
  );

void init_include_HOD_GX(
    const int include_HOD_GX
  );

void init_include_halo_IA(
    const int include_halo_IA
  );

// low-rank non-Limber gg (cosmo2D.c set_lowrank_DD_GG):
// flag 0 = FKEM (default, bit-identical), 1 = low-rank DD; nrank = SVD
// ranks kept per lens bin (1..16); lmax = the path's own non-Limber cap
void init_lowrank_nonlimber_gg(
    const int flag,
    const int nrank,
    const int lmax
  );

// nonlinear Kaiser terms of the non-Limber gg engines (cosmo2D.c
// set_nonlinear_kaiser_GG): flag 0 = linear Kaiser (default,
// bit-identical), 1 = the one-loop velocity spectra in the RSD rows
void init_nonlinear_kaiser_gg(
    const int flag
  );

// accuracy_boost scales the shared table sizes. integration_accuracy
// picks a Gauss-Legendre order (nodes per panel) from each probe's
// fixed ladder; only its absolute value is read (the emulator passes
// -1, which is read as 1). Each integration_accuracy_<probe> factor
// multiplies that order for one probe, as ceil(order * factor) and
// never below one node. Probes: ss shear x shear, gs lens x shear, gg
// lens x lens.
// The gg factor also divides the chi step of the one-loop white-noise
// correction of the k window (C_gg_kwindow_white_noise_ells, cosmo2D.c).
// The lensing-efficiency, halo and FFTLog grids follow only
// the global controls. Default factor 1 = the rules of the ladder.
void init_accuracy_boost(
    const double accuracy_boost,
    const int integration_accuracy,
    const double integration_accuracy_ss = 1.0,
    const double integration_accuracy_gs = 1.0,
    const double integration_accuracy_gg = 1.0
  );

// reads the scenario from the given simulation library file
void init_baryons_contamination(std::string sim, std::string all_sims_file);

// resolves the scenario name against the built-in simulation list
void init_baryons_contamination(std::string sim);

void init_bias(arma::Col<double> bias_z_evol_model);

void init_binning_fourier(
    const int Ncl,
    const int lmin,
    const int lmax,
    const int lmax_shear
  );

// explicit band-power centers (not log-spaced; need not be integers):
// like.ell takes the list verbatim, so a covariance built per band
// elsewhere applies band by band with no remapping
void init_binning_fourier_ells(
    arma::Col<double> ells,
    const int lmax_shear
  );

void init_binning_real_space(
    const int Ntheta, 
    const double theta_min_arcmin, 
    const double theta_max_arcmin
  );

void init_cosmo_runmode(const bool is_linear);

void init_IA_fastpt(
    const int IA_MODEL, 
    const int IA_REDSHIFT_EVOL,
    const int IA_code
  );


void init_probes(
    std::string possible_probes
  );

void initial_setup();

py::tuple read_redshift_distributions_from_files(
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

void init_survey(
    std::string surveyname, 
    double area, 
    double sigma_e
  );

void init_ggl_exclude(
	arma::Col<int> ggl_exclude
  );

void init_gg_cross_pairs(
    arma::Col<int> pairs_flat
  );

// omega_nu_h2 = omega_nu h^2 of the massive neutrinos (CAMB's omnuh2);
// the default 0 keeps a three-argument caller compiling
void set_cosmological_parameters(
    const double omega_matter,
    const double omega_baryon,
    const double hubble,
    const double omega_nu_h2 = 0.0
  );

void set_distances(
    arma::Col<double> io_z, 
    arma::Col<double> io_chi
  );

void set_growth(
    arma::Col<double> io_z, 
    arma::Col<double> io_G
  );

void set_linear_power_spectrum(
    arma::Col<double> io_log10k,
    arma::Col<double> io_z,
    arma::Col<double> io_lnP
  );

// ln P_cb (cold dark matter + baryons) on the grid of the linear P(k);
// call after set_linear_power_spectrum
void set_linear_power_spectrum_cb(
    arma::Col<double> io_log10k,
    arma::Col<double> io_z,
    arma::Col<double> io_lnP
  );

void clear_linear_power_spectrum_cb();

void set_IA_PS(
    arma::Col<double> PS,
    const double kmin,
    const double kmax,
    const double cutoff,
    const int N
  );

void set_bias_PS(
    arma::Col<double> PS,
    const double kmin,
    const double kmax,
    const double cutoff,
    const double sigma4,
    const int N
  );

void set_non_linear_power_spectrum(
    arma::Col<double> io_log10k,
    arma::Col<double> io_z, 
    arma::Col<double> io_lnP
  );

void set_nuisance_bias_fastpt(
	arma::Col<double> B1, 
	arma::Col<double> B2, 
	arma::Col<double> B_MAG,
	arma::Col<double> B3nl,
	arma::Col<double> BK
);
  

void set_nuisance_clustering_photoz(
    arma::Col<double> CP
  );

void set_nuisance_clustering_photoz_stretch(arma::Col<double> CPS);

void set_nuisance_IA(
    arma::Col<double> A1, 
    arma::Col<double> A2,
    arma::Col<double> BTA
  );


void set_nuisance_magnification_bias(
    arma::Col<double> B_MAG
  );

void set_nuisance_nonlinear_bias(
    arma::Col<double> B1,
    arma::Col<double> B2
  );

void set_nuisance_nonlinear_bias_tidal(
    arma::Col<double> B2,
    arma::Col<double> BS2
  );

void set_nuisance_bias_fastpt_tidal(
    arma::Col<double> B1,
    arma::Col<double> B2,
    arma::Col<double> BS2,
    arma::Col<double> B_MAG,
    arma::Col<double> B3nl,
    arma::Col<double> BK
  );

// per-bin redshift-space counterterm alpha_2, in h^-2 Mpc^2
void set_nuisance_bias_alpha2(
    arma::Col<double> A2
  );

// per-bin orientation-dependent selection A_sel, dimensionless
void set_nuisance_bias_selection(
    arma::Col<double> ASEL
  );

void set_nuisance_shear_calib(
    arma::Col<double> M
  );

void set_nuisance_shear_photoz(
    arma::Col<double> SP
  );

void set_lens_sample_size(const int Ntomo);

void set_lens_sample(arma::Mat<double> input_table);

void set_source_sample_size(const int Ntomo);

void set_source_sample(arma::Mat<double> input_table);

void init_ntomo_powerspectra();

arma::Col<double> compute_binning_real_space();

arma::Col<double> compute_add_baryons_pcs(arma::Col<double> Q, arma::Col<double> dv);


// Physical blocks are assembled in file order. The mask is read only
// after the current survey layout has been checked against the loaded one.
void append_3x2pt_blocks(DataVectorLayout& layout, Space space);
DataVectorLayout layout_3x2pt(Space space);
void fill_3x2pt_blocks(
    arma::Col<double>& dv,
    const DataVectorLayout& layout,
    Space space
  );
void calibrate_3x2pt_blocks(
    arma::Col<double>& dv,
    const DataVectorLayout& layout,
    bool point_mass = true
  );
arma::Col<double> compute_3x2pt(Space space);
arma::Mat<double> compute_baryon_pcas(arma::Col<double> (*predict)());

} // namespace cosmolike_interface
#endif
