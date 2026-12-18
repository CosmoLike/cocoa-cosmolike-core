#include <climits>
#include <cstdint>
#include <string>
#include <vector>
#include <numeric>
#include <algorithm>
#include <iostream>
#include <fstream>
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
using namespace std::literals; // enables "sv" literal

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
// Struct ScopedSerialAlgebra
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// Run one scope's dense Armadillo algebra on a single OpenMP thread.
//
// set_blas_single_threaded caps a pthreads OpenBLAS once and for all,
// but the OpenMP build (the one Cocoa's macOS environment pins) resizes
// its team from omp_get_max_threads() on every BLAS call made outside a
// parallel region, and its threaded factorization has produced
// incorrect inverses that only the residual guards catch (one caught
// instance: max |R R^-1 - I| = 1.7e-4 on a matrix the same build
// inverts correctly on one thread). An instance of this struct caps
// omp_get_max_threads() at one for its scope and restores the entering
// team when the scope ends, so CosmoLike's own parallel loops after it
// keep their requested width. Declare one right before a factorization,
// inversion or decomposition, in a scope that closes before the next
// omp parallel region.
// ---------------------------------------------------------------------------
struct ScopedSerialAlgebra
{
#ifdef _OPENMP
  const int team = omp_get_max_threads();
  ScopedSerialAlgebra() { omp_set_num_threads(1); }
  ~ScopedSerialAlgebra() { omp_set_num_threads(team); }
#endif
  // without OpenMP the struct is empty and the guard is a no-op
};

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// Class RandomNumber
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Source of the cache nonces that drive every C-side table rebuild.
//
// Cosmolike caches its expensive tables in C static variables keyed on
// the .random members of the global structs (cosmology.random,
// Ntable.random, nuisance.random_*, redshift.random_*, tomo.random_ggl,
// cmb.random, and cluster.random_* in the cluster interface). Each
// cached function stores the nonce its table was built with and starts
// by comparing (fdiff2) that copy against the current struct member:
// equal = reuse the table, different = rebuild.
//
// The set_ functions in generic_interface.cpp write a fresh draw into
// the relevant member only when an input actually changed (most init_
// functions, called once at setup, draw on every call), so one draw
// invalidates exactly the tables keyed on that member:
//
//   set_* sees a changed input -> X.random = RandomNumber::get()
//     -> next C call finds fdiff2(cache, X.random) -> table rebuilt
//
// A Mersenne-Twister-64 singleton seeded from std::random_device;
// draws are uniform on [1, 2^64), so a nonce is never 0 (the value of
// a zero-initialized static cache) and repeated draws collide with
// negligible probability.
// ---------------------------------------------------------------------------
class RandomNumber
{ // Singleton Class that holds a random number generator
  public:
    static RandomNumber& get_instance() {
      static RandomNumber instance;
      return instance;
    }
    uint64_t get() {
      return dist_(mt_);
    }
  protected:
    std::random_device rd_;
    std::mt19937_64 mt_;
    std::uniform_int_distribution<uint64_t> dist_;
  private:
    RandomNumber() :
      rd_(),
      mt_(rd_()),
      dist_(1, std::numeric_limits<uint64_t>::max()) {
      };
    RandomNumber(RandomNumber const&) = delete;
};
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
    std::string init_name;
    std::vector<DataVectorBlock> blocks;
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


// Class IPCMB (Interface to the Cosmolike C global struct CMBparams cmb)
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Front end to the C global cmb (CMBparams): the CMB-lensing settings.
// get_instance() binds params_ to &cmb, so every setter/getter below
// reads and writes the C struct the cosmo2D.c kernels consume.
//
// Two kk representations coexist; is_kk_bandpower_ selects one:
//   bandpower = nbp_kk bands: binning_matrix_kk compresses C_kk(L)
//               over [lminbp, lmaxbp], theory_offset_kk is subtracted
//               per band (primary-CMB marginalization), and
//               alpha_Hartlap_cov_kkkk rescales the kkkk covariance
//               block (IP::set_inv_cov)
//   plain Ncl = C_kk read directly at the like.Ncl bin-center ells,
//               no matrix, offset or Hartlap factor
//
// "wxk" names the real-space w_xk = (galaxy or shear) x CMB-kappa
// cross settings: the kappa-map beam and multipole range consumed by
// the beam/window functions of cosmo2D.c.
//
// name = meaning of the wrapped fields:
//   fwhm                   = kappa-map beam fwhm (rad)
//   healpixwin             = HealPix pixel window, one entry per l
//   lk_wxk[RANGE_MIN/MAX]  = multipole range of the w_xk sums
//   nbp_kk                 = number of kk band powers
//   lbp_kk[RANGE_MIN/MAX]  = multipole range entering the bands
//   binning_matrix_kk      = (nbp) x (lmax - lmin + 1) band weights
//   theory_offset_kk       = per-band offset subtracted from theory
//   alpha_Hartlap_cov_kkkk = kkkk covariance debias factor
//
// Several functions in this header bind IPCMB& cmb locally; inside
// them that name shadows the C global struct the class wraps.
// ---------------------------------------------------------------------------
class IPCMB
{
private:
  static constexpr std::string_view errornset = "{}: {} not set (?ill-defined) prior to this function call"sv;
  static constexpr std::string_view errornv = "{}: idx i={} not supported (min={},max={})"sv;
public:
    static IPCMB& get_instance() {
      static IPCMB instance;
      if (NULL == instance.params_) {
        instance.params_ = &cmb;
      }
      return instance;
    }
    ~IPCMB() = default;

    // forget every option set (initial_setup): the flags return to their
    // constructed values; the cmb struct has its own reset_cmb_struct
    void reset() {
      this->is_wxk_fwhm_set_ = false;
      this->is_wxk_lminmax_set_ = false;
      this->is_wxk_healpix_window_set_ = false;
      this->is_kk_bandpower_ = false;
      this->is_kk_binning_matrix_set_ = false;
      this->is_kk_offset_set_ = false;
      this->is_alpha_Hartlap_cov_kkkk_set_ = false;
      return;
    }
    
    bool is_kk_bandpower() const {
      return this->is_kk_bandpower_;
    }

    void update_cache(const double random) {
      this->params_->random = random;
      return;
    }
    
    void set_wxk_beam_size(const double fwhm) {
      this->params_->fwhm = fwhm;
      this->is_wxk_fwhm_set_ = true;
      return;
    }
    
    void set_wxk_lminmax(const int lmin, const int lmax) {
      this->params_->lk_wxk[RANGE_MIN] = lmin;
      this->params_->lk_wxk[RANGE_MAX] = lmax;
      this->is_wxk_lminmax_set_ = true;
      return;
    }
    
    void set_alpha_Hartlap_cov_kkkk(const double alpha) {
      this->params_->alpha_Hartlap_cov_kkkk = alpha;
      this->is_alpha_Hartlap_cov_kkkk_set_ = true;
      return;
    }

    void set_wxk_healpix_window(std::string healpixwin_filename);

    void set_kk_binning_mat(std::string binned_matrix_filename);

    void set_kk_theory_offset(std::string theory_offset_filename);
    
    void set_kk_binning_bandpower(const int, const int, const int);

    double get_kk_binning_matrix(const int ci, const int cj) const {
      static constexpr std::string_view fn = "IPCMB::get_kk_binning_matrix"sv;
      if (!this->is_kk_binning_matrix_set_) [[unlikely]] {
        spdlog::critical(errornset, fn, "is_kk_binning_matrix_set_"); exit(1);
      }
      const int nbp  = this->get_nbins_kk_bandpower();
      const int lmax = this->get_lmax_kk_bandpower();
      const int lmin = this->get_lmin_kk_bandpower();
      const int ncl  = lmax - lmin + 1;
      if (ci >= nbp || ci < 0) [[unlikely]] {
        spdlog::critical(errornv, fn, ci, 0, nbp); exit(1);
      }
      if (cj >= ncl || cj < 0) [[unlikely]] {
        spdlog::critical(errornv, fn, cj, 0, ncl); exit(1);
      }
      return this->params_->binning_matrix_kk[ci][cj];
    }

    double get_kk_theory_offset(const int ci) const {
      static constexpr std::string_view fn = "IPCMB::get_kk_theory_offset"sv;
      if (!this->is_kk_offset_set_) [[unlikely]] {
        spdlog::critical(errornset, fn, "is_kk_offset_set_"); exit(1);
      }
      const int nbp = this->get_nbins_kk_bandpower();
      if (ci >= nbp || ci < 0) [[unlikely]] {
        spdlog::critical(errornv, fn, ci, 0, nbp); exit(1);
      }
      return this->params_->theory_offset_kk[ci];
    }

    double get_alpha_Hartlap_cov_kkkk() const {
      static constexpr std::string_view fn = "IPCMB::get_alpha_Hartlap_cov_kkkk"sv;
      if (!this->is_alpha_Hartlap_cov_kkkk_set_) [[unlikely]] {
        spdlog::critical(errornset , fn,"is_alpha_Hartlap_cov_kkkk_set_"); exit(1);
      }
      return this->params_->alpha_Hartlap_cov_kkkk;
    }
    
    int get_nbins_kk_bandpower() const {
      return this->params_->nbp_kk; 
    }
    
    int get_lmin_kk_bandpower() const {
      return this->params_->lbp_kk[RANGE_MIN]; 
    }
    
    int get_lmax_kk_bandpower() const {
      return this->params_->lbp_kk[RANGE_MAX];
    }

  private: 
    CMBparams* params_ = NULL;
    bool is_wxk_fwhm_set_ = false;
    bool is_wxk_lminmax_set_ = false;
    bool is_wxk_healpix_window_set_ = false;
    bool is_kk_bandpower_ = false;
    bool is_kk_binning_matrix_set_ = false; 
    bool is_kk_offset_set_ = false; 
    bool is_alpha_Hartlap_cov_kkkk_set_ = false; 
    IPCMB() = default;
    IPCMB(IPCMB const&) = delete; 
};
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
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
      static constexpr std::string_view fn = "BaryonScenario::nscenarios"sv;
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

    std::tuple<std::string,int> select_baryons_sim(const std::string scenario);
    
    std::string get_scenario(const int i) const {
      static constexpr std::string_view fn = "BaryonScenario::get_scenario"sv;
      if (!this->is_scenarios_set_) [[unlikely]] {
        spdlog::critical("{}: {} not set", fn, "Baryon Scenarios");
        exit(1);
      }
      return this->scenarios_.at(i);
    }
    
    arma::Mat<double> get_pcs() const {
      static constexpr std::string_view fn = "BaryonScenario::get_pcs"sv;
      if (!this->is_pcs_set_) [[unlikely]] {
        spdlog::critical("{}: {} not set",fn,"PC eigenvectors");
        exit(1);
      }
      return this->eigenvectors_;
    }
    
    double get_pcs(const int ci, const int cj) const {
      static constexpr std::string_view fn = "BaryonScenario::get_pcs"sv;
      if (!this->is_pcs_set_) [[unlikely]] {
        spdlog::critical("{}: {} not set",fn,"PC eigenvectors");
        exit(1);
      }
      return this->eigenvectors_(ci, cj); 
    }

    std::string get_allsims_file() const {
      static constexpr std::string_view fn = "BaryonScenario::get_allsims_file"sv;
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

arma::Mat<double> read_table(const std::string file_name);

// https://en.cppreference.com/w/cpp/types/numeric_limits/epsilon
template<class T>
typename std::enable_if<!std::numeric_limits<T>::is_integer, bool>::type 
almost_equal(T x, T y, int ulp = 100)
{
  // the machine epsilon has to be scaled to the magnitude of the values used
  // and multiplied by the desired precision in ULPs (units in the last place)
  return std::fabs(x-y) <= std::numeric_limits<T>::epsilon() * std::fabs(x+y) * ulp
      // unless the result is subnormal
      || std::fabs(x-y) < std::numeric_limits<T>::min();
}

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
// lens x lens, gk lens x CMB lensing, ks CMB lensing x shear, kk CMB
// lensing auto, cg cluster x lens, cc cluster x cluster, cs cluster x
// shear, n cluster counts.
// The gg factor also divides the chi step of the one-loop white-noise
// correction of the k window (C_gg_kwindow_white_noise_ells, cosmo2D.c).
// The counts factor multiplies the counts order after its 1024-node
// minimum. The lensing-efficiency, halo and FFTLog grids follow only
// the global controls. Default factor 1 = the rules of the ladder.
void init_accuracy_boost(
    const double accuracy_boost,
    const int integration_accuracy,
    const double integration_accuracy_ss = 1.0,
    const double integration_accuracy_gs = 1.0,
    const double integration_accuracy_gg = 1.0,
    const double integration_accuracy_gk = 1.0,
    const double integration_accuracy_ks = 1.0,
    const double integration_accuracy_kk = 1.0,
    const double integration_accuracy_cg = 1.0,
    const double integration_accuracy_cc = 1.0,
    const double integration_accuracy_cs = 1.0,
    const double integration_accuracy_n = 1.0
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

void init_cmb_auto_bandpower (
    const int nbins, 
    const int lmin, 
    const int lmax,
    std::string binning_matrix, 
    std::string theory_offset,
    const double alpha
  );

void init_cosmo_runmode(const bool is_linear);

void init_cmb_cross_correlation (
    const int lmin, 
    const int lmax, 
    const double fwhm, // fwhm = beam size in arcmin
    std::string healpixwin_filename
  );

void init_IA_fastpt(
    const int IA_MODEL, 
    const int IA_REDSHIFT_EVOL,
    const int IA_code
  );

void init_IA(
    const int IA_MODEL, 
    const int IA_REDSHIFT_EVOL
  );

void init_probes(
    std::string possible_probes
  );

void initial_setup();

// Ask the linked OpenBLAS for one thread. Explicit CosmoLike OpenMP
// loops own parallelism; this setting is not restored after inversion.
// A pthreads OpenBLAS keeps the limit; an OpenMP OpenBLAS resizes its
// team from omp_get_max_threads() at its next call (generic_interface.cpp),
// which is why the dense-algebra call sites also hold a
// ScopedSerialAlgebra guard for the factorizations themselves.
// Has no effect when the linked BLAS does not export the OpenBLAS API.
void set_blas_single_threaded();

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
  
void set_nuisance_bias(
    arma::Col<double> B1,
    arma::Col<double> B2,
    arma::Col<double> B_MAG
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

// velocity-shear IA amplitude C_t of the three-point function, dimensionless
void set_nuisance_IA_ct(const double CT);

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

void append_cmb_blocks(DataVectorLayout& layout, Space space);
void fill_cmb_blocks(
    arma::Col<double>& dv,
    const DataVectorLayout& layout,
    Space space
  );
void calibrate_cmb_blocks(
    arma::Col<double>& dv,
    const DataVectorLayout& layout
  );

} // namespace cosmolike_interface
#endif
