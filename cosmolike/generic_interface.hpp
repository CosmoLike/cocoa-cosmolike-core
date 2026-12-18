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
// Class IP (InterfaceProducts)
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// The measurement side of the likelihood: one singleton holding the
// mask, the measured data vector and the covariance, in two parallel
// layouts.
//
//   full layout - length like.Ndata, the layout of the files and of
//                 the theory vector; masked entries are kept as zeros
//                 so probe/bin bookkeeping stays trivial.
//   sqzd layout - "squeezed": only the mask == 1 entries, compacted in
//                 order; length ndata_sqzd_ = number of 1s in the
//                 mask. The layout chi2 and the baryon PCA work in.
//
// Member inventory (filled by set_mask -> set_data -> set_inv_cov,
// in that order):
//   mask_                = 0/1 keep flag per full-layout entry
//   ndata_, ndata_sqzd_  = full and squeezed lengths
//   ndata_blocks_        = the probe blocks' share of ndata_ when the
//                          mask was set (a project may append more)
//   probe_               = like.probe[] when the mask was set (the mask
//                          zeroes the blocks of the probes then off)
//   index_sqzd_          = full index -> sqzd index; -1 when masked
//   data_masked_         = data vector, full length, zeroed off-mask
//   cov_masked_, inv_cov_masked_
//                        = covariance and inverse, full layout, with
//                          masked rows/columns zeroed (the covariance
//                          keeps its diagonal so it stays invertible;
//                          the inverse zeroes the diagonal too)
//   data_masked_sqzd_, cov_masked_sqzd_, inv_cov_masked_sqzd_
//                        = the same content compacted to sqzd layout
//
// Moving between the layouts:
//   full -> sqzd : sqzd_theory_data_vector (drops masked entries)
//   sqzd -> full : expand_theory_data_vector_from_sqzd (zeros them)
//   full entry i sits at sqzd index index_sqzd_(i) when mask_(i) = 1
// ---------------------------------------------------------------------------
class IP
{ // InterfaceProducts: Singleton Class that holds data vector, covariance...
private:
  static constexpr std::string_view errornset = "{}: {} not set (?ill-defined) prior to this function call"sv;
  static constexpr std::string_view errornv = "{}: idx i={} not supported (min={},max={})"sv;
  public:
    static IP& get_instance() {
      static IP instance;
      return instance;
    }
    // forget mask, data, covariance and binning record (initial_setup)
    void reset();

    // stop unless the theta (space 0) or ell (space 1) bins still match
    // the ones set_mask recorded
    void check_binning(int space) const;

    bool is_mask_set() const {
      return this->is_mask_set_;
    }
    bool is_data_set() const {
      return this->is_data_set_;
    }
    bool is_inv_cov_set() const {
      return this->is_inv_cov_set_;
    }

    void set_data(std::string datavector_filename);

    template <int N, int M>
    void set_mask(std::string mask_filename, arma::Col<int>::fixed<M> ord);

    void set_inv_cov(std::string covariance_filename);

    int get_mask(const int ci) const {
      static constexpr std::string_view fn = "IP::get_mask"sv;
      if (ci >= like.Ndata || ci < 0) [[unlikely]] {
        spdlog::critical(errornv, fn, ci, 0, like.Ndata); exit(1);
      }
      return this->mask_(ci);
    }

    double get_dv_masked(const int ci) const {
      static constexpr std::string_view fn = "IP::get_dv_masked"sv;
      if (ci >= like.Ndata || ci < 0) [[unlikely]] {
        spdlog::critical(errornv,fn,ci,0,like.Ndata); exit(1);
      }
      return this->data_masked_(ci);
    }

    double get_inv_cov_masked(const int ci, const int cj) const {
      static constexpr std::string_view fn = "IP::get_inv_cov_masked"sv;
      if (ci >= like.Ndata || ci < 0) [[unlikely]] {
        spdlog::critical(errornv,fn,ci,0,like.Ndata);
        exit(1);
      }
      if (cj >= like.Ndata || cj < 0) [[unlikely]] {
        spdlog::critical(errornv,fn,cj,0,like.Ndata); exit(1);
      }
      return this->inv_cov_masked_(ci,cj);
    }

    int get_index_sqzd(const int ci) const {
      static constexpr std::string_view fn = "IP::get_index_sqzd"sv;
      if (ci >= like.Ndata || ci < 0) [[unlikely]] {
        spdlog::critical(errornv, fn, ci, 0, like.Ndata); exit(1);
      }
      return this->index_sqzd_(ci);
    }

    double get_dv_masked_sqzd(const int ci) const {
      static constexpr std::string_view fn = "IP::get_dv_masked_sqzd"sv;
      if (ci >= this->ndata_sqzd_ || ci < 0) [[unlikely]] {
        spdlog::critical(errornv, fn, ci, 0, this->ndata_sqzd_); exit(1);
      }
      return this->data_masked_sqzd_(ci);
    }

    double get_inv_cov_masked_sqzd(const int ci, const int cj) const {
      static constexpr std::string_view fn = "IP::get_inv_cov_masked_sqzd"sv;
      if (ci >= this->ndata_sqzd_ || ci < 0) [[unlikely]] {
        spdlog::critical(errornv, fn, ci, 0, this->ndata_sqzd_); exit(1);
      }
      if (cj >= this->ndata_sqzd_ || cj < 0) [[unlikely]] {
        spdlog::critical(errornv, fn, cj, 0, this->ndata_sqzd_); exit(1);
      }
      return this->inv_cov_masked_sqzd_(ci,cj);
    }

    arma::Col<double> expand_theory_data_vector_from_sqzd(arma::Col<double>) const;

    arma::Col<double> sqzd_theory_data_vector(arma::Col<double>) const;

    double get_chi2(arma::Col<double> datavector) const;

    int get_ndata() const {
      return this->ndata_;
    }
    int get_ndata_blocks() const {
      return this->ndata_blocks_;
    }
    int get_probe(const int i) const {
      return this->probe_[i];
    }
    arma::Col<int> get_mask() const {
      return this->mask_;
    }
    arma::Col<double> get_dv_masked() const {
      return this->data_masked_;
    }
    arma::Mat<double> get_cov_masked() const{
      return this->cov_masked_;
    }
    arma::Mat<double> get_inv_cov_masked() const {
      return this->inv_cov_masked_;
    }
    int get_ndata_sqzd() const {
      return this->ndata_sqzd_;
    }
    arma::Col<double> get_dv_masked_sqzd() const {
      return this->data_masked_sqzd_;
    }
    arma::Mat<double> get_cov_masked_sqzd() const {
      return this->cov_masked_sqzd_;
    }
    arma::Mat<double> get_inv_cov_masked_sqzd() const {
      return this->inv_cov_masked_sqzd_;
    }
  private:
    bool is_mask_set_ = false;
    bool is_data_set_ = false;
    bool is_inv_cov_set_ = false;
    int ndata_ = 0;
    int ndata_sqzd_ = 0;
    int ndata_blocks_ = 0;
    int probe_[NPROBES] = {0};
    // Binning record written by set_mask and read by check_binning.
    int space_ = -1; // 0 real, 1 Fourier, -1 no mask loaded
    int ntheta_ = 0; // real space: number of theta bins (Ntable.Ntheta)
    std::array<double, 2> theta_range_ = {}; // real space: Ntable.vt, rad
    std::vector<double> band_centers_; // Fourier: like.ell[0 .. Ncl-1]
    std::string mask_filename_;
    std::string cov_filename_;
    std::string data_filename_;
    arma::Col<int> mask_;
    arma::Col<double> data_masked_;
    arma::Mat<double> cov_masked_;
    arma::Col<int> index_sqzd_;
    arma::Mat<double> inv_cov_masked_;
    arma::Col<double> data_masked_sqzd_;
    arma::Mat<double> cov_masked_sqzd_; 
    arma::Mat<double> inv_cov_masked_sqzd_;
    IP() = default;
    IP(IP const&) = delete;
};
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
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

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Length of each probe block of the Mx2pt data vector.
//
// Template letters, shared by every Mx2pt template below:
//   N = data-vector space: 0 = real (theta bins), 1 = fourier (ells)
//   M = number of two-point probes: 3 = 3x2pt, 6 = 6x2pt
//
// Block sizes (Nlen = Ntable.Ntheta real / like.Ncl fourier):
//   sizes(0) = 2*Ntheta*shear_Npowerspectra  real ss: xi+ and xi-
//            = Ncl*shear_Npowerspectra       fourier ss: EE only
//   sizes(1) = Nlen*ggl_Npowerspectra        gs (lens, source) pairs
//   sizes(2) = Nlen*clustering_Npowerspectra gg auto pairs
//   sizes(3) = Nlen*clustering_nbin          gk: one row per lens bin
//   sizes(4) = Nlen*shear_nbin               ks: one row per source bin
//   sizes(5) = nbins_kk_bandpower, or Ncl in the plain-C_kk mode
//              (IPCMB::is_kk_bandpower() picks the branch)
//
// The factor 2 in real ss is the xi+/xi- stacking. Sizes are counted
// whether or not a probe is enabled: disabled blocks keep their slots
// and are zeroed by IP::set_mask, so the data/mask/cov file layout
// never depends on the probe selection.
// ---------------------------------------------------------------------------
template <int N, int M>
arma::Col<int>::fixed<M> compute_data_vector_Mx2pt_N_sizes() 
{
  static constexpr std::string_view errbegins = "Begins Execution"sv;
  static constexpr std::string_view errends = "Ends Execution"sv;
  static constexpr std::string_view fname = "compute_data_vector_Mx2pt_N_sizes"sv;
  using spdlog::debug; using spdlog::info;
  debug("{}: {}", fname, errbegins);
  static_assert(0 == N || 1 == N, "N must be 0 (real) or 1 (fourier)");
  static_assert(3 == M || 6 == M, "M must be 3 (3x2pt) or 6 (6x2pt)");
  arma::Col<int>::fixed<2> Nlen = {Ntable.Ntheta, like.Ncl};
  arma::Col<int>::fixed<M> sizes;
  if constexpr (N == 0) {
    sizes(0) = 2*Ntable.Ntheta*tomo.shear_Npowerspectra;
  } 
  else {
    sizes(0) = like.Ncl*tomo.shear_Npowerspectra;
  } 
  sizes(1) = Nlen[N]*tomo.ggl_Npowerspectra;
  sizes(2) = Nlen[N]*tomo.clustering_Npowerspectra;
  if constexpr (6 == M) {
    IPCMB& cmb = IPCMB::get_instance();
    sizes(3) = Nlen[N]*redshift.clustering_nbin;
    sizes(4) = Nlen[N]*redshift.shear_nbin;
    sizes(5) = cmb.is_kk_bandpower() == 1 ? cmb.get_nbins_kk_bandpower() : like.Ncl;
  }
  debug("{}: {}", fname, errends);
  return sizes;
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// One-call setup of the measurement side: computes the block sizes,
// sets like.Ndata to their sum, then fills the IP singleton from the
// three files.
//
//   compute_..._sizes<N,M>() -> like.Ndata = sum of the block sizes
//     -> IP::set_mask    (needs like.Ndata; builds the sqzd index map)
//     -> IP::set_data    (needs the mask to zero and compact the data)
//     -> IP::set_inv_cov (needs the mask to zero, invert and compact)
//
// A second call (a new mask, in a notebook) replaces the first.
//
// Parameters:
//   cov, mask, data - file paths handed to the IP setters
//   ord             - block ordering (see ..._starts below)
// ---------------------------------------------------------------------------
template <int N, int M> 
void init_data_Mx2pt_N(
    std::string cov, 
    std::string mask, 
    std::string data, 
    arma::Col<int>::fixed<M> ord
  )
{
  static constexpr std::string_view errbegins = "Begins Execution"sv;
  static constexpr std::string_view errends = "Ends Execution"sv;
  static constexpr std::string_view fname = "init_data_Mx2pt_N"sv;
  using spdlog::debug; using spdlog::info;
  debug("{}: {}", fname, errbegins);
  arma::Col<int>::fixed<M> ndv = compute_data_vector_Mx2pt_N_sizes<N,M>();
  like.Ndata = 0;
  for(int i=0; i<(int) ndv.n_elem; i++) {
    like.Ndata += ndv(i);
  }
  IP& survey = IP::get_instance();
  survey.set_mask<N,M>(mask, ord);  // set_mask must be called first
  survey.set_data(data);
  survey.set_inv_cov(cov);
  debug("{}: {}", fname, errends);
  return;
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Offset of each probe block inside the data vector.
//
// ord(i) = the slot probe block i occupies in the stored vector, so
// start(i) = the summed sizes of the blocks in earlier slots. Worked
// example, the canonical ord = {0, 1, 2} (ss, gs, gg in file order):
//
//   start(0) = 0                     ss block first
//   start(1) = sizes(0)              gs after ss
//   start(2) = sizes(0) + sizes(1)   gg after both
//
// Invariant: ord must be a self-inverse permutation of 0..M-1 (the
// identity, or disjoint swaps). The loop reads stable_sort_index(ord)
// both as "how many blocks precede probe i" and as "which block sits
// in slot j", and the two readings coincide only for self-inverse ord.
// Every project interface passes the identity.
// ---------------------------------------------------------------------------
template <int N, int M>
arma::Col<int>::fixed<M> compute_data_vector_Mx2pt_N_starts(arma::Col<int>::fixed<M> ord) 
{
  static constexpr std::string_view errbegins = "Begins Execution"sv;
  static constexpr std::string_view errends = "Ends Execution"sv;
  static constexpr std::string_view fname = "compute_data_vector_Mx2pt_N_starts"sv;
  using spdlog::debug; using spdlog::info;
  debug("{}: {}", fname, errbegins);
  static_assert(0 == N || 1 == N, "N must be 0 (real) or 1 (fourier)");
  static_assert(3 == M || 6 == M, "M must be 3 (3x2pt) or 6 (6x2pt)");
  using namespace arma;
  Col<int>::fixed<M> sizes = compute_data_vector_Mx2pt_N_sizes<N,M>();
  auto indices = conv_to<Col<int>>::from(stable_sort_index(ord, "ascend"));
  Col<int>::fixed<M> start(arma::fill::zeros);
  for(int i=0; i<M; i++) {
    for(int j=0; j<indices(i); j++) {
      start(i) += sizes(indices(j));
    }
  }
  debug("{}: {}", fname, errends);
  return start; 
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Apply shear calibration (and optionally the gs point mass) to one
// probe block of a theory vector, and hard-zero its masked entries.
//
// Template letters: N = 0 real / 1 fourier; M = the probe block below;
// P = 1 adds the point-mass term (real-space gs only), P = 0 skips it.
//
// Per-probe action (index runs over the block starting at `start`):
//   M = 0  ss  dv *= (1+m_i)(1+m_j)    one factor per source bin; in
//              real space the xi- half-block gets the same treatment
//   M = 1  gs  dv += PM(zl, zs, theta) real space with P = 1 only,
//              then dv *= (1+m_zs)     the source-bin factor
//   M = 2  gg  mask-zeroing only
//   M = 3  gk  mask-zeroing only
//   M = 4  ks  dv *= (1+m_nz)          one source bin
//   M = 5  kk  mask-zeroing only (bandpower or plain-Ncl length)
//
// Why theory picks up (1+m): the data vector on disk is not corrected
// for the multiplicative shear bias, so the prediction absorbs it -
// each source shear leg contributes one sampled (1+m) factor, hence
// two factors for ss and one for gs/ks. Masked entries are set to 0
// either way, matching the zeroed rows of the masked covariance.
//
// A block whose like.probe[] flag is off is skipped entirely.
// ---------------------------------------------------------------------------
template <int N, int M, int P = 1> 
void add_calib_and_set_mask_X_N(arma::Col<double>& dv, const int start)
{
  static constexpr std::string_view errbegins = "Begins Execution"sv;
  static constexpr std::string_view errends = "Ends Execution"sv;
  static constexpr std::string_view fname = "compute_add_calib_and_set_mask_Mx2pt_N"sv;
  using spdlog::debug; using spdlog::info;
  debug("{}<{},{},{}>: {}", fname, N, M, P, errbegins);
  using vector = arma::Col<double>;
  static_assert(0 == N || 1 == N, "N must be 0 (real) or 1 (fourier)");
  static_assert(P == 0 || P == 1, "P must be 0/1 (include PM))");
  IP& survey = IP::get_instance();
  arma::Col<int>::fixed<2> Nlen = {Ntable.Ntheta, like.Ncl};

  if constexpr (0 == M) {
    if (1 == like.probe[PROBE_SS]) { 
      for (int nz=0; nz<tomo.shear_Npowerspectra; nz++) {
        const int z1 = Z1(nz);
        const int z2 = Z2(nz);
        for (int i=0; i<Nlen[N]; i++) {
          int index = start + Nlen[N]*nz + i;
          if (survey.get_mask(index)) {
            dv(index) *= (1.0 + nuisance.shear_calibration_m[z1])*
                         (1.0 + nuisance.shear_calibration_m[z2]);
          }
          else {
            dv(index) = 0.0;
          }
          if constexpr (N == 0) { 
            index += Nlen[N]*tomo.shear_Npowerspectra;
            if (survey.get_mask(index)) {
              dv(index) *= (1.0 + nuisance.shear_calibration_m[z1])*
                           (1.0 + nuisance.shear_calibration_m[z2]);
            }
            else {
              dv(index) = 0.0;
            }
          }
        }
      }
    }
  }
  else if constexpr (1 == M) {
    if (1 == like.probe[PROBE_GS]) {
      for (int nz=0; nz<tomo.ggl_Npowerspectra; nz++) {
        const int zs = ZS(nz);
        for (int i=0; i<Nlen[N]; i++) {
          const int index = start + Nlen[N]*nz + i;
          if (survey.get_mask(index)) {
            if constexpr (0 == N && 1 == P) {
              // rebuilds the full theta grid once per unmasked
              // (pair, bin) entry - the innermost loop of the block
              vector theta = compute_binning_real_space();
              const int zl = ZL(nz);
              dv(index) += PointMass::get_instance().get_pm(zl,zs,theta(i));
            }
            dv(index) *= (1.0+nuisance.shear_calibration_m[zs]);
          }
          else {
            dv(index) = 0.0;
          }
        }
      }
    }
  }
  else if constexpr (2 == M) {
    if (1 == like.probe[PROBE_GG]) {
      for (int nz=0; nz<tomo.clustering_Npowerspectra; nz++) {
        for (int i=0; i<Nlen[N]; i++) {
          const int index = start + Nlen[N]*nz + i;
          if (!survey.get_mask(index)) {
            dv(index) = 0.0;
          }
        }
      }
    }
  }
  else if constexpr (3 == M) {
    if (1 == like.probe[PROBE_GK]) {
      for (int nz=0; nz<redshift.clustering_nbin; nz++) {
        for (int i=0; i<Nlen[N]; i++) {
          const int index = start + Nlen[N]*nz + i;
          if (!survey.get_mask(index)) {
            dv(index) = 0.0;
          }
        }
      }
    }
  }
  else if constexpr (4 == M) {
    if (1 == like.probe[PROBE_KS]) {
      for (int nz=0; nz<redshift.shear_nbin; nz++) {
        for (int i=0; i<Nlen[N]; i++) {
          const int index = start + Nlen[N]*nz + i; 
          if (survey.get_mask(index)) {
            dv(index) *= (1.0 + nuisance.shear_calibration_m[nz]);
          }
          else {
            dv(index) = 0.0;
          }
        }
      }
    }
  }
  else if constexpr (5 == M) {
    if (1 == like.probe[PROBE_KK]) {
      IPCMB& cmb = IPCMB::get_instance();
      if (0 == cmb.is_kk_bandpower()) {
        for (int i=0; i<like.Ncl; i++) {
          const int index = start + i; 
          if (!survey.get_mask(index)) {
            dv(index) = 0.0;
          }
        }
      }
      else {
        const int nbp = cmb.get_nbins_kk_bandpower();
        for (int i=0; i<nbp; i++) { // Loop through bandpower bins
          const int index = start + i; 
          if (!survey.get_mask(index)) {        
            dv(index) = 0.0;
          }
        }
      }
    }
  }
  debug("{}<{},{},{}>: {}", fname, N, M, P, errends);
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Whole-vector wrapper of the above: computes the block starts from
// ord and runs add_calib_and_set_mask_X_N on every probe block (3 or
// 6 of them), returning the modified copy. It first checks that the
// theta or ell bins still match the loaded mask (IP::check_binning),
// since the mask is applied row by row.
// ---------------------------------------------------------------------------
template <int N, int M, int P> 
arma::Col<double> compute_add_calib_and_set_mask_Mx2pt_N(
    arma::Col<double> data_vector, 
    arma::Col<int>::fixed<M> ord
  )
{
  static constexpr std::string_view errbegins = "Begins Execution"sv;
  static constexpr std::string_view errends = "Ends Execution"sv;
  static constexpr std::string_view fname = "compute_add_calib_and_set_mask_Mx2pt_N"sv;
  using spdlog::debug; using spdlog::info;
  debug("{}<{},{},{}>: {}", fname, N, M, P, errbegins);
  static_assert(0 == N || 1 == N, "N must be 0 (real) or 1 (fourier)");
  static_assert(3 == M || 6 == M, "M must be 3 (3x2pt) or 6 (6x2pt)");
  static_assert(P == 0 || P == 1, "P must be 0/1 (include PM))");
  IP::get_instance().check_binning(N);
  arma::Col<int>::fixed<M> start = compute_data_vector_Mx2pt_N_starts<N,M>(ord);
  add_calib_and_set_mask_X_N<N,0,P>(data_vector, start(0));
  add_calib_and_set_mask_X_N<N,1,P>(data_vector, start(1));
  add_calib_and_set_mask_X_N<N,2,P>(data_vector, start(2));
  if constexpr (6 == M) {
    add_calib_and_set_mask_X_N<N,3,P>(data_vector, start(3));
    add_calib_and_set_mask_X_N<N,4,P>(data_vector, start(4));
    add_calib_and_set_mask_X_N<N,5,P>(data_vector, start(5));
  }
  debug("{}<{},{},{}>: {}", fname, N, M, P, errends);
  return data_vector;
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Fill one probe block of the theory vector dv (full layout) with its
// engine, then hand the block to add_calib_and_set_mask_X_N.
//
// M = probe = engine (real N = 0 / fourier N = 1):
//   M = 0  ss  xi_pm_tomo (xi+ half-block, then xi-)
//              / C_ss_tomo_limber_nointerp_ells (EE only)
//   M = 1  gs  w_gammat_tomo / C_gs_tomo_limber_nointerp_ells or the
//              non-Limber C_gs_tomo_ells (like.adopt_limber[LIMBER_GS] picks)
//   M = 2  gg  w_gg_tomo / C_gg_tomo_limber_nointerp_ells or the
//              non-Limber C_gg_tomo_ells (like.adopt_limber[LIMBER_GG] picks)
//   M = 3  gk  w_gk_tomo (real only; fourier: no engine, block stays
//              at the caller's zeros)
//   M = 4  ks  w_ks_tomo (real only; fourier: no engine, ditto)
//   M = 5  kk  C_kk_limber (C_kk_limber_nointerp at l <= LMIN_tab),
//              plain or bandpower branch
//
// Real-space engines evaluate only mask == 1 entries. The Fourier
// engines (the ss/gs/gg batch calls and the kk bandpower sum over L)
// compute every entry and copy only mask == 1 slots into dv, so the
// mask does not shrink the Fourier runtime. Afterwards
// add_calib_and_set_mask_X_N hard-zeros every masked slot, so masked
// entries end at 0 whatever the caller passed.
//
// Fourier ss also skips ells at or above like.lmax_shear: those
// entries keep theory 0 even where the mask is 1, and the data and
// inverse covariance keep them, so the mask file must also exclude
// them or chi2 compares the data there against 0.
//
// kk bandpower branch (IPCMB::is_kk_bandpower() == 1):
//   zero the bands -> C_kk(L) at every integer L in [lminbp, lmaxbp]
//     -> band j += binning_matrix(j, L - lminbp) * C_kk(L)
//     -> band j -= theory_offset(j)   (primary-CMB marginalization)
// ---------------------------------------------------------------------------
template <int N, int M> 
void compute_X_N_masked(arma::Col<double>& dv, const int start)
{
  static constexpr std::string_view errbegins = "Begins Execution"sv;
  static constexpr std::string_view errends = "Ends Execution"sv;
  static constexpr std::string_view fname = "compute_X_N_masked"sv;
  using spdlog::debug; using spdlog::info;
  debug("{}<{},{}>: {}", fname, N, M, errbegins);
  static_assert(0 == N || 1 == N, "N must be 0 (real) or 1 (fourier)");
  IP& survey = IP::get_instance();
  arma::Col<int>::fixed<2> Nlen = {Ntable.Ntheta, like.Ncl};

  if constexpr (0 == M) {
    if (1 == like.probe[PROBE_SS]) {
      if constexpr (0 == N) {
        for (int nz = 0; nz < tomo.shear_Npowerspectra; nz++) {
          const int z1 = Z1(nz);
          const int z2 = Z2(nz);
          for (int i = 0; i < Nlen[N]; i++) {
            int index = start + Nlen[N]*nz + i;
            if (survey.get_mask(index)) {
              dv(index) = xi_pm_tomo(1, i, z1, z2, 1);
            }  
            index += Nlen[N]*tomo.shear_Npowerspectra;
            if (survey.get_mask(index)) {
              dv(index) = xi_pm_tomo(-1, i, z1, z2, 1);
            } 
          }
        }
      }
      else {
        
        double** out_EE = (double**) malloc2d(tomo.shear_Npowerspectra, Nlen[N]);
        double** out_BB = (double**) malloc2d(tomo.shear_Npowerspectra, Nlen[N]);
        C_ss_tomo_limber_nointerp_ells(like.ell, like.Ncl,
                                       tomo.shear_Npowerspectra,
                                       out_EE, 
                                       out_BB);

        for (int nz = 0; nz < tomo.shear_Npowerspectra; nz++) {
          for (int i=0; i<Nlen[N]; i++) {
            const int index = start + Nlen[N]*nz + i;
            if (survey.get_mask(index) && (like.ell[i] < like.lmax_shear)) {
              dv(index) = out_EE[nz][i];
            }
          }
        }
        free(out_EE);
        free(out_BB);
      }
      add_calib_and_set_mask_X_N<N,M>(dv, start);
    }
  }
  else if constexpr (1 == M) {
    if (1 == like.probe[PROBE_GS]) {
      if constexpr (0 == N) {
        for (int nz = 0; nz < tomo.ggl_Npowerspectra; nz++) {
          const int zl = ZL(nz);
          const int zs = ZS(nz);
          for (int i = 0; i < Nlen[N]; i++) {
            const int index = start + Nlen[N]*nz + i;
            if (survey.get_mask(index)) {
              dv(index) = w_gammat_tomo(i, zl, zs, like.adopt_limber[LIMBER_GS]);
            }
          }
        }
      }
      else {        
        
        double** out = (double**) malloc2d(tomo.ggl_Npowerspectra, Nlen[N]);

        if (1 == like.adopt_limber[LIMBER_GS]) {
          C_gs_tomo_limber_nointerp_ells(like.ell,
                                         Nlen[N],
                                         tomo.ggl_Npowerspectra,
                                         out);
        }
        else {
          C_gs_tomo_ells(like.ell,
                                  Nlen[N],
                                  tomo.ggl_Npowerspectra,
                                  out);
        }

        for (int nz = 0; nz < tomo.ggl_Npowerspectra; nz++) {
          for (int i=0; i<Nlen[N]; i++) {
            const int index = start + Nlen[N]*nz + i;
            if (survey.get_mask(index)) {
              dv(index) = out[nz][i];
            }
          }
        }
        free(out);
      }
      add_calib_and_set_mask_X_N<N,M>(dv, start);
    }
  }
  else if constexpr (2 == M) {
    if (1 == like.probe[PROBE_GG]) {
      double** out = NULL; // Fourier space: every multipole in one batch
      if constexpr (N != 0) {
        out = (double**) malloc2d(tomo.clustering_Npowerspectra, Nlen[N]);
        if (1 == like.adopt_limber[LIMBER_GG]) {
          C_gg_tomo_limber_nointerp_ells(like.ell, 
                                         Nlen[N],
                                         tomo.clustering_Npowerspectra, 
                                         out);
        }
        else {
          C_gg_tomo_ells(like.ell, 
                         Nlen[N],
                         tomo.clustering_Npowerspectra, 
                         out);
        }
      }
      for (int nz=0; nz<tomo.clustering_Npowerspectra; nz++) {
        for (int i=0; i<Nlen[N]; i++) {
          const int index = start + Nlen[N]*nz + i;
          if (survey.get_mask(index)) {
            if constexpr (N == 0) {  
              dv(index) = w_gg_tomo(i, nz, nz, like.adopt_limber[LIMBER_GG]);
            }
            else {
              dv(index) = out[nz][i];
            }
          }
        }
      }
      if (out != NULL) free(out);
      add_calib_and_set_mask_X_N<N,M>(dv, start);
    }
  }
  else if constexpr (3 == M) {
    if (1 == like.probe[PROBE_GK]) {
      for (int nz=0; nz<redshift.clustering_nbin; nz++) {
        if constexpr (N == 0) {
          for (int i=0; i<Ntable.Ntheta; i++) {
            const int index = start + Ntable.Ntheta*nz + i;
            if (survey.get_mask(index)) {
              if constexpr (N == 0) {  
                dv(index) = w_gk_tomo(i, nz, 1);
              }
              else {
                spdlog::critical("not implemented");
                exit(1);
              }
            }
          }
        }
      }
      add_calib_and_set_mask_X_N<N,M>(dv, start);
    }
  }
  else if constexpr (4 == M) {
    if (1 == like.probe[PROBE_KS]) {
      for (int nz=0; nz<redshift.shear_nbin; nz++) {
        if constexpr (N == 0) {
          for (int i=0; i<Ntable.Ntheta; i++) {
            const int index = start + Ntable.Ntheta*nz + i; 
            if (survey.get_mask(index)) {
              if constexpr (N == 0) { 
                dv(index) = w_ks_tomo(i, nz, 1);
              }
              else {
                spdlog::critical("not implemented");
                exit(1);
              }
            }
          }
        }
      }
      add_calib_and_set_mask_X_N<N,M>(dv, start);
    }
  }
  else if constexpr (5 == M) {
    if (1 == like.probe[PROBE_KK]) {
      IPCMB& cmb = IPCMB::get_instance();
      if (0 == cmb.is_kk_bandpower()) {
        for (int i=0; i<like.Ncl; i++) {
          const int index = start + i; 
          if (survey.get_mask(index)) {
            const double l = like.ell[i];
            dv(index) = (l<=limits.LMIN_tab) ? C_kk_limber_nointerp(l,0) : 
                                               C_kk_limber(l);
          }
        }
      }
      else {
        const int nbp = cmb.get_nbins_kk_bandpower();
        const int lminbp = cmb.get_lmin_kk_bandpower();
        const int lmaxbp = cmb.get_lmax_kk_bandpower();
        for (int j=0; j<nbp; j++) {
          const int index = start + j; 
          if (survey.get_mask(index)) {        
            dv(index) = 0.0;
          }
        }
        for (int L=lminbp; L<lmaxbp + 1; L++) {
          const double Ckk = (L <= limits.LMIN_tab) ? 
            C_kk_limber_nointerp((double) L, 0) : C_kk_limber((double) L);
          for (int j=0; j<nbp; j++) { // Loop through bandpower bins
            const int index = start + j; 
            if (survey.get_mask(index)) {        
              dv(index) += (Ckk*cmb.get_kk_binning_matrix(j, L-lminbp));
            }
          }
        }
        for (int j=0; j<nbp; j++) { // offset due to marginalizing over primary CMB
          const int index = start + j;
          if (survey.get_mask(index)) {
            dv(index) -= cmb.get_kk_theory_offset(j);
          }
        }
      }
      add_calib_and_set_mask_X_N<N,M>(dv, start);
    }
  }
  debug("{}<{},{}>: {}", fname, N, M, errends);
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// The cobaya-facing theory vector: the masked Mx2pt prediction in the
// full layout.
//
//   sizes -> starts(ord) -> dv = zeros(like.Ndata)
//     -> compute_X_N_masked per probe block (engines fill mask == 1)
//        -> add_calib_and_set_mask_X_N inside each block
//     -> full-length masked theory vector (zeros off-mask)
//
// N = 0 real / 1 fourier; M = 3 (ss, gs, gg) or 6 (+ gk, ks, kk).
// The result matches data_masked_ entry by entry: IP::get_chi2
// squeezes both and contracts with the squeezed inverse covariance.
// ---------------------------------------------------------------------------
template <int N, int M> 
arma::Col<double> compute_Mx2pt_N_masked(arma::Col<int>::fixed<M> ord)
{
  static constexpr std::string_view errbegins = "Begins Execution"sv;
  static constexpr std::string_view errends = "Ends Execution"sv;
  static constexpr std::string_view fname = "compute_Mx2pt_N_masked"sv;
  using spdlog::debug; using spdlog::info;
  debug("{}<{},{}>: {}", fname, N, M, errbegins);
  static_assert(0 == N || 1 == N, "N must be 0 (real) or 1 (fourier)");
  static_assert(3 == M || 6 == M, "M must be 3 (3x2pt) or 6 (6x2pt)");
  arma::Col<int>::fixed<M> start = compute_data_vector_Mx2pt_N_starts<N,M>(ord);
  // The measurement binning and total block length must still match
  // the loaded mask, data and covariance.
  arma::Col<int>::fixed<M> sizes = compute_data_vector_Mx2pt_N_sizes<N,M>();
  IP& ip = IP::get_instance();
  ip.check_binning(N);
  if (arma::accu(sizes) != ip.get_ndata_blocks()) [[unlikely]] {
    spdlog::critical("{}<{},{}>: the data-vector layout has {} entries but "
                     "the loaded mask has {}: re-run init_data",
                     fname, N, M, arma::accu(sizes), ip.get_ndata_blocks());
    exit(1);
  }
  // and so must the probe selection the mask zeroed its blocks with
  for (int i=0; i<NPROBES; i++) {
    if (like.probe[i] != ip.get_probe(i)) [[unlikely]] {
      spdlog::critical("{}<{},{}>: the probes changed after init_data "
                       "(init_probes): re-run init_data", fname, N, M);
      exit(1);
    }
  }
  arma::Col<double> data_vector(like.Ndata, arma::fill::zeros); 
  compute_X_N_masked<N,0>(data_vector, start(0));
  compute_X_N_masked<N,1>(data_vector, start(1));
  compute_X_N_masked<N,2>(data_vector, start(2));
  if constexpr (6 == M) {
    compute_X_N_masked<N,3>(data_vector, start(3));
    compute_X_N_masked<N,4>(data_vector, start(4));
    compute_X_N_masked<N,5>(data_vector, start(5));
  }
  debug("{}<{},{}>: {}", fname, N, M, errends);
  return data_vector;
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Baryon principal components: the directions, in data space, along
// which the registered hydro scenarios push the theory vector away
// from the dark-matter-only prediction.
//
// Pipeline (vectors in the sqzd layout until the final expansion):
//   dv_dm = theory with baryons reset
//   D.col(i) = dv(scenario i) - dv_dm      difference matrix
//   inv_L * D                              whiten with L = chol(cov):
//                                          differences in noise units
//   svd(U, s, V, inv_L * D)                rank modes by significance
//   PC = L * U                             map back to data space
//   R.col(i) = expand_..._from_sqzd(PC.col(i))   full layout
//
// The whitening makes the SVD order modes by chi2 impact rather than
// raw amplitude. The likelihood then samples amplitudes Q_i of the
// leading columns (compute_add_baryons_pcs adds sum_i Q_i PC_i).
// Every theory evaluation here draws a fresh cosmology.random nonce
// so the C-side caches rebuild with and without each contamination.
//
// Parameters:
//   ord - block ordering (see compute_data_vector_Mx2pt_N_starts)
//
// Returns:
//   (ndata x nscenarios) matrix: column i = PC i in the full layout
// ---------------------------------------------------------------------------
template <int N, int M> 
arma::Mat<double> compute_baryon_pcas_Mx2pt_N(arma::Col<int>::fixed<M> ord)
{
  using spdlog::debug; using spdlog::info;
  using matrix = arma::Mat<double>; using vector = arma::Col<double>;
  static constexpr std::string_view fname = "compute_baryon_pcas_Mx2pt_N"sv;
  static_assert(0 == N || 1 == N, "N must be 0 (real) or 1 (fourier)");
  static_assert(3 == M || 6 == M, "M must be 3 (3x2pt) or 6 (6x2pt)");
  IP& ip = IP::get_instance();
  const int ndata = ip.get_ndata();
  const int ndata_sqzd = ip.get_ndata_sqzd();
  BaryonScenario& bs = BaryonScenario::get_instance();
  const int nscenarios = bs.nscenarios();

  // Compute Cholesky Decomposition of the Covariance Matrix --------------
  // The factorization runs on one thread (ScopedSerialAlgebra: the
  // OpenMP OpenBLAS resizes its team on every call outside a parallel
  // region, and threaded factorizations have produced wrong results);
  // the scope closes before the scenario loop below, whose data-vector
  // evaluations keep the full CosmoLike team.
  debug("{}: Cholesky Decomposition of the cov Matrix begins", fname);
  matrix L, inv_L;
  {
    [[maybe_unused]] const ScopedSerialAlgebra serial_algebra;
    L = arma::chol(ip.get_cov_masked_sqzd(), "lower");
    inv_L = arma::inv(L);
  }
  debug("{}: Cholesky Decomposition of the cov Matrix ends", fname);

  // Compute Dark Matter data vector --------------------------------------
  debug("{}: Comp. DM only data vector begins", fname);
  cosmology.random = RandomNumber::get_instance().get(); // clear cosmolike cache
  reset_bary_struct(); // make sure there is no baryon contamination
  vector dv_dm = ip.sqzd_theory_data_vector(compute_Mx2pt_N_masked<N,M>(ord));
  debug("{}: Comp. DM only data vector ends", fname);
  // Compute data vector for all Baryon scenarios -------------------------
  matrix D = matrix(ndata_sqzd, nscenarios);
  for (int i=0; i<nscenarios; i++) {
    debug("{}: comp. dv w/ scenario {} begins", fname, bs.get_scenario(i));
    cosmology.random = RandomNumber::get_instance().get(); // clear cosmolike cache
    if (bs.is_allsims_file_set()) {// new api
      init_baryons_contamination(bs.get_scenario(i), bs.get_allsims_file());
    } else { // old api
      init_baryons_contamination(bs.get_scenario(i));
    }
    vector dv = ip.sqzd_theory_data_vector(compute_Mx2pt_N_masked<N,M>(ord));
    D.col(i) = dv - dv_dm;
    debug("{}: comp. dv w/ scenario {} ends", fname, bs.get_scenario(i));
  }
  reset_bary_struct();
  cosmology.random = RandomNumber::get_instance().get();  // clear cosmolike cache

  // weight the diff matrix by inv_L; then SVD ----------------------------
  // one thread again for the decomposition and the dense products
  matrix U, V, PC;
  vector s;
  {
    [[maybe_unused]] const ScopedSerialAlgebra serial_algebra;
    arma::svd(U, s, V, inv_L * D);

    // compute PCs --------------------------------------------------------
    PC = L * U;
  }

  // Expand the number of dims --------------------------------------------
  matrix R = matrix(ndata, nscenarios); 
  for (int i=0; i<nscenarios; i++) {
    R.col(i) = ip.expand_theory_data_vector_from_sqzd(PC.col(i));
  }
  return R;
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Build the mask and the full <-> sqzd index map. Must run before
// set_data and set_inv_cov: both compact through index_sqzd_.
//
// Stages:
//   read column 1 of the mask file (like.Ndata rows)
//     -> validate: every entry is 0 or 1 (after the +1e-13
//        float-to-int rounding guard)
//     -> zero the blocks of probes disabled by init_probes: the file
//        mask and the like.probe[] flags both gate an entry
//     -> ndata_sqzd_ = number of surviving 1s (must be > 0)
//     -> index_sqzd_(i) = running count of 1s before i, -1 if masked
//   and record the theta or ell binning for check_binning
//
// The probe-flag zeroing walks the sizes/starts<N,M>(ord) blocks, so
// the mask file always carries the full M-probe layout even when some
// probes are disabled.
// ---------------------------------------------------------------------------
template <int N, int M> 
void IP::set_mask(std::string mask_filename, arma::Col<int>::fixed<M> ord)
{
  static constexpr std::string_view debug1 = "{}: mask file {} left {} non-masked elements after masking"sv;
  static constexpr std::string_view errleii = "logical error, internal inconsistent"sv;
  static constexpr std::string_view fname = "IP::set_mask"sv;
  static constexpr std::string_view errornset = "{}: {} not set (?ill-defined) prior to this function call"sv;
  static constexpr std::string_view errorndp = "{}: mask file {} left no data points after masking"sv;
  static constexpr std::string_view errorim = "{}: inconsistent mask"sv;
  using matrix = arma::Mat<double>;
  if (!(like.Ndata>0)) [[unlikely]] {
    spdlog::critical(errornset,fname, "like.Ndata"); exit(1);
  }

  this->ndata_ = like.Ndata;
  this->mask_.set_size(this->ndata_);
  this->mask_filename_ = mask_filename;
  
  matrix table = read_table(mask_filename);
  if (table.n_rows != static_cast<arma::uword>(this->ndata_) ||
      table.n_cols < 2) [[unlikely]] {
    spdlog::critical(errorim, fname);
    exit(1);
  }
  this->is_data_set_ = false;
  this->is_inv_cov_set_ = false;
  for (int i=0; i<this->ndata_; i++) {
    const double flag = table(i,1);
    if (!std::isfinite(flag) || (flag != 0.0 && flag != 1.0)) [[unlikely]] {
      spdlog::critical("{}: invalid mask at row {}: {}", fname, i, flag);
      exit(1);
    }
    this->mask_(i) = static_cast<int>(flag);
  }

  arma::Col<int>::fixed<M> sizes = compute_data_vector_Mx2pt_N_sizes<N,M>();
  arma::Col<int>::fixed<M> start = compute_data_vector_Mx2pt_N_starts<N,M>(ord);
  this->ndata_blocks_ = arma::accu(sizes);
  for (int i=0; i<NPROBES; i++) {
    this->probe_[i] = like.probe[i];
  }
  // Record the binning the mask rows refer to (theta bins in real space,
  // band centers ell in Fourier space). check_binning compares later
  // data vectors and chi2 calls against this record.
  this->space_ = N;
  if constexpr (0 == N) {
    this->ntheta_ = Ntable.Ntheta;
    this->theta_range_ = {Ntable.vt[RANGE_MIN], Ntable.vt[RANGE_MAX]};
  }
  else {
    this->band_centers_.resize(like.Ncl);
    std::copy_n(like.ell, like.Ncl, this->band_centers_.begin());
  }
  if (0 == like.probe[PROBE_SS]) {
    const int A = start(0);
    const int B = A + sizes(0);
    for (int i=A; i<B; i++) {
      this->mask_(i) = 0;
    }
  }
  if (0 == like.probe[PROBE_GS]) 
  {
    const int A = start(1);
    const int B = A + sizes(1);
    for (int i=A; i<B; i++) {
      this->mask_(i) = 0;
    }
  }
  if (0 == like.probe[PROBE_GG]) 
  {
    const int A = start(2);
    const int B = A + sizes(2);
    for (int i=A; i<B; i++) {
      this->mask_(i) = 0;
    }
  }
  if constexpr (6 == M) {
    if (0 == like.probe[PROBE_GK]) {
      const int A = start(3);
      const int B = A + sizes(3);;
      for (int i=A; i<B; i++) {
        this->mask_(i) = 0.0;
      }
    }
    if (0 == like.probe[PROBE_KS])  {
      const int A = start(4);
      const int B = A + sizes(4);
      for (int i=A; i<B; i++) {
        this->mask_(i) = 0.0;
      }
    }
    if (0 == like.probe[PROBE_KK]) {
      const int A = start(5);
      const int B = A + sizes(5);
      for (int i=A; i<B; i++) {
        this->mask_(i) = 0.0;
      }
    }
  }
  
  this->ndata_sqzd_ = arma::accu(this->mask_);
  if(!(this->ndata_sqzd_>0)) [[unlikely]] {
    spdlog::critical(errorndp, fname, mask_filename); exit(1);
  }

  spdlog::debug(debug1, fname, mask_filename, this->ndata_sqzd_);

  this->index_sqzd_.set_size(this->ndata_);
  {
    int j=0;
    for(int i=0; i<this->ndata_; i++) {
      if(this->get_mask(i) > 0) {
        this->index_sqzd_(i) = j;
        j++;
      }
      else {
        this->index_sqzd_(i) = -1;
      }
    }
    if(j != this->ndata_sqzd_) [[unlikely]] {
      spdlog::critical("{}: {} mask operation", fname, errleii); exit(1);
    }
  }
  this->is_mask_set_ = true;
}

}  // namespace cosmolike_interface
#endif // HEADER GUARD
