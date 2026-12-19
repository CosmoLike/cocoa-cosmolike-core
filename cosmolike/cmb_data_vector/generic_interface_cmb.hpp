#pragma once
#include "cosmolike/cmb_data_vector/structs_cmb.h"
#include "cosmolike/generic_interface.hpp"

namespace cosmolike_interface
{
// Class IPCMB (Interface to the Cosmolike C global struct CMBparams cmb)

// ---------------------------------------------------------------------------
// Front end to the C global cmb (CMBparams): the CMB-lensing settings.
// get_instance() binds params_ to &cmb, so every setter/getter below
// reads and writes the C struct the cosmo2D_cmb.c kernels consume.
//
// Two kk representations coexist; is_kk_bandpower_ selects one:
//   bandpower = nbp_kk bands: binning_matrix_kk compresses C_kk(L)
//               over lbp_kk[RANGE_MIN] <= L <= lbp_kk[RANGE_MAX],
//               theory_offset_kk is subtracted per band (primary-CMB
//               marginalization), and alpha_Hartlap_cov_kkkk rescales
//               the kkkk covariance block (IP::set_inv_cov)
//   plain Ncl = C_kk read directly at the like.Ncl bin-center ells,
//               no matrix, offset or Hartlap factor
//
// A failed band load (kk_bandpower_failed_) selects neither: kk leaves
// the data vector until a valid load or reset().
//
// "wxk" names the real-space w_xk = (galaxy or shear) x CMB-kappa
// cross settings: the kappa-map beam and multipole range consumed by
// the beam/window functions (beam_cmb, w_pixel) of
// cmb_data_vector/cosmo2D_cmb.c.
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
// The functions in cmb_data_vector/generic_interface_cmb.cpp bind the
// instance under other names (cmb_iface, bands), so "cmb" there always
// means the C global struct.
// ---------------------------------------------------------------------------
class IPCMB
{
private:
  static constexpr std::string_view missing_initialization =
    "{}: {} not set (?ill-defined) prior to this function call";
  static constexpr std::string_view errornv =
    "{}: idx i={} not supported (min={},max={})";
public:
    static IPCMB& get_instance();
    ~IPCMB() = default;

    // forget every option set (initial_setup): the flags return to their
    // constructed values; the cmb struct has its own reset_cmb_struct
    void reset();

    void invalidate_kk_bandpower();

    // true after a failed band load, until a valid load or reset()
    bool kk_bandpower_failed() const {
      return this->kk_bandpower_failed_;
    }

    bool is_kk_bandpower() const;

    void update_cache(const uint64_t random);

    void set_wxk_beam_size(const double fwhm);

    void set_wxk_lminmax(
    const int lmin, // first multipole in the selected range
    const int lmax  // last CMB cross multipole (inclusive)
  );

    void set_alpha_Hartlap_cov_kkkk(const double alpha);

    void set_wxk_healpix_window(std::string healpixwin_filename);

    void set_kk_binning_mat(std::string binned_matrix_filename);

    void set_kk_theory_offset(std::string theory_offset_filename);

    void set_kk_binning_bandpower(
    const int, // number of bands
    const int, // first multipole
    const int  // last multipole, inclusive
  );

    double get_kk_binning_matrix(
    const int ci, // bandpower row index
    const int cj  // multipole column index
  ) const;

    double get_kk_theory_offset(const int ci) const;

    double get_alpha_Hartlap_cov_kkkk() const;

    int get_nbins_kk_bandpower() const;

    int get_lmin_kk_bandpower() const;

    int get_lmax_kk_bandpower() const;

  private:
    CMBparams* params_ = NULL;
    bool is_wxk_fwhm_set_ = false;
    bool is_wxk_lminmax_set_ = false;
    bool is_wxk_healpix_window_set_ = false;
    bool is_kk_bandpower_ = false;
    bool kk_bandpower_failed_ = false;
    bool is_kk_binning_matrix_set_ = false;
    bool is_kk_offset_set_ = false;
    bool is_alpha_Hartlap_cov_kkkk_set_ = false;
    // one instance only: private constructor, copy construction deleted
    IPCMB() = default;
    IPCMB(IPCMB const&) = delete;
};

void init_cmb_auto_bandpower (
    const int nbins,            // number of CMB lensing bandpowers
    const int lmin,             // first multipole in the selected range
    const int lmax,             // last multipole in the selected range
    std::string binning_matrix, // bandpower binning-matrix path
    std::string theory_offset,  // per-band theory-offset path; empty means zero
    const double alpha          // Hartlap inverse-covariance correction factor
  );

void init_cmb_cross_correlation (
    const int lmin,                 // first multipole in the selected range
    const int lmax,                 // last multipole in the selected range
    const double fwhm,              // CMB beam full width at half maximum [arcmin]
    std::string healpixwin_filename // HealPix window table path
  );

void append_cmb_blocks(
    DataVectorLayout& layout, // probe blocks and offsets in the data vector
    Space space               // Fourier or real-space layout selection
  );
void fill_cmb_blocks(
    arma::Col<double>& dv,          // full theory data vector, written in place
    const DataVectorLayout& layout, // probe blocks and offsets in the data vector
    Space space                     // Fourier or real-space layout selection
  );
void calibrate_cmb_blocks(
    arma::Col<double>& dv,         // full theory data vector, written in place
    const DataVectorLayout& layout // probe blocks and offsets in the data vector
  );

void reset_cmb();
// The gk, ks and kk quadrature factors. A project's init_accuracy_boost
// binding calls apply_cmb_accuracy_boost before the cache update
// draws the new cache key; init_accuracy_boost_cmb is the standalone
// form and draws its keys itself (Ntable.random and cmb.random).
void apply_cmb_accuracy_boost(
    double integration_accuracy_gk, // galaxy-CMB lensing quadrature factor
    double integration_accuracy_ks, // CMB lensing-shear quadrature factor
    double integration_accuracy_kk  // CMB lensing auto quadrature factor
  );

void init_accuracy_boost_cmb(
    double integration_accuracy_gk = 1.0, // galaxy-CMB lensing quadrature factor
    double integration_accuracy_ks = 1.0, // CMB lensing-shear quadrature factor
    double integration_accuracy_kk = 1.0  // CMB lensing auto quadrature factor
  );
void init_probes_cmb(std::string possible_probes);

} // namespace cosmolike_interface
