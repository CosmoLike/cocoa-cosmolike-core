#include "cosmolike/cmb_data_vector/structs_cmb.h"
#include "cosmolike/cmb_data_vector/generic_interface_cmb.hpp"
#include "cosmolike/cmb_data_vector/cosmo2D_cmb.h"

#include <boost/algorithm/string.hpp>
#include <cmath>
#include <string_view>
#include <utility>
#include <array>
#include <unordered_map>

// std::literals gives the "..."sv suffix: a std::string_view that points
// into the literal itself, which has static storage (no copy, no allocation).
// [[unlikely]] (C++20) tells the compiler a branch is rare, so it can move
// the error path out of the hot code; results do not change.
using namespace std::literals;
using spdlog::debug;
using spdlog::critical;

namespace cosmolike_interface
{
using matrix = arma::Mat<double>;
using vector = arma::Col<double>;

static constexpr std::string_view errorns2_cmb = "{}: {}={} not supported"sv;

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// Class IPCMB MEMBER FUNCTIONS: instance, flags, w_xk setters, kk getters
// (the file readers and the band declaration follow the free functions)
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// The single IPCMB instance (a function-local static). The first call
// binds params_ to the C global cmb, so every member reads and writes
// that struct.
// ---------------------------------------------------------------------------
IPCMB& IPCMB::get_instance()
{
  static IPCMB instance;
  if (NULL == instance.params_) {
    instance.params_ = &cmb;
  }
  return instance;
}

// ---------------------------------------------------------------------------
// Clear every set flag and the failed-load flag of the front end. The
// struct values are reset separately by reset_cmb_struct; reset_cmb
// calls both.
// ---------------------------------------------------------------------------
void IPCMB::reset()
{
  this->is_wxk_fwhm_set_ = false;
  this->kk_bandpower_failed_ = false;
  this->is_wxk_lminmax_set_ = false;
  this->is_wxk_healpix_window_set_ = false;
  this->is_kk_bandpower_ = false;
  this->is_kk_binning_matrix_set_ = false;
  this->is_kk_offset_set_ = false;
  this->is_alpha_Hartlap_cov_kkkk_set_ = false;
  return;
}

// ---------------------------------------------------------------------------
// Discard the kk band representation after a failed load
// (init_cmb_auto_bandpower calls it when the load throws).
//
// - Frees the band matrix and the offsets, sets nbp_kk and lbp_kk to 0
//   and the Hartlap factor to 1, clears the band flags and raises
//   kk_bandpower_failed_.
// - Only kk changes: the w_xk cross settings (beam, range, pixel
//   window) stay as they were.
// - While the flag is raised, append_cmb_blocks gives kk zero rows and
//   fill_cmb_blocks refuses to predict kk. A valid
//   set_kk_binning_bandpower or reset() clears it.
// ---------------------------------------------------------------------------
void IPCMB::invalidate_kk_bandpower()
{
  // A missing band matrix must never silently select the unbinned
  // spectrum, even when both representations have the same row count.
  this->kk_bandpower_failed_ = true;
  this->is_kk_bandpower_ = false;
  this->is_kk_binning_matrix_set_ = false;
  this->is_kk_offset_set_ = false;
  this->is_alpha_Hartlap_cov_kkkk_set_ = false;
  this->params_->nbp_kk = 0;
  this->params_->lbp_kk[RANGE_MIN] = 0;
  this->params_->lbp_kk[RANGE_MAX] = 0;
  this->params_->alpha_Hartlap_cov_kkkk = 1.0;
  if (NULL != this->params_->binning_matrix_kk) {
    free(this->params_->binning_matrix_kk);
    this->params_->binning_matrix_kk = NULL;
  }
  if (NULL != this->params_->theory_offset_kk) {
    free(this->params_->theory_offset_kk);
    this->params_->theory_offset_kk = NULL;
  }
}

// true when kk is predicted as band powers, false for the unbinned C_kk
bool IPCMB::is_kk_bandpower() const
{
  return this->is_kk_bandpower_;
}

// Store a new cache key in cmb.random; the tables keyed on it refill.
void IPCMB::update_cache(const uint64_t random)
{
  this->params_->random = random;
  return;
}

// ---------------------------------------------------------------------------
// Set the beam FWHM of the kappa map, in rad (cmb.fwhm).
//
// Validation: finite and >= 0, else critical() + exit(1). A zero width
// is valid: B_l = 1 at every multipole (no smoothing).
// ---------------------------------------------------------------------------
void IPCMB::set_wxk_beam_size(const double fwhm)
{
  if (!(fwhm >= 0.0) || !std::isfinite(fwhm)) {
    critical(incompatible_input, "IPCMB::set_wxk_beam_size", "beam size");
    exit(1);
  }
  this->params_->fwhm = fwhm;
  this->is_wxk_fwhm_set_ = true;
  return;
}

// ---------------------------------------------------------------------------
// Set the multipole range [lmin, lmax] of the w_xk sums (cmb.lk_wxk);
// beam_cmb is 0 outside it.
//
// Validation: 0 <= lmin <= lmax, else critical() + exit(1). lmin = 0 is
// valid because the beam and the pixel window both cover the monopole.
// ---------------------------------------------------------------------------
void IPCMB::set_wxk_lminmax(
    const int lmin, // first multipole in the selected range
    const int lmax  // last CMB cross multipole (inclusive)
  )
{
  if (lmin < 0 || lmax < lmin) {
    critical(incompatible_input, "IPCMB::set_wxk_lminmax", "multipole range");
    exit(1);
  }
  this->params_->lk_wxk[RANGE_MIN] = lmin;
  this->params_->lk_wxk[RANGE_MAX] = lmax;
  this->is_wxk_lminmax_set_ = true;
  return;
}

// Store the Hartlap factor of the kkkk covariance block. A factor that is
// not finite and > 0 aborts (init_cmb_auto_bandpower checks it too).
void IPCMB::set_alpha_Hartlap_cov_kkkk(const double alpha)
{
  if (!(alpha > 0.0) || !std::isfinite(alpha)) {
    critical(incompatible_input, "IPCMB::set_alpha_Hartlap_cov_kkkk",
        "Hartlap factor");
    exit(1);
  }
  this->params_->alpha_Hartlap_cov_kkkk = alpha;
  this->is_alpha_Hartlap_cov_kkkk_set_ = true;
  return;
}

// ---------------------------------------------------------------------------
// Band weight of band ci at multipole lmin + cj. critical() + exit(1)
// when no matrix is loaded or when (ci, cj) is outside
// [0, nbp_kk) x [0, lmax - lmin + 1).
// ---------------------------------------------------------------------------
double IPCMB::get_kk_binning_matrix(
    const int ci, // bandpower row index
    const int cj  // multipole column index
  ) const
{
  static constexpr std::string_view fn = "IPCMB::get_kk_binning_matrix"sv;
  if (!this->is_kk_binning_matrix_set_) [[unlikely]] {
    spdlog::critical(
        IPCMB::missing_initialization, fn, "is_kk_binning_matrix_set_");
    exit(1);
  }
  const int nbp  = this->get_nbins_kk_bandpower();
  const int lmax = this->get_lmax_kk_bandpower();
  const int lmin = this->get_lmin_kk_bandpower();
  const int ncl  = lmax - lmin + 1;
  if (ci >= nbp || ci < 0) [[unlikely]] {
    spdlog::critical(IPCMB::errornv, fn, ci, 0, nbp);
    exit(1);
  }
  if (cj >= ncl || cj < 0) [[unlikely]] {
    spdlog::critical(IPCMB::errornv, fn, cj, 0, ncl);
    exit(1);
  }
  return this->params_->binning_matrix_kk[ci][cj];
}

// Theory offset of band ci. critical() + exit(1) when no offsets are
// loaded or when ci is outside [0, nbp_kk).
double IPCMB::get_kk_theory_offset(const int ci) const
{
  static constexpr std::string_view fn = "IPCMB::get_kk_theory_offset"sv;
  if (!this->is_kk_offset_set_) [[unlikely]] {
    spdlog::critical(IPCMB::missing_initialization, fn, "is_kk_offset_set_");
    exit(1);
  }
  const int nbp = this->get_nbins_kk_bandpower();
  if (ci >= nbp || ci < 0) [[unlikely]] {
    spdlog::critical(IPCMB::errornv, fn, ci, 0, nbp);
    exit(1);
  }
  return this->params_->theory_offset_kk[ci];
}

// The Hartlap factor; critical() + exit(1) when not set (no bands loaded).
double IPCMB::get_alpha_Hartlap_cov_kkkk() const
{
  static constexpr std::string_view fn = "IPCMB::get_alpha_Hartlap_cov_kkkk"sv;
  if (!this->is_alpha_Hartlap_cov_kkkk_set_) [[unlikely]] {
    spdlog::critical(
        IPCMB::missing_initialization , fn,"is_alpha_Hartlap_cov_kkkk_set_");
    exit(1);
  }
  return this->params_->alpha_Hartlap_cov_kkkk;
}

// Plain reads of cmb.nbp_kk and cmb.lbp_kk (0 when no bands are loaded).
int IPCMB::get_nbins_kk_bandpower() const
{
  return this->params_->nbp_kk;
}

int IPCMB::get_lmin_kk_bandpower() const
{
  return this->params_->lbp_kk[RANGE_MIN];
}

int IPCMB::get_lmax_kk_bandpower() const
{
  return this->params_->lbp_kk[RANGE_MAX];
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// FREE FUNCTIONS: CMB settings, data-vector blocks, reset, accuracy, probes
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Configure the w_xk real-space cross correlation with CMB lensing through
// the IPCMB singleton (a front end to the C global struct cmb).
//
// Writes cmb.fwhm (input beam fwhm in arcmin, stored in rad),
// cmb.lk_wxk[RANGE_MIN] and cmb.lk_wxk[RANGE_MAX], and the tabulated
// HealPix window (cmb.healpixwin = the second column of
// healpixwin_filename; the column rule is in
// IPCMB::set_wxk_healpix_window below).
//
// Validation, each failure critical() + exit(1):
// - the window file (checks in IPCMB::set_wxk_healpix_window)
// - the window has a row for every multipole up to and including lmax
// - fwhm finite and >= 0; 0 is valid (no smoothing)
// - 0 <= lmin <= lmax; lmin = 0 is valid (the beam and the window cover
//   the monopole)
//
// The window is read first, so an exception from the read (read_table
// throws on an unparsable first row) leaves the beam and range unchanged.
//
// Cache invalidation:
// bumps cmb.random so tables keyed on it rebuild.
//
// Parameters:
//   lmin                - lowest multipole of the w_xk sum
//                         (cmb.lk_wxk[RANGE_MIN])
//   lmax                - highest multipole of the w_xk sum
//                         (cmb.lk_wxk[RANGE_MAX])
//   fwhm                - CMB beam fwhm (arcmin; stored in rad)
//   healpixwin_filename - table whose second column (0-based column 1)
//                         is the HealPix window; the first column
//                         (normally ell) is ignored
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void init_cmb_cross_correlation (
    const int lmin,                 // first multipole in the selected range
    const int lmax,                 // last multipole in the selected range
    const double fwhm,              // CMB beam full width at half maximum [arcmin]
    std::string healpixwin_filename // HealPix window table path
  )
{
  static constexpr std::string_view fname = "init_cmb_cross_correlation"sv;
  debug("{}: {}", fname, errbegins);
  IPCMB& cmb_iface = IPCMB::get_instance();
  // fwhm = beam size in arcmin - cmb.fwhm = beam size in rad
  // Read the only file first, before changing the beam or its range.
  cmb_iface.set_wxk_healpix_window(healpixwin_filename);
  cmb_iface.set_wxk_beam_size(fwhm*ARCMIN_TO_RAD);
  cmb_iface.set_wxk_lminmax(lmin, lmax);
  if (cmb.healpixwin_ncls <= lmax) [[unlikely]] {
    critical("{}: the pixel window has {} rows (l = 0, 1, ...) and must "
             "reach lmax = {}", fname, cmb.healpixwin_ncls, lmax);
    exit(1);
  }
  cmb_iface.update_cache(RandomNumber::get_instance().get());
  debug("{}: {}", fname, errends);
  return;
}

// ---------------------------------------------------------------------------
// Configure the CMB lensing auto-spectrum (kk) bandpower compression
// through the IPCMB singleton.
//
// Writes cmb.nbp_kk and cmb.lbp_kk[RANGE_MIN, RANGE_MAX], the nbins x
// (lmax - lmin + 1) binning matrix, the per-band theory offsets (zeros
// when theory_offset is an empty string) and the Hartlap alpha that
// IP::set_inv_cov applies to the kkkk covariance block.
//
// The Hartlap alpha debiases an inverse covariance estimated from a
// finite set of simulated realizations: the unbiased estimate is
// alpha * (sample cov)^-1 with
//
//   alpha = (N_sim - N_data - 2) / (N_sim - 1) < 1
//
// (Hartlap et al. 2007). The caller computes alpha; IP::set_inv_cov
// applies it by dividing the kkkk covariance block by alpha before the
// joint inversion, which scales that block of the inverse by exactly
// alpha when kk has no cross-covariance with the other probes.
//
// Failure handling:
// - alpha must be finite and > 0, else critical() + exit(1)
// - an exception during the load (read_table throws on an unparsable
//   first row) invalidates the kk bands alone
//   (IPCMB::invalidate_kk_bandpower) and is rethrown; the w_xk cross
//   settings stay. A later valid load restores the requested bands.
//
// Cache invalidation:
// bumps cmb.random so tables keyed on it rebuild.
//
// Parameters:
//   nbins          - number of kk band powers (> 0)
//   lmin           - lowest multipole entering the bands (> 0)
//   lmax           - highest multipole entering the bands (>= lmin)
//   binning_matrix - file with the nbins x (lmax - lmin + 1) matrix
//   theory_offset  - file with per-band offsets ("" = zeros)
//   alpha          - Hartlap alpha for the kkkk covariance block
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void init_cmb_auto_bandpower (
    const int nbins,            // number of CMB lensing bandpowers
    const int lmin,             // first multipole in the selected range
    const int lmax,             // last multipole in the selected range
    std::string binning_matrix, // bandpower binning-matrix path
    std::string theory_offset,  // per-band theory-offset path; empty means zero
    const double alpha          // Hartlap inverse-covariance correction factor
  )
{
  static constexpr std::string_view fname = "init_cmb_auto_bandpower"sv;
  debug("{}: Begins", fname);
  IPCMB& cmb_iface = IPCMB::get_instance();
  if (!(alpha > 0.) || !std::isfinite(alpha)) {
    critical(incompatible_input, fname, "Hartlap factor");
    exit(1);
  }
  // A file error must not leave a previous matrix in use with the
  // new multipole range, even when the number of bands is unchanged.
  try {
    cmb_iface.set_kk_binning_bandpower(nbins, lmin, lmax);
    cmb_iface.set_kk_binning_mat(binning_matrix);
    cmb_iface.set_kk_theory_offset(theory_offset);
    cmb_iface.set_alpha_Hartlap_cov_kkkk(alpha);
    cmb_iface.update_cache(RandomNumber::get_instance().get());
  }
  catch (...) {
    // any exception: drop the kk bands, then rethrow the same exception
    cmb_iface.invalidate_kk_bandpower();
    throw;
  }
  debug("{}: Ends", fname);
  return;
}

// ---------------------------------------------------------------------------
// Append the three CMB blocks to a data-vector layout, in the measured
// order gk, ks, kk. Each block is enabled by its cmb.probe flag; a
// disabled block keeps its length.
// Layout rules and stages: DataVectorLayout in generic_interface.hpp.
//
// Block sizes, with bins = Ntable.Ntheta (real space) or like.Ncl
// (Fourier space):
//   gk - bins x clustering_nbin (one spectrum per lens bin)
//   ks - bins x shear_nbin (one spectrum per source bin)
//   kk - nbp_kk when the band powers are loaded, else like.Ncl
//
// kk details:
// - The auto-spectrum uses the measured band powers when supplied; the
//   Hartlap factor is the covariance divisor of the kk block alone.
// - After a failed band load, kk has zero rows and is disabled.
// - Unbinned kk reads C_kk at the like.ell bin centers, so the layout
//   sets uses_band_centers (IP then also checks the multipole bins).
// ---------------------------------------------------------------------------
void append_cmb_blocks(
    DataVectorLayout& layout, // probe blocks and offsets in the data vector
    Space space               // Fourier or real-space layout selection
  )
{
  const int64_t bins = Space::real == space ? Ntable.Ntheta : like.Ncl;
  const auto& bands = IPCMB::get_instance();
  if (cmb.probe[CMB_PROBE_GK] && 0 == redshift.clustering_nbin) {
    critical(missing_initialization, "append_cmb_blocks",
             "redshift.clustering_nbin");
    exit(1);
  }
  layout.append("gk", bins*redshift.clustering_nbin, cmb.probe[CMB_PROBE_GK]);
  layout.append("ks", bins*redshift.shear_nbin, cmb.probe[CMB_PROBE_KS]);
  if (bands.kk_bandpower_failed()) {
    layout.append("kk", 0, false);
    return;
  }
  const bool binned = bands.is_kk_bandpower();
  if (!binned && cmb.probe[CMB_PROBE_KK]) {
    layout.uses_band_centers = true;
  }
  const int64_t kk_size =
      binned ? bands.get_nbins_kk_bandpower() : like.Ncl;
  const double kk_divisor =
      binned ? bands.get_alpha_Hartlap_cov_kkkk() : 1.0;
  std::vector<int> no_forced_zeros;
  // std::move: the by-value parameter of append takes over the vector
  // without a copy; no_forced_zeros is left empty and is not read again.
  layout.append("kk", kk_size, cmb.probe[CMB_PROBE_KK],
                std::move(no_forced_zeros), kk_divisor);
}

// ---------------------------------------------------------------------------
// Fill the enabled CMB blocks of a theory data vector. Only unmasked
// entries are written; masked entries keep their value.
// Layout rules and stages: DataVectorLayout in generic_interface.hpp.
//
// - gk, ks: w_gk_tomo / w_ks_tomo (Limber) at entry offset + Ntheta*nz
//   + i, for lens or source bin nz and angular bin i. Only these two
//   need angular bins: Space::real and Ntable.Ntheta > 0, else
//   critical() + exit(1).
//
// - kk, unbinned: C_kk at like.ell[i], from the direct quadrature
//   C_kk_limber_nointerp for l <= Ntable.LMIN_tab and from the table
//   C_kk_limber above it.
// - kk, band powers: for every band, the sum over l = lmin..lmax of
//   C_kk(l) times the band weight, in increasing l, minus the band's
//   theory offset. The function zeroes each unmasked kk entry before
//   accumulating its band sum into dv.
// - kk after a failed band load: critical() + exit(1) (reload first).
// ---------------------------------------------------------------------------
void fill_cmb_blocks(
    vector& dv,                     // full theory data vector, written in place
    const DataVectorLayout& layout, // probe blocks and offsets in the data vector
    Space space                     // Fourier or real-space layout selection
  )
{
  // Validation: gk and ks are angular correlations, so they need real
  // space and angular bins.
  const IP& survey = IP::get_instance();
  const auto& gk = layout.block("gk");
  const auto& ks = layout.block("ks");
  const auto& kk = layout.block("kk");
  if ((gk.enabled || ks.enabled) && space != Space::real) {
    critical("CMB cross-correlations require angular bins");
    exit(1);
  }
  if ((gk.enabled || ks.enabled) && Ntable.Ntheta <= 0) {
    critical("CMB cross-correlations require angular bins");
    exit(1);
  }

  if ((gk.enabled || ks.enabled) && cmb.lk_wxk[RANGE_MAX] <= 0) {
    critical("Call init_cmb_cross_correlation before predicting gk or ks");
    exit(1);
  }

  // gk and ks: one Limber w_xk call per retained row, for lens bin nz
  // (gk) or source bin nz (ks) at angular bin i.
  if (gk.enabled) {
    for (int nz=0; nz<redshift.clustering_nbin; nz++) {
      for (int i=0; i<Ntable.Ntheta; i++) {
        const int index = gk.offset + Ntable.Ntheta*nz + i;
        if (survey.get_mask(index)) {
          dv(index) = w_gk_tomo(i, nz, 1);
        }
      }
    }
  }

  if (ks.enabled) {
    for (int nz=0; nz<redshift.shear_nbin; nz++) {
      for (int i=0; i<Ntable.Ntheta; i++) {
        const int index = ks.offset + Ntable.Ntheta*nz + i;
        if (survey.get_mask(index)) {
          dv(index) = w_ks_tomo(i, nz, 1);
        }
      }
    }
  }

  // kk: after a failed band load, reload the bands before predicting kk.
  if (!kk.enabled) {
    return;
  }
  IPCMB& bands = IPCMB::get_instance();
  if (bands.kk_bandpower_failed()) {
    critical("Reload the failed CMB band powers before predicting kk");
    exit(1);
  }

  // Unbinned kk: C_kk at the band centers like.ell, from the direct
  // quadrature up to Ntable.LMIN_tab and from the table above it.
  if (!bands.is_kk_bandpower()) {
    for (int i=0; i<like.Ncl; i++) {
      const int index = kk.offset + i;
      if (survey.get_mask(index)) {
        const double ell = like.ell[i];
        dv(index) = (ell <= Ntable.LMIN_tab) ?
          C_kk_limber_nointerp(ell, 0) : C_kk_limber(ell);
      }
    }
    return;
  }

  // Sum in increasing multipole order before subtracting the offset.
  // Every unmasked entry starts from 0, because the band sum below
  // accumulates into it.
  const int low = bands.get_lmin_kk_bandpower();
  const int high = bands.get_lmax_kk_bandpower();
  for (int j=0; j<kk.size; j++) {
    const int index = kk.offset + j;
    if (survey.get_mask(index)) {
      dv(index) = 0.0;
    }
  }
  // l runs from low to high inclusive; the break at high, not a loop
  // condition, keeps ell++ from overflowing when high = INT_MAX.
  for (int ell=low; ; ell++) {
    const double power = (ell <= Ntable.LMIN_tab) ?
      C_kk_limber_nointerp(ell, 0) : C_kk_limber(ell);
    for (int j=0; j<kk.size; j++) {
      const int index = kk.offset + j;
      if (survey.get_mask(index)) {
        dv(index) += power*bands.get_kk_binning_matrix(j, ell-low);
      }
    }
    if (ell == high) {
      break;
    }
  }
  for (int j=0; j<kk.size; j++) {
    const int index = kk.offset + j;
    if (survey.get_mask(index)) {
      dv(index) -= bands.get_kk_theory_offset(j);
    }
  }
}

// ---------------------------------------------------------------------------
// Apply the fast nuisance terms to the CMB blocks of a full-length theory
// vector (also one supplied by an emulator). Layout rules and stages:
// DataVectorLayout in generic_interface.hpp.
//
// - every masked entry of an enabled block is set to 0
// - ks entry i is multiplied by (1 + m) of its source bin i/stride, one
//   factor only, because the CMB lensing leg has no shear calibration;
//   stride is the number of entries per source bin: Ntable.Ntheta in
//   real space, like.Ncl in Fourier space
// - gk and kk have no calibration term
//
// An enabled ks block requires stride > 0, 0 < shear_nbin <=
// MAX_SIZE_ARRAYS and exactly stride x shear_nbin entries, else
// critical() + exit(1).
// ---------------------------------------------------------------------------
void calibrate_cmb_blocks(
    vector& dv,                    // full theory data vector, written in place
    const DataVectorLayout& layout // probe blocks and offsets in the data vector
  )
{
  // Validation: the source bin of ks entry i is i/stride, so the block
  // must hold stride entries for each of the shear_nbin source bins.
  const IP& survey = IP::get_instance();
  const auto& ks = layout.block("ks");
  const int stride = layout.space == Space::real ? Ntable.Ntheta : like.Ncl;
  if (ks.enabled && (stride <= 0 || redshift.shear_nbin <= 0 ||
      redshift.shear_nbin > MAX_SIZE_ARRAYS ||
      static_cast<int64_t>(ks.size) !=
        static_cast<int64_t>(stride) * redshift.shear_nbin)) {
    critical("CMB shear calibration requires a valid source-bin layout");
    exit(1);
  }

  // Masked rows of every enabled block become 0; the retained ks rows
  // take the one (1 + m) factor of their source bin.
  for (const auto& name : {"gk", "ks", "kk"}) {
    const auto& block = layout.block(name);
    if (!block.enabled) {
      continue;
    }
    for (int i=0; i<block.size; i++) {
      const int index = block.offset + i;
      if (!survey.get_mask(index)) {
        dv(index) = 0.;
      }
      else if (block.name == "ks") {
        dv(index) *= 1.0 + nuisance.shear_calibration_m[i/stride];
      }
    }
  }
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// Class IPCMB MEMBER FUNCTIONS: file readers and the kk band declaration
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Load the HealPix window applied to the w_xk real-space cross
// correlation: cmb.healpixwin[l] = the file's second column (Armadillo
// column index 1), cmb.healpixwin_ncls = row count. Sets
// is_wxk_healpix_window_set_.
//
// Column rule: the file needs at least two columns. Row l of the second
// column is the window at multipole l; the first column (normally the
// multipole itself) is never read. A file written in (window, ell)
// order passes every check here and loads the ell column as the window,
// so keep the window in the second column.
//
// Validation: at least 2 columns, between 1 and INT_MAX rows and a
// finite second column, else critical() + exit(1). A new window
// replaces the old one.
//
// Parameters:
//   healpixwin_filename - table whose second column is the window
//                         (row = l); the first column is ignored
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void IPCMB::set_wxk_healpix_window(std::string healpixwin_filename) {
  static constexpr std::string_view fname = "IPCMB::set_wxk_healpix_window"sv;
  debug("{}: {}", fname, errbegins);
  matrix table = read_table(healpixwin_filename);
  bool valid = table.n_cols >= 2 && 0 != table.n_rows &&
               table.n_rows <= INT_MAX;
  if (valid) {
    const bool col_finite = table.col(1).is_finite();
    valid = col_finite;
  }
  if (!valid) {
    critical(incompatible_input, fname, "Healpix window");
    exit(1);
  }
  this->params_->healpixwin_ncls = static_cast<int>(table.n_rows);
  if (NULL != this->params_->healpixwin) {
    free(this->params_->healpixwin);
  }
  this->params_->healpixwin =
    (double*) malloc1d(this->params_->healpixwin_ncls);
  for (int i=0; i<this->params_->healpixwin_ncls; i++) {
    this->params_->healpixwin[i] = static_cast<double>(table(i,1));
  }
  this->is_wxk_healpix_window_set_ = true;
  debug("{}: {}", fname, errends);
}

// ---------------------------------------------------------------------------
// Load the kk bandpower binning matrix, nbins x (lmax - lmin + 1), into
// cmb.binning_matrix_kk. Requires set_kk_binning_bandpower first (sizes
// and the bandpower flag), else critical() + exit(1). Sets
// is_kk_binning_matrix_set_.
//
// Column j weights multipole lmin + j. Extra columns can indicate that
// the input starts at a different multipole, shifting every band.
//
// Parameters:
//   binned_matrix_filename - file with the nbins x (lmax - lmin + 1) matrix
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void IPCMB::set_kk_binning_mat(std::string binned_matrix_filename)
{
  static constexpr std::string_view fname = "IPCMB::set_kk_binning_mat"sv;
  debug("{}: {}", fname, errbegins);
  if(!this->is_kk_bandpower_) [[unlikely]] {
    critical(incompatible_input, fname, "is_kk_bandpower");
    exit(1);
  }
  matrix table = read_table(binned_matrix_filename);

  const int nbp  = this->get_nbins_kk_bandpower();
  const int lmax = this->get_lmax_kk_bandpower();
  const int lmin = this->get_lmin_kk_bandpower();
  const int ncl  = lmax - lmin + 1;

  if (table.n_rows != static_cast<arma::uword>(nbp) ||
      table.n_cols != static_cast<arma::uword>(ncl) || !table.is_finite()) {
    critical("{}: bandpower binning matrix {} has {} x {} entries, but "
             "{} bands and L = {} to {} need {} x {} finite ones", fname,
             binned_matrix_filename, table.n_rows, table.n_cols, nbp,
             lmin, lmax, nbp, ncl);
    exit(1);
  }
  if (NULL != this->params_->binning_matrix_kk) {
    free(this->params_->binning_matrix_kk);
  }
  this->params_->binning_matrix_kk = (double**) malloc2d(nbp, ncl);

  #pragma omp parallel for schedule(static)
  for (int i=0; i<nbp; i++) {
    for (int j=0; j<ncl; j++) {
      this->params_->binning_matrix_kk[i][j] = table(i,j);
    }
  }
  debug("{}: kk binning matrix has {} x {} elements", fname, nbp, ncl);
  debug("{}: {}", fname, errends);
  this->is_kk_binning_matrix_set_ = true;
}

// ---------------------------------------------------------------------------
// Load the per-band kk theory offsets (column 0 of the file), or zeros
// when the filename is empty. Requires set_kk_binning_bandpower first,
// else critical() + exit(1). Sets is_kk_offset_set_.
//
// Validation: at least nbins rows and a finite column 0, else critical()
// + exit(1), before the stored offsets change.
//
// Parameters:
//   theory_offset_filename - column-0 offsets file; "" installs zeros
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void IPCMB::set_kk_theory_offset(std::string theory_offset_filename)
{
  static constexpr std::string_view fname = "IPCMB::set_kk_theory_offset"sv;
  debug("{}: {}", fname, errbegins);
  if(!this->is_kk_bandpower_) [[unlikely]] {
    critical(incompatible_input, fname, "is_kk_bandpower");
    exit(1);
  }
  const int nbp = this->get_nbins_kk_bandpower();
  // Read and check the file before the stored offsets are released: a
  // failed read aborts with the previous offsets unchanged.
  matrix table;
  if (!theory_offset_filename.empty()) {
    table = read_table(theory_offset_filename);
    bool valid = table.n_cols >= 1 &&
                 table.n_rows >= static_cast<arma::uword>(nbp);
    if (valid) {
      const bool col_finite = table.col(0).is_finite();
      valid = col_finite;
    }
    if (!valid) {
      critical(incompatible_input, fname, "bandpower offsets");
      exit(1);
    }
  }
  if (NULL != this->params_->theory_offset_kk) {
    free(this->params_->theory_offset_kk);
  }
  this->params_->theory_offset_kk = (double*) malloc1d(nbp);
  if (!theory_offset_filename.empty()) {
    for (int i=0; i<nbp; i++) {
      this->params_->theory_offset_kk[i] = static_cast<double>(table(i,0));
    }
  }
  else {
    for (int i=0; i<nbp; i++) {
      this->params_->theory_offset_kk[i] = 0.0;
    }
  }
  debug("{}: CMB theory offset has {} elements", fname, nbp);
  debug("{}: {}", fname, errends);
  this->is_kk_offset_set_ = true;
}

// ---------------------------------------------------------------------------
// Declare the kk bandpower compression: cmb.nbp_kk bands over multipoles
// [lmin, lmax], and raise the is_kk_bandpower_ flag that gates the other
// kk setters and the Hartlap scaling in IP::set_inv_cov. It also clears
// kk_bandpower_failed_, so a valid reload restores kk, and drops the
// binning matrix, the theory offsets and the Hartlap factor of any
// earlier declaration: each must be set again for the new bands.
//
// Validation: nb > 0, lmin > 0 and lmax >= lmin, else critical() + exit(1).
//
// Parameters:
//   nb   - number of kk band powers (cmb.nbp_kk)
//   lmin - lowest multipole entering the bands (cmb.lbp_kk[RANGE_MIN])
//   lmax - highest multipole entering the bands (cmb.lbp_kk[RANGE_MAX])
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void IPCMB::set_kk_binning_bandpower (
    const int nb,   // number of bands
    const int lmin, // first multipole
    const int lmax  // last multipole, inclusive
  )
{
  static constexpr std::string_view fname = "IPCMB::set_kk_binning_bandpower"sv;
  debug("{}: {}", fname, errbegins);

  // Validation, before any state changes.
  if (!(nb > 0)) [[unlikely]] {
    critical(errorns2_cmb, fname, "nbins", nb);
    exit(1);
  }
  if (!(lmin > 0)) [[unlikely]] {
    critical(errorns2_cmb, fname, "lmin", lmin);
    exit(1);
  }
  if (lmax < lmin) [[unlikely]] {
    critical(errorns2_cmb, fname, "lmax", lmax);
    exit(1);
  }

  // Store the declaration and raise the band flag; a valid declaration
  // also clears the failed-load flag and releases the matrix and the
  // offsets of the previous bands (their sizes follow nb and the range).
  debug("{}: {} = {} selected.", fname, "nbins", nb);
  debug("{}: {} = {} selected.", fname, "lmin", lmin);
  debug("{}: {} = {} selected.", fname, "lmax", lmax);
  this->kk_bandpower_failed_ = false;
  this->is_kk_binning_matrix_set_ = false;
  this->is_kk_offset_set_ = false;
  this->is_alpha_Hartlap_cov_kkkk_set_ = false;
  if (NULL != this->params_->binning_matrix_kk) {
    free(this->params_->binning_matrix_kk);
    this->params_->binning_matrix_kk = NULL;
  }
  if (NULL != this->params_->theory_offset_kk) {
    free(this->params_->theory_offset_kk);
    this->params_->theory_offset_kk = NULL;
  }
  this->is_kk_bandpower_ = true;
  this->params_->nbp_kk  = nb;
  this->params_->lbp_kk[RANGE_MIN] = lmin;
  this->params_->lbp_kk[RANGE_MAX] = lmax;
  debug("{}: {}", fname, errends);
}

// ---------------------------------------------------------------------------
// Return every CMB setting to its default: reset_cmb_struct (the C
// defaults; frees the window and band arrays), IPCMB::reset (the set and
// failed-load flags), and new Ntable.random and cmb.random keys so the
// tables keyed on either rebuild. The initial_setup binding of a CMB
// project calls it after the optical initial_setup.
// ---------------------------------------------------------------------------
void reset_cmb()
{
  reset_cmb_struct();
  IPCMB::get_instance().reset();
  Ntable.random = RandomNumber::get_instance().get();
  cmb.random = RandomNumber::get_instance().get();
}

// ---------------------------------------------------------------------------
// Set the node-count factors of the gk, ks and kk Limber quadratures
// (cmb.integration_accuracy_*). Each multiplies the base Gauss-Legendre
// order of the Ntable.high_def_integration ladder.
//
// Validation: every factor finite and > 0, else critical() + exit(1);
// all three are checked before any is stored.
//
// Cache invalidation:
// none here, although the quadrature rules are keyed on Ntable.random.
// The callers draw the new key: the project's init_accuracy_boost
// binding after the last grid update, or init_accuracy_boost_cmb
// below.
//
// Parameters:
//   integration_accuracy_gk - factor of the gk rule (default 1)
//   integration_accuracy_ks - factor of the ks rule (default 1)
//   integration_accuracy_kk - factor of the kk rule (default 1)
// ---------------------------------------------------------------------------
void apply_cmb_accuracy_boost(
    double integration_accuracy_gk, // galaxy-CMB lensing quadrature factor
    double integration_accuracy_ks, // CMB lensing-shear quadrature factor
    double integration_accuracy_kk  // CMB lensing auto quadrature factor
  )
{
  static constexpr std::string_view fname = "init_accuracy_boost_cmb"sv;
  const std::pair<std::string_view, double> factors[] = {
    {"integration_accuracy_gk"sv, integration_accuracy_gk},
    {"integration_accuracy_ks"sv, integration_accuracy_ks},
    {"integration_accuracy_kk"sv, integration_accuracy_kk},
  };
  // Structured binding: name and factor are .first and .second of each
  // pair, bound by const reference (no copy).
  for (const auto& [name, factor] : factors) {
    if (!std::isfinite(factor) || factor <= 0.0) {
      spdlog::critical("{}: {} = {} must be finite and positive",
                       fname, name, factor);
      exit(1);
    }
  }
  cmb.integration_accuracy_gk = integration_accuracy_gk;
  cmb.integration_accuracy_ks = integration_accuracy_ks;
  cmb.integration_accuracy_kk = integration_accuracy_kk;
}

// ---------------------------------------------------------------------------
// The standalone form of apply_cmb_accuracy_boost: store the three
// factors, then draw new Ntable.random and cmb.random keys so the
// quadrature rules and the tables keyed on cmb.random rebuild.
// Parameters as in apply_cmb_accuracy_boost.
// ---------------------------------------------------------------------------
void init_accuracy_boost_cmb(
    double integration_accuracy_gk, // galaxy-CMB lensing quadrature factor
    double integration_accuracy_ks, // CMB lensing-shear quadrature factor
    double integration_accuracy_kk  // CMB lensing auto quadrature factor
  )
{
  apply_cmb_accuracy_boost(
      integration_accuracy_gk, integration_accuracy_ks,
      integration_accuracy_kk);
  Ntable.random = RandomNumber::get_instance().get();
  cmb.random = RandomNumber::get_instance().get();
}

// ---------------------------------------------------------------------------
// Select the probes by name (case-insensitive; leading and trailing
// spaces and tabs are ignored). A CMB name sets the optical flags
// like.probe[ss, gs, gg] and the CMB flags cmb.probe[gk, ks, kk]
// together, from the table below.
//
// The table, not the name, defines the selection: for example
// 3x2pt_ss_sk_sk selects ss, ks and kk. Any other name goes to the
// optical init_probes (generic_interface.cpp) and turns every CMB probe
// off.
//
// Parameters:
//   possible_probes - probe-combination name
// ---------------------------------------------------------------------------
void init_probes_cmb(std::string possible_probes)
{
  boost::trim_if(possible_probes, boost::is_any_of("\t "));
  const std::string key = boost::algorithm::to_lower_copy(possible_probes);
  // The columns follow the measured vector order, ss gs gg gk ks kk.
  static const std::unordered_map<std::string, std::array<int,6>> probes = {
    {"5x2pt",          {1,1,1,1,1,0}},
    {"6x2pt",          {1,1,1,1,1,1}},
    {"3x2pt_ks_gk_kk", {0,0,0,1,1,1}},
    {"3x2pt_ss_sk_sk", {1,0,0,0,1,1}},
    {"2x2pt_ss_sk",    {1,0,0,0,1,0}},
    {"2x2pt_ss_gk",    {1,0,0,1,0,0}},
    {"2x2pt_ss_kk",    {1,0,0,0,0,1}},
  };
  // find returns end() when the key is absent; otherwise second holds
  // the six probe flags unpacked by the structured binding below.
  const auto selected = probes.find(key);
  if (probes.end() == selected) {
    // An optical selection also clears any previous CMB selection.
    init_probes(possible_probes);
    cmb.probe[CMB_PROBE_GK] = 0;
    cmb.probe[CMB_PROBE_KS] = 0;
    cmb.probe[CMB_PROBE_KK] = 0;
    return;
  }
  const auto& [ss, gs, gg, gk, ks, kk] = selected->second;
  like.probe[0] = ss;
  like.probe[1] = gs;
  like.probe[2] = gg;
  cmb.probe[CMB_PROBE_GK] = gk;
  cmb.probe[CMB_PROBE_KS] = ks;
  cmb.probe[CMB_PROBE_KK] = kk;
}
} // namespace cosmolike_interface
