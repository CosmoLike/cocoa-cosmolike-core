#pragma once

#include <span>
#include <pybind11/numpy.h>

// ---------------------------------------------------------------------------
// generic_interface: the optical (3x2pt) layer of the C++ interface
// ---------------------------------------------------------------------------
// Each project's interface.cpp includes this header, composes the steps
// below in short lambdas and binds them to Python with pybind11.
//
// Declared here, defined in generic_interface.cpp:
//   - CosmologyArray and cosmology_column, the NumPy input of the
//     cosmology setters;
//   - initial_setup, global accuracy validation, the binning, probe and
//     survey setters, and the shear-calibration setter;
//   - DataVectorLayout (the block layout of a data vector) and IP (the
//     loaded measurement: mask, data, inverse covariance, chi2);
//   - PointMass and the 3x2pt block steps (append, fill, calibrate);
//   - compute_baryon_pcas, the baryon principal components.
//
// basics_interface.hpp, included first, supplies the error formats,
// RandomNumber (the cache keys), read_table and the single-thread BLAS
// guards.
//
// Nine physics interfaces, included at the end of this file, hold the
// setters of the C module of the same name: cosmo3D_interface.hpp,
// cosmo2D_interface.hpp, pt_cfastpt_interface.hpp, bias_interface.hpp,
// IA_interface.hpp, baryons_interface.hpp,
// redshift_spline_interface.hpp (also the photo-z nuisance setters),
// nonlimber/cosmo2D_nonlimber_interface.hpp and
// halo_model/halo_interface.hpp.
//
// The CMB and cluster interfaces (cmb_data_vector/generic_interface_cmb.hpp,
// cluster_data_vector/generic_interface_cluster.hpp) append their blocks
// to the same DataVectorLayout.
// ---------------------------------------------------------------------------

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
#include <string_view>
#include <optional>
#include <tuple>
#include <utility>

// SPDLOG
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
#include "cosmolike/nonlimber/cosmo2D_nonlimber_fkem.h"
#include "cosmolike/nonlimber/cosmo2D_nonlimber_svd.h"
#include "cosmolike/nonlimber/cosmo2D_nonlimber.h"
#include "cosmolike/cosmo3D.h"
#include "cosmolike/IA.h"
#include "cosmolike/halo_model/halo.h"
#include "cosmolike/radial_weights.h"
#include "cosmolike/pt_cfastpt.h"
#include "cosmolike/redshift_spline.h"
#include "cosmolike/structs.h"

// Python Binding
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>
#include <pybind11/pytypes.h>

namespace cosmolike_interface
{
// Who owns which data:
//   - CosmologyArray: pybind11 converts a list, a strided array or
//     another dtype once into a new C-contiguous float64 array
//     (c_style | forcecast). An ordinary contiguous float64 array stays
//     in NumPy, uncopied;
//   - the std::span of cosmology_column borrows that memory only until
//     the Python call returns;
//   - the persistent C arrays (the cosmology tables of cosmo3D.c) and
//     the saved point masses (PointMass) own copies of what they keep.
using CosmologyArray = pybind11::array_t<
    double, pybind11::array::c_style | pybind11::array::forcecast>;

// a view of a one-dimensional, double-aligned array for one call; any
// other array throws pybind11::value_error (a Python ValueError)
std::span<const double> cosmology_column(
    const CosmologyArray& array, // NumPy cosmology input
    const char* name             // column name for validation errors
  );

// ---------------------------------------------------------------------------
// Struct DataVectorBlock and Class DataVectorLayout
// ---------------------------------------------------------------------------
// What a layout is. A DataVectorLayout is the table of contents of one
// survey's data vector: a flat map from each probe to its rows. The mask,
// data and covariance files hold the probes one after the other in one
// array of Ndata rows. The layouts of the projects:
//
//   3x2pt:            [ ss | gs | gg ]
//   3x2pt x CMB:      [ ss | gs | gg | gk | ks | kk ]
//   3x2pt + clusters: [ ss | gs | gg | cg | N | cc | cs ]
//   gg cross pairs:   [ ss | gs | gg | gg_cross ]      (Fourier space)
//
// Each DataVectorBlock records one slice [offset, offset + size) of that
// array. The blocks are contiguous: each offset is the sum of the sizes
// of the blocks before it.
//
// Why the class exists. Every step that touches rows finds them through
// one layout: IP::set_mask and IP::set_inv_cov (offsets, flags, forced
// zeros, divisors), the fill and calibrate functions (offsets) and
// IP::get_chi2 (the layout check, then kept_). No step keeps its own
// offset formula, so the append_* functions alone decide where each
// probe sits in the files.
//
// Why disabled probes keep their rows. The files always hold every block
// of the survey (all 3x2pt rows even in a cosmic-shear-only run), so
// append reserves the slice even when enabled is false. IP::set_mask then
// masks every row of a disabled block, and chi2 ignores it without
// shifting the rows of the later blocks.
//
// A forced zero is a local index with identically zero variance, not a
// scale cut. The divisor applies only to pairs within this one block
// (for example the Hartlap factor of the CMB kk band powers).
//
// A worked example: a toy survey, counted by hand. Take 2 source bins,
// 2 lens bins and Ntable.Ntheta = 3 angular bins in real space, and
// remove the gs pair (lens 1, source 0) with init_ggl_exclude. Then
// init_ntomo_powerspectra counts:
//   - ss: the source pairs (0,0), (0,1), (1,1), shear_Npowerspectra = 3;
//   - gs: every (lens, source) pair not excluded, lens outer and source
//     inner: (0,0), (0,1), (1,1), so ggl_Npowerspectra = 3;
//   - gg: one auto pair per lens bin, clustering_Npowerspectra = 2.
//
// With init_probes("3x2pt"), layout_3x2pt(Space::real) gives (n is the
// pair, i the angular bin):
//
//   block  offset  size  enabled  rows
//   ss          0    18  true     xi_+ at 3n + i, xi_- at 9 + 3n + i
//   gs         18     9  true     18 + 3n + i
//   gg         27     6  true     27 + 3n + i (lens bin n with itself)
//
// So layout.size() = Ndata = 33 and bin_pairs = {(0,0), (0,1), (1,1)}.
// Excluding (lens 0, source 1) instead keeps every size, but bin_pairs
// becomes {(0,0), (1,0), (1,1)}, and IP::check_layout sees the change.
//
// A cosmic-shear-only run (init_probes("xi")) keeps the same offsets
// and sizes; only gs and gg get enabled = false:
//   - the files still hold 33 rows;
//   - IP::set_mask sets rows 18-32 to 0, whatever the mask file says;
//   - bin_pairs stays empty, because only an enabled gs records pairs;
//   - IP::kept_ lists the rows still at 1, in file order. If the mask
//     file cuts only row 0 of ss, kept_ = {1, ..., 17}, Ndata_sqzd = 17,
//     and retained row a is file row kept_(a): no row moves.
//
// Why IP::check_layout compares a freshly built layout. At setup the
// project's loader (init_data_real, init_data_fourier, init_data_cluster,
// ...) builds a layout from the C globals (Ntable.Ntheta, like.Ncl, the
// tomo.*_Npowerspectra counts, like.probe[], the gg cross pairs, the CMB
// and cluster settings), and IP::set stores it with its binning.
//
// Every later prediction or chi2 call builds the layout again from the
// current globals, and IP::check_layout compares the two with operator==.
// A setting changed after the loader, even a different gs pair selection
// of the same count, stops the run instead of reading the wrong rows.
//
// The lifecycle, drawn for a 3x2pt x CMB project. A cluster project
// calls append_cluster_blocks, fill_cluster_blocks and
// calibrate_cluster_blocks in place of the three CMB functions.
//
//   setup, in the project's loader (for example init_data_real):
//     layout_3x2pt(space)              empty layout + append_3x2pt_blocks
//     append_cmb_blocks(layout, space)
//       |
//       v
//     IP::set(layout, mask_file, data_file, cov_file)
//       stores the layout and the binning, then
//       set_mask     file flags, disabled blocks, forced zeros -> kept_
//       set_data     data times mask
//       set_inv_cov  block divisors, then the inverse of the kept rows
//
//   every prediction and chi2 call, the three stages of a prediction:
//     1. build the layout again from the current C globals:
//        layout_3x2pt, then any module blocks (append_cmb_blocks,
//        append_cluster_blocks, or a project block such as "gg_cross")
//       |
//       v
//     2. fill: IP::prediction(layout) runs IP::check_layout and returns
//        zeros of length layout.size(); fill_3x2pt_blocks and
//        fill_cmb_blocks evaluate only the rows with mask 1
//       |
//       v
//     3. calibrate and score: calibrate_3x2pt_blocks applies (1 + m) and
//        the point mass and zeroes the masked rows of its blocks;
//        calibrate_cmb_blocks calibrates the CMB blocks; then
//        IP::get_chi2(dv, layout) checks the layout again, keeps the
//        kept_ rows (Ndata -> Ndata_sqzd) and applies the retained
//        inverse covariance.
//
// compute_3x2pt runs stages 1 to 3 without the chi2. An emulator
// prediction skips stage 2: it arrives at full length and goes straight
// to the calibrate functions.
//
// The two binnings (enum class Space):
//   - Space::real: angular bins (Ntable.Ntheta) of xi_pm_tomo,
//     w_gammat_tomo and w_gg_tomo;
//   - Space::fourier: multipole band centers like.ell[0 .. Ncl-1] of the
//     C_ss, C_gs and C_gg spectra.
enum class Space { real, fourier }; // angular bins or multipole bands

struct DataVectorBlock {
  std::string name;   // probe label: "ss", "gs", "gg", "gk", "cg", ...
  int size;           // rows reserved in the full file, also when disabled
  int offset;         // first row in the full file = sum of earlier sizes
  bool enabled;       // probe flag; false: IP::set_mask masks every row
  std::vector<int> forced_zero_indices; // rows in [0, size) always masked
  double cov_divisor; // divides the covariance pairs inside the block
  // "= default" (C++20): the compiler compares the six members in
  // declaration order; forced_zero_indices compares length, then entries
  bool operator==(const DataVectorBlock&) const = default;
};

// The data members are public: a layout is a small value, built step by
// step by the append_* functions (which also set uses_band_centers and
// bin_pairs; a project may rename init_name) and then compared as a whole
// by IP::check_layout.
class DataVectorLayout {
  public:
    // no blocks; uses_band_centers = (space == Space::fourier)
    DataVectorLayout(
        Space space,           // real-space or Fourier-space layout
        std::string init_name  // initializer named in reload errors
      );
    // reserve the next contiguous slice (exits on an invalid block)
    void append(
        std::string name,                          // unique block label
        int64_t size,                              // full-file row count
        bool enabled,                              // false masks its rows
        std::vector<int> forced_zero_indices = {}, // block rows always masked
        double cov_divisor = 1.0                   // divides block covariance
      );
    // the block of this name (exits when missing); the reference points
    // into blocks, valid until the next append or the end of the layout
    const DataVectorBlock& block(std::string_view name) const;
    std::vector<int> sizes() const;  // block sizes, in file order
    std::vector<int> starts() const; // block offsets, in file order
    int size() const;                // rows of the full data vector, Ndata
    // "= default" (C++20): the compiler compares the six data members in
    // declaration order (space, uses_band_centers, shear_band_limit,
    // init_name, blocks, bin_pairs) and stops at the first difference.
    // The two vectors compare their lengths, then element by element.
    bool operator==(const DataVectorLayout&) const = default;

    // Each data member: what it holds, where it is set, and why
    // operator== compares it (a difference means the loaded files do not
    // describe the current model).

    // real (angles) or fourier (bands); set by the constructor; compared
    // so a model in one binning never scores files of the other
    Space space;
    // An angular measurement can also contain a spectrum evaluated
    // directly at multipole centers. In that case both grids matter.
    // Every Fourier layout uses the band centers; append_cmb_blocks also
    // sets it in real space when the unbinned kk spectrum is enabled.
    // Compared so IP::set and IP::check_layout agree on checking like.ell.
    bool uses_band_centers;
    // like.lmax_shear of an enabled Fourier ss block, else 0; set by
    // append_3x2pt_blocks. The cut picks the ss bands that hold the model
    // without changing any size; compared, so a new cut needs new data.
    int shear_band_limit = 0;
    // the Python loader that errors ask to call again ("init_data_real");
    // set by the constructor, renamed by a project with its own loader,
    // read by reset_cluster; compared, so files loaded by one loader
    // never pass the check of a layout built for another
    std::string init_name;
    // the slices, contiguous, in file order, with unique names; set by
    // append; compared block by block: name, size, offset, flag, forced
    // zeros and divisor must all match the loaded files
    std::vector<DataVectorBlock> blocks;
    // Different selections can retain the same number of bin pairs.
    // Store the pair order so such a change also requires new data.
    // Filled for the pair-selected blocks (gs, gg_cross, cg), in append
    // order: append_3x2pt_blocks (enabled gs), append_cluster_blocks
    // (enabled cg) and a project's gg_cross layout.
    std::vector<std::array<int,2>> bin_pairs;
};

// ---------------------------------------------------------------------------
// Class IP
// ---------------------------------------------------------------------------
// A single survey measurement. The files use the full layout. The
// likelihood uses the retained rows (mask = 1) in the same order.
//
// The likelihood needs only the inverse covariance of the retained rows.
// IP keeps only that inverse and expands it on demand for the Python
// diagnostic getter (get_inv_cov_masked).
//
// The two spaces, defined once:
//   - full space, Ndata = layout_.size() = get_ndata() rows: the row
//     order of the mask, data and covariance files. A name with "masked"
//     holds a full-space object with zeros at the masked rows (the
//     covariance keeps its diagonal there);
//
//   - squeezed space ("sqzd"), Ndata_sqzd = kept_.n_elem =
//     get_ndata_sqzd() rows: only the rows with mask 1, in the same
//     order. set_inv_cov inverts only this Ndata_sqzd x Ndata_sqzd block,
//     and get_inv_cov_masked expands it, for Python diagnostics only.
class IP {
  public:
    static IP& get_instance();  // the one measurement of the process
    void reset();               // forget layout, binning and files
    // load mask, data and covariance for this layout (all or nothing)
    void set(
        const DataVectorLayout& layout, // layout of the loaded measurement
        const std::string& mask_file,   // path to row-selection mask
        const std::string& data_file,   // path to measured data vector
        const std::string& cov_file     // path to covariance matrix
      );
    // exit unless current matches the loaded layout and binning
    void check_layout(const DataVectorLayout& current) const;
    const DataVectorLayout& layout() const; // the loaded layout
    // a zero vector of the full length, after check_layout
    arma::Col<double> prediction(const DataVectorLayout& current) const;
    // chi2 = (t - d)^T C^-1 (t - d) over the retained rows
    double get_chi2(
        const arma::Col<double>& datavector, // full-length theory vector
        const DataVectorLayout& current      // current model layout
      ) const;
    // retained rows -> full length, zeros at the masked rows
    arma::Col<double> expand_theory_data_vector_from_sqzd(
        const arma::Col<double>& input
      ) const;
    // full length -> retained rows
    arma::Col<double> sqzd_theory_data_vector(
        const arma::Col<double>& input
      ) const;
    int get_mask(int index) const;              // 0 or 1 for one row
    arma::Col<int> get_mask() const;            // the full mask
    arma::Col<double> get_dv_masked() const;    // the data, 0 when masked
    arma::Mat<double> get_cov_masked() const;   // the full covariance
    arma::Mat<double> get_inv_cov_masked() const; // the full-size inverse
    arma::Mat<double> get_cov_masked_sqzd() const; // the retained block
    int get_ndata() const;                      // rows of the full layout
    int get_ndata_sqzd() const;                 // retained rows
  private:
    // one instance only: the constructor is private and copies are deleted
    IP() = default;
    IP(const IP&) = delete;
    IP& operator=(const IP&) = delete;
    void set_mask(const std::string& filename);    // step 1 of set
    void set_data(const std::string& filename);    // step 2 of set
    void set_inv_cov(const std::string& filename); // step 3 of set
    DataVectorLayout layout_{Space::real, ""};     // the loaded layout
    int ntheta_ = 0;                          // Ntable.Ntheta at load
    std::array<double, 2> theta_range_ = {};  // Ntable.vt at load (rad)
    std::vector<double> band_centers_;        // like.ell at load
    arma::Col<int> mask_;                     // 0 or 1 per full row
    arma::uvec kept_;                  // retained index -> full file index
    arma::Col<double> data_masked_;           // full data, 0 when masked
    arma::Mat<double> cov_masked_;            // full masked covariance
    arma::Mat<double> inv_cov_masked_sqzd_;   // inverse, retained block
};

// ---------------------------------------------------------------------------
// Class PointMass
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
// mass. calibrate_3x2pt_blocks adds the term to the
// real-space gs block before the shear calibration factor.
class PointMass
{
  public:
    static PointMass& get_instance() { // the one instance of the process
      static PointMass instance;
      return instance;
    }
    ~PointMass() = default;

    // The caller may lend a NumPy buffer for this call. The singleton
    // needs its own copy until another likelihood resets the point masses.
    // A nonfinite entry throws std::invalid_argument (a Python ValueError)
    // and keeps the stored values.
    void set_pm_vector(const arma::Col<double>& pm) {
      if (!pm.is_finite()) {
        throw std::invalid_argument("Point masses must be finite");
      }
      this->pm_ = pm;
    }
    arma::Col<double> get_pm_vector() const { // a copy of B_zl
      return this->pm_;
    }
    double get_pm(
        const int zl,       // lens-bin index
        const int zs,       // source-bin index
        const double theta  // angular separation [rad]
      ) const;
  private:
    arma::Col<double> pm_; // B_zl per lens bin, in units of 10^13 Msun/h
    // one instance only: the constructor is private, and copy
    // construction and assignment are deleted
    PointMass() = default;
    PointMass(PointMass const&) = delete;
    PointMass& operator=(const PointMass&) = delete;
};

// ---------------------------------------------------------------------------
// Global Functions
// ---------------------------------------------------------------------------

// The accuracy boost has no single setter: each project's
// init_accuracy_boost binding runs three steps.
//
//   1. validate_accuracy_boost checks the two global controls;
//   2. the apply_*_accuracy_boost functions of the interfaces with grids
//      (cosmo2D, redshift_spline, nonlimber, halo, cosmo3D, pt_cfastpt
//      and, in CMB projects, the CMB interface) set their own grids and
//      quadrature factors;
//   3. the project binding draws a new Ntable.random once, so every
//      table built with the previous grids rebuilds.
//
// First use: each apply_* function that resizes grids scales the
// unboosted sizes it found at its first call after reset_Ntable_struct
// (initial_setup) advanced ntable_reset_epoch, so repeated boosts never
// compound:
//   - a coarse grid of size 0 (exact quadrature) stays 0;
//   - the local lensing and non-Limber refinements may run before or
//     after the boost;
//   - an explicit setter of a boosted knob (a coarse grid, the FAST-PT
//     fraction) called before the first boost sets its baseline; called
//     after a boost, it applies until the next boost.
//
// accuracy_boost finite and > 0; integration_accuracy in [-126, 126]
// (headers in generic_interface.cpp)
void validate_accuracy_boost(
    const double accuracy_boost,    // global grid-size multiplier
    const int integration_accuracy  // global quadrature control
  );

// Ncl log-spaced band centers between lmin and lmax (like.ell);
// lmax_shear caps the shear-shear bands (-1 when no shear block uses it)
void init_binning_fourier(
    const int nells,      // number of multipole band centers
    const int lmin,       // smallest band-center multipole
    const int lmax,       // largest band-center multipole
    const int lmax_shear  // shear multipole cap
  );

// explicit band-power centers (not log-spaced; need not be integers):
// like.ell takes the list verbatim, so a covariance built per band
// elsewhere applies band by band with no remapping
void init_binning_fourier_ells(
    arma::Col<double> ells, // explicit multipole band centers
    const int lmax_shear    // shear multipole cap
  );

// Ntheta log-spaced angular bins between theta_min and theta_max (arcmin)
void init_binning_real_space(
    const int Ntheta,              // number of angular bins
    const double theta_min_arcmin, // smallest angle [arcmin]
    const double theta_max_arcmin  // largest angle [arcmin]
  );

// switch ss, gs and gg on or off by name ("xi", "3x2pt", ...; the list
// is in the init_probes header, generic_interface.cpp)
void init_probes(
    std::string possible_probes
  );

// reset every struct and singleton; call it before any other setter
void initial_setup();

// survey name, area (deg^2, > 0) and shape-noise dispersion sigma_e (>= 0)
void init_survey(
    std::string surveyname, // survey label
    double area,            // survey area [deg^2]
    double sigma_e          // intrinsic shape dispersion per component
  );

// multiplicative shear bias m, one per source bin
void set_nuisance_shear_calib(
    const arma::Col<double>& shear_m
  );

// area-weighted centers of the angular bins (rad)
arma::Col<double> compute_binning_real_space();

// dv + sum_i Q_i PC_i at the retained rows (the baryon PCs), as a new
// vector; dv is unchanged
arma::Col<double> compute_add_baryons_pcs(
    const arma::Col<double>& Q,  // baryon PC amplitudes
    const arma::Col<double>& dv  // input data vector in full row order
  );

// The 3x2pt data vector, step by step (headers in generic_interface.cpp):
//   - append_3x2pt_blocks adds the ss, gs and gg blocks to a layout;
//   - layout_3x2pt builds the layout of a 3x2pt-only measurement;
//   - fill_3x2pt_blocks evaluates the model at the retained rows;
//   - calibrate_3x2pt_blocks adds the point mass and the factors (1 + m);
//   - compute_3x2pt runs these steps in order.
// Physical blocks are assembled in file order. The mask is read only
// after the current survey layout has been checked against the loaded one.
void append_3x2pt_blocks(
    DataVectorLayout& layout, // data-vector block layout to extend
    Space space               // real or Fourier observation space
  );
DataVectorLayout layout_3x2pt(Space space);
void fill_3x2pt_blocks(
    arma::Col<double>& dv,          // prediction vector in full row order
    const DataVectorLayout& layout, // matching data-vector block layout
    Space space                     // real or Fourier observation space
  );
void calibrate_3x2pt_blocks(
    arma::Col<double>& dv,          // prediction vector in full row order
    const DataVectorLayout& layout, // matching data-vector block layout
    bool point_mass = true          // whether to add lens point-mass terms
  );
arma::Col<double> compute_3x2pt(Space space);
// baryon principal components, one column per scenario (full length)
arma::Mat<double> compute_baryon_pcas(arma::Col<double> (*predict)());

} // namespace cosmolike_interface
#include "cosmolike/cosmo3D_interface.hpp"
#include "cosmolike/cosmo2D_interface.hpp"
#include "cosmolike/pt_cfastpt_interface.hpp"
#include "cosmolike/bias_interface.hpp"
#include "cosmolike/IA_interface.hpp"
#include "cosmolike/baryons_interface.hpp"
#include "cosmolike/redshift_spline_interface.hpp"
#include "cosmolike/nonlimber/cosmo2D_nonlimber_interface.hpp"
#include "cosmolike/halo_model/halo_interface.hpp"
