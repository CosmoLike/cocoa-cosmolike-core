#include "cosmolike/basics_interface.hpp"
#include "cosmolike/redshift_spline_interface.hpp"

#include "cosmolike/basics.h"
#include "cosmolike/structs.h"
#include "cosmolike/redshift_spline.h"
#include "cosmolike/cosmo2D.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

// "..."sv (std::literals) makes a std::string_view of a string literal,
// with no copy or allocation. [[unlikely]] (C++20) marks an error branch
// as rare: an optimizer hint that changes no result.
using namespace std::literals;
using vector = arma::Col<double>;
using matrix = arma::Mat<double>;
namespace py = pybind11;
using spdlog::debug;
using spdlog::critical;

namespace cosmolike_interface
{
// Python can retain the table and views into it across many predictions.
// NumPy supplies column order. Only our private copy belongs to Armadillo.
static matrix copy_redshift_table(const RedshiftArray& input)
{
  if (1 != input.ndim() && 2 != input.ndim()) {
    throw py::value_error("Expected a one- or two-dimensional n(z) array");
  }
  const auto cols = 1 == input.ndim() ? 1 : input.shape(1);
  if (input.shape(0) > INT_MAX || cols > INT_MAX) {
    throw py::value_error("n(z) dimensions exceed INT_MAX");
  }
  matrix table(input.shape(0), cols, arma::fill::none);
  if (table.n_elem > 0) {
    std::memcpy(table.memptr(), input.data(), input.nbytes());
  }
  return table;
}

void set_lens_sample(const RedshiftArray& input)
{
  install_lens_sample(copy_redshift_table(input));
}

void set_source_sample(const RedshiftArray& input)
{
  install_source_sample(copy_redshift_table(input));
}

// The default reader reconstructs the uniform grid from the endpoints.
// Return the first misplaced row, or rows if all positions agree within
// a tenth of a cell. Call after checking that z has at least two entries.
std::size_t first_uneven_redshift_row(const double* z, std::size_t rows)
{
  const double dz = (z[rows-1] - z[0])/(rows - 1.0);
  for (std::size_t i=0; i<rows; i++) {
    if (std::fabs(z[i] - (z[0] + i*dz)) > 0.1*dz) {
      return i;
    }
  }
  return rows;
}

// Check both samples before changing the reader. A notebook can declare
// a new bin count before supplying its new histogram. The z row belongs
// to the stored table, so the new count cannot index it safely.
// Return the first error for the caller to report, or nullptr on success.
const char* histogram_reload_error(int enabled)
{
  for (int sample=0; sample<2; sample++) {
    const bool source = 0 == sample;
    double** table = source ? redshift.shear_zdist_table
                            : redshift.clustering_zdist_table;
    if (nullptr == table) {
      continue;
    }
    const int bins = source ? redshift.shear_zdist_table_nbin
                            : redshift.clustering_zdist_table_nbin;
    if (bins != (source ? redshift.shear_nbin : redshift.clustering_nbin)) {
      return "Bin count changed. Load the new n(z) before changing readers. "
             "If the new n(z) needs Akima, declare the old bin count again, "
             "enable Akima, then declare the new count.";
    }
    const int rows = source ? Ntable.shear_nzbins : Ntable.clustering_nzbins;
    if (0 == enabled && rows >= 2 &&
        first_uneven_redshift_row(table[bins], rows) !=
            static_cast<std::size_t>(rows)) {
      return "The default n(z) reader needs uniform z rows. Resample on a "
             "uniform z grid or set photoz_histogram_akima: 1";
    }
  }
  return nullptr;
}

// ---------------------------------------------------------------------------
// Re-feed the loaded source and lens histograms through the sample setters.
//
// An n(z) selection that changes how the stored histograms are read (the
// reconstruction mode and factor, or the file conventions) must not wait
// for a lazy table rebuild. The curve, its endpoint support, the per-bin
// integration bounds and the fiducial lens means (the photo-z stretch
// pivot) all derive from the selection.
//
// Only the sample setters recompute every one of them together,
// invalidating dependent kernels through the redshift stamps. Samples
// that are not loaded yet are skipped, so calling this before any load
// changes nothing.
// ---------------------------------------------------------------------------
static void reload_loaded_redshift_samples()
{
  // One reload recipe serves both samples: index 0 is the source (shear)
  // sample, index 1 the lens (clustering) sample. Each keeps its own
  // tomographic bin count, histogram length and stored table.
  for (int sample = 0; sample < 2; sample++) {
    // --- 1. LOCATE THE STORED HISTOGRAM OF THIS SAMPLE ---

    // ntomo  - number of tomographic bins.
    // nzbins - number of redshift cells in each histogram column.
    // hist   - the table its loader stored: rows 0 .. ntomo-1 hold one
    //          density column per tomographic bin, and the extra row
    //          ntomo holds the z column shared by every bin.
    const int ntomo = (0 == sample) ? redshift.shear_nbin
                                  : redshift.clustering_nbin;
    const int nzbins = (0 == sample) ? Ntable.shear_nzbins
                                   : Ntable.clustering_nzbins;
    double** hist = (0 == sample) ? redshift.shear_zdist_table
                                : redshift.clustering_zdist_table;

    // A sample that was never loaded has nothing to re-feed. The new
    // selection already sits in Ntable, so it simply takes effect when
    // this sample is loaded for the first time.
    if (NULL == hist || 0 == ntomo) {
      continue;
    }
    const int stored = (0 == sample) ? redshift.shear_zdist_table_nbin
                                     : redshift.clustering_zdist_table_nbin;
    if (stored != ntomo) {
      critical("the stored {} n(z) has {} bins but the sample now has {}: "
               "load the new n(z) before changing the n(z) selection",
               (0 == sample) ? "source" : "lens", stored, ntomo);
      exit(1);
    }

    // --- 2. REBUILD THE LOADER'S INPUT MATRIX FROM THE STORED TABLE ---

    // The sample setters expect the n(z) file layout: one row per
    // redshift cell, column 0 the z column, columns 1 .. ntomo the
    // tomographic densities. The stored table is the transpose of that,
    // so the copy swaps row and column roles cell by cell.
    //
    // The copy is also required for memory safety, not a convenience:
    // the setter releases its previous stored table before installing
    // the new one, so handing it pointers into `hist` would make it
    // read memory that the same call just freed.
    arma::Mat<double> input(nzbins, ntomo + 1);
    for (int k = 0; k < nzbins; k++) {
      input(k, 0) = hist[ntomo][k];   // the shared z column

      for (int i = 0; i < ntomo; i++) {
        input(k, i + 1) = hist[i][k]; // bin i's density in cell k
      }
    }

    // --- 3. RELOAD THROUGH THE USUAL SAMPLE SETTER ---

    // The setter re-derives the curve under the current Ntable
    // selection, rewrites the endpoint support and per-bin projection
    // bounds, recomputes the fiducial lens means for the clustering
    // sample, and bumps the redshift stamp that every dependent kernel
    // watches.
    //
    // This is the same path a newly supplied histogram takes, so a live
    // selection change cannot leave any derived quantity behind.
    if (0 == sample) {
      install_source_sample(input);
    } else {
      install_lens_sample(input);
    }
  }
}

// ---------------------------------------------------------------------------
// Select the histogram reconstruction without changing the default curve.
//
// 0 keeps the original midpoint interpolant. 1 prepares three, five or seven
// constant cells per input cell, then uses Akima for the final lookup.
// The preparation factor defines the model; accuracy boosts never scale it.
//
// A live switch must reload existing histograms: the two reconstructions
// have different endpoint support, per-bin integration bounds and lens
// means.
//
// The sample loaders restore those quantities and invalidate all
// dependent kernels through the redshift stamps, including on 1 -> 0
// and on a factor change with Akima still enabled. Called before loading
// any samples, this only records the selection.
// An already loaded uneven z grid cannot switch to the default reader.
// ---------------------------------------------------------------------------
void init_photoz_histogram_akima(
    const int enabled,            // 0: midpoint, 1: histogram + Akima
    const int preparation_factor // 3, 5 or 7, independent of accuracy boosts
  )
{
  if (0 != enabled && 1 != enabled) {
    critical(
        "photoz_histogram_akima = {}: expected 0 (midpoint) or 1 (Akima)",
        enabled);
    exit(1);
  }

  if (3 != preparation_factor && 5 != preparation_factor &&
      7 != preparation_factor) {
    critical("photoz_histogram_akima_factor = {}: expected 3, 5 or 7",
             preparation_factor);
    exit(1);
  }

  if (Ntable.photoz_histogram_akima == enabled &&
      Ntable.photoz_histogram_akima_factor == preparation_factor) {
    return;
  }

  if (const char* reason = histogram_reload_error(enabled)) {
    critical("{}", reason);
    exit(1);
  }

  Ntable.photoz_histogram_akima = enabled;
  Ntable.photoz_histogram_akima_factor = preparation_factor;
  Ntable.random = RandomNumber::get_instance().get();

  reload_loaded_redshift_samples();
}

// ---------------------------------------------------------------------------
// Select the n(z) ingestion conventions.
//
// Writes Ntable.photoz_interpolation_type, the n(z) stage-1 interpolant
// (0 = cspline, 1 = linear, 2+ = steffen), and
// Ntable.photoz_zmid_convention, the reading of the n(z) file z column
// (0 = Z_LOW left bin edges, values at cell centers z + dz/2; 1 = Z_MID
// sample points).
//
// The zmid convention also defines the histogram bin edges of the Akima
// reconstruction, so both readers key their caches on these values.
//
// A live change must not wait for those caches: it reloads existing
// histograms through the sample setters. The curves, their endpoint
// support, the per-bin integration bounds and the fiducial lens means
// (the photo-z stretch pivot) then follow the selected convention
// together, and the redshift stamps invalidate every dependent kernel.
//
// Unchanged values return without touching any cache. Called before
// loading any samples, this only records the selection.
//
// Parameters:
//   interpolation_type - 0 = cspline, 1 = linear, 2+ = steffen
//   zmid_convention    - 0 = Z_LOW left edges, 1 = Z_MID sample points
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void init_photoz_conventions(
    const int interpolation_type, // n(z) interpolation selector
    const int zmid_convention     // histogram redshift-column convention
  )
{
  if (interpolation_type < 0) {
    critical("photoz_interpolation = {}: expected 0 (cspline), 1 (linear) "
             "or 2+ (steffen)", interpolation_type);
    exit(1);
  }

  if (0 != zmid_convention &&
      1 != zmid_convention) {
    critical("photoz_zmid = {}: expected 0 (Z_LOW left bin edges) or "
             "1 (Z_MID sample points)", zmid_convention);
    exit(1);
  }

  if (Ntable.photoz_interpolation_type == interpolation_type &&
      Ntable.photoz_zmid_convention == zmid_convention) {
    return;
  }

  Ntable.photoz_interpolation_type = interpolation_type;
  Ntable.photoz_zmid_convention = zmid_convention;
  Ntable.random = RandomNumber::get_instance().get();

  reload_loaded_redshift_samples();
}

// ---------------------------------------------------------------------------
// Check the shape and the z column of an n(z) table before it is stored.
//
// File and array inputs share the same convention: redshift first, then a
// column for each bin. The spline needs distinct, ordered nodes, and the
// native routines store the row count in an int.
//
// Each bin also needs a support of positive width, found with the rule of
// redshift_spline.c: the rows above 0.999e-8 of the bin's maximum, from
// the first to the last, with a source lower edge of at least 1.001e-5.
// A bin that fails here would leave empty integration bounds later.
//
// Validation, each failure critical() + exit(1):
//   - 3 <= rows <= INT_MAX and at least nbins + 1 columns;
//   - a finite, nonnegative, strictly increasing z column;
//   - z rows within 0.1 cell of a uniform grid in the default reader;
//   - in every bin, finite densities, a positive maximum and a support
//     of positive width.
//
// Parameters:
//   table - (nz x (nbins+1)) table: column 0 = z, column k+1 = bin k
//   nbins - number of tomographic bins the caller declared
//   fname - caller name, for the messages
//
// Returns:
//   void
// ---------------------------------------------------------------------------
static void validate_redshift_table(
    const arma::Mat<double>& table, // redshift and n(z) columns
    const int nbins,                // expected tomographic-bin count
    const std::string_view fname    // caller name for diagnostic errors
  )
{
  if (table.n_rows < 3 || table.n_rows > INT_MAX ||
      table.n_cols < static_cast<arma::uword>(nbins + 1)) {
    critical("{}: n(z) needs 3..{} rows and at least {} columns",
             fname, INT_MAX, nbins + 1);
    exit(1);
  }

  const double* z = table.colptr(0);
  for (arma::uword i=0; i<table.n_rows; i++) {
    if (!std::isfinite(z[i]) || z[i] < 0.0 ||
        (i > 0 && z[i] <= z[i-1])) {
      critical("bad n(z) file (z vector not monotonic)");
      exit(1);
    }
  }
  // The default reader reconstructs row positions from only the first z,
  // last z and row count; Akima keeps each row's supplied z.
  if (0 == Ntable.photoz_histogram_akima) {
    const std::size_t bad = first_uneven_redshift_row(z, table.n_rows);
    if (bad != table.n_rows) {
      const double dz = (z[table.n_rows-1] - z[0])/(table.n_rows - 1.0);
      critical("{}: n(z) row {} has z = {}, but evenly spaced rows need "
               "z = {}. Resample the file on a uniform z grid or set "
               "photoz_histogram_akima: 1",
               fname, bad, z[bad], z[0] + bad*dz);
      exit(1);
    }
  }
  for (int bin = 0; bin < nbins; bin++) {
    double maximum = 0.0;
    for (arma::uword i = 0; i < table.n_rows; i++) {
      const double density = table(i, bin + 1);
      if (!std::isfinite(density)) {
        critical("{}: n(z) bin {} row {} = {} (must be finite)",
                 fname, bin, i, density);
        exit(1);
      }
      maximum = std::max(maximum, density);
    }
    if (!(maximum > 0.0)) {
      critical("{}: n(z) bin {} has no positive support", fname, bin);
      exit(1);
    }
    arma::uword first = table.n_rows;
    arma::uword last = 0;
    for (arma::uword i = 0; i < table.n_rows; i++) {
      if (table(i, bin + 1) > 0.999e-8 * maximum) {
        if (first == table.n_rows) {
          first = i;
        }
        last = i;
      }
    }
    const double zmin = fname == "set_source_sample"
        ? std::max(z[first], 1.001e-5) : z[first];
    if (!(zmin < z[last])) {
      critical("{}: n(z) bin {} support [{}, {}] must have positive width",
               fname, bin, zmin, z[last]);
      exit(1);
    }
  }
}

// ---------------------------------------------------------------------------
// Read an n(z) file: column 0 = redshift grid, columns 1..Ntomo = per-bin
// histograms (read_table format, "#" comment lines allowed).
//
// Validation: non-empty filename, 0 < Ntomo <= MAX_SIZE_ARRAYS and a
// monotonically increasing z column (uniform in the default reader),
// else critical() + exit(1).
//
// Returns:
//   the parsed (nz x (Ntomo+1)) table
// ---------------------------------------------------------------------------
static arma::Mat<double> read_nz_sample(
    std::string multihisto_file, // path to tomographic n(z) table
    const int Ntomo              // number of tomographic bins
  )
{
  static constexpr std::string_view fname = "read_nz_sample"sv;
  debug("{}: {}", fname, errbegins);
  if (!(multihisto_file.size() > 0)) [[unlikely]] {
    critical("{}: empty {} string not supported", fname, "multihisto_file");
    exit(1);
  }
  if (!(Ntomo > 0) || Ntomo > MAX_SIZE_ARRAYS) [[unlikely]] {
    critical(unsupported_count, fname, "Ntomo", Ntomo, MAX_SIZE_ARRAYS);
    exit(1);
  }
  debug(debugsel, fname, "redshift file:", multihisto_file);
  debug(debugsel, fname, "Ntomo", Ntomo);
  // READ THE N(Z) FILE BEGINS ------------
  arma::Mat<double> input_table = read_table(multihisto_file);
  validate_redshift_table(input_table, Ntomo, fname);
  debug("{}: {}", fname, errends);
  return input_table;
}

// ---------------------------------------------------------------------------
// Lens n(z) from file: set_lens_sample_size(Ntomo), then set_lens_sample on
// the table returned by read_nz_sample.
//
// Returns:
//   void
// ---------------------------------------------------------------------------
static void init_lens_sample(
    std::string multihisto_file, // path to tomographic n(z) table
    const int Ntomo              // number of tomographic bins
  )
{
  static constexpr std::string_view fname = "init_lens_sample"sv;
  debug("{}: {}", fname, errbegins);
  set_lens_sample_size(Ntomo);
  install_lens_sample(read_nz_sample(multihisto_file, Ntomo));
  debug("{}: Ends", "init_lens_sample");
  return;
}

// ---------------------------------------------------------------------------
// Source n(z) from file: set_source_sample_size(Ntomo), then
// set_source_sample on the table returned by read_nz_sample.
//
// Returns:
//   void
// ---------------------------------------------------------------------------
static void init_source_sample(
    std::string multihisto_file, // path to tomographic n(z) table
    const int Ntomo              // number of tomographic bins
  )
{
  static constexpr std::string_view fname = "init_source_sample"sv;
  debug("{}: {}", fname, errbegins);
  set_source_sample_size(Ntomo);
  install_source_sample(read_nz_sample(multihisto_file, Ntomo));
  debug("{}: Ends", "init_source_sample");
  return;
}

// ---------------------------------------------------------------------------
// Count the tomographic power spectra of the data vector; warm the pair maps.
//
// Writes tomo.shear_Npowerspectra = nbin (nbin + 1) / 2 (auto + cross),
// tomo.ggl_Npowerspectra = number of lens-source pairs with
// test_zoverlap(l, s) = 1 (all pairs minus the init_ggl_exclude list) and
// tomo.clustering_Npowerspectra = clustering_nbin (auto only).
//
// Cache invalidation:
// bumps tomo.random_ggl and Ntable.random, then touches ZL(0)/ZS(0)/N_ggl
// (when any ggl pair survives) and Z1/Z2/N_shear and ZCL1/ZCL2/N_CL, so
// the static pair maps of redshift_spline.c rebuild here on one thread,
// never inside an OpenMP region.
//
// All setups need source bins. Galaxy probes also require lens bins.
//
// Parameters:
//   (none)
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void init_ntomo_powerspectra()
{
  static constexpr std::string_view fname = "init_ntomo_powerspectra"sv;
  debug("{}: {}", fname, errbegins);
  if (0 == redshift.shear_nbin) [[unlikely]] {
    critical(missing_initialization, fname, "redshift.shear_nbin");
    exit(1);
  }
  if (0 == redshift.clustering_nbin && (like.probe[1] || like.probe[2])) {
    critical(missing_initialization, fname, "redshift.clustering_nbin");
    exit(1);
  }
  tomo.shear_Npowerspectra =
      redshift.shear_nbin * (redshift.shear_nbin + 1) / 2;
  // The bins (and possibly ggl_exclude) of this model can differ from the
  // previous model built in the same process (the unit tests build a 3x2pt
  // model, then a cosmic-shear model with another ggl_exclude list): a new
  // key makes the static pair maps of redshift_spline.c rebuild.
  tomo.random_ggl = RandomNumber::get_instance().get();
  // the safety net of the bin-count keys: every table sized by a bin or
  // pair count also keys on Ntable.random
  Ntable.random = RandomNumber::get_instance().get();
  int n = 0;
  // The list can arrive before the counts. A nonexistent pair removes
  // no rows, so the mask may no longer match the predicted vector.
  for (int k=0; k<tomo.N_ggl_exclude; k++) {
    const int lens = tomo.ggl_exclude[2*k];
    const int source = tomo.ggl_exclude[2*k+1];
    if (lens >= redshift.clustering_nbin || source >= redshift.shear_nbin) {
      spdlog::warn("{}: excluded pair L{}-S{} does not exist ({} lens and "
                   "{} source bins)", fname, lens, source,
                   redshift.clustering_nbin, redshift.shear_nbin);
    }
  }
  for (int i=0; i<redshift.clustering_nbin; i++) {
    for (int j=0; j<redshift.shear_nbin; j++) {
      const int admitted = test_zoverlap(i, j);
      n += admitted;
      if (0 == admitted) {
        spdlog::info("{}: GGL pair L{:d}-S{:d} is excluded", fname, i, j);
      }
    }
  }
  tomo.ggl_Npowerspectra = n;
  tomo.clustering_Npowerspectra = redshift.clustering_nbin;
  if (n > 0) { // ZL and ZS need at least one admitted pair
    (void) ZL(0);
    (void) ZS(0);
    (void) N_ggl(ZL(0), ZS(0));
  }
  (void) Z1(0);
  (void) Z2(0);
  (void) N_shear(0, 0);
  if (redshift.clustering_nbin > 0) {
    // Warm the -1 map even when every GGL pair is excluded.
    (void) N_ggl(0, 0);
    (void) ZCL1(0);
    (void) ZCL2(0);
    (void) N_CL(0, 0);
  }

  debug("{}: tomo.shear_Npowerspectra = {}", fname, tomo.shear_Npowerspectra);
  debug("{}: tomo.ggl_Npowerspectra = {}", fname, tomo.ggl_Npowerspectra);
  debug("{}: tomo.clustering_Npowerspectra = {}", fname,
        tomo.clustering_Npowerspectra);
  debug("{}: {}", fname, errends);
  return;
}

// ---------------------------------------------------------------------------
// Read both n(z) files and return them to python as a (lens, source) tuple
// of numpy arrays. No C global is written; the init_ companion below
// installs the tables instead.
//
// Returns:
//   py::tuple(lens table, source table) as numpy arrays
// ---------------------------------------------------------------------------
py::tuple read_redshift_distributions_from_files(
    std::string lens_multihisto_file,   // lens n(z) table path
    const int lens_ntomo,               // number of lens bins
    std::string source_multihisto_file, // source n(z) table path
    const int source_ntomo              // number of source bins
  )
{
  matrix lens_table;
  if (0 != lens_ntomo) {
    lens_table = read_nz_sample(lens_multihisto_file, lens_ntomo);
  }
  matrix source_table = read_nz_sample(source_multihisto_file,source_ntomo);
  // mat_to_arr on a non-const local matrix moves its buffer (up to 16
  // entries are copied) into a heap Mat the numpy array owns and frees
  return py::make_tuple(carma::mat_to_arr(lens_table),
                        carma::mat_to_arr(source_table));
}

// ---------------------------------------------------------------------------
// One-call n(z) setup: init_lens_sample, init_source_sample, then
// init_ntomo_powerspectra (pair counts + pair-map warm-up).
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void init_redshift_distributions_from_files(
    std::string lens_multihisto_file,   // lens n(z) table path
    const int lens_ntomo,               // number of lens bins
    std::string source_multihisto_file, // source n(z) table path
    const int source_ntomo              // number of source bins
  )
{
  if (0 != lens_ntomo) {
    init_lens_sample(lens_multihisto_file, lens_ntomo);
  } else if (0 != redshift.clustering_nbin) {
    critical("Call initial_setup before removing an existing lens sample");
    exit(1);
  }
  init_source_sample(source_multihisto_file, source_ntomo);
  init_ntomo_powerspectra();
}

// ---------------------------------------------------------------------------
// Install the lens-source pairs excluded from galaxy-galaxy lensing.
//
// Writes tomo.ggl_exclude as a flat [lens0, src0, lens1, src1, ...] array
// and tomo.N_ggl_exclude = input size / 2; test_zoverlap(l, s) returns 0
// for listed pairs. When both samples are loaded, init_ntomo_powerspectra
// recounts tomo.ggl_Npowerspectra (and warms the pair maps) at the end;
// before that, the n(z) setup's own init_ntomo_powerspectra call does.
//
// Cache invalidation:
// bumps tomo.random_ggl so the static pair maps
// (test_zoverlap/ZL/ZS/N_ggl in redshift_spline.c) rebuild on next use.
//
// Validation: more than INT_MAX entries, an odd input length (pairs
// required), invalid bin indices and allocation failure stop the run.
// ggl_exclude holds integers, so no NaN check applies.
//
// Parameters:
//   ggl_exclude - flat (lens0, src0, lens1, src1, ...) pair list
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void init_ggl_exclude(arma::Col<int> ggl_exclude)
{
  static constexpr std::string_view fname = "init_ggl_exclude"sv;
  debug("{}: {}", fname, errbegins);

  // Validation: the C side counts entries in an int and needs pairs.
  if (ggl_exclude.n_elem > INT_MAX) {
    critical("{}: too many entries in ggl_exclude", fname);
    exit(1);
  }
  const int nsize = static_cast<int>(ggl_exclude.n_elem);
  if (0 != nsize % 2) [[unlikely]] {
    critical("{}: ggl_exclude length = {} is odd (lens, source pairs "
             "required)", fname, nsize);
    exit(1);
  }
  for (int i=0; i<nsize; i+=2) {
    const int lens = ggl_exclude(i);
    const int source = ggl_exclude(i+1);
    if (lens < 0 || lens >= MAX_SIZE_ARRAYS ||
        source < 0 || source >= MAX_SIZE_ARRAYS ||
        (redshift.clustering_nbin > 0 && lens >= redshift.clustering_nbin) ||
        (redshift.shear_nbin > 0 && source >= redshift.shear_nbin))
        [[unlikely]] {
      critical("{}: invalid excluded pair ({}, {}) for {} lens and {} "
               "source bins", fname, lens, source, redshift.clustering_nbin,
               redshift.shear_nbin);
      exit(1);
    }
  }

  // Allocation: replace the previous list; an empty input leaves NULL,
  // which test_zoverlap reads as "no exclusions".
  if (NULL != tomo.ggl_exclude) {
    free(tomo.ggl_exclude);
  }
  tomo.ggl_exclude = NULL;
  if (nsize > 0) {
    tomo.ggl_exclude = (int*) malloc(sizeof(int) * nsize);
    if (NULL == tomo.ggl_exclude) {
      critical("array allocation failed");
      exit(1);
    }
  }

  // Copy the list and draw a new key for the pair maps.
  tomo.N_ggl_exclude = int(nsize/2);
  tomo.random_ggl = RandomNumber::get_instance().get(); // pair maps rebuild
  debug("{}: {} ggl pairs excluded", fname, tomo.N_ggl_exclude);
  for(int i=0; i<nsize; i++) {
    tomo.ggl_exclude[i] = ggl_exclude(i);
  }

  // A changed list changes the ggl layout at once, so recount it here
  // instead of keeping the count of the replaced list until the next
  // init_ntomo_powerspectra. Before both samples are loaded, the n(z)
  // setup's own recount runs instead.
  if (redshift.shear_nbin > 0 &&
      redshift.clustering_nbin > 0) {
    init_ntomo_powerspectra();
  }
  debug("{}: {}", fname, errends);
}

// ---------------------------------------------------------------------------
// Install the gg cross-pair list of a thin-bin survey.
//
// pairs_flat = [i0, j0, i1, j1, ...], the init_ggl_exclude flattening:
// each (i, j) becomes one spectrum of the gg-cross block the extended
// data vector appends after the auto gg block, in this order. An empty
// list restores the auto-only behavior.
//
// Pair validation (0 <= i < j < clustering_nbin, the pair cap) lives in
// set_gg_cross_pairs (cosmo2D.c), which this wrapper feeds.
//
// Cache invalidation:
// The C setter refreshes Ntable.random when the list or its order changes.
//
// Parameters:
//   pairs_flat - flat (i0, j0, i1, j1, ...) pair list
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void init_gg_cross_pairs(arma::Col<int> pairs_flat)
{
  static constexpr std::string_view fname = "init_gg_cross_pairs"sv;
  debug("{}: {}", fname, errbegins);
  if (pairs_flat.n_elem > INT_MAX) {
    critical("{}: too many pair entries ({})", fname, pairs_flat.n_elem);
    exit(1);
  }
  if (0 != pairs_flat.n_elem % 2) {
    critical("{}: odd flattened pair list ({} entries)", fname,
             pairs_flat.n_elem);
    exit(1);
  }

  // split the flat list into the two bin columns set_gg_cross_pairs takes
  const int npairs = static_cast<int>(pairs_flat.n_elem) / 2;
  arma::Col<int> bin_i(npairs);
  arma::Col<int> bin_j(npairs);
  for (int n=0; n<npairs; n++) {
    bin_i(n) = pairs_flat(2*n);
    bin_j(n) = pairs_flat(2*n + 1);
  }
  set_gg_cross_pairs(bin_i.memptr(), bin_j.memptr(), npairs);
  debug("{}: npairs = {}; {}", fname, npairs, errends);
}

// ---------------------------------------------------------------------------
// Declare the lens tomography: redshift.clustering_nbin = Ntomo and
// redshift.clustering_photoz = 4.
//
// Validation: 0 < Ntomo <= MAX_SIZE_ARRAYS, else critical() + exit(1).
//
// Parameters:
//   Ntomo - number of lens tomographic bins
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void set_lens_sample_size(const int Ntomo)
{
  static constexpr std::string_view fname = "set_lens_sample_size"sv;
  if (!(Ntomo > 0) || Ntomo > MAX_SIZE_ARRAYS) [[unlikely]] {
    critical(unsupported_count,fname,"Ntomo",Ntomo,MAX_SIZE_ARRAYS);
    exit(1);
  }
  // photo-z mode flag; no code in cosmolike_core reads it
  redshift.clustering_photoz = 4;
  redshift.clustering_nbin = Ntomo;
}

// ---------------------------------------------------------------------------
// Install the lens n(z) table and derive the per-bin support.
//
// When the table changed (size or any entry, fdiff), the n(z) selection
// changed, or this is the first install of a setup (a new
// ntable_reset_epoch, see the cache check in the body):
//   - rebuilds redshift.clustering_zdist_table as (Ntomo + 1) x nzbins,
//     with the z grid in row Ntomo;
//   - sets clustering_zdist_zall[RANGE_MIN] = max(z_0, 1e-5) and
//     clustering_zdist_zall[RANGE_MAX] one grid spacing beyond the last z;
//   - scans each column for its support: entries above 0.999e-8 of the
//     column maximum, zmin = z of the first such entry, zmax = z of the
//     last (clustering_zdist_z[RANGE_MIN/RANGE_MAX][k]).
//
// A column with no entry above the threshold is critical() + exit(1).
//
// Cache invalidation:
// A row-count change refreshes Ntable.random. Replacing the values
// refreshes redshift.random_clustering before calling
// nz_lens_photoz(0.1, 0) so the static interpolant rebuilds here,
// single-threaded.
//
// This also prepares the fiducial mean of every bin with zero shift and
// unit stretch. zmean() returns that pivot for the current sampling.
//
// Validation: redshift.clustering_nbin already set and within
// MAX_SIZE_ARRAYS, and the table checks of validate_redshift_table, else
// critical() + exit(1).
//
// Parameters:
//   input_table - (nz x (Ntomo+1)) table: column 0 = z grid, column k+1 =
//                 n(z) of lens bin k (read_nz_sample layout)
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void install_lens_sample(const arma::Mat<double>& input_table)
{
  static constexpr std::string_view fname = "set_lens_sample"sv;
  debug("{}: {}", fname, errbegins);

  const int Ntomo = redshift.clustering_nbin;
  if (!(Ntomo > 0) || Ntomo > MAX_SIZE_ARRAYS) [[unlikely]] {
    critical(unsupported_count, fname, "Ntomo", Ntomo, MAX_SIZE_ARRAYS);
    exit(1);
  }
  validate_redshift_table(input_table, Ntomo, fname);

  // Equal input values still need reloading after a reconstruction or
  // file-convention switch: bounds and fiducial means belong to the
  // selected curve, not just the file. Changing 3x to 5x narrows its
  // edges even when Akima remains enabled, and the Z_LOW/Z_MID reading
  // moves every histogram edge by half a cell.
  //
  // The statics record the selection of the last install and the setup
  // it belonged to. The first install after reset_Ntable_struct finds a
  // new ntable_reset_epoch and always reloads; -1 never matches a
  // selection, so the first install of the process reloads too.
  static uint64_t prepared_grid = 0;
  static uint64_t loaded_sample = 0;
  static uint64_t seen_epoch = 0;
  static int reconstruction_cache = -1;
  static int preparation_factor_cache = -1;
  static int interpolation_cache = -1;
  static int zmid_cache = -1;
  int cache_update = (seen_epoch != ntable_reset_epoch) ||
      fdiff2(loaded_sample, redshift.random_clustering) ||
      (reconstruction_cache != Ntable.photoz_histogram_akima) ||
      (preparation_factor_cache != Ntable.photoz_histogram_akima_factor) ||
      (interpolation_cache != Ntable.photoz_interpolation_type) ||
      (zmid_cache != Ntable.photoz_zmid_convention);
  // a table saved with another bin count is not compared entry by entry
  if (Ntable.clustering_nzbins != static_cast<int>(input_table.n_rows) ||
      redshift.clustering_zdist_table_nbin != Ntomo ||
      NULL == redshift.clustering_zdist_table) {
    cache_update = 1;
  }
  else
  {
    // same sizes: compare the z column and every density (fdiff)
    for (int i=0; i<Ntable.clustering_nzbins; i++) {
      double** tab = redshift.clustering_zdist_table;        // alias
      double* z_v = redshift.clustering_zdist_table[Ntomo];  // alias

      if (fdiff(z_v[i], input_table(i,0))) {
        cache_update = 1;
        break;
      }
      for (int k=0; k<Ntomo; k++) {
        if (fdiff(tab[k][i], input_table(i,k+1))) {
          cache_update = 1;
          goto jump;
        }
      }
    }
  }

  jump:

  if (1 == cache_update || 1 == force_cache_update_test)
  {
    set_redshift_grid_size(&Ntable.clustering_nzbins,
                           static_cast<int>(input_table.n_rows));
    redshift.clustering_zdist_table_nbin = Ntomo;
    const int nzbins = Ntable.clustering_nzbins;    // alias

    if (NULL != redshift.clustering_zdist_table) {
      free(redshift.clustering_zdist_table);
    }
    redshift.clustering_zdist_table = (double**) malloc2d(Ntomo + 1, nzbins);

    // Store the transpose of the file layout: one density row per bin,
    // the z row last.
    double** tab = redshift.clustering_zdist_table;        // alias
    double* z_v = redshift.clustering_zdist_table[Ntomo];  // alias

    for (int i=0; i<nzbins; i++) {
      z_v[i] = input_table(i,0);
      for (int k=0; k<Ntomo; k++) {
        tab[k][i] = input_table(i,k+1);
      }
    }

    set_midpoint_bounds(PHOTOZ_LENS);

    // READ THE N(Z) FILE ENDS ------------
    redshift.random_clustering = RandomNumber::get_instance().get();

    nz_lens_photoz(0.1, 0); // init static variables

    // The warm-up integrates the unshifted curve for the stretch pivot.
    for (int k=0; k<Ntomo; k++) {
      debug("{}: bin {} - {} = {}.", fname, k, "<z_l>", zmean(k));
    }
  } else if (fdiff2(prepared_grid, Ntable.random)) {
    // The histogram is unchanged. Warm its new sampling without
    // replacing the input or issuing a new sample key.
    (void) nz_lens_photoz(0.0, 0);
  }
  prepared_grid = Ntable.random;
  loaded_sample = redshift.random_clustering;

  // record the setup and the selection this install used
  seen_epoch = ntable_reset_epoch;
  reconstruction_cache = Ntable.photoz_histogram_akima;
  preparation_factor_cache = Ntable.photoz_histogram_akima_factor;
  interpolation_cache = Ntable.photoz_interpolation_type;
  zmid_cache = Ntable.photoz_zmid_convention;
  debug("{}: {}", fname, errends);
}

// ---------------------------------------------------------------------------
// Declare the source tomography: redshift.shear_nbin = Ntomo and
// redshift.shear_photoz = 4.
//
// Validation: 0 < Ntomo <= MAX_SIZE_ARRAYS, else critical() + exit(1).
//
// Parameters:
//   Ntomo - number of source tomographic bins
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void set_source_sample_size(const int Ntomo)
{
  static constexpr std::string_view fname = "set_source_sample_size"sv;
  if (!(Ntomo > 0) || Ntomo > MAX_SIZE_ARRAYS) [[unlikely]] {
    critical(unsupported_count, fname, "Ntomo", Ntomo,  MAX_SIZE_ARRAYS);
    exit(1);
  }
  // photo-z mode flag; no code in cosmolike_core reads it
  redshift.shear_photoz = 4;
  redshift.shear_nbin = Ntomo;
}

// ---------------------------------------------------------------------------
// Install the source n(z) table and derive the per-bin support (source
// twin of set_lens_sample).
//
// When the table changed (size or any entry, fdiff), the n(z) selection
// changed, or this is the first install of a setup (a new
// ntable_reset_epoch, as in set_lens_sample):
//   - rebuilds redshift.shear_zdist_table as (Ntomo + 1) x nzbins, with
//     the z grid in row Ntomo;
//   - sets shear_zdist_zall[RANGE_MIN] = max(z_0, 1e-5) and
//     shear_zdist_zall[RANGE_MAX] one grid spacing beyond the last z;
//   - scans each column for its support: entries above 0.999e-8 of the
//     column maximum, zmin = z of the first such entry (clamped to at
//     least 1.001e-5), zmax = z of the last.
//
// A column with no entry above the threshold is critical() + exit(1), and
// so is a bin-0 zmin below shear_zdist_zall[RANGE_MIN] or a last-bin zmax
// above shear_zdist_zall[RANGE_MAX].
//
// Cache invalidation:
// bumps redshift.random_shear first, then warms the static interpolant
// with nz_source_photoz(0.1, 0) and prints zmean_source(k) at debug
// level, so both see the sample just installed.
//
// Validation: redshift.shear_nbin already set and within MAX_SIZE_ARRAYS,
// and the table checks of validate_redshift_table, else critical() +
// exit(1).
//
// Parameters:
//   input_table - (nz x (Ntomo+1)) table: column 0 = z grid, column k+1 =
//                 n(z) of source bin k (read_nz_sample layout)
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void install_source_sample(const arma::Mat<double>& input_table)
{
  static constexpr std::string_view fname = "set_source_sample"sv;
  debug("{}: {}", fname, errbegins);

  const int Ntomo = redshift.shear_nbin;
  if (!(Ntomo > 0) || Ntomo > MAX_SIZE_ARRAYS) [[unlikely]] {
    critical(unsupported_count, fname, "Ntomo", Ntomo, MAX_SIZE_ARRAYS);
    exit(1);
  }
  validate_redshift_table(input_table, Ntomo, fname);

  // Equal input values still need reloading after a reconstruction or
  // file-convention switch: the stored bin bounds belong to the
  // selected curve, not just the file. Changing 3x to 5x narrows its
  // edges even when Akima remains enabled, and the Z_LOW/Z_MID reading
  // moves every histogram edge by half a cell.
  //
  // The first install of a setup always reloads (the statics as in
  // set_lens_sample).
  static uint64_t prepared_grid = 0;
  static uint64_t loaded_sample = 0;
  static uint64_t seen_epoch = 0;
  static int reconstruction_cache = -1;
  static int preparation_factor_cache = -1;
  static int interpolation_cache = -1;
  static int zmid_cache = -1;
  int cache_update = (seen_epoch != ntable_reset_epoch) ||
      fdiff2(loaded_sample, redshift.random_shear) ||
      (reconstruction_cache != Ntable.photoz_histogram_akima) ||
      (preparation_factor_cache != Ntable.photoz_histogram_akima_factor) ||
      (interpolation_cache != Ntable.photoz_interpolation_type) ||
      (zmid_cache != Ntable.photoz_zmid_convention);
  // a table saved with another bin count is not compared entry by entry
  if (Ntable.shear_nzbins != static_cast<int>(input_table.n_rows) ||
      redshift.shear_zdist_table_nbin != Ntomo ||
      NULL == redshift.shear_zdist_table) {
    cache_update = 1;
  }
  else
  {
    // same sizes: compare the z column and every density (fdiff)
    double** tab = redshift.shear_zdist_table;         // alias
    double* z_v  = redshift.shear_zdist_table[Ntomo];  // alias
    for (int i=0; i<Ntable.shear_nzbins; i++)  {
      if (fdiff(z_v[i], input_table(i,0))) {
        cache_update = 1;
        goto jump;
      }
      for (int k=0; k<Ntomo; k++) {
        if (fdiff(tab[k][i], input_table(i,k+1))) {
          cache_update = 1;
          goto jump;
        }
      }
    }
  }

  jump:

  if (1 == cache_update || 1 == force_cache_update_test)
  {
    set_redshift_grid_size(&Ntable.shear_nzbins,
                           static_cast<int>(input_table.n_rows));
    redshift.shear_zdist_table_nbin = Ntomo;
    const int nzbins = Ntable.shear_nzbins; // alias

    if (NULL != redshift.shear_zdist_table) {
      free(redshift.shear_zdist_table);
    }
    redshift.shear_zdist_table = (double**) malloc2d(Ntomo + 1, nzbins);

    // Store the transpose of the file layout: one density row per bin,
    // the z row last.
    double** tab = redshift.shear_zdist_table;        // alias
    double* z_v = redshift.shear_zdist_table[Ntomo];  // alias
    for (int i=0; i<nzbins; i++) {
      z_v[i] = input_table(i,0);
      for (int k=0; k<Ntomo; k++) {
        tab[k][i] = input_table(i,k+1);
      }
    }

    set_midpoint_bounds(PHOTOZ_SOURCE);

    // READ THE N(Z) FILE ENDS ------------
    // the bin supports must lie inside the table's redshift range
    if (redshift.shear_zdist_zall[RANGE_MAX] <
        redshift.shear_zdist_z[RANGE_MAX][Ntomo-1] ||
        redshift.shear_zdist_zall[RANGE_MIN] >
        redshift.shear_zdist_z[RANGE_MIN][0]) [[unlikely]] {
      critical("{}: {} = {}, {} = {}", fname, "zhisto_min",
          redshift.shear_zdist_zall[RANGE_MIN], "zhisto_max",
          redshift.shear_zdist_zall[RANGE_MAX]);
      critical("{}: {} = {}, {} = {}", fname, "shear_zdist_zmin[0]",
          redshift.shear_zdist_z[RANGE_MIN][0],
          "shear_zdist_zmax[redshift.shear_nbin-1]",
          redshift.shear_zdist_z[RANGE_MAX][Ntomo-1]);
      exit(1);
    }
    // bump the key before the warm-up, as set_lens_sample does: the
    // warm-up and the debug prints must see the sample just installed
    redshift.random_shear = RandomNumber::get_instance().get();
    nz_source_photoz(0.1, 0); // init static variables
    for (int k=0; k<Ntomo; k++) {
      debug("{}: bin {} - {} = {}.", fname, k, "<z_s>", zmean_source(k));
    }
  } else if (fdiff2(prepared_grid, Ntable.random)) {
    // The histogram is unchanged. Warm its new sampling without
    // replacing the input or issuing a new sample key.
    (void) nz_source_photoz(0.0, 0);
  }
  prepared_grid = Ntable.random;
  loaded_sample = redshift.random_shear;

  // record the setup and the selection this install used
  seen_epoch = ntable_reset_epoch;
  reconstruction_cache = Ntable.photoz_histogram_akima;
  preparation_factor_cache = Ntable.photoz_histogram_akima_factor;
  interpolation_cache = Ntable.photoz_interpolation_type;
  zmid_cache = Ntable.photoz_zmid_convention;
  debug("{}: {}", fname, errends);
}

// ---------------------------------------------------------------------------
// The three photo-z setters below write nuisance.photoz[sample][param][bin]
// (index names in structs.h):
//   - sample PHOTOZ_SOURCE = 0 (shear), PHOTOZ_LENS = 1 (clustering);
//   - param  PHOTOZ_SHIFT = 0 (shift dz), PHOTOZ_STRETCH = 1 (stretch,
//     lens only).
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Set the per-bin source photo-z shift
// nuisance.photoz[PHOTOZ_SOURCE][PHOTOZ_SHIFT][i] (nz_source_photoz
// evaluates n(z - shift)).
//
// Cache invalidation:
// bumps nuisance.random_photoz_shear when any value
// changed (fdiff), so the source-side kernels and C_ell caches recompute;
// unchanged input leaves the key alone.
//
// Validation: shear_nbin set and equal to the input size, finite
// entries, else critical() + exit(1).
//
// Parameters:
//   photoz_shift_s - per-bin source photo-z shifts (length shear_nbin)
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void set_nuisance_shear_photoz(const vector& photoz_shift_s)
{
  static constexpr std::string_view fname = "set_nuisance_shear_photoz"sv;
  debug("{}: {}", fname, errbegins);

  // Validation: one shift per declared source bin.
  if (0 == redshift.shear_nbin) [[unlikely]] {
    critical(unsupported_option, fname, "shear_Nbin", 0);
    exit(1);
  }
  if (redshift.shear_nbin !=
      static_cast<int>(photoz_shift_s.n_elem)) [[unlikely]] {
    critical(size_mismatch, fname, incompatible_size, photoz_shift_s.n_elem,
             redshift.shear_nbin);
    exit(1);
  }

  // Write the shifts that changed (fdiff); a non-finite shift aborts.
  int cache_update = 0;
  for (int i=0; i<redshift.shear_nbin; i++) {
    if (!std::isfinite(photoz_shift_s(i))) [[unlikely]] {
      critical(nonfinite_element, fname, i, missing_parameter_hint);
      exit(1);
    }
    if (fdiff(nuisance.photoz[PHOTOZ_SOURCE][PHOTOZ_SHIFT][i],
        photoz_shift_s(i))) {
      cache_update = 1;
      nuisance.photoz[PHOTOZ_SOURCE][PHOTOZ_SHIFT][i] = photoz_shift_s(i);
    }
  }

  // a new key only when a value changed: g_tomo and the shear spectra rebuild
  if (1 == cache_update || 1 == force_cache_update_test) {
    nuisance.random_photoz_shear = RandomNumber::get_instance().get();
  }
  debug("{}: {}", fname, errends);
}

// ---------------------------------------------------------------------------
// Set the per-bin lens photo-z shift
// nuisance.photoz[PHOTOZ_LENS][PHOTOZ_SHIFT][i] (nz_lens_photoz shifts z
// before the stretch transform).
//
// Cache invalidation:
// bumps nuisance.random_photoz_clustering when any
// value changed (fdiff); unchanged input leaves the key alone.
//
// Validation: clustering_nbin set and equal to the input size, finite
// entries, else critical() + exit(1).
//
// Parameters:
//   photoz_shift_l - per-bin lens photo-z shifts (length clustering_nbin)
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void set_nuisance_clustering_photoz(const vector& photoz_shift_l)
{
  static constexpr std::string_view fname = "set_nuisance_clustering_photoz"sv;
  debug("{}: {}", fname, errbegins);
  if (0 == redshift.clustering_nbin) [[unlikely]] {
    critical(unsupported_option, fname, "clustering_Nbin", 0);
    exit(1);
  }
  if (redshift.clustering_nbin !=
      static_cast<int>(photoz_shift_l.n_elem)) [[unlikely]] {
    critical(size_mismatch, fname, incompatible_size, photoz_shift_l.n_elem,
             redshift.clustering_nbin);
    exit(1);
  }

  int cache_update = 0;
  for (int i=0; i<redshift.clustering_nbin; i++) {
    if (!std::isfinite(photoz_shift_l(i))) [[unlikely]] {
      critical(nonfinite_element, fname, i, missing_parameter_hint);
      exit(1);
    }
    if (fdiff(nuisance.photoz[PHOTOZ_LENS][PHOTOZ_SHIFT][i],
        photoz_shift_l(i))) {
      cache_update = 1;
      nuisance.photoz[PHOTOZ_LENS][PHOTOZ_SHIFT][i] = photoz_shift_l(i);
    }
  }
  if (1 == cache_update || 1 == force_cache_update_test) {
    nuisance.random_photoz_clustering = RandomNumber::get_instance().get();
  }
  debug("{}: {}", fname, errends);
}

// ---------------------------------------------------------------------------
// Set the per-bin lens photo-z stretch
// nuisance.photoz[PHOTOZ_LENS][PHOTOZ_STRETCH][i] (nz_lens_photoz
// rescales z around the fiducial bin mean
// redshift.clustering_zdist_z[ZDIST_MEAN] by 1/stretch).
//
// Cache invalidation:
// bumps nuisance.random_photoz_clustering when any
// value changed (fdiff); unchanged input leaves the key alone.
//
// Validation:
//   - clustering_nbin set and equal to the input size, else critical()
//     + exit(1);
//   - every width finite and positive, checked for the whole array
//     before any width changes.
//
// A bad width (for example a draw from the tail of a Gaussian prior)
// throws std::invalid_argument, which pybind11 maps to a Python
// ValueError. The sampler can reject the proposal without ending the
// process, and the previous widths and cache key stay in place.
//
// Parameters:
//   photoz_stretch_l - stretch factors in lens-bin order
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void set_nuisance_clustering_photoz_stretch(const vector& photoz_stretch_l)
{
  static constexpr std::string_view fname =
      "set_nuisance_clustering_photoz_stretch"sv;
  debug("{}: {}", fname, errbegins);

  if (0 == redshift.clustering_nbin) [[unlikely]] {
    critical(unsupported_option, fname, "clustering_Nbin", 0);
    exit(1);
  }
  if (redshift.clustering_nbin !=
      static_cast<int>(photoz_stretch_l.n_elem)) [[unlikely]] {
    critical(size_mismatch, fname, incompatible_size, photoz_stretch_l.n_elem,
             redshift.clustering_nbin);
    exit(1);
  }

  // Validate all bins before writing any of them. Otherwise a rejected
  // later bin could leave new widths under the previous cache key.
  for (int i=0; i<redshift.clustering_nbin; i++) {
    if (!(photoz_stretch_l(i) > 0.0) ||
        !std::isfinite(photoz_stretch_l(i))) [[unlikely]] {
      throw std::invalid_argument(fmt::format(
          "{}: lens stretch in bin {} must be finite and positive", fname, i));
    }
  }

  int cache_update = 0;
  for (int i=0; i<redshift.clustering_nbin; i++) {
    if (fdiff(nuisance.photoz[PHOTOZ_LENS][PHOTOZ_STRETCH][i],
        photoz_stretch_l(i))) {
      cache_update = 1;
      nuisance.photoz[PHOTOZ_LENS][PHOTOZ_STRETCH][i] = photoz_stretch_l(i);
    }
  }
  if (1 == cache_update || 1 == force_cache_update_test) {
    nuisance.random_photoz_clustering = RandomNumber::get_instance().get();
  }
  debug("{}: Ends", "set_nuisance_clustering_photoz_stretch");
}

// ---------------------------------------------------------------------------
// The size of the scale-factor grid of the lensing-efficiency tables,
// Ntable.N_a, from its unboosted value n_a_base, the accuracy boost
// passed in and Ntable.N_a_refinement.
//
// apply_redshift_spline_accuracy_boost and
// init_lensing_efficiency_refinement both call it, so the local
// refinement may precede or follow the global boost and the same rule
// holds whichever runs last. The first call after reset_Ntable_struct
// (either caller) finds a new ntable_reset_epoch and captures
// n_a_base = Ntable.N_a before any scaling.
//
// The grid is endpoint-inclusive, so N_a - 1 counts its intervals. The
// boost multiplies them by m, a power of two up to 16; the refinement r
// multiplies them once more. Both keep the nodes of every coarser grid,
// and r = 1 gives the sizes of the accuracy boost alone.
//
// A boost at or below 1 keeps std::ceil(baseline * boost) nodes, and so
// std::ceil(baseline * boost) - 1 intervals, before r multiplies them.
//
// Validation: every node count in [4, INT_MAX] (checked_grid_nodes),
// else critical() + exit(1).
// ---------------------------------------------------------------------------
static void set_n_a(const double accuracy_boost)
{
  static uint64_t seen_epoch = 0;
  static int n_a_base = 0;
  if (seen_epoch != ntable_reset_epoch) {
    n_a_base = Ntable.N_a;
    seen_epoch = ntable_reset_epoch;
  }
  if (accuracy_boost > 1.0) {
    const int m = static_cast<int>(
      std::fmin(std::pow(2.0, std::ceil(std::log2(accuracy_boost))), 16.0));
    Ntable.N_a = checked_grid_nodes(
        (n_a_base - 1.0)*m*Ntable.N_a_refinement + 1.0, 4);
  }
  else {
    const int n = checked_grid_nodes(n_a_base*accuracy_boost, 4);
    Ntable.N_a = checked_grid_nodes(
        (n - 1.0)*Ntable.N_a_refinement + 1.0, 4);
  }
}

// ---------------------------------------------------------------------------
// Refine the scale-factor grid of the lensing-efficiency tables on top of
// the accuracy boost: N_a - 1 = (baseline - 1) * m * refinement, with m
// the boost rounded up to a power of two (the rule at set_n_a; 256
// nodes = the baseline). The yaml key lensing_efficiency_refinement.
//
// Why a separate knob: g_tomo and its relatives (redshift_spline.c)
// tabulate the lensing efficiencies on this grid and are read by linear
// interpolation. A test of that grid alone keeps every other table at
// accuracyboost 1. The same N_a also sizes the halo-model tables of
// scale factor (halo_model/halo.c, the sigma^2 field of cosmo3D.c).
//
// Order: this setter may run before or after the global boost. It
// rebuilds N_a with the boost in Ntable.accuracy_boost, the value the
// last apply_nonlimber_accuracy_boost stored (1 after
// reset_Ntable_struct).
//
// Cache invalidation:
// bumps Ntable.random.
//
// Validation: 1 <= refinement <= 16, else critical() + exit(1).
//
// Parameters:
//   refinement - integer multiplier of the N_a - 1 intervals
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void init_lensing_efficiency_refinement(const int refinement)
{
  static constexpr std::string_view fname =
      "init_lensing_efficiency_refinement"sv;
  debug("{}: {}", fname, errbegins);
  if (refinement < 1 || refinement > 16) {
    critical("{}: refinement = {} must be an integer in [1, 16]",
             fname, refinement);
    exit(1);
  }
  Ntable.N_a_refinement = refinement;
  set_n_a(Ntable.accuracy_boost);
  debug("{}: N_a = {}", fname, Ntable.N_a);
  Ntable.random = RandomNumber::get_instance().get(); // update cache
  debug("{}: {}", fname, errends);
  return;
}

// ---------------------------------------------------------------------------
// Scale the lensing-efficiency and redshift sampling grids.
//
// Writes Ntable.N_a through set_n_a (the intervals multiplied by the boost
// rounded up to a power of two, at most 16, then by N_a_refinement) and
// Ntable.nz_fine_sampling_factor = ceil(baseline * boost), which sizes the
// uniform fine grids of nz_source_photoz and nz_lens_photoz.
//
// Side effects: passes the boost to set_n_a, which captures n_a_base at
// its first call of a setup, and captures nz_fine_base here at the first
// call after reset_Ntable_struct advances ntable_reset_epoch.
//
// Cache invalidation:
// none here. The project's init_accuracy_boost binding updates
// Ntable.random once all grids are set.
//
// Validation: accuracy_boost finite and > 0; N_a in [4, INT_MAX] and the
// fine-sampling factor in [1, INT_MAX]; else critical() + exit(1).
//
// Parameters:
//   accuracy_boost - positive multiplier (checked here and by
//                    validate_accuracy_boost)
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void apply_redshift_spline_accuracy_boost(const double accuracy_boost)
{
  if (!std::isfinite(accuracy_boost) || accuracy_boost <= 0.0) {
    critical("Invalid accuracy boost {}", accuracy_boost);
    exit(1);
  }

  set_n_a(accuracy_boost);

  // the fine-sampling factor of this setup, captured once before scaling
  static uint64_t seen_epoch = 0;
  static int nz_fine_base = 0;
  if (seen_epoch != ntable_reset_epoch) {
    nz_fine_base = Ntable.nz_fine_sampling_factor;
    seen_epoch = ntable_reset_epoch;
  }
  Ntable.nz_fine_sampling_factor =
      checked_grid_nodes(nz_fine_base*accuracy_boost, 1);
}

} // namespace cosmolike_interface
