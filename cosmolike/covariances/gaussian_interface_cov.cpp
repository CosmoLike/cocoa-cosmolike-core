#include "dimensions_cov.hpp"
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <pybind11/numpy.h>
#include <spdlog/spdlog.h>
#include <vector>
#include "gaussian_interface_cov.hpp"
#include "cosmolike/basics.h"
#include "cosmolike/cosmo3D.h"
#include "cosmolike/halo_model/halo.h"
#include "cosmolike/structs.h"
#include "gaussian_cov.h"
#include "nongaussian_cov.h"
#include "spectra_cov.h"

// Abort on invalid input like the data-vector layer: print through
// the shared logger, then end the process for invalid physical inputs.
using spdlog::critical;
using std::exit;
namespace py = pybind11;

namespace cosmolike_interface {

// ---------------------------------------------------------------------------
// Production bindings to the individual covariance components.
//
// NumPy owns all arrays. A C-contiguous (C-order) array stores each row
// as one unbroken block of adjacent elements, so the C components can
// read its rows in place. The small pointer vectors below hold only the
// row addresses; they copy no data.
//
// Inputs are borrowed: C reads the caller's NumPy memory directly, without
// a copy, and never writes to it.
//
// original_array_cov<T> checks dtype and C order before the typed
// borrow; storage_cov rejects masked or unaligned arrays. Binding
// noconvert() prevents an implicit copy or dtype conversion.
//
// Each output is a cov_array allocated in its binding and owned by Python
// once returned.
//
// Units are the core ones: distances in c/H0, wavenumbers in (c/H0)^-1,
// power in (c/H0)^3, angles in radians and areas in steradians.
//
// Threads: these conversions open no OpenMP region and call no BLAS
// routine. Each C component distributes its own loop over the OpenMP
// team. No Gaussian array conversion changes the survey state.
// ---------------------------------------------------------------------------

// Storage rule of every borrowed array: memory aligned for its element
// type, in an ordinary NumPy array.
//
// - A typed read through a misaligned pointer is undefined behavior in
//   C, even when the array is contiguous.
// - A masked array passes the dtype and layout tests of noconvert(), but
//   C would read the hidden values under its mask.
void storage_cov(
    const py::array& values, // NumPy input array
    const char* name         // name for error messages
  )
{
  if (!(values.flags() & py::detail::npy_api::NPY_ARRAY_ALIGNED_)) {
    critical(
        "{}: {} must be an aligned, ordinary NumPy array", "storage_cov", name);
    exit(1);
  }
  const py::object masked_array =
      py::module_::import("numpy.ma").attr("MaskedArray");
  if (py::isinstance(values, masked_array)) {
    critical(
        "{}: {} must be an aligned, ordinary NumPy array", "storage_cov", name);
    exit(1);
  }
}

// Reject NaN and infinity anywhere in an array. C arithmetic would carry
// them silently into every covariance entry that reads the value. The
// storage rule runs first, so the scan itself reads aligned memory.
void finite_cov(
    const cov_array& values, // input values to check
    const char* name         // name for error messages
  )
{
  storage_cov(values, name);
  // size() multiplies the array dimensions; do it once before the scan.
  const py::ssize_t count = values.size(); // number of elements to check
  const double* data = values.data(); // borrowed contiguous array storage

  for (py::ssize_t index=0; index<count; index++) {
    if (!std::isfinite(data[index])) {
      critical("{}: {} must be finite", "finite_cov", name);
      exit(1);
    }
  }
}

// A nonempty, finite 1D input.
void vector_cov(
    const cov_array& values, // input vector to check
    const char* name         // name for error messages
  )
{
  if (1 != values.ndim()
      || values.size() < 1) {
    critical("{}: {} must be a nonempty 1D array", "vector_cov", name);
    exit(1);
  }
  finite_cov(values, name);
}

// A finite 2D input with at least one row and one column.
void matrix_cov(
    const cov_array& values, // input matrix to check
    const char* name         // name for error messages
  )
{
  if (2 != values.ndim()
      || values.shape(0) < 1
      || values.shape(1) < 1) {
    critical("{}: {} must be a nonempty 2D array", "matrix_cov", name);
    exit(1);
  }
  finite_cov(values, name);
}

// Collect the address of each row of a C-contiguous 2D array for C
// routines that take row pointers (const double* const*). The first
// const protects each value; the second protects each row address.
//
// std::vector is a heap array that frees itself when its owner leaves
// scope. Here it owns only the addresses; values stay in NumPy, which
// outlives the synchronous C call.
//
// values.data(row, 0) is the address of element [row,0] in NumPy's
// buffer; pybind11 first checks the indices against the shape.
//
// output_rows_cov does the same for an output through mutable_data, which
// also requires a writeable array.
std::vector<const double*> input_rows_cov(const cov_array& values)
{
  std::vector<const double*> rows(values.shape(0));
  for (py::ssize_t row=0; row<values.shape(0); row++) {
    rows[row] = values.data(row, 0);
  }
  return rows;
}

std::vector<double*> output_rows_cov(cov_array& values)
{
  std::vector<double*> rows(values.shape(0));
  for (py::ssize_t row=0; row<values.shape(0); row++) {
    rows[row] = values.mutable_data(row, 0);
  }
  return rows;
}

// The C kernels accept only these Gauss-Legendre sizes (GSL stores the
// rules through 1024 nodes and generates 2048-8192 when the descriptor
// is allocated), so reject the rest before calling them.
void quadrature_cov(const int nquad)
{
  require_quadrature_cov(nquad, "quadrature_cov");
}

// Angular-bin edges in radians: at least two finite values, inside
// [0,pi] (the possible separations on the sphere), strictly increasing.
static void angles_cov(const cov_array& edges)
{
  vector_cov(edges, "edges_rad");
  require_angle_edges_cov(edges.data(), edges.size());
}

// Supply the same GSL Gauss-Legendre rule to Python-prepared integrals as to
// the C radial, mass and angular kernels. Row 0 contains nodes on [-1,1];
// row 1 contains positive weights for integration over that interval.
// The supported sizes all have at least 64 nodes.
//
// Python maps these onto its physical panels without generating another
// rule. On a panel [lo,hi] each node x and weight w become
//
//   x -> (lo+hi)/2 + (hi-lo)/2 x,   w -> w (hi-lo)/2.
//
// NumPy owns the output [2,nquad], so releasing GSL's descriptor cannot
// invalidate the returned data. Only nquad is validated; the GSL calls
// are serial and read no cosmology state.
static cov_array covariance_integration_rule(
    const int nquad // supported GSL rule size
  )
{
  quadrature_cov(nquad);
  cov_array output({2, nquad});
  gsl_integration_glfixed_table* rule = malloc_gslint_glfixed(nquad);

  // Copy each node and its matching weight before releasing the rule.
  for (int node=0; node<nquad; node++) {
    gsl_integration_glfixed_point(-1.0, 1.0, node,
        output.mutable_data(0, node), output.mutable_data(1, node), rule);
  }

  gsl_integration_glfixed_table_free(rule);
  return output;
}

// ---------------------------------------------------------------------------
// Project supplied rows through a shared weighted sum.
//
// Every output entry is
//
//   output[i,j] = sum_node left[i,node] weight[node] right[j,node].
//
// For Gaussian covariance the nodes are multipoles. For the super-sample
// covariance (SSC) of densities they can instead be radial shells; using
// the same responses on both sides and positive weights then preserves a
// nonnegative variance.
//
// The caller can request a rectangular matrix subblock without changing
// the summation order.
//
// Arrays: left[nleft,nnode], right[nright,nnode] and weight[nnode] in,
// output[nleft,nright] out, in the product of the three inputs' units.
//
// Validation: both matrices and the weights are finite and nonempty, and
// share the node count.
//
// gaussian_project_cov forms weighted left rows in one multipole tile
// of scratch (allocated here, discarded at return), then one ordered dot
// product per entry. All parallel work remains in C: a standalone call
// distributes output tiles over the OpenMP team. No core table is read.
// ---------------------------------------------------------------------------
static cov_array covariance_project(
    const py::object& raw_left,   // [nleft,nnode], left response/operator rows
    const py::object& raw_right,  // [nright,nnode], right rows
    const py::object& raw_weight  // [nnode], common integration weights
  )
{
  const auto left = original_array_cov<double>(raw_left);
  const auto right = original_array_cov<double>(raw_right);
  const auto weight = original_array_cov<double>(raw_weight);
  storage_cov(left, "left");
  storage_cov(right, "right");
  storage_cov(weight, "weight");

  matrix_cov(left, "left");
  matrix_cov(right, "right");
  vector_cov(weight, "weight");
  if (left.shape(1) != weight.size()
      || right.shape(1) != weight.size()) {
    critical("{}: left/right columns must match weight length",
      "covariance_project");
    exit(1);
  }

  const int nleft = checked_count_cov(left.shape(0), "left rows");
  const int nright = checked_count_cov(right.shape(0), "right rows");
  const int nnode = checked_count_cov(weight.size(), "weight");
  // std::min needs a common type for the array count and tile constant.
  const auto width = std::min<py::ssize_t>(
      weight.size(), GAUSSIAN_PROJECT_ELL_TILE_COV);
  cov_array scratch({left.shape(0), width});
  cov_array output({left.shape(0), right.shape(0)});
  std::vector<const double*> left_rows = input_rows_cov(left);
  std::vector<const double*> right_rows = input_rows_cov(right);
  std::vector<double*> scratch_rows = output_rows_cov(scratch);
  std::vector<double*> output_rows = output_rows_cov(output);

  gaussian_project_cov(nleft, nright, nnode,
      left_rows.data(), right_rows.data(), weight.data(),
      scratch_rows.data(), output_rows.data());
  return output;
}

// ---------------------------------------------------------------------------
// Gaussian covariance of two spectra C_AB and C_CD at each integer ell.
//
// The four rows are the AC, BD, AD and BC pairings of an AB-by-CD block.
// Noise is supplied separately so real-space calculations can replace the
// pure noise product by the analytic number of available galaxy pairs.
// For ell = ell_min, ..., ell_min+nell-1 the output is
//
//   G(ell) = [(C_AC+N_AC)(C_BD+N_BD) + (C_AD+N_AD)(C_BC+N_BC)]
//            / [(2 ell+1) fsky],
//
// where fsky is the observed fraction of the sky. The pure noise products
// N*N are omitted unless include_noise_noise.
//
// Arrays:
//   cross_spectra[4,nell]  signal spectra of the AC, BD, AD, BC pairings
//   cross_noise[4]         white noise 1/n or sigma_component^2/n, with n
//                          per steradian and sigma_component the shape
//                          dispersion per ellipticity component; zero
//                          unless the two catalogs coincide
//   output[nell]           G(ell)
//
// Validation: finite inputs, four rows, nonnegative noise, ell_min >= 0
// and 0 < fsky <= 1. gaussian_wick_cov distributes the multipoles over
// the OpenMP team; it reads no global state.
// ---------------------------------------------------------------------------
static cov_array covariance_gaussian_wick(
    const py::object& raw_cross_spectra, // [4,nell], signal only
    const py::object& raw_cross_noise,   // [4], matching white-noise powers
    const int ell_min,              // first consecutive integer multipole
    const double fsky,              // survey area / (4*pi)
    const bool include_noise_noise  // retain the pure noise product
  )
{
  const auto cross_spectra = original_array_cov<double>(raw_cross_spectra);
  const auto cross_noise = original_array_cov<double>(raw_cross_noise);
  storage_cov(cross_spectra, "cross_spectra");
  storage_cov(cross_noise, "cross_noise");

  // White-noise powers cannot be negative. The loop reads at most the
  // four pairings; the length test below refuses any other length.
  vector_cov(cross_noise, "cross_noise");
  for (size_t index=0; index<4 && index<cross_noise.size(); index++) {
    if (cross_noise.data()[index] < 0.0) {
      critical(
          "{}: cross_noise must be nonnegative", "covariance_gaussian_wick");
      exit(1);
    }
  }
  matrix_cov(cross_spectra, "cross_spectra");
  vector_cov(cross_noise, "cross_noise");
  if (4 != cross_spectra.shape(0)
      || 4 != cross_noise.size()
      || ell_min < 0
      || !std::isfinite(fsky)
      || fsky <= 0.0
      || fsky > 1.0) {
    critical("{}: need four pairings, ell_min>=0 and 0<fsky<=1",
      "covariance_gaussian_wick");
    exit(1);
  }

  const int nell = checked_count_cov(cross_spectra.shape(1), "nell");
  std::vector<const double*> rows = input_rows_cov(cross_spectra);
  cov_array output(cross_spectra.shape(1));
  gaussian_wick_cov(ell_min, nell, fsky, rows.data(),
      cross_noise.data(), include_noise_noise, output.mutable_data());
  return output;
}

// ---------------------------------------------------------------------------
// Full-sky operators K[probe,bin,ell] that turn a harmonic spectrum into
// an angular-bin average:
//
//   X_bin = sum_ell K[probe,bin,ell] C_ell.
//
// Probes 0..3 are xi+ and xi- (shear-shear), gamma_t (galaxy-shear) and
// w (galaxy-galaxy). Each row already holds the (2 ell+1)/(4 pi) factor
// and the area average over its bin.
//
// The output [4,nbin,ell_max+1] is dimensionless and covers
// ell = 0..ell_max; spin rows are zero below ell = 2.
//
// The shear rows act on unit-normalized observed-shear spectra;
// covariances/gaussian_cov.c gives the factor that converts each source
// leg of a core-convention spectrum.
//
// All four estimator operators are built together. The flattened C row
// order is probe*nbin+bin; the return reshapes it without copying the
// owned data.
//
// Validation: edges_rad[nbin+1] finite and strictly increasing inside
// [0,pi]; a supported nquad; 2 <= ell_max < INT_MAX, so that the row
// length ell_max+1 fits an int. realspace_operator_cov gives
// each OpenMP worker one (probe,bin) row; it reads no cosmology, so the
// result can be kept across cosmologies.
// ---------------------------------------------------------------------------
static cov_array covariance_realspace_operator(
    const py::object& raw_edges_rad, // angular-bin boundaries in radians
    const int ell_max,          // last integer multipole, inclusive
    const int nquad             // integration nodes per angular bin
  )
{
  const auto edges_rad = original_array_cov<double>(raw_edges_rad);
  storage_cov(edges_rad, "edges_rad");

  angles_cov(edges_rad);
  quadrature_cov(nquad);
  if (ell_max < 2 || ell_max == INT_MAX) {
    critical("{}: ell_max must be at least 2",
      "covariance_realspace_operator");
    exit(1);
  }
  const int nbin = checked_count_cov(edges_rad.size()-1, "angular bins");
  const int nrow = checked_count_cov(std::uint64_t(4)*nbin, "operator rows");
  cov_array output({(py::ssize_t) nrow, (py::ssize_t) ell_max+1});
  std::vector<double*> rows = output_rows_cov(output);
  realspace_operator_cov(nbin, edges_rad.data(), ell_max, nquad, rows.data());
  output.resize({(py::ssize_t) 4, (py::ssize_t) nbin, (py::ssize_t) ell_max+1});
  return output;
}

// ---------------------------------------------------------------------------
// Mode-weighted Fourier band operators on a consecutive integer ell grid.
//
// Each ell carries 2 ell+1 independent modes, so a band average weights
// it by (2 ell+1)/N_band, where N_band = sum over the band of (2 ell+1).
//
// Arrays: first[nband] and last[nband] are int32 inclusive absolute
// multipoles; the output [nband,nell] is dimensionless, with column j at
// ell_min+j and zeros outside each band.
//
// Validation: equal nonempty 1D bounds, ell_min >= 0, nell >= 1 and every
// band inside the grid. bandpower_operator_cov gives each OpenMP worker
// one band; no cosmology state is read.
// ---------------------------------------------------------------------------
static cov_array covariance_bandpower_operator(
    const py::object& raw_first, // inclusive lower multipole of each band
    const py::object& raw_last,  // inclusive upper multipole
    const int ell_min,          // first multipole of the shared output grid
    const int nell             // number of consecutive output multipoles
  )
{
  const auto first = original_array_cov<int>(raw_first);
  const auto last = original_array_cov<int>(raw_last);
  storage_cov(first, "first");
  storage_cov(last, "last");
  if (1 != first.ndim()
      || 1 != last.ndim()
      || first.size() < 1
      || first.size() != last.size()
      || ell_min < 0
      || nell < 1) {
    critical("{}: need equal 1D band bounds and a valid ell grid",
      "covariance_bandpower_operator");
    exit(1);
  }

  // Each band must be nonempty and lie on the supplied grid, whose last
  // multipole is ell_min+nell-1; the C routine would stop otherwise. The
  // sum ell_min+nell is formed in long long, so it cannot overflow int.
  for (py::ssize_t band=0; band<first.size(); band++) {
    if (first.data()[band] < ell_min
        || last.data()[band] < first.data()[band]
        || last.data()[band] >= (static_cast<long long>(ell_min)+nell)) {
      critical("{}: band bounds must lie inside the ell grid",
        "covariance_bandpower_operator");
      exit(1);
    }
  }

  const int nband = checked_count_cov(first.size(), "bands");
  cov_array output({(py::ssize_t) nband, (py::ssize_t) nell});
  std::vector<double*> rows = output_rows_cov(output);
  bandpower_operator_cov(nband, ell_min, nell, first.data(),
      last.data(), rows.data());
  return output;
}

// ---------------------------------------------------------------------------
// Pure shot/shape-noise covariance of two estimators in one angular bin.
//
// For w_AB and w_CD the noise pairings give
//
//   (delta_AC delta_BD + delta_AD delta_BC) N_A N_B / pair_area,
//
// where delta_AC is 1 when A and C are the same catalog and 0 otherwise,
// and N = 1/n or sigma_component^2/n, with n per steradian.
//
// - gamma_t with gamma_t keeps only the direct pairing delta_AC delta_BD;
// - xi+ with xi+, or xi- with xi-, doubles the w expression;
// - different estimators, including xi+ with xi-, give zero.
//
// Inputs: two probe IDs (0 xi+, 1 xi-, 2 gamma_t, 3 w), fields[4] int32
// catalog IDs A,B,C,D (one unique ID per catalog across lenses and
// sources), noise_ab[2] = N_A, N_B, and the ordered-pair area in sr^2.
//
// Validation: probe IDs in 0..3, four nonnegative IDs, two finite
// nonnegative noise powers, finite positive pair area. The scalar result
// comes from gaussian_noise_pair_cov; there is no threading or state.
// ---------------------------------------------------------------------------
static double covariance_noise_pair(
    const int probe_left,       // xi+, xi-, gamma_t, w: 0,1,2,3
    const int probe_right,      // right estimator in the same convention
    const py::object& raw_fields,// [4], A,B,C,D global catalog indices
    const py::object& raw_noise_ab,  // [2], powers of catalogs A and B
    const double pair_area_sr2 // ordered-pair area within the angular bin
  )
{
  const auto fields = original_array_cov<int>(raw_fields);
  const auto noise_ab = original_array_cov<double>(raw_noise_ab);
  storage_cov(fields, "fields");
  vector_cov(noise_ab, "noise_ab");
  if (1 != fields.ndim()
      || 4 != fields.size()
      || 2 != noise_ab.size()
      || probe_left < 0
      || probe_left > 3
      || probe_right < 0
      || probe_right > 3
      || !std::isfinite(pair_area_sr2)
      || pair_area_sr2 <= 0.0) {
    critical("{}: invalid estimator, catalog or pair-area input",
      "covariance_noise_pair");
    exit(1);
  }

  // Catalog IDs only test equality (the delta factors above), so any
  // nonnegative label works; noise powers are variances.
  for (int index=0; index<4; index++) {
    if (fields.data()[index] < 0) {
      critical("{}: catalog indices must be nonnegative",
        "covariance_noise_pair");
      exit(1);
    }
  }
  if (noise_ab.data()[0] < 0.0
      || noise_ab.data()[1] < 0.0) {
    critical("{}: noise powers must be nonnegative", "covariance_noise_pair");
    exit(1);
  }

  return gaussian_noise_pair_cov((probe_cov) probe_left,
      (probe_cov) probe_right, fields.data(), noise_ab.data(), pair_area_sr2);
}


// A raw mask power is nonnegative and keeps C0=area^2/(4*pi). Checking
// that convention here prevents interpreting a normalized mask as raw.
void raw_mask_cov(
    const cov_array& mask, // raw mask spectrum
    const double area      // footprint area [sr]
  )
{
  vector_cov(mask, "mask_cl");
  require_raw_mask_cov(mask.data(), mask.size(), area);
}

// ---------------------------------------------------------------------------
// Ordered-pair angular area of a common footprint in each angular bin.
//
// Two unclustered positions inside the mask W, separated by an angle in
// the bin, give n_A n_B A_pair expected ordered pairs. With the raw mask
// power C_L^W and the scalar-bin operator K[bin,L] of w (including its
// (2L+1)/(4 pi) factor and bin average), mask_pair_area_cov evaluates
//
//   A_pair  = 8 pi^2 Delta_x sum_L C_L^W K[bin,L],
//   Delta_x = cos(theta_low) - cos(theta_high).
//
// The result feeds the pure noise term of covariance_noise_pair.
//
// Arrays: edges_rad[nbin+1] in radians, mask_cl[nmask] raw C_L^W from
// L=0, scalar_kernel[nbin,nmask]; output [nbin] in sr^2.
//
// Validation: edges, raw-mask convention and shapes. C stops the process
// if a reconstructed area is not positive (check the footprint and its
// band limit). Each OpenMP worker owns two bins.
// ---------------------------------------------------------------------------
static cov_array covariance_mask_pair_area(
    const py::object& raw_edges_rad,    // angular-bin edges in radians
    const py::object& raw_mask_cl,      // raw footprint spectrum, L=0 onward
    const double area_sr,          // footprint area
    const py::object& raw_scalar_kernel// [nbin,nmask], bin-averaged w operator
  )
{
  const auto edges_rad = original_array_cov<double>(raw_edges_rad);
  const auto mask_cl = original_array_cov<double>(raw_mask_cl);
  const auto scalar_kernel = original_array_cov<double>(raw_scalar_kernel);
  storage_cov(edges_rad, "edges_rad");
  storage_cov(mask_cl, "mask_cl");
  storage_cov(scalar_kernel, "scalar_kernel");

  angles_cov(edges_rad);
  raw_mask_cov(mask_cl, area_sr);
  matrix_cov(scalar_kernel, "scalar_kernel");
  if (scalar_kernel.shape(0) != edges_rad.size()-1
      || scalar_kernel.shape(1) != mask_cl.size()) {
    critical("{}: scalar_kernel must have shape [nbin,nmask]",
      "covariance_mask_pair_area");
    exit(1);
  }

  const int nbin = checked_count_cov(edges_rad.size()-1, "angular bins");
  const int nmask = checked_count_cov(mask_cl.size(), "mask_cl");
  cov_array output(edges_rad.size()-1);
  std::vector<const double*> rows = input_rows_cov(scalar_kernel);
  mask_pair_area_cov(nbin, nmask, area_sr,
      edges_rad.data(), mask_cl.data(), rows.data(), output.mutable_data());
  return output;
}


void bind_production_gaussian_cov(py::module_& module)
{
  module.def("covariance_integration_rule", &covariance_integration_rule,
      "GSL Gauss-Legendre nodes and weights [2,nquad] on [-1,1]. "
      "Supported ladder sizes only (stored through 1024 nodes, generated "
      "above); see covariance_accuracy_profile.",
      py::arg("nquad"));

  module.def("covariance_mask_pair_area", &covariance_mask_pair_area,
      "Ordered-pair area [nbin] in sr^2 from a raw mask and bin kernel.",
      py::arg("edges_rad").noconvert(), py::arg("mask_cl").noconvert(),
      py::arg("area_sr"), py::arg("scalar_kernel").noconvert());

  module.def("covariance_project", &covariance_project,
      "Contract rows through common weights into a new [nleft,nright] array.",
      py::arg("left").noconvert(), py::arg("right").noconvert(),
      py::arg("weight").noconvert());

  module.def("covariance_gaussian_wick", &covariance_gaussian_wick,
      "Gaussian AB,CD covariance from AC,BD,AD,BC rows on consecutive ell.",
      py::arg("cross_spectra").noconvert(), py::arg("cross_noise").noconvert(),
      py::arg("ell_min"), py::arg("fsky"),
      py::arg("include_noise_noise") = false);

  module.def("covariance_realspace_operator", &covariance_realspace_operator,
      "Return [4,nbin,ell_max+1] full-sky xi+,xi-,gamma_t,w operators.",
      py::arg("edges_rad").noconvert(), py::arg("ell_max"), py::arg("nquad"));

  module.def("covariance_bandpower_operator", &covariance_bandpower_operator,
      "Return normalized integer-mode weights [nband,nell]; bounds inclusive.",
      py::arg("first").noconvert(), py::arg("last").noconvert(),
      py::arg("ell_min"), py::arg("nell"));

  module.def("covariance_noise_pair", &covariance_noise_pair,
      "Pure real-space count/shape noise for one angular-bin pair area.",
      py::arg("probe_left"), py::arg("probe_right"),
      py::arg("fields").noconvert(), py::arg("noise_ab").noconvert(),
      py::arg("pair_area_sr2"));
}

// The bindings below check original array objects before borrowing
// their C-contiguous float64 or int32 storage; C reads it in place.
//
// Each returned matrix is a NumPy array allocated here and owned by Python.

// ---------------------------------------------------------------------------
// Assemble a Gaussian matrix from supplied field spectra and bin operators.
//
// For Gaussian fields, Wick's theorem writes a four-field average as a
// sum over products of two-field averages. An observable AB therefore
// fluctuates with CD through the Wick pairings AC*BD and AD*BC.
//
// Each pairing needs the internal crossed field spectrum, including pairs
// absent from the observable list. The input therefore contains the
// complete field matrix at every consecutive integer multipole.
//
// Real-space white noise has an infinite multipole tail. The harmonic sum
// keeps signal and mixed noise, while the exact pair-area expression adds
// pure noise. Fourier bandpowers instead retain noise in the harmonic sum.
//
// The C primitives perform both calculations, including their SIMD
// contractions (SIMDe, a portable library of vector instructions that
// apply one operation to several numbers at once).
//
// The shared C assembler distributes observable blocks across OpenMP
// workers; each worker retains the same ordered ell sums.
//
// This boundary validates the inputs once and transposes the spectra once
// into contiguous field-pair rows. gaussian_matrix_cov then allocates its
// scratch once per worker.
//
// NumPy owns the returned matrix, so later calls or cosmology changes
// cannot alter it. No cosmology or likelihood state is read or changed in
// this calculation.
//
// ARRAYS CROSSING THE BOUNDARY
//   spectra[nell,nfield,nfield]  dimensionless signal C_AB at
//                                ell_min..ell_min+nell-1, shear
//                                convention below
//   noise[nfield]                white noise 1/n or sigma_component^2/n,
//                                n per steradian; nonnegative
//   rows[nobs,3] or [nobs,2]     int32 (probe,A,B) in real space, (A,B)
//                                for Fourier bands; probe 0..3 is xi+,
//                                xi-, gamma_t, w
//   operators[4,nbin,nell]       real-space bin operators, or
//   operators[nbin,nell]         Fourier band weights
//   pair_area[nbin]              real space: ordered-pair area in sr^2
//   b_spectra                    empty, or [nell,nfield,nfield] BB
//                                signal (real space only)
//   output[nobs*nbin,nobs*nbin]  owned matrix, bin inside observable
//
// Shear convention of spectra: real space wants the shear legs in the
// observed-shear convention, while the Fourier binding averages the
// core-convention C_ell of the measured bandpowers.
//
// Validation: ranks and shapes, finite values, ell_min >= 0 (>= 2 in real
// space), 0 < area_sr <= 4 pi, nonnegative noise, probe IDs in 0..3,
// field IDs below nfield and positive pair areas.
//
// No lazy core table is read, so no warm-up is needed; the conversion
// calls no BLAS routine.
// ---------------------------------------------------------------------------

static cov_array gaussian_matrix_cpp(
    const cov_array& spectra,   // [nell,nfield,nfield], signal (above)
    const cov_array& noise,     // [nfield], nonnegative white powers
    const cov_int_array& rows,       // real: (probe,A,B); Fourier: (A,B)
    const cov_array& operators, // real [4,nbin,nell], Fourier [nbin,nell]
    const int ell_min,                 // first consecutive input multipole
    const double area_sr,              // common footprint area, steradians
    const cov_array& pair_area, // real: [nbin], ordered-pair area in sr^2
    const bool realspace,              // selects the stated noise convention
    const cov_array& b_spectra   // empty or [nell,nfield,nfield] BB
  )
{
  // --- 1. CHECK THE ARRAY CONTRACT BEFORE ALLOCATION OR C CALLS ---

  if (3 != spectra.ndim()
      || spectra.shape(0) < 1
      || spectra.shape(1) < 1
      || spectra.shape(1) != spectra.shape(2)
      || 1 != noise.ndim()
      || noise.size() != spectra.shape(1)
      || 2 != rows.ndim()
      || rows.shape(0) < 1
      || rows.shape(1) != (realspace ? 3 : 2)) {
    critical("{}: need spectra[ell,field,field], "
      "noise[field] and observable rows", "gaussian_matrix_cpp");
    exit(1);
  }

  // The area sets fsky = area_sr/(4 pi), which must lie in (0,1]. The
  // explicit fsky > 0 test also refuses an area so small that the
  // division underflows to zero.
  if (ell_min < 0
      || !std::isfinite(area_sr)
      || area_sr <= 0.0
      || !(area_sr/(4.0*M_PI) > 0.0)
      || area_sr > 4.0*M_PI) {
    critical("{}: need ell_min>=0 and 0<area_sr<=4*pi", "gaussian_matrix_cpp");
    exit(1);
  }

  // Real space has one operator role per probe and one pair area per bin
  // for its pure-noise term; Fourier has a single band-weight role.
  if (realspace) {
    if (3 != operators.ndim()
        || 4 != operators.shape(0)
        || operators.shape(1) < 1
        || operators.shape(2) != spectra.shape(0)
        || 1 != pair_area.ndim()
        || pair_area.size() != operators.shape(1)
        || ell_min < 2) {
      critical("{}: real-space needs operators[4,bin,ell], "
        "pair_area[bin], ell_min>=2", "gaussian_matrix_cpp");
      exit(1);
    }
  } else if (2 != operators.ndim()
             || operators.shape(0) < 1
             || operators.shape(1) != spectra.shape(0)) {
    critical("{}: Fourier operators must have shape [bin,ell]",
      "gaussian_matrix_cpp");
    exit(1);
  }

  // Counts for the C routines. checked_count_cov
  // (covariances/dimensions_cov.hpp) stops the process when a count, or
  // a product formed in 64 bits, exceeds int:
  //   nell    - shared integer-multipole count
  //   nfield  - number of catalogs (observed fields)
  //   nobs    - number of measured field pairs
  //   nbin    - bins per observable
  //   ndata   - dimension of the returned covariance, nobs*nbin
  //   nfield2 - rows of the field-pair power table, nfield*nfield
  // The last call only proves that the operator row count fits an int.
  // rows, the int32 row map, gets the storage rule of the other inputs.
  const int nell = checked_count_cov(spectra.shape(0), "spectra");
  const int nfield = checked_count_cov(noise.size(), "noise");
  const int nobs = checked_count_cov(rows.shape(0), "rows");
  const int nbin =
      checked_count_cov(operators.shape(realspace ? 1 : 0), "operators");
  storage_cov(rows, "rows");
  const int offset = realspace ? 1 : 0; // first field column in the row map
  const int ndata = checked_count_cov(std::uint64_t(nobs)*nbin, "ndata");
  const int nfield2 =
      checked_count_cov(std::uint64_t(nfield)*nfield, "nfield squared");
  checked_count_cov(std::uint64_t(realspace ? 4 : 1)*nbin, "operator rows");

  // These four numeric arrays enter arithmetic directly. Reject NaN/Inf
  // here, before a C primitive runs (critical + exit, like the other
  // value checks).
  //
  // The outer loop, a C++ range-for over a brace list of the four array
  // addresses, visits each array once; the inner loop scans its flat
  // C-order storage.
  for (const auto* array : {&spectra, &noise, &operators, &pair_area}) {
    storage_cov(*array, "Gaussian matrix input");
    for (py::ssize_t index=0; index<array->size(); index++) {
      if (!std::isfinite(array->data()[index])) {
        critical("{}: Gaussian matrix inputs must be finite",
          "gaussian_matrix_cpp");
        exit(1);
      }
    }
  }
  for (int field=0; field<nfield; field++) {
    if (noise.data()[field] < 0.0) {
      critical("{}: white noise powers must be nonnegative",
        "gaussian_matrix_cpp");
      exit(1);
    }
  }

  // C indexes spectra[A*nfield+B] and the operator role by probe, so an
  // out-of-range ID would read outside the supplied arrays.
  for (int observable=0; observable<nobs; observable++) {
    if (realspace
        && (rows.at(observable, 0) < XI_PLUS_COV
            || rows.at(observable, 0) > W_THETA_COV)) {
      critical("{}: real-space probe IDs must lie in 0..3",
        "gaussian_matrix_cpp");
      exit(1);
    }
    for (int leg=0; leg<2; leg++) {
      const int field = rows.at(observable, offset+leg);
      if (field < 0
          || field >= nfield) {
        critical("{}: observable field ID exceeds spectra",
          "gaussian_matrix_cpp");
        exit(1);
      }
    }
  }

  // The pure-noise term divides by each ordered-pair area.
  if (realspace) {
    for (int bin=0; bin<nbin; bin++) {
      if (pair_area.data()[bin] <= 0.0) {
        critical("{}: ordered-pair areas must be positive",
          "gaussian_matrix_cpp");
        exit(1);
      }
    }
  }

  if (0 != b_spectra.size()) {
    if (3 != b_spectra.ndim()
        || b_spectra.shape(0) != nell
        || b_spectra.shape(1) != nfield
        || b_spectra.shape(2) != nfield) {
      critical("{}: b_spectra must match spectra", "gaussian_matrix_cpp");
      exit(1);
    }
    for (py::ssize_t index=0; index<b_spectra.size(); index++) {
      if (!std::isfinite(b_spectra.data()[index])) {
        critical("{}: b_spectra must be finite", "gaussian_matrix_cpp");
        exit(1);
      }
    }
  }

  // --- 2. PREPARE CONTIGUOUS SPECTRA AND ROW MAPS ---

  // C integrates along ell. In the input, adjacent values instead belong
  // to different fields. This one transpose gives each Wick input a full
  // contiguous ell row, reused by every observable that needs that pair.
  //
  // The transposed copies are temporary vectors owned by this call. Row
  // A*nfield+B of power holds C_AB(ell) for every ell (B modes likewise),
  // so it starts nell*(A*nfield+B) elements into the vector.
  //
  // Casting the first index to size_t widens that offset arithmetic
  // before the products are formed, so they cannot overflow int.
  std::vector<double> power((size_t) nfield2*nell);
  std::vector<double> b_power;
  std::vector<const double*> b_rows;
  if (0 != b_spectra.size()) {
    b_power.resize(power.size());
    b_rows.resize(nfield2);
  }
  for (int first=0; first<nfield; first++) {
    for (int second=0; second<nfield; second++) {
      double* row = power.data()+((size_t) first*nfield+second)*nell;
      for (int ell=0; ell<nell; ell++) {
        row[ell] = spectra.at(ell, first, second);
        if (!b_power.empty()) {
          b_power[((size_t) first*nfield+second)*nell+ell] =
              b_spectra.at(ell, first, second);
        }
      }
    }
  }

  // Row maps borrow the contiguous values above. Kernel rows already
  // have ell as their last axis, so only their addresses are collected.
  std::vector<const double*> power_rows(nfield2);
  std::vector<const double*> kernel_rows((realspace ? 4 : 1)*nbin);
  std::vector<int> layout(checked_count_cov(std::uint64_t(3)*nobs, "layout"));
  cov_array output({ndata, ndata});
  std::vector<double*> output_rows(ndata);
  for (int pair=0; pair<nfield2; pair++) {
    power_rows[pair] = power.data()+(size_t) pair*nell;
    if (!b_rows.empty()) {
      b_rows[pair] = b_power.data()+(size_t) pair*nell;
    }
  }
  for (size_t row=0; row<kernel_rows.size(); row++) {
    kernel_rows[row] = operators.data()+row*nell;
  }

  // C reads one flat [nobs,3] (probe,A,B) map in both modes. Fourier rows
  // carry no probe column, so their probe slot is 0: the single operator
  // role [nbin,nell].
  for (int row=0; row<nobs; row++) {
    layout[3*row] = realspace ? rows.at(row, 0) : 0;
    layout[3*row+1] = rows.at(row, offset);
    layout[3*row+2] = rows.at(row, offset+1);
  }

  // C writes the matrix through one pointer per output row.
  for (int row=0; row<ndata; row++) {
    output_rows[row] = output.mutable_data(row, 0);
  }

  // One call projects every observable block, adds real-space pure noise
  // and writes both triangles of output.
  gaussian_matrix_cov(nell, nfield, nobs, nbin, layout.data(),
      power_rows.data(), b_rows.empty() ? nullptr : b_rows.data(),
      noise.data(), kernel_rows.data(), ell_min,
      area_sr, realspace ? pair_area.data() : nullptr, realspace,
      output_rows.data());
  return output;
}


void bind_production_gaussian_matrices_cov(py::module_& module)
{
  // Docstrings are raw string literals, R"doc( ... )doc": the text between
  // the delimiters is kept verbatim, line breaks and quotes included.
  //
  // The sigma_e of the docstrings below is the ellipticity dispersion of
  // one shear component (sigma_component), so a source entry of noise is
  // sigma_component^2/n. gaussian_cov.c writes sigma_e^2 for the
  // two-component sum, 2 sigma_component^2; halve a dispersion quoted in
  // that convention before dividing by n.
  module.def("covariance_gaussian_real",
      [](const py::object& raw_spectra, const py::object& raw_noise,
         const py::object& raw_rows, const py::object& raw_operators,
         const int ell_min, const double area_sr,
         const py::object& raw_pair_area_sr2,
         const py::object& b_spectra) {
        const auto spectra = original_array_cov<double>(raw_spectra);
        const auto noise = original_array_cov<double>(raw_noise);
        const auto rows = original_array_cov<int>(raw_rows);
        const auto operators = original_array_cov<double>(raw_operators);
        const auto pair_area_sr2 =
      original_array_cov<double>(raw_pair_area_sr2);
        storage_cov(spectra, "spectra");
        storage_cov(noise, "noise");
        storage_cov(rows, "rows");
        storage_cov(operators, "operators");
        storage_cov(pair_area_sr2, "pair_area_sr2");

        if (!b_spectra.is_none() && !cov_array::check_(b_spectra)) {
          throw py::type_error(
              "b_spectra must be None or a C-contiguous float64 array");
        }
        // Borrow the original object so storage_cov can see a NumPy mask
        // before an empty array can be interpreted as omitted B modes.
        // cov_array(0) represents the only supported omission, None.
        const cov_array bb = b_spectra.is_none()
            ? cov_array(0)
            : py::reinterpret_borrow<cov_array>(b_spectra);
        if (!b_spectra.is_none()) {
          storage_cov(bb, "b_spectra");
          if (0 == bb.size()) {
            critical("{}: b_spectra cannot be empty", "gaussian_matrix");
            exit(1);
          }
        }
        return gaussian_matrix_cpp(spectra, noise, rows, operators, ell_min,
                                   area_sr, pair_area_sr2, true, bb);
      },
      R"doc(Compute a real-space Gaussian matrix from supplied field spectra.

spectra[ell,field,field] contains signal in the observed-shear convention;
noise[field] gives independent white shot/shape noise powers in steradians
(1/n or sigma_e^2/n, with the number density n per steradian).
Optional b_spectra has the same axes and units as spectra and contains
source-source BB signals, with galaxy rows/columns zero. EB and gB vanish
by parity. The xi+/xi- BB signs are applied in C; pure noise is not doubled.
rows[observable,3] contains (probe,A,B), with probe=0 xi+, 1 xi-,
2 gamma_t, 3 w. operators[4,bin,ell] covers the same consecutive ell
values as spectra, starting at ell_min>=2. Supply angular-bin-averaged
kernels and positive ordered-pair areas pair_area_sr2[bin]. area_sr is
survey area in steradians. All numeric arrays are contiguous float64;
rows is contiguous int32. Every internal crossed field pair is required.

Returns a symmetric [nobservable*nbin,nobservable*nbin] matrix, with bins
inside each observable, as a new, self-contained NumPy array whose memory
stays valid across later calls. Pure noise is added analytically; the
multipole sum contains signal and mixed noise only. No likelihood state is
changed and no input is modified. This Gaussian calculation scales with
the observed sky fraction fsky; it omits exact cut-sky mode coupling and
non-Gaussian covariance.
)doc",
      py::arg("spectra").noconvert(), py::arg("noise").noconvert(),
      py::arg("rows").noconvert(), py::arg("operators").noconvert(),
      py::arg("ell_min"), py::arg("area_sr"),
      py::arg("pair_area_sr2").noconvert(),
      py::arg("b_spectra") = py::none());

  // The shape-noise convention above applies here too: a source entry of
  // noise is sigma_component^2/n, per ellipticity component.
  module.def("covariance_gaussian_fourier",
      [](const py::object& raw_spectra, const py::object& raw_noise,
         const py::object& raw_pairs, const py::object& raw_operators,
         const int ell_min, const double area_sr) {
  const auto spectra = original_array_cov<double>(raw_spectra);
  const auto noise = original_array_cov<double>(raw_noise);
  const auto pairs = original_array_cov<int>(raw_pairs);
  const auto operators = original_array_cov<double>(raw_operators);
  storage_cov(spectra, "spectra");
  storage_cov(noise, "noise");
  storage_cov(pairs, "pairs");
  storage_cov(operators, "operators");

        const cov_array unused((py::ssize_t) 0);
        return gaussian_matrix_cpp(spectra, noise, pairs, operators, ell_min,
                                   area_sr, unused, false, unused);
      },
      R"doc(Compute a Gaussian bandpower matrix from supplied field spectra.

spectra[ell,field,field] contains signal (the core-convention C_ell of
the measured bandpowers) on consecutive integer multipoles starting at
ell_min>=0. noise[field] is independent white shot/shape power.
pairs[observable,2] contains field IDs (A,B).
operators[band,ell] supplies normalized band weights; the supplied bands
may overlap. area_sr is the common survey area in steradians.
Use contiguous float64 arrays and int32 pairs. Internal crossed spectra
are required even when excluded from the measured bandpower vector.

Returns a symmetric [nobservable*nband,nobservable*nband] matrix, with
bands inside each observable, as a new, self-contained NumPy array whose
memory stays valid across later calls. The harmonic Wick sum includes pure
noise. No state or input is changed. This Gaussian calculation scales with
the observed sky fraction fsky; it omits super-sample covariance (SSC),
the connected non-Gaussian covariance (cNG, from the matter trispectrum)
and exact cut-sky mode coupling.
)doc",
      py::arg("spectra").noconvert(), py::arg("noise").noconvert(),
      py::arg("pairs").noconvert(), py::arg("operators").noconvert(),
      py::arg("ell_min"), py::arg("area_sr"));
}

} // namespace cosmolike_interface
