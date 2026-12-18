#include <cmath>
#include <string>
#include <vector>
#include <cstdlib>
#include <spdlog/spdlog.h>

// Abort on invalid input like the data-vector layer: print through
// the shared logger, then end the process. No C++ exceptions.
using spdlog::critical;
using std::exit;

#include <pybind11/numpy.h>
#include "gaussian_interface_cov.hpp"
#include "gaussian_cov.h"
#include "halo_cov.h"
#include "non_gaussian_cov.h"
#include "perturbation_cov.h"
#include "ssc_cov.h"
#include "spectra_cov.h"
#include "cosmolike/basics.h"
#include "cosmolike/cosmo3D.h"
#include "cosmolike/halo.h"
#include "cosmolike/structs.h"

namespace py = pybind11;

namespace cosmolike_interface {

// ---------------------------------------------------------------------------
// Production bindings to the individual covariance components.
//
// NumPy owns all arrays. A C-style array has adjacent elements within each
// row, so its rows can be passed directly to the existing C components.
// The small pointer vectors below describe those rows; they copy no data.
//
// Inputs are borrowed: every array argument is registered with noconvert(),
// so pybind11 accepts only C-contiguous float64 (cov_array) or int32
// (cov_int_array) arrays and never makes a converted copy. C reads them
// and never writes to them. Each output is a cov_array allocated in its
// binding and owned by Python once returned.
//
// Units are the core ones: distances in c/H0, wavenumbers in (c/H0)^-1,
// power in (c/H0)^3, angles in radians and areas in steradians.
//
// Threads: these conversions open no OpenMP region and call no BLAS
// routine. Each C component distributes its own loop over the OpenMP
// team. Only covariance_halo_moments and covariance_power read core state
// that is initialized on first use (lazy halo tables; the Pdelta run-mode
// latch). Their C routines initialize it serially before any worker reads
// it, and the vector power path is serial throughout.
// ---------------------------------------------------------------------------
using cov_int_array = py::array_t<int, py::array::c_style>;

// Reject NaN and infinity anywhere in an array. C arithmetic would carry
// them silently into every covariance entry that reads the value.

void finite_cov(const cov_array& values, const char* name)
{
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
void vector_cov(const cov_array& values, const char* name)
{
  if (values.ndim() != 1
      || values.size() < 1) {
    critical("{}: {} must be a nonempty 1D array", "vector_cov", name);
    exit(1);
  }
  finite_cov(values, name);
}

// A finite 2D input with at least one row and one column.
void matrix_cov(const cov_array& values, const char* name)
{
  if (values.ndim() != 2
      || values.shape(0) < 1
      || values.shape(1) < 1) {
    critical("{}: {} must be a nonempty 2D array", "matrix_cov", name);
    exit(1);
  }
  finite_cov(values, name);
}

// Collect the address of each row of a C-contiguous 2D array for C
// routines that take row pointers (const double* const*). The vector owns
// only the addresses; the values stay in the NumPy array, which outlives
// the synchronous C call. output_rows_cov does the same for an output.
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
  if (nquad != 64
      && nquad != 96
      && nquad != 128
      && nquad != 256
      && nquad != 512
      && nquad != 1024
      && nquad != 2048
      && nquad != 4096
      && nquad != 8192) {
    critical("{}: unsupported quadrature rule", "quadrature_cov");
    exit(1);
  }
}

// Angular-bin edges in radians: at least two finite values, inside
// [0,pi] (the possible separations on the sphere), strictly increasing.
static void angles_cov(const cov_array& edges)
{
  vector_cov(edges, "edges_rad");
  if (edges.size() < 2
      || edges.data()[0] < 0.0
      || edges.data()[edges.size()-1] > M_PI) {
    critical("{}: need at least two angle edges inside [0,pi]", "angles_cov");
    exit(1);
  }
  for (py::ssize_t edge=1; edge<edges.size(); edge++) {
    if (edges.data()[edge] <= edges.data()[edge-1]) {
      critical("{}: angle edges must increase strictly", "angles_cov");
      exit(1);
    }
  }
}

// Supply the same GSL Gauss-Legendre rule to Python-prepared integrals as to
// the C radial, mass and angular kernels. Row 0 contains nodes on [-1,1];
// row 1 contains positive weights for integration over that interval.
// Python maps these onto its physical panels without generating another
// rule: on [lo,hi] a node x becomes (lo+hi)/2 + (hi-lo)/2 x and a weight w
// becomes w (hi-lo)/2. The supported sizes all have at least 64 nodes.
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
// Every output is sum_node left[i,node]*weight[node]*right[j,node].
// For Gaussian covariance the nodes are multipoles. For density SSC they
// can instead be radial shells. In the latter case, using the same
// responses on both sides and positive weights preserves nonnegative
// variance. The caller can request a rectangular matrix subblock without
// changing the summation order. All parallel work remains in the C code.
//
// Arrays: left[nleft,nnode], right[nright,nnode] and weight[nnode] in,
// output[nleft,nright] out; the units are those of the caller's rows.
// Validation: both matrices and the weights are finite and nonempty, and
// share the node count. gaussian_project_cov first forms the weighted
// left rows in the scratch array (allocated here, discarded at return),
// then one ordered dot product per entry. A standalone call distributes
// output tiles over the OpenMP team; no core table is read.
// ---------------------------------------------------------------------------
static cov_array covariance_project(
    const cov_array& left,   // [nleft,nnode], left response/operator rows
    const cov_array& right,  // [nright,nnode], right rows
    const cov_array& weight  // [nnode], common integration weights
  )
{
  matrix_cov(left, "left");
  matrix_cov(right, "right");
  vector_cov(weight, "weight");
  if (left.shape(1) != weight.size()
      || right.shape(1) != weight.size()) {
    critical("{}: left/right columns must match weight length",
      "covariance_project");
    exit(1);
  }

  cov_array scratch({left.shape(0), weight.size()});
  cov_array output({left.shape(0), right.shape(0)});
  std::vector<const double*> left_rows = input_rows_cov(left);
  std::vector<const double*> right_rows = input_rows_cov(right);
  std::vector<double*> scratch_rows = output_rows_cov(scratch);
  std::vector<double*> output_rows = output_rows_cov(output);

  gaussian_project_cov(left.shape(0), right.shape(0), weight.size(),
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
// with the pure noise products N*N omitted unless include_noise_noise.
// Arrays: cross_spectra[4,nell] signal spectra, cross_noise[4] white
// noise 1/n or sigma_component^2/n with n per steradian (zero unless the
// two catalogs coincide), output G[nell]. Validation: finite inputs, four
// rows, ell_min >= 0 and 0 < fsky <= 1. gaussian_wick_cov distributes
// the multipoles over the OpenMP team; it reads no global state.
// ---------------------------------------------------------------------------
static cov_array covariance_gaussian_wick(
    const cov_array& cross_spectra, // [4,nell], signal only
    const cov_array& cross_noise,   // [4], matching white-noise powers
    const int ell_min,              // first consecutive integer multipole
    const double fsky,              // survey area / (4*pi)
    const bool include_noise_noise  // retain the pure noise product
  )
{
  matrix_cov(cross_spectra, "cross_spectra");
  vector_cov(cross_noise, "cross_noise");
  if (cross_spectra.shape(0) != 4
      || cross_noise.size() != 4
      || ell_min < 0
      || !std::isfinite(fsky)
      || fsky <= 0.0
      || fsky > 1.0) {
    critical("{}: need four pairings, ell_min>=0 and 0<fsky<=1",
      "covariance_gaussian_wick");
    exit(1);
  }

  std::vector<const double*> rows = input_rows_cov(cross_spectra);
  cov_array output(cross_spectra.shape(1));
  gaussian_wick_cov(ell_min, output.size(), fsky, rows.data(),
      cross_noise.data(), include_noise_noise, output.mutable_data());
  return output;
}

// ---------------------------------------------------------------------------
// Full-sky operators K[probe,bin,ell] that turn a harmonic spectrum into
// an angular-bin average: X_bin = sum_ell K[probe,bin,ell] C_ell.
//
// Build all four estimator operators together. The flattened C row order
// is probe*nbin+bin; reshape on return without copying the owned data.
// Probes are xi+, xi-, gamma_t and w (0..3), and each row already holds
// the (2 ell+1)/(4 pi) factor and the area average over its bin. The
// output [4,nbin,ell_max+1] is dimensionless and covers ell = 0..ell_max;
// spin rows are zero below ell=2. The shear rows act on unit-normalized
// observed-shear spectra; operators_cov.c gives the factor that converts
// each source leg of a core-convention spectrum. Validation:
// edges_rad[nbin+1] finite, strictly increasing inside [0,pi]; tabulated
// nquad; ell_max >= 2.
// realspace_operator_cov gives each OpenMP worker one (probe,bin) row;
// it reads no cosmology, so the result can be kept across cosmologies.
// ---------------------------------------------------------------------------
static cov_array covariance_realspace_operator(
    const cov_array& edges_rad, // angular-bin boundaries in radians
    const int ell_max,          // last integer multipole, inclusive
    const int nquad             // integration nodes per angular bin
  )
{
  angles_cov(edges_rad);
  quadrature_cov(nquad);
  if (ell_max < 2) {
    critical("{}: ell_max must be at least 2",
      "covariance_realspace_operator");
    exit(1);
  }
  const py::ssize_t nbin = edges_rad.size()-1;
  cov_array output({4*nbin, (py::ssize_t) ell_max+1});
  std::vector<double*> rows = output_rows_cov(output);
  realspace_operator_cov(nbin, edges_rad.data(), ell_max, nquad, rows.data());
  output.resize({(py::ssize_t) 4, nbin, (py::ssize_t) ell_max+1});
  return output;
}

// ---------------------------------------------------------------------------
// Mode-weighted Fourier band operators on a consecutive integer ell grid.
//
// Each ell carries 2 ell+1 independent modes, so a band average weights
// it by (2 ell+1)/N_band, where N_band = sum over the band of (2 ell+1).
// Arrays: first[nband] and last[nband], int32 inclusive absolute
// multipoles; output [nband,nell] dimensionless, column j at ell_min+j,
// zero outside each band. Validation: equal nonempty 1D bounds, ell_min
// >= 0, nell >= 1 and every band inside the grid. bandpower_operator_cov
// gives each OpenMP worker one band; no cosmology state is read.
// ---------------------------------------------------------------------------
static cov_array covariance_bandpower_operator(
    const cov_int_array& first, // inclusive lower multipole of each band
    const cov_int_array& last,  // inclusive upper multipole
    const int ell_min,          // first multipole of the shared output grid
    const int nell             // number of consecutive output multipoles
  )
{
  if (first.ndim() != 1
      || last.ndim() != 1
      || first.size() < 1
      || first.size() != last.size()
      || ell_min < 0
      || nell < 1) {
    critical("{}: need equal 1D band bounds and a valid ell grid",
      "covariance_bandpower_operator");
    exit(1);
  }

  // Each band must be nonempty and lie on the supplied grid, whose last
  // multipole is ell_min+nell-1; the C routine would stop otherwise.
  for (py::ssize_t band=0; band<first.size(); band++) {
    if (first.data()[band] < ell_min
        || last.data()[band] < first.data()[band]
        || last.data()[band] >= ell_min+nell) {
      critical("{}: band bounds must lie inside the ell grid",
        "covariance_bandpower_operator");
      exit(1);
    }
  }

  cov_array output({first.size(), (py::ssize_t) nell});
  std::vector<double*> rows = output_rows_cov(output);
  bandpower_operator_cov(first.size(), ell_min, nell, first.data(),
      last.data(), rows.data());
  return output;
}

// ---------------------------------------------------------------------------
// Pure shot/shape-noise covariance of two estimators in one angular bin.
//
// For w_AB and w_CD the noise pairings give
//   (delta_AC delta_BD + delta_AD delta_BC) N_A N_B / pair_area,
// where delta compares catalog IDs and N = 1/n or sigma_component^2/n,
// with n per steradian. gamma_t keeps only the direct pairing; xi+ and
// xi- double the w expression; different estimators give zero.
// Inputs: two probe IDs (0 xi+, 1 xi-, 2 gamma_t, 3 w), fields[4] int32
// catalog IDs A,B,C,D (one unique ID per catalog across lenses and
// sources), noise_ab[2] = N_A, N_B, and the ordered-pair area in sr^2.
// Validation: probe IDs in 0..3, four nonnegative IDs, two finite
// nonnegative noise powers, finite positive pair area. The scalar result
// comes from gaussian_noise_pair_cov; there is no threading or state.
// ---------------------------------------------------------------------------
static double covariance_noise_pair(
    const int probe_left,       // xi+, xi-, gamma_t, w: 0,1,2,3
    const int probe_right,      // right estimator in the same convention
    const cov_int_array& fields,// [4], A,B,C,D global catalog indices
    const cov_array& noise_ab,  // [2], powers of catalogs A and B
    const double pair_area_sr2 // ordered-pair area within the angular bin
  )
{
  vector_cov(noise_ab, "noise_ab");
  if (fields.ndim() != 1
      || fields.size() != 4
      || noise_ab.size() != 2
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
void raw_mask_cov(const cov_array& mask, const double area)
{
  vector_cov(mask, "mask_cl");
  if (!std::isfinite(area)
      || area <= 0.0
      || area > 4.0*M_PI) {
    critical("{}: area_sr must lie in (0,4*pi]", "raw_mask_cov");
    exit(1);
  }
  for (py::ssize_t ell=0; ell<mask.size(); ell++) {
    if (mask.data()[ell] < 0.0) {
      critical("{}: mask_cl must be nonnegative", "raw_mask_cov");
      exit(1);
    }
  }
  const double monopole = area*area/(4.0*M_PI);
  if (std::fabs(mask.data()[0]/monopole-1.0) > 1.e-8) {
    critical("{}: raw mask C0 must equal area_sr^2/(4*pi)",
      "raw_mask_cov");
    exit(1);
  }
}

// ---------------------------------------------------------------------------
// Ordered-pair angular area of a common footprint in each angular bin.
//
// Two unclustered positions inside the mask W, separated by an angle in
// the bin, give n_A n_B A_pair expected ordered pairs. With the raw mask
// power C_L^W and the scalar-bin operator K[bin,L] of w (including its
// (2L+1)/(4 pi) factor and bin average), mask_pair_area_cov evaluates
//   A_pair = 8 pi^2 Delta_x sum_L C_L^W K[bin,L],
// Delta_x = cos(theta_low)-cos(theta_high). The result feeds the pure
// noise term of covariance_noise_pair. Arrays: edges_rad[nbin+1] radians,
// mask_cl[nmask] raw C_L^W from L=0, scalar_kernel[nbin,nmask]; output
// [nbin] in sr^2. Validation: edges, raw-mask convention and shapes.
// C stops the process if a reconstructed area is not positive (check the
// footprint and its band limit). Each OpenMP worker owns two bins.
// ---------------------------------------------------------------------------
static cov_array covariance_mask_pair_area(
    const cov_array& edges_rad,    // angular-bin edges in radians
    const cov_array& mask_cl,      // raw footprint spectrum, L=0 onward
    const double area_sr,          // footprint area
    const cov_array& scalar_kernel// [nbin,nmask], bin-averaged w operator
  )
{
  angles_cov(edges_rad);
  raw_mask_cov(mask_cl, area_sr);
  matrix_cov(scalar_kernel, "scalar_kernel");
  if (scalar_kernel.shape(0) != edges_rad.size()-1
      || scalar_kernel.shape(1) != mask_cl.size()) {
    critical("{}: scalar_kernel must have shape [nbin,nmask]",
      "covariance_mask_pair_area");
    exit(1);
  }

  cov_array output(edges_rad.size()-1);
  std::vector<const double*> rows = input_rows_cov(scalar_kernel);
  mask_pair_area_cov(output.size(), mask_cl.size(), area_sr,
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
      "Contract rows through common weights; return an owned matrix.",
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
}

// Abort on invalid input like the data-vector layer: print through
// the shared logger, then end the process. No C++ exceptions.
using spdlog::critical;
using std::exit;



namespace cosmolike_interface {
// Every array argument below is registered with noconvert(): pybind11
// accepts only C-contiguous float64 (matrix_array_cov) or int32
// (index_array_cov) arrays, and the C assemblers read the caller's memory
// directly. Each returned matrix is a new NumPy array owned by Python.
using matrix_array_cov = py::array_t<double, py::array::c_style>;
using index_array_cov = py::array_t<int, py::array::c_style>;

// ---------------------------------------------------------------------------
// Assemble a Gaussian matrix from supplied field spectra and bin operators.
//
// An observable AB fluctuates with CD through the Wick pairings AC*BD and
// AD*BC. Each pairing needs the internal crossed field spectrum, including
// pairs absent from the observable list. The input therefore contains the
// complete field matrix at every consecutive integer multipole.
//
// Real-space white noise has an infinite multipole tail. The harmonic sum
// keeps signal and mixed noise, while the exact pair-area expression adds
// pure noise. Fourier bandpowers instead retain noise in the harmonic sum.
// The existing C primitives perform both calculations, including their
// SIMDe contractions. The shared C assembler distributes observable blocks
// across OpenMP workers; each worker retains the same ordered ell sums.
//
// This boundary validates the inputs once and transposes the spectra once
// into contiguous field-pair rows. gaussian_matrix_cov then allocates its
// scratch once per worker. NumPy owns the returned matrix, so later calls
// or cosmology changes cannot alter it. No cosmology or likelihood state
// is read or changed in this calculation.
//
// ARRAYS CROSSING THE BOUNDARY
//   spectra[nell,nfield,nfield]  signal C_AB at ell_min..ell_min+nell-1;
//                                real space wants shear legs in the
//                                observed-shear convention, while the
//                                Fourier binding averages the
//                                core-convention C_ell of the measured
//                                bandpowers; dimensionless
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
// Validation: ranks and shapes, finite values, ell_min >= 0 (>= 2 in real
// space), 0 < area_sr <= 4 pi, nonnegative noise, probe IDs in 0..3,
// field IDs below nfield and positive pair areas. No lazy core table is
// read, so no warm-up is needed; the conversion calls no BLAS routine.
// ---------------------------------------------------------------------------

static matrix_array_cov gaussian_matrix_cpp(
    const matrix_array_cov& spectra,   // [ell][field][field], signal (above)
    const matrix_array_cov& noise,     // [field], nonnegative white powers
    const index_array_cov& rows,       // real: [probe,A,B]; Fourier: [A,B]
    const matrix_array_cov& operators, // real [4,bin,ell], Fourier [bin,ell]
    const int ell_min,                 // first consecutive input multipole
    const double area_sr,              // common footprint area, steradians
    const matrix_array_cov& pair_area, // real: [bin], ordered-pair area in sr^2
    const bool realspace,              // selects the stated noise convention
    const matrix_array_cov& b_spectra   // empty or [ell,field,field] BB
  )
{
  // --- 1. CHECK THE ARRAY CONTRACT BEFORE ALLOCATION OR C CALLS ---

  if (spectra.ndim() != 3
      || spectra.shape(0) < 1
      || spectra.shape(1) < 1
      || spectra.shape(1) != spectra.shape(2)
      || noise.ndim() != 1
      || noise.size() != spectra.shape(1)
      || rows.ndim() != 2
      || rows.shape(0) < 1
      || rows.shape(1) != (realspace ? 3 : 2)) {
    critical("{}: need spectra[ell,field,field], "
      "noise[field] and observable rows", "gaussian_matrix_cpp");
    exit(1);
  }
  if (ell_min < 0
      || !std::isfinite(area_sr)
      || area_sr <= 0.0
      || area_sr > 4.0*M_PI) {
    critical("{}: need ell_min>=0 and 0<area_sr<=4*pi", "gaussian_matrix_cpp");
    exit(1);
  }
  if (realspace) {
    if (operators.ndim() != 3
        || operators.shape(0) != 4
        || operators.shape(1) < 1
        || operators.shape(2) != spectra.shape(0)
        || pair_area.ndim() != 1
        || pair_area.size() != operators.shape(1)
        || ell_min < 2) {
      critical("{}: real-space needs operators[4,bin,ell], "
        "pair_area[bin], ell_min>=2", "gaussian_matrix_cpp");
      exit(1);
    }
  } else if (operators.ndim() != 2
             || operators.shape(0) < 1
             || operators.shape(1) != spectra.shape(0)) {
    critical("{}: Fourier operators must have shape [bin,ell]",
      "gaussian_matrix_cpp");
    exit(1);
  }

  const int nell = spectra.shape(0); // shared integer-multipole count
  const int nfield = noise.size();  // number of catalogs/observed fields
  const int nobs = rows.shape(0);   // number of measured field pairs
  const int nbin = operators.shape(realspace ? 1 : 0); // bins per observable
  const int offset = realspace ? 1 : 0; // first field column in the row map
  const int ndata = nobs*nbin;      // dimension of the returned covariance

  // These four numeric arrays enter arithmetic directly. Reject NaN/Inf
  // here, before a C primitive runs (critical + exit, like every check
  // in this file). The outer loop visits each array once; the inner
  // loop scans its
  // flat C-order storage.
  for (const auto* array : {&spectra, &noise, &operators, &pair_area}) {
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
  if (realspace) {
    for (int bin=0; bin<nbin; bin++) {
      if (pair_area.data()[bin] <= 0.0) {
        critical("{}: ordered-pair areas must be positive",
          "gaussian_matrix_cpp");
        exit(1);
      }
    }
  }

  if (b_spectra.size() != 0) {
    if (b_spectra.ndim() != 3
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
  // The transposed copies are temporary vectors owned by this call; row
  // A*nfield+B of power holds C_AB(ell) for every ell (B modes likewise).
  std::vector<double> power((size_t) nfield*nfield*nell);
  std::vector<double> b_power;
  std::vector<const double*> b_rows;
  if (b_spectra.size() != 0) {
    b_power.resize(power.size());
    b_rows.resize(nfield*nfield);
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
  std::vector<const double*> power_rows(nfield*nfield);
  std::vector<const double*> kernel_rows((realspace ? 4 : 1)*nbin);
  std::vector<int> layout(3*nobs);
  matrix_array_cov output({ndata, ndata});
  std::vector<double*> output_rows(ndata);
  for (int pair=0; pair<nfield*nfield; pair++) {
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
  for (int row=0; row<ndata; row++) {
    output_rows[row] = output.mutable_data(row, 0);
  }

  gaussian_matrix_cov(nell, nfield, nobs, nbin, layout.data(),
      power_rows.data(), b_rows.empty() ? nullptr : b_rows.data(),
      noise.data(), kernel_rows.data(), ell_min,
      area_sr, realspace ? pair_area.data() : nullptr, realspace,
      output_rows.data());
  return output;
}


void bind_production_gaussian_matrices_cov(py::module_& module)
{
  module.def("covariance_gaussian_real",
      [](const matrix_array_cov& spectra, const matrix_array_cov& noise,
         const index_array_cov& rows, const matrix_array_cov& operators,
         const int ell_min, const double area_sr,
         const matrix_array_cov& pair_area_sr2,
         const py::object& b_spectra) {
        // Borrow a supplied BB spectrum without copying or casting it.
        if (!b_spectra.is_none()
            && !matrix_array_cov::check_(b_spectra)) {
          throw py::type_error(
            "b_spectra must be None or a C-contiguous float64 array");
        }
        const matrix_array_cov bb = b_spectra.is_none()
            ? matrix_array_cov(0)
            : py::reinterpret_borrow<matrix_array_cov>(b_spectra);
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

Returns an owned symmetric [nobservable*nbin,nobservable*nbin] matrix,
with bins inside each observable. Pure noise is added analytically;
the multipole sum contains signal and mixed noise only. No likelihood
state is changed and no input is modified. This is a Gaussian fsky
calculation, not exact cut-sky mode coupling or non-Gaussian covariance.
)doc",
      py::arg("spectra").noconvert(), py::arg("noise").noconvert(),
      py::arg("rows").noconvert(), py::arg("operators").noconvert(),
      py::arg("ell_min"), py::arg("area_sr"),
      py::arg("pair_area_sr2").noconvert(),
      py::arg("b_spectra") = py::none());

  module.def("covariance_gaussian_fourier",
      [](const matrix_array_cov& spectra, const matrix_array_cov& noise,
         const index_array_cov& pairs, const matrix_array_cov& operators,
         const int ell_min, const double area_sr) {
        const matrix_array_cov unused((py::ssize_t) 0);
        return gaussian_matrix_cpp(spectra, noise, pairs, operators, ell_min,
                                   area_sr, unused, false, unused);
      },
      R"doc(Compute a Gaussian bandpower matrix from supplied field spectra.

spectra[ell,field,field] contains signal (the core-convention C_ell of
the measured bandpowers) on consecutive integer multipoles starting at
ell_min>=0. noise[field] is independent white
shot/shape power. pairs[observable,2] contains field IDs (A,B).
operators[band,ell] supplies normalized band weights; the supplied bands
may overlap. area_sr is the common survey area in steradians.
Use contiguous float64 arrays and int32 pairs. Internal crossed spectra
are required even when excluded from the measured bandpower vector.

Returns an owned symmetric [nobservable*nband,nobservable*nband] matrix,
with bands inside each observable. The harmonic Wick sum includes pure
noise. No state or input is changed. This fsky Gaussian calculation does
not include SSC, cNG or exact cut-sky mode coupling.
)doc",
      py::arg("spectra").noconvert(), py::arg("noise").noconvert(),
      py::arg("pairs").noconvert(), py::arg("operators").noconvert(),
      py::arg("ell_min"), py::arg("area_sr"));
}
}
#include <carma.h>
#include "gaussian_wrapper_cov.hpp"
#include "covariance_wrapper_cov.hpp"
#include "notebook_bindings_cov.hpp"

namespace cosmolike_interface {

// ---------------------------------------------------------------------------
// Notebook bindings of the covariance components and matrix assemblers.
//
// Python conversion is kept here, apart from the Armadillo calculations.
// Each binding checks rank and copies its arguments before calling C++.
//
// These functions are registered on the module that bind_covariance
// receives (generic_interface_cov.cpp). Its covariance submodule holds the
// production functions of the same names (components_interface_cov.cpp,
// matrix_interface_cov.cpp), which borrow C-contiguous float64 or int32
// NumPy arrays without copying and reject any other array. Both layers
// call the same C routines.
//
// Every lambda below follows the same three steps:
//   1. notebook_input_cov checks the rank of each array argument and
//      copies it into a private, owning arma::Col (rank 1), arma::Mat
//      (rank 2) or arma::Cube (rank 3), as float64 for physical values and
//      int32 for IDs. C-order, Fortran-order, sliced and read-only NumPy
//      arrays are all accepted, and the caller's array is never modified.
//   2. The *_cpp wrapper (components_wrapper_cov.cpp or
//      covariance_wrapper_cov.cpp) checks shapes and domains and calls C.
//   3. CARMA exports the returned Armadillo object as a NumPy array whose
//      memory belongs to a capsule, a small Python object that frees the
//      Armadillo storage when the last array using it disappears. The
//      result therefore stays valid after later calls. Its shape is the
//      Armadillo shape, for example [n_rows,n_cols], and it keeps
//      Armadillo's column-major (Fortran) memory order. Indexing is
//      unaffected, but the C-order production functions need
//      np.ascontiguousarray of a 2D or 3D result.
// CARMA exports an arma::Col as a 2D [n,1] array; reshape(-1) returns the
// 1D [n] view of it that Python callers expect. pybind11 converts scalar
// arguments itself, and py::arg("name") = value sets a keyword default.
// The comment above each binding lists its shapes; the docstrings, which
// Python's help() shows, add units and scope.
// ---------------------------------------------------------------------------

void bind_covariance_gaussian_notebook(py::module_& module)
{
  module.def("covariance_integration_rule", [](
          const int nquad) {

        return covariance_integration_rule_cpp(
            nquad);
      },
      "GSL Gauss-Legendre nodes and weights [2,nquad] on [-1,1]. "
      "Supported ladder sizes only (stored through 1024 nodes, generated "
      "above); see covariance_accuracy_profile.",
      py::arg("nquad"));

  // edges_rad [nbin+1] in radians, mask_cl [nmask] (raw C_L^W from L=0),
  // scalar_kernel [nbin,nmask] (w operator rows) -> [nbin] in sr^2.
  module.def("covariance_mask_pair_area", [](
          const py::object& edges_rad,
          const py::object& mask_cl,
          const double area_sr,
          const py::object& scalar_kernel) {
        const arma::Col<double> edges_rad_input =
            notebook_input_cov<arma::Col<double>>(edges_rad, 1);
        const arma::Col<double> mask_cl_input =
            notebook_input_cov<arma::Col<double>>(mask_cl, 1);
        const arma::Mat<double> scalar_kernel_input =
            notebook_input_cov<arma::Mat<double>>(scalar_kernel, 2);
        const arma::Col<double> result = covariance_mask_pair_area_cpp(
            edges_rad_input,
            mask_cl_input, area_sr, scalar_kernel_input);
        return carma::col_to_arr(result).attr("reshape")(-1);
      },
      "Ordered-pair area [nbin] in sr^2 from a raw mask and bin kernel.",
      py::arg("edges_rad"), py::arg("mask_cl"),
      py::arg("area_sr"), py::arg("scalar_kernel"));

  // mask_cl [nmask], distance [nnode], power [nnode,nmask] -> [nnode].
  module.def("covariance_project", [](
          const py::object& left,
          const py::object& right,
          const py::object& weight) {
        const arma::Mat<double> left_input =
            notebook_input_cov<arma::Mat<double>>(left, 2);
        const arma::Mat<double> right_input =
            notebook_input_cov<arma::Mat<double>>(right, 2);
        const arma::Col<double> weight_input =
            notebook_input_cov<arma::Col<double>>(weight, 1);
        return covariance_project_cpp(
            left_input, right_input,
            weight_input);
      },
      "Contract rows through common weights; return an owned matrix.",
      py::arg("left"), py::arg("right"),
      py::arg("weight"));

  // cross_spectra [4,nell], cross_noise [4] in steradians -> [nell], one
  // value per multipole ell_min, ell_min+1, ... .
  module.def("covariance_gaussian_wick", [](
          const py::object& cross_spectra,
          const py::object& cross_noise,
          const int ell_min,
          const double fsky,
          const bool include_noise_noise) {
        const arma::Mat<double> cross_spectra_input =
            notebook_input_cov<arma::Mat<double>>(cross_spectra, 2);
        const arma::Col<double> cross_noise_input =
            notebook_input_cov<arma::Col<double>>(cross_noise, 1);
        const arma::Col<double> result = covariance_gaussian_wick_cpp(
            cross_spectra_input,
            cross_noise_input, ell_min, fsky, include_noise_noise);
        return carma::col_to_arr(result).attr("reshape")(-1);
      },
      "Gaussian AB,CD covariance from AC,BD,AD,BC rows on consecutive ell.",
      py::arg("cross_spectra"), py::arg("cross_noise"),
      py::arg("ell_min"), py::arg("fsky"),
      py::arg("include_noise_noise") = false);

  // edges_rad [nbin+1] in radians -> operators [4,nbin,ell_max+1].
  module.def("covariance_realspace_operator", [](
          const py::object& edges_rad,
          const int ell_max,
          const int nquad) {
        const arma::Col<double> edges_rad_input =
            notebook_input_cov<arma::Col<double>>(edges_rad, 1);
        return covariance_realspace_operator_cpp(
            edges_rad_input,
            ell_max, nquad);
      },
      "Return [4,nbin,ell_max+1] full-sky xi+,xi-,gamma_t,w operators.",
      py::arg("edges_rad"), py::arg("ell_max"), py::arg("nquad"));

  // first and last [nband], int32 -> weights [nband,nell].
  module.def("covariance_bandpower_operator", [](
          const py::object& first,
          const py::object& last,
          const int ell_min,
          const int nell) {
        const arma::Col<int> first_input =
            notebook_input_cov<arma::Col<int>>(first, 1);
        const arma::Col<int> last_input =
            notebook_input_cov<arma::Col<int>>(last, 1);
        return covariance_bandpower_operator_cpp(
            first_input,
            last_input, ell_min, nell);
      },
      "Return normalized integer-mode weights [nband,nell]; bounds inclusive.",
      py::arg("first"), py::arg("last"),
      py::arg("ell_min"), py::arg("nell"));

  // fields [4] int32, noise_ab [2] in steradians, pair_area_sr2 in sr^2
  // -> one dimensionless covariance entry (a Python float).
  module.def("covariance_noise_pair", [](
          const int probe_left,
          const int probe_right,
          const py::object& fields,
          const py::object& noise_ab,
          const double pair_area_sr2) {
        const arma::Col<int> fields_input =
            notebook_input_cov<arma::Col<int>>(fields, 1);
        const arma::Col<double> noise_ab_input =
            notebook_input_cov<arma::Col<double>>(noise_ab, 1);
        return covariance_noise_pair_cpp(
            probe_left, probe_right,
            fields_input, noise_ab_input, pair_area_sr2);
      },
      "Pure real-space count/shape noise for one angular-bin pair area.",
      py::arg("probe_left"), py::arg("probe_right"),
      py::arg("fields"), py::arg("noise_ab"),
      py::arg("pair_area_sr2"));

  module.def("covariance_gaussian_real",
      [](
          const py::object& spectra,
          const py::object& noise,
          const py::object& rows,
          const py::object& operators,
          const int ell_min,
          const double area_sr,
          const py::object& pair_area_sr2,
          const py::object& b_spectra) {
        const arma::Cube<double> spectra_input =
            notebook_input_cov<arma::Cube<double>>(spectra, 3);
        const arma::Col<double> noise_input =
            notebook_input_cov<arma::Col<double>>(noise, 1);
        const arma::Mat<int> rows_input =
            notebook_input_cov<arma::Mat<int>>(rows, 2);
        const arma::Cube<double> operators_input =
            notebook_input_cov<arma::Cube<double>>(operators, 3);
        const arma::Col<double> pair_area_sr2_input =
            notebook_input_cov<arma::Col<double>>(pair_area_sr2, 1);
        // None leaves b_input empty, which the wrapper reads as E only.
        arma::Cube<double> b_input;
        if (!b_spectra.is_none()) {
          b_input = notebook_input_cov<arma::Cube<double>>(b_spectra, 3);
        }
        return covariance_gaussian_real_cpp(
            spectra_input,
            noise_input, rows_input, operators_input, ell_min, area_sr,
            pair_area_sr2_input, b_input);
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
survey area in steradians. All numeric arrays are float64;
rows is int32. Every internal crossed field pair is required.

Returns an owned symmetric [nobservable*nbin,nobservable*nbin] matrix,
with bins inside each observable. Pure noise is added analytically;
the multipole sum contains signal and mixed noise only. No likelihood
state is changed and no input is modified. This is a Gaussian fsky
calculation, not exact cut-sky mode coupling or non-Gaussian covariance.
)doc",
      py::arg("spectra"), py::arg("noise"),
      py::arg("rows"), py::arg("operators"),
      py::arg("ell_min"), py::arg("area_sr"),
      py::arg("pair_area_sr2"), py::arg("b_spectra") = py::none());

  // spectra [nell,nfield,nfield], noise [nfield] in steradians, pairs
  // [nobs,2] int32, operators [nband,nell] -> [nobs*nband,nobs*nband].
  module.def("covariance_gaussian_fourier",
      [](
          const py::object& spectra,
          const py::object& noise,
          const py::object& pairs,
          const py::object& operators,
          const int ell_min,
          const double area_sr) {
        const arma::Cube<double> spectra_input =
            notebook_input_cov<arma::Cube<double>>(spectra, 3);
        const arma::Col<double> noise_input =
            notebook_input_cov<arma::Col<double>>(noise, 1);
        const arma::Mat<int> pairs_input =
            notebook_input_cov<arma::Mat<int>>(pairs, 2);
        const arma::Mat<double> operators_input =
            notebook_input_cov<arma::Mat<double>>(operators, 2);
        return covariance_gaussian_fourier_cpp(
            spectra_input,
            noise_input, pairs_input, operators_input, ell_min, area_sr);
      },
      R"doc(Compute a Gaussian bandpower matrix from supplied field spectra.

spectra[ell,field,field] contains observed signal on consecutive integer
multipoles starting at ell_min>=0. noise[field] is independent white
shot/shape power. pairs[observable,2] contains field IDs (A,B).
operators[band,ell] supplies normalized band weights; the supplied bands
may overlap. area_sr is the common survey area in steradians.
Use float64 arrays and int32 pairs. Internal crossed spectra
are required even when excluded from the measured bandpower vector.

Returns an owned symmetric [nobservable*nband,nobservable*nband] matrix,
with bands inside each observable. The harmonic Wick sum includes pure
noise. No state or input is changed. This fsky Gaussian calculation does
not include SSC, cNG or exact cut-sky mode coupling.
)doc",
      py::arg("spectra"), py::arg("noise"),
      py::arg("pairs"), py::arg("operators"),
      py::arg("ell_min"), py::arg("area_sr"));
}
}
