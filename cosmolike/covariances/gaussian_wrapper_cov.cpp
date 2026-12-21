#include "dimensions_cov.hpp"
#include <algorithm>
#include <climits>
#include <carma.h>
#include "notebook_bindings_cov.hpp"
#include <armadillo>
#include <cmath>
#include <cstdlib>
#include <spdlog/spdlog.h>
#include "gaussian_wrapper_cov.hpp"
#include "cosmolike/IA.h"
#include "cosmolike/basics.h"
#include "cosmolike/cosmo3D.h"
#include "cosmolike/halo_model/halo.h"
#include "cosmolike/structs.h"
#include "gaussian_cov.h"
#include "nongaussian_cov.h"
#include "spectra_cov.h"

// Abort on invalid input like the data-vector layer: print through
// the shared logger, then end the process. No C++ exceptions.
using spdlog::critical;
using std::exit;
namespace py = pybind11;

namespace cosmolike_interface {

// ---------------------------------------------------------------------------
// Armadillo notebook wrappers of the covariance components.
//
// Armadillo is the C++ linear-algebra library whose arma::Col (vector),
// arma::Mat (matrix) and arma::Cube (rank-3 array) hold the notebook
// arrays. CARMA is a small library that converts Armadillo containers to
// NumPy arrays.
//
// This header describes the boundary path shared by the gaussian_,
// nongaussian_ and spectra_wrapper_cov.cpp files of covariances/.
//
// Each function below exposes one step of the covariance calculation:
//
//   NumPy argument (C order, Fortran order, a sliced view or read-only)
//     -> notebook_input_cov, called by the binding: a private copy in an
//        owning arma::Col, arma::Mat or arma::Cube; the caller's array is
//        never written, and no result shares its memory (no aliasing)
//     -> wrapper here: shape and physical-domain checks, then a short copy
//        into a malloc2d/malloc3d C workspace: one block holding the row
//        addresses and the contiguous rows, each row padded to start on a
//        64-byte boundary for vector loads
//     -> shared C routine: every integral, SIMD loop (one instruction on
//        several numbers at once) and OpenMP team, the same routine that
//        the production interface calls
//     -> copy back into Armadillo; CARMA exports the result to NumPy.
//
// CARMA moves or copies the result into a heap-allocated Armadillo object
// and attaches it to the exported NumPy array through a Python capsule.
//
// A capsule is a small Python object that frees a C++ allocation when the
// last array using it is deleted. Each result therefore stays valid
// across later calls.
//
// Checks print through the shared logger and end the process (critical
// and exit), exactly as the C routines do on the inputs they check
// themselves. The wrappers test shapes, physical domains and
// initialization first, so the C routines can trust the rest.
//
// Core units: distances in c/H0, wavenumbers in (c/H0)^-1, matter power
// in (c/H0)^3 and white noise in steradians.
// ---------------------------------------------------------------------------


// ---------------------------------------------------------------------------
// Numeric notebook arguments have fixed ranks: columns for grids and
// matrices for tabulated functions. notebook_input_cov has already copied
// each NumPy argument into Armadillo; CARMA only exports the results.
//
// The calculations below use ordinary Armadillo indexing and ownership.
// These two helpers reject empty arrays and NaN or infinite entries.
// ---------------------------------------------------------------------------
void vector_cov(
    const arma::Col<double>& values, // input vector to check
    const char* name                 // name for error messages
  )
{
  if (values.is_empty()
      || !values.is_finite()) {
    critical("{}: {} must be a nonempty finite vector",
      "vector_cov", name);
    exit(1);
  }
}

void matrix_cov(
    const arma::Mat<double>& values, // input matrix to check
    const char* name                 // name for error messages
  )
{
  if (values.is_empty()
      || !values.is_finite()) {
    critical("{}: {} must be a nonempty finite matrix",
      "matrix_cov", name);
    exit(1);
  }
}

// Accept only the supported GSL rules, stored or generated when the
// descriptor is allocated: 64 nodes for low-level tests, plus the sizes
// of the public accuracy ladder.
void notebook_quadrature_cov(const int nquad)
{
  require_quadrature_cov(nquad, "quadrature_cov");
}

// Angular-bin edges in radians: >= 1 bin, strictly increasing, inside [0,pi].
static void angles_cov(const arma::Col<double>& edges)
{
  vector_cov(edges, "edges_rad");
  require_angle_edges_cov(edges.memptr(), edges.n_elem);
}

// Supply the same GSL Gauss-Legendre rule to Python-prepared integrals as
// to the C radial, mass and angular kernels.
//
// GSL stores the rules through 1024 nodes and generates the larger ladder
// sizes (2048, 4096, 8192) when the descriptor is allocated. The supported
// sizes all have at least 64 nodes.
//
// Row 0 contains nodes on [-1,1]; row 1 contains positive weights for
// integration over that interval. Python maps them onto its physical
// panels without generating another rule. On a panel [lo,hi] each node x
// and weight w become
//
//   x -> (hi+lo)/2 + (hi-lo)/2 x,   w -> w (hi-lo)/2.
//
// The arma::Mat [2,nquad] owns the copy, so releasing GSL's descriptor
// cannot invalidate the returned data.
arma::Mat<double> covariance_integration_rule_cpp(
    const int nquad // supported GSL rule size
  )
{
  notebook_quadrature_cov(nquad);
  arma::Mat<double> output(2, nquad);
  gsl_integration_glfixed_table* rule = malloc_gslint_glfixed(nquad);

  // Node and weight belong to the same column. They integrate a function
  // on [-1,1]; the caller supplies the map to its physical interval.
  for (int node=0; node<nquad; node++) {
    gsl_integration_glfixed_point(-1.0, 1.0, node,
        &output(0, node), &output(1, node), rule);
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
// the summation order. All parallel work remains in the C code.
//
// Arrays: left arma::Mat [nleft,nnode], right arma::Mat [nright,nnode]
// and weight arma::Col [nnode]; the result is an arma::Mat [nleft,nright]
// whose units are the product of the three inputs' units.
//
// gaussian_project_cov forms left*weight one multipole tile at a time,
// then takes one dot product with each right row in increasing node order.
// ---------------------------------------------------------------------------
arma::Mat<double> covariance_project_cpp(
    const arma::Mat<double>& left,   // [nleft,nnode], left operators
    const arma::Mat<double>& right,  // [nright,nnode], right rows
    const arma::Col<double>& weight  // [nnode], common integration weights
  )
{
  matrix_cov(left, "left");
  matrix_cov(right, "right");
  vector_cov(weight, "weight");
  if (left.n_cols != weight.n_elem
      || right.n_cols != weight.n_elem) {
    critical("{}: left/right columns must match weight length",
      "covariance_project_cpp");
    exit(1);
  }
  checked_count_cov(left.n_rows, "left rows");
  checked_count_cov(right.n_rows, "right rows");
  checked_count_cov(weight.n_elem, "weight");

  arma::Mat<double> output(left.n_rows, right.n_rows);
  double** left_c = (double**) malloc2d(left.n_rows, weight.n_elem);
  double** right_c = (double**) malloc2d(right.n_rows, weight.n_elem);
  // std::min needs a common type for the array count and tile constant.
  const auto width = std::min<arma::uword>(
      weight.n_elem, GAUSSIAN_PROJECT_ELL_TILE_COV);
  double** scratch = (double**) malloc2d(left.n_rows, width);
  double** result = (double**) malloc2d(left.n_rows, right.n_rows);

  // C sums along contiguous node rows. Copy by physical indices because
  // Armadillo stores columns contiguously; reinterpreting its memory
  // would silently interchange observables and integration nodes.
  for (arma::uword row=0; row<left.n_rows; row++) {
    for (arma::uword node=0; node<weight.n_elem; node++) {
      left_c[row][node] = left(row, node);
    }
  }
  for (arma::uword row=0; row<right.n_rows; row++) {
    for (arma::uword node=0; node<weight.n_elem; node++) {
      right_c[row][node] = right(row, node);
    }
  }

  // scratch receives left*weight once; C reuses it for every right row.
  gaussian_project_cov(left.n_rows, right.n_rows, weight.n_elem,
      left_c, right_c, weight.memptr(), scratch, result);

  for (arma::uword row=0; row<left.n_rows; row++) {
    for (arma::uword col=0; col<right.n_rows; col++) {
      output(row, col) = result[row][col];
    }
  }
  free(left_c);
  free(right_c);
  free(scratch);
  free(result);
  return output;
}

// ---------------------------------------------------------------------------
// Gaussian covariance of two spectra C_AB and C_CD at each multipole.
//
// The four rows are the AC, BD, AD and BC pairings of an AB-by-CD block.
// Noise is supplied separately so real-space calculations can replace the
// pure noise product by the analytic number of available galaxy pairs.
// The C routine gaussian_wick_cov evaluates, at ell = ell_min+index,
//
//   G(ell) = [(C_AC+N_AC)(C_BD+N_BD) + (C_AD+N_AD)(C_BC+N_BC)]
//            / [(2 ell+1) fsky],
//
// counting the 2 ell+1 modes of each multipole within the fraction fsky
// of the sky. include_noise_noise=false omits the N*N products. N is in
// steradians: 1/n for a galaxy field or sigma_e^2/n for a source field,
// with n per steradian and sigma_e the ellipticity dispersion of one
// shear component (sigma_component). gaussian_cov.c writes sigma_e^2 for
// the two-component sum, 2 sigma_component^2; a dispersion quoted in
// that convention must be halved first. The result is an
// arma::Col [nell] in the squared units of the spectra.
// ---------------------------------------------------------------------------
arma::Col<double> covariance_gaussian_wick_cpp(
    const arma::Mat<double>& cross_spectra, // [4,nell], signal only
    const arma::Col<double>& cross_noise,   // [4], matching white noise, sr
    const int ell_min,              // first consecutive integer multipole
    const double fsky,              // survey area / (4*pi)
    const bool include_noise_noise  // retain the pure noise product
  )
{
  // White-noise powers cannot be negative. NaN passes this comparison;
  // vector_cov below refuses it.
  for (arma::uword index=0; index<cross_noise.n_elem; index++) {
    if (cross_noise(index) < 0.0) {
      critical("{}: cross_noise must be nonnegative",
          "covariance_gaussian_wick_cpp");
      exit(1);
    }
  }
  matrix_cov(cross_spectra, "cross_spectra");
  vector_cov(cross_noise, "cross_noise");
  if (4 != cross_spectra.n_rows
      || 4 != cross_noise.n_elem
      || ell_min < 0
      || !std::isfinite(fsky)
      || fsky <= 0.0
      || fsky > 1.0) {
    critical("{}: need four pairings, ell_min>=0 and 0<fsky<=1",
      "covariance_gaussian_wick_cpp");
    exit(1);
  }
  checked_count_cov(cross_spectra.n_cols, "multipoles");

  arma::Col<double> output(cross_spectra.n_cols);
  double** spectra = (double**) malloc2d(4, output.n_elem);

  // Each C row is one Wick pairing, with multipole varying within it.
  for (int pair=0; pair<4; pair++) {
    for (arma::uword ell=0; ell<output.n_elem; ell++) {
      spectra[pair][ell] = cross_spectra(pair, ell);
    }
  }
  gaussian_wick_cov(ell_min, output.n_elem, fsky, spectra,
      cross_noise.memptr(), include_noise_noise, output.memptr());
  free(spectra);
  return output;
}

// ---------------------------------------------------------------------------
// Bin-averaged full-sky operators of the four real-space estimators.
//
// A correlation function is a weighted sum over the harmonic spectrum,
//
//   X(theta) = sum_ell (2 ell+1)/(4 pi) d_ell(theta) C_ell,
//
// with the spin kernels (Wigner small-d functions) d^ell_(2,2),
// d^ell_(2,-2), d^ell_(2,0) and d^ell_(0,0) for xi+ and xi- (shear-shear),
// gamma_t (galaxy-shear) and w (galaxy-galaxy).
//
// realspace_operator_cov averages each kernel over the area of every
// angular bin, using Gauss-Legendre panels and the Jacobi-polynomial
// recursion, and builds all four estimators together.
//
// The notebook cube exposes probe, angular bin and multipole as separate
// axes: a dimensionless arma::Cube [4,nbin,ell_max+1] for xi+, xi-,
// gamma_t, w and ell = 0..ell_max; spin rows vanish for ell < 2.
//
// These operators act on unit-normalized observed-shear spectra;
// covariances/gaussian_cov.c gives the conversion of each source leg from
// the core C_ell convention.
// ---------------------------------------------------------------------------
arma::Cube<double> covariance_realspace_operator_cpp(
    const arma::Col<double>& edges_rad, // angular-bin boundaries in radians
    const int ell_max,          // last integer multipole, inclusive
    const int nquad             // integration nodes per angular bin
  )
{
  angles_cov(edges_rad);
  notebook_quadrature_cov(nquad);

  // The row length ell_max+1 must fit an int, so INT_MAX is refused.
  if (ell_max < 2 || ell_max == INT_MAX) {
    critical("{}: ell_max must be at least 2",
      "covariance_realspace_operator_cpp");
    exit(1);
  }
  const arma::uword nbin = edges_rad.n_elem-1;
  arma::Cube<double> output(4, nbin, ell_max+1);
  double** kernels = (double**) malloc2d(
    checked_count_cov(std::uint64_t(4)*nbin, "malloc2d"),
    ell_max+1);
  realspace_operator_cov(nbin, edges_rad.memptr(), ell_max, nquad, kernels);

  // The C batch combines probe and angular bin into one row index.
  // Expose them as separate notebook axes so each spin kernel is visible.
  for (int probe=0; probe<4; probe++) {
    for (arma::uword bin=0; bin<nbin; bin++) {
      for (int ell=0; ell<=ell_max; ell++) {
        output(probe, bin, ell) = kernels[probe*nbin+bin][ell];
      }
    }
  }
  free(kernels);
  return output;
}

// ---------------------------------------------------------------------------
// Mode-weighted Fourier band operator.
//
// Each integer multipole carries 2 ell+1 modes, so an unbiased band
// average is
//
//   C_band = sum_(ell=first)^last (2 ell+1) C_ell / N_band,
//   N_band = (last+1)^2 - first^2.
//
// bandpower_operator_cov writes these weights. The result is a
// dimensionless arma::Mat [nband,nell] whose column c is the multipole
// ell_min+c, zero outside each band. Bounds are inclusive absolute
// multipoles; bands may overlap.
// ---------------------------------------------------------------------------
arma::Mat<double> covariance_bandpower_operator_cpp(
    const arma::Col<int>& first, // inclusive lower multipole of each band
    const arma::Col<int>& last,  // inclusive upper multipole
    const int ell_min,          // first multipole of the shared output grid
    const int nell             // number of consecutive output multipoles
  )
{
  if (first.n_elem < 1
      || first.n_elem != last.n_elem
      || ell_min < 0
      || nell < 1) {
    critical("{}: need equal 1D band bounds and a valid ell grid",
      "covariance_bandpower_operator_cpp");
    exit(1);
  }

  // Each band must be nonempty and lie on the supplied grid, whose last
  // multipole is ell_min+nell-1; the C routine would stop otherwise. The
  // sum ell_min+nell is formed in long long, so it cannot overflow int.
  for (arma::uword band=0; band<first.n_elem; band++) {
    if (first(band) < ell_min
        || last(band) < first(band)
        || last(band) >= (static_cast<long long>(ell_min)+nell)) {
      critical("{}: band bounds must lie inside the ell grid",
        "covariance_bandpower_operator_cpp");
      exit(1);
    }
  }
  checked_count_cov(first.n_elem, "bands");

  arma::Mat<double> output(first.n_elem, nell);
  double** kernels = (double**) malloc2d(first.n_elem, nell);
  bandpower_operator_cov(first.n_elem, ell_min, nell, first.memptr(),
      last.memptr(), kernels);

  // Rows label measured bands; columns retain the shared integer ell grid.
  for (arma::uword band=0; band<first.n_elem; band++) {
    for (int ell=0; ell<nell; ell++) {
      output(band, ell) = kernels[band][ell];
    }
  }
  free(kernels);
  return output;
}

// ---------------------------------------------------------------------------
// Pure real-space noise of two estimators in the same angular bin.
//
// White noise correlates only repeated catalogs. For w_AB and w_CD the C
// routine gaussian_noise_pair_cov returns
//
//   (delta_AC delta_BD + delta_AD delta_BC) N_A N_B / pair_area,
//
// where delta_AC is 1 when A and C are the same catalog and 0 otherwise.
//
// - xi+ with xi+, or xi- with xi-, doubles this (two shear components);
// - gamma_t with gamma_t keeps only the direct term delta_AC delta_BD;
// - different estimators, including xi+ with xi-, share no pure noise.
//
// N_A and N_B are in steradians and pair_area_sr2, the ordered-pair area
// of the bin, is in sr^2, so the returned covariance entry is
// dimensionless.
// ---------------------------------------------------------------------------
double covariance_noise_pair_cpp(
    const int probe_left,       // xi+, xi-, gamma_t, w: 0,1,2,3
    const int probe_right,      // right estimator in the same convention
    const arma::Col<int>& fields,// [4], A,B,C,D global catalog indices
    const arma::Col<double>& noise_ab,  // [2], white noise of A and B, sr
    const double pair_area_sr2 // ordered-pair area of the bin, sr^2
  )
{
  vector_cov(noise_ab, "noise_ab");
  if (4 != fields.n_elem
      || 2 != noise_ab.n_elem
      || probe_left < 0
      || probe_left > 3
      || probe_right < 0
      || probe_right > 3
      || !std::isfinite(pair_area_sr2)
      || pair_area_sr2 <= 0.0) {
    critical("{}: invalid estimator, catalog or pair-area input",
      "covariance_noise_pair_cpp");
    exit(1);
  }

  // Catalog IDs only test equality (the delta factors above), so any
  // nonnegative label works; noise powers are variances.
  for (int index=0; index<4; index++) {
    if (fields(index) < 0) {
      critical("{}: catalog indices must be nonnegative",
        "covariance_noise_pair_cpp");
      exit(1);
    }
  }
  if (noise_ab(0) < 0.0
      || noise_ab(1) < 0.0) {
    critical("{}: noise powers must be nonnegative",
      "covariance_noise_pair_cpp");
    exit(1);
  }

  return gaussian_noise_pair_cov((probe_cov) probe_left,
      (probe_cov) probe_right, fields.memptr(), noise_ab.memptr(),
      pair_area_sr2);
}


// A raw mask power is nonnegative and keeps C0=area^2/(4*pi). Checking
// that convention here, to a relative tolerance of 1e-8, prevents
// interpreting a normalized mask as raw.
void raw_mask_cov(
    const arma::Col<double>& mask, // raw mask spectrum
    const double area              // footprint area [sr]
  )
{
  vector_cov(mask, "mask_cl");
  require_raw_mask_cov(mask.memptr(), mask.n_elem, area);
}

// ---------------------------------------------------------------------------
// Ordered-pair area of each angular bin inside one common binary footprint.
//
// n_A n_B A_pair is the expected number of ordered pairs in a bin, which
// sets the pure real-space noise. With the raw mask spectrum C_L^W, the C
// routine mask_pair_area_cov evaluates
//
//   A_pair = 8 pi^2 Delta_x sum_L C_L^W K_bin,L,
//
// where Delta_x = cos(theta_low) - cos(theta_high) and K_bin,L are the w
// operator rows of covariance_realspace_operator_cpp with ell_max =
// nmask-1, including (2L+1)/(4 pi). The mask monopole and dipole are kept:
// they describe the footprint, not the signal.
//
// The result is an arma::Col [nbin] in sr^2; edges_rad is an arma::Col
// [nbin+1] in radians.
// ---------------------------------------------------------------------------
arma::Col<double> covariance_mask_pair_area_cpp(
    const arma::Col<double>& edges_rad,    // angular-bin edges in radians
    const arma::Col<double>& mask_cl,      // raw footprint spectrum, L=0 onward
    const double area_sr,          // footprint area, sr
    const arma::Mat<double>& scalar_kernel // [nbin,nmask], w operator rows
  )
{
  angles_cov(edges_rad);
  raw_mask_cov(mask_cl, area_sr);
  matrix_cov(scalar_kernel, "scalar_kernel");
  if (scalar_kernel.n_rows != edges_rad.n_elem-1
      || scalar_kernel.n_cols != mask_cl.n_elem) {
    critical("{}: scalar_kernel must have shape [nbin,nmask]",
      "covariance_mask_pair_area_cpp");
    exit(1);
  }
  checked_count_cov(edges_rad.n_elem-1, "angular bins");
  checked_count_cov(mask_cl.n_elem, "mask multipoles");

  // C reads one contiguous row of mask multipoles per angular bin.
  arma::Col<double> output(edges_rad.n_elem-1);
  double** kernels = (double**) malloc2d(output.n_elem, mask_cl.n_elem);
  for (arma::uword bin=0; bin<output.n_elem; bin++) {
    for (arma::uword ell=0; ell<mask_cl.n_elem; ell++) {
      kernels[bin][ell] = scalar_kernel(bin, ell);
    }
  }
  mask_pair_area_cov(output.n_elem, mask_cl.n_elem, area_sr,
      edges_rad.memptr(), mask_cl.memptr(), kernels, output.memptr());
  free(kernels);
  return output;
}


// ---------------------------------------------------------------------------
// Assemble Cov(AB,CD) from the Wick pairings AC*BD and AD*BC.
//
// For Gaussian fields, Wick's theorem writes a four-field average as a
// sum over products of two-field averages; for Cov(AB,CD) these are the
// pairings AC*BD and AD*BC.
//
// spectra(ell,A,B) includes all internal field crosses, even those absent
// from the observable list. Each observable specifies the fields measured
// together.
//
// A bin operator converts its harmonic spectrum into the chosen angular
// statistic or Fourier bandpower. For observables r=AB and s=CD in bins i
// and j, the shared C assembler gaussian_matrix_cov computes
//
//   Cov[(r,i),(s,j)] = sum_ell K_i(ell) G_AB,CD(ell) K_j(ell),
//   G_AB,CD(ell)     = [(C_AC+N_AC)(C_BD+N_BD) + (C_AD+N_AD)(C_BC+N_BC)]
//                      / [(2 ell+1) fsky],   fsky = area_sr/(4 pi).
//
// N_AC equals noise(A) only when A and C are the same catalog: different
// catalogs have independent white noise. K_i is the bin-i row of the
// observable's probe operator; Fourier bands have a single probe row.
//
// Real-space spectra must use the convention of the spin operators: each
// source leg of a core C_ell carries sqrt((ell-1)(ell+2)/(ell(ell+1))),
// as observed_spectra applies in Python. Fourier bands average the core
// C_ell directly, and white noise never takes this factor.
//
// Real-space noise has an infinite multipole tail: integrate the signal
// and mixed terms, then add the exact pure-noise pair-count expression.
// Fourier bands instead keep all noise terms in their finite harmonic sum.
//
// With b_spectra, xi+/xi- blocks also add the BB Wick term (signal and
// mixed noise), with sign +1 for equal and -1 for different xi estimators:
// xi+ measures EE+BB and xi- measures EE-BB.
//
// The result is an arma::Mat [nobs*nbin,nobs*nbin], bin varying fastest
// inside each observable; C writes both triangles from one number. The
// estimators are dimensionless, and so is their covariance.
//
// All inputs are const Armadillo copies made by the binding, so the
// caller's NumPy arrays, in any memory order or slice, are never modified.
//
// Public arrays use Armadillo axes. The short C workspace copies below
// follow cosmo2D_wrapper.cpp: C requires contiguous multipole rows, whereas
// Armadillo stores columns contiguously. No pointer vectors describe user
// arrays.
//
// The shared C assembler retains SIMD arithmetic and sum order; complete
// independent observable blocks share an OpenMP team.
// ---------------------------------------------------------------------------

static arma::Mat<double> gaussian_matrix_cpp(
    const arma::Cube<double>& spectra,   // [nell,nfield,nfield], signal only
    const arma::Col<double>& noise,      // [nfield], white-noise powers, sr
    const arma::Mat<int>& rows,          // real (probe,A,B); Fourier (A,B)
    const arma::Cube<double>& operators, // [nprobe,nbin,nell], nprobe 4 or 1
    const int ell_min,                   // first consecutive multipole
    const double area_sr,                // survey solid angle, sr
    const arma::Col<double>& pair_area,  // [nbin], real-space pair area, sr^2
    const bool realspace,                // true adds pair-count pure noise
    const arma::Cube<double>& b_spectra   // optional BB, empty omits it
  )
{
  // --- 1. CHECK THE PHYSICAL AXES BEFORE ENTERING C ---

  // The C assembler trusts its sizes and row pointers: a wrong field ID
  // would read outside the spectra. These checks catch that first, print
  // through the shared logger and end the process, like every validation
  // in this module.
  if (spectra.is_empty()
      || spectra.n_cols != spectra.n_slices
      || noise.n_elem != spectra.n_cols
      || rows.n_rows < 1
      || rows.n_cols != (realspace ? 3 : 2)
      || operators.n_rows != (realspace ? 4 : 1)
      || operators.n_cols < 1
      || operators.n_slices != spectra.n_rows) {
    critical("{}: inconsistent spectra, fields or bin axes",
      "gaussian_matrix_cpp");
    exit(1);
  }

  // The area sets fsky = area_sr/(4 pi), which must lie in (0,1]. The
  // explicit fsky > 0 test also refuses an area so small that the
  // division underflows to zero.
  if (ell_min < (realspace ? 2 : 0)
      || !std::isfinite(area_sr)
      || area_sr <= 0.0
      || !(area_sr/(4.0*M_PI) > 0.0)
      || area_sr > 4.0*M_PI) {
    critical("{}: invalid ell_min or survey area", "gaussian_matrix_cpp");
    exit(1);
  }

  // Every value enters C arithmetic; noise powers are variances.
  if (!spectra.is_finite()
      || !noise.is_finite()
      || !operators.is_finite()
      || !pair_area.is_finite()
      || arma::any(noise < 0.0)) {
    critical("{}: need finite inputs and nonnegative noise",
      "gaussian_matrix_cpp");
    exit(1);
  }

  // The real-space pure-noise term divides by each ordered-pair area.
  if (realspace
      && (pair_area.n_elem != operators.n_cols
          || arma::any(pair_area <= 0.0))) {
    critical("{}: need one positive pair area per angular bin",
      "gaussian_matrix_cpp");
    exit(1);
  }

  // Counts for the C routines. checked_count_cov
  // (covariances/dimensions_cov.hpp) stops the process when a count, or
  // a product formed in 64 bits, exceeds int:
  //   nell  - integer multipoles
  //   nobs  - measured field pairs
  //   nbin  - bins within each observable
  //   ndata - dimension of the covariance, nobs*nbin
  // The last call only proves that the operator row count fits an int.
  const int nell = checked_count_cov(spectra.n_rows, "spectra");
  const int nobs = checked_count_cov(rows.n_rows, "rows");
  const int nbin = checked_count_cov(operators.n_cols, "operators");
  const int offset = realspace ? 1 : 0; // first field column in rows
  const int ndata = checked_count_cov(std::uint64_t(nobs)*nbin, "ndata");
  checked_count_cov(std::uint64_t(realspace ? 4 : 1)*nbin, "operator rows");

  // Each observable names its probe (real space only) and two fields. An
  // ID outside the field axis would select a spectrum row that is absent.
  for (int observable=0; observable<nobs; observable++) {
    if (realspace
        && (rows(observable, 0) < XI_PLUS_COV
            || rows(observable, 0) > W_THETA_COV)) {
      critical("{}: real-space probe IDs must lie in 0..3",
        "gaussian_matrix_cpp");
      exit(1);
    }
    for (int leg=0; leg<2; leg++) {
      const int field = rows(observable, offset+leg);
      if (field < 0
          || field >= (int) noise.n_elem) {
        critical("{}: observable field ID exceeds spectra",
          "gaussian_matrix_cpp");
        exit(1);
      }
    }
  }

  if (!b_spectra.is_empty()
      && (b_spectra.n_rows != spectra.n_rows
          || b_spectra.n_cols != spectra.n_cols
          || b_spectra.n_slices != spectra.n_slices
          || !b_spectra.is_finite())) {
    critical("{}: b_spectra must be finite and match spectra",
      "gaussian_matrix_cpp");
    exit(1);
  }

  // --- 2. COPY NOTEBOOK AXES TO THE SHARED C ROW LAYOUT ---

  // Armadillo stores columns contiguously; C sums contiguous ell rows.
  // These copies preserve physical axes and keep pointer bookkeeping out
  // of the notebook API. The C assembler owns every mathematical loop.
  //
  // malloc2d returns one padded block holding its row pointers and rows,
  // so one free releases each workspace.
  arma::Mat<double> output(ndata, ndata);
  // nfield counts the catalogs on each spectrum axis; nfield2 =
  // nfield*nfield is the row count of the field-pair power table.
  const int nfield = checked_count_cov(noise.n_elem, "noise");
  const int nfield2 =
      checked_count_cov(std::uint64_t(nfield)*nfield, "nfield squared");
  const int nprobe = realspace ? 4 : 1; // operator roles

  // C reads the observables as one flat int array [nobs,3]. Armadillo
  // stores a 3 x nobs matrix column by column, so each observable's
  // (probe,A,B) triple is contiguous and layout.memptr() is that array.
  arma::Mat<int> layout(3, nobs); // column-major triples, flat (probe,A,B)

  double** power = (double**) malloc2d(nfield2, nell);
  double** b_power = nullptr;
  if (!b_spectra.is_empty()) {
    b_power = (double**) malloc2d(nfield2, nell);
  }
  double** kernels = (double**) malloc2d(
    checked_count_cov(std::uint64_t(nprobe)*nbin, "malloc2d"),
    nell);
  double** result = (double**) malloc2d(ndata, ndata);

  // Row A*nfield+B of power holds C_AB at every multipole; the optional
  // BB rows use the same field-pair index.
  for (int first=0; first<nfield; first++) {
    for (int second=0; second<nfield; second++) {
      for (int ell=0; ell<nell; ell++) {
        power[first*nfield+second][ell] = spectra(ell, first, second);
        if (nullptr != b_power) {
          b_power[first*nfield+second][ell] = b_spectra(ell, first, second);
        }
      }
    }
  }

  // Row probe*nbin+bin of kernels holds that operator row at every ell.
  for (int probe=0; probe<nprobe; probe++) {
    for (int bin=0; bin<nbin; bin++) {
      for (int ell=0; ell<nell; ell++) {
        kernels[probe*nbin+bin][ell] = operators(probe, bin, ell);
      }
    }
  }

  // Fourier rows carry no probe column; their single operator role is 0.
  for (int row=0; row<nobs; row++) {
    layout(0, row) = realspace ? rows(row, 0) : 0;
    layout(1, row) = rows(row, offset);
    layout(2, row) = rows(row, offset+1);
  }

  // One call projects every observable block, adds real-space pure noise
  // and overwrites both triangles of result. Fourier needs no pair areas.
  gaussian_matrix_cov(nell, nfield, nobs, nbin, layout.memptr(), power,
      b_power, noise.memptr(), kernels, ell_min, area_sr,
      realspace ? pair_area.memptr() : nullptr, realspace, result);

  // Copy back by (row, column).
  for (int row=0; row<ndata; row++) {
    for (int col=0; col<ndata; col++) {
      output(row, col) = result[row][col];
    }
  }

  // free(nullptr) does nothing, so the optional BB workspace needs no test.
  free(power);
  free(b_power);
  free(kernels);
  free(result);
  return output;
}

// Separate typed entry points keep the notebook's real-space cube and
// Fourier band matrix distinct. The Fourier helper adds a single common
// operator role solely for the shared Gaussian calculation above.
arma::Mat<double> covariance_gaussian_real_cpp(
    const arma::Cube<double>& spectra,   // [nell,nfield,nfield], signal
    const arma::Col<double>& noise,      // [nfield], white noise, sr
    const arma::Mat<int>& rows,          // [nobs,3], (probe,A,B)
    const arma::Cube<double>& operators, // [4,nbin,nell], probe kernels
    const int ell_min,                   // first multipole, >= 2
    const double area_sr,                // survey solid angle, sr
    const arma::Col<double>& pair_area_sr2, // [nbin], ordered pairs, sr^2
    const arma::Cube<double>& b_spectra  // like spectra, BB; empty: E only
  )
{
  return gaussian_matrix_cpp(spectra, noise, rows, operators, ell_min,
                             area_sr, pair_area_sr2, true, b_spectra);
}

arma::Mat<double> covariance_gaussian_fourier_cpp(
    const arma::Cube<double>& spectra,   // [nell,nfield,nfield], signal
    const arma::Col<double>& noise,      // [nfield], white noise, sr
    const arma::Mat<int>& pairs,         // [nobs,2], (A,B)
    const arma::Mat<double>& operators,  // [nband,nell], band weights
    const int ell_min,                   // first multipole, >= 0
    const double area_sr                 // survey solid angle, sr
  )
{
  // Add a probe axis of length one, kernels(0,band,ell) =
  // operators(band,ell): every Fourier observable uses the same bands.
  arma::Cube<double> kernels(1, operators.n_rows, operators.n_cols);
  for (arma::uword bin=0; bin<operators.n_rows; bin++) {
    for (arma::uword ell=0; ell<operators.n_cols; ell++) {
      kernels(0, bin, ell) = operators(bin, ell);
    }
  }

  // Fourier noise stays in the harmonic sum, so no pair areas are needed.
  const arma::Col<double> unused;
  return gaussian_matrix_cpp(spectra, noise, pairs, kernels, ell_min,
                             area_sr, unused, false, arma::Cube<double>());
}

// --- Notebook registration ------------------------------------------------
// Copy NumPy values into Armadillo before calling the typed wrappers.
// CARMA hands each returned allocation to its NumPy array (file header).
//
// carma::col_to_arr returns a column with shape [n,1]; reshape(-1)
// exposes the same data as [n].
//
// col_to_arr copies a const result, as below. A wrapper result returned
// by value is a temporary that CARMA's pybind11 converter moves instead.
void bind_covariance_gaussian_notebook(py::module_& module)
{
  // nquad -> nodes (row 0) and weights (row 1), [2,nquad] on [-1,1].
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
        py::object arr = carma::col_to_arr(result);
        return arr.attr("reshape")(-1);
      },
      "Ordered-pair area [nbin] in sr^2 from a raw mask and bin kernel.",
      py::arg("edges_rad"), py::arg("mask_cl"),
      py::arg("area_sr"), py::arg("scalar_kernel"));

  // left [nleft,nnode], right [nright,nnode], weight [nnode]
  // -> [nleft,nright].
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
      "Contract rows through common weights into a new [nleft,nright] array.",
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
        py::object arr = carma::col_to_arr(result);
        return arr.attr("reshape")(-1);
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

  // spectra [ell,field,field], noise [field], rows [observable,3],
  // operators [4,bin,ell] and pair_area_sr2 [bin]. The optional B modes
  // use the same layout as spectra. Each output axis lists bins within
  // each observable.
  //
  // The sigma_e of the docstring below is the ellipticity dispersion of
  // one shear component (sigma_component), so a source entry of noise is
  // sigma_component^2/n. gaussian_cov.c writes sigma_e^2 for the
  // two-component sum, 2 sigma_component^2; halve a dispersion quoted in
  // that convention before dividing by n.
  //
  // Docstrings are raw string literals, R"doc( ... )doc": the text between
  // the delimiters is kept verbatim, line breaks and quotes included.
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
        // A supplied array must therefore hold data: an empty one would
        // drop the B term without notice.
        arma::Cube<double> b_input;
        if (!b_spectra.is_none()) {
          b_input = notebook_input_cov<arma::Cube<double>>(b_spectra, 3);
          if (b_input.is_empty()) {
            critical("{}: b_spectra cannot be empty", "gaussian_matrix_cpp");
            exit(1);
          }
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

Returns a symmetric [nobservable*nbin,nobservable*nbin] matrix, with bins
inside each observable, as a new, self-contained NumPy array whose memory
stays valid across later calls. Pure noise is added analytically; the
multipole sum contains signal and mixed noise only. No likelihood state is
changed and no input is modified. This Gaussian calculation scales with
the observed sky fraction fsky; it omits exact cut-sky mode coupling and
non-Gaussian covariance.
)doc",
      py::arg("spectra"), py::arg("noise"),
      py::arg("rows"), py::arg("operators"),
      py::arg("ell_min"), py::arg("area_sr"),
      py::arg("pair_area_sr2"), py::arg("b_spectra") = py::none());

  // spectra [nell,nfield,nfield], noise [nfield] in steradians, pairs
  // [nobs,2] int32, operators [nband,nell] -> [nobs*nband,nobs*nband].
  // A source entry of noise is sigma_component^2/n, with sigma_component
  // the ellipticity dispersion of one shear component; gaussian_cov.c's
  // sigma_e^2 is the two-component sum, 2 sigma_component^2.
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

spectra[ell,field,field] contains signal (the core-convention C_ell of
the measured bandpowers) on consecutive integer multipoles starting at
ell_min>=0. noise[field] is independent white shot/shape power.
pairs[observable,2] contains field IDs (A,B).
operators[band,ell] supplies normalized band weights; the supplied bands
may overlap. area_sr is the common survey area in steradians.
Use float64 arrays and int32 pairs. Internal crossed spectra
are required even when excluded from the measured bandpower vector.

Returns a symmetric [nobservable*nband,nobservable*nband] matrix, with
bands inside each observable, as a new, self-contained NumPy array whose
memory stays valid across later calls. The harmonic Wick sum includes pure
noise. No state or input is changed. This Gaussian calculation scales with
the observed sky fraction fsky; it omits super-sample covariance (SSC),
the connected non-Gaussian covariance (cNG, from the matter trispectrum)
and exact cut-sky mode coupling.
)doc",
      py::arg("spectra"), py::arg("noise"),
      py::arg("pairs"), py::arg("operators"),
      py::arg("ell_min"), py::arg("area_sr"));
}

} // namespace cosmolike_interface
